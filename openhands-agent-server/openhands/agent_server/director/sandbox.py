"""Confines an agent's shell to the directory its team owns.

The shell runs under bubblewrap in a mount namespace where the org's
checkouts are read-only except for the team's own directory. Everything
outside the checkouts is as writable as it is for the server, unless whoever
runs the server keeps more from the agents: paths named in
``DIRECTOR_SANDBOX_HIDE`` are empty to every agent, and with
``DIRECTOR_SANDBOX_NETWORK=off`` no shell has a network.
"""

import os
import shlex
import shutil
import subprocess
from collections.abc import Sequence
from functools import cache
from pathlib import Path

from openhands.sdk.utils.files import atomic_write_text


_PROBE_TIMEOUT_SECONDS = 10
# Paths, separated like PATH, that no agent of this server may read: answer
# files of a benchmark, the work of other runs.
HIDE_ENV = "DIRECTOR_SANDBOX_HIDE"
# "off" starts every shell without a network. The models are called by the
# server, not by a shell, and are not affected.
NETWORK_ENV = "DIRECTOR_SANDBOX_NETWORK"


def hidden_paths() -> tuple[Path, ...]:
    """What the server's operator keeps from every agent, links resolved."""
    named = os.environ.get(HIDE_ENV, "").split(os.pathsep)
    return tuple(Path(os.path.realpath(path)) for path in named if path)


def is_hidden(path: str | Path) -> bool:
    """Whether ``path`` is one of the hidden paths or inside one."""
    real = Path(os.path.realpath(path))
    return any(real == hidden or hidden in real.parents for hidden in hidden_paths())


def holds_hidden(folder: str | Path) -> bool:
    """Whether a hidden path is inside ``folder``."""
    real = Path(os.path.realpath(folder))
    return any(real in hidden.parents for hidden in hidden_paths())


def has_network() -> bool:
    return os.environ.get(NETWORK_ENV, "").lower() != "off"


@cache
def find_bwrap() -> str | None:
    """The bubblewrap binary, when this machine lets it make a sandbox."""
    bwrap = shutil.which("bwrap")
    if bwrap is None:
        return None
    try:
        probe = subprocess.run(
            [bwrap, "--dev-bind", "/", "/", "true"],
            capture_output=True,
            timeout=_PROBE_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return bwrap if probe.returncode == 0 else None


def shell_script(
    bwrap: str | None,
    shell: str,
    *,
    checkouts: Sequence[Path],
    private: Sequence[Path],
    secret: Path | None = None,
    directory: str | None,
    sub_team_directories: Sequence[str] = (),
    merges: Path | None = None,
    rcfile: Path | None = None,
) -> str:
    """A script that runs ``shell`` confined to one team's directory.

    It is started in the agent's workspace and finds the checkout from there,
    so it holds for a workspace that is a git worktree made after the script
    was written.

    Args:
        bwrap: The bubblewrap binary; None for a shell that is not confined.
        rcfile: What bash reads at its start in place of ``~/.bashrc``.
        checkouts: Where the org's checkouts are; nothing in them is writable
            but the team's directory.
        private: What is kept read-only inside the git directory although
            the git directory is writable: the director's own files, and
            the hooks git runs for everyone who uses the repository.
        secret: A file of the director the shell cannot read.
        directory: The repo-relative directory the shell may write, with ''
            for the whole checkout; None for a shell that may write none of
            it. It is created if missing, and the shell starts in it.
        sub_team_directories: Repo-relative directories inside ``directory``
            that sub-teams own and this shell may not write.
        merges: Where merges are laid out for this agent to finish, which
            it may write whatever else it may; None when it finishes none.
            The folder is there before the shell starts: what is mounted
            is fixed for as long as an agent's process runs.
    """
    quote = shlex.quote
    start = f"{quote(shell)} --rcfile {quote(str(rcfile))}" if rcfile else quote(shell)
    return _confined(
        bwrap,
        start,
        checkouts=checkouts,
        private=private,
        secret=secret,
        directory=directory,
        sub_team_directories=sub_team_directories,
        merges=merges,
    )


def command_script(
    bwrap: str | None,
    *,
    checkouts: Sequence[Path],
    private: Sequence[Path],
    secret: Path | None = None,
    directory: str | None,
    sub_team_directories: Sequence[str] = (),
    merges: Path | None = None,
    first_on_path: Path | None = None,
) -> str:
    """A script that runs the command it is given confined like a shell of
    ``shell_script``, for an agent whose whole process is to be held.

    Args:
        first_on_path: A directory of programs the command finds before any
            other of the same name.
    """
    start = (
        f'env PATH={shlex.quote(str(first_on_path))}:"$PATH"' if first_on_path else ""
    )
    return _confined(
        bwrap,
        start,
        checkouts=checkouts,
        private=private,
        secret=secret,
        directory=directory,
        sub_team_directories=sub_team_directories,
        merges=merges,
        stay=True,
        die_with_parent=True,
    )


def _confined(
    bwrap: str | None,
    start: str,
    *,
    checkouts: Sequence[Path],
    private: Sequence[Path],
    secret: Path | None = None,
    directory: str | None,
    sub_team_directories: Sequence[str],
    merges: Path | None = None,
    stay: bool = False,
    die_with_parent: bool = False,
) -> str:
    """``start`` followed by the script's own arguments, under ``bwrap``.

    Args:
        stay: Keep the directory the script was started in, instead of
            moving to the team's.
        die_with_parent: End the command when the process that started the
            script ends, however that happens. Not for a shell: the kernel
            counts the thread that started it as the parent, and a
            terminal's may end while its shell is still wanted.
    """
    quote = shlex.quote
    run = f'{start} "$@"'.strip()
    if bwrap is None:
        if directory is None:
            return f"#!/bin/sh\nexec {run}\n"
        # Nothing holds it there, but the team's directory is still made
        # and is still where it starts.
        own = [
            "top=$(git rev-parse --show-toplevel 2>/dev/null) || top=$(pwd)",
            f'own="$top"/{quote(directory)}' if directory else 'own="$top"',
            'mkdir -p "$own"',
            *([] if stay else ['cd "$own"']),
        ]
        return "\n".join(["#!/bin/sh", *own, f"exec {run}"]) + "\n"

    def read_only(path: Path) -> str:
        return f"--ro-bind-try {quote(str(path))} {quote(str(path))}"

    lines = [
        "#!/bin/sh",
        "top=$(git rev-parse --show-toplevel 2>/dev/null) || top=$(pwd)",
    ]
    # A later mount covers an earlier one, so each entry narrows or reopens
    # what the entries before it set.
    # First, so that a checkout inside a hidden folder is still there.
    mounts = [
        f"--tmpfs {quote(str(path))}"
        if path.is_dir()
        else f"--ro-bind /dev/null {quote(str(path))}"
        for path in hidden_paths()
        if path.exists()
    ]
    mounts += [*(read_only(path) for path in checkouts), '--ro-bind "$top" "$top"']
    if directory is not None:
        lines += [
            f'own="$top"/{quote(directory)}' if directory else 'own="$top"',
            'mkdir -p "$own"',
            # A link would open whatever it leads to instead.
            '[ "$(cd "$own" && pwd -P)" = "$own" ] ||',
            '  { echo "The team\'s folder is reached through a link" >&2; exit 1; }',
            "git_dir=$(git rev-parse --path-format=absolute --git-common-dir)",
            # Made now, or worktrees made after the shell started would be
            # left open to it.
            'mkdir -p "$git_dir"/worktrees',
            # What git keeps for this checkout alone, where it is a worktree.
            "own_git=$(git rev-parse --absolute-git-dir)",
            '[ "$own_git" = "$git_dir" ] && own_git="$git_dir"/objects',
            # The file that says where a worktree's git directory is.
            'dot="$top"/.git; [ -f "$dot" ] || dot="$git_dir"/config',
            "hooks=$(git rev-parse --path-format=absolute --git-path hooks)",
        ]
        mounts.append('--bind "$own" "$own"')
        mounts += [
            f'--ro-bind-try "$top"/{quote(sub)} "$top"/{quote(sub)}'
            for sub in sub_team_directories
        ]
        # Committing writes the repository's git directory, but not what
        # decides which commands git runs and which checkout it works in:
        # the director's own git reads those too, outside any sandbox.
        mounts += [
            '--bind "$git_dir" "$git_dir"',
            '--ro-bind-try "$git_dir"/worktrees "$git_dir"/worktrees',
            '--bind "$own_git" "$own_git"',
            *(
                f'--ro-bind-try "${where}"/{name} "${where}"/{name}'
                for where, name in (
                    ("git_dir", "config"),
                    ("git_dir", "config.worktree"),
                    ("own_git", "config.worktree"),
                    ("own_git", "commondir"),
                    ("own_git", "gitdir"),
                )
            ),
            '--ro-bind "$dot" "$dot"',
            # The hooks git runs for every team, wherever the config has them.
            '--ro-bind-try "$hooks" "$hooks"',
        ]
        if not stay:
            mounts.append('--chdir "$own"')
    if merges is not None:
        # The files of a merge that does not go through by itself. What it
        # may change of them is checked when the merge is committed.
        mounts.append(f"--bind {quote(str(merges))} {quote(str(merges))}")
    mounts += map(read_only, private)
    # Last, so that no mount of a folder it is in uncovers it.
    if secret is not None:
        mounts.append(f"--ro-bind /dev/null {quote(str(secret))}")
    # The terminal as this session's controlling terminal, which the first
    # open of it by the session's leader makes it. bubblewrap, the leader
    # once it is started, opens none, and the shell inside is no leader: it
    # would have no /dev/tty, where the terminal tool has a command of several
    # lines report that it is over, and every such command would look
    # unfinished until its time is up.
    lines.append('if tty=$(tty 2>/dev/null); then : < "$tty"; fi')
    command = [
        f"exec {quote(bwrap)} --dev-bind / /",
        *(["--die-with-parent"] if die_with_parent else []),
        *([] if has_network() else ["--unshare-net"]),
        *mounts,
        f"-- {run}",
    ]
    lines.append(" \\\n  ".join(command))
    return "\n".join(lines) + "\n"


def write_shell(path: Path, script: str) -> None:
    """Store ``script`` as an executable, unless it is already there unchanged."""
    try:
        if path.read_text() == script:
            return
    except OSError:
        pass
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, script, mode=0o700)
