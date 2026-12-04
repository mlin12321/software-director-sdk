"""An agent's shell, confined to the directory its team owns."""

import os
import subprocess
import time
from pathlib import Path

import pytest

from openhands.agent_server.director.sandbox import (
    command_script,
    find_bwrap,
    shell_script,
    write_shell,
)
from tests.agent_server.director.conftest import run_git


SHELLS = ".git/director-shells"
PRIVATE = ("director", "hooks")


def confined(
    repo: Path,
    directory: str | None,
    *,
    sub_teams: tuple[str, ...] = (),
    cwd: Path | None = None,
    checkouts: tuple[Path, ...] = (),
):
    """A function that runs a command in the confined shell of ``directory``."""
    bwrap = find_bwrap()
    if bwrap is None:
        pytest.skip("bubblewrap cannot make a sandbox on this machine")
    script = repo / SHELLS / f"{directory or 'none'}.sh".replace("/", "-")
    write_shell(
        script,
        shell_script(
            bwrap,
            "/bin/sh",
            checkouts=[repo, *checkouts],
            private=[repo / SHELLS],
            directory=directory,
            sub_team_directories=sub_teams,
        ),
    )

    def run(command: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [str(script), "-c", command],
            cwd=cwd or repo,
            capture_output=True,
            text=True,
            timeout=60,
        )

    return run


def test_a_shell_nothing_confines_still_starts_in_its_teams_directory(repo: Path):
    script = repo / SHELLS / "unconfined.sh"
    none = repo / SHELLS / "none.sh"
    private = [repo / SHELLS]
    write_shell(
        script,
        shell_script(
            None, "/bin/sh", directory="svc/api", checkouts=[repo], private=private
        ),
    )
    write_shell(
        none,
        shell_script(
            None, "/bin/sh", directory=None, checkouts=[repo], private=private
        ),
    )

    def at(shell: Path) -> str:
        ran = subprocess.run(
            [str(shell), "-c", "pwd"], cwd=repo, capture_output=True, text=True
        )
        return ran.stdout.strip()

    # The directory was not there: it is made, as under a sandbox.
    assert at(script) == str(repo.resolve() / "svc" / "api")
    # A shell that may write nothing stays where it was started.
    assert at(none) == str(repo.resolve())


def test_the_shell_writes_its_teams_directory_and_nothing_else_in_the_checkout(
    repo: Path,
):
    (repo / "svc" / "web").mkdir(parents=True)
    run = confined(repo, "svc/api")

    assert run("pwd").stdout.strip() == str(repo / "svc" / "api")
    assert run("echo x > pay.py").returncode == 0
    assert (repo / "svc" / "api" / "pay.py").read_text() == "x\n"

    for target in ("../web/page.tsx", "../../README.md", "../../new.txt"):
        refused = run(f"echo x > {target}")
        assert refused.returncode != 0 and "Read-only file system" in refused.stderr
    assert (repo / "README.md").read_text() == "hello\n"
    assert not (repo / "svc" / "web" / "page.tsx").exists()


def test_a_shell_that_writes_no_folder_still_writes_the_merges_it_finishes(
    repo: Path,
):
    """The member that reviews need not be the one that works: where a
    team only reviews a session's work, no member works at all."""
    bwrap = find_bwrap()
    if bwrap is None:
        pytest.skip("bubblewrap cannot make a sandbox on this machine")
    merges = repo / ".git" / "director-merging" / "root"
    others = repo / ".git" / "director-merging" / "other"
    for folder in (merges, others):
        folder.mkdir(parents=True)
        (folder / "page.tsx").write_text("<<<<<<< ours\n")
    script = repo / SHELLS / "reviewer.sh"
    write_shell(
        script,
        shell_script(
            bwrap,
            "/bin/sh",
            checkouts=[repo],
            private=[repo / SHELLS],
            directory=None,
            merges=merges,
        ),
    )

    def run(command: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [str(script), "-c", command], cwd=repo, capture_output=True, text=True
        )

    assert run(f"echo merged > {merges}/page.tsx").returncode == 0
    assert (merges / "page.tsx").read_text() == "merged\n"
    for target in (others / "page.tsx", repo / "README.md", repo / ".git" / "HEAD"):
        refused = run(f"echo x > {target}")
        assert refused.returncode != 0 and "Read-only file system" in refused.stderr


def test_the_shell_can_commit_but_not_change_its_own_confinement(repo: Path):
    run = confined(repo, "svc/api")

    committed = run("echo x > pay.py && git add pay.py && git commit -qm pay")

    assert committed.returncode == 0, committed.stderr
    assert "pay" in run_git(repo, "log", "--format=%s", "-1")
    assert run(f"echo x >> {repo / SHELLS / 'svc-api.sh'}").returncode != 0


def test_a_directory_handed_to_a_sub_team_is_closed_to_the_team_above(repo: Path):
    (repo / "svc" / "api").mkdir(parents=True)
    run = confined(repo, "", sub_teams=("svc/api",))

    assert run("echo x > top.txt && echo x > svc/other.txt").returncode == 0
    assert run("echo x > svc/api/pay.py").returncode != 0


def test_a_shell_without_a_directory_writes_nowhere_in_the_checkout(repo: Path):
    run = confined(repo, None)

    assert run("pwd").stdout.strip() == str(repo)
    assert run("echo x > note.txt").returncode != 0
    assert run("git commit -q --allow-empty -m no").returncode != 0


def test_files_outside_the_checkouts_stay_writable(repo: Path, tmp_path: Path):
    outside = tmp_path / "scratch.txt"

    assert confined(repo, "svc/api")(f"echo x > {outside}").returncode == 0
    assert outside.read_text() == "x\n"


def test_in_a_worktree_the_shell_writes_that_worktrees_directory(
    repo: Path, tmp_path: Path
):
    worktrees = tmp_path / "worktrees"
    worktree = worktrees / "web" / "repo"
    run_git(repo, "worktree", "add", "--quiet", "-b", "web", str(worktree))
    run = confined(repo, "apps/web", cwd=worktree, checkouts=(worktrees,))

    assert run("pwd").stdout.strip() == str(worktree / "apps" / "web")
    done = run("echo x > page.tsx && git add page.tsx && git commit -qm page")
    assert done.returncode == 0, done.stderr
    assert run(f"echo x > {worktree / 'README.md'}").returncode != 0
    assert run(f"echo x > {repo / 'README.md'}").returncode != 0


def test_an_unchanged_script_is_not_rewritten(repo: Path):
    script = repo / SHELLS / "a.sh"
    write_shell(script, "#!/bin/sh\n")
    written = script.stat().st_mtime_ns

    write_shell(script, "#!/bin/sh\n")

    assert script.stat().st_mtime_ns == written
    assert script.stat().st_mode & 0o777 == 0o700


def test_an_agents_whole_process_ends_with_the_server_and_a_shell_does_not(
    repo: Path,
):
    private = [repo / ".git" / "director-shells"]

    command = command_script(
        "/usr/bin/bwrap", directory="api", checkouts=[repo], private=private
    )
    shell = shell_script(
        "/usr/bin/bwrap",
        "/bin/bash",
        directory="api",
        checkouts=[repo],
        private=private,
    )
    unconfined = command_script(
        None, directory="api", checkouts=[repo], private=private
    )

    assert "--die-with-parent" in command
    assert "--die-with-parent" not in shell
    assert "--die-with-parent" not in unconfined


def test_the_shell_cannot_change_what_git_runs_or_what_the_director_keeps(
    repo: Path, tmp_path: Path
):
    git_dir = repo / ".git"
    (git_dir / "director").mkdir()
    secret = tmp_path / "director.json"
    secret.write_text('{"tool_key": "k"}')
    bwrap = find_bwrap()
    if bwrap is None:
        pytest.skip("bubblewrap cannot make a sandbox on this machine")
    script = repo / SHELLS / "held.sh"
    write_shell(
        script,
        shell_script(
            bwrap,
            "/bin/sh",
            checkouts=[repo],
            private=[repo / SHELLS, *(git_dir / name for name in PRIVATE)],
            secret=secret,
            directory="svc/api",
        ),
    )

    def run(command: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [str(script), "-c", command], cwd=repo, capture_output=True, text=True
        )

    assert run(f"echo x > {git_dir}/hooks/post-commit").returncode != 0
    # Nor what says which commands git runs and where it works: the
    # director's own git reads it outside the sandbox.
    assert run("git config core.worktree /elsewhere").returncode != 0
    assert run("git commit -q --allow-empty -m still").returncode == 0
    assert run(f"echo x > {git_dir}/director/state.db").returncode != 0
    assert run(f"cat {secret}").stdout == ""
    assert secret.read_text() == '{"tool_key": "k"}'


def test_the_top_team_reads_no_key_and_writes_no_hook_inside_its_own_folder(
    repo: Path,
):
    # The server started in the repository keeps its key there.
    secret = repo / "workspace" / "director.json"
    secret.parent.mkdir()
    secret.write_text('{"tool_key": "k"}')
    (repo / ".husky").mkdir()
    subprocess.run(["git", "config", "core.hooksPath", ".husky"], cwd=repo, check=True)
    bwrap = find_bwrap()
    if bwrap is None:
        pytest.skip("bubblewrap cannot make a sandbox on this machine")
    script = repo / SHELLS / "top.sh"
    write_shell(
        script,
        shell_script(
            bwrap,
            "/bin/sh",
            checkouts=[repo],
            private=[repo / SHELLS],
            secret=secret,
            directory="",
        ),
    )

    def run(command: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [str(script), "-c", command], cwd=repo, capture_output=True, text=True
        )

    assert run(f"cat {secret}").stdout == ""
    assert run("echo x > .husky/pre-commit").returncode != 0
    assert run("echo x > top.txt").returncode == 0


def test_a_shell_sees_no_process_of_another_agent(repo: Path):
    (repo / "svc" / "api").mkdir(parents=True)
    run = confined(repo, "svc/api")

    # This process stands for another agent's, with a token in its
    # environment. The sandbox's user namespace is what keeps it out.
    assert run(f"cat /proc/{os.getpid()}/environ").returncode != 0
    assert run("cat /proc/self/environ").returncode == 0


def test_a_worktrees_shell_cannot_point_it_or_another_at_another_repository(
    repo: Path, tmp_path: Path
):
    for name in ("mine", "other"):
        subprocess.run(
            ["git", "worktree", "add", "-q", "-b", name, str(tmp_path / name)],
            cwd=repo,
            check=True,
        )
    mine = tmp_path / "mine"
    run = confined(repo, "", cwd=mine, checkouts=(mine, tmp_path / "other"))
    kept = repo / ".git" / "worktrees"

    assert run("echo 'gitdir: /elsewhere' > .git").returncode != 0
    assert run(f"echo /elsewhere > {kept}/mine/commondir").returncode != 0
    assert run(f"echo /elsewhere > {kept}/other/commondir").returncode != 0
    assert run("git config core.worktree /elsewhere").returncode != 0
    (mine / "new.py").write_text("x")
    assert run("git add new.py && git commit -q -m mine").returncode == 0


def test_a_worktree_made_after_a_shell_started_is_closed_to_it(
    repo: Path, tmp_path: Path
):
    (repo / "svc" / "api").mkdir(parents=True)
    assert not (repo / ".git" / "worktrees").exists()
    confined(repo, "svc/api")
    later = repo / ".git" / "worktrees" / "later" / "commondir"
    shell = subprocess.Popen(
        [
            str(repo / SHELLS / "svc-api.sh"),
            "-c",
            f"sleep 2; echo /elsewhere > {later}",
        ],
        cwd=repo,
        stderr=subprocess.PIPE,
    )
    time.sleep(1)

    subprocess.run(
        ["git", "worktree", "add", "-q", "-b", "later", str(tmp_path / "later")],
        cwd=repo,
        check=True,
    )

    assert shell.wait(timeout=30) != 0
    assert later.read_text().strip() != "/elsewhere"


def test_a_teams_folder_that_is_a_link_opens_nothing(repo: Path):
    (repo / "svc" / "web").mkdir(parents=True)
    (repo / "svc" / "api").symlink_to("web")
    run = confined(repo, "svc/api")

    assert run("echo x > main.py").returncode != 0
    assert not (repo / "svc" / "web" / "main.py").exists()


def test_what_the_operator_hides_is_empty_to_a_shell_and_a_checkout_in_it_is_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    kept = tmp_path / "kept"
    repo = kept / "run" / "repo"
    repo.mkdir(parents=True)
    run_git(repo, "init", "-q", "-b", "main")
    run_git(repo, "commit", "-q", "--allow-empty", "-m", "start")
    (kept / "answers.json").write_text("the answers")
    key = tmp_path / "key.txt"
    key.write_text("a key")
    monkeypatch.setenv("DIRECTOR_SANDBOX_HIDE", f"{kept}{os.pathsep}{key}")
    run = confined(repo, "")

    assert run(f"cat {kept}/answers.json").returncode != 0
    assert run(f"cat {key}").stdout == ""
    assert run("echo mine > note.txt && cat note.txt").stdout == "mine\n"
    assert (repo / "note.txt").read_text() == "mine\n"


def test_a_shell_without_a_network_reaches_nothing_but_a_socket_file(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import socket
    import threading

    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    port = listener.getsockname()[1]
    by_file = socket.socket(socket.AF_UNIX)
    by_file.bind(str(tmp_path / "s"))
    by_file.listen()

    def greet() -> None:
        conn, _ = by_file.accept()
        conn.sendall(b"hello")
        conn.close()

    threading.Thread(target=greet, daemon=True).start()
    connect = (
        'python3 -c "import socket,sys; s=socket.socket(socket.{family}); '
        's.settimeout(5); s.connect({where}); print(s.recv(5).decode())"'
    )
    by_port = connect.format(family="AF_INET", where=f"('127.0.0.1', {port})")
    by_path = connect.format(family="AF_UNIX", where=repr(str(tmp_path / "s")))

    assert (
        confined(repo, "")(
            by_port.replace("print(s.recv(5).decode())", "print('in')")
        ).stdout
        == "in\n"
    )
    monkeypatch.setenv("DIRECTOR_SANDBOX_NETWORK", "off")
    run = confined(repo, "")
    assert run(by_port).returncode != 0
    assert run(by_path).stdout == "hello\n"


def test_a_shell_started_on_a_terminal_has_it_as_dev_tty(repo: Path):
    """The terminal tool starts the shell in a session of its own on a
    terminal, and has a command of several lines report its end to /dev/tty."""
    import pty

    confined(repo, "")("true")  # writes the script
    script = repo / SHELLS / "none.sh"
    master, slave = pty.openpty()
    try:
        done = subprocess.run(
            [str(script), "-c", "echo reached > /dev/tty"],
            cwd=repo,
            stdin=slave,
            stdout=slave,
            stderr=slave,
            preexec_fn=os.setsid,
            timeout=60,
        )
        time.sleep(0.2)
        seen = os.read(master, 4000).decode()
    finally:
        os.close(slave)
        os.close(master)
    assert done.returncode == 0, seen
    assert "reached" in seen
