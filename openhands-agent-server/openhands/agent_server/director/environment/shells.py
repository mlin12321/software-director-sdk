"""The shell of an agent's terminal, started again as it was given."""

from openhands.sdk.logger import get_logger
from openhands.tools.terminal.impl import TerminalExecutor
from openhands.tools.terminal.terminal.factory import create_terminal_session


logger = get_logger(__name__)


def has_exited(executor: TerminalExecutor) -> bool:
    """Whether the shell of a terminal that was given one has ended, as
    after an `exit` typed at it."""
    session = executor._session
    return session is not None and (session._closed or session.terminal.closed)


def start_again(executor: TerminalExecutor) -> bool:
    """Give a terminal a new shell of the kind it was started with.

    The terminal's own reset leaves the kind of session to auto-detection,
    which never starts the shell the terminal was given.

    Returns:
        Whether it has a new shell now.
    """
    old = executor._session
    if old is None or not executor.shell_path:
        return False
    new = create_terminal_session(
        work_dir=old.work_dir,
        username=old.username,
        no_change_timeout_seconds=old.no_change_timeout_seconds,
        terminal_type="subprocess",
        shell_path=executor.shell_path,
        env=executor._env,
        max_observation_wait_seconds=executor._max_observation_wait_seconds,
    )
    new.initialize()
    try:
        old.close()
    except Exception:
        logger.debug("The shell that is replaced did not close", exc_info=True)
    executor._session = new
    return True
