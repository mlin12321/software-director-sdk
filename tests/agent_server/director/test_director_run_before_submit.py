"""An IC runs the whole after work from below is merged, before it submits."""

from collections.abc import AsyncIterator
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from uuid import UUID

import pytest

from openhands.agent_server.director.service import DirectorService
from openhands.agent_server.director.tools import ReviewTeamTool, SubmitReviewTool
from openhands.sdk.event import ActionEvent
from openhands.tools.file_editor import FileEditorAction
from openhands.tools.terminal import TerminalAction
from tests.agent_server.director.conftest import (
    DONE,
    FakeLauncher,
    accept,
    api_submits,
    ic,
    node,
    split_root,
    started,
    use,
)


@pytest.fixture
async def service(repo: Path, launcher: FakeLauncher) -> AsyncIterator[DirectorService]:
    service = await started(repo, launcher, stall_poll=3600)
    await split_root(service)
    yield service
    await service.aclose()


def calls(service: DirectorService, conversation: str | None, tool: str, action: Any):
    service.team_activity.note_action(
        UUID(str(conversation)),
        cast(ActionEvent, SimpleNamespace(tool_name=tool, action=action)),
    )


async def test_a_submission_with_nothing_run_since_the_last_merge_is_refused(
    service: DirectorService, repo: Path
):
    calls(service, ic(service), "terminal", TerminalAction(command="ls"))
    service.team_activity._ran_at[str(ic(service))] -= timedelta(minutes=1)
    await api_submits(service, repo)
    assert node(service, "root").merged_at == ""
    accepted = await use(service, ic(service), ReviewTeamTool, accept())
    assert not accepted.is_error and node(service, "root").merged_at

    # It has a shell, and ran nothing since.
    edit = FileEditorAction(command="view", path=str(repo / "README.md"))
    calls(service, ic(service), "file_editor", edit)
    unrun = await use(service, ic(service), SubmitReviewTool, DONE)

    assert unrun.is_error and "you have run nothing since" in unrun.text

    calls(service, ic(service), "terminal", TerminalAction(command="make && ./app"))
    ran = await use(service, ic(service), SubmitReviewTool, DONE)

    # What holds it now is the team that still works, not the run.
    assert "run nothing since" not in ran.text
