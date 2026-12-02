"""What the IC above sees of what the teams below it are doing."""

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from uuid import UUID

import pytest
from pydantic import BaseModel

from openhands.agent_server.director.service import DirectorService
from openhands.agent_server.director.service.team_activity_service import WINDOW
from openhands.agent_server.director.tools import (
    MsgTeamTool,
    ReadTeamActivityTool,
)
from openhands.agent_server.director.tools.definition import (
    MsgTeamAction,
    ReadTeamActivityAction,
)
from openhands.sdk.conversation.state import ConversationExecutionStatus
from openhands.sdk.event import ActionEvent
from tests.agent_server.director.conftest import (
    FakeLauncher,
    commit,
    create,
    ic,
    manager,
    node,
    split_root,
    started_with_server,
    use,
)


API, WEB = "services.api", "apps.web"


class Ran(BaseModel):
    command: str


@dataclass
class Clock:
    now: datetime = field(default_factory=lambda: datetime(2026, 11, 14, tzinfo=UTC))

    def __call__(self) -> datetime:
        return self.now

    def passes(self, minutes: int) -> None:
        self.now += timedelta(minutes=minutes)


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
async def service(repo: Path, launcher: FakeLauncher, clock: Clock):
    """An org of API and Web whose timer never fires by itself."""
    service = await started_with_server(repo, launcher, clock=clock, stall_poll=3600)
    await split_root(service)
    yield service
    await service.aclose()


def calls(
    launcher: FakeLauncher, conversation: str | None, tool: str, action: Any
) -> list[str | None]:
    """An agent is about to make a call: every guard is asked, as the
    server asks them."""
    event = cast(ActionEvent, SimpleNamespace(tool_name=tool, action=action))
    return [guard(UUID(conversation or ""), event) for guard in list(launcher.guards)]


async def activity(
    service: DirectorService, team: str | None = None
) -> dict[str, dict[str, Any]]:
    seen = await use(
        service, ic(service), ReadTeamActivityTool, ReadTeamActivityAction(team=team)
    )
    assert not seen.is_error, seen.text
    return {
        each["team_id"].split("@")[0]: each for each in json.loads(seen.text)["teams"]
    }


async def test_the_ic_above_sees_the_calls_a_team_made_and_what_it_holds(
    service: DirectorService, launcher: FakeLauncher, clock: Clock
):
    api = node(service, API)
    checkout = Path(api.worktree_path)
    commit(checkout, "services/api/main.py", "one")
    (checkout / "services/api/draft.py").write_text("two")
    calls(launcher, ic(service, API), "terminal", Ran(command="pytest  -q\n tests"))
    calls(launcher, ic(service, API), "file_editor", create("services/api/draft.py"))
    launcher.report(str(ic(service, API)), ConversationExecutionStatus.RUNNING)
    clock.passes(7)

    seen = await activity(service)

    assert set(seen) == {API, WEB}
    assert seen[API]["calls_since_then"][0] == "terminal(pytest -q tests)"
    assert seen[API]["calls_since_then"][1].startswith("file_editor(")
    assert seen[API]["calls_seen"] == 2
    assert seen[API]["minutes_since_last_call"] == 7
    assert seen[API]["in_a_turn"] is True
    assert seen[API]["uncommitted"] == ["services/api/draft.py"]
    assert seen[API]["last_commit"]
    assert seen[WEB]["calls_since_then"] == [] and seen[WEB]["calls_seen"] == 0
    assert seen[WEB]["minutes_since_last_call"] is None


async def test_only_the_last_calls_are_kept_and_all_are_counted(
    service: DirectorService, launcher: FakeLauncher
):
    for number in range(WINDOW + 5):
        calls(launcher, ic(service, API), "terminal", Ran(command=f"make {number}"))

    seen = (await activity(service, API))[API]

    assert seen["calls_seen"] == WINDOW + 5
    assert len(seen["calls_since_then"]) == WINDOW
    assert seen["calls_since_then"][-1] == f"terminal(make {WINDOW + 4})"


async def test_keeping_a_call_refuses_nothing_and_keeps_no_stranger(
    service: DirectorService, launcher: FakeLauncher
):
    stranger = "00000000-0000-0000-0000-00000000abcd"

    refused = service.team_activity.note_action(
        UUID(str(ic(service, API))),
        cast(
            ActionEvent,
            SimpleNamespace(tool_name="terminal", action=Ran(command="ls")),
        ),
    )
    calls(launcher, stranger, "terminal", Ran(command="ls"))

    assert refused is None
    assert stranger not in service.team_activity._calls


async def test_it_says_how_long_ago_the_ic_above_wrote_to_a_team(
    service: DirectorService, clock: Clock
):
    before = (await activity(service, API))[API]
    await use(service, ic(service), MsgTeamTool, MsgTeamAction(team=API, text="Go on."))
    clock.passes(3)

    after = (await activity(service, API))[API]

    assert before["minutes_since_you_wrote_to_it"] is None
    assert after["minutes_since_you_wrote_to_it"] == 3


async def test_only_the_member_that_has_the_tool_sees_and_only_teams_below(
    service: DirectorService,
):
    by_manager = await use(
        service, manager(service), ReadTeamActivityTool, ReadTeamActivityAction()
    )
    not_below = await use(
        service,
        ic(service, API),
        ReadTeamActivityTool,
        ReadTeamActivityAction(team=WEB),
    )
    none_below = await use(
        service, ic(service, API), ReadTeamActivityTool, ReadTeamActivityAction()
    )

    assert by_manager.is_error and not_below.is_error and none_below.is_error


async def test_a_second_look_shows_only_what_the_team_did_since_the_first(
    service: DirectorService, launcher: FakeLauncher, clock: Clock
):
    calls(launcher, ic(service, API), "terminal", Ran(command="make one"))
    first = (await activity(service, API))[API]
    clock.passes(4)
    again = (await activity(service, API))[API]
    calls(launcher, ic(service, API), "terminal", Ran(command="make two"))
    later = (await activity(service, API))[API]

    assert first["calls_since_then"] == ["terminal(make one)"]
    assert first["calls_since_you_last_looked"] is None
    assert again["calls_since_then"] == [] and again["calls_since_you_last_looked"] == 0
    assert again["minutes_since_you_last_looked"] == 4
    assert later["calls_since_then"] == ["terminal(make two)"]
    assert later["calls_seen"] == 2
