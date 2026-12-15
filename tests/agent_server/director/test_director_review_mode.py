"""Review mode: the IC of a team whose type says so reviews what the teams
below submit in a side conversation of its own, as it hands over in one."""

from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from uuid import UUID

import pytest

from openhands.agent_server.director.agent_types import (
    InvalidAgentType,
    TeamTemplate,
    read_type,
)
from openhands.agent_server.director.launch import StartedAgent
from openhands.agent_server.director.modes import InvalidMode, load_modes, read_mode
from openhands.agent_server.director.org import org_types_folders
from openhands.agent_server.director.org_store import review_mode_of
from openhands.agent_server.director.orgs import SHIPPED_MODES
from openhands.agent_server.director.service.team_type_service import (
    DIRECTOR_TOOL_NAMES,
)
from openhands.agent_server.director.tools.definition import (
    MsgTeamAction,
    MsgTeamTool,
    ReviewTeamTool,
    SubmitReviewTool,
)
from openhands.agent_server.director.tools.remote import list_tools
from openhands.sdk.conversation.state import ConversationExecutionStatus
from openhands.sdk.event import ActionEvent
from openhands.tools.file_editor import FileEditorAction
from openhands.tools.terminal import TerminalAction
from tests.agent_server.director.conftest import (
    DEFAULT_TYPE,
    DOCUMENTS,
    DONE,
    MODES,
    RESPONSIBILITIES,
    SHIPPED,
    STARTED_MODES,
    FakeLauncher,
    accept,
    api_submits,
    commit,
    ic,
    node,
    reject,
    requests,
    reviewer,
    split_root,
    use,
)


from openhands.agent_server.director.service import DirectorService  # isort: skip


def started_aside(launcher: FakeLauncher) -> list[Any]:
    return [start for start in launcher.derived if start.title.endswith(", review)")]


async def test_review_mode_is_a_side_conversation_of_the_ic_with_its_own_briefing(
    service: DirectorService, launcher: FakeLauncher, repo: Path
):
    await split_root(service)
    assert review_mode_of(node(service, "root")) is None

    await api_submits(service, repo)

    # It starts when work first waits for it, derived from the IC's own.
    [start] = started_aside(launcher)
    mode = review_mode_of(node(service, "root"))
    assert mode is not None and mode.conversation_id == str(start.conversation_id)
    assert str(start.parent_id) == ic(service)
    assert start.title == "Checkout (IC, review)"
    # It reads the team's checkout, where what is submitted is merged.
    assert start.checkout == node(service, "root").worktree_path
    briefing = start.task
    assert "in review mode" in briefing and "context of its own" in briefing
    # It is told what the team works to and what reviewing means for it,
    # not how the team works.
    assert "`review_team`:\n  - Review the diff" in briefing
    assert "Do the code work yourself" not in briefing
    assert "`msg_team`" not in briefing.split("</ORG_PROTOCOL>")[1]
    # The request follows the briefing, in the same conversation.
    [request] = requests(service, launcher)
    assert "Team 'API'" in request
    assert not any(
        "Review request" in text for text in launcher.messages_to(ic(service))
    )


async def test_every_review_of_a_team_is_asked_in_its_one_review_conversation(
    service: DirectorService, launcher: FakeLauncher, repo: Path
):
    await split_root(service)
    await api_submits(service, repo)
    commit(repo, "apps/web/page.tsx", "export {}\n")

    await use(service, ic(service, "apps.web"), SubmitReviewTool, DONE)

    assert len(started_aside(launcher)) == 1
    assert len(requests(service, launcher)) == 2


async def test_review_mode_has_the_tools_to_review_and_the_ic_does_not(
    service: DirectorService, launcher: FakeLauncher, repo: Path
):
    await split_root(service)
    await api_submits(service, repo)
    aside = reviewer(service)
    assert aside is not None

    offered = [tool.name for tool in list_tools(service, UUID(aside))]
    main = [tool.name for tool in list_tools(service, UUID(str(ic(service))))]
    other = await use(
        service, aside, MsgTeamTool, MsgTeamAction(team="apps.web", text="Go on.")
    )

    assert sorted(offered) == ["read_team_context", "review_team"]
    assert "review_team" not in main and "msg_team" in main
    assert other.is_error and "You are in review mode" in other.text


async def test_the_ic_is_told_what_its_review_mode_decided(
    service: DirectorService, launcher: FakeLauncher, repo: Path
):
    await split_root(service)
    await api_submits(service, repo)

    await use(service, ic(service), ReviewTeamTool, reject())

    sent_back = launcher.messages_to(ic(service))[-1]
    assert "In review mode you sent the work of 'API'" in sent_back
    assert "nothing is asked of you here" in sent_back

    await use(service, ic(service, "services.api"), SubmitReviewTool, DONE)
    await use(service, ic(service), ReviewTeamTool, accept())

    accepted = launcher.messages_to(ic(service))[-1]
    assert "In review mode you accepted the work of 'API'" in accepted
    assert "The task: done in the diff." in accepted
    assert "give the team its next task" in accepted


async def test_a_review_conversation_changes_no_file(
    service: DirectorService, launcher: FakeLauncher, repo: Path
):
    await split_root(service)
    await api_submits(service, repo)
    action = FileEditorAction(
        command="create", path=str(repo / "services/api/app.py"), file_text="x"
    )
    event = cast(ActionEvent, SimpleNamespace(tool_name="file_editor", action=action))

    refused = service.confinement.guard_action(UUID(str(reviewer(service))), event)

    assert refused is not None and "edits no files" in refused
    scope = service.confinement.scope_of(node(service, "root"), "ic", "review")
    assert scope.aside and not scope.writes and scope.checkout


async def test_work_is_not_accepted_unseen_and_the_reviewer_is_told_so_once(
    service: DirectorService, launcher: FakeLauncher, repo: Path
):
    await split_root(service)
    await api_submits(service, repo)
    aside = UUID(str(reviewer(service)))

    def calls(tool: str, action: Any) -> None:
        service.team_activity.note_action(
            aside, cast(ActionEvent, SimpleNamespace(tool_name=tool, action=action))
        )

    # Its calls are seen, and none of them looked at anything.
    calls("review_team", accept())
    unseen = await use(service, ic(service), ReviewTeamTool, accept())

    assert unseen.is_error and "read and run nothing" in unseen.text
    review = node(service, "services.api").review
    assert review is not None and review.state == "pending"

    # Once it has looked, the work is accepted.
    calls("terminal", TerminalAction(command="git diff --stat HEAD~1"))
    seen = await use(service, ic(service), ReviewTeamTool, accept())

    assert not seen.is_error


async def test_a_reviewer_that_cannot_look_is_believed_the_second_time(
    service: DirectorService, launcher: FakeLauncher, repo: Path
):
    await split_root(service)
    await api_submits(service, repo)
    service.team_activity.note_action(
        UUID(str(reviewer(service))),
        cast(ActionEvent, SimpleNamespace(tool_name="review_team", action=accept())),
    )

    first = await use(service, ic(service), ReviewTeamTool, accept())
    second = await use(service, ic(service), ReviewTeamTool, accept())

    assert first.is_error and not second.is_error


def test_a_look_counts_only_after_the_work_was_submitted(service: DirectorService):
    root = node(service, "root")
    conversation = UUID(str(ic(service)))
    activity = service.team_activity
    now = datetime.now(UTC)
    assert activity.looked_since(str(conversation), now) is None

    activity.note_action(
        conversation,
        cast(
            ActionEvent,
            SimpleNamespace(tool_name="terminal", action=TerminalAction(command="ls")),
        ),
    )

    assert root is not None
    assert activity.looked_since(str(conversation), now - timedelta(minutes=1))
    assert activity.looked_since(str(conversation), now + timedelta(minutes=1)) is False


async def test_a_review_mode_that_cannot_start_is_tried_once_more_and_then_lost(
    service: DirectorService,
    launcher: FakeLauncher,
    repo: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    await split_root(service)
    start_derived = launcher.start_derived
    tried: list[object] = []

    async def fails(*args: object, **kwargs: object) -> None:
        tried.append(args)
        raise RuntimeError("no room for it")

    monkeypatch.setattr(launcher, "start_derived", fails)

    await api_submits(service, repo)

    assert len(tried) == 2
    mode = review_mode_of(node(service, "root"))
    assert mode is not None and mode.status == "lost"
    told = launcher.messages_to(ic(service))[-1]
    assert "Your review mode could not be started" in told

    # The next work that is submitted starts another.
    monkeypatch.setattr(launcher, "start_derived", start_derived)
    commit(repo, "apps/web/page.tsx", "export {}\n")
    await use(service, ic(service, "apps.web"), SubmitReviewTool, DONE)

    again = review_mode_of(node(service, "root"))
    assert again is not None and again.conversation_id != mode.conversation_id
    assert again.status != "lost"
    [request] = requests(service, launcher)
    assert "Team 'Web'" in request


async def test_a_review_mode_that_starts_at_the_second_try_is_not_reported(
    service: DirectorService,
    launcher: FakeLauncher,
    repo: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    await split_root(service)
    start_derived = launcher.start_derived
    tried: list[object] = []

    async def fails_once(*args: Any, **kwargs: Any) -> StartedAgent:
        tried.append(args)
        if len(tried) == 1:
            raise RuntimeError("no room for it")
        return await start_derived(*args, **kwargs)

    monkeypatch.setattr(launcher, "start_derived", fails_once)

    await api_submits(service, repo)

    mode = review_mode_of(node(service, "root"))
    assert mode is not None and mode.status != "lost"
    assert len(requests(service, launcher)) == 1
    assert "could not be started" not in "".join(launcher.messages_to(ic(service)))


async def test_a_paused_org_pauses_a_review_and_it_goes_on_when_resumed(
    service: DirectorService, launcher: FakeLauncher, repo: Path
):
    await split_root(service)
    await api_submits(service, repo)
    aside = reviewer(service)
    assert aside is not None
    launcher.report(aside, ConversationExecutionStatus.RUNNING)
    await service.work_queue.settled()
    mode = review_mode_of(node(service, "root"))
    assert mode is not None and mode.status == "working"

    await service.org_run.pause()
    await service.work_queue.settled()

    assert UUID(aside) in launcher.paused
    told = await service.org_run.recovery()
    assert ("run_again", "Its IC in review mode runs again.") in [
        (item.kind, item.detail) for item in told.items
    ]

    await service.org_run.resume()
    await service.work_queue.settled()

    assert UUID(aside) in [conversation for conversation, _ in launcher.resumed]


def a_type(tmp_path: Path, text: str, name: str = "plain") -> TeamTemplate:
    path = tmp_path / f"{name}.yaml"
    path.write_text(text)
    return read_type(path, DIRECTOR_TOOL_NAMES, DOCUMENTS, RESPONSIBILITIES, MODES)


def shipped_yaml(name: str) -> str:
    [path] = [
        path for folder in org_types_folders() for path in folder.glob(f"{name}.yaml")
    ]
    return path.read_text()


WITH_MODE = """\
        modes:
            review:
"""


def test_a_type_that_gives_its_ic_no_review_mode_reviews_where_it_works(
    tmp_path: Path,
):
    text = shipped_yaml(DEFAULT_TYPE)
    assert WITH_MODE in text
    kind = SHIPPED[DEFAULT_TYPE]

    plain = a_type(tmp_path, text.replace(WITH_MODE, "").replace(DEFAULT_TYPE, "plain"))

    assert kind.names.reviews_in_mode and not plain.names.reviews_in_mode
    # Its one conversation has the tool and is told what reviewing means.
    assert plain.agents["ic"].only_in_modes == frozenset()
    assert "`review_team`" in plain.text_for("ic")
    assert kind.agents["ic"].only_in_modes == {"review_team"}
    assert "`review_team`" not in kind.text_for("ic")
    assert "`review_team`" in kind.text_for("ic", "review")
    # It still hands over in a mode: its responsibility brings that one.
    assert list(plain.agents["ic"].modes_held) == ["hand_over"]


def test_a_type_adds_the_tools_of_its_documents_to_a_mode():
    written = {name: found.written_with for name, found in DOCUMENTS.items()}
    researcher = SHIPPED["researcher"]

    # Its reviewer keeps the contracts as it accepts, so the tool works
    # where it reviews.
    assert researcher.names.reviews_in_mode
    assert researcher.mode_tools("ic", "review", written) == (
        "read_team_context",
        "review_team",
        "write_contracts",
    )
    assert "`write_contracts`" in researcher.text_for("ic", "review", written)
    assert SHIPPED[DEFAULT_TYPE].mode_tools("ic", "review", written) == (
        "read_team_context",
        "review_team",
    )
    # A mode names the documents that may be written in it; the tool of
    # each works there for a member that has it.
    assert SHIPPED[DEFAULT_TYPE].mode_tools("ic", "hand_over", written) == (
        "read_team_context",
        "hand_over",
        "write_spec",
        "write_contracts",
    )


def test_a_mode_is_only_for_a_member_that_has_its_tools(tmp_path: Path):
    text = shipped_yaml(DEFAULT_TYPE).replace(DEFAULT_TYPE, "plain")
    moved = text.replace(WITH_MODE, "").replace(
        "            - manager\n", "            - manager\n" + WITH_MODE, 1
    )
    assert moved != text

    with pytest.raises(InvalidAgentType, match="has a mode for review_team"):
        a_type(tmp_path, moved)
    with pytest.raises(InvalidAgentType, match="there is no mode named audit"):
        a_type(tmp_path, text.replace("            review:\n", "            audit:\n"))


def test_an_org_says_what_a_mode_is_in_a_file_of_its_own(tmp_path: Path):
    folder = tmp_path / "modes"
    folder.mkdir()
    (folder / "review.yaml").write_text(
        "description: Reviews.\ntitle: checking\n"
        "tools: [read_team_context, review_team, raise_escalation]\n"
        "only_here: [review_team]\ntext: Check the work.\n"
    )
    # A mode the director does not start is no mode, and neither is one
    # that names a tool the director does not have.
    (folder / "audit.yaml").write_text("description: Audits.\n")
    (folder / "hand_over.yaml").write_text("description: x\ntools: [no_such_tool]\n")

    modes = load_modes([SHIPPED_MODES, folder], DIRECTOR_TOOL_NAMES, STARTED_MODES)

    assert set(modes) == {"hand_over", "review"}
    assert modes["review"].called == "checking"
    assert modes["review"].said() == ("review", "Check the work.")
    assert "raise_escalation" in modes["review"].tools
    assert modes["hand_over"] == MODES["hand_over"]
    with pytest.raises(InvalidMode, match="`only_here` names review_team"):
        (folder / "review.yaml").write_text(
            "description: Reviews.\nonly_here: [review_team]\n"
        )
        read_mode(folder / "review.yaml", DIRECTOR_TOOL_NAMES, STARTED_MODES)
