"""DirectorService running an org through a launcher."""

import os
import shutil
import subprocess
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from uuid import UUID, uuid4

import pytest

from openhands.agent_server.director import agent_actions
from openhands.agent_server.director.environment import shells
from openhands.agent_server.director.environment.git.cli import common_dir
from openhands.agent_server.director.environment.git.git_store import ORG_REF
from openhands.agent_server.director.headline import TeamSummary
from openhands.agent_server.director.models import (
    CreateOrgRequest,
    RouteMessageRequest,
    SplitChild,
)
from openhands.agent_server.director.org_store import AGENT_LOST, team_id_of
from openhands.agent_server.director.service import (
    DirectorService,
)
from openhands.agent_server.director.tools.definition import DIRECTOR_TOOLS
from openhands.sdk import LLM, Agent
from openhands.sdk.conversation.request import AgentLaunchAdditions
from openhands.sdk.conversation.state import ConversationExecutionStatus
from openhands.sdk.errors import Conflict, NotFound, Unavailable, Unprocessable
from openhands.sdk.event import ActionEvent
from openhands.sdk.tool import Action
from openhands.sdk.tool.registry import list_registered_tools
from openhands.sdk.tool.spec import Tool
from openhands.tools.apply_patch.definition import ApplyPatchAction
from openhands.tools.file_editor.definition import FileEditorAction
from openhands.tools.gemini.read_file.definition import ReadFileAction
from openhands.tools.glob.definition import GlobAction
from openhands.tools.grep.definition import GrepAction
from openhands.tools.terminal.definition import TerminalAction
from openhands.tools.terminal.impl import TerminalExecutor
from tests.agent_server.director.conftest import (
    MANAGER_ROLE,
    ORG_PROTOCOL,
    SHIPPED,
    FakeLauncher,
    agent_conversation,
    as_proposed,
    attempt,
    create,
    division_lead_of,
    landed,
    node,
    root_conversation,
    run_git,
    session_contracts,
    session_spec,
    shipped,
    shipped_tools,
    tasked,
)
from tests.agent_server.director.document_tools import (
    report,
)


@pytest.fixture
async def service(repo: Path, launcher: FakeLauncher) -> AsyncIterator[DirectorService]:
    service = DirectorService(repo, save_delay=0, run_limit_retry=0)
    await service.start(launcher)
    yield service
    await service.aclose()


def org_request(repo: Path, **conversation) -> CreateOrgRequest:
    return CreateOrgRequest(
        title="Checkout",
        task="Build the checkout flow\nwith tests",
        conversation=root_conversation(repo).model_copy(update=conversation),
    )


async def test_starting_an_org_runs_a_root_team_briefed_with_the_task(
    service: DirectorService, launcher: FakeLauncher, repo: Path
):
    opened = await service.session_lifecycle.create_org(org_request(repo))
    await service.work_queue.settled()

    root = service.org_load.org.team("root")
    assert root is not None
    assert (root.parent_id, root.title) == (None, "Checkout")
    assert root.boundary.path == ""
    assert root.summary == "Build the checkout flow"
    # Its agents are at its place in the session the task opened.
    top = node(service, "root")
    assert top.id == f"root@{opened.session.id}" == opened.session.teams[0].id
    ic = opened.conversation_id
    assert [(agent.role, agent.conversation_id) for agent in top.agents] == [("ic", ic)]

    assert launcher.root is not None
    assert str(launcher.root.conversation_id) == ic
    assert launcher.root_tools == list(shipped_tools("ic"))
    assert (launcher.root_title, launcher.root.autotitle) == (
        "Checkout (IC)",
        False,
    )
    [briefing] = launcher.messages_to(ic)
    assert "IC" in briefing and "Build the checkout flow\nwith tests" in briefing
    # A team has no Manager until something is sent to it.
    assert launcher.derived == []

    manager = await woken_manager(service)
    [manager_start] = launcher.derived
    assert (str(manager_start.parent_id), str(manager_start.conversation_id)) == (
        ic,
        manager,
    )
    assert manager_start.isolation == "shared"
    # Its part in the org is in its briefing, not in its system prompt.
    assert shipped(MANAGER_ROLE) in manager_start.task
    assert ORG_PROTOCOL in manager_start.task
    assert "Manager" in manager_start.task
    assert "Build the checkout flow\nwith tests" in manager_start.task
    assert "Look in on your team." in launcher.messages_to(manager)[-1]


async def test_what_the_caller_appends_to_the_system_prompt_is_left_as_it_is(
    service: DirectorService, launcher: FakeLauncher, repo: Path
):
    await service.session_lifecycle.create_org(
        org_request(
            repo,
            agent_launch_additions=AgentLaunchAdditions(
                system_message_suffix_append="Prefer small commits."
            ),
        )
    )

    assert launcher.root is not None and launcher.root.agent_launch_additions
    suffix = launcher.root.agent_launch_additions.system_message_suffix_append
    # The org adds nothing to an agent's system prompt: how the org works
    # is said in the briefing.
    assert suffix == "Prefer small commits."
    await service.work_queue.settled()
    briefing = launcher.messages_to(str(launcher.root.conversation_id))[0]
    assert ORG_PROTOCOL in briefing


def test_every_tool_a_shipped_type_gives_a_member_can_be_started_and_called():
    registered = set(list_registered_tools())
    for template in SHIPPED.values():
        for member in template.agents.values():
            given = {*member.tools, *member.lead_tools}
            # A tool an agent is given and the server cannot find stops its
            # first turn; one that is not the director's cannot be called by
            # an agent that runs its own tools.
            assert given <= registered
            assert given <= set(DIRECTOR_TOOLS)


async def test_a_manager_derived_from_its_ic_gets_its_own_tools_in_their_place(
    service: DirectorService, launcher: FakeLauncher, repo: Path
):
    await service.session_lifecycle.create_org(org_request(repo))
    await service.work_queue.settled()
    await woken_manager(service)
    [manager_start] = launcher.derived
    assert manager_start.adapt_agent is not None
    ic_agent = Agent(
        llm=LLM(model="gpt-4o", usage_id="test-llm"),
        tools=[
            Tool(name="terminal", params={"shell": "/bin/sh"}),
            *(Tool(name=name) for name in shipped_tools("ic")),
        ],
    )

    adapted = manager_start.adapt_agent(ic_agent)

    names = [tool.name for tool in adapted.tools]
    assert names[0] == "terminal"
    assert sorted(names[1:]) == sorted(shipped_tools("manager"))
    assert adapted.tools[0].params == {"shell": "/bin/sh"}


def test_an_ic_is_not_told_what_only_a_manager_does():
    assert "approve_teams" not in ORG_PROTOCOL and "prune_team" not in ORG_PROTOCOL
    assert "approve_teams" in shipped(MANAGER_ROLE) and "prune_team" in shipped(
        MANAGER_ROLE
    )
    # What an IC needs before its first event is still there.
    for tool in ("write_spec", "submit_review", "propose_teams", "raise_escalation"):
        assert tool in ORG_PROTOCOL


async def test_a_team_started_again_is_briefed_with_what_it_reported(
    service: DirectorService, launcher: FakeLauncher, repo: Path
):
    await service.session_lifecycle.create_org(org_request(repo))
    await service.work_queue.settled()
    await woken_manager(service)
    root = node(service, "root")
    report(service, root, "manager", "The API team needs a schema first.")

    briefing, _ = service.member_start.briefing(root, "ic", "Build")

    assert "Manager, " in briefing
    assert "The API team needs a schema first." in briefing
    [first] = launcher.messages_to(agent_conversation(root, "ic"))
    assert "reported so far" not in first


async def test_a_director_has_one_org(service: DirectorService, repo: Path):
    await service.session_lifecycle.create_org(org_request(repo))

    with pytest.raises(Conflict):
        await service.session_lifecycle.create_org(org_request(repo))


def other_repository(tmp_path: Path) -> Path:
    """A git repository that is not the one the server was started for."""
    other = tmp_path / "other"
    (other / "src").mkdir(parents=True)
    run_git(other, "init", "--quiet", "--initial-branch=main")
    run_git(other, "config", "user.name", "Test")
    run_git(other, "config", "user.email", "test@example.invalid")
    run_git(other, "commit", "--quiet", "--allow-empty", "-m", "init")
    return other


async def test_an_org_lives_in_the_repository_its_first_conversation_is_opened_in(
    repo: Path, tmp_path: Path, launcher: FakeLauncher
):
    other = other_repository(tmp_path)
    remembered = tmp_path / "state" / "director.json"
    first = DirectorService(repo, save_delay=0, remembered=remembered)
    await first.start(launcher)
    before = first.org_run.summary().repo_path
    routed = await first.session_lifecycle.route_message(
        RouteMessageRequest(
            text="Build it", conversation=root_conversation(other / "src")
        )
    )
    await first.work_queue.settled()
    await first.aclose()

    assert (before, first.org_run.summary().repo_path) == (str(repo), str(other))
    assert routed.started_org
    assert run_git(other, "rev-parse", ORG_REF).strip()
    with pytest.raises(subprocess.CalledProcessError):
        run_git(repo, "rev-parse", "--verify", "--quiet", ORG_REF)

    # The server starts again where it was started before.
    second = DirectorService(repo, save_delay=0, remembered=remembered)
    await second.start(launcher)
    try:
        again = await second.session_lifecycle.route_message(
            RouteMessageRequest(text="And tests", path=str(other / "src"))
        )
        await second.work_queue.settled()
    finally:
        await second.aclose()

    assert second.org_run.summary().repo_path == str(other)
    assert again.conversation_id != routed.conversation_id
    assert "And tests\n\n(The human sent this from src.)" in (launcher.derived[-1].task)


async def test_a_first_message_takes_up_the_org_saved_where_it_is_sent_from(
    repo: Path, tmp_path: Path, launcher: FakeLauncher
):
    other = other_repository(tmp_path)
    there = DirectorService(other, save_delay=0)
    await there.start(launcher)
    opened = await there.session_lifecycle.create_org(org_request(other))
    await there.work_queue.settled()
    await there.aclose()

    service = DirectorService(repo, save_delay=0)
    await service.start(launcher)
    try:
        routed = await service.session_lifecycle.route_message(
            RouteMessageRequest(
                text="Add refunds", conversation=root_conversation(other)
            )
        )
        await service.work_queue.settled()
    finally:
        await service.aclose()

    assert not routed.started_org
    assert routed.conversation_id != opened.conversation_id
    assert routed.node_id.startswith("root@")
    assert routed.node_id != opened.session.teams[0].id
    assert "Add refunds" in launcher.messages_to(routed.conversation_id)[-1]
    assert launcher.root is not None
    assert launcher.root.conversation_id == UUID(routed.conversation_id)


async def test_an_org_started_where_one_is_saved_takes_that_org_up(
    repo: Path, tmp_path: Path, launcher: FakeLauncher
):
    other = other_repository(tmp_path)
    there = DirectorService(other, save_delay=0)
    await there.start(launcher)
    first = await there.session_lifecycle.create_org(org_request(other))
    there.org_load.org.update_team("root", title="Shop")
    await there.work_queue.settled()
    await there.aclose()

    service = DirectorService(repo, save_delay=0)
    await service.start(launcher)
    try:
        opened = await service.session_lifecycle.create_org(org_request(other))
        await service.work_queue.settled()
        root = service.org_load.org.team("root")
        sessions = [session.id for session in service.org_load.org.sessions()]
    finally:
        await service.aclose()

    # The org that was there is as it was, with one more session in it.
    assert root is not None and root.title == "Shop"
    assert opened.session.id != first.session.id and opened.session.id in sessions


async def test_an_org_is_not_started_outside_a_git_repository(
    service: DirectorService, repo: Path, tmp_path: Path
):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()

    with pytest.raises(Unavailable, match="elsewhere"):
        await service.session_lifecycle.create_org(org_request(elsewhere))

    assert service.org_load.org.root_id is None
    assert service.org_run.summary().repo_path == str(repo)


async def test_an_org_cannot_run_in_docker(service: DirectorService, repo: Path):
    with pytest.raises(Unprocessable):
        await service.session_lifecycle.create_org(
            org_request(repo, conversation_runtime="docker")
        )


async def test_an_org_needs_a_git_repository(tmp_path: Path, launcher: FakeLauncher):
    service = DirectorService(tmp_path)
    await service.start(launcher)
    try:
        with pytest.raises(Unavailable):
            await service.session_lifecycle.create_org(org_request(tmp_path))
    finally:
        await service.aclose()


async def test_an_org_cannot_be_started_before_the_director_runs(repo: Path):
    with pytest.raises(Unavailable):
        await DirectorService(repo).session_lifecycle.create_org(org_request(repo))


async def test_no_org_is_left_when_its_root_agent_cannot_start(
    service: DirectorService, launcher: FakeLauncher, repo: Path
):
    launcher.root_error = Unprocessable("An org cannot be led by an ACP agent")

    with pytest.raises(Unprocessable):
        await service.session_lifecycle.create_org(org_request(repo))

    assert service.org_load.org.root_id is None
    assert service.org_run.summary().node_count == 0


async def test_a_team_works_while_an_agent_runs_and_is_blocked_by_a_failed_one(
    service: DirectorService, launcher: FakeLauncher, repo: Path
):
    opened = await service.session_lifecycle.create_org(org_request(repo))
    await service.work_queue.settled()
    ic = opened.conversation_id

    def state() -> tuple[str, list[str]]:
        top = node(service, "root")
        return top.status, [agent.status for agent in top.agents]

    launcher.report(ic, ConversationExecutionStatus.RUNNING)
    assert state() == ("working", ["working"])
    launcher.report(ic, ConversationExecutionStatus.FINISHED)
    assert state() == ("idle", ["idle"])
    launcher.report(ic, ConversationExecutionStatus.ERROR)
    assert state() == ("blocked", ["blocked"])


async def test_the_manager_starts_once_the_server_has_room(
    service: DirectorService, launcher: FakeLauncher, repo: Path
):
    launcher.full_for = 2

    await service.session_lifecycle.create_org(org_request(repo))
    await service.work_queue.settled()
    manager = await woken_manager(service)

    assert [str(start.conversation_id) for start in launcher.derived] == [manager]


async def test_the_org_is_saved_and_comes_back_with_its_conversations(
    repo: Path, launcher: FakeLauncher
):
    first = DirectorService(repo, save_delay=0)
    await first.start(launcher)
    opened = await first.session_lifecycle.create_org(org_request(repo))
    await first.work_queue.settled()
    manager = await woken_manager(first)
    await first.aclose()
    ic = opened.conversation_id
    assert run_git(repo, "status", "--porcelain") == ""
    assert run_git(repo, "rev-parse", ORG_REF).strip()

    # The Manager's conversation was deleted while the server was down.
    del launcher.known[UUID(manager)]
    launcher.known[UUID(ic)] = ConversationExecutionStatus.RUNNING
    second = DirectorService(repo, save_delay=0)
    await second.start(launcher)
    try:
        loaded = node(second, "root")
        await second.work_queue.settled()
        resynced = node(second, "root")
    finally:
        await second.aclose()

    assert loaded.id == opened.session.teams[0].id
    assert agent_conversation(loaded, "ic") == ic
    assert [agent.status for agent in resynced.agents] == ["working", AGENT_LOST]
    assert resynced.status == "working"


async def test_the_humans_answer_reaches_the_team_that_raised_the_escalation(
    service: DirectorService, launcher: FakeLauncher, repo: Path
):
    opened = await service.session_lifecycle.create_org(org_request(repo))
    top = opened.session.teams[0].id
    service.org_load.org.raise_escalation(
        top, "jwt", kind="design_decision", title="JWT or opaque tokens?"
    )

    answered = service.org_run.answer_escalation(top, "jwt", "Opaque tokens.")
    await service.work_queue.settled()

    assert answered.escalations == []
    assert service.org_load.org.escalations() == []
    answer = launcher.messages_to(opened.conversation_id)[-1]
    assert "JWT or opaque tokens?" in answer and "Opaque tokens." in answer


async def test_an_escalation_a_team_still_holds_cannot_be_answered_by_the_human(
    service: DirectorService, repo: Path
):
    await service.session_lifecycle.create_org(org_request(repo))
    await service.work_queue.settled()
    await split_root(service, API)
    api = node(service, "services.api").id
    service.org_load.org.raise_escalation(
        api, "schema", kind="design_decision", title="Which schema?"
    )

    with pytest.raises(Conflict):
        service.org_run.answer_escalation(api, "schema", "v2")
    with pytest.raises(NotFound):
        service.org_run.answer_escalation(api, "nothing", "v2")

    assert len(node(service, api).escalations) == 1


async def woken_manager(service: DirectorService, node_id: str = "root") -> str:
    """The Manager of a team, started as the first message to it does."""
    service.team_messaging.tell_manager(
        node(service, node_id).id, "Look in on your team."
    )
    await service.work_queue.settled()
    manager = agent_conversation(node(service, node_id), "manager")
    assert manager is not None
    return manager


async def split_root(service: DirectorService, *children: SplitChild) -> None:
    """Have the root IC propose ``children`` and its Manager approve them."""

    def caller(role: str) -> agent_actions.Caller:
        conversation_id = agent_conversation(node(service, "root"), role)
        assert conversation_id is not None
        return agent_actions.caller_of(service, UUID(conversation_id))

    session_contracts(service, node(service, "root"), "Nothing to keep yet.")
    session_spec(service, node(service, "root"))
    agent_actions.propose_teams(
        service, caller("ic"), as_proposed(list(children)), [], ""
    )
    agent_actions.approve_teams(service, caller("manager"))
    await service.work_queue.settled()
    await tasked(service)


API = SplitChild(title="API", path="services/api", task="Serve the checkout API")
WEB = SplitChild(title="Web", path="apps/web", task="Build the checkout pages")


async def test_an_org_without_a_title_is_named_by_a_model_from_its_task(
    service: DirectorService, launcher: FakeLauncher, repo: Path
):
    launcher.summary = TeamSummary("Checkout Flow", "Builds the shop's checkout.")
    request = org_request(repo).model_copy(update={"title": None})

    opened = await service.session_lifecycle.create_org(request)

    top = opened.session.teams[0]
    assert (top.title, top.headline) == (
        "Build the checkout flow",
        "Build the checkout flow",
    )
    assert launcher.root_title == "Build the checkout flow (IC)"

    await service.work_queue.settled()

    named = ("Checkout Flow", "Builds the shop's checkout.")
    root = service.org_load.org.team("root")
    assert root is not None and (root.title, root.headline) == named
    top = node(service, "root")
    assert (top.title, top.headline) == named
    ic, manager = opened.conversation_id, await woken_manager(service)
    assert launcher.summarized == [(UUID(ic), "Build the checkout flow\nwith tests")]
    assert launcher.titles[UUID(ic)] == "Checkout Flow (IC)"
    assert launcher.titles[UUID(manager)] == "Checkout Flow (Manager)"
    [briefing] = launcher.messages_to(ic)
    assert "the team 'Checkout Flow'" in briefing


async def test_a_model_that_takes_too_long_does_not_hold_the_org_up(
    repo: Path, launcher: FakeLauncher
):
    service = DirectorService(repo, save_delay=0, run_limit_retry=0, summary_timeout=0)
    launcher.summary_delay = 60
    await service.start(launcher)

    await service.session_lifecycle.create_org(
        org_request(repo).model_copy(update={"title": None})
    )
    await service.work_queue.settled()
    root = node(service, "root")
    await service.aclose()

    assert root.title == "Build the checkout flow"
    assert len(launcher.messages_to(agent_conversation(root, "ic"))) == 1


async def test_a_given_title_is_kept_and_only_the_headline_is_written(
    service: DirectorService, launcher: FakeLauncher, repo: Path
):
    launcher.summary = TeamSummary("Checkout Flow", "Builds the shop's checkout.")

    await service.session_lifecycle.create_org(org_request(repo))
    await service.work_queue.settled()

    root = node(service, "root")
    assert (root.title, root.headline) == ("Checkout", "Builds the shop's checkout.")
    assert launcher.titles[UUID(agent_conversation(root, "ic") or "")] == (
        "Checkout (IC)"
    )


async def test_a_team_keeps_its_first_name_when_the_model_gives_nothing(
    service: DirectorService, repo: Path
):
    await service.session_lifecycle.create_org(
        org_request(repo).model_copy(update={"title": None})
    )
    await service.work_queue.settled()

    root = node(service, "root")
    assert (root.title, root.headline) == (
        "Build the checkout flow",
        "Build the checkout flow",
    )


async def test_every_sub_team_gets_a_headline_and_keeps_the_title_its_ic_gave(
    service: DirectorService, launcher: FakeLauncher, repo: Path
):
    await service.session_lifecycle.create_org(org_request(repo))
    await service.work_queue.settled()
    launcher.summary = TeamSummary("Something Else", "Serves the checkout over HTTP.")

    await split_root(service, API, WEB)

    api = node(service, "services.api")
    assert (api.title, api.headline) == ("API", "Serves the checkout over HTTP.")
    assert {task for _, task in launcher.summarized[-2:]} == {API.task, WEB.task}


async def test_a_report_made_before_the_first_summary_is_not_overwritten_by_it(
    service: DirectorService, launcher: FakeLauncher, repo: Path
):
    await service.session_lifecycle.create_org(org_request(repo))
    await service.work_queue.settled()
    launcher.summary = TeamSummary("API", "Blocked on the session store.")

    def report_at_once(conversation_id: UUID) -> None:
        found = service.org_load.org.find_by_conversation(str(conversation_id))
        if found is not None and found[1] == "ic":
            service.team_summaries.refresh_headline(found[0].id, "it is blocked.")

    launcher.on_derived = report_at_once
    await split_root(service, API)

    assert node(service, "services.api").headline == "Blocked on the session store."
    assert [task for _, task in launcher.summarized[1:]] == [
        "Serve the checkout API\n\nLatest report of the team: it is blocked."
    ]


async def test_a_report_rewrites_the_headline(
    service: DirectorService, launcher: FakeLauncher, repo: Path
):
    await service.session_lifecycle.create_org(org_request(repo))
    await service.work_queue.settled()
    launcher.summary = TeamSummary("Ignored", "Checkout is done; tax is left out.")

    service.team_summaries.refresh_headline(
        node(service, "root").id, "it is done. Tax is left out."
    )
    await service.work_queue.settled()

    assert node(service, "root").headline == "Checkout is done; tax is left out."
    assert launcher.summarized[-1][1] == (
        "Build the checkout flow\n\nLatest report of the team: it is done. "
        "Tax is left out."
    )


async def test_a_file_tool_is_refused_a_write_outside_the_teams_boundary(
    service: DirectorService, repo: Path
):
    await service.session_lifecycle.create_org(org_request(repo))
    await service.work_queue.settled()
    await split_root(service, API, WEB)
    api_ic = agent_conversation(node(service, "services.api"), "ic")

    def refusal(path: Path | str) -> str | None:
        return attempt(service, api_ic, "file_editor", create(path))

    assert refusal(repo / "services" / "api" / "pay.py") is None
    assert "outside your team's boundary" in (refusal(repo / "README.md") or "")
    assert "outside your team's boundary" in (
        refusal(repo / "apps" / "web" / "page.tsx") or ""
    )
    assert "outside your team's boundary" in (
        refusal(repo / "services" / "api" / ".." / ".." / "README.md") or ""
    )


async def test_a_file_tool_neither_reads_nor_writes_what_the_director_keeps(
    service: DirectorService, repo: Path, tmp_path: Path
):
    kept = tmp_path / "director.json"
    kept.write_text("{}")
    service.remembered.path = kept
    await service.session_lifecycle.create_org(org_request(repo))
    await service.work_queue.settled()
    root_ic = agent_conversation(node(service, "root"), "ic")
    view = FileEditorAction(command="view", path=str(kept))

    # The key in it would let the agent act as any other.
    assert "director's own" in (attempt(service, root_ic, "file_editor", view) or "")
    read = ReadFileAction(file_path=str(kept))
    assert "director's own" in (attempt(service, root_ic, "read_file", read) or "")
    # Reading is otherwise never refused.
    read_own = ReadFileAction(file_path=str(repo / "README.md"))
    assert attempt(service, root_ic, "read_file", read_own) is None
    # Nor is it searched, which tells of it a character at a time.
    search = GrepAction(pattern="tool_key", path=str(tmp_path))
    assert "director's own" in (attempt(service, root_ic, "grep", search) or "")
    assert "director's own" in (
        attempt(service, root_ic, "glob", GlobAction(pattern="*", path=str(tmp_path)))
        or ""
    )
    search_own = GrepAction(pattern="x", path=str(repo))
    assert attempt(service, root_ic, "grep", search_own) is None
    assert "director's own" in (
        attempt(service, root_ic, "file_editor", create(kept)) or ""
    )
    assert attempt(service, root_ic, "file_editor", create(repo / "a.py")) is None

    # It stays the same file when it is written again: the one a shell that
    # is already running is kept from.
    before = kept.stat().st_ino
    service.remembered.keep(note="elsewhere")
    assert kept.stat().st_ino == before
    assert "elsewhere" in kept.read_text()
    # One that cannot be read is not written over: it holds the tokens' key.
    kept.write_text("{cut off")
    service.remembered.keep(note="again")
    assert kept.read_text() == "{cut off"


async def test_a_git_directory_outside_its_checkout_is_not_a_file_tools_to_write(
    submodule: Path, launcher: FakeLauncher
):
    service = DirectorService(submodule, save_delay=0)
    await service.start(launcher)
    await service.session_lifecycle.create_org(org_request(submodule))
    await service.work_queue.settled()
    root_ic = agent_conversation(node(service, "root"), "ic")
    git_dir = common_dir(submodule)
    assert not git_dir.is_relative_to(submodule)

    refused = attempt(
        service, root_ic, "file_editor", create(git_dir / "hooks" / "pre-commit")
    )

    assert "git directory" in (refused or "")
    await service.aclose()


async def test_a_link_out_of_the_boundary_does_not_carry_a_write_out(
    service: DirectorService, repo: Path
):
    await service.session_lifecycle.create_org(org_request(repo))
    await service.work_queue.settled()
    await split_root(service, API)
    (repo / "services" / "api").mkdir(parents=True)
    (repo / "services" / "api" / "up").symlink_to(repo)
    api_ic = agent_conversation(node(service, "services.api"), "ic")

    refused = attempt(
        service,
        api_ic,
        "file_editor",
        create(repo / "services" / "api" / "up" / "README.md"),
    )

    assert "outside your team's boundary" in (refused or "")


async def test_reading_and_tools_that_name_no_file_are_never_refused(
    service: DirectorService, repo: Path
):
    await service.session_lifecycle.create_org(org_request(repo))
    await service.work_queue.settled()
    await split_root(service, API)
    api_ic = agent_conversation(node(service, "services.api"), "ic")

    view = FileEditorAction(command="view", path=str(repo / "README.md"))
    assert attempt(service, api_ic, "file_editor", view) is None
    command = TerminalAction(command="cat ../../README.md")
    assert attempt(service, api_ic, "terminal", command) is None


async def test_an_ic_changes_no_file_before_its_teams_spec_is_written(
    service: DirectorService, repo: Path
):
    await service.session_lifecycle.create_org(org_request(repo))
    await service.work_queue.settled()
    root = node(service, "root")
    root_ic = agent_conversation(root, "ic")
    assert root_ic is not None

    def asked(tool: str, action: Action) -> str | None:
        event = cast(ActionEvent, SimpleNamespace(tool_name=tool, action=action))
        return service.confinement.guard_action(UUID(root_ic), event)

    write = create(repo / "a.py")
    look = FileEditorAction(command="view", path=str(repo / "README.md"))

    # It may look into what is asked, with the terminal too, but not write.
    assert "no spec yet" in (asked("file_editor", write) or "")
    assert asked("file_editor", look) is None
    assert asked("terminal", TerminalAction(command="ls")) is None

    # What a command does cannot be told beforehand: once one has changed
    # files of the folder, the terminal is closed until the spec is there.
    (Path(root.worktree_path) / "made_in_the_shell.py").write_text("x = 1\n")
    closed = asked("terminal", TerminalAction(command="ls")) or ""
    assert "no spec yet" in closed and "made_in_the_shell.py" in closed
    assert "the terminal is closed to you until it is written" in closed
    assert asked("file_editor", look) is None

    session_spec(service, root)

    assert asked("file_editor", write) is None
    assert asked("terminal", TerminalAction(command="ls")) is None


async def test_an_ic_is_refused_what_it_handed_to_a_sub_team_and_a_manager_all(
    service: DirectorService, repo: Path
):
    await service.session_lifecycle.create_org(org_request(repo))
    await service.work_queue.settled()
    root = node(service, "root")
    root_ic = agent_conversation(root, "ic")
    inside_api = create(repo / "services" / "api" / "pay.py")
    assert attempt(service, root_ic, "file_editor", inside_api) is None

    await split_root(service, API)

    assert "sub-team 'API'" in (
        attempt(service, root_ic, "file_editor", inside_api) or ""
    )
    assert attempt(service, root_ic, "file_editor", create(repo / "README.md")) is None
    manager = agent_conversation(node(service, "root"), "manager")
    assert "Manager" in (
        attempt(service, manager, "file_editor", create(repo / "README.md")) or ""
    )


async def test_every_file_of_a_patch_must_be_in_the_boundary(
    service: DirectorService, repo: Path
):
    await service.session_lifecycle.create_org(org_request(repo))
    await service.work_queue.settled()
    await split_root(service, API)
    api_ic = agent_conversation(node(service, "services.api"), "ic")

    def patch(*files: str) -> ApplyPatchAction:
        body = "".join(f"*** Add File: {name}\n+x\n" for name in files)
        return ApplyPatchAction(patch=f"*** Begin Patch\n{body}*** End Patch\n")

    assert attempt(service, api_ic, "apply_patch", patch("services/api/a.py")) is None
    refused = attempt(
        service, api_ic, "apply_patch", patch("services/api/a.py", "docs/b.md")
    )
    assert "'docs/b.md' is outside your team's boundary" in (refused or "")


async def test_files_outside_the_org_and_other_conversations_are_left_alone(
    service: DirectorService, repo: Path, tmp_path: Path
):
    await service.session_lifecycle.create_org(org_request(repo))
    await service.work_queue.settled()
    await split_root(service, API)
    api_ic = agent_conversation(node(service, "services.api"), "ic")

    assert attempt(service, api_ic, "file_editor", create(tmp_path / "x.txt")) is None
    stranger = str(uuid4())
    assert attempt(service, stranger, "file_editor", create(repo / "README.md")) is None


async def test_a_checkout_of_another_team_is_closed(
    repo: Path, tmp_path: Path, launcher: FakeLauncher
):
    worktrees = tmp_path / "worktrees"
    (worktrees / "other" / "repo").mkdir(parents=True)
    service = DirectorService(
        repo, save_delay=0, run_limit_retry=0, worktree_root=worktrees
    )
    await service.start(launcher)
    await service.session_lifecycle.create_org(org_request(repo))
    await service.work_queue.settled()
    root_ic = agent_conversation(node(service, "root"), "ic")

    refused = attempt(
        service,
        root_ic,
        "file_editor",
        create(worktrees / "other" / "repo" / "README.md"),
    )
    await service.aclose()

    assert "not your team's" in (refused or "")


async def test_the_first_message_starts_the_org_when_there_is_none(
    service: DirectorService, launcher: FakeLauncher, repo: Path
):
    launcher.summary = TeamSummary("Checkout Flow", "Builds the shop's checkout.")

    routed = await service.session_lifecycle.route_message(
        RouteMessageRequest(
            text="Build the checkout flow", conversation=root_conversation(repo)
        )
    )
    await service.work_queue.settled()

    root = node(service, "root")
    assert (routed.node_id, routed.started_org) == (root.id, True)
    assert routed.conversation_id == agent_conversation(root, "ic")
    assert root.title == "Checkout Flow"
    [briefing] = launcher.messages_to(routed.conversation_id)
    assert "Build the checkout flow" in briefing


async def test_the_first_message_cannot_start_an_org_without_a_conversation(
    service: DirectorService,
):
    with pytest.raises(Unprocessable, match="no org yet"):
        await service.session_lifecycle.route_message(
            RouteMessageRequest(text="Build it")
        )

    assert service.org_load.org.root_id is None


async def test_a_message_opens_a_session_at_the_nearest_team_above_where_it_was_sent(
    service: DirectorService, launcher: FakeLauncher, repo: Path
):
    await service.session_lifecycle.create_org(org_request(repo))
    await service.work_queue.settled()
    await split_root(service, API, WEB)
    await landed(service)
    first = {place.id for place in service.org_load.org.places()}

    async def send(path: str | None) -> tuple[str, bool, str]:
        routed = await service.session_lifecycle.route_message(
            RouteMessageRequest(text="Add a refund endpoint", path=path)
        )
        await service.work_queue.settled()
        place = node(service, routed.node_id)
        assert place.id not in first and place.parent_id == division_lead_of(
            service, place.id
        )
        start = launcher.derived[-1]
        assert routed.conversation_id == str(start.conversation_id)
        assert routed.conversation_id == agent_conversation(place, "ic")
        asked = start.task.partition("Add a refund endpoint")[2]
        return team_id_of(place), routed.started_org, asked.split("\n\n")[1]

    sent_from = "(The human sent this from {}.)"
    assert await send("services/api/handlers") == (
        "services.api",
        False,
        sent_from.format("services/api/handlers"),
    )
    at_api = await send(str(repo / "services" / "api"))
    assert at_api[:2] == ("services.api", False) and "The human sent" not in at_api[2]
    assert await send("services/billing") == (
        "root",
        False,
        sent_from.format("services/billing"),
    )
    assert (await send(None))[:2] == ("root", False)
    assert len(service.org_load.org.sessions()) == 5


async def test_a_message_opens_a_session_at_a_team_whose_ic_in_another_is_gone(
    service: DirectorService, launcher: FakeLauncher, repo: Path
):
    await service.session_lifecycle.create_org(org_request(repo))
    await service.work_queue.settled()
    await split_root(service, API)
    await landed(service)
    service.org_load.org.set_agent(
        node(service, "services.api").id, "ic", status=AGENT_LOST
    )

    routed = await service.session_lifecycle.route_message(
        RouteMessageRequest(text="Add a refund endpoint", path="services/api")
    )

    assert team_id_of(node(service, routed.node_id)) == "services.api"
    assert routed.node_id != node(service, "services.api").id


@pytest.mark.parametrize("path", ["../elsewhere", "/etc"])
async def test_a_message_from_outside_the_repository_is_refused(
    service: DirectorService, repo: Path, path: str
):
    await service.session_lifecycle.create_org(org_request(repo))
    await service.work_queue.settled()

    with pytest.raises(Unprocessable):
        await service.session_lifecycle.route_message(
            RouteMessageRequest(text="Hello", path=path)
        )


async def test_a_server_in_a_submodule_joins_the_org_of_the_repository_above(
    repo: Path, submodule: Path, launcher: FakeLauncher
):
    above = DirectorService(repo, save_delay=0)
    await above.start(launcher)
    await above.session_lifecycle.create_org(org_request(repo))
    await above.work_queue.settled()
    await split_root(above, SplitChild(title="Libraries", path="libs", task="Libs"))
    await landed(above)
    await above.aclose()

    service = DirectorService(submodule, save_delay=0)
    await service.start(launcher)
    try:
        summary = service.org_run.summary()
        from_here = await service.session_lifecycle.route_message(
            RouteMessageRequest(text="Refunds")
        )
        by_path = await service.session_lifecycle.route_message(
            RouteMessageRequest(text="Refunds", path=str(submodule / "src"))
        )
        further_up = await service.session_lifecycle.route_message(
            RouteMessageRequest(text="Refunds", path="docs")
        )
        await service.work_queue.settled()
    finally:
        await service.aclose()

    assert (summary.repo_path, summary.directory) == (str(repo), "libs/payments")
    sessions = [from_here.node_id, by_path.node_id, further_up.node_id]
    assert len(set(sessions)) == 3
    assert [team_id_of(node(service, place)) for place in sessions] == [
        "libs",
        "libs",
        "root",
    ]
    # The three are started side by side, in no fixed order.
    tasks = {str(start.conversation_id): start.task for start in launcher.derived}
    asked = [tasks[sent.conversation_id] for sent in (from_here, by_path, further_up)]
    assert "Refunds\n\n(The human sent this from libs/payments.)" in asked[0]
    assert "Refunds\n\n(The human sent this from libs/payments/src.)" in asked[1]
    assert "Refunds\n\n(The human sent this from docs.)" in asked[2]
    with pytest.raises(subprocess.CalledProcessError):
        run_git(submodule, "rev-parse", "--verify", "--quiet", ORG_REF)


async def test_a_submodule_with_an_org_of_its_own_keeps_it(
    repo: Path, submodule: Path, launcher: FakeLauncher
):
    for directory in (submodule, repo):
        service = DirectorService(directory, save_delay=0)
        await service.start(launcher)
        await service.session_lifecycle.create_org(org_request(directory))
        await service.work_queue.settled()
        await service.aclose()

    service = DirectorService(submodule, save_delay=0)

    assert (
        service.org_run.summary().repo_path,
        service.org_run.summary().directory,
    ) == (
        str(submodule),
        "",
    )
    assert node(service, "root").worktree_path == str(submodule)


async def test_the_first_message_in_a_submodule_starts_its_org_there_when_none_is_above(
    repo: Path, submodule: Path, launcher: FakeLauncher
):
    service = DirectorService(submodule, save_delay=0)
    await service.start(launcher)
    try:
        routed = await service.session_lifecycle.route_message(
            RouteMessageRequest(
                text="Add refunds", conversation=root_conversation(submodule)
            )
        )
        await service.work_queue.settled()
    finally:
        await service.aclose()

    assert routed.started_org
    assert service.org_run.summary().repo_path == str(submodule)
    assert run_git(submodule, "rev-parse", ORG_REF).strip()
    with pytest.raises(subprocess.CalledProcessError):
        run_git(repo, "rev-parse", "--verify", "--quiet", ORG_REF)


async def test_a_chat_folder_without_its_own_git_does_not_use_the_repository_above(
    repo: Path, tmp_path: Path, launcher: FakeLauncher
):
    nested = repo / "app"
    nested.mkdir()
    service = DirectorService(tmp_path, save_delay=0)
    await service.start(launcher)
    try:
        with pytest.raises(Unavailable, match="app"):
            await service.session_lifecycle.route_message(
                RouteMessageRequest(
                    text="Add refunds",
                    conversation=root_conversation(nested),
                    at_workspace=True,
                )
            )
        assert service.org_load.org.root_id is None
    finally:
        await service.aclose()


async def test_a_message_from_a_subdirectory_still_starts_the_org_above(
    repo: Path, tmp_path: Path, launcher: FakeLauncher
):
    nested = repo / "app"
    nested.mkdir()
    service = DirectorService(tmp_path, save_delay=0)
    await service.start(launcher)
    try:
        routed = await service.session_lifecycle.route_message(
            RouteMessageRequest(
                text="Add refunds", conversation=root_conversation(nested)
            )
        )
        await service.work_queue.settled()
    finally:
        await service.aclose()

    assert routed.started_org
    assert service.org_run.summary().repo_path == str(repo)


async def test_a_chat_folder_that_is_its_own_repository_does_not_join_the_one_above(
    repo: Path, submodule: Path, tmp_path: Path, launcher: FakeLauncher
):
    above = DirectorService(repo, save_delay=0)
    await above.start(launcher)
    await above.session_lifecycle.create_org(org_request(repo))
    await above.work_queue.settled()
    await above.aclose()

    service = DirectorService(tmp_path, save_delay=0)
    await service.start(launcher)
    try:
        routed = await service.session_lifecycle.route_message(
            RouteMessageRequest(
                text="Add refunds",
                conversation=root_conversation(submodule),
                at_workspace=True,
            )
        )
        await service.work_queue.settled()
    finally:
        await service.aclose()

    assert routed.started_org
    assert service.org_run.summary().repo_path == str(submodule)
    assert run_git(submodule, "rev-parse", ORG_REF).strip()
    assert run_git(repo, "rev-parse", ORG_REF).strip()


async def test_a_message_from_a_submodule_still_joins_the_org_above(
    repo: Path, submodule: Path, tmp_path: Path, launcher: FakeLauncher
):
    above = DirectorService(repo, save_delay=0)
    await above.start(launcher)
    await above.session_lifecycle.create_org(org_request(repo))
    await above.work_queue.settled()
    await above.aclose()

    service = DirectorService(tmp_path, save_delay=0)
    await service.start(launcher)
    try:
        routed = await service.session_lifecycle.route_message(
            RouteMessageRequest(
                text="Add refunds", conversation=root_conversation(submodule)
            )
        )
        await service.work_queue.settled()
    finally:
        await service.aclose()

    assert not routed.started_org
    assert service.org_run.summary().repo_path == str(repo)


@pytest.fixture
async def confining(
    repo: Path, launcher: FakeLauncher
) -> AsyncIterator[DirectorService]:
    """A director on a server that can confine shells."""
    service = DirectorService(
        repo, save_delay=0, run_limit_retry=0, find_sandbox=lambda: "/usr/bin/bwrap"
    )
    await service.start(launcher)
    yield service
    await service.aclose()


def shell_of(params: object) -> str:
    """The script a started agent's terminal runs."""
    assert isinstance(params, dict)
    terminal = params["terminal"]
    assert terminal["terminal_type"] == "subprocess"
    return Path(terminal["shell_path"]).read_text()


async def test_a_confined_terminal_is_reset_by_the_org(
    confining: DirectorService, launcher: FakeLauncher, repo: Path
):
    """The session a reset makes is not the one the terminal was given, so
    on a machine with tmux it would be a shell outside the sandbox: the org
    starts the shell it gives again, and the reset itself is not carried out."""
    await confining.session_lifecycle.create_org(org_request(repo))
    await confining.work_queue.settled()
    ic = agent_conversation(node(confining, "root"), "ic")
    reset = TerminalAction(command="", reset=True)
    assert "The terminal has a new shell" in (
        attempt(confining, ic, "terminal", reset) or ""
    )
    assert launcher.fresh_shells == [UUID(ic)]
    assert attempt(confining, ic, "terminal", TerminalAction(command="ls")) is None
    assert launcher.fresh_shells == [UUID(ic)]


async def test_a_confined_shell_that_exited_is_started_again(
    confining: DirectorService, launcher: FakeLauncher, repo: Path
):
    """A command that ends in `exit` closes the shell, and every command
    after it would only be told so."""
    await confining.session_lifecycle.create_org(org_request(repo))
    await confining.work_queue.settled()
    ic = agent_conversation(node(confining, "root"), "ic")
    launcher.exited_shells.add(UUID(ic))
    assert attempt(confining, ic, "terminal", TerminalAction(command="ls")) is None
    assert launcher.fresh_shells == [UUID(ic)]


def test_a_terminal_is_given_the_shell_it_was_started_with_again(tmp_path: Path):
    """The real terminal: after `exit` it answers nothing, and the shell it
    is given then is the one it was started with."""
    shell = tmp_path / "shell.sh"
    shell.write_text('#!/bin/sh\nexport HELD=yes\nexec bash "$@"\n')
    shell.chmod(0o755)
    executor = TerminalExecutor(
        working_dir=str(tmp_path), terminal_type="subprocess", shell_path=str(shell)
    )
    try:
        assert not shells.has_exited(executor)
        executor(TerminalAction(command="exit 0"))
        assert shells.has_exited(executor)
        assert shells.start_again(executor)
        assert "yes" in executor(TerminalAction(command="echo $HELD")).text
    finally:
        executor.close()


async def test_a_long_sleep_at_the_terminal_is_refused(
    service: DirectorService, repo: Path
):
    """Nothing reaches an agent while its command runs, so one that waits
    in a sleep hears of a submission or an answer that much later."""
    await service.session_lifecycle.create_org(org_request(repo))
    await service.work_queue.settled()
    ic = agent_conversation(node(service, "root"), "ic")

    def said(command: str) -> str:
        return attempt(service, ic, "terminal", TerminalAction(command=command)) or ""

    assert "end your turn" in said("sleep 240")
    assert "waits 280 seconds" in said("cd out && sleep 280 && tail run.log")
    assert "end your turn" in said("while true; do sleep 2m; done")
    assert said("sleep 60; tail run.log") == ""
    # A file's text is not what the terminal runs.
    assert said("cat > wait.sh <<'EOF'\nsleep 600\nEOF") == ""
    assert said("echo 'sleep 600'") == ""


async def test_a_terminal_that_is_not_confined_may_be_reset(
    service: DirectorService, repo: Path
):
    await service.session_lifecycle.create_org(org_request(repo))
    await service.work_queue.settled()
    ic = agent_conversation(node(service, "root"), "ic")
    reset = TerminalAction(command="", reset=True)
    assert attempt(service, ic, "terminal", reset) is None


async def test_every_agent_starts_its_terminal_in_a_shell_held_to_its_boundary(
    confining: DirectorService, launcher: FakeLauncher, repo: Path
):
    assert confining.org_run.summary().boundary_enforcement == "sandbox"
    # Missing, the hooks folder would be left for an agent to make.
    shutil.rmtree(repo / ".git" / "hooks")
    await confining.session_lifecycle.create_org(org_request(repo))
    await confining.work_queue.settled()
    await split_root(confining, API)

    root_shell = shell_of(launcher.root_tool_params)
    await woken_manager(confining, "services.api")
    manager, api_ic, api_manager = launcher.derived
    assert 'own="$top"\n' in shell_of(launcher.root_tool_params)
    assert "own=" not in shell_of(manager.tool_params)
    assert 'own="$top"/services/api\n' in shell_of(api_ic.tool_params)
    assert "own=" not in shell_of(api_manager.tool_params)
    # The root's next shell no longer writes what it gave away.
    assert '--ro-bind-try "$top"/services/api' in root_shell
    script = Path(cast(dict, api_ic.tool_params)["terminal"]["shell_path"])
    assert script.parent == repo / ".git" / "director-shells"
    assert script.name == f"{api_ic.conversation_id}.sh"
    assert (repo / ".git" / "hooks").is_dir()


def run_in_shell(params: object, command: str, home: Path) -> str:
    """Run ``command`` in the shell a started agent's terminal runs."""
    assert isinstance(params, dict)
    home.mkdir(exist_ok=True)
    env = {
        **os.environ,
        "HOME": str(home),
        "GIT_AUTHOR_NAME": "Agent",
        "GIT_AUTHOR_EMAIL": "agent@example.invalid",
        "GIT_COMMITTER_NAME": "Agent",
        "GIT_COMMITTER_EMAIL": "agent@example.invalid",
    }
    done = subprocess.run(
        [params["terminal"]["shell_path"], "-ic", command],
        env=env,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
    )
    assert done.returncode == 0, done.stderr
    return done.stdout


@pytest.mark.skipif(os.name == "nt", reason="the agents' git is a sh script")
async def test_an_ic_commits_from_its_own_index_where_shells_are_not_confined(
    service: DirectorService, launcher: FakeLauncher, repo: Path, tmp_path: Path
):
    assert service.org_run.summary().boundary_enforcement == "checks"
    await service.session_lifecycle.create_org(org_request(repo))
    await service.work_queue.settled()
    await split_root(service, API)
    manager, api_ic = launcher.derived
    (repo / "README.md").write_text("root v2\n")
    (repo / "services" / "api").mkdir(parents=True)
    (repo / "services" / "api" / "app.py").write_text("api\n")

    run_in_shell(
        launcher.root_tool_params,
        f"cd {repo} && git add -A && git commit -qm root",
        tmp_path / "home",
    )
    run_in_shell(
        api_ic.tool_params,
        f"cd {repo} && git add -A && git commit -qm api",
        tmp_path / "home",
    )

    def files(commit: str) -> list[str]:
        return run_git(repo, "show", "--name-only", "--format=", commit).split()

    assert files("HEAD~1") == ["README.md"]
    assert files("HEAD") == ["services/api/app.py"]
    assert run_git(repo, "status", "--porcelain") == ""
    # A Manager changes nothing, so it has no shell of its own here.
    assert manager.tool_params is None


@pytest.mark.skipif(os.name == "nt", reason="the agents' git is a sh script")
async def test_a_pruned_agents_shell_and_index_are_removed(
    service: DirectorService, launcher: FakeLauncher, repo: Path, tmp_path: Path
):
    await service.session_lifecycle.create_org(org_request(repo))
    await service.work_queue.settled()
    await split_root(service, API)
    api_ic = launcher.derived[1]
    run_in_shell(api_ic.tool_params, f"cd {repo} && git status", tmp_path / "home")
    left = [
        *(repo / ".git" / "director-shells").glob(f"{api_ic.conversation_id}.*"),
        *(repo / ".git").glob(f"agent-index-{api_ic.conversation_id}*"),
    ]
    # The shell, its rc file, its git, its excludes, the launcher an ACP
    # agent would be started by, and the index with its marker.
    assert len(left) == 7

    service.team_splits.prune(node(service, "services.api").id, "x")
    await service.work_queue.settled()

    assert not [path for path in left if path.exists()]
