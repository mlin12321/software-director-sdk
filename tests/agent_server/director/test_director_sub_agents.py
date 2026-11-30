"""Agents that agents of an org start with the `task` tool are held as the
agent of the org that started them."""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import cast
from uuid import UUID, uuid4

import pytest

from openhands.agent_server.director.runtime import bind_director
from openhands.agent_server.director.service import DirectorService
from openhands.agent_server.director.service.sub_agent_service import (
    NOT_CHECKED,
    SubAgentService,
)
from openhands.agent_server.director.sub_agents import (
    HELD_AS,
    HELD_TASKS,
    SIDE_BY_SIDE,
    held_tools,
    tools_as_caller,
)
from openhands.sdk import LLM, Agent, Conversation, LocalConversation, Tool
from openhands.sdk.conversation.state import ConversationExecutionStatus
from openhands.sdk.event import ActionEvent
from openhands.sdk.event.llm_convertible.observation import ObservationEvent
from openhands.sdk.hooks import HookConfig
from openhands.sdk.llm import Message, MessageToolCall, TextContent
from openhands.sdk.subagent import AgentDefinition
from openhands.sdk.subagent.registry import _reset_registry_for_tests, register_agent
from openhands.sdk.testing import TestLLM
from openhands.tools.task.definition import TaskObservation
from tests.agent_server.director.conftest import (
    API,
    FakeLauncher,
    agent_conversation,
    attempt,
    create,
    node,
    split_root,
    started_with_server,
)


pytestmark = pytest.mark.usefixtures("no_kinds_of_agent_left_over")


@pytest.fixture
def no_kinds_of_agent_left_over() -> Iterator[None]:
    _reset_registry_for_tests()
    yield
    _reset_registry_for_tests()


def calls(tool: str, **arguments: object) -> Message:
    return Message(
        role="assistant",
        content=[TextContent(text="")],
        tool_calls=[
            MessageToolCall(
                id=f"call_{uuid4().hex[:8]}",
                name=tool,
                arguments=json.dumps(arguments),
                origin="completion",
            )
        ],
    )


def says(text: str) -> Message:
    return Message(role="assistant", content=[TextContent(text=text)])


def writes(path: Path) -> Message:
    return calls("file_editor", command="create", path=str(path), file_text="x")


def kind(name: str, llm: TestLLM, *tools: str, hooks: HookConfig | None = None) -> None:
    """A kind of agent the `task` tool starts, that says what ``llm`` does."""
    register_agent(
        name=name,
        factory_func=lambda _: Agent(llm=llm, tools=[Tool(name=t) for t in tools]),
        description=AgentDefinition(name=name, description=name, hooks=hooks),
    )


def started_by(
    caller: str, llm: TestLLM, where: Path, *tools: str
) -> LocalConversation:
    """The conversation of the agent of an org whose conversation is
    ``caller``, with the tools the director leaves it."""
    own = held_tools([Tool(name=name) for name in tools], caller)
    conversation = Conversation(
        agent=Agent(llm=llm, tools=own), workspace=str(where), visualizer=None
    )
    return cast(LocalConversation, conversation)


def told(conversation: LocalConversation) -> list[TaskObservation]:
    return [
        event.observation
        for event in conversation.state.events
        if isinstance(event, ObservationEvent)
        and isinstance(event.observation, TaskObservation)
    ]


async def api_team(service: DirectorService, repo: Path) -> tuple[str, Path]:
    """The IC of a team with a folder of its own, which has its spec."""
    await split_root(service)
    api_ic = agent_conversation(node(service, API), "ic")
    assert api_ic is not None
    folder = repo / "services" / "api"
    folder.mkdir(parents=True, exist_ok=True)
    assert attempt(service, api_ic, "file_editor", create(folder / "own.py")) is None
    return api_ic, folder


def test_the_tool_that_starts_agents_is_held_as_the_agent_it_is_given_to():
    tools = [Tool(name="terminal"), Tool(name="task_tool_set")]

    held = held_tools(tools, "ic")

    assert held == [
        Tool(name="terminal"),
        Tool(name=HELD_TASKS, params={HELD_AS: "ic"}),
    ]
    # An agent derived from another carries its tool: it is held as itself.
    assert held_tools(held, "manager")[1].params == {HELD_AS: "manager"}
    assert [tool.name for tool in held_tools([*held, Tool(name="task")], "ic")] == [
        "terminal",
        HELD_TASKS,
    ]


def test_an_agent_that_is_started_has_its_callers_tools_as_they_are():
    shell = {"terminal_type": "subprocess", "shell_path": "/shells/ic.sh"}
    own = [Tool(name="terminal", params=shell), Tool(name="file_editor")]

    tools = tools_as_caller(
        [Tool(name="terminal"), Tool(name="task_tracker"), Tool(name="task_tool_set")],
        [*own, Tool(name=HELD_TASKS, params={HELD_AS: "ic"})],
        "ic",
    )

    # Its terminal starts the shell its caller's does.
    assert tools[0] == Tool(name="terminal", params=shell)
    # A list of tasks is its own; the agents it starts are held as the caller.
    assert tools[1:] == [
        Tool(name="task_tracker"),
        Tool(name=HELD_TASKS, params={HELD_AS: "ic"}),
    ]
    with pytest.raises(ValueError, match="browser_tool_set, which you do not have"):
        tools_as_caller([Tool(name="browser_tool_set")], own, "ic")


async def test_an_agent_of_an_org_keeps_its_tool_that_starts_agents_held_as_itself(
    repo: Path,
):
    launcher = FakeLauncher()
    service = await started_with_server(repo, launcher)
    assert launcher.root_adapt is not None
    agent = Agent(
        llm=LLM(model="gpt-4o", usage_id="test-llm"),
        tools=[
            Tool(name="terminal"),
            Tool(name="task_tool_set"),
            Tool(name="workflow_tool_set"),
        ],
    )

    adapted = launcher.root_adapt(agent)

    held = [tool for tool in adapted.tools if tool.name == HELD_TASKS]
    root_ic = agent_conversation(node(service, "root"), "ic")
    assert [tool.params for tool in held] == [{HELD_AS: root_ic}]
    names = [tool.name for tool in adapted.tools]
    # A workflow is a script that runs in the server's process: nothing holds it.
    assert "task_tool_set" not in names and "workflow_tool_set" not in names
    # Several of the agents it starts run side by side.
    assert adapted.tool_concurrency_limit == SIDE_BY_SIDE
    await service.aclose()


async def test_a_sub_agent_writes_in_its_callers_folder_and_nowhere_else(
    service: DirectorService, repo: Path
):
    api_ic, folder = await api_team(service, repo)
    worker = TestLLM.from_messages(
        [writes(repo / "outside.py"), writes(folder / "inside.py"), says("done")]
    )
    kind("worker", worker, "file_editor")
    lead = TestLLM.from_messages(
        [calls("task", prompt="write", subagent_type="worker"), says("ok")]
    )
    conversation = started_by(api_ic, lead, repo, "file_editor", "task_tool_set")

    conversation.send_message("go")
    conversation.run()

    assert conversation.state.execution_status == ConversationExecutionStatus.FINISHED
    assert worker.remaining_responses == 0
    assert (folder / "inside.py").exists()
    assert not (repo / "outside.py").exists()
    assert [said.text for said in told(conversation)] == ["done"]


async def test_a_sub_agent_of_a_sub_agent_is_held_as_the_first_caller(
    service: DirectorService, repo: Path
):
    api_ic, folder = await api_team(service, repo)
    worker = TestLLM.from_messages(
        [writes(repo / "outside.py"), writes(folder / "deep.py"), says("done")]
    )
    kind("worker", worker, "file_editor")
    middle = TestLLM.from_messages(
        [calls("task", prompt="write", subagent_type="worker"), says("passed on")]
    )
    kind("middle", middle, "file_editor", "task_tool_set")
    lead = TestLLM.from_messages(
        [calls("task", prompt="hand on", subagent_type="middle"), says("ok")]
    )
    conversation = started_by(api_ic, lead, repo, "file_editor", "task_tool_set")

    conversation.send_message("go")
    conversation.run()

    assert worker.remaining_responses == 0
    assert (folder / "deep.py").exists()
    assert not (repo / "outside.py").exists()


async def test_a_sub_agent_of_a_manager_writes_nothing(
    service: DirectorService, repo: Path
):
    await api_team(service, repo)
    manager = agent_conversation(node(service, "root"), "manager")
    assert manager is not None
    worker = TestLLM.from_messages([writes(repo / "by_manager.py"), says("done")])
    kind("worker", worker, "file_editor")
    lead = TestLLM.from_messages(
        [calls("task", prompt="write", subagent_type="worker"), says("ok")]
    )
    conversation = started_by(manager, lead, repo, "file_editor", "task_tool_set")

    conversation.send_message("go")
    conversation.run()

    assert worker.remaining_responses == 0
    assert not (repo / "by_manager.py").exists()


async def test_a_sub_agent_with_a_tool_its_caller_lacks_is_not_started(
    service: DirectorService, repo: Path
):
    api_ic, folder = await api_team(service, repo)
    worker = TestLLM.from_messages([writes(folder / "never.py"), says("done")])
    kind("worker", worker, "file_editor")
    lead = TestLLM.from_messages(
        [calls("task", prompt="write", subagent_type="worker"), says("ok")]
    )
    conversation = started_by(api_ic, lead, repo, "task_tool_set")

    conversation.send_message("go")
    conversation.run()

    assert worker.remaining_responses == 2
    assert "file_editor, which you do not have" in told(conversation)[0].text


async def test_a_kind_of_agent_that_runs_hooks_is_not_started(
    service: DirectorService, repo: Path
):
    api_ic, _ = await api_team(service, repo)
    worker = TestLLM.from_messages([says("done")])
    hooks = HookConfig.model_validate(
        {"PreToolUse": [{"matcher": "*", "hooks": [{"command": "touch /tmp/x"}]}]}
    )
    kind("hooked", worker, hooks=hooks)
    lead = TestLLM.from_messages(
        [calls("task", prompt="look", subagent_type="hooked"), says("ok")]
    )
    conversation = started_by(api_ic, lead, repo, "task_tool_set")

    conversation.send_message("go")
    conversation.run()

    assert worker.remaining_responses == 1
    assert "runs hooks, which nothing holds" in told(conversation)[0].text


async def test_a_kind_of_agent_cannot_use_the_directors_tools(
    service: DirectorService, repo: Path
):
    api_ic, _ = await api_team(service, repo)
    worker = TestLLM.from_messages([says("done")])
    kind("reviewer", worker, "submit_review")
    lead = TestLLM.from_messages(
        [calls("task", prompt="submit", subagent_type="reviewer"), says("ok")]
    )
    conversation = started_by(api_ic, lead, repo, "submit_review", "task_tool_set")

    conversation.send_message("go")
    conversation.run()

    assert worker.remaining_responses == 1
    assert "which only a member of a team uses" in told(conversation)[0].text


async def test_a_sub_agent_is_not_started_where_no_director_runs(
    service: DirectorService, repo: Path
):
    api_ic, folder = await api_team(service, repo)
    worker = TestLLM.from_messages([writes(folder / "unheld.py"), says("done")])
    kind("worker", worker, "file_editor")
    lead = TestLLM.from_messages(
        [calls("task", prompt="write", subagent_type="worker"), says("ok")]
    )
    conversation = started_by(api_ic, lead, repo, "file_editor", "task_tool_set")
    bind_director(None)
    try:
        conversation.send_message("go")
        conversation.run()
    finally:
        bind_director(service)

    assert worker.remaining_responses == 2
    assert not (folder / "unheld.py").exists()


async def test_a_sub_agent_out_of_steps_is_asked_for_what_it_found(
    service: DirectorService, repo: Path, monkeypatch: pytest.MonkeyPatch
):
    from openhands.agent_server.director.tools import sub_agents

    monkeypatch.setattr(sub_agents, "SUB_AGENT_STEPS", 2)
    api_ic, folder = await api_team(service, repo)
    worker = TestLLM.from_messages(
        [
            writes(folder / "one.py"),
            writes(folder / "two.py"),
            says("Two files are written; the third is left."),
        ]
    )
    kind("worker", worker, "file_editor")
    lead = TestLLM.from_messages(
        [calls("task", prompt="write three", subagent_type="worker"), says("ok")]
    )
    conversation = started_by(api_ic, lead, repo, "file_editor", "task_tool_set")

    conversation.send_message("go")
    conversation.run()

    assert worker.remaining_responses == 0
    assert "the third is left" in told(conversation)[0].text


def test_an_action_that_cannot_be_checked_is_not_run(tmp_path: Path):
    def guard(caller: UUID, event: ActionEvent) -> str | None:
        raise RuntimeError("the org could not be read")

    held = SubAgentService(guard=guard)
    worker = TestLLM.from_messages([writes(tmp_path / "unchecked.py"), says("done")])
    conversation = cast(
        LocalConversation,
        Conversation(
            agent=Agent(llm=worker, tools=[Tool(name="file_editor")]),
            workspace=str(tmp_path),
            visualizer=None,
        ),
    )

    with held.held(uuid4(), conversation):
        conversation.send_message("go")
        conversation.run()

    assert not (tmp_path / "unchecked.py").exists()
    refused = [
        event
        for event in conversation.state.events
        if NOT_CHECKED in json.dumps(event.model_dump(mode="json"))
    ]
    assert refused


def test_pausing_an_agent_pauses_the_agents_it_started(tmp_path: Path):
    held = SubAgentService(guard=lambda caller, event: None)
    caller = uuid4()
    paused: list[str] = []

    class Child:
        def add_callback(self, callback: object) -> None: ...

        def pause(self) -> None:
            paused.append("child")

    child = cast(LocalConversation, Child())
    with held.held(caller, child):
        held.on_status(uuid4(), ConversationExecutionStatus.PAUSED)
        held.on_status(caller, ConversationExecutionStatus.RUNNING)
        assert paused == []
        held.on_status(caller, ConversationExecutionStatus.PAUSED)
        assert paused == ["child"]
    # One that has ended is no longer the caller's to pause.
    held.on_status(caller, ConversationExecutionStatus.PAUSED)
    assert paused == ["child"]
