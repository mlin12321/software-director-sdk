"""Starts and reaches the conversations of an org's agents."""

import asyncio
from collections.abc import Callable, Collection, Sequence
from contextlib import suppress
from dataclasses import dataclass
from typing import Any, Protocol
from uuid import UUID

from openhands.agent_server.conversation_service import (
    AgentAdapter,
    ConversationService,
    ExecutionStatusListener,
    InvalidParentConversation,
    ToolParams,
    UnavailableAgentTool,
)
from openhands.agent_server.director.environment import shells
from openhands.agent_server.director.headline import (
    TeamSummary,
    parse_summary,
    summarize_team,
    summary_question,
)
from openhands.agent_server.director.models import AgentKind, IsolationMode, Usage
from openhands.agent_server.director.pricing import priced
from openhands.agent_server.event_service import (
    ActionGuard,
    ConversationAlreadyRunning,
    ConversationRunLimitExceeded,
    EventService,
    ResumeAdapter,
)
from openhands.agent_server.launch import launch_error
from openhands.agent_server.local_storage import conversation_worktree_dir
from openhands.agent_server.models import (
    ConversationInfo,
    EventSortOrder,
    StartChildConversationRequest,
    StartConversationRequest,
    UpdateConversationRequest,
)
from openhands.agent_server.persistence.async_store import run_store
from openhands.sdk import Message, TextContent
from openhands.sdk.agent import ACPAgent
from openhands.sdk.agent.base import AgentBase
from openhands.sdk.conversation.message_request import SendMessageRequest
from openhands.sdk.conversation.request import (
    ConversationWorktreeOptions,
)
from openhands.sdk.conversation.state import ConversationExecutionStatus
from openhands.sdk.conversation.title_utils import strip_reasoning_blocks
from openhands.sdk.errors import Conflict, Invalid, NotFound, Unprocessable
from openhands.sdk.event import ActionEvent, Event, ObservationBaseEvent
from openhands.sdk.event.condenser import Condensation
from openhands.sdk.event.conversation_error import ConversationErrorEvent
from openhands.sdk.launch import AgentLaunchError, LaunchStoreError
from openhands.sdk.llm import LLM
from openhands.sdk.llm.utils.metrics import MetricsSnapshot
from openhands.sdk.logger import get_logger
from openhands.sdk.profiles.agent_profile import (
    ACPAgentProfile,
    OpenHandsAgentProfile,
)
from openhands.sdk.profiles.resolver import ProfileNotFound
from openhands.sdk.security.confirmation_policy import NeverConfirm
from openhands.sdk.tool.client_tool import ClientToolRegistrationError
from openhands.sdk.tool.spec import Tool
from openhands.tools.terminal.impl import TerminalExecutor


logger = get_logger(__name__)

# For how long a message waits for the tool calls of a conversation to get
# their results before it is sent anyway, and how often that is looked at.
OPEN_CALLS_WAIT_SECONDS = 60.0
OPEN_CALLS_POLL_SECONDS = 0.25
# How many of a conversation's last events are looked at for them: a step's
# calls and results are its last events.
OPEN_CALLS_LOOKED_AT = 200

# On every conversation the director starts itself, so that a client can tell
# them from the ones a human started. An IC that runs as the conversation a
# request came in is the human's own.
STARTED_BY_DIRECTOR = {"startedby": "director"}
# On a conversation the director started and the human has written in. A
# client lists it with the conversations the human started.
HUMAN_JOINED = {"humanjoined": "true"}


@dataclass(frozen=True)
class StartedAgent:
    workspace: str
    isolation: IsolationMode
    kind: AgentKind = "openhands"
    acp_server: str | None = None
    model: str | None = None


class TeamLauncher(Protocol):
    """What the director needs from the conversations of its agents."""

    async def start_root(
        self,
        request: StartConversationRequest,
        tools: Sequence[Tool],
        *,
        title: str,
        tool_params: ToolParams | None = None,
        adapt_agent: AgentAdapter | None = None,
    ) -> StartedAgent:
        """Start the conversation every other agent of the org derives from.

        Args:
            tools: The director's tools. An agent that runs its own tools
                does not get them and needs ``adapt_agent`` to reach them.
            tool_params: Parameters to set on the agent's tools, by tool name.
            adapt_agent: Applied last to the agent the request resolves to.

        Raises:
            Conflict: The requested conversation id is taken.
        """
        ...

    async def start_derived(
        self,
        parent_id: UUID,
        conversation_id: UUID,
        *,
        title: str,
        task: str,
        isolation: IsolationMode,
        tool_params: ToolParams | None = None,
        adapt_agent: AgentAdapter | None = None,
        checkout: str | None = None,
        base: str | None = None,
    ) -> StartedAgent:
        """Start an agent with the configuration of ``parent_id``.

        Args:
            tool_params: Parameters to set on the agent's tools, by tool
                name, over the ones it inherits.
            adapt_agent: Applied last to the agent it inherits.
            checkout: A checkout that exists already, for the agent to work
                in; ``isolation`` then only says what kind it is.
            base: The commit a worktree of its own is made from; the commit
                the agent it derives from is at when None.

        Raises:
            NotFound: The parent conversation does not exist.
            ConversationRunLimitExceeded: The server cannot run another
                conversation now. Nothing was started.
        """
        ...

    async def start_from_profile(
        self,
        profile: str,
        parent_id: UUID,
        conversation_id: UUID,
        tools: Sequence[Tool],
        *,
        title: str,
        task: str,
        isolation: IsolationMode,
        tool_params: ToolParams | None = None,
        adapt_agent: AgentAdapter | None = None,
        checkout: str | None = None,
        base: str | None = None,
    ) -> StartedAgent:
        """Start an agent from a stored agent profile, in the workspace of
        ``parent_id`` and as its child.

        Args:
            profile: The name of the agent profile.
            tools: The director's tools, as for ``start_root``.

        Raises:
            NotFound: The parent conversation or the profile does not exist.
            ConversationRunLimitExceeded: The server cannot run another
                conversation now. Nothing was started.
        """
        ...

    async def agent_kind(self, conversation_id: UUID) -> AgentKind | None:
        """Whether an agent runs its own tools; None when it is gone."""
        ...

    async def profile_kind(self, profile: str) -> AgentKind | None:
        """Whether the agents of a stored profile run their own tools; None
        when there is no such profile."""
        ...

    async def send(self, conversation_id: UUID, text: str) -> None:
        """Deliver a message and make sure the agent runs to read it.

        Raises:
            NotFound: The conversation does not exist.
        """
        ...

    async def started(self, conversation_id: UUID) -> StartedAgent | None:
        """Where an agent that has a conversation works; None when it has
        none."""
        ...

    async def pause(self, conversation_id: UUID) -> None:
        """Have an agent stop after the step it is in. A conversation that
        is gone is fine."""
        ...

    async def resume(self, conversation_id: UUID, note: str | None) -> None:
        """Have an agent that was stopped carry on.

        Args:
            note: What to tell it first; None to tell it nothing.

        Raises:
            NotFound: The conversation does not exist.
        """
        ...

    async def stop(self, conversation_id: UUID) -> None:
        """Stop an agent where it is. A conversation that is gone is fine."""
        ...

    async def delete(self, conversation_id: UUID) -> None:
        """Delete an agent's conversation, and its worktree when no other
        conversation works in it. A conversation that is gone is fine."""
        ...

    async def statuses(
        self, conversation_ids: Collection[UUID]
    ) -> dict[UUID, ConversationExecutionStatus]:
        """The status of each conversation that exists."""
        ...

    async def failure(self, conversation_id: UUID) -> str | None:
        """What a conversation that failed last said of it; None when it
        said nothing or does not exist."""
        ...

    async def condensed(self, conversation_id: UUID) -> str | None:
        """The last time a conversation's history was shortened to fit its
        model, as an id that differs each time; None when it never was, or
        when its agent keeps its own history and does not say."""
        ...

    async def usage(self, conversation_ids: Collection[UUID]) -> dict[UUID, Usage]:
        """What each conversation's agent has used of its model so far, with
        the director's own calls on that agent's model. One that does not
        exist is left out."""
        ...

    def on_status(self, listener: ExecutionStatusListener) -> Callable[[], None]:
        """Hear every status change of every conversation, until stopped."""
        ...

    def on_action(self, guard: ActionGuard) -> Callable[[], None]:
        """Let ``guard`` refuse actions of any conversation, until stopped.

        It is asked before an action runs, on the conversation's own thread.
        """
        ...

    def on_resume(self, adapter: ResumeAdapter) -> Callable[[], None]:
        """Pass the saved agent of any conversation that is loaded again
        through ``adapter`` before it starts, until stopped."""
        ...

    def fresh_shell(self, conversation_id: UUID, *, always: bool) -> bool:
        """Start the shell of a conversation's terminal again, as it was
        given, if it has exited or ``always``. Safe from any thread.

        Returns:
            Whether the terminal has a new shell now.
        """
        ...

    async def summarize(self, conversation_id: UUID, task: str) -> TeamSummary | None:
        """Summarize ``task`` with the model of an agent, apart from its work.

        An agent that runs its own tools is asked in a new, empty session
        of its own.

        Returns:
            None when the model gave nothing usable.

        Raises:
            NotFound: The conversation does not exist.
        """
        ...

    async def ask(
        self, conversation_id: UUID, system: str, user: str, *, usage_id: str
    ) -> str | None:
        """Ask the model of an agent one question, apart from its work.

        An agent that runs its own tools is asked in a new, empty session
        of its own.

        Args:
            usage_id: What the call's cost is counted under.

        Returns:
            The answer; None when the model gave none.

        Raises:
            NotFound: The conversation does not exist.
        """
        ...

    async def ask_agent(self, conversation_id: UUID, question: str) -> str | None:
        """Ask an agent one question on top of its conversation so far.

        Nothing of it is kept in the conversation, and the agent's work is
        not disturbed.

        Returns:
            The answer; None when the agent gave none.

        Raises:
            NotFound: The conversation does not exist.
        """
        ...

    async def rename(self, conversation_id: UUID, title: str) -> None:
        """Give a conversation a new title.

        Raises:
            NotFound: The conversation does not exist.
        """
        ...

    async def mark_joined(self, conversation_id: UUID) -> None:
        """Tag a conversation as one the human has written in
        (``HUMAN_JOINED``), keeping its other tags.

        Raises:
            NotFound: The conversation does not exist.
        """
        ...


class ConversationTeamLauncher:
    """Runs the org's agents as conversations of this server."""

    def __init__(self, conversations: ConversationService) -> None:
        # What the director's own model calls used, by the conversation
        # whose agent's model they ran on.
        self._own_use: dict[UUID, Usage] = {}
        # What each conversation had used when it was last counted.
        self._counted: dict[UUID, Usage] = {}
        self._conversations = conversations

    async def _start(
        self, request: StartConversationRequest, **options: Any
    ) -> tuple[ConversationInfo, bool]:
        """Start a conversation, refused as the route that starts any
        conversation refuses it."""
        try:
            return await self._conversations.start_conversation(request, **options)
        except (ProfileNotFound, AgentLaunchError, LaunchStoreError) as error:
            raise launch_error(error) from error
        except (
            ClientToolRegistrationError,
            InvalidParentConversation,
            UnavailableAgentTool,
        ) as error:
            raise Unprocessable(str(error)) from error

    async def start_root(
        self,
        request: StartConversationRequest,
        tools: Sequence[Tool],
        *,
        title: str,
        tool_params: ToolParams | None = None,
        adapt_agent: AgentAdapter | None = None,
    ) -> StartedAgent:
        info, is_new = await self._start(
            request,
            server_tools=tools,
            tool_params=tool_params,
            adapt_agent=adapt_agent,
        )
        if not is_new:
            raise Conflict(f"Conversation {info.id} already exists")
        await self.rename(info.id, title)
        return StartedAgent(
            workspace=str(info.workspace.working_dir),
            isolation="worktree" if request.worktree else "shared",
            **_kind_of(info.agent),
        )

    async def start_derived(
        self,
        parent_id: UUID,
        conversation_id: UUID,
        *,
        title: str,
        task: str,
        isolation: IsolationMode,
        tool_params: ToolParams | None = None,
        adapt_agent: AgentAdapter | None = None,
        checkout: str | None = None,
        base: str | None = None,
    ) -> StartedAgent:
        started = await self._conversations.start_child_conversation(
            parent_id,
            StartChildConversationRequest(task=task, title=title, isolation=isolation),
            child_id=conversation_id,
            # A sub-team continues from its parent's work, not from the
            # repository's default branch. A session starts from the commit
            # the repository's checkout is at.
            worktree_options=ConversationWorktreeOptions(base="ref", ref=base)
            if base
            else ConversationWorktreeOptions(base="head"),
            tool_params=tool_params,
            # The human wrote in the conversation it comes from, not in it.
            extra_tags={**STARTED_BY_DIRECTOR, **dict.fromkeys(HUMAN_JOINED)},
            # Nobody is there to confirm what it does: the director's guard
            # and its sandbox are what hold it.
            confirmation_policy=NeverConfirm(),
            adapt_agent=adapt_agent,
            workspace_dir=checkout,
        )
        if started is None or started.workspace is None:
            raise NotFound(f"Conversation {parent_id} does not exist")
        return StartedAgent(
            workspace=started.workspace,
            isolation=isolation if checkout else started.isolation or "shared",
            **_kind_of(await self._agent(conversation_id)),
        )

    async def start_from_profile(
        self,
        profile: str,
        parent_id: UUID,
        conversation_id: UUID,
        tools: Sequence[Tool],
        *,
        title: str,
        task: str,
        isolation: IsolationMode,
        tool_params: ToolParams | None = None,
        adapt_agent: AgentAdapter | None = None,
        checkout: str | None = None,
        base: str | None = None,
    ) -> StartedAgent:
        parent = await self._conversations.get_event_service(parent_id)
        if parent is None:
            raise NotFound(f"Conversation {parent_id} does not exist")
        try:
            stored = await run_store(self._profile, profile)
        except (FileNotFoundError, Invalid) as error:
            raise NotFound(f"There is no agent profile named {profile!r}") from error
        workspace = parent.stored.workspace
        if checkout:
            workspace = workspace.model_copy(update={"working_dir": checkout})
        request = StartConversationRequest(
            agent_profile_id=stored.id,
            workspace=workspace,
            conversation_id=conversation_id,
            # A conversation's parent is in its own workspace; a team started
            # again in a checkout of its own is not.
            parent_conversation_id=None if checkout else parent_id,
            initial_message=SendMessageRequest(
                role="user", content=[TextContent(text=task)], run=True
            ),
            worktree=isolation == "worktree" and not checkout,
            worktree_options=ConversationWorktreeOptions(base="ref", ref=base)
            if base
            else ConversationWorktreeOptions(base="head"),
            tags=STARTED_BY_DIRECTOR,
            autotitle=False,
            # It spends under the same caps as the agent it is started for.
            max_iterations=parent.stored.max_iterations,
            max_budget_per_run=parent.get_conversation().max_budget_per_run,
        )
        info, is_new = await self._start(
            request,
            server_tools=tools,
            tool_params=tool_params,
            adapt_agent=adapt_agent,
        )
        if not is_new:
            raise Conflict(f"Conversation {info.id} already exists")
        await self.rename(info.id, title)
        return StartedAgent(
            workspace=str(info.workspace.working_dir),
            isolation=isolation,
            **_kind_of(info.agent),
        )

    async def agent_kind(self, conversation_id: UUID) -> AgentKind | None:
        try:
            agent = await self._agent(conversation_id)
        except NotFound:
            return None
        return "acp" if isinstance(agent, ACPAgent) else "openhands"

    def _profile(self, name: str) -> OpenHandsAgentProfile | ACPAgentProfile:
        """An agent profile of the server the conversations belong to.

        Raises:
            FileNotFoundError: There is none of that name.
        """
        stores = self._conversations.stores
        if stores is None:
            raise FileNotFoundError(name)
        return stores.agent_profiles.load(name)

    async def profile_kind(self, profile: str) -> AgentKind | None:
        try:
            stored = await run_store(self._profile, profile)
        except (FileNotFoundError, Invalid):
            return None
        return "acp" if isinstance(stored, ACPAgentProfile) else "openhands"

    async def _agent(self, conversation_id: UUID) -> AgentBase:
        event_service = await self._conversations.get_event_service(conversation_id)
        if event_service is None:
            raise NotFound(f"Conversation {conversation_id} does not exist")
        return event_service.get_conversation().agent

    async def send(self, conversation_id: UUID, text: str) -> None:
        event_service = await self._conversations.get_event_service(conversation_id)
        if event_service is None:
            raise NotFound(f"Conversation {conversation_id} does not exist")
        message = Message(role="user", content=[TextContent(text=text)])
        if isinstance(event_service.get_conversation().agent, ACPAgent):
            # An agent that runs its own tools writes no calls of ours to
            # stand between, and a message to it replaces its prompt.
            try:
                await event_service.send_message(message, True)
            except ConversationRunLimitExceeded:
                # The message is saved; only the run still has to start.
                with suppress(ValueError):
                    await event_service.run(wait_for_capacity=True)
            return
        await event_service.stop_goal_loop()
        await self._write_between_steps(event_service, message)
        try:
            await event_service.run()
        except (ConversationRunLimitExceeded, ConversationAlreadyRunning):
            # The message is saved. A run that goes on reads it; one that
            # is ending, or has no room yet, is started for it.
            with suppress(ValueError):
                await event_service.run_saved_message_when_free()
        except ValueError:
            pass

    async def _write_between_steps(
        self, event_service: EventService, message: Message
    ) -> None:
        """Write a message once every tool call of the conversation has its
        result.

        A step writes its tool calls, lets go of the conversation for a
        moment before it runs them, and writes their results after. A
        message that is written in that moment stands between the calls and
        their results, and a model that wants each result right after its
        call (Bedrock, Anthropic) refuses the conversation from then on. The
        director writes to agents at any time, so the look and the write
        are one hold of the conversation: a step cannot write its calls in
        between. Calls that stay open (one that waits to be confirmed) are
        waited for ``OPEN_CALLS_WAIT_SECONDS`` at most.
        """
        conversation = event_service.get_conversation()
        state = conversation.state

        def write(anyway: bool) -> bool:
            with state:
                if not anyway and _has_open_calls(
                    state.active_branch(OPEN_CALLS_LOOKED_AT)
                ):
                    return False
                conversation.send_message(message)
                return True

        waited = 0.0
        while waited < OPEN_CALLS_WAIT_SECONDS:
            if await event_service.run_state_op(write, False):
                return
            await asyncio.sleep(OPEN_CALLS_POLL_SECONDS)
            waited += OPEN_CALLS_POLL_SECONDS
        logger.warning("A message is sent to a conversation whose calls stay open")
        await event_service.run_state_op(write, True)

    async def started(self, conversation_id: UUID) -> StartedAgent | None:
        event_service = await self._conversations.get_event_service(conversation_id)
        if event_service is None:
            return None
        working_dir = event_service.stored.workspace.working_dir
        own = conversation_worktree_dir(
            self._conversations.conversation_worktree_root, working_dir
        )
        return StartedAgent(
            workspace=str(working_dir),
            isolation="worktree" if own is not None else "shared",
            **_kind_of(event_service.get_conversation().agent),
        )

    async def pause(self, conversation_id: UUID) -> None:
        await self._conversations.pause_conversation(conversation_id)

    async def resume(self, conversation_id: UUID, note: str | None) -> None:
        if note is not None:
            await self.send(conversation_id, note)
            return
        event_service = await self._conversations.get_event_service(conversation_id)
        if event_service is None:
            raise NotFound(f"Conversation {conversation_id} does not exist")
        with suppress(ValueError):  # it runs already
            await event_service.run(wait_for_capacity=True)

    async def stop(self, conversation_id: UUID) -> None:
        await self._conversations.interrupt_conversation(conversation_id)

    async def delete(self, conversation_id: UUID) -> None:
        await self._conversations.delete_conversation(conversation_id)

    async def statuses(
        self, conversation_ids: Collection[UUID]
    ) -> dict[UUID, ConversationExecutionStatus]:
        return await self._conversations.get_execution_statuses(conversation_ids)

    async def failure(self, conversation_id: UUID) -> str | None:
        event_service = await self._conversations.get_event_service(conversation_id)
        if event_service is None:
            return None
        page = await event_service.search_events(
            limit=1,
            kind=ConversationErrorEvent.__name__,
            sort_order=EventSortOrder.TIMESTAMP_DESC,
        )
        for event in page.items:
            if isinstance(event, ConversationErrorEvent):
                return f"{event.code}: {event.detail}"
        return None

    async def condensed(self, conversation_id: UUID) -> str | None:
        event_service = await self._conversations.get_event_service(conversation_id)
        if event_service is None:
            return None
        page = await event_service.search_events(
            limit=1,
            kind=Condensation.__name__,
            sort_order=EventSortOrder.TIMESTAMP_DESC,
        )
        return next((str(event.id) for event in page.items), None)

    async def usage(self, conversation_ids: Collection[UUID]) -> dict[UUID, Usage]:
        found: dict[UUID, Usage] = {}
        conversations = self._conversations
        for conversation_id in conversation_ids:
            # Counting must not keep a conversation from being evicted for
            # being idle; one that was has used nothing since it was counted.
            event_service = conversations.loaded_event_service(conversation_id)
            if event_service is None and conversation_id in self._counted:
                found[conversation_id] = self._counted[conversation_id]
                continue
            event_service = event_service or await conversations.get_event_service(
                conversation_id
            )
            if event_service is None:
                continue
            try:
                state = await event_service.get_state()
            except ValueError:
                continue
            used = self._own_use.get(conversation_id, Usage())
            own_model = isinstance(state.agent, ACPAgent)
            for metrics in state.stats.usage_to_metrics.values():
                used = used.plus(_used(metrics, own_model=own_model))
            found[conversation_id] = self._counted[conversation_id] = used
        return found

    def on_status(self, listener: ExecutionStatusListener) -> Callable[[], None]:
        return self._conversations.add_execution_status_listener(listener)

    def on_action(self, guard: ActionGuard) -> Callable[[], None]:
        return self._conversations.add_action_guard(guard)

    def on_resume(self, adapter: ResumeAdapter) -> Callable[[], None]:
        return self._conversations.add_resume_adapter(adapter)

    def fresh_shell(self, conversation_id: UUID, *, always: bool) -> bool:
        running = (self._conversations._event_services or {}).get(conversation_id)
        try:
            agent = running.get_conversation().agent if running else None
            tool = agent.tools_map.get("terminal") if agent else None
        except (RuntimeError, ValueError):
            return False
        executor = getattr(tool, "executor", None)
        if not isinstance(executor, TerminalExecutor):
            return False
        if not always and not shells.has_exited(executor):
            return False
        return shells.start_again(executor)

    async def summarize(self, conversation_id: UUID, task: str) -> TeamSummary | None:
        agent = await self._agent(conversation_id)
        if isinstance(agent, ACPAgent):
            answer = await self._ask_aside(conversation_id, summary_question(task))
            return parse_summary(answer) if answer else None
        return await asyncio.to_thread(summarize_team, agent.llm, task)

    async def ask(
        self, conversation_id: UUID, system: str, user: str, *, usage_id: str
    ) -> str | None:
        agent = await self._agent(conversation_id)
        if isinstance(agent, ACPAgent):
            return await self._ask_aside(conversation_id, f"{system}\n\n{user}")
        # A copy counts for itself, so what it uses is added here.
        llm = agent.llm.model_copy(update={"usage_id": usage_id})
        answer, used = await asyncio.to_thread(_ask, llm, system, user)
        self._own_use[conversation_id] = self._own_use.get(
            conversation_id, Usage()
        ).plus(used)
        return answer

    async def ask_agent(self, conversation_id: UUID, question: str) -> str | None:
        event_service = await self._conversations.get_event_service(conversation_id)
        if event_service is None:
            raise NotFound(f"Conversation {conversation_id} does not exist")
        try:
            answer = await event_service.ask_agent(question)
        except NotImplementedError as error:
            # Not a failure: some agents cannot be asked this way at all.
            logger.info("%s", error)
            return None
        except Exception:
            logger.warning("An agent did not answer the director", exc_info=True)
            return None
        return strip_reasoning_blocks(answer).strip() or None

    async def _ask_aside(self, conversation_id: UUID, question: str) -> str | None:
        """Ask an agent that has no model the server can call, in a new and
        empty session of its own: nothing of its conversation is needed, and
        it can be asked before its first turn."""
        event_service = await self._conversations.get_event_service(conversation_id)
        if event_service is None:
            raise NotFound(f"Conversation {conversation_id} does not exist")
        try:
            answer = await event_service.ask_aside(question)
        except Exception:
            logger.warning("An agent did not answer the director", exc_info=True)
            return None
        return strip_reasoning_blocks(answer or "").strip() or None

    async def rename(self, conversation_id: UUID, title: str) -> None:
        updated = await self._conversations.update_conversation(
            conversation_id, UpdateConversationRequest(title=title)
        )
        if not updated:
            raise NotFound(f"Conversation {conversation_id} does not exist")

    async def mark_joined(self, conversation_id: UUID) -> None:
        info = await self._conversations.get_conversation(conversation_id)
        if info is None:
            raise NotFound(f"Conversation {conversation_id} does not exist")
        if all(info.tags.get(key) == value for key, value in HUMAN_JOINED.items()):
            return
        await self._conversations.update_conversation(
            conversation_id,
            UpdateConversationRequest(tags={**info.tags, **HUMAN_JOINED}),
        )


def _has_open_calls(events: Sequence[Event]) -> bool:
    """Whether a tool call among ``events`` has no result after it. A call
    that could not be read counts too: its error is written as its result."""
    answered: set[str] = set()
    for event in reversed(events):
        if isinstance(event, ObservationBaseEvent):
            answered.add(event.tool_call_id)
        elif isinstance(event, ActionEvent) and event.tool_call_id not in answered:
            return True
    return False


def _kind_of(agent: AgentBase) -> dict[str, Any]:
    if isinstance(agent, ACPAgent):
        return {"kind": "acp", "acp_server": agent.acp_server, "model": agent.acp_model}
    return {"kind": "openhands", "model": agent.llm.model}


def _ask(llm: LLM, system: str, user: str) -> tuple[str | None, Usage]:
    """One call of a model: its answer, and what the call used."""
    messages = [
        Message(role="system", content=[TextContent(text=system)]),
        Message(role="user", content=[TextContent(text=user)]),
    ]
    try:
        response = llm.generate(messages, store=False)
    except Exception:
        logger.warning("A model call of the director failed", exc_info=True)
        return None, Usage()
    text = "".join(
        part.text for part in response.message.content if isinstance(part, TextContent)
    )
    used = _used(response.metrics, own_model=False)
    return strip_reasoning_blocks(text).strip() or None, used


def _used(metrics: MetricsSnapshot, *, own_model: bool) -> Usage:
    """What one model of a conversation used, with a cost.

    Args:
        own_model: The agent runs its own model (an ``ACPAgent``). It
            reports what it read from and wrote to its cache apart from its
            input, and its cost itself.
    """
    tokens = metrics.accumulated_token_usage
    if tokens is None:
        return Usage(cost=metrics.accumulated_cost)
    read = tokens.prompt_tokens
    if own_model:
        read += tokens.cache_read_tokens + tokens.cache_write_tokens
    cost = metrics.accumulated_cost
    unpriced = 0
    if cost <= 0 and read + tokens.completion_tokens > 0:
        # The model said nothing of cost: the public price list does.
        derived = None if own_model else priced(metrics.model_name, tokens)
        if derived is None:
            unpriced = read + tokens.completion_tokens
        cost = derived or 0.0
    return Usage(
        input_tokens=read,
        output_tokens=tokens.completion_tokens,
        cost=cost,
        unpriced_tokens=unpriced,
    )
