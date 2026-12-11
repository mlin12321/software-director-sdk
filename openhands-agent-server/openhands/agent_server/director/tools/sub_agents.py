"""The `task` tool of an agent of an org.

It is the SDK's, and starts the agents the SDK's does. Each one it starts,
and each one those start, is held as the agent of the org it was given to:
it has that agent's tools as they are, and each of its actions is checked
as that agent's.
"""

from typing import Any, ClassVar
from uuid import UUID

from openhands.agent_server.director.runtime import current_director
from openhands.agent_server.director.sub_agents import HELD_TASKS, tools_as_caller
from openhands.sdk import Agent
from openhands.sdk.conversation.impl.local_conversation import LocalConversation
from openhands.sdk.conversation.state import (
    ConversationExecutionStatus,
    ConversationState,
)
from openhands.sdk.event.conversation_error import ConversationErrorEvent
from openhands.sdk.logger import get_logger
from openhands.sdk.subagent.registry import AgentFactory
from openhands.sdk.tool import ToolDefinition, register_tool
from openhands.tools.task.definition import TaskAction, TaskObservation, TaskToolSet
from openhands.tools.task.impl import TaskExecutor
from openhands.tools.task.manager import Task, TaskManager


logger = get_logger(__name__)

# Said with the tool: an agent sees it exactly when it has the tool.
SUB_AGENTS_TEXT = """

An agent you start here works as you: it may write where you may and
nowhere else, and what it changes is your work, so read it before you
commit. Use one for work you hand off and take back within your own task: a
survey, a look-up, a check, leg-work done side by side. Several calls in one
reply run side by side, and you wait for the slowest. Tell it all it needs:
it knows nothing of your team or of what you found out. Say what is enough:
it has {steps} steps, and is then asked for what it has. A part of the code that
someone should own over time is a team's, not a sub-agent's."""

# The steps an agent that was started takes before it is asked to report.
# One with no end in sight took the 500 a conversation allows and came back
# with nothing.
SUB_AGENT_STEPS = 120
# The steps it has to say what it found once those are used up.
_STEPS_TO_REPORT = 3
OUT_OF_STEPS = (
    "You have used the steps you had. Start nothing new. Report now what you "
    "found and what is left undone: only your reply reaches the agent that "
    "started you."
)


class HeldTaskManager(TaskManager):
    """Starts agents held as ``caller``, an agent of an org."""

    def __init__(self, caller: UUID) -> None:
        super().__init__()
        self._caller = caller

    def _get_sub_agent_from_factory(self, factory: AgentFactory) -> Agent:
        name = factory.definition.name
        if factory.definition.hooks:
            # Its hooks would run as commands of the server's own, which
            # nothing holds to the team's folder.
            raise ValueError(
                f"Agent '{name}' runs hooks, which nothing holds to your team's folder."
            )
        agent = super()._get_sub_agent_from_factory(factory)
        if not isinstance(agent, Agent):
            raise ValueError(
                f"Agent '{name}' runs its own tools, which nothing holds to "
                "your team's folder."
            )
        of_the_director = current_director().team_types.tool_names
        own = sorted(tool.name for tool in agent.tools if tool.name in of_the_director)
        if own:
            raise ValueError(
                f"Agent '{name}' uses {', '.join(own)}, which only a member of "
                "a team uses."
            )
        try:
            tools = tools_as_caller(
                agent.tools, self.parent_conversation.agent.tools, str(self._caller)
            )
        except ValueError as refused:
            raise ValueError(f"Agent '{name}' was not started. {refused}") from None
        return agent.model_copy(
            update={
                "tools": tools,
                "tool_concurrency_limit": (
                    self.parent_conversation.agent.tool_concurrency_limit
                ),
            }
        )

    def _get_conversation(self, *args: Any, **kwargs: Any) -> LocalConversation:
        conversation = super()._get_conversation(*args, **kwargs)
        conversation.max_iteration_per_run = min(
            conversation.max_iteration_per_run, SUB_AGENT_STEPS
        )
        return conversation

    def _run_until_finished(self, task_id: str, conversation: LocalConversation) -> int:
        rejected = super()._run_until_finished(task_id, conversation)
        out_of_steps = any(
            isinstance(event, ConversationErrorEvent)
            and event.code == "MaxIterationsReached"
            for event in conversation.state.events
        )
        if (
            conversation.state.execution_status != ConversationExecutionStatus.ERROR
            or not out_of_steps
        ):
            return rejected
        # What it found is in its history, which ends with it: it is asked
        # for it once.
        conversation.max_iteration_per_run = _STEPS_TO_REPORT
        conversation.send_message(OUT_OF_STEPS)
        return rejected + super()._run_until_finished(task_id, conversation)

    def _run_task(self, task: Task, prompt: str) -> Task:
        try:
            if task.conversation is None:
                raise RuntimeError(f"Task '{task.id}' has no conversation to run.")
            held = current_director().sub_agents.held(self._caller, task.conversation)
            held.__enter__()
        except Exception as error:
            # An agent nothing holds is not run.
            logger.exception("A sub-agent could not be held, so it was not started")
            task.set_error(f"The agent was not started: nothing held it ({error}).")
            self._evict_task(task)
            return task
        try:
            return super()._run_task(task, prompt)
        finally:
            held.__exit__(None, None, None)


class HeldTaskToolSet(ToolDefinition[TaskAction, TaskObservation]):
    """The `task` tool, starting agents held as an agent of an org."""

    name: ClassVar[str] = HELD_TASKS
    user_selectable: ClassVar[bool] = False

    @classmethod
    def create(  # type: ignore[override]
        cls, conv_state: ConversationState, held_as: str
    ) -> list[ToolDefinition]:
        """Create the tool.

        Args:
            held_as: The conversation of the agent of the org that the
                agents this starts are held as.
        """
        executor = TaskExecutor(manager=HeldTaskManager(UUID(held_as)))
        return [
            tool.model_copy(
                update={
                    "executor": executor,
                    "description": tool.description
                    + SUB_AGENTS_TEXT.format(steps=SUB_AGENT_STEPS),
                }
            )
            for tool in TaskToolSet.create(conv_state)
        ]


register_tool(HeldTaskToolSet.name, HeldTaskToolSet)
