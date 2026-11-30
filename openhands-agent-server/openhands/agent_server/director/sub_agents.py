"""The tools of an agent that another agent of an org started.

An agent of an org is held to its team's folder by the tools it was
started with: the shell its terminal runs, and the director's check of
each action. An agent it starts with the `task` tool is a conversation the
director does not know, so it is held as the agent of the org the chain
began at: it has that agent's tools as they are, and no others.
"""

from collections.abc import Sequence

from openhands.sdk.tool import Tool
from openhands.sdk.tool.defaults import SUB_AGENT_TOOL_NAME, canonical_tool_name
from openhands.sdk.tool.registry import registered_tool_class


# The tool an agent of an org starts agents with: the SDK's, with the
# agents it starts held as the agent of the org named in its params.
HELD_TASKS = "held_task_tool_set"
# In that tool's params: the conversation of the agent of the org.
HELD_AS = "held_as"
_STARTS_AGENTS = (SUB_AGENT_TOOL_NAME, "task", HELD_TASKS)
# Most agents one agent of an org runs at once: that many of its tool calls
# run side by side.
SIDE_BY_SIDE = 4


def starts_agents(tool: Tool) -> bool:
    return (
        tool.name in _STARTS_AGENTS or canonical_tool_name(tool.name) in _STARTS_AGENTS
    )


def held_tools(tools: Sequence[Tool], caller: str) -> list[Tool]:
    """``tools`` with the one that starts agents held as ``caller``.

    Args:
        caller: The conversation of the agent of the org. A tool that is
            held as another already (an agent derived from that one
            carries its tools) is held as this one.
    """
    held: list[Tool] = []
    for tool in tools:
        if not starts_agents(tool):
            held.append(tool)
        elif not any(kept.name == HELD_TASKS for kept in held):
            held.append(Tool(name=HELD_TASKS, params={HELD_AS: caller}))
    return held


def tools_as_caller(
    wanted: Sequence[Tool], own: Sequence[Tool], caller: str
) -> list[Tool]:
    """The tools of an agent that the one with ``own`` starts.

    Each is the starting agent's own, with its params: its terminal runs
    the same shell. A tool that keeps its state in the conversation
    (a list of tasks) is the started agent's own.

    Raises:
        ValueError: ``wanted`` has a tool the starting agent has not.
    """
    has = {canonical_tool_name(tool.name): tool for tool in held_tools(own, caller)}
    tools: list[Tool] = []
    missing: list[str] = []
    for tool in held_tools(wanted, caller):
        name = canonical_tool_name(tool.name)
        tool_class = registered_tool_class(name)
        if name in has:
            tools.append(has[name])
        elif tool_class is not None and tool_class.conversation_local:
            tools.append(tool)
        else:
            missing.append(name)
    if missing:
        raise ValueError(
            f"It uses {', '.join(sorted(missing))}, which you do not have: an "
            "agent you start works with your tools."
        )
    return tools
