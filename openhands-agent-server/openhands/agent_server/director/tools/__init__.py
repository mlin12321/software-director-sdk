"""The tools the agents of an org use to work as one.

Importing this package registers them. They run in the server's own process
against its director, so they exist only in the agent server.
"""

from openhands.agent_server.director.tool_registry import register_director_tool
from openhands.agent_server.director.tools.definition import (
    ApproveTeamsTool,
    DeclineTeamsTool,
    HandOverTool,
    MsgIcTool,
    MsgManagerTool,
    MsgMemberTool,
    MsgTeamTool,
    ProposeTeamsTool,
    PruneTeamTool,
    RaiseEscalationTool,
    ReadTeamActivityTool,
    ReadTeamContextTool,
    ResolveEscalationTool,
    ReviewTeamTool,
    SettleTeamsTool,
    StopTeamTool,
    SubmitReviewTool,
)
from openhands.agent_server.director.tools.spec import ToolSpec
from openhands.agent_server.director.tools.sub_agents import HeldTaskToolSet


__all__ = [
    "ApproveTeamsTool",
    "SettleTeamsTool",
    "DeclineTeamsTool",
    "HandOverTool",
    "HeldTaskToolSet",
    "MsgIcTool",
    "MsgManagerTool",
    "MsgMemberTool",
    "MsgTeamTool",
    "ProposeTeamsTool",
    "PruneTeamTool",
    "RaiseEscalationTool",
    "ReadTeamActivityTool",
    "ReadTeamContextTool",
    "ResolveEscalationTool",
    "ReviewTeamTool",
    "StopTeamTool",
    "SubmitReviewTool",
    "ToolSpec",
    "register_director_tool",
]
