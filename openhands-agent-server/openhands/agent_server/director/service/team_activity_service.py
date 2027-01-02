"""What the teams of the org are doing right now, as the team above sees
it: the calls the member that works in each folder made lately, kept as
they are made, beside what its folder holds."""

import threading
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import UUID

from openhands.agent_server.director.environment.checkouts import Checkouts
from openhands.agent_server.director.models import SessionTeam
from openhands.agent_server.director.org_store import OrgStore
from openhands.agent_server.director.service.team_type_service import (
    DIRECTOR_TOOL_NAMES,
    TeamTypeService,
)
from openhands.sdk.event import ActionEvent


# How many of an agent's last calls are kept, and how much of what each
# was made on.
WINDOW = 25
TARGET_CHARS = 200
# How many of the files a team has not committed are named.
SHOWN_FILES = 8
# What a call was made on: the first of these its arguments hold.
_TARGETS = ("file_path", "path", "command", "pattern")
# Calls with which an agent looks at nothing: the director's own tools and
# those with which it only thinks or ends its turn.
_NO_LOOK = frozenset({*DIRECTOR_TOOL_NAMES, "think", "finish"})


@dataclass(frozen=True)
class ToolCall:
    """One call an agent was about to make.

    Attributes:
        tool: The tool's name.
        target: What it was made on: a file, a command, a pattern.
        at: When the agent was about to make it.
    """

    tool: str
    target: str
    at: datetime


@dataclass
class TeamActivityService:
    """Keeps the last calls of each agent of the org and says how a team
    stands by them.

    A team above reads this in place of what the team below chooses to
    say of itself. The calls are kept as the agents are about to make
    them, whether or not they are then refused, and only for as long as
    the server runs: after it starts again a team shows none until its
    agent makes one.
    """

    find_org: Callable[[], OrgStore | None]
    team_types: TeamTypeService
    checkouts: Checkouts
    clock: Callable[[], datetime]
    running: Callable[[], set[str]]
    """The conversations that are in a turn."""
    window: int = WINDOW
    _calls: dict[str, deque[ToolCall]] = field(default_factory=dict, init=False)
    _seen: dict[str, int] = field(default_factory=dict, init=False)
    # When each agent last read or ran something.
    _looked_at: dict[str, datetime] = field(default_factory=dict, init=False)
    _ran_at: dict[str, datetime] = field(default_factory=dict, init=False)
    # The reviews an agent was told once to look at before it accepts.
    _told_to_look: set[tuple[str, str]] = field(default_factory=set, init=False)
    _turned_to: dict[str, datetime] = field(default_factory=dict, init=False)
    # How many calls of a team's agent had been seen, and when, as the team
    # above last looked.
    _looked: dict[str, tuple[int, datetime]] = field(default_factory=dict, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)

    def note_action(self, conversation_id: UUID, event: ActionEvent) -> None:
        """Keep the call an agent of the org is about to make. It refuses
        nothing. Called on the agent's own thread, before the action runs."""
        store = self.find_org()
        if store is None or event.action is None:
            return None
        conversation = str(conversation_id)
        if (
            store.find_by_conversation(conversation) is None
            and store.find_mode(conversation) is None
        ):
            return None
        arguments = event.action.model_dump()
        target = next(
            (str(arguments[name]) for name in _TARGETS if arguments.get(name)), ""
        )
        call = ToolCall(
            tool=event.tool_name,
            target=" ".join(target.split())[:TARGET_CHARS],
            at=self.clock(),
        )
        with self._lock:
            self._calls.setdefault(conversation, deque(maxlen=self.window)).append(call)
            self._seen[conversation] = self._seen.get(conversation, 0) + 1
            if call.tool not in _NO_LOOK:
                self._looked_at[conversation] = call.at
            if call.tool == "terminal":
                self._ran_at[conversation] = call.at
        return None

    def ran_since(self, conversation_id: str | None, then: datetime) -> bool | None:
        """Whether an agent ran a command since ``then``; None where it was
        never seen to run one (an agent that runs its own tools or has no
        shell, or none run since the server started)."""
        with self._lock:
            last = self._ran_at.get(conversation_id or "")
        return None if last is None else last >= then

    def looked_since(self, conversation_id: str, then: datetime) -> bool | None:
        """Whether an agent read or ran anything since ``then``; None where
        its calls are not seen here (an agent that runs its own tools, or
        none made since the server started)."""
        with self._lock:
            if not self._seen.get(conversation_id):
                return None
            last = self._looked_at.get(conversation_id)
        return last is not None and last >= then

    def first_told_to_look(self, conversation_id: str, review: str) -> bool:
        """Note that an agent is told to look at the work of ``review``
        before it accepts it. False when it was told so before: it is told
        once, and then believed."""
        with self._lock:
            told = (conversation_id, review) in self._told_to_look
            self._told_to_look.add((conversation_id, review))
        return not told

    def turned_to(self, team_id: str) -> None:
        """The team above wrote to a team or stopped it just now."""
        with self._lock:
            self._turned_to[team_id] = self.clock()

    def _minutes_since(self, then: datetime | None) -> int | None:
        if then is None:
            return None
        return max(0, int((self.clock() - then).total_seconds() // 60))

    def activity_of(self, team: SessionTeam) -> dict[str, Any]:
        """How a team stands right now: what the member that works in its
        folder did since the team above last looked, and what that folder
        holds. A first look shows the last calls that are kept."""
        writer = self.team_types.writer_conversation(team)
        with self._lock:
            calls = list(self._calls.get(writer or "", ()))
            seen = self._seen.get(writer or "", 0)
            turned_to = self._turned_to.get(team.id)
            looked = self._looked.get(team.id)
            self._looked[team.id] = (seen, self.clock())
        new = seen if looked is None else seen - looked[0]
        calls = calls[-new:] if new > 0 else []
        workspace = Path(team.worktree_path)
        files = self.checkouts.uncommitted(workspace, team.boundary.path)
        last = self.checkouts.last_change(workspace, team.boundary.path)
        return {
            "team_id": team.id,
            "team": team.title,
            "path": team.boundary.path,
            "started": writer is not None,
            "in_a_turn": writer in self.running(),
            "review": team.review.state if team.review else None,
            "stopped": team.stopped.reason if team.stopped else None,
            "calls_seen": seen,
            "minutes_since_you_last_looked": self._minutes_since(
                looked[1] if looked else None
            ),
            "calls_since_you_last_looked": new if looked else None,
            "minutes_since_last_call": self._minutes_since(
                calls[-1].at if calls else None
            ),
            "minutes_since_you_wrote_to_it": self._minutes_since(turned_to),
            "last_commit": last[:12] if last else None,
            "uncommitted_files": len(files),
            "uncommitted": files[:SHOWN_FILES],
            "calls_since_then": [
                f"{call.tool}({call.target})" if call.target else call.tool
                for call in calls
            ],
        }
