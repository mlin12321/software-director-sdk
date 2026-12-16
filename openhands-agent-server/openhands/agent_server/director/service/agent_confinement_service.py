"""Confinement: what each agent of the org may write, the shell and the
tools it is started with to hold it to that, and the tokens its tool
calls are known by."""

import os
import re
import secrets
import threading
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any
from uuid import UUID

from openhands.agent_server.conversation_service import ToolParams
from openhands.agent_server.director.acp import conversation_of
from openhands.agent_server.director.boundary import scope_within, worded
from openhands.agent_server.director.environment import (
    CodingEnvironment,
    Confinement,
    EnvironmentFailed,
)
from openhands.agent_server.director.environment.checkouts import (
    MergeCheckout,
)
from openhands.agent_server.director.models import (
    AgentKind,
    SessionTeam,
    TeamEnforcement,
)
from openhands.agent_server.director.org_store import (
    OrgStore,
    conversations_of,
    is_division_lead,
)
from openhands.agent_server.director.prompts import NEED_WRITE
from openhands.agent_server.director.remembered import RememberedFile
from openhands.agent_server.director.run_state import MERGING, RunState
from openhands.agent_server.director.scope import (
    Denied,
    MergeArea,
    Scope,
    named_paths,
    searched_folder,
    written_paths,
)
from openhands.agent_server.director.service.team_type_service import (
    TeamTypeService,
)
from openhands.agent_server.director.sub_agents import (
    SIDE_BY_SIDE,
    held_tools,
    starts_agents,
)
from openhands.sdk.agent import ACPAgent
from openhands.sdk.agent.base import AgentBase
from openhands.sdk.errors import NotFound
from openhands.sdk.event import ActionEvent
from openhands.sdk.logger import get_logger


logger = get_logger(__name__)

# Tools that start agents nothing holds to the team's folder: a workflow
# is a script of the agent's that runs in the server's own process. The
# `task` tool stays, with the agents it starts held as the agent itself.
_UNHELD_TOOLS = (
    "delegate",
    "workflow_tool_set",
    "workflow",
)
# The tool an agent changes files with that names none of them.
_SHELL_TOOL = "terminal"
LONGEST_SLEEP_SECONDS = 60
_SLEEP = re.compile(
    r"(?:^|[;&|\n(]|\bdo\b|\bthen\b)\s*sleep\s+(\d+(?:\.\d+)?)([smhd]?)(?![\w.])"
)
_SLEEP_UNITS = {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400}
SLEEP_REFUSED = (
    "This waits {seconds} seconds, and nothing reaches you while a command "
    "runs: a team's submission, a review or an answer would wait as long. To "
    "wait for a team, a review or an answer, end your turn: you are woken "
    "when it comes. To wait for something of your own that runs, sleep for at "
    f"most {LONGEST_SLEEP_SECONDS} seconds at a time."
)


def longest_sleep(command: str) -> float:
    """The longest `sleep` a command typed at the terminal calls, in
    seconds. What a here-document holds is a file's text, not the command."""
    typed = command.split("<<", 1)[0]
    return max(
        (float(amount) * _SLEEP_UNITS[unit] for amount, unit in _SLEEP.findall(typed)),
        default=0.0,
    )


RESET_REFUSED = (
    "The terminal is not reset here: the shell a reset starts would not be "
    "the one this org gives you. Stop a command that hangs with `C-c` "
    "(is_input: true), and start long work in the background with its "
    "output in a file."
)
"""A reset makes the new session with the backend left to auto-detection,
which on a machine with tmux is a tmux session that never starts the shell
the terminal was given: the sandbox."""
RESET_DONE = (
    "The terminal has a new shell. Environment variables and running "
    "commands of the old one are gone. Run your command again without `reset`."
)
"""Said in place of a reset the org made itself, with the shell it gives."""
# How many changed files a refusal names.
_NAMED_CHANGES = 3
# In the repository's git directory: the merges reviewers finish.
_MERGING_DIR = "director-merging"
# Set by the server's entry point to the address it is bound to.
_INTERNAL_SERVER_URL_ENV = "OH_INTERNAL_SERVER_URL"
# In the remembered file: what the tokens of the org's agents are signed with.
_TOOL_KEY = "tool_key"


@dataclass
class AgentConfinementService:
    """Decides what an agent of a team may write and holds it to that.

    :meth:`scope_of` is the one place the org decides what its agents are
    held to. The rest puts a scope in force: the shell an agent's terminal
    starts, the tools its agent is given, the check of a file tool's
    action, and the token a tool call of an agent with its own tools is
    known by.
    """

    repo_dir: Callable[[], Path]
    """The repository the org is in."""
    worktree_root: Path | None
    find_org: Callable[[], OrgStore | None]
    """The org if it is loaded; asking does not load it."""
    record_need: Callable[[SessionTeam, str, str], object]
    """Keeps that a team needed to write outside its folder
    (:meth:`TeamHistoryService.record_need`)."""
    """Where the server makes the git worktrees of conversations."""
    find_sandbox: Callable[[], str | None]
    """Looks for the bubblewrap binary to confine shells with."""
    remembered: RememberedFile
    """Where the key of the tool tokens is kept: no agent may open it."""
    server_url: str | None
    """Where this server answers; None for the address it is bound to."""
    org: Callable[[], OrgStore]
    """The org whose agents are held."""
    environment: CodingEnvironment
    """Where the agents work, and what holds them to their scopes there."""
    team_types: TeamTypeService
    """What a team's type says of who writes and who reviews."""
    run_state: Callable[[], RunState]
    """Where the merges reviewers finish are kept."""
    missing_before_work: Callable[[SessionTeam], str | None]
    """What a team's writer is told while a document its team needs before
    it works is not written (:meth:`TeamDocuments.missing_before_work`)."""
    fresh_shell: Callable[[UUID, bool], bool] = lambda *_: False
    """Starts the shell of a conversation's terminal again, as it was given,
    if it has exited or always (:meth:`TeamLauncher.fresh_shell`)."""
    _bwrap: str | None = field(default=None, init=False)
    _tool_key: bytes | None = field(default=None, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)

    def look_for_sandbox(self) -> None:
        """Find what confines the shells on this server. Without it the
        director checks file tools, and nothing holds the process of an
        agent that runs its own tools."""
        self._bwrap = self.find_sandbox()
        if self._bwrap is None:
            logger.warning(
                "Director cannot confine shells here (no bubblewrap): it checks "
                "file tools, and nothing holds the process of an ACP agent"
            )

    @property
    def is_sandboxed(self) -> bool:
        """Whether the agents' shells are confined on this server."""
        return self._bwrap is not None

    def tool_key(self) -> bytes:
        """What the tokens of the org's agents are signed with. It is kept
        beside the server's conversations, never in the repository."""
        with self._lock:
            if self._tool_key is None:
                kept = self.remembered.read().get(_TOOL_KEY)
                if not isinstance(kept, str):
                    kept = secrets.token_hex(32)
                    self.remembered.keep(**{_TOOL_KEY: kept})
                self._tool_key = kept.encode()
            return self._tool_key

    def agent_of(self, token: str) -> UUID:
        """The conversation of the agent a tool call comes from.

        Raises:
            NotFound: The token was not given out by this director.
        """
        conversation_id = conversation_of(self.tool_key(), token)
        if conversation_id is None:
            raise NotFound("That is not the token of an agent of this org")
        return UUID(conversation_id)

    def _checkouts(self) -> list[Path]:
        """Where the org's checkouts are: the repository and the worktrees."""
        roots = [self.repo_dir(), *([self.worktree_root] if self.worktree_root else [])]
        return [Path(os.path.realpath(root)) for root in roots]

    def _confinement(self) -> Confinement:
        """What holds the org's agents to their scopes, as the server is
        now."""
        return self.environment.confinement(
            self.repo_dir(),
            checkouts=tuple(self._checkouts()),
            sandbox=self._bwrap,
            secret=self.remembered.path,
            # Where an agent that runs its own tools reaches this server.
            server_url=self.server_url or os.environ.get(_INTERNAL_SERVER_URL_ENV),
            key=self.tool_key,
        )

    def enforcement(self, kind: AgentKind) -> TeamEnforcement:
        """What holds an agent of that kind here."""
        return self._confinement().enforcement(kind == "acp")

    def merges_for(self, place_id: str) -> Path:
        """Where the merges the reviewer of a team finishes are laid out:
        one folder for each reviewer, which its shell alone may write."""
        root = self.environment.state_dir(self.repo_dir()) / _MERGING_DIR
        return root / place_id.replace("@", "-")

    def merge_checkout(self, place_id: str) -> MergeCheckout | None:
        """The merge of a team's work that its reviewer finishes."""
        kept = self.run_state().marked(MERGING).get(place_id)
        return MergeCheckout.model_validate_json(kept) if kept else None

    def keep_merge_checkout(self, place_id: str, merge: MergeCheckout) -> None:
        """Remember the merge that was laid out for a team's work, so that
        it is found again after a restart."""
        self.run_state().mark(MERGING, place_id, merge.model_dump_json())

    def drop_merge_checkout(self, place_id: str) -> None:
        """Remove the merge laid out for a team's work, if there is one."""
        merge = self.merge_checkout(place_id)
        if merge is not None:
            self.environment.checkouts.drop_merge(self.repo_dir(), Path(merge.where))
            self.run_state().unmark(MERGING, place_id)

    def scope_of(self, place: SessionTeam, role: str, mode: str | None = None) -> Scope:
        """What an agent of ``place`` may write.

        Args:
            mode: The mode of the IC (`hand_over` or `review`) when the
                scope is that of the mode's side conversation and not the
                IC's own.
        """
        store = self.org()
        aside = mode is not None
        # Where the member that reviews has a mode that finishes merges,
        # that conversation alone finishes one that is laid out.
        reviews = mode == self.team_types.merges_in_mode(place)
        children = store.below(place.id)
        # What it may write follows from what its responsibilities permit
        # it, not from which member it is; how it is held to that is the
        # environment's (`Confinement`).
        permitted = self.team_types.type_of(place).permits(role)
        reviewer = self.team_types.team(place).reviewer
        # A team that has not started holds no one out of its directory:
        # the IC above may finish what it has there.
        started = [child for child in children if child.agents]
        merges = []
        for team_id, kept in self.run_state().marked(MERGING).items():
            merge = MergeCheckout.model_validate_json(kept)
            team = store.place(team_id)
            merges.append(
                MergeArea(
                    where=merge.where,
                    files=tuple(merge.files),
                    own=role == reviewer
                    and reviews
                    and team is not None
                    and team.parent_id == place.id,
                )
            )
        within = scope_within(
            place,
            started,
            # A hand-over conversation is no agent of the place.
            checkout="" if mode == "hand_over" else place.worktree_path,
            edits=permitted.writes_in_folder,
        )
        repo_checkout = self.environment.checkouts.root_of(str(self.repo_dir()))
        return replace(
            within,
            # It writes in its boundary from its main conversation alone;
            # at a Division Lead place it only reviews, in the human's own
            # checkout.
            writes=permitted.writes_in_folder
            and not aside
            and not is_division_lead(place),
            aside=aside,
            # The repository's own checkout is the human's, on whatever
            # branch they have it.
            branch=place.branch or ""
            if place.worktree_path
            and self.environment.checkouts.root_of(place.worktree_path) != repo_checkout
            else "",
            # Its git commits nothing in a sub-team's directory; it may still
            # write in that of a team that has not started.
            hidden=tuple(child.boundary.path for child in children),
            merges=tuple(merges),
            merge_root=str(self.merges_for(place.id))
            if role == reviewer and reviews
            else "",
        )

    def check(
        self, scope: Scope | None, tool_name: str, action: Mapping[str, Any]
    ) -> Denied | None:
        """Why an action of a file tool may not run, if it may not.

        Args:
            scope: The scope of the agent; None for a conversation that is
                held to none, which is still kept from the director's own
                file.
        """
        return self._confinement().check(scope, tool_name, action)

    def confine(
        self, place_id: str, role: str | None = None, aside: str | None = None
    ) -> ToolParams | None:
        """Write the shell an agent's terminal starts.

        Args:
            role: The agent's member; None for the one that works in the
                team's folder.

        Returns:
            What to start the agent's terminal with, or None when it needs
            no shell of its own.
        """
        place = self.org().place(place_id)
        if place is None:
            return None
        team = self.team_types.team(place)
        role = role or team.writer
        conversation_id = aside or team.conversation(role)
        if conversation_id is None:
            return None
        found = self.org().find_mode(aside) if aside else None
        # A side conversation the org does not know is held as the most
        # confined of them.
        mode = found[1] if found else "hand_over" if aside else None
        return self._confinement().confine(
            conversation_id, self.scope_of(place, role, mode)
        )

    def confine_all(self) -> None:
        """Write the shell of every agent of the org again. One that
        cannot be written is logged and the rest are written."""
        for node in self.org().places():
            for agent in node.agents:
                try:
                    self.confine(node.id, agent.role)
                    if agent.review is not None:
                        # Its review conversation finishes the merges that
                        # are laid out, which its shell is given as they come.
                        self.confine(node.id, agent.role, agent.review.conversation_id)
                except (EnvironmentFailed, OSError):
                    logger.exception("Could not write the shell of team %s", node.id)

    def forget_shells(self, team: SessionTeam) -> None:
        """Remove what the shells of a team's agents were made of."""
        self._confinement().forget(
            conversations_of([team]),
            Path(team.worktree_path),
        )

    def adapter(
        self, conversation_id: str, offered: Sequence[str]
    ) -> Callable[[AgentBase], AgentBase]:
        """What is changed on an agent as its conversation starts: of the
        director's tools it gets the ones in ``offered``, the tools that
        start agents nothing holds are taken from it, and the agents its
        `task` tool starts are held as the agent itself."""
        adapt = self._confinement().adapter(
            conversation_id,
            offered,
            known=self.team_types.tool_names,
            never=_UNHELD_TOOLS,
        )

        def held(agent: AgentBase) -> AgentBase:
            agent = adapt(agent)
            if isinstance(agent, ACPAgent) or not any(
                starts_agents(tool) for tool in agent.tools
            ):
                return agent
            return agent.model_copy(
                update={
                    # An agent derived from another carries that one's tool,
                    # held as that one: it is held as this one.
                    "tools": held_tools(agent.tools, conversation_id),
                    "tool_concurrency_limit": max(
                        agent.tool_concurrency_limit, SIDE_BY_SIDE
                    ),
                }
            )

        return held

    def with_tools_again(self, conversation_id: UUID, agent: AgentBase) -> AgentBase:
        """The saved agent of a conversation that is loaded again, able to
        reach the director's tools. Safe from any thread."""
        return self._confinement().with_tools_again(str(conversation_id), agent)

    def _before_work(
        self, place: SessionTeam, role: str, tool_name: str, action: Mapping[str, Any]
    ) -> str | None:
        """What a team's writer is told that changes files while a document
        its team needs before it works is not written.

        A file tool's write is refused outright. The terminal is how a
        writer looks into what is asked, and a command that reads cannot be
        told from one that writes: it is refused once files of the team's
        folder have changed, until the document is there.
        """
        if role != self.team_types.team(place).writer or is_division_lead(place):
            return None
        writes = bool(written_paths(tool_name, action))
        if not writes and tool_name != _SHELL_TOOL:
            return None
        missing = self.missing_before_work(place)
        if missing is None or writes:
            return missing
        try:
            changed = self.environment.checkouts.team_changes(place).files
        except NotFound:
            return None
        if not changed:
            return None
        named = ", ".join(file.path for file in changed[:_NAMED_CHANGES])
        more = " and others" if len(changed) > _NAMED_CHANGES else ""
        return (
            f"{missing} Files of your folder have changed without one "
            f"({named}{more}): the terminal is closed to you until it is written."
        )

    def guard_action(self, conversation_id: UUID, event: ActionEvent) -> str | None:
        """Why an agent of the org may not carry out an action, if it may not.

        A file tool is refused a write outside the boundary of the agent's
        team, and a team's writer any write while a document its team needs
        before it works is not written: a file tool's write, and the
        terminal once files of its folder have changed. Called on the
        agent's own thread, before the action runs.
        """
        store = self.find_org()
        if store is None or event.action is None:
            return None
        action = event.action.model_dump()
        if event.tool_name == _SHELL_TOOL and self.is_sandboxed:
            # A shell that exited is started again as it was given: the
            # terminal's own reset would start one outside the sandbox.
            asked = bool(action.get("reset"))
            again = self.fresh_shell(conversation_id, asked)
            if asked:
                return RESET_DONE if again else RESET_REFUSED
        if event.tool_name == _SHELL_TOOL and not action.get("is_input"):
            waits = longest_sleep(str(action.get("command") or ""))
            if waits > LONGEST_SLEEP_SECONDS:
                return SLEEP_REFUSED.format(seconds=int(waits))
        found = store.find_by_conversation(str(conversation_id))
        if (
            not named_paths(event.tool_name, action)
            and searched_folder(event.tool_name, action) is None
        ):
            # Nothing a scope is asked about: most actions.
            if found is None or event.tool_name != _SHELL_TOOL:
                return None
            return self._before_work(*found, event.tool_name, action)
        if found is not None:
            scope = self.scope_of(*found)
        else:
            aside = store.find_mode(str(conversation_id))
            scope = (
                self.scope_of(
                    aside[0],
                    self.team_types.team(aside[0]).writer,
                    aside[1],
                )
                if aside
                else None
            )
        denied = self.check(scope, event.tool_name, action)
        works = found is not None and found[1] == self.team_types.team(found[0]).writer
        if denied is None:
            if found is None:
                return None
            return self._before_work(*found, event.tool_name, action)
        if found is not None and works and denied.relative is not None:
            # The refusal stands whether or not it could be kept.
            with suppress(Exception):
                self.record_need(found[0], denied.relative or ".", NEED_WRITE)
        return worded(
            denied,
            scope or Scope(checkout="", directory=""),
            names=self.team_types.names_at(found[0].id if found else ""),
        )
