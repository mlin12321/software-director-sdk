"""Team types: what a team may be and the documents teams keep, as the
director ships them and as an org declares its own, and what follows from
a team's type for its members."""

import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from openhands.agent_server.director import bugbot
from openhands.agent_server.director.agent_types import (
    DEFAULT_TYPE,
    TYPES_FOLDER,
    Names,
    TeamTemplate,
    load_types,
)
from openhands.agent_server.director.documents.declared import (
    DOCUMENTS_FOLDER,
    RULES_SAID_TO,
    load_documents,
)
from openhands.agent_server.director.documents.protocol import DocumentProtocolBase
from openhands.agent_server.director.documents.registry import (
    UnknownProtocol,
    declare,
    protocol_of,
)
from openhands.agent_server.director.documents.store import REPORT, DocumentStore
from openhands.agent_server.director.documents.team_documents import Reader
from openhands.agent_server.director.documents.tree import TeamTree
from openhands.agent_server.director.models import MODES, OrgNodeInput, SessionTeam
from openhands.agent_server.director.modes import MODES_FOLDER, Mode, load_modes
from openhands.agent_server.director.org import org_types_folders
from openhands.agent_server.director.org_store import (
    OrgStore,
    is_division_lead,
    review_mode_of,
    team_ref,
)
from openhands.agent_server.director.orgs import (
    SHIPPED_DOCUMENTS,
    SHIPPED_MODES,
    SHIPPED_RESPONSIBILITIES,
)
from openhands.agent_server.director.prompts import KeptDocuments, role_text
from openhands.agent_server.director.responsibilities import (
    LEAD,
    RESPONSIBILITIES_FOLDER,
    Responsibility,
    load_responsibilities,
)
from openhands.agent_server.director.team import Team
from openhands.agent_server.director.tool_registry import registered_tool_names
from openhands.sdk.errors import NotFound
from openhands.sdk.logger import get_logger


logger = get_logger(__name__)

# Every tool of the director's own; they register in ``director.tools``.
# The documents an org keeps bring theirs beside these. Which of them an
# agent is offered is its team's type's to say, and `agent_actions`
# refuses the rest whatever is offered.
DIRECTOR_TOOL_NAMES = (
    "read_team_context",
    "raise_escalation",
    "resolve_escalation",
    "msg_manager",
    "msg_member",
    "propose_teams",
    "msg_team",
    "read_team_activity",
    "send_document",
    "hand_over",
    "stop_team",
    "submit_review",
    "review_team",
    "msg_ic",
    "approve_teams",
    "decline_teams",
    "prune_team",
    "settle_teams",
)
# What no type takes from an agent: without them it could not read its
# place, hand its work on, or say that it cannot go on.
_TOOLS_NO_TYPE_REMOVES = ("read_team_context", "raise_escalation", "submit_review")


@dataclass
class TeamTypeService:
    """Reads the types and documents that are declared, and answers for a
    team what its type says: who its members are, what they are called,
    told and offered, and which documents it keeps.

    The files are read again when one among them is added, removed or
    changed, so a new type can be given to the next team without a
    restart.
    """

    config_file: Path | None
    """The org's ``director.yaml``; its own types and documents are in
    the folders beside it. None: only what the director ships."""
    documents: DocumentStore
    """Where documents are kept, for what each document does."""
    tree: TeamTree
    """Where a team stands among the others, for the same."""
    org: Callable[[], OrgStore]
    """The org whose teams are asked about."""
    find_review_instructions: Callable[[], str | None] = lambda: None
    """The code review skill a reviewer is given with a team's write-up,
    or None to leave it out."""
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)
    _agent_types: dict[str, TeamTemplate] | None = field(default=None, init=False)
    _responsibilities: dict[str, Responsibility] = field(
        default_factory=dict, init=False
    )
    _protocols: dict[str, DocumentProtocolBase] = field(
        default_factory=dict, init=False
    )
    _modes: dict[str, Mode] = field(default_factory=dict, init=False)
    # The files they were read from, with when each was last changed.
    _seen: tuple[tuple[str, int], ...] = field(default=(), init=False)
    # The skills that were looked for, by name; '' for one that could not
    # be loaded.
    _review_instructions: dict[str, str] = field(default_factory=dict, init=False)
    _loading_review_instructions: threading.Lock = field(
        default_factory=threading.Lock, init=False
    )

    @property
    def agent_types(self) -> dict[str, TeamTemplate]:
        """The types a team may be, by name: the ones the director ships
        and the ones beside ``director.yaml``."""
        return self._declared()[0]

    @property
    def protocols(self) -> dict[str, DocumentProtocolBase]:
        """What each document teams may keep does, by the document's name.
        Read again with the types."""
        return self._declared()[1]

    def _declared(
        self,
    ) -> tuple[dict[str, TeamTemplate], dict[str, DocumentProtocolBase]]:
        folders = [*org_types_folders()]
        documents = [SHIPPED_DOCUMENTS]
        responsibilities = [SHIPPED_RESPONSIBILITIES]
        modes = [SHIPPED_MODES]
        if self.config_file:
            folders.append(self.config_file.parent / TYPES_FOLDER)
            documents.append(self.config_file.parent / DOCUMENTS_FOLDER)
            responsibilities.append(self.config_file.parent / RESPONSIBILITIES_FOLDER)
            modes.append(self.config_file.parent / MODES_FOLDER)
        files = sorted(
            path
            for folder in (*folders, *documents, *responsibilities, *modes)
            if folder.is_dir()
            for path in folder.iterdir()
            if path.suffix in (".yaml", ".yml")
        )
        added = registered_tool_names()
        seen = (
            *((str(path), path.stat().st_mtime_ns) for path in files),
            # A tool added since is one a responsibility may name from now on.
            *((name, 0) for name in added),
        )
        with self._lock:
            if self._agent_types is None or seen != self._seen:
                protocols: dict[str, DocumentProtocolBase] = {}
                tools: dict[str, str] = {}
                for document in load_documents(documents).values():
                    tool = document.written_with
                    try:
                        if tool in tools:
                            raise ValueError(
                                f"The document {tools[tool]!r} is written with "
                                f"{tool} already"
                            )
                        declare(document)
                        protocols[document.name] = protocol_of(
                            document, self.documents, self.tree
                        )
                    except (UnknownProtocol, ValueError):
                        logger.exception("Ignoring the document %s", document.name)
                        continue
                    tools[tool] = document.name
                self._responsibilities = load_responsibilities(
                    responsibilities, (*DIRECTOR_TOOL_NAMES, *added)
                )
                self._modes = load_modes(modes, (*DIRECTOR_TOOL_NAMES, *added), MODES)
                said_to = {
                    *RULES_SAID_TO,
                    *self._modes,
                    *self._responsibilities,
                    *(f"{LEAD}{name}" for name in self._responsibilities),
                }
                for name, found in protocols.items():
                    nobody = sorted(set(found.document.rules) - said_to)
                    if nobody:
                        logger.warning(
                            "The document %s has rules for %s, which nobody is",
                            name,
                            ", ".join(nobody),
                        )
                self._agent_types = load_types(
                    folders,
                    (*DIRECTOR_TOOL_NAMES, *added),
                    {name: found.document for name, found in protocols.items()},
                    self._responsibilities,
                    self._modes,
                )
                self._protocols = protocols
                self._seen = seen
            return self._agent_types, self._protocols

    @property
    def responsibilities(self) -> dict[str, Responsibility]:
        """What a member of a team may be responsible for, by name: the
        ones the director ships and the ones beside ``director.yaml``.
        Read again with the types."""
        self._declared()
        return self._responsibilities

    @property
    def tool_names(self) -> tuple[str, ...]:
        """Every tool an agent of the org may be offered: the director's
        own and the one of each document the org keeps."""
        written_with = (
            protocol.document.written_with for protocol in self.protocols.values()
        )
        return tuple(
            dict.fromkeys(
                (*DIRECTOR_TOOL_NAMES, *registered_tool_names(), *written_with)
            )
        )

    @property
    def modes(self) -> dict[str, Mode]:
        """The modes a member of a team may have, by name: the ones the
        director ships and the ones beside ``director.yaml``. Read again
        with the types."""
        self._declared()
        return self._modes

    def _written_with(self) -> dict[str, str]:
        """The tool each document the org keeps is written with."""
        return {
            name: protocol.document.written_with
            for name, protocol in self.protocols.items()
        }

    def mode_tools(self, place: SessionTeam, mode: str) -> tuple[str, ...]:
        """The tools that work in the side conversation of a ``mode`` of
        the member that works in the folder of ``place``, and no other:
        what the mode names, the tools of the documents it may write
        there, and what the team's type adds."""
        kind = self.type_of(place)
        return kind.mode_tools(kind.writer, mode, self._written_with())

    def mode_called(self, place: SessionTeam, mode: str) -> str:
        """What a mode of the IC of ``place`` is called in what the
        director writes, as in 'in review mode'."""
        kind = self.type_of(place)
        return kind.mode_called(kind.writer, mode)

    def mode_said(self, place: SessionTeam, mode: str) -> tuple[str, str]:
        """What the IC of ``place`` is told in the side conversation of a
        ``mode``, with the name the rules of a document speak to it under
        there.

        Raises:
            NotFound: Its type gives it no such mode.
        """
        kind = self.type_of(place)
        held = kind.agents[kind.writer].modes_held.get(mode)
        if held is None:
            raise NotFound(
                f"The {kind.title_of(kind.writer)} of {place.title!r} has no "
                f"{mode.replace('_', '-')} mode"
            )
        return held.mode.said()

    def mode_text(self, place: SessionTeam, mode: str) -> str:
        """What the type of ``place`` tells its IC in the side
        conversation of a ``mode``: what the team keeps and what the
        tools that work there mean for it."""
        kind = self.type_of(place)
        return kind.text_for(kind.writer, mode, self._written_with())

    def only_in_mode(self, place: SessionTeam, member: str, tool: str) -> str | None:
        """The mode in which alone ``tool`` works for a member of
        ``place``; None when it works where the member works."""
        if is_division_lead(place):
            return None
        found = self.type_of(place).agents.get(member)
        for name, held in (found.modes_held if found else {}).items():
            if tool in held.mode.only_here:
                return name
        return None

    def merges_in_mode(self, place: SessionTeam) -> str | None:
        """The mode of the member that reviews for ``place`` in whose side
        conversation a merge that does not go through by itself is
        finished; None when it is finished where that member works."""
        if is_division_lead(place):
            return None
        kind = self.type_of(place)
        found = kind.agents.get(kind.member_with("review_team") or "")
        for name, held in (found.modes_held if found else {}).items():
            if held.mode.permissions.finishes_merges:
                return name
        return None

    def reviews_in_mode(self, place: SessionTeam) -> bool:
        """Whether the work of the teams below ``place`` is reviewed in the
        review mode of its IC: where its type gives the member that works
        in the folder, and reviews, that mode. A team that only reviews
        the work of a session has a member for that alone."""
        return self.type_of(place).names.reviews_in_mode and not is_division_lead(place)

    def type_of(self, node: OrgNodeInput) -> TeamTemplate:
        """The type of a team. A team whose type the director no longer
        finds is told as the default type is."""
        types = self.agent_types
        return types.get(node.agent_type) or types[DEFAULT_TYPE]

    def team(self, place: SessionTeam) -> Team:
        """A team of the org as the director reads it."""
        return Team(self.org(), place)

    def names_at(self, place_id: str) -> Names:
        """What the members the director turns to are called in a team; in
        one that is gone, what they are called in a team of the default
        type."""
        place = self.org().place(place_id)
        if place is None:
            return self.agent_types[DEFAULT_TYPE].names
        return self.team(place).names

    def writer_conversation(self, place: SessionTeam) -> str | None:
        """The conversation of the member that works in a team's folder."""
        team = self.team(place)
        return team.conversation(team.writer)

    def reviewer_conversation(self, place: SessionTeam) -> str | None:
        """The conversation in which the work of the teams below is
        reviewed: that of the member that reviews, or the one of its review
        mode where it reviews in that."""
        if self.reviews_in_mode(place):
            mode = review_mode_of(place)
            return mode.conversation_id if mode is not None else None
        team = self.team(place)
        return team.conversation(team.reviewer)

    def tools_for(self, place: SessionTeam, member: str) -> tuple[str, ...]:
        """The director's tools the member of a team is offered: the ones
        its type gives it, less the ones the type leaves its teams
        without. What an agent needs to read its place and hand its work
        on stays."""
        kind = self.type_of(place)
        found = kind.agents.get(member)
        if found is None:
            return ()
        if is_division_lead(place):
            return found.offered(lead=True)
        aside = found.only_in_modes
        return tuple(
            name
            for name in found.offered()
            if (name not in kind.omit_tools or name in _TOOLS_NO_TYPE_REMOVES)
            and name not in aside
        )

    def reader_of(self, node: OrgNodeInput) -> Reader:
        """A team as its documents see it."""
        kind = self.type_of(node)
        return Reader(
            team=team_ref(node),
            keeps=tuple(kind.documents),
            leftover=tuple(node.leftover_documents),
            titles=kind.titles,
            descriptions={name: said for name, said in kind.documents.items() if said},
        )

    def protocols_kept_by(self, node: OrgNodeInput) -> list[DocumentProtocolBase]:
        """What each document a team keeps does, in the order its type
        lists them. A document nobody declared is left out."""
        protocols = self.protocols
        return [
            protocols[name]
            for name in self.type_of(node).documents
            if name in protocols
        ]

    def kept_documents(self, place: OrgNodeInput) -> KeptDocuments:
        """The documents a team keeps, as the director's own messages name
        them: what each is called and what its protocol says of it."""
        kept = [
            protocol
            for protocol in self.protocols_kept_by(place)
            if protocol.document.name != REPORT
        ]

        def named(fact: str) -> tuple[str, ...]:
            return tuple(found.document.name for found in kept if getattr(found, fact))

        return KeptDocuments(
            names=tuple(found.document.name for found in kept),
            wait_with_teams=named("waits_for_team_changes"),
            read_by_sub_teams=named("read_by_sub_teams"),
            stay_when_removed=named("stays_when_team_is_removed"),
            reports=REPORT in self.type_of(place).documents,
        )

    def document_rules(self, place: SessionTeam) -> list[dict[str, str]]:
        """What each document a team keeps says of itself to its members,
        with how the org works."""
        return [
            protocol.document.rules_by_member
            for protocol in self.protocols_kept_by(place)
        ]

    def role_text(self, place: SessionTeam, member: str) -> str:
        """How the org works and what the member's part in it is, as its
        briefing says it."""
        team = self.team(place)
        found = team.kind.agents.get(member)
        return role_text(
            team.names,
            works=member == team.writer,
            tools=self.tools_for(place, member),
            title=team.title(member),
            parts=found.said(lead=team.is_lead) if found else (),
            own=found.protocol if found else "",
            rules=self.document_rules(place),
        )

    def review_instructions(self, kind: TeamTemplate | None = None) -> str:
        """What an IC reviewing a team below checks its work by: the skill
        the team's type names, then the type's own checklist.

        A skill is loaded once. One that cannot be loaded is left out, and
        the review request stands without it.

        Args:
            kind: The type of the team whose work is reviewed; the default
                type when None.
        """
        kind = kind or self.agent_types.get(DEFAULT_TYPE)
        if kind is None:
            return ""
        parts: list[str] = []
        skill = kind.review.checklist_skill
        if skill:
            # One fetch at a time: two would clone the same repository.
            with self._loading_review_instructions:
                if skill not in self._review_instructions:
                    found = (
                        self.find_review_instructions()
                        if skill in bugbot.CODE_REVIEW_SKILLS
                        else bugbot.public_skill((skill,))
                    )
                    self._review_instructions[skill] = found.strip() if found else ""
            parts.append(self._review_instructions[skill])
        parts.append(kind.review.checklist.strip())
        return "\n\n".join(part for part in parts if part)

    def load_review_instructions(self) -> None:
        """Fetch what reviewers of every type check work by, so that it is
        there when a review is requested. Safe from any thread."""
        try:
            for kind in self.agent_types.values():
                self.review_instructions(kind)
        except Exception:
            logger.exception("Could not load the review instructions")
