"""The kinds of team an org may have: who is in one and what each is told.

A type is a YAML file, a team template. It names the agents of a team of
that type (its members) and what each is responsible for; and it says what
each is for, which documents the team keeps and what each holds, what each
of the director's tools means to it, and how its work is written up and
reviewed.

A member is whatever the type names it. What it may do is what its
responsibilities bring it (``director/responsibilities``): the director's
tools, and whether it works in the team's folder. The director finds whom
to turn to by tool, so the reviewer of a team is the member of the team
above that has ``review_team``. Every team keeps its folder and lands its
work the same way, whatever its type.

The types shipped with the director are those of the orgs under
``director/orgs``; an org adds its own in the ``types`` folder beside its
``director.yaml``, where a file of the same name takes the place of a
shipped one.
"""

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import reduce
from pathlib import Path

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    ValidationError,
    field_validator,
    model_validator,
)

from openhands.agent_server.director.documents.declared import Document
from openhands.agent_server.director.modes.schema import Mode
from openhands.agent_server.director.responsibilities.schema import (
    Permissions,
    Responsibility,
)
from openhands.sdk.logger import get_logger


logger = get_logger(__name__)

# The type of a team whose proposal names none.
DEFAULT_TYPE = "software-engineer"
# The folder of an org's own types, beside its ``director.yaml``.
TYPES_FOLDER = "types"
_NAME = re.compile(r"[a-z0-9][a-z0-9-]*")

# Tools the director finds one agent of a team by: no type gives one to
# two members. `submit_review` is held by one member of every type, for a
# team always hands its work on. The others are for a team that has
# sub-teams: a type whose teams may have some (one member has
# `propose_teams`) gives each to one member, and a type whose teams never
# have any may leave them out. The last two are found among the tools
# members have where a team only reviews the work of a session.
_SPLITS = "propose_teams"
_HELD_BY_ONE = ("submit_review",)
_HELD_BY_ONE_WITH_SUB_TEAMS = ("review_team", "propose_teams", "approve_teams")
_LEAD_HELD_BY_ONE_WITH_SUB_TEAMS = ("review_team", "settle_teams")


# The mode in which a member reviews what the teams below submit.
REVIEW = "review"


class InvalidAgentType(ValueError):
    """A type's file does not say what a type may say."""


def _a(name: str) -> str:
    return f"{'an' if name[:1].lower() in 'aeiou' else 'a'} {name}"


_COUNTS = ("no", "one", "two", "three", "four", "five", "six", "seven", "eight")


@dataclass(frozen=True)
class Names:
    """What the members of a team are called, for what the director writes
    to that team's agents. Every text of the director's own that names a
    member takes the name from here.

    Attributes:
        writer: The member that works in the team's folder.
        reviewer: The member that reviews the work of the teams below.
        manager: The member that settles what the team's sub-teams are.
        writers: More than one writer; '' is the name with an s.
        managers: More than one manager; '' is the name with an s.
        splits: Whether a team of the type may have sub-teams. One that
            may not has nobody that reviews or manages, and those two are
            then named as the writer is.
        members: Every member with what it does, as in "an IC, who does
            the work".
        above_writer: The writer of the team above; '' where that team is
            of the same type or there is none.
        above_reviewer: The reviewer of the team above, likewise.
    """

    writer: str
    reviewer: str
    manager: str
    writers: str = ""
    managers: str = ""
    splits: bool = True
    reviews_in_mode: bool = False
    members: tuple[str, ...] = ()
    above_writer: str = ""
    above_reviewer: str = ""

    def __post_init__(self) -> None:
        for name, default in (
            ("writers", f"{self.writer}s"),
            ("managers", f"{self.manager}s"),
            ("above_writer", self.writer),
            ("above_reviewer", self.reviewer),
        ):
            if not getattr(self, name):
                object.__setattr__(self, name, default)

    @property
    def a_writer(self) -> str:
        return _a(self.writer)

    @property
    def a_manager(self) -> str:
        return _a(self.manager)

    @property
    def A_manager(self) -> str:  # noqa: N802
        return "A" + _a(self.manager)[1:]

    @property
    def reviews_own(self) -> bool:
        """Whether the member that works also reviews the teams below."""
        return self.reviewer == self.writer

    def under(self, above: "Names") -> "Names":
        """These names in a team whose team above is called by ``above``."""
        return replace(self, above_writer=above.writer, above_reviewer=above.reviewer)

    def words(self) -> dict[str, str]:
        """What a text of the director's own may put in for a member."""
        parts = [self.writer] if self.reviews_own else [self.writer, self.reviewer]
        count = len(self.members)
        return {
            "writer": self.writer,
            "a_writer": self.a_writer,
            "writers": self.writers,
            "reviewer": self.reviewer,
            "manager": self.manager,
            "a_manager": self.a_manager,
            "managers": self.managers,
            "above_writer": self.above_writer,
            "above_reviewer": self.above_reviewer,
            "count": _COUNTS[count] if count < len(_COUNTS) else str(count),
            "members": _listed(self.members),
            "other_parts": f"the {' and '.join(parts)} part"
            + ("" if len(parts) == 1 else "s"),
            "review_of_yours": "your review"
            if self.reviews_own
            else f"the review of your {self.reviewer}",
        }


def _listed(items: Sequence[str]) -> str:
    """Items that hold commas themselves, as one list in a sentence."""
    if len(items) < 3:
        return ", and ".join(items)
    return "; ".join(items[:-1]) + f"; and {items[-1]}"


class ReviewTexts(BaseModel):
    """How the work of a team of a type is written up and reviewed."""

    model_config = ConfigDict(extra="forbid")

    write_up: str = Field(
        default="",
        description=(
            "What the team's IC is asked to write of its own work for the "
            "IC above, before the list of changed files. Empty: the "
            "director's own question."
        ),
    )
    checklist: str = Field(
        default="",
        description="What the IC above checks the work by, in its own words.",
    )
    checklist_skill: str | None = Field(
        default=None,
        description=(
            "The name of a public skill to check the work by, such as "
            "'codereview'. It is put before `checklist`."
        ),
    )


class MemberMode(BaseModel):
    """What a type says of a mode one of its members has."""

    model_config = ConfigDict(extra="forbid")

    tools: list[str] = Field(
        default_factory=list,
        description=(
            "The tools that work there for this member beside those the "
            "mode itself names: the ones its team's documents are written "
            "with."
        ),
    )


@dataclass(frozen=True)
class HeldMode:
    """A mode a member has, with what its type adds to it.

    Attributes:
        mode: The mode as it is declared.
        tools: The tools its type has work there beside the mode's own.
    """

    mode: Mode
    tools: tuple[str, ...] = ()


class Member(BaseModel):
    """One agent of a team of a type, under the name the type gives it."""

    model_config = ConfigDict(extra="forbid")

    responsibilities: list[str] = Field(
        default_factory=list,
        description=(
            "What it is responsible for, by the name of each. They bring "
            "it the director's tools it has and what it is permitted, and "
            "are all that sets one member apart from another in what it "
            "may do."
        ),
    )
    tools: list[str] = Field(
        default_factory=list,
        description=(
            "The director's tools it has beside those its responsibilities "
            "bring: the ones its team's documents are written with."
        ),
    )
    lead_tools: list[str] = Field(
        default_factory=list,
        description=(
            "The tools it has, beside those its responsibilities bring, "
            "where its team only reviews the work of a session."
        ),
    )
    modes: dict[str, MemberMode | None] = Field(
        default_factory=dict,
        description=(
            "The modes it has beside those its responsibilities bring, by "
            "the name of each, with what the type adds to the mode for it. "
            "`review`: it reviews what the teams below submit in a side "
            "conversation of its own, not where it works."
        ),
    )
    title: str = Field(
        default="",
        description=(
            "What it is called in what the director writes to agents and "
            "people. Empty: its name."
        ),
    )
    plural: str = Field(
        default="",
        description="What several of it are called. Empty: the title with an s.",
    )
    text: str = Field(default="", description="What it is for.")
    protocol: str = Field(
        default="",
        description=(
            "What it is told of its part in how the org works, after what "
            "the director itself says of that."
        ),
    )
    sas_profile: str | None = Field(
        default=None,
        description=(
            "The agent profile of the server (a software-agent-sdk profile) "
            "this member runs on. None: the member that works in the team's "
            "folder runs on what its team does, and every other member on "
            "what that member runs on."
        ),
    )
    # What its responsibilities are, once the type is read.
    _held: tuple[Responsibility, ...] = PrivateAttr(default=())
    # The modes it has, once the type is read.
    _modes: dict[str, HeldMode] = PrivateAttr(default_factory=dict)

    @property
    def modes_held(self) -> dict[str, HeldMode]:
        """The modes it has, by name: those its responsibilities bring and
        its own."""
        return self._modes

    @property
    def only_in_modes(self) -> frozenset[str]:
        """The tools it has that work only in one of its modes, not where
        it works."""
        return frozenset(
            tool for held in self._modes.values() for tool in held.mode.only_here
        )

    @property
    def held(self) -> tuple[Responsibility, ...]:
        """What it is responsible for."""
        return self._held

    @property
    def permissions(self) -> Permissions:
        """What it is permitted: whatever one of its responsibilities
        permits."""
        return reduce(
            Permissions.__or__,
            (found.permissions for found in self._held),
            Permissions(),
        )

    @property
    def writes(self) -> bool:
        """Whether it works in the team's folder."""
        return self.permissions.writes_in_folder

    def offered(self, *, lead: bool = False) -> tuple[str, ...]:
        """The director's tools it has: those its responsibilities bring,
        then its own.

        Args:
            lead: Where its team only reviews the work of a session.
        """
        brought = (tool for found in self._held for tool in found.offered(lead=lead))
        return tuple(
            dict.fromkeys((*brought, *(self.lead_tools if lead else self.tools)))
        )

    def said(self, *, lead: bool = False) -> tuple[tuple[str, str], ...]:
        """What its responsibilities tell it of its part: each text with
        the name the rules of a document speak to its holder under.

        Args:
            lead: Where its team only reviews the work of a session.
        """
        return tuple(
            (whom, text)
            for whom, text in (found.said(lead=lead) for found in self._held)
            if text.strip()
        )


class TeamTemplate(BaseModel):
    """A kind of team: its members and what they are told."""

    model_config = ConfigDict(extra="forbid")

    name: str
    description: str = Field(
        min_length=1,
        description=(
            "What a team of this type is for, in a line or two: an IC and a "
            "person choose the type of a team by it."
        ),
    )
    agents: dict[str, Member] = Field(
        min_length=1,
        description="The members of a team of this type, by the name of each.",
    )
    documents: dict[str, str | None] = Field(
        default_factory=dict,
        description=(
            "The documents the team keeps, by the name of each, and what "
            "each holds for a team of this type. Nothing said of one: what "
            "the document itself says it holds."
        ),
    )
    actions: dict[str, str] = Field(
        default_factory=dict,
        description="What a tool of the director means to this type, by its name.",
    )
    review: ReviewTexts = Field(default_factory=ReviewTexts)
    sas_profile: str | None = Field(
        default=None,
        description=(
            "The agent profile of the server (a software-agent-sdk profile) "
            "that a new team of this type runs on when its proposal names "
            "none. It is the one thing a type says of what runs it: a type "
            "without it runs on whatever the team above does, and any "
            "profile can run any type."
        ),
    )
    omit_tools: list[str] = Field(
        default_factory=list,
        description=(
            "Tools of the director a team of this type is not offered. A "
            "type takes tools away; it never adds one."
        ),
    )

    @field_validator("name")
    @classmethod
    def _named_plainly(cls, name: str) -> str:
        if not _NAME.fullmatch(name):
            raise ValueError("a type's name is lower-case letters, digits and hyphens")
        return name

    @model_validator(mode="after")
    def _names_its_members_plainly(self) -> "TeamTemplate":
        for name in self.agents:
            if not _NAME.fullmatch(name):
                raise ValueError(
                    "a member's name is lower-case letters, digits and hyphens"
                )
        return self

    def given(
        self,
        responsibilities: Mapping[str, Responsibility],
        modes: Mapping[str, Mode],
    ) -> "TeamTemplate":
        """This type with what each member is responsible for and the modes
        it has, out of the ``responsibilities`` and ``modes`` that are
        declared, by name.

        Raises:
            ValueError: A member names a responsibility or a mode there is
                none of, has a mode for a tool it does not have, or the
                type lacks whom the director turns to.
        """
        agents = self.agents
        for name, member in agents.items():
            unknown = sorted(set(member.responsibilities) - set(responsibilities))
            if unknown:
                raise ValueError(
                    f"there is no responsibility named {', '.join(unknown)}; "
                    f"{name} names it"
                )
            member._held = tuple(
                responsibilities[held]
                for held in dict.fromkeys(member.responsibilities)
            )
            brought = [mode for held in member._held for mode in held.modes]
            unknown = sorted({*brought, *member.modes} - set(modes))
            if unknown:
                raise ValueError(
                    f"there is no mode named {', '.join(unknown)}; {name} has it"
                )
            member._modes = {
                mode: HeldMode(
                    modes[mode], tuple((member.modes.get(mode) or MemberMode()).tools)
                )
                for mode in dict.fromkeys((*brought, *member.modes))
            }
            lacks = sorted(member.only_in_modes - set(member.offered()))
            if lacks:
                raise ValueError(
                    f"{name} has a mode for {', '.join(lacks)}, which it does "
                    "not have: give it the responsibility that brings the tool"
                )
        for held in {found.name: found for m in agents.values() for found in m.held}:
            holders = [name for name, m in agents.items() if held in m.responsibilities]
            if responsibilities[held].held_by == "one" and len(holders) > 1:
                raise ValueError(
                    f"`{held}` is held by one member of a type; this type "
                    f"gives it to {', '.join(holders)}"
                )
        writers = [name for name, member in agents.items() if member.writes]
        if len(writers) != 1:
            raise ValueError(
                "one member of a type works in the team's folder (a "
                "responsibility that permits `writes_in_folder`); this type "
                f"has {len(writers)}"
            )
        splits = self.splits
        for tools, lead, needed in (
            (_HELD_BY_ONE, False, True),
            (_HELD_BY_ONE_WITH_SUB_TEAMS, False, splits),
            (_LEAD_HELD_BY_ONE_WITH_SUB_TEAMS, True, splits),
        ):
            for tool in tools:
                holders = [
                    name
                    for name, member in agents.items()
                    if tool in member.offered(lead=lead)
                ]
                if len(holders) > 1 or (needed and not holders):
                    raise ValueError(
                        f"`{tool}` is held by one member of a type"
                        + ("" if needed else " at most")
                        + (" (where it only reviews a session)" if lead else "")
                        + f"; this type gives it to {len(holders)}"
                    )
        return self

    @property
    def splits(self) -> bool:
        """Whether a team of this type may have sub-teams: one member may
        propose them."""
        return self.member_with(_SPLITS) is not None

    @property
    def reviews_sessions(self) -> bool:
        """Whether the work of a session can be reviewed at a team of this
        type: one member reviews where the team only does that."""
        return self.member_with("review_team", lead=True) is not None

    @property
    def writer(self) -> str:
        """The member that works in the team's folder."""
        return next(name for name, member in self.agents.items() if member.writes)

    def permits(self, member: str) -> Permissions:
        """What ``member`` is permitted beside its tools; nothing, for one
        the type does not name."""
        found = self.agents.get(member)
        return found.permissions if found else Permissions()

    def member_with(self, tool: str, *, lead: bool = False) -> str | None:
        """The first member that has ``tool``.

        Args:
            lead: Among the tools members have where a team only reviews
                the work of a session.
        """
        for name, member in self.agents.items():
            if tool in member.offered(lead=lead):
                return name
        return None

    def has(self, member: str, tool: str) -> bool:
        """Whether ``member`` has ``tool``, in a team or where one only
        reviews the work of a session."""
        found = self.agents.get(member)
        return found is not None and (
            tool in found.offered() or tool in found.offered(lead=True)
        )

    @property
    def reviewer(self) -> str:
        """The member that reviews the work of the teams below."""
        return (
            self.member_with("review_team")
            or self.member_with("review_team", lead=True)
            or self.writer
        )

    @property
    def manager(self) -> str:
        """The member that settles what a team's sub-teams are."""
        return (
            self.member_with("approve_teams")
            or self.member_with("settle_teams", lead=True)
            or self.writer
        )

    @property
    def names(self) -> Names:
        """What the members are called, in a team with a team of the same
        type above it."""
        writer = self.writer
        reviewer = (
            self.member_with("review_team")
            or self.member_with("review_team", lead=True)
            or writer
        )
        decides = self.member_with("approve_teams") or self.member_with(
            "settle_teams", lead=True
        )
        manager = decides or writer

        def does(name: str) -> str:
            did = [
                what
                for held, what in (
                    (name == writer, "does the work"),
                    (
                        name == reviewer and name != writer,
                        "reviews what sub-teams submit",
                    ),
                    (name == decides, "decides which sub-teams exist"),
                )
                if held
            ]
            called = _a(self.title_of(name))
            return f"{called}, who {' and '.join(did)}" if did else called

        return Names(
            writer=self.title_of(writer),
            reviewer=self.title_of(reviewer),
            manager=self.title_of(manager),
            writers=self.agents[writer].plural,
            managers=self.agents[manager].plural,
            splits=self.splits,
            reviews_in_mode=self.splits
            and reviewer == writer
            and REVIEW in self.agents[writer].modes_held,
            members=tuple(does(name) for name in self.agents),
        )

    def profile_of(self, member: str) -> str | None:
        """The agent profile the type says ``member`` runs on: its own, and
        for the member that works in the team's folder else the type's."""
        found = self.agents.get(member)
        own = found.sas_profile if found else None
        return own or (self.sas_profile if member == self.writer else None)

    @property
    def profiles(self) -> tuple[str, ...]:
        """Every agent profile the type names, for its teams or a member."""
        named = (
            self.sas_profile,
            *(found.sas_profile for found in self.agents.values()),
        )
        return tuple(dict.fromkeys(name for name in named if name))

    @property
    def titles(self) -> dict[str, str]:
        """What each member is called in what the director writes."""
        return {name: self.title_of(name) for name in self.agents}

    def title_of(self, member: str) -> str:
        """What ``member`` is called in what the director writes."""
        found = self.agents.get(member)
        return (found.title if found else "") or member

    def mode_tools(
        self, member: str, mode: str, documents: Mapping[str, str]
    ) -> tuple[str, ...]:
        """The tools that work for ``member`` in the side conversation of
        its ``mode``: the mode's own, the ones the documents it names
        are written with, and what the type adds; none where the member
        has no such mode.

        Args:
            documents: The tool each document the org keeps is written
                with, by the document's name.
        """
        found = self.agents.get(member)
        held = found.modes_held.get(mode) if found else None
        if held is None:
            return ()
        # A document's tool works there for a member that has it.
        has = set(found.offered()) if found else set()
        written = (
            documents[name]
            for name in held.mode.documents
            if documents.get(name) in has
        )
        return tuple(dict.fromkeys((*held.mode.tools, *written, *held.tools)))

    def mode_called(self, member: str, mode: str) -> str:
        """What a mode of ``member`` is called in what the director
        writes."""
        found = self.agents.get(member)
        held = found.modes_held.get(mode) if found else None
        return held.mode.called if held else mode.replace("_", "-")

    def text_for(
        self,
        role: str,
        mode: str | None = None,
        documents: Mapping[str, str] | None = None,
    ) -> str:
        """What the member ``role`` of a team of this type is told, as one
        block; '' when the type says nothing to it.

        Args:
            mode: For the side conversation of one of its modes: what the
                team keeps and what the tools that work there mean for
                it, not how it works. None for the conversation it works
                in, which is told nothing of the tools that work only in
                a mode.
            documents: The tool each document the org keeps is written
                with; needed with ``mode``.
        """
        lines: list[str] = []
        member = self.agents.get(role)
        said = member.text.strip() if member and mode is None else ""
        there = self.mode_tools(role, mode, documents or {}) if mode else ()
        aside = member.only_in_modes if member else frozenset()
        actions = {
            name: text
            for name, text in self.actions.items()
            if (name in there if mode else name not in aside)
        }
        if said:
            lines.append(said)
        if self.documents:
            lines += ["", "What your team keeps:"]
            lines += [
                f"* {name}: {(text or '').strip()}"
                for name, text in self.documents.items()
            ]
        if actions:
            lines += ["", "What the director's tools mean for your team:"]
            lines += [_meaning(name, text.strip()) for name, text in actions.items()]
        body = "\n".join(lines).strip()
        if not body:
            return ""
        return f'<TEAM_TYPE name="{self.name}">\n{body}\n</TEAM_TYPE>'


def _meaning(tool: str, text: str) -> str:
    """What a tool means for a team: said in one line, or as the points
    under the tool's name when the type lists several."""
    if "\n" not in text:
        return f"* `{tool}`: {text}"
    return "\n".join([f"* `{tool}`:", *(f"  {line}" for line in text.split("\n"))])


def read_type(
    path: Path,
    tools: Iterable[str],
    documents: Mapping[str, Document],
    responsibilities: Mapping[str, Responsibility],
    modes: Mapping[str, Mode],
) -> TeamTemplate:
    """The type a file defines.

    Args:
        tools: The names of the director's own tools.
        documents: The documents a team may keep, by name. Each brings
            the tool it is written with.
        responsibilities: What a member may be responsible for, by name.
        modes: The modes a member may have, by name.

    Raises:
        InvalidAgentType: The file is not a type, names a tool the
            director does not have, a document or a responsibility there
            is none of, lacks whom the director turns to, or is not named
            as its type is.
    """
    known = {*tools, *(found.written_with for found in documents.values())}
    try:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise InvalidAgentType(f"{path}: cannot be read as YAML: {error}") from error
    if not isinstance(loaded, dict):
        raise InvalidAgentType(f"{path}: a type is a mapping")
    loaded.setdefault("name", path.stem)
    try:
        found = TeamTemplate.model_validate(loaded).given(responsibilities, modes)
    except (ValidationError, ValueError) as error:
        raise InvalidAgentType(f"{path}: {error}") from error
    if found.name != path.stem:
        raise InvalidAgentType(
            f"{path}: the type is named {found.name!r}; name the file after it"
        )
    given = {
        tool
        for member in found.agents.values()
        for tool in (
            *member.tools,
            *member.lead_tools,
            *(tool for mode in member.modes.values() if mode for tool in mode.tools),
        )
    }
    unknown = sorted({*found.actions, *found.omit_tools, *given} - known)
    if unknown:
        raise InvalidAgentType(
            f"{path}: the director has no tool named {', '.join(unknown)}"
        )
    unknown = sorted(set(found.documents) - set(documents))
    if unknown:
        raise InvalidAgentType(
            f"{path}: there is no document named {', '.join(unknown)}"
        )
    return found.model_copy(
        update={
            "documents": {
                name: text or documents[name].description
                for name, text in found.documents.items()
            }
        }
    )


def load_types(
    folders: Iterable[Path],
    tools: Iterable[str],
    documents: Mapping[str, Document],
    responsibilities: Mapping[str, Responsibility],
    modes: Mapping[str, Mode],
) -> dict[str, TeamTemplate]:
    """The types of the YAML files in ``folders``, by name; a later folder's
    type takes the place of an earlier one of the same name.

    A file that is no type is left out and logged: one bad file does not
    take the others with it.
    """
    known = tuple(tools)
    found: dict[str, TeamTemplate] = {}
    for folder in folders:
        if not folder.is_dir():
            continue
        for path in sorted([*folder.glob("*.yaml"), *folder.glob("*.yml")]):
            try:
                found[path.stem] = read_type(
                    path, known, documents, responsibilities, modes
                )
            except InvalidAgentType:
                logger.exception("Ignoring the agent type in %s", path)
    return found
