"""What kind of organisation a tree of teams is.

A kind of organisation is a subclass of ``OrgBase``. It says which types
of team it ships and what holds for the whole tree: who may write to whom,
who may pass a document to whom, who may read what another team keeps.
What one document does as a team's work goes on is not said here but by
the document's own protocol (``documents/protocol.py``).
"""

from abc import ABC
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from openhands.agent_server.director.documents.store import DocumentRef, TeamRef
from openhands.agent_server.director.documents.tree import TeamTree


@dataclass(frozen=True)
class TeamMember:
    """One agent of the org: a member of a team.

    Attributes:
        team: Its team.
        member: What its team's type calls it.
    """

    team: TeamRef
    member: str


class OrgBase(ABC):
    """A kind of organisation. By itself it is one with no types of team
    of its own, in which nothing is refused."""

    name: ClassVar[str] = ""
    """What an org's settings call this kind by."""
    types_folder: ClassVar[Path | None] = None
    """The folder of the types of team it ships, one YAML file for each."""

    def __init__(self, tree: TeamTree) -> None:
        """
        Args:
            tree: Where each team of the org stands among the others.
        """
        self.tree = tree

    def allows_msg(
        self,
        sender: TeamMember,  # noqa: ARG002
        receiver: TeamMember,  # noqa: ARG002
    ) -> bool:
        """Whether ``sender`` may write a message to ``receiver``."""
        return True

    def allows_ref(
        self,
        sender: TeamMember,  # noqa: ARG002
        receiver: TeamMember,  # noqa: ARG002
        ref: DocumentRef,  # noqa: ARG002
    ) -> bool:
        """Whether ``sender`` may pass the document ``ref`` to
        ``receiver`` to read."""
        return True

    def allows_read(
        self,
        reader: TeamRef,  # noqa: ARG002
        owner: TeamRef,  # noqa: ARG002
        document: str,  # noqa: ARG002
    ) -> bool:
        """Whether the team ``reader`` may read the document named
        ``document`` that ``owner`` keeps. It is asked only of a document
        whose own protocol would have ``reader`` read it."""
        return True


# The kinds an org's settings may name, by what each is called: the shipped
# ones, and whatever whoever runs the server added.
_KINDS: dict[str, type[OrgBase]] = {}


def register_org(kind: type[OrgBase]) -> None:
    """Add a kind of organisation to the ones an org's settings may name
    (`org_kind`). One registered again under the same name takes the place
    of the one before. The types of team in its ``types_folder`` are read
    with those of every other kind.

    Raises:
        ValueError: The kind has no name.
    """
    if not kind.name:
        raise ValueError(f"The kind of org {kind.__name__} has no name")
    _KINDS[kind.name] = kind


def org_kinds() -> dict[str, type[OrgBase]]:
    """The kinds of organisation there are, by name, in the order they
    were added."""
    return dict(_KINDS)


def org_types_folders() -> tuple[Path, ...]:
    """The folders of the types of team the kinds ship: a team of any org
    may be of any of them."""
    return tuple(
        kind.types_folder for kind in _KINDS.values() if kind.types_folder is not None
    )
