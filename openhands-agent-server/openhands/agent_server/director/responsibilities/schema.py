"""What a responsibility is said to be.

The file holds data only: which of the director's tools its holder has,
what its holder is permitted, and what its holder is told. What a tool
does is the tool's own; a responsibility only names it.
"""

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


_NAME = re.compile(r"[a-z0-9][a-z0-9_-]*")
# What the rules of a document call its holder where its team only reviews
# the work of a session.
LEAD = "lead_"


class Permissions(BaseModel):
    """What the holder of a responsibility is permitted beside its tools."""

    model_config = ConfigDict(extra="forbid")

    writes_in_folder: bool = Field(
        default=False,
        description=(
            "Whether it works in its team's folder: it alone edits files "
            "there, is given the team's tasks and submits its work."
        ),
    )

    def __or__(self, other: "Permissions") -> "Permissions":
        """What the holder of both is permitted: whatever either permits."""
        return Permissions(
            **{
                name: getattr(self, name) or getattr(other, name)
                for name in type(self).model_fields
            }
        )


class Responsibility(BaseModel):
    """A set of tools and permissions a type gives a member of its teams."""

    model_config = ConfigDict(extra="forbid")

    name: str
    description: str = Field(
        min_length=1, description="What its holder does, in a line."
    )
    tools: list[str] = Field(
        default_factory=list,
        description=(
            "The director's own tools its holder has. The tools documents "
            "are written with are the type's to give."
        ),
    )
    lead_tools: list[str] = Field(
        default_factory=list,
        description=(
            "The tools its holder has instead where its team only reviews "
            "the work of a session."
        ),
    )
    permissions: Permissions = Field(default_factory=Permissions)
    modes: list[str] = Field(
        default_factory=list,
        description=(
            "The modes its holder has, by the name of each: the side "
            "conversations the director starts for it beside the one it "
            "works in."
        ),
    )
    held_by: Literal["one", "any"] = Field(
        default="one",
        description=(
            "How many members of a team may hold it: `one` at most, or `any` number."
        ),
    )
    text: str = Field(
        default="",
        description=(
            "What its holder is told of its part, after how the org works. "
            "It may name a member as `{writer}`, `{reviewer}` or "
            "`{manager}`. The rules of a document speak to its holder "
            "under its name."
        ),
    )
    lead_text: str = Field(
        default="",
        description=(
            "What its holder is told instead where its team only reviews "
            "the work of a session. The rules of a document speak to it "
            "there under `lead_` and its name."
        ),
    )

    @field_validator("name")
    @classmethod
    def _named_plainly(cls, name: str) -> str:
        if not _NAME.fullmatch(name):
            raise ValueError(
                "a responsibility's name is lower-case letters, digits, "
                "hyphens and underscores"
            )
        if name.startswith(LEAD):
            raise ValueError(f"a responsibility's name does not begin with {LEAD!r}")
        return name

    def offered(self, *, lead: bool = False) -> tuple[str, ...]:
        """The tools its holder has.

        Args:
            lead: Where its team only reviews the work of a session.
        """
        return tuple(self.lead_tools if lead else self.tools)

    def said(self, *, lead: bool = False) -> tuple[str, str]:
        """What its holder is told of its part, with the name the rules of
        a document speak to it under.

        Args:
            lead: Where its team only reviews the work of a session.
        """
        return (
            (f"{LEAD}{self.name}", self.lead_text) if lead else (self.name, self.text)
        )
