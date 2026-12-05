"""What a mode is said to be.

A mode is a job a member of a team does in a side conversation of its
own, beside the one it works in. The file holds data only: which tools
work there, what its holder is permitted there and what it is told. What
starts a mode, and what it is asked there, is the director's own.
"""

import re

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


_NAME = re.compile(r"[a-z0-9][a-z0-9_]*")


class ModePermissions(BaseModel):
    """What a member is permitted in the side conversation of a mode. It
    edits no file of its team there, whatever it is permitted where it
    works."""

    model_config = ConfigDict(extra="forbid")

    finishes_merges: bool = Field(
        default=False,
        description=(
            "Whether a merge of the work of a team below that does not go "
            "through by itself is laid out for this conversation to "
            "finish, and not for the one its holder works in."
        ),
    )


class Mode(BaseModel):
    """A side conversation a member of a team has for one kind of job."""

    model_config = ConfigDict(extra="forbid")

    name: str
    description: str = Field(
        min_length=1, description="What its holder does there, in a line."
    )
    title: str = Field(
        default="",
        description=(
            "What it is called in what the director writes to agents and "
            "people, as in 'in review mode'. Empty: its name, with hyphens."
        ),
    )
    tools: list[str] = Field(
        default_factory=list,
        description="The director's own tools that work there, and no other.",
    )
    documents: list[str] = Field(
        default_factory=list,
        description=(
            "The documents its holder may write there, where its org keeps "
            "them: the tool each is written with works there too."
        ),
    )
    only_here: list[str] = Field(
        default_factory=list,
        description=(
            "Those of `tools` that work only there: its holder is not "
            "offered them in the conversation it works in."
        ),
    )
    permissions: ModePermissions = Field(default_factory=ModePermissions)
    rules_as: str = Field(
        default="",
        description=(
            "The name under which the rules of a document speak to its "
            "holder there, such as `reviewer`. Empty: the mode's own name."
        ),
    )
    text: str = Field(
        default="",
        description=(
            "What its holder is told of this conversation, after how the "
            "org works. It may name a member as `{writer}`, `{reviewer}` "
            "or `{manager}`."
        ),
    )

    @field_validator("name")
    @classmethod
    def _named_plainly(cls, name: str) -> str:
        if not _NAME.fullmatch(name):
            raise ValueError(
                "a mode's name is lower-case letters, digits and underscores"
            )
        return name

    @model_validator(mode="after")
    def _keeps_only_what_works_there(self) -> "Mode":
        elsewhere = sorted(set(self.only_here) - set(self.tools))
        if elsewhere:
            raise ValueError(
                f"`only_here` names {', '.join(elsewhere)}, which `tools` does not"
            )
        return self

    @property
    def called(self) -> str:
        """What it is called in what the director writes."""
        return self.title or self.name.replace("_", "-")

    def said(self) -> tuple[str, str]:
        """What its holder is told there, with the name the rules of a
        document speak to it under."""
        return (self.rules_as or self.name, self.text)
