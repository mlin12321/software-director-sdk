"""What a document is said to be: one YAML file for each.

The file holds data only: what the document is called, what it holds, and
what its tool and its protocol are named. How it is written, merged or
shortened is not said here.
"""

import re
from collections.abc import Iterable
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from openhands.sdk.logger import get_logger


logger = get_logger(__name__)

# The folder of an org's own documents, beside its ``director.yaml``.
DOCUMENTS_FOLDER = "documents"
_NAME = re.compile(r"[a-z0-9][a-z0-9_-]*")
_WHOM = _NAME
# Whom a rule is said to that is no responsibility.
RULES_SAID_TO = (
    "everyone",
    "hand_over",
    "teams_replaced",
    "sub_teams_changed",
    "handed_over",
)


class InvalidDocument(ValueError):
    """A document's file does not say what a document may say."""


class Document(BaseModel):
    """A document teams may keep."""

    model_config = ConfigDict(extra="forbid")

    name: str
    description: str = Field(
        min_length=1,
        description=(
            "What it holds, in a line or two. A type of team may say what it "
            "holds for its teams instead."
        ),
    )
    tool: str = Field(
        default="",
        description=(
            "The name of the tool its team writes it with. Empty: `write_<name>`."
        ),
    )
    tool_description: str = Field(
        default="",
        description=(
            "What the agents that have its tool are told the tool is for. "
            "Empty: that it writes the document."
        ),
    )
    protocol: str | None = Field(
        default=None,
        description=(
            "The name of what the document does as its team's work goes on. "
            "None: it is a plain text its team rewrites."
        ),
    )
    rules: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "What the members of a team that keeps it are told of it with "
            "how the org works, by whom it is said to: `everyone` for all "
            "of them; the name of a responsibility for whoever holds it "
            "(`writer` for the one that works in the team's folder, "
            "`reviewer` for the one that reviews the teams below, `manager` "
            "for the one that decides on its sub-teams), and `lead_` with "
            "that name for its holder where the team only reviews a "
            "session's work (`lead_reviewer`, `lead_manager`); `hand_over` "
            "for the conversation that passes on what removed teams left, "
            "`teams_replaced` for the {writer} once sub-teams it had were "
            "replaced, `sub_teams_changed` for the {writer} once sub-teams "
            "were set up below it or one was pruned, and `handed_over` for "
            "the {writer} of a team that is handed what the teams before it "
            "left. A text may name a member as `{writer}`, `{reviewer}` or "
            "`{manager}`, and the number of the team's agents as `{count}`."
        ),
    )

    @field_validator("rules")
    @classmethod
    def _said_to_someone(cls, rules: dict[str, str]) -> dict[str, str]:
        for whom in rules:
            if not _WHOM.fullmatch(whom):
                raise ValueError(
                    f"{whom!r} is not whom a rule is said to: lower-case "
                    "letters, digits, hyphens and underscores"
                )
        return rules

    @field_validator("name")
    @classmethod
    def _named_plainly(cls, name: str) -> str:
        if not _NAME.fullmatch(name):
            raise ValueError(
                "a document's name is lower-case letters, digits, hyphens "
                "and underscores"
            )
        return name

    @property
    def rules_by_member(self) -> dict[str, str]:
        """What it says of itself, by whom it says it to."""
        return {str(whom): text for whom, text in self.rules.items()}

    @property
    def written_with(self) -> str:
        """The name of the tool its team writes it with."""
        return self.tool or f"write_{self.name.replace('-', '_')}"

    @property
    def tool_summary(self) -> str:
        """What the agents that have its tool are told it is for."""
        return " ".join(self.tool_description.split()) or (
            f"Write your team's {self.name}: {self.description.strip()} `create` "
            "with the whole of it in `file_text`, `str_replace` to change "
            "one place, `insert` to add text after a line."
        )


def read_document(path: Path) -> Document:
    """The document a file says there is.

    Raises:
        InvalidDocument: The file is not a document, or is not named as
            its document is.
    """
    try:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise InvalidDocument(f"{path}: cannot be read as YAML: {error}") from error
    if not isinstance(loaded, dict):
        raise InvalidDocument(f"{path}: a document is a mapping")
    loaded.setdefault("name", path.stem)
    try:
        found = Document.model_validate(loaded)
    except ValidationError as error:
        raise InvalidDocument(f"{path}: {error}") from error
    if found.name != path.stem:
        raise InvalidDocument(
            f"{path}: the document is named {found.name!r}; name the file after it"
        )
    return found


def load_documents(folders: Iterable[Path]) -> dict[str, Document]:
    """The documents of the YAML files in ``folders``, by name; a later
    folder's document takes the place of an earlier one of the same name.

    A file that is no document is left out and logged: one bad file does
    not take the others with it.
    """
    found: dict[str, Document] = {}
    for folder in folders:
        if not folder.is_dir():
            continue
        for path in sorted([*folder.glob("*.yaml"), *folder.glob("*.yml")]):
            try:
                found[path.stem] = read_document(path)
            except InvalidDocument:
                logger.exception("Ignoring the document in %s", path)
    return found
