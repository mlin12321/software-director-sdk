"""Reads the responsibilities that are declared, from their YAML files."""

from collections.abc import Iterable
from pathlib import Path

import yaml
from pydantic import ValidationError

from openhands.agent_server.director.responsibilities.schema import Responsibility
from openhands.sdk.logger import get_logger


logger = get_logger(__name__)

# The folder of an org's own responsibilities, beside its ``director.yaml``.
RESPONSIBILITIES_FOLDER = "responsibilities"


class InvalidResponsibility(ValueError):
    """A responsibility's file does not say what a responsibility may say."""


def read_responsibility(path: Path, tools: Iterable[str]) -> Responsibility:
    """The responsibility a file says there is.

    Args:
        tools: The names of the director's own tools. The tool a
            document is written with is no part of a responsibility: the
            type of a team says which documents it keeps and gives their
            tools to its members.

    Raises:
        InvalidResponsibility: The file is not a responsibility, names a
            tool that is not the director's own, or is not named as its
            responsibility is.
    """
    try:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise InvalidResponsibility(
            f"{path}: cannot be read as YAML: {error}"
        ) from error
    if not isinstance(loaded, dict):
        raise InvalidResponsibility(f"{path}: a responsibility is a mapping")
    loaded.setdefault("name", path.stem)
    try:
        found = Responsibility.model_validate(loaded)
    except ValidationError as error:
        raise InvalidResponsibility(f"{path}: {error}") from error
    if found.name != path.stem:
        raise InvalidResponsibility(
            f"{path}: the responsibility is named {found.name!r}; name the "
            "file after it"
        )
    unknown = sorted({*found.tools, *found.lead_tools} - {*tools})
    if unknown:
        raise InvalidResponsibility(
            f"{path}: the director has no tool of its own named {', '.join(unknown)}"
        )
    return found


def load_responsibilities(
    folders: Iterable[Path], tools: Iterable[str]
) -> dict[str, Responsibility]:
    """The responsibilities of the YAML files in ``folders``, by name; a
    later folder's takes the place of an earlier one of the same name.

    A file that is no responsibility is left out and logged: one bad file
    does not take the others with it.
    """
    known = tuple(tools)
    found: dict[str, Responsibility] = {}
    for folder in folders:
        if not folder.is_dir():
            continue
        for path in sorted([*folder.glob("*.yaml"), *folder.glob("*.yml")]):
            try:
                found[path.stem] = read_responsibility(path, known)
            except InvalidResponsibility:
                logger.exception("Ignoring the responsibility in %s", path)
    return found
