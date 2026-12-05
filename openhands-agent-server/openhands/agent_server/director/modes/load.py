"""Reads the modes that are declared, from their YAML files."""

from collections.abc import Iterable
from pathlib import Path

import yaml
from pydantic import ValidationError

from openhands.agent_server.director.modes.schema import Mode
from openhands.sdk.logger import get_logger


logger = get_logger(__name__)

# The folder of an org's own modes, beside its ``director.yaml``.
MODES_FOLDER = "modes"


class InvalidMode(ValueError):
    """A mode's file does not say what a mode may say."""


def read_mode(path: Path, tools: Iterable[str], started: Iterable[str]) -> Mode:
    """The mode a file says there is.

    Args:
        tools: The names of the director's own tools.
        started: The modes the director starts. A file says what one of
            them is; it does not add one.

    Raises:
        InvalidMode: The file is not a mode, is not one the director
            starts, names a tool that is not the director's own, or is not
            named as its mode is.
    """
    try:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise InvalidMode(f"{path}: cannot be read as YAML: {error}") from error
    if not isinstance(loaded, dict):
        raise InvalidMode(f"{path}: a mode is a mapping")
    loaded.setdefault("name", path.stem)
    try:
        found = Mode.model_validate(loaded)
    except ValidationError as error:
        raise InvalidMode(f"{path}: {error}") from error
    if found.name != path.stem:
        raise InvalidMode(
            f"{path}: the mode is named {found.name!r}; name the file after it"
        )
    known = tuple(started)
    if found.name not in known:
        raise InvalidMode(
            f"{path}: the director starts no mode named {found.name!r}; it "
            f"starts {', '.join(known)}"
        )
    unknown = sorted(set(found.tools) - {*tools})
    if unknown:
        raise InvalidMode(
            f"{path}: the director has no tool of its own named {', '.join(unknown)}"
        )
    return found


def load_modes(
    folders: Iterable[Path], tools: Iterable[str], started: Iterable[str]
) -> dict[str, Mode]:
    """The modes of the YAML files in ``folders``, by name; a later
    folder's takes the place of an earlier one of the same name.

    A file that is no mode is left out and logged: one bad file does not
    take the others with it.
    """
    known, names = tuple(tools), tuple(started)
    found: dict[str, Mode] = {}
    for folder in folders:
        if not folder.is_dir():
            continue
        for path in sorted([*folder.glob("*.yaml"), *folder.glob("*.yml")]):
            try:
                found[path.stem] = read_mode(path, known, names)
            except InvalidMode:
                logger.exception("Ignoring the mode in %s", path)
    return found
