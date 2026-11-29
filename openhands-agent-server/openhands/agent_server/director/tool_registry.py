"""The tools the director has beside its own: whoever runs the server adds
one by registering its :class:`ToolSpec`.

A tool added here is one a responsibility may name, so a type can give it
to a member of its teams. What it does is its own ``act``; nothing else
of the director knows it.
"""

from collections.abc import Callable
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    # The tools package gives agents their tools and reads the service;
    # the service reads this, so nothing of that package is imported here.
    from openhands.agent_server.director.tools.spec import ToolSpec


# The tools added, by name, and who is told of each: the part that gives
# agents their tools listens here, as it does for the documents' tools.
_added: dict[str, "ToolSpec"] = {}
_listeners: list[Callable[["ToolSpec"], object]] = []


def register_director_tool(spec: "ToolSpec") -> None:
    """Add a tool to the ones the director has. Registered again under the
    same name with what it takes unchanged, it takes on what it now says.

    Raises:
        ValueError: The director has another tool of that name.
    """
    for tell in _listeners:
        tell(spec)
    _added[spec.name] = spec


def registered_tool_names() -> tuple[str, ...]:
    """The names of the tools added, in the order they were."""
    return tuple(_added)


def when_tool_is_registered(tell: Callable[["ToolSpec"], object]) -> None:
    """Have ``tell`` called with every tool added, the ones before now as
    well."""
    _listeners.append(tell)
    for spec in list(_added.values()):
        tell(spec)
