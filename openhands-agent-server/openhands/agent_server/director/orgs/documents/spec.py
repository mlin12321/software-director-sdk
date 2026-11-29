"""How a team works inside its folder."""

from collections.abc import Sequence
from typing import Any, ClassVar

from openhands.agent_server.director.documents.protocol import DocumentProtocolBase
from openhands.agent_server.director.documents.registry import register_protocol
from openhands.agent_server.director.documents.schema import (
    BriefedPart,
    DocumentsBriefed,
    DocumentToolCall,
    DocumentToolResult,
    ShownDocument,
)
from openhands.agent_server.director.documents.store import TeamRef
from openhands.agent_server.director.documents.writer import (
    DocumentWriterBase,
    EditorWriter,
)


class SpecWriter(EditorWriter):
    """Writes a spec, and says what its first line makes the team for."""

    def __call__(self, call: DocumentToolCall) -> DocumentToolResult:
        written = super().__call__(call)
        ref = call.team.keeps(self.document.name)
        text = self.store.read(call.team.session, ref) or ""
        first = text.strip().splitlines()[0] if text.strip() else ""
        return DocumentToolResult(
            written.answer, summary=first.lstrip("# ").strip()[:200]
        )


class SpecProtocol(DocumentProtocolBase):
    """A team's own account of its work. Its first line says what the team
    is for, and the member that takes over what a removed team left may
    write it while it does. Each sub-team reads it, to see where its part
    stands in the whole: it binds nobody, as the contracts do."""

    # A sub-team that knows only its own part cannot tell what matters
    # most in it.
    read_by_sub_teams: ClassVar[bool] = True
    usable_in_hand_over: ClassVar[bool] = True
    # How a removed team worked is where the next team in its folder starts.
    stays_when_team_is_removed: ClassVar[bool] = True
    needed_before_work: ClassVar[bool] = True
    writer_class: ClassVar[type[DocumentWriterBase]] = SpecWriter

    def told_to_reader(
        self,
        reader: TeamRef,  # noqa: ARG002
        shown: Sequence[ShownDocument],
    ) -> dict[str, Any]:
        return {
            "spec": next((found.text for found in shown if found.own), None),
            "spec_of_the_team_above": [found.text for found in shown if not found.own],
        }

    def told_in_briefing(self, briefed: DocumentsBriefed) -> Sequence[BriefedPart]:
        return [
            BriefedPart(
                "Your team's spec:"
                if found.own
                else "The spec of the team above, to see where your part stands "
                "in the whole and what matters most (read-only; what you must "
                "keep is in the contracts, not here):",
                found.text,
            )
            for found in briefed.shown
        ]


register_protocol("spec", SpecProtocol)
