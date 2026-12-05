"""The kinds of organisation shipped with the director, and the documents
their teams keep.

Everything that is particular to how these organisations work is here and
not in the director itself: which types of team there are, which documents
a team keeps, and what becomes of a document as the team's work goes on.
"""

from pathlib import Path

from openhands.agent_server.director.org import register_org
from openhands.agent_server.director.orgs import documents  # noqa: F401
from openhands.agent_server.director.orgs.open import OpenOrg
from openhands.agent_server.director.orgs.research import ResearchOrg
from openhands.agent_server.director.orgs.software import SoftwareOrg


# The kinds an org's settings may name beside what whoever runs the server
# adds, each with the types of team it ships.
for _org in (SoftwareOrg, ResearchOrg, OpenOrg):
    register_org(_org)
# The documents the shipped types keep, one YAML file for each.
SHIPPED_DOCUMENTS = Path(__file__).parent / "documents"
# What a member of a shipped type may be responsible for, one YAML file for
# each.
SHIPPED_RESPONSIBILITIES = Path(__file__).parent / "responsibilities"
# The modes a member of a shipped type may have, one YAML file for each.
SHIPPED_MODES = Path(__file__).parent / "modes"

__all__ = [
    "SHIPPED_DOCUMENTS",
    "SHIPPED_MODES",
    "SHIPPED_RESPONSIBILITIES",
    "OpenOrg",
    "ResearchOrg",
    "SoftwareOrg",
]
