"""A type names the members of its teams and the tools each has."""

from pathlib import Path

import pytest

from openhands.agent_server.director.agent_types import (
    InvalidAgentType,
    TeamTemplate,
    load_types,
    read_type,
)
from openhands.agent_server.director.documents.declared import load_documents
from openhands.agent_server.director.org import org_types_folders
from openhands.agent_server.director.orgs import SHIPPED_DOCUMENTS
from openhands.agent_server.director.service.team_type_service import (
    DIRECTOR_TOOL_NAMES,
)
from tests.agent_server.director.conftest import (
    LAB,
    MODES,
    RESPONSIBILITIES,
    lab_responsibilities,
)


DOCUMENTS = load_documents([SHIPPED_DOCUMENTS])


def lab(tmp_path: Path, text: str = LAB) -> TeamTemplate:
    path = tmp_path / "lab.yaml"
    path.write_text(text)
    return read_type(
        path,
        DIRECTOR_TOOL_NAMES,
        DOCUMENTS,
        lab_responsibilities(tmp_path / "org"),
        MODES,
    )


def test_the_shipped_types_have_an_ic_that_works_and_a_manager():
    types = load_types(
        org_types_folders(), DIRECTOR_TOOL_NAMES, DOCUMENTS, RESPONSIBILITIES, MODES
    )

    assert set(types) >= {"software-engineer", "researcher", "research-engineer"}
    for kind in types.values():
        assert list(kind.agents) == ["ic", "manager"]
        assert kind.titles == {"ic": "IC", "manager": "Manager"}
        assert kind.agents["ic"].text and kind.agents["manager"].text
        assert kind.writer == "ic"
        assert kind.member_with("submit_review") == "ic"
        assert kind.member_with("review_team") == "ic"
        assert kind.member_with("approve_teams") == "manager"
        assert kind.member_with("settle_teams", lead=True) == "manager"
        assert not kind.has("manager", "write_spec")
        assert not kind.has("ic", "prune_team")


def test_a_type_names_its_own_members(tmp_path: Path):
    kind = lab(tmp_path)

    assert list(kind.agents) == ["bench", "referee", "chair"]
    assert kind.writer == "bench"
    assert kind.member_with("review_team") == "referee"
    assert kind.member_with("approve_teams") == "chair"
    assert kind.has("chair", "settle_teams") and not kind.has("bench", "review_team")
    assert "Runs the experiments." in kind.text_for("bench")
    assert kind.text_for("chair") == "" and kind.text_for("nobody") == ""
    # A member is called by its name unless its type gives it a title.
    assert kind.title_of("referee") == "referee"


def test_a_type_names_its_members_itself(tmp_path: Path):
    with pytest.raises(InvalidAgentType, match="agents"):
        lab(tmp_path, "description: A lab.\n")


BENCH = "    responsibilities: [bench]\n"
REFEREE = "    responsibilities: [reviewer]\n"
CHAIR = "    responsibilities: [manager]\n"
ONE_WRITER = "works in the team's folder"
ONE_REVIEWER = "`review_team` is held by one member"


@pytest.mark.parametrize(
    ("change", "said"),
    [
        # Nobody works in the folder, or two do.
        ((BENCH, ""), ONE_WRITER),
        ((REFEREE, "    responsibilities: [reviewer, writer]\n"), ONE_WRITER),
        # Nobody reviews, or two do.
        ((REFEREE, ""), ONE_REVIEWER),
        ((CHAIR, "    responsibilities: [manager, referee-too]\n"), ONE_REVIEWER),
        ((CHAIR, "    text: Sits.\n"), "`approve_teams` is held by one member"),
        # A responsibility for one member is held by one.
        ((CHAIR, "    responsibilities: [manager, reviewer]\n"), "`reviewer` is held"),
        ((CHAIR, "    responsibilities: [chairing]\n"), "no responsibility named"),
        (("[report, write_spec]", "[report, no_such_tool]"), "no_such_tool"),
        # What a member may do is its responsibilities', not the type's to say.
        ((BENCH, BENCH + "    writes: true\n"), "writes"),
        (("A lab.", "A lab.\nic: Works."), "ic"),
        (("  referee:\n", "  referee:\n    like: bench\n"), "like"),
    ],
)
def test_a_type_the_director_could_not_run_is_refused(
    tmp_path: Path, change: tuple[str, str], said: str
):
    assert change[0] in LAB
    folder = tmp_path / "org" / "responsibilities"
    folder.mkdir(parents=True)
    # One that reviews as the shipped reviewer does, for any number of members.
    (folder / "referee-too.yaml").write_text(
        "description: Reviews too.\nheld_by: any\ntools: [review_team]\n"
    )

    with pytest.raises(InvalidAgentType, match=said):
        lab(tmp_path, LAB.replace(*change, 1))


def test_a_responsibility_brings_its_holder_tools_and_permissions(tmp_path: Path):
    kind = lab(tmp_path)

    bench, referee = kind.agents["bench"], kind.agents["referee"]
    assert [found.name for found in bench.held] == ["bench"]
    assert bench.writes and not referee.writes
    # What its responsibilities bring comes first, then its own.
    assert referee.offered() == ("review_team", "read_team_context")
    assert bench.offered(lead=True) == ("read_team_context",)
    # A responsibility says what its holder is told where it is.
    assert [whom for whom, _ in kind.agents["chair"].said()] == ["manager"]
    assert [whom for whom, _ in kind.agents["chair"].said(lead=True)] == [
        "lead_manager"
    ]
    assert bench.said() == ()
