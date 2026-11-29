"""Whoever runs the server adds kinds of org and coding environments."""

from pathlib import Path

import pytest

from openhands.agent_server.director.environment import (
    EnvironmentFailed,
    coding_environment,
    coding_environments,
    register_coding_environment,
)
from openhands.agent_server.director.environment.git import GitCodingEnvironment
from openhands.agent_server.director.environment.memory import (
    MemoryRecordsEnvironment,
)
from openhands.agent_server.director.models import CreateOrgRequest
from openhands.agent_server.director.org import (
    OrgBase,
    org_kinds,
    org_types_folders,
    register_org,
)
from openhands.agent_server.director.service import DirectorService
from openhands.agent_server.director.service.team_type_service import TeamTypeService
from tests.agent_server.director.conftest import (
    ANALYST,
    FakeLauncher,
    node,
    root_conversation,
)
from tests.agent_server.director.test_team_documents import (
    RootAboveApi,
    TextsInADict,
)


def test_a_kind_of_org_brings_its_types_of_team(tmp_path: Path):
    (tmp_path / "auditor.yaml").write_text(ANALYST)

    class Bureau(OrgBase):
        name = "bureau"
        types_folder = tmp_path

    register_org(Bureau)

    assert org_kinds()["bureau"] is Bureau and tmp_path in org_types_folders()
    # The shipped kinds are there as before.
    assert {"software", "research", "open"} <= set(org_kinds())
    team_types = TeamTypeService(
        config_file=None,
        documents=TextsInADict(),
        tree=RootAboveApi(),
        org=lambda: pytest.fail("no org is asked for"),
    )
    assert "auditor" in team_types.agent_types


def test_a_kind_of_org_needs_a_name():
    class Nameless(OrgBase):
        pass

    with pytest.raises(ValueError, match="has no name"):
        register_org(Nameless)


async def test_a_director_works_in_the_environment_it_is_started_with(
    repo: Path, launcher: FakeLauncher
):
    made: list[MemoryRecordsEnvironment] = []

    def make() -> MemoryRecordsEnvironment:
        made.append(MemoryRecordsEnvironment(work=GitCodingEnvironment()))
        return made[-1]

    register_coding_environment("records-in-memory", make)
    assert {"git", "records-in-memory"} <= set(coding_environments())

    service = DirectorService(
        repo,
        save_delay=0,
        run_limit_retry=0,
        remembered=repo.parent / "director.json",
        environment="records-in-memory",
    )
    await service.start(launcher)
    await service.session_lifecycle.create_org(
        CreateOrgRequest(
            title="Lab", task="Find out", conversation=root_conversation(repo)
        )
    )
    await service.work_queue.settled()

    # The org runs, and its tree is kept where that environment keeps it.
    assert service.environment is made[0]
    assert node(service, "root").agents
    service.org_save.wait()
    assert made[0].org_tree(repo).head() is not None
    assert GitCodingEnvironment().org_tree(repo).head() is None
    await service.aclose()


def test_an_environment_nobody_registered_is_refused(repo: Path):
    with pytest.raises(EnvironmentFailed, match="no coding environment named 'svn'"):
        coding_environment("svn")
    with pytest.raises(EnvironmentFailed, match="git"):
        DirectorService(repo, environment="svn")


def test_an_environment_needs_a_name():
    with pytest.raises(ValueError, match="needs a name"):
        register_coding_environment("", GitCodingEnvironment)
