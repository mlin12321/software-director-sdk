"""What a sub-team is shown of its folder when it starts."""

from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from openhands.agent_server.director.prompts import FOLDER_EMPTY, FOLDER_NOW
from openhands.agent_server.director.service import DirectorService
from openhands.agent_server.director.split import FOLDER_LISTED, folder_listing
from tests.agent_server.director.conftest import (
    FakeLauncher,
    node,
    split_root,
    started,
)


def briefing(launcher: FakeLauncher, title: str) -> str:
    [start] = [start for start in launcher.derived if title in start.title]
    return start.task


@pytest.fixture
async def service(repo: Path, launcher: FakeLauncher) -> AsyncIterator[DirectorService]:
    service = await started(repo, launcher, stall_poll=3600)
    checkout = Path(node(service, "root").worktree_path)
    (checkout / "services" / "api" / "routes").mkdir(parents=True)
    (checkout / "services" / "api" / "routes" / "orders.py").write_text("a\nb\nc\n")
    (checkout / "services" / "api" / "app.py").write_text("x\n")
    await split_root(service)
    yield service
    await service.aclose()


async def test_a_sub_team_starts_with_what_its_folder_holds(
    service: DirectorService, launcher: FakeLauncher
):
    api, web = briefing(launcher, "API"), briefing(launcher, "Web")

    assert (
        f"{FOLDER_NOW}\nservices/api/app.py (1 lines)\n"
        "services/api/routes/orders.py (3 lines)\n" in api
    )
    assert f"{FOLDER_EMPTY}\n" in web and FOLDER_NOW not in web
    # The team the session was opened at is shown none: the repository is its own.
    assert not any(
        FOLDER_NOW in start.task or FOLDER_EMPTY in start.task
        for start in launcher.derived
        if "API" not in start.title and "Web" not in start.title
    )


def test_a_long_folder_is_listed_in_part(tmp_path: Path):
    (tmp_path / "lib").mkdir()
    for index in range(FOLDER_LISTED + 3):
        (tmp_path / "lib" / f"f{index:04}.txt").write_text("\n")

    listed = folder_listing(tmp_path, "lib")

    assert len(listed) == FOLDER_LISTED + 1
    assert listed[0] == "lib/f0000.txt (1 lines)"
    assert listed[-1] == "... and 3 more files"
    assert folder_listing(tmp_path, "missing") == []
