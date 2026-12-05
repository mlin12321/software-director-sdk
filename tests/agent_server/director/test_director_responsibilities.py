"""A team may have members beside the ones that work, review and manage:
what each may do is the responsibilities its type gives it, which an org
writes itself, with tools of its own."""

from collections.abc import AsyncIterator
from pathlib import Path
from uuid import UUID

import pytest
from pydantic import BaseModel, Field

from openhands.agent_server.director.models import SplitChild
from openhands.agent_server.director.prompts import org_protocol
from openhands.agent_server.director.responsibilities import (
    InvalidResponsibility,
    read_responsibility,
)
from openhands.agent_server.director.service import DirectorService
from openhands.agent_server.director.service.team_type_service import (
    DIRECTOR_TOOL_NAMES,
)
from openhands.agent_server.director.tools import (
    ApproveTeamsTool,
    ProposeTeamsTool,
    SubmitReviewTool,
    ToolSpec,
    register_director_tool,
)
from openhands.agent_server.director.tools.definition import SubmitReviewAction
from openhands.agent_server.director.tools.remote import call_tool, list_tools
from openhands.sdk.errors import Unprocessable
from tests.agent_server.director.conftest import (
    APPROVE,
    LAB,
    FakeLauncher,
    agent_conversation,
    an_org,
    commit,
    ic,
    manager,
    node,
    proposing,
    reviewer,
    tasked,
    use,
    write_lab,
)


class CountWordsArguments(BaseModel):
    """Count the words of a text."""

    text: str = Field(description="The text.")


# A tool whoever runs the server adds: what it does is its own.
register_director_tool(
    ToolSpec(
        name="count_words",
        summary="Count the words of a text.",
        arguments=CountWordsArguments,
        act=lambda _service, caller, action: (
            f"{len(action.text.split())} words, counted for the {caller.role}."
        ),
        read_only=True,
    )
)

# Any number of members advise; each may write to the others of its team.
ADVISER = """\
description: Reads what the team does and says what it thinks.
held_by: any
tools: [read_team_context, msg_member, count_words]
"""
SPEAKER = "description: Writes to the others.\nheld_by: any\ntools: [msg_member]\n"
ADVISED = (
    LAB.replace("responsibilities: [bench]", "responsibilities: [bench, speaker]", 1)
    + """\
  critic:
    title: Critic
    responsibilities: [adviser]
    sas_profile: thinker
  historian:
    responsibilities: [adviser]
"""
)


@pytest.fixture
def launcher() -> FakeLauncher:
    # The server has the agent profile the critic runs on.
    return FakeLauncher(profiles={"thinker": "acp"})


@pytest.fixture
async def service(
    repo: Path, launcher: FakeLauncher, tmp_path: Path
) -> AsyncIterator[DirectorService]:
    config = tmp_path / "config" / "director.yaml"
    config.parent.mkdir(parents=True)
    config.write_text("")
    write_lab(config.parent, ADVISED)
    for name, text in (("adviser", ADVISER), ("speaker", SPEAKER)):
        (config.parent / "responsibilities" / f"{name}.yaml").write_text(text)
    service = await an_org(repo, launcher, config, agent_type="lab")
    yield service
    await service.aclose()


def member(service: DirectorService, name: str) -> UUID:
    found = agent_conversation(node(service, "root"), name)
    assert found is not None
    return UUID(found)


async def test_a_type_has_as_many_members_as_it_names(service: DirectorService):
    team = service.team_types.team(node(service, "root"))

    assert team.members == ("bench", "referee", "chair", "critic", "historian")
    # The director still finds whom it turns to by what each may do.
    assert (team.writer, team.reviewer, team.manager) == ("bench", "referee", "chair")
    held = {name: found.held for name, found in team.kind.agents.items()}
    assert [found.name for found in held["bench"]] == ["bench", "speaker"]
    assert [found.name for found in held["critic"]] == ["adviser"]
    assert [found.name for found in held["historian"]] == ["adviser"]


async def test_a_member_writes_to_any_other_member_of_its_team(
    service: DirectorService, launcher: FakeLauncher
):
    bench = member(service, "bench")
    asked = call_tool(
        service, bench, "msg_member", {"member": "Critic", "text": "Is it sound?"}
    )
    await service.work_queue.settled()

    # A member has no agent until it is written to: the message starts it.
    assert not asked.is_error and asked.text == "Sent to your Critic."
    critic = member(service, "critic")
    assert "Your bench writes:\nIs it sound?" in "\n".join(
        launcher.messages_to(str(critic))
    )
    assert agent_conversation(node(service, "root"), "historian") is None

    answered = call_tool(
        service, critic, "msg_member", {"member": "bench", "text": "It is not."}
    )
    to_other = call_tool(
        service, critic, "msg_member", {"member": "historian", "text": "Seen this?"}
    )
    await service.work_queue.settled()

    assert not answered.is_error and not to_other.is_error
    assert "Your Critic writes:\nIt is not." in launcher.messages_to(str(bench))[-1]
    # Each pair of members has a thread of its own, whoever wrote first.
    root = node(service, "root")
    threads = {
        tuple(end.member for end in thread.ends): [
            (message.sender, message.text) for message in thread.messages
        ]
        for thread in service.team_context.threads_of(root)
    }
    assert threads == {
        ("bench", "critic"): [("bench", "Is it sound?"), ("critic", "It is not.")],
        ("critic", "historian"): [("critic", "Seen this?")],
    }


async def test_a_member_writes_only_to_the_others_of_its_team(
    service: DirectorService,
):
    bench = member(service, "bench")

    to_itself = call_tool(
        service, bench, "msg_member", {"member": "bench", "text": "Hello."}
    )
    to_nobody = call_tool(
        service, bench, "msg_member", {"member": "dean", "text": "Hello."}
    )

    for refused in (to_itself, to_nobody):
        assert refused.is_error and "no other member of your team" in refused.text
    assert "referee, chair, Critic, historian" in to_nobody.text


async def test_a_responsibility_brings_a_tool_the_director_was_given(
    service: DirectorService,
):
    bench = member(service, "bench")
    call_tool(service, bench, "msg_member", {"member": "critic", "text": "Count."})
    await service.work_queue.settled()
    critic = member(service, "critic")

    offered = [tool.name for tool in list_tools(service, critic)]
    counted = call_tool(service, critic, "count_words", {"text": "one two three"})
    by_bench = call_tool(service, bench, "count_words", {"text": "one"})

    assert sorted(offered) == ["count_words", "msg_member", "read_team_context"]
    assert counted.text == "3 words, counted for the critic."
    assert by_bench.is_error and "not one of your tools" in by_bench.text


def test_a_responsibility_names_only_tools_the_director_has(tmp_path: Path):
    path = tmp_path / "adviser.yaml"
    path.write_text(ADVISER.replace("count_words", "read_minds"))

    with pytest.raises(InvalidResponsibility, match="read_minds"):
        read_responsibility(path, DIRECTOR_TOOL_NAMES)
    # The tool a document is written with is its type's to give.
    path.write_text(ADVISER.replace("count_words", "write_spec"))
    with pytest.raises(InvalidResponsibility, match="write_spec"):
        read_responsibility(path, DIRECTOR_TOOL_NAMES)


async def test_a_member_runs_on_the_agent_profile_its_type_names_for_it(
    service: DirectorService, launcher: FakeLauncher
):
    bench = member(service, "bench")
    for name in ("critic", "historian"):
        call_tool(service, bench, "msg_member", {"member": name, "text": "Look."})
    await service.work_queue.settled()

    starts = {start.conversation_id: start for start in launcher.derived}
    critic, historian = (
        starts[member(service, "critic")],
        starts[member(service, "historian")],
    )
    # Both are started beside the member that works, in its folder.
    assert critic.parent_id == historian.parent_id == bench
    assert critic.isolation == historian.isolation == "shared"
    # One runs on its own profile; the other on what the bench runs on.
    assert (critic.profile, historian.profile) == ("thinker", None)
    kinds = {agent.role: agent.kind for agent in node(service, "root").agents}
    assert (kinds["critic"], kinds["historian"]) == ("acp", "openhands")
    kind = service.team_types.type_of(node(service, "root"))
    assert kind.profiles == ("thinker",)
    assert (kind.profile_of("critic"), kind.profile_of("bench")) == ("thinker", None)


async def test_a_member_whose_agent_profile_the_server_lacks_is_not_started(
    service: DirectorService, launcher: FakeLauncher
):
    del launcher.profiles["thinker"]
    bench = member(service, "bench")

    call_tool(service, bench, "msg_member", {"member": "critic", "text": "Look."})
    await service.work_queue.settled()

    [critic] = [a for a in node(service, "root").agents if a.role == "critic"]
    assert critic.status == "lost"
    assert not any(
        start.conversation_id == UUID(critic.conversation_id)
        for start in launcher.derived
    )


# A type whose teams are one member that works alone: nobody reviews or
# manages there, for such a team never has sub-teams.
ALONE = """\
description: Works in the team's folder and hands its work on.
permissions:
  writes_in_folder: true
tools: [read_team_context, raise_escalation, submit_review]
"""
SOLO = """\
description: One scientist that runs an experiment.
agents:
  scientist:
    responsibilities: [alone]
    text: Run the experiment you are given.
"""


@pytest.fixture
async def with_solo(
    repo: Path, launcher: FakeLauncher, tmp_path: Path
) -> AsyncIterator[DirectorService]:
    config = tmp_path / "config" / "director.yaml"
    for folder in ("types", "responsibilities"):
        (config.parent / folder).mkdir(parents=True)
    config.write_text("")
    (config.parent / "types" / "solo.yaml").write_text(SOLO)
    (config.parent / "responsibilities" / "alone.yaml").write_text(ALONE)
    service = await an_org(repo, launcher, config)
    yield service
    await service.aclose()


async def test_a_team_that_never_splits_is_one_member_that_works(
    with_solo: DirectorService, launcher: FakeLauncher, repo: Path
):
    service = with_solo
    kind = service.team_types.agent_types["solo"]
    assert list(kind.agents) == ["scientist"] and not kind.splits
    # It is told nothing of sub-teams, which it never has.
    told = org_protocol(kind.names)
    assert "If you are the scientist" in told and "Do your team's work" in told
    assert "sub-team" not in told and "one agents: a scientist, who does" in told

    await use(
        service,
        ic(service),
        ProposeTeamsTool,
        proposing(
            [
                SplitChild(title="Assay", path="assay", task="Run the assay"),
                SplitChild(title="Rig", path="rig", task="Build", agent_type="solo"),
            ]
        ),
    )
    await use(service, manager(service), ApproveTeamsTool, APPROVE)
    await tasked(service)

    # The team is its one member, with the tools its responsibility brings.
    rig = node(service, "rig")
    assert [agent.role for agent in rig.agents] == ["scientist"]
    scientist = UUID(str(agent_conversation(rig, "scientist")))
    assert sorted(tool.name for tool in list_tools(service, scientist)) == [
        "raise_escalation",
        "read_team_context",
        "submit_review",
    ]
    commit(repo, "rig/frame.md", "A frame.\n")
    await use(
        service, str(scientist), SubmitReviewTool, SubmitReviewAction(summary="Done.")
    )
    # Its work is reviewed by the team above, as any team's is.
    assert "Review request" in "\n".join(launcher.messages_to(reviewer(service)))
    assert node(service, "rig").review is not None


async def test_the_top_team_is_of_a_type_that_reviews(
    repo: Path, launcher: FakeLauncher, tmp_path: Path
):
    config = tmp_path / "config" / "director.yaml"
    for folder in ("types", "responsibilities"):
        (config.parent / folder).mkdir(parents=True)
    config.write_text("")
    (config.parent / "types" / "solo.yaml").write_text(SOLO)
    (config.parent / "responsibilities" / "alone.yaml").write_text(ALONE)

    with pytest.raises(Unprocessable, match="no member of that type reviews"):
        await an_org(repo, launcher, config, agent_type="solo")
