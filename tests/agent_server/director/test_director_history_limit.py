"""The limit on an agent's history is held in the tokens its provider counts."""

from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock

from openhands.agent_server.director.history_limit import ReportedTokensCondenser
from openhands.sdk.context.condenser.base import CondenserBase
from openhands.sdk.context.condenser.llm_summarizing_condenser import Reason
from openhands.sdk.context.view import View
from openhands.sdk.event.llm_convertible import MessageEvent
from openhands.sdk.llm import LLM, Message, TextContent


def _history(messages: int) -> View:
    """A history of ``messages`` messages, each counted here as 10 tokens."""
    return View.from_events(
        [
            MessageEvent(
                llm_message=Message(role="user", content=[TextContent(text="A" * 40)]),
                source="user",
            )
            for _ in range(messages)
        ]
    )


def _condenser() -> ReportedTokensCondenser:
    return ReportedTokensCondenser(
        llm=LLM(model="anthropic/claude-sonnet-5-5", usage_id="condenser"),
        max_size=1000,
        max_tokens=150,
    )


def _agent_llm() -> MagicMock:
    llm = MagicMock(spec=LLM)
    llm.model = "claude"
    llm.effective_max_input_tokens = None
    llm.metrics = SimpleNamespace(token_usages=[])
    cast(MagicMock, llm.get_token_count).side_effect = lambda messages, **_: (
        sum(len(part.text) for message in messages for part in message.content) // 4
    )
    return llm


def _reported(llm: MagicMock, prompt_tokens: int) -> None:
    usages = llm.metrics.token_usages
    usages.append(
        SimpleNamespace(prompt_tokens=prompt_tokens, response_id=f"r{len(usages)}")
    )


def test_the_limit_is_in_the_providers_tokens_once_it_has_reported() -> None:
    condenser = _condenser()
    agent_llm = _agent_llm()

    # Ten messages are counted here as 100 tokens: under the limit.
    assert condenser.get_condensation_reasons(_history(10), agent_llm) == set()

    # The provider counted that same history as 190.
    _reported(agent_llm, 190)

    # Eleven are 110 here, and so about 209 to the provider: over the limit,
    # which the count made here alone would not have found.
    assert condenser.get_condensation_reasons(_history(11), agent_llm) == {
        Reason.TOKENS
    }
    # What is kept after summarising is half the limit in the provider's
    # tokens too: about 39 of the tokens counted here.
    assert condenser._effective_max_tokens(agent_llm) == 78


def test_a_report_on_a_history_that_was_summarised_is_not_set_against_it() -> None:
    condenser = _condenser()
    agent_llm = _agent_llm()
    condenser.get_condensation_reasons(_history(10), agent_llm)
    _reported(agent_llm, 190)
    assert condenser.get_condensation_reasons(_history(11), agent_llm)

    # The next call read the summarised history (4 messages, 40 here), not the
    # 11 that were counted: its report must not be set against those.
    _reported(agent_llm, 76)
    assert condenser.get_condensation_reasons(_history(4), agent_llm) == set()
    assert condenser._effective_max_tokens(agent_llm) == 78

    # From here on reports are taken in again.
    _reported(agent_llm, 80)
    condenser.get_condensation_reasons(_history(5), agent_llm)
    assert condenser._effective_max_tokens(agent_llm) == 75


def test_the_count_made_here_stands_until_the_provider_reports() -> None:
    condenser = _condenser()
    agent_llm = _agent_llm()

    assert condenser.get_condensation_reasons(_history(15), agent_llm) == set()
    assert condenser.get_condensation_reasons(_history(16), agent_llm) == {
        Reason.TOKENS
    }


def test_an_agent_is_given_it_by_its_kind() -> None:
    given = CondenserBase.model_validate(
        {
            "kind": "ReportedTokensCondenser",
            "llm": {"model": "anthropic/claude-sonnet-5-5", "usage_id": "condenser"},
            "max_tokens": 150000,
        }
    )
    assert isinstance(given, ReportedTokensCondenser)
