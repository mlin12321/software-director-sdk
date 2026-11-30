"""A limit on an agent's history that is counted as its provider counts.

The summarising condenser counts tokens on this machine, and for some models
that count is far below what the provider counts and bills: a history limited
to 150,000 tokens was sent at 280,000. This condenser sets what the provider
last reported against what was counted here for the same history, and holds
the limit in the provider's tokens.
"""

from pydantic import PrivateAttr

from openhands.sdk.context.condenser.llm_summarizing_condenser import (
    LLMSummarizingCondenser,
    Reason,
)
from openhands.sdk.context.condenser.utils import get_total_token_count
from openhands.sdk.context.view import View
from openhands.sdk.llm import LLM


# How far the two counts are taken to differ at most: beyond this a report is
# of something other than the history that was counted.
_LEAST, _MOST = 0.5, 4.0


class ReportedTokensCondenser(LLMSummarizingCondenser):
    """Summarises once the history passes ``max_tokens`` of the provider's
    tokens. Until the provider has reported on a call, the count made here
    stands."""

    # The provider's tokens for one counted here, as of its last report.
    _scale: float = PrivateAttr(default=1.0)
    # What was counted here for the history that went into the next call.
    _counted: int = PrivateAttr(default=0)
    # The call whose report has been taken in.
    _seen: str = PrivateAttr(default="")

    def _effective_max_tokens(self, agent_llm: LLM | None) -> int | None:
        limit = super()._effective_max_tokens(agent_llm)
        return None if limit is None else int(limit / self._scale)

    def get_condensation_reasons(
        self, view: View, agent_llm: LLM | None = None
    ) -> set[Reason]:
        if agent_llm is None or self.max_tokens is None:
            return super().get_condensation_reasons(view, agent_llm)
        usages = agent_llm.metrics.token_usages
        last = usages[-1] if usages else None
        if last is not None and last.response_id != self._seen:
            self._seen = last.response_id
            if self._counted and last.prompt_tokens:
                self._scale = min(
                    max(last.prompt_tokens / self._counted, _LEAST), _MOST
                )
        reasons = super().get_condensation_reasons(view, agent_llm)
        # A history about to be summarised is not the one the next call reads.
        self._counted = 0 if reasons else get_total_token_count(view.events, agent_llm)
        return reasons
