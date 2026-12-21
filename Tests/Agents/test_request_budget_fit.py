"""TASK-47846 review: a context-budget refusal says which check refused it.

``AgentService._project_instruction_request_fits`` answered only True or
False, so a request whose tokens could not be counted, or a model with no
usable limit, was refused with the same "does not fit the window" copy as a
request that was simply too long, and the copy named the planned window even
when the model's own limit was the one compared.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tldw_chatbook.Agents.agent_models import AgentConfig, ContextBudgetExceeded
from tldw_chatbook.Agents.request_budget_fit import request_budget_refusal

_REQUEST = SimpleNamespace(messages=({"role": "user", "content": "hi"},), tools=())


def _refusal(*, limit=8_192, used=1_000, reserve=1_024, input_budget=None):
    def count(*_args, **_kwargs):
        if isinstance(used, Exception):
            raise used
        return used

    return request_budget_refusal(
        AgentConfig(model="m", system_prompt="s", response_reserve_tokens=reserve),
        "llama_cpp",
        _REQUEST,
        input_budget_tokens=input_budget,
        token_limit=lambda *_a: limit,
        count_messages=count,
        estimate=lambda *_a, **_k: 10,
    )


def test_a_request_that_fits_is_not_refused():
    assert _refusal() is None


def test_an_over_long_request_names_the_model_limit_it_was_compared_with():
    refusal = _refusal(used=7_500)

    assert isinstance(refusal, ContextBudgetExceeded)
    assert (refusal.cause, refusal.used, refusal.available) == ("over_budget", 7_500, 7_168)
    assert refusal.window_tokens == 8_192


def test_an_over_long_request_under_the_plans_ceiling_names_no_model_limit():
    refusal = _refusal(used=3_000, input_budget=2_250)

    assert (refusal.cause, refusal.used, refusal.available) == ("over_budget", 3_000, 2_250)
    # The plan's ceiling was compared, not the model limit: the Console names
    # the window that plan was sized against.
    assert refusal.window_tokens is None


@pytest.mark.parametrize("used", [0, "many", RuntimeError("tokenizer")])
def test_a_request_that_cannot_be_counted_is_refused_for_that(used):
    refusal = _refusal(used=used)

    assert refusal.cause == "count_failed"
    assert (refusal.used, refusal.available, refusal.window_tokens) == (None, None, None)


@pytest.mark.parametrize(
    "overrides", [{"limit": 0}, {"limit": None}, {"input_budget": -1}]
)
def test_a_model_with_no_usable_limit_is_refused_for_that(overrides):
    refusal = _refusal(**overrides)

    assert refusal.cause == "invalid_limit"
    assert (refusal.used, refusal.available, refusal.window_tokens) == (None, None, None)
