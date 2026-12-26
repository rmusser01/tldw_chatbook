"""Measure an agent request against its context budget (TASK-47846 review).

Moved out of ``AgentService._project_instruction_request_fits``, which
answered only True or False: a request whose tokens could not be counted, or
a model with no usable limit, was refused with the same "does not fit the
window" copy as a request that was simply too long, and the copy named the
planned window even when the model's own limit was the one compared. The
refusal now carries its cause and the numbers it compared.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from .agent_models import AgentConfig, ContextBudgetExceeded


def request_budget_refusal(
    config: AgentConfig,
    api_endpoint: str,
    request: Any,
    *,
    input_budget_tokens: int | None,
    token_limit: Callable[..., Any],
    count_messages: Callable[..., Any],
    estimate: Callable[..., Any],
) -> ContextBudgetExceeded | None:
    """Fit an exact request, optionally narrowed by its compact plan.

    Args:
        config: The run's config (model, reply reservation, replay policy).
        api_endpoint: The provider key the request goes to.
        request: The ``ModelRequest`` (its ``messages`` and ``tools``).
        input_budget_tokens: A compact plan's input ceiling, or None.
        token_limit: ``get_model_token_limit``, passed by the caller so its
            module-level patches still apply.
        count_messages: ``count_model_messages``, likewise.
        estimate: ``estimate_tokens``, likewise.

    Returns:
        None when the request fits, else the refusal to raise.
    """
    try:
        limit = token_limit(config.model, api_endpoint)
    except Exception:  # noqa: BLE001 - any failure is "no usable limit"
        limit = None
    reserve = config.response_reserve_tokens
    if (
        type(limit) is not int
        or limit <= 0
        or type(reserve) is not int
        or reserve < 0
        or (
            input_budget_tokens is not None
            and (type(input_budget_tokens) is not int or input_budget_tokens < 0)
        )
    ):
        return ContextBudgetExceeded(
            "model context limit is not usable", cause="invalid_limit"
        )
    try:
        used = count_messages(
            list(request.messages),
            config.model,
            api_endpoint,
            reasoning_replay=config.reasoning_replay,
        )
        if type(used) is not int or used <= 0:
            raise ValueError("no message count")
        if request.tools:
            schema_tokens = estimate(
                json.dumps(list(request.tools), sort_keys=True, separators=(",", ":")),
                config.model,
                provider=api_endpoint,
            )
            if type(schema_tokens) is not int or schema_tokens <= 0:
                raise ValueError("no schema count")
            used += schema_tokens
    except Exception:  # noqa: BLE001 - any failure is "could not be counted"
        return ContextBudgetExceeded(
            "request tokens could not be counted", cause="count_failed"
        )
    available = limit - reserve
    window_tokens: int | None = limit
    if input_budget_tokens is not None and input_budget_tokens < available:
        available, window_tokens = input_budget_tokens, None
    if used <= available:
        return None
    return ContextBudgetExceeded(
        "request exceeds model context budget",
        used=used,
        available=available,
        window_tokens=window_tokens,
    )
