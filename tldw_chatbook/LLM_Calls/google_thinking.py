"""Google Gemini thinkingConfig translation helper."""

from __future__ import annotations

from typing import Any

_GEMINI_EFFORT_BUDGETS: dict[str, int] = {
    "minimal": 1024,
    "low": 2048,
    "medium": 8192,
    "high": 16384,
    "xhigh": 24576,
    "max": 24576,
}

_GEMINI_3_EFFORT_LEVELS: dict[str, str] = {
    "minimal": "minimal",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "high",
    "max": "high",
}


def build_google_thinking_config(
    *,
    model: object,
    reasoning_effort: object = None,
    thinking_effort: object = None,
    thinking_budget_tokens: object = None,
) -> dict[str, Any] | None:
    """Build Gemini ``generationConfig.thinkingConfig`` from generic controls."""
    if (
        isinstance(thinking_budget_tokens, int)
        and not isinstance(thinking_budget_tokens, bool)
        and thinking_budget_tokens >= 0
    ):
        return {"thinkingBudget": int(thinking_budget_tokens)}
    raw_effort = thinking_effort if thinking_effort is not None else reasoning_effort
    if not isinstance(raw_effort, str) or not raw_effort.strip():
        return None
    effort = raw_effort.strip().lower()
    if effort in {"none", "off"}:
        return {"thinkingBudget": 0}
    model_name = str(model or "").strip().lower()
    if "gemini-3" in model_name:
        level = _GEMINI_3_EFFORT_LEVELS.get(effort)
        return {"thinkingLevel": level} if level else None
    budget = _GEMINI_EFFORT_BUDGETS.get(effort)
    return {"thinkingBudget": budget} if budget is not None else None
