"""Configured destinations and per-consultation usage for Side Chat."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterator, Mapping
from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING

from tldw_chatbook.config import SHIPPED_SAMPLE_MODEL_IDS

from .custom_endpoint_registry import (
    load_custom_endpoints,
    provider_identity_key,
    split_custom_endpoint_id,
)
from .provider_usage import ProviderUsage

if TYPE_CHECKING:
    from .console_provider_gateway import ConsoleProviderStreamSignals

AdvisorReview = Callable[[str, tuple[tuple[str, str], ...]], Awaitable[bool]]


@dataclass(frozen=True, slots=True)
class AdvisorChoice:
    """A configured identity only. Credentials and endpoints belong to the gateway."""

    provider: str
    model: str


def configured_advisors(config: Mapping[str, object]) -> Iterator[AdvisorChoice]:
    """Yield saved model pairs, excluding samples and unregistered custom IDs."""
    providers = config.get("providers")
    if isinstance(providers, Mapping):
        for key, models in providers.items():
            if not isinstance(key, str) or not isinstance(models, (list, tuple)):
                continue
            provider = provider_identity_key(key)
            if not provider or split_custom_endpoint_id(provider):
                continue
            for model in models:
                if (
                    isinstance(model, str)
                    and model.strip()
                    and model.strip() not in SHIPPED_SAMPLE_MODEL_IDS
                ):
                    yield AdvisorChoice(provider, model.strip())
    for entry in load_custom_endpoints(config).values():
        for model in entry.models:
            if model.strip():
                yield AdvisorChoice(f"custom-ep:{entry.slug}", model.strip())


def advisor_accounting(
    signals: ConsoleProviderStreamSignals,
    choice: AdvisorChoice,
    *,
    partial: bool,
) -> str:
    """Keep reported tokens visible even when configured pricing is unavailable."""
    usage = None
    for payload in signals.usage_payloads():
        call = ProviderUsage.from_provider_payload(
            payload, provider=choice.provider, model=choice.model, partial=partial
        )
        if call is not None:
            usage = call if usage is None else usage.plus(call)
    tokens = "Usage unavailable"
    if usage is not None:
        tokens = f"{usage.total_tokens - usage.output:,} input · {usage.output:,} output tokens"
        if usage.partial:
            tokens = "Partial usage · " + tokens
    try:
        from ..LLM_Calls.pricing_catalog import get_pricing_catalog

        catalog = get_pricing_catalog()
        if usage is None:
            if catalog.get_pricing(choice.provider, choice.model) is not None:
                return f"{tokens} · cost unavailable"
        else:
            cost = catalog.cost_for_usage(usage)
            if cost is not None:
                if not isfinite(cost.total) or cost.total < 0:
                    return f"{tokens} · pricing unavailable"
                return f"{tokens} · estimated ${cost.total:.6f}"
    except Exception:  # noqa: BLE001 -- optional pricing must never mask a provider outcome
        return f"{tokens} · pricing unavailable"
    return f"{tokens} · pricing unknown"
