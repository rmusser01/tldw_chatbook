"""TASK-34100.3.3 AC#2/#3: the picker's Moonshot entries against a recorded list.

On 2026-11-13 and again on 2026-12-03, Moonshot's ``GET /v1/models`` listed
six models, and only one of the eleven shipped ``[providers] Moonshot`` seed
ids (``kimi-k3``) was among them. Moonshot is endpoint-authoritative: once an
endpoint snapshot exists, the saved list is dropped from the picker. Before
the first refresh (or when the user declines the refresh consent) there is no
snapshot, so the picker offers the saved list, which on a fresh profile is
the shipped seed. ``kimi-latest`` and ``kimi-thinking-preview`` were offered
that way although Moonshot no longer lists them.

``Tests/fixtures/moonshot_live_models.json`` is the 2026-12-03 body, recorded
with the repo key and scrubbed of the account-scoped permission fields. The
tests below run it through the app's own parser
(``normalize_models_response``) and merge (``merge_saved_and_discovered_models``)
into the real ``resolve_provider_model_options``. When the seed is refreshed
again, re-record the fixture the same day.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tldw_chatbook.config import DEFAULT_CONFIG_FROM_TOML
from tldw_chatbook.LLM_Provider_Catalog.model_discovery_merge import (
    merge_saved_and_discovered_models,
)
from tldw_chatbook.LLM_Provider_Catalog.openai_compatible_model_discovery import (
    fingerprint_endpoint,
    normalize_models_response,
)
from tldw_chatbook.LLM_Provider_Catalog.provider_model_resolution import (
    ConsoleModelProvenance,
    resolve_provider_model_options,
)

_FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "moonshot_live_models.json"

#: The ``[providers] Moonshot`` seed shipped before TASK-34100.3.3.
OLD_SEED = (
    "kimi-k3",
    "kimi-latest",
    "kimi-thinking-preview",
    "moonshot-v1-auto",
    "moonshot-v1-8k",
    "moonshot-v1-32k",
    "moonshot-v1-128k",
    "moonshot-v1-8k-vision-preview",
    "moonshot-v1-32k-vision-preview",
    "moonshot-v1-128k-vision-preview",
    "kimi-k2-0711-preview",
)


def _recorded_body() -> dict:
    return json.loads(_FIXTURE.read_text(encoding="utf-8"))["models_response"]


def _recorded_models():
    return normalize_models_response(
        _recorded_body(),
        provider="Moonshot",
        provider_list_key="Moonshot",
        endpoint_fingerprint=fingerprint_endpoint("https://api.moonshot.ai/v1"),
        now_iso="2026-12-03T19:20:00+00:00",
    )


def _recorded_ids() -> list[str]:
    return [model.model_id for model in _recorded_models()]


class _MoonshotCatalogScope:
    """The catalog collaborator: the real merge of a saved list and a snapshot."""

    def __init__(self, saved: list[str], *, snapshot: bool) -> None:
        self.saved = saved
        self.snapshot = snapshot

    async def merge_saved_and_discovered_models(self, *, mode: str, provider: str):
        return merge_saved_and_discovered_models(
            saved_model_ids=self.saved,
            discovered_models=_recorded_models() if self.snapshot else (),
            provider=provider,
            provider_list_key=provider,
        )

    async def has_discovered_model_snapshot(self, *, mode: str, provider: str) -> bool:
        return self.snapshot


def test_the_recording_lists_six_models_and_carries_no_account_identifier() -> None:
    body = _recorded_body()
    scoped = {
        (field, permission[field])
        for record in body["data"]
        for permission in record.get("permission", [])
        for field in ("organization", "group")
        if field in permission
    }

    assert sorted(_recorded_ids()) == [
        "kimi-k2.6",
        "kimi-k2.7-code",
        "kimi-k2.7-code-highspeed",
        "kimi-k3",
        "kimi-k3.1-pro",
        "kimi-k3.1-pro-highspeed",
    ]
    assert scoped == {("organization", "<redacted>"), ("group", "<redacted>")}


@pytest.mark.asyncio
async def test_without_a_snapshot_the_shipped_seed_offers_only_listed_models() -> None:
    """(a) A fresh profile before its first refresh: the picker offers the
    shipped seed, and every option is a model Moonshot lists."""
    seed = list(DEFAULT_CONFIG_FROM_TOML["providers"]["Moonshot"])
    scope = _MoonshotCatalogScope(seed, snapshot=False)

    options = await resolve_provider_model_options(
        {"Moonshot": seed}, scope, provider="Moonshot"
    )

    offered = [option.model_id for option in options]
    assert offered[0] == "kimi-k3"  # [api_settings.moonshot] model
    assert [model for model in offered if model not in _recorded_ids()] == []
    assert sorted(offered) == sorted(_recorded_ids())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("saved", "sources"),
    [
        # Only kimi-k3 is both saved and listed: it merges as
        # persisted_discovered, the other five as runtime_discovered.
        pytest.param(
            list(OLD_SEED),
            {"kimi-k3": "persisted_discovered"},
            id="old-seed",
        ),
        # The listed ids persisted to settings too (write_to_config), so every
        # one of them merges as persisted_discovered.
        pytest.param(
            [*OLD_SEED, "kimi-k2.6", "kimi-k2.7-code", "kimi-k2.7-code-highspeed",
             "kimi-k3.1-pro", "kimi-k3.1-pro-highspeed"],
            dict.fromkeys(
                ("kimi-k3", "kimi-k2.6", "kimi-k2.7-code", "kimi-k2.7-code-highspeed",
                 "kimi-k3.1-pro", "kimi-k3.1-pro-highspeed"),
                "persisted_discovered",
            ),
            id="old-seed-plus-persisted",
        ),
    ],
)
async def test_with_a_snapshot_an_old_saved_seed_offers_exactly_the_listed_models(
    saved: list[str], sources: dict[str, str]
) -> None:
    """(b) A profile that still saves the OLD seed: once a snapshot exists,
    the saved-only ids (``kimi-latest``, ``kimi-thinking-preview``, the
    ``moonshot-v1-*`` ids) are not offered; the listed models are. A listed
    id that is also saved merges as ``persisted_discovered``; any other
    listed id as ``runtime_discovered`` (review round r1, F2/tev-3: the
    exact source per id, not just a subset of the two)."""
    scope = _MoonshotCatalogScope(saved, snapshot=True)

    options = await resolve_provider_model_options(
        {"Moonshot": saved}, scope, provider="Moonshot"
    )

    offered = [option.model_id for option in options]
    assert sorted(offered) == sorted(_recorded_ids())
    assert "kimi-latest" not in offered and "kimi-thinking-preview" not in offered
    assert {option.model_id: option.source for option in options} == {
        model: sources.get(model, "runtime_discovered") for model in _recorded_ids()
    }
    assert {option.provenance for option in options} == {
        ConsoleModelProvenance.CURRENT_CATALOG
    }
