"""Shared Pilot helpers for the first-run Model-skip tests (TASK-34100.7 AC#1).

A real wizard on the bootstrap profile with the real atomic persistence; only
the provider's model listing (and, where a test presses Test connection, the
probe) is an in-process stand-in returning the real result types.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

from textual.widgets import Button, Input, RadioButton, RadioSet

from Tests.Wizards.provider_step_harness import (
    current_step,
    key_input,
    pick_provider,
    resumed_on_provider,
    static_text,
    wait_for_step,
    wait_until,
)
from tldw_chatbook.Chat import local_server_discovery
from tldw_chatbook.LLM_Provider_Catalog.model_discovery_contracts import (
    DiscoveredModel,
    ModelDiscoveryError,
    ModelDiscoveryResult,
)
from tldw_chatbook.UI.Wizards.first_run_setup_state import (
    STEP_MODEL,
    STEP_PROVIDER,
    STEP_VOICE,
)
from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog

ENDPOINT = "http://127.0.0.1:9099"
TYPED_KEY = "sk-proj-" + "q" * 40


def listed(provider: str, *model_ids: str) -> ModelDiscoveryResult:
    """The catalog service's result for a listing that returned ``model_ids``."""
    return ModelDiscoveryResult(
        provider=provider,
        provider_list_key=provider,
        endpoint_fingerprint=None,
        status="success",
        models=tuple(
            DiscoveredModel(
                provider=provider,
                provider_list_key=provider,
                model_id=model_id,
                display_name=model_id,
                source="runtime_discovery",
                endpoint_fingerprint="",
                discovered_at="2026-11-28T00:00:00Z",
            )
            for model_id in model_ids
        ),
    )


def refused(provider: str) -> ModelDiscoveryResult:
    """The catalog service's result for a server that refused the connection."""
    return ModelDiscoveryResult(
        provider=provider,
        provider_list_key=provider,
        endpoint_fingerprint=None,
        status="error",
        error=ModelDiscoveryError(
            kind="request_failed",
            message="connection refused",
            recovery_hint="start the server",
            category="connection_refused",
        ),
    )


def skip_wizard(
    monkeypatch,
    provider: str = "llama_cpp",
    models=("model-a", "model-b"),
    *,
    result: ModelDiscoveryResult | None = None,
):
    """A wizard resumed onto Provider whose listing returns ``models``
    (or ``result``)."""
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)

    async def no_scan(_config, **_kwargs):
        return ()

    async def discover_models(**_kwargs):
        return result if result is not None else listed(provider, *models)

    monkeypatch.setattr(local_server_discovery, "discover_local_servers", no_scan)
    wizard = resumed_on_provider()
    wizard.app_instance.llm_provider_catalog_scope_service = SimpleNamespace(
        discover_models=discover_models
    )
    return wizard


def config() -> dict:
    from tldw_chatbook.config import get_atomic_config_snapshot

    return get_atomic_config_snapshot().values


def defaults() -> tuple[str, str]:
    values = config().get("chat_defaults", {})
    return str(values.get("provider", "")), str(values.get("model", ""))


def provider_table(provider: str) -> dict:
    return dict(config().get("api_settings", {}).get(provider, {}))


def rows(wizard) -> list[RadioButton]:
    return list(wizard.query_one("#setup-model-choice", RadioSet).query(RadioButton))


def dialog(app) -> ConfirmationDialog | None:
    return app.screen if isinstance(app.screen, ConfirmationDialog) else None


async def to_model_with_a_local_server(
    pilot, wizard, *, probe=None, expect_rows: int = 2
) -> None:
    """Provider ▸ llama.cpp at ``ENDPOINT`` (optionally Test connection), Next."""
    await wait_for_step(pilot, wizard, STEP_PROVIDER)
    _container, provider = current_step(wizard)
    await pick_provider(pilot, provider, "llama_cpp")
    provider.query_one("#setup-provider-endpoint", Input).value = ENDPOINT
    await pilot.pause()
    if probe is not None:
        outcome, shown = probe
        provider._probe = AsyncMock(return_value=outcome)
        wizard.query_one("#setup-provider-test", Button).press()
        await wait_until(
            pilot,
            lambda: shown in static_text(provider, "#setup-provider-probe-status"),
        )
    wizard.query_one("#wizard-next", Button).press()
    await wait_for_step(pilot, wizard, STEP_MODEL)
    await wait_until(pilot, lambda: len(rows(wizard)) == expect_rows)
    assert not any(row.value for row in rows(wizard))


async def to_model_with_a_typed_key(pilot, wizard, provider_key: str) -> None:
    """Provider ▸ ``provider_key`` with ``TYPED_KEY`` typed, Next, field cleared."""
    await wait_for_step(pilot, wizard, STEP_PROVIDER)
    _container, provider = current_step(wizard)
    await pick_provider(pilot, provider, provider_key)
    field = key_input(provider)
    field.focus()
    field.value = TYPED_KEY
    await pilot.pause()
    wizard.query_one("#wizard-next", Button).press()
    await wait_for_step(pilot, wizard, STEP_MODEL)
    await wait_until(pilot, lambda: len(rows(wizard)) == 2)
    custom = wizard.query_one("#setup-model-custom", Input)
    custom.value = ""  # a fresh install pre-types the template model (AC#3)
    await pilot.pause()


async def ask_and_wait(pilot, app, wizard) -> ConfirmationDialog:
    """Press Next on Model and wait for the skip confirm to paint."""
    wizard.query_one("#wizard-next", Button).press()
    await wait_until(pilot, lambda: dialog(app) is not None)
    shown = dialog(app)
    await wait_until(pilot, lambda: shown._opened_at is not None)
    return shown


async def skip(pilot, app, wizard, next_step: str = STEP_VOICE) -> None:
    """Answer the skip confirm with Skip and wait for ``next_step``."""
    shown = await ask_and_wait(pilot, app, wizard)
    shown.query_one("#confirm-button", Button).press()
    await wait_for_step(pilot, wizard, next_step)
