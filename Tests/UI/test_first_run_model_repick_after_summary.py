"""TASK-34100.2.5: a model picked after going Back from the Summary is saved.

Pick model A on the Model step, continue to the Summary, go Back to Model and
pick model B: B must be the model the Summary names and the one saved as the
chat default. On base the second save was refused as ``identity_changed``
('Connection settings changed. Models were refreshed; ...'), the step stayed
on Model and the saved default stayed A.

A real wizard and the real atomic persistence on the bootstrap profile; only
the provider's model listing is an in-process stand-in returning the same
``ModelDiscoveryResult`` the real catalog service returns.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from textual.widgets import Button, Input, RadioButton, RadioSet

from Tests.Wizards.provider_step_harness import (
    SIZE,
    WizardHost,
    current_step,
    pick_provider,
    pinned_error,
    resumed_on_provider,
    static_text,
    wait_for_step,
    wait_until,
)
from tldw_chatbook.Chat import local_server_discovery
from tldw_chatbook.LLM_Provider_Catalog.model_discovery_contracts import (
    DiscoveredModel,
    ModelDiscoveryResult,
)
from tldw_chatbook.UI.Wizards.first_run_setup_state import (
    STEP_MODEL,
    STEP_PROTECT,
    STEP_PROVIDER,
    STEP_SUMMARY,
    STEP_VOICE,
)

pytestmark = pytest.mark.bootstrap_profile

_ENDPOINT = "http://127.0.0.1:9099"


def _listed(provider: str, *model_ids: str) -> ModelDiscoveryResult:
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


def _wizard(monkeypatch):
    async def no_scan(_config, **_kwargs):
        return ()

    async def discover_models(**_kwargs):
        return _listed("llama_cpp", "model-a", "model-b")

    monkeypatch.setattr(local_server_discovery, "discover_local_servers", no_scan)
    wizard = resumed_on_provider()
    wizard.app_instance.llm_provider_catalog_scope_service = SimpleNamespace(
        discover_models=discover_models
    )
    return wizard


def _saved_defaults() -> tuple[str, str]:
    from tldw_chatbook.config import get_atomic_config_snapshot

    defaults = get_atomic_config_snapshot().values.get("chat_defaults", {})
    return str(defaults.get("provider", "")), str(defaults.get("model", ""))


def _model_row(wizard, model_id: str) -> RadioButton | None:
    return next(
        (
            button
            for button in wizard.query_one("#setup-model-choice", RadioSet).query(
                RadioButton
            )
            if getattr(button, "_model_id", "") == model_id
        ),
        None,
    )


async def _pick(pilot, wizard, model_id: str) -> None:
    await wait_until(pilot, lambda: _model_row(wizard, model_id) is not None)
    _model_row(wizard, model_id).value = True
    await pilot.pause()


async def _next_through(pilot, wizard, *step_ids: str) -> None:
    for step_id in step_ids:
        wizard.query_one("#wizard-next", Button).press()
        await wait_for_step(pilot, wizard, step_id)


async def _back_through(pilot, wizard, *step_ids: str) -> None:
    for step_id in step_ids:
        wizard.query_one("#wizard-back", Button).press()
        await wait_for_step(pilot, wizard, step_id)


async def _summary_rows(pilot, wizard, wanted: str) -> str:
    await wait_until(
        pilot, lambda: wanted in static_text(wizard, "#setup-summary-rows")
    )
    return static_text(wizard, "#setup-summary-rows")


@pytest.mark.asyncio
async def test_a_model_picked_after_back_from_the_summary_is_the_one_saved(
    monkeypatch,
):
    """AC#1 and AC#2: pick A, Summary, Back, pick B, Finish; B is saved."""
    wizard = _wizard(monkeypatch)
    app = WizardHost(wizard)
    async with app.run_test(size=SIZE) as pilot:
        await wait_for_step(pilot, wizard, STEP_PROVIDER)
        _container, provider = current_step(wizard)
        await pick_provider(pilot, provider, "llama_cpp")
        provider.query_one("#setup-provider-endpoint", Input).value = _ENDPOINT
        await pilot.pause()
        await _next_through(pilot, wizard, STEP_MODEL)

        await _pick(pilot, wizard, "model-a")
        await _next_through(pilot, wizard, STEP_VOICE, STEP_PROTECT, STEP_SUMMARY)
        assert _saved_defaults() == ("llama_cpp", "model-a")
        assert "Default model — model-a" in await _summary_rows(
            pilot, wizard, "Default model"
        )

        await _back_through(pilot, wizard, STEP_PROTECT, STEP_VOICE, STEP_MODEL)
        # AC#1, first half: the staged model is the pressed row on re-entry.
        await wait_until(pilot, lambda: _model_row(wizard, "model-a") is not None)
        assert _model_row(wizard, "model-a").value is True
        await _pick(pilot, wizard, "model-b")
        wizard.query_one("#wizard-next", Button).press()
        await wait_until(
            pilot,
            lambda: current_step(wizard)[1].config.id == STEP_VOICE
            or bool(pinned_error(wizard)),
        )
        assert pinned_error(wizard) == ""
        await wait_for_step(pilot, wizard, STEP_VOICE)
        await _next_through(pilot, wizard, STEP_PROTECT, STEP_SUMMARY)
        rows = await _summary_rows(pilot, wizard, "Default model — model-b")
        assert "model-a" not in rows

        wizard.query_one("#setup-exit-home", Button).press()
        await wait_until(pilot, lambda: bool(app.wizard_results))
        assert _saved_defaults() == ("llama_cpp", "model-b")


@pytest.mark.asyncio
async def test_an_outside_change_after_the_wizards_save_still_refuses_the_repick(
    monkeypatch,
):
    """The fix trusts only the wizard's own write: a change another window
    made to this provider after it still refuses B and keeps the change."""
    from tldw_chatbook import config as config_module

    wizard = _wizard(monkeypatch)
    app = WizardHost(wizard)
    async with app.run_test(size=SIZE) as pilot:
        await wait_for_step(pilot, wizard, STEP_PROVIDER)
        _container, provider = current_step(wizard)
        await pick_provider(pilot, provider, "llama_cpp")
        provider.query_one("#setup-provider-endpoint", Input).value = _ENDPOINT
        await pilot.pause()
        await _next_through(pilot, wizard, STEP_MODEL)
        await _pick(pilot, wizard, "model-a")
        await _next_through(pilot, wizard, STEP_VOICE)
        assert _saved_defaults() == ("llama_cpp", "model-a")

        # Another window renames this provider's remembered model.
        assert config_module.apply_settings_mutation_to_cli_config(
            {"api_settings.llama_cpp": {"model": "changed-elsewhere"}}
        ).fully_applied
        await _back_through(pilot, wizard, STEP_MODEL)
        await _pick(pilot, wizard, "model-b")
        wizard.query_one("#wizard-next", Button).press()
        await wait_until(pilot, lambda: bool(pinned_error(wizard)))
        assert current_step(wizard)[1].config.id == STEP_MODEL
        assert _saved_defaults() == ("llama_cpp", "model-a")
        saved = config_module.get_atomic_config_snapshot().values["api_settings"]
        assert saved["llama_cpp"]["model"] == "changed-elsewhere"


def test_the_baseline_stands_in_only_for_an_older_view_of_the_same_connection():
    """Review r1 F5: the config the wizard's own save produced replaces a
    precondition only when that precondition is from before the save, for the
    same connection and the same stage. A newer view, another connection or
    a re-stage keeps its own precondition, so a change made elsewhere is
    still compared against what the user actually saw."""
    from dataclasses import replace

    from tldw_chatbook import config as config_module
    from tldw_chatbook.Chat.provider_setup_persistence import (
        capture_provider_setup_precondition,
    )
    from tldw_chatbook.UI.Wizards import first_run_setup_state as state
    from tldw_chatbook.UI.Wizards.FirstRunSetupWizard import SetupWizardContainer

    container = SetupWizardContainer(SimpleNamespace(app_config={}))
    draft = state.FirstRunProviderDraft(
        "llama_cpp", _ENDPOINT, state.ProviderCredentialDraft("none", "", 0)
    )
    assert container.stage_provider_setup(draft)
    key = state.build_first_run_model_discovery_key(draft)
    other_key = state.build_first_run_model_discovery_key(
        replace(draft, endpoint="http://127.0.0.1:9100")
    )
    assert other_key != key
    values = {"api_settings": {"llama_cpp": {"api_url": _ENDPOINT}}}

    def seen_at(generation: int):
        return capture_provider_setup_precondition(
            config_module.AtomicConfigSnapshot(generation, values), provider="llama_cpp"
        )

    observed, older, newer = seen_at(10), seen_at(7), seen_at(11)
    stage = container._provider_stage_generation
    container._provider_config_baseline = (stage, key, observed)

    assert container._baseline_precondition(key, older) is observed
    assert container._baseline_precondition(key, newer) is newer
    assert container._baseline_precondition(other_key, older) is older
    assert container._baseline_precondition(key, None) is None
    container._provider_config_baseline = (stage - 1, key, observed)  # a re-stage
    assert container._baseline_precondition(key, older) is older
