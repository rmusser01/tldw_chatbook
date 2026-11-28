"""TASK-34100.7 AC#1 and TASK-26837: skipping Model never discards the key.

Review finding model-01 (P0, 2026-10-02). Provider only stages the
connection; on base, Next or Enter on Model with no model chosen returned
skip-safe and wrote nothing, so the key just typed (or the server address
just tested) was thrown away, and the Summary blamed the user with
'✗ Provider — no credentials or saved endpoint'. Now Next asks first
('Choose a model' focused), and the skip saves the staged credential and
endpoint under ``[api_settings.<provider>]`` without touching
``[chat_defaults]``.

A real wizard and the real atomic persistence on the bootstrap profile; only
the provider's model listing (and, where a test presses Test connection, the
probe) is an in-process stand-in returning the real result types.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from textual.widgets import Button, Input, RadioButton, RadioSet

from Tests.Wizards.provider_step_harness import (
    SIZE,
    WizardHost,
    current_step,
    key_input,
    pick_provider,
    resumed_on_provider,
    static_text,
    tracker_states,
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
from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog

pytestmark = pytest.mark.bootstrap_profile

_ENDPOINT = "http://127.0.0.1:9099"
_TYPED_KEY = "sk-proj-" + "q" * 40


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


def _wizard(monkeypatch, provider: str = "llama_cpp"):
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)

    async def no_scan(_config, **_kwargs):
        return ()

    async def discover_models(**_kwargs):
        return _listed(provider, "model-a", "model-b")

    monkeypatch.setattr(local_server_discovery, "discover_local_servers", no_scan)
    wizard = resumed_on_provider()
    wizard.app_instance.llm_provider_catalog_scope_service = SimpleNamespace(
        discover_models=discover_models
    )
    return wizard


def _config() -> dict:
    from tldw_chatbook.config import get_atomic_config_snapshot

    return get_atomic_config_snapshot().values


def _defaults() -> tuple[str, str]:
    defaults = _config().get("chat_defaults", {})
    return str(defaults.get("provider", "")), str(defaults.get("model", ""))


def _provider_table(provider: str) -> dict:
    return dict(_config().get("api_settings", {}).get(provider, {}))


def _rows(wizard) -> list[RadioButton]:
    return list(wizard.query_one("#setup-model-choice", RadioSet).query(RadioButton))


def _dialog(app) -> ConfirmationDialog | None:
    return app.screen if isinstance(app.screen, ConfirmationDialog) else None


async def _to_model_with_a_local_server(pilot, wizard, *, test_connection=False):
    from tldw_chatbook.UI.Screens.settings_endpoint_probe import (
        SettingsEndpointProbeOutcome,
    )

    await wait_for_step(pilot, wizard, STEP_PROVIDER)
    _container, provider = current_step(wizard)
    await pick_provider(pilot, provider, "llama_cpp")
    provider.query_one("#setup-provider-endpoint", Input).value = _ENDPOINT
    await pilot.pause()
    if test_connection:
        provider._probe = AsyncMock(
            return_value=SettingsEndpointProbeOutcome(
                state="reachable", summary="reachable", model_ids=("model-a", "model-b")
            )
        )
        wizard.query_one("#setup-provider-test", Button).press()
        await wait_until(
            pilot,
            lambda: "returned 2 models"
            in static_text(provider, "#setup-provider-probe-status"),
        )
    wizard.query_one("#wizard-next", Button).press()
    await wait_for_step(pilot, wizard, STEP_MODEL)
    await wait_until(pilot, lambda: len(_rows(wizard)) == 2)
    assert not any(row.value for row in _rows(wizard))


async def _ask_and_wait(pilot, app, wizard) -> ConfirmationDialog:
    wizard.query_one("#wizard-next", Button).press()
    await wait_until(pilot, lambda: _dialog(app) is not None)
    dialog = _dialog(app)
    await wait_until(pilot, lambda: dialog._opened_at is not None)
    return dialog


async def _skip(pilot, app, wizard, next_step: str = STEP_VOICE) -> None:
    dialog = await _ask_and_wait(pilot, app, wizard)
    dialog.query_one("#confirm-button", Button).press()
    await wait_for_step(pilot, wizard, next_step)


@pytest.mark.asyncio
async def test_next_with_no_model_asks_first_and_choose_a_model_writes_nothing(
    monkeypatch,
):
    before = _provider_table("llama_cpp"), _defaults()
    wizard = _wizard(monkeypatch)
    app = WizardHost(wizard)
    async with app.run_test(size=SIZE) as pilot:
        await _to_model_with_a_local_server(pilot, wizard)
        dialog = await _ask_and_wait(pilot, app, wizard)

        cancel = dialog.query_one("#cancel-button", Button)
        skip = dialog.query_one("#confirm-button", Button)
        assert (str(cancel.label), str(skip.label)) == (
            "Choose a model",
            "Skip — keep the address, no default model",
        )
        assert app.focused is cancel
        await pilot.press("enter")
        await wait_until(pilot, lambda: _dialog(app) is None)

        assert current_step(wizard)[1].config.id == STEP_MODEL
        await wait_until(
            pilot,
            lambda: app.focused is wizard.query_one("#setup-model-choice", RadioSet),
        )
        assert (_provider_table("llama_cpp"), _defaults()) == before


@pytest.mark.asyncio
@pytest.mark.parametrize("where", ["list", "model ID field"])
async def test_enter_with_no_model_asks_the_same_question(monkeypatch, where):
    wizard = _wizard(monkeypatch)
    app = WizardHost(wizard)
    async with app.run_test(size=SIZE) as pilot:
        await _to_model_with_a_local_server(pilot, wizard)
        target = (
            wizard.query_one("#setup-model-choice", RadioSet)
            if where == "list"
            else wizard.query_one("#setup-model-custom", Input)
        )
        target.focus()
        await pilot.pause()
        await pilot.press("enter")
        await wait_until(pilot, lambda: _dialog(app) is not None)
        assert current_step(wizard)[1].config.id == STEP_MODEL


@pytest.mark.asyncio
async def test_a_skip_after_a_passed_test_saves_the_server_and_names_the_model(
    monkeypatch,
):
    """TASK-26837 AC#1/#2 and TASK-34100.7 AC#1: the tracker, the Summary,
    and 'Review provider setup' after the skip; a later pick still saves."""
    defaults_before = _defaults()
    model_before = _provider_table("llama_cpp").get("model")
    wizard = _wizard(monkeypatch)
    app = WizardHost(wizard)
    async with app.run_test(size=SIZE) as pilot:
        await _to_model_with_a_local_server(pilot, wizard, test_connection=True)
        await _skip(pilot, app, wizard)

        saved = _provider_table("llama_cpp")
        assert saved.get("api_url") == _ENDPOINT
        assert saved.get("model") == model_before
        assert _config()["provider_setup"]["confirmed"]["llama_cpp"] is True
        assert _defaults() == defaults_before
        states = tracker_states(wizard)
        assert (states[STEP_PROVIDER], states[STEP_MODEL]) == ("complete", "attention")

        for step_id in (STEP_PROTECT, STEP_SUMMARY):
            wizard.query_one("#wizard-next", Button).press()
            await wait_for_step(pilot, wizard, step_id)
        await wait_until(
            pilot, lambda: "Default model" in static_text(wizard, "#setup-summary-rows")
        )
        rows = static_text(wizard, "#setup-summary-rows")
        assert "✓ Provider — llama.cpp (connection saved)" in rows, rows
        assert (
            "✗ Default model — not chosen — choose a llama.cpp model to start chatting"
            in rows
        ), rows
        assert "no credentials or saved endpoint" not in rows

        review = wizard.query_one("#setup-exit-chat", Button)
        assert str(review.label) == "Review provider setup"
        review.press()
        await wait_for_step(pilot, wizard, STEP_MODEL)

        await wait_until(pilot, lambda: len(_rows(wizard)) == 2)
        _rows(wizard)[0].value = True
        await pilot.pause()
        wizard.query_one("#wizard-next", Button).press()
        await wait_for_step(pilot, wizard, STEP_VOICE)
        assert _dialog(app) is None
        assert _defaults() == ("llama_cpp", "model-a")


@pytest.mark.asyncio
async def test_a_skipped_model_keeps_the_typed_key_for_the_next_launch(monkeypatch):
    """The OpenAI key typed on Provider is in config.toml after the skip, and
    the default chat provider and model are what they were."""
    from tldw_chatbook.config import load_cli_config_and_ensure_existence

    defaults_before = _defaults()
    wizard = _wizard(monkeypatch, provider="openai")
    app = WizardHost(wizard)
    async with app.run_test(size=SIZE) as pilot:
        await wait_for_step(pilot, wizard, STEP_PROVIDER)
        _container, provider = current_step(wizard)
        await pick_provider(pilot, provider, "openai")
        field = key_input(provider)
        field.focus()
        field.value = _TYPED_KEY
        await pilot.pause()
        wizard.query_one("#wizard-next", Button).press()
        await wait_for_step(pilot, wizard, STEP_MODEL)
        await wait_until(pilot, lambda: len(_rows(wizard)) == 2)
        custom = wizard.query_one("#setup-model-custom", Input)
        custom.value = ""  # a fresh install pre-types the template model
        await pilot.pause()

        dialog = await _ask_and_wait(pilot, app, wizard)
        assert str(dialog.query_one("#confirm-button", Button).label) == (
            "Skip — keep the key, no default model"
        )
        dialog.query_one("#confirm-button", Button).press()
        await wait_for_step(pilot, wizard, STEP_VOICE)

    relaunched = load_cli_config_and_ensure_existence(force_reload=True)
    openai = relaunched["api_settings"]["openai"]
    assert openai.get("api_key") == _TYPED_KEY
    assert openai.get("credential_source") == "stored"
    assert _defaults() == defaults_before


@pytest.mark.asyncio
async def test_review_lands_on_provider_when_no_provider_was_set_up(monkeypatch):
    wizard = _wizard(monkeypatch)
    app = WizardHost(wizard)
    async with app.run_test(size=SIZE) as pilot:
        await wait_for_step(pilot, wizard, STEP_PROVIDER)
        _container, provider = current_step(wizard)
        await pick_provider(pilot, provider, "openai")
        wizard.query_one("#wizard-next", Button).press()  # empty key: a skip
        await wait_for_step(pilot, wizard, STEP_MODEL)
        for step_id in (STEP_VOICE, STEP_PROTECT, STEP_SUMMARY):
            wizard.query_one("#wizard-next", Button).press()
            await wait_for_step(pilot, wizard, step_id)
        assert _dialog(app) is None, "nothing staged: nothing to ask about"
        await wait_until(
            pilot, lambda: "Default model" in static_text(wizard, "#setup-summary-rows")
        )
        wizard.query_one("#setup-exit-chat", Button).press()
        await wait_for_step(pilot, wizard, STEP_PROVIDER)


@pytest.mark.asyncio
async def test_the_model_commit_writes_nothing_the_connection_or_both():
    """TASK-26837 AC#3: each condition of Model's commit, on real config."""
    from tldw_chatbook.UI.Wizards import first_run_setup_state as state
    from tldw_chatbook.UI.Wizards.FirstRunSetupWizard import SetupWizardContainer

    container = SetupWizardContainer(SimpleNamespace(app_config={}))
    model = container.steps[container._step_index_for_id(STEP_MODEL)]
    before = _config()

    # 1. Nothing staged (Provider skipped): nothing is written.
    assert await model.commit() == (True, "")
    assert _config() == before

    # 2. A staged connection and no model: the connection alone.
    assert container.stage_provider_setup(
        state.FirstRunProviderDraft(
            provider="llama_cpp",
            endpoint=_ENDPOINT,
            credential=state.ProviderCredentialDraft("none", "", 1),
        )
    )
    assert await model.commit() == (True, "")
    assert _provider_table("llama_cpp").get("api_url") == _ENDPOINT
    assert _config().get("chat_defaults") == before.get("chat_defaults")
    assert container.provider_credentials_saved is True
    assert container.provider_setup_committed is False

    # 3. A staged connection and a model: the connection and the default.
    assert await container.commit_staged_provider_setup("model-a")
    assert _defaults() == ("llama_cpp", "model-a")
    assert container.provider_setup_committed is True


@pytest.mark.asyncio
async def test_the_skip_label_is_painted_whole_at_80x24(monkeypatch):
    """Live 80x24 capture (g01v6-skip-openai/08): the 60-column dialog cut the
    Skip label to '... no default mod'. The real stylesheet widens it."""
    wizard = _wizard(monkeypatch)
    app = WizardHost(wizard)
    async with app.run_test(size=(80, 24)) as pilot:
        await _to_model_with_a_local_server(pilot, wizard)
        dialog = await _ask_and_wait(pilot, app, wizard)
        await pilot.pause()
        painted = "\n".join(
            strip.text for strip in dialog._compositor.render_strips()
        )
        assert "Skip — keep the address, no default model" in painted, painted
        assert "Choose a model" in painted
