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

import pytest
from textual.widgets import Button, Input, RadioSet

from Tests.Wizards.model_skip_harness import (
    ENDPOINT as _ENDPOINT,
    TYPED_KEY as _TYPED_KEY,
    ask_and_wait as _ask_and_wait,
    config as _config,
    defaults as _defaults,
    dialog as _dialog,
    provider_table as _provider_table,
    rows as _rows,
    skip as _skip,
    skip_wizard as _wizard,
    to_model_with_a_local_server,
)
from Tests.Wizards.provider_step_harness import (
    SIZE,
    WizardHost,
    current_step,
    key_input,
    pick_provider,
    pinned_error,
    static_text,
    tracker_states,
    wait_for_step,
    wait_until,
)
from tldw_chatbook.UI.Screens.settings_endpoint_probe import (
    SettingsEndpointProbeOutcome,
)
from tldw_chatbook.UI.Wizards.first_run_setup_state import (
    STEP_MODEL,
    STEP_PROTECT,
    STEP_PROVIDER,
    STEP_SUMMARY,
    STEP_VOICE,
)

pytestmark = pytest.mark.bootstrap_profile

_PASSED = (
    SettingsEndpointProbeOutcome(
        state="reachable", summary="reachable", model_ids=("model-a", "model-b")
    ),
    "returned 2 models",
)


async def _to_model_with_a_local_server(pilot, wizard, *, test_connection=False):
    await to_model_with_a_local_server(
        pilot, wizard, probe=_PASSED if test_connection else None
    )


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
            "✗ Default model — not chosen — pick a model from llama.cpp to start "
            "chatting" in rows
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


# --- Review round r1 -------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("opener", ["model ID field", "Next button"])
async def test_choose_a_model_lands_on_the_list_wherever_the_confirm_was_opened(
    monkeypatch, opener
):
    """Review r1 F3: the dialog's own focus restore ran after 'Choose a
    model' and put focus back on whatever opened it, so the button never
    reached the list it names (live: the model ID field kept the cursor)."""
    wizard = _wizard(monkeypatch)
    app = WizardHost(wizard)
    async with app.run_test(size=SIZE) as pilot:
        await _to_model_with_a_local_server(pilot, wizard)
        selector = "#setup-model-custom" if opener == "model ID field" else "#wizard-next"
        wizard.query_one(selector).focus()
        await pilot.pause()
        await pilot.press("enter")
        await wait_until(pilot, lambda: _dialog(app) is not None)
        dialog = _dialog(app)
        await wait_until(pilot, lambda: dialog._opened_at is not None)
        dialog.query_one("#cancel-button", Button).press()
        await wait_until(pilot, lambda: _dialog(app) is None)

        radio_set = wizard.query_one("#setup-model-choice", RadioSet)
        await wait_until(pilot, lambda: app.focused is radio_set)
        for _ in range(5):  # and it stays there once every restore has run
            await pilot.pause(0.02)
        assert app.focused is radio_set, app.focused


@pytest.mark.asyncio
async def test_choose_a_model_with_no_list_lands_on_the_model_id_field(monkeypatch):
    """With nothing listed, the model ID field is where a model is chosen."""
    wizard = _wizard(monkeypatch, models=())
    app = WizardHost(wizard)
    async with app.run_test(size=SIZE) as pilot:
        await to_model_with_a_local_server(pilot, wizard, expect_rows=0)
        await wait_until(pilot, lambda: bool(wizard.query("#setup-model-empty")))
        wizard.query_one("#wizard-next").focus()
        await pilot.pause()
        await pilot.press("enter")
        await wait_until(pilot, lambda: _dialog(app) is not None)
        dialog = _dialog(app)
        await wait_until(pilot, lambda: dialog._opened_at is not None)
        dialog.query_one("#cancel-button", Button).press()
        await wait_until(pilot, lambda: _dialog(app) is None)

        field = wizard.query_one("#setup-model-custom", Input)
        await wait_until(pilot, lambda: app.focused is field)
        for _ in range(5):
            await pilot.pause(0.02)
        assert app.focused is field, app.focused


@pytest.mark.asyncio
async def test_a_checkpoint_after_a_skip_resumes_past_provider(monkeypatch):
    """Review r1-02: once the skip saved the connection, nothing is left only
    in memory, so quitting on Voice resumes on Voice, not Provider."""
    from tldw_chatbook.UI.Wizards.first_run_setup_state import read_setup_draft

    wizard = _wizard(monkeypatch)
    app = WizardHost(wizard)
    async with app.run_test(size=SIZE) as pilot:
        await _to_model_with_a_local_server(pilot, wizard)
        await _skip(pilot, app, wizard)
        await wait_until(
            pilot,
            lambda: getattr(read_setup_draft(_config()), "active_step_id", "")
            == STEP_VOICE,
        )
        wizard.query_one("#wizard-next", Button).press()
        await wait_for_step(pilot, wizard, STEP_PROTECT)
        await wait_until(
            pilot,
            lambda: getattr(read_setup_draft(_config()), "active_step_id", "")
            == STEP_PROTECT,
        )


@pytest.mark.asyncio
async def test_a_change_made_elsewhere_after_the_listing_refuses_the_skip_once(
    monkeypatch,
):
    """Review r1 F4: the skip saves against the provider state seen when its
    models were listed. A change another window made since is refused and
    kept; the next Skip re-reads config and saves without undoing it."""
    from tldw_chatbook import config as config_module

    wizard = _wizard(monkeypatch)
    app = WizardHost(wizard)
    async with app.run_test(size=SIZE) as pilot:
        await _to_model_with_a_local_server(pilot, wizard)
        assert config_module.apply_settings_mutation_to_cli_config(
            {"api_settings.llama_cpp": {"model": "changed-elsewhere"}}
        ).fully_applied

        dialog = await _ask_and_wait(pilot, app, wizard)
        dialog.query_one("#confirm-button", Button).press()
        await wait_until(pilot, lambda: bool(pinned_error(wizard)))
        assert "changed in another window" in pinned_error(wizard), pinned_error(wizard)
        assert current_step(wizard)[1].config.id == STEP_MODEL
        assert _provider_table("llama_cpp").get("api_url") != _ENDPOINT
        assert _provider_table("llama_cpp")["model"] == "changed-elsewhere"

        await _skip(pilot, app, wizard)
        saved = _provider_table("llama_cpp")
        assert (saved.get("api_url"), saved.get("model")) == (
            _ENDPOINT,
            "changed-elsewhere",
        )


async def _to_model_with_the_key_as_it_is(pilot, wizard, provider_key: str) -> None:
    """Provider ▸ ``provider_key`` with nothing typed, Next, field cleared."""
    await wait_for_step(pilot, wizard, STEP_PROVIDER)
    _container, provider = current_step(wizard)
    await pick_provider(pilot, provider, provider_key)
    await pilot.pause()
    wizard.query_one("#wizard-next", Button).press()
    await wait_for_step(pilot, wizard, STEP_MODEL)
    await wait_until(pilot, lambda: len(_rows(wizard)) == 2)
    wizard.query_one("#setup-model-custom", Input).value = ""
    await pilot.pause()


@pytest.mark.parametrize(
    ("where", "source", "said"),
    [
        ("typed", "draft", "Skip saves the Anthropic connection you entered and"),
        (
            "saved",
            "stored",
            "Skip saves the Anthropic connection with the key already saved and",
        ),
        (
            "environment",
            "environment",
            "Skip saves the Anthropic connection that reads its key from "
            "ANTHROPIC_API_KEY and",
        ),
        ("no key", "none", "Skip saves the llama.cpp address without a key and"),
    ],
    ids=["typed", "saved", "environment", "no-key"],
)
@pytest.mark.asyncio
async def test_the_skip_confirm_says_where_the_key_it_saves_came_from(
    monkeypatch, where, source, said
):
    """Code review item 4: the confirm said 'saves the <provider> connection
    you entered' when nothing was typed: a re-run keeping the saved key, a
    key read from an environment variable, or a server address found or
    saved before. Each case now says what Skip really keeps."""
    from tldw_chatbook import config as config_module

    provider = "llama_cpp" if where == "no key" else "anthropic"
    if where == "saved":
        assert config_module.apply_settings_mutation_to_cli_config(
            {"api_settings.anthropic": {"api_key": _TYPED_KEY, "credential_source": "stored"}}
        ).fully_applied
    wizard = _wizard(monkeypatch, provider=provider)
    if where == "environment":
        monkeypatch.setenv("ANTHROPIC_API_KEY", _TYPED_KEY)
    app = WizardHost(wizard)
    async with app.run_test(size=SIZE) as pilot:
        if where == "typed":
            from Tests.Wizards.model_skip_harness import to_model_with_a_typed_key

            await to_model_with_a_typed_key(pilot, wizard, provider)
        elif where == "no key":
            await _to_model_with_a_local_server(pilot, wizard)
        else:
            await _to_model_with_the_key_as_it_is(pilot, wizard, provider)
        container, _step = current_step(wizard)
        assert container.staged_provider_draft.credential.source == source

        dialog = await _ask_and_wait(pilot, app, wizard)
        message = str(dialog.message)
        assert said in message, message
        # Re-review item 4: the dialog names a key's source, never the key.
        assert _TYPED_KEY not in message
        if where != "typed":
            assert "you entered" not in message, message


@pytest.mark.asyncio
async def test_a_refused_skip_never_repeats_an_earlier_attempts_reason(monkeypatch):
    """Code review item 3: a skip refused before it could write (here
    config.toml no longer parses, left half-edited in another window) showed
    the reason left over from the attempt before it, 'Your settings changed
    in another window while saving.', because the last save's result was
    reset only once a write began. Each attempt now starts with none, so the
    refusal says what happened this time."""
    from tldw_chatbook import config as config_module

    wizard = _wizard(monkeypatch)
    app = WizardHost(wizard)
    async with app.run_test(size=SIZE) as pilot:
        await _to_model_with_a_local_server(pilot, wizard)
        assert config_module.apply_settings_mutation_to_cli_config(
            {"api_settings.llama_cpp": {"model": "changed-elsewhere"}}
        ).fully_applied
        dialog = await _ask_and_wait(pilot, app, wizard)
        dialog.query_one("#confirm-button", Button).press()
        await wait_until(pilot, lambda: bool(pinned_error(wizard)))
        assert "changed in another window" in pinned_error(wizard), pinned_error(wizard)

        path = config_module.get_cli_config_path()
        saved = path.read_bytes()
        path.write_bytes(saved + b"\n[api_settings.llama_cpp\n")
        container, _step = current_step(wizard)
        lease = container._provider_commit_generation
        dialog = await _ask_and_wait(pilot, app, wizard)
        dialog.query_one("#confirm-button", Button).press()
        # The second attempt has run (its lease was taken) and settled.
        await wait_until(
            pilot,
            lambda: container._provider_commit_generation > lease
            and container._provider_commit_task is None
            and not container._advancing,
        )
        refusal = pinned_error(wizard)
        path.write_bytes(saved)
        assert "changed in another window" not in refusal, refusal
        assert "Couldn't save the llama.cpp connection." in refusal, refusal
        assert current_step(wizard)[1].config.id == STEP_MODEL


@pytest.mark.asyncio
async def test_a_refused_skip_then_a_pick_from_the_list_is_saved(monkeypatch):
    """Review r2-03: a skip refused because another window changed the
    provider dropped the listing's precondition, so a list pick after it had
    none and was refused on every Next with '✗ Connection settings changed.
    Refresh models or re-enter the model ID.', naming a control that does
    not exist. The refusal now installs a freshly read precondition for that
    listing, so the pick saves, without undoing the other window's change."""
    from tldw_chatbook import config as config_module

    wizard = _wizard(monkeypatch)
    app = WizardHost(wizard)
    async with app.run_test(size=SIZE) as pilot:
        await _to_model_with_a_local_server(pilot, wizard)
        assert config_module.apply_settings_mutation_to_cli_config(
            {"api_settings.llama_cpp": {"model": "changed-elsewhere", "temperature": 0.25}}
        ).fully_applied

        dialog = await _ask_and_wait(pilot, app, wizard)
        dialog.query_one("#confirm-button", Button).press()
        await wait_until(pilot, lambda: bool(pinned_error(wizard)))
        assert "changed in another window" in pinned_error(wizard), pinned_error(wizard)

        await wait_until(pilot, lambda: len(_rows(wizard)) == 2)
        _rows(wizard)[1].value = True
        await pilot.pause()
        wizard.query_one("#wizard-next", Button).press()
        await wait_for_step(pilot, wizard, STEP_VOICE)
        assert "Refresh models" not in pinned_error(wizard)

    saved = _provider_table("llama_cpp")
    assert (saved.get("api_url"), saved.get("model"), saved.get("temperature")) == (
        _ENDPOINT,
        "model-b",
        0.25,
    )
    assert _config()["chat_defaults"]["model"] == "model-b"


@pytest.mark.asyncio
async def test_a_pick_with_no_listing_precondition_names_a_control_that_exists(
    monkeypatch,
):
    """Review r2-03: the refusal for a pick with no listing precondition said
    'Refresh models or re-enter the model ID.', and the Model step has no
    'Refresh models' control. It now names the model ID field, and typing
    the ID there saves."""
    wizard = _wizard(monkeypatch)
    app = WizardHost(wizard)
    async with app.run_test(size=SIZE) as pilot:
        await _to_model_with_a_local_server(pilot, wizard)
        container, _step = current_step(wizard)
        container._first_run_provider_config_preconditions = {}
        _rows(wizard)[0].value = True
        await pilot.pause()
        wizard.query_one("#wizard-next", Button).press()
        await wait_until(pilot, lambda: bool(pinned_error(wizard)))
        refusal = pinned_error(wizard)
        assert "Refresh models" not in refusal, refusal
        assert "Enter the model ID below, then press Next." in refusal, refusal

        wizard.query_one("#setup-model-custom", Input).value = "model-a"
        await pilot.pause()
        wizard.query_one("#wizard-next", Button).press()
        await wait_for_step(pilot, wizard, STEP_VOICE)

    assert _config()["chat_defaults"]["model"] == "model-a"


@pytest.mark.asyncio
async def test_a_claude_subscription_skip_keeps_the_sign_in_and_writes_nothing(
    monkeypatch,
):
    """Review r1-01: a Claude sign-in with no endpoint gives a skip nothing
    to write. The empty mutation was refused ('Couldn't save the Anthropic
    connection. Go Back to Provider...'), which no Provider edit can fix,
    so the user was stuck on Model exactly where its list cannot load."""
    from tldw_chatbook import config as config_module
    from tldw_chatbook.LLM_Calls import anthropic_subscription as subscription
    from tldw_chatbook.UI.Wizards import first_run_model_skip as model_skip
    from tldw_chatbook.UI.Wizards import first_run_setup_state as state
    from tldw_chatbook.UI.Wizards.FirstRunSetupWizard import SetupWizardContainer

    monkeypatch.setattr(
        subscription, "subscription_credential_status", lambda **_kwargs: "ready"
    )
    assert config_module.apply_settings_mutation_to_cli_config(
        {"api_settings.anthropic": {"auth_source": "claude_subscription"}}
    ).fully_applied
    container = SetupWizardContainer(SimpleNamespace(app_config={}))
    model = container.steps[container._step_index_for_id(STEP_MODEL)]
    assert container.stage_provider_setup(
        state.FirstRunProviderDraft(
            provider="anthropic",
            endpoint="",
            credential=state.ProviderCredentialDraft("none", "", 1),
        )
    )
    ask = model_skip.skip_confirmation(model)
    assert ask is not None
    assert ask.confirm_label == "Skip — keep the sign-in, no default model"
    before = _config()

    assert await model.commit() == (True, "")
    assert _config() == before
    assert container.provider_credentials_saved is True
    assert container.provider_setup_committed is False


@pytest.mark.asyncio
async def test_a_skip_with_no_way_to_save_is_refused_not_passed():
    """Review r1-04: a wizard without the connection save (a bare test
    double) used to pass a skip that saved nothing."""
    from tldw_chatbook.UI.Wizards import first_run_model_skip as model_skip
    from tldw_chatbook.UI.Wizards import first_run_setup_state as state

    staged = SimpleNamespace(
        staged_provider_draft=state.FirstRunProviderDraft(
            "llama_cpp", _ENDPOINT, state.ProviderCredentialDraft("none", "", 0)
        )
    )
    assert await model_skip.commit_without_model(staged) == (
        False,
        "Return to Provider and review the connection.",
    )
    nothing = SimpleNamespace(staged_provider_draft=None)
    assert await model_skip.commit_without_model(nothing) == (True, "")
