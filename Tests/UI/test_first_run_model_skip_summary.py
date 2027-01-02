"""TASK-34100.7 AC#1 (review round r1): the Summary after a Model skip.

The skip leaves ``[chat_defaults]`` alone, and the Summary's Provider and
Default model rows are read from it. Live review (g01v6-vr1-skip-anthropic):
skipping Model for Anthropic on a fresh profile, whose shipped default is
OpenAI · gpt-5.6-terra, painted '✓ Provider — OpenAI' and '✓ Default model —
gpt-5.6-terra' and offered Start chatting, because Anthropic's new key made
the Provider row ✓ while it is labelled with the default's provider. Console
then opened on 'OpenAI: Not ready · no key'. The rows now stay only when the
default's provider is the one just saved, and then say the model was not a
choice; otherwise they name the saved connection and the missing model.

A real wizard and the real atomic persistence on the bootstrap profile; only
the provider's model listing (and the Test connection probe) is an
in-process stand-in returning the real result types.
"""

from __future__ import annotations

import pytest
from textual.widgets import Button

from Tests.Wizards.model_skip_harness import (
    TYPED_KEY,
    ask_and_wait,
    defaults,
    provider_table,
    refused,
    skip_wizard,
    to_model_with_a_local_server,
    to_model_with_a_typed_key,
)
from Tests.Wizards.provider_step_harness import (
    SIZE,
    WizardHost,
    static_text,
    wait_for_step,
    wait_until,
)
from tldw_chatbook.Chat.provider_catalog import provider_display_name
from tldw_chatbook.Chat.provider_setup_persistence import canonical_provider_key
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

#: A saved OpenAI key for the default's provider (synthetic, never sent).
_OPENAI_KEY = "sk-proj-" + "o" * 40


async def _to_summary(pilot, wizard) -> str:
    for step_id in (STEP_PROTECT, STEP_SUMMARY):
        wizard.query_one("#wizard-next", Button).press()
        await wait_for_step(pilot, wizard, step_id)
    await wait_until(
        pilot, lambda: "Default model" in static_text(wizard, "#setup-summary-rows")
    )
    return static_text(wizard, "#setup-summary-rows")


def _named(default: tuple[str, str]) -> str:
    return f"({provider_display_name(default[0])} · {default[1]})"


@pytest.mark.asyncio
async def test_a_skip_for_a_provider_other_than_the_default_names_it_and_the_missing_model(
    monkeypatch,
):
    """Review r1 F1 (blocker): never '✓ Provider — OpenAI' for an Anthropic skip."""
    before = defaults()
    assert canonical_provider_key(before[0]) == "openai", "the shipped default"
    wizard = skip_wizard(monkeypatch, provider="anthropic")
    app = WizardHost(wizard)
    async with app.run_test(size=SIZE) as pilot:
        await to_model_with_a_typed_key(pilot, wizard, "anthropic")
        shown = await ask_and_wait(pilot, app, wizard)
        # Review r1-05: the confirm names the default the skip leaves in place.
        assert _named(before) in str(shown.message), shown.message
        shown.query_one("#confirm-button", Button).press()
        await wait_for_step(pilot, wizard, STEP_VOICE)

        rows = await _to_summary(pilot, wizard)
        assert "✓ Provider — Anthropic (connection saved)" in rows, rows
        assert (
            "✗ Default model — not chosen — pick a model from Anthropic to start "
            "chatting" in rows
        ), rows
        assert "✓ Provider — OpenAI" not in rows
        review = wizard.query_one("#setup-exit-chat", Button)
        assert str(review.label) == "Review provider setup"
        review.press()
        await wait_for_step(pilot, wizard, STEP_MODEL)

    assert provider_table("anthropic").get("api_key") == TYPED_KEY
    assert defaults() == before


@pytest.mark.asyncio
async def test_a_skip_beside_a_default_that_can_chat_keeps_that_default(monkeypatch):
    """Review r2-01 (Major): the rows follow whether the default can chat,
    not which provider it is. With a saved, keyed OpenAI · gpt-5.6-terra
    default, an Anthropic skip read '✗ Default model — not chosen — pick a
    model from Anthropic to start chatting' and offered Review provider setup,
    while Console would chat on OpenAI (base showed ✓/✓ and Start chatting)."""
    from tldw_chatbook import config as config_module

    before = defaults()
    assert canonical_provider_key(before[0]) == "openai", "the shipped default"
    assert config_module.apply_settings_mutation_to_cli_config(
        {"api_settings.openai": {"api_key": _OPENAI_KEY, "credential_source": "stored"}}
    ).fully_applied
    wizard = skip_wizard(monkeypatch, provider="anthropic")
    app = WizardHost(wizard)
    async with app.run_test(size=SIZE) as pilot:
        await to_model_with_a_typed_key(pilot, wizard, "anthropic")
        shown = await ask_and_wait(pilot, app, wizard)
        assert _named(before) in str(shown.message), shown.message
        shown.query_one("#confirm-button", Button).press()
        await wait_for_step(pilot, wizard, STEP_VOICE)

        rows = await _to_summary(pilot, wizard)
        assert f"✓ Provider — {provider_display_name(before[0])}" in rows, rows
        assert (
            f"✓ Default model — {provider_display_name(before[0])} · {before[1]} "
            "(unchanged; Anthropic saved with no model)" in rows
        ), rows
        assert "not chosen" not in rows and "connection saved" not in rows, rows
        assert str(wizard.query_one("#setup-exit-chat", Button).label) == (
            "Start chatting"
        )

    assert provider_table("anthropic").get("api_key") == TYPED_KEY
    assert provider_table("openai").get("api_key") == _OPENAI_KEY
    assert defaults() == before


@pytest.mark.asyncio
async def test_a_skip_on_the_defaults_provider_keeps_that_default_and_says_it_was_not_chosen(
    monkeypatch,
):
    """Review r1-05 / F5 / F6: OpenAI is the shipped default's provider, so
    its saved default can chat once the key is saved; the rows stay, but the
    Default model row says it was already the default, not a pick."""
    before = defaults()
    wizard = skip_wizard(monkeypatch, provider="openai")
    app = WizardHost(wizard)
    async with app.run_test(size=SIZE) as pilot:
        await to_model_with_a_typed_key(pilot, wizard, "openai")
        shown = await ask_and_wait(pilot, app, wizard)
        assert _named(before) in str(shown.message), shown.message
        shown.query_one("#confirm-button", Button).press()
        await wait_for_step(pilot, wizard, STEP_VOICE)

        rows = await _to_summary(pilot, wizard)
        assert f"✓ Provider — {provider_display_name(before[0])}" in rows, rows
        assert (
            f"✓ Default model — {before[1]} (already the default; you skipped "
            "choosing one)" in rows
        ), rows
        assert "connection saved" not in rows and "not chosen" not in rows
        assert str(wizard.query_one("#setup-exit-chat", Button).label) == (
            "Start chatting"
        )

    assert defaults() == before


@pytest.mark.asyncio
async def test_review_after_a_failed_check_and_a_skip_opens_provider(monkeypatch):
    """Review r1 F7: with the connection check failed, the Summary keeps the
    failure and 'Review provider setup' opens Provider, where it is fixed.

    Live (g01v6-r1-skip-server-down/07): the row read '✗ Provider — no
    credentials or saved endpoint', the copy AC#1 removes, although the skip
    had saved the address; the failure overlay only rewrote a ✓ row."""
    failed = (
        SettingsEndpointProbeOutcome(
            state="unreachable",
            category="connection_refused",
            summary="unreachable: connection refused",
        ),
        "✗",
    )
    wizard = skip_wizard(monkeypatch, result=refused("llama_cpp"))
    app = WizardHost(wizard)
    async with app.run_test(size=SIZE) as pilot:
        await to_model_with_a_local_server(pilot, wizard, probe=failed, expect_rows=0)
        await wait_until(
            pilot, lambda: bool(wizard.query("#setup-model-connection-failed"))
        )
        shown = await ask_and_wait(pilot, app, wizard)
        # Review r2-04: the body names what the check found.
        assert (
            "Its last check failed: the server couldn't be reached when models "
            "were checked. Skip saves it anyway." in str(shown.message)
        ), shown.message
        shown.query_one("#confirm-button", Button).press()
        await wait_for_step(pilot, wizard, STEP_VOICE)

        rows = await _to_summary(pilot, wizard)
        assert (
            "✗ Provider — llama.cpp — saved, but the server couldn't be reached "
            "when models were checked" in rows
        ), rows
        assert (
            "✗ Default model — not chosen — pick a model from llama.cpp to start "
            "chatting" in rows
        ), rows
        assert "no credentials or saved endpoint" not in rows
        review = wizard.query_one("#setup-exit-chat", Button)
        assert str(review.label) == "Review provider setup"
        review.press()
        await wait_for_step(pilot, wizard, STEP_PROVIDER)



@pytest.mark.parametrize(
    ("message", "reason", "said"),
    [
        (
            "OpenAI rejected this key.",
            "",
            "OpenAI rejected this key when models were listed; Skip saves it anyway.",
        ),
        (
            "OpenAI rejected this key: Incorrect API key provided.",
            "Incorrect API key provided",
            "OpenAI rejected this key: Incorrect API key provided. Skip saves it anyway.",
        ),
    ],
    ids=["no reason", "provider's reason"],
)
@pytest.mark.asyncio
async def test_the_skip_confirm_says_the_provider_rejected_the_key(
    monkeypatch, message, reason, said
):
    """Review r2-04: the skip confirm is asked before the probe-failure gate
    and confirming it skips that gate, so after a 401 the user never saw
    '<provider> rejected this API key ... Continue anyway?'; the skip body
    said only 'Its last check failed, so it may not work yet.' and Skip saved
    a key the provider had already rejected. It now says so, in the
    provider's own words when it gave a reason."""
    from tldw_chatbook.LLM_Provider_Catalog.model_discovery_contracts import (
        ModelDiscoveryError,
        ModelDiscoveryResult,
    )
    from tldw_chatbook.UI.Wizards.first_run_setup_state import PROVIDER_PROBE_AUTH
    from Tests.Wizards.provider_step_harness import current_step, key_input, pick_provider

    rejected = ModelDiscoveryResult(
        provider="openai",
        provider_list_key="openai",
        endpoint_fingerprint=None,
        status="error",
        error=ModelDiscoveryError(
            kind="missing_credentials",
            message=message,
            recovery_hint="Check the API key configured for this provider.",
            category="unauthorized",
            provider_reason=reason,
        ),
    )
    wizard = skip_wizard(monkeypatch, provider="openai", result=rejected)
    app = WizardHost(wizard)
    async with app.run_test(size=SIZE) as pilot:
        await wait_for_step(pilot, wizard, STEP_PROVIDER)
        _container, provider = current_step(wizard)
        await pick_provider(pilot, provider, "openai")
        field = key_input(provider)
        field.focus()
        field.value = TYPED_KEY
        await pilot.pause()
        wizard.query_one("#wizard-next", Button).press()
        await wait_for_step(pilot, wizard, STEP_MODEL)
        _container, model = current_step(wizard)
        await wait_until(pilot, lambda: model.current_probe_failure() == PROVIDER_PROBE_AUTH)
        wizard.query_one("#setup-model-custom").value = ""
        await pilot.pause()

        shown = await ask_and_wait(pilot, app, wizard)
        assert said in str(shown.message), shown.message
        assert "Its last check failed, so it may not work yet." not in str(shown.message)


@pytest.mark.parametrize(
    ("provider", "key_verified", "row"),
    [
        ("nvidia", False, "– Provider — NVIDIA NIM (connection saved; key not checked)"),
        ("openrouter", False, "– Provider — OpenRouter (connection saved; key not checked)"),
        ("openrouter", True, "✓ Provider — OpenRouter (connection saved)"),
    ],
    ids=["nvidia-no-key-check", "openrouter-unverified", "openrouter-verified"],
)
@pytest.mark.asyncio
async def test_a_skip_never_ticks_a_key_nothing_checked(
    monkeypatch, provider, key_verified, row
):
    """Code review item 1 (TASK-34100.2 AC#3 contract): a key nothing could
    check (NVIDIA NIM, Novita) reads '– Provider — … (key not checked)', and
    OpenRouter reads ✓ only when its key check really passed. After a skip
    the row read '✓ Provider — NVIDIA NIM (connection saved)': the mark took
    the row's detail for a provider key, and 'NVIDIA NIM (connection saved)'
    is not one. The primary action is read before the mark, as for any
    provider, so it still offers Review provider setup into Model."""
    from dataclasses import replace

    from Tests.Wizards.model_skip_harness import listed

    for name in ("NVIDIA_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    result = replace(listed(provider, "model-a", "model-b"), key_verified=key_verified)
    wizard = skip_wizard(monkeypatch, provider=provider, result=result)
    app = WizardHost(wizard)
    async with app.run_test(size=SIZE) as pilot:
        await to_model_with_a_typed_key(pilot, wizard, provider)
        shown = await ask_and_wait(pilot, app, wizard)
        shown.query_one("#confirm-button", Button).press()
        await wait_for_step(pilot, wizard, STEP_VOICE)

        rows = await _to_summary(pilot, wizard)
        assert row in rows.splitlines(), rows
        review = wizard.query_one("#setup-exit-chat", Button)
        assert str(review.label) == "Review provider setup"
        assert review.tooltip == "Return to Model and choose a default model."
        review.press()
        await wait_for_step(pilot, wizard, STEP_MODEL)

    assert provider_table(provider).get("api_key") == TYPED_KEY


@pytest.mark.parametrize(
    ("provider", "keyed_default"),
    [("anthropic", False), ("nvidia", True)],
    ids=["keyless-default", "keyed-default"],
)
@pytest.mark.asyncio
async def test_a_key_removed_after_the_skip_is_not_ticked_as_saved(
    monkeypatch, provider, keyed_default
):
    """Code review item 2: the skip's '✓ Provider — Anthropic (connection
    saved)' came from wizard memory (the staged draft, or a resumed run's
    checkpoint), never from config. With the saved key removed after the
    skip (another window, or between quit and resume), the Summary still
    ticked it; with the key gone the config's own row stands.

    Re-review item 1: beside a default that can chat, the Default model row
    still said '<default> (unchanged; NVIDIA NIM saved with no model)' after
    NIM's key was removed. It says '(unchanged)' alone then."""
    from tldw_chatbook import config as config_module

    for name in ("NVIDIA_API_KEY",):
        monkeypatch.delenv(name, raising=False)
    before = defaults()
    if keyed_default:
        assert config_module.apply_settings_mutation_to_cli_config(
            {"api_settings.openai": {"api_key": _OPENAI_KEY, "credential_source": "stored"}}
        ).fully_applied
    wizard = skip_wizard(monkeypatch, provider=provider)
    app = WizardHost(wizard)
    async with app.run_test(size=SIZE) as pilot:
        await to_model_with_a_typed_key(pilot, wizard, provider)
        shown = await ask_and_wait(pilot, app, wizard)
        shown.query_one("#confirm-button", Button).press()
        await wait_for_step(pilot, wizard, STEP_VOICE)
        assert provider_table(provider).get("api_key") == TYPED_KEY
        assert config_module.apply_settings_mutation_to_cli_config(
            {}, delete_keys={f"api_settings.{provider}": ("api_key",)}
        ).fully_applied
        assert "api_key" not in provider_table(provider)

        rows = await _to_summary(pilot, wizard)
        assert "connection saved" not in rows, rows
        assert "saved with no model" not in rows, rows
        review = wizard.query_one("#setup-exit-chat", Button)
        if keyed_default:
            assert f"✓ Provider — {provider_display_name(before[0])}" in rows.splitlines(), rows
            assert (
                f"✓ Default model — {provider_display_name(before[0])} · {before[1]} "
                "(unchanged)" in rows.splitlines()
            ), rows
            assert str(review.label) == "Start chatting"
        else:
            assert "✗ Provider — no credentials or saved endpoint" in rows.splitlines(), rows
            assert str(review.label) == "Review provider setup"
            review.press()
            await wait_for_step(pilot, wizard, STEP_PROVIDER)

    assert defaults() == before


@pytest.mark.asyncio
async def test_a_resumed_sign_in_skip_reads_saved_while_its_status_is_pending(
    monkeypatch,
):
    """Re-review item 2: code review item 2 decided "saved" by readiness,
    which reads a Claude sign-in's status from a background snapshot. In a
    freshly started app that snapshot is "pending" until its first read
    finishes, and the Summary never repaints when it does, so a resumed
    sign-in skip painted '✗ Provider — no credentials or saved endpoint',
    the wording AC#1 removed. "Saved" now asks whether config holds the
    credential (a key, its environment variable, or the sign-in), which needs
    no read of the token. The sign-in's store is an in-process stand-in: a
    cold snapshot over a read that has not finished."""
    import threading
    from types import SimpleNamespace

    from tldw_chatbook import config as config_module
    from tldw_chatbook.Chat import local_server_discovery
    from tldw_chatbook.LLM_Calls import anthropic_subscription as subscription
    from tldw_chatbook.UI.Wizards.first_run_setup_state import (
        SETUP_DRAFT_VERSION,
        STEP_WELCOME,
        TRACK_QUICK,
        SetupDraft,
    )
    from tldw_chatbook.UI.Wizards.FirstRunSetupWizard import FirstRunSetupWizard
    from Tests.Wizards.model_skip_harness import listed
    from Tests.Wizards.provider_step_harness import app_instance

    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    release = threading.Event()
    readers: list[str] = []

    def slow_read(*_args, **_kwargs):
        readers.append(threading.current_thread().name)
        release.wait(30)
        return None

    monkeypatch.setattr(
        subscription,
        "_SUBSCRIPTION_READINESS_CACHE",
        subscription._SubscriptionReadinessCache(),
    )
    monkeypatch.setattr(subscription, "read_claude_code_credential", slow_read)

    async def no_scan(_config, **_kwargs):
        return ()

    async def discover_models(**_kwargs):
        return listed("anthropic", "claude-a", "claude-b")

    monkeypatch.setattr(local_server_discovery, "discover_local_servers", no_scan)
    before = defaults()
    assert config_module.apply_settings_mutation_to_cli_config(
        {"api_settings.anthropic": {"auth_source": "claude_subscription"}}
    ).fully_applied
    draft = SetupDraft(
        version=SETUP_DRAFT_VERSION,
        track=TRACK_QUICK,
        active_step_id=STEP_VOICE,
        values={
            STEP_WELCOME: {"track": TRACK_QUICK},
            "provider": {"provider_key": "anthropic", "provider_value": "anthropic"},
            "model": {"model_id": ""},
        },
    )
    wizard = FirstRunSetupWizard(app_instance(), resume_draft=draft)
    wizard.app_instance.llm_provider_catalog_scope_service = SimpleNamespace(
        discover_models=discover_models
    )
    app = WizardHost(wizard)
    try:
        async with app.run_test(size=SIZE) as pilot:
            await wait_for_step(pilot, wizard, STEP_VOICE)
            rows = await _to_summary(pilot, wizard)
            assert subscription.subscription_credential_status(background=True) == (
                "pending"
            )
            assert "✓ Provider — Anthropic (connection saved)" in rows.splitlines(), rows
            assert "no credentials or saved endpoint" not in rows, rows
            assert (
                "✗ Default model — not chosen — pick a model from Anthropic to start "
                "chatting" in rows.splitlines()
            ), rows
    finally:
        release.set()
    # Only the background snapshot read it; nothing on the loop waited on it.
    assert set(readers) <= {"claude-credential-readiness"}, readers
    assert defaults() == before


@pytest.mark.asyncio
async def test_a_resumed_summary_after_a_skip_still_names_the_saved_connection(
    monkeypatch,
):
    """Review r1-02 moved the checkpoint past Provider once a skip saved the
    connection, so quitting on Voice resumes on Voice. A resumed wizard has
    no staged draft in memory; the Summary read config alone and painted the
    false '✓ Provider — OpenAI' again for an Anthropic skip. The checkpoint's
    own values (a provider chosen, Model left empty) now carry the skip.

    Review r2-02 (AC#1 amendment, 2026-11-28): Review on a resumed run opens
    Provider, not Model. The staged connection is not kept across restarts
    (keys never reach the checkpoint), so a Model visit there has nothing a
    pick could save; Provider re-reads the saved key and its Next reaches
    Model. The test presses Review and Next and asserts where each lands."""
    from types import SimpleNamespace

    from tldw_chatbook import config as config_module
    from tldw_chatbook.Chat import local_server_discovery
    from tldw_chatbook.UI.Wizards.first_run_setup_state import (
        SETUP_DRAFT_VERSION,
        STEP_WELCOME,
        TRACK_QUICK,
        SetupDraft,
    )
    from tldw_chatbook.UI.Wizards.FirstRunSetupWizard import FirstRunSetupWizard
    from Tests.Wizards.model_skip_harness import listed, rows as model_rows
    from Tests.Wizards.provider_step_harness import app_instance

    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)

    async def no_scan(_config, **_kwargs):
        return ()

    async def discover_models(**_kwargs):
        return listed("anthropic", "claude-a", "claude-b")

    monkeypatch.setattr(local_server_discovery, "discover_local_servers", no_scan)
    before = defaults()
    assert config_module.apply_settings_mutation_to_cli_config(
        {"api_settings.anthropic": {"api_key": TYPED_KEY, "credential_source": "stored"}}
    ).fully_applied
    draft = SetupDraft(
        version=SETUP_DRAFT_VERSION,
        track=TRACK_QUICK,
        active_step_id=STEP_VOICE,
        values={
            STEP_WELCOME: {"track": TRACK_QUICK},
            "provider": {"provider_key": "anthropic", "provider_value": "anthropic"},
            "model": {"model_id": ""},
        },
    )
    wizard = FirstRunSetupWizard(app_instance(), resume_draft=draft)
    wizard.app_instance.llm_provider_catalog_scope_service = SimpleNamespace(
        discover_models=discover_models
    )
    app = WizardHost(wizard)
    async with app.run_test(size=SIZE) as pilot:
        await wait_for_step(pilot, wizard, STEP_VOICE)
        rows = await _to_summary(pilot, wizard)
        assert "✓ Provider — Anthropic (connection saved)" in rows, rows
        assert "✓ Provider — OpenAI" not in rows
        review = wizard.query_one("#setup-exit-chat", Button)
        assert str(review.label) == "Review provider setup"
        review.press()
        await wait_for_step(pilot, wizard, STEP_PROVIDER)
        wizard.query_one("#wizard-next", Button).press()
        await wait_for_step(pilot, wizard, STEP_MODEL)
        await wait_until(pilot, lambda: len(model_rows(wizard)) == 2)
    assert defaults() == before
