"""TASK-34100.5 AC#5: a timed-out first reply does not snap back to Ready.

A first reply that never started (a first-token ``StreamStallError`` with no
definite outcome inside TASK-34100.3.2's grace window) said so in the turn,
but the header, Settings and the model switcher went straight back to
'Ready': the send-outcome ledger kept only a 401 and a 404. It now keeps a
'no reply' outcome per provider and model, read as 'Not ready · no reply' on
every surface. Like the 401/404 outcomes it explains the last failure and
never refuses the next send; a reply, or a save of that provider's settings,
clears it.
"""

from __future__ import annotations

import asyncio

import pytest

from tldw_chatbook.Chat import console_session_settings as session_settings
from tldw_chatbook.Chat.console_session_settings import (
    CONSOLE_SEND_OUTCOMES,
    MODEL_LEVEL_BLOCKERS,
    SEND_OUTCOME_BLOCKERS,
    ConsoleSessionSettings,
    build_console_settings_readiness,
    model_level_not_ready_words,
    model_readiness_words,
    readiness_words,
)

KEY = "sk-test-first-reply-timeout"
OPENAI = {"api_settings": {"openai": {"api_key": KEY}}}
WORD = "Not ready · no reply"


@pytest.fixture(autouse=True)
def _fresh_ledger():
    CONSOLE_SEND_OUTCOMES.clear()
    yield
    CONSOLE_SEND_OUTCOMES.clear()


def _readiness(provider="openai", model="gpt-4o", config=OPENAI):
    return build_console_settings_readiness(
        ConsoleSessionSettings(provider=provider, model=model),
        app_config=config,
        environ={},
    )


# --- the ledger ----------------------------------------------------------------


def test_a_timed_out_first_reply_is_kept_per_provider_and_model() -> None:
    CONSOLE_SEND_OUTCOMES.record_no_reply("openai", "gpt-4o")

    assert CONSOLE_SEND_OUTCOMES.outcome_for("openai", "gpt-4o", KEY) == "no_reply"
    # The key does not scope it: a slow model is slow whatever key reaches it.
    assert CONSOLE_SEND_OUTCOMES.outcome_for("openai", "gpt-4o", None) == "no_reply"
    assert CONSOLE_SEND_OUTCOMES.outcome_for("openai", "gpt-4o-mini", KEY) is None
    assert CONSOLE_SEND_OUTCOMES.outcome_for("anthropic", "gpt-4o", KEY) is None


def test_a_reply_clears_it() -> None:
    CONSOLE_SEND_OUTCOMES.record_no_reply("openai", "gpt-4o")

    CONSOLE_SEND_OUTCOMES.record_success("openai", "gpt-4o", KEY)

    assert CONSOLE_SEND_OUTCOMES.outcome_for("openai", "gpt-4o", KEY) is None


@pytest.mark.parametrize("status", [429, 500, 503, 400, 403])
def test_a_later_definite_answer_replaces_it(status: int) -> None:
    """The provider answered (even with a refusal): 'no reply' no longer
    explains the last failure, so the header stops saying it."""
    CONSOLE_SEND_OUTCOMES.record_no_reply("openai", "gpt-4o")

    CONSOLE_SEND_OUTCOMES.record_status("openai", "gpt-4o", KEY, status)

    assert CONSOLE_SEND_OUTCOMES.outcome_for("openai", "gpt-4o", KEY) is None


def test_a_later_404_reads_as_the_404() -> None:
    CONSOLE_SEND_OUTCOMES.record_no_reply("openai", "gpt-4o")

    CONSOLE_SEND_OUTCOMES.record_status("openai", "gpt-4o", KEY, 404)

    assert CONSOLE_SEND_OUTCOMES.outcome_for("openai", "gpt-4o", KEY) == "not_found"


def test_clear_forgets_it() -> None:
    """``Tests/conftest.py`` clears the ledger after every test."""
    CONSOLE_SEND_OUTCOMES.record_no_reply("openai", "gpt-4o")

    CONSOLE_SEND_OUTCOMES.clear()

    assert CONSOLE_SEND_OUTCOMES.outcome_for("openai", "gpt-4o", KEY) is None


def test_saving_this_providers_settings_clears_it(monkeypatch) -> None:
    import tldw_chatbook.config as config_module

    def publish(published: dict) -> None:
        generation = config_module.get_runtime_config_generation() + 1
        monkeypatch.setattr(
            config_module, "get_runtime_config_generation", lambda: generation
        )
        monkeypatch.setattr(config_module, "settings", published)

    publish({"api_settings": {"openai": {"api_key": KEY, "model": "gpt-4o"}}})
    CONSOLE_SEND_OUTCOMES.record_no_reply("openai", "gpt-4o")
    assert _readiness().blocker == "no_reply_on_send"

    publish(
        {
            "api_settings": {
                "openai": {"api_key": KEY, "model": "gpt-4o", "timeout": 600}
            }
        }
    )

    assert _readiness().operability == "ready_to_send"


# --- every surface reads one word -----------------------------------------------


def test_readiness_reads_not_ready_no_reply_and_names_the_fix() -> None:
    CONSOLE_SEND_OUTCOMES.record_no_reply("openai", "gpt-4o")

    timed_out = _readiness()

    assert timed_out.blocker == "no_reply_on_send"
    assert timed_out.operability == "not_ready"
    assert readiness_words(timed_out) == WORD
    # Not the connection check's "timed out".
    assert "timed out" not in WORD
    detail = timed_out.detail
    assert "gpt-4o" in detail
    assert "first_token_timeout_seconds" in detail
    assert "404" not in detail and "could not find" not in detail
    # Only that model: another model of the same provider is Ready.
    assert _readiness(model="gpt-4o-mini").operability == "ready_to_send"


def test_it_explains_the_last_failure_and_never_refuses_the_next_send() -> None:
    from tldw_chatbook.Chat.console_display_state import console_setup_blocker

    CONSOLE_SEND_OUTCOMES.record_no_reply("openai", "gpt-4o")
    timed_out = _readiness()

    assert "no_reply_on_send" in SEND_OUTCOME_BLOCKERS
    assert timed_out.refuses_turn is False
    assert not console_setup_blocker(timed_out).text


def test_the_switcher_judges_the_timed_out_model_on_its_own_row() -> None:
    CONSOLE_SEND_OUTCOMES.record_no_reply("openai", "gpt-4o")
    provider = _readiness()

    assert "no_reply_on_send" in MODEL_LEVEL_BLOCKERS
    assert model_level_not_ready_words("openai", "gpt-4o", None) == WORD
    assert model_readiness_words(provider, "gpt-4o", provider="openai") == WORD
    assert model_readiness_words(provider, "gpt-4o-mini", provider="openai") == (
        "Ready · not tested"
    )


def test_settings_verdict_reads_the_same_word() -> None:
    from tldw_chatbook.Chat.console_session_settings import verdict_readiness_words
    from tldw_chatbook.Chat.provider_test_evidence import ProviderReadinessSnapshot

    CONSOLE_SEND_OUTCOMES.record_no_reply("openai", "gpt-4o")
    snapshot = ProviderReadinessSnapshot(
        configuration="configured", endpoint="reachable", model="confirmed"
    )

    assert verdict_readiness_words(snapshot, provider="openai", model="gpt-4o") == WORD


def test_the_settings_summary_calls_it_a_model_problem() -> None:
    from tldw_chatbook.Widgets.Console.console_settings_summary import (
        build_console_readiness_presentation,
    )

    CONSOLE_SEND_OUTCOMES.record_no_reply("openai", "gpt-4o")

    presentation = build_console_readiness_presentation(_readiness())

    assert presentation.primary_label == WORD
    assert presentation.detail.startswith("Model not ready: ")
    assert "Provider setup needed" not in presentation.detail


def test_the_empty_chat_explains_it_without_locking_the_composer() -> None:
    from tldw_chatbook.Chat.console_onboarding_state import (
        build_console_setup_card_state,
        console_setup_is_blocking,
    )

    CONSOLE_SEND_OUTCOMES.record_no_reply("openai", "gpt-4o")
    readiness = _readiness()

    card = build_console_setup_card_state(
        readiness=readiness,
        provider_label=readiness.provider_display_name,
        has_model=True,
        first_send_completed=False,
        has_messages=False,
        guidance_dismissed=False,
    )

    assert card.mode == "ready_line"
    assert card.body_copy.startswith(WORD)
    assert console_setup_is_blocking(
        readiness=readiness, has_model=True, first_send_completed=False
    ) is False


def test_the_reason_fits_the_switcher_column() -> None:
    reason = session_settings._NOT_READY_REASONS["no_reply_on_send"]
    assert len(f"Not ready · {reason}") <= 28


# --- what records it: the first-token stall after the grace window --------------


def _bridge_run(tmp_path, monkeypatch, gateway, **over):
    from Tests.Chat.test_console_agent_bridge import _bridge_with_gateway, _run
    from tldw_chatbook.Chat import console_agent_bridge as bridge_mod
    from tldw_chatbook.Chat import stream_stall_watchdog as watchdog

    watchdog._SESSION_TRACKERS.clear()
    monkeypatch.delenv("TLDW_FIRST_TOKEN_TIMEOUT_SECONDS", raising=False)
    monkeypatch.setattr(bridge_mod, "_stall_timeout_seconds", lambda: 0.2)
    monkeypatch.setattr(watchdog, "FIRST_TOKEN_OUTCOME_GRACE_SECONDS", 0.3, raising=False)
    monkeypatch.setattr(
        "tldw_chatbook.config.get_cli_setting",
        lambda _section, _key, default=None: default,
    )
    from Tests.Chat.test_console_agent_bridge import _test_resolution

    bridge, _db, store, session, assistant_id = _bridge_with_gateway(tmp_path, gateway)
    outcome = _run(
        bridge,
        store,
        session,
        assistant_id,
        resolution=_test_resolution(provider="anthropic", execution_key="anthropic"),
        **over,
    )
    watchdog._SESSION_TRACKERS.clear()
    return outcome


class _SilentGateway:
    async def stream_chat(self, resolution, messages, tools=None, **kwargs):
        await asyncio.sleep(30)
        yield "never"  # pragma: no cover


class _MidStreamStallGateway:
    async def stream_chat(self, resolution, messages, tools=None, **kwargs):
        yield "The answer"
        await asyncio.sleep(30)
        yield "never"  # pragma: no cover


@pytest.mark.bootstrap_profile
def test_a_first_token_stall_records_no_reply_for_that_calls_model(
    tmp_path, monkeypatch
) -> None:
    """Recorded with the call's own provider and model (the run's override
    model here, not the session resolution's empty one)."""
    _bridge_run(tmp_path, monkeypatch, _SilentGateway(), model="claude-test-model")

    assert CONSOLE_SEND_OUTCOMES.outcome_for(
        "anthropic", "claude-test-model", None
    ) == "no_reply"


@pytest.mark.bootstrap_profile
def test_a_mid_stream_stall_records_nothing(tmp_path, monkeypatch) -> None:
    _bridge_run(
        tmp_path, monkeypatch, _MidStreamStallGateway(), model="claude-test-model"
    )

    assert CONSOLE_SEND_OUTCOMES.outcome_for(
        "anthropic", "claude-test-model", None
    ) is None
