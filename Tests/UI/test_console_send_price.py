"""Tests for the pure Console next-send pricing tooltip builder."""

from __future__ import annotations

from Tests.UI.console_controller_stubs import context_spend_for_test

import asyncio
from dataclasses import replace
from pathlib import Path

import pytest

# The harness mounts the real ChatScreen/config chain; per-test env redirect
# trips the config-participant admission (sibling strip suites' opt-in).
pytestmark = pytest.mark.bootstrap_profile
from textual.app import App, ComposeResult
from textual.widgets import Button

from Tests.UI.app_factory import attach_chachanotes_db
from Tests.UI.test_console_cost_chip_screen import (
    _AnthropicWaitingGateway,
    _configure_anthropic_ready_console,
    _settle_successful_full,
)
from Tests.UI.test_console_native_chat_flow import _build_console_send_test_app
from Tests.UI.test_destination_shells import (
    _build_test_app,
    _wait_for_selector,
    _wait_for_visible_text,
)
from Tests.UI.test_product_maturity_gate1_core_loop_screen_adaptation import (
    ConsoleHarness,
)
from tldw_chatbook.Chat.attachment_core import PendingAttachment
from tldw_chatbook.Chat.citation_evidence_models import (
    EvidenceBundle,
    EvidenceReference,
)
from tldw_chatbook.Chat.console_chat_models import (
    ConsoleMessageRole,
    ConsoleNextSendHistoryProjection,
)
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
from tldw_chatbook.Chat.console_live_work import ConsoleLiveWorkLaunch
from tldw_chatbook.Chat.console_session_settings import ConsoleSessionSettings
from tldw_chatbook.LLM_Calls.pricing_catalog import ModelPricing
from tldw_chatbook.UI.Console_Modules.send_price import (
    ConsoleNextSendPrice,
    ConsoleSendPriceController,
    build_next_send_price,
)
from tldw_chatbook.Widgets.Console.console_status_chips import ConsoleStatusChips
from tldw_chatbook.Widgets.Console.console_composer_bar import (
    BASE_ACTIONS_WIDTH,
    ConsoleComposerBar,
    send_button_width_for,
)


KNOWN_PRICING = ModelPricing(
    input_per_mtok=3.0,
    output_per_mtok=20.4,
    cache_read_per_mtok=None,
    cache_write_per_mtok=None,
    as_of="2026-08-01",
)
ZERO_PRICING = ModelPricing(
    input_per_mtok=0.0,
    output_per_mtok=0.0,
    cache_read_per_mtok=None,
    cache_write_per_mtok=None,
    as_of="2026-08-01",
)


class _Catalog:
    def __init__(self, pricing=KNOWN_PRICING):
        self.pricing = pricing

    def get_pricing(self, provider, model):
        return self.pricing


class _PriceComposerApp(App[None]):
    CSS_PATH = str(Path(__file__).resolve().parents[2] / "tldw_chatbook/css/tldw_cli_modular.tcss")

    def __init__(self, tooltip_provider=None):
        super().__init__()
        self.tooltip_provider = tooltip_provider
        #: Stands in for the screen's send gate (TASK-33620.15.22).
        self.attachment_staged = False

    def compose(self) -> ComposeResult:
        yield ConsoleComposerBar(
            id="console-native-composer",
            send_price_tooltip_provider=self.tooltip_provider,
            sendable_attachment_provider=lambda: self.attachment_staged,
        )


def _controller_fixture(*, rows=(("system", "system"), ("user", "history"))):
    store = ConsoleChatStore()
    session = store.create_session(ephemeral=True)
    state = {
        "settings": ConsoleSessionSettings(
            provider="anthropic", model="model-a", max_tokens=64
        ),
        "projection": ConsoleNextSendHistoryProjection(rows=tuple(rows)),
        "launch": None,
    }
    counter_calls = []

    def counter(messages, model, provider):
        counter_calls.append((messages, model, provider))
        return 123

    controller = ConsoleSendPriceController(
        settings_accessor=lambda: state["settings"],
        chat_store_accessor=lambda: store,
        provider_history_accessor=lambda _session_id: state["projection"],
        pending_launch_accessor=lambda: state["launch"],
        pricing_catalog_accessor=lambda: _Catalog(),
        token_counter=counter,
    )
    return controller, store, session, state, counter_calls


def _staged_launch(text="staged evidence"):
    bundle = EvidenceBundle(
        bundle_id="bundle",
        query="question",
        references=(
            EvidenceReference(
                evidence_id="S1",
                source_id="source",
                source_type="note",
                title="Source",
                snippet=text,
                authority_label="local",
                source_owner="local",
            ),
        ),
    )
    return ConsoleLiveWorkLaunch.from_values(
        source="Library Search/RAG",
        title="Evidence",
        payload={"evidence_bundle": bundle.to_payload()},
    )


@pytest.mark.asyncio
async def test_composer_price_affordance_tracks_send_queue_attachment_and_width():
    calls = []

    def tooltip_provider(draft):
        calls.append(draft)
        return f"Next request: up to ~$0.01\nDraft: {draft or '(attachment only)'}"

    app = _PriceComposerApp(tooltip_provider)
    async with app.run_test(size=(100, 24)) as pilot:
        composer = app.query_one(ConsoleComposerBar)
        send_button = composer.query_one("#console-send-message", Button)
        actions = composer.query_one("#console-composer-actions")

        initial_region = send_button.region
        assert send_button.label.plain == "Send"
        assert send_button.styles.width.value == send_button_width_for("Send")
        assert send_button.tooltip == "Type a message to send."
        assert calls == []

        composer.load_draft("priced draft")
        # TASK-23018: the affordance (label + width) is decided without ever
        # deriving the price; the derivation waits for the pointer.
        assert send_button.label.plain == "Send | $"
        assert calls == []
        assert send_button.tooltip == ConsoleComposerBar.SEND_READY_TOOLTIP

        assert send_button.region == initial_region
        assert await pilot.hover("#console-send-message")
        assert send_button.tooltip == (
            "Next request: up to ~$0.01\nDraft: priced draft"
        )
        assert calls == ["priced draft"]
        assert send_button.styles.width.value == send_button_width_for("Send | $")
        assert actions.styles.width.value == BASE_ACTIONS_WIDTH + send_button_width_for("Send | $") - 6

        composer._sync_current_action_state()
        composer._sync_current_action_state()
        assert send_button.label.plain == "Send | $"
        assert composer._send_label == "Send"

        composer.sync_action_state(
            has_draft=True,
            run_active=True,
            can_save_chatbook=False,
            send_blocked=False,
            send_label="Queue",
        )
        assert send_button.label.plain == "Queue | $"
        assert send_button.styles.width.value == send_button_width_for("Queue | $")
        assert composer._send_label == "Queue"

        composer.clear_draft()
        composer.sync_action_state(
            has_draft=False,
            run_active=False,
            can_save_chatbook=False,
            send_blocked=False,
            send_label="Send",
        )
        # TASK-33620.15.22: the label alone is presentation, not payload.
        composer.set_pending_attachment_label("photo.png · 5 B")
        composer._sync_current_action_state()
        assert send_button.label.plain == "Send"
        assert send_button.disabled is True
        app.attachment_staged = True
        composer._sync_current_action_state()
        await pilot.pause()
        assert send_button.label.plain == "Send | $"
        assert send_button.tooltip == (
            "Next request: up to ~$0.01\nDraft: (attachment only)"
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("setup_reason", "wake_turn_active", "expected_tooltip"),
    [
        (
            "Choose a model in Console Settings before sending.",
            False,
            "Choose a model in Console Settings before sending.",
        ),
        (
            "",
            True,
            "A background sub-agent result is being delivered. Wait for it to finish.",
        ),
        ("", False, "Wait for the active Console run to finish before sending."),
    ],
)
async def test_composer_blocker_tooltip_and_unsuffixed_label_win_over_price(
    setup_reason,
    wake_turn_active,
    expected_tooltip,
):
    calls = []

    def tooltip_provider(draft):
        calls.append(draft)
        return "Next request: up to ~$0.01"

    app = _PriceComposerApp(tooltip_provider)
    async with app.run_test(size=(100, 24)) as pilot:
        composer = app.query_one(ConsoleComposerBar)
        send_button = composer.query_one("#console-send-message", Button)
        composer.load_draft("sendable")
        calls_before_block = len(calls)

        composer.sync_action_state(
            has_draft=True,
            run_active=True,
            can_save_chatbook=False,
            send_blocked=True,
            setup_blocked_reason=setup_reason,
            send_label="Queue",
            wake_turn_active=wake_turn_active,
        )

        assert send_button.disabled is True
        assert send_button.label.plain == "Queue"
        assert send_button.styles.width.value == send_button_width_for("Queue")
        assert send_button.tooltip == expected_tooltip
        assert calls_before_block == len(calls)

        # TASK-23018: pricing is now hover-triggered, so the blocked copy has
        # to survive the pointer moving around Send too. Note that hovering
        # the blocked Send itself is INERT by construction -- Textual does
        # not deliver `Enter` to a disabled widget (verified: `mouse_over`
        # becomes the button, no handler runs) -- so the load-bearing
        # gesture here is the pointer landing on a SIBLING, which does post
        # a bubbling `Enter` to the composer.
        await pilot.hover("#console-send-message")
        assert send_button.tooltip == expected_tooltip
        await pilot.hover("#console-dictation")
        assert send_button.tooltip == expected_tooltip
        assert calls_before_block == len(calls)


@pytest.mark.asyncio
async def test_composer_without_price_provider_keeps_existing_send_behavior():
    app = _PriceComposerApp()
    async with app.run_test(size=(100, 24)):
        composer = app.query_one(ConsoleComposerBar)
        send_button = composer.query_one("#console-send-message", Button)

        composer.load_draft("ordinary draft")

        assert send_button.label.plain == "Send"
        assert send_button.styles.width.value == send_button_width_for("Send")
        assert send_button.tooltip == "Send the active Console session draft."


@pytest.mark.asyncio
async def test_composer_price_provider_failure_never_blocks_send():
    def broken_provider(_draft):
        raise RuntimeError("pricing unavailable")

    app = _PriceComposerApp(broken_provider)
    async with app.run_test(size=(100, 24)) as pilot:
        composer = app.query_one(ConsoleComposerBar)
        send_button = composer.query_one("#console-send-message", Button)

        composer.load_draft("still sendable")

        assert send_button.disabled is False
        assert send_button.label.plain == "Send | $"

        await pilot.hover("#console-send-message")
        assert send_button.disabled is False
        assert send_button.tooltip == "Next request: cost unavailable"


def test_console_send_price_controller_counts_canonical_draft_and_staged_context_once():
    controller, _store, _session, state, calls = _controller_fixture()
    state["launch"] = _staged_launch()

    result = controller.presentation_for_draft("  live draft  ")

    assert result is not None
    assert calls == [
        (
            [
                {"role": "system", "content": "system"},
                {"role": "user", "content": "history"},
                {"role": "user", "content": "  live draft  "},
                {"role": "user", "content": "[S1] NOTES — Source\nstaged evidence"},
            ],
            "model-a",
            "anthropic",
        )
    ]
    assert controller.tooltip_for_draft("  live draft  ") == result.tooltip
    assert len(calls) == 1


@pytest.mark.parametrize(
    "change", ["draft", "provider", "model", "system", "history", "staged"]
)
def test_console_send_price_controller_cache_reuses_and_recomputes_full_signature(
    change,
):
    controller, _store, _session, state, calls = _controller_fixture()
    controller.presentation_for_draft("draft")
    controller.presentation_for_draft("draft")
    assert len(calls) == 1

    draft = "draft"
    if change == "draft":
        draft = "changed draft"
    elif change == "provider":
        state["settings"] = replace(state["settings"], provider="openai")
    elif change == "model":
        state["settings"] = replace(state["settings"], model="model-b")
    elif change == "system":
        state["projection"] = ConsoleNextSendHistoryProjection(
            rows=(("system", "changed system"), ("user", "history"))
        )
    elif change == "history":
        state["projection"] = ConsoleNextSendHistoryProjection(
            rows=(("system", "system"), ("user", "changed history"))
        )
    else:
        state["launch"] = _staged_launch("changed staged")

    controller.presentation_for_draft(draft)
    assert len(calls) == 2


def test_console_send_price_controller_attachment_refresh_does_not_retokenize():
    controller, store, session, _state, calls = _controller_fixture()
    first = controller.presentation_for_draft("draft")
    store.add_pending_attachment(
        session.id,
        PendingAttachment(
            file_path="/tmp/a.png",
            display_name="a.png",
            file_type="image",
            insert_mode="attachment",
            data=b"image",
            mime_type="image/png",
            original_size=5,
            processed_size=5,
        ),
    )
    second = controller.presentation_for_draft("draft")

    assert len(calls) == 1
    assert first is not None and "Attachments:" not in first.tooltip
    assert second is not None and "Attachments: 1" in second.tooltip


def test_console_send_price_controller_reply_limit_refreshes_without_retokenizing():
    controller, _store, _session, state, calls = _controller_fixture()
    first = controller.presentation_for_draft("draft")
    state["settings"] = replace(state["settings"], max_tokens=128)

    second = controller.presentation_for_draft("draft")

    assert len(calls) == 1
    assert first is not None and "Reply: up to 64 tokens" in first.tooltip
    assert second is not None and "Reply: up to 128 tokens" in second.tooltip


def test_console_send_price_controller_session_change_recomputes_cache_slot():
    controller, store, _session, _state, calls = _controller_fixture()
    controller.presentation_for_draft("draft")
    second_session = store.create_session(ephemeral=True)

    controller.presentation_for_draft("draft")

    assert store.active_session_id == second_session.id
    assert len(calls) == 2


def test_console_send_price_controller_attachment_only_and_blank_empty_behavior():
    controller, store, session, _state, calls = _controller_fixture(rows=())
    assert controller.presentation_for_draft("   ") is None
    store.add_pending_attachment(
        session.id,
        PendingAttachment(
            file_path="/tmp/a.png",
            display_name="a.png",
            file_type="image",
            insert_mode="attachment",
            data=b"image",
            mime_type="image/png",
            original_size=5,
            processed_size=5,
        ),
    )

    result = controller.presentation_for_draft("   ")

    assert result is not None and "Attachments: 1" in result.tooltip
    assert calls[-1][0] == []


def test_console_send_price_controller_historical_media_stays_out_of_token_rows():
    controller, _store, _session, state, calls = _controller_fixture()
    state["projection"] = ConsoleNextSendHistoryProjection(
        rows=(("user", "image question"),), historical_media_count=2
    )

    result = controller.presentation_for_draft("draft")
    state["projection"] = replace(state["projection"], historical_media_count=3)
    refreshed = controller.presentation_for_draft("draft")

    assert result is not None and "Media context: 2 items" in result.tooltip
    assert refreshed is not None and "Media context: 3 items" in refreshed.tooltip
    assert len(calls) == 1
    assert all("media" not in str(row).lower() for row in calls[-1][0])


def test_console_send_price_controller_validates_draft_before_token_estimation():
    controller, _store, _session, _state, calls = _controller_fixture()

    result = controller.presentation_for_draft("<script>alert(1)</script>")

    assert result == ConsoleNextSendPrice("Next request: cost unavailable")
    assert calls == []


def test_console_send_price_controller_estimates_the_sanitized_send_draft():
    controller, _store, _session, _state, calls = _controller_fixture()

    controller.presentation_for_draft("hello\x00world")

    assert calls[-1][0][-1] == {"role": "user", "content": "helloworld"}


def test_console_send_price_controller_counter_failure_keeps_detailed_unavailable_copy():
    controller, store, _session, state, _calls = _controller_fixture()
    controller = ConsoleSendPriceController(
        settings_accessor=lambda: state["settings"],
        chat_store_accessor=lambda: store,
        provider_history_accessor=lambda _session_id: state["projection"],
        pending_launch_accessor=lambda: None,
        pricing_catalog_accessor=lambda: _Catalog(),
        token_counter=lambda *_args: (_ for _ in ()).throw(RuntimeError("boom")),
    )

    result = controller.presentation_for_draft("draft")

    assert result is not None
    assert "Input: token estimate unavailable" in result.tooltip
    assert "Reply: up to 64 tokens" in result.tooltip
    assert "anthropic · model-a · rates as of" in result.tooltip


def test_console_send_price_controller_missing_store_and_broader_failures_degrade_safely():
    settings = ConsoleSessionSettings(provider="anthropic", model="model-a")
    missing = ConsoleSendPriceController(
        settings_accessor=lambda: settings,
        chat_store_accessor=lambda: None,
        provider_history_accessor=lambda _session_id: (
            ConsoleNextSendHistoryProjection()
        ),
        pending_launch_accessor=lambda: None,
        pricing_catalog_accessor=lambda: _Catalog(),
        token_counter=lambda *_args: 1,
    )
    broken = ConsoleSendPriceController(
        settings_accessor=lambda: settings,
        chat_store_accessor=lambda: (_ for _ in ()).throw(RuntimeError("boom")),
        provider_history_accessor=lambda _session_id: (
            ConsoleNextSendHistoryProjection()
        ),
        pending_launch_accessor=lambda: None,
        pricing_catalog_accessor=lambda: _Catalog(),
        token_counter=lambda *_args: 1,
    )
    catalog_broken = ConsoleSendPriceController(
        settings_accessor=lambda: settings,
        chat_store_accessor=lambda: None,
        provider_history_accessor=lambda _session_id: (
            ConsoleNextSendHistoryProjection()
        ),
        pending_launch_accessor=lambda: None,
        pricing_catalog_accessor=lambda: (_ for _ in ()).throw(
            RuntimeError("catalog boom")
        ),
        token_counter=lambda *_args: 1,
    )
    closed_store = ConsoleChatStore()
    closed_session = closed_store.create_session(ephemeral=True)
    closed_store.close_session(closed_session.id)
    closed = ConsoleSendPriceController(
        settings_accessor=lambda: settings,
        chat_store_accessor=lambda: closed_store,
        provider_history_accessor=lambda _session_id: (_ for _ in ()).throw(
            AssertionError("closed session was projected")
        ),
        pending_launch_accessor=lambda: None,
        pricing_catalog_accessor=lambda: _Catalog(),
        token_counter=lambda *_args: 1,
    )

    expected = ConsoleNextSendPrice("Next request: cost unavailable")
    assert missing.presentation_for_draft("draft") == expected
    assert closed.presentation_for_draft("draft") == expected
    assert broken.presentation_for_draft("draft") == expected
    assert catalog_broken.presentation_for_draft("draft") == expected


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_mounted_console_refreshes_send_price_without_changing_cost_chip():
    app = _build_test_app()
    attach_chachanotes_db(app)
    _configure_anthropic_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(200, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        send_button = console.query_one("#console-send-message", Button)
        # TASK-35160: the cost chip is the strip line's "cost" segment.
        status_strip = console.query_one(
            "#console-status-chips", ConsoleStatusChips
        )

        composer.load_draft("hello")
        await _settle_successful_full(console, pilot)

        assert send_button.label.plain == "Send | $"
        # TASK-23018: the price is derived on hover, and every resync below
        # happens under this parked pointer -- which is exactly the state the
        # freshness guarantee has to hold in.
        cost_before = (
            status_strip.segment_visible("cost"),
            status_strip.segment_text("cost"),
            context_spend_for_test(console)._last_console_cost_state,
        )
        await pilot.hover("#console-send-message")
        tooltip = str(send_button.tooltip)
        assert "Next request:" in tooltip
        assert "Input:" in tooltip
        assert "Reply:" in tooltip
        assert "anthropic" in tooltip
        assert "claude-sonnet-4-6" in tooltip
        assert "rates as of" in tooltip
        assert (
            status_strip.segment_visible("cost"),
            status_strip.segment_text("cost"),
            context_spend_for_test(console)._last_console_cost_state,
        ) == cost_before

        composer.load_draft("hello with a substantially longer live draft")
        draft_tooltip = str(send_button.tooltip)
        assert draft_tooltip != tooltip

        store = console._ensure_console_chat_store()
        session_id = store.active_session_id
        settings = store.session_settings(session_id)
        assert settings is not None
        store.replace_session_settings(
            session_id,
            replace(
                settings,
                provider="Anthropic",
                model="claude-opus-4-1",
            ),
        )
        composer._sync_current_action_state()
        provider_tooltip = str(send_button.tooltip)
        assert provider_tooltip != draft_tooltip
        assert "Anthropic" in provider_tooltip
        assert "claude-opus-4-1" in provider_tooltip

        updated_settings = replace(
            settings,
            system_prompt="A newly selected mounted-test system prompt.",
            max_tokens=321,
        )
        store.replace_session_settings(session_id, updated_settings)
        composer._sync_current_action_state()
        settings_tooltip = str(send_button.tooltip)
        assert settings_tooltip != provider_tooltip
        assert "Reply: up to 321 tokens" in str(send_button.tooltip)

        second_session = store.create_session(
            settings=updated_settings,
            ephemeral=True,
        )
        store.append_message(
            second_session.id,
            role=ConsoleMessageRole.USER,
            content="Canonical history that belongs only to the new active session.",
        )
        composer._sync_current_action_state()
        history_tooltip = str(send_button.tooltip)
        assert store.active_session_id == second_session.id
        assert history_tooltip != settings_tooltip

        console._pending_console_launch_context = _staged_launch(
            "New staged evidence visible only in this estimate."
        )
        composer._sync_current_action_state()
        staged_tooltip = str(send_button.tooltip)
        assert staged_tooltip != history_tooltip

        composer.clear_draft()
        attachment = PendingAttachment(
            file_path="/tmp/a.png",
            display_name="a.png",
            file_type="image",
            insert_mode="attachment",
            data=b"image",
            mime_type="image/png",
            original_size=5,
            processed_size=5,
        )
        assert store.add_pending_attachment(second_session.id, attachment) is True
        composer.set_pending_attachment_label(attachment.label)
        composer._sync_current_action_state()

        assert send_button.label.plain == "Send | $"
        attachment_tooltip = str(send_button.tooltip)
        assert "Next request: cost unavailable" in attachment_tooltip
        assert "Attachments: 1" in attachment_tooltip
        assert "media cost not estimated" in attachment_tooltip


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_mounted_console_prices_a_sendable_follow_up_as_queue():
    gateway = _AnthropicWaitingGateway()
    app = _build_console_send_test_app()
    _configure_anthropic_ready_console(app)
    app.console_provider_gateway_factory = lambda: gateway
    host = ConsoleHarness(app)

    async with host.run_test(size=(200, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        send_button = console.query_one("#console-send-message", Button)
        composer.load_draft("first request")
        send_button.press()
        await asyncio.wait_for(gateway.started.wait(), timeout=10.0)
        await _wait_for_visible_text(console, pilot, "partial")
        await console._sync_native_console_chat_ui()

        composer.load_draft("queued follow-up")

        assert send_button.label.plain == "Queue | $"
        await pilot.hover("#console-send-message")
        assert "Next request:" in str(send_button.tooltip)

        gateway.release.set()


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        (
            {"input_tokens": 1284, "max_reply_tokens": 4096, "pricing": KNOWN_PRICING},
            "Next request: up to ~$0.0874\n"
            "Input: ~1,284 tokens · ~$0.0039\n"
            "Reply: up to 4,096 tokens · ~$0.0836\n"
            "anthropic · claude-sonnet-4-6 · rates as of 2026-08-01",
        ),
        (
            {"input_tokens": 1284, "max_reply_tokens": 4096, "pricing": None},
            "Next request: cost unavailable\n"
            "Input: ~1,284 tokens\n"
            "Reply: up to 4,096 tokens\n"
            "anthropic · claude-sonnet-4-6 · pricing not configured",
        ),
        (
            {"input_tokens": 1284, "max_reply_tokens": 4096, "pricing": ZERO_PRICING},
            "Next request: up to ~$0.00\n"
            "Input: ~1,284 tokens · ~$0.00\n"
            "Reply: up to 4,096 tokens · ~$0.00\n"
            "anthropic · claude-sonnet-4-6 · rates as of 2026-08-01",
        ),
        (
            {"input_tokens": None, "max_reply_tokens": 4096, "pricing": KNOWN_PRICING},
            "Next request: cost unavailable\n"
            "Input: token estimate unavailable\n"
            "Reply: up to 4,096 tokens · ~$0.0836\n"
            "anthropic · claude-sonnet-4-6 · rates as of 2026-08-01",
        ),
        (
            {"input_tokens": 1284, "max_reply_tokens": None, "pricing": KNOWN_PRICING},
            "Next request: cost unavailable\n"
            "Input: ~1,284 tokens · ~$0.0039\n"
            "Reply: limit not configured\n"
            "anthropic · claude-sonnet-4-6 · rates as of 2026-08-01",
        ),
        (
            {
                "input_tokens": 1284,
                "max_reply_tokens": 4096,
                "pricing": KNOWN_PRICING,
                "attachment_count": 1,
            },
            "Next request: cost unavailable\n"
            "Input text: ~1,284 tokens · ~$0.0039\n"
            "Reply text: up to 4,096 tokens · ~$0.0836\n"
            "Attachments: 1 · media cost not estimated\n"
            "anthropic · claude-sonnet-4-6 · rates as of 2026-08-01",
        ),
        (
            {
                "input_tokens": 1284,
                "max_reply_tokens": 4096,
                "pricing": KNOWN_PRICING,
                "historical_media_count": 1,
            },
            "Next request: cost unavailable\n"
            "Input text: ~1,284 tokens · ~$0.0039\n"
            "Reply text: up to 4,096 tokens · ~$0.0836\n"
            "Media context: 1 item · media cost not estimated\n"
            "anthropic · claude-sonnet-4-6 · rates as of 2026-08-01",
        ),
        (
            {
                "input_tokens": 1284,
                "max_reply_tokens": 4096,
                "pricing": KNOWN_PRICING,
                "historical_media_count": 2,
            },
            "Next request: cost unavailable\n"
            "Input text: ~1,284 tokens · ~$0.0039\n"
            "Reply text: up to 4,096 tokens · ~$0.0836\n"
            "Media context: 2 items · media cost not estimated\n"
            "anthropic · claude-sonnet-4-6 · rates as of 2026-08-01",
        ),
        (
            {
                "input_tokens": 1284,
                "max_reply_tokens": 4096,
                "pricing": KNOWN_PRICING,
                "attachment_count": 2,
                "historical_media_count": 3,
            },
            "Next request: cost unavailable\n"
            "Input text: ~1,284 tokens · ~$0.0039\n"
            "Reply text: up to 4,096 tokens · ~$0.0836\n"
            "Attachments: 2 · media cost not estimated\n"
            "Media context: 3 items · media cost not estimated\n"
            "anthropic · claude-sonnet-4-6 · rates as of 2026-08-01",
        ),
        (
            {
                "input_tokens": 1,
                "max_reply_tokens": 1,
                "pricing": None,
                "provider": "",
                "model": "",
            },
            "Next request: cost unavailable\n"
            "Input: ~1 token\n"
            "Reply: up to 1 token\n"
            "pricing not configured",
        ),
    ],
)
def test_build_next_send_price_formats_requested_estimate(
    kwargs: dict[str, object], expected: str
) -> None:
    """Each pricing state yields an explicit, honest request preview."""
    result = build_next_send_price(
        **{"provider": "anthropic", "model": "claude-sonnet-4-6", **kwargs}
    )

    assert result.tooltip == expected


@pytest.mark.parametrize(
    ("input_tokens", "max_reply_tokens", "expected_input", "expected_reply"),
    [
        (1, 2, "Input: ~1 token", "Reply: up to 2 tokens"),
        (2, 1, "Input: ~2 tokens", "Reply: up to 1 token"),
    ],
)
def test_build_next_send_price_uses_singular_token_grammar(
    input_tokens: int,
    max_reply_tokens: int,
    expected_input: str,
    expected_reply: str,
) -> None:
    """A one-token estimate uses singular grammar in each line."""
    result = build_next_send_price(
        input_tokens=input_tokens,
        max_reply_tokens=max_reply_tokens,
        pricing=None,
        provider="anthropic",
        model="claude-sonnet-4-6",
    )

    assert result.tooltip.splitlines()[1:3] == [expected_input, expected_reply]


@pytest.mark.parametrize(
    ("provider", "model", "expected_provenance"),
    [
        (
            "  anthropic  ",
            "  claude-sonnet-4-6  ",
            "anthropic · claude-sonnet-4-6 · pricing not configured",
        ),
        ("   ", "  claude-sonnet-4-6  ", "claude-sonnet-4-6 · pricing not configured"),
    ],
)
def test_build_next_send_price_normalizes_provenance_identifiers(
    provider: str, model: str, expected_provenance: str
) -> None:
    """Provenance omits blank identifiers and trims the identifiers it shows."""
    result = build_next_send_price(
        input_tokens=1,
        max_reply_tokens=1,
        pricing=None,
        provider=provider,
        model=model,
    )

    assert result.tooltip.splitlines()[-1] == expected_provenance


#
#######################################################################################################################
#
# TASK-23018: the next-send price must not be derived on the keystroke path
#


def _counting_rows(unpacks: list[int]) -> tuple:
    """Build history rows that count how often they are unpacked.

    ``presentation_for_draft`` unpacks every ``(role, content)`` pair once
    per set of counter rows it builds, and nothing else in the call iterates
    an individual row -- so this counter sees exactly the O(session) list
    comprehension the token cache is supposed to skip on a hit.
    """

    class _Pair(tuple):
        def __new__(cls, role: str, content: str):
            return super().__new__(cls, (role, content))

        def __iter__(self):
            unpacks[0] += 1
            return super().__iter__()

    return (_Pair("system", "system"), _Pair("user", "history"))


@pytest.mark.parametrize(
    ("draft", "attachment", "history_raises"),
    [
        ("priced draft", False, False),
        ("   ", False, False),
        ("   ", True, False),
        ("<script>alert(1)</script>", False, False),
        ("hello\x00world", False, False),
        ("priced draft", False, True),
        ("   ", True, True),
    ],
)
def test_console_send_price_availability_agrees_with_presentation(
    draft, attachment, history_raises
):
    """The cheap label question answers exactly the expensive one."""
    controller, store, session, state, _calls = _controller_fixture()
    if attachment:
        store.add_pending_attachment(
            session.id,
            PendingAttachment(
                file_path="/tmp/a.png",
                display_name="a.png",
                file_type="image",
                insert_mode="attachment",
                data=b"image",
                mime_type="image/png",
                original_size=5,
                processed_size=5,
            ),
        )
    if history_raises:
        state["projection"] = None

        def _raise(_session_id):
            raise KeyError("no such session")

        controller._provider_history_accessor = _raise

    assert controller.availability_for_draft(draft) == (
        controller.presentation_for_draft(draft) is not None
    )


def test_console_send_price_availability_never_projects_the_session():
    """The keystroke-path question must not touch the transcript at all."""
    controller, store, session, _state, calls = _controller_fixture()

    def _explode(_session_id):
        raise AssertionError("availability projected the session history")

    controller._provider_history_accessor = _explode

    assert controller.availability_for_draft("priced draft") is True
    assert controller.availability_for_draft("   ") is False
    assert controller.availability_for_draft("<script>alert(1)</script>") is True
    store.add_pending_attachment(
        session.id,
        PendingAttachment(
            file_path="/tmp/a.png",
            display_name="a.png",
            file_type="image",
            insert_mode="attachment",
            data=b"image",
            mime_type="image/png",
            original_size=5,
            processed_size=5,
        ),
    )
    assert controller.availability_for_draft("   ") is True
    assert calls == []


def test_console_send_price_cache_hit_does_not_rebuild_the_counter_rows():
    """A memo hit must not pay the O(session) row rebuild it is memoizing."""
    unpacks = [0]
    controller, _store, _session, _state, calls = _controller_fixture(
        rows=_counting_rows(unpacks)
    )

    controller.presentation_for_draft("draft")
    after_miss = unpacks[0]
    controller.presentation_for_draft("draft")

    assert len(calls) == 1, "the second call was not a cache hit"
    assert after_miss >= 2, "the miss never built the counter rows"
    assert unpacks[0] == after_miss


@pytest.mark.asyncio
async def test_composer_reprices_send_under_a_parked_pointer():
    """A draft edit with the pointer resting on Send re-derives the price."""
    calls = []

    def tooltip_provider(draft):
        calls.append(draft)
        return f"Next request: up to ~$0.01\nDraft: {draft}"

    app = _PriceComposerApp(tooltip_provider)
    async with app.run_test(size=(100, 24)) as pilot:
        composer = app.query_one(ConsoleComposerBar)
        send_button = composer.query_one("#console-send-message", Button)

        composer.load_draft("first")
        await pilot.hover("#console-send-message")
        assert send_button.tooltip == "Next request: up to ~$0.01\nDraft: first"

        composer.load_draft("second draft")

        assert send_button.tooltip == (
            "Next request: up to ~$0.01\nDraft: second draft"
        )
        assert calls[-1] == "second draft"


@pytest.mark.asyncio
async def test_composer_drops_the_derived_price_when_the_pointer_leaves_send():
    """No derived price is left sitting on Send once the pointer moves away."""
    app = _PriceComposerApp(lambda draft: f"Next request: {draft}")
    async with app.run_test(size=(100, 24)) as pilot:
        composer = app.query_one(ConsoleComposerBar)
        send_button = composer.query_one("#console-send-message", Button)

        composer.load_draft("priced")
        await pilot.hover("#console-send-message")
        assert send_button.tooltip == "Next request: priced"

        await pilot.hover("#console-dictation")

        assert send_button.tooltip == ConsoleComposerBar.SEND_READY_TOOLTIP


@pytest.mark.asyncio
async def test_composer_drops_the_derived_price_when_the_pointer_leaves_the_composer():
    """Leaving the composer entirely posts only `Leave` -- it must still clear."""
    app = _PriceComposerApp(lambda draft: f"Next request: {draft}")
    async with app.run_test(size=(100, 24)) as pilot:
        composer = app.query_one(ConsoleComposerBar)
        send_button = composer.query_one("#console-send-message", Button)

        composer.load_draft("priced")
        await pilot.hover("#console-send-message")
        assert send_button.tooltip == "Next request: priced"

        # Empty screen below the composer: no descendant `Enter` bubbles
        # here, so only the `Leave` handler can take the price back off.
        await pilot.hover(offset=(0, 23))

        assert send_button.tooltip == ConsoleComposerBar.SEND_READY_TOOLTIP


@pytest.mark.asyncio
async def test_composer_pointer_elsewhere_never_overwrites_the_idle_send_tooltip():
    """A sibling hover must not turn the empty-draft copy into the ready copy."""
    app = _PriceComposerApp(lambda draft: f"Next request: {draft}")
    async with app.run_test(size=(100, 24)) as pilot:
        composer = app.query_one(ConsoleComposerBar)
        send_button = composer.query_one("#console-send-message", Button)

        assert send_button.disabled is True
        assert send_button.tooltip == "Type a message to send."

        await pilot.hover("#console-dictation")

        assert send_button.tooltip == "Type a message to send."


@pytest.mark.asyncio
async def test_composer_hover_price_is_inert_once_send_is_gone():
    """Teardown safety: a hover event after Send is pruned must not raise."""
    from textual.events import Enter, Leave

    app = _PriceComposerApp(lambda draft: f"Next request: {draft}")
    async with app.run_test(size=(100, 24)) as pilot:
        composer = app.query_one(ConsoleComposerBar)
        send_button = composer.query_one("#console-send-message", Button)
        composer.load_draft("priced")
        await pilot.hover("#console-send-message")
        assert send_button.tooltip == "Next request: priced"

        await send_button.remove()
        await pilot.pause()

        composer.on_enter(Enter(composer))
        composer.on_leave(Leave(composer))
        composer._sync_current_action_state()


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_mounted_console_quits_cleanly_with_the_pointer_on_send():
    """Shutdown walk: hover-triggered pricing must not hold up quit.

    This mechanism deliberately uses no timer and no worker precisely
    because debounced/timed work has broken quit in this repo before; the
    test pins that quitting mid-hover still returns the exit value.
    """
    app = _build_test_app()
    attach_chachanotes_db(app)
    _configure_anthropic_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(200, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        send_button = console.query_one("#console-send-message", Button)
        composer.load_draft("about to quit")
        await pilot.hover("#console-send-message")
        assert "Next request:" in str(send_button.tooltip)

        host.exit(0)
        await pilot.pause()

    assert host.return_value == 0


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_mounted_console_never_derives_the_send_price_while_typing():
    """TASK-23018: printable keys must not re-derive the next request.

    The regression this pins made every keystroke project the whole session's
    provider history and re-count its tokens -- 5.85 ms per key on a
    400-message session against a 0.37 ms baseline. The Send label's "| $"
    suffix must survive, and one hover must still produce a real price.
    """
    app = _build_test_app()
    attach_chachanotes_db(app)
    _configure_anthropic_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(200, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        send_button = console.query_one("#console-send-message", Button)
        store = console._ensure_console_chat_store()
        session_id = store.active_session_id
        for index in range(40):
            store.append_message(
                session_id,
                role=(
                    ConsoleMessageRole.USER
                    if index % 2 == 0
                    else ConsoleMessageRole.ASSISTANT
                ),
                content=f"transcript row {index}",
            )

        controller = console._send_price
        projections: list[str] = []
        history = controller._provider_history_accessor
        controller._provider_history_accessor = lambda session: (
            projections.append(session) or history(session)
        )

        composer.focus()
        await pilot.pause()
        for key in "abcdefgh":
            await pilot.press(key)
        await pilot.pause()

        assert composer.draft_text() == "abcdefgh"
        assert send_button.label.plain == "Send | $"
        assert send_button.disabled is False
        assert projections == [], (
            "typing re-derived the next send "
            f"({len(projections)} whole-session projections for 8 keys)"
        )

        # TASK-23018 also refreshes money on sync while the pointer stays parked.
        import sys
        from collections import Counter

        presentation = type(controller).presentation_for_draft
        enter_code = ConsoleComposerBar.on_enter.__code__
        sync_code = ConsoleComposerBar.sync_action_state.__code__
        calls = Counter()
        errors = []
        monitor = sys.monitoring
        slot = next(
            number for number in range(5, 0, -1)
            if number != monitor.DEBUGGER_ID and monitor.get_tool(number) is None
        )
        monitor.use_tool_id(slot, "send-price-hover-ancestry")

        def returned(code, offset, value):
            try:
                frame = sys._getframe()
                while frame is not None and frame.f_code is not code:
                    frame = frame.f_back
                assert frame is not None and frame.f_locals["self"] is controller
                parent = frame.f_back
                while parent is not None:
                    if parent.f_code in (enter_code, sync_code):
                        assert parent.f_locals["self"] is composer
                        calls["hover" if parent.f_code is enter_code else "parked_sync"] += 1
                        return
                    parent = parent.f_back
                errors.append("unattributed-price-derivation")
            except BaseException as error:  # noqa: BLE001 - observe without interrupting the original callback.
                errors.append(type(error).__name__)

        try:
            monitor.register_callback(slot, monitor.events.PY_RETURN, returned)
            monitor.set_local_events(slot, presentation.__code__, monitor.events.PY_RETURN)
            assert await pilot.hover("#console-send-message")
        finally:
            monitor.set_local_events(slot, presentation.__code__, 0)
            monitor.register_callback(slot, monitor.events.PY_RETURN, None)
            monitor.free_tool_id(slot)
        assert monitor.get_tool(slot) is None
        assert not errors
        assert calls["hover"] == 1
        assert len(projections) == calls["hover"] + calls["parked_sync"]
        tooltip = str(send_button.tooltip)
        assert "Next request:" in tooltip
        assert "Input:" in tooltip
        assert "anthropic" in tooltip
