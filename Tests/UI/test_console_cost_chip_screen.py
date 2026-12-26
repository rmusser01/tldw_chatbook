"""Screen-level tests for the Console cost chip (PR3 task-5).

Covers ``ChatScreen._build_console_cost_state``/``_sync_console_cost_chip``,
the 10s WARM->EXPIRED TTL repaint timer, and the ``ConsoleCostChipPressed``
breakdown-modal handler -- the integration task that wires together the
tracker math (Tests/Chat/test_console_cost_tracker.py), the controller's
fingerprint/cache-TTL ground truth (task-3), and the chip widget itself
(Tests/Chat/test_console_status_chips_cost.py).

TASK-35160: the chip widget collapsed into the status line's "cost" segment
(``ConsoleStatusChips.segment_text``/``segment_visible`` plus the segment
state from ``_build_segments()``); the semantics pinned here are unchanged.

Harness: mirrors ``Tests/UI/test_console_native_chat_flow.py`` -- a real
mounted ``ChatScreen`` behind ``ConsoleHarness``, a stub provider gateway
injected via ``app.console_provider_gateway_factory`` (never a real network
call), and ``_wait_for_visible_text``/``_wait_for_selector`` from
``test_destination_shells`` to settle on real UI state instead of sleeping.
"""

from __future__ import annotations

from Tests.UI.console_controller_stubs import context_spend_for_test

import asyncio
import inspect
import re
import time
from dataclasses import replace
from unittest.mock import Mock

import pytest
from textual.widgets import Button

from Tests.UI.pump_probe import completed_console_sync, console_attach_ended, until
from Tests.UI.test_destination_shells import (
    _visible_text,
    _wait_for_selector,
    _wait_for_visible_text,
)
from Tests.UI.test_console_native_chat_flow import (
    _build_console_send_test_app as _build_test_app,
    _sync_console_control_bar_now,
)
from Tests.UI.test_product_maturity_gate1_core_loop_screen_adaptation import (
    ConsoleHarness,
)

from tldw_chatbook.Chat.citation_evidence_models import (
    EvidenceBundle,
    EvidenceReference,
)
from tldw_chatbook.Chat.console_chat_models import (
    ConsoleMessageRole,
    ConsoleRunState,
    ConsoleRunStatus,
    MessageAttachment,
)
from tldw_chatbook.Chat.console_cost_tracker import ConsoleCacheState
from tldw_chatbook.Chat.console_live_work import ConsoleLiveWorkLaunch
from tldw_chatbook.UI.Screens import chat_screen as chat_screen_module
from tldw_chatbook.UI.Screens.chat_screen import ChatScreen
from tldw_chatbook.Widgets.Console import ConsoleComposerBar
from tldw_chatbook.Widgets.Console.console_status_chips import (
    ConsoleStatusChips,
    ConsoleStatusText,
)
from tldw_chatbook.config import load_settings, save_settings_to_cli_config
from Tests.console_provider_doubles import provider_resolution


# Real config/TLS/app consumers retain their collection-selected private profile.
pytestmark = pytest.mark.bootstrap_profile

_ASYNC_SETTLE_TIMEOUT = 60.0  # A ceiling: a loaded machine needs over 10 s per send.


def _strip(console) -> ConsoleStatusChips:
    return console.query_one("#console-status-chips", ConsoleStatusChips)


def _cost_segment(console):
    """The cost segment's full state (visible flag + emphasis), the segment
    successor of the chip-era ``ConsoleCostChip`` widget reads."""
    for segment in _strip(console)._build_segments():
        if segment.name == "cost":
            return segment
    raise AssertionError("cost segment missing")


# Anthropic-native usage-payload shapes (see ProviderUsage.from_provider_payload):
# a plain priced call with no cache activity, and one that reports a cache
# WRITE so the controller's `_attach_stream_usage` stamps `_cache_warm_until`.
PRICED_USAGE = {
    "input_tokens": 1000,
    "cache_read_input_tokens": 0,
    "cache_creation_input_tokens": 0,
    "output_tokens": 200,
}
WARM_USAGE = {
    "input_tokens": 200,
    "cache_read_input_tokens": 0,
    "cache_creation_input_tokens": 800,
    "output_tokens": 120,
}


def _next_send_dollars(state) -> float:
    match = re.search(r"On next send ~\+\$(\d+\.\d+)", state.label)
    assert match is not None
    return float(match.group(1))


def _configure_anthropic_ready_console(app, model: str = "claude-sonnet-4-6") -> None:
    """Configure a send-ready Console on a priced Anthropic model.

    Mirrors ``test_console_native_chat_flow._configure_native_ready_console``
    for llama.cpp: sets both ``chat_defaults`` (the new session's provider/
    model at mount) and ``api_settings`` (so
    ``build_console_settings_readiness`` sees a configured key and doesn't
    gate the send behind the first-run setup modal).
    """
    assert save_settings_to_cli_config(
        {
            "chat_defaults": {"provider": "anthropic", "model": model},
            "api_settings.anthropic": {"api_key": "test-anthropic-key"},
        }
    )
    app.app_config = load_settings()
    app.chat_api_provider_value = "anthropic"
    app.chat_api_model_value = model


class _AnthropicCostGateway:
    """Stub gateway: ready Anthropic resolution (prompt caching on) that
    records a fixed usage payload through ``signals`` on every call -- the
    minimum shape needed to drive the cost chip end to end without a real
    network call (see ``ConsoleProviderStreamSignals.record_usage_payload``,
    read by the controller's ``_attach_stream_usage``)."""

    def __init__(self, usage_payload: dict, *, reply: str) -> None:
        self._usage_payload = usage_payload
        self._reply = reply
        self.sent_messages: list[list[dict]] = []

    def cached_context_window(self, settings):
        from tldw_chatbook.Utils.token_counter import resolve_context_window

        return resolve_context_window(settings.provider, settings.model or "")

    async def resolve_context_window(self, settings):
        return self.cached_context_window(settings)

    async def resolve_for_send(self, selection):
        return provider_resolution(
            provider="anthropic",
            base_url=selection.base_url or "",
            model=selection.explicit_model
            or selection.configured_model
            or "claude-sonnet-4-6",
            ready=True,
            visible_copy="",
            prompt_caching=True,
        )

    async def stream_chat(self, resolution, messages, **kwargs):
        self.sent_messages.append(list(messages))
        signals = kwargs.get("signals")
        if signals is not None:
            signals.record_usage_payload(self._usage_payload)
        yield self._reply


class _AnthropicWaitingGateway(_AnthropicCostGateway):
    """Stub gateway that stalls mid-stream until released -- the STREAMING
    window used to prove the fingerprint recompute is skipped while active
    (mirrors ``test_console_native_chat_flow.WaitingGateway``)."""

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def resolve_for_send(self, selection):
        return provider_resolution(
            provider="anthropic",
            base_url=selection.base_url or "",
            model=selection.explicit_model
            or selection.configured_model
            or "claude-sonnet-4-6",
            ready=True,
            visible_copy="",
            prompt_caching=True,
        )

    async def stream_chat(self, resolution, messages, **kwargs):
        yield "partial"
        self.started.set()
        await self.release.wait()
        yield " done"


class _AnthropicReadinessWaitingGateway(_AnthropicCostGateway):
    """Ready gateway that exposes the optimistic-echo readiness window."""

    def __init__(self) -> None:
        self.resolving = asyncio.Event()
        self.release = asyncio.Event()

    async def resolve_for_send(self, selection):
        self.resolving.set()
        await self.release.wait()
        return provider_resolution(
            provider="anthropic",
            base_url=selection.base_url or "",
            model=(
                selection.explicit_model
                or selection.configured_model
                or "claude-sonnet-4-6"
            ),
            ready=True,
            visible_copy="",
            prompt_caching=True,
        )

    async def stream_chat(self, resolution, messages, **kwargs):
        yield "ready answer"


async def _settle_successful_full(console, pilot) -> None:
    """Wait for the original FULL callback to finish its coalesced refresh."""
    await completed_console_sync(console)
    await pilot.pause()


async def _send_and_settle(
    console, pilot, draft: str, expect_text: str, *, timeout: float = _ASYNC_SETTLE_TIMEOUT
) -> None:
    """Load a composer draft, press Send, and wait for the reply to land."""
    await _wait_for_selector(console, pilot, "#console-native-composer")
    composer = console.query_one("#console-native-composer", ConsoleComposerBar)
    composer.load_draft(draft)
    console.query_one("#console-send-message", Button).press()
    await _wait_for_visible_text(console, pilot, expect_text, timeout=timeout)
    await _sync_console_control_bar_now(console)


# --- (a) priced send shows a real dollar figure -----------------------------


@pytest.mark.asyncio
async def test_cost_chip_shows_dollar_figure_after_priced_send():
    gateway = _AnthropicCostGateway(PRICED_USAGE, reply="the priced answer")
    app = _build_test_app()
    _configure_anthropic_ready_console(app)
    app.console_provider_gateway_factory = lambda: gateway
    host = ConsoleHarness(app)

    async with host.run_test(size=(200, 48)) as pilot:
        console = host.screen_stack[-1]
        await _send_and_settle(console, pilot, "hello", "the priced answer")

        assert _strip(console).segment_visible("cost") is True
        # TASK-35160: the chip-era fitting dance is gone with the chips -- the
        # chip used to ellipsize to "…" at rest at 200 columns and reveal every
        # figure on focus; the line always renders the width-aware label and
        # scrolls when it overflows.
        assert "$" in _strip(console).segment_text("cost")

        state = context_spend_for_test(console)._last_console_cost_state
        assert state is not None
        assert state.alert is False
        assert "Current $0.006 ·" in state.label
        assert "Current $0.006 ●" not in state.label
        assert "Current ~$" not in state.label


# --- (b)/(c) editing earlier history alerts a WARM cache, reverting clears --


async def _mount_and_send_warm_reply(console, pilot):
    """Send one turn whose usage warms the Anthropic prompt cache.

    Returns the store and the active session id once the post-send sync has
    settled, so callers can go straight to editing history.
    """
    await _send_and_settle(console, pilot, "hello", "warm reply")
    store = console._ensure_console_chat_store()
    session_id = store.active_session_id
    controller = console._ensure_console_chat_controller()
    warm_until, had_activity = controller.cache_ttl_snapshot(session_id)
    assert had_activity is True and warm_until is not None, (
        "test setup: the stub usage must actually warm the cache"
    )
    return store, session_id


@pytest.mark.asyncio
async def test_editing_earlier_history_alerts_the_warm_cache_chip():
    gateway = _AnthropicCostGateway(WARM_USAGE, reply="warm reply")
    app = _build_test_app()
    _configure_anthropic_ready_console(app)
    app.console_provider_gateway_factory = lambda: gateway
    host = ConsoleHarness(app)

    async with host.run_test(size=(200, 48)) as pilot:
        console = host.screen_stack[-1]
        store, session_id = await _mount_and_send_warm_reply(console, pilot)

        # A completed send with no edits afterward is not a break -- the
        # baseline's history is a strict prefix of the post-reply history.
        baseline_state = context_spend_for_test(console)._last_console_cost_state
        assert baseline_state is not None
        assert baseline_state.alert is False

        user_message = next(
            message
            for message in store.messages_for_session(session_id)
            if message.role is ConsoleMessageRole.USER
        )
        store.update_message_content(user_message.id, "EDITED EARLIER HISTORY")

        await _sync_console_control_bar_now(console)

        state = context_spend_for_test(console)._last_console_cost_state
        assert state is not None
        assert state.alert is True
        assert "earlier history changed" in state.tooltip
        # Finding 3 (Qodo round): the alert path is the ONLY path that ever
        # renders `projected_delta_usd` -- confirm narrowing its computation
        # to the break-reason case didn't also drop the rendered figure.
        assert "~+$" in state.tooltip

        # TASK-35160: the chip's alert class is the segment's alert span now.
        assert _cost_segment(console).alert is True


@pytest.mark.asyncio
async def test_projected_delta_estimator_skipped_when_warm_without_break_reason():
    """Finding 3 (Qodo round, PR3): don't burn a whole-transcript token
    estimate on every sync tick when there's nothing to show it for.

    ``_estimate_tokens_locally`` feeds ``projected_delta_usd``, which
    ``console_cost_tracker.build_cost_state``/``_cache_state_line`` only
    ever read inside their own ``break_reason``-gated branches (the label's
    ``~+$`` suffix and the tooltip's cache-state line) -- with the cache
    WARM but no break reason, the value is computed and then silently
    discarded on every call. This pins that the estimator is skipped in
    that case, and still runs (with the delta rendered) once a break
    reason shows up -- mirrors
    ``test_editing_earlier_history_alerts_the_warm_cache_chip``'s edit
    flow, but spies on the estimator instead of just reading chip state.
    """
    gateway = _AnthropicCostGateway(WARM_USAGE, reply="warm reply")
    app = _build_test_app()
    _configure_anthropic_ready_console(app)
    app.console_provider_gateway_factory = lambda: gateway
    host = ConsoleHarness(app)

    async with host.run_test(size=(200, 48)) as pilot:
        console = host.screen_stack[-1]
        store, session_id = await _mount_and_send_warm_reply(console, pilot)

        # A completed send with no edits afterward is WARM with no break
        # reason -- exactly the case that must skip the estimator.
        baseline_state = context_spend_for_test(console)._last_console_cost_state
        assert baseline_state is not None
        assert baseline_state.alert is False
        assert context_spend_for_test(console)._console_cost_cache_state == ConsoleCacheState.WARM

        spy = Mock(wraps=chat_screen_module._estimate_tokens_locally)
        original = chat_screen_module._estimate_tokens_locally
        chat_screen_module._estimate_tokens_locally = spy
        try:
            state = context_spend_for_test(console)._build_console_cost_state()
            assert spy.call_count == 0, (
                "estimator ran on a WARM cache with no break reason -- "
                "projected_delta_usd is unused without one"
            )
            assert state is not None
            assert state.alert is False

            # Now introduce a break reason (same edit-earlier-history flow
            # as test_editing_earlier_history_alerts_the_warm_cache_chip)
            # and confirm the estimator DOES run, and the alert path still
            # shows the projected delta.
            user_message = next(
                message
                for message in store.messages_for_session(session_id)
                if message.role is ConsoleMessageRole.USER
            )
            store.update_message_content(user_message.id, "EDITED EARLIER HISTORY")

            alert_state = context_spend_for_test(console)._build_console_cost_state()

            assert spy.call_count == 1, (
                "estimator must run once a break reason is present"
            )
            assert alert_state is not None
            assert alert_state.alert is True
            assert "~+$" in alert_state.tooltip
        finally:
            chat_screen_module._estimate_tokens_locally = original


@pytest.mark.asyncio
async def test_reverting_the_edit_clears_the_alert():
    gateway = _AnthropicCostGateway(WARM_USAGE, reply="warm reply")
    app = _build_test_app()
    _configure_anthropic_ready_console(app)
    app.console_provider_gateway_factory = lambda: gateway
    host = ConsoleHarness(app)

    async with host.run_test(size=(200, 48)) as pilot:
        console = host.screen_stack[-1]
        store, session_id = await _mount_and_send_warm_reply(console, pilot)

        user_message = next(
            message
            for message in store.messages_for_session(session_id)
            if message.role is ConsoleMessageRole.USER
        )
        original_content = user_message.content
        store.update_message_content(user_message.id, "EDITED EARLIER HISTORY")
        await _sync_console_control_bar_now(console)
        assert context_spend_for_test(console)._last_console_cost_state.alert is True

        store.update_message_content(user_message.id, original_content)
        await _sync_console_control_bar_now(console)

        state = context_spend_for_test(console)._last_console_cost_state
        assert state is not None
        assert state.alert is False
        # task-2115: the alert clearing was never in question -- what the
        # live-provider verification flagged is whether the cache-state
        # READOUT underneath it also comes back to plain warm, rather than
        # landing on cold/expired despite real TTL time remaining (no clock
        # manipulation happened between the edit and the revert here, so
        # the deadline recorded by the original send is still comfortably
        # in the future).
        assert state.cold is False
        assert context_spend_for_test(console)._console_cost_cache_state == ConsoleCacheState.WARM

        # TASK-35160: the chip-era alert/cold classes flattened into the
        # segment's alert/dim spans; the cold FACT stays on the cost state
        # (asserted above).
        segment = _cost_segment(console)
        assert segment.alert is False
        assert segment.dim is True


# --- task-2115: revert-with-TTL-remaining vs. genuine TTL lapse -------------


async def _mount_and_send_warm_system_prompt(console, pilot):
    """Send one turn that warms the cache, matching
    ``_mount_and_send_warm_reply`` but returning the store/session id the
    same way for the system-prompt-edit tests below."""
    await _send_and_settle(console, pilot, "hello", "warm reply")
    store = console._ensure_console_chat_store()
    session_id = store.active_session_id
    controller = console._ensure_console_chat_controller()
    warm_until, had_activity = controller.cache_ttl_snapshot(session_id)
    assert had_activity is True and warm_until is not None, (
        "test setup: the stub usage must actually warm the cache"
    )
    return store, session_id, controller


@pytest.mark.asyncio
async def test_reverting_system_prompt_edit_with_ttl_remaining_returns_to_warm():
    """Confirm reverting a system-prompt edit with TTL time remaining returns the chip to warm, not cold.

    No clock manipulation happens here, so the 300s TTL recorded by the
    original send is still comfortably in the future throughout -- the
    scripted reproduction that settled task-2115.
    """
    gateway = _AnthropicCostGateway(WARM_USAGE, reply="warm reply")
    app = _build_test_app()
    _configure_anthropic_ready_console(app)
    app.console_provider_gateway_factory = lambda: gateway
    host = ConsoleHarness(app)

    async with host.run_test(size=(200, 48)) as pilot:
        console = host.screen_stack[-1]
        store, session_id, controller = await _mount_and_send_warm_system_prompt(
            console, pilot
        )
        warm_until_before, _ = controller.cache_ttl_snapshot(session_id)

        console._session._apply_console_session_system_prompt("You are a pirate.")
        await _sync_console_control_bar_now(console)

        edited_state = context_spend_for_test(console)._last_console_cost_state
        assert edited_state is not None
        assert edited_state.alert is True
        assert "system prompt changed" in edited_state.tooltip

        # Revert to no override -- same session, no new send, no elapsed
        # clock beyond real test-execution time (well under the 300s TTL).
        console._session._apply_console_session_system_prompt(None)
        await _sync_console_control_bar_now(console)

        reverted_state = context_spend_for_test(console)._last_console_cost_state
        assert reverted_state is not None
        assert reverted_state.alert is False
        assert reverted_state.cold is False
        assert "Cache: warm" in reverted_state.tooltip
        assert "expired" not in reverted_state.tooltip
        assert context_spend_for_test(console)._console_cost_cache_state == ConsoleCacheState.WARM

        # The deadline itself is untouched by the edit/revert round trip --
        # not just "still warm" but the SAME deadline the original send set.
        warm_until_after, had_activity_after = controller.cache_ttl_snapshot(session_id)
        assert had_activity_after is True
        assert warm_until_after == warm_until_before

        # TASK-35160: the chip-era alert/cold classes flattened into the
        # segment's alert/dim spans; the cold FACT stays on the cost state
        # (asserted above).
        segment = _cost_segment(console)
        assert segment.alert is False
        assert segment.dim is True


@pytest.mark.asyncio
async def test_system_prompt_revert_after_genuine_ttl_lapse_still_reports_expired():
    """Confirm a break-then-revert sequence still reports expired once the TTL deadline has genuinely passed.

    The companion case to the test above: the deadline lapse is simulated
    by pushing the controller's own ``_cache_warm_until`` entry into the
    past (never by freezing or jumping the real monotonic clock a running
    app also depends on).
    """
    gateway = _AnthropicCostGateway(WARM_USAGE, reply="warm reply")
    app = _build_test_app()
    _configure_anthropic_ready_console(app)
    app.console_provider_gateway_factory = lambda: gateway
    host = ConsoleHarness(app)

    async with host.run_test(size=(200, 48)) as pilot:
        console = host.screen_stack[-1]
        store, session_id, controller = await _mount_and_send_warm_system_prompt(
            console, pilot
        )

        console._session._apply_console_session_system_prompt("You are a pirate.")
        await _sync_console_control_bar_now(console)
        assert context_spend_for_test(console)._last_console_cost_state.alert is True

        console._session._apply_console_session_system_prompt(None)
        # The deadline has genuinely lapsed by the time the revert is
        # observed -- e.g. a slow manual round trip through the editor
        # modal, exactly the real-world scenario the live verification hit.
        controller._cache_warm_until[session_id] = time.monotonic() - 1.0
        await _sync_console_control_bar_now(console)

        state = context_spend_for_test(console)._last_console_cost_state
        assert state is not None
        assert state.alert is False
        assert state.cold is True
        assert "Cache: expired" in state.tooltip
        assert context_spend_for_test(console)._console_cost_cache_state == ConsoleCacheState.EXPIRED

        # TASK-35160: the chip-era "cold" class had no token-legal markup
        # span and flattened into dim; the expired FACT stays on the cost
        # state (asserted above). The segment must stay visible and calm.
        segment = _cost_segment(console)
        assert segment.alert is False
        assert segment.dim is True
        assert _strip(console).segment_visible("cost") is True


# --- (d) no active native session -> None / hidden --------------------------


def test_build_console_cost_state_returns_none_without_native_session():
    """An unmounted Console has no active native session."""
    app = _build_test_app()
    screen = ChatScreen(app)
    assert screen._session._active_native_console_session() is None

    state = context_spend_for_test(screen)._build_console_cost_state()

    assert state is None
    assert context_spend_for_test(screen)._console_cost_cache_state == ConsoleCacheState.NONE


@pytest.mark.asyncio
async def test_staged_evidence_changes_next_send_but_not_current_spend():
    app = _build_test_app()
    _configure_anthropic_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(200, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-status-text")

        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("price this request")
        await _settle_successful_full(console, pilot)
        await _sync_console_control_bar_now(console)
        before = context_spend_for_test(console)._last_console_cost_state
        assert before is not None
        assert "Current $0.00" in before.label
        assert "On next send ~+$" in before.label

        big_reference = EvidenceReference(
            evidence_id="S1",
            source_id="media-1",
            source_type="media",
            title="Big corpus",
            snippet="corpus text " * 80_000,  # ~960 KB before staging's own cap
            authority_label="local",
            status="available",
            source_owner="local",
        )
        bundle = EvidenceBundle(
            bundle_id="bundle-big",
            query="question",
            source="Library Search/RAG",
            references=(big_reference,),
        )
        launch = ConsoleLiveWorkLaunch.from_values(
            source="Library Search/RAG",
            title="Library Search/RAG retrieval",
            payload={"query": "question", "evidence_bundle": bundle.to_payload()},
            status="staged",
        )
        console._retrieval._stage_console_library_rag_launch(launch)
        await _settle_successful_full(console, pilot)
        await _sync_console_control_bar_now(console)

        after = context_spend_for_test(console)._last_console_cost_state

        assert after is not None
        assert "Current $0.00" in after.label
        assert _next_send_dollars(after) > _next_send_dollars(before)
        assert "Estimated text input:" in after.tooltip


@pytest.mark.asyncio
async def test_build_console_cost_state_includes_fleet_token_spend():
    """PR2b Task 5 (cost rollup): the active conversation's LIVE sub-agent
    fleet spend reaches the cost chip's tooltip -- the aggregate this task
    wires from `ConsoleAgentController._console_agent_fleet_token_total`
    into `build_cost_snapshot`'s `fleet_tokens` keyword. Overrides the
    controller method directly (rather than wiring a fake bridge through
    the rail's own conversation-id plumbing) so this test pins the ONE
    thing new here -- that `_build_console_cost_state` actually reads and
    forwards that seam -- without re-deriving the fleet-token-total math
    itself (already covered in `Tests/UI/test_console_agent_rail.py`).
    """
    app = _build_test_app()
    _configure_anthropic_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(200, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-status-text")

        await _settle_successful_full(console, pilot)
        await _sync_console_control_bar_now(console)
        baseline = context_spend_for_test(console)._last_console_cost_state
        assert baseline is not None
        assert "Sub-agents:" not in baseline.tooltip

        console._agent._console_agent_fleet_token_total = lambda: 4200

        await _sync_console_control_bar_now(console)
        state = context_spend_for_test(console)._last_console_cost_state
        assert state is not None
        assert "Sub-agents: 4.2k tok (not priced)" in state.tooltip


@pytest.mark.asyncio
async def test_sync_cost_chip_hides_the_chip_when_state_is_none():
    app = _build_test_app()
    host = ConsoleHarness(app)

    async with host.run_test(size=(200, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-status-text")
        await _sync_console_control_bar_now(console)  # Refused until the config is read.
        # A freshly mounted Console session has no usage/cost yet, so the
        # snapshot is empty and the chip renders hidden either way -- force
        # the "no session at all" branch directly, matching how
        # `_sync_console_cost_chip` is actually invoked off the sync path.
        # Ordinary credential/control work can recreate the session store.
        await pilot.pause()
        console._console_chat_store = None
        console._sync_console_cost_chip()

        # TASK-35160: a hidden cost state drops the segment from the line.
        assert _strip(console).segment_visible("cost") is False


# --- (e) TTL: past warm_until flips EXPIRED/cold and stops the timer --------


@pytest.mark.asyncio
async def test_ttl_timer_expires_the_chip_and_stops_itself():
    gateway = _AnthropicCostGateway(WARM_USAGE, reply="warm reply")
    app = _build_test_app()
    _configure_anthropic_ready_console(app)
    app.console_provider_gateway_factory = lambda: gateway
    host = ConsoleHarness(app)

    async with host.run_test(size=(200, 48)) as pilot:
        console = host.screen_stack[-1]
        store, session_id = await _mount_and_send_warm_reply(console, pilot)

        assert context_spend_for_test(console)._console_cost_cache_state == ConsoleCacheState.WARM
        assert context_spend_for_test(console)._console_cost_ttl_timer is not None

        # Push the recorded warm-until deadline into the past directly on
        # the controller's own ground-truth map, rather than monkeypatching
        # the global `time.monotonic` -- Textual's own event loop/animation
        # scheduling depends on real monotonic time too, and freezing/
        # jumping it out from under a *running* app hangs the test.
        controller = console._ensure_console_chat_controller()
        controller._cache_warm_until[session_id] = time.monotonic() - 1.0

        # Simulate one TTL-timer tick without waiting 10 real seconds --
        # the timer's callback IS `_sync_console_cost_chip` itself.
        console._sync_console_cost_chip()
        await pilot.pause()

        assert context_spend_for_test(console)._console_cost_cache_state == ConsoleCacheState.EXPIRED
        state = context_spend_for_test(console)._last_console_cost_state
        assert state is not None
        assert state.cold is True
        assert context_spend_for_test(console)._console_cost_ttl_timer is None

        # TASK-35160: the expired FACT stays on the cost state (asserted
        # above); the chip-era "cold" class flattened into dim, non-alert.
        segment = _cost_segment(console)
        assert segment.alert is False
        assert segment.dim is True
        assert _strip(console).segment_visible("cost") is True


# --- (f) fingerprint recompute is skipped while STREAMING -------------------


@pytest.mark.asyncio
async def test_fingerprint_recompute_is_skipped_while_streaming():
    gateway = _AnthropicWaitingGateway()
    app = _build_test_app()
    _configure_anthropic_ready_console(app)
    app.console_provider_gateway_factory = lambda: gateway
    host = ConsoleHarness(app)

    async with host.run_test(size=(200, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("hello")
        console.query_one("#console-send-message", Button).press()
        await asyncio.wait_for(gateway.started.wait(), timeout=_ASYNC_SETTLE_TIMEOUT)
        await _wait_for_visible_text(console, pilot, "partial", timeout=_ASYNC_SETTLE_TIMEOUT)

        store = console._ensure_console_chat_store()
        session_id = store.active_session_id
        controller = console._ensure_console_chat_controller()
        assert controller.run_state_for(session_id).status is ConsoleRunStatus.STREAMING

        before_memo = context_spend_for_test(console)._console_cost_fp_revisions.get(session_id)

        settings = store.session_settings(session_id)
        assert settings is not None
        store.replace_session_settings(
            session_id,
            replace(settings, system_prompt="bumped-while-streaming"),
        )
        bumped_revision = store.payload_revision(session_id)

        context_spend_for_test(console)._build_console_cost_state()

        assert context_spend_for_test(console)._console_cost_fp_revisions.get(session_id) == before_memo
        assert context_spend_for_test(console)._console_cost_fp_revisions.get(session_id) != bumped_revision

        gateway.release.set()
        await _wait_for_visible_text(console, pilot, "partial done", timeout=_ASYNC_SETTLE_TIMEOUT)


# --- Breakdown modal ----------------------------------------------------


@pytest.mark.asyncio
async def test_cost_chip_press_opens_the_breakdown_modal():
    """task-8: the cost chip now opens the shared Conversation Inspector
    (not the retired standalone cost modal, deleted in task-10), starting
    on its Costs tab -- copies this file's existing chip-press driver
    verbatim, only the pushed-modal assertion changes."""
    gateway = _AnthropicCostGateway(PRICED_USAGE, reply="the priced answer")
    app = _build_test_app()
    _configure_anthropic_ready_console(app)
    app.console_provider_gateway_factory = lambda: gateway
    host = ConsoleHarness(app)

    async with host.run_test(size=(200, 48)) as pilot:
        console = host.screen_stack[-1]
        await _send_and_settle(console, pilot, "hello", "the priced answer")

        # The cost segment sits last on the status line (dossier §1c/§1f) --
        # at a modest terminal width it can sit past the visible edge, so
        # drive activation the same way the strip's own keyboard path does
        # (`action_open_segment("cost")` posts the same
        # ``ConsoleCostChip.ConsoleCostChipPressed`` the click posts) rather
        # than a real `pilot.click`, which would need an unrealistically wide
        # screen to guarantee the segment is on-screen.
        console.query_one("#console-status-text", ConsoleStatusText).action_open_segment("cost")
        await pilot.pause()

        from tldw_chatbook.Widgets.Console.console_conversation_inspector import (
            TAB_COSTS,
            ConsoleConversationInspector,
        )

        assert await until(
            lambda: isinstance(host.screen, ConsoleConversationInspector),
            _ASYNC_SETTLE_TIMEOUT,
        )
        modal = host.screen
        await _wait_for_selector(modal, pilot, "#console-inspector-tabs")
        tabs = modal.query_one("#console-inspector-tabs")
        assert await until(lambda: tabs.active == TAB_COSTS, _ASYNC_SETTLE_TIMEOUT)
        modal_text = _visible_text(modal)
        assert "Conversation Inspector" in modal_text
        assert "Total" in modal_text


# --- Per-session state isolation across session tabs -------------------


@pytest.mark.asyncio
async def test_cost_chip_state_isolated_across_session_tabs():
    """Design spec's PR3 testing checklist item: "per-session state
    isolation across session tabs."

    Two native Console sessions with different cost profiles -- A gets a
    priced send and B has zero spend. Switch between them through
    ``_activate_native_console_session``, the same shared tab-click/Ctrl+K/
    Alt+1..9 activation entry point already exercised by
    ``test_switch_between_resumed_sessions_refreshes_stale_workspace_scope``
    (Tests/UI/test_console_scope_row.py) and
    ``test_activate_native_console_session_clears_stale_drilldown``
    (Tests/UI/test_console_agent_rail.py) -- never a raw store mutation.

    ``store.create_session`` activates the session it creates, so B is
    already the active session immediately after creation; calling the
    activation helper with B's own id right then would no-op (its sync
    branch only runs when the requested id differs from the CURRENT active
    session -- see its docstring). The two transitions this test actually
    needs to prove -- "switching TO B shows B's state" and "switching BACK
    to A restores A's state, not a ghost of B's" -- both require a real
    active-session change, so the sequence below hops B -> A -> B -> A,
    each hop through the real entry point.
    """
    gateway = _AnthropicCostGateway(PRICED_USAGE, reply="priced on A")
    app = _build_test_app()
    _configure_anthropic_ready_console(app)
    app.console_provider_gateway_factory = lambda: gateway
    host = ConsoleHarness(app)

    async with host.run_test(size=(200, 48)) as pilot:
        console = host.screen_stack[-1]
        store = console._ensure_console_chat_store()

        session_a = console._session._active_native_console_session()
        assert session_a is not None
        await _send_and_settle(console, pilot, "hello", "priced on A")
        await _sync_console_control_bar_now(console)
        state_a = context_spend_for_test(console)._last_console_cost_state
        assert state_a is not None and "Current $0.006 ·" in state_a.label
        revision_a = context_spend_for_test(console)._console_cost_fp_revisions.get(session_a.id)
        assert revision_a is not None

        session_b = store.create_session(title="Session B")
        assert store.active_session_id == session_b.id

        # Hop 1: B (active from creation) -> back to A, through the real
        # switch entry point -- proves restoring an EXISTING session's
        # state on the very first real activation isn't a ghost of
        # whatever the chip last happened to show.
        await console._session._activate_native_console_session(session_a.id)
        await _sync_console_control_bar_now(console)
        assert console._session._active_native_console_session().id == session_a.id
        assert "Current $0.006 ·" in _cost_segment(console).label

        # Hop 2: A -> B -- the "switching TO B shows B's state" case.
        await console._session._activate_native_console_session(session_b.id)
        await _sync_console_control_bar_now(console)
        assert console._session._active_native_console_session().id == session_b.id
        state_b = context_spend_for_test(console)._last_console_cost_state
        assert state_b is not None
        assert "Current $0.00 · On next send —" in state_b.label

        # Hop 3: B -> A again. Check the billed amount on the rendered
        # chip while the context estimate refreshes independently.
        await console._session._activate_native_console_session(session_a.id)
        await _sync_console_control_bar_now(console)
        assert console._session._active_native_console_session().id == session_a.id
        assert "Current $0.006 ·" in _cost_segment(console).label

        # Fingerprint/revision memos are keyed per session and must not
        # cross-contaminate: both ids present as distinct dict keys, and
        # A's own entry is exactly what it was right after the original
        # send -- visiting B in between never touched it.
        assert session_a.id in context_spend_for_test(console)._console_cost_fp_revisions
        assert session_b.id in context_spend_for_test(console)._console_cost_fp_revisions
        assert session_a.id != session_b.id
        assert context_spend_for_test(console)._console_cost_fp_revisions[session_a.id] == revision_a


@pytest.mark.asyncio
async def test_build_console_cost_state_includes_a_survivors_post_turn_spend():
    """PR3a-1 Task 6b (audit F3): the money a child billed AFTER its turn's
    usage was attached reaches the chip.

    It is not on the message row and will not be until PR 3a-2's
    last-child-done re-attach, so the chip's existing unpriced sub-agent
    line is where it is named instead of vanishing. Overrides the
    controller seam directly, exactly as the sibling fleet-token test does,
    so this pins the ONE new thing: that `_build_console_cost_state` reads
    and forwards it.
    """
    app = _build_test_app()
    _configure_anthropic_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(200, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-status-text")

        await _settle_successful_full(console, pilot)
        await _sync_console_control_bar_now(console)
        baseline = context_spend_for_test(console)._last_console_cost_state
        assert baseline is not None
        assert "Sub-agents:" not in baseline.tooltip

        controller = console._ensure_console_chat_controller()
        assert controller is not None
        controller.unattributed_fleet_tokens = lambda session_id: 1300

        await _sync_console_control_bar_now(console)
        state = context_spend_for_test(console)._last_console_cost_state
        assert state is not None
        assert "Sub-agents: 1.3k tok (not priced)" in state.tooltip


# --- Current-versus-next-send ownership ------------------------------------


@pytest.mark.asyncio
async def test_blank_draft_has_exact_zero_current_and_no_next_send():
    app = _build_test_app()
    _configure_anthropic_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(200, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        await _sync_console_control_bar_now(console)  # Refused until the config is read.

        state = context_spend_for_test(console)._build_console_cost_state()
        assert state is not None
        assert "Current $0.00 · On next send —" in state.label


@pytest.mark.asyncio
async def test_first_send_draft_changes_next_send_without_changing_current():
    app = _build_test_app()
    _configure_anthropic_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(200, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")

        console._session._apply_console_session_system_prompt(
            "You are a thorough assistant. " * 5
        )
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("hello, this is my first message")
        await _settle_successful_full(console, pilot)
        await _sync_console_control_bar_now(console)

        state = context_spend_for_test(console)._last_console_cost_state
        assert state is not None
        assert "Current $0.00" in state.label
        assert "On next send ~+$" in state.label
        assert "thorough assistant" not in state.label


@pytest.mark.asyncio
async def test_live_draft_increases_context_fullness():
    app = _build_test_app()
    _configure_anthropic_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(200, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")

        console._sync_console_settings_summary()
        before = context_spend_for_test(console)._last_console_context_control_state.request_tokens

        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("just a draft " * 10_000)
        console._sync_console_settings_summary()

        assert context_spend_for_test(console)._last_console_context_control_state.request_tokens > before


@pytest.mark.asyncio
async def test_followup_draft_does_not_change_completed_current_spend():
    gateway = _AnthropicCostGateway(PRICED_USAGE, reply="the priced answer")
    app = _build_test_app()
    _configure_anthropic_ready_console(app)
    app.console_provider_gateway_factory = lambda: gateway
    host = ConsoleHarness(app)

    async with host.run_test(size=(200, 48)) as pilot:
        console = host.screen_stack[-1]
        await _send_and_settle(console, pilot, "hello", "the priced answer")

        before = context_spend_for_test(console)._build_console_cost_state()
        assert before is not None

        # Everything the fold-in would count, queued behind a finished reply:
        # none of it may leak into the conversation's running total.
        console._session._apply_console_session_system_prompt(
            "You are a thorough assistant. " * 20
        )
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("a queued follow-up message " * 100)

        after = context_spend_for_test(console)._build_console_cost_state()
        assert after is not None

        def _tokens_line(state):
            return next(
                line
                for line in state.tooltip.splitlines()
                if line.startswith("Tokens:")
            )

        assert _tokens_line(after) == _tokens_line(before)
        assert (
            after.label.partition(" · On next send")[0]
            == before.label.partition(" · On next send")[0]
        )
        assert "On next send ~+$" in after.label


@pytest.mark.asyncio
async def test_console_next_send_token_estimate_counts_context_not_just_draft():
    """task-25836: the estimate wired into the inspector's Next Send header
    must count the assembled payload (system prompt + draft turn), not the
    draft text alone -- the first-message case where the gap is largest."""
    from tldw_chatbook.Chat.console_chat_models import ConsoleContextSnapshot
    from tldw_chatbook.Chat.console_configuration_preparation import publish_cold_skill_trust
    from tldw_chatbook.Utils.token_counter import estimate_tokens

    app = _build_test_app()
    _configure_anthropic_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(200, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        controller = console._ensure_console_chat_controller()
        store = controller.store
        session_id = (
            store.active_session_id or store.ensure_session(title="First message").id
        )
        console._session._apply_console_session_system_prompt(
            "You are a thorough assistant. " * 5
        )
        await pilot.pause()

        await publish_cold_skill_trust(app)
        snapshot = await controller.build_context_snapshot(
            draft="hello there", session_id=session_id
        )
        estimate = context_spend_for_test(console)._console_next_send_token_estimate(snapshot)

        draft_only = estimate_tokens("hello there", "", "")
        assert estimate is not None
        assert estimate > draft_only

        degraded = ConsoleContextSnapshot(
            current_messages=[], next_send_payload={"error": "boom"}
        )
        assert context_spend_for_test(console)._console_next_send_token_estimate(degraded) is None


# --- Qodo review fixes (task-25836 round 2) ---------------------------------


@pytest.mark.asyncio
async def test_historical_text_without_a_draft_is_not_sendable():
    app = _build_test_app()
    _configure_anthropic_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(200, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        await _sync_console_control_bar_now(console)  # Refused until the config is read.
        store = console._ensure_console_chat_store()
        session_id = store.active_session_id

        store.append_message(
            session_id,
            role=ConsoleMessageRole.USER,
            content="already sent",
        )
        console._sync_console_settings_summary()
        await _sync_console_control_bar_now(console)
        state = context_spend_for_test(console)._last_console_cost_state
        assert state is not None
        assert "On next send —" in state.label


@pytest.mark.asyncio
async def test_seeded_leading_assistant_greeting_counts_in_context_not_current():
    app = _build_test_app()
    _configure_anthropic_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(200, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        await _sync_console_control_bar_now(console)  # Refused until the config is read.
        store = console._ensure_console_chat_store()
        session_id = store.active_session_id
        console._sync_console_settings_summary()
        before = context_spend_for_test(console)._last_console_context_control_state.request_tokens
        store.append_message(
            session_id,
            role=ConsoleMessageRole.ASSISTANT,
            content="A long seeded greeting. " * 2_000,
        )
        console._sync_console_settings_summary()
        await _sync_console_control_bar_now(console)
        state = context_spend_for_test(console)._last_console_cost_state

        assert context_spend_for_test(console)._last_console_context_control_state.request_tokens > before
        assert state is not None
        assert "Current $0.00" in state.label


@pytest.mark.asyncio
async def test_idle_draft_edit_burst_coalesces_one_cost_refresh(monkeypatch, record_property):
    import json
    import sys
    from collections import Counter

    from tldw_chatbook.UI.Console_Modules.console_spend_projection import (
        _CheckedDisplayRefused,
    )

    app = _build_test_app()
    _configure_anthropic_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(200, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        # The attach reconcile's on_screen_resume refreshes the chip once and
        # queues more work; let the attach end and the Console's queue drain
        # first, or it races into the watched window (unattributed).
        await console_attach_ended(console)
        calls = Counter()
        refused = Counter()

        def counted(label, refresh):
            def run():
                try:
                    refresh()
                except _CheckedDisplayRefused:
                    refused[label] += 1  # Started, but its display had expired.
                    raise

            return Mock(side_effect=run)

        summary_refresh = counted("summary", console._sync_console_settings_summary)
        cost_refresh = counted("cost", console._sync_console_cost_chip)
        monkeypatch.setattr(console, "_sync_console_settings_summary", summary_refresh)
        monkeypatch.setattr(console, "_sync_console_cost_chip", cost_refresh)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        draft_owner = console._console_draft_spend_refresh
        refresh_code = type(draft_owner).refresh.__code__
        # A config check over a second old hands the summary to the coalesced
        # whole-Console replay instead of painting it here.
        sync_summary = draft_owner.sync_settings_summary
        handed_over = []
        painted_before = []

        def summaries_painted():
            return summary_refresh.call_count - refused["summary"]

        def summary_or_handover():
            painted = calls[("summary", "timer")]
            # Cleared for this synchronous call, so a replay owed for another
            # reason does not count as this call's handover.
            owed = getattr(
                console, "_console_control_bar_replay_whole_sync", False
            )
            console._console_control_bar_replay_whole_sync = False
            sync_summary()
            handed = console._console_control_bar_replay_whole_sync
            console._console_control_bar_replay_whole_sync = owed or handed
            if calls[("summary", "timer")] == painted:
                handed_over.append(handed)
                painted_before.append(summaries_painted())

        monkeypatch.setattr(draft_owner, "sync_settings_summary", summary_or_handover)
        callbacks = {
            type(console)._sync_console_settings_summary.__code__: "summary",
            type(console)._sync_console_cost_chip.__code__: "cost",
        }
        # Unwrapped: a decorated owner's own __code__ is its decorator's
        # wrapper (retry_after_config_rebuild's, shared and self-less).
        ordinary = {
            inspect.unwrap(getattr(type(console), name)).__code__: name
            for name in (
                "_poll_console_credential_readiness",
                "_sync_console_control_bar_under_config",
                "_sync_console_rail_and_controls",
                "_sync_native_console_chat_ui",
                "_sync_console_identity_surfaces",
            )
        }
        rows = []
        errors = []
        monitor = sys.monitoring
        slot = next(
            number for number in range(5, 0, -1)
            if number != monitor.DEBUGGER_ID and monitor.get_tool(number) is None
        )
        monitor.use_tool_id(slot, "draft-spend-callback-ancestry")

        def returned(code, offset, value):
            try:
                frame = sys._getframe()
                while frame is not None and frame.f_code is not code:
                    frame = frame.f_back
                assert frame is not None
                if code is refresh_code:
                    assert frame.f_locals["self"] is draft_owner
                    calls["refresh_completed"] += 1
                    return
                assert frame.f_locals["self"] is console
                parent = frame.f_back
                ancestry = []
                while parent is not None:
                    ancestry.append(parent.f_code.co_qualname)
                    if parent.f_code is refresh_code:
                        assert parent.f_locals["self"] is draft_owner
                        owner = "timer"
                        break
                    if parent.f_code in ordinary:
                        assert parent.f_locals["self"] is console
                        owner = ordinary[parent.f_code]
                        break
                    parent = parent.f_back
                else:
                    raise AssertionError("unattributed spend callback")
                label = callbacks[code]
                calls[(label, owner)] += 1
                rows.append({"callback": label, "owner": owner, "ancestry": ancestry})
            except BaseException as error:  # noqa: BLE001 - passive observer never interrupts the original callback.
                errors.append(type(error).__name__ + ": " + str(error))

        watched = (*callbacks, refresh_code)
        try:
            monitor.register_callback(slot, monitor.events.PY_RETURN, returned)
            for code in watched:
                monitor.set_local_events(slot, code, monitor.events.PY_RETURN)
            composer.load_draft("first")
            composer.load_draft("second")
            composer.load_draft("final forecast " * 1_000)
            for _ in range(100):
                await pilot.pause(0.01)
                if calls["refresh_completed"]:
                    break
        finally:
            for code in watched:
                monitor.set_local_events(slot, code, 0)
            monitor.register_callback(slot, monitor.events.PY_RETURN, None)
            monitor.free_tool_id(slot)
            record_property("actual_draft_spend_callbacks", json.dumps({"rows": rows, "errors": errors}))

        assert monitor.get_tool(slot) is None
        assert not errors
        assert calls["refresh_completed"] == 1
        assert calls[("summary", "timer")] + len(handed_over) == 1
        assert all(handed_over), "the summary was neither painted nor handed over"
        assert calls[("cost", "timer")] == 1
        assert summary_refresh.call_count - refused["summary"] == sum(count for key, count in calls.items() if isinstance(key, tuple) and key[0] == "summary")
        assert cost_refresh.call_count - refused["cost"] == sum(count for key, count in calls.items() if isinstance(key, tuple) and key[0] == "cost")
        assert console._console_draft_spend_refresh.timer is None
        await _wait_for_visible_text(
            console, pilot, "On next send ~+$", timeout=_ASYNC_SETTLE_TIMEOUT
        )
        if handed_over:
            assert await until(
                lambda: summaries_painted() > painted_before[0], _ASYNC_SETTLE_TIMEOUT
            ), "the summary was never repainted after the handover"


@pytest.mark.asyncio
async def test_active_edit_cancels_an_already_armed_idle_cost_timer(monkeypatch):
    app = _build_test_app()
    _configure_anthropic_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(200, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        # TASK-38690: watch the timer's own callback. The credential poll and
        # the native UI tick also call the summary and cost syncs, so mocks on
        # those failed this test with the timer already cancelled. The long
        # delay keeps the timer from firing before the edit's handler runs.
        refresh = console._console_draft_spend_refresh
        refresh_callback = Mock()
        monkeypatch.setattr(type(refresh), "refresh", refresh_callback)
        monkeypatch.setattr(refresh, "delay_seconds", 60.0)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("arm while idle")
        await pilot.pause(0.01)
        assert refresh.timer is not None

        controller = console._ensure_console_chat_controller()
        session_id = console._ensure_console_chat_store().active_session_id
        controller._set_run_state(
            ConsoleRunState(ConsoleRunStatus.VALIDATING, "Validating provider."),
            session_id=session_id,
        )
        composer.load_draft("edit after send starts")
        deadline = time.monotonic() + _ASYNC_SETTLE_TIMEOUT
        while refresh.timer is not None and time.monotonic() < deadline:
            await pilot.pause(0.01)

        assert refresh.timer is None
        refresh_callback.assert_not_called()


@pytest.mark.asyncio
async def test_keyboard_send_cancels_idle_refresh_before_run_starts(monkeypatch):
    gateway = _AnthropicReadinessWaitingGateway()
    app = _build_test_app()
    _configure_anthropic_ready_console(app)
    app.console_provider_gateway_factory = lambda: gateway
    host = ConsoleHarness(app)

    async with host.run_test(size=(200, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        refresh = console._console_draft_spend_refresh
        refresh_callback = Mock()
        monkeypatch.setattr(type(refresh), "refresh", refresh_callback)
        # TASK-38690: under load the send's dispatch can start after the
        # production 0.2 s delay; only the dispatch may clear this timer.
        monkeypatch.setattr(refresh, "delay_seconds", 60.0)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.focus()
        composer.load_draft("send before debounce fires")
        await pilot.pause(0.01)
        assert refresh.timer is not None

        await pilot.press("enter")
        await asyncio.wait_for(gateway.resolving.wait(), timeout=_ASYNC_SETTLE_TIMEOUT)

        # No draft assertion: since ADR-230 (2026-10-31) the pressed draft
        # stays in the composer until the turn's durable acceptance, which
        # comes after this held resolve.
        assert refresh.timer is None
        refresh_callback.assert_not_called()

        gateway.release.set()
        # The reply took over the 4 s default at load ~60 (TASK-38690).
        await _wait_for_visible_text(
            console, pilot, "ready answer", timeout=_ASYNC_SETTLE_TIMEOUT
        )


@pytest.mark.asyncio
async def test_refused_send_cancels_idle_refresh_and_next_idle_edit_rearms(monkeypatch):
    app = _build_test_app()
    _configure_anthropic_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(200, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        refresh = console._console_draft_spend_refresh
        callback = Mock(wraps=refresh.refresh)
        monkeypatch.setattr(type(refresh), "refresh", callback)
        monkeypatch.setattr(
            console._prompt_queue,
            "_blocked_reason_accessor",
            lambda: "test send refused",
        )
        composer.load_draft("kept refused draft")
        await pilot.pause(0.01)
        assert refresh.timer is not None

        assert (
            await console._dispatch_console_draft_send(
                composer.draft_text(),
                session_id=console._console_visible_send_session_id(),
            )
            is False
        )
        assert composer.draft_text() == "kept refused draft"
        assert refresh.timer is None
        callback.assert_not_called()

        composer.load_draft("edited after refusal")
        await pilot.pause(0.01)
        assert refresh.timer is not None
        for _ in range(100):
            await pilot.pause(0.01)
            if callback.call_count:
                break
        callback.assert_called_once()
        assert refresh.timer is None


@pytest.mark.asyncio
async def test_runtime_custody_cancels_before_validating_and_leaves_other_chat_idle(
    monkeypatch,
):
    app = _build_test_app()
    _configure_anthropic_ready_console(app)
    host = ConsoleHarness(app)
    release = asyncio.Event()
    entered = asyncio.Event()

    async with host.run_test(size=(200, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        store = console._ensure_console_chat_store()
        controller = console._ensure_console_chat_controller()
        runtime = console._console_runtime()
        source_id = store.active_session_id
        assert runtime.has_custodied_turns() is False
        assert runtime.has_custodied_turns(source_id) is False

        async def hold_before_controller(record, **kwargs):
            entered.set()
            await release.wait()
            return None

        monkeypatch.setattr(runtime, "_run_custodied_turn", hold_before_controller)
        refresh = console._console_draft_spend_refresh
        normal_delay = refresh.delay_seconds
        monkeypatch.setattr(refresh, "delay_seconds", 60.0)
        callback = Mock(wraps=refresh.refresh)
        monkeypatch.setattr(type(refresh), "refresh", callback)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("runtime admitted before validating")
        assert await until(lambda: refresh.timer is not None, _ASYNC_SETTLE_TIMEOUT), (
            "Source draft did not schedule a spend refresh"
        )
        console.query_one("#console-send-message", Button).press()
        await asyncio.wait_for(entered.wait(), timeout=_ASYNC_SETTLE_TIMEOUT)
        await pilot.pause(0.3)
        assert controller.run_state_for(source_id).status is ConsoleRunStatus.IDLE
        assert runtime.has_custodied_turns() is True
        assert runtime.has_custodied_turns(source_id) is True
        assert refresh.timer is None
        callback.assert_not_called()
        turn_id = next(iter(runtime._turn_custody))
        monkeypatch.setattr(refresh, "delay_seconds", normal_delay)

        other = store.create_session(
            title="Other idle chat", settings=store.session_settings(source_id), activate=False
        )
        await console._session._activate_native_console_session(other.id)
        assert runtime.has_custodied_turns(other.id) is False
        assert runtime.has_custodied_turns() is True
        await pilot.pause()
        assert await until(lambda: refresh.timer is None, _ASYNC_SETTLE_TIMEOUT), (
            "The tab switch left a spend refresh pending"
        )
        switch_callbacks = callback.call_count
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("other chat forecast")
        assert await until(
            lambda: callback.call_count > switch_callbacks and refresh.timer is None,
            _ASYNC_SETTLE_TIMEOUT,
        ), "The idle chat did not complete its spend refresh"
        assert refresh.timer is None

        release.set()
        await runtime.wait_for_turn(turn_id)
        await pilot.pause()
        assert runtime.has_custodied_turns() is False
        assert runtime.has_custodied_turns(source_id) is False


@pytest.mark.asyncio
async def test_unaccepted_predispatch_echo_is_visible_but_excluded_from_context_and_current():
    gateway = _AnthropicReadinessWaitingGateway()
    app = _build_test_app()
    _configure_anthropic_ready_console(app)
    app.console_provider_gateway_factory = lambda: gateway
    host = ConsoleHarness(app)

    async with host.run_test(size=(200, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("slow readiness request")
        console._sync_console_settings_summary()
        before_tokens = context_spend_for_test(console)._last_console_context_control_state.request_tokens

        console.query_one("#console-send-message", Button).press()
        await asyncio.wait_for(gateway.resolving.wait(), timeout=_ASYNC_SETTLE_TIMEOUT)
        console._sync_console_settings_summary()
        state = context_spend_for_test(console)._build_console_cost_state()

        # Unaccepted owners stay visible but cannot enter request or billed history.
        assert before_tokens > 0
        store = console._ensure_console_chat_store()
        session_id = store.active_session_id
        controller = console._ensure_console_chat_controller()
        assert (
            controller.run_state_for(session_id).status is ConsoleRunStatus.VALIDATING
        )
        assert any(
            row.role is ConsoleMessageRole.USER
            and row.content == "slow readiness request"
            for row in store.messages_for_session(session_id)
        )
        # TASK-38690: since ADR-230 (2026-10-31) the pressed draft stays in
        # the composer until durable acceptance, so the estimate still counts
        # it once as the draft. A counted echo would add it a second time.
        assert composer.draft_text() == "slow readiness request"
        assert (
            context_spend_for_test(console)._last_console_context_control_state.request_tokens
            == before_tokens
        )
        assert state is not None
        assert "Current $0.00" in state.label

        gateway.release.set()
        # The reply took over the 4 s default at load ~60 (TASK-38690).
        await _wait_for_visible_text(
            console, pilot, "ready answer", timeout=_ASYNC_SETTLE_TIMEOUT
        )


@pytest.mark.asyncio
async def test_dispatched_echo_keeps_context_full_and_current_frozen():
    gateway = _AnthropicWaitingGateway()
    app = _build_test_app()
    _configure_anthropic_ready_console(app)
    app.console_provider_gateway_factory = lambda: gateway
    host = ConsoleHarness(app)

    async with host.run_test(size=(200, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("keep current frozen")
        console._sync_console_settings_summary()
        before_tokens = context_spend_for_test(console)._last_console_context_control_state.request_tokens
        console.query_one("#console-send-message", Button).press()

        await asyncio.wait_for(gateway.started.wait(), timeout=_ASYNC_SETTLE_TIMEOUT)
        console._sync_console_settings_summary()
        state = context_spend_for_test(console)._build_console_cost_state()

        assert (
            context_spend_for_test(console)._last_console_context_control_state.request_tokens >= before_tokens
        )
        assert state is not None
        assert "Current $0.00" in state.label

        gateway.release.set()
        await _wait_for_visible_text(console, pilot, "partial done", timeout=_ASYNC_SETTLE_TIMEOUT)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "excluded", ["failed", "assistant", "missing-data", "nonvision", "unaccepted"]
)
async def test_excluded_historical_media_keeps_next_send_priced(monkeypatch, excluded):
    from types import SimpleNamespace
    from tldw_chatbook.Chat.console_turn_preparation import ConsoleTurnPreparationState

    from tldw_chatbook.Chat.console_configuration_preparation import publish_cold_skill_trust

    app = _build_test_app()
    _configure_anthropic_ready_console(app)
    host = ConsoleHarness(app)
    async with host.run_test(size=(200, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        await console_attach_ended(console)
        await publish_cold_skill_trust(app)
        store = console._ensure_console_chat_store()
        session_id = store.active_session_id
        store.append_message(session_id, role=ConsoleMessageRole.USER, content="prior")
        message = store.append_message(
            session_id,
            role=ConsoleMessageRole.ASSISTANT
            if excluded == "assistant"
            else ConsoleMessageRole.USER,
            content="image row",
            attachments=(
                MessageAttachment(
                    None if excluded == "missing-data" else b"pixels",
                    "image/png",
                    "history.png",
                    0,
                ),
            ),
        )
        if excluded == "failed":
            store.mark_message_send_blocked(message.id)
        controller = console._ensure_console_chat_controller()
        if excluded == "nonvision":
            configuration = controller.resolve_turn_configuration_snapshot(session_id)
            monkeypatch.setattr(
                controller,
                "resolve_turn_configuration_snapshot",
                lambda _id: replace(
                    configuration,
                    capabilities={**configuration.capabilities, "vision": False},
                ),
            )
        # Undone before the app closes: the stand-in below has no
        # preparation_id, so shutdown would fail on it and keep the Console
        # execution lock, and every later test would find it busy.
        with monkeypatch.context() as patch:
            if excluded == "unaccepted":
                patch.setattr(
                    store,
                    "preparation_for_session",
                    lambda _id: SimpleNamespace(
                        transient_user_message_id=message.id,
                        state=ConsoleTurnPreparationState.PREPARING,
                    ),
                )
            patch.setattr(
                controller,
                "_provider_message_payloads",
                Mock(side_effect=AssertionError("serialized media")),
            )
            console.query_one("#console-native-composer", ConsoleComposerBar).load_draft(
                "follow up " * 500
            )
            console._sync_console_settings_summary()
            await _sync_console_control_bar_now(console)
            state = context_spend_for_test(console)._last_console_cost_state
            assert state is not None
            assert _next_send_dollars(state) > 0


@pytest.mark.asyncio
async def test_context_cost_refresh_does_not_materialize_attachment_payloads(
    monkeypatch,
):
    from tldw_chatbook.Chat.console_configuration_preparation import publish_cold_skill_trust

    app = _build_test_app()
    _configure_anthropic_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(200, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        await console_attach_ended(console)
        await publish_cold_skill_trust(app)
        store = console._ensure_console_chat_store()
        store.append_message(
            store.active_session_id,
            role=ConsoleMessageRole.USER,
            content="historical image",
            attachments=(MessageAttachment(b"pixels", "image/png", "history.png", 0),),
        )
        controller = console._ensure_console_chat_controller()
        monkeypatch.setattr(
            controller,
            "_provider_message_payloads",
            Mock(side_effect=AssertionError("serialized provider attachments")),
        )
        console.query_one("#console-native-composer", ConsoleComposerBar).load_draft(
            "text follow-up"
        )

        console._sync_console_settings_summary()
        await _sync_console_control_bar_now(console)
        state = context_spend_for_test(console)._last_console_cost_state

        assert context_spend_for_test(console)._last_console_context_control_state.request_tokens is not None
        assert state is not None
        assert "On next send unavailable" in state.label


@pytest.mark.asyncio
async def test_next_send_estimate_gates_staged_evidence_on_session():
    """Qodo finding 4: staged evidence belongs to the ACTIVE session; an
    estimate captured for a different session must not splice it in."""
    from tldw_chatbook.Chat.citation_evidence_models import (
        EvidenceBundle,
        EvidenceReference,
    )
    from tldw_chatbook.Chat.console_chat_models import ConsoleContextSnapshot
    from tldw_chatbook.Chat.console_live_work import ConsoleLiveWorkLaunch

    app = _build_test_app()
    _configure_anthropic_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(200, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        store = console._ensure_console_chat_store()

        big_reference = EvidenceReference(
            evidence_id="S1",
            source_id="media-1",
            source_type="media",
            title="Big corpus",
            snippet="staged evidence text " * 5_000,
            authority_label="local",
            status="available",
            source_owner="local",
        )
        bundle = EvidenceBundle(
            bundle_id="bundle-gate",
            query="question",
            source="Library Search/RAG",
            references=(big_reference,),
        )
        launch = ConsoleLiveWorkLaunch.from_values(
            source="Library Search/RAG",
            title="Library Search/RAG retrieval",
            payload={"query": "question", "evidence_bundle": bundle.to_payload()},
            status="staged",
        )
        console._retrieval._stage_console_library_rag_launch(launch)
        await pilot.pause()

        snapshot = ConsoleContextSnapshot(
            current_messages=[],
            next_send_payload={
                "messages": [{"role": "user", "content": "hello"}],
            },
        )
        active_id = store.active_session_id
        with_staging = context_spend_for_test(console)._console_next_send_token_estimate(
            snapshot, session_id=active_id
        )
        without_staging = context_spend_for_test(console)._console_next_send_token_estimate(
            snapshot, session_id="a-different-session"
        )

        assert with_staging is not None and without_staging is not None
        assert with_staging > without_staging


# --- TASK-28229: the provider's remaining rate limit, last info line --------


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_cost_tooltip_ends_its_info_with_the_providers_rate_limit():
    """The line sits after the next-send estimate, above the Inspector hint,
    and only once the session's provider has reported one."""
    from types import SimpleNamespace

    from tldw_chatbook.Utils import egress

    egress._LATEST_RATE_LIMITS.clear()
    gateway = _AnthropicCostGateway(PRICED_USAGE, reply="the priced answer")
    app = _build_test_app()
    _configure_anthropic_ready_console(app)
    app.console_provider_gateway_factory = lambda: gateway
    host = ConsoleHarness(app)
    try:
        async with host.run_test(size=(200, 48)) as pilot:
            console = host.screen_stack[-1]
            await _send_and_settle(
                console, pilot, "hello", "the priced answer", timeout=30.0
            )
            assert "Rate limit" not in context_spend_for_test(console)._build_console_cost_state().tooltip

            # What the gateway's capture scope does on a real Anthropic reply.
            with egress.capture_rate_limits_for("anthropic"):
                egress._record_rate_limit_headers(
                    SimpleNamespace(
                        headers={
                            "anthropic-ratelimit-requests-limit": "50",
                            "anthropic-ratelimit-requests-remaining": "49",
                        }
                    )
                )
            lines = context_spend_for_test(console)._build_console_cost_state().tooltip.splitlines()
            assert lines[-1].startswith("Open Conversation Inspector")
            assert lines[-2].startswith("Rate limit at ")
            assert lines[-2].endswith(": 49/50 requests left")
            assert any(line.startswith("On next send") for line in lines[:-2])
    finally:
        egress._LATEST_RATE_LIMITS.clear()
