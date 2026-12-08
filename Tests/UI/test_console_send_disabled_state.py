"""TASK-2154.6 (FR-04, DS-07): Send's real disabled state + persistent reason.

Before this task Send was never Textual-``disabled`` -- the blocked state was
conveyed only via CSS classes and a hover tooltip (and an empty draft got no
tooltip at all), while the ``#console-send-disabled-reason`` Static stayed
permanently ``display:none``. These tests pin the new contract:

- Send is genuinely disabled whenever setup/pre-acceptance/full-queue state
  blocks dispatch or the draft is empty, and becomes Queue once an accepted
  turn can own the next prompt.
- The blocked/empty reason is perceivable WITHOUT hover: the reason strip
  renders inline (the 1fr draft yields the cells; the strip never adds
  height to the one-row composer) and clears immediately.
- The Enter hotkey keeps both of its behaviors: it sends when enabled, and
  it still drives the blocked-attempt feedback (toast + transcript system
  row) while disabled -- ``Button.press()`` no-ops on a disabled control,
  so the key handler dispatches the Pressed handler directly.
- DS-07: the idle Stop button no longer carries an unreachable tooltip.
"""

from __future__ import annotations

from unittest.mock import Mock

import pytest
from textual.widgets import Button, Static

from Tests.private_profile import private_profile_test
from Tests.UI.app_factory import attach_chachanotes_db
from Tests.UI.pump_probe import console_attach_ended
from Tests.UI.test_console_command_composer import _spy_submit_draft
from Tests.UI.test_console_dictation import _mounted_console, _ready_host
from Tests.UI.test_console_native_chat_flow import (
    CapturingGateway,
    _select_llamacpp_console,
    _wait_for_text,
)
from Tests.UI.test_console_regenerate_feedback import GatedGateway
from Tests.UI.test_destination_shells import _build_test_app
from Tests.UI.test_product_maturity_gate1_core_loop_screen_adaptation import (
    ConsoleHarness,
)
from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
from tldw_chatbook.Chat.console_display_state import build_console_disabled_reason
from tldw_chatbook.Widgets.Console import ConsoleComposerBar


async def _wait_for_condition(pilot, predicate, timeout: float = 4.0) -> None:
    """Poll ``predicate`` until it holds, advancing the pilot meanwhile."""
    import time

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        await pilot.pause(0.05)
    assert predicate()


# --- pure copy helper -------------------------------------------------------


def test_disabled_reason_helper_covers_run_blocked_state():
    """A block with no setup copy is an active run; say so with or without a draft."""
    for has_draft in (False, True):
        assert (
            build_console_disabled_reason(
                action_id="send",
                has_draft=has_draft,
                send_blocked=True,
                setup_blocked_reason="",
            )
            == "Send blocked — wait for the active run to finish"
        )
    # Not blocked at all: idle empty-draft nag is retired (ADR-210 Step 1).
    assert (
        build_console_disabled_reason(
            action_id="send", has_draft=False, send_blocked=False
        )
        == ""
    )


# --- widget-level contract ---------------------------------------------------


@pytest.mark.asyncio
@private_profile_test
async def test_empty_draft_disables_send_without_idle_reason_nag(request):
    _app, host = _ready_host()
    async with host.run_test(size=(140, 42)) as pilot:
        console = await _mounted_console(host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        send_button = composer.query_one("#console-send-message", Button)
        reason = composer.query_one("#console-send-disabled-reason", Static)

        await _wait_for_condition(pilot, lambda: send_button.disabled is True)

        assert send_button.disabled is True
        assert reason.display is False
        assert send_button.tooltip == "Type a message to send."


@pytest.mark.asyncio
@private_profile_test
async def test_typing_enables_send_and_keeps_width_stable(request):
    _app, host = _ready_host()
    async with host.run_test(size=(140, 42)) as pilot:
        console = await _mounted_console(host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        send_button = composer.query_one("#console-send-message", Button)
        reason = composer.query_one("#console-send-disabled-reason", Static)

        await _wait_for_condition(pilot, lambda: send_button.disabled is True)

        # AC#3: the very first character clears the disabled state
        # synchronously -- no waiting for the 0.2s UI-sync tick.
        composer.insert_text("h")
        assert send_button.disabled is False
        assert reason.styles.display == "none"
        assert send_button.label.plain == "Send"
        # ADR-210 Step 1: price estimate lives on hover tooltip / status chips,
        # never widening the Send button label with "| $".
        await pilot.hover("#console-send-message")
        assert str(send_button.tooltip).startswith("Next request:")

        # Deleting back to empty disables Send cleanly without an inline idle nag.
        composer.delete_left()
        assert send_button.disabled is True
        assert reason.styles.display == "none"


@pytest.mark.asyncio
@private_profile_test
async def test_setup_block_shows_reason_and_clears_when_unblocked(request, monkeypatch):
    _app, host = _ready_host()
    async with host.run_test(size=(140, 42)) as pilot:
        console = await _mounted_console(host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        send_button = composer.query_one("#console-send-message", Button)
        reason = composer.query_one("#console-send-disabled-reason", Static)

        # Supply the screen's source of truth so its periodic refresh keeps
        # projecting the same blocker instead of overwriting a child-only state.
        from tldw_chatbook.Chat.console_display_state import ConsoleBlockedReason

        # TASK-33621.11: coded as the real readiness codes it; the strip reads
        # the code, never the sentence's words.
        blocker = Mock(
            return_value=ConsoleBlockedReason(
                "Choose a model in Console Settings before sending.",
                code="model_missing",
            )
        )
        monkeypatch.setattr(console, "_console_composer_send_blocker", blocker)
        composer.load_draft("draft ready")
        console._sync_console_composer_action_state(can_save_chatbook=False)
        await pilot.pause(0.1)

        assert send_button.disabled is True
        assert reason.styles.display == "block"
        # TASK-21145 (UAT H-3): a setup blocker carries its own way out —
        # the reason strip appends an "Open setup" action link wired to
        # app.run_setup_wizard.
        assert reason.renderable.plain == (
            "Send blocked — choose a model to continue ›"
        )
        assert not reason.has_class("console-send-disabled-reason-idle")
        assert (
            send_button.tooltip == "Choose a model in Console Settings before sending."
        )

        # Configuring the model unblocks: same sync, blockers cleared.
        blocker.return_value = ""
        console._sync_console_composer_action_state(can_save_chatbook=False)
        await pilot.pause(0.1)

        assert send_button.disabled is False
        assert reason.styles.display == "none"
        assert send_button.label.plain == "Send"
        # ADR-210 Step 1: price estimate lives on hover tooltip / status chips.
        await pilot.hover("#console-send-message")
        assert str(send_button.tooltip).startswith("Next request:")


@pytest.mark.asyncio
@private_profile_test
async def test_active_run_block_shows_wait_reason(request, monkeypatch):
    _app, host = _ready_host()
    # Active runs show Queue + Redirect + Stop + Dictate inline, so protecting the
    # 55% draft floor yields legible inline reason width starting around 146 cols.
    async with host.run_test(size=(160, 42)) as pilot:
        console = await _mounted_console(host, pilot)
        await console_attach_ended(console)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        send_button = composer.query_one("#console-send-message", Button)
        reason = composer.query_one("#console-send-disabled-reason", Static)

        # Keep background screen sync ticks from overwriting this direct
        # widget-level `composer.sync_action_state(...)` projection mid-pause.
        monkeypatch.setattr(
            console, "_sync_console_composer_action_state", lambda *_a, **_kw: None
        )

        composer.load_draft("queued behind the run")
        composer.sync_action_state(
            has_draft=True,
            run_active=True,
            can_save_chatbook=False,
            send_blocked=True,
            setup_blocked_reason="",
        )
        await pilot.pause(0.1)

        assert send_button.disabled is True
        assert reason.styles.display == "block"
        assert (
            reason.renderable.plain
            == "Send blocked — wait for the active run to finish"
        )
        assert (
            send_button.tooltip
            == "Wait for the active Console run to finish before sending."
        )

        # Run finishing clears the block even though the draft never changed.
        composer.sync_action_state(
            has_draft=True,
            run_active=False,
            can_save_chatbook=False,
            send_blocked=False,
            setup_blocked_reason="",
        )
        await pilot.pause(0.1)

        assert send_button.disabled is False
        assert reason.styles.display == "none"


@pytest.mark.asyncio
@private_profile_test
async def test_reason_strip_never_adds_height_to_the_composer_row(request, monkeypatch):
    from tldw_chatbook.Chat.console_display_state import ConsoleBlockedReason

    _app, host = _ready_host()
    async with host.run_test(size=(140, 42)) as pilot:
        console = await _mounted_console(host, pilot)
        await console_attach_ended(console)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        reason = composer.query_one("#console-send-disabled-reason", Static)
        send_button = composer.query_one("#console-send-message", Button)
        expanded = composer.query_one("#console-composer-expanded")

        # Keep background screen sync ticks from overwriting this direct
        # widget-level `composer.sync_action_state(...)` projection mid-pause.
        monkeypatch.setattr(
            console, "_sync_console_composer_action_state", lambda *_a, **_kw: None
        )

        composer.sync_action_state(
            has_draft=False,
            run_active=False,
            can_save_chatbook=False,
            send_blocked=True,
            setup_blocked_reason=ConsoleBlockedReason(
                "Choose a model in Console Settings before sending.",
                code="model_missing",
            ),
        )
        await _wait_for_condition(pilot, lambda: reason.styles.display == "block")
        await pilot.pause(0.2)

        # One-row composer, blocked reason visible: the strip shares the Send row.
        assert expanded.region.height == 1
        assert reason.region.height <= 1
        assert reason.region.y == send_button.region.y


@pytest.mark.asyncio
@private_profile_test
async def test_idle_stop_button_has_no_unreachable_tooltip(request):
    """DS-07: the hidden idle Stop must not carry copy nobody can hover."""
    _app, host = _ready_host()
    async with host.run_test(size=(140, 42)) as pilot:
        console = await _mounted_console(host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        stop_button = composer.query_one("#console-stop-generation", Button)

        assert stop_button.styles.display == "none"
        assert stop_button.tooltip is None

        composer.sync_action_state(
            has_draft=False,
            run_active=True,
            can_save_chatbook=False,
            send_blocked=True,
        )

        # This synchronous widget projection does not start a runtime run.
        # A later app refresh correctly restores the real idle state.

        assert stop_button.styles.display == "block"
        assert stop_button.tooltip == "Stop this tab's run."


# --- Enter hotkey (AC#4) -----------------------------------------------------


@pytest.mark.asyncio
@private_profile_test
async def test_enter_hotkey_still_sends_when_send_is_enabled(request):
    gateway = CapturingGateway()
    app, host = _ready_host()
    attach_chachanotes_db(app)
    app.console_provider_gateway_factory = lambda: gateway

    async with host.run_test(size=(140, 42)) as pilot:
        console = await _mounted_console(host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("enter sends this")
        composer.focus()
        submit_spy = await _spy_submit_draft(console)

        await pilot.press("enter")
        await _wait_for_text(console, pilot, "accepted")

        submit_spy.assert_awaited_once()
        assert submit_spy.await_args.args == ("enter sends this",)
        assert submit_spy.await_args.kwargs["session_id"] == (
            console._ensure_console_chat_store().active_session_id
        )
        assert gateway.sent_messages[-1][-1]["content"] == "enter sends this"


@pytest.mark.asyncio
@private_profile_test
async def test_enter_hotkey_queues_draft_behind_accepted_run(request):
    """An accepted live turn changes Send to Queue and preserves exact text."""
    app = _build_test_app()
    attach_chachanotes_db(app)
    app.chat_api_provider_value = "llama_cpp"
    app.chat_api_model_value = "test-model"
    gateway = GatedGateway()
    app.console_provider_gateway_factory = lambda: gateway
    notify_mock = Mock()
    app.notify = notify_mock
    host = ConsoleHarness(app)

    async with host.run_test(size=(140, 42)) as pilot:
        console = await _mounted_console(host, pilot)
        await _select_llamacpp_console(console)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        send_button = composer.query_one("#console-send-message", Button)
        reason = composer.query_one("#console-send-disabled-reason", Static)

        # Start a held run: draft present, no run yet -- Send is enabled.
        composer.load_draft("stream and hold")
        await pilot.pause(0.1)
        assert send_button.disabled is False
        console.query_one("#console-send-message").press()
        store = console._ensure_console_chat_store()
        await _wait_for_condition(
            pilot,
            lambda: any(
                m.content.startswith("first-chunk")
                for m in store.messages_for_session(store.active_session_id)
                if m.role is ConsoleMessageRole.ASSISTANT
            ),
        )

        try:
            # An empty draft stays disabled, but the action truthfully names
            # the now-available queue path -- and so does the reason beside
            # it (TASK-33625.1: no "Send disabled" next to a Queue button).
            await _wait_for_condition(
                pilot,
                lambda: send_button.disabled and send_button.label.plain == "Queue",
            )
            assert send_button.label.plain == "Queue"
            assert reason.styles.display == "block"
            assert reason.renderable.plain == "Type to queue"

            # A real draft enables Queue; Enter admits the exact text behind
            # the accepted turn through the same dispatcher as the button.
            composer.load_draft("queued behind run")
            composer.focus()
            await pilot.pause(0.1)
            assert send_button.disabled is False
            await pilot.press("enter")

            await _wait_for_condition(
                pilot,
                lambda: (
                    console._ensure_console_chat_controller()
                    .prompt_queue_registry.snapshot(store.active_session_id)
                    .total_count
                    == 1
                ),
            )
            snapshot = console._ensure_console_chat_controller().prompt_queue_registry.snapshot(
                store.active_session_id
            )
            queued = snapshot.entries[0]
            text = console._ensure_console_chat_controller().prompt_queue_registry.read_waiting_text(
                store.active_session_id,
                entry_id=queued.entry_id,
                expected_revision=snapshot.revision,
            )
            assert text.text == "queued behind run"
            assert composer.draft_text() == ""
            assert store.session_draft(store.active_session_id) == ""
        finally:
            gateway.release.set()


# ---------------------------------------------------------------------------
# TASK-21150 item (d): the setup-blocked reason becomes a click-to-open-setup
# action link. Today every reason is a fixed literal from
# build_console_disabled_reason, so interpolating it into a markup string is
# safe *by invariant* — a comment. This pins it mechanically: even a reason
# carrying markup metacharacters must render literally and must not inject
# styling or a second action.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@private_profile_test
async def test_setup_blocked_reason_never_parses_reason_text_as_markup(request):
    _app, host = _ready_host()
    async with host.run_test(size=(140, 42)) as pilot:
        console = await _mounted_console(host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        reason_widget = composer.query_one("#console-send-disabled-reason", Static)

        hostile = "Send blocked — [@click=app.quit]click[/] [bold]x[/bold]"
        await pilot.pause(0.1)
        composer.set_class(True, "console-composer-setup-blocked")
        composer._sync_send_disabled_reason(hostile, muted=False)

        # This synchronous formatting contract must be inspected before the
        # parent can replace the test input with its real setup-state reason.
        rendered = reason_widget.renderable
        plain = rendered.plain if hasattr(rendered, "plain") else str(rendered)
        # The metacharacters survive verbatim — nothing was interpreted.
        assert "[@click=app.quit]" in plain
        assert "[bold]" in plain
        # And the only action link is the one this widget added itself.
        spans = getattr(rendered, "spans", [])
        actions = [s for s in spans if "@click" in str(getattr(s, "style", ""))]
        assert len(actions) <= 1, f"reason text injected extra action(s): {actions}"
        assert all("app.quit" not in str(getattr(s, "style", "")) for s in spans), (
            "reason text injected its own click action"
        )
