"""TDD tests for Task 7: ADR-210 primary-slot morph, unified Dictate ▾, popovers & horizontal floor."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest
from textual.widgets import Button, Static

from Tests.UI.consolidated_css import APP_STYLESHEETS
from Tests.UI.test_console_dictation import _mounted_console, _ready_host
from Tests.UI.test_product_maturity_gate1_core_loop_screen_adaptation import (
    ConsoleHarness,
)
from tldw_chatbook.Chat.console_chat_models import ConsoleRunState, ConsoleRunStatus
from tldw_chatbook.Chat.console_display_state import ConsoleBlockedReason
from tldw_chatbook.Chat.console_raw_cli import RawCliRuntime
from tldw_chatbook.UI.Screens.chat_screen import (
    CONSOLE_FOCUS_TARGETS_BY_PANE,
    ChatScreen,
)
from tldw_chatbook.Widgets.Console import ConsoleComposerBar
from tldw_chatbook.Widgets.glyph_fallback import set_ascii_glyph_mode

pytestmark = pytest.mark.bootstrap_profile

_VIEWPORTS = [(80, 24), (100, 30), (120, 40), (160, 45), (220, 50)]


class _CssConsoleHarness(ConsoleHarness):
    CSS_PATH = [str(path) for path in APP_STYLESHEETS]


def _raw_cli_type(composer: ConsoleComposerBar, command: str) -> None:
    composer.focus()
    composer.load_draft("")
    for ch in command:
        key = (
            "exclamation_mark"
            if ch == "!"
            else ("space" if ch == " " else ch)
        )
        composer.handle_console_key(
            SimpleNamespace(
                key=key,
                character=ch,
                is_printable=True,
                stop=lambda: None,
                prevent_default=lambda: None,
            )
        )


async def _settled_console(host: ConsoleHarness, pilot: Any) -> ChatScreen:
    console = await _mounted_console(host, pilot)
    for _ in range(40):
        if getattr(console, "_console_attach_sync_complete", False) and not getattr(
            console, "_console_sync_in_progress", False
        ):
            break
        await pilot.pause(0.05)
    await pilot.pause(0.1)
    return console


def _install_fake_active_run(console: ChatScreen, active: bool) -> None:
    controller = console._ensure_console_chat_controller()
    controller._task_7_fake_active = active
    if active:
        controller.__dict__["is_stop_allowed"] = True
    else:
        controller.__dict__.pop("is_stop_allowed", None)
    if getattr(controller, "_task_7_wrapped", False):
        return
    controller._task_7_wrapped = True
    orig_run_state_for = controller.run_state_for
    orig_activity_for = controller.activity_for
    orig_run_state_prop = getattr(type(controller), "run_state", None)
    orig_is_accepted = controller._chat_start.is_accepted

    def _wrapped_run_state_for(session_id: str | None = None):
        state = orig_run_state_for(session_id)
        if getattr(controller, "_task_7_fake_active", False):
            return ConsoleRunState(
                status=ConsoleRunStatus.STREAMING,
                visible_copy=getattr(state, "visible_copy", ""),
            )
        return state

    def _wrapped_activity_for(session_id: str):
        activity = orig_activity_for(session_id)
        if getattr(controller, "_task_7_fake_active", False):
            return replace(
                activity,
                occupies_slot=True,
                preparing_before_acceptance=False,
                accepted_live_turn=True,
            )
        return activity

    def _wrapped_is_accepted(session_id: str) -> bool:
        if getattr(controller, "_task_7_fake_active", False):
            return True
        return orig_is_accepted(session_id)

    controller.run_state_for = _wrapped_run_state_for  # type: ignore[method-assign]
    controller.activity_for = _wrapped_activity_for  # type: ignore[method-assign]
    controller._chat_start.is_accepted = _wrapped_is_accepted  # type: ignore[method-assign]
    if orig_run_state_prop is not None:
        orig_run_state = orig_run_state_prop

        class _ControllerProxy(type(controller)):
            @property
            def run_state(self):
                if getattr(self, "_task_7_fake_active", False):
                    return ConsoleRunState(
                        status=ConsoleRunStatus.STREAMING,
                        visible_copy="",
                    )
                return orig_run_state.__get__(self, type(self))

        controller.__class__ = _ControllerProxy


def _clear_fake_active_run(console: ChatScreen) -> None:
    _install_fake_active_run(console, False)


def _send_budget_floor(composer: ConsoleComposerBar) -> int:
    row_w = composer.content_region.width
    return max(int(row_w * 0.55), 32)


@pytest.mark.parametrize("size", _VIEWPORTS, ids=lambda s: f"{s[0]}x{s[1]}")
@pytest.mark.asyncio
async def test_composer_meets_55_percent_or_32_floor_and_zero_snap_across_all_states(
    size: tuple[int, int],
) -> None:
    _app, host = _ready_host()
    runtime = RawCliRuntime(lambda: True)
    runtime.arm()
    host.app_instance.raw_cli_runtime = runtime
    css_host = _CssConsoleHarness(host.app_instance)

    async with css_host.run_test(size=size) as pilot:
        console = await _settled_console(css_host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.focus()
        await pilot.pause(0.1)

        floor = _send_budget_floor(composer)
        assert list(composer.query("#console-composer-collapse")) == []
        assert list(composer.query("#console-composer-collapsed")) == []
        header = console.query_one("#console-workbench-header")
        assert list(header.query("#console-auto-speak")) == []
        assert list(header.query("#console-hands-free-switch")) == []

        menu_btn = composer.query_one("#console-composer-menu", Button)
        assert str(menu_btn.label) == "+ Menu"
        assert menu_btn.region.width == 8

        reason = composer.query_one("#console-send-disabled-reason", Static)
        assert reason.display is False

        send_btn = composer.query_one("#console-send-message", Button)
        assert "| $" not in str(send_btn.label)

        # 1) Idle
        idle_draft_w = composer.draft_viewport_width()
        idle_actions_w = composer.query_one("#console-composer-actions").region.width
        assert idle_draft_w >= floor, f"{size} idle draft_w={idle_draft_w} < {floor}"

        # 2) Typing first char produces 0-cell horizontal snap
        await pilot.press("h")
        await pilot.pause(0.05)
        assert composer.draft_viewport_width() == idle_draft_w
        assert composer.query_one("#console-composer-actions").region.width == idle_actions_w
        assert "| $" not in str(send_btn.label)

        # 3) Active run (Queue + ■ Stop ▾ + conditional Redirect)
        _install_fake_active_run(console, True)
        composer.sync_action_state(
            has_draft=True,
            run_active=True,
            stop_available=True,
            can_save_chatbook=False,
            send_label="Queue",
        )
        await pilot.pause(0.1)
        active_draft_w = composer.draft_viewport_width()
        assert active_draft_w >= floor, f"{size} active draft_w={active_draft_w} < {floor}"
        stop_btn = composer.query_one("#console-stop-generation", Button)
        stop_trig = composer.query_one("#console-stop-menu-trigger", Button)
        assert stop_btn.display is True and stop_trig.display is True
        assert stop_btn.variant == "error" and stop_trig.variant == "error"
        assert str(stop_btn.label) == "■ Stop"
        assert stop_btn.region.width + stop_trig.region.width == 10

        # Return to idle before checking Voice & Raw CLI
        _clear_fake_active_run(console)
        composer.sync_action_state(
            has_draft=True,
            run_active=False,
            stop_available=False,
            can_save_chatbook=False,
            send_label="Send",
        )
        composer.sync_dictation_state("recording")
        composer.set_voice_partial("dictating live text across composer")
        await pilot.pause(0.1)
        voice_draft_w = composer.draft_viewport_width()
        assert voice_draft_w >= floor, f"{size} voice draft_w={voice_draft_w} < {floor}"
        composer.sync_dictation_state("idle")

        # 4) Non-idle blocker (e.g. setup blocked) never breaks draft floor
        composer.sync_action_state(
            has_draft=False,
            run_active=False,
            stop_available=False,
            can_save_chatbook=False,
            send_blocked=True,
            setup_blocked_reason=ConsoleBlockedReason(
                "Choose a model in Console Settings before sending.",
                code="model_missing",
            ),
        )
        await pilot.pause(0.05)
        blocked_draft_w = composer.draft_viewport_width()
        assert blocked_draft_w >= floor, f"{size} blocked draft_w={blocked_draft_w} < {floor}"

        # Clear blocker
        composer.sync_action_state(
            has_draft=False,
            run_active=False,
            stop_available=False,
            can_save_chatbook=False,
        )

        # 5) Staged Attachments (projected via #console-deck-tray)
        from tldw_chatbook.Chat.attachment_core import PendingAttachment

        store = console._ensure_console_chat_store()
        session_id = store.ensure_session().id
        staged = PendingAttachment(
            file_path="/tmp/architecture_diagram.png",
            display_name="architecture_diagram.png",
            file_type="image",
            insert_mode="attachment",
            data=b"pngdata",
            mime_type="image/png",
            original_size=7,
            processed_size=7,
        )
        assert store.add_pending_attachment(session_id, staged) is True
        await console._sync_native_console_chat_ui()
        await pilot.pause(0.1)
        tray = console.query_one("#console-deck-tray")
        assert tray.display is True
        att_draft_w = composer.draft_viewport_width()
        assert att_draft_w >= floor, f"{size} staged_attachment draft_w={att_draft_w} < {floor}"
        store.clear_pending_attachments(session_id)
        await console._sync_native_console_chat_ui()
        await pilot.pause(0.05)

        # 6) Armed Raw CLI
        _raw_cli_type(composer, "! git status --short")
        composer.sync_action_state(
            has_draft=True,
            run_active=False,
            can_save_chatbook=False,
        )
        await pilot.pause(0.1)
        raw_draft_w = composer.draft_viewport_width()
        assert raw_draft_w >= floor, f"{size} raw_cli draft_w={raw_draft_w} < {floor}"
        assert str(send_btn.label) == "Run (Host)"
        assert send_btn.variant == "error"
        assert send_btn.region.width == 12


@pytest.mark.asyncio
async def test_redirect_and_voice_responsive_folding_thresholds() -> None:
    _app, host = _ready_host()
    css_host = _CssConsoleHarness(host.app_instance)

    async with css_host.run_test(size=(120, 40)) as pilot:
        console = await _settled_console(css_host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        mic = composer.query_one("#console-dictation", Button)
        mic_trig = composer.query_one("#console-dictation-menu-trigger", Button)
        redirect = composer.query_one("#console-redirect-generation", Button)
        await pilot.pause(0.1)

        # Wide idle: Dictate ▾ (9 + 2 = 11), no fold
        assert str(mic.label) == "Dictate"
        assert mic.region.width == 9 and mic_trig.region.width == 2
        assert composer.voice_folded_into_menu is False

        # 120x40 active run: Redirect inline
        _install_fake_active_run(console, True)
        composer.sync_action_state(
            has_draft=True,
            run_active=True,
            stop_available=True,
            can_save_chatbook=False,
            send_label="Queue",
        )
        await pilot.pause(0.1)
        assert redirect.display is True and redirect.region.width == 10
        assert mic.display is True and composer.voice_folded_into_menu is False

        # 120x40 pending hook (stop_available=True, run_active=False): Stop stays visible,
        # while inline Redirect stays hidden (Redirect requires active generation).
        composer.sync_action_state(
            has_draft=True,
            run_active=False,
            stop_available=True,
            can_save_chatbook=False,
            send_label="Send",
        )
        await pilot.pause(0.1)
        assert composer.query_one("#console-stop-generation", Button).display is True
        assert composer.query_one("#console-stop-menu-trigger", Button).display is True
        assert redirect.display is False

        composer.sync_action_state(
            has_draft=True,
            run_active=True,
            stop_available=True,
            can_save_chatbook=False,
            send_label="Queue",
        )
        await pilot.pause(0.1)

        # 100x30 active run: Redirect folds into ■ Stop ▾ popover, Dictate ▾ remains inline
        await pilot.resize_terminal(100, 30)
        await pilot.pause(0.1)
        assert redirect.display is False
        assert mic.display is True and composer.voice_folded_into_menu is False
        assert str(mic.label) == "Dictate"
        assert mic.region.width == 9 and mic_trig.region.width == 2

        # 80x24 idle: shortens to Mic ▾ (5 + 2 = 7), not folded
        _clear_fake_active_run(console)
        composer.sync_action_state(
            has_draft=False,
            run_active=False,
            stop_available=False,
            can_save_chatbook=False,
            send_label="Send",
        )
        await pilot.resize_terminal(80, 24)
        await pilot.pause(0.1)
        assert str(mic.label) == "Mic"
        assert mic.region.width == 5 and mic_trig.region.width == 2
        assert composer.voice_folded_into_menu is False

        # 80x24 active run: voice folds into [+ Menu] when idle
        _install_fake_active_run(console, True)
        composer.sync_action_state(
            has_draft=True,
            run_active=True,
            stop_available=True,
            can_save_chatbook=False,
            send_label="Queue",
        )
        await pilot.pause(0.1)
        assert redirect.display is False
        assert mic.display is False and mic_trig.display is False
        assert composer.voice_folded_into_menu is True
        assert composer.draft_viewport_width() >= _send_budget_floor(composer)

        # 80x24 active run while recording: Mic ▾ stays visible and draft floor still holds!
        composer.sync_dictation_state("recording")
        await pilot.pause(0.1)
        assert mic.display is True and mic_trig.display is True
        assert composer.voice_folded_into_menu is False
        assert composer.draft_viewport_width() >= _send_budget_floor(composer)

        # 80x24 active run while hands-free is on (even idle dictation): stays visible
        composer.sync_dictation_state("idle")
        composer.sync_voice_options_state(hands_free_active=True)
        await pilot.pause(0.1)
        assert mic.display is True and composer.voice_folded_into_menu is False
        assert composer.draft_viewport_width() >= _send_budget_floor(composer)

        # Raw CLI at 80x24 and 120x40 hides Dictate ▾ (when not voice-pinned) and folds Voice into [+ Menu]
        from tldw_chatbook.UI.Console_Modules.composer_run_controls import composer_menu_state
        from tldw_chatbook.Widgets.Console.console_composer_menu_modal import (
            ACTION_DICTATE,
            ACTION_TOGGLE_AUTO_SPEAK,
            ACTION_TOGGLE_HANDS_FREE,
            build_composer_menu_entries,
        )

        _clear_fake_active_run(console)
        composer.sync_voice_options_state(hands_free_active=False)
        composer.sync_action_state(
            has_draft=False,
            run_active=False,
            stop_available=False,
            can_save_chatbook=False,
            send_label="Send",
        )
        runtime = RawCliRuntime(lambda: True)
        runtime.arm()
        host.app_instance.raw_cli_runtime = runtime
        for raw_size in ((80, 24), (120, 40)):
            await pilot.resize_terminal(*raw_size)
            _raw_cli_type(composer, "! git status --short")
            composer.sync_action_state(has_draft=True, run_active=False, can_save_chatbook=False)
            await pilot.pause(0.1)
            assert mic.display is False and mic_trig.display is False
            assert composer.voice_folded_into_menu is True
            assert composer.draft_viewport_width() >= _send_budget_floor(composer)
            action_ids = {
                entry.action_id
                for entry in build_composer_menu_entries(**composer_menu_state(console))
            }
            assert {ACTION_DICTATE, ACTION_TOGGLE_AUTO_SPEAK, ACTION_TOGGLE_HANDS_FREE} <= action_ids


@pytest.mark.asyncio
async def test_stop_popover_actions_positioning_and_dismissal(monkeypatch: pytest.MonkeyPatch) -> None:
    _app, host = _ready_host()
    css_host = _CssConsoleHarness(host.app_instance)
    redirects: list[str] = []
    cancel_all_calls: list[str] = []

    async with css_host.run_test(size=(100, 30)) as pilot:
        console = await _settled_console(css_host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        _install_fake_active_run(console, True)
        composer.sync_action_state(
            has_draft=False,
            run_active=True,
            stop_available=True,
            can_save_chatbook=False,
            send_label="Queue",
        )
        await pilot.pause(0.1)

        monkeypatch.setattr(
            "tldw_chatbook.UI.Console_Modules.composer_run_controls.redirect_from_draft",
            lambda screen: _async_record(redirects, "redirected"),
        )
        monkeypatch.setattr(console._agent, "_console_agent_cancel_all_visible", lambda: False)
        monkeypatch.setattr(
            console._agent,
            "_cancel_all_console_agents",
            lambda: cancel_all_calls.append("cancelled") or 1,
        )

        # Trigger via chevron button
        await pilot.click("#console-stop-menu-trigger")
        await pilot.pause(0.1)
        popover = console.query_one("#console-stop-popover")
        assert popover.display is True
        assert popover.region.y >= 0
        assert popover.region.bottom <= composer.region.y

        redirect_row = popover.query_one("#console-stop-popover-redirect", Button)
        stop_sub_row = popover.query_one("#console-stop-popover-stop-subagents", Button)
        assert "Redirect current turn" in str(redirect_row.label)
        assert "Stop all sub-agents" in str(stop_sub_row.label)
        assert redirect_row.disabled is True  # empty draft
        assert stop_sub_row.disabled is True  # no live subagents

        # Esc closes popover & restores focus to composer
        await pilot.press("escape")
        await pilot.pause(0.1)
        assert popover.display is False
        assert composer.draft_has_focus

        # Populate draft + active fleet, then open with Down key on Stop button
        composer.load_draft("fix step 2")
        monkeypatch.setattr(console._agent, "_console_agent_cancel_all_visible", lambda: True)
        composer.query_one("#console-stop-generation", Button).focus()
        await pilot.pause(0.05)
        await pilot.press("down")
        await pilot.pause(0.1)
        assert popover.display is True
        assert redirect_row.disabled is False
        assert stop_sub_row.disabled is False

        await pilot.click("#console-stop-popover-redirect")
        await pilot.pause(0.1)
        assert redirects == ["redirected"]
        assert popover.display is False

        # Re-open and invoke Stop all sub-agents via Down + Enter
        await pilot.click("#console-stop-menu-trigger")
        await pilot.pause(0.1)
        assert popover.display is True
        await pilot.press("down")
        await pilot.press("enter")
        await pilot.pause(0.1)
        assert cancel_all_calls == ["cancelled"]
        assert popover.display is False


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_stop_popover_immediate_non_zero_offset_and_auto_dismiss_when_run_stops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Important 3: `#console-stop-popover` gets non-(0,0) offset synchronously on open
    and auto-dismisses restoring composer focus when `stop_available` turns False."""
    from tldw_chatbook.UI.Console_Modules.action_popovers import toggle_stop_popover

    _app, host = _ready_host()
    css_host = _CssConsoleHarness(host.app_instance)

    async with css_host.run_test(size=(120, 40)) as pilot:
        console = await _settled_console(css_host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        _install_fake_active_run(console, True)
        composer.sync_action_state(
            has_draft=True,
            run_active=True,
            stop_available=True,
            can_save_chatbook=False,
            send_label="Queue",
        )
        await pilot.pause(0.1)

        popover = console.query_one("#console-stop-popover")
        toggle_stop_popover(console)
        assert popover.display is True
        # Synchronous offset computed immediately before any layout pause (never (0, 0)).
        offset_x = int(popover.styles.offset.x.value)
        offset_y = int(popover.styles.offset.y.value)
        assert (offset_x, offset_y) != (0, 0), popover.styles.offset
        await pilot.pause(0.1)
        assert css_host.focused in set(popover.query(Button)) | {popover}

        # When run ends and stop_available turns False, popover auto-dismisses & restores composer focus.
        _clear_fake_active_run(console)
        console._sync_console_control_bar()
        for _ in range(20):
            if not popover.display and composer.draft_has_focus:
                break
            await pilot.pause(0.05)
        assert popover.display is False
        assert composer.draft_has_focus


async def _async_record(target: list[str], value: str) -> None:
    target.append(value)


@pytest.mark.asyncio
async def test_voice_popover_controls_auto_speak_hands_free_and_indicator() -> None:
    from tldw_chatbook.Event_Handlers.TTS_Events.tts_events import ConsoleTTSDestination

    _app, host = _ready_host()
    dest = ConsoleTTSDestination(
        fingerprint="sha256:" + "a" * 64,
        provider_label="Test TTS",
        sanitized_destination="http://127.0.0.1:8765",
        charges_may_apply=False,
    )

    class _TtsHandler:
        async def resolve_console_speech_destination(self, *_args, **_kwargs):
            return dest

    async def _ensure_tts_handler():
        return _TtsHandler()

    host.app_instance._ensure_tts_handler = _ensure_tts_handler
    css_host = _CssConsoleHarness(host.app_instance)

    async with css_host.run_test(size=(120, 40)) as pilot:
        console = await _settled_console(css_host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        mic = composer.query_one("#console-dictation", Button)
        mic_trig = composer.query_one("#console-dictation-menu-trigger", Button)

        await pilot.click("#console-dictation-menu-trigger")
        await pilot.pause(0.1)
        voice_pop = console.query_one("#console-voice-popover")
        assert voice_pop.display is True
        assert voice_pop.region.y >= 0
        assert voice_pop.region.bottom <= composer.region.y

        speak_row = voice_pop.query_one("#console-voice-popover-auto-speak", Button)
        hf_row = voice_pop.query_one("#console-voice-popover-hands-free", Button)
        assert "Speak replies: Off" in str(speak_row.label)
        assert "Hands-free: Off" in str(hf_row.label)
        assert "Ctrl+Shift+H" in str(hf_row.label)

        # Clicking outside dismisses popover
        await pilot.click("#console-native-transcript")
        await pilot.pause(0.1)
        assert voice_pop.display is False

        # Presentation sync updates popover copy + subtle active indicator on Dictate cluster
        from tldw_chatbook.UI.Console_Modules.wiring import (
            _sync_auto_speak_presentation,
            _sync_hands_free_presentation,
        )

        _sync_auto_speak_presentation(console, True, False, False)
        _sync_hands_free_presentation(console, True, starting=False)
        assert "Speak replies: On" in str(speak_row.label)
        assert "Hands-free: On" in str(hf_row.label)
        assert mic.has_class("console-voice-options-active") or mic_trig.has_class(
            "console-voice-options-active"
        )

        # Esc while Hands-free is active and #console-voice-popover is open must close the
        # popover AND restore focus to #console-native-composer (never strand focus on hidden row).
        console._hands_free._qualified_voice_startup_generation = 1
        try:
            await pilot.click("#console-dictation-menu-trigger")
            await pilot.pause(0.1)
            assert voice_pop.display is True
            assert css_host.focused in {speak_row, hf_row, voice_pop}
            await pilot.press("escape")
            await pilot.pause(0.1)
            assert voice_pop.display is False
            assert console._hands_free._qualified_voice_startup_generation == 1
            assert composer.draft_has_focus
        finally:
            console._hands_free._qualified_voice_startup_generation = None

        # Clicking auto-speak row posts ConsoleAutoSpeakChanged -> opens ADR-338 consent modal!
        _sync_auto_speak_presentation(console, False, False, False)
        _sync_hands_free_presentation(console, False, starting=False)
        await pilot.click("#console-dictation-menu-trigger")
        await pilot.pause(0.1)
        await pilot.click("#console-voice-popover-auto-speak")
        await pilot.pause(0.2)
        assert voice_pop.display is False
        assert type(css_host.screen).__name__ == "AutoSpeakConsentModal"
        await pilot.press("escape")
        await pilot.pause(0.1)


@pytest.mark.asyncio
async def test_ascii_mode_and_raw_cli_gate_variants_and_focus_mode_tab_reachability() -> None:
    set_ascii_glyph_mode(True)
    try:
        _app, host = _ready_host()
        host.app_instance.focus_mode = True
        runtime = RawCliRuntime(lambda: True)
        host.app_instance.raw_cli_runtime = runtime
        css_host = _CssConsoleHarness(host.app_instance)

        async with css_host.run_test(size=(120, 40)) as pilot:
            console = await _settled_console(css_host, pilot)
            composer = console.query_one("#console-native-composer", ConsoleComposerBar)
            _install_fake_active_run(console, True)
            composer.sync_action_state(
                has_draft=True,
                run_active=True,
                stop_available=True,
                can_save_chatbook=False,
                send_label="Queue",
            )
            await pilot.pause(0.1)
            for bid in (
                "#console-composer-menu",
                "#console-send-message",
                "#console-stop-generation",
                "#console-stop-menu-trigger",
                "#console-dictation",
                "#console-dictation-menu-trigger",
            ):
                btn = composer.query_one(bid, Button)
                assert str(btn.label).isascii(), f"non-ASCII label on {bid}: {btn.label!r}"

            await pilot.click("#console-stop-menu-trigger")
            await pilot.pause(0.05)
            stop_pop = console.query_one("#console-stop-popover")
            for btn in stop_pop.query(Button):
                assert str(btn.label).isascii()
            await pilot.press("escape")

            await pilot.click("#console-dictation-menu-trigger")
            await pilot.pause(0.05)
            voice_pop = console.query_one("#console-voice-popover")
            for btn in voice_pop.query(Button):
                assert str(btn.label).isascii()
            await pilot.press("escape")

            # Unarmed / Locked Raw CLI labels & variants
            _clear_fake_active_run(console)
            composer.sync_action_state(
                has_draft=True,
                run_active=False,
                stop_available=False,
                can_save_chatbook=False,
            )
            _raw_cli_type(composer, "! echo ok")
            composer.sync_action_state(has_draft=True, run_active=False, can_save_chatbook=False)
            await pilot.pause(0.05)
            send_btn = composer.query_one("#console-send-message", Button)
            assert str(send_btn.label) == "Arm..."
            assert send_btn.variant == "warning"

            host.app_instance.raw_cli_runtime = RawCliRuntime(lambda: False)
            composer.refresh_raw_cli_authority()
            await pilot.pause(0.05)
            assert str(send_btn.label) == "Locked"
            assert send_btn.disabled is True

            # CONSOLE_FOCUS_TARGETS_BY_PANE excludes retired header switch IDs and F6 reaches open tab in Focus mode
            assert "console-auto-speak" not in CONSOLE_FOCUS_TARGETS_BY_PANE["console-top-bar"]
            assert "console-hands-free-switch" not in CONSOLE_FOCUS_TARGETS_BY_PANE["console-top-bar"]
            console._apply_focus_chrome()
            console.query_one("#console-control-bar").display = False
            await pilot.pause(0.05)
            composer.focus()
            await pilot.pause(0.05)
            await pilot.press("f6")
            await pilot.pause(0.1)
            focused_id = getattr(css_host.focused, "id", "") or ""
            assert focused_id.startswith("console-session-tab-"), focused_id
    finally:
        set_ascii_glyph_mode(False)
