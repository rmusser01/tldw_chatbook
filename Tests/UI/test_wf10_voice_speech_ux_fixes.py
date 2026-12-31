"""Regression tests for Tier 2 WF10 (Voice & Speech Loop) UX fixes."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest
from rich.cells import cell_len
from textual.app import ComposeResult
from textual.widgets import Button, Input, Label, Select, Static, TextArea

from Tests.UI.app_factory import _build_test_app
from Tests.UI.background_signals import wait_for_signal
from Tests.UI.consolidated_css import BUNDLED_STYLESHEET, ConsolidatedCSSApp
from Tests.UI.test_meetings_screen import FakeOwner, FakeStore, StyledHost
from tldw_chatbook.TTS.adapter_types import TTSOperationError
from tldw_chatbook.UI.Dictation_Window_Improved import ImprovedDictationWindow
from tldw_chatbook.UI.Screens.meetings_screen import MeetingsScreen
from tldw_chatbook.UI.Screens.settings_screen import SettingsScreen
from tldw_chatbook.UI.Screens.settings_search_index import (
    FIELD_SEARCH_INDEX,
    build_field_search_index,
)
from tldw_chatbook.UI.Screens.stts_screen import STTSScreen
from tldw_chatbook.UI.Speech.speech_catalog_mixin import SpeechCatalogMixin
from tldw_chatbook.UI.Speech.speech_playground_pane import SpeechPlaygroundPane
from tldw_chatbook.UI.Voice_Cloning_Window import VoiceCloningWindow
from tldw_chatbook.Widgets.AppFooterStatus import AppFooterStatus
from tldw_chatbook.Widgets.TTS.chapter_editor_widget import ChapterEditorWidget
from tldw_chatbook.Widgets.audio_troubleshooting_dialog import (
    AudioTroubleshootingDialog,
)
from tldw_chatbook.state.settings_config_models import SettingsCategoryId

pytestmark = pytest.mark.bootstrap_profile


class _ModalHost(ConsolidatedCSSApp):
    CSS_PATH = str(BUNDLED_STYLESHEET)

    def __init__(self, modal):
        super().__init__()
        self._modal = modal
        self.dismiss_results: list[object] = []

    async def on_mount(self) -> None:
        self.push_screen(self._modal, callback=self.dismiss_results.append)


class _SpeechBundleHost(ConsolidatedCSSApp):
    CSS_PATH = str(BUNDLED_STYLESHEET)

    def __init__(self, app_instance):
        super().__init__()
        self._app_instance = app_instance
        self.screen_under_test: STTSScreen | None = None

    async def on_mount(self) -> None:
        self.screen_under_test = STTSScreen(self._app_instance)
        await self.push_screen(self.screen_under_test)


class _StubDictationService:
    def get_audio_devices(self):
        return [
            {
                "name": "Stub Mic",
                "id": 0,
                "channels": 1,
                "sample_rate": 16000,
                "is_default": True,
            }
        ]

    def set_audio_device(self, device_id):
        self.device_id = device_id


async def _wait_until(pilot, predicate, *, attempts: int = 80) -> None:
    for _ in range(attempts):
        if predicate():
            return
        await pilot.pause(0.02)
    raise AssertionError("Condition did not become true in time")


def _footer_hints(screen) -> str:
    footer = screen.query_one(AppFooterStatus)
    return str(footer.query_one("#footer-key-quit", Static).content)


# ---- F-10.1: AudioTroubleshootingDialog escape & responsive close row ----


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(120, 40), (80, 24)])
async def test_audio_troubleshooting_dialog_escape_and_visible_close_buttons(
    monkeypatch, size
):
    monkeypatch.setattr(
        "tldw_chatbook.Widgets.audio_troubleshooting_dialog.LazyLiveDictationService",
        _StubDictationService,
    )
    dialog = AudioTroubleshootingDialog()
    host = _ModalHost(dialog)

    async with host.run_test(size=size) as pilot:
        await _wait_until(pilot, lambda: host.screen is dialog)
        await pilot.pause(0.1)

        apply_btn = dialog.query_one("#apply-btn", Button)
        cancel_btn = dialog.query_one("#cancel-btn", Button)
        width, height = size
        for btn in (apply_btn, cancel_btn):
            assert btn.region.height > 0, f"{btn.id} collapsed at {size}"
            assert btn.region.bottom <= height, (
                f"{btn.id} bottom {btn.region.bottom} overflows height {height}"
            )
            assert btn.region.right <= width, (
                f"{btn.id} right {btn.region.right} overflows width {width}"
            )

        await pilot.press("escape")
        await _wait_until(pilot, lambda: host.screen is not dialog)
        assert host.dismiss_results == [False]


# ---- F-10.2 & F-10.5: ImprovedDictationWindow bindings & responsive layout ----


@pytest.mark.unit
def test_dictation_bindings_do_not_shadow_global_keys():
    keys = {b.key for b in ImprovedDictationWindow.BINDINGS}
    assert {"ctrl+p", "ctrl+d", "ctrl+c", "f1"}.isdisjoint(keys)
    assert {"d", "p", "x", "y", "e"} <= keys


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(120, 40), (80, 24)])
async def test_dictation_layout_fits_controls_and_hides_sidebar_when_narrow(size):
    app_instance = _build_test_app()
    host = _SpeechBundleHost(app_instance)

    async with host.run_test(size=size) as pilot:
        screen = host.screen_under_test
        assert screen is not None
        await _wait_until(pilot, lambda: screen.stts_window is not None)
        await wait_for_signal(
            screen.stts_window._mounted_event, what="Speech window native mount"
        )
        screen.query_one("#lab-speech-row-dictation", Button).press()
        await _wait_until(
            pilot, lambda: bool(screen.query(ImprovedDictationWindow))
        )
        await pilot.pause(0.1)

        view = screen.query_one(ImprovedDictationWindow)
        header_text = str(view.query_one("#dictation-header-title", Label).renderable)
        assert header_text == (
            "🎤 Live Dictation · d start/stop · p pause · x clear · y copy · e export · ? help"
        )

        body = screen.query_one("#lab-body")
        for btn_id in (
            "#dictation-toggle-btn",
            "#dictation-pause-btn",
            "#dictation-clear-btn",
            "#troubleshoot-btn",
        ):
            btn = view.query_one(btn_id, Button)
            assert btn.region.right <= body.region.right, (
                f"{btn_id} clipped right ({btn.region.right} > {body.region.right}) at {size}"
            )
            assert btn.region.width > 0

        sidebar = view.query_one(".dictation-sidebar")
        if size[0] < 100:
            assert sidebar.display is False
        else:
            assert sidebar.display is True
            assert sidebar.region.width >= 20

        # Guard single-letter shortcuts while an editable Input has focus.
        buf_input = view.query_one("#buffer-duration-input", Input)
        if not sidebar.display:
            sidebar.display = True
            await pilot.pause(0.05)
        buf_input.focus()
        await pilot.pause(0.05)
        assert view.check_action("toggle_dictation", ()) is False
        assert view.check_action("pause_dictation", ()) is False


# ---- F-10.3, F-10.8, F-10.9: MeetingsScreen layout, empty voiceprint, meters, shortcuts ----


@pytest.mark.asyncio
async def test_meetings_compact_controls_meters_empty_voiceprint_and_shortcuts(tmp_path):
    app_instance = _build_test_app()
    owner = FakeOwner(tmp_path)
    app_instance.meeting_session_owner = owner
    host = StyledHost(app_instance)

    async with host.run_test(size=(80, 24)) as pilot:
        await pilot.pause(0.3)
        screen = host.screen_stack[-1]
        assert isinstance(screen, MeetingsScreen)

        # Compact header chrome at 80x24: title is 1 row, purpose hidden.
        assert screen.query_one("#meetings-title").region.height == 1
        assert screen.query_one("#meetings-purpose").display is False

        # Start / Pause / Stop all fit inside #meetings-controls at 80x24.
        controls = screen.query_one("#meetings-controls")
        stop_btn = screen.query_one("#meetings-stop", Button)
        assert stop_btn.region.right <= controls.region.right, (
            f"#meetings-stop ({stop_btn.region}) overflows #meetings-controls ({controls.region})"
        )

        # Meters are labeled Mic and Sys.
        assert str(screen.query_one("#meetings-level-mic-label", Static).renderable) == "Mic"
        assert str(screen.query_one("#meetings-level-sys-label", Static).renderable) == "Sys"

        # Empty voiceprint store disables Delete and Export with tooltips.
        screen._store = FakeStore(exists=False)
        screen._refresh_voice_row()
        del_btn = screen.query_one("#meetings-voice-delete", Button)
        exp_btn = screen.query_one("#meetings-voice-export", Button)
        assert del_btn.disabled is True
        assert exp_btn.disabled is True
        assert del_btn.tooltip and "voiceprint" in del_btn.tooltip.lower()
        assert exp_btn.tooltip and "voiceprint" in exp_btn.tooltip.lower()

        # Enrolled voiceprint store enables both.
        screen._store = FakeStore(exists=True)
        screen._refresh_voice_row()
        assert del_btn.disabled is False
        assert exp_btn.disabled is False

        # Shortcuts registered honestly in footer and drive Start -> Pause -> Stop.
        hints = _footer_hints(screen)
        assert "r start/stop" in hints
        assert "p pause/resume" not in hints

        screen.query_one("#meetings-start", Button).focus()
        await pilot.pause(0.05)
        await pilot.press("r")
        await _wait_until(pilot, lambda: owner.is_active)
        active_hints = _footer_hints(screen)
        assert "r start/stop" in active_hints
        assert "p pause/resume" in active_hints
        await pilot.press("p")
        await _wait_until(pilot, lambda: owner.session.state == "paused")
        await pilot.press("r")
        await _wait_until(pilot, lambda: not owner.is_active)
        assert "p pause/resume" not in _footer_hints(screen)


@pytest.mark.asyncio
async def test_meetings_enroll_cancel_fits_progress_row_at_120x40(tmp_path):
    app_instance = _build_test_app()
    owner = FakeOwner(tmp_path)
    app_instance.meeting_session_owner = owner
    host = StyledHost(app_instance)

    async with host.run_test(size=(120, 40)) as pilot:
        await pilot.pause(0.3)
        screen = host.screen_stack[-1]
        row = screen.query_one("#meetings-enroll-progress-row")
        row.display = True
        screen._set_enroll_progress("Recording… 30s left")
        await pilot.pause(0.1)
        cancel_btn = screen.query_one("#meetings-enroll-cancel", Button)
        assert cancel_btn.region.right <= row.region.right, (
            f"#meetings-enroll-cancel ({cancel_btn.region}) clipped outside {row.region}"
        )


# ---- F-10.4, F-10.6, F-10.7, F-10.9: Speech Playground, Rail, Catalog, Cloning, AudioBook, Search ----


@pytest.mark.asyncio
async def test_speech_playground_r_then_g_and_honest_input_footer(monkeypatch):
    app_instance = _build_test_app()
    host = _SpeechBundleHost(app_instance)

    async with host.run_test(size=(120, 40)) as pilot:
        screen = host.screen_under_test
        assert screen is not None
        await _wait_until(pilot, lambda: bool(screen.query(SpeechPlaygroundPane)))
        await host.workers.wait_for_complete()
        await pilot.pause(0.1)

        # Shortened rail label fits 24-cell rail cleanly.
        settings_btn = screen.query_one("#lab-speech-row-settings", Button)
        assert str(settings_btn.label) == "⚙️ Studio Preferences"
        assert cell_len(str(settings_btn.label)) <= 22

        pane = screen.query_one(SpeechPlaygroundPane)
        text_area = pane.query_one("#tts-text-input", TextArea)
        text_area.text = ""

        generated: list[str] = []
        monkeypatch.setattr(pane, "action_generate_tts", lambda: generated.append("g"))

        rail = screen.query_one("#lab-speech-row-playground", Button)
        rail.focus()
        await _wait_until(pilot, lambda: host.focused is rail)
        assert "r random text" in _footer_hints(screen)

        # Press 'r': inserts sample text WITHOUT stealing focus into #tts-text-input.
        await pilot.press("r")
        await _wait_until(pilot, lambda: bool(text_area.text))
        assert host.focused is not text_area
        text_after_r = text_area.text

        # Press 'g': triggers generate_tts instead of typing 'g' into #tts-text-input.
        await pilot.press("g")
        await pilot.pause(0.05)
        assert generated == ["g"]
        assert text_area.text == text_after_r

        # Focusing #tts-text-input suppresses single-letter hints in footer.
        text_area.focus()
        await _wait_until(pilot, lambda: host.focused is text_area)
        await pilot.pause(0.05)
        editor_hints = _footer_hints(screen)
        assert "g generate" not in editor_hints
        assert "r random text" not in editor_hints
        assert "Ctrl+G generate" in editor_hints

        # Leaving #tts-text-input restores single-letter hints.
        rail.focus()
        await _wait_until(pilot, lambda: host.focused is rail)
        await pilot.pause(0.05)
        assert "g generate" in _footer_hints(screen)


@pytest.mark.unit
def test_speech_catalog_mixin_uses_updated_settings_path_copy():
    mixin = SpeechCatalogMixin()
    mixin._provider_display_names = {"openai": "OpenAI"}
    mixin._stale_providers = set()

    catalog = SimpleNamespace(
        provider_id="openai",
        health=SimpleNamespace(state="not_configured", fresh=True),
    )
    msg = mixin._catalog_health_copy(catalog)
    assert "Settings → Speech & TTS" in msg
    assert "STTS Settings" not in msg

    err_msg = mixin._catalog_error_copy(
        TTSOperationError(
            code="not_configured",
            message="missing key",
            retryable=False,
            operation_id="op-test",
        ),
        "openai",
    )
    assert "Settings → Speech & TTS" in err_msg
    assert "STTS Settings" not in err_msg


@pytest.mark.asyncio
async def test_voice_cloning_select_width_compact_buttons_and_hidden_close():
    app_instance = _build_test_app()
    host = _SpeechBundleHost(app_instance)

    async with host.run_test(size=(120, 40)) as pilot:
        screen = host.screen_under_test
        assert screen is not None
        await _wait_until(pilot, lambda: screen.stts_window is not None)
        await wait_for_signal(
            screen.stts_window._mounted_event, what="Speech window native mount"
        )
        screen.query_one("#lab-speech-row-voice-cloning", Button).press()
        await _wait_until(pilot, lambda: bool(screen.query(VoiceCloningWindow)))
        await pilot.pause(0.1)

        view = screen.query_one(VoiceCloningWindow)
        backend_select = view.query_one("#backend-select", Select)
        assert backend_select.region.width >= 20, (
            f"#backend-select collapsed to width {backend_select.region.width}"
        )
        assert view.query_one("#close-btn", Button).display is False

        action_bar = view.query_one("#action-buttons")
        edit_btn = view.query_one("#edit-profile-btn", Button)
        assert edit_btn.region.width < 16, (
            f"#edit-profile-btn still wide ({edit_btn.region.width}); min-width not compact"
        )
        for btn in action_bar.query(Button):
            assert btn.region.right <= action_bar.region.right, (
                f"{btn.id} clipped outside #action-buttons: {btn.region} vs {action_bar.region}"
            )


@pytest.mark.asyncio
async def test_audiobook_preview_min_height_and_compact_chapter_buttons():
    app_instance = _build_test_app()
    host = _SpeechBundleHost(app_instance)

    async with host.run_test(size=(120, 40)) as pilot:
        screen = host.screen_under_test
        assert screen is not None
        await _wait_until(pilot, lambda: screen.stts_window is not None)
        await wait_for_signal(
            screen.stts_window._mounted_event, what="Speech window native mount"
        )
        screen.query_one("#lab-speech-row-audiobook", Button).press()
        await _wait_until(pilot, lambda: bool(screen.query(ChapterEditorWidget)))
        await pilot.pause(0.1)

        preview = screen.query_one("#content-preview", TextArea)
        assert preview.region.height >= 4

        editor = screen.query_one(ChapterEditorWidget)
        left_pane = editor.query_one(".chapter-list-section")
        for btn_id in (
            "#add-chapter-btn",
            "#split-chapter-btn",
            "#merge-chapter-btn",
            "#delete-chapter-btn",
            "#detect-chapters-btn",
        ):
            btn = editor.query_one(btn_id, Button)
            assert btn.region.right <= left_pane.region.right, (
                f"{btn_id} ({btn.region}) clipped outside {left_pane.region}"
            )


@pytest.mark.unit
@pytest.mark.parametrize(
    "keyword",
    ["dictation", "transcription", "stt", "meetings", "diarization"],
)
def test_settings_search_finds_speech_and_meetings_keywords(keyword):
    build_field_search_index()
    assert SettingsCategoryId.SPEECH_TTS in FIELD_SEARCH_INDEX
    match = SettingsScreen._top_field_match(keyword, SettingsCategoryId.SPEECH_TTS)
    assert match is not None, f"Settings search returned 0 matches for {keyword!r}"


# ---- Final review regression tests (dictation narrow focus, detached safety, meetings check_action, scan Escape, standalone voice cloning) ----


@pytest.mark.unit
def test_dictation_detached_methods_handle_no_active_app():
    view = ImprovedDictationWindow()
    view._sync_responsive_layout()
    assert view._is_text_input_focused() is False


@pytest.mark.asyncio
async def test_dictation_narrow_evacuates_focus_from_hidden_sidebar():
    class _DictationHost(ConsolidatedCSSApp):
        CSS_PATH = str(BUNDLED_STYLESHEET)

        def compose(self) -> ComposeResult:
            yield ImprovedDictationWindow()

    host = _DictationHost()
    async with host.run_test(size=(120, 40)) as pilot:
        await pilot.pause(0.05)
        view = host.query_one(ImprovedDictationWindow)
        sidebar = view.query_one(".dictation-sidebar")
        assert sidebar.display is True

        copy_btn = view.query_one("#copy-button", Button)
        copy_btn.focus()
        await pilot.pause(0.05)
        assert host.focused is copy_btn

        # Narrow pane below 72 columns -> sidebar hides and focus evacuates to toggle button.
        await pilot.resize_terminal(68, 30)
        await pilot.pause(0.1)
        assert sidebar.display is False
        assert host.focused is view.query_one("#dictation-toggle-btn", Button)


@pytest.mark.asyncio
async def test_meetings_shortcuts_suppressed_in_text_inputs_and_check_action_matches_disabled(
    tmp_path,
):
    app_instance = _build_test_app()
    owner = FakeOwner(tmp_path)
    app_instance.meeting_session_owner = owner
    host = StyledHost(app_instance)

    async with host.run_test(size=(120, 40)) as pilot:
        await pilot.pause(0.3)
        screen = host.screen_stack[-1]
        assert isinstance(screen, MeetingsScreen)

        # Before recording starts, pause is disabled so check_action("toggle_pause") is False.
        assert screen.query_one("#meetings-pause", Button).disabled is True
        assert screen.check_action("toggle_pause", ()) is False
        assert screen.check_action("toggle_recording", ()) is True

        # Focusing a text Input suppresses both r and p bindings and check_action.
        screen.query_one("#meetings-voice-form").display = True
        path_input = screen.query_one("#meetings-voice-path", Input)
        path_input.focus()
        await pilot.pause(0.05)
        assert screen.check_action("toggle_recording", ()) is False
        assert screen.check_action("toggle_pause", ()) is False

        await pilot.press("r")
        await pilot.pause(0.05)
        assert owner.is_active is False


@pytest.mark.asyncio
async def test_audio_troubleshooting_dialog_escape_cancels_inflight_scan(monkeypatch):
    scan_started = threading.Event()
    release_scan = threading.Event()

    class _BlockingDictationService(_StubDictationService):
        def get_audio_devices(self):
            scan_started.set()
            release_scan.wait(timeout=5.0)
            return super().get_audio_devices()

    monkeypatch.setattr(
        "tldw_chatbook.Widgets.audio_troubleshooting_dialog.LazyLiveDictationService",
        _BlockingDictationService,
    )
    dialog = AudioTroubleshootingDialog()
    host = _ModalHost(dialog)

    try:
        async with host.run_test(size=(100, 32)) as pilot:
            await _wait_until(pilot, lambda: host.screen is dialog)
            await _wait_until(pilot, scan_started.is_set)
            await pilot.press("escape")
            await _wait_until(pilot, lambda: host.screen is not dialog)
            assert host.dismiss_results == [False]
    finally:
        release_scan.set()


@pytest.mark.asyncio
async def test_voice_cloning_standalone_shows_close_btn_and_embedded_hides_it(monkeypatch):
    monkeypatch.setattr(
        "tldw_chatbook.UI.Lab_Modules.lab_speech_status.speech_local_dependency_availability",
        lambda refresh=False: SimpleNamespace(higgs=True, omnivoice=False, chatterbox=False),
    )

    class _StandaloneVoiceCloningHost(ConsolidatedCSSApp):
        CSS_PATH = str(BUNDLED_STYLESHEET)

        def __init__(self, embedded: bool) -> None:
            super().__init__()
            self._embedded = embedded

        def compose(self) -> ComposeResult:
            yield VoiceCloningWindow(embedded=self._embedded)

    standalone_host = _StandaloneVoiceCloningHost(embedded=False)
    async with standalone_host.run_test(size=(120, 40)) as pilot:
        await pilot.pause(0.1)
        view = standalone_host.query_one(VoiceCloningWindow)
        assert view.query_one("#close-btn", Button).display is True

    embedded_host = _StandaloneVoiceCloningHost(embedded=True)
    async with embedded_host.run_test(size=(120, 40)) as pilot:
        await pilot.pause(0.1)
        view = embedded_host.query_one(VoiceCloningWindow)
        assert view.query_one("#close-btn", Button).display is False
