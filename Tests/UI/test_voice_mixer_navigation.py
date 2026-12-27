"""Every way into the Kokoro Voice Mixer, and its Use button's way out.

The mixer is an ordinary Speech view with its own rail row, so it has no
Back button and keeps no voice-tool origin, whichever way it was opened.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

import pytest
from textual.app import App
from textual.widgets import Button, Input, Select

from Tests.private_profile import private_profile_test
from Tests.UI.removal_window import hold_exit, until
from Tests.UI.speech_playground_fixtures import FakeTTSService, _resolved
from tldw_chatbook.TTS import kokoro_voice_mix_store
from tldw_chatbook.UI.Screens.stts_screen import STTSScreen
from tldw_chatbook.UI.Speech.speech_playground_pane import SpeechPlaygroundPane
from tldw_chatbook.UI.Speech.speech_settings_pane import SpeechSettingsPane
from tldw_chatbook.UI.Speech.voice_mixer_pane import (
    KokoroMixUseRequested,
    VoiceMixerPane,
)
from tldw_chatbook.UI.stts_profile_library import STTSProfileLibrary


class _SpeechHost(App[None]):
    def __init__(self, context: dict[str, object]) -> None:
        super().__init__()
        self.profile_service = None
        self.screen_under_test = STTSScreen(self)
        self.screen_under_test.apply_navigation_context(context)

    async def on_mount(self) -> None:
        await self.push_screen(self.screen_under_test)

    async def _ensure_tts_profile_service(self):
        return None


async def _wait_until(pilot, predicate) -> None:
    deadline = asyncio.get_running_loop().time() + 30.0
    while asyncio.get_running_loop().time() < deadline:
        if predicate():
            return
        await pilot.pause(0.01)
    raise AssertionError("condition did not become true")


@pytest.fixture(autouse=True)
def _scratch_mix_store(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "kokoro_voice_blends.json"
    monkeypatch.setattr(kokoro_voice_mix_store, "kokoro_ui_blend_file", lambda: path)


@pytest.fixture
def tts_service(monkeypatch: pytest.MonkeyPatch) -> FakeTTSService:
    service = FakeTTSService()
    monkeypatch.setattr(
        SpeechPlaygroundPane, "_tts_service_factory", lambda self: _resolved(service)
    )
    monkeypatch.setattr(
        SpeechPlaygroundPane, "_check_higgs_installation", lambda self: None
    )
    return service


def _mixer_open(screen: STTSScreen) -> bool:
    return (
        screen.stts_window is not None
        and screen.stts_window.current_view == "blends"
        and len(screen.query("#speech-voice-mixer-pane")) == 1
    )


def _playground_ready(screen: STTSScreen) -> bool:
    return (
        len(screen.query(SpeechPlaygroundPane)) == 1
        and len(screen.query("#tts-provider-select SelectOverlay")) == 1
    )


@pytest.mark.asyncio
@private_profile_test
async def test_rail_row_opens_mixer(request) -> None:
    app = _SpeechHost({"view": "settings"})
    screen = app.screen_under_test

    async with app.run_test(size=(150, 55)) as pilot:
        await _wait_until(
            pilot,
            lambda: (
                screen.stts_window is not None
                and screen.stts_window.current_view == "settings"
            ),
        )
        row = next(
            b
            for b in screen.query(Button)
            if getattr(b, "lab_view_key", None) == "blends"
        )
        assert row.id == "lab-speech-row-blends"
        assert row.label.plain == "🎛️ Voice Mixer"
        row.press()
        await _wait_until(pilot, lambda: _mixer_open(screen))

        assert len(screen.query(VoiceMixerPane)) == 1
        assert not screen.query("#speech-destination-back")
        assert row.has_class("is-active")


@pytest.mark.asyncio
@private_profile_test
async def test_voice_tools_button_opens_mixer_without_back(request) -> None:
    app = _SpeechHost({"view": "settings"})
    screen = app.screen_under_test

    async with app.run_test(size=(150, 55)) as pilot:
        await _wait_until(pilot, lambda: len(screen.query("#voice-blends")) == 1)
        action = screen.query_one("#voice-blends", Button)
        assert action.label.plain == "Voice Mixer"
        assert action.tooltip == "Blend Kokoro voices into your own voice"
        action.press()
        await _wait_until(pilot, lambda: _mixer_open(screen))

        assert screen.stts_window._voice_tool_origin is None
        assert not screen.query("#speech-destination-back")


@pytest.mark.asyncio
@private_profile_test
async def test_profiles_after_mixer_has_no_stale_back(request) -> None:
    app = _SpeechHost({"view": "settings"})
    screen = app.screen_under_test

    async with app.run_test(size=(150, 55)) as pilot:
        await _wait_until(pilot, lambda: len(screen.query("#voice-blends")) == 1)
        screen.query_one("#voice-blends", Button).press()
        await _wait_until(pilot, lambda: _mixer_open(screen))

        screen.query_one("#lab-speech-row-profiles", Button).press()
        await _wait_until(
            pilot,
            lambda: (
                screen.stts_window.current_view == "profiles"
                and len(screen.query(STTSProfileLibrary)) == 1
            ),
        )
        await pilot.pause()
        assert not screen.query("#speech-destination-back")


@pytest.mark.asyncio
@private_profile_test
async def test_quick_rail_presses_past_a_mounting_mixer_do_not_crash(
    request, monkeypatch
) -> None:
    """TASK-48547: Mixer, Profiles, Mixer pressed faster than the mixer mounts.

    Leaving Profiles used to empty the content without waiting for the mount
    lock. That removed the first mixer mid-mount, which ended the app, or left
    the view blank once the pane itself no longer raised.
    """
    app = _SpeechHost({"view": "settings"})
    screen = app.screen_under_test
    panes: list[VoiceMixerPane] = []
    gate = asyncio.Event()
    real_compose = VoiceMixerPane._compose

    async def held_compose(pane) -> None:
        panes.append(pane)
        if len(panes) == 1:
            await gate.wait()
        await real_compose(pane)

    monkeypatch.setattr(VoiceMixerPane, "_compose", held_compose)

    async with app.run_test(size=(150, 55)) as pilot:
        await _wait_until(pilot, lambda: len(screen.query("#voice-blends")) == 1)
        window = screen.stts_window
        try:
            # Not pilot.pause(): it waits for the held mixer to go idle.
            screen.query_one("#lab-speech-row-blends", Button).press()
            await until(lambda: panes, "the mixer never composed", 30)
            screen.query_one("#lab-speech-row-profiles", Button).press()
            await until(lambda: window.current_view == "profiles", timeout=30)
            screen.query_one("#lab-speech-row-blends", Button).press()
            await until(
                lambda: (
                    panes[0]._pruning or len(window._view_mount_lock._waiters or ()) == 2
                ),
                "the last press neither removed the mixer nor waited for it",
                30,
            )
        finally:
            gate.set()

        await _wait_until(
            pilot,
            lambda: (
                app._exception is not None
                or (
                    window.current_view == "blends"
                    and len(panes) == 2
                    and len(screen.query("#voice-mixer-mine-select")) == 1
                )
            ),
        )
        assert app._exception is None


@pytest.mark.asyncio
@private_profile_test
async def test_a_rail_press_while_profiles_is_leaving_does_not_end_the_app(
    request,
) -> None:
    """TASK-48547: the second press cancels the first, not the removal it awaits.

    That cancellation used to reach the message pumps of the library and of the
    app itself, which stopped the app without a traceback.
    """
    app = _SpeechHost({"view": "profiles"})
    screen = app.screen_under_test
    gate = asyncio.Event()

    async with app.run_test(size=(150, 55)) as pilot:
        await _wait_until(
            pilot, lambda: len(screen.query("#stts-profile-table")) == 1
        )
        library = screen.query_one(STTSProfileLibrary)
        hold_exit(library, gate)
        try:
            screen.query_one("#lab-speech-row-dictation", Button).press()
            await until(lambda: library._pruning, "Profiles never left", 30)
            first = next(
                w for w in screen.workers if w.group == "speech-view-navigation"
            )
            screen.query_one("#lab-speech-row-blends", Button).press()
            await until(lambda: first.is_cancelled, "it was not replaced", 30)
        finally:
            gate.set()

        await until(lambda: _mixer_open(screen), "the mixer never opened", 30)
        assert not library._running
        assert app._running and app._exception is None


@pytest.mark.asyncio
@private_profile_test
async def test_a_cancelled_profiles_reload_finishes_under_the_mount_lock(
    request, monkeypatch
) -> None:
    """TASK-48551: pressing Profiles on Profiles, then another row.

    The second press cancels the first. The lock has to stay held until the new
    library has mounted, or the second press removes it half built.
    """
    app = _SpeechHost({"view": "profiles"})
    screen = app.screen_under_test
    composing, gate = asyncio.Event(), asyncio.Event()

    async with app.run_test(size=(150, 55)) as pilot:
        await _wait_until(
            pilot, lambda: len(screen.query("#stts-profile-table")) == 1
        )
        window = screen.stts_window
        real_compose = STTSProfileLibrary._compose

        async def held_compose(pane) -> None:
            composing.set()
            await gate.wait()
            await real_compose(pane)

        monkeypatch.setattr(STTSProfileLibrary, "_compose", held_compose)
        reload = asyncio.create_task(window.request_view("profiles"))
        try:
            await until(composing.is_set, "Profiles never reloaded", 30)
            reload.cancel()
            await asyncio.wait({reload})
            assert window._view_mount_lock.locked()
        finally:
            gate.set()
        await until(lambda: not window._view_mount_lock.locked(), timeout=30)
        assert app._exception is None
        assert len(screen.query("#stts-profile-table")) == 1


@pytest.mark.asyncio
@private_profile_test
async def test_exit_while_the_playground_mounts_frees_the_mount_lock(
    request, monkeypatch, tts_service
) -> None:
    """TASK-48551: the wait for the playground's pickers ends if they never come."""
    app = _SpeechHost({"view": "settings"})
    screen = app.screen_under_test
    composing, gate = asyncio.Event(), asyncio.Event()
    real_compose = SpeechPlaygroundPane._compose

    async def held_compose(pane) -> None:
        composing.set()
        await gate.wait()
        await real_compose(pane)

    monkeypatch.setattr(SpeechPlaygroundPane, "_compose", held_compose)

    async with app.run_test(size=(150, 55)) as pilot:
        await _wait_until(pilot, lambda: len(screen.query("#voice-blends")) == 1)
        window = screen.stts_window
        try:
            screen.query_one("#lab-speech-row-playground", Button).press()
            await until(composing.is_set, "the playground never composed", 30)
            app._exit = True  # What App.exit and TldwCli._shutdown set.
            gate.set()
            await until(
                lambda: not window._view_mount_lock.locked(),
                "still waiting for pickers that cannot mount",
                30,
            )
        finally:
            gate.set()
            app._exit = False  # Let run_test's own teardown run as usual.


@pytest.mark.asyncio
@private_profile_test
async def test_playground_link_only_for_kokoro(request, tts_service) -> None:
    app = _SpeechHost({"view": "playground", "provider": "openai"})
    screen = app.screen_under_test

    def link_count() -> int:
        return len(screen.query("#tts-open-voice-mixer-btn"))

    async with app.run_test(size=(150, 55)) as pilot:
        await _wait_until(pilot, lambda: _playground_ready(screen))
        provider = screen.query_one("#tts-provider-select", Select)
        await _wait_until(pilot, lambda: provider.value == "openai")
        await pilot.pause()
        assert link_count() == 0

        provider.value = "kokoro"
        await _wait_until(pilot, lambda: link_count() == 1)
        row = screen.query_one("#kokoro-mixer-row")
        assert row.has_class("speech-source-row")
        link = screen.query_one("#tts-open-voice-mixer-btn", Button)
        assert link.label.plain == "Mix a voice"
        assert link.tooltip == "Blend Kokoro voices into your own voice"
        # On screen, not merely mounted: the row sits under the text box.
        await _wait_until(pilot, lambda: link.region.height >= 1)

        provider.value = "openai"
        await _wait_until(pilot, lambda: link_count() == 0)

        provider.value = "kokoro"
        await _wait_until(pilot, lambda: link_count() == 1)
        screen.query_one("#tts-open-voice-mixer-btn", Button).press()
        await _wait_until(pilot, lambda: _mixer_open(screen))
        assert screen.stts_window._voice_tool_origin is None
        assert not screen.query("#speech-destination-back")


@pytest.mark.asyncio
@private_profile_test
async def test_use_selects_mix_in_playground(request, tts_service) -> None:
    app = _SpeechHost({"view": "playground", "provider": "openai"})
    screen = app.screen_under_test

    async with app.run_test(size=(150, 55)) as pilot:
        await _wait_until(pilot, lambda: _playground_ready(screen))
        window = screen.stts_window
        assert await window.request_view("blends")
        await _wait_until(pilot, lambda: _mixer_open(screen))

        screen.query_one(VoiceMixerPane).post_message(
            KokoroMixUseRequested("mix:starter-grace")
        )
        await _wait_until(
            pilot,
            lambda: window.current_view == "playground" and _playground_ready(screen),
        )
        provider = screen.query_one("#tts-provider-select", Select)
        voice = screen.query_one("#tts-voice-select", Select)
        await _wait_until(
            pilot,
            lambda: provider.value == "kokoro" and voice.value == "mix:starter-grace",
        )
        # The Kokoro playground offers the link back to the mixer.
        await _wait_until(
            pilot, lambda: len(screen.query("#tts-open-voice-mixer-btn")) == 1
        )


def _settings_ready(screen: STTSScreen) -> bool:
    panes = list(screen.query(SpeechSettingsPane))
    return bool(
        panes
        and panes[0].query("#studio-tts-model-mode #label")
        and "Loading" not in str(screen.query_one("#studio-tts-status").render())
    )


@pytest.mark.asyncio
@private_profile_test
async def test_refused_use_leaves_playground_axes_unchanged(
    request, tts_service
) -> None:
    """Cancelling the dirty-Studio leave prompt must not seed the next playground.

    Discarding instead asks once, then seeds the mix and opens the playground.
    """
    app = _SpeechHost({"view": "settings"})
    screen = app.screen_under_test

    async with app.run_test(size=(150, 55)) as pilot:
        await _wait_until(pilot, lambda: _settings_ready(screen))
        pane = screen.query_one(SpeechSettingsPane)
        pane.query_one("#studio-tts-model-mode", Select).value = "exact"
        await pilot.pause()
        pane.query_one("#studio-tts-model-id", Input).value = "keep-this-draft"
        await pilot.pause()
        assert pane.is_dirty
        window = screen.stts_window
        window._playground_axis_values.update(
            {"tts-provider-select": "openai", "tts-model-select": "tts-1"}
        )
        before = dict(window._playground_axis_values)
        cancel = AsyncMock(return_value="cancel")
        pane._ask_leave_choice = cancel

        window.post_message(KokoroMixUseRequested("mix:starter-grace"))
        await _wait_until(pilot, lambda: cancel.await_count == 1)
        await pilot.pause()

        assert window.current_view == "settings"
        assert window._playground_axis_values == before

        discard = AsyncMock(return_value="discard")
        pane._ask_leave_choice = discard
        window.post_message(KokoroMixUseRequested("mix:starter-grace"))
        await _wait_until(
            pilot,
            lambda: window.current_view == "playground" and _playground_ready(screen),
        )
        voice = screen.query_one("#tts-voice-select", Select)
        await _wait_until(pilot, lambda: voice.value == "mix:starter-grace")
        assert screen.query_one("#tts-provider-select", Select).value == "kokoro"
        assert discard.await_count == 1
