"""A Speech pane that goes away while it mounts must not end the app (TASK-48551).

Textual mounts no children into a pane that is being removed, or into any pane
once the app is exiting, but still sends it `Mount`. The Voice Mixer's own case
is in ``test_voice_mixer_pane.py``.
"""

from __future__ import annotations

import asyncio
from importlib import import_module
from types import SimpleNamespace

import pytest
from textual.app import App
from textual.css.query import NoMatches
from textual.widgets.text_area import Selection


async def _no_profile_service():
    return None


_PANES = {
    "playground": ("Speech.speech_playground_pane", "SpeechPlaygroundPane", ()),
    "profiles": (
        "stts_profile_library",
        "STTSProfileLibrary",
        (_no_profile_service,),
    ),
    "settings": ("Speech.speech_settings_pane", "SpeechSettingsPane", ()),
    "voice-cloning": ("Voice_Cloning_Window", "VoiceCloningWindow", ()),
    "effects": ("Speech.speech_effects_pane", "SpeechEffectsPane", ()),
    "audiobook": ("STTS_Window", "AudioBookGenerationWidget", ()),
    "dictation": ("Dictation_Window_Improved", "ImprovedDictationWindow", ()),
}


def test_every_speech_view_is_covered() -> None:
    from tldw_chatbook.UI.STTS_Window import STTS_VIEW_KEYS

    # "blends", the Voice Mixer, is in test_voice_mixer_pane.py.
    assert set(_PANES) | {"blends"} == STTS_VIEW_KEYS


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile  # Some panes read their settings from config.
@pytest.mark.parametrize("ending", ("removed", "app exits"))
@pytest.mark.parametrize("view", _PANES)
async def test_a_speech_pane_going_away_while_it_mounts_does_not_raise(
    monkeypatch, view, ending
) -> None:
    module, name, args = _PANES[view]
    pane_class = getattr(import_module(f"tldw_chatbook.UI.{module}"), name)
    composing, gate = asyncio.Event(), asyncio.Event()
    real_compose = pane_class._compose

    async def held_compose(pane) -> None:
        composing.set()
        await gate.wait()
        await real_compose(pane)

    monkeypatch.setattr(pane_class, "_compose", held_compose)
    app = App()
    async with app.run_test() as pilot:
        pane = pane_class(*args)
        mounting = app.screen.mount(pane)
        await composing.wait()
        try:
            if ending == "removed":
                removal = pane.remove()
                gate.set()
                await removal
            else:
                app._exit = True  # What App.exit and TldwCli._shutdown set.
                gate.set()
                await mounting
                assert not pane._pruning and not pane._closing, "exit alone"
            await pilot.pause(0.2)  # Past the panes' 0.1 s start-up timers.
            assert not pane.children
            assert app._exception is None
        finally:
            app._exit = False  # Let run_test's own teardown run as usual.


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_leaving_dictation_while_it_mounts_writes_no_settings(monkeypatch) -> None:
    """TASK-48551: a pane removed before its `Mount` runs saves nothing.

    `Mount` is dropped for a pane that is going away, but the `Changed` events
    its new controls posted still arrive, and `on_unmount` flushes edits.
    """
    from tldw_chatbook.UI.Dictation_Window_Improved import ImprovedDictationWindow

    written: list[dict] = []
    monkeypatch.setattr(
        ImprovedDictationWindow,
        "_write_settings_snapshot",
        lambda self, snapshot: written.append(snapshot),
    )
    composed, gate = asyncio.Event(), asyncio.Event()
    real_compose = ImprovedDictationWindow._compose

    async def compose_then_hold(window) -> None:
        await real_compose(window)
        composed.set()
        await gate.wait()

    monkeypatch.setattr(ImprovedDictationWindow, "_compose", compose_then_hold)

    app = App()
    async with app.run_test():
        window = ImprovedDictationWindow()
        app.screen.mount(window)
        await composed.wait()
        assert window.query("#buffer-duration-input")
        removal = window.remove()
        gate.set()
        await removal

    assert written == []


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_a_playground_that_never_mounts_leaves_the_saved_script_alone(
    monkeypatch,
) -> None:
    """TASK-46173: its `Mount` is dropped but its `Unmount` still runs."""
    from tldw_chatbook.UI.Speech.speech_playback_mixin import (
        SpeechDraft,
        speech_editor_session,
    )
    from tldw_chatbook.UI.Speech.speech_playground_pane import SpeechPlaygroundPane

    composing, gate = asyncio.Event(), asyncio.Event()
    real_compose = SpeechPlaygroundPane._compose

    async def held_compose(pane) -> None:
        composing.set()
        await gate.wait()
        await real_compose(pane)

    monkeypatch.setattr(SpeechPlaygroundPane, "_compose", held_compose)
    app = App()
    async with app.run_test():
        session = speech_editor_session(app)
        saved = session.script = SpeechDraft("my script", Selection(), 0, 0)
        pane = SpeechPlaygroundPane()
        app.screen.mount(pane)
        await composing.wait()
        removal = pane.remove()
        gate.set()
        await removal
        assert hasattr(pane, "_script_editor"), "compose must have run"
        assert session.script is saved
        assert session.editor_token is None


def test_speech_shortcuts_ignore_a_playground_that_is_going_away() -> None:
    """TASK-46173: such a pane reports itself mounted but has no buttons."""
    from tldw_chatbook.UI.Screens.stts_screen import STTSScreen

    def no_buttons(*_args):
        raise NoMatches("the pane never got its children")

    pane = SimpleNamespace(
        is_mounted=True, _pruning=True, _closing=False, query_one=no_buttons
    )
    window = SimpleNamespace(is_attached=True, current_view="playground")
    synced: list[str] = []
    screen = SimpleNamespace(
        stts_window=window,
        _playground=lambda: pane,
        _SHORTCUT_CONTROLS=STTSScreen._SHORTCUT_CONTROLS,
        _sync_rail_active=synced.append,
        _pending_rail_target=None,
    )
    event = SimpleNamespace(window=window, mounted_view="playground", stop=lambda: None)
    STTSScreen._speech_content_changed(screen, event)
    assert synced == ["playground"]
