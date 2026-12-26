"""A Speech pane that goes away while it mounts must not end the app (TASK-48551).

Textual mounts no children into a pane that is being removed, or into any pane
once the app is exiting, but still sends it `Mount`. The Voice Mixer's own case
is in ``test_voice_mixer_pane.py``.
"""

from __future__ import annotations

import asyncio
from importlib import import_module

import pytest
from textual.app import App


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
