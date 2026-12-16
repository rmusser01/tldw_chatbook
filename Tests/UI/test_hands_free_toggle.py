"""Visible hands-free toggle (task-18911 fix 2).

The Switch in the Console status header is the soft-keyboard-only
user's entry/exit for hands-free mode -- the mode was previously
keybinding-only (ctrl+shift+h / escape).
"""

import pytest
from textual.widgets import Switch

from Tests.UI.app_factory import _build_test_app
from Tests.UI.hands_free_consent_support import accept_hands_free_consent
from tldw_chatbook.Chat.console_hands_free import HandsFreeController


@pytest.mark.asyncio
async def test_switch_renders_and_toggles_hands_free(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # This is a UI lifecycle test, not an STT integration test. Entering the
    # real loop opens the microphone and can initialize optional native ML
    # backends, which makes the test machine-dependent.
    def enter_without_capture(
        controller: HandsFreeController,
        capture_live: bool,
    ) -> None:
        del capture_live
        controller._transition("listening")

    monkeypatch.setattr(HandsFreeController, "enter", enter_without_capture)
    app = _build_test_app(configured_default="chat")
    async with app.run_test(size=(120, 40)) as pilot:
        for _ in range(200):
            await pilot.pause(0.02)
            if type(app.screen).__name__ == "ChatScreen":
                break
        await pilot.pause(0.5)
        s = app.screen
        composer = s.query_one("#console-native-composer")
        voice_pop = s.query_one("#console-voice-popover")
        hf_row = voice_pop.query_one("#console-voice-popover-hands-free")
        mic = composer.query_one("#console-dictation")
        assert "Hands-free: Off" in str(hf_row.label)
        assert not mic.has_class("console-voice-options-active")

        await pilot.click("#console-dictation-menu-trigger")
        await pilot.pause(0.1)
        assert voice_pop.display is True
        await pilot.click("#console-voice-popover-hands-free")
        # TASK-33626.1: turning Hands-free on asks the Speak replies consent.
        await accept_hands_free_consent(app, pilot)
        await pilot.pause(0.4)
        # hands-free session should now be active and indicator + popover label reflect On
        assert "Hands-free: On" in str(hf_row.label)
        assert mic.has_class("console-voice-options-active")
        active = s._console_hands_free is not None
        assert active is True, "hands-free session started via voice popover"

        # exit via the voice popover again
        await pilot.click("#console-dictation-menu-trigger")
        await pilot.pause(0.1)
        await pilot.click("#console-voice-popover-hands-free")
        await pilot.pause(0.4)
        assert s._console_hands_free is None, "hands-free session ended via voice popover"
        assert "Hands-free: Off" in str(hf_row.label)
