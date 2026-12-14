"""The audio troubleshooting dialog survives being closed during its device scan."""

from __future__ import annotations

import asyncio
import threading

import pytest
from textual.app import App
from textual.widgets import Button
from textual.worker import WorkerState

from tldw_chatbook.Widgets import audio_troubleshooting_dialog as dialog_module
from tldw_chatbook.Widgets.audio_troubleshooting_dialog import (
    AudioTroubleshootingDialog,
)


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["cancelled", "resumed_in_removal"])
async def test_closing_during_the_device_scan_does_not_end_the_app(
    monkeypatch, ending
):
    """TASK-47106: Cancel during the scan. Unmount cancels the dialog's
    initialize worker, whose ``finally`` then queried a dropped child; a scan
    that returned while the dialog was being removed (children dropped, not
    yet unmounted) painted into dropped children. Either way ``NoMatches``
    ended the app."""
    entered, release, hold = threading.Event(), threading.Event(), asyncio.Event()

    class _HeldService:
        def get_audio_devices(self):
            entered.set()
            release.wait(5)
            return [{"id": 0, "name": "Microphone", "channels": 1}]

    monkeypatch.setattr(dialog_module, "LazyLiveDictationService", _HeldService)
    app = App()
    async with app.run_test(size=(120, 40)) as pilot:
        dialog = AudioTroubleshootingDialog()
        app.push_screen(dialog)
        # From here the scan thread may be parked: every exit releases it.
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            (worker,) = [
                w for w in app.workers if w.group == "audio-troubleshooting-initialize"
            ]
            if ending == "resumed_in_removal":
                # Hold the title's exit so the window stays open until the
                # worker has resumed in it.
                title = dialog.query_one(".dialog-title")
                title_exit = title._message_loop_exit

                async def held_exit():
                    await hold.wait()
                    await title_exit()

                title._message_loop_exit = held_exit
            dialog.query_one("#cancel-btn", Button).press()
            if ending == "resumed_in_removal":
                async with asyncio.timeout(5):
                    while dialog.query("#status-text"):
                        await asyncio.sleep(0)
                release.set()
            async with asyncio.timeout(5):
                while not worker.is_finished:
                    await asyncio.sleep(0.01)
        finally:
            release.set()
            hold.set()
        await pilot.pause()
        assert not dialog.is_attached
        # A cancelled scan wait() raises WorkerCancelled into the worker,
        # which may end it either way; only ERROR ends the app.
        assert worker.state in {WorkerState.CANCELLED, WorkerState.SUCCESS}, repr(
            worker.error
        )
        assert app.is_running
