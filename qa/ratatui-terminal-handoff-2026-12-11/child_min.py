"""Minimal Textual child for the terminal-handoff spike.

Stands in for the legacy Textual UI with nothing of the app in it. A 20 Hz
ticker keeps changing widgets, so Textual wants to repaint while hidden (the
stand-in for a streaming Console turn). See handoff_child.py for the handoff.
"""

from __future__ import annotations

import os

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.widgets import RichLog, Static

from handoff_child import (GUARD, QUIT_MODE, HandoffMixin, log, tell_image_answer,
                           ui_crash_exit_code)

# Test only: a picture on the first screen, drawn the named way ("tgp" is the
# Kitty graphics protocol, "halfcell" plain characters). textual_image sends a
# Kitty picture to the console's stream itself, past Textual's driver, the
# first time it renders it.
TEST_IMAGE = os.environ.get("HANDOFF_TEST_IMAGE", "")


def test_image():  # type: ignore[no-untyped-def]
    tell_image_answer()  # before the import below, which would ask the terminal
    from PIL import Image as Picture
    from textual_image import widget

    picture = Picture.new("RGB", (160, 80), (200, 40, 40))
    kind = {"tgp": widget.TGPImage, "halfcell": widget.HalfcellImage}[TEST_IMAGE]
    return kind(picture, id="image")


class LegacyApp(HandoffMixin, App):
    CSS = """
    #marker { height: 3; border: round green; }
    #log { height: 1fr; }
    #image { height: 4; width: 16; }
    """
    BINDINGS = [Binding("ctrl+b", "to_shell", "Back to shell", priority=True)]

    def compose(self) -> ComposeResult:
        yield Static("TEXTUAL-LEGACY tick=0", id="marker")
        if TEST_IMAGE:
            yield test_image()
        yield RichLog(id="log", max_lines=200)

    def on_mount(self) -> None:
        self.set_interval(0.05, self._tick)
        self.handoff_start()

    def _tick(self) -> None:
        n = self.handoff_beat()
        self.query_one("#marker", Static).update(
            f"TEXTUAL-LEGACY tick={n} keys={self._keys} size={self.size.width}x{self.size.height}"
        )
        self.query_one("#log", RichLog).write(f"stream chunk {n}")


if __name__ == "__main__":
    log(kind="start", guard=GUARD, quit_mode=QUIT_MODE, pid=os.getpid())
    try:
        LegacyApp().run()
        if ui_crash_exit_code():
            raise SystemExit(ui_crash_exit_code())  # the UI crashed: not code 0
    finally:
        log(kind="exit")
