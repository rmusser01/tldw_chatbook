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

from handoff_child import GUARD, QUIT_MODE, HandoffMixin, log, ui_crash_exit_code


class LegacyApp(HandoffMixin, App):
    CSS = """
    #marker { height: 3; border: round green; }
    #log { height: 1fr; }
    """
    BINDINGS = [Binding("ctrl+b", "to_shell", "Back to shell", priority=True)]

    def compose(self) -> ComposeResult:
        yield Static("TEXTUAL-LEGACY tick=0", id="marker")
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
