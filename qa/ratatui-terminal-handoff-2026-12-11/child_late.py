"""Minimal Textual child with a focused text field, for the late-key runs.

The field shows what acted on the legacy UI. Keys typed while it was on
screen must be in it; keys typed after the return key must not be. Its text
is in every stats record (``field``), so the harness can read it.
"""

from __future__ import annotations

import os

from textual.app import ComposeResult
from textual.widgets import Input

from child_min import LegacyApp
from handoff_child import GUARD, LATE, QUIT_MODE, log


class LateKeysApp(LegacyApp):
    def compose(self) -> ComposeResult:
        yield from super().compose()
        yield Input(id="field")

    def on_mount(self) -> None:
        # Textual also runs LegacyApp.on_mount: handlers on every class run.
        self.query_one("#field", Input).focus()

    def _stats(self) -> dict[str, object]:
        return {**super()._stats(), "field": self.query_one("#field", Input).value}


if __name__ == "__main__":
    log(kind="start", guard=GUARD, quit_mode=QUIT_MODE, late=LATE, pid=os.getpid())
    try:
        LateKeysApp().run()
    finally:
        log(kind="exit")
