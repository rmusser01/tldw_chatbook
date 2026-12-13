"""Minimal Textual child with a focused text field, for the late-key runs.

The field shows what acted on the legacy UI. Keys typed while it was on
screen must be in it; keys typed after the return key must not be. Its text
is in every stats record (``field``), so the harness can read it.
"""

from __future__ import annotations

import os
import signal
import sys
import time

from textual.app import ComposeResult
from textual.widgets import Input

from child_min import LegacyApp
from handoff_child import GUARD, LATE, QUIT_MODE, log, ui_crash_exit_code


class LateKeysApp(LegacyApp):
    def compose(self) -> ComposeResult:
        yield from super().compose()
        yield Input(id="field")

    def on_mount(self) -> None:
        # Textual also runs LegacyApp.on_mount: handlers on every class run.
        self.query_one("#field", Input).focus()

    def _stats(self) -> dict[str, object]:
        return {**super()._stats(), "field": self.query_one("#field", Input).value}


def test_start() -> None:
    """Test switches for the stretch before Textual starts (shell-first runs).

    HANDOFF_TEST_START_DELAY_S stands in for the application's imports and
    app build. HANDOFF_TEST_START_SIGINT says what a Ctrl+C signal does there:
    unset, Python's own (KeyboardInterrupt); "ignore", nothing; "slow", the
    application's rule in small (the first starts an exit that takes
    HANDOFF_TEST_SLOW_EXIT_S, a second ends the process at once).
    """
    # What a start prints: on the terminal without the quiet start.
    print("test: a start line on stdout")
    print("test: a start line on stderr", file=sys.stderr)
    if os.environ.get("HANDOFF_TEST_FAIL_AT_START") == "1":
        raise RuntimeError("test: the host fails while it starts")
    delay = float(os.environ.get("HANDOFF_TEST_START_DELAY_S") or 0)
    if delay <= 0:
        return
    rule = os.environ.get("HANDOFF_TEST_START_SIGINT", "")
    signals = {"n": 0}

    def on_signal(*_: object) -> None:
        signals["n"] += 1
        log(kind="ctrl_c_signal", where="start",
            did="start exit" if signals["n"] == 1 else "hard exit")
        if signals["n"] > 1:
            os._exit(130)

    if rule == "ignore":
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    elif rule == "slow":
        signal.signal(signal.SIGINT, on_signal)
    until = time.monotonic() + delay
    while time.monotonic() < until:
        time.sleep(0.01)
        if signals["n"]:
            time.sleep(float(os.environ.get("HANDOFF_TEST_SLOW_EXIT_S") or 3))
            raise SystemExit(130)
    signal.signal(signal.SIGINT, signal.default_int_handler)


if __name__ == "__main__":
    log(kind="start", guard=GUARD, quit_mode=QUIT_MODE, late=LATE, pid=os.getpid())
    try:
        test_start()
        LateKeysApp().run()
        if ui_crash_exit_code():
            raise SystemExit(ui_crash_exit_code())  # the UI crashed: not code 0
    finally:
        log(kind="exit")
