"""Production-parts child for the terminal-handoff spike.

Same isolation and composition as qa/windows-terminal-resize-2026-10-28/native_probe.py:
the production TextualAppGuards (real Windows driver adapter, input tap,
guards), the full app CSS and the production LogsScreen, fed synthetic
records. It does NOT start the Chatbook app or its background services.

Usage: python child_prod.py --profile <private profile dir>
"""

# Profile selection must precede imports that read Chatbook configuration.
# ruff: noqa: E402

from __future__ import annotations

import argparse
import os
import sys
from collections import deque
from pathlib import Path
from types import SimpleNamespace

SPIKE = Path(__file__).resolve().parent
sys.path.insert(0, str(SPIKE.parents[1]))  # the repository root
sys.path.insert(0, str(SPIKE))
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--profile", type=Path, required=True)
args = parser.parse_args()
if os.environ.get("TERM") == "dumb":
    os.environ.pop("TERM")

from tldw_chatbook.Utils import platform_files

if not args.profile.exists():
    platform_files.os.mkdir(args.profile, 0o700)
os.environ.update(
    HOME=str(args.profile),
    USERPROFILE=str(args.profile),
    XDG_CONFIG_HOME=str(args.profile),
    XDG_DATA_HOME=str(args.profile),
    TLDW_CONFIG_PATH=str(args.profile / "config.toml"),
    PYTHON_KEYRING_BACKEND="keyring.backends.null.Keyring",
    HANDOFF_WINRESIZE="0",  # the production driver adapter must do this itself
)

from loguru import logger

logger.remove()
from textual.binding import Binding

from handoff_child import GUARD, QUIT_MODE, HandoffMixin, log
from Tests.UI.consolidated_css import APP_STYLESHEETS, ConsolidatedCSSApp
from tldw_chatbook.UI.Screens.logs_screen import LogsScreen
from tldw_chatbook.Utils.text_selection_crash_guard import TextualAppGuards


class ProdPartsApp(HandoffMixin, TextualAppGuards, ConsolidatedCSSApp):
    CSS_PATH = [str(path) for path in APP_STYLESHEETS]
    TITLE = "TLDW handoff spike"
    BINDINGS = [
        Binding("ctrl+b", "to_shell", "Back to shell", priority=True),
        ("ctrl+q", "quit", "Quit"),
    ]

    async def on_mount(self) -> None:
        data = SimpleNamespace(
            app_config={},
            _log_records=deque(
                ("INFO", "handoff.spike", f"12:00:00 fixture {i}") for i in range(60)
            ),
        )
        self._logs_screen = LogsScreen(data)
        await self.push_screen(self._logs_screen)
        self.set_interval(0.05, self._tick)
        self.handoff_start()

    def _tick(self) -> None:
        n = self.handoff_beat()
        window = self._logs_screen.logs_window
        if window is not None:
            window.append_record("INFO", "handoff.spike", f"stream chunk {n}")
        if n % 40 == 0:
            self.notify(f"toast {n}", markup=False, timeout=1.5)


if __name__ == "__main__":
    log(kind="start", guard=GUARD, quit_mode=QUIT_MODE, pid=os.getpid(), app="prod-parts")
    try:
        ProdPartsApp().run()
    finally:
        log(kind="exit")
