"""Full-app child for the terminal-handoff spike: the real Chatbook app.

Runs ``TldwCli`` itself, through the app's own ``python -m tldw_chatbook.app``
entry, in a private profile, with the handoff mixin added on top. The only
settings written are the ones a user could set (see ``private_profile.py``).

Usage: python child_full.py --profile <private profile dir> --provider-url http://127.0.0.1:<port>

With ``HANDOFF_PAUSE_POLL=1`` the Console screen's 0.2 s run poll is paused
while the app is hidden and owes one sync when the app comes back. That is an
experiment on the running application from outside; no product file changes.
"""

# Profile selection must precede imports that read Chatbook configuration.
# ruff: noqa: E402

from __future__ import annotations

import argparse
import os
import sys
import threading
from pathlib import Path

SPIKE = Path(__file__).resolve().parent
sys.path.insert(0, str(SPIKE.parents[1]))  # the repository root
sys.path.insert(0, str(SPIKE))
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--profile", type=Path, required=True)
parser.add_argument("--provider-url", required=True)
parser.add_argument("--model", default="stub-model")
parser.add_argument("--set", action="append", default=[], metavar="SECTION:KEY=JSON",
                    help="one more config value to save before the app starts")
args = parser.parse_args()
if os.environ.get("TERM") == "dumb":
    os.environ.pop("TERM")

import quiet_start  # noqa: F401 - first: the host's start lines stay off the terminal

import private_profile

private_profile.enter(args.profile)
os.environ["HANDOFF_WINRESIZE"] = "0"  # the production driver adapter must do this itself

from handoff_child import GUARD, QUIT_MODE, HandoffMixin, log, ui_crash_exit_code

log(kind="start", guard=GUARD, quit_mode=QUIT_MODE, pid=os.getpid(), app="full",
    main_thread=threading.main_thread().native_id)

# Importing the app admits startup (ADR-126) and loads configuration.
import tldw_chatbook.app as app_module
from tldw_chatbook import app_entry

saved, sections = private_profile.save_settings(args.provider_url, args.model, args.set)
log(kind="config_saved", ok=saved, sections=sections)

import weakref

from textual.binding import Binding

PAUSE_POLL = os.environ.get("HANDOFF_PAUSE_POLL", "0") == "1"
COUNTS = {"poll_ticks": 0, "paused": 0, "resumed": 0, "catch_up": 0}
_COUNTED: weakref.WeakSet = weakref.WeakSet()
_PAUSED: weakref.WeakSet = weakref.WeakSet()


def _count_ticks(timer) -> None:  # type: ignore[no-untyped-def]
    """Count the poll's ticks. The product's own functions stay untouched:
    several of them are checked by identity, so only the timer is wrapped."""
    if timer in _COUNTED:
        return
    tick = timer._callback

    async def counted() -> None:
        COUNTS["poll_ticks"] += 1
        await tick()

    timer._callback = counted
    _COUNTED.add(timer)


class HandoffTldwCli(HandoffMixin, app_module.TldwCli):
    BINDINGS = [Binding("ctrl+b", "to_shell", "Back to shell", priority=True)]

    def on_mount(self) -> None:
        # Textual also runs TldwCli.on_mount: handlers on every class run.
        self.set_interval(0.05, self._beat)
        self.handoff_start()

    def _poll_timers(self):  # type: ignore[no-untyped-def]
        """The Console screens' run-poll timers that exist right now."""
        for screen in self.screen_stack:
            timer = getattr(screen, "_console_transcript_sync_timer", None)
            if timer is not None:
                yield screen, timer

    def _stats(self) -> dict[str, object]:
        return {**super()._stats(), "poll_ticks": COUNTS["poll_ticks"]}

    def _beat(self) -> None:
        self.handoff_beat()
        self._scan_poll()

    def _scan_poll(self) -> None:
        for _screen, timer in self._poll_timers():
            _count_ticks(timer)
            if PAUSE_POLL and self._handoff_suspended and timer not in _PAUSED:
                timer.pause()
                _PAUSED.add(timer)
                COUNTS["paused"] += 1

    def handoff_hidden(self) -> None:
        self._scan_poll()
        log(kind="poll", at="hidden", pause=PAUSE_POLL, **COUNTS)

    def handoff_showing(self) -> None:
        log(kind="poll", at="showing", pause=PAUSE_POLL, **COUNTS)
        for screen, timer in self._poll_timers():
            if timer not in _PAUSED:
                continue
            _PAUSED.discard(timer)
            timer.resume()
            COUNTS["resumed"] += 1
            # The tick the paused poll owes, at once, on the screen's own
            # queue. It is the poll's own function, so it also stops the timer
            # if the run settled while the app was away.
            screen.call_later(timer._callback)
            COUNTS["catch_up"] += 1


def tell_image_answer() -> None:
    """The shell asked the terminal about images (ADR-385 Q8). Hand its answer
    to ``textual_image``, which asks at import, has no public way to be told,
    and keeps its answer in one place: with that filled in it does not ask."""
    if os.environ.get("HANDOFF_TERM_ANSWERED") is None:
        return
    try:
        from textual_image import _terminal
    except Exception as error:  # noqa: BLE001 - an optional dependency
        log(kind="image_answer", told=False, error=repr(error)[:200])
        return
    width, _, height = (os.environ.get("HANDOFF_TERM_CELL") or "").partition("x")
    known = width.isdigit() and height.isdigit() and int(width) > 0 and int(height) > 0
    cell = _terminal.CellSize(int(width), int(height)) if known else _terminal.CellSize(10, 20)
    answer = _terminal.TerminalCapabilities(
        cell, sixel=os.environ.get("HANDOFF_TERM_SIXEL") == "1",
        tgp=os.environ.get("HANDOFF_TERM_TGP") == "1")
    _terminal.probe_terminal._result = answer  # type: ignore[attr-defined]
    log(kind="image_answer", told=True,
        terminal_answered=os.environ.get("HANDOFF_TERM_ANSWERED") == "1",
        sixel=answer.sixel, tgp=answer.tgp, cell=list(cell), cell_from_terminal=known)


if __name__ == "__main__":
    app_entry.TldwCli = HandoffTldwCli
    sys.argv = [sys.argv[0], "--no-splash"]
    log(kind="app_entry")
    try:
        tell_image_answer()
        if os.environ.get("HANDOFF_TEST_FAIL_AT_START") == "1":
            raise RuntimeError("test: the host fails while it starts")
        app_entry._run_module_main()
        if ui_crash_exit_code():
            # The application's entry point does not pass Textual's return
            # code on: after a crash of the UI it ends with code 0.
            log(kind="exit_code_passed_on", code=ui_crash_exit_code())
            raise SystemExit(ui_crash_exit_code())
    except BaseException as error:  # what ended an interrupted start
        log(kind="entry_raised", error=repr(error)[:300])
        raise
    finally:
        log(kind="poll", at="exit", pause=PAUSE_POLL, **COUNTS)
        log(kind="exit")
