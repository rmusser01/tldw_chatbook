"""Headless Library-screen click-latency probe.

Boots the real LibraryScreen in a pilot, then clicks around the rail modes,
recording for each click:
  * wall time from press() to settle,
  * how many whole-screen recompose(recompose=True) calls fired,
  * cumulative time spent inside Compositor.render_full_update, and
  * main-thread stall stacks sampled at 5ms while the click was in flight.

After the rail clicks it opens media rows (TASK-41761): row 0 and row 1 in
turn, six times each, leaving the viewer between opens. Each open adds
``paint``, the time from the press to the first frame that holds that item's
text in the reader, and ``wrcmp``, every ``Widget.recompose`` that ran
(``recmp`` sees only a screen's ``refresh(recompose=True)``). The median lines
under the table leave out each row's first open, which pays the one-off costs.

Reproduces recompose / DB / compute stalls; terminal-render bytes are absent
(headless), which is fine -- a click that freezes then recovers is main-thread
compute, not output volume. Headless numbers therefore EXCLUDE terminal-write
cost -- this is an instrument for main-thread stalls, not end-to-end latency.

Checked in by the Library decomposition foundation plan
(Docs/superpowers/plans/2026-09-01-library-decomposition-foundation.md, Task 4)
per the design spec
(Docs/superpowers/specs/2026-09-01-library-screen-decomposition-design.md, "PR 0b").
Use it for before/after evidence around each extraction PR: a pure move must
not move these numbers outside noise (recipe doc:
backlog/docs/library-decomposition-recipe.md).

Usage: .venv/bin/python Helper_Scripts/library_click_probe.py [0|1]
The argument is the media row opened first (default 0); the order-swapped run
passes 1. The probe runs in the test suite's own sandbox profile, never in the
caller's (see the imports).
"""
from __future__ import annotations

import asyncio
import collections
import os
import statistics
import sys
import tempfile
import threading
import time
from pathlib import Path

from textual._compositor import Compositor
from textual.widget import Widget
from textual.widgets import Button

# Repo-root-relative resolution (mirrors Helper_Scripts/console_latency_probe.py) --
# no absolute, machine-specific paths. The local imports below must follow this
# sys.path insert, which is why they trip E402 (module-level import not at the
# top of the file) -- each one is annotated `# noqa: E402` deliberately, not
# because the ordering was overlooked.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Isolation, before any app import (TASK-41761). The app resolves its profile
# from HOME (USERPROFILE on Windows) and TLDW_CONFIG_PATH, and ignores
# XDG_DATA_HOME (Backup_Recovery/profile_paths.py). The suite's bootstrap points
# all of them, and XDG_CONFIG_HOME/XDG_DATA_HOME, at a fresh sandbox it removes
# at exit, refuses writes to the real profile, and denies network egress. Drop
# what would hand it a root that is not fresh, and the XDG names it leaves.
for _name in (
    "TLDW_TEST_CONFIG_ROOT",
    "TLDW_TEST_CONFIG_ROOT_OWNER",
    "PYTEST_XDIST_WORKER",
    "TLDW_TEST_REAL_KEYRING",
    "XDG_CACHE_HOME",
    "XDG_STATE_HOME",
):
    os.environ.pop(_name, None)
import Tests.conftest  # noqa: E402,F401
from tldw_chatbook.Backup_Recovery import profile_paths  # noqa: E402

_SANDBOX = Path(os.environ["TLDW_TEST_CONFIG_ROOT"]).resolve()
# The test app's own mkdtemp folders go with the sandbox.
tempfile.tempdir = str(_SANDBOX)
for _path in (
    Path.home(),
    profile_paths.effective_config_path(),
    profile_paths.default_config_path(),
    profile_paths.selected_default_base_data_dir(),
):
    if not _path.resolve().is_relative_to(_SANDBOX):
        raise SystemExit(f"refusing to run: {_path} is outside the probe's sandbox")

from Tests.UI.app_factory import _build_test_app  # noqa: E402
from Tests.UI.test_library_shell import (  # noqa: E402
    LIBRARY_TEST_SIZE,
    LibraryHarness,
    _active_library_screen,
    _seed_conversations,
    _two_conversations,
    _two_media_items,
    _wait_for_library_shell,
    _wait_for_selector,
)
from tldw_chatbook.UI.Navigation.base_app_screen import BaseAppScreen  # noqa: E402
from tldw_chatbook.Widgets.Library.library_media_content import (  # noqa: E402
    LibraryMediaContentBody,
)

#: Main-thread stall sampler tick, in seconds. The sampler thread sleeps
#: this long between `sys._current_frames()` snapshots, and the settle loop
#: in `_click` polls the pilot on the same cadence. Every "how many ms did
#: this bucket of samples represent" computation below derives its
#: milliseconds-per-sample multiplier from this one constant instead of a
#: repeated `5` literal, so the interval can only drift in one place.
_SAMPLE_INTERVAL_SECONDS = 0.005
#: int, not float: `_report`'s table formats idle/busy ms with `:6d`, so this
#: must stay a whole number of milliseconds the way the old `* 5` literal did.
_SAMPLE_INTERVAL_MS = int(_SAMPLE_INTERVAL_SECONDS * 1000)
#: Opens of each media row.
_ROW_OPENS = 6
#: How much of an item's text names it on one painted line: past the prefix
#: the two items share, inside the reader's width at LIBRARY_TEST_SIZE.
_TEXT_START = 28

STATE = {
    "recompose_targets": [],   # (typename,) per recompose(recompose=True)
    "full_updates": 0,
    "full_update_ms": 0.0,
    "pending": None,
    "samples": collections.Counter(),
    "main_tid": threading.get_ident(),
    "sampling": True,
    "idle_samples": 0,
    "busy_samples": 0,
    "widget_recomposes": 0,
    "detail": None,            # the opened item's text, until it is painted
    "painted_at": None,
}
_LOCK = threading.Lock()


def _fmt(frame):
    c = frame.f_code
    fn = c.co_filename
    tag = "app:" if "/tldw_chatbook/" in fn else ("lib:" if "site-packages" in fn or "/textual/" in fn else "")
    return f"{tag}{fn.split('/')[-1]}:{frame.f_lineno}:{c.co_name}"


def _stack(frame, n=8):
    out = []
    d = 0
    while frame is not None and d < 30:
        out.append(_fmt(frame))
        frame = frame.f_back
        d += 1
    return tuple(out[:n])


def _is_idle(stack):
    top = stack[0] if stack else ""
    return "selectors.py" in top and ":select" in top


def _sampler():
    while STATE["sampling"]:
        time.sleep(_SAMPLE_INTERVAL_SECONDS)
        with _LOCK:
            if STATE["pending"] is None:
                continue
        frames = sys._current_frames()
        main = frames.get(STATE["main_tid"])
        if main is not None:
            st = _stack(main)
            with _LOCK:
                STATE["samples"][st] += 1
                if _is_idle(st):
                    STATE["idle_samples"] += 1
                else:
                    STATE["busy_samples"] += 1


def _install():
    orig_refresh = BaseAppScreen.refresh

    def refresh(self, *a, **k):
        if k.get("recompose"):
            with _LOCK:
                STATE["recompose_targets"].append(type(self).__name__)
        return orig_refresh(self, *a, **k)

    BaseAppScreen.refresh = refresh

    orig_full = Compositor.render_full_update

    def full(self, *a, **k):
        t0 = time.perf_counter()
        r = orig_full(self, *a, **k)
        with _LOCK:
            STATE["full_updates"] += 1
            STATE["full_update_ms"] += (time.perf_counter() - t0) * 1000
        return r

    Compositor.render_full_update = full

    orig_recompose = Widget.recompose

    async def recompose(self):
        with _LOCK:
            STATE["widget_recomposes"] += 1
        return await orig_recompose(self)

    Widget.recompose = recompose

    orig_update = Compositor.render_update

    def update(self, *a, **k):
        r = orig_update(self, *a, **k)
        # Before this frame's check. The frames between the detail's layout and
        # its text are checked too, inside the time: about 3 ms a row open.
        t = time.perf_counter()
        if STATE["detail"] is not None and _shows(self, STATE["detail"]):
            STATE["painted_at"] = t
            STATE["detail"] = None
        return r

    Compositor.render_update = update

    # Count widget mounts and removes (mount-storm signal).
    from textual.app import App

    STATE["mounts"] = 0
    STATE["removes"] = 0

    o_register = App._register

    def register(self, parent, *widgets, **k):
        r = o_register(self, parent, *widgets, **k)
        with _LOCK:
            STATE["mounts"] += len(widgets)
        return r

    App._register = register

    o_unregister = App._unregister

    def unregister(self, widget, *a, **k):
        with _LOCK:
            STATE["removes"] += 1
        return o_unregister(self, widget, *a, **k)

    App._unregister = unregister


def _shows(compositor, text):
    """Whether the composed frame holds the start of ``text`` in the reader.

    The layout alone is not enough: the raw view is laid out with no lines in
    it some frames before its text.
    """
    for widget, (region, _clip) in compositor.visible_widgets.items():
        if isinstance(widget, LibraryMediaContentBody) and widget.content == text:
            rows = compositor.render_strips()[region.y : region.bottom]
            return any(text[:_TEXT_START] in strip.text for strip in rows)
    return False


async def _settle(pilot, passes=40, delay=0.01):
    for _ in range(passes):
        await pilot.pause(delay)


async def _click(screen, pilot, label, button_id, detail=None):
    matches = screen.query(f"#{button_id}")
    if not matches:
        return {"label": label, "missing": True}
    with _LOCK:
        STATE["pending"] = label
        STATE["recompose_targets"] = []
        fu0 = STATE["full_updates"]
        fm0 = STATE["full_update_ms"]
        mo0 = STATE["mounts"]
        rm0 = STATE["removes"]
        wr0 = STATE["widget_recomposes"]
        STATE["detail"] = detail
        STATE["painted_at"] = None
        STATE["samples"] = collections.Counter()
        STATE["idle_samples"] = 0
        STATE["busy_samples"] = 0
    nodes_before = len(screen.query("*"))
    t0 = time.perf_counter()
    last = t0
    max_gap = 0.0
    matches.first(Button).press()
    # condition-based settle: quiet when no full-update for ~120ms, capped at 3s
    quiet = 0
    fu_seen = STATE["full_updates"]
    for _ in range(600):
        await pilot.pause(_SAMPLE_INTERVAL_SECONDS)
        now = time.perf_counter()
        gap = (now - last) * 1000
        if gap > max_gap:
            max_gap = gap
        last = now
        with _LOCK:
            cur_fu = STATE["full_updates"]
        if cur_fu == fu_seen:
            quiet += 1
        else:
            quiet = 0
            fu_seen = cur_fu
        # ~120ms quiet, and the opened item's text painted
        if quiet >= 24 and (now - t0) > 0.15 and STATE["detail"] is None:
            break
        if now - t0 > 3.0:
            break
    dur = (time.perf_counter() - t0) * 1000
    nodes_after = len(screen.query("*"))
    with _LOCK:
        rc = list(STATE["recompose_targets"])
        fu = STATE["full_updates"] - fu0
        fm = STATE["full_update_ms"] - fm0
        mo = STATE["mounts"] - mo0
        rm = STATE["removes"] - rm0
        wr = STATE["widget_recomposes"] - wr0
        painted_at = STATE["painted_at"]
        STATE["detail"] = None
        samples = STATE["samples"].most_common(5)
        idle = STATE["idle_samples"]
        busy = STATE["busy_samples"]
        STATE["pending"] = None
    return {
        "label": label, "dur": dur, "max_gap": max_gap, "rc": len(rc), "wr": wr,
        "opened": detail is not None,
        "paint": None if painted_at is None else (painted_at - t0) * 1000,
        "fu": fu, "fm": fm, "mounts": mo, "removes": rm,
        "nodes_before": nodes_before, "nodes_after": nodes_after,
        "targets": rc, "samples": samples,
        "idle_ms": idle * _SAMPLE_INTERVAL_MS, "busy_ms": busy * _SAMPLE_INTERVAL_MS,
    }


async def _open_media_rows(screen, pilot, first_row):
    """Open both media rows in turn, ``_ROW_OPENS`` times each."""
    texts = {item["title"]: item["content"] for item in _two_media_items()}
    results = []
    for index in [first_row, 1 - first_row] * _ROW_OPENS:
        row_id = f"library-media-row-{index}"
        # The list recomposes on the way back; press only the settled row
        # (`_click` queries it again at the press).
        await _wait_for_selector(screen, pilot, f"#{row_id}")
        await _settle(pilot, passes=30)
        label = str(screen.query_one(f"#{row_id}", Button).label)
        (text,) = [text for title, text in texts.items() if title in label]
        results.append(
            await _click(screen, pilot, f"media row {index} (open)", row_id, text)
        )
        # The seam Back and Escape share; the Back button is compact-only.
        screen._media_controller._exit_library_media_viewer()
        await _settle(pilot, passes=30)
    return results


async def main() -> None:
    """Run the Library click-latency probe and print its report.

    Boots a headless ``LibraryHarness`` app, installs the recompose/
    render/mount instrumentation (`_install`), replays a fixed sequence of
    rail clicks (media/notes switches and re-clicks, see `main`'s local
    `clicks` list), then opens media rows (`_open_media_rows`), and prints
    the settle-time table via `_report`.

    Intended to be run as a script
    (``.venv/bin/python Helper_Scripts/library_click_probe.py``), not
    imported -- it mutates process-global state (`STATE`) and monkeypatches
    `BaseAppScreen.refresh`, `Widget.recompose`,
    `Compositor.render_full_update`/`render_update`, and
    `App._register`/`_unregister` for the lifetime of the process.
    """
    if sys.argv[1:] not in ([], ["0"], ["1"]):
        raise SystemExit("usage: library_click_probe.py [0|1]")
    first_row = int((sys.argv[1:] or ["0"])[0])
    _install()
    t = threading.Thread(target=_sampler, daemon=True)
    t.start()

    base = _build_test_app()
    _seed_conversations(
        base, _two_conversations(), notes=None, media=_two_media_items()
    )
    app = LibraryHarness(base)
    results = []
    async with app.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(app)
        await _wait_for_library_shell(screen, pilot)
        await _settle(pilot, passes=30)
        # disclose full rail if compact
        if screen.query("#library-rail-explore-all"):
            screen.query_one("#library-rail-explore-all", Button).press()
            await _settle(pilot, passes=30)

        clicks = [
            ("media (switch-in)", "library-row-browse-media"),
            ("media (re-click same)", "library-row-browse-media"),
            ("media (re-click same2)", "library-row-browse-media"),
            ("notes (switch)", "library-row-browse-notes"),
            ("notes (re-click same)", "library-row-browse-notes"),
            ("media (switch-back)", "library-row-browse-media"),
            ("notes (switch)2", "library-row-browse-notes"),
            ("media (switch-back)2", "library-row-browse-media"),
        ]
        for label, bid in clicks:
            res = await _click(screen, pilot, label, bid)
            results.append(res)
        results += await _open_media_rows(screen, pilot, first_row)

    STATE["sampling"] = False
    _report(results)


def _report(results):
    print("\n" + "=" * 92)
    print("LIBRARY CLICK LATENCY (headless; terminal-write bytes NOT measured)")
    print("=" * 92)
    hdr = f"{'interaction':22} {'settle':>7} {'maxgap':>7} {'recmp':>5} {'full':>4} {'fullms':>6} {'mnt':>4} {'busyms':>6} {'waitms':>6} {'nodes':>6} {'wrcmp':>5} {'paint':>6}"
    print("\n" + hdr)
    worst = None
    for r in results:
        if r.get("missing"):
            print(f"{r['label']:22} {'--- missing ---':>30}")
            continue
        paint = "-" if r["paint"] is None else f"{r['paint']:.0f}"
        flag = "  <== FREEZE" if r["max_gap"] > 200 else ("  <== slow" if r["dur"] > 250 else "")
        print(f"{r['label']:22} {r['dur']:7.0f} {r['max_gap']:7.0f} {r['rc']:5d} "
              f"{r['fu']:4d} {r['fm']:6.1f} {r['mounts']:4d} {r['busy_ms']:6d} {r['idle_ms']:6d} "
              f"{r['nodes_after']:6d} {r['wr']:5d} {paint:>6}{flag}")
        if worst is None or r["max_gap"] > worst["max_gap"]:
            worst = r
    for label in sorted({r["label"] for r in results if r.get("opened")}):
        rows = [r for r in results if r["label"] == label][1:]
        paints = [r["paint"] for r in rows if r.get("paint") is not None]
        if paints:
            print(f"{label}: n={len(paints)} of {len(rows)}, press to painted detail median "
                  f"{statistics.median(paints):.0f} ms ({min(paints):.0f}-{max(paints):.0f})")
        else:
            print(f"{label}: the detail was never painted")
    if worst:
        print(f"\nLONGEST MAIN-THREAD BLOCK: {worst['label']}  max_gap={worst['max_gap']:.0f} ms "
              f"(settle {worst['dur']:.0f} ms, {worst['mounts']} mounts / {worst['removes']} removes, "
              f"{worst['nodes_before']}->{worst['nodes_after']} nodes)")
        print("  what the main thread was doing (5ms samples):")
        for stack, n in worst["samples"]:
            tag = "  [IDLE-WAIT]" if ("selectors.py" in stack[0] and ":select" in stack[0]) else ""
            print(f"    ~{n * _SAMPLE_INTERVAL_MS} ms{tag}:")
            for line in stack[:7]:
                print(f"       {line}")
    print("=" * 92)


if __name__ == "__main__":
    asyncio.run(main())
