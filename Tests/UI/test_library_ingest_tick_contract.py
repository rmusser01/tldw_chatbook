"""TASK-34000.33 structural tick fix: a registry tick paints the queue only.

Owner ruling (2026-12-10), after three targeted fixes each exposed a new
mechanism: a progress tick updates only the queue rows, in place, keyed by
job id. It never rebuilds the canvas, never runs the screen's entry-state
reconcile, and never writes focus or scroll; the footer re-registers only
when its set of actions changes.

The live r4 failure these pins reproduce (task-8-report.md "r4"): every file
that finished re-read the Library's source snapshot, and the entry reconcile
that followed detached focus from the path field and restored it -- each
restore scrolled the canvas back to the field (~0.65 s cadence at 100x30)
and a Tab landing in the detached window fell to the rail. Here the rail's
snapshot is made to change on every read, as importing files change it.

Every pin is RED on 2b2d6301b1 (the head before this fix) for the reason
its docstring states.
"""

from __future__ import annotations

import time
import traceback

import pytest
from textual import events
from textual.screen import Screen

from Tests.UI.test_library_ingest_batch_cancel import (
    BUTTON,
    LABEL,
    _BatchTicker,
    _TICK_SECONDS,
    _focus_left_in_the_path_field,
    _import_the_folder,
    _painted_label_at,
    _submitted_folder_at,
    _terminal_click,
)
from Tests.UI.test_library_shell import (
    _active_library_screen,
    _wait_for_condition,
    _wait_for_library_shell,
    _wait_for_selector,
)
from tldw_chatbook.Library.library_ingest_jobs import IngestJobState

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]

SIZES = [pytest.param((100, 30), id="100x30"), pytest.param((160, 45), id="160x45")]


def _rail_changes_on_every_read(screen, monkeypatch) -> list[int]:
    """Make each source-snapshot read report one more media item.

    Importing files changes the Library's counts; the harness's media store
    does not, so without this the re-read the r4 failure starts is a no-op.
    """
    reads: list[int] = []
    read = screen._list_local_source_snapshot

    async def growing_read(*args, **kwargs):
        records, counts, *rest = await read(*args, **kwargs)
        reads.append(1)
        counts = dict(counts)
        counts["media"] = int(counts.get("media") or 0) + len(reads)
        return (records, counts, *rest)

    monkeypatch.setattr(screen, "_list_local_source_snapshot", growing_read)
    return reads


class _FocusWrites:
    """Record every ``Screen.set_focus`` while armed, with who asked."""

    def __init__(self, monkeypatch) -> None:
        self.armed = False
        self.writes: list[str] = []
        set_focus = Screen.set_focus
        recorder = self

        def recording_set_focus(screen, widget, scroll_visible=True, from_app_focus=False):
            if recorder.armed:
                frames = traceback.extract_stack()[-6:-1]
                recorder.writes.append(
                    f"{getattr(widget, 'id', None)} via "
                    + " <- ".join(frame.name for frame in reversed(frames))
                )
            return set_focus(screen, widget, scroll_visible, from_app_focus)

        monkeypatch.setattr(Screen, "set_focus", recording_set_focus)

    def foreign(self) -> list[str]:
        """Writes a Tab key did not make."""
        return [write for write in self.writes if "focus_next" not in write]


async def _scroll_to_the_button(host, pilot, canvas) -> None:
    """Wheel the canvas down, as the live driver does, until the button shows
    with the path field scrolled away."""
    x, y = canvas.region.x + canvas.region.width // 2, canvas.region.y + canvas.region.height // 2
    for _ in range(80):
        if _painted_label_at(host, LABEL) and canvas.scroll_y > 0:
            return
        host.post_message(
            events.MouseScrollDown(None, x, y, 0, 0, 0, False, False, False, screen_x=x, screen_y=y)
        )
        await pilot.pause(0.1)
    raise AssertionError("Cancel remaining never scrolled into view")


async def _importing_folder(tmp_path, monkeypatch, size):
    folder, app, host, toasts = await _submitted_folder_at(tmp_path, monkeypatch, size)
    return folder, app, host


@pytest.mark.parametrize("size", SIZES)
async def test_ticks_write_no_focus_and_no_scroll_and_a_click_cancels(
    tmp_path, monkeypatch, size
):
    """Focus left in the path field after Enter, the canvas wheeled down to
    "Cancel remaining", five seconds of ticks: no focus write at all, the
    scroll offset unchanged, and one terminal-shaped click cancels.

    RED on 2b2d6301b1: each finished file re-read the source snapshot, and
    the entry reconcile wrote focus twice (detach, restore to the path
    field); at 100x30 each restore also scrolled the canvas to the field."""
    folder, app, host = await _importing_folder(tmp_path, monkeypatch, size)
    registry = app.library_ingest_jobs
    async with host.run_test(size=size) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _wait_for_selector(screen, pilot, "#library-ingest-path")
        _rail_changes_on_every_read(screen, monkeypatch)
        focus = _FocusWrites(monkeypatch)
        await _import_the_folder(screen, pilot, folder)
        await _focus_left_in_the_path_field(screen, pilot)
        await pilot.pause(1.5)  # the submit's own rebuild lands first
        canvas = screen.query_one("LibraryIngestCanvas")
        await _scroll_to_the_button(host, pilot, canvas)
        held = canvas.scroll_y
        with _BatchTicker(host, registry, period=_TICK_SECONDS) as ticker:
            focus.armed = True
            seen: list[float] = []
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                await pilot.pause(0.1)
                seen.extend(c.scroll_y for c in screen.query("LibraryIngestCanvas"))
            focus.armed = False
            assert ticker.transitions >= 10, "the batch did not tick"
            assert registry.counts()["done"] >= 2, "no file finished during the ticks"
            assert not focus.writes, (
                f"{len(focus.writes)} focus writes during ticks: {focus.writes[:4]}"
            )
            assert getattr(screen.focused, "id", None) == "library-ingest-path"
            moved = sorted({y for y in seen if y != held})
            assert not moved, f"the canvas left {held} during ticks: {moved}"
            where = _painted_label_at(host, LABEL)
            assert where is not None, "Cancel remaining left the screen while ticking"
            await _terminal_click(host, pilot, where)
            await _wait_for_condition(
                pilot, lambda: registry.counts()["cancelled"] > 0, timeout=10.0,
                message="the click on Cancel remaining did not cancel the batch",
            )


@pytest.mark.parametrize("size", SIZES)
async def test_tab_from_the_path_field_reaches_cancel_remaining_during_ticks(
    tmp_path, monkeypatch, size
):
    """Tab from the path field walks the Import form to "Cancel remaining"
    while files finish, and Enter on it cancels. Nothing but the Tab key
    moves focus meanwhile.

    RED on 2b2d6301b1: the entry reconcile each finished file starts wrote
    focus between the Tabs (detach, restore) -- live, a Tab landing in the
    detached window fell to the rail and never came back to the form."""
    folder, app, host = await _importing_folder(tmp_path, monkeypatch, size)
    registry = app.library_ingest_jobs
    async with host.run_test(size=size) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _wait_for_selector(screen, pilot, "#library-ingest-path")
        _rail_changes_on_every_read(screen, monkeypatch)
        focus = _FocusWrites(monkeypatch)
        await _import_the_folder(screen, pilot, folder)
        await _focus_left_in_the_path_field(screen, pilot)
        await pilot.pause(1.0)
        canvas = screen.query_one("LibraryIngestCanvas")
        with _BatchTicker(host, registry, period=0.15) as ticker:
            focus.armed = True
            walked: list[str | None] = []
            for _ in range(20):
                await pilot.press("tab")
                await pilot.pause(0.3)  # files finish between the presses
                walked.append(getattr(screen.focused, "id", None))
                if walked[-1] == BUTTON[1:]:
                    break
            focus.armed = False
            assert ticker.transitions >= 6, "the batch did not tick"
            foreign = focus.foreign()
            assert not foreign, (
                f"{len(foreign)} focus writes besides the Tabs: {foreign[:4]}"
            )
            assert walked[-1] == BUTTON[1:], f"Tab never reached Cancel remaining: {walked}"
            assert all(
                screen.query_one(f"#{wid}") in canvas.walk_children() for wid in walked if wid
            ), f"Tab left the Import canvas: {walked}"
            await pilot.press("enter")
            await _wait_for_condition(
                pilot, lambda: registry.counts()["cancelled"] > 0, timeout=10.0,
                message="Enter on Cancel remaining did not cancel the batch",
            )


@pytest.mark.parametrize("size", SIZES)
async def test_row_buttons_stay_the_same_widgets_and_take_clicks_during_ticks(
    tmp_path, monkeypatch, size
):
    """A failed row's Show details, Retry and Dismiss and a running local
    transcription's Cancel are the same widgets from tick to tick, and a
    terminal-shaped click on each lands while the batch ticks.

    RED on 2b2d6301b1: every tick rebuilt the queue's rows, so each of these
    buttons was a new widget after a tick -- a press and its release could
    land on different copies (the dropped clicks of L-30b)."""
    folder, app, host = await _importing_folder(tmp_path, monkeypatch, size)
    registry = app.library_ingest_jobs
    cancelled: list[str] = []
    app.cancel_local_ingest_job = cancelled.append
    async with host.run_test(size=size) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _wait_for_selector(screen, pilot, "#library-ingest-path")
        await _import_the_folder(screen, pilot, folder)
        # Imports that land after the batch's: newest first, so their rows sit
        # above it. (A row BELOW a running batch moves a line whenever a file
        # above it gains or loses its progress line -- see the report.)
        retry_me = registry.submit(source_path="/data/inbox/retry-me.md").job_id
        registry.mark_failed(retry_me, error="Bad codec")
        dismiss_me = registry.submit(source_path="/data/inbox/dismiss-me.md").job_id
        registry.mark_failed(dismiss_me, error="Unreadable header")
        talk = registry.submit(source_path="/data/talks/talk.wav", detected_type="audio").job_id
        registry.mark_parsing(talk, detected_type="audio")
        registry.update_progress(talk, progress={"phase": "transcribing"}, persist=False)
        await _wait_for_selector(screen, pilot, f"#library-ingest-cancel-{talk}")
        await pilot.pause(1.5)
        selectors = {
            "details": f"#library-ingest-details-{dismiss_me}",
            "retry": f"#library-ingest-retry-{retry_me}",
            "dismiss": f"#library-ingest-dismiss-{dismiss_me}",
            "cancel": f"#library-ingest-cancel-{talk}",
        }
        with _BatchTicker(host, registry, period=_TICK_SECONDS) as ticker:
            before = {name: screen.query_one(sel) for name, sel in selectors.items()}
            await _wait_for_condition(
                pilot, lambda: ticker.transitions >= 8, timeout=10.0,
                message="the batch did not tick",
            )
            replaced = [
                name for name, sel in selectors.items()
                if screen.query_one(sel) is not before[name]
            ]
            assert not replaced, f"ticks replaced these row buttons: {replaced}"

            async def click(name: str) -> None:
                # Aim at the live button (the transcription's Cancel
                # recomposes the screen -- a user action, not a tick), scrolled
                # to the top of the canvas: pressing a button in the band the
                # docked commit bar reserves scrolls the canvas before the
                # release (Textual's focus scroll), which is not a tick's doing.
                for _ in range(20):
                    button = await _wait_for_selector(screen, pilot, selectors[name])
                    live = screen.query_one("LibraryIngestCanvas")
                    live.scroll_to_widget(button, animate=False, immediate=True, top=True)
                    await pilot.pause(0.2)
                    region = button.region
                    try:
                        hit = screen.get_widget_at(region.x + 1, region.y)[0]
                    except Exception:  # noqa: BLE001 - off screen
                        hit = None
                    if hit is button:
                        break
                await _terminal_click(host, pilot, (region.x + 1, region.y))

            await click("details")
            await _wait_for_condition(
                pilot,
                lambda: str(screen.query_one(selectors["details"]).label) == "Hide details",
                timeout=10.0, message="Show details did not take the click",
            )
            await click("dismiss")
            await _wait_for_condition(
                pilot,
                lambda: getattr(registry.get_job(dismiss_me), "dismissed", False)
                or not screen.query(selectors["dismiss"]),
                timeout=10.0, message="Dismiss did not take the click",
            )
            await click("cancel")
            await _wait_for_condition(
                pilot, lambda: cancelled == [talk], timeout=10.0,
                message="the transcription's Cancel did not take the click",
            )
            # Last: a retried file is a new, newest row -- above the others.
            await click("retry")
            await _wait_for_condition(
                pilot,
                lambda: registry.get_job(retry_me).state is not IngestJobState.FAILED
                or any(
                    getattr(job, "retry_of_job_id", None) == retry_me
                    for job in registry.jobs()
                ),
                timeout=10.0, message="Retry did not take the click",
            )


async def test_a_tick_costs_one_queue_repaint_and_nothing_else(tmp_path, monkeypatch):
    """Count what a tick runs on the UI thread (calls, not time): while files
    parse and finish, the queue repaints, and nothing rebuilds the canvas,
    recomposes the screen or the pre-flight summary, re-reads the source
    snapshot, or runs the entry reconcile.

    RED on 2b2d6301b1: every tick recomposed the pre-flight summary, and
    every finished file re-read the source snapshot (and so ran the entry
    reconcile)."""
    from tldw_chatbook.UI.Navigation.base_app_screen import BaseAppScreen
    from tldw_chatbook.UI.Screens.library_screen import LibraryScreen
    from tldw_chatbook.Widgets.Library.library_ingest_canvas import (
        LibraryIngestPreflightSummary,
        LibraryIngestQueuePanel,
    )

    folder, app, host = await _importing_folder(tmp_path, monkeypatch, (100, 30))
    registry = app.library_ingest_jobs
    counts: dict[str, int] = {}
    armed: list[bool] = []

    def counting(owner, name, label, *, is_async=False):
        original = getattr(owner, name)
        if is_async:
            async def wrapper(self, *args, **kwargs):
                if armed:
                    counts[label] = counts.get(label, 0) + 1
                return await original(self, *args, **kwargs)
        else:
            def wrapper(self, *args, **kwargs):
                if armed:
                    counts[label] = counts.get(label, 0) + 1
                return original(self, *args, **kwargs)
        monkeypatch.setattr(owner, name, wrapper)

    async with host.run_test(size=(100, 30)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _wait_for_selector(screen, pilot, "#library-ingest-path")
        reads = _rail_changes_on_every_read(screen, monkeypatch)
        await _import_the_folder(screen, pilot, folder)
        await pilot.pause(1.5)
        counting(
            LibraryScreen, "_refresh_library_ingest_canvas_preserving_context", "canvas rebuild"
        )
        counting(LibraryScreen, "_reconcile_library_entry_state", "entry reconcile", is_async=True)
        counting(BaseAppScreen, "recompose", "screen recompose", is_async=True)
        counting(LibraryIngestPreflightSummary, "recompose", "summary recompose", is_async=True)
        counting(LibraryIngestQueuePanel, "recompose", "queue repaint", is_async=True)
        with _BatchTicker(host, registry, period=_TICK_SECONDS) as ticker:
            reads.clear()
            armed.append(True)
            await _wait_for_condition(
                pilot, lambda: registry.counts()["done"] >= 4, timeout=20.0,
                message="files did not finish",
            )
            await pilot.pause(0.5)
            armed.clear()
            snapshot_reads = len(reads)
            assert ticker.transitions >= 8
        assert counts.get("queue repaint", 0) > 0, f"the ticks were never painted: {counts}"
        extra = {label: n for label, n in counts.items() if label != "queue repaint"}
        assert not extra and not snapshot_reads, (
            f"a tick ran more than the queue: {extra}, {snapshot_reads} snapshot reads"
        )
