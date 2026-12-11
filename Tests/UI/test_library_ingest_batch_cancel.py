"""TASK-34000.33 (L-30b): a running local batch can be stopped from its queue header.

Files not yet started are cancelled, running and finished ones are kept, and
the settle receipt counts both ("Import finished — 3 imported · 3 cancelled").
The header's "Cancel remaining (N)" is an ordinary queue action button: Tab
reaches it and Enter presses it, like the row actions beside it (none of
which has a footer or F1 entry).

The last section pins the live fix (see its own comment): the click lands,
and the 100x30 pane holds its scroll, while the batch is ticking.
"""

from __future__ import annotations

import threading
import time
import traceback
from pathlib import Path

import pytest
from textual import events
from textual.screen import Screen
from textual.widgets import Button, Static

from Tests.UI.test_library_ingest_canvas import _CanvasHost, _default_form
from Tests.UI.test_library_ingest_tilde_path_and_enter_waits import (
    _import_canvas,
    _type_path,
)
from Tests.UI.test_library_shell import (
    _active_library_screen,
    _wait_for_condition,
    _wait_for_library_shell,
    _wait_for_selector,
)
from tldw_chatbook.Library.library_ingest_jobs import IngestJobState, LibraryIngestJob
from tldw_chatbook.Library.library_ingest_state import (
    LibraryIngestLastSubmission,
    build_library_ingest_state,
)
from tldw_chatbook.Library.server_ingest_reconcile import reconcile_remote_ingest_jobs
from tldw_chatbook.STT.contracts import TranscriptionFailureCode
from tldw_chatbook.STT.executor import ExecutorFailure
from tldw_chatbook.Widgets.AppFooterStatus import AppFooterStatus

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]

SIZE = (160, 45)
BATCH = "local-0123456789ab"
BUTTON = f"#library-ingest-cancel-batch-{BATCH}"


def _job(n, state, **fields):
    defaults = dict(
        job_id=f"ingest-job-{n}",
        source_path=f"/data/bulk60/bulk-{n:02d}.md",
        state=state,
        batch_id=BATCH,
        submitted_at=100.0 + n,
        media_id=n if state is IngestJobState.DONE else None,
    )
    defaults.update(fields)
    return LibraryIngestJob(**defaults)


def _bulk60_waiting_first():
    states = [IngestJobState.QUEUED] * 54 + [IngestJobState.PARSING] * 3
    states += [IngestJobState.WRITING] + [IngestJobState.DONE] * 2
    return tuple(_job(n, state) for n, state in enumerate(states, start=1))


def _collapsed_failures_first():
    failed = [_job(n, IngestJobState.FAILED, error="Bad codec") for n in (1, 2)]
    return tuple(failed + [_job(n, IngestJobState.QUEUED) for n in (3, 4, 5)])


@pytest.mark.parametrize(
    ("jobs", "remaining"),
    [(_bulk60_waiting_first(), 54), (_collapsed_failures_first(), 3)],
    ids=["header-on-a-row", "header-on-a-collapsed-group"],
)
async def test_a_running_local_batch_header_renders_cancel_remaining(jobs, remaining):
    """RED on dev: no such button. Both header paths (a lone row, a collapsed
    outcome group's leader) carry it right under the header line."""
    state = build_library_ingest_state(jobs, form=_default_form())
    async with _CanvasHost(state).run_test(size=SIZE) as pilot:
        button = pilot.app.query_one(BUTTON, Button)
        assert str(button.label) == f"Cancel remaining ({remaining})"
        header = pilot.app.query(".library-ingest-batch-header").first(Static)
        siblings = list(header.parent.children)
        assert siblings.index(button) == siblings.index(header) + 1


async def test_a_batch_split_into_two_runs_mounts_one_cancel_button():
    """A retried batch file queued after a newer submission splits the batch
    into two runs. RED on dev: no button. With one button per run the panel
    would mount two widgets with one id (``DuplicateIds``)."""
    jobs = (
        _job(9, IngestJobState.QUEUED, retry_of_job_id="ingest-job-1", retry_count=1),
        _job(8, IngestJobState.QUEUED, batch_id=None, source_path="/data/other.md"),
        _job(7, IngestJobState.QUEUED),
        _job(6, IngestJobState.QUEUED),
        _job(5, IngestJobState.PARSING),
    )
    state = build_library_ingest_state(jobs, form=_default_form())
    async with _CanvasHost(state).run_test(size=SIZE) as pilot:
        buttons = list(pilot.app.query(BUTTON))
        assert len(buttons) == 1
        assert str(buttons[0].label) == "Cancel remaining (3)"
        assert len(pilot.app.query(".library-ingest-batch-header")) == 2


async def _seeded_screen(tmp_path, monkeypatch):
    submitted: list = []
    toasts: list[str] = []
    app, screen, host = _import_canvas(tmp_path, submitted, monkeypatch, toasts)
    return app, host, toasts


def _seed(registry, *, running: bool) -> list[str]:
    """Submit six files AFTER mount (the screen sees the 0 -> N crossing, as
    in a real run), finish two, start one when ``running``."""
    ids = [
        registry.submit(source_path=f"/data/inbox/file-{n}.md", batch_id=BATCH).job_id
        for n in range(6)
    ]
    for job_id in ids[:2]:
        registry.mark_parsing(job_id)
        registry.mark_writing(job_id)
        registry.mark_done(job_id, media_id=1)
    if running:
        registry.mark_parsing(ids[2])
    return ids


def _receipts(toasts: list[str]) -> list[str]:
    return [toast for toast in toasts if toast.startswith("Import finished")]


async def test_cancel_remaining_keeps_finished_and_running_files_and_the_receipt_counts_both(
    tmp_path, monkeypatch
):
    """AC#5. RED on dev: no Cancel remaining button."""
    app, host, toasts = await _seeded_screen(tmp_path, monkeypatch)
    async with host.run_test(size=SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _wait_for_selector(screen, pilot, "#library-ingest-path")
        registry = app.library_ingest_jobs
        ids = _seed(registry, running=True)

        button = await _wait_for_selector(screen, pilot, BUTTON)
        assert str(button.label) == "Cancel remaining (3)"
        button.press()
        await _wait_for_condition(
            pilot, lambda: registry.counts()["cancelled"] == 3, timeout=10.0,
            message="the waiting files were not cancelled",
        )

        states = [registry.get_job(job_id).state for job_id in ids]
        assert states == [IngestJobState.DONE] * 2 + [IngestJobState.PARSING] + [
            IngestJobState.CANCELLED
        ] * 3
        await _wait_for_condition(
            pilot, lambda: not screen.query(BUTTON), timeout=10.0,
            message="Cancel remaining stayed after nothing was left to cancel",
        )
        headers = [str(w.content) for w in screen.query(".library-ingest-batch-header")]
        assert any("3 cancelled" in h and "2 done" in h and "1 parsing" in h for h in headers), headers
        assert _receipts(toasts) == [], "the receipt fired while a file was still running"

        # The running file finishes and is kept; then the batch settles.
        registry.mark_writing(ids[2])
        registry.mark_done(ids[2], media_id=3)
        await _wait_for_condition(
            pilot, lambda: _receipts(toasts), timeout=10.0, message="no settle receipt",
        )
        assert _receipts(toasts) == ["Import finished — 3 imported · 3 cancelled"]


async def test_cancel_with_nothing_running_settles_at_once(tmp_path, monkeypatch):
    """Review Focus 4: every remaining file was waiting, so the cancel itself
    settles. Driven from the keyboard: Tab reaches the button from the path
    field, and Enter presses it."""
    app, host, toasts = await _seeded_screen(tmp_path, monkeypatch)
    async with host.run_test(size=SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        path_field = await _wait_for_selector(screen, pilot, "#library-ingest-path")
        registry = app.library_ingest_jobs
        _seed(registry, running=False)

        button = await _wait_for_selector(screen, pilot, BUTTON)
        assert str(button.label) == "Cancel remaining (4)"
        screen.set_focus(path_field)
        await pilot.pause()
        for _ in range(120):
            if screen.focused is not None and screen.focused.id == button.id:
                break
            await pilot.press("tab")
        assert screen.focused is not None and screen.focused.id == button.id, (
            f"Tab never reached Cancel remaining (stopped on {screen.focused!r})"
        )
        await pilot.press("enter")
        await _wait_for_condition(
            pilot, lambda: _receipts(toasts), timeout=10.0, message="no settle receipt",
        )
        assert _receipts(toasts) == ["Import finished — 2 imported · 4 cancelled"]


async def _settled_receipt(pilot, toasts: list[str], count: int) -> str:
    await _wait_for_condition(
        pilot, lambda: len(_receipts(toasts)) >= count, timeout=10.0,
        message=lambda: f"receipt {count} never arrived: {_receipts(toasts)}",
    )
    return _receipts(toasts)[count - 1]


async def test_a_receipt_with_cancellations_states_the_imported_count_even_when_zero(
    tmp_path, monkeypatch
):
    """AC#5 (review Minor 4): the receipt states how many were imported AND
    how many were cancelled, "0 imported" included. A batch with nothing
    cancelled reads exactly as before: no "0 imported", no cancelled part."""
    app, host, toasts = await _seeded_screen(tmp_path, monkeypatch)
    async with host.run_test(size=SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _wait_for_selector(screen, pilot, "#library-ingest-path")
        registry = app.library_ingest_jobs

        # Every file was still waiting: all cancelled, none imported.
        for n in range(3):
            registry.submit(source_path=f"/data/inbox/file-{n}.md", batch_id=BATCH)
        (await _wait_for_selector(screen, pilot, BUTTON)).press()
        assert await _settled_receipt(pilot, toasts, 1) == (
            "Import finished — 0 imported · 3 cancelled"
        )

        # Nothing cancelled, nothing imported: unchanged, no "0 imported".
        failing = [
            registry.submit(source_path=f"/data/two/f-{n}.md", batch_id="local-fedcba987654")
            for n in range(2)
        ]
        for job in failing:
            registry.mark_parsing(job.job_id)
            registry.mark_failed(job.job_id, error="Bad codec")
        assert await _settled_receipt(pilot, toasts, 2) == "Import finished — 2 failed"

        # Nothing cancelled, one imported: unchanged.
        done, failed = [
            registry.submit(source_path=f"/data/three/f-{n}.md", batch_id="local-0a1b2c3d4e5f")
            for n in range(2)
        ]
        registry.mark_parsing(done.job_id)
        registry.mark_writing(done.job_id)
        registry.mark_done(done.job_id, media_id=7)
        registry.mark_parsing(failed.job_id)
        registry.mark_failed(failed.job_id, error="Bad codec")
        assert await _settled_receipt(pilot, toasts, 3) == (
            "Import finished — 1 imported · 1 failed"
        )


async def test_the_receipt_counts_a_transcription_row_cancel_and_a_server_cancel(
    tmp_path, monkeypatch
):
    """Review Minor 6: the receipt counts every cancelled file, not only the
    ones Cancel remaining stopped. Pinned so the change is deliberate: before
    TASK-34000.33 a lone transcription stopped from its row's Cancel settled
    with no receipt at all, and a server import's cancelled files went
    unmentioned beside its imported ones. Both outcomes are driven through
    the app's own paths: the local-STT executor-failure handler and the
    server-status reconciler."""
    app, host, toasts = await _seeded_screen(tmp_path, monkeypatch)
    async with host.run_test(size=SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _wait_for_selector(screen, pilot, "#library-ingest-path")
        registry = app.library_ingest_jobs

        # A server import: the server reports one file done, two cancelled.
        for n in range(3):
            job = registry.submit(source_path=f"/data/srv/clip-{n}.mp4", origin="server")
            registry.attach_remote(
                job.job_id, remote_job_id=f"remote-{n}", batch_id="server-batch-1"
            )
        reconcile_remote_ingest_jobs(
            registry,
            [
                {"id": "remote-0", "status": "completed"},
                {"id": "remote-1", "status": "cancelled"},
                {"id": "remote-2", "status": "cancelled"},
            ],
        )
        assert await _settled_receipt(pilot, toasts, 1) == (
            "Import finished — 1 imported · 2 cancelled"
        )

        # A transcription stopped with its row's Cancel: the executor reports
        # CANCELLED and the app records it.
        talk = registry.submit(source_path="/data/talks/talk.wav", detected_type="audio")
        registry.mark_parsing(talk.job_id, detected_type="audio")
        app._ingest_local_stt_jobs[talk.job_id] = (1, "talk-attempt-1")
        app._on_ingest_local_stt_failure(
            talk.job_id,
            ExecutorFailure(1, "talk-attempt-1", TranscriptionFailureCode.CANCELLED),
        )
        assert registry.get_job(talk.job_id).state is IngestJobState.CANCELLED
        assert await _settled_receipt(pilot, toasts, 2) == (
            "Import finished — 0 imported · 1 cancelled"
        )


# --- TASK-34000.33 L-30b live fix: "Cancel remaining" works while the batch runs
#
# Live verification (task-8 report, AC#5) found the Task 6 Pilots green and the
# feature broken: 3 of 17 real clicks landed. Every registry tick rebuilt the
# queue panel, so Textual's hit test kept handing the click to a REMOVED copy of
# the button (``attached=False``), and at 100x30 each queue height change
# scrolled the canvas back to the focused path field. The Task 6 Pilots pressed
# the button on a queue that was not ticking.
#
# Here the queue ticks the whole time. ``_BatchTicker`` replays a running local
# batch's registry transitions from a worker thread through
# ``call_from_thread`` -- the same marshalled calls the real parse-pool and
# writer callbacks make (three files parsing, one writing), at a real batch's
# pace -- and the click is a mouse click where "Cancel remaining" is PAINTED,
# the way a user aims, delivered as a terminal delivers it: a MouseDown then a
# MouseUp through ``App.on_event``, which makes them a Click only when both are
# hit-tested to the same widget. (``pilot.click`` cannot show the defect: it
# waits for an idle, freshly laid-out screen before each event and posts its own
# Click, bypassing ``App.on_event`` -- on the defective head it landed every
# time.)
#
# The footer pin covers the second live finding: while the path field has
# focus, the per-keystroke resync advertised ``/ search`` and ``r retry``, keys
# the field swallows as text.

LABEL = "Cancel remaining ("
#: The ticked batches' size and pace. 60 files at 0.1 s a step outlast a
#: slow (loaded) UI loop -- at 0.05 s a starved host ran the whole batch out
#: before the click was handled -- while each tick's queue rebuild stays
#: cheap enough for the loop to keep up (120 rows timed out Textual's wait).
_TICKED_FILES = 60
_TICK_SECONDS = 0.1


class _BatchTicker:
    """Run a local batch's registry transitions off the UI thread.

    Each step is one ``call_from_thread`` (its own event-loop turn, as a pool
    or writer callback lands): claim the oldest queued file while fewer than
    three are parsing, otherwise write and finish the oldest parsing one;
    every step also reports progress for the files still parsing.
    """

    def __init__(self, host, registry, *, period: float = 0.05) -> None:
        self._host = host
        self._registry = registry
        self._period = period
        self._stop = threading.Event()
        self.transitions = 0
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _call(self, fn, *args, **kwargs):
        return self._host.call_from_thread(fn, *args, **kwargs)

    def _run(self) -> None:
        registry = self._registry
        parsing: list[str] = []
        step = 0
        while not self._stop.is_set():
            try:
                job = None
                if len(parsing) < 3:
                    job = self._call(registry.next_queued)
                if job is not None:
                    if self._call(registry.mark_parsing, job.job_id) is not None:
                        parsing.append(job.job_id)
                        self.transitions += 1
                elif parsing:
                    job_id = parsing.pop(0)
                    self._call(registry.mark_writing, job_id)
                    time.sleep(self._period)
                    self._call(registry.mark_done, job_id, media_id=1)
                    self.transitions += 2
                else:
                    return
                for job_id in parsing:
                    step += 1
                    self._call(
                        registry.update_progress,
                        job_id,
                        progress={"phase": "parsing", "message": f"Parsing · step {step}"},
                        persist=False,
                    )
            except RuntimeError:  # the app closed under us
                return
            time.sleep(self._period)

    def __enter__(self) -> "_BatchTicker":
        self._thread.start()
        return self

    def __exit__(self, *_exc) -> None:
        self._stop.set()
        self._thread.join(5)


def _painted_label_at(host, label: str) -> tuple[int, int] | None:
    """Where ``label`` is painted on screen (x, y), as a user would aim."""
    for y, strip in enumerate(host.screen._compositor.render_strips()):
        x = strip.text.find(label)
        if x >= 0:
            return x + 2, y
    return None


async def _scroll_until_painted(pilot, host, canvas, label: str) -> None:
    """Scroll the canvas down a line at a time until ``label`` is on screen."""
    for y in range(0, int(canvas.max_scroll_y) + 1):
        if _painted_label_at(host, label):
            return
        canvas.scroll_to(y=y, animate=False, immediate=True)
        await pilot.pause()


async def _terminal_click(host, pilot, where: tuple[int, int]) -> None:
    """Press and release the mouse at ``where`` the way a terminal reports it."""
    x, y = where
    for event_class in (events.MouseDown, events.MouseUp):
        host.post_message(
            event_class(None, x, y, 0, 0, 1, False, False, False, screen_x=x, screen_y=y)
        )
        await pilot.pause(0.1)


async def test_a_click_on_cancel_remaining_lands_while_the_batch_ticks(
    tmp_path, monkeypatch
):
    """AC#5 at 160x45. RED on 21b61fc1c3: the click is hit-tested to a removed
    copy of the button, so it never becomes a press and the batch runs on."""
    app, host, toasts = await _seeded_screen(tmp_path, monkeypatch)
    async with host.run_test(size=(160, 45)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _wait_for_selector(screen, pilot, "#library-ingest-path")
        registry = app.library_ingest_jobs
        for n in range(_TICKED_FILES):
            registry.submit(source_path=f"/data/bulk60/bulk-{n:02d}.md", batch_id=BATCH)
        canvas = screen.query_one("LibraryIngestCanvas")
        await _scroll_until_painted(pilot, host, canvas, LABEL)
        with _BatchTicker(host, registry, period=_TICK_SECONDS) as ticker:
            await _wait_for_condition(
                pilot, lambda: ticker.transitions >= 6, timeout=10.0,
                message="the batch never started ticking",
            )
            await _wait_for_condition(
                pilot, lambda: _painted_label_at(host, LABEL), timeout=5.0,
                message="Cancel remaining is never painted while the batch ticks",
            )
            where = _painted_label_at(host, LABEL)
            before = ticker.transitions
            await _terminal_click(host, pilot, where)
            await _wait_for_condition(
                pilot, lambda: registry.counts()["cancelled"] > 0, timeout=10.0,
                message=lambda: (
                    "the first click on Cancel remaining did not cancel the batch "
                    f"({ticker.transitions - before} transitions landed meanwhile)"
                ),
            )
            # The files already parsing finish; then the batch settles.
            await _wait_for_condition(
                pilot, lambda: _receipts(toasts), timeout=15.0, message="no settle receipt",
            )
        counts = registry.counts()
        assert counts["queued"] == 0 and counts["cancelled"] > 0
        assert _receipts(toasts)[-1].endswith(f"· {counts['cancelled']} cancelled")


async def _submitted_folder_at(tmp_path, monkeypatch, size, files=None):
    """Open Import, then submit a folder of files the way a user does.

    The path is typed into the path field, Enter checks it ("import 60
    files"), and a second Enter imports it -- so focus is still in the path
    field afterwards, as it is live. The submit seam queues the folder's
    files in the real registry as one local batch.
    """
    folder = tmp_path / "bulk60"
    folder.mkdir()
    for n in range(_TICKED_FILES if files is None else files):
        (folder / f"bulk-{n:02d}.md").write_text(f"# Note {n}\n\nBody {n}.\n", encoding="utf-8")
    app, host, toasts = await _seeded_screen(tmp_path, monkeypatch)
    registry = app.library_ingest_jobs

    def submit(**kwargs):
        for path in sorted(folder.iterdir()):
            registry.submit(source_path=str(path), batch_id=BATCH)
        return "job-34000"

    app.submit_library_ingest_job = submit
    return folder, app, host, toasts


async def _import_the_folder(screen, pilot, folder) -> None:
    await _type_path(screen, pilot, str(folder))
    await pilot.press("enter")
    await _wait_for_condition(
        pilot,
        lambda: getattr(screen._ingest_state.form.preflight, "source_is_folder", False),
        timeout=10.0,
        message="the folder was never checked",
    )
    await pilot.pause(0.3)
    await pilot.press("enter")
    await _wait_for_selector(screen, pilot, BUTTON)


async def _focus_left_in_the_path_field(screen, pilot) -> None:
    """The state AC#5 starts from: focus still in the path field after Enter.

    Waited for, never repaired: the submit's busy recompose used to hand
    focus to the rail (PR #4085 CI); that is fixed at the root and pinned by
    ``test_focus_returns_to_the_path_field_after_a_slow_submit_check``.
    """
    await _wait_for_condition(
        pilot,
        lambda: getattr(screen.focused, "id", None) == "library-ingest-path",
        timeout=10.0,
        message=lambda: f"after the submit focus is on {getattr(screen.focused, 'id', None)!r}",
    )


async def test_at_100x30_the_scrolled_queue_holds_with_focus_left_in_the_path_field(
    tmp_path, monkeypatch
):
    """AC#5 at 100x30, live r3: the folder is submitted with Enter, so focus
    stays in the path field. The user scrolls down to "Cancel remaining"; for
    3 s of ticks the canvas must hold, and one click must cancel.

    The submit is followed by a rebuild of the whole canvas (a structural
    update: the form's type groups go), which puts focus back on the new path
    field. That rebuild lands about 1 s after Enter here and, under live load,
    seconds later -- after the user has scrolled. It is replayed here, while
    the batch ticks, at the moment the user is scrolled away. RED on
    1c0e82ac18: restoring focus scrolled the canvas back up to the path field
    (3 of 4 live attempts lost the button within a second)."""
    folder, app, host, toasts = await _submitted_folder_at(tmp_path, monkeypatch, (100, 30))
    async with host.run_test(size=(100, 30)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _wait_for_selector(screen, pilot, "#library-ingest-path")
        await _import_the_folder(screen, pilot, folder)
        await _focus_left_in_the_path_field(screen, pilot)
        registry = app.library_ingest_jobs
        canvas = screen.query_one("LibraryIngestCanvas")
        await pilot.pause(1.5)  # the submit's own rebuild lands first
        # As the live driver does: wheel down until the button is on screen.
        for _ in range(60):
            if _painted_label_at(host, LABEL) and canvas.scroll_y > 0:
                break
            host.post_message(
                events.MouseScrollDown(None, 59, 19, 0, 0, 0, False, False, False, screen_x=59, screen_y=19)
            )
            await pilot.pause(0.1)
        assert _painted_label_at(host, LABEL), "Cancel remaining never scrolled into view"
        assert getattr(screen.focused, "id", None) == "library-ingest-path"
        held = canvas.scroll_y
        with _BatchTicker(host, registry, period=_TICK_SECONDS) as ticker:
            screen._refresh_library_ingest_canvas_preserving_context()
            seen: list[float] = []
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                await pilot.pause(0.1)
                # The rebuild replaces the canvas: read the live one.
                seen.extend(c.scroll_y for c in screen.query("LibraryIngestCanvas"))
            assert ticker.transitions >= 6, "the batch did not tick"
            assert getattr(screen.focused, "id", None) == "library-ingest-path"
            moved = [y for y in seen if y != held]
            assert not moved, (
                f"with focus in the path field the canvas left {held} during ticks: "
                f"{sorted(set(seen))}"
            )
            canvas = screen.query_one("LibraryIngestCanvas")
            where = _painted_label_at(host, LABEL)
            assert where is not None, "Cancel remaining left the screen while ticking"
            await _terminal_click(host, pilot, where)
            await _wait_for_condition(
                pilot, lambda: registry.counts()["cancelled"] > 0, timeout=10.0,
                message="the first click on Cancel remaining did not cancel the batch",
            )
            # Focus leaves the vanished button for the next control under the
            # batch header (at most a short reveal downward), never the path
            # field at the top of the canvas.
            queue = screen.query_one("LibraryIngestQueuePanel")
            await _wait_for_condition(
                pilot,
                lambda: not screen.query(BUTTON)
                and screen.focused is not None
                and queue in screen.focused.ancestors,
                timeout=10.0,
                message=lambda: f"focus left the queue after the cancel: {screen.focused!r}",
            )
            assert canvas.scroll_y >= held, (
                f"the cancel scrolled the canvas back up from {held} to {canvas.scroll_y}"
            )


async def test_a_tick_between_the_old_canvas_going_and_the_new_one_mounting_starts_no_second_rebuild(
    tmp_path, monkeypatch
):
    """A whole-canvas rebuild removes the old canvas, then mounts the new one;
    a registry tick can land while the old one is torn down (here: right as
    the focused path field goes). It must start no second rebuild (one would capture focus while the path field is gone
    and hand it to the rail), and the new canvas must still paint it.
    RED on the r3 head before its gap fix: the tick's in-place repaint fell
    back to a second rebuild (``['library-ingest-path', None]``). Since the
    structural tick fix a tick never rebuilds; this pins that in the gap."""
    from tldw_chatbook.Widgets.Library.library_ingest_canvas import (
        LibraryIngestCanvas,
    )

    _folder, app, host, _toasts = await _submitted_folder_at(tmp_path, monkeypatch, (100, 30))
    registry = app.library_ingest_jobs
    async with host.run_test(size=(100, 30)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _wait_for_selector(screen, pilot, "#library-ingest-path")
        job_id = registry.submit(source_path="/data/inbox/gap.md").job_id
        await _wait_for_condition(
            pilot, lambda: any("gap.md" in t for t in _queue_row_texts(screen)),
            timeout=10.0, message="the queued file never painted",
        )
        screen.query_one("#library-ingest-path").focus()
        await pilot.pause(0.2)
        rebuilds: list[str | None] = []
        rebuild = type(screen)._refresh_library_ingest_canvas_preserving_context

        def counted_rebuild(self):
            rebuilds.append(getattr(self.app.focused, "id", None))
            return rebuild(self)

        monkeypatch.setattr(
            type(screen), "_refresh_library_ingest_canvas_preserving_context", counted_rebuild
        )
        gaps: list[int] = []
        reset_focus = type(screen)._reset_focus

        def tick_as_the_path_field_goes(self, widget, avoiding=None):
            # The teardown has just taken the focused path field: the moment
            # a second rebuild would capture "no focus".
            reset_focus(self, widget, avoiding)
            if not gaps and widget.id == "library-ingest-path":
                gaps.append(1)
                registry.mark_parsing(job_id)

        monkeypatch.setattr(type(screen), "_reset_focus", tick_as_the_path_field_goes)
        screen._refresh_library_ingest_canvas_preserving_context()
        await _wait_for_condition(
            pilot, lambda: bool(gaps) and bool(screen.query(LibraryIngestCanvas)),
            timeout=10.0, message="the rebuild never ran",
        )
        await pilot.pause(0.5)
        assert rebuilds == ["library-ingest-path"], (
            f"a tick between the canvases started another rebuild: {rebuilds}"
        )
        assert getattr(screen.focused, "id", None) == "library-ingest-path"
        texts = _queue_row_texts(screen)
        assert any("parsing · gap.md" in t for t in texts), texts


def _queue_row_texts(screen) -> list[str]:
    return [str(row.render()) for row in screen.query(".library-ingest-row")]


async def test_a_change_that_lands_while_the_rebuilt_canvas_mounts_is_still_painted(
    tmp_path, monkeypatch
):
    """Review round 4, N-1: a tick that lands while a rebuilt canvas is
    mounting is skipped (no second rebuild), but its change must still be
    painted once the canvas has landed -- in place, footer included. Here a
    file's last transitions (writing, done) land while the rebuilt queue
    panel composes; nothing follows them. RED on e6e2ac6e92: 2 s later the
    queue still read "parsing · alpha.md". The footer is read as the set the
    resync registers (at 100 columns the bar itself drops "r retry")."""
    from tldw_chatbook.Widgets.Library.library_ingest_canvas import (
        LibraryIngestCanvas,
        LibraryIngestQueuePanel,
    )

    app, host, _toasts = await _seeded_screen(tmp_path, monkeypatch)
    registry = app.library_ingest_jobs
    async with host.run_test(size=(100, 30)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _wait_for_selector(screen, pilot, "#library-ingest-path")
        screen._ingest_state.last_submission = LibraryIngestLastSubmission(
            source="/data/inbox/alpha.md", title="Alpha"
        )
        screen.set_focus(None)
        job_id = registry.submit(source_path="/data/inbox/alpha.md").job_id
        registry.mark_parsing(job_id)
        await _wait_for_condition(
            pilot, lambda: any("parsing · alpha.md" in t for t in _queue_row_texts(screen)),
            timeout=10.0, message=lambda: f"never painted parsing: {_queue_row_texts(screen)}",
        )

        def registered() -> tuple:
            return tuple(screen._footer_shortcut_registration[1])

        assert ("r", "retry") not in registered(), registered()
        rebuilds: list[int] = []
        rebuild = type(screen)._refresh_library_ingest_canvas_preserving_context

        def counted_rebuild(self):
            rebuilds.append(1)
            return rebuild(self)

        monkeypatch.setattr(
            type(screen), "_refresh_library_ingest_canvas_preserving_context", counted_rebuild
        )
        old_panel = screen.query_one(LibraryIngestQueuePanel)
        landed: list[bool] = []
        compose_panel = LibraryIngestQueuePanel.compose

        def finish_while_mounting(panel):
            if not landed and panel is not old_panel:
                # The rebuilt canvas is in the DOM, not yet mounted.
                landed.append(not screen.query_one(LibraryIngestCanvas).is_mounted)
                registry.mark_writing(job_id)
                registry.mark_done(job_id, media_id=1)
            yield from compose_panel(panel)

        monkeypatch.setattr(LibraryIngestQueuePanel, "compose", finish_while_mounting)
        screen._refresh_library_ingest_canvas_preserving_context()
        await _wait_for_condition(
            pilot, lambda: bool(landed), timeout=10.0, message="the rebuild never composed",
        )
        assert landed == [True], "the change must land before the rebuilt canvas mounts"
        assert registry.get_job(job_id).state is IngestJobState.DONE
        await pilot.pause(2.0)
        texts = _queue_row_texts(screen)
        assert any(t.startswith("✓ done · alpha.md") for t in texts), (
            f"the rebuilt queue never painted the finished file: {texts}"
        )
        assert ("r", "retry") in registered(), (
            f"the footer was never resynced: {registered()}"
        )
        assert rebuilds == [1], f"the skipped tick started another rebuild: {rebuilds}"


async def test_at_100x30_tab_from_the_path_field_reaches_cancel_remaining_and_enter_cancels(
    tmp_path, monkeypatch
):
    """The keyboard route under ticks (live r3 left it untested): after the
    Enter that imported the folder, Tab walks from the path field to "Cancel
    remaining" while the batch runs, and Enter on it cancels.

    Textual orders Tab by laid-out position, and each tick rebuilds the rows
    under the kept header row; until the next layout they have none, which
    sorted them -- and their "Open in Library" buttons -- ahead of "Cancel
    remaining". ``pilot.press`` waits for a laid-out screen, so the focus
    chain is also read right after every queue rebuild, where a real
    keypress can land. RED on 8552819620: there, the button came after the
    rows."""
    from tldw_chatbook.Widgets.Library.library_ingest_canvas import (
        LibraryIngestQueuePanel,
    )

    chains: list[list[str | None]] = []
    rebuild = LibraryIngestQueuePanel.recompose

    async def rebuild_then_read_the_chain(panel):
        await rebuild(panel)
        chains.append([getattr(w, "id", None) for w in panel.screen.focus_chain])

    monkeypatch.setattr(LibraryIngestQueuePanel, "recompose", rebuild_then_read_the_chain)
    folder, app, host, toasts = await _submitted_folder_at(tmp_path, monkeypatch, (100, 30))
    async with host.run_test(size=(100, 30)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _wait_for_selector(screen, pilot, "#library-ingest-path")
        await _import_the_folder(screen, pilot, folder)
        registry = app.library_ingest_jobs
        # Slower than a real file's parse, so the batch outlasts the walk.
        with _BatchTicker(host, registry, period=0.15) as ticker:
            await _wait_for_condition(
                pilot, lambda: ticker.transitions >= 3, timeout=10.0,
                message="the batch never started ticking",
            )
            assert getattr(screen.focused, "id", None) == "library-ingest-path"
            walked: list[str | None] = []
            for _ in range(20):
                if getattr(screen.focused, "id", None) == BUTTON[1:]:
                    break
                walked.append(getattr(screen.focused, "id", None))
                await pilot.press("tab")
            # The form's own controls first, then the batch's header action --
            # never a row's "Open in Library" ahead of it.
            assert getattr(screen.focused, "id", None) == BUTTON[1:], (
                f"Tab never reached Cancel remaining: {walked}"
            )
            assert not [w for w in walked if w and "library-ingest-open-" in w], walked
            behind_rows = [
                chain
                for chain in chains
                if BUTTON[1:] in chain
                and any(
                    (cid or "").startswith("library-ingest-open-")
                    for cid in chain[: chain.index(BUTTON[1:])]
                )
            ]
            assert chains and not behind_rows, (
                f"{len(behind_rows)} of {len(chains)} rebuilds put Cancel remaining "
                "behind the rows' Open in Library in Tab order"
            )
            await pilot.press("enter")
            await _wait_for_condition(
                pilot, lambda: registry.counts()["cancelled"] > 0, timeout=10.0,
                message="Enter on Cancel remaining did not cancel the batch",
            )


async def test_the_footer_does_not_offer_keys_the_focused_path_field_swallows(
    tmp_path, monkeypatch
):
    """Live: while the path field has focus, a keystroke's footer resync read
    ``enter check, then import | esc back | / search | F6 …`` (and ``r retry``
    after a submission). Typing ``/`` or ``r`` there inserts the character, so
    the footer must give the field's typing form instead. RED on 21b61fc1c3."""
    app, host, toasts = await _seeded_screen(tmp_path, monkeypatch)
    async with host.run_test(size=(160, 45)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _wait_for_selector(screen, pilot, "#library-ingest-path")
        screen._ingest_state.last_submission = LibraryIngestLastSubmission(
            source="/data/inbox/earlier.md", title="Previous import"
        )
        await _type_path(screen, pilot, "/data/inbox/notes.md")
        footer = screen.query_one(AppFooterStatus)

        def chips() -> list[str]:
            return footer.shortcut_text.split(" | ")

        await _wait_for_condition(
            pilot, lambda: any(c.startswith("enter ") for c in chips()), timeout=10.0,
            message=lambda: f"the Enter chip never registered: {chips()}",
        )
        live = chips()
        assert "/ search" not in live, live
        assert "r retry" not in live, live
        assert "typing in field" in live, live

# --- TASK-34000.33 structural tick fix (owner ruling 2026-12-10) -----------
# TASK-34000.33 structural tick fix: a registry tick paints the queue only.
#
# Owner ruling (2026-12-10), after three targeted fixes each exposed a new
# mechanism: a progress tick updates only the queue rows, in place, keyed by
# job id. It never rebuilds the canvas, never runs the screen's entry-state
# reconcile, and never writes focus or scroll; the footer re-registers only
# when its set of actions changes.
#
# The live r4 failure these pins reproduce (task-8-report.md "r4"): every file
# that finished re-read the Library's source snapshot, and the entry reconcile
# that followed detached focus from the path field and restored it -- each
# restore scrolled the canvas back to the field (~0.65 s cadence at 100x30)
# and a Tab landing in the detached window fell to the rail. Here the rail's
# snapshot is made to change on every read, as importing files change it.
#
# Every pin is RED on 2b2d6301b1 (the head before this fix) for the reason
# its docstring states.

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


async def _importing_folder(tmp_path, monkeypatch, size, files=None):
    folder, app, host, toasts = await _submitted_folder_at(
        tmp_path, monkeypatch, size, files=files
    )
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


async def test_the_keyed_reconcile_has_no_quadratic_membership_path():
    """Review round 5, M2: a repaint matches children by key and identity
    sets, never ``x in list`` -- a 1,000-file batch is ~2,000 queue children
    on every tick. Counted, not timed: equality comparisons over a 1,000-row
    reconcile stay linear. RED on d0de0b5824: list membership compared every
    kept row with every other (hundreds of thousands)."""
    from textual.app import App
    from textual.containers import Vertical

    from tldw_chatbook.Widgets.Library.library_ingest_canvas import (
        _reconcile_keyed_children,
    )

    comparisons = [0]

    class _Row(Static):
        def __eq__(self, other):
            comparisons[0] += 1
            return self is other

        __hash__ = Static.__hash__

    rows = 1000

    class _Host(App):
        def compose(self):
            yield Vertical(*(_Row(f"row {n}", id=f"r{n}") for n in range(rows)), id="host")

    async def keep(old, fresh):
        return False

    async with _Host().run_test() as pilot:
        parent = pilot.app.query_one("#host")
        fresh = [_Row(f"row {n}", id=f"r{n}") for n in range(rows) if n % 100]
        fresh.append(_Row("new", id="r-new"))
        comparisons[0] = 0
        await _reconcile_keyed_children(parent, fresh, keep)
        await pilot.pause()
        assert len(parent.children) == rows - 10 + 1
        assert comparisons[0] < 10 * rows, (
            f"{comparisons[0]} comparisons for a {rows}-row reconcile"
        )


async def test_a_tick_that_removes_the_focused_row_control_moves_focus_down_not_up(
    tmp_path, monkeypatch
):
    """Review round 5, M1: a control a tick removes hands focus to the next
    control below where it was -- the rule the batch header's Cancel already
    had -- never back up to the path field at the top. Two cases: a failed
    row's Retry absorbed into a collapsed same-cause group, and a local
    transcription's Cancel as its file finishes. RED on d0de0b5824: both
    landed on the path field (the canvas then scrolled to the top)."""
    app, host, _toasts = await _seeded_screen(tmp_path, monkeypatch)
    registry = app.library_ingest_jobs
    async with host.run_test(size=(100, 30)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _wait_for_selector(screen, pilot, "#library-ingest-path")
        queue = screen.query_one("LibraryIngestQueuePanel")

        def landed_in_the_queue() -> bool:
            return screen.focused is not None and queue in screen.focused.ancestors

        first = registry.submit(source_path="/data/inbox/first.md").job_id
        registry.mark_failed(first, error="Bad codec")
        retry = await _wait_for_selector(screen, pilot, f"#library-ingest-retry-{first}")
        retry.focus()
        await pilot.pause(0.2)
        second = registry.submit(source_path="/data/inbox/second.md").job_id
        registry.mark_failed(second, error="Bad codec")  # same cause: the two collapse
        await _wait_for_condition(
            pilot, lambda: not screen.query(f"#library-ingest-retry-{first}"),
            timeout=10.0, message="the two failures never collapsed",
        )
        await pilot.pause(0.3)
        assert landed_in_the_queue(), (
            f"the absorbed Retry sent focus to {getattr(screen.focused, 'id', None)!r}"
        )

        talk = registry.submit(source_path="/data/talks/talk.wav", detected_type="audio").job_id
        registry.mark_parsing(talk, detected_type="audio")
        registry.update_progress(talk, progress={"phase": "transcribing"}, persist=False)
        cancel = await _wait_for_selector(screen, pilot, f"#library-ingest-cancel-{talk}")
        cancel.focus()
        await pilot.pause(0.2)
        registry.mark_writing(talk)
        registry.mark_done(talk, media_id=9)
        await _wait_for_condition(
            pilot, lambda: not screen.query(f"#library-ingest-cancel-{talk}"),
            timeout=10.0, message="the finished transcription kept its Cancel",
        )
        await pilot.pause(0.3)
        assert landed_in_the_queue(), (
            f"the finished file's Cancel sent focus to {getattr(screen.focused, 'id', None)!r}"
        )


async def test_the_status_lines_above_the_batch_headers_stay_one_line_at_100x30(
    tmp_path, monkeypatch
):
    """Review round 5, ruling 1: "Latest run" and the counts line sit above
    every batch header. At 100x30 (about 70 canvas columns) they wrapped as
    their counts grew, so "Cancel remaining" moved a line under the pointer
    mid-batch. Each is one line, truncated with an ellipsis. RED on
    d0de0b5824: both wrapped to two. (The index-preparation line keeps
    wrapping -- round 6: it must stay readable; see the index-preparation
    file.)"""
    from Tests.UI.test_library_ingest_canvas import _CanvasHost, _default_form
    from tldw_chatbook.Library.library_ingest_state import build_library_ingest_state

    long_jobs = tuple(
        _job(n, state)
        for n, state in enumerate(
            [IngestJobState.QUEUED] * 40
            + [IngestJobState.PARSING] * 3
            + [IngestJobState.WRITING]
            + [IngestJobState.DONE] * 12
            + [IngestJobState.FAILED] * 2
            + [IngestJobState.CANCELLED] * 2
        )
    ) + (_job(99, IngestJobState.DONE, batch_id="local-earlier00000", submitted_at=1.0),)
    state = build_library_ingest_state(long_jobs, form=_default_form())
    # The canvas alone, as narrow as the 100x30 screen leaves it and then
    # some, with the sheets the Library screen loads (its own included).
    from Tests.UI.consolidated_css import APP_STYLESHEETS
    from tldw_chatbook.UI.Screens import library_screen

    sheets = [str(path) for path in APP_STYLESHEETS] + [
        str(Path(library_screen.__file__).resolve().parents[2] / "css" / "screen_agentic_library.tcss")
    ]
    async with _CanvasHost(state, css_path=sheets).run_test(size=(60, 30)) as pilot:
        await pilot.pause()
        heights = {
            selector: pilot.app.query_one(selector).size.height
            for selector in (
                "#library-ingest-latest-batch",
                "#library-ingest-queue-counts",
            )
        }
        assert set(heights.values()) == {1}, f"status lines wrapped: {heights}"

    folder, app, host = await _importing_folder(tmp_path, monkeypatch, (100, 30))
    registry = app.library_ingest_jobs
    async with host.run_test(size=(100, 30)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _wait_for_selector(screen, pilot, "#library-ingest-path")
        await _import_the_folder(screen, pilot, folder)
        await pilot.pause(1.0)
        canvas = screen.query_one("LibraryIngestCanvas")
        header = screen.query_one(".library-ingest-batch-header-row")
        seen: set[int] = set()
        with _BatchTicker(host, registry, period=_TICK_SECONDS) as ticker:
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                await pilot.pause(0.1)
                seen.add(canvas._content_y(header))
            assert ticker.transitions >= 10
        assert len(seen) == 1, f"the batch header moved mid-batch: rows {sorted(seen)}"


async def test_a_batch_that_settles_on_its_own_leaves_the_scroll_where_the_user_put_it(
    tmp_path, monkeypatch
):
    """Review round 5, ruling 3: with focus left in the path field and the
    canvas wheeled down to the queue, the batch finishing on its own runs
    the one held-back rail re-read; its entry reconcile hands focus back to
    the path field without scrolling to it. RED on d0de0b5824: at 100x30
    the canvas moved back up to the field at settle (10 -> 6 in review)."""
    folder, app, host = await _importing_folder(tmp_path, monkeypatch, (100, 30), files=12)
    registry = app.library_ingest_jobs
    async with host.run_test(size=(100, 30)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _wait_for_selector(screen, pilot, "#library-ingest-path")
        reads = _rail_changes_on_every_read(screen, monkeypatch)
        await _import_the_folder(screen, pilot, folder)
        await _focus_left_in_the_path_field(screen, pilot)
        await pilot.pause(1.0)
        canvas = screen.query_one("LibraryIngestCanvas")
        await _scroll_to_the_button(host, pilot, canvas)
        held = canvas.scroll_y
        reads.clear()
        seen: list[float] = []
        with _BatchTicker(host, registry, period=_TICK_SECONDS):
            await _wait_for_condition(
                pilot,
                lambda: not any(
                    registry.counts()[s] for s in ("queued", "parsing", "writing")
                ),
                timeout=30.0, message="the batch never settled",
            )
        await _wait_for_condition(
            pilot, lambda: bool(reads), timeout=10.0,
            message="the held-back rail re-read never ran at settle",
        )
        deadline = time.monotonic() + 1.5
        while time.monotonic() < deadline:
            await pilot.pause(0.1)
            seen.append(screen.query_one("LibraryIngestCanvas").scroll_y)
        assert getattr(screen.focused, "id", None) == "library-ingest-path"
        moved = sorted({y for y in seen if y != held})
        assert not moved, f"the settle reconcile moved the canvas from {held}: {moved}"


async def test_leaving_import_mid_batch_pays_the_held_back_rail_read_at_once(
    tmp_path, monkeypatch
):
    """Review round 5, M3: the rail re-read an Import batch holds back is
    paid when the user leaves Import, not only on the next registry change
    (a long single file may not make one for minutes). RED on d0de0b5824:
    nothing re-read the rail until the registry changed again."""
    from tldw_chatbook.Library.library_shell_state import LIBRARY_ROW_BROWSE_NOTES

    folder, app, host = await _importing_folder(tmp_path, monkeypatch, (160, 45))
    registry = app.library_ingest_jobs
    async with host.run_test(size=(160, 45)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _wait_for_selector(screen, pilot, "#library-ingest-path")
        reads = _rail_changes_on_every_read(screen, monkeypatch)
        await _import_the_folder(screen, pilot, folder)
        with _BatchTicker(host, registry, period=_TICK_SECONDS):
            await _wait_for_condition(
                pilot, lambda: registry.counts()["done"] >= 2, timeout=20.0,
                message="no file finished",
            )
        await pilot.pause(0.5)
        assert any(registry.counts()[s] for s in ("queued", "parsing", "writing"))
        assert not reads, "the rail was re-read mid-batch"
        await screen._select_library_rail_row(LIBRARY_ROW_BROWSE_NOTES)
        await _wait_for_condition(
            pilot, lambda: bool(reads), timeout=10.0,
            message="leaving Import did not pay the held-back rail re-read",
        )


@pytest.mark.parametrize("size", SIZES)
async def test_focus_returns_to_the_path_field_after_a_slow_submit_check(
    tmp_path, monkeypatch, size
):
    """PR #4085 CI (and live r5 on a 300-file submit): after Enter imports a
    folder, focus belongs back in the path field -- the AC#5 keyboard route
    starts there, and from the rail Tab never reaches the Import controls.
    The submit's readiness check walks the whole folder while the form shows
    "busy" (its controls disabled); the busy recompose's focus restore found
    the path field disabled and fell back to the first control in the
    content, the rail's collapse button, which the next recompose then
    restored. Slowing that check makes it deterministic. RED on 37613baaeb:
    focus ended on 'library-rail-collapse'."""
    from tldw_chatbook.UI.Screens import library_screen as screen_module

    folder, app, host = await _importing_folder(tmp_path, monkeypatch, size, files=12)
    real_analyze = screen_module.analyze_path
    async with host.run_test(size=size) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _wait_for_selector(screen, pilot, "#library-ingest-path")
        await _type_path(screen, pilot, str(folder))
        await pilot.press("enter")
        await _wait_for_condition(
            pilot,
            lambda: getattr(screen._ingest_state.form.preflight, "source_is_folder", False),
            timeout=10.0, message="the folder was never checked",
        )
        await pilot.pause(0.3)

        def slow_analyze(*args, **kwargs):
            time.sleep(1.5)  # a large folder's walk, on the readiness worker
            return real_analyze(*args, **kwargs)

        monkeypatch.setattr(screen_module, "analyze_path", slow_analyze)
        await pilot.press("enter")
        await _wait_for_selector(screen, pilot, BUTTON)
        await _wait_for_condition(
            pilot, lambda: not screen._library_external_submit_busy, timeout=15.0,
            message="the submit's readiness check never finished",
        )
        await pilot.pause(1.0)
        assert getattr(screen.focused, "id", None) == "library-ingest-path", (
            f"after the submit focus landed on {getattr(screen.focused, 'id', None)!r}"
        )

