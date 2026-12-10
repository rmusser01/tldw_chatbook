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

import pytest
from textual import events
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
        for n in range(60):
            registry.submit(source_path=f"/data/bulk60/bulk-{n:02d}.md", batch_id=BATCH)
        canvas = screen.query_one("LibraryIngestCanvas")
        await _scroll_until_painted(pilot, host, canvas, LABEL)
        with _BatchTicker(host, registry) as ticker:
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
                pilot, lambda: registry.counts()["cancelled"] > 0, timeout=3.0,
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


async def test_at_100x30_the_scrolled_queue_holds_and_the_click_lands(
    tmp_path, monkeypatch
):
    """AC#5 at 100x30, with the path field focused as on entry. RED on
    21b61fc1c3: a tick that changes the queue's height scrolls the canvas back
    to the focused path field, so the button leaves the screen; and the cancel
    itself sent focus (and the canvas) back up to the path field."""
    app, host, toasts = await _seeded_screen(tmp_path, monkeypatch)
    async with host.run_test(size=(100, 30)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        path = await _wait_for_selector(screen, pilot, "#library-ingest-path")
        screen.set_focus(path)
        registry = app.library_ingest_jobs
        for n in range(60):
            registry.submit(source_path=f"/data/bulk60/bulk-{n:02d}.md", batch_id=BATCH)
        canvas = screen.query_one("LibraryIngestCanvas")
        await _scroll_until_painted(pilot, host, canvas, LABEL)
        assert _painted_label_at(host, LABEL), "Cancel remaining never scrolled into view"
        held = canvas.scroll_y
        with _BatchTicker(host, registry) as ticker:
            await _wait_for_condition(
                pilot, lambda: ticker.transitions >= 6, timeout=10.0,
                message="the batch never started ticking",
            )
            assert canvas.scroll_y == held, (
                f"a queue tick moved the canvas from {held} to {canvas.scroll_y}"
            )
            where = _painted_label_at(host, LABEL)
            assert where is not None, "Cancel remaining left the screen while ticking"
            await _terminal_click(host, pilot, where)
            await _wait_for_condition(
                pilot, lambda: registry.counts()["cancelled"] > 0, timeout=3.0,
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
            await _wait_for_condition(
                pilot, lambda: _receipts(toasts), timeout=15.0, message="no settle receipt",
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
