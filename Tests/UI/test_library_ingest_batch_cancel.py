"""TASK-34000.33 (L-30b): a running local batch can be stopped from its queue header.

Files not yet started are cancelled, running and finished ones are kept, and
the settle receipt counts both ("Import finished — 3 imported · 3 cancelled").
The header's "Cancel remaining (N)" is an ordinary queue action button: Tab
reaches it and Enter presses it, like the row actions beside it (none of
which has a footer or F1 entry).
"""

from __future__ import annotations

import pytest
from textual.widgets import Button, Static

from Tests.UI.test_library_ingest_canvas import _CanvasHost, _default_form
from Tests.UI.test_library_ingest_tilde_path_and_enter_waits import _import_canvas
from Tests.UI.test_library_shell import (
    _active_library_screen,
    _wait_for_condition,
    _wait_for_library_shell,
    _wait_for_selector,
)
from tldw_chatbook.Library.library_ingest_jobs import IngestJobState, LibraryIngestJob
from tldw_chatbook.Library.library_ingest_state import build_library_ingest_state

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
