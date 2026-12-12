"""TASK-34000.33 (L-33c): the import queue shows the one-time model download."""

from __future__ import annotations

import pytest
from textual.widgets import Static

from Tests.UI.test_library_ingest_canvas import _CanvasHost, _default_form
from Tests.UI.test_library_ingest_tilde_path_and_enter_waits import _import_canvas
from Tests.UI.test_library_shell import (
    _active_library_screen,
    _wait_for_condition,
    _wait_for_library_shell,
    _wait_for_selector,
)
from tldw_chatbook.Library.library_ingest_state import build_library_ingest_state
from tldw_chatbook.Widgets.Library.library_ingest_canvas import LibraryIngestQueuePanel

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]

SIZE = (160, 45)
LINE = (
    "Preparing search index — one-time model download: "
    "sentence-transformers/all-MiniLM-L6-v2 from Hugging Face…"
)


async def test_the_preparation_line_is_painted_in_the_queue_panel():
    state = build_library_ingest_state((), form=_default_form(), index_preparation_line=LINE)
    async with _CanvasHost(state).run_test(size=SIZE) as pilot:
        line = pilot.app.query_one("#library-ingest-index-preparation", Static)
        assert str(line.content) == LINE
        assert isinstance(line.parent, LibraryIngestQueuePanel)


async def test_the_queue_shows_the_registry_line_and_clears_it(tmp_path, monkeypatch):
    """Through the real Library screen (its one-line hand-off to the state)."""
    submitted: list = []
    toasts: list[str] = []
    app, screen, host = _import_canvas(tmp_path, submitted, monkeypatch, toasts)
    async with host.run_test(size=SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _wait_for_selector(screen, pilot, "#library-ingest-path")

        app.library_ingest_jobs.set_index_preparation(LINE)
        line = await _wait_for_selector(screen, pilot, "#library-ingest-index-preparation")
        assert str(line.content) == LINE

        app.library_ingest_jobs.set_index_preparation(None)
        await _wait_for_condition(
            pilot,
            lambda: not screen.query("#library-ingest-index-preparation"),
            timeout=10.0,
            message="the preparation line outlived the download",
        )


async def test_the_line_does_not_disarm_a_pending_clear_finished(tmp_path, monkeypatch):
    """preflight-2a row 12: only a queue change disarms the two-press Clear finished."""
    submitted: list = []
    toasts: list[str] = []
    app, screen, host = _import_canvas(tmp_path, submitted, monkeypatch, toasts)
    async with host.run_test(size=SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _wait_for_selector(screen, pilot, "#library-ingest-path")
        registry = app.library_ingest_jobs
        job_id = registry.submit(source_path="/data/inbox/done.md").job_id
        registry.mark_parsing(job_id)
        registry.mark_writing(job_id)
        registry.mark_done(job_id, media_id=1)

        clear = await _wait_for_selector(screen, pilot, "#library-ingest-clear-finished")
        clear.press()
        await _wait_for_condition(
            pilot, lambda: screen._ingest_state.clear_finished_armed, timeout=10.0,
            message="the first Clear finished press did not arm",
        )

        registry.set_index_preparation(LINE)
        await _wait_for_selector(screen, pilot, "#library-ingest-index-preparation")
        assert screen._ingest_state.clear_finished_armed is True


async def test_at_100x30_the_preparation_line_still_names_the_model_and_its_source(
    tmp_path, monkeypatch
):
    """AC#7 at AC#9's 100x30: the line wraps rather than truncate, so the
    model and "from Hugging Face" stay readable. RED on 21ea9d1623, whose
    one-line rule painted "…one-time model download: sentence-transforme…"."""
    submitted: list = []
    toasts: list[str] = []
    app, screen, host = _import_canvas(tmp_path, submitted, monkeypatch, toasts)
    async with host.run_test(size=(100, 30)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _wait_for_selector(screen, pilot, "#library-ingest-path")
        app.library_ingest_jobs.set_index_preparation(LINE)
        line = await _wait_for_selector(screen, pilot, "#library-ingest-index-preparation")
        screen.query_one("LibraryIngestCanvas").scroll_to_widget(
            line, animate=False, immediate=True, top=True
        )
        await pilot.pause(0.3)
        region = line.region
        strips = host.screen._compositor.render_strips()
        painted = " ".join(
            strips[y].text[region.x : region.x + region.width]
            for y in range(region.y, region.y + region.height)
        )
        painted = " ".join(painted.split())
        assert "sentence-transformers/all-MiniLM-L6-v2" in painted, painted
        assert "from Hugging Face" in painted, painted

