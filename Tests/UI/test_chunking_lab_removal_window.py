"""Chunking Lab workers that resume while their view is removed (TASK-47111).

Each worker probes one child to decide the view is live, then looks up its
siblings. Textual removes the children one by one before Unmount, so the probe
can outlive them; ``hold_exit`` keeps the probed child to hold that window open.
"""

import asyncio
import threading

import pytest
from textual.worker import WorkerState

from Tests.Chunking.test_lab_comparison import make_result
from Tests.private_profile import private_profile_test
from Tests.UI.consolidated_css import ConsolidatedCSSApp
from Tests.UI.removal_window import hold_exit, until
from Tests.UI.test_chunking_lab_results import ResultsApp, settle
from Tests.UI.test_chunking_lab_screen import settle_lab


def _held(module, monkeypatch, name):
    """Make ``module.name`` (called on a worker thread) wait for ``release``."""
    started, release = threading.Event(), threading.Event()
    native = getattr(module, name)

    def held(*args):
        started.set()
        release.wait(5)
        return native(*args)

    monkeypatch.setattr(module, name, held)
    return started, release


# The engine Chunker reads [Chunking] through the guarded config loader, which
# refuses under the per-test config redirect (raw_source_selection_changed).
@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_inspection_finishing_while_the_region_is_removed_paints_nothing(
    monkeypatch,
):
    """The inspection worker (default ``exit_on_error``) probed
    ``#mapping-status``, then repainted dropped siblings; the ``NoMatches``
    ended the app."""
    from tldw_chatbook.UI.Chunking_Lab_Modules import results_region

    app = ResultsApp()
    async with app.run_test(size=(80, 24)) as pilot:
        region = app.query_one(results_region.ResultsRegion)
        region.show_results(None, make_result(), stale_ids=frozenset())
        await settle(app, pilot)
        started, release = _held(results_region, monkeypatch, "chunk_mapping")
        hold = asyncio.Event()
        try:
            assert await pilot.click("#view-compare")
            await until(started.is_set, "the inspection never started")
            (worker,) = [w for w in app.workers if w.group == "result-inspection"]
            probe = region.query_one("#mapping-status")
            hold_exit(probe, hold)
            region.remove()
            await until(
                lambda: list(region.children) == [probe],
                "the probe's siblings never left",
            )
            release.set()
            await until(lambda: worker.is_finished, "the inspection never finished")
        finally:
            release.set()
            hold.set()
        await until(lambda: not region.is_attached, "the region never unmounted")
        assert worker.state is WorkerState.SUCCESS, repr(worker.error)
        assert app.is_running


@pytest.mark.asyncio
@private_profile_test
async def test_render_finishing_while_the_lab_is_removed_paints_nothing(
    request, monkeypatch
):
    """The session render probed ``#lab-message``, then queried dropped
    siblings; its worker (``exit_on_error=False``) failed with ``NoMatches``."""
    from Tests.UI.app_factory import _build_test_app
    from tldw_chatbook.UI.Screens import chunking_lab_screen

    owner_app = _build_test_app()
    host = ConsolidatedCSSApp()
    try:
        async with host.run_test(size=(120, 40)) as pilot:
            screen = chunking_lab_screen.ChunkingLabScreen(owner_app)
            await host.push_screen(screen)
            await asyncio.wait_for(screen.wait_until_ready(), 10)
            await settle_lab(host, screen, pilot)
            started, release = _held(chunking_lab_screen, monkeypatch, "_validation")
            hold = asyncio.Event()
            try:
                screen._coordinator_changed(None)  # As a coordinator publication.
                await until(started.is_set, "the render never started")
                (worker,) = [w for w in host.workers if w.group == "lab-render"]
                hold_exit(screen.query_one("#lab-message"), hold)
                host.pop_screen()
                await until(
                    lambda: not screen.query("#lab-status"),
                    "the status line never left",
                )
                release.set()
                await until(lambda: worker.is_finished, "the render never finished")
            finally:
                release.set()
                hold.set()
            await until(lambda: not screen.is_attached, "the Lab never unmounted")
            assert worker.state is WorkerState.SUCCESS, repr(worker.error)
            assert host.is_running
    finally:
        owner = getattr(owner_app, "_chunking_lab_coordinator", None)
        if owner is not None:
            await owner.close()
            owner_app._chunking_lab_coordinator = None
