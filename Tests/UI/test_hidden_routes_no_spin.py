"""ADR-385 Rule 3 / Rule 6 gate: hidden presentation under batch_update() must not spin."""

from __future__ import annotations

import asyncio
import time

import pytest
from textual.app import App, ComposeResult
from textual.widgets import Static

from tldw_chatbook.app_lifecycle import LifecycleMixin
from tldw_chatbook.Widgets.Console.console_bounded_section import ConsoleBoundedSection


class _HiddenSpinHarness(LifecycleMixin, App[None]):
    """Minimal Textual app combining LifecycleMixin with live widgets under held updates."""

    def __init__(self, widget_factory) -> None:
        super().__init__()
        self._widget_factory = widget_factory

    def compose(self) -> ComposeResult:
        yield self._widget_factory()

    async def _shutdown_app_owned_lifecycles(self) -> None:
        return None

    async def _retire_app_sqlite_handles(self) -> None:
        return None

    def on_unmount(self, event) -> None:
        # Skip TldwCli's full profile/DB teardown in this minimal widget harness.
        event.prevent_default()


@pytest.mark.ui
@pytest.mark.asyncio
async def test_hidden_console_bounded_section_and_logs_window_do_not_spin_under_held_updates() -> (
    None
):
    """Under batch_update() + presentation_hidden=True, height changes and timers stay idle."""
    content = Static("\n".join(f"row {i}" for i in range(18)), id="conversations-body")
    section = ConsoleBoundedSection(
        content,
        section_id="conversations",
        allocation=14,
        max_content_lines=20,
    )
    app = _HiddenSpinHarness(lambda: section)

    async with app.run_test(size=(60, 24)) as pilot:
        await pilot.pause()
        # Mount children and hide with held updates (ADR-385 Rule 3 guarded hold).
        reconcile_calls = 0
        original_reconcile = section._run_scheduled_reconcile

        def _counting_reconcile() -> None:
            nonlocal reconcile_calls
            reconcile_calls += 1
            original_reconcile()

        section._run_scheduled_reconcile = _counting_reconcile  # type: ignore[method-assign]

        app.set_presentation_hidden(True)
        with app.batch_update():
            section.set_allocation(6)
            section.set_allocation(12)
            # A real timer must fire promptly (no after-refresh spin starving the loop).
            t0 = time.monotonic()
            await asyncio.sleep(0.15)
            elapsed = time.monotonic() - t0
            assert elapsed < 0.6, f"event loop starved while hidden: {elapsed:.3f}s"
            assert reconcile_calls <= 4, f"bounded section spun while hidden: {reconcile_calls}"

        app.set_presentation_hidden(False)
        await pilot.pause()

    # A hidden app under batch_update() must retain short-timeout notices without
    # letting them expire unseen, and stay completely idle while hidden.
    notice_app = _HiddenSpinHarness(lambda: Static("hidden-route-body", id="route-body"))
    async with notice_app.run_test(size=(90, 24)) as pilot:
        await pilot.pause()
        notice_app.set_presentation_hidden(True)
        with notice_app.batch_update():
            notice_app.notify("hidden-toast-must-not-expire", timeout=0.05)
            t0 = time.monotonic()
            await asyncio.sleep(0.15)
            elapsed = time.monotonic() - t0
            assert elapsed < 0.6
            assert len(notice_app.pending_hidden_notices) == 1
        notice_app.set_presentation_hidden(False)
        assert notice_app.pending_hidden_notices == ()
        await pilot.pause()
        assert notice_app.query_one("#route-body", Static) is not None
