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
async def test_hidden_console_bounded_section_does_not_spin_under_held_updates() -> None:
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

    # Negative control (Carbon M1): prove the same harness catches a widget that
    # re-queues call_after_refresh under batch_update() + presentation_hidden=True.
    spinner_calls = 0

    class _SpinningWidget(Static):
        def trigger_spin(self) -> None:
            def _again() -> None:
                nonlocal spinner_calls
                spinner_calls += 1
                if spinner_calls < 20:
                    self.call_after_refresh(_again)

            self.call_after_refresh(_again)

    spinner = _SpinningWidget("spin-probe", id="spin-probe")
    spin_app = _HiddenSpinHarness(lambda: spinner)
    async with spin_app.run_test(size=(60, 24)) as pilot:
        await pilot.pause()
        spin_app.set_presentation_hidden(True)
        with spin_app.batch_update():
            spinner.trigger_spin()
            await asyncio.sleep(0.15)
            assert spinner_calls >= 20, f"negative control failed to detect spin: {spinner_calls}"
        spin_app.set_presentation_hidden(False)
        await pilot.pause()


@pytest.mark.ui
@pytest.mark.asyncio
async def test_hidden_presentation_preserves_short_timeout_and_live_toasts_until_resume() -> (
    None
):
    """Negative control vs hidden hold: visible toasts expire; hidden toasts survive and flush."""
    app = _HiddenSpinHarness(lambda: Static("hidden-route-body", id="route-body"))
    async with app.run_test(size=(90, 24)) as pilot:
        await pilot.pause()

        # Negative control: a short-timeout toast while visible expires on schedule.
        app.notify("visible-ephemeral-toast", timeout=0.05)
        await pilot.pause()
        await asyncio.sleep(0.12)
        await pilot.pause()
        assert not any(
            n.message == "visible-ephemeral-toast" for n in list(app._notifications)
        )

        # Hide with both an already-live toast and a toast raised while hidden.
        app.notify("live-before-hide", timeout=0.5)
        await pilot.pause()
        assert any(n.message == "live-before-hide" for n in list(app._notifications))

        app.set_presentation_hidden(True)
        with app.batch_update():
            app.notify("hidden-toast-must-not-expire", timeout=0.6)
            t0 = time.monotonic()
            await asyncio.sleep(0.15)
            elapsed = time.monotonic() - t0
            assert elapsed < 0.6
            assert [n["message"] for n in app.pending_hidden_notices] == [
                "live-before-hide",
                "hidden-toast-must-not-expire",
            ]
            assert list(app._notifications) == []

        # Resume AFTER releasing batch_update(): both toasts flush into live app._notifications.
        app.set_presentation_hidden(False)
        assert app.pending_hidden_notices == ()
        await pilot.pause()
        live_messages = [n.message for n in list(app._notifications)]
        assert "live-before-hide" in live_messages
        assert "hidden-toast-must-not-expire" in live_messages
        assert app.query_one("#route-body", Static) is not None
