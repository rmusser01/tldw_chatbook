"""TASK-1214: DestinationHeader survives a sync before its children exist.

``DestinationHeader.on_mount`` calls ``sync_state``, which used to
``query_one`` the header's own ``compose()`` children unconditionally. Textual
8.2.8 mounts a widget in two steps: ``mount()`` registers it in the DOM at
once, and the widget's own message loop later dispatches ``Compose`` (which
mounts the children) and then ``Mount`` (``MessagePump._pre_process``).
``Widget.mount`` returns an empty ``AwaitMount`` for a widget that is pruning
or closing, so a header removed (or an app exiting) in the gap between the two
steps runs ``on_mount`` with no children, and the lookup raised ``NoMatches``
out of ``on_mount``. Under load that gap was hit about one run in three.

These tests force the ordering instead of relying on load:

* the header is pruned before its ``Compose`` runs (the ``on_mount`` crash);
* a caller pushes a new state before the header's ``Compose`` runs (the same
  lookup, reached from outside), and the mounted header must then show it.
"""

from __future__ import annotations

import asyncio

import pytest
from textual.app import App, ComposeResult
from textual.containers import Vertical
from textual.widgets import Static

from tldw_chatbook.UI.Workbench.workbench_state import WorkbenchHeaderState
from tldw_chatbook.UI.Workbench.workbench_widgets import DestinationHeader

pytestmark = pytest.mark.unit

INITIAL = WorkbenchHeaderState(title="Console", subtitle="Ready", status="ready")
PUSHED = WorkbenchHeaderState(
    title="Console",
    subtitle="Streaming reply",
    status="running",
    status_label="Generating",
)


class _HostApp(App[None]):
    def compose(self) -> ComposeResult:
        yield Vertical(id="host")


def _raise_app_crash(app: App) -> None:
    """Surface an exception the app recorded (``App._handle_exception``)."""
    crash = getattr(app, "_exception", None)
    if crash is not None:
        raise crash


async def _wait_until_mounted(pilot, header: DestinationHeader) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + 5.0
    while not header.is_mounted:
        _raise_app_crash(pilot.app)
        if loop.time() > deadline:
            raise TimeoutError("DestinationHeader never finished mounting")
        await pilot.pause(0.02)


def _text(header: DestinationHeader, widget_id: str) -> str:
    return str(header.query_one(widget_id, Static).content)


async def test_header_pruned_before_its_compose_mounts_without_raising():
    app = _HostApp()
    async with app.run_test() as pilot:
        host = app.query_one("#host", Vertical)
        header = DestinationHeader(INITIAL, id="pruned-header")
        # Registered in the DOM now; its own Compose/Mount have not run yet.
        host.mount(header)
        # Pruning first makes Textual skip the compose() mount, so on_mount
        # runs on a header with no children: the race the task reports.
        await header.remove()
        await pilot.pause()
        _raise_app_crash(app)
        assert not header.children
        assert not host.children


async def test_state_pushed_before_compose_shows_once_mounted():
    app = _HostApp()
    async with app.run_test() as pilot:
        host = app.query_one("#host", Vertical)
        header = DestinationHeader(INITIAL, id="early-header")
        host.mount(header)
        # A caller syncs before the header's children exist.
        header.sync_state(PUSHED)
        await _wait_until_mounted(pilot, header)
        await pilot.pause()

        assert _text(header, "#workbench-header-title") == "Console"
        assert _text(header, "#workbench-header-subtitle") == "Streaming reply"
        assert _text(header, "#workbench-header-status") == "Generating"
        assert header.has_class("status-running")
        assert not header.has_class("status-ready")
        assert header.has_class("density-normal")
        assert not header.has_class("has-empty-subtitle")


async def test_header_mounted_normally_shows_title_subtitle_and_status():
    app = _HostApp()
    async with app.run_test() as pilot:
        header = DestinationHeader(INITIAL, id="plain-header")
        await app.query_one("#host", Vertical).mount(header)
        await pilot.pause()

        assert _text(header, "#workbench-header-title") == "Console"
        assert _text(header, "#workbench-header-subtitle") == "Ready"
        assert _text(header, "#workbench-header-status") == "Ready"
        assert header.has_class("status-ready")

        header.sync_state(PUSHED)
        await pilot.pause()
        assert _text(header, "#workbench-header-subtitle") == "Streaming reply"
        assert _text(header, "#workbench-header-status") == "Generating"
        assert header.has_class("status-running")
