"""Workflows mount defers its load sequence to an exclusive worker."""

import asyncio
import time
from typing import ClassVar

import pytest

from Tests.UI.consolidated_css import BUNDLED_STYLESHEET, ConsolidatedCSSApp
from tldw_chatbook.DB.Workflows_DB import WorkflowsDB
from tldw_chatbook.UI.Screens.workflows_screen import WorkflowsScreen
from tldw_chatbook.Workflows.document_service import DocumentService
from tldw_chatbook.Workflows.draft_session import DraftSession

pytestmark = pytest.mark.bootstrap_profile


def test_on_mount_spawns_the_load_worker_and_returns():
    screen = WorkflowsScreen.__new__(WorkflowsScreen)
    spawned = []

    def capture(coro, **kwargs):
        spawned.append((kwargs.get("group"), kwargs.get("exclusive"), coro))
        coro.close()  # never awaited: close to avoid a warning

    screen.run_worker = capture
    screen.on_mount()

    assert len(spawned) == 1, "on_mount must not load inline"
    group, exclusive, _coro = spawned[0]
    assert group == "workflows-mount-load"
    assert exclusive is True


class _FirstEntryHost(ConsolidatedCSSApp):
    """Supplies authoring only through `ensure_workflow_authoring`.

    That is the app's first entry (`app_lifecycle.ensure_workflow_authoring`):
    the screen composes without a controller, then sets one and recomposes.
    """

    CSS_PATH: ClassVar = [
        BUNDLED_STYLESHEET,
        BUNDLED_STYLESHEET.parent / "screen_feature_workflows.tcss",
    ]

    def __init__(self, tmp_path):
        super().__init__()
        self._db_path = tmp_path / "workflows.sqlite3"
        self.db = None
        self.workflow_documents = None
        self.workflow_drafts = None

    async def ensure_workflow_authoring(self):
        self.db = WorkflowsDB(self._db_path)
        self.workflow_documents = DocumentService(self.db)
        self.workflow_drafts = DraftSession(self.workflow_documents)

    async def on_mount(self):
        await self.push_screen(WorkflowsScreen(self))

    async def on_unmount(self):
        if self.workflow_drafts is not None:
            await self.workflow_drafts.close()
        if self.db is not None:
            self.db.close()


async def test_first_entry_resize_and_f6_wait_for_the_recomposed_panes(
    tmp_path, monkeypatch
):
    """TASK-46101: `_initialize_authoring` sets `controller` before the
    recompose mounts `#workflow-panes`. A resize callback or an F6 landing in
    between queried the absent panes and raised NoMatches into the app."""
    entered = asyncio.Event()
    release = asyncio.Event()
    recompose = WorkflowsScreen.recompose

    async def held_recompose(self):
        entered.set()
        await release.wait()
        return await recompose(self)

    monkeypatch.setattr(WorkflowsScreen, "recompose", held_recompose)
    host = _FirstEntryHost(tmp_path)
    async with host.run_test(size=(160, 40)) as pilot:
        await asyncio.wait_for(entered.wait(), timeout=30)
        screen = host.screen
        assert isinstance(screen, WorkflowsScreen)
        assert screen.controller is not None
        assert not screen.query("#workflow-panes")

        screen.action_focus_next_workbench_pane()
        await pilot.resize_terminal(90, 40)
        await pilot.pause()
        await pilot.pause()
        release.set()

        deadline = time.monotonic() + 30
        # A container mounts a step before its children: wait for the panes.
        while not (
            screen.query("#workflows-library")
            and screen.query("#workflow-library-selector")
        ):
            assert time.monotonic() < deadline, "the authoring panes never mounted"
            await pilot.pause(0.01)
        while screen.query_one("#workflows-library").display:
            assert time.monotonic() < deadline, "the pane layout never ran"
            await pilot.pause(0.01)

        # The layout the guard skipped still ran once the panes mounted: at
        # 90 columns only the editor fits, and the selectors stand in.
        assert not screen.query_one("#workflows-navigator").display
        assert screen.query_one("#workflows-editor").display
        assert screen.query_one("#workflow-library-selector").display
