"""The first Workflows visit, while its panes are still being built in."""

import asyncio

import pytest
from textual.css.query import NoMatches

from Tests.UI.test_workflows_editor import WorkflowEditorHarness, painted_text


class FirstVisitHarness(WorkflowEditorHarness):
    """Supplies the authoring services on demand, as the app does."""

    def __init__(self, tmp_path):
        super().__init__(tmp_path)
        self._services = self.workflow_documents, self.workflow_drafts
        self.workflow_documents = self.workflow_drafts = None
        self.opening = asyncio.Event()
        self.may_open = asyncio.Event()
        self.failures = 0

    async def ensure_workflow_authoring(self):
        self.opening.set()
        await self.may_open.wait()
        if self.failures:
            self.failures -= 1
            raise OSError("private storage path")
        self.workflow_documents, self.workflow_drafts = self._services

    async def on_unmount(self):
        await self._services[1].close()
        self.db.close()


async def wait_until(pilot, condition):
    async with asyncio.timeout(10):
        while not condition():
            await pilot.pause(0.01)


async def loaded(screen, pilot):
    await wait_until(pilot, lambda: screen._loaded)
    await pilot.pause()


@pytest.mark.bootstrap_profile
@pytest.mark.parametrize("act", ["on_resize", "action_focus_next_workbench_pane"])
async def test_layout_requests_wait_for_the_first_visits_panes(
    tmp_path, monkeypatch, act
):
    harness = FirstVisitHarness(tmp_path)
    async with harness.run_test(size=(160, 48)) as pilot:
        await asyncio.wait_for(harness.opening.wait(), 10)
        screen = harness.screen
        removed, may_mount = asyncio.Event(), asyncio.Event()
        mount_all, layout_panes = screen.mount_all, screen._layout_panes
        laid_out, errors = asyncio.Event(), []

        async def held_mount_all(widgets):
            removed.set()
            await may_mount.wait()
            await mount_all(widgets)

        def recorded_layout():
            try:
                layout_panes()
            except NoMatches as error:
                errors.append(error)
            laid_out.set()

        monkeypatch.setattr(screen, "mount_all", held_mount_all)
        monkeypatch.setattr(screen, "_layout_panes", recorded_layout)
        harness.may_open.set()
        await asyncio.wait_for(removed.wait(), 10)
        try:
            assert screen.controller is not None
            assert not screen.query("#workflow-panes")
            getattr(screen, act)()
            if act == "on_resize":
                await asyncio.wait_for(laid_out.wait(), 10)
        finally:
            may_mount.set()
        assert not errors
        await loaded(screen, pilot)
        # The mount load's own pass still lays the finished panes out.
        await wait_until(
            pilot, lambda: not screen.query_one("#workflow-selectors").display
        )
        assert not errors


@pytest.mark.bootstrap_profile
async def test_retry_after_a_failed_open_loads_without_a_false_error(tmp_path):
    harness = FirstVisitHarness(tmp_path)
    harness.failures = 1
    harness.may_open.set()
    async with harness.run_test(size=(160, 48)) as pilot:
        await wait_until(
            pilot,
            lambda: "Local authoring could not open" in painted_text(harness.screen),
        )
        screen = harness.screen
        assert await pilot.click("#workflow-retry-save")
        await loaded(screen, pilot)
        await harness.workers.wait_for_complete()
        await pilot.pause()
        assert screen._error == ""
        assert "operation failed" not in painted_text(screen)
        assert screen.controller.drafts._listeners == [screen._owner_changed]


@pytest.mark.bootstrap_profile
async def test_second_retry_press_restarts_the_open_and_subscribes_once(tmp_path):
    harness = FirstVisitHarness(tmp_path)
    harness.failures = 1
    harness.may_open.set()
    async with harness.run_test(size=(160, 48)) as pilot:
        await wait_until(
            pilot,
            lambda: "Local authoring could not open" in painted_text(harness.screen),
        )
        screen = harness.screen
        harness.may_open.clear()
        assert await pilot.click("#workflow-retry-save")
        assert await pilot.click("#workflow-retry-save")
        harness.may_open.set()
        await loaded(screen, pilot)
        await harness.workers.wait_for_complete()
        await pilot.pause()
        assert screen._error == ""
        assert screen.controller.drafts._listeners == [screen._owner_changed]
