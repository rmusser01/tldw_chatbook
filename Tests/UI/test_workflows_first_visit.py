"""The first Workflows visit, while its panes are still being built in."""

import asyncio

import pytest
from textual.css.query import NoMatches
from textual.widgets import Button

from Tests.UI.test_workflows_editor import WorkflowEditorHarness, painted_text
from tldw_chatbook.UI.Workflows_Modules.editor import WorkflowEditor

OPEN_FAILED = "Local authoring could not open"
WAIT_SECONDS = 30


class FirstVisitHarness(WorkflowEditorHarness):
    """Supplies the authoring services on demand, as the app does."""

    def __init__(self, tmp_path, *, failures=0):
        super().__init__(tmp_path)
        self._services = self.workflow_documents, self.workflow_drafts
        self.workflow_documents = self.workflow_drafts = None
        self.may_open = asyncio.Event()
        self.opens = 0
        self.failures = failures

    async def ensure_workflow_authoring(self):
        self.opens += 1
        await self.may_open.wait()
        if self.failures:
            self.failures -= 1
            raise OSError("private storage path")
        self.workflow_documents, self.workflow_drafts = self._services

    async def on_unmount(self):
        # Textual runs the parent's handler next; it closes both services.
        self.workflow_documents, self.workflow_drafts = self._services


async def wait_until(pilot, condition):
    async with asyncio.timeout(WAIT_SECONDS):
        while not condition():
            await pilot.pause(0.01)


async def press_retry(harness, pilot):
    # Textual ignores a click while the button still shows its last press.
    button = harness.screen.query_one("#workflow-retry-save", Button)
    await wait_until(pilot, lambda: not button.has_class("-active"))
    assert await pilot.click(button)


async def assert_loaded_once(harness, pilot):
    screen = harness.screen
    await wait_until(pilot, lambda: screen._loaded)
    await harness.workers.wait_for_complete()
    await wait_until(pilot, lambda: screen.query_one(WorkflowEditor).draft)
    assert screen._error == ""
    assert "operation failed" not in painted_text(screen)
    assert screen.controller.drafts._listeners == [screen._owner_changed]


async def hold_build(harness, pilot, monkeypatch):
    """Stop the rebuild after the old content is gone; return its release."""
    await wait_until(pilot, lambda: harness.opens)
    screen = harness.screen
    removed, may_mount = asyncio.Event(), asyncio.Event()
    mount_all = screen.mount_all

    async def held_mount_all(widgets):
        removed.set()
        await may_mount.wait()
        await mount_all(widgets)

    monkeypatch.setattr(screen, "mount_all", held_mount_all)
    harness.may_open.set()
    await asyncio.wait_for(removed.wait(), WAIT_SECONDS)
    assert screen.controller is not None
    assert not screen.query("#workflow-panes")
    return may_mount


@pytest.mark.bootstrap_profile
async def test_resize_while_panes_are_built_applies_to_the_finished_panes(
    tmp_path, monkeypatch
):
    harness = FirstVisitHarness(tmp_path)
    async with harness.run_test(size=(160, 48)) as pilot:
        may_mount = await hold_build(harness, pilot, monkeypatch)
        screen = harness.screen
        layout_panes = screen._layout_panes
        laid_out, errors = asyncio.Event(), []

        def recorded_layout():
            try:
                layout_panes()
            except NoMatches as error:
                errors.append(error)
            laid_out.set()

        monkeypatch.setattr(screen, "_layout_panes", recorded_layout)
        try:
            await pilot.resize_terminal(110, 28)
            await asyncio.wait_for(laid_out.wait(), WAIT_SECONDS)
        finally:
            may_mount.set()
        assert not errors
        await wait_until(pilot, lambda: screen._loaded)
        await wait_until(pilot, lambda: screen.has_class("workflow-short"))
        assert not errors
        # Two of the three panes: neither the old width nor an unmeasured one.
        assert not screen.query_one("#workflows-library").display
        assert screen.query_one("#workflows-navigator").display
        assert screen.query_one("#workflow-selectors").display


@pytest.mark.bootstrap_profile
async def test_f6_while_panes_are_built_does_nothing(tmp_path, monkeypatch):
    harness = FirstVisitHarness(tmp_path)
    async with harness.run_test(size=(160, 48)) as pilot:
        may_mount = await hold_build(harness, pilot, monkeypatch)
        try:
            harness.screen.action_focus_next_workbench_pane()
        finally:
            may_mount.set()
        await assert_loaded_once(harness, pilot)


@pytest.mark.bootstrap_profile
async def test_retry_handled_while_panes_are_built_shows_no_error(
    tmp_path, monkeypatch
):
    harness = FirstVisitHarness(tmp_path)
    async with harness.run_test(size=(160, 48)) as pilot:
        may_mount = await hold_build(harness, pilot, monkeypatch)
        try:
            harness.screen.workflow_button(
                Button.Pressed(Button(id="workflow-retry-save"))
            )
            assert harness.screen._busy
            await wait_until(pilot, lambda: not harness.screen._busy)
        finally:
            may_mount.set()
        await assert_loaded_once(harness, pilot)


@pytest.mark.bootstrap_profile
async def test_each_failed_open_is_reported_and_the_next_retry_loads(tmp_path):
    harness = FirstVisitHarness(tmp_path, failures=2)
    harness.may_open.set()
    async with harness.run_test(size=(160, 48)) as pilot:
        await wait_until(pilot, lambda: OPEN_FAILED in painted_text(harness.screen))
        harness.may_open.clear()
        await press_retry(harness, pilot)
        # The press is acknowledged, so a repeated failure is not mistaken
        # for a dead button.
        await wait_until(pilot, lambda: "Loading local" in painted_text(harness.screen))
        harness.may_open.set()
        await wait_until(pilot, lambda: OPEN_FAILED in painted_text(harness.screen))
        assert harness.opens == 2
        await press_retry(harness, pilot)
        await assert_loaded_once(harness, pilot)


@pytest.mark.bootstrap_profile
async def test_second_retry_press_replaces_the_first_open(tmp_path):
    harness = FirstVisitHarness(tmp_path, failures=1)
    harness.may_open.set()
    async with harness.run_test(size=(160, 48)) as pilot:
        await wait_until(pilot, lambda: OPEN_FAILED in painted_text(harness.screen))
        harness.may_open.clear()
        for opens in (2, 3):
            await press_retry(harness, pilot)
            await wait_until(pilot, lambda opens=opens: harness.opens == opens)
        harness.may_open.set()
        await assert_loaded_once(harness, pilot)


@pytest.mark.bootstrap_profile
async def test_failed_pane_build_offers_retry_and_survives_resize(
    tmp_path, monkeypatch
):
    harness = FirstVisitHarness(tmp_path)
    async with harness.run_test(size=(160, 48)) as pilot:
        await wait_until(pilot, lambda: harness.opens)
        screen = harness.screen
        mount_all = screen.mount_all

        def failing_mount_all(widgets):
            monkeypatch.setattr(screen, "mount_all", mount_all)
            raise RuntimeError("pane build failed")

        monkeypatch.setattr(screen, "mount_all", failing_mount_all)
        harness.may_open.set()
        await harness.workers.wait_for_complete()
        screen._layout_panes()
        screen.action_focus_next_workbench_pane()
        await wait_until(pilot, lambda: OPEN_FAILED in painted_text(screen))
        await press_retry(harness, pilot)
        await assert_loaded_once(harness, pilot)
