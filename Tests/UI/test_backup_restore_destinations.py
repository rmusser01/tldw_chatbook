"""Restore choices remain keyboard reachable and require a reviewed profile name."""

import asyncio

import pytest


@pytest.fixture(autouse=True)
def _disable_model_catalog_refresh():
    """The recovery-only harness never starts full-app catalog refresh."""


@pytest.mark.asyncio
async def test_keyboard_profile_destination_review_requires_name(tmp_path):
    from textual.widgets import Button, Input, Static

    from Tests.Backup_Recovery.test_restore_destinations import profile_archive
    from Tests.UI.consolidated_css import ConsolidatedCSSApp as App
    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService
    from tldw_chatbook.UI.Screens.backup_restore_screen import BackupRestoreScreen

    (tmp_path / "restore-locations").mkdir(mode=0o700)
    service = RecoveryService(tmp_path / "control")
    op = service.start_inspection(profile_archive(tmp_path), password=None)
    assert service.wait(op)["state"] == "succeeded"

    class Harness(App):
        def on_mount(self):
            self.push_screen(BackupRestoreScreen(service))

    async def press(pilot, identifier):
        pilot.app.screen.query_one(identifier, Button).focus()
        await pilot.press("enter")
        await pilot.pause()

    try:
        async with Harness().run_test(size=(110, 40)) as pilot:
            screen = pilot.app.screen
            await press(pilot, "#backup-open-inspect")
            async with asyncio.timeout(10):
                while screen._inspection_summary is None:
                    await asyncio.sleep(0.02)
            fields = list(screen.query("#backup-destination-slots Input"))
            assert len(fields) == 2
            screen.query_one("#backup-root-0", Input).value = str(
                tmp_path / "restore-locations" / "new"
            )
            await press(pilot, "#backup-review-restore")
            assert "display name" in str(
                screen.query_one("#backup-message", Static).render()
            )
            assert screen.query_one("#backup-start-restore", Button).disabled
            screen.query_one("#backup-profile-name-0", Input).focus()
            await pilot.press("N", "e", "w")
            await press(pilot, "#backup-review-restore")
            async with asyncio.timeout(10):
                while screen._restore_plan is None:
                    await asyncio.sleep(0.02)
            assert dict(screen._restore_plan.profile_names) == {"source": "New"}
            assert not screen.query_one("#backup-start-restore", Button).disabled
            assert "Local profile name: New" in str(
                screen.query_one("#backup-restore-preview", Static).render()
            )
    finally:
        service.close()


@pytest.mark.asyncio
async def test_acknowledged_partial_review_does_not_ask_for_acknowledgement_again(
    tmp_path,
):
    from textual.widgets import Static

    from Tests.UI.consolidated_css import ConsolidatedCSSApp as App
    from tldw_chatbook.Backup_Recovery.models import Inventory
    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService
    from tldw_chatbook.UI.Screens.backup_restore_screen import BackupRestoreScreen

    service = RecoveryService(tmp_path / "control")

    class Harness(App):
        def on_mount(self):
            self.push_screen(BackupRestoreScreen(service))

    try:
        async with Harness().run_test() as pilot:
            screen = pilot.app.screen
            inventory = Inventory((), False, "test", ())
            details = {
                "inventory": inventory,
                "complete": False,
                "maintenance": "Writers resume after copying.",
                "availability": (True, ""),
                "capacity": (),
                "credential_mode": "exclude",
            }
            screen._show_preview(
                screen._revision,
                details,
                ((), tmp_path / "backup.zip", {"allow_partial": True}),
            )
            text = str(screen.query_one("#backup-coverage", Static).render())
            assert "Partial — acknowledged" in text
            assert "acknowledgement required" not in text
    finally:
        service.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("surface", ["status", "source", "start"])
async def test_operation_failures_show_corrective_guidance(tmp_path, surface):
    from textual.widgets import Static

    from Tests.UI.consolidated_css import ConsolidatedCSSApp as App
    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService
    from tldw_chatbook.UI.Screens.backup_restore_screen import BackupRestoreScreen

    service = RecoveryService(tmp_path / "control")
    operation = service.start_inspection(tmp_path / "missing.zip", password=None)
    assert service.wait(operation)["state"] == "failed"

    class Harness(App):
        def on_mount(self):
            self.push_screen(BackupRestoreScreen(service))

    try:
        async with Harness().run_test() as pilot:
            screen = pilot.app.screen
            if surface == "status":
                screen._refresh_status()
                text = str(screen.query_one("#backup-status", Static).render())
            elif surface == "source":
                screen._show_preview(screen._revision, None, "destination_exists")
                text = str(screen.query_one("#backup-message", Static).render())
            else:
                screen._operation_start_ready(
                    screen._revision, "restore", None, "destination_exists"
                )
                text = str(screen.query_one("#backup-message", Static).render())
            assert any(word in text for word in ("Choose", "Review", "Enter", "Check"))
            assert "missing.zip" not in text
    finally:
        service.close()


@pytest.mark.asyncio
async def test_sync_replacement_host_after_the_screen_closed_ends_quietly(tmp_path):
    """TASK-45308: a restore-form update landing after the screen closed raised.

    A summary or requirements update that was in flight when the screen closed
    reached ``_sync_replacement_host``, whose slot queries then found no widgets
    (``NoMatches('#backup-root-0')``, as ``WorkerFailed`` from ``run_test``'s exit).
    """
    from textual.widgets import Button

    from Tests.Backup_Recovery.test_restore_destinations import profile_archive
    from Tests.UI.consolidated_css import ConsolidatedCSSApp as App
    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService
    from tldw_chatbook.UI.Screens.backup_restore_screen import BackupRestoreScreen

    (tmp_path / "restore-locations").mkdir(mode=0o700)
    service = RecoveryService(tmp_path / "control")
    op = service.start_inspection(profile_archive(tmp_path), password=None)
    assert service.wait(op)["state"] == "succeeded"

    class Harness(App):
        def on_mount(self):
            self.push_screen(BackupRestoreScreen(service))

    try:
        async with Harness().run_test(size=(110, 40)) as pilot:
            screen = pilot.app.screen
            screen.query_one("#backup-open-inspect", Button).focus()
            await pilot.press("enter")
            await pilot.pause()
            async with asyncio.timeout(10):
                while screen._inspection_summary is None:
                    await asyncio.sleep(0.02)
            screen._sync_replacement_host()  # mounted: the slots are there
            await screen.remove()
            screen._sync_replacement_host()  # closed: ends quietly
    finally:
        service.close()


async def _inspect_with_hook(tmp_path, hook, *, before=False):
    """Run the real Inspect flow with ``hook(app, screen)`` awaited inside the summary update.

    The hook runs around the data-group selector's ``set_groups`` (an await inside
    ``_summary_ready``; before it when ``before``), so it can close the screen,
    exit the app or push another screen while the update is in flight. What
    ``_deliver`` raises into the summary worker is kept in ``seen["raised"]``.
    TASK-45308.
    """
    from textual.widgets import Button

    from Tests.Backup_Recovery.test_restore_destinations import profile_archive
    from Tests.UI.consolidated_css import ConsolidatedCSSApp as App
    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService
    from tldw_chatbook.UI.Screens import backup_restore_screen as module
    from tldw_chatbook.UI.Screens.backup_restore_screen import BackupRestoreScreen

    (tmp_path / "restore-locations").mkdir(mode=0o700)
    service = RecoveryService(tmp_path / "control")
    op = service.start_inspection(profile_archive(tmp_path), password=None)
    assert service.wait(op)["state"] == "succeeded"

    restore_screen = BackupRestoreScreen(service)

    class Harness(App):
        def on_mount(self):
            self.push_screen(restore_screen)

    original = module.BackupDataGroupSelector.set_groups
    seen = {}

    async def set_then_hook(self, *args, **kwargs):
        app = self.app
        if before:
            seen["hooked"] = True
            await hook(app, restore_screen)
        result = await original(self, *args, **kwargs)
        if not before:
            seen["hooked"] = True
            await hook(app, restore_screen)
        return result

    real_deliver = BackupRestoreScreen._deliver

    def recording_deliver(self, app, callback, *args):
        try:
            return real_deliver(self, app, callback, *args)
        except BaseException as error:
            seen["raised"] = error
            raise
        finally:
            seen["delivered"] = True

    module.BackupDataGroupSelector.set_groups = set_then_hook
    BackupRestoreScreen._deliver = recording_deliver
    app = Harness()
    try:
        async with app.run_test(size=(110, 40)) as pilot:
            seen["screen"] = restore_screen
            if not seen.get("hooked") and pilot.app.screen is restore_screen:
                restore_screen.query_one("#backup-open-inspect", Button).focus()
                await pilot.press("enter")
                await pilot.pause()
            async with asyncio.timeout(10):
                # The worker leaves the list once the app has its error, if any.
                while not seen.get("delivered") or any(
                    worker.group == "backup-summary" for worker in app.workers
                ):
                    await asyncio.sleep(0.02)
            assert seen.get("hooked"), "the update never reached the hook"
            seen["running"] = app.is_running
    finally:
        module.BackupDataGroupSelector.set_groups = original
        BackupRestoreScreen._deliver = real_deliver
        service.close()
    return app, seen


@pytest.mark.asyncio
async def test_a_screen_removed_during_the_summary_update_ends_it_quietly(tmp_path):
    """TASK-45308: removal during the update raised NoMatches out of the worker."""

    async def close(app, screen):
        await screen.remove()

    app, seen = await _inspect_with_hook(tmp_path, close)
    assert "raised" not in seen, seen.get("raised")


@pytest.mark.asyncio
async def test_the_app_exiting_during_the_summary_update_exits_cleanly(tmp_path):
    """TASK-45308: an exit during the update raised MountError and stopped the app."""

    async def leave(app, screen):
        app.exit()
        await asyncio.sleep(0.3)

    app, seen = await _inspect_with_hook(tmp_path, leave, before=True)
    assert "raised" not in seen, seen.get("raised")
    assert app.return_code in (0, None)


@pytest.mark.asyncio
async def test_a_mounted_screen_missing_its_slots_container_still_raises(tmp_path):
    """Negative control: a layout bug on a live screen must not be swallowed."""
    from textual.worker import WorkerFailed

    async def lose_slots(app, screen):
        await screen.query_one("#backup-destination-slots").remove()

    with pytest.raises(WorkerFailed) as caught:
        await _inspect_with_hook(tmp_path, lose_slots)
    assert "backup-destination-slots" in str(caught.value.error)


@pytest.mark.asyncio
async def test_a_suspended_screen_still_gets_its_summary_update(tmp_path):
    """Another screen pushed over the restore screen does not discard its update."""
    from textual.screen import Screen

    async def cover(app, screen):
        await app.push_screen(Screen())

    app, seen = await _inspect_with_hook(tmp_path, cover)
    screen = seen["screen"]
    assert screen._inspection_summary is not None
