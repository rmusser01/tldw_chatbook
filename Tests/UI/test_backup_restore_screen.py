"""Canonical backup UI reports only the evidence supplied by its service."""

import pytest

from Tests.Backup_Recovery.conftest import (
    helper_resource_root as helper_resource_root,  # noqa: PLC0414 - pytest fixture re-export
)

# Load shared owner fixtures before per-test HOME/config retargeting.
from Tests.Backup_Recovery.test_held_sqlite_rollback import replacement_case
from Tests.Backup_Recovery.test_launcher import (
    pre_safety_recovery as pre_safety_recovery,  # noqa: PLC0414 - shared actual native fixture
)


@pytest.fixture(autouse=True)
def _disable_model_catalog_refresh():
    """This screen harness has no application startup or catalog refresh.

    Production composition runs in a fresh, explicitly selected child profile.
    Avoid importing the full application solely to patch its startup here.
    """


def test_archive_verification_does_not_claim_profile_opened():
    from tldw_chatbook.UI.Screens.backup_restore_state import result_label

    assert (
        result_label(
            archive_verified=True,
            restoration_validated=False,
            opened=False,
            needs_setup=False,
        )
        == "Archive verified"
    )


@pytest.mark.parametrize(
    ("verified", "validated", "opened", "setup", "expected"),
    [
        (False, False, False, False, "Not verified"),
        (True, True, False, False, "Restoration validated"),
        (True, True, True, False, "Opened successfully"),
        (True, True, True, True, "Needs setup"),
    ],
)
def test_result_labels_distinguish_validation_opening_and_setup(
    verified, validated, opened, setup, expected
):
    from tldw_chatbook.UI.Screens.backup_restore_state import result_label

    assert (
        result_label(
            archive_verified=verified,
            restoration_validated=validated,
            opened=opened,
            needs_setup=setup,
        )
        == expected
    )


@pytest.mark.asyncio
async def test_actual_archive_inspection_survives_navigation(tmp_path, monkeypatch):
    import asyncio
    from threading import Event

    from textual.widgets import Input, Static

    from Tests.Backup_Recovery.test_archive_reader import archive
    from Tests.UI.consolidated_css import ConsolidatedCSSApp as App
    from tldw_chatbook.Backup_Recovery import archive_reader
    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService
    from tldw_chatbook.UI.Screens.backup_restore_screen import BackupRestoreScreen

    source = archive(tmp_path)
    service = RecoveryService(tmp_path / "control")
    entered, release = Event(), Event()
    acquire = archive_reader.acquire

    def held_acquire(*args, **kwargs):
        entered.set()
        assert release.wait(10)
        return acquire(*args, **kwargs)

    monkeypatch.setattr(archive_reader, "acquire", held_acquire)

    class Harness(App):
        def on_mount(self):
            self.push_screen(BackupRestoreScreen(service, config_paths=()))

    app = Harness()
    try:
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.click("#backup-open-inspect")
            screen = app.screen
            screen.query_one("#backup-source", Input).value = str(source)
            await pilot.click("#backup-inspect")
            for _ in range(100):
                if entered.is_set():
                    break
                await asyncio.sleep(0.01)
            assert entered.is_set()
            operation = service.current()["operation_id"]
            await pilot.press("escape")
            # On a busy machine press() can return before the app has acted.
            async with asyncio.timeout(5):
                while isinstance(app.screen, BackupRestoreScreen):
                    await asyncio.sleep(0.01)
            assert not isinstance(app.screen, BackupRestoreScreen)
            assert service.status(operation)["state"] == "running"
            release.set()
            result = await asyncio.to_thread(service.wait, operation, timeout=10)
            assert result["result"]["archive_verified"]
            app.push_screen(BackupRestoreScreen(service, config_paths=()))
            await pilot.pause()
            assert "Archive verified" in str(
                app.screen.query_one("#backup-status", Static).render()
            )
            await pilot.click("#backup-open-inspect")
            # The first summary in a process imports about 100 modules on its
            # worker thread: 2 s at load 36, 7 to 12 s at load 70 to 108.
            for _ in range(3000):
                summary = str(
                    app.screen.query_one("#backup-inspection-summary", Static).render()
                )
                if "Files:" in summary:
                    break
                await asyncio.sleep(0.01)
            assert "Files:" in summary
    finally:
        release.set()
        await asyncio.to_thread(service.close)


@pytest.mark.asyncio
@pytest.mark.parametrize("credentials", [False, True])
async def test_invalid_backup_filename_review_explains_suffix_and_disables_create(
    tmp_path, credentials
):
    from textual.widgets import Button, Checkbox, Input, Static

    from Tests.UI.consolidated_css import ConsolidatedCSSApp as App
    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService
    from tldw_chatbook.UI.Screens.backup_restore_screen import BackupRestoreScreen

    selected = tmp_path / "config.toml"
    selected.write_text('[general]\nusers_name="fixture"\n')
    selected.chmod(0o600)
    service = RecoveryService(tmp_path / "control")

    class Harness(App):
        def on_mount(self):
            self.push_screen(BackupRestoreScreen(service, config_paths=(selected,)))

    app = Harness()
    try:
        async with app.run_test(size=(100, 40)) as pilot:
            await pilot.click("#backup-open-create")
            screen = app.screen
            screen.query_one("#backup-destination", Input).value = str(tmp_path / "backup.zip")
            if credentials:
                screen.query_one("#backup-credentials", Checkbox).value = True
                for identifier in ("backup-password", "backup-password-confirm"):
                    screen.query_one("#" + identifier, Input).value = "disposable-password"
            await pilot.click("#backup-review")
            await screen.workers.wait_for_complete()
            await pilot.pause()
            message = str(screen.query_one("#backup-message", Static).render())
            assert ".tldw-backup.zip" in message and ".tldw-backup.zip.age" in message
            assert screen.query_one("#backup-create", Button).disabled
            assert service.current() is None
    finally:
        service.close()


@pytest.mark.asyncio
async def test_password_mismatch_stays_in_view_and_inputs_clear_on_back(tmp_path):
    from textual.widgets import Input, Static

    from Tests.UI.consolidated_css import ConsolidatedCSSApp as App
    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService
    from tldw_chatbook.UI.Screens.backup_restore_screen import BackupRestoreScreen

    service = RecoveryService(tmp_path / "control")

    class Harness(App):
        def on_mount(self):
            self.push_screen(BackupRestoreScreen(service, config_paths=()))

    app = Harness()
    try:
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.click("#backup-open-create")
            screen = app.screen
            password = screen.query_one("#backup-password", Input)
            confirmation = screen.query_one("#backup-password-confirm", Input)
            password.value = "first-private-password"
            confirmation.value = "different"
            await pilot.click("#backup-review")
            assert service.current() is None
            assert "match" in str(screen.query_one("#backup-message", Static).render())
            await pilot.press("escape")
            assert password.value == ""
            assert confirmation.value == ""
    finally:
        service.close()


@pytest.mark.asyncio
async def test_actual_recovery_copy_requires_confirmation_and_displays_tombstone(
    tmp_path, monkeypatch, helper_resource_root
):
    import asyncio
    from dataclasses import replace
    from threading import Event

    from textual.widgets import Button, Checkbox, Static

    from Tests.UI.consolidated_css import ConsolidatedCSSApp as App
    from tldw_chatbook.Backup_Recovery import crypto, replacement
    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService
    from tldw_chatbook.UI.Screens.backup_restore_screen import BackupRestoreScreen

    monkeypatch.setattr(crypto, "_package_resource_root", lambda: helper_resource_root)
    with replacement_case(tmp_path, monkeypatch, prepared=False) as case:
        candidate, plan, _, _, _, _ = case
        control = tmp_path / "control"
        operation = replacement.replace(
            replace(
                plan, acknowledged_credential_issues=("credential_format_unreadable",)
            ),
            candidate,
            control_root=control,
            rollback_password=b"private rollback",
            cancel=Event(),
        )
        service = RecoveryService(control)

        class Harness(App):
            def on_mount(self):
                self.push_screen(BackupRestoreScreen(service))

        app = Harness()
        try:
            async with app.run_test(size=(80, 24)) as pilot:
                await pilot.click("#backup-open-copies")
                async with asyncio.timeout(10):
                    while not app.screen.query(".backup-review-delete"):
                        await asyncio.sleep(0.01)
                app.screen.query_one(".backup-review-delete", Button).focus()
                await pilot.press("enter")
                # On a busy machine press() can return before the app has acted.
                async with asyncio.timeout(10):
                    while operation not in str(
                        app.screen.query_one("#backup-delete-preview", Static).render()
                    ):
                        await asyncio.sleep(0.01)
                assert operation in str(
                    app.screen.query_one("#backup-delete-preview", Static).render()
                )
                app.screen.query_one("#backup-delete-copy", Button).focus()
                await pilot.press("enter")
                # Without the refusal on screen, the assert would prove nothing.
                async with asyncio.timeout(10):
                    while "acknowledge the deletion consequence" not in str(
                        app.screen.query_one("#backup-message", Static).render()
                    ):
                        await asyncio.sleep(0.01)
                assert service.current() is None
                app.screen.query_one("#backup-delete-confirm", Checkbox).value = True
                await pilot.pause()
                # Textual ignores Enter while the refused press still shows (0.2 s).
                async with asyncio.timeout(5):
                    while app.screen.query_one(
                        "#backup-delete-copy", Button
                    ).has_class("-active"):
                        await asyncio.sleep(0.01)
                await pilot.press("enter")
                async with asyncio.timeout(10):
                    while service.current() is None:
                        await asyncio.sleep(0.01)
                current = service.current()
                assert current is not None
                terminal = await asyncio.to_thread(
                    service.wait, current["operation_id"], timeout=10
                )
                assert terminal["state"] == "succeeded", terminal
                async with asyncio.timeout(10):
                    while any(
                        not button.disabled
                        for button in app.screen.query(".backup-review-delete")
                    ):
                        await asyncio.sleep(0.01)
                copy = service.recovery_copies()[0]
                assert copy.status == "missing" and not copy.path.exists()
        finally:
            await asyncio.to_thread(service.close)


@pytest.mark.asyncio
async def test_narrow_local_lists_do_not_start_an_operation(tmp_path):
    import asyncio

    from textual.widgets import Static

    from Tests.UI.consolidated_css import ConsolidatedCSSApp as App
    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService
    from tldw_chatbook.UI.Screens.backup_restore_screen import BackupRestoreScreen

    service = RecoveryService(tmp_path / "control")

    class Harness(App):
        def on_mount(self):
            self.push_screen(BackupRestoreScreen(service))

    app = Harness()
    try:
        async with app.run_test(size=(54, 20)) as pilot:
            for action, title in (
                ("copies", "Recovery copies"),
                ("profiles", "Restored profiles"),
            ):
                assert await pilot.click("#backup-open-" + action)
                async with asyncio.timeout(5):
                    while title not in str(
                        app.screen.query_one("#backup-list-title", Static).render()
                    ):
                        await asyncio.sleep(0.01)
                assert service.current() is None
            await pilot.press("escape")
            assert not isinstance(app.screen, BackupRestoreScreen)
    finally:
        service.close()


@pytest.mark.asyncio
async def test_credential_omission_acknowledgement_does_not_transfer_to_new_source(
    tmp_path,
):
    from textual.widgets import Checkbox, Input

    from Tests.UI.consolidated_css import ConsolidatedCSSApp as App
    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService
    from tldw_chatbook.UI.Screens.backup_restore_screen import BackupRestoreScreen

    service = RecoveryService(tmp_path / "control")

    class Harness(App):
        def on_mount(self):
            self.push_screen(BackupRestoreScreen(service))

    app = Harness()
    try:
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.click("#backup-open-create")
            screen = app.screen
            screen.query_one("#backup-credentials", Checkbox).value = True
            await pilot.pause()
            code = "credential_format_unreadable"
            screen._review_codes_seen = (code,)
            await screen._show_credential_review((code,))
            screen.query_one(".backup-acknowledge-credential", Checkbox).value = True
            await pilot.pause()
            assert screen._options()["acknowledged_credential_issues"] == (code,)
            screen.query_one("#backup-destination", Input).value = str(
                tmp_path / "other.zip"
            )
            await pilot.pause()
            assert screen._options()["acknowledged_credential_issues"] == ()
    finally:
        service.close()


@pytest.mark.asyncio
async def test_later_rollback_reviews_native_plan_then_preserves_new_safety_copy(
    tmp_path, monkeypatch, helper_resource_root
):
    import asyncio

    from textual.widgets import Button, Checkbox, Input, Static

    from Tests.Backup_Recovery.test_later_rollback import _completed
    from Tests.UI.consolidated_css import ConsolidatedCSSApp as App
    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService
    from tldw_chatbook.UI.Screens.backup_restore_screen import BackupRestoreScreen

    with _completed(tmp_path, monkeypatch, helper_resource_root) as (
        case,
        _original,
        prior,
    ):
        service = RecoveryService(tmp_path / "control")
        selector = case[-1]

        def reviewed_target(paths, *, options):
            # This installed fixture declares the current Research DB directly;
            # its deliberately minimal config does not select that DB. Keep this
            # target-review seam explicit, not a claim of full profile discovery.
            assert paths == (selector,)
            return case[1].target

        monkeypatch.setattr(service, "preview_backup", reviewed_target)

        class Harness(App):
            def on_mount(self):
                self.push_screen(BackupRestoreScreen(service, config_paths=(selector,)))

        app = Harness()
        try:
            async with app.run_test(size=(100, 36)) as pilot:
                await pilot.click("#backup-open-copies")
                async with asyncio.timeout(10):
                    while not app.screen.query(".backup-review-rollback"):
                        await asyncio.sleep(0.01)
                screen = app.screen
                screen.query_one(".backup-review-rollback", Button).focus()
                await pilot.press("enter")
                # On a busy machine press() can return before the app has acted,
                # and the key would then go to the button focused next.
                async with asyncio.timeout(10):
                    while "Selected recovery copy" not in str(
                        screen.query_one("#backup-later-preview", Static).render()
                    ):
                        await asyncio.sleep(0.01)
                screen.query_one("#backup-copy-password", Input).value = "original"
                screen.query_one("#backup-later-review", Button).focus()
                await pilot.press("enter")
                async with asyncio.timeout(15):
                    while screen.query_one("#backup-later-start", Button).disabled:
                        await asyncio.sleep(0.02)
                assert "Restore:" in str(
                    screen.query_one("#backup-later-preview", Static).render()
                )
                assert screen.query_one("#backup-copy-password", Input).value == ""
                screen.query_one("#backup-later-start", Button).focus()
                await pilot.press("enter")
                # On a busy machine press() can return before the app has acted,
                # so wait for the refusal; else the assert would prove nothing.
                async with asyncio.timeout(10):
                    while "Confirm the reviewed consequences" not in str(
                        screen.query_one("#backup-message", Static).render()
                    ):
                        await asyncio.sleep(0.02)
                assert service.current()["kind"] == "preview_rollback"
                screen.query_one("#backup-copy-password", Input).value = "original"
                screen.query_one("#backup-safety-password", Input).value = "new safety"
                screen.query_one("#backup-safety-confirm", Input).value = "new safety"
                screen.query_one("#backup-later-confirm", Checkbox).value = True
                await pilot.pause()
                # Textual ignores Enter while the refused press still shows (0.2 s).
                async with asyncio.timeout(5):
                    while screen.query_one("#backup-later-start", Button).has_class(
                        "-active"
                    ):
                        await asyncio.sleep(0.02)
                screen.query_one("#backup-later-start", Button).focus()
                await pilot.press("enter")
                # Start runs start_rollback on a worker thread; until it does,
                # current() is still the preview (a loaded host read it).
                async with asyncio.timeout(15):
                    while service.current()["kind"] == "preview_rollback":
                        await asyncio.sleep(0.02)
                operation = service.current()["operation_id"]
                assert service.current()["kind"] == "later_rollback"
                assert all(
                    screen.query_one("#" + field, Input).value == ""
                    for field in (
                        "backup-copy-password",
                        "backup-safety-password",
                        "backup-safety-confirm",
                    )
                )
                result = await asyncio.to_thread(service.wait, operation, timeout=40)
                assert result["state"] == "succeeded", dict(result)
                assert selector.read_bytes() == prior
                copies = service.recovery_copies()
                assert len(copies) == 2 and all(
                    row.status == "verified" for row in copies
                )
        finally:
            await asyncio.to_thread(service.close)


@pytest.mark.asyncio
async def test_pending_abort_preserves_actual_pre_safety_originals(
    pre_safety_recovery, monkeypatch, tmp_path
):
    import asyncio

    from textual.widgets import Button, Input

    from Tests.UI.consolidated_css import ConsolidatedCSSApp as App
    from tldw_chatbook.Backup_Recovery import bootstrap
    from tldw_chatbook.UI.Screens.backup_restore_screen import BackupRestoreScreen

    service, pending, before, selector = pre_safety_recovery
    forwarded = []
    start = service.start_recovery

    def observed(*args, **kwargs):
        forwarded.append((kwargs["action"], kwargs.get("rollback_password")))
        return start(*args, **kwargs)

    monkeypatch.setattr(service, "start_recovery", observed)

    class Harness(App):
        def on_mount(self):
            self.push_screen(BackupRestoreScreen(service))

    app = Harness()
    async with app.run_test(size=(90, 30)) as pilot:
        await pilot.click("#backup-open-copies")
        async with asyncio.timeout(15):
            while not app.screen.query(".backup-recover-abort"):
                await asyncio.sleep(0.05)
        screen = app.screen
        button = screen.query_one(".backup-recover-abort", Button)
        assert str(button.label) == "Abort untouched replacement"
        screen.query_one(
            "#backup-copy-password", Input
        ).value = "unrelated-private-password"
        button.focus()
        await pilot.press("enter")
        async with asyncio.timeout(40):
            while service.current() is None or service.current()["state"] == "running":
                await asyncio.sleep(0.05)
        assert service.current()["result"]["aborted"]
        assert forwarded == [("abort", None)]
        assert screen.query_one("#backup-copy-password", Input).value == ""
        assert not service.pending_operations()
        assert all(path.read_bytes() == content for path, content in before.items())
        assert bootstrap.startup_permission(selector, tmp_path / "bootstrap")[0]
        assert service.status(pending)["result"]["aborted"]


@pytest.mark.asyncio
async def test_editing_source_requires_new_actual_archive_inspection(tmp_path):
    import asyncio

    from textual.widgets import Button, Input, Static

    from Tests.Backup_Recovery.test_archive_reader import archive
    from Tests.UI.consolidated_css import ConsolidatedCSSApp as App
    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService
    from tldw_chatbook.UI.Screens.backup_restore_screen import BackupRestoreScreen

    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    source_a = archive(first, data=b"archive A")
    source_b = archive(second, data=b"different archive B bytes")
    service = RecoveryService(tmp_path / "control")

    class Harness(App):
        def on_mount(self):
            self.push_screen(BackupRestoreScreen(service))

    app = Harness()
    try:
        async with app.run_test(size=(90, 30)) as pilot:
            await pilot.click("#backup-open-inspect")
            screen = app.screen
            screen.query_one("#backup-source", Input).value = str(source_a)
            await pilot.click("#backup-inspect")
            async with asyncio.timeout(15):
                while screen._inspection_id is None:
                    await asyncio.sleep(0.05)
            first_id = screen._inspection_id
            screen.query_one("#backup-source", Input).value = str(source_b)
            await pilot.pause(0.5)
            assert screen._inspection_id is None
            assert screen._inspection_summary is None
            assert not screen.query_one("#backup-restore-form").display
            assert screen.query_one("#backup-start-restore", Button).disabled
            assert "Files:" not in str(
                screen.query_one("#backup-inspection-summary", Static).render()
            )
            assert service.inspection(
                first_id
            ).digest  # Accepted acquired bytes remain owned.
            await pilot.click("#backup-inspect")
            async with asyncio.timeout(15):
                while screen._inspection_id is None:
                    await asyncio.sleep(0.05)
            assert screen._inspection_id != first_id
            assert (
                service.inspection(screen._inspection_id).digest
                != service.inspection(first_id).digest
            )
            assert screen._inspection_summary["payload_bytes"] == len(
                b"different archive B bytes"
            )
    finally:
        await asyncio.to_thread(service.close)


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["none", "target", "source", "destination", "profile", "mode", "reinspect"])
async def test_replacement_omissions_require_explicit_review_after_untouched_abort(
    tmp_path, monkeypatch, helper_resource_root, change
):
    import asyncio

    from textual.widgets import Button, Input, Select

    from Tests.UI.consolidated_css import ConsolidatedCSSApp as App
    from tldw_chatbook.Backup_Recovery import crypto
    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService
    from tldw_chatbook.UI.Screens.backup_restore_screen import BackupRestoreScreen

    monkeypatch.setattr(crypto, "_package_resource_root", lambda: helper_resource_root)
    with replacement_case(tmp_path, monkeypatch, prepared=False) as case:
        _, original, _, _, source, selector = case
        before = selector.read_bytes()
        service = RecoveryService(tmp_path / "control")
        # This native fixture has an explicitly selected two-owner inventory.
        # All archive, planner, staging, rollback and publication code is real.
        monkeypatch.setattr(service, "preview_backup", lambda *a, **kw: original.target)

        class Harness(App):
            def on_mount(self):
                self.push_screen(BackupRestoreScreen(service))

        async def click(pilot, identifier):
            pilot.app.screen.query_one(identifier, Button).focus()
            await pilot.press("enter")
            await pilot.pause()

        async def reviewed(pilot):
            await click(pilot, "#backup-review-restore")
            async with asyncio.timeout(10):
                while pilot.app.screen._restore_plan is None:
                    await asyncio.sleep(.02)

        async def started_restore():
            # Start runs service.start_restore on a worker thread, so until it
            # does, current() is still the previous operation (a loaded host
            # read the inspection's empty review_issues).
            async with asyncio.timeout(15):
                while (service.current() or {}).get("kind") != "restore":
                    await asyncio.sleep(.02)
            return service.current()["operation_id"]

        app = Harness()
        try:
            async with app.run_test(size=(110, 40)) as pilot:
                screen = app.screen
                await click(pilot, "#backup-open-inspect")
                screen.query_one("#backup-source", Input).value = str(tmp_path / "replacement.zip")
                await click(pilot, "#backup-inspect")
                async with asyncio.timeout(10):
                    while screen._inspection_summary is None:
                        await asyncio.sleep(.02)
                mapping = dict((*original.destinations, *original.selectors))
                for index, slot in enumerate(screen._inspection_summary["destination_slots"]):
                    screen.query_one(f"#backup-root-{index}", Input).value = (
                        str(tmp_path / "unused-isolated-choice")
                        if slot["kind"] == "profile_base"
                        else str(mapping[slot["logical_id"]])
                    )
                screen.query_one("#backup-restore-mode", Select).value = "replace"
                screen.query_one("#backup-target-config", Input).value = str(selector)
                screen.query_one("#backup-profile-name-0", Input).value = "Local"
                screen.query_one("#backup-rollback-password", Input).value = "rollback"
                screen.query_one("#backup-rollback-confirm", Input).value = "rollback"
                await pilot.pause()
                await reviewed(pilot)
                assert not screen._restore_plan.acknowledged_credential_issues
                await click(pilot, "#backup-start-restore")
                state = await asyncio.to_thread(service.wait, await started_restore(), timeout=30)
                assert state["review_issues"] == ("credential_format_unreadable",)
                screen._refresh_status()
                await pilot.pause()
                # The same worker thread then tells the screen which restore it
                # started. That can come after the restore has already stopped,
                # and the review shows only once the screen knows.
                async with asyncio.timeout(10):
                    while not screen.query(".backup-acknowledge-restore-credential"):
                        await asyncio.sleep(.02)
                boxes = list(screen.query(".backup-acknowledge-restore-credential"))
                assert len(boxes) == 1
                assert not boxes[0].value
                assert selector.read_bytes() == before
                await click(pilot, "#backup-open-copies")
                async with asyncio.timeout(10):
                    while not list(screen.query(".backup-recover-abort")):
                        await asyncio.sleep(.02)
                await click(pilot, ".backup-recover-abort")
                # On a busy machine click() can return before the app has acted.
                async with asyncio.timeout(10):
                    while service.current()["kind"] == "restore":
                        await asyncio.sleep(.02)
                state = await asyncio.to_thread(service.wait, service.current()["operation_id"], timeout=15)
                assert state["result"]["aborted"]
                assert selector.read_bytes() == before
                await click(pilot, "#backup-open-inspect")
                boxes[0].value = True
                await pilot.pause()
                if change != "none":
                    failed_operation = screen._requested_restore_operation
                    codes = screen._restore_review_codes_seen
                    if change == "reinspect":
                        await click(pilot, "#backup-inspect")
                    elif change == "mode":
                        screen.query_one("#backup-restore-mode", Select).value = "isolated"
                    else:
                        identifier = {
                            "target": "backup-target-config",
                            "source": "backup-source",
                            "destination": "backup-root-0",
                            "profile": "backup-profile-name-0",
                        }[change]
                        field = screen.query_one("#" + identifier, Input)
                        field.value += "-changed"
                    await pilot.pause()
                    # On a busy machine that can end before the app has acted.
                    async with asyncio.timeout(10):
                        while boxes[0].value:
                            await asyncio.sleep(.02)
                    # A late result from the original operation cannot restore
                    # unchecked evidence after the user changed its inputs.
                    await screen._show_restore_credential_review(failed_operation, codes)
                    assert not boxes[0].value
                    assert boxes[0].disabled
                    assert not screen.query_one("#backup-restore-credential-review").display
                    assert screen._restore_plan is None
                    assert selector.read_bytes() == before
                    return
                screen.query_one("#backup-rollback-password", Input).value = "rollback"
                screen.query_one("#backup-rollback-confirm", Input).value = "rollback"
                await pilot.pause()
                await reviewed(pilot)
                assert screen._restore_plan.acknowledged_credential_issues == ("credential_format_unreadable",)
                await click(pilot, "#backup-start-restore")
                state = await asyncio.to_thread(service.wait, await started_restore(), timeout=40)
                assert state["state"] == "succeeded", dict(state)
                assert state["result"]["restoration_validated"]
                assert selector.read_bytes() != before
                assert source.exists()
        finally:
            await asyncio.to_thread(service.close)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ("restore", "later"))
async def test_retention_review_survives_target_omissions_only_for_same_selection(
    tmp_path, monkeypatch, mode
):
    import asyncio

    from textual.widgets import Checkbox, Input, Select, Static

    from Tests.UI.consolidated_css import ConsolidatedCSSApp as App
    from tldw_chatbook.Backup_Recovery.capture import CaptureReviewRequired
    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService
    from tldw_chatbook.UI.Screens.backup_restore_screen import BackupRestoreScreen

    service = RecoveryService(tmp_path / "control")

    class Harness(App):
        def on_mount(self):
            self.push_screen(BackupRestoreScreen(service))

    app = Harness()
    try:
        async with app.run_test(size=(110, 40)) as pilot:
            screen = app.screen
            if mode == "restore":
                screen._show_mode("inspect")
                screen._inspection_id = "fixture-inspection"
                screen._inspection_summary = {
                    "destination_slots": (),
                    "profile_ids": (),
                }
                screen.query_one("#backup-restore-mode", Select).value = "replace"
                target_id = "#backup-target-config"
                area_id = "#backup-restore-credential-review"
                screen.query_one("#backup-restore-form").display = True
            else:
                screen._show_mode("copies")
                screen.query_one("#backup-later-form").display = True
                screen._rollback_copy_id = "fixture-copy"
                target_id = "#backup-later-target"
                area_id = "#backup-later-credential-review"
            screen.query_one(target_id, Input).value = str(tmp_path / "config.toml")
            await pilot.pause()
            retention = "credential_isolated_retention_required"

            def refused(operation, cancel):
                raise CaptureReviewRequired((retention,))

            operation = service._start(
                "restore" if mode == "restore" else "later_rollback", refused
            )
            if mode == "restore":
                screen._requested_restore_operation = operation
            else:
                screen._requested_rollback_operation = operation
                screen._rollback_selection = screen._later_selection()
            assert (await asyncio.to_thread(service.wait, operation, timeout=10))[
                "state"
            ] == "failed"
            screen._refresh_status()
            await pilot.pause()
            area = screen.query_one(area_id)
            assert "encrypted" in str(area.query_one(Static).content)
            assert "Abort" not in str(area.query_one(Static).content)
            box = area.query_one(Checkbox)
            assert "retention" in str(box.label) and not box.value
            box.value = True
            await pilot.pause()
            acknowledged = []
            if mode == "restore":
                monkeypatch.setattr(
                    screen,
                    "_preview_restore",
                    # The worker also takes its Review's cancel (code review
                    # item 5, TASK-34100.16.1.3) as a keyword.
                    lambda *args, **kwargs: acknowledged.append(args[7]),
                )
                review = screen._review_restore
            else:
                monkeypatch.setattr(
                    screen,
                    "_preview_rollback",
                    lambda *args: acknowledged.append(args[-1]),
                )

                def review():
                    screen.query_one("#backup-copy-password", Input).value = "old"
                    screen._review_rollback()

            review()
            assert acknowledged[-1] == (retention,)
            manual = ("credential_manual_recovery_required:actual-target",)

            async def show_manual():
                def refused_manual(operation, cancel):
                    raise CaptureReviewRequired(manual)

                manual_operation = service._start(
                    "restore" if mode == "restore" else "later_rollback", refused_manual
                )
                await asyncio.to_thread(service.wait, manual_operation, timeout=10)
                if mode == "restore":
                    screen._requested_restore_operation = manual_operation
                    screen._restore_review_codes_seen = manual
                    await screen._show_restore_credential_review(
                        manual_operation, manual
                    )
                else:
                    screen._later_review_codes_seen = manual
                    await screen._show_later_credential_review(
                        screen._revision,
                        screen._later_selection(),
                        manual,
                        pending=True,
                    )

            await show_manual()
            area.query_one(Checkbox).value = True
            await pilot.pause()
            review()
            assert set(acknowledged[-1]) == {retention, *manual}
            screen.query_one(target_id, Input).value = str(tmp_path / "other.toml")
            await pilot.pause()
            await show_manual()
            area.query_one(Checkbox).value = True
            await pilot.pause()
            review()
            assert acknowledged[-1] == manual
    finally:
        await asyncio.to_thread(service.close)


@pytest.mark.asyncio
async def test_later_credential_omissions_remain_visible_during_keyboard_review(tmp_path):
    import asyncio

    from textual.containers import Vertical, VerticalScroll
    from textual.widgets import Button

    from Tests.UI.consolidated_css import ConsolidatedCSSApp as App
    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService
    from tldw_chatbook.UI.Screens.backup_restore_screen import BackupRestoreScreen

    service = RecoveryService(tmp_path / "control")

    class Harness(App):
        def on_mount(self):
            self.push_screen(BackupRestoreScreen(service, config_paths=()))

    app = Harness()
    try:
        async with app.run_test(size=(100, 36)) as pilot:
            screen = app.screen
            screen._show_mode("copies")
            screen.query_one("#backup-later-form").display = True
            screen._rollback_copy_id = "fixture-copy"
            codes = tuple(
                f"credential_unavailable:provider_{index}:native_keyring_unavailable"
                for index in range(8)
            )
            await pilot.pause()
            screen._later_review_codes_seen = codes
            await screen._show_later_credential_review(
                screen._revision, screen._later_selection(), codes, pending=False
            )
            await pilot.pause()
            area = screen.query_one("#backup-later-credential-review", Vertical)
            body = screen.query_one("#backup-body", VerticalScroll)
            boxes = list(screen.query(".backup-acknowledge-later-credential"))
            assert tuple(box.name for box in boxes) == codes
            assert all(not box.value for box in boxes)
            boxes[0].focus()
            for index, box in enumerate(boxes):
                if index:
                    await pilot.press("tab")
                await pilot.pause()
                # On a busy machine press() can return before the app has acted.
                async with asyncio.timeout(5):
                    while app.focused is not box:
                        await asyncio.sleep(0.01)
                assert app.focused is box
                # Textual scrolls a newly focused widget into view in a later
                # callback (Screen.set_focus -> call_later), so a slow runner
                # can read the region first; give the scroll up to 5 s.
                for _ in range(100):
                    visible = box.region.intersection(area.region).intersection(
                        body.content_region
                    )
                    if visible == box.region:
                        break
                    await pilot.pause(0.05)
                assert visible == box.region, "Focused omission is clipped"
                await pilot.press("space")
                async with asyncio.timeout(5):
                    while not box.value:
                        await asyncio.sleep(0.01)
                assert box.value
            assert all(box.value for box in boxes)
            assert screen._rollback_plan is None
            assert screen.query_one("#backup-later-start", Button).disabled
    finally:
        await asyncio.to_thread(service.close)
