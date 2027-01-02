"""Restore from setup: open on Inspect, name the format, recognise the wrong file.

TASK-34100.16 [entry-exit-handoff-16]. Welcome's "Restore a backup" opened
the generic "Backup & Restore" home, whose first action is Create backup. The
Inspect pane never named the archive format; a config.toml failed as
"Failed: inspecting ... (backup_operation_failed)"; a folder failed the same
way; and Create backup stayed disabled after Review with nothing on screen
saying why. These tests pin:

* the setup entry (``initial_mode="inspect"``) opens directly on Inspect,
  titled "Restore from a backup", and the Inspect pane names
  .tldw-backup.zip / .tldw-backup.zip.age;
* a *.toml gets "That's a settings file, not a backup archive" with the
  second-machine guide pointer, and a folder gets "Choose the archive file,
  not a folder." -- neither starts an inspection;
* a real archive still starts an inspection from the setup entry;
* whenever Create backup is disabled in the Create form, the line directly
  above the buttons says why (before Review, after a change voids it,
  Partial not acknowledged, not enough space, unavailable).
"""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture(autouse=True)
def _disable_model_catalog_refresh():
    """This screen harness has no application startup or catalog refresh.

    Same override as Tests/UI/test_backup_restore_screen.py: the UI conftest's
    version imports the full application inside the per-test sandbox.
    """


# --- pure rules (backup_restore_state) ---------------------------------------


def test_archive_source_problem_names_a_settings_file_and_a_folder(tmp_path):
    from tldw_chatbook.UI.Screens.backup_restore_state import archive_source_problem

    settings = tmp_path / "config.toml"
    settings.write_text("[general]\n")
    message = archive_source_problem(settings)
    assert message.startswith("That's a settings file, not a backup archive.")
    assert "Setting up another machine" in message
    assert "tldw-cli --config" in message
    # Review round 1: no repo path (an installed user has no Docs/), and no
    # path of any length -- the copy must fit the message line at 54 columns.
    assert "Docs/" not in message and str(tmp_path) not in message
    assert archive_source_problem(tmp_path / "a" / ("long" * 20) / "config.toml") == message
    assert archive_source_problem(tmp_path / "Other.TOML") is not None
    assert archive_source_problem(tmp_path) == "Choose the archive file, not a folder."
    assert archive_source_problem(tmp_path / "home.tldw-backup.zip") is None
    assert archive_source_problem(tmp_path / "home.tldw-backup.zip.age") is None


@pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0,
    reason="needs POSIX permissions that apply to this user",
)
def test_archive_source_problem_never_raises_for_an_unreadable_folder(tmp_path):
    """Review round 1: ``Path.is_dir()`` raises PermissionError on Python 3.12.

    An archive under a folder the terminal cannot traverse (a macOS
    privacy-protected Downloads, a chmod-000 folder) must fall through to the
    inspection, which reports its own failure, instead of raising.
    """
    from tldw_chatbook.UI.Screens.backup_restore_state import archive_source_problem

    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0)
    try:
        assert archive_source_problem(locked / "home.tldw-backup.zip") is None
        assert archive_source_problem(locked / "config.toml").startswith(
            "That's a settings file"
        )
    finally:
        locked.chmod(0o700)


def _capacity(sufficient=True, path="/Volumes/Backups"):
    return (
        {
            "path": path,
            "required_bytes": 2_000_000,
            "available_bytes": 1_000_000 if not sufficient else 9_000_000,
            "sufficient": sufficient,
        },
    )


def test_create_unavailable_reason_names_each_blocking_condition():
    from tldw_chatbook.UI.Screens.backup_restore_state import create_unavailable_reason

    def reason(**overrides):
        values = dict(
            complete=True,
            allow_partial=False,
            capacity=_capacity(),
            available=True,
            unavailable_message="",
            destination=Path("/Volumes/Backups/home.tldw-backup.zip"),
        )
        values.update(overrides)
        return create_unavailable_reason(**values)

    assert reason() is None
    assert reason(complete=False, allow_partial=True) is None
    partial = reason(complete=False)
    assert "Partial" in partial and "Acknowledge Partial archive" in partial
    assert "Review" in partial
    space = reason(capacity=_capacity(sufficient=False))
    assert space.startswith("Not enough free space") and "/Volumes/Backups" in space
    assert "choose another location" in space
    # Review round 1: the staging volume (the system temporary folder) has no
    # control in the form, so its row never advises moving the destination.
    staging = reason(capacity=_capacity(sufficient=False, path="/private/var/tmp"))
    assert staging.startswith("Not enough free space")
    assert "temporary folder" in staging
    assert "choose another location" not in staging
    unavailable = reason(available=False, unavailable_message="Pause writers first.")
    assert unavailable == "Create backup is unavailable: Pause writers first."
    # The service's own refusal outranks the form's conditions.
    assert reason(available=False, unavailable_message="X", complete=False).endswith("X")


# --- the screen ----------------------------------------------------------------


def _harness(service, **screen_kwargs):
    from Tests.UI.consolidated_css import ConsolidatedCSSApp as App
    from tldw_chatbook.UI.Screens.backup_restore_screen import BackupRestoreScreen

    class Harness(App):
        def on_mount(self):
            self.push_screen(BackupRestoreScreen(service, **screen_kwargs))

    return Harness()


def _text(screen, selector):
    from textual.widgets import Static

    return str(screen.query_one(selector, Static).render())


@pytest.mark.asyncio
async def test_setup_entry_opens_on_inspect_titled_restore_from_a_backup(tmp_path):
    from textual.widgets import Input

    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService

    service = RecoveryService(tmp_path / "control")
    app = _harness(service, config_paths=(), initial_mode="inspect")
    try:
        async with app.run_test(size=(100, 36)) as pilot:
            await pilot.pause()
            screen = app.screen
            assert _text(screen, "#backup-title") == "Restore from a backup"
            assert screen.query_one("#backup-inspect-form").display
            assert not screen.query_one("#backup-home").display
            assert not screen.query_one("#backup-create-form").display
            assert screen.query_one("#backup-inspect").display
            assert not screen.query_one("#backup-create").display
            hint = _text(screen, "#backup-archive-format")
            assert ".tldw-backup.zip" in hint and ".tldw-backup.zip.age" in hint
            # Ready to type the archive path straight away.
            assert screen.focused is screen.query_one("#backup-source", Input)
    finally:
        service.close()


@pytest.mark.asyncio
async def test_the_ordinary_entry_keeps_its_home_and_its_inspect_pane_names_the_format(
    tmp_path,
):
    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService

    service = RecoveryService(tmp_path / "control")
    app = _harness(service, config_paths=())
    try:
        async with app.run_test(size=(100, 36)) as pilot:
            screen = app.screen
            assert _text(screen, "#backup-title") == "Backup & Restore"
            assert screen.query_one("#backup-home").display
            await pilot.click("#backup-open-inspect")
            hint = _text(screen, "#backup-archive-format")
            assert ".tldw-backup.zip" in hint and ".tldw-backup.zip.age" in hint
    finally:
        service.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["settings", "folder"])
async def test_a_settings_file_or_a_folder_is_named_and_never_inspected(tmp_path, kind):
    from textual.widgets import Input

    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService

    if kind == "settings":
        source = tmp_path / "config.toml"
        source.write_text('[general]\nusers_name="copied"\n')
        expected = "That's a settings file, not a backup archive."
    else:
        source = tmp_path / "carried"
        source.mkdir()
        expected = "Choose the archive file, not a folder."
    service = RecoveryService(tmp_path / "control")
    app = _harness(service, config_paths=(), initial_mode="inspect")
    try:
        async with app.run_test(size=(100, 36)) as pilot:
            screen = app.screen
            screen.query_one("#backup-source", Input).value = str(source)
            await pilot.click("#backup-inspect")
            await pilot.pause()
            message = _text(screen, "#backup-message")
            assert message.startswith(expected), message
            assert "backup_operation_failed" not in message
            if kind == "settings":
                assert "Setting up another machine" in message
            assert service.current() is None
    finally:
        service.close()


@pytest.mark.asyncio
async def test_a_real_archive_still_starts_an_inspection_from_the_setup_entry(tmp_path):
    import asyncio

    from textual.widgets import Input

    from Tests.Backup_Recovery.test_archive_reader import archive
    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService

    source = archive(tmp_path)
    service = RecoveryService(tmp_path / "control")
    app = _harness(service, config_paths=(), initial_mode="inspect")
    try:
        async with app.run_test(size=(100, 36)) as pilot:
            screen = app.screen
            screen.query_one("#backup-source", Input).value = str(source)
            await pilot.click("#backup-inspect")
            current = service.current()
            assert current is not None and current["kind"].startswith("inspect")
            result = await asyncio.to_thread(
                service.wait, current["operation_id"], timeout=10
            )
            assert result["result"]["archive_verified"]
    finally:
        await asyncio.to_thread(service.close)


def _review_details(*, complete=True, sufficient=True, available=(True, None)):
    preview = SimpleNamespace(
        items=(), complete=complete, issues=(), scope_digest="digest"
    )
    return {
        "inventory": preview,
        "availability": available,
        "whole_profile": True,
        "complete": complete,
        "maintenance": "Writers pause while data is copied.",
        "capacity": _capacity(sufficient),
        "credential_mode": "exclude",
    }


@pytest.mark.asyncio
async def test_a_disabled_create_always_says_why_on_the_line_above_it(tmp_path):
    from textual.widgets import Button, Checkbox

    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService
    from tldw_chatbook.UI.Screens.backup_restore_state import (
        CREATE_NEEDS_REVIEW,
        CREATE_STARTED,
    )

    service = RecoveryService(tmp_path / "control")
    app = _harness(service, config_paths=(tmp_path / "config.toml",))
    destination = tmp_path / "home.tldw-backup.zip"
    try:
        async with app.run_test(size=(100, 36)) as pilot:
            await pilot.click("#backup-open-create")
            screen = app.screen
            create = screen.query_one("#backup-create", Button)

            # Before any review.
            assert create.disabled
            assert _text(screen, "#backup-message") == CREATE_NEEDS_REVIEW

            def show(details, *, allow_partial=False):
                screen._show_preview(
                    screen._revision,
                    details,
                    (
                        (),
                        destination,
                        {"allow_partial": allow_partial, "encrypted": False},
                    ),
                )

            show(_review_details(complete=False))
            assert create.disabled
            assert "Partial" in _text(screen, "#backup-message")

            show(_review_details(sufficient=False))
            assert create.disabled
            assert _text(screen, "#backup-message").startswith("Not enough free space")

            show(_review_details(available=(False, "admission_timeout")))
            assert create.disabled
            assert _text(screen, "#backup-message").startswith(
                "Create backup is unavailable"
            )

            show(_review_details())
            assert not create.disabled
            assert _text(screen, "#backup-message").startswith("Review the displayed")

            # Any form change voids the review: Create disables and says why.
            box = screen.query_one("#backup-temporary", Checkbox)
            box.value = not box.value
            await pilot.pause()
            assert create.disabled
            assert _text(screen, "#backup-message") == CREATE_NEEDS_REVIEW

            # Review round 1: pressing Create voids the review too; through the
            # run and after it ends, the line says how Create comes back.
            show(_review_details())
            assert not create.disabled
            started = []
            service.start_backup = lambda *args, **kwargs: started.append(args) or "op-1"
            await pilot.click("#backup-create")
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert len(started) == 1
            assert create.disabled
            assert _text(screen, "#backup-message") == CREATE_STARTED

            # Other modes never carry it.
            await pilot.click("#backup-open-inspect")
            assert _text(screen, "#backup-message") == ""
    finally:
        service.close()



# --- review round 1 -------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0,
    reason="needs POSIX permissions that apply to this user",
)
async def test_an_archive_under_an_unreadable_folder_never_takes_the_app_down(
    tmp_path,
):
    """The pre-check raised PermissionError out of the button handler.

    That exited the whole app -- and the setup wizard under it. The archive
    goes on to the inspection, which owns that failure and reports it.
    """
    from textual.widgets import Input

    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService

    locked = tmp_path / "locked"
    locked.mkdir()
    service = RecoveryService(tmp_path / "control")
    app = _harness(service, config_paths=(), initial_mode="inspect")
    locked.chmod(0)
    try:
        async with app.run_test(size=(100, 36)) as pilot:
            screen = app.screen
            screen.query_one("#backup-source", Input).value = str(
                locked / "home.tldw-backup.zip"
            )
            await pilot.click("#backup-inspect")
            await pilot.pause()
            assert app.is_running
            assert app.screen is screen
            assert (
                service.current() is not None
                or _text(screen, "#backup-message") != ""
            )
    finally:
        locked.chmod(0o700)
        service.close()


def _shown_and_needed(screen, selector):
    """Rows the line shows, and rows its text needs at the current width."""
    from textual.widgets import Static

    line = screen.query_one(selector, Static)
    width = line.content_region.width
    needed = line.get_content_height(screen.size, screen.size, width)
    return line.content_region.height, needed


@pytest.mark.asyncio
async def test_the_new_messages_fit_their_line_at_the_narrowest_width(tmp_path):
    """Review round 1: at 54x22 the line shows 4 rows, and both clipped.

    The settings-file message lost its ``tldw-cli --config`` command and the
    Partial reason lost "press Review again". The line's max-height is what
    keeps the form usable at that size, so the copy has to fit it.
    """
    from textual.widgets import Input

    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService

    settings = tmp_path / "Downloads" / "a-rather-long-folder-name" / "config.toml"
    settings.parent.mkdir(parents=True)
    settings.write_text("[general]\n")
    service = RecoveryService(tmp_path / "control")
    app = _harness(service, config_paths=(tmp_path / "config.toml",))
    try:
        async with app.run_test(size=(54, 22)) as pilot:
            screen = app.screen
            await pilot.click("#backup-open-inspect")
            screen.query_one("#backup-source", Input).value = str(settings)
            await pilot.pause()
            screen._inspect()
            await pilot.pause()
            assert _text(screen, "#backup-message").startswith("That's a settings")
            shown, needed = _shown_and_needed(screen, "#backup-message")
            assert needed <= shown, (shown, needed)

            await pilot.click("#backup-open-create")
            screen._show_preview(
                screen._revision,
                _review_details(complete=False),
                ((), tmp_path / "b.tldw-backup.zip", {"allow_partial": False}),
            )
            await pilot.pause()
            assert "Review again" in _text(screen, "#backup-message")
            shown, needed = _shown_and_needed(screen, "#backup-message")
            assert needed <= shown, (shown, needed)

            # A short staging volume: a temporary folder's path can be wider
            # than the line, so the reason must not need it. Review rounds
            # 1-3: the test once used this Mac's real temporary folder, which
            # holds tmp_path, so a destination under tmp_path took the
            # "destination" branch instead, depending on TMPDIR. Both paths
            # are now siblings under tmp_path: neither holds the other on any
            # machine, so the staging branch is the one measured.
            staging = tmp_path / "staging-volume" / ("w" * 60) / "T"
            destination = tmp_path / "backup-volume" / "b.tldw-backup.zip"
            width = screen.query_one("#backup-message").content_region.width
            assert len(str(staging)) > width  # a reason naming it would not fit
            details = _review_details()
            details["capacity"] = _capacity(sufficient=False, path=str(staging))
            screen._show_preview(
                screen._revision,
                details,
                ((), destination, {"allow_partial": False}),
            )
            await pilot.pause()
            assert _text(screen, "#backup-message").startswith(
                "Not enough free space in the system temporary folder"
            )
            shown, needed = _shown_and_needed(screen, "#backup-message")
            assert needed <= shown, (shown, needed)
    finally:
        service.close()


@pytest.mark.asyncio
async def test_changing_the_archive_path_clears_the_previous_problem(tmp_path):
    """Review round 1: "not a folder" stayed above a field now holding a file."""
    from textual.widgets import Input

    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService

    service = RecoveryService(tmp_path / "control")
    app = _harness(service, config_paths=(), initial_mode="inspect")
    try:
        async with app.run_test(size=(100, 36)) as pilot:
            screen = app.screen
            field = screen.query_one("#backup-source", Input)
            field.value = str(tmp_path)
            await pilot.click("#backup-inspect")
            await pilot.pause()
            assert _text(screen, "#backup-message").startswith("Choose the archive file")
            field.value = str(tmp_path / "config.toml")
            await pilot.pause()
            assert _text(screen, "#backup-message") == ""
    finally:
        service.close()


@pytest.mark.asyncio
async def test_enter_in_the_archive_field_inspects_it(tmp_path):
    """Review round 1: setup focuses the field, so Enter is the next keystroke."""
    from textual.widgets import Input

    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService

    settings = tmp_path / "config.toml"
    settings.write_text("[general]\n")
    service = RecoveryService(tmp_path / "control")
    app = _harness(service, config_paths=(), initial_mode="inspect")
    try:
        async with app.run_test(size=(100, 36)) as pilot:
            screen = app.screen
            field = screen.query_one("#backup-source", Input)
            assert screen.focused is field
            field.value = str(settings)
            await pilot.press("enter")
            await pilot.pause()
            assert _text(screen, "#backup-message").startswith(
                "That's a settings file, not a backup archive."
            )
            assert service.current() is None
    finally:
        service.close()


@pytest.mark.asyncio
async def test_setup_entry_leads_with_inspect_and_its_title_follows_the_pane(tmp_path):
    """Review round 1: Create backup was still the first action from setup.

    And after switching to Create, the title still said "Restore from a
    backup" above the Create form.
    """
    from textual.widgets import Button

    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService

    service = RecoveryService(tmp_path / "control")
    app = _harness(service, config_paths=(), initial_mode="inspect")
    try:
        async with app.run_test(size=(100, 36)) as pilot:
            screen = app.screen
            first = screen.query_one("#backup-actions").query(Button).first()
            assert first.id == "backup-open-inspect"
            await pilot.click("#backup-open-create")
            assert _text(screen, "#backup-title") == "Backup & Restore"
            await pilot.click("#backup-open-inspect")
            assert _text(screen, "#backup-title") == "Restore from a backup"
    finally:
        service.close()


@pytest.mark.asyncio
async def test_the_ordinary_entry_keeps_create_first_and_its_title(tmp_path):
    """The paired control: Settings' entry is unchanged by the setup entry."""
    from textual.widgets import Button

    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService

    service = RecoveryService(tmp_path / "control")
    app = _harness(service, config_paths=())
    try:
        async with app.run_test(size=(100, 36)) as pilot:
            screen = app.screen
            first = screen.query_one("#backup-actions").query(Button).first()
            assert first.id == "backup-open-create"
            await pilot.click("#backup-open-inspect")
            assert _text(screen, "#backup-title") == "Backup & Restore"
    finally:
        service.close()


# --- review round 2 -------------------------------------------------------------


@pytest.mark.asyncio
async def test_adding_a_profile_or_a_folder_after_review_says_why_create_is_disabled(
    tmp_path,
):
    """Review round 2: both pickers void the review but kept the old line.

    "Add profile configuration…" and "Add external folder…" disable Create
    through the shared invalidation, and the line above it still read
    "Review the displayed coverage…" -- Create disabled with no reason shown.
    """
    from textual.widgets import Button

    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService
    from tldw_chatbook.UI.Screens.backup_restore_state import CREATE_NEEDS_REVIEW

    settings = tmp_path / "config.toml"
    settings.write_text("[general]\n")
    service = RecoveryService(tmp_path / "control")
    app = _harness(service, config_paths=(settings,))
    destination = Path("/Volumes/Backups/home.tldw-backup.zip")
    try:
        async with app.run_test(size=(100, 36)) as pilot:
            await pilot.click("#backup-open-create")
            screen = app.screen
            create = screen.query_one("#backup-create", Button)
            for pick, chosen in (
                (screen._profile_chosen, tmp_path / "other.toml"),
                (screen._external_chosen, tmp_path / "notes"),
            ):
                screen._show_preview(
                    screen._revision,
                    _review_details(),
                    ((), destination, {"allow_partial": False, "encrypted": False}),
                )
                assert not create.disabled
                pick(chosen)
                await pilot.pause()
                assert create.disabled, pick.__name__
                assert _text(screen, "#backup-message") == CREATE_NEEDS_REVIEW, (
                    pick.__name__
                )

            # Only the Create form carries it: a voided restore review keeps
            # the Inspect pane's own message.
            await pilot.click("#backup-open-inspect")
            screen.query_one("#backup-source").value = str(settings)
            await pilot.pause()  # the edit's own Changed clears the line first
            screen._inspect()
            await pilot.pause()
            shown = _text(screen, "#backup-message")
            assert shown.startswith("That's a settings file")
            screen._invalidate()
            await pilot.pause()
            assert _text(screen, "#backup-message") == shown
    finally:
        service.close()


def test_a_typed_path_is_home_expanded_without_raising(monkeypatch, tmp_path):
    """Review round 2: ``Path.expanduser()`` raises for an unknown ``~user``.

    On Python 3.12 that is RuntimeError("Could not determine home
    directory."), which no handler in the view catches, so a typo such as
    ``~mike/Downloads/x.tldw-backup.zip`` plus Enter exited the whole app.
    """
    from tldw_chatbook.UI.Screens.backup_restore_state import typed_path

    monkeypatch.setenv("HOME", str(tmp_path))
    assert typed_path("~/a.tldw-backup.zip") == tmp_path / "a.tldw-backup.zip"
    unknown = "~nosuchuser_g16r2/x.tldw-backup.zip"
    assert typed_path(unknown) == Path(unknown)
    assert not typed_path(unknown).is_absolute()
    assert typed_path("/abs/b.tldw-backup.zip") == Path("/abs/b.tldw-backup.zip")
    # The class, not just the two reviewed fields: the view has no other
    # spelling of home expansion left.
    source = (
        Path(__file__).resolve().parents[2]
        / "tldw_chatbook/UI/Screens/backup_restore_screen.py"
    ).read_text(encoding="utf-8")
    assert ".expanduser()" not in source


@pytest.mark.asyncio
async def test_a_typed_path_with_an_unknown_home_never_takes_the_app_down(tmp_path):
    """Review round 2: setup focuses the archive field and Enter inspects it.

    A ``~user`` typo plus Enter raised RuntimeError out of the handler and
    exited the app (and the setup wizard under it); Review in the Create form
    did the same, inside a ``try`` that caught only ValueError.
    """
    from textual.widgets import Input

    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService

    settings = tmp_path / "config.toml"
    settings.write_text("[general]\n")
    service = RecoveryService(tmp_path / "control")
    app = _harness(service, config_paths=(settings,), initial_mode="inspect")
    try:
        async with app.run_test(size=(100, 36)) as pilot:
            screen = app.screen
            field = screen.query_one("#backup-source", Input)
            assert screen.focused is field
            field.value = "~nosuchuser_g16r2/x.tldw-backup.zip"
            await pilot.press("enter")
            await pilot.pause()
            assert app.is_running and app.screen is screen
            assert _text(screen, "#backup-message") == "Choose a full archive path."
            assert service.current() is None

            await pilot.click("#backup-open-create")
            screen.query_one("#backup-destination", Input).value = (
                "~nosuchuser_g16r2/b.tldw-backup.zip"
            )
            await pilot.click("#backup-review")
            await pilot.pause()
            assert app.is_running and app.screen is screen
            assert _text(screen, "#backup-message").startswith(
                "Choose a full output path"
            )
    finally:
        service.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["approved", "refused_lease"])
async def test_restored_profiles_settings_review_approves_config_alone(
    tmp_path, monkeypatch, outcome
):
    """TASK-40711: while the current profile's `config` awaits review,
    Restored profiles names what stays off, says approval covers every profile
    that recovery restored, and offers Approve settings. The button approves
    the shown generation's `config` through the service, then the review goes
    and `runtime.sync_state` is still listed as pending.

    ``refused_lease``: the real ``approve_config`` meets a refused storage
    lease. The message names the service's issue code, not a profile change,
    and the review stays.

    The service's current-profile summary is a stand-in here; the real
    approval is pinned against an actual activation binding in
    Tests/Architecture/test_backup_owner_inventory.py.
    """
    import asyncio
    from types import MappingProxyType

    from textual.widgets import Button

    from tldw_chatbook.Backup_Recovery import bootstrap, storage_admission
    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService

    pending = ["config", "runtime.sync_state"]
    approved = []

    def current_requirements():
        return MappingProxyType(
            {
                "config": str(tmp_path / "config.toml"),
                "operation_id": "restore",
                "generation": "generation-1",
                "required_owners": ("config", "runtime.sync_state"),
                "pending_owners": tuple(pending),
                "requirements_checked": True,
                "needs_setup": bool(pending),
                "status": "requirements_checked",
            }
        )

    def approve_config(generation):
        approved.append(generation)
        pending.remove("config")

    def refused(*args, **kwargs):
        raise bootstrap.RecoveryRequired("storage_admission_unavailable")

    service = RecoveryService(tmp_path / "control")
    monkeypatch.setattr(service, "current_requirements", current_requirements)
    monkeypatch.setattr(service, "profiles", lambda: ())
    if outcome == "approved":
        monkeypatch.setattr(service, "approve_config", approve_config)
    else:
        monkeypatch.setattr(storage_admission, "acquire_storage", refused)
    app = _harness(service)
    try:
        async with app.run_test(size=(100, 36)) as pilot:
            screen = app.screen
            await pilot.click("#backup-open-profiles")
            async with asyncio.timeout(10):
                while not screen.query("#backup-current-requirements"):
                    await pilot.pause(0.02)
            assert screen.query("#backup-config-review"), "no settings review"
            review = _text(screen, "#backup-config-review")
            assert review.startswith("Settings review")
            assert (
                "model-catalog auto-refresh and workspace change tracking stay off"
                in review
            )
            assert "covers every profile this recovery restored" in review
            assert "It does not resume server sync." in review
            previous_summary = screen.query_one("#backup-current-requirements")
            button = screen.query_one("#backup-approve-config", Button)
            assert str(button.label) == "Approve settings"
            button.press()
            async with asyncio.timeout(10):
                while not _text(screen, "#backup-message"):
                    await pilot.pause(0.02)
            message = _text(screen, "#backup-message")
            if outcome == "refused_lease":
                code = service.issue_code(
                    bootstrap.RecoveryRequired("storage_admission_unavailable")
                )
                assert message == (
                    "Settings review unavailable: "
                    f"{service.issue_message(code)} ({code})"
                )
                assert "profile changed" not in message
                assert pending == ["config", "runtime.sync_state"]
                return
            async with asyncio.timeout(10):
                # Child removal is incremental; wait for the new list publication.
                while (
                    screen.query("#backup-config-review")
                    or screen.query("#backup-approve-config")
                    or not screen.query("#backup-current-requirements")
                    or screen.query_one("#backup-current-requirements")
                    is previous_summary
                ):
                    await pilot.pause(0.02)
            assert approved == ["generation-1"]
            assert not screen.query("#backup-approve-config")
            summary = _text(screen, "#backup-current-requirements")
            # TASK-41302: named through owner_label, not the owner id.
            assert "• Server sync state" in summary and "• Profile settings" not in summary
            assert "Server sync stays off." in message
    finally:
        service.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["approved", "counts_changed"])
async def test_restored_profiles_sync_identity_review_shows_counts_then_approves(
    tmp_path, monkeypatch, outcome
):
    """TASK-40139 AC#9 (owner, 2026-11-13: Backup & Restore ▸ Restored
    profiles): beside the settings review, the sync-identity review shows what
    it clears, counted, before the user confirms; confirming passes exactly the
    counts shown. ``counts_changed``: the service refuses and the review stays.

    The service methods are stand-ins; the real clear-then-approve step is
    pinned in Tests/Backup_Recovery/test_activation_network_sync.py.
    """
    import asyncio
    from types import MappingProxyType

    from textual.widgets import Button

    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService

    pending = ["runtime.sync_state"]
    shown_counts = {
        "device_ids": 1,
        "datasets": 1,
        "pull_cursors": 2,
        "remote_heads": 3,
        "personal_context_links": 1,
        "pending_outbox": 4,
        "prepare_results": 1,
    }
    confirmed = []

    def current_requirements():
        return MappingProxyType(
            {
                "config": str(tmp_path / "config.toml"),
                "operation_id": "restore",
                "generation": "generation-1",
                "required_owners": ("config", "runtime.sync_state"),
                "pending_owners": tuple(pending),
                "requirements_checked": True,
                "needs_setup": bool(pending),
                "status": "requirements_checked",
            }
        )

    def approve_sync_identity(shown):
        confirmed.append(shown)
        if outcome == "counts_changed":
            raise ValueError("sync_identity_counts_changed")
        pending.clear()

    service = RecoveryService(tmp_path / "control")
    monkeypatch.setattr(service, "current_requirements", current_requirements)
    monkeypatch.setattr(
        service,
        "sync_identity_review",
        lambda: dict(shown_counts) if pending else None,
    )
    monkeypatch.setattr(service, "approve_sync_identity", approve_sync_identity)
    monkeypatch.setattr(service, "profiles", lambda: ())
    app = _harness(service)
    try:
        async with app.run_test(size=(100, 48)) as pilot:
            screen = app.screen
            await pilot.click("#backup-open-profiles")
            async with asyncio.timeout(10):
                while not screen.query("#backup-current-requirements"):
                    await pilot.pause(0.02)
            assert screen.query("#backup-sync-identity-review"), "no sync review"
            review = _text(screen, "#backup-sync-identity-review")
            assert review.startswith("Sync identity review")
            assert (
                "Settings > Overview > Advanced / Diagnostics, choose Switch Source / "
                "Server, then Activate Server with the same server" in review
            )
            assert "registers this device as a new one" in review
            for line in (
                "• Device ids: 1",
                "• Dataset bindings and cursors: 1",
                "• Pull cursors: 2",
                "• Remote heads: 3",
                "• Personal Context links: 1",
                "• Unsent changes: 4",
                "• Saved Prepare results: 1",
            ):
                assert line in review, line
            button = screen.query_one("#backup-approve-sync-identity", Button)
            assert str(button.label) == "Clear sync identity and approve sync"
            button.press()
            async with asyncio.timeout(10):
                while not _text(screen, "#backup-message"):
                    await pilot.pause(0.02)
            assert confirmed == [shown_counts]
            message = _text(screen, "#backup-message")
            if outcome == "counts_changed":
                code = service.issue_code(ValueError("sync_identity_counts_changed"))
                assert code == "sync_identity_counts_changed"
                assert message == (
                    "Sync identity review unavailable: "
                    f"{service.issue_message(code)} ({code})"
                )
                async with asyncio.timeout(10):
                    while not screen.query("#backup-sync-identity-review"):
                        await pilot.pause(0.02)
                return
            assert (
                "Settings > Overview > Advanced / Diagnostics, choose Switch Source / "
                "Server, then Activate Server with the same server" in message
            )
            async with asyncio.timeout(10):
                while screen.query("#backup-sync-identity-review"):
                    await pilot.pause(0.02)
            assert not screen.query("#backup-approve-sync-identity")
    finally:
        service.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("where", ["list", "approve"])
async def test_an_unreadable_sync_state_never_crashes_restored_profiles(
    tmp_path, monkeypatch, where
):
    """TASK-40139 (review r14pccB): a SQLite error while the review is read or
    confirmed becomes ``sync_identity_unavailable``, shown by name; the screen
    keeps running and an unreadable review says so instead of vanishing."""
    import asyncio
    import sqlite3
    from types import MappingProxyType

    from textual.widgets import Button

    import tldw_chatbook.Sync_Interop.recovery as sync_recovery
    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService

    def current_requirements():
        return MappingProxyType(
            {
                "config": str(tmp_path / "config.toml"),
                "operation_id": "restore",
                "generation": "generation-1",
                "required_owners": ("config", "runtime.sync_state"),
                "pending_owners": ("runtime.sync_state",),
                "requirements_checked": True,
                "needs_setup": True,
                "status": "requirements_checked",
            }
        )

    def locked(*_args, **_kwargs):
        raise sqlite3.OperationalError("database is locked")

    service = RecoveryService(tmp_path / "control")
    monkeypatch.setattr(service, "current_requirements", current_requirements)
    monkeypatch.setattr(service, "profiles", lambda: ())
    monkeypatch.setattr(
        RecoveryService, "_sync_state_path", staticmethod(lambda: tmp_path / "s.db")
    )
    if where == "list":
        monkeypatch.setattr(sync_recovery, "sync_identity_review", locked)
    else:
        monkeypatch.setattr(
            sync_recovery, "sync_identity_review", lambda _path: {"device_ids": 1}
        )
        monkeypatch.setattr(sync_recovery, "approve_sync_identity", locked)
    message = service.issue_message("sync_identity_unavailable")
    app = _harness(service)
    try:
        async with app.run_test(size=(100, 48)) as pilot:
            screen = app.screen
            await pilot.click("#backup-open-profiles")
            async with asyncio.timeout(10):
                while not screen.query("#backup-sync-identity-review"):
                    await pilot.pause(0.02)
            review = _text(screen, "#backup-sync-identity-review")
            if where == "list":
                assert review.startswith("Sync identity review unavailable: ")
                assert message in review and "(sync_identity_unavailable)" in review
                assert not screen.query("#backup-approve-sync-identity")
            else:
                screen.query_one("#backup-approve-sync-identity", Button).press()
                async with asyncio.timeout(10):
                    while not _text(screen, "#backup-message"):
                        await pilot.pause(0.02)
                assert _text(screen, "#backup-message") == (
                    f"Sync identity review unavailable: {message} "
                    "(sync_identity_unavailable)"
                )
            assert app.is_running and app.return_code is None
    finally:
        service.close()



def _refuse_a_later_rollback(screen):
    screen._show_mode("copies")
    screen._rollback_copy_id = "copy"
    code = "credential_format_unreadable"
    screen._rollback_ready(screen._revision, "copy", None, code, (code,))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "start, area, group",
    [
        (lambda s: s.query_one("#backup-open-copies").press(), "list", "backup-list"),
        (lambda s: s.query_one("#backup-open-profiles").press(), "list", "backup-list"),
        (
            _refuse_a_later_rollback,
            "later-credential-review",
            "later-credential-review",
        ),
    ],
    ids=["recovery-copies", "restored-profiles", "later-rollback-credentials"],
)
async def test_leaving_while_a_list_is_filled_never_takes_the_app_down(
    tmp_path, start, area, group
):
    """TASK-49467: a leaving screen loses its widgets one by one while it still
    says mounted and attached, so the update found no title and its NoMatches
    ended the app. Holding the footer's exit keeps the screen in that state."""
    import asyncio

    from textual.widgets import Footer
    from textual.worker import WorkerState

    from Tests.UI.removal_window import hold_exit, until
    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService

    service = RecoveryService(tmp_path / "control")
    app = _harness(service)
    hold = asyncio.Event()
    try:
        async with app.run_test(size=(100, 36)):
            screen = app.screen
            container = screen.query_one("#backup-" + area)
            clear = container.remove_children

            async def clear_while_the_user_leaves():
                await clear()
                hold_exit(screen.query_one(Footer), hold)
                app.pop_screen()
                await until(lambda: not screen.query("#backup-dependent *"), timeout=10)

            container.remove_children = clear_while_the_user_leaves
            try:
                start(screen)
                await until(lambda: any(w.group == group for w in app.workers))
                (worker,) = [w for w in app.workers if w.group == group]
                await until(lambda: worker.is_finished, timeout=20)
            finally:
                hold.set()
            assert worker.state is WorkerState.SUCCESS, repr(worker.error)
            await until(lambda: not screen.is_attached, timeout=10)
            assert app.is_running
    finally:
        service.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "missing, start",
    [
        ("#backup-list-title", lambda s: s.query_one("#backup-open-copies").press()),
        (
            "#backup-credential-review",
            lambda s: s.run_worker(s._show_credential_review(("credential_x",))),
        ),
    ],
    ids=["list", "credential-review"],
)
async def test_a_missing_widget_on_an_open_screen_still_raises(
    tmp_path, missing, start
):
    """TASK-49467: only a leaving screen drops the error. Here it is a bug."""
    from textual.worker import WorkerFailed

    from Tests.UI.removal_window import until
    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService

    service = RecoveryService(tmp_path / "control")
    app = _harness(service)
    try:
        with pytest.raises(WorkerFailed, match=missing):
            async with app.run_test(size=(100, 36)):
                await app.screen.query_one(missing).remove()
                start(app.screen)
                await until(lambda: not app.is_running, "no error", timeout=20)
    finally:
        service.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kind, seen, quitting",
    [
        ("backup", "_review_codes_seen", False),
        ("restore", "_restore_review_codes_seen", False),
        ("later_rollback", "_later_review_codes_seen", False),
        ("later_rollback", "_later_review_codes_seen", True),
    ],
    ids=["backup", "restore", "later-rollback", "quitting"],
)
async def test_a_late_credential_review_never_takes_the_app_down(
    tmp_path, monkeypatch, kind, seen, quitting
):
    """TASK-49467: a status update that reaches a closing screen can still start
    a credential review. That runs in a worker of its own, so ``_deliver`` never
    sees its error."""
    import asyncio

    from Tests.UI.removal_window import hold_exit, until
    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService

    codes = ("credential_format_unreadable",)
    status = {
        "kind": kind,
        "operation_id": "operation",
        "state": "failed",
        "phase": "review",
        "result": {},
        "issues": (),
        "review_issues": codes,
    }
    service = RecoveryService(tmp_path / "control")
    app = _harness(service)
    hold = asyncio.Event()
    try:
        async with app.run_test(size=(100, 36)):
            screen = app.screen
            screen._show_mode("copies")
            screen._requested_backup_operation = "operation"
            screen._requested_restore_operation = "operation"
            screen._requested_rollback_operation = "operation"
            screen._rollback_selection = screen._later_selection()
            try:
                if quitting:
                    monkeypatch.setattr(service, "current", lambda: status)
                    screen._refresh_status()
                    app.exit()
                else:
                    # This form stays: the update reads the later selection there.
                    hold_exit(screen.query_one("#backup-later-form"), hold)
                    app.pop_screen()
                    await until(lambda: not screen.query("#backup-create"), timeout=10)
                    monkeypatch.setattr(service, "current", lambda: status)
                    await asyncio.to_thread(
                        screen._deliver, app, screen._refresh_status
                    )
                assert getattr(screen, seen) == codes, "no review was started"
                await until(
                    lambda: not any("credential-review" in w.group for w in app.workers)
                )
            finally:
                hold.set()
        assert not app.return_code
    finally:
        service.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("installed", [True, False])
async def test_restore_retention_review_says_when_the_restore_installs_the_key(
    tmp_path, installed
):
    """TASK-41124: a replace restore retains a Personal Context key it then
    installs itself (TASK-40135), so when that is the only retained credential
    the retention review does not ask for manual recovery. Any other retained
    credential keeps the manual-recovery copy. ``start_restore`` records the
    case in the review's result (pinned for real in the Personal Context
    restore end-to-end test, Tests/Backup_Recovery/test_restore_data_groups.py).
    """
    import asyncio

    from textual.widgets import Checkbox, Select

    from tldw_chatbook.Backup_Recovery.capture import CaptureReviewRequired
    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService

    retention = "credential_isolated_retention_required"
    service = RecoveryService(tmp_path / "control")

    def refused(operation, cancel):
        if installed:
            service._update(
                operation, result={"personal_context_keys_installed": True}
            )
        raise CaptureReviewRequired((retention,))

    app = _harness(service)
    try:
        async with app.run_test(size=(110, 40)) as pilot:
            screen = app.screen
            screen._show_mode("inspect")
            screen._inspection_id = "fixture-inspection"
            screen._inspection_summary = {"destination_slots": (), "profile_ids": ()}
            screen.query_one("#backup-restore-mode", Select).value = "replace"
            screen.query_one("#backup-restore-form").display = True
            await pilot.pause()
            operation = service._start("restore", refused)
            screen._requested_restore_operation = operation
            await asyncio.to_thread(service.wait, operation, timeout=10)
            screen._refresh_status()
            area = screen.query_one("#backup-restore-credential-review")
            async with asyncio.timeout(10):
                while not area.query(Checkbox):
                    await pilot.pause(0.02)
            copy = _text(area, "Static")
            box = area.query_one(Checkbox)
            assert box.name == retention
            if installed:
                assert "manual" not in copy and "manual" not in str(box.label)
                assert "installs Personal Context's key" in copy
                assert "encrypted archive" in copy
                assert str(box.label) == "Accept encrypted retention"
            else:
                assert copy.startswith(
                    "Some incoming credentials need manual recovery"
                ), copy
                assert str(box.label) == "Accept encrypted manual retention"
    finally:
        await asyncio.to_thread(service.close)


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["approved", "changed"])
async def test_restored_profiles_speech_review_approves_voices_alone(
    tmp_path, monkeypatch, outcome
):
    """TASK-41119: while the current generation's speech owners await review,
    Restored profiles says speech start-up stays off, names the two other
    reviews speech needs, and offers Approve voices. The button approves the
    shown generation through ``approve_speech``; then the review goes and the
    settings review stays. ``changed``: a stale generation is refused and the
    review stays. The real approval is pinned against an actual activation
    binding in Tests/Architecture/test_backup_owner_inventory.py.
    """
    import asyncio
    from types import MappingProxyType

    from textual.widgets import Button

    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService

    pending = ["config", "tts.profile_store", "tts.voices"]
    approved = []

    def current_requirements():
        return MappingProxyType(
            {
                "config": str(tmp_path / "config.toml"),
                "operation_id": "restore",
                "generation": "generation-1",
                "required_owners": ("config", "tts.profile_store", "tts.voices"),
                "pending_owners": tuple(pending),
                "requirements_checked": True,
                "needs_setup": bool(pending),
                "status": "requirements_checked",
            }
        )

    def approve_speech(generation):
        if outcome == "changed":
            raise ValueError("speech_review_changed")
        approved.append(generation)
        pending.remove("tts.profile_store")
        pending.remove("tts.voices")

    service = RecoveryService(tmp_path / "control")
    monkeypatch.setattr(service, "current_requirements", current_requirements)
    monkeypatch.setattr(service, "profiles", lambda: ())
    monkeypatch.setattr(service, "approve_speech", approve_speech)
    app = _harness(service)
    try:
        async with app.run_test(size=(100, 36)) as pilot:
            screen = app.screen
            await pilot.click("#backup-open-profiles")
            async with asyncio.timeout(10):
                while not screen.query("#backup-current-requirements"):
                    await pilot.pause(0.02)
            assert screen.query("#backup-speech-review"), "no speech review"
            review = _text(screen, "#backup-speech-review")
            assert review.startswith("Speech review")
            assert "speech start-up stays off" in review
            assert "covers every profile this recovery restored" in review
            assert "Approve settings" in review and "Approve model files" in review
            assert "Review local model" not in review  # TASK-41301
            button = screen.query_one("#backup-approve-speech", Button)
            assert str(button.label) == "Approve voices"
            button.press()
            async with asyncio.timeout(10):
                while not _text(screen, "#backup-message"):
                    await pilot.pause(0.02)
            message = _text(screen, "#backup-message")
            if outcome == "changed":
                assert message == (
                    "Speech review unavailable: the current profile changed. "
                    "Review it again."
                )
                assert pending == ["config", "tts.profile_store", "tts.voices"]
                # Review r15br-rev1: the refreshed list offers the review again.
                async with asyncio.timeout(10):
                    while not (
                        screen.query("#backup-speech-review")
                        and screen.query("#backup-approve-speech")
                        and not screen.query_one(
                            "#backup-approve-speech", Button
                        ).disabled
                    ):
                        await pilot.pause(0.02)
                return
            # The refreshed list: speech review gone, settings review still there.
            async with asyncio.timeout(10):
                while screen.query(
                    "#backup-speech-review, #backup-approve-speech"
                ) or not screen.query("#backup-config-review"):
                    await pilot.pause(0.02)
            assert approved == ["generation-1"]
            assert message.startswith("Voices approved.")
    finally:
        service.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["approved", "changed"])
async def test_restored_profiles_model_files_review_approves_models_alone(
    tmp_path, monkeypatch, outcome
):
    """TASK-41301 (owner, 2026-11-16: "Separate model-files review"): while
    `models.artifacts` awaits review, Restored profiles says what stays off and
    offers Approve model files, which approves the shown generation through
    ``approve_models``; then that review goes and the speech review stays.
    ``changed``: a stale generation is refused and the review comes back. The
    real approval is pinned against an actual binding in
    Tests/Architecture/test_backup_owner_inventory.py.
    """
    import asyncio
    from types import MappingProxyType

    from textual.widgets import Button

    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService

    pending = ["models.artifacts", "tts.profile_store", "tts.voices"]
    approved = []

    def current_requirements():
        return MappingProxyType(
            {
                "config": str(tmp_path / "config.toml"),
                "operation_id": "restore",
                "generation": "generation-1",
                "required_owners": tuple(pending),
                "pending_owners": tuple(pending),
                "requirements_checked": True,
                "needs_setup": bool(pending),
                "status": "requirements_checked",
            }
        )

    def approve_models(generation):
        if outcome == "changed":
            raise ValueError("models_review_changed")
        approved.append(generation)
        pending.remove("models.artifacts")

    service = RecoveryService(tmp_path / "control")
    monkeypatch.setattr(service, "current_requirements", current_requirements)
    monkeypatch.setattr(service, "profiles", lambda: ())
    monkeypatch.setattr(service, "approve_models", approve_models)
    app = _harness(service)
    try:
        async with app.run_test(size=(100, 36)) as pilot:
            screen = app.screen
            await pilot.click("#backup-open-profiles")
            async with asyncio.timeout(10):
                while not screen.query("#backup-current-requirements"):
                    await pilot.pause(0.02)
            assert screen.query("#backup-models-review"), "no model files review"
            review = _text(screen, "#backup-models-review")
            assert review.startswith("Model files review")
            assert "speech start-up" in review and "stay off" in review
            assert "covers every profile this recovery restored" in review
            button = screen.query_one("#backup-approve-models", Button)
            assert str(button.label) == "Approve model files"
            button.press()
            async with asyncio.timeout(10):
                while not _text(screen, "#backup-message"):
                    await pilot.pause(0.02)
            message = _text(screen, "#backup-message")
            if outcome == "changed":
                assert message == (
                    "Model files review unavailable: the current profile changed. "
                    "Review it again."
                )
                assert pending == ["models.artifacts", "tts.profile_store", "tts.voices"]
                async with asyncio.timeout(10):
                    while not (
                        screen.query("#backup-models-review")
                        and screen.query("#backup-approve-models")
                        and not screen.query_one(
                            "#backup-approve-models", Button
                        ).disabled
                    ):
                        await pilot.pause(0.02)
                return
            async with asyncio.timeout(10):
                while screen.query(
                    "#backup-models-review, #backup-approve-models"
                ) or not screen.query("#backup-speech-review"):
                    await pilot.pause(0.02)
            assert approved == ["generation-1"]
            assert message.startswith("Model files approved.")
    finally:
        service.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status, coverage, shown",
    [
        (
            "verified",
            (
                (
                    "profile:new:db.chachanotes.primary",
                    "profile:old:db.chachanotes.primary",
                ),
                (
                    "profile:new:db.chachanotes.primary:sqlite-wal",
                    "profile:old:db.chachanotes.primary",
                ),
                ("profile:new:skills", "profile:old:skills"),
                ("profile:new:skills:1", "profile:old:skills:1"),
                # The first id can be the restored backup's; the copy holds the second.
                ("profile:new:quiz.local", "profile:old:skills:2"),
                ("profile:new:skills:3", "profile:old:owner.of.a.newer.version"),
                ("profile:new:skills:4", "id-without-an-owner"),
            ),
            "Notes and chats, Other saved data, Skills",
        ),
        ("verified", (), "unknown until you inspect this copy"),
        ("recovery_required", (), "unknown"),
    ],
    ids=["several-items-of-each-kind", "still-locked", "cannot-be-inspected"],
)
async def test_recovery_copies_name_the_kinds_of_data_each_copy_covers(
    tmp_path, monkeypatch, status, coverage, shown
):
    """TASK-49310: one name per kind of saved data, never the internal ids. A
    copy whose contents are not known yet must not read as covering nothing."""
    import asyncio

    from textual.widgets import Static

    from tldw_chatbook.Backup_Recovery.recovery_copies import RecoveryCopy
    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService

    copy = RecoveryCopy("replace-1", tmp_path / "copy.age", 10, coverage, status, False)
    service = RecoveryService(tmp_path / "control")
    monkeypatch.setattr(service, "recovery_copies", lambda: (copy,))
    app = _harness(service)
    try:
        async with app.run_test(size=(100, 36)) as pilot:
            await pilot.click("#backup-open-copies")
            async with asyncio.timeout(10):
                while not app.screen.query(".backup-inspect-copy"):
                    await pilot.pause(0.02)
            texts = [
                str(widget.render())
                for widget in app.screen.query("#backup-list Static").results(Static)
            ]
            assert (
                f"replace-1\n{status} · 10 bytes\n{copy.path}\nCoverage: {shown}"
                in texts
            )
    finally:
        service.close()


@pytest.mark.asyncio
async def test_restored_profiles_needs_setup_names_owners_by_their_labels(
    tmp_path, monkeypatch
):
    """TASK-41302: Current profile and each restored profile list pending
    owners under Needs setup by the names every other review uses
    (`owner_label`, TASK-41111), not by internal ids such as `tts / voices`."""
    import asyncio
    from types import MappingProxyType

    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService

    def requirements(pending):
        return {
            "generation": "generation-1",
            "required_owners": pending,
            "pending_owners": pending,
            "requirements_checked": True,
            "needs_setup": True,
        }

    service = RecoveryService(tmp_path / "control")
    monkeypatch.setattr(
        service,
        "current_requirements",
        lambda: MappingProxyType(
            {
                "config": str(tmp_path / "config.toml"),
                "operation_id": "restore",
                "status": "requirements_checked",
                **requirements(("models.artifacts", "tts.voices")),
            }
        ),
    )
    monkeypatch.setattr(
        service,
        "profiles",
        lambda: (
            MappingProxyType(
                {
                    "profile_id": "restored-1",
                    "config": str(tmp_path / "restored" / "config.toml"),
                    "data": str(tmp_path / "restored" / "data"),
                    "status": "restoration_validated",
                    **requirements(("ui.themes",)),
                }
            ),
        ),
    )
    app = _harness(service)
    try:
        async with app.run_test(size=(100, 36)) as pilot:
            screen = app.screen
            await pilot.click("#backup-open-profiles")
            async with asyncio.timeout(10):
                while not screen.query(".backup-open-profile"):
                    await pilot.pause(0.02)
            current = _text(screen, "#backup-current-requirements")
            assert "• Model files\n• Saved voices" in current, current
            text = "\n".join(
                str(widget.render()) for widget in screen.query("#backup-list Static")
            )
            assert "• Themes" in text, text
            assert " / " not in current and "• ui" not in text
    finally:
        service.close()


@pytest.mark.asyncio
async def test_restored_subscriptions_have_separate_generation_review(tmp_path, monkeypatch):
    import asyncio
    from textual.widgets import Button
    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService

    pending = ["db.subscriptions", "config"]
    service = RecoveryService(tmp_path / "control")
    monkeypatch.setattr(service, "profiles", lambda: ())
    monkeypatch.setattr(
        service,
        "current_requirements",
        lambda: dict(
            config="profile",
            operation_id="restore",
            generation="reviewed",
            required_owners=("db.subscriptions", "config"),
            pending_owners=tuple(pending),
            requirements_checked=True,
            needs_setup=True,
            status="requirements_checked",
        ),
    )

    def approve(generation):
        assert generation == "reviewed"
        pending.remove("db.subscriptions")

    monkeypatch.setattr(service, "approve_subscriptions", approve)
    app = _harness(service)
    try:
        async with app.run_test(size=(100, 36)) as pilot:
            await pilot.click("#backup-open-profiles")
            async with asyncio.timeout(10):
                while not app.screen.query("#backup-approve-subscriptions"):
                    await pilot.pause(0.02)
                assert "paid" in _text(app.screen, "#backup-subscriptions-review")
                app.screen.query_one("#backup-approve-subscriptions", Button).press()
                while app.screen.query("#backup-approve-subscriptions"):
                    await pilot.pause(0.02)
            assert pending == ["config"]
    finally:
        service.close()
