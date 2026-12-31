"""Regression tests for Tier 4 · Workflow #15 (Secrets Encryption, Backup & Disaster Recovery).

Covers:
- WF15-01: EncryptionSetupDialog layout at 120x40 and 80x24 (no clipping / blank
  boxes) and Escape binding dismissal.
- WF15-02: PasswordDialog pinned footer buttons inside viewport at 80x24 across
  setup, change, and unlock modes (even with validation errors) + Esc hint.
- WF15-05: PasswordDialog unlock mode does NOT reject legacy/short passphrases
  with an 8-character client-side guard (setup and change still enforce >= 8).
- WF15-03 & WF15-04: BackupRestoreScreen minimum 8-char password enforcement on
  create/rollback/safety-copy passwords, Show passwords toggle without
  invalidating review or forgetting credential reviews, collapsed transient /
  control exclusions in #backup-coverage, live elapsed seconds in #backup-status,
  honest in-progress #backup-message, non-duplicated Palette Menu in Footer, and
  compact #backup-actions at height <= 26 for generous #backup-body space at 80x24.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest
from textual.app import App
from textual.containers import Container, VerticalScroll
from textual.widgets import Button, Checkbox, Footer, Input, Static

from tldw_chatbook.Widgets.password_dialog import (
    COMMENT_LOSS_WARNING,
    EncryptionSetupDialog,
    PasswordDialog,
)
from tldw_chatbook.Widgets.state_checkbox import StateCheckbox


@pytest.fixture(autouse=True)
def _disable_model_catalog_refresh():
    """Screen-level harnesses do not boot startup catalog refresh."""


# ---------------------------------------------------------------------------
# WF15-01: EncryptionSetupDialog clipping, blank boxes, Escape binding
# ---------------------------------------------------------------------------


class _EncryptionSetupHost(App):
    def __init__(self, providers: list[str]) -> None:
        super().__init__()
        self._providers = providers
        self.result: object = "UNSET"

    def on_mount(self) -> None:
        self.push_screen(
            EncryptionSetupDialog(detected_providers=self._providers),
            self._record,
        )

    def _record(self, value: object) -> None:
        self.result = value


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(120, 40), (80, 24)], ids=["120x40", "80x24"])
async def test_wf15_01_encryption_setup_dialog_layout_and_escape(size) -> None:
    providers = ["openai", "anthropic", "mistral"]
    app = _EncryptionSetupHost(providers)
    async with app.run_test(size=size) as pilot:
        await pilot.pause(0.1)
        dialog = app.screen
        assert isinstance(dialog, EncryptionSetupDialog)

        # Scroll wrapper exists and does not steal focus.
        body = dialog.query_one(VerticalScroll)
        assert body.can_focus is False

        # Info & warning sections render with non-zero height and full text.
        info = dialog.query_one(".info-section")
        warning = dialog.query_one(".warning-section")
        assert info.region.height >= 4, info.region
        assert warning.region.height >= 4, warning.region

        rendered = "\n".join(str(s.render()) for s in dialog.query(Static))
        for provider in providers:
            assert f"• {provider}" in rendered
        assert COMMENT_LOSS_WARNING in rendered

        # Buttons stay pinned inside container and inside viewport with zero overlap.
        container = dialog.query_one(Container)
        vw, vh = size
        assert container.region.bottom <= vh, (container.region, vh)
        for btn_id in ("#cancel-button", "#proceed-button"):
            btn = dialog.query_one(btn_id, Button)
            assert btn.region.height >= 1, (btn_id, btn.region)
            assert btn.region.bottom <= vh, (btn_id, btn.region, vh)
            assert btn.region.bottom <= container.content_region.bottom, (
                btn_id,
                btn.region,
                container.content_region,
            )
            assert not body.region.overlaps(btn.region), (body.region, btn.region)

        # Pressing Escape dismisses with False (exact Cancel-button path).
        await pilot.press("escape")
        await pilot.pause(0.1)
        assert not isinstance(app.screen, EncryptionSetupDialog)
        assert app.result is False


# ---------------------------------------------------------------------------
# WF15-02 & WF15-05: PasswordDialog 80x24 pinned buttons & unlock short guard
# ---------------------------------------------------------------------------


class _PasswordHost(App):
    def __init__(self, mode: str) -> None:
        super().__init__()
        self._mode = mode
        self.result: object = "UNSET"

    def on_mount(self) -> None:
        self.push_screen(PasswordDialog(mode=self._mode), self._record)

    def _record(self, value: object) -> None:
        self.result = value


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["setup", "change", "unlock"])
async def test_wf15_02_password_dialog_buttons_visible_at_80x24_with_error(mode) -> None:
    app = _PasswordHost(mode)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause(0.1)
        dialog = app.screen
        assert isinstance(dialog, PasswordDialog)

        # Subtle Esc hint is present.
        hint_texts = [str(s.render()) for s in dialog.query(".dialog-hint")]
        assert any("Esc" in text for text in hint_texts)

        # Trigger a validation error (empty submit fails in all modes).
        dialog.query_one("#submit-button", Button).press()
        await pilot.pause(0.1)
        assert dialog.query_one("#error-message", Static).has_class("visible")

        container = dialog.query_one(Container)
        body = dialog.query_one(VerticalScroll)
        assert container.region.bottom <= 24, container.region
        for btn_id in ("#cancel-button", "#submit-button"):
            btn = dialog.query_one(btn_id, Button)
            assert btn.region.height >= 1, (mode, btn_id, btn.region)
            assert btn.region.bottom <= 24, (mode, btn_id, btn.region)
            assert btn.region.bottom <= container.content_region.bottom, (
                mode,
                btn_id,
                btn.region,
                container.content_region,
            )
            assert not body.region.overlaps(btn.region), (
                mode,
                body.region,
                btn.region,
            )


@pytest.mark.asyncio
async def test_wf15_05_unlock_mode_allows_short_legacy_passphrase() -> None:
    app = _PasswordHost("unlock")
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause(0.1)
        dialog = app.screen
        assert isinstance(dialog, PasswordDialog)
        pwd = dialog.query_one("#password-input", Input)
        assert pwd.validators == []
        pwd.value = "short"
        dialog.query_one("#submit-button", Button).press()
        await pilot.pause(0.1)
        assert not isinstance(app.screen, PasswordDialog)
        assert app.result == "short"


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["setup", "change"])
async def test_wf15_05_setup_and_change_still_enforce_8_char_minimum(mode) -> None:
    app = _PasswordHost(mode)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause(0.1)
        dialog = app.screen
        assert isinstance(dialog, PasswordDialog)
        if mode == "change":
            dialog.query_one("#current-password-input", Input).value = "old-pass"
        dialog.query_one("#password-input", Input).value = "short"
        dialog.query_one("#confirm-input", Input).value = "short"
        dialog.query_one("#submit-button", Button).press()
        await pilot.pause(0.1)
        assert isinstance(app.screen, PasswordDialog)
        assert "at least 8 characters" in str(
            dialog.query_one("#error-message", Static).render()
        )
        assert app.result == "UNSET"


# ---------------------------------------------------------------------------
# WF15-03 & WF15-04: BackupRestoreScreen hardening
# ---------------------------------------------------------------------------


def _backup_harness(service, **screen_kwargs):
    from Tests.UI.consolidated_css import ConsolidatedCSSApp
    from tldw_chatbook.UI.Screens.backup_restore_screen import BackupRestoreScreen

    class Harness(ConsolidatedCSSApp):
        def on_mount(self) -> None:
            self.push_screen(BackupRestoreScreen(service, **screen_kwargs))

    return Harness()


@pytest.mark.asyncio
async def test_wf15_03_backup_rejects_short_password_and_toggles_visibility(
    tmp_path,
) -> None:
    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService

    selected = tmp_path / "config.toml"
    selected.write_text('[general]\nusers_name="fixture"\n', encoding="utf-8")
    selected.chmod(0o600)
    service = RecoveryService(tmp_path / "control")
    app = _backup_harness(service, config_paths=(selected,))
    try:
        async with app.run_test(size=(100, 36)) as pilot:
            await pilot.click("#backup-open-create")
            screen = app.screen
            screen.query_one("#backup-destination", Input).value = str(
                tmp_path / "archive.tldw-backup.zip.age"
            )
            screen.query_one("#backup-encrypted", Checkbox).value = True
            pwd = screen.query_one("#backup-password", Input)
            confirm = screen.query_one("#backup-password-confirm", Input)
            toggle = screen.query_one("#backup-show-passwords", StateCheckbox)

            # Toggle reveals and re-masks both password fields without breaking state.
            assert pwd.password is True and confirm.password is True
            toggle.value = True
            await pilot.pause()
            assert pwd.password is False and confirm.password is False
            toggle.value = False
            await pilot.pause()
            assert pwd.password is True and confirm.password is True

            # Short 1-char password is rejected before discovery/review.
            pwd.value = "a"
            confirm.value = "a"
            await pilot.click("#backup-review")
            await pilot.pause()
            message = str(screen.query_one("#backup-message", Static).render())
            assert "at least 8 characters" in message, message
            assert service.current() is None

            # Toggle back on and verify switching mode resets masking & clears inputs.
            toggle.value = True
            await pilot.pause()
            await pilot.click("#backup-open-inspect")
            await pilot.pause()
            assert pwd.value == "" and pwd.password is True
            assert toggle.value is False
    finally:
        service.close()


@pytest.mark.asyncio
async def test_wf15_03_rollback_and_safety_passwords_enforce_8_char_minimum(
    tmp_path,
) -> None:
    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService

    service = RecoveryService(tmp_path / "control")
    app = _backup_harness(service, config_paths=(tmp_path / "config.toml",))
    try:
        async with app.run_test(size=(100, 36)) as pilot:
            screen = app.screen

            # Replacement rollback password (< 8 chars) rejected before start_restore.
            screen._show_mode("inspect")
            screen._inspection_id = "insp-1"
            screen._restore_plan = SimpleNamespace(mode="replace")
            screen._restore_availability = (True, "")
            screen.query_one("#backup-rollback-password", Input).value = "short"
            screen.query_one("#backup-rollback-confirm", Input).value = "short"
            screen._start_restore()
            await pilot.pause()
            assert "at least 8 characters" in str(
                screen.query_one("#backup-message", Static).render()
            )

            # Later-rollback safety-copy password (< 8 chars) rejected before start_rollback.
            screen._show_mode("copies")
            screen._rollback_copy_id = "copy-1"
            screen._rollback_plan = SimpleNamespace()
            screen._rollback_availability = (True, "")
            screen.query_one("#backup-later-confirm", Checkbox).value = True
            screen.query_one("#backup-copy-password", Input).value = "old"
            screen.query_one("#backup-safety-password", Input).value = "short"
            screen.query_one("#backup-safety-confirm", Input).value = "short"
            screen._start_rollback()
            await pilot.pause()
            assert "at least 8 characters" in str(
                screen.query_one("#backup-message", Static).render()
            )
    finally:
        service.close()


@pytest.mark.asyncio
async def test_wf15_03_coverage_collapses_mobile_consolidation_lock_exclusions(
    tmp_path,
) -> None:
    from tldw_chatbook.Backup_Recovery.models import Inventory, StorageItem
    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService

    service = RecoveryService(tmp_path / "control")
    app = _backup_harness(service, config_paths=(tmp_path / "config.toml",))
    try:
        async with app.run_test(size=(100, 36)) as pilot:
            await pilot.click("#backup-open-create")
            screen = app.screen
            items = [
                StorageItem(
                    "config",
                    "profile:local:config",
                    tmp_path / "config.toml",
                    "included",
                    (),
                ),
            ]
            for i in range(12):
                items.append(
                    StorageItem(
                        "recovery.control",
                        f"profile:local:recovery.control:lock-{i}",
                        Path(f"/a/b/c/{i}/.mobile-consolidation-deadbeef.lock"),
                        "intentionally_excluded",
                        (),
                    )
                )
                items.append(
                    StorageItem(
                        "recovery.control",
                        f"profile:local:recovery.control:json-{i}",
                        Path(f"/a/b/c/{i}/.mobile-consolidation-deadbeef.json"),
                        "intentionally_excluded",
                        (),
                    )
                )
            details = {
                "inventory": Inventory(tuple(items), True, "scope", ()),
                "complete": True,
                "maintenance": "Writers resume after copying.",
                "availability": (True, ""),
                "capacity": (),
                "credential_mode": "exclude",
            }
            screen._show_preview(
                screen._revision,
                details,
                (
                    (tmp_path / "config.toml",),
                    tmp_path / "out.tldw-backup.zip",
                    {"allow_partial": False, "encrypted": False},
                ),
            )
            coverage = str(screen.query_one("#backup-coverage", Static).render())
            assert ".mobile-consolidation-" not in coverage
            assert (
                "Excluded automatically: 24 transient/control files" in coverage
            ), coverage
            assert "config: included" in coverage
    finally:
        service.close()


@pytest.mark.asyncio
async def test_wf15_04_live_elapsed_progress_honest_message_footer_and_compact_80x24(
    tmp_path,
) -> None:
    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService
    from tldw_chatbook.UI.Screens.backup_restore_state import (
        CREATE_FINISHED_OK,
        CREATE_STARTED,
    )

    service = RecoveryService(tmp_path / "control")
    app = _backup_harness(service, config_paths=(tmp_path / "config.toml",))
    started_event = Event()
    release_event = Event()

    def slow_backup(operation, cancel):
        service._update(operation, phase="capturing")
        started_event.set()
        release_event.wait(10)
        service._update(
            operation,
            phase="archive_verified",
            result={"archive_verified": True},
        )

    try:
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            screen = app.screen

            # Compact height kicks in at 80x24 and gives #backup-body generous space.
            assert screen.has_class("-compact-height")
            actions_region = screen.query_one("#backup-actions").region
            body_region = screen.query_one("#backup-body").region
            assert actions_region.height <= 2, actions_region
            assert body_region.height >= 13, body_region

            # Footer disables duplicate command palette button.
            footer = screen.query_one(Footer)
            assert footer.show_command_palette is False

            # Honest in-progress message and live elapsed seconds during capture.
            await pilot.click("#backup-open-create")
            screen.query_one("#backup-message", Static).update(CREATE_STARTED)
            assert "Backup in progress" in CREATE_STARTED
            assert "Press Review to create another" not in CREATE_STARTED

            op_id = service._start("backup", slow_backup)
            async with asyncio.timeout(5):
                while not started_event.is_set():
                    await asyncio.sleep(0.02)
            screen._refresh_status()
            # Simulate 2 seconds elapsed so elapsed seconds displays cleanly.
            screen._running_started_monotonic -= 2.0
            screen._refresh_status()
            status_text = str(screen.query_one("#backup-status", Static).render())
            assert "Running: capturing (" in status_text and "s)" in status_text, (
                status_text
            )
            assert (
                str(screen.query_one("#backup-message", Static).render())
                == CREATE_STARTED
            )

            release_event.set()
            await asyncio.to_thread(service.wait, op_id, timeout=10)
            screen._refresh_status()
            await pilot.pause()
            assert (
                str(screen.query_one("#backup-message", Static).render())
                == CREATE_FINISHED_OK
            )
    finally:
        release_event.set()
        await asyncio.to_thread(service.close)


@pytest.mark.asyncio
async def test_wf15_clear_passwords_resets_toggles_and_show_passwords_preserves_reviews(
    tmp_path,
) -> None:
    """_clear_passwords resets all StateCheckbox toggles & password=True; Show passwords does not invalidate reviews."""
    from tldw_chatbook.Backup_Recovery.models import StorageItem
    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService
    from tldw_chatbook.UI.Screens.backup_restore_screen import (
        _is_transient_or_control_exclusion,
    )

    # External user lock files must NOT be collapsed as transient/control exclusions.
    assert (
        _is_transient_or_control_exclusion(
            StorageItem(
                "external.files",
                "profile:local:external.files:1",
                Path("/user/docs/notes.lock"),
                "intentionally_excluded",
                (),
            )
        )
        is False
    )
    assert (
        _is_transient_or_control_exclusion(
            StorageItem(
                "db.agent_runs",
                "profile:local:db.agent_runs:wal",
                Path("/data/runs.db-wal"),
                "intentionally_excluded",
                (),
            )
        )
        is True
    )

    service = RecoveryService(tmp_path / "control")
    app = _backup_harness(service, config_paths=(tmp_path / "config.toml",))
    try:
        async with app.run_test(size=(100, 36)) as pilot:
            await pilot.click("#backup-open-create")
            screen = app.screen
            sentinel_preview = object()
            sentinel_reviewed = ("cfg", Path("/tmp/a"), {})
            screen._preview = sentinel_preview
            screen._reviewed = sentinel_reviewed

            # Toggling Show passwords must NOT invalidate existing preview/review state.
            create_toggle = screen.query_one("#backup-show-passwords", StateCheckbox)
            inspect_toggle = screen.query_one("#backup-inspect-show-passwords", StateCheckbox)
            later_toggle = screen.query_one("#backup-later-show-passwords", StateCheckbox)
            create_toggle.value = True
            inspect_toggle.value = True
            later_toggle.value = True
            await pilot.pause()

            assert screen._preview is sentinel_preview
            assert screen._reviewed is sentinel_reviewed
            assert screen.query_one("#backup-password", Input).password is False
            assert screen.query_one("#backup-rollback-password", Input).password is False
            assert screen.query_one("#backup-safety-password", Input).password is False

            # _clear_passwords resets all password inputs AND all StateCheckbox toggles.
            screen.query_one("#backup-password", Input).value = "secret-pass"
            screen._clear_passwords()
            await pilot.pause()
            assert create_toggle.value is False
            assert inspect_toggle.value is False
            assert later_toggle.value is False
            assert screen.query_one("#backup-password", Input).value == ""
            assert screen.query_one("#backup-password", Input).password is True
            assert screen.query_one("#backup-rollback-password", Input).password is True
            assert screen.query_one("#backup-safety-password", Input).password is True
    finally:
        service.close()


@pytest.mark.asyncio
async def test_wf15_dialogs_render_brackets_literally_without_markup_error() -> None:
    """EncryptionSetupDialog provider names and PasswordDialog errors with [brackets] never parse markup."""
    providers = ["openai[/red]", "[bold]custom-provider[/]"]
    app = _EncryptionSetupHost(providers)
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause(0.1)
        dialog = app.screen
        assert isinstance(dialog, EncryptionSetupDialog)
        rendered = str(dialog.query_one(".api-key-list", Static).render())
        assert "openai[/red]" in rendered
        assert "[bold]custom-provider[/]" in rendered

    pwd_app = _PasswordHost("unlock")
    async with pwd_app.run_test(size=(80, 24)) as pilot:
        await pilot.pause(0.1)
        dialog = pwd_app.screen
        assert isinstance(dialog, PasswordDialog)
        dialog.show_error("Failed with [red]unclosed[/] brackets")
        await pilot.pause()
        err_text = str(dialog.query_one("#error-message", Static).render())
        assert "[red]unclosed[/]" in err_text
