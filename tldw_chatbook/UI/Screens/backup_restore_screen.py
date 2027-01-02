"""Thin canonical backup view over the application's recovery service."""

import sqlite3
import time
from dataclasses import asdict
from functools import wraps
from pathlib import Path
from threading import Event
from types import MappingProxyType

from rich.text import Text
from textual import on, work
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Container, Horizontal, Vertical, VerticalScroll
from textual.css.query import QueryError
from textual.screen import Screen
from textual.widget import MountError
from textual.widgets import Button, Checkbox, Footer, Input, Select, Static

from tldw_chatbook.Backup_Recovery.data_groups import BACKUP_GROUPS
from tldw_chatbook.Third_Party.textual_fspicker import (
    FileOpen,
    FileSave,
    SelectDirectory,
)
from tldw_chatbook.UI.Navigation.base_app_screen import repaint_static
from tldw_chatbook.Widgets.backup_group_selector import BackupDataGroupSelector
from tldw_chatbook.Widgets.state_checkbox import StateCheckbox

from .backup_restore_state import (
    ARCHIVE_FORMAT_HINT,
    CREATE_FINISHED_FAILED,
    CREATE_FINISHED_OK,
    CREATE_NEEDS_REVIEW,
    CREATE_STARTED,
    ENTRY_TITLES,
    archive_source_problem,
    create_unavailable_reason,
    result_label,
    typed_path,
)

MIN_BACKUP_PASSWORD_LENGTH = 8
_PASSWORD_INPUT_IDS = frozenset(
    {
        "backup-password",
        "backup-password-confirm",
        "backup-inspect-password",
        "backup-rollback-password",
        "backup-rollback-confirm",
        "backup-copy-password",
        "backup-safety-password",
        "backup-safety-confirm",
    }
)
_SHOW_PASSWORD_GROUPS = MappingProxyType(
    {
        "backup-show-passwords": (
            "backup-password",
            "backup-password-confirm",
        ),
        "backup-inspect-show-passwords": (
            "backup-inspect-password",
            "backup-rollback-password",
            "backup-rollback-confirm",
        ),
        "backup-later-show-passwords": (
            "backup-copy-password",
            "backup-safety-password",
            "backup-safety-confirm",
        ),
    }
)
_COMPACT_HEIGHT_THRESHOLD = 26


_TRANSIENT_CONTROL_OWNERS = frozenset({"recovery.control", "sqlite.transient"})
_TRANSIENT_FILENAME_OWNER_PREFIXES = (
    "db.",
    "runtime.",
    "recovery.",
    "sqlite.",
    "notes.",
    "tts.",
    "agents.",
    "rag.",
    "mcp.",
    "sync.",
)
_TRANSIENT_FILENAME_EXACT_OWNERS = frozenset(
    {
        "config",
        "plugins",
        "writing.local",
        "calendar.local",
        "kanban.local",
        "research.local",
        "study.local",
        "quiz.local",
        "audio.history",
        "notifications.client",
        "recovered.media",
        "personal_context.repository",
    }
)


def _is_transient_or_control_exclusion(item) -> bool:
    """Return True when an inventory item is an automatic lock/transient exclusion."""
    if item.status != "intentionally_excluded":
        return False
    owner = str(getattr(item, "owner", "") or "")
    if owner in _TRANSIENT_CONTROL_OWNERS:
        return True
    if item.path is not None and (
        owner in _TRANSIENT_FILENAME_EXACT_OWNERS
        or owner.startswith(_TRANSIENT_FILENAME_OWNER_PREFIXES)
    ):
        name = Path(item.path).name
        if name.startswith(".mobile-consolidation-") or name.endswith(
            (".lock", "-wal", "-shm")
        ):
            return True
    return False

_RETAINED_CREDENTIAL_REVIEW = "credential_isolated_retention_required"
# TASK-40139: the only path that re-prepares Sync v2 (settings_screen
# `_perform_runtime_source_switch` -> `prepare_sync_v2_profile_mode`).
_PREPARE_SYNC_STEP = (
    "in Settings > Overview > Advanced / Diagnostics, choose Switch Source / "
    "Server, then Activate Server with the same server"
)
# TASK-40139: what the sync-identity review clears, as shown before confirming.
_SYNC_IDENTITY_COUNTS = (
    ("device_ids", "Device ids"),
    ("datasets", "Dataset bindings and cursors"),
    ("pull_cursors", "Pull cursors"),
    ("remote_heads", "Remote heads"),
    ("personal_context_links", "Personal Context links"),
    ("pending_outbox", "Unsent changes"),
    ("prepare_results", "Saved Prepare results"),
)
_PERSONAL_CONTEXT_LOCKED = "credential_personal_context_restore_locked:"


def _quiet_when_leaving(review):
    """Give a credential review the rule that ``_deliver`` has for its callbacks.

    TASK-49467: a review runs in a worker of its own, so ``_deliver`` never sees
    its error, not even when one of its callbacks started the review.
    """

    @wraps(review)
    async def run(self, *args, **kwargs):
        try:
            await review(self, *args, **kwargs)
        except (QueryError, MountError):
            if not self._leaving(self.app):
                raise

    return run


class BackupRestoreScreen(Screen):
    """Navigation releases widgets, while the app retains accepted native work."""

    BINDINGS = (Binding("escape", "back", "Back"),)
    BUNDLED_CSS = """
    BackupRestoreScreen { background: $background; }
    BackupRestoreScreen #backup-title { height: auto; padding: 1 2; text-style: bold; }
    BackupRestoreScreen #backup-actions { layout: grid; grid-size: 2; grid-columns: 1fr 1fr; height: 6; padding: 0 1; }
    BackupRestoreScreen #backup-actions Button.backup-restore-screen-button { width: 100%; }
    BackupRestoreScreen #backup-status { height: auto; max-height: 5; padding: 0 2; }
    BackupRestoreScreen #backup-body { height: 1fr; padding: 1 2; }
    BackupRestoreScreen .backup-form { height: auto; }
    BackupRestoreScreen .backup-form Static { height: auto; margin-top: 1; }
    BackupRestoreScreen .backup-form Input.backup-restore-screen-input { width: 100%; }
    BackupRestoreScreen .backup-form Checkbox { height: auto; width: 100%; }
    BackupRestoreScreen #backup-message { height: auto; padding: 0 2; max-height: 4; }
    BackupRestoreScreen #backup-footer-actions { height: auto; padding: 0 1; }
    BackupRestoreScreen #backup-footer-actions Button.backup-restore-screen-button { min-width: 10; width: 1fr; }
    BackupRestoreScreen.-compact-height #backup-title { padding: 0 2; }
    BackupRestoreScreen.-compact-height #backup-actions { height: 2; }
    BackupRestoreScreen.-compact-height #backup-actions Button.backup-restore-screen-button { height: 1; border: none; }
    BackupRestoreScreen.-compact-height #backup-body { padding: 0 2; }
    BackupRestoreScreen.-compact-height #backup-footer-actions Button.backup-restore-screen-button { height: 1; border: none; }
    """

    def __init__(
        self,
        service,
        *,
        config_paths=(),
        include_known_profiles=False,
        restart_request=None,
        initial_mode="home",
    ):
        """Bind the view to the app's recovery service.

        Args:
            initial_mode: ``"inspect"`` is setup's "Restore a backup" entry: the
                view opens on Inspect, titled "Restore from a backup"
                (TASK-34100.16). Any other value opens the ordinary home.
        """
        super().__init__()
        self._initial_mode = initial_mode if initial_mode in ENTRY_TITLES else "home"
        self.service = service
        self.config_paths = tuple(Path(path) for path in config_paths)
        self.include_known_profiles = include_known_profiles
        self._restart_request = restart_request
        self.external_roots = ()
        self._mode = "home"
        self._revision = 0
        self._preview = None
        self._reviewed = None
        self._backup_availability = None
        self._poller = None
        self._summary_requested = None
        self._inspection_id = None
        self._dismissed_inspection_id = None
        self._inspection_summary = None
        self._restore_group_requirements = None
        self._restore_plan = None
        self._restore_availability = None
        self._extraction_plan = None
        self._delete_copy_id = None
        self._sync_identity_shown = None
        self._last_terminal = None
        self._list_delivery = 0
        self._review_codes_seen = ()
        self._requested_backup_operation = None
        self._requested_restore_operation = None
        self._restore_review_codes_seen = ()
        # The Start whose stop was listed last; each one is listed once.
        self._restore_review_listed = None
        # Codes Review listed itself (TASK-34100.16.1.3), not after a failure.
        self._reviewed_restore_codes = ()
        # Their ticks, kept for the next rebuild of that list (review r2).
        self._reviewed_restore_ticks = frozenset()
        # Code review item 5: the revision whose Review is still running, and
        # the cancel its credential pass watches; _invalidate sets it.
        self._restore_review_running = None
        self._restore_review_cancel = None
        # The revision whose "Checking which credentials…" line is showing
        # (re-review M1): only that check is reported as stopped.
        self._restore_review_checking_revision = None
        self._restore_retention_accepted = False
        # Personal Context locked cases ticked before Review's own list
        # replaced them (TASK-34100.16.1.3 review r1).
        self._restore_locks_accepted = ()
        self._safety_scope_seen = ()
        # TASK-40309: reviewed fetch-folder members to delete before planning.
        self._fetch_removal = ()
        self._rollback_copy_id = None
        self._rollback_plan = None
        self._rollback_availability = None
        self._requested_rollback_operation = None
        self._rollback_selection = None
        self._later_review_codes_seen = ()
        self._later_retention_accepted = False
        self._media_review = None
        self._media_offset = 0
        self._running_operation_id = None
        self._running_started_monotonic = None

    def compose(self) -> ComposeResult:
        yield Static(ENTRY_TITLES[self._initial_mode], id="backup-title")
        with Container(id="backup-actions"):
            opening = (
                Button(
                    "Create backup",
                    id="backup-open-create",
                    classes="backup-restore-screen-button",
                ),
                Button(
                    "Inspect / restore",
                    id="backup-open-inspect",
                    classes="backup-restore-screen-button",
                ),
            )
            # Setup's Restore entry leads with what the user came to do.
            yield from opening[:: -1 if self._initial_mode == "inspect" else 1]
            yield Button(
                "Recovery copies",
                id="backup-open-copies",
                classes="backup-restore-screen-button",
            )
            yield Button(
                "Restored profiles",
                id="backup-open-profiles",
                classes="backup-restore-screen-button",
            )
        yield Static("No operation started", id="backup-status", markup=False)
        with VerticalScroll(id="backup-body"):
            yield Static(
                "Create a verified local backup, or inspect an archive before choosing where to restore it.",
                id="backup-home",
                markup=False,
            )
            with Vertical(id="backup-create-form", classes="backup-form"):
                yield Static("Profile configurations", classes="destination-section")
                yield Static(self._profile_text(), id="backup-profiles", markup=False)
                yield Button(
                    "Add profile configuration",
                    id="backup-add-profile",
                    classes="backup-restore-screen-button",
                )
                yield Static("Data to back up", classes="destination-section")
                yield BackupDataGroupSelector(
                    tuple(asdict(group) for group in BACKUP_GROUPS), id="backup-data"
                )
                yield Static(
                    "Groups contain whole stores. Linked groups needed by your selection are included in the review."
                )
                yield Static("New backup file")
                yield Static(
                    "Use .tldw-backup.zip, or .tldw-backup.zip.age when encrypted."
                )
                yield Input(
                    placeholder="Choose a new file",
                    id="backup-destination",
                    classes="backup-restore-screen-input",
                )
                yield Button(
                    "Choose output file",
                    id="backup-pick-destination",
                    classes="backup-restore-screen-button",
                )
                yield Static("Optional additions", classes="destination-section")
                yield Static(
                    "No external folders selected",
                    id="backup-external-roots",
                    markup=False,
                )
                yield Button(
                    "Add external folder",
                    id="backup-add-external",
                    classes="backup-restore-screen-button",
                )
                yield Input(
                    placeholder="Optional model IDs, separated by commas",
                    id="backup-models",
                    classes="backup-restore-screen-input",
                )
                yield Checkbox("Include temporary media", id="backup-temporary")
                yield Checkbox("Include diagnostic history", id="backup-diagnostics")
                yield Checkbox(
                    "Acknowledge Partial archive for external files or unavailable sources",
                    id="backup-partial",
                )
                yield Checkbox(
                    "Include supported credentials (requires encryption)",
                    id="backup-credentials",
                )
                yield Checkbox("Encrypt this backup", id="backup-encrypted")
                yield Input(
                    placeholder="Password (at least 8 characters)",
                    password=True,
                    id="backup-password",
                    classes="backup-restore-screen-input",
                )
                yield Input(
                    placeholder="Confirm password",
                    password=True,
                    id="backup-password-confirm",
                    classes="backup-restore-screen-input",
                )
                yield StateCheckbox("Show passwords", id="backup-show-passwords")
                yield Static(
                    "Review coverage before creating the backup.",
                    id="backup-coverage",
                    markup=False,
                )
                yield Vertical(id="backup-credential-review", classes="backup-form")
            with Vertical(id="backup-inspect-form", classes="backup-form"):
                yield Static("Backup archive", classes="destination-section")
                yield Static(ARCHIVE_FORMAT_HINT, id="backup-archive-format")
                yield Input(
                    placeholder="Choose an archive",
                    id="backup-source",
                    classes="backup-restore-screen-input",
                )
                yield Button(
                    "Choose archive",
                    id="backup-pick-source",
                    classes="backup-restore-screen-button",
                )
                yield Input(
                    placeholder="Archive password, if encrypted",
                    password=True,
                    id="backup-inspect-password",
                    classes="backup-restore-screen-input",
                )
                yield StateCheckbox(
                    "Show passwords", id="backup-inspect-show-passwords"
                )
                yield Static(
                    "Inspect first. Restore controls require a verified archive and a reviewed local destination plan.",
                    id="backup-inspection-summary",
                    markup=False,
                )
                with Vertical(id="backup-restore-form", classes="backup-form"):
                    yield Static("Data to restore", classes="destination-section")
                    yield Static(
                        "Everything restores all available groups in this archive. Choose groups to restore a subset."
                    )
                    yield BackupDataGroupSelector(id="backup-restore-data")
                    yield Select(
                        [
                            ("Restore as isolated profile", "isolated"),
                            ("Replace selected stored data", "replace"),
                        ],
                        value="isolated",
                        allow_blank=False,
                        id="backup-restore-mode",
                    )
                    yield Static(
                        "Replacement continues after Chatbook closes. Review the archive and destinations again in recovery mode.",
                        id="backup-restart-note",
                    )
                    yield Button(
                        "Continue in recovery mode",
                        id="backup-restart",
                        classes="backup-restore-screen-button",
                    )
                    yield Static(
                        "Choose a new folder and display name for each isolated profile. Required database and application folders are arranged automatically."
                    )
                    yield Vertical(id="backup-destination-slots", classes="backup-form")
                    with Vertical(id="backup-setup-destination", classes="backup-form"):
                        yield Static(
                            "Files needing setup — existing private folder outside profile and recovery storage"
                        )
                        yield Input(
                            placeholder="Existing private local directory",
                            id="backup-setup-parent",
                            classes="backup-restore-screen-input",
                        )
                    yield Static(
                        "For replacement: selected existing profile configuration"
                    )
                    yield Static(
                        "Each selected and required group is replaced as a whole. Unselected stored data stays in place."
                    )
                    yield Input(
                        placeholder="Existing local config.toml",
                        id="backup-target-config",
                        classes="backup-restore-screen-input",
                    )
                    yield Input(
                        placeholder="Replacement rollback password (at least 8 characters)",
                        password=True,
                        id="backup-rollback-password",
                        classes="backup-restore-screen-input",
                    )
                    yield Input(
                        placeholder="Confirm rollback password",
                        password=True,
                        id="backup-rollback-confirm",
                        classes="backup-restore-screen-input",
                    )
                    yield Vertical(
                        id="backup-restore-credential-review", classes="backup-form"
                    )
                    yield Vertical(id="backup-safety-scope", classes="backup-form")
                    yield Static(
                        "Review the actual restore, retirement and preservation plan.",
                        id="backup-restore-preview",
                        markup=False,
                    )
                    remove = Button(
                        "Remove newer plugin downloads",
                        id="backup-remove-plugin-downloads",
                        variant="warning",
                        classes="backup-restore-screen-button",
                    )
                    remove.display = False
                    yield remove
                    yield Button(
                        "Review restore",
                        id="backup-review-restore",
                        classes="backup-restore-screen-button",
                    )
                    yield Button(
                        "Confirm reviewed restore",
                        id="backup-start-restore",
                        variant="warning",
                        disabled=True,
                        classes="backup-restore-screen-button",
                    )
                with Vertical(id="backup-inert-form", classes="backup-form"):
                    yield Static(
                        "Manual extraction: copy selected groups as inert files. No profile is restored or opened."
                    )
                    yield Vertical(id="backup-inert-groups", classes="backup-form")
                    yield Input(
                        placeholder="New absolute directory for extracted files",
                        id="backup-inert-destination",
                        classes="backup-restore-screen-input",
                    )
                    yield Static(
                        "Select groups and review the extraction first.",
                        id="backup-inert-preview",
                        markup=False,
                    )
                    yield Button(
                        "Review extraction",
                        id="backup-review-extraction",
                        classes="backup-restore-screen-button",
                    )
                    yield Button(
                        "Confirm inert extraction",
                        id="backup-start-extraction",
                        variant="warning",
                        disabled=True,
                        classes="backup-restore-screen-button",
                    )
            with Vertical(id="backup-dependent", classes="backup-form"):
                yield Static("", id="backup-list-title", markup=False)
                yield Input(
                    placeholder="Recovery archive password, if required",
                    password=True,
                    id="backup-copy-password",
                    classes="backup-restore-screen-input",
                )
                yield StateCheckbox(
                    "Show passwords", id="backup-later-show-passwords"
                )
                yield Vertical(id="backup-list", classes="backup-form")
                yield Static("", id="backup-delete-preview", markup=False)
                yield Checkbox(
                    "I understand deletion removes this later-rollback option",
                    id="backup-delete-confirm",
                )
                yield Button(
                    "Delete selected recovery copy",
                    id="backup-delete-copy",
                    variant="error",
                    disabled=True,
                    classes="backup-restore-screen-button",
                )
                with Vertical(id="backup-later-form", classes="backup-form"):
                    yield Static(
                        "Later rollback replaces changes made since the selected recovery copy. A new verified encrypted recovery copy preserves those current changes first.",
                        markup=False,
                    )
                    yield Input(
                        str(self.config_paths[0])
                        if len(self.config_paths) == 1
                        else "",
                        placeholder="Current profile configuration to review",
                        id="backup-later-target",
                        classes="backup-restore-screen-input",
                    )
                    yield Static(
                        "Close Chatbook and continue in recovery mode, then select this copy and review again.",
                        id="backup-later-restart-note",
                        markup=False,
                    )
                    yield Button(
                        "Continue in recovery mode",
                        id="backup-later-restart",
                        classes="backup-restore-screen-button",
                    )
                    yield Button(
                        "Review later rollback",
                        id="backup-later-review",
                        classes="backup-restore-screen-button",
                    )
                    yield Static("", id="backup-later-preview", markup=False)
                    yield Vertical(
                        id="backup-later-credential-review", classes="backup-form"
                    )
                    yield Input(
                        placeholder="New safety-copy password (at least 8 characters)",
                        password=True,
                        id="backup-safety-password",
                        classes="backup-restore-screen-input",
                    )
                    yield Input(
                        placeholder="Repeat new safety-copy password",
                        password=True,
                        id="backup-safety-confirm",
                        classes="backup-restore-screen-input",
                    )
                    yield Checkbox(
                        "I reviewed the affected data and understand current changes will be replaced",
                        id="backup-later-confirm",
                    )
                    yield Button(
                        "Confirm reviewed rollback",
                        id="backup-later-start",
                        variant="warning",
                        disabled=True,
                        classes="backup-restore-screen-button",
                    )
            with Vertical(id="backup-media-form", classes="backup-form"):
                yield Static("Recovered media in the current profile", markup=False)
                yield Static(
                    "Recorded sizes remain visible after deletion. References from earlier restores or other profiles can prevent cleanup.",
                    markup=False,
                )
                yield Static("", id="backup-media-summary", markup=False)
                yield Vertical(id="backup-media-list", classes="backup-form")
                with Horizontal():
                    yield Button(
                        "Previous page",
                        id="backup-media-previous",
                        disabled=True,
                        classes="backup-restore-screen-button",
                    )
                    yield Button(
                        "Next page",
                        id="backup-media-next",
                        disabled=True,
                        classes="backup-restore-screen-button",
                    )
                yield Static("", id="backup-media-review", markup=False)
                yield Checkbox(
                    "I reviewed every affected reference and hold",
                    id="backup-media-confirm",
                )
                yield Button(
                    "Delete reviewed asset",
                    id="backup-media-delete",
                    variant="error",
                    disabled=True,
                    classes="backup-restore-screen-button",
                )
                yield Button(
                    "Clean up reviewed orphan",
                    id="backup-media-cleanup",
                    variant="warning",
                    disabled=True,
                    classes="backup-restore-screen-button",
                )
                yield Button(
                    "Cancel review",
                    id="backup-media-cancel",
                    classes="backup-restore-screen-button",
                )
        yield Static("", id="backup-message", markup=False)
        with Horizontal(id="backup-footer-actions"):
            yield Button(
                "Review", id="backup-review", classes="backup-restore-screen-button"
            )
            yield Button(
                "Create backup",
                id="backup-create",
                variant="primary",
                disabled=True,
                classes="backup-restore-screen-button",
            )
            yield Button(
                "Inspect",
                id="backup-inspect",
                variant="primary",
                classes="backup-restore-screen-button",
            )
            yield Button(
                "Cancel operation",
                id="backup-cancel",
                disabled=True,
                classes="backup-restore-screen-button",
            )
            yield Button(
                "Back", id="backup-back", classes="backup-restore-screen-button"
            )
        yield Footer(show_command_palette=False)

    def _profile_text(self):
        if self.include_known_profiles:
            return (
                "All known local profiles, plus selected configurations:\n"
                + "\n".join(str(path) for path in self.config_paths)
            )
        return (
            "\n".join(str(path) for path in self.config_paths)
            or "Add a profile configuration."
        )

    def on_mount(self):
        self._show_mode(self._initial_mode)
        if self._restart_request is None and self._initial_mode == "inspect":
            self.query_one("#backup-source", Input).focus()
        if self._restart_request is not None and self._restart_request.recovery_copies:
            target = self.query_one("#backup-later-target", Input)
            with target.prevent(Input.Changed):
                target.value = str(self._restart_request.target_config)
            self.call_after_refresh(self._open_copies)
        elif self._restart_request is not None:
            self._show_mode("inspect")
            if self._restart_request.archive is not None:
                self.query_one("#backup-source", Input).value = str(
                    self._restart_request.archive
                )
            self.query_one("#backup-target-config", Input).value = str(
                self._restart_request.target_config
            )
            self.query_one("#backup-restore-mode", Select).value = "replace"
        self._sync_replacement_host()
        self._sync_compact_height()
        self._poller = self.set_interval(0.2, self._refresh_status)
        self._refresh_status()

    def _sync_compact_height(self) -> None:
        self.set_class(
            self.size.height <= _COMPACT_HEIGHT_THRESHOLD, "-compact-height"
        )

    def on_resize(self) -> None:
        self._sync_compact_height()

    def on_screen_suspend(self) -> None:
        """Pause the 5 Hz status poll while this screen is covered.

        Tier-2 review S19. This screen pushes ``FileOpen``/``FileSave``/
        ``SelectDirectory`` over itself, and Textual SUSPENDS a covered
        screen rather than unmounting it -- so the poll kept ticking (and
        laying out) behind an opaque modal. TASK-23022's rule: a hidden
        clock must not tick unseen. ``SchedulesWorkbench`` already has both
        halves of this; this screen had neither.
        """
        if self._poller is not None:
            self._poller.pause()

    def on_screen_resume(self) -> None:
        """Restart the poll and repaint immediately, so no stale text shows.

        No ``super().on_screen_resume()``: Textual dispatches to every
        handler along the MRO for one event (see ``BaseAppScreen``'s MRO
        contract), so the base handler runs regardless.
        """
        if self._poller is not None:
            self._poller.resume()
        self._refresh_status()

    def on_unmount(self):
        self._revision += 1
        if self._restore_review_cancel is not None:
            # PR #4078 review r1: a pass left running would keep copying.
            self._restore_review_cancel.set()
        if self._poller is not None:
            self._poller.stop()
        self._clear_passwords()

    def _clear_passwords(self):
        for field in _PASSWORD_INPUT_IDS:
            for widget in self.query("#" + field):
                with widget.prevent(Input.Changed):
                    widget.value = ""
                    widget.password = True
        for toggle_id in _SHOW_PASSWORD_GROUPS:
            for toggle in self.query("#" + toggle_id):
                with toggle.prevent(Checkbox.Changed):
                    toggle.value = False

    @on(StateCheckbox.Changed, "#backup-show-passwords")
    @on(StateCheckbox.Changed, "#backup-inspect-show-passwords")
    @on(StateCheckbox.Changed, "#backup-later-show-passwords")
    def _toggle_passwords(self, event: StateCheckbox.Changed) -> None:
        event.stop()
        for field_id in _SHOW_PASSWORD_GROUPS.get(event.control.id or "", ()):
            for widget in self.query("#" + field_id).results(Input):
                widget.password = not event.value

    def action_back(self):
        self._clear_passwords()
        self.app.pop_screen()

    @on(Button.Pressed, "#backup-back")
    def _back(self):
        self.action_back()

    def _show_mode(self, mode):
        self._mode = mode
        self._revision += 1
        self._stop_restore_review_check()
        # Setup's entry is titled for Inspect only while Inspect is showing.
        self.query_one("#backup-title", Static).update(
            ENTRY_TITLES[mode if mode == self._initial_mode else "home"]
        )
        self._preview = self._reviewed = None
        self._backup_availability = None
        self._restore_availability = None
        self._media_review = None
        self.query_one("#backup-media-confirm", Checkbox).value = False
        self.query_one("#backup-media-form").display = mode == "media"
        self.query_one("#backup-home").display = mode == "home"
        self.query_one("#backup-create-form").display = mode == "create"
        self.query_one("#backup-inspect-form").display = mode == "inspect"
        self.query_one("#backup-restore-form").display = (
            mode == "inspect" and self._inspection_id is not None
        )
        self.query_one("#backup-inert-form").display = (
            mode == "inspect" and self._inspection_id is not None
        )
        self.query_one("#backup-later-form").display = False
        self._rollback_copy_id = self._rollback_plan = None
        self._rollback_availability = None
        self._forget_later_credential_review()
        for identifier, visible in (
            ("backup-review", mode == "create"),
            ("backup-create", mode == "create"),
            ("backup-inspect", mode == "inspect"),
        ):
            self.query_one("#" + identifier).display = visible
        self.query_one("#backup-create", Button).disabled = True
        self.query_one("#backup-dependent").display = mode in ("copies", "profiles")
        # TASK-34100.16: the line above the buttons says why Create backup is
        # disabled -- here, until a review succeeds.
        self.query_one("#backup-message", Static).update(
            CREATE_NEEDS_REVIEW if mode == "create" else ""
        )
        self._clear_passwords()

    @on(Button.Pressed, "#backup-open-create")
    def _open_create(self):
        self._show_mode("create")

    @on(Button.Pressed, "#backup-open-inspect")
    def _open_inspect(self):
        self._show_mode("inspect")

    @on(Button.Pressed, "#backup-open-copies")
    def _open_copies(self):
        self._show_mode("copies")
        self._refresh_list(self.app, self._revision, "copies")

    @on(Button.Pressed, "#backup-open-profiles")
    def _open_profiles(self):
        self._show_mode("profiles")
        self._refresh_list(self.app, self._revision, "profiles")

    @on(Button.Pressed, "#backup-open-media")
    def _open_media(self):
        self._show_mode("media")
        self._media_offset = 0
        self._load_media(self.app, self._revision, 0)

    @work(exclusive=True, thread=True, group="backup-media")
    def _load_media(self, app, revision, offset):
        try:
            page = self.service.recovered_media_details(limit=20, offset=offset)
        except (OSError, ValueError, RuntimeError):
            page = None
        self._deliver(app, self._media_ready, revision, page)

    async def _media_ready(self, revision, page):
        if not self.is_mounted or self._mode != "media" or revision != self._revision:
            return
        self._clear_media_review()
        listing = self.query_one("#backup-media-list", Vertical)
        await listing.remove_children()
        details = page["details"] if page is not None else None
        text = "Recovered media unavailable. Recheck the selected profile and local recovery state."
        if page is not None:
            text = "Current profile: " + page["config"] + "\n"
            text += (
                "No recovered-media catalog."
                if details is None
                else (
                    f"Showing {details.offset + 1}–{details.offset + len(details.assets)} of {details.total} assets"
                    if details.assets
                    else "No assets on this page."
                )
            )
        self.query_one("#backup-media-summary", Static).update(text)
        self.query_one("#backup-media-previous", Button).disabled = (
            details is None or not details.offset
        )
        self.query_one("#backup-media-next", Button).disabled = (
            details is None or not details.has_more
        )
        if details is not None:
            for asset in details.assets:
                await listing.mount(
                    Static(
                        f"{asset.asset_id}\nCatalog state: {asset.state} · {asset.size} recorded bytes · {asset.media_type}\n{asset.reference_count} references · {asset.hold_count} recovery holds",
                        markup=False,
                    ),
                    Button(
                        "Review asset details",
                        name=asset.asset_id,
                        classes="backup-review-media backup-restore-screen-button",
                    ),
                )

    @on(Button.Pressed, "#backup-media-previous")
    @on(Button.Pressed, "#backup-media-next")
    def _media_page(self, event):
        self._media_offset = max(
            0,
            self._media_offset
            + (20 if event.button.id == "backup-media-next" else -20),
        )
        self._revision += 1
        self._clear_media_review()
        self._load_media(self.app, self._revision, self._media_offset)

    @on(Button.Pressed, ".backup-review-media")
    def _review_media(self, event):
        self._revision += 1
        self._clear_media_review()
        self._load_media_review(self.app, self._revision, event.button.name)

    @work(exclusive=True, thread=True, group="backup-media-review")
    def _load_media_review(self, app, revision, asset_id):
        try:
            review = self.service.review_recovered_media(asset_id)
        except (OSError, ValueError, RuntimeError, KeyError):
            review = None
        self._deliver(app, self._media_review_ready, revision, review)

    def _media_review_ready(self, revision, review):
        if not self.is_mounted or self._mode != "media" or revision != self._revision:
            return
        self._media_review = review
        text = "Asset review unavailable; refresh current-profile details."
        if review is not None:
            owner = review.asset
            asset = owner.asset
            refs = "\n".join(
                f"Profile: {profile} · message: {message} · slug: {slug} · type: {kind}"
                for profile, message, slug, kind in owner.references
            )
            holds = "\n".join(owner.holds)
            text = (
                f"Current profile: {review.source.config}\nAsset: {asset.asset_id}\nCatalog state: {asset.state} · {asset.size} recorded bytes\n"
                "Deletion removes the payload and keeps deleted-reference history; all listed aliases are affected. Recovery holds block deletion. Orphan cleanup requires zero references and holds, including historical aliases.\n"
                "Affected references (including historical/other profiles):\n"
                + (refs or "None")
                + "\nRecovery holds:\n"
                + (holds or "None")
            )
        self.query_one("#backup-media-review", Static).update(text)
        self._sync_media_actions()

    def _clear_media_review(self):
        self._media_review = None
        self.query_one("#backup-media-confirm", Checkbox).value = False
        self.query_one("#backup-media-review", Static).update("")
        self._sync_media_actions()

    @on(Button.Pressed, "#backup-media-cancel")
    def _cancel_media_review(self):
        self._revision += 1
        self._clear_media_review()

    @on(Checkbox.Changed, "#backup-media-confirm")
    def _sync_media_actions(self):
        review = self._media_review
        ready = review is not None and review.asset.asset.state == "ready"
        permitted = ready and not review.asset.holds
        confirmed = self.query_one("#backup-media-confirm", Checkbox).value
        for identifier, eligible in (
            ("backup-media-delete", permitted),
            ("backup-media-cleanup", ready and review.asset.asset.orphan_eligible),
        ):
            button = self.query_one("#" + identifier, Button)
            button.display = bool(eligible)
            button.disabled = not (eligible and confirmed)

    @on(Button.Pressed, "#backup-media-delete")
    @on(Button.Pressed, "#backup-media-cleanup")
    def _mutate_media(self, event):
        if (
            self._media_review is None
            or not self.query_one("#backup-media-confirm", Checkbox).value
        ):
            return
        try:
            self.service.start_recovered_media_action(
                self._media_review,
                action="delete"
                if event.button.id == "backup-media-delete"
                else "cleanup",
                user_selected=True,
            )
        except (ValueError, RuntimeError):
            self.query_one("#backup-message", Static).update(
                "Asset action unavailable; review current details again."
            )
        self._revision += 1
        self._clear_media_review()
        self._refresh_status()

    @work(exclusive=True, thread=True, group="backup-list")
    def _refresh_list(self, app, revision, mode):
        current = self.service.current_requirements() if mode == "profiles" else None
        if current is not None:
            # TASK-40139: the counts the sync-identity review shows first, only
            # while the current generation still waits for the sync state.
            identity = None
            if current["requirements_checked"] and "runtime.sync_state" in (
                current["pending_owners"] or ()
            ):
                try:
                    identity = self.service.sync_identity_review()
                except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
                    identity = self.service.issue_code(error)
            current = MappingProxyType({**current, "sync_identity": identity})
        try:
            entries = (
                self.service.recovery_copies()
                if mode == "copies"
                else self.service.profiles()
            )
            pending = (
                tuple(
                    (row, self.service.status(row["operation_id"]))
                    for row in self.service.pending_operations()
                )
                if mode == "copies"
                else ()
            )
        except (OSError, ValueError, RuntimeError) as error:
            self._deliver(
                app,
                self._list_ready,
                revision,
                mode,
                (),
                (),
                self.service.issue_code(error),
                current,
            )
        else:
            self._deliver(
                app, self._list_ready, revision, mode, entries, pending, None, current
            )

    async def _list_ready(self, revision, mode, entries, pending, issue, current=None):
        if not self.is_mounted or mode != self._mode or revision != self._revision:
            return
        self._list_delivery += 1
        delivery = self._list_delivery
        listing = self.query_one("#backup-list", Vertical)
        await listing.remove_children()
        if (
            not self.is_mounted
            or mode != self._mode
            or revision != self._revision
            or delivery != self._list_delivery
        ):
            return
        widgets = []
        self.query_one("#backup-list-title", Static).update(
            ("Recovery copies" if mode == "copies" else "Restored profiles")
            + (
                ": " + self.service.issue_message(issue) + f" ({issue})"
                if issue
                else ""
            )
        )
        for identifier in (
            "backup-copy-password",
            "backup-later-show-passwords",
            "backup-delete-confirm",
            "backup-delete-copy",
        ):
            self.query_one("#" + identifier).display = mode == "copies"
        self._delete_copy_id = None
        self.query_one("#backup-delete-copy", Button).disabled = True
        self.query_one("#backup-delete-preview", Static).update("")
        # TASK-41302: the names every other review uses (TASK-41111).
        from tldw_chatbook.Backup_Recovery.recovery_service import owner_label

        if current is not None:
            if current["status"] == "no_verified_generation":
                setup = "No verified recovery generation for this current profile. Optional features may still require setup."
            elif not current["requirements_checked"]:
                setup = "Setup requirements unavailable. Local recovery evidence needs attention."
            elif current["needs_setup"]:
                setup = (
                    "Needs setup\nReview these features in their settings before enabling them:\n"
                    + "\n".join(
                        "• " + owner_label(owner)
                        for owner in current["pending_owners"]
                    )
                )
            else:
                setup = (
                    "Owner reviews complete. Optional features may still require setup."
                )
            generation = (
                "\nGeneration: " + current["generation"]
                if current["generation"]
                else ""
            )
            widgets.append(
                Static(
                    f"Current profile\n{current['config']}{generation}\n{setup}",
                    id="backup-current-requirements",
                    markup=False,
                )
            )
            if (
                current["requirements_checked"]
                and "config" in current["pending_owners"]
            ):
                # TASK-40711: `config` alone; sync identity has its own review.
                # Approval is per generation, so it covers every profile that
                # recovery restored (one generation per replace operation).
                widgets.append(
                    Static(
                        "Settings review\nUntil you approve the restored settings, "
                        "model-catalog auto-refresh and workspace change tracking "
                        "stay off. Approving covers every profile this recovery "
                        "restored and turns both back on (catalog refresh from the "
                        "next start). Local model files and speech start-up also need "
                        "these settings, besides their own reviews. It does not "
                        "resume server sync.",
                        id="backup-config-review",
                        markup=False,
                    )
                )
                widgets.append(
                    Button(
                        "Approve settings",
                        id="backup-approve-config",
                        name=current["generation"],
                        classes="backup-restore-screen-button",
                    )
                )
            if (
                current["requirements_checked"]
                and "models.artifacts" in current["pending_owners"]
            ):
                # TASK-41301 (owner, 2026-11-16): the one approver of model files.
                widgets.append(
                    Static(
                        "Model files review\nUntil you approve the restored model "
                        "files, local model downloads, installs and activation, "
                        "speech start-up and a restored local embedding model stay "
                        "off. Approving covers every profile this recovery restored "
                        "and approves only the model files. A local embedding model "
                        "also keeps its own review in Settings > Library/RAG.",
                        id="backup-models-review",
                        markup=False,
                    )
                )
                widgets.append(
                    Button(
                        "Approve model files",
                        id="backup-approve-models",
                        name=current["generation"],
                        classes="backup-restore-screen-button",
                    )
                )
            if current["requirements_checked"] and {
                "tts.profile_store",
                "tts.voices",
            } & set(current["pending_owners"]):
                # TASK-41119: the speech owners alone, beside the settings review.
                widgets.append(
                    Static(
                        "Speech review\nUntil you approve the restored voices and "
                        "voice profiles, speech start-up stays off. Approving covers "
                        "every profile this recovery restored. Speech also needs the "
                        "restored settings and model files approved (Approve settings, "
                        "Approve model files), and starts from the next start once all "
                        "three are approved.",
                        id="backup-speech-review",
                        markup=False,
                    )
                )
                widgets.append(
                    Button(
                        "Approve voices",
                        id="backup-approve-speech",
                        name=current["generation"],
                        classes="backup-restore-screen-button",
                    )
                )
            if (
                current["requirements_checked"]
                and "db.subscriptions" in current["pending_owners"]
            ):
                widgets.extend(
                    [
                        Static(
                            "Subscriptions review\nReview active watches, schedules, providers and budgets in "
                            "Watchlists first. Approval covers all profiles in this recovery. Research Radar "
                            "can resume sending queries and paper text, including paid analysis and briefings, "
                            "once settings are also approved.",
                            id="backup-subscriptions-review",
                            markup=False,
                        ),
                        Button(
                            "Approve subscriptions",
                            id="backup-approve-subscriptions",
                            name=current["generation"],
                            classes="backup-restore-screen-button",
                        ),
                    ]
                )
            counts = current.get("sync_identity")
            self._sync_identity_shown = counts if isinstance(counts, dict) else None
            if isinstance(counts, str):
                # Review r14pccB: an unreadable review says so instead of vanishing.
                widgets.append(
                    Static(
                        "Sync identity review unavailable: "
                        + self.service.issue_message(counts)
                        + f" ({counts}) Server sync stays off.",
                        id="backup-sync-identity-review",
                        markup=False,
                    )
                )
            elif counts is not None:
                # TASK-40139, owner ruling 2026-11-12 (TASK-40137): one reviewed
                # step clears the restored identity and approves both owners.
                widgets.append(
                    Static(
                        "Sync identity review\nServer sync (Notes, Chat and Personal "
                        "Context) stays off after a restore, because the restored "
                        "sync state would act as the device the backup came from. "
                        "Approving clears that identity for every server profile and "
                        "approves server sync. Then prepare sync again: "
                        + _PREPARE_SYNC_STEP
                        + ", which registers this device as a new one and downloads "
                        "again. Changes queued but never sent are dropped from the "
                        "queue. It clears:\n"
                        + "\n".join(
                            f"• {label}: {counts.get(key, 0)}"
                            for key, label in _SYNC_IDENTITY_COUNTS
                        ),
                        id="backup-sync-identity-review",
                        markup=False,
                    )
                )
                widgets.append(
                    Button(
                        "Clear sync identity and approve sync",
                        id="backup-approve-sync-identity",
                        classes="backup-restore-screen-button",
                    )
                )
            widgets.append(
                Button(
                    "Recovered media details",
                    id="backup-open-media",
                    classes="backup-restore-screen-button",
                )
            )
        if not entries and not pending and current is None:
            widgets.append(Static("No local entries.", markup=False))
        for entry in entries:
            if mode == "copies":
                # TASK-49310: a copy can hold hundreds of files; name each kind once.
                kinds = sorted(
                    {
                        owner_label(owner)
                        for _, saved in entry.coverage
                        for owner in saved.split(":")[2:3]
                    }
                )
                coverage = ", ".join(kinds) or (
                    "unknown until you inspect this copy"
                    if entry.status == "verified"
                    else "unknown"
                )
                widgets.extend(
                    [
                        Static(
                            f"{entry.operation_id}\n{entry.status} · {entry.size} bytes\n{entry.path or 'No retained payload'}\nCoverage: {coverage}",
                            markup=False,
                        ),
                        Button(
                            "Inspect recovery copy",
                            name=entry.operation_id,
                            classes="backup-inspect-copy backup-restore-screen-button",
                            disabled=entry.status != "verified",
                        ),
                        Button(
                            "Review deletion",
                            name=entry.operation_id,
                            classes="backup-review-delete backup-restore-screen-button",
                            disabled=entry.pending_operation
                            or entry.status != "verified",
                        ),
                        Button(
                            "Review later rollback",
                            name=entry.operation_id,
                            classes="backup-review-rollback backup-restore-screen-button",
                            disabled=entry.pending_operation
                            or entry.status != "verified",
                        ),
                    ]
                )
            else:
                if not entry.get("requirements_checked"):
                    setup = "Setup requirements unavailable. Recover this profile before opening it."
                elif entry["needs_setup"]:
                    setup = (
                        "Needs setup\nReview these features in their settings before enabling them:\n"
                        + "\n".join(
                            "• " + owner_label(owner)
                            for owner in entry["pending_owners"]
                        )
                    )
                else:
                    setup = "Owner reviews complete. Optional features may still require setup."
                widgets.extend(
                    [
                        Static(
                            f"{entry['profile_id']}\n{entry['config']}\n{entry['data']}\n{entry['status']}\n{setup}",
                            markup=False,
                        ),
                        Button(
                            "Open in new process",
                            name=entry["profile_id"],
                            classes="backup-open-profile backup-restore-screen-button",
                            disabled=not entry.get("requirements_checked"),
                        ),
                    ]
                )
        for row, state in pending:
            widgets.append(
                Static(
                    f"Pending recovery: {row['operation_id']}\n{state['phase']}\nSelected configurations: {row['config_paths']}\nFinish completes this reviewed recovery. Roll back restores its verified prior data. Abort releases an untouched replacement without restoring a safety copy.",
                    markup=False,
                )
            )
            for action in state["actions"]:
                label = {
                    "finish": "Finish recovery",
                    "rollback": "Roll back interrupted replacement",
                    "abort": "Abort untouched replacement",
                }.get(action)
                if label is None:
                    continue
                widgets.append(
                    Button(
                        label,
                        name=row["operation_id"],
                        classes=("backup-recover-" + action)
                        + " backup-restore-screen-button",
                    )
                )
        await listing.mount(*widgets)

    @on(Button.Pressed, "#backup-approve-subscriptions")
    def _approve_subscriptions(self, event):
        event.button.disabled = True
        self._run_subscription_approval(self.app, self._revision, event.button.name)

    @work(exclusive=True, thread=True, group="backup-subscriptions-review")
    def _run_subscription_approval(self, app, revision, generation):
        try:
            self.service.approve_subscriptions(generation)
            message = "Subscriptions approved. Radar also requires approved settings."
        except (OSError, ValueError, RuntimeError):
            message = (
                "Subscriptions approval unavailable. Review the current recovery again."
            )
        self._deliver(app, self._config_approval_done, revision, message)

    @on(Button.Pressed, "#backup-approve-config")
    def _approve_config(self, event):
        event.button.disabled = True
        self._run_config_approval(self.app, self._revision, event.button.name)

    @work(exclusive=True, thread=True, group="backup-config-review")
    def _run_config_approval(self, app, revision, generation):
        try:
            self.service.approve_config(generation)
            message = (
                "Settings approved. Workspace change tracking can run now; "
                "model-catalog auto-refresh runs from the next start. Server sync stays off."
            )
        except (OSError, ValueError, RuntimeError) as error:
            if str(error) == "config_review_changed":
                message = "Settings review unavailable: the current profile changed. Review it again."
            else:
                code = self.service.issue_code(error)
                message = f"Settings review unavailable: {self.service.issue_message(code)} ({code})"
        self._deliver(app, self._config_approval_done, revision, message)

    @on(Button.Pressed, "#backup-approve-speech")
    def _approve_speech(self, event):
        event.button.disabled = True
        self._run_speech_approval(self.app, self._revision, event.button.name)

    @work(exclusive=True, thread=True, group="backup-speech-review")
    def _run_speech_approval(self, app, revision, generation):
        self._owner_approval(
            app,
            revision,
            lambda: self.service.approve_speech(generation),
            "Speech review",
            "speech_review_changed",
            "Voices approved. Speech starts from the next start once the "
            "settings and model files are approved too.",
        )

    @on(Button.Pressed, "#backup-approve-models")
    def _approve_models(self, event):
        event.button.disabled = True
        self._run_models_approval(self.app, self._revision, event.button.name)

    @work(exclusive=True, thread=True, group="backup-models-review")
    def _run_models_approval(self, app, revision, generation):
        self._owner_approval(
            app,
            revision,
            lambda: self.service.approve_models(generation),
            "Model files review",
            "models_review_changed",
            "Model files approved. Speech starts from the next start once its "
            "other reviews are approved too.",
        )

    def _owner_approval(self, app, revision, approve, label, changed, done):
        """Run one Restored profiles owner review on its worker thread."""
        try:
            approve()
            message = done
        except (OSError, ValueError, RuntimeError) as error:
            if str(error) == changed:
                message = f"{label} unavailable: the current profile changed. Review it again."
            else:
                code = self.service.issue_code(error)
                message = f"{label} unavailable: {self.service.issue_message(code)} ({code})"
        self._deliver(app, self._config_approval_done, revision, message)

    @on(Button.Pressed, "#backup-approve-sync-identity")
    def _approve_sync_identity(self, event):
        if self._sync_identity_shown is None:
            return
        event.button.disabled = True
        self._run_sync_identity_approval(
            self.app, self._revision, dict(self._sync_identity_shown)
        )

    @work(exclusive=True, thread=True, group="backup-sync-identity-review")
    def _run_sync_identity_approval(self, app, revision, shown):
        try:
            self.service.approve_sync_identity(shown)
            message = (
                "Sync identity cleared and server sync approved. Prepare sync again: "
                + _PREPARE_SYNC_STEP
                + "; it registers this device as a new one."
            )
        except (OSError, ValueError, RuntimeError, sqlite3.Error) as error:
            code = self.service.issue_code(error)
            message = f"Sync identity review unavailable: {self.service.issue_message(code)} ({code})"
        self._deliver(app, self._config_approval_done, revision, message)

    def _config_approval_done(self, revision, message):
        if (
            not self.is_mounted
            or self._mode != "profiles"
            or revision != self._revision
        ):
            return
        self.query_one("#backup-message", Static).update(message)
        self._refresh_list(self.app, revision, "profiles")

    @on(Button.Pressed, ".backup-review-delete")
    def _review_delete(self, event):
        self._delete_copy_id = event.button.name
        self.query_one("#backup-delete-preview", Static).update(
            f"Delete recovery copy {self._delete_copy_id}. This permanently removes its retained archive and its later-rollback option."
        )
        self.query_one("#backup-delete-confirm", Checkbox).value = False
        self.query_one("#backup-delete-copy", Button).disabled = False

    @on(Button.Pressed, ".backup-review-rollback")
    def _select_rollback(self, event):
        self._invalidate()
        self._forget_later_credential_review()
        self._rollback_copy_id = event.button.name
        self.query_one("#backup-later-form").display = True
        self.query_one("#backup-later-preview", Static).update(
            "Selected recovery copy: " + self._rollback_copy_id
        )
        self.query_one("#backup-later-confirm", Checkbox).value = False
        self.query_one("#backup-later-form").scroll_visible(immediate=True)

    @on(Button.Pressed, "#backup-later-review")
    def _review_rollback(self):
        if self._requires_recovery_restart():
            self.query_one("#backup-message", Static).update(
                "Continue in recovery mode before reviewing later rollback."
            )
            return
        if self._rollback_copy_id is None:
            return
        target = typed_path(self._input("backup-later-target"))
        password = self._input("backup-copy-password")
        if not target.is_absolute() or not password:
            self.query_one("#backup-message", Static).update(
                "Select the current configuration and enter the old recovery-copy password."
            )
            return
        acknowledged = tuple(
            box.name
            for box in self.query(".backup-acknowledge-later-credential")
            if box.value
            and not box.disabled
            and box.name in self._later_review_codes_seen
        )
        if _RETAINED_CREDENTIAL_REVIEW in self._later_review_codes_seen:
            self._later_retention_accepted = _RETAINED_CREDENTIAL_REVIEW in acknowledged
        elif self._later_retention_accepted:
            acknowledged = (*acknowledged, _RETAINED_CREDENTIAL_REVIEW)
        self._requested_rollback_operation = None
        self._invalidate()
        self._preview_rollback(
            self.app,
            self._revision,
            self._rollback_copy_id,
            target,
            password.encode(),
            acknowledged,
        )
        self._clear_passwords()

    @work(exclusive=True, thread=True, group="backup-later-review")
    def _preview_rollback(
        self, app, revision, operation, target, password, acknowledged
    ):
        from tldw_chatbook.Backup_Recovery.capture import CaptureReviewRequired

        try:
            inventory = self.service.preview_backup((target,), options={})
            plan = self.service.preview_rollback(
                operation,
                old_password=password,
                target=inventory,
                acknowledged_credential_issues=acknowledged,
            )
            availability = self.service.replacement_capability(plan)
        except (OSError, ValueError, RuntimeError) as error:
            self._deliver(
                app,
                self._rollback_ready,
                revision,
                operation,
                None,
                self.service.issue_code(error),
                error.issues if isinstance(error, CaptureReviewRequired) else (),
            )
        else:
            self._deliver(
                app,
                self._rollback_ready,
                revision,
                operation,
                plan,
                None,
                (),
                availability,
            )

    def _rollback_ready(
        self, revision, operation, plan, issue, review_issues=(), availability=None
    ):
        if (
            not self.is_mounted
            or self._mode != "copies"
            or revision != self._revision
            or operation != self._rollback_copy_id
        ):
            return
        self._rollback_plan = plan
        self._rollback_availability = availability
        if issue:
            message = (
                "Rollback review refused: "
                + self.service.issue_message(issue)
                + f" ({issue})"
            )
        else:
            message = (
                f"Recovery copy: {operation}\nRestore: {plan.restore}\nRetire: {plan.retire}\nPreserve: {plan.preserve}\nIssues: {plan.issues}\n"
                "Re-enter the old archive password above and choose a new safety-copy password. Review and confirmation do not activate providers or scheduled work."
            )
            if availability is not None:
                available, reason = availability
                message += "\nAvailability: " + (
                    "available" if available else f"unavailable ({reason})"
                )
                # As the Replace restore review does: say why, not only the code.
                if not available:
                    message += "\n" + self.service.issue_message(reason)
        self.query_one("#backup-later-preview", Static).update(message)
        self.query_one("#backup-later-start", Button).disabled = (
            self._requires_recovery_restart()
            or plan is None
            or availability is not None
            and not availability[0]
        )
        codes = tuple(code for code in review_issues if code.startswith("credential_"))
        if codes:
            self._later_review_codes_seen = codes
            self.run_worker(
                self._show_later_credential_review(
                    revision, self._later_selection(), codes, pending=False
                ),
                exclusive=True,
                group="later-credential-review",
            )

    @on(Button.Pressed, "#backup-later-start")
    def _start_rollback(self):
        if self._requires_recovery_restart():
            self.query_one("#backup-message", Static).update(
                "Continue in recovery mode before reviewing later rollback."
            )
            return
        if self._rollback_availability is None or not self._rollback_availability[0]:
            reason = (
                self._rollback_availability[1]
                if self._rollback_availability is not None
                else "release_capability_unavailable"
            )
            self.query_one("#backup-message", Static).update(
                "Rollback unavailable: "
                + self.service.issue_message(reason)
                + f" ({reason})"
            )
            return
        old = self._input("backup-copy-password")
        new = self._input("backup-safety-password")
        if (
            self._rollback_copy_id is None
            or self._rollback_plan is None
            or not self.query_one("#backup-later-confirm", Checkbox).value
            or not old
            or not new
            or new != self._input("backup-safety-confirm")
        ):
            self.query_one("#backup-message", Static).update(
                "Confirm the reviewed consequences, re-enter the old password, and enter matching new safety-copy passwords."
            )
            return
        if len(new) < MIN_BACKUP_PASSWORD_LENGTH:
            self.query_one("#backup-message", Static).update(
                f"Safety-copy password must be at least {MIN_BACKUP_PASSWORD_LENGTH} characters."
            )
            return
        operation_id, plan = self._rollback_copy_id, self._rollback_plan
        self._rollback_selection = self._later_selection()
        self._invalidate()
        self._clear_passwords()
        self._start_rollback_operation(
            self.app,
            self._revision,
            operation_id,
            plan,
            old.encode(),
            new.encode(),
        )

    @work(exclusive=True, thread=True, group="backup-later-start")
    def _start_rollback_operation(
        self, app, revision, operation_id, plan, old_password, new_password
    ):
        try:
            operation = self.service.start_rollback(
                operation_id,
                plan,
                old_password=old_password,
                new_password=new_password,
            )
        except (OSError, ValueError, RuntimeError) as error:
            self._deliver(
                app,
                self._operation_start_ready,
                revision,
                "later_rollback",
                None,
                self.service.issue_code(error),
            )
        else:
            self._deliver(
                app,
                self._operation_start_ready,
                revision,
                "later_rollback",
                operation,
                None,
            )

    @on(Button.Pressed, "#backup-delete-copy")
    def _delete_copy(self):
        if (
            self._delete_copy_id is None
            or not self.query_one("#backup-delete-confirm", Checkbox).value
        ):
            self.query_one("#backup-message", Static).update(
                "Select the copy and acknowledge the deletion consequence first."
            )
            return
        try:
            self.service.start_delete_copy(self._delete_copy_id, user_selected=True)
        except (OSError, ValueError, RuntimeError) as error:
            self.query_one("#backup-message", Static).update(
                "Deletion refused: "
                + self.service.issue_message(self.service.issue_code(error))
                + f" ({self.service.issue_code(error)})"
            )
        self._delete_copy_id = None
        self.query_one("#backup-delete-copy", Button).disabled = True
        self._refresh_status()

    @on(Button.Pressed, ".backup-inspect-copy")
    def _inspect_copy(self, event):
        password = self._input("backup-copy-password")
        try:
            self.service.start_copy_inspection(
                event.button.name, password=password.encode()
            )
            self._clear_inspection()
            self._show_mode("inspect")
        except (OSError, ValueError, RuntimeError) as error:
            self.query_one("#backup-message", Static).update(
                "Inspection refused: "
                + self.service.issue_message(self.service.issue_code(error))
                + f" ({self.service.issue_code(error)})"
            )
        finally:
            self._clear_passwords()
        self._refresh_status()

    @on(Button.Pressed, ".backup-recover-finish")
    @on(Button.Pressed, ".backup-recover-rollback")
    @on(Button.Pressed, ".backup-recover-abort")
    def _recover(self, event):
        password = self._input("backup-copy-password")
        action = next(
            (
                name
                for name in ("finish", "rollback", "abort")
                if event.button.has_class("backup-recover-" + name)
            ),
            None,
        )
        if action is None:
            return
        try:
            self.service.start_recovery(
                event.button.name,
                action=action,
                rollback_password=password.encode()
                if password and action != "abort"
                else None,
            )
        except (OSError, ValueError, RuntimeError) as error:
            self.query_one("#backup-message", Static).update(
                "Recovery refused: "
                + self.service.issue_message(self.service.issue_code(error))
                + f" ({self.service.issue_code(error)})"
            )
        finally:
            self._clear_passwords()
        self._refresh_status()

    @on(Button.Pressed, ".backup-open-profile")
    def _open_profile(self, event):
        self.app.open_recovery_profile(event.button.name)

    def _input(self, identifier):
        return self.query_one("#" + identifier, Input).value

    def _options(self):
        credentials = self.query_one("#backup-credentials", Checkbox).value
        return {
            "data_groups": self.query_one(
                "#backup-data", BackupDataGroupSelector
            ).selection(),
            "external_roots": self.external_roots,
            "model_ids": tuple(
                value.strip()
                for value in self._input("backup-models").split(",")
                if value.strip()
            ),
            "temporary_media": self.query_one("#backup-temporary", Checkbox).value,
            "diagnostics": self.query_one("#backup-diagnostics", Checkbox).value,
            "allow_partial": self.query_one("#backup-partial", Checkbox).value,
            "credential_mode": "include" if credentials else "exclude",
            "acknowledged_credential_issues": tuple(
                box.name
                for box in self.query(".backup-acknowledge-credential")
                if credentials and box.value and box.name in self._review_codes_seen
            ),
            "encrypted": credentials
            or self.query_one("#backup-encrypted", Checkbox).value,
        }

    def _validate_password(self, options):
        password, repeated = (
            self._input("backup-password"),
            self._input("backup-password-confirm"),
        )
        if password != repeated:
            raise ValueError("Passwords must match.")
        if options["encrypted"] and not password:
            raise ValueError("Enter and confirm an encryption password.")
        if options["encrypted"] and len(password) < MIN_BACKUP_PASSWORD_LENGTH:
            raise ValueError(
                f"Encryption password must be at least {MIN_BACKUP_PASSWORD_LENGTH} characters."
            )
        if password and not options["encrypted"]:
            raise ValueError("Select encryption to use this password.")

    def _stop_restore_review_check(self):
        """Stop a voided Review's credential pass and clear its line.

        Code review item 5: the pass stops between copies. Its "Checking
        which credentials…" line no longer holds; a form edit says why
        (_form_changed), other invalidations and a mode switch say nothing
        (PR #4078 review r1).
        """
        if self._restore_review_cancel is not None:
            self._restore_review_cancel.set()
            self._restore_review_cancel = None
        if self._restore_review_checking_revision is not None:
            self._restore_review_checking_revision = None
            self.query_one("#backup-restore-preview", Static).update("")

    def _invalidate(self):
        self._revision += 1
        self._stop_restore_review_check()
        self._preview = self._reviewed = None
        self._fetch_removal = ()
        self.query_one("#backup-remove-plugin-downloads", Button).display = False
        self._backup_availability = None
        self.query_one("#backup-create", Button).disabled = True
        self._restore_plan = None
        self._restore_availability = None
        self._extraction_plan = None
        self.query_one("#backup-start-extraction", Button).disabled = True
        self.query_one("#backup-start-restore", Button).disabled = True
        self._rollback_plan = None
        self._rollback_availability = None
        self.query_one("#backup-later-start", Button).disabled = True
        self.query_one("#backup-later-confirm", Checkbox).value = False
        if self._mode == "create":
            # TASK-34100.16: every path that voids the review disables Create
            # (form edits, both pickers, a credential review), so the reason
            # is set here once; Review and Create overwrite it afterwards.
            self.query_one("#backup-message", Static).update(CREATE_NEEDS_REVIEW)

    @on(Input.Changed)
    @on(Checkbox.Changed)
    @on(Select.Changed)
    def _form_changed(self, event):
        if self.is_mounted:
            if event.control.id in {
                "backup-copy-password",
                "backup-safety-password",
                "backup-safety-confirm",
                "backup-later-confirm",
                "backup-media-confirm",
                *_SHOW_PASSWORD_GROUPS,
            }:
                return
            identifier = event.control.id or ""
            if identifier == "backup-restore-mode" or identifier.startswith(
                ("backup-target-config", "backup-restore-data-")
            ):
                self._restore_group_requirements = None
            # Re-review M1: an edit stops a Review in flight. Only a running
            # credential check is named as such.
            stopped = self._restore_review_running == self._revision
            checking = stopped and (
                self._restore_review_checking_revision == self._revision
            )
            self._invalidate()
            if stopped:
                self.query_one("#backup-restore-preview", Static).update(
                    "Stopped checking credentials because the form changed. "
                    "Choose Review restore again."
                    if checking
                    else "Review stopped because the form changed. "
                    "Choose Review restore again."
                )
            self._sync_replacement_host()
            if event.control.id == "backup-source":
                self._clear_inspection(dismiss_current=True)
                # TASK-34100.16 review: a pre-check message named the old path.
                self.query_one("#backup-message", Static).update("")
            if event.control.id == "backup-later-target":
                self._forget_later_credential_review()
            control = event.control
            is_password_input = (
                isinstance(control, Input) and control.id in _PASSWORD_INPUT_IDS
            )
            if (
                not control.has_class("backup-acknowledge-credential")
                and not is_password_input
            ):
                self._forget_credential_review()
            if (
                not control.has_class("backup-acknowledge-restore-credential")
                and not is_password_input
            ):
                self._forget_restore_credential_review()
            if control.has_class("backup-restore-data-group") or (
                isinstance(control, (Input, Select)) and not is_password_input
            ):
                self._forget_safety_scope()

    def _forget_safety_scope(self):
        self._safety_scope_seen = ()
        # TASK-40309: reviewed fetch-folder members to delete before planning.
        self._fetch_removal = ()
        self.query_one("#backup-safety-scope").display = False
        for box in self.query(".backup-safety-member"):
            box.value = False
            box.disabled = True

    def _later_selection(self):
        return self._rollback_copy_id, str(
            typed_path(self._input("backup-later-target"))
        )

    def _forget_later_credential_review(self):
        """Omission decisions belong to the selected copy and current target."""
        self._requested_rollback_operation = None
        self._rollback_selection = None
        self._later_review_codes_seen = ()
        self._later_retention_accepted = False
        self.query_one("#backup-later-credential-review").display = False
        for box in self.query(".backup-acknowledge-later-credential"):
            box.value = False
            box.disabled = True

    def _forget_restore_credential_review(self):
        """A rollback omission belongs to the unchanged replacement choices."""
        self._requested_restore_operation = None
        self._restore_review_codes_seen = ()
        self._reviewed_restore_codes = ()
        self._reviewed_restore_ticks = frozenset()
        self._restore_retention_accepted = False
        self._restore_locks_accepted = ()
        self.query_one("#backup-restore-credential-review").display = False
        for box in self.query(".backup-acknowledge-restore-credential"):
            box.value = False
            box.disabled = True

    def _forget_credential_review(self):
        """An omission decision belongs only to the source choices that failed."""
        self._requested_backup_operation = None
        self._review_codes_seen = ()
        for box in self.query(".backup-acknowledge-credential"):
            box.value = False
            box.disabled = True

    @on(Button.Pressed, "#backup-review")
    def _review(self):
        options = self._options()
        try:
            if options["data_groups"] == ():
                raise ValueError(
                    "Choose at least one data group, or select Everything."
                )
            self._validate_password(options)
            destination = typed_path(self._input("backup-destination"))
            if not destination.is_absolute() or (
                not self.config_paths and not self.include_known_profiles
            ):
                raise ValueError(
                    "Choose a full output path and at least one profile configuration."
                )
        except ValueError as error:
            self.query_one("#backup-message", Static).update(str(error))
            return
        self._invalidate()
        self.query_one("#backup-message", Static).update(
            "Discovering selected sources…"
        )
        self._preview_sources(
            self.app, self._revision, self.config_paths, destination, options
        )

    @work(exclusive=True, thread=True, group="backup-preview")
    def _preview_sources(self, app, revision, profiles, destination, options):
        try:
            preview = self.service.preview_backup_details(
                profiles,
                options=options,
                destination=destination,
                include_known_profiles=self.include_known_profiles,
            )
        except (OSError, ValueError, RuntimeError) as error:
            self._deliver(
                app, self._show_preview, revision, None, self.service.issue_code(error)
            )
        else:
            self._deliver(
                app,
                self._show_preview,
                revision,
                preview,
                (profiles, destination, options),
            )

    def _show_preview(self, revision, preview, reviewed):
        if not self.is_mounted or revision != self._revision:
            return
        if preview is None:
            self.query_one("#backup-message", Static).update(
                "Source review failed: "
                + self.service.issue_message(reviewed)
                + f" ({reviewed})"
            )
            return
        details = preview
        preview = details["inventory"]
        self._preview, self._reviewed = preview, reviewed
        self._backup_availability = details["availability"]
        self.query_one("#backup-profiles", Static).update(
            "Reviewed profile configurations:\n"
            + "\n".join(
                dict.fromkeys(
                    str(item.path)
                    for item in preview.items
                    if item.owner == "config" and item.path is not None
                )
            )
        )
        whole_profile = details.get("whole_profile", True)
        coverage = "Complete" if preview.complete else "Partial"
        rows = [
            f"{coverage} coverage — whole profile"
            if whole_profile
            else f"{coverage} selected coverage",
            "Archive classification: Complete"
            if details["complete"]
            else (
                "Archive classification: Partial — acknowledged"
                if reviewed[2]["allow_partial"]
                else "Archive classification: Partial — acknowledgement required to Create"
            ),
            details["maintenance"],
        ]
        if "effective_groups" in details:
            rows.extend(
                self._group_review_rows(
                    details.get("requested_groups"),
                    details["effective_groups"],
                    details.get("required_groups", ()),
                )
            )
        if not whole_profile:
            rows.append(
                "Coverage applies to the selected groups, not the whole profile."
            )
        available, reason = self._backup_availability
        rows.append(
            "Availability: " + ("available" if available else f"unavailable ({reason})")
        )
        rows.extend(
            f"Volume {row['path']}: {row['required_bytes']} bytes required; {row['available_bytes']} bytes available"
            for row in details["capacity"]
        )
        if details["credential_mode"] == "include":
            rows.append(
                "Supported credential coverage is checked during capture. Any unavailable scopes require a new explicit review."
            )
        elif any(
            item.owner == "personal_context.repository" and item.status == "included"
            for item in preview.items
        ):
            rows.append(self.service.issue_message("personal_context_backup_key_excluded"))
        excluded_control_count = 0
        for item in preview.items:
            if _is_transient_or_control_exclusion(item):
                excluded_control_count += 1
                continue
            rows.append(
                f"{item.owner}: {item.status}" + (f" — {item.path}" if item.path else "")
            )
        if excluded_control_count:
            noun = "file" if excluded_control_count == 1 else "files"
            rows.append(
                f"Excluded automatically: {excluded_control_count} transient/control {noun}"
            )
        rows.extend(
            # TASK-40132/40134: refused live plugins and a Personal Context first
            # link in flight say why and what to do.
            f"{issue}: {self.service.issue_message(issue)}"
            if issue
            in {"plugin_writers_active", "personal_context_first_link_in_progress"}
            else issue
            for issue in preview.issues
        )
        self.query_one("#backup-coverage", Static).update("\n".join(rows))
        blocked = create_unavailable_reason(
            complete=details["complete"],
            allow_partial=reviewed[2]["allow_partial"],
            capacity=details["capacity"],
            available=available,
            unavailable_message=(
                ""
                if available
                else self.service.issue_message(reason) + f" ({reason})"
            ),
            destination=reviewed[1],
        )
        self.query_one("#backup-create", Button).disabled = blocked is not None
        # TASK-34100.16: a disabled Create says why on the line above it.
        self.query_one("#backup-message", Static).update(
            blocked
            or "Review the displayed coverage. Backup pauses writers for capture, then resumes them before packaging."
        )

    @on(Button.Pressed, "#backup-create")
    def _create(self):
        if self._preview is None or self._reviewed is None:
            return
        if self._backup_availability is None or not self._backup_availability[0]:
            reason = (
                self._backup_availability[1]
                if self._backup_availability is not None
                else "release_capability_unavailable"
            )
            self.query_one("#backup-message", Static).update(
                "Backup unavailable: "
                + self.service.issue_message(reason)
                + f" ({reason})"
            )
            return
        profiles, destination, options = self._reviewed
        try:
            self._validate_password(options)
            password = (
                self._input("backup-password").encode()
                if options["encrypted"]
                else None
            )
        except ValueError as error:
            self.query_one("#backup-message", Static).update(
                str(error)
                or "Backup could not start. Review the source selection and output path again."
            )
            self._clear_passwords()
            return
        approved_scope = self._preview.scope_digest
        self._invalidate()
        # TASK-34100.16 review: pressing Create voids the review, so say how
        # Create comes back (true through the run and after it ends).
        self.query_one("#backup-message", Static).update(CREATE_STARTED)
        self._clear_passwords()
        self._start_backup_operation(
            self.app,
            self._revision,
            profiles,
            approved_scope,
            destination,
            options,
            password,
        )

    @work(exclusive=True, thread=True, group="backup-create-start")
    def _start_backup_operation(
        self,
        app,
        revision,
        profiles,
        approved_scope,
        destination,
        options,
        password,
    ):
        try:
            operation = self.service.start_backup(
                profiles,
                approved_scope,
                destination,
                options=options,
                password=password,
                include_known_profiles=self.include_known_profiles,
            )
        except (OSError, ValueError, RuntimeError) as error:
            self._deliver(
                app,
                self._operation_start_ready,
                revision,
                "backup",
                None,
                self.service.issue_code(error),
            )
        else:
            self._deliver(
                app,
                self._operation_start_ready,
                revision,
                "backup",
                operation,
                None,
            )

    @on(Input.Submitted, "#backup-source")
    def _submit_source(self):
        """Enter in the archive field inspects it, like the Inspect button."""
        if self._mode == "inspect":
            self._inspect()

    @on(Button.Pressed, "#backup-inspect")
    def _inspect(self):
        source = typed_path(self._input("backup-source"))
        if not source.is_absolute():
            self.query_one("#backup-message", Static).update(
                "Choose a full archive path."
            )
            return
        problem = archive_source_problem(source)
        if problem is not None:
            # A config.toml or a folder: say what it is instead of letting
            # the archive reader fail as backup_operation_failed.
            self.query_one("#backup-message", Static).update(problem)
            self._clear_passwords()
            return
        password = self._input("backup-inspect-password")
        try:
            self.service.start_inspection(
                source, password=password.encode() if password else None
            )
            self._clear_inspection()
        except (OSError, ValueError, RuntimeError):
            self.query_one("#backup-message", Static).update(
                "Inspection could not start. Another recovery operation may still be running."
            )
        finally:
            self._clear_passwords()
        self._refresh_status()

    def _clear_inspection(self, *, dismiss_current=False):
        self._forget_restore_credential_review()
        self._forget_safety_scope()
        if dismiss_current:
            current = self.service.current()
            self._dismissed_inspection_id = (
                current["operation_id"]
                if current is not None
                else self._inspection_id or self._summary_requested
            )
        self._inspection_id = self._inspection_summary = self._summary_requested = None
        self._restore_group_requirements = None
        self.query_one("#backup-inspection-summary", Static).update(
            "Inspect the selected archive before reviewing a restore."
        )
        self._restore_plan = None
        self.query_one("#backup-restore-form").display = False
        self._extraction_plan = None
        self.query_one("#backup-inert-form").display = False
        self.query_one("#backup-start-extraction", Button).disabled = True
        self.query_one("#backup-start-restore", Button).disabled = True

    def _refresh_status(self):
        current = self.service.current()
        if current is None:
            return
        result = current["result"]
        if (
            current["kind"].startswith("inspect")
            and current["state"] == "succeeded"
            and self._summary_requested != current["operation_id"]
            and self._dismissed_inspection_id != current["operation_id"]
        ):
            self._summary_requested = current["operation_id"]
            self._load_summary(self.app, self._summary_requested)
        label = result_label(
            archive_verified=bool(result.get("archive_verified")),
            restoration_validated=bool(result.get("restoration_validated")),
            opened=bool(result.get("opened_successfully")),
            needs_setup=bool(result.get("needs_setup")),
        )
        phase = current["phase"].replace("_", " ")
        if current["state"] == "succeeded" and result.get("inert_extracted"):
            label = "Inert files extracted"
        if current["state"] == "running":
            if self._running_operation_id != current["operation_id"]:
                self._running_operation_id = current["operation_id"]
                self._running_started_monotonic = time.monotonic()
            started = (
                time.monotonic()
                if self._running_started_monotonic is None
                else self._running_started_monotonic
            )
            elapsed = max(0, int(time.monotonic() - started))
            header = f"{current['state'].capitalize()}: {phase} ({elapsed}s)"
        else:
            self._running_operation_id = None
            self._running_started_monotonic = None
            header = f"{current['state'].capitalize()}: {phase}"
        text = (
            label
            if current["state"] == "succeeded" and label != "Not verified"
            else header
        )
        if result.get("path"):
            text += "\n" + str(result["path"])
        if result.get("profile_id"):
            text += "\nProfile: " + result["profile_id"]
        if result.get("journal_operation_id"):
            text += "\nRecovery operation: " + result["journal_operation_id"]
        if result.get("pause_refusal"):
            # TASK-43700: what the app named when it refused to pause.
            text += "\n" + result["pause_refusal"]
        if current["issues"]:
            text += "\n" + "\n".join(
                self.service.issue_message(code) + f" ({code})"
                for code in current["issues"]
            )
        review_issues = tuple(current.get("review_issues", ()))
        if review_issues:
            text += "\nReview: " + ", ".join(review_issues)
            codes = tuple(
                code for code in review_issues if code.startswith("credential_")
            )
            if (
                current["kind"] == "backup"
                and current["operation_id"] == self._requested_backup_operation
                and codes
                and codes != self._review_codes_seen
            ):
                self._review_codes_seen = codes
                self.run_worker(
                    self._show_credential_review(codes),
                    exclusive=True,
                    group="backup-credential-review",
                )
            if (
                current["kind"] == "restore"
                and current["operation_id"] == self._requested_restore_operation
                and codes
                # Once per Start: a second one can stop on the same codes, and
                # the list has to say so.
                and (
                    codes != self._restore_review_codes_seen
                    or current["operation_id"] != self._restore_review_listed
                )
            ):
                self._restore_review_codes_seen = codes
                self.run_worker(
                    self._show_restore_credential_review(
                        current["operation_id"],
                        codes,
                        installs_keys=current.get("result", {}).get(
                            "personal_context_keys_installed"
                        )
                        is True,
                    ),
                    exclusive=True,
                    group="restore-credential-review",
                )
            if (
                current["kind"] == "later_rollback"
                and current["operation_id"] == self._requested_rollback_operation
                and self._rollback_selection == self._later_selection()
                and self._mode == "copies"
                and codes
                and codes != self._later_review_codes_seen
            ):
                self._later_review_codes_seen = codes
                self.run_worker(
                    self._show_later_credential_review(
                        self._revision, self._rollback_selection, codes, pending=True
                    ),
                    exclusive=True,
                    group="later-credential-review",
                )
        # Compare before updating: `Static.update` ends in
        # `refresh(layout=True)` by default, so the 5 Hz poll laid the
        # screen out five times a second to repaint an unchanged string
        # (tier-2 review S19). `SchedulesWorkbench._update_static_content`
        # is the same rule. `Button.disabled` below needs no guard -- it is
        # a reactive and Textual already drops a same-value write.
        status = self.query_one("#backup-status", Static)
        repaint_static(status, text, layout=True)
        self.query_one("#backup-cancel", Button).disabled = (
            current["state"] != "running"
        )
        if (
            current["state"] != "running"
            and self._last_terminal != current["operation_id"]
        ):
            self._last_terminal = current["operation_id"]
            if self._mode == "create" and current["kind"] == "backup":
                message_widget = self.query_one("#backup-message", Static)
                shown = str(message_widget.content)
                if shown in (
                    CREATE_STARTED,
                    "Cancellation requested; waiting for a safe stopping point.",
                ):
                    repaint_static(
                        message_widget,
                        CREATE_FINISHED_OK
                        if current["state"] == "succeeded"
                        else CREATE_FINISHED_FAILED,
                        layout=True,
                    )
            if self._mode in ("copies", "profiles"):
                self._refresh_list(self.app, self._revision, self._mode)
            elif self._mode == "media" and current["kind"] == "recovered_media":
                self._revision += 1
                self._load_media(self.app, self._revision, self._media_offset)

    @_quiet_when_leaving
    async def _show_credential_review(self, codes):
        self._invalidate()
        area = self.query_one("#backup-credential-review", Vertical)
        await area.remove_children()
        await area.mount(
            Static(
                "Capture found these unavailable credential scopes. Review each omission, then review coverage again.",
                markup=False,
            )
        )
        for code in codes:
            label = "Acknowledge omission: " + code
            if code.startswith("credential_personal_context_link_keys_excluded:"):
                label += " — " + self.service.issue_message(code.split(":", 1)[0])
            await area.mount(
                Checkbox(
                    Text(label), name=code, classes="backup-acknowledge-credential"
                )
            )

    @_quiet_when_leaving
    async def _show_reviewed_restore_credentials(self, revision, credentials):
        """List Review's credential findings, before anything is written.

        TASK-34100.16.1.3: each row names the credential (kind, purpose and
        server or service, never its value) under its cause. A tick reads
        back as an acknowledgement on the next Review, as the after-failure
        review's do. Ticks survive a Review that finds the same credentials,
        and since review r2 (vr2-N1) a rebuilt list keeps the ticks of the
        credentials it still lists; a cause with several rows gets one
        control that ticks them all.
        """
        from tldw_chatbook.Backup_Recovery.credential_review import (
            safety_copy_acknowledgements,
        )

        # A confirmed Start or a Review that could not check may have replaced it.
        self._head_restore_credentials()
        if credentials.unavailable is not None:
            # Not checked is not "found nothing": the list and its ticks stay.
            # Encrypted retention and locked Personal Context are not Review's
            # findings, so their own text still applies.
            if safety_copy_acknowledgements(self._restore_review_codes_seen):
                self._head_restore_credentials(
                    "The last Review could not check credentials, so this list is "
                    "from an earlier check, and nothing has been changed yet. The "
                    "safety copy checks them when you confirm, and stops before "
                    "replacing anything if one needs your review. Tick each one you "
                    "accept, then choose Review restore again."
                )
            return
        codes = credentials.codes
        area = self.query_one("#backup-restore-credential-review", Vertical)
        mounted = self._reviewed_restore_boxes(area)
        if (
            codes
            and codes == self._reviewed_restore_codes == self._restore_review_codes_seen
            and set(mounted) == set(codes)
        ):
            return
        if not codes:
            # Whoever listed them, Review or a stopped safety copy: a box left
            # ticked here is refused on every later Review. Encrypted retention
            # and locked Personal Context are not Review's findings and stay.
            if safety_copy_acknowledgements(self._restore_review_codes_seen):
                await area.remove_children()
                area.display = False
                self._restore_review_codes_seen = ()
            self._reviewed_restore_codes = ()
            self._reviewed_restore_ticks = frozenset()
            return
        if mounted:
            # Only ticks the last recorded list still reads back carry over.
            self._reviewed_restore_ticks = frozenset(
                name
                for name, ticked in mounted.items()
                if ticked and name in self._restore_review_codes_seen
            )
        kept = self._reviewed_restore_ticks
        # Review r2 (cr2-F1): the codes are recorded only once their boxes are
        # mounted. Recorded before the await below, a revision bump during it
        # (a rollback-password keystroke, or a second Review) left the area
        # empty with the codes kept, and every later Review returned early:
        # nothing to tick, Start held for good. The ticks wait in
        # ``_reviewed_restore_ticks`` for the next rebuild.
        self._reviewed_restore_codes = self._restore_review_codes_seen = ()
        await area.remove_children()
        if not self.is_mounted or revision != self._revision:
            return
        area.display = True
        widgets = [
            self._restore_credential_heading(
                # Review r1: none of these causes can be fixed on this screen
                # (Review does not read a keychain unlocked now), so the only way
                # on here is to check.
                "Before replacing anything, the safety copy was checked, and nothing "
                "has been changed yet. These credentials need your review, each "
                "under its cause. The replacement goes ahead only once each one is "
                "checked (Check all ticks every row under a cause): check them, "
                "then choose Review restore again."
            )
        ]
        causes = {}
        for row in credentials.rows:
            causes.setdefault((row.code.split(":", 1)[0], row.cause), []).append(row)
        for (code, cause), listed in causes.items():
            # The cause with its code, as the screen's other refusals show one.
            widgets.append(Static(f"{cause} ({code})", markup=False))
            if len(listed) > 1:
                widgets.append(
                    Button(
                        Text(f"Check all {len(listed)} listed under this cause"),
                        name=code,
                        classes="backup-acknowledge-restore-cause "
                        "backup-restore-screen-button",
                    )
                )
            widgets.extend(
                Checkbox(
                    Text(
                        (
                            "Replace, though a rollback cannot write back: "
                            if row.kept
                            else "Replace without: "
                        )
                        + row.label
                    ),
                    value=row.code in kept,
                    name=row.code,
                    classes="backup-acknowledge-restore-credential",
                )
                for row in listed
            )
        await area.mount(*widgets)
        if (
            self.is_mounted
            and area.display
            and set(self._reviewed_restore_boxes(area)) == set(codes)
        ):
            self._reviewed_restore_codes = self._restore_review_codes_seen = codes

    @staticmethod
    def _restore_credential_heading(text):
        """The text over a credential list; ``name`` keeps the list's own."""
        return Static(
            text, name=text, markup=False, classes="backup-restore-credential-heading"
        )

    def _head_restore_credentials(self, text=None):
        """Replace the text over the listed boxes, or put the list's own back."""
        for heading in self.query(".backup-restore-credential-heading").results(Static):
            heading.update(text or heading.name)

    @staticmethod
    def _reviewed_restore_boxes(area):
        """Each mounted acknowledgement box's code and whether it is ticked."""
        return {
            box.name: box.value
            for box in area.query(".backup-acknowledge-restore-credential")
        }

    @on(Button.Pressed, ".backup-acknowledge-restore-cause")
    def _check_restore_cause(self, event):
        """Tick every row Review lists under one cause (review r2, vr2-N1).

        Like ticking each row, this acknowledges nothing until the next
        Review reads the ticks back; Start stays held until then.
        """
        cause = event.button.name
        for box in self.query(".backup-acknowledge-restore-credential"):
            if (
                box.name in self._reviewed_restore_codes
                and box.name.split(":", 1)[0] == cause
                and not box.disabled
            ):
                box.value = True

    @_quiet_when_leaving
    async def _show_restore_credential_review(
        self, operation, codes, *, installs_keys=False
    ):
        if (
            operation != self._requested_restore_operation
            or codes != self._restore_review_codes_seen
        ):
            return
        self._restore_review_listed = operation
        self._invalidate()
        area = self.query_one("#backup-restore-credential-review", Vertical)
        await area.remove_children()
        if (
            operation != self._requested_restore_operation
            or codes != self._restore_review_codes_seen
        ):
            return
        area.display = True
        # This list is the stop's, not Review's: the next Review rebuilds it.
        self._reviewed_restore_codes = ()
        retention = codes == (_RETAINED_CREDENTIAL_REVIEW,)
        # TASK-41124: the only retained credential is a key this restore installs.
        installs_keys = retention and installs_keys
        locked = all(code.startswith(_PERSONAL_CONTEXT_LOCKED) for code in codes)
        await area.mount(
            self._restore_credential_heading(
                # TASK-40136: told before anything is written.
                "Personal Context will be restored but stay locked. Nothing has been "
                "written yet. Acknowledge each case, then review restore again."
                if locked
                else "This restore installs Personal Context's key itself; a copy also "
                "stays in the encrypted archive. No replacement was published. "
                "Accept encrypted retention, enter a new rollback password, "
                "and review restore again."
                if installs_keys
                else "Some incoming credentials need manual recovery and will remain in the encrypted archive. "
                "No replacement was published. Accept encrypted retention, enter a new rollback password, "
                "and review restore again."
                if retention
                else "The safety copy found credentials that need your review. No replacement was published. "
                "In Recovery copies, choose Abort untouched replacement. Then return here, "
                "review each one, enter a new rollback password, and review restore again."
            ),
            *(
                Checkbox(
                    Text(
                        "Acknowledge: "
                        + self.service.issue_message(
                            code.removeprefix("credential_").split(":profile:", 1)[0]
                        )
                        if locked
                        else "Accept encrypted retention"
                        if installs_keys
                        else "Accept encrypted manual retention"
                        if retention
                        else "Acknowledge: " + code
                    ),
                    name=code,
                    classes="backup-acknowledge-restore-credential",
                )
                for code in codes
            ),
        )

    @_quiet_when_leaving
    async def _show_later_credential_review(
        self, revision, selection, codes, *, pending
    ):
        if (
            not self.is_mounted
            or self._mode != "copies"
            or revision != self._revision
            or selection != self._later_selection()
            or codes != self._later_review_codes_seen
        ):
            return
        self._invalidate()
        revision = self._revision
        area = self.query_one("#backup-later-credential-review", Vertical)
        await area.remove_children()
        if (
            not self.is_mounted
            or self._mode != "copies"
            or revision != self._revision
            or selection != self._later_selection()
            or codes != self._later_review_codes_seen
        ):
            return
        area.display = True
        retention = codes == (_RETAINED_CREDENTIAL_REVIEW,)
        await area.mount(
            Static(
                (
                    "Some credentials need manual recovery and will remain in the encrypted archive. "
                    "No later rollback was published. Accept encrypted retention. "
                    if retention
                    else "The new safety copy found credentials that need your review. No later rollback was published. "
                    "Choose Abort untouched replacement above. "
                    if pending
                    else "Review these unavailable credential scopes. "
                )
                + (
                    "Re-enter the old copy password and review later rollback again."
                    if retention
                    else "Then select each one you accept, re-enter the old copy password, and review later rollback again."
                ),
                markup=False,
            ),
            *(
                Checkbox(
                    Text(
                        "Accept encrypted manual retention"
                        if retention
                        else "Acknowledge: " + code
                    ),
                    name=code,
                    classes="backup-acknowledge-later-credential",
                )
                for code in codes
            ),
        )

        if pending and self._mode == "copies" and selection == self._later_selection():
            # The omission review invalidated the terminal poll's earlier list.
            self._refresh_list(self.app, self._revision, "copies")

    def _leaving(self, app):
        """Whether a widget is missing because this screen or the app is going.

        ``_pruning`` is set before a leaving screen loses its first widget;
        ``is_attached`` changes only after the last one and ``is_mounted`` never
        (TASK-49467). ``_exit`` is set by App.exit() at once and ``_closing``
        when shutdown begins (Textual 8, read from its source).
        """
        return self._pruning or app._exit or app._closing

    def _deliver(self, app, callback, *args):
        """Discard a read-only preview after its view or application exits."""
        if not self.is_mounted or not app.is_running:
            return
        try:
            app.call_from_thread(callback, *args)
        except RuntimeError:
            if app.is_running:
                raise
        except (QueryError, MountError):
            # TASK-45308: the callback awaits widget work, so the screen can
            # close or the app exit under it; call_from_thread re-raises the
            # callback's own error here. A live screen's layout bug still
            # raises.
            if not self._leaving(app):
                raise

    @work(exclusive=True, thread=True, group="backup-summary")
    def _load_summary(self, app, operation):
        try:
            summary = self.service.summary(operation)
        except (OSError, ValueError, RuntimeError):
            self._deliver(app, self._summary_ready, operation, None)
        else:
            self._deliver(app, self._summary_ready, operation, summary)

    async def _summary_ready(self, operation, summary):
        if not self.is_mounted or operation != self._summary_requested:
            return
        if summary is None:
            self.query_one("#backup-inspection-summary", Static).update(
                "Archive summary could not be verified. Inspect the archive again."
            )
            return
        rows = [
            "Archive verified",
            f"Files: {summary['file_count']} · Payload bytes: {summary['payload_bytes']}",
            f"Consistency: {summary['consistency']}",
            f"Credentials: {summary['credential_policy']}",
            "Contents: " + ", ".join(summary["owner_labels"]),
            "Required capabilities: " + ", ".join(summary["required_capabilities"]),
        ]
        rows.extend(
            f"Excluded {key}: {reason}" for key, reason in summary["exclusions"]
        )
        rows.extend(summary["report"])
        scope = summary.get("group_scope")
        if scope is not None:
            rows.append(
                "Coverage: whole profile"
                if scope["whole_profile"]
                else "Coverage: selected groups, not the whole profile"
            )
        else:
            rows.append("Restore scope: all available archived groups")
        rows.extend(
            f"Data group: {group['label']} · {group['file_count']} files · {group['payload_bytes']} bytes"
            for group in summary.get("data_groups", ())
        )
        self.query_one("#backup-inspection-summary", Static).update("\n".join(rows))
        await self.query_one(
            "#backup-restore-data", BackupDataGroupSelector
        ).set_groups(summary.get("data_groups", ()))
        slots = self.query_one("#backup-destination-slots", Vertical)
        await slots.remove_children()
        for index, slot in enumerate(summary["destination_slots"]):
            await slots.mount(
                Static(
                    slot["label"]
                    + (
                        " — new local folder"
                        if slot["kind"] == "profile_base"
                        else " — independent content"
                    ),
                    id=f"backup-root-label-{index}",
                    markup=False,
                ),
                Input(
                    placeholder="Absolute local directory",
                    id=f"backup-root-{index}",
                    classes="backup-restore-screen-input",
                ),
            )
        for index, profile in enumerate(summary["profile_ids"]):
            await slots.mount(
                Static(
                    f"Profile {index + 1} — new display name (isolated restore)",
                    markup=False,
                ),
                Input(
                    placeholder="Required new profile display name",
                    id=f"backup-profile-name-{index}",
                    classes="backup-restore-screen-input",
                ),
            )
        for index, profile in enumerate(summary["profile_ids"]):
            if index:
                await slots.mount(
                    Static(
                        f"Profile {index + 1} — existing configuration to replace",
                        markup=False,
                    ),
                    Input(
                        placeholder="Existing local config.toml",
                        id=f"backup-target-config-{index}",
                        classes="backup-restore-screen-input",
                    ),
                )
        self._sync_replacement_host()
        groups = self.query_one("#backup-inert-groups", Vertical)
        await groups.remove_children()
        for index, group in enumerate(summary["dependency_groups"]):
            await groups.mount(
                Checkbox(
                    Text(
                        f"{group['label']}: {group['file_count']} files · {group['payload_bytes']} bytes"
                        + (
                            "\nExamples: " + ", ".join(group["sample_files"])
                            if group["sample_files"]
                            else " — no file content"
                        )
                    ),
                    id=f"backup-inert-group-{index}",
                    disabled=group["file_count"] == 0,
                )
            )
        if not self.is_mounted or operation != self._summary_requested:
            return
        self._inspection_id, self._inspection_summary = operation, summary
        self._restore_group_requirements = None
        self._sync_replacement_host()
        self.query_one("#backup-restore-form").display = self._mode == "inspect"
        self.query_one("#backup-inert-form").display = self._mode == "inspect"

    @on(Button.Pressed, "#backup-review-extraction")
    def _review_extraction(self):
        if self._inspection_id is None:
            return
        groups = tuple(
            group["group_id"]
            for index, group in enumerate(self._inspection_summary["dependency_groups"])
            if self.query_one(f"#backup-inert-group-{index}", Checkbox).value
        )
        destination = typed_path(self._input("backup-inert-destination"))
        if not groups or not destination.is_absolute():
            self.query_one("#backup-inert-preview", Static).update(
                "Select at least one group and a new absolute directory."
            )
            return
        self._invalidate()
        self._preview_extraction(
            self.app, self._revision, self._inspection_id, groups, destination
        )

    @work(exclusive=True, thread=True, group="backup-extraction-preview")
    def _preview_extraction(self, app, revision, inspection, groups, destination):
        try:
            operation = self.service.start_extraction_preview(
                inspection, group_ids=groups, destination=destination
            )
            status = self.service.wait(operation)
            plan = status["result"].get("plan")
            issue = (
                ", ".join(status["issues"]) if status["state"] != "succeeded" else None
            )
        except (OSError, ValueError, RuntimeError) as error:
            plan, issue = None, self.service.issue_code(error)
        self._deliver(app, self._extraction_ready, revision, inspection, plan, issue)

    def _extraction_ready(self, revision, inspection, plan, issue):
        if (
            not self.is_mounted
            or revision != self._revision
            or inspection != self._inspection_id
        ):
            return
        self._extraction_plan = plan
        self.query_one("#backup-start-extraction", Button).disabled = plan is None
        text = (
            "Extraction review refused: "
            + self.service.issue_message(issue)
            + f" ({issue})"
        )
        if plan is not None:
            text = (
                f"Inert extraction to {plan.destination}\n"
                f"Groups: {', '.join(plan.group_ids)}\n"
                f"Files: {len(plan.files)} · Payload: {plan.payload_bytes} bytes\n"
                f"Examples: {', '.join(row.relative_path for row in plan.files[:3])}\n"
                f"Unselected dependencies: {plan.unselected_dependencies}"
            )
        self.query_one("#backup-inert-preview", Static).update(text)

    @on(Button.Pressed, "#backup-start-extraction")
    def _start_extraction(self):
        if self._inspection_id is None or self._extraction_plan is None:
            return
        try:
            self.service.start_extraction(self._inspection_id, self._extraction_plan)
        except (OSError, ValueError, RuntimeError) as error:
            self.query_one("#backup-inert-preview", Static).update(
                "Extraction could not start: "
                + self.service.issue_message(self.service.issue_code(error))
                + f" ({self.service.issue_code(error)})"
            )
        self._invalidate()
        self._refresh_status()

    @on(Button.Pressed, "#backup-review-restore")
    def _review_restore(self):
        if self._inspection_id is None:
            return
        if self._restore_review_running == self._revision:
            # Code review item 5: nothing changed since this Review started,
            # and it is still running; a second one would only repeat it.
            return
        data_groups = self.query_one(
            "#backup-restore-data", BackupDataGroupSelector
        ).selection()
        if data_groups == ():
            self.query_one("#backup-message", Static).update(
                "Choose at least one data group, or select Everything."
            )
            return
        mode = self.query_one("#backup-restore-mode", Select).value
        if mode == "replace" and self._requires_recovery_restart():
            self.query_one("#backup-message", Static).update(
                "Continue in recovery mode before reviewing replacement."
            )
            return
        destinations = {}
        for index, slot in enumerate(self._inspection_summary["destination_slots"]):
            if not self._restore_slot_selected(slot):
                continue
            if mode == "replace" and slot["kind"] == "profile_base":
                continue
            path = typed_path(self._input(f"backup-root-{index}"))
            if not path.is_absolute():
                self.query_one("#backup-message", Static).update(
                    "Choose an absolute local directory for every destination."
                )
                return
            destinations[slot["logical_id"]] = path
        names = {
            profile: self._input(f"backup-profile-name-{index}").strip()
            for index, profile in enumerate(self._inspection_summary["profile_ids"])
            if self._input(f"backup-profile-name-{index}").strip()
        }
        if mode == "isolated" and set(names) != set(
            self._inspection_summary["profile_ids"]
        ):
            self.query_one("#backup-message", Static).update(
                "Enter a new display name for every profile."
            )
            return
        target = {}
        if mode == "replace":
            for index, profile in enumerate(self._inspection_summary["profile_ids"]):
                identifier = "backup-target-config" + (f"-{index}" if index else "")
                path = typed_path(self._input(identifier))
                if not path.is_absolute():
                    self.query_one("#backup-message", Static).update(
                        "Choose the existing local profile configuration to replace."
                    )
                    return
                target[profile] = path
        bases = {
            slot["logical_id"]: destinations[slot["logical_id"]]
            for slot in self._inspection_summary["destination_slots"]
            if slot["kind"] == "profile_base" and mode == "isolated"
        }
        external = {
            slot["logical_id"]: destinations[slot["logical_id"]]
            for slot in self._inspection_summary["destination_slots"]
            if slot["kind"] == "external_root" and self._restore_slot_selected(slot)
        }
        setup_parent = None
        if mode == "replace" and self._restore_setup_required():
            setup_parent = typed_path(self._input("backup-setup-parent"))
            if not setup_parent.is_absolute():
                self.query_one("#backup-message", Static).update(
                    self.service.issue_message("restore_setup_parent_required")
                )
                return
        displayed_groups = self._effective_restore_groups()
        acknowledged = tuple(
            box.name
            for box in self.query(".backup-acknowledge-restore-credential")
            if (mode == "replace" or box.name.startswith(_PERSONAL_CONTEXT_LOCKED))
            and box.value
            and box.name in self._restore_review_codes_seen
        )
        if _RETAINED_CREDENTIAL_REVIEW in self._restore_review_codes_seen:
            self._restore_retention_accepted = (
                _RETAINED_CREDENTIAL_REVIEW in acknowledged
            )
        elif mode == "replace" and self._restore_retention_accepted:
            acknowledged = (*acknowledged, _RETAINED_CREDENTIAL_REVIEW)
        locked = tuple(
            code
            for code in self._restore_review_codes_seen
            if code.startswith(_PERSONAL_CONTEXT_LOCKED)
        )
        current = self.service.current()
        if (
            self._restore_review_codes_seen
            and current is not None
            and current["operation_id"] == self._requested_restore_operation
            and current["state"] != "running"
            and self._restore_review_codes_seen
            == tuple(
                code
                for code in current.get("review_issues", ())
                if code.startswith("credential_")
            )
        ):
            # PR #4078 review r1: this Review answers the refused or stopped
            # Start. Its operation stays current(), and Review's own list, or
            # finding nothing, replaces the codes the poll compares, so the
            # poll would re-deliver them and void this Review on every tick.
            # What this Review finds still holds Start. Review r2: only that
            # Start, once ended, and only for the codes it asked about; boxes
            # left from an earlier Start must not untrack one still running.
            self._requested_restore_operation = None
        if locked:
            self._restore_locks_accepted = tuple(
                code for code in acknowledged if code in locked
            )
        else:
            # TASK-34100.16.1.3 review r1: Review's credential list replaces
            # the locked cases' boxes; their ticks carry on, as an accepted
            # retention does, so the two lists cannot undo each other.
            acknowledged = (
                *acknowledged,
                *(
                    code
                    for code in self._restore_locks_accepted
                    if code not in acknowledged
                ),
            )
        self._invalidate()
        cancel = self._restore_review_cancel = Event()
        self._restore_review_running = self._revision
        # Re-review M1: no earlier Review's text stays under this one.
        self.query_one("#backup-restore-preview", Static).update(
            "Reviewing the restore…"
        )
        self._preview_restore(
            self.app,
            self._revision,
            self._inspection_id,
            mode,
            (bases, external, setup_parent),
            names,
            target,
            acknowledged,
            tuple(
                box.name
                for box in self.query(".backup-safety-member")
                if mode == "replace"
                and box.value
                and box.name in {row[0] for row in self._safety_scope_seen}
            ),
            data_groups,
            None if displayed_groups is None else tuple(sorted(displayed_groups)),
            cancel=cancel,
        )

    @work(exclusive=True, thread=True, group="backup-restore-preview")
    def _preview_restore(
        self,
        app,
        revision,
        inspection,
        mode,
        destinations,
        names,
        target,
        acknowledged,
        safety_scope,
        data_groups=None,
        displayed_groups=None,
        cancel=None,
    ):
        try:
            self._preview_restore_body(
                app,
                revision,
                inspection,
                mode,
                destinations,
                names,
                target,
                acknowledged,
                safety_scope,
                data_groups,
                displayed_groups,
                cancel,
            )
        finally:
            self._deliver(app, self._restore_review_finished, revision)

    def _preview_restore_body(
        self,
        app,
        revision,
        inspection,
        mode,
        destinations,
        names,
        target,
        acknowledged,
        safety_scope,
        data_groups,
        displayed_groups,
        cancel,
    ):
        from tldw_chatbook.Plugins.backup import FetchRemovalRequired

        try:
            inventory = (
                None
                if not target
                else self.service.preview_backup(tuple(target.values()), options={})
            )
            if inventory is not None:
                requirements = self.service.restore_group_requirements(
                    inspection, data_groups=data_groups, target=inventory
                )
                if (
                    requirements is not None
                    and displayed_groups is not None
                    and requirements.effective_groups != displayed_groups
                ):
                    self._deliver(
                        app, self._restore_requirements_ready, revision, requirements
                    )
                    return
            choices = dict(
                mode=mode,
                profile_bases=destinations[0],
                external_destinations=destinations[1],
                setup_parent=destinations[2],
                target_configs=target,
                target=inventory,
                profile_names=names,
                acknowledged_credential_issues=acknowledged,
                safety_scope=safety_scope,
                data_groups=data_groups,
            )
            plan = self.service.preview_restore(inspection, **choices)
            availability = (
                self.service.replacement_capability(plan)
                if plan.mode == "replace"
                else None
            )
            credentials = None
            if availability is not None and availability[0]:
                # TASK-34100.16.1.3: what the safety copy cannot keep, found
                # now, before Confirm writes any journal.
                # Code review item 5: say so while the pass copies files,
                # and let a voided Review stop it.
                self._deliver(app, self._restore_review_checking, revision)
                plan, credentials = self.service.review_restore_credentials(
                    inspection, plan, cancel=cancel, **choices
                )
                availability = self.service.replacement_capability(plan)
                if availability[0] and credentials.unavailable is None:
                    # start_restore's own rule: acknowledgements must equal
                    # what Review found, so ticks left from a Review whose
                    # list changed hold Start too (review r1).
                    from tldw_chatbook.Backup_Recovery.credential_review import (
                        acknowledgement_issue,
                    )

                    disagreement = acknowledgement_issue(
                        credentials.found, plan.acknowledged_credential_issues
                    )
                    if disagreement is not None:
                        availability = (False, disagreement)
        except FetchRemovalRequired as error:
            self._deliver(app, self._fetch_removal_ready, revision, error.members)
        except (OSError, ValueError, RuntimeError) as error:
            self._deliver(
                app, self._restore_ready, revision, None, self.service.issue_code(error)
            )
        else:
            self._deliver(
                app, self._restore_ready, revision, plan, None, availability, credentials
            )

    def _restore_review_checking(self, revision):
        """Show that Review is checking credentials (code review item 5)."""
        if not self.is_mounted or revision != self._revision:
            return
        self._restore_review_checking_revision = revision
        self.query_one("#backup-restore-preview", Static).update(
            "Checking which credentials the safety copy can keep. Nothing is "
            "changed: private copies of the files that hold credentials are read, "
            "which can take a while for a large chat database. Editing the form "
            "stops the check."
        )

    def _restore_review_finished(self, revision):
        """Allow a new Review once this one has ended (code review item 5)."""
        if self._restore_review_running == revision:
            self._restore_review_running = None
        if self._restore_review_checking_revision == revision:
            self._restore_review_checking_revision = None

    def _fetch_removal_ready(self, revision, members):
        """List newer plugin download folders and what removing them deletes."""
        from tldw_chatbook.Plugins.backup import fetch_removal_review

        if not self.is_mounted or revision != self._revision:
            return
        self._restore_plan = None
        self._fetch_removal = tuple(members)
        self.query_one("#backup-restore-preview", Static).update(
            fetch_removal_review(self._fetch_removal, "Remove newer plugin downloads")
        )
        self.query_one("#backup-start-restore", Button).disabled = True
        button = self.query_one("#backup-remove-plugin-downloads", Button)
        button.display = True
        button.disabled = False
        # Focus stays where it was: a second Enter must not delete before the
        # copy above is read (TASK-40309 review r14plg-rev1).

    @on(Button.Pressed, "#backup-remove-plugin-downloads")
    def _remove_plugin_downloads(self):
        if not self._fetch_removal:
            return
        self.query_one("#backup-remove-plugin-downloads", Button).disabled = True
        self._run_fetch_removal(self.app, self._revision, self._fetch_removal)

    @work(exclusive=True, thread=True, group="backup-plugin-download-removal")
    def _run_fetch_removal(self, app, revision, members):
        from tldw_chatbook.Plugins.backup import remove_fetch_members

        try:
            remove_fetch_members(members)
        except (OSError, ValueError) as error:
            self._deliver(
                app, self._fetch_removal_done, revision, self.service.issue_code(error)
            )
        else:
            self._deliver(app, self._fetch_removal_done, revision, None)

    def _fetch_removal_done(self, revision, issue):
        if not self.is_mounted or revision != self._revision:
            return
        button = self.query_one("#backup-remove-plugin-downloads", Button)
        if issue is not None:
            button.disabled = False
            self.query_one("#backup-restore-preview", Static).update(
                "Removal refused: " + self.service.issue_message(issue) + f" ({issue})"
            )
            return
        self.query_one("#backup-message", Static).update(
            "Newer plugin downloads removed. Reviewing restore again."
        )
        self._review_restore()

    def _restore_requirements_ready(self, revision, requirements):
        """Show target-linked groups in the existing form before a new review."""
        if not self.is_mounted or revision != self._revision:
            return
        self._restore_group_requirements = requirements
        self._sync_replacement_host()
        rows = self._group_review_rows(
            requirements.requested_groups,
            requirements.effective_groups,
            requirements.required_groups,
        )
        rows.append(
            "Linked group requirements changed. Review the updated destinations, "
            "then review restore again."
        )
        self.query_one("#backup-restore-preview", Static).update("\n".join(rows))

    async def _restore_ready(
        self, revision, plan, issue, availability=None, credentials=None
    ):
        if not self.is_mounted or revision != self._revision:
            return
        if self._restore_review_checking_revision == revision:
            # The preview is about to show this Review's outcome instead.
            self._restore_review_checking_revision = None
        if plan is None:
            self._restore_availability = None
            self.query_one("#backup-restore-preview", Static).update(
                "Restore review refused: "
                + self.service.issue_message(issue)
                + f" ({issue})"
            )
            return
        choices = tuple(
            (item.logical_id, item.owner, str(item.path))
            for item in (plan.target.items if plan.target is not None else ())
            if item.path is not None
            and item.status in {"included", "included_directory"}
            and (item.logical_id, item.path) in plan.preserve
        )
        if choices != self._safety_scope_seen:
            area = self.query_one("#backup-safety-scope", Vertical)
            await area.remove_children()
            if not self.is_mounted or revision != self._revision:
                return
            self._safety_scope_seen = choices
            area.display = bool(choices)
            if choices:
                await area.mount(
                    Static(
                        "Preserved files for the encrypted before-replacement copy. "
                        "Required files keep the copy's dependencies complete; other additions are optional. "
                        "These live files stay in place. Review restore again after selecting.",
                        markup=False,
                    ),
                    Button(
                        "Select required safety-copy files",
                        id="backup-select-required-safety",
                        classes="backup-restore-screen-button",
                    ),
                    *(
                        Checkbox(
                            Text(f"{owner}: {path}"),
                            name=key,
                            classes="backup-safety-member",
                        )
                        for key, owner, path in choices
                    ),
                )
            if not self.is_mounted or revision != self._revision:
                return
            if plan.safety_scope:
                self.query_one("#backup-restore-preview", Static).update(
                    "Safety-copy sources changed. Select additions and review restore again."
                )
                return
        from tldw_chatbook.Backup_Recovery.restore_plan import (
            required_rollback_dependencies,
        )

        required = set(required_rollback_dependencies(plan))
        if choices:
            self.query_one("#backup-select-required-safety", Button).disabled = (
                not required or not required <= {row[0] for row in choices}
            )
        self._restore_plan = plan
        self._restore_availability = availability
        rows = [
            "Reviewed local restore plan",
            "Restored execution remains inactive until owner review and setup.",
        ]
        effective_groups = plan.effective_groups
        if plan.requested_groups is None and not effective_groups:
            effective_groups = tuple(
                group["group_id"]
                for group in (self._inspection_summary or {}).get("data_groups", ())
            )
        rows.extend(
            self._group_review_rows(
                plan.requested_groups, effective_groups, plan.required_groups
            )
        )
        if plan.mode == "replace":
            rows.append(
                "Selected and required groups replace stored data. Unselected stored data stays in place."
            )
            if plan.retained_configs:
                rows.append(
                    "Existing settings stay in place and determine local storage paths."
                )
        rows.extend(f"Local profile name: {name}" for _, name in plan.profile_names)
        for label, entries in (
            ("Restore", plan.restore),
            ("Retire", plan.retire),
            ("Preserve", plan.preserve),
        ):
            rows.extend(f"{label}: {key} → {path}" for key, path in entries)
        rows.extend(
            f"Issue: {issue}"
            + (
                f" — {self.service.issue_message(issue.split(':profile:', 1)[0])}"
                if issue.startswith("personal_context_")
                else ""
            )
            for issue in plan.issues
        )
        rows.extend(
            f"Additional safety-copy source: {key}" for key in plan.safety_scope
        )
        listed = credentials.rows if credentials else ()
        kept = {row.code for row in listed if row.kept}
        named = {row.code: row.label for row in listed}
        settled = set(credentials.settled) if credentials else set()
        rows.extend(
            (
                "Acknowledged credential a rollback cannot write back: "
                if issue in kept
                else "Acknowledged safety-copy credential omission: "
            )
            + named.get(issue, issue)
            for issue in plan.acknowledged_credential_issues
            if issue not in settled
        )
        if settled:
            # Review r2 (vr2-N1): a working keychain answered "nothing stored"
            # for these, so there is nothing to keep and nothing to tick.
            rows.append(
                f"Credentials with nothing stored to keep: {len(settled)}"
                " (acknowledged for you)"
            )
        rows.extend(
            f"{heading}: {count} (listed above the plan)"
            for heading, count in (
                ("Credentials the safety copy cannot keep", len(listed) - len(kept)),
                ("Credentials a rollback cannot write back", len(kept)),
            )
            if count
        )
        if credentials is not None and credentials.unavailable is not None:
            rows.append(
                self.service.issue_message("rollback_credential_review_unavailable")
                + f" ({credentials.unavailable})"
            )
        rows.extend(
            f"Metadata: {key}: {old} → {new}" for key, old, new in plan.metadata
        )
        if availability is not None:
            available, reason = availability
            rows.append(
                "Availability: "
                + ("available" if available else f"unavailable ({reason})")
            )
            if not available:
                rows.append(self.service.issue_message(reason))
        self.query_one("#backup-restore-preview", Static).update("\n".join(rows))
        self.query_one("#backup-start-restore", Button).disabled = (
            availability is not None and not availability[0]
        )
        if credentials is not None:
            await self._show_reviewed_restore_credentials(revision, credentials)
        if (
            availability == (False, "rollback_dependency_selection_required")
            and choices
        ):
            self.query_one("#backup-select-required-safety", Button).focus()

    @on(Button.Pressed, "#backup-select-required-safety")
    def _select_required_safety(self):
        from tldw_chatbook.Backup_Recovery.restore_plan import (
            required_rollback_dependencies,
        )

        if self._restore_plan is None:
            return
        required = set(required_rollback_dependencies(self._restore_plan))
        boxes = {
            box.name: box
            for box in self.query(".backup-safety-member")
            if not box.disabled
            and box.name in {row[0] for row in self._safety_scope_seen}
        }
        if not required or not required <= boxes.keys():
            return
        for key in required:
            boxes[key].value = True
        self._invalidate()
        self.query_one("#backup-message", Static).update(
            "Required safety-copy files selected. Review restore again before starting."
        )
        self.query_one("#backup-review-restore", Button).focus()

    @on(Button.Pressed, "#backup-start-restore")
    def _start_restore(self):
        if self._restore_plan is None:
            return
        plan = self._restore_plan
        if plan.mode == "replace" and self._requires_recovery_restart():
            return
        if plan.mode == "replace" and (
            self._restore_availability is None or not self._restore_availability[0]
        ):
            reason = (
                self._restore_availability[1]
                if self._restore_availability is not None
                else "release_capability_unavailable"
            )
            self.query_one("#backup-message", Static).update(
                "Replacement unavailable: "
                + self.service.issue_message(reason)
                + f" ({reason})"
            )
            return
        password = None
        if plan.mode == "replace":
            password = self._input("backup-rollback-password")
            if not password or password != self._input("backup-rollback-confirm"):
                self.query_one("#backup-message", Static).update(
                    "Enter and confirm the rollback password before replacement."
                )
                return
            if len(password) < MIN_BACKUP_PASSWORD_LENGTH:
                self.query_one("#backup-message", Static).update(
                    f"Rollback password must be at least {MIN_BACKUP_PASSWORD_LENGTH} characters."
                )
                return
            password = password.encode()
        inspection = self._inspection_id
        self._invalidate()
        self._clear_passwords()
        self._start_restore_operation(
            self.app, self._revision, inspection, plan, password
        )

    @work(exclusive=True, thread=True, group="backup-restore-start")
    def _start_restore_operation(
        self, app, revision, inspection, plan, rollback_password
    ):
        kind = "replacement_restore" if plan.mode == "replace" else "restore"
        try:
            operation = self.service.start_restore(
                inspection, plan, rollback_password=rollback_password
            )
        except (OSError, ValueError, RuntimeError) as error:
            self._deliver(
                app,
                self._operation_start_ready,
                revision,
                kind,
                None,
                self.service.issue_code(error),
            )
        else:
            self._deliver(
                app,
                self._operation_start_ready,
                revision,
                kind,
                operation,
                None,
            )

    def _operation_start_ready(self, revision, kind, operation, issue):
        if not self.is_mounted or revision != self._revision:
            return
        if issue is not None:
            label = {
                "backup": "Backup could not start: ",
                "restore": "Restore could not start: ",
                "replacement_restore": "Restore could not start: ",
                "later_rollback": "Rollback refused: ",
            }[kind]
            self.query_one("#backup-message", Static).update(
                label + self.service.issue_message(issue) + f" ({issue})"
            )
            return
        if kind == "backup":
            self._requested_backup_operation = operation
        elif kind == "later_rollback":
            self._requested_rollback_operation = operation
        elif kind == "replacement_restore":
            self._requested_restore_operation = operation
            self._head_restore_credentials(
                "This list was for the replacement you confirmed. Its progress is "
                "shown at the top. To replace again, choose Review restore again."
            )
        self._refresh_status()

    def _requires_recovery_restart(self):
        return callable(getattr(self.app, "request_recovery_restart", None))

    @staticmethod
    def _group_review_rows(requested, effective, required):
        """Name the reviewed groups separately from support and safety copies."""
        labels = {group.group_id: group.label for group in BACKUP_GROUPS}
        rows = [
            "Selected data groups: "
            + (
                "Everything available"
                if requested is None
                else ", ".join(labels[group] for group in requested)
            ),
            "Included data groups: " + ", ".join(labels[group] for group in effective),
        ]
        if required:
            rows.append(
                "Required linked groups: "
                + ", ".join(labels[group] for group in required)
                + " — included to keep the selected data usable."
            )
        return rows

    def _effective_restore_groups(self):
        """Use the verified summary to show destinations before plan review."""
        selected = self.query_one(
            "#backup-restore-data", BackupDataGroupSelector
        ).selection()
        if selected is None:
            return None
        if self._restore_group_requirements is not None:
            return set(self._restore_group_requirements.effective_groups)
        required = {
            required
            for group in (self._inspection_summary or {}).get("data_groups", ())
            if group["group_id"] in selected
            for required in group.get("required_groups", ())
        }
        return set(selected) | required

    def _restore_slot_selected(self, slot):
        groups = self._effective_restore_groups()
        return (
            groups is None
            or slot["kind"] == "profile_base"
            or "group_ids" not in slot
            or bool(groups.intersection(slot["group_ids"]))
        )

    def _restore_setup_required(self):
        summary = self._inspection_summary or {}
        groups = self._effective_restore_groups()
        return bool(summary.get("setup_destination_required")) and (
            groups is None
            or "setup_group_ids" not in summary
            or bool(groups.intersection(summary["setup_group_ids"]))
        )

    def _sync_replacement_host(self):
        # TASK-45308: an update in flight when the screen closes lands here
        # with its widgets gone. A mounted screen still raises NoMatches, since
        # that would be a real layout bug.
        if not self.is_mounted or not self.is_attached:
            return
        later_required = self._requires_recovery_restart()
        self.query_one("#backup-later-restart-note").display = later_required
        self.query_one("#backup-later-restart").display = later_required
        self.query_one("#backup-later-review", Button).disabled = later_required
        replacing = self.query_one("#backup-restore-mode", Select).value == "replace"
        self.query_one("#backup-setup-destination").display = (
            replacing and self._restore_setup_required()
        )
        for index, slot in enumerate(
            (self._inspection_summary or {}).get("destination_slots", ())
        ):
            visible = self._restore_slot_selected(slot)
            self.query_one(f"#backup-root-{index}", Input).display = visible
            self.query_one(f"#backup-root-label-{index}", Static).display = visible
            if slot["kind"] == "profile_base":
                self.query_one(f"#backup-root-{index}", Input).disabled = replacing
        for name in self.query("Input"):
            if (name.id or "").startswith("backup-profile-name-"):
                name.disabled = replacing
        required = (
            self.query_one("#backup-restore-mode", Select).value == "replace"
            and self._requires_recovery_restart()
        )
        self.query_one("#backup-restart-note").display = required
        self.query_one("#backup-restart").display = required
        self.query_one("#backup-review-restore", Button).disabled = required

    @on(Button.Pressed, "#backup-restart")
    def _restart_for_replacement(self):
        if not self._requires_recovery_restart():
            return
        target = self._input("backup-target-config").strip()
        if not target and self.config_paths:
            target = str(self.config_paths[0])
        target = typed_path(target)
        if not target.is_absolute():
            self.query_one("#backup-message", Static).update(
                "Choose the existing local configuration before continuing."
            )
            return
        source = self._input("backup-source").strip()
        archive = typed_path(source) if source else None
        self._clear_passwords()
        self.app.request_recovery_restart(archive, target)

    @on(Button.Pressed, "#backup-later-restart")
    def _restart_for_rollback(self):
        if not self._requires_recovery_restart():
            return
        target = typed_path(self._input("backup-later-target").strip())
        if not target.is_absolute():
            self.query_one("#backup-message", Static).update(
                "Choose the existing local configuration before continuing."
            )
            return
        self._invalidate()
        self._forget_later_credential_review()
        self._clear_passwords()
        self.app.request_recovery_restart(None, target, recovery_copies=True)

    @on(Button.Pressed, "#backup-cancel")
    def _cancel(self):
        current = self.service.current()
        if current and current["state"] == "running":
            self.service.cancel(current["operation_id"])
            self.query_one("#backup-message", Static).update(
                "Cancellation requested; waiting for a safe stopping point."
            )

    @on(Button.Pressed, "#backup-pick-source")
    def _pick_source(self):
        self.app.push_screen(
            FileOpen(title="Choose a backup archive"),
            lambda path: self._set_path("backup-source", path),
        )

    @on(Button.Pressed, "#backup-pick-destination")
    def _pick_destination(self):
        self.app.push_screen(
            FileSave(title="Choose a new backup file", can_overwrite=False),
            lambda path: self._set_path("backup-destination", path),
        )

    def _set_path(self, identifier, path):
        if path is not None and self.is_mounted:
            self.query_one("#" + identifier, Input).value = str(Path(path).absolute())

    @on(Button.Pressed, "#backup-add-profile")
    def _add_profile(self):
        self.app.push_screen(
            FileOpen(title="Choose a profile configuration"), self._profile_chosen
        )

    def _profile_chosen(self, path):
        if path is not None and self.is_mounted:
            self.config_paths = tuple(
                dict.fromkeys((*self.config_paths, Path(path).absolute()))
            )
            self.query_one("#backup-profiles", Static).update(self._profile_text())
            self._forget_credential_review()
            self._invalidate()

    @on(Button.Pressed, "#backup-add-external")
    def _add_external(self):
        self.app.push_screen(
            SelectDirectory(title="Choose an external folder"), self._external_chosen
        )

    def _external_chosen(self, path):
        if path is not None and self.is_mounted:
            self.external_roots = tuple(
                dict.fromkeys((*self.external_roots, Path(path).absolute()))
            )
            self.query_one("#backup-external-roots", Static).update(
                "\n".join(map(str, self.external_roots))
            )
            self._forget_credential_review()
            self._invalidate()
