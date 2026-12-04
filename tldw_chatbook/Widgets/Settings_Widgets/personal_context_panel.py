"""Focused My Profile editor for canonical Settings."""

from __future__ import annotations

from collections.abc import Callable
from datetime import timedelta
from pathlib import Path
from typing import Any

from rich.text import Text
from textual import on, work
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Container, Horizontal, Vertical, VerticalScroll
from textual.css.query import QueryError
from textual.reactive import reactive
from textual.screen import ModalScreen
from textual.widgets import Button, Collapsible, Input, Select, Static
from tldw_profile_core import (
    AgentVisibility,
    ConstraintPayload,
    ConventionPayload,
    CorrectionPayload,
    GoalPayload,
    IdentityPayload,
    LegacyUnclassifiedPayload,
    PreferencePayload,
    ProfileControls,
    ProfileRecord,
    RecordState,
    RelationshipPayload,
    SemanticKey,
    SyncMode,
    WorkingContextPayload,
)

from ...Personal_Context.export_service import ExportRequest, RecoveryExportRequest
from ...Personal_Context.recovery import (
    RESTORED_LINK_STATE,
    REVIEW_AVAILABLE,
    REVIEW_UNAVAILABLE,
    SYNC_IDENTITY_PENDING,
    approve_restore_review,
    restore_review,
)
from ...Personal_Context.repository_keys import AMBIGUOUS_SCOPES, REBUILT_SCOPE_RECORDS
from ...Personal_Context.runtime_policy import AgentAuthority
from ...Personal_Context.purge_settings import PurgeSettingsControls
from ...Personal_Context.service import (
    PersonalContextService,
    PersonalContextSettingsSnapshot,
    ProfileConflictError,
    ProfileKeyCollisionError,
    ProfileOperationalState,
    RecordMutation,
)
from ...Personal_Context.settings_provenance import SettingsProvenanceSubject
from ..confirmation_dialog import ConfirmationDialog
from .personal_context_provenance import (
    PersonalContextProvenanceDetails,
    literal_metadata,
)
from .personal_context_review_modal import (
    PersonalContextProposalReviewModal,
    ProposalReviewResult,
)

_STATE_LABELS = {
    ProfileOperationalState.ABSENT: "Empty",
    ProfileOperationalState.REMOVED: "Removed",
    ProfileOperationalState.LOCKED: "Locked",
    ProfileOperationalState.DISABLED: "Disabled",
    ProfileOperationalState.READY: "Available",
}

_DISABLED_REASON_COPY = {
    "personal_context_disabled": "Agent use is disabled. Your profile remains available for manual editing.",
    "runtime_policy_invalid": "Agent use is disabled because the local runtime policy is invalid.",
    "agent_authority_denied": "Agent use is disabled because runtime authority could not be verified.",
}

# TASK-40136 (spec Q2): why a profile is locked, naming only what a locked
# profile allows: restore or roll back through Backup & Restore, then Try again.
_LOCKED_REASON_COPY = {
    "personal_context_key_not_in_backup": (
        "Personal Context is locked: this backup did not include its key, and "
        "this device does not have it. Your profile data is kept. To read it, "
        "restore again with Replace from an encrypted backup that includes "
        "credentials."
    ),
    "personal_context_keyring_unavailable": (
        "Personal Context can't open in a separately restored copy, because that "
        "copy has no access to the system keyring. Its data and key are kept. "
        "Restore with Replace to use it."
    ),
    "personal_context_key_install_unavailable": (
        "Personal Context was restored but stays locked: this device has no "
        "secure keyring to hold its key. The key is kept in the encrypted "
        "restore copy. Set up a secure keyring, then restore again."
    ),
    "personal_context_key_mismatch": (
        "Personal Context is locked: the key on this device belongs to a "
        "different copy of the profile. Your data is kept. Use Backup & Restore "
        "to roll back or restore the matching copy, then choose Try again."
    ),
}

_KIND_OPTIONS = (
    ("Preference", "preference"),
    ("Identity", "identity"),
    ("Relationship", "relationship"),
    ("Correction", "correction"),
    ("Constraint", "constraint"),
    ("Goal", "goal"),
    ("Convention", "convention"),
    ("Working context", "working_context"),
    ("Legacy note", "legacy_unclassified"),
)

_ALL_SCOPES = "__all__"
_COLLISION_COPY = (
    "A record with the same kind and subject is already active in this scope. "
    "Change the kind or subject, or archive the other record."
)


_SYNC_IDENTITY_STEP = (
    "Backup & Restore > Restored profiles > Sync identity review"
)
_RESTORE_REVIEW_COPY = {
    REVIEW_AVAILABLE: (
        "This profile was restored from a backup. Choose Review restored profile "
        "to confirm Personal Context on this device; it re-encrypts the profile "
        "under a new key. Sync with your home server stays off until you also "
        f"review the restored sync identity in {_SYNC_IDENTITY_STEP}."
    ),
    # TASK-40139 AC#8: the old link never resumes; the next one is a fresh link.
    RESTORED_LINK_STATE: (
        "Personal Context sync is off because this profile was restored. Choose "
        "Review restored profile, review the restored sync identity in "
        f"{_SYNC_IDENTITY_STEP}, then Link to home server again. If the old "
        "device is lost, remove it on your server."
    ),
    # Review r14pccB: sync stays off after this review until that one.
    SYNC_IDENTITY_PENDING: (
        "Personal Context sync is still off: review the restored sync identity in "
        f"{_SYNC_IDENTITY_STEP}, then Link to home server again."
    ),
    REVIEW_UNAVAILABLE: (
        "Personal Context sync is off: the restore review for this profile could "
        "not be read. Reopen this page later to check again; the profile stays usable here."
    ),
}
# TASK-40140/41121: what the review removes, counted by kind, in this order.
_DAMAGED_NOUNS = {
    "record": ("record", "records"),
    "proposal": ("proposal", "proposals"),
    "manifest_history": ("older profile version", "older profile versions"),
    "scope_history": ("older scope version", "older scope versions"),
    "outbox": ("queued sync change", "queued sync changes"),
    "undo": ("undo entry", "undo entries"),
    "record_link": ("record link", "record links"),
    "scope_binding": ("workspace mapping", "workspace mappings"),
    "scope_binding_history": (
        "older workspace mapping version",
        "older workspace mapping versions",
    ),
    "runtime_policy": ("agent access setting", "agent access settings"),
    "runtime_switch": (
        "Personal Context on/off setting",
        "Personal Context on/off settings",
    ),
    "runtime_switch_history": (
        "older Personal Context on/off setting version",
        "older Personal Context on/off setting versions",
    ),
    "runtime_policy_history": (
        "older agent access setting version",
        "older agent access setting versions",
    ),
}


# Fix round 3: damaged scopes no evidence tells apart refuse, never guessed.
_AMBIGUOUS_SCOPES_COPY = (
    "Some damaged scopes can't be told apart, so this restored profile can't be "
    "confirmed. Restore Personal Context again from another backup, or roll the "
    "restore back in Backup & Restore > Recovery copies"
)


def _damaged_copy(counts: dict[str, int]) -> str:
    """The review's damage line; owner decisions 2026-11-14 to 2026-11-16."""
    if counts.get(AMBIGUOUS_SCOPES):
        return _AMBIGUOUS_SCOPES_COPY
    sentences = []
    if scopes := counts.get("scope"):
        kept = counts.get(REBUILT_SCOPE_RECORDS, 0)
        one = scopes == 1
        sentences.append(
            f"{scopes} damaged scope{'' if one else 's'} will be rebuilt; "
            + (
                f"{'it has' if one else 'they have'} no records"
                if not kept
                else f"{'its' if one else 'their'} {kept} "
                f"record{' is' if kept == 1 else 's are'} kept"
            )
        )
    parts = [
        f"{counts[kind]} damaged {nouns[counts[kind] != 1]}"
        for kind, nouns in _DAMAGED_NOUNS.items()
        if counts.get(kind)
    ]
    if parts:
        listed = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
        sentences.append(listed + " can't be read and will be removed")
    if policies := counts.get("runtime_policy"):
        sentences.append(
            f"Agent access for {'that scope' if policies == 1 else 'those scopes'} "
            "is Off until you set it again"
        )
    if counts.get("runtime_switch"):
        sentences.append("Agent use of Personal Context stays off until you turn it on")
    return ". ".join(sentences)


def _bounded_label(value: object, *, limit: int = 80) -> str:
    text = str(value)
    return text if len(text) <= limit else f"{text[: limit - 1]}…"


class RecoveryPassphraseDialog(ModalScreen[str | None]):
    """Collect and confirm a recovery passphrase without exposing its text."""

    BINDINGS = [Binding("escape", "cancel", "Cancel", show=False)]

    def compose(self) -> ComposeResult:
        with Container(id="personal-context-recovery-dialog"):
            yield Static("Protect recovery copy", classes="dialog-title")
            yield Static(
                "Enter the passphrase twice. It cannot be recovered if lost.",
                classes="dialog-message",
            )
            yield Static("Recovery passphrase", classes="settings-input-label")
            yield Input(
                password=True,
                placeholder="Passphrase",
                id="personal-context-recovery-passphrase",
            )
            yield Static("Confirm recovery passphrase", classes="settings-input-label")
            yield Input(
                password=True,
                placeholder="Confirm passphrase",
                id="personal-context-recovery-passphrase-confirm",
            )
            yield Static("", id="personal-context-recovery-error")
            with Horizontal(classes="button-container"):
                yield Button("Cancel", id="personal-context-recovery-cancel")
                yield Button(
                    "Export recovery copy",
                    id="personal-context-recovery-confirm",
                    variant="primary",
                )

    @on(Button.Pressed)
    def handle_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "personal-context-recovery-cancel":
            self.dismiss(None)
            return
        if event.button.id != "personal-context-recovery-confirm":
            return
        passphrase = self.query_one(
            "#personal-context-recovery-passphrase", Input
        ).value
        confirmation = self.query_one(
            "#personal-context-recovery-passphrase-confirm", Input
        ).value
        if len(passphrase) < 12 or passphrase != confirmation:
            self.query_one("#personal-context-recovery-error", Static).update(
                "Passphrases must match and contain at least 12 characters."
            )
            return
        self.dismiss(passphrase)

    def action_cancel(self) -> None:
        self.dismiss(None)


class PersonalContextSettingsPanel(Vertical):
    """My Profile editor; every read and mutation delegates to the service."""

    BINDINGS = [
        Binding("a", "add_record", "Add", show=False),
        Binding("e", "edit_record", "Edit", show=False),
        Binding("d", "delete_record", "Delete", show=False),
        Binding("x", "export_profile", "Export", show=False),
    ]

    snapshot: reactive[PersonalContextSettingsSnapshot | None] = reactive(
        None, recompose=True
    )
    load_failed = reactive(False, recompose=True)
    editor_mode = reactive("", recompose=True)
    selected_record_id = reactive("", recompose=True)
    selected_deleted_record_id = reactive("", recompose=True)
    selected_scope_id = reactive(_ALL_SCOPES, recompose=True)
    interview_mode = reactive("fixed", recompose=True)
    purge_controls: reactive[PurgeSettingsControls | None] = reactive(
        None, recompose=True
    )
    purge_busy = reactive(False, recompose=True)

    def __init__(
        self,
        service: PersonalContextService | Callable[..., PersonalContextService],
        interview_launcher: Callable[[str, str, str], Any] | None = None,
        link_launcher: Callable[[], Any] | None = None,
        *,
        purge_launcher: Callable[[Any, str], Any] | None = None,
        current_service_getter: Callable[[], PersonalContextService | None]
        | None = None,
        **kwargs: Any,
    ) -> None:
        kwargs.setdefault("id", "personal-context-settings-panel")
        super().__init__(**kwargs)
        if callable(service):
            self._service: PersonalContextService | None = None
            self._service_factory: Callable[..., PersonalContextService] | None = (
                service
            )
        else:
            self._service = service
            self._service_factory = None
        # Fixed injected services own their identity. Factory hosts must provide
        # a cheap current cache reader; absence leaves provenance fail-closed.
        self._current_service_getter = current_service_getter or (
            (lambda: self._service) if self._service_factory is None else (lambda: None)
        )
        self._interview_launcher = interview_launcher
        self._link_launcher = link_launcher
        self._purge_launcher = purge_launcher
        self._purge_visit = object()
        self._purge_workers = set()
        self._purge_operation = "status"
        self._load_generation = 0
        self._proposal_review: PersonalContextProposalReviewModal | None = None
        self._restore_review: str | None = None
        self._damaged: dict[str, int] = {}

    def on_mount(self) -> None:
        self._purge_visit = object()
        self.purge_busy = False
        self.purge_controls = None
        self._launch_purge("status")
        self.load_records(retry_locked=True)

    def on_unmount(self) -> None:
        self._purge_visit = object()
        self._load_generation += 1
        self._invalidate_provenance()
        for worker in self._purge_workers:
            worker.cancel()
        self._purge_workers.clear()

    def _launch_purge(self, action: str) -> None:
        if self._purge_launcher is not None:
            self._purge_launcher(self, action)

    def apply_purge_controls(self, controls: PurgeSettingsControls) -> None:
        """Accept only the bounded projection, never profile or credential data."""
        if not isinstance(controls, PurgeSettingsControls):
            raise TypeError("personal_context_purge_controls_invalid")
        self.purge_controls = controls
        self._refresh_settings_shortcuts()

    def apply_purge_result(self, controls: PurgeSettingsControls) -> None:
        """Apply a current finite worker's bounded completion projection."""
        self.apply_purge_controls(controls)

    @property
    def profile_actions_available(self) -> bool:
        """Refuse cached actions while local control proof is pending/unavailable."""
        return self._purge_launcher is None or (
            not self.purge_busy
            and self.purge_controls is not None
            and self.purge_controls.result.state == "no_barrier"
        )

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        if action in {"add_record", "edit_record", "delete_record", "export_profile"}:
            return self.profile_actions_available
        return True

    def watch_purge_busy(self) -> None:
        self._refresh_settings_shortcuts()

    def _invalidate_provenance(self) -> None:
        for detail in self.query(PersonalContextProvenanceDetails):
            detail.invalidate()
        review = getattr(self, "_proposal_review", None)
        if review is not None:
            review.invalidate_provenance()

    def watch_selected_record_id(self) -> None:
        self._invalidate_provenance()

    def watch_selected_deleted_record_id(self) -> None:
        self._invalidate_provenance()

    def watch_selected_scope_id(self) -> None:
        self._invalidate_provenance()

    def _fresh_service(self, *, retry_locked: bool = False) -> PersonalContextService:
        """Resolve the current owner off-thread, without changing the UI cache."""
        if self._service_factory is not None:
            return self._service_factory(retry_locked=retry_locked)
        if self._service is None:
            raise RuntimeError("Personal Context service is unavailable")
        return self._service

    def has_unsaved_editor_state(self) -> bool:
        """Whether a scope shows an authority the profile does not hold
        (TASK-41049): its save failed, or it was not handled yet.

        Raises:
            TypeError: A record editor is open; its fields have no baseline.
        """
        if self.editor_mode:
            raise TypeError("a profile record editor is open")
        for select in self.query(Select):
            name, _, index = (select.id or "").rpartition("-")
            if name == "personal-context-authority":
                if select.value != self.snapshot.scopes[int(index)].authority.value:
                    return True
        return False

    def load_records(self, *, retry_locked: bool = False) -> None:
        """Fetch one content snapshot without blocking Textual's event loop."""

        self._load_generation += 1
        self._invalidate_provenance()
        self._load_records_in_worker(self._load_generation, retry_locked)

    @work(thread=True, exclusive=True, group="personal-context-settings-load")
    def _load_records_in_worker(self, generation: int, retry_locked: bool) -> None:
        try:
            service = self._fresh_service(retry_locked=retry_locked)
            snapshot = service.settings_snapshot()
        except Exception:
            self.app.call_from_thread(self._apply_load_error, generation)
            return
        path = self._repository_path(service)
        review = None if path is None else restore_review(path)
        damaged: dict[str, int] = {}
        if review in {REVIEW_AVAILABLE, RESTORED_LINK_STATE}:
            # TASK-40140/41121, owner decisions 2026-11-14 and 2026-11-15:
            # counted by kind before confirming.
            count = getattr(service, "damaged_object_counts", None)
            try:
                damaged = dict(count()) if callable(count) else {}
            except Exception:
                damaged = {}
        self.app.call_from_thread(
            self._apply_snapshot, generation, snapshot, service, review, damaged
        )

    @staticmethod
    def _repository_path(service) -> Path | None:
        """The open repository's file; a locked or absent service shows no review."""
        return getattr(getattr(service, "_repository", None), "db_path", None)

    def _require_service(self, *, retry_locked: bool = False) -> PersonalContextService:
        if self._service is None:
            if self._service_factory is None:
                raise RuntimeError("Personal Context service is unavailable")
            self._service = self._service_factory(retry_locked=retry_locked)
        elif retry_locked and self._service_factory is not None:
            status = getattr(self._service, "status", None)
            if callable(status) and status().state is ProfileOperationalState.LOCKED:
                self._service = self._service_factory(retry_locked=True)
        return self._service

    def _apply_load_error(self, generation: int) -> None:
        if generation != self._load_generation:
            return
        self.load_failed = True
        self.snapshot = None
        self._refresh_settings_shortcuts()

    def _apply_snapshot(
        self,
        generation: int,
        snapshot: PersonalContextSettingsSnapshot,
        service: PersonalContextService | None = None,
        review: str | None = None,
        damaged: dict[str, int] | None = None,
    ) -> None:
        if generation != self._load_generation:
            return
        if service is not None:
            self._service = service
        damaged = damaged or {}
        review_changed = (review, damaged) != (self._restore_review, self._damaged)
        self._restore_review = review
        self._damaged = damaged
        self.load_failed = False
        self.snapshot = snapshot
        if review_changed:
            self.refresh(recompose=True)
        scope_ids = {scope.scope.scope_id for scope in snapshot.scopes}
        if self.selected_scope_id not in scope_ids | {_ALL_SCOPES}:
            self.selected_scope_id = _ALL_SCOPES
        visible_records = self._visible_records(snapshot)
        record_ids = {record.record_id for record in visible_records}
        if self.selected_deleted_record_id not in {
            row.subject.object_id for row in self._visible_deleted_records()
        }:
            self.selected_deleted_record_id = ""
        if self.selected_deleted_record_id:
            self.selected_record_id = ""
        elif self.selected_record_id not in record_ids:
            self.selected_record_id = (
                visible_records[0].record_id if visible_records else ""
            )
        self._refresh_settings_shortcuts()

    def _refresh_settings_shortcuts(self) -> None:
        try:
            refresh = getattr(self.screen, "_register_footer_shortcuts", None)
        except Exception:
            return
        if callable(refresh):
            refresh()

    def compose(self) -> ComposeResult:
        """Bind interactive controls to the snapshot and local view they render."""
        snapshot = self.snapshot
        view_state = self._control_view_state()
        for control in self._compose_contents():
            if isinstance(control, (Button, Select)):
                control._personal_context_snapshot = snapshot
                control._personal_context_view_state = view_state
            yield control

    def _compose_contents(self) -> ComposeResult:
        yield Static("My Profile", classes="destination-section settings-column-title")
        controls = self.purge_controls
        if self._purge_launcher is not None:
            if self.purge_busy or controls is None:
                yield Static(
                    {
                        "status": "Loading server-deletion status...",
                        "check": "Checking server deletion...",
                        "finish": "Finishing server deletion...",
                    }[self._purge_operation]
                    if self.purge_busy
                    else "Server-deletion status is unavailable. Try again.",
                    classes="settings-inline-guidance",
                )
                if not self.purge_busy:
                    yield Button("Try again", id="personal-context-reload")
                return
            state = controls.result.state
            if state != "no_barrier":
                copy = {
                    "retry_required": "Server deletion is pending. Profile content remains unavailable.",
                    "acknowledged": "Server deletion has been acknowledged. This profile remains removed.",
                    "attention_required": "Server deletion could not be verified. Check secure storage and the active server, then try again.",
                }
                yield Static(copy[state], classes="settings-inline-guidance")
            if controls.action is not None:
                command = controls.action
                yield Button(
                    "Check server deletion"
                    if command == "check"
                    else "Finish server deletion",
                    id=f"personal-context-{command}-server-deletion",
                    variant="primary",
                )
            if state != "no_barrier":
                yield Button("Try again", id="personal-context-reload")
                return
        if self.load_failed:
            yield Static(
                "Error", id="personal-context-status", classes="settings-status-badge"
            )
            yield Static(
                "Profile status could not be loaded. Try again; private details were not displayed.",
                classes="settings-inline-guidance",
            )
            yield Button("Try again", id="personal-context-reload")
            return
        if self.snapshot is None:
            yield Static(
                "Loading", id="personal-context-status", classes="settings-status-badge"
            )
            return

        status = self.snapshot.status
        label = _STATE_LABELS[status.state]
        if status.state is ProfileOperationalState.READY and not self.snapshot.records:
            label = "Empty"
        yield Static(
            label, id="personal-context-status", classes="settings-status-badge"
        )

        if status.state is ProfileOperationalState.LOCKED:
            yield Static(
                _LOCKED_REASON_COPY.get(
                    status.reason_code,
                    "Your encrypted profile is locked. Unlock secure key storage and try again.",
                ),
                id="personal-context-locked-reason",
                classes="settings-inline-guidance",
            )
            yield Button("Try again", id="personal-context-reload")
            return
        if status.state is ProfileOperationalState.REMOVED:
            yield Static(
                "The local encrypted profile was removed. Nothing will be recreated automatically.",
                classes="settings-inline-guidance",
            )
            yield Static(
                "Finish secure removal to retry deletion of the old encryption keys without creating a new profile.",
                classes="settings-inline-guidance",
            )
            yield Button("Finish secure removal", id="personal-context-finish-removal")
            yield Button(
                "Start Fresh", id="personal-context-start-fresh", variant="primary"
            )
            return
        if status.state is ProfileOperationalState.ABSENT:
            yield Static(
                "Create an encrypted local profile when you are ready.",
                classes="settings-inline-guidance",
            )
            yield Button(
                "Create profile", id="personal-context-create", variant="primary"
            )
            return

        if status.state is ProfileOperationalState.DISABLED:
            yield Static(
                _DISABLED_REASON_COPY.get(
                    status.reason_code,
                    "Agent use is disabled because runtime authority is unavailable.",
                ),
                id="personal-context-disabled-reason",
                classes="settings-inline-guidance",
            )

        runtime_label = (
            "Disable agent use" if status.runtime_enabled else "Enable agent use"
        )
        visible_records = self._visible_records()
        selected_record = self._selected_record()
        selected_mutable = self._record_is_linked(selected_record)
        archive_label = (
            "Restore"
            if selected_record is not None
            and selected_record.state is RecordState.ARCHIVED
            else "Archive"
        )
        with Horizontal(classes="personal-context-toolbar"):
            yield Button(runtime_label, id="personal-context-runtime")
            yield Button("Add", id="personal-context-add", variant="primary")
            yield Button(
                "Edit",
                id="personal-context-edit",
                disabled=not selected_mutable,
            )
            yield Button(
                archive_label,
                id="personal-context-archive-restore",
                disabled=not selected_mutable,
            )
            yield Button(
                "Delete",
                id="personal-context-delete",
                variant="error",
                disabled=not selected_mutable,
            )

        yield Static("Proposed changes", classes="destination-section")
        if not self.snapshot.proposals:
            yield Static(
                "No agent-proposed changes are waiting for review.",
                id="personal-context-proposals-empty",
                classes="settings-inline-guidance",
            )
        else:
            yield Static(
                "Nothing changes until you accept it. Rejecting removes the proposed content.",
                classes="settings-inline-guidance",
            )
            with Vertical(id="personal-context-proposal-list"):
                for index, proposal in enumerate(self.snapshot.proposals):
                    yield Button(
                        self._proposal_label(proposal),
                        id=f"personal-context-proposal-{index}",
                        classes="personal-context-record-row",
                    )

        yield Static("Agent authority by scope", classes="destination-section")
        for index, scope in enumerate(self.snapshot.scopes):
            with Horizontal(classes="settings-input-row personal-context-scope-row"):
                yield Static(scope.label, classes="settings-input-label")
                yield Select(
                    (
                        ("Off", AgentAuthority.OFF.value),
                        ("Read only", AgentAuthority.READ_ONLY.value),
                        ("Propose changes", AgentAuthority.PROPOSE.value),
                        ("Direct write", AgentAuthority.DIRECT_WRITE.value),
                    ),
                    value=scope.authority.value,
                    allow_blank=False,
                    compact=True,
                    disabled=not scope.linked,
                    id=f"personal-context-authority-{index}",
                )

        yield Static("Profile records", classes="destination-section")
        with Horizontal(classes="settings-input-row personal-context-scope-row"):
            yield Static("Show", classes="settings-input-label")
            yield Select(
                (("All scopes", _ALL_SCOPES),)
                + tuple(
                    (scope.label, scope.scope.scope_id)
                    for scope in self.snapshot.scopes
                ),
                value=self.selected_scope_id,
                allow_blank=False,
                compact=True,
                id="personal-context-scope-filter",
            )
        if not visible_records:
            yield Static(
                (
                    "No profile records yet. Add one manually."
                    if not self.snapshot.records
                    else "No profile records in this scope."
                ),
                id="personal-context-empty",
                classes="settings-inline-guidance",
            )
        else:
            with VerticalScroll(id="personal-context-record-list"):
                for index, record in enumerate(visible_records):
                    classes = "personal-context-record-row"
                    if record.record_id == self.selected_record_id:
                        classes += " personal-context-record-selected"
                    yield Button(
                        self._record_label(record),
                        id=f"personal-context-record-{index}",
                        classes=classes,
                    )

        deleted_records = self._visible_deleted_records()
        if deleted_records:
            with Collapsible(
                title="Deleted record metadata",
                id="personal-context-deleted-metadata",
                collapsed=not bool(self.selected_deleted_record_id),
            ):
                for index, row in enumerate(deleted_records):
                    yield Button(
                        Text(
                            f"Deleted · {literal_metadata(row.subject.object_id)} · Updated {row.updated_at.isoformat()}"
                        ),
                        id=f"personal-context-deleted-{index}",
                        classes="personal-context-record-row",
                    )
        subject = self._provenance_subject(
            "record", self.selected_record_id or self.selected_deleted_record_id
        )
        if subject is not None:
            yield PersonalContextProvenanceDetails(
                subject,
                self._fresh_service,
                current_service_getter=self._current_service_getter,
                reload_details=self.load_records,
            )

        if self.editor_mode:
            yield from self._compose_editor()

        yield Static("Interview", classes="destination-section")
        interview_target = self._selected_interview_scope()
        with Horizontal(classes="settings-input-row personal-context-scope-row"):
            yield Static("Question style", classes="settings-input-label")
            yield Select(
                (
                    ("Fixed local questions", "fixed"),
                    ("Adaptive provider questions", "adaptive"),
                ),
                value=self.interview_mode,
                allow_blank=False,
                compact=True,
                id="personal-context-interview-mode",
            )
        yield Button(
            "Run interview again",
            id="personal-context-run-interview",
            disabled=interview_target is None,
        )
        if interview_target is None:
            yield Static(
                "Select a linked global or workspace scope to run an interview.",
                classes="settings-inline-guidance",
            )

        yield Static("Server sync", classes="destination-section")
        yield Static(
            "Review profile, collision, and workspace outcomes before linking to your home server.",
            classes="settings-inline-guidance",
        )
        if self._restore_review is not None:
            # TASK-40134: a restored profile never resumes its old link here.
            yield Static(
                _RESTORE_REVIEW_COPY[self._restore_review],
                id="personal-context-restore-review-copy",
                classes="settings-inline-guidance",
            )
            if self._restore_review in {REVIEW_AVAILABLE, RESTORED_LINK_STATE}:
                if any(self._damaged.values()):
                    yield Static(
                        _damaged_copy(self._damaged),
                        id="personal-context-restore-review-damaged",
                        classes="settings-inline-guidance",
                        markup=False,
                    )
                yield Button(
                    "Review restored profile", id="personal-context-restore-review"
                )
        yield Button(
            "Link to home server",
            id="personal-context-link-server",
            disabled=not self._link_launcher_available(),
        )
        if not self._link_launcher_available():
            yield Static(
                "Profile linking is unavailable until an authenticated home server is active.",
                classes="settings-inline-guidance",
            )

        yield Static("Export and local data", classes="destination-section")
        export_scope_label = self._selected_export_scope()[1]
        yield Static(
            f"Plaintext scope: {export_scope_label}",
            id="personal-context-export-scope",
            classes="settings-inline-guidance",
        )
        with Horizontal(classes="personal-context-toolbar"):
            yield Button(
                Text.assemble("Export plaintext: ", export_scope_label),
                id="personal-context-export-plaintext",
            )
            yield Button("Export recovery copy", id="personal-context-export-recovery")
            yield Button(
                "Remove local profile",
                id="personal-context-remove-local",
                variant="error",
            )

    def _record_label(self, record: ProfileRecord) -> str:
        payload = record.payload
        subject = getattr(payload, "subject", "note") if payload is not None else "note"
        value = (
            getattr(payload, "value", None)
            or getattr(payload, "outcome", None)
            or getattr(payload, "text", None)
            or ""
        )
        scope_label = next(
            (
                row.label
                for row in (self.snapshot.scopes if self.snapshot else ())
                if row.scope.scope_id == record.scope_id
            ),
            "Unknown scope",
        )
        return (
            f"{scope_label} · {record.kind.value.replace('_', ' ').title()} · "
            f"{subject}: {value} · "
            f"{record.state.value} · {record.controls.sync_mode.value.replace('_', ' ')} · "
            f"{record.controls.agent_visibility.value.replace('_', ' ')}"
        )

    def _visible_records(
        self, snapshot: PersonalContextSettingsSnapshot | None = None
    ) -> tuple[ProfileRecord, ...]:
        current = self.snapshot if snapshot is None else snapshot
        if current is None:
            return ()
        if self.selected_scope_id == _ALL_SCOPES:
            return current.records
        return tuple(
            record
            for record in current.records
            if record.scope_id == self.selected_scope_id
        )

    def _scope_snapshot(self, scope_id: str):
        return next(
            (
                row
                for row in (self.snapshot.scopes if self.snapshot else ())
                if row.scope.scope_id == scope_id
            ),
            None,
        )

    def _visible_deleted_records(self):
        if self.snapshot is None:
            return ()
        return tuple(
            row
            for row in self.snapshot.deleted_records
            if self.selected_scope_id == _ALL_SCOPES
            or row.scope_id == self.selected_scope_id
        )

    def _provenance_subject(
        self, object_type: str, object_id: str
    ) -> SettingsProvenanceSubject | None:
        return next(
            (
                subject
                for subject in (
                    self.snapshot.provenance_subjects if self.snapshot else ()
                )
                if subject.object_type == object_type and subject.object_id == object_id
            ),
            None,
        )

    def _record_is_linked(self, record: ProfileRecord | None) -> bool:
        if record is None:
            return False
        scope = self._scope_snapshot(record.scope_id)
        return scope is not None and scope.linked

    def _selected_export_scope(self) -> tuple[tuple[str, ...] | None, str]:
        if self.selected_scope_id == _ALL_SCOPES:
            return None, "All scopes"
        scope = self._scope_snapshot(self.selected_scope_id)
        return (self.selected_scope_id,), scope.label if scope else "Unknown scope"

    def available_shortcuts(self) -> tuple[tuple[str, str], ...]:
        """Return only profile shortcuts that work in the current panel state."""

        snapshot = self.snapshot
        if not self.profile_actions_available or self.load_failed or snapshot is None:
            return ()
        if snapshot.status.state not in {
            ProfileOperationalState.READY,
            ProfileOperationalState.DISABLED,
        }:
            return ()
        shortcuts: list[tuple[str, str]] = []
        if any(scope.linked for scope in snapshot.scopes):
            shortcuts.append(("a", "add record"))
        if self._record_is_linked(self._selected_record()):
            shortcuts.extend((("e", "edit record"), ("d", "delete record")))
        shortcuts.append(("x", "export profile"))
        return tuple(shortcuts)

    def _selected_record(self) -> ProfileRecord | None:
        if self.snapshot is None:
            return None
        return next(
            (
                record
                for record in self._visible_records()
                if record.record_id == self.selected_record_id
            ),
            None,
        )

    def _compose_editor(self) -> ComposeResult:
        record = self._selected_record() if self.editor_mode == "edit" else None
        payload = record.payload if record is not None else None
        linked_scopes = tuple(
            scope
            for scope in (self.snapshot.scopes if self.snapshot else ())
            if scope.linked
        )
        kind = record.kind.value if record is not None else "preference"
        subject = getattr(payload, "subject", "") if payload is not None else ""
        value = (
            getattr(payload, "value", None)
            or getattr(payload, "outcome", None)
            or getattr(payload, "text", None)
            or ""
        )
        scope_value = (
            record.scope_id
            if record is not None
            else (linked_scopes[0].scope.scope_id if linked_scopes else Select.BLANK)
        )
        if record is not None and record.expires_at is not None:
            retention = "preserve"
        elif record is not None and record.no_expiry:
            retention = "no_expiry"
        else:
            retention = "30_days" if kind == "working_context" else "not_applicable"
        with Vertical(id="personal-context-editor", classes="settings-focus-card"):
            yield Static(
                "Edit record" if record is not None else "Add record",
                classes="destination-section",
            )
            yield Static("Kind", classes="settings-input-label")
            yield Select(
                _KIND_OPTIONS,
                value=kind,
                allow_blank=False,
                disabled=record is not None,
                id="personal-context-kind",
            )
            yield Static("Scope", classes="settings-input-label")
            yield Select(
                tuple((scope.label, scope.scope.scope_id) for scope in linked_scopes),
                value=scope_value,
                allow_blank=False,
                disabled=record is not None,
                id="personal-context-scope",
            )
            if record is not None:
                yield Static(
                    "Scope is fixed while editing. Create a new record to use another scope.",
                    classes="settings-inline-guidance",
                )
            yield Static("Subject", classes="settings-input-label")
            yield Input(
                value=subject, placeholder="Subject", id="personal-context-subject"
            )
            yield Static("Value", classes="settings-input-label")
            yield Input(
                value=str(value),
                placeholder="Value or outcome",
                id="personal-context-value",
            )
            yield Static("Polarity", classes="settings-input-label")
            yield Select(
                (("Like", "like"), ("Dislike", "dislike")),
                value=getattr(payload, "polarity", "like"),
                allow_blank=False,
                disabled=kind != "preference",
                id="personal-context-polarity",
            )
            yield Static("Syncability", classes="settings-input-label")
            yield Select(
                (
                    ("Syncable", SyncMode.SYNCABLE.value),
                    ("Device only", SyncMode.DEVICE_ONLY.value),
                ),
                value=(
                    record.controls.sync_mode.value
                    if record is not None
                    else SyncMode.SYNCABLE.value
                ),
                allow_blank=False,
                id="personal-context-sync-mode",
            )
            yield Static(
                "An authorized home server can read syncable content. Device-only content stays on this device.",
                id="personal-context-sync-privacy",
                classes="settings-inline-guidance",
            )
            yield Static("Visibility", classes="settings-input-label")
            yield Select(
                (
                    ("Agent visible", AgentVisibility.AGENT_VISIBLE.value),
                    ("User only", AgentVisibility.USER_ONLY.value),
                ),
                value=(
                    record.controls.agent_visibility.value
                    if record is not None
                    else AgentVisibility.AGENT_VISIBLE.value
                ),
                allow_blank=False,
                id="personal-context-visibility",
            )
            yield Static("Retention", classes="settings-input-label")
            yield Select(
                (
                    ("Preserve current expiry", "preserve"),
                    ("Expire after 30 days", "30_days"),
                    ("No expiry", "no_expiry"),
                    ("Not applicable", "not_applicable"),
                ),
                value=retention,
                allow_blank=False,
                disabled=kind != "working_context",
                id="personal-context-retention",
            )
            yield Static(
                "", id="personal-context-editor-error", classes="settings-inline-error"
            )
            with Horizontal(classes="personal-context-toolbar"):
                yield Button("Save", id="personal-context-save", variant="primary")
                yield Button("Cancel", id="personal-context-cancel")

    def _control_view_state(self) -> tuple[object, ...]:
        """Return the local state used to compose indexed rows and actions."""
        return (
            self.editor_mode,
            self.selected_record_id,
            self.selected_deleted_record_id,
            self.selected_scope_id,
            self.interview_mode,
            self.load_failed,
            self.purge_busy,
            self.purge_controls,
        )

    def _rendered_control_is_current(self, control: Button | Select) -> bool:
        try:
            current = self.query_one(f"#{control.id}")
        except QueryError:
            return False
        return (
            control is current
            and getattr(control, "_personal_context_snapshot", None) is self.snapshot
            and getattr(control, "_personal_context_view_state", None)
            == self._control_view_state()
        )

    @on(Button.Pressed)
    def handle_button_pressed(self, event: Button.Pressed) -> None:
        button_id = event.button.id or ""
        if not button_id.startswith("personal-context-"):
            return
        event.stop()
        if not self._rendered_control_is_current(event.button):
            return
        if (
            button_id
            not in {
                "personal-context-reload",
                "personal-context-check-server-deletion",
                "personal-context-finish-server-deletion",
            }
            and not self.profile_actions_available
        ):
            return
        if button_id == "personal-context-reload":
            self._launch_purge("status")
            self.load_records(retry_locked=True)
        elif button_id == "personal-context-check-server-deletion":
            self._launch_purge("check")
        elif button_id == "personal-context-finish-server-deletion":
            self._launch_purge("finish")
        elif button_id == "personal-context-runtime":
            self._toggle_runtime()
        elif button_id == "personal-context-add":
            self.action_add_record()
        elif button_id == "personal-context-edit":
            self.action_edit_record()
        elif button_id == "personal-context-delete":
            self.action_delete_record()
        elif button_id == "personal-context-archive-restore":
            self._archive_or_restore()
        elif button_id == "personal-context-cancel":
            self.editor_mode = ""
        elif button_id == "personal-context-save":
            self._save_editor()
        elif button_id == "personal-context-create":
            self._run_mutation(
                self._require_service().create_profile, "Profile created."
            )
        elif button_id == "personal-context-start-fresh":
            self._confirm_start_fresh()
        elif button_id == "personal-context-finish-removal":
            self._run_mutation(
                self._require_service().finish_secure_removal,
                "Secure removal finished.",
            )
        elif button_id == "personal-context-remove-local":
            self._confirm_remove_local()
        elif button_id == "personal-context-export-plaintext":
            self.action_export_profile()
        elif button_id == "personal-context-export-recovery":
            self._start_recovery_export()
        elif button_id == "personal-context-run-interview":
            self.action_run_interview()
        elif button_id == "personal-context-link-server":
            self.action_link_server()
        elif button_id == "personal-context-restore-review":
            path = self._repository_path(self._service)
            service = self._service
            damaged = self._damaged

            def review() -> None:
                # TASK-40140, owner decision 2026-11-13: re-encrypt first, so a
                # failure leaves the profile readable and the review offered.
                # Owner decisions 2026-11-14/15: the damaged objects shown go too.
                try:
                    service.reencrypt_after_restore(expected_damaged=damaged)
                except BaseException:
                    # A refusal (say, the count changed) reloads the review, so
                    # the current count shows before the next confirm.
                    self.app.call_from_thread(self.load_records)
                    raise
                approve_restore_review(path)

            self.notify("Re-encrypting the restored profile under a new key…")
            self._run_mutation(
                review, "Restored profile reviewed and re-encrypted under a new key."
            )
        elif button_id.startswith("personal-context-proposal-"):
            self._review_proposal_index(button_id)
        elif button_id.startswith("personal-context-record-"):
            self._select_record_index(button_id)
        elif button_id.startswith("personal-context-deleted-"):
            try:
                row = self._visible_deleted_records()[int(button_id.rsplit("-", 1)[1])]
            except (IndexError, ValueError):
                return
            self.editor_mode = ""
            self.selected_record_id = ""
            self.selected_deleted_record_id = row.subject.object_id

    def _proposal_label(self, proposal) -> str:
        payload = (
            proposal.proposed_record.payload
            if proposal.proposed_record is not None
            else None
        )
        target = self._proposal_target(proposal)
        subject = _bounded_label(
            getattr(
                payload
                if payload is not None
                else (target.payload if target else None),
                "subject",
                "target unavailable",
            )
        )
        scope_label = next(
            (
                scope.label
                for scope in (self.snapshot.scopes if self.snapshot else ())
                if scope.scope.scope_id == proposal.scope_id
            ),
            "Unknown scope",
        )
        return f"{proposal.operation.value.title()} · {subject} · {scope_label}"

    def _proposal_target(self, proposal) -> ProfileRecord | None:
        """Resolve only the exact agent-visible target named by a proposal."""

        if self.snapshot is None or proposal.proposed_record is not None:
            return None
        return next(
            (
                record
                for record in self.snapshot.records
                if record.record_id == proposal.target_record_id
                and record.version_id == proposal.base_version_id
                and record.scope_id == proposal.scope_id
                and record.controls.agent_visibility is AgentVisibility.AGENT_VISIBLE
            ),
            None,
        )

    def _review_proposal_index(self, button_id: str) -> None:
        if self.snapshot is None:
            return
        try:
            index = int(button_id.rsplit("-", 1)[1])
            proposal = self.snapshot.proposals[index]
        except (IndexError, ValueError):
            return
        scope_label = next(
            (
                scope.label
                for scope in self.snapshot.scopes
                if scope.scope.scope_id == proposal.scope_id
            ),
            "Unknown scope",
        )
        try:
            proposal_service = self._require_service().proposal_service()
        except Exception:
            self.notify(
                "Proposal review is unavailable in this Settings session.",
                severity="warning",
            )
            return
        self._proposal_review = PersonalContextProposalReviewModal(
            proposal_service,
            proposal=proposal,
            scope_label=scope_label,
            target_record=self._proposal_target(proposal),
            provenance_subject=self._provenance_subject(
                "proposal", proposal.proposal_id
            ),
            provenance_service_loader=self._fresh_service,
            provenance_current_service_getter=self._current_service_getter,
        )
        self.app.push_screen(
            self._proposal_review,
            callback=self._proposal_review_finished,
        )

    def _proposal_review_finished(self, result: ProposalReviewResult | None) -> None:
        self._proposal_review = None
        self.load_records()
        if result is None:
            return
        copy = (
            "Proposal accepted." if result.state == "accepted" else "Proposal rejected."
        )
        self.notify(copy, severity="information")

    def _select_record_index(self, button_id: str) -> None:
        if self.snapshot is None:
            return
        try:
            index = int(button_id.rsplit("-", 1)[1])
            self.selected_deleted_record_id = ""
            self.selected_record_id = self._visible_records()[index].record_id
        except (IndexError, ValueError):
            return

    @on(Select.Changed)
    def handle_select_changed(self, event: Select.Changed) -> None:
        select_id = event.select.id or ""
        if not select_id.startswith("personal-context-"):
            return
        if not self._rendered_control_is_current(event.select):
            return
        if select_id == "personal-context-scope-filter":
            if event.value is Select.BLANK:
                return
            self.selected_scope_id = str(event.value)
            visible_records = self._visible_records()
            visible_ids = {record.record_id for record in visible_records}
            if self.selected_record_id not in visible_ids:
                self.selected_record_id = (
                    visible_records[0].record_id if visible_records else ""
                )
            self._refresh_settings_shortcuts()
            return
        if select_id == "personal-context-interview-mode":
            if event.value is not Select.BLANK:
                self.interview_mode = str(event.value)
            return
        if select_id == "personal-context-kind":
            if event.value is Select.BLANK:
                return
            try:
                polarity = self.query_one("#personal-context-polarity", Select)
                retention = self.query_one("#personal-context-retention", Select)
            except QueryError:
                return
            kind = str(event.value)
            polarity.disabled = kind != "preference"
            retention.disabled = kind != "working_context"
            if self.editor_mode != "edit":
                retention.value = (
                    "30_days" if kind == "working_context" else "not_applicable"
                )
            return
        if not select_id.startswith("personal-context-authority-"):
            return
        if self.snapshot is None or event.value is Select.BLANK:
            return
        try:
            index = int(select_id.rsplit("-", 1)[1])
            scope_id = self.snapshot.scopes[index].scope.scope_id
            authority = AgentAuthority(str(event.value))
        except (IndexError, ValueError):
            return
        if self.snapshot.scopes[index].authority is authority:
            return
        expected_policy_version_id = self.snapshot.scopes[index].policy_version_id
        self._run_mutation(
            lambda: self._require_service().set_scope_authority(
                scope_id,
                authority,
                expected_policy_version_id=expected_policy_version_id,
            ),
            "Scope authority updated.",
        )

    def action_add_record(self) -> None:
        if self.snapshot is None:
            self.notify("Create a profile before adding records.", severity="warning")
            return
        if not any(scope.linked for scope in self.snapshot.scopes):
            self.notify(
                "No linked scope is available. Relink a workspace before adding records.",
                severity="warning",
            )
            return
        self.editor_mode = "add"

    def _selected_interview_scope(self):
        if self.snapshot is None:
            return None
        if self.selected_scope_id != _ALL_SCOPES:
            scope = self._scope_snapshot(self.selected_scope_id)
            return scope if scope is not None and scope.linked else None
        selected = self._selected_record()
        if selected is not None:
            scope = self._scope_snapshot(selected.scope_id)
            return scope if scope is not None and scope.linked else None
        return next(
            (
                scope
                for scope in self.snapshot.scopes
                if scope.linked and scope.scope.kind.value == "global"
            ),
            None,
        )

    def action_run_interview(self) -> None:
        """Launch a re-interview for the currently selected eligible scope."""

        scope = self._selected_interview_scope()
        if scope is None:
            self.notify(
                "Select a linked global or workspace scope before running an interview.",
                severity="warning",
            )
            return
        launcher = self._interview_launcher
        if launcher is None:
            launcher = getattr(self.app, "launch_personal_context_interview", None)
        if not callable(launcher):
            self.notify(
                "Interview setup is unavailable in this Settings session.",
                severity="warning",
            )
            return
        try:
            selected_mode = self.query_one(
                "#personal-context-interview-mode", Select
            ).value
        except QueryError:
            selected_mode = self.interview_mode
        mode = (
            str(selected_mode)
            if selected_mode is not Select.BLANK
            else self.interview_mode
        )
        kind = "global" if scope.scope.kind.value == "global" else "workspace"
        if kind == "global":
            kind = "personal"
        try:
            launcher(kind, scope.scope.scope_id, mode)
        except Exception:
            self.notify(
                "Interview setup is unavailable in this Settings session.",
                severity="warning",
            )

    def _link_launcher_available(self) -> bool:
        if callable(self._link_launcher):
            return True
        try:
            return callable(getattr(self.app, "launch_personal_context_link", None))
        except Exception:
            return False

    def action_link_server(self) -> None:
        """Open the app-owned reviewed first-link flow."""

        launcher = self._link_launcher
        if launcher is None:
            launcher = getattr(self.app, "launch_personal_context_link", None)
        if not callable(launcher):
            self.notify(
                "Profile linking requires an authenticated home server.",
                severity="warning",
            )
            return
        try:
            launcher()
        except Exception:
            self.notify(
                "Profile linking could not start. Check the active server and try again.",
                severity="error",
            )

    def action_edit_record(self) -> None:
        record = self._selected_record()
        if record is None:
            self.notify("Select a profile record first.", severity="warning")
            return
        scope = self._scope_snapshot(record.scope_id)
        if scope is None or not scope.linked:
            self.notify(
                "This record's workspace is no longer linked, so it is browse and export only. Relink it before editing.",
                severity="warning",
            )
            return
        self.editor_mode = "edit"

    def action_delete_record(self) -> None:
        record = self._selected_record()
        if record is None:
            self.notify("Select a profile record first.", severity="warning")
            return
        if not self._record_is_linked(record):
            self.notify(
                "This unlinked workspace record is browse and export only. Relink it before deleting.",
                severity="warning",
            )
            return
        self.run_worker(
            self._delete_after_confirmation(record),
            group="personal-context-delete-confirm",
            exclusive=True,
            exit_on_error=False,
        )

    def action_export_profile(self) -> None:
        self.run_worker(
            self._choose_plaintext_export(),
            group="personal-context-export-picker",
            exclusive=True,
            exit_on_error=False,
        )

    def _toggle_runtime(self) -> None:
        if self.snapshot is None:
            return
        enabled = not self.snapshot.status.runtime_enabled
        self._run_mutation(
            lambda: self._require_service().set_runtime_enabled(enabled),
            "Agent use enabled." if enabled else "Agent use disabled.",
        )

    def _archive_or_restore(self) -> None:
        record = self._selected_record()
        if record is None:
            return
        if not self._record_is_linked(record):
            self.notify(
                "This unlinked workspace record is browse and export only. Relink it before changing its state.",
                severity="warning",
            )
            return
        if record.state is RecordState.ARCHIVED:

            def operation() -> Any:
                return self._require_service().restore_record(
                    record.record_id, expected_version_id=record.version_id
                )

            message = "Record restored."
        else:

            def operation() -> Any:
                return self._require_service().archive_record(
                    record.record_id, expected_version_id=record.version_id
                )

            message = "Record archived."
        self._run_mutation(operation, message)

    def _save_editor(self) -> None:
        current = self._selected_record() if self.editor_mode == "edit" else None
        try:
            kind = str(self.query_one("#personal-context-kind", Select).value)
            scope_id = str(self.query_one("#personal-context-scope", Select).value)
            subject = self.query_one("#personal-context-subject", Input).value.strip()
            value = self.query_one("#personal-context-value", Input).value.strip()
            polarity = str(self.query_one("#personal-context-polarity", Select).value)
            sync_mode = SyncMode(
                str(self.query_one("#personal-context-sync-mode", Select).value)
            )
            visibility = AgentVisibility(
                str(self.query_one("#personal-context-visibility", Select).value)
            )
            retention = str(self.query_one("#personal-context-retention", Select).value)
            payload = self._payload(kind, subject, value, polarity)
        except (QueryError, TypeError, ValueError):
            self._show_editor_error("Enter a valid subject and value.")
            return
        if current is not None and kind != current.kind.value:
            self._show_editor_error(
                "Kind cannot be changed while editing. Create a new record for another kind."
            )
            return
        if current is not None and scope_id != current.scope_id:
            self._show_editor_error(
                "Scope cannot be changed while editing. Create a new record in the other scope."
            )
            return
        scope = self._scope_snapshot(current.scope_id if current else scope_id)
        if scope is None or not scope.linked:
            self._show_editor_error(
                "This workspace is no longer linked. Relink it before saving."
            )
            return
        controls = ProfileControls(sync_mode=sync_mode, agent_visibility=visibility)
        semantic_key = (
            None
            if kind == "legacy_unclassified"
            else SemanticKey(namespace=kind, subject=subject)
        )
        expires_at = None
        no_expiry: bool | None = None
        if kind == "working_context":
            if retention == "no_expiry":
                no_expiry = True
            elif retention == "30_days" and current is not None:
                expires_at = self._require_service().clock() + timedelta(days=30)
        if current is None:

            def operation() -> Any:
                return self._require_service().create_manual_record(
                    scope_id=scope_id,
                    payload=payload,
                    semantic_key=semantic_key,
                    controls=controls,
                    expires_at=expires_at,
                    no_expiry=no_expiry is True,
                )

        else:
            mutation = RecordMutation(
                payload=payload,
                semantic_key=semantic_key,
                clear_semantic_key=kind == "legacy_unclassified",
                controls=controls,
                expires_at=expires_at,
                no_expiry=no_expiry,
            )

            def operation() -> Any:
                return self._require_service().update_record(
                    current.record_id,
                    mutation,
                    expected_version_id=current.version_id,
                )

        self._run_mutation(operation, "Profile record saved.", close_editor=True)

    @staticmethod
    def _payload(kind: str, subject: str, value: str, polarity: str):
        if kind == "legacy_unclassified":
            return LegacyUnclassifiedPayload(text=value)
        if kind == "preference":
            return PreferencePayload(subject=subject, value=value, polarity=polarity)
        payload_types = {
            "identity": IdentityPayload,
            "relationship": RelationshipPayload,
            "correction": CorrectionPayload,
            "constraint": ConstraintPayload,
            "goal": GoalPayload,
            "convention": ConventionPayload,
            "working_context": WorkingContextPayload,
        }
        payload_type = payload_types[kind]
        key = "outcome" if kind == "goal" else "value"
        return payload_type(**{"subject": subject, key: value})

    def _show_editor_error(self, message: str) -> None:
        try:
            self.query_one("#personal-context-editor-error", Static).update(message)
        except QueryError:
            pass

    def _run_mutation(
        self,
        operation: Callable[[], Any],
        success_message: str,
        *,
        close_editor: bool = False,
        reload_removed_on_failure: bool = False,
    ) -> None:
        if not self.profile_actions_available:
            return
        self._invalidate_provenance()
        self.run_worker(
            lambda: self._perform_mutation(
                operation,
                success_message,
                close_editor,
                reload_removed_on_failure,
            ),
            thread=True,
            group="personal-context-mutation",
            exclusive=True,
            exit_on_error=False,
        )

    def _perform_mutation(
        self,
        operation: Callable[[], Any],
        success_message: str,
        close_editor: bool,
        reload_removed_on_failure: bool,
    ) -> None:
        try:
            operation()
        except ProfileKeyCollisionError:
            self.app.call_from_thread(self._mutation_key_collision)
        except ProfileConflictError:
            self.app.call_from_thread(self._mutation_conflict)
        except Exception as error:
            if getattr(error, "reason_code", None) == AMBIGUOUS_SCOPES:
                self.app.call_from_thread(
                    self.notify, _AMBIGUOUS_SCOPES_COPY + ".", severity="error"
                )
                return
            if reload_removed_on_failure:
                try:
                    snapshot = self._require_service().settings_snapshot()
                except Exception:
                    snapshot = None
                if (
                    snapshot is not None
                    and snapshot.status.state is ProfileOperationalState.REMOVED
                ):
                    self.app.call_from_thread(self._removal_incomplete, snapshot)
                    return
            self.app.call_from_thread(self._mutation_failed)
        else:
            self.app.call_from_thread(
                self._mutation_succeeded, success_message, close_editor
            )

    def _mutation_key_collision(self) -> None:
        self._show_editor_error(_COLLISION_COPY)
        self.notify(_COLLISION_COPY, severity="warning")

    def _mutation_conflict(self) -> None:
        self.editor_mode = ""
        self.notify(
            "Profile changed elsewhere; reloaded the latest version. Review and try again.",
            severity="warning",
        )
        self.load_records()

    def _mutation_failed(self) -> None:
        self.notify(
            "The profile change could not be saved. Private details were not displayed.",
            severity="error",
        )

    def _removal_incomplete(self, snapshot: PersonalContextSettingsSnapshot) -> None:
        self._load_generation += 1
        self.editor_mode = ""
        self._apply_snapshot(self._load_generation, snapshot)
        self.notify(
            "Local profile content was removed, but secure key deletion is incomplete. Finish secure removal to retry.",
            severity="warning",
        )

    def _mutation_succeeded(self, message: str, close_editor: bool) -> None:
        if close_editor:
            self.editor_mode = ""
        self.notify(message)
        self.load_records()

    async def _delete_after_confirmation(self, record: ProfileRecord) -> None:
        confirmed = await self.app.push_screen_wait(
            ConfirmationDialog(
                title="Delete profile record?",
                message=(
                    f"Delete {self._record_target_label(record)}? This removes the "
                    "record from this profile generation."
                ),
                confirm_label="Delete record",
            )
        )
        if confirmed:
            self._run_mutation(
                lambda: self._require_service().delete_record(
                    record.record_id, expected_version_id=record.version_id
                ),
                "Record deleted.",
            )

    def _record_target_label(self, record: ProfileRecord) -> str:
        scope = self._scope_snapshot(record.scope_id)
        scope_label = scope.label if scope is not None else "Unknown scope"
        payload = record.payload
        subject = getattr(payload, "subject", "note") if payload is not None else "note"
        kind = record.kind.value.replace("_", " ").title()
        return f"{scope_label} · {kind} · {subject}"

    def _confirm_remove_local(self) -> None:
        self.run_worker(
            self._remove_after_confirmation(),
            group="personal-context-remove-confirm",
            exclusive=True,
            exit_on_error=False,
        )

    async def _remove_after_confirmation(self) -> None:
        confirmed = await self.app.push_screen_wait(
            ConfirmationDialog(
                title="Remove local profile?",
                message=(
                    "This is the only local copy. It permanently destroys encrypted "
                    "profile content and keys. This is not Delete Everywhere."
                ),
                confirm_label="Remove local copy",
            )
        )
        if confirmed:
            self._run_mutation(
                lambda: self._require_service().remove_local_profile(
                    confirm_only_copy=True
                ),
                "Local profile removed.",
                reload_removed_on_failure=True,
            )

    def _confirm_start_fresh(self) -> None:
        self.run_worker(
            self._start_fresh_after_confirmation(),
            group="personal-context-fresh-confirm",
            exclusive=True,
            exit_on_error=False,
        )

    async def _start_fresh_after_confirmation(self) -> None:
        confirmed = await self.app.push_screen_wait(
            ConfirmationDialog(
                title="Start a fresh profile?",
                message="Create new encrypted storage and a new profile generation now?",
                confirm_label="Start Fresh",
            )
        )
        if confirmed:
            self._run_mutation(
                self._require_service().start_fresh_profile,
                "Fresh profile created.",
            )

    async def _choose_plaintext_export(self) -> None:
        from ..enhanced_file_picker import EnhancedFileSave

        scope_ids, scope_label = self._selected_export_scope()
        selected = await self.app.push_screen_wait(
            EnhancedFileSave(
                location=str(Path.home()),
                title="Export plaintext profile",
                default_filename="personal-context.json",
                context="personal_context_plaintext_export",
            )
        )
        if selected is None:
            return
        destination = Path(selected)
        confirm_overwrite = destination.exists()
        overwrite_copy = (
            " A file already exists at the selected destination and will be replaced."
            if confirm_overwrite
            else ""
        )
        confirmed = await self.app.push_screen_wait(
            ConfirmationDialog(
                title="Export readable profile data?",
                message=(
                    "Plaintext export is not encrypted and may contain sensitive "
                    "preferences or personal context. Protect the selected file. "
                    f"Export scope: {scope_label}.{overwrite_copy}"
                ),
                confirm_label=(
                    "Replace and export" if confirm_overwrite else "Export plaintext"
                ),
            )
        )
        if confirmed:
            self._run_export(
                lambda: self._require_service().export_plaintext(
                    ExportRequest(
                        destination=destination,
                        confirm_plaintext=True,
                        scope_ids=scope_ids,
                        confirm_overwrite=confirm_overwrite,
                    )
                ),
                "Plaintext profile exported.",
            )

    def _start_recovery_export(self) -> None:
        self.run_worker(
            self._choose_recovery_export(),
            group="personal-context-recovery-picker",
            exclusive=True,
            exit_on_error=False,
        )

    async def _choose_recovery_export(self) -> None:
        from ..enhanced_file_picker import EnhancedFileSave

        selected = await self.app.push_screen_wait(
            EnhancedFileSave(
                location=str(Path.home()),
                title="Export encrypted recovery copy",
                default_filename="personal-context-recovery.json",
                context="personal_context_recovery_export",
            )
        )
        if selected is None:
            return
        destination = Path(selected)
        confirm_overwrite = destination.exists()
        if confirm_overwrite:
            confirmed = await self.app.push_screen_wait(
                ConfirmationDialog(
                    title="Replace existing recovery copy?",
                    message=(
                        "A file already exists at the selected destination and will be replaced."
                    ),
                    confirm_label="Replace file",
                )
            )
            if not confirmed:
                return
        passphrase = await self.app.push_screen_wait(RecoveryPassphraseDialog())
        if passphrase:
            self._run_export(
                lambda: self._require_service().export_recovery(
                    RecoveryExportRequest(
                        destination=destination,
                        passphrase=passphrase,
                        confirm_overwrite=confirm_overwrite,
                    )
                ),
                "Encrypted recovery copy exported.",
            )

    def _run_export(self, operation: Callable[[], Any], message: str) -> None:
        self.run_worker(
            lambda: self._perform_export(operation, message),
            thread=True,
            group="personal-context-export-write",
            exclusive=True,
            exit_on_error=False,
        )

    def _perform_export(self, operation: Callable[[], Any], message: str) -> None:
        try:
            operation()
        except Exception:
            self.app.call_from_thread(
                self.notify,
                "Export failed. Check the selected destination and try again.",
                severity="error",
            )
        else:
            self.app.call_from_thread(self.notify, message)
