"""Review an exact Copy destination and the frozen owner decisions."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Select, Static

from ...Research_Workspace.contracts import (
    QualifiedWorkspaceRef,
    ResearchCapability,
    WorkspaceDataSource,
)
from ...Research_Workspace.copy_models import (
    CopyConflictChoice,
    CopyReason,
    CopyTreatment,
    ResearchCopyManifest,
)
from ...Widgets.modal_dismissal import SafeModalDismissMixin

if TYPE_CHECKING:
    from .sharing_dialog import WorkspaceShareDraft


_TREATMENT_LABELS = {
    CopyTreatment.CONTENT: "Copy content",
    CopyTreatment.REFERENCE: "Reference",
    CopyTreatment.METADATA_ONLY: "Metadata only",
    CopyTreatment.OMIT: "Omit",
    CopyTreatment.BLOCKED: "Blocked",
}
_REASONS = {
    CopyReason.NONE: "",
    CopyReason.OWNER_UNSUPPORTED: "This item needs a supported destination owner.",
    CopyReason.LOCAL_ONLY: "This item is restricted to its original device.",
    CopyReason.CHOOSE_CONFLICT: "Choose how to handle the existing destination item.",
    CopyReason.REPLACE_UNAVAILABLE: "Choose Copy as new or Keep destination. Replacement requires an exact owner version.",
    CopyReason.SOURCE_REVISION_REQUIRED: "Refresh the source to capture its owner revision.",
}
_CHOICES = (
    ("Keep destination", CopyConflictChoice.KEEP_DESTINATION),
    ("Copy as new", CopyConflictChoice.COPY_AS_NEW),
    ("Reference existing", CopyConflictChoice.REFERENCE_EXISTING),
    ("Replace destination", CopyConflictChoice.REPLACE_DESTINATION),
    ("Omit", CopyConflictChoice.OMIT),
    ("Cancel Copy", CopyConflictChoice.CANCEL),
)


class ResearchWorkspaceActions(SafeModalDismissMixin, ModalScreen[str | None]):
    BINDINGS = [Binding("escape", "request_safe_cancel", "Close", show=False)]
    SAFE_MODAL_CONTENT = "#research-workspace-actions-dialog"

    def __init__(
        self,
        ref: QualifiedWorkspaceRef | None,
        *,
        authority: WorkspaceDataSource,
        catalog_ready: bool,
        capabilities: Mapping[str, ResearchCapability],
        can_copy: bool,
        can_share: bool,
        presentation_available: bool,
        pinned: bool,
    ) -> None:
        super().__init__()
        self.ref = ref
        self.authority = authority
        self.catalog_ready = catalog_ready
        self.capabilities = capabilities
        self.can_copy = can_copy
        self.can_share = can_share
        self.presentation_available = presentation_available
        self.pinned = pinned

    def compose(self) -> ComposeResult:
        with Vertical(
            id="research-workspace-actions-dialog",
            classes="research-transfer-dialog research-transfer-scroll-dialog research-wide-dialog",
        ):
            yield Static("Workspace actions", classes="research-pane-title")
            yield Static(f"{self.authority.value.title()} data")
            with VerticalScroll(name="Workspace commands", classes="research-transfer-scroll"):
                yield from self._lifecycle_commands()
                if self.presentation_available:
                    yield from self._presentation_commands()
                if self.ref is not None and self.catalog_ready:
                    yield from self._transfer_commands()
            yield Button("Close", id="research-action-close", compact=True)

    def _lifecycle_commands(self) -> ComposeResult:
        create = self.capabilities.get("create")
        yield Button(
            "New workspace",
            id="research-action-new",
            compact=True,
            disabled=not self.catalog_ready or bool(create and not create.available),
        )
        yield Button(
            "Archived workspaces",
            id="research-action-archived",
            compact=True,
            disabled=not self.catalog_ready,
        )
        yield Button(
            "Workspace templates…",
            id="research-action-templates",
            compact=True,
            disabled=not self.catalog_ready or bool(create and not create.available),
        )
        yield Button("Manage Local Workspaces…", id="research-action-settings-workspaces", compact=True)
        if self.authority is WorkspaceDataSource.LOCAL:
            yield Button(
                "Import workspace bundle…",
                id="research-action-import",
                compact=True,
                disabled=not self.catalog_ready
                or bool(create and not create.available),
            )
        if self.ref is None or not self.catalog_ready:
            return
        commands = [
            ("rename", "Rename workspace", "update"),
            ("archive", "Archive workspace", "archive"),
        ]
        if self.authority is WorkspaceDataSource.LOCAL:
            commands.insert(
                1, ("duplicate", "Duplicate workspace details", "duplicate")
            )
        for action, label, key in commands:
            capability = self.capabilities.get(key)
            yield Button(
                label,
                id=f"research-action-{action}",
                compact=True,
                disabled=not capability or not capability.available,
            )
            if capability and not capability.available:
                yield Static(
                    f"{capability.owner} · {capability.user_message} {capability.recovery_action}",
                    markup=False,
                )
        if self.authority is WorkspaceDataSource.LOCAL:
            yield Button(
                "Delete in Settings…", id="research-action-delete-local", compact=True
            )
        else:
            yield Button("Duplicate workspace", id="research-action-duplicate", compact=True, disabled=True)
            yield Static(
                "Server Workspaces has no verified duplicate. Review Copy to Local to transfer supported items.",
                markup=False,
            )
            yield Button("Delete workspace", id="research-action-delete-server", compact=True, disabled=True)
            yield Static(
                "Server Workspaces cannot check the version during deletion. Archive this workspace here.",
                markup=False,
            )

    def _presentation_commands(self) -> ComposeResult:
        yield Button("Recent workspaces", id="research-action-recent", compact=True)
        yield Button("Pinned workspaces", id="research-action-pinned", compact=True)
        if self.ref is not None:
            if self.pinned:
                yield Button(
                    "Unpin workspace", id="research-action-unpin", compact=True
                )
            else:
                yield Button("Pin workspace", id="research-action-pin", compact=True)
            yield Button("Customize banner…", id="research-action-banner", compact=True)
            yield Button("Split workspace…", id="research-action-split", compact=True)

    def _transfer_commands(self) -> ComposeResult:
        yield Button(
            "Open in Console", id="research-action-console", compact=True,
            disabled=self.authority is not WorkspaceDataSource.LOCAL,
        )
        if self.authority is not WorkspaceDataSource.LOCAL:
            yield Static("Choose a Local workspace to open its context in Console.")
        yield Button("Collections", id="research-action-collections", compact=True)
        yield Button("Export BibTeX…", id="research-action-bibtex", compact=True)
        if self.authority is WorkspaceDataSource.LOCAL:
            yield Button("Export bundle", id="research-action-export", compact=True)
            yield Button(
                "Copy to Server",
                id="research-action-copy-server",
                compact=True,
                disabled=not self.can_copy,
            )
            yield Button(
                "Copy to Server and Share",
                id="research-action-copy-server-share",
                compact=True,
                disabled=not self.can_copy,
            )
        else:
            yield Button("Import workspace bundle…", id="research-action-import", compact=True, disabled=True)
            yield Button("Export bundle", id="research-action-export", compact=True, disabled=True)
            yield Static(
                "Workspace bundles use Local Notes and Artifacts. Review Copy for transfers involving this Server workspace.",
                markup=False,
            )
            yield Button(
                "Copy to Local",
                id="research-action-copy-local",
                compact=True,
                disabled=not self.can_copy,
            )
            yield Button(
                "Share",
                id="research-action-share",
                compact=True,
                disabled=not self.can_share,
            )
        yield Button(
            "Copy receipts",
            id="research-action-receipts",
            compact=True,
            disabled=not self.can_copy,
        )
        if not self.can_copy:
            yield Static(
                "Configure both workspace authorities to use Copy.", markup=False
            )

    @on(Button.Pressed)
    def select_action(self, event: Button.Pressed) -> None:
        if event.button.disabled:
            return
        action = (event.button.id or "").removeprefix("research-action-")
        self.dismiss(None if action == "close" else action)


@dataclass(frozen=True, slots=True)
class ResearchCopyTarget:
    ref: QualifiedWorkspaceRef
    name: str = ""
    share_draft: WorkspaceShareDraft | None = None


class ResearchCopyTargetDialog(
    SafeModalDismissMixin, ModalScreen[ResearchCopyTarget | None]
):
    BINDINGS = [Binding("escape", "request_safe_cancel", "Cancel", show=False)]
    SAFE_MODAL_CONTENT = "#research-copy-target-dialog"

    def __init__(
        self,
        *,
        server_ref: QualifiedWorkspaceRef | None = None,
        default_name: str = "",
        local_workspaces=(),
        allow_sharing_draft: bool = False,
    ) -> None:
        super().__init__()
        self.server_ref = server_ref
        self.default_name = default_name
        self.local_workspaces = tuple(local_workspaces)
        self.allow_sharing_draft = allow_sharing_draft and server_ref is not None
        self._share_draft = None

    def compose(self) -> ComposeResult:
        with Vertical(
            id="research-copy-target-dialog", classes="research-transfer-dialog"
        ):
            yield Static("Copy destination", classes="research-pane-title")
            if self.server_ref:
                yield Static(
                    f"New Server workspace · {self.server_ref.server_profile_id}",
                    markup=False,
                )
                yield Input(
                    self.default_name,
                    placeholder="Workspace name",
                    id="research-copy-name",
                )
            else:
                yield Select(
                    [(Text(row.name), row.ref) for row in self.local_workspaces],
                    prompt="Local workspace",
                    id="research-copy-local-target",
                )
            if self.allow_sharing_draft:
                yield Button(
                    "Share settings", id="research-copy-share-settings", compact=True
                )
            yield Static("", id="research-copy-target-status", markup=False)
            yield Button(
                "Preview Copy",
                id="research-copy-preview",
                compact=True,
                variant="primary",
            )
            yield Button("Cancel", id="research-copy-target-cancel", compact=True)

    @on(Button.Pressed, "#research-copy-preview")
    def preview(self) -> None:
        if self.server_ref is not None:
            name = self.query_one("#research-copy-name", Input).value.strip()
            if name:
                self.dismiss(
                    ResearchCopyTarget(self.server_ref, name, self._share_draft)
                )
                return
        else:
            choice = self.query_one(Select).value
            if isinstance(choice, QualifiedWorkspaceRef):
                self.dismiss(ResearchCopyTarget(choice))
                return
        self.query_one("#research-copy-target-status", Static).update(
            "Choose a destination workspace."
        )

    @on(Button.Pressed, "#research-copy-share-settings")
    def open_share_settings(self) -> None:
        self.run_worker(
            self._configure_sharing(), group="research-copy-share-draft", exclusive=True
        )

    async def _configure_sharing(self) -> None:
        from .sharing_dialog import ResearchSharingDialog

        if self.server_ref is None:
            return
        status = self.query_one("#research-copy-target-status", Static)
        draft = await self.app.push_screen_wait(
            ResearchSharingDialog(
                self.server_ref,
                None,
                current=lambda: self.is_mounted,
                draft=self._share_draft,
                prepare_only=True,
            )
        )
        if draft is not None and self.is_mounted:
            self._share_draft = draft
            status.update("Share settings saved for review after Copy.")

    @on(Button.Pressed, "#research-copy-target-cancel")
    def close(self) -> None:
        self.dismiss(None)


class ResearchCopyPreview(
    SafeModalDismissMixin,
    ModalScreen[bool | dict[int, CopyConflictChoice | None] | None],
):
    BINDINGS = [Binding("escape", "request_safe_cancel", "Cancel", show=False)]
    SAFE_MODAL_CONTENT = "#research-copy-preview-dialog"

    def __init__(self, manifest: ResearchCopyManifest) -> None:
        super().__init__()
        self.manifest = manifest
        self._unsupported = {
            position
            for position, item in enumerate(manifest.items)
            if item.treatment is CopyTreatment.BLOCKED
            and item.conflict is None
            and item.reason
            in {CopyReason.OWNER_UNSUPPORTED, CopyReason.SOURCE_REVISION_REQUIRED}
        }
        self._existing = {
            position
            for position, item in enumerate(manifest.items)
            if item.treatment is CopyTreatment.BLOCKED
            and item.conflict is None
            and item.destination is not None
        }

    def _can_confirm(self) -> bool:
        return any(row.actionable for row in self.manifest.items) and all(
            row.treatment is not CopyTreatment.BLOCKED
            and row.conflict is not CopyConflictChoice.CANCEL
            for row in self.manifest.items
        )

    def compose(self) -> ComposeResult:
        manifest = self.manifest
        destination = manifest.destination
        has_choices = False
        with Vertical(
            id="research-copy-preview-dialog",
            classes="research-transfer-dialog research-transfer-scroll-dialog research-wide-dialog",
        ):
            yield Static("Review Copy", classes="research-pane-title")
            with VerticalScroll(classes="research-transfer-scroll"):
                target = manifest.target_name or destination.workspace_id
                qualified = (
                    f" · {destination.server_profile_id} · {destination.principal_id}"
                    if destination.server_profile_id
                    else ""
                )
                yield Static(
                    f"{manifest.source.workspace_id} → {destination.data_source.value.title()} {target}{qualified}",
                    markup=False,
                )
                yield Static(
                    f"{manifest.estimated_bytes:,} bytes · {len(manifest.items)} items",
                    markup=False,
                )
                yield Static(
                    f"{sum(item.actionable for item in manifest.items)} to copy · "
                    f"{len(self._unsupported)} unsupported · "
                    f"{manifest.omitted_count} left out",
                    id="research-copy-preview-counts",
                    markup=False,
                )
                yield Static(
                    "Device-only pane preferences, folders, annotations, and drafts are excluded.",
                    markup=False,
                )
                if any(
                    item.treatment is CopyTreatment.BLOCKED for item in manifest.items
                ):
                    yield Static("Resolve or omit blocked items before confirming.")
                for position, item in enumerate(manifest.items):
                    version = (
                        f" · version {item.source.version}"
                        if item.source.version is not None
                        else ""
                    )
                    yield Static(
                        f"{_TREATMENT_LABELS[item.treatment]} · {item.source.kind.value.replace('_', ' ')} {manifest.title_of(item)}{version} · {item.estimated_bytes:,} bytes",
                        markup=False,
                    )
                    if item.reason is not CopyReason.NONE:
                        yield Static(_REASONS[item.reason], markup=False)
                    if item.destination is not None:
                        version = (
                            f"version {item.destination.version}"
                            if item.destination.has_revision
                            else "no longer in this workspace"
                        )
                        yield Static(
                            f"Previous destination {item.destination.owner_id} · {version}",
                            markup=False,
                        )
                    if (
                        item.destination is not None
                        or item.treatment is CopyTreatment.BLOCKED
                        or item.conflict is CopyConflictChoice.OMIT
                    ):
                        has_choices = True
                        existing = item.destination is not None
                        choice = item.conflict
                        if not existing and choice is not CopyConflictChoice.OMIT:
                            choice = None
                        yield Select(
                            _CHOICES
                            if existing
                            else [("Omit from this Copy", CopyConflictChoice.OMIT)],
                            id=f"research-copy-choice-{position}",
                            value=choice or Select.NULL,
                            prompt=(
                                "Choose conflict treatment"
                                if existing
                                else "Choose whether to omit this item"
                            ),
                        )
            if self._unsupported:
                yield Button(
                    "Omit all unsupported items",
                    id="research-copy-omit-unsupported",
                    compact=True,
                )
            if self._existing:
                yield Button(
                    "Keep all existing items",
                    id="research-copy-keep-existing",
                    compact=True,
                )
            if has_choices:
                yield Button(
                    "Review Copy choices", id="research-copy-resolve", compact=True
                )
            yield Button(
                "Confirm Copy",
                id="research-copy-confirm",
                compact=True,
                variant="primary",
                disabled=not self._can_confirm(),
            )
            yield Button("Cancel", id="research-copy-preview-cancel", compact=True)

    def _choices(self) -> dict[int, CopyConflictChoice | None]:
        return {
            int(widget.id.rsplit("-", 1)[-1]): (
                widget.value if isinstance(widget.value, CopyConflictChoice) else None
            )
            for widget in self.query(Select)
        }

    @on(Button.Pressed, "#research-copy-resolve")
    def resolve(self) -> None:
        self.dismiss(self._choices())

    @on(Button.Pressed, "#research-copy-omit-unsupported")
    def omit_unsupported(self) -> None:
        self.dismiss(
            self._choices() | dict.fromkeys(self._unsupported, CopyConflictChoice.OMIT)
        )

    @on(Button.Pressed, "#research-copy-keep-existing")
    def keep_existing(self) -> None:
        """Keep every existing item that has no choice yet, picked or reviewed."""
        self.dismiss(
            {
                position: CopyConflictChoice.KEEP_DESTINATION
                if choice is None and position in self._existing
                else choice
                for position, choice in self._choices().items()
            }
        )

    @on(Select.Changed)
    def conflict_changed(self) -> None:
        changed = any(
            choice != self.manifest.items[position].conflict
            for position, choice in self._choices().items()
        )
        self.query_one("#research-copy-confirm", Button).disabled = (
            changed or not self._can_confirm()
        )

    @on(Button.Pressed, "#research-copy-confirm")
    def confirm(self) -> None:
        self.dismiss(True)

    @on(Button.Pressed, "#research-copy-preview-cancel")
    def close(self) -> None:
        self.dismiss(None)
