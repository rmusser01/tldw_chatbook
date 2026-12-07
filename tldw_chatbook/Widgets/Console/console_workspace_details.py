"""Console workspace plumbing details tray (Storage, Sync, Handoff)."""

from __future__ import annotations

import re
from typing import Any

from textual import on
from textual.app import ComposeResult
from textual.containers import Vertical
from textual.message import Message
from textual.widgets import Button, Static

from tldw_chatbook.Widgets.Console.compose_delta import ComposeReadView
from tldw_chatbook.Widgets.Console.console_workspace_context import (
    ConsoleWorkspaceStatusPair,
)
from tldw_chatbook.Widgets.recompose_capture_guard import RecomposeCaptureGuard
from tldw_chatbook.Workspaces.display_state import ConsoleWorkspaceContextState
from tldw_chatbook.Workspaces.models import DEFAULT_WORKSPACE_ID

_AUTHORITY_LABELS = {
    "local registry ready": "local",
    "local-only": "local",
    "server-backed": "server backed",
    "syncing-to-server": "syncing to server",
    "syncing-from-server": "syncing from server",
    "conflict": "conflict",
    "detached": "detached",
    "remote-only": "remote only",
    "runtime-missing": "runtime missing",
}


class ConsoleWorkspaceDetailsTray(RecomposeCaptureGuard, Vertical):
    """Render workspace plumbing status, readiness, and handoff rows."""

    class DefaultPersonaRequested(Message):
        """Open default controls for this explicit workspace, without activating it."""

        def __init__(self, workspace_id: str) -> None:
            super().__init__()
            self.workspace_id = workspace_id

    @on(Button.Pressed, "#console-workspace-default-persona")
    def _edit_default_persona(self, event: Button.Pressed) -> None:
        event.stop()
        self.post_message(self.DefaultPersonaRequested(self.state.workspace_id))

    def __init__(self, state: ConsoleWorkspaceContextState, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._state: Any = None
        #: Top-level state fields the running ``compose`` reads (None outside
        #: one), and the frozen set the last COMPLETED compose read: the
        #: recompose guard's evidence (TASK-36012, as TASK-26836 for the
        #: Conversations tray).
        self._state_field_reads: set[str] | None = None
        self._composed_state_reads: frozenset[str] | None = None
        self.state = state
        self.remove_class(*(name for name in self.classes if name.startswith("h-")))
        self.set_styles(height=None)
        self.add_class("h-auto")
        self.styles.min_height = 0

    @property
    def state(self) -> Any:
        """The tray's display state; records field reads during compose."""
        reads = self._state_field_reads
        if reads is None or self._state is None:
            return self._state
        return ComposeReadView(self._state, reads)

    @state.setter
    def state(self, value: Any) -> None:
        self._state = value

    def sync_state(self, state: ConsoleWorkspaceContextState) -> None:
        """Refresh the mounted workspace details tray from new display state.

        TASK-36012: the Details tray shares the Conversations tray's state, so
        every conversation-browser delta (a send's start and end flip the
        active row's "Running" attention) used to rebuild it -- five mounts and
        a whole-screen layout -- although it renders no browser field. It now
        rebuilds only when a field its last completed ``compose`` read changed.

        Args:
            state: Latest workspace context display state.

        Returns:
            None.
        """
        if state == self._state:
            return
        reads = self._composed_state_reads
        if (
            reads is not None
            and self.is_mounted
            and not getattr(self, "_recompose_required", False)
            and all(
                getattr(state, name) == getattr(self._state, name) for name in reads
            )
        ):
            self._state = state
            return
        self._state = state
        self.refresh(recompose=True)

    @staticmethod
    def _static(text: str, *, id: str, classes: str = "") -> Static:
        """Create a plain Static widget with markup disabled.

        Args:
            text: Text to display.
            id: Textual widget id.
            classes: Optional CSS classes.

        Returns:
            Static widget configured for plain text.
        """
        return Static(str(text), id=id, classes=classes, markup=False)

    @staticmethod
    def _split_status_row(text: str, fallback_label: str) -> tuple[str, str]:
        """Return a scannable label/value pair from legacy status copy.

        Args:
            text: Existing status copy, optionally containing ``label: value``.
            fallback_label: Label to use when ``text`` has no explicit label.

        Returns:
            Tuple of ``(label, value)`` strings for the status row.
        """
        raw = str(text or "").strip()
        label, separator, value = raw.partition(":")
        if separator:
            clean_label = label.strip()
            clean_value = value.strip()
            if clean_label and clean_value:
                return clean_label, clean_value
            if clean_label:
                return clean_label, "unavailable"
        return fallback_label, raw or "unavailable"

    def _status_pair(
        self,
        text: str,
        *,
        label_id: str,
        value_id: str,
        fallback_label: str,
    ) -> ComposeResult:
        """Build a two-column status row for scan-heavy workspace metadata.

        Args:
            text: Source status copy to split into a label/value pair.
            label_id: Textual widget id for the label cell.
            value_id: Textual widget id for the value cell.
            fallback_label: Label used when ``text`` does not provide one.

        Returns:
            ComposeResult yielding the status-pair widget.
        """
        label, value = self._split_status_row(text, fallback_label)
        # The Console rail is intentionally narrow. The former 16-cell
        # "Local file tools" label left too little room for the authority
        # value and painted "Private scratch" as "Priva…" in live UAT.
        # Keep the full underlying status copy while using a concise visible
        # label so the security-relevant value remains readable.
        compact_runtime_label = label == "Local file tools"
        if compact_runtime_label:
            label = "Local files"
        yield ConsoleWorkspaceStatusPair(
            label,
            value,
            label_id=label_id,
            value_id=value_id,
            label_width_floor=12
            if compact_runtime_label or label == "SSH remote"
            else 13,
        )

    def _server_features_unconfigured(self) -> bool:
        """True when sync, server handoff, and ACP are all factory defaults.

        TASK-715: none of these can be configured anywhere in the UI today
        (no production writer for server adapter state, sync status, or ACP
        handoff state), so their default rows are aspirational jargon. They
        collapse into one plain line until any of them reports real state.
        """
        sync = str(self.state.sync_label or "").strip().lower()
        server = str(self.state.server_readiness_label or "").strip().lower()
        acp = str(self.state.acp_handoff_label or "").strip().lower()
        return (
            sync == "sync: not configured"
            and server.startswith("server: local fallback")
            and acp.startswith("acp task/run: unavailable")
        )

    def compose(self) -> ComposeResult:
        """Render workspace status, readiness, runtime, and handoff rows.

        Records the state fields it reads; the record is published only when
        the pass completes, so an abandoned pass leaves no evidence.
        """
        reads: set[str] = set()
        self._state_field_reads = reads
        self._composed_state_reads = None
        try:
            yield from self._compose_rows()
        finally:
            self._state_field_reads = None
        self._composed_state_reads = frozenset(reads)

    def _compose_rows(self) -> ComposeResult:
        collapse_server_features = self._server_features_unconfigured()

        if self.state.workspace_id and self.state.workspace_id != DEFAULT_WORKSPACE_ID:
            yield Button(
                "Default Persona…", id="console-workspace-default-persona", compact=True
            )
            yield self._static(
                "Applies to future new conversations.",
                id="console-workspace-default-persona-scope",
            )

        yield from self._status_pair(
            self._friendly_status_label(self.state.authority_label),
            label_id="console-workspace-authority-label",
            value_id="console-workspace-authority-value",
            fallback_label="Storage",
        )
        if not collapse_server_features:
            yield from self._status_pair(
                self._friendly_status_label(self.state.sync_label),
                label_id="console-workspace-sync-label",
                value_id="console-workspace-sync-value",
                fallback_label="Sync",
            )
        friendly_runtime = self._friendly_status_label(self.state.runtime_label)
        yield from self._status_pair(
            friendly_runtime,
            label_id="console-workspace-runtime-label",
            value_id="console-workspace-runtime-value",
            fallback_label="Local file tools",
        )
        if not friendly_runtime.startswith("SSH remote:"):
            ssh_status = self._ssh_remote_status_text()
            if ssh_status:
                yield from self._status_pair(
                    ssh_status,
                    label_id="console-workspace-ssh-label",
                    value_id="console-workspace-ssh-value",
                    fallback_label="SSH remote",
                )
        if collapse_server_features:
            yield self._static(
                "Server features (sync, handoff, ACP): not configured. "
                "Chats stay local.",
                id="console-workspace-server-features-collapsed",
                classes="console-workspace-recovery",
            )
        else:
            yield from self._status_pair(
                self._friendly_status_label(self.state.server_readiness_label),
                label_id="console-workspace-server-readiness-label",
                value_id="console-workspace-server-readiness-value",
                fallback_label="Server",
            )
            yield self._static(
                self._friendly_detail_copy(self.state.server_readiness_detail),
                id="console-workspace-server-readiness-detail",
                classes="console-workspace-recovery",
            )
        yield self._static(
            "Handoff",
            id="console-workspace-handoff-title",
            classes="destination-section",
        )
        with Vertical(id="console-workspace-handoff-rows"):
            if self.state.handoff_rows:
                for index, row in enumerate(self.state.handoff_rows):
                    portability = "" if row.portable else " (not portable)"
                    yield self._static(
                        f"{row.title} - {row.transfer_policy.value}{portability}",
                        id=f"console-workspace-handoff-{index}",
                        classes="console-workspace-status-row",
                    )
            else:
                yield self._static(
                    "No handoff package is ready.",
                    id="console-workspace-handoff-empty",
                    classes="console-workspace-empty-copy",
                )
        if not collapse_server_features:
            yield from self._status_pair(
                self._friendly_status_label(self.state.acp_handoff_label),
                label_id="console-workspace-handoff-label",
                value_id="console-workspace-handoff-value",
                fallback_label="ACP",
            )
            yield self._static(
                self._friendly_detail_copy(self.state.acp_handoff_detail),
                id="console-workspace-acp-handoff-detail",
                classes="console-workspace-recovery",
            )
            yield self._static(
                self.state.acp_handoff_audit,
                id="console-workspace-acp-handoff-audit",
                classes="console-workspace-recovery",
            )

    def _ssh_remote_status_text(self) -> str | None:
        """Summarize cached SSH remote bindings for the active named workspace."""
        workspace_id = str(self.state.workspace_id or "").strip()
        if not workspace_id or workspace_id == DEFAULT_WORKSPACE_ID:
            return None
        try:
            app = self.app
            registry = app.workspace_registry_service
        except Exception:  # noqa: BLE001 - detached or test harness without registry
            return None
        if registry is None:
            return None
        try:
            list_ssh = registry.list_ssh_bindings
        except AttributeError:
            return None
        try:
            bindings = tuple(list_ssh(workspace_id))
        except Exception:  # noqa: BLE001 - display-only
            return None
        if not bindings:
            return None
        try:
            from tldw_chatbook.Tools.remote_binding_status import (
                cached_status_display,
                get_remote_binding_status_cache,
            )

            cache = get_remote_binding_status_cache()
            severity = {"BLOCKED": 3, "MISSING": 2, "STALE_IDENTITY": 1}
            worst_rank = 0
            worst_display = "ready"
            for binding in bindings:
                binding_id = str(getattr(binding, "binding_id", "") or "")
                if not binding_id:
                    continue
                cached = cache.status(binding_id)
                rank = severity.get(str(getattr(cached, "state", "") or ""), 0)
                if rank > worst_rank:
                    worst_rank = rank
                    worst_display = cached_status_display(binding_id, cache=cache)
        except Exception:  # noqa: BLE001 - display-only, degrade optimistically
            worst_display = "ready"
        count = len(bindings)
        unit = "remote" if count == 1 else "remotes"
        return f"SSH remote: {count} {unit} · {worst_display}"

    @staticmethod
    def _is_ssh_runtime_text(text: str) -> bool:
        lowered = str(text or "").strip().lower()
        return (
            "ssh://" in lowered
            or "ssh-filesystem" in lowered
            or lowered.startswith(("ssh:", "ssh ", "ssh remote"))
        )

    @staticmethod
    def _friendly_status_label(label: str) -> str:
        """Return user-facing workspace status copy for the Console rail."""
        raw = str(label or "").strip()
        normalized = raw.lower()
        if normalized.startswith("authority: unavailable"):
            return "Storage: Unavailable"
        if normalized.startswith("authority:"):
            authority = normalized.partition(":")[2].strip()
            readable = _AUTHORITY_LABELS.get(authority, authority.replace("-", " "))
            return f"Storage: {readable or 'unavailable'}"
        if normalized == "sync: not configured":
            return "Sync: Off"
        if normalized.startswith(
            (
                "ssh remote:",
                "ssh:",
                "ssh folder:",
                "ssh filesystem:",
                "ssh-filesystem:",
            )
        ):
            value = raw.partition(":")[2].strip()
            return f"SSH remote: {value or 'configured'}"
        if normalized.startswith("local file tools:"):
            value = raw.partition(":")[2].strip()
            if ConsoleWorkspaceDetailsTray._is_ssh_runtime_text(value):
                return f"SSH remote: {value}"
            return f"Local file tools: {value}"
        if normalized.startswith("runtime: none, file tools disabled"):
            return "Local file tools: Private scratch"
        if normalized.startswith("runtime: none"):
            return "Local file tools: Private scratch"
        if normalized.startswith("runtime:"):
            value = raw.partition(":")[2].strip()
            if ConsoleWorkspaceDetailsTray._is_ssh_runtime_text(value):
                return f"SSH remote: {value}"
            readiness = re.search(r"(\d+) ready(?:,\s+(\d+) missing)?", normalized)
            if readiness:
                label = f"Local file tools: {readiness.group(1)} ready"
                if readiness.group(2):
                    label = f"{label}, {readiness.group(2)} missing"
                return label
            return raw.replace("Runtime:", "Local file tools:", 1)
        # TASK-715: "Server handoff" (14 cells) wrapped in the 12-cell label
        # column, leaving an orphaned lowercase "handoff" line; and mapping
        # ACP rows to "ACP handoff:" made two different rows share a label
        # with the Handoff package section. Use "Server" / "ACP" - both fit,
        # and the Handoff section title keeps the handoff wording.
        if normalized == "server: local fallback":
            return "Server: Not configured"
        if normalized.startswith("server: unavailable"):
            return "Server: Unavailable"
        if normalized.startswith("server:"):
            return raw
        if normalized.startswith("acp task/run: unavailable"):
            return "ACP: Not configured"
        if normalized.startswith("acp task/run:"):
            return raw.replace("ACP task/run:", "ACP:", 1)
        return raw

    @staticmethod
    def _friendly_detail_copy(copy: str) -> str:
        """Return first-run readable detail while preserving diagnostic intent."""
        raw = str(copy or "").strip()
        normalized = raw.lower()
        if (
            "local registry fallback is active" in normalized
            or "local registry is authoritative" in normalized
        ):
            return "Chats stay local. Connect a server later for explicit handoff."
        if "acp task/run package handoff is not wired" in normalized:
            return "ACP task/run package handoff is not configured yet."
        return raw
