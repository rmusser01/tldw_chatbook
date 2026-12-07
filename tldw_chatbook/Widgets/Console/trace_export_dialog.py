"""Privacy preflight and destination flow for Trace v2 collaboration export."""

from __future__ import annotations

import asyncio
from pathlib import Path

from loguru import logger
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.events import DescendantBlur, DescendantFocus
from textual.screen import ModalScreen
from textual.widgets import Button, Input, RadioButton, RadioSet, Static

from tldw_chatbook.Chat.trace_export_profiles import TraceExportProfile
from tldw_chatbook.Chat.trajectory import TrajectorySnapshot
from tldw_chatbook.Chat.trajectory_export import (
    TraceExportCredentialBlocked,
    TraceExportPreflight,
    TrajectoryExportError,
    build_trace_export,
    preflight_trace_export,
    write_trajectory_export,
)
from tldw_chatbook.Utils.path_validation import validate_path_simple
from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog
from tldw_chatbook.Widgets.modal_dismissal import SafeModalDismissMixin

# Re-exported for this dialog's own (deferred-family) consumers. The shared
# copy/labels/confirmation live in `trace_export_profile_ui` (TASK-23020) so
# the Chat-first-paint-leg exchange export dialog can import them WITHOUT
# resolving this module -- this module's imports above drag the whole
# `Chat/trajectory_export.py` engine, which must stay off that leg
# (TASK-22213; guard:
# `Tests/Packaging/test_exchange_export_trajectory_deferral.py`).
from tldw_chatbook.Widgets.Console.trace_export_profile_ui import (
    EXPORT_STILL_WRITING,
    TRACE_EXPORT_PROFILE_COPY,
    TRACE_EXPORT_PROFILE_LABELS,
    full_trace_confirmation,
)
from tldw_chatbook.Widgets.status_line import set_status_line

#: TASK-33621.8: what the dialog says when the bundle fails its own checks.
#: The checker's text names internal event ids; it goes to the log instead.
#: The failures left after the unrecorded-link repair come from stored data,
#: so the same snapshot fails the same way every time: the copy offers the
#: log for a report, never a retry.
TRACE_EXPORT_VALIDATION_FAILED = (
    "Export failed: part of this Trace could not be checked, so nothing was "
    "written; the app log has the details to include in a bug report."
)

#: The final credential backstop keeps its own words: what stopped the
#: export, never the field that tripped it. Field names survive every
#: profile's scrubbing, so another profile is not offered as a fix.
TRACE_EXPORT_CREDENTIAL_BLOCKED = (
    "Export blocked: something in this Trace still looks like a password or "
    "key after redaction, so nothing was written; the app log has the details "
    "to include in a bug report."
)


def _validation_failure_copy(exc: Exception) -> str:
    """Return the dialog's plain copy for a failed preflight or bundle check.

    Args:
        exc: What preflight or the bundle builder raised.

    Returns:
        The credential-block copy for the final credential check, else the
        generic could-not-be-checked copy.
    """
    if isinstance(exc, TraceExportCredentialBlocked):
        return TRACE_EXPORT_CREDENTIAL_BLOCKED
    return TRACE_EXPORT_VALIDATION_FAILED


def _default_export_directory() -> Path:
    """Return a safe user export directory outside the working tree."""
    home = Path.home()
    downloads = home / "Downloads"
    return downloads if downloads.is_dir() else home


__all__ = [
    "TRACE_EXPORT_PROFILE_COPY",
    "TRACE_EXPORT_PROFILE_LABELS",
    "TraceExportDialog",
    "full_trace_confirmation",
]


class TraceExportDialog(SafeModalDismissMixin, ModalScreen[Path | None]):
    """Choose a privacy profile, inspect its inventory, and atomically export."""

    SAFE_MODAL_CONTENT = "#trace-export-dialog"
    BINDINGS = [
        Binding("escape", "request_safe_cancel", "Cancel", show=False),
    ]

    BUNDLED_SCREEN_CSS = """
    TraceExportDialog {
        align: center middle;
    }
    #trace-export-dialog {
        width: 78;
        max-width: 96%;
        height: 24;
        max-height: 96%;
        border: tall $primary;
        background: $surface;
        padding: 1 2;
        scrollbar-gutter: stable;
    }
    #trace-export-body {
        height: 1fr;
        scrollbar-gutter: stable;
    }
    #trace-export-title {
        height: 1;
        text-style: bold;
    }
    #trace-export-intro,
    #trace-export-profile-copy {
        height: auto;
        margin-top: 1;
    }
    #trace-export-policy,
    #trace-export-inventory,
    #trace-export-selection,
    #trace-export-status {
        height: auto;
    }
    #trace-export-policy {
        color: $warning;
    }
    #trace-export-profiles {
        height: auto;
        margin-top: 1;
    }
    #trace-export-selection {
        text-style: bold;
    }
    #trace-export-selection.is-selector-focused {
        color: $accent;
    }
    #trace-export-path {
        margin-top: 0;
    }
    #trace-export-actions {
        height: 3;
        min-height: 3;
        margin-top: 0;
        align-horizontal: right;
    }
    #trace-export-actions Button.trace-export-action {
        min-width: 10;
        margin-left: 1;
    }
    #trace-export-status.-error {
        color: $error;
    }
    """

    def __init__(
        self,
        snapshot: TrajectorySnapshot,
        *,
        default_path: Path | str | None = None,
    ) -> None:
        super().__init__()
        self._snapshot = snapshot
        self._default_path = str(default_path) if default_path is not None else None
        self._selected_profile = TraceExportProfile.REDACTED_DIAGNOSTIC
        self._preflight: TraceExportPreflight | None = None
        self._writing = False

    @property
    def selected_profile(self) -> TraceExportProfile:
        return self._selected_profile

    def compose(self) -> ComposeResult:
        with Vertical(id="trace-export-dialog"):
            yield Static("Export shared Trace", id="trace-export-title", markup=False)
            yield Static("Analyzing privacy inventory…", id="trace-export-inventory")
            yield Static(
                "Credentials are always blocked in every profile.",
                id="trace-export-policy",
                markup=False,
            )
            yield Static(
                f"Profile: {TRACE_EXPORT_PROFILE_LABELS[self._selected_profile]}",
                id="trace-export-selection",
                markup=False,
            )
            with VerticalScroll(id="trace-export-body"):
                yield Static(
                    "Review exactly what will leave this machine before writing a portable JSON bundle.",
                    id="trace-export-intro",
                    markup=False,
                )
                with RadioSet(id="trace-export-profiles"):
                    yield RadioButton(
                        TRACE_EXPORT_PROFILE_LABELS[TraceExportProfile.SAFE_SUMMARY],
                        id="trace-export-profile-safe",
                    )
                    yield RadioButton(
                        TRACE_EXPORT_PROFILE_LABELS[
                            TraceExportProfile.REDACTED_DIAGNOSTIC
                        ],
                        id="trace-export-profile-redacted",
                        value=True,
                    )
                    yield RadioButton(
                        TRACE_EXPORT_PROFILE_LABELS[TraceExportProfile.FULL_TRACE],
                        id="trace-export-profile-full",
                    )
                yield Static("", id="trace-export-profile-copy", markup=False)
            default_file = (
                self._default_path
                if self._default_path is not None
                else str(_default_export_directory() / "trace-export.json")
            )
            yield Input(
                value=default_file,
                placeholder="Destination .json path",
                id="trace-export-path",
            )
            yield Static("", id="trace-export-status", markup=False)
            with Horizontal(id="trace-export-actions"):
                yield Button(
                    "Browse…", id="trace-export-browse", classes="trace-export-action"
                )
                yield Button(
                    "Cancel", id="trace-export-cancel", classes="trace-export-action"
                )
                yield Button(
                    "Export",
                    id="trace-export-submit",
                    variant="primary",
                    disabled=True,
                    classes="trace-export-action",
                )

    async def on_mount(self) -> None:
        # No super().on_mount(): the dispatcher already invokes
        # SafeModalDismissMixin.on_mount separately for this Mount event
        # (TASK-31822).
        await self.select_profile(self._selected_profile)
        self.query_one("#trace-export-path", Input).focus()

    async def select_profile(self, profile: TraceExportProfile) -> None:
        """Recompute the single-pass preflight off the UI thread."""
        self._selected_profile = profile
        self.query_one("#trace-export-submit", Button).disabled = True
        self._update_profile_selection()
        self.query_one("#trace-export-profile-copy", Static).update(
            TRACE_EXPORT_PROFILE_COPY[profile]
        )
        self.query_one("#trace-export-inventory", Static).update(
            "Analyzing privacy inventory…"
        )
        try:
            preflight = await asyncio.to_thread(
                preflight_trace_export,
                self._snapshot,
                profile=profile,
            )
        except Exception as exc:  # noqa: BLE001 - projection boundary
            self._preflight = None
            self._log_validation_failure(exc, profile)
            self._set_status(_validation_failure_copy(exc), error=True)
            return
        if profile is not self._selected_profile:
            return
        self._preflight = preflight
        inventory = preflight.privacy_inventory
        self.query_one("#trace-export-inventory", Static).update(
            f"{preflight.event_count} events · {inventory['sensitive']} sensitive fields · "
            f"{inventory['redacted']} redacted · {inventory['omitted']} omitted · "
            f"{inventory['truncated']} truncated · {inventory['missing']} unavailable"
        )
        self._set_status("")
        self.query_one("#trace-export-submit", Button).disabled = False

    def _update_profile_selection(self) -> None:
        """Keep the selected profile legible when its compact selector is hidden."""
        profiles = self.query_one("#trace-export-profiles", RadioSet)
        selection = self.query_one("#trace-export-selection", Static)
        selection.set_class(profiles.has_focus, "is-selector-focused")
        label = TRACE_EXPORT_PROFILE_LABELS[self._selected_profile]
        if profiles.has_focus:
            label = label.replace(" (recommended)", "")
            selection.update(f"Profile: {label} · ↑/↓ · Enter apply")
        else:
            selection.update(f"Profile: {label}")

    def on_descendant_focus(self, event: DescendantFocus) -> None:
        """Expose a focus cue when the compact profile selector owns focus."""
        if event.widget.id == "trace-export-profiles":
            self._update_profile_selection()

    def on_descendant_blur(self, event: DescendantBlur) -> None:
        """Restore the normal selected-profile summary after selector blur."""
        if event.widget.id == "trace-export-profiles":
            self._update_profile_selection()

    @on(RadioSet.Changed, "#trace-export-profiles")
    async def _profile_changed(self, event: RadioSet.Changed) -> None:
        profile_by_id = {
            "trace-export-profile-safe": TraceExportProfile.SAFE_SUMMARY,
            "trace-export-profile-redacted": TraceExportProfile.REDACTED_DIAGNOSTIC,
            "trace-export-profile-full": TraceExportProfile.FULL_TRACE,
        }
        profile = profile_by_id.get(event.pressed.id or "")
        if profile is not None and profile is not self._selected_profile:
            await self.select_profile(profile)

    @on(Button.Pressed, "#trace-export-cancel")
    async def _cancel(self, event: Button.Pressed) -> None:
        event.stop()
        await self.request_safe_cancel(source="button")

    @on(Button.Pressed, "#trace-export-browse")
    def _browse(self, event: Button.Pressed) -> None:
        event.stop()
        self.run_worker(
            self._browse_flow(), group="trace-export-browse", exclusive=True
        )

    async def _browse_flow(self) -> None:
        from tldw_chatbook.Third_Party.textual_fspicker import Filters
        from tldw_chatbook.Widgets.enhanced_file_picker import EnhancedFileSave

        current = self.query_one("#trace-export-path", Input).value.strip()
        start_dir = _default_export_directory()
        default_filename = "trace-export.json"
        if current:
            candidate = Path(current).expanduser()
            if candidate.parent.is_dir():
                start_dir = candidate.parent
            if candidate.name:
                default_filename = candidate.name

        picker = EnhancedFileSave(
            location=start_dir,
            title="Export shared Trace",
            default_filename=default_filename,
            filters=Filters(
                ("Trace files", lambda path: path.suffix.lower() == ".json"),
                ("All Files", lambda _path: True),
            ),
            context="trajectory_export",
        )
        selected = await self.app.push_screen_wait(picker)
        if selected is not None:
            self.query_one("#trace-export-path", Input).value = str(selected)

    async def _confirm_full_export(self) -> bool:
        return bool(
            await self.app.push_screen_wait(full_trace_confirmation(noun="Trace"))
        )

    @on(Button.Pressed, "#trace-export-submit")
    def _export(self, event: Button.Pressed) -> None:
        event.stop()
        self.run_worker(self._export_flow(), group="trace-export-write", exclusive=True)

    @on(Input.Submitted, "#trace-export-path")
    def _submit_path(self, event: Input.Submitted) -> None:
        event.stop()
        self.run_worker(self._export_flow(), group="trace-export-write", exclusive=True)

    async def _confirm_overwrite(self, destination: Path) -> bool:
        return bool(
            await self.app.push_screen_wait(
                ConfirmationDialog(
                    title="Replace existing Trace?",
                    message=(
                        f"{destination.name} already exists. Replacing it cannot be undone."
                    ),
                    confirm_label="Replace file",
                    cancel_label="Keep existing",
                )
            )
        )

    async def _export_flow(self) -> None:
        if self._writing or self._preflight is None:
            return
        raw_path = self.query_one("#trace-export-path", Input).value.strip()
        if not raw_path:
            self._set_status("Choose a destination path.", error=True)
            return
        if self._selected_profile is TraceExportProfile.FULL_TRACE:
            if not await self._confirm_full_export():
                self._set_status("Full export cancelled; review the profile or path.")
                return
        try:
            destination = validate_path_simple(raw_path, require_exists=False)
        except ValueError as exc:
            self._set_status(f"Invalid destination: {exc}", error=True)
            return
        if destination.exists() and not await self._confirm_overwrite(destination):
            self._set_status("Export cancelled; the existing file was kept.")
            return
        self._writing = True
        self._set_controls_disabled(True)
        self._set_status("Writing privacy-governed bundle…")
        try:
            payload = await asyncio.to_thread(
                build_trace_export,
                self._snapshot,
                preflight=self._preflight,
                confirm_full=(self._selected_profile is TraceExportProfile.FULL_TRACE),
            )
            written = await asyncio.to_thread(
                write_trajectory_export, destination, payload
            )
        except TrajectoryExportError as exc:
            self._writing = False
            self._set_controls_disabled(False)
            self._log_validation_failure(exc, self._selected_profile)
            self._set_status(_validation_failure_copy(exc), error=True)
            return
        except Exception as exc:  # noqa: BLE001 - actionable write boundary
            self._writing = False
            self._set_controls_disabled(False)
            self._set_status(f"Export failed: {exc}", error=True)
            return
        self._writing = False
        # Covered (Ctrl+Q's quit-anyway question), the close is kept for when
        # this dialog is on top again, so the export is still reported
        # (TASK-33622.15).
        self.dismiss_safe_once_when_on_top(written)

    def _log_validation_failure(
        self, exc: Exception, profile: TraceExportProfile
    ) -> None:
        """Log a failed preflight or bundle check with its conversation.

        Runs inside the callers' except handlers: a snapshot too malformed
        to name its conversation is logged as unreadable rather than raising
        over the plain copy.

        Args:
            exc: What preflight or the bundle builder raised. Only the
                exporter's own errors are logged with their text, which names
                event ids and fields, never content; anything else logs its
                type alone.
            profile: The privacy profile being exported.
        """
        try:
            conversation_ids = sorted(
                {
                    str(record.conversation_id)
                    for turn in self._snapshot.turns
                    for record in turn.records
                    if record.conversation_id
                }
            )
        except Exception:  # noqa: BLE001 - the copy must survive a bad snapshot
            conversation_ids = ["<unreadable snapshot>"]
        detail = (
            str(exc)
            if isinstance(exc, TrajectoryExportError)
            else f"exception_type={type(exc).__name__}"
        )
        logger.error(
            "Trace export failed validation conversation_ids={} profile={} error={}",
            conversation_ids,
            profile.value,
            detail,
        )

    def _set_controls_disabled(self, disabled: bool) -> None:
        for selector in (
            "#trace-export-submit",
            "#trace-export-browse",
            "#trace-export-cancel",
        ):
            self.query_one(selector, Button).disabled = disabled
        self.query_one("#trace-export-path", Input).disabled = disabled

    def _set_status(self, message: str, *, error: bool = False) -> None:
        status = self.query_one("#trace-export-status", Static)
        status.set_class(error, "-error")
        set_status_line(self, "#trace-export-status", message, missing_ok=False)

    async def _perform_safe_cancel(self, *, source: str) -> None:
        del source
        if self._writing:
            self._set_status("Export is finishing; the destination is still protected.")
            return
        self.dismiss_safe_once(None)

    async def confirm_quit(self) -> bool:
        """Stay while the export is written, as Escape does (TASK-33622.15).

        Returns:
            refuse_quit_while_working's answer mid-write; else True.
        """
        if not self._writing:
            return True
        from tldw_chatbook.Widgets.quit_while_working import refuse_quit_while_working

        return await refuse_quit_while_working(self, EXPORT_STILL_WRITING)
