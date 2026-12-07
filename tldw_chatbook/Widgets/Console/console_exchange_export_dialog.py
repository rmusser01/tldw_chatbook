"""Governed Clipboard/File disclosure for one immutable exchange capture."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Callable, Literal

from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.css.query import NoMatches
from textual.screen import ModalScreen
from textual.widgets import Button, Input, RadioButton, RadioSet, Static

from tldw_chatbook.Chat.console_exchange_capture import ExchangeCapture
from tldw_chatbook.Chat.console_exchange_export import (
    ExchangeExportProjection,
    ExchangeExportUnavailable,
    project_exchange_export,
)

# This module is on the Chat first-paint leg at module scope
# (console_conversation_inspector -> chat_screen), so the profile vocabulary
# and its shared presentation come from the two light leaves -- NEVER from
# `Chat.trajectory_export` (1,400+ LOC executed for one enum name) and NEVER
# from `trace_export_dialog` (whose module scope imports that whole engine).
# Both wrong imports were exactly the TASK-23020 regression (#2126); guard:
# `Tests/Packaging/test_exchange_export_trajectory_deferral.py`.
from tldw_chatbook.Chat.trace_export_profiles import TraceExportProfile
from tldw_chatbook.Utils.atomic_file_ops import atomic_write_text
from tldw_chatbook.Utils.path_validation import validate_path_simple
from tldw_chatbook.Widgets.Console.trace_export_profile_ui import (
    EXPORT_STILL_WRITING,
    TRACE_EXPORT_PROFILE_COPY,
    TRACE_EXPORT_PROFILE_LABELS,
    full_trace_confirmation,
)
from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog
from tldw_chatbook.Widgets.modal_dismissal import SafeModalDismissMixin
from tldw_chatbook.Widgets.status_line import set_status_line

ExportDestination = Literal["clipboard", "file"]

__all__ = ["ConsoleExchangeExportDialog"]


def _default_export_directory() -> Path:
    """Return a safe user export directory outside the working tree."""
    home = Path.home()
    downloads = home / "Downloads"
    return downloads if downloads.is_dir() else home


class ConsoleExchangeExportDialog(SafeModalDismissMixin, ModalScreen[None]):
    """Choose one profile and destination without changing capture ownership."""

    SAFE_MODAL_CONTENT = "#exchange-export-dialog"
    BINDINGS = [Binding("escape", "request_safe_cancel", "Cancel", show=False)]

    BUNDLED_SCREEN_CSS = """
    ConsoleExchangeExportDialog { align: center middle; }
    #exchange-export-dialog {
        width: 76;
        max-width: 96%;
        height: 22;
        max-height: 96%;
        border: tall $primary;
        background: $surface;
        padding: 1 2;
    }
    #exchange-export-title { height: 1; text-style: bold; }
    #exchange-export-body { height: 1fr; scrollbar-gutter: stable; }
    #exchange-export-profiles,
    #exchange-export-destinations { height: auto; margin-top: 1; }
    #exchange-export-profile-copy,
    #exchange-export-full-reason,
    #exchange-export-status { height: auto; }
    #exchange-export-full-reason { color: $warning; }
    #exchange-export-path { height: 3; }
    #exchange-export-actions {
        height: 3;
        min-height: 3;
        align-horizontal: right;
    }
    #exchange-export-actions Button.exchange-export-action { min-width: 10; margin-left: 1; }
    #exchange-export-status.-error { color: $error; }
    """

    def __init__(
        self,
        capture: ExchangeCapture,
        *,
        expected_capture_revision: int,
        capture_revision_provider: Callable[[], int],
        default_path: Path | str | None = None,
    ) -> None:
        super().__init__()
        self._capture = capture
        self._expected_capture_revision = expected_capture_revision
        self._capture_revision_provider = capture_revision_provider
        self._default_path = str(default_path) if default_path is not None else None
        self._selected_profile = TraceExportProfile.REDACTED_DIAGNOSTIC
        self._destination: ExportDestination = "clipboard"
        self._projection: ExchangeExportProjection | None = None
        self._exporting = False

    @property
    def selected_profile(self) -> TraceExportProfile:
        return self._selected_profile

    def compose(self) -> ComposeResult:
        full_available = self._capture.capture_detail.value == "full"
        with Vertical(id="exchange-export-dialog"):
            yield Static(
                "Export Exchange call", id="exchange-export-title", markup=False
            )
            with VerticalScroll(id="exchange-export-body"):
                yield Static(
                    "Choose what leaves this machine. Credentials stay structurally blocked.",
                    markup=False,
                )
                with RadioSet(id="exchange-export-profiles"):
                    yield RadioButton(
                        TRACE_EXPORT_PROFILE_LABELS[TraceExportProfile.SAFE_SUMMARY],
                        id="exchange-export-profile-safe",
                    )
                    yield RadioButton(
                        TRACE_EXPORT_PROFILE_LABELS[
                            TraceExportProfile.REDACTED_DIAGNOSTIC
                        ],
                        id="exchange-export-profile-redacted",
                        value=True,
                    )
                    yield RadioButton(
                        TRACE_EXPORT_PROFILE_LABELS[TraceExportProfile.FULL_TRACE],
                        id="exchange-export-profile-full",
                        disabled=not full_available,
                    )
                yield Static(
                    TRACE_EXPORT_PROFILE_COPY[self._selected_profile],
                    id="exchange-export-profile-copy",
                    markup=False,
                )
                yield Static(
                    ""
                    if full_available
                    else "Full trace unavailable: this call was captured in Safe mode.",
                    id="exchange-export-full-reason",
                    markup=False,
                )
                with RadioSet(id="exchange-export-destinations"):
                    yield RadioButton(
                        "Clipboard",
                        id="exchange-export-destination-clipboard",
                        value=True,
                    )
                    yield RadioButton("File", id="exchange-export-destination-file")
                default_file = (
                    self._default_path
                    if self._default_path is not None
                    else str(_default_export_directory() / "exchange-export.json")
                )
                path = Input(
                    value=default_file,
                    placeholder="Destination .json path",
                    id="exchange-export-path",
                )
                path.display = False
                yield path
            yield Static("Ready", id="exchange-export-status", markup=False)
            with Horizontal(id="exchange-export-actions"):
                browse = Button(
                    "Browse…",
                    id="exchange-export-browse",
                    classes="exchange-export-action",
                )
                browse.display = False
                yield browse
                yield Button(
                    "Cancel",
                    id="exchange-export-cancel",
                    classes="exchange-export-action",
                )
                yield Button(
                    "Export",
                    id="exchange-export-submit",
                    variant="primary",
                    classes="exchange-export-action",
                )

    def on_mount(self) -> None:
        self.query_one("#exchange-export-submit", Button).focus()

    async def select_profile(self, profile: TraceExportProfile) -> None:
        """Select an available shared profile and refresh its explanation."""
        if (
            profile is TraceExportProfile.FULL_TRACE
            and self._capture.capture_detail.value != "full"
        ):
            self._set_status(
                "Full trace unavailable: this call was captured in Safe mode.",
                error=True,
            )
            return
        self._selected_profile = profile
        self._projection = None
        self.query_one("#exchange-export-profile-copy", Static).update(
            TRACE_EXPORT_PROFILE_COPY[profile]
        )
        for candidate, selector in (
            (TraceExportProfile.SAFE_SUMMARY, "#exchange-export-profile-safe"),
            (
                TraceExportProfile.REDACTED_DIAGNOSTIC,
                "#exchange-export-profile-redacted",
            ),
            (TraceExportProfile.FULL_TRACE, "#exchange-export-profile-full"),
        ):
            self.query_one(selector, RadioButton).value = candidate is profile

    async def select_destination(self, destination: ExportDestination) -> None:
        """Select Clipboard or File without producing a disclosure."""
        if destination not in {"clipboard", "file"}:
            raise ValueError("unsupported export destination")
        self._destination = destination
        is_file = destination == "file"
        self.query_one("#exchange-export-path", Input).display = is_file
        self.query_one("#exchange-export-browse", Button).display = is_file
        self.query_one("#exchange-export-destination-clipboard", RadioButton).value = (
            not is_file
        )
        self.query_one("#exchange-export-destination-file", RadioButton).value = is_file

    @on(RadioSet.Changed, "#exchange-export-profiles")
    async def _profile_changed(self, event: RadioSet.Changed) -> None:
        profile = {
            "exchange-export-profile-safe": TraceExportProfile.SAFE_SUMMARY,
            "exchange-export-profile-redacted": TraceExportProfile.REDACTED_DIAGNOSTIC,
            "exchange-export-profile-full": TraceExportProfile.FULL_TRACE,
        }.get(event.pressed.id or "")
        if profile is not None:
            await self.select_profile(profile)

    @on(RadioSet.Changed, "#exchange-export-destinations")
    async def _destination_changed(self, event: RadioSet.Changed) -> None:
        destination: ExportDestination = (
            "file"
            if event.pressed.id == "exchange-export-destination-file"
            else "clipboard"
        )
        await self.select_destination(destination)

    @on(Button.Pressed, "#exchange-export-cancel")
    async def _cancel(self, event: Button.Pressed) -> None:
        event.stop()
        await self.request_safe_cancel(source="button")

    @on(Button.Pressed, "#exchange-export-browse")
    def _browse(self, event: Button.Pressed) -> None:
        event.stop()
        self.run_worker(
            self._browse_flow(), group="exchange-export-browse", exclusive=True
        )

    async def _browse_flow(self) -> None:
        from tldw_chatbook.Third_Party.textual_fspicker import Filters
        from tldw_chatbook.Widgets.enhanced_file_picker import EnhancedFileSave

        if not self.is_mounted:
            return
        try:
            current = self.query_one("#exchange-export-path", Input).value.strip()
        except NoMatches:
            return
        default_dir = _default_export_directory()
        start_dir = default_dir
        default_filename = "exchange-export.json"
        if current:
            try:
                candidate = Path(current).expanduser()
                if candidate.is_dir():
                    start_dir = candidate
                else:
                    if candidate.parent.is_dir():
                        start_dir = candidate.parent
                    if candidate.name:
                        default_filename = candidate.name
            except (OSError, RuntimeError):
                pass

        picker = EnhancedFileSave(
            location=start_dir,
            title="Export Exchange call",
            default_filename=default_filename,
            filters=Filters(
                ("Exchange files", lambda path: path.suffix.lower() == ".json"),
                ("All Files", lambda _path: True),
            ),
            context="exchange_export",
        )
        selected = await self.app.push_screen_wait(picker)
        if selected is None or not self.is_mounted or not self.is_current:
            return
        try:
            if self._destination != "file":
                await self.select_destination("file")
            if not self.is_mounted or not self.is_current:
                return
            self.query_one("#exchange-export-path", Input).value = str(selected)
        except NoMatches:
            return

    @on(Button.Pressed, "#exchange-export-submit")
    def _export(self, event: Button.Pressed) -> None:
        event.stop()
        self.run_worker(self.export_selected(), group="exchange-export", exclusive=True)

    @on(Input.Submitted, "#exchange-export-path")
    def _submit_path(self, event: Input.Submitted) -> None:
        event.stop()
        self.run_worker(self.export_selected(), group="exchange-export", exclusive=True)

    def _revision_is_current(self) -> bool:
        try:
            current = self._capture_revision_provider()
        except Exception:
            current = None
        if current == self._expected_capture_revision:
            return True
        self._projection = None
        self._set_status("Stored captures changed · reopen Export.", error=True)
        return False

    def _project(self, profile: TraceExportProfile) -> ExchangeExportProjection:
        return project_exchange_export(self._capture, profile)

    async def _project_async(
        self, profile: TraceExportProfile
    ) -> ExchangeExportProjection:
        return await asyncio.to_thread(self._project, profile)

    async def _confirm_full_export(self) -> bool:
        return bool(
            await self.app.push_screen_wait(full_trace_confirmation(noun="Exchange"))
        )

    async def _confirm_overwrite(self, destination: Path) -> bool:
        return bool(
            await self.app.push_screen_wait(
                ConfirmationDialog(
                    title="Replace existing exchange export?",
                    message=(
                        f"{destination.name} already exists. Replacing it cannot be undone."
                    ),
                    confirm_label="Replace file",
                    cancel_label="Keep existing",
                )
            )
        )

    async def export_selected(self) -> bool:
        """Confirm, project, revalidate, then disclose one fresh projection."""
        if self._exporting or not self._revision_is_current():
            return False
        if self._selected_profile is TraceExportProfile.FULL_TRACE:
            if not await self._confirm_full_export():
                self._set_status("Full export cancelled.")
                return False

        destination: Path | None = None
        destination_existed = False
        if self._destination == "file":
            raw_path = self.query_one("#exchange-export-path", Input).value.strip()
            if not raw_path:
                self._set_status("Choose a destination path.", error=True)
                return False
            try:
                destination = validate_path_simple(raw_path, require_exists=False)
            except ValueError:
                self._set_status("Invalid destination path.", error=True)
                return False
            destination_existed = destination.exists()
            if destination_existed and not await self._confirm_overwrite(destination):
                self._set_status("Export cancelled; the existing file was kept.")
                return False

        # Confirmations yield to the app. Fence the immutable capture again at
        # the last possible moment before projection begins.
        if not self._revision_is_current():
            return False

        self._exporting = True
        self._set_controls_disabled(True)
        self._set_status("Preparing governed export…")
        try:
            projection = await self._project_async(self._selected_profile)
            self._projection = projection
            if not self._revision_is_current():
                return False
            if destination is None:
                self.app.copy_to_clipboard(projection.json_text)
                self._set_status("Export copied to clipboard.")
            else:
                await asyncio.to_thread(
                    atomic_write_text,
                    destination,
                    projection.json_text,
                    mode=0o600,
                    privacy_safe_log=True,
                    overwrite=destination_existed,
                )
                self._set_status(f"Export written to {destination.name}.")
            return True
        except FileExistsError:
            self._projection = None
            self._set_status(
                "Export cancelled; a file appeared at the destination and was kept.",
                error=True,
            )
            return False
        except ExchangeExportUnavailable:
            self._projection = None
            self._set_status("Full trace is unavailable for this capture.", error=True)
            return False
        except Exception as exc:  # noqa: BLE001 - content-free disclosure boundary
            self._projection = None
            self._set_status(f"Export failed ({type(exc).__name__}).", error=True)
            return False
        finally:
            self._exporting = False
            self._set_controls_disabled(False)

    def _set_controls_disabled(self, disabled: bool) -> None:
        self.query_one("#exchange-export-submit", Button).disabled = disabled
        self.query_one("#exchange-export-browse", Button).disabled = disabled
        self.query_one("#exchange-export-cancel", Button).disabled = disabled
        self.query_one("#exchange-export-path", Input).disabled = disabled
        self.query_one("#exchange-export-profiles", RadioSet).disabled = disabled
        self.query_one("#exchange-export-destinations", RadioSet).disabled = disabled

    def _set_status(self, message: str, *, error: bool = False) -> None:
        status = self.query_one("#exchange-export-status", Static)
        status.set_class(error, "-error")
        set_status_line(self, "#exchange-export-status", message, missing_ok=False)

    async def _perform_safe_cancel(self, *, source: str) -> None:
        del source
        if self._exporting:
            self._set_status("Export is finishing; the destination remains protected.")
            return
        self.dismiss_safe_once(None)

    async def confirm_quit(self) -> bool:
        """Stay while the export runs, as Escape does (TASK-33622.15).

        Returns:
            refuse_quit_while_working's answer mid-export; else True.
        """
        if not self._exporting:
            return True
        from tldw_chatbook.Widgets.quit_while_working import refuse_quit_while_working

        return await refuse_quit_while_working(self, EXPORT_STILL_WRITING)
