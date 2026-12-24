"""Dedicated review-first modal for Calendar Sync v2 local<->server mirroring."""

from __future__ import annotations

from typing import Any, ClassVar

from rich.text import Text
from textual import on, work
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import HorizontalGroup, Vertical, VerticalGroup, VerticalScroll
from textual.css.query import NoMatches, QueryError
from textual.screen import ModalScreen
from textual.widgets import Button, Static

from tldw_chatbook.Calendar_Interop.calendar_mirror_models import (
    CalendarMirrorJournal,
    CalendarMirrorPlan,
    CalendarMirrorResolution,
)
from tldw_chatbook.Calendar_Interop.errors import (
    CalendarPermissionDenied,
    CalendarRouteDisabledError,
    CalendarSyncError,
)
from tldw_chatbook.Widgets.modal_dismissal import SafeModalDismissMixin
from tldw_chatbook.runtime_policy.types import PolicyDeniedError
from tldw_chatbook.tldw_api.exceptions import AuthenticationError

_CREATE_OP_KINDS = frozenset(
    {
        "push_calendar_create",
        "pull_calendar_create",
        "push_item_create",
        "pull_item_create",
    }
)
_UPDATE_OP_KINDS = frozenset(
    {
        "push_item_update",
        "pull_item_update",
        "advance_baseline",
        "resolve_duplicate_fork",
    }
)
_DELETE_OP_KINDS = frozenset({"push_item_delete", "pull_item_delete"})

_RESOLUTION_ORDER: tuple[CalendarMirrorResolution, ...] = (
    "defer-later",
    "keep-local",
    "accept-remote",
    "duplicate-fork",
)
_RESOLUTION_LABELS: dict[CalendarMirrorResolution, str] = {
    "defer-later": "Defer",
    "keep-local": "Keep Local",
    "accept-remote": "Accept Remote",
    "duplicate-fork": "Duplicate Both",
}


def format_mirror_error_message(exc: Exception) -> str:
    """Map Calendar mirror exceptions to fixed, redacted user-facing copy.

    Never interpolates raw ``str(exc)`` into modal UI text so tokens,
    credentials, or server internals cannot leak into rendered widgets.
    """
    if isinstance(exc, PolicyDeniedError):
        reason = exc.reason_code
        if reason == "wrong_source":
            return "Switch to Server mode (s) to mirror with companion server."
        if reason in {
            "auth_required",
            "unauthenticated",
            "session_invalid",
            "invalid_credentials",
            "stale_authorization",
            "profile_no_longer_authorized",
        }:
            return "Server authentication is required before mirroring calendars."
        if reason in {
            "server_unconfigured",
            "server_not_configured",
            "server_profile_missing",
            "not_configured",
        }:
            return "Companion server is not configured for calendar mirroring."
        if reason in {
            "server_unreachable",
            "server_unavailable",
            "unreachable",
            "offline",
        }:
            return "Companion server is currently unreachable. Check connectivity and retry."
        return "Calendar mirroring is blocked by the current runtime policy."
    if isinstance(exc, CalendarRouteDisabledError):
        return (
            "Server Calendar API is disabled (/api/v1/calendar). "
            "Enable the calendar route on your server."
        )
    if isinstance(exc, AuthenticationError):
        return (
            "Server authentication failed. Re-authenticate with your companion "
            "server and retry."
        )
    if isinstance(exc, CalendarPermissionDenied):
        return "Permission denied by the companion server for calendar mirroring."
    if isinstance(exc, CalendarSyncError):
        return (
            "Calendar mirror sync could not complete. Refresh preview or resume "
            "any interrupted sync."
        )
    return "Calendar mirror request failed. Check server connectivity and try again."


class CalendarMirrorModal(SafeModalDismissMixin, ModalScreen[bool]):
    """Explicit preview, conflict-review, crash-resume, and apply modal for Calendar mirroring."""

    SAFE_MODAL_CONTENT: ClassVar[str] = "#calendar-mirror-modal"

    BINDINGS: ClassVar[list[Binding]] = [
        Binding("escape", "request_safe_cancel", "Close", show=False),
    ]

    def __init__(
        self,
        *,
        mirror_service: Any,
        window_days: int = 365,
        id: str | None = None,
        classes: str | None = None,
    ) -> None:
        combined = (
            f"calendar-modal-screen {classes.strip()}"
            if classes and classes.strip()
            else "calendar-modal-screen"
        )
        super().__init__(id=id, classes=combined)
        self._mirror_service = mirror_service
        self._window_days = window_days
        self._plan: CalendarMirrorPlan | None = None
        self._pending_journal: CalendarMirrorJournal | None = None
        self._resolutions: dict[str, CalendarMirrorResolution] = {}
        self._conflict_button_keys: dict[str, str] = {}
        self._busy = False
        self._applied_any = False
        self._policy_blocked = False

    @property
    def selected_resolutions(self) -> dict[str, CalendarMirrorResolution]:
        """Return a snapshot of the currently selected per-conflict resolutions."""
        return dict(self._resolutions)

    def compose(self) -> ComposeResult:
        with Vertical(
            id="calendar-mirror-modal",
            classes="calendar-modal-dialog calendar-mirror-dialog",
        ):
            yield Static(
                "Calendar Sync Mirror (Local <-> Server)",
                id="calendar-mirror-title",
                classes="calendar-mirror-title",
                markup=False,
            )
            with Vertical(
                id="calendar-mirror-resume-banner",
                classes="calendar-warning-banner calendar-mirror-resume-banner calendar-pane-hidden",
            ):
                yield Static(
                    "",
                    id="calendar-mirror-resume-text",
                    markup=False,
                )
                yield Button(
                    Text("Resume Interrupted Sync"),
                    id="calendar-mirror-resume-btn",
                    variant="warning",
                    compact=True,
                    classes="calendar-toolbar-btn",
                )
            yield Static(
                "Loading mirror preview...",
                id="calendar-mirror-summary",
                classes="calendar-mirror-summary",
                markup=False,
            )
            yield Static(
                "",
                id="calendar-mirror-warnings",
                classes="calendar-warning-banner calendar-pane-hidden",
                markup=False,
            )
            yield Static(
                "",
                id="calendar-mirror-status",
                classes="calendar-mirror-status calendar-pane-hidden",
                markup=False,
            )
            yield Static(
                "",
                id="calendar-mirror-error",
                classes="calendar-modal-error calendar-pane-hidden",
                markup=False,
            )
            yield VerticalScroll(
                id="calendar-mirror-list",
                classes="calendar-mirror-list",
            )
            with HorizontalGroup(
                id="calendar-mirror-actions",
                classes="calendar-mirror-actions",
            ):
                yield Button(
                    Text("Refresh Preview"),
                    id="calendar-mirror-refresh",
                    compact=True,
                    classes="calendar-toolbar-btn",
                )
                yield Button(
                    Text("Apply"),
                    id="calendar-mirror-apply",
                    variant="primary",
                    compact=True,
                    disabled=True,
                    classes="calendar-toolbar-btn",
                )
                yield Button(
                    Text("Close"),
                    id="calendar-mirror-close",
                    compact=True,
                    classes="calendar-toolbar-btn",
                )

    def on_mount(self) -> None:
        # Do not call super().on_mount(): Textual dispatches SafeModalDismissMixin.on_mount
        # separately for this Mount event.
        self._load_preview_worker()

    async def _perform_safe_cancel(self, *, source: str) -> None:
        del source
        self.dismiss_safe_once(self._applied_any)

    @staticmethod
    def _journal_has_completed_steps(journal: CalendarMirrorJournal | None) -> bool:
        return journal is not None and any(step.status == "done" for step in journal.steps)

    def _safe_pending_journal(self) -> CalendarMirrorJournal | None:
        try:
            journal = self._mirror_service.pending_journal()
        except Exception:  # noqa: BLE001 - surface safe notice, never crash
            return None
        return journal

    def _set_static_visibility(self, selector: str, text: str) -> None:
        try:
            widget = self.query_one(selector, Static)
        except (NoMatches, QueryError):
            return
        widget.update(text)
        if text:
            widget.remove_class("calendar-pane-hidden")
        else:
            widget.add_class("calendar-pane-hidden")

    def _sync_resume_banner(self) -> None:
        try:
            banner = self.query_one("#calendar-mirror-resume-banner", Vertical)
            text_widget = self.query_one("#calendar-mirror-resume-text", Static)
            resume_btn = self.query_one("#calendar-mirror-resume-btn", Button)
        except (NoMatches, QueryError):
            return
        journal = self._pending_journal
        if journal is None:
            banner.add_class("calendar-pane-hidden")
            text_widget.update("")
            resume_btn.disabled = True
            return
        remaining = sum(
            1
            for step in journal.steps
            if step.status in {"pending", "in_progress", "failed"}
        )
        text_widget.update(
            f"Interrupted sync detected (run {journal.run_id}, {remaining} step(s) remaining). "
            "Resume Interrupted Sync before starting a new apply."
        )
        resume_btn.disabled = self._busy or self._policy_blocked
        banner.remove_class("calendar-pane-hidden")

    def _has_actionable_changes(self) -> bool:
        if self._plan is None:
            return False
        if self._plan.operations:
            return True
        return any(
            self._resolutions.get(conflict.conflict_key, "defer-later") != "defer-later"
            for conflict in self._plan.conflicts
        )

    def _sync_buttons(self) -> None:
        try:
            refresh_btn = self.query_one("#calendar-mirror-refresh", Button)
            apply_btn = self.query_one("#calendar-mirror-apply", Button)
        except (NoMatches, QueryError):
            return
        refresh_btn.disabled = self._busy
        apply_btn.disabled = (
            self._busy
            or self._pending_journal is not None
            or not self._has_actionable_changes()
        )
        for btn in self.query(".calendar-mirror-conflict-btn"):
            if isinstance(btn, Button):
                btn.disabled = self._busy
        self._sync_resume_banner()

    def _conflict_button_label(
        self,
        resolution: CalendarMirrorResolution,
        item_label: str,
    ) -> Text:
        label = _RESOLUTION_LABELS.get(resolution, "Defer")
        return Text(f"Resolution: {label} — {item_label}")

    async def _render_plan(self, plan: CalendarMirrorPlan | None) -> None:
        self._conflict_button_keys.clear()
        try:
            list_container = self.query_one("#calendar-mirror-list", VerticalScroll)
            summary_widget = self.query_one("#calendar-mirror-summary", Static)
        except (NoMatches, QueryError):
            return

        await list_container.remove_children()
        if not self.is_mounted:
            return

        if plan is None:
            summary_widget.update("Preview unavailable.")
            self._set_static_visibility("#calendar-mirror-warnings", "")
            self._sync_buttons()
            return

        creates = sum(1 for op in plan.operations if op.op_kind in _CREATE_OP_KINDS)
        updates = sum(1 for op in plan.operations if op.op_kind in _UPDATE_OP_KINDS)
        deletes = sum(1 for op in plan.operations if op.op_kind in _DELETE_OP_KINDS)
        partial_suffix = " | Partial window" if plan.remote_partial else ""
        summary_widget.update(
            f"Window: {plan.window_start[:10]} -> {plan.window_end[:10]} | "
            f"Creates: {creates} | Updates: {updates} | Deletes: {deletes} | "
            f"Conflicts: {len(plan.conflicts)} | Skipped: {len(plan.skipped)}"
            f"{partial_suffix}"
        )
        self._set_static_visibility(
            "#calendar-mirror-warnings",
            "\n".join(plan.warnings) if plan.warnings else "",
        )

        widgets: list[Any] = []
        if plan.operations:
            widgets.append(
                Static(
                    f"Planned operations ({len(plan.operations)})",
                    classes="calendar-mirror-section-heading",
                    markup=False,
                )
            )
            for op in plan.operations:
                widgets.append(
                    Static(
                        f"[{op.op_kind}] {op.title} — {op.summary}",
                        classes="calendar-mirror-row",
                        markup=False,
                    )
                )

        if plan.conflicts:
            widgets.append(
                Static(
                    f"Conflicts requiring explicit resolution ({len(plan.conflicts)})",
                    classes="calendar-mirror-section-heading",
                    markup=False,
                )
            )
            for idx, conflict in enumerate(plan.conflicts):
                choice = self._resolutions.get(conflict.conflict_key, "defer-later")
                btn_id = f"calendar-mirror-conflict-btn-{idx}"
                self._conflict_button_keys[btn_id] = conflict.conflict_key
                widgets.append(
                    VerticalGroup(
                        Static(
                            f"Conflict [{conflict.kind}]: {conflict.item_label}",
                            classes="calendar-mirror-conflict-title",
                            markup=False,
                        ),
                        Static(
                            f"Cause: {conflict.cause}",
                            classes="calendar-mirror-conflict-detail",
                            markup=False,
                        ),
                        Static(
                            f"Local: {conflict.local_summary} | Remote: {conflict.remote_summary}",
                            classes="calendar-mirror-conflict-detail",
                            markup=False,
                        ),
                        Button(
                            self._conflict_button_label(choice, conflict.item_label),
                            id=btn_id,
                            compact=True,
                            disabled=self._busy,
                            classes="calendar-mirror-conflict-btn",
                        ),
                        classes="calendar-mirror-conflict",
                    )
                )

        if plan.skipped:
            widgets.append(
                Static(
                    f"Skipped items ({len(plan.skipped)})",
                    classes="calendar-mirror-section-heading",
                    markup=False,
                )
            )
            for skipped in plan.skipped:
                widgets.append(
                    Static(
                        f"Skipped ({skipped.side} {skipped.entity_type}): "
                        f"{skipped.title} — {skipped.reason}",
                        classes="calendar-mirror-row",
                        markup=False,
                    )
                )

        if not widgets:
            widgets.append(
                Static(
                    "Everything is already in sync.",
                    classes="calendar-mirror-row",
                    markup=False,
                )
            )

        await list_container.mount(*widgets)
        if self.is_mounted:
            self._sync_buttons()

    async def _run_preview(self, *, clear_status: bool = True) -> None:
        self._busy = True
        self._set_static_visibility("#calendar-mirror-error", "")
        if clear_status:
            self._set_static_visibility("#calendar-mirror-status", "")
        self._pending_journal = self._safe_pending_journal()
        self._sync_buttons()

        try:
            plan = await self._mirror_service.preview(window_days=self._window_days)
        except Exception as exc:  # noqa: BLE001 - mapped to fixed redacted copy
            if not self.is_mounted:
                return
            self._plan = None
            self._resolutions = {}
            self._policy_blocked = isinstance(exc, PolicyDeniedError)
            self._set_static_visibility("#calendar-mirror-status", "")
            self._set_static_visibility(
                "#calendar-mirror-error",
                format_mirror_error_message(exc),
            )
            await self._render_plan(None)
            if self.is_mounted:
                self._busy = False
                self._sync_buttons()
            return

        if not self.is_mounted:
            return
        self._policy_blocked = False
        self._plan = plan
        self._resolutions = {
            conflict.conflict_key: "defer-later" for conflict in plan.conflicts
        }
        if plan.has_pending_journal and self._pending_journal is None:
            self._pending_journal = self._safe_pending_journal()
        await self._render_plan(plan)
        if self.is_mounted:
            self._busy = False
            self._sync_buttons()

    @work(exclusive=True, group="calendar-mirror-modal")
    async def _load_preview_worker(self) -> None:
        await self._run_preview()

    @work(exclusive=True, group="calendar-mirror-modal")
    async def _apply_worker(self) -> None:
        plan = self._plan
        if plan is None or self._pending_journal is not None:
            return
        self._busy = True
        self._set_static_visibility("#calendar-mirror-error", "")
        self._set_static_visibility("#calendar-mirror-status", "Applying calendar mirror...")
        self._sync_buttons()

        try:
            result = await self._mirror_service.apply(plan, dict(self._resolutions))
        except Exception as exc:  # noqa: BLE001 - mapped to fixed redacted copy
            if not self.is_mounted:
                return
            self._busy = False
            self._pending_journal = self._safe_pending_journal()
            if self._journal_has_completed_steps(self._pending_journal):
                self._applied_any = True
            if isinstance(exc, PolicyDeniedError):
                self._policy_blocked = True
            self._set_static_visibility("#calendar-mirror-status", "")
            self._set_static_visibility(
                "#calendar-mirror-error",
                format_mirror_error_message(exc),
            )
            self._sync_buttons()
            return

        if not self.is_mounted:
            return
        self._busy = False
        if result.applied_count > 0 or result.resolved_conflicts > 0:
            self._applied_any = True
        if result.errors:
            self._pending_journal = self._safe_pending_journal()
            if self._journal_has_completed_steps(self._pending_journal):
                self._applied_any = True
            self._set_static_visibility("#calendar-mirror-status", "")
            self._set_static_visibility(
                "#calendar-mirror-error",
                f"Mirror apply finished with {len(result.errors)} error(s). "
                "Refresh preview or resume interrupted sync.",
            )
            self._sync_buttons()
            return
        self._applied_any = True
        self.dismiss_safe_once_when_on_top(True)

    @work(exclusive=True, group="calendar-mirror-modal")
    async def _resume_worker(self) -> None:
        self._busy = True
        self._set_static_visibility("#calendar-mirror-error", "")
        self._set_static_visibility(
            "#calendar-mirror-status", "Resuming interrupted sync..."
        )
        self._sync_buttons()

        try:
            result = await self._mirror_service.resume_pending_journal()
        except Exception as exc:  # noqa: BLE001 - mapped to fixed redacted copy
            if not self.is_mounted:
                return
            self._busy = False
            self._pending_journal = self._safe_pending_journal()
            if self._journal_has_completed_steps(self._pending_journal):
                self._applied_any = True
            if isinstance(exc, PolicyDeniedError):
                self._policy_blocked = True
            self._set_static_visibility("#calendar-mirror-status", "")
            self._set_static_visibility(
                "#calendar-mirror-error",
                format_mirror_error_message(exc),
            )
            self._sync_buttons()
            return

        if not self.is_mounted:
            return
        self._pending_journal = self._safe_pending_journal()
        if result.errors:
            if result.applied_count > 0 or self._journal_has_completed_steps(self._pending_journal):
                self._applied_any = True
            self._busy = False
            self._set_static_visibility("#calendar-mirror-status", "")
            self._set_static_visibility(
                "#calendar-mirror-error",
                f"Resume finished with {len(result.errors)} error(s).",
            )
            self._sync_buttons()
            return

        self._applied_any = True
        self._set_static_visibility(
            "#calendar-mirror-status",
            f"Resumed interrupted sync ({result.applied_count} step(s) applied).",
        )
        await self._run_preview(clear_status=False)

    def set_conflict_resolution(
        self,
        conflict_key: str,
        resolution: CalendarMirrorResolution,
    ) -> None:
        """Update the resolution for a specific conflict and refresh button state."""
        if conflict_key not in self._resolutions:
            return
        self._resolutions[conflict_key] = resolution
        item_label = conflict_key
        if self._plan is not None:
            for conflict in self._plan.conflicts:
                if conflict.conflict_key == conflict_key:
                    item_label = conflict.item_label
                    break
        for btn_id, mapped_key in self._conflict_button_keys.items():
            if mapped_key == conflict_key:
                try:
                    btn = self.query_one(f"#{btn_id}", Button)
                    btn.label = self._conflict_button_label(resolution, item_label)
                except (NoMatches, QueryError):
                    pass
                break
        self._sync_buttons()

    def _cycle_conflict_resolution(self, btn_id: str) -> None:
        conflict_key = self._conflict_button_keys.get(btn_id)
        if conflict_key is None:
            return
        current = self._resolutions.get(conflict_key, "defer-later")
        idx = _RESOLUTION_ORDER.index(current)
        next_resolution = _RESOLUTION_ORDER[(idx + 1) % len(_RESOLUTION_ORDER)]
        self.set_conflict_resolution(conflict_key, next_resolution)

    @on(Button.Pressed)
    async def _handle_buttons(self, event: Button.Pressed) -> None:
        btn_id = event.button.id
        if not btn_id:
            return
        if btn_id == "calendar-mirror-close":
            event.stop()
            await self.request_safe_cancel(source="button")
        elif btn_id == "calendar-mirror-refresh":
            event.stop()
            if not self._busy:
                self._load_preview_worker()
        elif btn_id == "calendar-mirror-apply":
            event.stop()
            if not self._busy:
                self._apply_worker()
        elif btn_id == "calendar-mirror-resume-btn":
            event.stop()
            if not self._busy and not self._policy_blocked:
                self._resume_worker()
        elif btn_id in self._conflict_button_keys:
            event.stop()
            if not self._busy:
                self._cycle_conflict_resolution(btn_id)


__all__ = ["CalendarMirrorModal", "format_mirror_error_message"]
