"""Pinned, read-only Console access summary and live details."""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar

from rich.cells import cell_len
from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Static

from ...Chat.console_effective_access import (
    AccessPolicyReader,
    AccessRequest,
    AccessView,
    read_access,
)
from ..modal_dismissal import SafeModalDismissMixin


class ConsoleAccessModal(SafeModalDismissMixin, ModalScreen[str | None]):
    """Inspect the same live projection as the pinned button."""

    CSS_PATH = str(
        Path(__file__).resolve().parents[2] / "css" / "screen_modal_console_access.tcss"
    )
    BINDINGS: ClassVar = [("escape", "request_safe_cancel", "Close")]
    SAFE_MODAL_CONTENT = "#console-access-dialog"

    def __init__(self, view: AccessView) -> None:
        super().__init__(classes="console-access-screen")
        self.view = view
        self.expanded = False

    def compose(self) -> ComposeResult:
        with Vertical(id="console-access-dialog", classes="ds-panel"):
            yield Static("Access details", classes="console-modal-header")
            with VerticalScroll(id="access-body"):
                compare = Button(
                    "Changes next run ▸", id="access-compare", compact=True
                )
                compare.display = bool(self.view.changes)
                yield compare
                changes = Static(self.view.changes, id="access-changes", markup=False)
                changes.display = False
                yield changes
                yield Static(self.view.details, id="access-details", markup=False)
            with Horizontal(classes="dialog-buttons button-group button-group-right"):
                yield Button("Workspaces", id="access-workspaces", compact=True)
                yield Button("Tools & MCP", id="access-tools", compact=True)
                yield Button("Profiles", id="access-tool-profiles", compact=True)
                yield Button(
                    "Privacy & Security", id="access-privacy-security", compact=True
                )
                yield Button("Close", id="access-close", compact=True)

    def on_mount(self) -> None:
        # A read may finish after compose but before mount; show its result.
        self.call_later(lambda: self.update_view(self.view))

    def update_view(self, view: AccessView) -> None:
        """Keep keyboard focus and disclosure state across refreshes."""
        self.view = view
        if not self.is_mounted:
            return
        self.query_one("#access-details", Static).update(view.details)
        self.query_one("#access-changes", Static).update(view.changes)
        compare = self.query_one("#access-compare", Button)
        compare.display = bool(view.changes)
        self._expand(self.expanded and compare.display)

    def _expand(self, expanded: bool) -> None:
        self.expanded = expanded
        self.query_one("#access-changes").display = expanded
        self.query_one("#access-compare", Button).label = (
            "Changes next run ▾" if expanded else "Changes next run ▸"
        )

    def on_button_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        if event.button.id == "access-compare":
            self._expand(not self.expanded)
        elif event.button.id == "access-close":
            self.dismiss_safe_once(None)
        elif event.button.id in {
            "access-workspaces",
            "access-tools",
            "access-tool-profiles",
            "access-privacy-security",
        }:
            self.dismiss_safe_once(event.button.id.removeprefix("access-"))


class ConsoleAccessButton(Button):
    """Keep a single bounded background read for the selected chat."""

    def __init__(self, owner: Any) -> None:
        super().__init__("Access · unavailable", id="console-access", compact=True)
        self.owner_screen = owner
        self._view = AccessView()
        self._status_width = 0
        self._emergency_stop = False
        self._modal: ConsoleAccessModal | None = None
        self._request: AccessRequest | None = None
        self._reading = False
        self._native_reads = set()
        self._policy_reader = AccessPolicyReader()

    def on_mount(self) -> None:
        # The first read waits for the poll, so mounting adds no UI worker.
        self.set_interval(0.5, self._poll_access)

    def _selection(self) -> AccessRequest | None:
        store = self.owner_screen._console_chat_store
        if store is None or not store.active_session_id:
            return None
        session = next(
            (s for s in store.sessions() if s.id == store.active_session_id), None
        )
        if session is None:
            return None
        controller = self.owner_screen._console_chat_controller
        epoch = store.active_session_epoch()
        if controller is not None:
            return controller.access_request_for(session, epoch)
        return AccessRequest(
            session.id,
            session.workspace_id,
            session.project_instruction_state,
            epoch=epoch,
            agent_enabled=False if session.assistant_kind == "character" else None,
        )

    def selection_changed(self) -> None:
        """Invalidate a switched chat immediately, without polling services on every tick."""
        # Before the first read there is nothing stale to replace.
        if (
            self.is_mounted
            and self._request is not None
            and self._selection() != self._request
        ):
            self.sync_access()

    def _begin_read(self) -> AccessRequest | None:
        """Reserve a single read while the summary or details are visible."""
        if (
            not self.is_mounted
            or self.app.screen not in (self.screen, self._modal)
            or getattr(self.owner_screen, "_console_sync_maintenance_paused", False)
        ):
            return
        request = self._selection()
        if request != self._request:
            if (
                request is None
                or self._request is None
                or request.epoch != self._request.epoch
                or request.session_id != self._request.session_id
                or (
                    self._request.run is not None
                    and (
                        request.run is None
                        or request.run.owner is not self._request.run.owner
                    )
                )
            ):
                self._publish(AccessView())
            self._request = request
        if request is None or self._reading:
            return
        self._reading = True
        return request

    async def _poll_access(self) -> None:
        # Textual awaits the timer callback. Reuse its task for the off-loop
        # read instead of starting an unending series of UI workers at rest.
        if (request := self._begin_read()) is not None:
            await self._refresh_access(request)

    def sync_access(self) -> None:
        """Schedule an immediate read on selection change or disclosure."""
        request = self._begin_read()
        if request is None:
            return
        self.run_worker(
            self._refresh_access(request), group="console-access", exclusive=True
        )

    async def _refresh_access(self, request: AccessRequest) -> None:
        from ...Chat.console_preparation_reads import run_preparation_read

        app = self.owner_screen.app_instance
        try:
            view = await run_preparation_read(
                lambda: read_access(app, request, policy_reader=self._policy_reader),
                creator=self,
                session_id=request.session_id,
                reads=self._native_reads,
                require_current=lambda: None,
            )
        except Exception:
            view = AccessView()
        finally:
            self._reading = False
        if not self.is_mounted:
            return
        if self._selection() != request:
            await self._poll_access()  # In this task, not a second worker.
            return
        self._publish(view)

    def _publish(self, view: AccessView) -> None:
        if view == self._view:
            return
        self._view = view
        self.tooltip = Text(view.summary + " · Open Access details")
        self.fit_label()
        if self._modal is not None:
            self._modal.update_view(view)

    def fit_label(
        self, *, status_width: int | None = None, emergency_stop: bool = False
    ) -> None:
        """Remember the strip's space needs across asynchronous access updates."""
        if status_width is not None:
            self._status_width = status_width
            self._emergency_stop = emergency_stop
        label = self._view.summary
        if not self.parent:
            return
        # Two 2-cell paging arrows, button line padding and trailing margin.
        reserved = max(12, self._status_width + 4 + 2 + 1)
        limit = max(1, self.parent.content_region.width - reserved)
        if cell_len(label) > limit and self._view.compact:
            access, profile, *facts = self._view.compact
            suffix = " ".join(facts)
            room = max(1, limit - cell_len(access + "  " + suffix))
            name = Text(profile)
            name.truncate(room, overflow="ellipsis")
            label = f"{access} {name.plain} {suffix}"
        # Only an emergency hold may displace compact access warnings.
        if self._emergency_stop and cell_len(label) > limit:
            compact = Text(label)
            compact.truncate(limit, overflow="ellipsis")
            label = compact.plain
        if str(self.label) != label:
            self.label = Text(label)
            self.refresh(layout=True)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self.sync_access()
        self._modal = ConsoleAccessModal(self._view)
        self.app.push_screen(self._modal, self._manage)

    def _manage(self, category: str | None) -> None:
        self._modal = None
        if category:
            from ...Constants import TAB_SETTINGS
            from ...UI.Navigation.main_navigation import NavigateToScreen

            context = (
                self._view.permissions_context()
                if category == "tools"
                else {"category": category}
            )
            self.screen.post_message(
                NavigateToScreen(TAB_SETTINGS, screen_context=context)
            )
