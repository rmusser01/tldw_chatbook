"""Edit a local source, and state what deleting one destroys (ADR-402)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Select, Static

from ...Subscriptions.db_offload import run_db_off_loop
from ...Utils.input_validation import validate_text_input
from ...Widgets.confirmation_dialog import ConfirmationDialog
from ...Widgets.prune_safe_select import PruneSafeSelect
from .screen_diagnostics import BACKEND_ERRORS, LOCAL_ERRORS, logger
from .sources_pane import DEFAULT_SOURCE_FREQUENCY_SECONDS, SourcesPane

if TYPE_CHECKING:
    from ..Screens.watchlists_collections_screen import WatchlistsCollectionsScreen


class SourceSettingsDialog(ModalScreen[dict[str, Any] | None]):
    """Rename a local source or change its interval, keeping its history.

    Pausing is not offered here: the Inspector's `Pause feed checks` reviews
    every Watchlist the source feeds before it writes.
    """

    BINDINGS = [("escape", "cancel", "Cancel")]
    AUTO_FOCUS = "#source-settings-name"

    def __init__(self, source: dict[str, Any]) -> None:
        super().__init__()
        self.source_name = str(source.get("title") or source.get("name") or "")
        self.frequency = int(
            (source.get("settings") or {}).get("check_frequency")
            or DEFAULT_SOURCE_FREQUENCY_SECONDS
        )

    def compose(self) -> ComposeResult:
        options = list(SourcesPane._FREQUENCY_OPTIONS)
        if self.frequency not in dict(options).values():
            options.append((f"Every {self.frequency}s", self.frequency))
        with Vertical(id="sources-settings-dialog", classes="opml-dialog"):
            yield Static("Edit local source", classes="dialog-title")
            yield Static("Name and check interval")
            yield Input(self.source_name, id="source-settings-name", compact=True)
            yield PruneSafeSelect(
                options,
                value=self.frequency,
                id="source-settings-frequency",
                allow_blank=False,
                compact=True,
            )
            yield Static(
                "History and groups stay linked. To change the URL, add a new source "
                "and use Pause feed checks in the Inspector on this one."
            )
            with Horizontal(classes="dialog-buttons"):
                yield Button("Save", id="source-settings-save", variant="success")
                yield Button("Cancel", id="source-settings-cancel")

    def action_cancel(self) -> None:
        self.dismiss(None)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        if event.button.id != "source-settings-save":
            self.action_cancel()
            return
        name_input = self.query_one("#source-settings-name", Input)
        name = name_input.value.strip()
        if not name or not validate_text_input(name, max_length=255):
            self.notify(
                "Enter a valid source name up to 255 characters.", severity="error"
            )
            name_input.focus()
            return
        changes: dict[str, Any] = {}
        if name != self.source_name:
            changes["name"] = name
        seconds = self.query_one("#source-settings-frequency", Select).value
        if seconds != self.frequency:
            changes["check_frequency"] = seconds
        self.dismiss(changes)


async def edit_source(
    screen: WatchlistsCollectionsScreen, source: dict[str, Any]
) -> None:
    """Review and save one local source's name and interval."""
    if screen.runtime_backend != "local" or source.get("backend") != "local":
        screen._notify_watchlists(
            "Edit this source on its server. Local edits are unavailable here.",
            severity="warning",
        )
        return
    changes = await screen.app.push_screen_wait(SourceSettingsDialog(source))
    if not changes or screen.runtime_backend != "local":
        return
    try:
        updated = await screen._controller.update_source(
            runtime_backend="local", item_id=source["id"], payload=changes
        )
    except BACKEND_ERRORS:
        logger.opt(exception=True).warning("Saving a Watchlists source failed.")
        screen._notify_watchlists(
            "Could not save the source. Reload Sources and retry.", severity="error"
        )
        return
    loop = screen._scheduler_loop() if "check_frequency" in changes else None
    if loop is not None:
        loop.request_reload()
    if screen.runtime_backend != "local":
        return
    if (screen.selected_source or {}).get("id") == source["id"]:
        screen.selected_source = updated
        screen._select_entity(updated)
    screen._notify_watchlists("Source saved. History and memberships preserved.")
    screen._load_tree_data()
    screen._refresh_overview_data()
    screen._refresh_local_wc_snapshot()
    await screen._load_sources_preserving_selection()


async def deletion_impact(
    screen: WatchlistsCollectionsScreen,
    kind: Literal["watchlist", "source"],
    row_id: int | None,
) -> str:
    """Count what a deletion removes, or say plainly that it is unknown."""
    service = screen._watchlist_bundle_service()
    if service is not None and row_id is not None:
        try:
            return await run_db_off_loop(
                service.db, service.deletion_impact, kind=kind, row_id=row_id
            )
        except LOCAL_ERRORS:
            logger.opt(exception=True).warning("Watchlists deletion counts failed.")
    return "Counts unavailable. All dependent records will still be removed."


async def confirm_source_delete(
    screen: WatchlistsCollectionsScreen, source: dict[str, Any], backend: str
) -> None:
    """Name the dependent records, with Cancel focused, before deleting."""
    title = source.get("title") or source.get("name") or source.get("id")
    if backend == "local":
        impact = await deletion_impact(
            screen, "source", screen._local_source_row_id(source)
        )
        message = (
            f"Delete source {title} from every Watchlist?\n\n"
            "Permanently deletes its articles, changes, saved page versions, run "
            f"history, filters, alert rules and memberships. {impact}\n"
            "Watchlists and kept copies survive. To keep the history, cancel and use "
            "Remove in the rail to unlink it, or Pause feed checks in the Inspector."
        )
    else:
        message = (
            f"Delete server source {title}? Related data loss depends on the server. "
            "Cancel to review there first."
        )
    if backend != screen.runtime_backend:
        return
    confirmed = await screen.app.push_screen_wait(
        ConfirmationDialog(
            title="Delete source",
            message=message,
            confirm_label="Delete source",
            cancel_label="Cancel",
            classes="destructive-confirm",
        )
    )
    if confirmed and screen.runtime_backend == backend:
        # Own worker: a second Delete replaces this review, and must not cancel
        # the receipt and reloads of a delete that has already been confirmed.
        screen.run_worker(screen._delete_source(source["id"]), group="wc_delete_source")
