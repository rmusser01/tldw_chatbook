"""Screen-local guide to a first saved briefing. Scheduling stays independent."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Static

from ...Subscriptions.db_offload import run_db_off_loop
from ...Widgets.modal_dismissal import SafeModalDismissMixin
from .watchlist_tree import TreeScope

if TYPE_CHECKING:
    from ..Screens.watchlists_collections_screen import WatchlistsCollectionsScreen
    from .artifacts_pane import ArtifactsPane


class BriefingDestination(SafeModalDismissMixin, ModalScreen[int | None]):
    """Select a stored identity or explicitly request a new name."""

    SAFE_MODAL_CONTENT = "#watchlist-briefing-choose-dialog"
    BINDINGS = [("escape", "request_safe_cancel", "Cancel")]

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        super().__init__(id="watchlists-briefing-destination")
        self.rows = rows

    def compose(self) -> ComposeResult:
        with Vertical(id="watchlist-briefing-choose-dialog", classes="opml-dialog"):
            yield Static("Choose a Watchlist", classes="dialog-title")
            yield Static(
                "A Watchlist groups the feeds for your briefing.", classes="h-auto"
            )
            with VerticalScroll(id="watchlist-briefing-choose-options"):
                for row in self.rows:
                    yield Button(
                        Text(str(row["name"])),
                        id=f"briefing-list-{row['id']}",
                        compact=True,
                    )
            with Horizontal(classes="dialog-buttons"):
                yield Button("New Watchlist", id="briefing-list-new")
                yield Button("Cancel", id="briefing-list-cancel")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        key = event.button.id
        if key == "briefing-list-new":
            self.dismiss_safe_once(0)
        elif key == "briefing-list-cancel":
            self.dismiss_safe_once(None)
        else:
            for row in self.rows:
                if key == f"briefing-list-{row['id']}":
                    self.dismiss_safe_once(int(row["id"]))
                    return


@dataclass(frozen=True)
class BriefingSetup:
    """Only local, committed Watchlist identity travels across sections."""

    watchlist_id: int
    origin: str
    db: Any

    def matches(self, screen: WatchlistsCollectionsScreen) -> bool:
        return (
            screen.runtime_backend == "local"
            and self.db is screen._briefings_db()
            and self.watchlist_id == screen._briefing_watchlist_id()
        )


async def start_setup(screen: WatchlistsCollectionsScreen) -> None:
    """Review a saved list or commit an explicit Create before opening its inputs."""
    service = screen._watchlist_bundle_service()
    origin = screen.active_section
    scope = screen.tree_scope

    def current() -> bool:
        return (
            screen._dom_is_live
            and screen.app.screen is screen
            and screen.active_section == origin
            and screen.tree_scope == scope
            and screen.runtime_backend == "local"
            and screen._watchlist_bundle_service() is service
        )

    if not service or not current():
        return
    wid = screen._briefing_watchlist_id()
    if wid is None:
        rows = await run_db_off_loop(service.db, service.list_watchlists)
        if not current():
            return
        wid = (
            await screen.app.push_screen_wait(BriefingDestination(rows)) if rows else 0
        )
        if wid is None or not current():
            return
    if not wid:
        name = await screen._prompt_watchlist_name(
            dialog_title="Name a Watchlist to group your briefing feeds",
            submit_label="Create Watchlist",
        )
        if not name or not current():
            return
        try:
            created = await run_db_off_loop(
                service.db,
                service.create_with_sources,
                name,
                description=None,
                tags=None,
                source_ids=(),
                if_exists="conflict",
            )
        except ValueError:
            screen._load_tree_data()
            screen._notify_watchlists(
                "That Watchlist already exists. Choose it or try another name.",
                severity="warning",
            )
            return
        wid = int(created["watchlist"]["id"])
        if not current():
            return
        await screen._load_tree_data().wait()
    if not current():
        return
    if not any(row["id"] == wid for row in screen._tree_watchlists):
        screen._notify_watchlists(
            "Refresh Watchlists and choose the saved list.", severity="warning"
        )
        return
    screen._briefing_setup = BriefingSetup(wid, origin, service.db)
    target = TreeScope(kind="watchlist", watchlist_id=wid)
    # A section change and a scope change each start a load. Commit the
    # scope first so only one reader refresh owns the new destination.
    if screen.tree_scope != target:
        screen._commit_management_tree_scope(target)
    elif origin == "artifacts":
        screen._apply_briefing_state_to_pane()
        screen._request_briefings_refresh(read_only=True)
    screen.active_section = "artifacts"


def finish_setup(screen: WatchlistsCollectionsScreen, action: str) -> None:
    """Leave a one-off review without changing feed checks or recurrence."""
    setup = screen._briefing_setup
    if action == "latest" and screen.runtime_backend == "local":
        latest = next(
            (
                row
                for row in screen._loaded_briefings
                if row.get("status") == "complete"
                and row.get("watchlist_id") == screen._briefing_watchlist_id()
            ),
            None,
        )
        if latest:
            screen._briefing_setup = None
            screen._request_briefings_refresh(
                select_briefing_id=int(latest["id"]), read_only=True
            )
        return
    if not setup or not setup.matches(screen):
        return
    screen._briefing_setup = None
    if action == "back":
        screen.active_section = setup.origin
        screen._notify_watchlists(
            "Setup closed. Saved Watchlists and feeds are kept. No schedule changed.",
            markup=False,
        )
    elif action == "quiet":
        screen._notify_watchlists(
            "No new items. Check again later. No briefing or schedule was created.",
            markup=False,
        )
    if screen.active_section == "artifacts":
        screen._apply_briefing_state_to_pane()


def guide_controls(pane: ArtifactsPane) -> ComposeResult:
    """Show the next meaningful step alongside existing reader controls."""
    inputs = pane.input_snapshot
    if inputs is None:
        copy = "Loading your Watchlist…"
    elif not inputs.member_count:
        copy = "Watchlist saved. Add a feed or link one you already follow."
    elif inputs.state == "quiet" and not inputs.check_targets:
        copy = "No new items. Schedule future attempts or finish for now."
    elif pane.inputs_allow_generation:
        copy = "Review your items and model. Generating saves one briefing and marks these items as covered."
    else:
        copy = "Check now fetches feeds. Only Generate writes a briefing."
    yield Static(
        f"Daily briefing · {copy} Scheduling is optional.",
        markup=False,
        classes="h-auto",
        id="briefing-setup-step",
    )
    with Horizontal(classes="destination-filter-strip"):
        yield Button(
            "Back",
            id="briefing-setup-back",
            compact=True,
            tooltip="Esc · Keep saved feeds and leave setup",
        )
        if any(row.get("status") == "complete" for row in pane.briefings):
            yield Button("Open latest", id="briefing-open-latest", compact=True)
        if inputs and inputs.state == "quiet" and not inputs.check_targets:
            yield Button("Finish for now", id="briefing-setup-quiet", compact=True)
    if inputs:
        with Horizontal(classes="destination-filter-strip"):
            yield Button("Add feed", id="artifacts-input-add", compact=True)
            yield Button("Link existing", id="artifacts-input-link", compact=True)


def schedule_controls(pane: ArtifactsPane) -> ComposeResult:
    """Offer the shared draft after a guided result or a healthy quiet check."""
    inputs = pane.input_snapshot
    if pane.guided and not pane.scheduled:
        written = any(row.get("status") == "complete" for row in pane.briefings)
        if (
            not inputs
            or inputs.check_targets
            or not (written or inputs.state == "quiet")
        ):
            return
    with Horizontal(classes="destination-filter-strip"):
        yield Button(
            "Edit schedule" if pane.scheduled else "Schedule briefing",
            id="artifacts-edit-schedule",
            compact=True,
            tooltip=(
                "Review timing before saving. A scheduler reload is requested immediately. "
                "Runs while the app is open."
                if pane.briefing_schedules_enabled
                else "Scheduling is off in Settings. Stored timing resumes when enabled."
            ),
        )
        if pane.scheduled:
            yield Button("Turn off briefing", id="artifacts-input-off", compact=True)
            if not pane.guided and any(
                row.get("status") == "complete" for row in pane.briefings
            ):
                yield Button("Open latest", id="briefing-open-latest", compact=True)


def empty_source_actions(screen: WatchlistsCollectionsScreen, section: str) -> list:
    """Keep direct source creation and OPML beside the local Read invitation."""
    first_read = (
        section == "items"
        and screen.runtime_backend == "local"
        and screen.tree_scope.kind == "all"
        and not screen._items_search_query
        and not screen._loaded_items
        and not screen._tree_failure_episode_active
    )
    if section == "artifacts" and screen._guided_briefing():
        return []
    widgets = [
        Static(
            "No Watchlists sources yet. Choose feeds, check for news and write your first summary."
            if first_read
            else "No Watchlists sources yet.",
            id="wc-empty-state",
        )
    ]
    if section == "sources":
        return widgets
    actions = []
    if first_read:
        actions.append(
            Button(
                "Set up a daily briefing",
                id="wc-setup-briefing",
                variant="primary",
                compact=True,
            )
        )
    actions.extend(
        [
            Button(
                "New source",
                id="wc-empty-create-source",
                compact=True,
                tooltip="Add a feed or web page.",
            ),
            Button(
                "Import OPML",
                id="wc-empty-import-opml",
                compact=True,
                tooltip="Import sources from an OPML file.",
            ),
        ]
    )
    widgets.append(
        Horizontal(*actions, id="wc-empty-actions", classes="destination-filter-strip")
    )
    return widgets
