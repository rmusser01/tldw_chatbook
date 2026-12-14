"""Home dashboard screen for the master shell."""

import asyncio
import inspect
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loguru import logger
from rich.markup import escape as escape_markup
from textual import on, work
from textual.app import ComposeResult
from textual.containers import Container, Horizontal
from textual.widgets import Button, Static

from tldw_chatbook.Chat.console_session_settings import (
    build_console_settings_readiness,
    build_default_console_session_settings,
)
from tldw_chatbook.Chat.provider_test_evidence import shared_connection_evidence
from tldw_chatbook.config import (
    get_cli_setting,
    load_settings,
    save_setting_to_cli_config,
)
from tldw_chatbook.Constants import (
    CONSOLE_NAV_CONTEXT_RESUME_LOCAL_CONVERSATION_ID,
    KANBAN_NAV_CONTEXT_BOARD_KEY,
    KANBAN_NAV_CONTEXT_CARD_ID,
    KANBAN_NAV_CONTEXT_COLUMN,
    LIBRARY_NAV_CONTEXT_INGEST,
    LIBRARY_NAV_CONTEXT_NOTE_ID,
    LIBRARY_NAV_CONTEXT_OPEN_SOURCE_ID,
    LIBRARY_NAV_CONTEXT_OPEN_SOURCE_TYPE,
    MEDIA_BROWSE_SUBVIEW_READ_IT_LATER,
    MEDIA_NAV_CONTEXT_BROWSE_SUBVIEW,
    TAB_CHAT,
    TAB_KANBAN,
    TAB_LIBRARY,
    TAB_WATCHLISTS_COLLECTIONS,
    WATCHLISTS_NAV_CONTEXT_SECTION,
    WATCHLISTS_SECTION_NOTIFICATIONS,
    WATCHLISTS_SECTION_RUNS,
)
from tldw_chatbook.Home.active_work_adapter import ACTIVE_WORK_CACHE_TTL_SECONDS
from tldw_chatbook.Home.dashboard_state import (
    HOME_OPEN_ITEM_CONTROL_ID,
    HOME_PRIMARY_ACTION_ID,
    HOME_RESUME_KIND_CONVERSATION,
    HOME_RESUME_KIND_MEDIA,
    HOME_RESUME_KIND_NOTE,
    HOME_RESUME_LATEST_CONTROL_ID,
    HOME_START_CONVERSATION_CONTROL_ID,
    LOCAL_CONVERSATION_ITEM_ID_PREFIX,
    LOCAL_MEDIA_ITEM_ID_PREFIX,
    LOCAL_NOTE_ITEM_ID_PREFIX,
    HomeActiveWorkItem,
    HomeAction,
    HomeContentSnapshot,
    HomeControl,
    HomeDashboard,
    HomeDashboardInput,
    apply_home_content_snapshot,
    build_home_triage_state,
    choose_home_selected_item,
    content_item_kind,
    summarize_home_dashboard,
)
from tldw_chatbook.Home.home_rail_state import (
    HOME_RAIL_SECTION_IDS,
    HomeRailPreferences,
    coerce_home_rail_preferences,
    serialize_home_rail_preferences,
)
from tldw_chatbook.Widgets.destination_rail import (
    RAIL_SECTION_TOGGLE_PREFIX,
    DestinationRailSectionHeader,
)
from tldw_chatbook.Widgets.Home.home_canvas import HomeCanvas
from tldw_chatbook.Widgets.Home.home_rail import HOME_RAIL_ROW_PREFIX, HomeRail

if TYPE_CHECKING:
    from tldw_chatbook.Home.home_kanban_state import (
        HomeKanbanCardSummary,
        HomeKanbanColumnState,
        HomeKanbanPreferences,
    )
    from tldw_chatbook.Widgets.Home.home_kanban_widget import (
        HomeKanbanCardSelected,
        HomeKanbanConfigureRequested,
        HomeKanbanOpenBoardRequested,
    )

from ..Navigation.base_app_screen import BaseAppScreen
from ..Navigation.main_navigation import NavigateToScreen
from ..Navigation.screen_state_store import RuntimeIdentity
from ...state.settings_config_models import SettingsCategoryId


HOME_CONTROL_METHODS = {
    "home-approve": "approve_active_home_item",
    "home-reject": "reject_active_home_item",
    "home-pause": "pause_active_home_item",
    "home-resume": "resume_active_home_item",
    "home-retry": "retry_active_home_item",
    "home-open-details": "open_active_home_item_details",
    "home-open-in-console": "open_active_home_item_in_console",
    "home-open-chatbook-details": "open_active_home_item_details",
    "home-open-chatbook-in-console": "open_active_home_item_in_console",
    "home-review-flashcards": "open_home_flashcards_review",
}

HOME_CONTROL_METHODS_WITH_TARGET_ROUTE = {
    "home-open-details",
    "home-open-in-console",
    "home-open-chatbook-details",
    "home-open-chatbook-in-console",
}


def _home_runtime_status_label(state: HomeDashboardInput) -> str:
    source = str(state.runtime_source or "local").strip().lower()
    if source != "server":
        return "Local"
    server_label = str(state.server_label or "").strip()
    return f"Server: {server_label}" if server_label else "Server"


def _home_primary_action_context(
    action: object,
    dashboard_input: HomeDashboardInput | None = None,
) -> dict[str, object]:
    action_id = getattr(action, "action_id", None)
    if action_id == "fix_model_setup":
        return {"category": SettingsCategoryId.PROVIDERS_MODELS.value}
    if action_id == "import_sources":
        # The suggestion promises an importer ("Import Library sources") --
        # land Library on its ingest canvas, the same navigation-context
        # contract as app.py's ingest deep link (TASK-2765).
        return {LIBRARY_NAV_CONTEXT_INGEST: True}
    if action_id == "resume_last_conversation":
        # The terminal suggestion deep-links the newest conversation into
        # Console via the resume-navigation seam (spec §4; the contract
        # shipped upstream as CONSOLE_NAV_CONTEXT_RESUME_LOCAL_CONVERSATION_ID).
        resume_id = str(getattr(dashboard_input, "resume_id", "") or "")
        if resume_id:
            return {CONSOLE_NAV_CONTEXT_RESUME_LOCAL_CONVERSATION_ID: resume_id}
    if action_id == "review_read_later":
        # Land Media on the saved-reading queue, not the generic list.
        return {MEDIA_NAV_CONTEXT_BROWSE_SUBVIEW: MEDIA_BROWSE_SUBVIEW_READ_IT_LATER}
    if action_id == "review_notifications" and getattr(
        action, "target_route", None
    ) in {
        "subscriptions",
        TAB_WATCHLISTS_COLLECTIONS,
    }:
        return {WATCHLISTS_NAV_CONTEXT_SECTION: WATCHLISTS_SECTION_NOTIFICATIONS}
    if action_id == "review_failed_work" and getattr(action, "target_route", None) in {
        "subscriptions",
        TAB_WATCHLISTS_COLLECTIONS,
    }:
        return {WATCHLISTS_NAV_CONTEXT_SECTION: WATCHLISTS_SECTION_RUNS}
    return {}


# T190: max characters of a raw resume-candidate title kept on the resume
# control's Button label (truncated BEFORE markup-escaping so the escape
# backslashes can never be cut mid-sequence).
_HOME_RESUME_TITLE_MAX_CHARS = 40

# TASK-2763: Home's auto-refresh poll cadence. Keyed to the active-work
# adapter's cache TTL (not faster: a tick inside a fresh cache window can
# only no-op; not slower: this is the bound on how stale the rail can get
# between interactions). A module constant (not an inline literal) purely
# so tests can shrink it -- the default is pinned to the adapter TTL by
# ``test_home_auto_refresh_interval_follows_adapter_cache_ttl``.
_HOME_AUTO_REFRESH_INTERVAL_SECONDS = ACTIVE_WORK_CACHE_TTL_SECONDS

# Sections load_settings() always injects into a disk-loaded config but which
# test fakes never carry -- the exact marker check Console's readiness
# staleness fix uses (chat_screen._CONSOLE_LIVE_CONFIG_MARKER_SECTIONS,
# task-177). A real boot snapshot is safe to refresh from disk; an injected
# hermetic test config must be honored verbatim.
_HOME_LIVE_CONFIG_MARKER_SECTIONS = ("general", "logging")

#: The default pair's blockers that make Home's Model word read "Not ready":
#: those a connection test produces (the Console's own set, TASK-33005.9) and
#: a first reply that never started (TASK-34100.5 review r2: Console's "Not
#: ready · no reply"; it never locks, so Console still counts as ready).
_HOME_NOT_READY_BLOCKERS = frozenset(
    {"endpoint_unreachable", "credential_rejected", "no_reply_on_send"}
)

# Responsive breakpoint for Home's main region (canvas + Kanban column):
# >= 110 cols lays them out side-by-side; < 110 cols stacks Kanban below canvas
# while keeping HomeRail and HomeCanvas side-by-side.
_HOME_KANBAN_HORIZONTAL_MIN_WIDTH = 110
_HOME_KANBAN_BACKLOG_KEY_PREFIX = "backlog_md:"
_HOME_KANBAN_UNCONFIGURED_MESSAGE = (
    "No Kanban board yet — open Kanban (F9) or click Select."
)
_HOME_KANBAN_BOARD_UNAVAILABLE_MESSAGE = (
    "Selected board is unavailable — click Select to choose another."
)
_HOME_KANBAN_COLUMN_UNAVAILABLE_MESSAGE = (
    "Selected column is unavailable — click Select to choose another."
)


def _card_view_to_home_summary(card: Any) -> "HomeKanbanCardSummary":
    """Project a Kanban CardView duck-type into a lightweight Home card summary."""
    from tldw_chatbook.Home.home_kanban_state import HomeKanbanCardSummary

    card_id = str(getattr(card, "id", "") or "")
    display_id = str(getattr(card, "display_id", "") or card_id)
    return HomeKanbanCardSummary(
        card_id=card_id,
        display_id=display_id,
        title=str(getattr(card, "title", "") or ""),
        priority=getattr(card, "priority", None),
        due_date=getattr(card, "due_date", None),
        checklist_done=int(getattr(card, "checklist_done", 0) or 0),
        checklist_total=int(getattr(card, "checklist_total", 0) or 0),
    )


def _match_kanban_board(boards: Sequence[Any], board_key: str) -> Any | None:
    """Resolve ``board_key`` against a pre-fetched board list without extra I/O."""
    cleaned = str(board_key or "").strip()
    if not cleaned:
        return None
    for board in boards:
        if getattr(board, "board_key", "") == cleaned:
            return board
    if cleaned.startswith(_HOME_KANBAN_BACKLOG_KEY_PREFIX):
        raw_root = cleaned[len(_HOME_KANBAN_BACKLOG_KEY_PREFIX) :].strip()
        if raw_root:
            try:
                normalized = (
                    f"{_HOME_KANBAN_BACKLOG_KEY_PREFIX}"
                    f"{Path(raw_root).expanduser().resolve()}"
                )
            except (OSError, RuntimeError, ValueError):
                normalized = ""
            if normalized:
                for board in boards:
                    if getattr(board, "board_key", "") == normalized:
                        return board
    return None


def _match_kanban_column(statuses: Sequence[str], column_name: str) -> str | None:
    """Find ``column_name`` in ``statuses`` (exact match first, then casefold)."""
    cleaned = str(column_name or "").strip()
    if not cleaned:
        return None
    for status in statuses:
        if status == cleaned:
            return status
    folded = cleaned.casefold()
    for status in statuses:
        if isinstance(status, str) and status.strip().casefold() == folded:
            return status
    return None


def _format_home_kanban_board_option_label(board: Any) -> str:
    """Build a human-readable picker label distinguishing board sources."""
    name = str(getattr(board, "name", "") or getattr(board, "board_key", "") or "Board")
    source_kind = str(getattr(board, "source_kind", "") or "")
    read_only = bool(getattr(board, "read_only", False))
    if source_kind == "backlog_md":
        suffix = "Backlog.md, read-only" if read_only else "Backlog.md"
        return f"{name} ({suffix})"
    if source_kind == "local":
        return f"{name} (Local)"
    return name


async def _await_home_seam_result(awaitable: Any) -> Any:
    """Await a seam's awaitable inside the worker thread's private loop."""
    return await awaitable


def _home_response_total(result: Any) -> int | None:
    """Extract a total count from a scope-service list response.

    Mirrors the shapes Library's rail counts consume: the local
    conversation service returns ``{"items", "pagination": {"total"}}``,
    the local media service ``{"items", "pagination": {"total_items"}}``.

    Args:
        result: The raw service response.

    Returns:
        The non-negative total, or ``None`` when the response carries no
        authoritative total (never falls back to a page-sample length --
        Home fetches limit-1 pages, so a sample count would be a lie).
    """
    if not isinstance(result, Mapping):
        return None
    pagination = result.get("pagination")
    candidates = []
    if isinstance(pagination, Mapping):
        candidates.extend((pagination.get("total"), pagination.get("total_items")))
    candidates.append(result.get("total"))
    for candidate in candidates:
        if isinstance(candidate, bool):
            continue
        try:
            if candidate is not None:
                return max(int(candidate), 0)
        except (TypeError, ValueError):
            continue
    return None


def _home_record_timestamp(record: Mapping[str, Any] | None) -> datetime:
    """Parse a record's freshest timestamp for newest-wins comparison."""
    fallback = datetime.min.replace(tzinfo=timezone.utc)
    if not isinstance(record, Mapping):
        return fallback
    for key in ("last_modified", "updated_at", "created_at"):
        raw = record.get(key)
        if raw in (None, ""):
            continue
        if isinstance(raw, datetime):
            # DB layers may hand back datetimes directly; no str round-trip
            # (PR #608 review).
            return raw if raw.tzinfo else raw.replace(tzinfo=timezone.utc)
        text = str(raw).strip().replace("Z", "+00:00")
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError:
            continue
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed
    return fallback


_HOME_CONTENT_FETCH_LIMIT = 8


def _home_content_records(
    notes_result: Any,
    conversations_result: Any,
    media_result: Any,
) -> list[tuple[str, Mapping[str, Any]]]:
    """Merge the three content seams into (kind, raw record) newest-first.

    Shapes mirror ``_home_first_record``: a seam result is either a bare
    list of records or a mapping carrying ``items``. Records without a
    usable id are dropped.
    """
    merged: list[tuple[str, Mapping[str, Any]]] = []
    for kind, result in (
        (HOME_RESUME_KIND_CONVERSATION, conversations_result),
        (HOME_RESUME_KIND_NOTE, notes_result),
        (HOME_RESUME_KIND_MEDIA, media_result),
    ):
        records = result.get("items") if isinstance(result, Mapping) else result
        if not isinstance(records, Sequence) or isinstance(
            records, (str, bytes, bytearray)
        ):
            continue
        for record in records:
            if isinstance(record, Mapping) and record.get("id") not in (None, ""):
                merged.append((kind, record))
    merged.sort(key=lambda pair: _home_record_timestamp(pair[1]), reverse=True)
    return merged


def _home_content_resume_fields(
    merged: list[tuple[str, Mapping[str, Any]]],
) -> tuple[str, str, str, str]:
    """(resume_kind, resume_id, raw truncated title, updated_at) of the top.

    The title stays RAW here (truncated before escaping so escape
    backslashes can never be cut mid-sequence); it is escaped exactly
    once, in ``build_home_resume_control``.
    """
    if not merged:
        return "", "", "", ""
    kind, record = merged[0]
    title = " ".join(str(record.get("title") or "").split())
    if len(title) > _HOME_RESUME_TITLE_MAX_CHARS:
        title = title[: _HOME_RESUME_TITLE_MAX_CHARS - 1].rstrip() + "…"
    return (
        kind,
        str(record.get("id")),
        title,
        _home_record_timestamp(record).isoformat(),
    )


# (source label, detail route) per content kind for rail rows.
_HOME_CONTENT_SOURCE_LABELS = {
    HOME_RESUME_KIND_CONVERSATION: ("Conversations", "chat"),
    HOME_RESUME_KIND_NOTE: ("Notes", "library"),
    HOME_RESUME_KIND_MEDIA: ("Media", "library"),
}
_HOME_CONTENT_ID_PREFIXES = {
    HOME_RESUME_KIND_CONVERSATION: LOCAL_CONVERSATION_ITEM_ID_PREFIX,
    HOME_RESUME_KIND_NOTE: LOCAL_NOTE_ITEM_ID_PREFIX,
    HOME_RESUME_KIND_MEDIA: LOCAL_MEDIA_ITEM_ID_PREFIX,
}


def _home_content_recent_items(
    merged: list[tuple[str, Mapping[str, Any]]],
    *,
    exclude_id: str,
) -> tuple[HomeActiveWorkItem, ...]:
    """Build rail-ready content items, excluding the banner item.

    Titles are markup-escaped HERE (rail rows render straight into Button
    labels, which parse Rich markup); the banner's raw title is handled
    separately by ``_home_content_resume_fields`` -- exactly one escape
    per surface.
    """
    items: list[HomeActiveWorkItem] = []
    for kind, record in merged:
        item_id = f"{_HOME_CONTENT_ID_PREFIXES[kind]}{record.get('id')}"
        if item_id == exclude_id:
            continue
        source, route = _HOME_CONTENT_SOURCE_LABELS[kind]
        raw_title = " ".join(str(record.get("title") or "").split())
        title = escape_markup(raw_title) or escape_markup(
            f"{kind.title()} {record.get('id')}"
        )
        items.append(
            HomeActiveWorkItem(
                item_id=item_id,
                title=title,
                source=source,
                status="ready",
                detail_route=route,
                console_available=(kind == HOME_RESUME_KIND_CONVERSATION),
                updated_at=_home_record_timestamp(record).isoformat(),
            )
        )
    return tuple(items)


class HomeActionButton(Button):
    """Home button that emits press events even when app chrome hides layout."""

    def __init__(
        self, *args, fallback_press: Callable[[], None] | None = None, **kwargs
    ):
        super().__init__(*args, **kwargs)
        self._fallback_press = fallback_press

    def press(self):
        if not self.display and self._fallback_press is not None:
            self._fallback_press()
            return self
        return super().press()


class HomeScreen(BaseAppScreen):
    """Dashboard, notifications, readiness, and next-best action surface."""

    def __init__(self, app_instance, **kwargs):
        super().__init__(app_instance, "home", **kwargs)
        self._current_dashboard: HomeDashboard | None = None
        self._current_dashboard_input: HomeDashboardInput | None = None
        self._home_selected_row_id: str = ""
        # T152: the scoped canvas controls the user actually sees/presses
        # (``triage.canvas.actions``) -- kept alongside ``_current_dashboard``
        # (the UNSCOPED ``summarize_home_dashboard`` controls) because only
        # the scoped set carries a selection-aware ``target_id`` (e.g.
        # ``home-retry`` pointed at the SELECTED failed item rather than
        # just the first failed item in the list). See
        # ``_activate_home_control``.
        self._current_canvas_controls: tuple[HomeControl, ...] = ()
        # TASK-2760: the canvas's own ``next_action`` -- the action whose
        # label the primary-action button and ``Next:`` callout render.
        # Distinct from ``_current_dashboard.next_action`` whenever the H3
        # suppression fires for the selected item (the canvas recomputes
        # with exclusions; the dashboard summary does not), so the press
        # handler must dispatch from THIS one or the button navigates to a
        # route it never named.
        self._current_canvas_next_action: HomeAction | None = None
        # TASK-2763: auto-refresh state. ``_home_refresh_timer`` drives the
        # periodic re-sync (created on first resume, paused while another
        # route is on top); the live-work signature caches the last-seen
        # ingest-feed state so a tick can detect an ingest-job change even
        # while the adapter's seam cache is still fresh; the pending flag
        # carries "re-sync needed" from the tick into the cache worker.
        self._home_refresh_timer = None
        self._home_live_active_work_signature: tuple | None = None
        self._home_pending_live_active_work_sync = False
        # Late worker completion may land while this reusable screen is hidden.
        # Replay presentation only after the next visit's cache worker settles.
        self._home_pending_refresh_sync = False
        # T190: cached content/readiness snapshot, refreshed by the
        # ``_refresh_home_content_snapshot`` worker off the compose path and
        # merged into every ``_build_dashboard_input``. Per-instance --
        # screens compose fresh on navigation, so every Home visit re-reads
        # the real seams.
        self._home_content_snapshot: HomeContentSnapshot | None = None

    def on_mount(self) -> None:
        """Apply initial responsive layout class for the Home main region.

        No super() call -- Textual's dispatcher invokes BaseAppScreen's own
        handler separately for this event (the on_mount MRO contract).
        """
        self._sync_home_responsive_layout()

    def on_resize(self, _event: Any = None) -> None:
        """Keep the main region's horizontal/stacked layout synced to width."""
        self._sync_home_responsive_layout()

    def _sync_home_responsive_layout(self) -> None:
        """Toggle ``.home-main-stacked`` when viewport width is below 110 cols."""
        width = self.size.width if self.size is not None else 0
        if width <= 0:
            try:
                viewport = self.app.size
                width = viewport.width if viewport is not None else 0
            except Exception:
                width = 0
        if width <= 0:
            return
        stacked = width < _HOME_KANBAN_HORIZONTAL_MIN_WIDTH
        try:
            main_region = self.query_one("#home-main-region", Container)
        except Exception:
            return
        main_region.set_class(stacked, "home-main-stacked")

    def on_screen_resume(self) -> None:
        """Refresh the dashboard for this visit (initial and repeat alike).

        TASK-24452: Home is a reusable route (`ScreenRoute.reusable`), so
        `on_mount` fires once per app run and THIS hook is the per-visit
        seam -- without it, revisits would show the previous visit's
        dashboard. It is also the ONLY dispatch seam: Textual posts
        ``ScreenResume`` on the initial push too, so dispatching from
        ``on_mount`` as well double-ran the refreshers on every first
        visit -- worker exclusivity cancels the superseded handle but
        cannot undo synchronous provider calls already executing on its
        thread (Qodo #2402 finding 4).

        No super() call -- Textual's dispatcher invokes BaseAppScreen's
        own handler separately for this event (the on_mount MRO contract).
        """
        self._sync_home_responsive_layout()
        self._refresh_home_chatbook_artifact_snapshot()
        self._refresh_home_content_snapshot()
        self._refresh_home_active_work_cache()
        self._refresh_home_kanban_widget()
        self._start_home_auto_refresh()

    def on_screen_suspend(self) -> None:
        """Pause the auto-refresh timer while another route is on top.

        TASK-2763: Home is a reusable route, so it stays mounted when the
        user navigates away -- an unpaused timer would keep re-reading the
        active-work seams for an invisible surface. No super() call (same
        MRO contract as ``on_screen_resume`` above).
        """
        timer = self._home_refresh_timer
        if timer is not None:
            timer.pause()

    def _start_home_auto_refresh(self) -> None:
        """Create (once) or resume the TASK-2763 auto-refresh timer.

        The cadence is the adapter's cache TTL
        (``_HOME_AUTO_REFRESH_INTERVAL_SECONDS``): a tick inside a fresh
        cache window can only no-op, so a faster poll would be a busy-loop
        and a slower one needlessly extends how stale the rail can get.
        """
        timer = self._home_refresh_timer
        if timer is None:
            self._home_refresh_timer = self.set_interval(
                _HOME_AUTO_REFRESH_INTERVAL_SECONDS,
                self._home_auto_refresh_tick,
            )
            return
        timer.resume()

    def _home_auto_refresh_tick(self) -> None:
        """One auto-refresh beat: re-sync Home when something changed.

        Runs only while Home is the current screen (a suspended reusable
        screen must not churn seams for an invisible surface). The seam
        re-read itself happens inside the existing cache worker, which
        no-ops while the adapter cache is fresh; the ingest-feed signature
        check is what catches a job progressing inside a fresh cache
        window (ingest jobs are read live at every build, not cached).
        """
        try:
            if not self.is_mounted or self.app.screen is not self:
                return
        except Exception:  # noqa: BLE001 -- a timer tick is never fatal
            return
        signature = self._home_live_active_work_signature_read()
        if signature is not None and signature != self._home_live_active_work_signature:
            self._home_live_active_work_signature = signature
            self._home_pending_live_active_work_sync = True
        self._refresh_home_active_work_cache()

    def _home_live_active_work_signature_read(self) -> tuple | None:
        """The adapter's live active-work signature, or None (no seam)."""
        adapter = getattr(self.app_instance, "home_active_work_adapter", None)
        signature = getattr(adapter, "active_work_change_signature", None)
        if not callable(signature):
            return None
        try:
            return tuple(signature() or ())
        except Exception as exc:  # noqa: BLE001 -- optional seam, degrade quiet
            logger.debug(f"Home live-work signature read failed: {exc}")
            return None

    @work(exclusive=True, group="home-refresh-chatbook-artifact-snapshot", thread=True)
    def _refresh_home_chatbook_artifact_snapshot(self) -> None:
        adapter = getattr(self.app_instance, "home_active_work_adapter", None)
        refresh_flashcards_due = getattr(
            adapter, "refresh_flashcards_due_snapshot", None
        )
        if callable(refresh_flashcards_due):
            chachanotes_db = getattr(self.app_instance, "chachanotes_db", None)
            if getattr(chachanotes_db, "is_memory_db", False):
                # SQLite ``:memory:`` connections are thread-local -- the
                # flashcards-due provider ultimately queries ChaChaNotes
                # directly, and only the thread that created the DB has the
                # migrated schema. Running the refresh on THIS worker thread
                # would open a brand-new, unmigrated in-memory connection, so
                # hop back onto the UI thread for the in-memory case.
                # File-backed DBs keep the off-thread call -- that's the
                # whole point of this worker.
                self.app.call_from_thread(refresh_flashcards_due)
            else:
                refresh_flashcards_due()
        refresh_snapshot = getattr(adapter, "refresh_chatbook_artifact_snapshot", None)
        if callable(refresh_snapshot):
            refresh_snapshot()
        # Open-task queue counts (spec §4): same thread-worker placement as
        # the chatbook snapshot -- the providers hit the evals/media DBs
        # synchronously, so they must not run on the UI thread.
        refresh_open_tasks = getattr(adapter, "refresh_open_tasks_snapshot", None)
        if callable(refresh_open_tasks):
            refresh_open_tasks()
        if not callable(refresh_snapshot):
            return
        self.app.call_from_thread(self._refresh_after_chatbook_artifact_snapshot)

    def _refresh_after_chatbook_artifact_snapshot(self) -> None:
        # TASK-33264: sync in place. A whole-screen recompose here ran once
        # per visit of this reused screen (~68 ms vs ~3 ms) and left each
        # discarded tree pinned in the screen's query_one cache.
        self._sync_home_triage_after_refresh()

    def _sync_home_triage_after_refresh(self, *, cache_ready: bool = False) -> None:
        """Keep hidden completion pending until visible, warmed presentation."""
        # TASK-41702: shutdown's exit fence detaches every node before Textual
        # empties the stack, so a late completion must not read app.screen.
        if not self.is_mounted or not self.is_attached:
            return
        if self.app.screen is not self:
            self._home_pending_refresh_sync = True
            return
        if self._home_pending_refresh_sync and not cache_ready:
            return
        self._sync_home_triage()
        self._home_pending_refresh_sync = False

    @work(exclusive=True, group="home-content-snapshot")
    async def _refresh_home_content_snapshot(self) -> None:
        """Refresh readiness + real content counts/recents off the compose path.

        T190: sources Console readiness from FRESH config (the same seams
        Console uses) and content counts/most-recent items from the same
        scope-service seams the Library rail uses, then syncs the triage
        surface in place. Runs in its own worker group so it never cancels
        (or is cancelled by) the chatbook-artifact snapshot worker.
        """
        snapshot = await self._build_home_content_snapshot()
        if snapshot is None:
            return  # A hidden visit keeps its preceding complete snapshot.
        previous = self._home_content_snapshot
        self._home_content_snapshot = snapshot
        # Only re-sync when the snapshot actually changes what Home shows --
        # an all-default snapshot (nothing ready, nothing counted) must not
        # trigger a redundant adapter rebuild/refresh cycle.
        if snapshot != (previous or HomeContentSnapshot()):
            self._sync_home_triage_after_refresh()

    @work(exclusive=True, group="home-active-work-cache")
    async def _refresh_home_active_work_cache(self) -> None:
        """Warm the active-work adapter's TTL cache off the event loop.

        B3 (task-282): ``home_active_work_adapter.build_dashboard_input``
        used to run its watchlist/notification/server-event seam queries
        synchronously on the UI thread from every compose, triage sync,
        and rail click. The adapter now caches those fields with a short
        TTL (see ``LocalNotificationHomeActiveWorkAdapter``); this worker
        just keeps that cache warm via ``asyncio.to_thread`` so callers on
        the UI thread hit the cache instead of the DB/services. Runs in
        its own worker group so it never cancels (or is cancelled by) the
        content-snapshot/chatbook-artifact workers. Test doubles (e.g.
        ``RecordingHomeActiveWorkAdapter``) don't implement the async
        refresh hook and are silently skipped.
        """
        if getattr(self.app_instance, "_home_dashboard_test_input", None) is not None:
            # ``_build_dashboard_input`` returns the injected test input
            # without ever consulting the adapter, so warming its cache is
            # pure dead weight -- and for memory-backed seams the warm
            # compute runs inline on the event loop, where it measurably
            # delayed mount settling (phase6 power-user replay gate).
            self._home_pending_live_active_work_sync = False
            if self._home_pending_refresh_sync:
                self._sync_home_triage_after_refresh(cache_ready=True)
            return
        adapter = getattr(self.app_instance, "home_active_work_adapter", None)
        refresh = getattr(adapter, "refresh_active_work_cache_async", None)
        if not inspect.iscoroutinefunction(refresh):
            self._home_pending_live_active_work_sync = False
            if self._home_pending_refresh_sync:
                self._sync_home_triage_after_refresh(cache_ready=True)
            return
        try:
            refreshed = await refresh()
        except Exception as exc:
            logger.debug(f"Home active-work cache refresh failed: {exc}")
            # Retain deferred presentation rather than falling into a cold
            # synchronous dashboard read after an unsuccessful warm.
            return
        # TASK-2763: a re-sync is warranted when the adapter actually
        # recomputed (a fresh cache means nothing changed) OR when the
        # auto-refresh tick saw the live ingest feed move inside a fresh
        # cache window (the pending flag).
        pending_live_change = self._home_pending_live_active_work_sync
        self._home_pending_live_active_work_sync = False
        if refreshed or pending_live_change or self._home_pending_refresh_sync:
            self._sync_home_triage_after_refresh(cache_ready=True)

    async def _build_home_content_snapshot(self) -> HomeContentSnapshot | None:
        """Assemble the T190 content snapshot from real seams, degrading quietly."""
        # TASK-41702: past the app's exit fence (shutdown) the stack may be
        # empty; every stack read here, and after each await, checks first.
        if self.is_mounted and (not self.is_attached or self.app.screen is not self):
            return None
        console_ready, check_failed = await asyncio.to_thread(
            self._home_console_model_state, background_credentials=False
        )
        notes_service = getattr(self.app_instance, "notes_scope_service", None)
        conversation_service = getattr(
            self.app_instance, "chat_conversation_scope_service", None
        )
        media_service = getattr(self.app_instance, "media_reading_scope_service", None)
        notes_user_id = (
            getattr(self.app_instance, "notes_user_id", None) or "default_user"
        )

        note_count_result = await self._home_content_seam_call(
            getattr(notes_service, "count_notes", None),
            scope="local_note",
            user_id=notes_user_id,
        )
        notes_result = await self._home_content_seam_call(
            getattr(notes_service, "list_notes", None),
            scope="local_note",
            limit=_HOME_CONTENT_FETCH_LIMIT,
            user_id=notes_user_id,
        )
        conversations_result = await self._home_content_seam_call(
            getattr(conversation_service, "list_conversations", None),
            mode="local",
            # "all" spans global- and workspace-scoped conversations, same
            # as Library's rail count: Console chats persisted inside a
            # workspace session would be invisible under 'global'.
            scope_type="all",
            limit=_HOME_CONTENT_FETCH_LIMIT,
            offset=0,
        )
        media_result = await self._home_content_seam_call(
            getattr(media_service, "list_media_items", None),
            mode="local",
            page=1,
            results_per_page=_HOME_CONTENT_FETCH_LIMIT,
            include_keywords=False,
        )

        if self.is_mounted and (not self.is_attached or self.app.screen is not self):
            return None
        merged = _home_content_records(notes_result, conversations_result, media_result)
        resume_kind, resume_id, resume_title, resume_updated_at = (
            _home_content_resume_fields(merged)
        )
        return HomeContentSnapshot(
            console_ready=console_ready,
            model_check_failed=check_failed,
            conversation_count=_home_response_total(conversations_result),
            note_count=(
                note_count_result if isinstance(note_count_result, int) else None
            ),
            media_count=_home_response_total(media_result),
            resume_kind=resume_kind,
            resume_id=resume_id,
            resume_title=resume_title,
            resume_updated_at=resume_updated_at,
            content_recent_items=_home_content_recent_items(
                merged,
                exclude_id=(
                    f"{_HOME_CONTENT_ID_PREFIXES[resume_kind]}{resume_id}"
                    if resume_kind and resume_id
                    else ""
                ),
            ),
        )

    async def _home_content_seam_call(self, callable_obj: Any, **kwargs: Any) -> Any:
        """Invoke one scope-service seam safely for the content snapshot.

        Degrades to ``None`` on any failure (missing seam, policy denial,
        backend unavailable). SQLite ``:memory:`` connections are
        thread-local -- only the thread that created ChaChaNotes has the
        migrated schema -- so the in-memory case runs inline on this (UI)
        thread while file-backed DBs keep the off-thread call (same guard
        as ``_refresh_home_chatbook_artifact_snapshot`` and Library's
        ``_study_count_or_none``).
        """
        # Never cancel an issued native read. Once it has retired, hidden Home
        # needs no further queries; the next visit starts its ordinary refresh.
        if self.is_mounted and (not self.is_attached or self.app.screen is not self):
            return None
        if not callable(callable_obj):
            return None
        chachanotes_db = getattr(self.app_instance, "chachanotes_db", None)
        try:
            if getattr(chachanotes_db, "is_memory_db", False):
                result = callable_obj(**kwargs)
                if inspect.isawaitable(result):
                    return await result
                return result

            from tldw_chatbook.Media.media_reading_scope_service import (
                MediaReadingScopeService,
            )
            from tldw_chatbook.Media.local_media_reading_service import (
                LocalMediaReadingService,
            )
            from tldw_chatbook.DB.Client_Media_DB_v2 import MediaDatabase

            scope_service = getattr(callable_obj, "__self__", None)
            method = getattr(callable_obj, "__func__", None)
            local_media = getattr(scope_service, "local_service", None)
            media_db = getattr(local_media, "media_db", None)
            owns_media = (
                type(scope_service) is MediaReadingScopeService
                and method is MediaReadingScopeService.list_media_items
                and kwargs.get("mode", "local") in (None, "local")
                and type(local_media) is LocalMediaReadingService
                and type(media_db) is MediaDatabase
                and not media_db.is_memory_db
            )

            def invoke_seam_in_worker() -> Any:
                db = media_db if owns_media else None
                try:
                    result = callable_obj(**kwargs)
                    if inspect.isawaitable(result):
                        return asyncio.run(
                            _await_home_seam_result(result)
                        )  # policy-exception: worker-thread loop
                    return result
                finally:
                    if type(db) is MediaDatabase and not db.is_memory_db:
                        db.close_connection()

            return await asyncio.to_thread(invoke_seam_in_worker)
        except Exception as exc:
            logger.debug(f"Home content snapshot seam call failed: {exc}")
            return None

    def _home_console_model_state(
        self, *, background_credentials: bool, allow_fresh_load: bool = True
    ) -> tuple[bool, bool]:
        """Return Console provider readiness from the freshest config.

        Reuses the exact readiness seams Console uses
        (``build_default_console_session_settings`` +
        ``build_console_settings_readiness``) over ``load_settings()``
        rather than the boot-time ``app_config`` snapshot -- the staleness
        bug just fixed for Console (task-177) must not be reintroduced on
        Home. An injected hermetic test config (no disk-load marker
        sections) is honored verbatim, same as Console's
        ``_provider_readiness_app_config``. TASK-33005.9: it reads the app's
        shared connection evidence as the Console does (memory only, no
        probe), so a refused test reads not ready here too.

        Args:
            background_credentials: Return cached credential readiness without
                waiting during compose. The content-snapshot thread passes
                False so its completion publishes resolved readiness.
            allow_fresh_load: When True (the async content-snapshot path),
                refresh from ``load_settings()`` for freshness. When False
                (TASK-31805's synchronous compose path for the "Model:"
                badge), skip the disk read and resolve readiness from the
                in-memory ``app_config`` only, so first paint is honest and
                cheap without a per-compose ``load_settings()`` disk hit.

        Returns:
            (new chats can start and send, the Model word reads "Not ready":
            a failed connection check, or a first reply that never started).
        """
        app_config = getattr(self.app_instance, "app_config", {}) or {}
        config: Mapping[str, object] = (
            app_config if isinstance(app_config, Mapping) else {}
        )
        if allow_fresh_load and all(
            section in config for section in _HOME_LIVE_CONFIG_MARKER_SECTIONS
        ):
            try:
                fresh = load_settings()
            except Exception:
                logger.debug(
                    "Home readiness refresh via load_settings() failed; using snapshot"
                )
                fresh = None
            if isinstance(fresh, Mapping) and fresh:
                config = fresh
        try:
            settings = build_default_console_session_settings(config)
            readiness = build_console_settings_readiness(
                settings,
                app_config=config,
                background_credentials=background_credentials,
                connection_evidence=shared_connection_evidence(lambda: self.app),
            )
        except Exception as exc:
            logger.debug(f"Home Console readiness check failed: {exc}")
            return False, False
        failed = readiness.blocker in _HOME_NOT_READY_BLOCKERS
        return bool(readiness.accepts_new_chats), failed

    def _build_dashboard_input(self) -> HomeDashboardInput:
        test_override = getattr(self.app_instance, "_home_dashboard_test_input", None)
        if test_override is not None:
            return test_override

        providers = getattr(self.app_instance, "providers_models", {}) or {}
        runtime_identity = RuntimeIdentity.from_state(
            self.app_instance.runtime_policy.state
        )
        has_recent_work = self.app_instance.screen_state_store.has_snapshots(
            runtime_identity
        )
        dashboard_input = (
            self.app_instance.home_active_work_adapter.build_dashboard_input(
                providers_models=providers,
                has_recent_work=has_recent_work,
            )
        )
        # TASK-31805: the "Model: Ready" badge -- and every model-readiness
        # -derived control (the "Set up Console model" next action, the
        # runtime/system summaries) -- must report what an actual send would
        # do, not the mere presence of a provider catalog. The adapter can
        # only see ``providers_models`` (non-empty on any fresh profile, key
        # or no key), so it necessarily reported ``bool(providers_models)``;
        # override it here with the SAME send-path readiness Console enforces
        # (``get_provider_readiness`` via ``build_console_settings_readiness``).
        # Compute it synchronously from the in-memory config so first paint is
        # honest and flicker-free (no false "Ready" flash on a no-key profile);
        # the async content snapshot below refreshes it from freshly-loaded
        # config, keeping the badge in lockstep with ``console_ready``.
        model_ready, check_failed = self._home_console_model_state(
            background_credentials=True, allow_fresh_load=False
        )
        dashboard_input = replace(
            dashboard_input, model_ready=model_ready, model_check_failed=check_failed
        )
        manager = getattr(self.app_instance, "acp_runtime_process_manager", None)
        snapshot = getattr(manager, "snapshot", None)
        if callable(snapshot):
            raw_snapshot = snapshot()
            if isinstance(raw_snapshot, dict):
                dashboard_input = replace(
                    dashboard_input,
                    acp_ready=str(raw_snapshot.get("status") or "") == "running",
                )
        content_snapshot = self._home_content_snapshot
        if content_snapshot is not None:
            # T190: fold in fresh-config readiness + real content counts and
            # the most-recent resume candidate (see the snapshot worker).
            dashboard_input = apply_home_content_snapshot(
                dashboard_input, content_snapshot
            )
            # TASK-31805: the snapshot's ``console_ready`` is the fresh-config
            # authority for send-path readiness; keep the "Model:" badge in
            # lockstep with it so a credential added/removed since boot is
            # reflected once the snapshot lands.
            dashboard_input = replace(
                dashboard_input, model_ready=dashboard_input.console_ready
            )
        return dashboard_input

    def compose_content(self) -> ComposeResult:
        """Compose the Home triage route: header, rail, focus canvas."""
        dashboard_input = self._build_dashboard_input()
        triage = build_home_triage_state(
            dashboard_input,
            selected_row_id=self._home_selected_row_id,
        )
        # Keep the legacy dashboard object as the defensive fallback for
        # control dispatch (count-only canvases with no selection have
        # their controls in both); the scoped canvas controls
        # (``_current_canvas_controls``) are what the user actually sees
        # and presses, and are tried first in ``_activate_home_control``.
        self._current_dashboard = summarize_home_dashboard(dashboard_input)
        self._current_dashboard_input = dashboard_input
        self._current_canvas_controls = triage.canvas.actions
        self._current_canvas_next_action = triage.canvas.next_action
        self._home_selected_row_id = triage.selected_row_id
        # Seed the live-work signature at compose so the first auto-refresh
        # tick doesn't mistake the mount-time state for a change.
        self._home_live_active_work_signature = (
            self._home_live_active_work_signature_read()
        )

        yield Static(
            triage.header_line,
            id="home-header-line",
            classes="destination-status-row",
        )
        triage_grid = Horizontal(
            id="home-triage-grid", classes="ds-panel destination-workbench"
        )
        triage_grid.add_class("h-fill")
        triage_grid.styles.min_height = 12
        with triage_grid:
            rail = HomeRail(
                triage,
                self._home_rail_preferences(),
                id="home-rail",
                classes="destination-workbench-pane",
            )
            rail.add_class("h-full")
            yield rail
            with Container(id="home-main-region"):
                canvas = HomeCanvas(
                    triage.canvas,
                    action_button_factory=self._home_action_button,
                    id="home-canvas",
                    classes="destination-workbench-pane",
                )
                # `#home-main-region` carries the 13fr share beside `#home-rail`
                # (3fr); drop `w-13fr` (`!important`) from the inner canvas so
                # `_home.tcss` sizes `#home-canvas` and `#home-kanban-widget`
                # cleanly in both horizontal and stacked layouts.
                canvas.remove_class("w-13fr")
                yield canvas
                from tldw_chatbook.Widgets.Home.home_kanban_widget import (
                    HomeKanbanColumnWidget,
                )

                yield HomeKanbanColumnWidget(
                    id="home-kanban-widget",
                    classes="destination-workbench-pane",
                )

    def _home_action_button(
        self, label: str, control_id: str, primary: bool = False
    ) -> HomeActionButton:
        """Build a canvas action button with the fallback-press wiring.

        Args:
            label: Visible button label.
            control_id: Button id (also the dispatch key for non-primary
                controls; see ``HOME_CONTROL_METHODS``).
            primary: Whether this control carries primary emphasis for the
                currently selected row (see ``HomeCanvasState.
                primary_control_id`` / ``_canvas_primary_control_id``).
        """
        classes = (
            "home-canvas-action console-action-primary"
            if primary
            else "home-canvas-action"
        )
        if control_id == HOME_PRIMARY_ACTION_ID:
            return HomeActionButton(
                label,
                id=HOME_PRIMARY_ACTION_ID,
                classes=classes,
                fallback_press=self._activate_home_primary_action,
            )
        return HomeActionButton(
            label,
            id=control_id,
            classes=classes,
            fallback_press=lambda control_id=control_id: self._activate_home_control(
                control_id
            ),
        )

    def _home_rail_preferences(self) -> HomeRailPreferences:
        """Read persisted Home rail section preferences, defensively.

        (C4) Same restart-persistence gap as Library's
        ``_library_rail_preferences``/``_load_library_search_history``:
        ``self.app_instance.app_config`` (from ``load_settings()``) can
        come back without a ``home`` section at all even when
        ``config.toml`` has persisted ``[home.rail_state]`` on disk -- so
        a freshly started app would otherwise always reopen every Home
        rail section at its hardcoded default instead of the user's
        last-chosen open/collapsed state. Falls back to a live
        ``get_cli_setting("home.rail_state")`` read of the CLI config file
        when ``app_config`` doesn't already carry a usable ``sections``
        dict; ``app_config`` wins whenever it does.
        """
        app_config = getattr(self.app_instance, "app_config", None)
        raw = None
        if isinstance(app_config, dict):
            home_config = app_config.get("home")
            if isinstance(home_config, dict):
                rail_state = home_config.get("rail_state")
                if isinstance(rail_state, dict):
                    raw = rail_state.get("sections")
        if not isinstance(raw, dict):
            try:
                # Dotted 1-arg form, same shape as Library's rail
                # preferences fallback: `get_cli_setting("home.rail_state")`
                # returns `config["home"]["rail_state"]` (the rail_state
                # sub-dict), not the "sections" dict directly.
                cli_rail_state = get_cli_setting("home.rail_state")
            except Exception:
                cli_rail_state = None
            if isinstance(cli_rail_state, dict):
                raw = cli_rail_state.get("sections")
        return coerce_home_rail_preferences(raw)

    def _set_home_rail_section(self, section_id: str, open_state: bool) -> None:
        """Persist one section preference and sync the rail body/header."""
        if section_id not in HOME_RAIL_SECTION_IDS:
            return
        from dataclasses import replace as dataclass_replace

        preferences = dataclass_replace(
            self._home_rail_preferences(), **{f"{section_id}_open": open_state}
        )
        serialized = serialize_home_rail_preferences(preferences)
        app_config = getattr(self.app_instance, "app_config", None)
        if isinstance(app_config, dict):
            home_config = app_config.get("home")
            if not isinstance(home_config, dict):
                home_config = {}
                app_config["home"] = home_config
            rail_state = home_config.get("rail_state")
            if not isinstance(rail_state, dict):
                rail_state = {}
                home_config["rail_state"] = rail_state
            if not isinstance(rail_state.get("sections"), dict):
                rail_state["sections"] = {}
            rail_state["sections"].update(serialized)
        self._save_home_rail_preferences(f"{section_id}_open", open_state)
        try:
            body = self.query_one(f"#home-rail-section-body-{section_id}")
            header = self.query_one(
                f"#home-rail-section-header-{section_id}", DestinationRailSectionHeader
            )
        except Exception:
            return
        body.styles.display = "block" if open_state else "none"
        header.sync_open(open_state)

    def _save_home_rail_preferences(self, key: str, value: bool) -> None:
        from ..pane_preferences import pane_preference_writer

        pane_preference_writer(self.app).submit(
            "home.rail_state.sections", key, value, save_setting_to_cli_config
        )

    def _home_kanban_preferences(self) -> "HomeKanbanPreferences":
        """Read persisted ``[home.kanban_widget].selection`` (Home C4 contract)."""
        from tldw_chatbook.Home.home_kanban_state import coerce_home_kanban_preferences
        try:
            app_config = self.app_instance.app_config
        except AttributeError:
            app_config = None
        raw = None
        if isinstance(app_config, Mapping):
            home_config = app_config.get("home")
            if isinstance(home_config, Mapping):
                kanban_widget = home_config.get("kanban_widget")
                if isinstance(kanban_widget, Mapping):
                    raw = kanban_widget.get("selection")
        if not isinstance(raw, Mapping):
            try:
                cli_kanban_widget = get_cli_setting("home.kanban_widget")
            except Exception:
                cli_kanban_widget = None
            if isinstance(cli_kanban_widget, Mapping):
                raw = cli_kanban_widget.get("selection")
        return coerce_home_kanban_preferences(raw)

    @work(exclusive=True, group="home-kanban-preferences", thread=True)
    def _save_home_kanban_preferences(self, serialized: dict[str, Any]) -> None:
        """Persist Home Kanban selection off-thread, then mirror and refresh."""
        try:
            saved = save_setting_to_cli_config(
                "home.kanban_widget", "selection", serialized
            )
        except Exception as exc:
            logger.warning(f"Failed to persist [home.kanban_widget].selection: {exc}")
            saved = False
        if saved is False:
            try:
                self.app.call_from_thread(
                    self.app_instance.notify,
                    "Could not save Home Kanban widget selection.",
                    severity="warning",
                )
            except Exception:
                pass
            return
        try:
            self.app.call_from_thread(
                self._on_home_kanban_preferences_saved, dict(serialized)
            )
        except Exception:
            pass

    def _on_home_kanban_preferences_saved(self, serialized: dict[str, Any]) -> None:
        """Mirror persisted Kanban selection into ``app_config`` and refresh."""
        try:
            app_config = self.app_instance.app_config
        except AttributeError:
            app_config = None
        if isinstance(app_config, dict):
            home_config = app_config.get("home")
            if not isinstance(home_config, dict):
                home_config = {}
                app_config["home"] = home_config
            kanban_widget = home_config.get("kanban_widget")
            if not isinstance(kanban_widget, dict):
                kanban_widget = {}
                home_config["kanban_widget"] = kanban_widget
            kanban_widget["selection"] = dict(serialized)
        if self.is_mounted:
            self._refresh_home_kanban_widget()

    def _get_home_kanban_catalog(self) -> Any | None:
        """Lazily resolve ``app_instance.kanban_board_catalog`` without eager import."""
        try:
            return self.app_instance.kanban_board_catalog
        except AttributeError:
            return None
        except Exception as exc:
            logger.debug(f"Home Kanban catalog resolution failed: {exc}")
            return None

    def _is_active_home_screen(self) -> bool:
        """Return True when HomeScreen is mounted, attached, and active on stack."""
        if not self.is_mounted or not self.is_attached:
            return False
        try:
            return self.app.screen is self
        except Exception:
            return False

    def _sync_home_kanban_widget_state(self, state: "HomeKanbanColumnState") -> None:
        """Sync ``#home-kanban-widget`` if this screen is mounted and active."""
        if not self._is_active_home_screen():
            return
        from tldw_chatbook.Widgets.Home.home_kanban_widget import (
            HomeKanbanColumnWidget,
        )

        try:
            self.query_one("#home-kanban-widget", HomeKanbanColumnWidget).sync_state(
                state
            )
        except Exception:
            pass

    @work(exclusive=True, group="home-kanban-widget")
    async def _refresh_home_kanban_widget(self) -> None:
        """Load the configured (or auto-defaulted) Kanban column off-thread.

        Runs ONLY on ``on_screen_resume`` and after picker saves (never on the
        3 s ``_home_auto_refresh_tick`` timer). Skips when
        ``_home_dashboard_test_input`` is set to preserve hermetic tests and
        layout-cost gates.
        """
        from tldw_chatbook.Home.home_kanban_state import HomeKanbanColumnState
        try:
            test_input = self.app_instance._home_dashboard_test_input
        except AttributeError:
            test_input = None
        if test_input is not None:
            return
        if self.is_mounted and not self._is_active_home_screen():
            return

        catalog = self._get_home_kanban_catalog()
        if catalog is None:
            self._sync_home_kanban_widget_state(
                HomeKanbanColumnState(
                    status="unconfigured",
                    message=_HOME_KANBAN_UNCONFIGURED_MESSAGE,
                )
            )
            return

        prefs = self._home_kanban_preferences()
        target_board: Any | None = None
        try:
            if prefs.board_key:
                resolve_fn = getattr(catalog, "resolve_board", None)
                if callable(resolve_fn):
                    target_board = await resolve_fn(
                        prefs.board_key, allow_lazy_local_skip=True
                    )
                else:
                    boards = await catalog.list_boards(allow_lazy_local_skip=True)
                    target_board = _match_kanban_board(boards, prefs.board_key)
            else:
                first_fn = getattr(catalog, "first_default_board", None)
                if callable(first_fn):
                    target_board = await first_fn(allow_lazy_local_skip=True)
                else:
                    boards = await catalog.list_boards(allow_lazy_local_skip=True)
                    target_board = boards[0] if boards else None
        except Exception as exc:
            logger.debug(f"Home Kanban board resolution failed: {exc}")
            self._sync_home_kanban_widget_state(
                HomeKanbanColumnState(
                    status="unavailable",
                    board_key=prefs.board_key,
                    column_name=prefs.column_name,
                    message="Kanban boards are currently unavailable.",
                )
            )
            return

        if not self._is_active_home_screen():
            return

        if target_board is None:
            if prefs.board_key:
                self._sync_home_kanban_widget_state(
                    HomeKanbanColumnState(
                        status="unavailable",
                        board_key=prefs.board_key,
                        column_name=prefs.column_name,
                        message=_HOME_KANBAN_BOARD_UNAVAILABLE_MESSAGE,
                    )
                )
            else:
                self._sync_home_kanban_widget_state(
                    HomeKanbanColumnState(
                        status="unconfigured",
                        message=_HOME_KANBAN_UNCONFIGURED_MESSAGE,
                    )
                )
            return

        try:
            state = await self._load_home_kanban_column_state(
                catalog, target_board, prefs
            )
        except Exception as exc:
            logger.debug(f"Home Kanban column load failed: {exc}")
            state = HomeKanbanColumnState(
                status="unavailable",
                board_key=str(getattr(target_board, "board_key", "") or ""),
                board_name=str(getattr(target_board, "name", "") or ""),
                source_kind=str(getattr(target_board, "source_kind", "") or ""),
                read_only=bool(getattr(target_board, "read_only", False)),
                column_name=prefs.column_name,
                message=_HOME_KANBAN_BOARD_UNAVAILABLE_MESSAGE,
            )

        self._sync_home_kanban_widget_state(state)

    async def _load_home_kanban_column_state(
        self,
        catalog: Any,
        board_ref: Any,
        prefs: "HomeKanbanPreferences",
    ) -> "HomeKanbanColumnState":
        """Load one column preview (fast path when supported) or full snapshot."""
        from tldw_chatbook.Home.home_kanban_state import (
            HomeKanbanColumnState,
            pick_default_column_name,
        )
        board_key = str(getattr(board_ref, "board_key", "") or "")
        board_name = str(getattr(board_ref, "name", "") or board_key)
        source_kind = str(getattr(board_ref, "source_kind", "") or "")
        read_only = bool(getattr(board_ref, "read_only", False))

        adapter = None
        adapter_for = getattr(catalog, "adapter_for", None)
        if callable(adapter_for):
            try:
                adapter = adapter_for(board_ref)
            except Exception:
                adapter = None
        preview_fn = getattr(adapter, "load_column_preview", None)

        resolved_column = ""
        total_count = 0
        raw_cards: Sequence[Any] = ()
        used_fast_path = False

        if prefs.column_name and callable(preview_fn):
            preview_col, preview_total, preview_cards = await preview_fn(
                board_ref, prefs.column_name, limit=prefs.max_items
            )
            if preview_total > 0:
                resolved_column = str(preview_col or prefs.column_name)
                total_count = int(preview_total)
                raw_cards = tuple(preview_cards)
                used_fast_path = True

        if not used_fast_path:
            snapshot = await catalog.load_snapshot(board_ref)
            board_name = str(getattr(snapshot, "board_name", "") or board_name)
            statuses = tuple(getattr(snapshot, "statuses", ()) or ())
            if prefs.column_name:
                matched = _match_kanban_column(statuses, prefs.column_name)
                if matched is None:
                    return HomeKanbanColumnState(
                        status="unavailable",
                        board_key=board_key,
                        board_name=board_name,
                        source_kind=source_kind,
                        read_only=read_only,
                        column_name=prefs.column_name,
                        message=_HOME_KANBAN_COLUMN_UNAVAILABLE_MESSAGE,
                    )
                resolved_column = matched
            else:
                resolved_column = pick_default_column_name(statuses)
                if not resolved_column:
                    return HomeKanbanColumnState(
                        status="empty",
                        board_key=board_key,
                        board_name=board_name,
                        source_kind=source_kind,
                        read_only=read_only,
                        column_name="",
                        total_count=0,
                        cards=(),
                        message="This board has no columns yet.",
                    )
            columns_map = getattr(snapshot, "columns", None) or {}
            column_cards = tuple(columns_map.get(resolved_column, ()) or ())
            total_count = len(column_cards)
            raw_cards = column_cards[: prefs.max_items]

        summaries = tuple(_card_view_to_home_summary(card) for card in raw_cards)
        return HomeKanbanColumnState(
            status="ready" if summaries else "empty",
            board_key=board_key,
            board_name=board_name,
            source_kind=source_kind,
            read_only=read_only,
            column_name=resolved_column,
            total_count=total_count,
            cards=summaries,
        )

    def on_home_kanban_card_selected(
        self, event: "HomeKanbanCardSelected"
    ) -> None:
        event.stop()
        self.post_message(
            NavigateToScreen(
                TAB_KANBAN,
                screen_context={
                    KANBAN_NAV_CONTEXT_BOARD_KEY: event.board_key,
                    KANBAN_NAV_CONTEXT_COLUMN: event.column_name,
                    KANBAN_NAV_CONTEXT_CARD_ID: event.card_id,
                },
            )
        )

    def on_home_kanban_open_board_requested(
        self, event: "HomeKanbanOpenBoardRequested"
    ) -> None:
        event.stop()
        screen_context: dict[str, Any] = {}
        if event.board_key:
            screen_context[KANBAN_NAV_CONTEXT_BOARD_KEY] = event.board_key
        if event.column_name:
            screen_context[KANBAN_NAV_CONTEXT_COLUMN] = event.column_name
        self.post_message(
            NavigateToScreen(TAB_KANBAN, screen_context=screen_context)
        )

    def on_home_kanban_configure_requested(
        self, event: "HomeKanbanConfigureRequested"
    ) -> None:
        event.stop()
        self._open_home_kanban_picker()

    @work(exclusive=True, group="home-kanban-picker")
    async def _open_home_kanban_picker(self) -> None:
        """Load available boards off-thread and open ``HomeKanbanPickerModal``."""
        from tldw_chatbook.Widgets.Home.home_kanban_widget import (
            HomeKanbanBoardOption,
            HomeKanbanPickerModal,
        )
        catalog = self._get_home_kanban_catalog()
        boards: list[Any] = []
        if catalog is not None:
            try:
                boards = await catalog.list_boards(allow_lazy_local_skip=True)
            except Exception as exc:
                logger.debug(f"Home Kanban picker board listing failed: {exc}")
                boards = []
        if not self._is_active_home_screen():
            return

        boards_by_key = {
            str(getattr(board, "board_key", "")): board
            for board in boards
            if getattr(board, "board_key", "")
        }
        options = tuple(
            HomeKanbanBoardOption(
                board_key=str(getattr(board, "board_key", "")),
                label=_format_home_kanban_board_option_label(board),
            )
            for board in boards
            if getattr(board, "board_key", "")
        )

        async def _load_columns(board_key: str) -> tuple[str, ...]:
            if catalog is None:
                return ()
            board_ref = boards_by_key.get(board_key)
            if board_ref is None:
                resolve_fn = getattr(catalog, "resolve_board", None)
                if callable(resolve_fn):
                    board_ref = await resolve_fn(
                        board_key, allow_lazy_local_skip=True
                    )
            if board_ref is None:
                return ()
            snapshot = await catalog.load_snapshot(board_ref)
            return tuple(getattr(snapshot, "statuses", ()) or ())

        modal = HomeKanbanPickerModal(
            boards=options,
            current=self._home_kanban_preferences(),
            load_columns=_load_columns,
        )
        self.app.push_screen(modal, callback=self._on_home_kanban_picker_dismissed)

    def _on_home_kanban_picker_dismissed(
        self, result: "HomeKanbanPreferences | None"
    ) -> None:
        if result is None:
            return
        from tldw_chatbook.Home.home_kanban_state import (
            serialize_home_kanban_preferences,
        )

        serialized = serialize_home_kanban_preferences(result)
        self._save_home_kanban_preferences(serialized)

    def _sync_home_triage(self) -> None:
        """Rebuild triage state and refresh rail + canvas in place."""
        dashboard_input = self._build_dashboard_input()
        triage = build_home_triage_state(
            dashboard_input,
            selected_row_id=self._home_selected_row_id,
        )
        self._current_dashboard = summarize_home_dashboard(dashboard_input)
        self._current_dashboard_input = dashboard_input
        self._current_canvas_controls = triage.canvas.actions
        self._current_canvas_next_action = triage.canvas.next_action
        self._home_selected_row_id = triage.selected_row_id
        try:
            self.query_one("#home-rail", HomeRail).sync_state(
                triage, self._home_rail_preferences()
            )
            self.query_one("#home-canvas", HomeCanvas).sync_state(triage.canvas)
            # layout=False: `#home-header-line` is a pinned row (fixed height
            # and min-height in css/features/_home.tcss, width filled by its
            # parent), so the refresh cannot move any box -- proven with a
            # geometry-equivalence A/B in Tests/UI/test_timer_path_layout_
            # cost.py (TASK-34991). The 3 s auto-refresh tick lands here on
            # every adapter recompute, so the default would be ~0.3 whole-
            # screen reflows per idle second on Home.
            self.query_one("#home-header-line", Static).update(
                triage.header_line, layout=False
            )
        except Exception:
            pass

    def _selected_home_item(self, dashboard_input: HomeDashboardInput):
        return choose_home_selected_item(dashboard_input)

    @on(Button.Pressed)
    def handle_home_button(self, event: Button.Pressed) -> None:
        button_id = event.button.id
        if not button_id:
            return

        if button_id.startswith(HOME_RAIL_ROW_PREFIX):
            event.stop()
            row_id = str(getattr(event.button, "row_id", "") or "")
            if row_id:
                self._home_selected_row_id = row_id
                self._sync_home_triage()
            return

        if button_id.startswith(f"{RAIL_SECTION_TOGGLE_PREFIX}home-"):
            event.stop()
            section_id = button_id.removeprefix(f"{RAIL_SECTION_TOGGLE_PREFIX}home-")
            currently_open = bool(
                getattr(self._home_rail_preferences(), f"{section_id}_open", True)
            )
            self._set_home_rail_section(section_id, not currently_open)
            return

        if button_id == HOME_PRIMARY_ACTION_ID:
            self._activate_home_primary_action()
            return

        self._activate_home_control(button_id)

    def _activate_home_primary_action(self) -> None:
        # TASK-2760: dispatch from the canvas's own ``next_action`` -- the
        # SAME HomeAction whose label the pressed button displays. The
        # unsuppressed ``_current_dashboard.next_action`` disagrees with it
        # exactly when the H3 suppression fires for the selected item, and
        # navigating from that one sent the user to a route the button never
        # named (e.g. "Start a conversation" opening Library). The dashboard
        # action is only a defensive fallback (canvas state is always set by
        # compose/sync before a press can land).
        action = self._current_canvas_next_action
        if action is None:
            dashboard = self._current_dashboard
            if dashboard is None:
                return
            action = dashboard.next_action
        self.post_message(
            NavigateToScreen(
                action.target_route,
                screen_context=_home_primary_action_context(
                    action, self._current_dashboard_input
                ),
            )
        )

    def _activate_home_control(self, button_id: str) -> None:
        # T190: the idle-canvas controls are screen-level navigations
        # (mirroring the model-setup recovery card's routing), not
        # app-instance runtime hooks -- dispatch them before the generic
        # HOME_CONTROL_METHODS lookup would misreport them as unconnected.
        if button_id == HOME_START_CONVERSATION_CONTROL_ID:
            self.post_message(NavigateToScreen(TAB_CHAT))
            return
        if button_id == HOME_RESUME_LATEST_CONTROL_ID:
            self._activate_home_resume_latest()
            return
        if button_id == HOME_OPEN_ITEM_CONTROL_ID:
            self._activate_home_open_item()
            return
        dashboard = self._current_dashboard
        if dashboard is None:
            return
        # T152: resolve from the SELECTION-SCOPED canvas controls first --
        # the set the user actually sees and presses, whose target_id
        # reflects the SELECTED item (e.g. home-retry pointed at the
        # selected failed item, not just the first failed item in the
        # list). Fall back to the unscoped dashboard controls only when
        # the pressed control isn't there (defensive: count-only fallback
        # canvases with no selection have their controls in both sets).
        control = next(
            (
                item
                for item in self._current_canvas_controls
                if item.control_id == button_id
            ),
            None,
        )
        if control is None:
            control = next(
                (item for item in dashboard.controls if item.control_id == button_id),
                None,
            )
        if control is None:
            return

        method_name = HOME_CONTROL_METHODS.get(control.control_id)
        method = getattr(self.app_instance, method_name, None) if method_name else None
        if callable(method):
            kwargs = {}
            if control.target_id is not None:
                kwargs["target_id"] = control.target_id
            if control.control_id in HOME_CONTROL_METHODS_WITH_TARGET_ROUTE:
                kwargs["target_route"] = control.target_route
            if kwargs:
                method(**kwargs)
            else:
                method()
        else:
            self.app_instance.notify(
                f"{control.label} is not connected yet.",
                severity="warning",
            )

    def _activate_home_resume_latest(self) -> None:
        """Route the resume-latest control to its one-click destination.

        Notes deep-link into the Library notes editor via the existing
        ``LIBRARY_NAV_CONTEXT_NOTE_ID`` navigation-context contract; media
        into the Library item view via the open-source pair; conversations
        into Console carrying the resume-local-conversation nav-context id.
        The Console consumes that exact target through ordered navigation
        on its first mount and on return to a reused screen.
        """
        control = next(
            (
                item
                for item in self._current_canvas_controls
                if item.control_id == HOME_RESUME_LATEST_CONTROL_ID
            ),
            None,
        )
        if control is None or not control.target_id:
            return
        self._open_content_item(control.target_id)

    def _activate_home_open_item(self) -> None:
        """Route the selected content row's Open control (same dispatch)."""
        control = next(
            (
                item
                for item in self._current_canvas_controls
                if item.control_id == HOME_OPEN_ITEM_CONTROL_ID
            ),
            None,
        )
        if control is None or not control.target_id:
            return
        self._open_content_item(control.target_id)

    def _open_content_item(self, target_id: str) -> None:
        """Deep-link a prefixed content item id to its surface.

        Conversations land in Console on that conversation; notes in the
        Library notes editor; media in the Library item view. Unknown
        prefixes are a silent no-op (defensive: dispatch only ever builds
        content ids via ``_home_content_recent_items``).
        """
        kind = content_item_kind(target_id)
        if kind == HOME_RESUME_KIND_CONVERSATION:
            self.post_message(
                NavigateToScreen(
                    TAB_CHAT,
                    {
                        CONSOLE_NAV_CONTEXT_RESUME_LOCAL_CONVERSATION_ID: (
                            target_id.removeprefix(LOCAL_CONVERSATION_ITEM_ID_PREFIX)
                        )
                    },
                )
            )
        elif kind == HOME_RESUME_KIND_NOTE:
            self.post_message(
                NavigateToScreen(
                    TAB_LIBRARY,
                    {
                        LIBRARY_NAV_CONTEXT_NOTE_ID: target_id.removeprefix(
                            LOCAL_NOTE_ITEM_ID_PREFIX
                        )
                    },
                )
            )
        elif kind == HOME_RESUME_KIND_MEDIA:
            self.post_message(
                NavigateToScreen(
                    TAB_LIBRARY,
                    {
                        LIBRARY_NAV_CONTEXT_OPEN_SOURCE_TYPE: "media",
                        LIBRARY_NAV_CONTEXT_OPEN_SOURCE_ID: (
                            target_id.removeprefix(LOCAL_MEDIA_ITEM_ID_PREFIX)
                        ),
                    },
                )
            )
