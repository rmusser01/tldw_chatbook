"""App-free host service for the Home destination (ADR-250 / ADR-385 Rule 5 Step 1).

Owns Home triage snapshot projection, row selection, rail section preferences,
content-record merging, primary-action navigation context, content-item deep-link
resolution, and control dispatch with zero Textual imports and zero ``App``
references so both Textual ``HomeScreen`` and external Ratatui clients share one
authoritative implementation.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any

from tldw_chatbook.Constants import (
    CONSOLE_NAV_CONTEXT_RESUME_LOCAL_CONVERSATION_ID,
    LIBRARY_NAV_CONTEXT_INGEST,
    LIBRARY_NAV_CONTEXT_NOTE_ID,
    LIBRARY_NAV_CONTEXT_OPEN_SOURCE_ID,
    LIBRARY_NAV_CONTEXT_OPEN_SOURCE_TYPE,
    MEDIA_BROWSE_SUBVIEW_READ_IT_LATER,
    MEDIA_NAV_CONTEXT_BROWSE_SUBVIEW,
    TAB_CHAT,
    TAB_LIBRARY,
    TAB_WATCHLISTS_COLLECTIONS,
    WATCHLISTS_NAV_CONTEXT_SECTION,
    WATCHLISTS_SECTION_NOTIFICATIONS,
    WATCHLISTS_SECTION_RUNS,
)
from tldw_chatbook.Home.dashboard_state import (
    APPROVAL_RUN_STATUS,
    HOME_OPEN_ITEM_CONTROL_ID,
    HOME_RESUME_KIND_CONVERSATION,
    HOME_RESUME_KIND_MEDIA,
    HOME_RESUME_KIND_NOTE,
    HOME_RESUME_LATEST_CONTROL_ID,
    HOME_START_CONVERSATION_CONTROL_ID,
    LOCAL_CONVERSATION_ITEM_ID_PREFIX,
    LOCAL_MEDIA_ITEM_ID_PREFIX,
    LOCAL_NOTE_ITEM_ID_PREFIX,
    HomeControl,
    HomeDashboard,
    HomeDashboardInput,
    HomeTriageState,
    build_home_triage_state,
    categorize_run_status,
    content_item_kind,
    summarize_home_dashboard,
)
from tldw_chatbook.Home.home_rail_state import (
    HOME_RAIL_SECTION_IDS,
    HomeRailPreferences,
    coerce_home_rail_preferences,
    serialize_home_rail_preferences,
)
from tldw_chatbook.state.settings_config_models import SettingsCategoryId

#: Max raw characters kept on a Home resume-candidate title before markup escaping.
HOME_RESUME_TITLE_MAX_CHARS = 40

#: Mapping from Home canvas control ids to host runtime hook names.
HOME_CONTROL_METHODS: dict[str, str] = {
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

#: Control ids whose runtime hooks accept a ``target_route`` keyword argument.
HOME_CONTROL_METHODS_WITH_TARGET_ROUTE: frozenset[str] = frozenset(
    {
        "home-open-details",
        "home-open-in-console",
        "home-open-chatbook-details",
        "home-open-chatbook-in-console",
    }
)


@dataclass(frozen=True, slots=True)
class HomeNavigationIntent:
    """App-free navigation target produced by a Home primary action or content control."""

    target_route: str
    screen_context: dict[str, Any]


@dataclass(frozen=True, slots=True)
class HomeControlResult:
    """Outcome of activating a Home canvas control or primary action."""

    accepted: bool
    navigation: HomeNavigationIntent | None = None
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class HomeViewSnapshot:
    """Immutable host-side snapshot of the Home destination state."""

    revision: int
    dashboard_input: HomeDashboardInput
    dashboard: HomeDashboard
    triage: HomeTriageState
    rail_preferences: HomeRailPreferences
    pending_approvals: int
    active_work_count: int


def home_runtime_status_label(state: HomeDashboardInput) -> str:
    """Render the concise runtime source badge for Home."""
    source = str(state.runtime_source or "local").strip().lower()
    if source != "server":
        return "Local"
    server_label = str(state.server_label or "").strip()
    return f"Server: {server_label}" if server_label else "Server"


def home_primary_action_context(
    action: object,
    dashboard_input: HomeDashboardInput | None = None,
) -> dict[str, object]:
    """Build the route navigation context for a Home primary action."""
    action_id = getattr(action, "action_id", None)
    if action_id == "fix_model_setup":
        return {"category": SettingsCategoryId.PROVIDERS_MODELS.value}
    if action_id == "import_sources":
        return {LIBRARY_NAV_CONTEXT_INGEST: True}
    if action_id == "resume_last_conversation":
        resume_id = str(getattr(dashboard_input, "resume_id", "") or "")
        if resume_id:
            return {CONSOLE_NAV_CONTEXT_RESUME_LOCAL_CONVERSATION_ID: resume_id}
    if action_id == "review_read_later":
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


def home_response_total(result: Any) -> int | None:
    """Extract an authoritative non-negative total count from a scope-service list response."""
    if not isinstance(result, Mapping):
        return None
    pagination = result.get("pagination")
    candidates: list[Any] = []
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


def home_record_timestamp(record: Mapping[str, Any] | None) -> datetime:
    """Parse a record's freshest timestamp for newest-wins ordering."""
    fallback = datetime.min.replace(tzinfo=timezone.utc)
    if not isinstance(record, Mapping):
        return fallback
    for key in ("last_modified", "updated_at", "created_at"):
        raw = record.get(key)
        if raw in (None, ""):
            continue
        if isinstance(raw, datetime):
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


def home_content_records(
    notes_result: Any,
    conversations_result: Any,
    media_result: Any,
) -> list[tuple[str, Mapping[str, Any]]]:
    """Merge notes, conversations, and media responses newest-first."""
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
    merged.sort(key=lambda pair: home_record_timestamp(pair[1]), reverse=True)
    return merged


def home_content_resume_fields(
    merged: list[tuple[str, Mapping[str, Any]]],
    *,
    max_title_chars: int = HOME_RESUME_TITLE_MAX_CHARS,
) -> tuple[str, str, str, str]:
    """Return ``(resume_kind, resume_id, raw_truncated_title, updated_at)`` of the top item."""
    if not merged:
        return "", "", "", ""
    kind, record = merged[0]
    title = " ".join(str(record.get("title") or "").split())
    if len(title) > max_title_chars:
        title = title[: max_title_chars - 1].rstrip() + "…"
    return (
        kind,
        str(record.get("id")),
        title,
        home_record_timestamp(record).isoformat(),
    )


def resolve_home_content_item_navigation(target_id: str) -> HomeNavigationIntent | None:
    """Resolve a prefixed local content item id into its destination route + context."""
    kind = content_item_kind(target_id)
    if kind == HOME_RESUME_KIND_CONVERSATION:
        return HomeNavigationIntent(
            target_route=TAB_CHAT,
            screen_context={
                CONSOLE_NAV_CONTEXT_RESUME_LOCAL_CONVERSATION_ID: (
                    target_id.removeprefix(LOCAL_CONVERSATION_ITEM_ID_PREFIX)
                )
            },
        )
    if kind == HOME_RESUME_KIND_NOTE:
        return HomeNavigationIntent(
            target_route=TAB_LIBRARY,
            screen_context={
                LIBRARY_NAV_CONTEXT_NOTE_ID: target_id.removeprefix(
                    LOCAL_NOTE_ITEM_ID_PREFIX
                )
            },
        )
    if kind == HOME_RESUME_KIND_MEDIA:
        return HomeNavigationIntent(
            target_route=TAB_LIBRARY,
            screen_context={
                LIBRARY_NAV_CONTEXT_OPEN_SOURCE_TYPE: "media",
                LIBRARY_NAV_CONTEXT_OPEN_SOURCE_ID: (
                    target_id.removeprefix(LOCAL_MEDIA_ITEM_ID_PREFIX)
                ),
            },
        )
    return None


class HomeViewService:
    """App-free host service for the Home triage destination (ADR-385 Rule 5 Step 1)."""

    def __init__(
        self,
        *,
        read_dashboard_input: Callable[[], HomeDashboardInput] | None = None,
        read_rail_preferences: Callable[[], Mapping[str, Any] | None] | None = None,
        save_rail_preference: Callable[[str, bool], None] | None = None,
        dispatch_control: Callable[[HomeControl], tuple[bool, str | None]] | None = None,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self._read_dashboard_input = read_dashboard_input
        self._read_rail_preferences = read_rail_preferences
        self._save_rail_preference = save_rail_preference
        self._dispatch_control = dispatch_control
        self._now_fn = now_fn or (lambda: datetime.now(timezone.utc))

        self._dashboard_input: HomeDashboardInput = (
            read_dashboard_input()
            if read_dashboard_input is not None
            else HomeDashboardInput()
        )
        raw_prefs = (
            read_rail_preferences() if read_rail_preferences is not None else None
        )
        self._rail_preferences: HomeRailPreferences = coerce_home_rail_preferences(
            dict(raw_prefs) if isinstance(raw_prefs, Mapping) else raw_prefs
        )
        self._selected_row_id: str | None = None
        self._revision: int = 1
        self._last_snapshot: HomeViewSnapshot | None = None
        self._rebuild_snapshot()

    @property
    def revision(self) -> int:
        return self._revision

    @property
    def selected_row_id(self) -> str:
        snap = self._last_snapshot
        return snap.triage.selected_row_id if snap is not None else ""

    @property
    def rail_preferences(self) -> HomeRailPreferences:
        return self._rail_preferences

    def _rebuild_snapshot(self) -> HomeViewSnapshot:
        triage = build_home_triage_state(
            self._dashboard_input,
            selected_row_id=self._selected_row_id,
            now=self._now_fn(),
        )
        dashboard = summarize_home_dashboard(self._dashboard_input)
        self._selected_row_id = triage.selected_row_id or None
        pending_approvals = max(
            0,
            int(self._dashboard_input.pending_approval_count or 0),
            sum(
                1
                for item in self._dashboard_input.active_work_items
                if categorize_run_status(item.status) == APPROVAL_RUN_STATUS
            ),
        )
        snap = HomeViewSnapshot(
            revision=self._revision,
            dashboard_input=self._dashboard_input,
            dashboard=dashboard,
            triage=triage,
            rail_preferences=self._rail_preferences,
            pending_approvals=pending_approvals,
            active_work_count=len(self._dashboard_input.active_work_items),
        )
        self._last_snapshot = snap
        return snap

    def snapshot(self) -> HomeViewSnapshot:
        """Return the current immutable :class:`HomeViewSnapshot`."""
        if self._last_snapshot is None:
            return self._rebuild_snapshot()
        return self._last_snapshot

    def refresh(
        self, dashboard_input: HomeDashboardInput | None = None
    ) -> HomeViewSnapshot:
        """Refresh Home dashboard input from the injected reader (or an explicit value)."""
        if dashboard_input is not None:
            self._dashboard_input = dashboard_input
        elif self._read_dashboard_input is not None:
            self._dashboard_input = self._read_dashboard_input()
        self._revision += 1
        return self._rebuild_snapshot()

    def select_row(self, row_id: str) -> tuple[bool, HomeViewSnapshot, str | None]:
        """Select a rail row by ``row_id`` if present in the current triage sections."""
        snap = self.snapshot()
        known_ids = {
            row.row_id for section in snap.triage.sections for row in section.rows
        }
        if row_id not in known_ids:
            return False, snap, "unknown_row_id"
        if self._selected_row_id != row_id:
            self._selected_row_id = row_id
            self._revision += 1
            return True, self._rebuild_snapshot(), None
        return True, snap, None

    def set_rail_section(
        self,
        section_id: str,
        open_state: bool,
        *,
        persist: bool = True,
    ) -> tuple[bool, HomeViewSnapshot, bool, str | None]:
        """Set one Home rail section's open/collapsed preference."""
        if section_id not in HOME_RAIL_SECTION_IDS:
            return False, self.snapshot(), False, "invalid_section_id"
        if type(open_state) is not bool:
            return False, self.snapshot(), False, "invalid_open_state"
        persisted = False
        if persist and self._save_rail_preference is not None:
            self._save_rail_preference(f"{section_id}_open", open_state)
            persisted = True
        self._rail_preferences = replace(
            self._rail_preferences, **{f"{section_id}_open": open_state}
        )
        self._revision += 1
        return True, self._rebuild_snapshot(), persisted, None

    def toggle_rail_section(
        self,
        section_id: str,
        *,
        persist: bool = True,
    ) -> tuple[bool, HomeViewSnapshot, bool, str | None]:
        """Toggle one Home rail section's open/collapsed preference."""
        if section_id not in HOME_RAIL_SECTION_IDS:
            return False, self.snapshot(), False, "invalid_section_id"
        current = bool(getattr(self._rail_preferences, f"{section_id}_open", True))
        return self.set_rail_section(section_id, not current, persist=persist)

    def activate_primary_action(self) -> HomeControlResult:
        """Resolve the currently displayed canvas primary action into a navigation intent."""
        snap = self.snapshot()
        action = snap.triage.canvas.next_action or snap.dashboard.next_action
        if action is None:
            return HomeControlResult(accepted=False, reason="no_primary_action")
        return HomeControlResult(
            accepted=True,
            navigation=HomeNavigationIntent(
                target_route=action.target_route,
                screen_context=home_primary_action_context(
                    action, snap.dashboard_input
                ),
            ),
        )

    def activate_control(self, control_id: str) -> HomeControlResult:
        """Resolve or dispatch a Home canvas control id."""
        snap = self.snapshot()
        if control_id == HOME_START_CONVERSATION_CONTROL_ID:
            return HomeControlResult(
                accepted=True,
                navigation=HomeNavigationIntent(target_route=TAB_CHAT, screen_context={}),
            )
        control = next(
            (item for item in snap.triage.canvas.actions if item.control_id == control_id),
            None,
        )
        if control is None:
            control = next(
                (item for item in snap.dashboard.controls if item.control_id == control_id),
                None,
            )
        if control is None:
            return HomeControlResult(accepted=False, reason="unknown_control_id")

        if control_id in {HOME_RESUME_LATEST_CONTROL_ID, HOME_OPEN_ITEM_CONTROL_ID}:
            if not control.target_id:
                return HomeControlResult(accepted=False, reason="missing_target_id")
            nav = resolve_home_content_item_navigation(control.target_id)
            if nav is None:
                return HomeControlResult(accepted=False, reason="unsupported_content_target")
            return HomeControlResult(accepted=True, navigation=nav)

        if self._dispatch_control is not None:
            ok, reason = self._dispatch_control(control)
            return HomeControlResult(accepted=bool(ok), reason=reason)
        return HomeControlResult(accepted=False, reason="control_not_connected")

    def serialized_rail_preferences(self) -> dict[str, bool]:
        """Return the canonical dict representation of rail section preferences."""
        return serialize_home_rail_preferences(self._rail_preferences)
