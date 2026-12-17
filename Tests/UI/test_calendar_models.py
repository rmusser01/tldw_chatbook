"""Unit and Pilot tests for pure Calendar view-models and presentational widgets."""

from __future__ import annotations

import ast
from datetime import date
from pathlib import Path

import pytest
from textual.app import ComposeResult
from textual.widgets import Button, Checkbox, Input, Static

from Tests.Calendar.fixtures.pr3019_responses import (
    CALENDAR_RESPONSE,
    CALENDAR_VIEW_RESPONSE,
)
from Tests.UI.consolidated_css import CSS_DIR, ConsolidatedCSSApp
from tldw_chatbook.Constants import (
    LIBRARY_NAV_CONTEXT_CONVERSATION_ID,
    LIBRARY_NAV_CONTEXT_MODE,
    LIBRARY_NAV_CONTEXT_NOTE_ID,
    LIBRARY_NAV_CONTEXT_OPEN_SOURCE_ID,
    LIBRARY_NAV_CONTEXT_OPEN_SOURCE_TYPE,
    SCHEDULES_NAV_CONTEXT_TASK_ID,
    TAB_LIBRARY,
    TAB_SCHEDULES,
)
from tldw_chatbook.UI.Calendar.calendar_models import (
    CalendarFilterState,
    CalendarSnapshot,
    build_week_buckets,
    filter_calendar_items,
    group_items_by_day,
    is_item_editable,
    is_occurrence_edit_locked,
    resolve_internal_link_target,
)
from tldw_chatbook.UI.Calendar.calendar_widgets import (
    CalendarAgendaView,
    CalendarFilterRail,
    CalendarItemInspector,
    CalendarOwnershipBadge,
    CalendarWeekView,
    FilterChanged,
    ItemActionRequested,
    ItemSelected,
    NewCalendarRequested,
)
from tldw_chatbook.tldw_api.calendar_schemas import (
    CalendarAnnotationResponse,
    CalendarLinkResponse,
    CalendarResponse,
    CalendarViewItemResponse,
    CalendarViewLinkResponse,
    CalendarViewResponse,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_item(**overrides) -> CalendarViewItemResponse:
    base = {
        "id": "calendar_item:101",
        "title": "Sample Event",
        "kind": "event",
        "source_owner": "tldw",
        "start_at": "2026-12-08T17:00:00+00:00",
        "end_at": "2026-12-08T18:00:00+00:00",
        "due_at": None,
        "calendar_id": 1,
        "calendar_item_id": 101,
        "description": "Details",
        "location": "Room 1",
        "all_day": False,
        "status": "confirmed",
        "local_tags": [],
        "read_only_reason": None,
        "recurrence_id": None,
        "occurrence_index": None,
        "link": None,
        "links": [],
        "metadata": {},
    }
    base.update(overrides)
    return CalendarViewItemResponse.model_validate(base)


def test_calendar_models_has_zero_textual_imports():
    models_path = REPO_ROOT / "tldw_chatbook/UI/Calendar/calendar_models.py"
    tree = ast.parse(models_path.read_text(encoding="utf-8"))
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    assert not any(
        mod == "textual" or mod.startswith("textual.") for mod in imported
    ), f"calendar_models.py must not import textual: {imported}"


def test_filter_and_ownership_predicates():
    view = CalendarViewResponse.model_validate(CALENDAR_VIEW_RESPONSE)
    local_item, provider_item, scheduled_item = view.items

    assert is_item_editable(local_item) is True
    assert is_occurrence_edit_locked(local_item) is True  # occurrence_index == 0
    assert is_item_editable(provider_item) is False
    assert is_item_editable(scheduled_item) is False

    only_provider = filter_calendar_items(
        view.items,
        CalendarFilterState(show_local=False, show_provider=True, show_scheduled=False),
    )
    assert [i.id for i in only_provider] == [provider_item.id]

    by_query = filter_calendar_items(view.items, CalendarFilterState(query="dentist"))
    assert [i.id for i in by_query] == [provider_item.id]


def test_filter_calendar_items_handles_calendar_ids_kinds_and_tags():
    cal1_event = _make_item(
        id="e1",
        calendar_id=1,
        kind="event",
        title="Planning",
        description="Quarterly roadmap",
        location="HQ North",
        local_tags=["Sprint", "Q4"],
    )
    cal2_todo = _make_item(
        id="t2",
        calendar_id=2,
        kind="todo",
        title="Submit Expense",
        start_at=None,
        end_at=None,
        due_at="2026-12-09T18:00:00+00:00",
        local_tags=["finance"],
    )
    scheduled = _make_item(
        id="s1",
        calendar_id=None,
        calendar_item_id=None,
        kind="event",
        source_owner="linked_projection",
        read_only_reason="linked_projection",
        title="Nightly Backup",
    )
    items = [cal1_event, cal2_todo, scheduled]

    assert [i.id for i in filter_calendar_items(items, CalendarFilterState(calendar_ids={1}))] == [
        "e1",
        "s1",
    ]
    assert [i.id for i in filter_calendar_items(items, CalendarFilterState(calendar_ids=set()))] == [
        "s1"
    ]
    assert [
        i.id for i in filter_calendar_items(items, CalendarFilterState(show_events=False))
    ] == ["t2"]
    assert [
        i.id for i in filter_calendar_items(items, CalendarFilterState(show_todos=False))
    ] == ["e1", "s1"]
    assert [
        i.id for i in filter_calendar_items(items, CalendarFilterState(query="FINANCE"))
    ] == ["t2"]
    assert [
        i.id for i in filter_calendar_items(items, CalendarFilterState(query="hq north"))
    ] == ["e1"]
    assert [
        i.id for i in filter_calendar_items(items, CalendarFilterState(query="ROADMAP"))
    ] == ["e1"]


def test_group_items_by_day_respects_all_day_civil_dates_and_converts_timed_items():
    all_day_date_only = _make_item(
        id="all-day-date",
        title="Holiday",
        all_day=True,
        start_at="2026-12-08",
        end_at="2026-12-09",
    )
    all_day_utc_midnight = _make_item(
        id="all-day-ts",
        title="Conference Day",
        all_day=True,
        start_at="2026-12-08T00:00:00+00:00",
        end_at="2026-12-09T00:00:00+00:00",
    )
    timed_early_utc = _make_item(
        id="timed-early",
        title="Late LA Call",
        all_day=False,
        start_at="2026-12-08T03:00:00+00:00",
        end_at="2026-12-08T04:00:00+00:00",
    )
    due_only_todo = _make_item(
        id="todo-due",
        title="Pay Invoice",
        kind="todo",
        all_day=False,
        start_at=None,
        end_at=None,
        due_at="2026-12-09T02:00:00+00:00",
    )
    items = [timed_early_utc, all_day_date_only, all_day_utc_midnight, due_only_todo]

    la_groups = dict(group_items_by_day(items, "America/Los_Angeles"))
    # Timed 03:00 UTC on Dec 8 -> 19:00 PST on Dec 7
    assert [i.id for i in la_groups[date(2026, 12, 7)]] == ["timed-early"]
    # All-day civil dates stay on Dec 8 without timezone shift; todo 02:00 UTC Dec 9 -> Dec 8 PST
    assert {i.id for i in la_groups[date(2026, 12, 8)]} == {
        "all-day-date",
        "all-day-ts",
        "todo-due",
    }

    utc_groups = dict(group_items_by_day(items, "UTC"))
    assert {i.id for i in utc_groups[date(2026, 12, 8)]} == {
        "all-day-date",
        "all-day-ts",
        "timed-early",
    }
    assert [i.id for i in utc_groups[date(2026, 12, 9)]] == ["todo-due"]


def test_week_bucketing_produces_seven_ordered_days():
    view = CalendarViewResponse.model_validate(CALENDAR_VIEW_RESPONSE)
    buckets = build_week_buckets(date(2026, 12, 7), view.items, "UTC")
    assert len(buckets) == 7
    assert buckets[0][0] == date(2026, 12, 7)
    assert buckets[6][0] == date(2026, 12, 13)
    tue_ids = [i.id for i in buckets[1][1]]
    assert "calendar_item:10:occurrence:0:2026-12-08T17:00:00+00:00" in tue_ids


def test_internal_link_resolution_whitelists_safe_targets_only():
    view = CalendarViewResponse.model_validate(CALENDAR_VIEW_RESPONSE)
    local_item, _, scheduled_item = view.items

    assert resolve_internal_link_target(scheduled_item) == (
        TAB_SCHEDULES,
        {SCHEDULES_NAV_CONTEXT_TASK_ID: "rem-1"},
    )
    assert resolve_internal_link_target(local_item, local_item.links[0]) == (
        TAB_LIBRARY,
        {LIBRARY_NAV_CONTEXT_MODE: "notes", LIBRARY_NAV_CONTEXT_NOTE_ID: "note-42"},
    )
    unsafe = CalendarLinkResponse(
        id=9,
        calendar_item_id=10,
        target_type="external_url",
        target_id="javascript:alert(1)",
        label="Bad",
        url="javascript:alert(1)",
        metadata={},
        created_at="2026-12-01T00:00:00Z",
        updated_at="2026-12-01T00:00:00Z",
    )
    assert resolve_internal_link_target(local_item, unsafe) is None


def test_internal_link_resolution_covers_all_whitelisted_targets_and_rejects_schemes():
    item = _make_item()

    media_link = CalendarViewLinkResponse(
        target_type="media", target_id="media-77", label="Paper", url=None
    )
    conv_link = CalendarViewLinkResponse(
        target_type="conversation", target_id="conv-9", label="Chat", url=None
    )
    assert resolve_internal_link_target(item, media_link) == (
        TAB_LIBRARY,
        {
            LIBRARY_NAV_CONTEXT_OPEN_SOURCE_TYPE: "media",
            LIBRARY_NAV_CONTEXT_OPEN_SOURCE_ID: "media-77",
        },
    )
    assert resolve_internal_link_target(item, conv_link) == (
        TAB_LIBRARY,
        {LIBRARY_NAV_CONTEXT_CONVERSATION_ID: "conv-9"},
    )

    for bad_link in (
        CalendarViewLinkResponse(
            target_type="note",
            target_id="note-1",
            url="https://evil.example.com/phish",
        ),
        CalendarViewLinkResponse(
            target_type="note",
            target_id="note-1",
            url="//evil.example.com/phish",
        ),
        CalendarViewLinkResponse(
            target_type="note",
            target_id="javascript:alert(1)",
            url=None,
        ),
        CalendarViewLinkResponse(
            target_type="note",
            target_id="   ",
            url=None,
        ),
        CalendarViewLinkResponse(
            target_type="http",
            target_id="https://example.com",
            url="https://example.com",
        ),
    ):
        assert resolve_internal_link_target(item, bad_link) is None


def test_calendar_snapshot_holds_view_state():
    cal = CalendarResponse.model_validate(CALENDAR_RESPONSE)
    view = CalendarViewResponse.model_validate(CALENDAR_VIEW_RESPONSE)
    snapshot = CalendarSnapshot(
        source_mode="local",
        view_mode="agenda",
        window_start=date(2026, 12, 7),
        window_end=date(2026, 12, 14),
        timezone="UTC",
        calendars=[cal],
        items=view.items,
        partial=view.partial,
        warnings=view.warnings,
        capabilities=[],
    )
    assert snapshot.source_mode == "local"
    assert snapshot.view_mode == "agenda"
    assert snapshot.route_disabled is False
    assert snapshot.error_message is None
    assert len(snapshot.items) == 3


class _CalendarWidgetTestApp(ConsolidatedCSSApp):
    CSS_PATH = [
        str(CSS_DIR / "tldw_cli_modular.tcss"),
        str(CSS_DIR / "screen_feature_calendar.tcss"),
    ]

    def __init__(self, builder) -> None:
        super().__init__()
        self._builder = builder
        self.events: list[object] = []

    def compose(self) -> ComposeResult:
        yield from self._builder()

    def on_filter_changed(self, event: FilterChanged) -> None:
        self.events.append(event)

    def on_new_calendar_requested(self, event: NewCalendarRequested) -> None:
        self.events.append(event)

    def on_item_selected(self, event: ItemSelected) -> None:
        self.events.append(event)

    def on_item_action_requested(self, event: ItemActionRequested) -> None:
        self.events.append(event)


@pytest.mark.asyncio
async def test_calendar_widgets_render_rich_markup_as_literal_text_without_errors():
    evil_cal = CalendarResponse.model_validate(
        {**CALENDAR_RESPONSE, "name": "[/red][bold]Evil Cal[/bold]"}
    )
    evil_item = _make_item(
        id="calendar_item:666",
        title="[/red][link=https://evil.example]Click[/link]",
        description="[bold magenta]Injected[/]",
        location="[yellow]Room [X][/yellow]",
        local_tags=["[tag]"],
    )
    evil_ann = CalendarAnnotationResponse(
        id=1,
        calendar_item_id=666,
        author_user_id=1,
        body="[/green][b]Annotation[/b]",
        tags=["[/blue]"],
        created_at="2026-12-01T00:00:00Z",
        updated_at="2026-12-01T00:00:00Z",
    )

    def build():
        yield CalendarOwnershipBadge("tldw", id="badge-local")
        yield CalendarOwnershipBadge("provider", read_only_reason="provider", id="badge-provider")
        yield CalendarOwnershipBadge(
            "linked_projection", read_only_reason="linked_projection", id="badge-sched"
        )
        yield CalendarFilterRail([evil_cal])
        yield CalendarAgendaView([evil_item], timezone="UTC", selected_item_id=evil_item.id)
        yield CalendarWeekView(
            week_start=date(2026, 12, 7),
            items=[evil_item],
            timezone="UTC",
            selected_item_id=evil_item.id,
        )
        yield CalendarItemInspector(evil_item, annotations=[evil_ann], timezone="UTC")

    app = _CalendarWidgetTestApp(build)
    async with app.run_test(size=(160, 48)) as pilot:
        await pilot.pause()

        badge_local = app.query_one("#badge-local", CalendarOwnershipBadge)
        badge_provider = app.query_one("#badge-provider", CalendarOwnershipBadge)
        badge_sched = app.query_one("#badge-sched", CalendarOwnershipBadge)
        assert badge_local.has_class("calendar-badge-local")
        assert badge_provider.has_class("calendar-badge-provider")
        assert badge_sched.has_class("calendar-badge-scheduled")

        cal_cb = app.query_one(f"#calendar-filter-cal-{evil_cal.id}", Checkbox)
        assert "[/red][bold]Evil Cal[/bold]" in str(cal_cb.label)

        title_static = app.query_one("#calendar-inspector-title", Static)
        assert "[/red][link=https://evil.example]Click[/link]" in str(title_static.content)


@pytest.mark.asyncio
async def test_calendar_filter_rail_emits_filter_changed_and_new_calendar_requested():
    cal = CalendarResponse.model_validate(CALENDAR_RESPONSE)

    app = _CalendarWidgetTestApp(lambda: [CalendarFilterRail([cal])])
    async with app.run_test(size=(80, 32)) as pilot:
        await pilot.pause()
        rail = app.query_one(CalendarFilterRail)

        await pilot.click("#calendar-filter-source-provider")
        await pilot.pause()
        query_input = rail.query_one("#calendar-filter-query", Input)
        query_input.value = "standup"
        await pilot.pause()
        await pilot.click("#calendar-new-calendar-btn")
        await pilot.pause()

        filter_events = [e for e in app.events if isinstance(e, FilterChanged)]
        new_cal_events = [e for e in app.events if isinstance(e, NewCalendarRequested)]
        assert filter_events
        assert filter_events[-1].filter_state.show_provider is False
        assert filter_events[-1].filter_state.query == "standup"
        assert len(new_cal_events) == 1


@pytest.mark.asyncio
async def test_calendar_agenda_and_week_view_selection_and_navigation():
    view = CalendarViewResponse.model_validate(CALENDAR_VIEW_RESPONSE)

    def build():
        yield CalendarAgendaView(view.items, timezone="UTC")
        yield CalendarWeekView(week_start=date(2026, 12, 7), items=view.items, timezone="UTC")

    app = _CalendarWidgetTestApp(build)
    async with app.run_test(size=(180, 40)) as pilot:
        await pilot.pause()
        agenda = app.query_one(CalendarAgendaView)
        week = app.query_one(CalendarWeekView)

        assert len(week.query(".calendar-week-column")) == 7
        col0 = app.query_one("#calendar-week-col-0")
        assert col0.styles.min_width is not None
        assert int(col0.styles.min_width.value) == 22

        # Agenda move_selection emits ItemSelected
        first_agenda = agenda.selected_item
        assert first_agenda is not None
        moved = agenda.move_selection(1)
        await pilot.pause()
        assert moved is not None
        assert moved.id != first_agenda.id

        # Week h/l active day column + j/k item selection
        assert week.active_day_index == 0
        week.move_day_column(1)  # Tuesday 2026-12-08 has 2 items in fixture
        await pilot.pause()
        assert week.active_day_index == 1
        tue_first = week.selected_item
        assert tue_first is not None
        tue_second = week.move_selection(1)
        await pilot.pause()
        assert tue_second is not None
        assert tue_second.id != tue_first.id

        selected_events = [e for e in app.events if isinstance(e, ItemSelected)]
        assert any(e.item_id == tue_second.id for e in selected_events)

        # Clicking an agenda row selects it and emits ItemSelected
        app.events.clear()
        await pilot.click("#calendar-agenda-row-2")
        await pilot.pause()
        click_events = [e for e in app.events if isinstance(e, ItemSelected)]
        assert len(click_events) == 1
        assert click_events[0].item_id == agenda.selected_item_id

        # Clicking an empty week column activates that day and emits ItemSelected(None, None)
        app.events.clear()
        await pilot.click("#calendar-week-col-0")
        await pilot.pause()
        assert week.active_day_index == 0
        assert week.selected_item is None
        col_click_events = [e for e in app.events if isinstance(e, ItemSelected)]
        assert len(col_click_events) == 1
        assert col_click_events[0].item_id is None


@pytest.mark.asyncio
async def test_calendar_item_inspector_enforces_ownership_action_buttons():
    view = CalendarViewResponse.model_validate(CALENDAR_VIEW_RESPONSE)
    local_item, provider_item, scheduled_item = view.items

    app = _CalendarWidgetTestApp(lambda: [CalendarItemInspector(local_item, timezone="UTC")])
    async with app.run_test(size=(80, 40)) as pilot:
        await pilot.pause()
        inspector = app.query_one(CalendarItemInspector)

        # Local recurring occurrence: Edit & Delete enabled, occurrence notice visible, safe note link enables Open Linked
        assert inspector.query_one("#calendar-action-edit", Button).disabled is False
        assert inspector.query_one("#calendar-action-delete", Button).disabled is False
        assert inspector.query_one("#calendar-action-copy", Button).disabled is False
        assert inspector.query_one("#calendar-action-tags", Button).disabled is False
        assert inspector.query_one("#calendar-action-open-linked", Button).disabled is False
        assert inspector.query_one("#calendar-inspector-occurrence-note", Static) is not None

        # Provider item: Edit & Delete disabled, Copy & Tags enabled
        inspector.update_item(provider_item, timezone="UTC")
        await pilot.pause()
        assert inspector.query_one("#calendar-action-edit", Button).disabled is True
        assert inspector.query_one("#calendar-action-delete", Button).disabled is True
        assert inspector.query_one("#calendar-action-copy", Button).disabled is False
        assert inspector.query_one("#calendar-action-tags", Button).disabled is False
        assert inspector.query_one("#calendar-action-open-linked", Button).disabled is True

        copy_btn = inspector.query_one("#calendar-action-copy", Button)
        copy_btn.scroll_visible(animate=False)
        await pilot.pause()
        await pilot.click("#calendar-action-copy")
        await pilot.pause()

        # Linked scheduled projection: mutations disabled, Open Linked enabled
        inspector.update_item(scheduled_item, timezone="UTC")
        await pilot.pause()
        assert inspector.query_one("#calendar-action-edit", Button).disabled is True
        assert inspector.query_one("#calendar-action-copy", Button).disabled is True
        assert inspector.query_one("#calendar-action-tags", Button).disabled is True
        assert inspector.query_one("#calendar-action-open-linked", Button).disabled is False

        open_btn = inspector.query_one("#calendar-action-open-linked", Button)
        open_btn.scroll_visible(animate=False)
        await pilot.pause()
        await pilot.click("#calendar-action-open-linked")
        await pilot.pause()

        actions = [
            (e.action, e.item_id) for e in app.events if isinstance(e, ItemActionRequested)
        ]
        assert ("copy_item", provider_item.id) in actions
        assert ("open_linked", scheduled_item.id) in actions
