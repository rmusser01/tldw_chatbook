"""End-to-end Textual Pilot tests for Calendar Month/Day/Free-busy views & occurrence exceptions."""

from __future__ import annotations

import ast
from datetime import date
import json
from pathlib import Path

import httpx
import pytest
from textual.app import App
from textual.widgets import Button, Checkbox, Input, Static

from Tests.Calendar.fixtures.pr3019_responses import CALENDAR_RESPONSE
from Tests.UI.consolidated_css import CSS_DIR, ConsolidatedCSSApp
from tldw_chatbook.Calendar_Interop import (
    CalendarScopeService,
    LocalCalendarService,
    ServerCalendarService,
)
from tldw_chatbook.UI.Calendar.calendar_modals import (
    CalendarItemModal,
    CalendarOccurrenceScopeModal,
)
from tldw_chatbook.UI.Calendar.calendar_screen import CalendarScreen
from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog
from tldw_chatbook.tldw_api.calendar_schemas import (
    CalendarItemCreateRequest,
    CalendarRecurrenceRequest,
)
from tldw_chatbook.tldw_api.client import TLDWAPIClient

pytestmark = pytest.mark.bootstrap_profile

_ANCHOR_DATE = date(2026, 12, 8)  # Tuesday


class _ExtendedCalendarTestApp(App):
    def __init__(
        self,
        scope_service: CalendarScopeService,
        *,
        initial_date: date = _ANCHOR_DATE,
    ) -> None:
        super().__init__()
        self.calendar_scope_service = scope_service
        self.initial_date = initial_date

    def on_mount(self) -> None:
        self.push_screen(
            CalendarScreen(
                scope_service=self.calendar_scope_service,
                initial_date=self.initial_date,
            )
        )


class _StyledExtendedCalendarTestApp(ConsolidatedCSSApp):
    CSS_PATH = [
        str(CSS_DIR / "tldw_cli_modular.tcss"),
        str(CSS_DIR / "screen_feature_calendar.tcss"),
    ]

    def __init__(
        self,
        scope_service: CalendarScopeService,
        *,
        initial_date: date = _ANCHOR_DATE,
    ) -> None:
        super().__init__()
        self.calendar_scope_service = scope_service
        self.initial_date = initial_date

    def on_mount(self) -> None:
        self.push_screen(
            CalendarScreen(
                scope_service=self.calendar_scope_service,
                initial_date=self.initial_date,
            )
        )


def _make_server_client(handler) -> TLDWAPIClient:
    transport = httpx.MockTransport(handler)
    client = TLDWAPIClient(base_url="https://server.example.test", token="tok")
    client._client = httpx.AsyncClient(
        base_url="https://server.example.test",
        transport=transport,
        headers={"X-API-KEY": "tok"},
    )
    return client


async def _wait_for_screen_type(app: App, pilot, screen_cls: type, steps: int = 60):
    for _ in range(steps):
        if isinstance(app.screen, screen_cls) and app.screen.is_mounted:
            await pilot.pause()
            return app.screen
        await pilot.pause(0.02)
    raise AssertionError(
        f"Expected {screen_cls.__name__}, got {type(app.screen).__name__}"
    )


async def _wait_for_condition(pilot, predicate, description: str, steps: int = 80) -> None:
    for _ in range(steps):
        if predicate():
            return
        await pilot.pause(0.02)
    raise AssertionError(f"Timed out waiting for: {description}")


async def _submit_modal(pilot, modal) -> None:
    btn = modal.query_one(f"#{modal._save_button_id}", Button)
    if btn.has_class("-active"):
        await pilot.pause(0.25)
    btn.scroll_visible(animate=False)
    await pilot.pause()
    await pilot.click(f"#{modal._save_button_id}")


@pytest.mark.asyncio
async def test_calendar_extended_views_navigation_and_drill_down(tmp_path):
    local = LocalCalendarService(db_path=tmp_path / "ext_nav.db")
    try:
        cal = await local.ensure_default_calendar(timezone="UTC")
        await local.create_item(
            CalendarItemCreateRequest(
                calendar_id=cal.id,
                kind="event",
                title="All Day Summit",
                start_at="2026-12-09",
                end_at="2026-12-10",
                all_day=True,
                timezone="UTC",
            )
        )
        await local.create_item(
            CalendarItemCreateRequest(
                calendar_id=cal.id,
                kind="event",
                title="Morning Planning",
                start_at="2026-12-09T09:00:00+00:00",
                end_at="2026-12-09T10:00:00+00:00",
                timezone="UTC",
            )
        )
        await local.create_item(
            CalendarItemCreateRequest(
                calendar_id=cal.id,
                kind="event",
                title="Late Night Deploy",
                start_at="2026-12-09T21:00:00+00:00",
                end_at="2026-12-09T22:00:00+00:00",
                timezone="UTC",
            )
        )
        scope = CalendarScopeService(
            local_service=local,
            server_service=None,
            active_source_provider=lambda: "local",
        )
        app = _ExtendedCalendarTestApp(scope, initial_date=_ANCHOR_DATE)
        async with app.run_test(size=(130, 40)) as pilot:
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, CalendarScreen)
            screen._timezone = "UTC"
            screen.refresh_calendar()
            await _wait_for_condition(
                pilot,
                lambda: any(i.title == "Morning Planning" for i in screen._visible_items),
                "initial agenda items loaded",
            )

            # 1 -> 4 (Month)
            await pilot.press("4")
            await _wait_for_condition(
                pilot,
                lambda: screen.view_mode == "month"
                and len(screen.query(".calendar-month-cell")) >= 28,
                "month view mounted and rendered",
            )
            assert screen.check_action("drill_into_day", ()) is True
            assert screen.check_action("next_day_column", ()) is True
            assert screen._anchor_date == date(2026, 12, 8)

            # Move focused day forward with 'l' -> 2026-12-09
            await pilot.press("l")
            await pilot.pause()
            assert screen._anchor_date == date(2026, 12, 9)
            day_list_items = screen.query("#calendar-month-day-list .calendar-month-day-item")
            assert len(day_list_items) == 3

            # Press Enter in Month view -> drills into Day (5) on focused date 2026-12-09
            await pilot.press("enter")
            await _wait_for_condition(
                pilot,
                lambda: screen.view_mode == "day"
                and len(screen.query(".calendar-day-item")) >= 2,
                "drilled into day view for 2026-12-09",
            )
            assert screen._anchor_date == date(2026, 12, 9)
            assert len(screen.query("#calendar-day-all-day")) == 1
            assert len(screen.query(".calendar-day-free-gap")) >= 1

            # '[' / ']' shifts Day view by +-1 day
            await pilot.press("]")
            await pilot.pause()
            assert screen._anchor_date == date(2026, 12, 10)
            await pilot.press("[")
            await pilot.pause()
            assert screen._anchor_date == date(2026, 12, 9)

            # 6 -> Free-busy view
            await pilot.press("6")
            await _wait_for_condition(
                pilot,
                lambda: screen.view_mode == "free_busy"
                and len(screen.query(".calendar-freebusy-day")) == 7,
                "free-busy view mounted with 7 day cards",
            )
            busy_widgets = list(screen.query(".calendar-freebusy-busy"))
            assert len(busy_widgets) >= 2
            assert any("[Out of hours]" in str(w.content) for w in busy_widgets)
            assert len(screen.query(".calendar-freebusy-free")) >= 7

            # 'l' / 'h' moves focused day column in Free-busy; '[' / ']' shifts +-7d
            anchor_before = screen._anchor_date
            await pilot.press("]")
            await pilot.pause()
            assert (screen._anchor_date - anchor_before).days == 7
            await pilot.press("[")
            await pilot.pause()
            assert screen._anchor_date == anchor_before

            # 3 (Sync) -> 2 (Week) -> 1 (Agenda)
            await pilot.press("3")
            await pilot.pause()
            assert screen.view_mode == "sync"
            await pilot.press("2")
            await pilot.pause()
            assert screen.view_mode == "week"
            await pilot.press("1")
            await pilot.pause()
            assert screen.view_mode == "agenda"

            # Toolbar button clicks for Month, Day, Free-busy
            await pilot.click("#calendar-btn-month")
            await pilot.pause()
            assert screen.view_mode == "month"
            await pilot.click("#calendar-btn-day")
            await pilot.pause()
            assert screen.view_mode == "day"
            await pilot.click("#calendar-btn-free-busy")
            await pilot.pause()
            assert screen.view_mode == "free_busy"

            # State persistence accepts all 6 view modes
            saved = screen.save_state()
            assert saved["view_mode"] == "free_busy"
            screen.restore_state({"view_mode": "month", "anchor_date": "2026-12-15"})
            assert screen.view_mode == "month"
            assert screen._anchor_date == date(2026, 12, 15)
            screen.restore_state({"view_mode": "day"})
            assert screen.view_mode == "day"
    finally:
        local.close()


@pytest.mark.asyncio
async def test_calendar_enter_drill_down_does_not_hijack_controls_or_other_views(tmp_path):
    local = LocalCalendarService(db_path=tmp_path / "enter_guard.db")
    try:
        cal = await local.ensure_default_calendar(timezone="UTC")
        await local.create_item(
            CalendarItemCreateRequest(
                calendar_id=cal.id,
                kind="event",
                title="Guard Event",
                start_at="2026-12-08T10:00:00+00:00",
                end_at="2026-12-08T11:00:00+00:00",
                timezone="UTC",
            )
        )
        scope = CalendarScopeService(
            local_service=local,
            server_service=None,
            active_source_provider=lambda: "local",
        )
        app = _ExtendedCalendarTestApp(scope, initial_date=_ANCHOR_DATE)
        async with app.run_test(size=(130, 40)) as pilot:
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, CalendarScreen)
            await _wait_for_condition(
                pilot,
                lambda: len(screen._visible_items) == 1,
                "initial item loaded",
            )

            # In Agenda/Week/Day/Free-busy, drill_into_day is disabled
            for key, expected_mode in (
                ("1", "agenda"),
                ("2", "week"),
                ("5", "day"),
                ("6", "free_busy"),
            ):
                await pilot.press(key)
                await pilot.pause()
                assert screen.view_mode == expected_mode
                assert screen.check_action("drill_into_day", ()) is False
                await pilot.press("enter")
                await pilot.pause()
                assert screen.view_mode == expected_mode

            # Switch to Month view
            await pilot.press("4")
            await pilot.pause()
            assert screen.view_mode == "month"
            assert screen.check_action("drill_into_day", ()) is True

            # Focus Refresh button -> Enter must NOT hijack into Day view
            refresh_btn = screen.query_one("#calendar-btn-refresh", Button)
            screen.set_focus(refresh_btn)
            await pilot.pause()
            assert screen.check_action("drill_into_day", ()) is False
            await pilot.press("enter")
            await pilot.pause()
            assert screen.view_mode == "month"

            # Focus filter Input -> Enter must NOT hijack into Day view
            await pilot.press("/")
            await pilot.pause()
            assert isinstance(screen.focused, Input)
            assert screen.check_action("drill_into_day", ()) is False
            await pilot.press("enter")
            await pilot.pause()
            assert screen.view_mode == "month"

            # Focus a Checkbox in filter rail -> drill_into_day disabled
            cb = screen.query_one("#calendar-filter-kind-events", Checkbox)
            screen.set_focus(cb)
            await pilot.pause()
            assert screen.check_action("drill_into_day", ()) is False
    finally:
        local.close()


@pytest.mark.asyncio
async def test_calendar_local_recurring_occurrence_edit_scopes(tmp_path):
    local = LocalCalendarService(db_path=tmp_path / "recur_edit.db")
    try:
        cal = await local.ensure_default_calendar(timezone="UTC")
        await local.create_item(
            CalendarItemCreateRequest(
                calendar_id=cal.id,
                kind="event",
                title="Daily Standup",
                start_at="2026-12-08T09:00:00+00:00",
                end_at="2026-12-08T09:30:00+00:00",
                timezone="UTC",
                recurrence=CalendarRecurrenceRequest(
                    rrule="FREQ=DAILY;COUNT=4",
                    timezone="UTC",
                ),
            )
        )
        scope = CalendarScopeService(
            local_service=local,
            server_service=None,
            active_source_provider=lambda: "local",
        )
        app = _ExtendedCalendarTestApp(scope, initial_date=_ANCHOR_DATE)
        async with app.run_test(size=(130, 40)) as pilot:
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, CalendarScreen)
            screen._timezone = "UTC"
            screen.refresh_calendar()
            await _wait_for_condition(
                pilot,
                lambda: len(screen._visible_items) == 4,
                "4 daily recurring occurrences loaded",
            )

            # 1. Edit occurrence #2 (Dec 9) -> "single"
            occ2 = next(
                i for i in screen._visible_items if (i.start_at or "").startswith("2026-12-09")
            )
            screen._select_item(occ2.id, load_annotations=False)
            await pilot.pause()

            await pilot.press("e")
            scope_modal = await _wait_for_screen_type(
                app, pilot, CalendarOccurrenceScopeModal
            )
            await pilot.click("#calendar-scope-single")
            item_modal = await _wait_for_screen_type(app, pilot, CalendarItemModal)
            assert item_modal.query_one("#calendar-item-start", Input).disabled is False
            assert len(item_modal.query("#calendar-item-rrule")) == 0
            assert item_modal.query_one("#calendar-item-start", Input).value.startswith(
                "2026-12-09"
            )
            item_modal.query_one("#calendar-item-title", Input).value = "Standup Detached"
            item_modal.query_one("#calendar-item-start", Input).value = (
                "2026-12-09T11:00:00+00:00"
            )
            item_modal.query_one("#calendar-item-end", Input).value = (
                "2026-12-09T11:30:00+00:00"
            )
            await _submit_modal(pilot, item_modal)
            await _wait_for_screen_type(app, pilot, CalendarScreen)
            await _wait_for_condition(
                pilot,
                lambda: any(i.title == "Standup Detached" for i in screen._visible_items),
                "detached occurrence created and loaded",
            )
            assert len(screen._visible_items) == 4
            selected = screen._selected_item()
            assert selected is not None and selected.title == "Standup Detached"
            assert not any(
                i.title == "Daily Standup" and (i.start_at or "").startswith("2026-12-09")
                for i in screen._visible_items
            )

            # 2. Edit occurrence #3 (Dec 10) -> "following"
            occ3 = next(
                i for i in screen._visible_items if (i.start_at or "").startswith("2026-12-10")
            )
            screen._select_item(occ3.id, load_annotations=False)
            await pilot.pause()

            await pilot.press("e")
            await _wait_for_screen_type(app, pilot, CalendarOccurrenceScopeModal)
            await pilot.click("#calendar-scope-following")
            split_modal = await _wait_for_screen_type(app, pilot, CalendarItemModal)
            assert split_modal.query_one("#calendar-item-start", Input).disabled is False
            assert len(split_modal.query("#calendar-item-rrule")) == 1
            split_modal.query_one("#calendar-item-title", Input).value = "Standup Split"
            await _submit_modal(pilot, split_modal)
            await _wait_for_screen_type(app, pilot, CalendarScreen)
            await _wait_for_condition(
                pilot,
                lambda: sum(1 for i in screen._visible_items if i.title == "Standup Split") == 2,
                "split series occurrences Dec 10 and Dec 11 loaded",
            )
            assert any(
                i.title == "Daily Standup" and (i.start_at or "").startswith("2026-12-08")
                for i in screen._visible_items
            )
            assert any(i.title == "Standup Detached" for i in screen._visible_items)
            selected_after_split = screen._selected_item()
            assert (
                selected_after_split is not None
                and selected_after_split.title == "Standup Split"
            )

            # 3. Edit Dec 10 ("Standup Split") -> "series"
            await pilot.press("e")
            await _wait_for_screen_type(app, pilot, CalendarOccurrenceScopeModal)
            await pilot.click("#calendar-scope-series")
            series_modal = await _wait_for_screen_type(app, pilot, CalendarItemModal)
            assert series_modal.query_one("#calendar-item-start", Input).disabled is True
            series_modal.query_one("#calendar-item-title", Input).value = (
                "Standup Series Renamed"
            )
            await _submit_modal(pilot, series_modal)
            await _wait_for_screen_type(app, pilot, CalendarScreen)
            await _wait_for_condition(
                pilot,
                lambda: sum(
                    1 for i in screen._visible_items if i.title == "Standup Series Renamed"
                )
                == 2,
                "series title updated across split occurrences",
            )
    finally:
        local.close()


@pytest.mark.asyncio
async def test_calendar_local_recurring_occurrence_delete_scopes(tmp_path):
    local = LocalCalendarService(db_path=tmp_path / "recur_del.db")
    try:
        cal = await local.ensure_default_calendar(timezone="UTC")
        await local.create_item(
            CalendarItemCreateRequest(
                calendar_id=cal.id,
                kind="event",
                title="Recurring Sync",
                start_at="2026-12-08T14:00:00+00:00",
                end_at="2026-12-08T14:30:00+00:00",
                timezone="UTC",
                recurrence=CalendarRecurrenceRequest(
                    rrule="FREQ=DAILY;COUNT=3",
                    timezone="UTC",
                ),
            )
        )
        scope = CalendarScopeService(
            local_service=local,
            server_service=None,
            active_source_provider=lambda: "local",
        )
        app = _ExtendedCalendarTestApp(scope, initial_date=_ANCHOR_DATE)
        async with app.run_test(size=(130, 40)) as pilot:
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, CalendarScreen)
            screen._timezone = "UTC"
            screen.refresh_calendar()
            await _wait_for_condition(
                pilot,
                lambda: len(screen._visible_items) == 3,
                "3 recurring occurrences loaded",
            )

            # 1. Cancel single occurrence (Dec 9)
            occ2 = next(
                i for i in screen._visible_items if (i.start_at or "").startswith("2026-12-09")
            )
            screen._select_item(occ2.id, load_annotations=False)
            await pilot.pause()

            await pilot.press("d")
            await _wait_for_screen_type(app, pilot, CalendarOccurrenceScopeModal)
            await pilot.click("#calendar-scope-single")
            await _wait_for_screen_type(app, pilot, CalendarScreen)
            await _wait_for_condition(
                pilot,
                lambda: len(screen._visible_items) == 2,
                "single occurrence cancelled via EXDATE",
            )
            starts = [i.start_at or "" for i in screen._visible_items]
            assert any(s.startswith("2026-12-08") for s in starts)
            assert any(s.startswith("2026-12-10") for s in starts)
            assert not any(s.startswith("2026-12-09") for s in starts)

            # 2. Delete entire series
            await pilot.press("d")
            await _wait_for_screen_type(app, pilot, CalendarOccurrenceScopeModal)
            await pilot.click("#calendar-scope-series")
            await _wait_for_screen_type(app, pilot, CalendarScreen)
            await _wait_for_condition(
                pilot,
                lambda: len(screen._visible_items) == 0,
                "entire series deleted",
            )
    finally:
        local.close()


@pytest.mark.asyncio
async def test_calendar_server_mode_extended_views_and_capability_gating(tmp_path):
    patched_payloads: list[dict] = []
    deleted_ids: list[int] = []
    series_title = "Server Weekly Sync"
    series_deleted = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal series_title, series_deleted
        path = request.url.path
        if request.method == "GET" and path == "/api/v1/calendar/calendars":
            return httpx.Response(200, json={"items": [CALENDAR_RESPONSE], "total": 1})
        if request.method == "GET" and path in {
            "/api/v1/calendar/views/agenda",
            "/api/v1/calendar/views/week",
        }:
            items = (
                []
                if series_deleted
                else [
                    {
                        "id": "item:42:1",
                        "calendar_item_id": 42,
                        "calendar_id": 1,
                        "kind": "event",
                        "source_owner": "tldw",
                        "provider_owned": False,
                        "read_only_reason": None,
                        "title": series_title,
                        "description": "Weekly server meeting",
                        "location": "Room 4",
                        "start_at": "2026-12-08T10:00:00+00:00",
                        "end_at": "2026-12-08T11:00:00+00:00",
                        "due_at": None,
                        "all_day": False,
                        "status": "confirmed",
                        "occurrence_index": 1,
                        "local_tags": [],
                        "metadata": {
                            "timezone": "UTC",
                            "item_start_at": "2026-12-01T10:00:00+00:00",
                        },
                        "links": [],
                        "link": None,
                    }
                ]
            )
            return httpx.Response(
                200,
                json={
                    "start_at": "2026-12-01T00:00:00+00:00",
                    "end_at": "2027-01-04T00:00:00+00:00",
                    "items": items,
                    "partial": False,
                    "warnings": [],
                },
            )
        if request.method == "PATCH" and path == "/api/v1/calendar/items/42":
            body = json.loads(request.read().decode("utf-8"))
            patched_payloads.append(body)
            if "title" in body:
                series_title = body["title"]
            return httpx.Response(
                200,
                json={
                    "id": 42,
                    "calendar_id": 1,
                    "kind": "event",
                    "title": series_title,
                    "description": "Weekly server meeting",
                    "location": "Room 4",
                    "start_at": "2026-12-01T10:00:00+00:00",
                    "end_at": "2026-12-01T11:00:00+00:00",
                    "due_at": None,
                    "timezone": "UTC",
                    "all_day": False,
                    "status": "confirmed",
                    "source_owner": "tldw",
                    "provider_owned": False,
                    "local_tags": [],
                    "metadata": {},
                    "created_at": "2026-12-01T00:00:00+00:00",
                    "updated_at": "2026-12-08T00:00:00+00:00",
                },
            )
        if request.method == "DELETE" and path == "/api/v1/calendar/items/42":
            deleted_ids.append(42)
            series_deleted = True
            return httpx.Response(200, json={"deleted": True, "item_id": 42})
        return httpx.Response(404, json={"detail": "Not Found"})

    client = _make_server_client(handler)
    local = LocalCalendarService(db_path=tmp_path / "srv_cap.db")
    try:
        server = ServerCalendarService(client=client)
        scope = CalendarScopeService(
            local_service=local,
            server_service=server,
            active_source_provider=lambda: "server",
        )
        app = _ExtendedCalendarTestApp(scope, initial_date=_ANCHOR_DATE)
        async with app.run_test(size=(130, 40)) as pilot:
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, CalendarScreen)
            screen._timezone = "UTC"
            screen.refresh_calendar()
            await _wait_for_condition(
                pilot,
                lambda: any(i.title == "Server Weekly Sync" for i in screen._visible_items),
                "server recurring occurrence loaded",
            )

            # Extended views work cleanly in server mode over get_agenda
            for key, mode_name in (("4", "month"), ("5", "day"), ("6", "free_busy")):
                await pilot.press(key)
                await _wait_for_condition(
                    pilot,
                    lambda m=mode_name: screen.view_mode == m
                    and len(screen._visible_items) == 1,
                    f"server mode {mode_name} loaded",
                )

            # Edit recurring occurrence in server mode -> skips scope modal, opens locked modal with notice
            await pilot.press("e")
            item_modal = await _wait_for_screen_type(app, pilot, CalendarItemModal)
            assert item_modal.query_one("#calendar-item-start", Input).disabled is True
            banner = str(
                item_modal.query_one("#calendar-item-occurrence-banner", Static).content
            )
            assert "server" in banner.lower()
            item_modal.query_one("#calendar-item-title", Input).value = (
                "Server Weekly Sync Renamed"
            )
            await _submit_modal(pilot, item_modal)
            await _wait_for_screen_type(app, pilot, CalendarScreen)
            await _wait_for_condition(
                pilot,
                lambda: len(patched_payloads) == 1
                and any(
                    i.title == "Server Weekly Sync Renamed" for i in screen._visible_items
                ),
                "server series edit saved cleanly",
            )

            # Delete recurring occurrence in server mode -> ConfirmationDialog clarifies entire series
            await pilot.press("d")
            confirm = await _wait_for_screen_type(app, pilot, ConfirmationDialog)
            msg_text = " ".join(str(w.content) for w in confirm.query(Static))
            assert "entire recurring series" in msg_text.lower()
            assert "server" in msg_text.lower()
            await pilot.click("#confirm-button")
            await _wait_for_screen_type(app, pilot, CalendarScreen)
            await _wait_for_condition(
                pilot,
                lambda: deleted_ids == [42] and len(screen._visible_items) == 0,
                "server series deleted cleanly",
            )
    finally:
        await client.close()
        local.close()


@pytest.mark.asyncio
async def test_calendar_screen_80x24_header_and_extended_views_fit(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "GET" and path == "/api/v1/calendar/calendars":
            return httpx.Response(200, json={"items": [CALENDAR_RESPONSE], "total": 1})
        if request.method == "GET" and path in {
            "/api/v1/calendar/views/agenda",
            "/api/v1/calendar/views/week",
        }:
            return httpx.Response(
                200,
                json={
                    "start_at": "2026-12-01T00:00:00+00:00",
                    "end_at": "2027-01-04T00:00:00+00:00",
                    "items": [],
                    "partial": False,
                    "warnings": [],
                },
            )
        return httpx.Response(404, json={"detail": "Not Found"})

    client = _make_server_client(handler)
    local = LocalCalendarService(db_path=tmp_path / "narrow80.db")
    try:
        cal = await local.ensure_default_calendar(timezone="UTC")
        await local.create_item(
            CalendarItemCreateRequest(
                calendar_id=cal.id,
                kind="event",
                title="Compact Check",
                start_at="2026-12-08T10:00:00+00:00",
                end_at="2026-12-08T11:00:00+00:00",
                timezone="UTC",
            )
        )
        server = ServerCalendarService(client=client)
        scope = CalendarScopeService(
            local_service=local,
            server_service=server,
            active_source_provider=lambda: "local",
        )
        app = _StyledExtendedCalendarTestApp(scope, initial_date=_ANCHOR_DATE)
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, CalendarScreen)
            await _wait_for_condition(
                pilot,
                lambda: any(i.title == "Compact Check" for i in screen._visible_items),
                "narrow 80x24 snapshot loaded",
            )

            expected_buttons = (
                "#calendar-btn-agenda",
                "#calendar-btn-week",
                "#calendar-btn-month",
                "#calendar-btn-day",
                "#calendar-btn-free-busy",
                "#calendar-btn-sync",
                "#calendar-btn-prev",
                "#calendar-btn-today",
                "#calendar-btn-next",
                "#calendar-btn-source",
                "#calendar-btn-new-item",
                "#calendar-btn-refresh",
            )
            for selector in expected_buttons:
                btn = screen.query_one(selector, Button)
                assert btn.display is True, f"{selector} unexpectedly hidden"
                region = btn.region
                assert region.width > 0, f"{selector} has zero width: {region}"
                assert region.height > 0, f"{selector} has zero height: {region}"
                assert region.right <= 80, (
                    f"{selector} overflows 80-col viewport: {region}"
                )

            # Switch through Month (4), Day (5), Free-busy (6) at 80x24 cleanly
            await pilot.press("4")
            await _wait_for_condition(
                pilot,
                lambda: screen.view_mode == "month"
                and len(screen.query(".calendar-month-cell")) >= 28,
                "80x24 month view rendered",
            )
            await pilot.press("5")
            await _wait_for_condition(
                pilot,
                lambda: screen.view_mode == "day"
                and len(screen.query("#calendar-day-heading")) == 1,
                "80x24 day view rendered",
            )
            await pilot.press("6")
            await _wait_for_condition(
                pilot,
                lambda: screen.view_mode == "free_busy"
                and len(screen.query(".calendar-freebusy-day")) == 7,
                "80x24 free-busy view rendered",
            )
    finally:
        await client.close()
        local.close()


def test_calendar_extended_views_lazy_import_and_no_timers():
    cal_dir = (
        Path(__file__).resolve().parents[2] / "tldw_chatbook" / "UI" / "Calendar"
    )
    ext_path = cal_dir / "calendar_extended_views.py"
    screen_path = cal_dir / "calendar_screen.py"

    assert ext_path.is_file(), "calendar_extended_views.py must exist"

    ext_tree = ast.parse(ext_path.read_text(encoding="utf-8"))
    interval_calls = [
        node
        for node in ast.walk(ext_tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "set_interval"
    ]
    assert interval_calls == [], "calendar_extended_views.py must not use set_interval"

    screen_tree = ast.parse(screen_path.read_text(encoding="utf-8"))
    top_level_imports: list[str] = []
    for node in screen_tree.body:
        if isinstance(node, ast.Import):
            top_level_imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_level_imports.append(node.module)
    assert not any(
        "calendar_extended_views" in mod for mod in top_level_imports
    ), "calendar_screen.py must NOT import calendar_extended_views at top level"
