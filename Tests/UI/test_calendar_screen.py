"""Textual Pilot tests for CalendarScreen (views, ownership, modals, CalDAV sync, 80x24, deep-links, ADR-299)."""

from __future__ import annotations

import ast
from datetime import date, datetime, timezone
import inspect
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from textual.app import App
from textual.widgets import Button, Input, Static, TextArea

from Tests.Calendar.fixtures.pr3019_responses import (
    CALENDAR_RESPONSE,
    CALENDAR_VIEW_RESPONSE,
    EXTERNAL_ACCOUNT_RESPONSE,
    EXTERNAL_BINDING_RESPONSE,
    SYNC_EVENT_RESPONSE,
)
from Tests.UI.consolidated_css import CSS_DIR, ConsolidatedCSSApp
from tldw_chatbook.Calendar_Interop import (
    CalendarScopeService,
    LocalCalendarService,
    ServerCalendarService,
)
from tldw_chatbook.Constants import (
    LIBRARY_NAV_CONTEXT_MODE,
    LIBRARY_NAV_CONTEXT_NOTE_ID,
    SCHEDULES_NAV_CONTEXT_TASK_ID,
    TAB_LIBRARY,
    TAB_SCHEDULES,
)
from tldw_chatbook.UI.Calendar.calendar_modals import (
    CalDavAccountModal,
    CalDavBindingModal,
    CalendarAnnotationModal,
    CalendarCreateModal,
    CalendarItemModal,
    CalendarLinksModal,
    CalendarReminderModal,
    CalendarTagsModal,
)
from tldw_chatbook.UI.Calendar.calendar_models import CalendarFilterState
from tldw_chatbook.UI.Calendar.calendar_screen import CalendarScreen
from tldw_chatbook.UI.Calendar.calendar_widgets import CalendarWeekView
from tldw_chatbook.UI.Navigation.shell_destinations import (
    ARTIFACTS_COMPATIBILITY_SHORTCUT,
    MCP_COMPATIBILITY_SHORTCUT,
    SHELL_DESTINATION_SHORTCUTS,
)
from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog
from tldw_chatbook.tldw_api.calendar_schemas import CalendarItemCreateRequest
from tldw_chatbook.tldw_api.client import TLDWAPIClient

pytestmark = pytest.mark.bootstrap_profile

_DEFAULT_TEST_DATE = date(2026, 12, 8)


class _CalendarTestApp(App):
    def __init__(
        self,
        scope_service: CalendarScopeService,
        *,
        initial_date: date | None = _DEFAULT_TEST_DATE,
    ) -> None:
        super().__init__()
        self.calendar_scope_service = scope_service
        self.initial_date = initial_date
        self.navigated: list[tuple[str, dict | None]] = []

    def navigate_to_tab(self, tab_id: str, context: dict | None = None, **_kwargs):
        self.navigated.append((tab_id, context))

    def on_mount(self) -> None:
        self.push_screen(
            CalendarScreen(
                scope_service=self.calendar_scope_service,
                initial_date=self.initial_date,
            )
        )


class _StyledCalendarTestApp(ConsolidatedCSSApp):
    CSS_PATH = [
        str(CSS_DIR / "tldw_cli_modular.tcss"),
        str(CSS_DIR / "screen_feature_calendar.tcss"),
    ]

    def __init__(
        self,
        scope_service: CalendarScopeService,
        *,
        initial_date: date | None = _DEFAULT_TEST_DATE,
    ) -> None:
        super().__init__()
        self.calendar_scope_service = scope_service
        self.initial_date = initial_date
        self.navigated: list[tuple[str, dict | None]] = []

    def navigate_to_tab(self, tab_id: str, context: dict | None = None, **_kwargs):
        self.navigated.append((tab_id, context))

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


async def _wait_for_screen_type(app: App, pilot, screen_cls: type, steps: int = 50):
    for _ in range(steps):
        if isinstance(app.screen, screen_cls) and app.screen.is_mounted:
            await pilot.pause()
            return app.screen
        await pilot.pause(0.02)
    raise AssertionError(f"Expected {screen_cls.__name__}, got {type(app.screen).__name__}")


async def _submit_modal(pilot, modal) -> None:
    btn = modal.query_one(f"#{modal._save_button_id}", Button)
    if btn.has_class("-active"):
        await pilot.pause(0.25)
    btn.scroll_visible(animate=False)
    await pilot.pause()
    await pilot.click(f"#{modal._save_button_id}")


async def _wait_for_condition(pilot, predicate, description: str, steps: int = 60) -> None:
    for _ in range(steps):
        if predicate():
            return
        await pilot.pause(0.02)
    raise AssertionError(f"Timed out waiting for: {description}")


@pytest.mark.asyncio
async def test_calendar_screen_loads_agenda_week_sync_and_enforces_provider_readonly(tmp_path):
    local = LocalCalendarService(db_path=tmp_path / "ui.db")
    try:
        cal = await local.ensure_default_calendar(timezone="UTC")
        await local.create_item(
            CalendarItemCreateRequest(
                calendar_id=cal.id,
                kind="event",
                title="Local Kickoff",
                start_at="2026-12-08T16:00:00+00:00",
            )
        )
        local.db.create_item(
            calendar_id=cal.id,
            kind="event",
            title="Provider Standup",
            start_at="2026-12-08T17:00:00+00:00",
            source_owner="provider",
            provider_owned=True,
        )
        scope = CalendarScopeService(
            local_service=local,
            server_service=None,
            active_source_provider=lambda: "local",
        )
        app = _CalendarTestApp(scope)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, CalendarScreen)
            await _wait_for_condition(
                pilot,
                lambda: any(i.title == "Provider Standup" for i in screen._visible_items),
                "initial calendar snapshot to load",
            )
            assert screen.view_mode == "agenda"
            # Switch to Week (2) and Sync (3) and back to Agenda (1)
            await pilot.press("2")
            await pilot.pause()
            assert screen.view_mode == "week"
            assert screen.check_action("prev_day_column", ()) is True
            assert screen.check_action("next_day_column", ()) is True
            await pilot.press("3")
            await pilot.pause()
            assert screen.view_mode == "sync"
            assert screen.check_action("prev_day_column", ()) is False
            await pilot.press("1")
            await pilot.pause()
            assert screen.view_mode == "agenda"
            assert screen.check_action("prev_day_column", ()) is False

            # ADR-299 truthful check_action: no server configured => source switch hidden/disabled
            assert screen.check_action("switch_source", ()) is False
            # Moving selection to provider item disables edit/delete but keeps copy/tags active
            assert screen.select_item_by_title("Provider Standup") is True
            await pilot.pause()
            assert screen.check_action("edit_item", ()) is False
            assert screen.check_action("delete_item", ()) is False
            assert screen.check_action("copy_item", ()) is True
            assert screen.check_action("edit_tags", ()) is True
            footer = screen._footer_status()
            assert footer is not None
            assert "s source" not in footer.shortcut_text
            assert "e edit" not in footer.shortcut_text
            assert "d delete" not in footer.shortcut_text
            assert "y copy" in footer.shortcut_text
            assert "t tags" in footer.shortcut_text
    finally:
        local.close()


@pytest.mark.asyncio
async def test_calendar_screen_narrow_80x24_collapses_filter_rail_and_dispatches_deep_link(tmp_path):
    class _OneTaskScheduler:
        db = SimpleNamespace(list_automation_definitions=lambda owner_id=None: [])

        async def list_tasks(self, owner_id="local", *, include_projections=True):
            return [
                SimpleNamespace(
                    id="rem-1",
                    owner_id="local",
                    title="Morning Check",
                    body=None,
                    enabled=True,
                    next_run_at=datetime(2026, 12, 8, 9, 0, tzinfo=timezone.utc),
                    last_run_at=None,
                    timezone="UTC",
                    schedule_kind="one_time",
                )
            ]

    local = LocalCalendarService(
        db_path=tmp_path / "narrow.db",
        scheduling_service_provider=lambda: _OneTaskScheduler(),
    )
    try:
        scope = CalendarScopeService(
            local_service=local,
            server_service=None,
            active_source_provider=lambda: "local",
        )
        app = _CalendarTestApp(scope)
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, CalendarScreen)
            await _wait_for_condition(
                pilot,
                lambda: any(i.title == "Morning Check" for i in screen._visible_items),
                "projected scheduled task to load",
            )
            assert screen.filter_rail_open is False
            assert screen.inspector_open is False
            # Toggle inspector open and closed cleanly with 'i'
            await pilot.press("i")
            await pilot.pause()
            assert screen.inspector_open is True
            await pilot.press("i")
            await pilot.pause()
            assert screen.inspector_open is False
            # Deep-link from projected scheduled task to TAB_SCHEDULES
            assert screen.select_item_by_title("Morning Check") is True
            await pilot.press("o")
            await pilot.pause()
            assert app.navigated == [(TAB_SCHEDULES, {SCHEDULES_NAV_CONTEXT_TASK_ID: "rem-1"})]
    finally:
        local.close()


def test_calendar_screen_adr299_bindings_safe_and_no_repeating_timers():
    forbidden = {
        "ctrl+c",
        "ctrl+v",
        "ctrl+x",
        "ctrl+s",
        "ctrl+d",
        "ctrl+z",
        "ctrl+a",
        "ctrl+r",
        "ctrl+w",
        "ctrl+p",
        "ctrl+q",
        "f1",
        "f6",
        ARTIFACTS_COMPATIBILITY_SHORTCUT,
        MCP_COMPATIBILITY_SHORTCUT,
        *SHELL_DESTINATION_SHORTCUTS.values(),
    }
    bound_keys = {b.key.lower() for b in CalendarScreen.BINDINGS}
    assert bound_keys.isdisjoint(forbidden), (
        f"Forbidden or colliding bindings found: {sorted(bound_keys & forbidden)}"
    )

    for binding in CalendarScreen.BINDINGS:
        action_name = binding.action.split("(", 1)[0]
        assert hasattr(CalendarScreen, f"action_{action_name}"), (
            f"Binding '{binding.key}' references unimplemented action_{action_name}"
        )

    screen_path = Path(inspect.getfile(CalendarScreen))
    screen_dir = screen_path.parent
    expected_siblings = {
        "calendar_screen.py",
        "calendar_screen_view.py",
        "calendar_screen_ops.py",
        "calendar_screen_runtime.py",
        "calendar_screen_sync_ops.py",
    }
    scanned_paths = sorted(screen_dir.glob("calendar_screen*.py"))
    scanned_names = {path.name for path in scanned_paths}
    assert expected_siblings.issubset(scanned_names), (
        f"Missing expected CalendarScreen split modules: {sorted(expected_siblings - scanned_names)}"
    )

    module_doc = inspect.getmodule(CalendarScreen).__doc__ or ""
    for sibling_mod in (
        "calendar_screen_view",
        "calendar_screen_runtime",
        "calendar_screen_ops",
        "calendar_screen_sync_ops",
    ):
        assert sibling_mod in module_doc, (
            f"calendar_screen.py module docstring must document '{sibling_mod}'"
        )

    interval_calls: list[tuple[str, int]] = []
    for path in scanned_paths:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            is_attr_interval = (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "set_interval"
            )
            is_bare_interval = (
                isinstance(node.func, ast.Name)
                and node.func.id == "set_interval"
            )
            if is_attr_interval or is_bare_interval:
                interval_calls.append((path.name, getattr(node, "lineno", 0)))
    assert interval_calls == [], (
        f"CalendarScreen and its split modules must not use repeating set_interval timers: {interval_calls}"
    )


@pytest.mark.asyncio
async def test_calendar_screen_crud_overlays_and_delete_confirmation(tmp_path):
    created_reminders: list[dict] = []

    class _FakeScheduler:
        db = SimpleNamespace(list_automation_definitions=lambda owner_id=None: [])

        async def list_tasks(self, owner_id="local", *, include_projections=True):
            return []

        async def create_reminder(self, payload, *, owner_id=None):
            created_reminders.append({"payload": dict(payload), "owner_id": owner_id})
            return SimpleNamespace(
                id="rem-created-1",
                title=payload["title"],
                body=payload.get("body"),
                enabled=True,
                next_run_at=payload.get("run_at"),
                last_run_at=None,
                timezone=payload.get("timezone", "UTC"),
                status="scheduled",
            )

    local = LocalCalendarService(
        db_path=tmp_path / "crud.db",
        scheduling_service_provider=lambda: _FakeScheduler(),
    )
    try:
        await local.ensure_default_calendar(timezone="UTC")
        scope = CalendarScopeService(
            local_service=local,
            server_service=None,
            active_source_provider=lambda: "local",
        )
        app = _CalendarTestApp(scope)
        async with app.run_test(size=(140, 42)) as pilot:
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, CalendarScreen)
            await _wait_for_condition(
                pilot,
                lambda: len(screen._calendars) == 1,
                "default calendar to load",
            )

            # 1. Create a new calendar via 'c'
            await pilot.press("c")
            cal_modal = await _wait_for_screen_type(app, pilot, CalendarCreateModal)
            cal_modal.query_one("#calendar-create-name", Input).value = "Work"
            await _submit_modal(pilot, cal_modal)
            await _wait_for_condition(
                pilot,
                lambda: any(c.name == "Work" for c in screen._calendars),
                "Work calendar created",
            )

            # 2. Create a new event via 'n'
            await pilot.press("n")
            item_modal = await _wait_for_screen_type(app, pilot, CalendarItemModal)
            item_modal.query_one("#calendar-item-title", Input).value = "Design Sprint"
            item_modal.query_one("#calendar-item-start", Input).value = "2026-12-08T11:00:00+00:00"
            await _submit_modal(pilot, item_modal)
            await _wait_for_condition(
                pilot,
                lambda: any(i.title == "Design Sprint" for i in screen._visible_items),
                "Design Sprint item created",
            )
            assert screen.select_item_by_title("Design Sprint") is True
            await pilot.pause()

            # 3. Edit local item via 'e'
            await pilot.press("e")
            edit_modal = await _wait_for_screen_type(app, pilot, CalendarItemModal)
            edit_modal.query_one("#calendar-item-title", Input).value = "Design Sprint v2"
            await _submit_modal(pilot, edit_modal)
            await _wait_for_condition(
                pilot,
                lambda: any(i.title == "Design Sprint v2" for i in screen._visible_items),
                "Design Sprint renamed",
            )
            assert screen.select_item_by_title("Design Sprint v2") is True
            await pilot.pause()

            # 4. Edit local tags via 't'
            await pilot.press("t")
            tags_modal = await _wait_for_screen_type(app, pilot, CalendarTagsModal)
            tags_modal.query_one("#calendar-tags-input", Input).value = "design, q4"
            await _submit_modal(pilot, tags_modal)
            await _wait_for_condition(
                pilot,
                lambda: any(
                    i.title == "Design Sprint v2" and set(i.local_tags) == {"design", "q4"}
                    for i in screen._visible_items
                ),
                "local tags updated",
            )

            # 5. Add annotation via 'a'
            await pilot.press("a")
            ann_modal = await _wait_for_screen_type(app, pilot, CalendarAnnotationModal)
            ann_modal.query_one("#calendar-annotation-body", TextArea).text = "Bring slides"
            await _submit_modal(pilot, ann_modal)
            await _wait_for_condition(
                pilot,
                lambda: any(ann.body == "Bring slides" for ann in screen._selected_annotations),
                "annotation loaded into inspector",
            )

            # 6. Add internal link via 'u' and deep-link via 'o'
            await pilot.press("u")
            links_modal = await _wait_for_screen_type(app, pilot, CalendarLinksModal)
            links_modal.query_one("#calendar-link-target-id", Input).value = "note-77"
            await _submit_modal(pilot, links_modal)
            await _wait_for_condition(
                pilot,
                lambda: screen.check_action("open_linked", ()) is True,
                "link attached and open_linked enabled",
            )
            await pilot.press("o")
            await pilot.pause()
            assert app.navigated[-1] == (
                TAB_LIBRARY,
                {LIBRARY_NAV_CONTEXT_MODE: "notes", LIBRARY_NAV_CONTEXT_NOTE_ID: "note-77"},
            )

            # 7. Create reminder via 'm'
            await pilot.press("m")
            rem_modal = await _wait_for_screen_type(app, pilot, CalendarReminderModal)
            rem_modal.query_one("#calendar-reminder-run-at", Input).value = "2026-12-08T10:45:00+00:00"
            await _submit_modal(pilot, rem_modal)
            await _wait_for_condition(
                pilot,
                lambda: len(created_reminders) == 1,
                "reminder created via scheduling service",
            )
            assert created_reminders[0]["payload"]["link_type"] == "calendar_item"

            # 8. Copy item via 'y'
            before_count = len(screen._visible_items)
            await pilot.press("y")
            await _wait_for_condition(
                pilot,
                lambda: len(screen._visible_items) == before_count + 1,
                "copied item added",
            )

            # 9. Delete item via 'd' -> ConfirmationDialog (Cancel keeps, Confirm deletes)
            assert screen.select_item_by_title("Design Sprint v2") is True
            await pilot.pause()
            await pilot.press("d")
            await _wait_for_screen_type(app, pilot, ConfirmationDialog)
            await pilot.press("escape")
            await _wait_for_screen_type(app, pilot, CalendarScreen)
            assert any(i.title == "Design Sprint v2" for i in screen._visible_items)

            await pilot.press("d")
            await _wait_for_screen_type(app, pilot, ConfirmationDialog)
            await pilot.click("#confirm-button")
            await _wait_for_screen_type(app, pilot, CalendarScreen)
            await _wait_for_condition(
                pilot,
                lambda: sum(1 for i in screen._visible_items if i.title == "Design Sprint v2") == 1,
                "one copy deleted via ConfirmationDialog",
            )
    finally:
        local.close()


@pytest.mark.asyncio
async def test_calendar_screen_server_caldav_sync_and_route_disabled_recovery(tmp_path):
    route_enabled = False
    verified_ids: list[int] = []
    discovered_ids: list[int] = []
    triggered_syncs: list[int] = []
    toggled_bindings: list[tuple[int, str]] = []
    accounts_store = [dict(EXTERNAL_ACCOUNT_RESPONSE)]
    bindings_store = [dict(EXTERNAL_BINDING_RESPONSE)]

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if not route_enabled:
            return httpx.Response(404, json={"detail": "Not Found"})
        if request.method == "GET" and path == "/api/v1/calendar/calendars":
            return httpx.Response(200, json={"items": [CALENDAR_RESPONSE], "total": 1})
        if request.method == "GET" and path == "/api/v1/calendar/views/agenda":
            return httpx.Response(200, json=CALENDAR_VIEW_RESPONSE)
        if request.method == "GET" and path == "/api/v1/calendar/views/week":
            return httpx.Response(200, json=CALENDAR_VIEW_RESPONSE)
        if request.method == "GET" and path == "/api/v1/calendar/external/accounts":
            return httpx.Response(200, json={"items": accounts_store, "total": len(accounts_store)})
        if request.method == "POST" and path == "/api/v1/calendar/external/accounts":
            new_acct = {
                **EXTERNAL_ACCOUNT_RESPONSE,
                "id": 9,
                "display_name": "Nextcloud",
            }
            accounts_store.append(new_acct)
            return httpx.Response(200, json=new_acct)
        if request.method == "POST" and path.endswith("/verify"):
            acct_id = int(path.split("/")[-2])
            verified_ids.append(acct_id)
            return httpx.Response(
                200,
                json={"account_id": acct_id, "verified": True, "status": "active", "error": None},
            )
        if request.method == "POST" and path.endswith("/discover"):
            acct_id = int(path.split("/")[-2])
            discovered_ids.append(acct_id)
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "remote_calendar_id": "remote-work",
                            "remote_display_name": "Remote Work",
                            "provider_capabilities": {"supports_todos": True},
                        }
                    ]
                },
            )
        if request.method == "GET" and path.endswith("/bindings"):
            acct_id = int(path.split("/")[-2])
            matched_bindings = [
                b for b in bindings_store if int(b["account_id"]) == acct_id
            ]
            return httpx.Response(
                200, json={"items": matched_bindings, "total": len(matched_bindings)}
            )
        if request.method == "POST" and path == "/api/v1/calendar/external/bindings":
            body = request.read().decode("utf-8")
            import json
            payload = json.loads(body)
            new_binding = {
                **EXTERNAL_BINDING_RESPONSE,
                "id": 12,
                "account_id": payload["account_id"],
                "remote_calendar_id": payload["remote_calendar_id"],
                "remote_display_name": payload.get("remote_display_name"),
            }
            bindings_store.append(new_binding)
            return httpx.Response(200, json=new_binding)
        if request.method == "GET" and path.endswith("/sync-events"):
            binding_id = int(path.split("/")[-2])
            matched_events = (
                [SYNC_EVENT_RESPONSE] if binding_id == SYNC_EVENT_RESPONSE["binding_id"] else []
            )
            return httpx.Response(
                200, json={"items": matched_events, "total": len(matched_events)}
            )
        if request.method == "POST" and path.endswith("/sync"):
            binding_id = int(path.split("/")[-2])
            triggered_syncs.append(binding_id)
            return httpx.Response(
                200,
                json={
                    "binding_id": binding_id,
                    "queued": True,
                    "status": "queued",
                    "job_id": 88,
                    "idempotency_key": "sync-k",
                },
            )
        if request.method == "POST" and path.endswith("/disable"):
            binding_id = int(path.split("/")[-2])
            toggled_bindings.append((binding_id, "disable"))
            for row in bindings_store:
                if row["id"] == binding_id:
                    row["sync_enabled"] = False
            return httpx.Response(200, json=bindings_store[0])
        if request.method == "POST" and path.endswith("/enable"):
            binding_id = int(path.split("/")[-2])
            toggled_bindings.append((binding_id, "enable"))
            for row in bindings_store:
                if row["id"] == binding_id:
                    row["sync_enabled"] = True
            return httpx.Response(200, json=bindings_store[0])
        return httpx.Response(404, json={"detail": "Not Found"})

    client = _make_server_client(handler)
    local = LocalCalendarService(db_path=tmp_path / "hybrid_ui.db")
    active_source = "server"
    try:
        server = ServerCalendarService(client=client)
        scope = CalendarScopeService(
            local_service=local,
            server_service=server,
            active_source_provider=lambda: active_source,
        )
        app = _StyledCalendarTestApp(scope)
        async with app.run_test(size=(140, 42)) as pilot:
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, CalendarScreen)
            assert screen.check_action("switch_source", ()) is True

            # 1. Server returns 404 on /api/v1/calendar -> explicit recovery callout rendered
            await _wait_for_condition(
                pilot,
                lambda: screen._route_disabled is True,
                "route disabled state",
            )
            callout_text = str(screen.query_one("#calendar-recovery-text", Static).content)
            assert "[API-Routes]" in callout_text
            assert "Local" in callout_text

            # 2. Switch to Local via 's' clears recovery callout cleanly
            await pilot.press("s")
            await _wait_for_condition(
                pilot,
                lambda: screen._route_disabled is False and screen.effective_source_mode == "local",
                "switch to local clears route disabled",
            )

            # 3. Enable server route & flip back via RuntimeIdentity/backend change
            route_enabled = True
            active_source = "server"
            await screen.handle_runtime_backend_changed("server")
            await _wait_for_condition(
                pilot,
                lambda: len(screen._calendars) == 1 and screen.effective_source_mode == "server",
                "server calendars loaded after runtime flip",
            )

            # 4. Enter Sync view (3) and drive CalDAV account/discover/bind/sync flows
            await pilot.press("3")
            await _wait_for_condition(
                pilot,
                lambda: (
                    len(screen._sync_accounts) == 1
                    and len(screen._sync_bindings) == 1
                    and len(screen.query("#calendar-sync-add-account")) == 1
                ),
                "CalDAV accounts and bindings loaded in Sync view",
            )

            await pilot.click("#calendar-sync-add-account")
            acct_modal = await _wait_for_screen_type(app, pilot, CalDavAccountModal)
            acct_modal.query_one("#calendar-caldav-name", Input).value = "Nextcloud"
            acct_modal.query_one("#calendar-caldav-url", Input).value = "https://nc.example/dav/"
            await _submit_modal(pilot, acct_modal)
            await _wait_for_condition(
                pilot,
                lambda: (
                    any(a.display_name == "Nextcloud" for a in screen._sync_accounts)
                    and not any(w.is_running for w in app.workers)
                    and len(screen.query("#calendar-sync-account-verify-4")) == 1
                ),
                "Nextcloud CalDAV account created",
            )
            await pilot.pause()

            await pilot.click("#calendar-sync-account-verify-4")
            await _wait_for_condition(
                pilot,
                lambda: (
                    verified_ids == [4]
                    and not any(w.is_running for w in app.workers)
                    and len(screen.query("#calendar-sync-account-discover-4")) == 1
                ),
                "account verified",
            )
            await pilot.pause()

            discover_btn = screen.query_one("#calendar-sync-account-discover-4", Button)
            discover_btn.scroll_visible(animate=False)
            await pilot.pause()
            await pilot.click("#calendar-sync-account-discover-4")
            await _wait_for_condition(
                pilot,
                lambda: (
                    discovered_ids == [4]
                    and 4 in screen._discovered_by_account
                    and not any(w.is_running for w in app.workers)
                    and len(screen.query("#calendar-sync-bind-4-0")) == 1
                ),
                "remote calendars discovered",
            )

            bind_btn = screen.query_one("#calendar-sync-bind-4-0", Button)
            bind_btn.scroll_visible(animate=False)
            await pilot.pause()
            await pilot.click("#calendar-sync-bind-4-0")
            bind_modal = await _wait_for_screen_type(app, pilot, CalDavBindingModal)
            await _submit_modal(pilot, bind_modal)
            await _wait_for_condition(
                pilot,
                lambda: (
                    any(b.remote_calendar_id == "remote-work" for b in screen._sync_bindings)
                    and not any(w.is_running for w in app.workers)
                    and len(screen.query("#calendar-sync-binding-sync-8")) == 1
                ),
                "remote calendar bound",
            )
            await pilot.pause()

            sync_btn = screen.query_one("#calendar-sync-binding-sync-8", Button)
            sync_btn.scroll_visible(animate=False)
            await pilot.pause()
            await pilot.click("#calendar-sync-binding-sync-8")
            await _wait_for_condition(
                pilot,
                lambda: (
                    triggered_syncs == [8]
                    and not any(w.is_running for w in app.workers)
                    and len(screen.query("#calendar-sync-binding-disable-8")) == 1
                ),
                "sync triggered",
            )
            await pilot.pause()

            disable_btn = screen.query_one("#calendar-sync-binding-disable-8", Button)
            disable_btn.scroll_visible(animate=False)
            await pilot.pause()
            await pilot.click("#calendar-sync-binding-disable-8")
            await _wait_for_condition(
                pilot,
                lambda: (8, "disable") in toggled_bindings,
                "binding disabled",
            )

            # Flipping back to local clears server-only discovered cache and stale filters
            screen._filter_state = CalendarFilterState(
                calendar_ids=frozenset({999}),
                show_provider=False,
                show_scheduled=False,
                show_todos=False,
                query="old-query",
            )
            active_source = "local"
            await screen.handle_runtime_backend_changed("local")
            await _wait_for_condition(
                pilot,
                lambda: (
                    screen.effective_source_mode == "local"
                    and screen._discovered_by_account == {}
                    and screen._filter_state == CalendarFilterState()
                ),
                "runtime flip to local resets discovered cache and filter state",
            )

            # Verify footer hints hide server-only switch when server is absent
            footer = screen._footer_status()
            assert footer is not None
            assert "source" in footer.shortcut_text  # server IS configured here
    finally:
        await client.close()
        local.close()


@pytest.mark.asyncio
async def test_calendar_screen_week_column_keys_window_step_and_filter_rail(tmp_path):
    local = LocalCalendarService(db_path=tmp_path / "nav.db")
    try:
        cal = await local.ensure_default_calendar(timezone="UTC")
        await local.create_item(
            CalendarItemCreateRequest(
                calendar_id=cal.id,
                kind="event",
                title="Monday Planning",
                start_at="2026-12-07T09:00:00+00:00",
            )
        )
        await local.create_item(
            CalendarItemCreateRequest(
                calendar_id=cal.id,
                kind="event",
                title="Wednesday Review",
                start_at="2026-12-09T14:00:00+00:00",
            )
        )
        scope = CalendarScopeService(
            local_service=local,
            server_service=None,
            active_source_provider=lambda: "local",
        )
        app = _CalendarTestApp(scope)
        async with app.run_test(size=(130, 40)) as pilot:
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, CalendarScreen)
            await _wait_for_condition(
                pilot,
                lambda: len(screen._visible_items) == 2,
                "both week events loaded",
            )

            # Toggle filter rail with 'f'
            assert screen.filter_rail_open is True
            await pilot.press("f")
            await pilot.pause()
            assert screen.filter_rail_open is False

            # Focus filter with '/' auto-opens filter rail and focuses query input
            await pilot.press("/")
            await pilot.pause()
            assert screen.filter_rail_open is True
            assert screen.focused is screen.query_one("#calendar-filter-query", Input)
            # While typing in Input, navigation keys are truthfully disabled in check_action
            assert screen.check_action("edit_item", ()) is False
            await pilot.press("escape")
            await pilot.pause()
            assert not isinstance(screen.focused, Input)

            # Switch to Week view and move columns with 'l' / 'h'
            await pilot.press("2")
            await _wait_for_condition(
                pilot,
                lambda: screen.view_mode == "week",
                "switched to week view",
            )
            week_view = screen.query_one(CalendarWeekView)
            assert week_view.active_day_index == 0
            await pilot.press("l", "l")
            await pilot.pause()
            assert week_view.active_day_index == 2
            assert week_view.selected_item is not None
            assert week_view.selected_item.title == "Wednesday Review"

            # Window navigation '[' / ']' and 'g' Today
            start_anchor = screen._anchor_date
            await pilot.press("]")
            await pilot.pause()
            assert screen._anchor_date > start_anchor
            await pilot.press("[")
            await pilot.pause()
            assert screen._anchor_date == start_anchor
            await pilot.press("g")
            await pilot.pause()
            assert screen._anchor_date == date.today()
    finally:
        local.close()


@pytest.mark.asyncio
async def test_calendar_screen_resets_filter_state_and_honors_runtime_switch_refusal(tmp_path):
    class _RefusingRuntimeApp(_CalendarTestApp):
        def __init__(self, scope_service: CalendarScopeService) -> None:
            super().__init__(scope_service)
            self.refused_targets: list[str] = []

        async def handle_runtime_backend_changed(self, target_mode: str) -> bool:
            self.refused_targets.append(target_mode)
            return False

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "GET" and path == "/api/v1/calendar/calendars":
            return httpx.Response(200, json={"items": [CALENDAR_RESPONSE], "total": 1})
        if request.method == "GET" and path in {
            "/api/v1/calendar/views/agenda",
            "/api/v1/calendar/views/week",
        }:
            return httpx.Response(200, json=CALENDAR_VIEW_RESPONSE)
        return httpx.Response(404, json={"detail": "Not Found"})

    client = _make_server_client(handler)
    local = LocalCalendarService(db_path=tmp_path / "switch_refusal.db")
    active_source = "local"
    try:
        server = ServerCalendarService(client=client)
        scope = CalendarScopeService(
            local_service=local,
            server_service=server,
            active_source_provider=lambda: active_source,
        )

        # 1. When app refuses runtime switch (returns False), screen must NOT override source
        refusing_app = _RefusingRuntimeApp(scope)
        async with refusing_app.run_test(size=(130, 40)) as pilot:
            await pilot.pause()
            screen = refusing_app.screen
            assert isinstance(screen, CalendarScreen)
            await _wait_for_condition(
                pilot,
                lambda: screen._snapshot is not None,
                "initial local snapshot",
            )
            stale_filter = CalendarFilterState(
                calendar_ids=frozenset({77}),
                show_local=False,
                show_todos=False,
                query="local-needle",
            )
            screen._filter_state = stale_filter
            await pilot.press("s")
            await _wait_for_condition(
                pilot,
                lambda: refusing_app.refused_targets == ["server"],
                "app runtime backend switcher called and refused",
            )
            await pilot.pause()
            assert screen.effective_source_mode == "local"
            assert screen._source_mode_override is None
            assert screen._filter_state == stale_filter

            # Accepted runtime flip clears filter state so calendar_ids cannot leak across sources
            active_source = "server"
            await screen.handle_runtime_backend_changed("server")
            await _wait_for_condition(
                pilot,
                lambda: (
                    screen.effective_source_mode == "server"
                    and screen._filter_state == CalendarFilterState()
                ),
                "server flip clears filter state",
            )

        # 2. Isolated app without handle_runtime_backend_changed allows local override & resets filter state
        active_source = "local"
        isolated_app = _CalendarTestApp(scope)
        async with isolated_app.run_test(size=(130, 40)) as pilot:
            await pilot.pause()
            screen = isolated_app.screen
            assert isinstance(screen, CalendarScreen)
            await _wait_for_condition(
                pilot,
                lambda: screen._snapshot is not None,
                "isolated local snapshot",
            )
            screen._filter_state = CalendarFilterState(
                calendar_ids=frozenset({88}),
                query="leak-check",
            )
            await pilot.press("s")
            await _wait_for_condition(
                pilot,
                lambda: (
                    screen.effective_source_mode == "server"
                    and screen._filter_state == CalendarFilterState()
                ),
                "isolated switch flips source and resets filter state",
            )
    finally:
        await client.close()
        local.close()


@pytest.mark.asyncio
async def test_calendar_screen_toolbar_disabled_states_and_new_item_guard(tmp_path):
    local = LocalCalendarService(db_path=tmp_path / "toolbar_state.db")
    try:
        cal = await local.ensure_default_calendar(timezone="UTC")
        await local.create_item(
            CalendarItemCreateRequest(
                calendar_id=cal.id,
                kind="event",
                title="Toolbar Check Event",
                start_at="2026-12-08T10:00:00+00:00",
                end_at="2026-12-08T11:00:00+00:00",
            )
        )
        scope = CalendarScopeService(
            local_service=local,
            server_service=None,
            active_source_provider=lambda: "local",
        )
        app = _StyledCalendarTestApp(scope)
        async with app.run_test(size=(140, 42)) as pilot:
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, CalendarScreen)
            await _wait_for_condition(
                pilot,
                lambda: any(i.title == "Toolbar Check Event" for i in screen._visible_items),
                "initial item loaded",
            )
            assert screen._snapshot is not None
            assert isinstance(screen._snapshot.window_start, str)
            assert "2026-12-07" in screen._snapshot.window_start
            assert isinstance(screen._snapshot.window_end, str)
            assert "2026-12-21" in screen._snapshot.window_end

            # Agenda view: nav + new-item buttons enabled
            for btn_id in (
                "#calendar-btn-prev",
                "#calendar-btn-today",
                "#calendar-btn-next",
                "#calendar-btn-new-item",
            ):
                assert screen.query_one(btn_id, Button).disabled is False

            # Switch to Sync view: nav + new-item buttons disabled, action_new_item guarded
            await pilot.press("3")
            await _wait_for_condition(
                pilot,
                lambda: screen.view_mode == "sync",
                "entered sync view",
            )
            for btn_id in (
                "#calendar-btn-prev",
                "#calendar-btn-today",
                "#calendar-btn-next",
                "#calendar-btn-new-item",
            ):
                assert screen.query_one(btn_id, Button).disabled is True
            screen.action_new_item()
            await pilot.pause()
            assert not isinstance(app.screen, CalendarItemModal)

            # Switch back to Agenda and verify route_disabled disables toolbar buttons & new_item
            await pilot.press("1")
            await _wait_for_condition(
                pilot,
                lambda: screen.view_mode == "agenda",
                "returned to agenda view",
            )
            screen._handle_route_disabled("404 disabled")
            await pilot.pause()
            for btn_id in (
                "#calendar-btn-prev",
                "#calendar-btn-today",
                "#calendar-btn-next",
                "#calendar-btn-new-item",
            ):
                assert screen.query_one(btn_id, Button).disabled is True
            screen.action_new_item()
            await pilot.pause()
            assert not isinstance(app.screen, CalendarItemModal)
    finally:
        local.close()


@pytest.mark.asyncio
async def test_calendar_screen_mutation_thunk_unmounted_and_discover_delete_race(tmp_path):
    import asyncio
    import warnings

    discover_started = asyncio.Event()
    release_discover = asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "GET" and path == "/api/v1/calendar/calendars":
            return httpx.Response(200, json={"items": [CALENDAR_RESPONSE], "total": 1})
        if request.method == "GET" and path == "/api/v1/calendar/views/agenda":
            return httpx.Response(200, json=CALENDAR_VIEW_RESPONSE)
        if request.method == "GET" and path == "/api/v1/calendar/external/accounts":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            **EXTERNAL_ACCOUNT_RESPONSE,
                            "id": 7,
                            "display_name": "Race Account",
                        }
                    ],
                    "total": 1,
                },
            )
        if request.method == "GET" and path == "/api/v1/calendar/external/accounts/7/bindings":
            return httpx.Response(200, json={"items": [], "total": 0})
        if request.method == "POST" and path == "/api/v1/calendar/external/accounts/7/discover":
            discover_started.set()
            await release_discover.wait()
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "remote_calendar_id": "stale-cal",
                            "remote_display_name": "Stale Remote",
                            "provider_capabilities": {},
                        }
                    ],
                },
            )
        return httpx.Response(404, json={"detail": "Not Found"})

    client = _make_server_client(handler)
    local = LocalCalendarService(db_path=tmp_path / "race.db")
    try:
        server = ServerCalendarService(client=client)
        scope = CalendarScopeService(
            local_service=local,
            server_service=server,
            active_source_provider=lambda: "server",
        )

        # 1. Unmounted screen must not create/leak an unawaited coroutine via _run_mutation
        unmounted = CalendarScreen(scope_service=scope, initial_date=date(2026, 12, 7))
        factory_called = False

        def _factory():
            nonlocal factory_called
            factory_called = True

            async def _op():
                return None

            return _op()

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            unmounted._run_mutation(_factory)
        assert factory_called is False
        assert not [w for w in caught if "was never awaited" in str(w.message)]

        # 2. Discover completing after account removal must NOT repopulate _discovered_by_account
        app = _StyledCalendarTestApp(scope)
        async with app.run_test(size=(140, 42)) as pilot:
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, CalendarScreen)
            await pilot.press("3")
            await _wait_for_condition(
                pilot,
                lambda: any(a.id == 7 for a in screen._sync_accounts),
                "sync account loaded",
            )
            screen._account_action_worker("discover", 7)
            await asyncio.wait_for(discover_started.wait(), timeout=3.0)
            # Simulate account #7 deleted while discover was in flight
            screen._sync_accounts = []
            release_discover.set()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            assert 7 not in screen._discovered_by_account
    finally:
        await client.close()
        local.close()


@pytest.mark.asyncio
async def test_calendar_screen_inflight_server_route_disabled_and_reselection_cross_source_races(
    tmp_path,
):
    """Guard route-disabled errors and _create_op/_copy_op reselection across server->local flips and unmount."""
    import asyncio
    from tldw_chatbook.Calendar_Interop.errors import CalendarRouteDisabledError
    from tldw_chatbook.UI.Calendar import calendar_screen_ops
    from tldw_chatbook.tldw_api.calendar_schemas import CalendarItemUpdateRequest

    mutation_started = asyncio.Event()
    release_mutation = asyncio.Event()
    copy_started = asyncio.Event()
    release_copy = asyncio.Event()
    create_started = asyncio.Event()
    release_create = asyncio.Event()
    create_calls = 0
    update_calls = 0
    delete_calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "GET" and path == "/api/v1/calendar/calendars":
            return httpx.Response(200, json={"items": [CALENDAR_RESPONSE], "total": 1})
        if request.method == "GET" and path == "/api/v1/calendar/views/agenda":
            return httpx.Response(200, json=CALENDAR_VIEW_RESPONSE)
        if request.method == "PATCH" and path.startswith("/api/v1/calendar/items/"):
            nonlocal update_calls
            update_calls += 1
            return httpx.Response(200, json={"id": 10, "calendar_id": 1, "kind": "event", "title": "Updated"})
        if request.method == "DELETE" and path.startswith("/api/v1/calendar/items/"):
            nonlocal delete_calls
            delete_calls += 1
            return httpx.Response(200, json={"deleted": True})
        if request.method == "POST" and path == "/api/v1/calendar/items":
            nonlocal create_calls
            create_calls += 1
            create_started.set()
            await release_create.wait()
            return httpx.Response(
                201,
                json={
                    "id": 999,
                    "calendar_id": 1,
                    "kind": "event",
                    "source_owner": "tldw",
                    "provider_owned": False,
                    "title": "Server Created",
                    "start_at": "2026-12-09T10:00:00+00:00",
                    "end_at": "2026-12-09T11:00:00+00:00",
                    "all_day": False,
                    "status": "confirmed",
                    "local_tags": [],
                    "metadata": {},
                    "created_at": "2026-12-09T09:00:00+00:00",
                    "updated_at": "2026-12-09T09:00:00+00:00",
                },
            )
        if request.method == "POST" and path.endswith("/copy"):
            copy_started.set()
            await release_copy.wait()
            return httpx.Response(
                201,
                json={
                    "id": 888,
                    "calendar_id": 1,
                    "kind": "event",
                    "source_owner": "tldw",
                    "provider_owned": False,
                    "title": "Server Copied",
                    "start_at": "2026-12-09T10:00:00+00:00",
                    "end_at": "2026-12-09T11:00:00+00:00",
                    "all_day": False,
                    "status": "confirmed",
                    "local_tags": [],
                    "metadata": {},
                    "created_at": "2026-12-09T09:00:00+00:00",
                    "updated_at": "2026-12-09T09:00:00+00:00",
                },
            )
        return httpx.Response(404, json={"detail": "Not Found"})

    client = _make_server_client(handler)
    local = LocalCalendarService(db_path=tmp_path / "cross_source.db")
    try:
        await local.create_calendar({"name": "Local Personal", "timezone": "UTC"})
        server = ServerCalendarService(client=client)
        active_source = {"mode": "server"}
        scope = CalendarScopeService(
            local_service=local,
            server_service=server,
            active_source_provider=lambda: active_source["mode"],
        )

        app = _StyledCalendarTestApp(scope)
        async with app.run_test(size=(140, 42)) as pilot:
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, CalendarScreen)
            await _wait_for_condition(
                pilot,
                lambda: len(screen._visible_items) > 0,
                "server items loaded",
            )

            # 1. In-flight server mutation raising CalendarRouteDisabledError after server->local flip
            notifications: list[str] = []
            orig_notify = screen.notify

            def _track_notify(message, *args, **kwargs):
                notifications.append(str(message))
                return orig_notify(message, *args, **kwargs)

            screen.notify = _track_notify  # type: ignore[method-assign]

            async def _failing_server_mutation():
                mutation_started.set()
                await release_mutation.wait()
                raise CalendarRouteDisabledError("Server route disabled")

            screen._reselect_item_id = "stale-server-item"
            screen._reselect_calendar_item_id = 777
            screen._run_mutation(
                _failing_server_mutation,
                success_message="Should not notify",
                expected_mode="server",
            )
            await asyncio.wait_for(mutation_started.wait(), timeout=3.0)
            active_source["mode"] = "local"
            screen._reset_for_source_change("local")
            assert screen._reselect_item_id is None
            assert screen._reselect_calendar_item_id is None
            notifications.clear()
            release_mutation.set()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            assert screen._route_disabled is False
            assert screen._effective_source_mode() == "local"
            assert notifications == []

            # Direct handle_operation_error must also ignore CalendarRouteDisabledError in local mode
            calendar_screen_ops.handle_operation_error(
                screen, CalendarRouteDisabledError("Stale 404")
            )
            assert screen._route_disabled is False
            assert notifications == []

            # 2. _copy_op completing after server->local flip must NOT pollute _reselect_calendar_item_id or notify
            active_source["mode"] = "server"
            screen._reset_for_source_change("server")
            screen.refresh_calendar()
            await _wait_for_condition(
                pilot,
                lambda: len(screen._visible_items) > 0,
                "server items reloaded",
            )
            screen.action_copy_item()
            await asyncio.wait_for(copy_started.wait(), timeout=3.0)
            active_source["mode"] = "local"
            screen._reset_for_source_change("local")
            notifications.clear()
            release_copy.set()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()
            assert screen._reselect_calendar_item_id is None
            assert notifications == []

            # 3. _create_op completing after server->local flip must NOT pollute _reselect_calendar_item_id
            active_source["mode"] = "server"
            screen._reset_for_source_change("server")
            screen.refresh_calendar()
            await _wait_for_condition(
                pilot,
                lambda: len(screen._calendars) > 0,
                "server calendars loaded",
            )
            screen.action_new_item()
            modal = await _wait_for_screen_type(app, pilot, CalendarItemModal)
            modal.dismiss_safe_once(
                CalendarItemCreateRequest(
                    calendar_id=1,
                    kind="event",
                    title="Race Create",
                    start_at="2026-12-09T10:00:00+00:00",
                    end_at="2026-12-09T11:00:00+00:00",
                )
            )
            await asyncio.wait_for(create_started.wait(), timeout=3.0)
            active_source["mode"] = "local"
            screen._reset_for_source_change("local")
            release_create.set()
            await pilot.app.workers.wait_for_complete()
            await _wait_for_condition(
                pilot,
                lambda: app.screen is screen,
                "first new item modal closed",
            )
            assert screen._reselect_calendar_item_id is None
            assert create_calls == 1

            # 4. Dismissing CalendarItemModal AFTER switching server->local must NOT fire server create
            active_source["mode"] = "server"
            screen._reset_for_source_change("server")
            screen.refresh_calendar()
            await _wait_for_condition(
                pilot,
                lambda: len(screen._calendars) > 0,
                "server calendars reloaded for modal dismiss race",
            )
            screen.action_new_item()
            modal2 = await _wait_for_screen_type(app, pilot, CalendarItemModal)
            active_source["mode"] = "local"
            screen._reset_for_source_change("local")
            modal2.dismiss_safe_once(
                CalendarItemCreateRequest(
                    calendar_id=1,
                    kind="event",
                    title="Stale Modal Create",
                    start_at="2026-12-09T10:00:00+00:00",
                    end_at="2026-12-09T11:00:00+00:00",
                )
            )
            await _wait_for_condition(
                pilot,
                lambda: app.screen is screen,
                "second new item modal closed",
            )
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            assert create_calls == 1
            assert screen._reselect_calendar_item_id is None

            # 5. action_edit_item and action_delete_item callbacks must no-op after server->local flip
            active_source["mode"] = "server"
            screen._reset_for_source_change("server")
            screen.refresh_calendar()
            await _wait_for_condition(
                pilot,
                lambda: len(screen._visible_items) > 0,
                "server items reloaded for edit/delete race",
            )
            screen.action_edit_item()
            edit_modal = await _wait_for_screen_type(app, pilot, CalendarItemModal)
            active_source["mode"] = "local"
            screen._reset_for_source_change("local")
            edit_modal.dismiss_safe_once(CalendarItemUpdateRequest(title="Stale Edit"))
            await _wait_for_condition(
                pilot,
                lambda: app.screen is screen,
                "edit modal closed",
            )
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            assert update_calls == 0

            active_source["mode"] = "server"
            screen._reset_for_source_change("server")
            screen.refresh_calendar()
            await _wait_for_condition(
                pilot,
                lambda: len(screen._visible_items) > 0,
                "server items reloaded for delete race",
            )
            screen.action_delete_item()
            del_dlg = await _wait_for_screen_type(app, pilot, ConfirmationDialog)
            active_source["mode"] = "local"
            screen._reset_for_source_change("local")
            del_dlg.dismiss(True)
            await _wait_for_condition(
                pilot,
                lambda: app.screen is screen,
                "delete item dialog closed",
            )
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            assert delete_calls == 0

            # 6. Pop CalendarScreen (is_running becomes False) while run_mutation_worker is in flight
            active_source["mode"] = "server"
            screen._reset_for_source_change("server")
            unmount_err_started = asyncio.Event()
            release_unmount_err = asyncio.Event()
            notifications.clear()

            async def _unmount_failing_op():
                unmount_err_started.set()
                await release_unmount_err.wait()
                raise CalendarRouteDisabledError("After unmount")

            unmount_task = asyncio.create_task(
                calendar_screen_ops.run_mutation_worker(
                    screen,
                    _unmount_failing_op,
                    reselect_item_id="should-not-set",
                    success_message="Should not notify",
                    expected_mode="server",
                )
            )
            await asyncio.wait_for(unmount_err_started.wait(), timeout=3.0)
            await app.pop_screen()
            await _wait_for_condition(
                pilot,
                lambda: not screen.is_running,
                "calendar screen unmounted during in-flight mutation",
            )
            release_unmount_err.set()
            await unmount_task
            assert screen._route_disabled is False
            assert screen._reselect_item_id is None
            assert notifications == []

            # Pre-await expected_mode mismatch in run_mutation_worker must skip factory entirely
            stale_called = False

            async def _should_not_run():
                nonlocal stale_called
                stale_called = True

            await calendar_screen_ops.run_mutation_worker(
                screen,
                _should_not_run,
                reselect_item_id=None,
                success_message=None,
                expected_mode="server",
            )
            assert stale_called is False
    finally:
        await client.close()
        local.close()


@pytest.mark.asyncio
async def test_calendar_screen_caldav_delete_confirmation_guards_source_switch_and_unmount(
    tmp_path,
):
    """CalDAV account/binding delete confirmation callbacks must no-op on source flip or unmount."""
    from tldw_chatbook.UI.Calendar import calendar_screen_sync_ops
    from tldw_chatbook.UI.Calendar.calendar_sync_view import (
        AccountActionRequested,
        BindingActionRequested,
    )

    server_deleted_accounts: list[int] = []
    server_deleted_bindings: list[int] = []
    local_deleted_accounts: list[int] = []
    local_deleted_bindings: list[int] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "GET" and path == "/api/v1/calendar/calendars":
            return httpx.Response(200, json={"items": [CALENDAR_RESPONSE], "total": 1})
        if request.method == "GET" and path == "/api/v1/calendar/views/agenda":
            return httpx.Response(200, json=CALENDAR_VIEW_RESPONSE)
        if request.method == "GET" and path == "/api/v1/calendar/external/accounts":
            return httpx.Response(
                200,
                json={"items": [{**EXTERNAL_ACCOUNT_RESPONSE, "id": 1}], "total": 1},
            )
        if request.method == "GET" and path == "/api/v1/calendar/external/accounts/1/bindings":
            return httpx.Response(
                200,
                json={"items": [{**EXTERNAL_BINDING_RESPONSE, "id": 1}], "total": 1},
            )
        if request.method == "GET" and path == "/api/v1/calendar/external/bindings/1/sync-events":
            return httpx.Response(200, json={"items": [], "total": 0})
        if request.method == "DELETE" and path == "/api/v1/calendar/external/accounts/1":
            server_deleted_accounts.append(1)
            return httpx.Response(200, json={"deleted": True})
        if request.method == "DELETE" and path == "/api/v1/calendar/external/bindings/1":
            server_deleted_bindings.append(1)
            return httpx.Response(200, json={"deleted": True})
        return httpx.Response(404, json={"detail": "Not Found"})

    client = _make_server_client(handler)
    local = LocalCalendarService(db_path=tmp_path / "caldav_delete_race.db")
    try:
        async def _track_local_delete_account(account_id: int):
            local_deleted_accounts.append(account_id)
            return {"deleted": True}

        async def _track_local_delete_binding(binding_id: int):
            local_deleted_bindings.append(binding_id)
            return {"deleted": True}

        local.delete_external_calendar_account = _track_local_delete_account  # type: ignore[method-assign]
        local.delete_external_calendar_binding = _track_local_delete_binding  # type: ignore[method-assign]

        server = ServerCalendarService(client=client)
        active_source = {"mode": "server"}
        scope = CalendarScopeService(
            local_service=local,
            server_service=server,
            active_source_provider=lambda: active_source["mode"],
        )

        app = _StyledCalendarTestApp(scope)
        async with app.run_test(size=(140, 42)) as pilot:
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, CalendarScreen)
            await pilot.press("3")
            await _wait_for_condition(
                pilot,
                lambda: any(a.id == 1 for a in screen._sync_accounts),
                "server sync accounts loaded",
            )

            # 1. Account delete confirmation opened in server mode, then flipped to local before confirm
            screen.on_account_action_requested(AccountActionRequested("delete", 1))
            await _wait_for_condition(
                pilot,
                lambda: isinstance(app.screen, ConfirmationDialog),
                "account delete dialog opened",
            )
            dlg_acct = app.screen
            assert isinstance(dlg_acct, ConfirmationDialog)
            active_source["mode"] = "local"
            screen._reset_for_source_change("local")
            dlg_acct.dismiss(True)
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            assert server_deleted_accounts == []
            assert local_deleted_accounts == []

            # 2. Binding delete confirmation opened in server mode, then flipped to local before confirm
            active_source["mode"] = "server"
            screen._reset_for_source_change("server")
            screen.refresh_calendar()
            await _wait_for_condition(
                pilot,
                lambda: any(b.id == 1 for b in screen._sync_bindings),
                "server sync bindings reloaded",
            )
            screen.on_binding_action_requested(BindingActionRequested("delete", 1))
            await _wait_for_condition(
                pilot,
                lambda: isinstance(app.screen, ConfirmationDialog),
                "binding delete dialog opened",
            )
            dlg_bind = app.screen
            assert isinstance(dlg_bind, ConfirmationDialog)
            active_source["mode"] = "local"
            screen._reset_for_source_change("local")
            dlg_bind.dismiss(True)
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            assert server_deleted_bindings == []
            assert local_deleted_bindings == []

            # Direct worker calls with mismatched expected_mode after flip must also no-op
            await calendar_screen_sync_ops.execute_account_action(
                screen, "delete", 1, expected_mode="server"
            )
            await calendar_screen_sync_ops.execute_binding_action(
                screen, "delete", 1, expected_mode="server"
            )
            assert server_deleted_accounts == []
            assert local_deleted_accounts == []
            assert server_deleted_bindings == []
            assert local_deleted_bindings == []

            # 3. Capture real confirmation callbacks while mounted, then fire after unmount
            captured_callbacks: list[object] = []
            orig_push = app.push_screen

            def _capture_push(modal, *args, callback=None, **kwargs):
                captured_callbacks.append(callback)
                return orig_push(modal, *args, callback=callback, **kwargs)

            active_source["mode"] = "server"
            screen._reset_for_source_change("server")
            app.push_screen = _capture_push  # type: ignore[method-assign]
            try:
                screen.on_account_action_requested(AccountActionRequested("delete", 1))
                await pilot.pause()
                await app.pop_screen()
                await pilot.pause()
                screen.on_binding_action_requested(BindingActionRequested("delete", 1))
                await pilot.pause()
                await app.pop_screen()
                await pilot.pause()
            finally:
                app.push_screen = orig_push  # type: ignore[method-assign]

            # Pop CalendarScreen so Textual genuinely unmounts it while the app stays alive
            await app.pop_screen()
            await _wait_for_condition(
                pilot,
                lambda: not screen.is_running,
                "calendar screen stopped running after pop_screen",
            )
            assert screen.is_running is False
            assert len(captured_callbacks) == 2
            for cb in captured_callbacks:
                assert callable(cb)
                cb(True)
            # Direct worker execution while unmounted must also no-op
            await calendar_screen_sync_ops.execute_account_action(
                screen, "delete", 1, expected_mode="server"
            )
            await calendar_screen_sync_ops.execute_binding_action(
                screen, "delete", 1, expected_mode="server"
            )
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
        assert server_deleted_accounts == []
        assert local_deleted_accounts == []
        assert server_deleted_bindings == []
        assert local_deleted_bindings == []
    finally:
        await client.close()
        local.close()
