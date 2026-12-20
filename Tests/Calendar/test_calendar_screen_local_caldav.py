"""Pilot & unit tests for local-mode CalDAV Sync workbench, re-auth modal, and auto-sync-on-open (ADR-414)."""

from __future__ import annotations

import ast
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest
from textual.app import App, ComposeResult
from textual.widgets import Button, Checkbox, Input, Static

from Tests.UI.consolidated_css import CSS_DIR, ConsolidatedCSSApp
from tldw_chatbook.Calendar_Interop import (
    CalendarScopeService,
    LocalCalendarService,
    calendar_config,
)
from tldw_chatbook.Calendar_Interop.caldav_credentials import CalDavCredentialStore
from tldw_chatbook.UI.Calendar.calendar_modals import (
    CalDavAccountModal,
    CalDavBindingModal,
    CalDavReauthModal,
)
from tldw_chatbook.UI.Calendar.calendar_screen import CalendarScreen
from tldw_chatbook.UI.Calendar.calendar_sync_view import (
    AccountActionRequested,
    AutoSyncOnOpenToggled,
    CalendarSyncView,
)
from tldw_chatbook.Utils import egress
from tldw_chatbook.runtime_policy.server_credentials import RECOVERY_SETUP_REQUIRED
from tldw_chatbook.tldw_api.calendar_schemas import (
    CalendarSyncEventResponse,
    ExternalCalendarAccountCreateRequest,
    ExternalCalendarAccountResponse,
    ExternalCalendarBindingResponse,
)

pytestmark = pytest.mark.bootstrap_profile

REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_TEST_DATE = date(2026, 12, 8)


class _InMemoryKeyring:
    def __init__(self) -> None:
        self.values: dict[tuple[str, str], str] = {}

    def set_password(self, service: str, username: str, password: str) -> None:
        self.values[(service, username)] = password

    def get_password(self, service: str, username: str) -> str | None:
        return self.values.get((service, username))

    def delete_password(self, service: str, username: str) -> None:
        self.values.pop((service, username), None)


class _CalendarTestApp(ConsolidatedCSSApp):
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

    def on_mount(self) -> None:
        self.push_screen(
            CalendarScreen(
                scope_service=self.calendar_scope_service,
                initial_date=self.initial_date,
            )
        )


class _ModalHostApp(App):
    def compose(self) -> ComposeResult:
        yield Static("host")


class _RecordingScopeWrapper:
    """Delegate all CalendarScopeService calls while recording explicit mode kwargs."""

    def __init__(self, inner: CalendarScopeService) -> None:
        self._inner = inner
        self.calls: list[tuple[str, str | None]] = []

    @property
    def local_service(self) -> Any:
        return self._inner.local_service

    @property
    def server_service(self) -> Any:
        return self._inner.server_service

    @property
    def active_source_provider(self) -> Any:
        return self._inner.active_source_provider

    def get_capabilities(self, mode: str | None = None) -> list[dict[str, Any]]:
        return self._inner.get_capabilities(mode=mode)

    def __getattr__(self, name: str) -> Any:
        target = getattr(self._inner, name)
        if not callable(target):
            return target

        async def _wrapped(*args: Any, mode: str | None = None, **kwargs: Any) -> Any:
            self.calls.append((name, mode))
            return await target(*args, mode=mode, **kwargs)

        return _wrapped


def _xml_response(status: int, body: str) -> httpx.Response:
    return httpx.Response(
        status,
        content=body.encode("utf-8"),
        headers={"Content-Type": "application/xml; charset=utf-8"},
    )


def _caldav_transport() -> httpx.MockTransport:
    now_dt = datetime.now(timezone.utc)
    dt_start = (now_dt + timedelta(hours=2)).strftime("%Y%m%dT%H%M%SZ")
    dt_end = (now_dt + timedelta(hours=3)).strftime("%Y%m%dT%H%M%SZ")

    ics_body = (
        "BEGIN:VCALENDAR\r\n"
        "VERSION:2.0\r\n"
        "PRODID:-//Test//CalDAV//EN\r\n"
        "BEGIN:VEVENT\r\n"
        "UID:local-ev-1\r\n"
        "SUMMARY:Local CalDAV Standup\r\n"
        f"DTSTART:{dt_start}\r\n"
        f"DTEND:{dt_end}\r\n"
        "END:VEVENT\r\n"
        "END:VCALENDAR\r\n"
    )

    def _handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "PROPFIND" and path == "/dav/":
            depth = request.headers.get("depth", "0")
            if depth == "0":
                return _xml_response(
                    207,
                    """<?xml version="1.0" encoding="utf-8"?>
                    <D:multistatus xmlns:D="DAV:" xmlns:C="urn:ietf:params:xml:ns:caldav">
                      <D:response>
                        <D:href>/dav/</D:href>
                        <D:propstat>
                          <D:prop>
                            <D:current-user-principal><D:href>/dav/principal/</D:href></D:current-user-principal>
                            <D:resourcetype><D:collection/></D:resourcetype>
                          </D:prop>
                          <D:status>HTTP/1.1 200 OK</D:status>
                        </D:propstat>
                      </D:response>
                    </D:multistatus>""",
                )
        if request.method == "PROPFIND" and path == "/dav/principal/":
            return _xml_response(
                207,
                """<?xml version="1.0" encoding="utf-8"?>
                <D:multistatus xmlns:D="DAV:" xmlns:C="urn:ietf:params:xml:ns:caldav">
                  <D:response>
                    <D:href>/dav/principal/</D:href>
                    <D:propstat>
                      <D:prop>
                        <C:calendar-home-set><D:href>/dav/calendars/</D:href></C:calendar-home-set>
                      </D:prop>
                      <D:status>HTTP/1.1 200 OK</D:status>
                    </D:propstat>
                  </D:response>
                </D:multistatus>""",
            )
        if request.method == "PROPFIND" and path == "/dav/calendars/":
            return _xml_response(
                207,
                """<?xml version="1.0" encoding="utf-8"?>
                <D:multistatus xmlns:D="DAV:" xmlns:C="urn:ietf:params:xml:ns:caldav" xmlns:CS="http://calendarserver.org/ns/">
                  <D:response>
                    <D:href>/dav/calendars/work/</D:href>
                    <D:propstat>
                      <D:prop>
                        <D:resourcetype><D:collection/><C:calendar/></D:resourcetype>
                        <D:displayname>Work Remote</D:displayname>
                        <C:supported-calendar-component-set><C:comp name="VEVENT"/></C:supported-calendar-component-set>
                        <CS:getctag>ctag-1</CS:getctag>
                      </D:prop>
                      <D:status>HTTP/1.1 200 OK</D:status>
                    </D:propstat>
                  </D:response>
                </D:multistatus>""",
            )
        if request.method == "PROPFIND" and path == "/dav/calendars/work/":
            return _xml_response(
                207,
                """<?xml version="1.0" encoding="utf-8"?>
                <D:multistatus xmlns:D="DAV:" xmlns:CS="http://calendarserver.org/ns/">
                  <D:response>
                    <D:href>/dav/calendars/work/</D:href>
                    <D:propstat>
                      <D:prop>
                        <CS:getctag>ctag-1</CS:getctag>
                      </D:prop>
                      <D:status>HTTP/1.1 200 OK</D:status>
                    </D:propstat>
                  </D:response>
                </D:multistatus>""",
            )
        if request.method == "REPORT" and path == "/dav/calendars/work/":
            return _xml_response(
                207,
                f"""<?xml version="1.0" encoding="utf-8"?>
                <D:multistatus xmlns:D="DAV:" xmlns:C="urn:ietf:params:xml:ns:caldav">
                  <D:response>
                    <D:href>/dav/calendars/work/ev1.ics</D:href>
                    <D:propstat>
                      <D:prop>
                        <D:getetag>"etag-1"</D:getetag>
                        <C:calendar-data>{ics_body}</C:calendar-data>
                      </D:prop>
                      <D:status>HTTP/1.1 200 OK</D:status>
                    </D:propstat>
                  </D:response>
                </D:multistatus>""",
            )
        return httpx.Response(404)

    return httpx.MockTransport(_handler)


async def _wait_for_condition(pilot, predicate, description: str, steps: int = 80) -> None:
    for _ in range(steps):
        if predicate():
            return
        await pilot.pause(0.02)
    raise AssertionError(f"Timed out waiting for: {description}")


async def _wait_for_screen_type(app: App, pilot, screen_cls: type, steps: int = 60):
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
    await pilot.pause()


@pytest.fixture(autouse=True)
def _isolate_configs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        egress,
        "get_cli_setting",
        lambda section, key=None, default=None: default,
    )
    monkeypatch.setattr(
        calendar_config,
        "get_auto_sync_caldav_on_open",
        lambda default=False: False,
    )


@pytest.mark.asyncio
async def test_local_sync_view_renders_workbench_due_badge_reauth_and_auto_sync_toggle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    saved_prefs: list[bool] = []
    monkeypatch.setattr(
        calendar_config,
        "get_auto_sync_caldav_on_open",
        lambda default=False: False,
    )
    monkeypatch.setattr(
        calendar_config,
        "set_auto_sync_caldav_on_open",
        lambda enabled: saved_prefs.append(bool(enabled)) or True,
    )

    now_iso = datetime.now(timezone.utc).isoformat()
    past_iso = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
    future_iso = (datetime.now(timezone.utc) + timedelta(hours=2)).isoformat()

    local = LocalCalendarService(db_path=tmp_path / "sync_view.db")
    try:
        cal = await local.ensure_default_calendar(timezone="UTC")
        acct_active = local.db.create_external_account(
            provider="caldav",
            display_name="Active Account",
            server_url="https://cal.example.test/dav/",
            username="alice",
            status="active",
        )
        acct_reauth = local.db.create_external_account(
            provider="caldav",
            display_name="Needs Reauth",
            server_url="https://cal2.example.test/dav/",
            username="bob",
            secret_ref=RECOVERY_SETUP_REQUIRED,
            status="active",
        )
        overdue = local.db.create_external_binding(
            account_id=acct_active.id,
            calendar_id=cal.id,
            remote_calendar_id="https://cal.example.test/dav/overdue/",
            remote_display_name="Overdue Calendar",
            sync_enabled=True,
            next_scan_at=past_iso,
        )
        upcoming = local.db.create_external_binding(
            account_id=acct_active.id,
            calendar_id=cal.id,
            remote_calendar_id="https://cal.example.test/dav/upcoming/",
            remote_display_name="Upcoming Calendar",
            sync_enabled=True,
            next_scan_at=future_iso,
        )
        local.db.record_sync_event(
            binding_id=overdue.id,
            account_id=acct_active.id,
            event_type="manual_sync",
            status="succeeded",
            started_at=now_iso,
            finished_at=now_iso,
            items_seen=3,
            items_upserted=2,
            items_tombstoned=1,
        )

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
            await pilot.press("3")
            await _wait_for_condition(
                pilot,
                lambda: (
                    len(screen._sync_accounts) == 2
                    and len(screen._sync_bindings) == 2
                    and len(screen._sync_events) == 1
                ),
                "local CalDAV sync state loaded",
            )
            await pilot.pause()

            sync_view = screen.query_one("#calendar-sync-view", CalendarSyncView)
            header_texts = [
                str(w.render()) for w in sync_view.query(".section-header")
            ]
            assert any("External CalDAV Sync (Local)" in t for t in header_texts)
            assert len(sync_view.query("#calendar-sync-add-account")) == 1
            assert len(sync_view.query("#calendar-sync-local-notice")) == 0

            # Auto-sync checkbox rendered and toggling persists config
            checkbox = sync_view.query_one(
                "#calendar-sync-auto-open-checkbox", Checkbox
            )
            assert "Auto-sync overdue bindings on open" in str(checkbox.label)
            assert checkbox.value is False
            checkbox.value = True
            await pilot.pause()
            assert saved_prefs == [True]

            # Due indicator only on overdue enabled binding
            overdue_text = str(
                sync_view.query_one(
                    f"#calendar-sync-binding-{overdue.id}-summary", Static
                ).render()
            )
            upcoming_text = str(
                sync_view.query_one(
                    f"#calendar-sync-binding-{upcoming.id}-summary", Static
                ).render()
            )
            assert "Due" in overdue_text
            assert "Due" not in upcoming_text

            # Re-auth button appears for reauth_required account, not active account
            assert len(sync_view.query(f"#calendar-sync-account-reauth-{acct_reauth.id}")) == 1
            assert len(sync_view.query(f"#calendar-sync-account-reauth-{acct_active.id}")) == 0

            # Sync event row rendered
            assert len(sync_view.query(".ds-event-row")) >= 1
    finally:
        local.close()


@pytest.mark.asyncio
async def test_local_sync_view_reauth_button_visibility_and_server_mode_hides_local_controls():
    base_account = {
        "tenant_id": "local",
        "user_id": 1,
        "provider": "caldav",
        "display_name": "Test Acct",
        "account_metadata": {"server_url": "https://cal.example.test/dav/"},
        "revoked_at": None,
        "deleted_at": None,
        "created_at": "2026-12-01T00:00:00+00:00",
        "updated_at": "2026-12-01T00:00:00+00:00",
    }
    accounts = [
        ExternalCalendarAccountResponse.model_validate({**base_account, "id": 1, "status": "reauth_required"}),
        ExternalCalendarAccountResponse.model_validate({**base_account, "id": 2, "status": "revoked"}),
        ExternalCalendarAccountResponse.model_validate({**base_account, "id": 3, "status": "error"}),
        ExternalCalendarAccountResponse.model_validate({**base_account, "id": 4, "status": "verified"}),
    ]
    disabled_overdue = ExternalCalendarBindingResponse.model_validate(
        {
            "id": 10,
            "account_id": 1,
            "calendar_id": 1,
            "remote_calendar_id": "https://cal.example.test/dav/c1/",
            "remote_display_name": "Disabled Overdue",
            "sync_enabled": False,
            "sync_interval_minutes": 60,
            "lookback_days": 90,
            "lookahead_days": 365,
            "next_scan_at": "2020-01-01T00:00:00+00:00",
            "created_at": "2026-12-01T00:00:00+00:00",
            "updated_at": "2026-12-01T00:00:00+00:00",
        }
    )
    events: list[object] = []

    class _Host(App):
        def compose(self) -> ComposeResult:
            yield CalendarSyncView(
                source_mode="local",
                accounts=accounts,
                bindings=[disabled_overdue],
                sync_events=[
                    CalendarSyncEventResponse.model_validate(
                        {
                            "id": 1,
                            "binding_id": 10,
                            "account_id": 1,
                            "event_type": "manual_sync",
                            "status": "succeeded",
                            "items_seen": 1,
                            "items_upserted": 1,
                            "items_tombstoned": 0,
                            "created_at": "2026-12-01T00:00:00+00:00",
                        }
                    )
                ],
                id="sync",
            )

        def on_account_action_requested(self, msg: AccountActionRequested) -> None:
            events.append((msg.action, msg.account_id))

        def on_auto_sync_on_open_toggled(self, msg: AutoSyncOnOpenToggled) -> None:
            events.append(("auto_sync", msg.enabled))

    app = _Host()
    async with app.run_test(size=(120, 40)) as pilot:
        view = app.query_one("#sync", CalendarSyncView)
        await pilot.pause()

        for acct_id in (1, 2, 3):
            assert len(view.query(f"#calendar-sync-account-reauth-{acct_id}")) == 1
        assert len(view.query("#calendar-sync-account-reauth-4")) == 0
        # Disabled binding must NOT show Due even if next_scan_at is in the past
        assert "Due" not in str(view.query_one("#calendar-sync-binding-10-summary", Static).render())

        await pilot.click("#calendar-sync-account-reauth-1")
        await pilot.pause()
        assert ("reauth", 1) in events

        # Server mode hides local auto-sync checkbox and Re-auth buttons
        view.update_state(source_mode="server", accounts=accounts, bindings=[disabled_overdue])
        await pilot.pause()
        assert len(view.query("#calendar-sync-auto-open-checkbox")) == 0
        assert len(view.query("#calendar-sync-account-reauth-1")) == 0
        header_texts = [str(w.render()) for w in view.query(".section-header")]
        assert any("External CalDAV Sync (Server)" in t for t in header_texts)


@pytest.mark.asyncio
async def test_local_caldav_full_workbench_flow_uses_local_mode_never_server(
    tmp_path: Path,
):
    keyring = _InMemoryKeyring()
    store = CalDavCredentialStore(keyring_backend=keyring)
    transport = _caldav_transport()
    local = LocalCalendarService(
        db_path=tmp_path / "full_local_caldav.db",
        caldav_credential_store=store,
        caldav_http_client_factory=lambda: httpx.Client(transport=transport),
        caldav_resolver=lambda _host: ["93.184.216.34"],
    )
    try:
        await local.ensure_default_calendar(timezone="UTC")
        inner_scope = CalendarScopeService(
            local_service=local,
            server_service=None,
            active_source_provider=lambda: "local",
        )
        scope = _RecordingScopeWrapper(inner_scope)
        app = _CalendarTestApp(scope)  # type: ignore[arg-type]
        async with app.run_test(size=(140, 42)) as pilot:
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, CalendarScreen)

            await pilot.press("3")
            await _wait_for_condition(
                pilot,
                lambda: (
                    screen.view_mode == "sync"
                    and len(screen.query("#calendar-sync-add-account")) == 1
                ),
                "local Sync workbench rendered",
            )

            # 1. Add account in local mode
            await pilot.click("#calendar-sync-add-account")
            acct_modal = await _wait_for_screen_type(app, pilot, CalDavAccountModal)
            pw_input = acct_modal.query_one("#calendar-caldav-password", Input)
            assert "os keyring" in pw_input.placeholder.lower()
            assert len(acct_modal.query("#calendar-caldav-transport-warning")) == 0
            acct_modal.query_one("#calendar-caldav-name", Input).value = "Work CalDAV"
            acct_modal.query_one("#calendar-caldav-url", Input).value = "https://cal.example.test/dav/"
            acct_modal.query_one("#calendar-caldav-username", Input).value = "alice"
            pw_input.value = "super-secret-app-pw"
            await _submit_modal(pilot, acct_modal)
            await _wait_for_condition(
                pilot,
                lambda: (
                    len(screen._sync_accounts) == 1
                    and not any(w.is_running for w in app.workers)
                ),
                "local CalDAV account created",
            )
            acct_id = screen._sync_accounts[0].id
            assert pw_input.value == ""

            # 2. Discover remote calendars
            discover_btn = screen.query_one(f"#calendar-sync-account-discover-{acct_id}", Button)
            discover_btn.scroll_visible(animate=False)
            await pilot.pause()
            await pilot.click(f"#calendar-sync-account-discover-{acct_id}")
            await _wait_for_condition(
                pilot,
                lambda: (
                    acct_id in screen._discovered_by_account
                    and not any(w.is_running for w in app.workers)
                    and len(screen.query(f"#calendar-sync-bind-{acct_id}-0")) == 1
                ),
                "remote calendars discovered in local mode",
            )

            # 3. Bind remote calendar
            bind_btn = screen.query_one(f"#calendar-sync-bind-{acct_id}-0", Button)
            bind_btn.scroll_visible(animate=False)
            await pilot.pause()
            await pilot.click(f"#calendar-sync-bind-{acct_id}-0")
            bind_modal = await _wait_for_screen_type(app, pilot, CalDavBindingModal)
            await _submit_modal(pilot, bind_modal)
            await _wait_for_condition(
                pilot,
                lambda: (
                    len(screen._sync_bindings) == 1
                    and not any(w.is_running for w in app.workers)
                ),
                "local CalDAV binding created",
            )
            binding_id = screen._sync_bindings[0].id

            # 4. Sync Now
            sync_btn = screen.query_one(f"#calendar-sync-binding-sync-{binding_id}", Button)
            sync_btn.scroll_visible(animate=False)
            await pilot.pause()
            await pilot.click(f"#calendar-sync-binding-sync-{binding_id}")
            await _wait_for_condition(
                pilot,
                lambda: (
                    len(screen._sync_events) >= 1
                    and not any(w.is_running for w in app.workers)
                ),
                "local CalDAV sync completed and event logged",
            )

        # Every single scope call used mode="local" (never hardcoded "server")
        assert scope.calls
        for op_name, mode in scope.calls:
            assert mode == "local", f"{op_name} called with mode={mode!r}, expected 'local'"
        called_ops = {op for op, _ in scope.calls}
        assert {
            "create_external_calendar_account",
            "discover_external_calendars",
            "create_external_calendar_binding",
            "trigger_external_calendar_sync",
        }.issubset(called_ops)

        # Confirm event actually landed in local SQLite DB
        items = local.db.list_items_in_window(
            calendar_ids=None,
            window_start=(datetime.now(timezone.utc) - timedelta(days=1)).isoformat(),
            window_end=(datetime.now(timezone.utc) + timedelta(days=2)).isoformat(),
        )
        assert any(it.title == "Local CalDAV Standup" and it.provider_owned for it in items)
    finally:
        local.close()


@pytest.mark.asyncio
async def test_reauth_modal_masks_clears_secrets_and_updates_local_credentials(
    tmp_path: Path,
):
    keyring = _InMemoryKeyring()
    store = CalDavCredentialStore(keyring_backend=keyring)
    local = LocalCalendarService(
        db_path=tmp_path / "reauth.db",
        caldav_credential_store=store,
        caldav_resolver=lambda _host: ["93.184.216.34"],
    )
    try:
        acct = local.db.create_external_account(
            provider="caldav",
            display_name="Recovered Account",
            server_url="https://cal.example.test/dav/",
            username="alice@example.test",
            secret_ref=RECOVERY_SETUP_REQUIRED,
            status="active",
        )
        inner_scope = CalendarScopeService(
            local_service=local,
            server_service=None,
            active_source_provider=lambda: "local",
        )
        scope = _RecordingScopeWrapper(inner_scope)
        app = _CalendarTestApp(scope)  # type: ignore[arg-type]
        async with app.run_test(size=(140, 42)) as pilot:
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, CalendarScreen)
            await pilot.press("3")
            await _wait_for_condition(
                pilot,
                lambda: len(screen.query(f"#calendar-sync-account-reauth-{acct.id}")) == 1,
                "Re-auth button rendered",
            )

            # First open & cancel via Escape -> secrets masked and cleared
            await pilot.click(f"#calendar-sync-account-reauth-{acct.id}")
            modal = await _wait_for_screen_type(app, pilot, CalDavReauthModal)
            assert modal.query_one("#calendar-reauth-url", Input).value == "https://cal.example.test/dav/"
            assert modal.query_one("#calendar-reauth-username", Input).value == "alice@example.test"
            pw = modal.query_one("#calendar-reauth-password", Input)
            tok = modal.query_one("#calendar-reauth-token", Input)
            assert pw.password is True
            assert tok.password is True
            pw.value = "ephemeral-cancel-secret"
            tok.value = "ephemeral-cancel-token"
            snap = modal._snapshot_state()
            assert "ephemeral-cancel-secret" not in repr(snap)
            assert "ephemeral-cancel-token" not in repr(snap)
            await pilot.press("escape")
            await _wait_for_screen_type(app, pilot, CalendarScreen)
            assert pw.value == ""
            assert tok.value == ""

            # Second open -> empty submit refused inline, valid submit updates credentials
            await pilot.click(f"#calendar-sync-account-reauth-{acct.id}")
            modal2 = await _wait_for_screen_type(app, pilot, CalDavReauthModal)
            await _submit_modal(pilot, modal2)
            assert app.screen is modal2
            assert str(modal2.query_one("#calendar-reauth-error", Static).render()).strip() != ""

            pw2 = modal2.query_one("#calendar-reauth-password", Input)
            pw2.value = "rotated-app-password"
            await _submit_modal(pilot, modal2)
            await _wait_for_condition(
                pilot,
                lambda: (
                    any(op == "update_external_calendar_account_credentials" for op, _ in scope.calls)
                    and not any(w.is_running for w in app.workers)
                ),
                "re-auth credentials updated",
            )
            assert pw2.value == ""

        reauth_calls = [
            mode for op, mode in scope.calls if op == "update_external_calendar_account_credentials"
        ]
        assert reauth_calls == ["local"]

        updated = local.db.get_external_account(acct.id)
        assert updated.secret_ref is not None
        assert updated.secret_ref != RECOVERY_SETUP_REQUIRED
        loaded = store.load_credentials(updated.secret_ref)
        assert loaded is not None
        assert loaded.secret == "rotated-app-password"
    finally:
        local.close()


@pytest.mark.asyncio
async def test_caldav_account_modal_local_http_allowlist_and_binding_empty_copy(
    monkeypatch: pytest.MonkeyPatch,
):
    # Not allowlisted: http:// refused in local mode, no server transport warning shown
    monkeypatch.setattr(
        egress,
        "get_cli_setting",
        lambda section, key=None, default=None: default,
    )
    results_refused: list[object] = []
    app1 = _ModalHostApp()
    async with app1.run_test() as pilot:
        m = CalDavAccountModal(
            source_mode="local",
            server_base_url="http://remote-server.example.test:8000",
        )
        app1.push_screen(m, callback=results_refused.append)
        await pilot.pause()
        assert len(m.query("#calendar-caldav-transport-warning")) == 0
        assert "os keyring" in m.query_one("#calendar-caldav-password", Input).placeholder.lower()
        m.query_one("#calendar-caldav-name", Input).value = "LAN Radicale"
        m.query_one("#calendar-caldav-url", Input).value = "http://127.0.0.1:5232/dav/"
        await _submit_modal(pilot, m)
        assert results_refused == []
        assert app1.screen is m
        assert "https://" in str(m.query_one("#calendar-caldav-error", Static).render()).lower()

    # Allowlisted host: http:// accepted in local mode
    monkeypatch.setattr(
        egress,
        "get_cli_setting",
        lambda section, key=None, default=None: ["127.0.0.1"]
        if (section, key) == ("web_security", "allowed_hosts")
        else default,
    )
    results_allowed: list[object] = []
    app2 = _ModalHostApp()
    async with app2.run_test() as pilot:
        m2 = CalDavAccountModal(source_mode="local")
        app2.push_screen(m2, callback=results_allowed.append)
        await pilot.pause()
        m2.query_one("#calendar-caldav-name", Input).value = "LAN Radicale"
        m2.query_one("#calendar-caldav-url", Input).value = "http://127.0.0.1:5232/dav/"
        await _submit_modal(pilot, m2)
    assert len(results_allowed) == 1
    assert isinstance(results_allowed[0], ExternalCalendarAccountCreateRequest)
    assert results_allowed[0].server_url == "http://127.0.0.1:5232/dav/"

    # CalDavBindingModal empty-calendar error copy is mode-neutral
    app3 = _ModalHostApp()
    async with app3.run_test() as pilot:
        mb = CalDavBindingModal(
            account_id=1,
            remote_calendar_id="https://cal.example.test/dav/work/",
            calendars=[],
        )
        app3.push_screen(mb)
        await pilot.pause()
        await _submit_modal(pilot, mb)
        err_text = str(mb.query_one("#calendar-binding-error", Static).render())
        assert err_text == "Create a calendar before binding a remote calendar."


@pytest.mark.asyncio
async def test_auto_sync_on_open_disabled_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    calls: list[str] = []
    local = LocalCalendarService(db_path=tmp_path / "autosync_off.db")
    try:
        monkeypatch.setattr(
            local,
            "sync_due_external_bindings",
            lambda reason="auto_sync_on_open": calls.append(reason) or [],
        )
        monkeypatch.setattr(
            calendar_config,
            "get_auto_sync_caldav_on_open",
            lambda default=False: False,
        )
        scope = CalendarScopeService(
            local_service=local,
            server_service=None,
            active_source_provider=lambda: "local",
        )
        app = _CalendarTestApp(scope)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert calls == []
    finally:
        local.close()


@pytest.mark.asyncio
async def test_auto_sync_on_open_runs_once_when_enabled_and_zero_timers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from tldw_chatbook.tldw_api.calendar_schemas import CalendarSyncTriggerResponse

    calls: list[str] = []
    local = LocalCalendarService(db_path=tmp_path / "autosync_on.db")
    try:
        monkeypatch.setattr(
            local,
            "sync_due_external_bindings",
            lambda reason="auto_sync_on_open": (
                calls.append(reason)
                or [CalendarSyncTriggerResponse(binding_id=1, queued=False, status="succeeded")]
            ),
        )
        monkeypatch.setattr(
            calendar_config,
            "get_auto_sync_caldav_on_open",
            lambda default=False: True,
        )
        scope = CalendarScopeService(
            local_service=local,
            server_service=None,
            active_source_provider=lambda: "local",
        )
        app = _CalendarTestApp(scope)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            await _wait_for_condition(
                pilot,
                lambda: calls == ["auto_sync_on_open"],
                "auto_sync_on_open executed once on mount",
            )
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert calls == ["auto_sync_on_open"]

            # Resume triggers one more non-blocking check
            screen = app.screen
            assert isinstance(screen, CalendarScreen)
            screen.on_screen_resume()
            await _wait_for_condition(
                pilot,
                lambda: len(calls) == 2,
                "auto_sync_on_open executed once on resume",
            )
            await app.workers.wait_for_complete()
            assert calls == ["auto_sync_on_open", "auto_sync_on_open"]
    finally:
        local.close()

    # Zero repeating timers anywhere under UI/Calendar/ (ADR-299 / ADR-386)
    cal_ui_dir = REPO_ROOT / "tldw_chatbook" / "UI" / "Calendar"
    for py_file in sorted(cal_ui_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in {"set_interval", "set_timer"}
            ):
                raise AssertionError(
                    f"Forbidden timer call '{node.func.attr}' in {py_file.name}:{node.lineno}"
                )


@pytest.mark.asyncio
async def test_auto_sync_toggle_reverts_checkbox_when_persist_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    saved_calls: list[bool] = []
    persisted = False
    monkeypatch.setattr(
        calendar_config,
        "get_auto_sync_caldav_on_open",
        lambda default=False: persisted,
    )
    monkeypatch.setattr(
        calendar_config,
        "set_auto_sync_caldav_on_open",
        lambda enabled: saved_calls.append(bool(enabled)) or False,
    )
    local = LocalCalendarService(db_path=tmp_path / "autosync_revert.db")
    try:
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
            await pilot.press("3")
            await _wait_for_condition(
                pilot,
                lambda: len(screen.query("#calendar-sync-auto-open-checkbox")) == 1,
                "auto-sync checkbox rendered",
            )
            sync_view = screen.query_one("#calendar-sync-view", CalendarSyncView)
            checkbox = sync_view.query_one("#calendar-sync-auto-open-checkbox", Checkbox)
            assert checkbox.value is False

            # Toggle False -> True with failing persistence reverts cleanly without looping
            checkbox.value = True
            await pilot.pause()
            assert saved_calls == [True]
            assert checkbox.value is False
            assert sync_view._auto_sync_on_open is False
            assert screen._auto_sync_on_open is False

            # Reverse direction: persisted True, toggle True -> False fails -> reverts to True
            persisted = True
            screen._auto_sync_on_open = True
            sync_view.set_auto_sync_on_open(True)
            await pilot.pause()
            saved_calls.clear()
            checkbox.value = False
            await pilot.pause()
            assert saved_calls == [False]
            assert checkbox.value is True
            assert sync_view._auto_sync_on_open is True
            assert screen._auto_sync_on_open is True
    finally:
        local.close()


@pytest.mark.asyncio
async def test_auto_sync_on_open_overlapping_resume_refresh_error_and_server_noop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import threading
    from types import SimpleNamespace

    from tldw_chatbook.tldw_api.calendar_schemas import CalendarSyncTriggerResponse

    started = threading.Event()
    release = threading.Event()
    calls: list[str] = []
    mode_ref = {"mode": "local"}
    should_fail = {"flag": False}

    def _fake_sync(reason: str = "auto_sync_on_open"):
        calls.append(reason)
        if should_fail["flag"]:
            raise RuntimeError("secret-token-leak")
        if len(calls) == 1:
            started.set()
            assert release.wait(timeout=5.0)
        return [CalendarSyncTriggerResponse(binding_id=1, queued=False, status="succeeded")]

    local = LocalCalendarService(db_path=tmp_path / "autosync_guard.db")
    try:
        monkeypatch.setattr(local, "sync_due_external_bindings", _fake_sync)
        monkeypatch.setattr(
            calendar_config,
            "get_auto_sync_caldav_on_open",
            lambda default=False: True,
        )
        fake_server = SimpleNamespace(client=object())
        scope = CalendarScopeService(
            local_service=local,
            server_service=fake_server,  # type: ignore[arg-type]
            active_source_provider=lambda: mode_ref["mode"],
        )
        app = _CalendarTestApp(scope)
        async with app.run_test(size=(120, 36)) as pilot:
            screen = app.screen
            assert isinstance(screen, CalendarScreen)
            await _wait_for_condition(
                pilot,
                started.is_set,
                "first auto-sync worker started",
            )
            refresh_count = 0
            orig_refresh = screen.refresh_calendar

            def _counting_refresh() -> None:
                nonlocal refresh_count
                refresh_count += 1
                orig_refresh()

            monkeypatch.setattr(screen, "refresh_calendar", _counting_refresh)

            # Overlapping resume calls while worker thread is blocked must be ignored
            screen.on_screen_resume()
            screen.on_screen_resume()
            await pilot.pause(0.05)
            assert len(calls) == 1
            assert getattr(screen, "_auto_sync_in_flight", False) is True

            # Release first sync -> triggers exactly one refresh for non-empty outcome
            refresh_before_release = refresh_count
            release.set()
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert len(calls) == 1
            assert getattr(screen, "_auto_sync_in_flight", False) is False
            assert refresh_count - refresh_before_release == 1

            # Unexpected error does not crash screen and redacts raw exception text
            toasts: list[str] = []
            orig_notify = screen.notify
            monkeypatch.setattr(
                screen,
                "notify",
                lambda message, *args, **kwargs: (
                    toasts.append(str(message)) or orig_notify(message, *args, **kwargs)
                ),
            )
            should_fail["flag"] = True
            screen.on_screen_resume()
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert len(calls) == 2
            assert getattr(screen, "_auto_sync_in_flight", False) is False
            assert any("RuntimeError" in t for t in toasts)
            assert all("secret-token-leak" not in t for t in toasts)

            # Server mode never invokes local sync_due_external_bindings
            mode_ref["mode"] = "server"
            screen.on_screen_resume()
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert len(calls) == 2
    finally:
        release.set()
        local.close()


@pytest.mark.asyncio
async def test_execute_account_action_delete_ignores_result_after_mode_switch() -> None:
    from types import SimpleNamespace

    from tldw_chatbook.UI.Calendar.calendar_screen_sync_ops import (
        execute_account_action,
        execute_binding_action,
        run_auto_sync_due_bindings,
    )

    server_acct = ExternalCalendarAccountResponse(
        id=42,
        tenant_id="tenant-s",
        user_id=1,
        provider="caldav",
        display_name="Server Account 42",
        account_metadata={},
        status="active",
        created_at="2026-12-01T00:00:00+00:00",
        updated_at="2026-12-01T00:00:00+00:00",
    )
    server_discovered = [object()]
    mode_ref = {"mode": "local"}
    notifications: list[str] = []
    errors: list[Exception] = []
    refreshes = 0

    class _FakeScreen:
        is_mounted = True
        _sync_accounts = [server_acct]
        _discovered_by_account = {42: server_discovered}
        _auto_sync_in_flight = False

        def _effective_source_mode(self) -> str:
            return mode_ref["mode"]

        def _get_scope_service(self):
            return scope

        def notify(self, msg: str, *args, **kwargs) -> None:
            notifications.append(str(msg))

        def refresh_calendar(self) -> None:
            nonlocal refreshes
            refreshes += 1

        def _handle_operation_error(self, exc: Exception) -> None:
            errors.append(exc)

    class _FlipScope:
        async def delete_external_calendar_account(self, account_id: int, *, mode: str):
            assert mode == "local"
            mode_ref["mode"] = "server"
            return SimpleNamespace(deleted=True)

        async def enable_external_calendar_binding(self, binding_id: int, *, mode: str):
            assert mode == "local"
            mode_ref["mode"] = "server"
            return SimpleNamespace(id=binding_id)

        def sync_due_external_bindings(self, reason: str = "auto_sync_on_open"):
            mode_ref["mode"] = "server"
            raise RuntimeError("boom-after-switch")

        @property
        def local_service(self):
            return self

    scope = _FlipScope()
    screen = _FakeScreen()

    await execute_account_action(screen, "delete", 42)  # type: ignore[arg-type]
    assert screen._sync_accounts == [server_acct]
    assert screen._discovered_by_account == {42: server_discovered}
    assert notifications == []
    assert refreshes == 0

    mode_ref["mode"] = "local"
    await execute_binding_action(screen, "enable", 7)  # type: ignore[arg-type]
    assert notifications == []
    assert refreshes == 0

    mode_ref["mode"] = "local"
    await run_auto_sync_due_bindings(screen)  # type: ignore[arg-type]
    assert notifications == []
    assert errors == []
    assert screen._auto_sync_in_flight is False
