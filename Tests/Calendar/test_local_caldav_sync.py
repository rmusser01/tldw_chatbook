"""End-to-end tests for local-mode CalDAV sync, scope routing, and config defaults (ADR-415)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import subprocess
import sys

import httpx
import pytest

from tldw_chatbook.Calendar_Interop import (
    CalendarBackend,
    CalendarScopeService,
    LocalCalendarService,
    ServerCalendarService,
)
from tldw_chatbook.Calendar_Interop.caldav_credentials import (
    CALENDAR_CALDAV_KEYRING_SERVICE,
    CalDavCredentialStore,
)
from tldw_chatbook.Calendar_Interop.caldav_protocol import CalDavFetchOutcome
from tldw_chatbook.Calendar_Interop.errors import (
    CalendarNotFound,
    CalendarReadOnlyError,
    CalendarSyncError,
    CalendarValidationError,
)
from tldw_chatbook.Utils import egress
from tldw_chatbook.runtime_policy.server_credentials import RECOVERY_SETUP_REQUIRED
from tldw_chatbook.runtime_policy.unsupported_capabilities import (
    validate_unsupported_capability_report,
)
from tldw_chatbook.tldw_api.calendar_schemas import (
    CalDavAccountVerifyRequest,
    CalendarCreateRequest,
    CalendarItemCopyRequest,
    CalendarItemUpdateRequest,
    CalendarSyncTriggerRequest,
    ExternalCalendarAccountCreateRequest,
    ExternalCalendarBindingCreateRequest,
    ExternalCalendarBindingUpdateRequest,
)


@pytest.fixture(autouse=True)
def _isolate_egress_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        egress,
        "get_cli_setting",
        lambda section, key=None, default=None: default,
    )


class _InMemoryKeyring:
    def __init__(self) -> None:
        self.values: dict[tuple[str, str], str] = {}

    def set_password(self, service: str, username: str, password: str) -> None:
        self.values[(service, username)] = password

    def get_password(self, service: str, username: str) -> str | None:
        return self.values.get((service, username))

    def delete_password(self, service: str, username: str) -> None:
        self.values.pop((service, username), None)


def _xml_response(status: int, body: str) -> httpx.Response:
    return httpx.Response(
        status,
        content=body.encode("utf-8"),
        headers={"Content-Type": "application/xml; charset=utf-8"},
    )


def _make_ics(
    uid: str,
    summary: str,
    dtstart: str,
    dtend: str,
    *,
    location: str = "",
    rrule: str | None = None,
) -> str:
    lines = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        "PRODID:-//Test//CalDAV//EN",
        "BEGIN:VEVENT",
        f"UID:{uid}",
        f"SUMMARY:{summary}",
        f"DTSTART:{dtstart}",
        f"DTEND:{dtend}",
    ]
    if location:
        lines.append(f"LOCATION:{location}")
    if rrule:
        lines.append(f"RRULE:{rrule}")
    lines.extend(["END:VEVENT", "END:VCALENDAR"])
    return "\r\n".join(lines) + "\r\n"


class _FakeCalDavServer:
    """Stateful MockTransport backing one CalDAV server with mutable ctag/events."""

    def __init__(self, *, base_url: str = "https://cal.example.test") -> None:
        self.base_url = base_url.rstrip("/")
        self.principal_path = "/dav/principals/alice/"
        self.home_path = "/dav/calendars/alice/"
        self.calendar_path = "/dav/calendars/alice/work/"
        self.calendar_url = f"{self.base_url}{self.calendar_path}"
        self.expected_user = "alice"
        self.expected_password = "super-secret-password-98765"
        self.ctag = "ctag-v1"
        self.force_multiget = False
        self.fail_report_status: int | None = None
        # href -> (etag, ics_text)
        self.resources: dict[str, tuple[str, str]] = {}
        self.requests: list[tuple[str, str, str]] = []

    def _authorized(self, request: httpx.Request) -> bool:
        auth = request.headers.get("authorization")
        if not auth:
            return False
        import base64

        expected = base64.b64encode(
            f"{self.expected_user}:{self.expected_password}".encode("utf-8")
        ).decode("ascii")
        return auth == f"Basic {expected}"

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = request.content.decode("utf-8", errors="replace")
        depth = request.headers.get("depth", "")
        self.requests.append((request.method, request.url.path, body))

        if not self._authorized(request):
            return httpx.Response(401, content=b"Unauthorized")

        if request.method == "PROPFIND" and request.url.path == "/dav/":
            if "calendar-home-set" in body:
                return _xml_response(
                    207,
                    f"""<?xml version="1.0" encoding="utf-8"?>
                    <d:multistatus xmlns:d="DAV:" xmlns:c="urn:ietf:params:xml:ns:caldav">
                      <d:response>
                        <d:href>/dav/</d:href>
                        <d:propstat>
                          <d:prop>
                            <d:resourcetype><d:collection/></d:resourcetype>
                            <d:current-user-principal><d:href>{self.principal_path}</d:href></d:current-user-principal>
                          </d:prop>
                          <d:status>HTTP/1.1 200 OK</d:status>
                        </d:propstat>
                      </d:response>
                    </d:multistatus>""",
                )
            return _xml_response(
                207,
                f"""<?xml version="1.0" encoding="utf-8"?>
                <d:multistatus xmlns:d="DAV:">
                  <d:response>
                    <d:href>/dav/</d:href>
                    <d:propstat>
                      <d:prop>
                        <d:current-user-principal><d:href>{self.principal_path}</d:href></d:current-user-principal>
                        <d:resourcetype><d:collection/></d:resourcetype>
                      </d:prop>
                      <d:status>HTTP/1.1 200 OK</d:status>
                    </d:propstat>
                  </d:response>
                </d:multistatus>""",
            )

        if request.method == "PROPFIND" and request.url.path == self.principal_path:
            return _xml_response(
                207,
                f"""<?xml version="1.0" encoding="utf-8"?>
                <d:multistatus xmlns:d="DAV:" xmlns:c="urn:ietf:params:xml:ns:caldav">
                  <d:response>
                    <d:href>{self.principal_path}</d:href>
                    <d:propstat>
                      <d:prop>
                        <c:calendar-home-set><d:href>{self.home_path}</d:href></c:calendar-home-set>
                      </d:prop>
                      <d:status>HTTP/1.1 200 OK</d:status>
                    </d:propstat>
                  </d:response>
                </d:multistatus>""",
            )

        if request.method == "PROPFIND" and request.url.path == self.home_path:
            return _xml_response(
                207,
                f"""<?xml version="1.0" encoding="utf-8"?>
                <d:multistatus xmlns:d="DAV:" xmlns:c="urn:ietf:params:xml:ns:caldav" xmlns:cs="http://calendarserver.org/ns/">
                  <d:response>
                    <d:href>{self.home_path}</d:href>
                    <d:propstat>
                      <d:prop><d:resourcetype><d:collection/></d:resourcetype></d:prop>
                      <d:status>HTTP/1.1 200 OK</d:status>
                    </d:propstat>
                  </d:response>
                  <d:response>
                    <d:href>{self.calendar_path}</d:href>
                    <d:propstat>
                      <d:prop>
                        <d:resourcetype><d:collection/><c:calendar/></d:resourcetype>
                        <d:displayname>Work</d:displayname>
                        <c:supported-calendar-component-set><c:comp name="VEVENT"/></c:supported-calendar-component-set>
                        <cs:getctag>{self.ctag}</cs:getctag>
                      </d:prop>
                      <d:status>HTTP/1.1 200 OK</d:status>
                    </d:propstat>
                  </d:response>
                </d:multistatus>""",
            )

        if request.method == "PROPFIND" and request.url.path == self.calendar_path:
            if "getctag" in body and depth == "0":
                return _xml_response(
                    207,
                    f"""<?xml version="1.0" encoding="utf-8"?>
                    <d:multistatus xmlns:d="DAV:" xmlns:cs="http://calendarserver.org/ns/">
                      <d:response>
                        <d:href>{self.calendar_path}</d:href>
                        <d:propstat>
                          <d:prop><cs:getctag>{self.ctag}</cs:getctag></d:prop>
                          <d:status>HTTP/1.1 200 OK</d:status>
                        </d:propstat>
                      </d:response>
                    </d:multistatus>""",
                )
            if "getetag" in body and depth == "1":
                nodes = [
                    f"""<d:response>
                          <d:href>{self.calendar_path}</d:href>
                          <d:propstat>
                            <d:prop><d:resourcetype><d:collection/></d:resourcetype></d:prop>
                            <d:status>HTTP/1.1 200 OK</d:status>
                          </d:propstat>
                        </d:response>"""
                ]
                for href, (etag, _ics) in self.resources.items():
                    nodes.append(
                        f"""<d:response>
                              <d:href>{href}</d:href>
                              <d:propstat>
                                <d:prop><d:resourcetype/><d:getetag>{etag}</d:getetag></d:prop>
                                <d:status>HTTP/1.1 200 OK</d:status>
                              </d:propstat>
                            </d:response>"""
                    )
                return _xml_response(
                    207,
                    '<?xml version="1.0" encoding="utf-8"?><d:multistatus xmlns:d="DAV:">'
                    + "".join(nodes)
                    + "</d:multistatus>",
                )

        if request.method == "REPORT" and request.url.path == self.calendar_path:
            if self.fail_report_status is not None:
                return httpx.Response(self.fail_report_status, content=b"Server error")
            if "calendar-query" in body and self.force_multiget:
                return httpx.Response(501, content=b"Not Implemented")
            if "calendar-multiget" in body:
                import xml.etree.ElementTree as ET

                root = ET.fromstring(body)
                requested_hrefs = [
                    el.text for el in root.findall("{DAV:}href") if el.text
                ]
                nodes = []
                for href in requested_hrefs:
                    if href not in self.resources:
                        continue
                    etag, ics = self.resources[href]
                    nodes.append(
                        f"""<d:response>
                              <d:href>{href}</d:href>
                              <d:propstat>
                                <d:prop>
                                  <d:getetag>{etag}</d:getetag>
                                  <c:calendar-data>{ics}</c:calendar-data>
                                </d:prop>
                                <d:status>HTTP/1.1 200 OK</d:status>
                              </d:propstat>
                            </d:response>"""
                    )
                return _xml_response(
                    207,
                    '<?xml version="1.0" encoding="utf-8"?>'
                    '<d:multistatus xmlns:d="DAV:" xmlns:c="urn:ietf:params:xml:ns:caldav">'
                    + "".join(nodes)
                    + "</d:multistatus>",
                )
            nodes = []
            for href, (etag, ics) in self.resources.items():
                nodes.append(
                    f"""<d:response>
                          <d:href>{href}</d:href>
                          <d:propstat>
                            <d:prop>
                              <d:getetag>{etag}</d:getetag>
                              <c:calendar-data>{ics}</c:calendar-data>
                            </d:prop>
                            <d:status>HTTP/1.1 200 OK</d:status>
                          </d:propstat>
                        </d:response>"""
                )
            return _xml_response(
                207,
                '<?xml version="1.0" encoding="utf-8"?>'
                '<d:multistatus xmlns:d="DAV:" xmlns:c="urn:ietf:params:xml:ns:caldav">'
                + "".join(nodes)
                + "</d:multistatus>",
            )

        return httpx.Response(404, content=b"Not Found")


def _build_env(tmp_path: Path, server: _FakeCalDavServer):
    keyring = _InMemoryKeyring()
    store = CalDavCredentialStore(keyring_backend=keyring)
    transport = httpx.MockTransport(server.handler)
    db_path = tmp_path / "local_cal.db"
    local = LocalCalendarService(
        db_path=db_path,
        caldav_credential_store=store,
        caldav_http_client_factory=lambda: httpx.Client(transport=transport),
        caldav_resolver=lambda _host: ["93.184.216.34"],
    )
    scope = CalendarScopeService(
        local_service=local,
        server_service=ServerCalendarService(client=None),
        active_source_provider=lambda: "local",
    )
    return db_path, keyring, store, local, scope


@pytest.mark.asyncio
async def test_full_local_caldav_lifecycle_and_secret_hygiene(tmp_path: Path) -> None:
    server = _FakeCalDavServer()
    server.resources = {
        "/dav/calendars/alice/work/ev1.ics": (
            '"etag-1"',
            _make_ics(
                "uid-1",
                "Sprint Planning",
                "20261221T150000Z",
                "20261221T160000Z",
                location="Room A",
                rrule="FREQ=WEEKLY;COUNT=4",
            ),
        ),
        "/dav/calendars/alice/work/ev2.ics": (
            '"etag-2"',
            _make_ics(
                "uid-2",
                "One-off Review",
                "20261222T100000Z",
                "20261222T110000Z",
            ),
        ),
    }
    db_path, keyring, _store, local, scope = _build_env(tmp_path, server)
    try:
        # Capabilities: external sync is now supported locally; memberships remain server-only.
        caps = scope.get_capabilities(mode=CalendarBackend.LOCAL)
        assert validate_unsupported_capability_report(caps) == caps
        by_id = {c["operation_id"]: c for c in caps}
        assert "calendar.external_sync.local" not in by_id
        assert by_id["calendar.memberships.local"]["reason_code"] == "not_implemented_locally"

        local_cal = await scope.create_calendar(
            CalendarCreateRequest(name="Work Local", timezone="UTC")
        )

        # verify_before_create=True failure leaves DB and keyring untouched.
        with pytest.raises(CalendarSyncError):
            await scope.create_external_calendar_account(
                ExternalCalendarAccountCreateRequest(
                    provider="caldav",
                    display_name="Bad Auth",
                    server_url="https://cal.example.test/dav/",
                    username="alice",
                    password="wrong-password",
                    verify_before_create=True,
                )
            )
        assert (await scope.list_external_calendar_accounts()).total == 0
        assert keyring.values == {}

        # verify_before_create=True success stores secret only in keyring.
        secret_pw = server.expected_password
        acct = await scope.create_external_calendar_account(
            ExternalCalendarAccountCreateRequest(
                provider="caldav",
                display_name="Fastmail Work",
                server_url="https://cal.example.test/dav/",
                username="alice",
                password=secret_pw,
                account_metadata={"note": "primary", "password": "should-be-stripped"},
                verify_before_create=True,
            )
        )
        assert acct.status == "verified"
        assert acct.account_metadata is not None
        assert acct.account_metadata.get("server_url") == "https://cal.example.test/dav/"
        assert acct.account_metadata.get("username") == "alice"
        assert "password" not in acct.account_metadata
        assert secret_pw not in acct.model_dump_json()
        assert secret_pw not in repr(acct)
        assert len(keyring.values) == 1

        # verify_before_create=False creates an active account.
        acct2 = await scope.create_external_calendar_account(
            ExternalCalendarAccountCreateRequest(
                provider="caldav",
                display_name="Second Unverified",
                server_url="https://cal.example.test/dav/",
                username="alice",
                password=secret_pw,
                verify_before_create=False,
            )
        )
        assert acct2.status == "active"

        # Verify SQLite file bytes never contain the plaintext password.
        db_bytes = db_path.read_bytes()
        assert secret_pw.encode("utf-8") not in db_bytes
        assert b"wrong-password" not in db_bytes

        # List / verify / discover.
        listed_accts = await scope.list_external_calendar_accounts()
        assert listed_accts.total == 2
        verified = await scope.verify_external_calendar_account(acct.id)
        assert verified.verified is True
        discovered = await scope.discover_external_calendars(acct.id)
        assert len(discovered.items) == 1
        remote_cal = discovered.items[0]
        assert remote_cal.remote_calendar_id == server.calendar_url
        assert remote_cal.remote_display_name == "Work"

        # Binding lifecycle.
        binding = await scope.create_external_calendar_binding(
            ExternalCalendarBindingCreateRequest(
                account_id=acct.id,
                calendar_id=local_cal.id,
                remote_calendar_id=remote_cal.remote_calendar_id,
                remote_display_name=remote_cal.remote_display_name,
                sync_enabled=True,
                sync_interval_minutes=30,
                lookback_days=30,
                lookahead_days=90,
            )
        )
        listed_bindings = await scope.list_external_calendar_bindings(acct.id)
        assert listed_bindings.total == 1
        updated_binding = await scope.update_external_calendar_binding(
            binding.id, ExternalCalendarBindingUpdateRequest(sync_interval_minutes=45)
        )
        assert updated_binding.sync_interval_minutes == 45
        disabled = await scope.disable_external_calendar_binding(binding.id)
        assert disabled.sync_enabled is False
        assert disabled.disabled_at is not None
        enabled = await scope.enable_external_calendar_binding(binding.id)
        assert enabled.sync_enabled is True
        assert enabled.disabled_at is None

        # Sync 1: default window imports both VEVENTs and advances sync_cursor to ctag-v1.
        res1 = await scope.trigger_external_calendar_sync(binding.id)
        assert res1.queued is False
        assert res1.status == "succeeded"

        agenda = await scope.get_agenda("2026-12-20T00:00:00Z", "2026-12-24T00:00:00Z")
        week = await scope.get_week("2026-12-21", timezone="UTC")
        assert {i.title for i in agenda.items} == {"Sprint Planning", "One-off Review"}
        assert {i.title for i in week.items} == {"Sprint Planning", "One-off Review"}
        ev1_view = next(i for i in agenda.items if i.title == "Sprint Planning")
        assert ev1_view.source_owner == "provider"
        assert ev1_view.read_only_reason == "provider"
        ev1_id = ev1_view.calendar_item_id
        assert ev1_id is not None
        ev1_item = await local.get_item(ev1_id)
        assert ev1_item.provider_owned is True
        assert ev1_item.source_owner == "provider"
        assert ev1_item.recurrence is not None
        assert ev1_item.recurrence.rrule == "FREQ=WEEKLY;COUNT=4"

        # Read-only refusal for direct update/delete, allowed overlays + copy_item.
        with pytest.raises(CalendarReadOnlyError):
            await scope.update_item(ev1_id, CalendarItemUpdateRequest(title="Mutated"))
        with pytest.raises(CalendarReadOnlyError):
            await scope.delete_item(ev1_id)

        tagged = await scope.update_local_tags(ev1_id, {"tags": ["important", "team"]})
        assert set(tagged.local_tags) == {"important", "team"}
        note = await scope.create_annotation(ev1_id, {"body": "Bring roadmap"})
        assert note.body == "Bring roadmap"
        link = await scope.create_link(
            ev1_id, {"target_type": "note", "target_id": "n-100", "label": "Agenda"}
        )
        assert link.target_id == "n-100"
        copied = await scope.copy_item(
            ev1_id, CalendarItemCopyRequest(title="Local Editable Copy")
        )
        assert copied.source_owner == "tldw"
        assert copied.provider_owned is False
        assert copied.copied_from_item_id == ev1_id

        # Sync 2: identical ctag skips REPORT and tombstoning.
        server.requests.clear()
        res2 = await scope.trigger_external_calendar_sync(binding.id)
        assert res2.status == "succeeded"
        assert not any(method == "REPORT" for method, _path, _b in server.requests)
        events2 = await scope.list_external_calendar_binding_sync_events(binding.id)
        assert events2.items[0].items_upserted == 0
        assert events2.items[0].items_tombstoned == 0
        assert events2.items[0].metadata is not None
        assert events2.items[0].metadata.get("unchanged") is True

        # Sync 3: updated ctag + modified ev1 (also dropping RRULE) + vanished ev2.
        server.ctag = "ctag-v2"
        server.resources = {
            "/dav/calendars/alice/work/ev1.ics": (
                '"etag-1b"',
                _make_ics(
                    "uid-1",
                    "Sprint Planning (Updated)",
                    "20261221T150000Z",
                    "20261221T163000Z",
                    location="Room B",
                ),
            ),
        }
        res3 = await scope.trigger_external_calendar_sync(binding.id)
        assert res3.status == "succeeded"
        events3 = await scope.list_external_calendar_binding_sync_events(binding.id)
        assert events3.items[0].items_upserted == 1
        assert events3.items[0].items_tombstoned == 1

        # Preserves user tags, annotations, links; clears stale recurrence; updates title/location.
        ev1_after = await local.get_item(ev1_id)
        assert ev1_after.title == "Sprint Planning (Updated)"
        assert ev1_after.location == "Room B"
        assert ev1_after.recurrence is None
        assert set(ev1_after.local_tags) == {"important", "team"}
        assert len((await scope.list_annotations(ev1_id)).items) == 1
        assert len((await scope.list_links(ev1_id)).items) == 1

        # Vanished event disappears from agenda & week.
        agenda_after = await scope.get_agenda("2026-12-20T00:00:00Z", "2026-12-24T00:00:00Z")
        week_after = await scope.get_week("2026-12-21", timezone="UTC")
        assert {i.title for i in agenda_after.items} == {
            "Sprint Planning (Updated)",
            "Local Editable Copy",
        }
        assert {i.title for i in week_after.items} == {
            "Sprint Planning (Updated)",
            "Local Editable Copy",
        }

        status = await scope.get_external_calendar_binding_sync_status(binding.id)
        assert status.sync_cursor == "ctag-v2"
        assert status.last_sync_at is not None
        assert status.next_scan_at is not None
        assert status.last_error is None

        # Revoke deletes keyring secret and blocks subsequent sync/verify/discover.
        row_before_revoke = local.db.get_external_account(acct.id)
        old_ref = row_before_revoke.secret_ref
        assert old_ref is not None
        revoked = await scope.revoke_external_calendar_account(acct.id)
        assert revoked.revoked is True
        assert (CALENDAR_CALDAV_KEYRING_SERVICE, old_ref) not in keyring.values
        with pytest.raises(CalendarSyncError, match="revoked"):
            await scope.trigger_external_calendar_sync(binding.id)
        with pytest.raises(CalendarSyncError, match="revoked"):
            await scope.discover_external_calendars(acct.id)
        with pytest.raises(CalendarSyncError, match="revoked"):
            await scope.verify_external_calendar_account(acct.id)

        # update_external_calendar_account_credentials restores verified state and secret.
        new_pw = "rotated-secret-password-456"
        server.expected_password = new_pw
        restored = await local.update_external_calendar_account_credentials(
            acct.id,
            CalDavAccountVerifyRequest(username="alice", password=new_pw),
            verify=True,
        )
        assert restored.status == "verified"
        assert new_pw not in restored.model_dump_json()
        assert (await scope.verify_external_calendar_account(acct.id)).verified is True

        # Scope routing to update_external_calendar_account_credentials works locally,
        # and refuses cleanly on ServerCalendarService.
        restored_scope = await scope.update_external_calendar_account_credentials(
            acct.id,
            CalDavAccountVerifyRequest(username="alice", password=new_pw),
        )
        assert restored_scope.status == "active"
        with pytest.raises(CalendarSyncError, match="not supported on tldw_server"):
            await ServerCalendarService(client=None).update_external_calendar_account_credentials(
                acct.id, CalDavAccountVerifyRequest(password=new_pw)
            )

        # Delete binding, then delete account (removes keyring secret + disables remaining bindings).
        b_del = await scope.create_external_calendar_binding(
            ExternalCalendarBindingCreateRequest(
                account_id=acct.id,
                calendar_id=local_cal.id,
                remote_calendar_id="https://cal.example.test/dav/calendars/alice/other/",
            )
        )
        del_b = await scope.delete_external_calendar_binding(binding.id)
        assert del_b.deleted is True
        with pytest.raises(CalendarNotFound):
            local.db.get_external_binding(binding.id)

        acct_row = local.db.get_external_account(acct.id)
        assert acct_row.secret_ref is not None
        deleted_acct = await scope.delete_external_calendar_account(acct.id)
        assert deleted_acct.deleted is True
        assert (CALENDAR_CALDAV_KEYRING_SERVICE, acct_row.secret_ref) not in keyring.values
        with pytest.raises(CalendarNotFound):
            local.db.get_external_binding(b_del.id)
        deleted_binding_row = local.db.get_external_binding(b_del.id, include_deleted=True)
        assert deleted_binding_row.sync_enabled is False
        assert deleted_binding_row.deleted_at is not None
    finally:
        local.close()


@pytest.mark.asyncio
async def test_multiget_unchanged_hrefs_preserved_and_partial_sync_skips_tombstone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = _FakeCalDavServer()
    server.force_multiget = True
    server.resources = {
        "/dav/calendars/alice/work/ev1.ics": (
            '"etag-1"',
            _make_ics("uid-1", "Kept Event", "20261221T150000Z", "20261221T160000Z"),
        ),
        "/dav/calendars/alice/work/ev2.ics": (
            '"etag-2"',
            _make_ics("uid-2", "Removed Event", "20261222T150000Z", "20261222T160000Z"),
        ),
    }
    _db_path, _keyring, _store, local, scope = _build_env(tmp_path, server)
    try:
        cal = await scope.create_calendar(CalendarCreateRequest(name="Multiget"))
        acct = await scope.create_external_calendar_account(
            ExternalCalendarAccountCreateRequest(
                provider="caldav",
                display_name="MG",
                server_url="https://cal.example.test/dav/",
                username="alice",
                password=server.expected_password,
            )
        )
        binding = await scope.create_external_calendar_binding(
            ExternalCalendarBindingCreateRequest(
                account_id=acct.id,
                calendar_id=cal.id,
                remote_calendar_id=server.calendar_url,
            )
        )
        assert (await scope.trigger_external_calendar_sync(binding.id)).status == "succeeded"

        # Now ev1 is unchanged (same etag -> skipped by multiget) and ev2 vanishes.
        server.ctag = "ctag-v2"
        del server.resources["/dav/calendars/alice/work/ev2.ics"]
        server.requests.clear()
        assert (await scope.trigger_external_calendar_sync(binding.id)).status == "succeeded"
        # Multiget must NOT request ev1.ics again.
        mg_bodies = [b for m, _p, b in server.requests if m == "REPORT" and "multiget" in b]
        assert not any("ev1.ics" in b for b in mg_bodies)
        agenda = await scope.get_agenda("2026-12-20T00:00:00Z", "2026-12-24T00:00:00Z")
        assert [i.title for i in agenda.items] == ["Kept Event"]

        # Partial sync (even on default window) must NOT tombstone ev1 or advance sync_cursor.
        from tldw_chatbook.Calendar_Interop import local_caldav_sync

        monkeypatch.setattr(
            local_caldav_sync,
            "fetch_caldav_calendar_events",
            lambda *args, **kwargs: CalDavFetchOutcome(
                ctag="ctag-partial",
                unchanged=False,
                partial=True,
                events=[],
                seen_source_uids=set(),
                skipped_count=1,
                warnings=["truncated"],
            ),
        )
        assert (await scope.trigger_external_calendar_sync(binding.id)).status == "succeeded"
        agenda2 = await scope.get_agenda("2026-12-20T00:00:00Z", "2026-12-24T00:00:00Z")
        assert [i.title for i in agenda2.items] == ["Kept Event"]
        st = await scope.get_external_calendar_binding_sync_status(binding.id)
        assert st.sync_cursor == "ctag-v2"
        latest_event = (await scope.list_external_calendar_binding_sync_events(binding.id)).items[0]
        assert latest_event.items_tombstoned == 0
        assert latest_event.metadata is not None
        assert latest_event.metadata.get("partial") is True
        assert latest_event.metadata.get("warnings") == ["truncated"]
    finally:
        local.close()


@pytest.mark.asyncio
async def test_reauth_required_and_sync_due_external_bindings(tmp_path: Path) -> None:
    server = _FakeCalDavServer()
    server.resources = {
        "/dav/calendars/alice/work/ev1.ics": (
            '"etag-1"',
            _make_ics("uid-1", "Due Event", "20261221T150000Z", "20261221T160000Z"),
        )
    }
    _db_path, _keyring, _store, local, scope = _build_env(tmp_path, server)
    try:
        cal = await scope.create_calendar(CalendarCreateRequest(name="Due Test"))
        acct_ok = await scope.create_external_calendar_account(
            ExternalCalendarAccountCreateRequest(
                provider="caldav",
                display_name="Active Account",
                server_url="https://cal.example.test/dav/",
                username="alice",
                password=server.expected_password,
            )
        )
        acct_reauth = await scope.create_external_calendar_account(
            ExternalCalendarAccountCreateRequest(
                provider="caldav",
                display_name="Recovered Account",
                server_url="https://cal.example.test/dav/",
                username="alice",
                password=server.expected_password,
            )
        )
        local.db.update_external_account(
            acct_reauth.id, {"secret_ref": RECOVERY_SETUP_REQUIRED, "status": "active"}
        )

        # Read presentation must report reauth_required when secret_ref is recovery sentinel.
        accts = {a.id: a for a in (await scope.list_external_calendar_accounts()).items}
        assert accts[acct_reauth.id].status == "reauth_required"

        b_due = await scope.create_external_calendar_binding(
            ExternalCalendarBindingCreateRequest(
                account_id=acct_ok.id,
                calendar_id=cal.id,
                remote_calendar_id=server.calendar_url,
            )
        )
        b_future = await scope.create_external_calendar_binding(
            ExternalCalendarBindingCreateRequest(
                account_id=acct_ok.id,
                calendar_id=cal.id,
                remote_calendar_id="https://cal.example.test/dav/calendars/alice/future/",
            )
        )
        future_iso = (datetime.now(timezone.utc) + timedelta(hours=4)).isoformat()
        local.db.update_external_binding(b_future.id, {"next_scan_at": future_iso})

        b_disabled = await scope.create_external_calendar_binding(
            ExternalCalendarBindingCreateRequest(
                account_id=acct_ok.id,
                calendar_id=cal.id,
                remote_calendar_id="https://cal.example.test/dav/calendars/alice/disabled/",
                sync_enabled=False,
            )
        )
        b_reauth = await scope.create_external_calendar_binding(
            ExternalCalendarBindingCreateRequest(
                account_id=acct_reauth.id,
                calendar_id=cal.id,
                remote_calendar_id=server.calendar_url,
            )
        )

        # Direct operations on reauth_required account must fail with CalendarSyncError.
        with pytest.raises(CalendarSyncError, match="re-auth"):
            await scope.verify_external_calendar_account(acct_reauth.id)
        with pytest.raises(CalendarSyncError, match="re-auth"):
            await scope.discover_external_calendars(acct_reauth.id)
        with pytest.raises(CalendarSyncError, match="re-auth"):
            await scope.trigger_external_calendar_sync(b_reauth.id)

        # sync_due_external_bindings runs ONLY b_due.
        results = local.sync_due_external_bindings(reason="auto_sync_on_open")
        assert [r.binding_id for r in results] == [b_due.id]
        assert results[0].status == "succeeded"
        assert results[0].queued is False
        assert (await scope.list_external_calendar_binding_sync_events(b_future.id)).total == 0
        assert (await scope.list_external_calendar_binding_sync_events(b_disabled.id)).total == 0
        assert (await scope.list_external_calendar_binding_sync_events(b_reauth.id)).total == 0
        ev = (await scope.list_external_calendar_binding_sync_events(b_due.id)).items[0]
        assert ev.event_type == "auto_sync_on_open"

        # Empty credential update on reauth_required raises CalendarValidationError.
        with pytest.raises(CalendarValidationError):
            await scope.update_external_calendar_account_credentials(
                acct_reauth.id, CalDavAccountVerifyRequest(username="alice")
            )

        # Supplying a password clears recovery sentinel and restores active status.
        reauthed = await scope.update_external_calendar_account_credentials(
            acct_reauth.id,
            CalDavAccountVerifyRequest(username="alice", password=server.expected_password),
        )
        assert reauthed.status == "active"
        assert (await scope.verify_external_calendar_account(acct_reauth.id)).verified is True

        # Fetch failure records failed sync event & updates last_error without crashing.
        server.ctag = "ctag-fail"
        server.fail_report_status = 500
        failed_res = await scope.trigger_external_calendar_sync(b_due.id)
        assert failed_res.status == "failed"
        assert failed_res.queued is False
        st = await scope.get_external_calendar_binding_sync_status(b_due.id)
        assert st.last_error is not None
        assert "500" in st.last_error
    finally:
        local.close()


def test_local_calendar_service_does_not_eagerly_import_caldav_modules(
    tmp_path: Path,
) -> None:
    code = (
        "import sys\n"
        "from tldw_chatbook.Calendar_Interop.local_calendar_service import LocalCalendarService\n"
        "for mod in (\n"
        "    'tldw_chatbook.Calendar_Interop.local_caldav_sync',\n"
        "    'tldw_chatbook.Calendar_Interop.caldav_protocol',\n"
        "    'tldw_chatbook.Calendar_Interop.caldav_egress',\n"
        "    'httpx',\n"
        "):\n"
        "    assert mod not in sys.modules, f'{mod} was eagerly imported'\n"
        "print('LAZY_CALDAV_OK')\n"
    )
    repo_root = Path(__file__).resolve().parents[2]
    env = dict(os.environ)
    env.update(HOME=str(tmp_path), PYTHONPATH=str(repo_root))
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=60,
        cwd=repo_root,
        env=env,
    )
    assert result.returncode == 0, f"stderr={result.stderr}"
    assert "LAZY_CALDAV_OK" in result.stdout


def test_calendar_config_default_and_env_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_chatbook import config as config_mod
    from tldw_chatbook.Calendar_Interop import calendar_config

    saved: list[tuple[str, str, object]] = []
    config_value: dict[str, object] = {}

    monkeypatch.setattr(
        config_mod,
        "get_cli_setting",
        lambda section, key=None, default=None: config_value.get((section, key), default),
    )
    monkeypatch.setattr(
        config_mod,
        "save_setting_to_cli_config",
        lambda section, key, value: saved.append((section, key, value)) or True,
    )

    monkeypatch.delenv(calendar_config.AUTO_SYNC_CALDAV_ON_OPEN_ENV, raising=False)
    assert calendar_config.get_auto_sync_caldav_on_open() is False

    config_value[("calendar", "auto_sync_caldav_on_open")] = True
    assert calendar_config.get_auto_sync_caldav_on_open() is True

    monkeypatch.setenv(calendar_config.AUTO_SYNC_CALDAV_ON_OPEN_ENV, "false")
    assert calendar_config.get_auto_sync_caldav_on_open() is False

    config_value[("calendar", "auto_sync_caldav_on_open")] = False
    monkeypatch.setenv(calendar_config.AUTO_SYNC_CALDAV_ON_OPEN_ENV, "true")
    assert calendar_config.get_auto_sync_caldav_on_open() is True

    assert calendar_config.set_auto_sync_caldav_on_open(True) is True
    assert saved == [("calendar", "auto_sync_caldav_on_open", True)]


@pytest.mark.asyncio
async def test_cross_origin_stored_credentials_refused(tmp_path: Path) -> None:
    server = _FakeCalDavServer()
    server.resources = {
        "/dav/calendars/alice/work/ev1.ics": (
            '"etag-1"',
            _make_ics("uid-1", "Safe Event", "20261221T150000Z", "20261221T160000Z"),
        )
    }
    _db_path, _keyring, _store, local, scope = _build_env(tmp_path, server)
    try:
        cal = await scope.create_calendar(CalendarCreateRequest(name="Origin Check"))
        acct = await scope.create_external_calendar_account(
            ExternalCalendarAccountCreateRequest(
                provider="caldav",
                display_name="Primary",
                server_url="https://cal.example.test/dav/",
                username="alice",
                password=server.expected_password,
            )
        )
        server.requests.clear()

        # Cross-origin verify without fresh credentials must fail with zero HTTP traffic.
        with pytest.raises(CalendarValidationError, match="different origin"):
            await scope.verify_external_calendar_account(
                acct.id,
                CalDavAccountVerifyRequest(server_url="https://evil.example.test/dav/"),
            )
        assert server.requests == []

        # Cross-origin credential update without fresh credentials must fail.
        with pytest.raises(CalendarValidationError, match="different origin"):
            await scope.update_external_calendar_account_credentials(
                acct.id,
                CalDavAccountVerifyRequest(server_url="https://evil.example.test/dav/"),
            )
        assert server.requests == []

        # Cross-origin binding creation must fail.
        with pytest.raises(CalendarValidationError, match="same origin"):
            await scope.create_external_calendar_binding(
                ExternalCalendarBindingCreateRequest(
                    account_id=acct.id,
                    calendar_id=cal.id,
                    remote_calendar_id="https://evil.example.test/dav/calendars/alice/work/",
                )
            )

        # Defense-in-depth: pre-existing cross-origin binding refuses sync before HTTP call.
        bad_binding = local.db.create_external_binding(
            account_id=acct.id,
            calendar_id=cal.id,
            remote_calendar_id="https://evil.example.test/dav/calendars/alice/work/",
        )
        with pytest.raises(CalendarSyncError, match="different origin"):
            await scope.trigger_external_calendar_sync(bad_binding.id)
        assert server.requests == []
    finally:
        local.close()


@pytest.mark.asyncio
async def test_custom_window_sync_does_not_advance_sync_cursor(tmp_path: Path) -> None:
    server = _FakeCalDavServer()
    server.resources = {
        "/dav/calendars/alice/work/ev1.ics": (
            '"etag-1"',
            _make_ics("uid-1", "Window Event", "20261221T150000Z", "20261221T160000Z"),
        )
    }
    _db_path, _keyring, _store, local, scope = _build_env(tmp_path, server)
    try:
        cal = await scope.create_calendar(CalendarCreateRequest(name="Cursor Test"))
        acct = await scope.create_external_calendar_account(
            ExternalCalendarAccountCreateRequest(
                provider="caldav",
                display_name="Primary",
                server_url="https://cal.example.test/dav/",
                username="alice",
                password=server.expected_password,
            )
        )
        binding = await scope.create_external_calendar_binding(
            ExternalCalendarBindingCreateRequest(
                account_id=acct.id,
                calendar_id=cal.id,
                remote_calendar_id=server.calendar_url,
            )
        )
        win = CalendarSyncTriggerRequest(
            window_start="2026-12-01T00:00:00Z",
            window_end="2027-01-15T00:00:00Z",
        )
        assert (await scope.trigger_external_calendar_sync(binding.id, win)).status == "succeeded"
        assert (await scope.get_external_calendar_binding_sync_status(binding.id)).sync_cursor is None

        # Default-window sync DOES advance sync_cursor to ctag-v1.
        assert (await scope.trigger_external_calendar_sync(binding.id)).status == "succeeded"
        assert (await scope.get_external_calendar_binding_sync_status(binding.id)).sync_cursor == "ctag-v1"

        # Subsequent custom-window sync with a new ctag leaves sync_cursor at ctag-v1.
        server.ctag = "ctag-custom-window"
        assert (await scope.trigger_external_calendar_sync(binding.id, win)).status == "succeeded"
        assert (await scope.get_external_calendar_binding_sync_status(binding.id)).sync_cursor == "ctag-v1"
    finally:
        local.close()


@pytest.mark.asyncio
async def test_nested_secret_metadata_stripped_and_username_only_sync(
    tmp_path: Path,
) -> None:
    server = _FakeCalDavServer()
    db_path, _keyring, store, local, scope = _build_env(tmp_path, server)
    try:
        acct = await scope.create_external_calendar_account(
            ExternalCalendarAccountCreateRequest(
                provider="caldav",
                display_name="Nested Meta",
                server_url="https://cal.example.test/dav/",
                username="alice",
                password=server.expected_password,
                account_metadata={
                    "note": "keep-me",
                    "auth": {
                        "password": "nested-password-leak",
                        "api_key": "nested-api-key-leak",
                        "realm": "keep-realm",
                    },
                    "entries": [
                        {"label": "ok", "access_token": "list-token-leak"},
                        {"label": "ok2", "client_secret": "list-secret-leak"},
                    ],
                },
            )
        )
        assert acct.account_metadata is not None
        assert acct.account_metadata["note"] == "keep-me"
        assert acct.account_metadata["auth"] == {"realm": "keep-realm"}
        assert acct.account_metadata["entries"] == [{"label": "ok"}, {"label": "ok2"}]
        raw_db = db_path.read_bytes()
        for leaked in (
            b"nested-password-leak",
            b"nested-api-key-leak",
            b"list-token-leak",
            b"list-secret-leak",
        ):
            assert leaked not in raw_db

        # Verify with username-only override sends the requested username.
        bad_user_res = await scope.verify_external_calendar_account(
            acct.id, CalDavAccountVerifyRequest(username="wrong-user")
        )
        assert bad_user_res.verified is False
        assert bad_user_res.status == "auth_failed"

        # Username-only update on Basic Auth keeps DB and keyring in sync.
        server.expected_user = "alice-renamed"
        updated = await local.update_external_calendar_account_credentials(
            acct.id,
            CalDavAccountVerifyRequest(username="alice-renamed"),
            verify=True,
        )
        assert updated.status == "verified"
        assert updated.account_metadata is not None
        assert updated.account_metadata["username"] == "alice-renamed"
        row = local.db.get_external_account(acct.id)
        assert row.username == "alice-renamed"
        stored = store.load_credentials(row.secret_ref)
        assert stored is not None
        assert stored.username == "alice-renamed"
        assert stored.secret == server.expected_password
    finally:
        local.close()


@pytest.mark.asyncio
async def test_sync_auth_error_marks_reauth_required_and_stops_auto_sync(
    tmp_path: Path,
) -> None:
    server = _FakeCalDavServer()
    server.resources = {
        "/dav/calendars/alice/work/ev1.ics": (
            '"etag-1"',
            _make_ics("uid-1", "Protected Event", "20261221T150000Z", "20261221T160000Z"),
        )
    }
    _db_path, _keyring, _store, local, scope = _build_env(tmp_path, server)
    try:
        cal = await scope.create_calendar(CalendarCreateRequest(name="Auth Test"))
        acct = await scope.create_external_calendar_account(
            ExternalCalendarAccountCreateRequest(
                provider="caldav",
                display_name="Primary",
                server_url="https://cal.example.test/dav/",
                username="alice",
                password=server.expected_password,
            )
        )
        binding = await scope.create_external_calendar_binding(
            ExternalCalendarBindingCreateRequest(
                account_id=acct.id,
                calendar_id=cal.id,
                remote_calendar_id=server.calendar_url,
            )
        )
        assert (await scope.trigger_external_calendar_sync(binding.id)).status == "succeeded"

        # Simulate revoked password on the remote server (401 on subsequent sync).
        server.expected_password = "rotated-remote-password"
        server.requests.clear()

        failed = await scope.trigger_external_calendar_sync(binding.id)
        assert failed.status == "failed"
        assert failed.queued is False
        assert local.db.get_external_account(acct.id).status == "reauth_required"
        listed = await scope.list_external_calendar_accounts()
        assert listed.items[0].status == "reauth_required"
        status = await scope.get_external_calendar_binding_sync_status(binding.id)
        assert status.last_error is not None and "401" in status.last_error
        assert status.next_scan_at is not None
        events = await scope.list_external_calendar_binding_sync_events(binding.id)
        assert events.items[0].status == "failed"

        # Even when next_scan_at is forced due, auto_sync_on_open must NOT retry.
        local.db.update_external_binding(binding.id, {"next_scan_at": None})
        server.requests.clear()
        assert local.sync_due_external_bindings(reason="auto_sync_on_open") == []
        assert server.requests == []

        # Re-authentication restores active status and allows sync to succeed again.
        reauthed = await scope.update_external_calendar_account_credentials(
            acct.id,
            CalDavAccountVerifyRequest(username="alice", password="rotated-remote-password"),
        )
        assert reauthed.status == "active"
        assert (await scope.trigger_external_calendar_sync(binding.id)).status == "succeeded"
    finally:
        local.close()


@pytest.mark.asyncio
async def test_credential_rotation_is_atomic_on_db_failure_and_deletes_old_ref_on_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = _FakeCalDavServer()
    _db_path, keyring, store, local, scope = _build_env(tmp_path, server)
    try:
        acct = await scope.create_external_calendar_account(
            ExternalCalendarAccountCreateRequest(
                provider="caldav",
                display_name="Rotation Test",
                server_url="https://cal.example.test/dav/",
                username="alice",
                password="original-password-111",
            )
        )
        old_ref = local.db.get_external_account(acct.id).secret_ref
        assert old_ref is not None

        orig_update = local.db.update_external_account

        def failing_update(*args, **kwargs):
            raise RuntimeError("simulated db failure")

        # 1. Password rotation with DB failure leaves old ref intact and removes fresh ref.
        monkeypatch.setattr(local.db, "update_external_account", failing_update)
        with pytest.raises(RuntimeError, match="simulated db failure"):
            await scope.update_external_calendar_account_credentials(
                acct.id,
                CalDavAccountVerifyRequest(username="alice", password="new-password-222"),
            )
        assert list(keyring.values) == [(CALENDAR_CALDAV_KEYRING_SERVICE, old_ref)]
        assert local.db.get_external_account(acct.id).secret_ref == old_ref
        old_secret = store.load_credentials(old_ref)
        assert old_secret is not None
        assert old_secret.secret == "original-password-111"

        # 2. Username-only Basic Auth rotation with DB failure also leaves old ref intact.
        with pytest.raises(RuntimeError, match="simulated db failure"):
            await scope.update_external_calendar_account_credentials(
                acct.id,
                CalDavAccountVerifyRequest(username="alice-new"),
            )
        assert list(keyring.values) == [(CALENDAR_CALDAV_KEYRING_SERVICE, old_ref)]
        old_secret = store.load_credentials(old_ref)
        assert old_secret is not None
        assert old_secret.username == "alice"
        assert old_secret.secret == "original-password-111"

        # 3. Successful password rotation commits a fresh ref and deletes the old ref.
        monkeypatch.setattr(local.db, "update_external_account", orig_update)
        await scope.update_external_calendar_account_credentials(
            acct.id,
            CalDavAccountVerifyRequest(username="alice", password="new-password-222"),
        )
        new_ref = local.db.get_external_account(acct.id).secret_ref
        assert new_ref is not None and new_ref != old_ref
        assert list(keyring.values) == [(CALENDAR_CALDAV_KEYRING_SERVICE, new_ref)]
        new_secret = store.load_credentials(new_ref)
        assert new_secret is not None
        assert new_secret.secret == "new-password-222"
    finally:
        local.close()


@pytest.mark.asyncio
async def test_coerce_model_validation_error_redacts_secrets(tmp_path: Path) -> None:
    server = _FakeCalDavServer()
    _db_path, _keyring, _store, local, scope = _build_env(tmp_path, server)
    try:
        sentinels = {
            "password": "s3cr3t-overlong-pw-" + ("x" * 2050),
            "token": "tok-secret-99999",
            "extra_secret": "extra-secret-sentinel-777",
        }
        payloads = [
            {
                "provider": "caldav",
                "display_name": "Bad PW",
                "server_url": "https://cal.example.test/dav/",
                "password": sentinels["password"],
            },
            {
                "provider": "caldav",
                "display_name": "Bad Token",
                "server_url": "https://cal.example.test/dav/",
                "token": [sentinels["token"]],
            },
            {
                "provider": "caldav",
                "display_name": "Extra Secret",
                "server_url": "https://cal.example.test/dav/",
                "extra_secret_field": sentinels["extra_secret"],
            },
        ]
        for payload in payloads:
            with pytest.raises(CalendarValidationError) as exc_info:
                await scope.create_external_calendar_account(payload)
            msg = str(exc_info.value)
            for secret_val in sentinels.values():
                assert secret_val not in msg
            assert exc_info.value.__cause__ is None
            assert exc_info.value.__suppress_context__ is True
    finally:
        local.close()


@pytest.mark.asyncio
async def test_create_account_rejects_aliased_secret_ref(tmp_path: Path) -> None:
    server = _FakeCalDavServer()
    _db_path, _keyring, _store, local, scope = _build_env(tmp_path, server)
    try:
        first = await scope.create_external_calendar_account(
            ExternalCalendarAccountCreateRequest(
                provider="caldav",
                display_name="Primary Account",
                server_url="https://cal.example.test/dav/",
                username="alice",
                password="primary-password-111",
            )
        )
        first_ref = local.db.get_external_account(first.id).secret_ref
        assert first_ref is not None

        with pytest.raises(CalendarValidationError, match="already assigned"):
            await scope.create_external_calendar_account(
                ExternalCalendarAccountCreateRequest(
                    provider="caldav",
                    display_name="Alias Account",
                    server_url="https://cal.example.test/dav/",
                    secret_ref=first_ref,
                )
            )
    finally:
        local.close()


@pytest.mark.asyncio
async def test_sync_apply_failure_records_error_and_inline_recurrence_drop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sqlite3

    server = _FakeCalDavServer()
    server.expected_password = "pw"
    server.resources = {
        "/dav/calendars/alice/work/rec.ics": (
            '"etag-1"',
            _make_ics(
                "rec-uid",
                "Weekly Sync",
                "20261215T100000Z",
                "20261215T110000Z",
                rrule="FREQ=WEEKLY",
            ),
        )
    }
    _db_path, _keyring, _store, local, scope = _build_env(tmp_path, server)
    try:
        cal = await local.ensure_default_calendar(timezone="UTC")
        acct = await scope.create_external_calendar_account(
            ExternalCalendarAccountCreateRequest(
                provider="caldav",
                display_name="Apply Error Test",
                server_url="https://cal.example.test/dav/",
                username="alice",
                password="pw",
            )
        )
        binding = await scope.create_external_calendar_binding(
            ExternalCalendarBindingCreateRequest(
                account_id=acct.id,
                calendar_id=cal.id,
                remote_calendar_id=server.calendar_url,
            )
        )
        # First sync imports recurring item.
        res1 = await scope.trigger_external_calendar_sync(
            binding.id, CalendarSyncTriggerRequest(reason="manual_sync")
        )
        assert res1.status == "succeeded"
        items = local.db.list_items_in_window(
            [cal.id], "2026-12-01T00:00:00+00:00", "2026-12-31T00:00:00+00:00"
        )
        assert len(items) == 1
        assert items[0].id in local.db.list_recurrences_for_items([items[0].id])

        # Second sync drops RRULE; inline clear_recurrence_when_absent removes row.
        server.ctag = "ctag-v2"
        server.resources["/dav/calendars/alice/work/rec.ics"] = (
            '"etag-2"',
            _make_ics(
                "rec-uid",
                "One-Off Sync",
                "20261215T100000Z",
                "20261215T110000Z",
            ),
        )
        # Spy that get_recurrence_in_tx / delete_recurrence are NOT called separately.
        def _forbid_separate_delete(*args, **kwargs):
            raise AssertionError("delete_recurrence should not be called separately")

        monkeypatch.setattr(local.db, "delete_recurrence", _forbid_separate_delete)
        res2 = await scope.trigger_external_calendar_sync(
            binding.id, CalendarSyncTriggerRequest(reason="manual_sync")
        )
        assert res2.status == "succeeded"
        assert local.db.list_recurrences_for_items([items[0].id]) == {}

        # Third sync hits sqlite3.OperationalError during upsert; error is recorded cleanly.
        server.ctag = "ctag-v3"

        def _failing_upsert(*args, **kwargs):
            raise sqlite3.OperationalError("simulated database locked")

        monkeypatch.setattr(local.db, "upsert_provider_item", _failing_upsert)
        res3 = await scope.trigger_external_calendar_sync(
            binding.id, CalendarSyncTriggerRequest(reason="manual_sync")
        )
        assert res3.status == "failed"
        status = await scope.get_external_calendar_binding_sync_status(binding.id)
        assert status.last_error is not None and "simulated database locked" in status.last_error
        events = await scope.list_external_calendar_binding_sync_events(binding.id)
        assert events.items[0].status == "failed"
        assert "simulated database locked" in (events.items[0].error_message or "")
    finally:
        local.close()


@pytest.mark.asyncio
async def test_sync_due_bindings_skips_overflowing_duration_vevent_and_continues_other_bindings(
    tmp_path: Path,
) -> None:
    server = _FakeCalDavServer()
    bad_and_good_ics = (
        "BEGIN:VCALENDAR\r\n"
        "VERSION:2.0\r\n"
        "BEGIN:VEVENT\r\n"
        "UID:bad-dur-ev\r\n"
        "DTSTART:20261221T100000Z\r\n"
        "DURATION:P999999999999999W\r\n"
        "SUMMARY:Overflow Event\r\n"
        "END:VEVENT\r\n"
        "BEGIN:VEVENT\r\n"
        "UID:good-dur-ev\r\n"
        "DTSTART:20261221T110000Z\r\n"
        "DURATION:PT30M\r\n"
        "SUMMARY:Good Event\r\n"
        "END:VEVENT\r\n"
        "END:VCALENDAR\r\n"
    )
    server.resources = {
        "/dav/calendars/alice/work/mixed.ics": ('"etag-mix"', bad_and_good_ics),
    }
    _db_path, _keyring, _store, local, scope = _build_env(tmp_path, server)
    try:
        cal1 = await scope.create_calendar(CalendarCreateRequest(name="Binding One"))
        cal2 = await scope.create_calendar(CalendarCreateRequest(name="Binding Two"))
        acct = await scope.create_external_calendar_account(
            ExternalCalendarAccountCreateRequest(
                provider="caldav",
                display_name="Mixed Account",
                server_url="https://cal.example.test/dav/",
                username="alice",
                password=server.expected_password,
            )
        )
        b1 = await scope.create_external_calendar_binding(
            ExternalCalendarBindingCreateRequest(
                account_id=acct.id,
                calendar_id=cal1.id,
                remote_calendar_id=server.calendar_url,
            )
        )
        b2 = await scope.create_external_calendar_binding(
            ExternalCalendarBindingCreateRequest(
                account_id=acct.id,
                calendar_id=cal2.id,
                remote_calendar_id=server.calendar_url,
            )
        )

        results = local.sync_due_external_bindings(reason="auto_sync_on_open")
        assert {r.binding_id for r in results} == {b1.id, b2.id}
        assert all(r.status == "succeeded" for r in results)

        cal1_items = local.db.list_items_in_window(
            [cal1.id], "2026-12-01T00:00:00+00:00", "2026-12-31T00:00:00+00:00"
        )
        cal2_items = local.db.list_items_in_window(
            [cal2.id], "2026-12-01T00:00:00+00:00", "2026-12-31T00:00:00+00:00"
        )
        assert [i.title for i in cal1_items] == ["Good Event"]
        assert [i.title for i in cal2_items] == ["Good Event"]
    finally:
        local.close()

