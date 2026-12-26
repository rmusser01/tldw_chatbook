"""Tests for pure WebDAV/CalDAV client and bounded iCalendar parser (ADR-415)."""

from __future__ import annotations

import ast
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pytest

from tldw_chatbook.Calendar_Interop import caldav_protocol
from tldw_chatbook.Calendar_Interop.caldav_credentials import CalDavSecret
from tldw_chatbook.Calendar_Interop.caldav_protocol import (
    MAX_CALDAV_ITEMS_PER_SYNC,
    CalDavFetchOutcome,
    CalDavVerifyOutcome,
    ParsedCalDavEvent,
    discover_caldav_calendars,
    fetch_caldav_calendar_events,
    parse_ics_vevents,
    verify_caldav_account,
)
from tldw_chatbook.Calendar_Interop.errors import (
    CalendarSyncError,
    CalendarValidationError,
)
from tldw_chatbook.Utils import egress

PROTOCOL_MODULE_PATH = (
    Path(__file__).resolve().parents[2]
    / "tldw_chatbook"
    / "Calendar_Interop"
    / "caldav_protocol.py"
)


@pytest.fixture(autouse=True)
def _isolate_dns_and_config(monkeypatch: pytest.MonkeyPatch) -> None:
    """Resolve all test hosts to a public IP and clear allowlisted hosts."""
    monkeypatch.setattr(egress, "_resolve", lambda host: ["93.184.216.34"])
    monkeypatch.setattr(
        egress,
        "get_cli_setting",
        lambda section, key=None, default=None: default,
    )


def _xml_response(status: int, body: str, headers: dict[str, str] | None = None) -> httpx.Response:
    merged = {"Content-Type": "application/xml; charset=utf-8"}
    if headers:
        merged.update(headers)
    return httpx.Response(status, content=body.encode("utf-8"), headers=merged)


def _make_client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def _basic_secret() -> CalDavSecret:
    return CalDavSecret(auth_type="basic", username="alice@example.com", secret="s3cr3t!")


def test_module_is_pure_stateless_no_db_or_sqlite_imports() -> None:
    source = PROTOCOL_MODULE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    forbidden = {"sqlite3", "local_calendar_db", "LocalCalendarDB"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not any(bad in alias.name for bad in forbidden)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            assert not any(bad in module for bad in forbidden)
            for alias in node.names:
                assert alias.name not in forbidden


def test_constants_contract() -> None:
    assert MAX_CALDAV_ITEMS_PER_SYNC == 5000
    assert caldav_protocol.MAX_CALDAV_ITEMS_PER_SYNC == 5000


# ---------------------------------------------------------------------------
# XML security (defusedxml)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "payload",
    [
        """<?xml version="1.0"?>
        <!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>
        <d:multistatus xmlns:d="DAV:"><d:response><d:href>&xxe;</d:href></d:response></d:multistatus>""",
        """<?xml version="1.0"?>
        <!DOCTYPE lolz [
          <!ENTITY lol "lol">
          <!ENTITY lol2 "&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;">
          <!ENTITY lol3 "&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;">
        ]>
        <d:multistatus xmlns:d="DAV:"><d:response><d:href>&lol3;</d:href></d:response></d:multistatus>""",
        """<?xml version="1.0"?>
        <!DOCTYPE multistatus SYSTEM "https://evil.example/evil.dtd">
        <d:multistatus xmlns:d="DAV:"/>""",
    ],
)
def test_xml_xxe_dtd_and_entity_expansion_rejected(payload: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return _xml_response(207, payload)

    with _make_client(handler) as client:
        with pytest.raises(CalendarSyncError):
            discover_caldav_calendars(
                "https://caldav.example.com/dav/",
                _basic_secret(),
                client=client,
            )

        with pytest.raises(CalendarSyncError):
            fetch_caldav_calendar_events(
                "https://caldav.example.com/dav/alice/work/",
                _basic_secret(),
                window_start=datetime(2026, 12, 1, tzinfo=timezone.utc),
                window_end=datetime(2026, 12, 31, tzinfo=timezone.utc),
                client=client,
            )

        outcome = verify_caldav_account(
            "https://caldav.example.com/dav/",
            _basic_secret(),
            client=client,
        )
        assert outcome.verified is False
        assert outcome.status == "error"


@pytest.mark.parametrize(
    "payload",
    [
        "<html><body>Bad Gateway</body></html>",
        '<?xml version="1.0" encoding="utf-8"?><d:error xmlns:d="DAV:"/>',
    ],
)
def test_non_multistatus_xml_rejected(payload: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return _xml_response(207, payload)

    with _make_client(handler) as client:
        with pytest.raises(CalendarSyncError, match="multistatus"):
            discover_caldav_calendars(
                "https://caldav.example.com/dav/",
                _basic_secret(),
                client=client,
            )

        with pytest.raises(CalendarSyncError, match="multistatus"):
            fetch_caldav_calendar_events(
                "https://caldav.example.com/dav/alice/work/",
                _basic_secret(),
                window_start=datetime(2026, 12, 1, tzinfo=timezone.utc),
                window_end=datetime(2026, 12, 31, tzinfo=timezone.utc),
                client=client,
            )

        outcome = verify_caldav_account(
            "https://caldav.example.com/dav/",
            _basic_secret(),
            client=client,
        )
        assert outcome.verified is False
        assert outcome.status == "error"


# ---------------------------------------------------------------------------
# verify_caldav_account
# ---------------------------------------------------------------------------


def test_verify_caldav_account_207_multistatus_succeeds_with_principal() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return _xml_response(
            207,
            """<?xml version="1.0" encoding="utf-8"?>
            <d:multistatus xmlns:d="DAV:">
              <d:response>
                <d:href>/dav/</d:href>
                <d:propstat>
                  <d:prop>
                    <d:current-user-principal>
                      <d:href>/dav/principals/alice/</d:href>
                    </d:current-user-principal>
                    <d:resourcetype><d:collection/></d:resourcetype>
                  </d:prop>
                  <d:status>HTTP/1.1 200 OK</d:status>
                </d:propstat>
              </d:response>
            </d:multistatus>""",
        )

    with _make_client(handler) as client:
        outcome = verify_caldav_account(
            "https://caldav.example.com/dav/",
            _basic_secret(),
            client=client,
        )

    assert isinstance(outcome, CalDavVerifyOutcome)
    assert outcome.verified is True
    assert outcome.status == "verified"
    assert outcome.error is None
    assert outcome.principal_url == "https://caldav.example.com/dav/principals/alice/"
    assert len(seen) == 1
    assert seen[0].method == "PROPFIND"
    assert seen[0].headers["Depth"] == "0"
    assert seen[0].headers["Authorization"].startswith("Basic ")


@pytest.mark.parametrize("status_code", [401, 403])
def test_verify_caldav_account_auth_failure(status_code: int) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, text="Unauthorized")

    with _make_client(handler) as client:
        outcome = verify_caldav_account(
            "https://caldav.example.com/dav/",
            _basic_secret(),
            client=client,
        )

    assert outcome.verified is False
    assert outcome.status == "auth_failed"
    assert outcome.principal_url is None
    assert "s3cr3t!" not in (outcome.error or "")


def test_verify_caldav_account_405_falls_back_to_options() -> None:
    methods: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        methods.append(request.method)
        if request.method == "PROPFIND":
            return httpx.Response(405, text="Method Not Allowed")
        return httpx.Response(200, headers={"DAV": "1, 2, calendar-access"})

    with _make_client(handler) as client:
        outcome = verify_caldav_account(
            "https://caldav.example.com/dav/",
            _basic_secret(),
            client=client,
        )

    assert methods == ["PROPFIND", "OPTIONS"]
    assert outcome.verified is True
    assert outcome.status == "verified"
    assert outcome.principal_url is None


def test_verify_caldav_account_405_options_auth_failed_and_error() -> None:
    def handler_401(request: httpx.Request) -> httpx.Response:
        return httpx.Response(405 if request.method == "PROPFIND" else 401)

    with _make_client(handler_401) as client:
        outcome = verify_caldav_account(
            "https://caldav.example.com/dav/",
            _basic_secret(),
            client=client,
        )
    assert outcome.verified is False
    assert outcome.status == "auth_failed"

    def handler_500(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="boom")

    with _make_client(handler_500) as client:
        err_outcome = verify_caldav_account(
            "https://caldav.example.com/dav/",
            _basic_secret(),
            client=client,
        )
    assert err_outcome.verified is False
    assert err_outcome.status == "error"


def test_verify_caldav_account_ssrf_block_returns_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("network must not be reached")

    with _make_client(handler) as client:
        outcome = verify_caldav_account(
            "https://169.254.169.254/latest/meta-data/",
            _basic_secret(),
            client=client,
        )

    assert outcome.verified is False
    assert outcome.status == "error"


# ---------------------------------------------------------------------------
# discover_caldav_calendars
# ---------------------------------------------------------------------------


def test_discover_caldav_calendars_three_step_propfind_and_filters_components() -> None:
    calls: list[tuple[str, str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, str(request.url), request.headers.get("Depth", "")))
        if request.url.path == "/dav/":
            return _xml_response(
                207,
                """<?xml version="1.0" encoding="utf-8"?>
                <d:multistatus xmlns:d="DAV:">
                  <d:response>
                    <d:href>/dav/</d:href>
                    <d:propstat>
                      <d:prop>
                        <d:resourcetype><d:collection/></d:resourcetype>
                        <d:current-user-principal>
                          <d:href>/dav/principals/alice/</d:href>
                        </d:current-user-principal>
                      </d:prop>
                      <d:status>HTTP/1.1 200 OK</d:status>
                    </d:propstat>
                  </d:response>
                </d:multistatus>""",
            )
        if request.url.path == "/dav/principals/alice/":
            return _xml_response(
                207,
                """<?xml version="1.0" encoding="utf-8"?>
                <d:multistatus xmlns:d="DAV:" xmlns:c="urn:ietf:params:xml:ns:caldav">
                  <d:response>
                    <d:href>/dav/principals/alice/</d:href>
                    <d:propstat>
                      <d:prop>
                        <c:calendar-home-set>
                          <d:href>/dav/calendars/alice/</d:href>
                        </c:calendar-home-set>
                      </d:prop>
                      <d:status>HTTP/1.1 200 OK</d:status>
                    </d:propstat>
                  </d:response>
                </d:multistatus>""",
            )
        if request.url.path == "/dav/calendars/alice/":
            return _xml_response(
                207,
                """<?xml version="1.0" encoding="utf-8"?>
                <d:multistatus xmlns:d="DAV:" xmlns:c="urn:ietf:params:xml:ns:caldav"
                               xmlns:cs="http://calendarserver.org/ns/">
                  <d:response>
                    <d:href>/dav/calendars/alice/</d:href>
                    <d:propstat>
                      <d:prop>
                        <d:resourcetype><d:collection/></d:resourcetype>
                        <d:displayname>Home</d:displayname>
                      </d:prop>
                      <d:status>HTTP/1.1 200 OK</d:status>
                    </d:propstat>
                  </d:response>
                  <d:response>
                    <d:href>/dav/calendars/alice/work/</d:href>
                    <d:propstat>
                      <d:prop>
                        <d:resourcetype><d:collection/><c:calendar/></d:resourcetype>
                        <d:displayname>Work</d:displayname>
                        <c:supported-calendar-component-set>
                          <c:comp name="VEVENT"/>
                          <c:comp name="VTODO"/>
                        </c:supported-calendar-component-set>
                        <cs:getctag>ctag-work-1</cs:getctag>
                        <d:sync-token>https://caldav.example.com/sync/1</d:sync-token>
                      </d:prop>
                      <d:status>HTTP/1.1 200 OK</d:status>
                    </d:propstat>
                  </d:response>
                  <d:response>
                    <d:href>/dav/calendars/alice/tasks/</d:href>
                    <d:propstat>
                      <d:prop>
                        <d:resourcetype><d:collection/><c:calendar/></d:resourcetype>
                        <d:displayname>Tasks Only</d:displayname>
                        <c:supported-calendar-component-set>
                          <c:comp name="VTODO"/>
                        </c:supported-calendar-component-set>
                      </d:prop>
                      <d:status>HTTP/1.1 200 OK</d:status>
                    </d:propstat>
                  </d:response>
                  <d:response>
                    <d:href>/dav/calendars/alice/default/</d:href>
                    <d:propstat>
                      <d:prop>
                        <d:resourcetype><d:collection/><c:calendar/></d:resourcetype>
                        <d:displayname>Default Calendar</d:displayname>
                        <cs:getctag>ctag-default-9</cs:getctag>
                      </d:prop>
                      <d:status>HTTP/1.1 200 OK</d:status>
                    </d:propstat>
                  </d:response>
                </d:multistatus>""",
            )
        raise AssertionError(f"Unexpected URL: {request.url}")

    with _make_client(handler) as client:
        items = discover_caldav_calendars(
            "https://caldav.example.com/dav/",
            _basic_secret(),
            client=client,
        )

    assert calls == [
        ("PROPFIND", "https://caldav.example.com/dav/", "0"),
        ("PROPFIND", "https://caldav.example.com/dav/principals/alice/", "0"),
        ("PROPFIND", "https://caldav.example.com/dav/calendars/alice/", "1"),
    ]
    assert [item.remote_calendar_id for item in items] == [
        "https://caldav.example.com/dav/calendars/alice/work/",
        "https://caldav.example.com/dav/calendars/alice/default/",
    ]
    assert items[0].remote_display_name == "Work"
    assert items[0].provider_capabilities is not None
    assert items[0].provider_capabilities["ctag"] == "ctag-work-1"
    assert items[0].provider_capabilities["sync_token"] == "https://caldav.example.com/sync/1"
    assert items[0].provider_capabilities["supports_vevent"] is True
    assert items[1].remote_display_name == "Default Calendar"
    assert items[1].provider_capabilities is not None
    assert items[1].provider_capabilities["ctag"] == "ctag-default-9"


def test_discover_caldav_calendars_direct_calendar_url_fast_path() -> None:
    calls: list[tuple[str, str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, str(request.url), request.headers.get("Depth", "")))
        return _xml_response(
            207,
            """<?xml version="1.0" encoding="utf-8"?>
            <d:multistatus xmlns:d="DAV:" xmlns:c="urn:ietf:params:xml:ns:caldav"
                           xmlns:cs="http://calendarserver.org/ns/">
              <d:response>
                <d:href>/dav/alice/personal/</d:href>
                <d:propstat>
                  <d:prop>
                    <d:resourcetype><d:collection/><c:calendar/></d:resourcetype>
                    <d:displayname>Personal</d:displayname>
                    <cs:getctag>ctag-direct</cs:getctag>
                  </d:prop>
                  <d:status>HTTP/1.1 200 OK</d:status>
                </d:propstat>
              </d:response>
            </d:multistatus>""",
        )

    with _make_client(handler) as client:
        items = discover_caldav_calendars(
            "https://caldav.example.com/dav/alice/personal/",
            _basic_secret(),
            client=client,
        )

    assert len(calls) == 1
    assert calls[0] == ("PROPFIND", "https://caldav.example.com/dav/alice/personal/", "0")
    assert len(items) == 1
    assert items[0].remote_calendar_id == "https://caldav.example.com/dav/alice/personal/"
    assert items[0].remote_display_name == "Personal"
    assert items[0].provider_capabilities is not None
    assert items[0].provider_capabilities["ctag"] == "ctag-direct"


def test_discover_caldav_calendars_validates_discovered_candidate_url() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/dav/":
            return _xml_response(
                207,
                """<?xml version="1.0" encoding="utf-8"?>
                <d:multistatus xmlns:d="DAV:" xmlns:c="urn:ietf:params:xml:ns:caldav">
                  <d:response>
                    <d:href>/dav/</d:href>
                    <d:propstat>
                      <d:prop>
                        <d:resourcetype><d:collection/></d:resourcetype>
                        <c:calendar-home-set>
                          <d:href>/dav/calendars/</d:href>
                        </c:calendar-home-set>
                      </d:prop>
                      <d:status>HTTP/1.1 200 OK</d:status>
                    </d:propstat>
                  </d:response>
                </d:multistatus>""",
            )
        return _xml_response(
            207,
            """<?xml version="1.0" encoding="utf-8"?>
            <d:multistatus xmlns:d="DAV:" xmlns:c="urn:ietf:params:xml:ns:caldav">
              <d:response>
                <d:href>http://169.254.169.254/latest/meta-data/</d:href>
                <d:propstat>
                  <d:prop>
                    <d:resourcetype><d:collection/><c:calendar/></d:resourcetype>
                    <d:displayname>Evil</d:displayname>
                  </d:prop>
                  <d:status>HTTP/1.1 200 OK</d:status>
                </d:propstat>
              </d:response>
            </d:multistatus>""",
        )

    with _make_client(handler) as client:
        with pytest.raises((CalendarValidationError, CalendarSyncError)):
            discover_caldav_calendars(
                "https://caldav.example.com/dav/",
                _basic_secret(),
                client=client,
            )


def test_discover_caldav_calendars_strips_auth_on_cross_origin_hops() -> None:
    auth_seen: dict[str, str | None] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        auth_seen[str(request.url)] = request.headers.get("Authorization")
        if request.url.host == "caldav.example.com":
            return _xml_response(
                207,
                """<?xml version="1.0" encoding="utf-8"?>
                <d:multistatus xmlns:d="DAV:">
                  <d:response>
                    <d:href>/dav/</d:href>
                    <d:propstat>
                      <d:prop>
                        <d:resourcetype><d:collection/></d:resourcetype>
                        <d:current-user-principal>
                          <d:href>https://other.example.com/principal/</d:href>
                        </d:current-user-principal>
                      </d:prop>
                      <d:status>HTTP/1.1 200 OK</d:status>
                    </d:propstat>
                  </d:response>
                </d:multistatus>""",
            )
        if request.url.path == "/principal/":
            return _xml_response(
                207,
                """<?xml version="1.0" encoding="utf-8"?>
                <d:multistatus xmlns:d="DAV:" xmlns:c="urn:ietf:params:xml:ns:caldav">
                  <d:response>
                    <d:href>/principal/</d:href>
                    <d:propstat>
                      <d:prop>
                        <c:calendar-home-set>
                          <d:href>https://other.example.com/home/</d:href>
                        </c:calendar-home-set>
                      </d:prop>
                      <d:status>HTTP/1.1 200 OK</d:status>
                    </d:propstat>
                  </d:response>
                </d:multistatus>""",
            )
        return _xml_response(207, '<d:multistatus xmlns:d="DAV:"/>')

    with _make_client(handler) as client:
        items = discover_caldav_calendars(
            "https://caldav.example.com/dav/",
            _basic_secret(),
            client=client,
        )

    assert items == []
    assert auth_seen["https://caldav.example.com/dav/"] is not None
    assert auth_seen["https://other.example.com/principal/"] is None
    assert auth_seen["https://other.example.com/home/"] is None


@pytest.mark.parametrize(
    ("pivot_stage", "pivot_url"),
    [
        ("principal", "https://192.168.1.50/principal/"),
        ("principal", "https://127.0.0.1/principal/"),
        ("home_set", "https://192.168.1.50/calendars/"),
        ("home_set", "https://127.0.0.1/calendars/"),
        ("calendar", "https://192.168.1.50/calendars/work/"),
        ("calendar", "https://127.0.0.1/calendars/work/"),
    ],
)
def test_discover_caldav_calendars_blocks_public_to_private_xml_pivot(
    monkeypatch: pytest.MonkeyPatch, pivot_stage: str, pivot_url: str
) -> None:
    def _fake_setting(section: str, key: str | None = None, default=None):
        if section == "web_security" and key == "allowed_hosts":
            return ["127.0.0.1"]
        return default

    monkeypatch.setattr(egress, "get_cli_setting", _fake_setting)
    seen_hosts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_hosts.append(request.url.host)
        if request.url.path == "/dav/":
            if pivot_stage == "principal":
                return _xml_response(
                    207,
                    f"""<?xml version="1.0" encoding="utf-8"?>
                    <d:multistatus xmlns:d="DAV:">
                      <d:response>
                        <d:href>/dav/</d:href>
                        <d:propstat>
                          <d:prop>
                            <d:resourcetype><d:collection/></d:resourcetype>
                            <d:current-user-principal><d:href>{pivot_url}</d:href></d:current-user-principal>
                          </d:prop>
                          <d:status>HTTP/1.1 200 OK</d:status>
                        </d:propstat>
                      </d:response>
                    </d:multistatus>""",
                )
            home_href = pivot_url if pivot_stage == "home_set" else "/dav/calendars/"
            return _xml_response(
                207,
                f"""<?xml version="1.0" encoding="utf-8"?>
                <d:multistatus xmlns:d="DAV:" xmlns:c="urn:ietf:params:xml:ns:caldav">
                  <d:response>
                    <d:href>/dav/</d:href>
                    <d:propstat>
                      <d:prop>
                        <d:resourcetype><d:collection/></d:resourcetype>
                        <c:calendar-home-set><d:href>{home_href}</d:href></c:calendar-home-set>
                      </d:prop>
                      <d:status>HTTP/1.1 200 OK</d:status>
                    </d:propstat>
                  </d:response>
                </d:multistatus>""",
            )
        return _xml_response(
            207,
            f"""<?xml version="1.0" encoding="utf-8"?>
            <d:multistatus xmlns:d="DAV:" xmlns:c="urn:ietf:params:xml:ns:caldav">
              <d:response>
                <d:href>{pivot_url}</d:href>
                <d:propstat>
                  <d:prop>
                    <d:resourcetype><d:collection/><c:calendar/></d:resourcetype>
                    <d:displayname>Pivot</d:displayname>
                  </d:prop>
                  <d:status>HTTP/1.1 200 OK</d:status>
                </d:propstat>
              </d:response>
            </d:multistatus>""",
        )

    with _make_client(handler) as client:
        with pytest.raises(CalendarValidationError):
            discover_caldav_calendars(
                "https://caldav.example.com/dav/",
                _basic_secret(),
                client=client,
            )

    assert "192.168.1.50" not in seen_hosts
    assert "127.0.0.1" not in seen_hosts


def test_discover_caldav_calendars_sticky_origin_after_step1_redirect() -> None:
    auth_seen: list[tuple[str, str | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        auth_seen.append((str(request.url), request.headers.get("Authorization")))
        if request.url.host == "a.example.com" and request.url.path == "/dav/":
            return httpx.Response(
                302,
                headers={"Location": "https://b.example.com/dav/"},
            )
        if request.url.host == "b.example.com" and request.url.path == "/dav/":
            return _xml_response(
                207,
                """<?xml version="1.0" encoding="utf-8"?>
                <d:multistatus xmlns:d="DAV:">
                  <d:response>
                    <d:href>/dav/</d:href>
                    <d:propstat>
                      <d:prop>
                        <d:resourcetype><d:collection/></d:resourcetype>
                        <d:current-user-principal>
                          <d:href>https://a.example.com/principal/</d:href>
                        </d:current-user-principal>
                      </d:prop>
                      <d:status>HTTP/1.1 200 OK</d:status>
                    </d:propstat>
                  </d:response>
                </d:multistatus>""",
            )
        if request.url.host == "a.example.com" and request.url.path == "/principal/":
            return _xml_response(
                207,
                """<?xml version="1.0" encoding="utf-8"?>
                <d:multistatus xmlns:d="DAV:" xmlns:c="urn:ietf:params:xml:ns:caldav">
                  <d:response>
                    <d:href>/principal/</d:href>
                    <d:propstat>
                      <d:prop>
                        <c:calendar-home-set>
                          <d:href>https://a.example.com/home/</d:href>
                        </c:calendar-home-set>
                      </d:prop>
                      <d:status>HTTP/1.1 200 OK</d:status>
                    </d:propstat>
                  </d:response>
                </d:multistatus>""",
            )
        return _xml_response(207, '<d:multistatus xmlns:d="DAV:"/>')

    # Cross-origin 302 refuses forwarding a non-empty PROPFIND body, so simulate
    # Step 1 returning a redirected final_url on b.example.com and verify the
    # sticky origin policy withholds Authorization on follow-up requests back to a.
    with _make_client(handler) as client:
        real_req = caldav_protocol.caldav_request

        def _step1_redirect_stub(method, url, **kwargs):
            if url == "https://a.example.com/dav/":
                from tldw_chatbook.Calendar_Interop.caldav_egress import CalDavResponse

                auth_seen.append((url, kwargs.get("headers", {}).get("Authorization")))
                return CalDavResponse(
                    status_code=207,
                    headers=httpx.Headers({"Content-Type": "application/xml"}),
                    content=(
                        b'<?xml version="1.0" encoding="utf-8"?>'
                        b'<d:multistatus xmlns:d="DAV:"><d:response><d:href>/dav/</d:href>'
                        b'<d:propstat><d:prop><d:resourcetype><d:collection/></d:resourcetype>'
                        b'<d:current-user-principal><d:href>https://a.example.com/principal/</d:href>'
                        b'</d:current-user-principal></d:prop>'
                        b'<d:status>HTTP/1.1 200 OK</d:status></d:propstat></d:response></d:multistatus>'
                    ),
                    final_url="https://b.example.com/dav/",
                    initial_ip_class="public",
                )
            return real_req(method, url, **kwargs)

        original = caldav_protocol.caldav_request
        caldav_protocol.caldav_request = _step1_redirect_stub  # type: ignore[assignment]
        try:
            items = discover_caldav_calendars(
                "https://a.example.com/dav/",
                _basic_secret(),
                client=client,
            )
        finally:
            caldav_protocol.caldav_request = original  # type: ignore[assignment]

    assert items == []
    assert auth_seen[0][0] == "https://a.example.com/dav/"
    assert auth_seen[0][1] is not None
    follow_ups = [(u, a) for u, a in auth_seen if u != "https://a.example.com/dav/"]
    assert len(follow_ups) == 2
    assert all(auth is None for _url, auth in follow_ups)


# ---------------------------------------------------------------------------
# fetch_caldav_calendar_events
# ---------------------------------------------------------------------------


def _sample_vevent_ics(uid: str, summary: str, dtstart: str = "20261215T100000Z", dtend: str = "20261215T110000Z") -> str:
    return (
        "BEGIN:VCALENDAR\r\n"
        "VERSION:2.0\r\n"
        "PRODID:-//Test//Test//EN\r\n"
        "BEGIN:VEVENT\r\n"
        f"UID:{uid}\r\n"
        f"DTSTART:{dtstart}\r\n"
        f"DTEND:{dtend}\r\n"
        f"SUMMARY:{summary}\r\n"
        "END:VEVENT\r\n"
        "END:VCALENDAR\r\n"
    )


def test_fetch_caldav_events_unchanged_ctag_skips_report() -> None:
    methods: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        methods.append(request.method)
        return _xml_response(
            207,
            """<?xml version="1.0" encoding="utf-8"?>
            <d:multistatus xmlns:d="DAV:" xmlns:cs="http://calendarserver.org/ns/">
              <d:response>
                <d:href>/dav/alice/work/</d:href>
                <d:propstat>
                  <d:prop><cs:getctag>ctag-42</cs:getctag></d:prop>
                  <d:status>HTTP/1.1 200 OK</d:status>
                </d:propstat>
              </d:response>
            </d:multistatus>""",
        )

    with _make_client(handler) as client:
        outcome = fetch_caldav_calendar_events(
            "https://caldav.example.com/dav/alice/work/",
            _basic_secret(),
            window_start=datetime(2026, 12, 1, tzinfo=timezone.utc),
            window_end=datetime(2026, 12, 31, tzinfo=timezone.utc),
            known_ctag="ctag-42",
            force_full_scan=False,
            client=client,
        )

    assert isinstance(outcome, CalDavFetchOutcome)
    assert methods == ["PROPFIND"]
    assert outcome.unchanged is True
    assert outcome.ctag == "ctag-42"
    assert outcome.partial is False
    assert outcome.events == []
    assert outcome.seen_source_uids == set()


def test_fetch_caldav_events_calendar_query_parses_events_and_etag() -> None:
    seen_requests: list[tuple[str, str]] = []
    ics = _sample_vevent_ics("ev-1", "Team Sync")

    def handler(request: httpx.Request) -> httpx.Response:
        body = request.content.decode("utf-8")
        seen_requests.append((request.method, body))
        if request.method == "PROPFIND":
            return _xml_response(
                207,
                """<?xml version="1.0" encoding="utf-8"?>
                <d:multistatus xmlns:d="DAV:" xmlns:cs="http://calendarserver.org/ns/">
                  <d:response>
                    <d:href>/dav/alice/work/</d:href>
                    <d:propstat>
                      <d:prop><cs:getctag>ctag-new</cs:getctag></d:prop>
                      <d:status>HTTP/1.1 200 OK</d:status>
                    </d:propstat>
                  </d:response>
                </d:multistatus>""",
            )
        assert "calendar-query" in body
        assert 'start="20261201T000000Z"' in body
        assert 'end="20261231T235959Z"' in body
        return _xml_response(
            207,
            f"""<?xml version="1.0" encoding="utf-8"?>
            <d:multistatus xmlns:d="DAV:" xmlns:c="urn:ietf:params:xml:ns:caldav">
              <d:response>
                <d:href>/dav/alice/work/ev-1.ics</d:href>
                <d:propstat>
                  <d:prop>
                    <d:getetag>"etag-1"</d:getetag>
                    <c:calendar-data>{ics}</c:calendar-data>
                  </d:prop>
                  <d:status>HTTP/1.1 200 OK</d:status>
                </d:propstat>
              </d:response>
            </d:multistatus>""",
        )

    with _make_client(handler) as client:
        outcome = fetch_caldav_calendar_events(
            "https://caldav.example.com/dav/alice/work/",
            _basic_secret(),
            window_start=datetime(2026, 12, 1, 0, 0, 0, tzinfo=timezone.utc),
            window_end=datetime(2026, 12, 31, 23, 59, 59, tzinfo=timezone.utc),
            known_ctag="ctag-old",
            client=client,
        )

    assert [m for m, _ in seen_requests] == ["PROPFIND", "REPORT"]
    assert outcome.unchanged is False
    assert outcome.partial is False
    assert outcome.ctag == "ctag-new"
    assert outcome.seen_source_uids == {"ev-1"}
    assert outcome.skipped_count == 0
    assert len(outcome.events) == 1
    ev = outcome.events[0]
    assert ev.source_uid == "ev-1"
    assert ev.title == "Team Sync"
    assert ev.source_etag == '"etag-1"'


def test_fetch_caldav_events_force_full_scan_ignores_matching_ctag() -> None:
    methods: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        methods.append(request.method)
        if request.method == "PROPFIND":
            return _xml_response(
                207,
                """<?xml version="1.0" encoding="utf-8"?>
                <d:multistatus xmlns:d="DAV:" xmlns:cs="http://calendarserver.org/ns/">
                  <d:response>
                    <d:href>/dav/alice/work/</d:href>
                    <d:propstat>
                      <d:prop><cs:getctag>ctag-same</cs:getctag></d:prop>
                      <d:status>HTTP/1.1 200 OK</d:status>
                    </d:propstat>
                  </d:response>
                </d:multistatus>""",
            )
        return _xml_response(
            207,
            """<?xml version="1.0" encoding="utf-8"?>
            <d:multistatus xmlns:d="DAV:" xmlns:c="urn:ietf:params:xml:ns:caldav"/>""",
        )

    with _make_client(handler) as client:
        outcome = fetch_caldav_calendar_events(
            "https://caldav.example.com/dav/alice/work/",
            _basic_secret(),
            window_start=datetime(2026, 12, 1, tzinfo=timezone.utc),
            window_end=datetime(2026, 12, 31, tzinfo=timezone.utc),
            known_ctag="ctag-same",
            force_full_scan=True,
            client=client,
        )

    assert methods == ["PROPFIND", "REPORT"]
    assert outcome.unchanged is False


@pytest.mark.parametrize("fallback_trigger", [400, 501, 415, "omit_payload"])
def test_fetch_caldav_events_multiget_fallback_skips_unchanged_etags(
    fallback_trigger: int | str,
) -> None:
    requested_multiget_hrefs: list[str] = []
    report_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal report_count
        body = request.content.decode("utf-8")
        if request.method == "PROPFIND" and request.headers.get("Depth") == "0":
            return _xml_response(
                207,
                """<?xml version="1.0" encoding="utf-8"?>
                <d:multistatus xmlns:d="DAV:" xmlns:cs="http://calendarserver.org/ns/">
                  <d:response>
                    <d:href>/dav/alice/work/</d:href>
                    <d:propstat>
                      <d:prop><cs:getctag>ctag-2</cs:getctag></d:prop>
                      <d:status>HTTP/1.1 200 OK</d:status>
                    </d:propstat>
                  </d:response>
                </d:multistatus>""",
            )
        if request.method == "REPORT" and "calendar-query" in body:
            report_count += 1
            if fallback_trigger == "omit_payload":
                return _xml_response(
                    207,
                    """<?xml version="1.0" encoding="utf-8"?>
                    <d:multistatus xmlns:d="DAV:">
                      <d:response>
                        <d:href>/dav/alice/work/unchanged.ics</d:href>
                        <d:propstat>
                          <d:prop><d:getetag>"etag-same"</d:getetag></d:prop>
                          <d:status>HTTP/1.1 200 OK</d:status>
                        </d:propstat>
                      </d:response>
                    </d:multistatus>""",
                )
            return httpx.Response(int(fallback_trigger), text="Unsupported")
        if request.method == "PROPFIND" and request.headers.get("Depth") == "1":
            return _xml_response(
                207,
                """<?xml version="1.0" encoding="utf-8"?>
                <d:multistatus xmlns:d="DAV:" xmlns:c="urn:ietf:params:xml:ns:caldav">
                  <d:response>
                    <d:href>/dav/alice/work/</d:href>
                    <d:propstat>
                      <d:prop><d:resourcetype><d:collection/><c:calendar/></d:resourcetype></d:prop>
                      <d:status>HTTP/1.1 200 OK</d:status>
                    </d:propstat>
                  </d:response>
                  <d:response>
                    <d:href>/dav/alice/work/unchanged.ics</d:href>
                    <d:propstat>
                      <d:prop>
                        <d:resourcetype/>
                        <d:getetag>"etag-same"</d:getetag>
                      </d:prop>
                      <d:status>HTTP/1.1 200 OK</d:status>
                    </d:propstat>
                  </d:response>
                  <d:response>
                    <d:href>/dav/alice/work/updated.ics</d:href>
                    <d:propstat>
                      <d:prop>
                        <d:resourcetype/>
                        <d:getetag>"etag-new"</d:getetag>
                      </d:prop>
                      <d:status>HTTP/1.1 200 OK</d:status>
                    </d:propstat>
                  </d:response>
                </d:multistatus>""",
            )
        if request.method == "REPORT" and "calendar-multiget" in body:
            assert request.headers.get("Depth") == "0"
            report_count += 1
            for href in ("unchanged.ics", "updated.ics"):
                if href in body:
                    requested_multiget_hrefs.append(href)
            ics = _sample_vevent_ics("ev-updated", "Updated Meeting")
            return _xml_response(
                207,
                f"""<?xml version="1.0" encoding="utf-8"?>
                <d:multistatus xmlns:d="DAV:" xmlns:c="urn:ietf:params:xml:ns:caldav">
                  <d:response>
                    <d:href>/dav/alice/work/updated.ics</d:href>
                    <d:propstat>
                      <d:prop>
                        <d:getetag>"etag-new"</d:getetag>
                        <c:calendar-data>{ics}</c:calendar-data>
                      </d:prop>
                      <d:status>HTTP/1.1 200 OK</d:status>
                    </d:propstat>
                  </d:response>
                </d:multistatus>""",
            )
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    with _make_client(handler) as client:
        outcome = fetch_caldav_calendar_events(
            "https://caldav.example.com/dav/alice/work/",
            _basic_secret(),
            window_start=datetime(2026, 12, 1, tzinfo=timezone.utc),
            window_end=datetime(2026, 12, 31, tzinfo=timezone.utc),
            known_ctag="ctag-1",
            known_etags={
                "https://caldav.example.com/dav/alice/work/unchanged.ics": '"etag-same"',
                "https://caldav.example.com/dav/alice/work/updated.ics": '"etag-old"',
            },
            client=client,
        )

    assert report_count == 2
    assert requested_multiget_hrefs == ["updated.ics"]
    assert outcome.unchanged is False
    assert outcome.unchanged_hrefs == {"/dav/alice/work/unchanged.ics"}
    assert outcome.events[0].metadata["source_href"] == "/dav/alice/work/updated.ics"
    assert outcome.partial is False
    assert outcome.seen_source_uids == {"ev-updated"}
    assert [ev.title for ev in outcome.events] == ["Updated Meeting"]
    assert outcome.events[0].source_etag == '"etag-new"'


def test_fetch_caldav_events_multiget_batches_in_chunks_of_50() -> None:
    batch_sizes: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = request.content.decode("utf-8")
        if request.method == "PROPFIND" and request.headers.get("Depth") == "0":
            return _xml_response(207, '<d:multistatus xmlns:d="DAV:"/>')
        if request.method == "REPORT" and "calendar-query" in body:
            return httpx.Response(501, text="Not Implemented")
        if request.method == "PROPFIND" and request.headers.get("Depth") == "1":
            entries = "".join(
                f"""<d:response>
                  <d:href>/dav/cal/ev-{i}.ics</d:href>
                  <d:propstat>
                    <d:prop><d:resourcetype/><d:getetag>"e{i}"</d:getetag></d:prop>
                    <d:status>HTTP/1.1 200 OK</d:status>
                  </d:propstat>
                </d:response>"""
                for i in range(65)
            )
            return _xml_response(
                207,
                f'<d:multistatus xmlns:d="DAV:">{entries}</d:multistatus>',
            )
        if request.method == "REPORT" and "calendar-multiget" in body:
            batch_sizes.append(body.count("<d:href>"))
            return _xml_response(207, '<d:multistatus xmlns:d="DAV:"/>')
        raise AssertionError(f"Unexpected: {request.method} {request.url}")

    with _make_client(handler) as client:
        fetch_caldav_calendar_events(
            "https://caldav.example.com/dav/cal/",
            _basic_secret(),
            window_start=datetime(2026, 12, 1, tzinfo=timezone.utc),
            window_end=datetime(2026, 12, 31, tzinfo=timezone.utc),
            client=client,
        )

    assert batch_sizes == [50, 15]


def test_fetch_caldav_events_truncation_sets_partial_true() -> None:
    total = MAX_CALDAV_ITEMS_PER_SYNC + 5
    vevents = "".join(
        "BEGIN:VEVENT\r\n"
        f"UID:bulk-{i}\r\n"
        "DTSTART:20261215T100000Z\r\n"
        "DTEND:20261215T103000Z\r\n"
        f"SUMMARY:Event {i}\r\n"
        "END:VEVENT\r\n"
        for i in range(total)
    )
    ics = f"BEGIN:VCALENDAR\r\nVERSION:2.0\r\n{vevents}END:VCALENDAR\r\n"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "PROPFIND":
            return _xml_response(207, '<d:multistatus xmlns:d="DAV:"/>')
        return _xml_response(
            207,
            f"""<?xml version="1.0" encoding="utf-8"?>
            <d:multistatus xmlns:d="DAV:" xmlns:c="urn:ietf:params:xml:ns:caldav">
              <d:response>
                <d:href>/dav/alice/work/bulk.ics</d:href>
                <d:propstat>
                  <d:prop>
                    <d:getetag>"etag-bulk"</d:getetag>
                    <c:calendar-data>{ics}</c:calendar-data>
                  </d:prop>
                  <d:status>HTTP/1.1 200 OK</d:status>
                </d:propstat>
              </d:response>
            </d:multistatus>""",
        )

    with _make_client(handler) as client:
        outcome = fetch_caldav_calendar_events(
            "https://caldav.example.com/dav/alice/work/",
            _basic_secret(),
            window_start=datetime(2026, 12, 1, tzinfo=timezone.utc),
            window_end=datetime(2026, 12, 31, tzinfo=timezone.utc),
            client=client,
        )

    assert outcome.partial is True
    assert len(outcome.events) == MAX_CALDAV_ITEMS_PER_SYNC
    assert len(outcome.seen_source_uids) == MAX_CALDAV_ITEMS_PER_SYNC
    assert any("limit" in w.lower() or "truncat" in w.lower() for w in outcome.warnings)


def test_fetch_caldav_events_401_raises_sync_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text="Unauthorized")

    with _make_client(handler) as client:
        with pytest.raises(caldav_protocol.CalendarAuthError, match="401"):
            fetch_caldav_calendar_events(
                "https://caldav.example.com/dav/alice/work/",
                _basic_secret(),
                window_start=datetime(2026, 12, 1, tzinfo=timezone.utc),
                window_end=datetime(2026, 12, 31, tzinfo=timezone.utc),
                client=client,
            )


def test_fetch_caldav_events_mixed_inline_and_omitted_calendar_data() -> None:
    requests_seen: list[tuple[str, str, str]] = []
    multiget_bodies: list[str] = []
    inline_ics = _sample_vevent_ics("ev-inline", "Inline Event")
    missing_ics = _sample_vevent_ics("ev-missing", "Fetched Via Multiget")

    def handler(request: httpx.Request) -> httpx.Response:
        body = request.content.decode("utf-8")
        depth = request.headers.get("Depth", "")
        requests_seen.append((request.method, depth, request.url.path))
        if request.method == "PROPFIND" and depth == "0":
            return _xml_response(
                207,
                """<?xml version="1.0" encoding="utf-8"?>
                <d:multistatus xmlns:d="DAV:" xmlns:cs="http://calendarserver.org/ns/">
                  <d:response>
                    <d:href>/dav/alice/work/</d:href>
                    <d:propstat>
                      <d:prop><cs:getctag>ctag-mixed-2</cs:getctag></d:prop>
                      <d:status>HTTP/1.1 200 OK</d:status>
                    </d:propstat>
                  </d:response>
                </d:multistatus>""",
            )
        if request.method == "REPORT" and "calendar-query" in body:
            return _xml_response(
                207,
                f"""<?xml version="1.0" encoding="utf-8"?>
                <d:multistatus xmlns:d="DAV:" xmlns:c="urn:ietf:params:xml:ns:caldav">
                  <d:response>
                    <d:href>/dav/alice/work/inline.ics</d:href>
                    <d:propstat>
                      <d:prop>
                        <d:getetag>"etag-inline"</d:getetag>
                        <c:calendar-data>{inline_ics}</c:calendar-data>
                      </d:prop>
                      <d:status>HTTP/1.1 200 OK</d:status>
                    </d:propstat>
                  </d:response>
                  <d:response>
                    <d:href>/dav/alice/work/missing-changed.ics</d:href>
                    <d:propstat>
                      <d:prop>
                        <d:getetag>"etag-new"</d:getetag>
                      </d:prop>
                      <d:status>HTTP/1.1 200 OK</d:status>
                    </d:propstat>
                  </d:response>
                  <d:response>
                    <d:href>/dav/alice/work/missing-unchanged.ics</d:href>
                    <d:propstat>
                      <d:prop>
                        <d:getetag>"etag-same"</d:getetag>
                      </d:prop>
                      <d:status>HTTP/1.1 200 OK</d:status>
                    </d:propstat>
                  </d:response>
                </d:multistatus>""",
            )
        if request.method == "REPORT" and "calendar-multiget" in body:
            multiget_bodies.append(body)
            return _xml_response(
                207,
                f"""<?xml version="1.0" encoding="utf-8"?>
                <d:multistatus xmlns:d="DAV:" xmlns:c="urn:ietf:params:xml:ns:caldav">
                  <d:response>
                    <d:href>/dav/alice/work/missing-changed.ics</d:href>
                    <d:propstat>
                      <d:prop>
                        <d:getetag>"etag-new"</d:getetag>
                        <c:calendar-data>{missing_ics}</c:calendar-data>
                      </d:prop>
                      <d:status>HTTP/1.1 200 OK</d:status>
                    </d:propstat>
                  </d:response>
                </d:multistatus>""",
            )
        raise AssertionError(f"Unexpected request: {request.method} {depth} {request.url}")

    with _make_client(handler) as client:
        outcome = fetch_caldav_calendar_events(
            "https://caldav.example.com/dav/alice/work/",
            _basic_secret(),
            window_start=datetime(2026, 12, 1, tzinfo=timezone.utc),
            window_end=datetime(2026, 12, 31, tzinfo=timezone.utc),
            known_ctag="ctag-mixed-1",
            known_etags={
                "https://caldav.example.com/dav/alice/work/missing-changed.ics": '"etag-old"',
                "https://caldav.example.com/dav/alice/work/missing-unchanged.ics": '"etag-same"',
            },
            client=client,
        )

    assert requests_seen == [
        ("PROPFIND", "0", "/dav/alice/work/"),
        ("REPORT", "1", "/dav/alice/work/"),
        ("REPORT", "0", "/dav/alice/work/"),
    ]
    assert len(multiget_bodies) == 1
    assert "missing-changed.ics" in multiget_bodies[0]
    assert "missing-unchanged.ics" not in multiget_bodies[0]
    assert "inline.ics" not in multiget_bodies[0]
    assert outcome.partial is False
    assert outcome.seen_source_uids == {"ev-inline", "ev-missing"}
    assert [ev.title for ev in outcome.events] == ["Inline Event", "Fetched Via Multiget"]
    assert outcome.unchanged_hrefs == {"/dav/alice/work/missing-unchanged.ics"}


# ---------------------------------------------------------------------------
# parse_ics_vevents
# ---------------------------------------------------------------------------


def test_parse_ics_unfolds_lines_and_unescapes_text() -> None:
    ics = (
        "BEGIN:VCALENDAR\r\n"
        "VERSION:2.0\r\n"
        "BEGIN:VEVENT\r\n"
        "UID:fold-1\r\n"
        "DTSTART:20261220T150000Z\r\n"
        "DTEND:20261220T160000Z\r\n"
        "SUMMARY:Quarter\\, Review;\r\n"
        " Planning\r\n"
        "\tSession\r\n"
        "DESCRIPTION:Line 1\\nLine 2\\NLiteral \\\\n backslash\\\\end\\, ok\\; yes\r\n"
        "LOCATION:Room A\\, Floor 3\r\n"
        "STATUS:TENTATIVE\r\n"
        "LAST-MODIFIED:20261219T080000Z\r\n"
        "END:VEVENT\r\n"
        "END:VCALENDAR\r\n"
    )
    events, warnings = parse_ics_vevents(ics, source_etag='"etag-f"')
    assert warnings == []
    assert len(events) == 1
    ev = events[0]
    assert isinstance(ev, ParsedCalDavEvent)
    assert ev.source_uid == "fold-1"
    assert ev.title == "Quarter, Review;PlanningSession"
    assert ev.description == "Line 1\nLine 2\nLiteral \\n backslash\\end, ok; yes"
    assert ev.location == "Room A, Floor 3"
    assert ev.status == "tentative"
    assert ev.source_etag == '"etag-f"'
    assert ev.source_updated_at == "2026-12-19T08:00:00+00:00"
    assert ev.all_day is False
    assert ev.timezone == "UTC"
    assert datetime.fromisoformat(ev.start_at or "") == datetime(
        2026, 12, 20, 15, 0, tzinfo=timezone.utc
    )
    assert datetime.fromisoformat(ev.end_at or "") == datetime(
        2026, 12, 20, 16, 0, tzinfo=timezone.utc
    )


def test_parse_ics_timezones_vtimezone_utc_and_floating() -> None:
    ics = (
        "BEGIN:VCALENDAR\r\n"
        "VERSION:2.0\r\n"
        "BEGIN:VTIMEZONE\r\n"
        "TZID:Custom/Plus530\r\n"
        "BEGIN:STANDARD\r\n"
        "DTSTART:19700101T000000\r\n"
        "TZOFFSETFROM:+0530\r\n"
        "TZOFFSETTO:+0530\r\n"
        "END:STANDARD\r\n"
        "END:VTIMEZONE\r\n"
        "BEGIN:VEVENT\r\n"
        "UID:tz-custom\r\n"
        "DTSTART;TZID=Custom/Plus530:20261220T143000\r\n"
        "DURATION:PT1H30M\r\n"
        "SUMMARY:Custom Zone\r\n"
        "END:VEVENT\r\n"
        "BEGIN:VEVENT\r\n"
        "UID:tz-iana\r\n"
        "DTSTART;TZID=America/New_York:20260715T090000\r\n"
        "DTEND;TZID=America/New_York:20260715T100000\r\n"
        "SUMMARY:NY Summer\r\n"
        "END:VEVENT\r\n"
        "BEGIN:VEVENT\r\n"
        "UID:tz-floating\r\n"
        "DTSTART:20261220T090000\r\n"
        "DURATION:PT45M\r\n"
        "SUMMARY:Floating Event\r\n"
        "END:VEVENT\r\n"
        "END:VCALENDAR\r\n"
    )
    events, warnings = parse_ics_vevents(ics, default_timezone="America/Los_Angeles")
    assert warnings == []
    by_uid = {ev.source_uid: ev for ev in events}

    custom = by_uid["tz-custom"]
    assert custom.timezone is None
    assert custom.metadata["source_tzid"] == "Custom/Plus530"
    assert datetime.fromisoformat(custom.start_at or "").astimezone(timezone.utc) == datetime(
        2026, 12, 20, 9, 0, tzinfo=timezone.utc
    )
    assert datetime.fromisoformat(custom.end_at or "").astimezone(timezone.utc) == datetime(
        2026, 12, 20, 10, 30, tzinfo=timezone.utc
    )

    iana = by_uid["tz-iana"]
    assert iana.timezone == "America/New_York"
    assert datetime.fromisoformat(iana.start_at or "").astimezone(timezone.utc) == datetime(
        2026, 7, 15, 13, 0, tzinfo=timezone.utc
    )
    assert datetime.fromisoformat(iana.end_at or "").astimezone(timezone.utc) == datetime(
        2026, 7, 15, 14, 0, tzinfo=timezone.utc
    )

    floating = by_uid["tz-floating"]
    assert floating.timezone == "America/Los_Angeles"
    assert datetime.fromisoformat(floating.start_at or "").astimezone(timezone.utc) == datetime(
        2026, 12, 20, 17, 0, tzinfo=timezone.utc
    )
    assert datetime.fromisoformat(floating.end_at or "").astimezone(timezone.utc) == datetime(
        2026, 12, 20, 17, 45, tzinfo=timezone.utc
    )


def test_parse_ics_all_day_single_multi_and_duration() -> None:
    ics = (
        "BEGIN:VCALENDAR\r\n"
        "VERSION:2.0\r\n"
        "BEGIN:VEVENT\r\n"
        "UID:allday-no-end\r\n"
        "DTSTART;VALUE=DATE:20261224\r\n"
        "SUMMARY:Eve\r\n"
        "END:VEVENT\r\n"
        "BEGIN:VEVENT\r\n"
        "UID:allday-single\r\n"
        "DTSTART;VALUE=DATE:20261225\r\n"
        "DTEND;VALUE=DATE:20261226\r\n"
        "SUMMARY:Holiday\r\n"
        "END:VEVENT\r\n"
        "BEGIN:VEVENT\r\n"
        "UID:allday-multi\r\n"
        "DTSTART;VALUE=DATE:20261227\r\n"
        "DTEND;VALUE=DATE:20261230\r\n"
        "SUMMARY:Offsite\r\n"
        "END:VEVENT\r\n"
        "BEGIN:VEVENT\r\n"
        "UID:allday-duration\r\n"
        "DTSTART;VALUE=DATE:20261231\r\n"
        "DURATION:P1D\r\n"
        "SUMMARY:New Years Eve\r\n"
        "END:VEVENT\r\n"
        "END:VCALENDAR\r\n"
    )
    events, warnings = parse_ics_vevents(ics)
    assert warnings == []
    by_uid = {ev.source_uid: ev for ev in events}

    assert by_uid["allday-no-end"].all_day is True
    assert by_uid["allday-no-end"].start_at == "2026-12-24"
    assert by_uid["allday-no-end"].end_at is None

    assert by_uid["allday-single"].all_day is True
    assert by_uid["allday-single"].start_at == "2026-12-25"
    assert by_uid["allday-single"].end_at == "2026-12-26"

    assert by_uid["allday-multi"].all_day is True
    assert by_uid["allday-multi"].start_at == "2026-12-27"
    assert by_uid["allday-multi"].end_at == "2026-12-30"

    assert by_uid["allday-duration"].all_day is True
    assert by_uid["allday-duration"].start_at == "2026-12-31"
    assert by_uid["allday-duration"].end_at == "2027-01-01"


def test_parse_ics_recurrence_and_override_source_uid() -> None:
    ics = (
        "BEGIN:VCALENDAR\r\n"
        "VERSION:2.0\r\n"
        "BEGIN:VEVENT\r\n"
        "UID:series-1\r\n"
        "DTSTART:20261207T100000Z\r\n"
        "DTEND:20261207T103000Z\r\n"
        "RRULE:FREQ=WEEKLY;BYDAY=MO,WE\r\n"
        "RDATE:20261215T100000Z,20261218T100000Z\r\n"
        "EXDATE:20261209T100000Z\r\n"
        "EXDATE;TZID=UTC:20261214T100000\r\n"
        "SUMMARY:Standup\r\n"
        "END:VEVENT\r\n"
        "BEGIN:VEVENT\r\n"
        "UID:series-1\r\n"
        "RECURRENCE-ID:20261216T100000Z\r\n"
        "DTSTART:20261216T110000Z\r\n"
        "DTEND:20261216T113000Z\r\n"
        "SUMMARY:Standup (Moved)\r\n"
        "END:VEVENT\r\n"
        "END:VCALENDAR\r\n"
    )
    events, warnings = parse_ics_vevents(ics)
    assert warnings == []
    assert len(events) == 2

    master, override = events
    assert master.source_uid == "series-1"
    assert master.rrule == "FREQ=WEEKLY;BYDAY=MO,WE"
    assert master.rdate == [
        "2026-12-15T10:00:00+00:00",
        "2026-12-18T10:00:00+00:00",
    ]
    assert master.exdate == [
        "2026-12-09T10:00:00+00:00",
        "2026-12-14T10:00:00+00:00",
    ]
    assert master.recurrence_id is None

    assert override.recurrence_id == "2026-12-16T10:00:00+00:00"
    assert override.source_uid == f"series-1::recurrence::{override.recurrence_id}"
    assert override.source_uid != master.source_uid
    assert override.title == "Standup (Moved)"


def test_parse_ics_valarm_does_not_overwrite_vevent_fields() -> None:
    ics = (
        "BEGIN:VCALENDAR\r\n"
        "VERSION:2.0\r\n"
        "BEGIN:VEVENT\r\n"
        "UID:alarm-safe\r\n"
        "DTSTART:20261220T120000Z\r\n"
        "DTEND:20261220T130000Z\r\n"
        "SUMMARY:Board Meeting\r\n"
        "DESCRIPTION:Bring slides\r\n"
        "BEGIN:VALARM\r\n"
        "ACTION:DISPLAY\r\n"
        "TRIGGER:-PT15M\r\n"
        "DURATION:PT5M\r\n"
        "SUMMARY:ALARM SUMMARY OVERWRITE\r\n"
        "DESCRIPTION:ALARM DESCRIPTION OVERWRITE\r\n"
        "END:VALARM\r\n"
        "END:VEVENT\r\n"
        "END:VCALENDAR\r\n"
    )
    events, warnings = parse_ics_vevents(ics)
    assert warnings == []
    assert len(events) == 1
    assert events[0].title == "Board Meeting"
    assert events[0].description == "Bring slides"
    assert datetime.fromisoformat(events[0].end_at or "") == datetime(
        2026, 12, 20, 13, 0, tzinfo=timezone.utc
    )


def test_parse_ics_stray_end_inside_valarm_does_not_leak_alarm_fields() -> None:
    ics = (
        "BEGIN:VCALENDAR\r\n"
        "VERSION:2.0\r\n"
        "BEGIN:VEVENT\r\n"
        "UID:stray-end-alarm\r\n"
        "DTSTART:20261220T120000Z\r\n"
        "DTEND:20261220T130000Z\r\n"
        "SUMMARY:Real Title\r\n"
        "BEGIN:VALARM\r\n"
        "ACTION:DISPLAY\r\n"
        "END:BOGUS\r\n"
        "SUMMARY:ALARM LEAK\r\n"
        "DESCRIPTION:ALARM DESC LEAK\r\n"
        "END:VALARM\r\n"
        "END:VEVENT\r\n"
        "END:VCALENDAR\r\n"
    )
    events, warnings = parse_ics_vevents(ics)
    assert warnings == []
    assert len(events) == 1
    assert events[0].title == "Real Title"
    assert events[0].description is None


def test_parse_ics_custom_vtimezone_with_rrule_warns() -> None:
    ics = (
        "BEGIN:VCALENDAR\r\n"
        "VERSION:2.0\r\n"
        "BEGIN:VTIMEZONE\r\n"
        "TZID:Custom/DstZone\r\n"
        "BEGIN:DAYLIGHT\r\n"
        "DTSTART:19700308T020000\r\n"
        "RRULE:FREQ=YEARLY;BYMONTH=3;BYDAY=2SU\r\n"
        "TZOFFSETFROM:-0500\r\n"
        "TZOFFSETTO:-0400\r\n"
        "END:DAYLIGHT\r\n"
        "BEGIN:STANDARD\r\n"
        "DTSTART:19701101T020000\r\n"
        "RRULE:FREQ=YEARLY;BYMONTH=11;BYDAY=1SU\r\n"
        "TZOFFSETFROM:-0400\r\n"
        "TZOFFSETTO:-0500\r\n"
        "END:STANDARD\r\n"
        "END:VTIMEZONE\r\n"
        "BEGIN:VEVENT\r\n"
        "UID:dst-custom\r\n"
        "DTSTART;TZID=Custom/DstZone:20260715T090000\r\n"
        "SUMMARY:Summer Event\r\n"
        "END:VEVENT\r\n"
        "END:VCALENDAR\r\n"
    )
    events, warnings = parse_ics_vevents(ics)
    assert len(events) == 1
    assert events[0].timezone is None
    assert events[0].metadata["source_tzid"] == "Custom/DstZone"
    assert any(
        "Custom/DstZone" in w and "RRULE" in w and "DST" in w for w in warnings
    )


def test_parse_ics_skips_malformed_vevents_and_keeps_valid_siblings() -> None:
    ics = (
        "BEGIN:VCALENDAR\r\n"
        "VERSION:2.0\r\n"
        "BEGIN:VEVENT\r\n"
        "DTSTART:20261220T100000Z\r\n"
        "SUMMARY:No UID\r\n"
        "END:VEVENT\r\n"
        "BEGIN:VEVENT\r\n"
        "UID:bad-start\r\n"
        "DTSTART:NOT-A-DATE\r\n"
        "SUMMARY:Bad Date\r\n"
        "END:VEVENT\r\n"
        "BEGIN:VEVENT\r\n"
        "UID:good-1\r\n"
        "DTSTART:20261220T100000Z\r\n"
        "SUMMARY:Valid Event\r\n"
        "STATUS:CANCELLED\r\n"
        "END:VEVENT\r\n"
        "END:VCALENDAR\r\n"
    )
    events, warnings = parse_ics_vevents(ics)
    assert len(events) == 1
    assert events[0].source_uid == "good-1"
    assert events[0].status == "cancelled"
    assert len(warnings) == 2


def test_parse_ics_enforces_line_and_property_length_bounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    huge_desc = "A" * 70_000
    ics_prop = (
        "BEGIN:VCALENDAR\r\n"
        "VERSION:2.0\r\n"
        "BEGIN:VEVENT\r\n"
        "UID:oversized-prop\r\n"
        "DTSTART:20261220T100000Z\r\n"
        f"DESCRIPTION:{huge_desc}\r\n"
        "SUMMARY:Still Parsed\r\n"
        "END:VEVENT\r\n"
        "END:VCALENDAR\r\n"
    )
    events, warnings = parse_ics_vevents(ics_prop)
    assert len(events) == 1
    assert events[0].title == "Still Parsed"
    assert events[0].description is None
    assert any("length" in w.lower() or "65536" in w for w in warnings)

    monkeypatch.setattr(caldav_protocol, "_MAX_ICS_LINES", 10)
    many_lines = (
        "BEGIN:VCALENDAR\r\n"
        "VERSION:2.0\r\n"
        "BEGIN:VEVENT\r\n"
        "UID:e1\r\n"
        "DTSTART:20261220T100000Z\r\n"
        "SUMMARY:First\r\n"
        "END:VEVENT\r\n"
        "BEGIN:VEVENT\r\n"
        "UID:e2\r\n"
        "DTSTART:20261221T100000Z\r\n"
        "SUMMARY:Second\r\n"
        "END:VEVENT\r\n"
        "END:VCALENDAR\r\n"
    )
    events2, warnings2 = parse_ics_vevents(many_lines)
    assert len(events2) == 1
    assert events2[0].source_uid == "e1"
    assert any("line" in w.lower() for w in warnings2)


def test_unfold_ics_lines_exact_limit_with_trailing_crlf_not_truncated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(caldav_protocol, "_MAX_ICS_LINES", 8)
    exact_ics = (
        "BEGIN:VCALENDAR\r\n"
        "VERSION:2.0\r\n"
        "BEGIN:VEVENT\r\n"
        "UID:exact-1\r\n"
        "DTSTART:20261220T100000Z\r\n"
        "SUMMARY:Exact\r\n"
        "END:VEVENT\r\n"
        "END:VCALENDAR\r\n"
    )
    warnings: list[str] = []
    lines, truncated = caldav_protocol._unfold_ics_lines(exact_ics, warnings)
    assert truncated is False
    assert warnings == []
    assert len(lines) == 8

    over_ics = exact_ics + "X-EXTRA:1\r\n"
    warnings_over: list[str] = []
    _, truncated_over = caldav_protocol._unfold_ics_lines(over_ics, warnings_over)
    assert truncated_over is True
    assert any("line" in w.lower() for w in warnings_over)


def test_client_scope_disables_trust_env_and_applies_tls_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ssl
    from tldw_chatbook.Utils import tls_trust

    sentinel_ctx = ssl.create_default_context()
    monkeypatch.setattr(tls_trust, "httpx_verify", lambda: sentinel_ctx)
    captured: list[dict[str, object]] = []
    original_client = httpx.Client

    def _recording_client(**kwargs):
        captured.append(dict(kwargs))
        return original_client(transport=httpx.MockTransport(lambda _r: httpx.Response(200)), **kwargs)

    monkeypatch.setattr(httpx, "Client", _recording_client)
    with caldav_protocol._client_scope(None):
        pass

    assert len(captured) == 1
    assert captured[0].get("trust_env") is False
    assert captured[0].get("follow_redirects") is False
    assert captured[0].get("verify") is sentinel_ctx


@pytest.mark.parametrize(
    "raw_duration",
    [
        "P999999999999999W",
        "P999999999999999D",
        "P" + "9" * 5000 + "D",
    ],
)
def test_parse_duration_overflow_raises_calendar_validation_error(raw_duration: str) -> None:
    with pytest.raises(CalendarValidationError):
        caldav_protocol._parse_duration(raw_duration)


def test_parse_ics_vevents_skips_overflowing_duration_vevents_and_keeps_siblings() -> None:
    ics = (
        "BEGIN:VCALENDAR\r\n"
        "VERSION:2.0\r\n"
        "BEGIN:VEVENT\r\n"
        "UID:bad-timedelta-overflow\r\n"
        "DTSTART:20261220T100000Z\r\n"
        "DURATION:P999999999999999W\r\n"
        "SUMMARY:Huge Weeks\r\n"
        "END:VEVENT\r\n"
        "BEGIN:VEVENT\r\n"
        "UID:bad-allday-date-overflow\r\n"
        "DTSTART;VALUE=DATE:20261220\r\n"
        "DURATION:P9999999D\r\n"
        "SUMMARY:Huge All Day\r\n"
        "END:VEVENT\r\n"
        "BEGIN:VEVENT\r\n"
        "UID:bad-timed-date-overflow\r\n"
        "DTSTART:20261220T100000Z\r\n"
        "DURATION:P9999999D\r\n"
        "SUMMARY:Huge Timed\r\n"
        "END:VEVENT\r\n"
        "BEGIN:VEVENT\r\n"
        "UID:good-sibling\r\n"
        "DTSTART:20261221T100000Z\r\n"
        "DURATION:PT1H\r\n"
        "SUMMARY:Valid Sibling\r\n"
        "END:VEVENT\r\n"
        "END:VCALENDAR\r\n"
    )
    events, warnings = parse_ics_vevents(ics)
    assert [ev.source_uid for ev in events] == ["good-sibling"]
    assert len(warnings) >= 3

