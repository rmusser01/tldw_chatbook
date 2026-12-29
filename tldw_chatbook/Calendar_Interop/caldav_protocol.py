"""Pure stateless WebDAV/CalDAV client and bounded RFC 5545 VEVENT parser (ADR-415).

All outbound HTTP requests flow through :func:`caldav_egress.caldav_request`
(read-only verbs only: ``OPTIONS``, ``PROPFIND``, ``REPORT``, ``GET``). All
WebDAV XML responses are parsed with ``defusedxml.ElementTree`` with DTD,
entity expansion, and external entities forbidden. This module intentionally
has no SQLite or ``LocalCalendarDB`` dependency.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone, tzinfo
import re
from typing import Any
from urllib.parse import urljoin
from xml.sax.saxutils import escape as xml_escape
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from defusedxml import DefusedXmlException
from defusedxml import ElementTree as DefusedET
import httpx

from ..Utils import egress
from ..Utils.tls_trust import build_httpx_client
from ..tldw_api.calendar_schemas import ExternalCalendarDiscoveryItem
from .caldav_credentials import CalDavSecret
from .caldav_egress import (
    DEFAULT_CALDAV_TIMEOUT,
    caldav_request,
    validate_caldav_url,
)
from .errors import (
    CalendarAuthError,
    CalendarError,
    CalendarSyncError,
    CalendarValidationError,
)

MAX_CALDAV_ITEMS_PER_SYNC: int = 5000
_MAX_ICS_LINES: int = 200_000
_MAX_ICS_PROPERTY_LENGTH: int = 65_536
_MULTIGET_BATCH_SIZE: int = 50

_NS_DAV = "DAV:"
_NS_CALDAV = "urn:ietf:params:xml:ns:caldav"
_NS_CS = "http://calendarserver.org/ns/"

_TAG_MULTISTATUS = f"{{{_NS_DAV}}}multistatus"
_TAG_RESPONSE = f"{{{_NS_DAV}}}response"
_TAG_HREF = f"{{{_NS_DAV}}}href"
_TAG_PROPSTAT = f"{{{_NS_DAV}}}propstat"
_TAG_PROP = f"{{{_NS_DAV}}}prop"
_TAG_STATUS = f"{{{_NS_DAV}}}status"
_TAG_RESOURCETYPE = f"{{{_NS_DAV}}}resourcetype"
_TAG_COLLECTION = f"{{{_NS_DAV}}}collection"
_TAG_DISPLAYNAME = f"{{{_NS_DAV}}}displayname"
_TAG_CURRENT_USER_PRINCIPAL = f"{{{_NS_DAV}}}current-user-principal"
_TAG_SYNC_TOKEN = f"{{{_NS_DAV}}}sync-token"
_TAG_GETETAG = f"{{{_NS_DAV}}}getetag"
_TAG_CALENDAR = f"{{{_NS_CALDAV}}}calendar"
_TAG_CALENDAR_HOME_SET = f"{{{_NS_CALDAV}}}calendar-home-set"
_TAG_SUPPORTED_COMPONENTS = f"{{{_NS_CALDAV}}}supported-calendar-component-set"
_TAG_COMP = f"{{{_NS_CALDAV}}}comp"
_TAG_CALENDAR_DATA = f"{{{_NS_CALDAV}}}calendar-data"
_TAG_GETCTAG = f"{{{_NS_CS}}}getctag"

_STATUS_CODE_RE = re.compile(r"\b([1-5]\d{2})\b")
_ICS_TEMPORAL_RE = re.compile(
    r"^(\d{4})(\d{2})(\d{2})(?:T(\d{2})(\d{2})(\d{2})(Z)?)?$",
    re.IGNORECASE,
)
_ICS_DURATION_RE = re.compile(
    r"^([+-])?P(?:(\d+)W)?(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?)?$",
    re.IGNORECASE,
)
_TZ_OFFSET_RE = re.compile(r"^([+-])(\d{2})(\d{2})(\d{2})?$")
_TEXT_UNESCAPE_RE = re.compile(r"\\(.)")
_TEXT_UNESCAPE_MAP: dict[str, str] = {
    "\\": "\\",
    "n": "\n",
    "N": "\n",
    ",": ",",
    ";": ";",
}

_VALID_STATUSES: dict[str, str] = {
    "CONFIRMED": "confirmed",
    "TENTATIVE": "tentative",
    "CANCELLED": "cancelled",
    "CANCELED": "cancelled",
}

_WINDOWS_TZ_ALIASES: dict[str, str] = {
    "UTC": "UTC",
    "Coordinated Universal Time": "UTC",
    "GMT Standard Time": "Europe/London",
    "Greenwich Standard Time": "Atlantic/Reykjavik",
    "W. Europe Standard Time": "Europe/Berlin",
    "Central Europe Standard Time": "Europe/Budapest",
    "Central European Standard Time": "Europe/Warsaw",
    "Romance Standard Time": "Europe/Paris",
    "Eastern Standard Time": "America/New_York",
    "Central Standard Time": "America/Chicago",
    "Mountain Standard Time": "America/Denver",
    "Pacific Standard Time": "America/Los_Angeles",
    "US Eastern Standard Time": "America/Indiana/Indianapolis",
    "US Mountain Standard Time": "America/Phoenix",
    "Alaskan Standard Time": "America/Anchorage",
    "Hawaiian Standard Time": "Pacific/Honolulu",
    "India Standard Time": "Asia/Kolkata",
    "China Standard Time": "Asia/Shanghai",
    "Tokyo Standard Time": "Asia/Tokyo",
    "Korea Standard Time": "Asia/Seoul",
    "AUS Eastern Standard Time": "Australia/Sydney",
    "New Zealand Standard Time": "Pacific/Auckland",
}

_PROPFIND_VERIFY_XML = (
    '<?xml version="1.0" encoding="utf-8"?>'
    '<d:propfind xmlns:d="DAV:">'
    "<d:prop>"
    "<d:current-user-principal/>"
    "<d:resourcetype/>"
    "</d:prop>"
    "</d:propfind>"
)
_PROPFIND_DISCOVER_ROOT_XML = (
    '<?xml version="1.0" encoding="utf-8"?>'
    '<d:propfind xmlns:d="DAV:" xmlns:c="urn:ietf:params:xml:ns:caldav"'
    ' xmlns:cs="http://calendarserver.org/ns/">'
    "<d:prop>"
    "<d:resourcetype/>"
    "<d:displayname/>"
    "<d:current-user-principal/>"
    "<c:calendar-home-set/>"
    "<c:supported-calendar-component-set/>"
    "<cs:getctag/>"
    "<d:sync-token/>"
    "</d:prop>"
    "</d:propfind>"
)
_PROPFIND_HOME_SET_XML = (
    '<?xml version="1.0" encoding="utf-8"?>'
    '<d:propfind xmlns:d="DAV:" xmlns:c="urn:ietf:params:xml:ns:caldav">'
    "<d:prop>"
    "<c:calendar-home-set/>"
    "</d:prop>"
    "</d:propfind>"
)
_PROPFIND_COLLECTIONS_XML = (
    '<?xml version="1.0" encoding="utf-8"?>'
    '<d:propfind xmlns:d="DAV:" xmlns:c="urn:ietf:params:xml:ns:caldav"'
    ' xmlns:cs="http://calendarserver.org/ns/">'
    "<d:prop>"
    "<d:resourcetype/>"
    "<d:displayname/>"
    "<c:supported-calendar-component-set/>"
    "<cs:getctag/>"
    "<d:sync-token/>"
    "</d:prop>"
    "</d:propfind>"
)
_PROPFIND_CTAG_XML = (
    '<?xml version="1.0" encoding="utf-8"?>'
    '<d:propfind xmlns:d="DAV:" xmlns:cs="http://calendarserver.org/ns/">'
    "<d:prop>"
    "<cs:getctag/>"
    "</d:prop>"
    "</d:propfind>"
)
_PROPFIND_ETAGS_XML = (
    '<?xml version="1.0" encoding="utf-8"?>'
    '<d:propfind xmlns:d="DAV:">'
    "<d:prop>"
    "<d:resourcetype/>"
    "<d:getetag/>"
    "</d:prop>"
    "</d:propfind>"
)

_XML_HEADERS: dict[str, str] = {"Content-Type": "application/xml; charset=utf-8"}
_MULTIGET_FALLBACK_STATUSES: frozenset[int] = frozenset({400, 415, 501})


@dataclass(frozen=True)
class CalDavVerifyOutcome:
    """Result of probing a CalDAV server account."""

    verified: bool
    status: str
    error: str | None = None
    principal_url: str | None = None


@dataclass(frozen=True)
class ParsedCalDavEvent:
    """Normalized ``VEVENT`` extracted from an iCalendar payload."""

    source_uid: str
    title: str
    description: str | None
    location: str | None
    start_at: str | None
    end_at: str | None
    timezone: str | None
    all_day: bool
    status: str
    source_etag: str | None
    source_updated_at: str | None
    rrule: str | None
    rdate: list[str]
    exdate: list[str]
    recurrence_id: str | None
    metadata: dict[str, Any]


@dataclass(frozen=True)
class CalDavFetchOutcome:
    """Result of fetching events from a remote CalDAV calendar collection."""

    ctag: str | None
    unchanged: bool
    partial: bool
    events: list[ParsedCalDavEvent]
    seen_source_uids: set[str]
    skipped_count: int
    warnings: list[str]
    unchanged_hrefs: set[str] = field(default_factory=set)


@dataclass(frozen=True)
class _DavResource:
    href: str
    is_collection: bool
    is_calendar: bool
    display_name: str | None
    principal_href: str | None
    calendar_home_href: str | None
    supported_components: tuple[str, ...] | None
    ctag: str | None
    sync_token: str | None
    etag: str | None
    calendar_data: str | None


@dataclass(frozen=True)
class _VTimezoneRule:
    dtstart: datetime | None
    offset: tzinfo
    is_standard: bool
    rrule: str | None = None


# ---------------------------------------------------------------------------
# HTTP / XML helpers
# ---------------------------------------------------------------------------


@contextmanager
def _client_scope(client: httpx.Client | None) -> Iterator[httpx.Client]:
    if client is not None:
        yield client
        return
    with build_httpx_client(
        timeout=DEFAULT_CALDAV_TIMEOUT,
        follow_redirects=False,
        trust_env=False,
    ) as temp:
        yield temp


def _auth_headers(secret: CalDavSecret | None, extra: Mapping[str, str]) -> dict[str, str]:
    headers = secret.build_auth_headers() if secret is not None else {}
    headers.update(extra)
    return headers


def _has_control_chars(value: str) -> bool:
    return any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value)


def _format_utc_compact(dt: datetime) -> str:
    """Format a UTC instant in RFC 5545 basic wire syntax (``YYYYMMDDTHHMMSSZ``)."""
    aware = dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    utc_dt = aware.astimezone(timezone.utc)
    return (
        f"{utc_dt.year:04d}{utc_dt.month:02d}{utc_dt.day:02d}"
        f"T{utc_dt.hour:02d}{utc_dt.minute:02d}{utc_dt.second:02d}Z"
    )


def _build_calendar_query_xml(window_start: datetime, window_end: datetime) -> str:
    start_utc = window_start if window_start.tzinfo else window_start.replace(tzinfo=timezone.utc)
    end_utc = window_end if window_end.tzinfo else window_end.replace(tzinfo=timezone.utc)
    if end_utc.astimezone(timezone.utc) <= start_utc.astimezone(timezone.utc):
        raise CalendarValidationError("CalDAV query window_end must be after window_start")
    start_str = _format_utc_compact(start_utc)
    end_str = _format_utc_compact(end_utc)
    return (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<c:calendar-query xmlns:d="DAV:" xmlns:c="urn:ietf:params:xml:ns:caldav">'
        "<d:prop>"
        "<d:getetag/>"
        "<c:calendar-data/>"
        "</d:prop>"
        "<c:filter>"
        '<c:comp-filter name="VCALENDAR">'
        '<c:comp-filter name="VEVENT">'
        f'<c:time-range start="{start_str}" end="{end_str}"/>'
        "</c:comp-filter>"
        "</c:comp-filter>"
        "</c:filter>"
        "</c:calendar-query>"
    )


def _build_multiget_xml(hrefs: Sequence[str]) -> str:
    href_nodes: list[str] = []
    for href in hrefs:
        if _has_control_chars(href):
            raise CalendarValidationError("CalDAV resource href contains control characters")
        href_nodes.append(f"<d:href>{xml_escape(href)}</d:href>")
    return (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<c:calendar-multiget xmlns:d="DAV:" xmlns:c="urn:ietf:params:xml:ns:caldav">'
        "<d:prop>"
        "<d:getetag/>"
        "<c:calendar-data/>"
        "</d:prop>"
        f"{''.join(href_nodes)}"
        "</c:calendar-multiget>"
    )


def _parse_xml(raw: bytes | str) -> Any:
    try:
        return DefusedET.fromstring(
            raw,
            forbid_dtd=True,
            forbid_entities=True,
            forbid_external=True,
        )
    except (DefusedXmlException, DefusedET.ParseError, ValueError, TypeError):
        raise CalendarSyncError("Invalid or unsafe WebDAV XML response") from None


def _is_2xx_propstat(propstat_elem: Any) -> bool:
    status_elem = propstat_elem.find(_TAG_STATUS)
    if status_elem is None or not status_elem.text:
        return False
    match = _STATUS_CODE_RE.search(status_elem.text)
    if not match:
        return False
    code = int(match.group(1))
    return 200 <= code < 300


def _child_text(parent: Any, tag: str) -> str | None:
    elem = parent.find(tag)
    if elem is None or elem.text is None:
        return None
    stripped = elem.text.strip()
    return stripped or None


def _nested_href_text(parent: Any, tag: str) -> str | None:
    container = parent.find(tag)
    if container is None:
        return None
    return _child_text(container, _TAG_HREF)


def _parse_multistatus(raw: bytes) -> list[_DavResource]:
    root = _parse_xml(raw)
    if root.tag != _TAG_MULTISTATUS:
        raise CalendarSyncError("Invalid WebDAV multistatus response")
    resources: list[_DavResource] = []
    for resp_elem in root.findall(_TAG_RESPONSE):
        href = _child_text(resp_elem, _TAG_HREF)
        if not href:
            continue

        is_collection = False
        is_calendar = False
        display_name: str | None = None
        principal_href: str | None = None
        calendar_home_href: str | None = None
        supported_components: tuple[str, ...] | None = None
        ctag: str | None = None
        sync_token: str | None = None
        etag: str | None = None
        calendar_data: str | None = None

        for propstat in resp_elem.findall(_TAG_PROPSTAT):
            if not _is_2xx_propstat(propstat):
                continue
            prop = propstat.find(_TAG_PROP)
            if prop is None:
                continue

            rt = prop.find(_TAG_RESOURCETYPE)
            if rt is not None:
                if rt.find(_TAG_COLLECTION) is not None:
                    is_collection = True
                if rt.find(_TAG_CALENDAR) is not None:
                    is_calendar = True

            if display_name is None:
                display_name = _child_text(prop, _TAG_DISPLAYNAME)
            if principal_href is None:
                principal_href = _nested_href_text(prop, _TAG_CURRENT_USER_PRINCIPAL)
            if calendar_home_href is None:
                calendar_home_href = _nested_href_text(prop, _TAG_CALENDAR_HOME_SET)
            if supported_components is None:
                comp_set = prop.find(_TAG_SUPPORTED_COMPONENTS)
                if comp_set is not None:
                    comps = [
                        comp.attrib["name"].strip().upper()
                        for comp in comp_set.findall(_TAG_COMP)
                        if comp.attrib.get("name", "").strip()
                    ]
                    supported_components = tuple(sorted(set(comps)))
            if ctag is None:
                ctag = _child_text(prop, _TAG_GETCTAG)
            if sync_token is None:
                sync_token = _child_text(prop, _TAG_SYNC_TOKEN)
            if etag is None:
                etag = _child_text(prop, _TAG_GETETAG)
            if calendar_data is None:
                cal_elem = prop.find(_TAG_CALENDAR_DATA)
                if cal_elem is not None and cal_elem.text is not None:
                    calendar_data = cal_elem.text

        resources.append(
            _DavResource(
                href=href,
                is_collection=is_collection,
                is_calendar=is_calendar,
                display_name=display_name,
                principal_href=principal_href,
                calendar_home_href=calendar_home_href,
                supported_components=supported_components,
                ctag=ctag,
                sync_token=sync_token,
                etag=etag,
                calendar_data=calendar_data,
            )
        )
    return resources


def _raise_for_dav_status(status_code: int, url: str, context: str) -> None:
    origin = egress.log_origin(url)
    if status_code in (401, 403):
        raise CalendarAuthError(
            f"CalDAV authentication failed during {context} for {origin} (HTTP {status_code})"
        )
    if status_code not in (200, 207):
        raise CalendarSyncError(
            f"CalDAV {context} failed for {origin} (HTTP {status_code})"
        )


def _supports_vevent(resource: _DavResource) -> bool:
    if resource.supported_components is None:
        return True
    return "VEVENT" in resource.supported_components


def _resource_to_discovery_item(
    resource: _DavResource,
    base_url: str,
    *,
    is_redirect: bool = False,
    initial_ip_class: str | None = None,
    resolver: Any = None,
) -> ExternalCalendarDiscoveryItem:
    candidate_url = urljoin(base_url, resource.href)
    validated_url, _ = validate_caldav_url(
        candidate_url,
        is_redirect=is_redirect,
        initial_ip_class=initial_ip_class,
        resolver=resolver,
    )
    capabilities: dict[str, Any] = {"supports_vevent": True}
    if resource.supported_components is not None:
        capabilities["supported_components"] = list(resource.supported_components)
    if resource.ctag is not None:
        capabilities["ctag"] = resource.ctag
    if resource.sync_token is not None:
        capabilities["sync_token"] = resource.sync_token
    return ExternalCalendarDiscoveryItem(
        remote_calendar_id=validated_url,
        remote_display_name=resource.display_name,
        provider_capabilities=capabilities,
    )


# ---------------------------------------------------------------------------
# WebDAV / CalDAV operations
# ---------------------------------------------------------------------------


def verify_caldav_account(
    server_url: str,
    secret: CalDavSecret | None,
    *,
    client: httpx.Client | None = None,
    resolver: Any = None,
) -> CalDavVerifyOutcome:
    """Verify connectivity and authentication against a CalDAV endpoint.

    Sends ``PROPFIND`` (Depth ``0``) requesting ``DAV:current-user-principal``
    and ``DAV:resourcetype``, falling back to ``OPTIONS`` if ``PROPFIND``
    returns HTTP ``405``.
    """
    origin = egress.log_origin(server_url)
    try:
        with _client_scope(client) as http_client:
            resp = caldav_request(
                "PROPFIND",
                server_url,
                client=http_client,
                headers=_auth_headers(secret, {**_XML_HEADERS, "Depth": "0"}),
                content=_PROPFIND_VERIFY_XML,
                resolver=resolver,
            )
            if resp.status_code in (401, 403):
                return CalDavVerifyOutcome(
                    verified=False,
                    status="auth_failed",
                    error=f"Authentication failed for {origin} (HTTP {resp.status_code})",
                )
            if resp.status_code == 405:
                opt_resp = caldav_request(
                    "OPTIONS",
                    server_url,
                    client=http_client,
                    headers=_auth_headers(secret, {}),
                    resolver=resolver,
                )
                if opt_resp.status_code in (401, 403):
                    return CalDavVerifyOutcome(
                        verified=False,
                        status="auth_failed",
                        error=(
                            f"Authentication failed for {origin} "
                            f"(HTTP {opt_resp.status_code})"
                        ),
                    )
                if 200 <= opt_resp.status_code < 300:
                    return CalDavVerifyOutcome(verified=True, status="verified")
                return CalDavVerifyOutcome(
                    verified=False,
                    status="error",
                    error=(
                        f"CalDAV server returned HTTP {opt_resp.status_code} "
                        f"for {origin}"
                    ),
                )
            if resp.status_code == 207:
                resources = _parse_multistatus(resp.content)
                principal_url: str | None = None
                for res in resources:
                    if res.principal_href:
                        principal_url = urljoin(resp.final_url, res.principal_href)
                        break
                return CalDavVerifyOutcome(
                    verified=True,
                    status="verified",
                    principal_url=principal_url,
                )
            if 200 <= resp.status_code < 300:
                return CalDavVerifyOutcome(verified=True, status="verified")
            return CalDavVerifyOutcome(
                verified=False,
                status="error",
                error=f"CalDAV server returned HTTP {resp.status_code} for {origin}",
            )
    except CalendarError as exc:
        return CalDavVerifyOutcome(verified=False, status="error", error=str(exc))


def discover_caldav_calendars(
    server_url: str,
    secret: CalDavSecret | None,
    *,
    client: httpx.Client | None = None,
    resolver: Any = None,
) -> list[ExternalCalendarDiscoveryItem]:
    """Discover ``VEVENT``-capable calendars from a CalDAV server or collection URL."""
    with _client_scope(client) as http_client:
        origins = egress._StickyOriginPolicy(server_url)
        root_resp = caldav_request(
            "PROPFIND",
            server_url,
            client=http_client,
            headers=_auth_headers(secret, {**_XML_HEADERS, "Depth": "0"}),
            content=_PROPFIND_DISCOVER_ROOT_XML,
            resolver=resolver,
        )
        origins.hop_carries_credentials(root_resp.final_url)
        root_ip_class = root_resp.initial_ip_class
        _raise_for_dav_status(root_resp.status_code, server_url, "discovery")
        root_resources = _parse_multistatus(root_resp.content)

        # Fast path: server_url itself is a calendar collection.
        direct_calendars = [
            _resource_to_discovery_item(
                res,
                root_resp.final_url,
                is_redirect=True,
                initial_ip_class=root_ip_class,
                resolver=resolver,
            )
            for res in root_resources
            if res.is_calendar and _supports_vevent(res)
        ]
        if direct_calendars:
            return _dedupe_discovery_items(direct_calendars)

        home_set_url: str | None = None
        principal_url: str | None = None
        for res in root_resources:
            if home_set_url is None and res.calendar_home_href:
                home_set_url = urljoin(root_resp.final_url, res.calendar_home_href)
            if principal_url is None and res.principal_href:
                principal_url = urljoin(root_resp.final_url, res.principal_href)

        if home_set_url is None and principal_url is not None:
            principal_secret = (
                secret if origins.hop_carries_credentials(principal_url) else None
            )
            principal_resp = caldav_request(
                "PROPFIND",
                principal_url,
                client=http_client,
                headers=_auth_headers(principal_secret, {**_XML_HEADERS, "Depth": "0"}),
                content=_PROPFIND_HOME_SET_XML,
                resolver=resolver,
                is_redirect=True,
                initial_ip_class=root_ip_class,
            )
            origins.hop_carries_credentials(principal_resp.final_url)
            _raise_for_dav_status(
                principal_resp.status_code, principal_url, "principal discovery"
            )
            for res in _parse_multistatus(principal_resp.content):
                if res.calendar_home_href:
                    home_set_url = urljoin(
                        principal_resp.final_url, res.calendar_home_href
                    )
                    break

        if home_set_url is None:
            home_set_url = root_resp.final_url

        collections_secret = (
            secret if origins.hop_carries_credentials(home_set_url) else None
        )
        collections_resp = caldav_request(
            "PROPFIND",
            home_set_url,
            client=http_client,
            headers=_auth_headers(collections_secret, {**_XML_HEADERS, "Depth": "1"}),
            content=_PROPFIND_COLLECTIONS_XML,
            resolver=resolver,
            is_redirect=True,
            initial_ip_class=root_ip_class,
        )
        _raise_for_dav_status(
            collections_resp.status_code, home_set_url, "calendar discovery"
        )
        discovered = [
            _resource_to_discovery_item(
                res,
                collections_resp.final_url,
                is_redirect=True,
                initial_ip_class=root_ip_class,
                resolver=resolver,
            )
            for res in _parse_multistatus(collections_resp.content)
            if res.is_calendar and _supports_vevent(res)
        ]
        return _dedupe_discovery_items(discovered)


def _dedupe_discovery_items(
    items: Sequence[ExternalCalendarDiscoveryItem],
) -> list[ExternalCalendarDiscoveryItem]:
    seen: set[str] = set()
    result: list[ExternalCalendarDiscoveryItem] = []
    for item in items:
        if item.remote_calendar_id in seen:
            continue
        seen.add(item.remote_calendar_id)
        result.append(item)
    return result


def _append_parsed_resources(
    resources: Sequence[_DavResource],
    *,
    default_timezone: str,
    events: list[ParsedCalDavEvent],
    seen_source_uids: set[str],
    warnings: list[str],
    skipped_count: int,
    partial: bool,
) -> tuple[int, bool]:
    for res in resources:
        if res.calendar_data is None:
            continue
        remaining = MAX_CALDAV_ITEMS_PER_SYNC - len(events)
        if remaining <= 0:
            partial = True
            _append_truncation_warning(warnings)
            break
        parsed, skipped, parse_warnings, truncated = _parse_ics_vevents_detailed(
            res.calendar_data,
            default_timezone=default_timezone,
            source_etag=res.etag,
            source_href=res.href,
        )
        skipped_count += skipped
        warnings.extend(parse_warnings)
        if truncated:
            partial = True
        if len(parsed) > remaining:
            parsed = parsed[:remaining]
            partial = True
            _append_truncation_warning(warnings)
        for ev in parsed:
            events.append(ev)
            seen_source_uids.add(ev.source_uid)
        if partial and len(events) >= MAX_CALDAV_ITEMS_PER_SYNC:
            break
    return skipped_count, partial


def _append_truncation_warning(warnings: list[str]) -> None:
    msg = (
        f"CalDAV sync reached item limit ({MAX_CALDAV_ITEMS_PER_SYNC}); "
        "results truncated and tombstoning suppressed"
    )
    if msg not in warnings:
        warnings.append(msg)


def _multiget_resources(
    calendar_url: str,
    secret: CalDavSecret | None,
    resources: Sequence[_DavResource],
    *,
    base_url: str,
    http_client: httpx.Client,
    default_timezone: str,
    known_etags: Mapping[str, str | None] | None,
    resolver: Any,
    events: list[ParsedCalDavEvent],
    seen_source_uids: set[str],
    unchanged_hrefs: set[str],
    warnings: list[str],
    skipped_count: int,
    partial: bool,
) -> tuple[int, bool]:
    to_fetch: list[str] = []
    for res in resources:
        if res.is_collection or res.is_calendar:
            continue
        resolved_url = urljoin(base_url, res.href)
        if known_etags is not None and res.etag is not None:
            known = known_etags.get(resolved_url)
            if known is None and res.href in known_etags:
                known = known_etags[res.href]
            if known is not None and res.etag == known:
                unchanged_hrefs.add(res.href)
                continue
        to_fetch.append(res.href)

    for start in range(0, len(to_fetch), _MULTIGET_BATCH_SIZE):
        if len(events) >= MAX_CALDAV_ITEMS_PER_SYNC:
            partial = True
            _append_truncation_warning(warnings)
            break
        batch = to_fetch[start : start + _MULTIGET_BATCH_SIZE]
        mg_xml = _build_multiget_xml(batch)
        mg_resp = caldav_request(
            "REPORT",
            calendar_url,
            client=http_client,
            headers=_auth_headers(secret, {**_XML_HEADERS, "Depth": "0"}),
            content=mg_xml,
            resolver=resolver,
        )
        _raise_for_dav_status(mg_resp.status_code, calendar_url, "calendar-multiget")
        mg_resources = _parse_multistatus(mg_resp.content)
        skipped_count, partial = _append_parsed_resources(
            mg_resources,
            default_timezone=default_timezone,
            events=events,
            seen_source_uids=seen_source_uids,
            warnings=warnings,
            skipped_count=skipped_count,
            partial=partial,
        )
        if partial and len(events) >= MAX_CALDAV_ITEMS_PER_SYNC:
            break

    return skipped_count, partial


def _fetch_via_multiget(
    calendar_url: str,
    secret: CalDavSecret | None,
    *,
    http_client: httpx.Client,
    default_timezone: str,
    known_etags: Mapping[str, str | None] | None,
    resolver: Any,
    events: list[ParsedCalDavEvent],
    seen_source_uids: set[str],
    unchanged_hrefs: set[str],
    warnings: list[str],
    skipped_count: int,
    partial: bool,
) -> tuple[int, bool]:
    prop_resp = caldav_request(
        "PROPFIND",
        calendar_url,
        client=http_client,
        headers=_auth_headers(secret, {**_XML_HEADERS, "Depth": "1"}),
        content=_PROPFIND_ETAGS_XML,
        resolver=resolver,
    )
    _raise_for_dav_status(prop_resp.status_code, calendar_url, "etag listing")
    listing = _parse_multistatus(prop_resp.content)
    return _multiget_resources(
        calendar_url,
        secret,
        listing,
        base_url=prop_resp.final_url,
        http_client=http_client,
        default_timezone=default_timezone,
        known_etags=known_etags,
        resolver=resolver,
        events=events,
        seen_source_uids=seen_source_uids,
        unchanged_hrefs=unchanged_hrefs,
        warnings=warnings,
        skipped_count=skipped_count,
        partial=partial,
    )


def fetch_caldav_calendar_events(
    calendar_url: str,
    secret: CalDavSecret | None,
    *,
    window_start: datetime,
    window_end: datetime,
    default_timezone: str = "UTC",
    known_ctag: str | None = None,
    known_etags: Mapping[str, str | None] | None = None,
    force_full_scan: bool = False,
    client: httpx.Client | None = None,
    resolver: Any = None,
) -> CalDavFetchOutcome:
    """Fetch and parse ``VEVENT`` items from one CalDAV calendar collection."""
    _validate_zone_name(default_timezone)
    query_xml = _build_calendar_query_xml(window_start, window_end)

    events: list[ParsedCalDavEvent] = []
    seen_source_uids: set[str] = set()
    unchanged_hrefs: set[str] = set()
    warnings: list[str] = []
    skipped_count = 0
    partial = False
    current_ctag: str | None = None

    with _client_scope(client) as http_client:
        ctag_resp = caldav_request(
            "PROPFIND",
            calendar_url,
            client=http_client,
            headers=_auth_headers(secret, {**_XML_HEADERS, "Depth": "0"}),
            content=_PROPFIND_CTAG_XML,
            resolver=resolver,
        )
        if ctag_resp.status_code in (401, 403):
            _raise_for_dav_status(ctag_resp.status_code, calendar_url, "ctag check")
        elif ctag_resp.status_code == 405:
            current_ctag = None
        else:
            _raise_for_dav_status(ctag_resp.status_code, calendar_url, "ctag check")
            for res in _parse_multistatus(ctag_resp.content):
                if res.ctag is not None:
                    current_ctag = res.ctag
                    break

        if (
            not force_full_scan
            and known_ctag is not None
            and current_ctag is not None
            and current_ctag == known_ctag
        ):
            return CalDavFetchOutcome(
                ctag=current_ctag,
                unchanged=True,
                partial=False,
                events=[],
                seen_source_uids=set(),
                skipped_count=0,
                warnings=[],
            )

        report_resp = caldav_request(
            "REPORT",
            calendar_url,
            client=http_client,
            headers=_auth_headers(secret, {**_XML_HEADERS, "Depth": "1"}),
            content=query_xml,
            resolver=resolver,
        )
        if report_resp.status_code in _MULTIGET_FALLBACK_STATUSES:
            skipped_count, partial = _fetch_via_multiget(
                calendar_url,
                secret,
                http_client=http_client,
                default_timezone=default_timezone,
                known_etags=known_etags,
                resolver=resolver,
                events=events,
                seen_source_uids=seen_source_uids,
                unchanged_hrefs=unchanged_hrefs,
                warnings=warnings,
                skipped_count=skipped_count,
                partial=partial,
            )
        else:
            _raise_for_dav_status(
                report_resp.status_code, calendar_url, "calendar-query"
            )
            resources = _parse_multistatus(report_resp.content)
            non_collection = [
                res for res in resources if not res.is_collection and not res.is_calendar
            ]
            inline_resources = [
                res for res in non_collection if res.calendar_data is not None
            ]
            missing_resources = [
                res for res in non_collection if res.calendar_data is None
            ]
            if non_collection and not inline_resources:
                skipped_count, partial = _fetch_via_multiget(
                    calendar_url,
                    secret,
                    http_client=http_client,
                    default_timezone=default_timezone,
                    known_etags=known_etags,
                    resolver=resolver,
                    events=events,
                    seen_source_uids=seen_source_uids,
                    unchanged_hrefs=unchanged_hrefs,
                    warnings=warnings,
                    skipped_count=skipped_count,
                    partial=partial,
                )
            else:
                skipped_count, partial = _append_parsed_resources(
                    inline_resources,
                    default_timezone=default_timezone,
                    events=events,
                    seen_source_uids=seen_source_uids,
                    warnings=warnings,
                    skipped_count=skipped_count,
                    partial=partial,
                )
                if missing_resources:
                    skipped_count, partial = _multiget_resources(
                        calendar_url,
                        secret,
                        missing_resources,
                        base_url=report_resp.final_url,
                        http_client=http_client,
                        default_timezone=default_timezone,
                        known_etags=known_etags,
                        resolver=resolver,
                        events=events,
                        seen_source_uids=seen_source_uids,
                        unchanged_hrefs=unchanged_hrefs,
                        warnings=warnings,
                        skipped_count=skipped_count,
                        partial=partial,
                    )

    return CalDavFetchOutcome(
        ctag=current_ctag,
        unchanged=False,
        partial=partial,
        events=events,
        seen_source_uids=seen_source_uids,
        skipped_count=skipped_count,
        warnings=warnings,
        unchanged_hrefs=unchanged_hrefs,
    )


# ---------------------------------------------------------------------------
# Bounded RFC 5545 iCalendar parser (VTIMEZONE + VEVENT)
# ---------------------------------------------------------------------------


def _validate_zone_name(tz_name: str) -> ZoneInfo:
    try:
        return ZoneInfo(tz_name)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise CalendarValidationError(f"Unsupported calendar timezone: {tz_name}") from exc


def _unescape_ics_text(value: str) -> str:
    return _TEXT_UNESCAPE_RE.sub(
        lambda m: _TEXT_UNESCAPE_MAP.get(m.group(1), m.group(1)),
        value,
    )


def _split_outside_quotes(text: str, sep: str, *, maxsplit: int = -1) -> list[str]:
    parts: list[str] = []
    start = 0
    in_quotes = False
    splits = 0
    for idx, ch in enumerate(text):
        if ch == '"':
            in_quotes = not in_quotes
        elif ch == sep and not in_quotes:
            if maxsplit == -1 or splits < maxsplit:
                parts.append(text[start:idx])
                start = idx + 1
                splits += 1
    parts.append(text[start:])
    return parts


def _unfold_ics_lines(ics_text: str, warnings: list[str]) -> tuple[list[str], bool]:
    normalized = ics_text.replace("\r\n", "\n").replace("\r", "\n")
    if normalized.endswith("\n"):
        normalized = normalized[:-1]
    raw_lines = normalized.split("\n", _MAX_ICS_LINES + 1)
    logical_lines: list[str] = []
    current: str | None = None
    oversized = False
    truncated = False

    def _flush() -> None:
        nonlocal current, oversized
        if current is not None and not oversized:
            logical_lines.append(current)
        current = None
        oversized = False

    for line_no, raw_line in enumerate(raw_lines, start=1):
        if line_no > _MAX_ICS_LINES:
            truncated = True
            warnings.append(
                f"iCalendar input exceeded {_MAX_ICS_LINES} line limit; truncated"
            )
            break
        if raw_line.startswith((" ", "\t")):
            if current is None:
                continue
            fragment = raw_line[1:]
            if oversized:
                continue
            if len(current) + len(fragment) > _MAX_ICS_PROPERTY_LENGTH:
                oversized = True
                warnings.append(
                    f"Skipped iCalendar property exceeding {_MAX_ICS_PROPERTY_LENGTH} chars"
                )
                continue
            current += fragment
            continue

        _flush()
        if not raw_line:
            continue
        if len(raw_line) > _MAX_ICS_PROPERTY_LENGTH:
            current = ""
            oversized = True
            warnings.append(
                f"Skipped iCalendar property exceeding {_MAX_ICS_PROPERTY_LENGTH} chars"
            )
            continue
        current = raw_line

    _flush()
    return logical_lines, truncated


def _parse_content_line(line: str) -> tuple[str, dict[str, str], str] | None:
    head_tail = _split_outside_quotes(line, ":", maxsplit=1)
    if len(head_tail) != 2:
        return None
    header, value = head_tail
    segments = _split_outside_quotes(header, ";")
    name = segments[0].strip().upper()
    if not name:
        return None
    params: dict[str, str] = {}
    for seg in segments[1:]:
        if "=" not in seg:
            continue
        raw_key, raw_val = seg.split("=", 1)
        key = raw_key.strip().upper()
        val = raw_val.strip()
        if len(val) >= 2 and val[0] == '"' and val[-1] == '"':
            val = val[1:-1]
        if key:
            params[key] = val
    return name, params, value


def _parse_tz_offset(raw: str) -> timezone | None:
    match = _TZ_OFFSET_RE.fullmatch(raw.strip())
    if not match:
        return None
    sign = 1 if match.group(1) == "+" else -1
    hours = int(match.group(2))
    minutes = int(match.group(3))
    seconds = int(match.group(4) or 0)
    if hours > 23 or minutes > 59 or seconds > 59:
        return None
    delta = timedelta(hours=hours, minutes=minutes, seconds=seconds)
    return timezone(sign * delta)


def _parse_naive_dt(raw: str) -> datetime | None:
    match = _ICS_TEMPORAL_RE.fullmatch(raw.strip())
    if not match or match.group(4) is None:
        return None
    try:
        return datetime(
            int(match.group(1)),
            int(match.group(2)),
            int(match.group(3)),
            int(match.group(4)),
            int(match.group(5)),
            int(match.group(6)),
        )
    except ValueError:
        return None


def _parse_duration(raw: str) -> timedelta | None:
    text = raw.strip()
    match = _ICS_DURATION_RE.fullmatch(text)
    if not match:
        return None
    sign, weeks, days, hours, minutes, seconds = match.groups()
    if sign == "-":
        return None
    if all(g is None for g in (weeks, days, hours, minutes, seconds)):
        return None
    if "T" in text.upper() and all(g is None for g in (hours, minutes, seconds)):
        return None
    try:
        return timedelta(
            weeks=int(weeks or 0),
            days=int(days or 0),
            hours=int(hours or 0),
            minutes=int(minutes or 0),
            seconds=int(seconds or 0),
        )
    except (OverflowError, ValueError) as exc:
        raise CalendarValidationError(f"DURATION value out of range: {text!r}") from exc


def _resolve_tzid(
    tzid: str,
    vtimezones: Mapping[str, list[_VTimezoneRule]],
    event_naive_dt: datetime | None,
    default_tz: ZoneInfo,
    default_tz_name: str,
    warnings: list[str],
) -> tuple[tzinfo, str | None, bool]:
    """Return ``(tzinfo_obj, canonical_iana_name_or_none, used_custom_source)``."""
    clean = tzid.strip()
    try:
        return ZoneInfo(clean), clean, False
    except (ZoneInfoNotFoundError, ValueError):
        pass

    alias = _WINDOWS_TZ_ALIASES.get(clean)
    if alias is not None:
        return ZoneInfo(alias), alias, False

    rules = vtimezones.get(clean)
    if rules:
        if any(r.rrule for r in rules):
            msg = (
                f"Custom VTIMEZONE {clean!r} defines RRULE DST transitions; "
                "using static DTSTART offset fallback which may drift across DST"
            )
            if msg not in warnings:
                warnings.append(msg)
        if event_naive_dt is not None:
            applicable = [
                r for r in rules if r.dtstart is not None and r.dtstart <= event_naive_dt
            ]
            if applicable:
                best = max(applicable, key=lambda r: r.dtstart or datetime.min)
                return best.offset, None, True
        for rule in rules:
            if rule.is_standard:
                return rule.offset, None, True
        return rules[0].offset, None, True

    warnings.append(
        f"Unknown TZID {clean!r}; falling back to default timezone {default_tz_name}"
    )
    return default_tz, default_tz_name, True


def _parse_ics_temporal(
    value: str,
    params: Mapping[str, str],
    vtimezones: Mapping[str, list[_VTimezoneRule]],
    default_tz: ZoneInfo,
    default_tz_name: str,
    warnings: list[str],
) -> tuple[date | datetime, bool, str | None, str | None] | None:
    """Parse an RFC 5545 date or datetime property.

    Returns ``(parsed, is_date_only, canonical_tz_name, custom_source_tzid)``.
    """
    text = value.strip()
    match = _ICS_TEMPORAL_RE.fullmatch(text)
    if not match:
        return None
    year, month, day = int(match.group(1)), int(match.group(2)), int(match.group(3))
    force_date = params.get("VALUE", "").upper() == "DATE"

    if force_date or match.group(4) is None:
        try:
            return date(year, month, day), True, None, None
        except ValueError:
            return None

    try:
        naive = datetime(
            year,
            month,
            day,
            int(match.group(4)),
            int(match.group(5)),
            int(match.group(6)),
        )
    except ValueError:
        return None

    if match.group(7):
        return naive.replace(tzinfo=timezone.utc), False, "UTC", None

    tzid = params.get("TZID")
    if tzid:
        tz_obj, canonical, is_custom = _resolve_tzid(
            tzid, vtimezones, naive, default_tz, default_tz_name, warnings
        )
        return naive.replace(tzinfo=tz_obj), False, canonical, (tzid if is_custom else None)

    return naive.replace(tzinfo=default_tz), False, default_tz_name, None


def _convert_vevent(
    props: Sequence[tuple[str, dict[str, str], str]],
    *,
    vtimezones: Mapping[str, list[_VTimezoneRule]],
    default_tz: ZoneInfo,
    default_tz_name: str,
    source_etag: str | None,
    source_href: str | None,
    warnings: list[str],
) -> ParsedCalDavEvent | None:
    scalars: dict[str, tuple[dict[str, str], str]] = {}
    rdate_props: list[tuple[dict[str, str], str]] = []
    exdate_props: list[tuple[dict[str, str], str]] = []

    for name, params, value in props:
        if name == "RDATE":
            rdate_props.append((params, value))
        elif name == "EXDATE":
            exdate_props.append((params, value))
        elif name not in scalars:
            scalars[name] = (params, value)

    uid_entry = scalars.get("UID")
    uid = uid_entry[1].strip() if uid_entry is not None else ""
    if not uid:
        warnings.append("Skipped VEVENT missing UID")
        return None

    dtstart_entry = scalars.get("DTSTART")
    if dtstart_entry is None:
        warnings.append(f"Skipped VEVENT {uid!r} missing DTSTART")
        return None
    parsed_start = _parse_ics_temporal(
        dtstart_entry[1],
        dtstart_entry[0],
        vtimezones,
        default_tz,
        default_tz_name,
        warnings,
    )
    if parsed_start is None:
        warnings.append(f"Skipped VEVENT {uid!r} with invalid DTSTART")
        return None

    start_val, all_day, event_tz, custom_tzid = parsed_start
    metadata: dict[str, Any] = {"ical_uid": uid}
    if source_href is not None:
        metadata["source_href"] = source_href
    if custom_tzid is not None:
        metadata["source_tzid"] = custom_tzid

    start_at: str | None
    end_at: str | None = None
    dtend_entry = scalars.get("DTEND")
    duration_entry = scalars.get("DURATION")

    if all_day:
        assert isinstance(start_val, date)
        start_at = start_val.isoformat()
        if dtend_entry is not None:
            parsed_end = _parse_ics_temporal(
                dtend_entry[1],
                dtend_entry[0],
                vtimezones,
                default_tz,
                default_tz_name,
                warnings,
            )
            if parsed_end is None:
                warnings.append(f"Ignored invalid DTEND on VEVENT {uid!r}")
            else:
                end_val = parsed_end[0]
                end_date = end_val.date() if isinstance(end_val, datetime) else end_val
                if end_date > start_val:
                    end_at = end_date.isoformat()
        elif duration_entry is not None:
            try:
                dur = _parse_duration(duration_entry[1])
            except CalendarValidationError:
                warnings.append(f"Skipped VEVENT {uid!r} with out-of-range DURATION")
                return None
            if dur is None:
                warnings.append(f"Ignored invalid DURATION on VEVENT {uid!r}")
            else:
                try:
                    end_date = start_val + timedelta(days=dur.days)
                except OverflowError:
                    warnings.append(f"Skipped VEVENT {uid!r} with out-of-range DURATION")
                    return None
                metadata["duration"] = duration_entry[1].strip()
                if end_date > start_val:
                    end_at = end_date.isoformat()
    else:
        assert isinstance(start_val, datetime)
        start_at = start_val.isoformat()
        if dtend_entry is not None:
            parsed_end = _parse_ics_temporal(
                dtend_entry[1],
                dtend_entry[0],
                vtimezones,
                default_tz,
                default_tz_name,
                warnings,
            )
            if parsed_end is None:
                warnings.append(f"Ignored invalid DTEND on VEVENT {uid!r}")
            else:
                end_val = parsed_end[0]
                if isinstance(end_val, datetime):
                    if end_val.astimezone(timezone.utc) >= start_val.astimezone(timezone.utc):
                        end_at = end_val.isoformat()
                else:
                    end_dt = datetime.combine(end_val, datetime.min.time(), tzinfo=default_tz)
                    if end_dt.astimezone(timezone.utc) >= start_val.astimezone(timezone.utc):
                        end_at = end_dt.isoformat()
        elif duration_entry is not None:
            try:
                dur = _parse_duration(duration_entry[1])
            except CalendarValidationError:
                warnings.append(f"Skipped VEVENT {uid!r} with out-of-range DURATION")
                return None
            if dur is None:
                warnings.append(f"Ignored invalid DURATION on VEVENT {uid!r}")
            else:
                target_tz = start_val.tzinfo or timezone.utc
                try:
                    end_dt = (start_val.astimezone(timezone.utc) + dur).astimezone(target_tz)
                except OverflowError:
                    warnings.append(f"Skipped VEVENT {uid!r} with out-of-range DURATION")
                    return None
                metadata["duration"] = duration_entry[1].strip()
                end_at = end_dt.isoformat()

    summary_entry = scalars.get("SUMMARY")
    title = _unescape_ics_text(summary_entry[1]).strip() if summary_entry else ""
    if not title:
        title = "(Untitled event)"

    desc_entry = scalars.get("DESCRIPTION")
    description = _unescape_ics_text(desc_entry[1]) if desc_entry else None
    if description == "":
        description = None

    loc_entry = scalars.get("LOCATION")
    location = _unescape_ics_text(loc_entry[1]).strip() if loc_entry else None
    if location == "":
        location = None

    status_entry = scalars.get("STATUS")
    raw_status = status_entry[1].strip().upper() if status_entry else ""
    status = _VALID_STATUSES.get(raw_status, "confirmed")

    source_updated_at: str | None = None
    for updated_key in ("LAST-MODIFIED", "DTSTAMP"):
        upd_entry = scalars.get(updated_key)
        if upd_entry is None:
            continue
        parsed_upd = _parse_ics_temporal(
            upd_entry[1],
            upd_entry[0],
            vtimezones,
            default_tz,
            default_tz_name,
            warnings,
        )
        if parsed_upd is not None:
            upd_val = parsed_upd[0]
            if isinstance(upd_val, datetime):
                source_updated_at = upd_val.astimezone(timezone.utc).isoformat()
            else:
                source_updated_at = upd_val.isoformat()
            break

    rrule_entry = scalars.get("RRULE")
    rrule: str | None = None
    if rrule_entry is not None:
        raw_rrule = rrule_entry[1].strip()
        if raw_rrule.upper().startswith("RRULE:"):
            raw_rrule = raw_rrule[6:].strip()
        rrule = raw_rrule or None

    rdate = _parse_temporal_list(
        rdate_props, vtimezones, default_tz, default_tz_name, warnings
    )
    exdate = _parse_temporal_list(
        exdate_props, vtimezones, default_tz, default_tz_name, warnings
    )

    recurrence_id: str | None = None
    source_uid = uid
    rec_entry = scalars.get("RECURRENCE-ID")
    if rec_entry is not None:
        parsed_rec = _parse_ics_temporal(
            rec_entry[1],
            rec_entry[0],
            vtimezones,
            default_tz,
            default_tz_name,
            warnings,
        )
        if parsed_rec is not None:
            rec_val, rec_is_date, _, _ = parsed_rec
            if rec_is_date:
                assert isinstance(rec_val, date)
                recurrence_id = rec_val.isoformat()
            else:
                assert isinstance(rec_val, datetime)
                recurrence_id = rec_val.astimezone(timezone.utc).isoformat()
        else:
            raw_rec = rec_entry[1].strip()
            if raw_rec:
                recurrence_id = raw_rec
                warnings.append(
                    f"Unparseable RECURRENCE-ID on VEVENT {uid!r}; kept raw value"
                )
        if recurrence_id is not None:
            source_uid = f"{uid}::recurrence::{recurrence_id}"
            metadata["has_recurrence_id"] = True

    return ParsedCalDavEvent(
        source_uid=source_uid,
        title=title,
        description=description,
        location=location,
        start_at=start_at,
        end_at=end_at,
        timezone=event_tz,
        all_day=all_day,
        status=status,
        source_etag=source_etag,
        source_updated_at=source_updated_at,
        rrule=rrule,
        rdate=rdate,
        exdate=exdate,
        recurrence_id=recurrence_id,
        metadata=metadata,
    )


def _parse_temporal_list(
    entries: Sequence[tuple[dict[str, str], str]],
    vtimezones: Mapping[str, list[_VTimezoneRule]],
    default_tz: ZoneInfo,
    default_tz_name: str,
    warnings: list[str],
) -> list[str]:
    seen: set[str] = set()
    values: list[str] = []
    for params, raw_value in entries:
        for token in raw_value.split(","):
            piece = token.strip()
            if not piece:
                continue
            if "/" in piece and params.get("VALUE", "").upper() == "PERIOD":
                piece = piece.split("/", 1)[0].strip()
            parsed = _parse_ics_temporal(
                piece, params, vtimezones, default_tz, default_tz_name, warnings
            )
            if parsed is None:
                warnings.append("Ignored invalid RDATE/EXDATE value")
                continue
            val = parsed[0]
            iso_val = val.isoformat()
            if iso_val not in seen:
                seen.add(iso_val)
                values.append(iso_val)
    return values


def _parse_ics_vevents_detailed(
    ics_text: str,
    *,
    default_timezone: str = "UTC",
    source_etag: str | None = None,
    source_href: str | None = None,
) -> tuple[list[ParsedCalDavEvent], int, list[str], bool]:
    if not isinstance(ics_text, str):
        raise CalendarValidationError("iCalendar payload must be a string")
    default_tz = _validate_zone_name(default_timezone)
    warnings: list[str] = []
    lines, truncated = _unfold_ics_lines(ics_text, warnings)

    stack: list[str] = []
    vtimezones: dict[str, list[_VTimezoneRule]] = {}
    current_tzid: str | None = None
    current_tz_rules: list[_VTimezoneRule] = []
    current_tz_sub: dict[str, str] | None = None
    current_tz_sub_is_standard = False

    raw_vevents: list[list[tuple[str, dict[str, str], str]]] = []
    current_vevent: list[tuple[str, dict[str, str], str]] | None = None

    for line in lines:
        parsed_line = _parse_content_line(line)
        if parsed_line is None:
            continue
        name, params, value = parsed_line

        if name == "BEGIN":
            comp = value.strip().upper()
            stack.append(comp)
            if comp == "VTIMEZONE":
                current_tzid = None
                current_tz_rules = []
            elif comp in ("STANDARD", "DAYLIGHT") and len(stack) >= 2 and stack[-2] == "VTIMEZONE":
                current_tz_sub = {}
                current_tz_sub_is_standard = comp == "STANDARD"
            elif comp == "VEVENT" and current_vevent is None:
                current_vevent = []
            continue

        if name == "END":
            comp = value.strip().upper()
            if not stack:
                continue
            if stack[-1] == comp:
                stack.pop()
            elif comp in stack:
                while stack and stack[-1] != comp:
                    stack.pop()
                if stack:
                    stack.pop()
            else:
                continue
            if comp in ("STANDARD", "DAYLIGHT") and current_tz_sub is not None:
                offset = _parse_tz_offset(current_tz_sub.get("TZOFFSETTO", ""))
                if offset is not None:
                    dtstart = _parse_naive_dt(current_tz_sub.get("DTSTART", ""))
                    current_tz_rules.append(
                        _VTimezoneRule(
                            dtstart=dtstart,
                            offset=offset,
                            is_standard=current_tz_sub_is_standard,
                            rrule=current_tz_sub.get("RRULE") or None,
                        )
                    )
                current_tz_sub = None
            elif comp == "VTIMEZONE":
                if current_tzid and current_tz_rules:
                    vtimezones[current_tzid] = current_tz_rules
                current_tzid = None
                current_tz_rules = []
                current_tz_sub = None
            elif comp == "VEVENT" and current_vevent is not None:
                raw_vevents.append(current_vevent)
                current_vevent = None
            continue

        if not stack:
            continue
        top = stack[-1]
        if top == "VEVENT" and current_vevent is not None:
            current_vevent.append((name, params, value))
        elif top == "VTIMEZONE" and name == "TZID":
            current_tzid = value.strip()
        elif top in ("STANDARD", "DAYLIGHT") and current_tz_sub is not None:
            if name in ("DTSTART", "TZOFFSETTO", "TZOFFSETFROM", "RRULE"):
                current_tz_sub[name] = value.strip()

    events: list[ParsedCalDavEvent] = []
    skipped_count = 0
    for props in raw_vevents:
        try:
            ev = _convert_vevent(
                props,
                vtimezones=vtimezones,
                default_tz=default_tz,
                default_tz_name=default_timezone,
                source_etag=source_etag,
                source_href=source_href,
                warnings=warnings,
            )
        except (CalendarValidationError, OverflowError, ValueError) as exc:
            warnings.append(f"Skipped malformed VEVENT: {exc}")
            skipped_count += 1
            continue
        if ev is None:
            skipped_count += 1
        else:
            events.append(ev)

    return events, skipped_count, warnings, truncated


def parse_ics_vevents(
    ics_text: str,
    *,
    default_timezone: str = "UTC",
    source_etag: str | None = None,
) -> tuple[list[ParsedCalDavEvent], list[str]]:
    """Parse ``VEVENT`` components from an iCalendar string within strict bounds.

    Args:
        ics_text: Raw RFC 5545 iCalendar payload.
        default_timezone: Valid IANA timezone used for floating timestamps and
            as fallback when a custom ``TZID`` cannot be resolved.
        source_etag: Optional WebDAV ``ETag`` to attach to each parsed event.

    Returns:
        ``(events, warnings)`` tuple. Malformed individual ``VEVENT`` blocks are
        skipped with a warning while valid siblings continue to parse.
    """
    events, _, warnings, _ = _parse_ics_vevents_detailed(
        ics_text,
        default_timezone=default_timezone,
        source_etag=source_etag,
    )
    return events, warnings


__all__ = [
    "MAX_CALDAV_ITEMS_PER_SYNC",
    "CalDavFetchOutcome",
    "CalDavVerifyOutcome",
    "ParsedCalDavEvent",
    "discover_caldav_calendars",
    "fetch_caldav_calendar_events",
    "parse_ics_vevents",
    "verify_caldav_account",
]
