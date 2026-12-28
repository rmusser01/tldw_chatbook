"""Tests for guarded CalDAV egress and SSRF enforcement (no real DNS/network)."""

from __future__ import annotations

import socket

import httpx
import pytest

from tldw_chatbook.Calendar_Interop.caldav_egress import (
    ALLOWED_CALDAV_METHODS,
    MAX_CALDAV_REDIRECTS,
    MAX_CALDAV_RESPONSE_BYTES,
    CalDavResponse,
    caldav_request,
    is_http_allowed_for_caldav_url,
    validate_caldav_url,
)
from tldw_chatbook.Calendar_Interop.errors import (
    CalendarSyncError,
    CalendarValidationError,
)
from tldw_chatbook.Utils import egress


@pytest.fixture(autouse=True)
def _isolate_dns_and_config(monkeypatch: pytest.MonkeyPatch) -> None:
    """Default: DNS resolves to a public IP and no hosts are allowlisted."""
    monkeypatch.setattr(egress, "_resolve", lambda host: ["93.184.216.34"])
    monkeypatch.setattr(
        egress,
        "get_cli_setting",
        lambda section, key=None, default=None: default,
    )


def _set_allowed_hosts(monkeypatch: pytest.MonkeyPatch, hosts: list[str]) -> None:
    def _fake_setting(section: str, key: str | None = None, default=None):
        if section == "web_security" and key == "allowed_hosts":
            return list(hosts)
        return default

    monkeypatch.setattr(egress, "get_cli_setting", _fake_setting)


def _resolver_from_map(mapping: dict[str, list[str]]):
    def _resolve(host: str) -> list[str]:
        if host not in mapping:
            raise socket.gaierror(f"unknown host {host}")
        return list(mapping[host])

    return _resolve


def test_public_constants_contract() -> None:
    assert ALLOWED_CALDAV_METHODS == frozenset({"OPTIONS", "PROPFIND", "REPORT", "GET"})
    assert MAX_CALDAV_REDIRECTS == 5
    assert MAX_CALDAV_RESPONSE_BYTES == 5 * 1024 * 1024


def test_https_public_url_passes() -> None:
    url, ip_class = validate_caldav_url("https://caldav.example.com/dav/")
    assert url == "https://caldav.example.com/dav/"
    assert ip_class == "public"


def test_https_public_url_normalizes_scheme_and_host_case() -> None:
    url, ip_class = validate_caldav_url("HTTPS://CalDAV.Example.COM/dav/?sync=1")
    assert url == "https://caldav.example.com/dav/?sync=1"
    assert ip_class == "public"


@pytest.mark.parametrize(
    "url",
    [
        "https://192.168.1.10/dav/",
        "https://10.0.0.5:5232/dav/",
        "https://172.16.4.2/dav/",
        "https://[fc00::1]/dav/",
        "https://100.64.0.1/dav/",
    ],
)
def test_https_private_lan_url_passes_on_initial_hop(url: str) -> None:
    normalized, ip_class = validate_caldav_url(url)
    assert normalized == url
    assert ip_class == "private"


def test_plain_http_rejected_by_default_and_allowed_when_allowlisted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    url = "http://caldav.example.com/dav/"
    assert is_http_allowed_for_caldav_url(url) is False
    with pytest.raises((CalendarValidationError, CalendarSyncError)):
        validate_caldav_url(url)

    _set_allowed_hosts(monkeypatch, ["caldav.example.com"])
    assert is_http_allowed_for_caldav_url(url) is True
    normalized, ip_class = validate_caldav_url(url)
    assert normalized == url
    assert ip_class == "public"


def test_is_http_allowed_rejects_non_http_and_invalid_urls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_allowed_hosts(
        monkeypatch,
        ["caldav.example.com", "169.254.169.254", "metadata.google.internal"],
    )
    assert is_http_allowed_for_caldav_url("https://caldav.example.com/dav/") is False
    assert is_http_allowed_for_caldav_url("ftp://caldav.example.com/dav/") is False
    assert is_http_allowed_for_caldav_url("http://caldav.example.com/\r\n") is False
    assert is_http_allowed_for_caldav_url("http://169.254.169.254/latest/") is False
    assert is_http_allowed_for_caldav_url("http://metadata.google.internal/") is False
    assert is_http_allowed_for_caldav_url("http://169.254.1.1/") is False
    assert is_http_allowed_for_caldav_url("http://0.0.0.0/") is False


@pytest.mark.parametrize(
    ("url", "host_to_allow", "resolver_map"),
    [
        ("https://127.0.0.1/dav/", "127.0.0.1", {}),
        ("https://[::1]:5232/dav/", "::1", {}),
        ("https://localhost/dav/", "localhost", {"localhost": ["127.0.0.1"]}),
        (
            "https://sub.localhost/dav/",
            "sub.localhost",
            {"sub.localhost": ["127.0.0.1"]},
        ),
        (
            "https://[::ffff:127.0.0.1]/dav/",
            "::ffff:127.0.0.1",
            {},
        ),
    ],
)
def test_loopback_rejected_by_default_and_allowed_when_allowlisted(
    monkeypatch: pytest.MonkeyPatch,
    url: str,
    host_to_allow: str,
    resolver_map: dict[str, list[str]],
) -> None:
    resolver = _resolver_from_map(resolver_map) if resolver_map else None
    with pytest.raises(CalendarValidationError):
        validate_caldav_url(url, resolver=resolver)

    _set_allowed_hosts(monkeypatch, [host_to_allow])
    normalized, ip_class = validate_caldav_url(url, resolver=resolver)
    assert normalized == url
    assert ip_class == "loopback"


@pytest.mark.parametrize(
    ("url", "allow_host", "resolver_map"),
    [
        ("https://169.254.169.254/latest/", "169.254.169.254", {}),
        ("https://metadata.google.internal/", "metadata.google.internal", {}),
        ("https://metadata.google.internal./", "metadata.google.internal", {}),
        ("https://metadata.azure.com/metadata/", "metadata.azure.com", {}),
        ("https://[fd00:ec2::254]/latest/", "fd00:ec2::254", {}),
        ("https://100.100.100.200/latest/", "100.100.100.200", {}),
        ("https://[::ffff:169.254.169.254]/", "::ffff:169.254.169.254", {}),
        ("https://[64:ff9b::a9fe:a9fe]/", "64:ff9b::a9fe:a9fe", {}),
        ("https://169.254.1.1/dav/", "169.254.1.1", {}),
        ("https://[fe80::1]/dav/", "fe80::1", {}),
        ("https://224.0.0.1/dav/", "224.0.0.1", {}),
        ("https://[ff02::1]/dav/", "ff02::1", {}),
        ("https://0.0.0.0/dav/", "0.0.0.0", {}),
        ("https://[::]/dav/", "::", {}),
        (
            "https://rebind.example.com/dav/",
            "rebind.example.com",
            {"rebind.example.com": ["169.254.169.254"]},
        ),
        (
            "https://rebind-ll.example.com/dav/",
            "rebind-ll.example.com",
            {"rebind-ll.example.com": ["169.254.42.42"]},
        ),
    ],
)
def test_metadata_and_special_addresses_unconditionally_blocked_even_if_allowlisted(
    monkeypatch: pytest.MonkeyPatch,
    url: str,
    allow_host: str,
    resolver_map: dict[str, list[str]],
) -> None:
    _set_allowed_hosts(monkeypatch, [allow_host])
    resolver = _resolver_from_map(resolver_map) if resolver_map else None
    with pytest.raises(CalendarValidationError):
        validate_caldav_url(url, resolver=resolver)


@pytest.mark.parametrize(
    "url",
    [
        "",
        "ftp://caldav.example.com/dav/",
        "file:///etc/passwd",
        "https:///dav/",
        "https://caldav.example.com/dav/\r\nX-Test: 1",
        "https://caldav.example.com:0/dav/",
        "https://caldav.example.com:99999/dav/",
        "https://evil.com\\@good.com/dav/",
    ],
)
def test_malformed_and_disallowed_urls_rejected(url: str) -> None:
    with pytest.raises(CalendarValidationError):
        validate_caldav_url(url)


def test_embedded_credentials_rejected_and_redacted() -> None:
    url = "https://alice:secret@caldav.example.com/dav/?token=topsecret"
    with pytest.raises(CalendarValidationError) as exc_info:
        validate_caldav_url(url)
    message = str(exc_info.value)
    assert "secret" not in message
    assert "topsecret" not in message
    assert "alice" not in message
    assert "https://caldav.example.com" in message


def test_dns_failure_fails_closed_with_redacted_error() -> None:
    def _fail_resolve(host: str) -> list[str]:
        raise socket.gaierror(f"lookup failed for {host}")

    with pytest.raises(CalendarSyncError) as exc_info:
        validate_caldav_url(
            "https://missing.example.com/dav/?k=supersecret",
            resolver=_fail_resolve,
        )
    assert "supersecret" not in str(exc_info.value)
    assert "https://missing.example.com" in str(exc_info.value)


@pytest.mark.parametrize("method", ["PUT", "POST", "DELETE", "MKCALENDAR", "PROPPATCH"])
def test_mutating_methods_rejected(method: str) -> None:
    called = False

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200)

    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        with pytest.raises(CalendarValidationError):
            caldav_request(method, "https://caldav.example.com/dav/", client=client)
    assert called is False


def test_redirect_from_public_to_private_or_loopback_blocked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_allowed_hosts(monkeypatch, ["127.0.0.1"])
    for target in ("https://192.168.1.5/dav/", "https://127.0.0.1/dav/"):
        seen_urls: list[str] = []

        def _handler(
            request: httpx.Request,
            _target: str = target,
            _seen: list[str] = seen_urls,
        ) -> httpx.Response:
            _seen.append(str(request.url))
            return httpx.Response(302, headers={"Location": _target})

        with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
            with pytest.raises(CalendarValidationError):
                caldav_request("GET", "https://public.example.com/dav/", client=client)
        assert seen_urls == ["https://public.example.com/dav/"]


def test_redirect_https_to_http_downgrade_blocked_even_if_allowlisted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_allowed_hosts(monkeypatch, ["public.example.com", "other.example.com"])
    seen_urls: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        return httpx.Response(
            302,
            headers={"Location": "http://public.example.com/dav/?secret=nope"},
        )

    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        with pytest.raises(CalendarValidationError) as exc_info:
            caldav_request("GET", "https://public.example.com/dav/", client=client)
    assert "nope" not in str(exc_info.value)
    assert seen_urls == ["https://public.example.com/dav/"]


def test_cross_origin_redirect_strips_credentials_and_stays_sticky() -> None:
    captured: list[tuple[str, dict[str, str]]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        captured.append((str(request.url), {k.lower(): v for k, v in request.headers.items()}))
        if request.url.host == "a.example.com" and request.url.path == "/start":
            return httpx.Response(302, headers={"Location": "https://b.example.com/bounce"})
        if request.url.host == "b.example.com":
            return httpx.Response(302, headers={"Location": "https://a.example.com/end"})
        return httpx.Response(200, content=b"ok")

    with httpx.Client(
        transport=httpx.MockTransport(_handler),
        headers={"X-Client-Default": "leakme"},
    ) as client:
        resp = caldav_request(
            "GET",
            "https://a.example.com/start",
            client=client,
            headers={
                "Authorization": "Bearer super-secret",
                "Cookie": "sid=abc",
                "Accept": "text/calendar",
            },
        )

    assert isinstance(resp, CalDavResponse)
    assert resp.status_code == 200
    assert resp.content == b"ok"
    assert resp.final_url == "https://a.example.com/end"
    assert len(captured) == 3

    # Initial hop keeps credentials.
    assert captured[0][1]["authorization"] == "Bearer super-secret"
    assert captured[0][1]["cookie"] == "sid=abc"
    # Cross-origin hop strips Authorization, Cookie, and client default headers permanently.
    for _, hop_headers in captured[1:]:
        assert "authorization" not in hop_headers
        assert "cookie" not in hop_headers
        assert "x-client-default" not in hop_headers
        assert hop_headers.get("accept") == "text/calendar"


def test_cross_origin_redirect_suppresses_client_and_call_auth() -> None:
    captured: list[dict[str, str]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        captured.append({k.lower(): v for k, v in request.headers.items()})
        if request.url.host == "a.example.com" and request.url.path == "/start":
            return httpx.Response(302, headers={"Location": "https://b.example.com/bounce"})
        if request.url.host == "b.example.com":
            return httpx.Response(302, headers={"Location": "https://a.example.com/end"})
        return httpx.Response(200, content=b"ok")

    with httpx.Client(
        transport=httpx.MockTransport(_handler),
        auth=("client-user", "client-pass"),
    ) as client:
        resp = caldav_request("GET", "https://a.example.com/start", client=client)

    assert resp.status_code == 200
    assert len(captured) == 3
    assert "authorization" not in captured[0]
    assert "authorization" not in captured[1]
    assert "authorization" not in captured[2]

    captured.clear()
    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        resp = caldav_request(
            "GET",
            "https://a.example.com/start",
            client=client,
            auth=("call-user", "call-pass"),
        )

    assert resp.status_code == 200
    assert len(captured) == 3
    assert captured[0]["authorization"].startswith("Basic ")
    assert "authorization" not in captured[1]
    assert "authorization" not in captured[2]


@pytest.mark.parametrize("method", ["PROPFIND", "REPORT"])
def test_cross_origin_redirect_refuses_non_empty_xml_body(method: str) -> None:
    seen_urls: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        return httpx.Response(307, headers={"Location": "https://other.example.com/dav/"})

    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        with pytest.raises(CalendarSyncError) as exc_info:
            caldav_request(
                method,
                "https://caldav.example.com/dav/",
                client=client,
                headers={"Content-Type": "application/xml"},
                content=b"<d:propfind xmlns:d='DAV:'/>",
            )
    assert "https://other.example.com" in str(exc_info.value)
    assert seen_urls == ["https://caldav.example.com/dav/"]


def test_same_origin_relative_redirect_preserves_credentials_and_body() -> None:
    seen: list[tuple[str, str, str | None, bytes]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        assert request.extensions["timeout"] == {
            "connect": 5.0,
            "read": 15.0,
            "write": 10.0,
            "pool": 5.0,
        }
        seen.append(
            (
                request.method,
                str(request.url),
                request.headers.get("authorization"),
                request.read(),
            )
        )
        if request.url.path == "/dav":
            return httpx.Response(301, headers={"Location": "/dav/"})
        return httpx.Response(207, content=b"<multistatus/>")

    body = b"<d:propfind xmlns:d='DAV:'/>"
    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        resp = caldav_request(
            "PROPFIND",
            "https://caldav.example.com/dav",
            client=client,
            auth=("alice", "pw"),
            content=body,
        )

    assert resp.status_code == 207
    assert resp.final_url == "https://caldav.example.com/dav/"
    assert len(seen) == 2
    assert seen[1][0] == "PROPFIND"
    assert seen[1][2] is not None and seen[1][2].startswith("Basic ")
    assert seen[1][3] == body


def test_redirect_limit_and_missing_location_fail_cleanly() -> None:
    def _loop(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"Location": "/next"})

    with httpx.Client(transport=httpx.MockTransport(_loop)) as client:
        with pytest.raises(CalendarSyncError, match="redirect limit"):
            caldav_request(
                "GET",
                "https://caldav.example.com/0",
                client=client,
                max_redirects=2,
            )

    def _missing_location(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302)

    with httpx.Client(transport=httpx.MockTransport(_missing_location)) as client:
        with pytest.raises(CalendarSyncError, match="Location"):
            caldav_request("GET", "https://caldav.example.com/0", client=client)


def test_malformed_redirect_location_raises_validation_error() -> None:
    def _bad_location(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"Location": "http://[invalid"})

    with httpx.Client(transport=httpx.MockTransport(_bad_location)) as client:
        with pytest.raises(CalendarValidationError, match="Invalid CalDAV redirect Location") as exc_info:
            caldav_request("GET", "https://caldav.example.com/0", client=client)

    assert exc_info.value.__cause__ is None
    assert "https://caldav.example.com" in str(exc_info.value)


def test_response_exceeding_max_bytes_aborts_streaming_early() -> None:
    chunks_yielded = 0

    class _OversizedStream(httpx.SyncByteStream):
        def __iter__(self):
            nonlocal chunks_yielded
            for _ in range(100):
                chunks_yielded += 1
                yield b"x" * 1024

    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=_OversizedStream())

    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        with pytest.raises(CalendarSyncError, match="exceeds"):
            caldav_request(
                "GET",
                "https://caldav.example.com/big.ics",
                client=client,
                max_bytes=2048,
            )

    # Stopped as soon as the 3rd chunk would push past 2048 bytes.
    assert chunks_yielded == 3


def test_response_declared_content_length_exceeding_max_bytes_aborts_before_stream() -> None:
    chunks_yielded = 0

    class _NeverReadStream(httpx.SyncByteStream):
        def __iter__(self):
            nonlocal chunks_yielded
            chunks_yielded += 1
            yield b"x" * 16

    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"Content-Length": "4096"},
            stream=_NeverReadStream(),
        )

    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        with pytest.raises(CalendarSyncError, match="exceeds"):
            caldav_request(
                "GET",
                "https://caldav.example.com/big.ics",
                client=client,
                max_bytes=2048,
            )

    assert chunks_yielded == 0


def test_httpx_transport_error_redacts_url_credentials_and_query() -> None:
    def _boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(
            "failed connecting to https://alice:secret@caldav.example.com/dav/?token=xyz"
        )

    with httpx.Client(transport=httpx.MockTransport(_boom)) as client:
        with pytest.raises(CalendarSyncError) as exc_info:
            caldav_request(
                "GET",
                "https://caldav.example.com/dav/?token=xyz",
                client=client,
            )

    message = str(exc_info.value)
    assert "secret" not in message
    assert "xyz" not in message
    assert "https://caldav.example.com" in message
    assert "ConnectError" in message


def test_reserved_ipv4_unconditionally_blocked_even_if_allowlisted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_allowed_hosts(monkeypatch, ["240.0.0.1"])
    assert is_http_allowed_for_caldav_url("http://240.0.0.1/dav/") is False
    with pytest.raises(CalendarValidationError, match="reserved"):
        validate_caldav_url("https://240.0.0.1/dav/")


def test_caldav_request_propagates_initial_ip_class_and_blocks_follow_up_private_hop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_allowed_hosts(monkeypatch, ["127.0.0.1"])
    seen_urls: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        return httpx.Response(200, content=b"ok")

    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        resp = caldav_request("GET", "https://public.example.com/dav/", client=client)
        assert resp.initial_ip_class == "public"
        assert seen_urls == ["https://public.example.com/dav/"]

        for target in ("https://192.168.1.10/dav/", "https://127.0.0.1/dav/"):
            with pytest.raises(CalendarValidationError):
                caldav_request(
                    "GET",
                    target,
                    client=client,
                    is_redirect=True,
                    initial_ip_class=resp.initial_ip_class,
                )
        assert seen_urls == ["https://public.example.com/dav/"]


def test_hop0_suppresses_ambient_client_and_netrc_auth(tmp_path) -> None:
    netrc_file = tmp_path / ".netrc"
    netrc_file.write_text(
        "machine a.example.com login netrc-user password netrc-secret\n",
        encoding="utf-8",
    )
    captured: list[dict[str, str]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        captured.append({k.lower(): v for k, v in request.headers.items()})
        return httpx.Response(200, content=b"ok")

    with httpx.Client(
        transport=httpx.MockTransport(_handler),
        auth=httpx.NetRCAuth(file=str(netrc_file)),
    ) as client:
        resp = caldav_request("GET", "https://a.example.com/dav/", client=client)

    assert resp.status_code == 200
    assert len(captured) == 1
    assert "authorization" not in captured[0]

    captured.clear()
    with httpx.Client(
        transport=httpx.MockTransport(_handler),
        auth=("ambient-user", "ambient-pass"),
    ) as client:
        resp = caldav_request("GET", "https://a.example.com/dav/", client=client)

    assert resp.status_code == 200
    assert len(captured) == 1
    assert "authorization" not in captured[0]


