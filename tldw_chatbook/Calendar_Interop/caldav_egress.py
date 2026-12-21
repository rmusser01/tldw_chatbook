"""Guarded CalDAV HTTP egress and SSRF enforcement (ADR-415).

This module is the single outbound HTTP choke point for local-mode read-only
CalDAV operations. It layers CalDAV-specific rules over
:mod:`tldw_chatbook.Utils.egress`:

- Only read-only verbs (``OPTIONS``, ``PROPFIND``, ``REPORT``, ``GET``) are
  permitted.
- ``https://`` is required by default; ``http://`` and loopback hosts are
  allowed only when listed in ``[web_security] allowed_hosts``.
- Cloud metadata hostnames/IPs, link-local, multicast, and unspecified
  addresses are unconditionally blocked even if allowlisted.
- Private LAN/ULA/CGNAT hosts are allowed over HTTPS on the initial
  user-entered hop, but redirects from a public host to a private or loopback
  IP are unconditionally blocked.
- Redirects are followed manually (``follow_redirects=False``) with HTTPS->HTTP
  downgrade blocking, sticky cross-origin credential stripping, and refusal to
  forward non-empty request bodies across origin boundaries.
- Responses are streamed with a hard byte cap and bounded timeouts.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import ipaddress
import socket
from typing import Any
from urllib.parse import urljoin, urlsplit, urlunsplit

import httpx

from ..Utils import egress
from .errors import CalendarSyncError, CalendarValidationError

ALLOWED_CALDAV_METHODS: frozenset[str] = frozenset(
    {"OPTIONS", "PROPFIND", "REPORT", "GET"}
)
MAX_CALDAV_REDIRECTS: int = 5
MAX_CALDAV_RESPONSE_BYTES: int = 5 * 1024 * 1024
DEFAULT_CALDAV_TIMEOUT = httpx.Timeout(connect=5.0, read=15.0, write=10.0, pool=5.0)

_REDIRECT_STATUS_CODES: frozenset[int] = frozenset({301, 302, 303, 307, 308})
_UNCONDITIONAL_BLOCK_CLASSES: frozenset[str] = frozenset(
    {"metadata", "link_local", "multicast", "unspecified", "reserved"}
)


@dataclass(frozen=True)
class CalDavResponse:
    """Bounded CalDAV HTTP response returned by :func:`caldav_request`."""

    status_code: int
    headers: Mapping[str, str]
    content: bytes
    final_url: str
    initial_ip_class: str | None = None


def _has_control_chars(value: str) -> bool:
    return any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value)


def _is_host_allowlisted(host: str, match_host: str) -> bool:
    allowed_hosts = egress._config_allowed_hosts()
    return match_host in allowed_hosts or host in allowed_hosts


def _parse_caldav_url(url: str) -> tuple[str, str, str, str, int | None, str]:
    """Parse and syntactically validate a CalDAV URL.

    Returns:
        ``(normalized_url, scheme, host, match_host, port, origin_label)``.

    Raises:
        CalendarValidationError: If the URL is malformed, uses an unsupported
            scheme, contains control characters, or embeds credentials.
    """
    if not isinstance(url, str) or not url:
        raise CalendarValidationError("CalDAV URL must be a non-empty string")
    if _has_control_chars(url):
        raise CalendarValidationError("CalDAV URL contains control characters")

    origin = egress.log_origin(url)
    try:
        parsed = urlsplit(url)
    except ValueError as exc:
        raise CalendarValidationError(f"Invalid CalDAV URL for {origin}") from exc

    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise CalendarValidationError(
            f"Unsupported CalDAV URL scheme for {origin}; only http/https are allowed"
        )
    if "\\" in parsed.netloc:
        raise CalendarValidationError(f"Invalid CalDAV URL authority for {origin}")
    if parsed.username is not None or parsed.password is not None:
        raise CalendarValidationError(
            f"Embedded credentials are not allowed in CalDAV URL for {origin}"
        )

    host = (parsed.hostname or "").lower()
    match_host = host.rstrip(".")
    if not match_host:
        raise CalendarValidationError(f"CalDAV URL must include a host for {origin}")

    try:
        port = parsed.port
    except ValueError:
        raise CalendarValidationError(
            f"Invalid CalDAV URL port for {origin}"
        ) from None
    if port is not None and not (1 <= port <= 65535):
        raise CalendarValidationError(f"Invalid CalDAV URL port for {origin}")

    rendered_host = f"[{host}]" if ":" in host else host
    rendered_port = f":{port}" if port is not None else ""
    netloc = f"{rendered_host}{rendered_port}"
    normalized = urlunsplit((scheme, netloc, parsed.path, parsed.query, ""))
    return normalized, scheme, host, match_host, port, origin


def _classify_caldav_ip(ip_str: str, origin: str) -> str:
    """Classify one IP address into CalDAV SSRF policy categories."""
    clean = ip_str.split("%", 1)[0]
    try:
        ip = egress._effective_ip(clean)
    except ValueError as exc:
        raise CalendarValidationError(
            f"CalDAV host resolved to an invalid IP address for {origin}"
        ) from exc

    egress_class = egress._classify_ip(clean)
    if egress_class == "metadata":
        return "metadata"
    if ip.is_link_local:
        return "link_local"
    if ip.is_multicast:
        return "multicast"
    if ip.is_unspecified:
        return "unspecified"
    if ip.is_loopback:
        return "loopback"
    if ip.is_reserved:
        return "reserved"
    if egress_class == "public":
        return "public"
    return "private"


def _try_parse_ip_literal(host: str) -> str | None:
    """Return the zone-stripped IP string if ``host`` is an IP literal."""
    candidate = host.split("%", 1)[0]
    try:
        ipaddress.ip_address(candidate)
    except ValueError:
        return None
    return candidate


def _is_localhost_name(match_host: str) -> bool:
    return match_host == "localhost" or match_host.endswith(".localhost")


def is_http_allowed_for_caldav_url(url: str) -> bool:
    """Return True iff plain ``http://`` is permitted for ``url``'s host.

    This performs no DNS resolution and is safe for UI validation. Metadata
    hostnames and unconditionally blocked IP literals always return ``False``
    even if listed in ``[web_security] allowed_hosts``.
    """
    try:
        _, scheme, host, match_host, _, origin = _parse_caldav_url(url)
    except CalendarValidationError:
        return False
    if scheme != "http":
        return False
    if match_host in egress.METADATA_HOSTNAMES:
        return False
    literal = _try_parse_ip_literal(host)
    if literal is not None:
        if _classify_caldav_ip(literal, origin) in _UNCONDITIONAL_BLOCK_CLASSES:
            return False
    return _is_host_allowlisted(host, match_host)


def validate_caldav_url(
    url: str,
    *,
    is_redirect: bool = False,
    initial_ip_class: str | None = None,
    resolver: Callable[[str], list[str]] | None = None,
) -> tuple[str, str]:
    """Validate a CalDAV URL against SSRF and scheme policies.

    Args:
        url: Candidate CalDAV endpoint or redirect target.
        is_redirect: Whether this URL is a redirect hop rather than the
            initial user-entered endpoint.
        initial_ip_class: Resolved IP class of hop 0 when ``is_redirect=True``.
        resolver: Optional hostname resolver override for testing.

    Returns:
        ``(normalized_url, resolved_ip_class)`` where ``resolved_ip_class`` is
        ``"public"``, ``"private"``, or ``"loopback"``.

    Raises:
        CalendarValidationError: If the URL violates syntax, scheme, or SSRF
            policy rules.
        CalendarSyncError: If hostname resolution fails or returns no records.
    """
    normalized, scheme, host, match_host, _, origin = _parse_caldav_url(url)

    if match_host in egress.METADATA_HOSTNAMES:
        raise CalendarValidationError(
            f"CalDAV URL blocked (metadata hostname) for {origin}"
        )

    host_allowed = _is_host_allowlisted(host, match_host)
    if scheme == "http" and not host_allowed:
        raise CalendarValidationError(
            f"Plain HTTP CalDAV URL is not allowed for {origin}; "
            "use HTTPS or add the host to [web_security] allowed_hosts"
        )

    literal = _try_parse_ip_literal(host)
    if literal is not None:
        ips = [literal]
    else:
        resolve_fn = resolver if resolver is not None else egress._resolve
        try:
            ips = list(resolve_fn(host))
        except (OSError, socket.gaierror) as exc:
            raise CalendarSyncError(
                f"Could not resolve CalDAV host for {origin}"
            ) from exc
        if not ips:
            raise CalendarSyncError(f"CalDAV host resolved to no addresses for {origin}")

    classes = {_classify_caldav_ip(ip_str, origin) for ip_str in ips}

    for blocked_class in (
        "metadata",
        "link_local",
        "multicast",
        "unspecified",
        "reserved",
    ):
        if blocked_class in classes:
            raise CalendarValidationError(
                f"CalDAV URL blocked ({blocked_class}) for {origin}"
            )

    is_loopback = "loopback" in classes or _is_localhost_name(match_host)
    if is_loopback:
        if is_redirect and initial_ip_class == "public":
            raise CalendarValidationError(
                f"CalDAV redirect from public host to loopback blocked for {origin}"
            )
        if not host_allowed:
            raise CalendarValidationError(
                f"Loopback CalDAV URL is not allowed for {origin}; "
                "add the host to [web_security] allowed_hosts"
            )
        return normalized, "loopback"

    if "private" in classes:
        if is_redirect and initial_ip_class == "public":
            raise CalendarValidationError(
                f"CalDAV redirect from public host to private IP blocked for {origin}"
            )
        return normalized, "private"

    return normalized, "public"


def _check_content_length(
    response: httpx.Response, max_bytes: int, origin: str
) -> None:
    raw = response.headers.get("content-length")
    if not raw:
        return
    try:
        declared = int(raw.strip())
    except ValueError:
        return
    if declared > max_bytes:
        raise CalendarSyncError(
            f"CalDAV response exceeds {max_bytes} bytes for {origin}"
        )


def caldav_request(
    method: str,
    url: str,
    *,
    client: httpx.Client,
    headers: Mapping[str, str] | None = None,
    content: bytes | str | None = None,
    auth: httpx.Auth | tuple[str, str] | None = None,
    max_bytes: int = MAX_CALDAV_RESPONSE_BYTES,
    max_redirects: int = MAX_CALDAV_REDIRECTS,
    resolver: Callable[[str], list[str]] | None = None,
    is_redirect: bool = False,
    initial_ip_class: str | None = None,
) -> CalDavResponse:
    """Execute a read-only CalDAV HTTP request with per-hop SSRF guards.

    Args:
        method: HTTP verb; must be in :data:`ALLOWED_CALDAV_METHODS`.
        url: Target URL.
        client: Caller-supplied ``httpx.Client`` (used with
            ``follow_redirects=False`` and streaming enabled).
        headers: Optional per-request headers.
        content: Optional request body (never forwarded cross-origin).
        auth: Optional httpx auth object or ``(username, password)`` tuple
            (sent on same-origin hops only).
        max_bytes: Maximum response body size in bytes.
        max_redirects: Maximum number of redirect hops to follow.
        resolver: Optional hostname resolver override for testing.
        is_redirect: Whether this call is a follow-up hop (e.g. from XML
            discovery) rather than the initial user-entered endpoint.
        initial_ip_class: Resolved IP class of hop 0 when ``is_redirect=True``.

    Returns:
        A bounded :class:`CalDavResponse`.

    Raises:
        CalendarValidationError: On disallowed method, invalid URL, HTTPS->HTTP
            downgrade, or SSRF policy rejection.
        CalendarSyncError: On DNS failure, redirect errors/limits, cross-origin
            body forwarding refusal, oversized responses, or transport errors.
    """
    verb = method.strip().upper() if isinstance(method, str) else ""
    if verb not in ALLOWED_CALDAV_METHODS:
        allowed = ", ".join(sorted(ALLOWED_CALDAV_METHODS))
        raise CalendarValidationError(
            f"Unsupported CalDAV HTTP method {verb!r}; allowed: {allowed}"
        )
    if max_bytes < 0:
        raise CalendarValidationError("CalDAV max_bytes must be non-negative")
    if max_redirects < 0:
        raise CalendarValidationError("CalDAV max_redirects must be non-negative")

    body_bytes = content.encode("utf-8") if isinstance(content, str) else content
    current_url = url
    eff_initial_ip_class: str | None = initial_ip_class
    origins: egress._StickyOriginPolicy | None = None

    for hop in range(max_redirects + 1):
        current_url, hop_ip_class = validate_caldav_url(
            current_url,
            is_redirect=(is_redirect or hop > 0),
            initial_ip_class=eff_initial_ip_class,
            resolver=resolver,
        )
        if hop == 0 or origins is None:
            if eff_initial_ip_class is None:
                eff_initial_ip_class = hop_ip_class
            origins = egress._StickyOriginPolicy(current_url)

        is_same_origin = origins.hop_carries_credentials(current_url)
        origin = egress.log_origin(current_url)

        if not is_same_origin and body_bytes:
            raise CalendarSyncError(
                f"Refusing to forward {verb} request body across redirect origin "
                f"to {origin}"
            )

        request = client.build_request(
            verb,
            current_url,
            headers=egress._hop_headers(headers, is_same_origin),
            content=body_bytes if body_bytes is not None else None,
            timeout=DEFAULT_CALDAV_TIMEOUT,
        )
        if not is_same_origin:
            egress.strip_cross_origin_request_headers(request.headers)

        send_kwargs: dict[str, Any] = {"stream": True, "follow_redirects": False}
        if not is_same_origin:
            send_kwargs["auth"] = None
        elif auth is not None:
            send_kwargs["auth"] = auth

        try:
            response = client.send(request, **send_kwargs)
        except httpx.HTTPError as exc:
            raise CalendarSyncError(
                f"CalDAV request failed for {origin}: {type(exc).__name__}"
            ) from None

        try:
            if response.status_code in _REDIRECT_STATUS_CODES:
                location = response.headers.get("location")
                if not location:
                    raise CalendarSyncError(
                        f"CalDAV redirect missing Location header for {origin}"
                    )
                try:
                    next_url = urljoin(current_url, location)
                    next_scheme = urlsplit(next_url).scheme.lower()
                except ValueError:
                    raise CalendarValidationError(
                        f"Invalid CalDAV redirect Location for {origin}"
                    ) from None
                current_scheme = urlsplit(current_url).scheme.lower()
                if current_scheme == "https" and next_scheme == "http":
                    raise CalendarValidationError(
                        "CalDAV HTTPS to HTTP redirect downgrade blocked "
                        f"for {egress.log_origin(next_url)}"
                    )
                if hop >= max_redirects:
                    raise CalendarSyncError(
                        f"CalDAV redirect limit ({max_redirects}) exceeded "
                        f"for {egress.log_origin(url)}"
                    )
                current_url = next_url
                continue

            _check_content_length(response, max_bytes, origin)
            collected = bytearray()
            try:
                for chunk in response.iter_bytes():
                    if len(collected) + len(chunk) > max_bytes:
                        raise CalendarSyncError(
                            f"CalDAV response exceeds {max_bytes} bytes for {origin}"
                        )
                    collected.extend(chunk)
            except httpx.HTTPError as exc:
                raise CalendarSyncError(
                    f"CalDAV response stream failed for {origin}: {type(exc).__name__}"
                ) from None

            return CalDavResponse(
                status_code=response.status_code,
                headers=httpx.Headers(response.headers),
                content=bytes(collected),
                final_url=str(response.url),
                initial_ip_class=eff_initial_ip_class,
            )
        finally:
            response.close()

    raise CalendarSyncError(
        f"CalDAV redirect limit ({max_redirects}) exceeded "
        f"for {egress.log_origin(url)}"
    )


__all__ = [
    "ALLOWED_CALDAV_METHODS",
    "DEFAULT_CALDAV_TIMEOUT",
    "MAX_CALDAV_REDIRECTS",
    "MAX_CALDAV_RESPONSE_BYTES",
    "CalDavResponse",
    "caldav_request",
    "is_http_allowed_for_caldav_url",
    "validate_caldav_url",
]
