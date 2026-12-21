"""Zero-Textual --version formatting and opt-in managed release-channel update checks (TASK-48314, ADR-428)."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from importlib import metadata
import json
import os
import re
from typing import Any
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

FALLBACK_VERSION = "0.2.3"
_SEMVER_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)(?:[-+].*)?$")


def parse_semver(version: str) -> tuple[int, int, int] | None:
    """Parse ``MAJOR.MINOR.PATCH`` (with optional ``v`` prefix or pre-release suffix)."""
    match = _SEMVER_RE.match(str(version or "").strip())
    if not match:
        return None
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def get_installed_version() -> str:
    """Return installed ``tldw_chatbook`` semver without importing app or Textual."""
    try:
        ver = metadata.version("tldw_chatbook")
        if ver and ver.strip():
            return ver.strip()
    except metadata.PackageNotFoundError:
        pass
    return FALLBACK_VERSION


def format_version_line(
    *,
    version: str | None = None,
    commit_hash: str | None = None,
) -> str:
    """Format exact ``tldw-cli <semver> (<commit>)`` version string."""
    ver = (version or get_installed_version()).strip()
    commit = (
        commit_hash
        if commit_hash is not None
        else os.environ.get("TLDW_BUILD_COMMIT", "")
    ).strip()
    if commit:
        return f"tldw-cli {ver} ({commit[:12]})"
    return f"tldw-cli {ver}"


@dataclass(frozen=True, slots=True)
class UpdateChannelConfig:
    """Opt-in release-channel configuration (off by default; never phones home unasked)."""

    enabled: bool = False
    feed_url: str | None = None
    channel: str = "stable"
    timeout_seconds: float = 3.0


@dataclass(frozen=True, slots=True)
class UpdateCheckResult:
    """Non-blocking outcome of one opt-in managed update check."""

    checked: bool
    update_available: bool
    current_version: str
    latest_version: str | None = None
    release_notes_url: str | None = None
    notice: str | None = None
    error: str | None = None


HttpJsonGetFn = Callable[[str, float], Mapping[str, Any]]


def _default_http_json_get(url: str, timeout: float) -> Mapping[str, Any]:
    req = Request(url, headers={"Accept": "application/json", "User-Agent": "tldw-cli"})
    with urlopen(req, timeout=timeout) as resp:  # noqa: S310 - scheme validated before call
        data = json.loads(resp.read(65536).decode("utf-8"))
        return data if isinstance(data, Mapping) else {}


def _is_allowed_feed_url(url: str) -> bool:
    parsed = urlsplit(url)
    if parsed.scheme == "https" and bool(parsed.hostname):
        return True
    if parsed.scheme == "http" and (parsed.hostname or "").lower() in (
        "localhost",
        "127.0.0.1",
    ):
        return True
    return False


def check_managed_update(
    config: UpdateChannelConfig,
    *,
    current_version: str | None = None,
    http_get: HttpJsonGetFn = _default_http_json_get,
) -> UpdateCheckResult:
    """Check an opt-in release feed for an approved update (never blocks or raises)."""
    cur = (current_version or get_installed_version()).strip()
    if not config.enabled:
        return UpdateCheckResult(
            checked=False,
            update_available=False,
            current_version=cur,
        )
    feed = (config.feed_url or "").strip()
    if not feed or not _is_allowed_feed_url(feed):
        return UpdateCheckResult(
            checked=False,
            update_available=False,
            current_version=cur,
            error="invalid or non-HTTPS update feed URL",
        )
    try:
        payload = http_get(feed, max(0.5, float(config.timeout_seconds)))
    except Exception as exc:
        return UpdateCheckResult(
            checked=False,
            update_available=False,
            current_version=cur,
            error=f"update check skipped ({type(exc).__name__})",
        )

    channel_map = payload.get("channels")
    entry: Mapping[str, Any] = payload
    if isinstance(channel_map, Mapping) and isinstance(
        channel_map.get(config.channel), Mapping
    ):
        entry = channel_map[config.channel]

    latest = str(entry.get("version") or entry.get("latest_version") or "").strip()
    notes_url = str(entry.get("release_notes_url") or entry.get("url") or "").strip() or None
    cur_tuple = parse_semver(cur)
    lat_tuple = parse_semver(latest)
    if not latest or cur_tuple is None or lat_tuple is None:
        return UpdateCheckResult(
            checked=True,
            update_available=False,
            current_version=cur,
            latest_version=latest or None,
        )
    available = lat_tuple > cur_tuple
    notice = (
        f"Update available on '{config.channel}' channel: tldw-cli {latest} "
        f"(installed: {cur})."
        if available
        else None
    )
    return UpdateCheckResult(
        checked=True,
        update_available=available,
        current_version=cur,
        latest_version=latest,
        release_notes_url=notes_url,
        notice=notice,
    )


__all__ = [
    "FALLBACK_VERSION",
    "UpdateChannelConfig",
    "UpdateCheckResult",
    "check_managed_update",
    "format_version_line",
    "get_installed_version",
    "parse_semver",
]
