"""Provenance and transport for reviewed public llama.cpp release assets."""

from __future__ import annotations

import asyncio
import errno
import re
from collections.abc import Callable
from functools import partial
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING
from urllib.parse import quote, urlsplit

import httpx

from tldw_chatbook.Model_Artifacts.fetch import FetchError, stream_fetch
from tldw_chatbook.Utils.egress import EgressBlockedError, check_url_or_raise_async
from tldw_chatbook.Utils.input_validation import strict_json_loads
from tldw_chatbook.Utils.private_http_logs import private_http_logs

if TYPE_CHECKING:
    from tldw_chatbook.LLM_Management.llamacpp_runtime_bundle import ReleasePin


_REPO_API = "https://api.github.com/repos/ggml-org/llama.cpp"
_RELEASE_CDN = "release-assets.githubusercontent.com"
_GITHUB_JSON = "application/vnd.github+json"
_FULL_SHA = re.compile(r"[0-9a-f]{40}")
_MAX_ANNOTATED_TAGS = 8
_MAX_REDIRECTS = 3
_MAX_METADATA_BYTES = 2 * 1024 * 1024
_CONNECT_TIMEOUT = 10.0
_READ_TIMEOUT = 30.0
_METADATA_TIMEOUT = 30.0
_OVERALL_TIMEOUT = 600.0
_CANCEL_POLL_INTERVAL = 0.1


class RuntimeDownloadError(RuntimeError):
    """Release provenance or acquisition failed without carrying a URL or path."""


class RuntimeDownloadCancelled(RuntimeDownloadError):
    """The caller cancelled the staged transfer."""


async def _omit_cookies(request: httpx.Request) -> None:
    # The shared client can receive Set-Cookie even on a redirect.
    request.headers.pop("cookie", None)


async def _metadata(client: httpx.AsyncClient, url: str) -> dict[str, object]:
    body = bytearray()
    async with asyncio.timeout(_METADATA_TIMEOUT):
        async with asyncio.timeout(_CONNECT_TIMEOUT):
            await check_url_or_raise_async(url)
        async with client.stream(
            "GET", url, headers={"Accept": _GITHUB_JSON}
        ) as response:
            if (
                response.status_code != 200
                or response.headers.get("content-encoding", "identity").strip().lower()
                != "identity"
            ):
                raise RuntimeDownloadError("GitHub release metadata was unavailable.")
            async for chunk in response.aiter_bytes():
                if len(body) + len(chunk) > _MAX_METADATA_BYTES:
                    raise RuntimeDownloadError(
                        "GitHub release metadata exceeded its size limit."
                    )
                body.extend(chunk)
    try:
        result = strict_json_loads(body.decode("utf-8"))
    except ValueError:
        result = None
    if not isinstance(result, dict):
        raise RuntimeDownloadError("GitHub release metadata was malformed.")
    return result


def _validate_release(
    release: dict[str, object], pin: ReleasePin, asset_url: str
) -> None:
    release_url = f"{_REPO_API}/releases/{pin.release_id}"
    assets = release.get("assets")
    if (
        type(release.get("id")) is not int
        or release["id"] != pin.release_id
        or release.get("tag_name") != pin.tag
        or release.get("draft") is not False
        or release.get("url") != release_url
        or release.get("assets_url") != f"{release_url}/assets"
        or not isinstance(assets, list)
    ):
        raise RuntimeDownloadError(
            "GitHub release metadata differs from the reviewed release."
        )

    matches = [
        asset
        for asset in assets
        if isinstance(asset, dict)
        and (asset.get("id") == pin.asset_id or asset.get("name") == pin.asset_name)
    ]
    if len(matches) != 1:
        raise RuntimeDownloadError(
            "The reviewed asset is missing or ambiguous in the GitHub release."
        )
    asset = matches[0]
    digest = asset.get("digest")
    if (
        type(asset.get("id")) is not int
        or asset["id"] != pin.asset_id
        or asset.get("name") != pin.asset_name
        or asset.get("state") != "uploaded"
        or asset.get("url") != asset_url
        or type(asset.get("size")) is not int
        or asset["size"] != pin.archive_size
        or (digest is not None and digest != f"sha256:{pin.archive_sha256}")
    ):
        raise RuntimeDownloadError(
            "GitHub asset metadata differs from the reviewed archive."
        )


async def _validate_tag(client: httpx.AsyncClient, pin: ReleasePin, tag: str) -> None:
    ref_url = f"{_REPO_API}/git/refs/tags/{tag}"
    ref = await _metadata(client, ref_url)
    if ref.get("ref") != f"refs/tags/{pin.tag}" or ref.get("url") != ref_url:
        raise RuntimeDownloadError("GitHub tag metadata differs from the reviewed tag.")

    target = ref.get("object")
    seen: set[str] = set()
    while isinstance(target, dict):
        sha = target.get("sha")
        kind = target.get("type")
        if not isinstance(sha, str) or not _FULL_SHA.fullmatch(sha):
            break
        if kind == "commit":
            if (
                sha == pin.commit
                and target.get("url") == f"{_REPO_API}/git/commits/{sha}"
            ):
                return
            break
        if kind != "tag" or sha in seen or len(seen) >= _MAX_ANNOTATED_TAGS:
            break
        tag_url = f"{_REPO_API}/git/tags/{sha}"
        if target.get("url") != tag_url:
            break
        seen.add(sha)
        tag_data = await _metadata(client, tag_url)
        if tag_data.get("sha") != sha or tag_data.get("url") != tag_url:
            break
        target = tag_data.get("object")
    raise RuntimeDownloadError(
        "GitHub tag provenance differs from the reviewed commit."
    )


def _validate_asset_hop(
    asset_url: str, current: httpx.URL, hop: int, location: str | None
) -> None:
    if hop == 0 and str(current) == asset_url:
        return
    if (
        hop == 0
        or hop > _MAX_REDIRECTS
        or current.scheme != "https"
        or current.host != _RELEASE_CDN
        or current.port not in (None, 443)
        or current.userinfo
        or current.fragment
        or location is None
        or "#" in location
        or "@" in urlsplit(location).netloc
    ):
        raise RuntimeDownloadError(
            "GitHub release asset redirect was outside the approved route."
        )


async def _transfer(
    pin: ReleasePin, destination: Path, on_bytes: Callable[[int], None]
) -> None:
    with private_http_logs():
        async with httpx.AsyncClient(
            trust_env=False,
            verify=True,
            http2=False,
            follow_redirects=False,
            timeout=httpx.Timeout(_READ_TIMEOUT, connect=_CONNECT_TIMEOUT),
            headers={"Accept-Encoding": "identity"},
            event_hooks={"request": [_omit_cookies]},
        ) as client:
            tag = quote(pin.tag, safe="")
            asset_url = f"{_REPO_API}/releases/assets/{pin.asset_id}"
            release = await _metadata(client, f"{_REPO_API}/releases/tags/{tag}")
            _validate_release(release, pin, asset_url)
            await _validate_tag(client, pin, tag)
            await stream_fetch(
                asset_url,
                destination,
                client=client,
                max_bytes=pin.archive_size,
                headers={"Accept": "application/octet-stream"},
                on_chunk=on_bytes,
                hop_policy=partial(_validate_asset_hop, asset_url),
                require_exact_size=True,
            )


async def download_pinned_release(
    pin: ReleasePin, destination: Path, cancel: Event, on_bytes: Callable[[int], None]
) -> None:
    """Download the complete reviewed asset into caller-owned staging.

    Args:
        pin: A release pin parsed from the reviewed catalog.
        destination: Private staging archive path.
        cancel: A thread-safe signal checked during DNS, HTTP and body reads.
        on_bytes: Called with each newly written chunk's size.

    Raises:
        RuntimeDownloadError: The provenance, transport or byte count failed.
        RuntimeDownloadCancelled: The caller set the cancellation signal.
    """
    if cancel.is_set():
        raise RuntimeDownloadCancelled("Runtime download cancelled.")

    failure = None
    try:
        async with asyncio.timeout(_OVERALL_TIMEOUT):
            transfer = asyncio.create_task(_transfer(pin, destination, on_bytes))
            try:
                while not transfer.done() and not cancel.is_set():
                    await asyncio.wait((transfer,), timeout=_CANCEL_POLL_INTERVAL)
                if cancel.is_set():
                    raise RuntimeDownloadCancelled("Runtime download cancelled.")
                transfer.result()
            finally:
                transfer.cancel()
                await asyncio.gather(transfer, return_exceptions=True)
    except (TimeoutError, httpx.TimeoutException):
        failure = "GitHub release download timed out."
    except EgressBlockedError:
        failure = "Network policy blocked the GitHub release download."
    except FetchError:
        failure = "GitHub release asset transfer failed."
    except OSError as error:
        failure = (
            "There is not enough disk space for this runtime."
            if error.errno == errno.ENOSPC
            else "GitHub release download failed."
        )
    except (httpx.HTTPError, httpx.InvalidURL, ValueError):
        failure = "GitHub release download failed."
    if failure is not None:
        raise RuntimeDownloadError(failure)
