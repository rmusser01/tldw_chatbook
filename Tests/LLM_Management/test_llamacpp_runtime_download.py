"""Exercise the pinned GitHub download with real HTTPX requests and mocked I/O."""

from __future__ import annotations

import asyncio
import errno
import json
import hashlib
import logging
import traceback
from threading import Event
from types import SimpleNamespace

import httpx
import pytest

from tldw_chatbook.LLM_Management import llamacpp_runtime_download as downloads
from tldw_chatbook.Model_Artifacts import fetch
from tldw_chatbook.Utils import egress

REPO = "https://api.github.com/repos/ggml-org/llama.cpp"
RELEASE = f"{REPO}/releases/42"
ASSET = f"{REPO}/releases/assets/17"
TAG = f"{REPO}/git/refs/tags/b500"
RELEASE_BY_TAG = f"{REPO}/releases/tags/b500"
CDN = "https://release-assets.githubusercontent.com"
SIGNED_ASSET = f"{CDN}/blob?signature=fixture-signed-url-secret"
BODY = b"the pinned release archive"


class BodyStream(httpx.AsyncByteStream):
    def __init__(self, *chunks):
        self.chunks = chunks

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk


@pytest.fixture
def github(monkeypatch):
    pin = SimpleNamespace(
        pin_id="b500-macos-arm64",
        tag="b500",
        commit="a" * 40,
        release_id=42,
        asset_id=17,
        asset_name="llama-b500-bin-macos-arm64.tar.gz",
        archive_size=len(BODY),
        archive_sha256=hashlib.sha256(BODY).hexdigest(),
        archive_url=ASSET,
    )
    release = {
        "url": RELEASE,
        "assets_url": f"{RELEASE}/assets",
        "id": 42,
        "tag_name": "b500",
        "draft": False,
        "prerelease": True,
        "target_commitish": "master",
        "assets": [
            {
                "url": ASSET,
                "id": 17,
                "name": "llama-b500-bin-macos-arm64.tar.gz",
                "state": "uploaded",
                "size": len(BODY),
                "digest": f"sha256:{pin.archive_sha256}",
            },
        ],
    }
    ref = {
        "ref": "refs/tags/b500",
        "url": TAG,
        "object": {
            "type": "commit",
            "sha": "a" * 40,
            "url": f"{REPO}/git/commits/{'a' * 40}",
        },
    }
    requests = []
    resolved = []
    dns = {
        "api.github.com": ["192.30.255.116"],
        "release-assets.githubusercontent.com": ["185.199.108.133"],
    }
    replies = {
        RELEASE_BY_TAG: lambda: httpx.Response(
            200, json=release, headers={"Set-Cookie": "metadata=private; Path=/"}
        ),
        TAG: lambda: httpx.Response(200, json=ref),
        ASSET: lambda: httpx.Response(200, stream=BodyStream(BODY)),
    }

    async def resolve(host):
        resolved.append(host)
        return dns[host]

    async def send(request):
        requests.append(request)
        reply = replies[str(request.url)]()
        if asyncio.iscoroutine(reply):
            return await reply
        return reply

    transport = httpx.MockTransport(send)

    async def mocked_io(_real_transport, request):
        return await transport.handle_async_request(request)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", mocked_io)
    monkeypatch.setattr(egress, "_config_enabled", lambda: True)
    monkeypatch.setattr(egress, "_config_allowed_hosts", frozenset)
    monkeypatch.setattr(egress, "_resolve_async", resolve)
    return SimpleNamespace(
        pin=pin,
        release=release,
        ref=ref,
        requests=requests,
        resolved=resolved,
        dns=dns,
        replies=replies,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("redirect_count", [0, 3])
async def test_pinned_release_transfer_stays_public_and_credential_free(
    github, monkeypatch, tmp_path, redirect_count
):
    monkeypatch.setenv("HTTPS_PROXY", "http://user:private@127.0.0.1:1")
    monkeypatch.setenv("SSL_CERT_FILE", str(tmp_path / "nonexistent-environment-ca"))
    hops = [f"{CDN}/first?sig=a", f"{CDN}/second?sig=b", SIGNED_ASSET]
    expected_urls = [RELEASE_BY_TAG, TAG, ASSET, *hops[:redirect_count]]
    if redirect_count:
        for source, next_url in zip([ASSET, *hops[:-1]], hops, strict=True):
            github.replies[source] = lambda url=next_url: httpx.Response(
                302, headers={"Location": url, "Set-Cookie": "hop=private; Path=/"}
            )
        github.replies[SIGNED_ASSET] = lambda: httpx.Response(
            200, stream=BodyStream(BODY[:10], BODY[10:])
        )
    progress = []
    destination = tmp_path / "archive"
    await downloads.download_pinned_release(
        github.pin, destination, Event(), progress.append
    )

    assert destination.read_bytes() == BODY
    assert sum(progress) == len(BODY)
    assert [str(req.url) for req in github.requests] == expected_urls
    assert github.resolved == [httpx.URL(url).host for url in expected_urls]
    for request in github.requests:
        assert not {
            "authorization",
            "proxy-authorization",
            "cookie",
            "range",
        }.intersection(request.headers)
        assert request.headers["accept-encoding"] == "identity"
        assert request.extensions["timeout"]["connect"] == 10
        assert request.extensions["timeout"]["read"] == 30
    assert github.requests[0].headers["accept"] == "application/vnd.github+json"
    assert github.requests[2].headers["accept"] == "application/octet-stream"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "location",
    [
        "http://release-assets.githubusercontent.com/asset",
        "https://release-assets.githubusercontent.com.evil.invalid/asset",
        "https://release-assets.githubusercontent.com:444/asset",
        "https://reader:token@release-assets.githubusercontent.com/asset",
        "https://@release-assets.githubusercontent.com/asset",
        f"{CDN}/asset#",
        f"{CDN}/asset#fragment",
        ASSET,
    ],
)
async def test_unsafe_later_hop_fails_before_resolution(github, tmp_path, location):
    github.replies[ASSET] = lambda: httpx.Response(
        302, headers={"Location": SIGNED_ASSET}
    )
    github.replies[SIGNED_ASSET] = lambda: httpx.Response(
        302, headers={"Location": location}
    )
    destination = tmp_path / "archive"

    with pytest.raises(downloads.RuntimeDownloadError):
        await downloads.download_pinned_release(
            github.pin, destination, Event(), lambda _: None
        )

    assert [str(req.url) for req in github.requests] == [
        RELEASE_BY_TAG,
        TAG,
        ASSET,
        SIGNED_ASSET,
    ]
    assert github.resolved == ["api.github.com"] * 3 + [
        "release-assets.githubusercontent.com"
    ]
    assert not destination.exists()


@pytest.mark.asyncio
async def test_fourth_redirect_is_never_contacted(github, tmp_path):
    urls = [ASSET, *(f"{CDN}/hop/{index}" for index in range(4))]
    for source, next_url in zip(urls[:-1], urls[1:], strict=True):
        github.replies[source] = lambda url=next_url: httpx.Response(
            302, headers={"Location": url}
        )

    with pytest.raises(downloads.RuntimeDownloadError):
        await downloads.download_pinned_release(
            github.pin, tmp_path / "archive", Event(), lambda _: None
        )

    assert [str(req.url) for req in github.requests] == [
        RELEASE_BY_TAG,
        TAG,
        *urls[:-1],
    ]
    assert (
        github.resolved
        == ["api.github.com"] * 3 + ["release-assets.githubusercontent.com"] * 3
    )


@pytest.mark.asyncio
async def test_private_cdn_resolution_is_blocked(github, tmp_path):
    github.dns["release-assets.githubusercontent.com"].append("127.0.0.1")
    github.replies[ASSET] = lambda: httpx.Response(
        302, headers={"Location": SIGNED_ASSET}
    )

    with pytest.raises(downloads.RuntimeDownloadError):
        await downloads.download_pinned_release(
            github.pin, tmp_path / "archive", Event(), lambda _: None
        )

    assert [str(req.url) for req in github.requests] == [RELEASE_BY_TAG, TAG, ASSET]
    assert github.resolved[-1] == "release-assets.githubusercontent.com"


@pytest.mark.asyncio
@pytest.mark.parametrize("route", [RELEASE_BY_TAG, TAG])
async def test_metadata_redirect_is_rejected(github, tmp_path, route):
    github.replies[route] = lambda: httpx.Response(
        302, headers={"Location": SIGNED_ASSET}
    )

    with pytest.raises(downloads.RuntimeDownloadError):
        await downloads.download_pinned_release(
            github.pin, tmp_path / "archive", Event(), lambda _: None
        )

    assert github.requests[-1].url == httpx.URL(route)
    assert all(request.url.host == "api.github.com" for request in github.requests)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "object_name,field,value",
    [
        ("release", "id", 86),
        ("release", "draft", True),
        ("release", "tag_name", "b501"),
        (
            "release",
            "url",
            "https://api.github.com/repos/example/llama.cpp/releases/42",
        ),
        ("asset", "id", 23),
        ("asset", "name", "some-other-archive.tar.gz"),
        ("asset", "url", f"{REPO}/releases/42/assets/17"),
        ("asset", "state", "starter"),
        ("asset", "size", len(BODY) + 1),
        ("asset", "digest", "sha256:" + "0" * 64),
        ("ref", "ref", "refs/tags/b501"),
        ("commit", "sha", "b" * 40),
    ],
)
async def test_pin_drift_is_rejected_before_asset_request(
    github, tmp_path, object_name, field, value
):
    data = {
        "release": github.release,
        "asset": github.release["assets"][0],
        "ref": github.ref,
        "commit": github.ref["object"],
    }[object_name]
    data[field] = value

    with pytest.raises(downloads.RuntimeDownloadError):
        await downloads.download_pinned_release(
            github.pin, tmp_path / "archive", Event(), lambda _: None
        )

    assert ASSET not in [str(req.url) for req in github.requests]


@pytest.mark.asyncio
async def test_annotated_tag_chain_resolves_to_pinned_commit(github, tmp_path):
    for sha in ["b" * 40, "c" * 40]:
        tag_url = f"{REPO}/git/tags/{sha}"
        value = {"sha": sha, "url": tag_url, "object": github.ref["object"]}
        github.replies[tag_url] = lambda payload=value: httpx.Response(
            200, json=payload
        )
        github.ref["object"] = {"type": "tag", "sha": sha, "url": tag_url}
    github.release["assets"][0].pop("digest")

    await downloads.download_pinned_release(
        github.pin, tmp_path / "archive", Event(), lambda _: None
    )

    assert [str(req.url) for req in github.requests] == [
        RELEASE_BY_TAG,
        TAG,
        f"{REPO}/git/tags/{'c' * 40}",
        f"{REPO}/git/tags/{'b' * 40}",
        ASSET,
    ]


@pytest.mark.asyncio
async def test_cyclic_annotated_tag_can_never_reach_asset(github, tmp_path):
    sha = "b" * 40
    url = f"{REPO}/git/tags/{sha}"
    tag_object = {"type": "tag", "sha": sha, "url": url}
    github.ref["object"] = tag_object
    github.replies[url] = lambda: httpx.Response(
        200, json={"sha": sha, "url": url, "object": tag_object}
    )

    with pytest.raises(downloads.RuntimeDownloadError):
        await downloads.download_pinned_release(
            github.pin, tmp_path / "archive", Event(), lambda _: None
        )

    assert [str(req.url) for req in github.requests] == [RELEASE_BY_TAG, TAG, url]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status,headers,chunks",
    [
        (206, {}, [BODY]),
        (300, {}, [BODY]),
        (200, {"Content-Encoding": "gzip"}, [BODY]),
        (200, {"Content-Length": str(len(BODY) + 1)}, [BODY]),
        (200, {}, [BODY, b"extra"]),
        (200, {}, [BODY[:-1]]),
    ],
)
async def test_partial_encoded_or_wrong_size_asset_is_rejected(
    github, tmp_path, status, headers, chunks
):
    github.replies[ASSET] = lambda: httpx.Response(
        status, headers=headers, stream=BodyStream(*chunks)
    )
    destination = tmp_path / "archive"

    with pytest.raises(downloads.RuntimeDownloadError):
        await downloads.download_pinned_release(
            github.pin, destination, Event(), lambda _: None
        )

    if destination.exists():
        assert destination.stat().st_size < len(BODY)


@pytest.mark.asyncio
async def test_metadata_stream_has_a_hard_byte_bound(github, monkeypatch, tmp_path):
    monkeypatch.setattr(downloads, "_MAX_METADATA_BYTES", 64)
    github.replies[RELEASE_BY_TAG] = lambda: httpx.Response(
        200, stream=BodyStream(b'{"ignore":"', b"a" * 100, b'"}')
    )

    with pytest.raises(downloads.RuntimeDownloadError, match="metadata"):
        await downloads.download_pinned_release(
            github.pin, tmp_path / "archive", Event(), lambda _: None
        )

    assert [str(req.url) for req in github.requests] == [RELEASE_BY_TAG]


@pytest.mark.asyncio
async def test_ambiguous_json_fields_do_not_hide_pin_drift(github, tmp_path):
    release = json.dumps(github.release)
    release = release.replace('"draft": false', '"draft": true, "draft": false')
    github.replies[RELEASE_BY_TAG] = lambda: httpx.Response(
        200, content=release.encode("utf-8")
    )

    with pytest.raises(downloads.RuntimeDownloadError, match="malformed"):
        await downloads.download_pinned_release(
            github.pin, tmp_path / "archive", Event(), lambda _: None
        )

    assert [str(req.url) for req in github.requests] == [RELEASE_BY_TAG]


@pytest.mark.asyncio
async def test_disk_full_error_keeps_the_private_path_out_of_diagnostics(
    github, monkeypatch, tmp_path
):
    destination = tmp_path / "private-staged-archive"

    def disk_full(path, _mode):
        raise OSError(errno.ENOSPC, "No space left on device", path)

    monkeypatch.setattr(fetch, "open", disk_full, raising=False)
    with pytest.raises(downloads.RuntimeDownloadError, match="disk space") as error:
        await downloads.download_pinned_release(
            github.pin, destination, Event(), lambda _: None
        )

    assert str(destination) not in str(error.value)
    assert error.value.__context__ is None
    assert not destination.exists()


@pytest.mark.asyncio
async def test_cancel_interrupts_stalled_asset_read_and_closes_body(github, tmp_path):
    reading = asyncio.Event()
    closed = asyncio.Event()
    cancel = Event()

    class StalledBody(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"part"
            reading.set()
            await asyncio.Future()

        async def aclose(self):
            closed.set()

    github.replies[ASSET] = lambda: httpx.Response(200, stream=StalledBody())
    task = asyncio.create_task(
        downloads.download_pinned_release(
            github.pin, tmp_path / "archive", cancel, lambda _: None
        )
    )
    await asyncio.wait_for(reading.wait(), timeout=3)
    cancel.set()
    with pytest.raises(downloads.RuntimeDownloadCancelled):
        await asyncio.wait_for(task, timeout=3)

    assert closed.is_set()


@pytest.mark.asyncio
async def test_overall_deadline_interrupts_pending_request(
    github, monkeypatch, tmp_path
):
    monkeypatch.setattr(downloads, "_OVERALL_TIMEOUT", 0.05)
    cancelled_request = asyncio.Event()

    async def stall():
        try:
            await asyncio.Future()
        finally:
            cancelled_request.set()

    github.replies[ASSET] = stall
    with pytest.raises(downloads.RuntimeDownloadError, match="timed out"):
        await asyncio.wait_for(
            downloads.download_pinned_release(
                github.pin, tmp_path / "archive", Event(), lambda _: None
            ),
            timeout=3,
        )

    assert cancelled_request.is_set()


@pytest.mark.asyncio
async def test_signed_location_never_reaches_debug_logs_or_error_context(
    github, caplog, tmp_path
):
    caplog.set_level(logging.DEBUG, logger="httpx")
    caplog.set_level(logging.DEBUG, logger="httpcore.http11")
    github.replies[ASSET] = lambda: httpx.Response(
        302, headers={"Location": SIGNED_ASSET}
    )

    async def fail():
        logging.getLogger("httpcore.http11").debug("Redirect to %s", SIGNED_ASSET)
        raise httpx.ReadError(f"Failed for {SIGNED_ASSET}")

    github.replies[SIGNED_ASSET] = fail
    with pytest.raises(downloads.RuntimeDownloadError) as error:
        await downloads.download_pinned_release(
            github.pin, tmp_path / "archive", Event(), lambda _: None
        )

    assert "fixture-signed-url-secret" not in caplog.text
    assert "fixture-signed-url-secret" not in "".join(
        traceback.format_exception(error.value)
    )
    assert error.value.__context__ is None
    logging.getLogger("httpcore.http11").debug("ordinary transport diagnostic")
    assert "ordinary transport diagnostic" in caplog.text
