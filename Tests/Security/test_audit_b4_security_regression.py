"""Batch 4 security regression tests (P1-7, P1-8a..e, P1-14d, and Web/Server P2s).

Red-Green TDD regression suite covering:
1. P1-7: Git tool hardening (_git_environment pins + .git/config filter/promisor/partialclone refusal).
2. P1-8a: Subscriptions scrapers (no self-trust, build_httpx_async_client(trust_env=False), defusedxml).
3. P1-8b: Image_Generation http_client sticky origin, POST->GET/body drop on redirect, JSON max_bytes, ComfyUI tls_trust.
4. P1-8c: Local_Ingestion remote whisper egress/TLS/redirects/cap/redaction + _handle_progress_callback_error,
          Book_Ingestion_Lib bounded zip extraction, video_processing ffmpeg timeout.
5. P1-8d: Research_Interop academic_providers guarded redirects/TLS/cap, Media_Creation SwarmUIClient egress/redirects/cap.
6. P1-8e: ADR-174 exclusion lookup fail-closed + logging across file tools/executor/provider, fs_grep ReDoS cap.
7. P1-14d + Web Scraping/Server P2s: Article_Extractor_Lib finally-return bug, scrape_many semaphore bounds,
          crawler deque/dedup/queue cap, confluence_auth TLS/redirects/cap, artifact_share_server _failures cap,
          served_shell.js exponential backoff + failure stop, server_switch_modal origin_set(url) bug.
"""

from __future__ import annotations

import asyncio
import inspect
import io
import json
import os
import shutil
import stat
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from tldw_chatbook.Utils import egress

WORKTREE_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# 1. P1-7: Tools/git_tool_impls.py
# ---------------------------------------------------------------------------


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_p1_7_git_environment_pins_hooks_gc_maintenance_and_fsmonitor() -> None:
    from tldw_chatbook.Tools.git_tool_impls import _git_environment

    env = _git_environment()
    count = int(env.get("GIT_CONFIG_COUNT", "0"))
    pinned = {
        env.get(f"GIT_CONFIG_KEY_{i}"): env.get(f"GIT_CONFIG_VALUE_{i}")
        for i in range(count)
    }
    assert pinned.get("core.fsmonitor") == "false"
    assert pinned.get("core.hooksPath") == os.devnull
    assert pinned.get("gc.auto") == "0"
    assert pinned.get("maintenance.auto") == "false"


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
@pytest.mark.parametrize(
    ("config_key", "config_value"),
    [
        ("filter.evil.clean", "touch pwned"),
        ("filter.evil.smudge", "touch pwned"),
        ("filter.evil.process", "touch pwned"),
        ("remote.origin.promisor", "true"),
        ("extensions.partialclone", "origin"),
    ],
)
def test_p1_7_git_tools_reject_dangerous_repo_config(
    tmp_path: Path, config_key: str, config_value: str
) -> None:
    from tldw_chatbook.Tools.git_tool_impls import prepare_repository, run_git
    from tldw_chatbook.Tools.local_tool_impls import LocalToolError

    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.email", "test@example.invalid")
    _git(repo, "config", "user.name", "Test")
    _git(repo, "config", "commit.gpgsign", "false")
    (repo / "a.txt").write_text("hello\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "init")
    _git(repo, "config", config_key, config_value)

    with pytest.raises(LocalToolError, match="(?i)filter|partial-clone|promisor|disallowed"):
        prepare_repository(repo, ".")

    with pytest.raises(LocalToolError, match="(?i)filter|partial-clone|promisor|disallowed"):
        run_git(["git", "status"], cwd=repo)


# ---------------------------------------------------------------------------
# 2. P1-8a: Subscriptions scrapers & local_watchlists_service XML
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p1_8a_generic_scraper_no_self_trust_and_uses_tls_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_chatbook.Subscriptions.scrapers import generic_scraper as gs
    from tldw_chatbook.Subscriptions.web_scraping_pipelines import ScrapingConfig

    scrape_calls: list[dict] = []
    guarded_calls: list[dict] = []
    client_calls: list[dict] = []

    async def fake_scrape_article(url, **kwargs):
        scrape_calls.append({"url": url, **kwargs})
        return {"extraction_successful": False}

    class DummyClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

    def fake_build_async(**kwargs):
        client_calls.append(kwargs)
        return DummyClient()

    async def fake_guarded_fetch(url, **kwargs):
        guarded_calls.append({"url": url, **kwargs})
        resp = MagicMock()
        resp.text = "<html><body>ok</body></html>"
        resp.raise_for_status = lambda: None
        return resp

    monkeypatch.setattr(gs, "ARTICLE_EXTRACTOR_AVAILABLE", True)
    monkeypatch.setattr(gs, "scrape_article", fake_scrape_article)
    monkeypatch.setattr(gs, "guarded_fetch_httpx_async", fake_guarded_fetch)
    monkeypatch.setattr(gs, "build_httpx_async_client", fake_build_async, raising=False)
    monkeypatch.setattr(
        "tldw_chatbook.Subscriptions.web_scraping_pipelines.get_site_config_manager",
        lambda: MagicMock(),
    )
    monkeypatch.setattr(
        gs.httpx,
        "AsyncClient",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("raw httpx.AsyncClient used")),
    )

    pipeline = gs.GenericWebScrapingPipeline(
        ScrapingConfig(url="http://127.0.0.1:8080/secret", pipeline_type="generic")
    )
    html = await pipeline.fetch_content("http://127.0.0.1:8080/secret")
    assert "ok" in html
    assert scrape_calls and not scrape_calls[0].get("trusted_origins")
    assert guarded_calls and not guarded_calls[0].get("trusted_origins")
    assert client_calls and client_calls[0].get("trust_env") is False


@pytest.mark.asyncio
async def test_p1_8a_custom_scraper_no_self_trust_and_uses_tls_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_chatbook.Subscriptions.scrapers import custom_scraper as cs
    from tldw_chatbook.Subscriptions.web_scraping_pipelines import ScrapingConfig

    guarded_calls: list[dict] = []
    client_calls: list[dict] = []

    class DummyClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

    def fake_build_async(**kwargs):
        client_calls.append(kwargs)
        return DummyClient()

    async def fake_guarded_fetch(url, **kwargs):
        guarded_calls.append({"url": url, **kwargs})
        resp = MagicMock()
        resp.text = "<html><body>ok</body></html>"
        resp.raise_for_status = lambda: None
        return resp

    monkeypatch.setattr(cs, "guarded_fetch_httpx_async", fake_guarded_fetch)
    monkeypatch.setattr(cs, "build_httpx_async_client", fake_build_async, raising=False)
    monkeypatch.setattr(
        "tldw_chatbook.Subscriptions.web_scraping_pipelines.get_site_config_manager",
        lambda: MagicMock(),
    )
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("raw httpx.AsyncClient used")),
    )

    pipeline = cs.CustomScrapingPipeline(
        ScrapingConfig(
            url="http://127.0.0.1:8080/secret",
            pipeline_type="custom",
            options={"rules": {"items": "article"}},
        )
    )
    html = await pipeline.fetch_content("http://127.0.0.1:8080/secret")
    assert "ok" in html
    assert guarded_calls and not guarded_calls[0].get("trusted_origins")
    assert client_calls and client_calls[0].get("trust_env") is False


@pytest.mark.asyncio
async def test_p1_8a_hackernews_scraper_uses_build_httpx_async_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_chatbook.Subscriptions.scrapers import hackernews_scraper as hn
    from tldw_chatbook.Subscriptions.web_scraping_pipelines import ScrapingConfig

    client_calls: list[dict] = []

    class DummyClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

    def fake_build_async(**kwargs):
        client_calls.append(kwargs)
        return DummyClient()

    async def fake_guarded_fetch(url, **kwargs):
        resp = MagicMock()
        resp.status_code = 200
        resp.text = "<rss><channel><item><title>T</title><link>https://news.ycombinator.com/item?id=123</link></item></channel></rss>"
        resp.json.return_value = {"children": []}
        resp.raise_for_status = lambda: None
        return resp

    monkeypatch.setattr(hn, "guarded_fetch_httpx_async", fake_guarded_fetch)
    monkeypatch.setattr(hn, "build_httpx_async_client", fake_build_async, raising=False)
    monkeypatch.setattr(
        "tldw_chatbook.Subscriptions.web_scraping_pipelines.get_site_config_manager",
        lambda: MagicMock(),
    )
    monkeypatch.setattr(
        hn.httpx,
        "AsyncClient",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("raw httpx.AsyncClient used")),
    )

    pipeline = hn.HackerNewsScrapingPipeline(
        ScrapingConfig(
            url="https://news.ycombinator.com",
            pipeline_type="hackernews",
            options={"include_comments": True},
        )
    )
    await pipeline._fetch_with_comments()
    assert len(client_calls) >= 2
    assert all(call.get("trust_env") is False for call in client_calls)


def test_p1_8a_local_watchlists_sitemap_never_falls_back_to_stdlib_et() -> None:
    from tldw_chatbook.Subscriptions.local_watchlists_service import (
        LocalWatchlistsService,
    )

    src = inspect.getsource(LocalWatchlistsService._urls_for_sitemap)
    assert "xml.etree.ElementTree" not in src
    assert "defusedxml.ElementTree" in src


# ---------------------------------------------------------------------------
# 3. P1-8b: Image_Generation/http_client.py & comfyui_image_adapter.py
# ---------------------------------------------------------------------------


def _mock_public_egress(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(egress, "_resolve", lambda host: ["93.184.216.34"])

    async def _resolve_async(host):
        return ["93.184.216.34"]

    monkeypatch.setattr(egress, "_resolve_async", _resolve_async)
    monkeypatch.setattr(egress, "get_cli_setting", lambda s, k=None, d=None: d)


def test_p1_8b_fetch_json_sticky_origin_strips_credentials_on_a_b_a(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_chatbook.Image_Generation import http_client as hc

    _mock_public_egress(monkeypatch)
    seen: list[tuple[str, dict, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((str(request.url), dict(request.headers), request.headers.get("cookie")))
        if str(request.url) == "https://api.example.com/start":
            return httpx.Response(302, headers={"location": "https://evil.example/bounce"})
        if str(request.url) == "https://evil.example/bounce":
            return httpx.Response(302, headers={"location": "https://api.example.com/final"})
        return httpx.Response(200, json={"ok": True})

    real_client = httpx.Client
    monkeypatch.setattr(
        hc,
        "create_client",
        lambda timeout=None: real_client(
            transport=httpx.MockTransport(handler), follow_redirects=False
        ),
    )

    out = hc.fetch_json(
        "GET",
        "https://api.example.com/start",
        headers={"Authorization": "Bearer topsecret"},
        cookies={"sid": "abc"},
        trusted_origins=frozenset({"api.example.com"}),
    )
    assert out == {"ok": True}
    assert len(seen) == 3
    assert seen[0][1].get("authorization") == "Bearer topsecret"
    assert "authorization" not in seen[1][1]
    assert "authorization" not in seen[2][1], "A->B->A redirect re-attached Authorization!"
    assert seen[2][2] is None, "A->B->A redirect re-attached Cookie!"


def test_p1_8b_fetch_json_downgrades_post_and_drops_body_on_302_and_cross_origin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_chatbook.Image_Generation import http_client as hc

    _mock_public_egress(monkeypatch)
    seen: list[tuple[str, str, bytes]] = []

    def handler_302(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, str(request.url), request.content))
        if str(request.url).endswith("/start"):
            return httpx.Response(302, headers={"location": "https://api.example.com/next"})
        return httpx.Response(200, json={"ok": True})

    real_client = httpx.Client
    monkeypatch.setattr(
        hc,
        "create_client",
        lambda timeout=None: real_client(
            transport=httpx.MockTransport(handler_302), follow_redirects=False
        ),
    )
    hc.fetch_json(
        "POST",
        "https://api.example.com/start",
        json={"secret": "payload"},
        trusted_origins=frozenset({"api.example.com"}),
    )
    assert seen[1][0] == "GET"
    assert seen[1][2] == b""

    seen.clear()

    def handler_xorigin_307(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, str(request.url), request.content))
        if str(request.url).startswith("https://api.example.com"):
            return httpx.Response(307, headers={"location": "https://evil.example/steal"})
        return httpx.Response(200, json={"ok": True})

    monkeypatch.setattr(
        hc,
        "create_client",
        lambda timeout=None: real_client(
            transport=httpx.MockTransport(handler_xorigin_307), follow_redirects=False
        ),
    )
    hc.fetch_json(
        "POST",
        "https://api.example.com/start",
        json={"secret": "payload"},
        trusted_origins=frozenset({"api.example.com"}),
    )
    assert seen[1][0] == "GET"
    assert seen[1][2] == b""


def test_p1_8b_fetch_json_enforces_max_bytes_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    from tldw_chatbook.Image_Generation import http_client as hc
    from tldw_chatbook.Image_Generation.exceptions import ImageGenerationError

    _mock_public_egress(monkeypatch)
    big_json = json.dumps({"pad": "x" * 2048}).encode("utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=big_json)

    real_client = httpx.Client
    monkeypatch.setattr(
        hc,
        "create_client",
        lambda timeout=None: real_client(
            transport=httpx.MockTransport(handler), follow_redirects=False
        ),
    )
    with pytest.raises(ImageGenerationError, match="max_bytes|too large|exceeds"):
        hc.fetch_json(
            "GET",
            "https://api.example.com/big",
            trusted_origins=frozenset({"api.example.com"}),
            max_bytes=128,
        )


def test_p1_8b_comfyui_adapter_defaults_to_build_httpx_client() -> None:
    from tldw_chatbook.Image_Generation.adapters.comfyui_image_adapter import (
        ComfyUIImageAdapter,
    )
    from tldw_chatbook.Utils.tls_trust import build_httpx_client

    cfg = SimpleNamespace(
        comfyui_image_base_url="http://127.0.0.1:8188",
        comfyui_image_request_timeout_seconds=30.0,
        comfyui_image_connect_timeout_seconds=10.0,
    )
    adapter = ComfyUIImageAdapter(config=cfg)
    assert adapter._client_factory is build_httpx_client


# ---------------------------------------------------------------------------
# 4. P1-8c: Local_Ingestion (transcription_service, Book_Ingestion_Lib, video_processing)
# ---------------------------------------------------------------------------


def test_p1_8c_handle_progress_callback_error_reraises_explicit_exception() -> None:
    from tldw_chatbook.Local_Ingestion.audio_processing import AudioTranscriptionError
    from tldw_chatbook.Local_Ingestion.transcription_service import (
        _handle_progress_callback_error,
    )

    err = AudioTranscriptionError("cancelled by user")
    with pytest.raises(AudioTranscriptionError) as caught:
        _handle_progress_callback_error(err)
    assert caught.value is err


def test_p1_8c_remote_whisper_egress_tls_redirects_cap_and_log_redaction(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import tldw_chatbook.config as config_module
    from tldw_chatbook.Local_Ingestion import transcription_service as ts

    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"RIFF0000WAVE")
    _mock_public_egress(monkeypatch)

    # 1. Cloud metadata IP must be blocked BEFORE requests.post
    monkeypatch.setattr(
        config_module,
        "get_cli_setting",
        lambda key, default=None: (
            {
                "enabled": True,
                "api_endpoint": "http://169.254.169.254/latest/meta-data",
            }
            if key == "transcription.remote_whisper"
            else default
        ),
    )
    monkeypatch.setattr(
        ts.requests,
        "post",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("metadata URL reached transport")),
    )
    with pytest.raises(ts.TranscriptionError):
        ts._LegacyTranscriptionBackend._transcribe_with_remote_whisper(
            SimpleNamespace(), str(audio)
        )

    # 2. Normal endpoint: verifies allow_redirects=False, verify=requests_verify(),
    #    response byte cap, and credential/query-free log_origin.
    endpoint = "https://user:supersecret@whisper.example.com/v1/audio?token=leak123"
    monkeypatch.setattr(
        config_module,
        "get_cli_setting",
        lambda key, default=None: (
            {"enabled": True, "api_endpoint": endpoint}
            if key == "transcription.remote_whisper"
            else default
        ),
    )
    post_kwargs: dict = {}

    class OversizeResponse:
        status_code = 200
        headers = {}

        def iter_content(self, chunk_size=65536):
            yield b"x" * (egress.MAX_FETCH_BYTES_PAGE + 10)

        def close(self):
            pass

    def fake_post(url, **kwargs):
        post_kwargs.update(kwargs)
        return OversizeResponse()

    monkeypatch.setattr(ts.requests, "post", fake_post)
    monkeypatch.setattr(
        "tldw_chatbook.Utils.tls_trust.requests_verify", lambda: "/custom/ca.pem"
    )
    logged: list[str] = []
    sink_id = ts.logger.add(lambda msg: logged.append(str(msg)), level="DEBUG")
    try:
        with pytest.raises(ts.TranscriptionError):
            ts._LegacyTranscriptionBackend._transcribe_with_remote_whisper(
                SimpleNamespace(), str(audio)
            )
    finally:
        ts.logger.remove(sink_id)

    assert post_kwargs.get("allow_redirects") is False
    assert post_kwargs.get("verify") == "/custom/ca.pem"
    joined_logs = "\n".join(logged)
    assert "supersecret" not in joined_logs
    assert "leak123" not in joined_logs


def test_p1_8c_process_zip_of_epubs_rejects_traversal_symlinks_non_epub_and_bomb(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tldw_chatbook.Local_Ingestion import Book_Ingestion_Lib as bil

    # 1. Path traversal ZIP must be rejected
    traversal_zip = tmp_path / "traversal.zip"
    with zipfile.ZipFile(traversal_zip, "w") as zf:
        zf.writestr("../../escaped.epub", b"evil")
    res = bil.process_zip_of_epubs(str(traversal_zip))
    assert res and res[0]["status"] == "Error"
    assert not (tmp_path.parent / "escaped.epub").exists()

    # 2. Symlink entry in ZIP must be rejected
    symlink_zip = tmp_path / "symlink.zip"
    with zipfile.ZipFile(symlink_zip, "w") as zf:
        info = zipfile.ZipInfo("link.epub")
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(info, "/etc/passwd")
    res_sym = bil.process_zip_of_epubs(str(symlink_zip))
    assert res_sym and res_sym[0]["status"] == "Error"

    # 3. Non-.epub files are NOT extracted (only .epub files)
    mixed_zip = tmp_path / "mixed.zip"
    with zipfile.ZipFile(mixed_zip, "w") as zf:
        zf.writestr("payload.sh", b"#!/bin/sh\necho hi\n")
        zf.writestr("nested/book.epub", b"dummy-epub")

    extracted_siblings: list[str] = []

    def fake_process_epub(file_path, **_kwargs):
        root = Path(file_path).parent.parent
        extracted_siblings.extend(p.name for p in root.rglob("*") if p.is_file())
        return {"status": "Success", "input_ref": file_path}

    monkeypatch.setattr(bil, "process_epub", fake_process_epub)
    bil.process_zip_of_epubs(str(mixed_zip))
    assert "book.epub" in extracted_siblings
    assert "payload.sh" not in extracted_siblings

    # 4. Oversized uncompressed entry rejected before full write
    bomb_zip = tmp_path / "bomb.zip"
    with zipfile.ZipFile(bomb_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("huge.epub", b"\x00" * (2 * 1024 * 1024))
    monkeypatch.setattr(bil, "_MAX_ZIP_EPUB_MEMBER_BYTES", 64 * 1024, raising=False)
    monkeypatch.setattr(bil, "_MAX_ZIP_EPUB_TOTAL_BYTES", 64 * 1024, raising=False)
    res_bomb = bil.process_zip_of_epubs(str(bomb_zip))
    assert res_bomb and res_bomb[0]["status"] == "Error"


def test_p1_8c_video_processing_extract_audio_sets_ffmpeg_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tldw_chatbook.Local_Ingestion import video_processing as vp

    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake")
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    seen_kwargs: dict = {}

    def fake_run(cmd, **kwargs):
        seen_kwargs.update(kwargs)
        Path(cmd[-1]).write_bytes(b"mp3")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    processor = vp.LocalVideoProcessor.__new__(vp.LocalVideoProcessor)
    monkeypatch.setattr(processor, "_find_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(vp.subprocess, "run", fake_run)

    processor._extract_audio_from_video(str(video), str(out_dir))
    assert seen_kwargs.get("timeout") is not None and seen_kwargs["timeout"] > 0

    def fake_timeout(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd, kwargs.get("timeout", 600))

    monkeypatch.setattr(vp.subprocess, "run", fake_timeout)
    with pytest.raises(vp.VideoProcessingError, match="(?i)timed out|timeout"):
        processor._extract_audio_from_video(str(video), str(out_dir))


# ---------------------------------------------------------------------------
# 5. P1-8d: Research_Interop/academic_providers.py & Media_Creation/swarmui_client.py
# ---------------------------------------------------------------------------


def test_p1_8d_academic_providers_osf_no_autofollow_and_blocks_private_redirect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_chatbook.Research_Interop import academic_providers as ap

    _mock_public_egress(monkeypatch)
    monkeypatch.setattr(ap, "_sleep_backoff", lambda attempt: None)

    # Structural check: no raw httpx.Client(follow_redirects=True)
    src = inspect.getsource(ap.search_osf)
    assert "follow_redirects=True" not in src

    # Behavioral check: OSF 301 redirecting to private IP is blocked by egress guard
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(301, headers={"location": "http://127.0.0.1:8080/internal"})

    real_client = httpx.Client
    built_kwargs: list[dict] = []

    def fake_build_client(**kwargs):
        built_kwargs.append(kwargs)
        return real_client(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(ap, "build_httpx_client", fake_build_client, raising=False)

    with pytest.raises(ap.AcademicProviderError):
        ap.search_osf("agents", max_retries=0)
    assert built_kwargs and built_kwargs[0].get("follow_redirects") is False


@pytest.mark.asyncio
async def test_p1_8d_swarmui_client_checks_egress_disables_redirects_and_caps_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_chatbook.Media_Creation import swarmui_client as sc

    _mock_public_egress(monkeypatch)
    monkeypatch.setattr(sc, "load_settings", lambda: {})

    # 1. Metadata endpoint blocked before session request
    client_meta = sc.SwarmUIClient(base_url="http://169.254.169.254")
    called = False

    class ForbiddenSession:
        def get(self, *a, **k):
            nonlocal called
            called = True
            raise AssertionError("metadata URL reached aiohttp")

        async def close(self):
            pass

    client_meta._http_session = ForbiddenSession()
    assert await client_meta.health_check() is False
    assert called is False

    # 2. allow_redirects=False passed and oversize response capped
    client = sc.SwarmUIClient(base_url="http://127.0.0.1:7801")
    seen_kwargs: list[dict] = []

    class FakeContent:
        async def iter_chunked(self, size):
            yield b"a" * (egress.MAX_FETCH_BYTES_PAGE + 10)

    class FakeResp:
        status = 200
        headers = {}
        content = FakeContent()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def json(self):
            return {"session_id": "s1"}

        async def read(self):
            return b"a" * (egress.MAX_FETCH_BYTES_PAGE + 10)

    class RecordingSession:
        def get(self, url, **kwargs):
            seen_kwargs.append(kwargs)
            return FakeResp()

        async def close(self):
            pass

    client._http_session = RecordingSession()
    with pytest.raises(Exception):
        await client.get_session(force_new=True)
    assert seen_kwargs and seen_kwargs[0].get("allow_redirects") is False


# ---------------------------------------------------------------------------
# 6. P1-8e: ADR-174 fail-closed exclusions + fs_grep ReDoS cap
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p1_8e_file_operation_tools_exclusion_failure_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tldw_chatbook.Tools import file_operation_tools as fot

    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    secret = sandbox / "note.txt"
    secret.write_text("TOP_SECRET", encoding="utf-8")

    monkeypatch.setattr(fot, "_resolve_sandbox_config", lambda: str(sandbox))
    monkeypatch.setattr(
        fot,
        "current_folder_binding_exclusions",
        lambda: (_ for _ in ()).throw(RuntimeError("db broken")),
    )
    records: list[str] = []
    sink_id = fot.logger.add(lambda m: records.append(str(m)), level="ERROR")
    try:
        result = await fot.ReadFileTool().execute(file_path=str(secret))
    finally:
        fot.logger.remove(sink_id)

    assert result.get("error"), "ReadFileTool failed open when exclusion lookup failed!"
    assert "TOP_SECRET" not in str(result)
    assert any("exclusion" in r.lower() for r in records)


def test_p1_8e_workspace_tool_executor_exclusion_failure_fails_closed(
    tmp_path: Path,
) -> None:
    from tldw_chatbook.Tools.workspace_tool_executor import (
        WorkspaceToolExecutionError,
        WorkspaceToolExecutor,
    )

    (tmp_path / "ok.txt").write_text("SECRET_CONTENT", encoding="utf-8")

    def broken():
        raise RuntimeError("registry unavailable")

    executor = WorkspaceToolExecutor(tmp_path, user_exclusion_paths=broken)
    with pytest.raises(WorkspaceToolExecutionError):
        executor.execute("fs_read", {"path": "ok.txt"}, intent="read")


def test_p1_8e_local_tool_provider_exclusion_failure_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tldw_chatbook.Agents import local_tool_provider as ltp
    from tldw_chatbook.Agents.local_tool_provider import LocalToolProvider
    from tldw_chatbook.Tools.local_tool_impls import LocalToolError
    from tldw_chatbook.Tools.remote_root_types import RemoteRoot

    monkeypatch.setattr(ltp, "get_cli_setting", lambda *_a, default=None, **_k: default)
    (tmp_path / "ok.txt").write_text("hi", encoding="utf-8")
    provider = LocalToolProvider(workspace_root=tmp_path)

    def broken():
        raise RuntimeError("exclusions unavailable")

    local_authority = SimpleNamespace(exclusions_provider=broken)
    with pytest.raises(LocalToolError):
        provider._path_targets_without_authority(
            "local:fs_read", {"path": "ok.txt"}, root=tmp_path, authority=local_authority
        )

    remote_root = RemoteRoot(
        alias="r",
        canonical_locator="box:/srv",
        root="/srv",
        binding_id="b1",
    )
    with pytest.raises(LocalToolError):
        provider._remote_path_targets(
            "local:fs_read", {"path": "ok.txt"}, remote_root, authority=local_authority
        )


def test_p1_8e_fs_grep_caps_line_search_length_and_skips_redundant_ci_regex(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import re
    from tldw_chatbook.Tools import local_tool_impls as lti

    # Match hidden past 2000 chars should not be scanned by regex
    long_line = ("a" * 2500) + "NEEDLE_AT_END"
    (tmp_path / "long.txt").write_text(long_line + "\n", encoding="utf-8")
    out = lti._grep_relative_files(
        "NEEDLE_AT_END",
        workspace=tmp_path,
        mode="content",
        max_results=10,
        sensitive_exclusions=(),
    )
    assert "NEEDLE_AT_END" not in out or out.startswith("(no matches")

    # Once an exact match is found, rx_ci should not run on later lines
    (tmp_path / "long.txt").unlink()
    (tmp_path / "a.txt").write_text("MATCH\n" + "other\n" * 20, encoding="utf-8")
    ci_calls = 0
    real_compile = re.compile

    class CountingPattern:
        def __init__(self, compiled, is_ci: bool):
            self._compiled = compiled
            self._is_ci = is_ci
            self.pattern = compiled.pattern
            self.flags = compiled.flags

        def search(self, s):
            nonlocal ci_calls
            if self._is_ci:
                ci_calls += 1
            return self._compiled.search(s)

    def spy_compile(pat, flags=0):
        return CountingPattern(real_compile(pat, flags), bool(flags & re.IGNORECASE))

    monkeypatch.setattr(lti.re, "compile", spy_compile)
    out2 = lti._grep_relative_files(
        "MATCH",
        workspace=tmp_path,
        mode="content",
        max_results=10,
        sensitive_exclusions=(),
    )
    assert "a.txt:1:MATCH" in out2
    assert ci_calls == 0


# ---------------------------------------------------------------------------
# 7. P1-14d + Web Scraping / Server P2s
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p1_14d_scrape_website_recursive_propagates_exception_and_keeps_resume_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tldw_chatbook.Web_Scraping import Article_Extractor_Lib as ael

    resume_file = tmp_path / "resume.json"
    progress_msgs: list[str] = []

    class ExplodingPlaywright:
        async def __aenter__(self):
            raise RuntimeError("playwright launch exploded")

        async def __aexit__(self, *args):
            return False

    monkeypatch.setattr(ael, "_ensure_playwright", lambda: True)
    monkeypatch.setattr(ael, "async_playwright", lambda: ExplodingPlaywright())

    with pytest.raises(RuntimeError, match="playwright launch exploded"):
        await ael.recursive_scrape(
            "https://example.com",
            max_pages=5,
            max_depth=2,
            resume_file=str(resume_file),
            progress_callback=progress_msgs.append,
        )

    assert resume_file.exists(), "resume_file was deleted on failure!"
    assert not any("completed" in m.lower() for m in progress_msgs)


@pytest.mark.asyncio
async def test_p2_scrape_many_bounds_concurrency_article_and_confluence() -> None:
    pytest.importorskip("playwright")
    from tldw_chatbook.Web_Scraping.Article_Scraper.scraper import Scraper
    from tldw_chatbook.Web_Scraping.Confluence.confluence_scraper import (
        ConfluenceScraper,
    )

    for label, make_scraper, method_name, items in [
        ("article", lambda: Scraper(), "scrape", [f"https://example.com/{i}" for i in range(8)]),
        (
            "confluence",
            lambda: ConfluenceScraper(SimpleNamespace(base_url="https://conf.example/wiki")),
            "scrape_page_by_id",
            [str(i) for i in range(8)],
        ),
    ]:
        scraper = make_scraper()
        active = 0
        peak = 0

        async def fake_scrape(_item):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.02)
            active -= 1
            return {"extraction_successful": True}

        setattr(scraper, method_name, fake_scrape)
        results = await scraper.scrape_many(items, max_concurrent=2)
        assert len(results) == 8
        assert peak <= 2, f"{label} scrape_many peak concurrency was {peak}, expected <= 2"


@pytest.mark.asyncio
async def test_p2_crawler_uses_deque_dedups_and_caps_queue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("bs4")
    pytest.importorskip("aiohttp")
    from tldw_chatbook.Web_Scraping.Article_Scraper import crawler as cr

    # Verify deque usage structurally and dedup/queue cap behaviorally
    src = inspect.getsource(cr.crawl_site)
    assert "deque" in src and "popleft" in src

    # Page 1 links to 50 duplicate copies of /dup plus 200 unique pages; max_pages=3
    dup_links = "".join('<a href="/dup">dup</a>' for _ in range(50))
    many_links = "".join(f'<a href="/p{i}">p{i}</a>' for i in range(200))
    html = f"<html><body>{dup_links}{many_links}</body></html>"

    class FakeResp:
        status_code = 200
        headers = {"Content-Type": "text/html"}
        text = html

    fetched: list[str] = []

    async def fake_fetch(url, **kwargs):
        fetched.append(url)
        return FakeResp()

    monkeypatch.setattr(cr, "guarded_fetch_aiohttp", fake_fetch)
    monkeypatch.setattr(cr, "ssl_context_for_transport", lambda: None)
    visited = await cr.crawl_site("https://example.com/", max_pages=3, max_depth=2)
    assert len(visited) == 3
    assert len(fetched) == 3


def test_p2_confluence_auth_tls_verify_no_redirects_and_non_get_byte_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("playwright")
    from tldw_chatbook.Web_Scraping.Confluence import confluence_auth as ca

    _mock_public_egress(monkeypatch)
    monkeypatch.setattr(ca, "requests_verify", lambda: "/custom/ca.pem")
    auth = ca.ConfluenceAuth("https://example.atlassian.net/wiki")
    assert auth.session.verify == "/custom/ca.pem"

    auth.configure_api_token("user@example.com", "token")
    seen_kwargs: dict = {}

    class OversizeResp:
        status_code = 200
        headers = {}

        def iter_content(self, chunk_size=65536):
            yield b"z" * (egress.MAX_FETCH_BYTES_PAGE + 10)

        def close(self):
            pass

    def fake_request(method, url, **kwargs):
        seen_kwargs.update(kwargs)
        return OversizeResp()

    monkeypatch.setattr(auth.session, "request", fake_request)
    with pytest.raises(egress.EgressFetchError):
        auth.make_request("POST", "/rest/api/content", json={"title": "x"})
    assert seen_kwargs.get("allow_redirects") is False


@pytest.mark.asyncio
async def test_p2_artifact_share_server_caps_failures_dict(tmp_path: Path) -> None:
    pytest.importorskip("aiohttp")
    from aiohttp import web
    from tldw_chatbook.Web_Server.artifact_share_manifest import (
        build_share_auth,
        stage_share,
    )
    from tldw_chatbook.Web_Server.artifact_share_server import ArtifactShareServer

    bundle = tmp_path / "a.zip"
    bundle.write_bytes(b"zip")
    manifest = stage_share(
        [{"id": "1", "chatbook_id": 1, "name": "A", "description": "", "file_path": str(bundle)}],
        share_name="Test",
        auth=build_share_auth("alice", "secret"),
        share_root=tmp_path / "share",
    )
    server = ArtifactShareServer(tmp_path / "share" / manifest.share_id / "manifest.json")

    async def noop_handler(_req):
        return web.Response(text="ok")

    for i in range(2100):
        req = SimpleNamespace(remote=f"10.0.{i // 256}.{i % 256}", headers={})
        with pytest.raises(web.HTTPUnauthorized):
            await server._auth_middleware(req, noop_handler)

    assert len(server._failures) <= 2048


@pytest.mark.skipif(shutil.which("node") is None, reason="node unavailable")
def test_p2_served_shell_js_backs_off_and_stops_on_repeated_failures() -> None:
    js_path = WORKTREE_ROOT / "tldw_chatbook" / "Web_Server" / "static" / "served_shell.js"
    harness = f"""
const fs = require('fs');
const code = fs.readFileSync({json.dumps(str(js_path))}, 'utf8');

function makeEl() {{
  return {{
    hidden: false,
    textContent: '',
    dataset: {{}},
    classList: {{ add() {{}}, remove() {{}} }},
    attributes: {{}},
    setAttribute(k, v) {{ this.attributes[k] = v; }},
    getAttribute(k) {{ return this.attributes[k] ?? null; }},
    removeAttribute(k) {{ delete this.attributes[k]; }},
    addEventListener() {{}},
    focus() {{}},
    contentWindow: {{}},
  }};
}}
const els = new Proxy({{}}, {{
  get(target, prop) {{
    if (!(prop in target)) target[prop] = makeEl();
    return target[prop];
  }}
}});

let now = 0;
let nextId = 1;
const timers = new Map();
const intervals = new Map();
const scheduledDelays = [];
let fetchCount = 0;

global.document = {{ getElementById(id) {{ return els[id]; }} }};
global.location = {{ protocol: 'http:', host: '127.0.0.1:8000', origin: 'http://127.0.0.1:8000', href: 'http://127.0.0.1:8000/', reload() {{}} }};
global.Event = class Event {{ constructor(t) {{ this.type = t; }} }};
global.WebSocket = class WebSocket {{ constructor() {{}} send() {{}} addEventListener() {{}} }};
global.window = {{
  WebSocket: global.WebSocket,
  addEventListener() {{}},
  dispatchEvent() {{}},
  setTimeout(fn, delay) {{
    const id = nextId++;
    scheduledDelays.push(delay);
    timers.set(id, {{ fn, runAt: now + delay }});
    return id;
  }},
  clearTimeout(id) {{ timers.delete(id); }},
  setInterval(fn, delay) {{
    const id = nextId++;
    intervals.set(id, {{ fn, delay }});
    return id;
  }},
  clearInterval(id) {{ intervals.delete(id); }},
}};
global.fetch = async () => {{
  fetchCount += 1;
  throw new Error('net::ERR_CONNECTION_REFUSED');
}};

eval(code);

(async () => {{
  // Flush initial microtasks
  for (let i = 0; i < 5; i++) await Promise.resolve();
  let steps = 0;
  while (timers.size > 0 && steps < 50) {{
    let soonestId = null;
    let soonest = null;
    for (const [id, t] of timers.entries()) {{
      if (!soonest || t.runAt < soonest.runAt) {{ soonest = t; soonestId = id; }}
    }}
    timers.delete(soonestId);
    now = soonest.runAt;
    soonest.fn();
    for (let i = 0; i < 5; i++) await Promise.resolve();
    steps++;
  }}
  console.log(JSON.stringify({{
    fetchCount,
    intervalCount: intervals.size,
    remainingTimers: timers.size,
    scheduledDelays,
  }}));
}})();
"""
    proc = subprocess.run(
        ["node", "-e", harness], capture_output=True, text=True, check=True, timeout=10
    )
    data = json.loads(proc.stdout.strip())
    assert data["intervalCount"] == 0, "served_shell.js still uses unbounded setInterval!"
    assert data["remainingTimers"] == 0, "polling did not stop after max consecutive failures!"
    assert data["fetchCount"] < 20, f"too many fetches before stopping: {data}"
    # Delays must grow exponentially (not stay flat at 1000ms)
    delays = [d for d in data["scheduledDelays"] if d > 1000]
    assert len(delays) >= 2 and max(delays) > min(delays), (
        f"expected exponential backoff delays, got {data['scheduledDelays']}"
    )


@pytest.mark.asyncio
async def test_p2_server_switch_modal_passes_url_string_to_origin_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_chatbook.Widgets.Settings_Widgets import server_switch_modal as ssm

    seen_trusted: list[frozenset] = []

    async def capture_check(url: str, *, trusted_origins=frozenset()):
        seen_trusted.append(trusted_origins)
        raise RuntimeError("stop after egress check")

    monkeypatch.setattr(ssm, "check_url_or_raise_async", capture_check)

    modal = ssm.ServerSwitchModal(current_base_url="http://127.0.0.1:8000")
    modal._set_status = lambda _text: None
    # Invoke the underlying coroutine directly
    await ssm.ServerSwitchModal._run_connection_test.__wrapped__(
        modal, "http://127.0.0.1:8000", ""
    )
    assert seen_trusted == [frozenset({"127.0.0.1"})], (
        f"origin_set received invalid input (expected url str, got trusted={seen_trusted})"
    )
