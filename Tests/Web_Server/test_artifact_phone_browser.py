"""Verify download suggestions and phone-only discovery in real Chromium."""

import zipfile

import pytest

from Tests.Web_Server.test_mobile_page import (
    _app_without_control_broker,
    _logged_in_client,
    _PAGE_REQUEST_HEADERS,
    _page_server,
)
from Tests.Web_Server.test_served_shell_browser import _real_playwright_browsers_path
from tldw_chatbook.Web_Server import mobile_api, serve
from tldw_chatbook.Web_Server.artifact_share_manifest import stage_share
from tldw_chatbook.Web_Server.artifact_share_server import ArtifactShareServer

pytestmark = [
    pytest.mark.loopback_network,
    pytest.mark.skipif(
        not serve.check_web_server_available(),
        reason="Web server dependencies not installed",
    ),
]


@pytest.fixture
async def chromium(monkeypatch):
    playwright = pytest.importorskip("playwright.async_api")
    if path := _real_playwright_browsers_path():
        monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", path)
    async with playwright.async_playwright() as client:
        try:
            browser = await client.chromium.launch()
        except playwright.Error as exc:
            if "Executable doesn't exist" in str(exc):
                pytest.skip("Playwright Chromium is not installed")
            raise
        async with browser:
            yield browser


async def test_downloaded_zip_suggestions_and_contents(tmp_path, chromium):
    from aiohttp.test_utils import TestServer

    source = tmp_path / "source.zip"
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr("body.txt", "artifact contents")
    titles = ["Research notes", "Meeting notes.txt", "日本語.ZIP"]
    manifest = stage_share(
        [
            {"id": i, "name": name, "file_path": str(source)}
            for i, name in enumerate(titles, start=1)
        ],
        share_root=tmp_path,
        share_name="Reading shelf",
        auth=None,
    )
    server = ArtifactShareServer(tmp_path / manifest.share_id / "manifest.json")
    async with TestServer(server.build_app()) as http:
        page = await chromium.new_page()
        try:
            await page.goto(str(http.make_url("/")))
            for item, filename in zip(
                manifest.artifacts,
                ["Research notes.zip", "Meeting notes.txt.zip", "日本語.ZIP"],
                strict=True,
            ):
                async with page.expect_download() as event:
                    await page.locator(f'a[href="/artifact/{item.key}"]').click()
                download = await event.value
                assert download.suggested_filename == filename
                assert (await download.path()).read_bytes() == source.read_bytes()
            async with page.expect_download() as event:
                await page.locator('a[href="/bundle.zip"]').click()
            bundle = await event.value
            assert bundle.suggested_filename == "Reading shelf-bundle.zip"
            with zipfile.ZipFile(await bundle.path()) as archive:
                assert set(archive.namelist()) == {
                    item.staged_name for item in manifest.artifacts
                }
                assert all(
                    archive.read(item.staged_name) == source.read_bytes()
                    for item in manifest.artifacts
                )
        finally:
            await page.close()


@pytest.mark.parametrize("enabled", [True, False])
async def test_phone_link_visibility_follows_registered_route(
    tmp_path, chromium, monkeypatch, enabled
):
    from aiohttp.test_utils import TestClient, TestServer

    monkeypatch.setattr(
        mobile_api,
        "get_cli_setting",
        lambda section, key=None, default=None: (
            enabled if (section, key) == ("web_server", "mobile_surface") else default
        ),
    )
    monkeypatch.setattr(serve, "resolve_web_font_size", lambda *args, **kwargs: 12)
    server = _page_server(tmp_path)
    async with TestClient(
        TestServer(await _app_without_control_broker(server)),
        headers=dict(_PAGE_REQUEST_HEADERS),
    ) as public:
        async with public.get("/auth/login") as login_resp:
            assert login_resp.status == 200
            login = await login_resp.text()
    async with _logged_in_client(tmp_path) as signed_in:
        async with signed_in.get("/") as shell_resp:
            assert shell_resp.status == 200
            shell = await shell_resp.text()
        async with signed_in.get("/m") as mobile_resp:
            assert mobile_resp.status == (200 if enabled else 404)
    for width in (390, 1024):
        page = await chromium.new_page(
            viewport={"width": width, "height": 844},
            is_mobile=width == 390,
            has_touch=width == 390,
        )
        try:
            for html in (login, shell):
                await page.set_content(html)
                link = page.locator('a[href="/m"]')
                assert await link.count() == int(enabled)
                assert await link.is_visible() == (enabled and width == 390)
        finally:
            await page.close()
