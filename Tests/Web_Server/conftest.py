"""Interact with shipped /m assets while controlling the timing of their REST replies."""

import asyncio
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from Tests.Web_Server.test_served_shell_browser import _real_playwright_browsers_path


ASSETS = Path(__file__).resolve().parents[2] / "tldw_chatbook/Web_Server/static/mobile"
API = "/api/v1/mobile"


class MobileBrowser:
    def __init__(self, page):
        self.page = page
        self.holds = defaultdict(list)
        self.responses = {}
        self.statuses = {}
        self.requests = []
        self.socket = None

    def hold(self, path, method="GET"):
        future = asyncio.get_running_loop().create_future()
        self.holds[method, path].append(future)
        return future

    async def reply(self, route, data, status=200):
        async with self.page.expect_response(
            lambda response: response.request == route.request
        ) as event:
            await route.fulfill(json=data, status=status)
        await (await event.value).finished()
        await self.page.evaluate(
            "() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))"
        )

    async def route(self, route):
        url = urlsplit(route.request.url)
        if url.path == "/m":
            await route.fulfill(path=ASSETS / "index.html", content_type="text/html")
            return
        if url.path.startswith("/static/mobile/"):
            await route.fulfill(path=ASSETS / url.path.rsplit("/", 1)[1])
            return
        path = url.path.removeprefix(API) + ("?" + url.query if url.query else "")
        key = route.request.method, path
        self.requests.append(key)
        if self.holds[key]:
            self.holds[key].pop(0).set_result(route)
            return
        if key not in self.responses and url.path == API + "/console/snapshot":
            # Saved-only browsing with no owner yet. A transient outage would
            # correctly disable New/Open and change the keyboard tab order.
            await route.fulfill(json={"error": "console_inactive"}, status=503)
            return
        await route.fulfill(
            json=self.responses.get(key, {}),
            status=self.statuses.get(key, 200),
        )

    async def start(self):
        for path, prefix in (
            ("/conversations?page=1&per_page=50", "Chat"),
            ("/notes?page=1", "Note"),
            ("/library?page=1", "Media"),
        ):
            key = "media_id" if prefix == "Media" else "id"
            self.responses["GET", path] = {
                "items": [{key: i, "title": f"{prefix} {i}"} for i in ("1", "2")],
                "page": 1,
                "has_more": False,
            }
        self.responses["GET", "/conversations"] = self.responses[
            "GET", "/conversations?page=1&per_page=50"
        ]
        self.responses["GET", "/conversations?page=1"] = self.responses[
            "GET", "/conversations?page=1&per_page=50"
        ]
        for cid in ("1", "2"):
            self.responses[
                "GET",
                f"/conversations/{cid}/messages?message_offset=0&message_limit=1&max_chars=2000&char_start=0",
            ] = {
                "version": 1,
                "message_epoch": 1,
                "messages": [],
                "has_more": False,
                "message_total": 0,
            }
        await self.page.route("http://mobile.test/**", self.route)
        await self.page.route_web_socket(
            "**/stream", lambda socket: setattr(self, "socket", socket)
        )
        await self.page.goto("http://mobile.test/m")
        await self.page.get_by_text("Chat 1", exact=True).wait_for()


@pytest.fixture
async def mobile_browser(monkeypatch):
    playwright = pytest.importorskip("playwright.async_api")
    browsers_path = _real_playwright_browsers_path()
    if browsers_path:
        monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", browsers_path)
    async with playwright.async_playwright() as client:
        try:
            browser = await client.chromium.launch()
        except playwright.Error as exc:
            if "Executable doesn't exist" in str(exc):
                pytest.skip("Playwright Chromium is not installed")
            raise
        async with browser:
            mobile = MobileBrowser(
                await browser.new_page(
                    viewport={"width": 390, "height": 844}, has_touch=True
                )
            )
            await mobile.start()
            yield mobile
