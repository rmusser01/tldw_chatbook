"""Phone keyboard navigation, paged conversations and interrupted Library fetches."""

import asyncio

import pytest


@pytest.mark.parametrize(
    ("kind", "prefix", "previous", "detail"),
    [
        ("chat", "Chat", "new-chat-button", "chat-title"),
        ("note", "Note", "library-media-button", "note-title"),
        ("media", "Media", "library-media-button", "item-title"),
    ],
)
async def test_mobile_list_offers_named_keyboard_and_pointer_actions(
    mobile_browser, kind, prefix, previous, detail
):
    page = mobile_browser.page
    if kind != "chat":
        await page.locator("#tab-library").click()
    if kind == "media":
        await page.locator("#library-media-button").click()
    await page.get_by_text(prefix + " 1", exact=True).wait_for()
    row = page.get_by_role("button", name=prefix + " 1", exact=False)
    assert await row.count() == 1
    await page.locator("#" + previous).focus()
    await page.keyboard.press("Tab")
    assert await row.evaluate(
        "el => el === document.activeElement && el.matches(':focus-visible') && getComputedStyle(el).outlineStyle !== 'none'"
    )
    await page.keyboard.press("Enter")
    assert await page.locator("#" + detail).inner_text() == prefix + " 1"
    await page.locator("#back-button").click()
    await page.wait_for_function(
        "prefix => document.activeElement.textContent.includes(prefix)",
        arg=prefix + " 1",
    )
    second = page.get_by_role("button", name=prefix + " 2", exact=False)
    await second.tap()
    assert await page.locator("#" + detail).inner_text() == prefix + " 2"
    await page.locator("#back-button").click()
    await row.click()
    assert await page.locator("#" + detail).inner_text() == prefix + " 1"


async def test_all_71_chats_remain_reachable_after_return_and_refresh(mobile_browser):
    mobile, page = mobile_browser, mobile_browser.page
    rows = [{"id": str(i), "title": f"Chat {i}"} for i in range(1, 72)]
    mobile.responses["GET", "/conversations?page=1&per_page=50"] = {
        "items": rows[:50],
        "page": 1,
        "has_more": True,
    }
    mobile.responses["GET", "/conversations?page=2&per_page=50"] = {
        "items": rows[50:],
        "page": 2,
        "has_more": False,
    }
    mobile.responses[
        "GET",
        "/conversations/71/messages?message_offset=0&message_limit=1&max_chars=2000&char_start=0",
    ] = {
        "version": 1,
        "message_epoch": 1,
        "messages": [],
        "has_more": False,
        "message_total": 0,
    }
    await page.goto("http://mobile.test/m")
    await page.get_by_text("Chat 50", exact=True).wait_for()
    more = page.get_by_role("button", name="Load more saved chats")
    assert await more.count() == 1
    await more.click()
    await page.get_by_text("Chat 71", exact=True).click()
    assert await page.locator("#chat-title").inner_text() == "Chat 71"
    await page.locator("#back-button").click()
    await page.evaluate("document.dispatchEvent(new Event('visibilitychange'))")
    await page.get_by_role("button", name="Chat 71", exact=False).wait_for()
    assert await page.locator("#chat-list li").count() == 71
    assert await page.locator("#chat-list li strong").all_text_contents() == [
        row["title"] for row in rows
    ]
    assert await more.count() == 0


@pytest.mark.parametrize(
    ("kind", "other", "path", "key", "prefix"),
    [
        ("notes", "media", "/notes", "id", "Note"),
        ("media", "notes", "/library", "media_id", "Media"),
    ],
)
async def test_library_paging_serializes_retries_and_ignores_superseded_sections(
    mobile_browser, kind, other, path, key, prefix
):
    mobile, page = mobile_browser, mobile_browser.page
    initial = {key: "1", "title": f"{prefix} 1"}
    replacement = {key: "2", "title": f"{prefix} 2"}
    mobile.responses["GET", path + "?page=1"] = {
        "items": [initial],
        "page": 1,
        "has_more": True,
    }
    await page.locator("#tab-library").click()
    await page.locator(f"#library-{kind}-button").click()
    more = page.locator(f"#{kind}-more-button")
    await more.wait_for()
    second_page = path + "?page=2"
    duplicate = mobile.hold(second_page)
    await more.dblclick()
    held = await asyncio.wait_for(duplicate, 5)
    assert mobile.requests.count(("GET", second_page)) == 1
    await mobile.reply(held, {"error": "offline"}, 503)
    assert await more.is_enabled()
    assert await page.locator(f"#{kind}-list li").count() == 1
    old = mobile.hold(second_page)
    await more.click()
    delayed = await asyncio.wait_for(old, 5)
    await page.locator(f"#library-{other}-button").click()
    await mobile.reply(delayed, {"items": [replacement], "page": 2, "has_more": True})
    assert await more.is_hidden()
    assert await page.locator(f"#{kind}-list li").count() == 1
    await page.locator(f"#library-{kind}-button").click()
    mobile.responses["GET", second_page] = {
        "items": [initial, replacement],
        "page": 2,
        "has_more": False,
    }
    await more.click()
    await page.get_by_text(f"{prefix} 2", exact=True).wait_for()
    assert await page.locator(f"#{kind}-list li").count() == 2
    assert await more.is_hidden()
