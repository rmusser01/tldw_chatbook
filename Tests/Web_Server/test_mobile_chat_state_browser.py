"""Regression coverage for delayed /m responses and Unicode message assembly."""

import asyncio
import json
from urllib.parse import quote

import pytest


def history(text, id_="row"):
    return {
        "version": 1,
        "message_epoch": 1,
        "messages": [
            {
                "id": id_,
                "sender": "user",
                "text": text,
                "has_more": False,
                "returned_chars": len(text),
            }
        ],
        "has_more": False,
        "message_total": 1,
    }


_CHAT1_HISTORY_PATH = (
    "/conversations/1/messages?message_offset=0&message_limit=1&max_chars=2000&char_start=0"
)
_CHAT2_HISTORY_PATH = (
    "/conversations/2/messages?message_offset=0&message_limit=1&max_chars=2000&char_start=0"
)


@pytest.mark.parametrize(
    ("section", "label", "path", "title", "body"),
    [
        ("chat", "Chat", _CHAT1_HISTORY_PATH, "chat-title", "chat-transcript"),
        ("note", "Note", "/notes/1", "note-title", "note-content"),
        ("media", "Media", "/library/1", "item-title", "item-transcripts"),
    ],
)
async def test_detail_discards_a_superseded_visit_even_after_reopening_same_id(
    mobile_browser, section, label, path, title, body
):
    mobile, page = mobile_browser, mobile_browser.page
    if section != "chat":
        await page.locator("#tab-library").click()
    if section == "media":
        await page.locator("#library-media-button").click()

    def detail(text):
        if section == "chat":
            return history(text)
        if section == "note":
            return {"note": {"title": label + " 1", "content": text}}
        return {
            "item": {"title": label + " 1", "transcripts": [{"transcription": text}]}
        }

    first_request = mobile.hold(path)
    await page.get_by_text(label + " 1", exact=True).click()
    first_response = await asyncio.wait_for(first_request, 5)
    await page.locator("#back-button").click()
    await page.get_by_text(label + " 2", exact=True).click()
    await page.locator("#back-button").click()
    latest_request = mobile.hold(path)
    await page.get_by_text(label + " 1", exact=True).click()
    await mobile.reply(
        await asyncio.wait_for(latest_request, 5), detail("latest visit")
    )
    await page.get_by_text("latest visit", exact=True).wait_for()
    await mobile.reply(first_response, detail("old visit"))
    assert await page.locator("#" + title).inner_text() == label + " 1"
    assert "latest visit" in await page.locator("#" + body).inner_text()
    assert "old visit" not in await page.locator("#" + body).inner_text()


@pytest.mark.parametrize("old_error", [True, False])
async def test_chat_switch_clears_history_and_ignores_old_poll(
    mobile_browser, old_error
):
    mobile, page = mobile_browser, mobile_browser.page
    first = mobile.hold(_CHAT1_HISTORY_PATH)
    await page.get_by_text("Chat 1", exact=True).click()
    old_request = await asyncio.wait_for(first, 5)
    await page.locator("#back-button").click()
    second = mobile.hold(_CHAT2_HISTORY_PATH)
    await page.get_by_text("Chat 2", exact=True).click()
    assert await page.locator("#chat-transcript").inner_text() == ""
    await mobile.reply(
        await asyncio.wait_for(second, 5), history("second history", "b")
    )
    await page.get_by_text("second history", exact=True).wait_for()
    await mobile.reply(
        old_request,
        {"error": "old_failure"} if old_error else history("old poll", "c"),
        500 if old_error else 200,
    )
    assert "second history" in await page.locator("#chat-transcript").inner_text()
    assert "old poll" not in await page.locator("#chat-transcript").inner_text()


def _live_chat_row(session_id: str, title: str) -> dict:
    return {
        "server_epoch": "ep-1",
        "console_id": "con-1",
        "session_id": session_id,
        "conversation_id": session_id,
        "incarnation_id": "inc-1",
        "title": title,
        "scope_type": "global",
        "live": True,
        "status": "idle",
        "pending_decision_count": 0,
        "expected_revisions": {
            "settings_revision": 1,
            "generation_settings_revision": 1,
            "context_policy_revision": 1,
            "identity_revision": 1,
            "conversation_binding_revision": 1,
        },
    }


def _live_snapshot(chats: list[dict], messages: list[dict] | None = None, seq: int = 1):
    return {
        "server_epoch": "ep-1",
        "console_id": "con-1",
        "sequence": seq,
        "execution_admitted": True,
        "chats": chats,
        "messages": messages or [],
        "fleet": [],
        "decisions": [],
        "recoveries": [],
        "command_receipts": [],
    }


async def test_production_stream_preserves_unicode_through_append_and_replay(
    mobile_browser,
):
    mobile, page = mobile_browser, mobile_browser.page
    chat1 = _live_chat_row("1", "Chat 1")
    target = {
        "server_epoch": "ep-1",
        "console_id": "con-1",
        "session_id": "1",
        "incarnation_id": "inc-1",
    }
    detail_path = (
        "/console/snapshot?protocol_version=1&limit=100&target="
        + quote(json.dumps(target, separators=(",", ":")), safe="")
    )
    mobile.responses["GET", "/console/snapshot?protocol_version=1&limit=100"] = (
        _live_snapshot([chat1], seq=1)
    )
    # Chunked with code-point offsets including surrogate-pair emoji and astral char,
    # followed by an overlapping replay chunk at offset 0.
    chunks = [
        {"message_id": "m-unicode", "role": "assistant", "offset": 0, "content": "A😀"},
        {"message_id": "m-unicode", "role": "assistant", "offset": 2, "content": "B"},
        {"message_id": "m-unicode", "role": "assistant", "offset": 3, "content": "𐐀C"},
        {"message_id": "m-unicode", "role": "assistant", "offset": 0, "content": "A😀"},
        {"message_id": "m-unicode", "role": "assistant", "offset": 2, "content": "B𐐀C"},
    ]
    mobile.responses["GET", detail_path] = _live_snapshot([chat1], messages=chunks, seq=2)
    await page.goto("http://mobile.test/m")
    await page.get_by_text("Chat 1", exact=True).wait_for()
    await page.get_by_text("Chat 1", exact=True).click()
    body = page.locator("#chat-transcript li.role-assistant .message-body")
    await body.wait_for()
    assert await body.text_content() == "A😀B𐐀C"
