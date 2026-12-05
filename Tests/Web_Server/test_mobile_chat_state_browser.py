"""Regression coverage for delayed /m responses and the real mobile stream wire."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from tldw_chatbook.Web_Server.mobile_service import MobileChatService


def history(text, id_="row"):
    return {"messages": [{"id": id_, "role": "user", "content": text}], "cursor": id_}


@pytest.mark.parametrize(
    ("section", "label", "path", "title", "body"),
    [
        ("chat", "Chat", "/conversations/1/messages", "chat-title", "transcript"),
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
    assert await page.locator("#" + body).inner_text() == "latest visit"


@pytest.mark.parametrize("old_error", [True, False])
async def test_chat_switch_clears_history_and_ignores_old_poll(
    mobile_browser, old_error
):
    mobile, page = mobile_browser, mobile_browser.page
    mobile.responses["GET", "/conversations/1/messages"] = history("first history", "a")
    await page.get_by_text("Chat 1", exact=True).click()
    await page.get_by_text("first history", exact=True).wait_for()
    poll = mobile.hold("/conversations/1/messages?after=a")
    await page.evaluate("document.dispatchEvent(new Event('visibilitychange'))")
    old_poll = await asyncio.wait_for(poll, 5)
    await page.locator("#back-button").click()
    second = mobile.hold("/conversations/2/messages")
    await page.get_by_text("Chat 2", exact=True).click()
    assert await page.locator("#transcript").inner_text() == ""
    await mobile.reply(
        await asyncio.wait_for(second, 5), history("second history", "b")
    )
    await mobile.reply(
        old_poll,
        {"error": "old_failure"} if old_error else history("old poll", "c"),
        500 if old_error else 200,
    )
    assert await page.locator("#transcript").inner_text() == "second history"
    assert await page.locator("#status-line").is_hidden()
    next_poll = mobile.hold("/conversations/2/messages?after=b")
    await page.evaluate("document.dispatchEvent(new Event('visibilitychange'))")
    await mobile.reply(await asyncio.wait_for(next_poll, 5), {"messages": []})


@pytest.mark.parametrize("switch_chat", [True, False])
async def test_send_acknowledgement_preserves_new_draft_and_reconciles_once(
    mobile_browser, switch_chat
):
    mobile, page = mobile_browser, mobile_browser.page
    await page.get_by_text("Chat 1", exact=True).click()
    input_ = page.locator("#composer-input")
    await input_.fill("original")
    posted = mobile.hold("/conversations/1/messages", "POST")
    await page.locator("#send-button").click()
    ack = await asyncio.wait_for(posted, 5)
    assert ack.request.post_data_json == {"text": "original"}
    if switch_chat:
        await page.locator("#back-button").click()
        await page.get_by_text("Chat 2", exact=True).click()
    await input_.fill("replacement")
    mobile.responses["GET", "/conversations/1/messages"] = history("original")
    await mobile.reply(ack, {"ok": True}, 202)
    assert await input_.input_value() == "replacement"
    key = "chatbook-mobile-draft:" + ("2" if switch_chat else "1")
    assert (
        await page.evaluate("key => sessionStorage.getItem(key)", key) == "replacement"
    )
    if switch_chat:
        assert await page.locator("#transcript").inner_text() == ""
        await page.locator("#back-button").click()
        await page.get_by_text("Chat 1", exact=True).click()
    await page.get_by_text("original", exact=True).wait_for()
    assert await page.locator("#transcript li").all_text_contents() == ["original"]


async def test_production_stream_preserves_unicode_through_append_and_replay(
    mobile_browser,
):
    mobile, page = mobile_browser, mobile_browser.page
    await page.get_by_text("Chat 1", exact=True).click()
    emitter = MobileChatService.__new__(MobileChatService)
    emitter._state = SimpleNamespace(stream_track={}, scan_fingerprints={})
    message = SimpleNamespace(
        id="assistant", role="assistant", status="streaming", content=""
    )
    store = SimpleNamespace(
        session_fingerprint=lambda _: (1, len(message.content)),
        messages_for_session=lambda _: [message],
    )
    events = []
    emitter._emit = lambda kind, sid, data: events.append(
        {"type": kind, "session_id": sid, "payload": data}
    )
    row = page.locator("#transcript li.role-assistant")
    for content in ("A😀", "A😀B", "A😀B𐐀C"):
        message.content = content
        emitter._scan_stream(SimpleNamespace(store=store), "1", active=True)
        mobile.socket.send(json.dumps(events[-1]))
        await page.wait_for_function(
            "length => document.querySelector('#transcript li.role-assistant')?.textContent.length >= length",
            arg=len(content),
        )
        assert await row.text_content() == content
    mobile.socket.send(json.dumps(events[0]))
    message.status = "complete"
    emitter._scan_stream(SimpleNamespace(store=store), "1", active=False)
    mobile.socket.send(json.dumps(events[-1]))
    await page.locator("#transcript .status-complete").wait_for()
    assert await row.text_content() == message.content
