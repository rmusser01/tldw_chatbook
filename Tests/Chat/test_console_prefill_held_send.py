"""TASK-49577: a held prefilled send writes its prefill into the reply once.

The direct route shows the prefill in the reply row before the provider is
entered. A trace refusal then holds the send with that text still in the row,
and each way out of the card runs the route again on the same row.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from Tests.Chat.test_console_first_send_atomicity import _controller
from Tests.Chat.test_console_trace_first_send_atomicity import _force_capture_on
from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole, ConsoleRunStatus
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
from tldw_chatbook.Chat.console_session_settings import ConsoleSessionSettings
from tldw_chatbook.Chat.console_trace_errors import TraceCallPersistenceError
from tldw_chatbook.Chat.console_turn_preparation import ConsolePreparationPauseKind

# Real controller sends retain the configuration admitted at collection time.
pytestmark = pytest.mark.bootstrap_profile


@pytest.mark.asyncio
@pytest.mark.parametrize("prefill_kind", ("pinned", "one_shot"))
@pytest.mark.parametrize("way_out", ("send_without_capture", "retry"))
async def test_a_held_prefilled_reply_carries_its_prefill_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prefill_kind: str, way_out: str
) -> None:
    db, store, controller, gateway = _controller(
        tmp_path,
        initial_settings=ConsoleSessionSettings(
            provider="llama_cpp", model="test-model"
        ),
    )
    getattr(store, f"set_session_{prefill_kind}_prefill")("session-1", "Answer:")
    _force_capture_on(monkeypatch)
    payloads: list[list[dict[str, Any]]] = []
    refusals = 2 if way_out == "retry" else 1  # Retry capture is held again once

    async def stream_chat(
        _resolution, messages, *, before_provider_dispatch=None, **_kw
    ):
        payloads.append([dict(row) for row in messages])
        if len(payloads) <= refusals:  # before the provider is entered
            raise TraceCallPersistenceError(reservation_status="not_established")
        if before_provider_dispatch is not None:
            await before_provider_dispatch()
        yield "FAKE-REPLY"

    monkeypatch.setattr(gateway, "stream_chat", stream_chat)
    monkeypatch.setattr(gateway, "deferred_dispatch_boundary", True, raising=False)

    held = await controller.submit_draft("hello", session_id="session-1")
    paused = store.preparation_for_session("session-1")
    assert held.terminal_status is ConsoleRunStatus.BLOCKED
    assert paused is not None
    assert paused.pause_kind is ConsolePreparationPauseKind.TRACE_CALL

    if way_out == "retry":
        await controller.retry_library_preparation(paused.preparation_id)
        await controller.retry_library_preparation(paused.preparation_id)
    else:
        await controller.send_without_capture(paused.preparation_id)

    assert payloads[-1][-1] == {"role": "assistant", "content": "Answer:"}
    reply = store.get_message(str(held.assistant_message_id))
    assert reply.status == "complete"
    assert reply.content == "Answer:FAKE-REPLY"
    saved = db.get_message_by_id(reply.persisted_message_id)
    assert saved["content"] == "Answer:FAKE-REPLY"
    assert store.session_one_shot_prefill("session-1") is None


@pytest.mark.parametrize("status", ("complete", "failed", "stopped"))
def test_a_finished_reply_keeps_its_text(status: str) -> None:
    """Starting a reply replaces only text that is still being written."""
    store = ConsoleChatStore()
    session = store.create_session()
    reply = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content=""
    )
    store.append_stream_chunk(reply.id, "kept")
    getattr(store, f"mark_message_{status}")(reply.id)

    if status == "stopped":  # a late write after Stop is dropped, not an error
        store.start_stream_content(reply.id, "Answer:")
    else:
        with pytest.raises(ValueError):
            store.start_stream_content(reply.id, "Answer:")

    after = store.get_message(reply.id)
    assert (after.status, after.content) == (status, "kept")
