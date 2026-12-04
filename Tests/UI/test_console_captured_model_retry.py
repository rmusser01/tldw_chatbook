"""Captured model retries complete through the mounted Console send action."""

import pytest

from Tests.UI.test_console_blocked_send_recovery import (
    _assistant_texts,
    _frame_rows,
    _mounted_console,
    _send,
    _until_completed,
)
from tldw_chatbook.Provider_Contract import ChatProviderError, ChatRateLimitError

pytestmark = pytest.mark.bootstrap_profile


@pytest.mark.parametrize("status", [429, 500])
async def test_captured_provider_retry_completes_without_unknown_delivery(
    tmp_path, monkeypatch, status
):
    async with _mounted_console(tmp_path, monkeypatch, (160, 52)) as h:
        attempts = []

        def provider(**kwargs):
            attempts.append(kwargs)
            if len(attempts) == 1:
                if status == 429:
                    raise ChatRateLimitError("fixture rate limit", provider="openai")
                raise ChatProviderError(
                    "fixture server failure", provider="openai", status_code=500
                )
            return {"choices": [{"message": {"content": "Recovered captured reply"}}]}

        monkeypatch.setattr(
            h.controller.provider_gateway, "_chat_api_call_fn", provider
        )
        await _send(h, "Try the captured model retry")
        await _until_completed(h)
        assert len(attempts) == 2
        assert _assistant_texts(h) == ["Recovered captured reply"]
        assert h.store.dispatch_recovery_for_session(h.session.id) is None
        frame = "\n".join(_frame_rows(h.host)).lower()
        assert "trace capture blocked" not in frame
        assert "delivery unknown" not in frame
        with h.database.transaction() as cursor:
            calls = cursor.execute(
                "SELECT state, call_sequence FROM console_trace_calls ORDER BY call_sequence"
            ).fetchall()
        assert [tuple(row) for row in calls] == [("error", 0), ("complete", 1)]


#: Each attempt's stream, cut after its sixth chunk (TASK-33621.172's proxy).
_ATTEMPTS = (
    ("One, ", "two, ", "three, ", "four, ", "five, ", "six, "),
    ("Uno, ", "dos, ", "tres, ", "cuatro, ", "cinco, ", "seis, "),
    ("Eins, ", "zwei, ", "drei, ", "vier, ", "fuenf, ", "sechs, "),
)


def _cut_streams(monkeypatch, posts: list[int]) -> None:
    """Each provider POST streams its attempt's chunks, then the body breaks.

    Only ``requests.Session.post`` is replaced: the real ``chat_api_call`` and
    OpenAI adapter read the stream and classify the break.
    """
    import json
    from unittest.mock import Mock

    import requests

    def post(*_args, **_kwargs):
        chunks = _ATTEMPTS[min(len(posts), len(_ATTEMPTS) - 1)]
        posts.append(len(posts) + 1)

        def lines(*_a, **_k):
            for chunk in chunks:
                event = {"choices": [{"index": 0, "delta": {"content": chunk}}]}
                yield f"data: {json.dumps(event)}".encode()
            raise requests.exceptions.ChunkedEncodingError("fixture: proxy cut")

        response = Mock(status_code=200, ok=True, headers={})
        response.iter_lines.side_effect = lines
        return response

    monkeypatch.setattr("requests.Session.post", post)


async def test_a_reply_cut_off_on_every_retry_keeps_only_the_last_attempt(
    tmp_path, monkeypatch
):
    """TASK-33621.172 (owner decision 2026-11-30, "Last attempt only").

    Live on 2026-11-21 three cut-off attempts ended in one Failed row that ran
    their partial texts together ("... nineteen, tweOne, Two, ..."), and the
    saved message held the same. Only the last request's partial text is shown
    and saved: the earlier attempts' replies were cut off too.
    """
    from dataclasses import replace

    from Tests.UI.test_console_blocked_send_recovery import _until
    from Tests.UI.test_console_provider_error_copy import real_provider_adapter
    from tldw_chatbook.Chat.console_chat_models import (
        ConsoleMessageRole,
        ConsoleRunStatus,
    )

    async with _mounted_console(tmp_path, monkeypatch, (160, 52)) as h:
        gateway = h.controller.provider_gateway
        resolve = gateway.resolve_for_send

        async def streamed(selection):
            return replace(await resolve(selection), streaming=True)

        monkeypatch.setattr(gateway, "resolve_for_send", streamed)
        real_provider_adapter(h, monkeypatch)
        posts: list[int] = []
        _cut_streams(monkeypatch, posts)

        await _send(h, "Write the numbers 1 to 80 as words, comma separated.")
        await _until(
            h.pilot,
            lambda: h.controller.run_state.status is ConsoleRunStatus.FAILED,
            timeout=60.0,
            what=f"the run did not fail: {h.controller.run_state}",
        )
        await h.console._sync_native_console_chat_ui()
        await _until(
            h.pilot,
            lambda: "Eins, zwei" in " ".join(_frame_rows(h.host)),
            timeout=30.0,
            what="the last attempt's partial text was not painted",
        )

        assert posts == [1, 2, 3]  # the send and the agent's two in-place retries
        (reply,) = [
            row
            for row in h.store.messages_for_session(h.session.id)
            if row.role is ConsoleMessageRole.ASSISTANT
        ]
        assert reply.status == "failed"
        # The stream gate may hold back a short tail of the last attempt.
        assert reply.content and "".join(_ATTEMPTS[-1]).startswith(reply.content)
        with h.database.transaction() as cursor:
            (saved,) = cursor.execute(
                "SELECT content FROM messages WHERE id = ?",
                (reply.persisted_message_id,),
            ).fetchone()
        assert saved == reply.content
        frame = " ".join(_frame_rows(h.host))
        assert "One, two" not in frame and "Uno, dos" not in frame
