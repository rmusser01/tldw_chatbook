"""Edit & resend, Regenerate and Continue are traced (TASK-42560).

ADR-337 amendment 2026-11-26 (owner-approved). These actions used to send
their reply with Capture Off. In a captured chat with project instructions
(AGENTS.md) the next message was then refused ("Trace capture could not
start"). Each action is now a traced call of its turn, and the message after
it is sent and traced.

Every journey below runs the real controller, agent bridge, gateway and
trace factory; only provider HTTP (llama.cpp) or the hosted handler is faked.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import asynccontextmanager

import pytest

from Tests.Chat.test_console_project_instruction_traces import (
    GUIDANCE,
    _project_console,
)
from Tests.Chat.test_console_trace_slot_drop import _fail_after_commit
from Tests.Chat.console_controller_factory import bind_app

# The Console bridge reads the tool gates through config, which keeps the
# collection-time profile only (TASK-41508; RecoveryRequired otherwise).
pytestmark = [
    pytest.mark.bootstrap_profile,
    pytest.mark.usefixtures("close_idle_handles"),
]

ACTIONS = ("edit", "regenerate", "continue")


@pytest.fixture
def close_idle_handles(monkeypatch, request):
    """Close the handles each test's databases opened on other threads.

    The file runs last in the restore Console P0 step, without
    ``--storage-lease-guard`` (no pause test follows it there); it still
    closes its handles, as ``test_console_trace_slot_drop.py`` does.
    """
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
    from tldw_chatbook.DB.store_kernel import SQLiteStoreKernel

    stores = []
    init, opened = CharactersRAGDB.__init__, SQLiteStoreKernel._on_connection_opened

    def created(self, *args, **kwargs):
        init(self, *args, **kwargs)
        stores.append(self)

    def connected(self, conn):
        stores.append(self)
        opened(self, conn)

    monkeypatch.setattr(CharactersRAGDB, "__init__", created)
    monkeypatch.setattr(SQLiteStoreKernel, "_on_connection_opened", connected)
    request.addfinalizer(lambda: [store.close_idle_connections() for store in stores])


@asynccontextmanager
async def _console(
    tmp_path,
    monkeypatch,
    *,
    project=True,
    hosted=False,
    plain_path=False,
    mixins=False,
    replies=None,
    response_mode="complete",
):
    """A captured chat; ``app.wire()`` is the last request the provider got.

    ``replies`` (hosted only) is a list the test fills with the handler's next
    replies; an ``Exception`` in it is raised as the provider's failure, and a
    callable runs while the provider holds the request.
    """
    async with _project_console(
        tmp_path,
        monkeypatch,
        source_name="AGENTS.md" if project else "NOTES.md",
        hosted=hosted,
        response_mode=response_mode,
    ) as app:
        sent = []
        queue = [] if replies is None else replies
        if hosted:

            def handler(*_args, **kwargs):
                reply = queue.pop(0) if queue else None
                if callable(reply):
                    reply = reply()
                if isinstance(reply, Exception):
                    raise reply
                sent.append(kwargs["messages_payload"])
                reply = reply or {
                    "role": "assistant",
                    "content": f"Hosted reply {len(sent)}",
                }
                return {"choices": [{"message": reply}]}

            monkeypatch.setattr(app.gateway, "_chat_api_call_fn", handler)
        app.wire = (
            (lambda: sent[-1])
            if hosted
            else (lambda: app.http_payloads[-1]["messages"])
        )
        app.sent = sent if hosted else app.http_payloads
        if plain_path:
            app.controller._agent_runtime_enabled = False
        if mixins:
            from Tests.Chat.test_console_prompt_mixin_retry import select

            select(app, monkeypatch, session_id=app.session.id)
        yield app


def _calls(app):
    """Every trace call, oldest first: (route, state, turn)."""
    with app.db.transaction() as cursor:
        return [
            tuple(row)
            for row in cursor.execute(
                "SELECT route_identity, state, turn_id FROM console_trace_calls "
                "ORDER BY rowid"
            ).fetchall()
        ]


def _rows(rows):
    """Roles and contents; the project file's row is compared by its marker."""
    return [
        (
            row.get("role"),
            "<project>"
            if GUIDANCE in str(row.get("content"))
            else json.dumps(row.get("content"), sort_keys=True),
            bool(row.get("tool_calls")),
        )
        for row in rows
    ]


def _traced(app):
    """The latest call's rebuilt request rows."""
    from tldw_chatbook.Chat.console_trace_native_reader import (
        ConsoleTraceNativeReader,
    )

    with app.db.transaction() as cursor:
        (turn,) = cursor.execute(
            "SELECT turn_id FROM console_trace_calls ORDER BY rowid DESC LIMIT 1"
        ).fetchone()
    calls = ConsoleTraceNativeReader(app.db).read_calls(turn)
    return calls[-1].capture.request["messages_payload"]


def _last(app, role):
    return [
        row
        for row in app.store.messages_for_session(app.session.id)
        if row.role.value == role
    ][-1]


async def _act(app, action, *, first=False):
    controller = app.controller
    messages = app.store.messages_for_session(app.session.id)
    users = [row for row in messages if row.role.value == "user"]
    replies = [row for row in messages if row.role.value == "assistant"]
    if action == "edit":
        user = users[0] if first else users[-1]
        return await controller.edit_and_resend_message(user.id, "Edited, please")
    if action == "regenerate":
        return await controller.regenerate_message(
            (replies[0] if first else replies[-1]).id
        )
    return await controller.continue_from_message(replies[-1].id)


async def _send(app, text):
    result = await app.controller.submit_draft(text, session_id=app.session.id)
    assert result.accepted
    return result


def _one_time_capture(app, enabled):
    """Arm the one-time Next send capture choice."""
    controller, session = app.controller, app.session.id
    controller.set_next_trace_privacy(
        session,
        capture_enabled=enabled,
        pii_redaction_enabled=None,
        expected_policy_revision=controller.capture_policy_snapshot(
            session
        ).policy_revision,
    )


def _chat_capture_off(app):
    """Turn this chat's own Capture choice off."""
    controller, session = app.controller, app.session.id
    app.store.replace_session_trace_privacy_override(
        session,
        capture_enabled=False,
        pii_redaction_enabled=None,
        expected_policy_revision=controller.capture_policy_snapshot(
            session
        ).policy_revision,
    )


def _next_capture(app):
    return app.controller.capture_policy_snapshot(app.session.id).next_capture_enabled


def _assert_traced_as_sent(app, *, every_request=True):
    """The latest call rebuilds the last request; with ``every_request``,
    each request the provider received has its own trace call."""
    assert app.reservation_errors == []
    assert app.controller.run_state.status.value == "completed"
    assert _rows(_traced(app)) == _rows(app.wire())
    if every_request:
        assert len(_calls(app)) == len(app.sent)


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize("hosted", [False, True], ids=["llama_cpp", "hosted"])
@pytest.mark.parametrize("shape", ["plain", "agents_md", "mixins"])
@pytest.mark.parametrize("action", ACTIONS)
async def test_an_action_is_traced_and_so_is_the_next_message(
    tmp_path, monkeypatch, action, shape, hosted
):
    """The probe's journey: two messages, the action, then one more.

    Before the change the action's reply had no trace call, and with
    AGENTS.md the message after it was refused.
    """
    async with _console(
        tmp_path,
        monkeypatch,
        project=shape == "agents_md",
        hosted=hosted,
        mixins=shape == "mixins",
    ) as app:
        await _send(app, "Hello")
        await _send(app, "And now?")
        before = _calls(app)

        result = await _act(app, action)

        assert result.accepted
        calls = _calls(app)[len(before) :]
        assert [call[:2] for call in calls] == [("agent_first", "complete")]
        _assert_traced_as_sent(app)
        # Edit & resend: the edited user; Regenerate and Continue: the user
        # the replaced or continued reply answers.
        assert calls[0][2] == _last(app, "user").persisted_message_id
        if shape == "agents_md":
            assert GUIDANCE in str(app.wire()[-1]["content"])
        if shape == "mixins":
            assert "body A" in json.dumps(app.wire())
        if action == "continue":
            assert app.wire()[-1 - (shape == "agents_md")]["content"].endswith(
                "Continue and extend the selected message."
            )
        sent = len(app.sent)

        await _send(app, "One more?")

        assert len(app.sent) == sent + 1
        assert [call[:2] for call in _calls(app)[len(before) + 1 :]] == [
            ("agent_first", "complete")
        ]
        _assert_traced_as_sent(app)


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize("action", ACTIONS)
async def test_an_action_on_the_plain_provider_path(tmp_path, monkeypatch, action):
    """Character chats and ``agent_runtime = false``: the call's own route.
    With mix-ins, so the next send restores the action's transformed user."""
    async with _console(tmp_path, monkeypatch, plain_path=True, mixins=True) as app:
        await _send(app, "Hello")
        await _send(app, "And now?")
        before = _calls(app)

        await _act(app, action)

        assert [call[:2] for call in _calls(app)[len(before) :]] == [
            (action, "complete")
        ]
        _assert_traced_as_sent(app)

        await _send(app, "One more?")

        assert [call[:2] for call in _calls(app)[len(before) + 1 :]] == [
            ("fresh", "complete")
        ]
        _assert_traced_as_sent(app)


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize("action", ["edit", "continue"])
async def test_an_action_is_traced_after_a_trace_runtime_restart(
    tmp_path, monkeypatch, action
):
    """A cold trace factory plans the action and the next message from the
    ledger alone (no in-process surface checkpoint)."""
    async with _console(tmp_path, monkeypatch) as app:
        await _send(app, "Hello")
        await _send(app, "And now?")
        app.restart_factory()
        await _act(app, action)
        _assert_traced_as_sent(app)
        app.restart_factory()
        await _send(app, "One more?")
        _assert_traced_as_sent(app)


@pytest.mark.usefixtures("shut_down_console_controllers")
async def test_an_action_is_traced_when_llamacpp_resends_its_stream(
    tmp_path, monkeypatch
):
    """llama.cpp's empty stream is resent without streaming (task-19324): the
    resend carries the action and a Continue's turn, and its reply ends the
    turn."""
    action = "continue"
    async with _console(tmp_path, monkeypatch, response_mode="fallback") as app:
        await _send(app, "Hello")
        await _send(app, "And now?")
        before = _calls(app)

        await _act(app, action)

        assert [call[:2] for call in _calls(app)[len(before) :]] == [
            ("agent_first", "error"),
            ("llama_fallback", "complete"),
        ]
        _assert_traced_as_sent(app)
        await _send(app, "One more?")
        _assert_traced_as_sent(app)


@pytest.mark.usefixtures("shut_down_console_controllers")
async def test_an_action_on_an_earlier_message(tmp_path, monkeypatch):
    """A Regenerate of the first reply replaces the later turns from its own
    user row (the matched prefix ran past it)."""
    action = "regenerate"
    async with _console(tmp_path, monkeypatch) as app:
        await _send(app, "Hello")
        await _send(app, "And now?")
        await _act(app, action, first=True)
        _assert_traced_as_sent(app)
        assert sum("And now?" in json.dumps(row) for row in app.wire()) == 0
        await _send(app, "One more?")
        _assert_traced_as_sent(app)


async def _after_a_skipped_failed_reply(app, replies, first, *, partial=False):
    """Hello; then a reply fails empty (a send's provider outage, or a failed
    Continue or Edit & resend), which the next request skips; then "One
    more?" is sent and traced. With ``partial``, the failed reply keeps the
    text of a stream that failed."""
    from tldw_chatbook.Provider_Contract import ChatProviderError

    outage = [ChatProviderError(provider="openai", message="outage", status_code=503)] * 3
    await _send(app, "Hello")
    if first == "send":
        replies.extend(outage)
        await app.controller.submit_draft("And now?", session_id=app.session.id)
    else:
        await _send(app, "And now?")
        replies.extend(outage)
        await _act(app, first)
    replies.clear()
    assert _last(app, "assistant").status == "failed"
    if partial:
        app.store.update_message_content(_last(app, "assistant").id, "partial text")
    await _send(app, "One more?")
    _assert_traced_as_sent(app, every_request=False)


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize("plain_path", [False, True], ids=["agent", "plain_path"])
@pytest.mark.parametrize("first", ["send", "continue", "edit"])
@pytest.mark.parametrize("action", ACTIONS)
async def test_an_action_on_the_turn_after_a_skipped_failed_reply(
    tmp_path, monkeypatch, action, first, plain_path
):
    """The action's user row hangs off a failed reply that holds nothing,
    which the request skips; that reply's parent is the last retained row,
    so the action's call is admitted as the send after an action's run is
    (ADR-337 amendment 2026-11-26, point 4). Before, every such action was
    refused and undone."""
    replies = []
    async with _console(
        tmp_path,
        monkeypatch,
        hosted=True,
        project=False,
        plain_path=plain_path,
        replies=replies,
    ) as app:
        await _after_a_skipped_failed_reply(app, replies, first)

        result = await _act(app, action)

        assert result.accepted, result.visible_copy
        _assert_traced_as_sent(app, every_request=False)
        await _send(app, "And after?")
        _assert_traced_as_sent(app, every_request=False)


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize("plain_path", [False, True], ids=["agent", "plain_path"])
@pytest.mark.parametrize("first", ["send", "continue", "edit"])
async def test_the_next_message_after_a_failed_reply_that_kept_partial_text(
    tmp_path, monkeypatch, first, plain_path
):
    """A failed reply that kept partial text is skipped by the next request,
    after a failed send, Continue or Edit & resend alike: the next message
    and then a Regenerate are sent and traced (review probe P30; a failed
    Continue's was refused)."""
    replies = []
    async with _console(
        tmp_path,
        monkeypatch,
        hosted=True,
        project=False,
        plain_path=plain_path,
        replies=replies,
    ) as app:
        await _after_a_skipped_failed_reply(app, replies, first, partial=True)

        result = await _act(app, "regenerate")

        assert result.accepted, result.visible_copy
        _assert_traced_as_sent(app, every_request=False)


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize("plain_path", [False, True], ids=["agent", "plain_path"])
@pytest.mark.parametrize("step", ["send", "continue", "edit"])
async def test_a_real_mid_stream_failure_then_the_next_message_and_an_action(
    tmp_path, monkeypatch, step, plain_path
):
    """The hosted provider streams some text, then the connection breaks, on
    every attempt of a send, a Continue or an Edit & resend: the reply fails
    and keeps the partial text. The next message, and a Regenerate after it,
    are sent and traced, and the partial text is in no request. On the
    plain path the failed call even links its partial reply as a verified
    revision; the send after the action's run does not count that link as
    a saved reply (the request skips the failed reply), so it is sent."""
    from unittest.mock import Mock

    import requests

    from Tests.Chat.test_console_project_instruction_traces import (
        _PARTIAL,
        _project_console,
        _sse,
    )

    breaks, sent = {"left": 0}, []

    def post(*_args, **kwargs):
        sent.append(kwargs.get("json") or json.loads(kwargs["data"]))
        broken = breaks["left"] > 0
        breaks["left"] -= int(broken)
        body = _sse(_PARTIAL if broken else f"Reply {len(sent)}").encode()

        def lines(*_args, **_kwargs):
            yield body.strip()
            if broken:
                raise requests.exceptions.ChunkedEncodingError("fixture: mid-body")
            yield b"data: [DONE]"

        response = Mock(status_code=200, ok=True, headers={})
        response.iter_lines.side_effect = lines
        return response

    monkeypatch.setattr("requests.Session.post", post)
    async with _project_console(
        tmp_path, monkeypatch, source_name="NOTES.md", hosted=True, response_mode="stream"
    ) as app:
        if plain_path:
            app.controller._agent_runtime_enabled = False
        # The OpenAI handler sends the system prompt as a message; the trace
        # holds it apart from the rows.
        app.sent = sent
        app.wire = lambda: [row for row in sent[-1]["messages"] if row["role"] != "system"]
        await _send(app, "Hello")
        await _send(app, "And now?")
        breaks["left"] = 3
        if step == "send":
            await app.controller.submit_draft("Third?", session_id=app.session.id)
        else:
            await _act(app, step)
        breaks["left"] = 0
        failed = _last(app, "assistant")
        assert failed.status == "failed" and _PARTIAL.startswith(failed.content[:6])
        after_failure = len(sent)

        await _send(app, "One more?")
        _assert_traced_as_sent(app, every_request=False)
        result = await _act(app, "regenerate")

        assert result.accepted, result.visible_copy
        _assert_traced_as_sent(app, every_request=False)
        assert not any(_PARTIAL[:6] in json.dumps(request) for request in sent[after_failure:])


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize(
    "shape",
    [
        "two_failed_replies",
        "edit_of_the_hanging_user",
        "partial_content",
        "agents_md",
        "llama_cpp",
    ],
)
async def test_an_action_after_a_skipped_failed_reply_in_other_shapes(
    tmp_path, monkeypatch, shape
):
    """The siblings: two failed replies in a row (the action's user hangs off
    the second, whose parent is the retained user before it); an Edit &
    resend of the user that hangs off the failed reply; a failed reply that
    kept partial text (the request skips it all the same); with AGENTS.md;
    and on llama.cpp, where the first reply fails."""
    from Tests.Chat.test_console_project_instruction_traces import _project_console
    from tldw_chatbook.Provider_Contract import ChatProviderError

    replies = []
    if shape == "llama_cpp":
        import httpx

        async with _project_console(
            tmp_path,
            monkeypatch,
            source_name="NOTES.md",
            first_failure=lambda _request: httpx.Response(503, json={"error": "outage"}),
            failures=3,  # every attempt of the first send fails
        ) as app:
            app.sent = app.http_payloads
            app.wire = lambda: app.http_payloads[-1]["messages"]
            await app.controller.submit_draft("Hello", session_id=app.session.id)
            assert _last(app, "assistant").status == "failed"
            await _send(app, "One more?")
            _assert_traced_as_sent(app, every_request=False)

            result = await _act(app, "regenerate")

            assert result.accepted, result.visible_copy
            _assert_traced_as_sent(app, every_request=False)
        return
    async with _console(
        tmp_path,
        monkeypatch,
        hosted=True,
        project=shape == "agents_md",
        replies=replies,
    ) as app:
        await _after_a_skipped_failed_reply(
            app, replies, "send", partial=shape == "partial_content"
        )
        if shape == "two_failed_replies":
            outage = ChatProviderError(provider="openai", message="outage", status_code=503)
            replies.extend([outage] * 3)
            await app.controller.submit_draft("Again?", session_id=app.session.id)
            replies.clear()
            await _send(app, "Last one?")
            _assert_traced_as_sent(app, every_request=False)

        result = await _act(app, "edit" if shape == "edit_of_the_hanging_user" else "regenerate")

        assert result.accepted, result.visible_copy
        _assert_traced_as_sent(app, every_request=False)
        await _send(app, "And after?")
        _assert_traced_as_sent(app, every_request=False)


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize("project", [False, True], ids=["plain", "agents_md"])
@pytest.mark.parametrize("ending", ["emergency_stop", "turn_budget"])
@pytest.mark.parametrize("action", ["continue", "regenerate"])
async def test_after_a_run_ends_on_a_tool_call_the_next_message_is_sent(
    tmp_path, monkeypatch, action, ending, project
):
    """The action's run ends right after a complete tool-call response: the
    emergency stop holds two tool turns (#3786), or the turn budget runs
    out. Nothing is saved as the reply, which fails empty (a Regenerate's
    original reply is back on the path). The next message is sent and
    traced, as after a held Capture Off action."""
    from dataclasses import replace

    from Tests.Chat.test_console_failed_call_retry_ownership import (
        _NATIVE_TOOL_CALL,
    )
    from tldw_chatbook.Agents.agent_service import AgentService
    from tldw_chatbook.Chat import console_agent_bridge

    replies = []
    async with _console(
        tmp_path, monkeypatch, hosted=True, project=project, replies=replies
    ) as app:
        await _send(app, "Hello")
        stop = {"on": ending == "emergency_stop"}
        monkeypatch.setattr(
            AgentService,
            "_emergency_stop_refusal",
            lambda _self: (
                "tool call blocked: the emergency stop is active." if stop["on"] else None
            ),
        )
        original_budget = console_agent_bridge.console_run_budget
        if ending == "turn_budget":
            budget = original_budget()
            monkeypatch.setattr(
                console_agent_bridge,
                "console_run_budget",
                lambda: replace(budget, max_model_turns=1),
            )
        replies.extend([_NATIVE_TOOL_CALL] * 2)
        before = _calls(app)

        await _act(app, action)

        assert {call[1] for call in _calls(app)[len(before) :]} == {"complete"}
        stop["on"] = False
        replies.clear()
        monkeypatch.setattr(console_agent_bridge, "console_run_budget", original_budget)
        await _send(app, "One more?")
        _assert_traced_as_sent(app, every_request=False)


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize("project", [False, True], ids=["plain", "agents_md"])
async def test_an_edit_and_resend_of_an_earlier_message(tmp_path, monkeypatch, project):
    """An Edit & resend of the first message answers on a new branch off the
    first turn; its call re-records the turn, and the next message is sent."""
    async with _console(tmp_path, monkeypatch, project=project) as app:
        await _send(app, "Hello")
        await _send(app, "And now?")
        before = _calls(app)

        await _act(app, "edit", first=True)

        assert [call[:2] for call in _calls(app)[len(before) :]] == [
            ("agent_first", "complete")
        ]
        _assert_traced_as_sent(app)
        assert sum("And now?" in json.dumps(row) for row in app.wire()) == 0
        await _send(app, "One more?")
        _assert_traced_as_sent(app)


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize("project", [False, True], ids=["plain", "agents_md"])
@pytest.mark.parametrize("target", ["reply", "user"])
async def test_a_continue_of_an_earlier_message_keeps_capture_off(
    tmp_path, monkeypatch, target, project
):
    """A Continue of an earlier message sends only the rows through it, but
    its reply is appended at the end of the chat, so it keeps Capture Off
    (TASK-42586). The next message is captured, with project instructions too
    (ADR-337 amendment 2026-11-30, owner decision 5)."""
    async with _console(tmp_path, monkeypatch, project=project) as app:
        await _send(app, "Hello")
        await _send(app, "And now?")
        role = "assistant" if target == "reply" else "user"
        message = next(
            row
            for row in app.store.messages_for_session(app.session.id)
            if row.role.value == role
        )
        before, sent = _calls(app), len(app.sent)

        result = await app.controller.continue_from_message(message.id)

        assert result.accepted
        assert len(app.sent) == sent + 1
        assert _calls(app) == before
        await app.controller.submit_draft("One more?", session_id=app.session.id)
        _assert_traced_as_sent(app, every_request=False)


@pytest.mark.usefixtures("shut_down_console_controllers")
async def test_a_continue_of_an_earlier_message_with_mixins_leaves_no_run_open(
    tmp_path, monkeypatch
):
    """The mix-ins have no anchor for a Continue of an earlier user message;
    the reply path refuses it as before, and the chat can still send."""
    from tldw_chatbook.Chat.console_action_capture import MIXIN_UNAVAILABLE_COPY

    async with _console(tmp_path, monkeypatch, project=False, mixins=True) as app:
        await _send(app, "Hello")
        await _send(app, "And now?")
        first = next(
            row
            for row in app.store.messages_for_session(app.session.id)
            if row.role.value == "user"
        )
        sent = len(app.sent)

        result = await app.controller.continue_from_message(first.id)

        assert result.visible_copy == MIXIN_UNAVAILABLE_COPY
        assert len(app.sent) == sent
        assert app.controller.run_state.status.value == "blocked"
        await _send(app, "One more?")
        _assert_traced_as_sent(app, every_request=False)


@pytest.mark.usefixtures("shut_down_console_controllers")
async def test_resend_of_a_turn_without_a_reply_is_traced(tmp_path, monkeypatch):
    """Resend re-runs a broken turn from its user message through Continue's
    body, so its call is traced like a Continue of that user; Resend of a
    failed reply is Retry's and stays out of this test."""
    from tldw_chatbook.Chat.console_turn_resend import resend_turn

    async with _console(tmp_path, monkeypatch) as app:
        await _send(app, "Hello")
        await _send(app, "And now?")
        app.store.delete_message(_last(app, "assistant").id)
        before = _calls(app)

        result = await resend_turn(app.controller, _last(app, "user").id)

        assert result.accepted
        assert [call[:2] for call in _calls(app)[len(before) :]] == [
            ("agent_first", "complete")
        ]
        _assert_traced_as_sent(app)
        await _send(app, "One more?")
        _assert_traced_as_sent(app)


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize(
    "steps",
    [("continue", "continue"), ("continue", "regenerate")],
    ids="-".join,
)
async def test_actions_in_a_row(tmp_path, monkeypatch, steps):
    """A Continue of a continued reply, a Regenerate of one (its request also
    ends with the instruction), and repeated actions."""
    async with _console(tmp_path, monkeypatch, mixins=True) as app:
        await _send(app, "Hello")
        for action in steps:
            before = _calls(app)
            await _act(app, action)
            assert [call[:2] for call in _calls(app)[len(before) :]] == [
                ("agent_first", "complete")
            ]
            _assert_traced_as_sent(app)
        await _send(app, "One more?")
        _assert_traced_as_sent(app)


@pytest.mark.usefixtures("shut_down_console_controllers")
async def test_an_action_that_calls_a_tool(tmp_path, monkeypatch):
    """A Continue's run goes on with a tool-loop call of the same turn, which
    carries the continued reply after the user."""
    action = "continue"
    from Tests.Chat.test_console_failed_call_retry_ownership import (
        _NATIVE_TOOL_CALL,
    )

    replies = []
    async with _console(tmp_path, monkeypatch, hosted=True, replies=replies) as app:
        await _send(app, "Hello")
        before = _calls(app)
        replies.append(_NATIVE_TOOL_CALL)

        await _act(app, action)

        assert [call[:2] for call in _calls(app)[len(before) :]] == [
            ("agent_first", "complete"),
            ("tool_loop", "complete"),
        ]
        assert "tool" in [row["role"] for row in app.wire()]
        _assert_traced_as_sent(app)
        await _send(app, "One more?")
        _assert_traced_as_sent(app)


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize("mixins", [False, True], ids=["", "mixins"])
@pytest.mark.parametrize("plain_path", [False, True], ids=["agent", "plain_path"])
@pytest.mark.parametrize("action", ACTIONS)
async def test_after_a_failed_action_the_next_message_is_sent(
    tmp_path, monkeypatch, action, plain_path, mixins
):
    """The provider fails the action's reply; the next message still goes out.

    A failed Regenerate leaves the original reply on the path, and a failed
    Continue or Edit & resend leaves its empty failed reply, which the next
    request skips. With mix-ins the action's user was a transform, so the
    next request restores its saved source, then skips the failed reply.
    """
    from tldw_chatbook.Provider_Contract import ChatProviderError

    replies = []
    async with _console(
        tmp_path,
        monkeypatch,
        hosted=True,
        plain_path=plain_path,
        mixins=mixins,
        replies=replies,
    ) as app:
        await _send(app, "Hello")
        await _send(app, "And now?")
        before = _calls(app)
        outage = ChatProviderError(
            provider="openai", message="fixture outage", status_code=503
        )
        replies.extend([outage] * 3)

        await _act(app, action)

        failed = _calls(app)[len(before) :]
        assert failed and {call[1] for call in failed} == {"error"}
        replies.clear()

        await _send(app, "One more?")

        assert app.reservation_errors == []
        assert _calls(app)[-1][1] == "complete"
        _assert_traced_as_sent(app, every_request=False)


@pytest.mark.usefixtures("shut_down_console_controllers")
async def test_capture_off_actions_stay_untraced(tmp_path, monkeypatch):
    """In a chat with Capture off nothing changes: the actions send without a
    call."""
    async with _console(tmp_path, monkeypatch) as app:
        _chat_capture_off(app)
        _one_time_capture(app, None)  # the harness arms Capture On for one send
        await _send(app, "Hello")
        await _send(app, "And now?")
        sent = len(app.sent)
        for action in ACTIONS:
            result = await _act(app, action)
            assert result.accepted
        assert len(app.sent) == sent + 3
        assert _calls(app) == []


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize("action", ACTIONS)
async def test_an_action_uses_up_the_one_time_capture_choice(
    tmp_path, monkeypatch, action
):
    """A one-time Capture choice covers one send: the action that honoured it
    uses it up, as a normal send would, so the next plain send is back to the
    chat's own capture mode (here On)."""
    async with _console(tmp_path, monkeypatch, project=False) as app:
        await _send(app, "Hello")
        await _send(app, "And now?")
        _one_time_capture(app, False)
        before = _calls(app)

        await _act(app, action)

        assert _calls(app) == before, "the one-time choice (Off) was honoured"
        assert _next_capture(app) is None
        await _send(app, "One more?")
        assert [call[:2] for call in _calls(app)[len(before) :]] == [
            ("agent_first", "complete")
        ]


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize("action", ACTIONS)
async def test_a_one_time_capture_on_choice_traces_an_action_in_a_capture_off_chat(
    tmp_path, monkeypatch, action
):
    """In a chat with Capture off, a one-time Capture On traces the action and
    is used up; the next send is not traced."""
    async with _console(tmp_path, monkeypatch) as app:
        await _send(app, "Hello")
        await _send(app, "And now?")
        _chat_capture_off(app)
        _one_time_capture(app, True)
        before = _calls(app)

        await _act(app, action)

        assert [call[:2] for call in _calls(app)[len(before) :]] == [
            ("agent_first", "complete")
        ]
        assert _next_capture(app) is None
        traced = _calls(app)
        await _send(app, "One more?")
        assert _calls(app) == traced


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize("action", ["edit", "regenerate"])
async def test_an_action_sent_with_capture_off_leaves_a_one_time_capture_on_choice(
    tmp_path, monkeypatch, action
):
    """An action that sends the pinned prefill keeps Capture Off whatever the
    choice (TASK-42583), so a one-time Capture On waits for the next send."""
    async with _console(tmp_path, monkeypatch, project=False) as app:
        await _send(app, "Hello")
        await _send(app, "And now?")
        app.store.set_session_pinned_prefill(app.session.id, "Sure:")
        _chat_capture_off(app)
        _one_time_capture(app, True)
        before, sent = _calls(app), len(app.sent)

        await _act(app, action)

        assert len(app.sent) == sent + 1
        assert _calls(app) == before
        assert _next_capture(app) is True


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize("action", ACTIONS)
async def test_a_capture_off_edit_after_a_traced_action_keeps_the_next_sends(
    tmp_path, monkeypatch, action
):
    """ADR-337: a Capture Off Edit & resend, then a captured send, is
    unchanged. Here the Edit replaces the user row a traced action
    re-recorded, so the next sends prove an ordinary rewritten tail."""
    async with _console(tmp_path, monkeypatch, project=False) as app:
        await _send(app, "Hello")
        await _send(app, "And now?")
        await _act(app, action)
        _one_time_capture(app, False)
        before = _calls(app)

        await _act(app, "edit")

        assert _calls(app) == before
        for text in ("One more?", "And again?"):
            await _send(app, text)
            _assert_traced_as_sent(app, every_request=False)


@pytest.mark.usefixtures("shut_down_console_controllers")
async def test_a_send_after_switching_back_from_a_traced_edit(tmp_path, monkeypatch):
    """Back on the message the Edit & resend replaced, the next send's
    history is the earlier branch: an ordinary rewritten tail."""
    async with _console(tmp_path, monkeypatch, project=False) as app:
        await _send(app, "Hello")
        await _send(app, "And now?")
        original = _last(app, "assistant")
        await _act(app, "edit")

        app.store.set_active_leaf(app.session.id, original.id)

        await _send(app, "One more?")
        _assert_traced_as_sent(app, every_request=False)
        assert "And now?" in json.dumps(app.wire())


@pytest.mark.usefixtures("shut_down_console_controllers")
async def test_a_temporary_chat_with_capture_on_refuses_before_any_row(
    tmp_path, monkeypatch
):
    """ADR-337 decision 15: no durable call before Save, so each action is
    refused with copy before it creates a reply (or an edited message); only
    the usual refusal note is added."""
    from tldw_chatbook.Chat.console_action_capture import TEMPORARY_CAPTURE_COPY

    async with _console(tmp_path, monkeypatch) as app:
        await _send(app, "Hello")
        monkeypatch.setattr(
            app.store, "session_is_ephemeral", lambda _session_id: True
        )

        def turns():
            return [
                row.id
                for row in app.store.all_messages_for_session(app.session.id)
                if row.role.value != "system"
            ]

        rows = turns()
        sent = len(app.sent)
        for action in ACTIONS:
            result = await _act(app, action)

            assert not result.accepted
            assert TEMPORARY_CAPTURE_COPY in result.visible_copy
            assert len(app.sent) == sent
            assert turns() == rows
            assert _last(app, "system").content == TEMPORARY_CAPTURE_COPY


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize("action", ["edit", "regenerate", "continue_earlier"])
async def test_a_temporary_chat_sends_an_action_that_keeps_capture_off(
    tmp_path, monkeypatch, action
):
    """Only an action that would be traced asks for a saved chat: one that
    sends the pinned prefill, or a Continue of an earlier message, sends with
    capture off as before."""
    async with _console(tmp_path, monkeypatch, project=False) as app:
        await _send(app, "Hello")
        await _send(app, "And now?")
        app.store.set_session_pinned_prefill(app.session.id, "Sure:")
        monkeypatch.setattr(
            app.store, "session_is_ephemeral", lambda _session_id: True
        )
        before, sent = _calls(app), len(app.sent)

        if action == "continue_earlier":
            first = next(
                row
                for row in app.store.messages_for_session(app.session.id)
                if row.role.value == "assistant"
            )
            result = await app.controller.continue_from_message(first.id)
        else:
            result = await _act(app, action)

        assert result.accepted
        assert len(app.sent) == sent + 1
        assert _calls(app) == before


def _refuse_next_reservation(monkeypatch, *, after=0):
    """The trace service refuses one call's surface, as it does in production;
    ``after`` calls are planned first."""
    from tldw_chatbook.Chat.console_trace_service import ConsoleTraceService

    prepare = ConsoleTraceService.prepare_current_surface_delta
    seen = []

    def refuse(self, *args, **kwargs):
        seen.append(None)
        if len(seen) <= after:
            return prepare(self, *args, **kwargs)
        monkeypatch.setattr(ConsoleTraceService, "prepare_current_surface_delta", prepare)
        raise ValueError("unsupported_surface_change")

    monkeypatch.setattr(ConsoleTraceService, "prepare_current_surface_delta", refuse)


def _refuse_next_binding(monkeypatch):
    """The dispatch binding fails before its commit; the reservation stays,
    as for a real binding recheck or saved-value mismatch."""
    from tldw_chatbook.Chat import console_trace_service

    original = console_trace_service.build_verified_surface_delta

    def refuse(*args, **kwargs):
        monkeypatch.setattr(console_trace_service, "build_verified_surface_delta", original)
        raise ValueError("fixture_binding_refusal")

    monkeypatch.setattr(console_trace_service, "build_verified_surface_delta", refuse)


def _transcript(app):
    """The active branch, and every saved row, by id and content."""
    session = app.session.id
    return (
        [(row.id, row.content) for row in app.store.messages_for_session(session)],
        sorted(row.id for row in app.store.all_messages_for_session(session)),
    )


def _trajectory_kinds(app):
    conversation = next(
        row for row in app.store.sessions() if row.id == app.session.id
    ).persisted_conversation_id
    return [row.event_kind for row in app.db.get_trajectory_rows(conversation)]


def _skipped_skill_note(monkeypatch, controller):
    """The action's skill substitution skips an embedded skill, so the body
    appends its transcript-only note before streaming."""
    substitute = controller._apply_skill_substitution

    async def with_note(*args, **kwargs):
        rows, refuse, notes, bindings, block = await substitute(*args, **kwargs)
        return rows, refuse, (*notes, "Skill fixture was skipped."), bindings, block

    monkeypatch.setattr(controller, "_apply_skill_substitution", with_note)


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize(
    ("action", "plain_path", "where", "mixins"),
    [
        pytest.param(
            action,
            plain,
            where,
            mixins,
            id=f"{action}-{'plain_path' if plain else 'agent'}-{where}"
            + ("-mixins" if mixins else ""),
        )
        for action, plain, where, mixins in (
            *(
                (action, plain, where, False)
                for action in ACTIONS
                for plain in (False, True)
                for where in ("reservation", "binding")
            ),
            ("edit", False, "reservation", True),
            ("regenerate", True, "binding", True),
        )
    ],
)
async def test_a_refused_action_leaves_the_chat_as_it_was(
    tmp_path, monkeypatch, action, plain_path, where, mixins
):
    """Owner decision 2026-11-26: the trace refuses the action's own call
    before anything is sent (its reservation, or its dispatch binding, whose
    reserved call is then marked not dispatched), so the action is undone.
    Its empty reply (and an Edit & resend's edited message), the skipped
    skill note it added, and a citation repair's original-attempt preview it
    would clear are as before; the branch before it is active; the one-time
    choice is still armed; the copy says why. Trying the action again, then
    the next message, are sent and traced as after no action."""
    from tldw_chatbook.Chat.console_action_capture import (
        ACTION_NOT_SENT_COPY,
        EDIT_NOT_SENT_COPY,
    )

    async with _console(
        tmp_path, monkeypatch, plain_path=plain_path, mixins=mixins
    ) as app:
        controller = app.controller
        await _send(app, "Hello")
        await _send(app, "And now?")
        _one_time_capture(app, True)
        replaced = _last(app, "user" if action == "edit" else "assistant").id
        controller._remember_original_attempt(replaced, "fixture original")
        before, sent, kinds = _transcript(app), len(app.sent), _trajectory_kinds(app)
        calls = _calls(app)
        _skipped_skill_note(monkeypatch, controller)
        (_refuse_next_binding if where == "binding" else _refuse_next_reservation)(
            monkeypatch
        )

        result = await _act(app, action)

        copy = EDIT_NOT_SENT_COPY if action == "edit" else ACTION_NOT_SENT_COPY
        assert app.reservation_errors == (
            ["unsupported_surface_change"] if where == "reservation" else []
        )
        assert not result.accepted
        assert result.visible_copy == controller.run_state.visible_copy == copy
        assert len(app.sent) == sent
        assert [call[:2] for call in _calls(app)[len(calls) :]] == (
            [] if where == "reservation" else [(None, "not_dispatched")]
        )
        assert _transcript(app) == before
        assert _next_capture(app) is True
        assert controller._original_attempts.get(replaced) == "fixture original"
        assert "message_edited" not in _trajectory_kinds(app)[len(kinds) :]
        app.reservation_errors.clear()
        monkeypatch.setattr(
            controller,
            "_apply_skill_substitution",
            type(controller)._apply_skill_substitution.__get__(controller),
        )

        again = await _act(app, action)

        assert again.accepted
        _assert_traced_as_sent(app, every_request=False)
        await _send(app, "One more?")
        _assert_traced_as_sent(app, every_request=False)


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize("plain_path", [False, True], ids=["agent", "plain_path"])
@pytest.mark.parametrize("refused", [*ACTIONS, "send_then_cancel"])
async def test_after_a_never_sent_call_the_next_message_is_sent(
    tmp_path, monkeypatch, refused, plain_path
):
    """A call settled not dispatched before it bound a row (an action the
    trace refused at binding, undone; or a send whose trace pause was
    canceled) reached no provider and changed no surface, so it ends no
    turn: the next message is sent and traced."""
    async with _console(tmp_path, monkeypatch, plain_path=plain_path) as app:
        await _send(app, "Hello")
        await _send(app, "And now?")
        _refuse_next_binding(monkeypatch)
        if refused == "send_then_cancel":
            await app.controller.submit_draft("Refused?", session_id=app.session.id)
            preparation = app.controller.trace_call_recovery_preparation()
            app.controller.cancel_library_preparation(preparation.preparation_id)
        else:
            assert not (await _act(app, refused)).accepted
        assert _calls(app)[-1][:2] == (None, "not_dispatched")

        await _send(app, "One more?")

        _assert_traced_as_sent(app, every_request=False)


def test_the_kept_reply_copy_names_a_regenerate_s_earlier_reply():
    from tldw_chatbook.Chat.console_action_capture import (
        TRACE_REFUSED_COPY,
        kept_reply_copy,
    )

    assert kept_reply_copy("edit") == kept_reply_copy("continue") == TRACE_REFUSED_COPY
    assert kept_reply_copy("regenerate") == (
        "Trace capture could not be saved, so the regenerated reply stopped. "
        "The earlier reply is shown."
    )
    assert "[" not in kept_reply_copy("regenerate")


@pytest.mark.usefixtures("shut_down_console_controllers")
async def test_an_undone_action_puts_previews_back_in_their_order(
    tmp_path, monkeypatch
):
    """The citation-repair previews an undone Regenerate cleared go back in
    the order they were in, so the eight-entry cache evicts as before."""
    async with _console(tmp_path, monkeypatch) as app:
        controller = app.controller
        await _send(app, "Hello")
        older = _last(app, "assistant").id
        await _send(app, "And now?")
        replaced = _last(app, "assistant").id
        controller._remember_original_attempt(older, "older")
        controller._remember_original_attempt(replaced, "replaced")
        controller._remember_original_attempt("unrelated", "newest")
        order = list(controller._original_attempts)
        _refuse_next_reservation(monkeypatch)

        result = await _act(app, "regenerate")

        assert not result.accepted
        assert list(controller._original_attempts) == order


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize("action", ACTIONS)
async def test_a_note_the_undo_cannot_remove_leaves_the_action_undone(
    tmp_path, monkeypatch, action
):
    """The reply (and an edited message) is removed first; a skipped-skill
    note whose removal then fails stays off the branch, and the action is
    still undone (no failure row for a reply that is gone, no Regenerate
    event)."""
    from tldw_chatbook.Chat.console_action_capture import (
        ACTION_NOT_SENT_COPY,
        EDIT_NOT_SENT_COPY,
    )

    async with _console(tmp_path, monkeypatch) as app:
        await _send(app, "Hello")
        await _send(app, "And now?")
        before, kinds = _transcript(app), _trajectory_kinds(app)
        _skipped_skill_note(monkeypatch, app.controller)
        _refuse_next_reservation(monkeypatch)
        delete = app.store.delete_message
        deleted = []

        def note_fails(message_id):
            deleted.append(message_id)
            if len(deleted) == 2:
                raise ValueError("fixture note delete failed")
            return delete(message_id)

        monkeypatch.setattr(app.store, "delete_message", note_fails)

        result = await _act(app, action)

        assert result.visible_copy == (
            EDIT_NOT_SENT_COPY if action == "edit" else ACTION_NOT_SENT_COPY
        )
        assert _transcript(app)[0] == before[0]
        assert "message_regenerated" not in _trajectory_kinds(app)[len(kinds) :]


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize("action", ["regenerate", "continue"])
async def test_a_refusal_whose_reservation_state_is_unknown_keeps_the_reply(
    tmp_path, monkeypatch, action
):
    """The trace factory reserves the call and fails after its commit, so the
    gateway's refusal carries no boundary and an unknown reservation. A call
    of the turn was reserved since the action began, so the reply is kept and
    fails (the reserved call is left to startup recovery, as for a canceled
    pause whose reservation is unknown); nothing was sent, so a one-time
    choice stays armed."""
    from tldw_chatbook.Chat.console_action_capture import kept_reply_copy
    from tldw_chatbook.Chat.console_trace_runtime import ConsoleTraceBoundaryFactory

    async with _console(tmp_path, monkeypatch) as app:
        await _send(app, "Hello")
        await _send(app, "And now?")
        _one_time_capture(app, True)
        before, sent = _transcript(app), len(app.sent)
        factory = ConsoleTraceBoundaryFactory.__call__

        def after_commit(self, *args, **kwargs):
            monkeypatch.setattr(ConsoleTraceBoundaryFactory, "__call__", factory)
            factory(self, *args, **kwargs)
            raise RuntimeError("fixture failure after the reservation committed")

        monkeypatch.setattr(ConsoleTraceBoundaryFactory, "__call__", after_commit)

        result = await _act(app, action)

        assert len(app.sent) == sent
        # A kept Regenerate shows its earlier reply again; its copy says so.
        assert result.visible_copy == _last(app, "system").content == (
            kept_reply_copy(action)
        )
        assert _transcript(app) != before
        assert _calls(app)[-1][1] == "reserved"
        assert _next_capture(app) is True


@pytest.mark.usefixtures("shut_down_console_controllers")
async def test_an_edit_whose_stream_raises_still_records_its_edit(
    tmp_path, monkeypatch
):
    """The stream raises (a chat closed mid-action, say): the edit exists, so
    its "message edited" event is still recorded."""
    import asyncio

    async with _console(tmp_path, monkeypatch) as app:
        await _send(app, "Hello")
        kinds = _trajectory_kinds(app)

        async def cancelled(**_kwargs):
            raise asyncio.CancelledError

        monkeypatch.setattr(app.controller, "_stream_assistant_response", cancelled)

        with pytest.raises(asyncio.CancelledError):
            await _act(app, "edit")

        assert "message_edited" in _trajectory_kinds(app)[len(kinds) :]


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize(
    ("write", "action", "plain_path"),
    [
        ("mark", "continue", False),
        ("leaf", "regenerate", True),
        ("delete", "edit", False),
        ("delete", "continue", True),
    ],
)
async def test_an_undo_whose_write_fails_still_settles_the_run(
    tmp_path, monkeypatch, write, action, plain_path
):
    """The undo's own write raises before the reply is removed (a pending
    dispatch, a refused cursor change, a database error): the reply is kept
    on the active branch and fails with the trace copy, the run is settled,
    and, as nothing was sent, a one-time choice stays armed; the tab takes
    the next message."""
    import sqlite3

    from tldw_chatbook.Chat.console_action_capture import kept_reply_copy

    async with _console(tmp_path, monkeypatch, plain_path=plain_path) as app:
        await _send(app, "Hello")
        await _send(app, "And now?")
        _one_time_capture(app, True)
        name, error = {
            "mark": ("mark_message_failed", sqlite3.OperationalError("database is locked")),
            "leaf": ("set_active_leaf", RuntimeError("Conversation cursor change was refused.")),
            "delete": (
                "delete_message",
                ValueError("Resolve pending dispatch before deleting this message."),
            ),
        }[write]
        original = getattr(app.store, name)
        _refuse_next_reservation(monkeypatch)
        stream = app.controller._stream_assistant_response

        async def then_fail_once(**kwargs):
            try:
                return await stream(**kwargs)
            finally:

                def fail(*_args, **_kwargs):
                    monkeypatch.setattr(app.store, name, original)
                    raise error

                monkeypatch.setattr(app.store, name, fail)

        monkeypatch.setattr(app.controller, "_stream_assistant_response", then_fail_once)

        result = await _act(app, action)

        monkeypatch.setattr(app.controller, "_stream_assistant_response", stream)
        monkeypatch.setattr(app.store, name, original)
        # A kept Regenerate shows its earlier reply again; its copy says so.
        assert result.visible_copy == _last(app, "system").content == (
            kept_reply_copy(action)
        )
        assert app.controller.run_state.status.value == "failed"
        assert _next_capture(app) is True
        if action != "regenerate":  # a failed Regenerate restores its original
            reply = _last(app, "assistant")
            assert reply.status == "failed"
            path = app.store.active_path_message_ids(app.session.id)
            assert path[-2:] == [reply.id, _last(app, "system").id]
        following = await app.controller.submit_draft(
            "One more?", session_id=app.session.id
        )
        assert following.accepted
        assert "already running" not in following.visible_copy


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize(
    ("action", "where", "project"),
    [
        ("continue", "reservation", False),
        ("continue", "binding", True),
        ("regenerate", "binding", True),
        ("edit", "binding", True),
    ],
)
async def test_a_refusal_after_the_run_dispatched_keeps_the_reply(
    tmp_path, monkeypatch, action, where, project
):
    """The action's first call is sent and asks for a tool; the trace then
    refuses the tool-loop call (its reservation, or its binding, whose call
    is marked not dispatched). The run reached the provider, so its reply is
    kept and fails with copy that does not claim nothing was sent; the next
    message is sent and traced."""
    from Tests.Chat.test_console_failed_call_retry_ownership import (
        _NATIVE_TOOL_CALL,
    )
    from tldw_chatbook.Chat import console_trace_service
    from tldw_chatbook.Chat.console_action_capture import kept_reply_copy

    replies = []
    async with _console(
        tmp_path, monkeypatch, hosted=True, project=project, replies=replies
    ) as app:
        await _send(app, "Hello")
        await _send(app, "And now?")
        replies.append(_NATIVE_TOOL_CALL)
        before, sent = _transcript(app), len(app.sent)
        if where == "binding":
            bind = console_trace_service.build_verified_surface_delta
            bound = []

            def second_refused(*args, **kwargs):
                bound.append(None)
                if len(bound) < 2:
                    return bind(*args, **kwargs)
                monkeypatch.setattr(
                    console_trace_service, "build_verified_surface_delta", bind
                )
                raise ValueError("fixture_binding_refusal")

            monkeypatch.setattr(
                console_trace_service, "build_verified_surface_delta", second_refused
            )
        else:
            _refuse_next_reservation(monkeypatch, after=1)

        result = await _act(app, action)

        assert len(app.sent) == sent + 1
        # A kept Regenerate shows its earlier reply again; its copy says so.
        assert result.visible_copy == _last(app, "system").content == (
            kept_reply_copy(action)
        )
        assert "not sent" not in kept_reply_copy(action)
        assert _transcript(app) != before
        if where == "binding":
            assert _calls(app)[-1][:2] == (None, "not_dispatched")
        app.reservation_errors.clear()
        await _send(app, "One more?")
        _assert_traced_as_sent(app, every_request=False)


@pytest.mark.usefixtures("shut_down_console_controllers")
async def test_the_undo_reads_only_the_actions_own_turn(tmp_path, monkeypatch):
    """A call another turn (or chat) dispatches during the action does not
    count as the action's; a call of its own turn reserved since it began
    does. The check compares call ids, not ledger rowids, which a purge can
    reuse."""
    from dataclasses import replace

    from tldw_chatbook.Chat import console_action_capture as capture

    async with _console(tmp_path, monkeypatch) as app:
        await _send(app, "Hello")
        undo = capture._Undo(
            root_id="unused",
            previous_leaf_id=None,
            note_ids=(),
            conversation_id=next(
                row for row in app.store.sessions() if row.id == app.session.id
            ).persisted_conversation_id,
            turn_id=app.store.get_message(_last(app, "user").id).persisted_message_id,
            calls_before=None,
            copy=capture.ACTION_NOT_SENT_COPY,
            kept_copy=capture.TRACE_REFUSED_COPY,
        )
        undo = replace(undo, calls_before=capture._turn_calls(app.controller, undo))

        await _send(app, "And now?")

        assert capture._since(app.controller, undo, dispatched=True) is False
        assert (
            capture._since(
                app.controller, replace(undo, calls_before=frozenset()), dispatched=True
            )
            is True
        )


def test_the_undo_and_the_turn_boundary_reads_use_their_indexes(tmp_path):
    """These reads run on the UI loop or on every send's planning, so each
    must search an index on a database that never ran ANALYZE (CLAUDE.md):
    the turn's calls through the owner (idx_console_trace_calls_owner_order)
    and the latest boundary by segment (idx_console_trace_events_segment_
    order) with a correlated call lookup by primary key. Negative control:
    the earlier forms scan console_trace_calls."""
    from tldw_chatbook.Chat.console_action_capture import TURN_CALLS_SQL
    from tldw_chatbook.Chat.console_trace_action_calls import APPENDED_IN_RUN_SQL
    from tldw_chatbook.Chat.console_trace_rewritten_tail import UNTRACED_REPLY_SQL
    from tldw_chatbook.Chat.console_trace_redispatch import (
        _ACTIVE_LEAF_SQL,
        _APPENDED_UNDER_SQL,
        _SAVED_MESSAGE_SQL,
        _SEGMENT_ROWS_SQL,
    )
    from tldw_chatbook.Chat.console_trace_repository import ConsoleTraceRepository
    from tldw_chatbook.Chat.console_trace_rewritten_tail import history_parents
    from tldw_chatbook.Chat.console_trace_settlement import (
        ConsoleTraceSettlementCoordinator,
    )
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

    database = CharactersRAGDB(tmp_path / "plans.sqlite", "plans")
    try:
        cursor = database.get_connection().cursor()
        assert (
            cursor.execute(
                "SELECT 1 FROM sqlite_master WHERE name = 'sqlite_stat1'"
            ).fetchone()
            is None
        )

        def plan(sql, params):
            return " | ".join(
                str(row[-1])
                for row in cursor.execute("EXPLAIN QUERY PLAN " + sql, params)
            )

        turn = plan(TURN_CALLS_SQL + " AND c.dispatch_started_at IS NOT NULL", ("a", "b"))
        unresolved = plan(
            ConsoleTraceRepository.UNRESOLVED_CALL_SQL, ("o", "t", "a", "b", "c", "d")
        )
        appended = plan(_APPENDED_UNDER_SQL, ("s", 1, 9))
        rows = plan(_SEGMENT_ROWS_SQL, ("s", 1, 9))
        saved = plan(_SAVED_MESSAGE_SQL, ("m", "c"))
        # The re-record of a turn's reads (ADR-337 amendment 2026-11-30).
        appended_in_run = plan(APPENDED_IN_RUN_SQL, ("s", 1, None, None))
        untraced = plan(UNTRACED_REPLY_SQL, ("t", "c", "t", "r"))
        assert appended_in_run == (
            "SEARCH console_trace_events USING INDEX "
            "idx_console_trace_events_segment_order (segment_id=? AND sequence>?)"
        )
        assert "SCAN" not in untraced
        assert "(semantic_revision_id=?)" in untraced
        assert "sqlite_autoindex_console_trace_calls_1 (call_id=?)" in untraced
        # The turn's artifact-linked calls, through the latest call's owner.
        assert (
            "SEARCH c USING INDEX idx_console_trace_calls_owner_order "
            "(owner_id=? AND turn_id=?)"
        ) in untraced
        assert "SCAN c" in plan(
            UNTRACED_REPLY_SQL.replace(
                "c.owner_id = (SELECT owner_id FROM console_trace_calls"
                " WHERE call_id = ?)\n     AND ",
                "",
            ),
            ("t", "t", "r"),
        )
        leaf = plan(_ACTIVE_LEAF_SQL, ("c",))
        unknown = plan(
            ConsoleTraceSettlementCoordinator.UNKNOWN_DELIVERIES_SQL, ("a", "b")
        )
        boundary = plan(
            ConsoleTraceRepository.latest_sent_call_boundary_sql(), ("s", None, None)
        )

        assert "idx_console_trace_calls_owner_order (owner_id=? AND turn_id=?)" in turn
        assert "SCAN" not in turn
        # A Retry's reads (ADR-337 amendment 2026-11-29).
        for read in (unresolved, unknown):
            assert (
                "idx_console_trace_calls_owner_order (owner_id=? AND turn_id=?)"
                in read
            )
        assert "SCAN" not in unresolved + appended + unknown + rows + saved + leaf
        # From the segment's events, read once, to the rows: not per row.
        assert appended.startswith(
            "SEARCH e USING INDEX idx_console_trace_events_segment_order (segment_id=?)"
        )
        assert "surface_nodes_1 (node_id=?)" in appended
        assert "(segment_id=? AND sequence>? AND sequence<?)" in rows
        assert "(conversation_id=? AND id=?)" in saved
        # Every captured rewritten tail: its rows by id, not the chat per row.
        chat = database.add_conversation({"title": "plans"})
        first = database.add_message(
            {"conversation_id": chat, "sender": "user", "content": "x"}
        )
        second = database.add_message(
            {
                "conversation_id": chat,
                "sender": "assistant",
                "content": "y",
                "parent_message_id": first,
            }
        )
        read = []
        database.get_connection().set_trace_callback(read.append)
        assert history_parents(cursor, chat, (second,)) == {second: first}
        database.get_connection().set_trace_callback(None)
        for statement in read:
            for step in plan(statement, ()).split(" | "):
                assert step.startswith("SEARCH messages USING")
                assert "(conversation_id=? AND id=?)" in step
        assert len(read) == 2
        assert "idx_console_trace_events_segment_order (segment_id=?)" in boundary
        assert "CORRELATED" in boundary
        assert "SCAN console_trace_calls" not in boundary
        assert "SCAN" in plan(
            "SELECT call_id FROM console_trace_calls WHERE turn_id = ?", ("b",)
        )
        assert "SCAN console_trace_calls" in plan(
            "SELECT 1 FROM console_trace_events WHERE call_id NOT IN (SELECT call_id"
            " FROM console_trace_calls WHERE state = 'not_dispatched')",
            (),
        )
    finally:
        database.close()


@pytest.mark.parametrize(
    "field", ["thinking", "opaque_thinking_json", "tool_output_full", "tool_diff"]
)
def test_a_reply_with_any_saved_part_is_not_undone(field):
    from types import SimpleNamespace

    from tldw_chatbook.Chat import console_action_capture as capture

    reply = SimpleNamespace(
        content="",
        image_data=None,
        attachments=(),
        provider_continuation=None,
        thinking=None,
        opaque_thinking_json=None,
        tool_output_full=None,
        tool_diff=None,
    )
    controller = SimpleNamespace(store=SimpleNamespace(get_message=lambda _id: reply))
    assert capture._holds_nothing(controller, "reply")
    setattr(reply, field, ("a", "b", "c") if field == "tool_diff" else "x")
    assert not capture._holds_nothing(controller, "reply")


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize("failure", ["mixins", "request"])
async def test_an_action_whose_request_cannot_be_built_fails_visibly(
    tmp_path, monkeypatch, failure
):
    """Before dispatch the action's mix-ins cannot be composed (refused as
    the reply path refuses them), or its trace request cannot be frozen (the
    action is undone): nothing is sent, the copy says why, a one-time choice
    stays armed, no run stays open, and the next send goes out."""
    from tldw_chatbook.Chat import console_action_capture, console_prepared_request
    from tldw_chatbook.Chat.console_action_capture import (
        ACTION_NOT_SENT_COPY,
        MIXIN_UNAVAILABLE_COPY,
    )
    from tldw_chatbook.Chat.console_prompt_mixin_models import (
        MixinSnapshotUnavailableError,
    )

    async with _console(tmp_path, monkeypatch, mixins=True) as app:
        await _send(app, "Hello")
        module, name, error = (
            (
                console_prepared_request,
                "compose_current_mixin_messages",
                MixinSnapshotUnavailableError("mixin_anchor_unavailable"),
            )
            if failure == "mixins"
            else (console_action_capture, "_trace_request", ValueError("fixture"))
        )
        original = getattr(module, name)

        def fail_once(*_args, **_kwargs):
            monkeypatch.setattr(module, name, original)
            raise error

        monkeypatch.setattr(module, name, fail_once)
        _one_time_capture(app, True)
        before, sent = _transcript(app), len(app.sent)

        result = await _act(app, "regenerate")

        assert len(app.sent) == sent
        assert result.visible_copy == (
            MIXIN_UNAVAILABLE_COPY if failure == "mixins" else ACTION_NOT_SENT_COPY
        )
        assert app.controller.run_state.status.value == "blocked"
        assert _next_capture(app) is True, "nothing was sent"
        if failure == "request":
            assert _transcript(app) == before
        await _send(app, "One more?")
        _assert_traced_as_sent(app, every_request=False)


# --- Hard negatives: each new rule refuses what it does not name -----------


from Tests.Chat.test_console_trace_runtime import (  # noqa: E402
    _semantic_request,
)
from Tests.Chat.test_console_trace_runtime import (  # noqa: E402
    make_database as _make_database_fixture,
)
from Tests.Chat.test_console_trace_runtime import (  # noqa: E402
    make_gateway as _make_gateway_fixture,
)

make_database = _make_database_fixture
make_gateway = _make_gateway_fixture


def _message(database, conversation, content, *, sender="user", parent=None):
    """Save one message under ``parent`` and return (id, saved descriptor)."""
    from tldw_chatbook.Chat.console_trace_provenance import (
        SavedRevisionTraceProvenance,
    )

    message_id = database.add_message(
        {
            "conversation_id": conversation,
            "sender": sender,
            "content": content,
            "parent_message_id": parent,
        }
    )
    with database.transaction() as cursor:
        (revision,) = cursor.execute(
            "SELECT revision_id FROM console_trace_semantic_revisions "
            "WHERE source_message_id = ? ORDER BY revision_sequence DESC LIMIT 1",
            (message_id,),
        ).fetchone()
    return message_id, SavedRevisionTraceProvenance(str(revision))


@pytest.fixture
def ledger(tmp_path, make_database, make_gateway):
    """A trace factory behind a real gateway; the provider is faked."""
    from types import SimpleNamespace

    from tldw_chatbook.Chat.console_provider_gateway import (
        ConsoleProviderResolution,
    )
    from tldw_chatbook.Chat.console_trace_models import (
        FrozenTracePolicy,
        new_opaque_id,
    )
    from tldw_chatbook.Chat.console_trace_provenance import (
        ConsoleTraceCaptureMode,
        ProviderArtifactTraceProvenance,
        TraceProvenanceSource,
    )
    from tldw_chatbook.Chat.console_trace_runtime import ConsoleTraceBoundaryFactory

    database = make_database(tmp_path / "actions.sqlite", "actions")
    conversation = database.add_conversation({"title": "actions"})
    policy = FrozenTracePolicy(new_opaque_id(), "credentials-v1", False, None)
    factory = ConsoleTraceBoundaryFactory(database)
    refusals, asked = [], []

    def boundary(*args, **kwargs):
        try:
            return factory(*args, **kwargs)
        except Exception as exc:
            refusals.append(str(exc))
            raise

    def provider(**kwargs):
        asked.append(kwargs["messages_payload"])
        return {"choices": [{"message": {"content": "answered"}}]}

    gateway = make_gateway(
        chat_api_call_fn=provider,
        trace_call_boundary_factory=boundary,
        safe_error_copy=lambda _provider, _exc: "fixture provider failure",
    )
    resolution = ConsoleProviderResolution(
        ready=True,
        provider="deepseek",
        execution_key="deepseek",
        model="deepseek-chat",
        base_url="https://api.deepseek.com",
        api_key="fixture",
        streaming=False,
    )

    async def send(route, pairs):
        request = _semantic_request(
            [row for row, _ in pairs], [item for _, item in pairs], policy, route=route
        )
        return [
            item
            async for item in gateway.stream_chat(
                resolution,
                request,
                route=route,
                capture_mode=ConsoleTraceCaptureMode.CAPTURE_ON,
            )
        ]

    async def send_agent(route, pairs, *, action=None):
        """An agent run's first call, naming ``action`` as the bridge does."""
        from tldw_chatbook.Chat.console_prepared_request import build_console_request
        from tldw_chatbook.Chat.console_trace_provenance import (
            request_route_provenance,
        )

        actor, chain = new_opaque_id(), new_opaque_id()
        request = build_console_request(
            [row for row, _ in pairs],
            message_provenance=tuple(item for _, item in pairs),
            memory_provenance=(),
            mandatory_provenance=(),
            tool_provenance=(),
            metadata_provenance=(
                request_route_provenance(
                    route, actor_id=actor, chain_id=chain, action=action
                ),
            ),
            capture_policy=policy,
            capture_mode=ConsoleTraceCaptureMode.CAPTURE_ON,
        )
        return [
            item
            async for item in gateway.stream_chat(
                resolution,
                request,
                route=route,
                route_actor_id=actor,
                route_chain_id=chain,
                capture_mode=ConsoleTraceCaptureMode.CAPTURE_ON,
            )
        ]

    def instruction(content="Continue and extend the selected message."):
        return {"role": "user", "content": content}, ProviderArtifactTraceProvenance(
            TraceProvenanceSource.ACTIVE_REQUEST, policy
        )

    return SimpleNamespace(
        database=database,
        conversation=conversation,
        policy=policy,
        send=send,
        send_agent=send_agent,
        refusals=refusals,
        asked=asked,
        instruction=instruction,
        message=lambda *args, **kwargs: _message(database, conversation, *args, **kwargs),
        calls=lambda: [
            row[0]
            for row in database.get_connection()
            .execute("SELECT route_identity FROM console_trace_calls ORDER BY rowid")
            .fetchall()
        ],
    )


@pytest.mark.parametrize(
    "shape",
    [
        "valid",
        "reply_from_another_turn",
        "user_row_as_reply",
        "no_reply_before_instruction",
        "fresh_route",
    ],
)
async def test_a_continue_is_admitted_only_after_its_own_turns_reply(ledger, shape):
    """The Continue rules, one shape each, below the controller.

    A Continue's request ends with an instruction after the saved replies it
    extends, which must lead directly back to the user its call belongs to.
    A reply from another branch, a user row where a reply goes, an
    instruction with no reply before it, or the same rows on a route that
    names no action are refused before the provider is asked.
    """
    from tldw_chatbook.Chat.console_trace_errors import TraceCallPersistenceError
    from tldw_chatbook.Chat.console_trace_provenance import ConsoleRequestRoute

    hello_id, hello = ledger.message("hello")
    assert await ledger.send(
        ConsoleRequestRoute.FRESH, [({"role": "user", "content": "hello"}, hello)]
    ) == ["answered"]
    other_id, _other = ledger.message("elsewhere")
    parent = other_id if shape == "reply_from_another_turn" else hello_id
    reply_role = "user" if shape == "user_row_as_reply" else "assistant"
    _, reply = ledger.message("partial", sender=reply_role, parent=parent)
    rows = [({"role": "user", "content": "hello"}, hello)]
    if shape != "no_reply_before_instruction":
        rows.append(({"role": reply_role, "content": "partial"}, reply))
    rows.append(ledger.instruction())
    route = (
        ConsoleRequestRoute.FRESH if shape == "fresh_route" else ConsoleRequestRoute.CONTINUE
    )
    asked = len(ledger.asked)

    if shape == "valid":
        assert await ledger.send(route, rows) == ["answered"]
        assert ledger.calls() == ["fresh", "continue"]
        return
    with pytest.raises(TraceCallPersistenceError):
        await ledger.send(route, rows)
    assert len(ledger.asked) == asked
    assert ledger.calls() == ["fresh"]


@pytest.mark.parametrize(
    ("route", "action", "content", "admitted"),
    [
        ("continue", None, None, True),
        ("regenerate", None, None, True),
        ("agent_first", "continue", None, True),
        ("edit", None, None, False),
        ("agent_first", "edit", None, False),
        ("continue", None, "A question the user never saved", False),
        ("agent_first", "continue", "A question the user never saved", False),
        ("agent_first", "edit", "A question the user never saved", False),
        ("agent_first", None, "A question the user never saved", False),
    ],
    ids=lambda value: str(value),
)
async def test_a_continue_step_back_needs_its_action_and_instruction(
    ledger, route, action, content, admitted
):
    """Only a Continue, or a Regenerate of a continued reply, steps back from
    a trailing instruction to the user its replies answer, and only when that
    row is Console's instruction. An Edit & resend's rows never end that way,
    and on the agent path the action the call names grants nothing by
    itself: an unsaved user row after a saved reply is refused."""
    from tldw_chatbook.Chat.console_trace_errors import TraceCallPersistenceError
    from tldw_chatbook.Chat.console_trace_provenance import ConsoleRequestRoute

    agent = route == "agent_first"
    send = ledger.send_agent if agent else ledger.send
    first = ConsoleRequestRoute.AGENT_FIRST if agent else ConsoleRequestRoute.FRESH
    hello_id, hello = ledger.message("hello")
    await send(first, [({"role": "user", "content": "hello"}, hello)])
    _, reply = ledger.message("partial", sender="assistant", parent=hello_id)
    rows = [
        ({"role": "user", "content": "hello"}, hello),
        ({"role": "assistant", "content": "partial"}, reply),
        ledger.instruction(content) if content else ledger.instruction(),
    ]
    named = None if action is None else ConsoleRequestRoute(action)
    call = (
        (lambda: send(first, rows, action=named))
        if agent
        else (lambda: send(ConsoleRequestRoute(route), rows))
    )
    asked = len(ledger.asked)

    if admitted:
        assert await call() == ["answered"]
        return
    with pytest.raises(TraceCallPersistenceError):
        await call()
    assert len(ledger.asked) == asked


def test_the_trace_rule_names_the_controllers_continue_instruction():
    from tldw_chatbook.Chat.console_chat_controller import (
        CONSOLE_CONTINUE_INSTRUCTION,
    )
    from tldw_chatbook.Chat.console_trace_action_calls import CONTINUE_INSTRUCTION

    assert CONTINUE_INSTRUCTION == CONSOLE_CONTINUE_INSTRUCTION


@pytest.mark.parametrize("agent", [False, True], ids=["plain_route", "agent_run"])
@pytest.mark.parametrize("anchored", [True, False], ids=["anchored", "unanchored"])
async def test_an_edit_replaces_only_a_branch_off_its_retained_rows(
    ledger, anchored, agent
):
    """An Edit & resend's call re-records its turn from the edited user, which
    must hang off the last retained row; a one-row replacement needs that
    proof too. On the agent path the earlier calls leave a surface checkpoint
    for the route, so only the proof refuses the stray branch."""
    from tldw_chatbook.Chat.console_trace_errors import TraceCallPersistenceError
    from tldw_chatbook.Chat.console_trace_provenance import ConsoleRequestRoute

    send = ledger.send_agent if agent else ledger.send
    first = ConsoleRequestRoute.AGENT_FIRST if agent else ConsoleRequestRoute.FRESH
    hello_id, hello = ledger.message("hello")
    await send(first, [({"role": "user", "content": "hello"}, hello)])
    answer_id, answer = ledger.message("answered", sender="assistant", parent=hello_id)
    again_id, again = ledger.message("again", parent=answer_id)
    history = [
        ({"role": "user", "content": "hello"}, hello),
        ({"role": "assistant", "content": "answered"}, answer),
    ]
    await send(first, [*history, ({"role": "user", "content": "again"}, again)])
    stray_id, _ = ledger.message("stray")
    _, edited = ledger.message(
        "edited", parent=answer_id if anchored else stray_id
    )
    rows = [*history, ({"role": "user", "content": "edited"}, edited)]
    asked = len(ledger.asked)

    edit = (
        (lambda: send(first, rows, action=ConsoleRequestRoute.EDIT))
        if agent
        else (lambda: send(ConsoleRequestRoute.EDIT, rows))
    )
    if anchored:
        assert await edit() == ["answered"]
        return
    with pytest.raises(TraceCallPersistenceError):
        await edit()
    assert len(ledger.asked) == asked


@pytest.mark.parametrize(
    "fields",
    [
        {"route": "fresh", "action": "edit"},
        {"route": "retry", "action": "retry"},
        {"route": "agent_first", "action": "impersonate"},
        {"route": "edit", "action": "edit"},
    ],
    ids=lambda fields: f"{fields['route']}-{fields['action']}",
)
def test_only_an_agent_or_resend_route_names_an_action(fields):
    """The route descriptor names Edit & resend, Regenerate, Continue or Retry
    only, and only on a call of an action's run (agent loop or llama.cpp
    resend)."""
    from tldw_chatbook.Chat.console_trace_models import new_opaque_id
    from tldw_chatbook.Chat.console_trace_provenance import (
        ConsoleRequestRoute,
        TraceProvenanceAlignmentError,
        request_route_provenance,
    )

    route = ConsoleRequestRoute(fields["route"])
    actor = (
        {"actor_id": new_opaque_id(), "chain_id": new_opaque_id()}
        if route is ConsoleRequestRoute.AGENT_FIRST
        else {}
    )
    with pytest.raises(TraceProvenanceAlignmentError):
        request_route_provenance(
            route, action=ConsoleRequestRoute(fields["action"]), **actor
        )
    for action in (ConsoleRequestRoute.CONTINUE, ConsoleRequestRoute.RETRY):
        assert (
            request_route_provenance(
                ConsoleRequestRoute.AGENT_FIRST,
                actor_id=new_opaque_id(),
                chain_id=new_opaque_id(),
                action=action,
            ).action
            is action
        )


def test_a_rewritten_tail_of_an_ordinary_send_ends_with_context_of_its_policy():
    """An ordinary send's rewritten tail may end with its own turn's context
    rows (ADR-337 amendment 2026-11-30, owner decision 5), only under the
    call's frozen policy: a row of another policy refuses."""
    from tldw_chatbook.Chat.console_trace_models import (
        FrozenTracePolicy,
        new_opaque_id,
    )
    from tldw_chatbook.Chat.console_trace_provenance import (
        ProviderArtifactTraceProvenance,
        SavedRevisionTraceProvenance,
        TraceProvenanceSource,
    )
    from tldw_chatbook.Chat.console_trace_rewritten_tail import (
        build_rewritten_tail_witness,
    )

    policy = FrozenTracePolicy(new_opaque_id(), "credentials-v1", False, None)
    incoming = (
        SavedRevisionTraceProvenance(new_opaque_id()),
        SavedRevisionTraceProvenance(new_opaque_id()),
        ProviderArtifactTraceProvenance(TraceProvenanceSource.PROJECT_INSTRUCTION, policy),
    )

    class Owner:
        conversation_id = "conversation"

    class Repository:
        def get_owner(self, _cursor, _owner_id):
            return Owner()

    assert (
        build_rewritten_tail_witness(
            None,
            Repository(),
            owner_id="owner",
            retained=(),
            incoming=incoming,
            current_turn_id="user",
            policy_id=new_opaque_id(),
        )
        is None
    )


@pytest.mark.usefixtures("shut_down_console_controllers")
async def test_a_reply_the_failed_run_did_not_bear_is_refused(tmp_path, monkeypatch):
    """A Continue's reply fails; a Retry with a one-time Capture off then
    writes it. The next message's request carries a reply the traced run
    never bore, so it is refused before the provider is asked."""
    from tldw_chatbook.Provider_Contract import ChatProviderError

    replies = []
    async with _console(tmp_path, monkeypatch, hosted=True, replies=replies) as app:
        await _send(app, "Hello")
        replies.extend(
            [ChatProviderError(provider="openai", message="outage", status_code=503)]
            * 3
        )
        await _act(app, "continue")
        replies.clear()
        failed = _last(app, "assistant")
        assert failed.status == "failed"
        _one_time_capture(app, False)
        await app.controller.retry_message(failed.id)
        assert _last(app, "assistant").content
        sent = len(app.sent)
        from tldw_chatbook.Chat import console_send_diagnostics

        stages = []
        record = console_send_diagnostics.record_send_stage

        def recorded(phase, status="entered", **kwargs):
            stages.append(kwargs.get("surface_refusal_kind"))
            return record(phase, status, **kwargs)

        monkeypatch.setattr(console_send_diagnostics, "record_send_stage", recorded)

        await app.controller.submit_draft("One more?", session_id=app.session.id)

        assert len(app.sent) == sent
        assert app.reservation_errors[-1] == "unsupported_surface_change"
        # The planner's refusal is recorded once, although the send could
        # first have been re-recorded.
        assert len([kind for kind in stages if kind is not None]) == 1


@pytest.mark.usefixtures("shut_down_console_controllers")
async def test_a_refusal_no_re_record_lifts_is_recorded_once(tmp_path, monkeypatch):
    """An image result below the last reply in a mix-in chat whose generation
    record is gone, so its row is not a saved generated image's (decision 10,
    TASK-33621.215): the send may be re-recorded, but no turn of unknown
    delivery qualifies, so the planner's refusal it kept back is recorded,
    once."""
    from tldw_chatbook.Chat import console_send_diagnostics
    from tldw_chatbook.Chat.console_chat_models import GenerationVariantMeta

    png = bytes.fromhex(
        "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
        "0000000d49444154789c6360000002000100ffff03000006000557bfabd40000000049"
        "454e44ae426082"
    )
    async with _console(
        tmp_path, monkeypatch, project=False, hosted=True, plain_path=True, mixins=True
    ) as app:
        await _send(app, "Hello")
        image = app.store.append_generation_message(
            app.session.id,
            content="[image] a red square",
            variants=[
                (
                    png,
                    "image/png",
                    GenerationVariantMeta(
                        prompt="a red square",
                        negative_prompt="",
                        backend="b",
                        model=None,
                        seed=1,
                        style=None,
                        params={},
                    ),
                )
            ],
            persist=True,
        )
        app.db.set_message_generation_metadata(image.persisted_message_id, [])
        kinds = []
        record = console_send_diagnostics.record_send_stage

        def recorded(phase, status="entered", **kwargs):
            kinds.append(kwargs.get("surface_refusal_kind"))
            return record(phase, status, **kwargs)

        monkeypatch.setattr(console_send_diagnostics, "record_send_stage", recorded)

        await app.controller.submit_draft("And now?", session_id=app.session.id)

        assert app.reservation_errors == ["unsupported_surface_change"]
        assert len([kind for kind in kinds if kind is not None]) == 1


from Tests.Chat.test_console_trace_current_turn_transforms import (  # noqa: E402,F401
    trace_harness,
)
from Tests.Chat.test_console_trace_rewritten_history import (  # noqa: E402,F401
    SESSION,
    _assert_captured,
    _four_long_turns,
    harness,
)
from Tests.Chat.test_console_trace_rewritten_history import (  # noqa: E402
    _send as _history_send,
)


@pytest.mark.asyncio
@pytest.mark.parametrize("harness", ["agent"], indirect=True)
@pytest.mark.parametrize("action", ["regenerate", "retry", "retry_after_compaction"])
async def test_compact_now_after_an_action_keeps_the_next_send(harness, action):  # noqa: F811
    """The send after an action's run that also drops compacted turns starts
    its replacement before the run's user row: it is planned by the ordinary
    rewritten tail (anchored at the memory), as before the change. A Retry
    after Compact now drops them itself: the failed call had re-recorded the
    branch after a switch back to it, so those earlier turns' rows are under
    the retried turn's own call."""
    from tldw_chatbook.Chat.console_context_policy import (
        ConsoleContextPolicyOverrides,
        ContextBudgetMode,
        ContextCompactionMode,
    )

    harness.store.set_session_context_policy_overrides(
        SESSION,
        ConsoleContextPolicyOverrides(
            budget_mode=ContextBudgetMode.CUSTOM,
            custom_budget_tokens=1_800,
            compaction_mode=ContextCompactionMode.OFF,
            summary_max_tokens=100,
        ),
    )
    await _four_long_turns(harness)
    if action == "retry_after_compaction":
        rows = harness.store.messages_for_session(SESSION)
        second = [row for row in rows if row.role.value == "user"][1]
        edited = await harness.controller.edit_and_resend_message(second.id, "edited")
        assert edited.accepted
        harness.store.set_active_leaf(SESSION, rows[-1].id)
    if action != "regenerate":
        harness.adapter_error = True
        await _history_send(harness, "a turn that fails " + "x " * 60)
        harness.adapter_error = False
    if action == "retry_after_compaction":
        succeeded, copy = await harness.controller.compact_context_now(SESSION)
        assert succeeded is True, copy
    reply = [
        row
        for row in harness.store.messages_for_session(SESSION)
        if row.role.value == "assistant"
    ][-1]
    reserved = len(harness.boundaries)
    act = getattr(harness.controller, f"{action.partition('_')[0]}_message")
    assert (await act(reply.id)).accepted
    assert harness.failures == [] and len(harness.boundaries) == reserved + 1
    compacted = harness.rechecks[-1:]  # the Retry's own, after Compact now
    if action != "retry_after_compaction":
        succeeded, copy = await harness.controller.compact_context_now(SESSION)
        assert succeeded is True, copy

    result, sent, reserved = await _history_send(harness, "after compaction")

    _assert_captured(harness, result, sent, reserved)
    if action != "retry_after_compaction":
        compacted = harness.rechecks[-1:]
    assert compacted[0].memory_anchor is True


@pytest.mark.asyncio
@pytest.mark.parametrize("harness", ["agent"], indirect=True)
async def test_an_action_its_own_proof_refuses_is_not_planned_as_a_re_record(
    harness,  # noqa: F811
    monkeypatch,
):
    """An agent-path Retry after Compact now whose rewrite needs more than
    the one link a Retry may take (the bound patched to 4) is refused by its
    own proof, planned once: a re-record never plans an action's first call
    as a send's (ADR-337 amendment 2026-11-30, TASK-33621.216)."""
    from tldw_chatbook.Chat import console_trace_service
    from tldw_chatbook.Chat.console_context_policy import (
        ConsoleContextPolicyOverrides,
        ContextBudgetMode,
        ContextCompactionMode,
    )

    harness.store.set_session_context_policy_overrides(
        SESSION,
        ConsoleContextPolicyOverrides(
            budget_mode=ContextBudgetMode.CUSTOM,
            custom_budget_tokens=1_800,
            compaction_mode=ContextCompactionMode.OFF,
            summary_max_tokens=100,
        ),
    )
    await _four_long_turns(harness)
    harness.adapter_error = True
    await _history_send(harness, "a turn that fails " + "x " * 60)
    harness.adapter_error = False
    succeeded, copy = await harness.controller.compact_context_now(SESSION)
    assert succeeded is True, copy
    reply = [
        row
        for row in harness.store.messages_for_session(SESSION)
        if row.role.value == "assistant"
    ][-1]
    plans = []
    plan = console_trace_service.ConsoleTraceService.prepare_current_surface_delta

    def counted(self, *args, **kwargs):
        plans.append(kwargs.get("action_user_index"))
        return plan(self, *args, **kwargs)

    monkeypatch.setattr(
        console_trace_service.ConsoleTraceService,
        "prepare_current_surface_delta",
        counted,
    )
    monkeypatch.setattr(console_trace_service, "MAX_SURFACE_REPLACEMENT_SPAN", 4)
    reserved = len(harness.boundaries)

    result = await harness.controller.retry_message(reply.id)

    assert result.accepted is False
    assert harness.failures == ["unsupported_surface_change"]
    assert len(harness.boundaries) == reserved
    assert plans == [0]  # the Retry's own plan, with its user index


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize("action", ["regenerate", "continue"])
async def test_an_actions_committed_rewrite_is_read_back_after_a_post_commit_failure(
    tmp_path, monkeypatch, action
):
    """The action's re-record is a replacement plus appends; when the bind's
    commit lands but its exit raises, the gateway reads the write back as
    durable and the reply goes out once, traced as sent."""
    async with _console(tmp_path, monkeypatch) as app:
        await _send(app, "Hello")
        await _send(app, "And now?")
        _state, outcomes = _fail_after_commit(monkeypatch)
        sent = len(app.sent)

        await _act(app, action)

        assert outcomes == [("durable", True, False)]
        assert len(app.sent) == sent + 1
        _assert_traced_as_sent(app)
        await _send(app, "One more?")
        _assert_traced_as_sent(app)


# A trace card's Retry (TASK-33621.6; ADR-337 amendment 2026-11-28). The first
# call fails (HTTP 429, or a llama.cpp stream and its resend both refused), the
# agent's in-place retry reserves nothing, and the card's Retry answers in a
# later run of the turn. Only provider HTTP and that reservation are faked.

_TOOL_REPLY = (
    "```tool_call\n"
    + json.dumps({"name": "calculator", "arguments": {"expression": "6*7"}})
    + "\n```"
)
#: (provider answers, refused reservations, card Retries, then)
_RETRIES = {
    "one_card": ([429, 200], (2,), 1, None),
    "two_cards": ([429, 429, 200], (2, 4), 2, None),
    "tools": ([429, _TOOL_REPLY, 200], (2,), 1, None),
    "failing_retry": ([429, 429, 429, 429, 200], (2,), 1, None),
    "then_continue": ([429, 200], (2,), 1, "continue"),
    "then_edit": ([429, 200], (2,), 1, "edit"),
    "then_regenerate": ([429, 200], (2,), 1, "regenerate"),
}
_SHAPES = ("agents_md", "mixins", "agents_md+mixins")


@asynccontextmanager
async def _retry_console(tmp_path, monkeypatch, shape, **kwargs):
    from Tests.Chat.test_console_prompt_mixin_retry import select

    async with _project_console(
        tmp_path,
        monkeypatch,
        source_name="AGENTS.md" if "agents_md" in shape else "NOTES.md",
        **kwargs,
    ) as app:
        if "mixins" in shape:
            select(app, monkeypatch, session_id=app.session.id)
        if "dictionary" in shape:
            # Applied once the chat is saved (turn 2).
            app.controller._chat_dictionary_applier = lambda _chat, text, *_frozen: (
                text.replace("Hello", "Howdy")
            )
        yield app


async def _retry_the_card(app, times):
    for _ in range(times):
        card = app.controller.trace_call_recovery_preparation()
        assert card is not None, app.controller.run_state
        await app.controller.retry_library_preparation(card.preparation_id)
    app.reservation_errors.clear()


def _fails(app, monkeypatch, nth):
    from Tests.UI.test_console_trace_recovery_after_provider_error import (
        fail_the_retry_reservation,
    )

    fail_the_retry_reservation(app, monkeypatch, "refused", nth)


def _redispatch_records(app):
    """The route of the call each re-dispatch record stands directly before."""
    with app.db.transaction() as cursor:
        return [
            row[0]
            for row in cursor.execute(
                "SELECT c.route_identity FROM console_trace_events r "
                "JOIN console_trace_events b ON b.segment_id = r.segment_id "
                "AND b.sequence = r.sequence + 1 AND b.event_type = 'call_boundary' "
                "JOIN console_trace_calls c ON c.call_id = b.call_id "
                "AND c.turn_id = r.turn_id "
                "WHERE r.event_type = 'turn_boundary' ORDER BY r.rowid"
            ).fetchall()
        ]


def _redispatches_the_first_call(app):
    """Whether the turn's latest first call reads as dispatching it again."""
    from tldw_chatbook.DB.console_prompt_mixins import redispatches_bound_call

    with app.db.transaction() as cursor:
        (turn,) = cursor.execute(
            "SELECT turn_id FROM console_trace_calls ORDER BY rowid DESC LIMIT 1"
        ).fetchone()
        firsts = [
            row[0]
            for row in cursor.execute(
                "SELECT call_id FROM console_trace_calls WHERE turn_id = ? "
                "AND call_sequence = 0 ORDER BY rowid",
                (turn,),
            ).fetchall()
        ]
        assert len(firsts) > 1
        return redispatches_bound_call(
            cursor,
            conversation_id=app.session.persisted_conversation_id,
            turn_id=turn,
            bound_call_id=firsts[0],
            later_call_id=firsts[-1],
        )


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize(
    ("retried", "shape", "turn"),
    [
        *(
            (retried, shape, turn)
            for retried in _RETRIES
            for shape, turn in (("agents_md", 1), ("agents_md", 2), ("mixins", 1))
        ),
        *(("one_card", shape, 2) for shape in ("dictionary", "agents_md+dictionary")),
    ],
)
async def test_a_recovered_retry_keeps_the_next_messages_captured(
    tmp_path, monkeypatch, retried, shape, turn
):
    """The Retry's run reuses the rows the failed first call appended: the
    turn's transformed row (a mix-in, a chat dictionary), and the
    project-instruction rows of a chat with AGENTS.md and no mix-in, where
    every later captured message was refused
    (``completed_tool_turn_lineage``)."""
    from Tests.UI.test_console_provider_error_copy import answer_http

    answers, refused, cards, then = _RETRIES[retried]
    async with _retry_console(tmp_path, monkeypatch, shape, hosted=True) as app:
        posts = []
        answer_http(monkeypatch, [200] * (turn - 1) + answers, posts)
        _fails(app, monkeypatch, tuple(nth + turn - 1 for nth in refused))
        if turn == 2:
            await _send(app, "Zero")
        await _send(app, "Hello")
        # The send's own calls record nothing (TASK-33621.181).
        assert _redispatch_records(app) == []
        await _retry_the_card(app, cards)
        assert _redispatch_records(app) == ["agent_first"] * cards
        if "dictionary" in shape:
            with app.db.transaction() as cursor:
                kinds = cursor.execute(
                    "SELECT DISTINCT component_kind FROM console_trace_surface_nodes"
                ).fetchall()
            assert ("active_request",) in [tuple(kind) for kind in kinds]
        assert app.controller.run_state.status.value == (
            "failed" if retried == "failing_retry" else "completed"
        )
        if then is not None:
            await _act(app, then)
            assert app.controller.run_state.status.value == "completed"
        for text in ("And now?", "And then?"):
            sent = len(posts)
            await _send(app, text)
            assert app.reservation_errors == []
            assert app.controller.run_state.status.value == "completed"
            assert len(posts) == sent + 1
            assert _calls(app)[-1][1] == "complete"


async def _recovered_turn(app, monkeypatch, *, resend=False):
    """A turn a card's Retry answered; returns its failed calls, oldest first.

    Hosted: two cards, so run 1's and run 2's first calls failed. llama.cpp
    (``resend``): run 1's stream and its non-streaming resend both failed.
    """
    from Tests.UI.test_console_provider_error_copy import answer_http

    if resend:
        _fails(app, monkeypatch, (3,))
    else:
        answer_http(monkeypatch, [429, 429, 200], [])
        _fails(app, monkeypatch, (2, 4))
    await _send(app, "Hello")
    await _retry_the_card(app, 1 if resend else 2)
    assert app.controller.run_state.status.value == "completed"
    with app.db.transaction() as cursor:
        failed = [
            row[0]
            for row in cursor.execute(
                "SELECT call_id FROM console_trace_calls WHERE state='error' "
                "ORDER BY rowid"
            ).fetchall()
        ]
    assert len(failed) == 2, _calls(app)
    return failed


def _llama_stream_and_resend_refused():
    from Tests.Chat.test_console_project_instruction_traces import _llama_failure

    return dict(
        response_mode="stream", first_failure=_llama_failure("http503"), failures=2
    )


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize("shape", _SHAPES[:2])
async def test_a_retry_after_a_refused_llamacpp_resend_keeps_the_next_message(
    tmp_path, monkeypatch, shape
):
    async with _retry_console(
        tmp_path, monkeypatch, shape, **_llama_stream_and_resend_refused()
    ) as app:
        await _recovered_turn(app, monkeypatch, resend=True)
        await _send(app, "And now?")
        assert app.reservation_errors == []
        assert app.controller.run_state.status.value == "completed"


_ANSWERED = "state='complete', outcome='complete', response_started_at=settled_at"
#: Forged earlier calls of the recovered turn: which failed call, and its state.
_FORGED = {
    "first_left_open": (
        0,
        "state='reserved', outcome=NULL, dispatch_started_at=NULL, "
        "response_started_at=NULL, settled_at=NULL",
    ),
    "first_delivery_unknown": (0, "state='dispatch_unknown', outcome=NULL"),
    "first_answered": (0, _ANSWERED),
    "middle_run_answered": (1, _ANSWERED),
    "resend_answered": (1, _ANSWERED),
}


def _forge(app, call_id, state):
    _forge_call(app.db, call_id, state)


def _forge_call(database, call_id, state):
    with database.transaction() as cursor:
        for guard in ("lifecycle", "terminal", "immutable", "set_once"):
            cursor.execute(
                f"DROP TRIGGER IF EXISTS console_trace_calls_{guard}_guard"
            )
        cursor.execute(
            f"UPDATE console_trace_calls SET {state} WHERE call_id=?", (call_id,)
        )


def _kill(database, call_id):
    """The call was dispatched and the app ended before any response."""
    _forge_call(
        database,
        call_id,
        "state='dispatch_started', outcome=NULL, usage_json=NULL, "
        "response_started_at=NULL, settled_at=NULL",
    )


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize(
    ("forged", "shape"),
    [
        (forged, shape)
        for forged in _FORGED
        for shape in (_SHAPES[:2] if forged.startswith("first") else _SHAPES)
    ],
)
async def test_a_recovered_retry_is_refused_unless_every_earlier_call_failed(
    tmp_path, monkeypatch, forged, shape
):
    """Negative controls: one earlier sent call of the turn did not end in
    error (it keeps its call boundary, so only the state refuses it). The
    recovered answer is then not proved and the next message is refused."""
    index, state = _FORGED[forged]
    resend = forged == "resend_answered"
    async with _retry_console(
        tmp_path,
        monkeypatch,
        shape,
        **(_llama_stream_and_resend_refused() if resend else {"hosted": True}),
    ) as app:
        failed = await _recovered_turn(app, monkeypatch, resend=resend)
        _forge(app, failed[index], state)
        await _send(app, "And now?")
        assert app.reservation_errors == ["completed_tool_turn_lineage"]
        assert app.controller.run_state.status.value == "blocked"


#: A further call of the recovered turn, forged beside its first failed call:
#: (run id, columns that differ from that call's, boundary). The boundary takes
#: the first call's outcome event (the slot between its boundary and the next
#: call's), or is missing. ``run`` is that call's run id.
_SETTLED = object()
_RESEND = {"route_identity": "llama_fallback"}
_NOT_STARTED = {"usage_json": None, "response_started_at": None}
_REPLIED = {
    "state": "complete",
    "outcome": "complete",
    "response_started_at": _SETTLED,
}
_UNBOUND = {
    **_NOT_STARTED,
    "surface_node_id": None,
    "request_header_id": None,
    "dispatch_started_at": None,
    "outcome": None,
}
_RESERVED = {
    **_UNBOUND,
    "state": "reserved",
    "provider_name": None,
    "model_name": None,
    "route_identity": None,
    "settled_at": None,
}
_CHAIN = {"route_identity": "tool_loop", "model_name": "gpt-4.1-mini"}
_STOPPED = {"state": "stopped", "outcome": "stopped", "response_started_at": _SETTLED}
_UNKNOWN = {**_NOT_STARTED, "state": "dispatch_unknown", "outcome": None}
_FORGED_CALLS = {
    # Not proved: something the turn sent before its answer did not fail.
    "chain_answered": ("{run}:forged", {**_CHAIN, **_REPLIED}, "slot"),
    "resend_stopped": ("resend", {**_RESEND, **_STOPPED}, "slot"),
    "resend_unknown": ("resend", {**_RESEND, **_UNKNOWN}, "slot"),
    "resend_of_another_policy": (
        "resend",
        {**_RESEND, **_REPLIED, "policy_id": "forged-policy"},
        "slot",
    ),
    # Nor what cannot be placed before the answer.
    "resend_without_a_boundary": ("resend", {**_RESEND, **_REPLIED}, None),
    "failed_call_without_a_boundary": ("other", {}, None),
    "resend_reserved": ("resend", _RESERVED, "slot"),
    # Proved: everything else the turn sent failed, or was never sent.
    "chain_failed": ("{run}:forged", {**_CHAIN, **_NOT_STARTED}, "slot"),
    "retry_never_sent": (
        "{run}",
        {**_UNBOUND, "call_sequence": 1, "state": "not_dispatched"},
        "slot",
    ),
}
_PROVED = ("chain_failed", "retry_never_sent")


def _forge_a_call(app, first, forged):
    run, fields, boundary = _FORGED_CALLS[forged]
    with app.db.transaction() as cursor:
        (run_id,) = cursor.execute(
            "SELECT run_id FROM console_trace_calls WHERE call_id=?", (first,)
        ).fetchone()
        for trigger in ("calls_insert_reserved", "events_no_update"):
            cursor.execute(f"DROP TRIGGER console_trace_{trigger}")
        if "policy_id" in fields:
            cursor.execute(
                "INSERT INTO console_trace_policies (policy_id, "
                "credential_filter_version, pii_redaction_enabled, "
                "pii_ruleset_revision_id) SELECT ?, credential_filter_version, "
                "pii_redaction_enabled, pii_ruleset_revision_id "
                "FROM console_trace_policies p JOIN console_trace_calls c "
                "USING (policy_id) WHERE c.call_id=?",
                (fields["policy_id"], first),
            )
        values = {
            "call_id": "forged-call",
            "idempotency_key": "forged-call",
            "run_id": run.format(run=run_id),
            **fields,
        }
        columns = [
            row[1] for row in cursor.execute("PRAGMA table_info(console_trace_calls)")
        ]
        selected = ", ".join(
            name
            if name not in values
            else "settled_at"
            if values[name] is _SETTLED
            else "?"
            for name in columns
        )
        cursor.execute(
            f"INSERT INTO console_trace_calls ({', '.join(columns)}) "
            f"SELECT {selected} FROM console_trace_calls WHERE call_id=?",
            (
                *(
                    values[name]
                    for name in columns
                    if name in values and values[name] is not _SETTLED
                ),
                first,
            ),
        )
        if boundary == "slot":
            cursor.execute(
                "UPDATE console_trace_events SET event_type='call_boundary', "
                "call_id='forged-call' WHERE call_id=? AND event_type='call_outcome'",
                (first,),
            )


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize(
    ("forged", "shape"),
    [(forged, "mixins") for forged in _FORGED_CALLS]
    + [("resend_stopped", "agents_md"), ("chain_failed", "agents_md")],
)
async def test_a_recovered_retry_is_proved_by_every_call_its_turn_sent_before_it(
    tmp_path, monkeypatch, forged, shape
):
    """A resend or a fallback chain runs on a run id of its own, and the rule
    reads every call of the turn, whichever run it belongs to (ported from the
    PR's parallel rebase, 957fc4c769)."""
    async with _retry_console(tmp_path, monkeypatch, shape, hosted=True) as app:
        failed = await _recovered_turn(app, monkeypatch)
        _forge_a_call(app, failed[0], forged)
        await _send(app, "And now?")
        proved = forged in _PROVED
        assert app.reservation_errors == (
            [] if proved else ["completed_tool_turn_lineage"]
        )
        assert app.controller.run_state.status.value == (
            "completed" if proved else "blocked"
        )


#: Further calls of the turn: (run id, call boundary). The earlier run's one
#: call is at 1, its answer's at 5; boundaries are the events' sequences.
_PLACED_CALLS = {
    "none": [],
    "a_failed_run_after_the_answer": [("later-run", 7)],
    "the_earlier_run_after_the_answer": [("run-1", 7)],
    "a_middle_run_after_the_answer": [("middle-run", 3), ("middle-run", 7)],
    "up_to_the_bound": [(f"later-{n}", 10 + n) for n in range(254)],
    "past_the_bound": [(f"later-{n}", 10 + n) for n in range(255)],
}


@pytest.mark.parametrize("calls", list(_PLACED_CALLS))
def test_where_the_calls_of_a_recovered_turn_may_be(calls):
    """Pinned on the rule itself: events are append-only, so a chat's trace
    cannot be forged to hold one of these. Every call here failed. None is
    proved when the answer's reservation did not record, directly before its
    own boundary, that it dispatched this turn again (TASK-33621.181)."""
    from types import SimpleNamespace

    from tldw_chatbook.Chat.console_trace_continuation import _redispatched_head_call
    from tldw_chatbook.Chat.console_trace_repository import ConsoleTraceRepository

    database = sqlite3.connect(":memory:")
    database.execute(
        "CREATE TABLE console_trace_calls (call_id, owner_id, segment_id, turn_id, "
        "run_id, state, route_identity, surface_node_id)"
    )
    database.execute(
        "CREATE TABLE console_trace_events (call_id, event_type, sequence, "
        "segment_id, turn_id)"
    )
    placed = [("run-1", 1), ("answer-run", 5), *_PLACED_CALLS[calls]]
    for number, (run_id, sequence) in enumerate(placed):
        database.execute(
            "INSERT INTO console_trace_calls VALUES (?, 'o', 's', 't', ?, 'error', 'r', 'n')",
            (number, run_id),
        )
        database.execute(
            "INSERT INTO console_trace_events VALUES (?, 'call_boundary', ?, 's', NULL)",
            (number, sequence),
        )
    head = (9, "o", "s", "t", "run-1", "p", "agent_first", 0, "surface_append", "k", 0)

    def proved():
        return _redispatched_head_call(
            ConsoleTraceRepository,
            database.cursor(),
            (head,),
            SimpleNamespace(
                call_id=1,
                run_id="answer-run",
                owner_id="o",
                segment_id="s",
                turn_id="t",
            ),
            SimpleNamespace(sequence=9),
            5,
        )

    def proved_by(*record):
        if record:
            database.execute(
                "INSERT INTO console_trace_events "
                "VALUES (NULL, 'turn_boundary', ?, 's', ?)",
                record,
            )
        found = proved()
        database.execute(
            "DELETE FROM console_trace_events WHERE event_type = 'turn_boundary'"
        )
        return found

    unrecorded = [proved_by(), proved_by(3, "t"), proved_by(4, "another turn")]
    recorded = proved_by(4, "t")
    database.close()
    assert unrecorded == [None, None, None]
    assert recorded == (
        0
        if calls in ("none", "a_failed_run_after_the_answer", "up_to_the_bound")
        else None
    )


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize("shape", _SHAPES[:2])
async def test_a_recovered_retry_passes_over_a_never_sent_call(
    tmp_path, monkeypatch, shape
):
    """A call settled not dispatched before it bound any row reached no
    provider (forged here: the middle run's call), so it is not evidence
    against the turn."""
    async with _retry_console(tmp_path, monkeypatch, shape, hosted=True) as app:
        failed = await _recovered_turn(app, monkeypatch)
        _forge(
            app,
            failed[1],
            "state='not_dispatched', outcome=NULL, surface_node_id=NULL, request_header_id=NULL, "
            "dispatch_started_at=NULL, response_started_at=NULL",
        )
        await _send(app, "And now?")
        assert app.reservation_errors == []
        assert app.controller.run_state.status.value == "completed"


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize("shape", ["mixins", "agents_md+mixins"])
async def test_a_capture_off_regenerate_after_a_traced_one_refuses_the_next_message(
    tmp_path, monkeypatch, shape
):
    """A traced Regenerate's call is the first call of a later run of its turn
    and binds no attempt, but nothing records it as dispatching the turn again
    (TASK-33621.181): ``redispatches_bound_call`` took it for one before. The
    reply a Capture Off Regenerate then wrote is not that run's: the send after
    an action's run refuses it (ADR-337 amendment 2026-11-26, point 5), and
    with that rule off the lineage rule does (``completed_tool_turn_lineage``,
    measured 2026-11-28)."""
    async with _retry_console(tmp_path, monkeypatch, shape, hosted=True) as app:
        from Tests.UI.test_console_provider_error_copy import answer_http

        answer_http(monkeypatch, [200], [])
        await _send(app, "Hello")
        assert (await _act(app, "regenerate")).accepted
        _one_time_capture(app, False)
        assert (await _act(app, "regenerate")).accepted
        assert [call[:2] for call in _calls(app)] == [("agent_first", "complete")] * 2
        assert _redispatch_records(app) == []
        assert not _redispatches_the_first_call(app)
        await _send(app, "And now?")
        assert app.reservation_errors == ["unsupported_surface_change"]
        assert app.controller.run_state.status.value == "blocked"


# Retry of a failed reply (TASK-42555; ADR-337 amendment 2026-11-29): traced as
# a new run of its turn. A 401 has no in-place retry, so one answer fails a run.


def _unauthorized():
    from tldw_chatbook.Provider_Contract import ChatAuthenticationError

    return ChatAuthenticationError(provider="openai", message="fixture 401")


def _library(app, found):
    """Automatic Library whose searches find the given texts in turn."""
    from types import SimpleNamespace

    from Tests.Chat.test_console_automatic_library_preparation import _row
    from tldw_chatbook.Chat.console_library_policy import (
        ConsoleAssistantLibraryAccess,
        ConsoleAutoRetrieve,
        ConsoleLibraryPolicyCandidate,
    )

    remaining = list(found)

    async def search(_query, *_args, **_kwargs):
        text = remaining.pop(0) if remaining else None
        if text is None:
            return {"results": []}
        note_id = app.db.add_note(title="Colors", content=text)
        return {"runtime_backend": "local", "results": [_row(text, note_id)]}

    bind_app(app.controller, SimpleNamespace(
        workspace_registry_service=app.registry,
        chachanotes_db=app.db,
        library_rag_search_service=SimpleNamespace(search=search),
    ))
    app.store.stage_session_library_policy(
        app.session.id,
        ConsoleLibraryPolicyCandidate(
            auto_retrieve=ConsoleAutoRetrieve.AUTOMATIC,
            assistant_access=ConsoleAssistantLibraryAccess.BLOCKED,
        ),
    )


async def _failed_turn(app, replies, kind="outage"):
    """Hello is answered; then a turn fails. Returns its failed reply."""
    from Tests.Chat.test_console_failed_call_retry_ownership import (
        _NATIVE_TOOL_CALL,
    )

    await _send(app, "Hello")
    if kind == "tool":
        replies.append(_NATIVE_TOOL_CALL)
    replies.append(_unauthorized())
    if kind == "continue":
        await _act(app, "continue")
    else:
        await app.controller.submit_draft("And now?", session_id=app.session.id)
    failed = _last(app, "assistant")
    assert failed.status == "failed" and not replies
    return failed


async def _retry_reply(app):
    return await app.controller.retry_message(_last(app, "assistant").id)


async def _press(app, how):
    from tldw_chatbook.Chat.console_turn_resend import resend_turn

    if how == "retry":
        return await _retry_reply(app)
    if how == "resend":
        return await resend_turn(app.controller, _last(app, "user").id)
    return await _act(app, how)


def _turns(app):
    """The active branch without the usual refusal notes."""
    return [
        (row.id, row.status, row.content)
        for row in app.store.messages_for_session(app.session.id)
        if row.role.value != "system"
    ]


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize(
    ("kind", "shape", "plain_path"),
    [
        ("outage", "agents_md+mixins", False),
        ("outage", "evidence", False),
        ("outage", "dictionary", False),
        ("tool", "bare", False),
        ("tool", "agents_md", False),
        ("continue", "agents_md", False),
        ("outage", "bare", True),
        ("outage", "evidence", True),
        ("continue", "mixins", True),
    ],
    ids=lambda value: {True: "plain_path", False: "agent"}.get(value, value),
)
async def test_a_retry_of_a_failed_turn_is_traced_and_so_are_the_next_messages(
    tmp_path, monkeypatch, kind, shape, plain_path
):
    """The failed reply's Retry is a captured call of its turn, recorded as a
    re-dispatch, whose rebuilt request is the one sent; the messages after it
    are sent and traced. Before, it was sent with Capture Off and the next
    message could stop at the trace card."""
    replies = []
    async with _console(
        tmp_path,
        monkeypatch,
        project="agents_md" in shape,
        hosted=True,
        plain_path=plain_path,
        mixins="mixins" in shape,
        replies=replies,
    ) as app:
        if shape == "evidence":
            _library(app, [None, "FIRST-EVIDENCE"])
        if shape == "dictionary":
            app.controller._chat_dictionary_applier = (
                lambda _chat, text, *_frozen: text.replace("now", "later")
            )
        failed = await _failed_turn(app, replies, kind)
        before = _calls(app)
        assert _redispatch_records(app) == []

        result = await app.controller.retry_message(failed.id)

        assert result.accepted, result.visible_copy
        route = "retry" if plain_path else "agent_first"
        calls = _calls(app)[len(before) :]
        assert [call[:2] for call in calls] == [(route, "complete")]
        assert calls[0][2] == _last(app, "user").persisted_message_id
        assert _redispatch_records(app) == [route]
        _assert_traced_as_sent(app, every_request=False)
        assert _last(app, "assistant").id == failed.id
        for text in ("And then?", "Finally?"):
            await _send(app, text)
            _assert_traced_as_sent(app, every_request=False)


@pytest.mark.usefixtures("shut_down_console_controllers")
async def test_a_retry_after_llamacpp_refused_its_stream_and_resends(
    tmp_path, monkeypatch
):
    """llama.cpp: every stream and non-streaming resend of the first run is
    refused; the Retry's stream answers."""
    from Tests.Chat.test_console_project_instruction_traces import _llama_failure

    async with _retry_console(
        tmp_path,
        monkeypatch,
        "agents_md",
        response_mode="stream",
        first_failure=_llama_failure("http503"),
        failures=6,
    ) as app:
        await app.controller.submit_draft("Hello", session_id=app.session.id)
        assert _last(app, "assistant").status == "failed"
        before = _calls(app)
        assert {call[1] for call in before} == {"error"}

        await _retry_reply(app)

        assert [call[:2] for call in _calls(app)[len(before) :]] == [
            ("agent_first", "complete")
        ]
        for text in ("And now?", "And then?"):
            await _send(app, text)
            assert app.reservation_errors == []
            assert _calls(app)[-1][1] == "complete"


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize(
    ("then", "plain_path"),
    [("send", False), ("retry", False), ("edit", False), ("retry", True)],
    ids=lambda value: {True: "plain_path", False: "agent"}.get(value, value),
)
async def test_a_retry_that_calls_a_tool_and_fails(
    tmp_path, monkeypatch, then, plain_path
):
    """The Retry's run fails too, after a tool (agent): a message, another
    Retry, an Edit & resend or a Regenerate then goes out, traced, and so does
    the message after it."""
    from Tests.Chat.test_console_failed_call_retry_ownership import (
        _NATIVE_TOOL_CALL,
    )

    replies = []
    async with _console(
        tmp_path,
        monkeypatch,
        hosted=True,
        project=not plain_path,
        mixins=plain_path,
        plain_path=plain_path,
        replies=replies,
    ) as app:
        await _failed_turn(app, replies)
        replies.extend([*(() if plain_path else (_NATIVE_TOOL_CALL,)), _unauthorized()])
        await _retry_reply(app)
        assert _last(app, "assistant").status == "failed" and not replies
        assert len(_redispatch_records(app)) == 1

        if then == "send":
            await _send(app, "And then?")
        elif then == "retry":
            await _retry_reply(app)
            assert len(_redispatch_records(app)) == 2
        else:
            assert (await _act(app, then)).accepted

        _assert_traced_as_sent(app, every_request=False)
        await _send(app, "Finally?")
        _assert_traced_as_sent(app, every_request=False)


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize(
    ("how", "plain_path"),
    [
        ("reservation", False),
        ("binding", True),
        ("request", False),
        ("provenance", False),
        ("mixins", False),
        ("closed", False),
    ],
    ids=["reservation", "binding-plain_path", "request", "provenance", "mixins", "closed"],
)
async def test_a_refused_retry_sends_nothing_and_keeps_the_failed_reply(
    tmp_path, monkeypatch, how, plain_path
):
    """The Retry stops before dispatch: nothing is sent, the copy says how to
    send, the failed reply keeps its text, its reasoning and its Retry, the
    Retry's skipped-skill note is removed, and a one-time choice stays armed.
    The next Retry is sent and traced. (``closed``: the chat is closed while
    the Retry stops, which only says so.)"""
    from tldw_chatbook.Chat import console_action_capture, console_prepared_request
    from tldw_chatbook.Chat.console_action_capture import (
        ACTION_NOT_SENT_COPY,
        MIXIN_UNAVAILABLE_COPY,
    )
    from tldw_chatbook.Chat.console_prompt_mixin_models import (
        MixinSnapshotUnavailableError,
    )
    from tldw_chatbook.Provider_Contract.thinking_blocks import (
        DisplayableThinkingBlock,
        ThinkingEnvelope,
    )
    from tldw_chatbook.Chat.console_trace_provenance import (
        TraceProvenancePersistenceError,
    )

    replies = []
    async with _console(
        tmp_path,
        monkeypatch,
        hosted=True,
        mixins=True,
        plain_path=plain_path,
        replies=replies,
    ) as app:
        failed = await _failed_turn(app, replies)
        app.store.update_message_content(failed.id, "partial text")
        thinking = ThinkingEnvelope(
            (
                DisplayableThinkingBlock(
                    block_id="reasoning-1",
                    round_ordinal=0,
                    provider="openai",
                    model="gpt-4.1-mini",
                    protocol="chat_completions",
                    source_format="reasoning_content",
                    status="failed",
                    text="Because.",
                ),
            )
        )
        app.store.replace_message_thinking(failed.id, thinking)
        _one_time_capture(app, True)
        before, sent, calls = _transcript(app)[0], len(app.sent), _calls(app)
        with monkeypatch.context() as patch:
            _skipped_skill_note(patch, app.controller)

            def fails(error):
                def raise_error(*_args, **_kwargs):
                    raise error

                return raise_error

            async def stream_fails(**_stream):
                if how == "closed":
                    patch.setattr(app.store, "get_message", fails(KeyError("gone")))
                raise TraceProvenancePersistenceError()

            if how == "request":
                patch.setattr(
                    console_action_capture, "_trace_request", fails(ValueError("fixture"))
                )
            elif how == "mixins":
                patch.setattr(
                    console_prepared_request,
                    "compose_current_mixin_messages",
                    fails(MixinSnapshotUnavailableError("mixin_anchor_unavailable")),
                )
            elif how in ("provenance", "closed"):
                patch.setattr(app.controller, "_stream_assistant_response", stream_fails)
            elif how == "reservation":
                _refuse_next_reservation(patch)
            else:
                _refuse_next_binding(patch)

            result = await _retry_reply(app)

        assert len(app.sent) == sent
        assert _next_capture(app) is True
        if how == "closed":
            assert result.visible_copy == "Session closed."
            return
        # The mix-in refusal is the reply path's own: accepted, with its row.
        assert result.accepted is (how == "mixins")
        copy = MIXIN_UNAVAILABLE_COPY if how == "mixins" else ACTION_NOT_SENT_COPY
        assert result.visible_copy == copy
        assert app.controller.run_state.visible_copy == copy
        assert app.controller.run_state.status.value == "blocked"
        reply = app.store.get_message(failed.id)
        assert (reply.status, reply.thinking) == ("failed", thinking)
        after = _transcript(app)[0]
        assert after[: len(before)] == before
        added = [content for _id, content in after[len(before) :]]
        assert added == ([copy] if how == "mixins" else [])
        with app.db.transaction() as cursor:
            saved = cursor.execute(
                "SELECT content, assistant_generation_state FROM messages WHERE id = ?",
                (failed.persisted_message_id,),
            ).fetchone()
        assert tuple(saved) == ("partial text", "failed")
        assert [call[:2] for call in _calls(app)[len(calls) :]] == (
            [(None, "not_dispatched")] if how == "binding" else []
        )
        app.reservation_errors.clear()

        assert (await _retry_reply(app)).accepted

        assert _next_capture(app) is None
        _assert_traced_as_sent(app, every_request=False)
        await _send(app, "And then?")
        _assert_traced_as_sent(app, every_request=False)


@pytest.mark.usefixtures("shut_down_console_controllers")
async def test_a_retry_refused_after_its_first_call_fails_its_reply(
    tmp_path, monkeypatch
):
    """The Retry's first call was sent and asked for a tool; the trace then
    refuses the tool-loop call. The copy does not say nothing was sent."""
    from Tests.Chat.test_console_failed_call_retry_ownership import (
        _NATIVE_TOOL_CALL,
    )
    from tldw_chatbook.Chat.console_action_capture import TRACE_REFUSED_COPY

    replies = []
    async with _console(tmp_path, monkeypatch, hosted=True, replies=replies) as app:
        await _failed_turn(app, replies)
        replies.append(_NATIVE_TOOL_CALL)
        sent = len(app.sent)
        _refuse_next_reservation(monkeypatch, after=1)

        result = await _retry_reply(app)

        assert len(app.sent) == sent + 1
        assert result.visible_copy == TRACE_REFUSED_COPY
        assert _last(app, "assistant").status == "failed"
        app.reservation_errors.clear()
        await _retry_reply(app)
        _assert_traced_as_sent(app, every_request=False)
        await _send(app, "And then?")
        _assert_traced_as_sent(app, every_request=False)


def _plugin_hook_input(app, monkeypatch):
    """A plugin hook's input row, which a captured new send cannot send either."""

    async def rows(_draft, _origin, _provider_messages=()):
        return [{"role": "user", "content": "HOOK-INPUT"}]

    monkeypatch.setattr(app.controller, "_submission_hook_input", rows)


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize("shape", ["earlier_reply", "prefill", "temporary", "hook"])
async def test_a_retry_the_trace_cannot_record_is_refused_before_any_change(
    tmp_path, monkeypatch, shape
):
    """Owner decision 2026-11-29: refused with copy, whether from Retry or
    Resend, before anything is sent or any row changes; the notes after the
    failed reply stay. With Capture off for the next send it goes out,
    untraced, as the copy says. (Resend is only offered on the last turn, and
    a temporary chat's refusal is the same check.)"""
    from tldw_chatbook.Chat.console_action_capture import (
        ACTION_NOT_SENT_COPY,
        TEMPORARY_CAPTURE_COPY,
    )

    replies = []
    async with _console(
        tmp_path, monkeypatch, project=False, hosted=True, replies=replies
    ) as app:
        failed = await _failed_turn(app, replies)
        if shape == "earlier_reply":  # with no answer below it either
            replies.append(_unauthorized())
            await app.controller.submit_draft("And then?", session_id=app.session.id)
        elif shape == "prefill":
            app.store.set_session_pinned_prefill(app.session.id, "Sure:")
        elif shape == "hook":
            _plugin_hook_input(app, monkeypatch)
        else:
            monkeypatch.setattr(
                app.store, "session_is_ephemeral", lambda _session_id: True
            )
        copy = TEMPORARY_CAPTURE_COPY if shape == "temporary" else ACTION_NOT_SENT_COPY
        before, sent, calls = _turns(app), len(app.sent), _calls(app)
        presses = [lambda: app.controller.retry_message(failed.id)]
        if shape in ("prefill", "hook"):
            presses.append(lambda: _press(app, "resend"))

        for press in presses:
            rows = [row.id for row in app.store.messages_for_session(app.session.id)]

            result = await press()

            assert not result.accepted and result.visible_copy == copy
            assert (len(app.sent), _turns(app), _calls(app)) == (sent, before, calls)
            after = [row.id for row in app.store.messages_for_session(app.session.id)]
            assert after[: len(rows)] == rows
            assert _last(app, "system").content == copy

        _one_time_capture(app, False)
        result = await presses[-1]()

        assert result.accepted
        assert len(app.sent) == sent + 1
        assert _calls(app) == calls
        assert ("HOOK-INPUT" in json.dumps(app.wire())) is (shape == "hook")


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize(
    ("choice", "plain_path"),
    [
        ("off_once", False),
        ("on_once", False),
        ("first_send_off", False),
        ("first_send_off", True),
    ],
    ids=["off_once", "on_once", "first_send_off", "first_send_off-plain_path"],
)
async def test_a_retry_follows_the_capture_choice_and_uses_it_up(
    tmp_path, monkeypatch, choice, plain_path
):
    """A Retry follows the chat's capture mode now and uses up a one-time
    choice, as a send does. A turn first sent with Capture off holds no call,
    so its Retry records no re-dispatch; on the plain path its own route is
    the turn's first call, and the next message's history starts there."""
    replies = []
    async with _console(
        tmp_path,
        monkeypatch,
        hosted=True,
        project=False,
        plain_path=plain_path,
        mixins=True,
        replies=replies,
    ) as app:
        if choice == "first_send_off":
            await _send(app, "Hello")
            _one_time_capture(app, False)
            replies.append(_unauthorized())
            await app.controller.submit_draft("And now?", session_id=app.session.id)
        else:
            await _failed_turn(app, replies)
        if choice == "on_once":
            _chat_capture_off(app)
        if choice != "first_send_off":
            _one_time_capture(app, choice == "on_once")
        before = _calls(app)

        assert (await _retry_reply(app)).accepted

        assert _next_capture(app) is None
        assert [call[:2] for call in _calls(app)[len(before) :]] == (
            []
            if choice == "off_once"
            else [("retry" if plain_path else "agent_first", "complete")]
        )
        assert len(_redispatch_records(app)) == (choice == "on_once")
        if choice == "on_once":
            calls = _calls(app)
            await _send(app, "And then?")
            assert _calls(app) == calls
            return
        for text in ("And then?", "Finally?"):
            await _send(app, text)
            _assert_traced_as_sent(app, every_request=False)


# Retry anyway and Retry response (TASK-33621.171; same amendment), in the
# session and after a real kill: the app ends while the provider holds the
# request, and a copy of its database is reopened by new stores.


@asynccontextmanager
async def _reopened_after_a_kill(
    tmp_path,
    monkeypatch,
    shape,
    *,
    kind="first",
    plain_path=False,
    recovered=False,
    start_turn=None,
):
    """Turn 2 is under way when the app is killed; yields the reopened chat.

    ``kind``: during its ``first`` call, the call after a ``tool``, or before
    its dispatch (``never_sent``). ``start_turn`` starts another call instead.
    ``recovered``: startup recovery has closed the killed call (its grace
    period is over). Automatic Library (``evidence``) finds FIRST-EVIDENCE
    before the kill (``evidence_later``: nothing) and SECOND-EVIDENCE after it.
    """
    from contextlib import closing
    from types import SimpleNamespace

    from Tests.Chat.test_console_failed_call_retry_ownership import (
        _NATIVE_TOOL_CALL,
    )
    from tldw_chatbook.Chat.chat_conversation_service import ChatConversationService
    from tldw_chatbook.Chat.console_conversation_hydration import (
        hydrate_console_session,
    )
    from tldw_chatbook.Chat.console_runtime import recover_console_trace_calls

    one, two = tmp_path / "one", tmp_path / "two"
    one.mkdir()
    two.mkdir()

    def kill():
        if not (two / "chat.sqlite").exists():
            with (
                closing(sqlite3.connect(one / "chat.sqlite")) as source,
                closing(sqlite3.connect(two / "chat.sqlite")) as copy,
            ):
                source.backup(copy)

    setup = {
        "project": "agents_md" in shape,
        "hosted": True,
        "plain_path": plain_path,
        "mixins": "mixins" in shape,
    }
    replies = []
    async with _console(one, monkeypatch, replies=replies, **setup) as app:
        if "evidence" in shape:
            _library(app, [None, "FIRST-EVIDENCE" if shape == "evidence" else None])
        await _send(app, "Hello")
        if start_turn is not None:
            await start_turn(app, replies, kill)
        else:
            if kind == "never_sent":
                repository = app.store.persistence.console_dispatch_repository

                def before_dispatch(*_args, **_kwargs):
                    kill()
                    raise RuntimeError("dispatch did not start")

                monkeypatch.setattr(repository, "cas_state", before_dispatch)
            else:
                replies.extend([_NATIVE_TOOL_CALL] * (kind == "tool") + [kill])
            await app.controller.submit_draft("And now?", session_id=app.session.id)
        assert (two / "chat.sqlite").exists() and not replies
        conversation = app.session.persisted_conversation_id
    async with _console(two, monkeypatch, replies=replies, **setup) as app:
        created = app.session
        app.session = await hydrate_console_session(
            app=SimpleNamespace(chachanotes_db=app.db),
            store=app.store,
            conversation_id=conversation,
            tree=ChatConversationService(app.db).get_conversation_tree(
                conversation, root_limit=100, depth_cap=100
            ),
            settings=created.settings,
            target_workspace_id="project-trace",
        )
        app.store.set_session_project_instruction_state(
            app.session.id, created.project_instruction_state
        )
        if recovered:
            recover_console_trace_calls(app.db, recovery_grace_seconds=0)
        if "evidence" in shape:
            _library(app, ["SECOND-EVIDENCE"])
        app.replies = replies
        yield app


def _states(app, route=None):
    return [call[1] for call in _calls(app) if route in (None, call[0])]


async def _retry_anyway(app):
    return await app.controller.retry_dispatch_recovery(app.session.id)


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize(
    ("kind", "shape", "plain_path", "recovered"),
    [
        ("first", "agents_md", False, True),
        ("tool", "agents_md", False, False),
        ("first", "evidence", True, True),
        ("first", "evidence_later", False, False),
        ("never_sent", "agents_md", False, False),
        ("never_sent", "bare", True, False),
    ],
    ids=lambda value: value if isinstance(value, str) else ("no", "yes")[value],
)
async def test_a_retry_after_a_real_kill_is_traced_and_so_are_the_next_messages(
    tmp_path, monkeypatch, kind, shape, plain_path, recovered
):
    """Retry anyway (or Retry response, for a turn never sent) is a captured
    call of its turn, whose rebuilt request is the one sent, with what its own
    Library search found; a killed call is closed as delivery unknown. The
    messages after it are sent and traced."""
    async with _reopened_after_a_kill(
        tmp_path,
        monkeypatch,
        shape,
        kind=kind,
        plain_path=plain_path,
        recovered=recovered,
    ) as app:
        before = _calls(app)
        # The plain path reserves its call before its dispatch checkpoint.
        sent = kind != "never_sent" or plain_path
        assert before[-1][1] == (
            ("dispatch_unknown" if recovered else "dispatch_started")
            if sent
            else "complete"
        )

        result = await _retry_anyway(app)

        assert result.accepted, result.visible_copy
        route = "retry" if plain_path else "agent_first"
        assert [call[:2] for call in _calls(app)[len(before) :]] == [
            (route, "complete")
        ]
        assert _states(app).count("dispatch_unknown") == sent
        assert "dispatch_started" not in _states(app)
        assert _redispatch_records(app) == [route] * sent
        _assert_traced_as_sent(app, every_request=False)
        wire = json.dumps(app.wire())
        assert ("SECOND-EVIDENCE" in wire) is ("evidence" in shape)
        assert "FIRST-EVIDENCE" not in wire
        for text in ("And then?", "Finally?"):
            await _send(app, text)
            _assert_traced_as_sent(app, every_request=False)


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize(
    ("then", "plain_path"),
    [("continue", False), ("regenerate", True)],
)
async def test_an_action_on_a_reply_retried_after_a_real_kill(
    tmp_path, monkeypatch, then, plain_path
):
    """The killed call comes before the Retry's recorded re-dispatch, so it no
    longer refuses the turn's Regenerate or Continue."""
    async with _reopened_after_a_kill(
        tmp_path, monkeypatch, "agents_md", plain_path=plain_path
    ) as app:
        assert (await _retry_anyway(app)).accepted

        result = await _act(app, then)

        assert result.accepted, result.visible_copy
        _assert_traced_as_sent(app, every_request=False)
        await _send(app, "And then?")
        _assert_traced_as_sent(app, every_request=False)


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize(
    ("shape", "plain_path", "recovered"),
    [
        ("agents_md", False, True),
        ("mixins", False, False),
        ("bare", True, False),
    ],
)
async def test_a_resend_after_a_killed_turn_was_discarded_is_traced(
    tmp_path, monkeypatch, shape, plain_path, recovered
):
    """Discard keeps the user message, and its Resend is the user's own
    decision to send the turn again, as Retry anyway is: it is sent and
    traced, recorded as a re-dispatch, and so are an action on its reply and
    the next message. It does not say what became of the killed call."""
    from tldw_chatbook.Chat.console_turn_resend import resend_turn

    async with _reopened_after_a_kill(
        tmp_path, monkeypatch, shape, plain_path=plain_path, recovered=recovered
    ) as app:
        discarded = await app.controller.discard_dispatch_recovery(app.session.id)
        assert discarded.accepted
        before = _calls(app)

        result = await resend_turn(app.controller, _last(app, "user").id)

        assert result.accepted, result.visible_copy
        route = "continue" if plain_path else "agent_first"
        assert [call[:2] for call in _calls(app)[len(before) :]] == [
            (route, "complete")
        ]
        assert _calls(app)[: len(before)] == before
        assert _redispatch_records(app) == [route]
        _assert_traced_as_sent(app, every_request=False)
        assert (await _act(app, "regenerate")).accepted
        _assert_traced_as_sent(app, every_request=False)
        await _send(app, "And then?")
        _assert_traced_as_sent(app, every_request=False)


def _unknown_postcommit(app, monkeypatch, nth):
    """The nth captured call commits its dispatch start, then its read-back
    fails: whether the provider got it is unknown."""
    from types import SimpleNamespace

    from tldw_chatbook.Chat.console_trace_errors import TraceCallPersistenceError
    from tldw_chatbook.Chat.console_trace_service import ConsoleTraceCallBoundary

    mark = ConsoleTraceCallBoundary.mark_dispatch_started
    seen = []

    def unknown(self, *args, **kwargs):
        result = mark(self, *args, **kwargs)
        seen.append(None)
        if len(seen) == nth:
            raise TraceCallPersistenceError(
                boundary=SimpleNamespace(dispatch_outcome="unknown")
            )
        return result

    monkeypatch.setattr(ConsoleTraceCallBoundary, "mark_dispatch_started", unknown)


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize(
    ("tool", "plain_path"),
    [(True, False), (False, True)],
    ids=["agent-tool", "plain_path"],
)
async def test_a_recovery_in_the_same_session_is_traced(
    tmp_path, monkeypatch, tool, plain_path
):
    """The card is pressed in the session where the delivery became unknown
    (the call is settled there): the Retry is traced, and so are the next
    messages. On the plain path, which reserves before the dispatch
    checkpoint, it is a Retry response that resumes the held request: the
    send's own call, recorded as dispatching the turn again."""
    from Tests.Chat.test_console_failed_call_retry_ownership import (
        _NATIVE_TOOL_CALL,
    )

    replies = []
    async with _console(
        tmp_path, monkeypatch, hosted=True, plain_path=plain_path, replies=replies
    ) as app:
        await _send(app, "Hello")
        if tool:
            replies.append(_NATIVE_TOOL_CALL)
        with monkeypatch.context() as patch:
            _unknown_postcommit(app, patch, 1 + tool)
            await app.controller.submit_draft("And now?", session_id=app.session.id)
        assert _states(app)[-1] == "error"
        replies.clear()
        before = _calls(app)

        result = await _retry_anyway(app)

        assert result.accepted, result.visible_copy
        route = "fresh" if plain_path else "agent_first"
        assert [call[:2] for call in _calls(app)[len(before) :]] == [
            (route, "complete")
        ]
        assert _redispatch_records(app) == [route]
        _assert_traced_as_sent(app, every_request=False)
        for text in ("And then?", "Finally?"):
            await _send(app, text)
            _assert_traced_as_sent(app, every_request=False)


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize(
    ("how", "plain_path", "prefill", "shape"),
    [
        ("unknown", False, True, "bare"),
        ("checkpoint", True, True, "bare"),
        ("checkpoint", True, False, "bare"),
        ("checkpoint", True, False, "agents_md"),
        ("checkpoint", True, False, "mixins"),
        ("checkpoint", True, False, "agents_md+mixins"),
        ("checkpoint", False, False, "bare"),
        ("resumed", True, False, "bare"),
    ],
    ids=[
        "unknown-agent-prefill",
        "checkpoint-plain_path-prefill",
        "checkpoint-plain_path",
        "checkpoint-plain_path-agents_md",
        "checkpoint-plain_path-mixins",
        "checkpoint-plain_path-agents_md+mixins",
        "checkpoint-agent",
        "resumed-plain_path",
    ],
)
async def test_a_retry_response_that_still_holds_its_request(
    tmp_path, monkeypatch, how, plain_path, prefill, shape
):
    """With a pinned prefill it is the send's own direct call, as before: sent
    and captured, with no re-dispatch record. Without one, on the plain path,
    the failed dispatch checkpoint left the call with an unknown delivery; the
    held Retry response goes ahead over it and is captured, and that call stays
    unknown (ADR-337 amendment 2026-11-30, owner decision 11; TASK-33621.213).
    Only that press: the held request resumed otherwise is still refused.
    """
    async with _console(
        tmp_path,
        monkeypatch,
        project="agents_md" in shape,
        hosted=True,
        plain_path=plain_path,
        mixins="mixins" in shape,
    ) as app:
        if prefill:
            app.store.set_session_pinned_prefill(app.session.id, "Sure:")
        with monkeypatch.context() as patch:
            if how == "unknown":
                _unknown_postcommit(app, patch, 1)
            else:

                def fails(*_args, **_kwargs):
                    raise RuntimeError("dispatch did not start")

                patch.setattr(
                    app.store.persistence.console_dispatch_repository, "cas_state", fails
                )
            await app.controller.submit_draft("Hello", session_id=app.session.id)
        assert app.sent == []
        before = len(_calls(app))

        if how == "resumed":
            recovery = app.store.dispatch_recovery_for_session(app.session.id)
            await app.controller.resume_durable_postcommit(recovery.preparation_id)
            assert app.sent == []
            assert app.reservation_errors == [
                "trace_fresh_turn_requires_owned_recovery"
            ]
            assert _states(app) == ["dispatch_unknown"]
            return
        await app.controller.retry_dispatch_recovery(app.session.id)

        assert len(app.sent) == 1
        assert app.reservation_errors == []
        if prefill:
            assert _redispatch_records(app) == []
            assert [call[:2] for call in _calls(app)[before:]] == [
                ("direct_prefill", "complete")
            ]
            return
        if not plain_path:
            # The agent path reserves no call before its checkpoint write: the
            # press is the turn's first call, captured as any send.
            assert before == 0
            assert _redispatch_records(app) == []
            assert [call[:2] for call in _calls(app)] == [("agent_first", "complete")]
            _assert_traced_as_sent(app, every_request=False)
            await _two_captured(app)
            return
        assert _redispatch_records(app) == ["fresh"]
        assert [call[:2] for call in _calls(app)[before - 1 :]] == [
            ("fresh", "dispatch_unknown"),
            ("fresh", "complete"),
        ]
        _assert_traced_as_sent(app, every_request=False)
        await _two_captured(app)


def test_only_a_redispatch_is_marked_held():
    """The held mark is a bool and only on a re-dispatched route descriptor
    (TASK-33621.213)."""
    from dataclasses import replace

    from tldw_chatbook.Chat.console_trace_provenance import (
        ConsoleRequestRoute,
        TraceProvenanceAlignmentError,
        request_route_provenance,
    )

    fresh = request_route_provenance(ConsoleRequestRoute.FRESH)

    assert replace(fresh, redispatch=True, held=True).held
    for bad in ({"held": True}, {"redispatch": True, "held": 1}):
        with pytest.raises(TraceProvenanceAlignmentError, match="held"):
            replace(fresh, **bad)


@pytest.mark.usefixtures("shut_down_console_controllers")
async def test_a_refused_retry_response_press_leaves_no_held_mark(
    tmp_path, monkeypatch
):
    """The held Retry response's mark lasts only for its press: a press the
    trace refuses for another reason leaves the held request unmarked, so no
    later resume of it can pass as that press (TASK-33621.213)."""
    async with _console(
        tmp_path, monkeypatch, project=False, hosted=True, plain_path=True
    ) as app:
        with monkeypatch.context() as patch:

            def fails(*_args, **_kwargs):
                raise RuntimeError("dispatch did not start")

            patch.setattr(
                app.store.persistence.console_dispatch_repository, "cas_state", fails
            )
            await app.controller.submit_draft("Hello", session_id=app.session.id)
        _refuse_next_reservation(monkeypatch)

        await app.controller.retry_dispatch_recovery(app.session.id)

        assert app.sent == []
        held = app.controller._durable_postcommit_continuations.values()
        assert [item.held_retry_response for item in held] == [False]


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize(
    ("refused", "saved"),
    [(True, True), (True, False), (False, False)],
    ids=["refused", "refused-unsaved", "unsaved"],
)
async def test_a_retry_anyway_refused_after_its_first_call_fails_its_reply(
    tmp_path, monkeypatch, refused, saved
):
    """Its first call was sent and asked for a tool; the trace then refuses the
    tool-loop call. The card is settled by a failed reply, whose queue is told
    so, and whose own Retry and the messages after it are sent and traced.
    When the reply's end cannot be saved, refused or not, the card comes back
    and can be pressed again."""
    from Tests.Chat.test_console_failed_call_retry_ownership import (
        _NATIVE_TOOL_CALL,
    )
    from tldw_chatbook.Chat.console_action_capture import TRACE_REFUSED_COPY

    async with _reopened_after_a_kill(tmp_path, monkeypatch, "agents_md") as app:
        settled = []
        settle = app.controller._settle_recovered_queue_owner

        async def watch(session_id, claimed, result):
            settled.append(result.terminal_status)
            return await settle(session_id, claimed, result)

        monkeypatch.setattr(app.controller, "_settle_recovered_queue_owner", watch)
        if refused:
            app.replies.append(_NATIVE_TOOL_CALL)
        with monkeypatch.context() as patch:
            if refused:
                _refuse_next_reservation(patch, after=1)
            if not saved:
                patch.setattr(
                    app.store, "settle_dispatch_recovery", lambda *_a, **_k: False
                )

            result = await _retry_anyway(app)

        assert len(app.sent) == 1
        app.reservation_errors.clear()
        card = app.store.dispatch_recovery_for_presentation(app.session.id)
        if saved:
            assert card is None
            assert result.visible_copy == TRACE_REFUSED_COPY
            assert _last(app, "assistant").status == "failed"
            assert [status.value for status in settled] == ["failed"]
            assert (await _retry_reply(app)).accepted
        else:
            assert not result.accepted and settled == []
            assert [(row.label, row.enabled) for row in card.actions] == [
                ("Retry anyway", True),
                ("Discard", True),
            ]
            assert (await _retry_anyway(app)).accepted
        _assert_traced_as_sent(app, every_request=False)
        await _send(app, "And then?")
        _assert_traced_as_sent(app, every_request=False)


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize("recovering", [True, False], ids=["retry_anyway", "retry"])
async def test_a_retry_whose_own_delivery_is_unknown(tmp_path, monkeypatch, recovering):
    """The Retry's call commits its dispatch start and cannot read it back: it
    may have been sent. A recovery card stays and can be pressed again; a
    failed reply stays failed and does not say that nothing was sent."""
    from tldw_chatbook.Chat.console_action_capture import TRACE_REFUSED_COPY

    async def fail_first(app, replies, kill):
        replies.append(_unauthorized())
        await app.controller.submit_draft("And now?", session_id=app.session.id)
        kill()

    async with _reopened_after_a_kill(
        tmp_path,
        monkeypatch,
        "agents_md",
        start_turn=None if recovering else fail_first,
    ) as app:
        press = _retry_anyway if recovering else _retry_reply
        _one_time_capture(app, True)
        with monkeypatch.context() as patch:
            _unknown_postcommit(app, patch, 1)
            result = await press(app)

        assert app.sent == [] and _next_capture(app) is None
        app.reservation_errors.clear()
        if recovering:
            assert not result.accepted
            card = app.store.dispatch_recovery_for_presentation(app.session.id)
            assert [row.label for row in card.actions] == ["Retry anyway", "Discard"]
        else:
            assert result.visible_copy == TRACE_REFUSED_COPY
            assert _last(app, "assistant").status == "failed"

        assert (await press(app)).accepted

        _assert_traced_as_sent(app, every_request=False)
        await _send(app, "And then?")
        _assert_traced_as_sent(app, every_request=False)


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize("now", ["off", "on"])
async def test_a_retry_keeps_the_capture_mode_of_its_press(tmp_path, monkeypatch, now):
    """The chat's Capture choice changes while the Retry prepares: it goes out
    as it was pressed, also with a pinned prefill, which a captured Retry
    refuses. The next message follows the new choice."""
    replies = []
    async with _console(
        tmp_path, monkeypatch, project=False, hosted=True, replies=replies
    ) as app:
        controller, session = app.controller, app.session.id
        await _failed_turn(app, replies)
        if now == "on":
            app.store.set_session_pinned_prefill(session, "Sure:")
            _chat_capture_off(app)
        apply = controller._apply_chat_dictionaries

        async def choose(*args, **kwargs):
            rows = await apply(*args, **kwargs)
            monkeypatch.setattr(controller, "_apply_chat_dictionaries", apply)
            app.store.replace_session_trace_privacy_override(
                session,
                capture_enabled=now == "on",
                pii_redaction_enabled=None,
                expected_policy_revision=controller.capture_policy_snapshot(
                    session
                ).policy_revision,
            )
            return rows

        monkeypatch.setattr(controller, "_apply_chat_dictionaries", choose)
        before = len(_calls(app))

        assert (await _retry_reply(app)).accepted

        assert len(_calls(app)) - before == (now == "off")
        app.store.set_session_pinned_prefill(session, None)
        await _send(app, "And then?")
        assert len(_calls(app)) - before == 1


@pytest.mark.usefixtures("shut_down_console_controllers")
async def test_a_cancelled_action_uses_up_the_one_time_choice_only_if_it_was_sent(
    tmp_path, monkeypatch
):
    """A Retry's, then a Regenerate's task is cancelled before its request goes
    out: the choice stays. Cancelled once the request is out, or when it may
    have been sent, it is used up."""
    import asyncio
    from types import SimpleNamespace

    from tldw_chatbook.Chat.console_trace_errors import TraceCallPersistenceError

    replies = []
    async with _console(tmp_path, monkeypatch, hosted=True, replies=replies) as app:
        await _failed_turn(app, replies)
        stream, idle = app.controller._stream_assistant_response, app.controller.run_state
        for action, sent in (
            ("retry", False),
            ("retry", True),
            ("regenerate", True),
            ("regenerate", "perhaps"),
            ("regenerate", False),
        ):
            _one_time_capture(app, True)

            async def cancelled(**kwargs):
                if sent == "perhaps":
                    raise TraceCallPersistenceError(
                        boundary=SimpleNamespace(dispatch_outcome="unknown")
                    )
                if sent:
                    await stream(**kwargs)
                raise asyncio.CancelledError

            with monkeypatch.context() as patch:
                patch.setattr(app.controller, "_stream_assistant_response", cancelled)
                try:
                    await _press(app, action)
                except asyncio.CancelledError:
                    assert sent != "perhaps"
                else:
                    assert sent == "perhaps"

            assert _next_capture(app) is (None if sent else True), (action, sent)
            app.controller._set_run_state(idle, session_id=app.session.id)


@pytest.mark.usefixtures("shut_down_console_controllers")
async def test_a_retry_anyway_that_is_refused_changes_nothing(tmp_path, monkeypatch):
    """Retry anyway of a temporary chat is refused before its checkpoint or
    reply changes, with the killed call as it was; a chat with a later
    Capture off sends it, untraced, and leaves the call to startup recovery."""
    from tldw_chatbook.Chat.console_action_capture import TEMPORARY_CAPTURE_COPY

    async with _reopened_after_a_kill(tmp_path, monkeypatch, "agents_md") as app:
        card = app.store.dispatch_recovery_for_session(app.session.id)
        before = (_turns(app), _calls(app), len(app.sent))
        with monkeypatch.context() as patch:
            patch.setattr(app.store, "session_is_ephemeral", lambda _session_id: True)

            result = await _retry_anyway(app)

        assert (result.accepted, result.visible_copy) == (False, TEMPORARY_CAPTURE_COPY)
        assert (_turns(app), _calls(app), len(app.sent)) == before
        after = app.store.dispatch_recovery_for_session(app.session.id)
        assert after.checkpoint == card.checkpoint
        _one_time_capture(app, False)

        assert (await _retry_anyway(app)).accepted

        assert _calls(app) == before[1]
        assert len(app.sent) == 1
        assert _next_capture(app) is None


def _cancel_while_preparing(monkeypatch):
    """The Retry's task is cancelled (the chat closes) while it saves its
    mix-in attempt, which both paths do before any provider."""
    import asyncio

    from tldw_chatbook.Chat.console_prompt_mixin_service import (
        ConsolePromptMixinService,
    )

    original = ConsolePromptMixinService.accept_attempt

    async def cancelled(*_args, **_kwargs):
        monkeypatch.setattr(ConsolePromptMixinService, "accept_attempt", original)
        raise asyncio.CancelledError

    monkeypatch.setattr(ConsolePromptMixinService, "accept_attempt", cancelled)


def _checkpoint_state(app):
    with app.db.transaction() as cursor:
        return cursor.execute(
            "SELECT state FROM console_dispatch_checkpoints"
        ).fetchone()[0]


async def test_a_retry_responses_dispatch_write_runs_once_on_the_chats_loop():
    """The agent bridge calls it from its own thread and loop: it writes on
    the chat's loop, once however many calls carry it, and refuses when the
    chat's loop has stopped (TASK-33621.209)."""
    import asyncio
    import threading
    from types import SimpleNamespace

    from tldw_chatbook.Chat.console_retry_capture import RetryDispatchCheckpoint

    writes = []

    def write(*args, **kwargs):
        writes.append((threading.get_ident(), args, kwargs))
        return object()

    store = SimpleNamespace(transition_dispatch_recovery_for_retry=write)
    entry = RetryDispatchCheckpoint(store, "chat", "reply", "attempt-2")

    await asyncio.to_thread(asyncio.run, entry())
    await entry()

    assert writes == [
        (
            threading.get_ident(),
            ("chat",),
            {
                "assistant_message_id": "reply",
                "new_attempt_id": "attempt-2",
                "expected_attempt_id": "attempt-2",
            },
        )
    ]

    async def made_on_a_loop_that_stops():
        return RetryDispatchCheckpoint(store, "chat", "reply", "attempt-3")

    stopped = await asyncio.to_thread(asyncio.run, made_on_a_loop_that_stops())
    with pytest.raises(RuntimeError, match="stopped before provider entry"):
        await stopped()
    assert len(writes) == 1


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize(
    ("refusal", "shape", "plain_path"),
    [
        ("reservation", "agents_md", False),
        ("binding", "bare", False),
        ("reservation", "bare", True),
        ("binding", "agents_md", True),
        ("cancelled", "agents_md", False),
        ("cancelled", "bare", True),
    ],
    ids=lambda value: value if isinstance(value, str) else ("agent", "plain")[value],
)
async def test_a_retry_response_that_is_not_sent_still_offers_retry_response(
    tmp_path, monkeypatch, refusal, shape, plain_path
):
    """The trace refuses a rebuilt Retry response at its reservation or its
    binding (Capture On), or its task is cancelled while it prepares (Capture
    Off). Its request never went out, so the card still says the response is
    waiting and offers Retry response; the press only gave the checkpoint its
    new attempt (ADR-079 amendment 2026-11-30). Pressed again, it is sent
    (TASK-33621.209). It used to come back as Retry anyway."""
    import asyncio
    from dataclasses import replace

    from tldw_chatbook.Chat.console_action_capture import ACTION_NOT_SENT_COPY

    async with _reopened_after_a_kill(
        tmp_path, monkeypatch, shape, kind="never_sent", plain_path=plain_path
    ) as app:
        card = app.store.dispatch_recovery_for_presentation(app.session.id)
        assert [row.label for row in card.actions] == ["Retry response", "Discard"]
        with monkeypatch.context() as patch:
            if refusal == "cancelled":
                _chat_capture_off(app)
                _cancel_while_preparing(patch)
                with pytest.raises(asyncio.CancelledError):
                    await _retry_anyway(app)
            else:
                if refusal == "reservation":
                    _refuse_next_reservation(patch)
                else:
                    _refuse_next_binding(patch)
                result = await _retry_anyway(app)
                assert (result.accepted, result.visible_copy) == (
                    False,
                    ACTION_NOT_SENT_COPY,
                )

        assert app.sent == []
        app.reservation_errors.clear()
        after = app.store.dispatch_recovery_for_presentation(app.session.id)
        assert after.checkpoint.attempt_id != card.checkpoint.attempt_id
        rotated = after.checkpoint.attempt_id
        assert after.checkpoint == replace(
            card.checkpoint,
            attempt_id=rotated,
            frozen_authority=replace(
                card.checkpoint.frozen_authority, attempt_id=rotated
            ),
            checkpoint_revision=card.checkpoint.checkpoint_revision + 1,
            assistant_message_version=card.checkpoint.assistant_message_version + 1,
        )
        assert after.visible_copy == "Response accepted; waiting for dispatch."
        assert [(row.label, row.enabled) for row in after.actions] == [
            ("Retry response", True),
            ("Discard", True),
        ]
        assert (after.runtime_active, after.in_flight) == (False, False)

        assert (await _retry_anyway(app)).accepted

        assert len(app.sent) == 1
        assert app.store.dispatch_recovery_for_session(app.session.id) is None


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize("plain_path", [False, True], ids=["agent", "plain"])
async def test_a_crash_during_a_retry_response_reopens_as_far_as_it_got(
    tmp_path, monkeypatch, plain_path
):
    """The app is killed while the trace reserves the Retry response's call:
    the press only rotated the checkpoint's attempt, so the chat reopens with
    Retry response. Killed while the provider holds the request, after the
    checkpoint moved to dispatch_started, it reopens with Retry anyway."""
    from contextlib import closing

    from tldw_chatbook.Chat.console_dispatch_repository import (
        ConsoleDispatchRepository,
    )
    from tldw_chatbook.Chat.console_trace_service import ConsoleTraceService
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

    copies = {}

    def kill(moment):
        if moment not in copies:
            copies[moment] = tmp_path / f"{moment}.sqlite"
            with (
                closing(sqlite3.connect(tmp_path / "two" / "chat.sqlite")) as source,
                closing(sqlite3.connect(copies[moment])) as copy,
            ):
                source.backup(copy)

    async with _reopened_after_a_kill(
        tmp_path, monkeypatch, "agents_md", kind="never_sent", plain_path=plain_path
    ) as app:
        reserve = ConsoleTraceService.prepare_current_surface_delta

        def reserving(self, *args, **kwargs):
            kill("reserved")
            return reserve(self, *args, **kwargs)

        monkeypatch.setattr(
            ConsoleTraceService, "prepare_current_surface_delta", reserving
        )
        app.replies.append(lambda: kill("sent"))
        conversation = app.session.persisted_conversation_id

        assert (await _retry_anyway(app)).accepted

    for moment, label in (("reserved", "Retry response"), ("sent", "Retry anyway")):
        with closing(CharactersRAGDB(copies[moment], "reopened")) as db:
            card = ConsoleDispatchRepository(db).reconcile_for_session(conversation)
            assert [row.label for row in card.actions] == [label, "Discard"], moment


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize("plain_path", [False, True], ids=["agent", "plain"])
async def test_a_retry_response_that_may_have_gone_out_shows_the_unknown_card(
    tmp_path, monkeypatch, plain_path
):
    """A press the trace refused sends nothing. The next press is answered,
    then its reply cannot be saved: the request went out, so the card says its
    delivery is unknown, offers Retry anyway, and the run says the recovery
    failed, not the earlier press's "Not sent"."""
    async with _reopened_after_a_kill(
        tmp_path, monkeypatch, "agents_md", kind="never_sent", plain_path=plain_path
    ) as app:
        with monkeypatch.context() as patch:
            _refuse_next_reservation(patch)
            assert not (await _retry_anyway(app)).accepted
        app.reservation_errors.clear()
        with app.db.transaction() as cursor:
            cursor.execute(
                "CREATE TRIGGER fail_retry_terminal_delete BEFORE DELETE ON "
                "console_dispatch_checkpoints BEGIN SELECT RAISE(ABORT, 'fail'); END"
            )

        result = await _retry_anyway(app)

        assert (result.accepted, result.visible_copy) == (
            False,
            "Response recovery failed. Try again or discard.",
        )
        assert len(app.sent) == 1
        card = app.store.dispatch_recovery_for_presentation(app.session.id)
        assert card.visible_copy == "Response delivery status is unknown."
        assert [row.label for row in card.actions] == ["Retry anyway", "Discard"]
        assert (card.runtime_active, card.in_flight) == (False, False)
        assert _checkpoint_state(app) == "dispatch_started"
        app.reservation_errors.clear()


def _checkpoint_row(app):
    with app.db.transaction() as cursor:
        return tuple(
            cursor.execute(
                "SELECT state, attempt_id FROM console_dispatch_checkpoints"
            ).fetchone()
        )


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize(
    ("plain_path", "captured"),
    [(False, True), (True, True), (False, False)],
    ids=["agent", "plain", "capture_off-agent"],
)
async def test_a_retry_response_whose_start_is_refused_keeps_its_card(
    tmp_path, monkeypatch, plain_path, captured
):
    """The start write at provider entry is refused (the checkpoint changed
    under it): nothing goes out and the card comes back as it was, with Retry
    response, as a refused write at the press did. It used to end the reply as
    failed with provider-error copy (TASK-33621.209 review A-m1), and with
    Capture Off on the agent path it still did (review round 2). The trace
    already committed the call's dispatch start, so it stays dispatch_unknown,
    the conservative record (ADR-079 amendment 2026-11-30)."""
    async with _reopened_after_a_kill(
        tmp_path,
        monkeypatch,
        "agents_md" if captured else "bare",
        kind="never_sent",
        plain_path=plain_path,
    ) as app:
        transition = app.store.transition_dispatch_recovery_for_retry
        refused = []

        def refuse_the_start(*args, **kwargs):
            if "state" not in kwargs and not refused:
                refused.append(kwargs)
                return None
            return transition(*args, **kwargs)

        if captured:
            _one_time_capture(app, True)
        else:
            _chat_capture_off(app)
        before = _calls(app)
        with monkeypatch.context() as patch:
            patch.setattr(
                app.store, "transition_dispatch_recovery_for_retry", refuse_the_start
            )

            result = await _retry_anyway(app)

        assert refused and app.sent == []
        if captured:
            assert _next_capture(app) is True  # nothing went out: the choice stays
        assert (result.accepted, result.visible_copy) == (
            False,
            "Response recovery failed. Try again or discard.",
        )
        card = app.store.dispatch_recovery_for_presentation(app.session.id)
        assert card.visible_copy == "Response accepted; waiting for dispatch."
        assert [(row.label, row.enabled) for row in card.actions] == [
            ("Retry response", True),
            ("Discard", True),
        ]
        app.reservation_errors.clear()

        assert (await _retry_anyway(app)).accepted

        assert len(app.sent) == 1
        route = "retry" if plain_path else "agent_first"
        assert [call[:2] for call in _calls(app)[len(before) :]] == (
            [(route, "dispatch_unknown"), (route, "complete")] if captured else []
        )
        if captured:
            _assert_traced_as_sent(app, every_request=False)


@pytest.mark.usefixtures("shut_down_console_controllers")
async def test_a_cancelled_retry_responses_worker_cannot_start_the_next_press(
    tmp_path, monkeypatch
):
    """Press 1's task is cancelled while its agent worker is about to call the
    provider, and press 2 rotates the attempt again. Press 1's worker then
    reaches its start write: it is refused, so press 1 sends nothing and the
    checkpoint keeps press 2's attempt, which press 2 sends once. It used to
    write press 1's attempt over press 2's, and both requests went out
    (TASK-33621.209 review A-I1)."""
    import asyncio
    import threading

    from tldw_chatbook.Chat import console_agent_bridge as bridge

    async with _reopened_after_a_kill(
        tmp_path, monkeypatch, "bare", kind="never_sent"
    ) as app:
        _chat_capture_off(app)
        original = bridge._StreamingModelAdapter.chat_call
        entered = [threading.Event(), threading.Event()]
        release = [threading.Event(), threading.Event()]
        calls = []

        first_done = threading.Event()

        def held(self, **kwargs):
            index = len(calls)
            calls.append(index)
            if index < 2:
                entered[index].set()
                release[index].wait(60)
            try:
                return original(self, **kwargs)
            finally:
                if index == 0:
                    first_done.set()

        transition = app.store.transition_dispatch_recovery_for_retry
        starts = []

        def recorded(*args, **kwargs):
            result = transition(*args, **kwargs)
            if "state" not in kwargs:
                starts.append(result is not None)
            return result

        monkeypatch.setattr(bridge._StreamingModelAdapter, "chat_call", held)
        monkeypatch.setattr(
            app.store, "transition_dispatch_recovery_for_retry", recorded
        )
        try:
            first = asyncio.create_task(_retry_anyway(app))
            assert await asyncio.to_thread(entered[0].wait, 60)
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
            second = asyncio.create_task(_retry_anyway(app))
            assert await asyncio.to_thread(entered[1].wait, 60)
            rotated = _checkpoint_row(app)
            assert rotated[0] == "accepted"

            release[0].set()
            assert await asyncio.to_thread(first_done.wait, 60)
            await asyncio.sleep(0.2)

            # Its press ended, so its start never reaches the store.
            assert (starts, app.sent, _checkpoint_row(app)) == ([], [], rotated)
            release[1].set()
            result = await asyncio.wait_for(second, 60)
        finally:
            for event in release:
                event.set()

        assert result.accepted, result.visible_copy
        assert (len(app.sent), starts) == (1, [True])
        assert _last(app, "assistant").content == "Hosted reply 1"


@pytest.mark.usefixtures("shut_down_console_controllers")
async def test_a_cancelled_retry_responses_worker_cannot_start_after_its_press_ended(
    tmp_path, monkeypatch
):
    """Press 1's task is cancelled while its agent worker is about to call the
    provider. Press 2 claims the card and is held before it rotates the
    attempt, so the checkpoint still names press 1's attempt when press 1's
    worker reaches its start write. The press ended, so the write is refused:
    press 1 sends nothing, press 2 sends once, and no run is left marked live.
    It used to send press 1's request and fail press 2 (TASK-33621.209 review
    round 2, P7)."""
    import asyncio
    import threading

    from tldw_chatbook.Chat import console_agent_bridge as bridge

    async with _reopened_after_a_kill(
        tmp_path, monkeypatch, "bare", kind="never_sent"
    ) as app:
        _chat_capture_off(app)
        original = bridge._StreamingModelAdapter.chat_call
        entered, release = threading.Event(), threading.Event()
        calls = []

        first_done = threading.Event()

        def held(self, **kwargs):
            calls.append(None)
            first = len(calls) == 1
            if first:
                entered.set()
                release.wait(60)
            try:
                return original(self, **kwargs)
            finally:
                if first:
                    first_done.set()

        resolve = app.controller._resolve_dispatch_retry_context
        resolving, go_on = asyncio.Event(), asyncio.Event()
        presses = []

        async def held_resolve(*args, **kwargs):
            presses.append(None)
            if len(presses) == 2:
                resolving.set()
                await go_on.wait()
            return await resolve(*args, **kwargs)

        transition = app.store.transition_dispatch_recovery_for_retry
        starts = []

        def recorded(*args, **kwargs):
            result = transition(*args, **kwargs)
            if "state" not in kwargs:
                starts.append(result is not None)
            return result

        monkeypatch.setattr(bridge._StreamingModelAdapter, "chat_call", held)
        monkeypatch.setattr(
            app.controller, "_resolve_dispatch_retry_context", held_resolve
        )
        monkeypatch.setattr(
            app.store, "transition_dispatch_recovery_for_retry", recorded
        )
        try:
            first = asyncio.create_task(_retry_anyway(app))
            assert await asyncio.to_thread(entered.wait, 60)
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
            pressed = _checkpoint_row(app)
            second = asyncio.create_task(_retry_anyway(app))
            await asyncio.wait_for(resolving.wait(), 60)

            release.set()
            assert await asyncio.to_thread(first_done.wait, 60)
            await asyncio.sleep(0.2)

            assert (starts, app.sent, _checkpoint_row(app)) == ([], [], pressed)
            go_on.set()
            result = await asyncio.wait_for(second, 60)
        finally:
            release.set()
            go_on.set()

        assert result.accepted, result.visible_copy
        assert (len(app.sent), starts) == (1, [True])
        assert _last(app, "assistant").content == "Hosted reply 1"
        assert app.store.dispatch_recovery_for_session(app.session.id) is None


@pytest.mark.usefixtures("shut_down_console_controllers")
async def test_a_later_call_through_a_started_retry_responses_gate_goes_out(
    tmp_path, monkeypatch
):
    """After a Retry response was sent, a later call through the same agent
    adapter (as a fleet child that outlives the turn makes) passes its start
    gate and goes out: a started gate never refuses, although its press has
    ended (TASK-33621.209 review round 3, P8)."""
    import asyncio

    from tldw_chatbook.Chat import console_agent_bridge as bridge
    from tldw_chatbook.Chat.console_trace_errors import TraceCallPersistenceError

    async with _reopened_after_a_kill(
        tmp_path, monkeypatch, "bare", kind="never_sent"
    ) as app:
        _chat_capture_off(app)
        adapters = []
        original = bridge._StreamingModelAdapter.chat_call

        def recorded(self, **kwargs):
            adapters.append(self)
            return original(self, **kwargs)

        monkeypatch.setattr(bridge._StreamingModelAdapter, "chat_call", recorded)
        assert (await _retry_anyway(app)).accepted
        assert len(app.sent) == 1

        def late():
            with adapters[0].child_lifeline():
                try:
                    adapters[0].chat_call(
                        messages_payload=[{"role": "user", "content": "late child"}]
                    )
                except Exception as error:  # noqa: BLE001 -- after its send
                    return error
            return None

        error = await asyncio.to_thread(late)

        assert len(app.sent) == 2, error
        assert not isinstance(error, TraceCallPersistenceError)


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize("plain_path", [False, True], ids=["agent", "plain"])
@pytest.mark.parametrize("refused", [False, True], ids=["sent", "refused"])
async def test_a_retry_response_of_an_automatic_turn_starts_then_records_once(
    tmp_path, monkeypatch, refused, plain_path
):
    """A Retry response of an Automatic Library turn searches again and
    replaces the turn's Library record (TASK-33621.83). As its request goes
    out, its checkpoint moves to dispatch_started and then its record is
    replaced, each once. One the trace refuses before dispatch does neither:
    its press only rotated the attempt (TASK-33621.209)."""
    from tldw_chatbook.Chat.console_library_preparation import RetryLibraryRecord

    writes = []
    async with _reopened_after_a_kill(
        tmp_path, monkeypatch, "evidence", kind="never_sent", plain_path=plain_path
    ) as app:
        transition = app.store.transition_dispatch_recovery_for_retry
        replace_record = RetryLibraryRecord._replace

        def checkpoint(*args, **kwargs):
            writes.append(getattr(kwargs.get("state"), "value", "dispatch_started"))
            return transition(*args, **kwargs)

        def record(self):
            writes.append("record")
            replace_record(self)

        monkeypatch.setattr(
            app.store, "transition_dispatch_recovery_for_retry", checkpoint
        )
        monkeypatch.setattr(RetryLibraryRecord, "_replace", record)
        with monkeypatch.context() as patch:
            if refused:
                _refuse_next_reservation(patch)

            result = await _retry_anyway(app)

        app.reservation_errors.clear()
        assert result.accepted is not refused, result.visible_copy
        assert writes == (
            ["accepted"] if refused else ["accepted", "dispatch_started", "record"]
        )
        assert ("SECOND-EVIDENCE" in json.dumps(app.sent)) is not refused


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize(
    ("press", "plain_path"), [("retry", False), ("resend", True)]
)
async def test_a_retry_the_app_crashed_in_can_be_pressed_again(
    tmp_path, monkeypatch, press, plain_path
):
    """The app is killed while the provider holds a Retry's request. A Retry
    has no recovery card: the reply offers Retry and Resend, which are sent
    and traced over the killed Retry's call, and so are the next messages."""
    from tldw_chatbook.Chat.console_turn_resend import resend_turn

    async def fail_and_retry(app, replies, kill):
        replies.append(_unauthorized())
        await app.controller.submit_draft("And now?", session_id=app.session.id)
        replies.append(kill)
        await _retry_reply(app)

    async with _reopened_after_a_kill(
        tmp_path,
        monkeypatch,
        "agents_md",
        plain_path=plain_path,
        start_turn=fail_and_retry,
    ) as app:
        assert _states(app) == ["complete", "error", "dispatch_started"]

        result = await (
            _retry_reply(app)
            if press == "retry"
            else resend_turn(app.controller, _last(app, "user").id)
        )

        assert result.accepted, result.visible_copy
        assert len(_redispatch_records(app)) == 2
        # Only Retry anyway closes the call it replaces (point 7).
        assert _states(app)[2] == "dispatch_started"
        _assert_traced_as_sent(app, every_request=False)
        for text in ("And then?", "Finally?"):
            await _send(app, text)
            _assert_traced_as_sent(app, every_request=False)


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize(
    ("retried_before", "plain_path"),
    [(False, False), (True, False)],
    ids=["retry_in_the_fork", "fork_of_a_retry"],
)
async def test_a_retry_and_a_fork(tmp_path, monkeypatch, retried_before, plain_path):
    """A turn that fails in a fork is retried over the fork's own rows, after
    the rows it inherited; and a fork of a retried reply goes on from it."""
    from Tests.Chat.test_console_fork_fresh_lineage import _fork_and_commit

    replies = []
    async with _console(
        tmp_path,
        monkeypatch,
        hosted=True,
        project=plain_path or retried_before,
        plain_path=plain_path,
        replies=replies,
    ) as app:
        if retried_before:
            await _failed_turn(app, replies)
            assert (await _retry_reply(app)).accepted
            _assert_traced_as_sent(app, every_request=False)
            assert _states(app) == ["complete", "error", "complete"]
        else:
            await _send(app, "Hello")
            await _send(app, "And now?")
        _fork_and_commit(app.db, app.store, _last(app, "assistant"))
        (fork,) = [row for row in app.store.sessions() if row.id != app.session.id]
        await app.store.hydrate_session_library_policy(fork.id)
        app.store.switch_session(fork.id)
        app.session = fork
        if not retried_before:
            replies.append(_unauthorized())
            await app.controller.submit_draft("In the fork", session_id=fork.id)
            assert _last(app, "assistant").status == "failed"
        before = _calls(app)

        result = await (
            _act(app, "regenerate") if retried_before else _retry_reply(app)
        )

        assert result.accepted, result.visible_copy
        assert _states(app)[len(before) :] == ["complete"]
        _assert_traced_as_sent(app, every_request=False)
        for text in ("And then?", "Finally?"):
            await _send(app, text)
            _assert_traced_as_sent(app, every_request=False)


#: What the plain path adds to a character chat's system row (TASK-33621.214).
_EMOTE_INSTRUCTION = "emit a standalone line exactly like `Emote: <state>`"


def _make_character_chat(app):
    """Rebind the harness chat to a character, as the Console picker does."""
    store = app.store
    character_id = int(app.db.add_character_card({"name": "Ava"}))
    session = next(item for item in store.sessions() if item.id == app.session.id)
    session.runtime_backend = "local"
    session.assistant_kind = "character"
    session.assistant_id = str(character_id)
    session.assistant_authority_id = None
    session.character_id = character_id
    _, _, persisted = store.swap_session_character_roleplay(
        app.session.id,
        character_name="Ava",
        system_template="You are {{char}}.",
        greeting_template="",
        global_default="User",
    )
    assert persisted


def _record_systems(app):
    """Record the leading system rows each provider request carried."""
    handler = app.gateway._chat_api_call_fn
    systems = []

    def recording(*args, **kwargs):
        systems.append(kwargs.get("system_message"))
        return handler(*args, **kwargs)

    app.gateway._chat_api_call_fn = recording
    return systems


def _traced_system(app):
    """The latest call's rebuilt system message."""
    from tldw_chatbook.Chat.console_trace_native_reader import (
        ConsoleTraceNativeReader,
    )

    with app.db.transaction() as cursor:
        (turn,) = cursor.execute(
            "SELECT turn_id FROM console_trace_calls ORDER BY rowid DESC LIMIT 1"
        ).fetchone()
    request = ConsoleTraceNativeReader(app.db).read_calls(turn)[-1].capture.request
    return request.get("system_message")


@pytest.mark.usefixtures("shut_down_console_controllers")
async def test_a_captured_character_chat_asks_for_its_emote_line(tmp_path, monkeypatch):
    """TASK-33621.214 (owner decision 2026-11-30, "Carry it, captured").

    A character chat's reply path adds the instruction that asks for an
    ``Emote:`` line, but a captured send, Regenerate and Retry sent the request
    frozen for the trace before it was added, so the character never changed
    expression. Each now carries it, as a Capture Off send does, and its trace
    call rebuilds exactly what the provider received.
    """
    replies = []
    async with _console(
        tmp_path, monkeypatch, project=False, hosted=True, replies=replies
    ) as app:
        await _send(app, "Hello")
        _make_character_chat(app)
        systems = _record_systems(app)
        before = len(_calls(app))

        await _send(app, "Who are you?")
        # Each trace call rebuilds the request the provider received.
        _assert_traced_as_sent(app)
        assert _traced_system(app) == systems[-1]
        await _act(app, "regenerate")
        _assert_traced_as_sent(app, every_request=False)
        assert _traced_system(app) == systems[-1]
        replies.append(_unauthorized())
        await app.controller.submit_draft("And now?", session_id=app.session.id)
        failed = _last(app, "assistant")
        assert failed.status == "failed"
        assert (await app.controller.retry_message(failed.id)).accepted
        _assert_traced_as_sent(app, every_request=False)
        assert _traced_system(app) == systems[-1]
        captured = list(systems)
        traced = [call[:2] for call in _calls(app)[before:]]
        _chat_capture_off(app)
        await _send(app, "One more?")

    # The send, the Regenerate, the failed turn and its Retry.
    assert traced == [
        ("fresh", "complete"),
        ("regenerate", "complete"),
        ("fresh", "error"),
        ("retry", "complete"),
    ]
    assert len(captured) == 4  # the send, the Regenerate, the failed turn, the Retry
    for system in captured:
        assert system.startswith("You are Ava.")
        assert _EMOTE_INSTRUCTION in system
    assert systems[-1] == captured[0]  # the Capture Off send carries the same


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize(
    ("reply", "artifact"),
    [
        ("Emote: happy\nGlad to meet you.", "matches"),
        ("I am Ava.\nEmote: happy\nGlad to meet you.", "matches"),
        ("I am Ava.\nEmote: happy\nGlad to meet you.", "differs"),
    ],
    ids=["emote-first", "emote-middle", "artifact-differs"],
)
async def test_the_message_after_a_captured_continue_with_an_emote_line_is_sent(
    tmp_path, monkeypatch, reply, artifact
):
    """Fix round 1 of TASK-33621.214 (review A-I1).

    The reply path saves a character's reply without its ``Emote:`` lines, so
    settlement keeps the response as a sanitized artifact. The send after a
    Continue carries that saved reply in place of the Continue's own rows, and
    its proof accepted only a verified reply, so the message stopped at "Trace
    capture could not start". It now accepts the saved reply when it is the
    response less its directive lines, byte for byte; when the stored response
    and the saved reply differ otherwise (the negative control), it refuses.
    """
    from dataclasses import replace

    from tldw_chatbook.Character_Chat import emote_directives

    replies = []
    async with _console(
        tmp_path, monkeypatch, project=False, hosted=True, replies=replies
    ) as app:
        await _send(app, "Hello")
        _make_character_chat(app)
        systems = _record_systems(app)
        replies.append({"role": "assistant", "content": "I am"})
        await _send(app, "Who are you?")
        replies.append({"role": "assistant", "content": reply})
        assert (await _act(app, "continue")).accepted
        assert "Emote:" not in _last(app, "assistant").content
        assert [call[:2] for call in _calls(app)[-1:]] == [("continue", "complete")]
        if artifact == "differs":
            parse = emote_directives.parse_character_emote_directives
            monkeypatch.setattr(
                emote_directives,
                "parse_character_emote_directives",
                lambda text: replace(parse(text), clean_text=parse(text).clean_text + "!"),
            )

        result = await app.controller.submit_draft("Finally?", session_id=app.session.id)

        if artifact == "differs":
            assert app.reservation_errors == ["unsupported_surface_change"]
            assert app.controller.run_state.status.value == "blocked"
            return
        assert result.accepted
        assert [call[:2] for call in _calls(app)[-1:]] == [("fresh", "complete")]
        _assert_traced_as_sent(app, every_request=False)
        assert _traced_system(app) == systems[-1]


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize(
    "artifact",
    ["matches", "differs", "email-edited", "text-edited", "later-generation"],
)
async def test_the_message_after_a_captured_continue_with_an_emote_line_under_pii(
    tmp_path, monkeypatch, artifact
):
    """TASK-33621.214 review A2-m2: with PII redaction on, the stored response
    is redacted by the call's frozen ruleset, and the proof refused it. It now
    redacts the saved reply by the same ruleset before the exact comparison;
    a reply that still differs (the negative control) is refused.

    Review round 3: two texts that differ only inside a redacted span redact
    alike, so a reply the user edited there (``email-edited``) was taken for
    the call's own. The carried revision must also be the one the generation
    wrote, with none after it; an edit elsewhere (``text-edited``) is refused
    by the content too."""
    from dataclasses import replace

    from tldw_chatbook.Character_Chat import emote_directives

    replies = []
    async with _console(
        tmp_path, monkeypatch, project=False, hosted=True, replies=replies
    ) as app:
        controller, session = app.controller, app.session.id
        app.store.replace_session_trace_privacy_override(
            session,
            capture_enabled=True,
            pii_redaction_enabled=True,
            expected_policy_revision=controller.capture_policy_snapshot(
                session
            ).policy_revision,
        )
        await _send(app, "Hello")
        _make_character_chat(app)
        replies.append({"role": "assistant", "content": "I am"})
        await _send(app, "Who are you?")
        replies.append(
            {
                "role": "assistant",
                "content": "Ava. Write to ava@example.com.\nEmote: happy\nGlad to meet you.",
            }
        )
        assert (await _act(app, "continue")).accepted
        with app.db.transaction() as cursor:
            redacting, stored = cursor.execute(
                "SELECT p.pii_redaction_enabled, a.sanitized_bytes "
                "FROM console_trace_calls c "
                "JOIN console_trace_policies p ON p.policy_id = c.policy_id "
                "JOIN console_trace_response_links l ON l.call_id = c.call_id "
                "JOIN console_trace_artifacts a ON a.artifact_id = l.artifact_id "
                "ORDER BY c.rowid DESC LIMIT 1"
            ).fetchone()
        # The Continue's call was captured under PII redaction, and its stored
        # response is redacted and keeps its Emote line.
        assert redacting and b"ava@example.com" not in bytes(stored)
        assert b"Emote: happy" in bytes(stored)
        if artifact == "differs":
            parse = emote_directives.parse_character_emote_directives
            monkeypatch.setattr(
                emote_directives,
                "parse_character_emote_directives",
                lambda text: replace(parse(text), clean_text=parse(text).clean_text + "!"),
            )
        elif artifact == "later-generation":
            # Review round 4: a later generation write of the reply (a variant
            # swipe writes one), differing only inside the redacted address.
            reply = _last(app, "assistant")
            content = reply.content.replace("ava@example.com", "bob@example.org")
            app.store.persistence.replace_assistant_generation_projection(
                message_id=reply.persisted_message_id,
                content=content,
                thinking_blocks_json=None,
                provider_continuation_json=None,
                assistant_generation_state="complete",
                usage_json=None,
            )
            reply.content = content
        elif artifact.endswith("-edited"):
            reply = _last(app, "assistant")
            old, new = (
                ("ava@example.com", "bob@example.org")
                if artifact == "email-edited"
                else ("Glad", "Happy")
            )
            app.store.update_message_content(reply.id, reply.content.replace(old, new))

        await app.controller.submit_draft("Finally?", session_id=session)

        if artifact != "matches":
            assert app.reservation_errors == ["unsupported_surface_change"]
            return
        assert app.reservation_errors == []
        assert [call[:2] for call in _calls(app)[-1:]] == [("fresh", "complete")]


# The next message after a turn of unknown delivery, or one answered without
# capture, re-records that turn (ADR-337 amendment 2026-11-30, owner
# decision; TASK-33621.207, TASK-33621.216, TASK-42658).


def _stopped_while_held(app, done):
    """A provider reply that holds the request until Stop is pressed."""
    import asyncio
    import time

    loop = asyncio.get_running_loop()

    def hold():
        loop.call_soon_threadsafe(app.controller.stop_active_run)
        time.sleep(0.6)
        done.set()
        return {"role": "assistant", "content": "Too late."}

    return hold


async def _settled(app, done):
    import asyncio

    for _ in range(80):
        await asyncio.sleep(0.05)
        if done.is_set() and not {"reserved", "dispatch_started"} & set(_states(app)):
            # The provider thread records its late request before returning.
            await asyncio.sleep(0.1)
            return


async def _two_captured(app):
    for text in ("And then?", "Finally?"):
        await _send(app, text)
        _assert_traced_as_sent(app, every_request=False)


async def _stop_a_continue(app, replies):
    """Two turns, then a Continue of the last reply stopped before any of it."""
    import threading

    done = threading.Event()
    await _send(app, "Hello")
    await _send(app, "And now?")
    replies.append(_stopped_while_held(app, done))
    await _act(app, "continue")
    await _settled(app, done)
    assert _states(app)[-1] == "dispatch_unknown"


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize(
    ("what", "shape", "plain_path"),
    [
        ("send", "agents_md", False),
        ("send", "mixins", True),
        ("regenerate", "mixins", False),
        ("retry", "agents_md+mixins", False),
        ("retry", "mixins", True),
    ],
    ids=lambda value: {True: "plain_path", False: "agent"}.get(value, value),
)
async def test_the_message_after_a_stop_before_any_response_is_captured(
    tmp_path, monkeypatch, what, shape, plain_path
):
    """Stop while the provider holds the request: the call's delivery stays
    unknown, never reported failed or never sent, and the next messages are
    sent and captured (TASK-33621.216)."""
    import threading

    replies, done = [], threading.Event()
    async with _console(
        tmp_path,
        monkeypatch,
        project="agents_md" in shape,
        hosted=True,
        plain_path=plain_path,
        mixins="mixins" in shape,
        replies=replies,
    ) as app:
        await _send(app, "Hello")
        if what == "send":
            replies.append(_stopped_while_held(app, done))
            await app.controller.submit_draft("And now?", session_id=app.session.id)
        elif what == "regenerate":
            await _send(app, "And now?")
            replies.append(_stopped_while_held(app, done))
            await _act(app, "regenerate")
        else:
            replies.append(_unauthorized())
            await app.controller.submit_draft("And now?", session_id=app.session.id)
            replies.append(_stopped_while_held(app, done))
            await _retry_reply(app)
        await _settled(app, done)
        stopped = _states(app)[-1]
        assert stopped == "dispatch_unknown"

        await _two_captured(app)

        assert _states(app)[-3] == stopped


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize(
    ("shape", "plain_path", "stops"),
    [
        ("agents_md", False, 2),
        ("mixins", False, 2),
        ("mixins", True, 3),
        ("agents_md+mixins", False, 2),
    ],
    ids=["agents_md-agent-2", "mixins-agent-2", "mixins-plain_path-3", "both-agent-2"],
)
async def test_the_message_after_stops_in_a_row_is_captured(
    tmp_path, monkeypatch, shape, plain_path, stops
):
    """Each message is stopped before any reply; each next one re-records the
    turn before it, the one re-recorded by a stopped call too, and the
    messages after the last Stop are captured (TASK-33621.216)."""
    import threading

    replies = []
    async with _console(
        tmp_path,
        monkeypatch,
        project="agents_md" in shape,
        hosted=True,
        plain_path=plain_path,
        mixins="mixins" in shape,
        replies=replies,
    ) as app:
        await _send(app, "Hello")
        for stop in range(stops):
            done = threading.Event()
            replies.append(_stopped_while_held(app, done))
            await app.controller.submit_draft(
                f"Stopped {stop}?", session_id=app.session.id
            )
            await _settled(app, done)
            assert app.reservation_errors == []
            assert _states(app)[-1] == "dispatch_unknown"

        await _two_captured(app)

        assert _states(app)[1 : stops + 1] == ["dispatch_unknown"] * stops


#: The shapes whose trace planner lines differ (per-test line coverage of the
#: six planner modules, review rounds 2 and 3 of round 31): on the plain path
#: AGENTS.md goes into the system prompt and changes no planner line, and the
#: other shapes take lines these four already reach.
_STOPPED_CONTINUE_SHAPES = [
    ("bare", False),
    ("bare", True),
    ("agents_md", False),
    ("mixins", False),
]


def _shape_ids(values):
    return {True: "plain_path", False: "agent"}.get(values, values)


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize(
    ("shape", "plain_path"), _STOPPED_CONTINUE_SHAPES, ids=_shape_ids
)
async def test_the_message_after_a_stopped_continue_is_captured_without_a_refusal(
    tmp_path, monkeypatch, shape, plain_path
):
    """A Continue stopped before any reply. The next message replaces the
    Continue's instruction row with its own, a one-item replacement (with
    AGENTS.md on the agent path its project rows come too, and the re-record
    plans it instead), and the message after it is a send after a send, so
    both are captured and no refused trace reservation is logged. The stopped
    call keeps `dispatch_unknown` and bears no response (TASK-33621.221)."""
    from tldw_chatbook.Chat import console_send_diagnostics

    stopped_call = (
        "SELECT state, response_started_at, settled_at, outcome, ("
        "SELECT COUNT(*) FROM console_trace_response_links l "
        "WHERE l.call_id = c.call_id) FROM console_trace_calls c "
        "ORDER BY rowid LIMIT 1 OFFSET 2"
    )
    replies = []
    async with _console(
        tmp_path,
        monkeypatch,
        project="agents_md" in shape,
        hosted=True,
        plain_path=plain_path,
        mixins="mixins" in shape,
        replies=replies,
    ) as app:
        await _stop_a_continue(app, replies)
        with app.db.transaction() as cursor:
            stopped = tuple(cursor.execute(stopped_call).fetchone())
        stages = []
        record = console_send_diagnostics.record_send_stage

        def recorded(phase, status="entered", **kwargs):
            stages.append((phase, status))
            return record(phase, status, **kwargs)

        monkeypatch.setattr(console_send_diagnostics, "record_send_stage", recorded)

        await _two_captured(app)

        assert ("trace_reservation", "failed") not in stages
        assert stopped[:2] == ("dispatch_unknown", None) and stopped[4] == 0
        with app.db.transaction() as cursor:
            assert tuple(cursor.execute(stopped_call).fetchone()) == stopped


# A rewritten tail's oldest kept row may hang off a reply the request skips
# (ADR-337 amendment 2026-12-03, owner decision 15; TASK-33621.240).


def _call_rows(app):
    """Every call's state, response start, settlement, outcome and number
    of response links, oldest first: what the trace reports about it."""
    with app.db.transaction() as cursor:
        return [
            tuple(row)
            for row in cursor.execute(
                "SELECT call_id, state, response_started_at, settled_at, outcome, "
                "(SELECT COUNT(*) FROM console_trace_response_links l "
                "WHERE l.call_id = c.call_id) FROM console_trace_calls c "
                "ORDER BY rowid"
            ).fetchall()
        ]


async def _stopped_then_off(app, replies, stopped):
    """A Continue (or a send) stopped before any reply, then one message
    sent with a one-time Capture Off; returns the calls before it."""
    import threading

    if stopped == "continue":
        await _stop_a_continue(app, replies)
    else:
        done = threading.Event()
        await _send(app, "Hello")
        replies.append(_stopped_while_held(app, done))
        await app.controller.submit_draft("And now?", session_id=app.session.id)
        await _settled(app, done)
    assert _states(app)[-1] == "dispatch_unknown"
    before = _call_rows(app)
    _one_time_capture(app, False)
    await _send(app, "Off")
    assert _call_rows(app) == before
    return before


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize(
    ("shape", "plain_path"),
    [("agents_md", False), ("bare", True), ("mixins", True)],
    ids=_shape_ids,
)
async def test_a_capture_off_message_after_a_stopped_continue_then_captured_ones(
    tmp_path, monkeypatch, shape, plain_path
):
    """A Continue stopped before any reply, then one message with Capture
    Off: the next messages' rewritten history starts at that message, which
    hangs off the stopped Continue's empty reply; the request skips it, and
    the messages are captured. The stopped call keeps its row (owner
    decision 15; TASK-33621.240)."""
    replies = []
    async with _console(
        tmp_path,
        monkeypatch,
        project="agents_md" in shape,
        hosted=True,
        plain_path=plain_path,
        mixins="mixins" in shape,
        replies=replies,
    ) as app:
        before = await _stopped_then_off(app, replies, "continue")

        await _two_captured(app)

        assert _call_rows(app)[: len(before)] == before


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize(
    ("shape", "plain_path", "refused"),
    [
        ("bare", True, None),
        ("agents_md", False, None),
        ("mixins", True, "count_or_span"),
        ("agents_md+mixins", False, "count_or_span"),
    ],
    ids=[
        "bare-plain_path",
        "agents_md-agent",
        "mixins-plain_path",
        "agents_md+mixins-agent",
    ],
)
async def test_a_capture_off_message_after_a_stopped_send_then_a_captured_one(
    tmp_path, monkeypatch, shape, refused, plain_path
):
    """The same after a stopped send. In mix-in chats the next request
    restores the stopped turn's saved user, and the Capture Off message
    hangs off its empty reply inside the history, not at its oldest row:
    still refused (`unsupported_surface_change`, `count_or_span`), before
    the provider is contacted (owner decision 15 keeps 4 of 8 refused)."""
    from tldw_chatbook.Chat import console_send_diagnostics

    replies = []
    async with _console(
        tmp_path,
        monkeypatch,
        project="agents_md" in shape,
        hosted=True,
        plain_path=plain_path,
        mixins="mixins" in shape,
        replies=replies,
    ) as app:
        before = await _stopped_then_off(app, replies, "send")
        kinds = []
        record = console_send_diagnostics.record_send_stage

        def recorded(phase, status="entered", **kwargs):
            kinds.append(kwargs.get("surface_refusal_kind"))
            return record(phase, status, **kwargs)

        monkeypatch.setattr(console_send_diagnostics, "record_send_stage", recorded)
        sent = len(app.sent)

        if refused is None:
            await _send(app, "And then?")
            _assert_traced_as_sent(app, every_request=False)
        else:
            await app.controller.submit_draft("And then?", session_id=app.session.id)
            assert app.reservation_errors == ["unsupported_surface_change"]
            assert [kind for kind in kinds if kind] == [refused]
            assert len(app.sent) == sent

        assert _call_rows(app)[: len(before)] == before


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize(
    ("first", "action", "plain_path"),
    [
        ("send", "regenerate", False),
        ("continue", "regenerate", True),
        ("edit", "regenerate", False),
    ],
    ids=lambda value: {True: "plain_path", False: "agent"}.get(value, value),
)
async def test_the_message_after_an_action_over_a_skipped_failed_reply_in_a_mixin_chat(
    tmp_path, monkeypatch, first, action, plain_path
):
    """A reply fails empty (a send's outage, or a failed Continue or Edit &
    resend) and the request skips it; the next turn is sent, then
    Regenerated or edited and resent. The message after that action's run
    restores the run's user, which hangs off the skipped reply: captured,
    and the failed calls keep their rows (owner decision 15;
    TASK-33621.240). Every shape with a Regenerate or Edit & resend as the
    action was refused before (a Continue as the action was captured); these
    three cover every line of the trace planner modules the twelve reach
    (per-test coverage, review round 2), and the probe measured all of
    them captured."""
    replies = []
    async with _console(
        tmp_path,
        monkeypatch,
        project=False,
        hosted=True,
        plain_path=plain_path,
        mixins=True,
        replies=replies,
    ) as app:
        await _after_a_skipped_failed_reply(app, replies, first)
        before = _call_rows(app)

        assert (await _act(app, action)).accepted
        await _send(app, "And after?")

        _assert_traced_as_sent(app, every_request=False)
        assert _call_rows(app)[: len(before)] == before


@pytest.mark.usefixtures("shut_down_console_controllers")
async def test_a_skipped_reply_that_changes_before_binding_is_refused(
    tmp_path, monkeypatch
):
    """The skip is proven again at dispatch binding: when the stopped
    Continue's empty reply gains text between planning and binding, the
    binding refuses (`rewritten_tail_unavailable`), nothing reaches the
    provider, and the stopped call keeps its row (TASK-33621.240)."""
    from tldw_chatbook.Chat import console_trace_rewritten_tail as tails
    from tldw_chatbook.Chat.console_trace_service import ConsoleTraceService

    replies = []
    async with _console(
        tmp_path, monkeypatch, project=False, hosted=True, replies=replies
    ) as app:
        before = await _stopped_then_off(app, replies, "continue")
        (skipped,) = [
            row
            for row in app.store.messages_for_session(app.session.id)
            if row.role.value == "assistant" and not row.content
        ]
        persist, validate = ConsoleTraceService.persist_request, tails.validate_rewritten_tail
        refusals = []

        def late_text(self, *args, **kwargs):
            monkeypatch.setattr(ConsoleTraceService, "persist_request", persist)
            # The messages after it stay, so only the skip's own recheck
            # (`unanswered_reply`) can refuse.
            assert app.store.persistence.update_message_content(
                message_id=skipped.persisted_message_id,
                content="Late text.",
                image_data=None,
                image_mime_type=None,
                preserve_descendants=True,
            )
            return persist(self, *args, **kwargs)

        def recheck(*args, **kwargs):
            try:
                return validate(*args, **kwargs)
            except ValueError as exc:
                refusals.append(exc.args)
                raise

        monkeypatch.setattr(ConsoleTraceService, "persist_request", late_text)
        monkeypatch.setattr(tails, "validate_rewritten_tail", recheck)
        sent = len(app.sent)

        await app.controller.submit_draft("And then?", session_id=app.session.id)

        assert refusals == [("rewritten_tail_unavailable",)]
        assert len(app.sent) == sent
        assert app.controller.run_state.status.value == "blocked"
        assert _call_rows(app)[: len(before)] == before


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize("how", ["refused", "error", "own", "outside"])
async def test_a_re_record_that_does_not_go_ahead_records_one_refusal(
    tmp_path, monkeypatch, how
):
    """After a stopped Continue in an AGENTS.md agent chat the next message's
    first plan keeps its refusal's record back for a re-record. When the
    re-record is refused with a code that records nothing, or an error is
    raised after the record was kept back, that record is written; when the
    re-record plan records its own refusal, only that one is (TASK-33621.216).
    Since owner decision 15 (TASK-33621.240) the real first plan admits this
    journey, so the test makes it refuse as the shape planner does. A first
    refusal outside `_REFUSALS_A_RERECORD_MAY_LIFT` (`outside`) is never
    re-recorded: no re-record plan runs, and that refusal stands.
    """
    from tldw_chatbook.Chat import (
        console_send_diagnostics,
        console_trace_runtime,
        console_trace_service,
    )

    replies = []
    async with _console(tmp_path, monkeypatch, hosted=True, replies=replies) as app:
        await _stop_a_continue(app, replies)
        if how == "error":
            read = console_trace_runtime.after_action_call

            def failed(*args, **kwargs):
                if kwargs.get("rerecord"):
                    raise sqlite3.OperationalError("disk I/O error")
                return read(*args, **kwargs)

            monkeypatch.setattr(console_trace_runtime, "after_action_call", failed)
        service = console_trace_service.ConsoleTraceService
        rerecords = []

        def planned(self, *args, **kwargs):
            if not getattr(kwargs.get("after_action"), "rerecord", None):
                kwargs["deferred_refusals"].append(
                    lambda: console_send_diagnostics.record_send_stage(
                        "trace_reservation",
                        "failed",
                        surface_refusal_kind="count_or_span",
                    )
                )
                raise ValueError(
                    "completed_tool_turn_policy"
                    if how == "outside"
                    else "unsupported_surface_change"
                )
            rerecords.append(how)
            if how == "refused":
                raise ValueError("trace_turn_unavailable")
            kwargs["deferred_refusals"].append(
                lambda: console_send_diagnostics.record_send_stage(
                    "trace_reservation", "failed", surface_refusal_kind="own"
                )
            )
            raise ValueError("unsupported_surface_change")

        monkeypatch.setattr(service, "prepare_current_surface_delta", planned)
        kinds = []
        record = console_send_diagnostics.record_send_stage

        def recorded(phase, status="entered", **kwargs):
            kinds.append(kwargs.get("surface_refusal_kind"))
            return record(phase, status, **kwargs)

        monkeypatch.setattr(console_send_diagnostics, "record_send_stage", recorded)

        await app.controller.submit_draft("And then?", session_id=app.session.id)

        assert app.reservation_errors == [
            {
                "refused": "trace_turn_unavailable",
                "error": "disk I/O error",
                "own": "unsupported_surface_change",
                "outside": "completed_tool_turn_policy",
            }[how]
        ]
        assert [kind for kind in kinds if kind is not None] == [
            "own" if how == "own" else "count_or_span"
        ]
        assert rerecords == ([how] if how in {"refused", "own"} else [])


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize(
    ("what", "shape", "plain_path", "recovered"),
    [
        ("retry", "mixins", False, False),
        ("retry", "agents_md", False, True),
        ("retry", "mixins", True, True),
        ("regenerate", "agents_md", False, True),
        ("regenerate", "mixins", True, False),
    ],
    ids=lambda value: {True: "on", False: "off"}.get(value, value),
)
async def test_the_message_after_a_crash_during_a_retry_or_regenerate_is_captured(
    tmp_path, monkeypatch, what, shape, plain_path, recovered
):
    """The app is killed while the provider holds the request; reopened
    (before or after startup recovery), the next messages are sent and
    captured, and the killed call keeps its state (TASK-33621.207)."""

    async def start(app, replies, kill):
        if what == "retry":
            replies.append(_unauthorized())
            await app.controller.submit_draft("And now?", session_id=app.session.id)
            replies.append(kill)
            await _retry_reply(app)
        else:
            await _send(app, "And now?")
            replies.append(kill)
            await _act(app, "regenerate")

    async with _reopened_after_a_kill(
        tmp_path,
        monkeypatch,
        shape,
        plain_path=plain_path,
        recovered=recovered,
        start_turn=start,
    ) as app:
        killed = "dispatch_unknown" if recovered else "dispatch_started"
        assert _states(app)[-1] == killed

        await _two_captured(app)

        assert _states(app)[-3] == killed


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize("shape", ["mixins", "agents_md", "agents_md+mixins"])
async def test_the_message_after_send_without_capture_is_captured(
    tmp_path, monkeypatch, shape
):
    """The turn's captured first call fails, the trace card's Send without
    capture answers it; the next messages are sent and captured, and the
    failed call stays failed (TASK-42658)."""
    from Tests.UI.test_console_provider_error_copy import answer_http

    async with _retry_console(tmp_path, monkeypatch, shape, hosted=True) as app:
        answer_http(monkeypatch, [200, 429, 200], [])
        _fails(app, monkeypatch, (3,))
        await _send(app, "Hello")
        await app.controller.submit_draft("And now?", session_id=app.session.id)
        card = app.controller.trace_call_recovery_preparation()
        assert (await app.controller.send_without_capture(card.preparation_id)).accepted
        app.reservation_errors.clear()
        before = _states(app)

        for text in ("And then?", "Finally?"):
            await _send(app, text)
            assert app.reservation_errors == []
            assert app.controller.run_state.status.value == "completed"

        assert _states(app) == [*before, "complete", "complete"]
        assert before[-1] == "error"


@pytest.mark.parametrize(
    ("state", "expected"),
    [
        (
            "state='dispatch_started', outcome=NULL, response_started_at=NULL, "
            "settled_at=NULL",
            "unknown",
        ),
        ("state='dispatch_unknown', outcome=NULL, response_started_at=NULL", "unknown"),
        ("state='error', outcome='error', response_started_at=NULL", "failed"),
        ("state='error', outcome='error'", None),
        (
            "state='reserved', outcome=NULL, dispatch_started_at=NULL, "
            "response_started_at=NULL, settled_at=NULL",
            None,
        ),
        ("state='stopped', outcome='stopped'", None),
    ],
    ids=["killed", "unknown", "failed", "answering", "reserved", "stopped"],
)
async def test_which_last_calls_of_a_turn_the_next_send_may_re_record(
    ledger, state, expected
):
    """A turn whose last call bore nothing and whose delivery is unknown, or
    which failed; a reservation, a call that bore a response, and one that
    settled otherwise keep their own proofs (ADR-337 amendment 2026-11-30)."""
    from tldw_chatbook.Chat.console_trace_action_calls import after_action_call
    from tldw_chatbook.Chat.console_trace_provenance import ConsoleRequestRoute
    from tldw_chatbook.Chat.console_trace_service import ConsoleTraceService
    from tldw_chatbook.Chat.console_trace_repository import ConsoleTraceRepository

    hello_id, hello = ledger.message("hello")
    await ledger.send(ConsoleRequestRoute.FRESH, [({"role": "user", "content": "hello"}, hello)])
    connection = ledger.database.get_connection()
    call_id, segment_id = connection.execute(
        "SELECT call_id, segment_id FROM console_trace_calls"
    ).fetchone()
    _forge_call(ledger.database, call_id, state + ", usage_json=NULL")
    with ledger.database.transaction() as cursor:
        for (trigger,) in cursor.execute(
            "SELECT name FROM sqlite_master WHERE type = 'trigger' "
            "AND tbl_name = 'console_trace_response_links'"
        ).fetchall():
            cursor.execute(f"DROP TRIGGER {trigger}")
        cursor.execute("DELETE FROM console_trace_response_links")
    service = ConsoleTraceService(ConsoleTraceRepository())

    with ledger.database.transaction() as cursor:
        found = after_action_call(service, cursor, segment_id=segment_id, rerecord=True)
        as_action = after_action_call(service, cursor, segment_id=segment_id)

    assert as_action is None
    assert (found and found.rerecord) == expected
    if expected:
        assert (found.turn_id, found.latest_call_id, found.response_revision_id) == (
            hello_id,
            call_id,
            None,
        )


def test_a_re_recorded_turn_carries_only_its_untraced_replies():
    """After its user row: none, or its saved replies that no call of the
    turn bore; one at least when its last call failed. A call of the turn
    whose response is linked only as a sanitized artifact (an Emote-stripped
    reply) names no message, so the turn carries no reply then."""
    from tldw_chatbook.Chat.console_trace_action_calls import AfterActionCall
    from tldw_chatbook.Chat.console_trace_rewritten_tail import _untraced_replies

    database = sqlite3.connect(":memory:")
    database.executescript(
        "CREATE TABLE console_trace_semantic_revisions (revision_id, normalized_role);"
        "CREATE TABLE console_trace_response_links"
        " (call_id, link_kind, semantic_revision_id);"
        "CREATE TABLE console_trace_calls (call_id, owner_id, turn_id);"
        "INSERT INTO console_trace_semantic_revisions VALUES ('reply', 'assistant'),"
        " ('borne', 'assistant'), ('elsewhere', 'assistant'), ('user', 'user');"
        "INSERT INTO console_trace_calls VALUES ('own', 'o', 'turn'),"
        " ('other', 'o', 'later'), ('emote', 'o', 'later'),"
        " ('stopped', 'o', 'later');"
        "INSERT INTO console_trace_response_links VALUES ('own', 'revision', 'borne'),"
        " ('other', 'revision', 'elsewhere'), ('emote', 'artifact', NULL);"
    )

    def carries(rerecord, *rest, latest="own", turn="turn"):
        after = AfterActionCall(latest, latest, turn, "pin", 1, None, rerecord)
        return _untraced_replies(database.cursor(), after, rest)

    assert carries("unknown")
    assert carries("unknown", "reply") and carries("failed", "reply")
    assert carries("failed", "reply", "elsewhere")
    assert not carries("failed")
    assert not carries("unknown", "borne")
    assert not carries("unknown", "user")
    assert not carries("unknown", "lost")
    assert carries("unknown", latest="stopped", turn="later")
    assert not carries("unknown", "reply", latest="stopped", turn="later")
    database.close()


@pytest.mark.parametrize("after_rerecord", [True, False])
def test_only_a_re_record_skips_a_reply_below_an_unanswered_anchor(after_rerecord):
    """Both stopped replies of two Stops in a row are skipped together only
    when the send re-records a turn (TASK-33621.216); the send after an
    action's run never carries an unanswered anchor and a skipped reply."""
    from uuid import uuid4

    from tldw_chatbook.Chat.console_trace_final_values import RewrittenTailWitness
    from tldw_chatbook.Chat.console_trace_provenance import (
        SavedRevisionTraceProvenance,
    )

    def witness():
        return RewrittenTailWitness(
            (SavedRevisionTraceProvenance(str(uuid4())),),
            str(uuid4()),
            str(uuid4()),
            after_call_id=str(uuid4()),
            unanswered_anchor=True,
            skipped_reply_id=str(uuid4()),
            after_rerecord=after_rerecord,
        )

    if after_rerecord:
        assert witness().skipped_reply_id is not None
    else:
        with pytest.raises(ValueError, match="rewritten_tail_shape"):
            witness()


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize(
    ("kind", "shape", "plain_path"),
    [
        ("outage", "agents_md", False),
        ("tool", "bare", False),
        ("tool", "agents_md", False),
        ("capture_off_retry", "mixins", True),
        ("capture_off_retry", "agents_md", False),
    ],
    ids=lambda value: {True: "plain_path", False: "agent"}.get(value, value),
)
async def test_the_message_after_a_failed_turn_in_a_chat_whose_prompt_hook_prints_context(
    tmp_path, monkeypatch, kind, shape, plain_path
):
    """The hook's SYSTEM row stands between the failed reply and the next
    message; the failed-turn proofs pass over it, as the history proof does
    (owner approval 2026-11-29), and the next messages are captured
    (TASK-33621.212). A Capture Off Retry that answered the turn is the
    re-record rule's (amendment 2026-11-30)."""
    from Tests.Chat.test_console_failed_call_retry_ownership import (
        _NATIVE_TOOL_CALL,
    )
    from Tests.Chat.test_console_hook_context_trace_capture import ContextHooks

    replies = []
    async with _console(
        tmp_path,
        monkeypatch,
        project="agents_md" in shape,
        hosted=True,
        plain_path=plain_path,
        mixins="mixins" in shape,
        replies=replies,
    ) as app:
        app.controller._ensure_run_hooks = ContextHooks()
        await _send(app, "Hello")
        if kind == "tool":
            replies.append(_NATIVE_TOOL_CALL)
        replies.append(_unauthorized())
        await app.controller.submit_draft("And now?", session_id=app.session.id)
        assert _last(app, "assistant").status == "failed"
        if kind == "capture_off_retry":
            _one_time_capture(app, False)
            assert (await _retry_reply(app)).accepted
        app.reservation_errors.clear()

        await _two_captured(app)


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize(
    ("how", "shape", "plain_path"),
    [
        ("warm", "mixins", False),
        ("restart", "mixins", True),
        ("same_as_the_last", "agents_md+mixins", True),
    ],
    ids=lambda value: {True: "plain_path", False: "agent"}.get(value, value),
)
async def test_the_same_text_twice_with_a_mix_in_is_captured_both_times(
    tmp_path, monkeypatch, how, shape, plain_path
):
    """The second message's mix-in row has the bytes of the first one's
    recorded row; it is still the new turn's own row (TASK-33621.217)."""
    async with _console(
        tmp_path,
        monkeypatch,
        project="agents_md" in shape,
        hosted=True,
        plain_path=plain_path,
        mixins=True,
    ) as app:
        await _send(app, "Hello")
        await _send(app, "And now?")
        text = "And now?" if how == "same_as_the_last" else "And then?"
        for _ in range(2):
            if how == "restart":
                app.restart_factory()
            await _send(app, text)
            _assert_traced_as_sent(app, every_request=False)


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize(
    ("shape", "plain_path", "recovered"),
    [
        *(
            pytest.param(shape, path == "plain_path", False, id=f"{shape}-{path}")
            for shape in ("bare", "agents_md", "mixins", "agents_md+mixins")
            for path in ("agent", "plain_path")
        ),
        pytest.param("agents_md+mixins", False, True, id="agents_md+mixins-recovered"),
    ],
)
async def test_the_messages_after_send_without_capture_over_a_kept_reservation(
    tmp_path, monkeypatch, shape, plain_path, recovered
):
    """The binding is refused after the call's reservation; Send without
    capture sends the request uncaptured and the call stays unsent on the
    captured path (after startup recovery, `not_dispatched`). The next two
    messages are captured: the never-sent skips
    (TASK-42560) and the lineage rule (TASK-33621.6) pass the call over, and
    no proof reads it as the turn's answer (ADR-337 amendment 2026-11-30,
    owner decision 13; TASK-33621.206)."""
    async with _console(
        tmp_path,
        monkeypatch,
        project="agents_md" in shape,
        hosted=True,
        plain_path=plain_path,
        mixins="mixins" in shape,
    ) as app:
        await _send(app, "Hello")
        _refuse_next_binding(monkeypatch)
        paused = await app.controller.submit_draft("And now?", session_id=app.session.id)
        assert _states(app)[-1] == "reserved"
        sent = await app.controller.send_without_capture(paused.preparation_id)
        assert sent.accepted
        assert _states(app)[-1] == "reserved"
        if recovered:
            from datetime import datetime, timezone

            from tldw_chatbook.Chat.console_trace_settlement import (
                ConsoleTraceSettlementCoordinator,
            )

            ConsoleTraceSettlementCoordinator(app.factory.repository).recover_open_calls(
                app.db,
                occurred_at=datetime.now(timezone.utc).isoformat(),
                recovery_grace_seconds=0,
            )
        unsent = "not_dispatched" if recovered else "reserved"
        assert _states(app)[-1] == unsent
        app.reservation_errors.clear()
        before = len(_calls(app))

        await _two_captured(app)

        assert len(_calls(app)) == before + 2
        assert _states(app)[before - 1] == unsent


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize(
    ("how", "shape"),
    [
        ("send_without_capture", "agents_md"),
        ("one_time_capture_off", "agents_md"),
        ("capture_off_edit", "agents_md+mixins"),
    ],
)
async def test_the_message_after_a_request_sent_with_capture_off_is_captured(
    tmp_path, monkeypatch, how, shape
):
    """After a request sent with Capture Off, the next captured messages
    record their own turn's project rows at the end of the rewritten history
    (ADR-337 amendment 2026-11-30, owner decision 5)."""
    from Tests.Chat.test_console_hook_context_trace_capture import (
        _refuse_first_trace_reservation,
    )

    async with _console(
        tmp_path, monkeypatch, hosted=True, mixins="mixins" in shape
    ) as app:
        await _send(app, "Hello")
        if how == "send_without_capture":
            _refuse_first_trace_reservation(monkeypatch)
            paused = await app.controller.submit_draft(
                "And now?", session_id=app.session.id
            )
            sent = await app.controller.send_without_capture(paused.preparation_id)
            assert sent.accepted
            app.reservation_errors.clear()
        elif how == "one_time_capture_off":
            _one_time_capture(app, False)
            await _send(app, "And now?")
        else:
            await _send(app, "And now?")
            _one_time_capture(app, False)
            assert (await _act(app, "edit")).accepted
        before = len(_calls(app))

        await _two_captured(app)

        assert len(_calls(app)) == before + 2


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize("shape", ["agents_md", "agents_md+mixins"])
@pytest.mark.parametrize("how", ["branch_back", "deleted_later", "compact_now"])
async def test_other_messages_whose_history_is_rewritten_record_their_context_rows(
    tmp_path, monkeypatch, how, shape
):
    """Decision 5's reach, kept (decision 12): a captured Edit & resend then
    a switch back to the original branch, a later turn deleted, or Compact
    now; the next messages in an AGENTS.md agent chat end their rewritten
    history with their own project rows and are captured (ADR-337
    amendment 2026-11-30)."""
    async with _console(
        tmp_path, monkeypatch, hosted=True, mixins="mixins" in shape
    ) as app:
        await _send(app, "Hello")
        await _send(app, "And now?")
        reply = _last(app, "assistant")
        if how == "branch_back":
            assert (await _act(app, "edit")).accepted
            app.store.set_active_leaf(app.session.id, reply.id)
        elif how == "deleted_later":
            await _send(app, "Later")
            app.store.delete_message(_last(app, "user").id)
        else:
            for turn in range(4):
                await _send(app, f"Turn {turn}: " + "older words " * 400)
            compacted, copy = await app.controller.compact_context_now(app.session.id)
            assert compacted, copy
        before = len(_calls(app))

        await _two_captured(app)

        assert len(_calls(app)) == before + 2


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize(
    ("shape", "plain_path"),
    [("agents_md", False), ("agents_md+mixins", False), ("agents_md", True)],
    ids=["agents_md-agent", "agents_md+mixins-agent", "agents_md-plain_path"],
)
async def test_the_first_message_in_a_fork_replaces_the_inherited_context_rows(
    tmp_path, monkeypatch, shape, plain_path
):
    """The fork inherits the source's last turn with its project rows; its
    first message replaces them and is captured, and the source chat and its
    calls are untouched (ADR-337 amendment 2026-11-30, owner decision 9;
    TASK-33621.208)."""
    from Tests.Chat.test_console_fork_fresh_lineage import _fork_and_commit

    async with _console(
        tmp_path,
        monkeypatch,
        hosted=True,
        plain_path=plain_path,
        mixins="mixins" in shape,
    ) as app:
        await _send(app, "Hello")
        await _send(app, "And now?")
        source_calls = _calls(app)
        events = (
            "SELECT segment_id, COUNT(*), MAX(sequence) FROM console_trace_events "
            "GROUP BY segment_id"
        )
        with app.db.transaction() as cursor:
            source_events = cursor.execute(events).fetchall()
        _fork_and_commit(app.db, app.store, _last(app, "assistant"))
        (fork,) = [row for row in app.store.sessions() if row.id != app.session.id]
        await app.store.hydrate_session_library_policy(fork.id)
        app.store.switch_session(fork.id)
        app.session = fork

        await _two_captured(app)

        assert _calls(app)[: len(source_calls)] == source_calls
        with app.db.transaction() as cursor:
            after = {tuple(row[:1]): tuple(row) for row in cursor.execute(events)}
        assert [after[tuple(row[:1])] for row in source_events] == [
            tuple(row) for row in source_events
        ]


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize(
    ("shape", "plain_path"),
    [
        ("agents_md", False),
        ("mixins", False),
        ("mixins", True),
        ("agents_md+mixins", False),
        ("agents_md+mixins", True),
    ],
    ids=lambda value: {True: "plain_path", False: "agent"}.get(value, value),
)
async def test_the_message_after_a_generated_image_is_captured(
    tmp_path, monkeypatch, shape, plain_path
):
    """The request carries the saved generated image as its own row between
    the last reply and the new message; the trace records it as part of the
    new call (ADR-337 amendment 2026-11-30, owner decision 10;
    TASK-33621.215)."""
    from Tests.Chat.test_console_capture_send_triggers import _generate_image

    async with _console(
        tmp_path,
        monkeypatch,
        project="agents_md" in shape,
        hosted=True,
        plain_path=plain_path,
        mixins="mixins" in shape,
    ) as app:
        await _send(app, "Hello")
        await _send(app, "And now?")
        _generate_image(app.store, app.session.id)

        await _two_captured(app)

        assert ("assistant", json.dumps("[image] a red square"), False) in _rows(
            app.sent[-2]
        )


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize(
    ("shape", "plain_path", "how"),
    [
        ("agents_md", False, "capture_off"),
        ("agents_md", False, "edit_later"),
        ("agents_md", False, "delete_later"),
        ("mixins", True, "capture_off"),
        ("mixins", True, "edit_later"),
    ],
    ids=lambda value: {True: "plain_path", False: "agent"}.get(value, value),
)
async def test_a_rewritten_history_carries_a_generated_image(
    tmp_path, monkeypatch, shape, plain_path, how
):
    """A generated image in the rewritten history (after a Capture Off
    message) or at the end of the kept rows (after an Edit & resend or a
    deleted message) is proven by its saved message, and the next messages
    are captured (decision 10; TASK-33621.215)."""
    from Tests.Chat.test_console_capture_send_triggers import _generate_image

    async with _console(
        tmp_path,
        monkeypatch,
        project="agents_md" in shape,
        hosted=True,
        plain_path=plain_path,
        mixins="mixins" in shape,
    ) as app:
        await _send(app, "Hello")
        await _send(app, "And now?")
        _generate_image(app.store, app.session.id)
        if how == "capture_off":
            _one_time_capture(app, False)
            await _send(app, "Off")
        else:
            await _send(app, "Later")
            if how == "delete_later":
                app.store.delete_message(_last(app, "user").id)
            else:
                _one_time_capture(app, False)
                assert (await _act(app, "edit")).accepted
        before = len(_calls(app))

        await _two_captured(app)

        assert len(_calls(app)) == before + 2


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize(
    ("shape", "plain_path", "image", "deleted"),
    [
        ("bare", False, True, "message"),
        ("mixins", False, False, "message"),
        ("mixins", True, False, "message"),
        ("mixins", True, True, "image"),
    ],
    ids=[
        "bare-agent-image",
        "mixins-agent",
        "mixins-plain_path",
        "mixins-plain_path-image_deleted",
    ],
)
async def test_the_message_after_a_deleted_message_is_captured(
    tmp_path, monkeypatch, shape, plain_path, image, deleted
):
    """Two answered messages (and a generated image), a third message, then
    that message or the image deleted: the next message replaces the deleted
    row with its own, a one-item replacement over a cold parent built from
    committed references, and the message after it is captured too
    (TASK-33621.222)."""
    from Tests.Chat.test_console_capture_send_triggers import _generate_image

    async with _console(
        tmp_path,
        monkeypatch,
        project="agents_md" in shape,
        hosted=True,
        plain_path=plain_path,
        mixins="mixins" in shape,
    ) as app:
        await _send(app, "Hello")
        await _send(app, "And now?")
        if image:
            _generate_image(app.store, app.session.id)
        await _send(app, "Later")
        (gone,) = [
            row
            for row in app.store.messages_for_session(app.session.id)
            if (row.generation_metadata if deleted == "image" else row.content == "Later")
        ]
        app.store.delete_message(gone.id)
        before = len(_calls(app))

        await _two_captured(app)

        assert len(_calls(app)) == before + 2


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize(
    ("shape", "plain_path"),
    [("mixins", True), ("agents_md+mixins", False)],
    ids=_shape_ids,
)
async def test_the_message_after_a_deleted_last_reply_is_captured(
    tmp_path, monkeypatch, shape, plain_path
):
    """Only the last reply is deleted. The next request restores that
    turn's saved user and appends the new one without a reply between: the
    completed-turn transition cannot prove it (its call completed), so it no
    longer claims it, and the rewritten tail proves the saved branch
    (TASK-33621.241). The deleted reply's call keeps its row."""
    async with _console(
        tmp_path,
        monkeypatch,
        project="agents_md" in shape,
        hosted=True,
        plain_path=plain_path,
        mixins=True,
    ) as app:
        await _send(app, "Hello")
        await _send(app, "And now?")
        await _send(app, "Later")
        app.store.delete_message(_last(app, "assistant").id)
        before = _call_rows(app)

        await _two_captured(app)

        assert _call_rows(app)[: len(before)] == before


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize(
    ("journey", "shape", "plain_path", "restart"),
    [
        ("deleted", "mixins", True, False),
        ("stopped_continue", "bare", False, True),
    ],
    ids=[
        "deleted-mixins-plain_path-warm",
        "stopped_continue-bare-agent-restarted",
    ],
)
async def test_a_disclosure_change_plans_alike_warm_and_after_a_restart(
    tmp_path, monkeypatch, journey, shape, plain_path, restart
):
    """PII redaction is turned on before the message after a deleted message
    or a stopped Continue. A live parent whose rows carry another policy is
    set aside, as after a restart, and the cold parent proves every kept row
    again under the new policy: both factories capture the next messages
    (TASK-33621.222 review). Before, the live one refused
    `trace_policy_mismatch`."""
    replies = []
    async with _console(
        tmp_path,
        monkeypatch,
        project=False,
        hosted=True,
        plain_path=plain_path,
        mixins=shape == "mixins",
        replies=replies,
    ) as app:
        session = app.session.id
        await _send(app, "Hello, write to bob@example.org")
        if journey == "deleted":
            await _send(app, "And now?")
            await _send(app, "Later")
            app.store.delete_message(_last(app, "user").id)
        else:
            await _stop_a_continue(app, replies)
        app.store.replace_session_trace_privacy_override(
            session,
            capture_enabled=True,
            pii_redaction_enabled=True,
            expected_policy_revision=app.controller.capture_policy_snapshot(
                session
            ).policy_revision,
        )
        if restart:
            app.restart_factory()

        for text in ("And then?", "Finally?"):
            calls = len(_calls(app))
            await _send(app, text)
            assert app.reservation_errors == []
            assert app.controller.run_state.status.value == "completed"
            assert len(_calls(app)) == calls + 1
            # The trace records exactly the request, the address masked.
            traced = json.dumps(_traced(app))
            assert "bob@example.org" not in traced
            assert _rows(json.loads(traced)) == _rows(
                json.loads(
                    json.dumps(app.wire()).replace("bob@example.org", "[PII omitted]")
                )
            )


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize(
    ("shape", "plain_path", "action"),
    [
        ("agents_md", False, "edit"),
        ("agents_md", False, "regenerate"),
        ("agents_md", False, "continue"),
        ("mixins", True, "continue"),
        ("plain", False, "continue"),
    ],
    ids=lambda value: {True: "plain_path", False: "agent"}.get(value, value),
)
async def test_the_message_after_an_action_and_a_generated_image_is_captured(
    tmp_path, monkeypatch, shape, plain_path, action
):
    """After an action's run, the image hangs off its reply; the next
    message's history carries the image's row after that reply (decision 10;
    TASK-33621.215)."""
    from Tests.Chat.test_console_capture_send_triggers import _generate_image

    async with _console(
        tmp_path,
        monkeypatch,
        project="agents_md" in shape,
        hosted=True,
        plain_path=plain_path,
        mixins="mixins" in shape,
    ) as app:
        await _send(app, "Hello")
        await _send(app, "And now?")
        assert (await _act(app, action)).accepted
        _generate_image(app.store, app.session.id)

        await _two_captured(app)


@pytest.mark.usefixtures("shut_down_console_controllers")
async def test_the_binding_proves_a_generated_image_row_again(tmp_path, monkeypatch):
    """The image's saved text changes after the request was planned: the
    binding refuses it and nothing is sent (decision 10; TASK-33621.215)."""
    from Tests.Chat.test_console_capture_send_triggers import _generate_image
    from tldw_chatbook.Chat.console_trace_service import ConsoleTraceService

    async with _console(tmp_path, monkeypatch, hosted=True) as app:
        await _send(app, "Hello")
        await _send(app, "And now?")
        _generate_image(app.store, app.session.id)
        image = _last(app, "assistant").persisted_message_id
        prepare = ConsoleTraceService.prepare_current_surface_delta

        def edit_after_the_plan(self, *args, **kwargs):
            planned = prepare(self, *args, **kwargs)
            monkeypatch.setattr(
                ConsoleTraceService, "prepare_current_surface_delta", prepare
            )
            app.db.update_message(
                image, {"content": "[image] edited"}, 1, preserve_descendants=True
            )
            return planned

        monkeypatch.setattr(
            ConsoleTraceService, "prepare_current_surface_delta", edit_after_the_plan
        )
        sent = len(app.sent)

        await app.controller.submit_draft("And then?", session_id=app.session.id)

        assert app.reservation_errors == []
        assert len(app.sent) == sent
        assert _calls(app)[-1][1] != "complete"


@pytest.mark.parametrize("anchored", [True, False], ids=["anchored", "skips_a_row"])
async def test_kept_image_rows_hang_off_the_last_kept_row(ledger, anchored):
    """An Edit & resend keeps the rows up to a generated image's row; that
    image must hang off the last kept saved row. A saved reply between them
    that the request leaves out refuses it (decision 10; TASK-33621.215)."""
    from tldw_chatbook.Chat.console_trace_errors import TraceCallPersistenceError
    from tldw_chatbook.Chat.console_trace_provenance import (
        ConsoleRequestRoute,
        ProviderArtifactTraceProvenance,
        TraceProvenanceSource,
    )

    def image(parent):
        image_id, _ = ledger.message("[image] red", sender="assistant", parent=parent)
        ledger.database.set_message_generation_metadata(
            image_id,
            [{"position": 0, "prompt": "p", "backend": "test", "params_json": "{}"}],
        )
        return image_id

    image_row = (
        {"role": "assistant", "content": "[image] red"},
        ProviderArtifactTraceProvenance(
            TraceProvenanceSource.ACTIVE_REQUEST, ledger.policy
        ),
    )
    hello_id, hello = ledger.message("hello")
    await ledger.send(
        ConsoleRequestRoute.FRESH, [({"role": "user", "content": "hello"}, hello)]
    )
    answer_id, answer = ledger.message("answered", sender="assistant", parent=hello_id)
    _, again = ledger.message("again", parent=image(answer_id))
    kept = [
        ({"role": "user", "content": "hello"}, hello),
        ({"role": "assistant", "content": "answered"}, answer),
        image_row,
    ]
    await ledger.send(
        ConsoleRequestRoute.FRESH,
        [*kept, ({"role": "user", "content": "again"}, again)],
    )
    if anchored:
        parent = image(answer_id)
    else:
        other_id, _ = ledger.message("other", sender="assistant", parent=answer_id)
        parent = image(other_id)
    _, edited = ledger.message("edited", parent=parent)
    rows = [*kept, ({"role": "user", "content": "edited"}, edited)]
    asked = len(ledger.asked)

    if anchored:
        assert await ledger.send(ConsoleRequestRoute.EDIT, rows) == ["answered"]
        return
    with pytest.raises(TraceCallPersistenceError):
        await ledger.send(ConsoleRequestRoute.EDIT, rows)
    assert len(ledger.asked) == asked


@pytest.mark.parametrize(
    "change",
    [
        "edit_newest_image",
        "edit_older_image",
        "delete_older_image",
        "delete_last_kept_row",
        "no_images-delete_last_kept_row",
    ],
)
async def test_kept_image_rows_are_proved_again_at_binding(ledger, monkeypatch, change):
    """An Edit & resend keeps rows ending with two images' rows. A change made
    between planning and binding to either image, or to the saved row the
    images hang off, refuses the binding and nothing is sent; so does the
    last kept row's deletion with no images (TASK-33621.215)."""
    from tldw_chatbook.Chat.console_trace_errors import TraceCallPersistenceError
    from tldw_chatbook.Chat.console_trace_provenance import (
        ConsoleRequestRoute,
        ProviderArtifactTraceProvenance,
        TraceProvenanceSource,
    )
    from tldw_chatbook.Chat.console_trace_service import ConsoleTraceService

    def image(parent, text):
        image_id, _ = ledger.message(text, sender="assistant", parent=parent)
        ledger.database.set_message_generation_metadata(
            image_id,
            [{"position": 0, "prompt": "p", "backend": "test", "params_json": "{}"}],
        )
        row = ProviderArtifactTraceProvenance(
            TraceProvenanceSource.ACTIVE_REQUEST, ledger.policy
        )
        return image_id, ({"role": "assistant", "content": text}, row)

    hello_id, hello = ledger.message("hello")
    await ledger.send(
        ConsoleRequestRoute.FRESH, [({"role": "user", "content": "hello"}, hello)]
    )
    answer_id, answer = ledger.message("answered", sender="assistant", parent=hello_id)
    kept = [
        ({"role": "user", "content": "hello"}, hello),
        ({"role": "assistant", "content": "answered"}, answer),
    ]
    last = answer_id
    if not change.startswith("no_images"):
        older, older_row = image(answer_id, "[image] A")
        last, newest_row = image(older, "[image] B")
        kept += [older_row, newest_row]
    _, again = ledger.message("again", parent=last)
    await ledger.send(
        ConsoleRequestRoute.FRESH, [*kept, ({"role": "user", "content": "again"}, again)]
    )
    _, edited = ledger.message("edited", parent=last)
    prepare = ConsoleTraceService.prepare_current_surface_delta

    def change_after_the_plan(self, *args, **kwargs):
        planned = prepare(self, *args, **kwargs)
        monkeypatch.setattr(ConsoleTraceService, "prepare_current_surface_delta", prepare)
        database = ledger.database
        if change.startswith("edit"):
            image_id = last if change == "edit_newest_image" else older
            database.update_message(
                image_id, {"content": "[image] C"}, 1, preserve_descendants=True
            )
        else:
            database.soft_delete_message(older if "image" in change else answer_id, 1)
        return planned

    monkeypatch.setattr(
        ConsoleTraceService, "prepare_current_surface_delta", change_after_the_plan
    )
    asked = len(ledger.asked)

    with pytest.raises(TraceCallPersistenceError):
        await ledger.send(
            ConsoleRequestRoute.EDIT,
            [*kept, ({"role": "user", "content": "edited"}, edited)],
        )
    assert len(ledger.asked) == asked


def test_only_the_saved_images_on_the_branch_stand_between_two_messages(tmp_path):
    """The shared check admits each image row only for its own saved
    generated-image message on the branch, carrying its saved text (decision
    10): a row of a plain reply, of an image on another branch, of an edited
    image, a second row for one image, or a deleted image is refused."""
    from tldw_chatbook.Chat.console_trace_rewritten_tail import (
        GENERATED_IMAGE_SQL,
        saved_image_messages,
    )
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

    database = CharactersRAGDB(tmp_path / "images.sqlite", "images")
    conversation = database.add_conversation({"title": "images"})

    def add(content, sender, parent, *, image=False):
        message = database.add_message(
            {
                "conversation_id": conversation,
                "sender": sender,
                "content": content,
                "parent_message_id": parent,
            }
        )
        if image:
            database.set_message_generation_metadata(
                message,
                [{"position": 0, "prompt": "p", "backend": "test", "params_json": "{}"}],
            )
        return message

    user = add("Hello", "user", None)
    reply = add("Hi", "assistant", user)
    image = add("[image] a red square", "assistant", reply, image=True)
    add("[image] a blue square", "assistant", reply, image=True)  # another branch
    plain = add("[image] a plain reply", "assistant", reply)
    after = add("And now?", "user", image)
    after_plain = add("And then?", "user", plain)

    def row(content):
        return {"role": "assistant", "content": content}

    def between(rows, before=after, after_id=reply):
        with database.transaction() as cursor:
            found = saved_image_messages(cursor, conversation, rows, before_id=before)
        return found is not None and found[1] == after_id

    assert between([row("[image] a red square")])
    assert not between([row("[image] a plain reply")], before=after_plain)
    assert not between([row("[image] a blue square")])
    assert not between([row("[image] a red square")] * 2)
    assert not between([{**row("[image] a red square"), "name": "x"}])
    with database.transaction() as cursor:
        assert saved_image_messages(
            cursor, conversation, [row("[image] a red square")], before_id=after
        ) == ((image,), reply)
    gone = add("[image] a green square", "assistant", reply, image=True)
    after_gone = add("Next?", "user", gone)
    assert between([row("[image] a green square")], before=after_gone)
    database.soft_delete_message(gone, 1)
    assert not between([row("[image] a green square")], before=after_gone)
    database.update_message(image, {"content": "[image] edited"}, 1)
    assert not between([row("[image] a red square")])
    with database.transaction() as cursor:
        assert not cursor.execute(
            "SELECT 1 FROM sqlite_master WHERE name = 'sqlite_stat1'"
        ).fetchall()
        plan = [
            row[-1]
            for row in cursor.execute(
                f"EXPLAIN QUERY PLAN {GENERATED_IMAGE_SQL}", (image, conversation)
            )
        ]
    assert plan == [
        "SEARCH m USING INDEX idx_messages_conversation_id_id "
        "(conversation_id=? AND id=?)",
        "CORRELATED SCALAR SUBQUERY 1",
        "SEARCH g USING COVERING INDEX idx_message_generation_metadata_message "
        "(message_id=?)",
    ]


# ADR-337 amendments of 2026-12-06 (owner decisions 17 and 18; TASK-33621.242
# and TASK-33621.243). Real controller, only the hosted provider faked.

_AGENT_SHAPES = ["bare", "agents_md", "mixins", "agents_md+mixins"]


async def _three_captured(app):

    for text in ("After the compaction", "And then?", "Finally?"):
        await _send(app, text)
        _assert_traced_as_sent(app, every_request=False)


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize("shape", _AGENT_SHAPES)
async def test_the_message_after_compact_now_after_a_stopped_continue_is_captured(
    tmp_path, monkeypatch, shape
):
    """Four long messages, a Continue stopped before any reply, Compact now,
    then a message: it hangs off the stopped Continue's empty reply, which the
    request skips at the end of the compacted history (decision 17). It and
    the two after it are captured; the empty reply's call keeps its row and is
    not reported as answered (TASK-33621.242)."""

    replies = []
    async with _console(
        tmp_path,
        monkeypatch,
        project="agents_md" in shape,
        hosted=True,
        mixins="mixins" in shape,
        replies=replies,
    ) as app:
        for turn in range(4):
            await _send(app, f"Turn {turn}: " + "older words " * 400)
        await _stop_a_continue(app, replies)
        compacted, copy = await app.controller.compact_context_now(app.session.id)
        assert compacted, copy
        before = _call_rows(app)
        assert before[-1][1] == "dispatch_unknown"

        await _three_captured(app)

        assert _call_rows(app)[: len(before)] == before
        # No response, no outcome and no response link: never reported answered.
        assert (before[-1][2], before[-1][4], before[-1][5]) == (None, None, 0)


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize("shape", _AGENT_SHAPES)
async def test_the_message_after_a_deleted_reply_of_the_message_after_a_deleted_message_is_captured(
    tmp_path, monkeypatch, shape
):
    """Two answered messages, a third deleted, the next sent (it replaces the
    deleted user's row), its reply deleted, then a message: the proof accepts a
    history without the run's verified reply when that reply is deleted
    (decision 18). It and the two after it are captured; the deleted reply's
    call stays in the trace untouched (TASK-33621.243)."""

    async with _console(
        tmp_path,
        monkeypatch,
        project="agents_md" in shape,
        hosted=True,
        mixins="mixins" in shape,
    ) as app:
        await _send(app, "Hello")
        await _send(app, "And now?")
        await _send(app, "Later")
        app.store.delete_message(_last(app, "user").id)
        await _send(app, "After the deleted message")
        app.store.delete_message(_last(app, "assistant").id)
        before = _call_rows(app)

        await _three_captured(app)

        assert _call_rows(app)[: len(before)] == before


async def _after_a_deleted_message(app):
    """Two answered messages, a third deleted, then the next one sent."""
    await _send(app, "Hello")
    await _send(app, "And now?")
    await _send(app, "Later")
    app.store.delete_message(_last(app, "user").id)
    await _send(app, "After the deleted message")


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize("how", ["edited", "undeleted_at_binding"])
async def test_only_a_deleted_verified_reply_is_accepted_missing_from_the_history(
    tmp_path, monkeypatch, how
):
    """Decision 18 names one case. A verified reply that was edited in place is
    not the run's reply any more, and one deleted at planning but back by
    binding is proven again there: both refuse (`unsupported_surface_change`
    at planning, `rewritten_tail_unavailable` at binding), send nothing and
    leave the earlier calls untouched (TASK-33621.243)."""
    from tldw_chatbook.Chat import console_trace_rewritten_tail as tails
    from tldw_chatbook.Chat.console_trace_service import ConsoleTraceService

    async with _console(tmp_path, monkeypatch, project=True, hosted=True) as app:
        await _after_a_deleted_message(app)
        reply = _last(app, "assistant")
        refusals = []
        if how == "edited":
            assert app.store.persistence.update_message_content(
                message_id=reply.persisted_message_id,
                content="Edited reply.",
                image_data=None,
                image_mime_type=None,
                preserve_descendants=True,
            )
        else:
            app.store.delete_message(reply.id)
            persist = ConsoleTraceService.persist_request
            validate = tails.validate_rewritten_tail

            def undelete(self, *args, **kwargs):
                monkeypatch.setattr(ConsoleTraceService, "persist_request", persist)
                with app.db.transaction() as cursor:
                    cursor.execute(
                        "UPDATE messages SET deleted = 0 WHERE id = ?",
                        (reply.persisted_message_id,),
                    )
                return persist(self, *args, **kwargs)

            def recheck(*args, **kwargs):
                try:
                    return validate(*args, **kwargs)
                except ValueError as exc:
                    refusals.append(exc.args)
                    raise

            monkeypatch.setattr(ConsoleTraceService, "persist_request", undelete)
            monkeypatch.setattr(tails, "validate_rewritten_tail", recheck)
        before, sent = _call_rows(app), len(app.sent)

        await app.controller.submit_draft("Next?", session_id=app.session.id)

        assert len(app.sent) == sent
        assert app.controller.run_state.status.value == "blocked"
        assert _call_rows(app)[: len(before)] == before
        if how == "edited":
            assert app.reservation_errors == ["unsupported_surface_change"]
        else:
            assert refusals == [("rewritten_tail_unavailable",)]


@pytest.mark.usefixtures("shut_down_console_controllers")
async def test_a_skipped_reply_that_gains_text_before_binding_is_refused_after_compact_now(
    tmp_path, monkeypatch
):
    """The skip decision 17 admits is proven again at dispatch binding: the
    stopped Continue's empty reply gains text between planning and binding, so
    the binding refuses (`rewritten_tail_unavailable`) and nothing is sent
    (TASK-33621.242)."""
    from tldw_chatbook.Chat import console_trace_rewritten_tail as tails
    from tldw_chatbook.Chat.console_trace_service import ConsoleTraceService

    replies = []
    async with _console(
        tmp_path, monkeypatch, project=False, hosted=True, replies=replies
    ) as app:
        for turn in range(4):
            await _send(app, f"Turn {turn}: " + "older words " * 400)
        await _stop_a_continue(app, replies)
        compacted, copy = await app.controller.compact_context_now(app.session.id)
        assert compacted, copy
        (skipped,) = [
            row
            for row in app.store.messages_for_session(app.session.id)
            if row.role.value == "assistant" and not row.content
        ]
        persist, validate = (
            ConsoleTraceService.persist_request,
            tails.validate_rewritten_tail,
        )
        refusals = []

        def late_text(self, *args, **kwargs):
            monkeypatch.setattr(ConsoleTraceService, "persist_request", persist)
            assert app.store.persistence.update_message_content(
                message_id=skipped.persisted_message_id,
                content="Late text.",
                image_data=None,
                image_mime_type=None,
                preserve_descendants=True,
            )
            return persist(self, *args, **kwargs)

        def recheck(*args, **kwargs):
            try:
                return validate(*args, **kwargs)
            except ValueError as exc:
                refusals.append(exc.args)
                raise

        monkeypatch.setattr(ConsoleTraceService, "persist_request", late_text)
        monkeypatch.setattr(tails, "validate_rewritten_tail", recheck)
        before, sent = _call_rows(app), len(app.sent)

        await app.controller.submit_draft("After", session_id=app.session.id)

        assert refusals == [("rewritten_tail_unavailable",)]
        assert len(app.sent) == sent
        assert _call_rows(app)[: len(before)] == before
