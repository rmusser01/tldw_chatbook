"""A UserPromptSubmit hook's context is sent and captured with Capture On.

TASK-33620.1.18.1.9: trace capture records the hook's provider-only context
row as its own ``hook_context`` component, so the context is no longer
withheld while Capture is On (it was, with a notice, under the 2026-11-26
"notice now, full support next" ruling). TASK-33620.1.18.1.10: the message
actions that replay a turn (Continue, Resend from a message, Regenerate,
Edit & resend) re-fire the hook, send its context and are captured too.

Replay rule (AC#3): a turn's hook context is that turn's own row. A later
send does not replay it, with Capture On or Off: the saved hook row is a
SYSTEM transcript row, which provider history leaves out. The trace accounts
for it the way it accounts for project context: the earlier call keeps its
``hook_context`` component, and the next send's call replaces it with the
saved reply, the new user and that send's own hook context.

These tests drive the real controller, agent bridge, gateway, trace runtime
and service, and a real ``[[hooks.hook]]`` command hook launched by the run
hooks engine; only provider HTTP is faked.
"""

from __future__ import annotations

import json
import sys
from contextlib import asynccontextmanager
from dataclasses import replace
from types import SimpleNamespace

import pytest
import toml

from Tests.Agents.test_hook_permissions import _approve
from Tests.Agents.test_hook_permissions import hook_file as _hook_file
from Tests.Chat.test_console_project_instruction_traces import (
    GUIDANCE,
    _project_console,
)
from tldw_chatbook.Chat.console_chat_controller import CONSOLE_CONTINUE_INSTRUCTION
from tldw_chatbook.Chat.console_runtime import ConsoleRuntime
from tldw_chatbook.Chat.console_trace_native_reader import ConsoleTraceNativeReader
from tldw_chatbook.Chat.console_workflow_runs import native_workflow_qualified
from tldw_chatbook.Chat.message_metadata import MESSAGE_ORIGIN_HOOK

hook_file = _hook_file

pytestmark = [
    pytest.mark.bootstrap_profile,
    pytest.mark.skipif(
        not native_workflow_qualified(), reason="native POSIX group custody required"
    ),
]

MARKER = "HOOK_CONTEXT_42"
# The hook names the prompt it was given, so a replayed earlier context is
# told apart from the current turn's own.
CONTEXT_SCRIPT = (
    "import json, sys; payload = json.load(sys.stdin); "
    "data = payload.get('data') or {}; "
    f"sys.stdout.write({MARKER!r} + ' for ' + str(data.get('prompt')) "
    "+ ': the lucky number is 7.')"
)
NOTICE = (
    "Hook context not sent while Capture is On. Turn Capture Off to send hook context."
)
ACTIONS = ("continue", "resend", "regenerate", "edit")


def _context(prompt: str) -> str:
    return f"{MARKER} for {prompt}: the lucky number is 7."


@asynccontextmanager
async def _hooked_console(
    tmp_path, monkeypatch, hook_file, *, script=CONTEXT_SCRIPT, **kwargs
):
    """A Console whose UserPromptSubmit hook is a real, approved command hook."""
    raw = toml.loads(hook_file.read_text())
    raw["hooks"] = {
        "enabled": True,
        "hook": [
            {
                "id": "context",
                "event": "UserPromptSubmit",
                "command": [sys.executable, "-c", script],
                "timeout_s": 20,
            }
        ],
    }
    hook_file.write_text(toml.dumps(raw))
    kwargs.setdefault("source_name", "NOTES.md")  # no project instructions
    async with _project_console(tmp_path, monkeypatch, **kwargs) as app:
        host = SimpleNamespace(app_config={})
        runtime = ConsoleRuntime(host)
        host.console_runtime = runtime
        runtime.set_chat_store(app.store)
        _approve(runtime.ensure_hook_permissions())
        app.controller._ensure_run_hooks = runtime.ensure_run_hooks
        app.controller._hook_permissions_accessor = runtime.ensure_hook_permissions
        try:
            yield app
        finally:
            engine = runtime.ensure_run_hooks()
            if engine is not None:
                engine.close()
                for pool in (
                    engine._notify_worker,
                    engine._notification_pool,
                    engine._pool,
                ):
                    pool.shutdown(wait=True, cancel_futures=True)
            await runtime.dispose()


def _hook_rows(app):
    return [
        message.content
        for message in app.store.messages_for_session(app.session.id)
        if getattr(message.metadata, "origin", None) == MESSAGE_ORIGIN_HOOK
    ]


def _contents(rows):
    return [row.get("content") for row in rows]


def _assert_own_context(rows, anchor):
    """The request carries exactly one hook context: ``anchor``'s, right after it.

    ``anchor`` is the row the hook was fired for: the prompt of a send, Edit
    & resend, Regenerate or Resend, or a Continue's instruction.
    """
    contents = _contents(rows)
    hooked = [text for text in contents if MARKER in str(text)]
    assert hooked == [_context(anchor)], (
        "the request does not carry exactly this turn's hook context",
        contents,
    )
    assert contents.index(_context(anchor)) == contents.index(anchor) + 1, contents


def _assert_no_marker_on_the_wire(app):
    assert all(
        "_chatbook_ephemeral_origin" not in json.dumps(payload)
        for payload in app.http_payloads
    ), "the internal origin marker reached the provider"


def _user(app, content):
    return next(
        message
        for message in app.store.messages_for_session(app.session.id)
        if message.content == content and message.role.value == "user"
    )


def _last(app, role):
    return [
        row
        for row in app.store.messages_for_session(app.session.id)
        if row.role.value == role
    ][-1]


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


def _call_kinds(app):
    """Each captured call's surface component kinds, oldest call first."""
    factory = app.factory
    with app.db.transaction() as cursor:
        calls = factory.repository.read_conversation_call_lineage(
            cursor, app.session.persisted_conversation_id
        )
        kinds = []
        for call in calls:
            tail = factory.repository.get_surface_node(cursor, call.surface_node_id)
            entries = factory.service._surface_projection(
                cursor, call.segment_id, tail
            ).entries
            kinds.append(tuple(key[0] for _sequence, key in entries))
    return kinds


def _traced_rows(app):
    """The latest call's rebuilt request rows."""
    with app.db.transaction() as cursor:
        (turn,) = cursor.execute(
            "SELECT turn_id FROM console_trace_calls ORDER BY rowid DESC LIMIT 1"
        ).fetchone()
    return (
        ConsoleTraceNativeReader(app.db)
        .read_calls(turn)[-1]
        .capture.request["messages_payload"]
    )


def _assert_traced_as_sent(app, *, hooked=True):
    """Every request has its trace call, and the latest rebuilds the wire.

    With ``hooked``, the latest call records one hook_context component.
    """
    assert app.reservation_errors == []
    assert app.controller.run_state.status.value == "completed"
    assert len(_calls(app)) == len(app.http_payloads)
    assert _rows(_traced_rows(app)) == _rows(app.http_payloads[-1]["messages"])
    assert _call_kinds(app)[-1].count("hook_context") == int(hooked), _call_kinds(app)[
        -1
    ]


def _rows(rows):
    """Roles and contents; the project row is compared by its guidance marker
    (the trace keeps it under the credential filter)."""
    return [
        (
            row.get("role"),
            "<project>" if GUIDANCE in str(row.get("content")) else row.get("content"),
        )
        for row in rows
    ]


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


async def _send(app, prompt):
    result = await app.controller.submit_draft(prompt, session_id=app.session.id)
    assert result.accepted, result.visible_copy
    assert app.controller.run_state.status.value == "completed", (
        prompt,
        app.controller.run_state,
        app.reservation_errors,
    )
    return result


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize(
    ("shape", "response_mode", "tools"),
    [
        ("plain", "complete", 0),
        ("plain", "complete", 1),
        ("plain", "stream", 0),
        ("agents_md", "complete", 0),
        ("agents_md", "complete", 1),
    ],
    ids=["reply", "tool-round", "streamed", "agents-md", "agents-md-tool-round"],
)
async def test_capture_on_sends_and_captures_hook_context_on_every_send(
    tmp_path, monkeypatch, hook_file, shape, response_mode, tools
):
    """AC#1/#2: the context rides each request as its own row; each is traced."""
    async with _hooked_console(
        tmp_path,
        monkeypatch,
        hook_file,
        source_name="AGENTS.md" if shape == "agents_md" else "NOTES.md",
        response_mode=response_mode,
        tools=tools,
    ) as app:
        prompts = ("Hello", "Again", "Third")
        for prompt in prompts:
            before = len(app.http_payloads)
            await _send(app, prompt)
            assert len(app.http_payloads) == before + (
                tools + 1 if prompt == "Hello" else 1
            )
            for payload in app.http_payloads[before:]:
                _assert_own_context(payload["messages"], prompt)
                if shape == "agents_md":
                    assert GUIDANCE in json.dumps(payload["messages"])
            _assert_traced_as_sent(app)
        _assert_no_marker_on_the_wire(app)
        assert _hook_rows(app) == [_context(prompt) for prompt in prompts]
        assert NOTICE not in json.dumps(_hook_rows(app))
        for prompt in prompts:
            calls = ConsoleTraceNativeReader(app.db).read_calls(
                _user(app, prompt).persisted_message_id
            )
            assert calls, f"{prompt!r} was not trace-captured"
            for call in calls:
                _assert_own_context(call.capture.request["messages_payload"], prompt)
        # Each call records its own turn's context as a hook_context component.
        assert all(kinds.count("hook_context") == 1 for kinds in _call_kinds(app))


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize("capture_enabled", [True, False], ids=["capture-on", "off"])
async def test_an_earlier_turns_hook_context_is_not_replayed(
    tmp_path, monkeypatch, hook_file, capture_enabled
):
    """AC#3: the replay rule, the same with Capture On and Off.

    A later send leaves the earlier turn's hook context out: its saved row is
    a SYSTEM transcript row, which history excludes. With Capture On, the
    earlier call still rebuilds with its own context, and the later call
    records only its own hook_context component.
    """
    async with _hooked_console(
        tmp_path, monkeypatch, hook_file, capture_enabled=capture_enabled
    ) as app:
        if not capture_enabled:
            _chat_capture_off(app)
        await _send(app, "Hello")
        first = app.http_payloads[-1]["messages"]
        await _send(app, "Again")
        second = app.http_payloads[-1]["messages"]

        _assert_own_context(first, "Hello")
        _assert_own_context(second, "Again")
        assert _context("Hello") not in _contents(second), "replayed"
        # The earlier turn's row is kept in the transcript as its audit row.
        assert _hook_rows(app) == [_context("Hello"), _context("Again")]
        reader = ConsoleTraceNativeReader(app.db)
        if not capture_enabled:
            assert _calls(app) == []
            return
        earlier = reader.read_calls(_user(app, "Hello").persisted_message_id)
        assert len(earlier) == 1
        _assert_own_context(earlier[0].capture.request["messages_payload"], "Hello")
        later = reader.read_calls(_user(app, "Again").persisted_message_id)
        assert len(later) == 1
        rows = later[0].capture.request["messages_payload"]
        _assert_own_context(rows, "Again")
        assert _context("Hello") not in _contents(rows)
        first_kinds, second_kinds = _call_kinds(app)
        assert first_kinds[-1] == second_kinds[-1] == "hook_context"
        assert second_kinds.count("hook_context") == 1


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize("action", ACTIONS)
async def test_a_message_action_completes_and_is_captured_with_a_context_hook(
    tmp_path, monkeypatch, hook_file, action
):
    """TASK-33620.1.18.1.10: each action, from the chat's second message on.

    On dev, Continue of the latest reply and a Resend from a message were
    refused with ``trace_turn_unavailable`` (the unmarked hook row ended their
    request), and Regenerate and Edit & resend with
    ``unsupported_surface_change``: the first turn's hook audit row sits
    between its reply and the next user on the saved branch, and the
    rewritten-tail proof required the two to be linked directly. With the
    marker alone, Continue and Resend fail that proof too.

    Continue and Resend run the hook again (for a Continue its prompt is the
    Continue instruction) and send its context; Regenerate and Edit & resend
    do not run it, so their requests carry none.
    """
    from tldw_chatbook.Chat.console_turn_resend import resend_turn

    async with _hooked_console(tmp_path, monkeypatch, hook_file) as app:
        await _send(app, "Hello")
        await _send(app, "And now?")
        controller = app.controller
        hook_rows = _hook_rows(app)
        if action == "continue":
            result = await controller.continue_from_message(_last(app, "assistant").id)
            anchor = CONSOLE_CONTINUE_INSTRUCTION
        elif action == "resend":
            # A turn whose reply never arrived: Resend re-runs it from the user.
            app.store.delete_message(_last(app, "assistant").id)
            result = await resend_turn(controller, _last(app, "user").id)
            anchor = "And now?"
        elif action == "regenerate":
            result = await controller.regenerate_message(_last(app, "assistant").id)
            anchor = None
        else:
            result = await controller.edit_and_resend_message(
                _last(app, "user").id, "Edited, please"
            )
            anchor = None

        assert result.accepted, (result.visible_copy, app.reservation_errors)
        assert controller.run_state.status.value == "completed", (
            controller.run_state,
            app.reservation_errors,
        )
        rows = app.http_payloads[-1]["messages"]
        if anchor is None:
            assert not any(MARKER in str(text) for text in _contents(rows)), rows
        else:
            _assert_own_context(rows, anchor)
        _assert_traced_as_sent(app, hooked=anchor is not None)
        rows = _hook_rows(app)
        if anchor is None:
            assert set(rows) <= set(hook_rows), (
                "an action that runs no hook added a row"
            )
        else:
            # The chat's last hook row shows what the action sent (TASK-42555).
            assert rows[-1] == _context(anchor), rows

        await _send(app, "One more?")

        _assert_own_context(app.http_payloads[-1]["messages"], "One more?")
        _assert_traced_as_sent(app)
        _assert_no_marker_on_the_wire(app)


@pytest.mark.usefixtures("shut_down_console_controllers")
async def test_a_trace_card_retry_keeps_the_hook_context_and_the_next_sends(
    tmp_path, monkeypatch, hook_file
):
    """A trace card's Retry (TASK-33621.6): the first call fails (HTTP 429),
    the agent's in-place retry reserves nothing, and the card's Retry answers
    in a later run of the turn, reusing the hook row the failed call appended.
    The next messages are captured, each with its own hook context."""
    from Tests.Chat.test_console_trace_action_calls import _fails, _retry_the_card
    from Tests.UI.test_console_provider_error_copy import answer_http

    async with _hooked_console(tmp_path, monkeypatch, hook_file, hosted=True) as app:
        posts = []
        answer_http(monkeypatch, [429, 200], posts)
        _fails(app, monkeypatch, (2,))
        # The send stops at the trace card; the card's Retry answers it.
        await app.controller.submit_draft("Hello", session_id=app.session.id)
        await _retry_the_card(app, 1)
        assert app.controller.run_state.status.value == "completed"
        _assert_own_context(_traced_rows(app), "Hello")
        for prompt in ("And now?", "And then?"):
            sent = len(posts)
            await _send(app, prompt)
            assert app.reservation_errors == []
            assert len(posts) == sent + 1
            assert _calls(app)[-1][1] == "complete"
            _assert_own_context(_traced_rows(app), prompt)
            assert _call_kinds(app)[-1].count("hook_context") == 1


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize(
    "source_name", ["NOTES.md", "AGENTS.md"], ids=["bare", "agents-md"]
)
@pytest.mark.parametrize("hook_row", ["hook", "plain"])
async def test_the_message_after_a_failed_turn_is_captured(
    tmp_path, monkeypatch, hook_file, source_name, hook_row
):
    """A turn fails (HTTP 400) after its request carried the hook's context;
    the next message drops that context from the trace as the closed turn's
    own. Its user hangs off the failed turn's hook row, which the closed-turn
    proof now looks past (ADR-337 amendment 2026-11-30; TASK-33621.212's
    shape). Negative control: the same row without its hook origin refuses."""
    from Tests.Chat.test_console_project_instruction_traces import _llama_failure

    async with _hooked_console(
        tmp_path,
        monkeypatch,
        hook_file,
        source_name=source_name,
        first_failure=_llama_failure("http400"),
    ) as app:
        await app.controller.submit_draft("Hello", session_id=app.session.id)
        assert _last(app, "assistant").status == "failed"
        if hook_row == "plain":
            connection = app.db.get_connection()
            cursor = connection.execute(
                "UPDATE messages SET metadata_json = NULL "
                "WHERE conversation_id = ? AND content = ?",
                (app.session.persisted_conversation_id, _context("Hello")),
            )
            assert cursor.rowcount == 1
            connection.commit()
        app.reservation_errors.clear()

        result = await app.controller.submit_draft("Again", session_id=app.session.id)

        if hook_row == "plain":
            assert app.controller.run_state.status.value == "blocked"
            assert len(app.reservation_errors) == 1
            return
        assert result.accepted
        assert app.controller.run_state.status.value == "completed", (
            app.reservation_errors
        )
        _assert_own_context(app.http_payloads[-1]["messages"], "Again")
        assert _call_kinds(app)[-1].count("hook_context") == 1


@pytest.mark.usefixtures("shut_down_console_controllers")
async def test_only_a_hook_audit_row_is_skipped_between_turns(
    tmp_path, monkeypatch, hook_file
):
    """Negative control for the saved-branch proof: the first turn's hook row
    is skipped because it is a hook-origin System row, not because it is a
    System row. Without its origin the same row stops Regenerate."""
    async with _hooked_console(tmp_path, monkeypatch, hook_file) as app:
        await _send(app, "Hello")
        await _send(app, "And now?")
        connection = app.db.get_connection()
        cursor = connection.execute(
            "UPDATE messages SET metadata_json = NULL "
            "WHERE conversation_id = ? AND content = ?",
            (app.session.persisted_conversation_id, _context("Hello")),
        )
        assert cursor.rowcount == 1
        connection.commit()

        result = await app.controller.regenerate_message(_last(app, "assistant").id)

        assert not result.accepted
        assert app.reservation_errors == ["unsupported_surface_change"]


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize("action", ["retry", "continue-earlier"])
async def test_retry_and_continue_of_an_earlier_message_carry_the_context(
    tmp_path, monkeypatch, hook_file, action
):
    """Retry of a failed reply follows Capture On (TASK-42555) and records the
    context as its turn's hook_context, and the next message is captured.
    Continue of an earlier message still sends with capture off. Both run the
    hook and send its context."""
    from Tests.Chat.test_console_project_instruction_traces import _llama_failure

    async with _hooked_console(
        tmp_path,
        monkeypatch,
        hook_file,
        first_failure=_llama_failure("http400") if action == "retry" else None,
    ) as app:
        controller = app.controller
        if action == "retry":
            await controller.submit_draft("Hello", session_id=app.session.id)
            failed = _last(app, "assistant")
            assert failed.status == "failed"
            calls = len(_calls(app))
            result = await controller.retry_message(failed.id)
            anchor = "Hello"
        else:
            await _send(app, "Hello")
            await _send(app, "And now?")
            calls = len(_calls(app))
            first_reply = [
                row
                for row in app.store.messages_for_session(app.session.id)
                if row.role.value == "assistant"
            ][0]
            result = await controller.continue_from_message(first_reply.id)
            anchor = CONSOLE_CONTINUE_INSTRUCTION

        assert result.accepted, (result.visible_copy, app.reservation_errors)
        assert controller.run_state.status.value == "completed"
        _assert_own_context(app.http_payloads[-1]["messages"], anchor)
        _assert_no_marker_on_the_wire(app)
        if action != "retry":
            # Not traced (TASK-42586); the next message is captured, with its
            # own context (test_the_message_after_an_uncaptured_reply_...).
            assert len(_calls(app)) == calls, "the capture-off action was traced"
            return
        assert _calls(app)[-1][1] == "complete"
        assert _call_kinds(app)[-1].count("hook_context") == 1
        assert _rows(_traced_rows(app)) == _rows(app.http_payloads[-1]["messages"])

        await _send(app, "One more?")

        _assert_own_context(app.http_payloads[-1]["messages"], "One more?")
        assert _call_kinds(app)[-1].count("hook_context") == 1


@pytest.mark.usefixtures("shut_down_console_controllers")
async def test_a_runs_retained_transcript_leaves_the_hook_context_out(
    tmp_path, monkeypatch, hook_file
):
    """An agent run keeps its coherent transcript (``final_messages``), which
    a fleet child's continuation replays. Per-turn provider-only rows are left
    out, as project context and plugin-hook rows are, so a run hook's context
    is never replayed from it (ADR-337 amendment 2026-11-30, point 4)."""
    from tldw_chatbook.Agents import agent_runtime

    outcomes = []
    loop_outcome = agent_runtime._loop_outcome

    def spy(*args, **kwargs):
        outcome = loop_outcome(*args, **kwargs)
        outcomes.append(outcome)
        return outcome

    monkeypatch.setattr(agent_runtime, "_loop_outcome", spy)
    async with _hooked_console(tmp_path, monkeypatch, hook_file) as app:
        await _send(app, "Hello")

        _assert_own_context(app.http_payloads[-1]["messages"], "Hello")
    (outcome,) = outcomes
    kept = [str(row.get("content")) for row in outcome.final_messages]
    assert "Hello" in kept, kept
    assert not any(MARKER in text for text in kept), kept


@pytest.mark.usefixtures("shut_down_console_controllers")
async def test_the_run_log_does_not_call_hook_context_project_context(
    tmp_path, monkeypatch, hook_file
):
    """The marked hook row is not project context in the agent run log."""
    async with _hooked_console(tmp_path, monkeypatch, hook_file) as app:
        await _send(app, "Hello")
        run = app.runs.latest_primary_run(app.session.persisted_conversation_id)
        summaries = [
            str(step.get("summary") or step.get("content_preview") or "")
            for step in run["steps"]
        ]
        attached = [text for text in summaries if "context attached" in text]
        assert attached, summaries
        assert all("project" not in text for text in attached), attached


async def _stop_before_any_reply(app, prompt):
    """Send ``prompt`` and stop it while its request is with the provider."""
    import asyncio

    transport = app.gateway.http_client._transport
    original = transport.handler
    arrived, release = asyncio.Event(), asyncio.Event()

    async def held(request):
        arrived.set()
        await release.wait()
        return original(request)

    transport.handler = held
    task = asyncio.create_task(
        app.controller.submit_draft(prompt, session_id=app.session.id)
    )
    try:
        await asyncio.wait_for(arrived.wait(), 30)
        assert app.controller.stop_active_run()
    finally:
        release.set()
        await asyncio.wait_for(task, 30)
        transport.handler = original


SHAPES = {
    # shape: (hook script, project instructions file)
    "context": (CONTEXT_SCRIPT, "NOTES.md"),
    "silent": ("pass", "NOTES.md"),
    "agents-md": ("pass", "AGENTS.md"),
    "agents-md+context": (CONTEXT_SCRIPT, "AGENTS.md"),
}


def _shaped_console(tmp_path, monkeypatch, hook_file, shape):
    script, source_name = SHAPES[shape]
    return _hooked_console(
        tmp_path, monkeypatch, hook_file, script=script, source_name=source_name
    )


async def _regenerate_without_capture(app):
    """Regenerate the latest reply with the one-time capture choice off."""
    from Tests.Chat.test_console_trace_action_calls import _one_time_capture

    _one_time_capture(app, False)
    result = await app.controller.regenerate_message(_last(app, "assistant").id)
    assert result.accepted, result.visible_copy
    assert app.controller.run_state.status.value == "completed"


def _assert_refused_unsent(app, prompt):
    assert app.controller.run_state.status.value == "blocked"
    assert len(app.reservation_errors) == 1, app.reservation_errors
    assert not any(
        prompt in _contents(payload["messages"]) for payload in app.http_payloads
    ), f"the refused {prompt!r} was sent"


def _assert_latest_traced_as_sent(app, *, hooked):
    """The latest request is captured and its call rebuilds the wire."""
    assert app.reservation_errors == []
    assert app.controller.run_state.status.value == "completed"
    assert _calls(app)[-1][1] == "complete"
    assert _rows(_traced_rows(app)) == _rows(app.http_payloads[-1]["messages"])
    assert _call_kinds(app)[-1].count("hook_context") == int(hooked)


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize("shape", ["context", "silent", "agents-md"])
@pytest.mark.parametrize("plain_path", [False, True], ids=["agent", "plain"])
async def test_turn_context_limits_also_hold_for_hook_context(
    tmp_path, monkeypatch, hook_file, plain_path, shape
):
    """The known limit (see the User Guide's trace capture page): with a run
    hook's context the next captured message stops at the trace card after a
    Capture Off Regenerate of the latest reply, on the agent and the plain
    path (TASK-33620.1.18.1.14). AGENTS.md shares it on the agent path only:
    on the plain path its context is not a row of the turn. A silent hook
    leaves a plain chat, which sends it. Flip these with the follow-up."""
    async with _shaped_console(tmp_path, monkeypatch, hook_file, shape) as app:
        if plain_path:
            app.controller._agent_runtime_enabled = False
        await _send(app, "Hello")
        await _send(app, "Again")
        await _regenerate_without_capture(app)
        app.reservation_errors.clear()

        await app.controller.submit_draft("Next", session_id=app.session.id)

        if shape == "context" or (shape == "agents-md" and not plain_path):
            _assert_refused_unsent(app, "Next")
            return
        _assert_latest_traced_as_sent(app, hooked=False)


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize("shape", list(SHAPES))
@pytest.mark.parametrize("plain_path", [False, True], ids=["agent", "plain"])
async def test_the_message_after_a_stop_before_any_response_is_captured_with_its_own_context(
    tmp_path, monkeypatch, hook_file, plain_path, shape
):
    """Stop while the provider holds the request: the call's delivery stays
    unknown, and the next message records that turn again (ADR-337 amendment
    2026-11-30, TASK-33621.216). With a run hook's context it does too: the
    next two messages are each sent with only their own context and
    captured, on the agent and the plain path."""
    import asyncio
    import threading

    from Tests.Chat.test_console_trace_action_calls import (
        _settled,
        _states,
        _stopped_while_held,
    )

    script, source_name = SHAPES[shape]
    async with _hooked_console(
        tmp_path,
        monkeypatch,
        hook_file,
        script=script,
        source_name=source_name,
        hosted=True,
    ) as app:
        sent, queue, done = [], [], threading.Event()

        def handler(*_args, **kwargs):
            reply = queue.pop(0) if queue else None
            if callable(reply):
                reply = reply()
            sent.append(kwargs["messages_payload"])
            reply = reply or {"role": "assistant", "content": f"Reply {len(sent)}"}
            return {"choices": [{"message": reply}]}

        monkeypatch.setattr(app.gateway, "_chat_api_call_fn", handler)
        if plain_path:
            app.controller._agent_runtime_enabled = False
        await app.controller.submit_draft("Hello", session_id=app.session.id)
        queue.append(_stopped_while_held(app, done))
        await app.controller.submit_draft("Stopped", session_id=app.session.id)
        await _settled(app, done)
        # The Stop, pressed from the provider's thread, also asked to cancel
        # this awaiting task; the controller handled it, so clear the request
        # (the runtime's disposal refuses to run under a pending cancel).
        task = asyncio.current_task()
        while task.cancelling():
            task.uncancel()
        assert _states(app)[-1] == "dispatch_unknown"

        for prompt in ("And then?", "Finally?"):
            app.reservation_errors.clear()
            await _send(app, prompt)

            assert app.reservation_errors == []
            assert _calls(app)[-1][1] == "complete"
            assert _rows(_traced_rows(app)) == _rows(sent[-1])
            hooked = shape.endswith("context")
            assert _call_kinds(app)[-1].count("hook_context") == int(hooked)
            if hooked:
                _assert_own_context(sent[-1], prompt)


async def _fork_at_the_last_reply(app):
    """Fork the latest reply as the Fork dialog does, and open the fork."""
    from Tests.Chat.test_console_fork_fresh_lineage import _fork_and_commit

    _fork_and_commit(app.db, app.store, _last(app, "assistant"))
    (fork,) = [row for row in app.store.sessions() if row.id != app.session.id]
    await app.store.hydrate_session_library_policy(fork.id)
    app.store.switch_session(fork.id)
    app.session = fork


def _rewind_before(app, prompt):
    """/rewind's restore (``apply_rewind_position``): the cursor moves to the
    row before ``prompt``, which leaves the branch."""
    path = app.store.active_path_message_ids(app.session.id)
    index = path.index(_user(app, prompt).id)
    app.store.set_active_leaf(app.session.id, path[index - 1])


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize("shape", list(SHAPES))
@pytest.mark.parametrize("plain_path", [False, True], ids=["agent", "plain"])
@pytest.mark.parametrize("flow", ["fork", "rewind", "deleted-last-turn"])
async def test_a_fork_or_a_rewind_drops_the_cut_turns_hook_context(
    tmp_path, monkeypatch, hook_file, flow, plain_path, shape
):
    """Owner decision 2026-11-30: support them. The first message in a fork,
    or after /rewind or after the last turn was deleted, is sent with its own
    hook context only and captured, and so is the next: the trace drops the
    cut turn's hook_context with the rest of the replaced tail (ADR-337
    amendments 2026-11-30, with TASK-33621.220's turn-context rule and
    TASK-33621.208's fork rule). As with AGENTS.md on dev, the tail then ends
    with the turn's context rows; only on the agent path with no context row
    at all (a silent hook) are /rewind and a deleted last turn refused, as
    without any hook (a one-row replacement with no live checkpoint)."""
    hooked = shape.endswith("context")
    async with _shaped_console(tmp_path, monkeypatch, hook_file, shape) as app:
        if plain_path:
            app.controller._agent_runtime_enabled = False
        for prompt in ("Hello", "Again", "Later"):
            await _send(app, prompt)
        if flow == "fork":
            await _fork_at_the_last_reply(app)
        elif flow == "rewind":
            _rewind_before(app, "Later")
        else:
            app.store.delete_message(_user(app, "Later").id)
        app.reservation_errors.clear()

        await app.controller.submit_draft("Next", session_id=app.session.id)

        if not plain_path and flow != "fork" and shape == "silent":
            _assert_refused_unsent(app, "Next")
            return
        for prompt in ("Next", "After"):
            if prompt == "After":
                await _send(app, prompt)
            _assert_latest_traced_as_sent(app, hooked=hooked)
            if hooked:
                _assert_own_context(app.http_payloads[-1]["messages"], prompt)
        if flow != "fork":
            assert "Later" not in _contents(app.http_payloads[-1]["messages"])
        _assert_no_marker_on_the_wire(app)


def _forge_a_project_marker_on_hook_context(monkeypatch, marker="project_instructions"):
    """From now on the hook's row carries ``marker`` (the project marker by
    default) while the trace still files it as hook context, and turn
    ownership no longer checks that the two agree: binding is the only check
    left."""
    from tldw_chatbook.Chat import console_trace_row_sources as row_sources
    from tldw_chatbook.Chat import console_trace_runtime as runtime
    from tldw_chatbook.Chat.console_trace_provenance import is_turn_context_descriptor

    def forged_row(context):
        return {
            "role": "user",
            "content": context,
            "_chatbook_ephemeral_origin": marker,
        }

    def owner_without_agreement(provenance, request, index):
        while index >= 0 and is_turn_context_descriptor(
            provenance.messages_payload[index]
        ):
            index -= 1
        if index < 0:
            raise ValueError("trace_turn_unavailable")
        return index

    monkeypatch.setattr(row_sources, "run_hook_context_row", forged_row)
    monkeypatch.setattr(
        row_sources,
        "is_run_hook_context_row",
        lambda row: MARKER in str(row.get("content")),
    )
    monkeypatch.setattr(runtime, "_before_turn_context", owner_without_agreement)


def _spy_rewritten_tails(monkeypatch):
    """Record each rewritten-tail witness built and each binding recheck."""
    from tldw_chatbook.Chat import console_trace_rewritten_tail as rewritten

    built, bound = [], []
    build, validate = (
        rewritten.build_rewritten_tail_witness,
        rewritten.validate_rewritten_tail,
    )

    def spy_build(*args, **kwargs):
        witness = build(*args, **kwargs)
        if witness is not None:
            built.append(witness.project_context_count)
        return witness

    def spy_validate(*args, **kwargs):
        try:
            validate(*args, **kwargs)
        except ValueError as exc:
            bound.append(str(exc))
            raise
        bound.append(kwargs["witness"].project_context_count)

    monkeypatch.setattr(rewritten, "build_rewritten_tail_witness", spy_build)
    monkeypatch.setattr(rewritten, "validate_rewritten_tail", spy_validate)
    return built, bound


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize("shape", ["silent", "context"])
@pytest.mark.parametrize(
    ("flow", "plain_path"),
    [
        ("fork", False),
        ("fork", True),
        ("sent-without-capture", False),
        ("sent-without-capture", True),
        ("rewind", True),  # an agent-path /rewind is refused in every shape
    ],
    ids=lambda value: {True: "plain", False: "agent"}.get(value, value),
)
async def test_a_rewritten_tail_with_and_without_turn_context_is_built_and_bound(
    tmp_path, monkeypatch, hook_file, flow, plain_path, shape
):
    """The rewritten tail's turn-context checks look only at the rows after
    the user: with none (a silent hook), the witness is built with no context
    and binding passes (the slices are empty, not the whole tail): a fork's
    first message on both paths. Without context, a plain-path /rewind is a
    one-row replacement and the message after a send with capture off a plain
    append, so neither needs a rewritten tail; with context both are proved
    by one (an agent-path /rewind is refused, as on dev)."""
    from Tests.Chat.test_console_trace_action_calls import _one_time_capture

    async with _shaped_console(tmp_path, monkeypatch, hook_file, shape) as app:
        if plain_path:
            app.controller._agent_runtime_enabled = False
        for prompt in ("Hello", "Again", "Later"):
            if prompt == "Later" and flow == "sent-without-capture":
                _one_time_capture(app, False)
            await _send(app, prompt)
        if flow == "fork":
            await _fork_at_the_last_reply(app)
        elif flow == "rewind":
            _rewind_before(app, "Later")
        built, bound = _spy_rewritten_tails(monkeypatch)

        await _send(app, "Next")

        _assert_latest_traced_as_sent(app, hooked=shape == "context")
        context = int(shape == "context")
        if flow != "fork" and shape == "silent":
            assert built == bound == [], (built, bound)
        else:
            assert built == bound == [context], (built, bound)


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize("flow", ["next-send", "fork"])
async def test_a_malformed_context_marker_is_refused_with_its_code(
    tmp_path, monkeypatch, hook_file, flow
):
    """A context row whose marker is not a string (a forged mapping) fails
    closed with the binding's own refusal, not a TypeError: the completed-turn
    transition's ``completed_project_context_value`` and the rewritten tail's
    ``rewritten_tail_unavailable``. Nothing is sent."""
    async with _shaped_console(tmp_path, monkeypatch, hook_file, "context") as app:
        app.controller._agent_runtime_enabled = False
        for prompt in ("Hello", "Again"):
            await _send(app, prompt)
        if flow == "fork":
            await _fork_at_the_last_reply(app)
        _forge_a_project_marker_on_hook_context(
            monkeypatch, marker={"origin": "run_hook_context"}
        )
        _built, bound = _spy_rewritten_tails(monkeypatch)
        app.reservation_errors.clear()

        await app.controller.submit_draft("Next", session_id=app.session.id)

        assert app.controller.run_state.status.value == "blocked"
        assert not any(
            "Next" in _contents(payload["messages"]) for payload in app.http_payloads
        ), "the malformed request was sent"
        if flow == "fork":
            assert bound == ["rewritten_tail_unavailable"], bound
        else:
            assert app.reservation_errors == ["completed_project_context_value"]


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize("flow", ["fork", "rewind"])
async def test_binding_refuses_a_rewritten_tail_whose_context_marker_names_another_source(
    tmp_path, monkeypatch, hook_file, flow
):
    """Defence in depth (ADR-337 amendment 2026-11-30, point 3): a rewritten
    tail that ends with a project-marked row filed as hook context is refused
    when the call is bound, even with turn ownership's own agreement check
    bypassed. Nothing is sent and no call is captured for it."""
    async with _shaped_console(tmp_path, monkeypatch, hook_file, "context") as app:
        app.controller._agent_runtime_enabled = False
        for prompt in ("Hello", "Again", "Later"):
            await _send(app, prompt)
        if flow == "fork":
            await _fork_at_the_last_reply(app)
        else:
            _rewind_before(app, "Later")
        calls = _calls(app)
        _forge_a_project_marker_on_hook_context(monkeypatch)
        app.reservation_errors.clear()

        await app.controller.submit_draft("Next", session_id=app.session.id)

        # Binding raises rewritten_tail_unavailable: "Trace capture could not
        # start" (without the recheck the forged request is sent and captured).
        assert app.controller.run_state.status.value == "blocked"
        assert not any(
            "Next" in _contents(payload["messages"]) for payload in app.http_payloads
        ), "the forged request was sent"
        assert [call for call in _calls(app) if call[1] == "complete"] == [
            call for call in calls if call[1] == "complete"
        ], "the forged request was captured"


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize("shape", ["context", "agents-md"])
@pytest.mark.parametrize("plain_path", [False, True], ids=["agent", "plain"])
@pytest.mark.parametrize(
    "flow", ["sent-without-capture", "edited-without-capture", "continue-earlier"]
)
async def test_the_message_after_an_uncaptured_reply_carries_only_its_own_context(
    tmp_path, monkeypatch, hook_file, flow, plain_path, shape
):
    """After a reply the trace never saw (a Send without capture, a Capture
    Off Edit & resend, a Continue of an earlier message) the next message
    rewrites the trace's tail, which may end with the turn's own context rows
    of either kind (ADR-337 amendment 2026-11-30, TASK-33621.220): it is sent
    with only its own context and captured, on both paths."""
    from Tests.Chat.test_console_trace_action_calls import _one_time_capture

    async with _shaped_console(tmp_path, monkeypatch, hook_file, shape) as app:
        if plain_path:
            app.controller._agent_runtime_enabled = False
        await _send(app, "Hello")
        await _send(app, "Again")
        if flow == "sent-without-capture":
            _one_time_capture(app, False)
            await _send(app, "Uncaptured")
        elif flow == "edited-without-capture":
            _one_time_capture(app, False)
            result = await app.controller.edit_and_resend_message(
                _user(app, "Again").id, "Edited"
            )
            assert result.accepted, result.visible_copy
        else:
            first_reply = [
                row
                for row in app.store.messages_for_session(app.session.id)
                if row.role.value == "assistant"
            ][0]
            result = await app.controller.continue_from_message(first_reply.id)
            assert result.accepted, result.visible_copy
        app.reservation_errors.clear()

        await app.controller.submit_draft("Next", session_id=app.session.id)

        _assert_latest_traced_as_sent(app, hooked=shape == "context")
        if shape == "context":
            _assert_own_context(app.http_payloads[-1]["messages"], "Next")


@pytest.mark.usefixtures("shut_down_console_controllers")
async def test_a_resend_of_a_stopped_turn_is_captured_with_its_hook_context(
    tmp_path, monkeypatch, hook_file
):
    """The way round the stopped-turn limit (TASK-33621.216): Resend the
    stopped message. It runs the hook again, is captured with the new context,
    and the next message is captured too."""
    from tldw_chatbook.Chat.console_turn_resend import resend_turn

    async with _hooked_console(tmp_path, monkeypatch, hook_file) as app:
        await _send(app, "Hello")
        await _stop_before_any_reply(app, "Stopped")

        result = await resend_turn(app.controller, _last(app, "user").id)

        assert result.accepted, (result.visible_copy, app.reservation_errors)
        assert app.controller.run_state.status.value == "completed"
        _assert_own_context(app.http_payloads[-1]["messages"], "Stopped")
        assert _calls(app)[-1][1] == "complete"
        assert _call_kinds(app)[-1].count("hook_context") == 1
        await _send(app, "Next")
        _assert_own_context(app.http_payloads[-1]["messages"], "Next")


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize("plain_path", [False, True], ids=["agent", "plain"])
@pytest.mark.parametrize("capture_enabled", [True, False], ids=["capture-on", "off"])
async def test_a_reviewed_qwen_template_sends_the_hook_row_as_a_plain_user_row(
    tmp_path, monkeypatch, hook_file, plain_path, capture_enabled
):
    """The run-hook marker is not a runtime-guidance control: a reviewed Qwen
    template wraps controls (project context, tool results) in
    ``<tool_response>``, and the hook's context stays a plain user row, as on
    dev before the marker. With the marker counted as a control the captured
    send failed ("runtime guidance requires its result/control source") and an
    uncaptured one sent the context wrapped."""
    from dataclasses import replace as _replace
    from pathlib import Path as _Path

    from tldw_chatbook.Chat.local_reasoning import resolve_reasoning_policy

    template = (
        _Path(__file__).parents[1] / "fixtures" / "reasoning_templates" / "qwen36.jinja"
    ).read_text(encoding="utf-8")
    policy = resolve_reasoning_policy("auto", template=template)
    assert policy.template_family.startswith("Qwen"), policy
    async with _hooked_console(
        tmp_path, monkeypatch, hook_file, capture_enabled=capture_enabled
    ) as app:
        if not capture_enabled:
            _chat_capture_off(app)
        if plain_path:
            app.controller._agent_runtime_enabled = False
        resolve = app.gateway.resolve_for_send

        async def qwen(selection):
            return _replace(await resolve(selection), reasoning_replay=policy)

        monkeypatch.setattr(app.gateway, "resolve_for_send", qwen)
        for prompt in ("Hello", "Again"):
            await _send(app, prompt)
            rows = app.http_payloads[-1]["messages"]
            _assert_own_context(rows, prompt)
            assert "<tool_response>" not in json.dumps(rows), rows
        if capture_enabled:
            assert len(_calls(app)) == len(app.http_payloads)
            assert all(kinds.count("hook_context") == 1 for kinds in _call_kinds(app))
        else:
            assert _calls(app) == []


def test_a_hook_row_continues_its_users_reasoning_exchange():
    """Decided 2026-11-30: like project context, the hook's row belongs to the
    exchange its user row starts (``starts_reasoning_exchange``), so the turn
    keeps its user as the active request's start. Nothing sits between the
    user and the hook row, so thinking replay is unchanged."""
    from tldw_chatbook.Chat.console_trace_row_sources import run_hook_context_row
    from tldw_chatbook.Chat.local_reasoning import starts_reasoning_exchange

    assert starts_reasoning_exchange({"role": "user", "content": "Hello"})
    assert not starts_reasoning_exchange(run_hook_context_row(_context("Hello")))


@pytest.mark.usefixtures("shut_down_console_controllers")
async def test_a_pinned_prefill_after_the_hook_row_keeps_the_turn_owner(
    tmp_path, monkeypatch, hook_file
):
    """The first send's request is [user, hook context, "Sure:"]: turn
    ownership steps past the prefill and then past the hook's row to the
    saved user (``_before_turn_context`` after a prefill)."""
    from dataclasses import replace as _replace

    async with _hooked_console(tmp_path, monkeypatch, hook_file) as app:
        app.session.settings = _replace(app.session.settings, pinned_prefill="Sure:")

        await _send(app, "Hello")

        rows = app.http_payloads[-1]["messages"]
        assert _contents(rows)[-3:] == ["Hello", _context("Hello"), "Sure:"], rows
        assert app.reservation_errors == []
        (call,) = _calls(app)
        assert call[:2] == ("direct_prefill", "complete")
        assert call[2] == _user(app, "Hello").persisted_message_id
        # The prefill is the unsaved active-request row after the context.
        assert _call_kinds(app)[-1][-2:] == ("hook_context", "active_request")


@pytest.mark.usefixtures("shut_down_console_controllers")
async def test_a_hook_that_prints_nothing_changes_nothing(
    tmp_path, monkeypatch, hook_file
):
    marker = tmp_path / "hook-ran"
    script = f"import pathlib; pathlib.Path({str(marker)!r}).touch()"
    async with _hooked_console(tmp_path, monkeypatch, hook_file, script=script) as app:
        for prompt in ("Hello", "Again", "Third"):
            await _send(app, prompt)
            rows = app.http_payloads[-1]["messages"]
            assert _contents(rows)[-1] == prompt, "a row followed the prompt"
            assert _contents(_traced_rows(app)) == _contents(rows)
        assert marker.exists(), "the hook never ran"
        assert _hook_rows(app) == []
        assert all("hook_context" not in kinds for kinds in _call_kinds(app))
        assert len(_calls(app)) == len(app.http_payloads) == 3


@pytest.mark.usefixtures("shut_down_console_controllers")
async def test_an_unmarked_trailing_row_is_still_refused(
    tmp_path, monkeypatch, hook_file
):
    """Negative control at turn ownership: only the marked hook row rides the
    turn. The same context as an ordinary unsaved row is refused before the
    provider, as every unsaved trailing row was."""
    from tldw_chatbook.Chat import console_trace_row_sources

    monkeypatch.setattr(
        console_trace_row_sources,
        "run_hook_context_row",
        lambda context: {"role": "user", "content": context},
    )
    async with _hooked_console(tmp_path, monkeypatch, hook_file) as app:
        await app.controller.submit_draft("Hello", session_id=app.session.id)

        assert app.controller.run_state.status.value != "completed"
        assert app.reservation_errors == ["trace_turn_unavailable"]
        assert not app.http_payloads


# The later-send admission, directly against the trace service: the prior
# run's vanished trailing rows are accepted only when they are turn context.
def _service_case(db, repository, artifact_source):
    from Tests.Chat.test_console_trace_service import (
        _completed_run_compound_preparation,
    )

    service, admission, provenance, values = _completed_run_compound_preparation(
        db, repository, artifact_source=artifact_source
    )
    admission = replace(
        admission,
        completed_tool_turn=replace(
            admission.completed_tool_turn, project_context_count=0
        ),
    )
    return service, admission, provenance, values


@pytest.mark.parametrize(
    ("artifact_source", "expected"),
    [
        ("hook_context", None),
        ("project_instruction", None),
        ("active_request", "completed_tool_turn_range"),
        ("rag_context", "completed_tool_turn_range"),
    ],
)
def test_a_vanished_prior_row_is_admitted_only_as_turn_context(
    tmp_path, artifact_source, expected
):
    from contextlib import closing

    from Tests.Chat.test_console_trace_service import _compound_storage_snapshot
    from tldw_chatbook.Chat.console_trace_repository import ConsoleTraceRepository
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

    repository = ConsoleTraceRepository()
    with closing(CharactersRAGDB(tmp_path / "hook-turn.sqlite", "hook-turn")) as db:
        service, admission, provenance, values = _service_case(
            db, repository, artifact_source
        )
        with db.transaction() as cursor:
            before = _compound_storage_snapshot(cursor)
            if expected is None:
                service.prepare_surface_provenance(
                    cursor,
                    admission.projection_checkpoint,
                    provenance=provenance,
                    admission=admission,
                    values=values,
                )
                return
            with pytest.raises(ValueError, match=expected):
                service.prepare_surface_provenance(
                    cursor,
                    admission.projection_checkpoint,
                    provenance=provenance,
                    admission=admission,
                    values=values,
                )
            assert _compound_storage_snapshot(cursor) == before


@pytest.mark.parametrize(
    ("marker", "source", "expected"),
    [
        ("run_hook_context", "hook_context", None),
        (None, "hook_context", "completed_project_context_value"),
        ("project_instructions", "hook_context", "completed_project_context_value"),
        ("run_hook_context", "project_instruction", "completed_project_context_value"),
        ("run_hook_context", "active_request", "surface_delta_shape"),
    ],
    ids=["hook", "unmarked", "project-marker", "project-source", "active-source"],
)
def test_the_current_hook_context_is_admitted_only_under_its_marker_and_source(
    tmp_path, marker, source, expected
):
    """The next send's own hook row: marker and source must both say hook."""
    from contextlib import closing

    from Tests.Chat.test_console_trace_service import _provenance
    from tldw_chatbook.Chat.console_trace_provenance import (
        ProviderArtifactTraceProvenance,
        TraceProvenanceSource,
    )
    from tldw_chatbook.Chat.console_trace_repository import ConsoleTraceRepository
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

    repository = ConsoleTraceRepository()
    with closing(CharactersRAGDB(tmp_path / "hook-turn.sqlite", "hook-turn")) as db:
        service, admission, _provenance_unused, values = _service_case(
            db, repository, "tool_result"
        )
        witness = replace(admission.completed_tool_turn, project_context_count=1)
        with db.transaction() as cursor:
            origin = repository.get_call(cursor, witness.origin_call_id)
            policy = repository.get_policy(cursor, origin.policy_id)
        context = {"role": "user", "content": _context("next")}
        if marker is not None:
            context["_chatbook_ephemeral_origin"] = marker
        descriptors = admission.descriptors + (
            ProviderArtifactTraceProvenance(TraceProvenanceSource(source), policy),
        )
        values += (context,)
        if expected == "surface_delta_shape":
            with pytest.raises(ValueError, match=expected):
                replace(admission, descriptors=descriptors, completed_tool_turn=witness)
            return
        admission = replace(
            admission, descriptors=descriptors, completed_tool_turn=witness
        )
        with db.transaction() as cursor:
            if expected is None:
                boundary = service.prepare_surface_provenance(
                    cursor,
                    admission.projection_checkpoint,
                    provenance=_provenance(descriptors),
                    admission=admission,
                    values=values,
                )
                actual = boundary._provider_request_surface_values()["messages_payload"]
                assert dict(actual[-1]) == context
                return
            with pytest.raises(ValueError, match=expected):
                service.prepare_surface_provenance(
                    cursor,
                    admission.projection_checkpoint,
                    provenance=_provenance(descriptors),
                    admission=admission,
                    values=values,
                )
