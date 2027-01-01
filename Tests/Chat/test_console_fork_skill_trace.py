"""A fork skill's turn is captured without the chat's history (TASK-49610).

A skill with ``context: fork`` sends the session's system prompt and its own
text; the earlier messages are left out on purpose. With an ``AGENTS.md`` or a
prompt hook the request carries a second new row, and the trace planner asked
that the first row follow the recorded history, which it does not.

ADR-337's fork amendment admits exactly that turn, because the step that ran
the fork skill declared it. These tests drive the real controller, agent
bridge, gateway, trace runtime and service; only provider HTTP is faked. The
second half checks each part of the proof on its own.
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from dataclasses import replace
from types import SimpleNamespace
from uuid import uuid4

import pytest

from Tests.Chat.test_console_hook_context_trace_component import (
    _assert_no_marker_on_the_wire,
    _assert_own_context,
    _calls,
    _hooked_console,
    _last,
    _rows,
    _traced_rows,
    _user,
)
from Tests.Chat.test_console_hook_context_trace_component import (
    hook_file as _hook_file,
)
from Tests.Chat.test_console_project_instruction_traces import (
    GUIDANCE,
    _project_console,
    _use_lane,
    _use_own_fork_skill,
)
from Tests.Chat.test_console_trace_action_calls import (
    _console,
    _one_time_capture,
    _settled,
    _states,
    _stopped_while_held,
)
from Tests.Chat.test_console_trace_rewritten_tail import (
    CONVERSATION,
    OWNER,
    _Branch,
    _system_row,
)
from tldw_chatbook.Chat.console_trace_models import FrozenTracePolicy
from tldw_chatbook.Chat.console_trace_native_reader import ConsoleTraceNativeReader
from tldw_chatbook.Chat.console_trace_provenance import (
    ConsoleRequestRoute,
    DerivedTraceProvenance,
    ProviderArtifactTraceProvenance,
    TraceProvenanceAlignmentError,
    TraceProvenanceSource,
    TraceTransformKind,
    request_route_provenance,
)
from tldw_chatbook.Chat.console_trace_service import ConsoleTraceService
from tldw_chatbook.Chat.console_workflow_runs import native_workflow_qualified

hook_file = _hook_file
pytestmark = [
    pytest.mark.bootstrap_profile,
    pytest.mark.usefixtures("shut_down_console_controllers"),
]


async def _send(app, draft):
    """Send ``draft``; check it is captured exactly as the provider got it."""
    wire = getattr(app, "sent", app.http_payloads)
    before = len(wire)
    result = await app.controller.submit_draft(draft, session_id=app.session.id)
    run = app.controller.run_state_for(app.session.id)
    assert run.status.value == "completed", (draft, run, app.reservation_errors)
    assert app.reservation_errors == []
    assert app.store.preparation_for_session(app.session.id) is None
    assert len(wire) == before + 1
    sent = _rows(wire[-1] if wire is not app.http_payloads else wire[-1]["messages"])
    assert _rows(_traced_rows(app)) == sent
    texts = [str(content) for _role, content in sent]
    if draft.startswith("$"):
        roles = [role for role, _content in sent]
        assert roles[roles.index("user") :] == ["user"] * roles.count("user")
        assert texts[roles.index("user")].startswith("FORK_BODY"), texts
        assert "assistant" not in roles
    else:
        assert "FORK_BODY" not in str(texts)
        assert any(text.endswith(draft) for text in texts), texts
    return result


def _saved_calls(app):
    """Every captured request, by call."""
    reader = ConsoleTraceNativeReader(app.db)
    return {
        call.call_id: call.capture.request["messages_payload"]
        for turn in dict.fromkeys(turn for _route, _state, turn in _calls(app))
        for call in reader.read_calls(turn)
    }


async def _assert_refused(app, draft):
    """``draft`` stops at the trace card; nothing is sent.

    A saved reply before the fork's text is refused by the finished turn's
    own proof first, under its own code.
    """
    app.reservation_errors.clear()
    wire = getattr(app, "sent", app.http_payloads)
    before = len(wire)
    await app.controller.submit_draft(draft, session_id=app.session.id)
    assert app.controller.run_state_for(app.session.id).status.value == "blocked"
    (error,) = app.reservation_errors
    assert error in {"unsupported_surface_change", "completed_project_turn_anchor"}
    assert len(wire) == before


@pytest.mark.parametrize("pii", [False, True], ids=["plain", "redacted"])
@pytest.mark.parametrize("cold", [False, True], ids=["warm", "restarted"])
async def test_fork_skills_and_the_messages_between_them_are_captured(
    tmp_path, monkeypatch, cold, pii
):
    """Each fork, a fork straight after a fork, and each message after one.

    A message after a fork carries the whole chat again: it is not taken for
    a Retry or Regenerate of the fork's turn. Earlier calls read back as they
    were.
    """
    async with _project_console(
        tmp_path, monkeypatch, pii_redaction_enabled=pii
    ) as app:
        await _use_own_fork_skill(app, tmp_path / "skills")
        saved = {}
        for draft in (
            "plain one",
            "$own-fork a",
            "plain two",
            "$own-fork b",
            "$own-fork c",
            "$own-fork c",
            "plain three",
            "plain four",
        ):
            if cold:
                app.restart_factory()
            await _send(app, draft)
            calls = _saved_calls(app)
            assert {key: calls[key] for key in saved} == saved
            saved = calls
        contents = [
            content for _role, content in _rows(app.http_payloads[-1]["messages"])
        ]
        said = [text for text in contents if str(text).startswith(("plain", "$"))]
        assert said == [
            "plain one", "$own-fork a", "plain two", "$own-fork b", "$own-fork c",
            "$own-fork c", "plain three", "plain four",
        ]  # fmt: skip


@pytest.mark.parametrize(
    "before", ["failed", "uncaptured", "regenerated", "edited", "tools"]
)
async def test_a_fork_skill_is_captured_whatever_the_last_turn_was(
    tmp_path, monkeypatch, before
):
    """The chat's last turn failed, was sent uncaptured, or was replayed."""
    import httpx

    def fail(_request):
        return httpx.Response(400, json={"error": {"message": "fixture"}})

    options = {"tools": 1} if before == "tools" else {}
    if before == "failed":
        options = {"first_failure": fail}
    async with _project_console(tmp_path, monkeypatch, **options) as app:
        await _use_own_fork_skill(app, tmp_path / "skills")
        controller = app.controller
        if before == "uncaptured":
            await _send(app, "plain one")
            _one_time_capture(app, False)
        await controller.submit_draft("plain two", session_id=app.session.id)
        if before == "regenerated":
            await controller.regenerate_message(_last(app, "assistant").id)
        elif before == "edited":
            await controller.edit_and_resend_message(_last(app, "user").id, "edited")
        assert app.reservation_errors == []
        await _send(app, "$own-fork a")
        if before == "failed":
            # Refused before this change too, without an AGENTS.md: the plain
            # message's history skips the failed reply in its middle, which
            # ADR-337 does not admit (TASK-49610).
            await _assert_refused(app, "plain three")
        else:
            await _send(app, "plain three")


@pytest.mark.parametrize("rerecorded", [False, True], ids=["planned", "re-recorded"])
async def test_a_fork_skill_is_captured_after_a_stop_before_any_reply(
    tmp_path, monkeypatch, rerecorded
):
    """The last call's delivery is unknown; the fork's own proof still holds.

    Also when another proof refuses first and the turn is planned once more.
    """
    import threading

    replies, done = [], threading.Event()
    async with _console(tmp_path, monkeypatch, hosted=True, replies=replies) as app:
        await _use_own_fork_skill(app, tmp_path / "skills")
        await _send(app, "plain one")
        replies.append(_stopped_while_held(app, done))
        await app.controller.submit_draft("plain two", session_id=app.session.id)
        await _settled(app, done)
        assert _states(app)[-1] == "dispatch_unknown"
        prepare, plans = ConsoleTraceService.prepare_current_surface_delta, []

        def planned(self, *args, **kwargs):
            plans.append(kwargs.get("after_action"))
            if rerecorded and len(plans) == 1:
                raise ValueError("completed_tool_turn_revision")
            return prepare(self, *args, **kwargs)

        monkeypatch.setattr(
            ConsoleTraceService, "prepare_current_surface_delta", planned
        )
        await _send(app, "$own-fork a")
        if rerecorded:
            assert plans[0] is None and plans[1].rerecord


@pytest.mark.skipif(
    not native_workflow_qualified(), reason="native POSIX group custody required"
)
@pytest.mark.parametrize("agent", [True, False], ids=["agent", "direct"])
@pytest.mark.parametrize("source_name", ["NOTES.md", "AGENTS.md"])
async def test_a_fork_skill_is_captured_with_a_prompt_hooks_context(
    tmp_path, monkeypatch, hook_file, source_name, agent
):
    async with _hooked_console(
        tmp_path, monkeypatch, hook_file, source_name=source_name
    ) as app:
        _use_lane(app, monkeypatch, agent)
        await _use_own_fork_skill(app, tmp_path / "skills")
        for draft in ("plain one", "$own-fork a", "plain two"):
            await _send(app, draft)
            if draft.startswith("plain"):
                _assert_own_context(app.http_payloads[-1]["messages"], draft)
        _assert_no_marker_on_the_wire(app)


@asynccontextmanager
async def _long_chat(tmp_path, monkeypatch, saved=258, first="plain one", tail=""):
    """A console on a restored chat of ``saved`` messages, then ``first`` sent.

    ``tail`` ends the last saved reply.
    """
    from tldw_chatbook.Chat.chat_conversation_service import ChatConversationService
    from tldw_chatbook.Chat.console_conversation_hydration import (
        console_messages_from_conversation_tree,
    )

    async with _project_console(tmp_path, monkeypatch) as app:
        await _use_own_fork_skill(app, tmp_path / "skills")
        chats = ChatConversationService(app.db)
        conversation = chats.create_conversation(
            title="Long chat", scope_type="global", state="in-progress"
        )
        project = app.session.project_instruction_state
        parent = None
        with app.db.transaction():
            for index in range(saved):
                role = "user" if index % 2 == 0 else "assistant"
                parent = app.db.add_message(
                    {
                        "conversation_id": conversation,
                        "parent_message_id": parent,
                        "sender": role,
                        "role": role,
                        "content": f"{role} {index}{tail if index == saved - 1 else ''}",
                        "timestamp": f"2026-11-12T00:{index // 60:02d}:"
                        f"{index % 60:02d}.000000+00:00",
                    }
                )
        tree = chats.get_conversation_tree(
            conversation, depth_cap=10_000, root_limit=10_000
        )
        app.session = app.store.restore_persisted_session(
            title="Long chat",
            workspace_id="project-trace",
            persisted_conversation_id=conversation,
            all_nodes=console_messages_from_conversation_tree(tree, db=app.db),
            active_leaf_persisted_id=parent,
            settings=app.store.session_settings(app.session.id),
        )
        app.store.set_session_project_instruction_state(app.session.id, project)
        if first:
            await _send_captured(app, first)
            assert len(app.http_payloads[-1]["messages"]) > 256
        yield app


async def _send_captured(app, draft):
    _one_time_capture(app, True)
    await _send(app, draft)


@pytest.mark.parametrize("cold", [False, True], ids=["warm", "restarted"])
async def test_a_fork_skill_is_captured_in_a_chat_over_256_rows(
    tmp_path, monkeypatch, cold
):
    """The fork replaces a chain of links; the message after it records all again.

    That message carries more new rows than any other rewrite may (ADR-337
    fork amendment, point 2 of its 2026-12-26 addition).
    """
    async with _long_chat(tmp_path, monkeypatch) as app:
        saved = _saved_calls(app)
        for draft in ("$own-fork a", "plain two", "plain three", "$own-fork b",
                      "$own-fork c", "plain four"):  # fmt: skip
            if cold:
                app.restart_factory()
            await _send_captured(app, draft)
            assert GUIDANCE in str(app.http_payloads[-1]["messages"])
            if draft.startswith("plain"):
                assert len(app.http_payloads[-1]["messages"]) > 256
        calls = _saved_calls(app)
        assert {key: calls[key] for key in saved} == saved


@pytest.mark.parametrize("between", ["uncaptured", "reply deleted", "turn deleted"])
async def test_a_long_chat_is_not_stuck_after_a_fork_skill(
    tmp_path, monkeypatch, between
):
    """The next captured message records, whatever came between."""
    async with _long_chat(tmp_path, monkeypatch) as app:
        await _send_captured(app, "$own-fork a")
        if between == "uncaptured":
            _one_time_capture(app, False)
            await app.controller.submit_draft("quiet", session_id=app.session.id)
            assert app.controller.run_state_for(app.session.id).status.value == (
                "completed"
            )
        else:
            app.store.delete_message(_last(app, "assistant").id)
            if between == "turn deleted":
                app.store.delete_message(_last(app, "user").id)
        await _send_captured(app, "plain two")
        await _send_captured(app, "plain three")


async def test_the_message_after_a_wholly_trimmed_skill_message_is_captured(
    tmp_path, monkeypatch
):
    """A first captured call trimmed down to its own user leaves the same evidence.

    The skill's text (about 24,000 tokens) and the last reply (8,000) do not fit
    the 32,000-token fallback window together, so the plain path drops every
    earlier message. The saved message is short, so the next request carries the
    whole chat (owner-approved for the lift on 2026-12-26).
    """
    from tldw_chatbook.Chat.console_context_policy import (
        ConsoleContextPolicyOverrides,
        ContextCompactionMode,
    )

    async with _long_chat(tmp_path, monkeypatch, first=None, tail=" older" * 8_000) as app:
        _use_lane(app, monkeypatch, False)
        app.store.set_session_context_policy_overrides(
            app.session.id,
            ConsoleContextPolicyOverrides(compaction_mode=ContextCompactionMode.OFF),
        )
        await app.controller._skills_service.local_service.create_skill(
            name="big",
            content="---\nname: big\ndescription: Big\n---\n" + "BIG_BODY " * 12_000,
        )
        _one_time_capture(app, True)
        await app.controller.submit_draft("$big", session_id=app.session.id)
        run = app.controller.run_state_for(app.session.id)
        assert (run.status.value, app.reservation_errors) == ("completed", []), run
        texts = [
            str(row["content"])
            for row in app.http_payloads[-1]["messages"]
            if row["role"] != "system"
        ]
        assert "BIG_BODY" in texts[0] and "user 0" not in str(texts)
        for draft in ("plain two", "plain three"):
            await _send_captured(app, draft)
            assert len(app.http_payloads[-1]["messages"]) > 256


@pytest.mark.parametrize("action", ["regenerate", "edit", "resend"])
@pytest.mark.parametrize("agent", [True, False], ids=["agent", "direct"])
async def test_the_message_after_a_first_captured_action_is_captured(
    tmp_path, monkeypatch, agent, action
):
    """A replay of a fork skill's message, as the chat's first captured call.

    The trace holds no earlier row to replace, so it is captured, and leaves the
    same rows as the send would (owner-approved for the lift on 2026-12-26). The
    direct lane records it under the action's own route.
    """
    from tldw_chatbook.Chat.console_turn_resend import resend_turn

    async with _long_chat(tmp_path, monkeypatch, first=None) as app:
        _use_lane(app, monkeypatch, agent)
        controller = app.controller
        _one_time_capture(app, False)
        await controller.submit_draft("$own-fork a", session_id=app.session.id)
        _one_time_capture(app, True)
        if action == "regenerate":
            await controller.regenerate_message(_last(app, "assistant").id)
        elif action == "edit":
            await controller.edit_and_resend_message(
                _last(app, "user").id, "$own-fork edited"
            )
        else:
            app.store.delete_message(_last(app, "assistant").id)
            await resend_turn(controller, _last(app, "user").id)
        run = controller.run_state_for(app.session.id)
        assert (run.status.value, app.reservation_errors) == ("completed", []), run
        assert len(app.http_payloads[-1]["messages"]) < 10
        for draft in ("plain two", "plain three"):
            await _send_captured(app, draft)
            assert len(app.http_payloads[-1]["messages"]) > 256


async def _fork_chat(app):
    """Fork the chat at its last reply, as the Fork dialog does, and open it."""
    from tldw_chatbook.Chat.console_project_instructions import (
        encode_project_context_json,
    )
    from tldw_chatbook.UI.Console_Modules.session import ConsoleSessionController

    await app.store.hydrate_session_library_policy(app.session.id)
    snapshot = app.store.stage_fork_snapshot(
        app.store.issue_fork_fence(_last(app, "assistant").id),
        title="Fork",
        fork_session_id=str(uuid4()),
        fork_conversation_id=str(uuid4()),
    )
    settings = snapshot.configuration
    assert app.store.persistence.fork_console_conversation_bundle(
        snapshot=snapshot,
        conversation_kwargs=ConsoleSessionController._fork_conversation_kwargs(
            snapshot
        ),
        policy_candidate=settings.library_policy,
        project_context_json=encode_project_context_json(
            settings.project_instruction_state
        ),
    )
    app.session = app.store.register_fork_snapshot(snapshot, activate=True)
    await app.store.hydrate_session_library_policy(app.session.id)


async def test_a_long_chat_forked_after_a_fork_skill_is_captured(
    tmp_path, monkeypatch
):
    """The new chat inherits the fork skill's rows from the source's trace."""
    async with _long_chat(tmp_path, monkeypatch) as app:
        await _send_captured(app, "$own-fork a")
        source, saved = app.session.persisted_conversation_id, _saved_calls(app)
        await _fork_chat(app)
        assert app.session.persisted_conversation_id != source
        for draft in ("plain two", "$own-fork b", "plain three"):
            await _send_captured(app, draft)
            if draft.startswith("plain"):
                assert len(app.http_payloads[-1]["messages"]) > 256
        calls = _saved_calls(app)
        assert {key: calls[key] for key in saved} == saved


async def test_the_lift_is_proven_again_at_dispatch(tmp_path, monkeypatch):
    """A long rewrite planned after a fork stops when binding cannot prove it."""
    from tldw_chatbook.Chat import console_trace_rewritten_tail as tails

    async with _long_chat(tmp_path, monkeypatch) as app:
        await _send_captured(app, "$own-fork a")
        answers = []

        def once(*args, **kwargs):
            answers.append(not answers)
            return answers[-1]

        with monkeypatch.context() as patch:
            patch.setattr(tails, "_follows_fork_turn", once)
            _one_time_capture(app, True)
            before = len(app.http_payloads)
            await app.controller.submit_draft("plain two", session_id=app.session.id)
        assert answers == [True, False]
        # Planned (no reservation error), then stopped by the dispatch binding.
        assert app.reservation_errors == []
        run = app.controller.run_state_for(app.session.id)
        assert run.status.value == "blocked", run
        assert len(app.http_payloads) == before


async def test_retry_on_the_card_keeps_the_declaration(tmp_path, monkeypatch):
    """The dispatch binding failed once; Retry plans the same frozen request."""
    from tldw_chatbook.Chat import console_trace_rewritten_tail as tails

    async with _project_console(tmp_path, monkeypatch) as app:
        await _use_own_fork_skill(app, tmp_path / "skills")
        await _send(app, "plain one")
        before = len(app.http_payloads)
        with monkeypatch.context() as patch:

            def busy(*_args, **_kwargs):
                raise ValueError("rewritten_tail_unavailable")

            patch.setattr(tails, "validate_rewritten_tail", busy)
            await app.controller.submit_draft("$own-fork a", session_id=app.session.id)
        assert len(app.http_payloads) == before
        paused = app.store.preparation_for_session(app.session.id)
        await app.controller.retry_library_preparation(paused.preparation_id)
        run = app.controller.run_state_for(app.session.id)
        assert run.status.value == "completed", (run, app.reservation_errors)
        assert len(app.http_payloads) == before + 1
        app.reservation_errors.clear()
        await _send(app, "plain two")


def test_the_recorded_call_is_found_through_indexes(tmp_path):
    """No scan: another chat's trace must not slow this one's planning."""
    from tldw_chatbook.Chat.console_trace_rewritten_tail import _ROW_TURN_SQL
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

    db = CharactersRAGDB(tmp_path / "plan.sqlite", "plan")
    try:
        connection = db.get_connection()
        assert not connection.execute(
            "SELECT 1 FROM sqlite_master WHERE name = 'sqlite_stat1'"
        ).fetchone()
        plan = [
            row[3]
            for row in connection.execute(
                "EXPLAIN QUERY PLAN " + _ROW_TURN_SQL, ("node",)
            )
        ]
    finally:
        db.close()
    assert plan and not [step for step in plan if step.startswith("SCAN")], plan
    assert "replacements_predecessor" in str(plan)


def test_a_removed_rows_call_is_looked_up_once(tmp_path):
    """The event that wrote the row is picked before its call is looked up.

    The other order looks up the call of every event in the segment for each
    row: most of a second a row in a chat of 2,000 messages.
    """
    from tldw_chatbook.Chat.console_trace_continuation import _REMOVED_ROWS_SQL
    from tldw_chatbook.Chat.console_trace_fallback_rewrite import _EARNED_ROWS_SQL
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

    db = CharactersRAGDB(tmp_path / "plan.sqlite", "plan")
    try:
        connection = db.get_connection()
        assert not connection.execute(
            "SELECT 1 FROM sqlite_master WHERE name = 'sqlite_stat1'"
        ).fetchone()
        for sql in (_REMOVED_ROWS_SQL, _EARNED_ROWS_SQL.format("?, ?")):
            plan = [
                row[3].split()[:2]
                for row in connection.execute(
                    "EXPLAIN QUERY PLAN " + sql, ("segment", 0, 9)
                )
            ]
            order = [table for step, table in plan if step == "SEARCH"]
            assert order == ["n", "r", "e", "c", "b"], plan
    finally:
        db.close()


async def test_only_a_message_may_record_a_long_chat_again(tmp_path, monkeypatch):
    """A Regenerate of an earlier message keeps the 256-row limit.

    The next message is captured all the same.
    """
    async with _long_chat(tmp_path, monkeypatch) as app:
        reply = _last(app, "assistant").id
        await _send_captured(app, "$own-fork a")
        _one_time_capture(app, True)
        before = len(app.http_payloads)
        await app.controller.regenerate_message(reply)
        assert app.reservation_errors == ["unsupported_surface_change"]
        assert len(app.http_payloads) == before
        app.reservation_errors.clear()
        await _send_captured(app, "plain two")


async def test_a_fork_skill_is_captured_in_a_compacted_chat(tmp_path, monkeypatch):
    """The compacted turns' memory is left out with the rest of the history."""
    async with _console(tmp_path, monkeypatch, hosted=True) as app:
        await _use_own_fork_skill(app, tmp_path / "skills")
        for number in range(5):
            await _send(app, f"plain {number}: " + "older words " * 400)
        compacted, copy = await app.controller.compact_context_now(app.session.id)
        assert compacted, copy
        for draft in ("$own-fork a", "plain after", "$own-fork b", "plain last"):
            await _send(app, draft)


@pytest.mark.parametrize(
    "change",
    [
        "undeclared", "earlier attempt", "another turn", "one history row",
        "a saved reply", "a tool row", "not a fork",
    ],
)  # fmt: skip
async def test_a_request_that_lost_its_history_is_still_refused(
    tmp_path, monkeypatch, change
):
    """Only the fork step's own declaration of this very turn is accepted."""
    async with _project_console(tmp_path, monkeypatch) as app:
        await _use_own_fork_skill(app, tmp_path / "skills")
        controller = app.controller
        await _send(app, "plain one")
        original = controller._substitute_skills

        async def substitute(messages, *args, **kwargs):
            if change == "not a fork":
                return [messages[-1]], None, (), (), ""
            rows, *rest = await original(messages, *args, **kwargs)
            turns = controller._fork_skill_turns
            ((session, turn),) = turns.items()
            extra = {
                "one history row": messages[-3],
                "a saved reply": messages[-2],
                "a tool row": {"role": "user", "content": "[tool result] 42"},
            }
            if change == "undeclared":
                turns.clear()
            elif change == "earlier attempt":
                turns[session] = replace(turn, attempt_id=str(uuid4()))
            elif change == "another turn":
                turns[session] = replace(
                    turn, user_message_id=_user(app, "plain one").id
                )
            else:
                rows = [*rows[:-1], extra[change], rows[-1]]
            return rows, *rest

        with monkeypatch.context() as patch:
            patch.setattr(controller, "_substitute_skills", substitute)
            await _assert_refused(
                app, "plain two" if change == "not a fork" else "$own-fork a"
            )


async def test_a_fork_skill_under_a_prompt_mixin_is_still_refused(
    tmp_path, monkeypatch
):
    """With an AGENTS.md; the mix-in is another transform (TASK-49610)."""
    async with _console(tmp_path, monkeypatch, mixins=True) as app:
        await _use_own_fork_skill(app, tmp_path / "skills")
        await _send(app, "plain one")
        await _assert_refused(app, "$own-fork a")


@pytest.mark.parametrize("action", ["regenerate", "edit", "resend"])
async def test_replaying_a_fork_skills_message_is_still_refused(
    tmp_path, monkeypatch, action
):
    """The rule covers a send's first call; TASK-49610 keeps the replays."""
    from tldw_chatbook.Chat.console_turn_resend import resend_turn

    async with _project_console(tmp_path, monkeypatch) as app:
        await _use_own_fork_skill(app, tmp_path / "skills")
        controller = app.controller
        for draft in ("plain one", "$own-fork a"):
            await _send(app, draft)
        before = len(app.http_payloads)
        if action == "regenerate":
            await controller.regenerate_message(_last(app, "assistant").id)
        elif action == "edit":
            await controller.edit_and_resend_message(
                _last(app, "user").id, "$own-fork edited"
            )
        else:
            app.store.delete_message(_last(app, "assistant").id)
            await resend_turn(controller, _last(app, "user").id)
        assert app.reservation_errors, controller.run_state
        assert len(app.http_payloads) == before


@pytest.mark.parametrize("agent", [True, False], ids=["agent", "direct"])
@pytest.mark.parametrize("source_name", ["NOTES.md", "AGENTS.md"])
@pytest.mark.parametrize("captured", [True, False], ids=["captured", "first captured"])
async def test_retrying_a_failed_fork_skill_message_is_still_refused(
    tmp_path, monkeypatch, source_name, agent, captured
):
    """Retry is a replay too (TASK-49610).

    Also when no message before the fork skill's was captured: its own failed
    call is what the Retry would have to replace.
    """
    import httpx

    down = []

    def answer(request):
        if down:
            return httpx.Response(400, json={"error": {"message": "fixture"}})
        reply = {"role": "assistant", "content": "First"}
        if not json.loads(request.content).get("stream"):
            return httpx.Response(
                200, json={"choices": [{"message": reply, "finish_reason": "stop"}]}
            )
        chunk = json.dumps({"choices": [{"delta": reply}]})
        return httpx.Response(
            200,
            text=f"data: {chunk}\n\ndata: [DONE]\n\n",
            headers={"content-type": "text/event-stream"},
        )

    async with _project_console(
        tmp_path, monkeypatch, source_name=source_name, first_failure=answer, failures=99
    ) as app:
        _use_lane(app, monkeypatch, agent)
        await _use_own_fork_skill(app, tmp_path / "skills")
        for draft, status in (("plain one", "completed"), ("$own-fork a", "failed")):
            if status == "failed":
                down.append(1)
            _one_time_capture(app, captured or status == "failed")
            await app.controller.submit_draft(draft, session_id=app.session.id)
            run = app.controller.run_state_for(app.session.id)
            assert run.status.value == status, run
        assert app.reservation_errors == []
        before = len(app.attempts)
        down.clear()
        _one_time_capture(app, True)
        await app.controller.retry_message(_last(app, "assistant").id)
        run = app.controller.run_state_for(app.session.id)
        assert run.status.value == "blocked", run
        assert app.reservation_errors == ["unsupported_surface_change"]
        assert len(app.attempts) == before


# --- The proof on its own ----------------------------------------------------


def _policy():
    return FrozenTracePolicy(str(uuid4()), "credentials-v1", False, None)


class _ForkTurn(_Branch):
    """A chat of one answered message, and a fork skill's turn after it."""

    def __init__(self):
        from tldw_chatbook.Chat.console_trace_provenance import ForkSkillTurn

        super().__init__()
        self.q1 = self.message(None)
        self.a1 = self.message(self.q1)
        self.user = self.message(self.a1)
        self.policy = _policy()
        self.row = self.transformed(self.user)
        self.context = ProviderArtifactTraceProvenance(
            TraceProvenanceSource.PROJECT_INSTRUCTION, self.policy
        )
        self.incoming = [self.row, self.context]
        self.retained = [_system_row()]
        self.fork = ForkSkillTurn(str(uuid4()), self.user)
        self.turn = self.user
        self.values = [
            {"role": "user", "content": "FORK_BODY"},
            {
                "role": "user",
                "content": "guidance",
                "_chatbook_ephemeral_origin": "project_instructions",
            },
        ]
        self.kept = ({"role": "system", "content": "system"},)
        self.call = SimpleNamespace(policy_id=self.policy.policy_id)
        self.route = "agent_first"

    def transformed(self, message, kind=TraceTransformKind.CURRENT_TURN_TEXT):
        source = (
            TraceProvenanceSource.PROMPT_MIXINS
            if kind is TraceTransformKind.PROMPT_MIXINS
            else TraceProvenanceSource.ACTIVE_REQUEST
        )
        return DerivedTraceProvenance(
            kind,
            inputs=(self.saved(message),),
            artifact=ProviderArtifactTraceProvenance(source, self.policy),
        )

    def get_call(self, _cursor, _call_id):
        return self.call

    def plan(self):
        from tldw_chatbook.Chat.console_trace_rewritten_tail import (
            build_fork_turn_witness,
        )

        return build_fork_turn_witness(
            self.db.cursor(),
            self,
            owner_id=OWNER,
            retained=tuple(self.retained),
            incoming=tuple(self.incoming),
            fork=self.fork,
            current_turn_id=self.turn,
            policy_id=self.policy.policy_id,
        )

    def bind(self, witness):
        from tldw_chatbook.Chat.console_trace_rewritten_tail import (
            validate_rewritten_tail,
        )

        validate_rewritten_tail(
            self.db.cursor(),
            self,
            owner_id=OWNER,
            witness=witness,
            descriptors=tuple(self.incoming),
            current_turn_id=self.turn,
            reserved_call_id=str(uuid4()),
            route_identity=self.route,
            values=tuple(self.values),
            kept_values=self.kept,
        )


@pytest.fixture
def turn():
    case = _ForkTurn()
    yield case
    case.db.close()


def _break(turn, change):
    """Break one part of the proof."""
    other = _policy()
    if change == "no context row":
        turn.incoming.pop()
        turn.values.pop()
    elif change == "a history row":
        turn.incoming.insert(0, turn.saved(turn.a1))
        turn.values.insert(0, {"role": "assistant", "content": "a1"})
    elif change == "a kept history row":
        turn.retained.append(turn.saved(turn.q1))
        turn.kept = (*turn.kept, {"role": "user", "content": "q1"})
    elif change in {"a tool row", "an instruction"}:
        source = (
            TraceProvenanceSource.TOOL_RESULT
            if change == "a tool row"
            else TraceProvenanceSource.ACTIVE_REQUEST
        )
        turn.incoming[1] = ProviderArtifactTraceProvenance(source, turn.policy)
        turn.values[1] = {"role": "user", "content": "text"}
    elif change == "an untransformed user row":
        turn.incoming[0] = turn.saved(turn.user)
    elif change == "a mix-in transform":
        turn.incoming[0] = turn.transformed(turn.user, TraceTransformKind.PROMPT_MIXINS)
    elif change == "another user's row":
        turn.incoming[0] = turn.transformed(turn.q1)
    elif change == "another turn's declaration":
        turn.fork = replace(turn.fork, user_message_id=turn.q1)
    elif change == "another turn's call":
        turn.turn = turn.q1
    elif change == "another policy's context":
        turn.incoming[1] = replace(turn.context, policy=other)
    elif change == "a deleted user":
        turn.db.execute("UPDATE messages SET deleted = 1 WHERE id = ?", (turn.user,))
    elif change == "another conversation's user":
        turn.revisions[turn.user].source_conversation_id = str(uuid4())
        turn.db.execute(
            "UPDATE messages SET conversation_id = ? WHERE id = ?",
            (str(uuid4()), turn.user),
        )
    elif change == "another route":
        turn.route = "tool_loop"
    elif change == "another policy's call":
        turn.call.policy_id = other.policy_id
    elif change == "a wrong marker":
        turn.values[1]["_chatbook_ephemeral_origin"] = "run_hook_context"
    elif change == "no call":
        turn.call = None


def test_a_declared_forks_turn_is_proven_and_bound(turn):
    witness = turn.plan()
    assert witness.fork == turn.fork
    assert witness.history == () and witness.anchor_message_id is None
    turn.bind(witness)
    # What it no longer proves: the user row hangs off a reply the request lacks.
    turn.db.execute("UPDATE messages SET deleted = 1 WHERE id = ?", (turn.a1,))
    turn.bind(turn.plan())


_PLANNED = [
    "no context row", "a history row", "a kept history row", "a tool row",
    "an instruction", "an untransformed user row", "a mix-in transform",
    "another user's row", "another turn's declaration", "another turn's call",
    "another policy's context", "a deleted user", "another conversation's user",
]  # fmt: skip


@pytest.mark.parametrize("change", _PLANNED)
def test_planning_refuses_any_other_shape(turn, change):
    _break(turn, change)
    assert turn.plan() is None


@pytest.mark.parametrize(
    "change",
    [
        *(item for item in _PLANNED if item != "another turn's declaration"),
        "another route", "another policy's call", "a wrong marker", "no call",
    ],
)  # fmt: skip
def test_binding_checks_every_part_again(turn, change):
    witness = turn.plan()
    _break(turn, change)
    with pytest.raises(ValueError, match="^rewritten_tail_unavailable$"):
        turn.bind(witness)


def test_binding_refuses_a_witness_declared_for_another_turn(turn):
    witness = turn.plan()
    forged = replace(witness, fork=replace(turn.fork, user_message_id=turn.q1))
    with pytest.raises(ValueError, match="^rewritten_tail_unavailable$"):
        turn.bind(forged)


def test_a_witness_cannot_mix_a_fork_with_any_history_proof(turn):
    witness = turn.plan()
    for field in (
        {"history": (turn.saved(turn.a1),)},
        {"anchor_message_id": turn.a1},
        {"anchor_message_id": turn.a1, "memory_anchor": True},
        {"after_call_id": str(uuid4())},
        {"project_context_count": 0},
        {"fork": "own-fork"},
    ):
        with pytest.raises(ValueError, match="^rewritten_tail_shape$"):
            replace(witness, **field)


def test_only_a_sends_first_call_can_carry_the_declaration(turn):
    route = request_route_provenance(ConsoleRequestRoute.FRESH)
    assert replace(route, fork=turn.fork).fork is turn.fork
    actor = {"actor_id": str(uuid4()), "chain_id": str(uuid4())}
    for other in (
        request_route_provenance(ConsoleRequestRoute.REGENERATE),
        request_route_provenance(ConsoleRequestRoute.EDIT),
        request_route_provenance(ConsoleRequestRoute.TOOL_LOOP, **actor),
        request_route_provenance(
            ConsoleRequestRoute.AGENT_FIRST,
            action=ConsoleRequestRoute.REGENERATE,
            **actor,
        ),
        request_route_provenance(
            ConsoleRequestRoute.AGENT_FIRST, parent_revision_id=str(uuid4()), **actor
        ),
    ):
        with pytest.raises(TraceProvenanceAlignmentError):
            replace(other, fork=turn.fork)
    with pytest.raises(TraceProvenanceAlignmentError):
        replace(route, fork=turn.user)


# --- The message after a fork, in a chat over 256 rows -------------------------


class _AfterFork(_Branch):
    """300 saved messages, a fork skill's captured turn, and the next message."""

    SEGMENT, CALL, SEQUENCE = "segment", "call", 40

    def __init__(self):
        super().__init__()
        self.db.executescript(
            """
            CREATE TABLE console_trace_surface_nodes(
                node_id TEXT, predecessor_node_id TEXT, segment_id TEXT,
                sequence INTEGER, reference_kind TEXT, component_kind TEXT);
            CREATE TABLE console_trace_surface_replacements(
                replacement_id TEXT, replacement_node_id TEXT, segment_id TEXT,
                predecessor_head_id TEXT);
            CREATE TABLE console_trace_events(
                segment_id TEXT, sequence INTEGER, event_type TEXT, call_id TEXT,
                surface_node_id TEXT, surface_replacement_id TEXT);
            CREATE TABLE console_trace_calls(
                call_id TEXT, turn_id TEXT, route_identity TEXT,
                call_sequence INTEGER, surface_node_id TEXT);
            """
        )
        self.path = [self.message(None)]
        while len(self.path) < 300:
            self.path.append(self.message(self.path[-1]))
        self.fork = self.message(self.path[-1])
        self.reply = self.message(self.fork)
        self.user = self.message(self.reply)
        self.db.execute("UPDATE messages SET role = 'user'")
        self.db.executemany(
            "INSERT INTO console_trace_surface_nodes VALUES (?, ?, ?, ?, ?, ?)",
            [
                ("row", "old", self.SEGMENT, self.SEQUENCE, "artifact", "active_request"),
                ("context", "row", self.SEGMENT, self.SEQUENCE + 1, "artifact",
                 "project_instruction"),
                # A later call's row says nothing about the fork's own.
                ("tool", "context", self.SEGMENT, self.SEQUENCE + 2, "artifact",
                 "tool_result"),
            ],
        )  # fmt: skip
        self.db.execute(
            "INSERT INTO console_trace_surface_replacements "
            "VALUES ('put', 'row', ?, 'old')",
            (self.SEGMENT,),
        )
        # The events have their own numbers, larger than the row's.
        self.db.executemany(
            "INSERT INTO console_trace_events VALUES (?, ?, ?, ?, ?, ?)",
            [
                (self.SEGMENT, 30, "call_boundary", "older", None, None),
                (self.SEGMENT, 95, "call_boundary", self.CALL, None, None),
                (self.SEGMENT, 97, "surface_replace", None, None, "put"),
                (self.SEGMENT, 120, "call_boundary", "later", None, None),
            ],
        )
        self.db.executemany(
            "INSERT INTO console_trace_calls VALUES (?, ?, 'agent_first', 0, 'context')",
            [("older", self.path[0]), (self.CALL, self.fork), ("later", self.path[0])],
        )
        self.retained = [_system_row()]
        self.rows = [*self.path, self.fork, self.reply, self.user]
        self.options = {}

    def read_lineage_surface_nodes(
        self, cursor, *, segment_id, start_sequence, end_sequence
    ):
        rows = cursor.execute(
            "SELECT node_id, segment_id FROM console_trace_surface_nodes "
            "WHERE sequence BETWEEN ? AND ?",
            (start_sequence, end_sequence),
        )
        return [SimpleNamespace(node_id=row[0], segment_id=row[1]) for row in rows]

    def plan(self):
        from tldw_chatbook.Chat.console_trace_rewritten_tail import (
            build_rewritten_tail_witness,
        )

        return build_rewritten_tail_witness(
            self.db.cursor(),
            self,
            owner_id=OWNER,
            retained=tuple(self.retained),
            incoming=tuple(map(self.saved, self.rows)),
            current_turn_id=self.user,
            segment_id=self.SEGMENT,
            removed_start=self.SEQUENCE,
            **self.options,
        )


@pytest.fixture
def after_fork():
    case = _AfterFork()
    yield case
    case.db.close()


def test_the_message_after_a_fork_may_carry_a_long_chat(after_fork):
    witness = after_fork.plan()
    assert witness.after_fork and witness.descriptor_count == 303
    with pytest.raises(ValueError, match="^rewritten_tail_shape$"):
        replace(witness, after_fork=False)
    # A deleted fork turn is not in the request; it is still the recorded call.
    after_fork.db.execute(
        "UPDATE messages SET deleted = 1 WHERE id IN (?, ?)",
        (after_fork.fork, after_fork.reply),
    )
    after_fork.db.execute(
        "UPDATE messages SET parent_message_id = ? WHERE id = ?",
        (after_fork.path[-1], after_fork.user),
    )
    after_fork.rows = [*after_fork.path, after_fork.user]
    assert after_fork.plan().after_fork


def test_the_forks_row_may_be_an_append(after_fork):
    after_fork.db.execute(
        "UPDATE console_trace_events SET event_type = 'surface_append', "
        "surface_node_id = 'row', surface_replacement_id = NULL WHERE sequence = 97"
    )
    assert after_fork.plan().after_fork


@pytest.mark.parametrize("route", ["fresh", "edit", "regenerate", "continue", "retry"])
def test_any_first_call_without_its_history_lifts_the_limit(after_fork, route):
    after_fork.db.execute("UPDATE console_trace_calls SET route_identity = ?", (route,))
    assert after_fork.plan().after_fork


@pytest.mark.parametrize("inherited", [True, False])
def test_only_an_inherited_row_may_be_another_chats(after_fork, inherited):
    """A forked chat reads the source chat's row, message and history."""
    case = after_fork
    first = case.message(None, "source")
    turn = case.message(first, "source")
    case.db.execute("UPDATE messages SET role = 'user'")
    case.db.execute("UPDATE console_trace_calls SET turn_id = ?", (turn,))
    if inherited:
        for table in ("surface_nodes", "surface_replacements", "events"):
            case.db.execute(f"UPDATE console_trace_{table} SET segment_id = 'parent'")
    witness = case.plan()
    assert (witness is not None and witness.after_fork) is inherited


def test_a_history_may_hold_more_ids_than_sqlite_binds():
    from tldw_chatbook.Chat.console_trace_rewritten_tail import history_parents

    case = _Branch()
    try:
        path = [case.message(None)]
        while len(path) < 33_000:
            path.append(case.message(path[-1]))
        parents = history_parents(case.db.cursor(), CONVERSATION, path)
    finally:
        case.db.close()
    assert parents == dict(zip(path, [None, *path], strict=False))


def test_a_short_rewrite_does_not_use_the_lift(after_fork):
    after_fork.db.execute(
        "UPDATE messages SET parent_message_id = NULL WHERE id = ?",
        (after_fork.path[200],),
    )
    after_fork.rows = after_fork.rows[200:]
    assert after_fork.plan().after_fork is False


@pytest.mark.parametrize(
    ("change", "values"),
    [
        (
            "UPDATE console_trace_surface_nodes SET reference_kind = 'revision' "
            "WHERE node_id = 'row'",
            "",
        ),
        (
            "UPDATE console_trace_surface_nodes SET component_kind = 'prompt_mixins' "
            "WHERE node_id = 'row'",
            "",
        ),
        ("UPDATE console_trace_surface_nodes SET sequence = sequence + 1", ""),
        ("UPDATE console_trace_calls SET surface_node_id = NULL", ""),
        ("UPDATE console_trace_calls SET route_identity = 'tool_loop'", ""),
        ("UPDATE console_trace_calls SET call_sequence = 1", ""),
        # The call wrote more than its own user and context: the row is an old
        # message, whose image a model without vision left out.
        (
            "UPDATE console_trace_surface_nodes SET reference_kind = 'revision' "
            "WHERE node_id = 'context'",
            "",
        ),
        (
            "UPDATE console_trace_surface_nodes SET component_kind = 'active_request' "
            "WHERE node_id = 'context'",
            "",
        ),
        ("UPDATE console_trace_calls SET surface_node_id = 'tool'", ""),
        # The recorded turn starts the chat, or follows only a hook's row.
        ("UPDATE console_trace_calls SET turn_id = ?", "first"),
        ("UPDATE messages SET role = 'system' WHERE id = ?", "first of two"),
        # It left out only what a conversation memory stood for.
        ("INSERT INTO console_conversation_memories VALUES ('m', ?, ?, 0)", "memory"),
        ("INSERT INTO console_conversation_memories VALUES ('m', ?, ?, 0)", "reply"),
        ("UPDATE messages SET conversation_id = 'other' WHERE id = ?", "fork"),
    ],
)
def test_no_other_recorded_call_lifts_the_limit(after_fork, change, values):
    case = after_fork
    if values == "first of two":
        case.db.execute("UPDATE console_trace_calls SET turn_id = ?", (case.path[1],))
    if values == "fork":
        # Out of the request too, so only the recorded turn is another chat's.
        case.db.execute(
            "UPDATE messages SET parent_message_id = ? WHERE id = ?",
            (case.path[-1], case.user),
        )
        case.rows = [*case.path, case.user]
    if values == "reply":
        # The memory ends at a reply; the user message above it is covered too.
        case.db.execute(
            "UPDATE messages SET role = 'assistant' WHERE id = ?", (case.path[-1],)
        )
    case.db.execute(
        change,
        {
            "": (),
            "first": (case.path[0],),
            "first of two": (case.path[0],),
            "memory": (CONVERSATION, case.path[-1]),
            "reply": (CONVERSATION, case.path[-1]),
            "fork": (case.fork,),
        }[values],
    )
    assert case.plan() is None


@pytest.mark.parametrize("change", ["role = 'assistant'", "deleted = 1"])
def test_a_greeting_or_a_deleted_message_is_no_history(after_fork, change):
    """A greeting goes out in the system row, so nothing was left out after it."""
    case = after_fork
    first, second = case.path[:2]
    case.db.execute(f"UPDATE messages SET {change} WHERE id = ?", (first,))
    # The request that follows starts after a memory, below the changed message.
    case.db.execute(
        "INSERT INTO console_conversation_memories VALUES ('m', ?, ?, 1)",
        (CONVERSATION, case.path[9]),
    )
    case.rows = case.rows[10:]
    assert case.plan().after_fork
    case.db.execute("UPDATE console_trace_calls SET turn_id = ?", (second,))
    assert case.plan() is None


def test_a_request_to_an_agent_is_no_history(after_fork):
    """Main never sees one, so a turn below it left nothing out (TASK-41282)."""
    case = after_fork
    first, second = case.path[:2]
    case.db.execute("UPDATE console_trace_calls SET turn_id = ?", (second,))
    case.rows = case.rows[1:]
    case.db.execute(
        "UPDATE messages SET metadata_json = ? WHERE id = ?",
        ('{"origin": "queued_delegation"}', first),
    )
    assert case.plan() is None
    # The history above such a request still counts.
    case.db.execute("UPDATE messages SET metadata_json = NULL")
    case.db.execute(
        "UPDATE messages SET metadata_json = ? WHERE id = ?",
        ('{"origin": "queued_delegation"}', case.path[-1]),
    )
    case.db.execute("UPDATE console_trace_calls SET turn_id = ?", (case.fork,))
    case.rows = [row for row in (first, *case.rows) if row != case.path[-1]]
    assert case.plan().after_fork


def test_an_action_or_a_kept_message_row_keeps_the_limit(after_fork):
    case = after_fork
    case.options = {"user_index": len(case.rows) - 1}
    assert case.plan() is None
    case.options = {}
    case.retained.append(case.saved(case.path[0]))
    case.rows = case.rows[1:]
    assert case.plan() is None


def test_a_lifted_witness_cannot_carry_another_proof(after_fork, turn):
    witness = after_fork.plan()
    for field in (
        {"after_call_id": str(uuid4())},
        {"kept_image_ids": (str(uuid4()),), "kept_anchor_id": str(uuid4())},
        {"after_fork": 1},
    ):
        with pytest.raises(ValueError, match="^rewritten_tail_shape$"):
            replace(witness, **field)
    with pytest.raises(ValueError, match="^rewritten_tail_shape$"):
        replace(turn.plan(), after_fork=True)
