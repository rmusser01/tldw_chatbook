"""A request sent to a named agent is the user's text, but never a Main turn."""

import json
from types import SimpleNamespace

import pytest

from Tests.Chat.test_console_queued_agent_entry import (  # noqa: F401
    _finish,
    rig,
)
from tldw_chatbook.Chat.console_action_capture import turn_user_id
from tldw_chatbook.Chat.console_chat_controller import (
    ConsoleNoteDraft,
    ConsoleSubmitResult,
)
from tldw_chatbook.Chat.console_chat_fork import (
    encode_console_fork_message_metadata,
    parse_console_fork_message_metadata,
)
from tldw_chatbook.Chat.console_chat_models import (
    ConsoleChatMessage,
    ConsoleMessageRole,
)
from tldw_chatbook.Chat.console_context_compaction import (
    DurableMessageSnapshot,
    complete_durable_units,
)
from tldw_chatbook.Chat.console_message_actions import (
    ConsoleMessageActionService,
    resend_target_id,
    turn_user,
)
from tldw_chatbook.Chat.console_session_settings import ConsoleSessionSettings
from tldw_chatbook.Chat.console_turn_resend import resend_turn
from tldw_chatbook.Chat.message_metadata import (
    DELEGATED_REQUEST_COPY,
    MessageMetadata,
    is_delegated_message,
    is_delegated_message_json,
    is_user_turn,
)

pytestmark = [
    pytest.mark.bootstrap_profile,
    pytest.mark.usefixtures("shut_down_console_controllers"),
]

USER, ASSISTANT = ConsoleMessageRole.USER, ConsoleMessageRole.ASSISTANT
TASK = "review the parser in secret"
both = pytest.mark.parametrize("rig", ["saved", "temporary"], indirect=True)


def _add(rig, role, text, **over):  # noqa: F811
    saved = rig.session.persisted_conversation_id is not None
    return rig.store.append_message(
        rig.session.id, role=role, content=text, persist=saved, **over
    )


def _delegated(rig, text=TASK, linked=True):  # noqa: F811
    return _add(
        rig, USER, text,
        metadata=MessageMetadata(
            origin="queued_delegation",
            delegated_run_id="run-1" if linked else None,
            delegated_agent="bug-hunter",
        ),
    )


def _state(rig):  # noqa: F811
    return [
        (row.id, row.role, row.status, row.content, row.metadata)
        for row in rig.store.all_messages_for_session(rig.session.id)
    ], rig.store.active_leaf(rig.session.id)


# --- what the main model reads -------------------------------------------


@both
@pytest.mark.asyncio
async def test_a_later_prompt_leaves_the_request_out(rig):  # noqa: F811
    _add(rig, ASSISTANT, "an earlier answer")
    _delegated(rig)
    estimate = rig.controller.provider_messages_for_next_send_estimate(rig.session.id)
    assert TASK not in str(estimate.rows)
    rig.gateway.release_main.set()
    result = await rig.controller.submit_draft("what next?")
    await _finish()
    assert result.accepted, result
    [request] = rig.gateway.main_requests
    said = [row["content"] for row in request if row["role"] != "system"]
    assert TASK not in str(request)
    assert "an earlier answer" in str(said) and "what next?" in str(said[-1])


@both
@pytest.mark.asyncio
async def test_continue_from_before_the_request_leaves_it_out(rig):  # noqa: F811
    first = rig.store.messages_for_session(rig.session.id)[0]
    answer = _add(rig, ASSISTANT, "an earlier answer")
    _delegated(rig)
    later = _add(rig, ASSISTANT, "the agent found two bugs")
    # The reply lands after the request, but the turn is still the asker's.
    assert turn_user_id(rig.controller, rig.session.id, later.id) == first.id
    rig.gateway.release_main.set()
    for target in (answer, later):
        rig.gateway.main_requests.clear()
        result = await rig.controller.continue_from_message(target.id)
        await _finish()
        assert result.accepted, result
        assert TASK not in str(rig.gateway.main_requests)
        assert len(rig.gateway.main_requests) == 1


@both
def test_text_folded_into_the_system_row_matches_what_is_left_out(rig):  # noqa: F811
    """No user turn yet: a strict provider still needs a user-first list."""
    session = rig.store.create_session(title="Only an agent", ephemeral=True)
    rows = [
        ConsoleChatMessage(
            role=USER, content=TASK,
            metadata=MessageMetadata(origin="queued_delegation"),
        ),
        ConsoleChatMessage(role=ASSISTANT, content="two bugs found"),
    ]
    assert rig.controller._seeded_greeting_text(session.id, rows) == "two bugs found"
    assert (
        rig.controller._lightweight_provider_message_rows(rows, skip_failed=True)
        == []
    )


def test_compaction_steps_over_the_request():
    """It is not summarized, and it does not end what can be summarized."""

    def row(name, role, **over):
        return DurableMessageSnapshot(name, 1, role, name, **over)

    q1, a1, q2, a2 = (
        row("q1", "user"), row("a1", "assistant"),
        row("q2", "user"), row("a2", "assistant"),
    )
    asked = row("d", "user", provider_visible=False, delegated=True)
    units = complete_durable_units((q1, a1, asked, q2, a2))
    assert [unit.messages for unit in units] == [(q1, a1), (q2, a2)]
    assert complete_durable_units((asked, q1, a1))[0].messages == (q1, a1)
    # A failed turn still ends the run, and stored digests do not change.
    failed = row("f", "user", provider_visible=False)
    assert len(complete_durable_units((q1, a1, failed, q2, a2))) == 1
    assert "delegated" not in q1.digest_payload()


def test_the_saved_lineage_keeps_the_request_but_marks_it(rig):  # noqa: F811
    _add(rig, ASSISTANT, "an earlier answer")
    request = _delegated(rig)
    rows = rig.controller._durable_context_snapshots(rig.session.id)
    assert rows[-1].message_id == request.persisted_message_id
    assert [row.delegated for row in rows] == [False, False, True]
    assert not rows[-1].provider_visible


@pytest.mark.asyncio
async def test_notes_show_the_request_but_summaries_do_not(rig, monkeypatch):  # noqa: F811
    _add(rig, ASSISTANT, "an earlier answer")
    request = _delegated(rig)
    note = rig.controller.build_transcript_note(request.id)
    assert isinstance(note, ConsoleNoteDraft) and TASK in note.content

    sent = []

    async def summarize(*, messages, **_kwargs):
        sent.append(messages)
        return "a summary"

    monkeypatch.setattr(
        rig.controller, "_compaction_service",
        SimpleNamespace(summarize_span_to_text=summarize),
    )
    span = rig.controller._note_span_messages(rig.session.id, request.id)
    assert request.id in [row.id for row in span]
    result = await rig.controller.summarize_span_as_note(request.id)
    assert sent, result
    assert TASK not in str(sent) and "an earlier answer" in str(sent)


@pytest.mark.asyncio
async def test_suggesting_the_users_reply_leaves_the_request_out(
    rig,  # noqa: F811
):
    _add(rig, ASSISTANT, "an earlier answer")
    _delegated(rig)
    rig.gateway.release_main.set()
    await rig.controller.impersonate_user_reply(rig.session.id)
    requests = rig.gateway.main_requests
    assert requests and TASK not in str(requests)
    assert "an earlier answer" in str(requests)


def test_a_voice_reconnect_leaves_the_request_out(rig):  # noqa: F811
    from tldw_chatbook.UI.Console_Modules.realtime import (
        ConsoleRealtimeController as owner,
    )

    _add(rig, ASSISTANT, "an earlier answer")
    _delegated(rig)
    host = SimpleNamespace(
        _chat_store_accessor=lambda: rig.store,
        _console_realtime_seed_text=owner._console_realtime_seed_text,
    )
    seeded = owner._console_realtime_seed_items(host, rig.session.id)
    assert seeded == [
        ("user", "an earlier question"), ("assistant", "an earlier answer")
    ]


def test_a_response_rule_judges_the_users_own_request(rig):  # noqa: F811
    first = rig.store.messages_for_session(rig.session.id)[0]
    _delegated(rig)
    reply = _add(rig, ASSISTANT, "done")
    from tldw_chatbook.Chat.response_rules.evidence import capture_rule_input

    source = SimpleNamespace(
        session_id=rig.session.id,
        conversation_id=rig.session.persisted_conversation_id,
        message_id=reply.persisted_message_id,
        branch_id=reply.persisted_message_id,
        message_version=rig.store.response_rule_source_version(reply.id),
    )
    captured = capture_rule_input(rig.store, source)
    assert captured.request_text == first.content


def test_a_failed_compaction_still_knows_the_last_prompt():
    from Tests.Chat.test_console_compaction_failure import _lineage_fence

    def row(name, role, **over):
        return DurableMessageSnapshot(name, 1, role, name, **over)

    q1, a1, q2 = row("q1", "user"), row("a1", "assistant"), row("q2", "user")
    asked = row("d", "user", provider_visible=False, delegated=True)
    assert _lineage_fence((q1, a1, asked), active_request=False).request == ()
    assert _lineage_fence((q1, a1, q2, asked)).request == (q2, asked)


@pytest.mark.asyncio
@pytest.mark.parametrize("asked", [False, True])
async def test_the_pause_after_a_failed_compaction_survives_a_request(asked):
    from Tests.Chat import test_console_compaction_failure as failure

    gateway = failure._Gateway(text="")
    service = failure.ConsoleCompactionService(failure._Repository(), gateway)
    inputs = failure._transaction_inputs()
    prefix = inputs[2]
    request = DurableMessageSnapshot(
        "d", 1, "user", "agent task", provider_visible=False, delegated=True
    )
    await failure._compact(
        service,
        inputs,
        failure._lineage_fence(prefix + (request,) * asked, active_request=False),
        honor=False,
    )
    assert gateway.calls == 1
    resumed = prefix + (failure._reply("a-continue", "pending"),)
    result = await failure._compact(service, inputs, failure._lineage_fence(resumed))
    assert result.suppressed and gateway.calls == 1


def test_an_image_prompt_made_from_the_chat_leaves_the_request_out(rig):  # noqa: F811
    from tldw_chatbook.UI.Console_Modules.image import ConsoleImageController

    _add(rig, ASSISTANT, "an earlier answer")
    _delegated(rig)
    pairs = ConsoleImageController._console_generate_image_conversation_pairs(
        None, rig.store, rig.session.id
    )
    assert pairs == [
        ("user", "an earlier question"), ("assistant", "an earlier answer")
    ]


@pytest.mark.asyncio
async def test_a_reply_after_the_request_is_filed_under_the_users_prompt(rig):  # noqa: F811
    first = rig.store.messages_for_session(rig.session.id)[0]
    answer = _add(rig, ASSISTANT, "an earlier answer")
    asked = _delegated(rig)
    rig.gateway.release_main.set()
    assert (await rig.controller.continue_from_message(answer.id)).accepted
    await _finish()
    reply = rig.store.messages_for_session(rig.session.id)[-1]
    assert reply.role is ASSISTANT and reply.id != answer.id
    assert asked.turn_id == asked.persisted_message_id
    assert reply.turn_id == first.persisted_message_id
    assert rig.store.current_library_activity_turn_id(rig.session.id) == first.id
    assert rig.store._preceding_user_text(reply.id) == first.content


def test_a_chat_holding_only_a_request_still_has_a_turn_opener(rig):  # noqa: F811
    session = rig.store.create_session(title="agents only")
    asked = rig.store.append_message(
        session.id, role=USER, content=TASK,
        metadata=MessageMetadata(origin="queued_delegation"),
    )
    reply = rig.store.append_message(session.id, role=ASSISTANT, content="reported")
    assert rig.store.current_library_activity_turn_id(session.id) == asked.id
    assert rig.store._preceding_user_text(reply.id) is None


def test_neither_a_request_nor_an_unsent_question_owns_the_next_reply(rig):  # noqa: F811
    """The rules of TASK-41282 and TASK-52063 hold together, in either order."""
    first = rig.store.messages_for_session(rig.session.id)[0]
    for refused_first in (True, False):
        for refused in (refused_first, not refused_first):
            if refused:
                row = rig.store.append_message(
                    rig.session.id, role=USER, content="never sent",
                    persist=False, awaits_acceptance=True,
                )
                rig.store.mark_message_send_blocked(row.id)
            else:
                _delegated(rig)
        rows = rig.store.messages_for_session(rig.session.id)
        assert turn_user(rows).id == first.id
        assert rig.store.current_library_activity_turn_id(rig.session.id) == first.id


def test_rewind_lists_only_the_users_own_prompts(rig):  # noqa: F811
    from tldw_chatbook.UI.Screens.chat_screen import ChatScreen

    _add(rig, ASSISTANT, "an earlier answer")
    _delegated(rig)
    last = _add(rig, USER, "a later question")
    screen = SimpleNamespace(
        _ensure_console_chat_store=lambda: rig.store,
        _ensure_console_chat_controller=lambda: rig.controller,
        _CONSOLE_REWIND_PREVIEW_MAX_LENGTH=(
            ChatScreen._CONSOLE_REWIND_PREVIEW_MAX_LENGTH
        ),
    )
    rows = ChatScreen._console_rewind_prompt_rows(screen, rig.session.id)
    assert [(row.index_label, row.preview) for row in rows] == [
        ("#2", "a later question"), ("#1", "an earlier question")
    ]
    assert rows[0].message_id == last.id


# --- actions ---------------------------------------------------------------


@pytest.mark.parametrize("linked", [True, False])
def test_the_request_can_be_copied_but_not_changed_or_sent_again(linked):
    service = ConsoleMessageActionService()
    request = ConsoleChatMessage(
        role=USER, content=TASK, persisted_message_id="m1",
        metadata=MessageMetadata(
            origin="queued_delegation", delegated_run_id="r" if linked else None
        ),
    )
    offered = {
        action.action_id
        for action in service.available_actions(request, resend_available=True)
    }
    refused = {"edit", "resend", "continue", "regenerate"}
    assert not offered & refused
    assert ("agent-run" in offered) is linked
    # A Temporary Chat's runs are not shown where the button would lead.
    assert "agent-run" not in {
        action.action_id for action in service.available_actions(request, ephemeral=True)
    }
    assert {"copy", "delete", "fork"} <= offered
    assert service.dispatch("copy", request).clipboard_text == TASK
    for action_id in refused - {"regenerate"}:
        result = service.dispatch(action_id, request)
        assert (result.status, result.visible_copy) == ("blocked", DELEGATED_REQUEST_COPY)
    ordinary = ConsoleChatMessage(role=USER, content="hi", persisted_message_id="m2")
    assert {"edit", "continue"} <= {
        action.action_id for action in service.available_actions(ordinary)
    }


@pytest.mark.parametrize(
    ("agent", "label"),
    [
        ("bug-hunter", "Delegated to bug-hunter"),
        ("", "Delegated to an agent"),
        ("a" * 64, f"Delegated to {'a' * 64}"),
        ("x\n\n## Assistant\n<b>**done", "Delegated to x Assistant b done"),
        ("__x__ www.example.com/login", "Delegated to x www example com login"),
    ],
)
def test_the_request_is_labelled_wherever_it_is_shown_or_copied(agent, label):
    from tldw_chatbook.Chat.console_roleplay_identity import (
        ConsolePresentationContext,
        resolve_console_message_presentation,
    )
    from tldw_chatbook.Chat.message_metadata import handoff_speaker_label

    metadata = MessageMetadata(origin="queued_delegation", delegated_agent=agent)
    assert MessageMetadata.from_json(metadata.to_json()) == metadata
    shown = resolve_console_message_presentation(
        ConsoleChatMessage(role=USER, content=TASK, metadata=metadata),
        ConsolePresentationContext(user_name="Robin"),
    )
    assert shown.speaker_label == label
    assert handoff_speaker_label(metadata) == label


def test_a_damaged_field_does_not_turn_the_request_into_a_user_turn():
    raw = json.dumps({"origin": "queued_delegation", "mixin_attempt_id": "a"})
    row = ConsoleChatMessage(
        role=USER, content=TASK, metadata=MessageMetadata.from_json(raw)
    )
    assert is_delegated_message(row) and not is_user_turn(row)
    assert MessageMetadata.from_json(json.dumps({"mixin_attempt_id": "a"})) is None


@pytest.mark.parametrize("found", [True, False])
@pytest.mark.asyncio
async def test_view_agent_shows_that_run_where_runs_are_shown(rig, found):  # noqa: F811
    from textual.widgets import Button

    from tldw_chatbook.UI.Console_Modules.message import ConsoleMessageController

    seen = []
    row = _delegated(rig)
    controller = SimpleNamespace(
        _console_speech_states={},
        _pending_console_delete_message_id=None,
        _ensure_console_chat_store=lambda: rig.store,
        _parse_console_message_action_button_id=(
            ConsoleMessageController._parse_console_message_action_button_id
        ),
        app_instance=SimpleNamespace(notify=lambda text, **_k: seen.append(text)),
        _screen=SimpleNamespace(
            _agent=SimpleNamespace(
                _drill_into_console_agent_subagent=lambda run: seen.append(run) or found,
                _reveal_agent_detail=lambda: seen.append("shown"),
            ),
        ),
    )
    button = Button("View agent", id=f"console-message-action-agent-run-{row.id}")
    assert await ConsoleMessageController.handle_console_message_action(
        controller, Button.Pressed(button)
    )
    assert seen == [
        "run-1", "shown" if found else "This agent's run is no longer available."
    ]


@both
@pytest.mark.asyncio
async def test_direct_calls_on_the_request_change_nothing(rig):  # noqa: F811
    controller = rig.controller
    _add(rig, ASSISTANT, "an earlier answer")
    request = _delegated(rig)
    before = _state(rig)
    calls = {
        "edit and resend": controller.edit_and_resend_message(request.id, "changed"),
        "continue": controller.continue_from_message(request.id),
        "resend": resend_turn(controller, request.id),
        "summarize up to": controller.summarize_up_to(request.id),
        "summarize from": controller.summarize_from(request.id),
    }
    for name, call in calls.items():
        result = await call
        assert isinstance(result, ConsoleSubmitResult) and not result.accepted, name
        assert result.visible_copy, name
    for refused in (controller.retry_message, controller.regenerate_message):
        result = await refused(request.id)
        assert not result.accepted
    with pytest.raises(ValueError, match="sent to an agent"):
        rig.store.update_message_content(request.id, "changed")
    await _finish()
    rows, leaf = _state(rig)
    # A refusal may add its own notice, never touch what was there.
    assert [row for row in rows if row[1] is not ConsoleMessageRole.SYSTEM] == [
        row for row in before[0] if row[1] is not ConsoleMessageRole.SYSTEM
    ]
    assert rig.store.local_command_anchor_leaf(rig.session.id) == before[1]
    assert leaf is not None
    assert rig.gateway.main_requests == [] and rig.gateway.child_requests == []


@both
@pytest.mark.asyncio
async def test_resend_does_not_reach_past_the_request(rig):  # noqa: F811
    broken = _add(rig, USER, "a question that broke")
    reply = _add(rig, ASSISTANT, "")
    rig.store.mark_message_failed(reply.id)
    rows = rig.store.messages_for_session(rig.session.id)
    assert resend_target_id(rows) == broken.id
    _delegated(rig)
    before = _state(rig)
    assert resend_target_id(rig.store.messages_for_session(rig.session.id)) is None
    result = await resend_turn(rig.controller, broken.id)
    assert not result.accepted
    assert _state(rig) == before
    assert rig.gateway.main_requests == []


# --- copies ------------------------------------------------------------------


@pytest.mark.parametrize("status", ["complete", "stopped"])
@pytest.mark.parametrize("label, turn", [("", None), ("a.png", "turn-1")])
def test_fork_metadata_carries_the_mark_without_the_run(status, label, turn):
    raw = encode_console_fork_message_metadata(
        status, label, turn, delegated=True, delegated_agent="bug-hunter"
    )
    assert is_delegated_message_json(raw)
    assert "run" not in json.loads(raw)
    assert parse_console_fork_message_metadata(raw) == (status, label, turn)
    metadata = MessageMetadata.from_json(raw)
    assert metadata == MessageMetadata(
        origin="queued_delegation", delegated_agent="bug-hunter"
    )
    plain = encode_console_fork_message_metadata(status, label, turn)
    assert plain is None or not is_delegated_message_json(plain)


def _is_unlinked_copy(row, source):
    return (
        row.content == TASK
        and is_delegated_message(row)
        and row.metadata.delegated_run_id is None
        and row.metadata.delegated_agent == source.metadata.delegated_agent != ""
        and row.id != source.id
    )


@both
def test_a_fork_keeps_the_request_marked_but_unlinked(rig):  # noqa: F811
    """Saved chats fork into the database, Temporary ones into memory."""
    from Tests.Chat.test_console_chat_fork_persistence import _commit
    from tldw_chatbook.Chat.chat_conversation_service import ChatConversationService
    from tldw_chatbook.Chat.console_conversation_hydration import (
        console_messages_from_conversation_tree,
    )
    from tldw_chatbook.Sync_Interop.chat_sync_source import (
        CharactersRAGDBChatSyncSource,
    )

    store, db = rig.store, rig.store.persistence.db
    saved = rig.session.persisted_conversation_id is not None
    source_chat = store._sessions[rig.session.id]
    source_chat.settings = ConsoleSessionSettings(provider="openai", model="gpt-test")
    source_chat.library_policy_hydrated = True
    request = _delegated(rig)
    last = _add(rig, USER, "a later question")
    before = _state(rig)
    snapshot = store.stage_fork_snapshot(
        store.issue_fork_fence(last.id), title="Fork",
        fork_session_id="fork-session",
        fork_conversation_id="fork" if saved else None,
    )
    if saved:
        _commit(store.persistence, snapshot)
    fork = store.register_fork_snapshot(snapshot, activate=False)
    copy = store.messages_for_session(fork.id)[1]
    assert _is_unlinked_copy(copy, request)
    if not saved:
        store.promote_ephemeral_session(fork.id)
        copy = store.messages_for_session(fork.id)[1]
        assert _is_unlinked_copy(copy, request)
    fork_id = store._sessions[fork.id].persisted_conversation_id
    tree = ChatConversationService(db).get_conversation_tree(fork_id)
    first, reopened, later = console_messages_from_conversation_tree(tree, db=db)
    assert _is_unlinked_copy(reopened, request)
    assert is_user_turn(first) and is_user_turn(later)
    # Chat Sync sends the rows around it, joined to each other.
    source = CharactersRAGDBChatSyncSource(db)
    intents = {
        intent["message_id"]: intent
        for intent in source.list_current_committed_chat_sync_intents(fork_id)
    }
    assert set(intents) == {first.persisted_message_id, later.persisted_message_id}
    intent = intents[later.persisted_message_id]
    record = source.read_committed_chat_sync_intent(
        message_id=later.persisted_message_id,
        message_version=intent["message_version"],
        payload_hash=intent["payload_hash"],
    )
    assert record.parent_message_id == first.persisted_message_id
    # The chat it came from keeps its own row and link.
    assert _state(rig) == before


@pytest.mark.parametrize("rig", ["temporary"], indirect=True)
def test_saving_a_temporary_chat_drops_the_private_run_link(rig):  # noqa: F811
    from tldw_chatbook.Chat.chat_conversation_service import ChatConversationService
    from tldw_chatbook.Chat.console_conversation_hydration import (
        console_messages_from_conversation_tree,
    )

    _delegated(rig)
    conversation = rig.store.promote_ephemeral_session(rig.session.id)
    db = rig.store.persistence.db
    tree = ChatConversationService(db).get_conversation_tree(conversation)
    for rows in (
        rig.store.messages_for_session(rig.session.id),
        console_messages_from_conversation_tree(tree, db=db),
    ):
        assert rows[1].content == TASK
        assert rows[1].metadata.origin == "queued_delegation"
        assert rows[1].metadata.delegated_run_id is None


@pytest.mark.parametrize("rig", ["temporary"], indirect=True)
def test_a_request_made_in_a_temporary_fork_is_saved_with_it(rig):  # noqa: F811
    """Copied or new, a request keeps its mark and agent, not its private run."""
    from tldw_chatbook.Chat.chat_conversation_service import ChatConversationService
    from tldw_chatbook.Chat.console_conversation_hydration import (
        console_messages_from_conversation_tree,
    )

    store, db = rig.store, rig.store.persistence.db
    source = store._sessions[rig.session.id]
    source.settings = ConsoleSessionSettings(provider="openai", model="gpt-test")
    source.library_policy_hydrated = True
    copied = _delegated(rig)
    last = _add(rig, USER, "a later question")
    fork = store.register_fork_snapshot(
        store.stage_fork_snapshot(
            store.issue_fork_fence(last.id), title="Fork",
            fork_session_id="fork-session", fork_conversation_id=None,
        ),
        activate=True,
    )
    made_here = _delegated(SimpleNamespace(store=store, session=fork))
    conversation = store.promote_ephemeral_session(fork.id)
    tree = ChatConversationService(db).get_conversation_tree(conversation)
    for rows in (
        store.messages_for_session(fork.id),
        console_messages_from_conversation_tree(tree, db=db),
    ):
        requests = [row for row in rows if is_delegated_message(row)]
        assert [row.content for row in requests] == [TASK, TASK]
        for row, original in zip(requests, (copied, made_here), strict=True):
            assert row.metadata.delegated_run_id is None
            assert row.metadata.delegated_agent == original.metadata.delegated_agent


def test_an_agents_own_fork_drops_the_run_link(rig):  # noqa: F811
    from tldw_chatbook.Chat.chat_conversation_service import ChatConversationService

    _delegated(rig)
    db = rig.store.persistence.db
    source = rig.session.persisted_conversation_id
    copy = db.add_conversation({"title": "copy"})
    ChatConversationService(db).copy_conversation_active_path(source, copy)
    [row] = [
        row for row in db.get_messages_for_conversation(copy) if row["content"] == TASK
    ]
    assert is_delegated_message_json(row["metadata_json"])
    assert MessageMetadata.from_json(row["metadata_json"]).delegated_run_id is None
