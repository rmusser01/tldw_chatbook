"""A Temporary chat's sends, end to end on the stock received-intent path.

TASK-33621.17 / TASK-33621.18, found live on dev 38c9d2edcf (2026-10-29):

- Save & Send saved the chat and then refused the send: "Durable Console
  Library policy no longer matches acceptance". The send's Library ceiling
  was frozen while the chat was temporary, so the durable commit carried
  the temporary policy identity into a chat that now had a durable one.
  The controller test for this path froze the same ceiling and was already
  red on dev, but no CI lane runs its file, and a plain local run of it
  stops earlier on an unselected profile.
- Every send in a Temporary tab paused on that card (owner decision
  2026-10-27: a Temporary chat resolves Capture Off instead).
- With Capture On chosen, the paused send also left an "unsent turn" on the
  shelf; after Send without capture and the reply the shelf still offered
  Restore for it, and the composer still held the answered prompt. The turn
  is now kept off the shelf, not dropped: it holds the send's attachments,
  which the card's Cancel gives back (pre-merge review).

These drive the real ChatScreen, runtime, controller, store and a
file-backed database. Only the provider call is a double.
"""

from __future__ import annotations

import asyncio
import functools
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from textual.screen import ModalScreen
from textual.widgets import Button, Static

from Tests.Chat.test_console_automatic_library_preparation import _pending_image
from Tests.UI.test_console_hook_review_send_freeze import _key
from Tests.UI.test_console_library_auto_outcome import _shelf_offers_unsent_turn
from Tests.UI.test_console_received_intent_feedback import (
    _received_console_case,
    _send,
    _until,
)
from Tests.UI.test_console_runtime_ownership import (
    _attach_real_dbs,
    _build_manually_mounted_console_app,
    _configure_native_ready_console,
)
from Tests.UI.test_destination_shells import _wait_for_selector
from tldw_chatbook.Chat import Chat_Functions
from tldw_chatbook.Chat.chat_conversation_service import ChatConversationService
from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole, ConsoleRunStatus
from tldw_chatbook.Chat.console_message_actions import (
    SAVE_AND_SEND_NOT_NEXT_COPY,
    is_refused_echo,
    left_out_notice,
)
from tldw_chatbook.Chat.console_prompt_mixin_models import (
    MixinSnapshotUnavailableError,
)
from tldw_chatbook.Chat.console_prompt_mixin_service import ConsolePromptMixinService
from tldw_chatbook.Chat.console_prompt_queue import QueueMutationStatus
from tldw_chatbook.Chat.console_turn_context import ConsoleTurnCustodyRequest
from tldw_chatbook.Chat.console_turn_preparation import (
    ConsolePreparationPauseKind,
    ConsoleTurnPreparationState,
)
from tldw_chatbook.UI.Console_Modules import workspace
from tldw_chatbook.UI.Console_Modules.provider_continuation_recovery import (
    blocked_turn_reason,
)
from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen
from tldw_chatbook.UI.Screens.chat_screen import ChatScreen
from Tests.Chat.console_controller_factory import bound_app

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]

_REPLY = "received intent reply"


async def _temporary_tab(case) -> str:
    """Open a Temporary tab the way the tab strip does and wait for it."""
    console, store = case.console, case.store
    first = case.session.id
    case.probe.release.set()  # nothing here waits on the original read
    console.action_new_temporary_console_tab()
    assert await _until(
        lambda: (
            store.active_session_id not in (None, first)
            and store.session_is_ephemeral(store.active_session_id)
            and console._console_visible_draft_session_id == store.active_session_id
        ),
        15,
    )
    return store.active_session_id


def _sends_directly(case) -> None:
    """Skip the harness's closing check of the send's first settings read.

    It expects the received route's own short-lived thread. A direct or queued
    send reads on a pool thread, which keeps its connection.
    """
    case.probe.registry = None


async def _turn_capture_on(case, session_id: str) -> None:
    """Choose Capture On for this still-temporary chat (the dialog's call)."""
    controller = case.controller
    revision = controller.capture_policy_snapshot(session_id).policy_revision
    await controller.replace_conversation_trace_privacy(
        session_id,
        capture_enabled=True,
        pii_redaction_enabled=None,
        expected_policy_revision=revision,
    )
    assert controller.capture_policy_snapshot(session_id).effective_capture_enabled


async def _turn_capture_off(case, session_id: str) -> None:
    """Choose Capture Off for this chat (the dialog's call)."""
    await case.controller.replace_conversation_trace_privacy(
        session_id,
        capture_enabled=False,
        pii_redaction_enabled=None,
        expected_policy_revision=case.controller.capture_policy_snapshot(
            session_id
        ).policy_revision,
    )


def _paused_for_capture(case, session_id: str) -> bool:
    preparation = case.store.preparation_for_session(session_id)
    return (
        preparation is not None
        and preparation.state is ConsoleTurnPreparationState.PAUSED
        and preparation.pause_kind is ConsolePreparationPauseKind.TEMPORARY_CAPTURE
    )


async def _send_draft(case, text: str) -> None:
    composer = case.console._console_composer_or_none()
    composer.load_draft(text)
    composer.focus()
    assert await _until(lambda: case.host.focused is composer, 5)
    _send(case, "enter")


def _replied(case, session_id: str) -> bool:
    return any(
        message.content == _REPLY
        for message in case.store.messages_for_session(session_id)
    )


def _painted(case) -> str:
    return "\n".join(
        strip.text for strip in case.host.screen._compositor.render_strips()
    )


async def test_a_temporary_chat_sends_with_traces_off_and_never_pauses(monkeypatch):
    """TASK-33621.17 AC#1-#3 (owner decision 2026-10-27).

    On dev every send in a Temporary tab stopped on 'Save chat to capture
    this send' and showed Blocked on the rail, the transcript edge and the
    shelf. A Temporary chat now resolves Capture Off, so its send goes out;
    saving the chat hands Capture back to the normal setting.
    """
    async with _received_console_case(
        monkeypatch, "temporary-default", durable=True
    ) as case:
        session_id = await _temporary_tab(case)
        await _send_draft(case, "Plain temporary send")

        assert await _until(lambda: _replied(case, session_id), 20), (
            case.controller.run_state_for(session_id)
        )
        assert len(case.provider_calls) == 1
        assert case.store.session_is_ephemeral(session_id)
        assert not _paused_for_capture(case, session_id)
        runtime = case.console._console_runtime()
        assert runtime.recoveries_for_session(session_id) == ()
        snapshot = case.controller.capture_policy_snapshot(session_id)
        assert snapshot.effective_capture_enabled is False
        # Inherit, not a stored Off: saving must not pin Capture Off.
        assert snapshot.conversation_capture_enabled is None
        # TASK-37840 (owner decision 2026-10-30) added "not saved".
        assert await _until(
            lambda: "Temporary · not saved · traces off" in _painted(case), 5
        )
        painted = _painted(case)
        assert "Blocked" not in painted and "Not sent" not in painted

        assert await _until(
            lambda: (
                case.store.dispatch_recovery_for_session(session_id) is None
                and case.controller.run_state_for(session_id).status
                is ConsoleRunStatus.COMPLETED
            ),
            15,
        ), (
            case.store.dispatch_recovery_for_session(session_id),
            case.controller.run_state_for(session_id),
        )
        case.console._session._dispatch_promote_console_temporary_session()

        assert await _until(lambda: not case.store.session_is_ephemeral(session_id), 15)
        assert case.controller.capture_policy_snapshot(
            session_id
        ).effective_capture_enabled
        assert await _until(lambda: "traces off" not in _painted(case), 5)


async def test_save_and_send_after_a_finished_turn_is_sent_and_traced(monkeypatch):
    """TASK-62873: the held question's trace also covers the untraced first turn."""
    async with _received_console_case(
        monkeypatch, "temporary-save-send-later", durable=True
    ) as case:
        store, session_id = case.store, await _temporary_tab(case)

        def finished(turns: int) -> bool:
            replies = [
                message
                for message in store.messages_for_session(session_id)
                if message.content == _REPLY
            ]
            return (
                len(replies) == turns
                and store.dispatch_recovery_for_session(session_id) is None
                and store.preparation_for_session(session_id) is None
                and case.controller.run_state_for(session_id).status
                is ConsoleRunStatus.COMPLETED
            )

        await _send_draft(case, "First question")
        assert await _until(lambda: finished(1), 30), (
            case.controller.run_state_for(session_id)
        )
        await _turn_capture_on(case, session_id)
        await _send_draft(case, "Held question")
        assert await _until(lambda: _paused_for_capture(case, session_id), 15)
        save = case.console.query_one("#console-trace-save-send", Button)
        assert await _until(lambda: save.display and not save.disabled, 10)
        assert len(case.provider_calls) == 1

        save.press()

        assert await _until(lambda: finished(2), 30), (
            case.controller.run_state_for(session_id)
        )
        assert not store.session_is_ephemeral(session_id)
        assert [
            message["content"]
            for message in case.provider_calls[-1]["messages_payload"]
            if message["role"] != "system"
        ] == ["First question", _REPLY, "Held question"]
        assert len(case.provider_calls) == 2
        chat = next(
            session.persisted_conversation_id
            for session in store.sessions()
            if session.id == session_id
        )
        assert chat

        def rows(query: str) -> list[tuple]:
            # Only this chat's: the tests of one process share a database.
            connection = store.persistence.db.get_connection()
            return [tuple(row) for row in connection.execute(query, (chat,))]

        calls = (
            "SELECT c.state, c.integrity_state, c.omission_reason_code "
            "FROM console_trace_calls c JOIN console_trace_owners o "
            "USING (owner_id) WHERE o.conversation_id = ?"
        )
        # The call's row settles just after the reply is shown.
        assert await _until(
            lambda: rows(calls) == [("complete", "complete", None)], 15
        ), rows(calls)
        omissions = (
            "SELECT n.node_id FROM console_trace_surface_nodes n "
            "WHERE n.reference_kind = 'omission' AND n.segment_id IN ("
            "SELECT c.segment_id FROM console_trace_calls c "
            "JOIN console_trace_owners o USING (owner_id) "
            "WHERE o.conversation_id = ?)"
        )
        assert rows(omissions) == []


async def test_save_and_send_saves_the_chat_and_its_send_gets_a_reply(monkeypatch):
    """AC#4/#5: Save & Send reaches the provider through the real commit."""
    async with _received_console_case(
        monkeypatch, "temporary-save-send", durable=True
    ) as case:
        session_id = await _temporary_tab(case)
        refused = case.store.append_message(
            session_id, role=ConsoleMessageRole.USER, content="Refused before"
        )
        case.store.mark_message_send_blocked(refused.id)
        notify = MagicMock()
        monkeypatch.setattr(case.console._session.app_instance, "notify", notify)
        await _turn_capture_on(case, session_id)
        await _send_draft(case, "Keep this one")
        assert await _until(lambda: _paused_for_capture(case, session_id), 15)
        save = case.console.query_one("#console-trace-save-send", Button)
        assert await _until(lambda: save.display and not save.disabled, 10)
        assert case.provider_calls == []

        save.press()

        assert await _until(lambda: _replied(case, session_id), 20), (
            case.controller.run_state_for(session_id)
        )
        assert len(case.provider_calls) == 1
        assert case.store.session_is_ephemeral(session_id) is False
        assert await _until(
            lambda: case.store.preparation_for_session(session_id) is None, 10
        )
        run = case.controller.run_state_for(session_id)
        assert run.status is ConsoleRunStatus.COMPLETED, run
        assert "Validating" not in run.visible_copy
        assert "Preparing" not in run.visible_copy
        # The question refused before it was not saved, and the user is told.
        assert case.store.get_message(refused.id).persisted_message_id is None
        notice = left_out_notice(case.store, session_id)
        assert notice
        assert await _until(
            lambda: notice in [call.args[0] for call in notify.call_args_list], 10
        )


@pytest.mark.parametrize("draft", ["Held question", "see @../outside.txt"])
async def test_save_and_send_works_with_a_note_under_the_held_question(
    monkeypatch, draft
):
    """TASK-58463: a file note or a command's answer can follow the held question."""
    async with _received_console_case(
        monkeypatch, f"temporary-save-send-note-{len(draft)}", durable=True
    ) as case:
        store, session_id = case.store, await _temporary_tab(case)
        await _turn_capture_on(case, session_id)
        await _send_draft(case, draft)
        assert await _until(lambda: _paused_for_capture(case, session_id), 15)
        save = case.console.query_one("#console-trace-save-send", Button)
        assert await _until(lambda: save.display and not save.disabled, 10)
        if "@" not in draft:  # a refused "@" path brings its own note
            store.append_message(
                session_id, role=ConsoleMessageRole.SYSTEM, content="Command answer"
            )
        question, note = store.messages_for_session(session_id)
        store.append_message(
            session_id, role=ConsoleMessageRole.TOOL, content="Tool marker"
        )
        assert (question.content, note.role) == (draft, ConsoleMessageRole.SYSTEM)

        save.press()

        assert await _until(lambda: _replied(case, session_id), 20), (
            case.controller.run_state_for(session_id)
        )
        assert len(case.provider_calls) == 1
        saved_question = store.get_message(question.id).persisted_message_id
        reply = store.messages_for_session(session_id)[-1]
        assert saved_question and reply.persisted_message_id
        row = store.persistence.db.get_message_by_id(reply.persisted_message_id)
        assert row["parent_message_id"] == saved_question
        assert store.get_message(note.id).persisted_message_id is None


async def test_save_and_send_waits_while_its_question_is_not_shown(monkeypatch):
    """TASK-58463: off the shown path, the question would miss from its request."""
    async with _received_console_case(
        monkeypatch, "temporary-save-send-rewound", durable=True
    ) as case:
        store, session_id = case.store, await _temporary_tab(case)
        await _turn_capture_on(case, session_id)
        await _send_draft(case, "Held question")
        assert await _until(lambda: _paused_for_capture(case, session_id), 15)
        held = store.messages_for_session(session_id)[-1]
        save = case.console.query_one("#console-trace-save-send", Button)
        assert await _until(lambda: save.display and not save.disabled, 10)
        store.set_active_leaf(session_id, None)  # as /rewind to it does

        save.press()

        status = case.console.query_one("#console-trace-status", Static)
        assert await _until(lambda: status.content == SAVE_AND_SEND_NOT_NEXT_COPY, 10)
        assert store.session_is_ephemeral(session_id)
        assert _paused_for_capture(case, session_id)
        assert case.provider_calls == []
        store.set_active_leaf(session_id, held.id)
        assert await _until(lambda: not save.disabled, 10)
        save.press()
        assert await _until(lambda: _replied(case, session_id), 20), (
            case.controller.run_state_for(session_id)
        )


@pytest.mark.parametrize(
    "before", ["shown", "off the path", "deleted", "chat saved", "saved, off the path"]
)
async def test_save_and_send_refuses_a_question_that_continue_answered(
    monkeypatch, before
):
    """TASK-58463: sending it again would store it, and pay for it, twice."""
    async with _received_console_case(
        monkeypatch, f"temporary-save-send-continued-{len(before)}", durable=True
    ) as case:
        store, session_id = case.store, await _temporary_tab(case)
        await _turn_capture_on(case, session_id)
        await _send_draft(case, "Held question")
        assert await _until(lambda: _paused_for_capture(case, session_id), 15)
        held = store.messages_for_session(session_id)[-1]
        await _turn_capture_off(case, session_id)
        continued = await case.controller.continue_from_message(held.id)
        assert continued.accepted, continued.visible_copy
        assert await _until(
            lambda: store.dispatch_recovery_for_session(session_id) is None, 10
        )
        rows = store.messages_for_session(session_id)
        assert [row.content for row in rows] == ["Held question", _REPLY]
        if "saved" in before:
            assert store.promote_ephemeral_session(session_id)
        if "off the path" in before:
            store.set_active_leaf(session_id, held.id)
        elif before == "deleted":
            store.delete_message(rows[-1].id)
        rows = store.messages_for_session(session_id)

        result = await case.controller.save_and_send(
            store.preparation_for_session(session_id).preparation_id
        )

        assert not result.accepted
        assert result.visible_copy == SAVE_AND_SEND_NOT_NEXT_COPY
        assert store.session_is_ephemeral(session_id) is ("saved" not in before)
        assert store.messages_for_session(session_id) == rows
        assert len(case.provider_calls) == 1


@pytest.mark.parametrize("chat", ["temporary", "saved"])
async def test_save_and_send_works_after_a_continue_that_sent_nothing(
    monkeypatch, chat
):
    """TASK-58463: that Continue leaves a failed reply, which no request contains."""
    async with _received_console_case(
        monkeypatch, f"temporary-save-send-failed-continue-{chat}", durable=True
    ) as case:
        store, session_id = case.store, await _temporary_tab(case)
        await _turn_capture_on(case, session_id)
        await _send_draft(case, "Held question")
        assert await _until(lambda: _paused_for_capture(case, session_id), 15)
        held = store.messages_for_session(session_id)[-1]
        await _turn_capture_off(case, session_id)
        if chat == "saved":  # the held question has no row its attempt could name
            await case.console._session._promote_console_temporary_session()
            await case.controller.continue_from_message(held.id)
        else:
            refused = AsyncMock(side_effect=MixinSnapshotUnavailableError("refused"))
            with monkeypatch.context() as patch:
                patch.setattr(ConsolePromptMixinService, "accept_attempt", refused)
                await case.controller.continue_from_message(held.id)
            assert refused.await_count == 1
        failed = store.messages_for_session(session_id)[1]
        assert (failed.role, failed.status) == (ConsoleMessageRole.ASSISTANT, "failed")
        assert case.provider_calls == []

        await case.controller.save_and_send(
            store.preparation_for_session(session_id).preparation_id
        )

        assert await _until(lambda: _replied(case, session_id), 20), (
            case.controller.run_state_for(session_id)
        )
        assert len(case.provider_calls) == 1
        assert store.get_message(held.id).persisted_message_id


@pytest.mark.parametrize("saved", [False, True], ids=["temporary", "saved"])
@pytest.mark.parametrize("gone", ["not shown", "deleted"])
async def test_a_held_send_is_not_sent_without_its_question(monkeypatch, gone, saved):
    """TASK-59129: its request would lack the question, and keep the reply as its answer."""
    async with _received_console_case(
        monkeypatch, f"held-question-{gone[:3]}-{saved}", durable=True
    ) as case:
        store, session_id = case.store, await _temporary_tab(case)
        for role in (ConsoleMessageRole.USER, ConsoleMessageRole.ASSISTANT):
            earlier = store.append_message(session_id, role=role, content="Earlier")
        await _turn_capture_on(case, session_id)
        await _send_draft(case, "Held question")
        assert await _until(lambda: _paused_for_capture(case, session_id), 15)
        held = store.messages_for_session(session_id)[-1]
        if saved:
            await case.console._session._promote_console_temporary_session()
        button = case.console.query_one("#console-trace-send-without", Button)
        assert await _until(lambda: button.display and not button.disabled, 10)
        if gone == "deleted":
            store.delete_message(held.id)
        else:
            store.set_active_leaf(session_id, earlier.id)  # as /rewind to it does
        status = case.console.query_one("#console-trace-status", Static)
        notify = MagicMock()
        monkeypatch.setattr(case.console._session.app_instance, "notify", notify)
        submit = AsyncMock(wraps=case.controller.submit_draft)
        monkeypatch.setattr(case.controller, "submit_draft", submit)

        button.press()

        assert await _until(
            lambda: "held question" in _painted(case) or case.provider_calls, 15
        ), (case.controller.run_state_for(session_id), status.content)
        assert case.provider_calls == []
        submit.assert_not_called()  # refused before the send goes on
        assert "the question was deleted" in " ".join(
            str(row.content) for row in case.console.query(".console-trace-detail")
        )
        assert blocked_turn_reason(case.controller) == "question hidden"
        assert str(status.content) not in [c.args[0] for c in notify.call_args_list]
        assert store.messages_for_session(session_id)[-1].id == earlier.id
        if gone == "deleted":
            cancel = case.console.query_one("#console-trace-cancel", Button)
            assert await _until(lambda: cancel.display and not cancel.disabled, 10)
            cancel.press()
            assert await _until(
                lambda: store.preparation_for_session(session_id) is None, 10
            )
            # A saved chat's send asks this service whether the chat is archived.
            case.console.app_instance.local_chat_conversation_service = (
                ChatConversationService(store.persistence.db)
            )
            # Off: with it on, a saved chat's older turns stop the send
            # (`surface_provenance_mismatch`, recorded in TASK-58463).
            await _turn_capture_off(case, session_id)
            await _send_draft(case, "Next question")
            assert await _until(lambda: _replied(case, session_id), 20)
            return
        store.set_active_leaf(session_id, held.id)
        retry = case.console.query_one("#console-trace-retry", Button)
        assert await _until(lambda: retry.display and not retry.disabled, 10)
        retry.press()
        assert await _until(lambda: _replied(case, session_id), 20), (
            case.controller.run_state_for(session_id)
        )
        assert len(case.provider_calls) == 1
        assert [row.content for row in store.messages_for_session(session_id)] == [
            "Earlier",
            "Earlier",
            "Held question",
            _REPLY,
        ]


@pytest.mark.parametrize(
    ("step", "gone"),
    [
        ("_prepare_submission_hooks", "not-shown"),  # before the question is read
        ("_prepare_submission_hooks", "deleted"),
        ("_submission_hook_input", "not-shown"),  # after the request is built
        ("_submission_hook_input", "deleted"),
    ],
)
async def test_a_branch_change_while_a_held_send_goes_on_pauses_it_again(
    monkeypatch, step, gone
):
    """TASK-59129: hooks and tool checks can take a while before the request."""
    async with _received_console_case(
        monkeypatch, f"held-branch-change-{step[1:5]}-{gone[:3]}", durable=True
    ) as case:
        store, session_id = case.store, await _temporary_tab(case)
        for role in (ConsoleMessageRole.USER, ConsoleMessageRole.ASSISTANT):
            earlier = store.append_message(session_id, role=role, content="Earlier")
        await _turn_capture_on(case, session_id)
        await _send_draft(case, "Held question")
        assert await _until(lambda: _paused_for_capture(case, session_id), 15)
        held = store.messages_for_session(session_id)[-1]
        real = getattr(case.controller, step)

        async def question_goes_during(*args, **kwargs):
            result = await real(*args, **kwargs)
            if gone == "deleted":
                store.delete_message(held.id)
            else:
                store.set_active_leaf(session_id, earlier.id)
            return result

        button = case.console.query_one("#console-trace-send-without", Button)
        assert await _until(lambda: button.display and not button.disabled, 10)
        with monkeypatch.context() as slow:
            slow.setattr(case.controller, step, question_goes_during)
            button.press()
            assert await _until(
                lambda: "held question" in _painted(case) or case.provider_calls, 20
            ), case.controller.run_state_for(session_id)
        assert case.provider_calls == []
        assert blocked_turn_reason(case.controller) == "question hidden"

        if gone == "deleted":
            cancel = case.console.query_one("#console-trace-cancel", Button)
            assert await _until(lambda: cancel.display and not cancel.disabled, 10)
            cancel.press()
            assert await _until(
                lambda: store.preparation_for_session(session_id) is None, 10
            )
            return
        store.set_active_leaf(session_id, held.id)
        retry = case.console.query_one("#console-trace-retry", Button)
        assert await _until(lambda: retry.display and not retry.disabled, 10)
        retry.press()
        assert await _until(lambda: _replied(case, session_id), 20), (
            case.controller.run_state_for(session_id)
        )
        assert len(case.provider_calls) == 1
        assert store.messages_for_session(session_id)[-2].id == held.id


@pytest.mark.parametrize("closed", [False, True])
async def test_a_refusal_that_closes_the_card_says_why(monkeypatch, closed):
    """TASK-59129: a send that is no longer paused has no card to show the reason."""
    async with _received_console_case(
        monkeypatch, f"held-refusal-notice-{closed}", durable=True
    ) as case:
        session_id = await _temporary_tab(case)
        await _turn_capture_on(case, session_id)
        await _send_draft(case, "Held question")
        assert await _until(lambda: _paused_for_capture(case, session_id), 15)
        button = case.console.query_one("#console-trace-send-without", Button)
        assert await _until(lambda: button.display and not button.disabled, 10)
        notify = MagicMock()
        monkeypatch.setattr(case.console._session.app_instance, "notify", notify)

        if closed:  # nothing to say about a send whose tab is gone

            async def fails(*_args, **_kwargs):
                case.store.close_session(session_id)
                raise RuntimeError("private detail")

            monkeypatch.setattr(case.controller, "submit_draft", fails)
            # Awaited here, so that a late notice cannot be missed.
            held = case.store.preparation_for_session(session_id)
            result = await case.console._session._dispatch_console_trace_recovery(
                "send_without_capture", held.preparation_id
            )
            assert result.accepted is False
            assert result.visible_copy
            assert notify.call_args_list == []
            return

        async def blocked(*_args, **_kwargs):  # drops the send, so its card goes
            return SimpleNamespace(blocked=True, reason="not [allowed]", context="")

        monkeypatch.setattr(case.controller, "_legacy_submission_hook_input", blocked)
        button.press()

        def told():
            return [
                shown
                for shown in notify.call_args_list
                if "not [allowed]" in shown.args[0]
            ]

        assert await _until(told, 15), notify.call_args_list
        assert [shown.kwargs for shown in told()] == [
            {"severity": "warning", "markup": False}
        ]
        assert case.store.preparation_for_session(session_id) is None
        assert case.provider_calls == []


@pytest.mark.parametrize("choice", ["save-send", "send-without", "cancel"])
async def test_the_held_question_is_answered_after_a_plain_save(monkeypatch, choice):
    """Save chat leaves out a question held on its card; the card still works."""
    async with _received_console_case(
        monkeypatch, f"temporary-plain-save-{choice}", durable=True
    ) as case:
        store, session_id = case.store, await _temporary_tab(case)
        await _turn_capture_on(case, session_id)
        await _send_draft(case, "Held question")
        assert await _until(lambda: _paused_for_capture(case, session_id), 15)
        button = case.console.query_one(f"#console-trace-{choice}", Button)
        assert await _until(lambda: button.display and not button.disabled, 10)

        await case.console._session._promote_console_temporary_session()

        assert not store.session_is_ephemeral(session_id)
        held = store.messages_for_session(session_id)[-1]
        assert (held.content, held.persisted_message_id) == ("Held question", None)
        button.press()
        if choice == "cancel":
            assert await _until(
                lambda: store.preparation_for_session(session_id) is None, 10
            )
            assert store.messages_for_session(session_id) == []
            assert case.provider_calls == []
            return
        assert await _until(lambda: _replied(case, session_id), 20), (
            case.controller.run_state_for(session_id)
        )
        assert store.get_message(held.id).persisted_message_id is not None


async def test_a_send_that_fails_in_its_second_context_check_frees_the_chat(monkeypatch):
    """TASK-58147: the text is back in the composer and the next send is answered."""
    async with _received_console_case(
        monkeypatch, "temporary-second-check", durable=True
    ) as case:
        store, session_id = case.store, await _temporary_tab(case)
        real, reached = case.controller._compaction_admission_check, []

        async def hook_input(*_args, **_kwargs):  # grows the request: a second check
            return [{"role": "user", "content": "hook context"}]

        async def check(**kwargs):
            if kwargs["after_side_effects"]:
                reached.append(kwargs)
                raise RuntimeError("token count failed")
            return await real(**kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(case.controller, "_submission_hook_input", hook_input)
            patch.setattr(case.controller, "_compaction_admission_check", check)
            await _send_draft(case, "Never checked")
            assert await _until(lambda: reached, 15)
            runtime = case.console._console_runtime()  # it ended: on the shelf
            assert await _until(lambda: _unsent_turns(runtime, session_id), 15)

        unsettled = [
            (row.status, row.awaits_acceptance)
            for row in store.messages_for_session(session_id)
            if row.role is ConsoleMessageRole.USER and not is_refused_echo(row)
        ]
        assert unsettled == [], case.controller.run_state_for(session_id)
        assert store.preparation_for_session(session_id) is None
        assert store.session_draft(session_id) == "Never checked"
        assert case.provider_calls == []
        await _send_draft(case, "Asked again")
        assert await _until(lambda: _replied(case, session_id), 20)
        assert "Never checked" not in str(case.provider_calls)


async def test_a_chat_saved_while_its_held_question_is_checked_again(monkeypatch):
    """The resumed send commits to the saved chat, not with temporary authority."""
    async with _received_console_case(
        monkeypatch, "temporary-save-while-resumed", durable=True
    ) as case:
        store, session_id = case.store, await _temporary_tab(case)
        await _turn_capture_on(case, session_id)
        await _send_draft(case, "Held question")
        assert await _until(lambda: _paused_for_capture(case, session_id), 15)
        held = store.messages_for_session(session_id)[-1]
        button = case.console.query_one("#console-trace-send-without", Button)
        assert await _until(lambda: button.display and not button.disabled, 10)
        resolve = case.controller._resolve_for_send_bounded
        checking, checked = asyncio.Event(), asyncio.Event()

        async def slow_check(selection):
            checking.set()
            await checked.wait()
            return await resolve(selection)

        monkeypatch.setattr(case.controller, "_resolve_for_send_bounded", slow_check)
        button.press()
        assert await _until(checking.is_set, 10)

        assert store.promote_ephemeral_session(session_id)

        assert store.get_message(held.id).persisted_message_id is None
        checked.set()
        assert await _until(lambda: _replied(case, session_id), 20), (
            case.controller.run_state_for(session_id)
        )
        question = store.get_message(held.id).persisted_message_id
        reply = store.messages_for_session(session_id)[-1]
        assert question and reply.parent_message_id == question


@pytest.mark.parametrize("route", ["composer", "direct"])
@pytest.mark.parametrize(
    "step", ["_resolve_for_send_bounded", "_compaction_admission_check"]
)
async def test_a_chat_saved_while_a_new_send_is_checked_gets_its_reply(
    monkeypatch, step, route
):
    """The send began as a temporary chat's, and commits as a saved chat's.

    ``direct`` is how queued prompts and Buddy replies send: without the
    composer's received-turn claim.
    """
    async with _received_console_case(
        monkeypatch, f"temporary-save-{step}-{route}", durable=True
    ) as case:
        store, session_id = case.store, await _temporary_tab(case)
        original = getattr(case.controller, step)
        checking, checked = asyncio.Event(), asyncio.Event()

        async def slow_step(*args, **kwargs):
            checking.set()
            await checked.wait()
            return await original(*args, **kwargs)

        monkeypatch.setattr(case.controller, step, slow_step)
        sending = None
        if route == "composer":
            await _send_draft(case, "First question")
        else:
            _sends_directly(case)
            sending = asyncio.create_task(
                case.controller.submit_draft("First question", session_id=session_id)
            )
        assert await _until(checking.is_set, 20)

        await case.console._session._promote_console_temporary_session()

        assert not store.session_is_ephemeral(session_id)
        checked.set()
        assert await _until(lambda: _replied(case, session_id), 20), (
            case.controller.run_state_for(session_id)
        )
        if sending is not None:
            assert (await sending).accepted
        else:  # the text that was sent leaves the message box
            composer = case.console._console_composer_or_none()
            assert await _until(lambda: composer.draft_text() == "", 5)
        assert await _until(
            lambda: store.preparation_for_session(session_id) is None, 10
        )
        second = await case.controller.submit_draft(
            "Second question", session_id=session_id
        )
        assert second.accepted, second.visible_copy
        assert await _until(lambda: len(case.provider_calls) == 2, 20)
        assert await _until(
            lambda: (
                case.controller.run_state_for(session_id).status
                is ConsoleRunStatus.COMPLETED
            ),
            20,
        ), case.controller.run_state_for(session_id)
        rows = store.persistence.db.get_messages_for_conversation(
            store._sessions[session_id].persisted_conversation_id
        )
        assert [row["content"] for row in rows] == [
            "First question",
            _REPLY,
            "Second question",
            _REPLY,
        ]
        assert [row["parent_message_id"] for row in rows] == [
            None,
            *(row["id"] for row in rows[:-1]),
        ]


async def test_a_queued_message_still_gets_its_reply_after_a_save(monkeypatch):
    """The queue sends it under its own origin; the save lands in its check."""
    async with _received_console_case(
        monkeypatch, "temporary-save-queued", durable=True
    ) as case:
        controller, store = case.controller, case.store
        session_id = await _temporary_tab(case)
        _sends_directly(case)
        check, answer = controller._resolve_for_send_bounded, Chat_Functions.chat_api_call
        answering, queued = threading.Event(), threading.Event()
        checking, checked = asyncio.Event(), asyncio.Event()

        @functools.wraps(answer)
        def answer_once_queued(*args, **kwargs):
            answering.set()
            assert queued.wait(30)
            return answer(*args, **kwargs)

        async def slow_check(*args, **kwargs):
            if queued.is_set():
                checking.set()
                await checked.wait()
            return await check(*args, **kwargs)

        monkeypatch.setattr(Chat_Functions, "chat_api_call", answer_once_queued)
        monkeypatch.setattr(controller, "_resolve_for_send_bounded", slow_check)
        sending = asyncio.create_task(
            controller.run_prompt_chain("First question", session_id=session_id)
        )
        try:
            assert await _until(answering.is_set, 30)
            admitted = await controller.queue_prompt(
                session_id,
                text="Queued",
                expected_revision=controller.prompt_queue_registry.snapshot(
                    session_id
                ).revision,
            )
            assert admitted.status is QueueMutationStatus.APPLIED
        finally:
            queued.set()
        assert await _until(checking.is_set, 30)

        await case.console._session._promote_console_temporary_session()
        checked.set()
        await asyncio.wait_for(sending, 40)

        rows = store.persistence.db.get_messages_for_conversation(
            store._sessions[session_id].persisted_conversation_id
        )
        assert [row["content"] for row in rows] == [
            "First question",
            _REPLY,
            "Queued",
            _REPLY,
        ]
        assert [row["parent_message_id"] for row in rows] == [
            None,
            *(row["id"] for row in rows[:-1]),
        ]


async def test_a_send_cancelled_as_it_becomes_a_saved_chats_send(monkeypatch):
    """Cancelled while it takes the saved chat's authority, just before the commit."""
    async with _received_console_case(
        monkeypatch, "temporary-save-cancelled", durable=True
    ) as case:
        controller, store = case.controller, case.store
        session_id = await _temporary_tab(case)
        _sends_directly(case)
        check, capture = (
            controller._resolve_for_send_bounded,
            controller._capture_turn_library_authority,
        )
        taking, never = asyncio.Event(), asyncio.Event()

        async def save_during_the_check(*args, **kwargs):
            await case.console._session._promote_console_temporary_session()
            return await check(*args, **kwargs)

        async def slow_capture(*args, **kwargs):
            if not store.session_is_ephemeral(session_id) and not taking.is_set():
                taking.set()
                await never.wait()
            return await capture(*args, **kwargs)

        monkeypatch.setattr(
            controller, "_resolve_for_send_bounded", save_during_the_check
        )
        monkeypatch.setattr(controller, "_capture_turn_library_authority", slow_capture)
        sending = asyncio.create_task(
            controller.submit_draft("Cancelled question", session_id=session_id)
        )
        assert await _until(taking.is_set, 20)
        sending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await sending

        assert store.messages_for_session(session_id) == []  # its text is a draft again
        assert store.session_draft(session_id) == "Cancelled question"
        assert store.preparation_for_session(session_id) is None
        assert controller.run_state_for(session_id).status is ConsoleRunStatus.STOPPED

        monkeypatch.setattr(controller, "_resolve_for_send_bounded", check)
        sent = await controller.submit_draft("Next question", session_id=session_id)
        assert sent.accepted, sent.visible_copy
        rows = store.persistence.db.get_messages_for_conversation(
            store._sessions[session_id].persisted_conversation_id
        )
        assert [row["content"] for row in rows] == ["Next question", _REPLY]


@pytest.mark.parametrize(
    ("target", "ending"),
    [
        ("question", "sent"),
        ("reply", "sent"),
        ("question", "stopped"),
        ("question", "second check fails"),
        ("question", "card cancelled"),
    ],
)
async def test_a_chat_with_a_reply_under_its_held_question_can_be_saved(
    monkeypatch, target, ending
):
    """Continue sent the held question, so the save keeps it; the card still works."""
    async with _received_console_case(
        monkeypatch, f"temporary-continued-{target}-{ending}", durable=True
    ) as case:
        store, session_id = case.store, await _temporary_tab(case)
        await _send_draft(case, "First question")
        assert await _until(lambda: _replied(case, session_id), 20)
        assert await _until(
            lambda: (
                store.dispatch_recovery_for_session(session_id) is None
                and store.preparation_for_session(session_id) is None
            ),
            10,
        )
        first_reply = store.messages_for_session(session_id)[-1]
        await _turn_capture_on(case, session_id)
        await _send_draft(case, "Held question")
        assert await _until(lambda: _paused_for_capture(case, session_id), 15)
        held = store.messages_for_session(session_id)[-1]
        await _turn_capture_off(case, session_id)
        continued = await case.controller.continue_from_message(
            held.id if target == "question" else first_reply.id
        )
        assert continued.accepted, continued.visible_copy
        assert await _until(
            lambda: store.dispatch_recovery_for_session(session_id) is None, 10
        )

        assert store.promote_ephemeral_session(session_id)

        rows = store.messages_for_session(session_id)
        assert [row.content for row in rows] == [
            "First question",
            _REPLY,
            "Held question",
            _REPLY,
        ]
        assert [row.parent_message_id for row in rows] == [
            None,
            *(row.persisted_message_id for row in rows[:-1]),
        ]
        preparation = store.preparation_for_session(session_id)
        if ending != "sent":  # the question and its reply stay
            if ending != "card cancelled":
                real = case.controller._compaction_admission_check
                second = ending == "second check fails"

                async def hook_input(*_args, **_kwargs):  # leads to a second check
                    return [{"role": "user", "content": "hook context"}]

                async def stopped(**kwargs):
                    if not second:
                        raise asyncio.CancelledError
                    if kwargs["after_side_effects"]:  # TASK-58147
                        raise RuntimeError("token count failed")
                    return await real(**kwargs)

                if second:
                    monkeypatch.setattr(
                        case.controller, "_submission_hook_input", hook_input
                    )
                monkeypatch.setattr(
                    case.controller, "_compaction_admission_check", stopped
                )
                sent = await case.controller.send_without_capture(
                    preparation.preparation_id
                )
                assert not sent.accepted
            else:
                case.controller.cancel_library_preparation(preparation.preparation_id)
            assert store.preparation_for_session(session_id) is None
            assert store.messages_for_session(session_id) == rows
            assert (
                len(
                    store.persistence.db.get_messages_for_conversation(
                        store._sessions[session_id].persisted_conversation_id
                    )
                )
                == 4
            )
            return
        sent = await case.controller.send_without_capture(preparation.preparation_id)
        assert sent.accepted, sent.visible_copy
        assert sent.terminal_status is ConsoleRunStatus.COMPLETED, sent


@pytest.mark.parametrize("draft", ["New question", "$unknown-skill hello"])
async def test_a_draft_sent_while_the_chat_is_being_saved(monkeypatch, draft):
    """TASK-58637: it waits for the save, is stored, and leaves the composer.

    A draft that starts with ``$`` is sent without a turn preparation.
    """
    async with _received_console_case(
        monkeypatch, f"send-in-save-{len(draft)}", durable=True
    ) as case:
        store, session_id = case.store, await _temporary_tab(case)
        await _send_draft(case, "First question")
        assert await _until(lambda: _replied(case, session_id), 60)
        assert await _until(
            lambda: (
                store.dispatch_recovery_for_session(session_id) is None
                and case.controller.run_state_for(session_id).status
                is ConsoleRunStatus.COMPLETED
            ),
            15,
        )
        # Capture Off: see test_a_chat_saved_while_a_new_send_is_checked_gets_its_reply.
        await _turn_capture_off(case, session_id)
        writing, go_on = threading.Event(), threading.Event()
        write = store.persistence.promote_console_conversation_bundle

        def slow_write(**kwargs):
            writing.set()
            assert go_on.wait(60)
            return write(**kwargs)

        monkeypatch.setattr(
            store.persistence, "promote_console_conversation_bundle", slow_write
        )
        saving = asyncio.create_task(
            case.console._session._promote_console_temporary_session()
        )
        try:
            assert await _until(writing.is_set, 20)
            await _send_draft(case, draft)
            assert await _until(
                lambda: store.messages_for_session(session_id)[-1].content == draft, 30
            )
            await _until(lambda: len(store.messages_for_session(session_id)) == 4, 3)
        finally:
            go_on.set()
        await asyncio.wait_for(saving, 20)

        assert await _until(
            lambda: (
                [row.content for row in store.messages_for_session(session_id)]
                == ["First question", _REPLY, draft, _REPLY]
                and case.controller.run_state_for(session_id).status
                is ConsoleRunStatus.COMPLETED
            ),
            30,
        ), (
            case.controller.run_state_for(session_id),
            store.messages_for_session(session_id),
        )
        rows = store.messages_for_session(session_id)
        assert all(row.persisted_message_id for row in rows)
        assert [row.parent_message_id for row in rows[1:]] == [
            row.persisted_message_id for row in rows[:-1]
        ]
        assert await _until(
            lambda: case.console._console_composer_or_none().draft_text() == "", 5
        )


def _unsent_turns(runtime, session_id: str) -> list:
    """Every unsent turn the runtime keeps for the chat, offered or not."""
    return [
        entry
        for entry in runtime._turn_recoveries.values()
        if entry.session_id == session_id
    ]


@pytest.mark.parametrize("ending", ["shown", "moved on", "interrupted"])
async def test_a_capture_pause_leaves_no_shelf_entry_and_no_answered_prompt(
    monkeypatch, ending
):
    """TASK-33621.18 AC#1-#3, #5, #6 on the stock received path."""
    async with _received_console_case(
        monkeypatch, f"temporary-capture-shelf-{ending}", durable=True
    ) as case:
        session_id = await _temporary_tab(case)
        await _turn_capture_on(case, session_id)
        sent = "Answer me once"
        await _send_draft(case, sent)
        assert await _until(lambda: _paused_for_capture(case, session_id), 60), (
            case.controller.run_state_for(session_id),
            case.store.preparation_for_session(session_id),
        )
        send_without = case.console.query_one("#console-trace-send-without", Button)
        assert await _until(
            lambda: send_without.display and not send_without.disabled, 10
        )
        composer = case.console._console_composer_or_none()
        runtime = case.console._console_runtime()
        # The live precondition: a composer send keeps its text until accepted.
        assert composer.draft_text() == sent
        # The refused send has left the runtime's intake custody, which is
        # when dev recorded its unsent turn (the shelf then shows it).
        assert await _until(
            lambda: all(
                row.session_id != session_id for row in runtime._turn_custody.values()
            ),
            10,
        )
        # AC#1: the card owns this pause; the shelf offers no second entry.
        # The runtime keeps the turn, held off the shelf, for the card's Cancel.
        assert [entry.draft for entry in _unsent_turns(runtime, session_id)] == [sent]
        assert runtime.recoveries_for_session(session_id) == ()
        assert not _shelf_offers_unsent_turn(case.console)
        session = case.console._session
        if ending == "moved on":  # Up, while the send waits on its card.
            composer._prompt_history.stash_draft(sent)
            composer._history_index = -1
            composer.load_draft("older prompt")
            session._sync_console_session_draft()
        else:  # As if the sent text was a recalled prompt, with another edited.
            composer._history_index, composer._recall_edits = -1, {-2: "edited"}
        if ending == "interrupted":  # The card's worker ends after acceptance.
            dispatch = session._read_trace_recovery_dispatch()

            async def cut_short(*args, **kwargs):
                await dispatch(*args, **kwargs)
                raise asyncio.CancelledError

            session._read_trace_recovery_dispatch = lambda: cut_short

        send_without.press()

        assert await _until(lambda: _replied(case, session_id), 60), (
            case.controller.run_state_for(session_id)
        )
        assert len(case.provider_calls) == 1
        # AC#2/#3: nothing left to restore once the turn was answered (the
        # card's action settles it when its send returns, just after the reply).
        assert await _until(lambda: _unsent_turns(runtime, session_id) == [], 10), (
            _unsent_turns(runtime, session_id)
        )
        assert runtime.recoveries_for_session(session_id) == ()
        assert await _until(lambda: not _shelf_offers_unsent_turn(case.console), 5)
        # AC#6: and the composer no longer holds the answered prompt.
        if ending == "moved on":  # Down does not bring it back either.
            assert composer.draft_text() == "older prompt"
            await composer._move_history(1)
        assert await _until(lambda: composer.draft_text() == "", 5), (
            composer.draft_text()
        )
        assert await _until(lambda: case.store.session_draft(session_id) == "", 5)
        assert composer._history_index == 0
        assert not {sent, "edited"} & set(composer._recall_edits.values())


@pytest.mark.parametrize("entry", ["composer", "voice"])
async def test_cancel_on_a_capture_pause_gives_back_the_message_and_its_image(
    monkeypatch, entry
):
    """TASK-33621.18 review: the card's Cancel must lose nothing.

    The runtime's unsent turn is the only thing holding the send's staged
    image, and the text of a send that never sat in the composer (the voice
    handoff, ``submit_accepted_voice_turn``, admits its transcript straight
    into custody). Keeping the turn off the shelf by not recording it at all
    meant Cancel returned neither: the image was gone with no Restore.
    """
    from tldw_chatbook.Chat import attachment_core
    from tldw_chatbook.Chat import console_chat_controller as controller_module

    monkeypatch.setattr(attachment_core, "vision_block_reason", lambda *a, **k: None)
    monkeypatch.setattr(controller_module, "vision_block_reason", lambda *a, **k: None)
    async with _received_console_case(
        monkeypatch, f"temporary-capture-cancel-{entry}", durable=True
    ) as case:
        session_id = await _temporary_tab(case)
        await _turn_capture_on(case, session_id)
        store, runtime = case.store, case.console._console_runtime()
        composer = case.console._console_composer_or_none()
        image = _pending_image("pic.png", b"\x89PNG\r\n\x1a\n-pic")
        assert store.add_pending_attachment(session_id, image)
        sent = "With a picture"
        if entry == "composer":
            await _send_draft(case, sent)
        else:
            assert composer.draft_text() == ""
            # Direct worker capture requires the real lazy sources to be ready.
            app = bound_app(case.controller)
            trust = await app.ensure_local_skill_trust_service()
            assert app.local_skills_service.trust_service is trust
            runtime.accept_turn(
                ConsoleTurnCustodyRequest(
                    turn_id=str(uuid4()),
                    session_id=session_id,
                    draft=sent,
                    draft_revision=store.session_input_snapshot(session_id).draft_revision,
                    configuration=await case.controller.capture_turn_configuration_snapshot(
                        session_id,
                        context_provider=case.console._session._build_console_turn_execution_context,
                    ),
                    attachment_ids=(image.attachment_id,),
                )
            )
        assert await _until(lambda: _paused_for_capture(case, session_id), 15)
        await case.console._sync_native_console_chat_ui()  # draw the card
        # The send took the image with it, and left the turn to its card.
        assert store.pending_attachments(session_id) == []
        assert await _until(
            lambda: all(
                row.session_id != session_id for row in runtime._turn_custody.values()
            ),
            10,
        )
        assert runtime.recoveries_for_session(session_id) == ()
        assert not _shelf_offers_unsent_turn(case.console)
        cancel = case.console.query_one("#console-trace-cancel", Button)
        assert await _until(lambda: cancel.display and not cancel.disabled, 10)
        # A voice turn's text never sat in the composer.
        assert composer.draft_text() == (sent if entry == "composer" else "")

        cancel.press()

        assert await _until(lambda: composer.draft_text() == sent, 10), (
            composer.draft_text()
        )
        assert await _until(
            lambda: [item.display_name for item in store.pending_attachments(session_id)]
            == ["pic.png"],
            10,
        ), store.pending_attachments(session_id)
        assert store.preparation_for_session(session_id) is None
        assert _unsent_turns(runtime, session_id) == []
        assert not _shelf_offers_unsent_turn(case.console)
        assert case.provider_calls == []


async def _replace_with_authored_draft(case, text: str) -> int:
    """Type through the terminal pump, including a fresh identical/empty edit."""
    composer = case.console._console_composer_or_none()
    session_id = case.store.active_session_id
    before = case.store.session_input_snapshot(session_id).draft_revision
    composer.focus()
    assert await _until(lambda: case.host.focused is composer, 5)
    _key(case.host, "ctrl+a")
    _key(case.host, "backspace")
    assert await _until(lambda: composer.draft_text() == "", 5)
    for char in text:
        _key(case.host, char, char)
    assert await _until(
        lambda: (
            composer.draft_text() == text
            and case.store.session_draft(session_id) == text
            and case.store.session_input_snapshot(session_id).draft_revision > before
        ),
        5,
    )
    return case.store.session_input_snapshot(session_id).draft_revision


@pytest.mark.parametrize("action", ["send-without", "save-send"])
async def test_capture_card_send_preserves_newer_identical_authored_draft(
    monkeypatch, action
):
    from tldw_chatbook.Chat import Chat_Functions

    entered, release = threading.Event(), threading.Event()
    async with _received_console_case(
        monkeypatch, f"capture-new-identical-{action}", durable=True
    ) as case:
        reply = Chat_Functions.chat_api_call

        def held_reply(**kwargs):
            entered.set()
            assert release.wait(20), "test did not release the provider"
            return reply(**kwargs)

        monkeypatch.setattr(Chat_Functions, "chat_api_call", held_reply)
        session_id = await _temporary_tab(case)
        await _turn_capture_on(case, session_id)
        sent = "Again"
        await _send_draft(case, sent)
        assert await _until(lambda: _paused_for_capture(case, session_id), 15)
        runtime = case.console._console_runtime()
        assert await _until(lambda: bool(_unsent_turns(runtime, session_id)), 10)
        button = case.console.query_one(f"#console-trace-{action}", Button)
        assert await _until(lambda: button.display and not button.disabled, 10)
        try:
            button.press()
            assert await _until(entered.is_set, 45), (case.controller.run_state_for(session_id), case.store.preparation_for_session(session_id), case.provider_calls)
            revision = await _replace_with_authored_draft(case, sent)
        finally:
            release.set()
        assert await _until(lambda: _replied(case, session_id), 20)
        assert await _until(lambda: _unsent_turns(runtime, session_id) == [], 10)
        composer = case.console._console_composer_or_none()
        assert composer.draft_text() == sent
        assert case.store.session_draft(session_id) == sent
        assert case.store.session_input_snapshot(session_id).draft_revision == revision
        assert len(case.provider_calls) == 1


@pytest.mark.parametrize("new_draft", ["", "Again"])
@pytest.mark.parametrize("edit_time", ["before-cancel", "during-finish"])
async def test_capture_cancel_preserves_newer_draft_and_keeps_original_recoverable(
    monkeypatch, new_draft, edit_time
):
    from tldw_chatbook.Chat import attachment_core
    from tldw_chatbook.Chat import console_chat_controller as controller_module

    monkeypatch.setattr(attachment_core, "vision_block_reason", lambda *a, **k: None)
    monkeypatch.setattr(controller_module, "vision_block_reason", lambda *a, **k: None)
    async with _received_console_case(
        monkeypatch, f"capture-cancel-new-{bool(new_draft)}-{edit_time}", durable=True
    ) as case:
        session_id = await _temporary_tab(case)
        await _turn_capture_on(case, session_id)
        store, runtime = case.store, case.console._console_runtime()
        image = _pending_image("original.png", b"\x89PNG\r\n\x1a\n-original")
        assert store.add_pending_attachment(session_id, image)
        await _send_draft(case, "Again")
        assert await _until(lambda: _paused_for_capture(case, session_id), 15)
        assert await _until(
            lambda: not runtime.has_custodied_turns(session_id), 10
        )
        assert store.pending_attachments(session_id) == []
        revisions = []
        if edit_time == "before-cancel":
            revisions.append(await _replace_with_authored_draft(case, new_draft))
        else:
            finished = case.console._session._read_trace_recovery_finished()

            async def finish_after_edit():
                revisions.append(await _replace_with_authored_draft(case, new_draft))
                await finished()

            monkeypatch.setattr(
                case.console._session, "_read_trace_recovery_finished",
                lambda: finish_after_edit,
            )
        cancel = case.console.query_one("#console-trace-cancel", Button)
        assert await _until(lambda: cancel.display and not cancel.disabled, 10)
        cancel.press()
        assert await _until(lambda: store.preparation_for_session(session_id) is None, 10)
        assert await _until(
            lambda: bool(runtime.recoveries_for_session(session_id))
            or not _unsent_turns(runtime, session_id),
            10,
        )
        assert case.console._console_composer_or_none().draft_text() == new_draft
        assert store.session_draft(session_id) == new_draft
        assert revisions
        assert store.session_input_snapshot(session_id).draft_revision == revisions[-1]
        assert store.pending_attachments(session_id) == []
        recovery, = _unsent_turns(runtime, session_id)
        assert recovery.draft == "Again"
        assert recovery.attachments == (image,)
        assert runtime.recoveries_for_session(session_id)
        assert case.provider_calls == []


async def test_a_temporary_chats_prompts_stay_in_that_chat(monkeypatch):
    """TASK-48345: Up recalls them there, and nothing else ever sees them."""
    async with _received_console_case(
        monkeypatch, "temporary-history", durable=True
    ) as case:
        console, composer = case.console, case.console._console_composer_or_none()
        saved = case.runtime.ensure_prompt_history()
        temporary = await _temporary_tab(case)
        await _send_draft(case, "zebra secret prompt")
        assert await _until(lambda: _replied(case, temporary), 60)

        assert composer.draft_text() == ""
        composer.insert_text("zeb")
        assert composer._ghost_suffix() == "ra secret prompt"
        composer.clear_draft()
        assert composer.recall_history_previous()
        assert await _until(
            lambda: composer.draft_text() == "zebra secret prompt", 5
        )
        composer.clear_draft()

        assert console._session.switch_and_bind(case.session.id)
        composer.clear_draft()
        composer.insert_text("zeb")
        assert composer._ghost_suffix() == ""
        assert console._ensure_console_prompt_history() is saved
        await _send_draft(case, "ordinary prompt")
        assert await _until(
            lambda: saved.entry_texts()[-1:] == ("ordinary prompt",), 60
        )
        assert "zebra" not in saved.path.read_text(encoding="utf-8")


@pytest.mark.parametrize("insertion", ["ghost text", "recall", "undo", "tab click"])
async def test_a_private_prompt_does_not_follow_you_into_a_saved_chat(
    monkeypatch, insertion
):
    """TASK-48345: only what you type while a saved chat opens moves to it."""
    async with _received_console_case(
        monkeypatch, f"opening-{insertion}", durable=True
    ) as case:
        console, composer = case.console, case.console._console_composer_or_none()
        temporary = await _temporary_tab(case)
        await _send_draft(case, "zebra secret prompt")
        assert await _until(lambda: _replied(case, temporary), 60)
        if insertion == "undo":
            composer.insert_text("zeb")
            assert composer.accept_ghost_text()
            composer.clear_draft(record_history=True)
        opening, release = asyncio.Event(), asyncio.Event()

        async def slow_tree(*_args, **_kwargs):
            opening.set()
            await release.wait()
            return {
                "conversation": {"id": "saved", "title": "Saved chat", "version": 1},
                "root_threads": [],
                "messages": [],
            }

        monkeypatch.setattr(workspace, "load_console_conversation_tree", slow_tree)
        resume = asyncio.create_task(
            console._workspace._resume_console_workspace_conversation("saved")
        )
        await asyncio.wait_for(opening.wait(), 10)
        if insertion == "recall":
            assert composer.recall_history_previous()
            assert await _until(lambda: composer.draft_text() != "", 5)
            composer.insert_text("!")
        elif insertion == "undo":
            assert composer.undo()
        else:
            composer.insert_text("zeb")
            assert composer.accept_ghost_text()
            if insertion == "tab click":  # Handled once the opening is done.
                console._session.capture_session_tab_click(case.session.id)
        private = composer.draft_text()
        assert "zebra secret prompt" in private
        release.set()
        assert await resume

        opened = case.store.active_session_id
        assert opened != temporary
        assert composer.draft_text() == case.store.session_draft(opened) == ""
        assert case.store.session_draft(temporary) == private


@pytest.mark.parametrize("ephemeral", [False, True])
async def test_the_unsent_draft_behind_a_recall_survives_a_chat_switch(
    monkeypatch, ephemeral
):
    """Down still brings back what you were typing, and only in its own chat."""
    async with _received_console_case(
        monkeypatch, f"recall-switch-{ephemeral}", durable=True
    ) as case:
        console, composer = case.console, case.console._console_composer_or_none()
        case.probe.release.set()
        await case.runtime.ensure_prompt_history().append("older prompt")
        first = case.session.id
        second = case.store.create_session(title="Second", ephemeral=ephemeral).id
        for session_id in (first, second):
            console._session.switch_and_bind(session_id)
            composer.load_draft(f"unsent in {session_id}")
            assert composer.recall_history_previous()
            assert await _until(lambda: composer.draft_text() == "older prompt", 5)
        for session_id in (first, second):
            console._session.switch_and_bind(session_id)
            assert composer.draft_text() == "older prompt"
            assert composer.recall_history_next()
            assert await _until(
                lambda: composer.draft_text() == f"unsent in {session_id}", 5
            )
        case.store.close_session(second)
        console._session._sync_console_session_draft()
        assert second not in console._console_undo_histories


async def test_text_typed_after_a_failed_open_does_not_move_to_the_next_chat(
    monkeypatch,
):
    async with _received_console_case(
        monkeypatch, "temporary-failed-open", durable=True
    ) as case:
        console, composer = case.console, case.console._console_composer_or_none()
        before = case.store.session_draft(case.session.id)
        temporary = await _temporary_tab(case)

        async def missing(*_args, **_kwargs):
            return None

        monkeypatch.setattr(workspace, "load_console_conversation_tree", missing)
        resume = console._workspace._resume_console_workspace_conversation
        assert await resume("missing") is False
        composer.insert_text("typed in the temporary chat")
        case.store.close_session(temporary)
        console._session._sync_console_session_draft()
        assert case.store.active_session_id == case.session.id
        assert composer.draft_text() == before


async def test_an_open_that_ends_keeps_what_was_typed_for_another_new_chat(
    monkeypatch,
):
    """A handoff's chat is created during an open; its draft swap comes later."""
    async with _received_console_case(
        monkeypatch, "handoff-during-open", durable=True
    ) as case:
        console, composer = case.console, case.console._console_composer_or_none()
        before = composer.draft_text()
        with console._session.conversation_activation_window():
            console._session._capture_console_draft_switch_snapshot()
            handoff = case.store.create_session(title="Handoff").id
            composer.insert_text("typed for the new chat")
        console._session._sync_console_session_draft()
        assert case.store.active_session_id == handoff
        assert composer.draft_text() == "typed for the new chat"
        assert case.store.session_draft(case.session.id) == before


async def test_accepting_a_picture_keeps_the_text_typed_after_it(monkeypatch):
    """Down still reaches a draft begun, then stashed by a recall, mid-send."""
    async with _received_console_case(
        monkeypatch, "picture-then-text", durable=True
    ) as case:
        composer = case.console._console_composer_or_none()
        await case.runtime.ensure_prompt_history().append("older prompt")
        assert case.store.add_pending_attachment(
            case.session.id, _pending_image("diagram.png", b"\x89PNG")
        )
        composer.load_draft("")
        composer.focus()
        _send(case, "enter")
        assert await _until(case.probe.entered.is_set, 60)
        composer.insert_text("my next message")
        await composer._move_history(-1)
        assert composer.draft_text() == "older prompt"
        case.probe.release.set()
        assert await _until(lambda: _replied(case, case.session.id), 120)
        assert composer.draft_text() == "older prompt"
        await composer._move_history(1)
        assert composer.draft_text() == "my next message"


async def test_a_second_tab_click_does_not_release_a_temporary_chats_prompt(
    monkeypatch,
):
    """Each queued press knows what was private when its own click came."""
    async with _received_console_case(
        monkeypatch, "temporary-two-clicks", durable=True
    ) as case:
        console, composer = case.console, case.console._console_composer_or_none()
        temporary = await _temporary_tab(case)
        await _send_draft(case, "zebra secret prompt")
        assert await _until(lambda: _replied(case, temporary), 120)
        saved = case.session.id
        before = case.store.session_draft(saved)
        first = console._session.capture_session_tab_click(saved)
        composer.insert_text("zeb")
        assert composer.accept_ghost_text()
        console._session.capture_session_tab_click(saved)
        await console._session._activate_native_console_session(
            saved, click_record=first
        )
        assert composer.draft_text() == case.store.session_draft(saved) == before
        assert case.store.session_draft(temporary) == "zebra secret prompt"


async def test_a_temporary_prompt_recorded_meanwhile_keeps_the_recalled_draft(
    monkeypatch,
):
    async with _received_console_case(
        monkeypatch, "temporary-late-record", durable=True
    ) as case:
        composer = case.console._console_composer_or_none()
        await _temporary_tab(case)
        await composer._prompt_history.append("older prompt")
        composer.load_draft("my unsent draft")
        await composer._move_history(-1)
        await composer._prompt_history.append("queued prompt sent now")
        await composer._move_history(1)
        assert composer.draft_text() == "my unsent draft"


async def test_a_command_that_ran_ends_its_recall(monkeypatch):
    async with _received_console_case(
        monkeypatch, "recalled-command", durable=True
    ) as case:
        composer = case.console._console_composer_or_none()
        for prompt in ("older prompt", "/help prefill"):
            await case.runtime.ensure_prompt_history().append(prompt)
        composer.load_draft("")
        composer.focus()
        assert await _until(lambda: case.host.focused is composer, 5)
        await composer._move_history(-1)
        assert composer.draft_text() == "/help prefill"
        _send(case, "enter")
        assert await _until(lambda: composer.draft_text() == "", 60)
        assert composer._history_index == 0  # The next Up is the newest prompt.


async def test_dictation_into_a_hidden_chat_keeps_its_recalled_draft(monkeypatch):
    async with _received_console_case(
        monkeypatch, "dictated-while-hidden", durable=True
    ) as case:
        console, composer = case.console, case.console._console_composer_or_none()
        await case.runtime.ensure_prompt_history().append("older prompt")
        first = case.session.id
        second = case.store.create_session(title="Second").id
        console._session.switch_and_bind(first)
        composer.load_draft("my unsent draft")
        await composer._move_history(-1)
        console._session.switch_and_bind(second)
        console._dictation._insert_console_dictation(
            origin_session_id=first, transcript="dictated words"
        )
        console._session.switch_and_bind(first)
        assert composer.draft_text() == "older prompt dictated words"
        assert not composer.undo()
        await composer._move_history(1)
        assert composer.draft_text() == "my unsent draft"


async def test_the_unsent_draft_behind_a_recall_survives_a_rebuilt_console(tmp_path):
    """Changing between local and server mode mounts a new Console screen."""
    app = _build_manually_mounted_console_app()
    _attach_real_dbs(app, tmp_path)
    _configure_native_ready_console(app)
    async with app.run_test(size=(160, 48)) as pilot:
        console = ChatScreen(app)
        await app.push_screen(console)
        app.current_tab = "chat"
        await _wait_for_selector(console, pilot, "#console-native-composer")
        store, composer = console._console_chat_store, console._console_composer_or_none()
        await console._ensure_console_prompt_history().append("older prompt")
        hidden = store.active_session_id
        shown = store.create_session(title="Temporary", ephemeral=True).id
        for session_id in (hidden, shown):
            console._session.switch_and_bind(session_id)
            composer.load_draft(f"unsent in {session_id}")
            await composer._move_history(-1)
        await app.handle_screen_navigation(NavigateToScreen("library"))
        await app.handle_screen_navigation(NavigateToScreen("chat"))
        rebuilt = app.screen
        assert rebuilt is not console and rebuilt._console_chat_store is store
        await _wait_for_selector(rebuilt, pilot, "#console-native-composer")
        composer = rebuilt._console_composer_or_none()
        for session_id in (shown, hidden):
            rebuilt._session.switch_and_bind(session_id)
            assert composer.draft_text() == "older prompt"
            await composer._move_history(1)
            assert composer.draft_text() == f"unsent in {session_id}"


async def test_showing_the_same_console_again_drops_the_kept_recall(tmp_path):
    """It still has its own; a stale copy could bring back a sent draft."""
    app = _build_manually_mounted_console_app()
    _attach_real_dbs(app, tmp_path)
    _configure_native_ready_console(app)
    async with app.run_test(size=(160, 48)) as pilot:
        console = ChatScreen(app)
        await app.push_screen(console)
        app.current_tab = "chat"
        await _wait_for_selector(console, pilot, "#console-native-composer")
        composer = console._console_composer_or_none()
        assert await _until(lambda: console._console_attach_reconciled, 60)
        await console._ensure_console_prompt_history().append("older prompt")
        composer.load_draft("my unsent draft")
        await composer._move_history(-1)
        console.save_state()
        row = console._console_chat_store.sessions()[0]
        assert row.composer_recall is not None
        await app.push_screen(ModalScreen())
        await pilot.pause()
        app.pop_screen()
        assert await _until(lambda: row.composer_recall is None, 60)
        await composer._move_history(1)
        assert composer.draft_text() == "my unsent draft"
