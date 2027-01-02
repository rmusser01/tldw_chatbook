"""TASK-57812: Stop works when the database refuses to save the stopped reply.

The refused write raised into the Stop key and the Stop button, which closed
the app, and the reply stayed streaming. A sent message, Continue, Regenerate
and Edit & resend have a recovery card for this. Retry of a failed reply and a
reply the app starts itself have none: they now stop on screen, and the next
send in the chat saves them before it reads the saved rows.

The controller, agent bridge, store and SQLite files are real, and a second
connection really locks the database. Only the provider's replies are scripted.
"""

from __future__ import annotations

import asyncio
import contextlib
import sqlite3
import threading
from functools import partial
from types import SimpleNamespace

import pytest

from Tests.Chat.console_controller_factory import bind_runtime_app
from Tests.Chat.test_console_fleet_wake import (
    _close_controller_rig,
    _controller_rig,
    _drain,
    _survivor,
    _terminal_subagent_run,
)
from Tests.Chat.test_console_fleet_wake import _settle as _settle_within
from Tests.Chat.test_console_trace_action_calls import (
    _act,
    _console,
    _failed_turn,
    _last,
)
from Tests.private_profile import private_profile_test
from tldw_chatbook.Chat.chat_conversation_service import ChatConversationService
from tldw_chatbook.Chat.console_chat_models import (
    ConsoleLifecycleRevisionChanged,
    ConsoleRunStatus,
)
from tldw_chatbook.Chat.console_conversation_hydration import hydrate_console_session
from tldw_chatbook.Chat.console_message_delete import (
    delete_subtree_for_undo,
    restore_deleted_subtree,
)
from tldw_chatbook.Chat.console_pre_provider_stop import (
    STOP_CHANGED_COPY,
    STOP_DELETED_COPY,
    STOP_NOT_SAVED_COPY,
    USER_STOP_RECORD,
    save_stopped_replies,
)
from tldw_chatbook.Chat.console_runtime import ConsoleRuntime
from tldw_chatbook.Chat.console_turn_preparation import ConsoleTurnPreparationState
from tldw_chatbook.Provider_Contract.thinking_blocks import (
    DisplayableThinkingBlock,
    ThinkingEnvelope,
    dump_thinking_blocks_json,
)

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.bootstrap_profile,
    pytest.mark.usefixtures("shut_down_console_controllers"),
]
# On a loaded machine a reply can need more than the helper's 5 seconds to start.
_settle = partial(_settle_within, seconds=30)


class _Lock:
    """Another program's write lock on the chat database."""

    def __init__(self, db):
        db.get_connection().execute("PRAGMA busy_timeout = 50")
        self.other = sqlite3.connect(db.db_path, check_same_thread=False)

    def take(self):
        self.other.execute("BEGIN IMMEDIATE")

    def release(self):
        self.other.rollback()


@contextlib.asynccontextmanager
async def _streaming(
    tmp_path, monkeypatch, press, *, plain_path=False, retry=True, failed_text=""
):
    """Yield a chat whose reply showed "Partial text" when ``press`` ran.

    ``failed_text`` is what the failed attempt had shown and saved.

    ``pressed`` holds what ``press`` returned or raised. The database is locked
    from just before the press until the test releases it.
    """
    replies = []
    async with _console(
        tmp_path,
        monkeypatch,
        project=False,
        hosted=True,
        plain_path=plain_path,
        replies=replies,
        response_mode="stream",
    ) as app:
        failed = await _failed_turn(app, replies)
        if failed_text:
            live = app.store._message_or_raise(failed.id)
            version = app.db.get_message_by_id(live.persisted_message_id)["version"]
            app.db.update_message(
                live.persisted_message_id, {"content": failed_text}, version
            )
            app.store._apply_terminal_fields_from_row(
                live, app.db.get_message_by_id(live.persisted_message_id)
            )
        app.lock, app.pressed, app.done = _Lock(app.db), [], threading.Event()
        app.rows = len(app.store.messages_for_session(app.session.id))
        real, loop = app.gateway._chat_api_call_fn, asyncio.get_running_loop()

        async def on_loop():
            await _settle(lambda: bool(_last(app, "assistant").content), seconds=15)
            app.lock.take()
            try:
                done = press(app)
                app.pressed.append(await done if asyncio.iscoroutine(done) else done)
            except Exception as error:  # noqa: BLE001 -- the test reads it
                app.pressed.append(error)
            app.done.set()

        def chunks():
            yield 'data: {"choices":[{"delta":{"content":"Partial text"}}]}'
            asyncio.run_coroutine_threadsafe(on_loop(), loop)
            app.done.wait(20)
            yield "data: [DONE]"

        def handler(*_args, **_kwargs):
            monkeypatch.setattr(app.gateway, "_chat_api_call_fn", real)
            return chunks()

        monkeypatch.setattr(app.gateway, "_chat_api_call_fn", handler)
        try:
            app.result = (
                await app.controller.retry_message(failed.id)
                if retry
                else await app.controller.submit_draft(
                    "Again?", session_id=app.session.id
                )
            )
            assert await _settle(app.done.is_set)
            yield app
        finally:
            app.done.set()
            app.lock.other.close()


def _stop(app):
    return app.controller.stop_active_run()


def _status(app):
    return app.controller.run_state_for(app.session.id).status


def _said(app):
    """What the chat was told since the press, oldest first."""
    rows = app.store.messages_for_session(app.session.id)[app.rows :]
    return [row.content for row in rows if row.role.value == "system"]


def _saved(app, reply):
    row = app.db.get_message_by_id(app.store.get_message(reply.id).persisted_message_id)
    return row["content"]


@pytest.mark.parametrize(
    ("plain_path", "then"),
    [
        (False, "send"),
        (False, "continue"),
        (False, "regenerate"),
        (False, "edit"),
        # The plain path cannot close its trace call under the lock either, and
        # only a send repairs that.
        (True, "send"),
    ],
)
async def test_a_stopped_reply_stays_on_screen_and_the_next_send_saves_it(
    tmp_path, monkeypatch, plain_path, then
):
    async with _streaming(tmp_path, monkeypatch, _stop, plain_path=plain_path) as app:
        assert app.pressed == [True]
        assert _status(app) is ConsoleRunStatus.STOPPED
        reply = _last(app, "assistant")
        assert (reply.status, reply.content) == ("stopped", "Partial text")
        assert _said(app) == [STOP_NOT_SAVED_COPY, USER_STOP_RECORD]
        assert _saved(app, reply) == ""
        app.lock.release()

        for action in dict.fromkeys((then, "send")):
            result = await (
                app.controller.submit_draft("Next", session_id=app.session.id)
                if action == "send"
                else _act(app, action)
            )
            assert result.accepted, result.visible_copy
            assert _status(app) is ConsoleRunStatus.COMPLETED
            sent = [str(row["content"]) for row in app.wire()]
            assert "" not in sent
            # Regenerate and Edit & resend leave the stopped reply's branch.
            assert ("Partial text" in sent) is (then in {"send", "continue"})

        assert _saved(app, reply) == "Partial text"
        assert not app.controller._unsaved_stopped_replies


async def test_a_later_save_waits_off_the_event_loop_and_is_tried_again(
    tmp_path, monkeypatch
):
    async with _streaming(tmp_path, monkeypatch, _stop) as app:
        reply, unsaved = (
            _last(app, "assistant"),
            app.controller._unsaved_stopped_replies,
        )
        app.lock.release()
        real, on_loop = app.store._persist_terminal_generation, []

        def refuse(message, **_kwargs):
            on_loop.append(threading.current_thread() is threading.main_thread())
            raise error

        monkeypatch.setattr(app.store, "_persist_terminal_generation", refuse)
        error = sqlite3.OperationalError("database is locked")
        await save_stopped_replies(app.controller, "another chat")
        assert on_loop == []
        await save_stopped_replies(app.controller, app.session.id)
        assert on_loop == [False]
        assert app.store.get_message(reply.id).content == "Partial text"
        assert unsaved == {reply.id}

        monkeypatch.setattr(app.store, "_persist_terminal_generation", real)
        await save_stopped_replies(app.controller, app.session.id)
        assert _saved(app, reply) == "Partial text"
        assert not unsaved


async def _reopened(app):
    """Close the chat and open it again from its saved rows."""
    settings, conversation = app.session.settings, app.session.persisted_conversation_id
    app.store.close_session(app.session.id)
    app.session = await hydrate_console_session(
        app=SimpleNamespace(chachanotes_db=app.db),
        store=app.store,
        conversation_id=conversation,
        tree=ChatConversationService(app.db).get_conversation_tree(
            conversation, root_limit=100, depth_cap=100
        ),
        settings=settings,
        target_workspace_id="project-trace",
    )


@pytest.mark.parametrize("failed_text", ["", "First try"])
@pytest.mark.parametrize("elsewhere", ["edited", "deleted", "rated"])
async def test_a_stopped_reply_changed_elsewhere_is_not_written_over(
    tmp_path, monkeypatch, elsewhere, failed_text
):
    """The text that a failed first try saved is not another writer's text."""
    async with _streaming(
        tmp_path, monkeypatch, _stop, failed_text=failed_text
    ) as app:
        reply = _last(app, "assistant")
        app.lock.release()
        saved_id = reply.persisted_message_id
        version = app.db.get_message_by_id(saved_id)["version"]
        if elsewhere == "deleted":
            app.db.soft_delete_message(saved_id, version)
        else:
            change = {"content": "Newer"} if elsewhere == "edited" else {"ranking": 1}
            app.db.update_message(saved_id, change, version)

        # Two sends at once, such as an automatic one and the user's.
        await asyncio.gather(
            *(save_stopped_replies(app.controller, app.session.id) for _ in range(2))
        )

        assert not app.controller._unsaved_stopped_replies
        told = {"edited": [STOP_CHANGED_COPY], "deleted": [STOP_DELETED_COPY]}
        assert _said(app)[2:] == told.get(elsewhere, [])
        if elsewhere == "deleted":
            assert app.store.get_message(reply.id).content == "Partial text"
            await _reopened(app)
        else:
            # A change that brought no text does not cost the stopped text.
            kept = "Newer" if elsewhere == "edited" else "Partial text"
            assert app.store.get_message(reply.id).content == kept
            assert _saved(app, reply) == kept
        for _ in range(2):
            sent = await app.controller.submit_draft("Next", session_id=app.session.id)
            assert sent.accepted, sent.visible_copy
        wire = [str(row["content"]) for row in app.wire()]
        assert ("Partial text" in wire) is (elsewhere == "rated")


@pytest.mark.parametrize("elsewhere", ["thinking", "finished"])
async def test_a_stopped_reply_that_got_no_visible_text_elsewhere_is_given_up(
    tmp_path, monkeypatch, elsewhere
):
    """Another window saved only thinking, or ended the reply without any text."""
    async with _streaming(tmp_path, monkeypatch, _stop) as app:
        saved_id = _last(app, "assistant").persisted_message_id
        app.lock.release()
        column, value = {
            "thinking": (
                "thinking_blocks_json",
                dump_thinking_blocks_json(
                    ThinkingEnvelope(
                        (
                            DisplayableThinkingBlock(
                                block_id="newer",
                                round_ordinal=0,
                                provider="llama.cpp",
                                model="reasoner",
                                protocol="chat_completions",
                                source_format="reasoning_content",
                                status="complete",
                                text="Newer thought",
                            ),
                        )
                    )
                ),
            ),
            "finished": ("assistant_generation_state", "complete"),
        }[elsewhere]
        version = app.db.get_message_by_id(saved_id)["version"]
        assert app.db.update_message(saved_id, {column: value}, version)

        await save_stopped_replies(app.controller, app.session.id)

        assert not app.controller._unsaved_stopped_replies
        assert _said(app)[2:] == [STOP_CHANGED_COPY]
        assert app.db.get_message_by_id(saved_id)[column] == value


@contextlib.contextmanager
def _waiting_save(app, monkeypatch):
    """Hold the later save, as a locked database does for up to 15 seconds."""
    started, release = threading.Event(), threading.Event()
    real = app.store._persist_terminal_generation

    def waits(message, **kwargs):
        started.set()
        release.wait(20)
        return real(message, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(app.store, "_persist_terminal_generation", waits)
        try:
            yield started, release
        finally:
            release.set()


async def test_stop_cancels_a_send_that_waits_for_the_save(tmp_path, monkeypatch):
    async with _streaming(tmp_path, monkeypatch, _stop) as app:
        app.lock.release()
        real, asked = app.gateway._chat_api_call_fn, []

        def counted(*args, **kwargs):
            asked.append(kwargs)
            return real(*args, **kwargs)

        monkeypatch.setattr(app.gateway, "_chat_api_call_fn", counted)
        with _waiting_save(app, monkeypatch) as (started, release):
            sending = asyncio.create_task(
                app.controller.submit_draft("Next", session_id=app.session.id)
            )
            assert await _settle(started.is_set)
            assert _stop(app) is True
            release.set()
            await asyncio.wait({sending}, timeout=20)
        assert sending.done()
        assert not asked

        sent = await app.controller.submit_draft("Next", session_id=app.session.id)
        assert sent.accepted, sent.visible_copy
        assert len(asked) == 1


async def test_a_cancelled_retry_of_a_refused_send_can_be_tried_again(
    tmp_path, monkeypatch
):
    async with _streaming(tmp_path, monkeypatch, _stop) as app:
        refused = await app.controller.submit_draft("Next", session_id=app.session.id)
        assert not refused.accepted
        card = app.store.preparation_for_session(app.session.id)
        assert card.state is ConsoleTurnPreparationState.PAUSED
        app.lock.release()

        retry = app.controller._continue_prepared_submission
        with _waiting_save(app, monkeypatch) as (started, release):
            retrying = asyncio.create_task(retry(card.preparation_id))
            assert await _settle(started.is_set)
            assert _stop(app) is True
            release.set()
            await asyncio.wait({retrying}, timeout=20)
        assert retrying.done()
        assert app.store.preparation_for_session(app.session.id).state is card.state

        sent = await retry(card.preparation_id)
        assert sent.accepted, sent.visible_copy
        assert _status(app) is ConsoleRunStatus.COMPLETED


async def test_closing_the_tab_later_saves_the_stopped_reply(tmp_path, monkeypatch):
    async with _streaming(tmp_path, monkeypatch, _stop) as app:
        app.lock.release()
        saved_id = _last(app, "assistant").persisted_message_id
        runtime = ConsoleRuntime(app=None)
        runtime.set_chat_store(app.store)
        bind_runtime_app(app.controller, runtime)
        runtime.set_chat_controller(app.controller)
        impact = app.controller.lifecycle_impact(session_id=app.session.id)

        with _waiting_save(app, monkeypatch) as (started, release):
            closing = asyncio.create_task(
                runtime.close_session(app.session.id, expected_revision=impact.revision)
            )
            assert await _settle(started.is_set)
            _stop(app)  # must not cancel the close
            release.set()
            await closing

        assert app.session.id not in [row.id for row in app.store.sessions()]
        assert app.db.get_message_by_id(saved_id)["content"] == "Partial text"


@pytest.mark.parametrize(
    ("retry", "plain_path", "reads"),
    [(True, True, 1), (True, False, 1), (False, False, 0), (False, False, 1)],
    ids=["retry-plain", "retry-agent", "send", "send-rollback"],
)
async def test_stop_works_when_the_database_cannot_be_read_either(
    tmp_path, monkeypatch, retry, plain_path, reads
):
    def press(app):
        # When only the read after the refused write fails, the store cannot
        # roll back and leaves the reply marked stopped.
        real, readable = app.db.get_message_by_id, [True] * reads

        def unreadable(*args, **kwargs):
            if readable:
                readable.pop()
                return real(*args, **kwargs)
            raise sqlite3.OperationalError("disk I/O error")

        with monkeypatch.context() as patch:
            patch.setattr(app.db, "get_message_by_id", unreadable)
            return _stop(app)

    async with _streaming(
        tmp_path, monkeypatch, press, retry=retry, plain_path=plain_path
    ) as app:
        assert app.pressed == [True]
        reply = _last(app, "assistant")
        app.lock.release()
        if not retry:
            assert _status(app) is ConsoleRunStatus.BLOCKED
            card = app.store.dispatch_recovery_for_session(app.session.id)
            assert card.assistant_message_id == reply.id
            assert not app.controller._unsaved_stopped_replies
            return
        assert _status(app) is ConsoleRunStatus.STOPPED
        assert _said(app) == [STOP_NOT_SAVED_COPY, USER_STOP_RECORD]
        sent = await app.controller.submit_draft("Next", session_id=app.session.id)
        assert sent.accepted, sent.visible_copy
        assert _status(app) is ConsoleRunStatus.COMPLETED
        assert _saved(app, reply) == "Partial text"


async def test_a_deleted_stopped_reply_does_not_hold_up_the_next_send(
    tmp_path, monkeypatch
):
    async with _streaming(tmp_path, monkeypatch, _stop) as app:
        app.lock.release()
        app.store.delete_message(_last(app, "assistant").id)

        sent = await app.controller.submit_draft("Next", session_id=app.session.id)

        assert sent.accepted, sent.visible_copy
        assert "Partial text" not in [row["content"] for row in app.wire()]
        assert not app.controller._unsaved_stopped_replies


async def test_undo_brings_an_unsaved_reply_back_and_it_is_still_saved(
    tmp_path, monkeypatch
):
    async with _streaming(tmp_path, monkeypatch, _stop) as app:
        app.lock.release()
        reply = _last(app, "assistant")
        deleted, _held = delete_subtree_for_undo(app.store, reply.id)
        # What an automatic send does while the Undo choice is still open.
        await save_stopped_replies(app.controller, app.session.id)
        restore_deleted_subtree(app.store, deleted)

        sent = await app.controller.submit_draft("Next", session_id=app.session.id)

        assert sent.accepted, sent.visible_copy
        assert _saved(app, reply) == "Partial text"
        assert "Partial text" in [str(row["content"]) for row in app.wire()]


async def test_a_stop_that_was_saved_says_nothing_when_a_later_step_fails(
    tmp_path, monkeypatch
):
    def press(app):
        app.lock.release()
        save = app.store._persist_terminal_generation

        def save_then_fault(message, **kwargs):
            save(message, **kwargs)
            monkeypatch.setattr(app.store, "_persist_terminal_generation", save)
            raise sqlite3.OperationalError("database is locked")

        monkeypatch.setattr(app.store, "_persist_terminal_generation", save_then_fault)
        return _stop(app)

    async with _streaming(tmp_path, monkeypatch, press) as app:
        reply = _last(app, "assistant")
        assert app.pressed == [True]
        assert _status(app) is ConsoleRunStatus.STOPPED
        assert (reply.status, _saved(app, reply)) == ("stopped", "Partial text")
        assert _said(app) == [USER_STOP_RECORD]


def _unreadable_once_saved(app, patch):
    """Let one save commit, then fail every read: the reply needs a reload."""
    write = app.db.replace_assistant_generation_projection

    def unreadable(*_args, **_kwargs):
        raise sqlite3.OperationalError("disk I/O error")

    def commit(**kwargs):
        version = write(**kwargs)
        patch.setattr(app.db, "get_message_by_id", unreadable)
        patch.setattr(app.store, "_enqueue_sync_v2_message_if_ready", unreadable)
        return version

    patch.setattr(app.db, "replace_assistant_generation_projection", commit)


@pytest.mark.parametrize("later", [False, True], ids=["by-stop", "by-the-next-send"])
@pytest.mark.parametrize("plain_path", [False, True], ids=["agent", "plain"])
async def test_a_reply_saved_but_not_readable_is_left_for_a_reload(
    tmp_path, monkeypatch, plain_path, later
):
    """The text is safe, so the chat promises nothing and only a reload helps."""

    def press(app):
        if later:
            return _stop(app)
        app.lock.release()
        with monkeypatch.context() as patch:
            _unreadable_once_saved(app, patch)
            return _stop(app)

    async with _streaming(tmp_path, monkeypatch, press, plain_path=plain_path) as app:
        assert app.pressed == [True]
        assert _status(app) is ConsoleRunStatus.STOPPED
        reply, queued = (
            _last(app, "assistant"),
            app.controller._unsaved_stopped_replies,
        )
        promised = [STOP_NOT_SAVED_COPY] if later else []
        if later:
            app.lock.release()
            with monkeypatch.context() as patch:
                _unreadable_once_saved(app, patch)
                await save_stopped_replies(app.controller, app.session.id)
        row = app.store._message_or_raise(reply.id)
        assert (row.status, row.generation_projection_quarantined) == ("stopped", True)
        assert _said(app) == [*promised, USER_STOP_RECORD]
        assert not queued
        assert not _stop(app)
        # Closing the tab stops it too; it has ended, so nothing is refused.
        app.controller._mark_stream_stopped(
            reply.id, visible_copy="Closed", must_save=True
        )
        assert _saved(app, reply) == "Partial text"

        app.store.reload_quarantined_generation(reply.id)
        assert app.store.get_message(reply.id).content == "Partial text"
        sent = await app.controller.submit_draft("Next", session_id=app.session.id)
        assert sent.accepted, sent.visible_copy
        assert "Partial text" in [str(wire["content"]) for wire in app.wire()]


async def test_a_sent_message_keeps_its_recovery_card(tmp_path, monkeypatch):
    async with _streaming(tmp_path, monkeypatch, _stop, retry=False) as app:
        assert app.pressed == [True]
        assert _status(app) is ConsoleRunStatus.BLOCKED
        card = app.store.dispatch_recovery_for_session(app.session.id)
        assert card.assistant_message_id == _last(app, "assistant").id
        assert STOP_NOT_SAVED_COPY not in _said(app)


async def test_only_a_completed_close_forgets_an_unsaved_reply(tmp_path, monkeypatch):
    """A refused close keeps the tab, so the next send still saves the reply."""
    async with _streaming(tmp_path, monkeypatch, _stop) as app:
        reply, unsaved = (
            _last(app, "assistant"),
            app.controller._unsaved_stopped_replies,
        )
        runtime = ConsoleRuntime(app=None)
        runtime.set_chat_store(app.store)
        bind_runtime_app(app.controller, runtime)
        runtime.set_chat_controller(app.controller)
        revision = app.controller.lifecycle_impact(session_id=app.session.id).revision

        with pytest.raises(ConsoleLifecycleRevisionChanged):
            await runtime.close_session(app.session.id, expected_revision=revision - 1)
        assert unsaved == {reply.id}

        await runtime.close_session(app.session.id, expected_revision=revision)
        assert app.session.id not in [row.id for row in app.store.sessions()]
        assert not unsaved


async def test_closing_the_tab_still_reports_the_refused_save(tmp_path, monkeypatch):
    """Closing drops the text, so the tab stays until the user asks again."""

    def press(app):
        impact = app.controller.lifecycle_impact(session_id=app.session.id)
        return app.controller.begin_session_close(
            app.session.id, expected_revision=impact.revision
        )

    async with _streaming(tmp_path, monkeypatch, press) as app:
        assert isinstance(app.pressed[0], sqlite3.OperationalError), app.pressed
        assert app.session.id in [row.id for row in app.store.sessions()]
        assert _last(app, "assistant").content == "Partial text"


@private_profile_test
async def test_a_reply_the_app_started_can_be_stopped(tmp_path, monkeypatch, request):
    chacha, _app, runs_db, store, session, gateway, _bridge, controller = (
        _controller_rig(tmp_path)
    )
    gateway.stream_gate = asyncio.Event()
    app = SimpleNamespace(
        store=store, session=session, controller=controller, rows=0, db=chacha
    )
    lock = _Lock(chacha)
    try:
        _parent, run_id = _terminal_subagent_run(runs_db, session.id)
        controller.fleet_wake.on_fleet_drained(
            _drain(session.id, _survivor(run_id, session_id=session.id))
        )
        assert await _settle(lambda: bool(gateway.payloads))
        reply = _last(app, "assistant")
        store.append_stream_chunk(reply.id, "Partial text")
        lock.take()

        assert controller.stop_active_run()

        assert _status(app) is ConsoleRunStatus.STOPPED
        shown = store.get_message(reply.id)
        assert (shown.status, shown.content) == ("stopped", "Partial text")
        assert _said(app)[-2:] == [STOP_NOT_SAVED_COPY, USER_STOP_RECORD]
        gateway.stream_gate.set()
        lock.release()
        assert await _settle(lambda: not controller._active_stream_tasks)
        sent = await controller.submit_draft("Next", session_id=session.id)
        assert sent.accepted, sent.visible_copy
        assert _saved(app, reply) == "Partial text"
        assert _said(app).count(STOP_NOT_SAVED_COPY) == 1
    finally:
        lock.other.close()
        await _close_controller_rig(chacha, runs_db, controller)
