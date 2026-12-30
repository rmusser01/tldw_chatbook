"""TASK-33661: Resend re-runs a broken last Console turn in place.

Every broken shape runs through a real ``ConsoleChatController`` and a
``ConsoleChatStore`` persisted to a real SQLite ChaChaNotes database, and the
restart shapes rebuild the store from that database through the production
hydration path. "In place" is proven three ways: the user message keeps its
id, the new reply parents directly under it with no sibling, and the
database holds exactly one live user row and one live assistant row.
"""

from __future__ import annotations

import asyncio
import inspect
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from Tests.Agents.test_hook_permissions import _approve, _edit, hook_file as _hook_file
from Tests.Chat.test_console_dispatch_recovery import (
    _acceptance,
    _database,
    _insert,
)
from tldw_chatbook.Chat import console_configuration_capture
from tldw_chatbook.Chat.attachment_core import PendingAttachment
from tldw_chatbook.Chat.chat_conversation_service import ChatConversationService
from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
from tldw_chatbook.Chat.console_chat_models import (
    ConsoleChatMessage,
    ConsoleMessageRole,
)
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
from tldw_chatbook.Chat.console_context_policy import ContextCompactionMode, ConsoleContextPolicyOverrides
from tldw_chatbook.Chat.console_session_settings import ConsoleSessionSettings
from tldw_chatbook.Chat.console_conversation_hydration import (
    console_messages_from_conversation_tree,
)
from tldw_chatbook.Chat.console_dispatch_checkpoint import (
    ConsoleEgressClass,
    ConsoleResolvedDestination,
)
from tldw_chatbook.Chat.console_message_actions import left_out_notice
from tldw_chatbook.Chat.console_ephemeral import (
    TemporarySaveRefused,
    holds_temporary_save,
    wait_for_temporary_save,
)
from tldw_chatbook.Chat.console_turn_resend import (
    RESEND_COMPOSER_BUSY_COPY,
    RESEND_NOT_BROKEN_COPY,
    RESEND_STAGED_ATTACHMENTS_COPY,
    CONTINUE_NOT_SENT_COPY,
    is_refused_echo,
    resend_refused_echo,
    resend_target_id,
    resend_turn,
)
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from Tests.Chat.console_controller_factory import bind_runtime_app

# Drives the real controller and store (lessons-testing-evidence.md).
pytestmark = pytest.mark.bootstrap_profile

hook_file = _hook_file

USER = ConsoleMessageRole.USER
ASSISTANT = ConsoleMessageRole.ASSISTANT
SYSTEM = ConsoleMessageRole.SYSTEM
TOOL = ConsoleMessageRole.TOOL
REPLY = "fresh reply"
BLOCKED_COPY = "Provider blocked: select a model"


class _Gateway:
    """Provider double whose behavior the test flips between attempts."""

    def __init__(self, mode: str = "ok") -> None:
        self.mode = mode
        self.emits_thinking = False
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.seen: list[list[dict]] = []
        self.on_stream = None

    async def resolve_for_send(self, _selection):
        if self.mode == "blocked":
            return SimpleNamespace(ready=False, visible_copy=BLOCKED_COPY)
        return SimpleNamespace(
            ready=True,
            provider="llama_cpp",
            model="test-model",
            base_url="http://127.0.0.1:9099",
            visible_copy="",
            may_emit_thinking=self.emits_thinking,
            resolved_destination=ConsoleResolvedDestination(
                provider="llama_cpp",
                model="test-model",
                endpoint_identity="http://127.0.0.1:9099",
                egress_class=ConsoleEgressClass.ON_DEVICE,
            ),
        )

    async def stream_chat(self, _resolution, messages, **_kwargs):
        self.seen.append(list(messages))
        if self.on_stream is not None:
            self.on_stream()
        if self.mode == "error":
            raise RuntimeError("provider exploded")
        if self.mode == "partial-error":
            yield "partial text"
            raise RuntimeError("provider exploded mid-stream")
        if self.mode == "hang":
            self.started.set()
            await self.release.wait()
        if self.mode == "ok":
            yield REPLY


def _slow_reply(gateway: _Gateway, reply: str = REPLY):
    """A reply that shows its first words, then waits for ``release``."""

    async def stream_chat(_resolution, messages, **_kwargs):
        gateway.seen.append(list(messages))
        yield reply[:5]
        await gateway.release.wait()
        yield reply[5:]

    return stream_chat


class _NoThinkingPersistence:
    """Real persistence that cannot round-trip thinking (preflight blocks)."""

    def __init__(self, delegate: ChatPersistenceService) -> None:
        self._delegate = delegate
        self.db = delegate.db

    @staticmethod
    def thinking_round_trip_version() -> int:
        return 0

    def __getattr__(self, name: str):
        return getattr(self._delegate, name)


@pytest.fixture
def databases():
    opened: list[CharactersRAGDB] = []
    yield opened
    for db in reversed(opened):
        db.close()


def _controller(store, gateway) -> ConsoleChatController:
    return ConsoleChatController(
        store=store,
        provider_gateway=gateway,
        provider="llama_cpp",
        model="test-model",
        base_url="http://127.0.0.1:9099",
        agent_runtime_enabled=False,
    )


def _console(tmp_path, databases, mode="ok", *, persistence_wrapper=None):
    db = CharactersRAGDB(tmp_path / "resend.sqlite", client_id="resend-test")
    databases.append(db)
    persistence = ChatPersistenceService(db)
    if persistence_wrapper is not None:
        persistence = persistence_wrapper(persistence)
    store = ConsoleChatStore(persistence=persistence)
    session = store.create_session(title="Resend")
    gateway = _Gateway(mode)
    return SimpleNamespace(
        db=db,
        store=store,
        session_id=session.id,
        gateway=gateway,
        controller=_controller(store, gateway),
    )


def _restart(console) -> SimpleNamespace:
    """Rebuild the session from the database the way a relaunch does."""
    conversation_id = console.store._sessions[
        console.session_id
    ].persisted_conversation_id
    return _restore(console.db, conversation_id)


def _restore(db, conversation_id) -> SimpleNamespace:
    tree = ChatConversationService(db).get_conversation_tree(
        conversation_id, root_limit=100, depth_cap=100
    )
    store = ConsoleChatStore(persistence=ChatPersistenceService(db))
    session = store.restore_persisted_session(
        title="Resend",
        workspace_id=None,
        persisted_conversation_id=conversation_id,
        all_nodes=console_messages_from_conversation_tree(tree, db=db),
        active_leaf_persisted_id=db.get_conversation_active_leaf(conversation_id),
        settings=ConsoleSessionSettings(provider="llama_cpp"),
    )
    gateway = _Gateway("ok")
    return SimpleNamespace(
        db=db,
        store=store,
        session_id=session.id,
        gateway=gateway,
        controller=_controller(store, gateway),
    )


def _path(console) -> list[ConsoleChatMessage]:
    return console.store.messages_for_session(console.session_id)


def _live_db_rows(console) -> list[tuple[str, str | None]]:
    conversation_id = console.store._sessions[
        console.session_id
    ].persisted_conversation_id
    rows = (
        console.db.get_connection()
        .execute(
            "SELECT id, parent_message_id FROM messages "
            "WHERE conversation_id = ? AND deleted = 0",
            (conversation_id,),
        )
        .fetchall()
    )
    return [(row[0], row[1]) for row in rows]


def _assert_resent_in_place(console, user_id: str) -> ConsoleChatMessage:
    """One user row, one fresh reply directly under it, nothing else."""
    path = _path(console)
    assert [(row.role, row.status) for row in path] == [
        (USER, "complete"),
        (ASSISTANT, "complete"),
    ]
    user, reply = path
    assert user.id == user_id
    assert reply.content == REPLY
    assert reply.parent_message_id == user.persisted_message_id
    assert reply.sibling_count == 1
    assert console.store.active_path_message_ids(console.session_id) == [
        user.id,
        reply.id,
    ]
    assert sorted(_live_db_rows(console), key=lambda row: row[1] or "") == [
        (user.persisted_message_id, None),
        (reply.persisted_message_id, user.persisted_message_id),
    ]
    return reply


def _user(console) -> ConsoleChatMessage:
    return next(row for row in _path(console) if row.role is USER)


async def _stopped_empty_turn(console) -> None:
    console.gateway.mode = "hang"
    task = asyncio.create_task(console.controller.submit_draft("hello there"))
    await asyncio.wait_for(console.gateway.started.wait(), 2)
    assert console.controller.stop_active_run() is True
    await asyncio.wait_for(task, 2)
    console.gateway.mode = "ok"


# --- broken-turn detection -------------------------------------------------


def _m(role, *, status="complete", content="x", persisted=True, state=None):
    return ConsoleChatMessage(
        role=role,
        content=content,
        status=status,
        persisted_message_id="p" if persisted else None,
        assistant_generation_state=state,
    )


@pytest.mark.parametrize(
    ("label", "rows", "broken"),
    [
        ("refused echo", [_m(USER, status="failed", persisted=False)], True),
        ("refused echo + block row", [
            _m(USER, status="failed", persisted=False), _m(SYSTEM),
        ], True),
        ("persisted, no reply", [_m(USER)], True),
        ("failed reply", [_m(USER), _m(ASSISTANT, status="failed", content="")], True),
        ("failed partial reply", [_m(USER), _m(ASSISTANT, status="failed")], True),
        ("empty stopped reply", [
            _m(USER), _m(ASSISTANT, status="stopped", content=""), _m(SYSTEM),
        ], True),
        ("restored failed", [_m(USER), _m(ASSISTANT, content="", state="failed")], True),
        ("restored empty stopped", [
            _m(USER), _m(ASSISTANT, content="", state="stopped"),
        ], True),
        ("discarded", [
            _m(USER), _m(ASSISTANT, content="Response discarded.", state="discarded"),
        ], True),
        ("healthy", [_m(USER), _m(ASSISTANT, state="complete")], False),
        ("partial stopped", [_m(USER), _m(ASSISTANT, status="stopped")], False),
        ("streaming", [_m(USER), _m(ASSISTANT, status="streaming", content="")], False),
        ("in-flight echo", [_m(USER, persisted=False)], False),
        ("dispatch recovery owner", [
            _m(USER), _m(ASSISTANT, content="", state="accepted"),
        ], False),
        ("mid-path broken turn", [
            _m(USER), _m(ASSISTANT, status="failed", content=""), _m(SYSTEM),
            _m(USER), _m(ASSISTANT),
        ], False),
        ("no user row", [_m(ASSISTANT, status="failed")], False),
        # Review C1: a Continue chain whose earlier reply has text is healthy
        # history, never "no reply", even when its last reply failed.
        ("continue chain, last failed", [
            _m(USER), _m(ASSISTANT, state="complete"),
            _m(ASSISTANT, status="failed", content="partial text"),
        ], False),
        ("continue chain, restored failed", [
            _m(USER), _m(ASSISTANT, state="complete"),
            _m(ASSISTANT, content="partial text", state="failed"),
        ], False),
        # Review I1: tool output is a partial reply.
        ("stopped agent turn with tool output", [
            _m(USER), _m(ASSISTANT, status="stopped", content=""),
            _m(TOOL, content="read_file -> 3 lines"), _m(SYSTEM),
        ], False),
        ("tool output, no reply", [
            _m(USER), _m(TOOL, content="read_file -> 3 lines"),
        ], False),
        # Qodo #2: any tool output keeps the turn partial, whatever the reply.
        ("failed reply with tool output", [
            _m(USER), _m(ASSISTANT, status="failed", content=""),
            _m(TOOL, content="read_file -> 3 lines"), _m(SYSTEM),
        ], False),
        ("restored failed reply with tool output", [
            _m(USER), _m(ASSISTANT, content="", state="failed"),
            _m(TOOL, content="read_file -> 3 lines"),
        ], False),
        # Qodo #4: a restored failed reply with text is partial (Continue).
        ("restored failed reply with text", [
            _m(USER), _m(ASSISTANT, content="partial text", state="failed"),
        ], False),
    ],
)
def test_resend_target_is_the_last_user_row_of_a_broken_turn_only(label, rows, broken):
    expected = (
        next(row.id for row in reversed(rows) if row.role is USER) if broken else None
    )
    assert resend_target_id(rows) == expected, label


# --- each broken shape, real controller + SQLite ---------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["error", "empty", "partial-error"])
async def test_resend_retries_a_failed_reply_in_place(tmp_path, databases, mode):
    console = _console(tmp_path, databases, mode)
    await console.controller.submit_draft("hello there")
    user = _user(console)
    failed = _path(console)[1]
    assert failed.status == "failed"
    assert resend_target_id(_path(console)) == user.id
    console.gateway.mode = "ok"

    result = await resend_turn(console.controller, user.id)

    assert result.accepted
    reply = _assert_resent_in_place(console, user.id)
    # Retried in place: the same assistant row, not a new one.
    assert reply.id == failed.id
    assert resend_target_id(_path(console)) is None


@pytest.mark.asyncio
async def test_resend_replaces_an_empty_stopped_reply(tmp_path, databases):
    console = _console(tmp_path, databases)
    await _stopped_empty_turn(console)
    user = _user(console)
    assert [row.role for row in _path(console)] == [USER, ASSISTANT, SYSTEM]
    assert resend_target_id(_path(console)) == user.id

    result = await resend_turn(console.controller, user.id)

    assert result.accepted
    _assert_resent_in_place(console, user.id)


@pytest.mark.asyncio
async def test_resend_after_restart_replaces_a_restored_failed_reply(
    tmp_path, databases
):
    console = _console(tmp_path, databases, "error")
    await console.controller.submit_draft("hello there")
    restarted = _restart(console)
    user = _user(restarted)
    restored = _path(restarted)[1]
    assert (restored.status, restored.assistant_generation_state) == (
        "complete",
        "failed",
    )

    result = await resend_turn(restarted.controller, user.id)

    assert result.accepted
    _assert_resent_in_place(restarted, user.id)


@pytest.mark.asyncio
async def test_resend_after_restart_answers_a_user_message_with_no_reply(
    tmp_path, databases
):
    console = _console(tmp_path, databases)
    await console.controller.submit_draft("hello there")
    console.store.delete_message(_path(console)[1].id)
    restarted = _restart(console)
    user = _user(restarted)
    assert [row.role for row in _path(restarted)] == [USER]
    assert resend_target_id(_path(restarted)) == user.id

    result = await resend_turn(restarted.controller, user.id)

    assert result.accepted
    _assert_resent_in_place(restarted, user.id)


@pytest.mark.asyncio
@pytest.mark.parametrize("relaunch", [False, True])
async def test_resend_after_a_discarded_dispatch_recovery(
    tmp_path, databases, relaunch
):
    db, conversation_id, repository = _database(tmp_path / "discard.sqlite")
    databases.append(db)
    _insert(db, repository, _acceptance(conversation_id))
    # TASK-33662: restored through the production hydration (fresh native
    # ids), not ``_restored_store``, whose native ids equal the persisted ids.
    console = _restore(db, conversation_id)
    assert resend_target_id(_path(console)) is None
    discarded = await console.controller.discard_dispatch_recovery(console.session_id)
    assert discarded.accepted, discarded.visible_copy
    if relaunch:
        console = _restore(db, conversation_id)
    user = _user(console)
    assert _path(console)[1].assistant_generation_state == "discarded"
    assert resend_target_id(_path(console)) == user.id

    result = await resend_turn(console.controller, user.id)

    assert result.accepted
    _assert_resent_in_place(console, user.id)


class _Recoveries:
    """The runtime's unsent-turn recovery surface (``ConsoleRuntime``)."""

    def __init__(self, *entries) -> None:
        self.entries = list(entries)
        self.discarded: list[str] = []

    def recoveries_for_session(self, _session_id):
        return tuple(self.entries)

    def discard_turn_recovery(self, turn_id):
        self.discarded.append(turn_id)
        self.entries = [entry for entry in self.entries if entry.turn_id != turn_id]
        return True


class _Composer:
    def __init__(self, text: str = "") -> None:
        self.text = text
        self.captures: list[object] = []

    def draft_text(self) -> str:
        return self.text

    def capture_draft_for_send(self):
        stash = SimpleNamespace(text=self.text)
        self.captures.append(stash)
        return stash

    def load_draft(self, text: str) -> None:
        self.text = text


def _echo_resender(console, *, runtime=None, composer=None, dispatched=None):
    async def dispatch(draft, stash, session_id):
        if dispatched is not None:
            dispatched.append((draft, stash))
        result = await console.controller.submit_draft(draft, session_id=session_id)
        return result.accepted

    return lambda echo: resend_refused_echo(
        echo,
        store=console.store,
        runtime=runtime,
        composer=composer,
        dispatch=dispatch,
    )


@pytest.mark.asyncio
async def test_resend_re_sends_a_refused_echo_as_one_user_message(
    tmp_path, databases
):
    console = _console(tmp_path, databases, "blocked")
    await console.controller.submit_draft("hello there")
    echo = _user(console)
    assert (echo.status, echo.persisted_message_id) == ("failed", None)
    assert [row.role for row in _path(console)] == [USER, SYSTEM]
    console.gateway.mode = "ok"

    result = await resend_turn(
        console.controller, echo.id, resend_echo=_echo_resender(console)
    )

    assert result.accepted
    path = _path(console)
    assert [(row.role, row.status, row.content) for row in path] == [
        (USER, "complete", "hello there"),
        (ASSISTANT, "complete", REPLY),
    ]
    assert path[0].persisted_message_id is not None
    assert path[1].parent_message_id == path[0].persisted_message_id
    assert len(_live_db_rows(console)) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("chat_goes_on", [False, True], ids=["last", "middle"])
async def test_saving_a_temporary_chat_leaves_its_refused_question_out(
    tmp_path, databases, chat_goes_on
):
    """A restore loads every saved row as sent, so a refused one is not saved."""
    console = _console(tmp_path, databases)
    store = console.store
    session = store.create_session(title="Temporary", ephemeral=True)
    console.session_id = session.id
    await console.controller.submit_draft("hello there")
    console.gateway.mode = "blocked"
    refused = await console.controller.submit_draft("refused question")
    assert not refused.accepted
    console.gateway.mode = "ok"
    # The note that says why is saved, like every note in a temporary chat.
    kept = ["hello there", REPLY, BLOCKED_COPY]
    if chat_goes_on:
        assert (await console.controller.submit_draft("next question")).accepted
        kept += ["next question", REPLY]
    shown = [(row.id, row.content, row.status) for row in _path(console)]

    await asyncio.sleep(0)  # a save is refused until the turn is over
    assert store.promote_ephemeral_session(session.id)

    # On screen nothing moves: the question stays, still failed and resendable.
    path = _path(console)
    assert [(row.id, row.content, row.status) for row in path] == shown
    assert [row.content for row in path if is_refused_echo(row)] == ["refused question"]
    # Every saved row hangs under the saved row before it.
    saved = [row for row in path if row.persisted_message_id is not None]
    assert [row.content for row in saved] == kept
    parents = [None, *(row.persisted_message_id for row in saved[:-1])]
    assert [row.parent_message_id for row in saved] == parents
    assert dict(_live_db_rows(console)) == {
        row.persisted_message_id: parent for row, parent in zip(saved, parents)
    }

    restored = _restart(console)
    assert [row.content for row in _path(restored)] == kept
    reply = [row for row in _path(restored) if row.role is ASSISTANT][-1]
    result = await restored.controller.continue_from_message(reply.id)
    assert result.accepted, result.visible_copy
    assert (await restored.controller.submit_draft("after restart")).accepted
    assert len(restored.gateway.seen) == 2
    assert "refused question" not in str(restored.gateway.seen)


def test_a_summary_that_ends_at_a_refused_question_is_saved_with_the_row_above(
    tmp_path, databases
):
    console = _console(tmp_path, databases)
    store = console.store
    session = store.create_session(title="Temporary", ephemeral=True)
    store.append_message(session.id, role=USER, content="hello")
    reply = store.append_message(session.id, role=ASSISTANT, content="hi")
    refused = store.append_message(session.id, role=USER, content="refused")
    store.mark_message_send_blocked(refused.id)
    store.set_session_context_summary(session.id, "greeting", refused.id)

    conversation_id = store.promote_ephemeral_session(session.id)

    saved_reply = store.get_message(reply.id).persisted_message_id
    assert saved_reply is not None
    assert console.db.get_conversation_context_summary(conversation_id) == (
        "greeting",
        saved_reply,
    )


@pytest.mark.asyncio
async def test_a_question_refused_after_its_turn_was_accepted_is_saved(
    tmp_path, databases, monkeypatch
):
    """The folder picker's Cancel comes after the turn's attempt was recorded.
    A saved chat keeps such a question, and the attempt cannot be saved without it."""
    console = _console(tmp_path, databases)
    store, controller = console.store, console.controller
    session = store.create_session(title="Temporary", ephemeral=True)
    console.session_id = session.id
    await controller.submit_draft("hello there")

    async def cancelled(**kwargs):
        return controller._refuse_turn_for_project_setup(
            kwargs["assistant_message_id"], session.id, "project_binding_required"
        )

    monkeypatch.setattr(controller, "_run_direct_provider_reply", cancelled)
    refused = await controller.submit_draft("cancelled question")
    assert not refused.accepted
    question = next(r for r in _path(console) if r.content == "cancelled question")
    assert is_refused_echo(question)

    await asyncio.sleep(0)  # a save is refused until the turn is over
    assert store.promote_ephemeral_session(session.id)

    question = store.get_message(question.id)
    owners = console.db.get_connection().execute(
        "SELECT user_message_id FROM console_prompt_mixin_attempts"
    )
    assert question.persisted_message_id in {row[0] for row in owners}
    assert left_out_notice(store, session.id) == ""


@pytest.mark.asyncio
@pytest.mark.parametrize("draft", ["new question", "see @missing.txt"])
@pytest.mark.parametrize("accepted", [False, True], ids=["refused", "accepted"])
async def test_a_temporary_chat_saved_while_a_send_is_checked(
    tmp_path, databases, monkeypatch, accepted, draft
):
    """The question is saved once its send is accepted, and never before."""
    console = _console(tmp_path, databases)
    store, gateway = console.store, console.gateway
    session = store.create_session(title="Temporary", ephemeral=True)
    console.session_id = session.id
    assert (await console.controller.submit_draft("hello there")).accepted
    resolve, checking, checked = gateway.resolve_for_send, gateway.started, gateway.release

    async def slow_check(selection):
        checking.set()
        await checked.wait()
        return await resolve(selection)

    monkeypatch.setattr(gateway, "resolve_for_send", slow_check)
    sending = asyncio.create_task(console.controller.submit_draft(draft))
    await asyncio.wait_for(checking.wait(), 10)
    # Commands run while a send is checked, and put their notes under the question.
    for note in ("first note", "second note"):
        store.append_message(session.id, role=SYSTEM, content=note)

    assert store.promote_ephemeral_session(session.id)

    assert len(_live_db_rows(console)) == 2
    assert "once its send is accepted" in left_out_notice(store, session.id)
    gateway.mode = "ok" if accepted else "blocked"
    checked.set()
    result = await asyncio.wait_for(sending, 10)
    assert result.accepted is accepted, result.visible_copy
    question = next(row for row in _path(console) if row.content == draft)
    assert is_refused_echo(question) is not accepted
    assert (question.persisted_message_id is not None) is accepted

    restored = _restart(console)
    end = [draft, REPLY] if accepted else []
    assert [row.content for row in _path(restored)] == ["hello there", REPLY, *end]
    reply = [row for row in _path(restored) if row.role is ASSISTANT][-1]
    continued = await restored.controller.continue_from_message(reply.id)
    assert continued.accepted, continued.visible_copy
    assert (await restored.controller.submit_draft("after restart")).accepted
    assert (draft in str(restored.gateway.seen)) is accepted


async def _turn_across_a_save(
    console,
    monkeypatch,
    start,
    *,
    save_fails=False,
    cancel=False,
    in_history=False,
    asks=True,
):
    """Start a turn while the save of its temporary chat writes on its own thread.

    The write goes on once the turn is over, or a second after its question
    appeared (``asks``): a turn that waits for the save never ends before it.
    With ``in_history`` the save starts while the turn records its prompt, which
    is after the turn's first look for a running save.
    """
    store, controller = console.store, console.controller
    write = store.persistence.promote_console_conversation_bundle
    loop, writing, go_on = asyncio.get_running_loop(), asyncio.Event(), threading.Event()

    def slow_write(**kwargs):
        loop.call_soon_threadsafe(writing.set)
        assert go_on.wait(30)
        if save_fails:
            raise RuntimeError("disk full")
        return write(**kwargs)

    monkeypatch.setattr(
        store.persistence, "promote_console_conversation_bundle", slow_write
    )
    saving, record = None, controller._record_prompt_history

    async def save(*_args):
        nonlocal saving
        monkeypatch.setattr(controller, "_record_prompt_history", record)
        saving = asyncio.create_task(
            asyncio.to_thread(store.promote_ephemeral_session, console.session_id)
        )
        await asyncio.wait_for(writing.wait(), 10)

    rows = len(store.messages_for_session(console.session_id))
    if in_history:
        monkeypatch.setattr(controller, "_record_prompt_history", save)
    else:
        await save()
    turn = asyncio.create_task(start())
    await asyncio.wait_for(writing.wait(), 10)
    for _ in range(1000):
        if not asks or len(store.messages_for_session(console.session_id)) > rows:
            break
        await asyncio.sleep(0.01)
    else:
        pytest.fail("the question never appeared")
    await asyncio.wait({turn}, timeout=1)
    if cancel:
        turn.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(turn, 10)
    go_on.set()
    if save_fails:
        with pytest.raises(RuntimeError, match="disk full"):
            await asyncio.wait_for(saving, 10)
    else:
        assert await asyncio.wait_for(saving, 10)
    console.gateway.release.set()
    if cancel:
        return
    result = await asyncio.wait_for(turn, 10)
    assert result.accepted, result.visible_copy


async def _temporary_chat(tmp_path, databases) -> SimpleNamespace:
    console = _console(tmp_path, databases)
    session = console.store.create_session(title="Temporary", ephemeral=True)
    console.session_id = session.id
    assert (await console.controller.submit_draft("hello there")).accepted
    return console


def _assert_restored(restored, *contents: str) -> ConsoleChatMessage:
    """The restored chat shows these rows, each under the row above it."""
    path = _path(restored)
    assert [(row.content, row.status) for row in path] == [
        (content, "complete") for content in contents
    ]
    assert [row.parent_message_id for row in path] == [
        None,
        *(row.persisted_message_id for row in path[:-1]),
    ]
    # Retry and Regenerate read the reply's mix-in attempt.
    reply = next(row for row in reversed(path) if row.role is ASSISTANT)
    attempt = restored.store.persistence.get_conversation_mixin_attempt(
        restored.store._sessions[restored.session_id].persisted_conversation_id,
        assistant_message_id=reply.persisted_message_id,
    )
    assert attempt.status == "recorded"
    return reply


@pytest.mark.asyncio
@pytest.mark.parametrize("deferred", [False, True], ids=["plain", "deferred dispatch"])
@pytest.mark.parametrize("slow", [False, True], ids=["quick reply", "slow reply"])
async def test_a_send_started_while_the_save_is_writing_is_saved(
    tmp_path, databases, monkeypatch, slow, deferred
):
    """The real gateway enters the provider late (``deferred_dispatch_boundary``)."""
    console = await _temporary_chat(tmp_path, databases)
    gateway = console.gateway
    if slow:
        monkeypatch.setattr(gateway, "stream_chat", _slow_reply(gateway))
    if deferred:
        stream = gateway.stream_chat

        async def enter_late(resolution, messages, before_provider_dispatch=None, **kwargs):
            if before_provider_dispatch is not None:
                await before_provider_dispatch()
            async for chunk in stream(resolution, messages, **kwargs):
                yield chunk

        gateway.deferred_dispatch_boundary = True
        monkeypatch.setattr(gateway, "stream_chat", enter_late)

    await _turn_across_a_save(
        console, monkeypatch, lambda: console.controller.submit_draft("new question")
    )

    turns = ["hello there", REPLY, "new question", REPLY]
    assert [row.content for row in _path(console)] == turns
    restored = _restart(console)
    reply = _assert_restored(restored, *turns)
    continued = await restored.controller.continue_from_message(reply.id)
    assert continued.accepted, continued.visible_copy


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["continue_from_message", "regenerate_message"])
async def test_a_replay_started_while_the_save_is_writing_is_saved(
    tmp_path, databases, monkeypatch, action
):
    console = await _temporary_chat(tmp_path, databases)
    reply = _path(console)[-1]
    monkeypatch.setattr(console.gateway, "stream_chat", _slow_reply(console.gateway, "new reply"))

    await _turn_across_a_save(
        console,
        monkeypatch,
        lambda: getattr(console.controller, action)(reply.id),
        asks=False,
    )

    kept = [REPLY] if action == "continue_from_message" else []
    _assert_restored(_restart(console), "hello there", *kept, "new reply")


@pytest.mark.asyncio
async def test_a_send_that_waited_for_a_failed_save_runs_in_the_temporary_chat(
    tmp_path, databases, monkeypatch
):
    console = await _temporary_chat(tmp_path, databases)

    await _turn_across_a_save(
        console,
        monkeypatch,
        lambda: console.controller.submit_draft("new question"),
        save_fails=True,
    )

    assert console.store.session_is_ephemeral(console.session_id)
    assert [row.content for row in _path(console)] == [
        "hello there", REPLY, "new question", REPLY,
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("draft", ["new question", "$new question"])
async def test_a_save_that_starts_while_the_prompt_is_recorded_keeps_the_turn(
    tmp_path, databases, monkeypatch, draft
):
    console = await _temporary_chat(tmp_path, databases)

    await _turn_across_a_save(
        console,
        monkeypatch,
        lambda: console.controller.submit_draft(draft),
        in_history=True,
    )

    _assert_restored(_restart(console), "hello there", REPLY, draft, REPLY)


@pytest.mark.asyncio
@pytest.mark.parametrize("in_history", [False, True], ids=["early", "late"])
@pytest.mark.parametrize("draft", ["cancelled question", "$cancelled question"])
async def test_a_send_cancelled_while_it_waits_for_the_save_was_not_sent(
    tmp_path, databases, monkeypatch, draft, in_history
):
    console = await _temporary_chat(tmp_path, databases)

    await _turn_across_a_save(
        console,
        monkeypatch,
        lambda: console.controller.submit_draft(draft),
        cancel=True,
        in_history=in_history,
    )

    assert not console.store.session_is_ephemeral(console.session_id)
    assert (await console.controller.submit_draft("next question")).accepted
    assert "cancelled question" not in str(console.gateway.seen)
    _assert_restored(_restart(console), "hello there", REPLY, "next question", REPLY)


async def _streaming(console) -> None:
    for _ in range(1000):
        if any(row.status == "streaming" for row in _path(console)):
            return
        await asyncio.sleep(0.01)
    pytest.fail("the reply never started")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "action",
    ["continue_from_message", "regenerate_message", "retry_message", "$new question"],
)
async def test_a_chat_whose_reply_is_running_is_saved_only_after_it(
    tmp_path, databases, monkeypatch, action
):
    """TASK-64713: it came back with a cut-off reply that was shown as complete."""
    console = await _temporary_chat(tmp_path, databases)
    store, controller, gateway = console.store, console.controller, console.gateway
    asked, reply, notes = ["hello there", REPLY], _path(console)[-1], []
    if action == "retry_message":
        gateway.mode = "error"
        await controller.submit_draft("failed question")
        asked.append("failed question")
        reply, note = _path(console)[-2:]
        notes.append(note.content)
    monkeypatch.setattr(gateway, "stream_chat", _slow_reply(gateway, "new reply"))
    if action.startswith("$"):
        asked.append(action)
        start = controller.submit_draft(action)
    else:
        start = getattr(controller, action)(reply.id)
        if action == "regenerate_message":
            asked.pop()
    turn = asyncio.create_task(start)
    await _streaming(console)
    rule_work_stopped: list[tuple[str, str]] = []
    store._response_rule_invalidations.append(
        lambda *stopped: rule_work_stopped.append(stopped)
    )

    with pytest.raises(TemporarySaveRefused, match="Wait for the reply to finish"):
        await asyncio.to_thread(store.promote_ephemeral_session, console.session_id)

    assert store.session_is_ephemeral(console.session_id)
    assert not rule_work_stopped
    gateway.release.set()
    result = await asyncio.wait_for(turn, 10)
    assert result.accepted, result.visible_copy
    assert await asyncio.to_thread(store.promote_ephemeral_session, console.session_id)
    _assert_restored(_restart(console), *asked, "new reply", *notes)


@pytest.mark.asyncio
async def test_a_save_is_refused_while_a_retry_has_not_reached_its_provider(
    tmp_path, databases, monkeypatch
):
    """Until then its reply still reads as failed."""
    console = await _temporary_chat(tmp_path, databases)
    store, controller = console.store, console.controller
    console.gateway.mode = "error"
    await controller.submit_draft("failed question")
    console.gateway.mode = "ok"
    stream, entered, go_on = (
        controller._stream_assistant_response_inner,
        asyncio.Event(),
        asyncio.Event(),
    )

    async def slow_start(**kwargs):
        entered.set()
        await go_on.wait()
        return await stream(**kwargs)

    monkeypatch.setattr(controller, "_stream_assistant_response_inner", slow_start)
    failed, note = _path(console)[-2:]
    turn = asyncio.create_task(controller.retry_message(failed.id))
    await asyncio.wait_for(entered.wait(), 10)
    assert store.get_message(failed.id).status == "failed"

    with pytest.raises(TemporarySaveRefused):
        await asyncio.to_thread(store.promote_ephemeral_session, console.session_id)

    go_on.set()
    assert (await asyncio.wait_for(turn, 10)).accepted
    assert await asyncio.to_thread(store.promote_ephemeral_session, console.session_id)
    _assert_restored(
        _restart(console), "hello there", REPLY, "failed question", REPLY, note.content
    )


@pytest.mark.asyncio
async def test_a_save_that_starts_between_a_turns_check_and_its_first_row_is_refused(
    tmp_path, databases
):
    console = await _temporary_chat(tmp_path, databases)
    store, session_id = console.store, console.session_id

    await wait_for_temporary_save(store, session_id)
    with pytest.raises(TemporarySaveRefused):
        store.promote_ephemeral_session(session_id)

    await asyncio.sleep(0)  # the turn's next await
    assert store.promote_ephemeral_session(session_id)


@pytest.mark.asyncio
async def test_a_stopped_reply_that_ends_late_does_not_let_the_next_one_be_cut_off(
    tmp_path, databases
):
    console = await _temporary_chat(tmp_path, databases)
    store, reply = console.store, _path(console)[-1]
    controller = SimpleNamespace(store=store)
    ends = [asyncio.Event(), asyncio.Event()]

    @holds_temporary_save
    async def stream(self, *, assistant_message_id, end):
        await end.wait()

    late, running = (
        asyncio.create_task(stream(controller, assistant_message_id=reply.id, end=end))
        for end in ends
    )
    await asyncio.sleep(0)
    ends[0].set()
    await late
    with pytest.raises(TemporarySaveRefused):
        store.promote_ephemeral_session(console.session_id)

    ends[1].set()
    await running
    assert store.promote_ephemeral_session(console.session_id)


@pytest.mark.asyncio
async def test_refused_echo_resend_consumes_its_recovery_and_the_composer_copy(
    tmp_path, databases, monkeypatch
):
    monkeypatch.setattr(console_configuration_capture, "is_vision_capable", lambda _p, _m: True)
    console = _console(tmp_path, databases, "blocked")
    await console.controller.submit_draft("look at this")
    echo = _user(console)
    image = PendingAttachment(
        file_path="/tmp/photo.png",
        display_name="photo.png",
        file_type="image",
        insert_mode="attachment",
        data=b"\x89PNG-bytes",
        mime_type="image/png",
    )
    runtime = _Recoveries(
        SimpleNamespace(turn_id="turn-1", draft="look at this", attachments=(image,))
    )
    composer = _Composer("look at this")
    dispatched: list = []
    console.gateway.mode = "ok"

    result = await resend_turn(
        console.controller,
        echo.id,
        resend_echo=_echo_resender(
            console, runtime=runtime, composer=composer, dispatched=dispatched
        ),
    )

    assert result.accepted
    assert runtime.discarded == ["turn-1"]
    # The composer's own copy is handed to the send path, which commits it.
    assert dispatched == [("look at this", composer.captures[0])]
    user, reply = _path(console)
    assert (user.content, reply.content) == ("look at this", REPLY)
    assert [attachment.display_name for attachment in user.attachments] == [
        "photo.png"
    ]
    assert console.store.pending_attachments(console.session_id) == []


@pytest.mark.asyncio
async def test_refused_echo_resend_never_overwrites_a_different_draft(
    tmp_path, databases
):
    console = _console(tmp_path, databases, "blocked")
    await console.controller.submit_draft("hello there")
    echo = _user(console)
    runtime = _Recoveries(
        SimpleNamespace(turn_id="turn-1", draft="hello there", attachments=())
    )
    composer = _Composer("a newer thought")
    console.gateway.mode = "ok"

    result = await resend_turn(
        console.controller,
        echo.id,
        resend_echo=_echo_resender(console, runtime=runtime, composer=composer),
    )

    assert (result.accepted, result.visible_copy) == (False, RESEND_COMPOSER_BUSY_COPY)
    assert composer.text == "a newer thought"
    assert runtime.discarded == []
    assert _user(console).id == echo.id


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [asyncio.CancelledError, RuntimeError])
async def test_refused_echo_text_survives_a_dispatch_that_raises(
    tmp_path, databases, error
):
    """Review I2: the echo is deleted and its recovery consumed before the
    send-path await. A cancelled or failing dispatch must leave the text
    recoverable, never gone."""
    console = _console(tmp_path, databases, "blocked")
    await console.controller.submit_draft("hello there")
    echo = _user(console)
    runtime = _Recoveries(
        SimpleNamespace(turn_id="turn-1", draft="hello there", attachments=())
    )
    composer = _Composer()

    async def explode(_draft, _stash, _session_id):
        raise error("dispatch interrupted")

    with pytest.raises(error):
        await resend_refused_echo(
            echo,
            store=console.store,
            runtime=runtime,
            composer=composer,
            dispatch=explode,
        )

    assert composer.text == "hello there"
    assert console.store.session_draft(console.session_id) == "hello there"


@pytest.mark.asyncio
async def test_a_refused_echo_resend_never_overwrites_text_typed_during_the_send(
    tmp_path, databases
):
    """Review M2: the send path can refuse after the user typed more."""
    console = _console(tmp_path, databases, "blocked")
    await console.controller.submit_draft("hello there")
    echo = _user(console)
    composer = _Composer()

    async def refuse_after_typing(_draft, _stash, _session_id):
        composer.text = "newer typing"
        return False

    copy = await resend_refused_echo(
        echo,
        store=console.store,
        runtime=None,
        composer=composer,
        dispatch=refuse_after_typing,
    )

    assert copy is None
    assert composer.text == "newer typing"


@pytest.mark.asyncio
async def test_refused_echo_resend_keeps_the_draft_when_the_send_path_refuses(
    tmp_path, databases
):
    console = _console(tmp_path, databases, "blocked")
    await console.controller.submit_draft("hello there")
    echo = _user(console)
    composer = _Composer()

    async def refuse(_draft, _stash, _session_id):
        return False

    copy = await resend_refused_echo(
        echo, store=console.store, runtime=None, composer=composer, dispatch=refuse
    )

    assert copy is None
    assert composer.text == "hello there"
    assert console.store.session_draft(console.session_id) == "hello there"


# --- every normal send gate applies ----------------------------------------


@pytest.mark.asyncio
async def test_refused_resend_shows_the_normal_send_readiness_copy(
    tmp_path, databases
):
    console = _console(tmp_path, databases, "error")
    await console.controller.submit_draft("hello there")
    user = _user(console)
    console.gateway.mode = "blocked"

    result = await resend_turn(console.controller, user.id)

    assert (result.accepted, result.visible_copy) == (False, BLOCKED_COPY)
    assert _path(console)[-1].role is SYSTEM
    assert _path(console)[-1].content == BLOCKED_COPY
    # Still broken, so Resend stays on offer.
    assert resend_target_id(_path(console)) == user.id


@pytest.mark.asyncio
@pytest.mark.parametrize("seeded", [False, True])
async def test_resend_applies_the_vision_gate_to_the_turns_attachments(
    tmp_path, databases, monkeypatch, seeded
):
    monkeypatch.setattr(
        console_configuration_capture, "is_vision_capable", lambda _p, _m: True
    )
    console = _console(tmp_path, databases, "error")
    if seeded:
        from Tests.Chat.test_reasoning_prefill_lifecycle import supported
        from tldw_chatbook.Chat.reasoning_prefill import PrefillValue

        console.gateway.resolve_reasoning_prefill = supported
        state = console.store.reasoning_prefill_state(console.session_id)
        state.set_next(PrefillValue(text="Look carefully"))
    console.store.add_pending_attachment(
        console.session_id,
        PendingAttachment(
            file_path="/tmp/photo.png",
            display_name="photo.png",
            file_type="image",
            insert_mode="attachment",
            data=b"\x89PNG-bytes",
            mime_type="image/png",
        ),
    )
    submitted = await console.controller.submit_draft("look at this")
    user = _user(console)
    assert user.attachments, submitted.visible_copy
    assert not console.store.pending_attachments(console.session_id)
    failed = _path(console)[1]
    monkeypatch.setattr(
        console_configuration_capture, "is_vision_capable", lambda _p, _m: False
    )
    console.gateway.mode = "ok"

    result = await resend_turn(console.controller, user.id)

    if seeded:
        assert result.accepted
        assert console.store.get_message(failed.id).status == "complete"
        assert len(console.gateway.seen) == 2
        assert state.next_value is None
        return
    assert not result.accepted
    assert "can't accept images" in result.visible_copy
    assert console.store.get_message(failed.id).status == "failed"
    assert console.gateway.seen == [console.gateway.seen[0]]


@pytest.mark.asyncio
async def test_resend_applies_skill_refusal_like_a_normal_send(
    tmp_path, databases, monkeypatch
):
    console = _console(tmp_path, databases, "error")
    await console.controller.submit_draft("hello there")
    restarted = _restart(console)
    user = _user(restarted)

    async def refuse(messages, _context):
        return messages, "Skill blocked: review it first.", (), (), ""

    monkeypatch.setattr(restarted.controller, "_apply_skill_substitution", refuse)

    result = await resend_turn(restarted.controller, user.id)

    assert (result.accepted, result.visible_copy) == (
        False,
        "Skill blocked: review it first.",
    )
    assert restarted.gateway.seen == []
    assert resend_target_id(_path(restarted)) == user.id


@pytest.mark.asyncio
async def test_resend_applies_the_thinking_persistence_preflight(
    tmp_path, databases
):
    console = _console(
        tmp_path, databases, persistence_wrapper=_NoThinkingPersistence
    )
    await _stopped_empty_turn(console)
    user = _user(console)
    console.gateway.emits_thinking = True
    contacts = len(console.gateway.seen)

    result = await resend_turn(console.controller, user.id)

    assert not result.accepted
    assert "thinking" in result.visible_copy.lower()
    assert len(console.gateway.seen) == contacts
    assert resend_target_id(_path(console)) == user.id


@pytest.mark.asyncio
async def test_resend_applies_the_pinned_prefill(tmp_path, databases):
    console = _console(tmp_path, databases, "error")
    await console.controller.submit_draft("hello there")
    restarted = _restart(console)
    restarted.store.set_session_pinned_prefill(restarted.session_id, "PINNED")

    result = await resend_turn(restarted.controller, _user(restarted).id)

    assert result.accepted
    assert restarted.gateway.seen[-1][-1] == {"role": "assistant", "content": "PINNED"}
    assert _path(restarted)[-1].content == "PINNED" + REPLY


@pytest.mark.asyncio
async def test_a_refused_clear_is_reported_without_re_running(
    tmp_path, databases, monkeypatch
):
    console = _console(tmp_path, databases)
    await _stopped_empty_turn(console)
    user = _user(console)
    contacts = len(console.gateway.seen)

    def refuse(_message_id):
        raise ValueError("Resolve pending dispatch before deleting this message.")

    monkeypatch.setattr(console.store, "delete_message", refuse)

    result = await resend_turn(console.controller, user.id)

    assert (result.accepted, result.visible_copy) == (
        False,
        "Resolve pending dispatch before deleting this message.",
    )
    assert len(console.gateway.seen) == contacts


@pytest.mark.parametrize(
    "function",
    [
        is_refused_echo,
        resend_target_id,
        resend_turn,
        resend_refused_echo,
        ConsoleChatController.continue_from_message,
    ],
)
def test_resend_entry_points_document_args_and_returns(function):
    """Qodo #1: Google-style Args/Returns name every parameter."""
    doc = inspect.getdoc(function) or ""
    assert "Args:" in doc and "Returns:" in doc, function.__name__
    for name in inspect.signature(function).parameters:
        if name != "self":
            assert f"{name}:" in doc, (function.__name__, name)


def _all_db_rows(console) -> list[tuple]:
    conversation_id = console.store._sessions[
        console.session_id
    ].persisted_conversation_id
    return sorted(
        tuple(row)
        for row in console.db.get_connection().execute(
            "SELECT id, content, deleted FROM messages WHERE conversation_id = ?",
            (conversation_id,),
        )
    )


def _path_snapshot(console) -> list[tuple]:
    return [(row.id, row.role, row.status, row.content) for row in _path(console)]


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", ["failed", "stopped"])
@pytest.mark.parametrize("mode", (ContextCompactionMode.ASK, ContextCompactionMode.AUTOMATIC))
async def test_capacity_refused_resend_keeps_its_existing_rows(tmp_path, databases, monkeypatch, shape, mode):
    from tldw_chatbook.Chat.console_turn_preparation import ContextCompactionHold

    console = _console(tmp_path, databases, "error")
    if shape == "failed":
        await console.controller.submit_draft("hello there")
    else:
        await _stopped_empty_turn(console)
    console.store.set_session_context_policy_overrides(
        console.session_id,
        ConsoleContextPolicyOverrides(compaction_mode=mode),
    )
    notice = "This message is too long for the model."
    assessment = (None, notice)
    if mode is ContextCompactionMode.ASK:
        hold = ContextCompactionHold(
            session_id=console.session_id, used_tokens=1300, trigger_tokens=1200, budget_tokens=1500, estimated=False,
        )
        assessment = (hold, None)
    monkeypatch.setattr(console.controller, "_assess_context_compaction", AsyncMock(return_value=assessment))
    before_path, before_db = _path_snapshot(console), _all_db_rows(console)
    calls = len(console.gateway.seen)

    result = await resend_turn(console.controller, _user(console).id)

    assert not result.accepted
    if mode is ContextCompactionMode.ASK:
        assert result.visible_copy.startswith("Not resent:")
    else:
        assert result.visible_copy == notice
    assert _path_snapshot(console)[:len(before_path)] == before_path
    assert set(before_db).issubset(_all_db_rows(console))
    assert len(console.gateway.seen) == calls


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", ["failed", "stopped"])
async def test_a_backup_pause_refuses_resend_before_anything_is_cleared(
    tmp_path, databases, shape
):
    """Qodo #3: the maintenance boundary used to refuse inside retry/continue,
    after the reply and its failure rows were already tombstoned."""
    console = _console(tmp_path, databases, "error")
    if shape == "failed":
        await console.controller.submit_draft("hello there")
    else:
        await _stopped_empty_turn(console)
    user = _user(console)
    assert resend_target_id(_path(console)) == user.id
    before_path, before_db = _path_snapshot(console), _all_db_rows(console)
    console.controller.maintenance_close_admission()

    result = await resend_turn(console.controller, user.id)

    assert _path_snapshot(console) == before_path
    assert _all_db_rows(console) == before_db
    assert (result.accepted, result.visible_copy) == (
        False,
        "Console generation is paused for backup maintenance.",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("relaunch", [False, True])
async def test_resend_never_offers_a_failed_turn_with_tool_output(
    tmp_path, databases, relaunch
):
    """Qodo #2: a failed reply with tool output kept stale tool markers on the
    in-place retry. Any tool output now makes the turn partial; the live
    failed reply keeps its own Retry."""
    console = _console(tmp_path, databases, "error")

    def tool_marker():
        console.store.append_message(
            console.session_id, role=TOOL, content="read_file -> 3 lines"
        )

    console.gateway.on_stream = tool_marker
    await console.controller.submit_draft("hello there")
    if relaunch:
        console = _restart(console)
        # The relaunch overlays the run's tool markers on the restored reply.
        tool_marker()
    user = _user(console)
    console.gateway.mode = "ok"
    before_path, before_db = _path_snapshot(console), _all_db_rows(console)

    result = await resend_turn(console.controller, user.id)

    assert _path_snapshot(console) == before_path
    assert _all_db_rows(console) == before_db
    assert (result.accepted, result.visible_copy) == (False, RESEND_NOT_BROKEN_COPY)
    assert resend_target_id(_path(console)) is None


@pytest.mark.asyncio
async def test_resend_never_offers_a_restored_failed_reply_that_has_text(
    tmp_path, databases
):
    """Qodo #4 (data loss): after a relaunch a failed reply with partial text
    reads complete+failed; Resend used to tombstone it. It is partial."""
    console = _console(tmp_path, databases, "partial-error")
    await console.controller.submit_draft("hello there")
    restarted = _restart(console)
    reply = _path(restarted)[1]
    assert (reply.status, reply.assistant_generation_state, reply.content) == (
        "complete",
        "failed",
        "partial text",
    )
    before_path, before_db = _path_snapshot(restarted), _all_db_rows(restarted)

    result = await resend_turn(restarted.controller, _user(restarted).id)

    assert _path_snapshot(restarted) == before_path
    assert _all_db_rows(restarted) == before_db
    assert (result.accepted, result.visible_copy) == (False, RESEND_NOT_BROKEN_COPY)
    assert resend_target_id(_path(restarted)) is None


def _image(name: str, data: bytes) -> PendingAttachment:
    return PendingAttachment(
        file_path=f"/tmp/{name}",
        display_name=name,
        file_type="image",
        insert_mode="attachment",
        data=data,
        mime_type="image/png",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("with_recovery", [True, False])
async def test_refused_echo_resend_refuses_newer_staged_attachments(
    tmp_path, databases, with_recovery
):
    """Qodo #5: an attachment staged after the refusal rode along with (or
    replaced) the echo's own on Resend."""
    console = _console(tmp_path, databases, "blocked")
    await console.controller.submit_draft("hello there")
    echo = _user(console)
    console.store.add_pending_attachment(
        console.session_id, _image("newer.png", b"newer-bytes")
    )
    runtime = (
        _Recoveries(
            SimpleNamespace(turn_id="turn-1", draft="hello there", attachments=())
        )
        if with_recovery
        else None
    )
    dispatched: list = []

    async def dispatch(draft, stash, _session_id):
        dispatched.append(draft)
        return True

    copy = await resend_refused_echo(
        echo,
        store=console.store,
        runtime=runtime,
        composer=_Composer(),
        dispatch=dispatch,
    )

    assert copy == RESEND_STAGED_ATTACHMENTS_COPY
    assert dispatched == []
    assert [item.display_name for item in console.store.pending_attachments(
        console.session_id
    )] == ["newer.png"]
    assert _user(console).id == echo.id
    if runtime is not None:
        assert runtime.discarded == []


@pytest.mark.asyncio
async def test_refused_echo_resend_sends_its_own_restaged_attachments_once(
    tmp_path, databases, monkeypatch
):
    """The staged-attachment refusal must not refuse the echo's own files when
    they are what is staged (a Restore from the unsent-turn shelf)."""
    monkeypatch.setattr(console_configuration_capture, "is_vision_capable", lambda _p, _m: True)
    console = _console(tmp_path, databases, "blocked")
    console.store.add_pending_attachment(
        console.session_id, _image("photo.png", b"own-bytes")
    )
    await console.controller.submit_draft("look at this")
    echo = _user(console)
    assert [item.display_name for item in console.store.pending_attachments(
        console.session_id
    )] == ["photo.png"]
    console.gateway.mode = "ok"

    result = await resend_turn(
        console.controller,
        echo.id,
        resend_echo=_echo_resender(console, composer=_Composer("look at this")),
    )

    assert result.accepted
    user, _reply = _path(console)
    assert [item.display_name for item in user.attachments] == ["photo.png"]


# --- negatives -------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("relaunch", [False, True])
async def test_resend_never_touches_a_continue_chain_with_a_healthy_reply(
    tmp_path, databases, relaunch
):
    """Review C1 (data loss): U -> A "fresh reply" -> Continue -> B fails with
    partial text. After a relaunch, B reads complete+failed, and Resend used to
    anchor its clear at U, tombstoning A's whole subtree."""
    console = _console(tmp_path, databases)
    await console.controller.submit_draft("hello there")
    healthy = _path(console)[1]
    console.gateway.mode = "partial-error"
    await console.controller.continue_from_message(healthy.id)
    if relaunch:
        console = _restart(console)
    user = _user(console)
    before = sorted(_live_db_rows(console))

    result = await resend_turn(console.controller, user.id)

    assert sorted(_live_db_rows(console)) == before
    contents = [row.content for row in _path(console) if row.role is ASSISTANT]
    assert contents[0] == REPLY
    assert (result.accepted, result.visible_copy) == (False, RESEND_NOT_BROKEN_COPY)
    assert resend_target_id(_path(console)) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "steps",
    [
        ("retry",),
        ("regenerate",),
        ("continue",),
        ("continue", "continue"),
        ("continue", "regenerate"),
        ("failed continue", "retry"),
    ],
    ids="-".join,
)
async def test_an_earlier_reply_can_be_replayed_below_a_refused_send(
    tmp_path, databases, monkeypatch, steps
):
    """Continue adds its reply below a refused question, which was never saved
    and so cannot own the reply's turn; the question before it does."""
    console = _console(tmp_path, databases, "error" if steps[0] == "retry" else "ok")
    await console.controller.submit_draft("hello there")
    user = _user(console)
    console.gateway.mode = "blocked"
    refused = await console.controller.submit_draft("refused question")
    assert not refused.accepted
    echo = next(row for row in _path(console) if row.content == "refused question")
    assert is_refused_echo(echo)
    hook_input = AsyncMock(return_value=[])
    monkeypatch.setattr(console.controller, "_submission_hook_input", hook_input)

    for step in steps:
        action = step.removeprefix("failed ")
        console.gateway.mode = "error" if step != action else "ok"
        calls = len(console.gateway.seen)
        reply = [row for row in _path(console) if row.role is ASSISTANT][-1]

        result = await {
            "retry": console.controller.retry_message,
            "regenerate": console.controller.regenerate_message,
            "continue": console.controller.continue_from_message,
        }[action](reply.id)

        assert result.accepted, result.visible_copy
        assert len(console.gateway.seen) == calls + 1
        assert "refused question" not in str(console.gateway.seen[-1])
        assert "refused question" not in str(hook_input.await_args)
        answer = [row for row in _path(console) if row.role is ASSISTANT][-1]
        assert answer.status == ("complete" if step == action else "failed")
        # Library activity and the character's mood read the turn's question too.
        turn = console.store.current_library_activity_turn_id(console.session_id)
        assert turn == user.id
        assert console.store._preceding_user_text(answer.id) == "hello there"

    assert answer.content == REPLY
    owners = console.db.get_connection().execute(
        "SELECT DISTINCT user_message_id FROM console_prompt_mixin_attempts"
    )
    assert [row[0] for row in owners] == [user.persisted_message_id]
    saved = _path(_restart(console))
    assert [row.content for row in saved if row.role is USER] == ["hello there"]
    assert saved[-1].content == REPLY
    # The chat goes on: its next message is sent with the refused one left out.
    sent = await console.controller.submit_draft("next question")
    assert sent.accepted
    assert "refused question" not in str(console.gateway.seen[-1])


@pytest.mark.asyncio
async def test_a_refused_question_cannot_be_continued(tmp_path, databases):
    """Its reply would be saved without the question it answers."""
    console = _console(tmp_path, databases)
    await console.controller.submit_draft("hello there")
    console.gateway.mode = "blocked"
    await console.controller.submit_draft("refused question")
    echo = next(row for row in _path(console) if is_refused_echo(row))
    console.gateway.mode = "ok"
    await console.controller.submit_draft("next question")
    before, calls = _path_snapshot(console), len(console.gateway.seen)

    result = await console.controller.continue_from_message(echo.id)

    assert (result.accepted, result.visible_copy) == (False, CONTINUE_NOT_SENT_COPY)
    assert (_path_snapshot(console), len(console.gateway.seen)) == (before, calls)


@pytest.mark.asyncio
async def test_resend_never_offers_a_stopped_turn_with_tool_output(
    tmp_path, databases
):
    """Review I1: tool output is a partial reply; Resend would wipe the tool
    trace and re-run the tools."""
    console = _console(tmp_path, databases, "hang")
    task = asyncio.create_task(console.controller.submit_draft("hello there"))
    await asyncio.wait_for(console.gateway.started.wait(), 2)
    console.store.append_message(
        console.session_id, role=TOOL, content="read_file -> 3 lines"
    )
    assert console.controller.stop_active_run() is True
    await asyncio.wait_for(task, 2)
    user = _user(console)
    assert [(row.role, row.content) for row in _path(console)][1:] == [
        (ASSISTANT, ""),
        (TOOL, "read_file -> 3 lines"),
        (SYSTEM, "Response stopped by user."),
    ]
    before_rows = [row.id for row in _path(console)]
    before_db = sorted(_live_db_rows(console))
    console.gateway.mode = "ok"
    contacts = len(console.gateway.seen)

    result = await resend_turn(console.controller, user.id)

    assert [row.id for row in _path(console)] == before_rows
    assert sorted(_live_db_rows(console)) == before_db
    assert len(console.gateway.seen) == contacts
    assert (result.accepted, result.visible_copy) == (False, RESEND_NOT_BROKEN_COPY)
    assert resend_target_id(_path(console)) is None


@pytest.mark.asyncio
async def test_resend_refuses_a_healthy_turn(tmp_path, databases):
    console = _console(tmp_path, databases)
    await console.controller.submit_draft("hello there")
    before = [(row.id, row.content) for row in _path(console)]

    result = await resend_turn(console.controller, _user(console).id)

    assert (result.accepted, result.visible_copy) == (False, RESEND_NOT_BROKEN_COPY)
    assert [(row.id, row.content) for row in _path(console)] == before
    assert len(console.gateway.seen) == 1


@pytest.mark.asyncio
async def test_resend_refuses_a_broken_turn_above_the_last_one(tmp_path, databases):
    console = _console(tmp_path, databases, "error")
    await console.controller.submit_draft("first")
    first_user = _user(console)
    console.gateway.mode = "ok"
    await console.controller.submit_draft("second")
    before = [row.id for row in _path(console)]

    result = await resend_turn(console.controller, first_user.id)

    assert (result.accepted, result.visible_copy) == (False, RESEND_NOT_BROKEN_COPY)
    assert [row.id for row in _path(console)] == before


@pytest.mark.asyncio
async def test_resend_refuses_while_a_run_is_live(tmp_path, databases):
    console = _console(tmp_path, databases, "hang")
    task = asyncio.create_task(console.controller.submit_draft("hello there"))
    await asyncio.wait_for(console.gateway.started.wait(), 2)
    user = _user(console)
    assert resend_target_id(_path(console)) is None

    result = await resend_turn(console.controller, user.id)

    assert (result.accepted, result.visible_copy) == (
        False,
        "A run is already running in this tab.",
    )
    console.controller.stop_active_run()
    await asyncio.wait_for(task, 2)


@pytest.mark.asyncio
async def test_resend_refuses_while_a_dispatch_recovery_is_unresolved(
    tmp_path, databases
):
    db, conversation_id, repository = _database(tmp_path / "recovery.sqlite")
    databases.append(db)
    _insert(db, repository, _acceptance(conversation_id))
    console = _restore(db, conversation_id)
    assert console.store.dispatch_recovery_for_session(console.session_id)
    user = _user(console)
    assert resend_target_id(_path(console)) is None

    result = await resend_turn(console.controller, user.id)

    assert not result.accepted
    assert result.visible_copy.startswith("Finish or discard the pending response")
    assert console.gateway.seen == []


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["failed", "stopped", "retry", "continue"])
async def test_replay_refuses_hook_review_before_touching_rows(
    tmp_path, databases, route
):
    console = _console(tmp_path, databases, "error")
    if route in {"stopped", "continue"}:
        await _stopped_empty_turn(console)
    else:
        await console.controller.submit_draft("hello there")
    user = _user(console)
    reply = next(row for row in _path(console) if row.role is ASSISTANT)
    rows = _all_db_rows(console), _path_snapshot(console)
    calls = len(console.gateway.seen)
    reason = "Hook review required"
    console.controller._hook_permissions_accessor = lambda: SimpleNamespace(
        snapshot=lambda: SimpleNamespace(blocked_reason=reason)
    )
    console.gateway.mode = "ok"
    sent = await console.controller.submit_draft("must refuse")
    assert not sent.accepted and sent.visible_copy == reason
    if route == "retry":
        result = await console.controller.retry_message(reply.id)
    elif route == "continue":
        result = await console.controller.continue_from_message(user.id)
    else:
        result = await resend_turn(console.controller, user.id)
    assert not result.accepted and result.visible_copy == reason
    assert (_all_db_rows(console), _path_snapshot(console)) == rows
    assert len(console.gateway.seen) == calls
    console.controller._hook_permissions_accessor = lambda: SimpleNamespace(
        snapshot=lambda: SimpleNamespace(blocked_reason=None)
    )
    assert (await resend_turn(console.controller, user.id)).accepted
    _assert_resent_in_place(console, user.id)
    assert len(console.gateway.seen) == calls + 1


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", ["failed", "stopped"])
@pytest.mark.parametrize("event", ["SessionStart", "UserPromptSubmit"])
async def test_resend_runs_granted_required_hooks_before_clear(
    tmp_path, databases, hook_file, shape, event
):
    from Tests.hooks_v2_process_support import child_argv
    from tldw_chatbook.Chat.console_runtime import ConsoleRuntime

    _edit(hook_file, lambda section: section.clear())
    console = _console(tmp_path, databases, "error")
    if shape == "stopped":
        await _stopped_empty_turn(console)
    else:
        await console.controller.submit_draft("hello there")
    user = _user(console)
    rows = _all_db_rows(console), _path_snapshot(console)
    calls = len(console.gateway.seen)
    marker = tmp_path / "required-hook-ran"
    handler = {
        "id": "required-replay",
        "event": event,
        "type": "command",
        "required": True,
        "effects": [],
        "argv": child_argv(
            "from pathlib import Path;"
            f"Path({str(marker)!r}).write_text('ran');raise SystemExit(1)"
        ),
    }
    _edit(hook_file, lambda section: section.update(handler=[handler]))
    runtime = ConsoleRuntime(app=None)
    runtime.set_chat_store(console.store)
    bind_runtime_app(console.controller, runtime)
    runtime.set_chat_controller(console.controller)
    permissions = runtime.ensure_hook_permissions()
    console.controller._hook_permissions_accessor = lambda: permissions
    assert _approve(permissions).ready
    console.gateway.mode = "ok"
    try:
        result = await resend_turn(console.controller, user.id)
        assert not result.accepted
        assert result.visible_copy == (
            "Required hook initialization failed."
            if event == "SessionStart"
            else "Required hook input failed."
        )
        assert marker.read_text() == "ran"
        assert (_all_db_rows(console), _path_snapshot(console)) == rows
        assert len(console.gateway.seen) == calls
        assert not console.controller._submit_tasks_snapshot()
        assert not console.controller._hooks_v2_submissions
        lifecycle = runtime._hooks_v2_lifecycles.get(console.session_id)
        assert lifecycle is None or lifecycle.turn_scope is None
        handler["argv"] = child_argv("pass")
        _edit(hook_file, lambda section: section.update(handler=[handler]))
        assert _approve(permissions).ready
        assert (await resend_turn(console.controller, user.id)).accepted
        _assert_resent_in_place(console, user.id)
        assert len(console.gateway.seen) == calls + 1
        assert not console.controller._submit_tasks_snapshot()
        assert not console.controller._hooks_v2_submissions
        assert runtime._hooks_v2_lifecycles[console.session_id].turn_scope is None
    finally:
        await runtime.dispose()


@pytest.mark.asyncio
async def test_resend_delivers_granted_hook_context_once(
    tmp_path, databases, hook_file
):
    from Tests.hooks_v2_process_support import child_argv
    from tldw_chatbook.Agents.agent_models import PluginContextText
    from tldw_chatbook.Chat.console_runtime import ConsoleRuntime

    _edit(hook_file, lambda section: section.clear())
    console = _console(tmp_path, databases, "error")
    await console.controller.submit_draft("hello there")
    user = _user(console)
    handler = {
        "id": "replay-context",
        "event": "UserPromptSubmit",
        "type": "command",
        "required": True,
        "require_context": True,
        "effects": ["context"],
        "argv": child_argv(
            'print(\'{"version":2,"decision":"pass","context":[{"text":"replay context","lifetime":"turn"}]}\')'
        ),
    }
    _edit(hook_file, lambda section: section.update(handler=[handler]))
    runtime = ConsoleRuntime(app=None)
    runtime.set_chat_store(console.store)
    bind_runtime_app(console.controller, runtime)
    runtime.set_chat_controller(console.controller)
    permissions = runtime.ensure_hook_permissions()
    console.controller._hook_permissions_accessor = lambda: permissions
    assert _approve(permissions).ready
    console.gateway.mode = "ok"
    try:
        assert (await resend_turn(console.controller, user.id)).accepted
        _assert_resent_in_place(console, user.id)
        contexts = [
            row["content"]
            for row in console.gateway.seen[-1]
            if isinstance(row["content"], PluginContextText)
        ]
        import json

        assert len(contexts) == 1
        assert str(contexts[0]).startswith("<untrusted-hook-context>\n")
        projected = json.loads(str(contexts[0]).split("\n")[1])
        assert projected["instructions"] == "replay context"
        assert projected["handler_id"] == "replay-context"
        assert contexts[0].checked_hook_origins()
        assert not console.controller._hooks_v2_submissions
        assert not console.controller._submit_tasks_snapshot()
    finally:
        await runtime.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["cancel", "switch", "configuration"])
async def test_resend_hook_wait_retains_rows_and_retires_its_owner(
    tmp_path, databases, hook_file, change
):
    from Tests.hooks_v2_process_support import child_argv
    from tldw_chatbook.Chat.console_runtime import ConsoleRuntime

    _edit(hook_file, lambda section: section.clear())
    console = _console(tmp_path, databases, "error")
    await console.controller.submit_draft("hello there")
    user = _user(console)
    rows = _all_db_rows(console), _path_snapshot(console)
    calls = len(console.gateway.seen)
    entered, release = tmp_path / "entered", tmp_path / "release"
    handler = {
        "id": "replay-wait",
        "event": "UserPromptSubmit",
        "type": "command",
        "required": True,
        "effects": [],
        "argv": child_argv(
            "from pathlib import Path;import time;"
            f"Path({str(entered)!r}).write_text('entered');"
            f"exec({f'while not Path({str(release)!r}).exists(): time.sleep(0.01)'!r})"
        ),
    }
    _edit(hook_file, lambda section: section.update(handler=[handler]))
    runtime = ConsoleRuntime(app=None)
    runtime.set_chat_store(console.store)
    bind_runtime_app(console.controller, runtime)
    runtime.set_chat_controller(console.controller)
    permissions = runtime.ensure_hook_permissions()
    console.controller._hook_permissions_accessor = lambda: permissions
    assert _approve(permissions).ready
    console.gateway.mode = "ok"
    task = asyncio.create_task(resend_turn(console.controller, user.id))
    try:
        for _ in range(400):
            if entered.exists():
                break
            await asyncio.sleep(0.005)
        assert entered.exists()
        assert (
            console.controller._submit_tasks_snapshot().get(task) == console.session_id
        )
        concurrent = await resend_turn(console.controller, user.id)
        assert not concurrent.accepted
        if change == "cancel":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            if change == "switch":
                console.store.create_session(title="Other")
            else:
                _edit(hook_file, lambda section: section.clear())
            release.write_text("allow")
            assert not (await asyncio.wait_for(task, 5)).accepted
        assert (_all_db_rows(console), _path_snapshot(console)) == rows
        assert len(console.gateway.seen) == calls
        assert not console.controller._submit_tasks_snapshot()
        assert not console.controller._hooks_v2_submissions
        assert runtime._hooks_v2_lifecycles[console.session_id].turn_scope is None
    finally:
        release.write_text("allow")
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await runtime.dispose()


@pytest.mark.asyncio
async def test_runtime_bound_queued_retry_keeps_scheduled_hook_semantics(tmp_path, hook_file):
    from Tests.Chat.test_console_prompt_queue_coordinator import (
        SequencedGateway,
        _durable_controller,
        _queue,
        _release_all,
    )
    from Tests.hooks_v2_process_support import child_argv
    from tldw_chatbook.Chat.console_runtime import ConsoleRuntime

    _edit(hook_file, lambda section: section.clear())
    first = SequencedGateway(fail_call=0)
    database, store, controller, session_id = _durable_controller(tmp_path, first)
    initial = asyncio.create_task(
        controller.run_prompt_chain("one", session_id=session_id)
    )
    runtime = None
    try:
        await asyncio.wait_for(first.started[0].wait(), 5)
        await _queue(controller, session_id, "two")
        first.release[0].set()
        await asyncio.wait_for(initial, 5)
        failed = next(
            row
            for row in store.messages_for_session(session_id)
            if row.role is ConsoleMessageRole.ASSISTANT and row.status == "failed"
        )
        marker = tmp_path / "scheduled-start"
        input_marker = tmp_path / "manual-input"
        handlers = [
            {
                "id": "start",
                "event": "SessionStart",
                "type": "command",
                "required": True,
                "effects": [],
                "argv": child_argv(
                    "import json,sys;from pathlib import Path;e=json.load(sys.stdin);"
                    f"Path({str(marker)!r}).write_text(e['initiator'])"
                ),
            },
            {
                "id": "input",
                "event": "UserPromptSubmit",
                "type": "command",
                "required": True,
                "effects": [],
                "argv": child_argv(
                    "from pathlib import Path;"
                    f"Path({str(input_marker)!r}).write_text('manual');raise SystemExit(1)"
                ),
            },
        ]
        _edit(hook_file, lambda section: section.update(handler=handlers))
        runtime = ConsoleRuntime(app=None)
        runtime.set_chat_store(store)
        bind_runtime_app(controller, runtime)
        runtime.set_chat_controller(controller)
        permissions = runtime.ensure_hook_permissions()
        controller._hook_permissions_accessor = lambda: permissions
        assert _approve(permissions).ready
        gateway = SequencedGateway()
        controller.provider_gateway = gateway
        for event in gateway.release:
            event.set()
        result = await asyncio.wait_for(
            controller.retry_failed_queue_turn(failed.id), 10
        )
        assert result.applied
        assert gateway.user_turns == ["one", "two"]
        assert marker.read_text() == "scheduled"
        assert not input_marker.exists()
        assert controller.prompt_queue_registry.snapshot(session_id).total_count == 0
        assert not controller._submit_tasks_snapshot()
        assert not controller._hooks_v2_submissions
    finally:
        await _release_all(first, initial)
        if runtime is not None:
            await runtime.dispose()
        database.close()


@pytest.mark.asyncio
async def test_resend_is_refused_by_a_stop_that_lands_after_its_gate(
    tmp_path, databases, monkeypatch
):
    """TASK-33620.1.12: a resend's gate reads the stop before its replay
    awaits preparation; a stop landing in that window refuses the turn
    before its prompt hooks or the provider run."""
    from tldw_chatbook import emergency_stop

    console = _console(tmp_path, databases, "error")
    await console.controller.submit_draft("hello there")
    user = _user(console)
    console.gateway.mode = "ok"
    calls = len(console.gateway.seen)
    # The gate passed before the stop landed.
    monkeypatch.setattr(console.controller, "send_refusal_copy", lambda _session: None)
    emergency_stop.set_emergency_stop(
        emergency_stop.default_emergency_stop_path(), reason="after the resend gate"
    )

    result = await resend_turn(console.controller, user.id)

    assert not result.accepted
    assert result.visible_copy.startswith("Emergency stop is active")
    assert len(console.gateway.seen) == calls, "the resend reached the provider"


def test_left_out_notice_handles_combined_pending_and_refused_echoes(
    tmp_path, databases
):
    from tldw_chatbook.Chat.console_message_actions import (
        is_pending_echo,
        is_refused_echo,
        left_out_notice,
        turn_user,
    )

    sent = ConsoleChatMessage(
        id="u-sent",
        role=USER,
        content="sent",
        status="complete",
        persisted_message_id="p-sent",
    )
    refused = ConsoleChatMessage(
        id="u-refused",
        role=USER,
        content="refused",
        status="failed",
        persisted_message_id=None,
    )
    pending = ConsoleChatMessage(
        id="u-pending",
        role=USER,
        content="pending",
        status="complete",
        persisted_message_id=None,
        awaits_acceptance=True,
    )
    assert is_refused_echo(refused) is True
    assert is_pending_echo(pending) is True
    assert turn_user([sent, refused]) is sent
    # TASK-55873: Continue can answer a held question, so turn_user keeps pending.
    assert turn_user([sent, refused, pending]) is pending

    console = _console(tmp_path, databases, "ok")
    refused_row = console.store.append_message(
        console.session_id,
        role=USER,
        content="refused",
        persist=False,
        awaits_acceptance=True,
    )
    console.store.mark_message_send_blocked(refused_row.id)
    console.store.append_message(
        console.session_id,
        role=USER,
        content="pending",
        persist=False,
        awaits_acceptance=True,
    )
    notice = left_out_notice(console.store, console.session_id)
    assert "lost when you close the chat" in notice
    assert "saved once its send is accepted" in notice
