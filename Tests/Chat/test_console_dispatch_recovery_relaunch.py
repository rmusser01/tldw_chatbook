"""TASK-33662: a dispatch-recovery card settles after a REAL relaunch.

A relaunch rebuilds the session through the production hydration
(``hydrate_console_session``: the conversation tree, then the durable Library
policy), which gives restored nodes fresh native ids. The recovery addresses
its owner rows by persisted id, so before the fix Retry and Discard both
refused with "That response recovery action is unavailable." ``_restored_store`` in
``test_console_dispatch_recovery.py`` hand-builds nodes whose native id IS the
persisted id, which is why that suite never saw it.

"Crash mid-reply" is real here: a real controller sends a turn whose provider
hangs, and the SQLite file is copied at that instant (what a killed process
leaves on disk). The relaunch restores from that copy.
"""

from __future__ import annotations

import asyncio
import contextlib
import sqlite3
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, closing
from dataclasses import replace
from types import SimpleNamespace

import pytest

from Tests.Chat.test_console_dispatch_continuation_handoff import (
    _continuation,
    _deepseek_acceptance,
    _install_legacy_owner,
)
from Tests.Chat.test_console_dispatch_recovery import (
    DISCARD_COPY,
    _acceptance,
    _authority,
    _database,
    _insert,
)
from Tests.Chat.test_console_trace_action_calls import (
    _chat_capture_off,
    _checkpoint_row,
    _last,
    _reopened_after_a_kill,
    _retry_anyway,
    close_idle_handles,  # noqa: F401 -- the Retry journeys' fixture
)
from Tests.Chat.test_console_trace_action_calls import (
    _console as _traced_console,
)
from Tests.Chat.test_console_turn_resend import (
    REPLY,
    _console,
    _controller,
    _Gateway,
    _path,
)
from Tests.UI.app_factory import _build_test_app
from Tests.UI.test_console_native_chat_flow import _configure_native_ready_console
from tldw_chatbook.Chat.chat_conversation_scope_service import (
    ChatConversationScopeService,
)
from tldw_chatbook.Chat.chat_conversation_service import ChatConversationService
from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
from tldw_chatbook.Chat.console_chat_models import (
    ConsoleDispatchRecoveryKind,
    ConsoleMessageRole,
)
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
from tldw_chatbook.Chat.console_conversation_hydration import hydrate_console_session
from tldw_chatbook.Chat.console_dispatch_repository import ConsoleDispatchRepository
from tldw_chatbook.Chat.console_session_settings import ConsoleSessionSettings
from tldw_chatbook.Chat.console_turn_resend import resend_target_id, resend_turn
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.UI.Screens.chat_screen import ChatScreen

# Drives the real controller and store (lessons-testing-evidence.md).
pytestmark = pytest.mark.bootstrap_profile

USER = ConsoleMessageRole.USER
ASSISTANT = ConsoleMessageRole.ASSISTANT


@pytest.fixture
def databases() -> Iterator[list[CharactersRAGDB]]:
    """Collect the databases a test opens and close them at teardown.

    Returns:
        A list the test appends each ``CharactersRAGDB`` it opens to; every
        entry is closed, newest first, when the test ends.
    """
    opened: list[CharactersRAGDB] = []
    yield opened
    for db in reversed(opened):
        db.close()


async def _relaunch(db, conversation_id) -> SimpleNamespace:
    """A fresh store and controller, hydrated the way the app opens a chat."""
    store = ConsoleChatStore(persistence=ChatPersistenceService(db))
    session = await hydrate_console_session(
        app=SimpleNamespace(chachanotes_db=db),
        store=store,
        conversation_id=conversation_id,
        tree=ChatConversationService(db).get_conversation_tree(
            conversation_id, root_limit=100, depth_cap=100
        ),
        settings=ConsoleSessionSettings(provider="llama_cpp", model="test-model"),
    )
    gateway = _Gateway("ok")
    return SimpleNamespace(
        db=db,
        store=store,
        session_id=session.id,
        gateway=gateway,
        controller=_controller(store, gateway),
    )


async def _provider_started(gateway, send) -> None:
    """Wait until the send reaches the provider; fail at once if it ends first.

    A fixed 5 or 10 s wait timed out at load 22-41 while the send was still
    preparing (round 31 review 2). The send is the progress: one that ended
    without its provider call fails now, and 120 s bounds a stuck one.
    """
    started = asyncio.ensure_future(gateway.started.wait())
    try:
        await asyncio.wait(
            {started, send}, timeout=120, return_when=asyncio.FIRST_COMPLETED
        )
    finally:
        started.cancel()
    assert gateway.started.is_set(), (
        f"the send ended without its provider call: {send.result()!r}"
        if send.done()
        else "the send made no provider call in 120 s"
    )


async def _crashed_database(tmp_path, databases):
    """Send one healthy turn, then copy the database while turn two hangs.

    Returns:
        The copy, opened, and the id of the conversation it holds.
    """
    console = _console(tmp_path, databases)
    assert (await console.controller.submit_draft("first question")).accepted
    console.gateway.mode = "hang"
    task = asyncio.create_task(console.controller.submit_draft("second question"))
    await _provider_started(console.gateway, task)
    conversation_id = console.store._sessions[
        console.session_id
    ].persisted_conversation_id
    with closing(sqlite3.connect(tmp_path / "crashed.sqlite")) as crashed:
        console.db.get_connection().backup(crashed)
    console.gateway.release.set()
    await asyncio.wait_for(task, 5)
    db = CharactersRAGDB(tmp_path / "crashed.sqlite", client_id="relaunch-test")
    databases.append(db)
    return db, conversation_id


async def _crash_mid_reply(tmp_path, databases):
    """A crash mid-reply, then a relaunch from what it left on disk."""
    return await _relaunch(*await _crashed_database(tmp_path, databases))


def _assert_fresh_native_ids_for_the_settled_turn(relaunched) -> None:
    """The production hydration really ran: the healthy turn got new ids."""
    first_user, first_reply = _path(relaunched)[:2]
    assert first_user.content == "first question"
    assert first_user.id != first_user.persisted_message_id
    assert first_reply.id != first_reply.persisted_message_id


@pytest.mark.asyncio
async def test_relaunch_after_a_crash_mid_reply_retry_streams_into_the_pending_reply(
    tmp_path, databases
):
    relaunched = await _crash_mid_reply(tmp_path, databases)
    _assert_fresh_native_ids_for_the_settled_turn(relaunched)
    recovery = relaunched.store.dispatch_recovery_for_session(relaunched.session_id)
    assert recovery.kind is ConsoleDispatchRecoveryKind.DISPATCH_STARTED
    pending = _path(relaunched)[-1]
    assert pending.persisted_message_id == recovery.assistant_message_id

    result = await relaunched.controller.retry_dispatch_recovery(relaunched.session_id)

    assert result.accepted, result.visible_copy
    path = _path(relaunched)
    assert [(row.role, row.content) for row in path] == [
        (USER, "first question"),
        (ASSISTANT, REPLY),
        (USER, "second question"),
        (ASSISTANT, REPLY),
    ]
    assert path[-1].persisted_message_id == pending.persisted_message_id
    assert path[-1].sibling_count == 1
    # The provider saw the whole history before the pending reply.
    assert [m["content"] for m in relaunched.gateway.seen[-1]][-3:] == [
        "first question",
        REPLY,
        "second question",
    ]
    row = relaunched.db.get_message_by_id(pending.persisted_message_id)
    assert (row["content"], row["assistant_generation_state"]) == (REPLY, "complete")
    assert relaunched.store.dispatch_recovery_for_session(relaunched.session_id) is None


@pytest.mark.asyncio
async def test_relaunch_after_a_crash_mid_reply_discard_keeps_the_user_message(
    tmp_path, databases
):
    relaunched = await _crash_mid_reply(tmp_path, databases)
    _assert_fresh_native_ids_for_the_settled_turn(relaunched)
    user_id = _path(relaunched)[2].id

    result = await relaunched.controller.discard_dispatch_recovery(
        relaunched.session_id
    )

    assert result.accepted, result.visible_copy
    path = _path(relaunched)
    assert [(row.role, row.content) for row in path] == [
        (USER, "first question"),
        (ASSISTANT, REPLY),
        (USER, "second question"),
        (ASSISTANT, DISCARD_COPY),
    ]
    assert path[2].id == user_id
    assert path[-1].assistant_generation_state == "discarded"
    assert relaunched.db.get_message_by_id(path[2].persisted_message_id) is not None
    row = relaunched.db.get_message_by_id(path[-1].persisted_message_id)
    assert (row["content"], row["assistant_generation_state"]) == (
        DISCARD_COPY,
        "discarded",
    )
    assert relaunched.store.dispatch_recovery_for_session(relaunched.session_id) is None
    assert relaunched.gateway.seen == []


@pytest.mark.asyncio
async def test_relaunched_accepted_recovery_retry_response_settles(tmp_path, databases):
    """The ACCEPTED shape ("Retry response"), restored with fresh native ids."""
    db, conversation_id, repository = _database(tmp_path / "accepted.sqlite")
    databases.append(db)
    # Frozen as this controller's own send would freeze it, so the retry's
    # authority check passes and only the relaunch is under test.
    authority = replace(_authority(), direct_library_tools=True)
    acceptance = replace(_acceptance(conversation_id), frozen_authority=authority)
    _insert(db, repository, acceptance)
    relaunched = await _relaunch(db, conversation_id)
    recovery = relaunched.store.dispatch_recovery_for_session(relaunched.session_id)
    assert recovery.kind is ConsoleDispatchRecoveryKind.ACCEPTED
    assert recovery.actions[0].label == "Retry response"

    result = await relaunched.controller.retry_dispatch_recovery(relaunched.session_id)

    assert result.accepted, result.visible_copy
    assert [(row.role, row.content) for row in _path(relaunched)] == [
        (USER, "hello"),
        (ASSISTANT, REPLY),
    ]
    row = db.get_message_by_id("assistant-1")
    assert (row["content"], row["assistant_generation_state"]) == (REPLY, "complete")
    assert relaunched.store.dispatch_recovery_for_session(relaunched.session_id) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("relaunch_again", [False, True])
async def test_relaunch_discard_then_resend_re_runs_the_turn_in_place(
    tmp_path, databases, relaunch_again
):
    relaunched = await _crash_mid_reply(tmp_path, databases)
    assert resend_target_id(_path(relaunched)) is None
    discarded = await relaunched.controller.discard_dispatch_recovery(
        relaunched.session_id
    )
    assert discarded.accepted, discarded.visible_copy
    if relaunch_again:
        conversation_id = relaunched.store._sessions[
            relaunched.session_id
        ].persisted_conversation_id
        relaunched = await _relaunch(relaunched.db, conversation_id)
    user = _path(relaunched)[2]
    assert resend_target_id(_path(relaunched)) == user.id

    result = await resend_turn(relaunched.controller, user.id)

    assert result.accepted, result.visible_copy
    path = _path(relaunched)
    assert [(row.role, row.content) for row in path] == [
        (USER, "first question"),
        (ASSISTANT, REPLY),
        (USER, "second question"),
        (ASSISTANT, REPLY),
    ]
    assert path[2].id == user.id
    assert path[3].parent_message_id == user.persisted_message_id
    assert path[3].sibling_count == 1
    live_children = (
        relaunched.db.get_connection()
        .execute(
            "SELECT COUNT(*) FROM messages WHERE parent_message_id = ? AND deleted = 0",
            (user.persisted_message_id,),
        )
        .fetchone()[0]
    )
    assert live_children == 1


@pytest.mark.asyncio
async def test_relaunched_legacy_continuation_owner_is_normalized_before_actions(
    tmp_path, databases
):
    """Same root cause, continuation owner: restore must find it by its id.

    ``test_legacy_continuation_normalizes_and_rebinds_before_actions`` pins this
    with hand-built nodes. Through the production hydration the owner was never
    found, so it was never normalized and its actions stayed disabled.
    """
    db, conversation_id, repository = _database(tmp_path / "legacy.sqlite")
    databases.append(db)
    _insert(db, repository, _deepseek_acceptance(conversation_id))
    _install_legacy_owner(db, conversation_id, state="accepted")

    relaunched = await _relaunch(db, conversation_id)

    row = db.get_message_by_id("assistant-1")
    assert (row["assistant_generation_state"], row["version"]) == (
        "continuation_active",
        8,
    )
    owner = _path(relaunched)[-1]
    assert owner.provider_continuation == _continuation()
    assert owner.provider_continuation_message_version == 8
    assert owner.provider_continuation_actions_enabled is True


@pytest.mark.asyncio
async def test_a_second_open_of_the_same_chat_never_settles_the_first_ones_reply(
    tmp_path, databases
):
    """The owner keeps its persisted id in the FIRST session only.

    A second session restoring the same conversation in the same store gets
    fresh ids for the owner too. Its card must refuse instead of claiming the
    first session's node through the shared message index.
    """
    first = await _crash_mid_reply(tmp_path, databases)
    conversation_id = first.store._sessions[first.session_id].persisted_conversation_id
    second_session = await hydrate_console_session(
        app=SimpleNamespace(chachanotes_db=first.db),
        store=first.store,
        conversation_id=conversation_id,
        tree=ChatConversationService(first.db).get_conversation_tree(
            conversation_id, root_limit=100, depth_cap=100
        ),
        settings=ConsoleSessionSettings(provider="llama_cpp", model="test-model"),
    )
    owner = _path(first)[-1]

    refused = await first.controller.discard_dispatch_recovery(second_session.id)

    assert not refused.accepted
    assert refused.visible_copy == "That response recovery action is unavailable."
    assert first.store.get_message(owner.id).content == owner.content
    assert first.store.dispatch_recovery_for_session(first.session_id) is not None
    settled = await first.controller.discard_dispatch_recovery(first.session_id)
    assert settled.accepted, settled.visible_copy
    assert _path(first)[-1].content == DISCARD_COPY


@asynccontextmanager
async def _mounted_console(db) -> AsyncIterator[ChatScreen]:
    """A mounted Console over ``db``, with the real conversation services."""
    app = _build_test_app()
    app.chachanotes_db = db
    app.chat_conversation_scope_service = ChatConversationScopeService(
        local_service=ChatConversationService(db), server_service=None
    )
    _configure_native_ready_console(app)
    app.app_config.setdefault("console", {})["agent_runtime"] = False
    screen = ChatScreen(app)
    async with app.run_test(size=(160, 48)) as pilot:
        await app.push_screen(screen)
        app._initial_screen_pushed = True
        await pilot.pause()
        yield screen


async def _discard_settles_from(screen, session_id) -> None:
    """Discard settles the crashed reply's recovery from ``session_id``."""
    store = screen._console_chat_store
    controller = screen._ensure_console_chat_controller()
    settled = await controller.discard_dispatch_recovery(session_id)
    assert settled.accepted, settled.visible_copy
    assert store.dispatch_recovery_for_session(session_id) is None
    assert store.messages_for_session(session_id)[-1].content == DISCARD_COPY


@pytest.mark.asyncio
async def test_opening_an_open_chat_again_reuses_its_session_so_the_recovery_settles(
    tmp_path, databases
):
    """TASK-33667: no second open exists, so no card is left that cannot settle.

    A mounted Console runs its own open path (the tree load, then
    ``hydrate_console_session``) over the crashed database. Opening the same
    chat again used to hydrate a second session there; the test above shows why
    that one's card refuses. It now activates the session that is already open.
    """
    db, conversation_id = await _crashed_database(tmp_path, databases)
    async with _mounted_console(db) as screen:
        # No reuse flag, and none of the lookup a rail row does before it
        # calls: in production only two overlapping opens get this far.
        open_chat = screen._workspace._resume_console_workspace_conversation
        assert await open_chat(conversation_id) is True
        store = screen._console_chat_store
        first_open = store.active_session_id
        assert store.dispatch_recovery_for_session(first_open) is not None
        elsewhere = store.create_session(title="Elsewhere")
        store.switch_session(elsewhere.id)

        assert await open_chat(conversation_id) is True

        opens = [
            session.id
            for session in store.sessions()
            if session.persisted_conversation_id == conversation_id
        ]
        assert opens == [first_open]
        assert store.active_session_id == first_open
        await _discard_settles_from(screen, first_open)


@pytest.mark.asyncio
async def test_two_overlapping_opens_of_a_chat_make_one_session(
    tmp_path, databases, monkeypatch
):
    """TASK-33667: the case the reuse default exists for.

    Both rail callers look the session up before they call, so the default is
    reached only when two opens of one chat overlap. It holds because no await
    separates the reuse check from the hydration's registration of the session
    (``restore_persisted_session``). With an await there, both opens pass the
    check and this test sees two sessions.
    """
    db, conversation_id = await _crashed_database(tmp_path, databases)
    async with _mounted_console(db) as screen:
        # The real read runs on a thread, so the two loads would return ticks
        # apart. Hand both back on one tick: each open is then past its last
        # await before either reaches the reuse check. The tree is read once,
        # here, so the hand-back waits on no executor thread, and no load can
        # fail inside it and leave the other open waiting (a CI run timed out
        # that way).
        service = screen.app.chat_conversation_scope_service
        tree = ChatConversationService(db).get_conversation_tree(
            conversation_id, root_limit=10_000, depth_cap=10_000
        )
        loaded, both_loaded = [], asyncio.Event()

        async def load_together(*args, **kwargs):
            loaded.append(args)
            if len(loaded) == 2:
                both_loaded.set()
            await both_loaded.wait()
            return tree

        monkeypatch.setattr(service, "get_conversation_tree", load_together)
        open_chat = screen._workspace._resume_console_workspace_conversation

        # The budget covers the product's own hydrate and present work, which
        # took about 100 s for two opens on one slow CI runner.
        results = await asyncio.wait_for(
            asyncio.gather(open_chat(conversation_id), open_chat(conversation_id)),
            120,
        )

        assert results == [True, True]
        store = screen._console_chat_store
        opens = [
            session.id
            for session in store.sessions()
            if session.persisted_conversation_id == conversation_id
        ]
        assert len(opens) == 1
        assert store.active_session_id == opens[0]
        await _discard_settles_from(screen, opens[0])


@pytest.mark.asyncio
@pytest.mark.parametrize("checkpoint_state", ["accepted", "dispatch_started"])
async def test_missing_policy_repair_survives_restart_and_reuses_accepted_rows(
    tmp_path, databases, monkeypatch, checkpoint_state
):
    """Repair bookkeeping must not strand the original response after restart."""
    original = _console(tmp_path, databases)
    assert (await original.controller.submit_draft("first question")).accepted
    conversation_id = original.store.sessions()[0].persisted_conversation_id
    with original.db.transaction() as cursor:
        cursor.execute(
            "DELETE FROM console_conversation_library_policy WHERE conversation_id = ?",
            (conversation_id,),
        )
    legacy = await _relaunch(original.db, conversation_id)
    assert legacy.store.sessions()[0].library_policy_holder.snapshot.source == "missing"
    pending = None
    try:
        if checkpoint_state == "accepted":

            def fail_before_provider(_transition):
                raise RuntimeError("injected stop before provider dispatch")

            repository = legacy.store.persistence.console_dispatch_repository
            with monkeypatch.context() as patch:
                patch.setattr(repository, "cas_state", fail_before_provider)
                submitted = await legacy.controller.submit_draft("repaired question")
            assert submitted.accepted
            assert legacy.gateway.seen == []
        else:
            legacy.gateway.mode = "hang"
            pending = asyncio.create_task(
                legacy.controller.submit_draft("repaired question")
            )
            await _provider_started(legacy.gateway, pending)
        with closing(sqlite3.connect(tmp_path / "repaired-crash.sqlite")) as crashed:
            original.db.get_connection().backup(crashed)
    finally:
        if pending is not None:
            legacy.gateway.release.set()
            await asyncio.wait_for(pending, 10)

    db = CharactersRAGDB(tmp_path / "repaired-crash.sqlite", client_id="repair-restart")
    databases.append(db)
    policy = (
        db.get_connection()
        .execute(
            "SELECT auto_retrieve_on_send, assistant_library_access, policy_revision "
            "FROM console_conversation_library_policy WHERE conversation_id = ?",
            (conversation_id,),
        )
        .fetchone()
    )
    assert tuple(policy) == (0, 0, 1)
    relaunched = await _relaunch(db, conversation_id)
    _assert_fresh_native_ids_for_the_settled_turn(relaunched)
    recovery = relaunched.store.dispatch_recovery_for_session(relaunched.session_id)
    assert recovery.checkpoint.state.value == checkpoint_state
    assert recovery.checkpoint.frozen_authority.policy.source == "missing"
    assert recovery.checkpoint.frozen_authority.policy.policy_revision is None
    ids_before = [
        tuple(row)
        for row in db.get_connection().execute(
            "SELECT id, role FROM messages WHERE conversation_id = ? ORDER BY id",
            (conversation_id,),
        )
    ]
    pending_user_id = recovery.checkpoint.user_message_id
    pending_assistant_id = recovery.assistant_message_id

    result = await relaunched.controller.retry_dispatch_recovery(relaunched.session_id)

    assert result.accepted, result.visible_copy
    assert len(relaunched.gateway.seen) == 1
    assert [
        tuple(row)
        for row in db.get_connection().execute(
            "SELECT id, role FROM messages WHERE conversation_id = ? ORDER BY id",
            (conversation_id,),
        )
    ] == ids_before
    assert [
        (row.persisted_message_id, row.content) for row in _path(relaunched)[-2:]
    ] == [
        (pending_user_id, "repaired question"),
        (pending_assistant_id, REPLY),
    ]
    assert relaunched.store.dispatch_recovery_for_session(relaunched.session_id) is None


# Retry presses through the real controller, agent bridge, gateway and trace
# (the harness of Tests/Chat/test_console_trace_action_calls.py).


def _db_copy(app, path):
    """Copy the chat's database as a kill would leave it."""
    with (
        closing(sqlite3.connect(app.db.db_path_str)) as source,
        closing(sqlite3.connect(path)) as copy,
    ):
        source.backup(copy)


def _reopened_labels(path, conversation_id):
    with closing(CharactersRAGDB(path, "reopened")) as db:
        card = ConsoleDispatchRepository(db).reconcile_for_session(conversation_id)
        return [row.label for row in card.actions]


async def _hold(app, monkeypatch, text="Hello", *, queued=False):
    """Send a message whose dispatch checkpoint cannot start: Chatbook holds
    its accepted request, and its card offers Retry response. ``queued``: the
    message is sent from the prompt queue."""
    with monkeypatch.context() as patch:

        def fails(*_args, **_kwargs):
            raise RuntimeError("dispatch did not start")

        patch.setattr(
            app.store.persistence.console_dispatch_repository, "cas_state", fails
        )
        if queued:
            await _send_queued(app, text)
        else:
            await app.controller.submit_draft(text, session_id=app.session.id)


async def _send_queued(app, text):
    from tldw_chatbook.Chat.console_chat_models import (
        ConsoleRunState,
        ConsoleRunStatus,
        ConsoleSubmissionOrigin,
    )
    from tldw_chatbook.Chat.console_prompt_queue_coordinator import _PromptChain

    session_id, controller = app.session.id, app.controller
    coordinator = controller.prompt_queue_coordinator
    registry = coordinator.registry
    begun = registry.begin_chain(
        session_id,
        context_epoch=0,
        expected_revision=registry.snapshot(session_id).revision,
    )
    registry.admit(session_id, text=text, expected_revision=begun.snapshot.revision)
    coordinator._chains[session_id] = _PromptChain()
    controller._set_run_state(
        ConsoleRunState(ConsoleRunStatus.COMPLETED), session_id=session_id
    )

    async def submit(draft, **kwargs):
        return await controller.submit_draft(
            draft,
            session_id=kwargs["session_id"],
            origin=ConsoleSubmissionOrigin.QUEUED,
            queue_entry_id=kwargs["entry_id"],
            queue_authorization=kwargs["authorization"],
        )

    coordinator._submit_queued = submit
    await coordinator._drain_waiting(session_id, ConsoleRunStatus.COMPLETED)


def _held_card(app):
    card = app.store.dispatch_recovery_for_presentation(app.session.id)
    assert card is not None, "no recovery card"
    return card.visible_copy, [(row.label, row.enabled) for row in card.actions]


@pytest.mark.asyncio
@pytest.mark.usefixtures("shut_down_console_controllers", "close_idle_handles")
@pytest.mark.parametrize("plain_path", [False, True], ids=["agent", "plain"])
async def test_a_held_retry_response_the_trace_refuses_keeps_its_card(
    tmp_path, monkeypatch, plain_path
):
    """A Retry response that sends the request Chatbook still holds, in a
    captured AGENTS.md chat: the trace refuses its call at the reservation.
    Nothing went out, so the card still offers Retry response, and a crash at
    that reservation reopens the same way. On the agent path its checkpoint
    used to move to dispatch_started before the agent worker existed: no
    card, and the crash copy reopened as Retry anyway (TASK-33621.223). The
    held path now starts at provider entry too (ADR-079, owner decision 14).
    The trace card's Send without capture then sends it once."""
    from tldw_chatbook.Chat.console_trace_service import ConsoleTraceService

    async with _traced_console(
        tmp_path, monkeypatch, hosted=True, plain_path=plain_path
    ) as app:
        await _hold(app, monkeypatch)
        held = _held_card(app)
        assert held == (
            "Response accepted; waiting for dispatch.",
            [("Retry response", True), ("Discard", True)],
        )
        killed = tmp_path / "killed.sqlite"
        with monkeypatch.context() as patch:
            reserve = ConsoleTraceService.prepare_current_surface_delta

            def killed_there(self, *args, **kwargs):
                _db_copy(app, killed)
                patch.setattr(
                    ConsoleTraceService, "prepare_current_surface_delta", reserve
                )
                raise ValueError("unsupported_surface_change")

            patch.setattr(
                ConsoleTraceService, "prepare_current_surface_delta", killed_there
            )
            result = await app.controller.retry_dispatch_recovery(app.session.id)

        assert app.sent == []
        assert result.visible_copy == (
            "Trace capture could not start. Retry, Send without capture, or Cancel."
        )
        # The trace card's actions lead meanwhile, as on the plain path.
        assert _held_card(app) == (
            held[0],
            [("Retry response", False), ("Discard", False)],
        )
        assert _reopened_labels(killed, app.session.persisted_conversation_id) == [
            "Retry response",
            "Discard",
        ]
        app.reservation_errors.clear()

        # The trace card's Send without capture sends the held request once.
        assert (
            await app.controller.send_without_capture(result.preparation_id)
        ).accepted
        assert len(app.sent) == 1
        assert app.store.dispatch_recovery_for_session(app.session.id) is None


@pytest.mark.asyncio
@pytest.mark.usefixtures("shut_down_console_controllers", "close_idle_handles")
@pytest.mark.parametrize(
    ("kind", "plain_path", "captured"),
    [
        ("never_sent", False, False),
        ("never_sent", True, False),
        ("first", False, False),
        ("never_sent", False, True),
    ],
    ids=[
        "retry_response-agent",
        "retry_response-plain",
        "retry_anyway-agent",
        "retry_response-agent-captured",
    ],
)
async def test_a_retry_whose_mixin_save_fails_keeps_its_card(
    tmp_path, monkeypatch, kind, plain_path, captured
):
    """After a reopen (Capture Off, and once captured in an AGENTS.md chat):
    the Retry's mix-in attempt cannot be saved, so nothing is sent. The card comes back as it was, with the save's
    copy, and its checkpoint stays: only a settled turn deletes it. It used to
    fail the reply and delete the checkpoint, leaving no card before or after
    a reopen (TASK-33621.224). Pressed again, it is sent once."""
    from tldw_chatbook.Chat.console_prompt_mixin_service import (
        ConsolePromptMixinService,
    )
    from tldw_chatbook.Chat.console_prompt_mixins import (
        MixinSnapshotUnavailableError,
    )

    async with _reopened_after_a_kill(
        tmp_path,
        monkeypatch,
        "agents_md" if captured else "bare",
        kind=kind,
        plain_path=plain_path,
    ) as app:
        if not captured:
            _chat_capture_off(app)
        before = _held_card(app)
        state = _checkpoint_row(app)[0]
        with monkeypatch.context() as patch:

            async def unsaved(*_args, **_kwargs):
                raise MixinSnapshotUnavailableError("mixin_attempt_save_failed")

            patch.setattr(ConsolePromptMixinService, "accept_attempt", unsaved)
            result = await _retry_anyway(app)

        assert app.sent == []
        assert (result.accepted, result.visible_copy) == (
            False,
            "Mix-in attempt could not be saved; response was not sent.",
        )
        assert _held_card(app) == before
        assert _checkpoint_row(app)[0] == state

        assert (await _retry_anyway(app)).accepted

        assert len(app.sent) == 1
        assert app.store.dispatch_recovery_for_session(app.session.id) is None


@pytest.mark.asyncio
@pytest.mark.usefixtures("shut_down_console_controllers", "close_idle_handles")
async def test_a_cancelled_retry_anyways_worker_cannot_send_after_its_press_ended(
    tmp_path, monkeypatch
):
    """Retry anyway, agent path: press 1's task is cancelled while its agent
    worker is about to call the provider, and press 2 follows. Press 1's
    worker then reaches provider entry: its press ended, so it sends nothing,
    and press 2 sends once. Both used to go out and the reply joined their
    text, "Hosted reply 1Hosted reply 2" (TASK-33621.225)."""
    import asyncio
    import threading

    from tldw_chatbook.Chat import console_agent_bridge as bridge

    async with _reopened_after_a_kill(tmp_path, monkeypatch, "bare") as app:
        _chat_capture_off(app)
        assert [row[0] for row in _held_card(app)[1]] == ["Retry anyway", "Discard"]
        original = bridge._StreamingModelAdapter.chat_call
        entered = [threading.Event(), threading.Event()]
        release = [threading.Event(), threading.Event()]
        first_done = threading.Event()
        calls = []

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

        monkeypatch.setattr(bridge._StreamingModelAdapter, "chat_call", held)
        try:
            first = asyncio.create_task(_retry_anyway(app))
            assert await asyncio.to_thread(entered[0].wait, 60)
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
            second = asyncio.create_task(_retry_anyway(app))
            assert await asyncio.to_thread(entered[1].wait, 60)

            release[0].set()
            assert await asyncio.to_thread(first_done.wait, 60)
            await asyncio.sleep(0.2)

            assert app.sent == []  # its press ended: it never went out
            release[1].set()
            result = await asyncio.wait_for(second, 60)
        finally:
            for event in release:
                event.set()

        assert result.accepted, result.visible_copy
        assert len(app.sent) == 1
        assert _last(app, "assistant").content == "Hosted reply 1"
        assert app.store.dispatch_recovery_for_session(app.session.id) is None


@pytest.mark.asyncio
@pytest.mark.usefixtures("shut_down_console_controllers", "close_idle_handles")
@pytest.mark.parametrize("captured", [False, True], ids=["off", "on"])
async def test_a_cancelled_held_retry_response_keeps_its_card_and_its_worker_cannot_start(
    tmp_path, monkeypatch, captured
):
    """A held Retry response, agent path: press 1 is cancelled while its agent
    worker waits before provider entry, and press 2 follows. Nothing went
    out, so the card comes back with Retry response (owner decision 14).
    Press 1's worker then reaches provider entry: its press ended, so its
    start is refused once and the reply is left as it was; press 2 sends
    once. Press 1 used to fail the turn with an empty reply and no card
    (press 2: "No response recovery is available."), and its worker retried
    in place, turning the failed reply back to streaming (TASK-33621.223,
    review round 1)."""
    import asyncio
    import threading

    from tldw_chatbook.Chat import console_agent_bridge as bridge

    async with _traced_console(
        tmp_path, monkeypatch, hosted=True, project=captured
    ) as app:
        if not captured:
            _chat_capture_off(app)
        await _hold(app, monkeypatch)
        held = _held_card(app)
        reply_id = _last(app, "assistant").id
        original = bridge._StreamingModelAdapter.chat_call
        entered = [threading.Event(), threading.Event()]
        release = [threading.Event(), threading.Event()]
        first_done = threading.Event()
        adapters, outcomes = [], {}

        def held_call(self, **kwargs):
            if self not in adapters:
                adapters.append(self)
            index = adapters.index(self)
            first = index not in outcomes
            outcomes.setdefault(index, [])
            if first and index < 2:
                entered[index].set()
                release[index].wait(60)
            try:
                return original(self, **kwargs)
            except BaseException as error:
                outcomes[index].append(type(error).__name__)
                raise
            finally:
                if index == 0:
                    first_done.set()

        monkeypatch.setattr(bridge._StreamingModelAdapter, "chat_call", held_call)
        try:
            first = asyncio.create_task(_retry_anyway(app))
            assert await asyncio.to_thread(entered[0].wait, 60)
            first.cancel()
            try:
                await first
            except asyncio.CancelledError:
                pass
            assert _held_card(app) == held
            status = app.store.get_message(reply_id).status
            second = asyncio.create_task(_retry_anyway(app))
            assert await asyncio.to_thread(entered[1].wait, 60)

            release[0].set()
            assert await asyncio.to_thread(first_done.wait, 60)
            await asyncio.sleep(0.3)

            assert app.sent == []  # its press ended: it never went out
            assert outcomes[0] == ["TraceCallPersistenceError"]  # no retry in place
            assert app.store.get_message(reply_id).status == status
            release[1].set()
            result = await asyncio.wait_for(second, 60)
        finally:
            for event in release:
                event.set()

        assert result.accepted, result.visible_copy
        assert len(app.sent) == 1
        assert _last(app, "assistant").content == "Hosted reply 1"
        assert app.store.dispatch_recovery_for_session(app.session.id) is None


@pytest.mark.asyncio
@pytest.mark.usefixtures("shut_down_console_controllers", "close_idle_handles")
@pytest.mark.parametrize("queued", [False, True], ids=["manual", "queued"])
@pytest.mark.parametrize("plain_path", [False, True], ids=["agent", "plain"])
async def test_a_held_retry_response_whose_start_write_fails_keeps_its_card(
    tmp_path, monkeypatch, plain_path, queued
):
    """Capture Off: a held Retry response's own accepted -> dispatch_started
    write fails at provider entry. Nothing went out, so the card keeps Retry
    response, enabled, and its reply waits. On the agent path it showed the
    trace card ("Trace capture could not start...") behind which the card's
    actions were disabled (TASK-33621.223 review round 1); on the plain path
    it failed the reply and deleted the checkpoint. A queued turn's press
    lost its card on the agent path too: its trace refusal was not handed back
    (review round 2). Pressed again, it is sent once."""
    async with _traced_console(
        tmp_path, monkeypatch, hosted=True, plain_path=plain_path
    ) as app:
        _chat_capture_off(app)
        await _hold(app, monkeypatch, queued=queued)
        held = _held_card(app)

        result = await _hold_press(app, monkeypatch)

        assert app.sent == []
        assert result.visible_copy == "Accepted turn is retained for recovery."
        assert _held_card(app) == held
        assert _last(app, "assistant").status == "pending"

        assert (await _retry_anyway(app)).accepted

        assert len(app.sent) == 1
        assert app.store.dispatch_recovery_for_session(app.session.id) is None


async def _hold_press(app, monkeypatch):
    """Press Retry response while the checkpoint still cannot start."""
    with monkeypatch.context() as patch:

        def fails(*_args, **_kwargs):
            raise RuntimeError("dispatch did not start")

        patch.setattr(
            app.store.persistence.console_dispatch_repository, "cas_state", fails
        )
        return await _retry_anyway(app)


@pytest.mark.asyncio
@pytest.mark.usefixtures("shut_down_console_controllers", "close_idle_handles")
@pytest.mark.parametrize("plain_path", [False, True], ids=["agent", "plain"])
async def test_a_queued_held_retry_response_the_trace_refuses_keeps_its_card(
    tmp_path, monkeypatch, plain_path
):
    """A held Retry response of a turn sent from the prompt queue, Capture On:
    the trace refuses its call at the reservation. Nothing went out, so the
    card keeps Retry response, enabled (a queued turn has no trace card). On
    the agent path the refusal was not handed back for a queued turn: the run
    failed ("Agent run failed: trace capture could not be saved...") and the
    card and its checkpoint were gone (TASK-33621.223 review round 2). Pressed
    again, it is sent once."""
    from tldw_chatbook.Chat.console_trace_service import ConsoleTraceService

    async with _traced_console(
        tmp_path, monkeypatch, hosted=True, plain_path=plain_path
    ) as app:
        await _hold(app, monkeypatch, queued=True)
        held = _held_card(app)
        with monkeypatch.context() as patch:
            reserve = ConsoleTraceService.prepare_current_surface_delta

            def refused(self, *args, **kwargs):
                patch.setattr(
                    ConsoleTraceService, "prepare_current_surface_delta", reserve
                )
                raise ValueError("unsupported_surface_change")

            patch.setattr(ConsoleTraceService, "prepare_current_surface_delta", refused)
            result = await _retry_anyway(app)

        assert app.sent == []
        assert result.visible_copy == "Accepted turn is retained for recovery."
        assert _held_card(app) == held
        app.reservation_errors.clear()

        assert (await _retry_anyway(app)).accepted

        assert len(app.sent) == 1
        assert app.store.dispatch_recovery_for_session(app.session.id) is None


@pytest.mark.asyncio
@pytest.mark.usefixtures("shut_down_console_controllers", "close_idle_handles")
@pytest.mark.parametrize(
    ("ended_by", "plain_path"),
    [("cancel", False), ("stop", False), ("cancel", True)],
    ids=["cancel-agent", "stop-agent", "cancel-plain"],
)
@pytest.mark.parametrize("captured", [False, True], ids=["off", "on"])
async def test_a_held_press_ended_while_its_start_write_commits_sends_nothing(
    tmp_path, monkeypatch, captured, ended_by, plain_path
):
    """A held Retry response's own accepted -> dispatch_started write commits
    in its thread, which stalls before it returns, and the press ends there
    (its task is cancelled, or the user presses Stop). Its request never goes
    out after its press ended. The write did commit, so the card says
    delivery unknown with Retry anyway (ADR-079's conservative record), and
    pressing it sends once. On the agent path the worker used to send after
    its press ended and leave the chat stuck, "Another send is still
    preparing..."; a cancelled plain press left it stuck too, as on dev
    (TASK-33621.223 review round 3). A Stop on the plain path ends stopped
    with no card, as before."""
    import threading

    from tldw_chatbook.Chat import console_agent_bridge as bridge
    from tldw_chatbook.Chat.console_dispatch_checkpoint import (
        ConsoleDispatchCheckpointState,
    )

    async with _traced_console(
        tmp_path, monkeypatch, hosted=True, project=captured, plain_path=plain_path
    ) as app:
        if not captured:
            _chat_capture_off(app)
        await _hold(app, monkeypatch)
        repository = app.store.persistence.console_dispatch_repository
        write = repository.cas_state
        committed, release, worker_done = (
            threading.Event(),
            threading.Event(),
            threading.Event(),
        )

        def commit_then_stall(transition, *args, **kwargs):
            result = write(transition, *args, **kwargs)
            started = ConsoleDispatchCheckpointState.DISPATCH_STARTED
            if transition.new_state is started and not committed.is_set():
                committed.set()
                release.wait(60)
            return result

        call = bridge._StreamingModelAdapter.chat_call

        def first_call(self, **kwargs):
            try:
                return call(self, **kwargs)
            finally:
                worker_done.set()

        monkeypatch.setattr(repository, "cas_state", commit_then_stall)
        monkeypatch.setattr(bridge._StreamingModelAdapter, "chat_call", first_call)
        press = asyncio.create_task(_retry_anyway(app))
        try:
            assert await asyncio.to_thread(committed.wait, 60)
            if ended_by == "cancel":
                press.cancel()
            else:
                assert app.controller.stop_active_run()
            await asyncio.wait({press}, timeout=1)
        finally:
            release.set()
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.wait_for(press, 60)
        if not plain_path:  # its worker reaches provider entry, then gives up
            assert await asyncio.to_thread(worker_done.wait, 60)
        await asyncio.sleep(0.2)

        assert app.sent == []  # its press ended: it never went out
        assert _held_card(app) == (
            "Response delivery status is unknown.",
            [("Retry anyway", True), ("Discard", True)],
        )
        monkeypatch.setattr(repository, "cas_state", write)
        monkeypatch.setattr(bridge._StreamingModelAdapter, "chat_call", call)
        app.reservation_errors.clear()

        assert (await _retry_anyway(app)).accepted

        assert len(app.sent) == 1
        assert app.store.dispatch_recovery_for_session(app.session.id) is None
        assert (
            await app.controller.submit_draft("Next", session_id=app.session.id)
        ).accepted
        assert len(app.sent) == 2


@pytest.mark.asyncio
@pytest.mark.usefixtures("shut_down_console_controllers", "close_idle_handles")
async def test_a_held_press_cancelled_after_its_request_went_out_keeps_no_card(
    tmp_path, monkeypatch
):
    """Agent path, Capture Off: a held Retry response's request went out (its
    start finished), and the press is cancelled while the provider holds it.
    Only a press that ended before its request went out keeps its card: this
    one ends as before, its reply failed and no card offering a retry of a
    request that was answered (TASK-33621.223 review round 3)."""
    import threading

    replies, holding, release = [], threading.Event(), threading.Event()

    def held_by_the_provider():
        holding.set()
        release.wait(60)

    async with _traced_console(
        tmp_path, monkeypatch, hosted=True, replies=replies
    ) as app:
        _chat_capture_off(app)
        await _hold(app, monkeypatch)
        replies.append(held_by_the_provider)
        press = asyncio.create_task(_retry_anyway(app))
        try:
            assert await asyncio.to_thread(holding.wait, 60)
            press.cancel()
            await asyncio.wait({press}, timeout=1)
        finally:
            release.set()
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.wait_for(press, 60)

        assert app.store.dispatch_recovery_for_presentation(app.session.id) is None
        assert _last(app, "assistant").status == "failed"


MIXIN_UNSAVED = "Mix-in attempt could not be saved; response was not sent."


async def _settled(action):
    """The action's result; it must not raise."""
    try:
        return await action
    except Exception as error:  # noqa: BLE001 -- it used to raise
        raise AssertionError(f"the action raised {error!r}") from error


def _unsaved_mixins(patch):
    from tldw_chatbook.Chat.console_prompt_mixin_service import (
        ConsolePromptMixinService,
    )
    from tldw_chatbook.Chat.console_prompt_mixins import (
        MixinSnapshotUnavailableError,
    )

    async def unsaved(*_args, **_kwargs):
        raise MixinSnapshotUnavailableError("mixin_attempt_save_failed")

    patch.setattr(ConsolePromptMixinService, "accept_attempt", unsaved)


@pytest.mark.asyncio
@pytest.mark.usefixtures("shut_down_console_controllers", "close_idle_handles")
async def test_a_retry_of_another_reply_refused_beside_a_card_fails_only_that_reply(
    tmp_path, monkeypatch
):
    """Capture Off: reply 1 failed, and reply 2 holds a Retry response card.
    A Retry of reply 1 whose mix-in save fails ends reply 1 with the refusal's
    copy and leaves reply 2's card as it was. It used to raise out of
    retry_message, because the refusal was taken for the card's own
    (TASK-33621.224 review round 1)."""
    replies = [RuntimeError("provider down") for _ in range(8)]
    async with _traced_console(
        tmp_path, monkeypatch, hosted=True, replies=replies
    ) as app:
        _chat_capture_off(app)
        await app.controller.submit_draft("Hello", session_id=app.session.id)
        replies.clear()
        failed = _last(app, "assistant")
        assert failed.status == "failed"
        await _hold(app, monkeypatch, "And now?")
        held = _held_card(app)
        with monkeypatch.context() as patch:
            _unsaved_mixins(patch)

            result = await _settled(app.controller.retry_message(failed.id))

        assert (result.accepted, result.visible_copy) == (True, MIXIN_UNSAVED)
        assert app.store.get_message(failed.id).status == "failed"
        assert _held_card(app) == held
        assert app.sent == []


@pytest.mark.asyncio
@pytest.mark.usefixtures("shut_down_console_controllers", "close_idle_handles")
async def test_a_regenerate_refused_beside_another_devices_reply_restores_the_reply(
    tmp_path, monkeypatch
):
    """Capture Off: the latest reply has no checkpoint here (another device's,
    "Response was accepted but its delivery wasn't confirmed..."), which lets
    actions through. A Regenerate of the earlier reply whose mix-in save fails
    says why and keeps the earlier reply. It used to raise out of
    regenerate_message and leave the new reply pending (TASK-33621.224
    review round 1)."""
    from tldw_chatbook.Chat.console_chat_models import ConsoleDispatchRecoveryKind

    async with _reopened_after_a_kill(
        tmp_path, monkeypatch, "bare", kind="never_sent"
    ) as app:
        _chat_capture_off(app)
        with app.db.transaction() as cursor:
            cursor.execute("DELETE FROM console_dispatch_checkpoints")
        owner = app.store._hydrate_dispatch_recovery(
            app.session.id, app.session.persisted_conversation_id
        )
        assert owner.kind is ConsoleDispatchRecoveryKind.REMOTE_ACCEPTED
        assert app.controller.send_refusal_copy(app.session.id) is None
        earlier = next(
            row
            for row in app.store.messages_for_session(app.session.id)
            if row.role.value == "assistant"
        )
        with monkeypatch.context() as patch:
            _unsaved_mixins(patch)

            result = await _settled(app.controller.regenerate_message(earlier.id))

        assert (result.accepted, result.visible_copy) == (True, MIXIN_UNSAVED)
        assert [
            (row.status, row.content)
            for row in app.store.messages_for_session(app.session.id)
            if row.role.value == "assistant"
        ] == [("complete", earlier.content)]
        assert app.sent == []


@pytest.mark.asyncio
@pytest.mark.usefixtures("shut_down_console_controllers", "close_idle_handles")
@pytest.mark.parametrize(
    ("kind", "shape", "where"),
    [
        ("never_sent", "bare", "model"),
        ("first", "bare", "model"),
        ("never_sent", "agents_md", "model"),
        ("first", "bare", "bridge"),
        ("first", "bare", "plain"),
        ("never_sent", "agents_md", "plain"),
    ],
    ids=[
        "retry_response-bare",
        "retry_anyway-bare",
        "retry_response-agents_md",
        "retry_anyway-bare-bridge",
        "retry_anyway-bare-plain",
        "retry_response-agents_md-plain",
    ],
)
async def test_a_recovery_retry_that_fails_before_provider_entry_keeps_its_card(
    tmp_path, monkeypatch, kind, shape, where
):
    """After a reopen on the agent path: the Retry's run fails before its
    request reaches provider entry (its start gate never ran), so nothing went
    out. The card keeps its actions and its checkpoint, before and after a
    reopen of a database copy; only a settled turn deletes them. It used to
    fail the reply and delete the checkpoint (TASK-33621.235). Pressed again it
    is sent once."""
    from tldw_chatbook.Chat.console_agent_bridge import _StreamingModelAdapter

    async with _reopened_after_a_kill(
        tmp_path, monkeypatch, shape, kind=kind, plain_path=where == "plain"
    ) as app:
        if shape == "bare":
            _chat_capture_off(app)
        before, state = _held_card(app), _checkpoint_row(app)[0]
        with monkeypatch.context() as patch:

            def before_entry(*_args, **_kwargs):
                raise RuntimeError("failed before provider entry")

            if where == "model":  # the loop's outcome is a failed run
                patch.setattr(_StreamingModelAdapter, "chat_call", before_entry)
            elif where == "plain":  # the plain path's catch-all
                patch.setattr(
                    type(app.gateway), "_trace_dispatch_admission", before_entry
                )
            else:  # the run raises outside the loop (the catch-all)
                patch.setattr(app.controller._agent_bridge, "run_reply", before_entry)
            result = await _retry_anyway(app)

        assert app.sent == []
        assert result.visible_copy.startswith(
            "Provider error" if where == "plain" else "Agent run failed"
        )
        assert _held_card(app) == before
        assert _checkpoint_row(app)[0] == state
        copy = tmp_path / "after.sqlite"
        _db_copy(app, copy)
        assert _reopened_labels(copy, app.session.persisted_conversation_id) == [
            label for label, _enabled in before[1]
        ]

        assert (await _retry_anyway(app)).accepted
        assert len(app.sent) == 1
        assert app.store.dispatch_recovery_for_session(app.session.id) is None


@pytest.mark.asyncio
@pytest.mark.usefixtures("shut_down_console_controllers", "close_idle_handles")
async def test_an_agent_retry_that_fails_after_provider_entry_ends_as_before(
    tmp_path, monkeypatch
):
    """The other side of TASK-33621.235: the Retry's request went out and the
    provider failed it, so its reply is failed and no card offers a retry of a
    request that was sent."""
    async with _reopened_after_a_kill(
        tmp_path, monkeypatch, "bare", kind="first"
    ) as app:
        _chat_capture_off(app)
        from Tests.Chat.test_console_trace_action_calls import _unauthorized

        app.replies.append(_unauthorized())
        await _retry_anyway(app)
        assert len(app.sent) == 0

        assert app.store.dispatch_recovery_for_presentation(app.session.id) is None
        assert _last(app, "assistant").status == "failed"


@pytest.mark.asyncio
@pytest.mark.usefixtures("shut_down_console_controllers", "close_idle_handles")
@pytest.mark.parametrize("kind", ["never_sent", "first"])
async def test_an_agent_retry_refused_at_project_setup_keeps_its_card(
    tmp_path, monkeypatch, kind
):
    """A recovery Retry reaches the project-setup refusal when the chat pins a
    folder binding whose locator changed since the turn (after a reopen the
    pinned binding no longer resolves, and nothing can ask for a new one). It
    sent nothing, so the card keeps its actions and checkpoint with the
    refusal's copy, before and after a reopen of a database copy; it used to
    fail the reply and delete the checkpoint (TASK-33621.235). With the binding
    back, pressing it again sends once."""
    async with _reopened_after_a_kill(
        tmp_path, monkeypatch, "agents_md", kind=kind
    ) as app:
        pinned = app.session.project_instruction_state
        before, state = _held_card(app), _checkpoint_row(app)[0]
        app.store.set_session_project_instruction_state(
            app.session.id,
            replace(
                pinned,
                working_folder_binding_id="project-folder",
                working_folder_locator_fingerprint="stale",
            ),
        )
        result = await _retry_anyway(app)

        assert app.sent == []
        assert (result.accepted, result.visible_copy) == (False, "choose_binding")
        assert _held_card(app) == before
        assert _checkpoint_row(app)[0] == state
        copy = tmp_path / "after.sqlite"
        _db_copy(app, copy)
        assert _reopened_labels(copy, app.session.persisted_conversation_id) == [
            label for label, _enabled in before[1]
        ]

        app.store.set_session_project_instruction_state(app.session.id, pinned)
        assert (await _retry_anyway(app)).accepted
        assert len(app.sent) == 1
        assert app.store.dispatch_recovery_for_session(app.session.id) is None



@pytest.mark.asyncio
@pytest.mark.usefixtures("shut_down_console_controllers", "close_idle_handles")
async def test_a_stop_on_a_retry_that_fails_before_provider_entry_ends_stopped(
    tmp_path, monkeypatch
):
    """The user's Stop settles the turn on purpose: it ends stopped with no
    card, although the run then fails before provider entry. A Stop cancels the
    run's task (or ends its outcome cancelled), so the failed-outcome exit never
    sees it and needs no Stop clause (TASK-33621.235 review)."""
    import time

    from tldw_chatbook.Chat.console_agent_bridge import _StreamingModelAdapter

    async with _reopened_after_a_kill(
        tmp_path, monkeypatch, "bare", kind="first"
    ) as app:
        _chat_capture_off(app)
        loop = asyncio.get_running_loop()

        def stopped_then_failed(*_args, **_kwargs):
            loop.call_soon_threadsafe(app.controller.stop_active_run)
            time.sleep(0.5)
            raise RuntimeError("failed before provider entry")

        monkeypatch.setattr(_StreamingModelAdapter, "chat_call", stopped_then_failed)
        await _retry_anyway(app)

        assert app.sent == []
        assert app.store.dispatch_recovery_for_presentation(app.session.id) is None
        assert _last(app, "assistant").status == "stopped"


# ADR-337 amendments of 2026-12-06 (owner decisions 17 and 18; TASK-33621.242
# and TASK-33621.243). Real controller, only the hosted provider faked.

_AGENT_SHAPES = ["bare", "agents_md", "mixins", "agents_md+mixins"]


async def _three_captured(app):
    from Tests.Chat.test_console_trace_action_calls import (
        _assert_traced_as_sent,
        _send,
    )

    for text in ("After the compaction", "And then?", "Finally?"):
        await _send(app, text)
        _assert_traced_as_sent(app, every_request=False)


@pytest.mark.asyncio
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
    from Tests.Chat.test_console_trace_action_calls import (
        _call_rows,
        _console as traced,
        _send,
        _stop_a_continue,
    )

    replies = []
    async with traced(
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


@pytest.mark.asyncio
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
    from Tests.Chat.test_console_trace_action_calls import (
        _call_rows,
        _console as traced,
        _last,
        _send,
    )

    async with traced(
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
    from Tests.Chat.test_console_trace_action_calls import _last, _send

    await _send(app, "Hello")
    await _send(app, "And now?")
    await _send(app, "Later")
    app.store.delete_message(_last(app, "user").id)
    await _send(app, "After the deleted message")


@pytest.mark.asyncio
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
    from Tests.Chat.test_console_trace_action_calls import (
        _call_rows,
        _console as traced,
        _last,
    )
    from tldw_chatbook.Chat import console_trace_rewritten_tail as tails
    from tldw_chatbook.Chat.console_trace_service import ConsoleTraceService

    async with traced(tmp_path, monkeypatch, project=True, hosted=True) as app:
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


@pytest.mark.asyncio
@pytest.mark.usefixtures("shut_down_console_controllers")
async def test_a_skipped_reply_that_gains_text_before_binding_is_refused_after_compact_now(
    tmp_path, monkeypatch
):
    """The skip decision 17 admits is proven again at dispatch binding: the
    stopped Continue's empty reply gains text between planning and binding, so
    the binding refuses (`rewritten_tail_unavailable`) and nothing is sent
    (TASK-33621.242)."""
    from Tests.Chat.test_console_trace_action_calls import (
        _call_rows,
        _console as traced,
        _send,
        _stop_a_continue,
    )
    from tldw_chatbook.Chat import console_trace_rewritten_tail as tails
    from tldw_chatbook.Chat.console_trace_service import ConsoleTraceService

    replies = []
    async with traced(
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
