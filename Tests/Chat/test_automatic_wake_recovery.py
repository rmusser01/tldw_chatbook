"""Saved results and uncertain attempts are discovered without attention badges."""

import asyncio
import threading

import pytest

from Tests.Chat.test_automatic_wake_budget import (
    close_rig,
    result_for,
)
from Tests.Chat.test_console_fleet_wake import (
    _controller_rig,
    _drain,
    _settle,
    _survivor,
    _terminal_subagent_run,
)
from tldw_chatbook.Chat.chat_conversation_service import ChatConversationService
from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
from tldw_chatbook.Chat.console_conversation_hydration import (
    console_messages_from_conversation_tree,
)
from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole, ConsoleRunStatus
from tldw_chatbook.Chat.console_execution_owner import ConsoleExecutionOwner
from tldw_chatbook.Chat.console_fleet_wake import ConsoleFleetWakeCoordinator
from Tests.Chat.console_controller_factory import bind_fleet_marks

pytestmark = pytest.mark.bootstrap_profile


@pytest.fixture
def rig(tmp_path):
    with ConsoleExecutionOwner.acquire(tmp_path / "runs.db") as owner:
        resources = _controller_rig(tmp_path, execution_owner=owner)
        yield resources
        assert resources[2].close_idle_connections()


def replacement(rig):
    controller = rig[7]
    wake = ConsoleFleetWakeCoordinator(controller)
    controller._fleet_wake = wake
    bind_fleet_marks(controller, rig[1])
    wake.wire()
    return wake


@pytest.mark.asyncio
async def test_known_unclaimed_result_is_recovered_without_an_unseen_mark(rig):
    _, _, db, _, session, gateway, _, _ = rig
    chain = db.automatic_work.create_chain(session.id, root_submission_id="manual")
    child = result_for(rig, chain)
    wake = replacement(rig)
    try:
        await wake.recover()
        assert await _settle(lambda: db.get_run(child)["wake_delivered_at"] is not None)
        assert len(gateway.payloads) == 1
    finally:
        await close_rig(rig)


@pytest.mark.asyncio
@pytest.mark.parametrize("accepted", [False, True])
async def test_interrupted_attempt_stays_paused_after_its_badge_was_cleared(
    rig, accepted
):
    _, _, db, _, session, gateway, _, _ = rig
    chain = db.automatic_work.create_chain(session.id, root_submission_id="manual")
    child = result_for(rig, chain)
    db.automatic_work.claim_wake(
        chain,
        attempt_id="old",
        owner_id="previous-runtime",
        session_id=session.id,
        run_ids=[child],
    )
    if accepted:
        db.automatic_work.accept_wake("old", owner_id="previous-runtime")
    wake = replacement(rig)
    try:
        await wake.recover()
        assert wake.has_pending(session.id)
        assert wake.pause_reason(session.id) == "interrupted_work"
        snapshot = db.automatic_work.snapshot(chain)
        assert snapshot.status == "review_required"
        assert snapshot.used["generation"] + snapshot.reserved["generation"] == 1
        assert gateway.payloads == []
        assert db.get_run(child)["wake_delivered_at"] is None
    finally:
        await close_rig(rig)


@pytest.mark.asyncio
async def test_remount_seeding_does_not_recover_or_invalidate_a_live_owner(rig):
    _, _, db, _, session, _, _, controller = rig
    wake = controller.fleet_wake
    chain = db.automatic_work.create_chain(session.id, root_submission_id="manual")
    child = result_for(rig, chain)
    db.automatic_work.claim_wake(
        chain,
        attempt_id="live",
        owner_id=wake._owner_id,
        session_id=session.id,
        run_ids=[child],
    )
    db.automatic_work.accept_wake("live", owner_id=wake._owner_id)
    try:
        wake.seed_from_marks()
        db.close()
        assert (
            db.automatic_work.read_attempt("live", owner_id=wake._owner_id).state
            == "accepted"
        )
        assert db.automatic_work.snapshot(chain).status == "active"
    finally:
        await close_rig(rig)


@pytest.mark.asyncio
async def test_failed_startup_audit_is_visible_and_never_admits_work(rig, monkeypatch):
    import sqlite3

    wake = replacement(rig)
    notices = []
    wake.delivery_ui_hook = notices.append

    def fail_audit(**kwargs):
        raise sqlite3.OperationalError("recovery write failed")

    monkeypatch.setattr(rig[2].automatic_work, "recover", fail_audit)
    try:
        await wake.recover()
        assert not await wake.wait_for_recovery()
        assert wake.pause_reason(rig[4].id) == "history_unavailable"
        assert notices == [rig[4].id]
        assert rig[5].payloads == []
    finally:
        await close_rig(rig)


@pytest.mark.asyncio
async def test_a_console_with_no_runs_db_has_nothing_to_recover(rig):
    """TASK-38971: with no agent-runs DB there is no wake to audit.

    The bridge, and the runs DB it carries, is absent when there is no
    durable ChaChaNotes DB. ``recover`` still read
    ``self._runs_db().automatic_work``, raised AttributeError, logged "wake
    recovery failed" and kept goal runs fenced as ``history_unavailable``
    for the runtime's life, since recovery runs once.
    """
    from loguru import logger

    rig[7]._agent_bridge = None
    wake = replacement(rig)
    warnings = []
    sink = logger.add(warnings.append, format="{message}", level="WARNING")
    try:
        await wake.recover()
        assert await wake.wait_for_recovery()
        assert wake.recovery_result is None
        assert wake.pause_reason(rig[4].id) is None
        assert not [line for line in warnings if "wake recovery failed" in line]
    finally:
        logger.remove(sink)
        await close_rig(rig)


@pytest.mark.asyncio
async def test_workflow_projection_without_saved_workflows_cannot_fence_delivery(
    rig, monkeypatch
):
    """TASK-40717: with workflow runs off and no saved workflow, the runtime's
    workflow recovery projection still built the workflow service. When that
    raised ("Native workflow stores are unavailable"), wake recovery stayed
    unready for the session and no sub-agent result reached an ordinary chat.
    """
    from types import SimpleNamespace

    from tldw_chatbook.Agents import run_log
    from tldw_chatbook.Chat.console_runtime import ConsoleRuntime

    monkeypatch.setattr(
        run_log,
        "_setting",
        lambda key, default: False if key == "workflow_runs_enabled" else default,
    )
    _, _, db, _, session, gateway, _, _ = rig
    chain = db.automatic_work.create_chain(session.id, root_submission_id="manual")
    child = result_for(rig, chain)
    runtime = ConsoleRuntime(None)
    # No persistence: building the workflow service raises.
    runtime.set_chat_controller(
        SimpleNamespace(
            _agent_bridge=SimpleNamespace(runs_db=db),
            store=SimpleNamespace(persistence=None, sessions=list),
        )
    )
    wake = replacement(rig)
    wake._recovery_projection = runtime._project_workflow_recovery
    try:
        await wake.recover()
        assert await wake.wait_for_recovery()
        assert getattr(runtime, "_workflow_service", None) is None
        assert await _settle(lambda: db.get_run(child)["wake_delivered_at"] is not None)
        assert len(gateway.payloads) == 1
    finally:
        await close_rig(rig)


@pytest.mark.asyncio
async def test_recovery_failure_explains_results_in_a_later_resumed_session(
    rig, monkeypatch
):
    db, store, session = rig[2], rig[3], rig[4]
    chain = db.automatic_work.create_chain(session.id, root_submission_id="manual")
    result_for(rig, chain)
    store.close_session(session.id)
    assert store.sessions() == []
    wake = replacement(rig)

    def fail_audit(**kwargs):
        raise OSError("history unavailable")

    monkeypatch.setattr(db.automatic_work, "recover", fail_audit)
    try:
        await wake.recover()
        resumed = store.create_session(title="Resumed")
        resumed.persisted_conversation_id = session.id
        assert wake.seed_from_marks() == 1
        assert wake.has_pending(session.id)
        assert wake.pause_reason(session.id) == "history_unavailable"
        assert not await wake.wait_for_recovery()
    finally:
        await close_rig(rig)


@pytest.mark.asyncio
@pytest.mark.parametrize("move", ["binding", "persistence", "close"])
async def test_a_wake_whose_owner_moves_during_its_reply_save_is_refused(rig, move):
    """TASK-39159: a wake's pre-provider reply save (TASK-39119) adopted the
    saved row only when the chat's binding was unchanged, but went on to the
    provider either way, so the reply streamed into a row whose saved copy was
    not linked to it. The save is held while the chat is rebound (or its
    persistence replaced), as a manual turn's mix-in attempt would be refused.
    Every turn that reaches the provider must stream into an adopted row.
    A plain close in that window (review r13p-rev1 M3) ends the turn as a
    closed session, not as a refusal written into the closed chat."""
    chacha, _, runs_db, store, session, gateway, _, controller = rig
    try:
        persistence = store.persistence
        real_save = persistence.save_pending_assistant
        entered, release = threading.Event(), threading.Event()
        saved: list[str] = []

        def held_save(conversation_id, message_id, *args):
            real_save(conversation_id, message_id, *args)
            saved.append(message_id)
            if len(saved) == 1:
                entered.set()
                release.wait(10)

        persistence.save_pending_assistant = held_save
        adopted_at_entry: list[bool] = []

        def provider_entered():
            reply = next(
                row
                for row in reversed(store.messages_for_session(session.id))
                if row.role is ConsoleMessageRole.ASSISTANT
            )
            adopted_at_entry.append(reply.persisted_message_id is not None)

        gateway.on_stream = provider_entered
        outcomes: list[object] = []
        real_submit = controller.submit_draft

        async def recorded_submit(*args, **kwargs):
            try:
                result = await real_submit(*args, **kwargs)
            except BaseException as exc:
                outcomes.append(exc)
                raise
            outcomes.append(result)
            return result

        controller.submit_draft = recorded_submit
        _parent, run_id = _terminal_subagent_run(runs_db, session.id)
        wake = replacement(rig)
        wake.on_fleet_drained(  # Wired on the test's loop.
            _drain(session.id, _survivor(run_id, session_id=session.id))
        )
        try:
            assert await _settle(entered.is_set), "the wake never saved its reply row"
            if move == "binding":
                store.rebind_persisted_conversation(session.id, None)
                store.rebind_persisted_conversation(session.id, session.id)
            elif move == "persistence":
                store.persistence = ChatPersistenceService(chacha)
            else:
                # The close fence removes this task from the delivery registry.
                (delivery,) = (
                    task for task, cid in wake._delivery_tasks.items() if cid == session.id
                )
                ticket = controller.begin_session_close(
                    session.id,
                    expected_revision=controller.lifecycle_impact(
                        session_id=session.id
                    ).revision,
                )
                controller.finalize_session_close(ticket)
                assert all(row.id != session.id for row in store.sessions())
        finally:
            release.set()

        if move == "close":
            assert await _settle(lambda: outcomes and delivery.done(), 10), (
                "the wake turn and its delivery did not settle"
            )
            assert adopted_at_entry == [] and gateway.payloads == []
            (outcome,) = outcomes
            assert getattr(outcome, "visible_copy", outcome) == "Session closed.", outcome
            assert outcome.terminal_status is not ConsoleRunStatus.BLOCKED, outcome
            row = chacha.get_connection().execute(
                "SELECT conversation_id, content, deleted FROM messages WHERE id=?",
                (saved[0],),
            ).fetchone()
            # TASK-40313: the refused save's row is tombstoned, not left live.
            assert tuple(row) == (session.id, "", 1), tuple(row)
            return

        refused = "The chat changed while the reply was being saved; response was not sent."

        def refusal_rows():
            return [
                row
                for row in store.messages_for_session(session.id)
                if row.role is ConsoleMessageRole.SYSTEM and row.content == refused
            ]

        await _settle(lambda: adopted_at_entry or refusal_rows())
        assert adopted_at_entry in ([], [True]) and False not in adopted_at_entry, (
            f"a wake reached the provider with its reply row unadopted: {adopted_at_entry}"
        )
        assert refusal_rows(), (
            "the moved wake was not refused before the provider: "
            f"{controller.run_state_for(session.id)!r} "
            f"{[r.content for r in store.messages_for_session(session.id) if r.role is ConsoleMessageRole.SYSTEM]}"
        )
        first = store.get_message(saved[0])
        assert first.persisted_message_id is None, "the moved save was adopted"
        row = chacha.get_connection().execute(
            "SELECT conversation_id, content, deleted FROM messages WHERE id=?",
            (saved[0],),
        ).fetchone()
        assert tuple(row) == (session.id, "", 1), tuple(row)
    finally:
        await close_rig(rig)


@pytest.mark.asyncio
@pytest.mark.parametrize("move", ["close", "begun_close", "save_failed"])
async def test_a_close_during_a_manual_mixin_save_reports_session_closed(rig, move):
    """TASK-41137: a regenerate's mix-in attempt save is held while the chat
    closes. The refusal the close produces (``mixin_attempt_owner_changed``)
    read as "Mix-in attempt could not be saved"; a close ends the turn as every
    close path does (TASK-22690). A save that fails on its own keeps that copy.
    ``begun_close`` (review r15co-rev1) commits the close without finalizing it,
    so the session still exists, and the save fails: only the committed-close
    generation can tell that refusal is a close."""
    _, _, _, store, session, _, _, controller = rig
    persistence = store.persistence
    entered, release = threading.Event(), threading.Event()
    turn = None
    try:
        first = await controller.submit_draft("hello", session_id=session.id)
        real_attempt = persistence.save_conversation_mixin_attempt

        def held_attempt(conversation_id, **kwargs):
            entered.set()
            release.wait(10)
            if move in {"save_failed", "begun_close"}:
                raise RuntimeError("attempt save failed")
            return real_attempt(conversation_id, **kwargs)

        persistence.save_conversation_mixin_attempt = held_attempt
        turn = asyncio.create_task(
            controller.regenerate_message(first.assistant_message_id)
        )
        try:
            assert await _settle(entered.is_set), "the attempt was never saved"
            if move != "save_failed":
                ticket = controller.begin_session_close(
                    session.id,
                    expected_revision=controller.lifecycle_impact(
                        session_id=session.id
                    ).revision,
                )
            if move == "close":
                controller.finalize_session_close(ticket)
        finally:
            release.set()
        result = await asyncio.wait_for(turn, 10)
        state = controller.run_state_for(session.id)
        if move != "save_failed":
            assert result.visible_copy == "Session closed.", result
            assert (state.status, state.visible_copy) == (
                ConsoleRunStatus.STOPPED,
                "Session closed.",
            ), state
        else:
            saved = "Mix-in attempt could not be saved; response was not sent."
            assert result.visible_copy == saved, result
            assert (state.status, state.visible_copy) == (
                ConsoleRunStatus.BLOCKED,
                saved,
            ), state
    finally:
        release.set()
        if turn is not None and not turn.done():
            turn.cancel()
        await close_rig(rig)


def _reopened_reply_states(chacha, conversation_id):
    """Each assistant row's generation state as a reopened chat hydrates it."""
    tree = ChatConversationService(chacha).get_conversation_tree(
        conversation_id, depth_cap=10_000, root_limit=10_000
    )
    return {
        node.persisted_message_id: node.assistant_generation_state
        for node in console_messages_from_conversation_tree(tree, db=chacha)
        if node.role is ConsoleMessageRole.ASSISTANT
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["automatic", "manual"])
async def test_a_refused_attempt_leaves_no_pending_reply_when_reopened(rig, path):
    """TASK-40313: both pre-provider saves write an empty ``accepted`` reply
    row; a refusal after the save (the chat rebound meanwhile) left that row
    behind, and a reopened chat read it as "Response accepted; waiting for
    dispatch.". Automatic: a wake's pending reply save (TASK-39159). Manual:
    a regenerate's mix-in attempt save, whose ``pending_assistant`` row it is."""
    chacha, _, runs_db, store, session, _, _, controller = rig
    persistence = store.persistence
    entered, release = threading.Event(), threading.Event()
    saved: list[str] = []
    turn = None
    try:
        if path == "manual":
            first = await controller.submit_draft("hello", session_id=session.id)
            real_attempt = persistence.save_conversation_mixin_attempt

            def held_attempt(conversation_id, **kwargs):
                real_attempt(conversation_id, **kwargs)
                saved.append(kwargs["batch"].assistant_message_id)
                entered.set()
                release.wait(10)

            persistence.save_conversation_mixin_attempt = held_attempt
            turn = asyncio.create_task(
                controller.regenerate_message(first.assistant_message_id)
            )
        else:
            real_reply = persistence.save_pending_assistant

            def held_reply(conversation_id, message_id, *args):
                real_reply(conversation_id, message_id, *args)
                saved.append(message_id)
                entered.set()
                release.wait(10)

            persistence.save_pending_assistant = held_reply
            _parent, run_id = _terminal_subagent_run(runs_db, session.id)
            replacement(rig).on_fleet_drained(
                _drain(session.id, _survivor(run_id, session_id=session.id))
            )
        try:
            assert await _settle(entered.is_set), "the reply row was never saved"
            store.rebind_persisted_conversation(session.id, None)
            store.rebind_persisted_conversation(session.id, session.id)
        finally:
            release.set()
        if turn is not None:
            result = await asyncio.wait_for(turn, 10)
            assert result.visible_copy == (
                "Mix-in attempt could not be saved; response was not sent."
            ), result
        else:
            refused = (
                "The chat changed while the reply was being saved; "
                "response was not sent."
            )
            assert await _settle(
                lambda: any(
                    row.content == refused
                    for row in store.messages_for_session(session.id)
                )
            ), "the moved wake was not refused"
        (refused_id,) = saved
        assert store.get_message(refused_id).persisted_message_id is None
        states = _reopened_reply_states(chacha, session.id)
        assert refused_id not in states, states
        assert "accepted" not in states.values(), states
    finally:
        release.set()
        if turn is not None and not turn.done():
            turn.cancel()
        await close_rig(rig)

