"""Real accepted warmup and unknown checkpoint handoff cancellation."""

import asyncio
import sqlite3

import pytest

from Tests.Chat.test_console_agent_swap import (
    _controller,
    _disable_project_instructions_for_legacy_agent_swap_tests,  # noqa: F401
)
from Tests.fixtures.agent_dispatch_resources import owned_agent_databases  # noqa: F401

pytestmark = pytest.mark.bootstrap_profile


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", ["trace", "agent", "memory"])
@pytest.mark.parametrize("action", ["cancel", "stop", "shutdown"])
async def test_original_accepted_warmup_cancellation_preserves_dispatch_truth(
    tmp_path, monkeypatch, boundary, action
):
    controller, store, database = _controller(tmp_path, [], enabled=boundary == "agent")
    entered, release = asyncio.Event(), asyncio.Event()
    name = {
        "trace": "_wait_for_trace_maintenance_dispatch",
        "agent": "_compose_agent_request_providers",
        "memory": "_apply_conversation_memory_preflight",
    }[boundary]
    original = getattr(controller, name)
    if boundary == "trace":
        controller.pause_trace_maintenance_dispatch()

    async def held_warmup(*args, **kwargs):
        if boundary == "trace":
            entered.set()
            return await original(*args, **kwargs)
        result = await original(*args, **kwargs)
        entered.set()
        await release.wait()
        return result

    monkeypatch.setattr(controller, name, held_warmup)
    pending = asyncio.create_task(controller.submit_draft("saved warmup user"))
    shutdown = None
    try:
        await asyncio.wait_for(entered.wait(), 5)
        session = store.ensure_session()
        recovery = store.dispatch_recovery_for_session(session.id)
        assert recovery.checkpoint.state.value == "accepted"
        assert not recovery.in_flight
        assert controller.provider_gateway.calls == 0
        if boundary == "trace":
            assert set(database._maintenance_participant.connections) == {
                database._thread_local.conn
            }
        if action == "stop":
            assert controller.stop_active_run(record_user_stop=False)
        elif action == "shutdown":
            shutdown = asyncio.create_task(controller.shutdown())
        else:
            pending.cancel()
        result = await pending
        assert result.accepted
        assert result.provider_started is False
        assert result.terminal_status.value == (
            "stopped" if action == "stop" else "blocked"
        )
        assert controller.provider_gateway.calls == 0
        assert (
            store.persistence.db.get_message_by_id(recovery.checkpoint.user_message_id)[
                "content"
            ]
            == "saved warmup user"
        )
        if shutdown is not None:
            await shutdown
    finally:
        release.set()
        controller.resume_trace_maintenance_dispatch()
        await asyncio.gather(
            *(task for task in (pending, shutdown) if task is not None),
            return_exceptions=True,
        )
        await controller.shutdown()
        database.close()
        store.persistence.db.close()


@pytest.mark.asyncio
async def test_committed_then_failed_cas_does_not_become_proven_accepted_discard(
    tmp_path, monkeypatch
):
    controller, store, database = _controller(tmp_path, [], enabled=False)
    repository = store.persistence.console_dispatch_repository
    cas = repository.cas_state

    def committed_then_failed(transition):
        result = cas(transition)
        assert result.status.value == "committed"
        raise sqlite3.OperationalError("handoff outcome unavailable")

    monkeypatch.setattr(repository, "cas_state", committed_then_failed)
    try:
        result = await controller.submit_draft("saved unknown user")
        session = store.ensure_session()
        read = repository.read_for_session(session.persisted_conversation_id)
        assert read.checkpoint.state.value == "dispatch_started"
        assert result.accepted
        assert result.terminal_status.value == "blocked"
        assert result.provider_started is True
        assert controller.provider_gateway.calls == 0
        assert store.dispatch_recovery_for_session(session.id) is not None
    finally:
        await controller.shutdown()
        database.close()
        store.persistence.db.close()


@pytest.mark.asyncio
async def test_unreadable_preentry_checkpoint_never_authorizes_stop_discard(
    tmp_path, monkeypatch
):
    controller, store, database = _controller(tmp_path, [], enabled=False)
    entered = asyncio.Event()
    wait = controller._wait_for_trace_maintenance_dispatch
    repository = store.persistence.console_dispatch_repository

    async def observed_wait():
        entered.set()
        await wait()

    def unreadable(_conversation_id):
        raise OSError("checkpoint read unavailable")

    controller.pause_trace_maintenance_dispatch()
    monkeypatch.setattr(
        controller, "_wait_for_trace_maintenance_dispatch", observed_wait
    )
    pending = asyncio.create_task(controller.submit_draft("saved unreadable user"))
    try:
        await asyncio.wait_for(entered.wait(), 5)
        session = store.ensure_session()
        recovery = store.dispatch_recovery_for_session(session.id)
        monkeypatch.setattr(repository, "read_for_session", unreadable)
        assert controller.stop_active_run(record_user_stop=False)
        result = await pending
        assert result.accepted
        assert result.terminal_status.value == "blocked"
        assert result.provider_started is True
        assert controller.provider_gateway.calls == 0
        assert (
            store.persistence.db.get_message_by_id(recovery.assistant_message_id)[
                "assistant_generation_state"
            ]
            == "accepted"
        )
    finally:
        controller.resume_trace_maintenance_dispatch()
        await asyncio.gather(pending, return_exceptions=True)
        await controller.shutdown()
        database.close()
        store.persistence.db.close()


@pytest.mark.asyncio
async def test_provider_resume_reentry_preserves_outer_stop_registration(
    tmp_path, monkeypatch
):
    controller, store, database = _controller(tmp_path, [], enabled=False)
    entered, release = asyncio.Event(), asyncio.Event()
    preflight = controller._apply_conversation_memory_preflight
    observations = {}

    async def held_preflight(*args, **kwargs):
        result = await preflight(*args, **kwargs)
        continuation = next(iter(controller._durable_postcommit_continuations.values()))
        task = asyncio.current_task()
        observations["registered"] = task in continuation.stop_requests
        # Exercise the real local-publication prerequisite on the same task.
        await controller.resume_durable_postcommit(
            continuation.preparation_id, continue_to_provider=False
        )
        observations["prerequisite_registered"] = task in continuation.stop_requests
        observations["prerequisite_intent"] = continuation.stop_requests.get(task)
        continuation.stop_requests[task] = True
        duplicate = await controller.resume_durable_postcommit(
            continuation.preparation_id
        )
        observations["duplicate_accepted"] = duplicate.accepted
        observations["outer_intent"] = continuation.stop_requests.get(task)
        entered.set()
        await release.wait()
        return result

    monkeypatch.setattr(
        controller, "_apply_conversation_memory_preflight", held_preflight
    )
    pending = asyncio.create_task(controller.submit_draft("saved reentry user"))
    try:
        await asyncio.wait_for(entered.wait(), 5)
        assert observations == {
            "registered": True,
            "prerequisite_registered": True,
            "prerequisite_intent": None,
            "duplicate_accepted": False,
            "outer_intent": True,
        }
        assert controller.stop_active_run(record_user_stop=False)
        result = await pending
        assert result.provider_started is False
        assert result.terminal_status.value == "stopped"
        assert controller.provider_gateway.calls == 0
        assert not controller._durable_postcommit_continuations
    finally:
        release.set()
        await asyncio.gather(pending, return_exceptions=True)
        await controller.shutdown()
        database.close()
        store.persistence.db.close()


@pytest.mark.asyncio
async def test_ambiguous_registered_preentry_tasks_do_not_authorize_stop(
    tmp_path, monkeypatch
):
    controller, store, database = _controller(tmp_path, [], enabled=False)
    entered, release = asyncio.Event(), asyncio.Event()
    preflight = controller._apply_conversation_memory_preflight

    async def held_preflight(*args, **kwargs):
        result = await preflight(*args, **kwargs)
        entered.set()
        await release.wait()
        return result

    monkeypatch.setattr(
        controller, "_apply_conversation_memory_preflight", held_preflight
    )
    pending = asyncio.create_task(controller.submit_draft("saved ambiguous user"))
    extra = asyncio.create_task(release.wait())
    try:
        await asyncio.wait_for(entered.wait(), 5)
        continuation = next(iter(controller._durable_postcommit_continuations.values()))
        assert set(continuation.stop_requests) == {pending}
        # Deliberately corrupt only eligibility, not the native checkpoint.
        continuation.stop_requests[extra] = None
        assert not controller.stop_active_run()
        assert not pending.cancelling()
        assert not extra.cancelling()
        continuation.stop_requests.pop(extra)
        pending.cancel()
        result = await pending
        assert result.terminal_status.value == "blocked"
        assert result.provider_started is False
        assert not continuation.stop_requests
    finally:
        release.set()
        await asyncio.gather(pending, extra, return_exceptions=True)
        await controller.shutdown()
        database.close()
        store.persistence.db.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("projection", ["marker", "state"])
async def test_committed_stop_discard_releases_activity_when_projection_fails(
    tmp_path, monkeypatch, projection
):
    controller, store, database = _controller(tmp_path, [], enabled=True)
    entered, release = asyncio.Event(), asyncio.Event()
    compose = controller._compose_agent_request_providers

    async def held_compose(*args, **kwargs):
        result = await compose(*args, **kwargs)
        entered.set()
        await release.wait()
        return result

    monkeypatch.setattr(controller, "_compose_agent_request_providers", held_compose)
    pending = asyncio.create_task(controller.submit_draft("saved projection user"))
    try:
        await asyncio.wait_for(entered.wait(), 5)
        session = store.ensure_session()
        recovery = store.dispatch_recovery_for_session(session.id)
        append = store.append_message
        set_state = controller._set_run_state

        def failing_append(*args, **kwargs):
            if kwargs.get("content") == "Response stopped by user.":
                raise RuntimeError("marker projection failed")
            return append(*args, **kwargs)

        def failing_state(state, **kwargs):
            if state.status.value == "stopped":
                raise RuntimeError("state projection failed")
            return set_state(state, **kwargs)

        if projection == "marker":
            monkeypatch.setattr(store, "append_message", failing_append)
        else:
            monkeypatch.setattr(controller, "_set_run_state", failing_state)
        assert controller.stop_active_run()
        with pytest.raises(RuntimeError, match=f"{projection} projection failed"):
            await pending
        assert store.dispatch_recovery_for_session(session.id) is None
        assert (
            store.persistence.db.get_message_by_id(recovery.assistant_message_id)[
                "assistant_generation_state"
            ]
            == "discarded"
        )
        assert store.preparation_for_session(session.id) is None
        assert (
            recovery.preparation_id not in controller._durable_postcommit_continuations
        )
        assert recovery.preparation_id not in store._durable_active_postcommit
        assert controller.provider_gateway.calls == 0
    finally:
        release.set()
        await asyncio.gather(pending, return_exceptions=True)
        await controller.shutdown()
        database.close()
        store.persistence.db.close()
