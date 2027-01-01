"""PR 3a-2 Task 5: auto-wake -- a finished background sub-agent re-invokes
its supervisor (spec §3 invariant 5, corrected 2026-08-11).

The gap, reproduced RED against unmodified production before this module
existed (probe archived in the task-5 ledger report, run twice, stable):

- ``test_probe_a_survivor_settle_wakes_the_supervisor`` -- "the survivor
  settled and NO wake turn ever reached the provider";
- ``test_probe_mount_claim_delivers_a_marked_conversations_result`` --
  "a marked conversation with a terminal, undelivered survivor run was
  claimed by NOTHING at mount".

Under test here:

1. the full chain (real bridge, real gated child, real drain): a
   survivor settles -> ONE wake turn reaches the provider carrying the
   child's ``agent_runs.result`` as a machine-labelled trailing
   user-role payload entry; the transcript gains a SYSTEM row with
   ``MessageMetadata.origin == "agent_wake"`` and NO new USER row; the
   composer hook is never invoked; the ``FLEET_UNSEEN`` mark clears
   through the named seam only after acceptance;
2. coalescing + notification dedupe: one wake bundles every undelivered
   completion; a refused wake loses nothing and is retried; a child
   settling DURING a wake turn rides the NEXT wake, and the mark
   survives until nothing undelivered remains;
3. scheduling: the manual-send gate (busy session, queue ownership, the
   ``max_parallel_runs`` cap) defers a wake, terminal transitions retry
   it, user-wins-ties defers behind a composer draft, and a conversation
   with no open session stays staged on the durable mark;
4. the mount-claim: ``seed_from_marks`` reconstructs the undelivered set
   from ``agent_runs`` + the mark's stable ``created_at``, excluding
   within-turn children and previously-delivered survivors;
5. authority: ``submit_draft(origin=AGENT_WAKE)`` is unreachable without
   the coordinator-issued token, and OFF (``[agents] autowake_enabled``)
   silences the wake at both fire points without losing anything.
"""

from __future__ import annotations

import asyncio
import threading
import time
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace

import pytest

from Tests.agent_runs_owner import owned_agent_runs_db
from Tests.Chat.test_child_run_scope_ordering import _survivor_bridge
from Tests.Chat.test_console_agent_bridge import (
    _fence,
    _join_fleet_threads,
    _run,
)
from Tests.Chat.test_fleet_attention import _AppStub
from Tests.console_provider_doubles import provider_resolution
from Tests.private_profile import private_profile_test
from tldw_chatbook.Chat import console_fleet_wake
from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
from tldw_chatbook.Chat.console_agent_bridge import (
    FleetChildSettled,
    FleetDrained,
    SettledChild,
)
from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
from tldw_chatbook.Chat.console_chat_models import (
    ConsoleMessageRole,
    ConsoleProviderSelection,
    ConsoleRunState,
    ConsoleRunStatus,
    ConsoleSubmissionOrigin,
)
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
from tldw_chatbook.Chat.console_fleet_attention import register_fleet_attention
from tldw_chatbook.Chat.console_fleet_wake import (
    WAKE_NOTICE_DISCLAIMER,
    WAKE_NOTICE_HEADER,
    WAKE_NOTICE_TRAILER,
    AgentWakeAuthorization,
    ConsoleFleetWakeCoordinator,
    compose_wake_notice,
)
from tldw_chatbook.Chat.console_runtime import ConsoleRuntime
from tldw_chatbook.Chat.console_turn_context import (
    ConsoleTurnConfigurationSnapshot,
)
from tldw_chatbook.Chat.conversation_local_marks_service import (
    ConversationLocalMarksService,
)
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.Persona_Buddy.console_adapter import PersonaBuddyConsoleAdapter
from tldw_chatbook.Persona_Buddy.controller import PersonaBuddyController
from Tests.Chat.console_controller_factory import bind_fleet_marks, bind_runtime_app


async def _settle(predicate, seconds: float = 60.0) -> bool:
    """Yield the loop until ``predicate()`` is true (delivery hops arrive
    via ``call_soon_threadsafe`` and need the loop to run).

    It returns at once when true, so the limit only has to outlast a slow
    machine: one send took over 5 s here at a load of 110."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if predicate():
            return True
        await asyncio.sleep(0.02)
    return bool(predicate())


async def _quiet(predicate, seconds: float = 0.4) -> bool:
    """Give the loop a real window and assert ``predicate()`` NEVER fired.

    The no-op direction of ``_settle``: returns True only if the predicate
    stayed false for the whole window."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if predicate():
            return False
        await asyncio.sleep(0.02)
    return True


class _RecordingWakeGateway:
    """Plain-path provider double recording every payload it streams --
    the seam a wake turn's model payload must arrive at."""

    def __init__(self, reply: str = "wake reply"):
        self.payloads: list[list[dict]] = []
        self.reply = reply
        #: When False, `resolve_for_send` reports not-ready (the refusal
        #: shape for the notification-dedupe tests); flip back to retry.
        self.ready = True
        #: Optional gate the stream waits on before yielding (slot tests).
        self.stream_gate: asyncio.Event | None = None
        #: Optional hook invoked once per stream, before yielding.
        self.on_stream: object | None = None

    def cached_context_window(self, settings):
        """The real gateway's offline metadata fallback, for mounted UI.

        The screen's hot context-usage path reads it (task-33081); without it
        every mounted wake test died with AttributeError before its assertions.

        Args:
            settings: The effective Console settings; only ``provider`` and
                ``model`` are read.

        Returns:
            The ``ContextWindowResolution`` that ``resolve_context_window``
            reports for that provider/model pair (the double skips the real
            gateway's provider-identity mapping).
        """
        from tldw_chatbook.Utils.token_counter import resolve_context_window

        return resolve_context_window(settings.provider, settings.model or "")

    async def resolve_for_send(self, selection):
        return provider_resolution(ready=self.ready)

    async def stream_chat(self, resolution, messages, **kwargs):
        self.payloads.append([dict(m) for m in messages])
        hook = self.on_stream
        if hook is not None:
            hook()
        if self.stream_gate is not None:
            await self.stream_gate.wait()
        yield self.reply


class _FakeWakeBridge:
    """Registration + runs-db seams only -- no real fleet. Used by the
    controller-level tests that deliver drain events directly; the
    full-path tests use a real ``ConsoleAgentBridge``."""

    def __init__(self, runs_db):
        self.registered: dict[str, object] = {}
        self._db = runs_db

    def on_fleet_drained(self, name, consumer):
        self.registered[name] = consumer

    def has_unsettled_children(self, conversation_id):
        return False

    @property
    def runs_db(self):
        return self._db


def _drain(conversation_id, *children):
    return FleetDrained(conversation_id=conversation_id, children=tuple(children))


def _survivor(run_id, *, status="done", session_id="s-1", aid="aid-1"):
    return SettledChild(
        run_id=run_id,
        status=status,
        session_id=session_id,
        assistant_message_id=aid,
        settled_after_turn=True,
    )


def _within_turn(run_id, **kwargs):
    child = _survivor(run_id, **kwargs)
    return SettledChild(
        run_id=child.run_id,
        status=child.status,
        session_id=child.session_id,
        assistant_message_id=child.assistant_message_id,
        settled_after_turn=False,
    )


_NEW_MANUAL_CHAIN = object()


def _terminal_subagent_run(
    runs_db, conversation_id, *, parent_id=None, result="child answer", status="done",
    work_chain_id=_NEW_MANUAL_CHAIN,
    budget=None,
):
    """A terminal subagent row settled AFTER its (terminal) parent."""
    if parent_id is None:
        if work_chain_id is _NEW_MANUAL_CHAIN:
            from uuid import uuid4
            work_chain_id = runs_db.automatic_work.create_chain(
                conversation_id, root_submission_id=uuid4().hex
            )
        parent_id = runs_db.create_run(
            conversation_id=conversation_id, agent_kind="primary", work_chain_id=work_chain_id
        )
        runs_db.set_status(parent_id, "done", "turn final")
    run_id = runs_db.create_run(
        conversation_id=conversation_id,
        agent_kind="subagent",
        task="long job",
        parent_run_id=parent_id,
        budget=budget,
    )
    runs_db.set_status(run_id, status, result)
    return parent_id, run_id


def _controller_rig(
    tmp_path, *, session_title="Research", ensure_run_hooks=None, execution_owner=None
):
    """Controller + fake bridge + real runs DB + real marks DB + app stub."""
    chacha = CharactersRAGDB(str(tmp_path / "chacha.sqlite"), client_id="t")
    app = _AppStub(chacha)
    from tldw_chatbook.Chat.chat_conversation_service import ChatConversationService
    app.local_chat_conversation_service = ChatConversationService(chacha)
    runs_options = {"client_id": "t"}
    if execution_owner is not None:
        runs_options["execution_owner"] = execution_owner
    runs_db = owned_agent_runs_db(tmp_path / "runs.db", **runs_options)
    # Wire the real ChaChaNotes DB this rig already opens into the store, as
    # production does (`ConsoleRuntime.ensure_chat_store`). A bare store has
    # `persistence is None`, and since `a26cdafd8` a MANUAL or QUEUED send on a
    # non-ephemeral session is refused with "Durable turn acceptance is
    # unavailable". Wake turns are exempt (`durable_turn` covers only MANUAL and
    # QUEUED), which is why this file's own tests never noticed -- but
    # `test_console_viewless_hooks` imports this rig and does MANUAL sends.
    store = ConsoleChatStore(persistence=ChatPersistenceService(chacha))
    session = store.ensure_session(title=session_title)
    # Model a saved conversation: durable automatic lineage belongs to this ID.
    policy = store.persistence.persist_console_conversation_with_policy(
        conversation_id=session.id,
        policy_candidate=store.session_library_policy_candidate(session.id),
        conversation_kwargs={"conversation_title": session_title},
    )
    store.rebind_persisted_conversation(session.id, session.id)
    session.library_policy_holder.snapshot = policy
    session.library_policy_hydrated = True
    gateway = _RecordingWakeGateway()
    bridge = _FakeWakeBridge(runs_db)
    controller = ConsoleChatController(
        store=store,
        provider_gateway=gateway,
        agent_bridge=bridge,
        agent_runtime_enabled=False,
        ensure_run_hooks=ensure_run_hooks,
    )
    bind_fleet_marks(controller, app)
    controller.fleet_wake.wire()
    return chacha, app, runs_db, store, session, gateway, bridge, controller


async def _close_controller_rig(chacha, runs_db, controller):
    """Join this rig's wake finalization before retiring its databases."""
    delivery_tasks = tuple(controller.fleet_wake._delivery_tasks)
    await controller.shutdown()
    await asyncio.gather(*delivery_tasks, return_exceptions=True)
    try:
        for task in delivery_tasks:
            if not task.cancelled():
                task.result()
    finally:
        runs_db.close()
        chacha.close()


class _RecordingBuddySink:
    """Content-free wake sink used to pin terminal coordinator fencing."""

    def __init__(self):
        self.calls: list[tuple[object, ...]] = []

    def wake(self, conversation_id: str, run_id: str, *, active: bool) -> None:
        self.calls.append(("wake", conversation_id, run_id, active))

    def clear_wakes(self) -> None:
        self.calls.append(("clear",))


def test_dispose_fences_a_drain_callback_that_started_before_the_latch():
    """A survivor observed after terminal disposal cannot reacquire a lease."""
    entered = threading.Event()
    release = threading.Event()
    sink = _RecordingBuddySink()
    coordinator = ConsoleFleetWakeCoordinator(SimpleNamespace(_buddy_sink=sink))

    class BarrierDrain:
        conversation_id = "conversation-1"

        @property
        def children(self):
            entered.set()
            assert release.wait(2), "test barrier was never released"
            return (_survivor("run-late"),)

    worker = threading.Thread(
        target=coordinator.on_fleet_drained, args=(BarrierDrain(),)
    )
    worker.start()
    assert entered.wait(2), "drain callback never reached the barrier"

    coordinator.dispose()
    release.set()
    worker.join(2)

    assert not worker.is_alive()
    assert coordinator.pending_conversation_ids() == ()
    assert sink.calls == [("clear",)]


def test_dispose_is_terminal_idempotent_and_safe_without_a_sink():
    """Callbacks after disposal no-op; repeated/no-sink disposal stays safe."""
    sink = _RecordingBuddySink()
    coordinator = ConsoleFleetWakeCoordinator(SimpleNamespace(_buddy_sink=sink))

    coordinator.dispose()
    coordinator.dispose()
    coordinator.on_fleet_drained(_drain("conversation-1", _survivor("run-late")))

    assert coordinator.pending_conversation_ids() == ()
    assert sink.calls == [("clear",)]

    no_sink = ConsoleFleetWakeCoordinator(SimpleNamespace())
    no_sink.dispose()
    no_sink.dispose()
    no_sink.on_fleet_drained(_drain("conversation-2", _survivor("run-late")))
    assert no_sink.pending_conversation_ids() == ()


@pytest.mark.asyncio
async def test_claim_drain_waits_for_the_conversations_physical_work():
    """TASK-33666: a provider worker that outlived its run keeps the slot."""
    from tldw_chatbook.Agents.execution_capacity import RuntimeCapacity, WorkOrigin

    capacity = RuntimeCapacity()
    wake = ConsoleFleetWakeCoordinator(
        SimpleNamespace(_agent_bridge=SimpleNamespace(runtime_capacity=capacity))
    )
    primary = capacity.begin_execution(origin=WorkOrigin.AUTOMATIC, conversation_id="c")
    child = capacity.begin_execution(
        origin=WorkOrigin.AUTOMATIC, conversation_id="c", child=True
    )
    capacity.begin_execution(origin=WorkOrigin.MANUAL, conversation_id="other")
    model = primary.reserve_model()
    primary.finish_root()
    drain = asyncio.create_task(wake.drain_automatic_primary("c"))
    goal = None
    try:
        await asyncio.sleep(0.15)
        drain.cancel()
        await asyncio.sleep(0.15)
        assert not drain.done(), "a cancelled awaiter released a live model worker"
        model.finish()
        # Neither the child (its own capacity) nor another conversation holds it.
        # (asyncio.wait, not wait_for: the drain absorbs wait_for's cancel.)
        assert drain in (await asyncio.wait({drain}, timeout=1))[0]
        goal = asyncio.create_task(wake.drain_automatic_primary("c", children=True))
        await asyncio.sleep(0.15)
        assert not goal.done(), "a goal iteration's wait ignored its live child"
        wake.dispose()
        assert goal in (await asyncio.wait({goal}, timeout=1))[0]
    finally:
        model.finish()
        child.finish_root()
        await asyncio.wait({drain, goal} - {None}, timeout=1)


def test_buddy_wake_callback_runs_outside_registry_lock_and_is_post_fenced():
    """A reentrant terminal dispose cannot deadlock or leave a late lease."""
    dispose_finished = threading.Event()
    callback_thread_blocked: list[bool] = []

    class ReentrantSink(_RecordingBuddySink):
        coordinator: ConsoleFleetWakeCoordinator

        def wake(self, conversation_id: str, run_id: str, *, active: bool) -> None:
            if active:

                def dispose() -> None:
                    self.coordinator.dispose()
                    dispose_finished.set()

                thread = threading.Thread(target=dispose)
                thread.start()
                thread.join(1)
                callback_thread_blocked.append(thread.is_alive())
            super().wake(conversation_id, run_id, active=active)

    sink = ReentrantSink()
    coordinator = ConsoleFleetWakeCoordinator(SimpleNamespace(_buddy_sink=sink))
    sink.coordinator = coordinator

    coordinator.on_fleet_drained(_drain("conversation-1", _survivor("run-reentrant")))

    assert dispose_finished.wait(1)
    assert callback_thread_blocked == [False]
    assert coordinator.pending_conversation_ids() == ()
    assert sink.calls[-1] == (
        "wake",
        "conversation-1",
        "run-reentrant",
        False,
    )


@pytest.mark.asyncio
@private_profile_test
async def test_dispose_fences_delivery_completion_after_its_await(tmp_path, request):
    """Interrupted accepted work remains recorded for review, never replayed."""
    rig = _controller_rig(tmp_path)
    chacha, _, runs_db, _, session, gateway, _, controller = rig
    coordinator = controller.fleet_wake
    sink = _RecordingBuddySink()
    coordinator.buddy_sink = sink
    release = asyncio.Event()
    gateway.stream_gate = release
    try:
        _, run_id = _terminal_subagent_run(runs_db, session.id)
        coordinator.on_fleet_drained(_drain(session.id, _survivor(run_id)))
        assert await _settle(lambda: bool(gateway.payloads))
        tasks = tuple(coordinator._delivery_tasks)
        coordinator.dispose()
        await asyncio.gather(*tasks, return_exceptions=True)
        chain = runs_db.get_run(run_id)["work_chain_id"]
        snapshot = runs_db.automatic_work.snapshot(chain)
        assert snapshot.used["generation"] == 1
        assert snapshot.status in {"active", "review_required"}
        # A terminal controller return may race cancellation; both durable
        # outcomes prevent replay, while only completion stamps the exact row.
        assert bool(runs_db.get_run(run_id)["wake_delivered_at"]) == (snapshot.status == "active")
        assert coordinator.pending_conversation_ids() == ()
        coordinator.on_fleet_drained(_drain(session.id, _survivor(run_id)))
        assert await _quiet(lambda: len(gateway.payloads) > 1)
        clear_index = sink.calls.index(("clear",))
        assert all(call[-1] is not True for call in sink.calls[clear_index + 1:])
    finally:
        release.set()
        runs_db.close()
        chacha.close()


@pytest.mark.asyncio
@private_profile_test
async def test_dispose_retires_agent_runs_after_a_cancelled_deliverys_read_ends(
    tmp_path, request, monkeypatch
):
    """TASK-44744: disposal cancels a delivery that is inside an AgentRuns read.

    The read is held on its worker thread. It is released 0.1 s after the
    cancel if the delivery is still waiting for it, else only after
    AgentRuns retirement has been tried; so a delivery that ends before its
    read does makes disposal refuse the retirement, every run.
    """
    from tldw_chatbook.Chat import console_activity_receipts

    chacha, app, runs_db, store, session, _gateway, _bridge, controller = (
        _controller_rig(tmp_path)
    )
    runtime = ConsoleRuntime(app, canvas_enabled_reader=lambda: False)
    runtime.set_chat_store(store)
    bind_runtime_app(controller, runtime)
    runtime.set_chat_controller(controller)
    runtime._agent_runs_db = runs_db
    wake = controller.fleet_wake
    ledger = runs_db.automatic_work
    entered, release, returned = (threading.Event() for _ in range(3))
    original_read = ledger.pending_progress_sources

    def held_read(*args):
        try:
            with runs_db.connection():
                entered.set()
                assert release.wait(10), "the held AgentRuns read was not released"
            return original_read(*args)
        finally:
            returned.set()

    monkeypatch.setattr(ledger, "pending_progress_sources", held_read)
    retire = console_activity_receipts.retire_agent_runs_db
    read_running_at_retire = []

    async def recording_retire(database):
        read_running_at_retire.append(not returned.is_set())
        try:
            return await retire(database)
        finally:
            release.set()

    monkeypatch.setattr(
        console_activity_receipts, "retire_agent_runs_db", recording_retire
    )
    _, run_id = _terminal_subagent_run(runs_db, session.id)
    wake.on_fleet_drained(_drain(session.id, _survivor(run_id)))
    watcher = None
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        (delivery,) = tuple(wake._delivery_tasks)

        async def release_once_the_cancelled_delivery_waits():
            assert await _settle(lambda: delivery.cancelling() or delivery.done())
            await asyncio.sleep(0.1)
            if not delivery.done():
                release.set()

        watcher = asyncio.create_task(release_once_the_cancelled_delivery_waits())
        await runtime.dispose()
        assert read_running_at_retire == [False]
        assert delivery.done()
    finally:
        release.set()
        if watcher is not None:
            await asyncio.gather(watcher, return_exceptions=True)
        assert await asyncio.to_thread(returned.wait, 10)
        runs_db.close()
        chacha.close()


@pytest.mark.asyncio
@private_profile_test
async def test_dispose_retires_agent_runs_after_a_cancelled_progress_intakes_read_ends(
    tmp_path, request, monkeypatch
):
    """TASK-45341: disposal cancels a progress intake inside its AgentRuns read.

    The intake's read is held on its worker thread. It is released only once
    disposal's drain is waiting on the intake task and the intake has been
    cancelled; otherwise only at the retirement fence, where the intake is then
    still registered. So an intake that disposal neither cancels nor joins in
    its drain makes it refuse the retirement, every run.
    """
    from tldw_chatbook.Agents.fleet_messages import MessageIdentity
    from tldw_chatbook.Chat import console_activity_receipts

    chacha, app, runs_db, store, session, _gateway, _bridge, controller = (
        _controller_rig(tmp_path)
    )
    runtime = ConsoleRuntime(app, canvas_enabled_reader=lambda: False)
    runtime.set_chat_store(store)
    bind_runtime_app(controller, runtime)
    runtime.set_chat_controller(controller)
    runtime._agent_runs_db = runs_db
    wake = controller.fleet_wake
    ledger = runs_db.automatic_work
    entered, release, returned = (threading.Event() for _ in range(3))
    original_read = ledger.progress_source_conversation

    def held_read(*args, **kwargs):
        try:
            with runs_db.connection():
                entered.set()
                assert release.wait(10), "the held AgentRuns read was not released"
            return original_read(*args, **kwargs)
        finally:
            returned.set()

    monkeypatch.setattr(ledger, "progress_source_conversation", held_read)
    retire = console_activity_receipts.retire_agent_runs_db
    read_running_at_retire = []

    async def recording_retire(database):
        read_running_at_retire.append(not returned.is_set())
        try:
            return await retire(database)
        finally:
            release.set()

    monkeypatch.setattr(
        console_activity_receipts, "retire_agent_runs_db", recording_retire
    )
    parent_id, run_id = _terminal_subagent_run(runs_db, session.id)
    identity = MessageIdentity(
        f"handle-{run_id}",
        run_id,
        parent_id,
        runs_db.get_run(parent_id)["work_chain_id"],
        "worker",
    )
    wake.on_progress_enqueued("progress-owner", "message-1", identity)
    intake, helpers = None, []
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        (intake,) = (
            task
            for task in asyncio.all_tasks()
            if getattr(task.get_coro(), "__name__", "") == "_intake_progress"
        )

        bounded_wait = runtime._bounded_wait

        async def release_once_cancelled():
            if await _settle(lambda: intake.cancelling() > 0):
                release.set()

        async def drain_then_release(tasks, *, timeout_seconds):
            if intake in tasks and not helpers:
                # The drain joins the intake: once it is cancelled, its read may end.
                helpers.append(asyncio.create_task(release_once_cancelled()))
            return await bounded_wait(tasks, timeout_seconds=timeout_seconds)

        close_agent_runs = wake.close_agent_runs

        def close_then_release():
            close_agent_runs()
            release.set()  # Not joined: the check that follows still sees it.

        monkeypatch.setattr(runtime, "_bounded_wait", drain_then_release)
        monkeypatch.setattr(wake, "close_agent_runs", close_then_release)
        await runtime.dispose()
        assert read_running_at_retire == [False]
        assert intake.done()
    finally:
        release.set()
        await asyncio.gather(
            *helpers,
            *(task for task in (intake,) if task is not None),
            return_exceptions=True,
        )
        assert await asyncio.to_thread(returned.wait, 10)
        runs_db.close()
        chacha.close()


def _runtime_for(app, store, controller, runs_db):
    runtime = ConsoleRuntime(app, canvas_enabled_reader=lambda: False)
    runtime.set_chat_store(store)
    bind_runtime_app(controller, runtime)
    runtime.set_chat_controller(controller)
    runtime._agent_runs_db = runs_db
    return runtime


def _spy_retirement(monkeypatch):
    """Record each AgentRuns retirement disposal attempts; it still runs."""
    from tldw_chatbook.Chat import console_activity_receipts

    retire = console_activity_receipts.retire_agent_runs_db
    retirements = []

    async def recording_retire(database):
        retirements.append(database)
        return await retire(database)

    monkeypatch.setattr(
        console_activity_receipts, "retire_agent_runs_db", recording_retire
    )
    return retirements


@pytest.mark.asyncio
@private_profile_test
async def test_a_delivery_read_past_the_grace_is_named_in_the_retirement_refusal(
    tmp_path, request, monkeypatch
):
    """TASK-45340 #1/#2: quit keeps its bounded grace and reports, not waits.

    A cancelled delivery still inside its AgentRuns read when the grace runs
    out is abandoned, AgentRuns is not retired under it, and the refusal
    names its owner category, never an id.
    """
    from tldw_chatbook.DB.base_db import SqliteRetirementIncomplete

    chacha, app, runs_db, store, session, _gateway, _bridge, controller = (
        _controller_rig(tmp_path)
    )
    runtime = _runtime_for(app, store, controller, runs_db)
    wake = controller.fleet_wake
    ledger = runs_db.automatic_work
    entered, release, returned = (threading.Event() for _ in range(3))
    original_read = ledger.pending_progress_sources

    def held_read(*args):
        try:
            with runs_db.connection():
                entered.set()
                assert release.wait(10), "the held AgentRuns read was not released"
            return original_read(*args)
        finally:
            returned.set()

    monkeypatch.setattr(ledger, "pending_progress_sources", held_read)
    retirements = _spy_retirement(monkeypatch)
    _, run_id = _terminal_subagent_run(runs_db, session.id)
    wake.on_fleet_drained(_drain(session.id, _survivor(run_id)))
    delivery = None
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        (delivery,) = tuple(wake._delivery_tasks)
        with pytest.raises(SqliteRetirementIncomplete) as refused:
            await runtime.dispose(timeout_seconds=0.2)
        message = str(refused.value)
        assert message == "sqlite_retirement_incomplete:AgentRuns (fleet-wake delivery)"
        assert session.id not in message, "owner categories only (ADR-225)"
        assert retirements == [], "AgentRuns was retired under the delivery's read"
    finally:
        release.set()
        if delivery is not None:
            await asyncio.gather(delivery, return_exceptions=True)
        assert not entered.is_set() or await asyncio.to_thread(returned.wait, 10)
        runs_db.close()
        chacha.close()


@pytest.mark.asyncio
@private_profile_test
async def test_a_settlement_past_the_grace_starts_no_agent_runs_call_after_retirement(
    tmp_path, request, monkeypatch
):
    """TASK-45340 #3: the retirement fence, and the next start's recovery.

    A cancelled accepted wake's settlement is held inside ``read_attempt`` past
    the grace. AgentRuns is not retired under it and the refusal names it.
    Released only after disposal returns, it starts no AgentRuns call once
    disposal has set the fence, and the next start's ``recover()`` takes the
    unsettled attempt to review: attempt ``review_required``, chain
    ``review_required`` with ``interrupted_work``, the result kept undelivered.
    """
    from tldw_chatbook.DB.base_db import SqliteRetirementIncomplete

    chacha, app, runs_db, store, session, _gateway, _bridge, controller = (
        _controller_rig(tmp_path)
    )
    runtime = _runtime_for(app, store, controller, runs_db)
    wake = controller.fleet_wake
    ledger = runs_db.automatic_work

    async def idle_watcher(_authorization, _delivery_task):
        await asyncio.Event().wait()  # keeps the deadline check out of AgentRuns

    monkeypatch.setattr(wake, "_watch_deadline", idle_watcher)
    accepted, turns = asyncio.Event(), []

    def submitter(notice, *, session_id, wake_authorization, on_terminal):
        async def turn():
            assert await wake.accept(wake_authorization, session_id)
            accepted.set()
            await asyncio.Event().wait()  # in flight until quit cancels it

        turns.append(asyncio.create_task(turn()))
        return "turn"

    wake.bind_runtime_submitter(submitter)
    hold, entered, release, returned, fenced = (
        threading.Event() for _ in range(5)
    )
    original_read = ledger.read_attempt

    def held_read(*args, **kwargs):
        if not hold.is_set():
            return original_read(*args, **kwargs)
        try:
            with runs_db.connection():
                entered.set()
                assert release.wait(10), "the held AgentRuns read was not released"
            return original_read(*args, **kwargs)
        finally:
            returned.set()

    monkeypatch.setattr(ledger, "read_attempt", held_read)
    late = []
    for name in ("snapshot", "complete_wake", "abort_wake", "pause"):

        def recording(*args, _name=name, _call=getattr(ledger, name), **kwargs):
            if fenced.is_set():
                late.append(_name)
            return _call(*args, **kwargs)

        monkeypatch.setattr(ledger, name, recording)
    retirements = _spy_retirement(monkeypatch)
    close_agent_runs = wake.close_agent_runs

    def close_then_mark():
        close_agent_runs()
        fenced.set()

    monkeypatch.setattr(wake, "close_agent_runs", close_then_mark)
    _, child = _terminal_subagent_run(runs_db, session.id)
    wake.on_fleet_drained(_drain(session.id, _survivor(child)))
    delivery = restarted = None
    try:
        await asyncio.wait_for(accepted.wait(), 5)
        authorization = wake._active[session.id].authorization
        (delivery,) = tuple(wake._delivery_tasks)
        hold.set()
        with pytest.raises(SqliteRetirementIncomplete) as refused:
            await runtime.dispose(timeout_seconds=0.2)
        assert entered.is_set() and fenced.is_set()
        assert retirements == [], "AgentRuns was retired under the settlement's read"
        release.set()
        await asyncio.wait_for(asyncio.gather(delivery, return_exceptions=True), 10)
        assert late == [], "the settlement started AgentRuns calls after the fence"
        message = str(refused.value)
        assert message == "sqlite_retirement_incomplete:AgentRuns (fleet-wake settlement)"
        for identifier in (session.id, authorization.conversation_id, authorization.attempt_id):
            assert identifier not in message, "owner categories only (ADR-225)"
        attempt = original_read(authorization.attempt_id, owner_id=wake._owner_id)
        assert attempt.state == "accepted", "precondition: the attempt is unsettled"

        restarted = ConsoleFleetWakeCoordinator(controller)
        await restarted.recover()
        attempt = original_read(authorization.attempt_id, owner_id=wake._owner_id)
        snapshot = ledger.snapshot(authorization.work_chain_id)
        assert attempt.state == "review_required"
        assert (snapshot.status, snapshot.pause_reason) == (
            "review_required",
            "interrupted_work",
        )
        assert restarted.pause_reason(session.id) == "interrupted_work"
        assert runs_db.get_run(child)["wake_delivered_at"] is None
    finally:
        release.set()
        for turn in turns:
            turn.cancel()
        await asyncio.gather(
            *turns,
            *(task for task in (delivery,) if task is not None),
            return_exceptions=True,
        )
        if restarted is not None:
            restarted.dispose()
        assert not entered.is_set() or await asyncio.to_thread(returned.wait, 10)
        runs_db.close()
        chacha.close()


@pytest.mark.asyncio
@private_profile_test
async def test_a_returned_wakes_fenced_settlement_goes_to_review_and_is_not_woken_again(
    tmp_path, request, monkeypatch
):
    """TASK-45340: a wake turn that returned, whose settlement the fence cuts.

    The turn completes normally; its settlement is then held inside
    ``read_attempt`` past the grace. AgentRuns stays unretired, and the fence,
    kept closed although retirement was skipped, refuses ``complete_wake``. The
    next start's ``recover()`` takes the attempt to review (``review_required``,
    chain ``review_required`` / ``interrupted_work``), the child result stays
    undelivered, and no automatic wake can take it again: the restarted
    coordinator keeps the chain paused and the ledger refuses a fresh claim.
    """
    from uuid import uuid4

    from tldw_chatbook.Agents.automatic_work_budget import (
        AutomaticWorkLimits,
        AutomaticWorkRefused,
    )
    from tldw_chatbook.DB.base_db import SqliteRetirementIncomplete

    chacha, app, runs_db, store, session, _gateway, _bridge, controller = (
        _controller_rig(tmp_path)
    )
    runtime = _runtime_for(app, store, controller, runs_db)
    wake = controller.fleet_wake
    ledger = runs_db.automatic_work

    async def idle_watcher(_authorization, _delivery_task):
        await asyncio.Event().wait()  # keeps the deadline check out of AgentRuns

    monkeypatch.setattr(wake, "_watch_deadline", idle_watcher)
    accepted, finish, turns = asyncio.Event(), asyncio.Event(), []

    def submitter(notice, *, session_id, wake_authorization, on_terminal):
        async def turn():
            assert await wake.accept(wake_authorization, session_id)
            accepted.set()
            await finish.wait()
            on_terminal(True)  # the turn returned normally

        turns.append(asyncio.create_task(turn()))
        return "turn"

    wake.bind_runtime_submitter(submitter)
    hold, entered, release, returned, fenced = (threading.Event() for _ in range(5))
    original_read = ledger.read_attempt

    def held_read(*args, **kwargs):
        if not hold.is_set():
            return original_read(*args, **kwargs)
        try:
            with runs_db.connection():
                entered.set()
                assert release.wait(10), "the held AgentRuns read was not released"
            return original_read(*args, **kwargs)
        finally:
            returned.set()

    monkeypatch.setattr(ledger, "read_attempt", held_read)
    late = []
    for name in ("snapshot", "complete_wake", "abort_wake", "pause"):

        def recording(*args, _name=name, _call=getattr(ledger, name), **kwargs):
            if fenced.is_set():
                late.append(_name)
            return _call(*args, **kwargs)

        monkeypatch.setattr(ledger, name, recording)
    retirements = _spy_retirement(monkeypatch)
    close_agent_runs = wake.close_agent_runs

    def close_then_mark():
        close_agent_runs()
        fenced.set()

    monkeypatch.setattr(wake, "close_agent_runs", close_then_mark)
    _, child = _terminal_subagent_run(runs_db, session.id)
    wake.on_fleet_drained(_drain(session.id, _survivor(child)))
    delivery = restarted = None
    try:
        await asyncio.wait_for(accepted.wait(), 5)
        authorization = wake._active[session.id].authorization
        (delivery,) = tuple(wake._delivery_tasks)
        hold.set()
        finish.set()
        assert await asyncio.to_thread(entered.wait, 5), "the settlement never read"
        assert turns[0].done(), "precondition: the turn returned"
        with pytest.raises(SqliteRetirementIncomplete) as refused:
            await runtime.dispose(timeout_seconds=0.2)
        assert str(refused.value) == (
            "sqlite_retirement_incomplete:AgentRuns (fleet-wake settlement)"
        )
        assert fenced.is_set() and retirements == []
        release.set()
        await asyncio.wait_for(asyncio.gather(delivery, return_exceptions=True), 10)
        assert late == [], "the settlement started AgentRuns calls after the fence"
        attempt = original_read(authorization.attempt_id, owner_id=wake._owner_id)
        assert attempt.state == "accepted", "complete_wake ran despite the fence"

        restarted = ConsoleFleetWakeCoordinator(controller)
        await restarted.recover()
        attempt = original_read(authorization.attempt_id, owner_id=wake._owner_id)
        snapshot = ledger.snapshot(authorization.work_chain_id)
        assert attempt.state == "review_required"
        assert (snapshot.status, snapshot.pause_reason) == (
            "review_required",
            "interrupted_work",
        )
        assert runs_db.get_run(child)["wake_delivered_at"] is None
        assert restarted.pause_reason(session.id) == "interrupted_work"
        with pytest.raises(AutomaticWorkRefused, match="interrupted_work"):
            ledger.claim_wake(
                authorization.work_chain_id,
                attempt_id=uuid4().hex,
                owner_id=restarted._owner_id,
                session_id=session.id,
                run_ids=(child,),
                limits=AutomaticWorkLimits.from_settings(),
            )
        assert runs_db.get_run(child)["wake_delivered_at"] is None
    finally:
        finish.set()
        release.set()
        for turn in turns:
            turn.cancel()
        await asyncio.gather(
            *turns,
            *(task for task in (delivery,) if task is not None),
            return_exceptions=True,
        )
        if restarted is not None:
            restarted.dispose()
        assert not entered.is_set() or await asyncio.to_thread(returned.wait, 10)
        runs_db.close()
        chacha.close()


@pytest.mark.asyncio
@private_profile_test
async def test_the_deadline_watcher_returns_quietly_at_the_agent_runs_fence(
    tmp_path, request, monkeypatch
):
    """TASK-45340: a deadline check that meets the fence at quit is no refusal.

    The watcher returns without pausing the chain, signalling Stop or
    cancelling the delivery.
    """
    chacha, _app, runs_db, _store, session, _gateway, _bridge, controller = (
        _controller_rig(tmp_path)
    )
    wake = controller.fleet_wake
    stops, checks = [], []
    monkeypatch.setattr(
        controller, "_signal_stop", lambda **kwargs: stops.append(kwargs)
    )
    authorization = SimpleNamespace(
        accepted=True,
        session_id=session.id,
        conversation_id=session.id,
        work_chain_id="chain-1",
        context=SimpleNamespace(
            ledger=runs_db.automatic_work, check=lambda: checks.append("check")
        ),
    )
    paused = dict(wake._paused)
    delivery = asyncio.create_task(asyncio.Event().wait())
    try:
        wake.close_agent_runs()
        await asyncio.wait_for(wake._watch_deadline(authorization, delivery), 5)
        assert (stops, checks, wake._paused) == ([], [], paused)
        assert not delivery.done(), "the watcher cancelled the delivery at quit"
    finally:
        delivery.cancel()
        await asyncio.gather(delivery, return_exceptions=True)
        runs_db.close()
        chacha.close()


@pytest.mark.asyncio
@private_profile_test
async def test_a_queued_intake_read_past_the_grace_keeps_agent_runs_unretired(
    tmp_path, request, monkeypatch
):
    """TASK-45341 #1: a read still queued for its worker thread blocks retirement.

    The intake's read is registered but has not started on a worker thread
    when the grace runs out: the stand-in for ``run_owned_db_call_to_end``
    keeps it queued and, like the real call, does not give up on a cancel.
    Disposal must not close AgentRuns under it: the refusal names the intake
    and every AgentRuns handle stays open. Released after disposal returns,
    the read runs and closes the handle it opened.
    """
    from tldw_chatbook.Agents.fleet_messages import MessageIdentity
    from tldw_chatbook.Chat import console_fleet_wake
    from tldw_chatbook.DB.base_db import SqliteRetirementIncomplete

    chacha, app, runs_db, store, session, _gateway, _bridge, controller = (
        _controller_rig(tmp_path)
    )
    runtime = _runtime_for(app, store, controller, runs_db)
    wake = controller.fleet_wake
    ledger = runs_db.automatic_work
    retirements = _spy_retirement(monkeypatch)
    queued, dequeue, read_ran = asyncio.Event(), asyncio.Event(), threading.Event()
    real_call = console_fleet_wake.run_owned_db_call_to_end
    original_read = ledger.progress_source_conversation

    def recorded_read(*args, **kwargs):
        read_ran.set()
        return original_read(*args, **kwargs)

    async def queued_call(database, operation, *args, **kwargs):
        if operation is not recorded_read:
            return await real_call(database, operation, *args, **kwargs)
        queued.set()
        cancelled = False
        waiting = asyncio.ensure_future(dequeue.wait())
        while not waiting.done():
            try:
                await asyncio.shield(waiting)
            except asyncio.CancelledError:
                cancelled = True
        result = await real_call(database, operation, *args, **kwargs)
        if cancelled:
            raise asyncio.CancelledError
        return result

    monkeypatch.setattr(ledger, "progress_source_conversation", recorded_read)
    monkeypatch.setattr(console_fleet_wake, "run_owned_db_call_to_end", queued_call)
    parent_id, run_id = _terminal_subagent_run(runs_db, session.id)
    identity = MessageIdentity(
        f"handle-{run_id}",
        run_id,
        parent_id,
        runs_db.get_run(parent_id)["work_chain_id"],
        "worker",
    )
    registry = runs_db._connection_quiescence
    with runs_db.connection():
        pass  # this thread's handle, which a retirement would close
    wake.on_progress_enqueued("progress-owner", "message-1", identity)
    intake = None
    try:
        await asyncio.wait_for(queued.wait(), 5)
        (intake,) = (
            task
            for task in asyncio.all_tasks()
            if getattr(task.get_coro(), "__name__", "") == "_intake_progress"
        )
        handles = registry.connection_count()
        assert handles >= 1, "precondition: an open AgentRuns handle"
        with pytest.raises(SqliteRetirementIncomplete) as refused:
            await runtime.dispose(timeout_seconds=0.2)
        assert str(refused.value) == (
            "sqlite_retirement_incomplete:AgentRuns (fleet-wake intake)"
        )
        assert not read_ran.is_set(), "precondition: the read is still queued"
        assert retirements == [], "AgentRuns was retired under a queued read"
        assert registry.connection_count() == handles, "a handle was closed"

        dequeue.set()
        await asyncio.wait_for(asyncio.gather(intake, return_exceptions=True), 10)
        assert read_ran.is_set()
        assert registry.connection_count() == handles, "the read left a handle open"
    finally:
        dequeue.set()
        if intake is not None:
            await asyncio.gather(intake, return_exceptions=True)
        runs_db.close()
        chacha.close()


def _with_app_services(app):
    """Publish the app's marks service as production does (ADR-250 ``app.services``)."""
    app.services = SimpleNamespace(
        chat=SimpleNamespace(
            conversation_local_marks_service=app.conversation_local_marks_service
        )
    )
    return app


def _excluded_settlement(conversation_id, run_id):
    """A child settling after its turn with a status no wake delivers."""
    return FleetChildSettled(
        conversation_id, _survivor(run_id, status="stuck", session_id=conversation_id)
    )


@pytest.mark.asyncio
@private_profile_test
async def test_a_child_settlements_attention_read_keeps_agent_runs_unretired(
    tmp_path, request, monkeypatch
):
    """TASK-45640 #1/#2: an excluded child's attention read is a tracked call.

    The settlement arrives on its child's thread, as the bridge delivers it,
    and its AgentRuns read is held through the whole of Console disposal.
    Disposal must not retire AgentRuns under it; the refusal names the intake.
    """
    from tldw_chatbook.DB.base_db import SqliteRetirementIncomplete

    chacha, app, runs_db, store, session, _gateway, _bridge, controller = (
        _controller_rig(tmp_path)
    )
    _with_app_services(app)
    runtime = _runtime_for(app, store, controller, runs_db)
    wake = controller.fleet_wake
    wake.capture_loop_if_running()
    retirements = _spy_retirement(monkeypatch)
    entered, release, returned = (threading.Event() for _ in range(3))
    original_read = runs_db.undelivered_wake_runs

    def held_read(*args):
        try:
            with runs_db.connection():
                entered.set()
                assert release.wait(10), "the held AgentRuns read was not released"
            return original_read(*args)
        finally:
            returned.set()

    monkeypatch.setattr(runs_db, "undelivered_wake_runs", held_read)
    _, stuck = _terminal_subagent_run(runs_db, session.id, status="stuck")
    child = threading.Thread(
        target=wake.on_child_settled, args=(_excluded_settlement(session.id, stuck),)
    )
    child.start()
    refusal = None
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        try:
            await runtime.dispose(timeout_seconds=0.2)
        except SqliteRetirementIncomplete as exc:
            refusal = str(exc)
        assert retirements == [], "AgentRuns was retired under the attention read"
        assert refusal == "sqlite_retirement_incomplete:AgentRuns (fleet-wake intake)"
    finally:
        release.set()
        # The settlement thread's read, then its clear, end before it does.
        await asyncio.to_thread(child.join, 10)
        assert not child.is_alive(), "the child settlement did not finish"
        assert await asyncio.to_thread(returned.wait, 10)
        runs_db.close()
        chacha.close()


@pytest.mark.asyncio
@private_profile_test
async def test_a_child_settlement_starts_no_attention_read_after_the_agent_runs_fence(
    tmp_path, request, monkeypatch
):
    """TASK-45640 #1: past the AgentRuns fence an excluded child reads nothing."""
    chacha, _app, runs_db, _store, session, _gateway, _bridge, controller = (
        _controller_rig(tmp_path)
    )
    wake = controller.fleet_wake
    wake.capture_loop_if_running()
    reads, refused = [], []
    original_read = runs_db.undelivered_wake_runs
    agent_runs_owner = wake._agent_runs_owner

    def recorded_read(*args):
        reads.append(args)
        return original_read(*args)

    @contextmanager
    def recorded_owner(path):
        try:
            with agent_runs_owner(path):
                yield
        except console_fleet_wake.AgentRunsClosed:
            refused.append(path)
            raise

    monkeypatch.setattr(runs_db, "undelivered_wake_runs", recorded_read)
    monkeypatch.setattr(wake, "_agent_runs_owner", recorded_owner)
    _, stuck = _terminal_subagent_run(runs_db, session.id, status="stuck")
    wake.close_agent_runs()
    try:
        wake.on_child_settled(_excluded_settlement(session.id, stuck))
        assert await _settle(lambda: reads or refused)
        assert reads == [], "the attention read started after the AgentRuns fence"
        assert refused == ["intake"]
    finally:
        await _close_controller_rig(chacha, runs_db, controller)


@pytest.mark.asyncio
@private_profile_test
@pytest.mark.parametrize("owed", [False, True], ids=["nothing-owed", "a-wake-run-owed"])
async def test_an_excluded_child_clears_attention_exactly_when_no_wake_run_is_owed(
    tmp_path, request, monkeypatch, owed
):
    """TASK-45640 #3: outside disposal, the attention rule is unchanged."""
    from tldw_chatbook.Chat.console_fleet_attention import (
        fleet_unseen_conversation_ids,
        set_fleet_unseen_completion,
    )

    chacha, app, runs_db, _store, session, _gateway, _bridge, controller = (
        _controller_rig(tmp_path)
    )
    wake = controller.fleet_wake
    wake.capture_loop_if_running()
    read_ids = []
    original_read = runs_db.undelivered_wake_runs

    def recorded_read(*args):
        rows = original_read(*args)
        read_ids.append([row["id"] for row in rows])
        return rows

    monkeypatch.setattr(runs_db, "undelivered_wake_runs", recorded_read)
    owed_ids = [_terminal_subagent_run(runs_db, session.id)[1]] if owed else []
    _, stuck = _terminal_subagent_run(runs_db, session.id, status="stuck")
    assert set_fleet_unseen_completion(app, session.id)
    try:
        # on_child_settled returns after its read and clear.
        wake.on_child_settled(_excluded_settlement(session.id, stuck))
        assert read_ids == [owed_ids]
        assert (session.id in fleet_unseen_conversation_ids(app)) is owed
    finally:
        await _close_controller_rig(chacha, runs_db, controller)


@pytest.mark.asyncio
@private_profile_test
@pytest.mark.parametrize("receipts", [False, True], ids=["plain-mark", "receipt-service"])
async def test_an_excluded_last_child_leaves_its_drains_badge(
    tmp_path, request, monkeypatch, receipts
):
    """TASK-45640 #3: the excluded last child's clear still precedes its drain.

    The bridge fires ``FleetChildSettled`` and then, for the last child,
    ``FleetDrained`` on that child's thread
    (``ConsoleAgentBridge._on_fleet_child_settled``). Here a stuck survivor
    settles, then a superseded last child; neither is owed a wake. The
    attention consumer marks the drain, and the badge stays: the last child's
    clear ran before that mark, as it always has.
    """
    from tldw_chatbook.Chat.console_activity_receipts import (
        ConsoleActivityReceiptService,
    )
    from tldw_chatbook.Chat.console_fleet_attention import (
        ConsoleFleetAttentionConsumer,
        fleet_unseen_conversation_ids,
    )

    chacha, app, runs_db, _store, session, _gateway, _bridge, controller = (
        _controller_rig(tmp_path)
    )
    _with_app_services(app)
    wake = controller.fleet_wake
    wake.capture_loop_if_running()
    service = None
    if receipts:
        service = ConsoleActivityReceiptService(
            runs_db, app.conversation_local_marks_service
        )
        service.hydrate_from_storage()
        app.console_runtime = SimpleNamespace(activity_receipts=service)
    attention = ConsoleFleetAttentionConsumer(app, receipt_service=service)
    read_ids = []
    original_read = runs_db.undelivered_wake_runs

    def recorded_read(*args):
        rows = original_read(*args)
        read_ids.append([row["id"] for row in rows])
        return rows

    monkeypatch.setattr(runs_db, "undelivered_wake_runs", recorded_read)
    _, stuck = _terminal_subagent_run(runs_db, session.id, status="stuck")
    _, superseded = _terminal_subagent_run(runs_db, session.id, status="superseded")
    first = _survivor(stuck, status="stuck", session_id=session.id)
    last = _survivor(superseded, status="superseded", session_id=session.id)

    def settle_the_last_child():
        wake.on_child_settled(FleetChildSettled(session.id, last))
        attention(_drain(session.id, first, last))

    try:
        wake.on_child_settled(FleetChildSettled(session.id, first))
        child = threading.Thread(target=settle_the_last_child)
        child.start()
        # Joined on the loop, so nothing the loop runs (a clear hopped there)
        # can come between the drain's mark and this check.
        child.join(10)
        assert not child.is_alive(), "the last child's settlement did not finish"
        # Both reads have run: on_child_settled returns after its read and
        # clear, so this holds at once; a read deferred to the loop runs here.
        assert await _settle(lambda: len(read_ids) == 2)
        assert read_ids == [[], []]
        assert session.id in fleet_unseen_conversation_ids(app), (
            "the excluded last child cleared the badge its own drain set"
        )
        # Nothing handed to the loop clears it afterwards either.
        assert await _quiet(lambda: session.id not in fleet_unseen_conversation_ids(app)), (
            "a clear the loop ran after the drain removed the drain's badge"
        )
    finally:
        await _close_controller_rig(chacha, runs_db, controller)


@pytest.mark.asyncio
@private_profile_test
async def test_a_cancelled_mount_seed_ends_only_after_its_agent_runs_read(
    tmp_path, request, monkeypatch
):
    """TASK-44744: the seed worker's task outlives its cancel until the read ends."""
    chacha, _app, runs_db, *_, controller = _controller_rig(tmp_path)
    entered, release, returned = (threading.Event() for _ in range(3))
    original_read = runs_db.pending_wake_conversation_ids

    def held_read():
        try:
            with runs_db.connection():
                entered.set()
                assert release.wait(10), "the held AgentRuns read was not released"
            return original_read()
        finally:
            returned.set()

    monkeypatch.setattr(runs_db, "pending_wake_conversation_ids", held_read)
    seed = asyncio.create_task(controller.fleet_wake._seed_owned_history())
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        seed.cancel()
        assert await _quiet(seed.done, 0.2), "the seed ended while its read ran"
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await seed
        assert runs_db.close_idle_connections()
    finally:
        release.set()
        await asyncio.gather(seed, return_exceptions=True)
        if entered.is_set():
            assert await asyncio.to_thread(returned.wait, 10)
        runs_db.close()
        chacha.close()


@pytest.mark.asyncio
@private_profile_test
async def test_a_mount_seed_past_the_grace_is_named_in_the_retirement_refusal(
    tmp_path, request, monkeypatch
):
    """TASK-45340: the mount seed's AgentRuns read is registered as its owner.

    A seed held inside its read when disposal reaches the fence keeps AgentRuns
    unretired, and the refusal names ``(fleet-wake mount seed)``.
    """
    from tldw_chatbook.DB.base_db import SqliteRetirementIncomplete

    chacha, app, runs_db, store, _session, _gateway, _bridge, controller = (
        _controller_rig(tmp_path)
    )
    runtime = _runtime_for(app, store, controller, runs_db)
    entered, release, returned = (threading.Event() for _ in range(3))
    original_read = runs_db.pending_wake_conversation_ids

    def held_read():
        try:
            with runs_db.connection():
                entered.set()
                assert release.wait(10), "the held AgentRuns read was not released"
            return original_read()
        finally:
            returned.set()

    monkeypatch.setattr(runs_db, "pending_wake_conversation_ids", held_read)
    retirements = _spy_retirement(monkeypatch)
    seed = asyncio.create_task(controller.fleet_wake._seed_owned_history())
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        with pytest.raises(SqliteRetirementIncomplete) as refused:
            await runtime.dispose(timeout_seconds=0.2)
        assert str(refused.value) == (
            "sqlite_retirement_incomplete:AgentRuns (fleet-wake mount seed)"
        )
        assert retirements == [], "AgentRuns was retired under the seed's read"
    finally:
        release.set()
        await asyncio.gather(seed, return_exceptions=True)
        if entered.is_set():
            assert await asyncio.to_thread(returned.wait, 10)
        runs_db.close()
        chacha.close()


@pytest.mark.asyncio
@private_profile_test
async def test_a_cancel_while_joining_the_deadline_watcher_still_settles_the_wake(
    tmp_path, request, monkeypatch
):
    """TASK-44744 review M1: a cancel that lands while the delivery's ``finally``
    joins a deadline watcher still inside its AgentRuns check must not skip the
    attempt's settlement or the slot bookkeeping."""
    from tldw_chatbook.Agents.automatic_work_runtime import AutomaticWorkContext

    chacha, _app, runs_db, _store, session, _gateway, _bridge, controller = (
        _controller_rig(tmp_path)
    )
    wake = controller.fleet_wake
    entered, release = threading.Event(), threading.Event()
    original_check = AutomaticWorkContext.check

    def held_check(self):
        if threading.current_thread() is not threading.main_thread():
            if not entered.is_set():
                entered.set()
                assert release.wait(10), "the held deadline check was not released"
        return original_check(self)

    monkeypatch.setattr(AutomaticWorkContext, "check", held_check)
    turns = []

    def submitter(notice, *, session_id, wake_authorization, on_terminal):
        async def turn():
            assert await wake.accept(wake_authorization, session_id)
            assert await asyncio.to_thread(entered.wait, 5)
            on_terminal(True)

        turns.append(asyncio.create_task(turn()))
        return "turn"

    wake.bind_runtime_submitter(submitter)
    _, child = _terminal_subagent_run(runs_db, session.id)
    wake.on_fleet_drained(_drain(session.id, _survivor(child)))
    delivery = None
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        (delivery,) = tuple(wake._delivery_tasks)
        attempt_id = wake._active[session.id].authorization.attempt_id
        (watcher,) = (
            task
            for task in asyncio.all_tasks()
            if getattr(task.get_coro(), "__name__", "") == "_watch_deadline"
        )
        assert await _settle(lambda: watcher.cancelling() > 0), (
            "precondition: the delivery's finally is joining its watcher"
        )
        delivery.cancel()
        await asyncio.sleep(0.1)
        release.set()
        await asyncio.gather(delivery, return_exceptions=True)
        attempt = runs_db.automatic_work.read_attempt(
            attempt_id, owner_id=wake._owner_id
        )
        assert attempt.state == "completed", attempt.state
        assert session.id not in wake._active
        assert session.id not in wake._automatic_primary_claims
    finally:
        release.set()
        if delivery is not None:
            await asyncio.gather(delivery, return_exceptions=True)
        await asyncio.gather(*turns, return_exceptions=True)
        await asyncio.gather(*wake._delivery_tasks, return_exceptions=True)
        wake.dispose()
        runs_db.close()
        chacha.close()


@pytest.mark.asyncio
@private_profile_test
async def test_a_refusal_ready_when_the_turn_completes_does_not_stop_the_session(
    tmp_path, request, monkeypatch
):
    """TASK-44744 review N1: the delivery's ``finally`` cancels its deadline
    watcher in its own step. A watcher refusal already queued for the next step
    must not stop the session (and pause its queued prompts) after the turn
    completed."""
    from tldw_chatbook.Agents.automatic_work_budget import AutomaticWorkRefused
    from tldw_chatbook.Agents.automatic_work_runtime import AutomaticWorkContext
    from tldw_chatbook.Chat import console_fleet_wake

    chacha, _app, runs_db, _store, session, _gateway, _bridge, controller = (
        _controller_rig(tmp_path)
    )
    wake = controller.fleet_wake
    loop = asyncio.get_running_loop()
    at_gate, gate = asyncio.Event(), loop.create_future()
    real_call = console_fleet_wake.run_owned_db_call_to_end

    async def gated_call(owner, operation, /, *args, **kwargs):
        if getattr(operation, "__func__", None) is AutomaticWorkContext.check:
            at_gate.set()
            await gate  # the watcher's check, refused on demand
        return await real_call(owner, operation, *args, **kwargs)

    monkeypatch.setattr(console_fleet_wake, "run_owned_db_call_to_end", gated_call)
    real_settle = wake._settle_delivery

    def settle(*args):
        # The refusal becomes ready in the step that schedules settlement.
        if not gate.done():
            gate.set_exception(AutomaticWorkRefused("deadline_exceeded"))
        return real_settle(*args)

    monkeypatch.setattr(wake, "_settle_delivery", settle)
    stops = []
    monkeypatch.setattr(
        controller, "_signal_stop", lambda **kwargs: stops.append(kwargs)
    )
    turns = []

    def submitter(notice, *, session_id, wake_authorization, on_terminal):
        async def turn():
            assert await wake.accept(wake_authorization, session_id)
            await asyncio.wait_for(at_gate.wait(), 5)
            on_terminal(True)

        turns.append(asyncio.create_task(turn()))
        return "turn"

    wake.bind_runtime_submitter(submitter)
    _, child = _terminal_subagent_run(runs_db, session.id)
    wake.on_fleet_drained(_drain(session.id, _survivor(child)))
    try:
        assert await _settle(lambda: bool(turns))
        await asyncio.gather(*turns)
        assert await _settle(lambda: not wake._delivery_tasks)
        assert stops == [], "a refusal stopped the session after its turn completed"
    finally:
        if not gate.done():
            gate.cancel()
        elif not gate.cancelled():
            gate.exception()
        await asyncio.gather(*turns, return_exceptions=True)
        await asyncio.gather(*wake._delivery_tasks, return_exceptions=True)
        wake.dispose()
        runs_db.close()
        chacha.close()


@pytest.mark.asyncio
@private_profile_test
async def test_persona_buddy_wake_tracks_pending_delivery_and_exact_settlement(
    request,
    tmp_path,
):
    """The real wake coordinator mirrors membership until delivery settles."""
    chacha, _app, runs_db, _store, session, gateway, _bridge, controller = (
        _controller_rig(tmp_path)
    )
    buddy = PersonaBuddyController()
    sink = PersonaBuddyConsoleAdapter(buddy)
    controller.fleet_wake.buddy_sink = sink
    try:
        _parent, run_id = _terminal_subagent_run(runs_db, session.id)
        gate = asyncio.Event()
        gateway.stream_gate = gate
        controller.fleet_wake.on_fleet_drained(
            _drain(session.id, _survivor(run_id, session_id=session.id))
        )
        assert await _settle(lambda: bool(gateway.payloads))
        assert buddy.snapshot().state == "wake_armed"

        gate.set()
        assert await _settle(lambda: not controller.fleet_wake.has_pending(session.id))
        assert buddy.snapshot().state == "idle"
    finally:
        chacha.close()


@pytest.mark.asyncio
@private_profile_test
async def test_a_wake_notice_is_led_by_an_always_on_plugin_rule(
    request, tmp_path, monkeypatch
):
    """TASK-49394: the rule goes in front of the notice, not to the earlier
    user message it was first placed at."""
    from Tests.Chat.test_console_project_instruction_traces import _use_plugin_rules

    chacha, _app, runs_db, store, session, gateway, _bridge, controller = (
        _controller_rig(tmp_path)
    )
    _use_plugin_rules(SimpleNamespace(controller=controller), monkeypatch)
    store.append_message(
        session.id, role=ConsoleMessageRole.USER, content="earlier", persist=True
    )
    try:
        _parent, run_id = _terminal_subagent_run(runs_db, session.id)
        controller.fleet_wake.on_fleet_drained(
            _drain(session.id, _survivor(run_id, session_id=session.id))
        )
        assert await _settle(
            lambda: not controller.fleet_wake.has_pending(session.id), 30
        )
        (rows,) = gateway.payloads
        earlier, notice = [row["content"] for row in rows if row["role"] == "user"]
        assert earlier == "earlier"
        assert notice.index("ALWAYS_RULE_BODY") < notice.index("child answer")
    finally:
        await _close_controller_rig(chacha, runs_db, controller)


# ---------------------------------------------------------------------------
# 1. The full chain (real bridge, real gated child) -- the headline red.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@private_profile_test
async def test_a_survivor_settle_wakes_the_supervisor_with_a_machine_notice(
    request,
    tmp_path,
):
    """The reproduced gap, green: turn returns while the child runs; the
    child settles; ONE wake turn reaches the provider with the child's
    result as a machine-labelled trailing user-role entry; the transcript
    gains a machine-origin SYSTEM row and NO new USER row; the composer
    hook never fires; the mark clears only after acceptance."""
    chacha = CharactersRAGDB(str(tmp_path / "chacha.sqlite"), client_id="t")
    try:
        app = _AppStub(chacha)
        gate, gateway, db, store, session, aid, bridge = _survivor_bridge(
            tmp_path,
            parent_script=[
                [_fence("spawn_subagent", {"task": "long job"})],
                ["turn final"],
            ],
            needed=1,
        )
        register_fleet_attention(bridge, app)
        wake_gateway = _RecordingWakeGateway()
        controller = ConsoleChatController(
            store=store,
            provider_gateway=wake_gateway,
            agent_bridge=bridge,
            agent_runtime_enabled=False,
        )
        bind_fleet_marks(controller, app)
        controller.fleet_wake.wire()
        runtime = ConsoleRuntime(app)
        runtime.set_chat_store(store)
        bind_runtime_app(controller, runtime)
        runtime.set_chat_controller(controller)
        screen_context_calls: list[str] = []

        def screen_context(session_id: str) -> ConsoleTurnConfigurationSnapshot:
            screen_context_calls.append(session_id)
            return ConsoleTurnConfigurationSnapshot.capture(
                session_id=session_id,
                provider_selection=ConsoleProviderSelection(
                    provider="screen-provider",
                    explicit_model="screen-model",
                ),
            )

        controller._turn_context_provider = screen_context
        wake_stream_gate = asyncio.Event()
        wake_gateway.stream_gate = wake_stream_gate
        submit_calls: list[dict[str, object]] = []
        submit_draft = controller.submit_draft

        async def tracked_submit(draft: str, **kwargs):
            submit_calls.append({"draft": draft, **kwargs})
            return await submit_draft(draft, **kwargs)

        controller.submit_draft = tracked_submit

        async def reject_prompt_chain(**_kwargs):
            raise AssertionError("agent wake must bypass prompt-chain scheduling")

        controller.run_prompt_chain = reject_prompt_chain
        accepted_hook_calls: list[str] = []
        controller.on_submission_accepted = lambda: accepted_hook_calls.append(
            "composer-clear"
        )
        user_rows_before = len(
            [
                m
                for m in store.messages_for_session(session.id)
                if m.role is ConsoleMessageRole.USER
            ]
        )
        try:
            outcome = _run(bridge, store, session, aid, conversation_id=session.id)
            assert outcome.status == "done"
            assert gateway.entered_event.wait(5), "the child never started"
        finally:
            gate.set()
        _join_fleet_threads()

        woke = await _settle(lambda: submit_calls)
        assert woke, (
            "the survivor settled and NO wake turn reached controller execution"
        )
        try:
            assert len(runtime._turn_custody) == 1
            record = next(iter(runtime._turn_custody.values()))
            request = record.request
            assert request is not None
            assert request.turn_id == record.turn_id
            assert request.session_id == session.id
            assert request.attachment_ids == ()
            assert request.staged_evidence_launch is None
            assert record.inputs.attachments == ()
            assert screen_context_calls == []
            assert request.configuration.provider_selection.provider == "llama_cpp"
            assert len(submit_calls) == 1
            assert submit_calls[0]["draft"] == request.draft
            assert submit_calls[0]["origin"] is ConsoleSubmissionOrigin.AGENT_WAKE
            assert submit_calls[0]["configuration"] == replace(
                request.configuration,
                skill_context_maximum={
                    **request.configuration.skill_context_maximum,
                    "plugin_turn_id": request.turn_id,
                },
            )
            authorization = submit_calls[0]["wake_authorization"]
            assert isinstance(authorization, AgentWakeAuthorization)
            assert controller.fleet_wake.authorizes(authorization, session.id)
        finally:
            wake_stream_gate.set()

        assert await _settle(lambda: wake_gateway.payloads)
        assert await _settle(lambda: not runtime._turn_custody)
        assert len(wake_gateway.payloads) == 1

        # The model payload: the notice is the TRAILING user-role entry,
        # fully labelled, carrying the child's agent_runs.result.
        tail = wake_gateway.payloads[0][-1]
        assert tail["role"] == "user"
        assert WAKE_NOTICE_HEADER in tail["content"]
        assert "not user input" in tail["content"]
        assert "not approval" in tail["content"]
        assert "child answer" in tail["content"]

        # The transcript: NO new USER row; one SYSTEM row, machine-origin,
        # BEFORE the wake's own assistant reply.
        messages = store.messages_for_session(session.id)
        user_rows_after = [m for m in messages if m.role is ConsoleMessageRole.USER]
        assert len(user_rows_after) == user_rows_before, (
            "a wake must never write a USER transcript row"
        )
        notice_rows = [
            m
            for m in messages
            if m.role is ConsoleMessageRole.SYSTEM
            and getattr(m.metadata, "origin", "") == "agent_wake"
        ]
        assert len(notice_rows) == 1
        assert WAKE_NOTICE_HEADER in notice_rows[0].content
        notice_index = messages.index(notice_rows[0])
        reply_rows = [m for m in messages if m.content == "wake reply"]
        assert reply_rows and messages.index(reply_rows[0]) > notice_index, (
            "the wake reply must follow its own notice row"
        )

        # Never the composer's business.
        assert accepted_hook_calls == []

        assert await _settle(lambda: not controller.fleet_wake.has_pending(session.id))
        # Delivered: mark cleared through the named seam, pending drained,
        # and the durable per-run ledger stamped. A successful stamp
        # survives restart; this does not cover a crash before stamping.
        assert not app.conversation_local_marks_service.has_mark(
            session.id, ConversationLocalMarksService.FLEET_UNSEEN
        )
        assert not controller.fleet_wake.has_pending(session.id)
        stamped = [
            run
            for run in db.list_runs(session.id, agent_kind="subagent")
            if run.get("wake_delivered_at")
        ]
        assert len(stamped) == 1, (
            "the accepted wake must stamp its delivered run in the ledger"
        )
    finally:
        chacha.close()


@pytest.mark.asyncio
@private_profile_test
async def test_children_finishing_inside_their_turn_never_wake(tmp_path, request):
    """A within-turn child is the turn's own news. Survivor-proofing (the
    Task 3 M10 lesson): the same live coordinator then receives a REAL
    after-turn drain and does fire -- so the no-op was a decision, not a
    dead consumer."""
    chacha, app, runs_db, store, session, gateway, bridge, controller = _controller_rig(
        tmp_path
    )
    try:
        _parent, run_id = _terminal_subagent_run(runs_db, session.id)
        wake = controller.fleet_wake
        wake.on_fleet_drained(
            _drain(session.id, _within_turn(run_id, session_id=session.id))
        )
        assert await _quiet(lambda: gateway.payloads), (
            "a within-turn child must not wake anyone"
        )
        assert not wake.has_pending(session.id)

        # A run-id-less survivor (child died before create_run: no row, no
        # result, nothing to wake on -- Task 2's consumer contract).
        wake.on_fleet_drained(
            _drain(session.id, _survivor(None, session_id=session.id))
        )
        assert await _quiet(lambda: gateway.payloads), (
            "a child with no run row has nothing deliverable"
        )
        assert not wake.has_pending(session.id)

        wake.on_fleet_drained(
            _drain(session.id, _survivor(run_id, session_id=session.id))
        )
        assert await _settle(lambda: gateway.payloads), (
            "the SAME coordinator must fire for a real survivor drain"
        )
    finally:
        chacha.close()


# ---------------------------------------------------------------------------
# 2. Coalescing + notification dedupe.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@private_profile_test
async def test_one_wake_bundles_every_undelivered_completion(tmp_path, request):
    chacha, app, runs_db, store, session, gateway, bridge, controller = _controller_rig(
        tmp_path
    )
    try:
        parent_id, run_a = _terminal_subagent_run(
            runs_db,
            session.id,
            result="answer alpha hidden remainder",
            budget={"max_subagent_result_chars": 12},
        )
        _, run_b = _terminal_subagent_run(
            runs_db,
            session.id,
            parent_id=parent_id,
            result="answer beta",
            status="error",
        )
        wake = controller.fleet_wake
        wake.on_fleet_drained(
            _drain(
                session.id,
                _survivor(run_a, session_id=session.id),
                _survivor(run_b, status="error", session_id=session.id),
            )
        )
        assert await _settle(lambda: gateway.payloads)
        assert len(gateway.payloads) == 1, "N completions coalesce into ONE wake"
        notice = gateway.payloads[0][-1]["content"]
        assert "2 background sub-agents finished" in notice
        assert "answer alpha" in notice
        assert "hidden remainder" not in notice
        assert "answer beta" in notice
        assert "error" in notice, "a failed child's status is delivered honestly"
    finally:
        chacha.close()


@pytest.mark.asyncio
@private_profile_test
async def test_a_redelivered_drain_cannot_double_deliver(tmp_path, request):
    chacha, app, runs_db, store, session, gateway, bridge, controller = _controller_rig(
        tmp_path
    )
    try:
        _parent, run_id = _terminal_subagent_run(runs_db, session.id)
        wake = controller.fleet_wake
        event = _drain(session.id, _survivor(run_id, session_id=session.id))
        wake.on_fleet_drained(event)
        wake.on_fleet_drained(event)  # re-delivered (idempotence contract)
        assert await _settle(lambda: gateway.payloads)
        await _quiet(lambda: len(gateway.payloads) > 1)
        assert len(gateway.payloads) == 1
        assert gateway.payloads[0][-1]["content"].count("child answer") == 1
    finally:
        chacha.close()


@pytest.mark.asyncio
@private_profile_test
async def test_a_wake_takes_no_mixin_anchor_from_an_earlier_unsaved_user_row(
    tmp_path, request
):
    """TASK-39119: a wake writes no USER row, so the chat's last USER row is an
    earlier turn's. The wake anchored its mix-in attempt there, and when that
    row was not saved yet the turn was blocked ("Mix-in attempt could not be
    saved; response was not sent.") and never reached the provider. The save
    is held back here by never persisting the row."""
    chacha, app, runs_db, store, session, gateway, bridge, controller = _controller_rig(
        tmp_path
    )
    try:
        earlier = store.append_message(
            session.id,
            role=ConsoleMessageRole.USER,
            content="An earlier question",
            persist=False,
        )
        _parent, run_id = _terminal_subagent_run(runs_db, session.id)
        controller.fleet_wake.on_fleet_drained(
            _drain(session.id, _survivor(run_id, session_id=session.id))
        )
        assert await _settle(lambda: gateway.payloads), (
            "the wake never reached the provider: "
            f"{controller.run_state_for(session.id)!r}"
        )
        anchors = chacha.get_connection().execute(
            "SELECT user_message_id FROM console_prompt_mixin_attempts"
        ).fetchall()
        assert anchors == [], f"the wake recorded mix-in attempts: {anchors}"
        assert earlier.id not in str(gateway.payloads[0][-1])
    finally:
        await _close_controller_rig(chacha, runs_db, controller)


@pytest.mark.asyncio
@private_profile_test
async def test_a_failed_wake_reply_is_saved_as_failed(tmp_path, request):
    """TASK-39119 review: a wake takes no mix-in anchor, and the attempt's
    transaction was its reply row's only save before provider entry. Without
    it a failed wake reply left no row: nothing to show or retry after a
    restart. The empty reply row is saved before the provider is entered."""
    chacha, app, runs_db, store, session, gateway, bridge, controller = _controller_rig(
        tmp_path
    )
    try:
        store.append_message(
            session.id,
            role=ConsoleMessageRole.USER,
            content="An earlier question",
            persist=True,
        )

        def provider_down():
            raise RuntimeError("provider down")

        gateway.on_stream = provider_down
        _parent, run_id = _terminal_subagent_run(runs_db, session.id)
        controller.fleet_wake.on_fleet_drained(
            _drain(session.id, _survivor(run_id, session_id=session.id))
        )

        def failed_rows():
            return chacha.get_connection().execute(
                "SELECT content, deleted, assistant_generation_state FROM messages "
                "WHERE conversation_id=? AND lower(sender)='assistant'",
                (session.persisted_conversation_id,),
            ).fetchall()

        assert await _settle(lambda: gateway.payloads)
        assert await _settle(
            lambda: [tuple(row) for row in failed_rows()] == [("", 0, "failed")]
        ), f"the failed wake reply was not saved as failed: {failed_rows()}"
        # r12p-rev2 M1: it recorded no mix-ins, so it offers a plain Retry,
        # not "Regenerate with current mix-ins".
        from tldw_chatbook.Chat.console_message_actions import (
            ConsoleMessageActionService,
        )

        reply = next(
            row
            for row in reversed(store.messages_for_session(session.id))
            if row.role is ConsoleMessageRole.ASSISTANT
        )
        offered = [
            (action.action_id, action.label)
            for action in ConsoleMessageActionService().available_actions(reply)
            if action.action_id in {"retry", "regenerate"}
        ]
        assert offered == [("retry", "Retry")], offered
    finally:
        await _close_controller_rig(chacha, runs_db, controller)


@pytest.mark.asyncio
@pytest.mark.parametrize("earlier_user_row", [False, True])
@private_profile_test
async def test_a_wake_reply_is_the_durable_active_leaf(
    tmp_path, request, earlier_user_row
):
    """TASK-39119 review r12p-rev2 C1: the reply row saved before provider
    entry left pending persistence, so the write that moves the durable
    active-leaf cursor onto it never ran. A restart then walked from the
    wake's notice and lost the reply."""
    chacha, app, runs_db, store, session, gateway, bridge, controller = _controller_rig(
        tmp_path
    )
    try:
        if earlier_user_row:
            store.append_message(
                session.id,
                role=ConsoleMessageRole.USER,
                content="An earlier question",
                persist=True,
            )
        _parent, run_id = _terminal_subagent_run(runs_db, session.id)
        controller.fleet_wake.on_fleet_drained(
            _drain(session.id, _survivor(run_id, session_id=session.id))
        )

        def reply():
            rows = store.messages_for_session(session.id)
            return next(
                (
                    row
                    for row in reversed(rows)
                    if row.role is ConsoleMessageRole.ASSISTANT
                    and row.content == gateway.reply
                    and row.persisted_message_id is not None
                ),
                None,
            )

        def durable_leaf():
            return chacha.get_connection().execute(
                "SELECT active_leaf_message_id FROM conversations WHERE id=?",
                (session.persisted_conversation_id,),
            ).fetchone()[0]

        assert await _settle(lambda: reply() is not None, 10)
        await _settle(lambda: durable_leaf() == reply().persisted_message_id, 5)
        rows = {row.persisted_message_id: row for row in store.messages_for_session(session.id)}
        leaf = rows.get(durable_leaf())
        assert durable_leaf() == reply().persisted_message_id, (
            "the durable leaf is not the wake's reply: "
            f"{leaf.role.value if leaf else None} {getattr(leaf, 'content', '')[:40]!r}"
        )
    finally:
        await _close_controller_rig(chacha, runs_db, controller)


@pytest.mark.asyncio
@private_profile_test
async def test_a_refused_wake_loses_nothing_and_is_retried(tmp_path, request):
    """Refusal direction of notification dedupe: the provider blocks the first
    attempt -> no notice row, pending + mark retained; the retry
    delivers, and only THEN does the mark clear."""
    chacha, app, runs_db, store, session, gateway, bridge, controller = _controller_rig(
        tmp_path
    )
    try:
        runtime = ConsoleRuntime(app)
        runtime.set_chat_store(store)
        bind_runtime_app(controller, runtime)
        runtime.set_chat_controller(controller)
        _parent, run_id = _terminal_subagent_run(runs_db, session.id)
        app.conversation_local_marks_service.set_mark(
            session.id, ConversationLocalMarksService.FLEET_UNSEEN
        )
        gateway.ready = False
        wake = controller.fleet_wake
        wake.on_fleet_drained(
            _drain(session.id, _survivor(run_id, session_id=session.id))
        )
        assert await _quiet(lambda: gateway.payloads), (
            "a not-ready provider must refuse the wake before any stream"
        )
        assert wake.has_pending(session.id), "a refused wake keeps its pending bit"
        assert not runs_db.get_run(run_id).get("wake_delivered_at"), (
            "a refused wake must never stamp the durable delivered ledger"
        )
        assert app.conversation_local_marks_service.has_mark(
            session.id, ConversationLocalMarksService.FLEET_UNSEEN
        ), "a refused wake must not clear the durable mark"
        notice_rows = [
            m
            for m in store.messages_for_session(session.id)
            if getattr(m.metadata, "origin", "") == "agent_wake"
        ]
        assert notice_rows == [], "a refused wake leaves no orphaned notice row"

        gateway.ready = True
        wake.retry_soon()
        assert await _settle(lambda: gateway.payloads), "the retry never delivered"
        assert await _settle(lambda: not wake.has_pending(session.id))
        assert not app.conversation_local_marks_service.has_mark(
            session.id, ConversationLocalMarksService.FLEET_UNSEEN
        ), "delivery must clear the mark through the named seam"
        assert runs_db.get_run(run_id).get("wake_delivered_at"), (
            "the retried delivery must stamp the ledger"
        )
        assert await _settle(lambda: not runtime._turn_custody)
    finally:
        chacha.close()


@pytest.mark.asyncio
@private_profile_test
async def test_post_durable_runtime_failure_settles_bound_wake_once(tmp_path, request):
    chacha, app, runs_db, store, session, gateway, bridge, controller = (
        _controller_rig(tmp_path)
    )
    try:
        runtime = ConsoleRuntime(app)
        runtime.set_chat_store(store)
        bind_runtime_app(controller, runtime)
        runtime.set_chat_controller(controller)
        _parent, run_id = _terminal_subagent_run(runs_db, session.id)
        submit_draft = controller.submit_draft
        attempts = 0

        async def accepted_then_raise_once(draft: str, **kwargs):
            nonlocal attempts
            attempts += 1
            result = await submit_draft(draft, **kwargs)
            if attempts == 1:
                raise RuntimeError("post-durable failure")
            return result

        controller.submit_draft = accepted_then_raise_once
        wake = controller.fleet_wake
        wake.on_fleet_drained(
            _drain(session.id, _survivor(run_id, session_id=session.id))
        )

        assert await _settle(lambda: attempts >= 1)
        assert await _settle(lambda: not wake.has_pending(session.id))
        assert await _settle(lambda: not runtime._turn_custody)
        await _quiet(lambda: attempts > 1)

        assert attempts == 1
        assert len(gateway.payloads) == 1
        assert runs_db.get_run(run_id).get("wake_delivered_at")
    finally:
        chacha.close()


@pytest.mark.asyncio
@private_profile_test
async def test_children_settling_during_a_wake_turn_ride_the_next_wake(tmp_path, request):
    """No double-delivery ACROSS the wake boundary: a child settling while
    the wake turn streams joins the NEXT wake, and the mark -- re-written
    by the attention consumer for that new settle -- survives the FIRST
    wake's delivery commit (clear-only-when-nothing-undelivered)."""
    chacha, app, runs_db, store, session, gateway, bridge, controller = _controller_rig(
        tmp_path
    )
    try:
        parent_id, run_a = _terminal_subagent_run(
            runs_db, session.id, result="first answer"
        )
        _, run_b = _terminal_subagent_run(
            runs_db, session.id, parent_id=parent_id, result="second answer"
        )
        marks = app.conversation_local_marks_service
        marks.set_mark(session.id, ConversationLocalMarksService.FLEET_UNSEEN)
        wake = controller.fleet_wake
        #: has_mark observed the instant wake #2's stream begins -- i.e.
        #: AFTER wake #1's delivery commit, BEFORE #2 delivers. The mark
        #: must still be set there: run_b is undelivered, and a cleared
        #: badge over an undelivered completion is the exact lie the
        #: clear-only-when-nothing-undelivered guard exists to prevent
        #: (first-attempt survivor M4 of the mutation round: the
        #: final-state asserts below could not see this window).
        mark_between_wakes: list[bool] = []

        def mid_stream_settle():
            if len(gateway.payloads) == 1:
                # The second survivor settles while wake #1 streams: the
                # attention consumer would re-write the mark on its thread;
                # mirror both halves here.
                marks.set_mark(session.id, ConversationLocalMarksService.FLEET_UNSEEN)
                wake.on_fleet_drained(
                    _drain(session.id, _survivor(run_b, session_id=session.id))
                )
            elif len(gateway.payloads) == 2:
                mark_between_wakes.append(
                    marks.has_mark(
                        session.id, ConversationLocalMarksService.FLEET_UNSEEN
                    )
                )

        gateway.on_stream = mid_stream_settle
        wake.on_fleet_drained(
            _drain(session.id, _survivor(run_a, session_id=session.id))
        )
        assert await _settle(lambda: len(gateway.payloads) >= 2), (
            "the mid-turn settle never got its own follow-up wake"
        )
        assert len(gateway.payloads) == 2
        first = gateway.payloads[0][-1]["content"]
        second = gateway.payloads[1][-1]["content"]
        assert "first answer" in first and "second answer" not in first
        assert "second answer" in second and "first answer" not in second, (
            "wake #2 must carry ONLY what wake #1 had not delivered"
        )
        assert mark_between_wakes == [True], (
            "between the wakes the mark must still point at the "
            "undelivered second completion -- wake #1's commit may clear "
            "it only when NOTHING undelivered remains"
        )
        # After everything delivered: mark gone, pending gone.
        assert await _settle(lambda: not wake.has_pending(session.id))
        assert not marks.has_mark(
            session.id, ConversationLocalMarksService.FLEET_UNSEEN
        )
    finally:
        chacha.close()


# ---------------------------------------------------------------------------
# 3. Scheduling: gates, retries, ties, staging.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@private_profile_test
async def test_a_busy_session_defers_the_wake_until_its_terminal_transition(
    request,
    tmp_path,
):
    chacha, app, runs_db, store, session, gateway, bridge, controller = _controller_rig(
        tmp_path
    )
    try:
        _parent, run_id = _terminal_subagent_run(runs_db, session.id)
        controller._set_run_state(
            ConsoleRunState(ConsoleRunStatus.STREAMING, "manual turn running"),
            session_id=session.id,
        )
        wake = controller.fleet_wake
        wake.on_fleet_drained(
            _drain(session.id, _survivor(run_id, session_id=session.id))
        )
        assert await _quiet(lambda: gateway.payloads), (
            "a wake must never fire into a session whose run is in flight"
        )
        assert wake.has_pending(session.id)

        # The manual run ends: the terminal transition ITSELF is the retry
        # trigger (the production hook in _set_run_state, not a test poke).
        controller._set_run_state(
            ConsoleRunState(ConsoleRunStatus.COMPLETED, "done"),
            session_id=session.id,
        )
        assert await _settle(lambda: gateway.payloads), (
            "the terminal transition never retried the deferred wake"
        )
    finally:
        chacha.close()


@pytest.mark.asyncio
@private_profile_test
async def test_the_global_cap_defers_a_wake_like_any_other_send(tmp_path, request):
    """max_parallel_runs applies to a wake exactly as to a manual send
    (spec: a wake turn is a normal turn under every cap)."""
    chacha, app, runs_db, store, session, gateway, bridge, controller = _controller_rig(
        tmp_path
    )
    try:
        _parent, run_id = _terminal_subagent_run(runs_db, session.id)
        busy_sessions = [store.create_session(title=f"busy {i}") for i in range(3)]
        for busy in busy_sessions:
            controller._set_run_state(
                ConsoleRunState(ConsoleRunStatus.STREAMING, "busy"),
                session_id=busy.id,
            )
        assert controller.send_refusal_copy(session.id) is not None, (
            "harness must actually saturate the cap"
        )
        wake = controller.fleet_wake
        wake.on_fleet_drained(
            _drain(session.id, _survivor(run_id, session_id=session.id))
        )
        assert await _quiet(lambda: gateway.payloads), (
            "a wake must wait for a cap slot like any send"
        )
        controller._set_run_state(
            ConsoleRunState(ConsoleRunStatus.COMPLETED, "done"),
            session_id=busy_sessions[0].id,
        )
        assert await _quiet(lambda: gateway.payloads, seconds=0.1)
        controller._set_run_state(
            ConsoleRunState(ConsoleRunStatus.COMPLETED, "done"),
            session_id=busy_sessions[1].id,
        )
        assert await _settle(lambda: gateway.payloads), (
            "freeing a cap slot never retried the wake"
        )
    finally:
        chacha.close()


@pytest.mark.asyncio
@private_profile_test
async def test_a_queue_owned_session_defers_the_wake(tmp_path, request):
    chacha, app, runs_db, store, session, gateway, bridge, controller = _controller_rig(
        tmp_path
    )
    try:
        _parent, run_id = _terminal_subagent_run(runs_db, session.id)
        # Instance-attr replacement of the real coordinator's gate: queued
        # work owns the next generation for this session.
        controller.prompt_queue_coordinator.controls_generation = lambda sid: (
            sid == session.id
        )
        wake = controller.fleet_wake
        wake.on_fleet_drained(
            _drain(session.id, _survivor(run_id, session_id=session.id))
        )
        assert await _quiet(lambda: gateway.payloads), (
            "queued messages own the next turn; a wake must not steal it"
        )
        assert wake.has_pending(session.id)

        controller.prompt_queue_coordinator.controls_generation = lambda sid: False
        # Chain end fires the production retry hook.
        controller._publish_queue_chain_terminal(
            session.id, ConsoleRunStatus.COMPLETED, None
        )
        assert await _settle(lambda: gateway.payloads), (
            "queue-chain end never retried the deferred wake"
        )
    finally:
        chacha.close()


@pytest.mark.asyncio
@private_profile_test
async def test_stop_fires_for_wake_run_terminal_state(tmp_path, request):
    """console run hooks Task 8: a headless wake turn reaching terminal
    state fires ``Stop`` exactly once -- no Console view is attached (the
    rig never wires a screen), so the run-state terminal stamp itself is
    the seam. Wake turns report run outcomes like any other (spec: Stop
    fires for wake turns too; only UserPromptSubmit is wake-exempt)."""
    notifications: list[tuple[str, dict]] = []

    class _RecordingEngine:
        """Records every notify() fire; runs nothing. Every instance
        appends to the ONE shared list, so the controller's per-send
        accessor resolution all lands in the same recorder."""

        def notify(self, event, **kwargs):
            notifications.append((event, kwargs))

    chacha, app, runs_db, store, session, gateway, bridge, controller = (
        _controller_rig(tmp_path, ensure_run_hooks=lambda: _RecordingEngine())
    )

    try:
        _parent, run_id = _terminal_subagent_run(runs_db, session.id)
        controller.fleet_wake.on_fleet_drained(
            _drain(session.id, _survivor(run_id, session_id=session.id))
        )
        assert await _settle(lambda: gateway.payloads), (
            "the wake turn never reached the provider"
        )
        assert await _settle(
            lambda: any(event == "Stop" for event, _ in notifications)
        ), "Stop never fired for the headless wake run's terminal state"

        stop_fires = [kw for event, kw in notifications if event == "Stop"]
        assert len(stop_fires) == 1, notifications
        assert stop_fires[0]["session_id"] == session.id
        assert stop_fires[0]["data"] == {"status": "completed"}
    finally:
        chacha.close()


@pytest.mark.asyncio
@private_profile_test
async def test_user_wins_ties_a_composer_draft_defers_the_wake(tmp_path, request):
    """The pinned tie-break: while the user-priority probe reports a claim
    (screen wiring: a non-empty composer draft -- which also covers the
    dispatch gap, since the composer clears only on ACCEPTED sends), a due
    wake defers; a RAISING probe defers too (user wins on uncertainty);
    the claim ending plus any retry trigger delivers."""
    chacha, app, runs_db, store, session, gateway, bridge, controller = _controller_rig(
        tmp_path
    )
    try:
        _parent, run_id = _terminal_subagent_run(runs_db, session.id)
        draft_present = True
        probed: list[str] = []

        def probe(session_id: str) -> bool:
            probed.append(session_id)
            return draft_present

        controller.wake_user_priority_probe = probe
        wake = controller.fleet_wake
        wake.on_fleet_drained(
            _drain(session.id, _survivor(run_id, session_id=session.id))
        )
        assert await _quiet(lambda: gateway.payloads), (
            "the user's pending draft must never lose its slot to a wake"
        )
        assert probed and probed[0] == session.id
        assert wake.has_pending(session.id)

        controller.wake_user_priority_probe = lambda sid: (_ for _ in ()).throw(
            RuntimeError("broken probe")
        )
        wake.retry_soon()
        assert await _quiet(lambda: gateway.payloads), (
            "a raising probe must defer -- user wins on uncertainty"
        )

        draft_present = False
        controller.wake_user_priority_probe = probe
        wake.retry_soon()
        assert await _settle(lambda: gateway.payloads), (
            "the cleared draft never let the wake through"
        )
    finally:
        chacha.close()


@pytest.mark.asyncio
@private_profile_test
async def test_no_open_session_means_the_mark_is_the_staged_wake(tmp_path, request):
    chacha, app, runs_db, store, session, gateway, bridge, controller = _controller_rig(
        tmp_path
    )
    try:
        foreign_conversation = "conv-not-open-anywhere"
        _parent, run_id = _terminal_subagent_run(runs_db, foreign_conversation)
        app.conversation_local_marks_service.set_mark(
            foreign_conversation, ConversationLocalMarksService.FLEET_UNSEEN
        )
        wake = controller.fleet_wake
        wake.on_fleet_drained(
            _drain(foreign_conversation, _survivor(run_id, session_id="gone"))
        )
        assert await _quiet(lambda: gateway.payloads), (
            "no open session -> nothing to submit into"
        )
        assert wake.has_pending(foreign_conversation)
        assert app.conversation_local_marks_service.has_mark(
            foreign_conversation, ConversationLocalMarksService.FLEET_UNSEEN
        ), "the durable mark stays the staged wake"
    finally:
        chacha.close()


@pytest.mark.asyncio
@private_profile_test
async def test_wake_delivery_allows_two_conversations_at_a_time(tmp_path, request):
    """Both automatic conversations progress while a manual slot remains free."""
    chacha, app, runs_db, store, session, gateway, bridge, controller = (
        _controller_rig(tmp_path)
    )
    try:
        second = store.create_session(title="Second")
        chacha.add_conversation({"id": second.id, "title": "Second"})
        store.rebind_persisted_conversation(second.id, second.id)
        _parent_a, run_a = _terminal_subagent_run(
            runs_db, session.id, result="alpha result"
        )
        _parent_b, run_b = _terminal_subagent_run(
            runs_db, second.id, result="beta result"
        )
        gate = asyncio.Event()
        gateway.stream_gate = gate
        wake = controller.fleet_wake
        wake.on_fleet_drained(
            _drain(session.id, _survivor(run_a, session_id=session.id))
        )
        wake.on_fleet_drained(
            _drain(second.id, _survivor(run_b, session_id=second.id))
        )
        assert await _settle(lambda: len(gateway.payloads) == 2)
        assert set(wake.delivering_session_ids()) == {session.id, second.id}
        gateway.stream_gate = None
        gate.set()
        assert await _settle(lambda: len(gateway.payloads) == 2), (
            "finishing wake #1 must chain wake #2"
        )
        contents = [p[-1]["content"] for p in gateway.payloads]
        assert any("alpha result" in c for c in contents)
        assert any("beta result" in c for c in contents)
    finally:
        chacha.close()


@pytest.mark.asyncio
@private_profile_test
async def test_a_wake_turn_occupies_the_sessions_send_slot(tmp_path, request):
    """A woken turn is a normal turn under the caps: while it streams, the
    session refuses a manual send exactly as any in-flight run does."""
    chacha, app, runs_db, store, session, gateway, bridge, controller = _controller_rig(
        tmp_path
    )
    try:
        _parent, run_id = _terminal_subagent_run(runs_db, session.id)
        gate = asyncio.Event()
        gateway.stream_gate = gate
        wake = controller.fleet_wake
        wake.on_fleet_drained(
            _drain(session.id, _survivor(run_id, session_id=session.id))
        )
        assert await _settle(lambda: gateway.payloads)
        assert controller.send_refusal_copy(session.id) is not None, (
            "a streaming wake turn must hold the session's slot"
        )
        assert controller.run_state_for(session.id).status is (
            ConsoleRunStatus.STREAMING
        )
        gate.set()
        assert await _settle(
            lambda: controller.run_state_for(session.id).is_send_allowed
        )
    finally:
        chacha.close()


@pytest.mark.asyncio
@private_profile_test
async def test_one_conversations_failed_delivery_does_not_strand_anothers(
    request,
    tmp_path,
):
    """One conversation's preflight failure cannot hold another wake slot."""
    chacha, app, runs_db, store, session, gateway, bridge, controller = (
        _controller_rig(tmp_path)
    )
    try:
        second = store.create_session(title="Second")
        chacha.add_conversation({"id": second.id, "title": "Second"})
        store.rebind_persisted_conversation(second.id, second.id)
        _pa, run_a = _terminal_subagent_run(runs_db, session.id, result="alpha")
        _pb, run_b = _terminal_subagent_run(runs_db, second.id, result="beta")
        real_resolve = gateway.resolve_for_send
        from tldw_chatbook.Agents.automatic_work_runtime import current_automatic_work

        first_chain = runs_db.get_run(run_a)["work_chain_id"]

        async def exploding_resolve(selection):
            context = current_automatic_work()
            if context is not None and context.chain_id == first_chain:
                raise RuntimeError("probe blew up mid-wake")
            return await real_resolve(selection)

        gateway.resolve_for_send = exploding_resolve
        wake = controller.fleet_wake
        # Both pending before either asynchronous preparation runs. Failure
        # belongs to a specific chain, regardless of executor completion order.
        wake.on_fleet_drained(
            _drain(session.id, _survivor(run_a, session_id=session.id))
        )
        wake.on_fleet_drained(_drain(second.id, _survivor(run_b, session_id=second.id)))
        assert await _settle(lambda: gateway.payloads), (
            "the surviving conversation's wake never fired after the "
            "other's delivery raised"
        )
        assert any("beta" in p[-1]["content"] for p in gateway.payloads), (
            "the delivered wake must be the SECOND conversation's"
        )
        # The failed conversation keeps its pending bit for a later retry.
        assert wake.has_pending(session.id)
    finally:
        chacha.close()


# ---------------------------------------------------------------------------
# 4. Mount-claim: the durable mark IS the staged wake.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@private_profile_test
async def test_mount_claim_delivers_a_marked_conversations_result_from_the_db(
    request,
    tmp_path,
):
    """The second reproduced red, green: nothing in memory survived (the
    settle happened with Console closed); the mark names the conversation
    and the durable per-run ``wake_delivered_at`` ledger defines what is
    still owed. Within-turn children and survivors an earlier wake
    already stamped stay excluded."""
    chacha, app, runs_db, store, session, gateway, bridge, controller = _controller_rig(
        tmp_path
    )
    try:
        conversation_id = session.id
        chain = runs_db.automatic_work.create_chain(conversation_id, root_submission_id="manual")
        parent_id = runs_db.create_run(
            conversation_id=conversation_id, agent_kind="primary", work_chain_id=chain
        )
        # A within-turn child: terminal BEFORE its parent -> excluded.
        within_id = runs_db.create_run(
            conversation_id=conversation_id,
            agent_kind="subagent",
            task="quick job",
            parent_run_id=parent_id,
        )
        runs_db.set_status(within_id, "done", "the within-turn answer")
        runs_db.set_status(parent_id, "done", "turn final")
        # A survivor an EARLIER wake already carried: a genuine survivor
        # by every timing rule -- ONLY its ledger stamp can exclude it,
        # which is exactly the pin (a timestamp rule against the mark
        # could never recover this, per the ledger commit's own record).
        old_id = runs_db.create_run(
            conversation_id=conversation_id,
            agent_kind="subagent",
            task="old job",
            parent_run_id=parent_id,
        )
        runs_db.set_status(old_id, "done", "the already-delivered answer")
        assert runs_db.mark_wake_delivered([old_id]) == 1
        app.conversation_local_marks_service.set_mark(
            conversation_id, ConversationLocalMarksService.FLEET_UNSEEN
        )
        # The undelivered survivor: terminal after the parent, at mark time.
        fresh_id = runs_db.create_run(
            conversation_id=conversation_id,
            agent_kind="subagent",
            task="long job",
            parent_run_id=parent_id,
        )
        runs_db.set_status(fresh_id, "done", "the staged child answer")

        wake = controller.fleet_wake
        assert wake.seed_from_marks() == 1
        wake.retry_soon()
        assert await _settle(lambda: gateway.payloads), (
            "the staged wake never fired at mount-claim"
        )
        notice = gateway.payloads[0][-1]["content"]
        assert "the staged child answer" in notice
        assert "the within-turn answer" not in notice, (
            "a within-turn child was already delivered by its own turn"
        )
        assert "the already-delivered answer" not in notice, (
            "a ledger-stamped survivor was already carried by an earlier wake"
        )
        assert await _settle(
            lambda: (
                not app.conversation_local_marks_service.has_mark(
                    conversation_id, ConversationLocalMarksService.FLEET_UNSEEN
                )
            )
        ), "the claimed mark must clear after delivery"
    finally:
        chacha.close()


@pytest.mark.asyncio
@private_profile_test
async def test_a_pending_run_the_ledger_shows_delivered_is_dropped_not_reannounced(
    request,
    tmp_path,
):
    """The restart-race belt: the drain re-delivers (or a mount seeds) a
    run some earlier wake already stamped in the durable ledger. Compose
    drops it -- from the notice AND from the registry -- instead of
    announcing the same result twice."""
    chacha, app, runs_db, store, session, gateway, bridge, controller = _controller_rig(
        tmp_path
    )
    try:
        parent_id, delivered_id = _terminal_subagent_run(
            runs_db, session.id, result="already announced"
        )
        assert runs_db.mark_wake_delivered([delivered_id]) == 1
        _, fresh_id = _terminal_subagent_run(
            runs_db,
            session.id,
            parent_id=parent_id,
            result="genuinely new",
        )
        wake = controller.fleet_wake
        wake.on_fleet_drained(
            _drain(
                session.id,
                _survivor(delivered_id, session_id=session.id),
                _survivor(fresh_id, session_id=session.id),
            )
        )
        assert await _settle(lambda: gateway.payloads)
        notice = gateway.payloads[0][-1]["content"]
        assert "genuinely new" in notice
        assert "already announced" not in notice, (
            "a ledger-stamped run must never be re-announced"
        )
        assert await _settle(lambda: not wake.has_pending(session.id)), (
            "the stale entry must leave the registry, not strand it"
        )
    finally:
        chacha.close()


# ---------------------------------------------------------------------------
# 5. Authority + the kill switch.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@private_profile_test
async def test_agent_wake_origin_is_unreachable_without_the_coordinator_token(
    request,
    tmp_path,
):
    chacha, app, runs_db, store, session, gateway, bridge, controller = _controller_rig(
        tmp_path
    )
    try:
        with pytest.raises(PermissionError):
            await controller.submit_draft(
                "forged notice",
                session_id=session.id,
                origin=ConsoleSubmissionOrigin.AGENT_WAKE,
            )
        # A token minted by a FOREIGN coordinator is refused too.
        foreign = ConsoleFleetWakeCoordinator(controller)
        forged = AgentWakeAuthorization(
            foreign,
            session.id,
            _key=console_fleet_wake._WAKE_AUTHORIZATION_KEY,
        )
        with pytest.raises(PermissionError):
            await controller.submit_draft(
                "forged notice",
                session_id=session.id,
                origin=ConsoleSubmissionOrigin.AGENT_WAKE,
                wake_authorization=forged,
            )
        # And the coordinator's own token is live ONLY while it delivers.
        idle_token = AgentWakeAuthorization(
            controller.fleet_wake,
            session.id,
            _key=console_fleet_wake._WAKE_AUTHORIZATION_KEY,
        )
        assert not controller.fleet_wake.authorizes(idle_token, session.id)
        assert store.messages_for_session(session.id) == [], (
            "refused wake submissions must leave no transcript trace"
        )
    finally:
        chacha.close()


def test_wake_authority_key_is_module_private():
    with pytest.raises(PermissionError):
        AgentWakeAuthorization(object(), "s-1", _key=object())


@pytest.mark.asyncio
@private_profile_test
async def test_autowake_off_records_everything_and_fires_nothing(tmp_path, monkeypatch, request):
    """OFF must not lose completions (the brief's own wording): the mark
    and the pending record still land; the wake simply never fires -- at
    the drain AND at the mount-claim -- and flipping the switch back on
    delivers what was recorded, breaking any wake chain only while OFF."""
    monkeypatch.setenv("TLDW_AGENTS_AUTOWAKE_ENABLED", "false")
    chacha, app, runs_db, store, session, gateway, bridge, controller = _controller_rig(
        tmp_path
    )
    try:
        _parent, run_id = _terminal_subagent_run(runs_db, session.id)
        app.conversation_local_marks_service.set_mark(
            session.id, ConversationLocalMarksService.FLEET_UNSEEN
        )
        wake = controller.fleet_wake
        wake.on_fleet_drained(
            _drain(session.id, _survivor(run_id, session_id=session.id))
        )
        assert await _quiet(lambda: gateway.payloads), (
            "autowake_enabled=false must silence the immediate fire point"
        )
        assert wake.has_pending(session.id), "OFF still records the completion"
        assert app.conversation_local_marks_service.has_mark(
            session.id, ConversationLocalMarksService.FLEET_UNSEEN
        ), "OFF keeps the indicator working"

        # History projection remains available while dispatch is disabled.
        assert wake.seed_from_marks() == 1

        monkeypatch.setenv("TLDW_AGENTS_AUTOWAKE_ENABLED", "true")
        wake.retry_soon()
        assert await _settle(lambda: gateway.payloads), (
            "flipping the switch back on must deliver what OFF recorded"
        )
    finally:
        chacha.close()


# ---------------------------------------------------------------------------
# 6. The notice text.
# ---------------------------------------------------------------------------


def test_wake_honors_each_helpers_admitted_result_limit():
    from tldw_chatbook.Agents.agent_models import RunBudget

    rows = [
        {"result": "abcdef", "budget": {"max_subagent_result_chars": 3}},
        {"result": "x" * 5000, "budget": {"max_subagent_result_chars": 4300}},
    ]
    notice = compose_wake_notice(rows)
    assert "abc\n" in notice and "abcd" not in notice
    assert "x" * 4300 in notice and "x" * 4301 not in notice
    narrowed = compose_wake_notice(rows, budget=RunBudget(max_subagent_result_chars=2))
    assert "ab\n" in narrowed and "abc" not in narrowed
    unlimited = RunBudget(max_subagent_result_chars=0)
    assert compose_wake_notice(rows, budget=unlimited) == notice


def test_compose_wake_notice_labels_fences_and_truncates():
    long_result = "x" * 5000
    fencey_result = "before ```python\nprint(1)\n``` after"
    notice = compose_wake_notice(
        [
            {
                "id": "run-1",
                "status": "done",
                "result": long_result,
                "agent_definition": "researcher",
                "task": "dig",
            },
            {"id": "run-2", "status": "cancelled", "result": fencey_result},
            {"id": "run-3", "status": "error", "result": None},
        ]
    )
    assert notice.startswith(WAKE_NOTICE_HEADER)
    assert WAKE_NOTICE_DISCLAIMER in notice
    assert notice.endswith(WAKE_NOTICE_TRAILER)
    assert "not user input" in notice and "not approval" in notice
    assert "[run-1] researcher — done — task: dig" in notice
    # Per-child truncation at the same constant the in-turn collection
    # uses (max_subagent_result_chars = 4000).
    assert "x" * 4000 in notice
    assert "x" * 4001 not in notice
    assert "truncated" in notice
    # A result carrying its own fences cannot break out of its block.
    assert "````\nbefore ```python" in notice
    # A resultless failure is delivered honestly, not blank.
    assert "(no result recorded; the run ended 'error')" in notice
    assert compose_wake_notice([]) == ""


def test_compose_wake_notice_splits_the_total_budget_evenly():
    """Five over-cap results must be shortened FAIRLY to the 16000-char
    total (wait_agents' own discipline), not cut mid-notice downstream.
    Bodies are 5000 chars each -- over BOTH the per-child cap and the
    even share -- so the split provably engages (the first version of
    this test used 3000-char bodies under every cap and could not kill a
    truncation-removed mutant)."""
    rows = [
        {"id": f"run-{i}", "status": "done", "result": ("r%d " % i) * 1250}
        for i in range(5)
    ]
    notice = compose_wake_notice(rows)
    from tldw_chatbook.Agents.agent_models import RunBudget

    budget = RunBudget()
    assert len(notice) <= budget.max_tool_result_chars + 1500, (
        "the combined notice must respect the total result budget "
        "(small constant slack for the wrapper text)"
    )
    assert notice.count("truncated to share") == 5, (
        "every over-share child is shortened, none silently dropped"
    )
    for i in range(5):
        assert f"[run-{i}]" in notice, "every child still appears"


def test_a_failed_delivery_task_never_wedges_the_delivering_flag(monkeypatch):
    """Qodo audit minor batch: `_attempt` set `_delivering`/`_delivering_
    session` BEFORE `loop.create_task(...)`. If create_task raises (the
    loop closing between the `is_closed()` check and the call is the live
    shape), the flags stayed set forever: every later `_attempt` for the
    whole process early-returned at `self._delivering is not None`, so no
    wake could ever fire again. The flags must still be set before the
    UI hook and the task (the poll-beat race the comment there pins), so
    the fix is clear-on-failure, not set-after.
    """
    monkeypatch.setenv("TLDW_AGENTS_AUTOWAKE_ENABLED", "true")
    session = SimpleNamespace(id="s-1", persisted_conversation_id="conv-1")
    controller = SimpleNamespace(
        _disposed=False,
        max_parallel_runs=3,
        _live_busy_session_ids=lambda: [],
        store=SimpleNamespace(sessions=lambda: [session]),
        send_refusal_copy=lambda session_id: None,
    )
    wake = ConsoleFleetWakeCoordinator(controller)

    class _RaisingLoop:
        def __init__(self):
            self.calls = 0

        def is_closed(self):
            return False

        def create_task(self, coro, *, context=None):
            self.calls += 1
            coro.close()
            raise RuntimeError("Event loop is closed")

    raising = _RaisingLoop()
    wake._loop = raising
    with wake._registry_lock:
        wake._pending["conv-1"] = {"run-1": "done"}

    wake._attempt("conv-1")
    assert raising.calls == 1, (
        "harness precondition: the attempt never reached create_task"
    )
    assert not wake.delivering_conversation_ids(), (
        "a failed create_task left `_delivering` set forever -- every "
        "future wake in the process is silently refused"
    )
    assert not wake.delivering_session_ids()

    # The wake is deferred, not lost: a later attempt on a healthy loop
    # schedules the delivery.
    class _FakeTask:
        def add_done_callback(self, cb):
            return None

    class _RecordingLoop:
        def __init__(self):
            self.tasks: list = []

        def is_closed(self):
            return False

        def create_task(self, coro, *, context=None):
            self.tasks.append(coro)
            coro.close()
            return _FakeTask()

    healthy = _RecordingLoop()
    wake._loop = healthy
    wake._attempt("conv-1")
    assert healthy.tasks, (
        "the pending wake was lost after the failed attempt"
    )


@pytest.mark.asyncio
@private_profile_test
async def test_wake_keeps_its_claim_until_the_conversations_worker_exits(
    tmp_path, request
):
    """TASK-33666: the delivery's slot outlasts its turn while a worker runs."""
    from tldw_chatbook.Agents.execution_capacity import RuntimeCapacity, WorkOrigin

    rig = _controller_rig(tmp_path)
    chacha, _, db, _, session, _, bridge, controller = rig
    wake = controller.fleet_wake
    bridge.runtime_capacity = capacity = RuntimeCapacity()
    workers = []

    def turn_ends_before_its_worker(notice, **kwargs):
        if not workers:
            owner = capacity.begin_execution(
                origin=WorkOrigin.AUTOMATIC, conversation_id=session.id
            )
            workers.append(owner.reserve_model())
            owner.finish_root()
        raise RuntimeError("turn ended")

    wake.bind_runtime_submitter(turn_ends_before_its_worker)
    try:
        _, child = _terminal_subagent_run(db, session.id)
        wake.on_fleet_drained(_drain(session.id, _survivor(child)))
        assert await _settle(lambda: bool(workers))
        await asyncio.sleep(0.3)
        assert session.id in wake._automatic_primary_claims
        workers[0].finish()
        assert await _settle(lambda: session.id not in wake._automatic_primary_claims)
    finally:
        wake.dispose()
        db.close()
        chacha.close()


@pytest.mark.asyncio
@private_profile_test
async def test_a_draining_wake_lets_its_conversations_close_fence_release(
    tmp_path, request
):
    """TASK-33666: only the claim outlasts the turn, so a close still unfences."""
    from tldw_chatbook.Agents.execution_capacity import RuntimeCapacity, WorkOrigin

    rig = _controller_rig(tmp_path)
    chacha, _, db, _, session, _, bridge, controller = rig
    wake = controller.fleet_wake
    bridge.runtime_capacity = capacity = RuntimeCapacity()
    workers = []

    def turn_ends_before_its_worker(notice, **kwargs):
        if not workers:
            owner = capacity.begin_execution(
                origin=WorkOrigin.AUTOMATIC, conversation_id=session.id
            )
            workers.append(owner.reserve_model())
            owner.finish_root()
        raise RuntimeError("turn ended")

    wake.bind_runtime_submitter(turn_ends_before_its_worker)
    try:
        _, child = _terminal_subagent_run(db, session.id)
        wake.on_fleet_drained(_drain(session.id, _survivor(child)))
        assert await _settle(lambda: bool(workers))
        assert await _settle(
            lambda: session.id not in wake.delivering_conversation_ids()
        ), "a delivery whose turn ended still counts as delivering"
        assert session.id in wake._automatic_primary_claims
        wake.fence_conversation(session.id, generation=1)
        assert wake.release_conversation_fence(session.id, generation=1)
        await asyncio.sleep(0.2)
        assert session.id in wake._automatic_primary_claims
        workers[0].finish()
        assert await _settle(lambda: session.id not in wake._automatic_primary_claims)
    finally:
        wake.dispose()
        db.close()
        chacha.close()


@pytest.mark.asyncio
@private_profile_test
async def test_a_draining_wakes_claim_keeps_a_second_wake_turn_out_of_its_session(
    tmp_path, request
):
    """TASK-33666: once a draining wake has left delivery, only its claim keeps a
    second wake turn in the same session from starting beside the old worker.

    The submitter refuses before acceptance, so the wake's result stays
    pending and every retry is a second turn for the same session."""
    from tldw_chatbook.Agents.execution_capacity import RuntimeCapacity, WorkOrigin

    rig = _controller_rig(tmp_path)
    chacha, _, db, _, session, _, bridge, controller = rig
    wake = controller.fleet_wake
    bridge.runtime_capacity = capacity = RuntimeCapacity()
    workers, calls = [], []

    def turn_ends_before_its_worker(notice, **kwargs):
        calls.append(notice)
        if not workers:
            owner = capacity.begin_execution(
                origin=WorkOrigin.AUTOMATIC, conversation_id=session.id
            )
            workers.append(owner.reserve_model())
            owner.finish_root()
        raise RuntimeError("turn ended")

    wake.bind_runtime_submitter(turn_ends_before_its_worker)
    try:
        _, child = _terminal_subagent_run(db, session.id)
        wake.on_fleet_drained(_drain(session.id, _survivor(child)))
        assert await _settle(lambda: bool(workers))
        assert await _settle(
            lambda: session.id not in wake.delivering_conversation_ids()
        )
        first_claim = wake._automatic_primary_claims[session.id]
        for _ in range(6):  # retries of the pending wake, each a second turn
            wake._retry_after.clear()
            wake._coalesce_until.clear()
            wake.retry_soon()
            await asyncio.sleep(0.25)
        assert len(calls) == 1, "a second wake turn started beside the old worker"
        assert session.id not in wake.delivering_conversation_ids()
        assert wake._automatic_primary_claims[session.id] is first_claim
        workers[0].finish()
        # The worker gone, the claim is released and the next retry is admitted.
        assert await _settle(lambda: len(calls) >= 2)
    finally:
        wake.dispose()
        db.close()
        chacha.close()


@pytest.mark.asyncio
@private_profile_test
async def test_failed_runtime_admission_unwinds_delivery_and_keeps_pending(tmp_path, request):
    """A synchronous custody refusal refunds the unaccepted durable attempt."""
    rig = _controller_rig(tmp_path)
    chacha, _, db, _, session, _, _, controller = rig
    wake = controller.fleet_wake
    calls = []
    def refuse_runtime(notice, **kwargs):
        calls.append(kwargs)
        raise RuntimeError("runtime scheduler unavailable")
    wake.bind_runtime_submitter(refuse_runtime)
    try:
        _, child = _terminal_subagent_run(db, session.id)
        wake.on_fleet_drained(_drain(session.id, _survivor(child)))
        assert await _settle(lambda: bool(calls) and not wake.delivering_session_ids())
        assert isinstance(calls[0]["wake_authorization"], AgentWakeAuthorization)
        assert wake.has_pending(session.id)
        chain = db.get_run(child)["work_chain_id"]
        assert db.automatic_work.snapshot(chain).used["generation"] == 0
        assert wake.pause_reason(session.id) is None
    finally:
        wake.dispose()
        db.close()
        chacha.close()


async def _held_wake_rig(tmp_path, hold):
    rig = _controller_rig(tmp_path)
    chacha, _, db, _, session, _, bridge, controller = rig
    wake = controller.fleet_wake
    submitted = []

    def submitter(notice, **kwargs):
        submitted.append(notice)
        kwargs["on_terminal"](True)
        return "turn"

    wake.bind_runtime_submitter(submitter, hold)
    _, child = _terminal_subagent_run(db, session.id)
    wake.on_fleet_drained(_drain(session.id, _survivor(child)))
    return wake, submitted, (chacha, db)


@pytest.mark.asyncio
@private_profile_test
async def test_a_wake_waits_for_the_tools_check_hold_then_submits(tmp_path, request):
    """TASK-43755: the wake's submission waits on the runtime's check hold."""
    entered, release = asyncio.Event(), asyncio.Event()

    async def hold():
        entered.set()
        await release.wait()

    wake, submitted, (chacha, db) = await _held_wake_rig(tmp_path, hold)
    try:
        await asyncio.wait_for(entered.wait(), 30)
        await asyncio.sleep(0.2)
        assert submitted == [], "submitted while the check could still write"
        release.set()
        assert await _settle(lambda: bool(submitted), 30.0)
    finally:
        release.set()
        wake.dispose()
        db.close()
        chacha.close()


@pytest.mark.asyncio
@private_profile_test
async def test_a_wake_the_tools_check_outlasts_is_aborted_and_retried(tmp_path, request):
    from tldw_chatbook.Agents.automatic_work_budget import AutomaticWorkRefused

    async def hold():
        raise AutomaticWorkRefused("tools_check_pending")

    wake, submitted, (chacha, db) = await _held_wake_rig(tmp_path, hold)
    try:
        assert await _settle(lambda: bool(wake._retry_after), 30.0)
        assert submitted == []  # refused before any submission
        assert wake._pending, "the wake's pending input was lost"
    finally:
        wake.dispose()
        db.close()
        chacha.close()


@pytest.mark.asyncio
@private_profile_test
async def test_a_wake_cancelled_in_the_tools_check_hold_is_aborted_not_paused(
    tmp_path, request, monkeypatch
):
    """TASK-43755: nothing started during the hold, so no review pause."""
    from tldw_chatbook.DB import automatic_work

    tasks, entered = [], asyncio.Event()
    polls = []

    async def hold():
        tasks.append(asyncio.current_task())
        polls.append(1)
        entered.set()
        await asyncio.Event().wait()

    aborted = []
    real_abort = automatic_work.AutomaticWorkLedger.abort_wake

    def spy_abort(self, *a, **k):
        aborted.append(a)
        return real_abort(self, *a, **k)

    monkeypatch.setattr(automatic_work.AutomaticWorkLedger, "abort_wake", spy_abort)
    wake, submitted, (chacha, db) = await _held_wake_rig(tmp_path, hold)
    pauses = []
    real_pause = wake._pause

    async def spy_pause(*a, **k):
        pauses.append(a)
        return await real_pause(*a, **k)

    wake._pause = spy_pause
    try:
        await asyncio.wait_for(entered.wait(), 30)
        assert polls == [1]
        tasks[0].cancel()
        assert await _settle(lambda: bool(wake._retry_after), 30.0)
        assert aborted and submitted == []
        assert not [p for p in pauses if "interrupted_work" in p]
        assert wake._pending, "the wake's pending input was lost"
    finally:
        wake.dispose()
        db.close()
        chacha.close()
