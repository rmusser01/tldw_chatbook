"""TASK-33620.1.1: during an emergency stop no automatic turn reaches a model.

Owner ruling, 2026-11-25: "during a stop no automatic origin starts a model
call: queued sends stay queued, wake turns wait, goal and workflow runs pause
with the stop reason and resume after Clear."

Each origin is checked twice: with the stop active when the origin's own
check runs, and with the stop landing after that check, where only the
controller's pre-provider re-read is left to refuse the turn. Clearing goes
through ``console_automatic_submission.resume_after_emergency_stop``, the step
the Console's held-to-clear transition runs.

The stop is the per-test file from Tests/conftest.py's redirect.
"""

from __future__ import annotations

import asyncio

import pytest

from Tests.Chat.test_console_prompt_queue_coordinator import (
    SequencedGateway,
    _arm_controller,
    _queue,
)
from Tests.Chat.test_goal_conversation_provisioning import stores as _stores_fixture
from tldw_chatbook import emergency_stop
from tldw_chatbook.Chat.console_chat_models import (
    ConsoleMessageRole,
    ConsoleRunState,
    ConsoleRunStatus,
    ConsoleSubmissionOrigin,
)
from tldw_chatbook.Chat.console_prompt_queue import PromptQueueMode

pytestmark = [
    pytest.mark.bootstrap_profile,
    pytest.mark.usefixtures("shut_down_console_controllers"),
]

stores = _stores_fixture

HELD = "Emergency stop is active"


def _set_stop(reason: str = "automatic turns held") -> None:
    emergency_stop.set_emergency_stop(
        emergency_stop.default_emergency_stop_path(), reason=reason
    )


def _clear_stop() -> None:
    emergency_stop.clear_emergency_stop(emergency_stop.default_emergency_stop_path())


async def resume_after_emergency_stop(controller) -> None:
    """The step the Console's held-to-clear transition runs."""
    from tldw_chatbook.Chat import console_automatic_submission

    await console_automatic_submission.resume_after_emergency_stop(controller)


def _user_texts(store, session_id, status="complete"):
    return [
        row.content
        for row in store.messages_for_session(session_id)
        if row.role is ConsoleMessageRole.USER and row.status == status
    ]


def _release_all(gateway) -> None:
    for event in gateway.release:
        event.set()


# --- QUEUED: entries stay queued, then drain after Clear ----------------------


class _StopOnSecondResolve(SequencedGateway):
    """The stop lands while the queued turn validates: after the drain's check."""

    def __init__(self) -> None:
        super().__init__()
        self.resolves = 0

    async def resolve_for_send(self, selection):
        self.resolves += 1
        if self.resolves == 2:
            _set_stop("landed after the queue's check")
        return await super().resolve_for_send(selection)


@pytest.mark.parametrize(
    ("when", "second"),
    [
        ("before_the_drain", "two"),
        ("after_the_drain_check", "two"),
        # A /-prefixed draft has no preparation, so only its echo's own
        # cleanup removes it (TASK-33620.1.21).
        ("after_the_drain_check", "/not-a-command two"),
    ],
)
async def test_queued_prompts_stay_queued_during_a_stop_and_drain_after_clear(
    when, second
):
    gateway = (
        SequencedGateway() if when == "before_the_drain" else _StopOnSecondResolve()
    )
    controller, store, session_id = _arm_controller(gateway)
    chain = asyncio.create_task(
        controller.run_prompt_chain("one", session_id=session_id)
    )
    try:
        await asyncio.wait_for(gateway.started[0].wait(), 5)
        await _queue(controller, session_id, second)
        await _queue(controller, session_id, "three")
        if when == "before_the_drain":
            _set_stop()
        gateway.release[0].set()
        await asyncio.wait_for(chain, 5)

        assert gateway.user_turns == ["one"], "a queued prompt reached the provider"
        snapshot = controller.prompt_queue_registry.snapshot(session_id)
        assert snapshot.waiting_count == 2 and snapshot.claimed_count == 0
        assert snapshot.mode is PromptQueueMode.PAUSED
        assert snapshot.pause_reason.value == "emergency_stop"
        assert _user_texts(store, session_id) == ["one"]

        assert _user_texts(store, session_id, "failed") == [], (
            "the refused echo stayed behind as a failed row"
        )

        # TASK-33620.1.21: the refused turn's own echo cleanup does not leave
        # the queue asking for a context review after Clear.
        _clear_stop()
        resumed = asyncio.create_task(resume_after_emergency_stop(controller))
        await asyncio.wait_for(gateway.started[1].wait(), 5)
        gateway.release[1].set()
        await asyncio.wait_for(gateway.started[2].wait(), 5)
        gateway.release[2].set()
        await asyncio.wait_for(resumed, 5)

        assert gateway.user_turns == ["one", second, "three"]
        assert controller.prompt_queue_registry.snapshot(session_id).total_count == 0
        assert _user_texts(store, session_id) == ["one", second, "three"]
        assert _user_texts(store, session_id, "failed") == []
    finally:
        _release_all(gateway)
        await asyncio.gather(chain, return_exceptions=True)


@pytest.mark.parametrize("when", ["after_the_refusal", "during_the_refusal"])
async def test_an_edit_while_the_queue_is_held_still_asks_for_review_after_clear(
    monkeypatch, when
):
    """Only the refused turn's own echo cleanup is adopted: a real change to the
    conversation while the queue is held -- also one that lands while the queue
    reads the stop after the refusal -- still pauses it for review."""
    gateway = _StopOnSecondResolve()
    controller, store, session_id = _arm_controller(gateway)
    if when == "during_the_refusal":
        coordinator = controller.prompt_queue_coordinator
        reads = []
        holds = coordinator._emergency_stop_holds

        async def edit_on_the_post_refusal_read():
            reads.append(1)
            if len(reads) == 2:  # the read after the controller refused "two"
                store._bump_conversation_context_epoch(session_id)
            return await holds()

        monkeypatch.setattr(
            coordinator, "_emergency_stop_holds", edit_on_the_post_refusal_read
        )
    chain = asyncio.create_task(
        controller.run_prompt_chain("one", session_id=session_id)
    )
    try:
        await asyncio.wait_for(gateway.started[0].wait(), 5)
        await _queue(controller, session_id, "two")
        gateway.release[0].set()
        await asyncio.wait_for(chain, 5)
        assert gateway.user_turns == ["one"]

        if when == "after_the_refusal":
            store._bump_conversation_context_epoch(session_id)  # the user's edit
        _clear_stop()
        await asyncio.wait_for(resume_after_emergency_stop(controller), 5)

        snapshot = controller.prompt_queue_registry.snapshot(session_id)
        assert gateway.user_turns == ["one"]
        assert snapshot.waiting_count == 1
        assert snapshot.pause_reason.value == "context_changed"
    finally:
        _release_all(gateway)
        await asyncio.gather(chain, return_exceptions=True)


async def test_a_clear_during_the_post_refusal_read_still_drains_by_itself(
    monkeypatch,
):
    """The controller's refusal proves the stop refused the turn. A Clear that
    lands while the queue reads the stop after that refusal must not turn it
    into an ordinary refusal needing a manual Resume and review."""
    gateway = _StopOnSecondResolve()
    controller, store, session_id = _arm_controller(gateway)
    coordinator = controller.prompt_queue_coordinator
    reads: list[int] = []
    holds = coordinator._emergency_stop_holds

    async def clear_during_the_post_refusal_read():
        reads.append(1)
        if len(reads) == 2:  # the read after the controller refused "two"
            _clear_stop()
        return await holds()

    monkeypatch.setattr(
        coordinator, "_emergency_stop_holds", clear_during_the_post_refusal_read
    )
    chain = asyncio.create_task(
        controller.run_prompt_chain("one", session_id=session_id)
    )
    try:
        await asyncio.wait_for(gateway.started[0].wait(), 5)
        await _queue(controller, session_id, "two")
        gateway.release[0].set()

        await asyncio.wait_for(gateway.started[1].wait(), 5)
        gateway.release[1].set()
        for _ in range(500):
            if controller.prompt_queue_registry.snapshot(session_id).total_count == 0:
                break
            await asyncio.sleep(0.01)

        assert gateway.user_turns == ["one", "two"]
        assert _user_texts(store, session_id) == ["one", "two"]
        assert _user_texts(store, session_id, "failed") == []
    finally:
        _release_all(gateway)
        await asyncio.gather(chain, return_exceptions=True)


async def test_a_rollback_acknowledged_for_one_claim_does_not_carry_to_the_next(
    monkeypatch,
):
    """A held echo's rollback belongs to the one claim it was acknowledged for.

    The only way one drain reaches a later claim after a refused one is a
    refused machine follow-up, which the drain retires and moves past
    (``continue``); the next entry's ordinary refusal must not read as the
    stop's. (A resume starts a new chain, so nothing else carries over.)"""
    from tldw_chatbook.Chat.console_chat_controller import ConsoleSubmitResult

    gateway = SequencedGateway()
    controller, _store, session_id = _arm_controller(gateway)
    coordinator = controller.prompt_queue_coordinator
    attempts: list[str] = []

    async def submit(prompt, *, session_id, entry_id, authorization):
        attempts.append(entry_id)
        if len(attempts) == 1:
            # The first entry stands in for a machine follow-up refused by the
            # stop after its claim: its echo rollback is acknowledged.
            coordinator._machine_entries[entry_id] = (None,) * 7
            before = coordinator.registry.snapshot(session_id).expected_context_epoch
            coordinator.acknowledge_held_rollback(session_id, entry_id, before, before)
        return ConsoleSubmitResult(False, False, "Provider is not ready.")

    monkeypatch.setattr(coordinator, "_submit_queued", submit)
    chain = asyncio.create_task(
        controller.run_prompt_chain("one", session_id=session_id)
    )
    try:
        await asyncio.wait_for(gateway.started[0].wait(), 5)
        await _queue(controller, session_id, "two")
        await _queue(controller, session_id, "three")
        gateway.release[0].set()
        await asyncio.wait_for(chain, 5)

        assert len(attempts) == 2, attempts
        snapshot = controller.prompt_queue_registry.snapshot(session_id)
        assert snapshot.waiting_count == 1
        assert snapshot.pause_reason.value == "dispatch_refused", (
            "a stale rollback made an ordinary refusal read as the stop's"
        )
    finally:
        _release_all(gateway)
        await asyncio.gather(chain, return_exceptions=True)


def test_a_held_queued_echo_stays_while_a_commit_owns_its_preparation(monkeypatch):
    """``_abandon_preparation`` declines while a durable commit owns the
    preparation (``cancel_preparation`` returns None). Then the echo belongs to
    that commit: it is not removed, and the queue gets no rollback to adopt
    (the console_native_commit precedent)."""
    from types import SimpleNamespace

    controller, store, session_id = _arm_controller(SequencedGateway())
    echo = store.append_message(
        session_id, role=ConsoleMessageRole.USER, content="two", persist=False
    )
    preparation = SimpleNamespace(
        preparation_id="prep-1", transient_user_message_id=echo.id
    )
    monkeypatch.setattr(controller, "_abandon_preparation", lambda _id: None)
    monkeypatch.setattr(controller, "_preparation_by_id", lambda _id: preparation)
    acknowledged: list[tuple] = []
    monkeypatch.setattr(
        controller.prompt_queue_coordinator,
        "acknowledge_held_rollback",
        lambda *args: acknowledged.append(args),
    )

    controller._release_queued_echo_held_by_stop(
        session_id, echo, preparation, "entry-1", "Chat 1", None
    )

    assert store.get_message(echo.id).content == "two", (
        "the committing echo was removed"
    )
    assert acknowledged == []


async def test_resuming_a_queue_while_the_stop_still_holds_pauses_it_again():
    gateway = SequencedGateway()
    controller, _store, session_id = _arm_controller(gateway)
    chain = asyncio.create_task(
        controller.run_prompt_chain("one", session_id=session_id)
    )
    try:
        await asyncio.wait_for(gateway.started[0].wait(), 5)
        await _queue(controller, session_id, "two")
        _set_stop()
        gateway.release[0].set()
        await asyncio.wait_for(chain, 5)

        # Not cleared: the stop still holds.
        await asyncio.wait_for(resume_after_emergency_stop(controller), 5)
        await asyncio.wait_for(
            controller.prompt_queue_coordinator.resume_and_drain(session_id), 5
        )

        assert gateway.user_turns == ["one"]
        snapshot = controller.prompt_queue_registry.snapshot(session_id)
        assert snapshot.waiting_count == 1
        assert snapshot.pause_reason.value == "emergency_stop"
    finally:
        _release_all(gateway)
        await asyncio.gather(chain, return_exceptions=True)


# --- Buddy and mobile sends (manual sends through submit_draft) --------------


@pytest.mark.parametrize(
    "kwargs",
    [{"preserve_composer": True}, {"origin": ConsoleSubmissionOrigin.MANUAL}],
    ids=["buddy", "mobile"],
)
async def test_a_buddy_or_mobile_send_is_refused_during_a_stop(kwargs):
    gateway = SequencedGateway()
    controller, store, session_id = _arm_controller(gateway)
    _set_stop()

    result = await asyncio.wait_for(
        controller.submit_draft("hello", session_id=session_id, **kwargs), 5
    )

    assert result.accepted is False and result.visible_copy.startswith(HELD)
    assert gateway.user_turns == []
    assert _user_texts(store, session_id) == []


# --- A cancel before acceptance: who owns the run state ----------------------


@pytest.mark.parametrize(
    ("origin", "writes"),
    [
        (ConsoleSubmissionOrigin.MANUAL, True),
        (ConsoleSubmissionOrigin.QUEUED, True),
        (ConsoleSubmissionOrigin.AGENT_CHAT_START, True),
        (ConsoleSubmissionOrigin.AGENT_WAKE, False),
        (ConsoleSubmissionOrigin.GOAL_ITERATION, False),
    ],
)
def test_a_cancelled_send_writes_its_run_state_unless_its_handler_owns_it(
    origin, writes
):
    """A wake's or goal iteration's run state is written by ``submit_draft``'s
    own handler ("Automatic follow-up paused. Results are saved."), and only
    while the run is still active: writing STOPPED first hid that copy."""
    controller, _store, session_id = _arm_controller(SequencedGateway())
    validating = ConsoleRunState(ConsoleRunStatus.VALIDATING, "Validating provider.")
    controller._set_run_state(validating, session_id=session_id)

    controller._release_send_cancelled_before_acceptance(session_id, None, None, origin)

    state = controller.run_state_for(session_id)
    if writes:
        assert state.status is ConsoleRunStatus.STOPPED
        assert state.visible_copy == "Send cancelled before acceptance."
    else:
        assert state == validating


# --- GOAL_ITERATION: the goal pauses, consuming nothing ----------------------


def _goal_provider(calls_seen):
    from Tests.Chat.test_console_goal_scheduling import progress

    def provider(**kwargs):
        calls_seen.append(1)
        return progress(len(calls_seen))

    return provider


def _goal_attempts(runs, goal_id):
    with runs.connection() as conn:
        return conn.execute(
            "SELECT COUNT(*) FROM goal_iterations WHERE goal_id=?", (goal_id,)
        ).fetchone()[0]


@pytest.mark.parametrize("when", ["before_the_goal_check", "after_the_goal_check"])
async def test_a_goal_iteration_due_during_a_stop_pauses_its_goal(
    stores, monkeypatch, when
):
    from Tests.Chat.test_console_goal_dispatch import build_goal_rig

    runs = stores[0]
    seen: list[int] = []
    goal, _, _, _controller, co, gateway, calls = build_goal_rig(
        stores, monkeypatch, _goal_provider(seen)
    )
    try:
        before = co.service.get(goal.id)
        if when == "before_the_goal_check":
            _set_stop()
        else:
            prepare = co.ledger.prepare_goal_iteration

            def prepare_then_stop(*args, **kwargs):
                attempt = prepare(*args, **kwargs)
                _set_stop("landed after the goal's check")
                return attempt

            monkeypatch.setattr(co.ledger, "prepare_goal_iteration", prepare_then_stop)

        saved = await co.start(goal.id)

        assert calls == [], "a goal iteration reached the provider during the stop"
        assert saved.status == "paused"
        assert saved.pause_reason == "iteration_emergency_stop"
        assert saved.iteration_count == before.iteration_count
        assert saved.accounting.used == before.accounting.used, (
            "an iteration was charged"
        )
        if when == "before_the_goal_check":
            assert _goal_attempts(runs, goal.id) == 0, "an attempt was prepared"

        # After Clear the goal resumes the way a paused goal resumes.
        _clear_stop()
        if when == "after_the_goal_check":
            monkeypatch.setattr(co.ledger, "prepare_goal_iteration", prepare)
        resumed = co.service.resume(goal.id, expected_revision=saved.revision)
        assert resumed.status != "paused"
        after = await co.start(goal.id)
        assert len(calls) >= 1, "the resumed goal never ran"
        assert after.iteration_count >= before.iteration_count + 1
    finally:
        await gateway.aclose()


async def test_a_goal_iteration_cancelled_before_acceptance_keeps_its_own_copy(
    stores, monkeypatch
):
    """The automatic handler's "Automatic follow-up paused" copy still shows."""
    from Tests.Chat.test_console_goal_dispatch import build_goal_rig

    seen: list[int] = []
    goal, _, _, controller, co, gateway, _calls = build_goal_rig(
        stores, monkeypatch, _goal_provider(seen)
    )
    copies: list[str] = []
    original = controller._set_run_state

    def record(state, **kwargs):
        copies.append(state.visible_copy)
        return original(state, **kwargs)

    async def cancelled(*_args, **_kwargs):
        raise asyncio.CancelledError

    monkeypatch.setattr(controller, "_set_run_state", record)
    monkeypatch.setattr(controller, "_submission_hook_input", cancelled)
    try:
        await co.dispatch_once(goal.id)
    except asyncio.CancelledError:
        pass
    finally:
        await gateway.aclose()

    assert "Send cancelled before acceptance." not in copies
    assert "Automatic follow-up paused. Results are saved." in copies


# --- Fail-safe: a stop that cannot be read holds automatic work too ----------


@pytest.mark.emergency_stop_unavailable
async def test_a_stop_that_cannot_be_located_holds_automatic_work(monkeypatch):
    """Unreadable holds; a stop whose state cannot be read at all says so."""
    from tldw_chatbook.Chat.console_automatic_submission import (
        EmergencyStopHeld,
        refuse_during_emergency_stop,
    )

    def refuse():
        raise PermissionError("data dir refused")

    gateway = SequencedGateway()
    controller, _store, session_id = _arm_controller(gateway)
    chain = asyncio.create_task(
        controller.run_prompt_chain("one", session_id=session_id)
    )
    try:
        await asyncio.wait_for(gateway.started[0].wait(), 5)
        await _queue(controller, session_id, "two")
        monkeypatch.setattr(emergency_stop, "default_emergency_stop_path", refuse)
        gateway.release[0].set()
        await asyncio.wait_for(chain, 5)

        assert gateway.user_turns == ["one"]
        snapshot = controller.prompt_queue_registry.snapshot(session_id)
        assert snapshot.waiting_count == 1
        assert snapshot.pause_reason.value == "emergency_stop"
        with pytest.raises(EmergencyStopHeld) as held:
            await refuse_during_emergency_stop()
        assert held.value.copy == emergency_stop.STATE_UNAVAILABLE_COPY
    finally:
        _release_all(gateway)
        await asyncio.gather(chain, return_exceptions=True)


async def test_a_corrupt_stop_file_pauses_a_goal(stores, monkeypatch):
    from Tests.Chat.test_console_goal_dispatch import build_goal_rig

    seen: list[int] = []
    goal, _, _, _controller, co, gateway, calls = build_goal_rig(
        stores, monkeypatch, _goal_provider(seen)
    )
    try:
        path = emergency_stop.default_emergency_stop_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{ not json", encoding="utf-8")

        saved = await co.start(goal.id)

        assert calls == []
        assert saved.status == "paused"
        assert saved.pause_reason == "iteration_emergency_stop"
    finally:
        await gateway.aclose()


# --- Compaction: a model call; background folds skip, manual ones are refused -


def _record_compaction(controller, monkeypatch) -> list[bool]:
    passes: list[bool] = []

    async def compact(session_id, *, micro=False):
        passes.append(micro)
        return True, "Compacted."

    monkeypatch.setattr(
        controller._compaction_preflight, "compact_context_now", compact
    )
    return passes


@pytest.mark.parametrize("micro", [True, False], ids=["background", "manual"])
async def test_no_compaction_model_call_runs_during_a_stop(monkeypatch, micro):
    """Background micro-compaction is automatic (skipped); a manual /compact or
    Compact now is a user-started model call, refused like a send."""
    controller, _store, session_id = _arm_controller(SequencedGateway())
    passes = _record_compaction(controller, monkeypatch)
    _set_stop("compaction held")

    compacted, copy = await controller.compact_context_now(session_id, micro=micro)

    assert passes == [], "a compaction pass ran during the stop"
    assert compacted is False and copy.startswith(HELD) and "(compaction held)" in copy

    _clear_stop()
    assert await controller.compact_context_now(session_id, micro=micro) == (
        True,
        "Compacted.",
    )
    assert passes == [micro]


async def test_the_post_turn_micro_compaction_is_skipped_during_a_stop(monkeypatch):
    controller, _store, session_id = _arm_controller(SequencedGateway())
    passes = _record_compaction(controller, monkeypatch)
    monkeypatch.setattr(controller, "_micro_compaction_cadence", 1)
    _set_stop("compaction held")

    controller._maybe_schedule_micro_compaction(session_id)
    task = controller._micro_compaction_tasks.get(session_id)
    assert task is not None
    await asyncio.wait_for(task, 5)

    assert passes == []
