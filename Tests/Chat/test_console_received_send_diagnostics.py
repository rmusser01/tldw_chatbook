"""Diagnostics follow a received Send after its UI scopes have returned."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from Tests.Chat import test_console_initial_hook_review as review
from Tests.Chat import test_console_received_intent_custody as intake
from tldw_chatbook.Chat import console_send_diagnostics as diagnostics
from tldw_chatbook.Chat.console_chat_models import ConsoleProviderSelection
from tldw_chatbook.Chat.console_hook_review import HookReviewResult
from tldw_chatbook.Chat.console_turn_context import ConsoleTurnConfigurationSnapshot

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]
intent_case = intake.intent_case
review_runtime = review.review_runtime
hook_file = review.hook_file


class _Events:
    def __init__(self):
        self.fields = []
        self.pending = asyncio.Event()

    def record_diagnostic(self, component, event, **fields):
        if event == "console_send_stage":
            self.fields.append(fields)
            if fields["status"] == "pending":
                self.pending.set()

    @property
    def stages(self):
        return [(e["phase"], e["status"]) for e in self.fields]

    async def receive(self, case):
        runtime = case[0]
        async with diagnostics.send_diagnostic_scope("ui_action", self) as attempt:
            turn = runtime.accept_received_intent(intake._intent(case))
            self.timer = attempt.preparation_timer
            attempt.outcome = "preparing"
            return runtime._turn_custody[turn]


@pytest.mark.parametrize("cancel", [True, False])
async def test_received_early_exit_is_terminal_even_before_first_step(
    intent_case, cancel
):
    runtime, store, session, _ = intent_case
    log = _Events()
    record = await log.receive(intent_case)
    task = record.task
    if cancel:
        task.cancel()
    else:
        store.set_session_draft(session.id, "PRIVATE-DRAFT-31977")
    (result,) = await asyncio.gather(task, return_exceptions=True)
    assert isinstance(result, asyncio.CancelledError if cancel else RuntimeError)
    assert not runtime.has_custodied_turns(session.id)
    assert log.timer.cancelled()
    assert log.stages[-1] == ("preparation", "cancelled" if cancel else "refused")
    assert len({entry["attempt_id"] for entry in log.fields}) == 1
    assert "PRIVATE-DRAFT-31977" not in repr(log.fields)


async def test_real_review_cancellation_no_longer_leaves_a_waiting_send(review_runtime):
    state = review_runtime
    state.store.set_session_draft(state.session.id, "PRIVATE-DRAFT-31977")
    configuration = ConsoleTurnConfigurationSnapshot.capture(
        session_id=state.session.id,
        provider_selection=ConsoleProviderSelection(
            provider="llama_cpp", explicit_model="test-model"
        ),
    )
    case = (
        state.runtime,
        state.store,
        state.session,
        SimpleNamespace(configuration=configuration),
    )
    log = _Events()
    record = await log.receive(case)
    task = record.task
    generation = record.received_claim.generation
    assert await review._until(
        lambda: record.turn_id in state.host.registries.get("hook_review", {}), 5
    )
    _, _, projection = review._present(state, record.turn_id, generation)
    assert log.timer.cancelled()
    at_review = log.stages
    assert state.runtime.resolve_initial_hook_review(
        record.turn_id,
        generation,
        HookReviewResult("cancel"),
        presentation_token=projection.presentation_token,
    )
    with pytest.raises(RuntimeError, match="Send cancelled"):
        await task
    assert at_review[-1] == ("preparation", "awaiting_review")
    assert log.stages[len(at_review) :] == [("preparation", "cancelled")]
    assert len({entry["attempt_id"] for entry in log.fields}) == 1
    assert state.store.session_draft(state.session.id) == "PRIVATE-DRAFT-31977"
    assert "PRIVATE-DRAFT-31977" not in repr(log.fields)


@pytest.mark.parametrize("finish", ["cancel", "submit", "failure"])
async def test_slow_preparation_has_one_bounded_update_and_stops_at_handoff(
    intent_case, monkeypatch, finish
):
    from tldw_chatbook.Chat import console_received_dispatch

    log = _Events()
    entered = asyncio.Event()
    release = asyncio.Event()
    submitted = asyncio.Event()
    complete = asyncio.Event()

    async def prepare(runtime, record, source):
        entered.set()
        await release.wait()
        if finish == "failure":
            raise OSError("PRIVATE-DRAFT-31977")
        async with diagnostics.send_diagnostic_scope("controller_submit"):
            submitted.set()
            await complete.wait()
        return SimpleNamespace(accepted=True)

    monkeypatch.setattr(
        console_received_dispatch, "_run_received_intent_bound", prepare
    )
    if finish != "submit":
        monkeypatch.setattr(diagnostics, "_PREPARATION_PENDING_SECONDS", 0.05)
    task = (await log.receive(intent_case)).task
    try:
        await asyncio.wait_for(entered.wait(), 3)
        if finish == "submit":
            release.set()
            await asyncio.wait_for(submitted.wait(), 3)
            assert log.timer.cancelled()
            assert log.stages[-1] == ("controller_submit", "entered")
            complete.set()
            assert (await task).accepted
            assert log.stages[-1] == ("controller_submit", "completed")
        else:
            await asyncio.wait_for(log.pending.wait(), 3)
            pending = log.fields[-1]
            assert pending["phase"] == "preparation"
            assert pending["duration_ms"] >= 10
            if finish == "failure":
                release.set()
                with pytest.raises(OSError):
                    await task
                assert log.stages[-1] == ("preparation", "failed")
                assert log.fields[-1]["error_category"] == "storage"
            else:
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
                assert log.stages[-1] == ("preparation", "cancelled")
        assert log.timer.cancelled()
        assert not any(status == "awaiting_review" for _, status in log.stages)
        assert log.stages.count(("preparation", "pending")) == int(finish != "submit")
        assert len({entry["attempt_id"] for entry in log.fields}) == 1
        assert "PRIVATE-DRAFT-31977" not in repr(log.fields)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
