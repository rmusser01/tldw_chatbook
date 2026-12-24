"""Native seeds belong to accepted submissions and exact runtime attempts."""

from __future__ import annotations

import asyncio
from dataclasses import replace

import pytest

from Tests.Chat.test_console_prompt_queue_coordinator import (
    SequencedGateway,
    _queue,
)
from Tests.Chat.test_console_prompt_queue_coordinator import (
    _arm_controller as _base_arm_controller,
)
from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
from tldw_chatbook.Chat.reasoning_prefill import PrefillCapability, PrefillValue


pytestmark = pytest.mark.bootstrap_profile


def _arm_controller(gateway):
    controller, store, session_id = _base_arm_controller(gateway)
    controller._agent_runtime_enabled = False
    controller.model = "test-model"
    controller.base_url = "http://127.0.0.1:9099"
    return controller, store, session_id


def supported(target):
    return PrefillCapability(
        target=target,
        status="supported",
        reason_code="qualified",
        wire_format="deepseek_prefix",
        echo="suffix",
        supports_tools=False,
        supports_response_prefill=False,
        evidence_ref="test-fixture",
    )


class SeedGateway(SequencedGateway):
    resolve_reasoning_prefill = staticmethod(supported)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.seeds = []

    async def stream_chat(self, resolution, messages, **kwargs):
        self.seeds.append(kwargs.get("reasoning_prefill"))
        async for item in super().stream_chat(resolution, messages, **kwargs):
            yield item


def arm_queue(controller, session_id):
    registry = controller.prompt_queue_registry
    result = registry.begin_chain(session_id, context_epoch=0, expected_revision=0)
    assert result.applied


@pytest.mark.asyncio
async def test_queue_acceptance_reserves_only_one_next_seed():
    controller, store, session_id = _arm_controller(SeedGateway())
    arm_queue(controller, session_id)
    state = store.reasoning_prefill_state(session_id)
    state.set_pinned(PrefillValue(text="Pin"))
    state.set_next(PrefillValue(text="Once"))
    first = await _queue(controller, session_id, "First")
    second = await _queue(controller, session_id, "Second")
    assert state.snapshot(first).value.text == "Once"
    assert state.snapshot(second).value.text == "Pin"
    entries = controller.prompt_queue_registry._states[session_id].waiting
    assert [entry.custody_request.turn_id for entry in entries] == [first, second]
    assert [entry.custody_request.reasoning_prefill for entry in entries] == [
        state.snapshot(first),
        state.snapshot(second),
    ]


@pytest.mark.asyncio
async def test_clear_waiting_keeps_starting_claim_and_its_exact_next_seed():
    controller, store, session_id = _arm_controller(SeedGateway())
    arm_queue(controller, session_id)
    state = store.reasoning_prefill_state(session_id)
    state.set_next(PrefillValue(text="Once"))
    state.set_pinned(PrefillValue(text="Pin"))
    first = await _queue(controller, session_id, "Starting")
    waiting = await _queue(controller, session_id, "Waiting")
    registry = controller.prompt_queue_registry
    claim = registry.claim_next(
        session_id, expected_revision=registry.snapshot(session_id).revision
    )
    assert claim.applied
    cleared = controller.clear_queued_prompts(
        session_id, expected_revision=claim.snapshot.revision
    )
    assert cleared.applied and cleared.snapshot.claimed_count == 1
    assert state.snapshot(waiting) is None
    assert state.snapshot(first) == claim.claim.prompt.custody_request.reasoning_prefill
    assert state.inspect()["next_leased"]
    assert state.begin_attempt(first, "dispatch")


@pytest.mark.asyncio
async def test_failed_queue_insertion_releases_exact_next_revision():
    controller, store, session_id = _arm_controller(SeedGateway())
    arm_queue(controller, session_id)
    state = store.reasoning_prefill_state(session_id)
    state.set_next(PrefillValue(text="Once"))
    refused = await controller.queue_prompt(session_id, text="No", expected_revision=0)
    assert not refused.applied
    assert state.inspect()["reservation_count"] == 0
    owner = await _queue(controller, session_id, "Yes")
    assert state.snapshot(owner).value.text == "Once"


@pytest.mark.asyncio
async def test_queue_removal_releases_owned_seed():
    controller, store, session_id = _arm_controller(SeedGateway())
    arm_queue(controller, session_id)
    state = store.reasoning_prefill_state(session_id)
    state.set_next(PrefillValue(text="Once"))
    owner = await _queue(controller, session_id, "First")
    assert state.snapshot(owner).value.text == "Once"
    result = controller.remove_queued_prompt(
        session_id,
        entry_id=owner,
        expected_revision=controller.prompt_queue_registry.snapshot(
            session_id
        ).revision,
    )
    assert result.applied
    assert state.inspect()["reservation_count"] == 0
    assert state.next_value.text == "Once"


@pytest.mark.asyncio
async def test_unqualified_seed_refuses_before_transcript_or_provider():
    gateway = SeedGateway()
    gateway.resolve_reasoning_prefill = lambda target: replace(
        supported(target), status="unverified"
    )
    controller, store, session_id = _arm_controller(gateway)
    state = store.reasoning_prefill_state(session_id)
    state.set_next(PrefillValue(text="Once"))
    result = await asyncio.wait_for(
        controller.submit_draft("Hello", session_id=session_id), 5
    )
    assert not result.accepted
    assert store.messages_for_session(session_id) == []
    assert gateway.user_turns == []
    assert state.inspect()["reservation_count"] == 0
    assert state.next_value.text == "Once"


@pytest.mark.asyncio
async def test_runtime_completion_consumes_only_captured_revision():
    gateway = SeedGateway()
    controller, store, session_id = _arm_controller(gateway)
    state = store.reasoning_prefill_state(session_id)
    state.set_next(PrefillValue(text="Once"))
    task = asyncio.create_task(controller.submit_draft("Hello", session_id=session_id))
    try:
        await asyncio.wait_for(gateway.started[0].wait(), 5)
        assert gateway.seeds[0].value.text == "Once"
        state.set_next(PrefillValue(text="Later"))
        gateway.release[0].set()
        result = await asyncio.wait_for(task, 5)
        assert result.accepted
        assert state.next_value.text == "Later"
        assert state.inspect()["reservation_count"] == 0
    finally:
        gateway.release[0].set()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_failure_retry_keeps_snapshot_after_rearming():
    gateway = SeedGateway(fail_call=0)
    controller, store, session_id = _arm_controller(gateway)
    state = store.reasoning_prefill_state(session_id)
    state.set_next(PrefillValue(text="Once"))
    gateway.release[0].set()
    result = await controller.submit_draft("Hello", session_id=session_id)
    assert gateway.seeds, result
    assert state.inspect()["failed_count"] == 1
    failed = next(
        message
        for message in store.messages_for_session(session_id)
        if message.role is ConsoleMessageRole.ASSISTANT
    )
    first = gateway.seeds[0]
    state.set_next(PrefillValue(text="Later"))
    gateway.release[1].set()
    await controller.retry_message(failed.id)
    assert gateway.seeds[1] == first
    assert state.next_value.text == "Later"
    assert state.inspect()["reservation_count"] == 0


def test_target_builder_keeps_route_and_redacts_invalid_destination():
    from tldw_chatbook.Chat.reasoning_prefill import PrefillValidationError
    from tldw_chatbook.LLM_Calls.reasoning_prefill import build_prefill_target

    args = {
        "provider": "DeepSeek",
        "api_mode": "chat_completions",
        "model": "deepseek-reasoner",
        "server_version": None,
        "template_sha256": None,
        "served_model_sha256": None,
        "thinking_enabled": None,
        "tools_enabled": False,
        "response_prefill": False,
    }
    beta = build_prefill_target(
        request_url="https://api.deepseek.com/beta/chat/completions", **args
    )
    normal = build_prefill_target(
        request_url="https://api.deepseek.com/chat/completions", **args
    )
    assert beta.endpoint_key != normal.endpoint_key
    assert "api.deepseek.com" not in repr(beta)
    with pytest.raises(PrefillValidationError, match="target is invalid") as caught:
        build_prefill_target(
            request_url="https://private:secret@example.com/chat/completions", **args
        )
    assert "secret" not in str(caught.value)


@pytest.mark.asyncio
async def test_runtime_custody_canceled_during_readiness_releases_seed():
    from types import SimpleNamespace

    from tldw_chatbook.Chat.console_runtime import ConsoleRuntime
    from tldw_chatbook.Chat.console_turn_context import ConsoleTurnCustodyRequest

    class ReadinessGateway(SeedGateway):
        async def resolve_for_send(self, selection):
            self.started[0].set()
            await self.release[0].wait()
            return await super().resolve_for_send(selection)

    gateway = ReadinessGateway()
    controller, store, session_id = _arm_controller(gateway)
    runtime = ConsoleRuntime(SimpleNamespace())
    runtime.set_chat_store(store)
    runtime.set_chat_controller(controller)
    state = store.reasoning_prefill_state(session_id)
    state.set_next(PrefillValue(text="Once"))
    request = ConsoleTurnCustodyRequest(
        turn_id="runtime-owner",
        session_id=session_id,
        draft="Hello",
        configuration=controller.resolve_turn_configuration_snapshot(session_id),
    )
    owner = runtime.accept_turn(request)
    await asyncio.wait_for(gateway.started[0].wait(), 5)
    assert state.next_value.text == "Once"
    runtime._turn_custody[owner].task.cancel()
    await asyncio.gather(runtime._turn_custody[owner].task, return_exceptions=True)
    assert not store.messages_for_session(session_id)
    assert state.inspect()["reservation_count"] == 0
    assert state.next_value.text == "Once"


@pytest.mark.asyncio
async def test_stop_after_dispatch_consumes_owned_seed():
    gateway = SeedGateway()
    controller, store, session_id = _arm_controller(gateway)
    state = store.reasoning_prefill_state(session_id)
    state.set_next(PrefillValue(text="Once"))
    task = asyncio.create_task(controller.submit_draft("Hello", session_id=session_id))
    try:
        await asyncio.wait_for(gateway.started[0].wait(), 5)
        assert not controller.release_reasoning_prefill(
            session_id, gateway.seeds[0].submission_id
        )
        assert controller.stop_active_run()
        await asyncio.wait_for(task, 5)
        assert state.next_value is None
        assert state.inspect()["reservation_count"] == 0
    finally:
        gateway.release[0].set()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_delayed_old_attempt_settlement_cannot_end_retry():
    gateway = SeedGateway(fail_call=0)
    controller, store, session_id = _arm_controller(gateway)
    state = store.reasoning_prefill_state(session_id)
    state.set_next(PrefillValue(text="Once"))
    gateway.release[0].set()
    await controller.submit_draft("Hello", session_id=session_id)
    failed = next(
        m
        for m in store.messages_for_session(session_id)
        if m.role is ConsoleMessageRole.ASSISTANT
    )
    original = controller._reasoning_prefill_retry_contexts[failed.id]
    state.set_next(PrefillValue(text="Later"))
    task = asyncio.create_task(controller.retry_message(failed.id))
    try:
        await asyncio.wait_for(gateway.started[1].wait(), 5)
        for terminal in ("failed", "stopped", "complete"):
            assert not controller._settle_reasoning_prefill_attempt(
                original, terminal_status=terminal, provider_started=True
            )
        assert state.inspect()["reservation_count"] == 1
        assert not controller.release_reasoning_prefill(
            session_id, original.reasoning_prefill.submission_id
        )
        gateway.release[1].set()
        await task
        assert state.next_value.text == "Later"
        assert state.inspect()["reservation_count"] == 0
    finally:
        gateway.release[1].set()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_originally_unseeded_retry_ignores_new_pin():
    gateway = SeedGateway(fail_call=0)
    controller, store, session_id = _arm_controller(gateway)
    gateway.release[0].set()
    await controller.submit_draft("Hello", session_id=session_id)
    failed = next(
        m
        for m in store.messages_for_session(session_id)
        if m.role is ConsoleMessageRole.ASSISTANT
    )
    state = store.reasoning_prefill_state(session_id)
    state.set_pinned(PrefillValue(text="Later"))
    gateway.release[1].set()
    await controller.retry_message(failed.id)
    assert gateway.seeds == [None, None]
    assert state.inspect()["reservation_count"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["regenerate", "edit"])
@pytest.mark.parametrize("block", [None, "unsupported", "compaction"])
async def test_replacement_uses_only_current_pin_and_releases_on_refusal(
    action, block, monkeypatch
):
    from Tests.Chat.test_console_compaction_gate import _HOLD
    from tldw_chatbook.Chat.console_context_policy import ContextCompactionMode

    gateway = SeedGateway()
    controller, store, session_id = _arm_controller(gateway)
    gateway.release[0].set()
    await controller.submit_draft("Hello", session_id=session_id)
    rows = store.messages_for_session(session_id)
    user = next(m for m in rows if m.role is ConsoleMessageRole.USER)
    completed = next(m for m in rows if m.role is ConsoleMessageRole.ASSISTANT)
    state = store.reasoning_prefill_state(session_id)
    state.set_next(PrefillValue(text="Next"))
    state.set_pinned(PrefillValue(text="Pin"))
    if block == "unsupported":
        gateway.resolve_reasoning_prefill = lambda target: replace(
            supported(target), status="unverified"
        )
    elif block == "compaction":

        async def above_limit(**kwargs):
            return _HOLD, None

        monkeypatch.setattr(
            controller, "_compaction_mode_for", lambda _: ContextCompactionMode.ASK
        )
        monkeypatch.setattr(controller, "_assess_context_compaction", above_limit)
    gateway.release[1].set()
    if action == "edit":
        result = await controller.edit_and_resend_message(user.id, "Changed")
    else:
        result = await controller.regenerate_message(completed.id)
    assert state.next_value.text == "Next"
    assert state.inspect()["reservation_count"] == 0
    if block:
        assert not result.accepted
        assert controller.run_state_for(session_id).status.value == "blocked"
        assert len(gateway.seeds) == 1
        assert [
            m.id
            for m in store.all_messages_for_session(session_id)
            if m.role is not ConsoleMessageRole.SYSTEM
        ] == [user.id, completed.id]
        return
    assert result.accepted
    assert gateway.seeds[1].value.text == "Pin"
    assert gateway.seeds[1].source == "pinned"


@pytest.mark.asyncio
async def test_queue_registry_exception_rolls_back_reservation(monkeypatch):
    controller, store, session_id = _arm_controller(SeedGateway())
    arm_queue(controller, session_id)
    state = store.reasoning_prefill_state(session_id)
    state.set_next(PrefillValue(text="Once"))

    def fail(*args, **kwargs):
        raise RuntimeError("insertion failed")

    monkeypatch.setattr(controller.prompt_queue_registry, "admit", fail)
    with pytest.raises(RuntimeError, match="insertion failed"):
        await controller.queue_prompt(session_id, text="Hello", expected_revision=1)
    assert state.inspect()["reservation_count"] == 0


@pytest.mark.asyncio
async def test_editing_queued_prompt_preserves_accepted_seed_and_submission():
    controller, store, session_id = _arm_controller(SeedGateway())
    arm_queue(controller, session_id)
    state = store.reasoning_prefill_state(session_id)
    state.set_next(PrefillValue(text="Once"))
    owner = await _queue(controller, session_id, "Hello")
    state.set_next(PrefillValue(text="Later"))
    result = controller.edit_queued_prompt(
        session_id,
        entry_id=owner,
        text="Reworded",
        expected_revision=controller.prompt_queue_registry.snapshot(
            session_id
        ).revision,
    )
    assert result.applied
    entry = controller.prompt_queue_registry._states[session_id].waiting[0]
    assert entry.custody_request.turn_id == owner
    assert entry.custody_request.reasoning_prefill == state.snapshot(owner)
    assert state.next_value.text == "Later"


@pytest.mark.asyncio
async def test_durable_unknown_delivery_retains_owner_until_explicit_discard(
    tmp_path, monkeypatch
):
    from Tests.Chat.test_console_dispatch_recovery import _database, _restored_store
    from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController

    db, conversation_id, _repository = _database(tmp_path / "native-unknown.sqlite")
    store, session_id = _restored_store(db, conversation_id)
    gateway = SeedGateway()
    controller = ConsoleChatController(
        store=store,
        provider_gateway=gateway,
        provider="llama_cpp",
        model="test-model",
        base_url="http://127.0.0.1:9099",
        agent_runtime_enabled=False,
    )
    from uuid import uuid4

    from Tests.Chat.test_console_dispatch_recovery import _authority

    async def authority(*args):
        return _authority(attempt_id=str(uuid4()))

    monkeypatch.setattr(controller, "_capture_turn_library_authority", authority)
    state = store.reasoning_prefill_state(session_id)
    state.set_next(PrefillValue(text="Once"))
    task = asyncio.create_task(controller.submit_draft("Hello", session_id=session_id))
    try:
        started = asyncio.create_task(gateway.started[0].wait())
        await asyncio.wait(
            {started, task}, timeout=5, return_when=asyncio.FIRST_COMPLETED
        )
        assert started.done(), task.result() if task.done() else "dispatch stalled"
        owner = gateway.seeds[0].submission_id
        checkpoint = store.dispatch_recovery_for_session(session_id).checkpoint
        assert checkpoint.reconstructability.prefill_reconstructable is False
        assert "Once" not in repr(checkpoint)
        db.get_connection().execute(
            "CREATE TRIGGER native_fail_terminal BEFORE UPDATE ON messages WHEN OLD.role = 'assistant' BEGIN SELECT RAISE(ABORT, 'terminal unavailable'); END"
        )
        gateway.release[0].set()
        await asyncio.gather(task, return_exceptions=True)
        assert state.inspect()["unknown_count"] == 1
        assert not controller.release_reasoning_prefill(session_id, owner)
        retry = await controller.retry_dispatch_recovery(session_id)
        assert not retry.accepted
        assert len(gateway.user_turns) == 1
        state.set_next(PrefillValue(text="Later"))
        db.get_connection().execute("DROP TRIGGER native_fail_terminal")
        discarded = await controller.discard_dispatch_recovery(session_id)
        assert discarded.accepted
        assert state.inspect()["reservation_count"] == 0
        assert state.next_value.text == "Later"
    finally:
        gateway.release[0].set()
        await asyncio.gather(task, return_exceptions=True)
        db.close_connection()


def test_bridge_refuses_native_seed_with_non_native_tool_protocol(tmp_path):
    from Tests.Chat.test_reasoning_prefill_bridge import native_harness, run_native
    from tldw_chatbook.Chat.reasoning_prefill import PrefillUnsupportedError

    with native_harness(
        tmp_path, False, lambda *_: pytest.fail("Refused run dispatched")
    ) as harness:
        harness.bridge._native_tools_enabled = lambda: False
        with pytest.raises(PrefillUnsupportedError, match="native-tool protocol"):
            run_native(harness)
        assert harness.posted == []


@pytest.mark.asyncio
async def test_queued_target_change_pauses_without_releasing_frozen_owner():
    class ChangedGateway(SeedGateway):
        changed = False

        async def resolve_for_send(self, selection):
            result = await super().resolve_for_send(selection)
            if self.changed:
                result.base_url = "http://127.0.0.1:9199"
            return result

    gateway = ChangedGateway()
    controller, store, session_id = _arm_controller(gateway)
    task = asyncio.create_task(
        controller.run_prompt_chain("First", session_id=session_id)
    )
    await asyncio.wait_for(gateway.started[0].wait(), 5)
    state = store.reasoning_prefill_state(session_id)
    state.set_next(PrefillValue(text="Once"))
    owner = await _queue(controller, session_id, "Second")
    frozen = state.snapshot(owner)
    gateway.changed = True
    gateway.release[0].set()
    await asyncio.wait_for(task, 5)
    assert gateway.user_turns == ["First"]
    assert state.snapshot(owner) == frozen
    assert state.inspect()["next_leased"]
    assert controller.prompt_queue_registry.snapshot(session_id).total_count == 1


@pytest.mark.asyncio
async def test_closing_session_clears_only_its_native_owners():
    from Tests.Chat.console_close_helpers import close_controller_session

    gateway = SeedGateway(fail_call=0)
    controller, store, session_id = _arm_controller(gateway)
    state = store.reasoning_prefill_state(session_id)
    state.set_next(PrefillValue(text="Once"))
    gateway.release[0].set()
    await controller.submit_draft("Hello", session_id=session_id)
    other = store.create_session(title="Other", ephemeral=True)
    other_state = store.reasoning_prefill_state(other.id)
    other_state.set_next(PrefillValue(text="Other next"))
    close_controller_session(controller, session_id)
    assert all(
        context.session_id != session_id
        for context in controller._reasoning_prefill_retry_contexts.values()
    )
    assert session_id not in store._reasoning_prefill_states
    assert other_state.next_value.text == "Other next"


@pytest.mark.asyncio
@pytest.mark.parametrize("capture_on", [False, True])
async def test_cold_recovery_never_reconstructs_seed_from_current_pin(
    tmp_path, monkeypatch, capture_on
):
    from types import SimpleNamespace
    from uuid import uuid4

    from Tests.Chat.test_console_dispatch_recovery import (
        _authority,
        _database,
        _restored_store,
    )
    from Tests.Chat.test_console_pending_reply_checkpoint import crash_copy
    from Tests.Chat.test_console_trace_first_send_atomicity import _force_capture_on
    from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController

    db, conversation_id, _ = _database(tmp_path / "native-cold.sqlite")
    store, session_id = _restored_store(db, conversation_id)
    gateway = SeedGateway()
    controller = ConsoleChatController(
        store=store,
        provider_gateway=gateway,
        provider="llama_cpp",
        model="test-model",
        base_url="http://127.0.0.1:9099",
        agent_runtime_enabled=False,
    )

    async def authority(*args):
        return _authority(attempt_id=str(uuid4()))

    monkeypatch.setattr(controller, "_capture_turn_library_authority", authority)
    if capture_on:
        _force_capture_on(monkeypatch)
    state = store.reasoning_prefill_state(session_id)
    state.set_next(PrefillValue(text="Memory only"))
    copies = []
    task = asyncio.create_task(controller.submit_draft("Hello", session_id=session_id))
    started = asyncio.create_task(gateway.started[0].wait())
    try:
        await asyncio.wait(
            {started, task}, timeout=5, return_when=asyncio.FIRST_COMPLETED
        )
        recovery = store.dispatch_recovery_for_session(session_id)
        assert recovery is not None, task.result() if task.done() else "stalled"
        assert not recovery.checkpoint.reconstructability.prefill_reconstructable
        if capture_on:
            prep = store.preparation_for_session(session_id)
            assert prep.capture_mode.value == "capture_on"
        # A cold relaunch opens what the killed window left: its file, in a
        # directory no window locks. The live window here still holds the
        # reply's lock, which would refuse with "still being written"
        # (TASK-33621.195).
        cold_store, cold_session = _restored_store(
            crash_copy(SimpleNamespace(db=db), tmp_path, "cold", copies),
            conversation_id,
        )
        cold_store.reasoning_prefill_state(cold_session).set_pinned(
            PrefillValue(text="Changed pin")
        )
        cold_controller = ConsoleChatController(
            store=cold_store, provider_gateway=gateway
        )
        refused = await cold_controller.retry_dispatch_recovery(cold_session)
        assert not refused.accepted
        assert "rebuilt exactly" in refused.visible_copy
        assert len(gateway.user_turns) <= 1
        assert (
            cold_store.reasoning_prefill_state(cold_session).inspect()[
                "reservation_count"
            ]
            == 0
        )
    finally:
        started.cancel()
        gateway.release[0].set()
        await asyncio.gather(task, started, return_exceptions=True)
        db.close_connection()
        for copy in copies:
            copy.close_connection()


@pytest.mark.asyncio
async def test_duplicate_queue_identity_cannot_release_an_existing_reservation(monkeypatch):
    controller, store, session_id = _arm_controller(SeedGateway())
    arm_queue(controller, session_id)
    state = store.reasoning_prefill_state(session_id)
    state.set_next(PrefillValue(text="Once"))
    owner = await _queue(controller, session_id, "First")
    frozen = state.snapshot(owner)
    monkeypatch.setattr(controller.prompt_queue_registry, "_id_factory", lambda: owner)
    result = await controller.queue_prompt(session_id, text="Second", expected_revision=2)
    assert not result.applied
    assert state.snapshot(owner) == frozen
    assert state.inspect()["next_leased"]


@pytest.mark.asyncio
async def test_repeated_unseeded_failures_do_not_use_reservation_capacity():
    class FailingGateway(SeedGateway):
        async def stream_chat(self, resolution, messages, **kwargs):
            self.seeds.append(kwargs.get("reasoning_prefill"))
            yield "partial"
            raise RuntimeError("provider failure")

    gateway = FailingGateway()
    controller, store, session_id = _arm_controller(gateway)
    for index in range(30):
        result = await controller.submit_draft(f"Hello {index}", session_id=session_id)
        assert result.accepted
    assert gateway.seeds == [None] * 30
    assert store.reasoning_prefill_state(session_id).inspect()["reservation_count"] == 0


@pytest.mark.asyncio
async def test_continue_ignores_both_native_slots():
    gateway = SeedGateway()
    controller, store, session_id = _arm_controller(gateway)
    gateway.release[0].set()
    await controller.submit_draft("Hello", session_id=session_id)
    completed = next(
        m
        for m in store.messages_for_session(session_id)
        if m.role is ConsoleMessageRole.ASSISTANT
    )
    state = store.reasoning_prefill_state(session_id)
    state.set_next(PrefillValue(text="Next"))
    state.set_pinned(PrefillValue(text="Pin"))
    gateway.release[1].set()
    result = await controller.continue_from_message(completed.id)
    assert result.accepted
    assert gateway.seeds == [None, None]
    assert state.next_value.text == "Next"
    assert state.inspect()["reservation_count"] == 0


def test_default_gateway_target_tracks_custom_entry_destination_not_slug():
    from tldw_chatbook.Chat.console_chat_models import ConsoleProviderSelection
    from tldw_chatbook.Chat.console_provider_gateway import ConsoleProviderGateway
    from tldw_chatbook.Chat.console_turn_context import ConsoleTurnConfigurationSnapshot

    config = {
        "custom_endpoints": {
            "gpu": {
                "display_name": "GPU",
                "family": "llama_cpp",
                "base_url": "http://127.0.0.1:8080",
            }
        }
    }
    gateway = ConsoleProviderGateway(config_provider=lambda: config)
    context = ConsoleTurnConfigurationSnapshot.capture(
        session_id="session",
        provider_selection=ConsoleProviderSelection(
            provider="custom-ep:gpu",
            explicit_model="test-model",
            base_url="http://127.0.0.1:1234",
        ),
    )
    first = gateway.reasoning_prefill_target(context)
    assert first.provider == "llama_cpp"
    assert gateway.resolve_reasoning_prefill(first).status == "unverified"
    config["custom_endpoints"]["gpu"]["base_url"] = "http://127.0.0.1:8081"
    second = gateway.reasoning_prefill_target(context)
    assert second.endpoint_key != first.endpoint_key
    assert gateway.resolve_reasoning_prefill(second).status == "unverified"


@pytest.mark.asyncio
async def test_staged_answer_prefill_is_checked_as_native_combination():
    gateway = SeedGateway()
    controller, store, session_id = _arm_controller(gateway)
    store.set_session_one_shot_prefill(session_id, "Answer opening")
    state = store.reasoning_prefill_state(session_id)
    state.set_next(PrefillValue(text="Once"))
    gateway.release[0].set()
    result = await controller.submit_draft("Hello", session_id=session_id)
    assert not result.accepted
    assert not store.messages_for_session(session_id)
    assert not gateway.seeds
    assert state.next_value.text == "Once"
    assert store.session_one_shot_prefill(session_id) == "Answer opening"


@pytest.mark.asyncio
async def test_seeded_direct_submission_uses_the_captured_configuration_once(tmp_path):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from Tests.Chat.console_controller_factory import bind_app
    from tldw_chatbook.Skills_Interop.local_skills_service import LocalSkillsService

    class ConfigurationGateway(SeedGateway):
        async def resolve_for_send(self, selection):
            self.temperature = selection.temperature
            return await super().resolve_for_send(selection)

    gateway = ConfigurationGateway()
    controller, store, session_id = _arm_controller(gateway)
    original = controller.resolve_turn_configuration_snapshot(session_id)
    next_configuration = original

    # A direct send can race Console discovery. Even the first native
    # configuration snapshot must see the asynchronously published service.
    local = LocalSkillsService(store_dir=tmp_path, trust_service_factory=object)
    trust = object()
    bind_app(
        controller,
        SimpleNamespace(
            _local_skills_service=local,
            ensure_local_skill_trust_service=AsyncMock(return_value=trust),
        ),
    )

    def capture(_session_id):
        nonlocal next_configuration
        assert local._trust_service is trust
        selected = next_configuration
        next_configuration = replace(
            original,
            provider_selection=replace(original.provider_selection, temperature=0.9),
        )
        return selected

    controller._turn_context_provider = capture
    store.reasoning_prefill_state(session_id).set_next(PrefillValue(text="Once"))
    gateway.release[0].set()
    result = await controller.submit_draft("Hello", session_id=session_id)
    assert result.accepted
    assert gateway.temperature == original.provider_selection.temperature
    assert gateway.seeds[0].value.text == "Once"


@pytest.mark.asyncio
async def test_queue_publication_error_keeps_already_inserted_native_owner(monkeypatch):
    controller, store, session_id = _arm_controller(SeedGateway())
    arm_queue(controller, session_id)
    state = store.reasoning_prefill_state(session_id)
    state.set_next(PrefillValue(text="Once"))

    def fail(*args, **kwargs):
        raise RuntimeError("publication failed")

    monkeypatch.setattr(controller.prompt_queue_coordinator, "_changed", fail)
    with pytest.raises(RuntimeError, match="publication failed"):
        await controller.queue_prompt(session_id, text="Hello", expected_revision=1)
    entry = controller.prompt_queue_registry.snapshot(session_id).entries[0]
    assert state.snapshot(entry.entry_id).value.text == "Once"


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["absent", "pin", "once"])
async def test_seeded_retry_replays_accepted_answer_prefix(source):
    gateway = SeedGateway(fail_call=0)
    gateway.resolve_reasoning_prefill = lambda target: replace(
        supported(target), supports_response_prefill=True
    )
    controller, store, session_id = _arm_controller(gateway)
    from tldw_chatbook.Chat.console_session_settings import ConsoleSessionSettings

    store.replace_session_settings(
        session_id,
        ConsoleSessionSettings(
            provider="llama_cpp", model="test-model", base_url="http://127.0.0.1:9099"
        ),
    )
    accepted = None if source == "absent" else "Accepted:"
    if source == "pin":
        store.set_session_pinned_prefill(session_id, accepted)
        assert controller._pinned_prefill_for_session(session_id) == accepted
    elif source == "once":
        store.set_session_one_shot_prefill(session_id, accepted)
    store.reasoning_prefill_state(session_id).set_next(PrefillValue(text="Native"))
    gateway.release[0].set()
    await controller.submit_draft("Hello", session_id=session_id)
    failed = next(
        m
        for m in store.messages_for_session(session_id)
        if m.role is ConsoleMessageRole.ASSISTANT
    )
    assert failed.status == "failed"
    store.set_session_pinned_prefill(session_id, "New:")
    store.set_session_one_shot_prefill(session_id, "New once:")
    gateway.release[1].set()
    await controller.retry_message(failed.id)
    assert len(gateway.seeds) == 2
    assert store.get_message(failed.id).content == (accepted or "") + "reply-2"
    assert store.session_one_shot_prefill(session_id) == "New once:"


@pytest.mark.asyncio
@pytest.mark.parametrize("accepted", [None, "Accepted:"])
async def test_seeded_queue_edit_dispatches_original_answer_prefix(accepted):
    gateway = SeedGateway()
    gateway.resolve_reasoning_prefill = lambda target: replace(
        supported(target), supports_response_prefill=True
    )
    controller, store, session_id = _arm_controller(gateway)
    task = asyncio.create_task(
        controller.run_prompt_chain("First", session_id=session_id)
    )
    await asyncio.wait_for(gateway.started[0].wait(), 5)
    store.set_session_one_shot_prefill(session_id, accepted)
    store.reasoning_prefill_state(session_id).set_next(PrefillValue(text="Native"))
    owner = await _queue(controller, session_id, "Hello")
    original = controller.prompt_queue_registry.custody_request(session_id, owner)
    store.set_session_one_shot_prefill(session_id, "New:")
    result = controller.edit_queued_prompt(
        session_id,
        entry_id=owner,
        text="Edited",
        expected_revision=controller.prompt_queue_registry.snapshot(
            session_id
        ).revision,
    )
    assert result.applied
    gateway.release[0].set()
    gateway.release[1].set()
    await asyncio.wait_for(task, 5)
    assert len(gateway.seeds) == 2
    assistant = [
        m
        for m in store.messages_for_session(session_id)
        if m.role is ConsoleMessageRole.ASSISTANT
    ][-1]
    assert assistant.content == (accepted or "") + "reply-2"
    assert store.session_one_shot_prefill(session_id) == "New:"
    assert original.one_shot_prefill == accepted


@pytest.mark.asyncio
@pytest.mark.parametrize("accepted", [None, "Accepted:"])
async def test_native_retry_keeps_original_direct_or_agent_route(accepted, monkeypatch):
    from types import SimpleNamespace

    from tldw_chatbook.Chat.console_session_settings import ConsoleSessionSettings

    gateway = SeedGateway(fail_call=0)
    gateway.resolve_reasoning_prefill = lambda target: replace(
        supported(target), supports_response_prefill=True, supports_tools=True
    )
    controller, store, session_id = _arm_controller(gateway)
    store.replace_session_settings(
        session_id,
        ConsoleSessionSettings(
            provider="llama_cpp",
            model="test-model",
            base_url="http://127.0.0.1:9099",
            pinned_prefill=accepted,
        ),
    )
    controller._agent_runtime_enabled = True
    controller._agent_bridge = SimpleNamespace(native_tool_schemas=list)
    routes = []
    original_direct = controller._run_direct_provider_reply

    async def direct(**kwargs):
        routes.append("direct")
        return await original_direct(**kwargs)

    async def agent(**kwargs):
        # Observe the real controller's route choice, then use the fixture's
        # deterministic provider boundary instead of starting an agent engine.
        import inspect

        routes.append("agent")
        allowed = inspect.signature(original_direct).parameters
        values = {key: value for key, value in kwargs.items() if key in allowed}
        values["reasoning_prefill"] = kwargs["turn_context"].reasoning_prefill
        values.update(
            prefill=None, prefill_from_one_shot=False, one_shot_prefill_revision=None
        )
        return await original_direct(**values)

    monkeypatch.setattr(controller, "_run_direct_provider_reply", direct)
    monkeypatch.setattr(controller, "_run_agent_reply", agent)
    store.reasoning_prefill_state(session_id).set_next(PrefillValue(text="Native"))
    gateway.release[0].set()
    await controller.submit_draft("Hello", session_id=session_id)
    failed = next(
        m
        for m in store.messages_for_session(session_id)
        if m.role is ConsoleMessageRole.ASSISTANT
    )
    assert failed.status == "failed"
    store.set_session_pinned_prefill(session_id, "New:" if accepted is None else None)
    gateway.release[1].set()
    await controller.retry_message(failed.id)
    assert routes == ["agent", "agent"]
    assert len(gateway.seeds) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("refusal", ["target", "capability"])
async def test_native_retry_target_refusal_restores_nonbusy_state_and_can_retry(
    refusal,
):
    class ChangingGateway(SeedGateway):
        changed = False

        async def resolve_for_send(self, selection):
            result = await super().resolve_for_send(selection)
            if self.changed and refusal == "target":
                result.base_url = "http://127.0.0.1:9199"
            return result

        def resolve_reasoning_prefill(self, target):
            capability = supported(target)
            return (
                replace(capability, status="unverified")
                if self.changed and refusal == "capability"
                else capability
            )

    gateway = ChangingGateway(fail_call=0)
    controller, store, session_id = _arm_controller(gateway)
    state = store.reasoning_prefill_state(session_id)
    state.set_next(PrefillValue(text="Native"))
    gateway.release[0].set()
    await controller.submit_draft("Hello", session_id=session_id)
    failed = next(
        m
        for m in store.messages_for_session(session_id)
        if m.role is ConsoleMessageRole.ASSISTANT
    )
    original = controller._reasoning_prefill_retry_contexts[failed.id]
    state.set_next(PrefillValue(text="Later"))
    gateway.changed = True
    refused = await controller.retry_message(failed.id)
    assert not refused.accepted
    assert controller.run_state_for(session_id).status.value == "blocked"
    assert controller._reasoning_prefill_retry_contexts[failed.id] is original
    assert state.inspect()["failed_count"] == 1
    gateway.changed = False
    gateway.release[1].set()
    await controller.retry_message(failed.id)
    assert store.get_message(failed.id).status == "complete"
    assert gateway.seeds == [original.reasoning_prefill] * 2
    assert state.next_value.text == "Later"


@pytest.mark.asyncio
@pytest.mark.parametrize("already_owned", [False, True])
async def test_runtime_stale_attachment_rolls_back_only_new_native_owner(
    already_owned, monkeypatch
):
    from types import SimpleNamespace

    from tldw_chatbook.Chat.attachment_core import PendingAttachment
    from tldw_chatbook.Chat.console_runtime import ConsoleRuntime
    from tldw_chatbook.Chat.console_turn_context import ConsoleTurnCustodyRequest

    controller, store, session_id = _arm_controller(SeedGateway())
    runtime = ConsoleRuntime(SimpleNamespace())
    runtime.set_chat_store(store)
    runtime.set_chat_controller(controller)
    state = store.reasoning_prefill_state(session_id)
    state.set_next(PrefillValue(text="Native"))
    request = ConsoleTurnCustodyRequest(
        turn_id="stale-attachment-owner",
        session_id=session_id,
        draft="Hello",
        configuration=controller.resolve_turn_configuration_snapshot(session_id),
        attachment_ids=("stale-id",),
    )
    if already_owned:
        request = controller.capture_reasoning_prefill_request(request)
        state.set_next(PrefillValue(text="Later"))
    attachment = PendingAttachment("/a", "a.png", "image", "attachment", data=b"a")
    store.add_pending_attachment(session_id, attachment)
    state.set_pinned(PrefillValue(text="Pin"))
    other = state.reserve("other-owner", use_next=False)
    def unexpected_transfer(*args):
        pytest.fail("An invalid receipt reached attachment transfer.")

    monkeypatch.setattr(store, "transfer_pending_attachments_to_turn", unexpected_transfer)
    accepted = []
    owner = runtime.accept_turn(request, terminal_callback=accepted.append)
    with pytest.raises(RuntimeError, match="Pending attachments changed"):
        await runtime._turn_custody[owner].task
    assert accepted == [False]
    assert store.pending_attachments(session_id) == [attachment]
    assert runtime._turn_custody == {}
    assert not store.messages_for_session(session_id)
    assert state.snapshot("other-owner") == other
    assert (state.snapshot(request.turn_id) is not None) is already_owned
    assert state.next_value.text == (
        "Later" if already_owned else "Native"
    )


@pytest.mark.asyncio
async def test_direct_seed_preserves_current_mixins_and_clean_history(monkeypatch):
    from types import SimpleNamespace

    from Tests.Chat.test_console_prompt_mixin_retry import select

    gateway = SeedGateway()
    controller, store, session_id = _arm_controller(gateway)
    select(
        SimpleNamespace(store=store, controller=controller),
        monkeypatch,
        session_id=session_id,
    )
    store.reasoning_prefill_state(session_id).set_next(PrefillValue(text="Seed"))
    gateway.release[0].set()
    result = await controller.submit_draft("input", session_id=session_id)
    assert result.accepted
    assert gateway.seeds[0].value.text == "Seed"
    assert gateway.user_turns == ["body A\n\ninput"]
    assert store.messages_for_session(session_id)[0].content == "input"


@pytest.mark.asyncio
async def test_seeded_retry_checks_only_the_original_destination(monkeypatch):
    class Gateway(SeedGateway):
        async def resolve_for_send(self, selection):
            result = await super().resolve_for_send(selection)
            if selection.base_url == "https://unconfigured.example":
                result.ready = False
            return result

    gateway = Gateway(fail_call=0)
    controller, store, session_id = _arm_controller(gateway)
    state = store.reasoning_prefill_state(session_id)
    state.set_next(PrefillValue(text="Original"))
    gateway.release[0].set()
    await controller.submit_draft("Hello", session_id=session_id)
    failed = next(
        m
        for m in store.messages_for_session(session_id)
        if m.role is ConsoleMessageRole.ASSISTANT
    )
    controller.base_url = "https://unconfigured.example"
    seen = []
    prepare = controller._prepare_submission_hooks

    async def observe(session, configuration, *args, **kwargs):
        seen.append(configuration.provider_selection.base_url)
        return await prepare(session, configuration, *args, **kwargs)

    monkeypatch.setattr(controller, "_prepare_submission_hooks", observe)
    gateway.release[1].set()
    result = await controller.retry_message(failed.id)
    assert result.accepted
    assert seen == ["http://127.0.0.1:9099"]
    assert gateway.seeds[1] == gateway.seeds[0]
    assert state.inspect()["reservation_count"] == 0
