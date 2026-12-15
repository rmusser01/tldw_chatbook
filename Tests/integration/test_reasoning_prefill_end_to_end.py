"""Release qualification crosses runtime ownership, native HTTP and real SQLite."""

import asyncio
import json
from dataclasses import replace

import httpx
import pytest

from Helper_Scripts.QA import reasoning_prefill as qa
from Tests.Chat.test_reasoning_prefill_bridge import wire_reply
from tldw_chatbook.Chat.console_chat_store import ConsoleChatMessage, ConsoleMessageRole
from tldw_chatbook.Chat.reasoning_prefill import PrefillTarget, PrefillValue
from tldw_chatbook.LLM_Calls.reasoning_prefill import resolve_native_prefill

pytestmark = pytest.mark.bootstrap_profile


CONFIG = {
    "api_settings": {
        "llama_cpp": {"api_url": "http://127.0.0.1:9099", "model": "local-model"}
    },
    "console": {"native_tool_calls": True, "project_instructions_enabled": False},
}


def test_unrecognized_endpoint_stays_unverified():
    target = PrefillTarget(
        provider="custom",
        api_mode="chat_completions",
        endpoint_key="unregistered",
        model="unknown",
        thinking_enabled=True,
        tools_enabled=False,
        response_prefill=False,
    )
    assert resolve_native_prefill(target).status == "unverified"


def test_inventory_covers_every_console_execution_family():
    from tldw_chatbook.Chat.console_provider_support import (
        supported_console_provider_catalog,
    )

    inventory = qa.support_inventory()
    assert {row["provider"] for row in inventory} >= {
        entry.execution_key for entry in supported_console_provider_catalog()
    }
    assert {row["api_mode"] for row in inventory if row["provider"] == "openai"} == {
        "chat_completions",
        "responses",
    }
    assert all(
        row["status"] in {"unsupported", "unverified", "supported"} for row in inventory
    )
    assert all(row["reason"] for row in inventory)


def test_dry_run_never_opens_http_and_candidate_does_not_escape(monkeypatch):
    def deny(*args, **kwargs):
        raise AssertionError("dry run contacted HTTP")

    monkeypatch.setattr(httpx.AsyncClient, "send", deny)
    report = qa.preflight(CONFIG, "llama_cpp", "local-model", tools=False)
    assert report["product_qualified"] is False
    assert report["matrix"] == ["stream", "nonstream", "stop", "retry"]
    assert report["missing_prerequisites"] == []
    with pytest.raises(ValueError, match="configured"):
        qa.preflight(CONFIG, "llama_cpp", "substituted-model", tools=False)


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_runtime_editor_tool_settlement_cold_reopen_next_turn(
    tmp_path, streaming
):
    posted = []

    def respond(request):
        if request.url.path == "/props":
            return httpx.Response(
                200,
                json={
                    "build_info": "test-build",
                    "chat_template": "test-template",
                    "model_path": "/model",
                    "chat_template_caps": {
                        "supports_tools": True,
                        "supports_tool_calls": True,
                    },
                },
            )
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "local-model"}]})
        payload = json.loads(request.content)
        posted.append(payload)
        ordinal = len(posted)
        message = {
            "content": "Final answer" if ordinal >= 3 else "",
            "reasoning_content": qa.SYNTHETIC_SEED + "generated suffix"
            if ordinal in (1, 4)
            else "later reasoning",
        }
        if ordinal < 3:
            message["tool_calls"] = [
                {
                    "index": 0,
                    "id": f"call-{ordinal}",
                    "type": "function",
                    "function": {
                        "name": "calculator",
                        "arguments": '{"expression":"1+1"}',
                    },
                }
            ]
        return wire_reply(payload, message)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        gateway = qa.qualification_gateway(CONFIG, client=client)
        async with qa.qualification_runtime(CONFIG, tmp_path, gateway, tools=True) as h:
            session = h.store.create_session(title="Release")
            qa.configure_session(
                h, session.id, "llama_cpp", "local-model", streaming=streaming
            )
            target = await qa.capture_target(h, session.id)
            gateway.candidate = target
            assert (
                gateway.resolve_reasoning_prefill(replace(target, model="other")).status
                == "unverified"
            )
            await qa.apply_editor(
                h,
                session.id,
                "pinned",
                PrefillValue(text=" disabled pin ", enabled=False),
            )
            await qa.apply_editor(
                h, session.id, "next_send", PrefillValue(text=qa.SYNTHETIC_SEED)
            )
            result = await asyncio.wait_for(
                h.controller.submit_draft(
                    "Use calculator twice, then answer.", session_id=session.id
                ),
                20,
            )
            assert result.accepted
            owner = next(
                row
                for row in reversed(h.store.messages_for_session(session.id))
                if row.role is ConsoleMessageRole.ASSISTANT
            )
            assert owner.content == "Final answer", (
                owner.content,
                owner.status,
                len(posted),
            )
            assert len(posted) == 3
            assert posted[0]["messages"][-1]["reasoning_content"] == qa.SYNTHETIC_SEED
            for payload in posted[1:]:
                assert payload["messages"][-1]["role"] == "tool"
                assert (
                    next(row for row in payload["messages"] if row.get("tool_calls"))[
                        "reasoning_content"
                    ]
                    == qa.SYNTHETIC_SEED + "generated suffix"
                )
            assert qa.SYNTHETIC_SEED not in "".join(
                block.text for block in owner.thinking.blocks
            )
            assert owner.provider_continuation.state == "complete"
            assert len(owner.provider_continuation.rounds) == 3
            assert h.store.reasoning_prefill_state(session.id).next_value is None
            conversation_id = session.persisted_conversation_id
            assert (
                json.loads(
                    h.database.get_conversation_by_id(conversation_id)["metadata"]
                )["reasoning_prefill"]["text"]
                == " disabled pin "
            )
            rows = h.database.get_messages_for_conversation(conversation_id, limit=100)
            old_owner = owner.provider_continuation
        async with qa.qualification_runtime(
            CONFIG, tmp_path, gateway, tools=True
        ) as cold:
            cold.store.restore_persisted_session(
                title="Reopened",
                workspace_id=None,
                persisted_conversation_id=conversation_id,
                all_nodes=[
                    ConsoleChatMessage(
                        id=str(row["id"]),
                        role=ConsoleMessageRole(row["role"]),
                        content=str(row.get("content") or ""),
                        persisted_message_id=str(row["id"]),
                        parent_message_id=row.get("parent_message_id"),
                    )
                    for row in rows
                ],
                active_leaf_persisted_id=owner.persisted_message_id,
            )
            sid = cold.store.active_session_id
            assert (
                cold.store.get_message(owner.persisted_message_id).provider_continuation
                == old_owner
            )
            state = cold.store.reasoning_prefill_state(sid)
            assert state.next_value is None
            assert state.pinned_value == PrefillValue(
                text=" disabled pin ", enabled=False
            )
            qa.configure_session(
                cold, sid, "llama_cpp", "local-model", streaming=streaming
            )
            gateway.candidate = await qa.capture_target(cold, sid)
            await qa.apply_editor(
                cold, sid, "next_send", PrefillValue(text=qa.SYNTHETIC_SEED)
            )
            await cold.store.hydrate_session_library_policy(sid)
            next_result = await cold.controller.submit_draft(
                "Next question", session_id=sid
            )
            assert len(posted) == 4, (
                next_result,
                [
                    (row.role, row.content)
                    for row in cold.store.messages_for_session(sid)
                ],
            )
            assert (
                next(
                    row
                    for row in reversed(cold.store.messages_for_session(sid))
                    if row.role is ConsoleMessageRole.ASSISTANT
                ).content
                == "Final answer"
            )
            assert state.next_value is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "value",
    [
        PrefillValue(text="exact enabled"),
        PrefillValue(text=" exact disabled ", enabled=False),
        None,
    ],
)
async def test_first_durable_commit_atomically_saves_pin_and_clear_marker(
    tmp_path, value
):
    from Tests.Chat.test_console_durable_turn_acceptance import _ready_store

    db, _service, store, _, acceptance = _ready_store(tmp_path)
    try:
        await store.save_reasoning_prefill_pin("session-1", value)
        commit = store.commit_durable_turn(acceptance)
        row = json.loads(
            db.get_conversation_by_id(commit.identity.conversation_id)["metadata"]
        )
        assert row["reasoning_prefill_configured_version"] == 1
        assert row.get("reasoning_prefill") == (
            None
            if value is None
            else {"version": 1, "text": value.text, "enabled": value.enabled}
        )
        store.publish_durable_turn_identity("session-1", commit)
        assert store.reasoning_prefill_pin_status("session-1").save_status == "saved"
    finally:
        db.close()


@pytest.mark.asyncio
async def test_pin_commit_failure_is_atomic_and_does_not_acknowledge_staged_value(
    tmp_path, monkeypatch
):
    from Tests.Chat.test_console_durable_turn_acceptance import (
        _database_snapshot,
        _install_failure,
        _ready_store,
    )

    db, service, store, _, acceptance = _ready_store(tmp_path)
    try:
        value = PrefillValue(text="staged private pin")
        await store.save_reasoning_prefill_pin("session-1", value)
        before = _database_snapshot(db)
        cleanup = _install_failure(db, service, "commit", monkeypatch)
        with pytest.raises(
            Exception, match="injected|task14|could not be committed|Commit failed"
        ):
            store.commit_durable_turn(acceptance)
        cleanup()
        assert _database_snapshot(db) == before
        assert store.reasoning_prefill_state("session-1").pinned_value == value
        assert store.reasoning_prefill_pin_status("session-1").save_status == "staged"
    finally:
        db.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("prior_pin", [False, True])
async def test_first_commit_keeps_late_pin_draft_until_a_durable_save(
    tmp_path, prior_pin
):
    from types import SimpleNamespace

    from textual.app import App
    from textual.screen import Screen
    from textual.widgets import TextArea

    from Tests.Chat.test_console_dispatch_recovery import _restored_store
    from Tests.Chat.test_console_durable_turn_acceptance import _ready_store
    from tldw_chatbook.UI.Console_Modules.reasoning_prefill import open_editor

    db, service, store, _, acceptance = _ready_store(tmp_path)
    sid = "session-1"
    original = PrefillValue(text="captured pin") if prior_pin else None
    newer = PrefillValue(text="newer pin")

    class Host(Screen):
        def _ensure_console_chat_controller(self):
            return SimpleNamespace(store=store)

    class Harness(App):
        def on_mount(self):
            self.push_screen(Host())

    try:
        if original is not None:
            await store.save_reasoning_prefill_pin(sid, original)
        async with Harness().run_test(size=(120, 40)) as pilot:
            open_editor(pilot.app.screen, session_id=sid)
            await pilot.pause()
            modal = pilot.app.screen
            editor = modal.query_one("#reasoning-pinned-text", TextArea)
            editor.load_text(newer.text)
            commit = store.commit_durable_turn(acceptance)
            cid = commit.identity.conversation_id
            await modal._submit("pinned", "save")
            assert modal.section_dirty("pinned")
            assert editor.text == newer.text
            store.publish_durable_turn_identity(sid, commit)
            assert store.reasoning_prefill_state(sid).pinned_value == original
            assert service.read_reasoning_prefill(cid)[0].value == original
            await modal._review()
            assert editor.text == newer.text
            await modal._submit("pinned", "save")
            assert not modal.section_dirty("pinned")
            assert store.reasoning_prefill_pin_status(sid).save_status == "saved"
            restored, cold_sid = _restored_store(db, cid)
            assert restored.reasoning_prefill_state(cold_sid).pinned_value == newer
    finally:
        db.close()


@pytest.mark.asyncio
async def test_first_commit_rejects_pin_edits_after_snapshot_before_sql(
    tmp_path, monkeypatch
):
    from threading import Event

    from Tests.Chat.test_console_durable_turn_acceptance import _ready_store
    from tldw_chatbook.Chat.console_native_commit import commit_durable_turn_owned
    from tldw_chatbook.DB.ChaChaNotes_DB import ConflictError

    db, service, store, _, acceptance = _ready_store(tmp_path)
    original = service.commit_durable_turn
    started, release = Event(), Event()

    def blocked(**kwargs):
        started.set()
        assert release.wait(10)
        return original(**kwargs)

    monkeypatch.setattr(service, "commit_durable_turn", blocked)
    sid = "session-1"
    before = PrefillValue(text="first pin")
    await store.save_reasoning_prefill_pin(sid, before)
    job = asyncio.create_task(commit_durable_turn_owned(store, acceptance))
    try:
        try:
            assert await asyncio.to_thread(started.wait, 5)
            with pytest.raises(ConflictError):
                await store.save_reasoning_prefill_pin(sid, None)
        finally:
            release.set()
            result = await job
        assert result.error is None
        store.publish_durable_turn_identity(sid, result.commit)
        assert store.reasoning_prefill_state(sid).pinned_value == before
        read, _ = service.read_reasoning_prefill(result.commit.identity.conversation_id)
        assert read.value == before
    finally:
        db.close()


@pytest.mark.asyncio
async def test_first_commit_detects_external_pin_clear_before_publication(tmp_path):
    from Tests.Chat.test_console_durable_turn_acceptance import _ready_store

    db, service, store, _, acceptance = _ready_store(tmp_path)
    try:
        sid = "session-1"
        await store.save_reasoning_prefill_pin(sid, PrefillValue(text="captured"))
        commit = store.commit_durable_turn(acceptance)
        service.write_reasoning_prefill(
            commit.identity.conversation_id, None, expected_version=1
        )
        store.publish_durable_turn_identity(sid, commit)
        await store.refresh_reasoning_prefill_for_admission(
            sid, creator=object(), reads=set()
        )
        state = store.reasoning_prefill_state(sid)
        status = store.reasoning_prefill_pin_status(sid)
        assert status.save_status == "failed"
        await store.refresh_reasoning_prefill_pin(
            sid, expected_revision=state.editor_revision, origin_current=lambda: True
        )
        assert state.pinned_value is None
        assert status.conversation_version == 2
        assert status.save_status == "clean"
    finally:
        db.close()


@pytest.mark.asyncio
async def test_first_commit_does_not_acknowledge_a_changed_revision(tmp_path):
    from Tests.Chat.test_console_durable_turn_acceptance import _ready_store

    db, _, store, _, acceptance = _ready_store(tmp_path)
    try:
        sid = "session-1"
        await store.save_reasoning_prefill_pin(sid, PrefillValue(text="captured"))
        commit = store.commit_durable_turn(acceptance)
        state = store.reasoning_prefill_state(sid)
        newer = PrefillValue(text="newer revision")
        state.set_pinned(newer)
        store.publish_durable_turn_identity(sid, commit)
        assert state.pinned_value == newer
        assert store.reasoning_prefill_pin_status(sid).save_status == "staged"
    finally:
        db.close()


@pytest.mark.asyncio
async def test_pin_edit_cannot_pass_temporary_chat_promotion(tmp_path):
    from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB, ConflictError

    db = CharactersRAGDB(tmp_path / "promotion.db", "pin-test")
    store = ConsoleChatStore(persistence=ChatPersistenceService(db))
    session = store.create_session(ephemeral=True)
    try:
        value = PrefillValue(text="temporary pin")
        await store.save_reasoning_prefill_pin(session.id, value)
        reservation = store._reserve_ephemeral_promotion(session)
        try:
            with pytest.raises(ConflictError):
                await store.save_reasoning_prefill_pin(session.id, None)
            assert store.reasoning_prefill_state(session.id).pinned_value == value
        finally:
            store._release_ephemeral_promotion(reservation)
        await store.save_reasoning_prefill_pin(session.id, None)
        assert store.reasoning_prefill_state(session.id).pinned_value is None
    finally:
        db.close()


@pytest.mark.asyncio
async def test_runtime_queue_rearm_navigation_failure_retry_and_stop(tmp_path):
    from Tests.Chat.test_console_prompt_queue_coordinator import _queue

    posted = []
    entered, release = asyncio.Event(), asyncio.Event()
    fail_next = False
    block_next = True

    async def respond(request):
        nonlocal fail_next, block_next
        if request.url.path == "/props":
            return httpx.Response(
                200,
                json={
                    "build_info": "test-build",
                    "chat_template": "test-template",
                    "model_path": "/model",
                },
            )
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        payload = json.loads(request.content)
        posted.append(payload)
        if block_next:
            block_next = False
            entered.set()
            await release.wait()
        if fail_next:
            fail_next = False
            return httpx.Response(400, json={"error": "synthetic failure"})
        seed = payload["messages"][-1]["reasoning_content"]
        return wire_reply(
            payload, {"content": "Answer", "reasoning_content": seed + "generated"}
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        gateway = qa.qualification_gateway(CONFIG, client=client)
        async with qa.qualification_runtime(
            CONFIG, tmp_path, gateway, tools=False
        ) as h:
            origin = h.store.create_session(title="Origin")
            qa.configure_session(
                h, origin.id, "llama_cpp", "local-model", streaming=True
            )
            gateway.candidate = await qa.capture_target(h, origin.id)
            await qa.apply_editor(h, origin.id, "pinned", PrefillValue(text="Pin"))
            await qa.apply_editor(h, origin.id, "next_send", PrefillValue(text="First"))
            state = h.store.reasoning_prefill_state(origin.id)
            running = asyncio.create_task(
                h.controller.run_prompt_chain("manual", session_id=origin.id)
            )
            try:
                await asyncio.wait_for(entered.wait(), 5)
                await qa.apply_editor(
                    h, origin.id, "next_send", PrefillValue(text="Queued once")
                )
                first = await _queue(h.controller, origin.id, "queued first")
                second = await _queue(h.controller, origin.id, "queued second")
                assert state.snapshot(first).value.text == "Queued once"
                assert state.snapshot(second).value.text == "Pin"
                await qa.apply_editor(
                    h, origin.id, "next_send", PrefillValue(text="Later")
                )
                other = h.store.create_session(title="Other")
                release.set()
                await asyncio.wait_for(running, 20)
                for _ in range(100):
                    if (
                        h.controller.prompt_queue_registry.snapshot(
                            origin.id
                        ).total_count
                        == 0
                    ):
                        break
                    await asyncio.sleep(0.05)
                assert [row["messages"][-1]["reasoning_content"] for row in posted] == [
                    "First",
                    "Queued once",
                    "Pin",
                ], (
                    h.controller.prompt_queue_registry.snapshot(origin.id),
                    [
                        (row.role, row.content)
                        for row in h.store.messages_for_session(origin.id)
                    ],
                )
                assert state.next_value.text == "Later"
                assert h.store.messages_for_session(other.id) == []
                assert (
                    h.store.reasoning_prefill_state(other.id).preview_snapshot() is None
                )
            finally:
                release.set()
                await asyncio.gather(running, return_exceptions=True)
            h.store.switch_session(origin.id)
            fail_next = True
            await h.controller.submit_draft("fails", session_id=origin.id)
            failed = qa._last_assistant(h, origin.id)
            assert state.inspect()["failed_count"] == 1
            await qa.apply_editor(
                h, origin.id, "next_send", PrefillValue(text="Rearmed")
            )
            await h.controller.retry_message(failed.id)
            assert posted[-1]["messages"][-1]["reasoning_content"] == "Later"
            assert qa._last_assistant(h, origin.id).content == "Answer"
            assert state.next_value.text == "Rearmed"
            entered.clear()
            release.clear()
            block_next = True
            stopping = asyncio.create_task(
                h.controller.submit_draft("stop", session_id=origin.id)
            )
            try:
                await asyncio.wait_for(entered.wait(), 5)
                assert h.controller.stop_active_run()
                release.set()
                await asyncio.wait_for(stopping, 10)
                assert state.next_value is None
                assert state.inspect()["reservation_count"] == 0
            finally:
                release.set()
                await asyncio.gather(stopping, return_exceptions=True)


@pytest.mark.parametrize(
    "owner", ["active", "lost", "different", "stale_epoch", "recovery"]
)
def test_durable_queue_ack_preserves_only_exact_live_drain(owner):
    from Tests.Chat.test_console_durable_turn_fix_round1 import _queue_coordinator
    from tldw_chatbook.Chat.console_prompt_queue import (
        PromptQueueMode,
        PromptQueueReservation,
    )
    from tldw_chatbook.Chat.console_prompt_queue_coordinator import _PromptChain

    registry, coordinator = _queue_coordinator()
    registry.bind_claimed_preparation(
        "session-1", entry_id="accepted-entry", preparation_id="preparation-1"
    )
    if owner != "lost":
        coordinator._chains["session-1"] = _PromptChain(
            current_entry_id="other" if owner == "different" else "accepted-entry"
        )
    if owner == "recovery":
        coordinator._dispatch_recoveries["session-1"] = object()
    result = coordinator.acknowledge_durable_acceptance(
        "session-1",
        entry_id="accepted-entry",
        preparation_id="preparation-1",
        context_epoch=1 if owner == "stale_epoch" else 0,
    )
    snapshot = registry.snapshot("session-1")
    if owner == "active":
        assert result
        assert snapshot.mode is PromptQueueMode.DRAINING
        assert snapshot.reservation is PromptQueueReservation.HELD
        assert registry.claim_next(
            "session-1", expected_revision=snapshot.revision
        ).applied
    elif owner == "different":
        assert not result
        assert snapshot.claimed_count == 1
    else:
        assert result
        assert snapshot.mode is PromptQueueMode.PAUSED
        assert snapshot.reservation is PromptQueueReservation.RELEASED


@pytest.mark.asyncio
async def test_live_empty_queue_stays_held_until_normal_terminal_finalization():
    from Tests.Chat.test_console_durable_turn_fix_round1 import _queue_coordinator
    from tldw_chatbook.Chat.console_chat_models import ConsoleRunStatus
    from tldw_chatbook.Chat.console_prompt_queue import PromptQueueReservation
    from tldw_chatbook.Chat.console_prompt_queue_coordinator import _PromptChain

    registry, coordinator = _queue_coordinator()
    registry.remove(
        "session-1",
        entry_id="later-entry",
        expected_revision=registry.snapshot("session-1").revision,
    )
    registry.bind_claimed_preparation(
        "session-1", entry_id="accepted-entry", preparation_id="preparation-1"
    )
    coordinator._chains["session-1"] = _PromptChain(current_entry_id="accepted-entry")
    assert coordinator.acknowledge_durable_acceptance(
        "session-1",
        entry_id="accepted-entry",
        preparation_id="preparation-1",
        context_epoch=0,
    )
    assert registry.snapshot("session-1").reservation is PromptQueueReservation.HELD
    await coordinator._drain_waiting("session-1", ConsoleRunStatus.COMPLETED)
    assert registry.snapshot("session-1").reservation is PromptQueueReservation.RELEASED


@pytest.mark.parametrize("tools_enabled", [False, True])
def test_reviewed_release_target_is_supported_without_broadening_constraints(
    tools_enabled,
):
    from pathlib import Path

    evidence = (
        Path(__file__).resolve().parents[2]
        / "backlog/docs/evidence/reasoning-prefill-2026-09-13"
        / (
            "console-release-tools.json"
            if tools_enabled
            else "console-release-no-tools.json"
        )
    )
    report = json.loads(evidence.read_text())
    assert all(case["passed"] for case in report["cases"] + report["recovery"])
    target = PrefillTarget(**report["cases"][0]["target"])
    assert target.tools_enabled is tools_enabled
    capability = resolve_native_prefill(target)
    assert capability.status == "supported"
    assert capability.echo == "full"
    assert capability.supports_tools is tools_enabled
    assert not capability.supports_response_prefill
    for field, value in {
        "provider": "local_llamacpp",
        "api_mode": "responses",
        "model": "another-alias",
        "endpoint_key": "different-destination",
        "server_version": "new-build",
        "template_sha256": "0" * 64,
        "served_model_sha256": "1" * 64,
        "thinking_enabled": True,
        "response_prefill": True,
    }.items():
        assert (
            resolve_native_prefill(replace(target, **{field: value})).status
            == "unverified"
        )


def test_evidence_redacts_server_model_path_and_preserves_synthetic_wire():
    report = {
        "cases": [
            {
                "wire": [
                    {
                        "request": {"stream": False},
                        "response_chunks": [
                            '{"model":"/private/model.gguf","choices":[{"message":{"reasoning_content":"First, compute the units digit: generated"}}]}'
                        ],
                    }
                ]
            }
        ]
    }
    rendered = json.dumps(qa.sanitize_report(report))
    assert "/private/model.gguf" not in rendered
    assert "sha256:" in rendered
    assert qa.SYNTHETIC_SEED + "generated" in rendered


@pytest.mark.asyncio
async def test_recorder_limit_marks_incomplete_observation(monkeypatch):
    import threading
    from types import SimpleNamespace

    class OversizedStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"1234"
            yield b"5"

    monkeypatch.setattr(qa, "MAX_RESPONSE_BYTES", 4)
    gateway = SimpleNamespace(
        wire_evidence=[], first_chunk=threading.Event(), on_first_chunk=None
    )
    response = httpx.Response(
        200,
        request=httpx.Request("POST", "http://localhost/chat/completions", json={}),
        stream=OversizedStream(),
    )
    await qa._record_response(response, gateway)
    with pytest.raises(ValueError, match="qualification_response_limit"):
        await response.aread()
    assert (
        gateway.wire_evidence[0]["observation_failure"]
        == "qualification_response_limit"
    )
    assert gateway.wire_evidence[0]["response_chunks"] == ["1234"]


@pytest.mark.parametrize("help_only", [False, True])
def test_standalone_cli_dry_and_help_have_no_network_or_profile_writes(
    tmp_path, help_only
):
    import os
    import subprocess
    import sys
    from pathlib import Path

    profile = tmp_path / "config.toml"
    profile.write_text(
        '[api_settings.llama_cpp]\napi_url="http://127.0.0.1:9099"\nmodel="local-model"\n'
    )
    output = tmp_path / "output"
    output.mkdir()
    helper = Path(qa.__file__).resolve()
    script = r"""
import os, runpy, sys
from pathlib import Path
helper, output, mode = sys.argv[1:]
allowed = Path(output).resolve() / "reasoning-prefill-qualification.json"
def audit(event, args):
    if event in {"socket.connect", "socket.getaddrinfo", "socket.bind"}:
        raise AssertionError("CLI contacted network")
    if event == "open":
        path, mode, flags = args
        if isinstance(path, (str, bytes)) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT):
            # Output is opened relative to its verified directory descriptor.
            if str(path) != allowed.name and Path(path).resolve() != allowed:
                raise AssertionError("CLI wrote outside evidence output")
    if event in {"os.mkdir", "os.rename", "os.remove", "os.rmdir"}:
        raise AssertionError("CLI mutated profile/filesystem")
sys.addaudithook(audit)
sys.argv = [helper, "--help"] if mode == "help" else [helper, "--provider", "llama_cpp", "--model", "local-model", "--output-dir", output]
runpy.run_path(helper, run_name="__main__")
"""
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            script,
            str(helper),
            str(output.resolve()),
            "help" if help_only else "dry",
        ],
        env={**os.environ, "TLDW_CONFIG_PATH": str(profile)},
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert result.returncode == 0, result.stderr + result.stdout
    assert (
        profile.read_text()
        == '[api_settings.llama_cpp]\napi_url="http://127.0.0.1:9099"\nmodel="local-model"\n'
    )
    assert bool(list(output.iterdir())) is not help_only
