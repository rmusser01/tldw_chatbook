"""Final review regressions at actual runtime, storage, and HTTP boundaries."""

import asyncio
import json
import threading
from dataclasses import replace
from types import SimpleNamespace

import httpx
import pytest
from textual.app import App
from textual.screen import Screen
from textual.widgets import TextArea

from Helper_Scripts.QA import reasoning_prefill as qa
from Tests.integration.test_reasoning_prefill_end_to_end import CONFIG
from tldw_chatbook.Chat.reasoning_prefill import PrefillValue


def responder(posted):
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
        posted.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "Final",
                            "reasoning_content": "Seed suffix",
                        }
                    }
                ]
            },
        )

    return respond


@pytest.mark.asyncio
@pytest.mark.parametrize("rearm", [False, True])
async def test_agent_stop_before_primary_dispatch_preserves_next(tmp_path, rearm):
    posted = []
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(responder(posted))
    ) as client:
        gateway = qa.qualification_gateway(CONFIG, client=client)
        async with qa.qualification_runtime(CONFIG, tmp_path, gateway, tools=True) as h:
            s = h.store.create_session()
            qa.configure_session(h, s.id, "llama_cpp", "local-model", streaming=False)
            gateway.candidate = await qa.capture_target(h, s.id)
            state = h.store.reasoning_prefill_state(s.id)
            state.set_next(PrefillValue(text="Seed"))
            started, release = threading.Event(), threading.Event()
            original = h.controller._agent_bridge.run_reply

            def barrier(**kwargs):
                started.set()
                assert release.wait(5)
                return original(**kwargs)

            h.controller._agent_bridge.run_reply = barrier
            task = asyncio.create_task(
                h.controller.submit_draft("Compute 1+1", session_id=s.id)
            )
            try:
                assert await asyncio.to_thread(started.wait, 5)
                if rearm:
                    state.set_next(PrefillValue(text="New seed"))
                assert h.controller.stop_active_run()
            finally:
                release.set()
            await asyncio.wait_for(task, 15)
            assert posted == []
            assert state.next_value == PrefillValue(
                text="New seed" if rearm else "Seed"
            )
            assert state.inspect()["reservation_count"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("tools", [False, True])
@pytest.mark.parametrize("advertises_thinking", [False, True])
async def test_native_v1_backend_refuses_before_http(
    tmp_path, tools, advertises_thinking
):
    posted = []
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(responder(posted))
    ) as client:
        gateway = qa.qualification_gateway(CONFIG, client=client)
        async with qa.qualification_runtime(
            CONFIG, tmp_path, gateway, tools=tools
        ) as h:
            s = h.store.create_session()
            qa.configure_session(h, s.id, "llama_cpp", "local-model", streaming=False)
            gateway.candidate = await qa.capture_target(h, s.id)
            original_resolve = gateway.resolve_for_send

            async def resolve(selection):
                result = await original_resolve(selection)
                return replace(
                    result,
                    local_structured_thinking=advertises_thinking,
                    thinking_stream_disposition="ignored",
                    thinking_round_trip_version=None,
                )

            gateway.resolve_for_send = resolve
            h.store.persistence.thinking_round_trip_version = lambda: 1
            state = h.store.reasoning_prefill_state(s.id)
            state.set_next(PrefillValue(text="Seed"))
            result = await h.controller.submit_draft("Compute 1+1", session_id=s.id)
            assert posted == []
            assert not result.accepted
            assert qa._last_assistant(h, s.id) is None
            assert state.next_value == PrefillValue(text="Seed")


@pytest.mark.asyncio
@pytest.mark.parametrize("external_pin", [False, True])
async def test_modal_explicit_refresh_recovers_durable_conflict(tmp_path, external_pin):
    from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
    from tldw_chatbook.UI.Console_Modules.reasoning_prefill import open_editor

    db = CharactersRAGDB(tmp_path / "pin.sqlite", "final-fix")
    store = ConsoleChatStore(persistence=ChatPersistenceService(db))
    s = store.create_session()
    cid = db.add_conversation({"title": "Original"})
    s.persisted_conversation_id = cid
    store.hydrate_reasoning_prefill_pin(s.id)

    class Host(Screen):
        def _ensure_console_chat_controller(self):
            return SimpleNamespace(store=store)

    class Harness(App):
        def on_mount(self):
            self.push_screen(Host())

    try:
        async with Harness().run_test(size=(120, 40)) as pilot:
            open_editor(pilot.app.screen, session_id=s.id)
            await pilot.pause()
            modal = pilot.app.screen
            modal.query_one("#reasoning-pinned-text", TextArea).load_text("Draft")
            modal.query_one("#reasoning-next_send-text", TextArea).load_text(
                "Other draft"
            )
            if external_pin:
                store.persistence.write_reasoning_prefill(
                    cid, PrefillValue(text="External"), expected_version=1
                )
            else:
                db.update_conversation(
                    cid, {"title": "Concurrent title"}, expected_version=1
                )
            await modal._submit("pinned", "save")
            assert store.reasoning_prefill_pin_status(s.id).conversation_version == 1
            await modal._review()
            assert store.reasoning_prefill_pin_status(s.id).conversation_version == 2
            assert modal.query_one("#reasoning-pinned-text", TextArea).text == "Draft"
            assert (
                modal.query_one("#reasoning-next_send-text", TextArea).text
                == "Other draft"
            )
            read, _ = store.persistence.read_reasoning_prefill(cid)
            assert read.value == (
                PrefillValue(text="External") if external_pin else None
            )
            await modal._submit("pinned", "save")
            assert store.reasoning_prefill_pin_status(s.id).save_status == "saved"
            assert (
                store.persistence.read_reasoning_prefill(cid)[0].value.text == "Draft"
            )
    finally:
        db.close_connection()


def test_deepseek_responses_inventory_is_unsupported():
    rows = {(r["provider"], r["api_mode"]): r for r in qa.support_inventory()}
    assert rows["deepseek", "responses"]["status"] == "unsupported"
    assert rows["deepseek", "chat_completions"]["status"] == "unverified"


@pytest.mark.parametrize(
    "metadata,save",
    [("unsupported", "clean"), ("valid", "pending"), ("valid", "failed")],
)
def test_readiness_uses_storage_and_structured_capability(monkeypatch, metadata, save):
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
    from tldw_chatbook.UI.Console_Modules import reasoning_prefill as ui

    store = ConsoleChatStore()
    s = store.create_session()
    store.reasoning_prefill_state(s.id).set_next(PrefillValue(text="Seed"))
    status = store.reasoning_prefill_pin_status(s.id)
    status.metadata_status = metadata
    status.save_status = save
    screen = SimpleNamespace(_console_chat_store=store)
    monkeypatch.setattr(ui, "summary", lambda *args: "Supported: display copy only.")
    monkeypatch.setattr(ui, "compatibility", lambda *args: (True, "arbitrary prose"))
    assert ui.inspector_rows(screen, s.id)[0].status == "blocked"


@pytest.mark.parametrize("streaming", [False, True])
def test_qa_generated_suffix_requires_exact_wire_rounds(streaming):
    suffixes = [qa.SYNTHETIC_SEED + "first", "second", "third"]
    wire = []
    for suffix in suffixes:
        event = {
            "choices": [
                {("delta" if streaming else "message"): {"reasoning_content": suffix}}
            ]
        }
        raw = (
            ("data: " + json.dumps(event) + "\n\ndata: [DONE]\n\n")
            if streaming
            else json.dumps(event)
        )
        wire.append({"response_chunks": [raw[:12], raw[12:]]})
    assert qa.generated_suffix_verified(
        ["first", "secondthird"], wire, streaming=streaming
    )
    assert not qa.generated_suffix_verified(["unrelated"], wire, streaming=streaming)
    assert not qa.generated_suffix_verified(["firstsecond"], wire, streaming=streaming)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "native,ephemeral,tools",
    [
        (False, False, False),
        (False, False, True),
        (True, True, False),
        (True, True, True),
    ],
)
async def test_v1_backend_retains_ordinary_and_ephemeral_contracts(
    tmp_path, native, ephemeral, tools, monkeypatch
):
    posted = []
    if tools and not native:
        import requests

        from tldw_chatbook.LLM_Calls import LLM_API_Calls_Local

        class Session:
            def mount(self, *args):
                pass

            def close(self):
                pass

            def post(self, url, **kwargs):
                posted.append(kwargs["json"])
                response = requests.Response()
                response.status_code = 200
                response._content_consumed = True
                response._content = json.dumps(
                    {
                        "choices": [
                            {
                                "message": {
                                    "content": "Final",
                                    "reasoning_content": "ordinary suffix",
                                }
                            }
                        ]
                    }
                ).encode()
                return response

        monkeypatch.setattr(LLM_API_Calls_Local, "create_default_session", Session)
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(responder(posted))
    ) as client:
        gateway = qa.qualification_gateway(CONFIG, client=client)
        async with qa.qualification_runtime(
            CONFIG, tmp_path, gateway, tools=tools
        ) as h:
            s = h.store.create_session(ephemeral=ephemeral)
            qa.configure_session(h, s.id, "llama_cpp", "local-model", streaming=False)
            gateway.candidate = await qa.capture_target(h, s.id)
            h.store.persistence.thinking_round_trip_version = lambda: 1
            if native:
                h.store.reasoning_prefill_state(s.id).set_next(
                    PrefillValue(text="Seed")
                )
            result = await h.controller.submit_draft("Compute 1+1", session_id=s.id)
            assert result.accepted
            assert len(posted) == 1
            owner = qa._last_assistant(h, s.id)
            assert owner.status == "complete"
            assert owner.content == "Final"


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["origin", "revision", "save"])
async def test_refresh_refuses_stale_read_publication(tmp_path, change, monkeypatch):
    from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
    from tldw_chatbook.Chat.reasoning_prefill_persistence import PrefillUnavailableError
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

    db = CharactersRAGDB(tmp_path / "refresh.sqlite", "refresh")
    store = ConsoleChatStore(persistence=ChatPersistenceService(db))
    s = store.create_session()
    s.persisted_conversation_id = db.add_conversation({"title": "Original"})
    store.hydrate_reasoning_prefill_pin(s.id)
    state = store.reasoning_prefill_state(s.id)
    started, release = threading.Event(), threading.Event()
    read = store.persistence.read_reasoning_prefill

    def barrier(cid):
        result = read(cid)
        started.set()
        assert release.wait(5)
        return result

    monkeypatch.setattr(store.persistence, "read_reasoning_prefill", barrier)
    pending = asyncio.create_task(
        store.refresh_reasoning_prefill_pin(
            s.id,
            expected_revision=state.editor_revision,
            origin_current=lambda: store.active_session_id == s.id,
        )
    )
    try:
        assert await asyncio.to_thread(started.wait, 5)
        if change == "origin":
            store.create_session()
        elif change == "revision":
            state.set_next(PrefillValue(text="new next"))
        else:
            request = store.prepare_reasoning_prefill_pin_save(
                s.id, PrefillValue(text="new captured save")
            )
        release.set()
        with pytest.raises(PrefillUnavailableError):
            await pending
        if change == "save":
            assert state.pinned_value == request.value
            assert store.reasoning_prefill_pin_status(s.id).save_status == "pending"
        else:
            assert state.pinned_value is None
    finally:
        release.set()
        db.close_connection()


@pytest.mark.asyncio
@pytest.mark.parametrize("rearm", [False, True])
async def test_agent_stop_after_primary_dispatch_consumes_only_captured_next(
    tmp_path, rearm
):
    posted = []
    base_responder = responder(posted)

    class ResponseStream(httpx.AsyncByteStream):
        def __init__(self, body):
            self.body = body

        async def __aiter__(self):
            yield self.body

    def respond(request):
        response = base_responder(request)
        if request.method == "POST":
            return httpx.Response(200, stream=ResponseStream(response.content))
        return response

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        gateway = qa.qualification_gateway(CONFIG, client=client)
        async with qa.qualification_runtime(CONFIG, tmp_path, gateway, tools=True) as h:
            s = h.store.create_session()
            qa.configure_session(h, s.id, "llama_cpp", "local-model", streaming=False)
            gateway.candidate = await qa.capture_target(h, s.id)
            state = h.store.reasoning_prefill_state(s.id)
            state.set_next(PrefillValue(text="Seed"))
            owner_loop = asyncio.get_running_loop()
            stopped = []

            async def stop():
                if rearm:
                    state.set_next(PrefillValue(text="New seed"))
                stopped.append(h.controller.stop_active_run())

            async def observe():
                if asyncio.get_running_loop() is owner_loop:
                    await stop()
                else:
                    await asyncio.wrap_future(
                        asyncio.run_coroutine_threadsafe(stop(), owner_loop)
                    )

            gateway.on_first_chunk = observe
            await asyncio.wait_for(
                h.controller.submit_draft("Compute 1+1", session_id=s.id), 15
            )
            assert len(posted) == 1
            assert stopped == [True]
            assert state.next_value == (
                PrefillValue(text="New seed") if rearm else None
            )
            assert state.inspect()["reservation_count"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("unknown", [False, True])
@pytest.mark.parametrize("recovering", [False, True])
async def test_explicit_refresh_updates_recovery_controls_and_reset_authority(
    tmp_path, unknown, recovering
):
    from textual.widgets import Button

    from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
    from tldw_chatbook.UI.Console_Modules.reasoning_prefill import open_editor

    invalid = {
        "reasoning_prefill": {"version": 99 if unknown else 1, "text": "Unreadable"}
    }
    valid = {"reasoning_prefill": {"version": 1, "text": "Remote", "enabled": True}}
    db = CharactersRAGDB(tmp_path / "recovery.sqlite", "recovery")
    store = ConsoleChatStore(persistence=ChatPersistenceService(db))
    s = store.create_session()
    cid = db.add_conversation(
        {"metadata": json.dumps(invalid if recovering else valid)}
    )
    s.persisted_conversation_id = cid
    store.hydrate_reasoning_prefill_pin(s.id)

    class Host(Screen):
        def _ensure_console_chat_controller(self):
            return SimpleNamespace(store=store)

    class Harness(App):
        def on_mount(self):
            self.push_screen(Host())

    try:
        async with Harness().run_test(size=(120, 40)) as pilot:
            open_editor(pilot.app.screen, session_id=s.id)
            await pilot.pause()
            modal = pilot.app.screen
            modal.query_one("#reasoning-pinned-text", TextArea).load_text("Draft")
            modal.query_one("#reasoning-next_send-text", TextArea).load_text(
                "Other draft"
            )
            db.update_conversation(
                cid,
                {"metadata": json.dumps(valid if recovering else invalid)},
                expected_version=1,
            )
            await modal._review()
            assert modal.query_one("#reasoning-pinned-text", TextArea).text == "Draft"
            assert (
                modal.query_one("#reasoning-next_send-text", TextArea).text
                == "Other draft"
            )
            assert modal._recovery is (not recovering)
            assert modal.query_one("#reasoning-pinned-save", Button).disabled is (
                not recovering
            )
            assert modal.query_one("#reasoning-pinned-clear", Button).disabled is (
                not recovering
            )
            assert modal.query_one("#reasoning-pinned-reset", Button).display is (
                not recovering
            )
            await modal._submit("pinned", "save" if recovering else "reset")
            read, _ = store.persistence.read_reasoning_prefill(cid)
            assert read.value == (PrefillValue(text="Draft") if recovering else None)
            assert store.reasoning_prefill_pin_status(s.id).save_status == "saved"
            assert (
                modal.query_one("#reasoning-next_send-text", TextArea).text
                == "Other draft"
            )
    finally:
        db.close_connection()


@pytest.mark.asyncio
async def test_dismissed_modal_rejects_delayed_durable_recovery_refresh(
    tmp_path, monkeypatch
):
    from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
    from tldw_chatbook.UI.Console_Modules.reasoning_prefill import open_editor

    db = CharactersRAGDB(tmp_path / "dismissed.sqlite", "dismissed")
    store = ConsoleChatStore(persistence=ChatPersistenceService(db))
    s = store.create_session()
    cid = db.add_conversation({"title": "Original"})
    s.persisted_conversation_id = cid
    store.hydrate_reasoning_prefill_pin(s.id)

    class Host(Screen):
        def _ensure_console_chat_controller(self):
            return SimpleNamespace(store=store)

    class Harness(App):
        def on_mount(self):
            self.push_screen(Host())

    started, release = threading.Event(), threading.Event()
    read = store.persistence.read_reasoning_prefill

    def barrier(cid):
        result = read(cid)
        started.set()
        assert release.wait(5)
        return result

    try:
        async with Harness().run_test(size=(120, 40)) as pilot:
            open_editor(pilot.app.screen, session_id=s.id)
            await pilot.pause()
            modal = pilot.app.screen
            db.update_conversation(
                cid,
                {"metadata": json.dumps({"reasoning_prefill": {"version": 99}})},
                expected_version=1,
            )
            monkeypatch.setattr(store.persistence, "read_reasoning_prefill", barrier)
            review = asyncio.create_task(modal._review())
            assert await asyncio.to_thread(started.wait, 5)
            modal.dismiss()
            await pilot.pause()
            release.set()
            await review
            assert modal._recovery is False
            assert store.reasoning_prefill_pin_status(s.id).metadata_status == "absent"
            assert store.reasoning_prefill_pin_status(s.id).conversation_version == 1
    finally:
        release.set()
        db.close_connection()
