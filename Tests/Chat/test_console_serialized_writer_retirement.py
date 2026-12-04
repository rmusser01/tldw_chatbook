"""Actual serialized Console writers release only operation-owned natives."""

import asyncio
import json
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

from Tests.Chat.test_automatic_work_lineage import _attach_runtime
from Tests.Chat.test_console_first_send_atomicity import (
    _controller,
    _stage_first_send_settings,
)
from Tests.fixtures.agent_dispatch_resources import _native_is_live
from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
from tldw_chatbook.Chat.console_chat_store import (
    ConsoleChatStore,
    ConsoleSettingsComponent,
)
from tldw_chatbook.Chat.console_context_policy import ConsoleContextPolicyOverrides
from tldw_chatbook.Chat.console_session_settings import ConsoleSessionSettings
from tldw_chatbook.Chat.console_settings_apply import (
    ConsoleSettingsAction,
    ConsoleSettingsDraftState,
    ConsoleSettingsSubmission,
    ConsoleSettingsSurface,
)
from tldw_chatbook.Chat.message_metadata import MessageMetadata
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB


pytestmark = pytest.mark.bootstrap_profile


def _writer_controller(tmp_path):
    database, store, controller, _gateway = _controller(tmp_path)
    return database, store, controller, _attach_runtime(controller)


def _roleplay_plan(store):
    submission = ConsoleSettingsSubmission(
        submission_id="native-roleplay",
        action=ConsoleSettingsAction.APPLY_TO_CHAT,
        surface=ConsoleSettingsSurface.FULL_SETTINGS,
        origin=store.capture_console_settings_origin("session-1"),
        draft=ConsoleSettingsDraftState(
            settings=ConsoleSessionSettings(
                provider="openai", model="native", streaming=False
            ),
            context_policy_overrides=ConsoleContextPolicyOverrides(),
            field_drafts=(),
            model_drafts=(),
            endpoint_draft=None,
        ),
        user_display_name_override="Native Owner",
        default_field_mask=frozenset(),
    )
    commit = store.commit_console_settings_live(submission)
    session, plan = store.prepare_session_user_display_name_override_for_commit(
        commit, submission.user_display_name_override, global_default="User"
    )
    assert session is not None and plan is not None
    assert plan.context_write is not None
    return plan


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["generation", "context", "roleplay"])
@pytest.mark.parametrize("failure", [False, True])
async def test_original_serialized_writer_retires_its_new_native_handle(
    tmp_path, monkeypatch, kind, failure
):
    database, store, controller, runtime = _writer_controller(tmp_path)
    loop = asyncio.get_running_loop()
    executor = ThreadPoolExecutor(max_workers=1)
    loop.set_default_executor(executor)
    connections, worker_threads = [], []
    try:
        assert (await controller.submit_draft("saved owner")).accepted
        source = store.persistence
        name = {
            "generation": "update_conversation_generation_settings",
            "context": "update_conversation_context_policy",
            "roleplay": "update_conversation_roleplay_context",
        }[kind]
        writer = getattr(source, name)

        def observed_writer(*args, **kwargs):
            result = writer(*args, **kwargs)
            connections.append(getattr(database._local, "conn", None))
            worker_threads.append(threading.current_thread())
            if failure:
                raise sqlite3.OperationalError("original writer failed after SQLite")
            return result

        monkeypatch.setattr(source, name, observed_writer)
        if kind == "roleplay":
            result = await store.persist_roleplay_projection_plan_serialized(
                _roleplay_plan(store)
            )
            assert result.persisted is not failure
        else:
            result = await _stage_first_send_settings(store, expected_staged=False)
            component = (
                ConsoleSettingsComponent.GENERATION_SETTINGS
                if kind == "generation"
                else ConsoleSettingsComponent.CONTEXT_POLICY
            )
            assert (component in result.failed_components) is failure
        assert len(connections) == 1
        assert connections[0] is not None
        assert worker_threads[0] is not threading.current_thread()
        assert not _native_is_live(connections[0])
        assert database.registered_connection_count() == 1
    finally:
        await runtime.dispose()
        # Retire baseline-owned leftovers only on the original single worker.
        await loop.run_in_executor(executor, database.close)
        executor.shutdown(wait=True)
        database.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["generation", "context", "roleplay"])
async def test_custom_persistence_preserves_original_unproven_native_owner(
    tmp_path, monkeypatch, kind
):
    database, store, controller, runtime = _writer_controller(tmp_path)
    loop = asyncio.get_running_loop()
    executor = ThreadPoolExecutor(max_workers=1)
    loop.set_default_executor(executor)
    connections = []
    try:
        assert (await controller.submit_draft("saved custom owner")).accepted
        source = store.persistence
        name = {
            "generation": "update_conversation_generation_settings",
            "context": "update_conversation_context_policy",
            "roleplay": "update_conversation_roleplay_context",
        }[kind]
        writer = getattr(source, name)

        def observed_writer(**kwargs):
            result = writer(**kwargs)
            connections.append(database._local.conn)
            return result

        monkeypatch.setattr(source, name, observed_writer)

        class CustomPersistence:
            @property
            def context_repository(self):
                raise RuntimeError("custom ownership metadata must not be inspected")

            def __getattr__(self, name):
                return getattr(source, name)

        store.persistence = CustomPersistence()
        if kind == "roleplay":
            plan = _roleplay_plan(store)
            assert plan.database_owner is None
            result = await store.persist_roleplay_projection_plan_serialized(plan)
            assert result.persisted
        else:
            result = await _stage_first_send_settings(store, expected_staged=False)
            assert not result.failed_components
        assert len(connections) == 1 and _native_is_live(connections[0])
    finally:
        await runtime.dispose()
        await loop.run_in_executor(executor, database.close)
        executor.shutdown(wait=True)
        database.close()


@pytest.mark.asyncio
async def test_serialized_roleplay_preserves_memory_native_contract(tmp_path):
    database, store, controller, runtime = _writer_controller(tmp_path)
    memory = CharactersRAGDB(":memory:", client_id="memory")
    loop = asyncio.get_running_loop()
    executor = ThreadPoolExecutor(max_workers=1)
    loop.set_default_executor(executor)
    connections = []
    try:
        assert (await controller.submit_draft("saved memory control")).accepted
        plan = _roleplay_plan(store)

        def memory_writer(**_kwargs):
            connection = memory.get_connection()
            connections.append(connection)
            return connection.execute("SELECT 1").fetchone()[0] == 1

        plan = replace(
            plan,
            database_owner=memory,
            context_write=replace(plan.context_write, writer=memory_writer),
        )
        result = await store.persist_roleplay_projection_plan_serialized(plan)
        assert result.persisted
        assert len(connections) == 1 and _native_is_live(connections[0])
    finally:
        await runtime.dispose()
        await loop.run_in_executor(executor, memory.close)
        executor.shutdown(wait=True)
        memory.close()
        database.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("failed_writer", [None, "system", "message"])
async def test_materialized_system_and_greeting_plan_retains_native_source_through_rebase(
    tmp_path, monkeypatch, failed_writer
):
    database = CharactersRAGDB(
        tmp_path / "materialized.sqlite", client_id="materialized"
    )
    source = ChatPersistenceService(database)
    loop = asyncio.get_running_loop()
    executor = ThreadPoolExecutor(max_workers=1)
    loop.set_default_executor(executor)
    natives = []
    try:
        conversation_id = source.create_conversation(system_prompt="Speak with User.")
        assert source.update_conversation_roleplay_context(
            conversation_id=conversation_id,
            user_name_override=None,
            character_system_template="Speak with {{user}}.",
            character_name_snapshot="Character",
        )
        metadata = MessageMetadata(
            template_kind="character_greeting", template_source="Hello {{user}}."
        )
        message_id = source.create_message(
            conversation_id=conversation_id,
            sender="assistant",
            content="Hello User.",
            metadata_json=metadata.to_json(),
        )
        store = ConsoleChatStore(persistence=source)
        session = store.create_session(
            settings=ConsoleSessionSettings(
                provider="llama_cpp", system_prompt="Speak with User."
            ),
            assistant_kind="character",
            character_name="Character",
        )
        session.persisted_conversation_id = conversation_id
        session.character_system_template = "Speak with {{user}}."
        greeting = store.append_message(
            session.id,
            role=ConsoleMessageRole.ASSISTANT,
            content="Hello User.",
            persist=False,
            metadata=metadata,
        )
        store._nodes_by_session[session.id][
            greeting.id
        ].persisted_message_id = message_id
        for kind, name in (
            ("system", "update_conversation_system_prompt"),
            ("message", "update_message_content"),
        ):
            original = getattr(source, name)

            def observed_writer(*args, callback=original, component=kind, **kwargs):
                result = callback(*args, **kwargs)
                natives.append(database._local.conn)
                if failed_writer == component:
                    raise sqlite3.OperationalError(
                        "materialized writer failed after SQLite"
                    )
                return result

            monkeypatch.setattr(source, name, observed_writer)
        plan = store.prepare_session_roleplay_projection_refresh(
            session.id, global_default="Reader"
        )
        assert plan.system_prompt_write is not None and len(plan.message_writes) == 1
        assert plan.database_owner is database
        assert (
            store.rebase_roleplay_projection_plan_sync(plan).database_owner is database
        )
        result = await store.persist_roleplay_projection_plan_serialized(plan)
        assert result.persisted is (failed_writer is None)
        assert (
            database.get_conversation_by_id(conversation_id)["system_prompt"]
            == "Speak with Reader."
        )
        assert database.get_message_by_id(message_id)["content"] == "Hello Reader."
        assert natives and all(not _native_is_live(native) for native in natives)
        assert database.registered_connection_count() == 1
        store.accept_roleplay_projection_persistence_result(result)
    finally:
        await loop.run_in_executor(executor, database.close)
        executor.shutdown(wait=True)
        database.close()


@pytest.mark.asyncio
async def test_frozen_roleplay_writes_and_retires_original_owner_after_source_swap(
    tmp_path, monkeypatch
):
    database, store, controller, runtime = _writer_controller(tmp_path)
    replacement = CharactersRAGDB(
        tmp_path / "replacement.sqlite", client_id="replacement"
    )
    replacement_native = replacement.get_connection()
    loop = asyncio.get_running_loop()
    executor = ThreadPoolExecutor(max_workers=1)
    loop.set_default_executor(executor)
    connections = []
    try:
        assert (await controller.submit_draft("saved old owner")).accepted
        writer = store.persistence.update_conversation_roleplay_context

        def observed_writer(**kwargs):
            result = writer(**kwargs)
            connections.append(database._local.conn)
            return result

        monkeypatch.setattr(
            store.persistence, "update_conversation_roleplay_context", observed_writer
        )
        plan = _roleplay_plan(store)
        store.persistence = ChatPersistenceService(replacement)
        result = await store.persist_roleplay_projection_plan_serialized(plan)
        assert result.persisted
        conversation = database.get_conversation_by_id(plan.persisted_conversation_id)
        assert (
            json.loads(conversation["metadata"])["console_roleplay_context"][
                "user_name_override"
            ]
            == "Native Owner"
        )
        assert (
            replacement.get_conversation_by_id(plan.persisted_conversation_id) is None
        )
        assert replacement_native.execute("SELECT 1").fetchone()[0] == 1
        assert len(connections) == 1 and not _native_is_live(connections[0])
    finally:
        await runtime.dispose()
        await loop.run_in_executor(executor, database.close)
        executor.shutdown(wait=True)
        replacement.close()
        database.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["generation", "context", "roleplay"])
async def test_serialized_writer_preserves_preexisting_worker_borrower(tmp_path, kind):
    database, store, controller, runtime = _writer_controller(tmp_path)
    loop = asyncio.get_running_loop()
    executor = ThreadPoolExecutor(max_workers=1)
    loop.set_default_executor(executor)
    try:
        assert (await controller.submit_draft("saved borrowed owner")).accepted
        native = await loop.run_in_executor(executor, database.get_connection)
        if kind == "roleplay":
            result = await store.persist_roleplay_projection_plan_serialized(
                _roleplay_plan(store)
            )
            assert result.persisted
        else:
            result = await _stage_first_send_settings(store, expected_staged=False)
            assert not result.failed_components
        assert _native_is_live(native)
        assert database.registered_connection_count() == 2
        assert await loop.run_in_executor(
            executor, lambda: database.get_connection() is native
        )
    finally:
        await runtime.dispose()
        await loop.run_in_executor(executor, database.close)
        executor.shutdown(wait=True)
        database.close()


@pytest.mark.asyncio
async def test_cancelled_roleplay_waits_for_original_callback_and_native_retirement(
    tmp_path, monkeypatch
):
    database, store, controller, runtime = _writer_controller(tmp_path)
    loop = asyncio.get_running_loop()
    executor = ThreadPoolExecutor(max_workers=1)
    loop.set_default_executor(executor)
    entered, release = asyncio.Event(), threading.Event()
    connections = []
    pending = None
    try:
        assert (await controller.submit_draft("saved cancelled owner")).accepted
        writer = store.persistence.update_conversation_roleplay_context

        def held_writer(**kwargs):
            result = writer(**kwargs)
            connections.append(database._local.conn)
            loop.call_soon_threadsafe(entered.set)
            assert release.wait(5)
            return result

        monkeypatch.setattr(
            store.persistence, "update_conversation_roleplay_context", held_writer
        )
        pending = asyncio.create_task(
            store.persist_roleplay_projection_plan_serialized(_roleplay_plan(store))
        )
        await asyncio.wait_for(entered.wait(), 5)
        pending.cancel()
        await asyncio.sleep(0)
        pending.cancel()
        done, _ = await asyncio.wait({pending}, timeout=0.05)
        assert not done
        assert _native_is_live(connections[0])
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await pending
        assert not _native_is_live(connections[0])
        assert not store._roleplay_persistence_locks
    finally:
        release.set()
        if pending is not None:
            await asyncio.gather(pending, return_exceptions=True)
        await runtime.dispose()
        await loop.run_in_executor(executor, database.close)
        executor.shutdown(wait=True)
        database.close()
