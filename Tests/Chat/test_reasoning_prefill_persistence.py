"""Real SQLite ownership and recovery of authored reasoning pins."""

import json

import pytest

from tldw_chatbook.Chat.reasoning_prefill import PrefillValidationError, PrefillValue
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB, ConflictError


@pytest.fixture
def database(tmp_path):
    db = CharactersRAGDB(tmp_path / "pins.db", client_id="pin-test")
    yield db
    db.close_connection()


def repository(db):
    from tldw_chatbook.Chat.reasoning_prefill_persistence import (
        ReasoningPrefillRepository,
    )

    return ReasoningPrefillRepository(db)


def test_disabled_pin_round_trips_without_erasing_sibling_metadata(database):
    cid = database.add_conversation(
        {"metadata": json.dumps({"active_dictionaries": [7]})}
    )
    row = database.get_conversation_by_id(cid)
    repo = repository(database)
    value = PrefillValue(text="  AUTHORED-CANARY\n", enabled=False)
    version = repo.write(cid, value, expected_version=row["version"])
    read, observed = repo.read(cid)
    assert read.value == value
    assert version == observed == row["version"] + 1
    assert json.loads(database.get_conversation_by_id(cid)["metadata"])[
        "active_dictionaries"
    ] == [7]
    with pytest.raises(ConflictError):
        repo.write(cid, None, expected_version=row["version"])
    assert repo.read(cid)[0].value == value


@pytest.mark.parametrize(
    "owned", [{"version": 99, "text": "PRIVATE"}, {"version": 1, "text": "PRIVATE"}]
)
def test_unknown_or_invalid_pin_requires_explicit_reset(database, owned):
    raw = json.dumps({"sibling": 7, "reasoning_prefill": owned})
    cid = database.add_conversation({"metadata": raw})
    repo = repository(database)
    read, version = repo.read(cid)
    assert read.status in {"unknown", "invalid"}
    with pytest.raises(PrefillValidationError):
        repo.write(cid, None, expected_version=version)
    assert json.loads(database.get_conversation_by_id(cid)["metadata"]) == json.loads(
        raw
    )
    repo.reset(cid, expected_version=version)
    assert json.loads(database.get_conversation_by_id(cid)["metadata"]) == {
        "sibling": 7,
        "reasoning_prefill_configured_version": 1,
    }


def test_unreadable_outer_metadata_cannot_be_reset(database):
    cid = database.add_conversation({"title": "Broken"})
    database.update_conversation(cid, {"metadata": '{"broken":'}, expected_version=1)
    repo = repository(database)
    with pytest.raises(PrefillValidationError):
        repo.read(cid)
    with pytest.raises(PrefillValidationError):
        repo.reset(cid, expected_version=2)
    assert database.get_conversation_by_id(cid)["metadata"] == '{"broken":'


async def test_store_owns_canonical_live_state_outside_session_snapshot(database):
    from dataclasses import fields

    from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
    from tldw_chatbook.Chat.console_session_settings import ConsoleSessionSettings
    from tldw_chatbook.Chat.reasoning_prefill_state import ReasoningPrefillState

    store = ConsoleChatStore(persistence=ChatPersistenceService(database))
    session = store.create_session(
        ephemeral=True,
        settings=ConsoleSessionSettings(provider="openai", model="model"),
    )
    state = store.reasoning_prefill_state(session.id)
    assert isinstance(state, ReasoningPrefillState)
    state.set_next(PrefillValue(text="NEXT-PRIVATE-CANARY"))
    state.reserve("accepted")
    await store.save_reasoning_prefill_pin(
        session.id, PrefillValue(text="PIN-PRIVATE-CANARY", enabled=False)
    )
    assert "PRIVATE-CANARY" not in repr(
        {field.name: getattr(session, field.name) for field in fields(session)}
    )
    assert state.pinned_value.enabled is False
    from dataclasses import asdict

    fork_configuration = asdict(store._fork_configuration_snapshot(session))
    assert "reasoning_prefill" not in repr(fork_configuration)
    assert "PRIVATE-CANARY" not in repr(fork_configuration)
    child = store.create_session(ephemeral=True)
    assert store.reasoning_prefill_state(child.id).pinned_value is None
    store.close_session(session.id)
    assert session.id not in store._reasoning_prefill_states


async def test_temporary_pin_ignores_a_conversation_id_used_for_transforms(database):
    from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore

    cid = database.add_conversation({"title": "Transform source"})
    store = ConsoleChatStore(persistence=ChatPersistenceService(database))
    session = store.create_session(ephemeral=True)
    session.persisted_conversation_id = cid
    state = store.reasoning_prefill_state(session.id)
    pin = PrefillValue(text="Temporary")
    status = await store.save_reasoning_prefill_pin(session.id, pin)
    assert status.save_status == "staged"
    store.hydrate_reasoning_prefill_pin(session.id)
    await store.refresh_reasoning_prefill_pin(
        session.id, expected_revision=state.editor_revision, origin_current=lambda: True
    )
    assert state.pinned_value == pin
    assert repository(database).read(cid)[0].value is None


async def test_in_memory_editor_save_and_refresh_use_the_conversation_connection():
    from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore

    db = CharactersRAGDB(":memory:", client_id="pin-owner")
    try:
        store = ConsoleChatStore(persistence=ChatPersistenceService(db))
        session = store.create_session()
        assert not store.needs_reasoning_prefill_admission(session.id)
        cid = db.add_conversation({"title": "Local pin"})
        session.persisted_conversation_id = cid
        assert store.needs_reasoning_prefill_admission(session.id)
        value = PrefillValue(text="initial")
        saved = await store.save_reasoning_prefill_pin(session.id, value)
        assert saved.save_status == "saved"
        assert repository(db).read(cid)[0].value == value
        changed = PrefillValue(text="updated", enabled=False)
        repository(db).write(cid, changed, expected_version=saved.conversation_version)
        state = store.reasoning_prefill_state(session.id)
        await store.refresh_reasoning_prefill_pin(
            session.id,
            expected_revision=state.editor_revision,
            origin_current=lambda: True,
        )
        assert state.pinned_value == changed
    finally:
        db.close_connection()


async def test_durable_store_save_hydrates_and_rejects_stale_version(database):
    from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore

    store = ConsoleChatStore(persistence=ChatPersistenceService(database))
    session = store.create_session()
    cid = database.add_conversation({"title": "Resume"})
    session.persisted_conversation_id = cid
    store.hydrate_reasoning_prefill_pin(session.id)
    await store.save_reasoning_prefill_pin(
        session.id, PrefillValue(text=" durable\n", enabled=False)
    )
    assert repository(database).read(cid)[0].value.text == " durable\n"
    database.update_conversation(cid, {"title": "Sibling change"}, expected_version=2)
    with pytest.raises(ConflictError):
        await store.save_reasoning_prefill_pin(
            session.id, PrefillValue(text="New draft")
        )
    assert store.reasoning_prefill_state(session.id).pinned_value.text == "New draft"
    assert repository(database).read(cid)[0].value.text == " durable\n"
    store.hydrate_reasoning_prefill_pin(session.id)
    assert store.reasoning_prefill_state(session.id).pinned_value.text == " durable\n"


async def test_unsupported_persistent_backend_refuses_pin_before_live_mutation():
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
    from tldw_chatbook.Chat.reasoning_prefill_persistence import PrefillUnavailableError

    store = ConsoleChatStore()
    session = store.create_session(runtime_backend="server")
    session.persisted_conversation_id = "remote"
    with pytest.raises(PrefillUnavailableError):
        await store.save_reasoning_prefill_pin(
            session.id, PrefillValue(text="not accepted")
        )
    assert store.reasoning_prefill_state(session.id).pinned_value is None


def test_lossless_conversation_export_import_preserves_disabled_pin(database, tmp_path):
    import io

    from tldw_chatbook.Character_Chat.Character_Chat_Lib import (
        load_chat_history_from_file_and_save_to_db,
    )
    from tldw_chatbook.Chat.Chat_Functions import generate_chat_history_content

    cid = database.add_conversation({"title": "Portable"})
    value = PrefillValue(text="  EXCHANGE-SEED-CANARY\n", enabled=False)
    repository(database).write(cid, value, expected_version=1)
    exported, _ = generate_chat_history_content(
        [{"role": "assistant", "content": "Visible answer"}],
        cid,
        None,
        db_instance=database,
    )
    target = CharactersRAGDB(tmp_path / "import.db", client_id="import")
    try:
        imported, _ = load_chat_history_from_file_and_save_to_db(
            target, io.StringIO(exported)
        )
        assert imported is not None
        assert repository(target).read(imported)[0].value == value
    finally:
        target.close_connection()


@pytest.mark.parametrize("as_object", [True, False], ids=["object", "json"])
def test_lossless_import_keeps_only_owned_pin_metadata(database, as_object):
    import io

    from tldw_chatbook.Character_Chat.Character_Chat_Lib import (
        load_chat_history_from_file_and_save_to_db,
    )

    pin = {"version": 1, "text": "  Private input\n", "enabled": False}
    metadata = {"reasoning_prefill": pin, "pinned_response_prefill": "unrelated"}
    document = {
        "format": "tldw_chat_history",
        "format_version": 1,
        "conversation_name": "Portable",
        "history": [{"role": "assistant", "content": "answer"}],
        "metadata": metadata if as_object else json.dumps(metadata),
    }
    imported, _ = load_chat_history_from_file_and_save_to_db(
        database, io.StringIO(json.dumps(document))
    )
    assert imported is not None
    assert json.loads(database.get_conversation_by_id(imported)["metadata"]) == {
        "reasoning_prefill": pin,
        "reasoning_prefill_configured_version": 1,
    }


@pytest.mark.parametrize(
    "metadata",
    [
        '{"reasoning_prefill":{"version":99,"text":"SECRET-CANARY"}}',
        '{"reasoning_prefill":{"version":1,"text":"SECRET-CANARY","text":"accepted","enabled":true}}',
    ],
)
def test_lossless_import_invalid_metadata_rejected_before_write(database, metadata):
    import io

    from tldw_chatbook.Character_Chat.Character_Chat_Lib import (
        load_chat_history_from_file_and_save_to_db,
    )

    document = {
        "format": "tldw_chat_history",
        "format_version": 1,
        "conversation_name": "Rejected",
        "history": [{"role": "assistant", "content": "answer"}],
        "metadata": metadata,
    }
    before = database.get_connection().total_changes
    result = load_chat_history_from_file_and_save_to_db(
        database, io.StringIO(json.dumps(document))
    )
    assert result == (None, None)
    assert database.get_connection().total_changes == before


@pytest.mark.parametrize("ephemeral", [False, True])
async def test_first_persistence_and_promotion_keep_disabled_pin_but_not_next(
    database, ephemeral
):
    from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore

    store = ConsoleChatStore(persistence=ChatPersistenceService(database))
    session = store.create_session(ephemeral=ephemeral)
    value = PrefillValue(text="  PROMOTION-PIN-CANARY\n", enabled=False)
    await store.save_reasoning_prefill_pin(session.id, value)
    store.reasoning_prefill_state(session.id).set_next(
        PrefillValue(text="NEXT-NONDURABLE-CANARY")
    )
    cid = (
        store.promote_ephemeral_session(session.id)
        if ephemeral
        else store.persist_session_if_needed(session.id)
    )
    assert cid is not None
    assert repository(database).read(cid)[0].value == value
    assert store.reasoning_prefill_pin_status(session.id).save_status == "saved"
    rows = (
        database.get_connection()
        .execute("SELECT metadata FROM conversations")
        .fetchall()
    )
    assert "NEXT-NONDURABLE-CANARY" not in repr([tuple(row) for row in rows])
    store.restore_state(sessions=[session])
    assert store.reasoning_prefill_state(session.id).next_value is None
    assert store.reasoning_prefill_state(session.id).pinned_value == value


@pytest.mark.parametrize("advertisement", [True, False, 2, "1", None])
async def test_only_exact_integer_backend_version_authorizes_pin(
    database, advertisement
):
    from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
    from tldw_chatbook.Chat.reasoning_prefill_persistence import PrefillUnavailableError

    persistence = ChatPersistenceService(database)
    persistence.supports_reasoning_prefill_version = advertisement
    store = ConsoleChatStore(persistence=persistence)
    session = store.create_session()
    with pytest.raises(PrefillUnavailableError):
        await store.save_reasoning_prefill_pin(session.id, PrefillValue(text="PRIVATE"))


def test_db_failure_becomes_content_free_error_and_rolls_back(database, monkeypatch):
    cid = database.add_conversation({"title": "Failure"})

    def fail(*args, **kwargs):
        raise RuntimeError("PRIVATE-FAILURE-CANARY")

    monkeypatch.setattr(database, "update_conversation", fail)
    with pytest.raises(Exception) as caught:
        repository(database).write(cid, PrefillValue(text="valid"), expected_version=1)
    assert "PRIVATE-FAILURE-CANARY" not in str(caught.value)
    assert caught.value.__context__ is None
    assert database.get_conversation_by_id(cid)["version"] == 1


async def test_async_save_keeps_owner_loop_responsive_and_newer_draft(
    database, monkeypatch
):
    import asyncio
    from threading import Event

    from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore

    persistence = ChatPersistenceService(database)
    store = ConsoleChatStore(persistence=persistence)
    session = store.create_session()
    session.persisted_conversation_id = database.add_conversation(
        {"title": "Async owner"}
    )
    store.hydrate_reasoning_prefill_pin(session.id)
    started, release = Event(), Event()
    original = persistence.write_reasoning_prefill

    def slow(*args, **kwargs):
        started.set()
        assert release.wait(5)
        return original(*args, **kwargs)

    monkeypatch.setattr(persistence, "write_reasoning_prefill", slow)
    pending = asyncio.create_task(
        store.save_reasoning_prefill_pin(session.id, PrefillValue(text="OLD-ASYNC"))
    )
    try:
        assert await asyncio.to_thread(started.wait, 3)
        state = store.reasoning_prefill_state(session.id)
        state.set_pinned(PrefillValue(text="NEW-DRAFT"))
    finally:
        release.set()
    result = await pending
    assert result.save_status != "saved"
    assert state.pinned_value.text == "NEW-DRAFT"
    assert (
        repository(database).read(session.persisted_conversation_id)[0].value.text
        == "OLD-ASYNC"
    )


@pytest.mark.parametrize("marker", [True, "1", 2, None])
def test_configured_marker_is_strict_and_requires_explicit_reset(database, marker):
    cid = database.add_conversation(
        {
            "metadata": json.dumps(
                {"sibling": 7, "reasoning_prefill_configured_version": marker}
            )
        }
    )
    repo = repository(database)
    assert repo.read(cid)[0].status in {"invalid", "unknown"}
    with pytest.raises(PrefillValidationError):
        repo.write(cid, PrefillValue(text="replacement"), expected_version=1)
    repo.reset(cid, expected_version=1)
    assert json.loads(database.get_conversation_by_id(cid)["metadata"]) == {
        "sibling": 7,
        "reasoning_prefill_configured_version": 1,
    }


def test_answer_prefill_write_blocks_fork_until_durable_completion(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from Tests.Chat.test_console_chat_fork import _fork_store

    store, persistence, session, _, _, _, selected, _ = _fork_store(durable=True)
    entered, release = Event(), Event()

    def blocked_write(**kwargs):
        entered.set()
        assert release.wait(5)
        return True

    monkeypatch.setattr(
        persistence, "update_conversation_pinned_prefill", blocked_write, raising=False
    )
    with ThreadPoolExecutor(max_workers=1) as executor:
        mutation = executor.submit(
            store.set_session_pinned_prefill, session.id, "After"
        )
        try:
            assert entered.wait(5)
            assert store.fork_eligibility(selected.id).eligible is False
        finally:
            release.set()
        assert mutation.result(timeout=5)[1] is True
    assert session.settings.pinned_prefill == "After"
    assert session.id not in store._fork_source_transitions
    assert store.fork_eligibility(selected.id).eligible is True
