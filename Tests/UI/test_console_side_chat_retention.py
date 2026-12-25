"""Explicit side-answer transfers use their original Notes or composer destination."""

import asyncio
from dataclasses import replace
from types import SimpleNamespace

import pytest
from textual.app import App, ComposeResult

from Tests.UI.test_console_trace_copy import trace_controller
from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
from tldw_chatbook.UI.Console_Modules.side_chat_retention import (
    SideChatRetention,
)
from tldw_chatbook.Widgets.Console.console_composer_bar import ConsoleComposerBar


def host(*, ephemeral=False):
    store = ConsoleChatStore()
    session = store.create_session(title="Original", ephemeral=ephemeral)
    database = SimpleNamespace(db_path_str="/original")
    local = SimpleNamespace(unified_db_template=database, _db_instances={})
    service = SimpleNamespace(local_notes_service=local, save_note=lambda **_: None)
    opened, writes = [], []
    app = SimpleNamespace(notes_scope_service=service, current_runtime_backend="local")
    message = SimpleNamespace(
        _console_notes_owner_id=lambda: "owner",
        open_console_selection_note=lambda saved, **_: opened.append(saved) or True,
    )

    async def save(title, content, _conversation_id):
        writes.append((title, content))
        return "created-note"

    controller, _, _, notices = trace_controller(store, save_selection_note=save)
    controller._run_worker = lambda work, **_: SimpleNamespace(wait=lambda: work)
    screen = SimpleNamespace(
        app=SimpleNamespace(),
        app_instance=app,
        is_mounted=True,
        _console_chat_store=store,
        _console_visible_draft_session_id=session.id,
        _console_composer_or_none=lambda: None,
        _review_selection=controller,
        _message=message,
        notify=lambda text, **_: notices.append(text),
    )
    screen.app.screen = screen
    return screen, store, session, writes, opened


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["create-note", "create-and-go"])
@pytest.mark.parametrize("partial", [False, True])
async def test_exact_answer_uses_selection_writer_then_only_go_opens_saved_id(
    action, partial
):
    screen, store, session, writes, opened = host()
    store.append_message(
        session.id, role=ConsoleMessageRole.USER, content="Private parent context"
    )
    origin = SideChatRetention(screen)
    answer = "  λ\n" + "retained text  " * 400 + "\n"
    assert await origin.retain(action, answer, partial, lambda: True)
    title, body = writes.pop()
    assert title == "λ"
    label = "Side question answer (partial)" if partial else "Side question answer"
    assert body.startswith(answer + f"\n\n— {label}, Original, ")
    assert "Private parent context" not in body
    assert not opened
    origin.open_saved_note()
    origin.open_saved_note()
    assert opened == (["created-note"] if action == "create-and-go" else [])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    [
        "close",
        "away-back",
        "branch",
        "workspace",
        "binding",
        "account",
        "source",
        "modal",
        "temporary",
        "notes-owner",
        "notes-db",
        "service",
    ],
)
async def test_refusals_never_substitute_a_destination(change):
    screen, store, session, writes, opened = host(ephemeral=(change == "temporary"))
    a = store.append_message(session.id, role=ConsoleMessageRole.USER, content="turn")
    store.append_message(session.id, role=ConsoleMessageRole.ASSISTANT, content="reply")
    origin = SideChatRetention(screen)
    if change == "close":
        store.close_session(session.id)
    elif change == "away-back":
        store.create_session()
        store.switch_session(session.id)
    elif change == "branch":
        store.set_active_leaf(session.id, a.id)
    elif change == "workspace":
        session.workspace_id = "different"
    elif change == "binding":
        session.conversation_binding_revision += 1
    elif change == "account":
        store.sync_v2_authenticated_principal_id = "new"
    elif change == "source":
        screen.app_instance.current_runtime_backend = "server"
    elif change == "notes-owner":
        screen._message._console_notes_owner_id = lambda: "other"
    elif change == "notes-db":
        screen.app_instance.notes_scope_service.local_notes_service.unified_db_template.db_path_str = "/other"
    elif change == "service":
        screen.app_instance.notes_scope_service = None
    with pytest.raises(ValueError, match="chat|Notes|temporary|Temporary|answer"):
        await origin.retain(
            "create-and-go", "only answer", False, lambda: change != "modal"
        )
    origin.open_saved_note()
    assert writes == opened == []


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["chat", "notes", "durable-delete"])
async def test_save_waits_for_persistence_and_late_success_cannot_navigate(change):
    screen, store, session, writes, opened = host()
    if change == "durable-delete":
        session.persisted_conversation_id = "saved-parent"
        store.persistence = SimpleNamespace(get_conversation_version=lambda _id: 1)
    entered, released = asyncio.Event(), asyncio.Event()

    async def slow_save(title, content, _conversation_id):
        writes.append(content)
        entered.set()
        await released.wait()
        return "saved-to-original"

    screen._review_selection._save_selection_note = slow_save
    origin = SideChatRetention(screen)
    saving = asyncio.create_task(
        origin.retain("create-and-go", "exact", False, lambda: True)
    )
    await asyncio.wait_for(entered.wait(), 2)
    assert not saving.done()
    with pytest.raises(ValueError):
        await origin.retain("create-note", "exact", False, lambda: True)
    if change == "chat":
        store.create_session()
    elif change == "notes":
        screen.app_instance.notes_scope_service = None
    else:
        store.persistence.get_conversation_version = lambda _id: None
    released.set()
    await saving
    origin.open_saved_note()
    assert len(writes) == 1 and opened == []


@pytest.mark.asyncio
async def test_changed_provider_path_on_same_host_refuses_retention():
    from tldw_chatbook.Chat.console_library_destination import (
        resolve_console_destination,
    )
    from tldw_chatbook.Chat.console_provider_gateway import ConsoleProviderResolution

    screen, _, session, writes, opened = host()
    resolution = ConsoleProviderResolution(
        provider="openai",
        model="test-model",
        ready=True,
        base_url="https://proxy.example/first/v1",
        execution_key="openai",
    )
    original = resolve_console_destination(resolution)
    changed = resolve_console_destination(
        replace(resolution, base_url="https://proxy.example/second/v1")
    )
    assert original.endpoint_identity == changed.endpoint_identity
    assert (
        original.history_disclosure_fingerprint
        != changed.history_disclosure_fingerprint
    )
    session.library_destination_runtime = replace(
        session.library_destination_runtime, resolved_destination=original
    )
    origin = SideChatRetention(screen)

    session.library_destination_runtime = replace(
        session.library_destination_runtime, resolved_destination=changed
    )

    with pytest.raises(ValueError, match="context changed"):
        await origin.retain("create-note", "side answer", False, lambda: True)
    assert writes == opened == []


@pytest.mark.asyncio
async def test_failed_persistence_can_retry_and_never_hands_off():
    screen, _, _, _, opened = host()
    origin = SideChatRetention(screen)
    save = screen._review_selection._save_selection_note

    async def fail(*_args):
        raise OSError("disk full")

    screen._review_selection._save_selection_note = fail
    with pytest.raises(ValueError, match="could not be saved"):
        await origin.retain("create-and-go", "exact", False, lambda: True)
    origin.open_saved_note()
    assert not opened
    screen._review_selection._save_selection_note = save
    assert await origin.retain("create-and-go", "exact", False, lambda: True)
    screen.app_instance.notes_scope_service = None
    origin.open_saved_note()
    assert not opened


class ComposerApp(App):
    def compose(self) -> ComposeResult:
        yield ConsoleComposerBar(
            id="console-native-composer", paste_collapse_threshold=30
        )


@pytest.mark.asyncio
async def test_append_to_mounted_parent_draft_preserves_selection_contents_segments_and_undo():
    from tldw_chatbook.UI.Screens.chat_screen import ChatScreen

    screen, store, session, _, _ = host()
    app = ComposerApp()
    async with app.run_test():
        composer = app.query_one(ConsoleComposerBar)
        screen.query_one = app.query_one
        screen._sync_console_command_popup = lambda: None
        screen._console_composer_or_none = lambda: composer
        screen._insert_prompt_text_into_composer = lambda text, **kwargs: (
            ChatScreen._insert_prompt_text_into_composer(screen, text, **kwargs)
        )
        composer.insert_text("my draft")
        composer.insert_file_segment("the inline file", "notes.txt")
        composer.insert_text_as_paste("long paste " * 6)
        composer.select_all_draft()
        before = composer.draft_text()
        segments = composer.capture_draft_snapshot().segments
        origin = SideChatRetention(screen)
        assert await origin.retain("add-to-draft", " use this\n", True, lambda: True)
        assert composer.draft_text() == before + "\n[Partial side answer]\n use this\n"
        assert composer.capture_draft_snapshot().segments[: len(segments)] == segments
        assert composer.undo() and composer.draft_text() == before
        screen._console_visible_draft_session_id = "different"
        with pytest.raises(ValueError, match="draft"):
            await origin.retain("add-to-draft", "another", False, lambda: True)
        assert composer.draft_text() == before
        assert store.messages_for_session(session.id) == []


def test_linear_parent_streaming_keeps_origin_current():
    screen, store, session, _, _ = host()
    store.append_message(session.id, role=ConsoleMessageRole.USER, content="question")
    answer = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content=""
    )
    origin = SideChatRetention(screen)
    store.append_stream_chunk(answer.id, "still answering")
    assert origin.origin_is_current()


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_real_console_worker_writes_answer_then_navigates_by_sqlite_note_id(
    tmp_path,
):
    from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
    from tldw_chatbook.Constants import LIBRARY_NAV_CONTEXT_NOTE_ID
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
    from tldw_chatbook.Notes.Notes_Library import NotesInteropService
    from tldw_chatbook.Notes.notes_scope_service import NotesScopeService
    from tldw_chatbook.UI.Console_Modules.message import ConsoleMessageController

    screen, store, session, _, events = host()
    app = ComposerApp()
    database = CharactersRAGDB(str(tmp_path / "notes.db"), "owner")
    store.persistence = ChatPersistenceService(database)
    local = NotesInteropService(tmp_path, "owner", global_db_to_use=database)
    screen.app_instance.notes_scope_service = NotesScopeService(local, None)
    screen.app_instance.post_message = lambda event: events.append(event) or True
    message = screen._message
    message.app_instance = screen.app_instance
    message._ensure_console_chat_store = lambda: store
    message._screen = screen
    message.open_console_selection_note = lambda note_id, **options: (
        ConsoleMessageController.open_console_selection_note(
            message, note_id, **options
        )
    )
    screen._review_selection._save_selection_note = lambda *args: (
        ConsoleMessageController.save_console_selection_note(message, *args)
    )
    try:
        async with app.run_test():
            screen._review_selection._run_worker = app.screen.run_worker
            retention = SideChatRetention(screen)
            # The first durable ID can arrive after the side question opens.
            session.persisted_conversation_id = database.add_conversation(
                {"title": "Original"}
            )
            answer = "  Answer\nλ\n"
            assert await retention.retain("create-and-go", answer, True, lambda: True)
            assert not events
            retention.open_saved_note()
            note_id = events.pop().screen_context[LIBRARY_NAV_CONTEXT_NOTE_ID]
            note = database.get_note_by_id(note_id)
            assert note["content"].startswith(
                answer + "\n\n— Side question answer (partial), Original, "
            )
            conversation_id = session.persisted_conversation_id
            assert {
                row["keyword"] for row in database.get_keywords_for_note(note_id)
            } == {"console", f"conversation:{conversation_id}"}
            database.soft_delete_conversation(conversation_id, expected_version=1)
            for action in ("create-note", "add-to-draft"):
                with pytest.raises(ValueError, match="originating chat"):
                    await retention.retain(action, "deleted", False, lambda: True)
            assert len(database.list_notes(limit=10)) == 1
    finally:
        local.close_all_user_connections()
        database.close()
