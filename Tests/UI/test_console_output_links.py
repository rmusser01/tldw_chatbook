"""Console saves record the conversation and saved reply they came from (TASK-38935).

Real screen, chat store and controller, ChaChaNotes database, Notes service and
Chatbook registry; only the provider and the note receipt dialog are replaced.
"""

import asyncio
from types import SimpleNamespace

import pytest

from Tests.Chat.test_console_note_span_actions import NoteSummaryGateway
from Tests.UI.app_factory import _build_test_app
from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
from tldw_chatbook.Chat.console_chat_controller import (
    ConsoleChatController,
    ConsoleNoteDraft,
)
from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
from tldw_chatbook.Chat.console_chat_store import CONSOLE_GLOBAL_WORKSPACE_ID
from tldw_chatbook.Chatbooks.local_chatbook_service import LocalChatbookService
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.Notes.Notes_Library import NotesInteropService
from tldw_chatbook.Notes.notes_scope_service import NotesScopeService
from tldw_chatbook.UI.Console_Modules.review_selection import SideAnswerNoteSource
from tldw_chatbook.UI.Screens.chat_screen import ChatScreen

pytestmark = pytest.mark.bootstrap_profile

MESSAGE_NOTE_ACTIONS = [
    "capture-note",
    "save-as-note",
    "summarize-note",
    "save-transcript-note",
]
#: Notes about the chat up to a message; their body starts with its origin.
SPAN_NOTE_ACTIONS = ["summarize-note", "save-transcript-note"]


@pytest.fixture
def console(tmp_path):
    """A Console screen whose chats, notes and artifacts use real storage."""
    db = CharactersRAGDB(str(tmp_path / "chacha.sqlite"), "links-test")
    notes = NotesInteropService(tmp_path, "links-test", global_db_to_use=db)
    app = _build_test_app()
    app.notes_user_id = "links-test"
    app.notes_scope_service = NotesScopeService(notes, None)
    app.local_chatbook_service = LocalChatbookService(
        registry_path=tmp_path / "chatbooks.json"
    )
    screen = ChatScreen(app)
    store = screen._ensure_console_chat_store()
    store.persistence = ChatPersistenceService(db)
    jobs = []

    def run_worker(work, **_kwargs):
        jobs.append(asyncio.ensure_future(work))
        return SimpleNamespace(cancel=lambda: None)

    screen.run_worker = run_worker
    # The review-selection toasts go through the screen, which is not mounted.
    screen.notify = lambda *_args, **_kwargs: None

    async def skip_receipt(_note_id, **_kwargs):
        return None

    screen._message._offer_captured_note_handoff = skip_receipt

    gateway = NoteSummaryGateway()
    controller = ConsoleChatController(store=store, provider_gateway=gateway)
    # Not through the runtime: that would need the services of a running app.
    screen._message._current_chat_controller_accessor = lambda: controller
    yield SimpleNamespace(
        app=app, screen=screen, store=store, db=db, jobs=jobs, gateway=gateway
    )
    notes.close_all_user_connections()
    db.close_connection()


def _saved_chat(console, title, *, persist_reply=True):
    """Create one saved chat (it becomes active) and return it with its reply."""
    session = console.store.create_session(
        title=title, workspace_id=CONSOLE_GLOBAL_WORKSPACE_ID
    )
    console.store.persist_session_if_needed(session.id)
    console.store.append_message(
        session.id, role=ConsoleMessageRole.USER, content="question", persist=True
    )
    reply = console.store.append_message(
        session.id,
        role=ConsoleMessageRole.ASSISTANT,
        content="the answer",
        persist=persist_reply,
    )
    return session, reply


async def _finish(console):
    # A finished job may have scheduled the write as another one.
    while console.jobs:
        await console.jobs.pop(0)


async def _save_note(console, action_id, message_id):
    if action_id == "save-as-note":
        await console.screen._message._save_console_message_as_note(message_id)
    else:
        button = SimpleNamespace(
            id=f"console-message-action-{action_id}-{message_id}",
            console_action_id=action_id,
            console_message_id=message_id,
        )
        event = SimpleNamespace(button=button, stop=lambda: None)
        assert await console.screen.handle_console_message_action(event) is True
    await _finish(console)


def _only_note(console):
    """Return the single saved note's row and its keywords."""
    (row,) = console.db.list_notes(limit=10)
    keywords = {k["keyword"] for k in console.db.get_keywords_for_note(row["id"])}
    return console.db.get_note_by_id(row["id"]), keywords


@pytest.mark.asyncio
@pytest.mark.parametrize("action_id", MESSAGE_NOTE_ACTIONS)
async def test_each_message_note_save_records_conversation_and_saved_message(
    console, action_id
):
    session, reply = _saved_chat(console, "Source")
    persisted_id = reply.persisted_message_id
    assert persisted_id and persisted_id != reply.id
    assert console.db.get_message_by_id(persisted_id)["content"] == "the answer"

    await _save_note(console, action_id, reply.id)

    note, keywords = _only_note(console)
    assert keywords == {
        "console",
        f"conversation:{session.persisted_conversation_id}",
        f"message:{persisted_id}",
    }
    if action_id in SPAN_NOTE_ACTIONS:
        assert f"> Up to message: {persisted_id}\n" in note["content"]
        assert reply.id not in note["content"]
    # Sync owns these columns; a Console save must leave them alone.
    assert note["conversation_id"] is None and note["message_id"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize("side_answer", [False, True])
async def test_selected_text_and_side_answer_notes_record_their_source_conversation(
    console, side_answer
):
    source, _ = _saved_chat(console, "Source")
    other, _ = _saved_chat(console, "Other")
    assert console.store.active_session_id == other.id

    console.screen._review_selection.request_selection_note(
        "selected text",
        source_session_id=source.id,
        side_answer=(
            SideAnswerNoteSource(partial=False, is_current=lambda: True)
            if side_answer
            else None
        ),
    )
    await _finish(console)

    note, keywords = _only_note(console)
    assert note["content"].startswith("selected text")
    assert keywords == {"console", f"conversation:{source.persisted_conversation_id}"}
    assert note["conversation_id"] is None and note["message_id"] is None


@pytest.mark.asyncio
async def test_summary_note_keeps_its_chat_when_the_user_switches_during_the_model_call(
    console,
):
    other, _ = _saved_chat(console, "Other")
    source, reply = _saved_chat(console, "Source")

    complete = console.gateway.complete_auxiliary

    async def complete_while_user_switches(request):
        console.store.switch_session(other.id)
        await asyncio.sleep(0)
        return await complete(request)

    console.gateway.complete_auxiliary = complete_while_user_switches

    await _save_note(console, "summarize-note", reply.id)

    assert console.gateway.calls == 1
    assert console.store.active_session_id == other.id
    note, keywords = _only_note(console)
    assert f"> Conversation: {source.persisted_conversation_id}" in note["content"]
    assert keywords == {
        "console",
        f"conversation:{source.persisted_conversation_id}",
        f"message:{reply.persisted_message_id}",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("action_id", MESSAGE_NOTE_ACTIONS)
async def test_unsaved_message_id_is_omitted_rather_than_recorded(console, action_id):
    session, reply = _saved_chat(console, "Source", persist_reply=False)
    assert reply.persisted_message_id is None

    await _save_note(console, action_id, reply.id)

    note, keywords = _only_note(console)
    assert keywords == {
        "console",
        f"conversation:{session.persisted_conversation_id}",
    }
    assert "Up to message" not in note["content"]
    assert reply.id not in note["content"]


@pytest.mark.asyncio
@pytest.mark.parametrize("saved_reply", [True, False])
async def test_chatbook_save_records_the_saved_message_id(console, saved_reply):
    session, reply = _saved_chat(console, "Source", persist_reply=saved_reply)

    await console.screen._message._save_console_message_as_chatbook(reply.id)

    (record,) = await console.app.local_chatbook_service.list_chatbooks()
    metadata = record["metadata"]
    assert metadata["conversation_id"] == session.persisted_conversation_id
    if saved_reply:
        assert metadata["message_id"] == reply.persisted_message_id
    else:
        assert "message_id" not in metadata


@pytest.mark.asyncio
@pytest.mark.parametrize("action_id", MESSAGE_NOTE_ACTIONS)
async def test_note_links_the_chat_that_owns_the_message_not_the_active_one(
    console, action_id
):
    source, reply = _saved_chat(console, "Source")
    other, _ = _saved_chat(console, "Other")
    assert console.store.active_session_id == other.id
    # The real controller refuses to draft for a chat that is not active (see
    # below); a canned draft shows the link itself never reads the active chat.
    draft = ConsoleNoteDraft(title="Draft", content="DRAFT")

    async def summarize(_message_id):
        return draft

    controller = console.screen._message._console_chat_controller
    controller.summarize_span_as_note = summarize
    controller.build_transcript_note = lambda _message_id: draft

    await _save_note(console, action_id, reply.id)

    note, keywords = _only_note(console)
    assert keywords == {
        "console",
        f"conversation:{source.persisted_conversation_id}",
        f"message:{reply.persisted_message_id}",
    }
    if action_id == "save-as-note":
        assert note["title"].startswith("Console message — Source (")


@pytest.mark.asyncio
async def test_chatbook_links_the_chat_that_owns_the_message_not_the_active_one(
    console,
):
    source, reply = _saved_chat(console, "Source")
    other, _ = _saved_chat(console, "Other")
    assert console.store.active_session_id == other.id

    await console.screen._message._save_console_message_as_chatbook(reply.id)

    (record,) = await console.app.local_chatbook_service.list_chatbooks()
    assert record["metadata"]["conversation_id"] == source.persisted_conversation_id
    assert record["metadata"]["message_id"] == reply.persisted_message_id
    assert record["name"].startswith("Console message — Source (")


@pytest.mark.asyncio
async def test_media_and_prompt_titles_name_the_chat_that_owns_the_message(console):
    _, reply = _saved_chat(console, "Source")
    _saved_chat(console, "Other")
    media, prompts = [], []
    console.app.media_db = SimpleNamespace(
        add_media_with_keywords=lambda **kw: media.append(kw) or (1, "uuid", "added")
    )
    console.app.prompts_db = SimpleNamespace(
        add_prompt=lambda **kw: prompts.append(kw) or (1, "uuid", "added")
    )

    await console.screen._message._save_console_message_as_media(reply.id)
    await console.screen._message._save_console_message_as_prompt(reply.id)

    assert media[0]["title"].startswith("Console assistant message — Source (")
    assert prompts[0]["name"].startswith("Console message — Source (")
    assert prompts[0]["details"] == "Saved from Console conversation: Source."


@pytest.mark.asyncio
@pytest.mark.parametrize("action_id", SPAN_NOTE_ACTIONS)
async def test_span_note_never_mixes_one_chats_text_with_another_chats_link(
    console, action_id
):
    """The text comes from the active chat, so another chat's message is refused."""
    _, reply = _saved_chat(console, "Source")
    _saved_chat(console, "Other")

    await _save_note(console, action_id, reply.id)

    assert console.db.list_notes(limit=10) == []
    assert console.gateway.calls == 0
