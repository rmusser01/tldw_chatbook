"""Audio source search covers persisted pages and bulk selection stays linear."""

import shutil
from uuid import UUID

import pytest
from textual.app import App
from textual.widgets import Button, Checkbox, Input, Label, RadioButton, Static

from Tests.UI.test_audiobook_import_source_integrity import _Host, _until
from tldw_chatbook.Chat.chat_conversation_scope_service import (
    ChatConversationScopeService,
)
from tldw_chatbook.Chat.chat_conversation_service import ChatConversationService
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.Notes.Notes_Library import NotesInteropService
from tldw_chatbook.Notes.notes_scope_service import NotesScopeService
from tldw_chatbook.UI.STTS_Window import AudioBookGenerationWidget
from tldw_chatbook.Widgets.Note_Widgets.note_selection_dialog import (
    NoteItem,
    NoteSelectionDialog,
)
from tldw_chatbook.Widgets.conversation_selection_dialog import (
    ConversationSelectionDialog,
)

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]


@pytest.mark.parametrize("route", ["notes", "conversation"])
async def test_search_and_select_beyond_first_page(
    route, tmp_path, chachanotes_template_db, monkeypatch
):
    path = tmp_path / "catalog.db"
    shutil.copyfile(chachanotes_template_db, path)
    database = CharactersRAGDB(path, "audio")
    ids = [str(UUID(int=i + 1)) for i in range(1000)]
    reads = []
    app = _Host()
    library = None
    try:
        with database.transaction() as conn:
            if route == "notes":
                conn.executemany(
                    "INSERT INTO notes (id, title, content) VALUES (?, ?, ?)",
                    (
                        (rid, f"Source {i:04}", f"Audio body {i:04}")
                        for i, rid in enumerate(ids)
                    ),
                )
            else:
                conn.executemany(
                    "INSERT INTO conversations (id, root_id, title, client_id) VALUES (?, ?, ?, ?)",
                    (
                        (rid, rid, f"Source {i:04}", "audio")
                        for i, rid in enumerate(ids)
                    ),
                )
        if route == "notes":
            library = NotesInteropService(
                base_db_directory=tmp_path,
                api_client_id="audio",
                global_db_to_use=database,
            )
            service = app.notes_scope_service = NotesScopeService(library, None)
            methods = ("list_notes", "search_local_notes_page")
            app.notes_user_id = "audio"
            expected_type = NoteSelectionDialog
        else:
            service = app.chat_conversation_scope_service = (
                ChatConversationScopeService(
                    local_service=ChatConversationService(database), server_service=None
                )
            )
            methods = ("list_conversations",)
            expected_type = ConversationSelectionDialog

        for method in methods:
            original = getattr(service, method)

            async def counted(*args, original=original, **kwargs):
                result = await original(*args, **kwargs)
                items = result["items"] if isinstance(result, dict) else result
                reads.append((kwargs["limit"], kwargs.get("offset", 0), len(items)))
                return result

            monkeypatch.setattr(service, method, counted)

        async with app.run_test(size=(120, 48)) as pilot:
            widget = app.query_one(AudioBookGenerationWidget)
            if route == "notes":
                widget._import_from_notes()
            else:
                widget._import_from_conversation()
            await _until(lambda: isinstance(app.screen, expected_type))
            await pilot.pause()
            dialog = app.screen

            def rows():
                return (
                    dialog.note_items if route == "notes" else dialog.conversation_items
                )

            first_titles = {row.title for row in rows()}
            assert 0 < len(first_titles) <= 100
            assert len(reads) == 1
            first_note_body = None
            if route == "notes":
                first_note_body = f"Audio body {int(rows()[0].title.split()[-1]):04}"
                rows()[0].query_one(Checkbox).value = True
                await pilot.pause()
            dialog.query_one("#source-next", Button).press()
            await _until(lambda: bool(rows()) and rows()[0].title not in first_titles)
            await pilot.pause()
            second_titles = {row.title for row in rows()}
            dialog.query_one("#source-next", Button).press()
            await _until(
                lambda: (
                    bool(rows()) and rows()[0].title not in first_titles | second_titles
                )
            )
            await pilot.pause()
            later = rows()[0].title
            assert reads[-1][1] == 100
            query = dialog.query_one(Input)
            query.value = "ourc"
            await _until(lambda: reads[-1][1] == 0 and len(rows()) == 50)
            await pilot.pause()
            first_query_titles = {row.title for row in rows()}
            dialog.query_one("#source-next", Button).press()
            await _until(
                lambda: (
                    reads[-1][1] == 50
                    and len(rows()) == 50
                    and rows()[0].title not in first_query_titles
                )
            )
            query.value = "missing source title"
            await _until(lambda: not rows())
            assert reads[-1][2] == 0
            query.value = next(iter(first_titles))
            await _until(lambda: len(rows()) == 1 and rows()[0].title == query.value)
            query.value = later
            await _until(lambda: len(rows()) == 1 and rows()[0].title == later)
            await pilot.pause()
            index = int(later.split()[-1])
            if route == "notes":
                checkbox = rows()[0].query_one(Checkbox)
                checkbox.focus()
                await pilot.press("space")
            else:
                database.add_message(
                    {
                        "conversation_id": ids[index],
                        "sender": "user",
                        "content": f"Audio body {index:04}",
                    }
                )
                radio = rows()[0].query_one(RadioButton)
                radio.focus()
                await pilot.press("enter")
                await pilot.pause()
                assert dialog.selected_conversation_id == ids[index]
            generate = dialog.query_one("#generate-btn", Button)
            assert not generate.disabled
            generate.press()
            await _until(lambda: f"Audio body {index:04}" in widget.content_text)
            if first_note_body:
                assert first_note_body in widget.content_text
            assert all(returned <= limit <= 50 for limit, _, returned in reads)
    finally:
        if library is not None:
            for handle in library._db_instances.values():
                handle.close_connection()
        database.close_connection()


@pytest.mark.parametrize("count", [10, 40, 100])
async def test_bulk_selection_visits_each_note_once(count, monkeypatch):
    notes = [
        {
            "note_id": i,
            "title": f"[draft] {'A' if i % 2 == 0 else 'B'} {i}",
            "content": "[todo] Preview",
        }
        for i in range(count)
    ]
    app = App()
    async with app.run_test(size=(110, 48)) as pilot:
        dialog = NoteSelectionDialog(notes)
        await app.push_screen(dialog)
        await pilot.pause()
        assert (
            dialog.note_items[0].query_one(".note-title", Label).render().plain
            == notes[0]["title"]
        )
        assert (
            dialog.note_items[0].query_one(".note-preview", Static).render().plain
            == "[todo] Preview"
        )
        original = NoteItem.query_one
        visits = []

        def record(item, selector, *args, **kwargs):
            if selector is Checkbox or "checkbox" in str(selector):
                visits.append(item.note_id)
            return original(item, selector, *args, **kwargs)

        monkeypatch.setattr(NoteItem, "query_one", record)
        dialog.note_items[1].query_one(Checkbox).value = True
        await pilot.pause()
        assert dialog.selected_count == 1
        dialog.query_one(Input).value = "a "
        await pilot.pause()
        for action, expected in (("select-all", 1 + count // 2), ("clear-all", 0)):
            visits.clear()
            dialog.query_one(f"#{action}-btn", Button).press()
            await pilot.pause()
            assert dialog.selected_count == expected
            assert dialog.query_one("#generate-btn", Button).disabled == (expected == 0)
            assert len(visits) <= 2 * count


async def test_source_page_error_renders_literally_in_the_picker():
    message = "Could not open [bold]draft[/bold]"

    async def load_page(query, offset):
        raise ValueError(message)

    app = App()
    async with app.run_test(notifications=True) as pilot:
        dialog = NoteSelectionDialog([], load_page=load_page, has_more=True)
        await app.push_screen(dialog)
        await pilot.pause()
        dialog.query_one("#source-next", Button).press()
        await _until(lambda: bool(app.screen.query("Toast")))
        assert app.screen.query_one("Toast").render().plain == (
            f"Could not load sources: {message}"
        )


async def test_pointer_selection_returns_uuid_and_cancel_discards_it():
    identity = str(UUID(int=87))
    app = App()
    choices = []
    async with app.run_test(size=(100, 50)) as pilot:
        for accept in (False, True):
            dialog = ConversationSelectionDialog(
                [{"conversation_id": identity, "title": "Saved conversation"}]
            )
            await app.push_screen(dialog, choices.append)
            await pilot.pause()
            radio = dialog.query_one(f"#conv-radio-{identity}", RadioButton)
            radio.scroll_visible(immediate=True)
            await pilot.pause()
            assert await pilot.click(radio)
            await pilot.pause()
            assert not dialog.query_one("#generate-btn", Button).disabled
            dialog.query_one(
                "#generate-btn" if accept else "#cancel-btn", Button
            ).press()
            await pilot.pause()
    assert choices[0] is None
    assert choices[1]["conversation_id"] == identity


async def test_stored_source_labels_render_literally_in_both_original_dialogs():
    title = "[draft] Trip [/]"
    preview = "[todo] Check stops [/]"
    model = "[local] Voice [/]"
    notes = NoteSelectionDialog([{"note_id": 1, "title": title, "content": preview}])
    conversations = ConversationSelectionDialog(
        [
            {
                "conversation_id": 1,
                "title": title,
                "model_name": model,
                "message_count": 2,
            }
        ]
    )
    app = App()
    async with app.run_test(size=(100, 48)) as pilot:
        await app.push_screen(notes)
        await pilot.pause()
        assert notes.query_one(".note-title", Label).render().plain == title
        assert notes.query_one(".note-preview", Static).render().plain == preview
        await app.pop_screen()
        await app.push_screen(conversations)
        await pilot.pause()
        assert (
            conversations.query_one(".conversation-title", Label).render().plain
            == title
        )
        detail = conversations.query_one(".conversation-info", Static).render().plain
        assert detail == f"Model: {model} | Messages: 2"
