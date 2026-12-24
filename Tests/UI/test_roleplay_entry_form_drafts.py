"""Unadded lore and dictionary entry text is a Roleplay draft (TASK-33910.67).

Text typed into an entry form but not added used to vanish without a question
when the user opened another item, switched kind, left Roleplay or quit. These
drive the real ``TldwCli`` with real keys and clicks over a real database: only
the irreversible shutdown is replaced by a recorder.
"""

from __future__ import annotations

import asyncio
import threading
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from textual.widgets import Button, Input, Static, Switch, TabbedContent, TextArea

import tldw_chatbook.app  # noqa: F401
from Tests.UI.roleplay_frame_harness import (
    roleplay_full_app,
    select_roleplay_item,
    settle,
    visible_item_ids,
    wait_until,
)
from tldw_chatbook.Character_Chat.chat_dictionary_scope_service import (
    ChatDictionaryScopeService,
)
from tldw_chatbook.Character_Chat.local_chat_dictionary_service import (
    LocalChatDictionaryService,
)
from tldw_chatbook.Character_Chat.world_book_manager import WorldBookManager
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.UI.Navigation.character_conversation_navigation import (
    RoleplayDraftNavigationDialog,
    RoleplayDraftRecoveryDialog,
)
from tldw_chatbook.UI.Screens.personas_screen import PersonasScreen
from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog
from tldw_chatbook.Widgets.Persona_Widgets.personas_dictionary_detail import (
    DictionaryVersionRevertRequested,
    PersonasDictionaryDetailWidget,
)
from tldw_chatbook.Widgets.Persona_Widgets.personas_messages import EntryDraftAtRisk

pytestmark = [
    pytest.mark.bootstrap_profile,
    pytest.mark.asyncio,
    pytest.mark.timeout(120),
]

KINDS = ("lore", "dictionary")
PATHS = ("item", "kind", "leave", "quit")


def _lore_seed(db):
    books = WorldBookManager(db)
    ids = [books.create_world_book(name) for name in ("First", "Second")]
    for number, book_id in enumerate(ids, 1):
        books.create_world_book_entry(
            book_id, keys=[f"key{number}"], content=f"body{number}"
        )

    async def entries(index=0):
        rows = await asyncio.to_thread(books.get_world_book_entries, ids[index])
        return {", ".join(row["keys"]): row["content"] for row in rows}

    return ids, entries


async def _dictionary_seed(service):
    ids = []
    for number, name in enumerate(("First", "Second"), 1):
        record = await service.create_dictionary({"name": name}, mode="local")
        ids.append(record["id"])
        await service.add_entry(
            record["id"],
            {"pattern": f"key{number}", "replacement": f"body{number}"},
            mode="local",
        )

    async def entries(index=0):
        record = await service.get_dictionary(ids[index], mode="local")
        return {row["pattern"]: row["replacement"] for row in record["entries"]}

    return ids, entries


@asynccontextmanager
async def _open_first(kind, tmp_path, monkeypatch):
    """Roleplay with the first of two seeded items open on its Entries tab."""
    db = CharactersRAGDB(tmp_path / "entries.db", "roleplay-entry-drafts")
    try:
        db.add_character_card({"name": "Ada", "description": "Cartographer"})
        service = ChatDictionaryScopeService(
            local_service=LocalChatDictionaryService(
                db, history_store_path=tmp_path / "history.json"
            ),
            server_service=None,
        )
        ids, entries = (
            _lore_seed(db) if kind == "lore" else await _dictionary_seed(service)
        )
        monkeypatch.setattr(
            PersonasScreen, "_lore_manager", lambda _self: WorldBookManager(db)
        )
        monkeypatch.setattr(
            PersonasScreen, "_dictionary_scope_service", lambda _self: service
        )
        async with roleplay_full_app(size=(160, 60), character_db=db) as pilot:
            app, screen = pilot.app, pilot.app.screen
            events = []

            async def record_quit():
                events.append("quit")

            monkeypatch.setattr(app, "_run_approved_quit_cleanup", record_quit)
            mode = "lore" if kind == "lore" else "dictionaries"
            prefix = "lore" if kind == "lore" else "dict"
            body = "content" if kind == "lore" else "replacement"
            key = "keys" if kind == "lore" else "pattern"
            assert await pilot.click(f"#personas-mode-{mode}")
            await wait_until(
                pilot,
                lambda: f"{kind}:{ids[1]}" in visible_item_ids(screen),
                what="both seeded items",
            )
            await select_roleplay_item(pilot, screen, f"{kind}:{ids[0]}")
            await wait_until(
                pilot,
                lambda: (
                    bool(screen.query(f"#personas-{prefix}-entry-{key}"))
                    and screen.query_one(f"#personas-{prefix}-entry-{key}").value
                    == "key1"
                ),
                what="the first entry in the form",
            )
            await settle(pilot)
            yield SimpleNamespace(
                pilot=pilot,
                app=app,
                screen=screen,
                kind=kind,
                prefix=prefix,
                ids=ids,
                entries=entries,
                events=events,
                key=screen.query_one(f"#personas-{prefix}-entry-{key}", Input),
                body=screen.query_one(f"#personas-{prefix}-entry-{body}", TextArea),
            )
            await settle(pilot)
    finally:
        with db.quiesce_connections(timeout_seconds=5):
            pass


async def _type(ui, *, key=None, body=None):
    """Replace a field by keyboard, the way a user types over it."""
    for widget, text in ((ui.key, key), (ui.body, body)):
        if text is None:
            continue
        widget.focus()
        if isinstance(widget, Input):
            widget.action_select_all()
        else:
            widget.select_all()
        await ui.pilot.press(*(text or ["delete"]))
    await settle(ui.pilot)


async def _go(ui, path):
    """Try to move on by one of the four routes that used to drop the text."""
    if path == "item":
        await select_roleplay_item(ui.pilot, ui.screen, f"{ui.kind}:{ui.ids[1]}")
    elif path == "kind":
        assert await ui.pilot.click("#personas-mode-characters")
    elif path == "leave":
        await ui.pilot.press("ctrl+1")
    else:
        await ui.pilot.press("ctrl+q")


def _arrived(ui, path):
    if path == "item":
        # Not just selected: the item is still loading its linked chats then.
        return (
            ui.screen.state.selected_entity_id == str(ui.ids[1])
            and not ui.screen._guard_active
        )
    if path == "kind":
        return ui.screen.state.active_mode == "characters"
    if path == "leave":
        return type(ui.app.screen).__name__ == "HomeScreen"
    return ui.events == ["quit"]


async def _asked(ui, path, dialog=RoleplayDraftNavigationDialog):
    await wait_until(
        ui.pilot,
        lambda: isinstance(ui.app.screen, dialog) or _arrived(ui, path),
        what="the unsaved question",
    )
    assert isinstance(ui.app.screen, dialog), f"{path} dropped the entry text unasked"
    await ui.pilot.pause()
    kind = "navigation" if dialog is RoleplayDraftNavigationDialog else "recovery"
    return str(
        ui.app.screen.query_one(f"#roleplay-draft-{kind}-domains", Static).renderable
    )


async def _back(ui):
    await wait_until(
        ui.pilot,
        lambda: (
            ui.app.screen is ui.screen
            and not ui.screen._guard_active
            and not ui.app._quit_in_progress
        ),
        what="Roleplay after Stay",
    )


def _chip(ui):
    return ui.screen.query_one("#personas-header-unsaved").display


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("kind", KINDS)
async def test_new_entry_text_is_asked_about_kept_and_saved(
    kind, path, tmp_path, monkeypatch
):
    async with _open_first(kind, tmp_path, monkeypatch) as ui:
        assert not _chip(ui)
        await _type(ui, key="fresh", body="typed")
        assert _chip(ui)

        await _go(ui, path)
        assert f"new {kind} entry" in await _asked(ui, path)
        await ui.pilot.press("escape")
        await _back(ui)
        assert (ui.key.value, ui.body.text) == ("fresh", "typed")
        assert await ui.entries() == {"key1": "body1"}

        await _go(ui, path)
        await _asked(ui, path)
        assert await ui.pilot.click("#roleplay-draft-save-continue")
        await wait_until(ui.pilot, lambda: _arrived(ui, path), what=f"the {path}")
        # Typed over the first entry's text, yet that entry is untouched.
        assert await ui.entries() == {"key1": "body1", "fresh": "typed"}
        assert await ui.entries(1) == {"key2": "body2"}


@pytest.mark.parametrize("path", ("item", "quit"))
@pytest.mark.parametrize("kind", KINDS)
async def test_discard_drops_only_the_entry_text(kind, path, tmp_path, monkeypatch):
    async with _open_first(kind, tmp_path, monkeypatch) as ui:
        if path == "item":
            await _type(ui, key="fresh", body="typed")
        else:
            await _type(ui, body="edited")
        await _go(ui, path)
        await _asked(ui, path)
        assert await ui.pilot.click("#roleplay-draft-discard-continue")
        await wait_until(ui.pilot, lambda: _arrived(ui, path), what=f"the {path}")
        assert await ui.entries() == {"key1": "body1"}
        if path == "item":
            await settle(ui.pilot)
            assert (ui.key.value, ui.body.text) == ("key2", "body2")
        else:
            assert (ui.key.value, ui.body.text) == ("key1", "body1")
        await wait_until(ui.pilot, lambda: not _chip(ui), what="the chip to clear")


@pytest.mark.parametrize("kind", KINDS)
async def test_same_key_changes_the_entry_it_was_filled_from(
    kind, tmp_path, monkeypatch
):
    async with _open_first(kind, tmp_path, monkeypatch) as ui:
        # Spacing around the key is not another key.
        await _type(ui, key="key1 ", body="edited")
        await _go(ui, "item")
        assert f"changed {kind} entry" in await _asked(ui, "item")
        assert await ui.pilot.click("#roleplay-draft-save-continue")
        await wait_until(ui.pilot, lambda: _arrived(ui, "item"), what="the item")
        assert await ui.entries() == {"key1": "edited"}


@pytest.mark.parametrize("kind", KINDS)
async def test_entry_that_cannot_be_saved_offers_retry_and_stays(
    kind, tmp_path, monkeypatch
):
    async with _open_first(kind, tmp_path, monkeypatch) as ui:
        await _type(ui, key="", body="orphan")
        # The reason must show from another tab too.
        ui.screen.query_one(
            f"#personas-{ui.prefix}-tabs", TabbedContent
        ).active = f"personas-{ui.prefix}-tab-settings"
        await settle(ui.pilot)
        await _go(ui, "quit")
        await _asked(ui, "quit")
        assert await ui.pilot.click("#roleplay-draft-save-continue")
        failed = await _asked(ui, "quit", RoleplayDraftRecoveryDialog)
        assert f"new {kind} entry" in failed
        await ui.pilot.press("escape")
        await _back(ui)
        assert (ui.key.value, ui.body.text) == ("", "orphan")
        assert ui.events == []
        shown = ui.screen.query_one(f"#personas-{ui.prefix}-status", Static)
        assert "required" in str(shown.renderable)


@pytest.mark.parametrize("kind", KINDS)
async def test_added_text_and_row_moves_are_not_drafts(kind, tmp_path, monkeypatch):
    async with _open_first(kind, tmp_path, monkeypatch) as ui:
        await _type(ui, key="fresh", body="typed")
        ui.screen.query_one(f"#personas-{ui.prefix}-entry-add", Button).press()
        await wait_until(ui.pilot, lambda: not _chip(ui), what="the chip to clear")
        await settle(ui.pilot)
        assert await ui.entries() == {"key1": "body1", "fresh": "typed"}
        table = ui.screen.query_one(f"#personas-{ui.prefix}-entries-table")
        table.focus()
        await ui.pilot.press("down")
        await settle(ui.pilot)
        assert ui.key.value == "fresh"
        assert not _chip(ui)
        await _type(ui, body="again")
        assert _chip(ui)
        ui.screen.query_one(f"#personas-{ui.prefix}-entry-update", Button).press()
        await wait_until(ui.pilot, lambda: not _chip(ui), what="the chip to clear")
        await settle(ui.pilot)
        assert await ui.entries() == {"key1": "body1", "fresh": "again"}
        await _go(ui, "item")
        await wait_until(ui.pilot, lambda: _arrived(ui, "item"), what="the item")


@pytest.mark.parametrize("kind", KINDS)
async def test_an_add_still_being_written_is_waited_for(kind, tmp_path, monkeypatch):
    """Asking about it would let Save store the same text a second time."""
    async with _open_first(kind, tmp_path, monkeypatch) as ui:
        entered, release, writes = threading.Event(), threading.Event(), []
        if kind == "lore":
            write = WorldBookManager.create_world_book_entry

            def held(*args, **kwargs):
                writes.append(kwargs)
                entered.set()
                assert release.wait(60)
                return write(*args, **kwargs)

            monkeypatch.setattr(WorldBookManager, "create_world_book_entry", held)
        else:
            service = ui.screen._dictionary_scope_service()
            write = service.add_entry

            async def held(*args, **kwargs):
                writes.append(kwargs)
                entered.set()
                assert await asyncio.to_thread(release.wait, 60)
                return await write(*args, **kwargs)

            monkeypatch.setattr(service, "add_entry", held)
        try:
            await _type(ui, key="fresh", body="typed")
            ui.screen.query_one(f"#personas-{ui.prefix}-entry-add", Button).press()
            async with asyncio.timeout(20):
                while not entered.is_set():
                    await asyncio.sleep(0.01)
            assert f"{kind} entry" in (
                ui.screen._aggregate_roleplay_draft_snapshot().inflight_save_domains
            )
            quitting = asyncio.create_task(ui.pilot.press("ctrl+q"))
            await asyncio.sleep(0.5)
            assert ui.app.screen is ui.screen, "asked about text already being stored"
            assert ui.events == []
        finally:
            release.set()
        await quitting
        await wait_until(ui.pilot, lambda: _arrived(ui, "quit"), what="the quit")
        assert await ui.entries() == {"key1": "body1", "fresh": "typed"}
        assert len(writes) == 1


@pytest.mark.parametrize("kind", KINDS)
async def test_settings_and_entry_are_saved_together(kind, tmp_path, monkeypatch):
    async with _open_first(kind, tmp_path, monkeypatch) as ui:
        if kind == "lore":
            # A lore settings save only settles against the app's current database.
            # Set after arrival: the harness explains why not before the visit.
            db = ui.screen._lore_manager().db
            monkeypatch.setattr(ui.app, "chachanotes_db", db)
        await _type(ui, key="fresh", body="typed")
        ui.screen.query_one(
            f"#personas-{ui.prefix}-tabs", TabbedContent
        ).active = f"personas-{ui.prefix}-tab-settings"
        await settle(ui.pilot)
        name = ui.screen.query_one(f"#personas-{ui.prefix}-name", Input)
        name.focus()
        name.action_select_all()
        await ui.pilot.press(*"Renamed")
        await _go(ui, "item")
        asked = await _asked(ui, "item")
        assert f"{kind} settings" in asked and f"new {kind} entry" in asked
        assert await ui.pilot.click("#roleplay-draft-save-continue")
        await wait_until(ui.pilot, lambda: _arrived(ui, "item"), what="the item")
        assert await ui.entries() == {"key1": "body1", "fresh": "typed"}
        if kind == "lore":
            stored = ui.screen._lore_manager().get_world_book(ui.ids[0])
        else:
            service = ui.screen._dictionary_scope_service()
            stored = await service.get_dictionary(ui.ids[0], mode="local")
        assert stored["name"] == "Renamed"


async def test_selective_switch_counts_as_entry_text(tmp_path, monkeypatch):
    """A switch is entry text too, although nothing was typed."""
    async with _open_first("lore", tmp_path, monkeypatch) as ui:
        ui.screen.query_one("#personas-lore-entry-selective", Switch).focus()
        await ui.pilot.press("enter")
        await settle(ui.pilot)
        assert _chip(ui)
        await _go(ui, "item")
        assert "changed lore entry" in await _asked(ui, "item")


async def test_change_to_a_vanished_lore_entry_is_kept(tmp_path, monkeypatch):
    """The store reports a missing row as False, which is not a save."""
    async with _open_first("lore", tmp_path, monkeypatch) as ui:
        await _type(ui, body="edited")
        books = ui.screen._lore_manager()
        (row,) = await asyncio.to_thread(books.get_world_book_entries, ui.ids[0])
        await asyncio.to_thread(books.delete_world_book_entry, row["id"])
        await _go(ui, "item")
        await _asked(ui, "item")
        assert await ui.pilot.click("#roleplay-draft-save-continue")
        failed = await _asked(ui, "item", RoleplayDraftRecoveryDialog)
        assert "changed lore entry" in failed
        await ui.pilot.press("escape")
        await _back(ui)
        assert ui.body.text == "edited"


@pytest.mark.parametrize("kind", KINDS)
async def test_deleting_the_only_entry_leaves_no_unsavable_draft(
    kind, tmp_path, monkeypatch
):
    async with _open_first(kind, tmp_path, monkeypatch) as ui:
        await _type(ui, body="edited")
        ui.screen.query_one(f"#personas-{ui.prefix}-entry-delete", Button).press()
        await _asked_in_item(ui)
        await _answer(ui, "discard-continue")
        await _stores(ui, [])
        assert (ui.key.value, ui.body.text) == ("", "")


async def test_failed_reload_never_ties_the_form_to_another_entry(
    tmp_path, monkeypatch
):
    """Dictionary ids are positions: after a delete, the old one is another entry."""
    async with _open_first("dictionary", tmp_path, monkeypatch) as ui:
        service = ui.screen._dictionary_scope_service()
        await service.add_entry(
            ui.ids[0], {"pattern": "other", "replacement": "keep"}, mode="local"
        )
        read = service.get_dictionary

        async def unreadable(*_args, **_kwargs):
            raise OSError("deliberate reload failure")

        monkeypatch.setattr(service, "get_dictionary", unreadable)
        ui.screen.query_one("#personas-dict-entry-delete", Button).press()
        await wait_until(
            ui.pilot,
            lambda: (
                "Reload failed"
                in str(ui.screen.query_one("#personas-dict-status", Static).renderable)
            ),
            what="the failed reload",
        )
        monkeypatch.setattr(service, "get_dictionary", read)
        await _type(ui, body="edited")
        await _go(ui, "item")
        assert "new dictionary entry" in await _asked(ui, "item")
        assert await ui.pilot.click("#roleplay-draft-save-continue")
        await wait_until(ui.pilot, lambda: _arrived(ui, "item"), what="the item")
        assert await ui.entries() == {"other": "keep", "key1": "edited"}


async def test_picking_a_row_left_by_a_failed_reload_never_overwrites(
    tmp_path, monkeypatch
):
    async with _open_first("dictionary", tmp_path, monkeypatch) as ui:
        service = ui.screen._dictionary_scope_service()
        for pattern in ("other", "third"):
            await service.add_entry(
                ui.ids[0], {"pattern": pattern, "replacement": "keep"}, mode="local"
            )
        assert await ui.screen._reload_selected_dictionary_entries()
        await settle(ui.pilot)
        read = service.get_dictionary

        async def unreadable(*_args, **_kwargs):
            raise OSError("deliberate reload failure")

        monkeypatch.setattr(service, "get_dictionary", unreadable)
        ui.screen.query_one("#personas-dict-entry-delete", Button).press()
        status = ui.screen.query_one("#personas-dict-status", Static)
        await wait_until(
            ui.pilot,
            lambda: "Reload failed" in str(status.renderable),
            what="the failed reload",
        )
        monkeypatch.setattr(service, "get_dictionary", read)
        # The table still shows "other" second; the store now has "third" there.
        ui.screen.query_one("#personas-dict-entries-table").focus()
        await ui.pilot.press("down")
        await settle(ui.pilot)
        assert ui.key.value == "other"
        for button in ("delete", "update", "down"):
            ui.screen.query_one(f"#personas-dict-entry-{button}", Button).press()
            await settle(ui.pilot)
        assert await ui.entries() == {"other": "keep", "third": "keep"}
        error = ui.screen.query_one("#personas-dict-entry-error", Static)
        assert "out of date" in str(error.renderable)
        await _type(ui, body="edited")
        await _go(ui, "item")
        assert "new dictionary entry" in await _asked(ui, "item")
        assert await ui.pilot.click("#roleplay-draft-save-continue")
        await wait_until(ui.pilot, lambda: _arrived(ui, "item"), what="the item")
        assert (await ui.entries())["third"] == "keep"


async def test_refused_settings_hold_the_entry_and_keep_their_reason(
    tmp_path, monkeypatch
):
    async with _open_first("dictionary", tmp_path, monkeypatch) as ui:
        await _type(ui, key="fresh", body="typed")
        ui.screen.query_one("#personas-dict-name", Input).value = ""
        await settle(ui.pilot)
        await _go(ui, "item")
        await _asked(ui, "item")
        assert await ui.pilot.click("#roleplay-draft-save-continue")
        failed = await _asked(ui, "item", RoleplayDraftRecoveryDialog)
        assert "dictionary settings" in failed and "new dictionary entry" in failed
        await ui.pilot.press("escape")
        await _back(ui)
        status = ui.screen.query_one("#personas-dict-status", Static)
        assert "name is required" in str(status.renderable)
        assert ui.key.value == "fresh"
        assert await ui.entries() == {"key1": "body1"}


# ----- actions inside the open item (TASK-33910.68) -----


async def _three_entries(ui):
    """Give the open item "other" and "third" after its seeded "key1"."""
    if ui.kind == "lore":
        books = ui.screen._lore_manager()
        for order, key in enumerate(("other", "third"), 1):
            await asyncio.to_thread(
                books.create_world_book_entry,
                ui.ids[0],
                keys=[key],
                content="keep",
                insertion_order=order,
            )
        assert await ui.screen._reload_selected_lore_entries()
    else:
        service = ui.screen._dictionary_scope_service()
        for pattern in ("other", "third"):
            await service.add_entry(
                ui.ids[0], {"pattern": pattern, "replacement": "keep"}, mode="local"
            )
        assert await ui.screen._reload_selected_dictionary_entries()
    await settle(ui.pilot)
    assert (ui.key.value, _table(ui).cursor_row) == ("key1", 0)


def _table(ui):
    return ui.screen.query_one(f"#personas-{ui.prefix}-entries-table")


async def _act(ui, action):
    """One of the in-item actions that used to replace the form unasked."""
    if action == "click":
        _table(ui).scroll_visible(animate=False)
        await ui.pilot.pause()
        # Row 0 is the header, so offset 2 is the second entry.
        assert await ui.pilot.click(
            f"#personas-{ui.prefix}-entries-table", offset=(3, 2)
        )
    elif action == "arrow":
        _table(ui).focus()
        await ui.pilot.press("down")
    else:
        button = {
            ("lore", "move"): "#personas-lore-entry-move-down",
            ("dictionary", "move"): "#personas-dict-entry-down",
        }.get((ui.kind, action), f"#personas-{ui.prefix}-entry-{action}")
        ui.screen.query_one(button, Button).press()


async def _asked_in_item(ui):
    await wait_until(
        ui.pilot,
        lambda: isinstance(ui.app.screen, RoleplayDraftNavigationDialog),
        what="the question about the entry text",
    )
    await ui.pilot.pause()
    return str(
        ui.app.screen.query_one("#roleplay-draft-navigation-domains", Static).renderable
    )


async def _answer(ui, button):
    ui.app.screen.query_one(f"#roleplay-draft-{button}", Button).press()
    await _back(ui)
    await settle(ui.pilot)


async def _stores(ui, expected):
    """Wait for the item's entries, in order: a delete or move lands after Back."""
    deadline = time.monotonic() + 60
    while (stored := list((await ui.entries()).items())) != expected:
        assert time.monotonic() < deadline, f"stored {stored}, not {expected}"
        await ui.pilot.pause(0.05)
    await wait_until(ui.pilot, lambda: not _chip(ui), what="the refilled form")
    await settle(ui.pilot)


ACTIONS = ("click", "arrow", "move", "delete")
SEEDED = {"key1": "body1", "other": "keep", "third": "keep"}


@pytest.mark.parametrize("action", ACTIONS)
@pytest.mark.parametrize("kind", KINDS)
async def test_in_item_action_asks_keeps_and_saves_a_new_entry(
    kind, action, tmp_path, monkeypatch
):
    async with _open_first(kind, tmp_path, monkeypatch) as ui:
        await _three_entries(ui)
        await _type(ui, key="fresh", body="typed")

        await _act(ui, action)
        assert await _asked_in_item(ui) == f"Affected: new {kind} entry"
        await ui.pilot.press("escape")
        await _back(ui)
        await settle(ui.pilot)
        assert (ui.key.value, ui.body.text) == ("fresh", "typed")
        assert _table(ui).cursor_row == 0
        assert list((await ui.entries()).items()) == list(SEEDED.items())

        await _act(ui, action)
        await _asked_in_item(ui)
        await _answer(ui, "save-continue")
        key1, other, third = SEEDED.items()
        expected = {
            "click": [key1, other, third, ("fresh", "typed")],
            "arrow": [key1, other, third, ("fresh", "typed")],
            "move": [other, key1, third, ("fresh", "typed")],
            "delete": [other, third, ("fresh", "typed")],
        }
        await _stores(ui, expected[action])
        if action in ("click", "arrow"):
            assert (ui.key.value, _table(ui).cursor_row) == ("other", 1)


@pytest.mark.parametrize("action", ACTIONS)
@pytest.mark.parametrize("kind", KINDS)
async def test_in_item_action_discards_an_edit(kind, action, tmp_path, monkeypatch):
    async with _open_first(kind, tmp_path, monkeypatch) as ui:
        await _three_entries(ui)
        await _type(ui, body="edited")
        await _act(ui, action)
        assert await _asked_in_item(ui) == f"Affected: changed {kind} entry"
        # An edit to the entry being deleted cannot be worth saving first.
        save = ui.app.screen.query("#roleplay-draft-save-continue")
        assert bool(save) is (action != "delete")
        await _answer(ui, "discard-continue")
        key1, other, third = SEEDED.items()
        expected = {
            "click": [key1, other, third],
            "arrow": [key1, other, third],
            "move": [other, key1, third],
            "delete": [other, third],
        }
        await _stores(ui, expected[action])
        if action in ("click", "arrow"):
            assert (ui.key.value, _table(ui).cursor_row) == ("other", 1)


@pytest.mark.parametrize("kind", KINDS)
async def test_in_item_action_saves_an_edit(kind, tmp_path, monkeypatch):
    async with _open_first(kind, tmp_path, monkeypatch) as ui:
        await _three_entries(ui)
        await _type(ui, body="edited")
        await _act(ui, "arrow")
        await _asked_in_item(ui)
        await _answer(ui, "save-continue")
        assert await ui.entries() == {**SEEDED, "key1": "edited"}
        assert (ui.key.value, _table(ui).cursor_row) == ("other", 1)


@pytest.mark.parametrize("action", ("arrow", "delete"))
@pytest.mark.parametrize("kind", KINDS)
async def test_refused_save_cancels_the_in_item_action(
    kind, action, tmp_path, monkeypatch
):
    async with _open_first(kind, tmp_path, monkeypatch) as ui:
        await _three_entries(ui)
        await _type(ui, key="", body="orphan")
        await _act(ui, action)
        await _asked_in_item(ui)
        await _answer(ui, "save-continue")
        assert (ui.key.value, ui.body.text) == ("", "orphan")
        assert _table(ui).cursor_row == 0
        assert await ui.entries() == SEEDED
        shown = ui.screen.query_one(f"#personas-{ui.prefix}-status", Static)
        assert "required" in str(shown.renderable)


@pytest.mark.parametrize("kind", KINDS)
async def test_in_item_actions_ask_nothing_when_nothing_was_typed(
    kind, tmp_path, monkeypatch
):
    async with _open_first(kind, tmp_path, monkeypatch) as ui:
        await _three_entries(ui)
        pushed = []
        push = ui.app.push_screen
        monkeypatch.setattr(
            ui.app,
            "push_screen",
            lambda screen, *a, **k: pushed.append(screen) or push(screen, *a, **k),
        )
        key1, other, third = SEEDED.items()
        for action, stored, row in (
            ("click", [key1, other, third], 1),
            ("arrow", [key1, other, third], 2),
            ("delete", [key1, other], 0),
            ("move", [other, key1], 0),
        ):
            await _act(ui, action)
            await _stores(ui, stored)
            await wait_until(
                ui.pilot,
                lambda row=row, stored=stored: (
                    _table(ui).cursor_row == row and ui.key.value == stored[row][0]
                ),
                what=f"the form after {action}",
            )
        # Typing and then putting the text back is nothing typed either.
        shown = ui.body.text
        await _type(ui, body="x")
        await _type(ui, body=shown)
        await _act(ui, "arrow")
        await settle(ui.pilot)
        assert pushed == []
        assert _table(ui).cursor_row == 1


@pytest.mark.parametrize("kind", KINDS)
async def test_own_row_and_impossible_move_keep_the_text_unasked(
    kind, tmp_path, monkeypatch
):
    async with _open_first(kind, tmp_path, monkeypatch) as ui:
        await _three_entries(ui)
        await _type(ui, key="fresh", body="typed")
        up = (
            "personas-lore-entry-move-up"
            if kind == "lore"
            else "personas-dict-entry-up"
        )
        ui.screen.query_one(f"#{up}", Button).press()
        await settle(ui.pilot)
        _table(ui).focus()
        await ui.pilot.press("enter")
        await settle(ui.pilot)
        assert ui.app.screen is ui.screen
        assert (ui.key.value, ui.body.text) == ("fresh", "typed")


@pytest.mark.parametrize("answer", ("save-continue", "discard-continue"))
@pytest.mark.parametrize("kind", KINDS)
async def test_in_item_question_leaves_the_settings_draft_alone(
    kind, answer, tmp_path, monkeypatch
):
    async with _open_first(kind, tmp_path, monkeypatch) as ui:
        await _three_entries(ui)
        name = ui.screen.query_one(f"#personas-{ui.prefix}-name", Input)
        name.value = "Renamed"
        await _type(ui, key="fresh", body="typed")
        await _act(ui, "arrow")
        assert await _asked_in_item(ui) == f"Affected: new {kind} entry"
        await _answer(ui, answer)
        assert ui.key.value == "other"
        detail = ui.screen._selected_settings_detail()
        assert name.value == "Renamed" and detail.has_unsaved_settings


def _status(ui):
    return str(ui.screen.query_one(f"#personas-{ui.prefix}-status", Static).renderable)


async def _until(predicate):
    # Not wait_until: the pilot waits for the screen, which may be busy storing.
    deadline = time.monotonic() + 60
    while not predicate():
        assert time.monotonic() < deadline
        await asyncio.sleep(0.02)


def _hold(ui, monkeypatch, operation):
    """Hold the next ``operation`` until the returned release is set."""
    started, release = threading.Event(), threading.Event()
    if ui.kind == "lore":
        name = {"add": "create", "update": "update"}[operation]
        store = getattr(WorldBookManager, f"{name}_world_book_entry")

        def held(*args, **kwargs):
            started.set()
            assert release.wait(120)
            return store(*args, **kwargs)

        monkeypatch.setattr(WorldBookManager, f"{name}_world_book_entry", held)
    else:
        service = ui.screen._dictionary_scope_service()
        store = getattr(service, f"{operation}_entry")

        async def held(*args, **kwargs):
            started.set()
            assert await asyncio.to_thread(release.wait, 120)
            return await store(*args, **kwargs)

        monkeypatch.setattr(service, f"{operation}_entry", held)
    return started, release


async def _leave_a_failed_delete_reload(ui, monkeypatch):
    """Delete the first dictionary entry, but keep the old rows on screen."""
    service = ui.screen._dictionary_scope_service()
    read = service.get_dictionary

    async def unreadable(*_args, **_kwargs):
        raise OSError("deliberate reload failure")

    monkeypatch.setattr(service, "get_dictionary", unreadable)
    await _act(ui, "delete")
    await wait_until(
        ui.pilot, lambda: "Reload failed" in _status(ui), what="the failed reload"
    )
    monkeypatch.setattr(service, "get_dictionary", read)


@pytest.mark.parametrize(
    ("stored", "action"),
    [("add", "row"), ("add", "move"), ("update", "move"), ("update", "delete")],
)
@pytest.mark.parametrize("kind", KINDS)
async def test_action_chosen_while_the_text_is_being_stored_is_done_unasked(
    kind, stored, action, tmp_path, monkeypatch
):
    """The form still holds the text then, and a Save would store it twice."""
    async with _open_first(kind, tmp_path, monkeypatch) as ui:
        await _three_entries(ui)
        await _type(ui, key="fresh" if stored == "add" else None, body="typed")
        started, release = _hold(ui, monkeypatch, stored)
        detail = ui.screen._selected_settings_detail()
        posted, post = [], detail.post_message
        monkeypatch.setattr(
            detail, "post_message", lambda m: posted.append(type(m)) or post(m)
        )
        ui.screen.query_one(f"#personas-{ui.prefix}-entry-{stored}", Button).press()
        await _until(started.is_set)
        if action == "row":
            _table(ui).move_cursor(row=1)
        else:
            await _act(ui, action)
        await _until(lambda: EntryDraftAtRisk in posted)
        release.set()
        key1, other, third = SEEDED.items()
        fresh = ("fresh", "typed")
        expected = {
            ("add", "row"): [key1, other, third, fresh],
            ("add", "move"): [other, key1, third, fresh],
            ("update", "move"): [other, ("key1", "typed"), third],
            ("update", "delete"): [other, third],
        }
        await _stores(ui, expected[stored, action])
        assert ui.app.screen is ui.screen
        if action == "row":
            assert (ui.key.value, _table(ui).cursor_row) == ("other", 1)


@pytest.mark.parametrize("shown", [True, False])
async def test_shifted_ids_under_the_question_drop_the_action_not_the_text(
    shown, tmp_path, monkeypatch
):
    """Dictionary ids are positions: the picked one may be another entry by then."""
    async with _open_first("dictionary", tmp_path, monkeypatch) as ui:
        await _three_entries(ui)
        await _type(ui, key="fresh", body="typed")
        await _act(ui, "delete")
        await _asked_in_item(ui)
        # Another delete or move was stored; its reload may have failed.
        ui.screen.query_one(PersonasDictionaryDetailWidget).acknowledge_entry_change(
            None
        )
        if shown:
            assert await ui.screen._reload_selected_dictionary_entries()
        await _answer(ui, "save-continue")
        assert (ui.key.value, ui.body.text) == ("fresh", "typed")
        assert await ui.entries() == SEEDED
        assert "Choose the action again" in _status(ui)


async def test_save_that_refreshes_an_outdated_list_does_not_open_another_entry(
    tmp_path, monkeypatch
):
    async with _open_first("dictionary", tmp_path, monkeypatch) as ui:
        await _three_entries(ui)
        await _leave_a_failed_delete_reload(ui, monkeypatch)
        await _type(ui, key="fresh", body="typed")
        await _act(ui, "arrow")  # "other" here, but "third" once the list is read
        await _asked_in_item(ui)
        await _answer(ui, "save-continue")
        _, other, third = SEEDED.items()
        await _stores(ui, [other, third, ("fresh", "typed")])
        assert (ui.key.value, _table(ui).cursor_row) == ("other", 0)
        assert "Choose the action again" in _status(ui)


async def test_text_typed_while_a_delete_is_stored_is_tied_to_no_entry(
    tmp_path, monkeypatch
):
    """The deleted position names the next entry, whose row must still ask."""
    async with _open_first("dictionary", tmp_path, monkeypatch) as ui:
        await _three_entries(ui)
        await _leave_a_failed_delete_reload(ui, monkeypatch)
        await _type(ui, key="fresh", body="typed")
        assert await ui.screen._reload_selected_dictionary_entries()
        await _asked_in_item(ui)
        await _answer(ui, "stay")
        assert (ui.key.value, ui.body.text) == ("fresh", "typed")
        _table(ui).focus()
        await ui.pilot.press("enter")
        await _asked_in_item(ui)
        await _answer(ui, "discard-continue")
        assert (ui.key.value, _table(ui).cursor_row) == ("other", 0)


@pytest.mark.parametrize("kind", KINDS)
async def test_text_typed_during_the_save_is_kept_and_said(kind, tmp_path, monkeypatch):
    async with _open_first(kind, tmp_path, monkeypatch) as ui:
        await _three_entries(ui)
        await _type(ui, key="fresh", body="typed")
        await _act(ui, "delete")
        await _asked_in_item(ui)
        started, release = _hold(ui, monkeypatch, "add")
        ui.app.screen.query_one("#roleplay-draft-save-continue", Button).press()
        await _until(started.is_set)
        ui.body.text = "typed since"
        release.set()
        await _back(ui)
        await settle(ui.pilot)
        assert (ui.key.value, ui.body.text) == ("fresh", "typed since")
        assert await ui.entries() == {**SEEDED, "fresh": "typed"}
        assert "typed since" in _status(ui)


@pytest.mark.parametrize("kind", KINDS)
async def test_draft_on_a_middle_row_keeps_its_row(kind, tmp_path, monkeypatch):
    """Row 0 is also where a reload puts the cursor, so it can hide a lost row."""
    async with _open_first(kind, tmp_path, monkeypatch) as ui:
        await _three_entries(ui)
        await _act(ui, "arrow")
        await wait_until(ui.pilot, lambda: ui.key.value == "other", what="row 1")
        await _type(ui, body="edited")
        await _act(ui, "arrow")
        await _asked_in_item(ui)
        await _answer(ui, "stay")
        assert (ui.key.value, ui.body.text) == ("other", "edited")
        assert _table(ui).cursor_row == 1
        up = "lore-entry-move-up" if kind == "lore" else "dict-entry-up"
        ui.screen.query_one(f"#personas-{up}", Button).press()
        await _asked_in_item(ui)
        await _answer(ui, "save-continue")
        key1, _, third = SEEDED.items()
        await _stores(ui, [("other", "edited"), key1, third])


async def test_validation_finding_asks_before_opening_its_entry(tmp_path, monkeypatch):
    async with _open_first("dictionary", tmp_path, monkeypatch) as ui:
        service = ui.screen._dictionary_scope_service()
        await service.add_entry(
            ui.ids[0],
            {"pattern": "never", "replacement": "keep", "probability": 0},
            mode="local",
        )
        assert await ui.screen._reload_selected_dictionary_entries()
        await settle(ui.pilot)
        findings = ui.screen.query_one("#personas-dict-validation")
        detail = ui.screen._selected_settings_detail()
        index = [str(f.entry_id) for f in detail._validation_findings].index(
            detail.entry_ids_in_order()[1]
        )
        await _type(ui, key="fresh", body="typed")
        for answer in ("stay", "discard-continue"):
            findings.focus()
            findings.highlighted = index
            await ui.pilot.press("enter")
            await _asked_in_item(ui)
            await _answer(ui, answer)
            shown = ("fresh", 0) if answer == "stay" else ("never", 1)
            assert (ui.key.value, _table(ui).cursor_row) == shown


async def test_revert_confirmation_names_the_unadded_text(tmp_path, monkeypatch):
    async with _open_first("dictionary", tmp_path, monkeypatch) as ui:
        detail = ui.screen._selected_settings_detail()

        async def revert(button):
            detail.post_message(DictionaryVersionRevertRequested(1))
            await wait_until(
                ui.pilot,
                lambda: (
                    isinstance(ui.app.screen, ConfirmationDialog)
                    and bool(ui.app.screen.query(button))
                ),
                what="the revert confirmation",
            )
            message = ui.app.screen.message
            ui.app.screen.query_one(button, Button).press()
            await wait_until(
                ui.pilot,
                lambda: ui.app.screen is ui.screen and not ui.screen._io_dialog_active,
                what="the end of the revert",
            )
            await settle(ui.pilot)
            return message

        assert "will be lost" not in await revert("#cancel-button")
        await _type(ui, key="fresh", body="typed")
        assert "will be lost" in await revert("#cancel-button")
        assert (ui.key.value, ui.body.text) == ("fresh", "typed")
        assert "will be lost" in await revert("#confirm-button")
        assert ui.key.value != "fresh"
        assert not _chip(ui)
