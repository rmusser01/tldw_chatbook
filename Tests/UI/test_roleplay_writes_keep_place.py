"""A write to a lore book or chat dictionary leaves the items list where it is.

Spec 1.5.6 "Writes": every Roleplay write reloads the list from the anchor, so
the cursor and the rows in view stay put. Every write here goes through the
screen's own controls, on a file-backed ChaChaNotes, with the list scrolled
away from both the cursor and the top.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest
from textual.widgets import Button, DataTable, Input, Switch, TextArea

import tldw_chatbook.app  # noqa: F401  -- collection-time import (lessons-testing-evidence: Tests/UI RecoveryRequired at setup)
import tldw_chatbook.UI.Persona_Modules.roleplay_frame_state as frame_state
from Tests.UI.roleplay_frame_harness import (
    list_state,
    open_styled_roleplay,
    painted_option_rows,
    select_roleplay_item,
    settle,
    start_new,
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
from tldw_chatbook.UI.Screens import personas_screen as personas_screen_module

pytestmark = [pytest.mark.bootstrap_profile, pytest.mark.asyncio]

KINDS = ("dictionary", "lore")
#: "Untitled …" sorts between the two groups, so a new item lands in view.
NAMES = [f"Book {n:02d}" for n in range(12)] + [f"Zed {n:02d}" for n in range(12, 38)]
OPEN = "Book 05"


@pytest.fixture
def stores(tmp_path, mock_app_instance):
    """Real lore and dictionary stores on one file-backed database."""
    db = CharactersRAGDB(tmp_path / "chachanotes.db", "keep-place")
    dictionaries = LocalChatDictionaryService(
        db, history_store_path=tmp_path / "dictionary-history.json"
    )
    mock_app_instance.chat_dictionary_scope_service = ChatDictionaryScopeService(
        local_service=dictionaries, server_service=None
    )
    yield SimpleNamespace(db=db, dictionaries=dictionaries, lore=WorldBookManager(db))
    db.close_connection()


def _records(stores, kind: str) -> dict[str, dict]:
    """The kind's stored items by name."""
    if kind == "lore":
        listed = stores.lore.list_world_books(True)
    else:
        listed = stores.dictionaries.list_dictionaries(
            include_inactive=True, limit=1000
        )["dictionaries"]
    return {record["name"]: record for record in listed}


def _seed(stores, kind: str, names: list[str]) -> None:
    for name in names:
        if kind == "lore":
            stores.lore.create_world_book(name)
        else:
            stores.dictionaries.create_dictionary({"name": name})


def _place(item_list) -> tuple[str | None, list[tuple[str, list[int]]]]:
    """The cursor's row, and the first three rows in view with their screen lines."""
    ids = item_list.loaded_ids()
    painted = sorted(painted_option_rows(item_list).items())
    return item_list.highlighted_id(), [(ids[i], lines) for i, lines in painted[:3]]


async def _show(pilot, kind: str):
    screen = pilot.app.screen
    mode = frame_state.MODE_FOR_KIND[kind]
    assert await pilot.click(f"#personas-mode-{mode}")
    await wait_until(
        pilot,
        lambda: screen.state.active_mode == mode and list_state(screen).items,
        what=f"the {mode} list",
    )
    await settle(pilot)
    return screen, screen.query_one("#personas-library-rows")


async def _scroll_away(pilot, item_list, y: float) -> None:
    """The cursor on the list's last row, then the scrollbar away from it."""
    item_list.focus()
    await pilot.press("end")
    await wait_until(
        pilot,
        lambda: (
            not item_list.more_available
            and item_list.highlighted == item_list.option_count - 1
        ),
        what="the cursor on the last row",
    )
    item_list.scroll_to(y=y, animate=False, immediate=True)
    await pilot.pause()


async def _written(pilot, screen, before: int) -> None:
    """The write's own reload of the list landed."""

    def landed() -> bool:
        fence = screen._window_state.rows_fence
        return fence is not None and fence.generation > before

    await wait_until(pilot, landed, what="the reload after the write")
    await settle(pilot)


# ---- the writes ----


def _press(screen, selector: str) -> None:
    button = screen.query_one(selector, Button)
    assert not button.disabled, selector
    button.press()


def _confirm(monkeypatch, screen, name: str) -> None:
    async def yes(_subject) -> bool:
        return True

    monkeypatch.setattr(screen, name, yes)


async def _space(pilot, screen, kind, monkeypatch):
    await pilot.press("space")
    return lambda records: not records["Zed 37"]["enabled"]


async def _enabled_switch(pilot, screen, kind, monkeypatch):
    screen.query_one("#personas-lore-enabled", Switch).value = False
    return lambda records: not records[OPEN]["enabled"]


async def _rename(pilot, screen, kind, monkeypatch):
    prefix = "lore" if kind == "lore" else "dict"
    screen.query_one(f"#personas-{prefix}-name", Input).value = "Zed 99"
    await pilot.pause()
    _press(screen, f"#personas-{prefix}-settings-save")
    return lambda records: "Zed 99" in records and OPEN not in records


async def _add_entry(pilot, screen, kind, monkeypatch):
    if kind == "lore":
        screen.query_one("#personas-lore-entry-keys", Input).value = "key"
        screen.query_one("#personas-lore-entry-content", TextArea).text = "content"
        _press(screen, "#personas-lore-entry-add")
    else:
        screen.query_one("#personas-dict-entry-pattern", Input).value = "pattern"
        screen.query_one("#personas-dict-entry-replacement", TextArea).text = "text"
        _press(screen, "#personas-dict-entry-add")
    return lambda _records: _meta(screen, OPEN).startswith("1 ")


async def _revert(pilot, screen, kind, monkeypatch):
    _confirm(monkeypatch, screen, "_confirm_dictionary_revert")
    table = screen.query_one("#personas-dict-versions-table", DataTable)
    assert table.row_count == 2
    table.move_cursor(row=1)
    await pilot.pause()
    _press(screen, "#personas-dict-version-revert")
    return lambda records: records[OPEN]["description"] != "second"


async def _delete_open(pilot, screen, kind, monkeypatch):
    _confirm(monkeypatch, screen, "_confirm_delete")
    _press(screen, "#personas-delete")
    return lambda records: OPEN not in records


async def _delete_marked(pilot, screen, kind, monkeypatch):
    """The marks bar goes with the deleted rows, so the list grows by one line."""
    _confirm(monkeypatch, screen, "_confirm_delete")
    _press(screen, "#personas-library-marks-delete")
    return lambda records: not {"Book 00", "Book 01"} & set(records)


def _meta(screen, name: str) -> str:
    return next(item.meta for item in list_state(screen).items if item.name == name)


IN_PLACE = {
    "space": (_space, KINDS),
    "enabled switch": (_enabled_switch, ("lore",)),
    "rename": (_rename, KINDS),
    "entry": (_add_entry, KINDS),
    "revert": (_revert, ("dictionary",)),
    "delete the open one": (_delete_open, KINDS),
    "delete the marked ones": (_delete_marked, KINDS),
}


@pytest.mark.parametrize(
    ("write", "kind"),
    [
        pytest.param(write, kind, id=f"{name}-{kind}")
        for name, (write, kinds) in IN_PLACE.items()
        for kind in kinds
    ],
)
async def test_a_write_leaves_the_cursor_and_the_rows_in_view(
    write, kind, stores, mock_app_instance, monkeypatch
):
    """The open row is in view, the cursor is not. Two windows of dictionaries
    are loaded (lore books are always all read)."""
    monkeypatch.setattr(personas_screen_module, "PERSONAS_LIBRARY_PAGE_SIZE", 19)
    _seed(stores, kind, NAMES)
    open_id = _records(stores, kind)[OPEN]["id"]
    if write is _revert:
        stores.dictionaries.update_dictionary(open_id, {"description": "second"})
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(220, 55), character_db=stores.db
    ) as pilot:
        screen, item_list = await _show(pilot, kind)
        await select_roleplay_item(pilot, screen, f"{kind}:{open_id}")
        await settle(pilot)
        assert screen.state.selected_entity_name == OPEN
        if write is _delete_marked:
            for option_id in item_list.loaded_ids()[:2]:  # above the rows in view
                item_list.toggle_mark(option_id)
        await _scroll_away(pilot, item_list, 4.6)
        place, count = _place(item_list), item_list.option_count
        assert count == 38
        assert item_list.highlighted not in painted_option_rows(item_list)
        before = screen._window_state.generation
        done = await write(pilot, screen, kind, monkeypatch)
        await _written(pilot, screen, before)
        assert done(_records(stores, kind))
        assert item_list.option_count == len(_records(stores, kind))
        assert _place(item_list) == place


@pytest.mark.parametrize("kind", KINDS)
async def test_renaming_the_first_row_in_view_leaves_the_rows_below_it(
    kind, stores, mock_app_instance, monkeypatch
):
    """The cursor is elsewhere, so the view does not go with the renamed row."""
    _seed(stores, kind, NAMES)
    open_id = _records(stores, kind)[OPEN]["id"]
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(220, 55), character_db=stores.db
    ) as pilot:
        screen, item_list = await _show(pilot, kind)
        await select_roleplay_item(pilot, screen, f"{kind}:{open_id}")
        await settle(pilot)
        await _scroll_away(pilot, item_list, 2 * NAMES.index(OPEN))
        (cursor, rows), before = _place(item_list), screen._window_state.generation
        assert rows[0][0] == f"{kind}:{open_id}"
        await _rename(pilot, screen, kind, monkeypatch)
        await _written(pilot, screen, before)
        assert "Zed 99" in _records(stores, kind)
        left = [option_id for option_id, _lines in rows[1:]]
        now = _place(item_list)
        assert now[0] == cursor
        assert [option_id for option_id, _lines in now[1]][:2] == left


def _seed_renamed(stores, kind: str, count: int) -> str:
    """``count`` items; the open one's first name sorts last. Its option id."""
    names = [f"Book {n:02d}" for n in range(count)]
    _seed(stores, kind, ["Zed 99" if name == OPEN else name for name in names])
    open_id = _records(stores, kind)["Zed 99"]["id"]
    if kind == "lore":
        stores.lore.update_world_book(open_id, name=OPEN)
    else:
        stores.dictionaries.update_dictionary(open_id, {"name": OPEN})
    return f"{kind}:{open_id}"


@pytest.mark.parametrize(
    ("write", "kind", "count"),
    [
        (_rename, "dictionary", 100),  # past the loaded rows
        (_revert, "dictionary", 100),
        (_rename, "dictionary", 38),
        (_rename, "lore", 38),
    ],
)
async def test_a_renamed_item_under_a_cursor_in_view_takes_the_cursor_along(
    write, kind, count, stores, mock_app_instance, monkeypatch
):
    monkeypatch.setattr(personas_screen_module, "PERSONAS_LIBRARY_PAGE_SIZE", 30)
    option_id = _seed_renamed(stores, kind, count)
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(220, 55), character_db=stores.db
    ) as pilot:
        screen, item_list = await _show(pilot, kind)
        await select_roleplay_item(pilot, screen, option_id)
        await settle(pilot)
        assert item_list.highlighted_id() == option_id
        assert (item_list.option_count < count) == (count == 100)
        before = screen._window_state.generation
        await write(pilot, screen, kind, monkeypatch)
        await _written(pilot, screen, before)
        assert "Zed 99" in _records(stores, kind)
        await wait_until(
            pilot,
            lambda: item_list.highlighted_id() == option_id,
            what="the cursor on the renamed item",
        )
        await settle(pilot)
        assert item_list.highlighted == item_list.option_count - 1 == count - 1
        assert item_list.highlighted in painted_option_rows(item_list)


async def test_a_cursor_moved_while_a_revert_reloads_the_list_stays_there(
    stores, mock_app_instance, monkeypatch
):
    """The revert renames the open row past the loaded ones, and the cursor was
    on it: the newer move wins over following it. (A toggle or a settings save
    holds the screen's messages, so no key moves the cursor meanwhile.)"""
    monkeypatch.setattr(personas_screen_module, "PERSONAS_LIBRARY_PAGE_SIZE", 30)
    option_id = _seed_renamed(stores, "dictionary", 100)
    real = stores.dictionaries.list_dictionaries
    entered, gate = threading.Event(), threading.Event()

    def held(*args, **kwargs):
        entered.set()
        gate.wait(60)
        return real(*args, **kwargs)

    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(220, 55), character_db=stores.db
    ) as pilot:
        screen, item_list = await _show(pilot, "dictionary")
        await select_roleplay_item(pilot, screen, option_id)
        await settle(pilot)
        item_list.focus()
        await pilot.pause()
        before = screen._window_state.generation
        try:
            with monkeypatch.context() as slow:
                slow.setattr(stores.dictionaries, "list_dictionaries", held)
                await _revert(pilot, screen, "dictionary", monkeypatch)
                await wait_until(pilot, entered.is_set, what="the reload's read")
                await pilot.press("down", "down")
                cursor = item_list.highlighted_id()
                assert cursor != option_id
        finally:
            gate.set()
        await _written(pilot, screen, before)
        assert item_list.highlighted_id() == cursor


@pytest.mark.parametrize("kind", KINDS)
async def test_a_write_with_a_search_on_keeps_the_place_in_its_results(
    kind, stores, mock_app_instance
):
    _seed(stores, kind, NAMES + [f"Book {n}" for n in range(100, 160)])
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(220, 55), character_db=stores.db
    ) as pilot:
        screen, item_list = await _show(pilot, kind)
        screen.query_one("#personas-library-search", Input).value = "Book"
        await wait_until(
            pilot, lambda: item_list.option_count == 72, what="the search's results"
        )
        await settle(pilot)
        await _scroll_away(pilot, item_list, 5)
        assert item_list.highlighted not in painted_option_rows(item_list)
        place, before = _place(item_list), screen._window_state.generation
        await pilot.press("space")
        await _written(pilot, screen, before)
        assert not _records(stores, kind)["Book 159"]["enabled"]
        assert item_list.option_count == 72
        assert _place(item_list) == place


async def _duplicate(pilot, screen):
    _press(screen, "#personas-duplicate")
    return f"{OPEN} (copy)"


async def _create(pilot, screen):
    await start_new(pilot)
    return {
        "lore": "Untitled world book",
        "dictionaries": "Untitled dictionary",
    }[screen.state.active_mode]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("make", [_duplicate, _create])
async def test_a_new_item_that_lands_in_view_moves_no_row_above_it(
    make, kind, stores, mock_app_instance, monkeypatch
):
    """A create opens its item, so the cursor goes to it, as a character's does."""
    monkeypatch.setattr(personas_screen_module, "PERSONAS_LIBRARY_PAGE_SIZE", 19)
    _seed(stores, kind, NAMES)
    open_id = _records(stores, kind)[OPEN]["id"]
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(220, 55), character_db=stores.db
    ) as pilot:
        screen, item_list = await _show(pilot, kind)
        await select_roleplay_item(pilot, screen, f"{kind}:{open_id}")
        await settle(pilot)
        await _scroll_away(pilot, item_list, 4.6)
        place, before = _place(item_list), screen._window_state.generation
        name = await make(pilot, screen)
        await _written(pilot, screen, before)
        new_id = f"{kind}:{_records(stores, kind)[name]['id']}"
        assert item_list.option_count == 39
        assert item_list.active_id == new_id
        assert _place(item_list) == (new_id, place[1])


async def test_a_write_keeps_every_dictionary_past_row_200_loaded(
    stores, mock_app_instance
):
    names = [f"Book {n:03d}" for n in range(230)]
    _seed(stores, "dictionary", names)
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(220, 55), character_db=stores.db
    ) as pilot:
        screen, item_list = await _show(pilot, "dictionary")
        assert item_list.option_count == 200
        await _scroll_away(pilot, item_list, 100)
        place, before = _place(item_list), screen._window_state.generation
        await pilot.press("space")
        await _written(pilot, screen, before)
        assert not _records(stores, "dictionary")["Book 229"]["enabled"]
        assert item_list.option_count == 230
        assert _place(item_list) == place


# ---- another list starts afresh ----


async def _search(pilot, screen, kind, stores, monkeypatch):
    screen.query_one("#personas-library-search", Input).value = "Book"


async def _switch_away_and_back(pilot, screen, kind, stores, monkeypatch):
    assert await pilot.click("#personas-mode-characters")
    await settle(pilot)
    assert await pilot.click(f"#personas-mode-{frame_state.MODE_FOR_KIND[kind]}")


async def _fail_then_retry(pilot, screen, kind, stores, monkeypatch):
    target, name = {
        "lore": (WorldBookManager, "list_world_books"),
        "dictionary": (stores.dictionaries, "list_dictionaries"),
    }[kind]

    def fail(*_args, **_kwargs):
        raise RuntimeError("the read failed")

    with monkeypatch.context() as broken:
        broken.setattr(target, name, fail)
        await pilot.press("space")
        await wait_until(
            pilot, lambda: not list_state(screen).items, what="the failed read"
        )
        await settle(pilot)
    _press(screen, "#personas-library-retry")


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("show", [_search, _switch_away_and_back, _fail_then_retry])
async def test_another_list_starts_at_its_top(
    show, kind, stores, mock_app_instance, monkeypatch
):
    _seed(stores, kind, [f"Book {n:03d}" for n in range(100)])
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(220, 55), character_db=stores.db
    ) as pilot:
        screen, item_list = await _show(pilot, kind)
        await select_roleplay_item(pilot, screen, index=0, load=False)
        item_list.focus()
        item_list.scroll_to(y=30, animate=False, immediate=True)
        await pilot.pause()
        assert item_list.scroll_y == 30
        before = screen._window_state.generation
        await show(pilot, screen, kind, stores, monkeypatch)
        await wait_until(
            pilot,
            lambda: (
                screen._window_state.generation > before
                and item_list.option_count == 100
            ),
            what="the list shown afresh",
        )
        await settle(pilot)
        assert item_list.option_count == 100
        assert item_list.scroll_y == 0
