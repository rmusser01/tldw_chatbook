"""Roleplay frame B2a: the items list mounted on a real ChaChaNotes (spec 1.5.6).

Database windows, load-through, the fence and reload-from-anchor on the
styled mock tier and the DB-seeded full tier (348 and 5,000 characters), the
CI counts per settled keystroke (AC#8, AC#10), the marks bar (AC#5), the
persona exhaustion paging (AC#6) and the visit-lifecycle hooks (AC#11).
Mounts ``PersonasScreen``: bootstrap profile, admission-sensitive step.
"""

from __future__ import annotations

import asyncio
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from textual import events
from textual.app import App, ComposeResult
from textual.reactive import reactive
from textual.screen import Screen
from textual.widget import Widget
from textual.widgets import Button, Input, Static, TextArea
from textual.worker import WorkerState

import tldw_chatbook.app  # noqa: F401  -- collection-time import (lessons-testing-evidence: Tests/UI RecoveryRequired at setup)
import tldw_chatbook.UI.Persona_Modules.roleplay_frame_state as frame_state
import tldw_chatbook.UI.Screens.personas_screen as personas_screen_module
from Tests.UI.roleplay_frame_harness import (
    CHOOSER_OPTIONS_ID,
    ISOLDE,
    VOLUME_SIZES,
    StyledRoleplayMockApp,
    also_in_targets,
    fake_file_picker,
    highlighted_item_id,
    item_at,
    list_state,
    no_match_lines,
    open_styled_roleplay,
    open_volume_db,
    painted_rows,
    painted_text,
    roleplay_full_app,
    select_roleplay_item,
    settle,
    start_new,
    styled_tiers,
    visible_item_ids,
    volume_db_path,
    wait_for_chooser,
    wait_until,
)
from tldw_chatbook.Character_Chat import Character_Chat_Lib
from tldw_chatbook.Character_Chat.character_events import CharacterCardChanged
from tldw_chatbook.UI.Navigation.main_navigation import MainNavigationBar
from tldw_chatbook.UI.Screens.personas_screen import PersonasScreen
from tldw_chatbook.Widgets.AppFooterStatus import AppFooterStatus
from tldw_chatbook.Widgets.confirmation_dialog import (
    ConfirmationDialog,
    UnsavedChangesDialog,
)
from tldw_chatbook.Widgets.Persona_Widgets.personas_library_pane import (
    PersonasLibraryPane,
    RoleplayItemList,
)

pytestmark = [pytest.mark.bootstrap_profile, pytest.mark.asyncio]

SIZE = (120, 36)


@pytest.fixture
def volume_348(tmp_path_factory, tmp_path):
    db = open_volume_db(tmp_path, volume_db_path(tmp_path_factory, 348))
    yield db
    with db.quiesce_connections(timeout_seconds=5):
        assert db.registered_connection_count() == 0


def _db_ids(db) -> list[str]:
    """Every visible character's option id, in the list's name order."""
    rows = db.list_character_cards_page(limit=100_000, offset=0)
    return [f"character:{row['id']}" for row in rows]


async def _to_the_end(pilot, screen) -> None:
    item_list = screen.query_one(RoleplayItemList)
    item_list.focus()
    await pilot.press("end")
    await wait_until(
        pilot,
        lambda: not item_list.more_available,
        what="every window loaded",
    )
    await settle(pilot)


# ---- AC#7: the window rules on a real database ----


async def test_a_selection_past_row_200_restores(mock_app_instance, volume_348):
    target = volume_348.list_character_cards_page(limit=1, offset=300)[0]
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        assert len(visible_item_ids(screen)) == 200
        screen._pending_restore = {
            "kind": "character",
            "id": str(target["id"]),
            "name": target["name"],
            "preview": None,
        }
        await screen._apply_pending_restore()
        option_id = f"character:{target['id']}"
        await wait_until(
            pilot,
            lambda: highlighted_item_id(screen) == option_id,
            what="the restored row past row 200",
        )
        assert screen.query_one(RoleplayItemList).active_id == option_id
        assert len(visible_item_ids(screen)) > 300


async def test_an_insert_and_a_delete_ahead_then_the_end_keep_every_id_once(
    mock_app_instance, volume_348
):
    """RP-080's class: writes ahead of the loaded end reload from the anchor."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        cursor = visible_item_ids(screen)[150]
        await select_roleplay_item(pilot, screen, cursor, load=False)
        volume_348.add_character_card({"name": "Aaron Early", "description": "x"})
        await screen.refresh_character_library_list(None)
        await settle(pilot)
        assert highlighted_item_id(screen) == cursor
        doomed = volume_348.list_character_cards_page(limit=1, offset=5)[0]
        volume_348.soft_delete_character_card(doomed["id"], doomed["version"])
        await screen.refresh_character_library_list(None)
        await settle(pilot)
        assert highlighted_item_id(screen) == cursor
        await _to_the_end(pilot, screen)
        ids = visible_item_ids(screen)
        assert len(ids) == len(set(ids))
        assert list(ids) == _db_ids(volume_348)
        assert f"character:{doomed['id']}" not in ids


async def test_deleting_the_cursor_row_past_row_200_leaves_the_cursor_on_its_neighbour(
    mock_app_instance, volume_348
):
    """Spec 1.5.6 "Writes" and load-through: a delete reloads from the anchor,
    every loaded row stays loaded, and the cursor takes the deleted row's
    neighbour at the same index (never row 0)."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        await _to_the_end(pilot, screen)
        before = visible_item_ids(screen)
        doomed, neighbour = before[250], before[251]
        await select_roleplay_item(pilot, screen, doomed, load=False)
        record = volume_348.get_character_card_by_id(int(doomed.split(":")[1]))
        volume_348.soft_delete_character_card(record["id"], record["version"])
        await screen.refresh_character_library_list(None)
        await settle(pilot)
        after = visible_item_ids(screen)
        assert len(after) == len(before) - 1 and doomed not in after
        assert highlighted_item_id(screen) == neighbour
        assert after.index(neighbour) == 250


async def test_a_write_while_a_typed_search_waits_brings_no_place_from_the_old_list(
    mock_app_instance, volume_348
):
    """The searched list starts at its top with one window: where the user
    stood in the list the search replaces means nothing in it."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        await _to_the_end(pilot, screen)
        screen.state.search_query = "Seeded"  # typed; its own read has not started
        await screen.refresh_character_library_list(None)
        await settle(pilot)
        searched = _listed(volume_348, query="Seeded")
        assert list(visible_item_ids(screen)) == searched[:200]
        assert screen.query_one(RoleplayItemList).scroll_y == 0


async def test_a_late_window_from_a_superseded_query_is_dropped(
    mock_app_instance, volume_348, monkeypatch
):
    gate = threading.Event()
    blocked = threading.Event()
    original = personas_screen_module.get_character_page_for_ui

    def gated(db, **kwargs):
        if kwargs.get("search_term") and "0001" in kwargs["search_term"]:
            blocked.set()
            gate.wait(10)
        return original(db, **kwargs)

    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        monkeypatch.setattr(personas_screen_module, "get_character_page_for_ui", gated)
        screen.state.search_query = "Character 0001"
        older = asyncio.create_task(screen._reload_character_page())
        await wait_until(pilot, blocked.is_set, what="the older window in flight")
        screen.state.search_query = "Character 0002"
        await screen._reload_character_page()
        gate.set()
        await older
        await settle(pilot)
        item_list = screen.query_one(RoleplayItemList)
        names = [item_list.row(oid).name for oid in visible_item_ids(screen)]
        assert names == ["Character 0002"]


async def test_scrolling_to_the_end_then_searching_and_clearing_skips_no_name(
    mock_app_instance, volume_348
):
    """AC#4 (RP-080: on dev about 41 names were skipped across page edges)."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        await _to_the_end(pilot, screen)
        search = screen.query_one("#personas-library-search", Input)
        search.value = "Character 03"
        await wait_until(
            pilot,
            lambda: len(visible_item_ids(screen)) == 48,
            what="the search results",
        )
        search.value = ""
        await wait_until(
            pilot,
            lambda: len(visible_item_ids(screen)) == 200,
            what="the cleared list's first window",
        )
        await _to_the_end(pilot, screen)
        ids = visible_item_ids(screen)
        assert list(ids) == _db_ids(volume_348)
        assert len(ids) == 348 + 1


# ---- Personas paged until exhausted (RP-093; Review Focus 2) ----


def _persona_service(records: list[dict], *, ignore_offset: bool = False):
    calls: list[tuple[int, int]] = []

    async def list_persona_profiles(
        mode="local", active_only=False, include_deleted=False, limit=100, offset=0
    ):
        calls.append((limit, offset))
        start = 0 if ignore_offset else offset
        return {"items": [dict(r) for r in records[start : start + limit]]}

    service = SimpleNamespace(
        list_persona_profiles=list_persona_profiles,
        get_persona_profile=AsyncMock(return_value=dict(records[0])),
    )
    return service, calls


def _personas(count: int) -> list[dict]:
    """Newest first, as the local store lists them; Default Narrator is oldest."""
    records = [
        {
            "id": f"p-{n:03d}",
            "name": f"Persona {n:03d}",
            "system_prompt": f"You are persona {n}.",
            "created_at": f"2026-10-01T00:{n % 60:02d}:00",
        }
        for n in range(count - 1, 0, -1)
    ]
    records.append(
        {
            "id": "p-narrator",
            "name": "Default Narrator",
            "system_prompt": "Narrate neutrally.",
            "created_at": "2026-01-01T00:00:00",
        }
    )
    return records


async def test_persona_paging_reads_until_a_short_page(mock_app_instance, volume_348):
    service, calls = _persona_service(_personas(114))
    mock_app_instance.character_persona_scope_service = service
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        assert await pilot.click("#personas-mode-personas")
        await settle(pilot)
        ids = visible_item_ids(screen)
        assert len(ids) == 114
        assert "persona:p-narrator" in ids
        assert calls == [(100, 0), (100, 100)]
        # AC#6 (spec 1.5.1): the pane's title counts every persona.
        pane = screen.query_one("#personas-library-pane")
        assert str(pane.border_title) == "Personas 114"


async def test_persona_paging_stops_when_a_page_adds_no_new_id(
    mock_app_instance, volume_348
):
    service, calls = _persona_service(_personas(150), ignore_offset=True)
    mock_app_instance.character_persona_scope_service = service
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        assert await pilot.click("#personas-mode-personas")
        await settle(pilot)
        assert len(visible_item_ids(screen)) == 100
        assert calls == [(100, 0), (100, 100)]


# ---- Titles and the 4-key find (spec 1.5.1, 1.6) ----


async def test_the_title_counts_the_kind_and_narrows_with_a_search(
    mock_app_instance, volume_348
):
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        pane = screen.query_one("#personas-library-pane")
        assert str(pane.border_title) == "Characters 349"
        screen.query_one("#personas-library-search", Input).value = "Character 03"
        await wait_until(
            pilot,
            lambda: str(pane.border_title) == "Characters 48 of 349",
            what="the narrowed title",
        )
        first = visible_item_ids(screen)[0]
        await select_roleplay_item(pilot, screen, first)
        await settle(pilot)
        assert str(pane.border_subtitle) == "#1 of 48"


async def test_enter_in_the_search_box_lands_on_the_first_match_before_the_debounce(
    mock_app_instance, volume_348
):
    """On dev, Enter within 0.2 s of the last keystroke used the previous
    result; B2a renders the pending search first (spec 1.6's 4-key find)."""
    target = volume_348.get_character_card_by_name("Character 0042")
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        await pilot.press("ctrl+f")
        await pilot.press(*"Character 0042")
        await pilot.press("enter")
        await wait_until(
            pilot,
            lambda: highlighted_item_id(screen) == f"character:{target['id']}",
            what="the first match under the cursor",
        )
        assert screen.focused is screen.query_one(RoleplayItemList)


async def test_enter_after_the_debounce_fired_lands_on_the_first_match_when_its_window_arrives(
    mock_app_instance, volume_348, monkeypatch
):
    """Enter after the 0.2 s debounce fired but before its window read returned:
    the cursor lands on the new first match when the rows arrive. Never on
    dev (where Enter used the previous result); B2a's window path had it
    until this test: the cursor stayed on rows the render then replaced, and
    ``set_options`` cleared it, so a second Enter opened nothing.

    The read returns 1 s after Enter. Enter no longer waits for it
    (TASK-33910.35), so the timer only has to outlive the key."""
    target = volume_348.get_character_card_by_name("Character 0042")
    page = personas_screen_module.get_character_page_for_ui
    release = threading.Event()
    reading = threading.Event()

    def held(db, **kwargs):
        if "0042" in str(kwargs.get("search_term") or ""):
            reading.set()
            release.wait(10)
        return page(db, **kwargs)

    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        monkeypatch.setattr(personas_screen_module, "get_character_page_for_ui", held)
        await pilot.press("ctrl+f", *"Character 0042")
        await wait_until(pilot, reading.is_set, what="the debounced search's read")
        assert screen._search_debounce_timer is None
        returns = threading.Timer(1.0, release.set)
        returns.start()
        try:
            await pilot.press("enter")
        finally:
            returns.cancel()
            release.set()
        await wait_until(
            pilot,
            lambda: highlighted_item_id(screen) == f"character:{target['id']}",
            what="the first match under the cursor",
        )
        assert screen.focused is screen.query_one(RoleplayItemList)


# ---- The one-row toolbar (frame slice B2b, spec 1.5.1; TASK-33787, RP-009) ----

_KINDS = ("characters", "personas", "lore", "dictionaries")
_TOOLBAR_PARTS = (
    "#personas-library-search",
    "#personas-library-import",
    "#personas-library-sort",
    "#personas-library-tag",
    "#personas-library-new",
)


def _seed_every_kind(mock_app_instance, db) -> None:
    """One item per kind whose name starts "Cha", so a "Cha" search keeps rows
    in every kind (348 characters named "Character NNNN" come with ``db``)."""
    from tldw_chatbook.Character_Chat.world_book_manager import WorldBookManager

    WorldBookManager(db).create_world_book("Charted Isles")
    service, _calls = _persona_service(
        [
            {
                "id": "p-cha",
                "name": "Chaplain",
                "system_prompt": "Bless the voyage.",
                "created_at": "2026-10-01T00:00:00",
            }
        ]
    )
    mock_app_instance.character_persona_scope_service = service
    mock_app_instance.chat_dictionary_scope_service = _dictionary_service(
        ("Chat slang", 2)
    )


async def _show_kind(pilot, screen, mode: str) -> None:
    """Switch kind as a mode chip does, and wait for that kind's rows."""
    kind = frame_state.KIND_FOR_MODE[mode]
    await screen._apply_mode(mode)
    await wait_until(
        pilot,
        lambda: (
            bool(visible_item_ids(screen))
            and all(i.startswith(f"{kind}:") for i in visible_item_ids(screen))
        ),
        what=f"the {mode} rows",
    )
    await settle(pilot)


def _search_and_list(screen) -> tuple[int, int, int]:
    """(search height, search content rows, the list's top row)."""
    search = screen.query_one("#personas-library-search", Input)
    return (
        search.region.height,
        search.content_region.height,
        screen.query_one(RoleplayItemList).region.y,
    )


@pytest.mark.parametrize(
    "size", [(80, 24), (120, 36), (160, 45)], ids=["80x24", "120x36", "160x45"]
)
async def test_the_focused_search_shows_what_you_type_and_nothing_moves(
    size, mock_app_instance, volume_348
):
    """TASK-33787 AC#1-#3 and #5 in every kind: the search box is one row at
    rest, focused, typed in and left, it paints the typed query, and the list
    keeps its row throughout. On dev, focus stacked an Input:focus border onto
    the one-row box: two rows tall, no content row, the typed text invisible
    and the list one row lower (RP-009; B2b fixes it)."""
    _seed_every_kind(mock_app_instance, volume_348)
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=size, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        search = screen.query_one("#personas-library-search", Input)
        item_list = screen.query_one(RoleplayItemList)
        for mode in _KINDS:
            await _show_kind(pilot, screen, mode)
            rest = _search_and_list(screen)
            search.focus()
            await settle(pilot)
            focused = _search_and_list(screen)
            await pilot.press(*"Cha")
            await wait_until(
                pilot,
                lambda: (
                    screen.state.search_query == "Cha"
                    and bool(visible_item_ids(screen))
                ),
                what=f"the {mode} search",
            )
            await settle(pilot)
            typed = _search_and_list(screen)
            painted = painted_text(screen, search.content_region)
            item_list.focus()
            await settle(pilot)
            left = _search_and_list(screen)
            assert rest == focused == typed == left, (mode, rest, focused, typed, left)
            assert rest[:2] == (1, 1), mode
            assert "Cha" in painted, (mode, painted)
            search.value = ""
            await wait_until(
                pilot, lambda: screen.state.search_query == "", what="cleared"
            )
            await settle(pilot)


@pytest.mark.parametrize(
    "size, ascii_glyphs",
    [
        ((80, 24), False),
        ((120, 36), False),
        ((160, 45), False),
        ((220, 55), False),
        ((80, 24), True),
    ],
    ids=["80x24", "120x36", "160x45", "220x55", "80x24-ascii"],
)
async def test_every_toolbar_control_is_whole_and_inside_the_pane(
    size, ascii_glyphs, mock_app_instance, volume_348
):
    """TASK-33787 AC#4 and B2b AC#1 in every kind: each control, the search
    box and the rail's collapse button lie inside the pane with their whole
    label painted, the toolbar takes at most 2 rows at 120 columns and 1 at
    160 and wider, and Import sits on the rail's title row (owner decision
    D2). In ASCII mode at 80x24 "Import..." is two cells wider than "Import…"
    and the collapse button spilled one cell past the pane (deferred minor
    T7a, new with B2b): the fit now shortens Import to "Import" there."""
    _seed_every_kind(mock_app_instance, volume_348)
    async with open_styled_roleplay(
        "mock",
        mock_app_instance,
        size=size,
        character_db=volume_348,
        ascii_glyphs=ascii_glyphs,
    ) as pilot:
        screen = pilot.app.screen
        pane = screen.query_one("#personas-library-pane")
        inside = pane.content_region
        for mode in _KINDS:
            await _show_kind(pilot, screen, mode)
            rows = painted_rows(screen)
            for selector in (*_TOOLBAR_PARTS, "#personas-library-rail-collapse"):
                widget = screen.query_one(selector)
                if not widget.display:
                    continue
                region = widget.region
                assert region.area and inside.contains_region(region), (
                    mode,
                    selector,
                    region,
                    inside,
                )
                if selector == "#personas-library-rail-collapse":
                    # Three cells wide for a one-cell glyph: whole, centred.
                    assert rows[region.y][region.x : region.right].strip() == str(
                        widget.label
                    ), (mode, selector)
                elif selector != "#personas-library-search":
                    label = str(widget.label)
                    assert rows[region.y][region.x : region.right] == label, (
                        mode,
                        selector,
                    )
            toolbar = screen.query_one("#personas-library-toolbar")
            if size[0] >= 160:
                assert toolbar.region.height == 1, mode
            elif size[0] == 120:
                assert toolbar.region.height <= 2, mode
            header = pane.query_one(".console-rail-header")
            assert screen.query_one("#personas-library-import").region.y == (
                header.region.y
            )


async def test_the_server_runtime_toolbar_keeps_its_disabled_controls_whole(
    mock_app_instance,
):
    """Review Focus 5: under the server runtime + New and Tag are disabled but
    still take their cells, and the sort reads the server's order ("Server"
    beside a 14-cell search at 160 columns), so the row still fits whole."""
    records = [{"id": n, "name": f"Remote {n:03d}"} for n in range(1, 6)]

    async def list_characters(*, mode, limit, offset):
        return [dict(record) for record in records[offset : offset + limit]]

    mock_app_instance.runtime_backend = "server"
    mock_app_instance.active_server_id = "server-a"
    mock_app_instance.character_persona_scope_service = SimpleNamespace(
        list_characters=list_characters,
        search_characters=AsyncMock(return_value=[]),
        get_character=AsyncMock(return_value=dict(records[0])),
    )
    async with open_styled_roleplay("mock", mock_app_instance, size=(160, 45)) as pilot:
        screen = pilot.app.screen
        await wait_until(
            pilot, lambda: len(visible_item_ids(screen)) == 5, what="the server rows"
        )
        await settle(pilot)
        rows = painted_rows(screen)
        toolbar = screen.query_one("#personas-library-toolbar")
        assert toolbar.region.height == 1
        for part, label in (("sort", "Server"), ("tag", "Tag"), ("new", "+ New")):
            button = screen.query_one(f"#personas-library-{part}", Button)
            assert button.disabled is (part != "sort")
            region = button.region
            assert rows[region.y][region.x : region.right] == label
        sort = screen.query_one("#personas-library-sort", Button)
        assert str(sort.tooltip).startswith("Sort: Server order.")


async def test_a_resize_refits_the_toolbar_without_mounting(
    mock_app_instance, volume_348, work
):
    """Spec 2.13 "display-only layout": crossing 120 <-> 160 columns moves the
    controls between one row and two by classes and labels alone: 0 mounts,
    0 recomposes, no window read."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen

        def toolbar_rows() -> int:
            return screen.query_one("#personas-library-toolbar").region.height

        assert toolbar_rows() == 2
        for size, rows in (((160, 45), 1), ((120, 36), 2), ((160, 45), 1)):
            work.reset()
            work.armed = True
            await pilot.resize_terminal(*size)
            await settle(pilot)
            work.armed = False
            assert (work.mounts, work.recomposes) == (0, 0), size
            assert toolbar_rows() == rows, size
            assert work.windows == [], size


# ---- Marks by id, the marks bar and the one delete modal (AC#5, R32; Task 5) ----


def _record_notices(monkeypatch, screen) -> list[str]:
    """Every message the screen notifies, in order (toasts are ``_notify``)."""
    seen: list[str] = []
    original = screen._notify

    def record(message, severity="warning", **kwargs):
        seen.append(message)
        return original(message, severity, **kwargs)

    monkeypatch.setattr(screen, "_notify", record)
    return seen


def _option_id(db, name: str) -> str:
    return f"character:{db.get_character_card_by_name(name)['id']}"


async def _mark_rows(pilot, screen, option_ids) -> None:
    screen.query_one(RoleplayItemList).focus()
    for option_id in option_ids:
        await select_roleplay_item(pilot, screen, option_id, load=False)
        await pilot.press("m")
    await settle(pilot)


def _bar(screen) -> str:
    """The marks bar's row as painted ("" while it is hidden)."""
    bar = screen.query_one("#personas-library-marks")
    if not bar.display:
        return ""
    region = bar.content_region
    return painted_rows(screen)[region.y][region.x : region.right].rstrip()


def _dialog_text(dialog: ConfirmationDialog) -> tuple[str, str, str]:
    title = str(dialog.query_one(".dialog-title").render())
    message = str(dialog.query_one(".dialog-message").render())
    confirm = str(dialog.query_one("#confirm-button").label)
    return title, message, confirm


async def test_marks_survive_search_and_sort_and_count_the_hidden_ones(
    mock_app_instance, volume_348
):
    """AC#5: on dev a search or a page change dropped every mark (RP-039)."""
    marked = [_option_id(volume_348, f"Character {n:04d}") for n in (1, 2, 3)]
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(220, 55), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        await _mark_rows(pilot, screen, marked)
        assert _bar(screen).startswith("✓ 3 marked")
        screen.query_one("#personas-library-search", Input).value = "Character 0003"
        await wait_until(
            pilot,
            lambda: visible_item_ids(screen) == (marked[2],),
            what="the narrowed list",
        )
        await settle(pilot)
        assert _bar(screen).startswith("✓ 3 marked (2 hidden)")
        screen.query_one("#personas-library-search", Input).value = ""
        await wait_until(
            pilot, lambda: len(visible_item_ids(screen)) == 200, what="the full list"
        )
        screen.query_one(RoleplayItemList).focus()
        await pilot.press("s")
        await settle(pilot)
        assert screen.state.sort_key != "name_asc"
        assert _bar(screen).startswith("✓ 3 marked")
        assert screen._marked_rows and len(screen._marked_rows) == 3


async def test_bulk_delete_names_five_and_the_rest_and_deletes_only_the_marked(
    mock_app_instance, volume_348
):
    """R32: one modal names up to 5 items plus "and N more"; Cancel keeps all."""
    names = [f"Character {n:04d}" for n in range(1, 8)]
    marked = [_option_id(volume_348, name) for name in names]
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        await _mark_rows(pilot, screen, marked)
        assert await pilot.click("#personas-library-marks-delete")
        await wait_until(
            pilot,
            lambda: (
                isinstance(pilot.app.screen, ConfirmationDialog)
                and bool(pilot.app.screen.query("#confirm-button"))
            ),
            what="the delete modal",
        )
        title, message, confirm = _dialog_text(pilot.app.screen)
        assert title == "Delete 7 marked"
        assert confirm == "Delete 7 marked"
        assert message.splitlines() == [
            "Delete these 7 characters? This cannot be undone here.",
            "",
            *[f"  {name}" for name in names[:5]],
            "  and 2 more",
        ]
        await pilot.press("escape")
        await settle(pilot)
        assert volume_348.count_character_cards() == 348 + 1
        assert len(screen._marked_rows) == 7
        # Rung 0: Escape is the modal's safe negative; focus goes back to its opener.
        assert pilot.app.focused is screen.query_one("#personas-library-marks-delete")
        assert await pilot.click("#personas-library-marks-delete")
        await wait_until(
            pilot,
            lambda: (
                isinstance(pilot.app.screen, ConfirmationDialog)
                and bool(pilot.app.screen.query("#confirm-button"))
            ),
            what="the delete modal again",
        )
        assert await pilot.click("#confirm-button")
        await wait_until(
            pilot,
            lambda: volume_348.count_character_cards() == 348 + 1 - 7,
            what="the seven deletes",
        )
        await settle(pilot)
        assert screen._marked_rows == ()
        assert _bar(screen) == ""
        assert not set(marked) & set(visible_item_ids(screen))
        # R-120 (I1): the bar hid under its own Delete button; focus stays on
        # the list (spec 4.11: "Delete, other rows only" -> stays on the list).
        assert screen.focused is screen.query_one(RoleplayItemList)


async def test_the_inspector_delete_acts_on_the_open_item_only(
    mock_app_instance, volume_348
):
    """On dev an active mark set silently retargeted the Inspector's Delete
    at the marked rows (RP-039); bulk Delete now lives in the marks bar."""
    opened = _option_id(volume_348, "Character 0010")
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(160, 45), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        await select_roleplay_item(pilot, screen, opened)
        await settle(pilot)
        await _mark_rows(
            pilot,
            screen,
            [_option_id(volume_348, f"Character {n:04d}") for n in (1, 2)],
        )
        assert await pilot.click("#personas-delete")
        await wait_until(
            pilot,
            lambda: (
                isinstance(pilot.app.screen, ConfirmationDialog)
                and bool(pilot.app.screen.query("#confirm-button"))
            ),
            what="the delete modal",
        )
        assert _dialog_text(pilot.app.screen) == (
            "Delete",
            "Delete Character 0010? This cannot be undone here.",
            "Delete",
        )
        await pilot.press("escape")
        await settle(pilot)
        assert len(screen._marked_rows) == 2
        assert item_at(screen, opened).active


# ---- B2b: the open item's Duplicate sits in the Inspector stack (AC#10) ----
#
# Spec 5.3 (B2b row, interim until B5b-2). On dev Duplicate is a library
# toolbar button; B2b's one-row toolbar has no room for it, so it moves to
# the Inspector's action stack, beside Delete.


def _duplicate_source(mode: str, db, mock_app_instance, tmp_path):
    """Seed one item of ``mode`` on ``db``.

    Returns:
        The item's name and a read-back of every name of that kind in the DB.
    """
    if mode == "characters":
        return "Character 0010", lambda: [
            row["name"] for row in db.list_character_cards_page(limit=100_000, offset=0)
        ]
    if mode == "lore":
        from tldw_chatbook.Character_Chat.world_book_manager import WorldBookManager

        manager = WorldBookManager(db)
        manager.create_world_book("Codex Arcana")
        return "Codex Arcana", lambda: [
            book["name"] for book in manager.list_world_books(True)
        ]
    from tldw_chatbook.Character_Chat.chat_dictionary_scope_service import (
        ChatDictionaryScopeService,
    )
    from tldw_chatbook.Character_Chat.local_chat_dictionary_service import (
        LocalChatDictionaryService,
    )

    local = LocalChatDictionaryService(
        db, history_store_path=tmp_path / "dictionary-history.json"
    )
    local.create_dictionary({"name": "Medical Abbrev"})
    mock_app_instance.chat_dictionary_scope_service = ChatDictionaryScopeService(
        local_service=local, server_service=None
    )
    return "Medical Abbrev", lambda: [
        record["name"]
        for record in local.list_dictionaries(include_inactive=True)["dictionaries"]
    ]


def _row_named(screen, name: str) -> str | None:
    item_list = screen.query_one(RoleplayItemList)
    return next(
        (i for i in visible_item_ids(screen) if item_list.row(i).name == name), None
    )


@pytest.mark.parametrize("mode", ["characters", "lore", "dictionaries"])
async def test_the_inspector_duplicate_copies_the_loaded_item(
    mock_app_instance, volume_348, tmp_path, mode
):
    source_name, names_in_db = _duplicate_source(
        mode, volume_348, mock_app_instance, tmp_path
    )
    copy_name = f"{source_name} (copy)"
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(160, 45), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        if mode != "characters":
            assert await pilot.click(f"#personas-mode-{mode}")
        await wait_until(
            pilot,
            lambda: _row_named(screen, source_name) is not None,
            what=f"the {mode} source row",
        )
        await select_roleplay_item(pilot, screen, _row_named(screen, source_name))
        await settle(pilot)
        duplicate = screen.query_one("#personas-duplicate", Button)
        assert duplicate.display and not duplicate.disabled
        assert await pilot.click("#personas-duplicate")
        await wait_until(
            pilot, lambda: copy_name in names_in_db(), what="the copy in the DB"
        )
        await wait_until(
            pilot,
            lambda: (
                _row_named(screen, copy_name) is not None
                and item_at(screen, _row_named(screen, copy_name)).active
            ),
            what="the copy's row, open in the list",
        )
        assert names_in_db().count(copy_name) == 1
        assert screen.state.selected_entity_name == copy_name


async def test_duplicate_is_disabled_and_says_why_under_the_server_runtime(
    mock_app_instance,
):
    records = [{"id": 7, "name": "Remote Elara"}]
    mock_app_instance.runtime_backend = "server"
    mock_app_instance.active_server_id = "server-a"
    mock_app_instance.character_persona_scope_service = SimpleNamespace(
        list_characters=AsyncMock(return_value={"items": records, "total": 1}),
        search_characters=AsyncMock(return_value={"items": records, "total": 1}),
        get_character=AsyncMock(
            return_value={"id": 7, "name": "Remote Elara", "description": "Remote"}
        ),
    )
    async with open_styled_roleplay("mock", mock_app_instance, size=(160, 45)) as pilot:
        screen = pilot.app.screen
        await select_roleplay_item(pilot, screen, "character:7")
        await settle(pilot)
        assert screen.state.selected_entity_id == "7"
        duplicate = screen.query_one("#personas-duplicate", Button)
        assert duplicate.display
        assert duplicate.disabled
        assert duplicate.tooltip == personas_screen_module._SERVER_READ_ONLY_TOOLTIP


async def test_personas_have_no_duplicate(mock_app_instance, volume_348):
    """Persona Duplicate is R14's follow-up, not B2b (as on dev's toolbar)."""
    service, _ = _persona_service(_personas(3))
    mock_app_instance.character_persona_scope_service = service
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(160, 45), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        assert await pilot.click("#personas-mode-personas")
        await wait_until(
            pilot,
            lambda: "persona:p-narrator" in visible_item_ids(screen),
            what="the persona list",
        )
        await select_roleplay_item(pilot, screen, "persona:p-narrator")
        await settle(pilot)
        assert screen.state.selected_entity_kind == "persona"
        assert screen.query_one("#personas-inspector-actions").display
        assert not screen.query_one("#personas-duplicate", Button).display


# ---- B2b: the New chooser behind + New and Ctrl+N (spec 1.4.6; AC#11) ----
#
# On dev + New and Ctrl+N created a blank item of the current kind at once,
# and New Actor Pack was a second toolbar button; the chooser offers every
# create variant, opens on the current kind's Blank, and asks the unsaved
# guard after the pick (OQ13).


def _portrait_db(tmp_path):
    """A ChaChaNotes with one local character whose portrait is a real PNG."""
    from io import BytesIO

    from PIL import Image

    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

    png = BytesIO()
    Image.new("RGBA", (2, 2), (20, 40, 60, 255)).save(png, format="PNG")
    db = CharactersRAGDB(tmp_path / "portraits.db", "b2b-portraits")
    db.add_character_card({"name": "Portrait Host", "image": png.getvalue()})
    return db


def _editor_shown(screen, mode: str) -> bool:
    """Whether the kind's editor is shown (it mounts on first use)."""
    view = {
        "characters": "#ccp-character-editor-view",
        "personas": "#ccp-persona-editor-view",
    }[mode]
    return any(node.display for node in screen.query(view))


@pytest.mark.parametrize("mode", ["characters", "personas"])
async def test_plus_new_then_enter_starts_a_blank_draft(
    mock_app_instance, volume_348, mode
):
    service, _ = _persona_service(_personas(3))
    mock_app_instance.character_persona_scope_service = service
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(160, 45), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        if mode == "personas":
            assert await pilot.click("#personas-mode-personas")
            await settle(pilot)
        await start_new(pilot)
        await wait_until(
            pilot, lambda: screen._edit_mode == "create", what="the blank draft"
        )
        await settle(pilot)
        assert screen.state.active_mode == mode
        assert _editor_shown(screen, mode)
        assert screen._actor_pack_session is None
        assert screen.state.selected_entity_id is None


async def test_ctrl_n_opens_the_chooser_and_creates_nothing_until_a_pick(
    mock_app_instance, volume_348
):
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(160, 45), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        screen.query_one(RoleplayItemList).focus()
        await pilot.press("ctrl+n")
        await pilot.pause()
        assert screen._edit_mode != "create"
        assert not _editor_shown(screen, "characters")
        options = await wait_for_chooser(pilot)
        assert options.highlighted_option.id == "character:blank"
        ids = [options.get_option_at_index(i).id for i in range(options.option_count)]
        assert ids == [
            "character:blank",
            "character:concept",
            "character:portrait",
            "persona:blank",
            "persona:portrait",
            "lore",
            "dictionary",
        ]
        await pilot.press("enter")
        await wait_until(
            pilot, lambda: screen._edit_mode == "create", what="the blank draft"
        )
        assert _editor_shown(screen, "characters")


@pytest.mark.parametrize("mode", ["characters", "personas"])
async def test_from_a_portrait_starts_actor_pack_creation(
    mock_app_instance, tmp_path, mode
):
    service, _ = _persona_service(_personas(3))
    mock_app_instance.character_persona_scope_service = service
    db = _portrait_db(tmp_path)
    try:
        async with open_styled_roleplay(
            "mock", mock_app_instance, size=(160, 45), character_db=db
        ) as pilot:
            screen = pilot.app.screen
            if mode == "personas":
                assert await pilot.click("#personas-mode-personas")
                await settle(pilot)
            kind = frame_state.KIND_FOR_MODE[mode]
            await start_new(pilot, f"{kind}:portrait")
            await wait_until(
                pilot,
                lambda: screen._actor_pack_session is not None,
                what="the Actor Pack session",
            )
            await settle(pilot)
            assert screen._actor_pack_session.actor_kind == kind
            assert screen._edit_mode == "create"
            assert _editor_shown(screen, mode)
    finally:
        db.close_connection()


async def test_from_a_concept_focuses_the_concept_row(mock_app_instance, volume_348):
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(160, 45), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        await start_new(pilot, "character:concept")
        await wait_until(
            pilot,
            lambda: (
                pilot.app.focused is not None
                and pilot.app.focused.id == "personas-char-editor-concept"
            ),
            what="the focused concept row",
        )
        await settle(pilot)
        assert screen._edit_mode == "create"
        assert screen.query_one("#personas-char-editor-concept-row").display
        assert pilot.app.focused.id == "personas-char-editor-concept"


async def test_blank_after_from_a_concept_closes_the_concept_row(
    mock_app_instance, volume_348
):
    """TASK-33910.50: Character · Blank after From a concept hides the row.

    On dev 8a55555798 the row and its text stay on the blank draft
    (B2b made it reachable from the New chooser); this PR fixes it. The row
    comes back, empty and focused, when From a concept is picked again.
    """
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(160, 45), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        await start_new(pilot, "character:concept")
        row = screen.query_one("#personas-char-editor-concept-row")
        concept = screen.query_one("#personas-char-editor-concept", Input)
        await wait_until(
            pilot, lambda: pilot.app.focused is concept, what="the concept row"
        )
        await pilot.press(*"a drowned-library archivist")
        assert row.display and concept.value == "a drowned-library archivist"

        # Already in create mode: wait for the chooser's worker to finish the
        # Blank pick, not for create mode (start_new's default).
        await start_new(
            pilot, "character:blank", until=lambda: not screen._new_chooser_open
        )
        await settle(pilot)
        assert screen._edit_mode == "create"
        assert not row.display
        assert concept.value == ""

        await start_new(
            pilot, "character:concept", until=lambda: not screen._new_chooser_open
        )
        await wait_until(
            pilot, lambda: pilot.app.focused is concept, what="the concept row again"
        )
        await settle(pilot)
        assert row.display
        assert concept.value == ""


async def test_lore_book_from_characters_goes_through_the_guard(
    mock_app_instance, volume_348
):
    from tldw_chatbook.Character_Chat.world_book_manager import WorldBookManager

    manager = WorldBookManager(volume_348)
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(160, 45), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        await start_new(pilot)
        await wait_until(
            pilot, lambda: screen._edit_mode == "create", what="the blank draft"
        )
        await settle(pilot)
        name = screen.query_one("#personas-char-editor-name", Input)
        name.focus()
        await pilot.press(*"Draft Hero")
        await wait_until(
            pilot, lambda: screen.state.has_unsaved_changes, what="the dirty draft"
        )
        for answer in ("#cancel-button", "#confirm-button"):
            await start_new(pilot, "lore")
            await wait_until(
                pilot,
                lambda: (
                    isinstance(pilot.app.screen, UnsavedChangesDialog)
                    and bool(pilot.app.screen.query(answer))
                ),
                what="the unsaved guard",
            )
            if answer == "#cancel-button":
                # Stay: no book, still Characters, the draft as typed.
                await pilot.click(answer)
                await settle(pilot)
                assert screen.state.active_mode == "characters"
                assert manager.list_world_books(True) == []
                assert name.value == "Draft Hero"
                continue
            await pilot.click(answer)
            await wait_until(
                pilot,
                lambda: (
                    [b["name"] for b in manager.list_world_books(True)]
                    == ["Untitled world book"]
                ),
                what="the new lore book",
            )
            await settle(pilot)
        assert screen.state.active_mode == "lore"
        assert screen.state.selected_entity_kind == "lore"


async def test_escape_in_the_chooser_creates_nothing_and_returns_focus(
    mock_app_instance, volume_348
):
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(160, 45), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        item_list = screen.query_one(RoleplayItemList)
        item_list.focus()
        await pilot.press("ctrl+n")
        await wait_for_chooser(pilot)
        await pilot.press("escape")
        await wait_until(
            pilot, lambda: pilot.app.screen is screen, what="the chooser closed"
        )
        await settle(pilot)
        assert screen._edit_mode != "create"
        assert not _editor_shown(screen, "characters")
        assert pilot.app.focused is item_list


async def test_new_opens_while_a_character_import_holds_the_dialog_slot(
    mock_app_instance, volume_348
):
    """A durable character import holds the screen's file-dialog slot until
    it ends; dev's Ctrl+N still created a blank draft then (survey PROBE2), so
    the New chooser opens too, and leaves the slot to the import."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(160, 45), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        # As _run_durable_character_import leaves it until the import ends.
        screen._io_dialog_active = True
        await start_new(pilot, via="ctrl+n")
        await wait_until(
            pilot, lambda: screen._edit_mode == "create", what="the blank draft"
        )
        # The chooser's worker ends after its create: read the slot once it has.
        await settle(pilot)
        assert screen._io_dialog_active


async def test_ctrl_n_while_a_picked_create_runs_opens_no_second_chooser(
    mock_app_instance, volume_348, monkeypatch
):
    """The chooser holds its slot until the create it started ends.

    Dev's handler awaited a clean create inline, so a second Ctrl+N waited
    its turn. B2b Task 2's first commit released the slot when the modal
    closed, so a Ctrl+N during the create opened a second chooser and two
    creates ran at once ("database is locked"): never on dev, new with that
    commit, fixed in the task's fix round.
    """
    from tldw_chatbook.Character_Chat.world_book_manager import WorldBookManager

    manager = WorldBookManager(volume_348)
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(160, 45), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        gate = asyncio.Event()
        creates: list[int] = []
        opened: list[int] = []
        choosers: list[int] = []
        begin_lore = screen._begin_create_lore
        open_chooser = screen._open_new_chooser
        chooser_worker = screen._new_chooser_worker

        async def held_create() -> None:
            creates.append(1)
            await gate.wait()
            await begin_lore()

        def counted_open() -> None:
            opened.append(1)
            open_chooser()

        def counted_worker():
            choosers.append(1)
            return chooser_worker()

        monkeypatch.setattr(screen, "_begin_create_lore", held_create)
        monkeypatch.setattr(screen, "_open_new_chooser", counted_open)
        monkeypatch.setattr(screen, "_new_chooser_worker", counted_worker)
        # The create is held inside this test's own patch, so start_new's
        # default "the create has begun" never holds: wait for the patch.
        await start_new(pilot, "lore", until=lambda: creates == [1])
        # settle() would wait on the held worker: pause instead.
        await pilot.press("ctrl+n")
        await wait_until(pilot, lambda: len(opened) == 2, what="the second Ctrl+N")
        for _ in range(5):
            await pilot.pause()
        assert choosers == [1]
        assert not any(
            stacked.query(f"#{CHOOSER_OPTIONS_ID}")
            for stacked in pilot.app.screen_stack
        )
        gate.set()
        await wait_until(
            pilot,
            lambda: (
                [b["name"] for b in manager.list_world_books(True)]
                == ["Untitled world book"]
            ),
            what="the one new lore book",
        )
        await settle(pilot)
        assert creates == [1]
        # The slot is free again once the create has ended.
        await pilot.press("ctrl+n")
        await wait_for_chooser(pilot)
        await pilot.press("escape")
        await pilot.pause()


async def test_ctrl_n_is_inert_on_server_characters(mock_app_instance):
    """Deferred minors T12a and T2b: on server Characters Ctrl+N opens no
    chooser and creates nothing, the same rule as the disabled + New. This
    exists on dev and is unchanged by B2b; the guide now says so beside the
    server quirk for + New, and this pins it."""
    remote = [{"id": n, "name": f"Remote {n:03d}"} for n in range(1, 4)]
    _server_world(mock_app_instance, remote=remote, search=[])
    async with open_styled_roleplay("mock", mock_app_instance, size=SIZE) as pilot:
        screen = pilot.app.screen
        await wait_until(
            pilot, lambda: len(visible_item_ids(screen)) == 3, what="the server rows"
        )
        assert screen.state.runtime_source == "server"
        assert screen.query_one("#personas-library-new", Button).disabled
        screen.query_one(RoleplayItemList).focus()
        await pilot.press("ctrl+n")
        for _ in range(5):
            await pilot.pause()
        assert not screen._new_chooser_open
        assert not any(
            stacked.query(f"#{CHOOSER_OPTIONS_ID}")
            for stacked in pilot.app.screen_stack
        )
        assert pilot.app.screen is screen and screen._edit_mode != "create"
        assert not _editor_shown(screen, "characters")


async def test_a_create_that_fails_toasts_and_frees_the_chooser(
    mock_app_instance, volume_348, monkeypatch
):
    """Final review F2: the chooser's worker runs with ``exit_on_error=False``
    and had no try/except, so a create that raised showed nothing. New with
    B2b: on dev the create ran inline and Textual surfaced the error. Now it
    toasts a literal "Could not start a new <kind>.", logs the category with
    no user text, and frees the chooser slot, so Ctrl+N opens it again."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(160, 45), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        notices = _record_notices(monkeypatch, screen)

        async def failing_create() -> None:
            raise RuntimeError("disk I/O error [b]x")

        monkeypatch.setattr(screen, "_begin_create_lore", failing_create)
        await start_new(pilot, "lore")
        await wait_until(
            pilot, lambda: bool(notices), what="the failure toast", timeout=8.0
        )
        assert notices == ["Could not start a new lore book."]
        assert pilot.app.is_running and pilot.app.return_code is None
        assert screen._edit_mode != "create"
        await wait_until(
            pilot, lambda: not screen._new_chooser_open, what="the chooser slot"
        )
        screen.query_one(RoleplayItemList).focus()
        await pilot.press("ctrl+n")
        await wait_for_chooser(pilot)
        await pilot.press("escape")
        await pilot.pause()


async def test_a_pick_after_the_runtime_went_server_is_refused_with_the_reason(
    mock_app_instance, volume_348, monkeypatch
):
    """Deferred minor T2c: the chooser computed its rows before the modal
    opened, so a runtime that switched to server while it was open let
    "Character · Blank" be picked, and the create silently did nothing. New
    with B2b. The pick now re-checks the variant and refuses with the literal
    server reason."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(160, 45), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        notices = _record_notices(monkeypatch, screen)
        screen.query_one(RoleplayItemList).focus()
        await pilot.press("ctrl+n")
        options = await wait_for_chooser(pilot)
        assert options.highlighted_option.id == "character:blank"
        remote = [{"id": 1, "name": "Remote 001"}]

        async def list_characters(*, mode, limit, offset):
            return [dict(record) for record in remote[offset : offset + limit]]

        mock_app_instance.runtime_backend = "server"
        mock_app_instance.active_server_id = "server-a"
        service = SimpleNamespace(
            list_characters=list_characters,
            search_characters=AsyncMock(return_value=[]),
            get_character=AsyncMock(return_value=dict(remote[0])),
        )
        # The mock app copies the service at construction: set both.
        mock_app_instance.character_persona_scope_service = service
        pilot.app.character_persona_scope_service = service
        await screen.handle_runtime_backend_changed("server")
        await wait_until(
            pilot,
            lambda: screen.state.runtime_source == "server",
            what="the server runtime",
        )
        assert pilot.app.focused is options  # the chooser is still open
        await pilot.press("enter")
        await wait_until(
            pilot, lambda: bool(notices), what="the refusal toast", timeout=8.0
        )
        assert notices == [frame_state.SERVER_CHARACTERS_READ_ONLY]
        await wait_until(
            pilot, lambda: not screen._new_chooser_open, what="the chooser slot"
        )
        assert screen._edit_mode != "create"
        assert not _editor_shown(screen, "characters")
        assert pilot.app.screen is screen


async def test_start_new_returns_only_once_the_create_has_begun(
    mock_app_instance, volume_348, monkeypatch
):
    """Deferred minor T2d (the harness): ``start_new`` returned after Enter
    plus one pause, before the chooser's worker had run the create, so a
    site asserting ``_edit_mode == "create"`` right after it was a flake. It
    now waits until the create has begun: a slow create is still a draft by
    the time it returns."""
    begin = PersonasScreen._begin_create_character

    async def slow_begin(self, **kwargs) -> None:
        await asyncio.sleep(0.6)
        await begin(self, **kwargs)

    monkeypatch.setattr(PersonasScreen, "_begin_create_character", slow_begin)
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(160, 45), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        await start_new(pilot)
        assert screen._edit_mode == "create"
        assert _editor_shown(screen, "characters")


async def test_space_turns_a_lore_book_off_with_the_undo_toast_and_on_again(
    mock_app_instance, volume_348, monkeypatch
):
    """Spec 4.6 / R33: on dev Space toggled only dictionary rows, untoasted."""
    from tldw_chatbook.Character_Chat.world_book_manager import WorldBookManager

    manager = WorldBookManager(volume_348)
    book = f"lore:{manager.create_world_book('Codex Arcana')}"
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        notices = _record_notices(monkeypatch, screen)
        assert await pilot.click("#personas-mode-lore")
        await wait_until(
            pilot, lambda: book in visible_item_ids(screen), what="the lore list"
        )
        screen.query_one(RoleplayItemList).focus()
        await select_roleplay_item(pilot, screen, book, load=False)
        await pilot.press("space")
        await wait_until(
            pilot, lambda: item_at(screen, book).state == "off", what="the off word"
        )
        assert not manager.get_world_book(int(book.split(":")[1]))["enabled"]
        assert notices == ["Codex Arcana turned off · space to undo"]
        await pilot.press("space")
        await wait_until(
            pilot, lambda: item_at(screen, book).state == "on", what="the on word"
        )
        assert highlighted_item_id(screen) == book
        assert notices == ["Codex Arcana turned off · space to undo"]


async def test_the_footer_advertises_space_where_it_toggles(
    mock_app_instance, volume_348
):
    """Spec 4.6, survey R-040: Space toggles dictionaries and lore books.

    On dev the footer advertised ``space toggle`` in dictionaries mode only,
    the one mode where Space acted. Lore books toggle too since B2a, so the
    hint follows them; characters never advertise it. Since B3 (spec 4.8) it
    reads ``space on/off`` and shows only while the list holds focus with a
    book under its cursor.
    """
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        footer = screen.query_one(AppFooterStatus)
        assert "space" not in footer.shortcut_text
        book = await _lore_book_shown(pilot, screen, volume_348)
        screen.query_one(RoleplayItemList).focus()
        await select_roleplay_item(pilot, screen, book, load=False)
        await settle(pilot)
        assert "space on/off" in footer.shortcut_text
        assert await pilot.click("#personas-mode-characters")
        await settle(pilot)
        screen.query_one(RoleplayItemList).focus()
        await settle(pilot)
        assert "space" not in footer.shortcut_text


def _dictionary_service(*books: tuple[str, object]) -> SimpleNamespace:
    """A dictionaries scope service listing ``(name, entry_count)`` books (all on)."""
    records = [
        {"id": number, "name": name, "entry_count": count, "enabled": True}
        for number, (name, count) in enumerate(books, start=1)
    ]
    return SimpleNamespace(
        list_dictionaries=AsyncMock(return_value={"dictionaries": records})
    )


@pytest.mark.parametrize("mode", ["lore", "dictionaries"])
async def test_end_reaches_the_last_book_after_a_partial_character_list(
    mock_app_instance, volume_348, mode
):
    """B2a's final review (I1): with 348 characters the first window leaves
    rows past its end, and End in Lore books or Chat dictionaries then asked
    for a character window the screen drops there, so the cursor never moved.
    New with B2a (dev's list had no End); fixed here. Each book render also
    says itself that no rows lie past its end."""
    names = [f"Book {letter}" for letter in "ABCDE"]
    if mode == "lore":
        from tldw_chatbook.Character_Chat.world_book_manager import WorldBookManager

        manager = WorldBookManager(volume_348)
        for name in names:
            manager.create_world_book(name)
    else:
        mock_app_instance.chat_dictionary_scope_service = _dictionary_service(
            *((name, 2) for name in names)
        )
    kind = frame_state.KIND_FOR_MODE[mode]
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        item_list = screen.query_one(RoleplayItemList)
        assert item_list.more_available
        assert await pilot.click(f"#personas-mode-{mode}")
        await wait_until(
            pilot,
            lambda: [item_list.row(i).name for i in visible_item_ids(screen)] == names,
            what=f"the {mode} list",
        )
        assert all(i.startswith(f"{kind}:") for i in visible_item_ids(screen))
        item_list.focus()
        await select_roleplay_item(pilot, screen, index=0, load=False)
        await pilot.press("end")
        await settle(pilot)
        assert highlighted_item_id(screen) == visible_item_ids(screen)[-1]
        item_list.set_more_available(True)
        await screen._render_search_query(query="", mode=mode)
        assert not item_list.more_available


async def test_a_dictionary_whose_count_is_not_a_number_still_lists(
    mock_app_instance, volume_348
):
    """B2a's final review (M10): one non-numeric ``entry_count`` failed the
    whole dictionaries render. New with B2a (dev only formatted the value);
    fixed here: that row lists without a count, and every other row lists."""
    mock_app_instance.chat_dictionary_scope_service = _dictionary_service(
        ("Odd Rules", "n/a"), ("Plain Rules", 3)
    )
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        assert await pilot.click("#personas-mode-dictionaries")
        await settle(pilot)
        item_list = screen.query_one(RoleplayItemList)
        assert visible_item_ids(screen) == ("dictionary:1", "dictionary:2")
        assert item_list.row("dictionary:1").meta is None
        assert item_list.row("dictionary:2").meta == "3 rules"


# ---- CI counts per settled keystroke, 348 and 5,000 (AC#8, AC#10; Task 8) ----
#
# Spec 5.2 B2a (a): deterministic counts, never a wall-clock threshold taken
# through pilot.press() + pause() (lessons-testing-evidence). The wall clock
# is the live harness's job (Task 13).


class _Work:
    """What one settled keystroke, resize or End did, counted at its seams."""

    def __init__(self) -> None:
        self.armed = False
        self.reset()

    def reset(self) -> None:
        self.windows: list[tuple[int, int]] = []
        self.set_options = 0
        # Each ``set_options`` by its row count: a kind switch's blanking
        # ``set_options([])`` (spec 1.5.4 "Loading") is told from a paint of
        # rows (TASK-33910.39).
        self.set_options_sizes: list[int] = []
        self.add_options = 0
        self.prompts = 0
        self.mounts = 0
        self.recomposes = 0

    @property
    def paints(self) -> int:
        """``set_options`` calls that painted rows (the blanking ones left out)."""
        return sum(1 for size in self.set_options_sizes if size)


@pytest.fixture
def work(monkeypatch) -> _Work:
    tally = _Work()
    page = personas_screen_module.get_character_page_for_ui

    def window(db, **kwargs):
        if tally.armed:
            tally.windows.append((kwargs["limit"], kwargs["offset"]))
        return page(db, **kwargs)

    set_options = RoleplayItemList.set_options
    add_options = RoleplayItemList.add_options
    build = frame_state.build_item_prompt
    register = App._register
    recompose = Widget.recompose

    def counted_set_options(self, options):
        tally.set_options += tally.armed
        if tally.armed:
            tally.set_options_sizes.append(len(options))
        self._counting_set_options = True  # its own add_options is not an append
        try:
            return set_options(self, options)
        finally:
            self._counting_set_options = False

    def counted_add_options(self, options):
        if not getattr(self, "_counting_set_options", False):
            tally.add_options += tally.armed
        return add_options(self, options)

    def counted_build(**kwargs):
        tally.prompts += tally.armed
        return build(**kwargs)

    def counted_register(self, parent, *widgets, **kwargs):
        if tally.armed:
            tally.mounts += len(widgets)
        return register(self, parent, *widgets, **kwargs)

    async def counted_recompose(self, *args, **kwargs):
        tally.recomposes += tally.armed
        return await recompose(self, *args, **kwargs)

    monkeypatch.setattr(personas_screen_module, "get_character_page_for_ui", window)
    monkeypatch.setattr(RoleplayItemList, "set_options", counted_set_options)
    monkeypatch.setattr(RoleplayItemList, "add_options", counted_add_options)
    monkeypatch.setattr(frame_state, "build_item_prompt", counted_build)
    monkeypatch.setattr(App, "_register", counted_register)
    monkeypatch.setattr(Widget, "recompose", counted_recompose)
    return tally


@pytest.fixture(params=VOLUME_SIZES, ids=lambda count: f"{count}-characters")
def volume_db(request, tmp_path_factory, tmp_path):
    db = open_volume_db(tmp_path, volume_db_path(tmp_path_factory, request.param))
    yield db
    db.close_connection()


class _RecomposeProbe(Widget):
    """A widget whose reactive recomposes it: Textual's own recompose path."""

    value = reactive(0, recompose=True)

    def compose(self) -> ComposeResult:
        yield Static(f"value {self.value}")


async def test_the_mount_and_recompose_counters_count_a_known_mount_and_recompose(
    mock_app_instance, volume_348, work
):
    """Positive control for the "0 mounts, 0 recomposes" counts below (Task 8
    review; Global 38): the same seams count a known mount and a known
    recompose, so a zero there is a measurement, never a seam that is dead."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        work.armed = True
        await screen.mount(Static("positive control"))
        await settle(pilot)
        work.armed = False
        assert work.mounts >= 1 and work.recomposes == 0
        probe = _RecomposeProbe()
        await screen.mount(probe)
        await settle(pilot)
        work.reset()
        work.armed = True
        probe.value = 1
        await settle(pilot)
        work.armed = False
        assert work.recomposes == 1
        assert work.mounts >= 1  # the recompose mounts the probe's new child
        assert str(probe.query_one(Static).render()) == "value 1"


async def test_a_search_keystroke_reads_one_window_and_mounts_nothing(volume_db, work):
    """AC#8: one window query (<=200 rows), one set_options, prompts built ==
    the window's rows, 0 mounts, 0 recomposes. On dev every keystroke cleared
    and remounted the page's rows (PERF-22's per-row widgets)."""
    async with roleplay_full_app(size=SIZE, character_db=volume_db) as pilot:
        screen = pilot.app.screen
        screen.query_one("#personas-library-search", Input).focus()
        await settle(pilot)
        work.armed = True
        await pilot.press("C")
        await wait_until(pilot, lambda: bool(work.windows), what="the window query")
        await settle(pilot)
        work.armed = False
        rows = len(visible_item_ids(screen))
        assert screen.state.search_query == "C"
        assert work.windows == [(200, 0)]
        assert (work.set_options, work.add_options) == (1, 0)
        assert work.prompts == rows == 200
        assert (work.mounts, work.recomposes) == (0, 0)


async def test_a_cursor_keystroke_reads_nothing_and_builds_nothing(volume_db, work):
    async with roleplay_full_app(size=SIZE, character_db=volume_db) as pilot:
        screen = pilot.app.screen
        item_list = screen.query_one(RoleplayItemList)
        item_list.focus()
        await settle(pilot)
        # The first paint read one window and rows remain: a near-end check
        # that ignored the cursor would have read the rest of 348 already.
        assert len(visible_item_ids(screen)) == 200 and item_list.more_available
        work.armed = True
        await pilot.press("down")
        await settle(pilot)
        work.armed = False
        assert work.windows == []
        assert (work.set_options, work.add_options, work.prompts) == (0, 0, 0)
        assert (work.mounts, work.recomposes) == (0, 0)


async def test_a_slow_window_read_never_stalls_the_event_loop(volume_db, monkeypatch):
    """AC#8's stall check, in the discriminating heartbeat form
    (test_personas_deferred_center_views.py): the read is made deliberately
    slow, so the heartbeat fails if it ever runs on the event loop."""
    page = personas_screen_module.get_character_page_for_ui

    def slow(db, **kwargs):
        time.sleep(0.6)
        return page(db, **kwargs)

    async with roleplay_full_app(size=SIZE, character_db=volume_db) as pilot:
        screen = pilot.app.screen
        monkeypatch.setattr(personas_screen_module, "get_character_page_for_ui", slow)
        screen.query_one("#personas-library-search", Input).focus()
        await settle(pilot)
        gaps: list[float] = []
        running = True

        async def heartbeat() -> None:
            loop = asyncio.get_running_loop()
            previous = loop.time()
            while running:
                await asyncio.sleep(0.005)
                now = loop.time()
                gaps.append(now - previous)
                previous = now

        beat = asyncio.create_task(heartbeat())
        await pilot.press("C")
        await wait_until(
            pilot,
            lambda: (
                " of " in str(screen.query_one("#personas-library-pane").border_title)
                and not _window_workers(pilot.app)
            ),
            what="the slow window",
        )
        await asyncio.sleep(0.7)
        running = False
        await beat
        assert gaps
        # A read on the loop would stall it for >= 0.6 s; 0.45 leaves room for
        # a loaded CI runner without letting that through.
        assert max(gaps) < 0.45, f"event loop stalled for {max(gaps):.3f}s"


async def test_with_5000_rows_loaded_a_resize_and_end_do_no_data_work(
    tmp_path_factory, tmp_path, work
):
    """AC#10 (RC-6): scrolled to the end with every window resident, a
    120 <-> 160 resize rebuilds only the prompts the new width changes, each
    once, with at most one set_options; End then does nothing at all."""
    db = open_volume_db(tmp_path, volume_db_path(tmp_path_factory, 5000))
    for n in range(3):
        db.add_character_card({"name": f"Zz {'Long ' * 9}Name {n}", "description": "x"})
    try:
        async with roleplay_full_app(size=SIZE, character_db=db) as pilot:
            screen = pilot.app.screen
            item_list = screen.query_one(RoleplayItemList)
            item_list.focus()
            work.armed = True
            await pilot.press("end")
            await wait_until(
                pilot, lambda: not item_list.more_available, what="every window"
            )
            await settle(pilot)
            work.armed = False
            total = 5000 + 1 + 3
            assert len(visible_item_ids(screen)) == total
            assert work.windows == [(200, offset) for offset in range(200, total, 200)]
            assert (work.set_options, work.add_options) == (0, 1)
            assert work.prompts == total - 200
            assert (work.mounts, work.recomposes) == (0, 0)
            for size in ((160, 45), (120, 36)):
                before = {
                    oid: item_list.prompt_for(oid) for oid in item_list.loaded_ids()
                }
                work.reset()
                work.armed = True
                await pilot.resize_terminal(*size)
                await settle(pilot)
                work.armed = False
                width = item_list.scrollable_content_region.width
                changed = sum(
                    prompt.needs_rebuild(width=width, density=item_list.density)
                    for prompt in before.values()
                )
                assert 3 <= changed < total
                assert work.prompts == changed
                assert work.set_options == 1 and work.add_options == 0
                assert work.windows == []
                assert (work.mounts, work.recomposes) == (0, 0)
            work.reset()
            work.armed = True
            await pilot.press("end")
            await settle(pilot)
            work.armed = False
            assert highlighted_item_id(screen) == visible_item_ids(screen)[-1]
            assert work.windows == []
            assert (work.set_options, work.add_options, work.prompts) == (0, 0, 0)
            assert (work.mounts, work.recomposes) == (0, 0)
    finally:
        db.close_connection()


# ---- The visit-lifecycle hooks (spec 4.11, AC#11; Task 7) ----


class _ReusedRoleplayApp(StyledRoleplayMockApp):
    """Roleplay as an installed screen, so a switch suspends it (PERF-22's path)."""

    def on_mount(self, event: events.Mount) -> None:
        event.prevent_default()  # not the parent's push of a fresh screen
        self.install_screen(PersonasScreen(self), name="roleplay")
        self.install_screen(Screen(), name="elsewhere")
        self.push_screen("roleplay")


def _window_workers(app) -> list:
    return [
        worker
        for worker in app.workers
        if worker.group == "roleplay-list-window"
        and worker.state in (WorkerState.PENDING, WorkerState.RUNNING)
    ]


async def test_a_modal_over_roleplay_keeps_the_marks(mock_app_instance, volume_348):
    """A pushed modal suspends Roleplay, but it is no leave (spec R16)."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        await _mark_rows(pilot, screen, visible_item_ids(screen)[:2])
        await pilot.app.push_screen(ConfirmationDialog(title="t", message="m"))
        await settle(pilot)
        pilot.app.pop_screen()
        await settle(pilot)
        assert len(screen._marked_rows) == 2
        assert _bar(screen)


async def test_leaving_by_suspend_clears_the_marks_and_stops_the_window_worker(
    mock_app_instance, volume_348, monkeypatch
):
    gate = threading.Event()
    reading = threading.Event()
    original = personas_screen_module.get_character_page_for_ui

    def gated(db, **kwargs):
        if kwargs.get("offset"):
            reading.set()
            gate.wait(10)
        return original(db, **kwargs)

    async with open_styled_roleplay(
        "mock",
        mock_app_instance,
        size=SIZE,
        character_db=volume_348,
        app_class=_ReusedRoleplayApp,
    ) as pilot:
        app = pilot.app
        screen = app.screen
        await _mark_rows(pilot, screen, visible_item_ids(screen)[:3])
        monkeypatch.setattr(personas_screen_module, "get_character_page_for_ui", gated)
        screen.query_one(RoleplayItemList).focus()
        await pilot.press("end")
        await wait_until(pilot, reading.is_set, what="the window read")
        assert _window_workers(app)
        try:
            await app.switch_screen("elsewhere")
            await settle(pilot)
            assert screen not in app.screen_stack and screen.is_attached
            assert _window_workers(app) == []
            assert screen._marked_rows == ()
            assert not screen.query_one(RoleplayItemList).marked_rows("character")
        finally:
            gate.set()
        await app.switch_screen("roleplay")
        await settle(pilot)
        assert _bar(screen) == ""
        assert _window_workers(app) == []  # the resume starts none either
        ids = visible_item_ids(screen)
        assert len(ids) == 200 and len(ids) == len(set(ids))  # the late window dropped


@pytest.mark.parametrize("trigger", ["end", "near_end"])
async def test_a_list_loaded_before_a_leave_still_loads_through_after_the_return(
    mock_app_instance, volume_348, trigger
):
    """The leave bumps the page generation; the loaded rows stay the list's rows."""
    async with open_styled_roleplay(
        "mock",
        mock_app_instance,
        size=SIZE,
        character_db=volume_348,
        app_class=_ReusedRoleplayApp,
    ) as pilot:
        app = pilot.app
        screen = app.screen
        assert len(visible_item_ids(screen)) == 200
        await app.switch_screen("elsewhere")
        await settle(pilot)
        await app.switch_screen("roleplay")
        await settle(pilot)
        item_list = screen.query_one(RoleplayItemList)
        item_list.focus()
        if trigger == "end":
            await pilot.press("end")
        else:
            item_list.highlighted = 195
        await wait_until(
            pilot,
            lambda: len(visible_item_ids(screen)) > 200,
            what="the next window after the return",
        )
        if trigger == "end":
            await wait_until(
                pilot,
                lambda: len(visible_item_ids(screen)) == 349,
                what="the whole list",
            )
        await settle(pilot)
        ids = list(visible_item_ids(screen))
        assert len(ids) == len(set(ids))


async def test_a_near_end_read_cancelled_by_a_leave_does_not_stall_the_list(
    mock_app_instance, volume_348, monkeypatch
):
    """The leave cancels an append in flight; the request latch must not stay set."""
    gate = threading.Event()
    reading = threading.Event()
    original = personas_screen_module.get_character_page_for_ui

    def gated(db, **kwargs):
        if kwargs.get("offset") and not gate.is_set():
            reading.set()
            gate.wait(10)
        return original(db, **kwargs)

    async with open_styled_roleplay(
        "mock",
        mock_app_instance,
        size=SIZE,
        character_db=volume_348,
        app_class=_ReusedRoleplayApp,
    ) as pilot:
        app = pilot.app
        screen = app.screen
        item_list = screen.query_one(RoleplayItemList)
        monkeypatch.setattr(personas_screen_module, "get_character_page_for_ui", gated)
        item_list.focus()
        item_list.highlighted = 195
        await wait_until(pilot, reading.is_set, what="the near-end read")
        try:
            await app.switch_screen("elsewhere")
            await settle(pilot)
        finally:
            gate.set()
        await app.switch_screen("roleplay")
        await settle(pilot)
        item_list.focus()
        item_list.highlighted = 190
        await settle(pilot)
        item_list.highlighted = 198
        await wait_until(
            pilot,
            lambda: len(visible_item_ids(screen)) > 200,
            what="a near-end window after the return",
        )


async def test_a_replace_cancelled_by_a_leave_reloads_on_the_return(
    mock_app_instance, volume_348, monkeypatch
):
    gate = threading.Event()
    blocked = threading.Event()
    original = personas_screen_module.get_character_page_for_ui

    def gated(db, **kwargs):
        if kwargs.get("search_term") and kwargs.get("offset") == 0:
            blocked.set()
            gate.wait(10)
        return original(db, **kwargs)

    async with open_styled_roleplay(
        "mock",
        mock_app_instance,
        size=SIZE,
        character_db=volume_348,
        app_class=_ReusedRoleplayApp,
    ) as pilot:
        app = pilot.app
        screen = app.screen
        monkeypatch.setattr(personas_screen_module, "get_character_page_for_ui", gated)
        screen.state.search_query = "Character 03"
        reload = asyncio.create_task(screen._reload_character_page())
        await wait_until(pilot, blocked.is_set, what="the search's first window")
        try:
            await app.switch_screen("elsewhere")
            await settle(pilot)
        finally:
            gate.set()
        await asyncio.gather(reload, return_exceptions=True)
        await app.switch_screen("roleplay")
        await wait_until(
            pilot,
            lambda: len(visible_item_ids(screen)) == 48,
            what="the search's results after the return",
        )
        assert [f"character:{row['id']}" for row in screen._characters] == list(
            visible_item_ids(screen)
        )


async def test_a_modal_over_roleplay_starts_no_reload(mock_app_instance, volume_348):
    async with open_styled_roleplay(
        "mock",
        mock_app_instance,
        size=SIZE,
        character_db=volume_348,
        app_class=_ReusedRoleplayApp,
    ) as pilot:
        screen = pilot.app.screen
        reloads: list[int] = []
        real = screen._reload_character_page

        async def counted(**kwargs):
            reloads.append(1)
            await real(**kwargs)

        screen._reload_character_page = counted
        await pilot.app.push_screen(ConfirmationDialog(title="t", message="m"))
        await settle(pilot)
        pilot.app.pop_screen()
        await settle(pilot)
        assert reloads == []
        assert len(visible_item_ids(screen)) == 200


def _keys_naming_marks(state) -> list[str]:
    """Every key, at any depth of a ``save_state`` snapshot, that names marks."""
    if isinstance(state, dict):
        found = [key for key in state if "mark" in str(key).lower()]
        for value in state.values():
            found += _keys_naming_marks(value)
        return found
    if isinstance(state, (list, tuple)):
        return [key for value in state for key in _keys_naming_marks(value)]
    return []


async def test_leaving_and_returning_clears_the_marks(volume_348, monkeypatch):
    """The real routes: Roleplay unmounts on leave today, and the hook runs then."""
    ended: list[PersonasScreen] = []
    end_visit = PersonasScreen._end_visit

    def record(self: PersonasScreen) -> None:
        ended.append(self)
        end_visit(self)

    monkeypatch.setattr(PersonasScreen, "_end_visit", record)
    async with roleplay_full_app(size=SIZE, character_db=volume_348) as pilot:
        app = pilot.app
        first = app.screen
        await _mark_rows(pilot, first, visible_item_ids(first)[:2])
        assert len(first._marked_rows) == 2
        assert not _keys_naming_marks(first.save_state())  # R16: never saved
        await pilot.press("ctrl+1")
        await wait_until(
            pilot,
            lambda: not isinstance(app.screen, PersonasScreen),
            what="Home",
        )
        await settle(pilot)
        assert first in ended and first._marked_rows == ()
        await pilot.press("ctrl+4")
        await wait_until(
            pilot,
            lambda: (
                isinstance(app.screen, PersonasScreen)
                and len(visible_item_ids(app.screen)) == 200
            ),
            what="Roleplay again",
        )
        await settle(pilot)
        assert app.screen._marked_rows == ()
        assert _bar(app.screen) == ""
        assert _window_workers(app) == []


async def test_quitting_from_roleplay_runs_the_leave_hook_on_unmount(
    mock_app_instance, volume_348, monkeypatch
):
    """The unmount call is the hook's net for a removal that sends no suspend.

    Textual posts ``ScreenSuspend`` to every screen it replaces before
    removing it, so a leave reaches the hook through ``on_screen_suspend``
    first. Only the app's shutdown (``App._close_all``) prunes a screen with
    no suspend: quitting with marks and a window read in flight still ends
    the visit, and the window is fenced.
    """
    gate = threading.Event()
    reading = threading.Event()
    original = personas_screen_module.get_character_page_for_ui
    suspended: list[PersonasScreen] = []
    on_suspend = PersonasScreen.on_screen_suspend

    def gated(db, **kwargs):
        if kwargs.get("offset"):
            reading.set()
            gate.wait(10)
        return original(db, **kwargs)

    def record_suspend(self: PersonasScreen) -> None:
        suspended.append(self)
        on_suspend(self)

    monkeypatch.setattr(PersonasScreen, "on_screen_suspend", record_suspend)
    try:
        async with open_styled_roleplay(
            "mock", mock_app_instance, size=SIZE, character_db=volume_348
        ) as pilot:
            app = pilot.app
            screen = app.screen
            item_list = screen.query_one(RoleplayItemList)
            await _mark_rows(pilot, screen, visible_item_ids(screen)[:3])
            monkeypatch.setattr(
                personas_screen_module, "get_character_page_for_ui", gated
            )
            item_list.focus()
            await pilot.press("end")
            await wait_until(pilot, reading.is_set, what="the window read")
            assert _window_workers(app)
            generation = screen._window_state.generation
            assert len(screen._marked_rows) == 3
    finally:
        gate.set()
    assert suspended == []
    # The pane and its list are pruned before the screen's own unmount, so
    # the screen's mark set is what the hook clears here.
    assert screen._marked_rows == ()
    assert screen._window_state.generation == generation + 1
    assert _window_workers(app) == []


async def test_escape_clears_the_marks(mock_app_instance, volume_348):
    """The bar advertises "Clear esc"; Escape on the list clears this kind's marks."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        await _mark_rows(pilot, screen, visible_item_ids(screen)[:2])
        assert _bar(screen)
        await pilot.press("escape")
        await settle(pilot)
        assert _bar(screen) == ""
        assert screen._marked_rows == ()
        assert screen.focused is screen.query_one(RoleplayItemList)


@styled_tiers
@pytest.mark.parametrize("size", [(120, 36), (80, 24)], ids=["120x36", "80x24"])
async def test_the_marks_bar_paints_every_action_it_shows_whole(
    styled_tier, size, mock_app_instance, volume_348
):
    """Spec 1.5.5: the bar degrades by width, never by clipping.

    The bar's content is two cells narrower than the pane's (its padding), so
    a ladder fed the pane's width cut Clear to "Clea" at 120x36 and painted no
    Delete or Clear at 80x24. Every action shown lies inside the bar with its
    whole label painted, and Delete, which stays down to the count alone,
    opens the one delete modal at both sizes.
    """
    async with open_styled_roleplay(
        styled_tier, mock_app_instance, size=size, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        await _mark_rows(pilot, screen, visible_item_ids(screen)[1:3])
        bar = screen.query_one("#personas-library-marks")
        inside = bar.content_region
        row = painted_rows(screen)[inside.y]
        shown = [
            button
            for button in screen.query(".personas-library-marks-action")
            if button.display
        ]
        assert _bar(screen).startswith("✓ 2")
        for button in shown:
            label = str(button.label)
            region = button.region
            assert inside.x <= region.x and region.right <= inside.right, (
                label,
                region,
                inside,
            )
            assert row[region.x : region.right] == label
        assert "personas-library-marks-delete" in [button.id for button in shown]
        assert await pilot.click("#personas-library-marks-delete")
        await wait_until(
            pilot,
            lambda: (
                isinstance(pilot.app.screen, ConfirmationDialog)
                and bool(pilot.app.screen.query("#confirm-button"))
            ),
            what="the delete modal",
        )
        assert _dialog_text(pilot.app.screen)[0] == "Delete 2 marked"
        await pilot.press("escape")
        await settle(pilot)


@styled_tiers
@pytest.mark.parametrize(
    ("marks", "ascii_glyphs"),
    [(12, False), (2, True)],
    ids=["12-marks", "ascii-2-marks"],
)
async def test_delete_stays_whole_and_clickable_when_the_count_cannot_fit(
    styled_tier, marks, ascii_glyphs, mock_app_instance, volume_348
):
    """At 80x24 the bar has 10 content cells; the count yields before Delete.

    ``✓ 12 Delete`` needs 11 cells and ``[x] 2 Delete`` needs 12, so the
    count moves into Delete's tooltip and Delete stays, whole and clickable.
    The Task 5 review found the count alone there, with no bulk action at
    the standard terminal size.
    """
    async with open_styled_roleplay(
        styled_tier,
        mock_app_instance,
        size=(80, 24),
        ascii_glyphs=ascii_glyphs,
        character_db=volume_348,
    ) as pilot:
        screen = pilot.app.screen
        await _mark_rows(pilot, screen, visible_item_ids(screen)[1 : 1 + marks])
        inside = screen.query_one("#personas-library-marks").content_region
        delete = screen.query_one("#personas-library-marks-delete")
        assert delete.display
        region = delete.region
        assert inside.x <= region.x and region.right <= inside.right, (region, inside)
        assert painted_rows(screen)[inside.y][region.x : region.right] == "Delete"
        assert _bar(screen) == "Delete"
        assert str(delete.tooltip) == f"{marks} marked"
        assert await pilot.click("#personas-library-marks-delete")
        await wait_until(
            pilot,
            lambda: (
                isinstance(pilot.app.screen, ConfirmationDialog)
                and bool(pilot.app.screen.query("#confirm-button"))
            ),
            what="the delete modal",
        )
        assert _dialog_text(pilot.app.screen)[0] == f"Delete {marks} marked"
        await pilot.press("escape")
        await settle(pilot)


@styled_tiers
@pytest.mark.parametrize("size", [(100, 24), (120, 24)], ids=["100x24", "120x24"])
async def test_twelve_marks_at_24_rows_paint_the_count_and_a_whole_delete(
    styled_tier, size, mock_app_instance, volume_348
):
    """At 100-120 columns and 24 rows the pane has two rows under its
    controls. The list's three-row minimum pushed the marks bar below the
    pane, where nothing of it painted (Task 5's re-review probe read it as
    ""; new with B2a, whose bar this is). The list now takes the rows left,
    so the bar paints the ladder's rung for its own width, count first, with
    Delete whole inside it."""
    async with open_styled_roleplay(
        styled_tier, mock_app_instance, size=size, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        await _mark_rows(pilot, screen, visible_item_ids(screen)[1:13])
        assert len(screen._marked_rows) == 12
        pane = screen.query_one("#personas-library-pane").content_region
        bar = screen.query_one("#personas-library-marks")
        item_list = screen.query_one(RoleplayItemList)
        assert pane.contains_region(bar.region), (bar.region, pane)
        assert pane.contains_region(item_list.region), (item_list.region, pane)
        inside = bar.content_region
        view = frame_state.marks_bar_view(12, 0, inside.width, can_export=True)
        assert view.count_text.startswith("✓ 12"), (inside, view)
        painted = view.count_text + "".join(
            view.separator + label for label in view.labels
        )
        assert _bar(screen) == painted, (inside, view)
        delete = screen.query_one("#personas-library-marks-delete")
        region = delete.region
        assert inside.x <= region.x and region.right <= inside.right, (region, inside)
        row = painted_rows(screen)[inside.y]
        assert row[region.x : region.right] == str(delete.label)
        assert await pilot.click("#personas-library-marks-delete")
        await wait_until(
            pilot,
            lambda: (
                isinstance(pilot.app.screen, ConfirmationDialog)
                and bool(pilot.app.screen.query("#confirm-button"))
            ),
            what="the delete modal",
        )
        assert _dialog_text(pilot.app.screen)[0] == "Delete 12 marked"
        await pilot.press("escape")
        await settle(pilot)


@pytest.mark.parametrize(
    "focus_id",
    ["personas-delete", "personas-conversations-search"],
    ids=["inspector-button", "inspector-input"],
)
async def test_escape_away_from_the_list_keeps_the_marks(
    focus_id, mock_app_instance, volume_348
):
    """Spec Q-2: Escape clears marks only on the items list or its marks bar.

    Escape in the Inspector, on a button or in an input other than the
    library's search box, never clears them (the Task 5 review found it
    clearing every mark from any focus).
    """
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(160, 45), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        await select_roleplay_item(
            pilot, screen, _option_id(volume_348, "Character 0010")
        )
        await settle(pilot)
        await _mark_rows(
            pilot,
            screen,
            [_option_id(volume_348, f"Character {n:04d}") for n in (1, 2)],
        )
        target = screen.query_one(f"#{focus_id}")
        target.focus()
        await settle(pilot)
        assert screen.focused is target
        await pilot.press("escape")
        await settle(pilot)
        assert len(screen._marked_rows) == 2
        assert _bar(screen).startswith("✓ 2 marked")


async def test_escape_on_the_marks_bar_clears_the_marks_and_focus_lands_on_the_list(
    mock_app_instance, volume_348
):
    """The marks bar is the list's own context: Escape there clears too (I1)."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        await _mark_rows(pilot, screen, visible_item_ids(screen)[:2])
        delete = screen.query_one("#personas-library-marks-delete")
        delete.focus()
        await settle(pilot)
        assert screen.focused is delete
        await pilot.press("escape")
        await settle(pilot)
        assert _bar(screen) == ""
        assert screen._marked_rows == ()
        assert screen.focused is screen.query_one(RoleplayItemList)


@pytest.mark.parametrize("action", ["export", "clear"], ids=["Export", "Clear"])
async def test_focus_on_a_marks_action_that_a_resize_hides_moves_to_the_list(
    action, mock_app_instance, volume_348
):
    """I1 (the B2a carry-over): a narrower bar drops Clear, then Export.

    On dev the dropped button kept focus until Textual blurred it, and its
    reset moved focus to the bar's next visible sibling, Delete, a move the
    user never made. The pane now hands focus to the list, as the no-match
    block and the hidden bar already did.
    """
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(220, 55), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        await _mark_rows(pilot, screen, visible_item_ids(screen)[:2])
        button = screen.query_one(f"#personas-library-marks-{action}", Button)
        assert button.display
        button.focus()
        await settle(pilot)
        assert screen.focused is button
        await pilot.resize_terminal(80, 24)
        await settle(pilot)
        assert not button.display
        assert screen.query_one("#personas-library-marks-delete", Button).display
        assert screen.focused is screen.query_one(RoleplayItemList)
        assert len(screen._marked_rows) == 2


# ---- An append extends only the list its rows came from (spec 1.5.6 "Window fence") ----


async def _pause_without_settling(pilot) -> None:
    """Let messages run while a held window blocks (``settle`` would wait on it)."""
    for _ in range(20):
        await pilot.pause(0.02)


@pytest.mark.parametrize("trigger", ["near_end", "end"])
@pytest.mark.parametrize("change", ["sort", "search"])
async def test_a_window_asked_for_during_a_reload_never_lands_on_the_old_rows(
    mock_app_instance, volume_348, monkeypatch, trigger, change
):
    """A near-end move or End while a sort or search reload reads its first
    window. Starting an append then cancelled the reload (one exclusive group)
    and laid the new order's rows onto the old ones (B2a review, fix round 1;
    never on dev, whose pager had no appends). End is asked again once the
    reload lands."""
    gate = threading.Event()
    blocked = threading.Event()
    original = personas_screen_module.get_character_page_for_ui

    def gated(db, **kwargs):
        reloading = (
            kwargs.get("order_by") == "modified_desc"
            if change == "sort"
            else bool(kwargs.get("search_term"))
        )
        if reloading and kwargs.get("offset") == 0:
            blocked.set()
            gate.wait(10)
        return original(db, **kwargs)

    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        item_list = screen.query_one(RoleplayItemList)
        old = visible_item_ids(screen)
        assert len(old) == 200 and item_list.more_available
        monkeypatch.setattr(personas_screen_module, "get_character_page_for_ui", gated)
        if change == "sort":
            screen.state.sort_key = "modified_desc"
        else:
            screen.state.search_query = "Character 03"
        reload = asyncio.create_task(screen._reload_character_page())
        await wait_until(pilot, blocked.is_set, what="the reload's first window")
        if trigger == "near_end":
            item_list.highlighted = len(old) - 5
        else:
            item_list.focus()
            await pilot.press("end")
        await _pause_without_settling(pilot)
        gate.set()
        await reload
        expected = [
            f"character:{row['id']}"
            for row in original(
                volume_348,
                limit=100_000,
                offset=0,
                order_by=screen.state.sort_key,
                search_term=(
                    personas_screen_module.quote_fts5_prefix("Character 03")
                    if change == "search"
                    else None
                ),
                tag=None,
            )
        ]
        if trigger == "end":
            await wait_until(
                pilot,
                lambda: (
                    list(visible_item_ids(screen)) == expected
                    and highlighted_item_id(screen) == expected[-1]
                ),
                what="End, asked again once the reload landed",
            )
        await settle(pilot)
        ids = list(visible_item_ids(screen))
        assert ids == expected[: len(ids)]
        assert [f"character:{row['id']}" for row in screen._characters] == ids
        if change == "search":
            assert ids == expected


async def test_a_near_end_move_while_a_search_debounces_appends_nothing(
    mock_app_instance, volume_348, monkeypatch
):
    """The query changes at the keystroke; its reload runs after the debounce.
    A window asked for in between would read the new query at the old list's
    offset and append it to the old rows."""
    monkeypatch.setattr(
        personas_screen_module, "PERSONAS_SEARCH_DEBOUNCE_SECONDS", 30.0
    )
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        item_list = screen.query_one(RoleplayItemList)
        old = visible_item_ids(screen)
        screen.query_one("#personas-library-search", Input).value = "Character"
        await wait_until(
            pilot,
            lambda: screen.state.search_query == "Character",
            what="the keystroke",
        )
        item_list.highlighted = len(old) - 5
        await _pause_without_settling(pilot)
        assert visible_item_ids(screen) == old
        assert len(screen._characters) == len(old)


async def test_a_server_list_without_a_total_counts_its_windows(mock_app_instance):
    """The tldw_api client's ``list_characters`` returns a bare list with no
    total: the title reads ``100+`` until a short window arrives, then the
    loaded count, and the bottom border's M follows (spec 1.5.1, 1.5.6
    "Server"; B2a review, fix round 1)."""
    records = [{"id": n, "name": f"Remote {n:03d}"} for n in range(1, 151)]

    async def list_characters(*, mode, limit, offset):
        return [dict(record) for record in records[offset : offset + limit]]

    mock_app_instance.runtime_backend = "server"
    mock_app_instance.active_server_id = "server-a"
    mock_app_instance.character_persona_scope_service = SimpleNamespace(
        list_characters=list_characters,
        search_characters=AsyncMock(return_value=[]),
        get_character=AsyncMock(return_value=dict(records[0])),
    )
    async with open_styled_roleplay("mock", mock_app_instance, size=SIZE) as pilot:
        screen = pilot.app.screen
        await wait_until(
            pilot,
            lambda: len(visible_item_ids(screen)) == 100,
            what="the first server window",
        )
        assert screen.state.runtime_source == "server"
        pane = screen.query_one("#personas-library-pane")
        item_list = screen.query_one(RoleplayItemList)
        assert str(pane.border_title) == "Characters 100+"
        item_list.focus()
        await pilot.press("end")
        await wait_until(
            pilot,
            lambda: (
                len(visible_item_ids(screen)) == 150 and not item_list.more_available
            ),
            what="every server window",
        )
        await settle(pilot)
        assert str(pane.border_title) == "Characters 150"
        item_list.set_active(visible_item_ids(screen)[-1])
        await settle(pilot)
        assert str(pane.border_subtitle) == "#150 of 150"


def _counted_server(records: list[dict], *, total: bool, found: int):
    """A server whose list reports ``total`` (or a bare list) and whose search
    answers ``found`` rows with no total, counting every call it gets."""
    calls = {"list": 0, "search": 0}

    async def list_characters(*, mode, limit, offset):
        calls["list"] += 1
        window = [dict(record) for record in records[offset : offset + limit]]
        return {"items": window, "total": len(records)} if total else window

    async def search_characters(query, *, mode, limit):
        calls["search"] += 1
        return [dict(record) for record in records[:found]][:limit]

    service = SimpleNamespace(
        list_characters=list_characters,
        search_characters=search_characters,
        get_character=AsyncMock(side_effect=lambda *a, **k: dict(records[0])),
    )
    return service, calls


@pytest.mark.parametrize(
    ("total", "found", "unfiltered", "searched", "failed_reload"),
    [
        (True, 12, "Characters 340", "Characters 12 of 340", False),
        (False, 12, "Characters 100+", "Characters 12 of 100+", False),
        (True, 100, "Characters 340", "Characters 100+ of 340", False),
        (True, 12, "Characters 340", "Characters 12 of 340", True),
    ],
    ids=["known-total", "full-page-no-total", "capped-search", "failed-reload"],
)
async def test_a_server_search_title_reads_n_of_the_last_unfiltered_total(
    mock_app_instance, total, found, unfiltered, searched, failed_reload
):
    """TASK-33910.37 (owner decision 2026-11-05: "12 of 340" / "12 of 100+"):
    a search on server characters reads N of the last unfiltered total, or of
    ``100+`` when that page was full with no total; a search page full with no
    total reads ``100+`` too. The last total outlives a reload that failed
    (the owner's "last unfiltered total"). The M costs no server call. On dev
    the title said a bare "Characters 12"; fixed here."""
    records = [{"id": n, "name": f"Remote {n:03d}"} for n in range(1, 341)]
    service, calls = _counted_server(records, total=total, found=found)
    mock_app_instance.runtime_backend = "server"
    mock_app_instance.active_server_id = "server-a"
    mock_app_instance.character_persona_scope_service = service
    async with open_styled_roleplay("mock", mock_app_instance, size=SIZE) as pilot:
        screen = pilot.app.screen
        await wait_until(
            pilot,
            lambda: len(visible_item_ids(screen)) == 100,
            what="the first server window",
        )
        await settle(pilot)
        pane = screen.query_one("#personas-library-pane")
        assert str(pane.border_title) == unfiltered
        if failed_reload:
            listed = service.list_characters
            service.list_characters = AsyncMock(side_effect=RuntimeError("gone"))
            await screen._reload_character_page()
            await settle(pilot)
            assert str(pane.border_title) == "Characters (?)"
            service.list_characters = listed
        before = dict(calls)
        await _search_settled(pilot, screen, "Remote")
        assert len(visible_item_ids(screen)) == found
        assert str(pane.border_title) == searched
        assert calls == {"list": before["list"], "search": before["search"] + 1}


@pytest.mark.parametrize(
    ("unknown", "found", "searched"),
    [
        ("unfiltered-read-failed", 12, "Characters 12"),
        ("another-server", 12, "Characters 12"),
        ("source-change", 12, "Characters 12"),
        ("outgrown-total", 12, "Characters 12"),
        ("full-page-at-the-total", 100, "Characters 100+"),
        ("full-pages-and-no-totals", 100, "Characters 100+"),
    ],
)
async def test_a_server_search_with_no_unfiltered_total_keeps_its_bare_count(
    mock_app_instance, unknown, found, searched
):
    """TASK-33910.37: with no unfiltered total known for this server (its
    first unfiltered read failed, the total came from another server, or from
    before a source change whose own read failed), or one the title cannot
    honestly use, it keeps dev's bare count ("Characters 12", or "Characters
    100+" for a full search page), never a stale or made-up M. Unusable: a
    known total the search outgrew (the server listed 5, its search found
    12), a full search page against a known total of exactly 100 (dev's bare
    form; this PR's second commit read "100+ of 100"), and a full page on
    both sides with no totals (it read "100+ of 100+"). Unchanged from dev."""
    records = [{"id": n, "name": f"Remote {n:03d}"} for n in range(1, 341)]
    service, calls = _counted_server(
        records, total=unknown != "full-pages-and-no-totals", found=found
    )
    if unknown == "unfiltered-read-failed":
        service.list_characters = AsyncMock(side_effect=RuntimeError("unreachable"))
    elif unknown in ("outgrown-total", "full-page-at-the-total"):
        listed = 5 if unknown == "outgrown-total" else 100
        service.list_characters = AsyncMock(
            return_value={
                "items": [dict(r) for r in records[:listed]],
                "total": listed,
            }
        )
    mock_app_instance.runtime_backend = "server"
    mock_app_instance.active_server_id = "server-a"
    mock_app_instance.character_persona_scope_service = service
    async with open_styled_roleplay("mock", mock_app_instance, size=SIZE) as pilot:
        screen = pilot.app.screen
        pane = screen.query_one("#personas-library-pane")
        await wait_until(
            pilot,
            lambda: (
                str(pane.border_title)
                in (
                    "Characters 340",
                    "Characters 5",
                    "Characters 100",
                    "Characters 100+",
                    "Characters (?)",
                )
            ),
            what="the unfiltered server read",
        )
        await settle(pilot)
        if unknown == "another-server":
            assert str(pane.border_title) == "Characters 340"
            mock_app_instance.active_server_id = "server-b"
        elif unknown == "source-change":
            assert str(pane.border_title) == "Characters 340"
            service.list_characters = AsyncMock(side_effect=RuntimeError("gone"))
            await screen.handle_runtime_backend_changed("server")
            await settle(pilot)
            assert str(pane.border_title) == "Characters (?)"
        await _search_settled(pilot, screen, "Remote")
        assert len(visible_item_ids(screen)) == found
        assert str(pane.border_title) == searched
        assert calls["search"] == 1


# ---- The window state's one owner and its edge cases (TASK-33910.34) ----
#
# Each case below is new with B2a (dev's paged list had no windows) and is
# fixed by TASK-33910.34, which gives the list's window state one owner
# (``frame_state.ListWindowState``).


def _listed(db, *, order_by: str = "name_asc", query: str | None = None) -> list[str]:
    """Every option id one sort and search lists, in the list's order."""
    search = personas_screen_module.quote_fts5_prefix(query) if query else None
    rows = Character_Chat_Lib.get_character_page_for_ui(
        db, limit=100_000, offset=0, order_by=order_by, search_term=search, tag=None
    )
    return [f"character:{row['id']}" for row in rows]


def _hold_the_sorts_first_window(
    monkeypatch,
) -> tuple[threading.Event, threading.Event]:
    """Hold the ``modified_desc`` reload's first read until the gate opens."""
    gate, blocked = threading.Event(), threading.Event()
    original = personas_screen_module.get_character_page_for_ui

    def gated(db, **kwargs):
        if kwargs.get("order_by") == "modified_desc" and kwargs.get("offset") == 0:
            blocked.set()
            gate.wait(10)
        return original(db, **kwargs)

    monkeypatch.setattr(personas_screen_module, "get_character_page_for_ui", gated)
    return gate, blocked


async def _open_past_row_200(screen, db, offset: int = 300) -> str:
    """Open the character at name row ``offset`` as a restore does: a load-through."""
    target = db.list_character_cards_page(limit=1, offset=offset)[0]
    screen._pending_restore = {
        "kind": "character",
        "id": str(target["id"]),
        "name": target["name"],
        "preview": None,
    }
    await screen._apply_pending_restore()
    return f"character:{target['id']}"


@pytest.mark.parametrize("newer", [None, "home"])
async def test_end_asked_for_during_a_reload_replays_only_if_no_cursor_move_came_after(
    mock_app_instance, volume_348, monkeypatch, newer
):
    """AC#2: End while a sort reloads is asked again once the sorted list
    lands, unless the user moved the cursor after it (Home here). B2a
    replayed it regardless: End then Home still loaded every row and left
    the cursor on the last one."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        item_list = screen.query_one(RoleplayItemList)
        gate, blocked = _hold_the_sorts_first_window(monkeypatch)
        screen.state.sort_key = "modified_desc"
        reload = asyncio.create_task(screen._reload_character_page())
        try:
            await wait_until(pilot, blocked.is_set, what="the sort's first window")
            item_list.focus()
            await pilot.press("end")
            if newer == "home":
                await pilot.press("home")
            await _pause_without_settling(pilot)
        finally:
            gate.set()
        await reload
        expected = _listed(volume_348, order_by="modified_desc")
        if newer is None:
            await wait_until(
                pilot,
                lambda: (
                    list(visible_item_ids(screen)) == expected
                    and highlighted_item_id(screen) == expected[-1]
                ),
                what="End, asked again on the sorted list",
            )
            return
        await settle(pilot)
        await _pause_without_settling(pilot)
        assert list(visible_item_ids(screen)) == expected[:200]
        assert highlighted_item_id(screen) != expected[-1]


@pytest.mark.parametrize("newer", [None, "selection"])
async def test_a_load_through_asked_for_during_a_reload_replays_only_if_no_selection_came_after(
    mock_app_instance, volume_348, monkeypatch, newer
):
    """AC#2: a load-through (a restore of a row past the loaded end) while a
    sort reloads is asked again once the sorted list lands, unless the user
    opened another row after it. B2a replayed it regardless, so the row the
    user opened lost the loaded marker and the cursor to the restored one."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        item_list = screen.query_one(RoleplayItemList)
        gate, blocked = _hold_the_sorts_first_window(monkeypatch)
        screen.state.sort_key = "modified_desc"
        reload = asyncio.create_task(screen._reload_character_page())
        try:
            await wait_until(pilot, blocked.is_set, what="the sort's first window")
            target = await _open_past_row_200(screen, volume_348)
            assert target not in visible_item_ids(screen)
            if newer == "selection":
                chosen = visible_item_ids(screen)[10]
                await select_roleplay_item(pilot, screen, chosen)
                await wait_until(
                    pilot,
                    lambda: item_list.active_id == chosen,
                    what="the newer selection",
                )
        finally:
            gate.set()
        await reload
        if newer is None:
            await wait_until(
                pilot,
                lambda: (
                    item_list.active_id == target
                    and highlighted_item_id(screen) == target
                ),
                what="the load-through, asked again on the sorted list",
            )
            return
        await settle(pilot)
        await _pause_without_settling(pilot)
        assert item_list.active_id == chosen
        assert highlighted_item_id(screen) != target


async def test_end_pressed_during_the_search_debounce_lands_on_the_new_lists_last_row(
    mock_app_instance, volume_348, monkeypatch
):
    """AC#3: End while a search waits out its debounce. B2a deferred End
    under the fence taken before the search's reload bumped the generation,
    so the landed list never matched it and End was dropped. The debounce
    is long here and fired by hand (its own callback), so End is certain to
    land inside it."""
    monkeypatch.setattr(
        personas_screen_module, "PERSONAS_SEARCH_DEBOUNCE_SECONDS", 60.0
    )
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        item_list = screen.query_one(RoleplayItemList)
        screen.query_one("#personas-library-search", Input).value = "Seeded"
        await wait_until(
            pilot,
            lambda: screen.state.search_query == "Seeded",
            what="the keystroke",
        )
        item_list.focus()
        await pilot.press("end")
        await _pause_without_settling(pilot)
        assert screen._search_debounce_timer is not None
        assert len(visible_item_ids(screen)) == 200
        screen._cancel_search_debounce()
        screen._start_debounced_search_render(query="Seeded", mode="characters")
        expected = _listed(volume_348, order_by=screen.state.sort_key, query="Seeded")
        assert len(expected) > 200
        await wait_until(
            pilot,
            lambda: (
                list(visible_item_ids(screen)) == expected
                and highlighted_item_id(screen) == expected[-1]
            ),
            what="End on the searched list's last row",
        )


async def test_enter_after_end_during_the_search_debounce_lands_on_the_first_match(
    mock_app_instance, volume_348, monkeypatch
):
    """End during the debounce is owed to the searched list (AC#3), and Enter
    in the search box after it is a newer cursor move (AC#2): the searched
    list lands with the cursor on its first match and End is not asked
    again. Dev dropped End here anyway (AC#3's defect), so this is green on
    dev; it pins that AC#3's fix leaves Enter in charge.

    Enter does not wait for the render (TASK-33910.35 removed the 2 s cap
    that made this test load-sensitive under xdist), so every check waits on
    its condition, not on a fixed time."""
    monkeypatch.setattr(
        personas_screen_module, "PERSONAS_SEARCH_DEBOUNCE_SECONDS", 60.0
    )
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        item_list = screen.query_one(RoleplayItemList)
        search = screen.query_one("#personas-library-search", Input)
        search.value = "Seeded"
        await wait_until(
            pilot,
            lambda: screen.state.search_query == "Seeded",
            what="the keystroke",
        )
        item_list.focus()
        await pilot.press("end")
        await _pause_without_settling(pilot)
        assert screen._search_debounce_timer is not None
        search.focus()
        await pilot.press("enter")
        expected = _listed(volume_348, order_by=screen.state.sort_key, query="Seeded")
        await wait_until(
            pilot,
            lambda: (
                list(visible_item_ids(screen)) == expected[:200]
                and highlighted_item_id(screen) == expected[0]
            ),
            what="the searched list with the cursor on its first match",
        )
        await settle(pilot)
        await _pause_without_settling(pilot)
        await settle(pilot)
        assert list(visible_item_ids(screen)) == expected[:200]
        assert highlighted_item_id(screen) == expected[0]
        assert screen.focused is item_list


async def test_an_end_still_reading_yields_to_a_newer_cursor_move(
    mock_app_instance, volume_348, monkeypatch
):
    """End reads every window, then moves the cursor to the last row; Home
    pressed while it reads wins, and the rows still load. B2a moved the
    cursor to the last row regardless (the same rule as AC#2's, for a read
    no reload deferred)."""
    gate, reading = threading.Event(), threading.Event()
    original = personas_screen_module.get_character_page_for_ui

    def gated(db, **kwargs):
        if kwargs.get("offset") and not gate.is_set():
            reading.set()
            gate.wait(10)
        return original(db, **kwargs)

    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        item_list = screen.query_one(RoleplayItemList)
        monkeypatch.setattr(personas_screen_module, "get_character_page_for_ui", gated)
        item_list.focus()
        await select_roleplay_item(pilot, screen, index=5, load=False)
        try:
            await pilot.press("end")
            await wait_until(pilot, reading.is_set, what="End's read")
            await pilot.press("home")
        finally:
            gate.set()
        expected = _db_ids(volume_348)
        await wait_until(
            pilot,
            lambda: list(visible_item_ids(screen)) == expected,
            what="every row, loaded by End",
        )
        await settle(pilot)
        assert highlighted_item_id(screen) == expected[0]


@pytest.mark.parametrize("move", ["end", "load_through"])
async def test_a_move_whose_append_a_write_reload_cancels_completes_on_the_reloaded_list(
    mock_app_instance, volume_348, monkeypatch, move
):
    """AC#4: a write (a card saved elsewhere) reloads the list from its anchor
    while End's or a load-through's append is still reading, and the reload
    cancels that append (one exclusive worker group). B2a lost the move:
    the list stayed at its first 200 rows."""
    gate, reading = threading.Event(), threading.Event()
    original = personas_screen_module.get_character_page_for_ui

    def gated(db, **kwargs):
        if kwargs.get("offset") and not gate.is_set():
            reading.set()
            gate.wait(10)
        return original(db, **kwargs)

    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        item_list = screen.query_one(RoleplayItemList)
        monkeypatch.setattr(personas_screen_module, "get_character_page_for_ui", gated)
        try:
            if move == "end":
                item_list.focus()
                await pilot.press("end")
            else:
                target = await _open_past_row_200(screen, volume_348)
            await wait_until(pilot, reading.is_set, what="the append's read")
            await screen.refresh_character_library_list(None)
        finally:
            gate.set()
        expected = _db_ids(volume_348)
        if move == "end":
            await wait_until(
                pilot,
                lambda: (
                    list(visible_item_ids(screen)) == expected
                    and highlighted_item_id(screen) == expected[-1]
                ),
                what="End, completed on the reloaded list",
            )
        else:
            await wait_until(
                pilot,
                lambda: (
                    item_list.active_id == target
                    and highlighted_item_id(screen) == target
                ),
                what="the load-through, completed on the reloaded list",
            )
        ids = list(visible_item_ids(screen))
        assert ids == expected[: len(ids)]


async def test_a_load_through_a_newer_list_cancelled_never_moves_the_cursor_later(
    mock_app_instance, volume_348, monkeypatch
):
    """AC#5: a search starts a newer list while a load-through is still
    reading. B2a kept the row waiting, so when the user later moved far
    enough down the searched list for a window to bring that row in, the
    cursor jumped to it (B2a's final review fixed the kind-switch case)."""
    gate, reading = threading.Event(), threading.Event()
    original = personas_screen_module.get_character_page_for_ui

    def gated(db, **kwargs):
        if kwargs.get("offset") and not kwargs.get("search_term") and not gate.is_set():
            reading.set()
            gate.wait(10)
        return original(db, **kwargs)

    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        item_list = screen.query_one(RoleplayItemList)
        monkeypatch.setattr(personas_screen_module, "get_character_page_for_ui", gated)
        try:
            target = await _open_past_row_200(screen, volume_348)
            await wait_until(pilot, reading.is_set, what="the load-through's read")
            screen.state.search_query = "Seeded"
            await screen._reload_character_page()
        finally:
            gate.set()
        await settle(pilot)
        searched = _listed(volume_348, query="Seeded")
        assert list(visible_item_ids(screen)) == searched[:200]
        assert target in searched[200:]
        item_list.focus()
        item_list.highlighted = 195
        await wait_until(
            pilot,
            lambda: target in visible_item_ids(screen),
            what="the later window holding the cancelled load-through's row",
        )
        await settle(pilot)
        await _pause_without_settling(pilot)
        assert highlighted_item_id(screen) == searched[195]


async def test_a_window_asked_for_before_a_server_reloads_blank_never_cancels_that_reload(
    mock_app_instance,
):
    """AC#6: a server reload first blanks the list. B2a took the blank for the
    new list's rows, so a near-end request queued before the blank and
    handled after it started an offset-0 append, and that cancelled the
    reload (one exclusive worker group): the reload's anchor restore, its
    selection mark and a deferred End were lost.

    The request is a synthetic ``WindowWanted`` posted to the list after the
    blank: a real near-end scroll queued before the blank cannot be timed in
    a test. The screen's real handler (``_handle_window_wanted``) takes it,
    after bubbling through the pane as a real one would."""
    records = [{"id": n, "name": f"Remote {n:03d}"} for n in range(1, 151)]
    offsets: list[int] = []
    hold, holding = asyncio.Event(), asyncio.Event()
    armed = False

    async def list_characters(*, mode, limit, offset):
        offsets.append(offset)
        if armed and not hold.is_set():
            holding.set()
            await hold.wait()
        return [dict(record) for record in records[offset : offset + limit]]

    mock_app_instance.runtime_backend = "server"
    mock_app_instance.active_server_id = "server-a"
    mock_app_instance.character_persona_scope_service = SimpleNamespace(
        list_characters=list_characters,
        search_characters=AsyncMock(return_value=[]),
        get_character=AsyncMock(return_value=dict(records[0])),
    )
    async with open_styled_roleplay("mock", mock_app_instance, size=SIZE) as pilot:
        screen = pilot.app.screen
        await wait_until(
            pilot,
            lambda: len(visible_item_ids(screen)) == 100,
            what="the first server window",
        )
        item_list = screen.query_one(RoleplayItemList)
        cursor = visible_item_ids(screen)[50]
        await select_roleplay_item(pilot, screen, cursor, load=False)
        await settle(pilot)
        armed = True
        offsets.clear()
        write = asyncio.create_task(screen.refresh_character_library_list(None))
        try:
            await wait_until(pilot, holding.is_set, what="the reload's read")
            assert visible_item_ids(screen) == ()
            item_list.post_message(
                RoleplayItemList.WindowWanted(item_list, reason="near_end")
            )
            await _pause_without_settling(pilot)
        finally:
            hold.set()
        await write
        await settle(pilot)
        assert offsets == [0]
        assert len(visible_item_ids(screen)) == 100
        assert highlighted_item_id(screen) == cursor


async def test_a_leave_during_the_search_debounce_stops_it_and_the_return_loads_through(
    mock_app_instance, volume_348, monkeypatch
):
    """AC#7, the real suspend path: Roleplay left by ``switch_screen`` while
    its search waits out the debounce. B2a left the timer running, so the
    search read the database while Roleplay was away. Now the leave stops
    the timer, and the return reloads the searched list, which then loads
    through (End reaches its last row)."""
    monkeypatch.setattr(personas_screen_module, "PERSONAS_SEARCH_DEBOUNCE_SECONDS", 1.0)
    reads: list[object] = []
    original = personas_screen_module.get_character_page_for_ui

    def counted(db, **kwargs):
        reads.append(kwargs.get("search_term"))
        return original(db, **kwargs)

    async with open_styled_roleplay(
        "mock",
        mock_app_instance,
        size=SIZE,
        character_db=volume_348,
        app_class=_ReusedRoleplayApp,
    ) as pilot:
        app = pilot.app
        screen = app.screen
        item_list = screen.query_one(RoleplayItemList)
        monkeypatch.setattr(
            personas_screen_module, "get_character_page_for_ui", counted
        )
        screen.query_one("#personas-library-search", Input).value = "Seeded"
        await wait_until(
            pilot,
            lambda: screen.state.search_query == "Seeded",
            what="the keystroke",
        )
        assert screen._search_debounce_timer is not None
        await app.switch_screen("elsewhere")
        await settle(pilot)
        assert screen not in app.screen_stack and screen.is_attached
        assert screen._search_debounce_timer is None
        away = len(reads)
        await pilot.pause(1.5)  # past the debounce: a live timer would have read
        assert len(reads) == away
        await app.switch_screen("roleplay")
        await settle(pilot)
        expected = _listed(volume_348, order_by=screen.state.sort_key, query="Seeded")
        assert list(visible_item_ids(screen)) == expected[:200]
        item_list.focus()
        await pilot.press("end")
        await wait_until(
            pilot,
            lambda: (
                list(visible_item_ids(screen)) == expected
                and highlighted_item_id(screen) == expected[-1]
            ),
            what="End loading through after the return",
        )


async def test_a_leave_inside_a_replaces_paint_reloads_on_the_return(
    mock_app_instance, volume_348, monkeypatch
):
    """AC#7, the real suspend path: Roleplay left while a replace paints its
    rows. A paint yields only where ``update_rows`` swaps the pane's status
    line, that is when the list goes from empty (or recovery) to rows or
    back (frame slice B2b's no-match message updates in place and yields
    nothing), so the case built here is the reachable one: a failed read's
    recovery row, then the read again (Retry's path). The hold sits exactly
    at that swap and only when the status really changes. B2a counted the
    painting rows as landed, so the return reloaded nothing, and the paint
    the leave cancelled never said rows lay past the new list's end: End
    stopped at row 200 for good. Now the return reloads the list, and End
    loads through."""
    painting, release = asyncio.Event(), asyncio.Event()
    armed = False
    sync_status = PersonasLibraryPane._sync_status
    page = personas_screen_module.get_character_page_for_ui
    fail = {"on": False}

    def window(db, **kwargs):
        if fail["on"]:
            raise RuntimeError("disk I/O error")
        return page(db, **kwargs)

    monkeypatch.setattr(personas_screen_module, "get_character_page_for_ui", window)

    async def held(self, status):
        nonlocal armed
        if armed and status != self._status_key:
            armed = False
            painting.set()
            await release.wait()
        await sync_status(self, status)

    monkeypatch.setattr(PersonasLibraryPane, "_sync_status", held)
    async with open_styled_roleplay(
        "mock",
        mock_app_instance,
        size=SIZE,
        character_db=volume_348,
        app_class=_ReusedRoleplayApp,
    ) as pilot:
        app = pilot.app
        screen = app.screen
        item_list = screen.query_one(RoleplayItemList)
        fail["on"] = True
        await screen._reload_character_page()
        await settle(pilot)
        assert visible_item_ids(screen) == () and not item_list.more_available
        assert screen.query("#personas-library-recovery")
        armed = True
        fail["on"] = False
        reload = asyncio.create_task(screen._reload_character_page())
        try:
            await wait_until(pilot, painting.is_set, what="the replace's paint")
            await app.switch_screen("elsewhere")
            await settle(pilot)
            assert screen not in app.screen_stack
        finally:
            release.set()
        await asyncio.gather(reload, return_exceptions=True)
        await app.switch_screen("roleplay")
        await settle(pilot)
        item_list.focus()
        await pilot.press("end")
        expected = _db_ids(volume_348)
        await wait_until(
            pilot,
            lambda: (
                list(visible_item_ids(screen)) == expected
                and highlighted_item_id(screen) == expected[-1]
            ),
            what="End loading through after the return",
        )


def _failing_after_row_200(fail: dict):
    """``get_character_page_for_ui`` that raises for any window past row 0 while ``fail["on"]``."""
    original = personas_screen_module.get_character_page_for_ui

    def flaky(db, **kwargs):
        if kwargs.get("offset") and fail["on"]:
            raise RuntimeError("disk I/O error")
        return original(db, **kwargs)

    return flaky


@pytest.mark.parametrize("failure", ["raise", "no_database"])
@pytest.mark.parametrize("move", ["end", "load_through"])
async def test_a_failed_read_leaves_no_move_owed_for_a_later_write_reload(
    mock_app_instance, volume_348, monkeypatch, move, failure
):
    """Fix round 1 (review finding 1): End's or a load-through's read fails
    (the read raises, or no database is there to read), and later an
    unrelated write (a save, an import, a Console or agent write) reloads the
    same list. The move must not come back then. This PR's first push kept
    it owed, so that reload read every remaining row and moved the cursor (to
    the last row, or to the restored row); dev drops it."""
    fail = {"on": True}
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        item_list = screen.query_one(RoleplayItemList)
        if failure == "raise":
            monkeypatch.setattr(
                personas_screen_module,
                "get_character_page_for_ui",
                _failing_after_row_200(fail),
            )
        else:
            database = screen._character_db
            screen._character_db = lambda: None if fail["on"] else database()
        item_list.focus()
        await select_roleplay_item(pilot, screen, index=5, load=False)
        before = highlighted_item_id(screen)
        if move == "end":
            await pilot.press("end")
        else:
            await _open_past_row_200(screen, volume_348)
        await settle(pilot)
        await _pause_without_settling(pilot)
        assert len(visible_item_ids(screen)) == 200
        assert highlighted_item_id(screen) == before
        fail["on"] = False
        await screen.refresh_character_library_list(None)
        await settle(pilot)
        await _pause_without_settling(pilot)
        await settle(pilot)
        assert len(visible_item_ids(screen)) == 200
        assert highlighted_item_id(screen) == before


async def test_a_failed_read_lets_the_list_ask_again_near_its_end(
    mock_app_instance, volume_348, monkeypatch
):
    """Fix round 1 (review finding 1): a read that fails answers the request,
    so the next move near the loaded end asks again. On dev and on this PR's
    first push the near-end latch stayed set until another list landed, so no
    window came."""
    fail = {"on": True}
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        item_list = screen.query_one(RoleplayItemList)
        monkeypatch.setattr(
            personas_screen_module,
            "get_character_page_for_ui",
            _failing_after_row_200(fail),
        )
        item_list.focus()
        await pilot.press("end")
        await settle(pilot)
        await _pause_without_settling(pilot)
        assert len(visible_item_ids(screen)) == 200
        fail["on"] = False
        item_list.highlighted = 190
        await settle(pilot)
        item_list.highlighted = 195
        await wait_until(
            pilot,
            lambda: len(visible_item_ids(screen)) > 200,
            what="the next window after the failed read",
        )


@pytest.mark.parametrize("failure", ["raise", "no_list_call"])
async def test_a_failed_server_read_leaves_no_end_owed_for_a_later_write_reload(
    mock_app_instance, failure
):
    """Fix round 1 (review finding 1), on a server source: End's read fails
    (the call raises, or the service has no list call), then a write reloads
    the list; End must not come back and load every row. This PR's first
    push replayed it; dev drops it."""
    records = [{"id": n, "name": f"Remote {n:03d}"} for n in range(1, 151)]
    fail = {"on": False}

    async def list_characters(*, mode, limit, offset):
        if offset and fail["on"]:
            raise RuntimeError("server unreachable")
        return [dict(record) for record in records[offset : offset + limit]]

    mock_app_instance.runtime_backend = "server"
    mock_app_instance.active_server_id = "server-a"
    mock_app_instance.character_persona_scope_service = SimpleNamespace(
        list_characters=list_characters,
        search_characters=AsyncMock(return_value=[]),
        get_character=AsyncMock(return_value=dict(records[0])),
    )
    async with open_styled_roleplay("mock", mock_app_instance, size=SIZE) as pilot:
        screen = pilot.app.screen
        await wait_until(
            pilot,
            lambda: len(visible_item_ids(screen)) == 100,
            what="the first server window",
        )
        item_list = screen.query_one(RoleplayItemList)
        item_list.focus()
        await select_roleplay_item(pilot, screen, index=5, load=False)
        before = highlighted_item_id(screen)
        service = mock_app_instance.character_persona_scope_service
        if failure == "raise":
            fail["on"] = True
        else:
            service.list_characters = None
        await pilot.press("end")
        await settle(pilot)
        await _pause_without_settling(pilot)
        assert len(visible_item_ids(screen)) == 100
        fail["on"] = False
        service.list_characters = list_characters
        await screen.refresh_character_library_list(None)
        await settle(pilot)
        await _pause_without_settling(pilot)
        await settle(pilot)
        assert len(visible_item_ids(screen)) == 100
        assert highlighted_item_id(screen) == before


async def test_a_background_refresh_of_the_open_card_does_not_cancel_end(
    mock_app_instance, volume_348, monkeypatch
):
    """Fix round 1 (review finding 2): a Console save of the open character
    re-selects it while End reads. That is no user move, so End still lands
    on the last row. This PR's first push took it for a newer selection and
    cancelled End; dev does not."""
    gate, reading = threading.Event(), threading.Event()
    original = personas_screen_module.get_character_page_for_ui

    def gated(db, **kwargs):
        if kwargs.get("offset") and not gate.is_set():
            reading.set()
            gate.wait(10)
        return original(db, **kwargs)

    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        item_list = screen.query_one(RoleplayItemList)
        opened = visible_item_ids(screen)[5]
        await select_roleplay_item(pilot, screen, opened)
        await wait_until(
            pilot, lambda: item_list.active_id == opened, what="the opened row"
        )
        await settle(pilot)
        monkeypatch.setattr(personas_screen_module, "get_character_page_for_ui", gated)
        item_list.focus()
        try:
            await pilot.press("end")
            await wait_until(pilot, reading.is_set, what="End's read")
            await screen._on_character_card_changed(
                CharacterCardChanged(int(opened.split(":")[1]))
            )
            await pilot.pause()
        finally:
            gate.set()
        expected = _db_ids(volume_348)
        await wait_until(
            pilot,
            lambda: (
                list(visible_item_ids(screen)) == expected
                and highlighted_item_id(screen) == expected[-1]
            ),
            what="End on the last row",
        )


async def test_reopening_the_open_row_past_the_loaded_window_loads_through_to_it(
    mock_app_instance, volume_348
):
    """Fix round 2: the open character (name row 300) is past the loaded
    window after a reload from row 0 (a search, then the search cleared),
    and is opened again by a user path (here ``_select_character`` with the
    same id, as a Console hand-off or a re-open does). Dev loads through to
    it and puts the cursor on it; fix round 1 left it unloaded, because it
    owed a row only when the open row changed."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        item_list = screen.query_one(RoleplayItemList)
        target = await _open_past_row_200(screen, volume_348)
        await wait_until(
            pilot,
            lambda: highlighted_item_id(screen) == target,
            what="the restored row past row 200",
        )
        screen.state.search_query = "Character 00"
        await screen._reload_character_page()
        screen.state.search_query = ""
        await screen._reload_character_page()
        await settle(pilot)
        assert len(visible_item_ids(screen)) == 200
        assert target not in visible_item_ids(screen)
        assert item_list.active_id == target
        record = volume_348.get_character_card_by_id(int(target.split(":")[1]))
        await screen._select_character(str(record["id"]), record["name"])
        await wait_until(
            pilot,
            lambda: (
                target in visible_item_ids(screen)
                and highlighted_item_id(screen) == target
            ),
            what="the re-opened row, loaded through",
        )
        assert item_list.active_id == target


async def test_the_screen_and_its_list_share_one_window_state(
    mock_app_instance, volume_348
):
    """AC#1: one owner for the window state, shared by the screen and the list."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        item_list = screen.query_one(RoleplayItemList)
        window = screen._window_state
        assert isinstance(window, frame_state.ListWindowState)
        assert item_list.window_state is window
        assert item_list.more_available is window.more_available is True
        assert window.rows_current(screen._list_fence())


# ---- Enter in the search box returns at once (TASK-33910.35) ----
#
# On dev (new with B2a) Enter awaited its search's render inside the screen's
# message handler, bounded at 2 s, so every non-priority key waited with it,
# and a search slower than 2 s missed the four-key find. Both are fixed here:
# Enter owes the cursor on the searched list's first match, the list takes it
# when the rows land, and Enter on the list opens nothing until then.


class _HeldSearch:
    """The first local search read for "0042" held in its thread until released."""

    def __init__(self) -> None:
        self.release = threading.Event()
        self.reading = threading.Event()
        page = personas_screen_module.get_character_page_for_ui

        def held(db, **kwargs):
            if (
                "0042" in str(kwargs.get("search_term") or "")
                and not self.reading.is_set()
            ):
                self.reading.set()
                self.release.wait(20)
            return page(db, **kwargs)

        self.read = held


def _record_spaces(monkeypatch, gate: threading.Event) -> list[bool]:
    """Every space the list handles, with whether the held read was released.

    Space on a character row does nothing, so it probes "a key is handled at
    once" without changing the find. B2a probed with Escape, which since
    frame slice B2b clears the active search from the list (spec 4.5 rung 8,
    owner decision D4) and so ends the find itself.
    """
    handled: list[bool] = []
    toggle = RoleplayItemList.action_toggle_highlighted

    def record(self) -> None:
        handled.append(gate.is_set())
        toggle(self)

    monkeypatch.setattr(RoleplayItemList, "action_toggle_highlighted", record)
    return handled


@pytest.mark.parametrize("debounce", ["pending", "fired"])
async def test_the_four_key_find_opens_the_first_match_after_a_read_slower_than_2_s(
    mock_app_instance, volume_348, monkeypatch, debounce
):
    """AC#1-#3 on a local source: the read is held for 2.4 s (past the 2 s cap
    dev has had since B2a), a key after Enter is handled at once, a second
    Enter on the list opens nothing and cancels nothing, and when the rows
    arrive the cursor is on the first match and that admitted Enter opens it. On
    dev a read slower than 2 s misses the find (Enter gives up and moves the
    cursor onto the previous results); fixed here."""
    target = volume_348.get_character_card_by_name("Character 0042")
    target_id = f"character:{target['id']}"
    held = _HeldSearch()
    spaces = _record_spaces(monkeypatch, held.release)
    if debounce == "pending":
        monkeypatch.setattr(
            personas_screen_module, "PERSONAS_SEARCH_DEBOUNCE_SECONDS", 60.0
        )
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        item_list = screen.query_one(RoleplayItemList)
        monkeypatch.setattr(
            personas_screen_module, "get_character_page_for_ui", held.read
        )
        opened_before = screen.state.selected_entity_id
        try:
            await pilot.press("ctrl+f", *"Character 0042")
            if debounce == "fired":
                await wait_until(pilot, held.reading.is_set, what="the debounced read")
            else:
                assert screen._search_debounce_timer is not None
            held_since = time.monotonic()
            await pilot.press("enter")
            # Dev's Enter holds the screen for 2 s; 1.5 s is the margin. Timed
            # right after the key, not after the polling that follows.
            assert time.monotonic() - held_since < 1.5
            await wait_until(
                pilot, held.reading.is_set, what="the read, started by Enter"
            )
            assert screen._search_debounce_timer is None
            assert screen.focused is item_list
            # AC#1: a key right after Enter is handled while the read is held.
            await pilot.press("space")
            assert spaces == [False]
            # AC#3: Enter on the list opens nothing, and the landing stays owed.
            await pilot.press("enter")
            await _pause_without_settling(pilot)
            assert screen.state.selected_entity_id == opened_before
            assert screen._window_state.landing_owed()
            await pilot.pause(max(0.0, 2.4 - (time.monotonic() - held_since)))
        finally:
            held.release.set()
        await wait_until(
            pilot,
            lambda: highlighted_item_id(screen) == target_id,
            what="the first match under the cursor",
        )
        assert visible_item_ids(screen) == (target_id,)
        assert not screen._window_state.landing_owed()
        await wait_until(
            pilot,
            lambda: screen.state.selected_entity_id == str(target["id"]),
            what="the first match's card",
        )


async def test_the_four_key_find_opens_the_first_match_after_a_slow_server_search(
    mock_app_instance,
):
    """AC#2 on a server source: the search is held for 2.4 s. Dev's reload
    blanks the list first, so on dev the second Enter opens nothing at any
    server latency, and past 2 s even B2a's wait gives up; fixed here."""
    records = [{"id": n, "name": f"Remote {n:03d}"} for n in range(1, 151)]
    release, searching = asyncio.Event(), asyncio.Event()

    async def list_characters(*, mode, limit, offset):
        return [dict(record) for record in records[offset : offset + limit]]

    async def search_characters(query, *, mode, limit):
        searching.set()
        await release.wait()
        return [dict(record) for record in records if query in record["name"]][:limit]

    mock_app_instance.runtime_backend = "server"
    mock_app_instance.active_server_id = "server-a"
    mock_app_instance.character_persona_scope_service = SimpleNamespace(
        list_characters=list_characters,
        search_characters=search_characters,
        get_character=AsyncMock(side_effect=lambda *a, **k: dict(records[41])),
    )
    async with open_styled_roleplay("mock", mock_app_instance, size=SIZE) as pilot:
        screen = pilot.app.screen
        await wait_until(
            pilot,
            lambda: len(visible_item_ids(screen)) == 100,
            what="the first server window",
        )
        item_list = screen.query_one(RoleplayItemList)
        opened_before = screen.state.selected_entity_id
        await pilot.press("ctrl+f", *"Remote 042")
        pressed = time.monotonic()
        await pilot.press("enter")
        assert time.monotonic() - pressed < 1.5  # dev's Enter holds it 2 s
        try:
            await wait_until(pilot, searching.is_set, what="the held server search")
            assert screen.focused is item_list
            # AC#1: handled while the search is held (space: Escape clears
            # the search since frame slice B2b, spec 4.5 rung 8).
            await pilot.press("space")
            await pilot.press("enter")  # AC#3: nothing to open yet
            await pilot.pause(2.4)
            assert screen.state.selected_entity_id == opened_before
            assert screen._window_state.landing_owed()
        finally:
            release.set()
        await wait_until(
            pilot,
            lambda: highlighted_item_id(screen) == "character:42",
            what="the first match under the cursor",
        )
        assert visible_item_ids(screen) == ("character:42",)
        await wait_until(
            pilot,
            lambda: screen.state.selected_entity_id == "42",
            what="the first match's card",
        )


@pytest.mark.parametrize("change", ["query", "sort"])
async def test_a_newer_list_drops_the_owed_landing(
    mock_app_instance, volume_348, monkeypatch, change
):
    """The landing belongs to the searched list: a newer query or a sort that
    replaces it before its rows arrive drops it, so nothing is moved or opened
    on the list that lands instead. Dev has no landing to drop; new here."""
    held = _HeldSearch()
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        monkeypatch.setattr(
            personas_screen_module, "get_character_page_for_ui", held.read
        )
        opened_before = screen.state.selected_entity_id
        try:
            await pilot.press("ctrl+f", *"Character 0042")
            await pilot.press("enter")
            await wait_until(pilot, held.reading.is_set, what="the held read")
            assert screen._window_state.landing_owed()
            await pilot.press("enter")
            if change == "query":
                screen.query_one(
                    "#personas-library-search", Input
                ).value = "Character 03"
            else:
                sorting = asyncio.create_task(screen._cycle_sort())
            await wait_until(
                pilot,
                lambda: not screen._window_state.landing_owed(),
                what="the landing dropped by the newer list",
            )
        finally:
            held.release.set()
        if change == "sort":
            await sorting
        await settle(pilot)
        await _pause_without_settling(pilot)
        assert highlighted_item_id(screen) != visible_item_ids(screen)[0]
        await pilot.press("enter")
        await _pause_without_settling(pilot)
        assert screen.state.selected_entity_id == opened_before


@pytest.mark.parametrize("move", ["down", "click"])
async def test_a_newer_cursor_move_cancels_the_owed_landing(
    mock_app_instance, volume_348, monkeypatch, move
):
    """A cursor key or a row click while the landing is owed is a newer move
    (TASK-33910.34's rule): the rows arrive and the cursor stays where the
    user put it."""
    held = _HeldSearch()
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        item_list = screen.query_one(RoleplayItemList)
        monkeypatch.setattr(
            personas_screen_module, "get_character_page_for_ui", held.read
        )
        try:
            await pilot.press("ctrl+f", *"Character 0042")
            await pilot.press("enter")
            await wait_until(pilot, held.reading.is_set, what="the held read")
            assert screen._window_state.landing_owed()
            await pilot.press("enter")
            if move == "down":
                await pilot.press("down")
            else:
                await select_roleplay_item(pilot, screen, index=3, via="click")
            assert not screen._window_state.landing_owed()
        finally:
            held.release.set()
        await settle(pilot)
        assert visible_item_ids(screen) == (
            f"character:{volume_348.get_character_card_by_name('Character 0042')['id']}",
        )
        assert highlighted_item_id(screen) is None
        assert item_list.window_state.intent is None


async def test_an_empty_or_failed_search_drops_the_owed_landing(mock_app_instance):
    """A search that fails (server unreachable) or comes back empty leaves no
    landing owed and opens nothing; Enter on the list is live again."""
    records = [{"id": n, "name": f"Remote {n:03d}"} for n in range(1, 151)]
    state = {"search": "fail"}
    release, searching = asyncio.Event(), asyncio.Event()

    async def list_characters(*, mode, limit, offset):
        return [dict(record) for record in records[offset : offset + limit]]

    async def search_characters(query, *, mode, limit):
        searching.set()
        await release.wait()
        if state["search"] == "fail":
            raise RuntimeError("server unreachable")
        return []

    mock_app_instance.runtime_backend = "server"
    mock_app_instance.active_server_id = "server-a"
    mock_app_instance.character_persona_scope_service = SimpleNamespace(
        list_characters=list_characters,
        search_characters=search_characters,
        get_character=AsyncMock(return_value=dict(records[0])),
    )
    async with open_styled_roleplay("mock", mock_app_instance, size=SIZE) as pilot:
        screen = pilot.app.screen
        await wait_until(
            pilot,
            lambda: len(visible_item_ids(screen)) == 100,
            what="the first server window",
        )
        opened_before = screen.state.selected_entity_id
        for outcome in ("fail", "empty"):
            state["search"] = outcome
            search = screen.query_one("#personas-library-search", Input)
            search.value = ""
            await settle(pilot)
            release.clear()
            searching.clear()
            try:
                await pilot.press("ctrl+f", *f"zz{outcome}", "enter", "enter")
                await wait_until(pilot, searching.is_set, what="the held search")
                assert screen.state.selected_entity_id == opened_before
                assert screen._window_state.landing_owed()
            finally:
                release.set()
            await wait_until(
                pilot,
                lambda: (
                    screen.state.search_query == f"zz{outcome}"
                    and not screen._window_state.landing_owed()
                    and visible_item_ids(screen) == ()
                ),
                what=f"the {outcome} search settled with no landing owed",
            )
            await pilot.press("enter")
            await _pause_without_settling(pilot)
            assert screen.state.selected_entity_id == opened_before


async def test_leaving_roleplay_drops_the_owed_landing(
    mock_app_instance, volume_348, monkeypatch
):
    """Leaving Roleplay (spec 4.11) drops the owed landing with the visit."""
    held = _HeldSearch()
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        monkeypatch.setattr(
            personas_screen_module, "get_character_page_for_ui", held.read
        )
        try:
            await pilot.press("ctrl+f", *"Character 0042")
            await pilot.press("enter")
            await wait_until(pilot, held.reading.is_set, what="the held read")
            assert screen._window_state.landing_owed()
            await pilot.press("enter")
            screen._end_visit()
            assert not screen._window_state.landing_owed()
        finally:
            held.release.set()
        await settle(pilot)


@pytest.mark.parametrize("read", ["ok", "fails"])
async def test_a_dictionary_search_takes_the_landing_when_its_render_ends(
    mock_app_instance, volume_348, monkeypatch, read
):
    """The other kinds paint outside the character windows: their search
    render takes the landing when it ends, and drops it when it raises."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        item_list = screen.query_one(RoleplayItemList)
        item_list.focus()
        await select_roleplay_item(pilot, screen, index=5, load=False)

        async def list_dictionaries(**kwargs):
            if read == "fails":
                raise RuntimeError("no dictionaries")
            return {"dictionaries": [{"id": 1, "name": "Book", "entries": []}]}

        mock_app_instance.chat_dictionary_scope_service = SimpleNamespace(
            list_dictionaries=list_dictionaries
        )
        monkeypatch.setattr(screen.state, "active_mode", "dictionaries")
        screen._window_state.owe_first(screen._list_fence())
        await screen._render_search_query(query="", mode="dictionaries")
        assert not screen._window_state.landing_owed()
        assert visible_item_ids(screen) == (("dictionary:1",) if read == "ok" else ())
        assert item_list.highlighted == (0 if read == "ok" else None)


def test_the_2_s_bound_and_its_fallback_are_gone():
    """AC#4: no wait cap and no wait helper are left on the screen module."""
    assert not hasattr(personas_screen_module, "_SEARCH_SUBMIT_WAIT_SECONDS")
    assert not hasattr(personas_screen_module, "_wait_at_most")


async def test_a_stale_debounce_timer_firing_does_not_hide_the_live_search_from_enter(
    mock_app_instance, volume_348, monkeypatch
):
    """A debounce timer stopped as it fires can still run its callback. On dev
    today (it shows under load) that callback cleared ``_search_debounce_timer``
    while it named the newer keystroke's live timer, so Enter in the search box
    took the search for done: it put the cursor on the previous results' first
    row, and the live timer's search then landed without a cursor (B2a's Enter
    test failed 2 runs in 6 under CPU load on this). Fixed here: a stale
    callback starts nothing and leaves the live timer alone, so Enter starts
    the live search and owes its landing."""
    target = volume_348.get_character_card_by_name("Character 0042")
    monkeypatch.setattr(
        personas_screen_module, "PERSONAS_SEARCH_DEBOUNCE_SECONDS", 60.0
    )
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        await pilot.press("ctrl+f", *"Character 004")
        stale = screen._search_debounce_timer
        assert stale is not None
        await pilot.press("2")
        live = screen._search_debounce_timer
        assert live is not None and live is not stale
        stale._callback()  # the stopped timer's callback, still delivered
        assert screen._search_debounce_timer is live
        await pilot.press("enter")
        await wait_until(
            pilot,
            lambda: highlighted_item_id(screen) == f"character:{target['id']}",
            what="the first match under the cursor",
        )
        assert visible_item_ids(screen) == (f"character:{target['id']}",)


async def test_a_newer_dictionary_query_drops_the_landing_owed_on_the_older_one(
    mock_app_instance, volume_348, monkeypatch
):
    """Real keys, Dictionaries mode, a held ``list_dictionaries``: Enter owes
    the landing on "Book"; a newer query "Book C" cancels that render (the
    group is exclusive) and lands its own list. The cancelled render never
    reaches ``read_failed``, so on this PR's first push the landing stayed
    owed for a list that can never land and Enter on the list opened nothing
    until an arrow key or a click. Dev has no inert Enter; new here, fixed
    here."""
    records = [
        {"id": n, "name": f"Book {letter}", "entry_count": 2, "enabled": True}
        for n, letter in enumerate("ABCDE", start=1)
    ]
    hold = asyncio.Event()
    calls: list[dict] = []

    async def list_dictionaries(**kwargs):
        calls.append(kwargs)
        if len(calls) == 2:  # Enter's search (call 1 is the mode switch)
            await hold.wait()
        return {"dictionaries": records}

    mock_app_instance.chat_dictionary_scope_service = SimpleNamespace(
        list_dictionaries=list_dictionaries
    )
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        item_list = screen.query_one(RoleplayItemList)
        assert await pilot.click("#personas-mode-dictionaries")
        await wait_until(
            pilot, lambda: len(visible_item_ids(screen)) == 5, what="dictionaries"
        )
        monkeypatch.setattr(
            personas_screen_module, "PERSONAS_SEARCH_DEBOUNCE_SECONDS", 60.0
        )
        try:
            await pilot.press("ctrl+f", *"Book")
            await pilot.press("enter")
            await wait_until(pilot, lambda: len(calls) == 2, what="the held search")
            assert screen._window_state.landing_owed()
            await pilot.press("enter")
            monkeypatch.setattr(
                personas_screen_module, "PERSONAS_SEARCH_DEBOUNCE_SECONDS", 0.2
            )
            await pilot.press("ctrl+f", *" C")  # no Enter: the debounce renders
            await wait_until(pilot, lambda: len(calls) == 3, what="the newer render")
        finally:
            hold.set()
        await wait_until(
            pilot,
            lambda: (
                [item_list.row(i).name for i in visible_item_ids(screen)] == ["Book C"]
            ),
            what="Book C listed",
        )
        await settle(pilot)
        assert not screen._window_state.landing_owed()
        selected: list[str] = []

        async def record(entity_id, entity_name, **kwargs):
            selected.append(entity_id)

        monkeypatch.setattr(screen, "_select_dictionary", record)
        item_list.focus()
        item_list.highlighted = 0
        await pilot.pause()
        await pilot.press("enter")
        await wait_until(pilot, lambda: selected == ["3"], what="the listed row opened")


async def test_a_source_change_during_a_dictionary_search_drops_the_landing(
    mock_app_instance, volume_348, monkeypatch
):
    """The same orphan for a source change: the landing is owed on the local
    "Book" list; the source flips to server before that render ends, so the
    list the landing belongs to can never land. New here (dev has no landing)."""
    records = [
        {"id": n, "name": f"Book {letter}", "entry_count": 2, "enabled": True}
        for n, letter in enumerate("ABC", start=1)
    ]
    hold = asyncio.Event()
    calls: list[dict] = []

    async def list_dictionaries(**kwargs):
        calls.append(kwargs)
        if len(calls) == 2:
            await hold.wait()
        return {"dictionaries": records}

    mock_app_instance.chat_dictionary_scope_service = SimpleNamespace(
        list_dictionaries=list_dictionaries
    )
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        assert await pilot.click("#personas-mode-dictionaries")
        await wait_until(
            pilot, lambda: len(visible_item_ids(screen)) == 3, what="dictionaries"
        )
        try:
            await pilot.press("ctrl+f", *"Book")
            await pilot.press("enter")
            await wait_until(pilot, lambda: len(calls) == 2, what="the held search")
            assert screen._window_state.landing_owed()
            await pilot.press("enter")
            mock_app_instance.runtime_backend = "server"
            mock_app_instance.active_server_id = "server-a"
            await screen.handle_runtime_backend_changed("server")
        finally:
            hold.set()
        await settle(pilot)
        await _pause_without_settling(pilot)
        assert not screen._window_state.landing_owed()


async def test_a_timer_callback_delivered_after_enter_stopped_it_starts_no_second_search(
    mock_app_instance, volume_348, monkeypatch
):
    """Enter stops the live timer and starts the search itself; that timer's
    callback can still be delivered. The query is unchanged, so a query check
    passes it and the same search read twice (the landing survived, the read
    ran again). Exists on dev today (Enter stops the timer there too) and is
    fixed here: a callback whose timer was superseded or stopped starts
    nothing."""
    target = volume_348.get_character_card_by_name("Character 0042")
    reads: list[int] = []
    gate, reading = threading.Event(), threading.Event()
    page = personas_screen_module.get_character_page_for_ui

    def counted(db, **kwargs):
        if "0042" in str(kwargs.get("search_term") or ""):
            reads.append(1)
            if not reading.is_set():
                reading.set()
                gate.wait(20)
        return page(db, **kwargs)

    monkeypatch.setattr(
        personas_screen_module, "PERSONAS_SEARCH_DEBOUNCE_SECONDS", 60.0
    )
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        monkeypatch.setattr(
            personas_screen_module, "get_character_page_for_ui", counted
        )
        try:
            await pilot.press("ctrl+f", *"Character 0042")
            live = screen._search_debounce_timer
            await pilot.press("enter")
            await wait_until(pilot, reading.is_set, what="the held read")
            live._callback()  # delivered after Enter stopped it
            await _pause_without_settling(pilot)
        finally:
            gate.set()
        await wait_until(
            pilot,
            lambda: highlighted_item_id(screen) == f"character:{target['id']}",
            what="the first match under the cursor",
        )
        await settle(pilot)
        assert len(reads) == 1


async def test_enter_with_no_new_query_waits_for_a_sort_reload_in_flight(
    mock_app_instance, volume_348, monkeypatch
):
    """Enter pressed with no query change while a sort reload is still reading:
    no timer and no search render is pending, but the loaded rows are the old
    sort's, so the landing is owed to the sort's rows (not put on rows the
    reload is about to replace). New with this PR (dev has no landing)."""
    gate, reading = threading.Event(), threading.Event()
    page = personas_screen_module.get_character_page_for_ui

    def held(db, **kwargs):
        if not reading.is_set():
            reading.set()
            gate.wait(20)
        return page(db, **kwargs)

    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        item_list = screen.query_one(RoleplayItemList)
        item_list.highlighted = 5
        await pilot.pause()
        monkeypatch.setattr(personas_screen_module, "get_character_page_for_ui", held)
        sorting = asyncio.create_task(screen._cycle_sort())
        try:
            await wait_until(pilot, reading.is_set, what="the sort's held read")
            await pilot.press("ctrl+f")
            await pilot.press("enter")
            await _pause_without_settling(pilot)
            assert screen._search_debounce_timer is None
            assert screen._window_state.landing_owed()
            assert item_list.highlighted == 5  # not moved onto the stale rows
        finally:
            gate.set()
        await sorting
        await settle(pilot)
        assert not screen._window_state.landing_owed()
        assert highlighted_item_id(screen) == visible_item_ids(screen)[0]


# ---- Empty, no match, loading and failure (frame slice B2b, spec 1.5.4; TASK-33788) ----


async def _search_settled(pilot, screen, query: str, *, workers: bool = True) -> None:
    """Type ``query`` into the search box and wait until its rows are in.

    ``workers=False`` skips ``settle``, which waits for every screen worker
    (a held ``Also in:`` count would hold it to its timeout).
    """
    screen.query_one("#personas-library-search", Input).value = query
    await wait_until(
        pilot,
        lambda: (
            screen.state.search_query == query
            and not screen._search_rows_pending(screen._list_fence())
            and screen._search_debounce_timer is None
        ),
        what=f"the {query!r} search",
    )
    if workers:
        await settle(pilot)


async def test_a_no_match_search_says_nothing_matches(mock_app_instance, volume_348):
    """TASK-33788 AC#1 in every kind: what found nothing, the kind's total and
    the way out. On dev each kind said "No <kind> yet - use New or Import to
    add one." over a library that held items."""
    _seed_every_kind(mock_app_instance, volume_348)
    expected = {
        "characters": ("characters", 349),
        "personas": ("personas", 1),
        "lore": ("lore books", 1),
        "dictionaries": ("chat dictionaries", 1),
    }
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        for mode in _KINDS:
            await _show_kind(pilot, screen, mode)
            await _search_settled(pilot, screen, "zzqx")
            noun, total = expected[mode]
            state = list_state(screen)
            assert (mode, state.state, visible_item_ids(screen)) == (
                mode,
                "no_match",
                (),
            )
            assert state.text == (
                f'No {noun} match "zzqx".\n{total} in total · esc clears the search'
            ), mode


async def test_a_no_match_tag_filter_in_characters_says_so(
    mock_app_instance, volume_348
):
    """TASK-33788 AC#5: a tag plus a query that match nothing name both."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        await screen._apply_tag_filter("fantasy")
        await settle(pilot)
        await _search_settled(pilot, screen, "zzqx")
        pane = screen.query_one("#personas-library-pane")
        assert str(pane.border_title) == "Characters 0 of 349 · tag fantasy"
        assert list_state(screen).text == (
            'No characters match "zzqx" with the tag "fantasy".\n'
            "349 in total · esc clears the search and tag"
        )


async def test_no_x_yet_appears_only_when_the_kind_is_empty(
    mock_app_instance, volume_348
):
    """TASK-33788 AC#2: "No X yet" for a kind that holds nothing (Lore books
    here: the database has none), never over a search of a kind that holds
    items; the dictionary noun is the canonical one (OQ7)."""
    mock_app_instance.chat_dictionary_scope_service = _dictionary_service()
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        await _search_settled(pilot, screen, "zzqx")
        assert list_state(screen).state == "no_match"
        assert "yet" not in list_state(screen).text
        for mode, noun in (
            ("lore", "lore books"),
            ("dictionaries", "chat dictionaries"),
        ):
            await screen._apply_mode(mode)
            await wait_until(
                pilot,
                lambda: list_state(screen).state == "empty",
                what=f"the empty {mode} list",
            )
            assert list_state(screen).text == (
                f"No {noun} yet - use New or Import to add one."
            )


async def test_the_centre_never_says_pick_a_character_while_the_search_shows_nothing(
    mock_app_instance, volume_348
):
    """TASK-33788 AC#4 (spec 1.5.4): with nothing open, a search that lists
    nothing leaves the centre on the kind's line, without "pick one on the
    left" and without the truly-empty New/Import copy; the rows coming back
    bring "Pick a character" back. On dev the centre kept "Pick a character
    from the list to see it here." over the empty list."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        await screen._apply_mode("lore")
        await settle(pilot)
        await _show_kind(pilot, screen, "characters")
        centre = screen.query_one("#personas-characters-empty", Static)
        assert screen.state.selected_entity_id is None and centre.display
        assert str(centre.render()) == "Pick a character from the list to see it here."
        await _search_settled(pilot, screen, "zzqx")
        assert visible_item_ids(screen) == () and centre.display
        assert str(centre.render()) == "Characters — who the AI plays."
        await _search_settled(pilot, screen, "Character 00")
        assert str(centre.render()) == "Pick a character from the list to see it here."


async def test_no_match_keystrokes_mount_nothing(mock_app_instance, volume_348, work):
    """The no-match message is composed once and updated in place (PERF-22):
    three more keystrokes that keep the list empty mount nothing, though each
    echoes a new query."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        await _search_settled(pilot, screen, "zzq")
        assert list_state(screen).state == "no_match"
        work.armed = True
        for query in ("zzqx", "zzqxy", "zzqxyz"):
            await _search_settled(pilot, screen, query)
            assert no_match_lines(screen)[0] == f'No characters match "{query}".'
        work.armed = False
        assert (work.mounts, work.recomposes) == (0, 0)


async def test_escape_in_the_list_clears_the_search_then_the_marks(
    mock_app_instance, volume_348
):
    """Spec 4.5 rung 8 (owner decision D4, ahead of B3): Escape in the list
    clears an active search or tag first, keeping the marks; the next Escape
    clears the marks (rung 9). On dev Escape in the list cleared only marks,
    so the no-match line's "esc clears the search" would have been false."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(220, 55), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        pane = screen.query_one("#personas-library-pane")
        item_list = screen.query_one(RoleplayItemList)
        await _mark_rows(pilot, screen, visible_item_ids(screen)[1:3])
        await _search_settled(pilot, screen, "Character")
        assert "Clear" in _bar(screen) and "Clear esc" not in _bar(screen)
        item_list.focus()
        intent = screen._import_intent
        await pilot.press("escape")
        await wait_until(
            pilot,
            lambda: str(pane.border_title) == "Characters 349",
            what="the search cleared",
        )
        await settle(pilot)  # the marks bar repaints after the title
        assert screen.query_one("#personas-library-search", Input).value == ""
        assert screen.state.search_query == "" and len(screen._marked_rows) == 2
        assert screen.focused is item_list
        assert "Clear esc" in _bar(screen)
        # The user's clear is a newer intent than an import in flight, like a
        # typed search (B2b Task 5's ruling): the import then toasts.
        assert screen._import_intent > intent
        await screen._apply_tag_filter("noir")
        await settle(pilot)
        item_list.focus()
        assert "Clear" in _bar(screen) and "Clear esc" not in _bar(screen)
        intent = screen._import_intent
        await pilot.press("escape")
        await wait_until(
            pilot,
            lambda: (
                screen.state.tag_filter is None
                and str(pane.border_title) == "Characters 349"
            ),
            what="the tag cleared",
        )
        await settle(pilot)  # the marks bar repaints after the title
        assert len(screen._marked_rows) == 2
        assert screen._import_intent > intent
        assert "Clear esc" in _bar(screen)
        await pilot.press("escape")
        await settle(pilot)
        assert screen._marked_rows == ()


async def test_escape_in_the_search_box_clears_a_search_that_matches_nothing(
    mock_app_instance, volume_348
):
    """Owner decision D9 (2026-10-29): while the no-match message shows,
    Escape in the search box clears the search (rung 8 runs before the focus
    move), so the message's "esc clears the search" holds where it is read.
    On dev the first Escape in the box moved focus to the list and clearing
    took a second press; B2b changes that only while nothing matches."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        pane = screen.query_one("#personas-library-pane")
        search = screen.query_one("#personas-library-search", Input)
        search.focus()
        await _search_settled(pilot, screen, "zzqx")
        assert list_state(screen).state == "no_match"
        assert screen.focused is search
        intent = screen._import_intent
        await pilot.press("escape")
        await wait_until(
            pilot,
            lambda: str(pane.border_title) == "Characters 349",
            what="the search cleared",
        )
        assert search.value == "" and screen.state.search_query == ""
        assert no_match_lines(screen) == () and visible_item_ids(screen)
        assert screen.focused is search
        assert screen._import_intent > intent  # a user's clear: newer intent


async def test_escape_in_the_search_box_with_matches_moves_focus_to_the_list(
    mock_app_instance, volume_348
):
    """D9's control: while rows are listed, Escape in the search box moves
    focus to the list and keeps the search, as on dev."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        search = screen.query_one("#personas-library-search", Input)
        item_list = screen.query_one(RoleplayItemList)
        search.focus()
        await _search_settled(pilot, screen, "Character 00")
        assert no_match_lines(screen) == () and visible_item_ids(screen)
        await pilot.press("escape")
        await wait_until(
            pilot, lambda: screen.focused is item_list, what="focus on the list"
        )
        assert search.value == "Character 00"
        assert screen.state.search_query == "Character 00"


async def test_escape_on_retry_clears_a_search_whose_read_failed(
    mock_app_instance, volume_348, monkeypatch
):
    """Final review F1: in Lore, a search whose read fails shows the recovery
    row; Tab reaches Retry, and Escape there clears the search, as the hint
    "esc clears the search" says. Retry is new with B2b, so on the branch
    before this fix Escape on it did nothing (the rung acted only with focus
    on the list, the marks bar or the no-match block); dev has no Retry."""
    fail = {"on": True}
    _failing_read("lore", mock_app_instance, volume_348, monkeypatch, fail)
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        retry = screen.query_one("#personas-library-retry", Button)
        search = screen.query_one("#personas-library-search", Input)
        assert await pilot.click("#personas-mode-lore")
        await wait_until(pilot, lambda: retry.display, what="the Retry button")
        await _search_settled(pilot, screen, "x")
        assert list_state(screen).state == "recovery" and retry.display
        retry.focus()
        await pilot.pause()
        assert screen.focused is retry
        intent = screen._import_intent
        await pilot.press("escape")
        await wait_until(
            pilot, lambda: screen.state.search_query == "", what="the search cleared"
        )
        assert search.value == ""
        assert screen._import_intent > intent  # a user's clear: newer intent
        await settle(pilot)
        assert list_state(screen).state == "recovery"  # the read still fails


async def test_a_second_escape_during_a_slow_clear_fires_the_box_rung_once(
    mock_app_instance, volume_348, monkeypatch
):
    """Deferred minor T9a: the box rung (owner decision D9) read only
    ``no_match_showing()``, which stays stale until the cleared read lands,
    so a second Escape during a slow clear ran the rung again: a redundant
    reload and a second intent bump. New with B2b (dev has no D9 rung). Now
    the rung also needs a search or tag in the state, which the first clear
    emptied, so the second Escape moves focus to the list as on dev."""
    page = personas_screen_module.get_character_page_for_ui
    reading, release = threading.Event(), threading.Event()
    armed = {"on": False}

    def window(db, **kwargs):
        if armed["on"] and not kwargs.get("search_term"):
            armed["on"] = False
            reading.set()
            release.wait(timeout=30)
        return page(db, **kwargs)

    monkeypatch.setattr(personas_screen_module, "get_character_page_for_ui", window)
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        search = screen.query_one("#personas-library-search", Input)
        item_list = screen.query_one(RoleplayItemList)
        clears: list[int] = []
        clear = screen._clear_search_and_tag

        def counted_clear() -> None:
            clears.append(1)
            clear()

        monkeypatch.setattr(screen, "_clear_search_and_tag", counted_clear)
        search.focus()
        await _search_settled(pilot, screen, "zzqx")
        assert list_state(screen).state == "no_match"
        intent = screen._import_intent
        armed["on"] = True
        try:
            await pilot.press("escape")
            await _poll(reading.is_set, "the held cleared read")
            # The no-match block still shows: the cleared read has not landed.
            assert screen.query_one(PersonasLibraryPane).no_match_showing()
            assert screen.state.search_query == ""
            await pilot.press("escape")
            await _poll(lambda: screen.focused is item_list, "focus on the list", 5.0)
        finally:
            release.set()
        await wait_until(
            pilot, lambda: bool(visible_item_ids(screen)), what="the cleared rows"
        )
        await settle(pilot)
        assert clears == [1]
        assert screen._import_intent == intent + 1


async def _poll(predicate, what: str, timeout: float = 15.0) -> None:
    """Wait on the event loop alone: ``pilot.pause`` waits for every message
    pump, and a kind switch's handler is still awaiting its read."""
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError(f"timed out after {timeout}s waiting for {what}")
        await asyncio.sleep(0.02)


async def test_loading_shows_only_after_250_ms_and_never_the_previous_kinds_rows(
    mock_app_instance, volume_348, monkeypatch
):
    """Spec 1.5.4 "Loading" (owner decision D5): a kind switch blanks the old
    kind's rows at once and paints "Loading lore books…" only from a 250 ms
    timer armed while it was still hidden. On dev the Characters rows and
    title stayed up until the lore read landed. The switch is the ``l`` key;
    a mode chip's click painted nothing until the read ended on dev, which
    TASK-33910.41 fixes (the chip and ``Also in:`` tests below)."""
    from tldw_chatbook.Character_Chat.world_book_manager import WorldBookManager

    WorldBookManager(volume_348).create_world_book("Kepler Atlas")
    reading, release = threading.Event(), threading.Event()
    real_read = PersonasScreen._list_world_books_with_counts

    def held_read(manager):
        reading.set()
        release.wait(timeout=30)
        return real_read(manager)

    monkeypatch.setattr(
        PersonasScreen, "_list_world_books_with_counts", staticmethod(held_read)
    )
    armed: list[tuple[float, bool, tuple[str, ...]]] = []
    set_timer = PersonasLibraryPane.set_timer

    def spied_set_timer(self, delay, callback=None, **kwargs):
        loading = self.query_one("#personas-library-loading")
        armed.append((delay, loading.display, self.item_list.loaded_ids()))
        return set_timer(self, delay, callback, **kwargs)

    monkeypatch.setattr(PersonasLibraryPane, "set_timer", spied_set_timer)
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        pane = screen.query_one("#personas-library-pane")
        screen.query_one(RoleplayItemList).focus()
        await settle(pilot)
        # The key's handler awaits the switch, so the press ends with the read.
        press = asyncio.create_task(pilot.press("l"))
        try:
            await _poll(reading.is_set, "the lore read")
            assert visible_item_ids(screen) == ()
            assert str(pane.border_title) == "Lore books (…)"
            await _poll(
                lambda: "Loading lore books…" in "\n".join(painted_rows(screen)),
                "the painted loading line",
            )
            assert list_state(screen).state == "loading"
            assert armed == [(0.25, False, ())]
            assert "Character 0" not in "\n".join(painted_rows(screen))
        finally:
            release.set()
            await press
        await wait_until(
            pilot, lambda: bool(visible_item_ids(screen)), what="the lore rows"
        )
        await settle(pilot)
        assert [item.name for item in list_state(screen).items] == ["Kepler Atlas"]
        assert list_state(screen).state == "rows"


# ---- A kind switch: one read, one paint, and the screen's pump stays free ----
# (TASK-33910.39, TASK-33910.41)


async def _switch_kind(pilot, screen, mode: str, *, route: str) -> None:
    """Switch to ``mode`` as a user does: its key, its chip, or ``Also in:``."""
    if route == "key":
        await pilot.press(mode[0])
    elif route == "chip":
        assert await pilot.click(f"#personas-mode-{mode}")
    else:
        kind = frame_state.KIND_FOR_MODE[mode]
        assert await pilot.click(f"#personas-library-also-in-{kind}")


async def _bounded(awaitable, what: str, timeout: float = 3.0):
    """Await what a free screen pump answers at once; name what held it."""
    try:
        return await asyncio.wait_for(awaitable, timeout)
    except TimeoutError:
        raise AssertionError(
            f"{what} waited {timeout}s: the screen's message pump is held"
        ) from None


def _hold_the_characters_read(monkeypatch) -> tuple[threading.Event, threading.Event]:
    """Hold every characters window read in its thread until the gate opens."""
    gate, reading = threading.Event(), threading.Event()
    page = personas_screen_module.get_character_page_for_ui

    def held(db, **kwargs):
        reading.set()
        gate.wait(30)
        return page(db, **kwargs)

    monkeypatch.setattr(personas_screen_module, "get_character_page_for_ui", held)
    return gate, reading


def _hold_the_lore_read(monkeypatch) -> tuple[threading.Event, threading.Event]:
    """Hold every lore list read in its thread until the gate opens."""
    gate, reading = threading.Event(), threading.Event()
    real_read = PersonasScreen._list_world_books_with_counts

    def held(manager):
        reading.set()
        gate.wait(30)
        return real_read(manager)

    monkeypatch.setattr(
        PersonasScreen, "_list_world_books_with_counts", staticmethod(held)
    )
    return gate, reading


@pytest.mark.parametrize(
    ("route", "box"),
    [
        ("key", "empty"),
        ("key", "searched"),
        ("chip", "empty"),
        ("chip", "searched"),
        ("also_in", "searched"),
    ],
    ids=["key-empty", "key-searched", "chip-empty", "chip-searched", "also-in"],
)
async def test_a_kind_switch_reads_and_paints_the_new_kinds_list_once(
    mock_app_instance, volume_348, work, route, box
):
    """TASK-33910.39: a switch into Characters reads one window and paints
    its rows once, with the search box empty or holding the old kind's
    search. On dev a switch from a searched box read and painted the new
    kind twice: ``_apply_mode`` cleared the box without preventing
    ``Input.Changed``, whose handler armed the debounce and read the new
    kind again (a switch from an empty box read once on dev); fixed here.
    The one blanking ``set_options([])`` (spec 1.5.4 "Loading") is counted
    apart from the paint. ``Also in:`` carries the query, so the box is not
    cleared: one read on dev too."""
    _also_in_world(mock_app_instance, volume_348, lore=("Kepler Atlas",))
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        await _show_kind(pilot, screen, "lore")
        if route == "also_in":
            # No lore book matches, so the characters count is offered.
            await _search_settled(pilot, screen, "Character 01")
            await wait_until(
                pilot,
                lambda: any(t.startswith("Characters") for t in also_in_targets(screen)),
                what="the characters target",
            )
            expected_rows, expected_query = 100, "Character 01"
        elif box == "searched":
            await _search_settled(pilot, screen, "kepler")
            assert len(visible_item_ids(screen)) == 1
            expected_rows, expected_query = 200, ""
        else:
            expected_rows, expected_query = 200, ""
        work.armed = True
        await _switch_kind(pilot, screen, "characters", route=route)
        await wait_until(
            pilot,
            lambda: (
                screen.state.active_mode == "characters"
                and len(visible_item_ids(screen)) == expected_rows
            ),
            what="the characters rows",
        )
        await settle(pilot)
        # A second, debounced read would start after the debounce.
        await pilot.pause(personas_screen_module.PERSONAS_SEARCH_DEBOUNCE_SECONDS + 0.1)
        await settle(pilot)
        work.armed = False
        search = screen.query_one("#personas-library-search", Input)
        assert (screen.state.search_query, search.value) == (expected_query,) * 2
        assert len(work.windows) == 1, f"reads: {work.windows}"
        assert (work.paints, work.set_options_sizes) == (1, [0, expected_rows])


@pytest.mark.parametrize(
    ("route", "held"),
    [("chip", "characters"), ("chip", "lore"), ("also_in", "characters")],
    ids=["chip-characters", "chip-lore", "also-in-characters"],
)
async def test_a_chip_or_also_in_switch_leaves_the_screen_pump_free_during_the_read(
    mock_app_instance, volume_348, monkeypatch, route, held
):
    """TASK-33910.41: a mode chip's click and an ``Also in:`` switch start
    the new kind's read in its worker and return. While the read is held in
    its thread, the screen's pump answers a callback, Ctrl+F is handled (the
    search box takes focus), and "Loading <kind>…" paints from the 250 ms
    timer (spec 1.5.4, owner decision D5). On dev both handlers awaited the
    read on the screen's own pump, so nothing painted and no key was handled
    until the read ended (B2b's probe P9-1); fixed here. The ``c/p/d/l`` keys
    run through the App, so they painted on dev while holding the App's own
    pump, which the same fix ends."""
    _also_in_world(mock_app_instance, volume_348, lore=("Kepler Atlas",))
    target = "characters" if held == "characters" else "lore"
    kind = frame_state.KIND_FOR_MODE[target]
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        app = pilot.app
        screen = app.screen
        search = screen.query_one("#personas-library-search", Input)
        if held == "characters":
            await _show_kind(pilot, screen, "lore")
        if route == "also_in":
            await _search_settled(pilot, screen, "Character 01")
            await wait_until(
                pilot,
                lambda: any(t.startswith("Characters") for t in also_in_targets(screen)),
                what="the characters target",
            )
        hold = _hold_the_characters_read if held == "characters" else _hold_the_lore_read
        gate, reading = hold(monkeypatch)
        click = asyncio.create_task(_switch_kind(pilot, screen, target, route=route))
        try:
            await _poll(reading.is_set, f"the held {kind} read")
            assert visible_item_ids(screen) == ()
            answered = asyncio.Event()
            assert screen.call_later(answered.set)
            await _bounded(answered.wait(), "a callback posted to the screen")
            await _bounded(pilot.press("ctrl+f"), "Ctrl+F")
            assert app.focused is search
            loading = frame_state.loading_text(kind)
            await _poll(
                lambda: loading in "\n".join(painted_rows(screen)),
                "the painted loading line",
            )
            assert list_state(screen).state == "loading"
        finally:
            gate.set()
            await click
        await wait_until(
            pilot, lambda: bool(visible_item_ids(screen)), what=f"the {kind} rows"
        )
        await settle(pilot)
        assert screen.state.active_mode == target
        assert list_state(screen).state == "rows"
        assert all(i.startswith(f"{kind}:") for i in visible_item_ids(screen))
        if route == "also_in":
            assert screen.state.search_query == "Character 01"
            assert len(visible_item_ids(screen)) == 100
            assert highlighted_item_id(screen) == visible_item_ids(screen)[0]


@pytest.mark.parametrize("second", ["lore", "personas"])
async def test_a_second_switch_during_a_held_read_runs_at_once_and_the_older_read_lands_nowhere(
    mock_app_instance, volume_348, monkeypatch, second
):
    """TASK-33910.41: with the Characters read held in its thread, a click on
    another chip runs now (on dev it waited in the screen's queue behind the
    held handler; fixed here), and the older read lands nowhere. A Lore
    switch reads through the same exclusive search worker, which stops the
    characters window worker at once; a Personas switch reads through its
    own worker, so the characters window arrives late and the list fence
    drops it (spec 1.5.6 "Window fence", as on dev). Either way the new
    kind's rows and title stay, and the screen's character rows are what
    they were before the switch."""
    _also_in_world(mock_app_instance, volume_348, lore=("Kepler Atlas",))
    mock_app_instance.character_persona_scope_service, _calls = _persona_service(
        _personas(1)
    )
    mock_app_instance.chat_dictionary_scope_service = _dictionary_service(
        ("Plain Rules", 3)
    )
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        pane = screen.query_one("#personas-library-pane")
        await _show_kind(pilot, screen, second)
        rows = [item.name for item in list_state(screen).items]
        title = str(pane.border_title)
        assert (rows, title) == (
            (["Kepler Atlas"], "Lore books 1 · 1 on")
            if second == "lore"
            else (["Default Narrator"], "Personas 1")
        )
        await _show_kind(pilot, screen, "dictionaries")
        kept = (list(screen._characters), screen._character_total)
        assert kept[1] == 349
        gate, reading = _hold_the_characters_read(monkeypatch)
        first = asyncio.create_task(pilot.click("#personas-mode-characters"))
        try:
            await _poll(reading.is_set, "the held characters read")
            assert _window_workers(pilot.app)
            await _bounded(pilot.click(f"#personas-mode-{second}"), "the second click")
            assert screen.state.active_mode == second
            if second == "lore":
                # Stopped with the search worker it ran under.
                assert not _window_workers(pilot.app)
            await _poll(
                lambda: [item.name for item in list_state(screen).items] == rows,
                f"the {second} rows while the characters read is held",
            )
        finally:
            gate.set()
            await first
        await settle(pilot)
        assert not _window_workers(pilot.app)
        assert screen.state.active_mode == second
        assert [item.name for item in list_state(screen).items] == rows
        assert str(pane.border_title) == title
        assert (list(screen._characters), screen._character_total) == kept
        assert "Character 0" not in "\n".join(painted_rows(screen))


async def test_a_failed_character_read_shows_the_recovery_row_and_retry_reloads(
    mock_app_instance, volume_348, monkeypatch
):
    """Spec 1.5.4 "Failure" (owner decision D5): a character read that fails
    shows the recovery row with Retry, and Retry reads the list again. On dev
    the list said "No characters yet - use New or Import to add one." under
    "Characters (?)", with no way back but a kind switch."""
    page = personas_screen_module.get_character_page_for_ui
    fail = {"on": False}

    def window(db, **kwargs):
        if fail["on"]:
            raise RuntimeError("disk I/O error")
        return page(db, **kwargs)

    monkeypatch.setattr(personas_screen_module, "get_character_page_for_ui", window)
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        pane = screen.query_one("#personas-library-pane")
        fail["on"] = True
        await screen._reload_character_page()
        await settle(pilot)
        assert (list_state(screen).state, list_state(screen).text) == (
            "recovery",
            "Characters could not be loaded.",
        )
        retry = screen.query_one("#personas-library-retry", Button)
        assert str(pane.border_title) == "Characters (?)" and retry.display
        purpose = screen.query_one("#personas-purpose", Static)
        # TASK-39101: the header claims no count over the failure, then
        # recovers the library's count with the list.
        assert str(purpose.renderable) == "Characters — who the AI plays · (?)"
        fail["on"] = False
        assert await pilot.click("#personas-library-retry")
        await wait_until(
            pilot,
            lambda: len(visible_item_ids(screen)) == 200,
            what="the reloaded rows",
        )
        await settle(pilot)
        assert list_state(screen).state == "rows" and not retry.display
        assert str(pane.border_title) == "Characters 349"
        assert str(purpose.renderable) == "Characters — who the AI plays · 349"


def _failing_read(mode: str, mock_app_instance, db, monkeypatch, fail: dict) -> str:
    """Make ``mode``'s list read raise while ``fail["on"]``; returns its one name."""
    if mode == "lore":
        from tldw_chatbook.Character_Chat.world_book_manager import WorldBookManager

        WorldBookManager(db).create_world_book("Kepler Atlas")
        real = PersonasScreen._list_world_books_with_counts

        def books(manager):
            if fail["on"]:
                raise RuntimeError("disk I/O error")
            return real(manager)

        monkeypatch.setattr(
            PersonasScreen, "_list_world_books_with_counts", staticmethod(books)
        )
        return "Kepler Atlas"
    if mode == "dictionaries":
        service = _dictionary_service(("Kepler slang", 2))
        listed = service.list_dictionaries

        async def dictionaries(**kwargs):
            if fail["on"]:
                raise RuntimeError("disk I/O error")
            return await listed(**kwargs)

        service.list_dictionaries = dictionaries
        mock_app_instance.chat_dictionary_scope_service = service
        return "Kepler slang"
    record = {
        "id": "p-kepler",
        "name": "Kepler Pilot",
        "system_prompt": "Fly the route.",
        "created_at": "2026-10-01T00:00:00",
    }
    service, _calls = _persona_service([record])
    listed = service.list_persona_profiles

    async def profiles(**kwargs):
        if fail["on"]:
            raise RuntimeError("disk I/O error")
        return await listed(**kwargs)

    service.list_persona_profiles = profiles
    mock_app_instance.character_persona_scope_service = service
    return "Kepler Pilot"


@pytest.mark.parametrize("mode", ["lore", "dictionaries", "personas"])
async def test_retry_reloads_a_failed_list_in_every_kind(
    mock_app_instance, volume_348, monkeypatch, mode
):
    """Owner decision D5: a failed read shows the recovery row with Retry in
    every kind, not only Characters, and Retry reads that kind's list again.
    Dev had no Retry in any kind: its copy said to switch modes and back."""
    fail = {"on": True}
    name = _failing_read(mode, mock_app_instance, volume_348, monkeypatch, fail)
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        retry = screen.query_one("#personas-library-retry", Button)
        assert await pilot.click(f"#personas-mode-{mode}")
        await wait_until(pilot, lambda: retry.display, what="the Retry button")
        assert list_state(screen).state == "recovery"
        if mode == "personas":
            # The persona recovery row is dev's service-error copy.
            assert screen.query("#personas-service-error")
        fail["on"] = False
        assert await pilot.click("#personas-library-retry")
        await wait_until(
            pilot,
            lambda: [item.name for item in list_state(screen).items] == [name],
            what=f"the reloaded {mode} list",
        )
        await settle(pilot)
        assert list_state(screen).state == "rows" and not retry.display
        assert not screen.query("#personas-service-error")


async def test_a_server_retry_that_fails_again_keeps_focus_on_retry(
    mock_app_instance,
):
    """Deferred minor T9b: a server reload blanks the list first, and the
    blank hid Retry under the focus, handing it to the list; when the read
    failed again Retry came back unfocused, so a second Enter did nothing.
    New with B2b (dev has no Retry). The blank now remembers that Retry held
    the focus and a failed read gives it back; rows take it to the list."""
    mock_app_instance.runtime_backend = "server"
    mock_app_instance.active_server_id = "server-a"
    mock_app_instance.character_persona_scope_service = SimpleNamespace(
        list_characters=AsyncMock(side_effect=RuntimeError("server unreachable")),
        search_characters=AsyncMock(return_value=[]),
        get_character=AsyncMock(return_value={}),
    )
    async with open_styled_roleplay("mock", mock_app_instance, size=SIZE) as pilot:
        screen = pilot.app.screen
        retry = screen.query_one("#personas-library-retry", Button)
        await wait_until(pilot, lambda: retry.display, what="the Retry button")
        await settle(pilot)
        assert screen.state.runtime_source == "server"
        assert list_state(screen).state == "recovery"
        retry.focus()
        await pilot.pause()
        assert screen.focused is retry
        await pilot.press("enter")
        await settle(pilot)
        assert list_state(screen).state == "recovery" and retry.display
        assert screen.focused is retry
        # A read that succeeds hands the focus to the list, as before.
        records = [{"id": n, "name": f"Remote {n:03d}"} for n in range(1, 4)]
        service = mock_app_instance.character_persona_scope_service
        service.list_characters = AsyncMock(return_value=records)
        # A Button ignores a second press for 0.2 s after one.
        await wait_until(
            pilot, lambda: not retry.has_class("-active"), what="Retry ready again"
        )
        await pilot.press("enter")
        await wait_until(
            pilot, lambda: len(visible_item_ids(screen)) == 3, what="the server rows"
        )
        await settle(pilot)
        assert not retry.display
        assert screen.focused is screen.query_one(RoleplayItemList)


async def test_a_failed_server_retry_leaves_focus_the_user_moved_to_the_search_box(
    mock_app_instance,
):
    """Final fix wave residual: T9b's fix gave Retry the focus back whenever
    the blank had taken it, so a user who moved to the search box during a
    slow reload lost that focus when the read failed again. New with the fix
    wave (dev has no Retry; the pre-wave branch left focus on the list).
    Retry takes the focus back only while it is still where the blank left
    it, on the list, or nowhere."""
    mock_app_instance.runtime_backend = "server"
    mock_app_instance.active_server_id = "server-a"
    held = {"on": False}
    started = asyncio.Event()
    release = asyncio.Event()

    async def list_characters(**_kwargs):
        if held["on"]:
            started.set()
            await release.wait()
        raise RuntimeError("server unreachable")

    mock_app_instance.character_persona_scope_service = SimpleNamespace(
        list_characters=list_characters,
        search_characters=AsyncMock(return_value=[]),
        get_character=AsyncMock(return_value={}),
    )
    async with open_styled_roleplay("mock", mock_app_instance, size=SIZE) as pilot:
        screen = pilot.app.screen
        retry = screen.query_one("#personas-library-retry", Button)
        await wait_until(pilot, lambda: retry.display, what="the Retry button")
        await settle(pilot)
        assert list_state(screen).state == "recovery"
        retry.focus()
        await pilot.pause()
        assert screen.focused is retry
        held["on"] = True
        # Retry's handler awaits the read, so the press ends with it (as the
        # kind-key tests do); the held window is polled on the loop alone.
        press = asyncio.create_task(pilot.press("enter"))
        item_list = screen.query_one(RoleplayItemList)
        search = screen.query_one("#personas-library-search", Input)
        try:
            await _poll(
                lambda: started.is_set() and screen.focused is item_list,
                "the blank to take the focus while the read is held",
            )
            # The user moves on during the slow reload.
            search.focus()
            await _poll(lambda: screen.focused is search, "focus in the search box")
        finally:
            release.set()
            await press
        await wait_until(pilot, lambda: retry.display, what="Retry back")
        await settle(pilot)
        assert list_state(screen).state == "recovery"
        assert screen.focused is search


# ---- A failed list read reads as a failure (TASK-38228, TASK-33910.46) ----

#: The centre's copy over a failed Characters read, painted (markup off).
_CENTRE_LOAD_FAILED = (
    "Characters could not be loaded — use Retry to read the list again."
)
_CENTRE_EMPTY_LIBRARY = "No characters yet — use New or Import to add one."


def _fault_character_table(db, *, on: bool) -> None:
    """Rename ``character_cards`` away (``on``) or back, through ``db`` itself.

    Every read of the table, from any thread's connection, then fails inside
    SQLite ("no such table: character_cards"): a real database fault, not a
    patched seam. The volume DB is a per-test copy, so nothing else sees it.
    """
    old, new = (
        ("character_cards", "character_cards_faulted")
        if on
        else ("character_cards_faulted", "character_cards")
    )
    connection = db.get_connection()
    connection.execute(f"ALTER TABLE {old} RENAME TO {new}")
    connection.commit()


async def test_a_database_fault_shows_the_recovery_row_and_the_centre_says_so_until_retry(
    mock_app_instance, volume_348
):
    """TASK-38228 AC#2 and TASK-33910.46 on a real ChaChaNotes whose character
    table is gone. On dev the window-read wrappers answered ``[]`` and ``0``,
    so the list said "No characters yet - use New or Import to add one."
    under "Characters 0" with Retry hidden, and the centre said "No
    characters yet"; this PR fixes both. Retry, once the table is back,
    reads the list again and the centre asks for a pick."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        pane = screen.query_one("#personas-library-pane")
        retry = screen.query_one("#personas-library-retry", Button)
        centre = screen.query_one("#personas-characters-empty", Static)
        await screen._apply_mode("lore")
        await settle(pilot)
        _fault_character_table(volume_348, on=True)
        try:
            await screen._apply_mode("characters")
            await settle(pilot)
            assert (list_state(screen).state, list_state(screen).text) == (
                "recovery",
                "Characters could not be loaded.",
            )
            assert str(pane.border_title) == "Characters (?)" and retry.display
            assert screen.state.selected_entity_id is None and centre.display
            assert str(centre.render()) == _CENTRE_LOAD_FAILED
        finally:
            _fault_character_table(volume_348, on=False)
        assert await pilot.click("#personas-library-retry")
        await wait_until(
            pilot,
            lambda: len(visible_item_ids(screen)) == 200,
            what="the reloaded rows",
        )
        await settle(pilot)
        assert list_state(screen).state == "rows" and not retry.display
        assert str(pane.border_title) == "Characters 349"
        assert str(centre.render()) == "Pick a character from the list to see it here."


@pytest.mark.parametrize("read", ["list", "tags"])
async def test_a_database_fault_toasts_fixed_text_never_the_database_error(
    mock_app_instance, volume_348, monkeypatch, read
):
    """TASK-38228 review: a failed character list or tag read toasts a fixed
    line. The error's own text carries SQL, or the database file's path for a
    failed connection; it is never shown. On dev the wrappers swallowed the
    error, so neither toast fired for a database fault; this PR's first
    commit let the error through and toasted its text ("Could not load
    characters: Query execution failed: no such table: character_cards");
    fixed here."""
    expected = {
        "list": "Could not load characters.",
        "tags": "Could not read character tags.",
    }[read]
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        if read == "list":
            await screen._apply_mode("lore")
            await settle(pilot)
        notices = _record_notices(monkeypatch, screen)
        _fault_character_table(volume_348, on=True)
        try:
            if read == "list":
                await screen._apply_mode("characters")
            else:
                assert await pilot.click("#personas-library-tag")
            await wait_until(pilot, lambda: bool(notices), what="the failure toast")
            await settle(pilot)
        finally:
            _fault_character_table(volume_348, on=False)
        shown = "\n".join(notices)
        assert "no such table" not in shown and "character_cards" not in shown
        assert str(volume_348.db_path) not in shown
        assert notices == [expected]


async def test_a_failed_server_read_says_so_in_the_centre_and_an_empty_one_does_not(
    mock_app_instance,
):
    """TASK-33910.46 where the failure row already showed on dev (the server
    read raises): dev's centre still said "No characters yet — use New or
    Import to add one." over it; fixed here. A read that then succeeds with
    no rows is an empty library, and says so."""
    mock_app_instance.runtime_backend = "server"
    mock_app_instance.active_server_id = "server-a"
    service = SimpleNamespace(
        list_characters=AsyncMock(side_effect=RuntimeError("server unreachable")),
        search_characters=AsyncMock(return_value=[]),
        get_character=AsyncMock(return_value={}),
    )
    mock_app_instance.character_persona_scope_service = service
    async with open_styled_roleplay("mock", mock_app_instance, size=SIZE) as pilot:
        screen = pilot.app.screen
        retry = screen.query_one("#personas-library-retry", Button)
        centre = screen.query_one("#personas-characters-empty", Static)
        await wait_until(pilot, lambda: retry.display, what="the Retry button")
        await settle(pilot)
        assert list_state(screen).state == "recovery"
        assert centre.display and str(centre.render()) == _CENTRE_LOAD_FAILED
        service.list_characters = AsyncMock(return_value=[])
        assert await pilot.click("#personas-library-retry")
        await wait_until(
            pilot,
            lambda: list_state(screen).state == "empty",
            what="the empty server list",
        )
        await settle(pilot)
        assert not retry.display
        assert centre.display and str(centre.render()) == _CENTRE_EMPTY_LIBRARY


async def test_a_successful_empty_read_still_says_no_characters_yet(
    mock_app_instance, tmp_path
):
    """TASK-33910.46's other half: a local read that succeeds with no rows (a
    fresh database whose built-in card was deleted) keeps the empty-library
    copy in the list and the centre, with no Retry; as on dev."""
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

    db = CharactersRAGDB(tmp_path / "empty-library.db", "b2b-empty-library")
    built_in = db.get_character_card_by_id(1)
    db.soft_delete_character_card(1, expected_version=built_in["version"])
    try:
        async with open_styled_roleplay(
            "mock", mock_app_instance, size=SIZE, character_db=db
        ) as pilot:
            screen = pilot.app.screen
            retry = screen.query_one("#personas-library-retry", Button)
            centre = screen.query_one("#personas-characters-empty", Static)
            assert (list_state(screen).state, list_state(screen).text) == (
                "empty",
                "No characters yet - use New or Import to add one.",
            )
            assert not retry.display
            assert str(screen.query_one("#personas-library-pane").border_title) == (
                "Characters 0"
            )
            assert centre.display and str(centre.render()) == _CENTRE_EMPTY_LIBRARY
    finally:
        db.close_connection()


# ---- Also in: the other kinds' counts (frame slice B2b, spec 1.5.4) ----


def _also_in_world(mock_app_instance, db, *, lore: tuple[str, ...] = ()) -> None:
    """Lore books in ``db`` and empty persona and dictionary services, so
    every other kind is counted (0 unless a book matches)."""
    from tldw_chatbook.Character_Chat.world_book_manager import WorldBookManager

    manager = WorldBookManager(db)
    for name in lore:
        manager.create_world_book(name)

    async def list_persona_profiles(**_kwargs):
        return {"items": []}

    mock_app_instance.character_persona_scope_service = SimpleNamespace(
        list_persona_profiles=list_persona_profiles
    )
    mock_app_instance.chat_dictionary_scope_service = _dictionary_service()


async def _targets(pilot, screen, expected: tuple[str, ...]) -> None:
    await wait_until(
        pilot,
        lambda: also_in_targets(screen) == expected,
        what=f"Also in {expected}",
    )


async def test_also_in_appears_only_when_another_kind_matches(
    mock_app_instance, volume_348
):
    """Spec 1.5.4: ``Also in:`` lists a kind only when it matches (the counts
    run off the event loop); a query nothing matches says so; Down or Enter
    on the empty list reaches the first target, and Escape there clears the
    search (owner decision D4). Dev had no ``Also in:``."""
    _also_in_world(mock_app_instance, volume_348, lore=("Kepler Atlas",))
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        item_list = screen.query_one(RoleplayItemList)
        await _search_settled(pilot, screen, "kepler")
        await _targets(pilot, screen, ("Lore books 1 ›",))
        painted = "\n".join(painted_rows(screen))
        assert "Also in:" in painted and "Lore books 1 ›" in painted
        item_list.focus()
        await pilot.press("down")
        assert screen.focused.id == "personas-library-also-in-lore"
        await pilot.press("escape")
        await wait_until(
            pilot, lambda: screen.state.search_query == "", what="the search cleared"
        )
        await _search_settled(pilot, screen, "kepler")
        await _targets(pilot, screen, ("Lore books 1 ›",))
        item_list.focus()
        await pilot.press("enter")
        assert screen.focused.id == "personas-library-also-in-lore"
        await _search_settled(pilot, screen, "zzqx")
        await _targets(pilot, screen, ("Not found in other kinds either.",))
        assert "Also in:" not in "\n".join(painted_rows(screen))
        await _search_settled(pilot, screen, "Character 00")
        assert also_in_targets(screen) == () and visible_item_ids(screen)


async def test_also_in_counts_personas_and_dictionaries(mock_app_instance, volume_348):
    """``Also in:`` counts every other kind, not only lore books: a matching
    persona and a matching chat dictionary are listed with their counts, in
    rail order. Dev had no ``Also in:``."""
    _also_in_world(mock_app_instance, volume_348)
    service, _calls = _persona_service(
        [
            {
                "id": "p-kepler",
                "name": "Kepler Pilot",
                "system_prompt": "Fly the route.",
                "created_at": "2026-10-01T00:00:00",
            }
        ]
    )
    mock_app_instance.character_persona_scope_service = service
    mock_app_instance.chat_dictionary_scope_service = _dictionary_service(
        ("Kepler slang", 2)
    )
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        await _search_settled(pilot, screen, "kepler")
        await _targets(pilot, screen, ("Personas 1 ›", "Chat dictionaries 1 ›"))


async def test_enter_while_an_also_in_switch_loads_opens_the_first_match_once(
    mock_app_instance, volume_348
):
    """Dev's rule since ed82096930 (it exists on dev; B2b inherits it and
    does not change it): an Enter on the list while the results are pending
    is remembered once and opens the first match when its rows arrive. The
    ``Also in:`` switch owes that landing too, so an Enter pressed while the
    switched-to kind still loads opens that kind's first match."""
    records = [
        {
            "id": f"p-00{n}",
            "name": name,
            "system_prompt": "Fly the route.",
            "created_at": f"2026-10-01T00:0{n}:00",
        }
        for n, name in ((1, "Kepler Guide"), (2, "Kepler Scout"), (3, "Narrator"))
    ]
    hold = {"on": False}
    reached, release = asyncio.Event(), asyncio.Event()

    async def list_persona_profiles(
        mode="local", active_only=False, include_deleted=False, limit=100, offset=0
    ):
        if hold["on"]:
            reached.set()
            await release.wait()
        return {"items": [dict(r) for r in records[offset : offset + limit]]}

    mock_app_instance.character_persona_scope_service = SimpleNamespace(
        list_persona_profiles=list_persona_profiles,
        get_persona_profile=AsyncMock(return_value=dict(records[0])),
    )
    mock_app_instance.chat_dictionary_scope_service = _dictionary_service()
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        item_list = screen.query_one(RoleplayItemList)
        await pilot.press("ctrl+f", *"kepler")
        await _targets(pilot, screen, ("Personas 2 ›",))
        await pilot.press("enter")
        assert screen.focused.id == "personas-library-also-in-persona"
        hold["on"] = True
        await pilot.press("enter")  # the switch; the personas read is held
        await wait_until(pilot, reached.is_set, what="the held personas read")
        await wait_until(
            pilot, lambda: screen.focused is item_list, what="focus on the list"
        )
        await pilot.press("enter")
        assert screen.state.selected_entity_id != "p-001"  # nothing opens yet
        hold["on"] = False
        release.set()
        await wait_until(
            pilot,
            lambda: screen.state.selected_entity_id == "p-001",
            what="the first match opened",
        )
        await settle(pilot)
        assert screen.state.active_mode == "personas"
        assert screen.state.search_query == "kepler"


@pytest.mark.parametrize("via", ["keys", "click"])
async def test_enter_on_also_in_switches_kind_with_the_query_and_lands_on_the_first_match(
    mock_app_instance, volume_348, via
):
    """Spec 1.5.4: Enter on ``Also in:`` switches kind with the query applied,
    the cursor on the first match and focus on the list. By keys: Ctrl+F,
    type, Enter (the box hands focus to the target), Enter."""
    _also_in_world(
        mock_app_instance,
        volume_348,
        lore=("Kepler Atlas", "Kepler Bay", "Grand Library"),
    )
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        pane = screen.query_one("#personas-library-pane")
        item_list = screen.query_one(RoleplayItemList)
        if via == "keys":
            await pilot.press("ctrl+f", *"kepler")
            await _targets(pilot, screen, ("Lore books 2 ›",))
            await pilot.press("enter")
            assert screen.focused.id == "personas-library-also-in-lore"
            await pilot.press("enter")
        else:
            await _search_settled(pilot, screen, "kepler")
            await _targets(pilot, screen, ("Lore books 2 ›",))
            assert await pilot.click("#personas-library-also-in-lore")
        await wait_until(
            pilot,
            lambda: (
                screen.state.active_mode == "lore" and bool(visible_item_ids(screen))
            ),
            what="the lore list",
        )
        await settle(pilot)
        assert screen.query_one("#personas-library-search", Input).value == "kepler"
        assert screen.state.search_query == "kepler"
        assert [item.name for item in list_state(screen).items] == [
            "Kepler Atlas",
            "Kepler Bay",
        ]
        assert str(pane.border_title) == "Lore books 2 of 3 · 3 on"
        assert highlighted_item_id(screen) == visible_item_ids(screen)[0]
        assert screen.focused is item_list
        assert not screen._window_state.landing_owed()


async def test_also_in_goes_through_the_guard_and_stay_owes_nothing(
    mock_app_instance, volume_348
):
    """A switch from ``Also in:`` is a kind switch: with a dirty draft it asks
    first, and Stay keeps the kind, the search, the draft, and owes no
    landing (the landing is owed inside the switch)."""
    _also_in_world(mock_app_instance, volume_348, lore=("Kepler Atlas",))
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        await start_new(pilot)
        await wait_until(
            pilot, lambda: screen._edit_mode == "create", what="the blank draft"
        )
        await settle(pilot)
        name = screen.query_one("#personas-char-editor-name", Input)
        name.focus()
        await pilot.press(*"Draft Hero")
        await wait_until(
            pilot, lambda: screen.state.has_unsaved_changes, what="the dirty draft"
        )
        await _search_settled(pilot, screen, "kepler")
        await _targets(pilot, screen, ("Lore books 1 ›",))
        assert await pilot.click("#personas-library-also-in-lore")
        await wait_until(
            pilot,
            lambda: (
                isinstance(pilot.app.screen, UnsavedChangesDialog)
                and bool(pilot.app.screen.query("#cancel-button"))
            ),
            what="the unsaved guard",
        )
        await pilot.click("#cancel-button")
        await settle(pilot)
        assert screen.state.active_mode == "characters"
        assert screen.state.search_query == "kepler"
        assert name.value == "Draft Hero"
        assert screen._window_state.intent is None


async def test_a_late_count_for_an_older_query_is_dropped(
    mock_app_instance, volume_348, monkeypatch
):
    """The counts land only on the list they were counted for (spec 1.5.6's
    fence): a count held past a newer keystroke never shows, and a result
    for an older fence is dropped even when it does arrive."""
    from tldw_chatbook.Character_Chat.world_book_manager import WorldBookManager

    _also_in_world(mock_app_instance, volume_348, lore=("Kepler Atlas",))
    reading, release = threading.Event(), threading.Event()
    armed = {"on": False}
    real_list = WorldBookManager.list_world_books

    def held_list(self, include_disabled=False):
        if armed["on"]:
            armed["on"] = False
            reading.set()
            release.wait(timeout=30)
        return real_list(self, include_disabled)

    monkeypatch.setattr(WorldBookManager, "list_world_books", held_list)
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        armed["on"] = True
        try:
            await _search_settled(pilot, screen, "kepler", workers=False)
            await wait_until(pilot, reading.is_set, what="the held lore count")
            await _search_settled(pilot, screen, "zzqx", workers=False)
            await _targets(pilot, screen, ("Not found in other kinds either.",))
        finally:
            release.set()
        await settle(pilot)
        assert also_in_targets(screen) == ("Not found in other kinds either.",)
        stale = screen._list_fence()
        await _search_settled(pilot, screen, "zzqy")
        await _targets(pilot, screen, ("Not found in other kinds either.",))
        screen._apply_also_in(stale, {"persona": 0, "lore": 7, "dictionary": 0}, set())
        await settle(pilot)
        assert also_in_targets(screen) == ("Not found in other kinds either.",)


async def test_counts_run_only_when_the_current_kind_shows_nothing(
    mock_app_instance, volume_348, monkeypatch
):
    """MF-11 (spec 1.5.4): the other kinds are counted only for an empty
    result; keystrokes that match start no count."""
    _also_in_world(mock_app_instance, volume_348)
    started: list[str] = []
    real = PersonasScreen._also_in_worker

    async def spied(self, fence):
        started.append(fence.query)
        await real(self, fence)

    monkeypatch.setattr(PersonasScreen, "_also_in_worker", spied)
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        for query in ("C", "Ch", "Character 00"):
            await _search_settled(pilot, screen, query)
        assert started == []
        await _search_settled(pilot, screen, "zzqx")
        await wait_until(pilot, lambda: started == ["zzqx"], what="one count run")


async def test_character_counts_use_the_same_fts_prefix_as_the_list(
    mock_app_instance, volume_348
):
    """Characters are counted with the list's own FTS phrase-prefix search,
    not a substring: from Lore books, ``isol`` finds ISOLDE, ``sold`` does not."""
    _also_in_world(mock_app_instance, volume_348)
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        await screen._apply_mode("lore")
        await settle(pilot)
        await _search_settled(pilot, screen, "isol")
        await _targets(pilot, screen, ("Characters 1 ›",))
        await _search_settled(pilot, screen, "sold")
        await _targets(pilot, screen, ("Not found in other kinds either.",))


async def test_enter_in_the_search_box_never_waits_on_the_counts(
    mock_app_instance, volume_348, monkeypatch
):
    """The counts are not rows: Enter in the box with a count still running
    owes no landing (Enter on the list stays live), focus goes to the list."""
    from tldw_chatbook.Character_Chat.world_book_manager import WorldBookManager

    _also_in_world(mock_app_instance, volume_348, lore=("Kepler Atlas",))
    reading, release = threading.Event(), threading.Event()
    real_list = WorldBookManager.list_world_books

    def held_list(self, include_disabled=False):
        reading.set()
        release.wait(timeout=30)
        return real_list(self, include_disabled)

    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        monkeypatch.setattr(WorldBookManager, "list_world_books", held_list)
        try:
            search = screen.query_one("#personas-library-search", Input)
            search.value = "kepler"
            # Waited on the painted state, not on "rows pending": that is
            # the predicate under test.
            await wait_until(
                pilot,
                lambda: (
                    reading.is_set()
                    and no_match_lines(screen)[:1] == ('No characters match "kepler".',)
                ),
                what="the no-match line with its lore count held",
            )
            search.focus()
            await pilot.press("enter")
            assert screen.focused is screen.query_one(RoleplayItemList)
            assert not screen._window_state.landing_owed()
        finally:
            release.set()
        await _targets(pilot, screen, ("Lore books 1 ›",))


# ---- Also in across a leave, an Escape clear and a newer keystroke (B2b Task 10 fix round 1) ----


def _also_in_workers(app) -> list:
    """The ``Also in:`` count workers still pending or running."""
    return [
        worker
        for worker in app.workers
        if worker.group == "roleplay-also-in"
        and worker.state in (WorkerState.PENDING, WorkerState.RUNNING)
    ]


def _held_lore_count(monkeypatch):
    """Hold the next lore books read (the lore count) until ``release`` is set."""
    from tldw_chatbook.Character_Chat.world_book_manager import WorldBookManager

    reading, release = threading.Event(), threading.Event()
    armed = {"on": False}
    real_list = WorldBookManager.list_world_books

    def held_list(self, include_disabled=False):
        if armed["on"]:
            armed["on"] = False
            reading.set()
            release.wait(timeout=30)
        return real_list(self, include_disabled)

    monkeypatch.setattr(WorldBookManager, "list_world_books", held_list)
    return armed, reading, release


async def test_a_leave_stops_the_counts_and_the_return_counts_again(
    mock_app_instance, volume_348, monkeypatch
):
    """The leave (spec 4.11) cancels the counts as it cancels the window
    worker, so no read or server call runs on after it; the return finds the
    no-match message with no counts laid over it and counts again (the rows
    stayed, so no render does). New with B2b Task 10 (dev has no Also in)."""
    _also_in_world(mock_app_instance, volume_348, lore=("Kepler Atlas",))
    armed, reading, release = _held_lore_count(monkeypatch)
    async with open_styled_roleplay(
        "mock",
        mock_app_instance,
        size=SIZE,
        character_db=volume_348,
        app_class=_ReusedRoleplayApp,
    ) as pilot:
        app = pilot.app
        screen = app.screen
        armed["on"] = True
        try:
            await _search_settled(pilot, screen, "kepler", workers=False)
            await wait_until(pilot, reading.is_set, what="the held lore count")
            assert _also_in_workers(app)
            await app.switch_screen("elsewhere")
            await pilot.pause()
            assert screen not in app.screen_stack and screen.is_attached
            await wait_until(
                pilot, lambda: _also_in_workers(app) == [], what="the counts stopped"
            )
        finally:
            release.set()
        await app.switch_screen("roleplay")
        await _targets(pilot, screen, ("Lore books 1 ›",))
        assert no_match_lines(screen)[:1] == ('No characters match "kepler".',)


async def test_an_escape_clear_stops_the_counts(
    mock_app_instance, volume_348, monkeypatch
):
    """Escape's clear (owner decision D9's box rung) is a search change too:
    it cancels the counts, so a read or server call for the cleared query
    does not run on. New with B2b Task 10."""
    _also_in_world(mock_app_instance, volume_348, lore=("Kepler Atlas",))
    armed, reading, release = _held_lore_count(monkeypatch)
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        app = pilot.app
        screen = app.screen
        armed["on"] = True
        try:
            await _search_settled(pilot, screen, "kepler", workers=False)
            await wait_until(pilot, reading.is_set, what="the held lore count")
            assert _also_in_workers(app)
            screen.query_one("#personas-library-search", Input).focus()
            await pilot.press("escape")
            await wait_until(
                pilot,
                lambda: screen.state.search_query == "",
                what="the search cleared",
            )
            await wait_until(
                pilot, lambda: _also_in_workers(app) == [], what="the counts stopped"
            )
        finally:
            release.set()
        await settle(pilot)
        assert also_in_targets(screen) == () and visible_item_ids(screen)


@pytest.mark.parametrize("via", ["click", "down"])
async def test_a_target_counted_for_an_older_query_never_switches(
    mock_app_instance, volume_348, monkeypatch, via
):
    """A keystroke hides the targets counted for the query before it, so while
    the newer query debounces neither a click nor Down then Enter on the
    empty list can switch kind with a query the target was not counted for
    (it promised "Lore books 1"). New with B2b Task 10."""
    _also_in_world(mock_app_instance, volume_348, lore=("Kepler Atlas",))
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        item_list = screen.query_one(RoleplayItemList)
        await _search_settled(pilot, screen, "kepler")
        await _targets(pilot, screen, ("Lore books 1 ›",))
        # Hold the newer query's debounce open: the window under test.
        monkeypatch.setattr(
            personas_screen_module, "PERSONAS_SEARCH_DEBOUNCE_SECONDS", 30
        )
        screen.query_one("#personas-library-search", Input).value = "keplerzz"
        await wait_until(
            pilot,
            lambda: screen.state.search_query == "keplerzz",
            what="the newer query",
        )
        await pilot.pause()
        target = screen.query_one("#personas-library-also-in-lore", Button)
        if via == "click":
            # A user can click only what is still painted.
            if target.display:
                assert await pilot.click("#personas-library-also-in-lore")
        else:
            item_list.focus()
            await pilot.press("down")
            assert screen.focused is item_list
            await pilot.press("enter")
        await pilot.pause()
        assert screen.state.active_mode == "characters"
        assert screen.state.search_query == "keplerzz"
        assert also_in_targets(screen) == ()


# ---- Also in: the final fix wave (F5, T10a, T10b, T9c) ----


def _count_also_in_runs(monkeypatch, screen) -> list[int]:
    """Count the ``Also in:`` count workers the screen starts."""
    runs: list[int] = []
    worker = screen._also_in_worker

    def counted(fence):
        runs.append(1)
        return worker(fence)

    monkeypatch.setattr(screen, "_also_in_worker", counted)
    return runs


async def test_a_sort_or_tag_change_keeps_the_landed_also_in_targets(
    mock_app_instance, volume_348, monkeypatch
):
    """Final review F5: ``s`` and a tag pick repainted the no-match block
    without its counts and started a new count, so the targets flickered,
    although the other kinds' counts depend on the query alone. New with
    B2b. With the query unchanged the landed targets stay painted and no
    count starts; the no-match line still follows the tag."""
    _also_in_world(mock_app_instance, volume_348, lore=("Kepler Atlas",))
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        item_list = screen.query_one(RoleplayItemList)
        await _search_settled(pilot, screen, "kepler")
        await _targets(pilot, screen, ("Lore books 1 ›",))
        runs = _count_also_in_runs(monkeypatch, screen)
        item_list.focus()
        sort_before = screen.state.sort_key
        await pilot.press("s")
        await wait_until(
            pilot,
            lambda: (
                screen.state.sort_key != sort_before
                and not screen._search_rows_pending(screen._list_fence())
            ),
            what="the sort's reload",
        )
        await settle(pilot)
        assert also_in_targets(screen) == ("Lore books 1 ›",)
        assert runs == [] and _also_in_workers(pilot.app) == []
        await screen._apply_tag_filter("noir")
        await settle(pilot)
        assert no_match_lines(screen)[0] == (
            'No characters match "kepler" with the tag "noir".'
        )
        assert also_in_targets(screen) == ("Lore books 1 ›",)
        assert runs == [] and _also_in_workers(pilot.app) == []
        # A sort that lists rows hides the block as usual; the next no-match
        # query counts again.
        await _search_settled(pilot, screen, "zzqx")
        await _targets(pilot, screen, ("Not found in other kinds either.",))
        assert runs == [1]


async def test_a_sort_during_the_counts_neither_cancels_nor_restarts_them(
    mock_app_instance, volume_348, monkeypatch
):
    """Final review F5, the counts still running: a sort change let the old
    count run to completion and dropped its result (the fence had moved),
    while a new worker counted again. New with B2b. Now the running count
    lands on the sorted list and no second count starts."""
    _also_in_world(mock_app_instance, volume_348, lore=("Kepler Atlas",))
    armed, reading, release = _held_lore_count(monkeypatch)
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        app = pilot.app
        screen = app.screen
        item_list = screen.query_one(RoleplayItemList)
        runs = _count_also_in_runs(monkeypatch, screen)
        armed["on"] = True
        try:
            await _search_settled(pilot, screen, "kepler", workers=False)
            await wait_until(pilot, reading.is_set, what="the held lore count")
            held = _also_in_workers(app)
            assert len(held) == 1 and runs == [1]
            item_list.focus()
            sort_before = screen.state.sort_key
            await pilot.press("s")
            await wait_until(
                pilot,
                lambda: (
                    screen.state.sort_key != sort_before
                    and not screen._search_rows_pending(screen._list_fence())
                ),
                what="the sort's reload",
            )
            for _ in range(5):
                await pilot.pause()
            assert _also_in_workers(app) == held and runs == [1]
        finally:
            release.set()
        await _targets(pilot, screen, ("Lore books 1 ›",))
        assert runs == [1]


def _server_world(mock_app_instance, *, remote: list[dict], search: list[dict]):
    """A server runtime whose character list and search answer as given, with
    empty persona and dictionary services (every kind counts)."""

    async def list_characters(*, mode, limit, offset):
        return [dict(record) for record in remote[offset : offset + limit]]

    async def search_characters(query, *, mode, limit):
        return [dict(record) for record in search[:limit]]

    async def list_persona_profiles(**_kwargs):
        return {"items": []}

    mock_app_instance.runtime_backend = "server"
    mock_app_instance.active_server_id = "server-a"
    mock_app_instance.character_persona_scope_service = SimpleNamespace(
        list_characters=list_characters,
        search_characters=search_characters,
        list_persona_profiles=list_persona_profiles,
        get_character=AsyncMock(return_value=dict(remote[0])),
    )
    mock_app_instance.chat_dictionary_scope_service = _dictionary_service()


async def test_a_reload_of_the_servers_list_keeps_the_cursor_through_its_blank(
    mock_app_instance,
):
    """That reload empties the list before it reads, so the only place it can
    come back to is the one taken before the blank."""
    remote = [{"id": n, "name": f"Remote {n:03d}"} for n in range(1, 4)]
    _server_world(mock_app_instance, remote=remote, search=remote)
    async with open_styled_roleplay("mock", mock_app_instance, size=SIZE) as pilot:
        screen = pilot.app.screen
        item_list = screen.query_one(RoleplayItemList)
        item_list.focus()
        await pilot.press("end")
        await pilot.pause()
        assert item_list.highlighted_id() == "character:3"
        await screen.refresh_character_library_list(None)
        await settle(pilot)
        assert item_list.highlighted_id() == "character:3"


async def test_server_search_marks_hint_follows_query_without_changing_counts(
    mock_app_instance,
):
    remote = [{"id": n, "name": f"Remote {n:03d}"} for n in range(1, 4)]
    _server_world(mock_app_instance, remote=remote, search=remote[1:])
    async with open_styled_roleplay("mock", mock_app_instance, size=(220, 55)) as pilot:
        screen = pilot.app.screen
        pane = screen.query_one("#personas-library-pane")
        item_list = screen.query_one(RoleplayItemList)
        original_ids = visible_item_ids(screen)
        await _mark_rows(pilot, screen, original_ids[1:])
        await _search_settled(pilot, screen, "Remote")
        assert visible_item_ids(screen) == original_ids[1:]
        assert pane._filtered is False  # Server count semantics stay as before.
        assert pane._list_total == 2 and "hidden" not in _bar(screen)
        assert "Clear" in _bar(screen) and "Clear esc" not in _bar(screen)
        item_list.focus()
        await pilot.press("escape")
        await wait_until(
            pilot,
            lambda: screen.state.search_query == ""
            and visible_item_ids(screen) == original_ids,
            what="the server search cleared",
        )
        await settle(pilot)
        assert len(screen._marked_rows) == 2
        assert pane._filtered is False and pane._list_total == 3
        assert "Clear esc" in _bar(screen)
        await pilot.press("escape")
        await settle(pilot)
        assert not screen._marked_rows and not _bar(screen)
        # Clear remains a marks action even when Escape belongs to the query.
        await _mark_rows(pilot, screen, original_ids[1:])
        await _search_settled(pilot, screen, "Remote")
        assert await pilot.click("#personas-library-marks-clear")
        await settle(pilot)
        assert not screen._marked_rows
        assert screen.state.search_query == "Remote" and pane._list_total == 2


async def test_a_server_character_count_at_the_cap_reads_100_plus(
    mock_app_instance, volume_348
):
    """Deferred minor T10a: the server search answers at most 100 rows with
    no total (the cap exists on dev; its list says ``100+``), and the Also in
    count showed it as an exact "Characters 100 ›" (new with B2b). A full
    page with no total now reads "Characters 100+ ›"."""
    from tldw_chatbook.Character_Chat.world_book_manager import WorldBookManager

    WorldBookManager(volume_348).create_world_book("Grand Library")
    remote = [{"id": n, "name": f"Remote {n:03d}"} for n in range(1, 4)]
    found = [{"id": n, "name": f"Remote {n:03d}"} for n in range(1, 101)]
    _server_world(mock_app_instance, remote=remote, search=found)
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        assert screen.state.runtime_source == "server"
        await _show_kind(pilot, screen, "lore")
        await _search_settled(pilot, screen, "remote")
        await _targets(pilot, screen, ("Characters 100+ ›",))


async def test_a_server_search_that_matches_nothing_leaves_the_total_out(
    mock_app_instance,
):
    """Deferred minor T9c: under the server runtime the no-match message leaves
    "N in total" out (the server's total is unknown), pinned here on the
    mounted screen; the pure function's case is in test_roleplay_item_list."""
    remote = [{"id": n, "name": f"Remote {n:03d}"} for n in range(1, 4)]
    _server_world(mock_app_instance, remote=remote, search=[])
    async with open_styled_roleplay("mock", mock_app_instance, size=SIZE) as pilot:
        screen = pilot.app.screen
        await wait_until(
            pilot, lambda: len(visible_item_ids(screen)) == 3, what="the server rows"
        )
        await _search_settled(pilot, screen, "zz")
        assert no_match_lines(screen) == (
            'No characters match "zz".',
            "esc clears the search",
        )
        assert "in total" not in "\n".join(painted_rows(screen))


async def test_enter_on_also_in_switches_into_characters_by_relevance(
    mock_app_instance, volume_348
):
    """Deferred minor T10b: a switch INTO Characters from ``Also in:`` sorts
    by relevance, as the first typed key does, and lands on the first match
    by relevance, which here is not the first by name."""
    from tldw_chatbook.Character_Chat.world_book_manager import WorldBookManager

    WorldBookManager(volume_348).create_world_book("Grand Library")
    _also_in_world(mock_app_instance, volume_348)
    WorldBookManager(volume_348).create_world_book("Grand Library 2")
    volume_348.add_character_card(
        {"name": "Alpha Kepler", "description": "A quiet cartographer."}
    )
    volume_348.add_character_card(
        {
            "name": "Zed Kepler",
            "description": "Kepler of Kepler, by Kepler.",
            "personality": "Kepler through and through.",
        }
    )
    by_relevance = [
        row["name"]
        for row in personas_screen_module.get_character_page_for_ui(
            volume_348,
            limit=10,
            offset=0,
            order_by="relevance",
            search_term=personas_screen_module.quote_fts5_prefix("kepler"),
        )
    ]
    assert by_relevance == ["Zed Kepler", "Alpha Kepler"]  # not the name order
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        item_list = screen.query_one(RoleplayItemList)
        await _show_kind(pilot, screen, "lore")
        await _search_settled(pilot, screen, "kepler")
        await _targets(pilot, screen, ("Characters 2 ›",))
        assert await pilot.click("#personas-library-also-in-character")
        await wait_until(
            pilot,
            lambda: (
                screen.state.active_mode == "characters"
                and len(visible_item_ids(screen)) == 2
            ),
            what="the characters list",
        )
        await settle(pilot)
        assert screen.state.sort_key == "relevance"
        assert screen.state.search_query == "kepler"
        assert [item.name for item in list_state(screen).items] == by_relevance
        assert highlighted_item_id(screen) == visible_item_ids(screen)[0]
        assert item_at(screen, 0).name == "Zed Kepler"
        assert screen.focused is item_list


async def test_dictionary_window_reaches_last_of_two_thousand_and_counts_search(
    mock_app_instance, volume_348
):
    from dataclasses import replace
    from tldw_chatbook.Character_Chat.local_chat_dictionary_service import (
        LocalChatDictionaryService,
    )
    from tldw_chatbook.Character_Chat.chat_dictionary_scope_service import (
        ChatDictionaryScopeService,
    )

    with volume_348.transaction() as cursor:
        cursor.executemany(
            "INSERT INTO chat_dictionaries (name,client_id) VALUES (?,?)",
            [(f"A{i:05}", volume_348.client_id) for i in range(1999)]
            + [("ZZ Final dictionary", volume_348.client_id)],
        )
    mock_app_instance.chat_dictionary_scope_service = ChatDictionaryScopeService(
        local_service=LocalChatDictionaryService(volume_348), server_service=None
    )
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        item_list = screen.query_one(RoleplayItemList)
        assert await pilot.click("#personas-mode-dictionaries")
        await wait_until(
            pilot,
            lambda: any(
                item.startswith("dictionary:") for item in item_list.loaded_ids()
            ),
            what="dictionary window",
        )
        assert len(item_list.loaded_ids()) == 200
        assert item_list.more_available
        assert await screen._count_kind_matches(
            "dictionary", replace(screen._list_fence(), query="Final dictionary")
        ) == (1, False)
        item_list.focus()
        await pilot.press("end")
        await wait_until(
            pilot,
            lambda: item_list.highlighted_id() == item_list.loaded_ids()[-1],
            what="final dictionary",
        )
        assert item_list.row(item_list.highlighted_id()).name == "ZZ Final dictionary"
        assert len(set(item_list.loaded_ids())) == 2000
        assert not item_list.more_available
        await _search_settled(pilot, screen, "Final dictionary")
        assert [item_list.row(key).name for key in item_list.loaded_ids()] == [
            "ZZ Final dictionary"
        ]
        assert "2000" in str(screen.query_one(PersonasLibraryPane).border_title)


# ---- Frame slice B3: arrival below the three-pane layout (spec 4.3, I1, I2) ----


async def test_narrow_arrival_lands_on_a_displayed_target_outside_leaves(volume_348):
    """At 60x24 the screen shows one stage and hides the items pane, so the
    arrival lands on the shown stage's first F6 target that never leaves
    Roleplay, and the nav bar's mount settle still closes (spec 4.3 "Below 64")."""
    async with roleplay_full_app(size=(60, 24), character_db=volume_348) as pilot:
        screen = pilot.app.screen
        focused = screen.focused
        assert focused is not None
        assert any(node.id == "screen-content" for node in focused.ancestors), focused
        assert focused in screen.focus_chain, focused
        for node in focused.ancestors_with_self:
            if node is screen:
                break
            assert node.display, node
        assert not frame_state.leaves_screen(focused.id, focused.classes), focused
        assert focused is screen.arrival_focus_target()
        bar = screen.query_one(MainNavigationBar)
        assert bar._mount_settled is True
        assert bar._settle_after_next_focus is False


async def test_tab_after_the_items_pane_collapses_lands_inside_the_screen(volume_348):
    """I1: the items pane's own collapse button hides the pane that holds
    focus, which Textual's reset leaves on a hidden sibling; the next Tab
    lands where arrival would (the work area, the list being hidden), on a
    displayed control inside the screen's content, never on the nav bar
    (spec 4.3, AC#2)."""
    async with roleplay_full_app(size=SIZE, character_db=volume_348) as pilot:
        screen = pilot.app.screen
        pane = screen.query_one("#personas-library-pane")
        assert await pilot.click("#personas-library-rail-collapse")
        await wait_until(
            pilot, lambda: not pane.display, what="the items pane collapsed"
        )
        await settle(pilot)
        await pilot.press("tab")
        focused = screen.focused
        assert focused is not None
        assert focused is screen.arrival_focus_target(), focused
        assert any(node.id == "screen-content" for node in focused.ancestors), focused
        assert focused in screen.focus_chain, focused
        for node in focused.ancestors_with_self:
            if node is screen:
                break
            assert node.display, node


# ---- Frame slice B3: letters act only on navigation surfaces (spec 4.6, 4.12; AC#4) ----

#: (what to open first, the control): a button, a text field or a form control.
_INERT_TARGETS = {
    "toolbar sort": ("", "#personas-library-sort"),
    "inspector delete": ("", "#personas-delete"),
    "search box": ("", "#personas-library-search"),
    "editor name": ("character", "#personas-char-editor-name"),
    "persona switch": ("persona", "#personas-editor-enabled"),
    "persona select": ("persona", "#personas-editor-mode"),
}


async def _open_editor(pilot, screen, editor: str) -> None:
    """Open the character card's Edit, or a blank persona draft."""
    if editor == "character":
        await wait_until(
            pilot,
            lambda: screen.state.selected_entity_id is not None,
            what="the auto-selected character",
        )
        await settle(pilot)
        assert await pilot.click("#personas-card-edit-character")
        await wait_until(pilot, lambda: screen._edit_mode == "edit", what="Edit")
    elif editor == "persona":
        assert await pilot.click("#personas-mode-personas")
        await settle(pilot)
        await start_new(pilot)
        await wait_until(
            pilot, lambda: screen._edit_mode == "create", what="the blank persona"
        )
    await settle(pilot)


@pytest.mark.parametrize("target", list(_INERT_TARGETS))
async def test_letters_are_inert_on_buttons_text_fields_and_form_controls(
    mock_app_instance, volume_348, target
):
    """AC#4 (RP-033, G7a): ``l`` from a button, a text field or a form control
    leaves the kind alone, and a text field types it. On dev the kind letters
    were screen bindings with no ``check_action``, so they switched the kind
    from every control that does not consume a printable key (a button, a
    Switch, a closed Select); B3 fixes that."""
    editor, selector = _INERT_TARGETS[target]
    service, _ = _persona_service(_personas(3))
    mock_app_instance.character_persona_scope_service = service
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(160, 45), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        await _open_editor(pilot, screen, editor)
        mode = screen.state.active_mode
        widget = screen.query_one(selector)
        before = getattr(widget, "value", None)
        widget.focus()
        await pilot.pause()
        assert screen.focused is widget
        await pilot.press("l")
        await settle(pilot)
        assert screen.state.active_mode == mode
        assert screen.focused is widget
        if isinstance(widget, Input):  # typed (focus selects the old text)
            assert widget.value.endswith("l") and widget.value != before
        else:
            assert getattr(widget, "value", None) == before


async def test_kind_letters_act_on_the_mode_strip_chips(mock_app_instance, volume_348):
    """Owner decision O2: until B6 removes the strip, its chips are
    navigation, so the kind keys act there (AC#4's one named Button
    exception); the active kind's own letter does nothing."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        for key, mode in (("l", "lore"), ("right_square_bracket", "characters")):
            active = screen.state.active_mode
            screen.query_one(f"#personas-mode-{active}").focus()
            await pilot.pause()
            assert screen.check_action("personas_mode", (active,)) is False
            assert screen.check_action("personas_mode", ("personas",)) is True
            await pilot.press(key)
            await wait_until(
                pilot, lambda mode=mode: screen.state.active_mode == mode, what=mode
            )
            await settle(pilot)


async def test_l_from_the_list_switches_to_lore(mock_app_instance, volume_348):
    """AC#6: from the arrival focus (the list), ``l`` switches to Lore books."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        assert screen.focused is screen.query_one(RoleplayItemList)
        await pilot.press("l")
        await wait_until(
            pilot, lambda: screen.state.active_mode == "lore", what="Lore books"
        )


async def test_kind_letters_work_from_the_entries_and_conversations_lists(
    mock_app_instance, volume_348
):
    """R7: the entries list and the conversations list arm the kind keys
    (and, from T11, ``/``), not the entry verbs (those wait for B9a/B9b)."""
    from tldw_chatbook.Character_Chat.world_book_manager import WorldBookManager

    book = f"lore:{WorldBookManager(volume_348).create_world_book('Codex Arcana')}"
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(160, 45), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        conversations = screen.query_one("#personas-conversations-list")
        conversations.focus()
        await pilot.pause()
        assert screen.focused is conversations
        await pilot.press("p")
        await wait_until(
            pilot, lambda: screen.state.active_mode == "personas", what="Personas"
        )
        await settle(pilot)
        assert await pilot.click("#personas-mode-lore")
        await wait_until(
            pilot, lambda: book in visible_item_ids(screen), what="the lore list"
        )
        await select_roleplay_item(pilot, screen, book)
        await wait_until(
            pilot,
            lambda: bool(screen.query("#personas-lore-entries-table")),
            what="the entries table",
        )
        entries = screen.query_one("#personas-lore-entries-table")
        await wait_until(pilot, lambda: entries in screen.focus_chain, what="entries")
        entries.focus()
        await pilot.pause()
        assert screen.focused is entries
        await pilot.press("c")
        await wait_until(
            pilot,
            lambda: screen.state.active_mode == "characters",
            what="Characters",
        )


# ---- Frame slice B3: `/` and Ctrl+F, the items search (spec 4.6; R9; AC#6) ----


def _post_keys(app, keys) -> None:
    """Post ``(key, character)`` pairs as one burst with no awaits between
    them, the way a fast typist's keys arrive (``pilot.press`` drains the
    loop between keys and cannot show a burst; lessons-textual)."""
    for key, character in keys:
        event = events.Key(key, character)
        event.set_sender(app)
        app._driver.send_message(event)


@pytest.mark.parametrize("key", ["slash", "ctrl+f"])
async def test_a_fast_slash_burst_types_into_the_search_box(
    mock_app_instance, volume_348, key
):
    """Review focus 1: ``/`` and Ctrl+F are priority bindings, so in a burst
    faster than the event loop the letters after them type into the search
    box, never act on the list they leave. A non-priority key is posted to
    the list and bubbles while the App forwards the next letters to the
    still-focused list, so ``/isolde`` would run ``s`` (sort), ``l`` (Lore
    books) and ``d`` (Chat dictionaries) there. On dev ``/`` was unbound and
    a fast Ctrl+F burst reached the list the same way (inferred from that
    mechanism, not run on dev); B3 fixes both."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        app = pilot.app
        screen = app.screen
        search = screen.query_one("#personas-library-search", Input)
        assert screen.focused is screen.query_one(RoleplayItemList)
        first = (key, "/" if key == "slash" else None)
        _post_keys(app, [first, *((letter, letter) for letter in "isolde")])
        await settle(pilot)
        await settle(pilot)
        assert screen.focused is search
        assert search.value == "isolde"
        assert screen.state.active_mode == "characters"


@pytest.mark.parametrize("layout", ["collapsed", "60x24"])
@pytest.mark.parametrize("key", ["slash", "ctrl+f"])
async def test_slash_and_ctrl_f_reopen_a_collapsed_items_pane(
    mock_app_instance, volume_348, key, layout
):
    """R9: where the layout hides the items pane (collapsed, or the one-pane
    layout at 60 columns showing another stage), ``/`` and Ctrl+F show it
    first, as its rail grip does, then focus its search box, so nobody types
    into a box they cannot see (spec I1). On dev Ctrl+F focused the hidden
    box (``focusable`` ignores ``display``; survey 2, not run on dev) and
    ``/`` was unbound; B3 fixes both."""
    size = (60, 24) if layout == "60x24" else SIZE
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=size, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        pane = screen.query_one("#personas-library-pane")
        search = screen.query_one("#personas-library-search", Input)
        if layout == "collapsed":
            assert await pilot.click("#personas-library-rail-collapse")
            await wait_until(pilot, lambda: not pane.display, what="collapsed")
        grip = screen.query_one("#personas-library-rail-open")
        grip.focus()
        await settle(pilot)
        assert not pane.display and screen.focused is grip
        await pilot.press(key)
        await wait_until(pilot, lambda: screen.focused is search, what="the search")
        await settle(pilot)
        assert screen.focused is search and search in screen.focus_chain
        for node in search.ancestors_with_self:
            if node is screen:
                break
            assert node.display, node


@pytest.mark.parametrize(
    "start", ["#personas-mode-lore", "#personas-conversations-list"]
)
async def test_slash_from_the_strip_and_the_chats_list_focuses_the_items_search(
    mock_app_instance, volume_348, start
):
    """``/`` is armed on the kind strip and the lists (spec 4.6; R7: the
    conversations list arms the kind keys and ``/``). No entries or chats
    filter exists yet, so every ``/`` searches the items."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(160, 45), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        screen.query_one(start).focus()
        await settle(pilot)
        await pilot.press("slash")
        await settle(pilot)
        search = screen.query_one("#personas-library-search", Input)
        assert screen.focused is search and search.value == ""
        assert screen.state.active_mode == "characters"


@pytest.mark.parametrize("target", list(_INERT_TARGETS))
async def test_slash_is_inert_on_buttons_and_types_in_fields(
    mock_app_instance, volume_348, target
):
    """AC#4: ``/`` acts on the kind strip and the lists only. On a button or
    a form control it does nothing, and a text field types it: the binding
    is a priority one, and check_action's False lets the key fall through to
    the field (Textual ``App._check_bindings``)."""
    editor, selector = _INERT_TARGETS[target]
    service, _ = _persona_service(_personas(3))
    mock_app_instance.character_persona_scope_service = service
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(160, 45), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        await _open_editor(pilot, screen, editor)
        widget = screen.query_one(selector)
        before = getattr(widget, "value", None)
        widget.focus()
        await pilot.pause()
        assert screen.focused is widget
        await pilot.press("slash")
        await settle(pilot)
        assert screen.focused is widget
        if isinstance(widget, Input):  # typed (focus selects the old text)
            assert widget.value.endswith("/") and widget.value != before
        else:
            assert getattr(widget, "value", None) == before


# ---- Frame slice B3: `n` and `i` (spec 4.6; RP-040, RP-043) ----


@pytest.mark.parametrize(
    "start", ["#personas-library-rows", "#personas-mode-characters"]
)
async def test_n_opens_the_new_chooser_from_the_list_and_the_strip(
    mock_app_instance, volume_348, start
):
    """RP-040: ``n`` opens the one New chooser on the active kind's Blank, as
    ``+ New`` and Ctrl+N do, from the list and from the kind strip; Escape
    closes it with nothing created and focus back where ``n`` was pressed.
    On dev ``n`` was unbound; B3 binds it."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(160, 45), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        widget = screen.query_one(start)
        widget.focus()
        await settle(pilot)
        await pilot.press("n")
        options = await wait_for_chooser(pilot)
        assert options.highlighted_option.id == "character:blank"
        await pilot.press("escape")
        await wait_until(
            pilot, lambda: pilot.app.screen is screen, what="the chooser closed"
        )
        await settle(pilot)
        assert screen._edit_mode != "create"
        assert screen.focused is widget


@pytest.mark.parametrize(
    "start", ["#personas-library-rows", "#personas-mode-characters"]
)
async def test_i_opens_the_import_picker(
    mock_app_instance, volume_348, monkeypatch, start
):
    """RP-043: ``i`` opens the one Import picker, as ``Import…`` does, from
    the list and from the kind strip; a Cancel imports nothing. On dev ``i``
    was unbound; B3 binds it."""
    opened = fake_file_picker(monkeypatch, None)
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(160, 45), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        widget = screen.query_one(start)
        widget.focus()
        await settle(pilot)
        rows = visible_item_ids(screen)
        await pilot.press("i")
        await wait_until(pilot, lambda: len(opened) == 1, what="the Import picker")
        await settle(pilot)
        assert opened[0].get("context") == "character_import"
        assert pilot.app.screen is screen and not screen._roleplay_import_running
        assert visible_item_ids(screen) == rows


@pytest.mark.parametrize("target", list(_INERT_TARGETS))
async def test_n_and_i_are_inert_on_buttons_and_type_in_fields(
    mock_app_instance, volume_348, monkeypatch, target
):
    """AC#4: ``n`` and ``i`` act on the kind strip and the list only. On a
    button or a form control they open nothing, and a text field types
    them."""
    opened = fake_file_picker(monkeypatch, None)
    editor, selector = _INERT_TARGETS[target]
    service, _ = _persona_service(_personas(3))
    mock_app_instance.character_persona_scope_service = service
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(160, 45), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        await _open_editor(pilot, screen, editor)
        widget = screen.query_one(selector)
        before = getattr(widget, "value", None)
        widget.focus()
        await pilot.pause()
        assert screen.focused is widget
        await pilot.press("n", "i")
        await settle(pilot)
        assert pilot.app.screen is screen and opened == []
        assert not screen._new_chooser_open
        assert screen.focused is widget
        if isinstance(widget, Input):  # typed (focus selects the old text)
            assert widget.value.endswith("ni") and widget.value != before
        else:
            assert getattr(widget, "value", None) == before


async def test_server_characters_never_advertise_n_new(mock_app_instance, monkeypatch):
    """The read-only runtime: in server Characters ``+ New`` is off, so the
    footer and F1 name neither ``n`` nor Ctrl+N, and ``n`` still answers,
    with the read-only reason and no chooser (ADR-299 task-1340: bound with
    guidance). ``i import`` stays: Import is offered in every kind (B2b)."""
    remote = [{"id": n, "name": f"Remote {n:03d}"} for n in range(1, 4)]
    _server_world(mock_app_instance, remote=remote, search=[])
    async with open_styled_roleplay("mock", mock_app_instance, size=(160, 45)) as pilot:
        screen = pilot.app.screen
        await wait_until(
            pilot, lambda: len(visible_item_ids(screen)) == 3, what="the server rows"
        )
        screen.query_one(RoleplayItemList).focus()
        await settle(pilot)
        notices = _record_notices(monkeypatch, screen)
        chips = screen.query_one(AppFooterStatus).shortcut_text.split(" | ")
        assert "i import" in chips, chips
        assert not any(chip.startswith(("n ", "ctrl+n")) for chip in chips), chips
        facts = screen._focus_facts()
        ctx = frame_state.focus_context(facts, screen._key_layout())
        content = frame_state.help_state(ctx, facts, screen._key_state())
        keys = {key for _, rows in content.groups for key, _ in rows}
        assert keys.isdisjoint({"n", "ctrl+n"}), keys
        await pilot.press("n")
        await settle(pilot)
        assert notices == [frame_state.SERVER_CHARACTERS_READ_ONLY]
        assert pilot.app.screen is screen and not screen._new_chooser_open


# ---- Frame slice B3: `del`, the marks or else the cursor row (owner decision O4) ----


async def _delete_modal(pilot) -> ConfirmationDialog:
    """Wait until the one delete modal is up and its Delete can be clicked."""
    await wait_until(
        pilot,
        lambda: (
            isinstance(pilot.app.screen, ConfirmationDialog)
            and _laid_out(pilot.app.screen, "#confirm-button")
        ),
        what="the delete modal",
    )
    return pilot.app.screen


@pytest.mark.parametrize("answer", ["cancel", "delete"])
async def test_del_on_the_cursor_row_names_it_and_cancel_deletes_nothing(
    mock_app_instance, volume_348, monkeypatch, answer
):
    """Owner decision O4: with no rows marked, ``del`` on the list asks
    about the cursor row in the one delete modal, which names it with the
    single-delete copy ("Delete Captain Isolde Varga?", never "Delete 1
    marked"). Cancel (Escape, the modal's safe negative) deletes nothing and
    focus comes back to the list; Delete removes that row only. On dev
    ``del`` was unbound (bulk delete only by Tab to the marks bar, the B2a
    note); B3 binds it."""
    isolde = _option_id(volume_348, ISOLDE)
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        item_list = screen.query_one(RoleplayItemList)
        assert screen.focused is item_list
        await select_roleplay_item(pilot, screen, isolde, load=False)
        await settle(pilot)
        notices = _record_notices(monkeypatch, screen)
        await pilot.press("delete")
        dialog = await _delete_modal(pilot)
        assert _dialog_text(dialog) == (
            "Delete",
            f"Delete {ISOLDE}? This cannot be undone here.",
            "Delete",
        )
        if answer == "cancel":
            await pilot.press("escape")
            await settle(pilot)
            assert volume_348.count_character_cards() == 348 + 1
            assert pilot.app.focused is item_list
            return
        assert await pilot.click("#confirm-button")
        await wait_until(
            pilot,
            lambda: volume_348.count_character_cards() == 348,
            what="the one delete",
        )
        await settle(pilot)
        assert isolde not in visible_item_ids(screen)
        assert "Deleted 1 character." in notices, notices


async def test_del_with_marks_deletes_the_marked_set(mock_app_instance, volume_348):
    """Owner decision O4: with rows marked, ``del`` deletes the marks, never
    the cursor row, through the marks bar's own path and copy (R32)."""
    marked = [_option_id(volume_348, f"Character {n:04d}") for n in (1, 2)]
    cursor = _option_id(volume_348, "Character 0005")
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        await _mark_rows(pilot, screen, marked)
        screen.query_one(RoleplayItemList).focus()
        await select_roleplay_item(pilot, screen, cursor, load=False)
        await settle(pilot)
        await pilot.press("delete")
        dialog = await _delete_modal(pilot)
        title, message, confirm = _dialog_text(dialog)
        assert (title, confirm) == ("Delete 2 marked", "Delete 2 marked")
        assert "Character 0005" not in message
        assert await pilot.click("#confirm-button")
        await wait_until(
            pilot,
            lambda: volume_348.count_character_cards() == 348 + 1 - 2,
            what="the two deletes",
        )
        await settle(pilot)
        assert not set(marked) & set(visible_item_ids(screen))
        assert cursor in visible_item_ids(screen)
        assert screen._marked_rows == ()


@pytest.mark.parametrize(
    "selector",
    [
        "#personas-library-search",
        "#personas-library-sort",
        "#personas-mode-characters",
        "#personas-preview-toggle",
    ],
)
async def test_del_is_inert_outside_the_list(mock_app_instance, volume_348, selector):
    """``del`` is armed on the items list only (spec 4.6; R31, R7: the
    entries list's delete waits for B9a): from a text field (which keeps its
    own delete key), a toolbar button, a kind chip or a work-pane button it
    opens no modal and deletes nothing."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(160, 45), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        widget = screen.query_one(selector)
        widget.focus()
        await settle(pilot)
        await pilot.press("delete")
        await settle(pilot)
        assert pilot.app.screen is screen and screen.focused is widget
        assert volume_348.count_character_cards() == 348 + 1
        assert screen.check_action("roleplay_delete", ()) is False


async def test_del_in_server_characters_refuses_with_the_read_only_reason(
    mock_app_instance, monkeypatch
):
    """Server Characters are read-only here, so ``del`` stays armed but says
    so (the marks bar's refusal) and opens no modal; neither the footer nor
    F1 names it (ADR-299 task-1340: bound with guidance)."""
    remote = [{"id": n, "name": f"Remote {n:03d}"} for n in range(1, 4)]
    _server_world(mock_app_instance, remote=remote, search=[])
    async with open_styled_roleplay("mock", mock_app_instance, size=(160, 45)) as pilot:
        screen = pilot.app.screen
        await wait_until(
            pilot, lambda: len(visible_item_ids(screen)) == 3, what="the server rows"
        )
        screen.query_one(RoleplayItemList).focus()
        await pilot.press("m")
        await settle(pilot)
        assert len(screen._marked_rows) == 1
        chips = screen.query_one(AppFooterStatus).shortcut_text.split(" | ")
        assert chips[0] == "1 marked" and not any(c.startswith("del ") for c in chips)
        facts = screen._focus_facts()
        ctx = frame_state.focus_context(facts, screen._key_layout())
        content = frame_state.help_state(ctx, facts, screen._key_state())
        assert "del" not in {key for _, rows in content.groups for key, _ in rows}
        notices = _record_notices(monkeypatch, screen)
        await pilot.press("delete")
        await settle(pilot)
        assert notices == [frame_state.SERVER_CHARACTERS_READ_ONLY]
        assert pilot.app.screen is screen


# ---- Frame slice B3: F6 never lands on a control that leaves (R12, spec I2) ----


def _seed_isolde_chat(db) -> str:
    """One saved chat for Captain Isolde Varga: its transcript shows Resume
    chat, which leaves Roleplay for the Console."""
    character_id = db.get_character_card_by_name(ISOLDE)["id"]
    db.add_conversation(
        {
            "id": "b3-harbour-watch",
            "title": "Harbour watch",
            "character_id": character_id,
            "assistant_kind": "character",
            "assistant_id": str(character_id),
            "assistant_authority_id": db.get_local_authority_id(),
        }
    )
    db.add_message(
        {
            "id": "b3-harbour-hello",
            "conversation_id": "b3-harbour-watch",
            "sender": "User",
            "role": "user",
            "content": "Any ships tonight?",
        }
    )
    db.set_conversation_active_leaf("b3-harbour-watch", "b3-harbour-hello")
    return "b3-harbour-watch"


async def _open_isolde_transcript(pilot, screen, db) -> None:
    """Load Isolde's card and open her chat's transcript from the Inspector."""
    row = f"#personas-conversation-row-{_seed_isolde_chat(db)}"
    await select_roleplay_item(pilot, screen, _option_id(db, ISOLDE))
    await wait_until(pilot, lambda: bool(screen.query(row)), what="the chat row")
    await settle(pilot)
    assert await pilot.click(row)
    resume = screen.query_one("#personas-conversation-resume")
    await wait_until(
        pilot, lambda: resume in screen.focus_chain, what="the open transcript"
    )
    await settle(pilot)


async def test_f6_never_lands_on_a_control_that_leaves(mock_app_instance, volume_348):
    """Spec I2, R12: with a chat transcript open (its Resume chat leaves for
    the Console), no F6 or Shift+F6 stop is a control whose Enter leaves
    Roleplay; the work pane's stop is the transcript. On dev F6 into the work
    pane landed on Resume chat (survey 1 §3.7); B3's static targets name no
    leaving control."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(160, 45), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        await _open_isolde_transcript(pilot, screen, volume_348)
        stops: list[str | None] = []
        for key in ("f6",) * 4 + ("shift+f6",) * 4:
            await pilot.press(key)
            await settle(pilot)
            focused = screen.focused
            assert focused is not None, stops
            stops.append(focused.id)
            assert not frame_state.leaves_screen(focused.id, focused.classes), stops
        assert {
            "personas-library-rows",
            "personas-transcript-scroll",
            "personas-conversations-list",
        } <= set(stops), stops


async def test_arrival_with_the_list_hidden_never_lands_on_a_control_that_leaves(
    mock_app_instance, volume_348
):
    """Spec I2 (batch 1's leaves filter, now the F6 list it walks): with the
    items pane collapsed and a chat transcript open, Tab from nothing (the
    arrival fallback) lands on a displayed control in a shown stage that
    never leaves Roleplay, not on Resume chat."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(160, 45), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        await _open_isolde_transcript(pilot, screen, volume_348)
        pane = screen.query_one("#personas-library-pane")
        assert await pilot.click("#personas-library-rail-collapse")
        await wait_until(pilot, lambda: not pane.display, what="collapsed")
        screen.set_focus(None)
        await pilot.pause()
        await pilot.press("tab")
        await settle(pilot)
        focused = screen.focused
        assert focused is not None and focused is screen.arrival_focus_target()
        assert not frame_state.leaves_screen(focused.id, focused.classes), focused


async def test_enter_on_every_f6_stop_keeps_the_screen(
    mock_app_instance, volume_348, monkeypatch
):
    """AC#2 read as spec I2 (outline 0.5): Enter on each F6 stop, with a chat
    transcript open, runs that control's own action and never leaves
    Roleplay: no navigation request is posted and the screen stays."""
    from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen

    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(160, 45), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        await _open_isolde_transcript(pilot, screen, volume_348)
        posted = []
        original = screen.post_message

        def spy(message):
            posted.append(message)
            return original(message)

        monkeypatch.setattr(screen, "post_message", spy)
        screen.query_one(RoleplayItemList).focus()  # the next stop is the work pane
        await settle(pilot)
        stops: list[str | None] = []
        for _ in range(3):
            await pilot.press("f6")
            await settle(pilot)
            stops.append(getattr(screen.focused, "id", None))
            await pilot.press("enter")
            await settle(pilot)
            assert pilot.app.screen is screen, stops
        assert len(stops) == 3 and None not in stops, stops
        assert not [m for m in posted if isinstance(m, NavigateToScreen)], stops


async def test_f6_into_the_items_pane_lands_on_the_list(mock_app_instance, volume_348):
    """Spec 4.4 (R12): F6 into the items pane lands on the list at its
    cursor, where the list verbs and the kind keys work, not on the search
    box. On dev it landed on the search box; B3 puts the list first."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(160, 45), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        screen.query_one("#personas-preview-toggle").focus()
        await settle(pilot)
        await pilot.press("shift+f6")
        await settle(pilot)
        assert screen.focused is screen.query_one(RoleplayItemList)


# ---- Frame slice B3: async focus never steals after a key or click (R3) ----

#: The deep-link return target the fence tests ask for: a displayed work-pane
#: button that stays inside Roleplay.
_RETURN_TARGET = "#personas-preview-toggle"


@pytest.mark.parametrize("move", ["none", "down", "click", "shift+f6", "slash"])
async def test_an_arrow_during_a_deep_link_load_keeps_the_users_focus(
    mock_app_instance, volume_348, move
):
    """R3, spec 4.3 Return: a deep link back to Roleplay remembers a control
    (``return_focus``), focused once the list has loaded, but only if no key
    or click came since the link arrived; the user's own move wins. Keys the
    App runs before the screen sees them (``/``, Shift+F6) count too. ``none``
    is the positive control. On dev the remembered control took focus whatever
    the user had done during the load; B3 fixes it."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(160, 45), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        item_list = screen.query_one(RoleplayItemList)
        assert screen.focused is item_list
        screen.apply_navigation_context({"return_focus": _RETURN_TARGET[1:]})
        if move == "click":
            assert await pilot.click("#personas-library-search")
        elif move != "none":
            await pilot.press(move)
        await settle(pilot)
        chosen = screen.focused
        screen._restore_character_return_focus()
        await settle(pilot)
        if move == "none":
            assert screen.focused is screen.query_one(_RETURN_TARGET)
        else:
            assert chosen is not None and screen.focused is chosen, move
        assert screen._pending_character_return_focus_id is None


@pytest.mark.parametrize("case", ["leaves", "hidden", "missing", "outside"])
async def test_a_return_focus_id_that_leaves_or_is_hidden_lands_on_the_list(
    mock_app_instance, volume_348, monkeypatch, case
):
    """Spec 4.3 Return (I1, I2): the remembered control is focused only while
    it is in the focus chain (mounted, shown, focusable), inside the
    screen's content and not one whose Enter leaves Roleplay; otherwise the
    list takes focus, as on arrival. On dev the id was focused as it was: a
    leaving control (the blocked chip, a Tab stop since T14) or a hidden one
    took focus; B3 fixes it."""
    target = {
        "leaves": "personas-header-blocked",
        "hidden": "personas-preview-input",
        "missing": "personas-no-such-control",
        "outside": "nav-home",
    }[case]
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(160, 45), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        if case == "leaves":
            monkeypatch.setattr(
                screen.preview,
                "console_handoff_readiness",
                lambda: (False, "No chat provider is configured."),
            )
            screen._update_title()
            chip = screen.query_one(f"#{target}")
            await wait_until(pilot, lambda: chip in screen.focus_chain, what="chip")
        elif case == "hidden":  # mounted, its preview body hidden
            assert screen.query_one(f"#{target}") not in screen.focus_chain
        elif case == "outside":
            assert screen.query_one(f"#{target}") in screen.focus_chain
        await settle(pilot)
        screen.query_one("#personas-library-new").focus()
        await pilot.pause()
        screen.apply_navigation_context({"return_focus": target})
        screen._restore_character_return_focus()
        await settle(pilot)
        assert screen.focused is screen.query_one(RoleplayItemList), screen.focused


#: Bindings that work from every focus: check_action passes them everywhere
#: (Tab never fails over, ADR-299; ctrl+s decides inside its action, owner
#: decision O1: it saves only from an editor and else shows the state chip).
_UNIVERSAL_ACTIONS = frozenset(
    {
        "region_focus_next",
        "region_focus_previous",
        "copy_text",
        "focus_next_workbench_pane",
        "focus_previous_workbench_pane",
        "personas_new",
        "personas_search",
        "roleplay_save",
    }
)


async def test_every_binding_is_gated_or_universal(mock_app_instance, volume_348):
    """Library's audit (``test_library_screen_bindings_are_all_gated_or_
    universal``): every PersonasScreen binding is either declared universal
    or gated by ``check_action``, which with nothing focused (the NONE
    context, spec I1) arms no gated key. A binding added without a branch
    falls to the default True and fails here, so F1 (T9) and the footer can
    never advertise it where it does nothing."""
    from textual.actions import parse
    from textual.binding import Binding

    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        screen.set_focus(None)
        await pilot.pause()
        actions = {
            parse(binding.action)[1:]
            for binding in PersonasScreen.BINDINGS
            if isinstance(binding, Binding)
        }
        assert len(actions) >= 10
        mismatches = [
            (name, params, screen.check_action(name, params))
            for name, params in sorted(actions)
            if screen.check_action(name, params) is not (name in _UNIVERSAL_ACTIONS)
        ]
        assert mismatches == []
        assert {name for name, _ in actions} >= _UNIVERSAL_ACTIONS


# ---- Frame slice B3: the screen-level Ctrl+Enter is retired (G9c, R15) ----


async def test_ctrl_enter_does_nothing_on_roleplay(
    mock_app_instance, volume_348, monkeypatch
):
    """G9c: Roleplay no longer binds Ctrl+Enter ("Send to Console draft"): the
    staged card never reached the model. With a saved character loaded, where
    the Inspector's button would stage it, the key stages nothing from the
    list or from a work-pane button, and the footer never names it. The
    Try-it samples keep their own Ctrl+Enter (Run preview). On dev the key
    staged the selection from any focus; B3 removes it."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(160, 45), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        await wait_until(
            pilot,
            lambda: screen.state.selected_entity_id is not None,
            what="the auto-selected character",
        )
        await settle(pilot)
        assert screen._console_action_allowed() is True
        staged = AsyncMock()
        monkeypatch.setattr(screen, "_attach_selection_to_console", staged)
        for selector in ("#personas-library-rows", "#personas-preview-toggle"):
            screen.query_one(selector).focus()
            await pilot.pause()
            await pilot.press("ctrl+enter")
            await settle(pilot)
        staged.assert_not_called()
        assert "ctrl+enter" not in {
            key for binding in PersonasScreen.BINDINGS for key in binding.key.split(",")
        }
        footer = screen.query_one(AppFooterStatus)
        assert "ctrl+enter" not in footer.shortcut_text.lower()
        assert "ctrl+enter" not in screen._shortcut_context().render().lower()


# ---- Frame slice B3: the Escape ladder (spec 4.5; AC#2, AC#6b; RP-026) ----

#: Per editor: the field typed into, and that editor's Cancel (rung 3's exit).
_EDIT_FIELDS = {
    "character": ("#personas-char-editor-description", "#personas-char-editor-cancel"),
    "persona": ("#personas-editor-name", "#personas-editor-cancel"),
}


def _field_text(field) -> str:
    return field.text if isinstance(field, TextArea) else field.value


def _laid_out(screen, selector: str) -> bool:
    """Whether ``selector`` on ``screen`` is displayed and has a region.

    A pushed modal is the active screen, and its buttons are in the DOM,
    before its first layout gives them a region. ``pilot.click`` aims at the
    region it reads when called, so a click sent in that window lands on the
    dialog itself and returns False (Roleplay's leave guard: 4 of 180 runs
    under load, 2026-11-30). Wait for this before clicking a button on a
    modal the test just opened.
    """
    found = screen.query(selector)
    return bool(found) and bool(found.first().display) and bool(found.first().region)


@pytest.mark.parametrize("editor", list(_EDIT_FIELDS))
async def test_edit_type_esc_esc_keep_open_restores_focus(
    mock_app_instance, volume_348, editor
):
    """AC#6 (R6: Stay is the unsaved guard's Keep Open until B5b-1): Edit,
    type, Escape leaves the field for that editor's Cancel (rung 3, owner
    decision O3), the second Escape cancels through the guard (rung 5), and
    Keep Open puts focus back on Cancel with the draft and its dirty flag
    kept. On dev the first Escape opened the guard from the field at once."""
    field_id, cancel_id = _EDIT_FIELDS[editor]
    service, _ = _persona_service(_personas(3))
    mock_app_instance.character_persona_scope_service = service
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(160, 45), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        await _open_editor(pilot, screen, editor)
        field = screen.query_one(field_id)
        cancel = screen.query_one(cancel_id, Button)
        field.focus()
        await pilot.pause()
        await pilot.press(*"Kept")
        await wait_until(
            pilot, lambda: screen.state.has_unsaved_changes, what="the dirty draft"
        )
        typed = _field_text(field)
        await pilot.press("escape")
        await pilot.pause()
        assert pilot.app.screen is screen
        assert screen.focused is cancel
        await pilot.press("escape")
        await wait_until(
            pilot,
            lambda: (
                isinstance(pilot.app.screen, UnsavedChangesDialog)
                and _laid_out(pilot.app.screen, "#cancel-button")
            ),
            what="the unsaved guard",
        )
        assert await pilot.click("#cancel-button")  # Keep Open
        await wait_until(pilot, lambda: pilot.app.screen is screen, what="Roleplay")
        await settle(pilot)
        assert screen.focused is cancel
        assert screen._edit_mode in ("create", "edit")
        assert screen.state.has_unsaved_changes
        assert _field_text(field) == typed


async def test_escape_clears_marks_with_a_toast(
    mock_app_instance, volume_348, monkeypatch
):
    """Spec 4.5 rung 9 (RP-039): Escape in the list clears the kind's marks
    and says how many, in words that count; focus stays on the list. New
    with B3: on dev Escape cleared them silently."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        item_list = screen.query_one(RoleplayItemList)
        notices = _record_notices(monkeypatch, screen)
        for count, toast in ((2, "2 marks cleared"), (1, "1 mark cleared")):
            await _mark_rows(pilot, screen, visible_item_ids(screen)[1 : 1 + count])
            assert len(screen._marked_rows) == count
            await pilot.press("escape")
            await settle(pilot)
            assert screen._marked_rows == ()
            assert notices[-1] == toast
            assert screen.focused is item_list


@pytest.mark.parametrize("start", ["#personas-library-rows", "#personas-library-sort"])
async def test_escape_from_the_list_focuses_the_active_kind_chip(
    mock_app_instance, volume_348, start
):
    """Rung 10 on today's layout (the strip stands in for B6's rail): with no
    search and no marks, Escape from the list or a toolbar button goes to the
    active kind's chip, where the kind keys act (O2). On dev it did nothing."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        assert await pilot.click("#personas-mode-lore")
        await settle(pilot)
        screen.query_one(start).focus()
        await pilot.pause()
        await pilot.press("escape")
        await pilot.pause()
        assert screen.focused is screen.query_one("#personas-mode-lore")


async def test_escape_on_a_chip_does_nothing(mock_app_instance, volume_348):
    """Rung 11: on a chip Escape runs nothing; check_action is False, so the
    key falls through (no app binding takes it) and focus, kind and screen
    stay."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        await _mark_rows(pilot, screen, visible_item_ids(screen)[1:2])
        chip = screen.query_one("#personas-mode-characters")
        chip.focus()
        await pilot.pause()
        assert screen.check_action("roleplay_escape", ()) is False
        await pilot.press("escape")
        await settle(pilot)
        assert pilot.app.screen is screen and screen.focused is chip
        assert len(screen._marked_rows) == 1
        assert screen.state.active_mode == "characters"


async def test_a_fast_escape_then_letter_burst_never_switches_kind(
    mock_app_instance, volume_348
):
    """Review focus 1: Escape is not a priority binding (Input and TextArea
    let it bubble, so the editors' fields reach the ladder), so in a burst
    faster than the event loop the next letter reaches the field Escape is
    leaving. The accepted failure is that letter typed into the field; the
    kind never switches. ``pilot.press`` drains the loop between keys and
    cannot show this (lessons-textual), so the keys are posted with no awaits."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        app = pilot.app
        screen = app.screen
        search = screen.query_one("#personas-library-search", Input)
        search.focus()
        await pilot.pause()
        for key, character in (("escape", None), ("l", "l")):
            event = events.Key(key, character)
            event.set_sender(app)
            app._driver.send_message(event)
        await settle(pilot)
        await settle(pilot)
        assert screen.state.active_mode == "characters"
        assert search.value in ("", "l")


@pytest.mark.parametrize("layout", ["collapsed", "60x24"])
async def test_escape_to_the_list_shows_a_hidden_items_pane_first(
    mock_app_instance, volume_348, layout
):
    """Rung 7 and I1: Escape from a work-pane button goes to the list. Where
    the layout hides the items pane (collapsed, or the one-pane layout at 60
    columns), the pane shows first, so focus never lands on a hidden list.
    On dev Escape on a work-pane button did nothing."""
    size = (60, 24) if layout == "60x24" else SIZE
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=size, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        pane = screen.query_one("#personas-library-pane")
        item_list = screen.query_one(RoleplayItemList)
        if layout == "collapsed":
            assert await pilot.click("#personas-library-rail-collapse")
            await wait_until(pilot, lambda: not pane.display, what="collapsed")
        toggle = screen.query_one("#personas-preview-toggle")
        toggle.focus()
        await settle(pilot)
        assert not pane.display and screen.focused is toggle
        await pilot.press("escape")
        await wait_until(pilot, lambda: screen.focused is item_list, what="the list")
        await settle(pilot)
        assert pane.display and item_list in screen.focus_chain
        assert screen.focused is item_list


async def test_escape_in_a_work_field_lands_on_a_control_of_its_body(
    mock_app_instance, volume_348
):
    """Rung 3 for a work-pane field with no named exit (Library's rule): focus
    goes to the first control of the field's body that is neither a text
    field nor one that leaves Roleplay (the preview pane's own controls), so
    the next letter is never typed and never leaves. On dev Escape in the
    preview input did nothing."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(160, 45), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        assert await pilot.click("#personas-preview-toggle")
        preview_input = screen.query_one("#personas-preview-input", Input)
        await wait_until(
            pilot, lambda: preview_input in screen.focus_chain, what="the preview"
        )
        preview_input.focus()
        await pilot.pause()
        await pilot.press("escape")
        await pilot.pause()
        focused = screen.focused
        pane = screen.query_one("#personas-preview-pane")
        assert focused is not None and pane in focused.ancestors, focused
        assert not isinstance(focused, (Input, TextArea)), focused
        assert not frame_state.leaves_screen(focused.id, focused.classes), focused
        assert focused in screen.focus_chain


# ---- Frame slice B3: the footer follows focus (spec 4.8; AC#3, the slice gates) ----


def _record_started_workers(app) -> list:
    """Every worker the app starts from now on (a pass-through ``add_worker``
    spy, as ``test_console_row_menu_action_sweep``: Textual drops a finished
    worker from ``app.workers`` at once, so looking there afterwards misses
    a fast one)."""
    started: list = []
    register = app.workers.add_worker

    def add_worker(worker, start=True, exclusive=True):
        started.append(worker)
        return register(worker, start=start, exclusive=exclusive)

    app.workers.add_worker = add_worker
    return started


async def _lore_book_shown(pilot, screen, db) -> str:
    """One lore book in Lore books, its row on screen; returns its option id."""
    from tldw_chatbook.Character_Chat.world_book_manager import WorldBookManager

    book = f"lore:{WorldBookManager(db).create_world_book('Codex Arcana')}"
    assert await pilot.click("#personas-mode-lore")
    await wait_until(pilot, lambda: book in visible_item_ids(screen), what="lore")
    await settle(pilot)
    return book


async def test_a_focus_change_recomposes_nothing_and_starts_no_worker(
    mock_app_instance, volume_348, work
):
    """The slice gate (spec 4.8 item 4): moving focus (list and search box,
    five Tabs, F6, one editor field to another) only re-projects the footer:
    0 recomposes, 0 mounts, 0 workers. The readiness poll is paused, so its
    0.25 s tick cannot start work inside the window. Positive control: a
    kind switch, measured by the same spy, starts the list's workers."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(160, 45), character_db=volume_348
    ) as pilot:
        app = pilot.app
        screen = app.screen
        await _open_editor(pilot, screen, "character")
        item_list = screen.query_one(RoleplayItemList)
        search = screen.query_one("#personas-library-search", Input)
        description = screen.query_one("#personas-char-editor-description")
        personality = screen.query_one("#personas-char-editor-personality")
        item_list.focus()
        await settle(pilot)
        screen._console_readiness_poll_timer.pause()
        started = _record_started_workers(app)
        work.armed = True
        for widget in (search, item_list):
            widget.focus()
            await pilot.pause()
        await pilot.press(*["tab"] * 5, "f6")
        for widget in (description, personality):
            widget.focus()
            await pilot.pause()
        await settle(pilot)
        work.armed = False
        assert (work.recomposes, work.mounts) == (0, 0)
        assert [worker.name for worker in started] == []
        screen._console_readiness_poll_timer.resume()
        item_list.focus()
        await pilot.pause()
        await pilot.press("l")
        await wait_until(
            pilot, lambda: screen.state.active_mode == "lore", what="Lore books"
        )
        await settle(pilot)
        assert started, "the spy saw no worker of a kind switch"


async def test_the_footer_is_pushed_only_when_it_changes(mock_app_instance, volume_348):
    """Spec 4.8 item 4: ``set_shortcut_context`` re-renders and reflows the
    footer on every call, so a focus move that keeps the context (one Edit
    field to the next) pushes nothing, and one that changes it (to Save)
    pushes once."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(160, 45), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        await _open_editor(pilot, screen, "character")
        screen.query_one("#personas-char-editor-description").focus()
        await settle(pilot)
        screen._console_readiness_poll_timer.pause()
        footer = screen.query_one(AppFooterStatus)
        pushes: list[str] = []
        push = footer.set_shortcut_context

        def record(context):
            pushes.append(context.render())
            return push(context)

        footer.set_shortcut_context = record
        screen.query_one("#personas-char-editor-personality").focus()
        await settle(pilot)
        assert pushes == []
        screen.query_one("#personas-char-editor-save", Button).focus()
        await settle(pilot)
        assert pushes == ["ctrl+s save | enter save | esc cancel edit | F6 next pane"]


async def test_the_footer_follows_a_search_that_stops_matching(
    mock_app_instance, volume_348
):
    """I3 (spec 4.8): in the search box the Escape chip names the rung that
    will run, ``esc leave field`` while rows match and ``esc clear search``
    once the list says nothing matches (owner decision D9). The footer
    changes when the rows land, with focus still in the box."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        footer = screen.query_one(AppFooterStatus)
        search = screen.query_one("#personas-library-search", Input)
        search.focus()
        await settle(pilot)
        assert "esc leave field" in footer.shortcut_text
        await _search_settled(pilot, screen, "zzqx")
        assert "esc clear search" in footer.shortcut_text
        await _search_settled(pilot, screen, "")
        assert "esc leave field" in footer.shortcut_text
        assert screen.focused is search


async def test_the_mark_chip_follows_the_cursor(mock_app_instance, volume_348):
    """Spec 4.6, 4.8: ``m`` marks the cursor row or unmarks a marked one, and
    the chip says which as the cursor moves, with focus staying on the list
    (a cursor move is no focus change)."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        footer = screen.query_one(AppFooterStatus)
        await _mark_rows(pilot, screen, visible_item_ids(screen)[1:2])
        lead = "1 marked | del delete 1 marked"
        assert footer.shortcut_text.startswith(f"{lead} | m unmark | ")
        for key, label in (("up", "m mark"), ("down", "m unmark")):
            await pilot.press(key)
            await pilot.pause()
            assert footer.shortcut_text.startswith(f"{lead} | {label} | "), key


async def test_the_footer_names_only_f6_when_focus_leaves_for_nothing(
    mock_app_instance, volume_348
):
    """A control that disables or hides itself drops focus to nothing
    (lessons-textual TASK-34100.14); no key but F6 acts then, so the footer
    stops naming the list's keys at once."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        footer = screen.query_one(AppFooterStatus)
        assert footer.shortcut_text.startswith("enter open | ")
        screen.set_focus(None)
        await pilot.pause()
        assert footer.shortcut_text.startswith("F6 next pane | ")


async def _footer_context_l0(pilot, screen, db) -> None:
    screen.query_one(RoleplayItemList).focus()


async def _footer_context_l3(pilot, screen, db) -> None:
    item_list = screen.query_one(RoleplayItemList)
    name = item_list.row(visible_item_ids(screen)[0]).name
    await _search_settled(pilot, screen, name[:6])
    item_list.focus()
    await pilot.pause()
    await pilot.press("down")


async def _footer_context_l4(pilot, screen, db) -> None:
    await _mark_rows(pilot, screen, visible_item_ids(screen)[1:3])


async def _footer_context_l5(pilot, screen, db) -> None:
    book = await _lore_book_shown(pilot, screen, db)
    screen.query_one(RoleplayItemList).focus()
    await select_roleplay_item(pilot, screen, book, load=False)


async def _footer_context_nav(pilot, screen, db) -> None:
    screen.query_one("#personas-mode-personas").focus()


async def _footer_context_t1(pilot, screen, db) -> None:
    await _open_editor(pilot, screen, "character")
    screen.query_one("#personas-char-editor-description").focus()


async def _footer_context_t2(pilot, screen, db) -> None:
    screen.query_one("#personas-library-search").focus()


async def _footer_context_work_btn(pilot, screen, db) -> None:
    screen.query_one("#personas-preview-toggle").focus()


async def _footer_context_wlist(pilot, screen, db) -> None:
    screen.query_one("#personas-conversations-list").focus()


async def _footer_context_entries(pilot, screen, db) -> None:
    book = await _lore_book_shown(pilot, screen, db)
    await select_roleplay_item(pilot, screen, book)
    await wait_until(
        pilot,
        lambda: bool(screen.query("#personas-lore-entries-table")),
        what="the entries table",
    )
    entries = screen.query_one("#personas-lore-entries-table")
    await wait_until(pilot, lambda: entries in screen.focus_chain, what="entries")
    entries.focus()


_FOOTER_CONTEXTS = {
    "L0": ("LIST", _footer_context_l0),
    "L3": ("LIST", _footer_context_l3),
    "L4": ("LIST", _footer_context_l4),
    "L5": ("LIST", _footer_context_l5),
    "NAV": ("NAV", _footer_context_nav),
    "T1": ("WORK_TEXT", _footer_context_t1),
    "T2": ("LIST_TEXT", _footer_context_t2),
    "WORK_BTN": ("WORK_BTN", _footer_context_work_btn),
    "WLIST": ("WLIST", _footer_context_wlist),
    "ENTRIES": ("ENTRIES", _footer_context_entries),
}
#: A chip's keys besides the key table's rows.
_CHIP_BINDING_KEYS = {"esc": ("escape",), "enter": ("enter",), "ctrl+s": ("ctrl+s",)}


@pytest.mark.parametrize("context_name", list(_FOOTER_CONTEXTS))
async def test_advertised_keys_are_armed_in_the_focus_they_show_in(
    mock_app_instance, volume_348, context_name
):
    """AC#3, I4: every key the footer shows where focus is runs there. The
    footer the screen pushed on the focus move is the projection's, and each
    chip's keys are active bindings on the focused chain with check_action
    True (the kind chip: every kind but the active one's letter), bound to
    the action the key table names."""
    from textual.actions import parse

    expected_ctx, arrange = _FOOTER_CONTEXTS[context_name]
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(160, 45), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        await arrange(pilot, screen, volume_348)
        await settle(pilot)
        facts = screen._focus_facts()
        assert frame_state.focus_context(facts, screen._key_layout()) == expected_ctx
        context = screen._shortcut_context()
        footer = screen.query_one(AppFooterStatus)
        assert footer.shortcut_text.startswith(context.render())
        letters = zip(
            personas_screen_module.MODE_CHIP_ORDER,
            personas_screen_module.MODE_HOTKEYS,
            strict=True,
        )
        own_letter = dict(letters)[screen.state.active_mode]
        rows = {row.chip: row for row in frame_state.KEY_TABLE}
        active = screen.active_bindings
        checked = 0
        for action in context.actions:
            if not action.key:
                continue
            row = rows.get(action.key)
            keys = row.keys if row is not None else _CHIP_BINDING_KEYS[action.key]
            for key in keys:
                if row is not None and row.key == "kind" and key == own_letter:
                    continue
                assert key in active and active[key].enabled, (action, key)
                if row is not None:
                    assert parse(active[key].binding.action)[1] in row.actions
                checked += 1
        assert checked >= 2, context.render()


@pytest.mark.parametrize(
    "field", ["#personas-library-search", "editor field", "#personas-preview-input"]
)
async def test_no_printable_key_is_advertised_while_typing(
    mock_app_instance, volume_348, field
):
    """AC#3 (spec 4.8 item 3): in a text field the footer leads with
    ``typing in field`` and shows only keys a field does not type (enter,
    esc, ctrl+s, F6); the letters wait until Escape leaves the field."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(160, 45), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        if field == "editor field":
            await _open_editor(pilot, screen, "character")
            field = "#personas-char-editor-description"
        elif field == "#personas-preview-input":
            assert await pilot.click("#personas-preview-toggle")
            await wait_until(
                pilot,
                lambda: screen.query_one(field) in screen.focus_chain,
                what="the preview input",
            )
        screen.query_one(field).focus()
        await settle(pilot)
        context = screen._shortcut_context()
        footer = screen.query_one(AppFooterStatus)
        assert footer.shortcut_text.startswith("typing in field | ")
        assert footer.shortcut_text.startswith(context.render())
        keys = {action.key for action in context.actions if action.available}
        assert keys <= {"", "enter", "esc", "ctrl+s", "F6"}, context.render()


async def test_sort_and_space_hints_show_only_with_the_list_focused(
    mock_app_instance, volume_348
):
    """B2a's R-040 gap: ``s`` and ``space`` are the list's own keys, so the
    footer names them only while the list holds focus. On dev ``s sort``
    and ``space toggle`` showed at any focus in their kinds (the search box
    typed the letter, a button ignored it); B3 fixes it."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(160, 45), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        footer = screen.query_one(AppFooterStatus)
        item_list = screen.query_one(RoleplayItemList)
        others = ("#personas-library-search", "#personas-preview-toggle")
        for hint, lore in (("s sort", False), ("space on/off", True)):
            item_list.focus()
            if lore:  # a book under the cursor for space to turn on or off
                book = await _lore_book_shown(pilot, screen, volume_348)
                item_list.focus()
                await select_roleplay_item(pilot, screen, book, load=False)
            await settle(pilot)
            assert hint in footer.shortcut_text
            key = hint.split()[0]
            for selector in others:
                screen.query_one(selector).focus()
                await settle(pilot)
                chips = footer.shortcut_text.split(" | ")
                assert not any(chip.startswith(f"{key} ") for chip in chips), selector


# ---- Frame slice B3: F1 help from the projection (spec 4.9; AC#5; RP-036) ----

#: An F1 key text as the binding keys it names (``F6 / shift+F6``, ``c p d l``).
_HELP_KEY_NAMES = {
    "[": "left_square_bracket",
    "]": "right_square_bracket",
    "esc": "escape",
    "/": "slash",
    "del": "delete",
}
#: The footer contexts the real app reaches (its Lore books read the app's own
#: database, not the test's; the pure sweep covers L5 and ENTRIES).
_F1_CONTEXTS = [name for name in _FOOTER_CONTEXTS if name not in ("L5", "ENTRIES")]


def _help_binding_keys(text: str) -> list[str]:
    tokens = text.replace(" / ", " ").split()
    return [_HELP_KEY_NAMES.get(token, token.lower()) for token in tokens]


def _footer_binding_keys(context) -> set[str]:
    """The binding keys of every key chip in a footer context."""
    rows = {row.chip: row for row in frame_state.KEY_TABLE}
    keys: set[str] = set()
    for action in context.actions:
        if action.key in rows:
            keys.update(rows[action.key].keys)
        elif action.key:
            keys.update(_CHIP_BINDING_KEYS[action.key])
    return keys


async def _open_f1(pilot):
    """F1 in the real app (its binding delegates to the active screen)."""
    from tldw_chatbook.UI.Workbench.help import WorkbenchHelpPanel

    await pilot.press("f1")
    await wait_until(
        pilot,
        lambda: isinstance(pilot.app.screen, WorkbenchHelpPanel),
        what="the help panel",
    )
    return pilot.app.screen


@pytest.mark.parametrize("context_name", _F1_CONTEXTS)
async def test_f1_lists_every_key_the_footer_shows(volume_348, context_name):
    """AC#5 (I4): F1 includes the footer, chips its width drops included.
    On dev F1 was the generic "PersonasScreen Shortcuts" dump of the screen's
    bindings, wherever focus was: it never named the list's m, s or space
    (exists on dev; B3 fixes it)."""
    _, arrange = _FOOTER_CONTEXTS[context_name]
    async with roleplay_full_app(size=(160, 45), character_db=volume_348) as pilot:
        screen = pilot.app.screen
        await arrange(pilot, screen, volume_348)
        await settle(pilot)
        footer_keys = _footer_binding_keys(screen._shortcut_context())
        panel = await _open_f1(pilot)
        groups = panel.state.shortcut_groups
        texts = [text for _, rows in groups for text, _ in rows]
        help_keys = {key for text in texts for key in _help_binding_keys(text)}
        assert footer_keys and footer_keys <= help_keys, footer_keys - help_keys
        assert panel.state.title.startswith("Roleplay keys — ")


@pytest.mark.parametrize("context_name", ["L0", "L4", "NAV", "T1", "T2", "WLIST"])
async def test_every_f1_key_row_passes_check_action_where_f1_opened(
    volume_348, context_name
):
    """Spec 4.9 "truthful": every key F1 lists is an active binding with
    check_action True in the focus F1 was opened from (the kind row: every
    kind but the active one's letter). The Escape ladder is prose in the
    notes, so a chip, where Escape does nothing, lists no Escape key."""
    _, arrange = _FOOTER_CONTEXTS[context_name]
    async with roleplay_full_app(size=(160, 45), character_db=volume_348) as pilot:
        screen = pilot.app.screen
        await arrange(pilot, screen, volume_348)
        await settle(pilot)
        active = screen.active_bindings
        letters = zip(
            personas_screen_module.MODE_CHIP_ORDER,
            personas_screen_module.MODE_HOTKEYS,
            strict=True,
        )
        own_letter = dict(letters)[screen.state.active_mode]
        panel = await _open_f1(pilot)
        groups = panel.state.shortcut_groups
        rows = [row for _, group in groups for row in group] + [*panel.state.shortcuts]
        assert rows
        for text, label in rows:
            for key in _help_binding_keys(text):
                if key == own_letter and text == "c p d l":
                    continue
                assert key in active and active[key].enabled, (text, label, key)


@pytest.mark.parametrize("opener", ["#personas-library-rows", "editor field"])
async def test_f1_opens_and_escape_closes_with_focus_back_on_the_opener(
    volume_348, opener
):
    """Rung 0: the help panel owns Escape (and F1 closes it too); closing it
    puts focus back where F1 was pressed, on Roleplay. The real app: its F1
    binding delegates to the screen's ``action_show_workbench_help``."""
    async with roleplay_full_app(size=(160, 45), character_db=volume_348) as pilot:
        screen = pilot.app.screen
        if opener == "editor field":
            await _open_editor(pilot, screen, "character")
            opener = "#personas-char-editor-description"
        widget = screen.query_one(opener)
        widget.focus()
        await settle(pilot)
        for close in ("escape", "f1"):
            await _open_f1(pilot)
            await pilot.press(close)
            await wait_until(pilot, lambda: pilot.app.screen is screen, what="Roleplay")
            await settle(pilot)
            assert screen.focused is widget, close
            assert screen._edit_mode == ("edit" if "editor" in opener else "view")


# ---- Frame slice B3: Ctrl+S presses the visible Save (spec 4.6; AC#7; O1, R1) ----

#: The state chip of a Ctrl+S press that saves nothing (spec 4.8 L6).
_NOTHING_TO_SAVE = "ctrl+s: nothing to save here"
#: Per editor: (its field, its Save, its Cancel).
_SAVE_CONTROLS = {
    "character": (
        "#personas-char-editor-description",
        "#personas-char-editor-save",
        "#personas-char-editor-cancel",
    ),
    "persona": (
        "#personas-editor-name",
        "#personas-editor-save",
        "#personas-editor-cancel",
    ),
}


def _record_presses(monkeypatch, button: Button) -> list[str]:
    """Each press of ``button`` (its id), instead of running its save."""
    presses: list[str] = []
    monkeypatch.setattr(button, "press", lambda: presses.append(button.id) or button)
    return presses


@pytest.mark.parametrize("start", ["field", "Save", "Cancel"])
@pytest.mark.parametrize("editor", list(_SAVE_CONTROLS))
async def test_ctrl_s_presses_the_visible_save_from_a_field_and_from_an_editor_button(
    mock_app_instance, volume_348, monkeypatch, editor, start
):
    """AC#7 (O1): in character and persona Edit, Ctrl+S presses that editor's
    visible Save, the same path as a click, from a field and from a button
    of the editor; the footer names it there (``ctrl+s save``)."""
    service, _ = _persona_service(_personas(3))
    mock_app_instance.character_persona_scope_service = service
    field_id, save_id, cancel_id = _SAVE_CONTROLS[editor]
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(160, 45), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        await _open_editor(pilot, screen, editor)
        save = screen.query_one(save_id, Button)
        presses = _record_presses(monkeypatch, save)
        target = {"field": field_id, "Save": save_id, "Cancel": cancel_id}[start]
        screen.query_one(target).focus()
        await settle(pilot)
        footer = screen.query_one(AppFooterStatus)
        assert "ctrl+s save" in footer.shortcut_text
        await pilot.press("ctrl+s")
        await settle(pilot)
        assert presses == [save.id]
        assert _NOTHING_TO_SAVE not in footer.shortcut_text


@pytest.mark.parametrize("start", ["list", "mode chip", "card"])
async def test_ctrl_s_elsewhere_saves_nothing_is_not_advertised_and_says_so(
    mock_app_instance, volume_348, monkeypatch, start
):
    """AC#7 (O1, spec 4.8 L6): from the list or a kind chip while an Edit is
    open, and from a read view, Ctrl+S presses no Save, the footer never
    names it there, and the press leads the footer with
    ``ctrl+s: nothing to save here``. On dev Ctrl+S pressed the open
    editor's Save from any focus (exists on dev; B3 fixes it)."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(160, 45), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        await _open_editor(pilot, screen, "character")
        presses = _record_presses(
            monkeypatch, screen.query_one("#personas-char-editor-save", Button)
        )
        if start == "card":
            await pilot.press("escape", "escape")  # leave the field, cancel
            await wait_until(pilot, lambda: screen._edit_mode == "view", what="view")
        selector = {
            "list": "#personas-library-rows",
            "mode chip": "#personas-mode-lore",
            "card": "#personas-card-edit-character",
        }[start]
        screen.query_one(selector).focus()
        await settle(pilot)
        footer = screen.query_one(AppFooterStatus)
        assert "ctrl+s" not in footer.shortcut_text
        await pilot.press("ctrl+s")
        await settle(pilot)
        assert presses == []
        assert footer.shortcut_text.startswith(f"{_NOTHING_TO_SAVE} | ")


async def test_ctrl_s_never_presses_a_save_whose_container_is_hidden(
    mock_app_instance, volume_348, monkeypatch
):
    """Spec 4.6: ``Button.press`` checks only the button's own display, so
    Ctrl+S walks every container up to the editor view; a Save whose toolbar
    is hidden is never pressed, and the press says so."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(160, 45), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        await _open_editor(pilot, screen, "character")
        save = screen.query_one("#personas-char-editor-save", Button)
        presses = _record_presses(monkeypatch, save)
        screen.query_one("#personas-char-editor-description").focus()
        await settle(pilot)
        save.parent.display = False
        await settle(pilot)
        assert save.display
        await pilot.press("ctrl+s")
        await settle(pilot)
        assert presses == []
        footer = screen.query_one(AppFooterStatus)
        assert footer.shortcut_text.startswith(f"{_NOTHING_TO_SAVE} | ")


async def test_the_stray_chip_survives_its_own_key_and_clears_on_the_next(
    mock_app_instance, volume_348
):
    """Spec 4.8 L6: the state chip shows from the stray press itself and ends
    at the next key or focus move."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        footer = screen.query_one(AppFooterStatus)
        chip = f"{_NOTHING_TO_SAVE} | "
        for leave in ("down", "focus"):
            await pilot.press("ctrl+s")
            await pilot.pause()
            assert footer.shortcut_text.startswith(chip), leave
            if leave == "down":
                await pilot.press("down")
            else:
                screen.query_one("#personas-library-sort").focus()
            await pilot.pause()
            assert not footer.shortcut_text.startswith(chip), leave
            screen.query_one(RoleplayItemList).focus()
            await pilot.pause()


async def test_save_and_continue_saves_the_form_with_focus_on_the_list(
    mock_app_instance, volume_348
):
    """R1: the leave guard's "Save and continue" saves the open editor
    whatever holds focus, through its own unbound save worker; only the Ctrl+S
    key is focus-scoped (O1)."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(160, 45), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        await _open_editor(pilot, screen, "character")
        character_id = int(screen.state.selected_entity_id)
        name = screen.query_one("#personas-char-editor-name", Input)
        name.value = "Saved From The Guard"
        await wait_until(
            pilot, lambda: screen.state.has_unsaved_changes, what="the dirty draft"
        )
        screen.query_one(RoleplayItemList).focus()
        await settle(pilot)
        decision = screen.run_worker(
            screen.confirm_navigation(), group="test-roleplay-save-navigation"
        )
        await wait_until(
            pilot,
            lambda: _laid_out(pilot.app.screen, "#roleplay-draft-save-continue"),
            what="the leave guard",
        )
        assert await pilot.click("#roleplay-draft-save-continue")
        assert await asyncio.wait_for(decision.wait(), 10) is True
        await settle(pilot)
        card = volume_348.get_character_card_by_id(character_id)
        assert card is not None and card["name"] == "Saved From The Guard"
        assert screen.state.has_unsaved_changes is False
