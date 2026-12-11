"""Roleplay journeys, one test per journey a frame slice touches (spec 5.7.3).

From frame slice B1: Edit -> type -> the header's unsaved chip appears ->
Ctrl+S -> the chip goes (B1 AC#5). Under both styled tiers, driven like a
user: a click on the card's Edit, keystrokes, Ctrl+S. Since frame slice B2a
both tiers run on a real temporary ChaChaNotes, so the journey ends by
reading the save back.

From frame slice B2a: J1 fast, ``/ isolde ⏎ ⏎ o`` (spec 1.6, 5.7.3), as a
passing prefix test of the steps delivered so far plus a strict
``xfail(raises=NotYetDelivered)`` full-journey test (RC-7). Frame slice B3
binds ``/``, and ``o`` is B5c's; Ctrl+F stays a prefix of its own (spec 0.4
keeps ``Ctrl+F > name > Enter > Enter``). Later slices add J1-J4.

From frame slice B2b: J1, import a PNG card and chat with it (spec 5.7.3), the
same way: a passing prefix (Import, the one picker, the card selected and
loaded, read back from the database) and a strict full-journey test whose
Chat now step is B5b-2's and whose provider request is B5c's.
"""

from __future__ import annotations

import pytest
from textual.widgets import Button, Static, TextArea

import tldw_chatbook.app  # noqa: F401  -- collection-time import (lessons-testing-evidence: Tests/UI RecoveryRequired at setup)
import tldw_chatbook.UI.CCP_Modules.ccp_character_handler as character_handler_module
import tldw_chatbook.UI.Persona_Modules.roleplay_frame_state as frame_state
from Tests.UI.roleplay_frame_harness import (
    ISOLDE,
    NotYetDelivered,
    fake_file_picker,
    highlighted_item_id,
    item_at,
    laid_out,
    not_yet_delivered,
    open_styled_roleplay,
    open_volume_db,
    painted_rows,
    roleplay_full_app,
    select_roleplay_item,
    settle,
    styled_tiers,
    visible_item_ids,
    volume_db_path,
    wait_until,
)
from Tests.UI.roleplay_import_fixtures import png_card_bytes
from tldw_chatbook.Chat.provider_readiness import provider_config_key
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.state.settings_config_models import SettingsCategoryId
from tldw_chatbook.UI.Navigation.character_conversation_navigation import (
    RoleplayDraftNavigationDialog,
)
from tldw_chatbook.UI.Navigation.main_navigation import (
    MainNavigationBar,
    NavigateToScreen,
    NavigationButton,
)
from tldw_chatbook.UI.Screens.personas_screen import PersonasScreen
from tldw_chatbook.UI.Workbench.help import WorkbenchHelpPanel
from tldw_chatbook.UI.Workbench.workbench_widgets import FittedText
from tldw_chatbook.Widgets.AppFooterStatus import AppFooterStatus

pytestmark = [pytest.mark.bootstrap_profile, pytest.mark.asyncio]


@styled_tiers
async def test_editing_shows_the_unsaved_chip_and_saving_clears_it(
    styled_tier, mock_app_instance, tmp_path
):
    """B1 AC#5 on a real database (frame slice B2a carry-over): Edit, type,
    the chip shows, Ctrl+S, the chip goes; after the editor closes and the
    character loads again, the card shows the saved description, read back
    from the database."""
    db = CharactersRAGDB(tmp_path / "journey.db", "roleplay-journey")
    # "Abel ..." sorts before the built-in "Default Assistant", so the
    # first-paint auto-selection (F-031) loads it without a click.
    char_id = db.add_character_card({"name": "Abel Detective", "description": "Noir"})
    try:
        async with open_styled_roleplay(
            styled_tier, mock_app_instance, size=(120, 36), character_db=db
        ) as pilot:
            screen = pilot.app.screen
            chip = screen.query_one("#personas-header-unsaved", FittedText)
            item = screen.query_one("#personas-header-item", FittedText)
            await wait_until(
                pilot,
                lambda: screen.state.selected_entity_id == str(char_id),
                what="the auto-selected character",
            )
            assert not chip.display

            assert await pilot.click("#personas-card-edit-character")
            await wait_until(pilot, lambda: screen._edit_mode == "edit", what="Edit")
            assert item.value == ("Abel Detective", True)
            assert not chip.display  # opening the editor is not an edit

            screen.query_one("#personas-char-editor-description", TextArea).focus()
            await pilot.pause()
            await pilot.press("x")
            await wait_until(pilot, lambda: chip.display, what="the unsaved chip")
            assert chip.value == "Unsaved changes"

            await pilot.press("ctrl+s")
            await settle(pilot)
            await wait_until(pilot, lambda: not chip.display, what="the chip to go")
            assert screen._edit_mode == "edit"  # save-in-place keeps the editor
            # Save -> reload: leave the editor and load the character again
            # through the screen's own select path (the one a row click takes),
            # which re-reads the record from the database. The card shows the
            # edit, and the database holds it. Frame slice B3 (spec 4.5): the
            # first Escape leaves the field for Cancel, the second closes the
            # saved (clean) editor.
            await pilot.press("escape", "escape")
            await wait_until(
                pilot, lambda: screen._edit_mode == "view", what="the card"
            )
            await screen._select_character(str(char_id), "Abel Detective")
            await settle(pilot)
            card = str(screen.query_one("#personas-character-card-description").content)
            saved = character_handler_module.fetch_character_by_id(db, char_id)
            assert "x" in card and card == f"Description: {saved['description']}"
            assert "x" in saved["description"] and saved["description"] != "Noir"
            assert db.get_character_card_by_id(char_id)["version"] > 1
    finally:
        db.close_connection()


# ---- J1 fast: find an existing card (frame slice B2a; spec 1.6, 5.7.3) ----


@pytest.fixture
def volume_348(tmp_path_factory, tmp_path):
    db = open_volume_db(tmp_path, volume_db_path(tmp_path_factory, 348))
    yield db
    db.close_connection()


async def _start_on_another_card(pilot, db) -> str:
    """Load ``Character 0100`` first, so the find must move the cursor and the
    selection: Isolde is row 0 of the name-sorted list, which the first-paint
    auto-selection (F-031) may already have loaded."""
    screen = pilot.app.screen
    other = str(db.get_character_card_by_name("Character 0100")["id"])
    await select_roleplay_item(pilot, screen, f"character:{other}")
    await wait_until(
        pilot,
        lambda: screen.state.selected_entity_id == other,
        what="Character 0100 loaded",
    )
    await settle(pilot)
    assert highlighted_item_id(screen) == f"character:{other}"
    return other


async def test_j1_fast_prefix_ctrl_f_isolde_enter_enter_opens_the_card(volume_348):
    """B2a AC#3 on the 348-character volume profile, on the real app: four
    keystrokes with no waits between them open Isolde's card. Ctrl+F opens
    the same search box as ``/`` (spec 0.4)."""
    isolde = str(volume_348.get_character_card_by_name(ISOLDE)["id"])
    async with roleplay_full_app(size=(120, 36), character_db=volume_348) as pilot:
        screen = pilot.app.screen
        await _start_on_another_card(pilot, volume_348)
        await pilot.press("ctrl+f", *"isolde", "enter", "enter")
        await wait_until(
            pilot,
            lambda: screen.state.selected_entity_id == isolde,
            what="Isolde's card",
        )
        await settle(pilot)
        card_name = screen.query_one("#personas-character-card-name", Static)
        assert str(card_name.render()) == f"Name: {ISOLDE}"
        pane = screen.query_one("#personas-library-pane")
        assert str(pane.border_title) == "Characters 1 of 349"
        assert highlighted_item_id(screen) == f"character:{isolde}"


async def test_j1_fast_prefix_slash_isolde_enter_enter_opens_the_card(volume_348):
    """AC#6 (spec 1.6), keyboard only from the arrival focus: ``/`` moves
    from the list to the items search, ``isolde`` types there, the first
    Enter goes to the list and the second opens Isolde's card. On dev ``/``
    was unbound; B3 binds it."""
    isolde = str(volume_348.get_character_card_by_name(ISOLDE)["id"])
    async with roleplay_full_app(size=(120, 36), character_db=volume_348) as pilot:
        screen = pilot.app.screen
        await _start_on_another_card(pilot, volume_348)
        assert screen.focused is screen.query_one("#personas-library-rows")
        await pilot.press("slash", *"isolde", "enter", "enter")
        await wait_until(
            pilot,
            lambda: screen.state.selected_entity_id == isolde,
            what="Isolde's card",
        )
        await settle(pilot)
        card_name = screen.query_one("#personas-character-card-name", Static)
        assert str(card_name.render()) == f"Name: {ISOLDE}"
        assert screen.query_one("#personas-library-search").value == "isolde"
        assert highlighted_item_id(screen) == f"character:{isolde}"


@pytest.mark.xfail(
    strict=True,
    raises=NotYetDelivered,
    reason="J1 fast: o is frame slice B5c's key",
)
async def test_j1_fast_full_journey_slash_isolde_enter_enter_o(volume_348):
    """``/ isolde ⏎ ⏎ o``: the card opens and ``o`` starts its chat (spec 1.6).
    Every undelivered step raises ``NotYetDelivered``; the slice that delivers
    a step replaces its raise with the step. From frame slice B3 the ``/``
    step runs from the arrival focus."""
    isolde = str(volume_348.get_character_card_by_name(ISOLDE)["id"])
    async with roleplay_full_app(size=(120, 36), character_db=volume_348) as pilot:
        screen = pilot.app.screen
        await _start_on_another_card(pilot, volume_348)
        await pilot.press("slash", *"isolde", "enter", "enter")
        await wait_until(
            pilot,
            lambda: screen.state.selected_entity_id == isolde,
            what="Isolde's card",
        )
        not_yet_delivered("o on the loaded row starts a Console chat", "B5c")


# ---- J1: import a PNG card, then chat with it (frame slice B2b; spec 5.7.3) ----

#: The PNG fixture's card name (Tests/UI/roleplay_import_fixtures.py).
J1_CARD = "Wren Halloway"


@pytest.fixture
def j1_db(tmp_path):
    """A file-backed ChaChaNotes with one character (the list needs a first row)."""
    db = CharactersRAGDB(tmp_path / "j1.db", "roleplay-journey-j1")
    db.add_character_card({"name": "Abel Host", "description": "seed"})
    yield db
    db.close_connection()


async def _import_the_png_card(pilot, monkeypatch, tmp_path) -> str:
    """Import (the one picker answers with a PNG card), then wait for it to load.

    Returns:
        The imported card's option id.
    """
    card = tmp_path / "wren.png"
    card.write_bytes(png_card_bytes())
    fake_file_picker(monkeypatch, card)
    screen = pilot.app.screen
    assert await pilot.click("#personas-library-import")
    await wait_until(
        pilot,
        lambda: screen.state.selected_entity_name == J1_CARD,
        what="the imported card loaded",
    )
    await settle(pilot)
    return f"character:{screen.state.selected_entity_id}"


async def test_j1_prefix_import_a_png_card_selects_and_loads_it(
    j1_db, monkeypatch, tmp_path
):
    """J1's delivered steps on the real app: Import, the PNG card through the
    one picker, then its row is the loaded one (the gutter's loaded glyph),
    its card shows, and the database holds it."""
    async with roleplay_full_app(size=(120, 36), character_db=j1_db) as pilot:
        screen = pilot.app.screen
        option_id = await _import_the_png_card(pilot, monkeypatch, tmp_path)
        row = item_at(screen, option_id)
        assert row.active and row.name == J1_CARD
        prompt = screen.query_one("#personas-library-rows").get_option(option_id).prompt
        assert "▸" in prompt.plain.split(J1_CARD)[0]
        card_name = screen.query_one("#personas-character-card-name", Static)
        assert str(card_name.render()) == f"Name: {J1_CARD}"
        stored = j1_db.get_character_card_by_name(J1_CARD)
        assert stored is not None
        assert option_id == f"character:{stored['id']}"


@pytest.mark.xfail(
    strict=True,
    raises=NotYetDelivered,
    reason="J1: Chat now from the card is frame slice B5b-2's, the request B5c's",
)
async def test_j1_full_journey_import_png_chat_now_provider_received_one_request(
    j1_db, monkeypatch, tmp_path
):
    """Import a PNG card, Chat now, and the provider receives one request
    (spec 5.7.3). Every undelivered step raises ``NotYetDelivered``; the slice
    that delivers a step replaces its raise with the step."""
    async with roleplay_full_app(size=(120, 36), character_db=j1_db) as pilot:
        screen = pilot.app.screen
        await _import_the_png_card(pilot, monkeypatch, tmp_path)
        not_yet_delivered("Chat now from the loaded card", "B5b-2")
        assert await pilot.click("#personas-start-chat")
        not_yet_delivered("the provider received one request", "B5c")
        assert screen.state.selected_entity_name == J1_CARD


# ---- Frame slice B3: arrival on the items list (spec 4.3, AC#1) ----

#: AC#1's two sizes.
b3_sizes = pytest.mark.parametrize(
    "size", [(120, 36), (160, 45)], ids=lambda size: f"{size[0]}x{size[1]}"
)


def _inside_screen_content(widget) -> bool:
    return widget is not None and any(
        ancestor.id == "screen-content" for ancestor in widget.ancestors
    )


@b3_sizes
@pytest.mark.parametrize("entry", ["initial_tab", "ctrl+4"], ids=["initial", "ctrl+4"])
async def test_arrival_focuses_the_items_list(size, entry, volume_348):
    """AC#1, first paint: by either real route, the items list holds focus
    inside the screen's content (on dev the nav bar's first button does)."""
    async with roleplay_full_app(
        size=size, entry=entry, character_db=volume_348
    ) as pilot:
        focused = pilot.app.focused
        assert _inside_screen_content(focused), focused
        assert focused is pilot.app.screen.query_one("#personas-library-rows")


@b3_sizes
async def test_a_library_round_trip_returns_focus_to_the_list(size, volume_348):
    """AC#1, return: Ctrl+3 to the Library, then Ctrl+4 back, lands on the list."""
    async with roleplay_full_app(
        size=size, entry="ctrl+4", character_db=volume_348
    ) as pilot:
        app = pilot.app
        await pilot.press("ctrl+3")
        await wait_until(
            pilot,
            lambda: type(app.screen).__name__ == "LibraryScreen",
            what="the Library",
        )
        await settle(pilot)
        await pilot.press("ctrl+4")
        await wait_until(
            pilot,
            lambda: (
                isinstance(app.screen, PersonasScreen)
                and bool(visible_item_ids(app.screen))
            ),
            what="Roleplay's list again",
        )
        await settle(pilot)
        assert _inside_screen_content(app.focused), app.focused
        assert app.focused is app.screen.query_one("#personas-library-rows")


async def test_arrival_never_swallows_the_next_nav_focus(volume_348):
    """The nav bar's mount settle (task-4024) closes at arrival, so the
    user's first move onto the bar counts as deliberate, not as the
    screen's automatic focus placement."""
    async with roleplay_full_app(
        size=(120, 36), entry="ctrl+4", character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        bar = screen.query_one(MainNavigationBar)
        assert bar._mount_settled is True
        assert bar._settle_after_next_focus is False
        assert bar._deliberate_focus_id is None
        screen.query_one("#nav-home").focus()
        await wait_until(
            pilot,
            lambda: bar._deliberate_focus_id == "nav-home",
            what="nav-home recorded as a deliberate focus",
        )


# ---- Frame slice B3: the Tab region (spec 4.3, AC#2) ----


@b3_sizes
async def test_sixty_tabs_never_reach_a_navigation_button(size, volume_348):
    """AC#2: from arrival, 60 Tabs and then 60 Shift+Tabs stay inside the
    screen's content (on dev Tab walks out through the footer into the nav
    bar). Each press moves focus, and each direction reaches every focusable
    stop in the content: a Tab that does not move, or one that cycles only
    part of the content, passed here before (TASK-33910.65)."""
    async with roleplay_full_app(
        size=size, entry="ctrl+4", character_db=volume_348
    ) as pilot:
        app = pilot.app
        stops = {w for w in app.screen.focus_chain if _inside_screen_content(w)}
        # 30 stops at both sizes today; past 60, 60 presses cannot reach them all.
        assert 1 < len(stops) <= 60, len(stops)
        for key in ("tab", "shift+tab"):
            reached = set()
            for step in range(60):
                before = app.focused
                await pilot.press(key)
                focused = app.focused
                assert not isinstance(focused, NavigationButton), (key, step, focused)
                assert _inside_screen_content(focused), (key, step, focused)
                assert focused is not before, (key, step, focused)
                reached.add(focused)
            assert reached == stops, (key, stops ^ reached)


# ---- Frame slice B3: the Escape ladder never leaves the screen (spec 4.5, I3; AC#2) ----


async def _escape_start(pilot, screen, start: str) -> None:
    """Put focus where a run of Escapes starts."""
    if start == "search":
        screen.query_one("#personas-library-search").focus()
        await pilot.pause()
        await pilot.press(*"Character 00")
        await wait_until(
            pilot,
            lambda: screen.state.search_query == "Character 00",
            what="the search",
        )
    elif start == "editor":
        await wait_until(
            pilot,
            lambda: screen.state.selected_entity_id is not None,
            what="the auto-selected character",
        )
        await settle(pilot)
        assert await pilot.click("#personas-card-edit-character")
        await wait_until(pilot, lambda: screen._edit_mode == "edit", what="Edit")
        await settle(pilot)
        screen.query_one("#personas-char-editor-description").focus()
    elif start == "inspector":
        screen.query_one("#personas-delete").focus()
    elif start == "chip":
        screen.query_one("#personas-mode-characters").focus()
    await settle(pilot)


@pytest.mark.parametrize("start", ["list", "search", "editor", "inspector", "chip"])
async def test_fifteen_escapes_never_leave_the_screen(start, volume_348):
    """AC#2 / I3: from the list, the search box, a clean editor field, an
    Inspector button or a kind chip, 15 Escapes keep the screen stack and the
    screen as they are: each runs the rung that applies (leave the field,
    cancel the clean edit, go to the list, clear the search, the kind chip)
    and then nothing (rung 11)."""
    async with roleplay_full_app(
        size=(160, 45), entry="ctrl+4", character_db=volume_348
    ) as pilot:
        app = pilot.app
        screen = app.screen
        depth = len(app.screen_stack)
        await _escape_start(pilot, screen, start)
        assert _inside_screen_content(app.focused), app.focused
        for step in range(15):
            await pilot.press("escape")
            assert len(app.screen_stack) == depth, (start, step)
            assert app.screen is screen, (start, step, app.screen)
        await settle(pilot)
        assert app.focused is screen.query_one("#personas-mode-characters")
        assert screen._edit_mode == "view" and screen.state.search_query == ""


# ---- Frame slice B3: the header's blocked chip from the keyboard (R11) ----


def _block_chat(screen, monkeypatch) -> None:
    """Show the blocked chip from the screen's own readiness seam, never from
    the process's provider config (test_roleplay_header.py says why)."""
    monkeypatch.setattr(
        screen.preview,
        "console_handoff_readiness",
        lambda: (False, "No chat provider is configured."),
    )
    screen._update_title()


async def _focus_the_blocked_chip(pilot, screen):
    """Shift+Tab from the first kind chip onto the laid-out blocked chip."""
    chip = screen.query_one("#personas-header-blocked")
    await wait_until(
        pilot,
        lambda: chip.display and chip.region.width > 0,
        what="the blocked chip, laid out",
    )
    await settle(pilot)
    screen.query_one("#personas-mode-characters").focus()
    await settle(pilot)
    await pilot.press("shift+tab")
    await settle(pilot)
    assert screen.focused is chip
    return chip


async def _settings_on_the_chat_provider(pilot) -> None:
    """Settings is open on its chat-provider section (TASK-33910.65).

    The section is Settings' ``active_category`` Providers & Models (an
    arrival with no category shows Overview), with its provider form on the
    provider ``chat_defaults`` names: the deep link's provider, the one
    ``console_handoff_readiness`` checks.
    """
    app = pilot.app
    await wait_until(
        pilot,
        lambda: (
            type(app.screen).__name__ == "SettingsScreen"
            and app.screen.active_category
            == SettingsCategoryId.PROVIDERS_MODELS.value
        ),
        what="Settings on Providers & Models",
    )
    await settle(pilot)
    defaults = app.app_config.get("chat_defaults") or {}
    chat_provider = provider_config_key(str(defaults.get("provider") or ""))
    assert chat_provider, defaults  # the test config names a chat provider
    assert app.screen._provider_widget_value() == chat_provider


async def test_enter_on_the_focused_blocked_chip_opens_provider_settings(
    volume_348, monkeypatch
):
    """R11 (AC#15): the header's blocked chip is a Tab stop (Shift+Tab from
    the first kind chip reaches it), shows its focus (``bold underline
    reverse``, hover is ``bold underline``), and Enter on it opens Settings
    on its chat-provider section, as a click does. It is in
    LEAVES_SCREEN_IDS: no F6 target names it, and arrival falls back to the
    active kind's chip before Tab's region walk could start on it. On dev
    (B1's interim) it was click-only; B3 makes it keyboard-reachable. Until
    TASK-33910.65 this test read only the screen name the chip asked for."""
    async with roleplay_full_app(size=(160, 45), character_db=volume_348) as pilot:
        screen = pilot.app.screen
        _block_chat(screen, monkeypatch)
        posted = []
        original = screen.post_message

        def spy(message):
            posted.append(message)
            return original(message)

        monkeypatch.setattr(screen, "post_message", spy)
        chip = await _focus_the_blocked_chip(pilot, screen)
        assert "reverse" in str(chip.styles.text_style)
        # The focus cue is the chip's own text in reverse: the app's `*:focus`
        # outline (core/_reset.tcss) paints over a one-row widget's only line,
        # and the live capture showed a box where the chip's words were.
        region = chip.region
        painted = painted_rows(screen)[region.y][region.x : region.right]
        assert "not ready" in painted, painted
        await pilot.press("enter")
        await wait_until(
            pilot,
            lambda: any(isinstance(m, NavigateToScreen) for m in posted),
            what="the Settings request",
        )
        navigations = [m for m in posted if isinstance(m, NavigateToScreen)]
        assert [m.screen_name for m in navigations] == ["settings"]
        await _settings_on_the_chat_provider(pilot)


async def test_enter_on_the_blocked_chip_with_an_unsaved_edit_asks_before_leaving(
    volume_348, monkeypatch
):
    """R11 with a typed, unsaved edit (TASK-33910.65): Enter on the focused
    blocked chip leaves through app navigation, so the leave guard asks first
    and Settings does not open under it. Stay (Escape) keeps Roleplay, the
    editor, the edit and focus on the chip; Enter again and "Save and
    continue" saves the edit and opens Settings on its chat-provider section.
    test_roleplay_header.py pins a click with a set dirty flag and Stay;
    this is the keyboard route, with a leave."""
    async with roleplay_full_app(size=(160, 45), character_db=volume_348) as pilot:
        app = pilot.app
        screen = app.screen
        _block_chat(screen, monkeypatch)
        await _escape_start(pilot, screen, "editor")
        character_id = int(screen.state.selected_entity_id)
        description = screen.query_one("#personas-char-editor-description", TextArea)
        await pilot.press(*"Kept")
        await wait_until(
            pilot, lambda: screen.state.has_unsaved_changes, what="the dirty draft"
        )
        typed = description.text
        assert "Kept" in typed
        chip = await _focus_the_blocked_chip(pilot, screen)

        await pilot.press("enter")
        await wait_until(
            pilot,
            lambda: (
                isinstance(app.screen, RoleplayDraftNavigationDialog)
                and laid_out(app.screen, "#roleplay-draft-save-continue")
            ),
            what="the leave guard",
        )
        assert app.screen_stack[-2] is screen  # nothing opened under the guard
        await pilot.press("escape")  # Stay
        await wait_until(pilot, lambda: app.screen is screen, what="Stay")
        await settle(pilot)
        assert screen._edit_mode == "edit" and screen.state.has_unsaved_changes
        assert description.text == typed
        assert screen.focused is chip

        await pilot.press("enter")
        await wait_until(
            pilot,
            lambda: (
                isinstance(app.screen, RoleplayDraftNavigationDialog)
                and laid_out(app.screen, "#roleplay-draft-save-continue")
            ),
            what="the leave guard again",
        )
        assert await pilot.click("#roleplay-draft-save-continue")
        await _settings_on_the_chat_provider(pilot)
        saved = volume_348.get_character_card_by_id(character_id)
        assert "Kept" in saved["description"], saved["description"]


# ---- Frame slice B3: a focused kind chip never reads as the active one (RC-10) ----


def _label_style(screen, chip):
    """The painted style of the chip's first label cell (inside its padding)."""
    region = chip.content_region
    return screen.get_style_at(region.x, region.y)


@styled_tiers
async def test_a_focused_chip_never_reads_as_active_and_the_active_chip_shows_focus(
    styled_tier, mock_app_instance, volume_348
):
    """RC-10 (AC#14): the app's ``Button:focus`` paints ``bold underline``,
    the active kind chip's own signature, so on dev a keyboard user on the
    strip saw two chips read as active, and the active chip looked the same
    focused or not. The underline stays the active chip's alone (the Lab
    strip's rule), the active chip shows its focus by ``reverse``, and the
    strip's label reads ``Kind:`` (dev ``Modes:``)."""
    async with open_styled_roleplay(
        styled_tier, mock_app_instance, size=(160, 45), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        chips = list(screen.query(".personas-mode-chip").results(Button))
        active = screen.query_one(f"#personas-mode-{screen.state.active_mode}", Button)
        other = next(chip for chip in chips if chip is not active)
        assert active.has_class("is-active") and not other.has_class("is-active")
        strip = screen.query_one("#personas-mode-strip")
        assert painted_rows(screen)[strip.region.y].lstrip().startswith("Kind:")
        assert screen.focused is not active
        resting = _label_style(screen, active)
        assert resting.bold and resting.underline and not resting.reverse

        other.focus()
        await settle(pilot)
        # The style read is of the chip that holds focus (TASK-33910.65).
        assert screen.focused is other, screen.focused
        focused = _label_style(screen, other)
        assert focused.bold and not focused.underline, focused
        assert not focused.reverse, focused

        active.focus()
        await settle(pilot)
        assert screen.focused is active, screen.focused
        active_focused = _label_style(screen, active)
        assert active_focused.bold and active_focused.underline, active_focused
        assert active_focused.reverse, active_focused
        assert active_focused != resting


# ---- Frame slice B3: the "all jobs" journey (spec 5.7.3; AC#10, AC#2) ----


@b3_sizes
async def test_all_jobs_ctrl4_list_60_tabs_15_escapes_f1_lists_the_footer(
    size, volume_348
):
    """AC#10, keyboard only from Ctrl+4: the items list holds focus inside
    the screen's content; 60 Tabs move through more than one control and
    never reach the nav bar or leave the content; Tab goes on to the list
    (none needed while the chain divides 60); from there 15 Escapes never
    change the screen or the stack and end on the active kind's chip; F1 lists
    every chip the footer shows there (find and non-find keys alike), and
    Escape closes it back onto Roleplay. A passing journey from B3 on (spec
    5.7.3)."""
    async with roleplay_full_app(
        size=size, entry="ctrl+4", character_db=volume_348
    ) as pilot:
        app = pilot.app
        screen = app.screen
        depth = len(app.screen_stack)
        assert _inside_screen_content(app.focused), app.focused
        assert app.focused is screen.query_one("#personas-library-rows")
        visited = set()
        for step in range(60):
            await pilot.press("tab")
            focused = app.focused
            assert not isinstance(focused, NavigationButton), (step, focused)
            assert _inside_screen_content(focused), (step, focused)
            visited.add(focused)
        assert len(visited) > 1, visited
        # Rung 10 runs from the items list. Tab on until the list holds focus
        # again, so this step holds for any chain length: 60 Tabs end on the
        # list only while 60 is a multiple of the chain (30 stops today), and
        # from a kind chip Escape does nothing (rung 11). TASK-33910.65.
        rows = screen.query_one("#personas-library-rows")
        for step in range(len(visited)):
            if app.focused is rows:
                break
            await pilot.press("tab")
            assert _inside_screen_content(app.focused), (step, app.focused)
        assert app.focused is rows, app.focused
        for step in range(15):
            await pilot.press("escape")
            assert len(app.screen_stack) == depth, step
            assert app.screen is screen, (step, app.screen)
        await settle(pilot)
        assert app.focused is screen.query_one("#personas-mode-characters")
        footer = screen.query_one(AppFooterStatus)
        chips = [action for action in footer._context_actions if action.key]
        assert footer._shortcut_source == "personas" and chips
        find = {row.chip: row for row in frame_state.KEY_TABLE if row.group == "find"}
        assert any(chip.key in find for chip in chips), chips
        assert any(chip.key not in find for chip in chips), chips
        await pilot.press("f1")
        await wait_until(
            pilot,
            lambda: isinstance(app.screen, WorkbenchHelpPanel),
            what="the help panel",
        )
        rows = {row for _, group in app.screen.state.shortcut_groups for row in group}
        for chip in chips:
            if chip.key in find:
                row = find[chip.key]
                assert set(row.help or ((row.chip, row.label),)) <= rows, chip
            else:
                assert (chip.key, chip.label) in rows, chip
        await pilot.press("escape")
        await wait_until(pilot, lambda: app.screen is screen, what="Roleplay")
        assert len(app.screen_stack) == depth
        assert _inside_screen_content(app.focused), app.focused


# ---- Frame slice B3: F1 closes inside the screen after its opener hid (spec 4.3, I1) ----


@pytest.mark.parametrize(
    "opener",
    ["#personas-library-rows", "#personas-delete"],
    ids=["items list", "inspector button"],
)
async def test_closing_f1_after_the_opener_hid_lands_inside_the_screen(
    opener, volume_348
):
    """F1 over a resize (spec I1): F1 opened on the items list or an Inspector
    button, then a resize to 60 columns under the help panel hides the
    opener's pane. Closing the panel lands on the narrow arrival target, a
    displayed control inside the screen's content, never on the hidden
    opener, a hidden sibling or None."""
    from tldw_chatbook.UI.Workbench.help import WorkbenchHelpPanel

    async with roleplay_full_app(
        size=(160, 45), entry="ctrl+4", character_db=volume_348
    ) as pilot:
        app = pilot.app
        screen = app.screen
        widget = screen.query_one(opener)
        widget.focus()
        await settle(pilot)
        assert app.focused is widget
        await pilot.press("f1")
        await wait_until(
            pilot,
            lambda: isinstance(app.screen, WorkbenchHelpPanel),
            what="the help panel",
        )
        await pilot.resize_terminal(60, 24)
        await wait_until(
            pilot,
            lambda: widget not in screen.focus_chain,
            what="the opener hidden under the panel",
        )
        await settle(pilot)
        await pilot.press("escape")
        await wait_until(pilot, lambda: app.screen is screen, what="Roleplay")
        await settle(pilot)
        focused = app.focused
        assert focused is not None
        assert focused in screen.focus_chain, focused
        assert _inside_screen_content(focused), focused
        assert focused is screen.arrival_focus_target()
