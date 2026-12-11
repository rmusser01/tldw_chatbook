"""Roleplay frame B3: keyboard foundations on the mounted items list.

Arrival, the letter scope, `/` and Ctrl+F, `n`/`i`, `del`, the F6 stops, the
focus-intent fence, the retired Ctrl+Enter, the Escape ladder, the focus-driven
footer, F1 and Ctrl+S, each on the styled mock tier or the full app with a
DB-seeded Roleplay (spec 4.3-4.9, 4.12; TASK-33910.5). Moved verbatim from
``test_roleplay_item_list_app.py`` (owner decision O5, 2026-11-29): with these
tests that file's admission lane, ``pr-fast-lane-admission-3``, would run past
its 35-minute cap, so they run in ``pr-fast-lane-admission-5``. The fixtures
and helpers both files use stay in that file and are imported from it.
Mounts ``PersonasScreen``: bootstrap profile, admission-sensitive step.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, Mock

import pytest
from textual import events
from textual.screen import ModalScreen
from textual.widgets import Button, Checkbox, Input, Select, Static, TextArea

import tldw_chatbook.app  # noqa: F401  -- collection-time import (lessons-testing-evidence: Tests/UI RecoveryRequired at setup)
import tldw_chatbook.UI.CCP_Modules.ccp_character_handler as character_handler_module
import tldw_chatbook.UI.Persona_Modules.roleplay_frame_state as frame_state
import tldw_chatbook.UI.Screens.personas_screen as personas_screen_module
from Tests.UI.roleplay_frame_harness import (
    ISOLDE,
    StyledRoleplayMockApp,
    fake_file_picker,
    open_styled_roleplay,
    roleplay_full_app,
    seed_mock_characters,
    select_roleplay_item,
    settle,
    start_new,
    visible_item_ids,
    wait_for_chooser,
    wait_until,
)
from Tests.UI.test_roleplay_item_list_app import (
    _KINDS,
    SIZE,
    _dialog_text,
    _lore_book_shown,
    _mark_rows,
    _option_id,
    _persona_service,
    _personas,
    _record_notices,
    _search_settled,
    _seed_every_kind,
    _server_world,
    _show_kind,
    volume_348 as volume_348,  # noqa: PLC0414 - pytest fixture re-export
    work as work,  # noqa: PLC0414 - pytest fixture re-export
)
from Tests.UI.test_personas_dictionaries import (
    PersonasTestApp,
    _enter_dictionaries,
    _select_first,
    fake_dict_service as fake_dict_service,  # noqa: PLC0414 - pytest fixture re-export
    stub_characters as stub_characters,  # noqa: PLC0414 - pytest fixture re-export
)
from Tests.UI.test_personas_lore import (
    LorePersonasTestApp,
    _enter_lore,
    _select_first_lore,
    lore_db as lore_db,  # noqa: PLC0414 - pytest fixture re-export
    seeded_lore_book as seeded_lore_book,  # noqa: PLC0414 - pytest fixture re-export
    stub_characters_lore as stub_characters_lore,  # noqa: PLC0414 - pytest fixture re-export
)
from tldw_chatbook.UI.Navigation.main_navigation import MainNavigationBar
from tldw_chatbook.UI.Screens.personas_screen import PersonasScreen
from tldw_chatbook.Widgets.AppFooterStatus import AppFooterStatus
from tldw_chatbook.Widgets.confirmation_dialog import (
    ConfirmationDialog,
    UnsavedChangesDialog,
)
from tldw_chatbook.Widgets.Persona_Widgets.personas_library_pane import (
    RoleplayItemList,
)

pytestmark = [pytest.mark.bootstrap_profile, pytest.mark.asyncio]


# ---- Frame slice B3: arrival below the three-pane layout (spec 4.3, I1, I2) ----


async def test_narrow_arrival_lands_on_a_displayed_target_outside_leaves(volume_348):
    """At 60x24 the screen shows one stage and hides the items pane, so the
    arrival lands on the shown stage's first F6 target that never leaves
    Roleplay, and the nav bar's mount settle still closes (spec 4.3 "Below 64").
    The one-pane layout shows the work area alone, and with no transcript
    open and the preview collapsed its first F6 target is the preview's
    toggle (TASK-33910.65: the precondition and the landing, named)."""
    async with roleplay_full_app(size=(60, 24), character_db=volume_348) as pilot:
        screen = pilot.app.screen
        shown = {
            pane: bool(screen.query_one(f"#{pane}").display)
            for pane in (
                "personas-library-pane",
                "personas-work-area",
                "personas-inspector-pane",
            )
        }
        assert shown == {
            "personas-library-pane": False,
            "personas-work-area": True,
            "personas-inspector-pane": False,
        }, shown
        focused = screen.focused
        assert focused is not None
        assert focused.id == "personas-preview-toggle", focused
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


class _UnfocusedRoleplayApp(StyledRoleplayMockApp):
    """The styled mock tier with the terminal window unfocused
    (``App.app_focus`` off): Textual then applies no ``AUTO_FOCUS``
    (``Screen._update_auto_focus``), so only the screen's own landing can
    put arrival on the list."""

    def on_mount(self) -> None:
        # Textual runs each class's on_mount along the MRO, this one first,
        # so the app is unfocused before RoleplayMockApp pushes Roleplay.
        self.app_focus = False


async def test_arrival_lands_on_the_list_with_the_terminal_unfocused(
    mock_app_instance, volume_348
):
    """Spec 4.3 (AC#1): Roleplay mounted while the terminal window has no
    focus still lands on the items list. ``AUTO_FOCUS`` does nothing then,
    so the landing is the screen's own (``_land_arrival_focus``, called on
    mount and on resume). On dev Roleplay had neither; B3 adds them."""
    async with open_styled_roleplay(
        "mock",
        mock_app_instance,
        size=SIZE,
        character_db=volume_348,
        app_class=_UnfocusedRoleplayApp,
    ) as pilot:
        app = pilot.app
        screen = app.screen
        assert isinstance(screen, PersonasScreen)
        assert app.app_focus is False
        assert screen.focused is screen.query_one(RoleplayItemList), screen.focused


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


async def _show_the_blocked_chip(pilot, screen, monkeypatch) -> None:
    """No chat provider: the header's blocked chip (Enter opens Settings,
    so it leaves Roleplay) shows and is a Tab stop."""
    monkeypatch.setattr(
        screen.preview,
        "console_handoff_readiness",
        lambda: (False, "No chat provider is configured."),
    )
    screen._update_title()
    chip = screen.query_one("#personas-header-blocked")
    await wait_until(pilot, lambda: chip in screen.focus_chain, what="the chip")


@pytest.mark.parametrize("layout", ["60x24", "both rails collapsed"])
@pytest.mark.parametrize("mode", ["lore", "dictionaries"])
async def test_a_book_kind_with_the_list_hidden_never_tabs_onto_a_leaving_control(
    mock_app_instance, volume_348, monkeypatch, mode, layout
):
    """Spec I1, I2 (R13): Lore books and Chat dictionaries hide the preview,
    so where the layout hides the list (the one-pane layout at 60 columns,
    or both rails collapsed) no F6 stop of a shown stage is in the focus
    chain. Arrival then falls back to the active kind's chip, a navigation
    control that never leaves: the one-pane re-land and Tab from nothing
    land there, never on None or on the blocked chip, whose Enter leaves
    for Settings. New with B3 and fixed by it: the blocked chip is a Tab
    stop only on the B3 branch."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        await _show_the_blocked_chip(pilot, screen, monkeypatch)
        assert await pilot.click(f"#personas-mode-{mode}")
        await wait_until(pilot, lambda: screen.state.active_mode == mode, what=mode)
        await settle(pilot)
        item_list = screen.query_one(RoleplayItemList)
        item_list.focus()
        await settle(pilot)
        if layout == "60x24":
            await pilot.resize_terminal(60, 24)
        else:
            assert await pilot.click("#personas-library-rail-collapse")
            assert await pilot.click("#personas-inspector-rail-collapse")
        await wait_until(
            pilot, lambda: item_list not in screen.focus_chain, what="the list hidden"
        )
        await settle(pilot)
        chip = screen.query_one(f"#personas-mode-{mode}")
        if layout == "60x24":
            assert screen.focused is chip  # the one-pane re-land
        await pilot.press("tab")
        focused = screen.focused
        assert focused is not None and focused in screen.focus_chain, focused
        assert not frame_state.leaves_screen(focused.id, focused.classes), focused
        screen.set_focus(None)
        await pilot.pause()
        await pilot.press("tab")
        assert screen.focused is chip, screen.focused
        assert screen.arrival_focus_target() is chip


async def test_closing_f1_with_nothing_focused_never_lands_on_the_hidden_list(
    volume_348,
):
    """Spec I1: with the items pane collapsed and nothing focused, F1 then
    Escape gives focus back to Roleplay's arrival target. Textual re-applies
    ``AUTO_FOCUS`` (the list) on a resume that finds nothing focused, and
    ``focusable`` ignores a hidden pane, so without the screen's own landing
    the closed panel left focus on the hidden list. New with B3 and fixed by
    it: on dev the App's ``AUTO_FOCUS`` put it on the nav bar instead."""
    from tldw_chatbook.UI.Workbench.help import WorkbenchHelpPanel

    async with roleplay_full_app(size=SIZE, character_db=volume_348) as pilot:
        app = pilot.app
        screen = app.screen
        pane = screen.query_one("#personas-library-pane")
        assert await pilot.click("#personas-library-rail-collapse")
        await wait_until(pilot, lambda: not pane.display, what="collapsed")
        await settle(pilot)
        screen.set_focus(None)
        await pilot.pause()
        await pilot.press("f1")
        await wait_until(
            pilot,
            lambda: isinstance(app.screen, WorkbenchHelpPanel),
            what="the help panel",
        )
        await pilot.press("escape")
        await wait_until(pilot, lambda: app.screen is screen, what="Roleplay")
        await settle(pilot)
        focused = screen.focused
        assert focused is not None and focused in screen.focus_chain, focused
        assert focused is screen.arrival_focus_target()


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
    (and ``/``), not the entry verbs (those wait for B9a/B9b)."""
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
    """A fast key burst: ``/`` and Ctrl+F are priority bindings, so in a burst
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
        await wait_until(pilot, lambda: search.value == "isolde", what="the burst")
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


async def test_slash_from_the_lore_entries_focuses_the_items_search(
    mock_app_instance, volume_348
):
    """``/`` from a lore book's entries list (spec 4.6; R7: the entries list
    arms the kind keys and ``/``) focuses the items search, with the kind
    and the open book kept; there is no entries filter yet. Before this the
    entries case was covered only by the pure key table (TASK-33910.65). On
    dev ``/`` was unbound; B3 binds it."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(160, 45), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        book = await _lore_book_shown(pilot, screen, volume_348)
        await select_roleplay_item(pilot, screen, book)
        entries = "#personas-lore-entries-table"
        await wait_until(pilot, lambda: bool(screen.query(entries)), what="entries")
        table = screen.query_one(entries)
        await wait_until(pilot, lambda: table in screen.focus_chain, what="entries")
        table.focus()
        await settle(pilot)
        assert screen.focused is table
        loaded = screen.state.selected_entity_id
        await pilot.press("slash")
        await settle(pilot)
        search = screen.query_one("#personas-library-search", Input)
        assert screen.focused is search and search.value == ""
        assert screen.state.active_mode == "lore"
        assert loaded is not None and screen.state.selected_entity_id == loaded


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


#: Where ``n`` and ``i`` are pressed: the list, the active kind's chip, a
#: kind chip that is not active, and the items pane's rail grip (shown once
#: the pane is collapsed). The last two were never pressed before
#: TASK-33910.65.
_CREATE_STARTS = [
    "#personas-library-rows",
    "#personas-mode-characters",
    "#personas-mode-lore",
    "#personas-library-rail-open",
]


async def _focus_create_start(pilot, screen, start: str):
    """Focus ``start``, collapsing the items pane first for its grip."""
    if start == "#personas-library-rail-open":
        pane = screen.query_one("#personas-library-pane")
        assert await pilot.click("#personas-library-rail-collapse")
        await wait_until(pilot, lambda: not pane.display, what="collapsed")
    widget = screen.query_one(start)
    await wait_until(pilot, lambda: widget in screen.focus_chain, what=start)
    widget.focus()
    await settle(pilot)
    assert screen.focused is widget
    return widget


@pytest.mark.parametrize("start", _CREATE_STARTS)
async def test_n_opens_the_new_chooser_from_the_list_and_the_strip(
    mock_app_instance, volume_348, start
):
    """RP-040: ``n`` opens the one New chooser on the active kind's Blank, as
    ``+ New`` and Ctrl+N do, from the list, from the kind strip (the active
    kind's chip or another) and from a pane's rail grip; Escape closes it
    with nothing created and focus back where ``n`` was pressed. On dev
    ``n`` was unbound; B3 binds it."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(160, 45), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        widget = await _focus_create_start(pilot, screen, start)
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


@pytest.mark.parametrize("start", _CREATE_STARTS)
async def test_i_opens_the_import_picker(
    mock_app_instance, volume_348, monkeypatch, start
):
    """RP-043: ``i`` opens the one Import picker, as ``Import…`` does, from
    the list, from the kind strip (the active kind's chip or another) and
    from a pane's rail grip; a Cancel imports nothing. On dev ``i`` was
    unbound; B3 binds it."""
    opened = fake_file_picker(monkeypatch, None)
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(160, 45), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        await _focus_create_start(pilot, screen, start)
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
    guidance). ``i import`` stays: Import is offered in every kind (B2b),
    and ``i`` opens the Import picker there (pressed since TASK-33910.65)."""
    opened = fake_file_picker(monkeypatch, None)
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
        assert screen.focused is screen.query_one(RoleplayItemList)
        await pilot.press("i")
        await wait_until(pilot, lambda: len(opened) == 1, what="the Import picker")
        await settle(pilot)
        assert opened[0].get("context") == "character_import"
        assert notices == [frame_state.SERVER_CHARACTERS_READ_ONLY]
        assert pilot.app.screen is screen and not screen._roleplay_import_running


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


async def test_del_with_unsaved_edits_asks_about_them_first(
    mock_app_instance, volume_348
):
    """Owner decision Q14: ``del`` runs through the unsaved guard, so with
    unsaved edits the guard's dialog comes before any delete modal. The row
    is captured at the press: a cursor moved while the guard is up does not
    change which row the delete modal names."""
    isolde = _option_id(volume_348, ISOLDE)
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        item_list = screen.query_one(RoleplayItemList)
        await select_roleplay_item(pilot, screen, isolde, load=False)
        await settle(pilot)
        assert screen.focused is item_list
        screen.state.has_unsaved_changes = True
        await pilot.press("delete")
        await wait_until(
            pilot,
            lambda: isinstance(pilot.app.screen, ConfirmationDialog),
            what="the first dialog",
        )
        assert type(pilot.app.screen) is UnsavedChangesDialog, pilot.app.screen
        other = next(i for i in visible_item_ids(screen) if i != isolde)
        item_list.highlight(other)
        await pilot.pause()
        assert item_list.highlighted_id() == other
        await wait_until(
            pilot,
            lambda: _laid_out(pilot.app.screen, "#confirm-button"),
            what="the guard's buttons",
        )
        assert await pilot.click("#confirm-button")
        await wait_until(
            pilot,
            lambda: (
                type(pilot.app.screen) is ConfirmationDialog
                and _laid_out(pilot.app.screen, "#confirm-button")
            ),
            what="the delete modal after the guard",
        )
        dialog = pilot.app.screen
        assert (
            _dialog_text(dialog)[1] == f"Delete {ISOLDE}? This cannot be undone here."
        )
        await pilot.press("escape")
        await settle(pilot)
        assert volume_348.count_character_cards() == 348 + 1


@pytest.mark.parametrize("unsaved", [True, False], ids=["unsaved", "clean"])
@pytest.mark.parametrize("marked", [False, True], ids=["cursor-row", "marks"])
async def test_del_while_a_delete_finishes_says_so_before_the_unsaved_guard(
    mock_app_instance, volume_348, monkeypatch, marked, unsaved
):
    """TASK-47523 (#4246, on dev): while a delete still holds the delete
    latch, the toolbar's and the marks bar's Delete say "A delete is still
    finishing." before the unsaved guard, so no discard dialog opens and the
    edits stay. ``del`` answers the same way, for the cursor row and for the
    marks, and with no unsaved edits it bumps no import intent (the guard
    bumps it). Before this restack B3's ``del`` ran the guard first (the
    latch check sat after it), so confirming the discard dropped the edits
    for nothing; dev has no ``del`` key."""
    isolde = _option_id(volume_348, ISOLDE)
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        item_list = screen.query_one(RoleplayItemList)
        if marked:
            await _mark_rows(pilot, screen, [isolde])
            item_list.focus()
        await select_roleplay_item(pilot, screen, isolde, load=False)
        await settle(pilot)
        assert screen.focused is item_list
        assert bool(screen._marked_rows) is marked
        screen.state.has_unsaved_changes = unsaved
        screen._delete_dialog_active = True  # an earlier delete is finishing
        intent = screen._import_intent
        notices = _record_notices(monkeypatch, screen)
        await pilot.press("delete")
        await settle(pilot)
        assert pilot.app.screen is screen, pilot.app.screen
        assert notices == ["A delete is still finishing."]
        assert screen.state.has_unsaved_changes is unsaved
        assert screen._import_intent == intent
        assert volume_348.count_character_cards() == 348 + 1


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


# ---- The delete toasts and the read-only refusals (TASK-33910.56, owner decision O-56) ----


def _record_toasts(monkeypatch, screen) -> list[tuple[str, str]]:
    """Every ``(message, severity)`` the screen notifies, in order."""
    seen: list[tuple[str, str]] = []
    original = screen._notify

    def record(message, severity="warning", **kwargs):
        seen.append((message, severity))
        return original(message, severity, **kwargs)

    monkeypatch.setattr(screen, "_notify", record)
    return seen


def _delete_toasts(toasts: list[tuple[str, str]]) -> list[tuple[str, str]]:
    return [toast for toast in toasts if toast[0].startswith("Deleted ")]


async def _open_dictionaries(pilot):
    """The styled Roleplay switched to its two fake chat dictionaries."""
    screen = pilot.app.screen
    assert await pilot.click("#personas-mode-dictionaries")
    await wait_until(
        pilot,
        lambda: set(visible_item_ids(screen)) == {"dictionary:1", "dictionary:2"},
        what="the two chat dictionaries",
    )
    await settle(pilot)
    screen.query_one(RoleplayItemList).focus()
    await settle(pilot)
    return screen


async def _confirm_and_wait_for_the_toast(pilot, toasts) -> None:
    await _delete_modal(pilot)
    assert await pilot.click("#confirm-button")
    await wait_until(
        pilot, lambda: bool(_delete_toasts(toasts)), what="the delete toast"
    )
    await settle(pilot)


async def test_del_on_one_chat_dictionary_toasts_its_singular_noun(
    mock_app_instance, stub_characters, fake_dict_service, monkeypatch
):
    """Owner decision O-56: a one-row delete names the kind with the delete
    modal's singular noun, "Deleted 1 chat dictionary.", an information
    toast (as on B3, which first used ``ITEM_KINDS`` for one row)."""
    async with open_styled_roleplay("mock", mock_app_instance, size=SIZE) as pilot:
        screen = await _open_dictionaries(pilot)
        await select_roleplay_item(pilot, screen, "dictionary:1", load=False)
        toasts = _record_toasts(monkeypatch, screen)
        await pilot.press("delete")
        await _confirm_and_wait_for_the_toast(pilot, toasts)
        assert set(fake_dict_service.records) == {2}
        assert _delete_toasts(toasts) == [("Deleted 1 chat dictionary.", "information")]


async def test_del_on_two_marked_chat_dictionaries_toasts_the_modal_s_plural(
    mock_app_instance, stub_characters, fake_dict_service, monkeypatch
):
    """Owner decision O-56: a many-row delete says the delete modal's plural
    noun, "Deleted 2 chat dictionaries."; on B3 it read the old bulk noun,
    "Deleted 2 dictionaries.", unlike the modal ("Delete these 2 chat
    dictionaries?")."""
    async with open_styled_roleplay("mock", mock_app_instance, size=SIZE) as pilot:
        screen = await _open_dictionaries(pilot)
        await _mark_rows(pilot, screen, ["dictionary:1", "dictionary:2"])
        screen.query_one(RoleplayItemList).focus()
        await settle(pilot)
        toasts = _record_toasts(monkeypatch, screen)
        await pilot.press("delete")
        dialog = await _delete_modal(pilot)
        assert _dialog_text(dialog)[1].startswith("Delete these 2 chat dictionaries?")
        await _confirm_and_wait_for_the_toast(pilot, toasts)
        assert fake_dict_service.records == {}
        assert _delete_toasts(toasts) == [
            ("Deleted 2 chat dictionaries.", "information")
        ]


async def test_a_failed_one_row_delete_toasts_the_total_s_singular_noun(
    mock_app_instance, volume_348, monkeypatch
):
    """Owner decision O-56: a failed delete names the kind with the noun of
    the total it counts, "Deleted 0 of 1 character; failed: <name>.", an
    error toast. On dev (one failed mark) and on B3 it read "Deleted 0 of 1
    characters"."""
    isolde = _option_id(volume_348, ISOLDE)
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        await select_roleplay_item(pilot, screen, isolde, load=False)
        await settle(pilot)
        # A version conflict: the backend refuses the soft delete.
        monkeypatch.setattr(
            character_handler_module,
            "delete_character",
            lambda *_args, **_kwargs: False,
        )
        toasts = _record_toasts(monkeypatch, screen)
        await pilot.press("delete")
        await _confirm_and_wait_for_the_toast(pilot, toasts)
        assert volume_348.count_character_cards() == 348 + 1
        assert isolde in visible_item_ids(screen)
        assert _delete_toasts(toasts) == [
            (f"Deleted 0 of 1 character; failed: {ISOLDE}.", "error")
        ]


async def test_n_and_del_in_server_characters_warn_read_only_before_the_guard(
    mock_app_instance, monkeypatch
):
    """Owner decision O-56: in server Characters, ``n``, ``del`` (the cursor
    row, then a mark) and the marks bar's Delete… each refuse with "Server
    characters are read-only here." at warning severity, BEFORE the unsaved
    guard: with the guard armed, no Unsaved Changes dialog asks about an
    action that cannot run, and the unsaved state is kept. On B3 ``n``
    refused as information, and ``del`` and Delete… asked the guard first,
    refusing only after Close Without Saving (Delete… on dev too)."""
    remote = [{"id": n, "name": f"Remote {n:03d}"} for n in range(1, 4)]
    _server_world(mock_app_instance, remote=remote, search=[])
    async with open_styled_roleplay("mock", mock_app_instance, size=(160, 45)) as pilot:
        screen = pilot.app.screen
        await wait_until(
            pilot, lambda: len(visible_item_ids(screen)) == 3, what="the server rows"
        )
        item_list = screen.query_one(RoleplayItemList)
        item_list.focus()
        await settle(pilot)
        screen.state.has_unsaved_changes = True
        assert screen._guard_would_confirm()
        toasts = _record_toasts(monkeypatch, screen)
        refusal = (frame_state.SERVER_CHARACTERS_READ_ONLY, "warning")
        presses = (("n", "n"), ("delete", "del on the cursor row"))
        for count, (key, what) in enumerate(presses, start=1):
            await pilot.press(key)
            await wait_until(
                pilot,
                lambda count=count: (
                    len(toasts) >= count or isinstance(pilot.app.screen, ModalScreen)
                ),
                what=f"{what}'s answer",
            )
            assert pilot.app.screen is screen, (what, pilot.app.screen)
            assert toasts == [refusal] * count, (what, toasts)
        await pilot.press("m")
        await settle(pilot)
        assert len(screen._marked_rows) == 1
        assert screen.check_action("roleplay_delete", ()) is True
        await pilot.press("delete")
        await wait_until(
            pilot,
            lambda: len(toasts) >= 3 or isinstance(pilot.app.screen, ModalScreen),
            what="del on the marks' answer",
        )
        assert pilot.app.screen is screen, pilot.app.screen
        assert not any(isinstance(s, UnsavedChangesDialog) for s in pilot.app.screen_stack)
        assert toasts == [refusal] * 3, toasts
        assert item_list.has_focus
        # The marks bar's Delete… on the same marked set: the key's path.
        await wait_until(
            pilot,
            lambda: _laid_out(screen, "#personas-library-marks-delete"),
            what="the marks bar's Delete…",
        )
        assert await pilot.click("#personas-library-marks-delete")
        await wait_until(
            pilot,
            lambda: len(toasts) >= 4 or isinstance(pilot.app.screen, ModalScreen),
            what="the marks bar Delete…'s answer",
        )
        assert pilot.app.screen is screen, pilot.app.screen
        assert not any(isinstance(s, UnsavedChangesDialog) for s in pilot.app.screen_stack)
        assert toasts == [refusal] * 4, toasts
        assert len(screen._marked_rows) == 1
        assert screen.state.has_unsaved_changes is True
        assert not screen._new_chooser_open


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
    """Spec I2 (the arrival fallback walks the F6 list, which names no
    leaving control): with the items pane collapsed and a chat transcript
    open, Tab from nothing (the arrival fallback) lands on a displayed
    control in a shown stage that never leaves Roleplay, not on Resume
    chat."""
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


async def test_the_footer_drops_esc_cancel_once_a_resume_is_cancelled(
    mock_app_instance, volume_348, monkeypatch
):
    """Spec 4.5 rung 2: while Resume chat is opening the footer offers
    ``esc cancel``; Escape cancels it, and the chip goes with the opening
    phase, not at the next focus move. New with B3 (dev has no rung 2 chip)
    and fixed by it: nothing re-projected the footer once the opening
    ended."""
    from tldw_chatbook.Chat.console_conversation_activation import (
        ConsoleActivationResultKind,
        ConsoleConversationActivationResult,
    )

    async def activate(_app, request, cancellation, _phase_changed):
        await cancellation.wait()
        return ConsoleConversationActivationResult(
            ConsoleActivationResultKind.CANCELLED_PRECOMMIT, request.target, False
        )

    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(160, 45), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        # The controller looks the method up on the app's class.
        monkeypatch.setattr(
            type(screen.app_instance),
            "activate_character_conversation_from_roleplay",
            activate,
            raising=False,
        )
        await _open_isolde_transcript(pilot, screen, volume_348)
        footer = screen.query_one(AppFooterStatus)
        assert await pilot.click("#personas-conversation-resume")
        await wait_until(
            pilot, lambda: screen.conversations.resume_opening, what="the opening"
        )
        await wait_until(
            pilot,
            lambda: "esc cancel" in footer.shortcut_text.split(" | "),
            what="esc cancel while the chat opens",
        )
        await pilot.press("escape")
        await wait_until(
            pilot, lambda: not screen.conversations.resume_opening, what="cancelled"
        )
        await settle(pilot)
        assert "esc cancel" not in footer.shortcut_text.split(" | "), (
            footer.shortcut_text
        )
        assert pilot.app.screen is screen


async def _activate_until_cancelled(_app, request, cancellation, _phase_changed):
    """A Console activation that stays opening until Escape's rung 2 cancels it."""
    from tldw_chatbook.Chat.console_conversation_activation import (
        ConsoleActivationResultKind,
        ConsoleConversationActivationResult,
    )

    await cancellation.wait()
    return ConsoleConversationActivationResult(
        ConsoleActivationResultKind.CANCELLED_PRECOMMIT, request.target, False
    )


@pytest.mark.parametrize("path", ["typed activation", "navigation fallback"])
async def test_resume_chat_disabling_itself_hands_focus_to_the_transcript(
    mock_app_instance, volume_348, monkeypatch, path
):
    """TASK-33910.60: Enter on Resume chat disables the button as the resume
    begins, and Textual's reset of a disabled focused button handed focus to
    the next control, "Send transcript to Console draft", whose Enter leaves
    Roleplay. Live on dev and on B3; this change fixes it: focus lands on the
    transcript, the work pane's F6 stop, and a second Enter stays put. The
    real app takes the typed activation; the navigation fallback serves an
    app without one (both disable the button)."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(160, 45), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        if path == "typed activation":
            # The controller looks the method up on the app's class.
            monkeypatch.setattr(
                type(screen.app_instance),
                "activate_character_conversation_from_roleplay",
                _activate_until_cancelled,
                raising=False,
            )
        await _open_isolde_transcript(pilot, screen, volume_348)
        resume = screen.query_one("#personas-conversation-resume", Button)
        transcript = screen.query_one("#personas-transcript-scroll")
        staged: list[bool] = []
        monkeypatch.setattr(
            screen.conversations, "continue_in_console", lambda: staged.append(True)
        )
        screen.set_focus(resume)
        await pilot.pause()
        await pilot.press("enter")
        await wait_until(pilot, lambda: resume.disabled, what="Resume chat disabled")
        await pilot.pause()
        focused = screen.focused
        assert focused is transcript, focused
        assert not frame_state.leaves_screen(focused.id, focused.classes), focused
        await pilot.press("enter")
        await pilot.pause()
        assert staged == [], "Enter sent the transcript to the Console draft"
        assert pilot.app.screen is screen
        if path == "typed activation":
            assert screen.conversations.cancel_resume()
            await wait_until(
                pilot, lambda: not screen.conversations.resume_opening, what="cancelled"
            )
        await settle(pilot)


async def test_the_footer_offers_esc_cancel_as_soon_as_a_resume_starts_opening(
    mock_app_instance, volume_348, monkeypatch
):
    """TASK-33910.62, spec 4.5 rung 2: the footer offers ``esc cancel`` the
    moment a Resume chat starts opening, with no key or focus move. New with
    B3 (dev has no rung 2 chip); this change fixes it: only the phase's end
    re-projected the footer. A focused Resume chat hides the lag, because
    the focus that leaves the disabled button re-projects it, so the press
    here comes from a button that does not hold focus and moves none."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(160, 45), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        monkeypatch.setattr(
            type(screen.app_instance),
            "activate_character_conversation_from_roleplay",
            _activate_until_cancelled,
            raising=False,
        )
        await _open_isolde_transcript(pilot, screen, volume_348)
        footer = screen.query_one(AppFooterStatus)
        transcript = screen.query_one("#personas-transcript-scroll")
        screen.set_focus(transcript)
        await settle(pilot)
        assert "esc cancel" not in footer.shortcut_text.split(" | "), (
            footer.shortcut_text
        )
        screen.query_one("#personas-conversation-resume", Button).press()
        await wait_until(
            pilot, lambda: screen.conversations.resume_opening, what="the opening"
        )
        await pilot.pause()
        assert screen.focused is transcript, screen.focused
        assert "esc cancel" in footer.shortcut_text.split(" | "), footer.shortcut_text
        await pilot.press("escape")
        await wait_until(
            pilot, lambda: not screen.conversations.resume_opening, what="cancelled"
        )
        await settle(pilot)
        assert pilot.app.screen is screen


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


#: The keys of each move. One F6 from the list lands on the remembered
#: toggle itself, which would hide a steal, so F6 moves twice (to the
#: Inspector's chats list; TASK-33910.65 added it).
_MOVE_KEYS = {
    "down": ("down",),
    "shift+f6": ("shift+f6",),
    "slash": ("slash",),
    "f6": ("f6", "f6"),
}


@pytest.mark.parametrize("move", ["none", "down", "click", "shift+f6", "slash", "f6"])
async def test_an_arrow_during_a_deep_link_load_keeps_the_users_focus(
    mock_app_instance, volume_348, move
):
    """R3, spec 4.3 Return: a deep link back to Roleplay remembers a control
    (``return_focus``), focused once the list has loaded, but only if no key
    or click came since the link arrived; the user's own move wins. Keys the
    App runs before the screen sees them (``/``, F6, Shift+F6) count too.
    ``none`` is the positive control. A return that stands down drops the
    remembered id too, so no later return can take focus with it. On dev
    the remembered control took focus whatever the user had done during the
    load; B3 fixes it."""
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
            await pilot.press(*_MOVE_KEYS[move])
        await settle(pilot)
        chosen = screen.focused
        if move != "none":  # a move that lands on the target would hide a steal
            assert chosen is not screen.query_one(_RETURN_TARGET), move
        screen._restore_character_return_focus()
        await settle(pilot)
        if move == "none":
            assert screen.focused is screen.query_one(_RETURN_TARGET)
        else:
            assert chosen is not None and screen.focused is chosen, move
        assert screen._pending_character_return_focus_id is None


async def test_a_click_in_the_same_frame_as_a_deep_link_return_keeps_its_focus(
    mock_app_instance, volume_348, monkeypatch
):
    """TASK-33910.58 AC#3: Textual moves focus for a click in
    ``Screen._forward_event`` and only then posts the MouseDown, which reaches
    the screen's ``on_mouse_down`` some hops later. A deep-link return that
    runs in between (an after-refresh callback) must still see the click.
    The click goes through ``_forward_event`` as ``pilot.click`` sends it, and
    the return runs before any await; a spy shows the screen had not seen the
    MouseDown yet. The clicked box keeps focus. On B3 the return took it
    (``on_mouse_down`` counted the click too late); dev has no fence."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(160, 45), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        search = screen.query_one("#personas-library-search", Input)
        assert screen.focused is screen.query_one(RoleplayItemList)
        downs: list[events.MouseDown] = []
        on_mouse_down = PersonasScreen.on_mouse_down

        def spy(self, event: events.MouseDown) -> None:
            downs.append(event)
            on_mouse_down(self, event)

        monkeypatch.setattr(PersonasScreen, "on_mouse_down", spy)
        screen.apply_navigation_context({"return_focus": _RETURN_TARGET[1:]})
        x, y = search.region.offset  # where pilot.click aims
        assert screen.get_widget_at(x, y)[0] is search
        click = events.MouseDown(search, x, y, 0, 0, 1, False, False, False, x, y)
        screen._forward_event(click)
        assert screen.focused is search and downs == []
        screen._restore_character_return_focus()
        assert downs == []
        await settle(pilot)
        assert len(downs) == 1, downs
        assert screen.focused is search, screen.focused
        assert screen._pending_character_return_focus_id is None


async def test_a_scrollbar_drag_during_a_deep_link_load_keeps_the_users_focus(
    mock_app_instance, volume_348
):
    """TASK-33910.58 AC#2 (owner decision O-58: a scrollbar drag counts, the
    wheel waits for TASK-34000.104): dragging the items list's scrollbar
    while a deep-link return is pending is the user's move, so the return
    stands down and the list keeps focus. The scrollbar stops its MouseDown,
    so ``on_mouse_down`` never sees the press; the press is counted where
    Textual looks for the click's focus. On B3 the return took focus after
    the drag; dev has no fence."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(160, 45), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        item_list = screen.query_one(RoleplayItemList)
        assert screen.focused is item_list
        await wait_until(
            pilot, lambda: item_list.max_scroll_y > 0, what="a scrollable list"
        )
        bar = item_list.vertical_scrollbar
        assert item_list.scroll_y == 0 and bar.region.height > 2, bar.region
        screen.apply_navigation_context({"return_focus": _RETURN_TARGET[1:]})
        assert await pilot.mouse_down(bar)  # the thumb, at the top
        await pilot.hover(bar, offset=(0, bar.region.height // 2))
        await pilot.mouse_up(bar, offset=(0, bar.region.height // 2))
        await settle(pilot)
        assert item_list.scroll_y > 0, "the drag did not scroll the list"
        screen._restore_character_return_focus()
        await settle(pilot)
        assert screen.focused is item_list, screen.focused
        assert screen._pending_character_return_focus_id is None


@pytest.mark.parametrize("case", ["leaves", "hidden", "missing", "outside"])
async def test_a_return_focus_id_that_leaves_or_is_hidden_lands_on_the_list(
    mock_app_instance, volume_348, monkeypatch, case
):
    """Spec 4.3 Return (I1, I2): the remembered control is focused only while
    it is in the focus chain (mounted, shown, focusable), inside the
    screen's content and not one whose Enter leaves Roleplay; otherwise the
    list takes focus, as on arrival. On dev the id was focused as it was: a
    leaving control (the blocked chip, a Tab stop on the B3 branch) or a
    hidden one took focus; B3 fixes it."""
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


@pytest.mark.parametrize("move", ["none", "click"])
async def test_the_tts_selector_never_steals_focus_after_a_click(
    mock_app_instance, monkeypatch, move
):
    """R3: the Voice Profile hand-off focuses the card's profile selector
    after a refresh, and stands down when the user moved since it was
    scheduled. ``test_personas_workbench``'s
    ``test_the_tts_selector_never_steals_focus_after_a_key`` covers a key
    and typing; this is the click (TASK-33910.65), on the screen header's
    title, which takes no focus, so only the click's own count
    (``get_focusable_widget_at``, ``on_mouse_down``) can stand the hand-off
    down. ``none`` is the positive control: the held hand-off focuses the
    selector. On dev the selector took focus whatever the user had done;
    B3 fixes it."""
    from dataclasses import replace

    from Tests.UI.test_personas_workbench import (
        CHARACTERS,
        _CharacterTTSProfileService,
        _character_tts_profile,
        _configure_character_tts_app,
    )
    from tldw_chatbook.TTS import LoadedCharacterTTSAssignment, TTSProfilePageSnapshot

    seed_mock_characters(monkeypatch, CHARACTERS)
    profile = replace(_character_tts_profile(1), revision=2)
    service = _CharacterTTSProfileService(
        page=TTSProfilePageSnapshot(
            repository_generation=7, profiles=(profile,), total=1
        ),
        assigned=LoadedCharacterTTSAssignment(7, None),
    )
    _configure_character_tts_app(mock_app_instance, service)
    suggestion = personas_screen_module.CharacterTTSProfileSuggestion(
        profile_id=profile.profile_id, repository_generation=7, profile_revision=2
    )
    app = PersonasTestApp(mock_app_instance)
    screen = PersonasScreen(mock_app_instance)
    screen.apply_navigation_context(
        {"view": "characters", "voice_profile_suggestion": suggestion}
    )
    async with app.run_test(size=(160, 45)) as pilot:
        await app.push_screen(screen)
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        held = []
        original = screen.call_after_refresh

        def hold(callback, *args, **kwargs):
            name = getattr(callback, "__name__", "")
            if name == "_focus_character_tts_profile_selector":
                held.append((callback, args, kwargs))
                return True
            return original(callback, *args, **kwargs)

        monkeypatch.setattr(screen, "call_after_refresh", hold)
        await screen._select_character("1", "Detective Sam")
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        assert len(held) == 1
        item_list = screen.query_one(RoleplayItemList)
        screen.set_focus(item_list)
        await pilot.pause()
        if move == "click":
            title = screen.query_one("#personas-header #workbench-header-title")
            assert not title.focusable
            assert await pilot.click(title)
            await pilot.pause()
        assert app.focused is item_list
        callback, args, kwargs = held[0]
        callback(*args, **kwargs)
        await pilot.pause()
        selector = screen.query_one(
            "#personas-character-card-tts .personas-character-tts-profile", Select
        )
        expected = selector if move == "none" else item_list
        assert app.focused is expected, app.focused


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
    falls to the default True and fails here, so F1 and the footer can
    never advertise it where it does nothing."""
    from textual.actions import parse
    from textual.binding import Binding

    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        screen.set_focus(None)
        await pilot.pause()
        # The audit is of the NONE context: nothing focused, not a re-land.
        assert screen.focused is None, screen.focused
        facts = screen._focus_facts()
        assert frame_state.focus_context(facts, screen._key_layout()) == "NONE"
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


async def test_the_projection_reads_each_control_s_role_and_context(
    mock_app_instance, volume_348
):
    """Spec 4.2: ``_focus_role`` sorts the focused control for the key
    projection: a list, a text field, a form control, a button. No key reads
    ``WORK_FORM`` apart from ``WORK_BTN`` yet, and none reads the ``list``
    role apart from ``other`` (the lists' contexts come from their ids), so
    a wrong role changes no key today; the role and the context it gives,
    read from the real widgets, are what is pinned (TASK-33910.65, from B3's
    review). The export Checkbox shows once a voice profile is assigned; it
    is shown here directly."""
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
        # Nothing re-syncs the Inspector's actions (which hide the Checkbox
        # again) while the roles are read.
        screen._console_readiness_poll_timer.pause()
        checkbox = screen.query_one("#personas-export-include-tts", Checkbox)
        checkbox.disabled = False
        checkbox.display = True
        conversations = screen.query_one("#personas-conversations-list")
        await wait_until(
            pilot,
            lambda: {checkbox, conversations} <= set(screen.focus_chain),
            what="the Checkbox and the chats list",
        )

        def read(widget) -> tuple[str, str]:
            screen.set_focus(widget)
            assert screen.focused is widget, (widget, screen.focused)
            facts = screen._focus_facts()
            return facts.role, frame_state.focus_context(facts, screen._key_layout())

        seen = {
            selector: read(screen.query_one(selector))
            for selector in (
                "#personas-library-rows",
                "#personas-library-search",
                "#personas-preview-toggle",
                "#personas-export-include-tts",
                "#personas-conversations-list",
            )
        }
        screen._console_readiness_poll_timer.resume()
        book = await _lore_book_shown(pilot, screen, volume_348)
        await select_roleplay_item(pilot, screen, book)
        entries = "#personas-lore-entries-table"
        await wait_until(pilot, lambda: bool(screen.query(entries)), what="entries")
        table = screen.query_one(entries)
        await wait_until(pilot, lambda: table in screen.focus_chain, what="entries")
        seen[entries] = read(table)
        assert seen == {
            "#personas-library-rows": ("list", "LIST"),
            "#personas-library-search": ("text", "LIST_TEXT"),
            "#personas-preview-toggle": ("button", "WORK_BTN"),
            "#personas-export-include-tts": ("form", "WORK_FORM"),
            "#personas-conversations-list": ("list", "WLIST"),
            "#personas-lore-entries-table": ("list", "ENTRIES"),
        }, seen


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
            # The bindings the key would meet from here (the focused chain,
            # the screen's live map and the app's), not only the class
            # BINDINGS list, which misses a binding added at run time.
            assert "ctrl+enter" not in screen.active_bindings, selector
            await pilot.press("ctrl+enter")
            await settle(pilot)
        staged.assert_not_called()
        assert "ctrl+enter" not in screen._bindings.key_to_bindings
        footer = screen.query_one(AppFooterStatus)
        assert "ctrl+enter" not in footer.shortcut_text.lower()
        assert "ctrl+enter" not in screen._shortcut_context().render().lower()


async def test_ctrl_enter_in_an_open_transcript_hands_nothing_to_the_console(
    mock_app_instance, volume_348, monkeypatch
):
    """G9c with a chat transcript open: Ctrl+Enter from the transcript and
    from the chats list stages nothing and asks the app for no Console
    hand-off. ``test_personas_workbench``'s transcript test still ends on an
    ``open_chat_with_handoff.assert_not_called()`` that follows no key since
    B3 dropped its press there; this is that press with its check
    (TASK-33910.65). On dev the key was bound screen-wide; B3 removes it."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(160, 45), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        await _open_isolde_transcript(pilot, screen, volume_348)
        handoff = Mock()
        mock_app_instance.open_chat_with_handoff = handoff
        staged = AsyncMock()
        monkeypatch.setattr(screen, "_attach_selection_to_console", staged)
        for selector in ("#personas-transcript-scroll", "#personas-conversations-list"):
            widget = screen.query_one(selector)
            screen.set_focus(widget)
            await pilot.pause()
            assert screen.focused is widget
            await pilot.press("ctrl+enter")
            await settle(pilot)
        staged.assert_not_called()
        handoff.assert_not_called()
        assert pilot.app.screen is screen


async def test_send_to_console_draft_with_nothing_selected_says_why(
    mock_app_instance, stub_characters, monkeypatch
):
    """The Send to Console draft path (``_attach_selection_to_console``, the
    button's own since B3 retired the key) refuses with nothing selected
    and says why. ``test_personas_workbench``'s
    ``test_attach_blocked_without_selection`` checks only that no hand-off
    ran, which also holds with the guard gone (nothing selected has no body
    to stage); the toast is the guard's alone (TASK-33910.65)."""
    async with open_styled_roleplay("mock", mock_app_instance, size=(160, 45)) as pilot:
        screen = pilot.app.screen
        handoff = Mock()
        mock_app_instance.open_chat_with_handoff = handoff
        assert visible_item_ids(screen) == ()
        assert screen.state.selected_entity_id is None
        notices = _record_notices(monkeypatch, screen)
        await screen._attach_selection_to_console(intent="attach")
        await settle(pilot)
        assert notices == ["Select a saved item before using Console actions."]
        handoff.assert_not_called()


async def test_the_dictionary_try_it_sample_keeps_its_own_ctrl_enter(
    mock_app_instance, stub_characters, fake_dict_service, monkeypatch
):
    """G9c: with the screen-level Ctrl+Enter retired, Ctrl+Enter in a chat
    dictionary's Try-it sample still runs the preview (the widget's own
    priority binding) and stages nothing for the Console. Unchanged from
    dev; pinned since B3 removed the screen's binding beside it."""
    app = PersonasTestApp(mock_app_instance)
    app.open_chat_with_handoff = Mock()
    async with app.run_test(size=(200, 60)) as pilot:
        screen = await _enter_dictionaries(pilot)
        await _select_first(pilot, screen)
        staged = AsyncMock()
        monkeypatch.setattr(screen, "_attach_selection_to_console", staged)
        sample = screen.query_one("#personas-dict-tryit-sample", TextArea)
        sample.text = "check BP now"
        sample.focus()
        await pilot.pause()
        assert screen.focused is sample
        assert not [c for c in fake_dict_service.calls if c[0] == "process"]
        await pilot.press("ctrl+enter")
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        processed = screen.query_one("#personas-dict-tryit-processed", Static)
        assert "blood pressure" in str(processed.renderable)
        assert [c for c in fake_dict_service.calls if c[0] == "process"]
        assert sample.text == "check BP now"
        staged.assert_not_called()
    app.open_chat_with_handoff.assert_not_called()


async def test_the_lore_try_it_sample_keeps_its_own_ctrl_enter(
    mock_app_instance, stub_characters_lore, lore_db, seeded_lore_book, monkeypatch
):
    """G9c: Ctrl+Enter in a lore book's Try-it sample still runs the preview
    (the widget's own priority binding) and stages nothing for the Console.
    Unchanged from dev; pinned since B3 removed the screen's binding."""
    mock_app_instance.chachanotes_db = lore_db
    app = LorePersonasTestApp(mock_app_instance)
    app.open_chat_with_handoff = Mock()
    async with app.run_test(size=(200, 60)) as pilot:
        screen = await _enter_lore(pilot)
        await _select_first_lore(pilot, screen)
        staged = AsyncMock()
        monkeypatch.setattr(screen, "_attach_selection_to_console", staged)
        sample = screen.query_one("#personas-lore-tryit-sample", TextArea)
        sample.text = "Tell me about the Warden."
        sample.focus()
        await pilot.pause()
        assert screen.focused is sample
        summary = screen.query_one("#personas-lore-tryit-summary", Static)
        assert "1 fired" not in str(summary.renderable)
        await pilot.press("ctrl+enter")
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        assert "1 fired" in str(summary.renderable)
        fired = screen.query_one("#personas-lore-tryit-fired", Static)
        assert "Warden" in str(fired.renderable)
        assert sample.text == "Tell me about the Warden."
        staged.assert_not_called()
    app.open_chat_with_handoff.assert_not_called()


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


async def test_escape_on_a_toolbar_button_clears_the_search_and_lands_on_the_list(
    mock_app_instance, volume_348
):
    """Spec 4.5 rung 8: Escape on an items-pane control while a search is
    active clears the search and its tag and focus goes to the list, as it
    does from the list itself. New with B3 and fixed by it: B3's ladder
    cleared the search but left focus on the button (dev's Escape did
    nothing there)."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        item_list = screen.query_one(RoleplayItemList)
        await _search_settled(pilot, screen, "Character 00")
        sort = screen.query_one("#personas-library-sort")
        sort.focus()
        await settle(pilot)
        assert screen.focused is sort
        await pilot.press("escape")
        await wait_until(pilot, lambda: screen.state.search_query == "", what="clear")
        await settle(pilot)
        assert screen.query_one("#personas-library-search", Input).value == ""
        assert screen.focused is item_list, screen.focused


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


async def test_a_fast_escape_then_letter_burst_leaves_the_box_for_lore_books(
    mock_app_instance, volume_348
):
    """A fast key burst (TASK-33910.53, owner decision O-53): from a text
    field Escape is a priority binding, so the App leaves the field before it
    forwards the next key, and a fast ``escape, l`` from the search box lands
    on the list and switches to Lore books, typing nothing into the box. On
    B3 and on dev Escape was not priority there and the ``l`` was typed into
    the box; this fixes it. ``pilot.press`` drains the loop between keys and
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
        assert (screen.state.active_mode, search.value) == ("lore", "")
        assert screen.focused is screen.query_one(RoleplayItemList)


async def test_escape_from_a_field_during_a_deep_link_load_keeps_the_users_focus(
    mock_app_instance, volume_348
):
    """TASK-33910.53: the screen's ``on_key`` never sees a priority key, so
    the field Escape counts the user's move for the focus fence itself (R3):
    Escape from the search box during a deep-link load lands on the list,
    and the return stands down. The non-priority Escape B3 had was counted
    by ``on_key``; this keeps that."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(160, 45), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        item_list = screen.query_one(RoleplayItemList)
        screen.query_one("#personas-library-search", Input).focus()
        await settle(pilot)
        screen.apply_navigation_context({"return_focus": _RETURN_TARGET[1:]})
        await pilot.press("escape")
        await settle(pilot)
        assert screen.focused is item_list, screen.focused
        screen._restore_character_return_focus()
        await settle(pilot)
        assert screen.focused is item_list, screen.focused


async def test_escape_from_a_field_ends_the_stray_save_chip_where_focus_stays(
    mock_app_instance, volume_348, monkeypatch
):
    """TASK-33910.53, spec 4.8 L6: the stray Ctrl+S chip ends at the next key.
    From the chats filter while a Resume chat opens, Escape runs rung 2
    (cancel), which moves no focus, so the priority Escape ends the chip
    itself, as ``on_key`` does for every non-priority key."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(160, 45), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        monkeypatch.setattr(
            type(screen.app_instance),
            "activate_character_conversation_from_roleplay",
            _activate_until_cancelled,
            raising=False,
        )
        await _open_isolde_transcript(pilot, screen, volume_348)
        box = screen.query_one("#personas-conversations-search", Input)
        await wait_until(pilot, lambda: box in screen.focus_chain, what="the filter")
        screen.set_focus(box)
        await settle(pilot)
        footer = screen.query_one(AppFooterStatus)
        try:  # settle() would wait on the opening worker: pause until cancelled
            screen.query_one("#personas-conversation-resume", Button).press()
            await wait_until(
                pilot, lambda: screen.conversations.resume_opening, what="opening"
            )
            await pilot.press("ctrl+s")
            await pilot.pause()
            assert screen.focused is box, screen.focused
            assert footer.shortcut_text.startswith("ctrl+s: "), footer.shortcut_text
            await pilot.press("escape")
            await wait_until(
                pilot, lambda: not screen.conversations.resume_opening, what="cancel"
            )
            await settle(pilot)
            assert screen.focused is box, screen.focused
            assert not footer.shortcut_text.startswith("ctrl+s: "), (
                footer.shortcut_text
            )
        finally:
            screen.conversations.cancel_resume()  # never leave it opening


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


async def test_escape_in_an_emptied_box_over_a_no_match_list_leaves_the_field(
    mock_app_instance, volume_348, monkeypatch
):
    """Spec 4.5: rung 8 runs in the search box only while a search narrows
    the list and nothing matches (owner decision D9). Emptying the box ends
    the search at once, but the no-match block stays until the next read
    lands; Escape in that window is rung 3 and leaves the box for the list,
    with nothing to clear (TASK-33910.65: the no-match-and-no-search case,
    a B3 review coverage wish). A long debounce holds the read back so the
    window cannot close before the key under load. New with B3: dev's
    Escape in the box only blurred it."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        item_list = screen.query_one(RoleplayItemList)
        search = screen.query_one("#personas-library-search", Input)
        search.focus()
        await settle(pilot)
        await _search_settled(pilot, screen, "zzqx")
        assert screen._key_state().no_match_showing
        monkeypatch.setattr(
            personas_screen_module, "PERSONAS_SEARCH_DEBOUNCE_SECONDS", 600
        )
        search.value = ""
        await wait_until(
            pilot, lambda: screen.state.search_query == "", what="the emptied box"
        )
        await pilot.pause()
        state = screen._key_state()
        assert (state.search_active, state.no_match_showing) == (False, True)
        assert screen._search_debounce_timer is not None  # the read is held
        assert screen.focused is search
        await pilot.press("escape")
        await pilot.pause()
        assert screen.focused is item_list, screen.focused
        assert search.value == "" and screen.state.search_query == ""


async def _fifteen_escapes_keep_the_screen(pilot, screen, start: str) -> None:
    """Press Escape 15 times: the screen and the stack stay, and the ladder
    ends on the active kind's chip (rung 10), where Escape does nothing."""
    app = pilot.app
    depth = len(app.screen_stack)
    for step in range(15):
        await pilot.press("escape")
        assert len(app.screen_stack) == depth, (start, step)
        assert app.screen is screen, (start, step, app.screen)
    await settle(pilot)
    assert screen.focused is screen.query_one("#personas-mode-characters"), (
        start,
        screen.focused,
    )


async def test_fifteen_escapes_from_an_open_transcript_never_leave_the_screen(
    mock_app_instance, volume_348
):
    """AC#2 / I3 from a chat transcript (TASK-33910.65; the journeys file's
    sweep starts elsewhere): focus in the open transcript, the first Escape
    is rung 4, closing the transcript onto the chats list (a displayed
    control); then rung 7 to the list and rung 10 to the kind chip, and
    nothing after. Its preconditions are asserted, which
    ``test_personas_workbench``'s transcript case leaves out. On dev Escape
    in the transcript went back too, and from the chats list did nothing."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(160, 45), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        await _open_isolde_transcript(pilot, screen, volume_348)
        transcript = screen.query_one("#personas-conversation-transcript-view")
        scroll = screen.query_one("#personas-transcript-scroll")
        assert transcript.display and scroll in screen.focus_chain
        screen.set_focus(scroll)
        await pilot.pause()
        assert screen.focused is scroll
        await pilot.press("escape")
        conversations = screen.query_one("#personas-conversations-list")
        await wait_until(pilot, lambda: not transcript.display, what="rung 4")
        await settle(pilot)
        assert screen.focused is conversations, screen.focused
        assert conversations in screen.focus_chain
        await _fifteen_escapes_keep_the_screen(pilot, screen, "transcript")
        assert not transcript.display


async def test_fifteen_escapes_at_60_columns_never_leave_the_screen(
    mock_app_instance, volume_348
):
    """AC#2 / I3 in the one-pane layout (TASK-33910.65): at 60x24 arrival is
    on the work stage, and 15 Escapes go to the list (rung 7 shows the items
    stage first), then to the kind chip, and nothing after, never leaving
    the screen. On dev Escape on a work-pane button did nothing."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(60, 24), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        pane = screen.query_one("#personas-library-pane")
        assert not pane.display and screen.query_one("#personas-work-area").display
        assert screen.focused is not None and pane not in screen.focused.ancestors
        await _fifteen_escapes_keep_the_screen(pilot, screen, "60x24")
        assert pane.display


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


@pytest.mark.parametrize("mode", _KINDS)
async def test_the_footer_follows_a_search_that_stops_matching(
    mock_app_instance, volume_348, mode
):
    """I3 (spec 4.8): in the search box the Escape chip names the rung that
    will run, ``esc leave field`` while rows match and ``esc clear search``
    once the list says nothing matches (owner decision D9). The footer
    changes when the rows land, with focus still in the box. Each kind
    paints its rows at its own site, and each re-projects the footer there
    (TASK-33910.65: one case per kind)."""
    _seed_every_kind(mock_app_instance, volume_348)
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        if mode != "characters":
            await _show_kind(pilot, screen, mode)
        assert screen.state.active_mode == mode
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


@pytest.mark.parametrize("where", ["persona editor", "lore entries"])
async def test_an_open_select_menu_advertises_escape_as_close_menu(
    mock_app_instance, volume_348, where
):
    """Spec 4.5 rung 1 (I3, AC#3): while a Select's menu is open the footer
    reads ``esc close menu``, the rung that runs: the menu's own Escape
    closes it, focus goes back to the Select, and the persona editor stays
    open (a read view's Entries tab keeps its loaded book). In the editors
    this exists on dev (``esc back``) and in read views it is new with B3
    (``esc to list``); B3 fixes both."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(160, 45), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        if where == "persona editor":
            await _open_editor(pilot, screen, "persona")
            selector = "#personas-editor-mode"
        else:
            book = await _lore_book_shown(pilot, screen, volume_348)
            await select_roleplay_item(pilot, screen, book)
            selector = "#personas-lore-entry-position"
        # The lore detail view mounts on first use (``_build_center_view``),
        # after the selection returns: query its Select only once it is laid
        # out (NoMatches at load 52-78 otherwise, 3 of 3 runs alone,
        # 2026-12-10).
        await wait_until(pilot, lambda: _laid_out(screen, selector), what=selector)
        select = screen.query_one(selector)
        await wait_until(pilot, lambda: select in screen.focus_chain, what=selector)
        loaded = screen.state.selected_entity_id
        select.focus()
        await settle(pilot)
        await pilot.press("enter")
        await wait_until(pilot, lambda: select.expanded, what="the open menu")
        await settle(pilot)
        assert screen.focused is not None and screen.focused.parent is select
        footer = screen.query_one(AppFooterStatus)
        chips = footer.shortcut_text.split(" | ")
        assert "esc close menu" in chips, footer.shortcut_text
        assert not [
            chip
            for chip in chips
            if chip.startswith("esc ") and chip != "esc close menu"
        ]
        await pilot.press("escape")
        await wait_until(pilot, lambda: not select.expanded, what="the closed menu")
        await settle(pilot)
        assert screen.focused is select, screen.focused
        assert pilot.app.screen is screen
        if where == "persona editor":
            assert screen._edit_mode == "create"
            assert screen.query_one("#ccp-persona-editor-view").display
        else:
            assert loaded is not None and screen.state.selected_entity_id == loaded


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
#: The screen action Escape must reach. Enter's binding is the focused
#: widget's own; ``ctrl+s`` is a key-table row, checked against its actions.
_CHIP_ACTIONS = {"escape": "roleplay_escape"}
#: From a text field Escape reaches the priority binding (TASK-33910.53).
_TEXT_CHIP_ACTIONS = {"escape": "roleplay_escape_field"}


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
        typing = expected_ctx in ("LIST_TEXT", "WORK_TEXT")
        chip_actions = _TEXT_CHIP_ACTIONS if typing else _CHIP_ACTIONS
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
                elif key == "enter":
                    assert active[key].node is screen.focused, (action, active[key])
                else:
                    bound = parse(active[key].binding.action)[1]
                    assert bound == chip_actions[key], (action, bound)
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
                # The chip ends in ``on_descendant_focus``/``_blur``, which
                # run only once DescendantFocus/DescendantBlur have bubbled up
                # to the screen. One pause sets focus (``focus()`` is an app
                # ``call_later``, drained first in first out) but waits only
                # for messages queued before it, not for that chain: at load
                # 106 the footer still led with the chip (2026-12-10).
                sort = screen.query_one("#personas-library-sort")
                sort.focus()
                await wait_until(
                    pilot,
                    lambda sort=sort: (
                        screen.focused is sort and screen._stray_save_chip is None
                    ),
                    what="the focus move to end the chip",
                )
            await pilot.pause()
            assert not footer.shortcut_text.startswith(chip), leave
            screen.query_one(RoleplayItemList).focus()
            await pilot.pause()


async def test_a_click_from_nothing_focused_ends_the_stray_chip(
    mock_app_instance, volume_348
):
    """Spec 4.8 L6: with nothing focused (a control that disabled itself
    dropped focus) a stray Ctrl+S shows the chip, and a click into the
    search box ends it. No blur comes first, so the focus handler alone
    ends it (TASK-33910.65; the list-to-button move in the test above also
    blurs). New with B3: dev has no chip."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        footer = screen.query_one(AppFooterStatus)
        chip = f"{_NOTHING_TO_SAVE} | "
        screen.set_focus(None)
        await pilot.pause()
        assert screen.focused is None
        await pilot.press("ctrl+s")
        await pilot.pause()
        assert screen.focused is None
        assert footer.shortcut_text.startswith(chip), footer.shortcut_text
        assert await pilot.click("#personas-library-search")
        search = screen.query_one("#personas-library-search", Input)
        await wait_until(pilot, lambda: screen.focused is search, what="the click")
        await pilot.pause()
        assert not footer.shortcut_text.startswith(chip), footer.shortcut_text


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


# ---- Frame slice B3: a marks action a narrower bar drops (the B2a carry-over, I1; AC#17) ----


class _CoveringModal(ModalScreen):
    """A modal over Roleplay while the terminal resizes (the Export picker's
    place in the user's path)."""

    def compose(self):
        yield Button("OK", id="covering-modal-ok")


#: (the focused marks action, a modal covers Roleplay during the resize,
#: whether the narrower bar still shows it).
_MARKS_RESIZE_CASES = {
    "Export": ("export", False, False),
    "Clear": ("clear", False, False),
    "modal": ("export", True, False),
    "Delete": ("delete", False, True),
}


@pytest.mark.parametrize("case", list(_MARKS_RESIZE_CASES))
async def test_focus_on_a_marks_action_that_a_resize_hides_moves_to_the_list(
    case, mock_app_instance, volume_348
):
    """I1 (the B2a carry-over): a narrower bar drops Clear, then Export.

    On dev the dropped button kept focus until Textual blurred it, and its
    reset moved focus to the bar's next visible sibling, Delete, a move the
    user never made. The pane now hands focus to the list, as the no-match
    block and the hidden bar already did, also when the resize happens
    under a modal (the pane reads its own screen's focus, not the modal's).
    Delete, which the narrower bar keeps, keeps the focus.
    """
    action, covered, kept = _MARKS_RESIZE_CASES[case]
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
        if covered:
            pilot.app.push_screen(_CoveringModal())
            await wait_until(
                pilot,
                lambda: isinstance(pilot.app.screen, _CoveringModal),
                what="the modal",
            )
        await pilot.resize_terminal(80, 24)
        await settle(pilot)
        if covered:
            pilot.app.pop_screen()
            await wait_until(pilot, lambda: pilot.app.screen is screen, what="back")
            await settle(pilot)
        assert button.display is kept
        assert screen.query_one("#personas-library-marks-delete", Button).display
        expected = button if kept else screen.query_one(RoleplayItemList)
        assert screen.focused is expected, screen.focused
        assert len(screen._marked_rows) == 2


# ---- B3 follow-up TASK-33910.61: the focus-steal check reads Roleplay's own focus ----


class _FieldModal(ModalScreen):
    """A modal with its own text field over Roleplay (a rename prompt's place)."""

    def compose(self):
        yield Input(id="field-modal-input")
        yield Button("OK", id="field-modal-ok")


#: (Roleplay's own focus, the modal's focus, a Roleplay focus move is blocked).
_STEAL_UNDER_MODAL_CASES = {
    "modal field": ("#personas-library-sort", "#field-modal-input", False),
    "Roleplay field": ("#personas-library-search", "#field-modal-ok", True),
}


@pytest.mark.parametrize("case", list(_STEAL_UNDER_MODAL_CASES))
async def test_the_focus_steal_check_reads_roleplays_focus_under_a_modal(
    case, mock_app_instance, volume_348
):
    """TASK-33910.61: ``_focus_steal_blocked`` reads Roleplay's own focus, as
    ``PersonasLibraryPane`` does since B3 (AC#17). A modal's focused field
    neither blocks a Roleplay focus move nor, with the modal's button
    focused, lets one take Roleplay's search box. On dev and B3 it read
    ``app.focused``, the modal's focus, which got both wrong; this change
    fixes it."""
    own_id, modal_id, blocked = _STEAL_UNDER_MODAL_CASES[case]
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        own = screen.query_one(own_id)
        screen.set_focus(own)
        await settle(pilot)
        modal = _FieldModal()
        pilot.app.push_screen(modal)
        await wait_until(
            pilot,
            lambda: pilot.app.screen is modal and _laid_out(modal, modal_id),
            what="the modal",
        )
        modal.set_focus(modal.query_one(modal_id))
        await pilot.pause()
        assert pilot.app.focused is modal.query_one(modal_id)
        assert screen.focused is own
        assert screen._focus_steal_blocked() is blocked
        screen._focus_library_list()
        await pilot.pause()
        expected = own if blocked else screen.query_one(RoleplayItemList)
        assert screen.focused is expected, screen.focused
        assert pilot.app.focused is modal.query_one(modal_id)


# ---- B3 follow-up TASK-33910.55: the guard's Save and continue reads Ctrl+S's table ----


async def test_save_and_continue_never_presses_a_save_whose_container_is_hidden(
    mock_app_instance, volume_348, monkeypatch
):
    """TASK-33910.55: the leave guard's "Save and continue" presses only a
    Save whose containers up to the editor view are all displayed, as Ctrl+S
    does (``test_ctrl_s_never_presses_a_save_whose_container_is_hidden``):
    with the Save's toolbar hidden it presses nothing, and the recovery
    prompt keeps the draft. On dev and B3 the guard's worker checked only the
    editor view (latent: no container hides a Save today); this change fixes
    it."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(160, 45), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        await _open_editor(pilot, screen, "character")
        name = screen.query_one("#personas-char-editor-name", Input)
        name.value = "Never Saved"
        await wait_until(
            pilot, lambda: screen.state.has_unsaved_changes, what="the dirty draft"
        )
        save = screen.query_one("#personas-char-editor-save", Button)
        presses = _record_presses(monkeypatch, save)
        save.parent.display = False
        screen.query_one(RoleplayItemList).focus()
        await settle(pilot)
        assert save.display
        decision = screen.run_worker(
            screen.confirm_navigation(), group="test-roleplay-save-navigation"
        )
        await wait_until(
            pilot,
            lambda: _laid_out(pilot.app.screen, "#roleplay-draft-save-continue"),
            what="the leave guard",
        )
        assert await pilot.click("#roleplay-draft-save-continue")
        await wait_until(
            pilot,
            lambda: _laid_out(pilot.app.screen, "#roleplay-draft-recovery-stay"),
            what="the recovery prompt",
        )
        assert presses == []
        assert await pilot.click("#roleplay-draft-recovery-stay")
        assert await asyncio.wait_for(decision.wait(), 10) is False
        assert screen.state.has_unsaved_changes
        assert name.value == "Never Saved"


@pytest.mark.parametrize("editor", list(_SAVE_CONTROLS))
async def test_the_guard_save_worker_presses_only_a_save_whose_containers_show(
    mock_app_instance, volume_348, monkeypatch, editor
):
    """TASK-33910.55: the guard's save worker (``action_personas_save``) reads
    the view-to-Save table Ctrl+S reads, for both editors, from any focus:
    one press while the Save's containers show, none once its toolbar is
    hidden. On dev and B3 the worker kept its own table and pressed the
    hidden Save; this change fixes it."""
    service, _ = _persona_service(_personas(3))
    mock_app_instance.character_persona_scope_service = service
    _field_id, save_id, _cancel_id = _SAVE_CONTROLS[editor]
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(160, 45), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        await _open_editor(pilot, screen, editor)
        save = screen.query_one(save_id, Button)
        presses = _record_presses(monkeypatch, save)
        screen.query_one(RoleplayItemList).focus()
        await settle(pilot)
        screen.action_personas_save()
        assert presses == [save.id]
        save.parent.display = False
        await pilot.pause()
        assert save.display
        screen.action_personas_save()
        assert presses == [save.id]


# ---- B3 follow-up TASK-33910.54: typing in a field ends the stray Ctrl+S chip ----

#: The text fields where a stray Ctrl+S shows the chip and the next letters
#: are typed, never passed to the screen's ``on_key``. The two searches stop
#: their ``Input.Changed`` in their panes and re-post it.
_STRAY_CHIP_FIELDS = {
    "search box": "#personas-library-search",
    "preview input": "#personas-preview-input",
    "conversations search": "#personas-conversations-search",
}


@pytest.mark.parametrize("field", list(_STRAY_CHIP_FIELDS))
async def test_typing_in_a_field_ends_the_stray_ctrl_s_chip(
    mock_app_instance, volume_348, field
):
    """TASK-33910.54 (spec 4.8 L6): a stray Ctrl+S in the items search box,
    the preview input or the character's conversations search leads the
    footer with the chip, and the first changed character ends it; the
    field keeps focus and the letter. New with B3 (dev has no chip), where
    the chip outlived typing; this change fixes it."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(160, 45), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        await wait_until(
            pilot,
            lambda: screen.state.selected_entity_id is not None,
            what="the auto-selected character",
        )
        box = screen.query_one(_STRAY_CHIP_FIELDS[field], Input)
        if field == "preview input":
            # The preview is a collapsed section until its toggle opens it.
            await settle(pilot)
            assert await pilot.click("#personas-preview-toggle")
        await wait_until(pilot, lambda: box in screen.focus_chain, what=field)
        box.focus()
        await settle(pilot)
        assert screen.focused is box
        footer = screen.query_one(AppFooterStatus)
        chip = f"{_NOTHING_TO_SAVE} | "
        await pilot.press("ctrl+s")
        await pilot.pause()
        assert footer.shortcut_text.startswith(chip)
        await pilot.press("a")
        await pilot.pause()
        assert box.value == "a"
        assert screen.focused is box
        assert not footer.shortcut_text.startswith(chip), footer.shortcut_text


#: TextAreas outside the editors' Save regions (a chat dictionary's), each
#: with another text area the app sets while the chip shows.
_STRAY_CHIP_TEXT_AREAS = {
    "dictionary try-it sample": (
        "#personas-dict-tryit-sample",
        "#personas-dict-description",
    ),
    "dictionary description": (
        "#personas-dict-description",
        "#personas-dict-tryit-sample",
    ),
}


@pytest.mark.parametrize("field", list(_STRAY_CHIP_TEXT_AREAS))
async def test_typing_in_a_text_area_ends_the_stray_ctrl_s_chip(
    mock_app_instance, stub_characters, fake_dict_service, field
):
    """TASK-33910.54 AC#3 (spec 4.8 L6): a stray Ctrl+S in a TextArea outside
    the editors' Save regions leads the footer with the chip. A set the app
    makes on another, unfocused text area keeps it (not the user typing);
    the first typed character ends it. New with B3 (dev has no chip), where
    no TextArea ended it; this change fixes it."""
    typed_id, other_id = _STRAY_CHIP_TEXT_AREAS[field]
    app = PersonasTestApp(mock_app_instance)
    async with app.run_test(size=(200, 60)) as pilot:
        screen = await _enter_dictionaries(pilot)
        await _select_first(pilot, screen)
        area = screen.query_one(typed_id, TextArea)
        area.focus()
        await settle(pilot)
        assert screen.focused is area
        footer = screen.query_one(AppFooterStatus)
        chip = f"{_NOTHING_TO_SAVE} | "
        await pilot.press("ctrl+s")
        await pilot.pause()
        assert footer.shortcut_text.startswith(chip)
        other = screen.query_one(other_id, TextArea)
        other.text = "set by the app"
        await settle(pilot)
        assert other.text == "set by the app"
        assert footer.shortcut_text.startswith(chip), "an unfocused set ended it"
        before = area.text
        await pilot.press("a")
        await pilot.pause()
        assert len(area.text) == len(before) + 1
        assert screen.focused is area
        assert not footer.shortcut_text.startswith(chip), footer.shortcut_text


async def test_a_set_on_an_unfocused_input_keeps_the_stray_ctrl_s_chip(
    mock_app_instance, volume_348
):
    """TASK-33910.54 (review minor 2): only the focused field's change ends
    the chip. A value the app sets on an Input that does not hold focus (a
    detail load, an editor populating, the preview's clear after a send)
    posts ``Input.Changed`` too, and keeps the chip; here the preview input
    is set while the list holds focus. This change adds the rule."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=(160, 45), character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        await wait_until(
            pilot,
            lambda: screen.state.selected_entity_id is not None,
            what="the auto-selected character",
        )
        preview = screen.query_one("#personas-preview-input", Input)
        screen.query_one(RoleplayItemList).focus()
        await settle(pilot)
        footer = screen.query_one(AppFooterStatus)
        chip = f"{_NOTHING_TO_SAVE} | "
        await pilot.press("ctrl+s")
        await pilot.pause()
        assert footer.shortcut_text.startswith(chip)
        preview.value = "set by the app"
        await settle(pilot)
        assert preview.value == "set by the app"
        assert isinstance(screen.focused, RoleplayItemList)
        assert footer.shortcut_text.startswith(chip), footer.shortcut_text


# ---- B3 follow-up TASK-33910.57: the readiness poll never strands focus on the chip ----


async def test_the_readiness_poll_moves_focus_off_the_blocked_chip_it_hides(
    mock_app_instance, volume_348, monkeypatch
):
    """TASK-33910.57 (spec I1): the chat provider becomes ready while the
    header's blocked chip holds focus. The forced readiness poll hides the
    chip and focus lands on the arrival target (the items list), never on
    the hidden chip or on nothing. New with B3 (the chip is a Tab stop since
    B3), where focus stayed on the hidden chip; this change fixes it."""
    async with open_styled_roleplay(
        "mock", mock_app_instance, size=SIZE, character_db=volume_348
    ) as pilot:
        screen = pilot.app.screen
        await _show_the_blocked_chip(pilot, screen, monkeypatch)
        chip = screen.query_one("#personas-header-blocked")
        screen.set_focus(chip)
        await settle(pilot)
        assert screen.focused is chip
        monkeypatch.setattr(
            screen.preview, "console_handoff_readiness", lambda: (True, None)
        )
        screen._poll_console_handoff_readiness()
        assert not chip.display
        target = screen.arrival_focus_target()
        assert isinstance(target, RoleplayItemList), target
        assert screen.focused is target, screen.focused
        await settle(pilot)
        assert screen.focused is screen.arrival_focus_target(), screen.focused
