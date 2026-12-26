"""Focused regression tests for Tier 2 Workflow #9 (Roleplay, Personas & Dictionaries/Lore UX fixes)."""

from __future__ import annotations

import asyncio

from pathlib import Path
from types import SimpleNamespace

import pytest
from textual.app import App, ComposeResult
from textual.widgets import Button, Input, Select, Static, Switch, TabbedContent, TextArea

from Tests.UI.test_personas_dictionaries import (
    FakeDictScopeService,
    PersonasTestApp,
    make_dict_record,
    patch_character_paging,
)
from Tests.UI.test_personas_lore import LorePersonasTestApp
from Tests.UI.test_personas_workbench import (
    CHARACTERS,
    StyledPersonasTestApp,
    _mounted,
    select_roleplay_item,
)
import tldw_chatbook.UI.CCP_Modules.ccp_character_handler as character_handler_module
from tldw_chatbook.Character_Chat.world_book_manager import WorldBookManager
from tldw_chatbook.Chat.console_live_work import (
    ConsoleLiveWorkLaunch,
    console_setup_staged_receipt,
)
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.UI.CCP_Modules.ccp_screen_ux_helpers import (
    focus_steal_blocked,
    sync_compact_inspector_collapse,
)
from tldw_chatbook.UI.Screens.personas_screen import (
    PersonasScreen,
    _DEMAND_CENTER_VIEW_SLOTS,
)
from tldw_chatbook.css import build_css, widget_css
from tldw_chatbook.Widgets.Persona_Widgets.personas_dictionary_detail import (
    PersonasDictionaryDetailWidget,
)
from tldw_chatbook.Widgets.Persona_Widgets.personas_dictionary_tryit import (
    PersonasDictionaryTryItWidget,
)
from tldw_chatbook.Widgets.Persona_Widgets.personas_lore_detail import (
    PersonasLoreDetailWidget,
)
from tldw_chatbook.Widgets.Persona_Widgets.personas_lore_tryit import (
    PersonasLoreTryItWidget,
)
from tldw_chatbook.Widgets.Persona_Widgets.roleplay_item_list import RoleplayItemList

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]


@pytest.fixture
def stub_characters(monkeypatch):
    monkeypatch.setattr(
        character_handler_module,
        "fetch_all_characters",
        lambda _db: [dict(c) for c in CHARACTERS],
    )
    monkeypatch.setattr(
        character_handler_module,
        "fetch_character_by_id",
        lambda _db, character_id: next(
            (dict(c) for c in CHARACTERS if str(c["id"]) == str(character_id)), None
        ),
    )
    patch_character_paging(monkeypatch)


@pytest.fixture
def seeded_lore_db(tmp_path):
    db = CharactersRAGDB(tmp_path / "wf9_lore.db", "wf9-client")
    manager = WorldBookManager(db)
    book_id = manager.create_world_book("Blackreach", description="Cavern city.")
    manager.create_world_book_entry(
        book_id, keys=["Warden"], content="Grim keeper of Blackreach."
    )
    yield db
    db.close_connection()


@pytest.fixture
def fake_dict_service(mock_app_instance):
    service = FakeDictScopeService([make_dict_record(1, name="Medical Terms")])
    mock_app_instance.chat_dictionary_scope_service = service
    mock_app_instance.character_persona_scope_service = service
    return service


async def test_wf9_01_demand_center_slots_toggle_cleanly_across_mode_switches(
    mock_app_instance, stub_characters, fake_dict_service, seeded_lore_db
):
    """WF9-01: inactive demand-mounted center slots stay display=False with zero blank 1fr leak."""
    mock_app_instance.chachanotes_db = seeded_lore_db
    app = StyledPersonasTestApp(mock_app_instance)
    async with app.run_test(size=(120, 40)) as pilot:
        screen = await _mounted(pilot)
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()

        # Enter Dictionaries and select one (mounts dictionary-detail slot).
        await pilot.click("#personas-mode-dictionaries")
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        await select_roleplay_item(pilot, screen, index=0)
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()

        assert screen.query_one("#personas-dictionary-detail-slot").display is True
        assert screen.query_one("#personas-lore-detail-slot").display is False

        # Switch to Lore and select one (mounts lore-detail slot, hides dictionary slot).
        await pilot.click("#personas-mode-lore")
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        await select_roleplay_item(pilot, screen, index=0)
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()

        assert screen.query_one("#personas-dictionary-detail-slot").display is False
        assert screen.query_one("#personas-lore-detail-slot").display is True
        assert screen.query_one("#personas-dictionary-detail-slot").region.height == 0

        # Switch back to Characters and verify ALL demand slots are hidden (0 height).
        await pilot.click("#personas-mode-characters")
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        for view_key, slot_selector in _DEMAND_CENTER_VIEW_SLOTS.items():
            slot = screen.query_one(slot_selector)
            assert slot.display is False, f"{view_key} slot leaked display=True"
            assert slot.region.height == 0, f"{view_key} slot leaked height={slot.region.height}"


async def test_wf9_01_tryit_panes_collapsed_by_default_and_dead_switch_removed(
    mock_app_instance, stub_characters, fake_dict_service, seeded_lore_db
):
    """WF9-01: Dictionary & Lore Try-It bodies start collapsed behind 1-line toggles; dead switch removed."""
    mock_app_instance.chachanotes_db = seeded_lore_db
    app = StyledPersonasTestApp(mock_app_instance)
    async with app.run_test(size=(120, 40)) as pilot:
        screen = await _mounted(pilot)
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()

        await pilot.click("#personas-mode-dictionaries")
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()

        dict_tryit = screen.query_one(PersonasDictionaryTryItWidget)
        assert dict_tryit.display is True
        assert screen.query_one("#personas-dict-tryit-body").display is False
        assert dict_tryit.region.height == 1
        assert "▸" in str(screen.query_one("#personas-dict-tryit-toggle", Button).label)

        await pilot.click("#personas-dict-tryit-toggle")
        await pilot.pause()
        assert screen.query_one("#personas-dict-tryit-body").display is True
        assert "▾" in str(screen.query_one("#personas-dict-tryit-toggle", Button).label)

        await pilot.click("#personas-mode-lore")
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()

        lore_tryit = screen.query_one(PersonasLoreTryItWidget)
        assert lore_tryit.display is True
        assert screen.query_one("#personas-lore-tryit-body").display is False
        assert lore_tryit.region.height == 1
        assert "▸" in str(screen.query_one("#personas-lore-tryit-toggle", Button).label)
        assert not list(screen.query("#personas-lore-tryit-pull-history"))
        assert lore_tryit.pull_history() is False


@pytest.mark.parametrize("size", [(120, 40), (80, 24)])
async def test_wf9_02_dictionary_and_lore_switches_visible_and_settings_scrollable(
    mock_app_instance, stub_characters, fake_dict_service, seeded_lore_db, size
):
    """WF9-02: Dictionary & Lore Switches render inside container at 120x40 and 80x24; Settings scroll."""
    mock_app_instance.chachanotes_db = seeded_lore_db
    app = StyledPersonasTestApp(mock_app_instance)
    async with app.run_test(size=size) as pilot:
        screen = await _mounted(pilot)
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()

        # Dictionaries: Entries switches + Settings Enabled switch + human strategy labels + scroll
        await pilot.click("#personas-mode-dictionaries")
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        await select_roleplay_item(pilot, screen, index=0)
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()

        dict_detail = screen.query_one(PersonasDictionaryDetailWidget)
        for sw_id in (
            "#personas-dict-entry-regex",
            "#personas-dict-entry-enabled",
            "#personas-dict-entry-case",
        ):
            sw = screen.query_one(sw_id, Switch)
            assert sw.region.width > 0
            assert sw.region.right <= dict_detail.region.right, f"{sw_id} clipped at {size}"

        screen.query_one("#personas-dict-tabs", TabbedContent).active = "personas-dict-tab-settings"
        await pilot.pause()
        assert screen.query_one("#personas-dict-settings-scroll")
        dict_enabled = screen.query_one("#personas-dict-enabled", Switch)
        assert dict_enabled.region.width > 0
        assert dict_enabled.region.right <= dict_detail.region.right
        strategy = screen.query_one("#personas-dict-strategy", Select)
        assert strategy.value == "sorted_evenly"
        option_labels = [str(prompt) for prompt, _val in strategy._options]
        assert any("Sorted evenly" in lbl for lbl in option_labels)
        assert not any("sorted_evenly" in lbl for lbl in option_labels)

        # Lore: Settings Recursive scanning + Enabled switches + scroll
        await pilot.click("#personas-mode-lore")
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        await select_roleplay_item(pilot, screen, index=0)
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()

        lore_detail = screen.query_one(PersonasLoreDetailWidget)
        screen.query_one("#personas-lore-tabs", TabbedContent).active = "personas-lore-tab-settings"
        await pilot.pause()
        assert screen.query_one("#personas-lore-settings-scroll")
        for sw_id in ("#personas-lore-recursive", "#personas-lore-enabled"):
            sw = screen.query_one(sw_id, Switch)
            assert sw.region.width > 0
            assert sw.region.right <= lore_detail.region.right, f"{sw_id} clipped at {size}"


async def test_wf9_03_switching_from_hidden_textarea_releases_focus_and_mode_keys_work(
    mock_app_instance, stub_characters, fake_dict_service, seeded_lore_db
):
    """WF9-03: leaving Dictionary/Lore while TextArea is focused moves focus to library list."""
    mock_app_instance.chachanotes_db = seeded_lore_db
    app = StyledPersonasTestApp(mock_app_instance)
    async with app.run_test(size=(120, 40)) as pilot:
        screen = await _mounted(pilot)
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()

        await pilot.click("#personas-mode-dictionaries")
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        await select_roleplay_item(pilot, screen, index=0)
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()

        replacement = screen.query_one("#personas-dict-entry-replacement", TextArea)
        replacement.focus()
        await pilot.pause()
        assert pilot.app.focused is replacement
        assert screen._focus_steal_blocked() is True

        # Switch away to Lore while replacement still holds focus -> hidden
        # TextArea must not trap focus; focus moves cleanly to library rows.
        await screen._switch_mode("lore")
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        assert pilot.app.focused is not replacement
        assert isinstance(pilot.app.focused, RoleplayItemList)
        assert pilot.app.focused.id == "personas-library-rows"
        assert screen._focus_steal_blocked() is False

        # Single-letter mode key 'c' works immediately without typing into hidden TextArea.
        await pilot.press("c")
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        assert screen.state.active_mode == "characters"


async def test_wf9_04_ctrl_s_saves_dictionary_and_lore_and_footer_hints_are_truthful(
    mock_app_instance, stub_characters, fake_dict_service, seeded_lore_db
):
    """WF9-04: Ctrl+S saves Dictionary & Lore Settings; s sort and space toggle hints match focus."""
    mock_app_instance.chachanotes_db = seeded_lore_db
    app = LorePersonasTestApp(mock_app_instance)
    async with app.run_test(size=(120, 40)) as pilot:
        screen = await _mounted(pilot)
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()

        # In Characters mode with focus on card/list, 's' cycles sort and footer shows 's sort'.
        assert "s sort" in screen._shortcut_context().render().lower()
        initial_sort = screen.state.sort_key
        screen.query_one("#personas-mode-characters", Button).focus()
        await pilot.pause()
        assert "s sort" in screen._shortcut_context().render().lower()
        await pilot.press("s")
        await pilot.pause()
        assert screen.state.sort_key != initial_sort

        # Focusing a text input hides 's sort'.
        screen.query_one("#personas-library-search", Input).focus()
        await pilot.pause()
        assert "s sort" not in screen._shortcut_context().render().lower()

        # Dictionaries: Ctrl+S saves Settings and footer advertises ctrl+s save;
        # space toggle is advertised ONLY while focus is on the library list.
        await pilot.click("#personas-mode-dictionaries")
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        await select_roleplay_item(pilot, screen, index=0)
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()

        screen.query_one("#personas-library-rows", RoleplayItemList).focus()
        await pilot.pause()
        rendered_on_list = screen._shortcut_context().render().lower()
        assert "ctrl+s save" not in rendered_on_list
        assert "space toggle" in rendered_on_list

        screen.query_one("#personas-dict-tabs", TabbedContent).active = "personas-dict-tab-settings"
        await pilot.pause()
        name_input = screen.query_one("#personas-dict-name", Input)
        name_input.focus()
        name_input.value = "Medical Terms Renamed"
        await pilot.pause()
        rendered_in_editor = screen._shortcut_context().render().lower()
        assert "ctrl+s save" in rendered_in_editor
        assert "space toggle" not in rendered_in_editor

        await pilot.press("ctrl+s")
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        assert fake_dict_service.records[1]["name"] == "Medical Terms Renamed"

        # Lore: Ctrl+S saves Lore Settings as well.
        await pilot.click("#personas-mode-lore")
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        await select_roleplay_item(pilot, screen, index=0)
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        screen.query_one("#personas-lore-tabs", TabbedContent).active = "personas-lore-tab-settings"
        await pilot.pause()
        lore_name = screen.query_one("#personas-lore-name", Input)
        lore_name.focus()
        lore_name.value = "Blackreach Updated"
        await pilot.pause()
        assert "ctrl+s save" in screen._shortcut_context().render().lower()

        await pilot.press("ctrl+s")
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        books = WorldBookManager(seeded_lore_db).list_world_books()
        assert any(b["name"] == "Blackreach Updated" for b in books)


async def test_wf9_05_no_false_empty_flash_and_initial_focus_on_library_list(
    mock_app_instance, stub_characters, monkeypatch
):
    """WF9-05: pre-load shows 'Loading characters…' (no false empty flash) and focuses library rows."""
    gate = asyncio.Event()
    original_refresh = character_handler_module.CCPCharacterHandler.refresh_character_list

    async def gated_refresh(self):
        await gate.wait()
        return await original_refresh(self)

    monkeypatch.setattr(
        character_handler_module.CCPCharacterHandler,
        "refresh_character_list",
        gated_refresh,
    )

    app = PersonasTestApp(mock_app_instance)
    async with app.run_test(size=(120, 40)) as pilot:
        screen = await _mounted(pilot)
        empty = screen.query_one("#personas-characters-empty", Static)
        assert empty.display is True
        assert "Loading characters" in str(empty.renderable)
        assert "No characters yet" not in str(empty.renderable)

        gate.set()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        await pilot.pause()
        assert isinstance(pilot.app.focused, RoleplayItemList)
        assert pilot.app.focused.id == "personas-library-rows"


async def test_wf9_06_staged_receipt_maps_personas_source_to_roleplay_draft():
    """WF9-06: 'personas' source maps to human-readable 'Roleplay draft' receipt copy."""
    launch = ConsoleLiveWorkLaunch.from_values(
        source="personas",
        title="Detective Sam",
        payload={"character_id": "1"},
        status="staged",
    )
    receipt = console_setup_staged_receipt(launch)
    assert "Roleplay draft" in receipt
    assert "personas evidence staged" not in receipt.lower()


@pytest.mark.parametrize("size", [(120, 40), (80, 24)])
async def test_wf9_standalone_dict_and_lore_detail_widgets_render_without_roleplay_sheet(
    tmp_path: Path, size
):
    """Standalone Dict & Lore detail widgets render unclipped switches using BUNDLED_CSS alone."""
    css_dir = Path(build_css.__file__).parent
    roleplay_src = (css_dir / "features" / "_roleplay.tcss").read_text(encoding="utf-8")
    assert ".personas-work-form-row" not in roleplay_src

    tokens = widget_css.resolve_variable_definitions(
        build_css.design_token_preamble(css_dir)
    )
    blocks = [
        widget_css.BundledBlock(
            module="personas_dictionary_detail",
            class_name="PersonasDictionaryDetailWidget",
            lineno=1,
            css=PersonasDictionaryDetailWidget.BUNDLED_CSS,
        ),
        widget_css.BundledBlock(
            module="personas_lore_detail",
            class_name="PersonasLoreDetailWidget",
            lineno=1,
            css=PersonasLoreDetailWidget.BUNDLED_CSS,
        ),
    ]
    own, scoped = widget_css.render_stylesheets(
        blocks, "Standalone WF9 detail test", variables=tokens, scope_every_selector=True
    )
    sheet_path = tmp_path / "standalone_detail.tcss"
    sheet_path.write_text(own + "\n" + scoped, encoding="utf-8")

    class _StandaloneDictApp(App):
        def __init__(self) -> None:
            super().__init__(css_path=str(sheet_path))

        def compose(self) -> ComposeResult:
            yield PersonasDictionaryDetailWidget(id="personas-dictionary-detail")

    dict_app = _StandaloneDictApp()
    async with dict_app.run_test(size=size) as pilot:
        widget = dict_app.query_one(PersonasDictionaryDetailWidget)
        labels = [str(s.renderable) for s in widget.query(".personas-work-form-label")]
        assert "Pattern" in labels
        assert "Group" in labels
        for sw_id in (
            "#personas-dict-entry-regex",
            "#personas-dict-entry-enabled",
            "#personas-dict-entry-case",
        ):
            sw = widget.query_one(sw_id, Switch)
            assert sw.region.width > 0
            assert sw.region.right <= widget.region.right, f"{sw_id} clipped standalone"

    class _StandaloneLoreApp(App):
        def __init__(self) -> None:
            super().__init__(css_path=str(sheet_path))

        def compose(self) -> ComposeResult:
            yield PersonasLoreDetailWidget(id="personas-lore-detail")

    lore_app = _StandaloneLoreApp()
    async with lore_app.run_test(size=size) as pilot:
        widget = lore_app.query_one(PersonasLoreDetailWidget)
        widget.query_one("#personas-lore-tabs", TabbedContent).active = (
            "personas-lore-tab-settings"
        )
        await pilot.pause()
        for sw_id in ("#personas-lore-recursive", "#personas-lore-enabled"):
            sw = widget.query_one(sw_id, Switch)
            assert sw.region.width > 0
            assert sw.region.right <= widget.region.right, f"{sw_id} clipped standalone"


async def test_wf9_compact_inspector_collapse_expand_widen_and_detached_guard(
    mock_app_instance,
):
    """Compact inspector auto-collapses, respects user expand, restores on widen; detached guard safe."""
    fake_screen = SimpleNamespace(
        _inspector_rail_collapsed=False,
        _inspector_auto_collapsed_for_compact=False,
        _inspector_compact_user_expanded=False,
    )
    sync_compact_inspector_collapse(fake_screen, compact=True, narrow=False)
    assert fake_screen._inspector_rail_collapsed is True
    assert fake_screen._inspector_auto_collapsed_for_compact is True

    # User explicitly re-expands while still compact -> stays open on next sync.
    fake_screen._inspector_rail_collapsed = False
    fake_screen._inspector_auto_collapsed_for_compact = False
    fake_screen._inspector_compact_user_expanded = True
    sync_compact_inspector_collapse(fake_screen, compact=True, narrow=False)
    assert fake_screen._inspector_rail_collapsed is False

    # Widening clears user-expanded override and restores an auto-collapsed inspector.
    fake_screen._inspector_rail_collapsed = True
    fake_screen._inspector_auto_collapsed_for_compact = True
    sync_compact_inspector_collapse(fake_screen, compact=False, narrow=False)
    assert fake_screen._inspector_rail_collapsed is False
    assert fake_screen._inspector_auto_collapsed_for_compact is False
    assert fake_screen._inspector_compact_user_expanded is False

    # Detached PersonasScreen never raises NoActiveAppError in focus_steal_blocked.
    detached = PersonasScreen(mock_app_instance)
    assert focus_steal_blocked(detached) is False


async def test_wf9_ctrl_s_noop_off_settings_tab_and_tryit_collapse_focus_handback(
    mock_app_instance, stub_characters, fake_dict_service, seeded_lore_db
):
    """Ctrl+S is a no-op off Settings tab or when disabled; Try-It collapse hands focus to toggle."""
    mock_app_instance.chachanotes_db = seeded_lore_db
    app = LorePersonasTestApp(mock_app_instance)
    async with app.run_test(size=(120, 40)) as pilot:
        screen = await _mounted(pilot)
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()

        await pilot.click("#personas-mode-dictionaries")
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        await select_roleplay_item(pilot, screen, index=0)
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()

        # On Entries tab (not Settings), Ctrl+S does NOT save Settings edits.
        dict_name_input = screen.query_one("#personas-dict-name", Input)
        dict_name_input.value = "Should Not Save"
        assert screen._can_save_current_view() is False
        await pilot.press("ctrl+s")
        await pilot.pause()
        assert fake_dict_service.records[1]["name"] == "Medical Terms"

        # On Settings tab with disabled Save button, Ctrl+S is also gated off.
        screen.query_one("#personas-dict-tabs", TabbedContent).active = (
            "personas-dict-tab-settings"
        )
        await pilot.pause()
        save_btn = screen.query_one("#personas-dict-settings-save", Button)
        save_btn.disabled = True
        assert screen._can_save_current_view() is False
        save_btn.disabled = False
        # Restore original name so switching to Lore does not open unsaved-changes modal.
        dict_name_input.value = "Medical Terms"
        await pilot.pause()

        # Dictionary Try-It collapse() returns focus from hidden sample TextArea to toggle button.
        dict_tryit = screen.query_one(PersonasDictionaryTryItWidget)
        dict_tryit.expand()
        await pilot.pause()
        sample = screen.query_one("#personas-dict-tryit-sample", TextArea)
        sample.focus()
        await pilot.pause()
        assert pilot.app.focused is sample
        dict_tryit.collapse()
        await pilot.pause()
        assert pilot.app.focused is screen.query_one("#personas-dict-tryit-toggle", Button)

        # Lore Try-It collapse() also returns focus from hidden sample TextArea to toggle button.
        await pilot.click("#personas-mode-lore")
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        lore_tryit = screen.query_one(PersonasLoreTryItWidget)
        lore_tryit.expand()
        await pilot.pause()
        lore_sample = screen.query_one("#personas-lore-tryit-sample", TextArea)
        lore_sample.focus()
        await pilot.pause()
        assert pilot.app.focused is lore_sample
        lore_tryit.collapse()
        await pilot.pause()
        assert pilot.app.focused is screen.query_one("#personas-lore-tryit-toggle", Button)
