"""Mounted tests for the Personas library pane."""

from dataclasses import fields

import pytest
from textual.app import App

# Harness apps load the consolidated widget CSS the real app loads
# (TASK-15450); without it the widgets under test mount unstyled.
from Tests.UI.consolidated_css import ConsolidatedCSSApp
from textual.widgets import Button, Input, Static

from Tests.UI.roleplay_frame_harness import (
    highlighted_item_id,
    item_at,
    select_roleplay_item,
    visible_item_ids,
)
from tldw_chatbook.Widgets.Persona_Widgets.personas_library_pane import (
    LibraryRow,
    PersonasLibraryPane,
    RoleplayItemList,
)
from tldw_chatbook.Widgets.Persona_Widgets.personas_messages import (
    PersonaActionRequested,
    PersonaEntitySelected,
    PersonaSearchChanged,
)

pytestmark = pytest.mark.asyncio


class LibraryPaneApp(ConsolidatedCSSApp):
    def compose(self):
        yield PersonasLibraryPane(id="personas-library-pane")


async def test_library_row_has_only_selection_and_display_state():
    """Library rows carry selection state, never the human user's identity."""
    assert tuple(field.name for field in fields(LibraryRow)) == (
        "item_id",
        "kind",
        "name",
        "meta",
        "state",
        "short",
    )


async def test_pane_renders_search_toolbar_and_empty_state():
    app = LibraryPaneApp()
    async with app.run_test() as pilot:
        pane = pilot.app.query_one(PersonasLibraryPane)
        assert pilot.app.query_one("#personas-library-search", Input)
        assert pilot.app.query_one("#personas-library-new", Button)
        assert pilot.app.query_one("#personas-library-import", Button)
        await pane.update_rows((), total=0)
        await pilot.pause()
        empty = pilot.app.query_one("#personas-library-empty", Static)
        assert "No characters yet" in str(empty.renderable)


async def test_update_rows_renders_rows_and_count():
    app = LibraryPaneApp()
    async with app.run_test() as pilot:
        pane = pilot.app.query_one(PersonasLibraryPane)
        rows = (
            LibraryRow(item_id="1", kind="character", name="Detective Sam"),
            LibraryRow(item_id="2", kind="character", name="Tutor"),
        )
        await pane.update_rows(rows, total=2)
        await pilot.pause()
        assert len(visible_item_ids(pilot.app.screen)) == 2
        # OBSOLETE (D14-A): spec 1.5.3 (R24) drops the list's unsaved marker;
        # the old ``is-unsaved`` row-class assertion is deleted.
        # B2a (spec 1.5.1): the count is the pane's top-border title.
        assert str(pane.border_title) == "Characters 2"


async def test_unfiltered_count_line_stays_empty():
    """F-033: the unfiltered total renders once (header purpose line), never
    duplicated at the bottom of the library pane. Singularization of the
    total (task-445) is still covered by the filtered-count tests."""
    app = LibraryPaneApp()
    async with app.run_test() as pilot:
        pane = pilot.app.query_one(PersonasLibraryPane)
        await pane.update_rows(
            (LibraryRow(item_id="1", kind="character", name="Detective Sam"),),
            total=1,
        )
        await pilot.pause()
        assert str(pane.border_title) == "Characters 1"
        assert str(pane.border_subtitle) == ""  # nothing loaded: no #N of M


async def test_singular_filtered_count_uses_singular_noun():
    """A filtered total of 1 (e.g. '1 of 1 dictionaries') must also read
    singular: '1 of 1 dictionary'."""
    app = LibraryPaneApp()
    async with app.run_test() as pilot:
        pane = pilot.app.query_one(PersonasLibraryPane)
        await pane.update_rows(
            (LibraryRow(item_id="1", kind="character", name="Only One"),),
            total=1,
            filtered=True,
        )
        await pilot.pause()
        # B2a: "1 of 1" in the title; the kind word comes from the list's kind.
        assert str(pane.border_title) == "Characters 1 of 1"


async def test_filtered_count_shows_n_of_m():
    app = LibraryPaneApp()
    async with app.run_test() as pilot:
        pane = pilot.app.query_one(PersonasLibraryPane)
        await pane.update_rows(
            (LibraryRow(item_id="1", kind="character", name="Detective Sam"),),
            total=12,
            filtered=True,
        )
        await pilot.pause()
        assert str(pane.border_title) == "Characters 1 of 12"


async def test_row_press_posts_persona_entity_selected():
    received = []

    class CaptureApp(LibraryPaneApp):
        def on_persona_entity_selected(self, message: PersonaEntitySelected) -> None:
            received.append(
                (message.entity_kind, message.entity_id, message.entity_name)
            )

    app = CaptureApp()
    async with app.run_test() as pilot:
        pane = pilot.app.query_one(PersonasLibraryPane)
        await pane.update_rows(
            (LibraryRow(item_id="7", kind="character", name="Detective Sam"),),
            total=1,
        )
        await pilot.pause()
        await select_roleplay_item(pilot, pilot.app.screen, "character:7", via="click")
        await pilot.pause()
    assert received == [("character", "7", "Detective Sam")]


async def test_search_input_posts_search_changed_and_new_posts_create_action():
    searches = []
    actions = []

    class CaptureApp(LibraryPaneApp):
        def on_persona_search_changed(self, message: PersonaSearchChanged) -> None:
            searches.append(message.query)

        def on_persona_action_requested(self, message: PersonaActionRequested) -> None:
            actions.append(message.action)

    app = CaptureApp()
    async with app.run_test() as pilot:
        search = pilot.app.query_one("#personas-library-search", Input)
        search.value = "sam"
        await pilot.pause()
        await pilot.click("#personas-library-new")
        await pilot.pause()
        await pilot.click("#personas-library-import")
        await pilot.pause()
    assert searches[-1] == "sam"
    # Frame slice B2b: New opens the New chooser ("create" on dev).
    assert actions == ["new", "import"]


async def test_mark_active_row_applies_is_active_to_selected_only():
    app = LibraryPaneApp()
    async with app.run_test() as pilot:
        pane = pilot.app.query_one(PersonasLibraryPane)
        await pane.update_rows(
            (
                LibraryRow(item_id="1", kind="character", name="Detective Sam"),
                LibraryRow(item_id="2", kind="character", name="Tutor"),
            ),
            total=2,
        )
        await pilot.pause()
        pane.mark_active_row("character", "2")
        # SEMANTIC (D14-A): the active marker is the gutter glyph, not a class.
        assert item_at(pilot.app.screen, "character:2").active
        assert not item_at(pilot.app.screen, "character:1").active
        # The list highlight follows the active row for keyboard continuity.
        assert highlighted_item_id(pilot.app.screen) == "character:2"


async def test_toolbar_and_rows_carry_shared_flat_button_classes():
    app = LibraryPaneApp()
    async with app.run_test() as pilot:
        pane = pilot.app.query_one(PersonasLibraryPane)
        assert pilot.app.query_one("#personas-library-new", Button).has_class(
            "console-action-secondary"
        )
        assert pilot.app.query_one("#personas-library-import", Button).has_class(
            "console-action-secondary"
        )
        await pane.update_rows(
            (LibraryRow(item_id="1", kind="character", name="Detective Sam"),),
            total=1,
        )
        await pilot.pause()
        # SEMANTIC (D14-A): rows are option lines styled by the list's
        # component classes; the per-row widget classes no longer exist.
        assert isinstance(
            pilot.app.query_one("#personas-library-rows"), RoleplayItemList
        )
        assert visible_item_ids(pilot.app.screen) == ("character:1",)


async def test_active_row_keeps_subdued_and_is_active_markers():
    """The loaded row reads as loaded without a per-row widget class.

    On dev the row was a ``ListItem`` whose ``is-active`` class a sheet rule
    styled; since frame slice B2a (spec 1.5.3) rows are option lines, and
    the loaded one carries the gutter's loaded glyph and a bold name in its
    own prompt, which this test reads.
    """
    app = LibraryPaneApp()
    async with app.run_test() as pilot:
        pane = pilot.app.query_one(PersonasLibraryPane)
        await pane.update_rows(
            (
                LibraryRow(item_id="1", kind="character", name="Detective Sam"),
                LibraryRow(item_id="2", kind="character", name="Tutor"),
            ),
            total=2,
        )
        await pilot.pause()
        pane.mark_active_row("character", "1")
        # SEMANTIC (D14-A): spec 1.5.3 renders the loaded row as gutter
        # glyph + bold name, so the class-cascade contract becomes a prompt check.
        active = item_at(pilot.app.screen, "character:1")
        assert active.active
        prompt = (
            pilot.app.query_one("#personas-library-rows").get_option_at_index(0).prompt
        )
        assert any(str(span.style) == "bold" for span in prompt.spans)
        assert not item_at(pilot.app.screen, "character:2").active


async def test_import_is_shown_in_every_mode_and_the_empty_copy_names_it():
    """Frame slice B2b: one Import picker for every kind. On dev Personas hid
    Import (task-443) and its empty copy said "use New"."""
    app = LibraryPaneApp()
    async with app.run_test() as pilot:
        pane = pilot.app.query_one(PersonasLibraryPane)
        import_button = pilot.app.query_one("#personas-library-import", Button)
        for mode in ("personas", "characters", "lore", "dictionaries"):
            pane.set_mode(mode)
            assert import_button.display is True, mode
        assert not pilot.app.query("#personas-library-import-actor-pack")
        # AC#10 and AC#11: Duplicate (Task 1) and New Actor Pack (Task 2)
        # left the toolbar as well.
        assert not pilot.app.query("#personas-library-duplicate")
        assert not pilot.app.query("#personas-library-new-actor-pack")
        pane.set_mode("personas")
        await pane.update_rows((), total=0)
        await pilot.pause()
        empty = pilot.app.query_one("#personas-library-empty", Static)
        assert (
            str(empty.renderable) == "No personas yet - use New or Import to add one."
        )


async def test_update_rows_twice_in_same_tick_does_not_crash():
    app = LibraryPaneApp()
    async with app.run_test() as pilot:
        pane = pilot.app.query_one(PersonasLibraryPane)
        rows_a = (LibraryRow(item_id="1", kind="character", name="First"),)
        rows_b = (LibraryRow(item_id="2", kind="character", name="Second"),)
        await pane.update_rows(rows_a, total=1)
        await pane.update_rows(rows_b, total=1)
        await pilot.pause()
        assert visible_item_ids(pilot.app.screen) == ("character:2",)
        assert item_at(pilot.app.screen, 0).name == "Second"


async def test_arrow_navigation_and_enter_selects():
    """Down/Down highlights the second row without selecting; Enter selects it."""
    received = []

    class CaptureApp(LibraryPaneApp):
        def on_persona_entity_selected(self, message: PersonaEntitySelected) -> None:
            received.append(
                (message.entity_kind, message.entity_id, message.entity_name)
            )

    app = CaptureApp()
    async with app.run_test() as pilot:
        pane = pilot.app.query_one(PersonasLibraryPane)
        await pane.update_rows(
            (
                LibraryRow(item_id="1", kind="character", name="Detective Sam"),
                LibraryRow(item_id="2", kind="character", name="Tutor"),
                LibraryRow(item_id="3", kind="character", name="Navigator"),
            ),
            total=3,
        )
        await pilot.pause()
        pilot.app.query_one("#personas-library-rows").focus()
        await pilot.pause()
        await pilot.press("down")
        await pilot.press("down")
        await pilot.pause()
        # Arrow browsing alone must never fire a selection (guards/dirty
        # prompts stay quiet until the user explicitly commits with Enter).
        assert received == []
        await pilot.press("enter")
        await pilot.pause()
    assert received == [("character", "2", "Tutor")]


async def test_search_enter_jumps_to_results():
    """Enter in the search input focuses the list and tells the screen.

    The screen owns the cursor's landing on the first match (TASK-33910.35):
    the pane alone only jumps into the list, and ``land_on_first`` is what the
    screen calls when the searched rows are in."""
    received = []
    submitted = []

    class CaptureApp(LibraryPaneApp):
        def on_persona_entity_selected(self, message: PersonaEntitySelected) -> None:
            received.append(message.entity_id)

        def on_persona_search_submitted(self, message) -> None:
            submitted.append(message)

    app = CaptureApp()
    async with app.run_test() as pilot:
        pane = pilot.app.query_one(PersonasLibraryPane)
        await pane.update_rows(
            (
                LibraryRow(item_id="1", kind="character", name="Detective Sam"),
                LibraryRow(item_id="2", kind="character", name="Tutor"),
            ),
            total=2,
        )
        await pilot.pause()
        search = pilot.app.query_one("#personas-library-search", Input)
        search.focus()
        await pilot.pause()
        search.value = "sam"
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        assert pilot.app.focused is pilot.app.query_one("#personas-library-rows")
        assert len(submitted) == 1
        assert highlighted_item_id(pilot.app.screen) is None
        pane.land_on_first()
        await pilot.pause()
        assert highlighted_item_id(pilot.app.screen) == "character:1"
        # Jumping into the results highlights only; it must not select.
        assert received == []


async def test_search_enter_with_no_rows_does_not_crash():
    app = LibraryPaneApp()
    async with app.run_test() as pilot:
        pane = pilot.app.query_one(PersonasLibraryPane)
        await pane.update_rows((), total=0)
        await pilot.pause()
        search = pilot.app.query_one("#personas-library-search", Input)
        search.focus()
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        assert pilot.app.focused is pilot.app.query_one("#personas-library-rows")


async def test_highlighted_row_carries_textual_highlight_class():
    """The browse cursor is ``OptionList.highlighted``, painted by a component class.

    On dev Textual set ``-highlight`` on the browsed ``ListItem``; since frame
    slice B2a the cursor is the list's highlighted option, and the Roleplay
    sheet paints ``option-list--option-highlighted`` only while the list has
    focus (spec 1.5.3). This pins the component-class name, so a Textual
    upgrade that renames it fails here instead of silently unpainting.
    """
    app = LibraryPaneApp()
    async with app.run_test() as pilot:
        pane = pilot.app.query_one(PersonasLibraryPane)
        await pane.update_rows(
            (
                LibraryRow(item_id="1", kind="character", name="Alpha"),
                LibraryRow(item_id="2", kind="character", name="Beta"),
            ),
            total=2,
        )
        await pilot.pause()
        pilot.app.query_one("#personas-library-rows").focus()
        await pilot.pause()
        # After pressing down the cursor moves to index 0
        # (Textual convention: first press sets the highlight).
        await pilot.press("down")
        await pilot.pause()
        # SEMANTIC (D14-A): the cursor is OptionList.highlighted, painted with
        # the ``option-list--option-highlighted`` component class (spec 1.5.3
        # pins an id-scoped :focus rule for it in B2a's own tests).
        assert highlighted_item_id(pilot.app.screen) == "character:1"
        assert "option-list--option-highlighted" in RoleplayItemList.COMPONENT_CLASSES


async def test_is_active_and_highlight_can_coexist():
    """The loaded row can also hold the browse cursor (frame slice B2a).

    Loaded is the gutter glyph in the row's prompt; the cursor is the list's
    highlighted option. ``mark_active_row`` moves the cursor to the loaded
    row, so both hold for the same row at once.
    """
    app = LibraryPaneApp()
    async with app.run_test() as pilot:
        pane = pilot.app.query_one(PersonasLibraryPane)
        await pane.update_rows(
            (
                LibraryRow(item_id="1", kind="character", name="Alpha"),
                LibraryRow(item_id="2", kind="character", name="Beta"),
            ),
            total=2,
        )
        await pilot.pause()
        pilot.app.query_one("#personas-library-rows").focus()
        await pilot.pause()
        # Press down twice so the cursor is on index 1 (Beta), then mark it
        # active — both ``is-active`` and ``-highlight`` must coexist.
        await pilot.press("down")
        await pilot.press("down")
        await pilot.pause()
        pane.mark_active_row("character", "2")
        await pilot.pause()
        # SEMANTIC (D14-A): active = gutter glyph, cursor = highlighted option.
        assert item_at(pilot.app.screen, "character:2").active
        assert highlighted_item_id(pilot.app.screen) == "character:2"


async def test_colliding_item_ids_render_without_crash():
    received = []

    class CaptureApp(LibraryPaneApp):
        def on_persona_entity_selected(self, message: PersonaEntitySelected) -> None:
            received.append(message.entity_id)

    app = CaptureApp()
    async with app.run_test() as pilot:
        pane = pilot.app.query_one(PersonasLibraryPane)
        await pane.update_rows(
            (
                LibraryRow(item_id="a.b", kind="character", name="Dotted"),
                LibraryRow(item_id="a b", kind="character", name="Spaced"),
            ),
            total=2,
        )
        await pilot.pause()
        ids = visible_item_ids(pilot.app.screen)
        assert len(ids) == 2
        for option_id in ids:
            await select_roleplay_item(pilot, pilot.app.screen, option_id, via="click")
            await pilot.pause()
    assert received == ["a.b", "a b"]


# ===== F-040: marks (multi-select) and keyboard sort =====


async def _two_character_rows(pane: PersonasLibraryPane) -> None:
    await pane.update_rows(
        (
            LibraryRow(item_id="1", kind="character", name="Detective Sam"),
            LibraryRow(item_id="2", kind="character", name="Lab Assistant"),
        ),
        total=2,
    )


async def test_m_key_marks_rows_and_posts_marks_changed():
    received = []

    class CaptureApp(LibraryPaneApp):
        def on_persona_marks_changed(self, message) -> None:
            received.append(message.marks)

    app = CaptureApp()
    async with app.run_test() as pilot:
        pane = pilot.app.query_one(PersonasLibraryPane)
        await _two_character_rows(pane)
        await pilot.pause()
        pilot.app.query_one("#personas-library-rows").focus()
        await select_roleplay_item(pilot, pilot.app.screen, index=0, load=False)
        await pilot.pause()
        await pilot.press("m")
        await pilot.pause()
        assert received[-1] == (("character", "1", "Detective Sam"),)
        # The marked row paints the mark glyph in its gutter, the unmarked row
        # does not, and the pane reports the mark.
        assert item_at(pilot.app.screen, 0).marked
        assert item_at(pilot.app.screen, 0).painted_mark
        assert not item_at(pilot.app.screen, 1).painted_mark
        await pilot.press("m")  # toggles off
        await pilot.pause()
        assert received[-1] == ()
        assert not item_at(pilot.app.screen, 0).marked
        assert not item_at(pilot.app.screen, 0).painted_mark


async def test_marks_survive_rows_vanishing_on_refresh():
    """A refresh that hides a marked row keeps the mark (spec 1.5.5).

    On dev a refresh pruned marks to the rendered rows, so a search or a page
    change dropped them (RP-039); since frame slice B2a marks are kept by id
    and only a delete removes one.
    """
    received = []

    class CaptureApp(LibraryPaneApp):
        def on_persona_marks_changed(self, message) -> None:
            received.append(message.marks)

    app = CaptureApp()
    async with app.run_test() as pilot:
        pane = pilot.app.query_one(PersonasLibraryPane)
        await _two_character_rows(pane)
        await pilot.pause()
        pilot.app.query_one("#personas-library-rows").focus()
        await select_roleplay_item(pilot, pilot.app.screen, index=0, load=False)
        await pilot.pause()
        await pilot.press("m")
        await pilot.pause()
        assert received[-1] == (("character", "1", "Detective Sam"),)
        # A refresh that no longer contains the marked row keeps the mark.
        await pane.update_rows(
            (LibraryRow(item_id="2", kind="character", name="Lab Assistant"),),
            total=1,
        )
        await pilot.pause()
        assert received[-1] == (("character", "1", "Detective Sam"),)
        await _two_character_rows(pane)
        await pilot.pause()
        assert item_at(pilot.app.screen, "character:1").marked


async def test_marks_are_kept_per_kind_on_mode_switch():
    """A kind switch shows that kind's marks and keeps the others (spec R16).

    On dev a mode switch cleared every mark; since frame slice B2a marks are
    kept per kind for the visit and cleared only when the visit ends.
    """
    received = []

    class CaptureApp(LibraryPaneApp):
        def on_persona_marks_changed(self, message) -> None:
            received.append(message.marks)

    app = CaptureApp()
    async with app.run_test() as pilot:
        pane = pilot.app.query_one(PersonasLibraryPane)
        await _two_character_rows(pane)
        await pilot.pause()
        pilot.app.query_one("#personas-library-rows").focus()
        await select_roleplay_item(pilot, pilot.app.screen, index=1, load=False)
        await pilot.pause()
        await pilot.press("m")
        await pilot.pause()
        assert received[-1] == (("character", "2", "Lab Assistant"),)
        pane.set_mode("dictionaries")
        await pilot.pause()
        assert received[-1] == ()
        pane.set_mode("characters")
        await pilot.pause()
        assert received[-1] == (("character", "2", "Lab Assistant"),)


async def test_s_key_cycles_sort_only_when_sort_applies():
    received = []

    class CaptureApp(LibraryPaneApp):
        def on_persona_sort_cycle_requested(self, message) -> None:
            received.append(message)

    app = CaptureApp()
    async with app.run_test() as pilot:
        pane = pilot.app.query_one(PersonasLibraryPane)
        await _two_character_rows(pane)
        await pilot.pause()
        pilot.app.query_one("#personas-library-rows").focus()
        await pilot.pause()
        await pilot.press("s")
        await pilot.pause()
        assert len(received) == 1
        # RP-27: Dictionaries and Lore now support sort as well.
        pane.set_mode("dictionaries")
        await pilot.pause()
        await pilot.press("s")
        await pilot.pause()
        assert len(received) == 2
        pane.set_mode("lore")
        await pilot.pause()
        await pilot.press("s")
        await pilot.pause()
        assert len(received) == 3
        # Modes without a sort control remain a no-op.
        pane.set_mode("prompts")
        await pilot.pause()
        await pilot.press("s")
        await pilot.pause()
        assert len(received) == 3
        # The sort button discloses the key.
        assert "(s)" in str(
            pilot.app.query_one("#personas-library-sort", Button).tooltip
        )


async def test_tag_button_toggles_active_visual_class():
    """RP-24: #personas-library-tag carries an active CSS class when filtered."""
    app = LibraryPaneApp()
    async with app.run_test() as pilot:
        pane = pilot.app.query_one(PersonasLibraryPane)
        tag_btn = pilot.app.query_one("#personas-library-tag", Button)
        assert not tag_btn.has_class("roleplay-items-tag-active")
        pane.set_tag_active(True)
        assert tag_btn.has_class("roleplay-items-tag-active")
        pane.set_tag_active(False)
        assert not tag_btn.has_class("roleplay-items-tag-active")


async def test_finish_dictionary_settings_save_guards_current_and_preserves_cursor():
    """RP-18: dictionary save completion checks is_current() and never moves search cursor."""
    from types import SimpleNamespace

    from tldw_chatbook.UI.Persona_Modules.persona_save_completion import (
        finish_dictionary_settings_save,
    )
    from tldw_chatbook.Widgets.Persona_Widgets.personas_library_pane import (
        PersonasLibraryPane,
    )

    mark_calls: list[tuple] = []
    render_queries: list[str] = []
    notifications: list[tuple[str, str]] = []
    inspector_calls: list[tuple[str, str]] = []
    statuses: list[str] = []

    class _FakeItemList:
        def list_anchor(self):
            # Cursor is parked on another dictionary row during search.
            return SimpleNamespace(cursor_shown=True, cursor_id="dictionary:99")

        def row(self, _option_id):
            return object()

    class _FakeLibrary:
        item_list = _FakeItemList()

        def mark_active_row(self, kind, item_id, *, move_cursor=True, load_through=True):
            mark_calls.append((kind, item_id, move_cursor, load_through))
            return True

    class _FakeInspector:
        def show_selection(self, *, name, kind):
            inspector_calls.append((name, kind))

    class _FakeDetail:
        is_attached = True
        _pruning = False

        def mark_settings_saved(self, _snapshot):
            return False

        def set_status(self, text):
            statuses.append(text)

    detail = _FakeDetail()
    library = _FakeLibrary()
    inspector = _FakeInspector()
    state = SimpleNamespace(
        active_mode="dictionaries",
        selected_entity_kind="dictionary",
        selected_entity_id="42",
        selected_entity_name="Old",
        search_query="term",
        has_unsaved_changes=True,
    )

    async def _noop(*_a, **_k):
        return None

    async def _render_rows(*, query=""):
        render_queries.append(query)

    screen = SimpleNamespace(
        is_attached=True,
        _pruning=False,
        state=state,
        _selected_dictionary_version=1,
        _window_state=SimpleNamespace(moves=0, shows=lambda _fence: True),
        _list_fence=lambda: ("dictionaries", state.search_query),
        _ready_center_view=lambda key: detail if key == "dictionary-detail" else None,
        _notify=lambda msg, severity="information": notifications.append((msg, severity)),
        query_one=lambda cls: library if cls is PersonasLibraryPane else inspector,
        query=lambda _cls: [library],
        _refresh_dictionary_statistics=_noop,
        _update_title=lambda: None,
        _render_dictionary_rows=_render_rows,
        _sync_inspector_console_actions=lambda: None,
        _refresh_dictionary_versions=_noop,
    )

    await finish_dictionary_settings_save(
        screen,
        detail,
        {"name": "Glossary", "version": 3},
        {"name": "Glossary"},
        "42",
    )
    assert screen._selected_dictionary_version == 3
    assert render_queries == ["term"]
    assert mark_calls == []
    assert statuses == ["Saved."]
    assert inspector_calls == [("Glossary", "dictionary")]

    # Retired selection notifies without mutating the replacement selection.
    state.selected_entity_id = "99"
    await finish_dictionary_settings_save(
        screen,
        detail,
        {"name": "Glossary", "version": 4},
        {"name": "Glossary"},
        "42",
    )
    assert screen._selected_dictionary_version == 3
    assert render_queries == ["term"]
    assert mark_calls == []
    assert notifications and "Glossary" in notifications[-1][0]
