"""TASK-33910.52: exercise what a keyboard or mouse user actually sees."""

import pytest
from textual.widgets import Button, Input

import tldw_chatbook.app  # noqa: F401
from Tests.UI.roleplay_frame_harness import roleplay_full_app, settle
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

pytestmark = [pytest.mark.bootstrap_profile, pytest.mark.asyncio]


async def test_selected_card_exposes_draft_and_setup_without_scrolling(tmp_path):
    db = CharactersRAGDB(tmp_path / "handoff.db", "roleplay-audit")
    try:
        db.add_character_card({"name": "Ada", "description": "Cartographer"})
        async with roleplay_full_app(size=(120, 40), character_db=db) as pilot:
            screen = pilot.app.screen
            for width, height in [(160, 50), (120, 40), (100, 30), (80, 24), (68, 22)]:
                await pilot.resize_terminal(width, height)
                await settle(pilot)
                if width < 80:
                    await pilot.press("ctrl+f", "a", "d", "a", "enter", "enter")
                    await settle(pilot)
                    assert screen.focused is not None
                    assert screen.focused.id == "personas-attach-to-console"
                rows = [line.text for line in screen._compositor.render_strips()]
                assert any("Add to draft" in row for row in rows), rows
                assert any("Set up model" in row for row in rows), rows
                assert not screen.query_one(
                    "#personas-attach-to-console", Button
                ).disabled
                assert screen.query_one("#personas-start-chat", Button).disabled
                # A border and unrelated columns can split the two words.
                assert all(
                    any(word in row for row in rows) for word in ("system", "prompt")
                ), rows
    finally:
        db.close_connection()


async def test_invalid_card_save_returns_to_required_name(tmp_path):
    db = CharactersRAGDB(tmp_path / "blank.db", "roleplay-audit")
    try:
        async with roleplay_full_app(size=(100, 30), character_db=db) as pilot:
            await pilot.press("ctrl+n", "enter")
            await settle(pilot)
            screen = pilot.app.screen
            name = screen.query_one("#personas-char-editor-name", Input)
            assert await pilot.click("#personas-char-editor-save")
            await settle(pilot)
            assert screen.focused is name
            assert "Enter a name" in str(
                screen.query_one("#personas-char-editor-validation").renderable
            )
    finally:
        db.close_connection()


async def test_leaving_an_editor_on_a_narrow_terminal_keeps_a_visible_focus(tmp_path):
    """One pane shows at a time, so the hidden list cannot take the focus."""
    db = CharactersRAGDB(tmp_path / "narrow.db", "roleplay-audit")
    try:
        db.add_character_card({"name": "Ada", "description": "Cartographer"})
        async with roleplay_full_app(size=(68, 22), character_db=db) as pilot:
            screen = pilot.app.screen
            await pilot.press("ctrl+f", "a", "d", "a", "enter", "enter")
            await settle(pilot)
            screen.query_one("#personas-card-edit-character", Button).press()
            await settle(pilot)
            assert screen._edit_mode == "edit"
            await pilot.press("escape")
            await settle(pilot)
            assert screen._edit_mode == "view"
            focused = screen.focused
            assert focused is not None and focused.region.area > 0, focused
            assert focused.id == "personas-attach-to-console"
            await pilot.press("escape")
            await settle(pilot)
            assert screen.focused is screen.query_one("#personas-library-rows")
    finally:
        db.close_connection()


async def test_cancelling_a_new_card_on_a_narrow_terminal_shows_the_list(tmp_path):
    """Nothing is open after the cancel, so the focused list must be visible."""
    db = CharactersRAGDB(tmp_path / "cancel-new.db", "roleplay-audit")
    try:
        async with roleplay_full_app(size=(68, 22), character_db=db) as pilot:
            screen = pilot.app.screen
            await pilot.press("ctrl+n", "enter")
            await settle(pilot)
            assert screen._edit_mode == "create"
            await pilot.press("escape")
            await settle(pilot)
            assert screen._edit_mode == "view"
            focused = screen.focused
            assert focused is not None and focused.region.area > 0, focused
            assert focused.id == "personas-library-rows"
    finally:
        db.close_connection()
