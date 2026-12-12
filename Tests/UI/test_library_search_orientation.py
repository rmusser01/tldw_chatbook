"""Library review regression checks with production CSS and real key events."""

from pathlib import Path

import pytest
from textual.widgets import Button

from Tests.private_profile import private_profile_test
from Tests.UI.test_library_adaptive_reader_closeout import _seed_closeout_app
from Tests.UI.test_library_shell import (
    LibraryGlobalKeyProductionCSSHarness,
    _active_library_screen,
    _wait_for_condition,
    _wait_for_library_shell,
    _wait_for_selector,
)
from tldw_chatbook.Widgets.Library.library_search_rag_panel import _answer_scope_notice


@pytest.mark.parametrize(
    ("mode", "label"),
    [("plain", "keyword"), ("semantic", "semantic"), ("hybrid", "hybrid")],
)
def test_answer_scope_identifies_profile_and_provider_input(monkeypatch, mode, label):
    from tldw_chatbook.RAG_Search.simplified import active_config

    monkeypatch.setattr(active_config, "resolve_active_rag_search_mode", lambda: mode)
    notice = _answer_scope_notice()
    assert label in notice
    assert "question and retrieved evidence" in notice


@private_profile_test
@pytest.mark.asyncio
async def test_word_search_keeps_hit_visible_after_resize(
    tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    app, db = await _seed_closeout_app(tmp_path / "orientation")
    request.addfinalizer(db.close)
    host = LibraryGlobalKeyProductionCSSHarness(app)
    async with host.run_test(size=(160, 50)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await pilot.pause()
        assert screen.focused.id == "library-row-browse-media"
        await pilot.click("#library-start CollapsibleTitle")
        await pilot.pause()
        await pilot.click("#library-start-find")
        await _wait_for_selector(screen, pilot, "#library-rag-query-input")
        assert "open evidence" not in str(
            screen._library_footer_shortcuts_for_current_state()
        )
        await pilot.press("slash", *"retro", "enter")
        await _wait_for_selector(screen, pilot, "#library-rag-results-count-line")
        jump = screen.query_one("#library-rag-jump", Button)
        assert "Q3 retro" in str(jump.label)
        for width, height in [(120, 40), (100, 30), (80, 24), (79, 24), (81, 24)]:
            await pilot.resize_terminal(width, height)
            await _wait_for_condition(
                pilot,
                lambda: "Q3 retro"
                in "\n".join(
                    strip.text for strip in screen._compositor.render_strips()
                ),
                message=f"First hit missing after resize to {width}",
            )
            assert screen.focused.id == "library-search-input"
            assert screen.query_one("#library-rag-query-input").display == (height > 24)
        await pilot.click("#library-rail-collapse")
        await pilot.pause()
        assert screen.query_one("#library-rag-query-input").display
        assert screen.query_one("#library-rag-query-input").value == "retro"
        jump.focus()
        await pilot.press("enter")
        await pilot.pause()
        assert screen.focused.has_class("library-rag-result-card")
        hints = screen._library_footer_shortcuts_for_current_state()
        assert ("o", "open evidence") in hints
        assert ("u", "stage evidence in Console") in hints
        screen.query_one("#library-rag-mode-toggle").focus()
        await pilot.press("enter")
        await _wait_for_selector(screen, pilot, "#library-rag-answer-scope")
        assert screen.query_one("#library-rag-query-input").display
