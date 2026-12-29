"""Library review regression checks with production CSS and real key events."""

from pathlib import Path

import pytest
from textual.content import Content
from textual.widgets import Button

from Tests.private_profile import private_profile_test
from Tests.UI.test_library_adaptive_reader_closeout import _seed_closeout_app
from Tests.UI.test_library_evidence_return import _search, _two_hit_app
from Tests.UI.test_library_shell import (
    LibraryGlobalKeyProductionCSSHarness,
    _active_library_screen,
    _wait_for_condition,
    _wait_for_library_shell,
    _wait_for_selector,
)
from tldw_chatbook.Library.library_rag_state import LibraryRagPanelState
from tldw_chatbook.Widgets.AppFooterStatus import AppFooterStatus
from tldw_chatbook.Widgets.Library.library_search_rag_panel import (
    _jump_label,
    _scope_note,
)


@pytest.mark.parametrize(
    ("mode", "label"),
    [("plain", "keyword"), ("semantic", "semantic"), ("hybrid", "hybrid")],
)
def test_scope_note_names_the_retrieval_profile_only_for_answers(
    monkeypatch, mode, label
):
    from tldw_chatbook.RAG_Search.simplified import active_config

    monkeypatch.setattr(active_config, "resolve_active_rag_search_mode", lambda: mode)
    answer = LibraryRagPanelState.from_values(source_counts={"notes": 1}, mode="rag")
    assert _scope_note(answer) == f"Retrieval profile · {label}"
    search = LibraryRagPanelState.from_values(source_counts={"notes": 1}, mode="search")
    assert "browse Collections, Skills or Artifacts" in _scope_note(search)


@pytest.mark.parametrize(
    "title",
    ["Budget [draft] [/] plan", "Plan [Draft]", "Report [PDF]", "files in [/etc", "Two&#10;lines"],
)
def test_jump_and_card_name_a_bracketed_title_literally(title):
    state = LibraryRagPanelState.from_values(
        source_counts={"notes": 1},
        query="budget",
        results=[
            {
                "source_id": "note-1",
                "document_title": title,
                "snippet": "42",
                "provenance": {"source_type": "note"},
            }
        ],
        retrieval_status="ready",
    )
    title = title.replace("&#10;", " ")  # one line, whatever the source held
    assert str(Button(_jump_label(state)).label) == f"1 match · Go to {title}"
    assert Content.from_markup(state.results[0].display_title).plain == title


@private_profile_test
@pytest.mark.asyncio
async def test_the_jump_shares_runs_row_and_moves_nothing(request):
    app, search = _two_hit_app()
    search.result["results"][0]["document_title"] = "A very long source title " * 12
    host = LibraryGlobalKeyProductionCSSHarness(app)
    async with host.run_test(size=(160, 50)) as pilot:
        screen = await _search(host, pilot)
        await pilot.pause()
        jump = screen.query_one("#library-rag-jump", Button)
        sources = screen.query_one("#library-rag-source-scope")
        assert jump.display
        assert jump.region.y == screen.query_one("#library-rag-run-query").region.y
        assert "…" in "".join(segment.text for segment in jump.render_line(0))
        with_jump = sources.virtual_region.y
        jump.display = False
        await pilot.pause()
        assert sources.virtual_region.y == with_jump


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
                lambda: (
                    "Q3 retro"
                    in "\n".join(
                        strip.text for strip in screen._compositor.render_strips()
                    )
                ),
                message=f"First hit missing after resize to {width}",
            )
            assert screen.focused.id == "library-search-input"
        await pilot.click("#library-rail-collapse")
        await pilot.pause()
        assert screen.query_one("#library-rag-query-input").value == "retro"
        jump.focus()
        await pilot.press("enter")
        await pilot.pause()
        assert screen.focused.has_class("library-rag-result-card")
        footer = screen.query_one(AppFooterStatus)
        await _wait_for_condition(
            pilot,
            lambda: (
                "u stage evidence in Console | enter select evidence | o open evidence"
                in footer.shortcut_text
            ),
            message=lambda: f"Card keys missing from footer: {footer.shortcut_text}",
        )
        screen.query_one("#library-rag-mode-toggle").focus()
        await pilot.press("enter")
        await _wait_for_condition(
            pilot,
            lambda: (
                "Retrieval profile"
                in str(screen.query_one("#library-rag-scope-note").renderable)
            ),
            message="RAG Answer never named its retrieval profile",
        )


@private_profile_test
@pytest.mark.asyncio
async def test_f6_crosses_from_the_rail_into_search_and_back(request):
    """F6 used to return to the rail box: Search had no pane target at all."""
    app, _ = _two_hit_app()
    host = LibraryGlobalKeyProductionCSSHarness(app)

    async def f6_lands_on(pilot, screen, widget_id, key="f6"):
        await pilot.press(key)
        await _wait_for_condition(
            pilot,
            lambda: getattr(screen.focused, "id", "") == widget_id,
            message=lambda: f"F6 landed on {screen.focused}, not {widget_id}",
        )

    async with host.run_test(size=(160, 50)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await pilot.click("#library-row-browse-search")
        await _wait_for_selector(screen, pilot, "#library-rag-query-input")
        screen.query_one("#library-search-input").focus()
        await pilot.pause()
        await f6_lands_on(pilot, screen, "library-rag-query-input")
        await f6_lands_on(pilot, screen, "library-search-input")

        await _search(host, pilot)
        screen.query_one("#library-search-input").focus()
        await pilot.pause()
        await f6_lands_on(pilot, screen, "library-rag-result-card-0")
        await f6_lands_on(pilot, screen, "library-search-input")
        await f6_lands_on(pilot, screen, "library-rag-result-card-0", "shift+f6")
        await f6_lands_on(pilot, screen, "library-search-input", "shift+f6")
