"""Task 46128: compare sources using the same, unsent Library search."""

import pytest
from textual.widgets import Button, Input

from Tests.private_profile import private_profile_test
from Tests.UI.test_library_shell import (
    LibraryGlobalKeyProductionCSSHarness,
    StaticLibraryMediaScopeService,
    _active_library_screen,
    _build_test_app,
    _wait_for_condition,
    _wait_for_library_shell,
    _wait_for_selector,
)
from Tests.UI.test_product_maturity_gate16_library_search_rag import (
    StaticLibraryRagSearchService,
    _seed_library_sources,
    _wait_for_query_ready,
)


@private_profile_test
@pytest.mark.asyncio
async def test_compare_two_hits_without_repeating_search(request):
    app = _build_test_app()
    _seed_library_sources(app)
    app.media_reading_scope_service = StaticLibraryMediaScopeService(
        [{"title": f"Source {n}", "id": n, "content": f"Body {n}"} for n in (1, 2)]
    )
    search = app.library_rag_search_service = StaticLibraryRagSearchService(
        {
            "results": [
                {
                    "source_id": f"media-{n}",
                    "document_title": f"Source {n}",
                    "snippet": f"Quote {n}",
                    "provenance": {"source_type": "media"},
                }
                for n in (1, 2)
            ],
        }
    )
    host = LibraryGlobalKeyProductionCSSHarness(app)
    async with host.run_test(size=(160, 50)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await pilot.click("#library-row-browse-search")
        await _wait_for_selector(screen, pilot, "#library-rag-query-input")
        screen.query_one("#library-rag-query-input", Input).value = "source"
        await _wait_for_query_ready(screen, pilot, "source", timeout=10)
        await pilot.click("#library-rag-run-query")
        await _wait_for_selector(screen, pilot, "#library-rag-open-result-1")
        for i in (1, 0, 1, 0):
            selector = f"#library-rag-result-card-{i}"
            screen.query_one(selector).focus()
            await pilot.pause()
            await pilot.wait_for_scheduled_animations()
            scroll = screen.query_one("#library-search-rag-panel").scroll_offset.y
            await pilot.press("o")
            await _wait_for_condition(
                pilot,
                lambda i=i: screen._media_state.reader_session.loaded_id
                == f"local:media:{i+1}",
                message="opened the wrong media",
            )
            assert screen._media_state.detail["title"] == f"Source {i+1}"
            button = screen.query_one("#library-return-results", Button)
            assert button.display
            assert button.active_effect_duration == 0
            if i:
                button.focus()
                await pilot.press("enter")
            else:
                await pilot.pause()
                assert await pilot.click(button)
            await _wait_for_selector(screen, pilot, selector)
            await pilot.pause()
            assert screen.focused is screen.query_one(selector)
            assert (
                screen.query_one("#library-search-rag-panel").scroll_offset.y == scroll
            )
            assert screen.query_one("#library-rag-query-input", Input).value == "source"
            assert not screen.query_one("#library-return-results").display
            assert search.log == ["search"]
