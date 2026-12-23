"""Task 46128: compare sources using the same, unsent Library search."""

import pytest
from textual.screen import ModalScreen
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


def _two_hit_app():
    """Two readable media sources and a counting search that returns both."""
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
    return app, search


async def _search(host, pilot):
    """Run the one search and wait for both cards."""
    screen = _active_library_screen(host)
    await _wait_for_library_shell(screen, pilot)
    await pilot.click("#library-row-browse-search")
    await _wait_for_selector(screen, pilot, "#library-rag-query-input")
    screen.query_one("#library-rag-query-input", Input).value = "source"
    await _wait_for_query_ready(screen, pilot, "source", timeout=10)
    await pilot.click("#library-rag-run-query")
    await _wait_for_selector(screen, pilot, "#library-rag-open-result-1")
    return screen


async def _open(screen, pilot, index: int) -> Button:
    """Open one evidence card with `o` and return the offered way back."""
    screen.query_one(f"#library-rag-result-card-{index}").focus()
    await pilot.pause()
    await pilot.press("o")
    await _wait_for_condition(
        pilot,
        lambda: screen.query_one("#library-return-results").display,
        message="no return was offered for the opened source",
    )
    return screen.query_one("#library-return-results", Button)


@private_profile_test
@pytest.mark.asyncio
async def test_compare_two_hits_without_repeating_search(request):
    app, search = _two_hit_app()
    host = LibraryGlobalKeyProductionCSSHarness(app)
    async with host.run_test(size=(160, 50)) as pilot:
        screen = await _search(host, pilot)
        for i in (1, 0, 1, 0):
            selector = f"#library-rag-result-card-{i}"
            screen.query_one(selector).focus()
            await pilot.pause()
            await pilot.wait_for_scheduled_animations()
            scroll = screen.query_one("#library-search-rag-panel").scroll_offset.y
            await pilot.press("o")
            await _wait_for_condition(
                pilot,
                lambda i=i: (
                    screen._media_state.reader_session.loaded_id
                    == f"local:media:{i + 1}"
                ),
                message="opened the wrong media",
            )
            assert screen._media_state.detail["title"] == f"Source {i + 1}"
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


@private_profile_test
@pytest.mark.asyncio
async def test_return_survives_a_modal_and_ends_with_the_visit(request):
    """A dialog over the source keeps the way back; leaving the source ends it."""
    app, search = _two_hit_app()
    host = LibraryGlobalKeyProductionCSSHarness(app)
    async with host.run_test(size=(160, 50)) as pilot:
        screen = await _search(host, pilot)
        button = await _open(screen, pilot, 1)

        await host.push_screen(ModalScreen())
        await pilot.pause()
        await host.pop_screen()
        await pilot.pause()
        assert button.display, "a covering dialog dropped the return"

        await pilot.click("#library-row-browse-notes")
        await _wait_for_condition(
            pilot,
            lambda: screen._library_selected_row_id == "browse-notes",
            message="Notes never opened",
        )
        assert screen._evidence.origin is None
        assert not screen.query_one("#library-return-results").display
        assert search.log == ["search"]


@private_profile_test
@pytest.mark.asyncio
async def test_return_refuses_a_changed_authority(request):
    """Another profile's Library must not reopen this one's evidence."""
    app, search = _two_hit_app()
    host = LibraryGlobalKeyProductionCSSHarness(app)
    async with host.run_test(size=(160, 50)) as pilot:
        screen = await _search(host, pilot)
        button = await _open(screen, pilot, 0)
        app.notes_user_id = "someone_else"
        button.focus()
        await pilot.press("enter")
        await _wait_for_condition(
            pilot,
            lambda: screen._evidence.origin is None,
            message="the stale return was not dropped",
        )
        await pilot.pause()
        assert screen._library_selected_row_id == "browse-media"
        assert not button.display
        assert search.log == ["search"]
