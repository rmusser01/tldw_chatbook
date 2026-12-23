"""Task 46128: compare sources using the same, unsent Library search."""

import pytest
from textual.screen import ModalScreen
from textual.widgets import Button, Input

from Tests.private_profile import private_profile_test
from Tests.UI.test_library_prompts_canvas import _real_prompt_scope_service
from Tests.UI.test_library_shell import (
    LibraryGlobalKeyProductionCSSHarness,
    StaticLibraryMediaScopeService,
    _active_library_screen,
    _build_test_app,
    _painted_text,
    _wait_for_condition,
    _wait_for_library_shell,
    _wait_for_selector,
)
from Tests.UI.test_product_maturity_gate16_library_search_rag import (
    StaticLibraryRagSearchService,
    _seed_library_sources,
    _wait_for_query_ready,
)
from tldw_chatbook.UI.Library_Modules.canvas_sync import _sync_library_canvas
from tldw_chatbook.Widgets.AppFooterStatus import AppFooterStatus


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
                await _wait_for_condition(
                    pilot,
                    lambda button=button: screen.focused is button,
                    message="opening never landed on the way back",
                )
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
        await pilot.press("enter")
        await _wait_for_condition(
            pilot,
            lambda: screen._evidence.origin is None,
            message="the stale return was not dropped",
        )
        await pilot.pause()
        assert screen._library_selected_row_id == "browse-media"
        assert not button.display
        assert any(
            "Library changed. Start a new search." in str(note.message)
            for note in host._notifications
        )
        assert search.log == ["search"]


_KINDS = ("note", "conversation", "media", "prompt")


def _one_hit_per_type_app(tmp_path):
    """One openable source of every type Search covers, in ``_KINDS`` order."""
    app, _ = _two_hit_app()
    db, app.prompt_scope_service = _real_prompt_scope_service(tmp_path)
    prompt_id, _, _ = db.add_prompt(
        name="Summarize", author="", details="", user_prompt="Source text"
    )
    ids = ("note-1", "chat-1", "media-1", str(prompt_id))
    search = app.library_rag_search_service = StaticLibraryRagSearchService(
        {
            "results": [
                {
                    "source_id": source_id,
                    "document_title": f"Source {kind}",
                    "snippet": f"Quote {kind}",
                    "provenance": {"source_type": kind},
                }
                for kind, source_id in zip(_KINDS, ids)
            ]
        }
    )
    return app, search, db


@private_profile_test
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kind", "size"),
    [(kind, (160, 50)) for kind in _KINDS]
    + [("media", (80, 24)), ("media", (60, 24)), ("note", (60, 24))],
)
async def test_o_then_enter_round_trips_with_keys_alone(request, tmp_path, kind, size):
    """`o` opens the source and lands on the way back, which Enter takes."""
    app, search, db = _one_hit_per_type_app(tmp_path)
    request.addfinalizer(db.close_connection)
    host = LibraryGlobalKeyProductionCSSHarness(app)
    index = _KINDS.index(kind)
    async with host.run_test(size=(160, 50)) as pilot:
        screen = await _search(host, pilot)
        await pilot.resize_terminal(*size)
        await pilot.pause()
        screen.query_one(f"#library-rag-result-card-{index}").focus()
        await pilot.pause()
        await pilot.wait_for_scheduled_animations()
        panel = screen.query_one("#library-search-rag-panel")
        scroll = panel.scroll_offset.y

        await pilot.press("o")
        await _wait_for_condition(
            pilot,
            lambda: getattr(screen.focused, "id", "") == "library-return-results",
            message=f"opening a {kind} never landed on the way back",
        )
        # The source's own loads land after the open; none may move focus on.
        for _ in range(25):
            await pilot.pause(0.02)
        if kind == "note":
            # A late repaint replays the note body's focus on a slow machine.
            _sync_library_canvas(screen, "notes")
            for _ in range(10):
                await pilot.pause(0.02)
        assert screen.focused.id == "library-return-results", screen.focused
        assert screen._library_selected_row_id != "browse-search"
        if size[0] >= 80:  # Narrower footers paint one chip, and Escape has it.
            footer = screen.query_one(AppFooterStatus)
            assert "enter return to results" in _painted_text(host, footer.region)

        await pilot.press("enter")
        await _wait_for_condition(
            pilot,
            lambda: (
                getattr(screen.focused, "id", "")
                == f"library-rag-result-card-{index}"
            ),
            message=f"the {kind} card never got focus back",
        )
        for _ in range(10):
            await pilot.pause(0.02)
        assert screen.focused.id == f"library-rag-result-card-{index}"
        panel = screen.query_one("#library-search-rag-panel")
        assert panel.scroll_offset.y == scroll
        assert search.log == ["search"]


@private_profile_test
@pytest.mark.asyncio
async def test_a_superseded_open_offers_no_return(request, tmp_path, monkeypatch):
    """The user's own rail press during a slow open is not an opened source."""
    app, _, db = _one_hit_per_type_app(tmp_path)
    request.addfinalizer(db.close_connection)
    host = LibraryGlobalKeyProductionCSSHarness(app)
    async with host.run_test(size=(160, 50)) as pilot:
        screen = await _search(host, pilot)

        async def superseded_open(*args, **kwargs):
            await screen._select_library_rail_row("browse-notes")

        monkeypatch.setattr(screen, "_open_library_item_by_id", superseded_open)
        await screen._evidence.open_source(
            "conversations", "chat-1", display_name="", evidence=(1, "chat-1")
        )
        await pilot.pause()
        assert screen._library_selected_row_id == "browse-notes"
        assert screen._evidence.origin is None
        assert not screen.query_one("#library-return-results").display


@private_profile_test
@pytest.mark.asyncio
async def test_a_rejected_route_takes_the_button_with_it(request):
    """The button never outlives the return it stands for."""
    app, _ = _two_hit_app()
    host = LibraryGlobalKeyProductionCSSHarness(app)
    async with host.run_test(size=(160, 50)) as pilot:
        screen = await _search(host, pilot)
        button = await _open(screen, pilot, 0)
        # Retires the generation, then refuses the malformed payload.
        screen.apply_navigation_context({"character_repair": None})
        await pilot.pause()
        assert not screen._evidence.is_current
        assert not button.display


@private_profile_test
@pytest.mark.asyncio
async def test_a_vanished_card_says_so_and_lands_on_the_query(request):
    """Results that changed meanwhile are named, not silently skipped."""
    app, _ = _two_hit_app()
    host = LibraryGlobalKeyProductionCSSHarness(app)
    async with host.run_test(size=(160, 50)) as pilot:
        screen = await _search(host, pilot)
        await _open(screen, pilot, 1)
        screen._rag_search_state.results = screen._rag_search_state.results[:1]
        await pilot.press("enter")
        await _wait_for_condition(
            pilot,
            lambda: getattr(screen.focused, "id", "") == "library-rag-query-input",
            message="the query box never took over from the missing card",
        )
        assert any(
            "Evidence no longer in results" in str(note.message)
            for note in host._notifications
        )
