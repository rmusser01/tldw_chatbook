"""Task 46128: compare sources using the same, unsent Library search."""

import asyncio
import time

import pytest
from textual import events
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
from tldw_chatbook.UI.Library_Modules.screen_support_types import (
    LibraryEntryReconcileResult,
)
from tldw_chatbook.UI.Screens import library_screen as library_screen_module
from tldw_chatbook.Widgets.AppFooterStatus import AppFooterStatus


@pytest.fixture(autouse=True)
def _patient_note_load(monkeypatch):
    """A slow machine must not turn a note open into its Retry page."""
    monkeypatch.setattr(
        library_screen_module, "LIBRARY_NOTE_LOAD_DEADLINE_SECONDS", 120.0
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
        lambda: getattr(screen.focused, "id", "") == "library-return-results",
        message="opening never landed on the way back",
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
    # Textual forgets a toast after 5 s; one key press can take that long.
    host.NOTIFICATION_TIMEOUT = 60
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
        for _ in range(15):
            await pilot.pause(0.02)
        viewer = screen.query_one("#library-media-viewer")
        assert screen.focused and viewer in screen.focused.ancestors, screen.focused
        assert screen._library_selected_row_id == "browse-media"
        assert not button.display
        assert any(
            "Library changed. Start a new search." in str(note.message)
            for note in host._notifications
        )
        assert search.log == ["search"]


@private_profile_test
@pytest.mark.asyncio
@pytest.mark.parametrize("meanwhile", ("click", "window_switch", "both"))
async def test_a_slow_refusal_leaves_focus_where_the_user_went(
    request, monkeypatch, meanwhile
):
    """Reading the authority can take seconds; focus can change meanwhile.

    Most keys, and so ``pilot.press``, wait behind the return on the screen's
    own queue. A click does not, nor does the terminal losing focus.
    """
    app, _ = _two_hit_app()
    host = LibraryGlobalKeyProductionCSSHarness(app)
    async with host.run_test(size=(160, 50)) as pilot:
        screen = await _search(host, pilot)
        await _open(screen, pilot, 0)
        for _ in range(25):  # Media's late load replaces its filter box
            await pilot.pause(0.02)
        app.notes_user_id = "someone_else"
        asked, answer = asyncio.Event(), asyncio.Event()
        resolve = screen._resolve_library_onboarding_admission_key

        async def slow_resolve():
            asked.set()
            await asyncio.wait_for(answer.wait(), 30)
            return await resolve()

        monkeypatch.setattr(
            screen, "_resolve_library_onboarding_admission_key", slow_resolve
        )
        try:
            host.post_message(events.Key("enter", None))
            await asyncio.wait_for(asked.wait(), 20)
            clicked = screen.query_one("#library-media-filter")
            x, y = (int(at) for at in clicked.region.center)
            click = events.MouseDown(None, x, y, 0, 0, 1, False, False, False, x, y)
            for event, lands_on in (
                *([(click, clicked)] if meanwhile != "window_switch" else []),
                *([(events.AppBlur(), None)] if meanwhile != "click" else []),
            ):
                host.post_message(event)
                for _ in range(250):
                    if screen.focused is lands_on:
                        break
                    await asyncio.sleep(0.02)
                assert screen.focused is lands_on, screen.focused
        finally:
            answer.set()
        await _wait_for_condition(
            pilot,
            lambda: screen._evidence.origin is None,
            message="the stale return was not dropped",
        )
        if meanwhile != "click":
            host.post_message(events.AppFocus())
        for _ in range(15):
            await pilot.pause(0.02)
        if meanwhile == "window_switch":
            viewer = screen.query_one("#library-media-viewer")
            assert screen.focused and viewer in screen.focused.ancestors
        else:
            assert screen.focused is clicked, screen.focused


@private_profile_test
@pytest.mark.asyncio
async def test_exporting_the_list_ends_the_return(request):
    """Export is another section, reached without a rail press."""
    app, _ = _two_hit_app()
    host = LibraryGlobalKeyProductionCSSHarness(app)
    async with host.run_test(size=(200, 50)) as pilot:
        screen = await _search(host, pilot)
        await _open(screen, pilot, 0)
        await _wait_for_selector(screen, pilot, "#library-media-export")
        screen.query_one("#library-media-export", Button).press()
        await _wait_for_condition(
            pilot,
            lambda: screen._library_selected_row_id == "ingest-export",
            message="Export never opened",
        )
        await pilot.pause()
        assert screen._evidence.origin is None
        assert not screen.query_one("#library-return-results").display


_KINDS = ("note", "conversation", "media", "prompt")
_ITEM_PANES = {
    "note": "library-note-work-pane",
    "conversation": "library-conversation-reader",
    "media": "library-media-viewer",
    "prompt": "library-prompt-work-pane",
}


def _one_hit_per_type_app(tmp_path):
    """One openable source of every type Search covers, in ``_KINDS`` order."""
    app, _ = _two_hit_app()
    # A note without keywords fails to load, and a failed note takes no focus.
    app.notes_scope_service.notes = (
        {"id": "note-1", "title": "Note", "content": "Body text", "keywords": []},
    )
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
    # The slow machine: the note's text arrives once the button has focus.
    released = kind != "note"
    load_note = app.notes_scope_service.get_note_detail

    async def held_note(**kwargs):
        deadline = time.monotonic() + 60  # a failed check must not hang the exit
        while not released and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        return await load_note(**kwargs)

    app.notes_scope_service.get_note_detail = held_note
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
        if kind == "note":
            assert screen._notes_state.load_state == "loading"
            released = True
            await _wait_for_condition(
                pilot,
                lambda: screen._notes_state.load_state == "loaded",
                message="the held note never loaded",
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
                getattr(screen.focused, "id", "") == f"library-rag-result-card-{index}"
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
@pytest.mark.parametrize("size", [(160, 50), (60, 24)])
async def test_keys_go_from_the_return_into_the_item_and_back(request, tmp_path, size):
    """Shift+Tab reads on, F6 comes back, and Tab still walks everything."""
    app, _, db = _one_hit_per_type_app(tmp_path)
    request.addfinalizer(db.close_connection)
    host = LibraryGlobalKeyProductionCSSHarness(app)

    async def press_until(pilot, key, reached, message):
        for _ in range(6):  # rail, item list, item, then the way back
            await pilot.press(key)
            for _ in range(5):
                await pilot.pause(0.02)
            if reached():
                return
        raise AssertionError(f"{message}: {screen.focused}")

    async with host.run_test(size=(160, 50)) as pilot:
        screen = await _search(host, pilot)
        await pilot.resize_terminal(*size)
        await pilot.pause()
        for index, kind in enumerate(_KINDS):
            button = await _open(screen, pilot, index)
            pane = f"#{_ITEM_PANES[kind]}"
            await _wait_for_condition(
                pilot,
                lambda pane=pane: any(
                    widget.focusable for widget in screen.query(f"{pane} *")
                ),
                message=f"the {kind} never loaded",
            )
            for _ in range(10):
                await pilot.pause(0.02)

            def in_item(pane=pane):
                return (
                    screen.focused is not None
                    and screen.query_one(pane) in screen.focused.ancestors_with_self
                )

            await pilot.press("shift+tab")
            await _wait_for_condition(
                pilot,
                in_item,
                message=lambda kind=kind: f"{kind}: Shift+Tab went to {screen.focused}",
            )
            await press_until(
                pilot, "f6", lambda: screen.focused is button, f"{kind}: F6 never back"
            )
            if kind == "note":  # a title's autosave repaints the note like this
                _sync_library_canvas(screen, "notes")
                for _ in range(10):
                    await pilot.pause(0.02)
                assert screen.focused is button, screen.focused
            await pilot.press("tab")
            await _wait_for_condition(
                pilot,
                lambda: screen.focused is not button,
                message=f"{kind}: Tab stayed on the way back",
            )
            assert not in_item(), f"{kind}: Tab skipped the page to {screen.focused}"
            await press_until(
                pilot,
                "shift+f6",
                lambda: screen.focused is button,
                f"{kind}: Shift+F6 never back",
            )
            await pilot.press("enter")
            await _wait_for_condition(
                pilot,
                lambda index=index: (
                    getattr(screen.focused, "id", "")
                    == f"library-rag-result-card-{index}"
                ),
                message=f"the {kind} card never got focus back",
            )


@private_profile_test
@pytest.mark.asyncio
async def test_a_note_keeps_focus_through_resizes_and_repaints(request, tmp_path):
    """Neither crossing 120 columns nor an autosave's repaint moves the user."""
    app, _, db = _one_hit_per_type_app(tmp_path)
    request.addfinalizer(db.close_connection)
    host = LibraryGlobalKeyProductionCSSHarness(app)

    async def settle(pilot):
        for _ in range(15):
            await pilot.pause(0.02)

    async with host.run_test(size=(160, 50)) as pilot:
        screen = await _search(host, pilot)
        button = await _open(screen, pilot, _KINDS.index("note"))
        await _wait_for_condition(
            pilot,
            lambda: screen._notes_state.load_state == "loaded",
            message="the note never loaded",
        )
        for size in ((100, 30), (160, 50), (60, 24)):
            await pilot.resize_terminal(*size)
            await settle(pilot)
            assert screen.focused is button, (size, screen.focused)

        screen.query_one("#library-note-save").focus()
        await settle(pilot)
        _sync_library_canvas(screen, "notes")
        await settle(pilot)
        assert getattr(screen.focused, "id", "") == "library-note-save", screen.focused


@private_profile_test
@pytest.mark.asyncio
async def test_a_withdrawn_return_never_holds_focus(request, tmp_path):
    """Ctrl+N ends the visit; a new note that cannot open must not strand focus."""
    app, _, db = _one_hit_per_type_app(tmp_path)
    request.addfinalizer(db.close_connection)
    host = LibraryGlobalKeyProductionCSSHarness(app)
    async with host.run_test(size=(160, 50)) as pilot:
        screen = await _search(host, pilot)
        await pilot.resize_terminal(60, 24)
        await pilot.pause()
        await _open(screen, pilot, _KINDS.index("note"))
        await _wait_for_condition(
            pilot,
            lambda: screen._notes_state.load_state == "loaded",
            message="the note never loaded",
        )
        await pilot.press("ctrl+n")  # the fake's new note has no keywords to load
        await _wait_for_condition(
            pilot,
            lambda: "select it from Notes" in screen._notes_state.notice,
            message="the new note never failed to open",
        )
        for _ in range(15):
            await pilot.pause(0.02)
        assert not screen.query_one("#library-return-results").display
        assert screen.focused in screen.focus_chain, screen.focused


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
async def test_an_open_that_reports_superseded_offers_no_return(
    request, tmp_path, monkeypatch
):
    """Landing on the source's own row does not make it the opened source."""
    app, _, db = _one_hit_per_type_app(tmp_path)
    request.addfinalizer(db.close_connection)
    host = LibraryGlobalKeyProductionCSSHarness(app)
    async with host.run_test(size=(160, 50)) as pilot:
        screen = await _search(host, pilot)

        async def superseded_open(*args, **kwargs):
            await screen._select_library_rail_row("browse-conversations")
            return LibraryEntryReconcileResult.SUPERSEDED

        monkeypatch.setattr(screen, "_open_library_item_by_id", superseded_open)
        await screen._evidence.open_source(
            "conversations", "chat-1", display_name="", evidence=(1, "chat-1")
        )
        await pilot.pause()
        assert screen._library_selected_row_id == "browse-conversations"
        assert screen._evidence.origin is None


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
    host.NOTIFICATION_TIMEOUT = 60  # as above: a slow key press outlives a toast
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
