"""TASK-34000.35: Library Conversations act on the listed item (L-09) and
give the transcript room (L-31).

The real LibraryScreen under the production stylesheet on the shared
bootstrap profile, seeded the way the Library Pilots seed it, with the real
workspace registry (an active workspace the conversations are not in, so
"Use as source" carries its link-on-use reason).
"""

from __future__ import annotations

import threading

import pytest
from rich.cells import cell_len
from textual import events
from textual.pilot import _get_mouse_message_arguments
from textual.widgets import Button, Input, Static

from Tests.UI.test_library_shell import (
    LibraryProductionCSSHarness,
    _active_library_screen,
    _build_test_app,
    _conversation_records,
    _seed_conversations,
    _wait_for_condition,
    _wait_for_library_shell,
    _wait_for_selector,
)
from tldw_chatbook.UI.Screens.library_screen import (
    LIBRARY_ROW_BROWSE_CONVERSATIONS,
    LibraryScreen,
)
from tldw_chatbook.Workspaces.registry_service import WorkspaceRegistryServiceError

# No file-wide asyncio mark: two tests here are sync, and the mark would
# make pytest-asyncio warn on each. asyncio_mode = "auto" (pyproject) marks
# every async test itself.
pytestmark = [pytest.mark.bootstrap_profile]

TITLES = (
    "Thesis: chapter 2 structure", "Release notes draft v1.0",
    "Refactor the ingest pipeline", "Japanese practice: keigo",
    "Kubernetes crashloop debugging", "Half-marathon training plan",
    "Trip planning: Lisbon", "Sourdough starter log", "Budget review Q3",
    "Reading list 2026", "Garden layout ideas", "Interview prep: systems",
)


def _golden_conversations():
    return [
        {
            "id": f"chat-{index:02d}", "title": title, "version": 3,
            "message_count": 40 if index == 0 else 6,
            "last_modified": f"2026-09-{28 - index:02d}T12:00:00Z",
        }
        for index, title in enumerate(TITLES)
    ]


def _host(records=None, *, workspace: bool = True):
    app = _build_test_app()
    _seed_conversations(app, records if records is not None else _golden_conversations())
    if workspace:
        registry = app.workspace_registry_service
        registry.create_workspace(workspace_id="workspace-35", name="Polish 35")
        registry.set_active_workspace("workspace-35")
    screen = LibraryScreen(app)
    screen.restore_state({"library_selected_row_id": LIBRARY_ROW_BROWSE_CONVERSATIONS})
    return app, LibraryProductionCSSHarness(app, screen=screen)


async def _wait_loaded(screen, pilot, conversation_id="chat-00"):
    await _wait_for_library_shell(screen, pilot)
    await _wait_for_selector(screen, pilot, "#library-conversation-reader")

    def loaded() -> bool:
        rs = screen._conversations_state.reader_state
        return rs.loaded_id == conversation_id and rs.loaded_actions_eligible and rs.complete

    await _wait_for_condition(
        pilot, loaded, timeout=30.0,
        message=lambda: f"never loaded {conversation_id}: {screen._conversations_state.reader_state}",
    )


def _record_focus_writes(monkeypatch, screen) -> list:
    """Every ``set_focus`` write from now on (lesson TASK-41601)."""
    writes: list = []
    real = screen.set_focus

    def recording(widget, *args, **kwargs):
        writes.append(widget)
        return real(widget, *args, **kwargs)

    monkeypatch.setattr(screen, "set_focus", recording)
    return writes


async def _terminal_click(host, pilot, widget) -> None:
    """Left-click ``widget`` the way the terminal driver does, after checking
    the hit lands on it (lesson "Pilot click identity…")."""
    widget.scroll_visible(animate=False)
    await pilot.pause()
    x, y = widget.region.x + 1, widget.region.y
    hit, _region = host.screen.get_widget_at(x, y)
    assert hit is widget, f"a click at ({x}, {y}) would land on {hit!r}, not {widget!r}"
    arguments = _get_mouse_message_arguments(widget, (1, 0), button=1)
    for event_type in (events.MouseDown, events.MouseUp):
        event = event_type(**arguments)
        event.set_sender(host)
        host._driver.send_message(event)


async def _focus(screen, pilot, widget) -> None:
    widget.focus()
    await _wait_for_condition(
        pilot, lambda: screen.focused is widget,
        message=lambda: f"{widget!r} never took focus: {screen.focused!r}",
    )


def _filter(screen) -> Input:
    """The CURRENT filter widget. The canvas recomposes on every page apply
    (``LibraryConversationsCanvas.sync_state``), so a held reference goes
    stale after the first settle (pre-flight D2): always re-query."""
    return screen.query_one("#library-conversations-filter", Input)


def _focused_on_filter(screen) -> bool:
    focused = screen.focused
    return focused is not None and focused.id == "library-conversations-filter"


async def _open_filter(screen, pilot) -> None:
    """Reach the filter the way a keyboard user does; at 80x24 the Items pane
    is collapsed, so its grip opens it first (Enter)."""
    if not screen._conversations_state.reader_layout.items_open:
        grip = screen.query_one("#library-conversations-items-grip")
        await _focus(screen, pilot, grip)
        await pilot.press("enter")
        await _wait_for_condition(
            pilot, lambda: screen._conversations_state.reader_layout.items_open,
            message="the Items grip never opened the list",
        )
    await _wait_for_selector(screen, pilot, "#library-conversations-filter")
    await _focus(screen, pilot, _filter(screen))


async def _submit_filter(screen, pilot, query: str) -> None:
    """Focus the current filter, clear it, type and submit with keys, then
    wait for the page to settle AND the recomposed filter to hold focus
    again (``_finish_library_conversation_request_focus``)."""
    if not _focused_on_filter(screen):
        await _focus(screen, pilot, _filter(screen))
    await pilot.press("end")
    if _filter(screen).value:
        await pilot.press(*["backspace"] * len(_filter(screen).value))
    if query:
        await pilot.press(*query)
    await pilot.press("enter")

    def settled() -> bool:
        state = screen._conversations_state
        return (
            state.requested_query == query and state.query == query
            and not state.loading and _focused_on_filter(screen)
        )

    await _wait_for_condition(
        pilot, settled, timeout=30.0,
        message=lambda: f"filter {query!r} never settled: query={screen._conversations_state.query!r} focused={screen.focused!r}",
    )


def _memberships(app, conversation_id: str) -> list:
    return list(app.workspace_registry_service.get_item_memberships(
        item_type="conversation", item_id=conversation_id,
    ))


def _status(screen) -> str:
    return str(screen.query_one("#library-conversation-reader-status", Static).renderable)


def _painted_region(screen, widget) -> str:
    region = widget.region
    strips = list(screen._compositor.render_strips())
    return "\n".join(
        strips[y].crop(region.x, region.right).text
        for y in range(max(0, region.y), min(region.bottom, len(strips)))
    )


# --- L-09 (AC#1) -----------------------------------------------------------


@pytest.mark.parametrize("size", [(160, 45), (80, 24)], ids=["160x45", "80x24"])
async def test_a_filter_that_drops_the_loaded_conversation_loads_its_first_match(
    monkeypatch, size
):
    """AC#1 (L-09, ruling C1/R3). RED on 5f89b829c1: the reader stays on
    "Thesis: chapter 2 structure" (chat-00) while the list shows one match."""
    app, host = _host()
    resumed: list[str] = []
    app.resume_console_conversation = resumed.append
    async with host.run_test(size=size) as pilot:
        screen = _active_library_screen(host)
        await _wait_loaded(screen, pilot)
        await _open_filter(screen, pilot)
        layout_before = screen._conversations_state.reader_layout
        writes = _record_focus_writes(monkeypatch, screen)

        await _submit_filter(screen, pilot, "kubernetes")

        def moved() -> bool:
            rs = screen._conversations_state.reader_state
            return (
                rs.loaded_id == "chat-04" and rs.loaded_actions_in_results
                and _status(screen).startswith("Loaded Kubernetes crashloop debugging")
            )
        await _wait_for_condition(
            pilot, moved, timeout=30.0,
            message=lambda: f"the reader never moved to the first match: {screen._conversations_state.reader_state} / {_status(screen)!r}",
        )
        layout = screen._conversations_state.reader_layout
        assert (layout.items_open, layout.priority_pane) == (
            layout_before.items_open, layout_before.priority_pane
        ), "the first match must load behind the list, not take the stage"
        assert _focused_on_filter(screen), screen.focused
        reader = screen.query_one("#library-conversation-reader")
        assert [w for w in writes if w is not None and (w is reader or reader in w.ancestors)] == [], writes

        row = screen.query(".library-conversation-row").first()
        await _focus(screen, pilot, row)
        await pilot.press("c")
        await _wait_for_condition(
            pilot, lambda: bool(resumed), message="c resumed nothing",
        )
        assert resumed == ["chat-04"]


async def test_a_filter_with_no_match_keeps_the_transcript_and_acts_on_nothing():
    """AC#1 (L-09, ruling C1). RED on 5f89b829c1: the status still reads
    "Loaded Thesis: chapter 2 structure · …", every action is enabled and
    ``c`` resumes chat-00."""
    app, host = _host()
    resumed: list[str] = []
    notices: list[str] = []
    app.resume_console_conversation = resumed.append
    async with host.run_test(size=(160, 45)) as pilot:
        screen = _active_library_screen(host)
        await _wait_loaded(screen, pilot)
        app.notify = lambda message, **kwargs: notices.append(str(message))
        await _open_filter(screen, pilot)
        await _submit_filter(screen, pilot, "zzz")

        actions = (
            "#library-conversation-open-console",
            "#library-conversation-use-source",
            "#library-conversation-archive",
        )

        def fenced() -> bool:
            # The reader widget syncs in the canvas's ``then=`` callback,
            # after the state-level settle (PF3): wait on what is asserted.
            return _status(screen).startswith("Not in current results") and all(
                screen.query_one(selector, Button).disabled for selector in actions
            )

        await _wait_for_condition(
            pilot, fenced,
            message=lambda: f"not fenced: {_status(screen)!r} "
            f"{[(s, screen.query_one(s, Button).disabled) for s in actions]}",
        )
        rs = screen._conversations_state.reader_state
        assert rs.loaded_id == "chat-00" and rs.complete, rs

        read = screen.query_one("#library-conversation-reader-read", Button)
        await _focus(screen, pilot, read)
        stack = len(host.screen_stack)
        await pilot.press("c")
        await _wait_for_condition(pilot, lambda: bool(notices), message="c said nothing")
        assert resumed == []
        assert any("Not in current results" in n for n in notices), notices
        assert len(host.screen_stack) == stack

        # Clearing the filter brings the actions back (ruling R1).
        await _submit_filter(screen, pilot, "")
        await _wait_for_condition(
            pilot,
            lambda: not _status(screen).startswith("Not in current results")
            and not screen.query_one("#library-conversation-open-console", Button).disabled,
            message=lambda: f"actions never came back: {_status(screen)!r}",
        )


async def test_a_filter_that_keeps_the_loaded_conversation_moves_nothing():
    """Guard (R1): a filter that still lists the loaded conversation keeps it."""
    _app, host = _host()
    async with host.run_test(size=(160, 45)) as pilot:
        screen = _active_library_screen(host)
        await _wait_loaded(screen, pilot)
        generation = screen._conversations_state.reader_state.generation
        await _open_filter(screen, pilot)
        await _submit_filter(screen, pilot, "thesis")
        await _wait_for_condition(
            pilot,
            lambda: screen._conversations_state.reader_state.loaded_actions_eligible
            and _status(screen).startswith("Loaded Thesis: chapter 2 structure"),
            message=lambda: f"reader not settled on chat-00: {_status(screen)!r}",
        )
        rs = screen._conversations_state.reader_state
        assert rs.loaded_id == "chat-00"
        assert rs.generation == generation, "no reload"


async def test_a_page_turn_keeps_the_reader_and_its_actions():
    """Guard (R1): an unfiltered page turn is not a filter; nothing moves."""
    _app, host = _host(_conversation_records(25))  # chat-001 … chat-025, 20 a page
    first = "chat-001"
    async with host.run_test(size=(160, 45)) as pilot:
        screen = _active_library_screen(host)
        await _wait_loaded(screen, pilot, first)
        await _terminal_click(host, pilot, screen.query_one("#library-conversations-next", Button))
        await _wait_for_condition(
            pilot,
            lambda: screen._conversations_state.page == 2
            and not screen._conversations_state.loading
            and screen._conversations_state.reader_state.loaded_actions_in_results
            and _status(screen).startswith("Loaded Conversation 001"),
            message=lambda: f"page 2 / reader not settled: {_status(screen)!r}",
        )
        assert screen._conversations_state.reader_state.loaded_id == first


# --- L-09 review fix round 1: a pick still loading is the reader's target ---


def _gate(app, held_id: str) -> tuple[threading.Event, threading.Event]:
    """Hold ``held_id``'s reader reads until the first event is set; the
    second is set once a held read has returned (review probe ``_gate``)."""
    service = app.local_chat_conversation_service
    real = service.get_library_conversation_messages
    release, returned = threading.Event(), threading.Event()

    def gated(conversation_id, **kwargs):
        held = str(conversation_id) == held_id and not release.is_set()
        if held:
            release.wait(20)
        try:
            return real(conversation_id, **kwargs)
        finally:
            if held:
                returned.set()

    service.get_library_conversation_messages = gated
    return release, returned


async def _press_row(screen, pilot, conversation_id: str) -> None:
    """Pick a list row with Enter and wait until its read is in flight."""
    row = next(
        b for b in screen.query(".library-conversation-row")
        if getattr(b, "conversation_id", "") == conversation_id
    )
    await _focus(screen, pilot, row)
    await pilot.press("enter")
    await _wait_for_condition(
        pilot,
        lambda: screen._conversations_state.reader_state.selected_id == conversation_id
        and screen._conversations_state.reader_state.loading,
        message=lambda: f"pick never started: {screen._conversations_state.reader_state}",
    )


def _rows(screen) -> list[str]:
    return [b.conversation_id for b in screen.query(".library-conversation-row")]


def _reader_settled(screen) -> bool:
    rs = screen._conversations_state.reader_state
    return (
        not rs.loading and rs.complete and rs.loaded_id is not None
        and rs.selected_id == rs.loaded_id
    )


async def test_a_listed_pick_still_loading_survives_the_filter():
    """I-1 (review probe A). A row pick whose read is still in flight when a
    new filter applies, and which that filter lists (not first), is the
    reader's target: the first match must not replace it. RED on 38430aee0c:
    the reader settles on chat-02, the filter's first match."""
    app, host = _host()
    async with host.run_test(size=(160, 45)) as pilot:
        screen = _active_library_screen(host)
        await _wait_loaded(screen, pilot)
        release, returned = _gate(app, "chat-06")
        try:
            await _press_row(screen, pilot, "chat-06")
            await _open_filter(screen, pilot)
            await _submit_filter(screen, pilot, "ing")
            assert "chat-06" in _rows(screen)[1:], _rows(screen)
        finally:
            release.set()
        await _wait_for_condition(
            pilot, lambda: returned.is_set() and _reader_settled(screen),
            timeout=30.0,
            message=lambda: f"reader never settled: {screen._conversations_state.reader_state}",
        )
        rs = screen._conversations_state.reader_state
        assert rs.loaded_id == "chat-06", f"the listed pick was replaced by {rs.loaded_id}"
        await _wait_for_condition(
            pilot,
            lambda: screen._conversations_state.reader_state.loaded_actions_in_results
            and _status(screen).startswith("Loaded Trip planning: Lisbon"),
            message=lambda: f"pick not live: {_status(screen)!r}",
        )


async def test_an_unlisted_pick_still_loading_never_gets_live_actions():
    """I-1 (review probe B). A pick still loading that a new filter leaves out
    is the reader's target: the filter's first match replaces it, so a
    conversation the list does not show never lands with live actions and
    ``c`` never resumes it. RED on 38430aee0c: the old loaded chat-00 is
    listed, so the rule cleared; Budget review Q3 (chat-08) landed live."""
    app, host = _host()
    resumed: list[str] = []
    app.resume_console_conversation = resumed.append
    async with host.run_test(size=(160, 45)) as pilot:
        screen = _active_library_screen(host)
        await _wait_loaded(screen, pilot)
        release, returned = _gate(app, "chat-08")
        try:
            await _press_row(screen, pilot, "chat-08")
            await _open_filter(screen, pilot)
            await _submit_filter(screen, pilot, "thesis")
            assert _rows(screen) == ["chat-00"], _rows(screen)
        finally:
            release.set()
        await _wait_for_condition(
            pilot, lambda: returned.is_set() and _reader_settled(screen),
            timeout=30.0,
            message=lambda: f"reader never settled: {screen._conversations_state.reader_state}",
        )
        rs = screen._conversations_state.reader_state
        assert rs.loaded_id == "chat-00" and rs.loaded_actions_in_results, (
            f"a conversation the list does not show landed: {rs.loaded_id} "
            f"in_results={rs.loaded_actions_in_results}"
        )
        await _wait_for_condition(
            pilot,
            lambda: _status(screen).startswith("Loaded Thesis: chapter 2 structure"),
            message=lambda: f"reader not on the first match: {_status(screen)!r}",
        )
        read = screen.query_one("#library-conversation-reader-read", Button)
        await _focus(screen, pilot, read)
        await pilot.press("c")
        await _wait_for_condition(pilot, lambda: bool(resumed), message="c resumed nothing")
        assert resumed == ["chat-00"]


async def test_a_first_load_still_in_flight_is_fenced_by_a_filter_with_no_match():
    """I-1 (the review's ``loaded_id is None`` hole). Nothing is loaded yet
    and the first conversation's read is in flight when a filter with no
    match applies: it lands under "Not in current results", every action
    fenced, and ``c`` resumes nothing. RED on 38430aee0c: with no loaded id
    the rule kept, so chat-00 landed live."""
    app, host = _host()
    resumed: list[str] = []
    notices: list[str] = []
    app.resume_console_conversation = resumed.append
    release, returned = _gate(app, "chat-00")
    try:
        async with host.run_test(size=(160, 45)) as pilot:
            screen = _active_library_screen(host)
            await _wait_for_library_shell(screen, pilot)
            await _wait_for_selector(screen, pilot, "#library-conversation-reader")
            await _wait_for_condition(
                pilot,
                lambda: screen._conversations_state.reader_state.selected_id == "chat-00"
                and screen._conversations_state.reader_state.loading
                and screen._conversations_state.reader_state.loaded_id is None,
                timeout=30.0,
                message=lambda: f"first load never in flight: {screen._conversations_state.reader_state}",
            )
            app.notify = lambda message, **kwargs: notices.append(str(message))
            await _open_filter(screen, pilot)
            await _submit_filter(screen, pilot, "zzz")
            release.set()
            actions = (
                "#library-conversation-open-console",
                "#library-conversation-use-source",
                "#library-conversation-archive",
            )

            def fenced() -> bool:
                rs = screen._conversations_state.reader_state
                return (
                    returned.is_set() and rs.loaded_id == "chat-00" and rs.complete
                    and _status(screen).startswith("Not in current results")
                    and all(screen.query_one(s, Button).disabled for s in actions)
                )

            await _wait_for_condition(
                pilot, fenced, timeout=30.0,
                message=lambda: f"not fenced: {_status(screen)!r} "
                f"{[(s, screen.query_one(s, Button).disabled) for s in actions]}",
            )
            read = screen.query_one("#library-conversation-reader-read", Button)
            await _focus(screen, pilot, read)
            await pilot.press("c")
            await _wait_for_condition(pilot, lambda: bool(notices), message="c said nothing")
            assert resumed == []
            assert any("Not in current results" in n for n in notices), notices
    finally:
        release.set()


async def test_a_fenced_archive_and_undo_say_why():
    """C3 (review minor b): every disabled action says why. After "Use as
    source" links the open conversation (receipt and Undo show), a filter
    with no match fences Undo and Archive, and each carries the "Not in
    current results" sentence as its tooltip. RED on 38430aee0c: neither
    has a tooltip."""
    from tldw_chatbook.Library.library_conversation_reader_state import (
        CONVERSATION_OUTSIDE_RESULTS_SENTENCE as SENTENCE,
    )

    app, host = _host()
    staged: list = []
    app.open_chat_with_handoff = lambda payload, **kwargs: staged.append(payload)
    async with host.run_test(size=(160, 45)) as pilot:
        screen = _active_library_screen(host)
        await _wait_loaded(screen, pilot)
        source = screen.query_one("#library-conversation-use-source", Button)
        await _focus(screen, pilot, source)
        await pilot.press("enter")

        def undo() -> Button:
            return screen.query_one("#library-conversation-link-undo", Button)

        await _wait_for_condition(
            pilot, lambda: bool(_memberships(app, "chat-00")) and undo().display,
            message=lambda: f"never linked: {_memberships(app, 'chat-00')} staged={staged}",
        )
        await _open_filter(screen, pilot)
        await _submit_filter(screen, pilot, "zzz")

        def fenced() -> bool:
            archive = screen.query_one("#library-conversation-archive", Button)
            return (
                _status(screen).startswith("Not in current results")
                and undo().display and undo().disabled and archive.disabled
                and undo().tooltip == SENTENCE and archive.tooltip == SENTENCE
            )

        await _wait_for_condition(
            pilot, fenced,
            message=lambda: f"not fenced with its reason: {_status(screen)!r} "
            f"undo=(display={undo().display}, disabled={undo().disabled}, "
            f"tooltip={undo().tooltip!r}) archive.tooltip="
            f"{screen.query_one('#library-conversation-archive', Button).tooltip!r}",
        )

        # Re-review: clearing the filter unfences both and clears the reason.
        await _submit_filter(screen, pilot, "")

        def unfenced() -> bool:
            archive = screen.query_one("#library-conversation-archive", Button)
            return (
                screen._conversations_state.reader_state.loaded_actions_in_results
                and not _status(screen).startswith("Not in current results")
                and not archive.disabled and not undo().disabled
            )

        await _wait_for_condition(
            pilot, unfenced,
            message=lambda: f"never unfenced: {_status(screen)!r}",
        )
        archive = screen.query_one("#library-conversation-archive", Button)
        assert (undo().tooltip, archive.tooltip) == (None, None), (
            undo().tooltip, archive.tooltip,
        )


async def test_a_row_press_handled_after_the_settle_ignores_an_unlisted_row():
    """Re-review R-1. The canvas recomposes at its next idle after a page
    apply, so a row press handled between the settle and that recompose
    names a conversation the page no longer lists; it must not select it.
    Driven at the handler seam with a real ``Button.Pressed``: the window is
    a few event-loop turns, which a Pilot click cannot hit deterministically.
    RED on 775b031e89: the stale press selects chat-03 (unlisted)."""
    _app, host = _host()
    async with host.run_test(size=(160, 45)) as pilot:
        screen = _active_library_screen(host)
        await _wait_loaded(screen, pilot)
        await _open_filter(screen, pilot)
        await _submit_filter(screen, pilot, "ing")
        await _wait_for_condition(
            pilot,
            lambda: _reader_settled(screen)
            and screen._conversations_state.reader_state.loaded_id == "chat-02",
            timeout=30.0,
            message=lambda: f"first match never loaded: {screen._conversations_state.reader_state}",
        )
        assert "chat-03" not in _rows(screen) and "chat-06" in _rows(screen)

        def press(conversation_id: str) -> None:
            row = Button(conversation_id, classes="library-conversation-row")
            row.conversation_id = conversation_id
            screen.handle_library_conversation_row(Button.Pressed(row))

        press("chat-03")  # an old row, handled before the recompose
        rs = screen._conversations_state.reader_state
        assert (rs.selected_id, screen._selected_conversation_id) == (
            "chat-02", "chat-02",
        ), f"an unlisted row was selected: {rs.selected_id} / {screen._selected_conversation_id}"

        press("chat-06")  # control: a listed row still selects
        await _wait_for_condition(
            pilot,
            lambda: _reader_settled(screen)
            and screen._conversations_state.reader_state.loaded_id == "chat-06"
            and screen._conversations_state.reader_state.loaded_actions_in_results,
            timeout=30.0,
            message=lambda: f"the listed row never loaded: {screen._conversations_state.reader_state}",
        )


# --- L-09 (AC#2): link only when the hand-off can proceed ------------------


async def test_a_refused_stage_takes_back_the_link_it_wrote():
    """AC#2. RED on 5f89b829c1: the membership and its "✓ linked" receipt
    stay after Console refuses the stage."""
    app, host = _host()
    staged: list = []

    def refuse(payload, **kwargs):
        staged.append(payload)
        return False

    app.open_chat_with_handoff = refuse
    async with host.run_test(size=(160, 45)) as pilot:
        screen = _active_library_screen(host)
        await _wait_loaded(screen, pilot)
        source = screen.query_one("#library-conversation-use-source", Button)
        assert not source.disabled, "a link-resolvable block keeps it pressable"
        assert _memberships(app, "chat-00") == []
        selected = screen._selected_conversation_id

        await _terminal_click(host, pilot, source)
        await _wait_for_condition(pilot, lambda: bool(staged), message="the stage was never asked")
        await _wait_for_condition(
            pilot,
            lambda: _memberships(app, "chat-00") == []
            and not screen.query_one("#library-conversation-link-receipt", Static).display
            and not screen.query_one("#library-conversation-link-undo", Button).display,
            message=lambda: f"the link stayed: {_memberships(app, 'chat-00')}",
        )
        assert screen._selected_conversation_id == selected


async def test_take_back_removes_only_what_this_press_inserted():
    """PF5 (pre-flight D8). RED on 5f89b829c1: AttributeError, no
    ``_link_selected_conversation_for_hand_off`` (capability-absent)."""
    app, host = _host()
    registry = app.workspace_registry_service
    async with host.run_test(size=(160, 45)) as pilot:
        screen = _active_library_screen(host)
        await _wait_loaded(screen, pilot)
        take_back = screen._link_selected_conversation_for_hand_off()
        assert callable(take_back)
        assert [m.workspace_id for m in _memberships(app, "chat-00")] == ["workspace-35"]
        # A block standing again hides the visible receipt (the Undo path's
        # gate); the take-back must not depend on it.
        registry.create_workspace(workspace_id="workspace-other", name="Other")
        registry.set_active_workspace("workspace-other")
        screen._invalidate_library_workspace_depth_state()
        screen._sync_library_conversation_reader()
        take_back()
        assert _memberships(app, "chat-00") == []

        # Already linked: this press inserted nothing, so nothing is taken back.
        registry.set_active_workspace("workspace-35")
        registry.link_membership("workspace-35", item_type="conversation",
                                 item_id="chat-00", title=TITLES[0])
        screen._invalidate_library_workspace_depth_state()
        screen._sync_library_conversation_reader()
        noop = screen._link_selected_conversation_for_hand_off()
        assert callable(noop)
        noop()
        assert [m.workspace_id for m in _memberships(app, "chat-00")] == ["workspace-35"]


async def test_a_hand_off_refused_before_staging_writes_no_link():
    """AC#2. RED on 5f89b829c1: the link is written, then the hand-off
    refuses with "Select a conversation before using it in Console."."""
    app, host = _host()
    notices: list[str] = []
    async with host.run_test(size=(160, 45)) as pilot:
        screen = _active_library_screen(host)
        await _wait_loaded(screen, pilot)
        app.notify = lambda message, **kwargs: notices.append(str(message))
        screen._selected_conversation_handoff_payload = lambda: None
        await _terminal_click(host, pilot, screen.query_one("#library-conversation-use-source", Button))
        await _wait_for_condition(pilot, lambda: bool(notices), message="the refusal said nothing")
        assert "Select a conversation before using it in Console." in notices
        assert _memberships(app, "chat-00") == []
        assert not screen.query_one("#library-conversation-link-receipt", Static).display


async def test_the_hand_off_payload_lookup_never_moves_the_list_selection():
    """R4. RED on 5f89b829c1: reading the payload after a page turn re-points
    the list selection to page 2's first row (chat-021)."""
    _app, host = _host(_conversation_records(25))
    async with host.run_test(size=(160, 45)) as pilot:
        screen = _active_library_screen(host)
        await _wait_loaded(screen, pilot, "chat-001")
        await _terminal_click(host, pilot, screen.query_one("#library-conversations-next", Button))
        await _wait_for_condition(
            pilot,
            lambda: screen._conversations_state.page == 2
            and not screen._conversations_state.loading
            and screen._conversations_state.reader_state.loaded_actions_eligible,
            message="page 2 never applied",
        )
        selected = screen._selected_conversation_id
        assert screen._selected_conversation_handoff_payload() is None
        assert screen._selected_conversation_id == selected, (selected, screen._selected_conversation_id)


async def test_a_refused_stage_keeps_a_link_that_existed_before_the_press():
    """Guard (data safety, pre-flight D8): a membership this press did not
    insert survives a refused stage. Linked behind the screen's back, so the
    cached eligibility still offers the link (crit10's Qodo #2 shape)."""
    app, host = _host()
    staged: list = []

    def refuse(payload, **kwargs):
        staged.append(payload)
        return False

    app.open_chat_with_handoff = refuse
    async with host.run_test(size=(160, 45)) as pilot:
        screen = _active_library_screen(host)
        await _wait_loaded(screen, pilot)
        app.workspace_registry_service.link_membership(
            "workspace-35", item_type="conversation", item_id="chat-00", title=TITLES[0],
        )
        assert screen._library_conversation_link_would_unblock(), "the press must take the link path"
        await _terminal_click(host, pilot, screen.query_one("#library-conversation-use-source", Button))
        await _wait_for_condition(pilot, lambda: bool(staged), message="the stage was never asked")
        assert [m.workspace_id for m in _memberships(app, "chat-00")] == ["workspace-35"]


async def test_a_take_back_that_fails_rolls_back_and_says_so(monkeypatch):
    """Data safety. ``unlink_membership`` deletes the row and narrows the RAG
    scope in ONE transaction; a failure inside it (after the DELETE ran) rolls
    the row back. The user is told, and the receipt stays: the link is still
    there, so "✓ linked" is still true. RED on 4cd81bd74f: nothing is taken
    back, so nothing is said."""
    import sqlite3

    app, host = _host()
    registry = app.workspace_registry_service
    app.open_chat_with_handoff = lambda payload, **kwargs: False
    notices: list[str] = []
    inside: list[int] = []

    def fail_after_delete(conn, workspace_id, item_type, item_id):
        inside.append(conn.execute(
            "SELECT COUNT(*) FROM workspace_memberships WHERE item_id = ?", (item_id,),
        ).fetchone()[0])
        raise sqlite3.OperationalError("disk I/O error")

    async with host.run_test(size=(160, 45)) as pilot:
        screen = _active_library_screen(host)
        await _wait_loaded(screen, pilot)
        app.notify = lambda message, **kwargs: notices.append(str(message))
        monkeypatch.setattr(registry, "_remove_unlinked_scope_item", fail_after_delete)
        await _terminal_click(host, pilot, screen.query_one("#library-conversation-use-source", Button))
        await _wait_for_condition(
            pilot, lambda: "This link could not be undone. Try again." in notices,
            message=lambda: f"a failed take-back said nothing: {notices}",
        )
        assert inside == [0], "the DELETE ran inside the transaction before it failed"
        assert [m.workspace_id for m in _memberships(app, "chat-00")] == ["workspace-35"]
        receipt = screen.query_one("#library-conversation-link-receipt", Static)
        await _wait_for_condition(
            pilot, lambda: receipt.display and "✓ linked" in str(receipt.renderable),
            message=lambda: f"the standing link lost its receipt: {receipt.display} {receipt.renderable}",
        )


async def test_use_as_source_outside_the_results_links_nothing_and_says_why():
    """Task 2's fence holds for "Use as source": a conversation the list no
    longer shows is never linked or staged, and the refusal is the outside
    sentence. Driven at the handler seam (the button is disabled). RED on
    4cd81bd74f: the refusal is "Select a conversation before using it in
    Console."."""
    from tldw_chatbook.Library.library_conversation_reader_state import (
        CONVERSATION_OUTSIDE_RESULTS_SENTENCE as SENTENCE,
    )

    app, host = _host()
    staged: list = []
    notices: list[str] = []
    app.open_chat_with_handoff = lambda payload, **kwargs: staged.append(payload)
    async with host.run_test(size=(160, 45)) as pilot:
        screen = _active_library_screen(host)
        await _wait_loaded(screen, pilot)
        await _open_filter(screen, pilot)
        await _submit_filter(screen, pilot, "zzz")
        source = screen.query_one("#library-conversation-use-source", Button)
        await _wait_for_condition(
            pilot, lambda: _status(screen).startswith("Not in current results") and source.disabled,
            message=lambda: f"not fenced: {_status(screen)!r}",
        )
        app.notify = lambda message, **kwargs: notices.append(str(message))
        screen.use_selected_conversation_as_source(Button.Pressed(source))
        assert notices == [SENTENCE], notices
        assert staged == [] and _memberships(app, "chat-00") == []


async def test_a_stage_that_raises_takes_back_the_link_and_says_so():
    """AC#2 (fix round 0): an opener that raises is a stage that did not
    happen, so the link this press inserted is taken back and the failure is
    reported (Media's precedent sentence). Driven at the handler seam so the
    RED reads as an assertion: on c8ece99d7f the error escapes the press (a
    real press crashes the app) and the link stays."""
    app, host = _host()
    notices: list[str] = []

    def explode(payload, **kwargs):
        raise RuntimeError("Console exploded")

    app.open_chat_with_handoff = explode
    async with host.run_test(size=(160, 45)) as pilot:
        screen = _active_library_screen(host)
        await _wait_loaded(screen, pilot)
        app.notify = lambda message, **kwargs: notices.append(str(message))
        source = screen.query_one("#library-conversation-use-source", Button)
        assert not source.disabled, "a link-resolvable block keeps it pressable"
        try:
            screen.use_selected_conversation_as_source(Button.Pressed(source))
        except RuntimeError as exc:
            escaped = exc
        else:
            escaped = None
        assert escaped is None and _memberships(app, "chat-00") == [], (
            f"escaped={escaped!r} link={_memberships(app, 'chat-00')}"
        )
        assert notices == [
            "Can't use this conversation in Console — Console could not take it. "
            "Next: try again."
        ], notices
        await _wait_for_condition(
            pilot,
            lambda: not screen.query_one("#library-conversation-link-receipt", Static).display
            and not screen.query_one("#library-conversation-link-undo", Button).display,
            message="the taken-back link kept its receipt",
        )


_LINK_FAILED = "This conversation could not be linked to the active workspace. Try again."


async def test_a_failed_membership_read_links_nothing(monkeypatch):
    """Review Minor 1 (fail closed). The membership read that decides what a
    press may take back is the link's ONLY read; when it fails, nothing is
    linked or staged and the press says so. RED on 438862dc0f: a separate
    pre-read swallowed the failure, the link's own identical read then
    succeeded, and a refused stage left the link behind."""
    app, host = _host()
    registry = app.workspace_registry_service
    staged: list = []
    notices: list[str] = []

    def refuse(payload, **kwargs):
        staged.append(payload)
        return False

    app.open_chat_with_handoff = refuse
    real = registry.get_item_memberships
    failed: list[str] = []

    def fail_first(*args, **kwargs):
        if not failed and kwargs.get("item_id") == "chat-00":
            failed.append("chat-00")
            raise WorkspaceRegistryServiceError("Workspace storage is unavailable.")
        return real(*args, **kwargs)

    async with host.run_test(size=(160, 45)) as pilot:
        screen = _active_library_screen(host)
        await _wait_loaded(screen, pilot)
        app.notify = lambda message, **kwargs: notices.append(str(message))
        monkeypatch.setattr(registry, "get_item_memberships", fail_first)
        await _terminal_click(host, pilot, screen.query_one("#library-conversation-use-source", Button))
        await _wait_for_condition(
            pilot, lambda: bool(notices or staged), message="the press did nothing",
        )
        assert failed == ["chat-00"]
        outcome = (notices, len(staged), [m.workspace_id for m in _memberships(app, "chat-00")])
        assert outcome == ([_LINK_FAILED], 0, []), outcome
        assert not screen.query_one("#library-conversation-link-receipt", Static).display


async def test_a_link_that_fails_after_its_write_leaves_no_membership(monkeypatch):
    """Review Minor 2. ``link_membership`` commits its INSERT, then reads the
    row back; a failure there used to leave a membership the press had just
    said was not made. The read before the link proved it absent, so the
    failed link removes it (best effort). RED on 438862dc0f: the committed
    membership stays behind the "could not be linked" notice."""
    from tldw_chatbook.Workspaces import registry_service

    app, host = _host()
    staged: list = []
    notices: list[str] = []
    app.open_chat_with_handoff = lambda payload, **kwargs: staged.append(payload)
    real = registry_service._membership_from_row
    read_back: list[str] = []

    def fail_once(row):
        if not read_back:
            read_back.append(row["item_id"])
            raise WorkspaceRegistryServiceError("Workspace membership link failed.")
        return real(row)

    async with host.run_test(size=(160, 45)) as pilot:
        screen = _active_library_screen(host)
        await _wait_loaded(screen, pilot)
        app.notify = lambda message, **kwargs: notices.append(str(message))
        monkeypatch.setattr(registry_service, "_membership_from_row", fail_once)
        await _terminal_click(host, pilot, screen.query_one("#library-conversation-use-source", Button))
        await _wait_for_condition(
            pilot, lambda: bool(notices or staged), message="the press did nothing",
        )
        assert read_back == ["chat-00"], "the read-back ran after the INSERT committed"
        outcome = (notices, len(staged), [m.workspace_id for m in _memberships(app, "chat-00")])
        assert outcome == ([_LINK_FAILED], 0, []), outcome
        assert not screen.query_one("#library-conversation-link-receipt", Static).display


async def test_a_refusal_after_the_link_takes_it_back_and_says_why(monkeypatch):
    """Review Minor 3. The item-eligibility check reads the depth state the
    link refreshed; when it still refuses (a second block the cached state
    did not show), the link this press inserted is taken back and the reason
    is said. Guard: passes on 438862dc0f; pinned by deleting that take-back."""
    from tldw_chatbook.UI.Library_Modules import (
        library_conversations_controller as controller_module,
    )

    app, host = _host()
    staged: list = []
    notices: list[str] = []
    seen: list[list[str]] = []
    app.open_chat_with_handoff = lambda payload, **kwargs: staged.append(payload)

    def refuse(state, *, item_type, item_id):
        seen.append([m.workspace_id for m in _memberships(app, item_id)])
        return False, "Blocked for a second reason."

    async with host.run_test(size=(160, 45)) as pilot:
        screen = _active_library_screen(host)
        await _wait_loaded(screen, pilot)
        app.notify = lambda message, **kwargs: notices.append(str(message))
        monkeypatch.setattr(controller_module, "library_item_context_handoff", refuse)
        await _terminal_click(host, pilot, screen.query_one("#library-conversation-use-source", Button))
        await _wait_for_condition(pilot, lambda: bool(notices), message="the refusal said nothing")
        assert seen == [["workspace-35"]], f"eligibility must be asked after the link: {seen}"
        outcome = (notices, len(staged), [m.workspace_id for m in _memberships(app, "chat-00")])
        assert outcome == (["Blocked for a second reason."], 0, []), outcome
        await _wait_for_condition(
            pilot,
            lambda: not screen.query_one("#library-conversation-link-receipt", Static).display
            and not screen.query_one("#library-conversation-link-undo", Button).display,
            message="the taken-back link kept its receipt",
        )


# --- L-31 (AC#3, part 1): one compact header ---------------------------------


def test_the_action_row_wraps_to_two_columns_then_stacks():
    """R10. RED on 5f89b829c1: ImportError (capability-absent)."""
    from tldw_chatbook.Widgets.Library.library_conversation_reader import (
        conversation_action_columns,
    )

    widths = (21, 15, 22)  # "Resume conversation", "Use as source", "Archive conversation"
    assert conversation_action_columns(widths, 68) == 3
    assert conversation_action_columns(widths, 48) == 2
    assert conversation_action_columns(widths, 30) == 1
    assert conversation_action_columns(widths, 0) == 3
    assert conversation_action_columns((21,), 10) == 1


def _assert_header_paints_whole(screen, status, reason) -> None:
    """The painted claims (lesson "A long button label passed every headless
    test and was cut off at 80x24"): the reason is one whole line, the status
    is one line (cut with an ellipsis, never wrapped), and every displayed
    action paints its whole label."""
    painted_reason = _painted_region(screen, reason)
    assert reason.region.height == 1, painted_reason
    assert painted_reason.strip() == str(reason.renderable), painted_reason
    painted_status = _painted_region(screen, status).rstrip()
    full = str(status.renderable)
    assert "\n" not in painted_status, painted_status
    assert painted_status == full or (
        painted_status.endswith("…") and full.startswith(painted_status[:-1])
    ), (painted_status, full)
    row = screen.query_one(".library-conversation-reader-actions")
    for button in row.query(Button).results(Button):
        if button.display:
            painted = _painted_region(screen, button)
            assert str(button.label) in painted, (button.id, painted)


# A compact action paints label + 4 cells (``get_content_width``'s 2 plus
# the Button's own ``padding: 0 1``; the row has no padding): 23 + 17 + 24 =
# 64. Only 80x24's reader (row 68 cells) fits one row; 64x24 (52), 120x36
# (48) and 160x45 (60) take two columns. 100x30 (row 42 cells) stacks them,
# one per row (review Minor 2: the only node that reaches
# ``library-conversation-actions-stacked``).
@pytest.mark.parametrize(
    ("size", "status_row"),
    [((120, 36), 5), ((80, 24), 4), ((64, 24), 5), ((160, 45), 5), ((100, 30), 7)],
    ids=["120x36", "80x24", "64x24", "160x45", "100x30"],
)
async def test_the_reader_header_is_one_compact_block(size, status_row):
    """AC#3 part 1 (O3). RED on 5f89b829c1: the status line sits at reader
    row 11 (two rows) at 120x36 under a heading and a 7-row action stack.
    64x24 (the floor) and 160x45 added by the coordinator; the painted
    claims are pinned at the floor and at 120x36."""
    _app, host = _host()
    async with host.run_test(size=size) as pilot:
        screen = _active_library_screen(host)
        await _wait_loaded(screen, pilot)
        reader = screen.query_one("#library-conversation-reader")
        status = screen.query_one("#library-conversation-reader-status", Static)
        # PF3: the row fit relayouts after load; wait on the asserted geometry.
        await _wait_for_condition(
            pilot,
            lambda: status.region.height == 1
            and status.region.y - reader.region.y + 1 <= status_row,
            message=lambda: f"status at reader row {status.region.y - reader.region.y + 1}, "
            f"{status.region.height} rows (want <= {status_row}, 1)",
        )
        assert "Conversation reader" not in _painted_region(screen, reader)
        assert not screen.query("#library-conversation-link-workspace")
        reason = screen.query_one("#library-conversation-open-console-blocked", Static)
        assert str(reason.renderable) == "Adds it to this workspace first — you can undo."
        if size == (120, 36):
            assert _painted_region(screen, reason).strip() == str(reason.renderable)
        if size in ((120, 36), (64, 24)):
            _assert_header_paints_whole(screen, status, reason)
        row = screen.query_one(".library-conversation-reader-actions")
        for button in row.query(Button).results(Button):
            if button.display:
                assert reader.region.contains_region(button.region), button.id
                assert cell_len(str(button.label)) <= button.content_region.width, button.id


async def test_the_status_tooltip_carries_a_markup_shaped_title_literally():
    """Review Focus 6 (R13). RED on 5f89b829c1: the status has no tooltip."""
    from rich.text import Text

    records = _golden_conversations()
    records[0]["title"] = "[b]Release[/b] notes [/]"
    _app, host = _host(records)
    async with host.run_test(size=(120, 36)) as pilot:
        screen = _active_library_screen(host)
        await _wait_loaded(screen, pilot)
        status = screen.query_one("#library-conversation-reader-status", Static)
        await _wait_for_condition(
            pilot, lambda: status.tooltip is not None, message="the status has no tooltip",
        )
        assert Text.from_markup(str(status.tooltip)).plain == str(status.renderable)
        assert "[b]Release[/b] notes [/]" in str(status.renderable)


@pytest.mark.parametrize("size", [(64, 24), (120, 36)], ids=["64x24", "120x36"])
async def test_tab_still_reaches_every_header_action_in_reading_order(size, monkeypatch):
    """L-31 (coordinator): the wrapped row keeps every action on the focus
    chain, in reading order, and nothing else joins it. Every ``set_focus``
    write is recorded (lesson TASK-41601). RED on 1311fcb19d: Tab stops on
    "Link to workspace" between Archive and Find. Fix round 1 (review Minor
    1): "Use as source" is the last action, so it follows Archive. Task 7
    (L-31 part 2, PR #4026 LIB-08): the Find toggle joins the modes row
    after Info, and the closed Find bar leaves the chain, so Tab goes from
    "Use as source" straight to the transcript."""
    _app, host = _host()
    async with host.run_test(size=size) as pilot:
        screen = _active_library_screen(host)
        await _wait_loaded(screen, pilot)
        await _focus(screen, pilot, screen.query_one("#library-conversation-reader-read", Button))
        expected = [
            "library-conversation-reader-info",
            "library-conversation-reader-find-toggle",
            "library-conversation-open-console",
            "library-conversation-archive",
            "library-conversation-use-source",
            "library-conversation-reader-messages",
        ]
        writes = _record_focus_writes(monkeypatch, screen)
        for _step in expected:
            before = screen.focused
            await pilot.press("tab")
            await _wait_for_condition(
                pilot, lambda before=before: screen.focused is not before,
                message=lambda: f"Tab left focus on {screen.focused!r}",
            )
        assert [getattr(w, "id", None) for w in writes] == expected, writes


def _action_width_mismatches(screen) -> list:
    """Displayed actions not painted at label + 4 (Button's 2 + padding 0 1)."""
    row = screen.query_one(".library-conversation-reader-actions")
    return [
        (button.id, str(button.label), button.region.width)
        for button in row.query(Button).results(Button)
        if button.display and button.region.width != cell_len(str(button.label)) + 4
    ]


async def test_an_action_label_that_changes_relayouts_its_row():
    """R10's measurement is only true if each action is as wide as its label.
    A Button label change never relayouts an auto-width Button, and a row's
    arrangement is cached by its own size, so a label that grows ("Use as
    source" -> "○ Use as source" when the page goes stale) paints cut off in
    the width it had. Guard: passes on 1311fcb19d, where the reason Static
    sat inside the stacked container and its own relayout cleared that
    cache; with the reason under the row it painted "○ Use as" in 17 cells
    until the reader relayouted the buttons (M5)."""
    _app, host = _host()
    async with host.run_test(size=(80, 24)) as pilot:
        screen = _active_library_screen(host)
        await _wait_loaded(screen, pilot)
        source = screen.query_one("#library-conversation-use-source", Button)
        await _wait_for_condition(
            pilot,
            lambda: str(source.label) == "Use as source" and not _action_width_mismatches(screen),
            message=lambda: f"stale action widths after load: {_action_width_mismatches(screen)}",
        )
        screen._conversations_state.freshness = "stale"
        screen._invalidate_library_workspace_depth_state()
        screen._sync_library_conversation_reader()
        await _wait_for_condition(
            pilot,
            lambda: str(source.label) == "○ Use as source"
            and not _action_width_mismatches(screen)
            and "○ Use as source" in _painted_region(screen, source),
            message=lambda: f"after the stale flip: {_action_width_mismatches(screen)} "
            f"painted {_painted_region(screen, source)!r}",
        )


# --- L-31 fix round 1: the one line paints what the user needs now -----------

_PAINT_SIZES = pytest.mark.parametrize("size", [(64, 24), (120, 36)], ids=["64x24", "120x36"])


def _painted_status(screen) -> str:
    return _painted_region(
        screen, screen.query_one("#library-conversation-reader-status", Static)
    ).strip()


@_PAINT_SIZES
async def test_a_load_in_flight_paints_its_loading_copy(size):
    """Review I1. The status is one line cut at its tail, so what changes
    leads it and the collapsed list's summary goes last. RED on 49bc1e8a98
    at 64x24: the list summary ("Conversations (12) · …") leads and the
    loading copy is never painted."""
    app, host = _host()
    release, _returned = _gate(app, "chat-00")
    try:
        async with host.run_test(size=size) as pilot:
            screen = _active_library_screen(host)
            await _wait_for_library_shell(screen, pilot)
            await _wait_for_selector(screen, pilot, "#library-conversation-reader")
            await _wait_for_condition(
                pilot,
                lambda: screen._conversations_state.reader_state.loading
                and _painted_status(screen).startswith("Loading Thesis: chapter 2 structure"),
                timeout=30.0,
                message=lambda: f"painted {_painted_status(screen)!r} "
                f"for {screen._conversations_state.reader_state}",
            )
    finally:
        release.set()


@_PAINT_SIZES
async def test_a_failed_load_paints_its_error_copy(size):
    """Review I1. Error copy leads the line. RED on 49bc1e8a98 at 64x24: the
    list summary leads and the error is never painted."""
    app, host = _host()

    def unreadable(conversation_id, **kwargs):
        raise RuntimeError("detail store offline")

    app.local_chat_conversation_service.get_library_conversation_messages = unreadable
    async with host.run_test(size=size) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _wait_for_selector(screen, pilot, "#library-conversation-reader")

        def error_painted() -> bool:
            error = screen._conversations_state.reader_state.error or ""
            return bool(error) and _painted_status(screen).startswith(error)

        await _wait_for_condition(
            pilot, error_painted, timeout=30.0,
            message=lambda: f"painted {_painted_status(screen)!r} "
            f"for error {screen._conversations_state.reader_state.error!r}",
        )


@_PAINT_SIZES
@pytest.mark.parametrize(
    ("query", "copy"),
    [("zzqx", "Find: 0 exact matches."), ("Saved", "Find: 40 exact matches.")],
    ids=["no-match", "matches"],
)
async def test_find_feedback_paints_before_the_reader_state(size, query, copy):
    """Review I1. Find's result (including none) is the line's head while a
    Find is active. RED on 49bc1e8a98 at both sizes: it was appended after
    "… messages · complete." and cut off by the ellipsis. Task 7: Find opens
    on demand, so Ctrl+F opens it the way a user does; the count stays on
    this line, because #4026's position line under the bar shows only
    "Match i of N" after a navigation, never the count or "Searching…"."""
    _app, host = _host()
    async with host.run_test(size=size) as pilot:
        screen = _active_library_screen(host)
        await _wait_loaded(screen, pilot)
        find = screen.query_one("#library-conversation-reader-find", Input)
        await pilot.press("ctrl+f")
        await _wait_for_condition(
            pilot, lambda: find.display and screen.focused is find,
            message=lambda: f"Find never opened: display={find.display} focused={screen.focused!r}",
        )
        await pilot.press(*query)
        await pilot.press("enter")
        await _wait_for_condition(
            pilot, lambda: _painted_status(screen).startswith(copy), timeout=30.0,
            message=lambda: f"painted {_painted_status(screen)!r}, full "
            f"{str(screen.query_one('#library-conversation-reader-status', Static).renderable)!r}",
        )


@pytest.mark.parametrize(
    "size", [(64, 24), (120, 36), (80, 24), (160, 45)],
    ids=["64x24", "120x36", "80x24", "160x45"],
)
async def test_the_reason_paints_directly_under_use_as_source(size):
    """Review Minor 1. The reason explains "Use as source", so it paints on
    the line directly under the action-row line that holds it: in a wrapped
    row, Use as source is the last action. RED on 49bc1e8a98 at 64x24,
    120x36 and 160x45: two columns left "Archive conversation" alone on the
    last line, over the reason."""
    _app, host = _host()
    async with host.run_test(size=size) as pilot:
        screen = _active_library_screen(host)
        await _wait_loaded(screen, pilot)
        row = screen.query_one(".library-conversation-reader-actions")
        source = screen.query_one("#library-conversation-use-source", Button)
        reason = screen.query_one("#library-conversation-open-console-blocked", Static)
        await _wait_for_condition(
            pilot,
            lambda: reason.display and reason.region.y == source.region.bottom
            and row.region.bottom == source.region.bottom,
            message=lambda: f"Use as source on line {source.region.y}, reason on "
            f"{reason.region.y}: {_painted_region(screen, row).splitlines()!r}",
        )
        assert "Use as source" in _painted_region(screen, row).splitlines()[-1]
        assert _painted_region(screen, reason).strip() == str(reason.renderable)


def test_the_status_order_is_error_find_state_then_list_summary():
    """Review I1, the whole order in one composition: "Not in current
    results" (C3) leads; error copy beats live Find feedback, which beats the
    reader's own state; the collapsed list's summary is always last. RED on
    49bc1e8a98: the summary led and Find trailed."""
    from tldw_chatbook.Library.library_conversation_reader_state import (
        ConversationReaderState,
    )
    from tldw_chatbook.Widgets.Library.library_conversation_reader import (
        LibraryConversationReader,
    )

    summary = {"_list_summary": "Conversations (12) · Thesis"}
    find = {"find_query": "Saved", "find_complete": True}

    def status(**state) -> str:
        return LibraryConversationReader(
            ConversationReaderState(**state),
            loaded_metadata={"title": "Thesis", **summary},
            selected_metadata={"title": "Thesis"},
        )._status_text()

    assert status(selected_id="c", error="Couldn't load this conversation.", **find) == (
        "Couldn't load this conversation. Selected Thesis (c). · Find: 0 exact matches. "
        "· Conversations (12) · Thesis"
    )
    assert status(selected_id="c", loading=True, **find) == (
        "Find: 0 exact matches. · Loading Thesis (c)… · Conversations (12) · Thesis"
    )
    assert status(
        selected_id="c", loaded_id="c", complete=True, outside_results=True, **find
    ) == (
        "Not in current results · Find: 0 exact matches. · Loaded Thesis · 0 of 0 "
        "messages · complete. · Conversations (12) · Thesis"
    )


# --- L-31 (AC#3, part 2): the transcript starts high; Find on demand --------


@pytest.mark.parametrize("size", [(120, 36), (80, 24), (160, 45)], ids=["120x36", "80x24", "160x45"])
async def test_the_first_message_starts_high_in_the_reader(size):
    """AC#3. RED on 5f89b829c1: reader row 20 at 120x36; at 80x24 row 20 of
    a 19-row pane, so no message line is painted."""
    _app, host = _host()
    async with host.run_test(size=size) as pilot:
        screen = _active_library_screen(host)
        await _wait_loaded(screen, pilot)
        reader = screen.query_one("#library-conversation-reader")
        messages = screen.query_one("#library-conversation-reader-messages")
        text = screen._conversations_state.reader_state.messages[0].text
        limit = 8 if size == (120, 36) else reader.region.height

        def row() -> int:
            first = messages.children[0]
            return first.region.y - reader.region.y + 1 if first.region.height else 999

        # PF3: the first row mounts, then lays out; wait on the asserted facts.
        await _wait_for_condition(
            pilot,
            lambda: bool(messages.children)
            and row() <= limit
            and reader.scroll_y == 0
            and text.splitlines()[0][:20] in _painted_region(screen, reader),
            message=lambda: f"first message at reader row {row() if messages.children else None} "
            f"(limit {limit}), scroll_y={reader.scroll_y}",
        )
        assert not screen.query_one("#library-conversation-reader-find", Input).display


async def test_ctrl_f_opens_find_on_demand_and_closes_it(monkeypatch):
    """AC#3 ("Find stays reachable with ctrl+f"). RED on 5f89b829c1: focus
    stays on the list row."""
    _app, host = _host()
    async with host.run_test(size=(120, 36)) as pilot:
        screen = _active_library_screen(host)
        await _wait_loaded(screen, pilot)
        row = screen.query(".library-conversation-row").first()
        await _focus(screen, pilot, row)
        find = screen.query_one("#library-conversation-reader-find", Input)
        writes = _record_focus_writes(monkeypatch, screen)
        await pilot.press("ctrl+f")
        await _wait_for_condition(
            pilot, lambda: find.display and screen.focused is find,
            message=lambda: f"Find never opened: display={find.display} focused={screen.focused!r}",
        )
        assert [w for w in writes if w is not None] == [find], writes
        writes.clear()
        await pilot.press("ctrl+f")
        read = screen.query_one("#library-conversation-reader-read", Button)
        await _wait_for_condition(
            pilot, lambda: not find.display and screen.focused is read,
            message=lambda: f"Find never closed: display={find.display} focused={screen.focused!r}",
        )
        assert find not in writes, writes


async def test_ctrl_f_still_opens_and_closes_the_media_reader_find_bar():
    """Guard (coordinator: Ctrl+F on the Media reader works exactly as
    before; both destinations pinned). The Conversations arm in
    ``check_action`` and the branch in ``action_library_media_reader_find``
    are fenced to the Conversations row, so on Media the key still opens the
    Media reader's own Find bar and closes it again. Passes on 0816fe8555 on
    purpose; the arm without its row fence (M4) turns it RED."""
    from Tests.UI.test_library_crit10_viewer import _media_host, _open_first_media_reader

    host = _media_host()
    async with host.run_test(size=(235, 52)) as pilot:
        screen = await _open_first_media_reader(host, pilot)
        assert screen.check_action("library_media_reader_find", ()) is True
        await pilot.press("ctrl+f")
        await _wait_for_condition(
            pilot,
            lambda: screen._media_state.find_open
            and bool(screen.query("#library-media-content-search-controls")),
            message=lambda: f"Media Find never opened: find_open={screen._media_state.find_open}",
        )
        await pilot.press("ctrl+f")
        await _wait_for_condition(
            pilot,
            lambda: not screen._media_state.find_open
            and not screen.query("#library-media-content-search-controls"),
            message=lambda: f"Media Find never closed: find_open={screen._media_state.find_open}",
        )


# --- L-31 fix round 1: closing Find ends it, Escape closes it, Find is per
# conversation, and Ctrl+F only reaches a reader on screen -----------------


async def _open_find(screen, pilot) -> Input:
    """Ctrl+F the way a user does, then wait until the box shows and has focus."""
    find = screen.query_one("#library-conversation-reader-find", Input)
    await pilot.press("ctrl+f")
    await _wait_for_condition(
        pilot, lambda: find.display and screen.focused is find,
        message=lambda: f"Find never opened: display={find.display} focused={screen.focused!r}",
    )
    return find


async def _submit_find(screen, pilot, query: str) -> None:
    """Type into the focused Find box, press Enter, and wait for the result."""
    await pilot.press(*query)
    await pilot.press("enter")

    def found() -> bool:
        rs = screen._conversations_state.reader_state
        return rs.find_query == query and rs.find_complete and bool(rs.find_matches)

    await _wait_for_condition(
        pilot, found, timeout=30.0,
        message=lambda: f"Find {query!r} never resolved: {screen._conversations_state.reader_state}",
    )


async def _pick(screen, pilot, conversation_id: str) -> None:
    """Pick a list row with Enter and wait until its transcript has settled."""
    rs0 = screen._conversations_state.reader_state
    row = next(
        b for b in screen.query(".library-conversation-row")
        if getattr(b, "conversation_id", "") == conversation_id
    )
    await _focus(screen, pilot, row)
    await pilot.press("enter")
    await _wait_for_condition(
        pilot,
        lambda: screen._conversations_state.reader_state.generation > rs0.generation
        and screen._conversations_state.reader_state.loaded_id == conversation_id
        and _reader_settled(screen),
        timeout=30.0,
        message=lambda: f"pick of {conversation_id} never settled: {screen._conversations_state.reader_state}",
    )


def _find_ended(screen) -> bool:
    status = str(screen.query_one("#library-conversation-reader-status", Static).renderable)
    return (
        not screen.query_one("#library-conversation-reader-find", Input).display
        and screen._conversations_state.reader_state.find_query == ""
        and "Find:" not in status
        and "Find:" not in _painted_status(screen)
    )


@pytest.mark.parametrize("gesture", ["ctrl+f", "toggle", "escape"])
async def test_closing_find_ends_its_search(gesture):
    """Review C3 (ruling: closing Find clears its query). Every close path
    (Ctrl+F, the ✓ Find toggle, Escape) ends the search: the bar stays shut
    through the next sync and the status drops its Find copy. RED on
    111d025159: the query survives the close, the status still leads "Find:
    40 exact matches." (Escape does not close at all), and the next sync
    reopens the bar."""
    _app, host = _host()
    async with host.run_test(size=(120, 36)) as pilot:
        screen = _active_library_screen(host)
        await _wait_loaded(screen, pilot)
        find = await _open_find(screen, pilot)
        await _submit_find(screen, pilot, "Saved")
        await _wait_for_condition(
            pilot, lambda: _painted_status(screen).startswith("Find: 40 exact matches."),
            message=lambda: f"painted {_painted_status(screen)!r}",
        )
        if gesture == "toggle":
            await _focus(
                screen, pilot, screen.query_one("#library-conversation-reader-find-toggle", Button)
            )
            await pilot.press("enter")
        else:
            await pilot.press(gesture)
        await _wait_for_condition(
            pilot, lambda: _find_ended(screen),
            message=lambda: f"after {gesture}: display={find.display} "
            f"query={screen._conversations_state.reader_state.find_query!r} "
            f"painted={_painted_status(screen)!r}",
        )
        screen._sync_library_conversation_reader()
        assert not find.display, "the next sync reopened the closed Find bar"
        await _wait_for_condition(
            pilot, lambda: _find_ended(screen)
            and _painted_status(screen).startswith("Loaded Thesis: chapter 2 structure"),
            message=lambda: f"after a sync: display={find.display} painted={_painted_status(screen)!r}",
        )


@pytest.mark.parametrize("panes", ["open", "closed"])
async def test_escape_closes_an_open_find_bar_first(panes, monkeypatch):
    """Review C1 (Library's close-first rule for a transient bar, as Media's
    Find): Escape from the open Find bar closes it and puts focus on Read,
    with the Library and Items panes both open and both closed, and the
    footer names that Escape "close". RED on 111d025159 at the footer: it
    names Escape "focus Items" (open) or "leave field" (closed), the Items
    hop and the canvas blur, neither of which closes the bar."""
    _app, host = _host()
    async with host.run_test(size=(160, 45)) as pilot:
        screen = _active_library_screen(host)
        await _wait_loaded(screen, pilot)

        def layout():
            return screen._conversations_state.reader_layout

        if panes == "closed":
            for grip, flag in (
                ("#library-conversations-items-grip", "items_open"),
                ("#library-conversations-library-grip", "library_open"),
            ):
                if getattr(layout(), flag):
                    await _focus(screen, pilot, screen.query_one(grip))
                    await pilot.press("enter")
                    await _wait_for_condition(
                        pilot, lambda flag=flag: not getattr(layout(), flag),
                        message=lambda flag=flag: f"{flag} never closed: {layout()}",
                    )
        else:
            assert layout().library_open and layout().items_open, layout()
        find = await _open_find(screen, pilot)
        read = screen.query_one("#library-conversation-reader-read", Button)
        assert ("esc", "close") in screen._library_footer_shortcuts_for_current_state()
        # F1 lists every Escape binding whose gate passes: one row, the close.
        escapes = ("library_reader_find_close", "library_blur_text_field", "library_list_focus_rail")
        assert [a for a in escapes if screen.check_action(a, ())] == ["library_reader_find_close"]
        writes = _record_focus_writes(monkeypatch, screen)
        await pilot.press("escape")
        await _wait_for_condition(
            pilot, lambda: not find.display and screen.focused is read,
            message=lambda: f"Escape left display={find.display} focused={screen.focused!r}",
        )
        assert [w for w in writes if w is not None] == [read], writes
        assert ("esc", "close") not in screen._library_footer_shortcuts_for_current_state()


async def test_find_is_per_conversation():
    """Review C2 (ruling: Find is per conversation, as Media's is per item).
    Picking a DIFFERENT conversation closes the bar and drops the query, so
    its transcript starts high again; re-picking the open conversation keeps
    both. RED on 111d025159: the bar and the query follow to the next
    conversation, whose first message sits on reader row 13."""
    _app, host = _host()
    async with host.run_test(size=(120, 36)) as pilot:
        screen = _active_library_screen(host)
        await _wait_loaded(screen, pilot)
        reader = screen.query_one("#library-conversation-reader")
        find = screen.query_one("#library-conversation-reader-find", Input)
        toggle = screen.query_one("#library-conversation-reader-find-toggle", Button)
        messages = screen.query_one("#library-conversation-reader-messages")

        def first_row() -> int:
            first = messages.children[0] if messages.children else None
            return first.region.y - reader.region.y + 1 if first and first.region.height else 999

        def closed_and_high() -> bool:
            return (
                not find.display and str(toggle.label) == "Find" and find.value == ""
                and screen._conversations_state.reader_state.find_query == ""
                and first_row() == 7
            )

        def state() -> str:
            return (
                f"display={find.display} toggle={str(toggle.label)!r} value={find.value!r} "
                f"query={screen._conversations_state.reader_state.find_query!r} row={first_row()}"
            )

        await _open_find(screen, pilot)
        await _pick(screen, pilot, "chat-01")
        await _wait_for_condition(
            pilot, closed_and_high, message=lambda: f"an empty bar followed to chat-01: {state()}",
        )
        await _open_find(screen, pilot)
        await _submit_find(screen, pilot, "message")
        await _pick(screen, pilot, "chat-02")
        await _wait_for_condition(
            pilot, closed_and_high, message=lambda: f"the search followed to chat-02: {state()}",
        )
        assert "Find:" not in _painted_status(screen), _painted_status(screen)
        await _open_find(screen, pilot)
        await _submit_find(screen, pilot, "message")
        await _pick(screen, pilot, "chat-02")
        await _wait_for_condition(
            pilot,
            lambda: find.display and screen._conversations_state.reader_state.find_query == "message",
            message=lambda: f"re-picking the open conversation lost its search: {state()}",
        )


async def test_ctrl_f_is_refused_while_the_list_holds_the_stage():
    """Review I1. At 80x24 with the Items pane over the reader the reader has
    no width, so Ctrl+F is refused: it never reaches the 0x0 Find box, and
    the next keys still type in the filter. RED on 111d025159: Ctrl+F puts
    focus in the invisible box and the keys land there."""
    _app, host = _host()
    async with host.run_test(size=(80, 24)) as pilot:
        screen = _active_library_screen(host)
        await _wait_loaded(screen, pilot)
        await _open_filter(screen, pilot)
        await _wait_for_condition(
            pilot, lambda: screen._conversations_state.reader_layout.reader_width == 0,
            message=lambda: f"the list never held the stage: {screen._conversations_state.reader_layout}",
        )
        find = screen.query_one("#library-conversation-reader-find", Input)
        await pilot.press("ctrl+f", "x", "y")
        await _wait_for_condition(
            pilot, lambda: _filter(screen).value == "xy",
            message=lambda: f"keys went elsewhere: filter={_filter(screen).value!r} "
            f"find={find.value!r} focused={screen.focused!r}",
        )
        assert find.value == "" and not find.display and screen.focused is not find
        assert screen.check_action("library_media_reader_find", ()) is False


async def test_ctrl_f_is_refused_in_info_mode():
    """Review Minor 3 (guard). In Info mode the Find toggle is hidden and
    Ctrl+F is refused: the key opens nothing and focus stays put. Passes on
    111d025159 on purpose (#4026's predicate reads the mode); dropping the
    mode clause from it turns it RED."""
    _app, host = _host()
    async with host.run_test(size=(120, 36)) as pilot:
        screen = _active_library_screen(host)
        await _wait_loaded(screen, pilot)
        info = screen.query_one("#library-conversation-reader-info", Button)
        await _focus(screen, pilot, info)
        await pilot.press("enter")
        toggle = screen.query_one("#library-conversation-reader-find-toggle", Button)
        await _wait_for_condition(
            pilot,
            lambda: screen._conversations_state.reader_state.mode == "info" and not toggle.display,
            message=lambda: f"Info never showed: {screen._conversations_state.reader_state.mode}",
        )
        assert screen.check_action("library_media_reader_find", ()) is False
        find = screen.query_one("#library-conversation-reader-find", Input)
        await pilot.press("ctrl+f", "tab")
        await _wait_for_condition(
            pilot, lambda: screen.focused is not info,
            message=lambda: f"Tab never moved focus: {screen.focused!r}",
        )
        assert not find.display and screen.focused is not find
        assert screen._conversations_state.reader_state.mode == "info"


# --- Final-review fix round: one close step for every Find close (M1), and
# no "✓ linked" claim outside the current results (M3) -----------------------

_CLOSE_PATHS = (
    "ctrl+f-in-the-box",
    "ctrl+f-in-an-emptied-box",
    "ctrl+f-on-find-next",
    "toggle",
    "toggle-with-an-emptied-box",
    "escape",
)


@pytest.mark.parametrize("path", _CLOSE_PATHS)
async def test_every_find_close_ends_the_search_on_read(path):
    """Final review M1 and the carried focus item: every close path ends the
    search the same way at 120x36 -- the query is empty, the painted status
    carries no Find copy without any later sync, and focus is on Read (never
    on nothing, a hidden control or the toggle). RED on 38a599a314:
    ``ctrl+f-on-find-next`` leaves focus on nothing; both emptied-box paths
    keep the query ("Find: 40 exact matches." still painted); both toggle
    paths leave focus on the toggle. ``ctrl+f-in-the-box`` and ``escape``
    pass there (fix round 1); they are kept so every path is pinned."""
    _app, host = _host()
    async with host.run_test(size=(120, 36)) as pilot:
        screen = _active_library_screen(host)
        await _wait_loaded(screen, pilot)
        find = await _open_find(screen, pilot)
        await _submit_find(screen, pilot, "Saved")
        await _wait_for_condition(
            pilot, lambda: _painted_status(screen).startswith("Find: 40 exact matches."),
            message=lambda: f"painted {_painted_status(screen)!r}",
        )
        read = screen.query_one("#library-conversation-reader-read", Button)
        if path in ("ctrl+f-in-the-box", "escape") or "emptied" in path:
            await _focus(screen, pilot, find)
        if "emptied" in path:
            await pilot.press("end", *["backspace"] * len(find.value))
            await _wait_for_condition(
                pilot, lambda: find.value == "", message=lambda: f"box still {find.value!r}",
            )
            # Emptying the box ends nothing by itself: the search stands.
            assert screen._conversations_state.reader_state.find_query == "Saved"
        if path.startswith("toggle"):
            await _focus(
                screen, pilot, screen.query_one("#library-conversation-reader-find-toggle", Button)
            )
            await pilot.press("enter")
        elif path == "ctrl+f-on-find-next":
            await _focus(screen, pilot, screen.query_one("#library-conversation-find-next", Button))
            await pilot.press("ctrl+f")
        else:
            await pilot.press("escape" if path == "escape" else "ctrl+f")
        await _wait_for_condition(
            pilot,
            lambda: _find_ended(screen)
            and screen.focused is read
            and _painted_status(screen).startswith("Loaded Thesis: chapter 2 structure"),
            message=lambda: f"after {path}: display={find.display} "
            f"query={screen._conversations_state.reader_state.find_query!r} "
            f"focused={screen.focused!r} painted={_painted_status(screen)!r}",
        )


async def test_the_link_receipt_is_withheld_outside_the_current_results():
    """Final review M3: "✓ linked · … can now be used in Console" is not
    painted while the conversation is "Not in current results" (Use as
    source and Undo are fenced there); Undo stays in the row, disabled, and
    the receipt returns when the filter clears. RED on 38a599a314: the
    receipt paints under "Not in current results"."""
    app, host = _host()
    app.open_chat_with_handoff = lambda payload, **kwargs: None
    async with host.run_test(size=(160, 45)) as pilot:
        screen = _active_library_screen(host)
        await _wait_loaded(screen, pilot)
        reader = screen.query_one("#library-conversation-reader")

        def receipt() -> Static:
            return screen.query_one("#library-conversation-link-receipt", Static)

        def undo() -> Button:
            return screen.query_one("#library-conversation-link-undo", Button)

        claim = "✓ linked · Polish 35 ·"
        await _terminal_click(host, pilot, screen.query_one("#library-conversation-use-source", Button))
        await _wait_for_condition(
            pilot, lambda: receipt().display and claim in _painted_region(screen, reader),
            message=lambda: f"no receipt after the link: {_memberships(app, 'chat-00')}",
        )
        await _open_filter(screen, pilot)
        await _submit_filter(screen, pilot, "zzz")
        await _wait_for_condition(
            pilot,
            lambda: _status(screen).startswith("Not in current results")
            and not receipt().display
            and claim not in _painted_region(screen, reader),
            message=lambda: f"status {_status(screen)!r}, receipt display={receipt().display}",
        )
        assert undo().display and undo().disabled, (undo().display, undo().disabled)
        await _submit_filter(screen, pilot, "")
        await _wait_for_condition(
            pilot,
            lambda: not _status(screen).startswith("Not in current results")
            and receipt().display and claim in _painted_region(screen, reader),
            message=lambda: f"the receipt never came back: {_status(screen)!r}",
        )
