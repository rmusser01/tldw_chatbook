"""TASK-34000.35: Library Conversations act on the listed item (L-09) and
give the transcript room (L-31).

The real LibraryScreen under the production stylesheet on the shared
bootstrap profile, seeded the way the Library Pilots seed it, with the real
workspace registry (an active workspace the conversations are not in, so
"Use as source" carries its link-on-use reason).
"""

from __future__ import annotations

import pytest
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

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]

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
