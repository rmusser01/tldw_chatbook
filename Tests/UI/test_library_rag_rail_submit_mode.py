"""The rail box runs in the canvas's mode or says it ran as Search
(TASK-34000.34 L-13, AC#3).

Owner ruling 2026-12-11: on the Search canvas a rail Enter keeps the mode --
in RAG Answer it asks, like the in-panel Enter, with the billed model named
above Run first. From any other canvas it runs a plain Search and the
Evidence note line says so.

Real app, production stylesheet, one boot per test; a counting retrieval
fake and a recording answer callable stand at the two seams.
"""

from __future__ import annotations

import asyncio

import pytest
from textual.widgets import Button, Input, Static

from Tests.UI.app_factory import _build_test_app
from Tests.UI.test_library_rag_history_keyboard import (
    _record_focus_writes,
    _terminal_click,
)
from Tests.UI.test_library_rag_result_focus import _assert_painted
from Tests.UI.test_library_shell import (
    LibraryProductionCSSHarness,
    _active_library_screen,
    _GatedLibraryRagSearchService,
    _seed_conversations,
    _StaticLibraryRagSearchService,
    _two_media_items,
    _wait_for_library_shell,
    _wait_for_selector,
)
from Tests.UI.test_product_maturity_gate16_library_search_rag import (
    RecordingAnswerChat,
    _rag_result_fixture,
    _ready_library_rag_provider,  # noqa: F401 - shared autouse fixture (openai · gpt-4.1-mini)
    _switch_to_rag_mode,
)

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]

PAID_LINE = "To openai · gpt-4.1-mini: question + evidence"
QUESTION = "Why did the incident happen?"
NEW_QUESTION = f"{QUESTION} now"


def _host():
    app = _build_test_app()
    _seed_conversations(
        app,
        [],
        notes=[{"id": "note-42", "title": "Incident Review"}],
        media=_two_media_items(),
    )
    service = _StaticLibraryRagSearchService(_rag_result_fixture())
    app.library_rag_search_service = service
    answers: list[dict] = []

    def answer(**kwargs):
        answers.append(kwargs)
        return "The incident was caused by an expired credential. [S1]"

    app.library_rag_answer_chat = answer
    return LibraryProductionCSSHarness(app), service, answers


async def _settle(screen, pilot) -> None:
    await asyncio.wait_for(screen.workers.wait_for_complete(), timeout=10)
    await pilot.wait_for_scheduled_animations()
    await pilot.pause()


async def _until(pilot, predicate, message, *, attempts: int = 200) -> None:
    for _ in range(attempts):
        if predicate():
            await pilot.pause()
            return
        await pilot.pause(0.02)
    raise AssertionError(message() if callable(message) else message)


def _painted(screen) -> str:
    return " ".join(strip.text for strip in screen._compositor.render_strips())


def _footer(screen) -> tuple[tuple[str, str], ...]:
    return screen._library_footer_shortcuts_for_current_state()


def _row_text(screen, widget) -> str:
    """The text painted on `widget`'s first row, cropped to its region."""
    strips = list(screen._compositor.render_strips())
    return strips[widget.region.y].crop(widget.region.x, widget.region.right).text


def _is_painted(screen, widget) -> bool:
    geometry = screen._compositor.visible_widgets.get(widget)
    if geometry is None:
        return False
    region, clip = geometry
    return region.intersection(clip) == region


async def _open_search_in_rag(host, pilot):
    screen = _active_library_screen(host)
    await _wait_for_library_shell(screen, pilot)
    screen.query_one("#library-row-browse-search").press()
    await _wait_for_selector(screen, pilot, "#library-rag-query-input")
    await _switch_to_rag_mode(screen, pilot)
    await _settle(screen, pilot)
    return screen


@pytest.mark.parametrize("size", [(100, 30), (160, 45)])
async def test_rail_enter_on_the_search_canvas_keeps_rag_answer_and_names_the_model_first(
    size,
):
    """AC#3 (on-canvas arm) and Review Focus 3 (R5)."""
    host, service, answers = _host()
    async with host.run_test(size=size) as pilot:
        screen = await _open_search_in_rag(host, pilot)

        def quiet() -> str:
            return str(screen.query_one("#library-rag-query-quiet-line", Static).render())

        assert quiet() == "Enter a question or search query."
        rail = screen.query_one("#library-search-input", Input)
        rail.focus()
        await pilot.pause()
        rail.value = QUESTION
        await _until(
            pilot,
            lambda: quiet() == PAID_LINE,
            lambda: f"rail text never reached the line above Run: {quiet()!r}",
            attempts=50,
        )
        assert PAID_LINE in _painted(screen)
        # Typing named the model and spent nothing.
        assert (len(service.calls), len(answers)) == (0, 0)
        # Fix round 1 (review I1b): the rail's Enter asks here, and the
        # footer says so with the model.
        assert screen.focused is rail
        assert ("enter", "ask gpt-4.1-mini") in _footer(screen)
        await pilot.press("enter")
        await _until(pilot, lambda: len(answers) == 1, "the rail Enter never asked")
        await _settle(screen, pilot)
        assert screen._rag_search_state.mode == "rag"
        assert service.calls[-1]["mode"] == "rag"
        assert service.calls[-1]["query"] == QUESTION
        assert not screen.query("#library-rag-coverage-note")
        # Exactly once: one retrieval and one paid call for the one Enter.
        assert (len(service.calls), len(answers)) == (1, 1)


async def _rail_enter_from_media(screen, pilot, text: str) -> None:
    screen.query_one("#library-row-browse-media").press()
    await _until(
        pilot,
        lambda: screen._library_selected_row_id == "browse-media",
        "Media never opened",
    )
    await _settle(screen, pilot)
    rail = screen.query_one("#library-search-input", Input)
    rail.value = text
    rail.focus()
    await pilot.pause()
    # Fix round 1 (review I1b): from here the rail's Enter runs Search.
    assert ("enter", "run search") in _footer(screen)
    await pilot.press("enter")
    await _until(
        pilot,
        lambda: screen._library_selected_row_id == "browse-search"
        and screen._rag_search_state.retrieval_status in {"ready", "empty"},
        "the rail run never settled on the Search canvas",
    )
    await _settle(screen, pilot)


async def test_rail_enter_from_another_canvas_runs_search_and_says_so():
    """AC#3 (off-canvas arm): RAG Answer was remembered, so the forced
    Search says so on the Evidence note line."""
    host, service, answers = _host()
    async with host.run_test(size=(160, 45)) as pilot:
        screen = await _open_search_in_rag(host, pilot)
        await _rail_enter_from_media(screen, pilot, "incident")
        assert screen._rag_search_state.mode == "search"
        assert service.calls[-1]["mode"] == "search"
        assert answers == []
        note = screen.query_one("#library-rag-coverage-note", Static)
        assert "Ran as Search from the rail box" in str(note.render())
        assert "Ran as Search from the rail box" in _painted(screen)
        # The forced Search is one free retrieval and no paid call.
        assert (len(service.calls), len(answers)) == (1, 0)
        # Back on this canvas in Search mode, the rail's Enter runs Search.
        await _rail_focused(screen, pilot)
        assert ("enter", "run search") in _footer(screen)
        # Non-vacuity: back in RAG Answer on this canvas, the same rail
        # Enter asks exactly once, and the note does not follow that run.
        await _switch_to_rag_mode(screen, pilot)
        await _settle(screen, pilot)
        rail = screen.query_one("#library-search-input", Input)
        assert rail.value == "incident"
        rail.focus()
        await pilot.pause()
        assert ("enter", "ask gpt-4.1-mini") in _footer(screen)
        await pilot.press("enter")
        await _until(pilot, lambda: len(answers) == 1, "the rail Enter never asked")
        await _settle(screen, pilot)
        assert (len(service.calls), len(answers)) == (2, 1)
        assert service.calls[-1]["mode"] == "rag"
        assert not screen.query("#library-rag-coverage-note")


async def test_rail_enter_from_another_canvas_in_search_mode_adds_no_note():
    """Guard: nothing was overridden, so there is nothing to disclose."""
    host, service, answers = _host()
    async with host.run_test(size=(160, 45)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _rail_enter_from_media(screen, pilot, "incident")
        assert screen._rag_search_state.mode == "search"
        assert not screen.query("#library-rag-coverage-note")
        assert answers == []
        assert len(service.calls) == 1
        await _rail_focused(screen, pilot)
        assert ("enter", "run search") in _footer(screen)


# --- Spend pins (coordinator, 2026-12-11) ------------------------------------
#
# A rail Enter on the Search canvas in RAG Answer is a paid call. Each pin
# below counts BOTH seams -- retrievals on the search fake and paid calls on
# the answer recorder -- and every zero-call claim ends with the same route
# spending exactly once (the Global Constraints' non-vacuity step).


def _record_notices(monkeypatch, host) -> list[str]:
    notices: list[str] = []
    monkeypatch.setattr(
        host.app_instance,
        "notify",
        lambda message, **_kw: notices.append(str(message)),
    )
    return notices


def _run_button(screen) -> Button:
    # The rail submit re-selects the Search row, which rebuilds the canvas,
    # so every read takes the live widget.
    return screen.query_one("#library-rag-run-query", Button)


def _words(text: str) -> list[str]:
    return text.split()


def _quiet(screen) -> str:
    return str(screen.query_one("#library-rag-query-quiet-line", Static).render())


async def _rail_focused(screen, pilot) -> Input:
    await _until(
        pilot,
        lambda: getattr(screen.focused, "id", None) == "library-search-input",
        lambda: f"focus never returned to the rail box: {screen.focused!r}",
    )
    return screen.query_one("#library-search-input", Input)


async def _refused_enter(pilot, counts, expected, notices, reason) -> None:
    """Press Enter in the rail and prove it dispatched nothing.

    Waits until the handler has acted -- its notice, or any new call -- then
    asserts both seams' counts BEFORE the notice, so a run that slipped
    through fails on the counts themselves.
    """
    before = len(notices)
    await pilot.press("enter")
    await _until(
        pilot,
        lambda: len(notices) > before or counts() != expected,
        lambda: f"the rail Enter never reached its handler: {notices!r}",
    )
    for _ in range(10):
        await pilot.pause(0.02)
    assert counts() == expected
    assert reason in notices[before:], notices


async def test_rail_enter_without_a_ready_provider_asks_nothing_and_says_why(
    monkeypatch,
):
    """RAG Answer with no ready provider: the rail Enter is refused by the
    same run gate as Run, says why, and calls neither seam. Once a provider
    is ready, the same Enter asks exactly once."""
    from tldw_chatbook.Library.library_rag_answer_service import (
        LibraryRagProviderGate,
        library_rag_answer_provider_gate,
    )
    from tldw_chatbook.Library.library_rag_state import (
        LIBRARY_RAG_NO_PROVIDER_BLOCKED_REASON,
    )
    from tldw_chatbook.UI.Screens import library_screen as library_screen_module

    host, service, answers = _host()
    ready = [False]
    monkeypatch.setattr(
        library_screen_module,
        "library_rag_answer_provider_gate",
        lambda: (
            library_rag_answer_provider_gate()
            if ready[0]
            else LibraryRagProviderGate(provider=None)
        ),
    )
    notices = _record_notices(monkeypatch, host)
    async with host.run_test(size=(160, 45)) as pilot:
        screen = await _open_search_in_rag(host, pilot)
        rail = screen.query_one("#library-search-input", Input)
        rail.focus()
        await pilot.pause()
        rail.value = QUESTION
        await _until(
            pilot,
            lambda: screen._rag_search_state.query == QUESTION,
            "the rail text never reached the query",
        )
        # Typing re-gated Run: no provider, so Run is shut and no paid line.
        assert _run_button(screen).disabled
        assert PAID_LINE not in _quiet(screen)

        def counts():
            return (len(service.calls), len(answers))

        await _refused_enter(
            pilot, counts, (0, 0), notices, LIBRARY_RAG_NO_PROVIDER_BLOCKED_REASON
        )
        await _settle(screen, pilot)
        assert counts() == (0, 0)
        assert screen._rag_search_state.mode == "rag"
        assert _run_button(screen).disabled
        callout = screen.query_one("#library-rag-query-blocked-callout", Static)
        assert str(callout.render()) == LIBRARY_RAG_NO_PROVIDER_BLOCKED_REASON
        # Non-vacuity: the provider becomes ready; the same rail Enter asks
        # once.
        ready[0] = True
        rail = await _rail_focused(screen, pilot)
        await pilot.press("enter")
        await _until(pilot, lambda: len(answers) == 1, "the rail Enter never asked")
        await _settle(screen, pilot)
        assert (len(service.calls), len(answers)) == (1, 1)


async def test_rail_typing_mid_search_reopens_run_only_for_a_new_question(
    monkeypatch,
):
    """Re-review: rail typing changed the query with no reset at all, so a
    new question typed there mid-search left Run on "Searching…" for good
    (the old run's outcome is discarded as stale). Rail typing now asks
    `library_rag_query_changes_run`, as the query box does: a whitespace-only
    edit leaves the run in flight, and its Enter dispatches nothing; a real
    edit re-opens Run, and its Enter is one new retrieval."""
    from tldw_chatbook.Library.library_rag_state import LIBRARY_RAG_SEARCHING_LABEL

    host, _static, answers = _host()
    service = _GatedLibraryRagSearchService(_rag_result_fixture())
    host.app_instance.library_rag_search_service = service
    notices = _record_notices(monkeypatch, host)
    async with host.run_test(size=(160, 45)) as pilot:
        screen = await _open_search_in_rag(host, pilot)
        rail = screen.query_one("#library-search-input", Input)
        rail.focus()
        await pilot.pause()
        rail.value = QUESTION
        await _until(pilot, lambda: _quiet(screen) == PAID_LINE, "no paid line")
        try:
            await pilot.press("enter")
            await _until(
                pilot,
                lambda: len(service.calls) == 1
                and str(_run_button(screen).label) == LIBRARY_RAG_SEARCHING_LABEL,
                "the rail Enter never went in flight",
            )
            await _rail_focused(screen, pilot)
            # A whitespace-only edit: the same question, so the same run.
            await pilot.press("end", "space")
            await _until(
                pilot,
                lambda: screen._rag_search_state.query == f"{QUESTION} ",
                lambda: f"the space never reached the query: {screen._rag_search_state.query!r}",
            )
            for _ in range(5):
                await pilot.pause(0.02)
            run = _run_button(screen)
            assert run.disabled and str(run.label) == LIBRARY_RAG_SEARCHING_LABEL
            # Refused: that question is in flight.
            await _refused_enter(
                pilot,
                lambda: (len(service.calls), len(answers)),
                (1, 0),
                notices,
                "Search in progress.",
            )
            # A real edit: a new question, so Run re-opens for it. The
            # refused Enter stored the stripped text, so the rebuilt box may
            # have lost the space: compare words, as Run sends them.
            await _rail_focused(screen, pilot)
            await pilot.press("end", "space", "n", "o", "w")
            await _until(
                pilot,
                lambda: _words(screen._rag_search_state.query) == _words(NEW_QUESTION),
                lambda: f"the edit never reached the query: {screen._rag_search_state.query!r}",
            )
            await _until(
                pilot,
                lambda: not _run_button(screen).disabled,
                lambda: f"a new question left Run on {str(_run_button(screen).label)!r}",
                attempts=50,
            )
            assert str(_run_button(screen).label) != LIBRARY_RAG_SEARCHING_LABEL
            assert _quiet(screen) == PAID_LINE
            assert (len(service.calls), len(answers)) == (1, 0)
        finally:
            service.release_event.set()
        # The old run lands, is stale, and leaves Run open: never stuck.
        await _settle(screen, pilot)
        assert not _run_button(screen).disabled
        assert str(_run_button(screen).label) != LIBRARY_RAG_SEARCHING_LABEL
        assert (len(service.calls), len(answers)) == (1, 0)
        # Non-vacuity: Enter on the new question is one retrieval, one ask.
        await _rail_focused(screen, pilot)
        await pilot.press("enter")
        await _until(pilot, lambda: len(answers) == 1, "the new question never asked")
        await _settle(screen, pilot)
        assert (len(service.calls), len(answers)) == (2, 1)
        assert _words(service.calls[-1]["query"]) == _words(NEW_QUESTION)


async def test_rail_edits_mid_answer_never_bill_twice_and_the_line_fits_80x24(
    monkeypatch,
):
    """At 80x24, the size Task 0 found the line clipped at for a nameless
    model: with the configured model, "To openai · gpt-4.1-mini: question +
    evidence" is painted whole on its one row before the rail Enter spends,
    and Run does not move. With the answer in flight, the same text, a
    whitespace-only edit and the rail's clear button (a mouse route) bill
    nothing; a real edit re-opens Run, and its Enter bills exactly once."""
    from tldw_chatbook.Library.library_rag_state import LIBRARY_RAG_ANSWERING_LABEL

    host, service, _answers = _host()
    chat = RecordingAnswerChat(gated=True)
    host.app_instance.library_rag_answer_chat = chat
    notices = _record_notices(monkeypatch, host)
    async with host.run_test(size=(80, 24)) as pilot:
        screen = await _open_search_in_rag(host, pilot)
        line = screen.query_one("#library-rag-query-quiet-line", Static)
        run_y = _run_button(screen).region.y
        assert _quiet(screen) == "Enter a question or search query."
        rail = screen.query_one("#library-search-input", Input)
        rail.focus()
        await pilot.pause()
        rail.value = QUESTION
        await _until(pilot, lambda: _quiet(screen) == PAID_LINE, "no paid line")
        await pilot.wait_for_scheduled_animations()
        await pilot.pause()
        # The painted frame: the whole line on one row, inside its clip.
        _assert_painted(screen, line)
        assert line.region.height == 1
        strips = list(screen._compositor.render_strips())
        row = strips[line.region.y].crop(line.region.x, line.region.right).text
        assert row.strip() == PAID_LINE, row
        assert _run_button(screen).region.y == run_y
        try:
            await pilot.press("enter")
            await _until(
                pilot,
                lambda: len(chat.calls) == 1
                and screen._rag_search_state.answer_in_flight
                and str(_run_button(screen).label) == LIBRARY_RAG_ANSWERING_LABEL,
                "the rail Enter never went in flight",
            )
            assert len(service.calls) == 1

            def counts():
                return (len(service.calls), len(chat.calls))

            # 1. The same text again: refused, and it says so.
            await _rail_focused(screen, pilot)
            await _refused_enter(
                pilot, counts, (1, 1), notices, "Answer generation in progress."
            )
            # 2. A whitespace-only edit keeps the run in flight.
            await _rail_focused(screen, pilot)
            await pilot.press("end", "space")
            await _until(
                pilot,
                lambda: screen._rag_search_state.query == f"{QUESTION} ",
                lambda: f"the space never reached the query: {screen._rag_search_state.query!r}",
            )
            for _ in range(5):
                await pilot.pause(0.02)
            run = _run_button(screen)
            assert run.disabled and str(run.label) == LIBRARY_RAG_ANSWERING_LABEL
            assert screen._rag_search_state.answer_in_flight
            await _refused_enter(
                pilot, counts, (1, 1), notices, "Answer generation in progress."
            )
            # 3. A real edit re-opens Run for the new question; typing spends
            # nothing, and Enter bills exactly once more. The refused Enter
            # stored the stripped text, so the rebuilt box may have lost the
            # space: compare words, as Run sends them.
            await _rail_focused(screen, pilot)
            await pilot.press("end", "space", "n", "o", "w")
            await _until(
                pilot,
                lambda: _words(screen._rag_search_state.query) == _words(NEW_QUESTION),
                lambda: f"the edit never reached the query: {screen._rag_search_state.query!r}",
            )
            await _until(
                pilot,
                lambda: not _run_button(screen).disabled,
                lambda: f"a new question left Run on {str(_run_button(screen).label)!r}",
                attempts=50,
            )
            assert not screen._rag_search_state.answer_in_flight
            assert _quiet(screen) == PAID_LINE
            assert (len(service.calls), len(chat.calls)) == (1, 1)
            await pilot.press("enter")
            await _until(
                pilot,
                lambda: len(chat.calls) == 2
                and str(_run_button(screen).label) == LIBRARY_RAG_ANSWERING_LABEL,
                "the new question never asked",
            )
            assert (len(service.calls), len(chat.calls)) == (2, 2)
            assert _words(service.calls[-1]["query"]) == _words(NEW_QUESTION)
            # 4. The rail's clear button, clicked as the terminal sends it:
            # an empty box shuts Run and spends nothing; Enter on it either.
            await _rail_focused(screen, pilot)
            clear = screen.query_one("#library-search-clear", Button)
            _assert_painted(screen, clear)
            _terminal_click(host, screen, (clear.region.x + 1, clear.region.y))
            await _until(
                pilot,
                lambda: screen._rag_search_state.query == "",
                "the clear button never emptied the query",
            )
            await _until(
                pilot,
                lambda: _quiet(screen) == "Enter a question or search query.",
                lambda: f"the empty box never re-gated Run: {_quiet(screen)!r}",
                attempts=50,
            )
            assert _run_button(screen).disabled
            await _rail_focused(screen, pilot)
            await pilot.press("enter")
            for _ in range(10):
                await pilot.pause(0.02)
            assert (len(service.calls), len(chat.calls)) == (2, 2)
        finally:
            chat.release_event.set()
        await _settle(screen, pilot)
        assert (len(service.calls), len(chat.calls)) == (2, 2)


# --- Fix round 1 (review I1, I2, Minor 3) ------------------------------------


@pytest.mark.parametrize("size", [(80, 24), (100, 30)])
async def test_a_follow_up_rail_question_shows_the_destination_before_it_spends(
    monkeypatch, size
):
    """Review I1. After an answer, the Evidence reveal takes the line above
    Run off screen at these sizes, and focus is back in the rail, outside the
    panel. The first real edit of a follow-up that will ask scrolls the panel
    once, without moving focus, so "To openai · gpt-4.1-mini: question +
    evidence" and Run are painted when the rail Enter spends again. Once per
    edit session: a reader who scrolls away while typing is not pulled back,
    and the next spend starts a new session."""
    host, service, answers = _host()
    async with host.run_test(size=size) as pilot:
        screen = await _open_search_in_rag(host, pilot)

        def line() -> Static:
            return screen.query_one("#library-rag-query-quiet-line", Static)

        panel = screen.query_one("#library-search-rag-panel")
        rail = screen.query_one("#library-search-input", Input)
        rail.focus()
        await pilot.pause()
        offset = panel.scroll_offset
        rail.value = QUESTION[:-1]
        await _until(pilot, lambda: _quiet(screen) == PAID_LINE, "no paid line")
        await pilot.wait_for_scheduled_animations()
        await pilot.pause()
        # The session's first edit that would ask finds the line painted, so
        # nothing scrolls...
        assert _is_painted(screen, line())
        assert panel.scroll_offset == offset
        # ...and that edit decided the session (re-review N1): a reader who
        # scrolls away and types again is not pulled back.
        panel.scroll_end(animate=False, immediate=True)
        await pilot.wait_for_scheduled_animations()
        await pilot.pause()
        assert not _is_painted(screen, line()), (line().region, panel.scroll_offset)
        away = panel.scroll_offset
        await pilot.press("end", "question_mark")
        await _until(
            pilot,
            lambda: screen._rag_search_state.query == QUESTION,
            lambda: f"the edit never reached the query: {screen._rag_search_state.query!r}",
        )
        for _ in range(5):
            await pilot.pause(0.02)
        assert panel.scroll_offset == away
        # Final review I1 (two-step): the line is off screen at this Enter,
        # so it asks nothing -- it shows the line and asks for a second Enter.
        await pilot.press("enter")
        await _until(
            pilot,
            lambda: _prompt_shown(screen) and _is_painted(screen, line()),
            "the off-screen Enter never showed the line",
        )
        assert (len(service.calls), len(answers)) == (0, 0)
        await pilot.press("enter")
        await _until(pilot, lambda: len(answers) == 1, "the first rail Enter never asked")
        await _settle(screen, pilot)
        # Non-vacuity: the answer's Evidence reveal took the line off screen.
        assert not _is_painted(screen, line()), line().region
        rail = await _rail_focused(screen, pilot)
        writes = _record_focus_writes(monkeypatch, screen)
        await pilot.press("end", "space", "n", "o", "w")
        await _until(
            pilot,
            lambda: _words(screen._rag_search_state.query) == _words(NEW_QUESTION),
            lambda: f"the edit never reached the query: {screen._rag_search_state.query!r}",
        )
        await _until(
            pilot,
            lambda: not _run_button(screen).disabled and _quiet(screen) == PAID_LINE,
            "the follow-up never re-armed Run",
        )
        await pilot.wait_for_scheduled_animations()
        await pilot.pause()
        # The moment of the second spend: the destination is painted, with
        # Run, and focus never moved.
        _assert_painted(screen, line())
        _assert_painted(screen, _run_button(screen))
        assert _row_text(screen, line()).strip() == PAID_LINE
        assert screen.focused is rail and writes == [], writes
        assert ("enter", "ask gpt-4.1-mini") in _footer(screen)
        await pilot.press("enter")
        await _until(pilot, lambda: len(answers) == 2, "the follow-up never asked")
        await _settle(screen, pilot)
        assert (len(service.calls), len(answers)) == (2, 2)
        # The spend began a new session: its first real edit reveals again.
        assert not _is_painted(screen, line()), line().region
        await _rail_focused(screen, pilot)
        await pilot.press("end", "question_mark")
        await _until(
            pilot,
            lambda: _is_painted(screen, line()),
            "a new edit session never revealed the line",
        )
        # The reader scrolls away while typing; more edits leave them there.
        panel = screen.query_one("#library-search-rag-panel")
        panel.scroll_end(animate=False, immediate=True)
        await pilot.wait_for_scheduled_animations()
        await pilot.pause()
        offset = panel.scroll_offset
        await pilot.press("exclamation_mark")
        await _until(
            pilot,
            lambda: screen._rag_search_state.query.endswith("!"),
            lambda: f"the edit never reached the query: {screen._rag_search_state.query!r}",
        )
        for _ in range(5):
            await pilot.pause(0.02)
        assert panel.scroll_offset == offset
        assert (len(service.calls), len(answers)) == (2, 2)


async def test_a_second_enter_during_the_forced_search_keeps_its_note(monkeypatch):
    """Review I2. From another canvas, the rail's forced Search is still
    retrieving when the user presses Enter again in the rail, then in the
    query box. Both are refused ("Search in progress.") and spend nothing --
    and a refused start must not erase the forced run's "Ran as Search from
    the rail box" note."""
    from tldw_chatbook.Library.library_rag_state import LIBRARY_RAG_SEARCHING_LABEL

    host, _static, answers = _host()
    service = _GatedLibraryRagSearchService(_rag_result_fixture())
    host.app_instance.library_rag_search_service = service
    notices = _record_notices(monkeypatch, host)

    def counts():
        return (len(service.calls), len(answers))

    async with host.run_test(size=(160, 45)) as pilot:
        screen = await _open_search_in_rag(host, pilot)
        screen.query_one("#library-row-browse-media").press()
        await _until(
            pilot,
            lambda: screen._library_selected_row_id == "browse-media",
            "Media never opened",
        )
        await _settle(screen, pilot)
        rail = screen.query_one("#library-search-input", Input)
        rail.value = "incident"
        rail.focus()
        await pilot.pause()
        try:
            await pilot.press("enter")
            await _until(
                pilot,
                lambda: counts() == (1, 0)
                and screen._library_selected_row_id == "browse-search"
                and str(_run_button(screen).label) == LIBRARY_RAG_SEARCHING_LABEL,
                "the forced Search never went in flight",
            )
            assert service.calls[-1]["mode"] == "search"
            await _rail_focused(screen, pilot)
            await _refused_enter(pilot, counts, (1, 0), notices, "Search in progress.")
            field = screen.query_one("#library-rag-query-input", Input)
            field.focus()
            await pilot.pause()
            await _refused_enter(pilot, counts, (1, 0), notices, "Search in progress.")
        finally:
            service.release_event.set()
        await _until(
            pilot,
            lambda: screen._rag_search_state.retrieval_status in {"ready", "empty"},
            "the forced Search never settled",
        )
        await _settle(screen, pilot)
        assert counts() == (1, 0)
        assert screen._rag_search_state.mode == "search"
        note = screen.query_one("#library-rag-coverage-note", Static)
        assert "Ran as Search from the rail box" in str(note.render())
        _assert_painted(screen, note)


async def test_a_rail_submit_from_another_canvas_mid_run_is_never_stuck(monkeypatch):
    """Review Minor 3. A rail submit from another canvas used to store its
    question without the shared helper, so with a run still in flight it was
    refused, the old run's outcome landed stale, and Run sat on "Searching…".
    The submit now resets the in-flight gate when it changes what Run sends:
    a new question, or the forced Search that replaces a RAG run (whose
    outcome the mode guard would discard). Admitted retrievals are
    serialized under the Library's execution lock, so a superseded one never
    reaches the service: the counts settle only after the release."""
    from tldw_chatbook.Library.library_rag_state import LIBRARY_RAG_SEARCHING_LABEL

    host, _static, answers = _host()
    service = _GatedLibraryRagSearchService(_rag_result_fixture())
    host.app_instance.library_rag_search_service = service
    notices = _record_notices(monkeypatch, host)

    def counts():
        return (len(service.calls), len(answers))

    def where() -> str:
        state = screen._rag_search_state
        return (
            f"{counts()} row={screen._library_selected_row_id} mode={state.mode} "
            f"status={state.retrieval_status!r} query={state.query!r} "
            f"notices={notices!r}"
        )

    async def submit_from_media(text: str) -> None:
        screen.query_one("#library-row-browse-media").press()
        await _until(
            pilot,
            lambda: screen._library_selected_row_id == "browse-media",
            "Media never opened",
        )
        rail = screen.query_one("#library-search-input", Input)
        rail.value = text
        rail.focus()
        await pilot.pause()
        before = len(notices)
        await pilot.press("enter")
        await _until(
            pilot,
            lambda: screen._library_selected_row_id == "browse-search",
            lambda: f"the rail submit never reached Search: {where()}",
        )
        for _ in range(10):
            await pilot.pause(0.02)
        # Admitted, not refused by the older run's gate.
        assert not [n for n in notices[before:] if "in progress" in n], where()

    async with host.run_test(size=(160, 45)) as pilot:
        screen = await _open_search_in_rag(host, pilot)
        rail = screen.query_one("#library-search-input", Input)
        rail.focus()
        await pilot.pause()
        rail.value = "alpha"
        await _until(pilot, lambda: _quiet(screen) == PAID_LINE, "no paid line")
        try:
            await pilot.press("enter")
            await _until(
                pilot,
                lambda: counts() == (1, 0)
                and str(_run_button(screen).label) == LIBRARY_RAG_SEARCHING_LABEL,
                "the RAG retrieval never went in flight",
            )
            assert service.calls[-1]["mode"] == "rag"
            # 1. The same question from Media: the forced Search starts.
            await submit_from_media("alpha")
            assert screen._rag_search_state.mode == "search"
            # 2. A new question from Media, still mid-run: it starts too.
            await submit_from_media("beta")
            assert counts() == (1, 0)  # both wait behind the held retrieval
        finally:
            service.release_event.set()
        await _until(
            pilot,
            lambda: screen._rag_search_state.retrieval_status in {"ready", "empty"},
            lambda: f"Run never settled: {str(_run_button(screen).label)!r}",
        )
        await _settle(screen, pilot)
        assert str(_run_button(screen).label) != LIBRARY_RAG_SEARCHING_LABEL
        assert not _run_button(screen).disabled
        assert screen._rag_search_state.searched_query == "beta"
        # The held RAG retrieval, then only the newest admitted Search: the
        # superseded "alpha" Search never reached the service, and nothing
        # was asked of the provider.
        assert counts() == (2, 0), where()
        assert (service.calls[-1]["query"], service.calls[-1]["mode"]) == (
            "beta",
            "search",
        )


# --- Final review I1: a rail ask spends only with its destination painted ----

RAIL_PROMPT = "Press Enter again to ask gpt-4.1-mini"


def _rail_prompt(screen) -> Static:
    return screen.query_one("#library-rag-rail-ask-prompt", Static)


def _prompt_shown(screen) -> bool:
    try:
        prompt = _rail_prompt(screen)
    except Exception:
        return False
    return bool(prompt.display) and str(prompt.render()) == RAIL_PROMPT


@pytest.mark.parametrize("size", [(80, 24), (100, 30)])
async def test_a_rail_re_ask_with_the_line_off_screen_shows_it_before_it_spends(
    monkeypatch, size
):
    """Final review I1 (coordinator ruling, two-step). A rail Enter that would
    ask spends only while "To openai · gpt-4.1-mini: question + evidence" is
    painted. With the line already painted one Enter asks at once. After an
    answer, the Evidence reveal takes the line off screen; Enter with the same
    text then asks nothing: it scrolls the line into view (focus stays in the
    rail) and says "Press Enter again to ask gpt-4.1-mini". The next Enter,
    with the line painted, asks exactly once."""
    host, service, answers = _host()
    async with host.run_test(size=size) as pilot:
        screen = await _open_search_in_rag(host, pilot)

        def line() -> Static:
            return screen.query_one("#library-rag-query-quiet-line", Static)

        def counts() -> tuple[int, int]:
            return (len(service.calls), len(answers))

        rail = screen.query_one("#library-search-input", Input)
        rail.focus()
        await pilot.pause()
        rail.value = QUESTION
        await _until(pilot, lambda: _quiet(screen) == PAID_LINE, "no paid line")
        await pilot.wait_for_scheduled_animations()
        await pilot.pause()
        # The line is painted: one Enter, one call.
        assert _is_painted(screen, line())
        await pilot.press("enter")
        await _until(pilot, lambda: len(answers) == 1, "the first rail Enter never asked")
        await _settle(screen, pilot)
        assert counts() == (1, 1)
        assert not _prompt_shown(screen)
        # Non-vacuity: the answer's Evidence reveal took the line off screen.
        assert not _is_painted(screen, line()), line().region
        rail = await _rail_focused(screen, pilot)
        writes = _record_focus_writes(monkeypatch, screen)
        await pilot.press("enter")  # the same question again
        await _until(
            pilot,
            lambda: _prompt_shown(screen) and _is_painted(screen, line()),
            lambda: f"the first Enter never revealed the line: {line().region}",
        )
        for _ in range(10):
            await pilot.pause(0.02)
        assert counts() == (1, 1)  # zero retrieval, zero paid
        _assert_painted(screen, line())
        _assert_painted(screen, _rail_prompt(screen))
        assert _row_text(screen, line()).strip() == PAID_LINE
        # Focus stays in the rail (the submit remounts it, so the only focus
        # write is onto the new rail box).
        await _rail_focused(screen, pilot)
        assert [w for w in writes if w and w != "library-search-input"] == [], writes
        await pilot.press("enter")  # the line is painted: this one asks
        await _until(pilot, lambda: len(answers) == 2, "the second Enter never asked")
        await _settle(screen, pilot)
        assert counts() == (2, 2)
        assert not _prompt_shown(screen)


async def test_the_rail_ask_prompt_clears_on_an_edit_and_on_a_mode_change():
    """Final review I1: the "Press Enter again" prompt belongs to the Enter
    that raised it. An edit clears it; so does a mode change. Nothing is asked
    after the first answer."""
    host, service, answers = _host()
    async with host.run_test(size=(80, 24)) as pilot:
        screen = await _open_search_in_rag(host, pilot)

        def counts() -> tuple[int, int]:
            return (len(service.calls), len(answers))

        async def refused_enter() -> None:
            # The reader scrolls the line away; Enter then asks nothing.
            panel = screen.query_one("#library-search-rag-panel")
            panel.scroll_end(animate=False, immediate=True)
            await pilot.wait_for_scheduled_animations()
            await pilot.pause()
            line = screen.query_one("#library-rag-query-quiet-line", Static)
            assert not _is_painted(screen, line), line.region
            await _rail_focused(screen, pilot)
            await pilot.press("enter")
            await _until(pilot, lambda: _prompt_shown(screen), "no prompt")
            assert counts() == (1, 1)

        rail = screen.query_one("#library-search-input", Input)
        rail.focus()
        await pilot.pause()
        rail.value = QUESTION
        await _until(pilot, lambda: _quiet(screen) == PAID_LINE, "no paid line")
        await pilot.press("enter")  # the line is painted: this one asks
        await _until(pilot, lambda: len(answers) == 1, "the first rail Enter never asked")
        await _settle(screen, pilot)
        await refused_enter()
        await _rail_focused(screen, pilot)
        await pilot.press("end", "space")  # an edit
        await _until(pilot, lambda: not _prompt_shown(screen), "an edit kept the prompt")
        await refused_enter()
        screen.query_one("#library-rag-mode-toggle", Button).focus()
        await pilot.press("enter")  # a mode change
        await _until(
            pilot, lambda: screen._rag_search_state.mode == "search", "no mode change"
        )
        await _settle(screen, pilot)
        assert not _prompt_shown(screen)
        assert counts() == (1, 1)


async def test_the_rail_ask_prompt_follows_a_provider_change_while_it_shows(
    monkeypatch,
):
    """Final hardening (re-review section 3). The "Press Enter again to ask
    <model>" prompt names what the next Enter asks. A provider or model change
    while it shows reaches the panel through the in-place snapshot refresh
    (the one a revisit's snapshot takes), which keeps the prompt row: the
    prompt now names the new model, and clears when no provider is ready.
    Nothing is asked after the first answer. 80x24."""
    from tldw_chatbook.Library.library_rag_answer_service import LibraryRagProviderGate
    from tldw_chatbook.UI.Library_Modules import library_rag_search_controller
    from tldw_chatbook.UI.Screens import library_screen

    host, service, answers = _host()
    async with host.run_test(size=(80, 24)) as pilot:
        screen = await _open_search_in_rag(host, pilot)

        def counts() -> tuple[int, int]:
            return (len(service.calls), len(answers))

        def provider_becomes(gate: LibraryRagProviderGate) -> None:
            for module in (library_screen, library_rag_search_controller):
                monkeypatch.setattr(module, "library_rag_answer_provider_gate", lambda: gate)
            screen._sync_library_rag_scope_toggle_and_run_gate_widgets()

        rail = screen.query_one("#library-search-input", Input)
        rail.focus()
        await pilot.pause()
        rail.value = QUESTION
        await _until(pilot, lambda: _quiet(screen) == PAID_LINE, "no paid line")
        await pilot.press("enter")  # the line is painted: this one asks
        await _until(pilot, lambda: len(answers) == 1, "the first rail Enter never asked")
        await _settle(screen, pilot)
        panel = screen.query_one("#library-search-rag-panel")
        panel.scroll_end(animate=False, immediate=True)
        await pilot.wait_for_scheduled_animations()
        await pilot.pause()
        await _rail_focused(screen, pilot)
        await pilot.press("enter")  # the line is off screen: a prompt, no ask
        await _until(pilot, lambda: _prompt_shown(screen), "no prompt")
        assert counts() == (1, 1)

        provider_becomes(LibraryRagProviderGate(provider="openai", model="gpt-5-mini"))
        await pilot.pause()
        prompt = _rail_prompt(screen)
        assert prompt.display
        assert str(prompt.render()) == "Press Enter again to ask gpt-5-mini"
        assert "gpt-5-mini" in _quiet(screen)  # the line above Run agrees

        provider_becomes(
            LibraryRagProviderGate(provider=None, credential_recovery="Add an API key.")
        )
        await pilot.pause()
        assert not _rail_prompt(screen).display
        assert str(_rail_prompt(screen).render()) == ""
        assert counts() == (1, 1)
