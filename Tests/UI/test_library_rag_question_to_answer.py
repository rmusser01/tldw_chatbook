"""A question asked in Search mode gets a way to an answer
(TASK-34000.34 L-13, AC#1, AC#2).

Search matches every word as typed, so a plain question found nothing and
was told "Try broader terms." The miss now says why, and "Ask as RAG Answer"
switches mode, keeps the question and lands on Run -- it calls nothing; the
user's own Run is the one paid call. The placeholder names what each mode
does.

Real app, production stylesheet, one boot per test. Fakes stand only at the
two seams: a counting retrieval service (empty for the first, Search run;
one row afterwards) and a recording answer callable. Focus writes are
recorded (lesson TASK-41601).
"""

from __future__ import annotations

import asyncio

import pytest
from textual import events
from textual.pilot import _get_mouse_message_arguments
from textual.widgets import Button, Input, Static

from Tests.UI.app_factory import _build_test_app
from Tests.UI.test_library_rag_history_keyboard import (
    _assert_landing_shows_mode_toggle_through_run,
)
from Tests.UI.test_library_rag_result_focus import _assert_painted
from Tests.UI.test_library_shell import (
    LibraryProductionCSSHarness,
    _active_library_screen,
    _seed_conversations,
    _two_media_items,
    _wait_for_library_rag_query_ready,
    _wait_for_library_shell,
    _wait_for_selector,
)
from Tests.UI.test_product_maturity_gate16_library_search_rag import (
    _rag_result_fixture,
    _ready_library_rag_provider,  # noqa: F401 - shared autouse fixture (openai · gpt-4.1-mini)
)

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]

QUESTION = "How much did retrieval practice improve retention?"
PAID_LINE = "To openai · gpt-4.1-mini: question + evidence"


class _CountingRetrieval:
    """Empty for the first (Search) run, one real row afterwards."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    async def search(self, query, scope, mode, **kwargs):
        self.calls.append({"query": query, "scope": scope, "mode": mode, **kwargs})
        return {"results": []} if len(self.calls) == 1 else _rag_result_fixture()


def _host():
    app = _build_test_app()
    _seed_conversations(
        app,
        [],
        notes=[{"id": "note-42", "title": "Incident Review"}],
        media=_two_media_items(),
    )
    service = _CountingRetrieval()
    app.library_rag_search_service = service
    answers: list[dict] = []

    def answer(**kwargs):
        answers.append(kwargs)
        return "Retrieval practice improved 7-day retention. [S1]"

    app.library_rag_answer_chat = answer
    return LibraryProductionCSSHarness(app), service, answers


async def _settle(screen, pilot) -> None:
    await asyncio.wait_for(screen.workers.wait_for_complete(), timeout=10)
    await pilot.wait_for_scheduled_animations()
    await pilot.pause()


async def _until(pilot, predicate, message: str, *, attempts: int = 200) -> None:
    for _ in range(attempts):
        if predicate():
            await pilot.pause()
            return
        await pilot.pause(0.02)
    raise AssertionError(message)


def _painted(screen) -> str:
    return " ".join(strip.text for strip in screen._compositor.render_strips())


def _record_focus_writes(monkeypatch, screen) -> list[str]:
    writes: list[str] = []
    real_set_focus = screen.set_focus

    def recording_set_focus(widget, *args, **kwargs):
        writes.append(getattr(widget, "id", None) or "")
        return real_set_focus(widget, *args, **kwargs)

    monkeypatch.setattr(screen, "set_focus", recording_set_focus)
    return writes


async def _search_the_question(host, pilot, *, focus_ask: bool = True):
    screen = _active_library_screen(host)
    await _wait_for_library_shell(screen, pilot)
    screen.query_one("#library-row-browse-search").press()
    field = await _wait_for_selector(screen, pilot, "#library-rag-query-input")
    assert screen._rag_search_state.mode == "search"
    placeholder_before = field.placeholder
    field.value = QUESTION
    await _wait_for_library_rag_query_ready(screen, pilot, QUESTION)
    field.focus()
    await pilot.pause()
    # Fix round 1 (review Minor 2): Search mode's Enter chip is unchanged.
    # (The tuple, not the paint: a focused text box paints the footer's
    # typing form.)
    assert ("enter", "run search") in screen._library_footer_shortcuts_for_current_state()
    await pilot.press("enter")
    await _until(
        pilot,
        lambda: screen._rag_search_state.retrieval_status == "empty",
        "the Search run never settled empty",
    )
    await _settle(screen, pilot)
    empty = screen.query_one("#library-rag-empty-state", Static)
    assert "Search matches every word as typed" in str(empty.render())
    ask = screen.query_one("#library-rag-ask-as-answer", Button)
    assert str(ask.label) == "Ask as RAG Answer"
    assert ask in screen.focus_chain  # keyboard-reachable
    if focus_ask:
        ask.focus()
    else:
        # The mouse route: focus stays in the query box, where the Search
        # Enter left it; the click's own MouseDown is what focuses the offer.
        assert screen.focused is field
        ask.scroll_visible(animate=False)
    await _settle(screen, pilot)
    _assert_painted(screen, ask)
    return screen, placeholder_before


@pytest.mark.parametrize("size", [(100, 30), (160, 45)])
async def test_ask_as_rag_answer_switches_mode_keeps_question_and_calls_nothing(
    monkeypatch, size
):
    """AC#1 and AC#2."""
    host, service, answers = _host()
    async with host.run_test(size=size) as pilot:
        screen, placeholder_before = await _search_the_question(host, pilot)
        writes = _record_focus_writes(monkeypatch, screen)
        await pilot.press("enter")
        await _until(
            pilot,
            lambda: screen._rag_search_state.mode == "rag",
            "Ask as RAG Answer never switched to RAG Answer",
        )
        await _settle(screen, pilot)
        # Zero dispatch, read once the press's workers are done and BEFORE
        # the landing is awaited: a run the press started would otherwise
        # surface only as a missed landing (Run busy), not as a call.
        assert answers == []
        assert len(service.calls) == 1
        await _until(
            pilot,
            lambda: getattr(screen.focused, "id", None) == "library-rag-run-query",
            "Ask as RAG Answer never landed on Run in RAG Answer mode",
        )
        await _settle(screen, pilot)
        field = screen.query_one("#library-rag-query-input", Input)
        run = screen.query_one("#library-rag-run-query", Button)
        assert field.value == QUESTION
        assert answers == []
        assert len(service.calls) == 1
        assert not [w for w in writes if w.startswith("library-rag-scope-toggle-")]
        # TASK-34000.34: the one landing write is Run's. The blank write is
        # the panel's own same-id preserve blurring the removed offer
        # (`preserve_same_id_focus_after_recompose`); the mode toggle is
        # never visited.
        assert [w for w in writes if w] == ["library-rag-run-query"], writes
        # Fix round 1 (review Minor 2): Enter on Run asks a paid model, and
        # the footer says so.
        assert (
            "enter",
            "ask gpt-4.1-mini",
        ) in screen._library_footer_shortcuts_for_current_state()
        assert "enter ask gpt-4.1-mini" in _painted(screen)
        _assert_painted(screen, run)
        _assert_painted(screen, field)
        _assert_painted(screen, screen.query_one("#library-rag-query-quiet-line"))
        assert PAID_LINE in _painted(screen)
        # Fix round 1 (review Minor 1): "✓ RAG Answer" stays in view.
        _assert_landing_shows_mode_toggle_through_run(screen)
        # AC#2: the placeholder names what each mode does.
        assert placeholder_before == "Words to find in Library sources"
        assert field.placeholder == "Ask a question about Library sources"
        # Non-vacuity: the user's own Run is what spends.
        await pilot.press("enter")
        await _until(pilot, lambda: len(answers) == 1, "Run never reached the provider")
        await _settle(screen, pilot)
        assert len(service.calls) == 2
        assert service.calls[-1]["mode"] == "rag"
        assert service.calls[-1]["query"] == QUESTION


async def test_ask_as_rag_answer_by_mouse_lands_on_run_and_calls_nothing(monkeypatch):
    """The same zero-dispatch proof for a click: the press and the release are
    posted as the terminal driver sends them (lesson TASK-33003.12), so the
    offer is hit-tested where it is painted, not where Pilot last saw it."""
    host, service, answers = _host()
    async with host.run_test(size=(100, 30)) as pilot:
        screen, _ = await _search_the_question(host, pilot, focus_ask=False)
        ask = screen.query_one("#library-rag-ask-as-answer", Button)
        writes = _record_focus_writes(monkeypatch, screen)
        point = (ask.region.x + 2, ask.region.y)
        arguments = _get_mouse_message_arguments(screen, point, button=1)
        host.post_message(events.MouseDown(**arguments))
        host.post_message(events.MouseUp(**arguments))
        await _until(
            pilot,
            lambda: screen._rag_search_state.mode == "rag",
            "the click never switched to RAG Answer",
        )
        await _settle(screen, pilot)
        # Zero dispatch first, as in the keyboard test above.
        assert answers == []
        assert len(service.calls) == 1
        await _until(
            pilot,
            lambda: getattr(screen.focused, "id", None) == "library-rag-run-query",
            "the click never landed on Run in RAG Answer mode",
        )
        await _settle(screen, pilot)
        field = screen.query_one("#library-rag-query-input", Input)
        run = screen.query_one("#library-rag-run-query", Button)
        assert field.value == QUESTION
        assert answers == []
        assert len(service.calls) == 1
        # The click focuses the offer (MouseDown), the press lands on Run.
        assert [w for w in writes if w] == [
            "library-rag-ask-as-answer",
            "library-rag-run-query",
        ], writes
        assert (
            "enter",
            "ask gpt-4.1-mini",
        ) in screen._library_footer_shortcuts_for_current_state()
        _assert_painted(screen, run)
        _assert_painted(screen, field)
        assert PAID_LINE in _painted(screen)
        _assert_landing_shows_mode_toggle_through_run(screen)
        # Non-vacuity: the user's own Run is what spends.
        await pilot.press("enter")
        await _until(pilot, lambda: len(answers) == 1, "Run never reached the provider")
        await _settle(screen, pilot)
        assert len(service.calls) == 2


async def test_ask_landing_leaves_a_newer_focus_alone(monkeypatch):
    """The landing on Run runs after the panel recomposes. When the user has
    moved focus in between, it writes no focus and scrolls nothing: the newer
    choice wins (the hand-off passes its origin, so Task 2's guard applies)."""
    host, service, answers = _host()
    async with host.run_test(size=(160, 45)) as pilot:
        screen, _ = await _search_the_question(host, pilot)
        controller = screen._rag_search_controller
        real_landing = controller._focus_library_rag_run_or_query
        pending: list[tuple] = []

        def defer(*args, **kwargs):
            pending.append((args, kwargs))

        monkeypatch.setattr(controller, "_focus_library_rag_run_or_query", defer)
        await pilot.press("enter")  # Ask as RAG Answer
        await _until(
            pilot,
            lambda: screen._rag_search_state.mode == "rag" and bool(pending),
            "Ask as RAG Answer never queued its landing",
        )
        await _settle(screen, pilot)
        assert len(pending) == 1
        await pilot.press("slash")  # the user moves on, to the rail search
        target = screen.query_one("#library-search-input", Input)
        await _until(pilot, lambda: screen.focused is target, "/ never moved focus")
        panel = screen.query_one("#library-search-rag-panel")
        offset = panel.scroll_offset
        writes = _record_focus_writes(monkeypatch, screen)
        for args, kwargs in pending:
            real_landing(*args, **kwargs)
        await pilot.wait_for_scheduled_animations()
        await pilot.pause()
        assert writes == [], writes
        assert screen.focused is target and panel.scroll_offset == offset
        assert (len(service.calls), len(answers)) == (1, 0)
        # Non-vacuity: the user's own Run is what spends.
        screen.query_one("#library-rag-run-query", Button).focus()
        await pilot.pause()
        await pilot.press("enter")
        await _until(pilot, lambda: len(answers) == 1, "Run never reached the provider")
        await _settle(screen, pilot)
        assert len(service.calls) == 2


async def test_ask_as_rag_answer_without_a_provider_lands_on_the_query_and_says_why(
    monkeypatch,
):
    """Review Focus 2: RAG Answer has no ready provider, so Run is disabled
    and cannot take focus; the query box does, the blocked reason shows, and
    nothing is called."""
    from tldw_chatbook.Library.library_rag_answer_service import (
        LibraryRagProviderGate,
    )
    from tldw_chatbook.Library.library_rag_state import (
        LIBRARY_RAG_NO_PROVIDER_BLOCKED_REASON,
    )
    from tldw_chatbook.UI.Screens import library_screen as library_screen_module

    host, service, answers = _host()
    monkeypatch.setattr(
        library_screen_module,
        "library_rag_answer_provider_gate",
        lambda: LibraryRagProviderGate(provider=None),
    )
    async with host.run_test(size=(160, 45)) as pilot:
        screen, _ = await _search_the_question(host, pilot)
        # Fix round 1 (review Minor 3): the offer promises no send it
        # cannot make.
        assert screen.query_one("#library-rag-ask-as-answer", Button).tooltip == (
            "Switches to RAG Answer and keeps your question. "
            "RAG Answer needs a provider first."
        )
        # Fix round 1 (review Minor 5): every focus write, not the end state.
        writes = _record_focus_writes(monkeypatch, screen)
        await pilot.press("enter")
        await _until(
            pilot,
            lambda: screen._rag_search_state.mode == "rag"
            and getattr(screen.focused, "id", None) == "library-rag-query-input",
            "Ask as RAG Answer did not land on the query box",
        )
        await _settle(screen, pilot)
        assert answers == [] and len(service.calls) == 1
        # The blank write is the panel's same-id preserve blurring the
        # removed offer; the landing's one write is the query box's.
        assert [w for w in writes if w] == ["library-rag-query-input"], writes
        assert screen.query_one("#library-rag-run-query", Button).disabled
        callout = screen.query_one("#library-rag-query-blocked-callout", Static)
        _assert_painted(screen, callout)
        assert str(callout.render()) == LIBRARY_RAG_NO_PROVIDER_BLOCKED_REASON
        _assert_landing_shows_mode_toggle_through_run(screen)
        assert ("enter", "ask") in screen._library_footer_shortcuts_for_current_state()
