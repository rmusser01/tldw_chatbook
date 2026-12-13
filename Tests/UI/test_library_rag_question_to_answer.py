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
from textual.widgets import Button, Collapsible, Input, Static

from Tests.UI.app_factory import _build_test_app
from Tests.UI.test_library_rag_history_keyboard import (
    _assert_landing_shows_mode_toggle_through_run,
    _freeze_landing_clock,
    _point_on,
    _rag_panel,
    _scroll_to,
    _second_click_on_run_is_absorbed,
    _terminal_click,
)
from Tests.UI.test_library_rag_result_focus import _assert_painted
from Tests.UI.test_library_shell import (
    LibraryProductionCSSHarness,
    _active_library_screen,
    _FakePromptScopeService,
    _seed_conversations,
    _two_conversations,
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


class _QuestionMissRetrieval(_CountingRetrieval):
    """Empty for the question asked in Search mode, rows for anything else,
    so the offer can come back after a switch to RAG Answer and back."""

    async def search(self, query, scope, mode, **kwargs):
        self.calls.append({"query": query, "scope": scope, "mode": mode, **kwargs})
        if mode == "search" and query == QUESTION:
            return {"results": []}
        return _rag_result_fixture()


def _host(*, every_source: bool = False, question_misses: bool = False):
    app = _build_test_app()
    _seed_conversations(
        app,
        _two_conversations() if every_source else [],
        notes=[{"id": "note-42", "title": "Incident Review"}],
        media=_two_media_items(),
    )
    if every_source:
        # Every Sources toggle enabled, so whichever one a landing scrolls
        # under the pointer could really flip (fix round 2, re-review N1).
        app.prompt_scope_service = _FakePromptScopeService(count=2)
    service = _QuestionMissRetrieval() if question_misses else _CountingRetrieval()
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
    offer is hit-tested where it is painted, not where Pilot last saw it.

    Final review C1, keyboard arm: the clock is frozen, so the closing Enter
    on Run falls inside the click interval after this pointer landing; it is
    the user's own ask and is never absorbed."""
    _freeze_landing_clock(monkeypatch)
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
        # The pointer landing is stamped (the guard's window is open) ...
        assert getattr(_rag_panel(screen), "pointer_landing", None) is not None
        # ... and the user's own Enter on Run still spends, once.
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


async def _click_ask_and_land(host, screen, pilot, landing):
    """Click "Ask as RAG Answer" as the terminal does and wait for the
    landing; return the click point and the enabled Sources toggle the
    landing put under it (the hazard, asserted rather than assumed)."""
    ask = screen.query_one("#library-rag-ask-as-answer", Button)
    point = (ask.region.x + 2, ask.region.y)
    _terminal_click(host, screen, point)
    await _until(
        pilot,
        lambda: screen._rag_search_state.mode == "rag"
        and getattr(screen.focused, "id", None) == landing,
        f"the click never landed on {landing}",
    )
    await _settle(screen, pilot)
    under, _ = screen.get_widget_at(*point)
    assert under.has_class("library-rag-scope-toggle"), under
    assert not under.disabled, under
    return point, under.id


@pytest.mark.parametrize("provider", ["ready", "none"])
async def test_double_click_on_ask_never_flips_a_source(monkeypatch, provider):
    """Fix rounds 2-3 (re-review N1). At the heights named in the comment
    below, the landing scrolls a Sources toggle under the pointer, so a
    double-click's second click flipped that source. A pointer landing now
    stamps itself; one Sources press within the click interval is absorbed
    and focus goes back to the landing target. Once the stamp is used, a
    single click toggles and a second toggles back. The clock is driven by
    hand."""
    from tldw_chatbook.Library.library_rag_answer_service import (
        LibraryRagProviderGate,
    )
    from tldw_chatbook.UI.Screens import library_screen as library_screen_module

    clock = _freeze_landing_clock(monkeypatch)
    host, service, answers = _host(every_source=True)
    if provider == "none":
        monkeypatch.setattr(
            library_screen_module,
            "library_rag_answer_provider_gate",
            lambda: LibraryRagProviderGate(provider=None),
        )
    landing = (
        "library-rag-run-query" if provider == "ready" else "library-rag-query-input"
    )
    # TASK-34000.34 L-23: Sources now take two rows, so at 100x30 the landing
    # no longer scrolls a toggle under the pointer. These heights put one
    # there again (measured: 100x21-22 with a provider, 100x27-28 without);
    # `_click_ask_and_land` still asserts the hazard rather than assuming it,
    # and every assertion after it is unchanged.
    size = (100, 22) if provider == "ready" else (100, 28)
    async with host.run_test(size=size) as pilot:
        screen, _ = await _search_the_question(host, pilot, focus_ask=False)
        scope_before = set(screen._rag_search_state.scope_deselected)
        counts_before = (len(service.calls), len(answers))
        writes = _record_focus_writes(monkeypatch, screen)
        point, toggle_id = await _click_ask_and_land(host, screen, pilot, landing)
        _terminal_click(host, screen, point)  # the double-click's second click
        await _until(
            pilot, lambda: toggle_id in writes, "the second click never reached it"
        )
        await _settle(screen, pilot)
        assert set(screen._rag_search_state.scope_deselected) == scope_before
        await _until(
            pilot,
            lambda: getattr(screen.focused, "id", None) == landing,
            f"the stray press never handed focus back to {landing}: {writes}",
        )
        assert (len(service.calls), len(answers)) == counts_before  # nothing new
        # The second click's MouseDown focuses the toggle (Textual); the
        # absorbed press writes focus back to the landing target.
        assert [w for w in writes if w] == [
            "library-rag-ask-as-answer",
            landing,
            toggle_id,
            landing,
        ], writes
        # The window stays open: only its expiry or a key closes it (fix
        # round 2).
        assert _rag_panel(screen).pointer_landing is not None

        # Once the interval has passed, a deliberate single click flips the
        # source, and a second flips it back.
        clock[0] += host.CLICK_CHAIN_TIME_THRESHOLD + 1.0
        source = toggle_id.removeprefix("library-rag-scope-toggle-")
        for expected in (scope_before | {source}, scope_before):
            toggle = screen.query_one(f"#{toggle_id}", Button)
            # Button ignores a click while its 0.2 s press flash is on.
            await _until(
                pilot, lambda: not toggle.has_class("-active"), "the flash never ended"
            )
            _assert_painted(screen, toggle)
            _terminal_click(host, screen, (toggle.region.x + 2, toggle.region.y))
            await _until(
                pilot,
                lambda: set(screen._rag_search_state.scope_deselected) == expected,
                f"a single click never set the deselected sources to {expected}",
            )
            await _settle(screen, pilot)
        assert (len(service.calls), len(answers)) == counts_before


async def test_a_click_after_the_landing_interval_toggles(monkeypatch):
    """Fix round 3: the stamp lasts `App.CLICK_CHAIN_TIME_THRESHOLD`. A click
    on the same toggle once the (hand-driven) clock has passed it is a
    deliberate one: it flips the source, writes no focus back, and clears the
    expired stamp."""
    clock = _freeze_landing_clock(monkeypatch)
    host, service, answers = _host(every_source=True)
    # TASK-34000.34 L-23: 100x22, not 100x30 -- see the double-click test.
    async with host.run_test(size=(100, 22)) as pilot:
        screen, _ = await _search_the_question(host, pilot, focus_ask=False)
        scope_before = set(screen._rag_search_state.scope_deselected)
        counts_before = (len(service.calls), len(answers))
        point, toggle_id = await _click_ask_and_land(
            host, screen, pilot, "library-rag-run-query"
        )
        # A pointer landing stamps itself with the clock and its target.
        assert _rag_panel(screen).pointer_landing == (
            1000.0,
            "library-rag-run-query",
        )
        clock[0] += host.CLICK_CHAIN_TIME_THRESHOLD + 0.01
        writes = _record_focus_writes(monkeypatch, screen)
        _terminal_click(host, screen, point)
        source = toggle_id.removeprefix("library-rag-scope-toggle-")
        await _until(
            pilot,
            lambda: set(screen._rag_search_state.scope_deselected)
            == scope_before | {source},
            "a click after the interval never flipped the source",
        )
        await _settle(screen, pilot)
        assert "library-rag-run-query" not in writes, writes
        assert getattr(screen.focused, "id", None) == toggle_id
        assert _rag_panel(screen).pointer_landing is None  # expired: cleared
        assert (len(service.calls), len(answers)) == counts_before


async def test_enter_on_a_source_right_after_a_keyboard_landing_toggles(monkeypatch):
    """Fix round 3: only a POINTER landing stamps itself, and pointer vs
    keyboard is read from the press's own event (a Click or the Enter
    binding), not from timing. After a keyboard "Ask as RAG Answer", Enter on
    a Sources toggle at once (the clock has not moved) still flips it."""
    _freeze_landing_clock(monkeypatch)
    host, service, answers = _host(every_source=True)
    async with host.run_test(size=(100, 30)) as pilot:
        screen, _ = await _search_the_question(host, pilot)  # focuses the offer
        scope_before = set(screen._rag_search_state.scope_deselected)
        counts_before = (len(service.calls), len(answers))
        await pilot.press("enter")  # Ask as RAG Answer, by keyboard
        await _until(
            pilot,
            lambda: screen._rag_search_state.mode == "rag"
            and getattr(screen.focused, "id", None) == "library-rag-run-query",
            "the keyboard Ask never landed on Run",
        )
        await _settle(screen, pilot)
        assert _rag_panel(screen).pointer_landing is None
        for _ in range(8):
            await pilot.press("tab")
            await pilot.pause()
            focused = screen.focused
            if (
                focused is not None
                and focused.has_class("library-rag-scope-toggle")
                and not focused.disabled
            ):
                break
        else:
            raise AssertionError(f"Tab never reached a source: {screen.focused}")
        source = focused.id.removeprefix("library-rag-scope-toggle-")
        await pilot.press("enter")
        await _until(
            pilot,
            lambda: set(screen._rag_search_state.scope_deselected)
            == scope_before | {source},
            "Enter on a source right after a keyboard landing never flipped it",
        )
        await _settle(screen, pilot)
        assert (len(service.calls), len(answers)) == counts_before


async def _run_in_box(screen, pilot, text: str) -> None:
    field = screen.query_one("#library-rag-query-input", Input)
    field.value = text
    await _wait_for_library_rag_query_ready(screen, pilot, text)
    field.focus()
    await pilot.pause()
    await pilot.press("enter")
    await _until(
        pilot,
        lambda: screen._rag_search_state.retrieval_status not in ("searching", ""),
        f"{text!r} never settled",
    )
    await _settle(screen, pilot)


async def _offer_again(screen, pilot) -> None:
    """Back to Search by keyboard and the same question: the offer returns."""
    screen.query_one("#library-rag-mode-toggle", Button).focus()
    await pilot.press("enter")
    await _until(
        pilot, lambda: screen._rag_search_state.mode == "search", "no Search again"
    )
    await _settle(screen, pilot)
    await _run_in_box(screen, pilot, QUESTION)
    screen.query_one("#library-rag-history", Collapsible).collapsed = False
    await _settle(screen, pilot)


@pytest.mark.parametrize("size", [(80, 24), (100, 30), (120, 36)])
async def test_double_click_on_ask_never_presses_run(monkeypatch, size):
    """Final review C1. "Ask as RAG Answer" lands on Run, and the landing
    scroll is deterministic, so at these sizes some scroll offset puts the
    offer exactly where Run lands: a double-click there pressed Run with its
    second click and billed the provider. After a pointer landing, the next
    pointer press on ANY panel button inside the click interval is absorbed.
    One boot: a first Ask learns where Run lands; the offer comes back
    (Search, the same question) and offsets are tried until the hazard is
    real -- Run under the pointer after the landing -- before the second
    click. The clock is driven by hand."""
    clock = _freeze_landing_clock(monkeypatch)
    host, service, answers = _host(question_misses=True)
    async with host.run_test(size=size) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-search").press()
        await _wait_for_selector(screen, pilot, "#library-rag-query-input")
        for text in ("alpha", "beta", "gamma", "delta", "epsilon", QUESTION):
            await _run_in_box(screen, pilot, text)
        screen.query_one("#library-rag-history", Collapsible).collapsed = False
        await _settle(screen, pilot)
        panel = _rag_panel(screen)
        ask = screen.query_one("#library-rag-ask-as-answer", Button)
        ask.scroll_visible(animate=False)
        await _settle(screen, pilot)
        _terminal_click(host, screen, (ask.region.x + 2, ask.region.y))
        await _until(
            pilot,
            lambda: screen._rag_search_state.mode == "rag"
            and getattr(screen.focused, "id", None) == "library-rag-run-query",
            "the first Ask never landed on Run",
        )
        await _settle(screen, pilot)
        landing = screen.query_one("#library-rag-run-query", Button).region
        await _offer_again(screen, pilot)
        writes = _record_focus_writes(monkeypatch, screen)
        hit = None
        tried = []
        offset = 0
        while hit is None and offset <= panel.max_scroll_y and len(tried) < 6:
            await _scroll_to(panel, pilot, offset)
            offer = screen.query_one("#library-rag-ask-as-answer", Button)
            point = _point_on(screen, landing, lambda widget: widget is offer)
            offset += 1
            if point is None:
                continue
            # Any earlier landing's stamp is long expired.
            clock[0] += host.CLICK_CHAIN_TIME_THRESHOLD + 1.0
            counts = (len(service.calls), len(answers))
            mark = len(writes)
            _terminal_click(host, screen, point)  # the first click: Ask, lands
            await _until(
                pilot,
                lambda: screen._rag_search_state.mode == "rag"
                and "library-rag-run-query" in writes[mark:],
                f"the Ask never landed on Run: {writes[mark:]}",
            )
            await _settle(screen, pilot)
            assert (len(service.calls), len(answers)) == counts  # Ask asks nothing
            run = screen.query_one("#library-rag-run-query", Button)
            under, _ = screen.get_widget_at(*point)
            if under is run:
                hit = point
                break
            # The landing is a minimal scroll, so where Run lands depends on
            # where the panel started: aim at where it landed this time.
            tried.append((offset - 1, under.id, run.region))
            landing = run.region
            offset = 0
            await _offer_again(screen, pilot)
        assert hit is not None, f"no offset put Run under the offer at {size}: {tried}"
        await _second_click_on_run_is_absorbed(host, screen, pilot, hit)
        assert (len(service.calls), len(answers)) == counts  # zero retrieval, zero paid
        assert getattr(screen.focused, "id", None) == "library-rag-run-query"
        # This attempt's writes: the offer's MouseDown, the landing, the
        # second click's MouseDown on Run; the guard writes nothing more.
        assert [w for w in writes[mark:] if w] == [
            "library-rag-ask-as-answer",
            "library-rag-run-query",
            "library-rag-run-query",
        ], writes[mark:]
