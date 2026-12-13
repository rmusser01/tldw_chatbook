"""Keyboard replay and clearing of producer-created Recent searches."""

import asyncio

import pytest
from textual import events
from textual.pilot import _get_mouse_message_arguments
from textual.widgets import Button, Collapsible, Input

from Tests.UI.app_factory import _build_test_app
from Tests.UI.test_library_rag_result_focus import _assert_painted
from Tests.UI.test_library_shell import (
    LibraryProductionCSSHarness,
    _active_library_screen,
    _seed_conversations,
    _StaticLibraryRagSearchService,
    _two_media_items,
    _wait_for_library_rag_query_ready,
    _wait_for_library_shell,
    _wait_for_selector,
)
from Tests.UI.test_product_maturity_gate16_library_search_rag import (
    RecordingAnswerChat,
    _rag_result_fixture,
    _ready_library_rag_provider,  # noqa: F401 - shared autouse fixture
    _wait_until,
)

# TASK-34000.34 S0: this file boots the real app through `_build_test_app`,
# which reads the selected profile's config. Under the per-test sandbox that
# read raises RecoveryRequired("raw_source_selection_changed") before any
# test body runs, so the light job (each changed file plus its importers,
# run whole) would inherit a red. The shared bootstrap profile is the route
# mounted Library suites take (Tests/UI/test_library_rag_answer_names_model.py);
# the conftest restores that profile's config after every test (TASK-36478).
pytestmark = [pytest.mark.bootstrap_profile]


def _host(theme):
    app = _build_test_app()
    _seed_conversations(
        app,
        [],
        notes=[{"id": "note-42", "title": "Incident"}],
        media=_two_media_items(),
    )
    service = _StaticLibraryRagSearchService(_rag_result_fixture())
    app.library_rag_search_service = service
    answers = []

    def answer(**kwargs):
        answers.append(kwargs)
        return "The incident was caused by an expired credential. [S1]"

    app.library_rag_answer_chat = answer
    host = LibraryProductionCSSHarness(app)
    host.theme = theme
    return host, app, service, answers


async def _settle(screen, pilot):
    await asyncio.wait_for(screen.workers.wait_for_complete(), timeout=10)
    await pilot.wait_for_scheduled_animations()
    await pilot.pause()


async def _submit(screen, pilot, text):
    field = screen.query_one("#library-rag-query-input", Input)
    field.value = text
    await _wait_for_library_rag_query_ready(screen, pilot, text)
    field.focus()
    await pilot.pause()
    await pilot.press("enter")
    await _wait_for_selector(screen, pilot, "#library-rag-result-card-0")
    await _settle(screen, pilot)


async def _tab_to(screen, pilot, predicate):
    stops = []
    for _ in range(30):
        if predicate(screen.focused):
            _assert_painted(screen, screen.focused)
            return screen.focused
        await pilot.press("tab")
        await pilot.wait_for_scheduled_animations()
        await pilot.pause()
        stops.append(getattr(screen.focused, "id", None))
    raise AssertionError(stops)


async def _open_history(screen, pilot):
    title = await _tab_to(
        screen,
        pilot,
        lambda focused: (
            type(focused).__name__ == "CollapsibleTitle"
            and getattr(focused.parent, "id", None) == "library-rag-history"
        ),
    )
    history = screen.query_one("#library-rag-history", Collapsible)
    if history.collapsed:
        await pilot.press("enter")
        await _settle(screen, pilot)
    assert not history.collapsed
    return title


async def _open(screen, pilot):
    await _wait_for_library_shell(screen, pilot)
    screen.query_one("#library-row-browse-search").press()
    await _wait_for_selector(screen, pilot, "#library-rag-query-input")


def _painted(screen) -> str:
    return " ".join(strip.text for strip in screen._compositor.render_strips())


def _record_focus_writes(monkeypatch, screen) -> list[str]:
    """Record every focus write from here on (lesson TASK-41601)."""
    writes: list[str] = []
    real_set_focus = screen.set_focus

    def recording_set_focus(widget, *args, **kwargs):
        writes.append(getattr(widget, "id", None) or "")
        return real_set_focus(widget, *args, **kwargs)

    monkeypatch.setattr(screen, "set_focus", recording_set_focus)
    return writes


def _assert_landing_shows_mode_toggle_through_run(screen) -> None:
    """TASK-34000.34 L-13 fix round 1 (review Minor 1): after a landing on
    Run or the query box, the mode toggle ("✓ RAG Answer") through Run is
    painted where that span fits the panel's viewport. It fits at every size
    these pins use; the first assertion says so, so the pin is never vacuous.
    Shared by the Recent searches fill (Task 2) and "Ask as RAG Answer"
    (Task 3), the two callers of the one landing."""
    panel = screen.query_one("#library-search-rag-panel")
    toggle = screen.query_one("#library-rag-mode-toggle", Button)
    field = screen.query_one("#library-rag-query-input", Input)
    run = screen.query_one("#library-rag-run-query", Button)
    span = run.virtual_region_with_margin.bottom - toggle.virtual_region_with_margin.y
    viewport = panel.scrollable_content_region.height
    assert span <= viewport, (span, viewport)
    for widget in (toggle, field, run):
        _assert_painted(screen, widget)


def _terminal_click(host, screen, point) -> None:
    """Post one press and release as the terminal driver sends them (lesson
    TASK-33003.12): the App hit-tests each and makes the Click."""
    arguments = _get_mouse_message_arguments(screen, point, button=1)
    host.post_message(events.MouseDown(**arguments))
    host.post_message(events.MouseUp(**arguments))


def _freeze_landing_clock(monkeypatch) -> list[float]:
    """Drive the landing clock by hand (TASK-34000.34 L-13 fix round 3):
    ``clock[0]`` is "now" for a pointer landing's stamp and for every message
    Textual stamps -- a release's ``MouseUp.time`` among them, which the
    stray-press guard times its window from (final hardening, N1) -- so no
    test sleeps to cross the interval. Only message stamps are frozen: timers
    and animations read Textual's clock themselves. The guard lives on the
    panel since the final-review round (C1); the controller held it before.
    Both are patched, with ``raising=False``, so a RED run on either build
    reaches its behavioural assertion."""
    from types import SimpleNamespace

    from textual import message as textual_message

    from tldw_chatbook.UI.Library_Modules import library_rag_search_controller
    from tldw_chatbook.Widgets.Library import library_search_rag_panel

    clock = [1000.0]
    for module in (library_rag_search_controller, library_search_rag_panel):
        monkeypatch.setattr(module, "_landing_clock", lambda: clock[0], raising=False)
    monkeypatch.setattr(
        textual_message, "_time", SimpleNamespace(get_time=lambda: clock[0])
    )
    return clock


def _rag_panel(screen):
    """The mounted Search/RAG panel, which owns the stray-press guard."""
    return screen.query_one("#library-search-rag-panel")


PAID_LINE = "To openai · gpt-4.1-mini: question + evidence"


@pytest.mark.asyncio
@pytest.mark.parametrize("theme", ["textual-dark", "textual-light"])
@pytest.mark.parametrize("size", [(170, 48), (80, 24)])
@pytest.mark.parametrize("mode", ["search", "rag"])
async def test_keyboard_replay_uses_current_mode_scope_and_visible_focus(
    monkeypatch, theme, size, mode
):
    host, app, service, answers = _host(theme)
    async with host.run_test(size=size) as pilot:
        screen = _active_library_screen(host)
        await _open(screen, pilot)
        await _submit(screen, pilot, "alpha [/archive]")
        await _submit(screen, pilot, "beta")
        assert screen._rag_search_state.history == ("beta", "alpha [/archive]")
        if mode == "rag":
            screen.query_one("#library-rag-mode-toggle", Button).focus()
            await pilot.press("enter")
            await _settle(screen, pilot)
        screen.query_one("#library-rag-scope-toggle-notes", Button).focus()
        await pilot.press("enter")
        await _settle(screen, pilot)
        scope = screen._library_rag_panel_state().scope.selected_source_types
        assert scope == ("media",)
        await _open_history(screen, pilot)
        row = await _tab_to(
            screen,
            pilot,
            lambda focused: getattr(focused, "id", None) == "library-rag-history-1",
        )
        assert str(row.label) == "alpha [/archive]"
        # Ruling 4: the row says what it is about to do.
        assert row.tooltip == (
            "Fills the query box under the current mode (RAG Answer). "
            "Press Run to ask openai · gpt-4.1-mini."
            if mode == "rag"
            else "Re-runs under the current mode (Search)."
        )
        writes = _record_focus_writes(monkeypatch, screen)
        await pilot.press("enter")
        await _settle(screen, pilot)
        if mode == "rag":
            # TASK-34000.34 L-27 (AC#7) reverses TASK-32716 (Done) here, by
            # the spec's authority (owner ruling 2026-12-11): a RAG Answer
            # replay is a paid call, so the row only fills the query and
            # lands on Run with the billed model on screen. Nothing runs
            # until the user presses Run. Search still re-runs at once (AC#8).
            assert len(service.calls) == 2
            assert len(answers) == 0
            assert screen._rag_search_state.history == ("beta", "alpha [/archive]")
            assert (
                screen.query_one("#library-rag-query-input", Input).value
                == "alpha [/archive]"
            )
            assert (
                screen.query_one("#library-search-input", Input).value
                == "alpha [/archive]"
            )
            run = screen.query_one("#library-rag-run-query", Button)
            # The landing is scheduled after refresh; wait for it, not a pause.
            await _wait_until(
                pilot,
                lambda: screen.focused is run,
                f"the RAG replay never landed on Run: {writes}",
            )
            assert len(service.calls) == 2 and len(answers) == 0
            # Fix round 1 (Minor 1): the fill writes focus once, onto Run --
            # never the mode toggle, None or a Sources toggle on the way.
            assert writes == ["library-rag-run-query"], writes
            _assert_painted(screen, run)
            _assert_painted(screen, screen.query_one("#library-rag-query-quiet-line"))
            assert PAID_LINE in _painted(screen)
            run_mark = len(writes)
            await pilot.press("enter")
            await _settle(screen, pilot)
            # Pre-flight PF3: Run moves focus to the query box BEFORE it
            # disables itself. On dev, focus fell back to the mode toggle,
            # whose next Enter flipped the mode. Never the mode toggle,
            # never None.
            after_run = writes[run_mark:]
            assert "library-rag-mode-toggle" not in after_run, after_run
            assert "" not in after_run, after_run
            assert screen.focused is screen.query_one("#library-rag-query-input", Input)
        assert len(service.calls) == 3
        assert service.calls[-1]["query"] == "alpha [/archive]"
        assert service.calls[-1]["mode"] == mode
        assert tuple(service.calls[-1]["scope"]) == scope
        assert len(answers) == (1 if mode == "rag" else 0)
        assert screen._rag_search_state.history == ("alpha [/archive]", "beta")
        assert (
            screen.query_one("#library-rag-query-input", Input).value
            == "alpha [/archive]"
        )
        assert (
            screen.query_one("#library-search-input", Input).value == "alpha [/archive]"
        )
        panel = screen.query_one("#library-search-rag-panel")
        assert screen.focused is not None and panel in screen.focused.ancestors
        _assert_painted(screen, screen.focused)
        assert app.app_config["library"]["search"]["history"] == [
            "alpha [/archive]",
            "beta",
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize("theme", ["textual-dark", "textual-light"])
@pytest.mark.parametrize("size", [(170, 48), (80, 24)])
@pytest.mark.parametrize("mode", ["search", "rag"])
async def test_keyboard_clear_retains_results_and_visible_history_focus(
    theme, size, mode
):
    host, app, service, answers = _host(theme)
    async with host.run_test(size=size) as pilot:
        screen = _active_library_screen(host)
        await _open(screen, pilot)
        if mode == "rag":
            screen.query_one("#library-rag-mode-toggle", Button).focus()
            await pilot.press("enter")
            await _settle(screen, pilot)
        await _submit(screen, pilot, "alpha")
        results = screen._rag_search_state.results
        answer = screen._rag_search_state.answer
        if mode == "rag":
            assert answer is not None and answer.status == "ready"
        title = await _open_history(screen, pilot)
        await _tab_to(
            screen,
            pilot,
            lambda focused: getattr(focused, "id", None) == "library-rag-history-clear",
        )
        await pilot.press("enter")
        await _settle(screen, pilot)
        assert screen._rag_search_state.history == ()
        assert app.app_config["library"]["search"]["history"] == []
        assert screen._rag_search_state.results is results
        assert screen._rag_search_state.answer is answer
        assert screen.query_one("#library-rag-query-input", Input).value == "alpha"
        assert len(service.calls) == 1
        assert len(answers) == (1 if mode == "rag" else 0)
        assert screen.focused is title
        _assert_painted(screen, title)
        _assert_painted(screen, screen.query_one("#library-rag-history-empty"))


@pytest.mark.asyncio
@pytest.mark.parametrize("outside_panel", [False, True])
async def test_answer_reveal_respects_newer_focus(monkeypatch, outside_panel):
    host, _, service, answers = _host("textual-dark")
    async with host.run_test(size=(170, 48)) as pilot:
        screen = _active_library_screen(host)
        await _open(screen, pilot)
        await _submit(screen, pilot, "alpha")
        screen.query_one("#library-rag-mode-toggle", Button).focus()
        await pilot.press("enter")
        await _settle(screen, pilot)
        await _open_history(screen, pilot)
        await _tab_to(
            screen,
            pilot,
            lambda focused: getattr(focused, "id", None) == "library-rag-history-0",
        )
        panel = screen.query_one("#library-search-rag-panel")
        pending = []
        after_refresh = screen.call_after_refresh

        def defer(callback, *args, **kwargs):
            if getattr(callback, "__name__", "") == "_reveal_focused_control":
                pending.append((callback, args, kwargs))
                return True
            return after_refresh(callback, *args, **kwargs)

        monkeypatch.setattr(screen, "call_after_refresh", defer)
        await pilot.press("enter")  # the history row: fills the query, lands on Run
        await _settle(screen, pilot)
        assert len(answers) == 0 and len(service.calls) == 1
        run = screen.query_one("#library-rag-run-query", Button)
        await _wait_until(
            pilot, lambda: screen.focused is run, "the RAG replay never landed on Run"
        )
        await pilot.press("enter")  # Run: the user's own paid call
        await _settle(screen, pilot)
        assert pending
        # TASK-34000.34 PF3: Run hands focus to the query box, and "/" typed
        # there goes into the query (an Input owns its keys). The user's real
        # route to a newer focus starts with Tab, out of the box onto Run.
        query_box = screen.query_one("#library-rag-query-input", Input)
        assert screen.focused is query_box
        await pilot.press("tab")
        await pilot.wait_for_scheduled_animations()
        await pilot.pause()
        assert screen.focused is run
        if outside_panel:
            await pilot.press("slash")
            target = screen.query_one("#library-search-input", Input)
        else:
            target = query_box
            presses = 0
            for _ in range(20):
                if screen.focused is target:
                    break
                await pilot.press("shift+tab")
                presses += 1
            # Non-vacuous: focus really moved back to the box from Run.
            assert presses >= 1
        await pilot.wait_for_scheduled_animations()
        await pilot.pause()
        # The newer focus is in place before the answer's deferred reveal
        # runs, and "/" never reached the query box.
        assert screen.focused is target, "focus never reached the newer target"
        assert query_box.value == "alpha"
        _assert_painted(screen, target)
        offset = panel.scroll_offset
        for callback, args, kwargs in pending:
            callback(*args, **kwargs)
        await pilot.pause()
        assert screen.focused is target and panel.scroll_offset == offset
        _assert_painted(screen, target)
        assert len(service.calls) == 2 and len(answers) == 1


@pytest.mark.asyncio
async def test_rag_replay_without_a_ready_provider_fills_the_query_and_says_why(
    monkeypatch,
):
    """Review Focus 2 (R1, pre-flight PF5): with no ready provider RAG Answer
    cannot run. A replay fills the query with the entry (the box held a
    different query, so the fill is proven), shows the run gate's own
    reason, lands on the query box -- the same landing as "Ask as RAG
    Answer" -- and calls nothing."""
    from tldw_chatbook.Library.library_rag_answer_service import (
        LibraryRagProviderGate,
    )
    from tldw_chatbook.Library.library_rag_state import (
        LIBRARY_RAG_NO_PROVIDER_BLOCKED_REASON,
    )
    from tldw_chatbook.UI.Screens import library_screen as library_screen_module

    host, app, service, answers = _host("textual-dark")
    notices: list[str] = []
    monkeypatch.setattr(app, "notify", lambda message, **_kw: notices.append(str(message)))
    async with host.run_test(size=(170, 48)) as pilot:
        screen = _active_library_screen(host)
        await _open(screen, pilot)
        await _submit(screen, pilot, "alpha")
        await _submit(screen, pilot, "beta")
        field = screen.query_one("#library-rag-query-input", Input)
        assert field.value == "beta"
        monkeypatch.setattr(
            library_screen_module,
            "library_rag_answer_provider_gate",
            lambda: LibraryRagProviderGate(provider=None),
        )
        screen.query_one("#library-rag-mode-toggle", Button).focus()
        await pilot.press("enter")
        await _settle(screen, pilot)
        await _open_history(screen, pilot)
        row = await _tab_to(
            screen,
            pilot,
            lambda focused: getattr(focused, "id", None) == "library-rag-history-1",
        )
        assert str(row.label) == "alpha"
        assert row.tooltip == (
            "Fills the query box under the current mode (RAG Answer)."
        )
        writes = _record_focus_writes(monkeypatch, screen)
        await pilot.press("enter")
        await _settle(screen, pilot)
        field = screen.query_one("#library-rag-query-input", Input)
        await _wait_until(
            pilot,
            lambda: screen.focused is field,
            "the no-provider replay did not land on the query box",
        )
        assert writes == ["library-rag-query-input"], writes  # fix round 1, Minor 1
        assert len(service.calls) == 2
        assert answers == []
        assert field.value == "alpha"
        assert screen.query_one("#library-search-input", Input).value == "alpha"
        assert LIBRARY_RAG_NO_PROVIDER_BLOCKED_REASON in notices
        assert screen._rag_search_state.history == ("beta", "alpha")
        _assert_painted(screen, field)


async def _expand_history_while_busy(screen, pilot):
    """Open Recent searches by keyboard without `_settle`, which would wait
    on the held answer worker. Landing results fold it shut."""
    await _tab_to(
        screen,
        pilot,
        lambda focused: (
            type(focused).__name__ == "CollapsibleTitle"
            and getattr(focused.parent, "id", None) == "library-rag-history"
        ),
    )
    history = screen.query_one("#library-rag-history", Collapsible)
    if history.collapsed:
        await pilot.press("enter")
    await _wait_until(pilot, lambda: not history.collapsed, "history never expanded")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "asked", ["alpha", "alpha ", "  alpha"], ids=["exact", "trailing", "leading"]
)
@pytest.mark.parametrize("route", ["keyboard", "mouse"])
async def test_selecting_the_question_being_answered_keeps_the_run_in_flight(
    monkeypatch, route, asked
):
    """Fix round 1, I1 (TASK-34000.34 L-27). Run records its query at the top
    of Recent searches, so `history-0` IS the question being answered.
    Selecting it mid-answer changes no text, so -- as typing the same text
    would not (B5) -- it must not reset the in-flight state: Run stays
    "Answering…" and disabled, the "Asking openai…" line stays, focus lands
    on the query box, and the Enter that follows dispatches nothing. On
    c0afae9046 the reset re-enabled Run, so one more Enter billed again.
    Fix round 2: the box may hold the question with extra whitespace
    ("alpha ", "  alpha"); Run sends it collapsed, so it is still the
    question being answered (67d7cd322b compared raw text and reset)."""
    from tldw_chatbook.Library.library_rag_state import LIBRARY_RAG_ANSWERING_LABEL

    host, app, service, _answers = _host("textual-dark")
    chat = RecordingAnswerChat(gated=True)
    chat.release_event.set()  # the first answer runs straight through
    app.library_rag_answer_chat = chat
    notices: list[str] = []
    monkeypatch.setattr(app, "notify", lambda message, **_kw: notices.append(str(message)))
    async with host.run_test(size=(170, 48)) as pilot:
        screen = _active_library_screen(host)
        await _open(screen, pilot)
        screen.query_one("#library-rag-mode-toggle", Button).focus()
        await pilot.press("enter")
        await _settle(screen, pilot)
        await _submit(screen, pilot, "alpha")
        assert len(service.calls) == 1 and len(chat.calls) == 1
        assert screen._rag_search_state.history == ("alpha",)
        field = screen.query_one("#library-rag-query-input", Input)
        run = screen.query_one("#library-rag-run-query", Button)
        field.value = asked
        await _wait_until(
            pilot,
            lambda: screen._rag_search_state.query == asked,
            f"the box never held {asked!r}",
        )
        try:
            chat.release_event.clear()  # hold the next answer in flight
            field.focus()
            await pilot.pause()
            await pilot.press("enter")  # the user's own second ask of "alpha"
            await _wait_until(
                pilot,
                lambda: len(chat.calls) == 2
                and screen._rag_search_state.answer_in_flight
                and str(run.label) == LIBRARY_RAG_ANSWERING_LABEL,
                "the second answer never went in flight",
            )
            await _expand_history_while_busy(screen, pilot)
            row = screen.query_one("#library-rag-history-0", Button)
            assert str(row.label) == "alpha"
            writes = _record_focus_writes(monkeypatch, screen)
            if route == "mouse":
                row.scroll_visible(animate=False)
                await pilot.wait_for_scheduled_animations()
                await pilot.pause()
                _assert_painted(screen, row)
                point = (row.region.x + 2, row.region.y)
                arguments = _get_mouse_message_arguments(screen, point, button=1)
                host.post_message(events.MouseDown(**arguments))
                host.post_message(events.MouseUp(**arguments))
            else:
                await _tab_to(
                    screen,
                    pilot,
                    lambda focused: getattr(focused, "id", None)
                    == "library-rag-history-0",
                )
                writes.clear()
                await pilot.press("enter")
            await _wait_until(
                pilot,
                lambda: screen.focused in (run, field),
                f"the fill never landed: {writes}",
            )
            # The run in flight is untouched: Run still says so and cannot
            # be pressed, and the provider line above the answer stays.
            assert run.disabled and str(run.label) == LIBRARY_RAG_ANSWERING_LABEL
            assert "Answer generation in progress." in notices
            assert screen._rag_search_state.answer_in_flight
            status = screen.query_one("#library-rag-answer-status")
            assert "Asking openai…" in str(status.render())
            assert screen.focused is field
            assert [w for w in writes if w != "library-rag-history-0"] == [
                "library-rag-query-input"
            ], writes
            calls = (len(service.calls), len(chat.calls))
            assert calls == (2, 2)
            await pilot.press("enter")  # Enter in the query box: refused
            for _ in range(10):
                await pilot.pause(0.02)
            assert (len(service.calls), len(chat.calls)) == calls
            assert run.disabled
        finally:
            chat.release_event.set()
        await _settle(screen, pilot)
        assert (len(service.calls), len(chat.calls)) == (2, 2)
        assert screen._rag_search_state.answer is not None
        assert not run.disabled


@pytest.mark.asyncio
async def test_typing_whitespace_mid_answer_keeps_the_run_in_flight(monkeypatch):
    """Fix round 2 (TASK-34000.34 L-27 I1): typing asks the same helper as
    the history fill. A space added to the question being answered leaves
    what Run sends unchanged, so the in-flight run keeps its gate: Run stays
    "Answering…" and the Enter that follows dispatches nothing."""
    from tldw_chatbook.Library.library_rag_state import LIBRARY_RAG_ANSWERING_LABEL

    host, app, service, _answers = _host("textual-dark")
    chat = RecordingAnswerChat(gated=True)
    app.library_rag_answer_chat = chat
    async with host.run_test(size=(170, 48)) as pilot:
        screen = _active_library_screen(host)
        await _open(screen, pilot)
        screen.query_one("#library-rag-mode-toggle", Button).focus()
        await pilot.press("enter")
        await _settle(screen, pilot)
        field = screen.query_one("#library-rag-query-input", Input)
        run = screen.query_one("#library-rag-run-query", Button)
        field.value = "alpha"
        await _wait_for_library_rag_query_ready(screen, pilot, "alpha")
        try:
            field.focus()
            await pilot.pause()
            await pilot.press("enter")
            await _wait_until(
                pilot,
                lambda: len(chat.calls) == 1
                and str(run.label) == LIBRARY_RAG_ANSWERING_LABEL,
                "the answer never went in flight",
            )
            assert screen.focused is field
            await pilot.press("end", "space")
            await _wait_until(
                pilot,
                lambda: screen._rag_search_state.query == "alpha ",
                "the space never reached the query",
            )
            for _ in range(5):
                await pilot.pause(0.02)
            assert run.disabled and str(run.label) == LIBRARY_RAG_ANSWERING_LABEL
            assert screen._rag_search_state.answer_in_flight
            calls = (len(service.calls), len(chat.calls))
            assert calls == (1, 1)
            await pilot.press("enter")  # refused: the same question is in flight
            for _ in range(10):
                await pilot.pause(0.02)
            assert (len(service.calls), len(chat.calls)) == calls
        finally:
            chat.release_event.set()
        await _settle(screen, pilot)
        assert (len(service.calls), len(chat.calls)) == (1, 1)
        assert screen._rag_search_state.answer is not None


@pytest.mark.asyncio
async def test_fill_landing_leaves_a_newer_focus_alone(monkeypatch):
    """Fix round 1, Minor 2. The landing on Run runs after refresh. When the
    user has moved focus in between, it writes no focus and scrolls nothing:
    the newer choice wins."""
    host, _app, service, answers = _host("textual-dark")
    async with host.run_test(size=(170, 48)) as pilot:
        screen = _active_library_screen(host)
        await _open(screen, pilot)
        await _submit(screen, pilot, "alpha")
        await _submit(screen, pilot, "beta")
        screen.query_one("#library-rag-mode-toggle", Button).focus()
        await pilot.press("enter")
        await _settle(screen, pilot)
        await _open_history(screen, pilot)
        await _tab_to(
            screen,
            pilot,
            lambda focused: getattr(focused, "id", None) == "library-rag-history-1",
        )
        pending = []
        after_refresh = screen.call_after_refresh

        def defer(callback, *args, **kwargs):
            if getattr(callback, "__name__", "") == "_focus_library_rag_run_or_query":
                pending.append((callback, args, kwargs))
                return True
            return after_refresh(callback, *args, **kwargs)

        monkeypatch.setattr(screen, "call_after_refresh", defer)
        await pilot.press("enter")  # the history row: fills "alpha"
        await _settle(screen, pilot)
        assert pending
        assert screen.query_one("#library-rag-query-input", Input).value == "alpha"
        await pilot.press("slash")  # the user moves on, to the rail search
        target = screen.query_one("#library-search-input", Input)
        await _wait_until(pilot, lambda: screen.focused is target, "/ never moved focus")
        panel = screen.query_one("#library-search-rag-panel")
        offset = panel.scroll_offset
        writes = _record_focus_writes(monkeypatch, screen)
        for callback, args, kwargs in pending:
            callback(*args, **kwargs)
        await pilot.wait_for_scheduled_animations()
        await pilot.pause()
        assert writes == [], writes
        assert screen.focused is target and panel.scroll_offset == offset
        assert len(service.calls) == 2 and len(answers) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(100, 30), (160, 45)])
async def test_rag_replay_landing_keeps_the_mode_toggle_in_view(monkeypatch, size):
    """TASK-34000.34 L-13 fix round 1 (review Minor 1). The fill lands on
    Run with the mode toggle, the query box and Run all painted: "✓ RAG
    Answer" stays on screen beside the model Run will ask. The landing used
    to put the query box at the panel's top, which scrolled the toggle out
    at both sizes. The footer's Enter chip says Run asks (review Minor 2)."""
    host, _app, service, answers = _host("textual-dark")
    async with host.run_test(size=size) as pilot:
        screen = _active_library_screen(host)
        await _open(screen, pilot)
        await _submit(screen, pilot, "alpha")
        await _submit(screen, pilot, "beta")
        screen.query_one("#library-rag-mode-toggle", Button).focus()
        await pilot.press("enter")
        await _settle(screen, pilot)
        await _open_history(screen, pilot)
        await _tab_to(
            screen,
            pilot,
            lambda focused: getattr(focused, "id", None) == "library-rag-history-1",
        )
        writes = _record_focus_writes(monkeypatch, screen)
        await pilot.press("enter")  # fills "alpha"
        run = screen.query_one("#library-rag-run-query", Button)
        await _wait_until(
            pilot, lambda: screen.focused is run, "the RAG replay never landed on Run"
        )
        await _settle(screen, pilot)
        assert writes == ["library-rag-run-query"], writes
        assert (len(service.calls), len(answers)) == (2, 0)
        _assert_landing_shows_mode_toggle_through_run(screen)
        assert (
            "enter",
            "ask gpt-4.1-mini",
        ) in screen._library_footer_shortcuts_for_current_state()


@pytest.mark.asyncio
async def test_double_click_on_a_history_row_never_flips_a_source(monkeypatch):
    """TASK-34000.34 L-13 fix round 3. A pointer fill lands on Run, and at
    100x30 that scroll puts the Notes toggle under the pointer, so a
    double-click's second click flipped Notes. The landing now stamps itself
    as a pointer landing; one Sources press within the click interval is
    absorbed and focus goes back to Run. The clock is driven by hand."""
    _freeze_landing_clock(monkeypatch)
    host, _app, service, answers = _host("textual-dark")
    async with host.run_test(size=(100, 30)) as pilot:
        screen = _active_library_screen(host)
        await _open(screen, pilot)
        await _submit(screen, pilot, "alpha")
        await _submit(screen, pilot, "beta")
        screen.query_one("#library-rag-mode-toggle", Button).focus()
        await pilot.press("enter")
        await _settle(screen, pilot)
        await _open_history(screen, pilot)
        row = screen.query_one("#library-rag-history-0", Button)
        row.scroll_visible(animate=False)
        await pilot.wait_for_scheduled_animations()
        await pilot.pause()
        _assert_painted(screen, row)
        point = (row.region.x + 2, row.region.y)
        scope_before = set(screen._rag_search_state.scope_deselected)
        counts_before = (len(service.calls), len(answers))
        writes = _record_focus_writes(monkeypatch, screen)
        _terminal_click(host, screen, point)
        run = screen.query_one("#library-rag-run-query", Button)
        await _wait_until(
            pilot, lambda: screen.focused is run, "the pointer fill never landed on Run"
        )
        await _settle(screen, pilot)
        # The hazard is real: the landing put an enabled Sources toggle
        # under the pointer.
        under, _ = screen.get_widget_at(*point)
        assert under.has_class("library-rag-scope-toggle"), under
        assert not under.disabled, under
        toggle_id = under.id
        _terminal_click(host, screen, point)  # the double-click's second click
        await _wait_until(
            pilot, lambda: toggle_id in writes, "the second click never reached it"
        )
        await _settle(screen, pilot)
        assert set(screen._rag_search_state.scope_deselected) == scope_before
        await _wait_until(
            pilot,
            lambda: screen.focused is run,
            f"the stray press never handed focus back to Run: {writes}",
        )
        assert (len(service.calls), len(answers)) == counts_before
        assert [w for w in writes if w] == [
            "library-rag-history-0",
            "library-rag-run-query",
            toggle_id,
            "library-rag-run-query",
        ], writes
        # The window stays open: only its expiry or a key closes it (fix round 2).
        assert _rag_panel(screen).pointer_landing is not None


async def _scroll_to(panel, pilot, offset) -> None:
    panel.scroll_to(y=offset, animate=False, immediate=True)
    await pilot.wait_for_scheduled_animations()
    await pilot.pause()


def _point_on(screen, region, predicate):
    """The first cell of `region` whose widget satisfies `predicate`, or None."""
    for y in range(region.y, region.bottom):
        for x in range(region.x, region.right):
            under, _ = screen.get_widget_at(x, y)
            if under is not None and predicate(under):
                return (x, y)
    return None


async def _second_click_on_run_is_absorbed(host, screen, pilot, point) -> None:
    """Post a stray click on the Run the landing put under `point`, and give
    it a bounded window to ask (final review C1). The caller then asserts
    zero retrieval and zero paid calls, then focus."""
    run = screen.query_one("#library-rag-run-query", Button)
    under, _ = screen.get_widget_at(*point)
    assert under is run and not run.disabled, under  # the hazard is real
    panel = _rag_panel(screen)
    verdict = getattr(panel, "_press_verdict", None)
    _terminal_click(host, screen, point)
    # The stray press reaches the panel's guard, which gives it a verdict ...
    await _wait_until(
        pilot,
        lambda: getattr(panel, "_press_verdict", None) is not verdict,
        "the stray click never reached the panel's guard",
    )
    # ... and, over a bounded window, anything it started would show.
    for _ in range(25):
        await pilot.pause(0.02)
    await _settle(screen, pilot)


async def _aim_a_row_at_runs_landing(host, screen, pilot, clock, size):
    """RAG Answer with six Recent searches open; learn where Run lands after
    a pointer fill, then scroll so a row sits exactly there. Returns the
    point and the row's id; the measuring landing's stamp is expired."""
    await _open(screen, pilot)
    for word in ("alpha", "beta", "gamma", "delta", "epsilon", "zeta"):
        await _submit(screen, pilot, word)
    screen.query_one("#library-rag-mode-toggle", Button).focus()
    await pilot.press("enter")
    await _settle(screen, pilot)
    screen.query_one("#library-rag-history", Collapsible).collapsed = False
    await _settle(screen, pilot)
    panel = _rag_panel(screen)
    run = screen.query_one("#library-rag-run-query", Button)
    # One landing first, to learn where Run sits after one.
    panel.scroll_end(animate=False, immediate=True)
    await pilot.wait_for_scheduled_animations()
    await pilot.pause()
    last = screen.query_one("#library-rag-history-5", Button)
    _terminal_click(host, screen, (last.region.x + 2, last.region.y))
    await _wait_until(
        pilot, lambda: screen.focused is run, "the first landing never happened"
    )
    await _settle(screen, pilot)
    landing = run.region
    hit = None
    for offset in range(int(panel.scroll_offset.y) + 1, panel.max_scroll_y + 1):
        await _scroll_to(panel, pilot, offset)
        hit = _point_on(
            screen, landing, lambda widget: widget.has_class("library-rag-history-row")
        )
        if hit is not None:
            break
    assert hit is not None, f"no scroll offset puts a row where Run lands at {size}"
    # The measuring landing's stamp is long expired.
    clock[0] += host.CLICK_CHAIN_TIME_THRESHOLD + 1.0
    return hit, screen.get_widget_at(*hit)[0].id


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(80, 24), (100, 30), (120, 36)])
async def test_double_click_on_a_history_row_never_presses_run(monkeypatch, size):
    """Final review C1. In RAG Answer a Recent searches row fills the query
    and lands on Run, and the landing scroll is deterministic: at these sizes
    some scroll offset puts a row exactly where Run lands. A double-click
    there pressed Run with its second click and billed the provider. After a
    pointer landing, every pointer press on ANY panel button inside the
    click interval is absorbed. The clock is driven by hand; the offset is
    found by scanning, not hard-coded."""
    clock = _freeze_landing_clock(monkeypatch)
    host, _app, service, answers = _host("textual-dark")
    async with host.run_test(size=size) as pilot:
        screen = _active_library_screen(host)
        hit, row_id = await _aim_a_row_at_runs_landing(host, screen, pilot, clock, size)
        run = screen.query_one("#library-rag-run-query", Button)
        counts = (len(service.calls), len(answers))
        writes = _record_focus_writes(monkeypatch, screen)
        _terminal_click(host, screen, hit)  # the first click: fills, lands on Run
        await _wait_until(
            pilot,
            lambda: "library-rag-run-query" in writes,
            f"the fill never landed on Run: {writes}",
        )
        await _settle(screen, pilot)
        assert (len(service.calls), len(answers)) == counts  # the fill asks nothing
        await _second_click_on_run_is_absorbed(host, screen, pilot, hit)
        assert (len(service.calls), len(answers)) == counts  # zero retrieval, zero paid
        assert screen.focused is run
        # The first click's MouseDown, the landing, the second click's
        # MouseDown on Run; the guard writes nothing more (Run is the target).
        assert [w for w in writes if w] == [
            row_id,
            "library-rag-run-query",
            "library-rag-run-query",
        ], writes


@pytest.mark.asyncio
async def test_a_stalled_loop_still_absorbs_the_stray_click(monkeypatch):
    """Final hardening (re-review N1). The click interval is timed from the
    stray click's own release (``MouseUp.time``), not from when its press is
    handled. Here the loop "stalls" past the interval between the two: the
    clock jumps 0.8 s inside the panel's release handler, after the release
    is recorded and before the press reaches the guard. The press is still
    absorbed. 100x30, a Recent searches row's double-click."""
    from tldw_chatbook.Widgets.Library.library_search_rag_panel import (
        LibrarySearchRagPanel,
    )

    clock = _freeze_landing_clock(monkeypatch)
    stall = [0.0]
    record_release = LibrarySearchRagPanel.on_mouse_up

    def release_then_stall(panel, event):
        record_release(panel, event)
        clock[0] += stall[0]

    monkeypatch.setattr(LibrarySearchRagPanel, "on_mouse_up", release_then_stall)
    host, _app, service, answers = _host("textual-dark")
    async with host.run_test(size=(100, 30)) as pilot:
        screen = _active_library_screen(host)
        hit, row_id = await _aim_a_row_at_runs_landing(
            host, screen, pilot, clock, (100, 30)
        )
        run = screen.query_one("#library-rag-run-query", Button)
        counts = (len(service.calls), len(answers))
        writes = _record_focus_writes(monkeypatch, screen)
        _terminal_click(host, screen, hit)  # the first click: fills, lands on Run
        await _wait_until(
            pilot,
            lambda: "library-rag-run-query" in writes,
            f"the fill never landed on Run: {writes}",
        )
        await _settle(screen, pilot)
        landed_at, _target = _rag_panel(screen).pointer_landing
        stall[0] = host.CLICK_CHAIN_TIME_THRESHOLD + 0.3
        await _second_click_on_run_is_absorbed(host, screen, pilot, hit)
        # The press was handled past the interval; its release was inside it.
        assert clock[0] - landed_at > host.CLICK_CHAIN_TIME_THRESHOLD
        assert (len(service.calls), len(answers)) == counts  # zero retrieval, zero paid
        assert screen.focused is run
        assert [w for w in writes if w] == [
            row_id,
            "library-rag-run-query",
            "library-rag-run-query",
        ], writes


@pytest.mark.asyncio
async def test_triple_click_on_a_history_row_never_presses_run(monkeypatch):
    """Final-review fix round 2 (ruling revised): EVERY pointer press on a
    panel button inside the click interval after a pointer landing is
    absorbed, not only the first, so a triple-click's third click cannot
    press Run either. The window stays open until it expires or a key is
    pressed. 100x30."""
    clock = _freeze_landing_clock(monkeypatch)
    host, _app, service, answers = _host("textual-dark")
    async with host.run_test(size=(100, 30)) as pilot:
        screen = _active_library_screen(host)
        hit, row_id = await _aim_a_row_at_runs_landing(
            host, screen, pilot, clock, (100, 30)
        )
        run = screen.query_one("#library-rag-run-query", Button)
        counts = (len(service.calls), len(answers))
        writes = _record_focus_writes(monkeypatch, screen)
        _terminal_click(host, screen, hit)  # the first click: fills, lands on Run
        await _wait_until(
            pilot,
            lambda: "library-rag-run-query" in writes,
            f"the fill never landed on Run: {writes}",
        )
        await _settle(screen, pilot)
        await _second_click_on_run_is_absorbed(host, screen, pilot, hit)  # second
        await _second_click_on_run_is_absorbed(host, screen, pilot, hit)  # third
        assert (len(service.calls), len(answers)) == counts  # zero retrieval, zero paid
        assert screen.focused is run
        assert [w for w in writes if w] == [
            row_id,
            "library-rag-run-query",
            "library-rag-run-query",
            "library-rag-run-query",
        ], writes
        # The window is still open: only its expiry or a key closes it.
        assert _rag_panel(screen).pointer_landing is not None
        await pilot.press("tab")  # keyboard input
        await _wait_until(
            pilot,
            lambda: _rag_panel(screen).pointer_landing is None,
            "a key never closed the window",
        )
        assert (len(service.calls), len(answers)) == counts
