"""Mode-honest Library Search/RAG copy (TASK-34000.34 L-13, L-27).

Pure builders only: no app, no network. New names are imported inside each
test body so a missing capability fails that node alone.
"""

from __future__ import annotations

import pytest

from tldw_chatbook.Library.library_rag_state import LibraryRagPanelState
from tldw_chatbook.Widgets.Library.library_search_rag_panel import (
    library_rag_history_children,
)

# `Static.renderable` is the project's compatibility shim for the source
# content (`tldw_chatbook/__init__.py:499`): the string as built, escapes and
# all, which is what these builder pins read. Mounted Pilots read
# `str(widget.render())` (the plain painted text) instead.


def _state(**overrides) -> LibraryRagPanelState:
    values = dict(source_counts={"notes": 1}, query="cats", history=("cats", "dogs"))
    values.update(overrides)
    return LibraryRagPanelState.from_values(**values)


def _rows(state: LibraryRagPanelState) -> dict:
    return {child.id: child for child in library_rag_history_children(state)}


# --- L-27: Recent searches in RAG Answer mode -------------------------------


def test_answer_target_names_the_ready_rag_provider_before_the_box_is_filled():
    """The target is named when only an empty box holds Run back (a history
    row fills it), and NOT when something a row cannot fix -- no source in
    scope -- would keep Run disabled after the fill (pre-flight D7)."""
    from tldw_chatbook.Library.library_rag_state import LibraryRagQueryState

    ready = LibraryRagQueryState.from_values(
        mode="rag", query="", provider_name="openai", provider_model="gpt-4.1-mini"
    )
    assert ready.answer_target == "openai · gpt-4.1-mini"
    no_model = LibraryRagQueryState.from_values(
        mode="rag", query="q", provider_name="openai"
    )
    assert no_model.answer_target == "openai · its default model"
    no_scope = LibraryRagQueryState.from_values(
        mode="rag", query="q", has_source_scope=False, provider_name="openai"
    )
    assert no_scope.answer_target == ""
    assert (
        LibraryRagQueryState.from_values(
            mode="search", query="q", provider_name="openai"
        ).answer_target
        == ""
    )
    assert LibraryRagQueryState.from_values(mode="rag", query="q").answer_target == ""


def test_rag_history_rows_say_they_fill_the_query_and_name_the_model():
    rows = _rows(_state(mode="rag", provider_name="openai", provider_model="gpt-4.1-mini"))
    assert str(rows["library-rag-history-hint"].renderable) == (
        "Select an entry to put it back in the query box, then press Run to ask "
        "openai · gpt-4.1-mini."
    )
    for row_id in ("library-rag-history-0", "library-rag-history-1"):
        assert rows[row_id].tooltip == (
            "Fills the query box under the current mode (RAG Answer). "
            "Press Run to ask openai · gpt-4.1-mini."
        )


def test_rag_history_copy_names_the_model_before_the_box_holds_a_query():
    rows = _rows(
        _state(mode="rag", query="", provider_name="openai", provider_model="gpt-4.1-mini")
    )
    assert rows["library-rag-history-0"].tooltip.endswith(
        "Press Run to ask openai · gpt-4.1-mini."
    )


_FILLS = "Fills the query box under the current mode (RAG Answer)."


@pytest.mark.parametrize(
    ("overrides", "hint", "tooltip"),
    [
        (
            dict(mode="search", provider_name="openai", provider_model="gpt-4.1-mini"),
            "Select an entry to run it again.",
            "Re-runs under the current mode (Search).",
        ),
        (
            dict(mode="rag"),
            "Select an entry to put it back in the query box.",
            _FILLS,
        ),
        (
            dict(mode="rag", provider_name="openai", selected_source_types=()),
            "Select an entry to put it back in the query box.",
            _FILLS,
        ),
    ],
    ids=["search", "rag-no-provider", "rag-no-scope"],
)
def test_search_rows_re_run_and_every_rag_row_says_it_fills(overrides, hint, tooltip):
    """Coordinator ruling 4 (TASK-34000.34 AC#7, AC#8): Search re-runs at
    once and says so. In RAG Answer a row only fills -- ready or not -- so
    its copy says it fills and names the mode; it names no model when Run
    cannot ask after the fill (no ready provider, or no source in scope)."""
    rows = _rows(_state(**overrides))
    assert str(rows["library-rag-history-hint"].renderable) == hint
    assert rows["library-rag-history-0"].tooltip == tooltip


@pytest.mark.parametrize("mode", ["rag", "search"])
def test_row_copy_and_row_handler_share_one_fill_predicate(mode):
    """Ruling 4: the copy is derived from the predicate the row handler uses
    to choose fill over run, so the two cannot disagree."""
    from tldw_chatbook.Library.library_rag_state import library_rag_history_row_fills

    assert library_rag_history_row_fills(mode) is (mode == "rag")
    tooltip = _rows(_state(mode=mode))["library-rag-history-0"].tooltip
    assert tooltip.startswith("Fills ") is library_rag_history_row_fills(mode)


def test_history_copy_escapes_a_markup_shaped_model():
    """Review Focus 4: the model is config text; the tooltip escapes it and
    the hint renders it literally."""
    rows = _rows(_state(mode="rag", provider_name="openai", provider_model="[b]x[/b]"))
    assert "openai · \\[b]x\\[/b]." in rows["library-rag-history-0"].tooltip
    assert "openai · [b]x[/b]." in str(rows["library-rag-history-hint"].renderable)


def test_paid_mode_notice_is_unchanged():
    """Guard: the notice now shares the target label; its text must not move."""
    from tldw_chatbook.Library.library_rag_state import library_rag_paid_mode_notice

    assert library_rag_paid_mode_notice("openai", "gpt-4.1-mini") == (
        "To openai · gpt-4.1-mini: question + evidence"
    )
    assert library_rag_paid_mode_notice("openai") == (
        "To openai · its default model: question + evidence"
    )


def test_history_copy_follows_the_gate_the_fill_leaves_behind():
    """Coordinator ruling 3 (TASK-34000.34 L-27): the row copy names the
    model exactly when the fill leaves Run open. A history row replaces the
    box, so an unsafe query in it must not keep the run-again copy; a
    blocker the fill cannot clear (scope, dependencies, index) must not be
    hidden behind the empty-query reason that the gate reports first."""
    from tldw_chatbook.Library.library_rag_state import LibraryRagQueryState

    ready = dict(mode="rag", provider_name="openai", provider_model="gpt-4.1-mini")
    unsafe = "<script>alert('x')</script>"
    state = LibraryRagQueryState.from_values(query=unsafe, **ready)
    assert state.run_action.disabled_reason == "Enter a safe question or search query."
    assert state.answer_target == "openai · gpt-4.1-mini"
    rows = _rows(_state(query=unsafe, **ready))
    assert rows["library-rag-history-0"].tooltip.endswith(
        "Press Run to ask openai · gpt-4.1-mini."
    )
    assert (
        LibraryRagQueryState.from_values(
            query=unsafe, has_source_scope=False, **ready
        ).answer_target
        == ""
    )
    for blocker in (dict(dependencies_ready=False), dict(index_ready=False)):
        masked = LibraryRagQueryState.from_values(query="", **ready, **blocker)
        assert masked.run_action.disabled_reason == "Enter a question or search query."
        assert masked.answer_target == "", blocker


@pytest.mark.parametrize(
    ("current", "new", "changes"),
    [
        ("alpha", "alpha", False),
        ("alpha", "alpha ", False),
        ("alpha", "  alpha", False),
        ("alpha  beta", "alpha beta", False),
        ("", "   ", False),
        ("alpha", "beta", True),
        ("alpha", "", True),
    ],
)
def test_query_text_change_is_judged_by_what_run_would_send(current, new, changes):
    """Fix round 2 (TASK-34000.34 L-27 I1): Run sends the collapsed query, so
    a whitespace-only difference is not a new question. The history fill and
    typing both ask this before resetting an in-flight run."""
    from tldw_chatbook.Library.library_rag_state import library_rag_query_changes_run

    assert library_rag_query_changes_run(current, new) is changes


# --- L-13: a question asked in Search mode ----------------------------------

QUESTION = "How much did retrieval practice improve retention?"


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        (QUESTION, True),
        ("how much did retrieval practice improve retention", True),
        ("What is RAG", True),
        ("Does the index include media", True),
        ("“Why did the import fail”", True),
        ("Is it?", True),
        # Fix round 1 (review Minor 6): contracted openers.
        ("What's the effect of retrieval practice", True),
        ("how’s spacing tied to retention", True),
        ("Who's the author of the incident review", True),
        ("Where's the import log kept", True),
        ("Isn't spacing better than cramming", True),
        ("Doesn't the index include media", True),
        ("can't the importer read EPUB files", True),
        ("Won't the index rebuild itself", True),
        ("it's a keyword list", False),
        ("What's", False),
        ("retrieval practice retention", False),
        ("thesis", False),
        ("how", False),
        ("which notes", False),
        ("", False),
        ("   ", False),
    ],
)
def test_question_heuristic(query, expected):
    from tldw_chatbook.Library.library_rag_state import (
        library_rag_query_looks_like_question,
    )

    assert library_rag_query_looks_like_question(query) is expected


def test_search_mode_question_with_no_matches_explains_word_matching():
    from tldw_chatbook.Library.library_rag_state import (
        LibraryRagScopeState,
        library_rag_empty_state_quiet_copy,
    )

    every_source = LibraryRagScopeState.from_source_counts(notes=1, media=1)
    assert library_rag_empty_state_quiet_copy(QUESTION, every_source, mode="search") == (
        f"No evidence matched '{QUESTION}'.\n"
        "Search matches every word as typed, so a question rarely matches. "
        "Ask it as a RAG Answer instead."
    )
    media_off = LibraryRagScopeState.from_source_counts(
        notes=1, media=1, selected=("notes",)
    )
    assert library_rag_empty_state_quiet_copy(
        QUESTION, media_off, mode="search"
    ).endswith("Ask it as a RAG Answer, or turn on more sources.")


@pytest.mark.parametrize(
    ("query", "mode"),
    [(QUESTION, "rag"), ("unicorn migration guide", "search")],
)
def test_plain_searches_and_rag_misses_keep_their_copy(query, mode):
    """Guard: only a question asked in Search mode changes (gate16 :320-406
    pins the RAG-mode and plain-word copy)."""
    from tldw_chatbook.Library.library_rag_state import (
        LibraryRagScopeState,
        library_rag_empty_state_quiet_copy,
    )

    scope = LibraryRagScopeState.from_source_counts(notes=1, media=1)
    assert library_rag_empty_state_quiet_copy(query, scope, mode=mode).endswith(
        "\nTry broader terms."
    )


def _empty_state(query: str, mode: str) -> LibraryRagPanelState:
    return LibraryRagPanelState.from_values(
        source_counts={"notes": 1, "media": 1},
        query=query,
        mode=mode,
        retrieval_status="empty",
        provider_name="openai",
    )


def test_search_mode_question_offers_ask_as_rag_answer():
    from tldw_chatbook.Widgets.Library.library_search_rag_panel import (
        library_rag_results_body_children,
    )

    children = library_rag_results_body_children(_empty_state(QUESTION, "search"))
    assert [child.id for child in children] == [
        "library-rag-empty-state",
        "library-rag-ask-as-answer",
    ]
    ask = children[1]
    assert str(ask.label) == "Ask as RAG Answer"
    assert ask.tooltip == (
        "Switches to RAG Answer and keeps your question. "
        "Nothing is sent until you press Run."
    )


@pytest.mark.parametrize(
    ("query", "mode"),
    [(QUESTION, "rag"), ("unicorn migration guide", "search")],
)
def test_no_ask_button_outside_a_search_mode_question(query, mode):
    """Guard."""
    from tldw_chatbook.Widgets.Library.library_search_rag_panel import (
        library_rag_results_body_children,
    )

    ids = [c.id for c in library_rag_results_body_children(_empty_state(query, mode))]
    assert ids == ["library-rag-empty-state"]


def test_question_copy_escapes_markup_and_still_offers_the_answer():
    """Review Focus 4: a bracket in the question is escaped in the copy (the
    Static parses markup) and the offer still appears. The query shape is the
    one the history-replay suite already proves safe through the sanitizer."""
    from tldw_chatbook.Widgets.Library.library_search_rag_panel import (
        library_rag_results_body_children,
    )

    children = library_rag_results_body_children(
        _empty_state("Why did [/archive] fail?", "search")
    )
    assert "Why did \\[/archive] fail?" in str(children[0].renderable)
    assert children[-1].id == "library-rag-ask-as-answer"


def test_query_placeholder_describes_each_mode():
    from tldw_chatbook.Widgets.Library.library_search_rag_panel import (
        library_rag_query_placeholder,
    )

    search = library_rag_query_placeholder(_empty_state("x", "search"))
    rag = library_rag_query_placeholder(_empty_state("x", "rag"))
    assert search == "Words to find in Library sources"
    assert rag == "Ask a question about Library sources"


def test_ask_offer_tooltip_does_not_promise_a_send_without_a_provider():
    """Fix round 1 (review Minor 3): with no ready provider, Run cannot ask
    after the switch, so the offer says what is missing instead of "Nothing
    is sent until you press Run"."""
    from tldw_chatbook.Widgets.Library.library_search_rag_panel import (
        library_rag_results_body_children,
    )

    state = LibraryRagPanelState.from_values(
        source_counts={"notes": 1, "media": 1},
        query=QUESTION,
        mode="search",
        retrieval_status="empty",
        provider_name=None,
    )
    ask = library_rag_results_body_children(state)[-1]
    assert ask.id == "library-rag-ask-as-answer"
    assert ask.tooltip == (
        "Switches to RAG Answer and keeps your question. "
        "RAG Answer needs a provider first."
    )


_READY = dict(provider_name="openai", provider_model="gpt-4.1-mini")


@pytest.mark.parametrize(
    ("values", "label"),
    [
        (dict(mode="search", **_READY), "run search"),
        (dict(mode="rag", **_READY), "ask gpt-4.1-mini"),
        (dict(mode="rag", query="", **_READY), "ask gpt-4.1-mini"),
        (dict(mode="rag", provider_name="openai"), "ask"),
        (dict(mode="rag", provider_name=None), "ask"),
        (dict(mode="rag", has_source_scope=False, **_READY), "ask"),
        (
            dict(
                mode="rag",
                provider_name="anthropic",
                provider_model="claude-sonnet-4-5-20250929",
            ),
            "ask",
        ),
        (dict(mode="rag", provider_name="openai", provider_model="[b]x[/b]"), "ask \\[b]x\\[/b]"),
    ],
    ids=[
        "search",
        "rag-ready",
        "rag-empty-box",
        "rag-no-model",
        "rag-no-provider",
        "rag-no-scope",
        "rag-model-over-budget",
        "rag-markup-model",
    ],
)
def test_enter_chip_names_what_enter_does_in_each_mode(values, label):
    """Fix round 1 (review Minor 2): Enter on the query box or Run asks a
    paid model in RAG Answer, so the footer chip says "ask" (naming the
    model when the chip has room), never "run search". The model is named
    under `answer_target`'s rule -- only the query text may hold Run back --
    so typing never makes the chip stale; it is escaped for the footer's
    markup-parsing Static."""
    from tldw_chatbook.Library.library_rag_state import LibraryRagQueryState

    values.setdefault("query", "why")
    assert LibraryRagQueryState.from_values(**values).enter_label == label


# --- L-13: the stray-press guard after a pointer landing --------------------


class _Focusable:
    def __init__(self, widget_id, *, focusable=True):
        self.id = widget_id
        self.focusable = focusable


class _RecordingScreen:
    def __init__(self, focused=None):
        self.focused = focused
        self.writes = []

    def set_focus(self, widget, *, scroll_visible=True):
        self.writes.append(widget.id)


_RUN = "library-rag-run-query"
_QUERY_BOX = "library-rag-query-input"


def _guarded_panel(monkeypatch, *, focused, targets, pressed, pointer=True):
    """A stand-in `LibrarySearchRagPanel` for its stray-press guard: a pointer
    landing on Run stamped at 1000.0, the clock at 1000.1 (inside the 0.5 s
    interval), and the last pointer release -- on `pressed`, at 1000.1 --
    when `pointer`."""
    from types import SimpleNamespace

    from tldw_chatbook.Widgets.Library import library_search_rag_panel as module

    monkeypatch.setattr(module, "_landing_clock", lambda: 1000.1)
    widgets = [_Focusable(widget_id, focusable=ok) for widget_id, ok in targets]
    button = widgets[0] if pressed == "run" else _Focusable(pressed)
    holder = {"pressed": button, "nothing": None}.get(focused, None)
    if focused not in ("pressed", "nothing"):
        holder = _Focusable(focused)
    screen = _RecordingScreen(focused=holder)
    panel = SimpleNamespace(
        _pointer_landing=(1000.0, _RUN),
        _last_pointer_release=(button, 1000.1) if pointer else None,
        _press_verdict=None,
        app=SimpleNamespace(CLICK_CHAIN_TIME_THRESHOLD=0.5),
        screen=screen,
        query=lambda selector: [w for w in widgets if selector == f"#{w.id}"],
    )
    panel._hand_focus_back = lambda target_id, pressed_button: (
        module.LibrarySearchRagPanel._hand_focus_back(panel, target_id, pressed_button)
    )
    return module.LibrarySearchRagPanel, panel, SimpleNamespace(button=button), screen


@pytest.mark.parametrize(
    ("pressed", "focused", "targets", "writes"),
    [
        ("library-rag-scope-toggle-notes", "pressed", ((_RUN, True),), [_RUN]),
        ("library-rag-mode-toggle", "pressed", ((_RUN, True),), [_RUN]),
        ("library-rag-scope-toggle-notes", "nothing", ((_RUN, True),), [_RUN]),
        ("run", "pressed", ((_RUN, True),), []),
        ("library-rag-scope-toggle-notes", "library-search-input", ((_RUN, True),), []),
        ("library-rag-scope-toggle-notes", "pressed", ((_QUERY_BOX, True),), []),
        ("library-rag-scope-toggle-notes", "pressed", ((_RUN, False),), []),
    ],
    ids=[
        "stray-toggle-holds-focus",
        "stray-mode-toggle-holds-focus",
        "nothing-focused",
        "stray-press-on-run-itself",
        "focus-moved-elsewhere",
        "target-gone",
        "target-disabled",
    ],
)
def test_absorbed_press_hands_focus_back_only_when_guarded(
    monkeypatch, pressed, focused, targets, writes
):
    """A pointer press on ANY panel button inside the interval after a
    pointer landing is absorbed (final review C1), and the window stays open
    for the next one (fix round 2). Focus is written back only while the
    stray press's button (or nothing) holds it, only onto a target that is
    still there and focusable, and not at all when that target is the
    pressed button itself (a stray click on Run)."""
    panel_type, panel, event, screen = _guarded_panel(
        monkeypatch, focused=focused, targets=targets, pressed=pressed
    )
    assert panel_type._stray_press_absorbed(panel, event) is True
    assert panel._pointer_landing == (1000.0, _RUN)
    assert screen.writes == writes
    # One verdict per press: asking again for the same press says the same.
    assert panel_type._stray_press_absorbed(panel, event) is True


def test_a_keyboard_press_after_a_pointer_landing_is_never_absorbed(monkeypatch):
    """Final review C1: the guard reads the pointer from the press's own
    release, never from timing. Enter on Run right after a pointer landing is
    the user's own ask: not absorbed, and -- keyboard input -- it closes the
    window (fix round 2)."""
    panel_type, panel, event, screen = _guarded_panel(
        monkeypatch, focused="pressed", targets=((_RUN, True),), pressed="run",
        pointer=False,
    )
    assert panel_type._stray_press_absorbed(panel, event) is False
    assert panel._pointer_landing is None
    assert screen.writes == []


def test_every_pointer_press_inside_the_window_is_absorbed(monkeypatch):
    """Final-review fix round 2 (ruling revised): not only the first. A
    triple-click's second and third clicks are both absorbed; the window
    stays open until it expires, and then the next press goes through and
    closes it."""
    from types import SimpleNamespace

    from tldw_chatbook.Widgets.Library import library_search_rag_panel as module

    panel_type, panel, event, screen = _guarded_panel(
        monkeypatch, focused="pressed", targets=((_RUN, True),), pressed="run"
    )
    assert panel_type._stray_press_absorbed(panel, event) is True
    third = SimpleNamespace(button=event.button)
    panel._last_pointer_release = (event.button, 1000.2)
    assert panel_type._stray_press_absorbed(panel, third) is True
    assert panel._pointer_landing == (1000.0, _RUN)
    # Past the interval: the next pointer press is a deliberate one.
    monkeypatch.setattr(module, "_landing_clock", lambda: 1000.6)
    late = SimpleNamespace(button=event.button)
    panel._last_pointer_release = (event.button, 1000.6)
    assert panel_type._stray_press_absorbed(panel, late) is False
    assert panel._pointer_landing is None


def test_a_stalled_loop_still_absorbs_the_stray_press(monkeypatch):
    """Final re-review N1: the window is timed from the click's own release
    (`MouseUp.time`), not from when its press is handled. Here the loop
    stalls 0.8 s between the release (1000.1, inside the window) and the
    handling (clock 1000.9): the stray press is still absorbed."""
    from tldw_chatbook.Widgets.Library import library_search_rag_panel as module

    panel_type, panel, event, screen = _guarded_panel(
        monkeypatch, focused="pressed", targets=((_RUN, True),), pressed="run"
    )
    monkeypatch.setattr(module, "_landing_clock", lambda: 1000.9)
    assert panel_type._stray_press_absorbed(panel, event) is True
    assert panel._pointer_landing == (1000.0, _RUN)


def test_the_landing_clock_is_the_clock_textual_stamps_events_with():
    """Final re-review N1: a landing's stamp and a release's `event.time`
    compare directly only on one clock. Textual stamps events with
    `textual._time.get_time` (perf_counter on Windows, monotonic elsewhere);
    the panel mirrors that rule with public `time` functions, and this pins
    the two together so a Textual change fails here, not silently."""
    from textual import _time

    from tldw_chatbook.Widgets.Library import library_search_rag_panel as module

    assert module._landing_clock is _time.get_time


def test_answer_target_follows_every_run_gate_blocker(monkeypatch):
    """Final review Minor 1: the answer target -- and the Enter chip that
    names its model -- derives from the run gate itself, run with a safe,
    non-empty query, so a blocker added to the gate later (here a stand-in
    policy block) closes it too, instead of "press Run to ask <target>"
    beside a Run that stays disabled."""
    from tldw_chatbook.Library import library_rag_state as state_module
    from tldw_chatbook.Library.library_rag_state import LibraryRagQueryState

    real_gate = getattr(state_module, "_library_rag_run_gate", None)

    def gate_with_a_policy_block(**kwargs):
        if kwargs.get("has_query") and not kwargs.get("unsafe_query"):
            return ("Policy blocks Library RAG.", "policy", "", "")
        return real_gate(**kwargs)

    monkeypatch.setattr(
        state_module, "_library_rag_run_gate", gate_with_a_policy_block, raising=False
    )
    ready = dict(mode="rag", provider_name="openai", provider_model="gpt-4.1-mini")
    empty_box = LibraryRagQueryState.from_values(query="", **ready)
    assert empty_box.answer_target == ""
    assert empty_box.enter_label == "ask"
    # Non-vacuity: the stand-in blocker is what holds Run back.
    asked = LibraryRagQueryState.from_values(query="why", **ready)
    assert asked.run_action.disabled_reason == "Policy blocks Library RAG."


def test_enter_clears_a_click_the_press_flash_swallowed(monkeypatch):
    """Re-review 2 of round 3: a Click during Button's 0.2 s `-active` flash
    sets the pointer flag but presses nothing. The next Enter
    (`action_press`) clears it, so that press reads as a keyboard one and
    its landing stamps nothing."""
    from textual.widgets import Button

    from tldw_chatbook.Widgets.Library.library_search_rag_panel import (
        LibraryRagLandingButton,
    )

    presses = []
    monkeypatch.setattr(Button, "press", lambda self: presses.append(self) or self)
    button = LibraryRagLandingButton("Ask as RAG Answer")
    button.on_click(None)  # the swallowed Click: no press follows
    assert button.pressed_by_pointer is True
    button.action_press()  # the user's next Enter
    assert presses == [button]
    assert button.take_pointer_press() is False
    # Non-vacuity: a Click that does press reads True, and only once.
    button.on_click(None)
    assert button.take_pointer_press() is True
    assert button.take_pointer_press() is False


# --- L-13: the rail box's route note -----------------------------------------


def test_rail_route_note_renders_as_one_sentence_at_zero_rows():
    from tldw_chatbook.Library.library_rag_state import (
        LIBRARY_RAG_RAIL_RAN_AS_SEARCH_NOTE,
        LIBRARY_RAG_ROUTE_NOTES_KEY,
        library_rag_coverage_note,
    )

    note = library_rag_coverage_note(
        {LIBRARY_RAG_ROUTE_NOTES_KEY: [LIBRARY_RAG_RAIL_RAN_AS_SEARCH_NOTE]}, ()
    )
    assert note == (
        "Ran as Search from the rail box; switch to RAG Answer to ask it as "
        "a question."
    )


def test_an_aborted_rail_submit_keeps_the_remembered_rag_answer():
    """Review Minor 4 (TASK-34000.34 L-13 fix round 1). A rail submit from
    another canvas composes the Search canvas in Search mode, but a dirty
    note in an unresolved save conflict vetoes the row switch. Nothing ran,
    so nothing was overridden: the remembered RAG Answer comes back, and no
    "ran as Search" note is armed. Driven with no app at all."""
    import asyncio

    from tldw_chatbook.Library.library_shell_state import LIBRARY_ROW_BROWSE_SEARCH
    from tldw_chatbook.UI.Library_Modules.library_rag_search_controller import (
        LibraryRagSearchController,
    )
    from tldw_chatbook.UI.Library_Modules.library_rag_search_state import (
        LibraryRagSearchState,
    )

    state = LibraryRagSearchState(mode="rag")
    selects: list[tuple[str, str]] = []

    async def vetoed_select(row_id: str) -> None:
        # The veto leaves the selected row where it was.
        selects.append((row_id, state.mode))

    controller = object.__new__(LibraryRagSearchController)
    controller._rag_search_state_accessor = lambda: state
    controller._library_selected_row_id_accessor = lambda: "browse-notes"
    controller._safe_text_fn = lambda value, max_length=500: str(value).strip()
    controller._select_library_rail_row_fn = vetoed_select

    class _Submitted:
        value = "incident"

        def stop(self) -> None:
            pass

    asyncio.run(controller.handle_library_search_submitted(_Submitted()))
    # Non-vacuity: the switch was asked for with the canvas in Search mode.
    assert selects == [(LIBRARY_ROW_BROWSE_SEARCH, "search")]
    assert state.mode == "rag"
    assert state.rail_forced_search is False
