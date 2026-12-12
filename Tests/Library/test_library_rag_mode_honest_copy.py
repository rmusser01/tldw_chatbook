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


# --- L-13 fix round 2: a double-click's second click never flips a source --


class _ClickState:
    """The App's click-chain state, as Textual 8 keeps it."""

    CLICK_CHAIN_TIME_THRESHOLD = 0.5

    def __init__(self, chain, offset, clicked_at):
        self._chained_clicks = chain
        self._click_chain_last_offset = offset
        self._click_chain_last_time = clicked_at


class _Toggle:
    def __init__(self):
        from textual.geometry import Region

        self.region = Region(10, 5, 12, 1)


@pytest.mark.parametrize(
    ("chain", "offset", "pressed_after", "chained"),
    [
        (1, (12, 5), 0.01, False),
        (2, (12, 5), 0.01, True),
        (3, (12, 5), 0.01, True),
        (2, (40, 5), 0.01, False),
        (2, (12, 5), 0.6, False),
    ],
    ids=[
        "single-click",
        "double-click",
        "triple-click",
        "chain-elsewhere",
        "later-press",
    ],
)
def test_a_press_is_chained_only_when_its_own_click_was(
    chain, offset, pressed_after, chained
):
    """Re-review N1: `Button.Pressed` carries no click chain (only
    `events.Click.chain` does, and the Button stops that event), so the
    guard reads the App's chain state. It counts only when that chained
    click landed on this button and the press followed within Textual's own
    interval -- an Enter on the toggle later on is never mistaken for one."""
    from textual.geometry import Offset

    from tldw_chatbook.UI.Library_Modules.library_rag_search_controller import (
        press_is_a_chained_click,
    )

    app = _ClickState(chain, Offset(*offset), clicked_at=100.0)
    assert press_is_a_chained_click(app, _Toggle(), 100.0 + pressed_after) is chained


def test_a_press_is_never_chained_when_textual_keeps_no_chain_state():
    """Fails open: if Textual renames its private chain state, every press
    toggles as it did before fix round 2."""
    from tldw_chatbook.UI.Library_Modules.library_rag_search_controller import (
        press_is_a_chained_click,
    )

    assert press_is_a_chained_click(object(), _Toggle(), 100.0) is False
