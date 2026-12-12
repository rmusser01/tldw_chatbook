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
