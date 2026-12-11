"""TASK-34100.35 AC#3: setup and Settings offer automatic search without the extras.

The owner's 2026-10-20 ruling (TASK-34100.13 AC#5) showed "Search my Library
automatically" as unavailable without the optional RAG extras, because every
automatic Console send then paused at "Library search failed". The Console
now falls back to the Library's keyword search instead, so the step offers
the choice as usual and its copy says what it will do: keyword mode. The
extras package row stays, as what the extras add (search by meaning).

Settings never gated its "Automatic retrieval" Select; its New Console
conversations card now says what automatic does without the extras.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from textual.app import App, ComposeResult
from textual.widgets import Button, RadioButton, RadioSet, Static

from tldw_chatbook.UI.Wizards import first_run_rag_state as rag_state
from tldw_chatbook.UI.Wizards import first_run_setup_state as wizard_state
from tldw_chatbook.UI.Wizards.BaseWizard import WizardStepConfig
from tldw_chatbook.UI.Wizards.first_run_rag_step import RagStep

LOCAL_MODEL = rag_state.EmbeddingModelFacts(name="all-MiniLM-L6-v2", cloud=False)


class _StepHost(App):
    def __init__(self, step):
        super().__init__()
        self._step = step

    def compose(self) -> ComposeResult:
        yield self._step


def _rag_step(app_config, *, deps):
    wizard = SimpleNamespace(
        app_instance=MagicMock(app_config=app_config),
        commit_config=AsyncMock(return_value=True),
        rerun=False,
    )
    step = RagStep(
        wizard=wizard,
        config=WizardStepConfig(id="rag", title="Search", step_number=5),
        deps_installed=lambda: deps,
        resolve_model=lambda: LOCAL_MODEL,
    )
    return wizard, step


def _rows(step) -> list[str]:
    return [child.id or "" for child in step.query_one(".setup-rag").children]


def _rendered(step) -> str:
    return "\n".join(str(static.render()) for static in step.query(Static))


async def _settle(pilot, step) -> None:
    for _ in range(20):
        await pilot.pause(0.02)
        if "checking" not in _rendered(step).lower():
            return


@pytest.mark.asyncio
async def test_without_the_extras_automatic_search_can_be_picked_and_saved() -> None:
    wizard, step = _rag_step({}, deps=False)
    async with _StepHost(step).run_test(size=(120, 40)) as pilot:
        await _settle(pilot, step)
        automatic = step.query_one("#setup-rag-auto-retrieve-automatic", RadioButton)
        label, disabled = str(automatic.label), automatic.disabled
        choice = step.query_one("#setup-rag-auto-retrieve", RadioSet)
        choice.focus()
        await pilot.press("down", "enter")  # the keyboard path a user takes
        await pilot.pause()
        pressed = choice.pressed_button
        ok, _ = await step.commit()
    assert (label, disabled) == ("Search my Library automatically", False)
    assert pressed is not None and pressed.id == "setup-rag-auto-retrieve-automatic"
    assert ok
    wizard.commit_config.assert_awaited_once_with(
        {"chat_defaults": {"rag_auto_retrieve_on_send": True}}
    )


@pytest.mark.asyncio
async def test_without_the_extras_the_line_under_the_choice_names_keyword_mode() -> None:
    _wizard, step = _rag_step({}, deps=False)
    async with _StepHost(step).run_test(size=(120, 40)) as pilot:
        await _settle(pilot, step)
        rows = _rows(step)
        note = str(step.query_one("#setup-rag-keyword-mode", Static).render())
        body = _rendered(step)
    # The line sits directly under the control it explains.
    assert rows[rows.index("setup-rag-auto-retrieve") + 1] == "setup-rag-keyword-mode"
    assert note.startswith("Keyword mode: ")
    assert "optional search extras aren't installed" in note
    assert "mean the same thing" in note
    # Review r1 R1-1: the Library's keyword query ANDs every term (only its
    # prefix rescue trims function words), so "shares your words" promised
    # more than it finds: "Tell me the lighthouse code word please" matches
    # nothing. The copy says what the search needs.
    assert "contain every word of your message" in note
    assert "share your message's words" not in note
    # Review r1 R1-2: only the fallback marks a turn. A BM25 Only profile
    # searches by keyword by choice and its turns carry no mark, so the
    # promise is scoped to messages searched by keyword for want of extras.
    assert (
        'searched by keyword because the extras are missing is marked '
        '"keyword search"'
    ) in note
    assert "Each message it searches for is marked" not in note
    assert "unavailable" not in body.lower()
    assert "Library search failed" not in body


@pytest.mark.asyncio
async def test_a_saved_automatic_without_the_extras_stays_on_and_names_keyword_mode() -> None:
    """A re-run where automatic was saved before: it is the setting today, and it
    now works, so it stays pressed with the same keyword-mode line."""
    wizard, step = _rag_step(
        {"chat_defaults": {"rag_auto_retrieve_on_send": True}}, deps=False
    )
    async with _StepHost(step).run_test(size=(120, 40)) as pilot:
        await _settle(pilot, step)
        automatic = step.query_one("#setup-rag-auto-retrieve-automatic", RadioButton)
        pressed, disabled = automatic.value, automatic.disabled
        note = str(step.query_one("#setup-rag-keyword-mode", Static).render())
        download_shown = step.query_one("#setup-rag-download", Static).display
        ok, _ = await step.commit()
    assert pressed and not disabled
    assert note == rag_state.SEARCH_KEYWORD_MODE_COPY
    assert not download_shown  # keyword search downloads no model
    assert ok
    wizard.commit_config.assert_not_awaited()


@pytest.mark.asyncio
async def test_without_the_extras_the_package_row_says_what_the_extras_add() -> None:
    _wizard, step = _rag_step({}, deps=False)
    app = _StepHost(step)
    copied: list[str] = []
    async with app.run_test(size=(120, 40)) as pilot:
        await _settle(pilot, step)
        rows = _rows(step)
        hint = str(step.query_one("#setup-rag-extras", Static).render())
        app.copy_to_clipboard = copied.append  # type: ignore[method-assign]
        step.query_one("#setup-rag-copy-extras", Button).press()
        await pilot.pause()
        body = _rendered(step)
    assert (
        rows.index("setup-rag-keyword-mode")
        < rows.index("setup-rag-extras-row")
        < rows.index("setup-rag-extras")
    )
    assert hint.startswith("It adds search by meaning")
    assert "with the tool you installed chatbook with" in hint
    assert "restart chatbook" in hint
    # No longer a precondition for turning automatic on.
    assert "turn on Automatic retrieval" not in hint
    assert copied == [rag_state.RAG_EXTRAS_PACKAGE]
    assert "pip" not in body.lower()


@pytest.mark.asyncio
async def test_with_the_extras_there_is_no_keyword_line_or_package_row() -> None:
    _wizard, step = _rag_step({}, deps=True)
    async with _StepHost(step).run_test(size=(120, 40)) as pilot:
        await _settle(pilot, step)
        rows = _rows(step)
        automatic = step.query_one("#setup-rag-auto-retrieve-automatic", RadioButton)
        label, disabled = str(automatic.label), automatic.disabled
    assert (label, disabled) == ("Search my Library automatically", False)
    assert "setup-rag-keyword-mode" not in rows
    assert "setup-rag-extras-row" not in rows


def _summary_search_row(auto: bool, *, extras: bool):
    config = {"chat_defaults": {"rag_auto_retrieve_on_send": auto}}
    rows = wizard_state.build_summary_rows(
        config, {}, rag_deps_installed=extras, rag_model=LOCAL_MODEL
    )
    return next(row for row in rows if row.label == "Search")


def test_the_summary_ticks_a_saved_automatic_without_the_extras() -> None:
    on, off = _summary_search_row(True, extras=False), _summary_search_row(
        False, extras=False
    )

    assert on.state == wizard_state.ROW_CONFIGURED
    assert on.detail == (
        "automatic when you chat · keyword search: the optional search extras "
        "aren't installed"
    )
    assert off.state == wizard_state.ROW_DEFAULT
    # Review r1 R1-3: scoped to automatic search. The Console's on-request
    # "Search Library" runs RAG mode without the fallback's opt-in, so without
    # the extras it still reports RAG unavailable; "only when you ask ·
    # keyword search" claimed asking would search by keyword.
    assert off.detail == (
        "only when you ask · automatic search would use keyword search: the "
        "optional search extras aren't installed"
    )
    assert "unavailable" not in on.detail + off.detail


def test_the_summary_with_the_extras_is_unchanged() -> None:
    on = _summary_search_row(True, extras=True)

    assert on.state == wizard_state.ROW_CONFIGURED
    assert on.detail == "automatic when you chat · all-MiniLM-L6-v2 (on this computer)"


# -- Settings half -------------------------------------------------------------


def test_settings_says_what_automatic_retrieval_does_without_the_extras() -> None:
    from tldw_chatbook.UI.Screens.settings_library_rag_defaults import (
        console_rag_defaults_copy,
    )

    without = console_rag_defaults_copy(extras_installed=False)
    with_extras = console_rag_defaults_copy(extras_installed=True)

    assert with_extras == (
        "Defaults apply only to chats created after you save. "
        "Existing conversations keep their own local policy."
    )
    assert without.startswith(with_extras + " ")
    assert "Automatic retrieval uses keyword search" in without
    assert "optional search extras aren't installed" in without
    # Review r1 R1-1: the same honest matching rule as the setup step.
    assert "contain every word of the message" in without
    assert "share the message's words" not in without
    # A Static renders it with markup on: nothing in it may parse as markup.
    assert "[" not in without


@pytest.mark.parametrize("installed", [False, True])
def test_the_settings_copy_probes_the_extras_when_not_told(
    monkeypatch, installed
) -> None:
    """Review r1 g13-ev-1: the screen calls the helper with no argument, so the
    probe path is the one users get. Inverting the probe, or a screen that
    hard-coded the argument, left every other test green."""
    from tldw_chatbook.UI.Screens.settings_library_rag_defaults import (
        CONSOLE_AUTOMATIC_KEYWORD_COPY,
        console_rag_defaults_copy,
    )
    from tldw_chatbook.Utils import optional_deps

    probes: list[int] = []

    def probe() -> bool:
        probes.append(1)
        return installed

    # The helper imports the probe lazily from this module: patch it there.
    monkeypatch.setattr(optional_deps, "embeddings_rag_deps_installed", probe)

    copy = console_rag_defaults_copy()

    assert probes == [1]
    assert (CONSOLE_AUTOMATIC_KEYWORD_COPY in copy) is (not installed)


def test_the_settings_card_renders_its_first_line_from_the_helper() -> None:
    """A wiring pin, not a render: the New Console conversations card's first
    line is the helper's text, called with no argument so the extras probe
    decides (review r1 g13-ev-1). The render is pinned by
    ``test_the_settings_card_shows_the_keyword_sentence_without_the_extras``
    in Tests/UI/test_settings_rag_keyword_fallback_copy.py."""
    import ast
    from pathlib import Path

    source = (
        Path(__file__).resolve().parents[2]
        / "tldw_chatbook/UI/Screens/settings_screen.py"
    ).read_text(encoding="utf-8")
    calls = [
        node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call)
        and getattr(node.func, "id", None) == "console_rag_defaults_copy"
    ]
    assert len(calls) == 1
    assert not calls[0].args and not calls[0].keywords
    assert "Defaults apply only to chats created after you save" not in source


# -- Review r1 R1-6(c) / F1: the model line without the extras ---------------


@pytest.mark.asyncio
@pytest.mark.parametrize("deps", [False, True])
async def test_the_model_line_says_the_model_needs_the_extras(deps) -> None:
    """Without the extras no model runs (automatic search is keyword), so the
    read-only model line names the model the extras would use instead of
    reading as the one in use, right under the keyword-mode line."""
    _wizard, step = _rag_step({}, deps=deps)
    async with _StepHost(step).run_test(size=(120, 40)) as pilot:
        await _settle(pilot, step)
        line = str(step.query_one("#setup-rag-model", Static).render())
    settings_path = f"change it in {rag_state.SEARCH_SETTINGS_PATH}"
    if deps:
        assert line == (
            f"Embedding model: all-MiniLM-L6-v2 · on this computer · {settings_path}"
        )
    else:
        assert line == (
            "Embedding model (with the search extras): all-MiniLM-L6-v2 · "
            f"on this computer · {settings_path}"
        )


def test_an_unresolved_model_line_without_the_extras_keeps_the_qualifier() -> None:
    assert rag_state.embedding_model_line(None, extras_installed=False) == (
        "Embedding model (with the search extras): see "
        f"{rag_state.SEARCH_SETTINGS_PATH}."
    )
    assert rag_state.embedding_model_line(None) == (
        f"Embedding model: see {rag_state.SEARCH_SETTINGS_PATH}."
    )


# -- Review r2 V2-F3: the matching rule the copy states, contractions included --


@pytest.mark.asyncio
async def test_the_copy_says_contractions_are_not_skipped_because_the_search_needs_them(
    tmp_path,
) -> None:
    """The setup line and the Settings sentence said a passage must contain
    "every word of your message (small words like "the" aside)". That holds
    for the listed function words, but a contraction is never dropped: FTS5
    reads "What's" as "what" followed by "s", so the word must be in the
    passage. The copy states it, and this pins the copy to the real rule.

    Real FTS5 over a real note, through the keyword seams' own control flow
    (``_rows_with_prefix_fallback``: the strict AND, then the prefix rescue
    that drops function words). If the rescue ever drops contractions
    (TASK-34100.35.3), the second assertion fails and the copy must change
    with it."""
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
    from tldw_chatbook.Library.library_local_rag_search_service import (
        _rows_with_prefix_fallback,
    )
    from tldw_chatbook.UI.Screens.settings_library_rag_defaults import (
        CONSOLE_AUTOMATIC_KEYWORD_COPY,
    )

    db = CharactersRAGDB(tmp_path / "keyword-contractions.sqlite", "task34100-35-r2")
    db.add_note(
        title="Lighthouse code word",
        content="The lighthouse code word is TANGERINE-47.",
    )

    async def run_match(expression: str) -> list:
        return list(
            db.execute_query(
                "SELECT n.id FROM notes_fts f JOIN notes n ON n.rowid = f.rowid "
                "WHERE notes_fts MATCH ?",
                (expression,),
            ).fetchall()
        )

    async def found(query: str) -> int:
        return len(await _rows_with_prefix_fallback(query, run_match))

    # "what", "is" and "the" are small words the rescue drops...
    assert await found("What is the lighthouse code word?") == 1
    # ...but "what's" is not, with a straight or a curly apostrophe.
    assert await found("What's the lighthouse code word?") == 0
    assert await found("What’s the lighthouse code word?") == 0

    for copy in (rag_state.SEARCH_KEYWORD_MODE_COPY, CONSOLE_AUTOMATIC_KEYWORD_COPY):
        assert 'small words like "the" are skipped' in copy
        assert "contractions like \"what's\" are not" in copy
