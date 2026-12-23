"""Console composer prompt-history UX (TASK-1364): ghost text and recall.

Covers the toad-inspired input UX ported onto the composer's segment/caret
model:

- Ghost text: most-recent-wins history prefix match rendered as a dimmed
  suffix after the caret; offered only on the live draft with an empty
  selection, the caret at end, and a draft that does not start with ``/``
  (the slash-command popup owns completion there). Right-arrow accepts.
- Recall: Up/Down walk history only when the caret sits on the first/last
  visual row of the wrapped draft; index 0 is the live draft, stashed while
  navigating and restored on return; clamped at the oldest entry.
"""

import asyncio
import json
from types import SimpleNamespace

import pytest
from textual.widgets import Static

from Tests.UI.test_console_native_chat_flow import (
    _configure_native_ready_console,
)
from Tests.UI.test_destination_shells import _build_test_app, _wait_for_selector
from Tests.UI.test_product_maturity_gate1_core_loop_screen_adaptation import (
    ConsoleHarness,
)
from tldw_chatbook.Chat.prompt_history import PromptHistory
from tldw_chatbook.UI.Console_Modules.dictation import ConsoleDictationController
from tldw_chatbook.UI.Console_Modules.response_rules import ConsoleResponseRulesUI
from tldw_chatbook.UI.Console_Modules.sent_draft import (
    forget_sent_recall,
    take_out_sent_draft,
)
from tldw_chatbook.UI.Console_Modules.session import ConsoleSessionController
from tldw_chatbook.UI.Screens.chat_screen import ChatScreen
from tldw_chatbook.Widgets.Console import ConsoleComposerBar

pytestmark = pytest.mark.bootstrap_profile


def _seeded_history(*inputs: str) -> PromptHistory:
    """Build a history store with in-memory entries only (no file IO)."""
    history = PromptHistory("/nonexistent/prompt_history.jsonl")
    history._entries = [{"input": text, "timestamp": 0.0} for text in inputs]
    history._loaded = True
    return history


def _composer_with_history(*inputs: str) -> ConsoleComposerBar:
    """Build an unmounted composer wired to a seeded history store."""
    composer = ConsoleComposerBar()
    composer.set_prompt_history(_seeded_history(*inputs))
    return composer


# ---------------------------------------------------------------------------
# Ghost-text suffix computation (unmounted segment-model tests)
# ---------------------------------------------------------------------------


def test_ghost_suffix_offers_most_recent_prefix_match():
    composer = _composer_with_history("fix the bug", "find it", "fix the tests")
    composer.insert_text("fi")
    assert composer._ghost_suffix() == "x the tests"

    composer.clear_draft()
    composer.insert_text("fin")
    assert composer._ghost_suffix() == "d it"


def test_ghost_suffix_requires_caret_at_end():
    composer = _composer_with_history("hello world")
    composer.insert_text("hel")
    assert composer._ghost_suffix() == "lo world"
    composer.move_cursor_left()
    assert composer._ghost_suffix() == ""
    composer.move_cursor_end()
    assert composer._ghost_suffix() == "lo world"


def test_ghost_suffix_suppressed_for_slash_command_drafts():
    """The slash-command popup owns completion for '/'-prefixed drafts."""
    composer = _composer_with_history("/help me with this")
    composer.insert_text("/he")
    assert composer._ghost_suffix() == ""


def test_ghost_suffix_suppressed_with_selection_and_empty_draft():
    composer = _composer_with_history("hello world")
    assert composer._ghost_suffix() == ""  # empty draft

    composer.insert_text("hel")
    composer.select_all_draft()
    assert composer._ghost_suffix() == ""  # selection active


def test_ghost_suffix_suppressed_while_navigating_history():
    composer = _composer_with_history("hello world")
    composer.insert_text("hel")
    composer._history_index = -1
    assert composer._ghost_suffix() == ""


def test_ghost_suffix_exact_match_offers_nothing():
    composer = _composer_with_history("hello")
    composer.insert_text("hello")
    assert composer._ghost_suffix() == ""


def test_ghost_suffix_without_history_store_is_empty():
    composer = ConsoleComposerBar()
    composer.insert_text("hel")
    assert composer._ghost_suffix() == ""


# ---------------------------------------------------------------------------
# Ghost-text rendering (the composer's own render pass)
# ---------------------------------------------------------------------------


def test_draft_renderable_renders_dimmed_ghost_after_caret():
    rendered = ConsoleComposerBar._draft_renderable(
        "hel",
        width=40,
        focused=True,
        cursor_visible=True,
        cursor_index=3,
        ghost_suffix="lo world",
    )
    assert rendered.plain == "hel▌lo world"
    ghost_spans = [
        span
        for span in rendered.spans
        if span.style == ConsoleComposerBar.GHOST_TEXT_STYLE
    ]
    assert len(ghost_spans) == 1
    assert (ghost_spans[0].start, ghost_spans[0].end) == (4, 12)


def test_draft_renderable_ghost_only_at_caret_end_and_focused():
    # Caret mid-draft: the ghost suffix is dropped entirely.
    rendered = ConsoleComposerBar._draft_renderable(
        "hello",
        width=40,
        focused=True,
        cursor_visible=True,
        cursor_index=2,
        ghost_suffix=" world",
    )
    assert rendered.plain == "he▌llo"

    # Unfocused: no caret, no ghost.
    rendered = ConsoleComposerBar._draft_renderable(
        "hel",
        width=40,
        focused=False,
        ghost_suffix="lo world",
    )
    assert rendered.plain == "hel"


def test_draft_renderable_ghost_wraps_without_affecting_height_math():
    """A long ghost shares the wrap pass but never grows the row count."""
    draft = "hel"
    ghost = "lo " + "word " * 30
    rendered = ConsoleComposerBar._draft_renderable(
        draft,
        width=40,
        focused=True,
        cursor_visible=True,
        cursor_index=3,
        ghost_suffix=ghost,
    )
    assert rendered.plain.splitlines()[0].startswith("hel▌lo")
    # The composer's own height math only ever sees the draft, not the ghost.
    assert (
        ConsoleComposerBar._visible_draft_row_count(
            draft, 40, reserve_trailing_cell=True
        )
        == 1
    )


# ---------------------------------------------------------------------------
# Right-arrow acceptance
# ---------------------------------------------------------------------------


def test_accept_ghost_text_inserts_suffix_and_moves_caret_to_end():
    composer = _composer_with_history("hello world")
    composer.insert_text("hello w")

    assert composer.accept_ghost_text() is True
    assert composer.draft_text() == "hello world"
    assert composer.cursor_index == len("hello world")
    # The completed draft now matches the entry exactly -- nothing left to
    # suggest, so a second accept is a no-op (caret movement resumes).
    assert composer.accept_ghost_text() is False


def test_accept_ghost_text_without_suggestion_is_noop():
    composer = _composer_with_history("hello world")
    composer.insert_text("zzz")
    assert composer.accept_ghost_text() is False
    assert composer.draft_text() == "zzz"
    assert composer.cursor_index == 3


# ---------------------------------------------------------------------------
# Recall gating: first/last visual row of the wrapped draft
# ---------------------------------------------------------------------------


def test_recall_gating_single_row_draft():
    composer = _composer_with_history("older prompt")
    composer.insert_text("short")
    # A single-row draft is simultaneously the first and last visual row.
    assert composer._can_recall_history(-1) is True
    # Down only recalls while navigating (index < 0); at the live draft it
    # falls through to ordinary caret movement.
    assert composer._can_recall_history(1) is False


def test_recall_gating_wrapped_draft_rows():
    composer = _composer_with_history("older prompt")
    # Unmounted composers wrap at FALLBACK_DRAFT_WIDTH (80 cells).
    composer.insert_text("x" * 100)  # wraps to 2 visual rows
    # Caret at end -> last row: Up moves the caret, no recall.
    assert composer._can_recall_history(-1) is False
    composer.move_cursor_home()  # first row
    assert composer._can_recall_history(-1) is True


def test_recall_gating_middle_row_recalls_neither_direction():
    composer = _composer_with_history("older prompt", "newer prompt")
    composer.insert_text("x" * 200)  # wraps to 3 visual rows
    composer._move_cursor_to(100)  # middle row
    assert composer._can_recall_history(-1) is False
    composer._history_index = -1  # pretend we are navigating
    assert composer._can_recall_history(1) is False
    composer.move_cursor_end()  # last row
    assert composer._can_recall_history(1) is True
    composer.move_cursor_home()  # first row
    assert composer._can_recall_history(1) is False


def test_recall_gating_requires_history_and_empty_selection():
    composer = ConsoleComposerBar()
    composer.insert_text("short")
    assert composer._can_recall_history(-1) is False  # no store injected

    composer.set_prompt_history(_seeded_history())
    assert composer._can_recall_history(-1) is False  # empty history

    composer.set_prompt_history(_seeded_history("older prompt"))
    composer.select_all_draft()
    assert composer._can_recall_history(-1) is False  # selection active


# ---------------------------------------------------------------------------
# Recall navigation: stash/restore round-trip and clamping
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_move_history_stashes_and_restores_live_draft():
    composer = _composer_with_history("first prompt", "second prompt")
    composer.insert_text("wip draft")
    history = composer._prompt_history

    await composer._move_history(-1)
    assert composer.draft_text() == "second prompt"
    assert composer._history_index == -1
    assert composer.cursor_index == len("second prompt")
    assert history.current == "wip draft"  # live draft stashed

    await composer._move_history(-1)
    assert composer.draft_text() == "first prompt"
    assert composer._history_index == -2

    # Clamped at the oldest entry: no-op, index unchanged.
    await composer._move_history(-1)
    assert composer.draft_text() == "first prompt"
    assert composer._history_index == -2

    await composer._move_history(1)
    assert composer.draft_text() == "second prompt"
    assert composer._history_index == -1

    # Back at the live draft: the stashed in-progress text is restored.
    await composer._move_history(1)
    assert composer.draft_text() == "wip draft"
    assert composer._history_index == 0
    assert composer.cursor_index == len("wip draft")


@pytest.mark.asyncio
async def test_move_history_repeated_stash_leaving_live_draft_once():
    """Re-navigating from the live draft re-stashes the CURRENT text."""
    composer = _composer_with_history("older prompt")
    composer.insert_text("wip one")
    history = composer._prompt_history

    await composer._move_history(-1)
    await composer._move_history(1)
    assert composer.draft_text() == "wip one"

    composer.insert_text(" v2")
    await composer._move_history(-1)
    assert history.current == "wip one v2"
    await composer._move_history(1)
    assert composer.draft_text() == "wip one v2"


def test_clear_history_resets_recall_index_to_live_draft():
    """An accepted send (the clear_history barrier) ends history navigation."""
    composer = _composer_with_history("older prompt")
    composer.insert_text("wip")
    composer._history_index = -1
    composer.clear_history()
    assert composer._history_index == 0


# ---------------------------------------------------------------------------
# Screen-level key routing (pilot tests)
# ---------------------------------------------------------------------------


def _seed_history_file(path, *inputs: str) -> None:
    with open(path, "w", encoding="utf-8") as history_file:
        for index, text in enumerate(inputs):
            history_file.write(
                json.dumps({"input": text, "timestamp": float(index)}) + "\n"
            )


@pytest.mark.asyncio
async def test_console_ghost_text_renders_and_right_arrow_accepts(
    tmp_path, monkeypatch
):
    history_path = tmp_path / "prompt_history.jsonl"
    _seed_history_file(history_path, "explain quantum computing")
    app = _build_test_app()
    # TASK-39166: the history now takes its default path lazily; the app seam
    # gives the Console this file instead.
    app.console_prompt_history_factory = lambda: PromptHistory(history_path)
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(140, 42)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")

        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        visible_draft = composer.query_one("#console-command-visible-text", Static)
        # The screen shares ONE history store between composer and controller.
        assert composer._prompt_history is console._ensure_console_prompt_history()
        composer.focus()
        await pilot.pause(0.3)  # let the mount-time history load land
        composer._cursor_blink_timer.pause()

        composer.insert_text("explain qu")
        await pilot.pause(0.1)
        assert "explain qu▌antum computing" in visible_draft.renderable.plain

        # Typing dismisses the ghost implicitly (prefix no longer matches).
        await pilot.press("x")
        await pilot.pause(0.1)
        assert "antum computing" not in visible_draft.renderable.plain
        composer.delete_left()
        await pilot.pause(0.1)
        assert "explain qu▌antum computing" in visible_draft.renderable.plain

        await pilot.press("right")
        await pilot.pause(0.1)
        assert composer.draft_text() == "explain quantum computing"
        assert composer.cursor_index == len("explain quantum computing")

        # Right at the end with no suggestion falls back to a (no-op) move.
        await pilot.press("right")
        await pilot.pause(0.1)
        assert composer.cursor_index == len("explain quantum computing")


@pytest.mark.asyncio
async def test_console_up_down_recall_gated_to_boundary_rows(tmp_path, monkeypatch):
    history_path = tmp_path / "prompt_history.jsonl"
    _seed_history_file(history_path, "first prompt", "second prompt")
    app = _build_test_app()
    # TASK-39166: the history now takes its default path lazily; the app seam
    # gives the Console this file instead.
    app.console_prompt_history_factory = lambda: PromptHistory(history_path)
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(140, 42)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")

        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.focus()
        await pilot.pause(0.3)
        composer._cursor_blink_timer.pause()

        # Two-row draft, caret at end (last row): Up moves the caret, it
        # does NOT recall.
        composer.load_draft("line one\nline two")
        await pilot.pause(0.1)
        await pilot.press("up")
        await pilot.pause(0.1)
        assert composer.draft_text() == "line one\nline two"
        # Caret moved up one row at the same column (row 0, col 8).
        assert composer.cursor_index == 8
        assert composer._caret_visual_row() == (0, 2)

        # Now on the first visual row: Up recalls older history.
        await pilot.press("up")
        await pilot.pause(0.2)
        assert composer.draft_text() == "second prompt"
        await pilot.press("up")
        await pilot.pause(0.2)
        assert composer.draft_text() == "first prompt"
        # Clamped at the oldest entry.
        await pilot.press("up")
        await pilot.pause(0.2)
        assert composer.draft_text() == "first prompt"

        # Down walks back; the stashed live draft returns at index 0.
        await pilot.press("down")
        await pilot.pause(0.2)
        assert composer.draft_text() == "second prompt"
        await pilot.press("down")
        await pilot.pause(0.2)
        assert composer.draft_text() == "line one\nline two"
        assert composer.cursor_index == len("line one\nline two")


@pytest.mark.asyncio
async def test_console_send_records_to_shared_prompt_history(monkeypatch):
    """An accepted send lands once in the JSONL store the composer reads."""
    from Tests.UI.test_console_received_intent_feedback import (
        _received_console_case,
        _until,
    )
    from Tests.UI.test_console_temporary_capture_flow import _send_draft

    async with _received_console_case(
        monkeypatch, "shared-prompt-history", durable=True
    ) as case:
        case.probe.release.set()
        history = case.runtime.ensure_prompt_history()
        composer = case.console._console_composer_or_none()
        assert composer._prompt_history is history
        await history.append("older prompt")
        assert composer.recall_history_previous()
        assert await _until(lambda: composer._history_index == -1, 5)

        await _send_draft(case, "record this send")
        assert await _until(lambda: history.size == 2, 60)

        lines = history.path.read_text(encoding="utf-8").splitlines()
        assert [json.loads(line)["input"] for line in lines] == [
            "older prompt",
            "record this send",
        ]
        # The accepted send also ended history navigation at the live draft.
        assert await _until(lambda: composer._history_index == 0, 5)


@pytest.mark.asyncio
async def test_recall_finishing_after_a_chat_switch_changes_nothing():
    """A slow recall must not put one chat's prompt in another chat's draft."""
    composer = ConsoleComposerBar()
    history = _seeded_history("private prompt")
    reading, release = asyncio.Event(), asyncio.Event()
    get_entry = history.get_entry

    async def slow_get_entry(index):
        reading.set()
        await release.wait()
        return await get_entry(index)

    history.get_entry = slow_get_entry
    composer.set_prompt_history(history)
    recall = asyncio.create_task(composer._move_history(-1))
    await reading.wait()
    composer.set_prompt_history(_seeded_history("other"))
    release.set()
    await recall
    assert composer.draft_text() == ""
    assert composer._history_index == 0


@pytest.mark.asyncio
async def test_a_completion_on_a_recalled_command_keeps_the_unsent_draft():
    composer = ConsoleComposerBar()
    composer.set_prompt_history(_seeded_history("/mod"))
    composer.load_draft("my long unsent message")
    await composer._move_history(-1)
    composer.replace_draft_via_completion("/model ")
    assert composer.draft_text() == "/model "
    await composer._move_history(1)
    assert composer.draft_text() == "my long unsent message"


@pytest.mark.asyncio
async def test_a_draft_emptied_in_the_background_ends_its_recall():
    """Otherwise ghost text stays off and Up skips the newest prompt."""
    composer = ConsoleComposerBar()
    composer.set_prompt_history(_seeded_history("oldest", "newest"))
    await composer._move_history(-1)
    banked = composer.export_undo_history()
    composer.load_draft("")
    composer.restore_undo_history(banked)
    assert composer._history_index == 0


class _DraftStore:
    """The part of the chat store that banking a recall reads and writes."""

    def __init__(self, **drafts: str) -> None:
        self.drafts = drafts
        self.active_session_id = next(iter(drafts))
        self.rows = [
            SimpleNamespace(id=key, composer_recall=None, agent_handoff_state="")
            for key in drafts
        ]

    def sessions(self):
        return self.rows

    def session_draft(self, session_id):
        return self.drafts[session_id]

    def set_session_draft(self, session_id, text, **_):
        self.drafts[session_id] = text

    def session_input_snapshot(self, session_id):
        return SimpleNamespace(draft_revision=1)


def _session_controller(store, visible, histories=None):
    return SimpleNamespace(
        _console_chat_store=store,
        _console_undo_histories={} if histories is None else histories,
        _console_visible_draft_session_id=visible,
        _ensure_console_chat_store=lambda: store,
        _active_native_console_session=lambda: next(
            row for row in store.rows if row.id == store.active_session_id
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("sent", [False, True])
@pytest.mark.parametrize("writer", ["dictation", "append"])
async def test_a_hidden_draft_write_keeps_only_a_recall_that_still_applies(
    sent, writer
):
    """A send accepted while hidden must not leave its old draft behind Down."""
    composer = _composer_with_history("older prompt")
    composer.load_draft("my unsent draft")
    await composer._move_history(-1)
    histories = {"a": composer.export_undo_history()}
    before = "" if sent else "older prompt"
    store = _DraftStore(b="", a=before)
    controller = _session_controller(store, "b", histories)
    if writer == "append":
        ConsoleSessionController.write_hidden_draft(
            controller, "a", before, before + " more words"
        )
    else:
        controller._console_composer_or_none = lambda: composer
        controller._dictation_insertion = (
            ConsoleDictationController._dictation_insertion
        )
        ConsoleDictationController._insert_console_dictation(
            controller, origin_session_id="a", transcript="more words"
        )
    written = store.drafts["a"]
    assert written.endswith("more words")
    assert ("a" in histories) is not sent
    composer.load_draft(written)
    composer.restore_undo_history(histories.get("a"))
    await composer._move_history(1)
    assert composer.draft_text() == (written if sent else "my unsent draft")


@pytest.mark.asyncio
async def test_text_put_in_place_of_a_recalled_command_ends_the_recall():
    composer = _composer_with_history("newest prompt", "/prompt")
    composer.load_draft("my unsent draft")
    await composer._move_history(-1)
    composer.clear_draft()
    composer.insert_text_as_paste("resolved prompt body")
    await composer._move_history(1)
    assert composer.draft_text() == "resolved prompt body"


@pytest.mark.asyncio
async def test_a_rebuilt_console_does_not_bring_back_a_sent_draft():
    """The Console was left, shown again and used, then its screen died."""
    composer = _composer_with_history("older prompt")
    store = _DraftStore(a="")
    controller = _session_controller(store, "a")
    composer.load_draft("first draft")
    await composer._move_history(-1)
    ConsoleSessionController.bank_prompt_recalls(controller, composer)
    assert store.rows[0].composer_recall is not None
    ConsoleSessionController.bank_prompt_recalls(controller, None)
    store.drafts["a"] = "older prompt"  # Recalled again over a newer draft.
    rebuilt = _composer_with_history("older prompt")
    ConsoleSessionController.initialize_composer_draft(
        _session_controller(store, None), rebuilt
    )
    await rebuilt._move_history(1)
    assert rebuilt.draft_text() == "older prompt"


@pytest.mark.asyncio
async def test_keys_typed_while_leaving_do_not_cost_a_rebuilt_console_the_draft():
    composer = _composer_with_history("older prompt")
    composer.load_draft("my unsent draft")
    await composer._move_history(-1)
    composer.insert_text("typed for b")
    histories = {"a": composer.export_undo_history()}
    store = _DraftStore(a="older prompt", b="typed for b")
    ConsoleSessionController.bank_prompt_recalls(
        _session_controller(store, "b", histories), _composer_with_history()
    )
    rebuilt = _composer_with_history("older prompt")
    ConsoleSessionController.initialize_composer_draft(
        _session_controller(store, None), rebuilt
    )
    assert rebuilt.draft_text() == "older prompt"
    assert [row.composer_recall for row in store.rows] == [None, None]
    await rebuilt._move_history(1)
    assert rebuilt.draft_text() == "my unsent draft"


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["insert_text", "load_draft"])
async def test_a_prompt_that_arrives_after_a_change_is_not_loaded_over_it(change):
    """The first Up reads the file; a chat switch or typing can come first."""
    composer = _composer_with_history("older prompt")
    history = composer._prompt_history
    read = history.get_entry

    async def slow(index):
        getattr(composer, change)("typed meanwhile")
        return await read(index)

    history.get_entry = slow
    await composer._move_history(-1)
    assert composer.draft_text() == "typed meanwhile"
    assert composer._history_index == 0


@pytest.mark.asyncio
async def test_picking_an_image_style_is_one_undo_and_keeps_the_recall():
    composer = _composer_with_history("/generate-image a dragon")
    composer.load_draft("my unsent draft")
    await composer._move_history(-1)
    running = composer.capture_draft_for_send()
    assert ChatScreen._insert_console_style_token_into_composer(
        SimpleNamespace(query_one=lambda *_: composer), "style_anime"
    )
    assert not composer.commit_captured_draft(running)
    assert "@style_anime" in composer.draft_text()
    assert composer.undo()
    assert composer.draft_text() == "/generate-image a dragon"
    await composer._move_history(1)
    assert composer.draft_text() == "my unsent draft"


@pytest.mark.asyncio
async def test_a_clear_that_can_be_undone_keeps_the_draft_behind_a_recall():
    """Ctrl+U, and saving the shown draft to the shelf and clearing it."""
    composer = _composer_with_history("older prompt")
    composer.load_draft("my unsent draft")
    await composer._move_history(-1)
    composer.clear_draft(record_history=True)
    await composer._move_history(1)
    assert composer.draft_text() == "my unsent draft"


@pytest.mark.asyncio
async def test_text_typed_in_a_recalled_prompts_place_survives_up_and_down():
    """Up, Ctrl+U and a new prompt: the next Up threw the new prompt away."""
    composer = _composer_with_history("oldest", "newest")

    async def step(direction):
        await composer._move_history(direction)
        return composer.draft_text()

    composer.load_draft("first draft")
    assert await step(-1) == "newest"
    composer.clear_draft(record_history=True)
    composer.insert_text("second draft")
    assert await step(-1) == "oldest"
    assert await step(1) == "second draft"
    assert await step(1) == "first draft"
    assert await step(-1) == "second draft"

    # Emptying it gives the place back to the recalled prompt.
    composer.clear_draft(record_history=True)
    assert await step(1) == "first draft"
    assert await step(-1) == "newest"
    # An edited recalled prompt is kept the same way.
    composer.insert_text(" edited")
    assert await step(1) == "first draft"
    assert await step(-1) == "newest edited"
    assert await step(-1) == "oldest"
    composer.insert_text(" edited")
    assert await step(1) == "newest edited"
    composer.replace_draft_via_completion("/model ")
    assert await step(-1) == "oldest edited"
    assert await step(1) == "/model "


@pytest.mark.asyncio
async def test_a_send_and_a_new_chat_forget_text_typed_during_a_recall():
    for end in ("clear_history", "clear_draft", "set_prompt_history"):
        composer = _composer_with_history("oldest", "newest")
        await composer._move_history(-1)
        composer.insert_text(" secret")
        await composer._move_history(-1)
        history = composer._prompt_history
        getattr(composer, end)(*([history] if end == "set_prompt_history" else []))
        composer.load_draft("")
        await composer._move_history(-1)
        assert composer.draft_text() == "newest", end


@pytest.mark.asyncio
@pytest.mark.parametrize("hidden", [False, True])
async def test_text_sent_while_moving_on_is_not_offered_as_unsent(hidden):
    """Enter, then Up before the send is accepted."""
    composer = _composer_with_history("oldest", "newest")
    composer.load_draft("first draft")
    await composer._move_history(-1)
    composer.insert_text(" sent")
    stash = composer.capture_draft_for_send()
    await composer._move_history(-1)
    histories = {}
    if hidden:
        histories["a"] = composer.export_undo_history()
        composer.set_prompt_history(None)
    take_out_sent_draft(
        "a",
        stash,
        composer=composer,
        visible_session_id="b" if hidden else "a",
        store=_DraftStore(a="oldest", b=""),
        undo_histories=histories,
        notify=lambda _text: None,
    )
    if hidden:
        composer.set_prompt_history(_seeded_history("oldest", "newest"))
        composer.load_draft("oldest")
        composer.restore_undo_history(histories["a"])
    await composer._move_history(1)
    assert composer.draft_text() == "newest"
    await composer._move_history(1)
    assert composer.draft_text() == "first draft"


@pytest.mark.asyncio
async def test_only_a_chats_own_unsent_text_marks_a_saved_chats_recall():
    """A tab switch then leaves that text with its chat."""
    composer = _composer_with_history("oldest", "newest")
    await composer._move_history(-1)
    await composer._move_history(-1)
    await composer._move_history(1)
    assert composer.private_text_serial == 0
    composer.insert_text(" mine")
    await composer._move_history(-1)
    assert composer.private_text_serial == 0
    await composer._move_history(1)
    assert composer.private_text_serial == 1
    await composer._move_history(1)
    assert (composer.draft_text(), composer.private_text_serial) == ("", 1)
    composer.insert_text("unsent")
    await composer._move_history(-1)
    before = composer.private_text_serial
    await composer._move_history(1)
    assert composer.private_text_serial == before + 1


@pytest.mark.asyncio
@pytest.mark.parametrize("hidden", [False, True])
async def test_a_draft_sent_before_up_is_not_offered_as_unsent(hidden):
    composer = _composer_with_history("oldest", "newest")
    composer.load_draft("first draft")
    await composer._move_history(-1)
    histories = {}
    if hidden:
        histories["a"] = composer.export_undo_history()
        composer.set_prompt_history(None)
    forget_sent_recall(
        "a",
        " first draft\n",
        composer=composer,
        visible_session_id="b" if hidden else "a",
        undo_histories=histories,
    )
    if hidden:
        composer.set_prompt_history(_seeded_history("oldest", "newest"))
        composer.load_draft("newest")
        composer.restore_undo_history(histories["a"])
    await composer._move_history(1)
    assert composer.draft_text() == ""


@pytest.mark.asyncio
@pytest.mark.parametrize("moved", [False, True])
async def test_a_learned_rule_command_is_not_offered_as_unsent(moved):
    composer = _composer_with_history("oldest", "newest")
    composer.load_draft("/omfg cite sources")

    class Runtime:
        async def learn(self, _session_id, _complaint):
            if moved:
                await composer._move_history(-1)
            return SimpleNamespace(state="active", reason="")

    async def show_manager(_state):
        raise AssertionError("not opened")

    rules = ConsoleResponseRulesUI(
        runtime_accessor=Runtime,
        session_accessor=lambda: "a",
        composer_accessor=lambda: composer,
        show_manager=show_manager,
        notify=lambda _text: None,
    )
    await rules.learn(SimpleNamespace(args="cite sources"))
    assert composer.draft_text() == ("newest" if moved else "")
    await composer._move_history(1)
    assert composer.draft_text() == ""


@pytest.mark.asyncio
@pytest.mark.parametrize("back_at_the_draft", [False, True])
async def test_text_typed_during_a_recall_survives_a_chat_switch(back_at_the_draft):
    composer = _composer_with_history("oldest", "newest")
    composer.load_draft("first draft")
    await composer._move_history(-1)
    composer.clear_draft(record_history=True)
    composer.insert_text("second draft")
    await composer._move_history(1 if back_at_the_draft else -1)
    banked, shown = composer.export_undo_history(), composer.draft_text()

    composer.set_prompt_history(_seeded_history("other chat"))
    composer.load_draft("")
    composer.restore_undo_history(None)
    await composer._move_history(-1)
    assert composer.draft_text() == "other chat"

    composer.set_prompt_history(_seeded_history("oldest", "newest"))
    composer.load_draft(shown)
    composer.restore_undo_history(banked)
    await composer._move_history(-1 if back_at_the_draft else 1)
    assert composer.draft_text() == "second draft"
    if not back_at_the_draft:
        await composer._move_history(1)
        assert composer.draft_text() == "first draft"


@pytest.mark.asyncio
async def test_text_appended_to_a_hidden_chat_keeps_its_recall():
    composer = _composer_with_history("older prompt")
    composer.load_draft("my unsent draft")
    await composer._move_history(-1)
    histories = {"a": composer.export_undo_history()}
    store = _DraftStore(a="older prompt", b="")
    controller = _session_controller(store, "b", histories)
    controller.write_hidden_draft = lambda *args: (
        ConsoleSessionController.write_hidden_draft(controller, *args)
    )
    screen = SimpleNamespace(
        _ensure_console_chat_store=lambda: store,
        _console_composer_or_none=lambda: composer,
        _console_visible_draft_session_id="b",
        _draft_addition=ChatScreen._draft_addition,
        _session=controller,
    )
    assert "more words" in ChatScreen._append_to_console_draft(screen, "more words")
    composer.load_draft(store.drafts["a"])
    composer.restore_undo_history(histories.get("a"))
    await composer._move_history(1)
    assert composer.draft_text() == "my unsent draft"
