"""Console composer undo/redo (TASK-1281).

Undo/redo history lives inside `ConsoleComposerBar` as a stack of (draft
text, cursor index) snapshots. Every user-intent mutation -- typing, paste,
attachment/file segments, dictation insertion, backspace/delete/Ctrl+W, and
an explicit Ctrl+U clear -- records the PRE-mutation state before it changes
anything. Consecutive single-character *printable* inserts (ordinary typing)
coalesce into one undo entry so a single Ctrl+Z reverts a whole typed run;
any other mutation kind, a deletion, or a cursor reposition closes that run.

`ChatScreen` wires Ctrl+Z/Ctrl+Shift+Z into its existing `on_key` whitelist
(next to Ctrl+U, never `BINDINGS`), scopes history per Console session via
`export_undo_history`/`restore_undo_history` around
`_sync_console_session_draft`'s switch path, and re-persists the resulting
draft to the console chat store after every undo/redo -- mirroring how
`_insert_console_dictation` re-persists after inserting a transcript --
so the store and the visible composer can never split-brain.

Pure composer-level tests below build an unmounted `ConsoleComposerBar()`
directly (no App needed), following the pattern already established in
`test_console_composer_cursor.py`. Pilot-driven tests crib their App/harness
fixtures from `test_console_dictation.py`/`test_console_dictation_streaming.py`.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from Tests.UI.test_console_dictation import _mounted_console, _ready_host
from Tests.UI.test_console_native_chat_flow import (
    CapturingGateway,
    _build_console_send_test_app,
    _configure_native_ready_console,
    _wait_for_reply,
)
from Tests.UI.test_destination_shells import _wait_for_selector
from Tests.UI.test_product_maturity_gate1_core_loop_screen_adaptation import (
    ConsoleHarness,
)
from tldw_chatbook.Chat.console_chat_controller import ConsoleSubmitResult
from tldw_chatbook.Chat.prompt_history import PromptHistory
from tldw_chatbook.UI.Screens import chat_screen as chat_screen_module
from tldw_chatbook.Widgets.Console import ConsoleComposerBar
from tldw_chatbook.Widgets.Console.console_composer_bar import (
    ComposerDraftSegmentSnapshot,
    ComposerDraftSnapshot,
    ComposerTransactionValidationError,
    _DraftHistorySnapshot,
    _snapshot_fingerprint,
)
from tldw_chatbook.Widgets.Console.console_draft_text_area import ConsoleDraftTextArea

# ---------------------------------------------------------------------------
# Pure composer-level tests: typed-run coalescing, mutation-kind boundaries,
# redo, depth cap, export/restore -- no App/pilot needed.
# ---------------------------------------------------------------------------


def test_composer_undo_reverts_a_typed_run_as_one_entry():
    """Five separate single-character inserts (one per keypress) coalesce."""
    composer = ConsoleComposerBar()
    for character in "hello":
        composer.insert_text(character)
    assert composer.draft_text() == "hello"

    assert composer.undo() is True
    assert composer.draft_text() == ""
    # Nothing left to undo -- the whole run collapsed into one entry.
    assert composer.undo() is False


def test_composer_undo_restores_cursor_position_not_just_text():
    composer = ConsoleComposerBar()
    composer.load_draft("hello world")
    composer.move_cursor_left()  # cursor now at 10, between "worl" and "d"
    composer.insert_text("X")
    assert composer.draft_text() == "hello worlXd"
    assert composer.cursor_index == 11

    assert composer.undo() is True
    assert composer.draft_text() == "hello world"
    assert composer.cursor_index == 10


def test_composer_cursor_reposition_between_keystrokes_breaks_the_run():
    composer = ConsoleComposerBar()
    for character in "ab":
        composer.insert_text(character)
    composer.move_cursor_left()  # reposition -- closes the "ab" run
    for character in "cd":
        composer.insert_text(character)
    assert composer.draft_text() == "acdb"

    assert composer.undo() is True
    assert composer.draft_text() == "ab"
    assert composer.undo() is True
    assert composer.draft_text() == ""
    assert composer.undo() is False


def test_composer_paste_breaks_typed_run_coalescing():
    composer = ConsoleComposerBar()
    for character in "ab":
        composer.insert_text(character)
    composer.insert_pasted_text("PASTE")
    for character in "cd":
        composer.insert_text(character)
    assert composer.draft_text() == "abPASTEcd"

    # Undo #1 reverts only the "cd" typed run.
    assert composer.undo() is True
    assert composer.draft_text() == "abPASTE"
    # Undo #2 reverts only the paste.
    assert composer.undo() is True
    assert composer.draft_text() == "ab"
    # Undo #3 reverts the "ab" typed run.
    assert composer.undo() is True
    assert composer.draft_text() == ""
    assert composer.undo() is False


def test_composer_undo_reverts_paste_insertion():
    composer = ConsoleComposerBar()
    composer.insert_text("before ")
    composer.insert_pasted_text("a pasted chunk")
    assert composer.draft_text() == "before a pasted chunk"

    assert composer.undo() is True
    assert composer.draft_text() == "before "


def test_second_collapsed_paste_is_one_undo_transaction():
    first = "A" * 80
    second = "B" * 90
    composer = ConsoleComposerBar(paste_collapse_threshold=50)
    composer.insert_pasted_text(first)
    composer.insert_pasted_text(second)
    assert composer.draft_text() == first + second

    assert composer.undo() is True
    assert composer.draft_text() == first

    assert composer.redo() is True
    assert composer.draft_text() == first + second


def test_undo_redo_preserves_collapsed_chip_tokens_and_states():
    first = "A" * 80
    second = "B" * 90
    composer = ConsoleComposerBar(paste_collapse_threshold=50)
    composer.insert_pasted_text(first)
    composer.insert_pasted_text(second)

    assert composer.undo() is True
    after_undo = composer.capture_draft_snapshot()
    assert [
        (segment.origin, segment.collapse_state) for segment in after_undo.segments
    ] == [("paste", "collapsed")]

    assert composer.redo() is True
    after_redo = composer.capture_draft_snapshot()
    assert [segment.text for segment in after_redo.segments] == [first, second]
    assert [segment.generated_boundary for segment in after_redo.segments] == [
        False,
        False,
    ]
    assert [segment.collapse_state for segment in after_redo.segments] == [
        "collapsed",
        "collapsed",
    ]


def test_backspace_right_paste_removes_second_chip_and_undo_restores_both():
    first = "A" * 80
    second = "B" * 90
    composer = ConsoleComposerBar(paste_collapse_threshold=50)
    composer.insert_pasted_text(first)
    composer.insert_pasted_text(second)

    composer.delete_left()

    assert composer.draft_text() == first
    assert composer.undo() is True
    assert composer.draft_text() == first + second
    assert [seg.text for seg in composer.capture_draft_snapshot().segments] == [
        first,
        second,
    ]
    assert len(composer.deck_tray_paste_chips()) == 2


def test_delete_left_paste_removes_first_chip_and_undo_restores_both():
    first = "A" * 80
    second = "B" * 90
    composer = ConsoleComposerBar(paste_collapse_threshold=50)
    composer.insert_pasted_text(first)
    composer.insert_pasted_text(second)
    composer.set_cursor_index(0)

    composer.delete_right()

    assert composer.draft_text() == second
    assert composer.undo() is True
    assert composer.draft_text() == first + second
    assert [seg.text for seg in composer.capture_draft_snapshot().segments] == [
        first,
        second,
    ]
    assert len(composer.deck_tray_paste_chips()) == 2


def test_deleting_paste_does_not_remove_user_authored_newline():
    first = "A" * 80
    second = "B" * 90
    composer = ConsoleComposerBar(paste_collapse_threshold=50)
    composer.insert_pasted_text(first)
    composer.insert_text("\n")
    composer.insert_pasted_text(second)

    composer.delete_left()

    assert composer.draft_text() == first + "\n"
    snapshot = composer.capture_draft_snapshot()
    assert snapshot.segments[-1].text == "\n"
    assert snapshot.segments[-1].generated_boundary is False


def test_export_restore_history_preserves_current_and_undo_structured_paste_state():
    first = "A" * 80
    second = "B" * 90
    composer = ConsoleComposerBar(paste_collapse_threshold=50)
    composer.insert_pasted_text(first)
    composer.insert_pasted_text(second)
    composer.delete_left()
    history = composer.export_undo_history()

    restored = ConsoleComposerBar(paste_collapse_threshold=50)
    restored.load_draft(composer.draft_text())
    restored.restore_undo_history(history)

    assert restored.capture_draft_snapshot().segments[0].origin == "paste"
    assert restored.capture_draft_snapshot().segments[0].collapse_state == "collapsed"
    assert restored.undo() is True
    snapshot = restored.capture_draft_snapshot()
    assert [segment.text for segment in snapshot.segments] == [first, second]
    assert len(restored.deck_tray_paste_chips()) == 2


def _snapshot_with_orphaned_generated_boundary() -> ComposerDraftSnapshot:
    orphaned_segments = (
        ComposerDraftSegmentSnapshot(
            text="\n",
            origin="literal",
            collapse_state="literal",
            label=None,
            generated_boundary=True,
        ),
        ComposerDraftSegmentSnapshot(
            text="B" * 90,
            origin="paste",
            collapse_state="collapsed",
            label=None,
            paste_block=True,
        ),
    )
    cursor_index = sum(len(segment.text) for segment in orphaned_segments)
    fingerprint = _snapshot_fingerprint(
        segments=orphaned_segments,
        cursor_index=cursor_index,
        selection=None,
        edit_serial=0,
        generation=1,
    )
    return ComposerDraftSnapshot(
        segments=orphaned_segments,
        cursor_index=cursor_index,
        selection=None,
        edit_serial=0,
        generation=1,
        fingerprint=fingerprint,
    )


def test_restore_snapshot_rejects_orphaned_generated_boundary():
    forged = _snapshot_with_orphaned_generated_boundary()
    composer = ConsoleComposerBar()

    with pytest.raises(ComposerTransactionValidationError, match="generated boundary"):
        composer.restore_snapshot(forged)


def test_restore_history_discards_orphaned_generated_boundary_entry():
    forged = _snapshot_with_orphaned_generated_boundary()
    entry = _DraftHistorySnapshot(
        text="".join(segment.text for segment in forged.segments),
        cursor_index=forged.cursor_index,
        segments=forged.segments,
    )
    composer = ConsoleComposerBar()
    composer.load_draft("safe")

    composer.restore_undo_history(([entry], []))

    assert composer.undo() is False
    assert composer.draft_text() == "safe"


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_session_switch_restores_current_collapsed_paste_structure():
    _, host = _ready_host()
    async with host.run_test(size=(140, 42)) as pilot:
        console = await _mounted_console(host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        store = console._ensure_console_chat_store()
        session_a = store.ensure_session(title="Paste A")
        composer.load_draft("")
        console._session._sync_console_session_draft()
        first = "A" * 80
        second = "B" * 90
        composer.insert_pasted_text(first)
        composer.insert_pasted_text(second)

        session_b = store.create_session(title="Paste B")
        console._session._sync_console_session_draft()
        assert store.active_session_id == session_b.id

        store.switch_session(session_a.id)
        console._session._sync_console_session_draft()

        snapshot = composer.capture_draft_snapshot()
        assert [segment.text for segment in snapshot.segments] == [first, second]
        assert [segment.collapse_state for segment in snapshot.segments] == [
            "collapsed",
            "collapsed",
        ]
        assert len(composer.deck_tray_paste_chips()) == 2


def test_composer_undo_reverts_file_segment_insertion():
    composer = ConsoleComposerBar()
    composer.insert_text("before ")
    composer.insert_file_segment("full file contents", label="notes.md")
    assert "full file contents" in composer.draft_text()

    assert composer.undo() is True
    assert composer.draft_text() == "before "


def test_composer_undo_reverts_backspace_and_ctrl_w():
    composer = ConsoleComposerBar()
    composer.load_draft("delete this word")

    composer.delete_word_left()
    assert composer.draft_text() == "delete this "
    assert composer.undo() is True
    assert composer.draft_text() == "delete this word"

    composer.move_cursor_end()
    composer.delete_left()
    assert composer.draft_text() == "delete this wor"
    assert composer.undo() is True
    assert composer.draft_text() == "delete this word"

    composer.move_cursor_home()
    composer.delete_right()
    assert composer.draft_text() == "elete this word"
    assert composer.undo() is True
    assert composer.draft_text() == "delete this word"


def test_composer_clear_draft_record_history_true_is_undoable():
    """The Ctrl+U path: `clear_draft(record_history=True)`."""
    composer = ConsoleComposerBar()
    composer.load_draft("keep this")

    composer.clear_draft(record_history=True)
    assert composer.draft_text() == ""

    assert composer.undo() is True
    assert composer.draft_text() == "keep this"
    assert composer.cursor_index == len("keep this")


def test_composer_clear_draft_default_does_not_record_history():
    """Every other `clear_draft()` call site (session switch, post-send,
    restore-then-replace flows) uses the default and must NOT be undoable."""
    composer = ConsoleComposerBar()
    composer.load_draft("gone")

    composer.clear_draft()
    assert composer.draft_text() == ""
    assert composer.undo() is False


def test_composer_load_draft_never_records_history_and_wipes_stale_scope_history():
    """`load_draft` never records its own replacement as an undo entry --
    AND (review F4) it wipes whatever history the previous scope left
    behind, since load_draft always represents a scope change (a session
    switch or a launch-context prefill), never an edit. Leaving a prior
    scope's stack live let one undo after a prefill return an unrelated
    older state that had nothing to do with the new scope."""
    composer = ConsoleComposerBar()
    composer.insert_text("x")
    composer.load_draft("programmatic replacement")
    assert composer.draft_text() == "programmatic replacement"

    # The "x" run's entry must NOT survive the scope change.
    assert composer.undo() is False
    assert composer.draft_text() == "programmatic replacement"

    # And the new scope records its own edits normally.
    composer.insert_text("!")
    assert composer.undo() is True
    assert composer.draft_text() == "programmatic replacement"


def test_composer_redo_reapplies_undone_mutation():
    composer = ConsoleComposerBar()
    for character in "hi":
        composer.insert_text(character)

    assert composer.undo() is True
    assert composer.draft_text() == ""

    assert composer.redo() is True
    assert composer.draft_text() == "hi"
    assert composer.cursor_index == 2


def test_composer_fresh_edit_after_undo_clears_redo_stack():
    composer = ConsoleComposerBar()
    composer.insert_text("a")
    composer.insert_text("b")
    assert composer.draft_text() == "ab"

    assert composer.undo() is True
    assert composer.draft_text() == ""

    # A fresh edit after the undo must drop the "redo ab" entry.
    composer.insert_text("c")
    assert composer.draft_text() == "c"

    assert composer.redo() is False
    assert composer.draft_text() == "c"


def test_composer_undo_on_empty_stack_is_silent_noop():
    composer = ConsoleComposerBar()
    assert composer.undo() is False
    assert composer.draft_text() == ""


def test_composer_redo_on_empty_stack_is_silent_noop():
    composer = ConsoleComposerBar()
    composer.insert_text("x")
    assert composer.redo() is False
    assert composer.draft_text() == "x"


def test_composer_undo_stack_capped_at_100_dropping_oldest():
    composer = ConsoleComposerBar()
    # Each `insert_pasted_text` call is always its own boundary (never
    # coalesced), so 105 calls push 105 candidate entries.
    for index in range(105):
        composer.insert_pasted_text(f"p{index} ")
    assert len(composer._undo_stack) == 100


def test_composer_export_and_restore_undo_history_round_trips():
    composer = ConsoleComposerBar()
    composer.insert_text("a")
    composer.insert_text("b")
    composer.insert_pasted_text("P")
    exported = composer.export_undo_history()

    fresh = ConsoleComposerBar()
    fresh.restore_undo_history(exported)
    assert fresh.export_undo_history() == exported

    # The export is a real copy, not aliased to the live stacks.
    composer.insert_text("c")
    assert composer.export_undo_history() != exported


def test_composer_transaction_checkpoint_restores_all_user_undo_state():
    composer = ConsoleComposerBar()
    composer.insert_text("private undo origin")
    composer.insert_file_segment("private file body", label="notes.txt")
    prompt_undo = composer.capture_draft_snapshot()
    composer.replace_snapshot_as_paste(prompt_undo, "active draft")

    history_source = ConsoleComposerBar()
    history_source.insert_text("first")
    history_source.insert_pasted_text(" second")
    assert history_source.undo() is True
    composer.restore_undo_history(history_source.export_undo_history())
    composer.select_all_draft()

    before = composer.capture_draft_snapshot()
    history_before = composer.export_undo_history()
    checkpoint = composer.capture_transaction_checkpoint()
    assert "private" not in repr(checkpoint)

    composer.insert_text_as_paste("failed append")
    composer.invalidate_improvement_undo()
    composer.restore_undo_history(None)
    composer.rollback_transaction(checkpoint)

    after = composer.capture_draft_snapshot()
    assert after.segments == before.segments
    assert after.cursor_index == before.cursor_index
    assert after.selection == before.selection
    assert after.edit_serial == before.edit_serial
    assert composer.export_undo_history() == history_before
    assert composer.improvement_undo_available is True
    assert composer.undo_improvement() is True
    restored = composer.capture_draft_snapshot()
    assert restored.segments == prompt_undo.segments
    assert restored.cursor_index == prompt_undo.cursor_index
    assert restored.selection == prompt_undo.selection


@pytest.mark.parametrize(
    "forged_fields",
    [
        {"undo_stack": ("not history",)},
        {"redo_stack": []},
        {"coalescing_active": 1},
        {"undo_stack": (_DraftHistorySnapshot(text=object(), cursor_index=-99),)},
        {"undo_stack": (_DraftHistorySnapshot(text="valid", cursor_index=True),)},
        {"redo_stack": (_DraftHistorySnapshot(text="valid", cursor_index=-1),)},
        {"redo_stack": (_DraftHistorySnapshot(text="valid", cursor_index=6),)},
    ],
)
def test_composer_transaction_checkpoint_rejects_forged_internal_shapes(
    forged_fields,
):
    composer = ConsoleComposerBar()
    composer.insert_text("unchanged")
    before = composer.capture_draft_snapshot()
    history_before = composer.export_undo_history()
    checkpoint = replace(
        composer.capture_transaction_checkpoint(),
        **forged_fields,
    )

    with pytest.raises(ComposerTransactionValidationError):
        composer.rollback_transaction(checkpoint)

    assert composer.capture_draft_snapshot() == before
    assert composer.export_undo_history() == history_before


def test_composer_restore_undo_history_none_gives_empty_stacks():
    composer = ConsoleComposerBar()
    composer.insert_text("x")
    composer.restore_undo_history(None)
    assert composer.undo() is False


# ---------------------------------------------------------------------------
# Review fix-round (2026-07-30): F3, F4, F6 -- pure composer-level, pinned
# reproductions of the reviewer's own scenarios.
# ---------------------------------------------------------------------------


def test_composer_coalescing_reset_after_restore_stashed_draft():
    """F3, exact reviewer repro: `_coalescing_active` used to survive
    `stash_draft_for_send`/`restore_stashed_draft`'s non-recording clear,
    so the first typed character after a rejected-send round trip silently
    coalesced into (and was swallowed by) the pre-send typed run instead of
    recording its own entry -- one Ctrl+Z skipped straight past "hello" to
    empty instead of landing on "hello" first."""
    composer = ConsoleComposerBar()
    for character in "hello":
        composer.insert_text(character)
    assert composer.draft_text() == "hello"

    stash = composer.stash_draft_for_send()
    composer.restore_stashed_draft(stash)
    assert composer.draft_text() == "hello"

    composer.insert_text("X")
    assert composer.draft_text() == "helloX"

    # The "X" run must be its own undo entry -- one undo reverts only it.
    assert composer.undo() is True
    assert composer.draft_text() == "hello"


def test_composer_coalescing_reset_after_clear_draft():
    """F3: the same failure shape via the plain (non-recording) `clear_draft()`.

    Uses a non-empty prior draft (via `load_draft`, itself non-recording)
    so the stale pre-clear entry's pre-state ("existing") is distinguishable
    from the correct one (the empty draft right after the clear) -- a
    variant of this test that opens the coalescing run on a fresh, empty
    composer would pass either way, since both the stale and the correct
    entry happen to share the same "" pre-state there.
    """
    composer = ConsoleComposerBar()
    composer.load_draft("existing")
    composer.insert_text("Z")  # opens a coalescing run, pre="existing"
    composer.clear_draft()  # default record_history=False
    composer.insert_text("c")
    composer.insert_text("d")
    assert composer.draft_text() == "cd"

    # "cd" must be its own entry (pre="" -- the state right after the
    # clear) -- not merged into the stale "existingZ" run, whose pre-state
    # is "existing", a different (and wrong) string to land back on.
    assert composer.undo() is True
    assert composer.draft_text() == ""


def test_composer_load_draft_wipes_stale_scope_history():
    """F4, exact reviewer repro: the launch-context prefill `load_draft`
    call site left the PREVIOUS scope's undo stack live -- one undo after
    the prefill returned an unrelated older state that had nothing to do
    with the new scope."""
    composer = ConsoleComposerBar()
    for character in "typo":
        composer.insert_text(character)
    for _ in range(4):
        composer.delete_left()
    assert composer.draft_text() == ""

    composer.load_draft("PREFILLED SUGGESTED PROMPT")

    assert composer.undo() is False
    assert composer.draft_text() == "PREFILLED SUGGESTED PROMPT"


def test_composer_undo_history_capped_by_total_characters_not_just_entry_count():
    """F6, measured reviewer repro: a large inlined attachment followed by
    ordinary pastes multiplied to >20,000,000 retained characters across
    just 21 entries -- nowhere near the 100-entry depth cap. The stacks
    must also be bounded by a total character budget."""
    composer = ConsoleComposerBar()
    composer.insert_file_segment("x" * 1_000_000, label="big.txt")
    for index in range(20):
        composer.insert_pasted_text(f"paste-{index} ")

    total_chars = sum(len(entry.text) for entry in composer._undo_stack)
    assert total_chars <= composer.UNDO_HISTORY_CHAR_BUDGET
    assert len(composer._undo_stack) <= composer.UNDO_HISTORY_DEPTH_CAP


def test_composer_restore_undo_history_enforces_char_budget_too():
    """F6: the budget also applies to a history handed in externally
    (session-switch restore), not just to entries recorded live -- a
    banked history built before this eviction existed (or handed in from
    elsewhere) must not bypass it."""
    composer = ConsoleComposerBar()
    big_text = "y" * 1_500_000
    bloated_undo = [
        _DraftHistorySnapshot(text=big_text, cursor_index=0),
        _DraftHistorySnapshot(text=big_text, cursor_index=0),
        _DraftHistorySnapshot(text=big_text, cursor_index=0),
    ]
    composer.restore_undo_history((bloated_undo, []))

    total_chars = sum(len(entry.text) for entry in composer._undo_stack)
    assert total_chars <= composer.UNDO_HISTORY_CHAR_BUDGET


# ---------------------------------------------------------------------------
# Screen-level key routing (AC1) and store/session integration -- pilot tests.
# ---------------------------------------------------------------------------


def test_ctrl_z_and_ctrl_shift_z_are_not_registered_as_bindings():
    """AC1: routed through `on_key`'s whitelist, never `BINDINGS`."""
    keys = {binding.key for binding in chat_screen_module.ChatScreen.BINDINGS}
    assert "ctrl+z" not in keys
    assert "ctrl+shift+z" not in keys
    assert "ctrl+shift+Z" not in keys


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_console_ctrl_z_reverts_typed_run_and_ctrl_shift_z_redoes_it():
    _, host = _ready_host()

    async with host.run_test(size=(140, 42)) as pilot:
        console = await _mounted_console(host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.focus()
        await pilot.pause()

        for character in "hi":
            composer.insert_text(character)
        assert composer.draft_text() == "hi"

        await pilot.press("ctrl+z")
        await pilot.pause()
        assert composer.draft_text() == ""

        await pilot.press("ctrl+shift+z")
        await pilot.pause()
        assert composer.draft_text() == "hi"


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_console_ctrl_u_clear_is_undoable_via_ctrl_z():
    _, host = _ready_host()

    async with host.run_test(size=(140, 42)) as pilot:
        console = await _mounted_console(host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("keep me")
        composer.focus()
        await pilot.pause()

        await pilot.press("ctrl+u")
        await pilot.pause()
        assert composer.draft_text() == ""

        await pilot.press("ctrl+z")
        await pilot.pause()
        assert composer.draft_text() == "keep me"
        assert composer.cursor_index == len("keep me")


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_console_dictation_insertion_is_undoable():
    _, host = _ready_host()

    async with host.run_test(size=(140, 42)) as pilot:
        console = await _mounted_console(host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        store = console._ensure_console_chat_store()
        session_id = store.active_session_id
        composer.load_draft("hello world")
        composer.move_cursor_end()
        await pilot.pause(0.1)

        console._dictation._insert_console_dictation(
            origin_session_id=session_id, transcript="there"
        )
        assert composer.draft_text() == "hello world there"
        assert store.session_draft(session_id) == "hello world there"

        console._console_composer_undo()
        assert composer.draft_text() == "hello world"
        assert store.session_draft(session_id) == "hello world"


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_console_undo_and_redo_keep_store_in_sync_with_composer():
    """Store consistency: `store.session_draft(...)` matches the composer
    after every undo/redo, mirroring `_insert_console_dictation`'s own
    re-persist (line ~5192)."""
    _, host = _ready_host()

    async with host.run_test(size=(140, 42)) as pilot:
        console = await _mounted_console(host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        store = console._ensure_console_chat_store()
        session_id = store.active_session_id
        composer.focus()
        await pilot.pause()

        for character in "abc":
            composer.insert_text(character)
        assert composer.draft_text() == "abc"

        console._console_composer_undo()
        assert composer.draft_text() == ""
        assert store.session_draft(session_id) == composer.draft_text()

        console._console_composer_redo()
        assert composer.draft_text() == "abc"
        assert store.session_draft(session_id) == composer.draft_text()


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_console_undo_redo_empty_stack_is_silent_noop_via_screen():
    """No toast, no bell, no store write on an empty stack (AC-adjacent)."""
    _, host = _ready_host()

    async with host.run_test(size=(140, 42)) as pilot:
        console = await _mounted_console(host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        store = console._ensure_console_chat_store()
        session_id = store.active_session_id
        composer.load_draft("untouched")
        composer.focus()
        await pilot.pause()
        # Attach reconciliation may still have an idle full-sync queued.
        # Settle the same-owner draft before observing the no-op key action.
        console._session._sync_console_session_draft()
        draft_before = store.session_draft(session_id)

        await pilot.press("ctrl+z")
        await pilot.pause()
        assert composer.draft_text() == "untouched"
        assert store.session_draft(session_id) == draft_before

        await pilot.press("ctrl+shift+z")
        await pilot.pause()
        assert composer.draft_text() == "untouched"


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_console_undo_history_scoped_per_session_never_leaks():
    """AC4: editing in session A, switching to B, must not let Ctrl+Z touch
    B's draft or apply A's history; switching back to A, undo still works."""
    _, host = _ready_host()

    async with host.run_test(size=(140, 42)) as pilot:
        console = await _mounted_console(host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        store = console._ensure_console_chat_store()

        session_a = store.ensure_session(title="Session A")
        composer.focus()
        await pilot.pause()
        composer.load_draft("")
        console._session._sync_console_session_draft()  # settle tracker onto A

        for character in "hello":
            composer.insert_text(character)
        assert composer.draft_text() == "hello"

        # Switch to a brand-new session B.
        session_b = store.create_session(title="Session B")
        console._session._sync_console_session_draft()
        assert store.active_session_id == session_b.id
        assert composer.draft_text() == ""

        # Ctrl+Z in B must be a no-op: no history was ever recorded there,
        # and it must never reach for A's stack.
        console._console_composer_undo()
        assert composer.draft_text() == ""

        # Edit in B, to prove undo undoes B's OWN edit, not A's.
        composer.insert_text("world")
        console._console_composer_undo()
        assert composer.draft_text() == ""

        # Switch back to A: its original undo entry must still be intact.
        store.switch_session(session_a.id)
        console._session._sync_console_session_draft()
        assert composer.draft_text() == "hello"

        console._console_composer_undo()
        assert composer.draft_text() == ""
        assert store.session_draft(session_a.id) == ""


# ---------------------------------------------------------------------------
# Review fix-round (2026-07-30): F1 (HIGH), F2, F5, N1 -- pinned
# reproductions of the reviewer's own scenarios, screen/pilot level.
# ---------------------------------------------------------------------------


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_console_undo_during_switch_settle_window_does_not_apply_or_corrupt():
    """F1 (HIGH), exact reviewer repro: `store.active_session_id` can change
    (via `controller.switch_session`) before `_console_visible_draft_
    session_id` catches up inside the deferred `_sync_console_session_
    draft` -- the TASK-339 settle window. Ctrl+Z during that window used to
    apply session A's undo history to the composer and then persist the
    result to the store under session B's (now-active) id, permanently
    overwriting B's own draft once the deferred swap finally landed."""
    _, host = _ready_host()

    async with host.run_test(size=(140, 42)) as pilot:
        console = await _mounted_console(host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        store = console._ensure_console_chat_store()

        session_a = store.ensure_session(title="Session A")
        composer.focus()
        await pilot.pause()
        composer.load_draft("")
        console._session._sync_console_session_draft()  # settle tracker onto A

        for character in "aaa-secret":
            composer.insert_text(character)
        composer.insert_pasted_text(" MORE")
        assert composer.draft_text() == "aaa-secret MORE"

        session_b = store.create_session(title="Session B")
        store.set_session_draft(session_b.id, "bbb-b-own-draft")
        # Settle window open: the store already considers B active, but the
        # composer still visibly shows A (`_sync_console_session_draft`
        # has not run since B was created, so `_console_visible_draft_
        # session_id` has not caught up yet).
        assert console._console_visible_draft_session_id == session_a.id
        assert store.active_session_id == session_b.id

        console._console_composer_undo()

        # Nothing may move while the window is open: the composer still
        # shows A's untouched text, and B's own draft in the store must
        # survive completely untouched.
        assert composer.draft_text() == "aaa-secret MORE"
        assert store.session_draft(session_b.id) == "bbb-b-own-draft"

        # Now let the deferred swap actually run: A's real (untouched)
        # draft reaches the store as A's draft, and switching to B shows
        # B's own draft -- never A's leaked text.
        console._session._sync_console_session_draft()
        assert store.session_draft(session_a.id) == "aaa-secret MORE"
        assert composer.draft_text() == "bbb-b-own-draft"


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_console_redo_during_switch_settle_window_does_not_apply():
    """F1 (HIGH): the same settle-window guard for redo."""
    _, host = _ready_host()

    async with host.run_test(size=(140, 42)) as pilot:
        console = await _mounted_console(host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        store = console._ensure_console_chat_store()

        session_a = store.ensure_session(title="Session A")
        composer.focus()
        await pilot.pause()
        composer.load_draft("")
        console._session._sync_console_session_draft()

        composer.insert_text("x")
        composer.undo()  # arm the redo stack
        assert composer.draft_text() == ""

        session_b = store.create_session(title="Session B")
        store.set_session_draft(session_b.id, "b-own-draft")
        assert console._console_visible_draft_session_id == session_a.id
        assert store.active_session_id == session_b.id

        console._console_composer_redo()

        assert composer.draft_text() == ""
        assert store.session_draft(session_b.id) == "b-own-draft"


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_console_undo_after_accepted_send_does_not_resurrect_sent_content(
    tmp_path,
):
    """F2, exact reviewer repro: the pre-send mutations stayed reachable on
    the undo stack after an accepted send, so Ctrl+Z resurrected already-
    sent content back into the composer AND re-persisted it into the store
    as the session's "live" draft."""
    gateway = CapturingGateway()
    app = _build_console_send_test_app()
    app.console_prompt_history_factory = lambda: PromptHistory(
        tmp_path / "prompt_history.jsonl"
    )
    _configure_native_ready_console(app)
    app.console_provider_gateway_factory = lambda: gateway
    host = ConsoleHarness(app)

    async with host.run_test(size=(140, 42)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        store = console._ensure_console_chat_store()
        composer.focus()
        await pilot.pause(0.1)

        for character in "PASTED-SECRET":
            composer.insert_text(character)
        composer.insert_pasted_text(" q?")
        assert composer.draft_text() == "PASTED-SECRET q?"

        await pilot.press("enter")
        await _wait_for_reply(console, pilot, "accepted")
        assert composer.draft_text() == ""

        await pilot.press("ctrl+z")
        await pilot.pause(0.1)

        assert composer.draft_text() == ""
        assert store.session_draft(store.active_session_id) == ""


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_console_background_dictation_drops_stale_session_history():
    """F5, exact reviewer repro: a dictation transcript that lands via the
    store-only branch (the origin session isn't the visible one) left that
    session's banked undo/redo history stale relative to the store draft it
    is re-paired with on switch-in -- one Ctrl+Z after switching back
    destroyed the dictated text AND the whole pre-existing draft in a
    single step. The banked history must be dropped instead, making the
    dictated text simply not undoable (safe) rather than destructively so."""
    _, host = _ready_host()

    async with host.run_test(size=(140, 42)) as pilot:
        console = await _mounted_console(host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        store = console._ensure_console_chat_store()

        session_a = store.ensure_session(title="Session A")
        composer.focus()
        await pilot.pause()
        composer.load_draft("")
        console._session._sync_console_session_draft()

        for character in "hello":
            composer.insert_text(character)
        assert composer.draft_text() == "hello"

        store.create_session(title="Session B")
        console._session._sync_console_session_draft()
        assert composer.draft_text() == ""

        # Dictation finishes for A while B is visible -- the store-only branch.
        console._dictation._insert_console_dictation(
            origin_session_id=session_a.id, transcript="dictated words"
        )
        assert store.session_draft(session_a.id) == "hello dictated words"

        store.switch_session(session_a.id)
        console._session._sync_console_session_draft()
        assert composer.draft_text() == "hello dictated words"

        # Nothing to undo: the store-only mutation isn't recorded, and the
        # stale pre-dictation history was dropped rather than left live.
        console._console_composer_undo()
        assert composer.draft_text() == "hello dictated words"


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_console_prompt_append_undo_removes_separator_newline_too():
    """N1: `_insert_prompt_text_into_composer(replace=False)` used to record
    the separator newline and the pasted body as two separate undo entries,
    so one Ctrl+Z left a stray blank line behind. They must undo together."""
    _, host = _ready_host()

    async with host.run_test(size=(140, 42)) as pilot:
        console = await _mounted_console(host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("existing draft")
        await pilot.pause()

        assert console._insert_prompt_text_into_composer("resolved body", replace=False)
        assert composer.draft_text() == "existing draft\nresolved body"

        assert composer.undo() is True
        assert composer.draft_text() == "existing draft"


# ---------------------------------------------------------------------------
# Re-review fix round (2026-07-30): NEW-1, NEW-2, NEW-5 -- pinned
# reproductions of the reviewer's own re-review scenarios.
# ---------------------------------------------------------------------------


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_console_composer_delete_left_mounted_draft_is_undoable():
    """Deleting a single character from a loaded mounted draft restores cleanly on undo."""
    _, host = _ready_host()

    async with host.run_test(size=(140, 42)) as pilot:
        console = await _mounted_console(host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("legacy")
        await pilot.pause()

        composer.delete_left()
        assert composer.draft_text() == "legac"

        assert composer.undo() is True
        assert composer.draft_text() == "legacy"


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_console_undo_redo_re_collapses_over_threshold_restored_segment():
    """Over-threshold restored drafts stage as a PasteChip in DeckTray instead of huge editor text."""
    _, host = _ready_host()

    async with host.run_test(size=(140, 42)) as pilot:
        console = await _mounted_console(host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        editor = composer.query_one("#console-draft-input", ConsoleDraftTextArea)
        threshold = composer.UNDO_RECOLLAPSE_CHAR_THRESHOLD
        big_text = "x" * (threshold + 500)

        composer.insert_file_segment(big_text, label="big.txt")
        composer.focus()
        await pilot.pause()

        composer.insert_text("!")
        assert composer.undo() is True

        chips = composer.deck_tray_paste_chips()
        assert len(chips) == 1
        assert [seg.text for seg in composer.capture_draft_snapshot().segments] == [
            big_text
        ]
        assert big_text not in editor.text
        assert composer.draft_text() == big_text

        assert composer.redo() is True
        chips_after_redo = composer.deck_tray_paste_chips()
        assert len(chips_after_redo) == 1
        assert composer.draft_text() == big_text + "!"


def test_composer_undo_redo_does_not_double_collapse_already_collapsed_snapshot():
    composer = ConsoleComposerBar()
    threshold = composer.UNDO_RECOLLAPSE_CHAR_THRESHOLD
    big_text = "y" * (threshold + 100)

    composer.insert_pasted_text(big_text)
    composer.insert_text("!")

    assert composer.undo() is True
    assert composer.draft_text() == big_text
    assert [
        segment.collapse_state for segment in composer.capture_draft_snapshot().segments
    ] == ["collapsed"]
    assert [seg.text for seg in composer.capture_draft_snapshot().segments] == [
        big_text
    ]

    assert composer.undo() is True
    assert composer.draft_text() == ""


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_console_refused_send_preserves_undo_history(monkeypatch):
    """NEW-5: a REFUSED send (`result.accepted=False`) must leave a
    background session's banked undo/redo history intact -- nothing was
    actually sent, so there is nothing to treat as a history barrier.
    Previously `_console_undo_histories.pop(session_id, None)` ran
    unconditionally after the accept-gated clear block, dropping the
    banked history even on a refusal."""
    _, host = _ready_host()

    async with host.run_test(size=(140, 42)) as pilot:
        console = await _mounted_console(host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        store = console._ensure_console_chat_store()

        session_a = store.ensure_session(title="Session A")
        composer.focus()
        await pilot.pause()
        composer.load_draft("")
        console._session._sync_console_session_draft()

        for character in "hello":
            composer.insert_text(character)
        assert composer.draft_text() == "hello"

        # Switch away, banking A's history.
        store.create_session(title="Session B")
        console._session._sync_console_session_draft()
        assert composer.draft_text() == ""
        assert session_a.id in console._console_undo_histories

        controller = console._ensure_console_chat_controller()

        async def _refused(draft, *, session_id=None):
            return ConsoleSubmitResult(accepted=False, should_clear_draft=False)

        monkeypatch.setattr(controller, "submit_draft", _refused)

        await console._dispatch_console_draft_send("attempted body")

        # The refusal must NOT have dropped A's banked history.
        assert session_a.id in console._console_undo_histories

        store.switch_session(session_a.id)
        console._session._sync_console_session_draft()
        assert composer.draft_text() == "hello"

        console._console_composer_undo()
        assert composer.draft_text() == ""


# ---------------------------------------------------------------------------
# Wave-2 re-review fix round (2026-07-30): W-1 (HIGH) and W-2 (LOW) -- pinned
# reproductions of the reviewer's own wave-2 scenarios.
# ---------------------------------------------------------------------------


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_console_undo_of_ordinary_typed_text_stays_literal_not_a_paste_token():
    """W-1 (HIGH): Ctrl+U then Ctrl+Z keeps typed drafts literal inside ConsoleDraftTextArea."""
    _, host = _ready_host()

    async with host.run_test(size=(140, 42)) as pilot:
        console = await _mounted_console(host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        editor = composer.query_one("#console-draft-input", ConsoleDraftTextArea)
        message = (
            "Please summarise the attached report and list the three "
            "biggest risks that stand out to you."
        )
        assert 50 < len(message) < composer.UNDO_RECOLLAPSE_CHAR_THRESHOLD

        composer.load_draft(message)
        composer.focus()
        await pilot.pause()

        composer.clear_draft(record_history=True)
        assert composer.draft_text() == ""
        assert composer.undo() is True

        assert composer.draft_text() == message
        assert composer.has_paste_segments() is False
        assert composer.deck_tray_paste_chips() == ()
        assert editor.text == message

        composer.delete_left()
        assert composer.draft_text() == message[:-1]


def test_composer_undo_snaps_cursor_out_of_a_collapsed_restored_token():
    """W-1: `_apply_history_snapshot` snaps cursor cleanly onto chip boundary."""
    composer = ConsoleComposerBar()
    threshold = composer.UNDO_RECOLLAPSE_CHAR_THRESHOLD
    base = "A" * (threshold + 100)  # even length: midpoint splits it exactly

    composer.load_draft(base)
    composer.set_cursor_index(len(base) // 2)
    assert composer.cursor_index == len(base) // 2

    composer.insert_text("Z")
    assert composer.undo() is True

    # The restored segment is over threshold -> collapsed; the caret must
    # land on a real token boundary (0 or the token's end), never inside.
    # The pre-undo caret (the exact midpoint) is nearer the end here.
    assert composer.cursor_index == len(base)
    assert composer.draft_text() == base

    # And the reported position is genuinely where the next edit lands.
    composer.insert_text("Q")
    assert composer.draft_text() == base + "Q"


# ---------------------------------------------------------------------------
# TASK-1733: Ctrl+Y as a Kitty-protocol-independent redo alias. Ctrl+Shift+Z
# collapses to plain Ctrl+Z at the wire on terminals without the Kitty
# keyboard protocol (Terminal.app, stock iTerm2), making redo unreachable
# there. Ctrl+Y is the C0 control EM (0x19) -- textual's `_ansi_sequences`
# maps it to `Keys.ControlY` == "ctrl+y" everywhere, Kitty or not.
# ---------------------------------------------------------------------------


def test_ctrl_y_is_not_registered_as_a_binding():
    """Routed through `on_key`'s whitelist, never `BINDINGS`, matching how
    Ctrl+Z/Ctrl+Shift+Z are wired (TASK-1281)."""
    keys = {binding.key for binding in chat_screen_module.ChatScreen.BINDINGS}
    assert "ctrl+y" not in keys


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_console_ctrl_z_then_ctrl_y_restores_the_undone_edit():
    """AC1/AC2: Ctrl+Y redoes exactly like Ctrl+Shift+Z does, and both keys
    keep working side by side -- Ctrl+Y is an addition, not a replacement."""
    _, host = _ready_host()

    async with host.run_test(size=(140, 42)) as pilot:
        console = await _mounted_console(host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.focus()
        await pilot.pause()

        for character in "hi":
            composer.insert_text(character)
        assert composer.draft_text() == "hi"

        await pilot.press("ctrl+z")
        await pilot.pause()
        assert composer.draft_text() == ""

        await pilot.press("ctrl+y")
        await pilot.pause()
        assert composer.draft_text() == "hi"

        # AC2: Ctrl+Shift+Z must still work too.
        await pilot.press("ctrl+z")
        await pilot.pause()
        assert composer.draft_text() == ""

        await pilot.press("ctrl+shift+z")
        await pilot.pause()
        assert composer.draft_text() == "hi"


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_console_ctrl_y_on_empty_redo_stack_matches_ctrl_shift_z_behavior():
    """Consistency matters more than the choice itself: whatever
    Ctrl+Shift+Z does on an empty redo stack (silent no-op composer-side,
    no store write -- see `test_console_undo_redo_empty_stack_is_silent_
    noop_via_screen`), Ctrl+Y must do identically."""
    _, host = _ready_host()

    async with host.run_test(size=(140, 42)) as pilot:
        console = await _mounted_console(host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        store = console._ensure_console_chat_store()
        session_id = store.active_session_id
        composer.load_draft("untouched")
        composer.focus()
        await pilot.pause()
        draft_before = store.session_draft(session_id)

        await pilot.press("ctrl+y")
        await pilot.pause()
        assert composer.draft_text() == "untouched"
        assert store.session_draft(session_id) == draft_before


def test_composer_help_documents_ctrl_y_alongside_ctrl_shift_z_for_redo():
    """AC3: wherever undo/redo is documented, both redo keys must be listed."""
    groups = dict(chat_screen_module.CONSOLE_WORKBENCH_SHORTCUT_GROUPS)
    assert "Composer" in groups
    composer = groups["Composer"]
    flat = " ".join(f"{key} {label}" for key, label in composer).lower()

    assert "undo" in flat
    assert "redo" in flat
    assert "ctrl+y" in flat
    assert "ctrl+shift+z" in flat


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_console_undo_recollapses_regardless_of_collapse_large_pastes_setting():
    """W-2 (LOW): over-threshold history undo always re-stages into DeckTray."""
    _, host = _ready_host()

    async with host.run_test(size=(140, 42)) as pilot:
        console = await _mounted_console(host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        editor = composer.query_one("#console-draft-input", ConsoleDraftTextArea)
        composer.collapse_large_pastes = False
        threshold = composer.UNDO_RECOLLAPSE_CHAR_THRESHOLD
        big_text = "z" * (threshold + 500)

        composer.insert_file_segment(big_text, label="big.txt")
        composer.focus()
        await pilot.pause()

        composer.insert_text("!")
        assert composer.undo() is True

        assert len(composer.deck_tray_paste_chips()) == 1
        assert big_text not in editor.text
        assert composer.draft_text() == big_text
