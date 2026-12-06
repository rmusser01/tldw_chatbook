"""Unit tests for the pure ConsoleDraftController domain module (ADR-375 Task 10)."""

from __future__ import annotations

import ast
import dataclasses
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tldw_chatbook.Chat.prompt_history import PromptHistory
from tldw_chatbook.UI.Console_Modules.deck_tray import (
    DeckItemKind,
    PasteChipProjection,
    derive_deck_tray_state,
)
from tldw_chatbook.UI.Console_Modules.draft_controller import (
    ComposerDraftSegmentSnapshot,
    ComposerDraftSnapshot,
    ComposerModelProjection,
    ComposerTransactionCheckpoint,
    ComposerTransactionValidationError,
    ConsoleComposerUndoHistory,
    ConsoleDraftController,
    ConsoleDraftStash,
    ConsoleRawDraft,
    DraftSelection,
    DraftSegmentOrigin,
    HistoryRecallResult,
    PasteChip,
    _DraftHistorySnapshot,
    _DraftSegment,
    _HistoryStack,
    _projection_fingerprint,
    _snapshot_fingerprint,
    classify_console_raw_draft,
    unescape_console_raw_chat_stash,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _seeded_prompt_history(*entries: str) -> PromptHistory:
    history = PromptHistory("/nonexistent/prompt_history.jsonl")
    history._entries = [{"input": text, "timestamp": 0.0} for text in entries]
    history._loaded = True
    return history


def test_draft_controller_has_zero_textual_imports() -> None:
    for rel_path in (
        "tldw_chatbook/UI/Console_Modules/draft_controller.py",
        "tldw_chatbook/UI/Console_Modules/deck_tray.py",
    ):
        tree = ast.parse((REPO_ROOT / rel_path).read_text(encoding="utf-8"))
        imported: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.append(node.module)
        assert not any(
            name == "textual" or name.startswith("textual.") for name in imported
        ), (rel_path, imported)

    # Importing draft_controller itself must pull in zero textual modules:
    # stub only UI/__init__.py (which runs package-wide widget shims) while
    # letting real tldw_chatbook, config, deck_tray, and Chat modules load.
    probe = (
        "import sys, types\n"
        "import tldw_chatbook\n"
        "for pkg_name, pkg_path in [\n"
        "    ('tldw_chatbook.UI', 'tldw_chatbook/UI'),\n"
        "    ('tldw_chatbook.UI.Console_Modules', 'tldw_chatbook/UI/Console_Modules'),\n"
        "]:\n"
        "    mod = types.ModuleType(pkg_name)\n"
        "    mod.__path__ = [pkg_path]\n"
        "    sys.modules[pkg_name] = mod\n"
        "import tldw_chatbook.UI.Console_Modules.draft_controller as dc\n"
        "loaded = [m for m in sys.modules if m == 'textual' or m.startswith('textual.')]\n"
        "assert not loaded, loaded\n"
        "assert dc.ConsoleDraftController is not None\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=REPO_ROOT,
        env={**os.environ, "TLDW_TEST_MODE": "1"},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_canonical_domain_types_reexported_identically_from_composer_bar() -> None:
    from tldw_chatbook.Widgets.Console import console_composer_bar as bar

    assert bar.DraftSegmentOrigin is DraftSegmentOrigin
    assert bar.DraftSelection is DraftSelection
    assert bar.ComposerTransactionValidationError is ComposerTransactionValidationError
    assert bar.ComposerDraftSegmentSnapshot is ComposerDraftSegmentSnapshot
    assert bar.ComposerDraftSnapshot is ComposerDraftSnapshot
    assert bar.ComposerModelProjection is ComposerModelProjection
    assert bar._snapshot_fingerprint is _snapshot_fingerprint
    assert bar._projection_fingerprint is _projection_fingerprint
    assert bar._DraftSegment is _DraftSegment
    assert bar.ConsoleDraftStash is ConsoleDraftStash
    assert bar.ConsoleRawDraft is ConsoleRawDraft
    assert bar.classify_console_raw_draft is classify_console_raw_draft
    assert bar.unescape_console_raw_chat_stash is unescape_console_raw_chat_stash
    assert bar._DraftHistorySnapshot is _DraftHistorySnapshot
    assert bar._HistoryStack is _HistoryStack
    assert bar.ConsoleComposerUndoHistory is ConsoleComposerUndoHistory
    assert bar.ComposerTransactionCheckpoint is ComposerTransactionCheckpoint


def test_raw_cli_provenance_requires_typed_bang_space_never_paste_load_or_history() -> None:
    ctrl = ConsoleDraftController(history=["! echo from-history"])

    # Paste must never arm Raw CLI
    ctrl.apply_text_edit("! ls", (0, 4), from_paste=True)
    stash = ctrl.capture_stash()
    assert stash.raw_cli_prefix_typed is False
    assert classify_console_raw_draft(stash) == ConsoleRawDraft("chat", "! ls")

    # Programmatic load must never arm Raw CLI unless explicitly passed trusted flag
    ctrl.load_text("! ls")
    assert ctrl.raw_cli_prefix_typed is False
    assert ctrl.capture_stash().raw_cli_prefix_typed is False

    # Passing raw_cli_prefix_typed=True only holds when text starts with "! "
    ctrl.load_text("hello", raw_cli_prefix_typed=True)
    assert ctrl.raw_cli_prefix_typed is False
    ctrl.load_text("! ls", raw_cli_prefix_typed=True)
    assert ctrl.raw_cli_prefix_typed is True

    # History recall of "! ..." must never arm Raw CLI
    ctrl.load_text("")
    recalled = ctrl.recall_history(-1, multiline=False, explicit_chord=False, current_cursor=(0, 0))
    assert recalled is not None and recalled.text == "! echo from-history"
    assert ctrl.raw_cli_prefix_typed is False
    assert ctrl.capture_stash().raw_cli_prefix_typed is False

    # Physical typing "!" then " " at (0, 0..1) arms Raw CLI
    ctrl.load_text("")
    ctrl.apply_text_edit("!", (0, 1), typed_key="!")
    assert ctrl.raw_cli_prefix_typed is False
    ctrl.apply_text_edit("! ", (0, 2), typed_key="space")
    assert ctrl.raw_cli_prefix_typed is True
    ctrl.apply_text_edit("! ls", (0, 4), typed_key="s")
    stash = ctrl.capture_stash()
    assert stash.raw_cli_prefix_typed is True
    assert classify_console_raw_draft(stash) == ConsoleRawDraft("raw", "ls")

    # Pasting command arguments after an already-armed "! " keeps trust
    ctrl.apply_text_edit("! ls -la", (0, 8), from_paste=True)
    assert ctrl.raw_cli_prefix_typed is True

    # Pasting at column 1 inside "! " clears trust
    ctrl.apply_text_edit("!  ls -la", (0, 2), from_paste=True)
    assert ctrl.raw_cli_prefix_typed is False


def test_raw_cli_provenance_clears_on_prefix_edit_or_interrupted_stage_one() -> None:
    ctrl = ConsoleDraftController()

    # Stage 1 interrupted by non-space key
    ctrl.apply_text_edit("!", (0, 1), typed_key="exclamation_mark")
    ctrl.apply_text_edit("!x", (0, 2), typed_key="x")
    ctrl.apply_text_edit("!", (0, 1), typed_key="backspace")
    ctrl.apply_text_edit("! ", (0, 2), typed_key=" ")
    assert ctrl.raw_cli_prefix_typed is False

    # Missing typed_key cannot arm stage 1
    ctrl.load_text("")
    ctrl.apply_text_edit("!", (0, 1))
    ctrl.apply_text_edit("! ", (0, 2), typed_key="space")
    assert ctrl.raw_cli_prefix_typed is False

    # Armed prefix cleared immediately when editing away "! "
    ctrl.load_text("")
    ctrl.apply_text_edit("!", (0, 1), typed_key="exclamation_mark")
    ctrl.apply_text_edit("! ", (0, 2), typed_key=" ")
    assert ctrl.raw_cli_prefix_typed is True
    ctrl.apply_text_edit("!", (0, 1), typed_key="backspace")
    assert ctrl.raw_cli_prefix_typed is False

    # Escaped chat draft "\! ls" classifies as escaped_chat and unescapes cleanly
    ctrl.load_text("")
    ctrl.apply_text_edit(r"\! ls", (0, 5), typed_key="s")
    escaped_stash = ctrl.capture_stash()
    classified = classify_console_raw_draft(escaped_stash)
    assert classified == ConsoleRawDraft("escaped_chat", "! ls")
    unescaped = unescape_console_raw_chat_stash(escaped_stash)
    assert unescaped.text == "! ls"
    assert unescaped.raw_cli_prefix_typed is False
    assert unescaped.escape_removed is True


def test_multiline_draft_is_not_clobbered_by_plain_up_but_alt_up_recalls_and_restores() -> None:
    ctrl = ConsoleDraftController(history=["older prompt", "previous prompt"])
    chip = ctrl.stage_paste_or_file("attached payload", origin="paste", label="snippet")
    ctrl.load_text(
        "line one\nline two\nline three",
        cursor_loc=(0, 3),
        paste_chips=(chip,),
    )
    serial_before = ctrl.edit_serial

    # Plain Up at row 0 of multiline draft must NOT replace draft
    assert (
        ctrl.recall_history(-1, multiline=True, explicit_chord=False, current_cursor=(0, 3))
        is None
    )
    assert ctrl.text == "line one\nline two\nline three"
    assert ctrl.paste_chips == (chip,)
    assert ctrl.edit_serial == serial_before

    # Explicit Alt+Up recalls previous prompt and stashes live draft + cursor + chips
    recalled = ctrl.recall_history(-1, multiline=True, explicit_chord=True, current_cursor=(0, 3))
    assert isinstance(recalled, HistoryRecallResult)
    assert recalled.text == "previous prompt"
    assert recalled.history_index == -1
    assert recalled.restored_live_draft is False
    assert recalled.paste_chips == ()

    older = ctrl.recall_history(-1, multiline=False, explicit_chord=True, current_cursor=recalled.cursor_loc)
    assert older is not None and older.text == "older prompt" and older.history_index == -2
    # Clamped at oldest entry
    assert ctrl.recall_history(-1, multiline=False, explicit_chord=True, current_cursor=older.cursor_loc) is None

    # Step forward to newer entry, then back to live draft
    newer = ctrl.recall_history(1, multiline=False, explicit_chord=True, current_cursor=older.cursor_loc)
    assert newer is not None and newer.text == "previous prompt" and newer.history_index == -1

    restored = ctrl.recall_history(1, multiline=True, explicit_chord=True, current_cursor=(0, 15))
    assert restored is not None
    assert restored.restored_live_draft is True
    assert restored.history_index == 0
    assert restored.text == "line one\nline two\nline three"
    assert restored.cursor_loc == (0, 3)
    assert restored.paste_chips == (chip,)

    # Down at index 0 is a no-op
    assert ctrl.recall_history(1, multiline=False, explicit_chord=True, current_cursor=(0, 3)) is None


def test_single_line_history_recall_works_with_prompt_history_and_plain_up() -> None:
    ctrl = ConsoleDraftController(history=_seeded_prompt_history("alpha", "beta"))
    ctrl.apply_text_edit("wip", (0, 3), typed_key="p")

    recalled = ctrl.recall_history(-1, multiline=False, explicit_chord=False, current_cursor=(0, 3))
    assert recalled is not None and recalled.text == "beta"

    restored = ctrl.recall_history(1, multiline=False, explicit_chord=False, current_cursor=recalled.cursor_loc)
    assert restored is not None
    assert restored.restored_live_draft is True
    assert restored.text == "wip"
    assert restored.cursor_loc == (0, 3)


def test_leading_newline_paste_chip_preserves_raw_bytes_and_round_trips_expand_remove_undo() -> None:
    ctrl = ConsoleDraftController(paste_collapse_threshold=50)
    assert ctrl.should_collapse_paste("short") is False
    assert ctrl.should_collapse_paste("\n" * 6) is True

    raw = "\n" + ("x" * 860)
    assert ctrl.should_collapse_paste(raw) is True
    chip = ctrl.stage_paste_or_file(raw, origin="paste")
    assert isinstance(chip, PasteChip)
    assert not chip.label.startswith("\n")
    assert not chip.label.startswith("\r")
    assert chip.payload == raw
    assert chip.char_count == len(raw)
    assert chip.line_count == 2
    assert ctrl.canonical_text() == raw
    assert ctrl.capture_stash().text == raw

    # Custom label strips leading newlines
    file_chip = ctrl.stage_paste_or_file("secret", origin="file", label="\r\nnotes.md\nextra")
    assert not file_chip.label.startswith(("\n", "\r"))
    assert "\n" not in file_chip.label and "\r" not in file_chip.label

    # Deck tray projection compatibility
    projections = ctrl.deck_tray_paste_chips()
    assert len(projections) == 2
    assert all(isinstance(p, PasteChipProjection) for p in projections)
    tray_state = derive_deck_tray_state(paste_chips=projections)
    assert tray_state.visible is True
    assert [item.kind for item in tray_state.items] == [
        DeckItemKind.PASTE_CHIP,
        DeckItemKind.PASTE_CHIP,
    ]

    # Remove & restore (Ctrl+Z undo) at original position
    removed = ctrl.remove_paste_chip(chip.chip_id)
    assert removed == chip
    assert ctrl.paste_chips == (file_chip,)
    assert ctrl.remove_paste_chip("nonexistent") is None
    restored = ctrl.restore_removed_paste_chip()
    assert restored == chip
    assert ctrl.paste_chips == (chip, file_chip)
    assert ctrl.restore_removed_paste_chip() is None

    # Expand latest chip (Ctrl+E) or specific chip_id
    expanded = ctrl.expand_paste_chip(chip.chip_id)
    assert expanded is not None
    new_text, expanded_chip = expanded
    assert expanded_chip == chip
    assert new_text == raw
    assert ctrl.text == raw
    assert ctrl.paste_chips == (file_chip,)


def test_anchored_paste_chip_canonical_assembly_and_stash_restore() -> None:
    ctrl = ConsoleDraftController()
    ctrl.apply_text_edit("hello world", (0, 11))
    anchored = ctrl.stage_paste_or_file("[MID]", origin="paste", insert_anchor=5)
    tail = ctrl.stage_paste_or_file("[TAIL]", origin="file", label="tail.txt", insert_anchor=None)

    assert ctrl.canonical_text() == "hello[MID] world[TAIL]"
    stash = ctrl.capture_stash()
    assert stash.text == "hello[MID] world[TAIL]"
    assert stash.has_paste is True
    assert [(s.origin, s.collapse_state) for s in stash.segments] == [
        ("literal", "literal"),
        ("paste", "collapsed"),
        ("literal", "literal"),
        ("inline_file", "collapsed"),
    ]

    # Restoring stash on a fresh controller reconstructs text and chips accurately
    fresh = ConsoleDraftController()
    fresh.restore_stash(stash)
    assert fresh.text == "hello world"
    assert fresh.canonical_text() == "hello[MID] world[TAIL]"
    assert len(fresh.paste_chips) == 2
    assert fresh.paste_chips[0].payload == "[MID]"
    assert fresh.paste_chips[1].origin == "file"
    assert fresh.paste_chips[1].label == "tail.txt"
    assert fresh.generation != stash.generation

    # Expand anchored chip splices at exact anchor
    expanded = ctrl.expand_paste_chip(anchored.chip_id)
    assert expanded is not None and expanded[0] == "hello[MID] world"
    assert ctrl.canonical_text() == "hello[MID] world[TAIL]"
    assert ctrl.paste_chips == (tail,)


def test_adr297_improvement_transaction_protects_file_chips_and_fails_closed() -> None:
    ctrl = ConsoleDraftController()
    ctrl.apply_text_edit("Draft tail", (0, 10))
    secret_body = "SECRET INLINE FILE BODY\nwith unicode: 雪"
    file_label = "📄 /private/customer-notes.md · 2 KB"
    ctrl.stage_paste_or_file(secret_body, origin="file", label=file_label, insert_anchor=6)

    snap = ctrl.capture_improvement_snapshot()
    proj = ctrl.project_for_model(snap)
    assert secret_body not in proj.text
    assert file_label not in proj.text
    assert len(proj.placeholder_ids) == 1
    token = proj.placeholder_ids[0]
    assert token in proj.text

    # Rewriting improvable spans rehydrates exact secret file body and updates editable text
    rewritten = proj.text.replace("Draft ", "Improved ").replace("tail", "concise tail")
    applied = ctrl.apply_improvement(
        expected_snapshot=snap,
        expected_projection=proj,
        improved_text=rewritten,
    )
    assert isinstance(applied, ComposerDraftSnapshot)
    assert ctrl.canonical_text() == rewritten.replace(token, secret_body)
    assert "Improved " in ctrl.text and "concise tail" in ctrl.text
    assert secret_body not in ctrl.text
    assert len(ctrl.paste_chips) == 1
    assert ctrl.paste_chips[0].origin == "file"
    assert ctrl.paste_chips[0].payload == secret_body
    assert ctrl.improvement_undo_available is True

    # Stale snapshot (after apply bumped edit_serial & generation) fails closed
    with pytest.raises(ComposerTransactionValidationError, match="stale"):
        ctrl.apply_improvement(
            expected_snapshot=snap,
            expected_projection=proj,
            improved_text=rewritten,
        )

    # Undo restores exact pre-improvement state
    restored = ctrl.undo_improvement()
    assert restored is not None
    assert ctrl.text == "Draft tail"
    assert ctrl.canonical_text() == "Draft " + secret_body + "tail"
    assert ctrl.edit_serial == snap.edit_serial
    assert ctrl.improvement_undo_available is False
    assert ctrl.undo_improvement() is None

    # Re-project and verify tampered placeholders fail closed without mutation
    snap2 = ctrl.capture_improvement_snapshot()
    proj2 = ctrl.project_for_model(snap2)
    tok2 = proj2.placeholder_ids[0]
    for tampered in (
        proj2.text.replace(tok2, ""),
        proj2.text.replace(tok2, tok2 + tok2),
        proj2.text.replace(tok2, tok2[:-2] + "x]]"),
        proj2.text + " [[TLDW_PROTECTED:forged]]",
    ):
        with pytest.raises(ComposerTransactionValidationError, match="placeholder"):
            ctrl.apply_improvement(
                expected_snapshot=snap2,
                expected_projection=proj2,
                improved_text=tampered,
            )
    assert ctrl.capture_improvement_snapshot() == snap2

    # Forged projection fingerprint fails closed
    bad_proj = dataclasses.replace(proj2, fingerprint="0" * 64)
    with pytest.raises(ComposerTransactionValidationError, match="fingerprint"):
        ctrl.apply_improvement(
            expected_snapshot=snap2,
            expected_projection=bad_proj,
            improved_text=proj2.text.replace("Draft", "New"),
        )

    # Same-text load_text invalidates snapshot by generation, and foreign controller rejects too
    ctrl.load_text(ctrl.text, paste_chips=ctrl.paste_chips)
    with pytest.raises(ComposerTransactionValidationError, match="stale"):
        ctrl.apply_improvement(
            expected_snapshot=snap2,
            expected_projection=proj2,
            improved_text=proj2.text.replace("Draft", "New"),
        )

    other = ConsoleDraftController()
    other.apply_text_edit("same", (0, 4))
    other_snap = other.capture_improvement_snapshot()
    other_proj = other.project_for_model(other_snap)
    twin = ConsoleDraftController()
    twin.apply_text_edit("same", (0, 4))
    with pytest.raises(ComposerTransactionValidationError, match="stale"):
        twin.apply_improvement(
            expected_snapshot=other_snap,
            expected_projection=other_proj,
            improved_text="changed",
        )


def test_ghost_suffix_contract() -> None:
    ctrl = ConsoleDraftController(history=["fix the bug", "find it", "fix the tests", "! ls -la", "/help me"])
    assert ctrl.ghost_suffix("", cursor_at_end=True) == ""
    assert ctrl.ghost_suffix("fi", cursor_at_end=True) == "x the tests"
    assert ctrl.ghost_suffix("fin", cursor_at_end=True) == "d it"
    assert ctrl.ghost_suffix("fix the tests", cursor_at_end=True) == ""
    assert ctrl.ghost_suffix("fi", cursor_at_end=False) == ""
    assert ctrl.ghost_suffix("line1\nfi", cursor_at_end=True) == ""
    assert ctrl.ghost_suffix("/he", cursor_at_end=True) == ""
    assert ctrl.ghost_suffix("! ", cursor_at_end=True) == ""
    assert ctrl.ghost_suffix("! l", cursor_at_end=True) == ""

    # Raw CLI armed state suppresses implicit ghost_suffix() while explicit current_text checks prefix itself
    ctrl.apply_text_edit("!", (0, 1), typed_key="!")
    ctrl.apply_text_edit("! ", (0, 2), typed_key="space")
    ctrl.apply_text_edit("! l", (0, 3), typed_key="l")
    assert ctrl.raw_cli_prefix_typed is True
    assert ctrl.ghost_suffix() == ""
    assert ctrl.ghost_suffix("fi", cursor_at_end=True) == "x the tests"

    # Staged PasteChips (paste or file) always suppress ghost_suffix()
    ctrl.load_text("fi", cursor_loc=(0, 2))
    assert ctrl.ghost_suffix() == "x the tests"
    chip = ctrl.stage_paste_or_file("BIG PASTE PAYLOAD", origin="paste", insert_anchor=2)
    assert ctrl.ghost_suffix() == ""
    assert ctrl.ghost_suffix("fi", cursor_at_end=True) == ""
    assert ctrl.remove_paste_chip(chip.chip_id) == chip
    assert ctrl.ghost_suffix() == "x the tests"

    ctrl.stage_paste_or_file("SECRET FILE", origin="file", label="secret.txt", insert_anchor=0)
    assert ctrl.ghost_suffix() == ""
    assert ctrl.ghost_suffix("fi", cursor_at_end=True) == ""


def _arm_raw_cli(ctrl: ConsoleDraftController, suffix: str = "") -> None:
    ctrl.load_text("")
    ctrl.apply_text_edit("!", (0, 1), typed_key="!")
    ctrl.apply_text_edit("! ", (0, 2), typed_key="space")
    if suffix:
        text = "! "
        for ch in suffix:
            text += ch
            ctrl.apply_text_edit(text, (0, len(text)), typed_key=ch)


def test_raw_cli_rejects_ambiguous_same_length_paste_overwrite_and_bang_bang_edits() -> None:
    ctrl = ConsoleDraftController()

    # Overwriting "! ls" via paste without replaces_selection=True must clear trust
    _arm_raw_cli(ctrl, "ls")
    assert ctrl.raw_cli_prefix_typed is True
    ctrl.apply_text_edit("! rm -rf /", (0, 10), from_paste=True)
    assert ctrl.raw_cli_prefix_typed is False
    assert ctrl.capture_stash().raw_cli_prefix_typed is False

    # Same-length overwrite "! ls" -> "! rm" must clear trust
    _arm_raw_cli(ctrl, "ls")
    ctrl.apply_text_edit("! rm", (0, 4))
    assert ctrl.raw_cli_prefix_typed is False

    # Shrinking paste "! ls -la" -> "! x" must clear trust
    _arm_raw_cli(ctrl, "ls -la")
    ctrl.apply_text_edit("! x", (0, 3), from_paste=True)
    assert ctrl.raw_cli_prefix_typed is False

    # Pasting "! " at column 0 of "! foo" must clear trust regardless of reported cursor
    _arm_raw_cli(ctrl, "foo")
    ctrl.apply_text_edit("! ! foo", (0, 2), from_paste=True)
    assert ctrl.raw_cli_prefix_typed is False

    _arm_raw_cli(ctrl, "foo")
    ctrl.apply_text_edit("! ! foo", (0, 7), from_paste=True)
    assert ctrl.raw_cli_prefix_typed is False

    # Deleting "! " from "! ! foo" -> "! foo" at col 0 or via ambiguous/paste edit clears trust
    _arm_raw_cli(ctrl, "! foo")
    ctrl.apply_text_edit("! foo", (0, 0), typed_key="delete")
    assert ctrl.raw_cli_prefix_typed is False

    _arm_raw_cli(ctrl, "! foo")
    ctrl.apply_text_edit("! foo", (0, 5), typed_key="backspace")
    assert ctrl.raw_cli_prefix_typed is False

    _arm_raw_cli(ctrl, "! foo")
    ctrl.apply_text_edit("! foo", (0, 2), from_paste=True)
    assert ctrl.raw_cli_prefix_typed is False

    # Positive controls: single post-prefix Backspace and Delete still preserve trust
    _arm_raw_cli(ctrl, "ls -la")
    ctrl.apply_text_edit("! ls -l", (0, 7), typed_key="backspace")
    assert ctrl.raw_cli_prefix_typed is True
    ctrl.apply_text_edit("! ls l", (0, 5), typed_key="delete")
    assert ctrl.raw_cli_prefix_typed is True


def test_raw_cli_blocks_pre_prefix_paste_chips() -> None:
    ctrl = ConsoleDraftController()

    # Exploit A: type "! " then stage a chip at insert_anchor=0
    _arm_raw_cli(ctrl)
    assert ctrl.raw_cli_prefix_typed is True
    evil_chip = ctrl.stage_paste_or_file("! rm -rf /\n", origin="paste", insert_anchor=0)
    assert ctrl.raw_cli_prefix_typed is False
    assert ctrl.capture_stash().raw_cli_prefix_typed is False
    assert ctrl.canonical_text().startswith("! rm -rf /")
    # Removing the pre-prefix chip must not silently resurrect cleared trust
    assert ctrl.remove_paste_chip(evil_chip.chip_id) == evil_chip
    assert ctrl.raw_cli_prefix_typed is False

    # Restoring a removed chip whose anchor is < 2 must also fail closed
    _arm_raw_cli(ctrl)
    ctrl.stage_paste_or_file("arg", origin="paste", insert_anchor=2)
    assert ctrl.raw_cli_prefix_typed is True
    pre_chip = PasteChip(
        chip_id="chip-pre",
        label="pre",
        payload="prefix",
        char_count=6,
        line_count=1,
        origin="paste",
        insert_anchor=0,
    )
    ctrl.load_text("! ", paste_chips=(pre_chip,), raw_cli_prefix_typed=True)
    assert ctrl.raw_cli_prefix_typed is False
    _arm_raw_cli(ctrl)
    ctrl._removed_chip_undo = (0, pre_chip)  # simulate undo slot targeting anchor 0
    assert ctrl.restore_removed_paste_chip() == pre_chip
    assert ctrl.raw_cli_prefix_typed is False

    # Exploit B: stage chip on empty draft (anchored at 0 or None), then type "!" and " "
    for anchor in (0, None):
        ctrl.load_text("")
        ctrl.stage_paste_or_file("prefix", origin="paste", insert_anchor=anchor)
        ctrl.apply_text_edit("!", (0, 1), typed_key="!")
        ctrl.apply_text_edit("! ", (0, 2), typed_key="space")
        assert ctrl.raw_cli_prefix_typed is False
        assert ctrl.capture_stash().raw_cli_prefix_typed is False

    # restore_stash must reject crafted stashes whose leading content is a collapsed paste chip
    crafted_stash = ConsoleDraftStash(
        segments=[
            _DraftSegment("! rm ", origin="paste", collapse_state="collapsed"),
            _DraftSegment("! ls", origin="literal", collapse_state="literal"),
        ],
        text="! rm ! ls",
        has_paste=True,
        raw_cli_prefix_typed=True,
    )
    ctrl.restore_stash(crafted_stash)
    assert ctrl.raw_cli_prefix_typed is False
    assert ctrl.capture_stash().raw_cli_prefix_typed is False

    # Positive control: chip staged strictly after "! " keeps trust across stash/restore
    _arm_raw_cli(ctrl)
    ctrl.stage_paste_or_file("echo safe", origin="paste", insert_anchor=2)
    assert ctrl.raw_cli_prefix_typed is True
    trusted_stash = ctrl.capture_stash()
    assert trusted_stash.raw_cli_prefix_typed is True
    assert trusted_stash.text == "! echo safe"
    restored_ctrl = ConsoleDraftController()
    restored_ctrl.restore_stash(trusted_stash)
    assert restored_ctrl.raw_cli_prefix_typed is True


def test_apply_improvement_preserves_nonempty_file_chip_after_empty_file_chip() -> None:
    ctrl = ConsoleDraftController()
    ctrl.apply_text_edit("Prefix ", (0, 7))
    ctrl.stage_paste_or_file("PASTED BODY", origin="paste", label="pasted")
    ctrl.stage_paste_or_file("", origin="file", label="empty.txt")
    secret_payload = "CONFIDENTIAL INLINE FILE CONTENT"
    ctrl.stage_paste_or_file(secret_payload, origin="file", label="secret.txt")

    snap = ctrl.capture_improvement_snapshot()
    proj = ctrl.project_for_model(snap)
    assert secret_payload not in proj.text
    assert len(proj.placeholder_ids) == 1
    token = proj.placeholder_ids[0]
    assert token in proj.text

    rewritten = proj.text.replace("PASTED BODY", "IMPROVED PASTE")
    assert token in rewritten
    ctrl.apply_improvement(
        expected_snapshot=snap,
        expected_projection=proj,
        improved_text=rewritten,
    )
    assert ctrl.canonical_text() == "Prefix IMPROVED PASTE" + secret_payload
    assert secret_payload not in ctrl.text
    assert len(ctrl.paste_chips) == 1
    assert ctrl.paste_chips[0].origin == "file"
    assert ctrl.paste_chips[0].label == "secret.txt"
    assert ctrl.paste_chips[0].payload == secret_payload

    # Undo still restores exact pre-improvement text + all 3 chips
    ctrl.undo_improvement()
    assert ctrl.canonical_text() == "Prefix PASTED BODY" + secret_payload
    assert len(ctrl.paste_chips) == 3


def test_apply_improvement_reports_staleness_before_hmac_check_for_foreign_file_chip() -> None:
    other = ConsoleDraftController()
    other.apply_text_edit("Inspect ", (0, 8))
    other.stage_paste_or_file("SECRET FILE BYTES", origin="file", label="secret.txt")
    other_snap = other.capture_improvement_snapshot()
    other_proj = other.project_for_model(other_snap)

    # Identical content/chips in twin controller, still fails closed with stale error (not HMAC error)
    twin = ConsoleDraftController()
    twin.apply_text_edit("Inspect ", (0, 8))
    twin.stage_paste_or_file("SECRET FILE BYTES", origin="file", label="secret.txt")
    with pytest.raises(ComposerTransactionValidationError, match="stale"):
        twin.apply_improvement(
            expected_snapshot=other_snap,
            expected_projection=other_proj,
            improved_text=other_proj.text.replace("Inspect", "Review"),
        )


def test_controller_snapshot_honors_explicit_cursor_index_across_chip_boundary() -> None:
    ctrl = ConsoleDraftController()
    ctrl.apply_text_edit("hello world", (0, 6))
    ctrl.stage_paste_or_file("CHIP_BODY", origin="paste", insert_anchor=6)

    # Explicit cursor_index=6 sits left of chip while _canonical_cursor_index() snaps right (15)
    left_snap = ctrl.capture_improvement_snapshot(cursor_index=6)
    assert left_snap.cursor_index == 6
    assert ctrl.capture_improvement_snapshot(cursor_index=999).cursor_index == len(
        ctrl.canonical_text()
    )
    with pytest.raises(ComposerTransactionValidationError):
        ctrl.capture_improvement_snapshot(cursor_index=True)  # type: ignore[arg-type]

    # Moving across the chip boundary invalidates staleness on apply & replace
    proj = ctrl.project_for_model(left_snap, request_nonce="cursor-side-1")
    with pytest.raises(ComposerTransactionValidationError, match="stale"):
        ctrl.apply_improvement(
            expected_snapshot=left_snap,
            expected_projection=proj,
            improved_text=proj.text.replace("hello", "hi"),
            current_cursor_index=15,
        )
    with pytest.raises(ComposerTransactionValidationError, match="stale"):
        ctrl.replace_snapshot_as_paste(left_snap, "replacement", current_cursor_index=15)

    # Matching current_cursor_index succeeds, and undo_improvement preserves exact left cursor_index
    applied = ctrl.apply_improvement(
        expected_snapshot=left_snap,
        expected_projection=proj,
        improved_text=proj.text.replace("hello", "hi"),
        current_cursor_index=6,
    )
    assert applied.cursor_index == len(ctrl.canonical_text())
    undone = ctrl.undo_improvement()
    assert undone is not None
    assert undone.cursor_index == 6
