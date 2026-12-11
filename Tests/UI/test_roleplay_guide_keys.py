"""The Roleplay guide's key table is the key projection's (frame slice B3, RC-9).

Spec 5.8: the table between the ``roleplay-keys`` markers in
``Docs/User_Guide/roleplay-chat-dictionaries.md`` is generated from
``roleplay_frame_state.guide_key_rows()``, and every key F1 names in any B3
focus context has a row there, so a later key change that skips the guide
fails here. The guide also stops documenting the retired screen-level
Ctrl+Enter: the four Roleplay pages name it only for Run preview.

Pure: reads the pages and the projection; mounts nothing. Regenerate the
table with:

    python -c "from tldw_chatbook.UI.Persona_Modules.roleplay_frame_state import guide_key_rows as g; print('| Key | Action |'); print('|---|---|'); [print(f'| {k} | {a} |') for k, a in g()]"
"""

from __future__ import annotations

import contextlib
import io
import re
from pathlib import Path

import pytest

import tldw_chatbook.app  # noqa: F401  -- collection-time import (lessons-testing-evidence: Tests/UI RecoveryRequired at setup)
import tldw_chatbook.UI.Persona_Modules.roleplay_frame_state as fs
from Tests.UI.test_roleplay_frame_state import _SWEEP_STATES, CLASSIFIED, WHERE

GUIDE = Path(__file__).resolve().parents[2] / "Docs" / "User_Guide"
PAGE = GUIDE / "roleplay-chat-dictionaries.md"
#: The four Roleplay pages (spec 5.8).
PAGES = (
    PAGE,
    GUIDE / "roleplay-chat-dictionaries" / "characters-and-personas.md",
    GUIDE / "roleplay-chat-dictionaries" / "chat-dictionaries.md",
    GUIDE / "roleplay-chat-dictionaries" / "lore-books.md",
)
BEGIN = "<!-- roleplay-keys:begin -->"
END = "<!-- roleplay-keys:end -->"
#: Spec 5.8's "switched off" wording, from B3 until B5b-2 hides the buttons.
SWITCHED_OFF = (
    "Ctrl+Enter no longer sends to a Console draft: the staged card never "
    "reached the model. Use Chat now."
)
#: The Try-it samples' own Ctrl+Enter, the one that survives (G9c): a page
#: names it with Run preview or the preview's name.
RUN_PREVIEW = ("run preview", "substitution preview", "injection preview")
#: A Markdown list item starts a sentence of its own.
_LIST_ITEM = re.compile(r"\s*(?:[-*]|\d+\.)\s")
#: The editor states that put ``ctrl+s save`` in the footer and F1, beside
#: the footer sweep's states.
_SAVE_STATES = (
    {"editing": "character", "save_buttons": {"personas-char-editor-save": True}},
    {"editing": "persona", "save_buttons": {"personas-editor-save": True}},
)


def _marker_block(page: Path) -> str:
    """The text between the ``roleplay-keys`` markers."""
    text = page.read_text(encoding="utf-8")
    assert text.count(BEGIN) == 1 and text.count(END) == 1, "the markers"
    return text.split(BEGIN, 1)[1].split(END, 1)[0]


def _table_rows(page: Path) -> tuple[tuple[str, str], ...]:
    """The ``| key | action |`` rows between the markers, header left out."""
    rows = []
    for line in _marker_block(page).splitlines():
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if cells == ["Key", "Action"] or set("".join(cells)) <= {"-", ":"}:
            continue
        assert len(cells) == 2, line
        rows.append((cells[0], cells[1]))
    return tuple(rows)


def _guide_rows_for(f1_keys: str) -> tuple[tuple[str, str], ...]:
    """The guide rows that document a key F1 names (none: undocumented)."""
    if f1_keys in fs.GUIDE_FOCUS_ROWS:
        return (fs.GUIDE_FOCUS_ROWS[f1_keys],)
    for row in fs.KEY_TABLE:
        if f1_keys == row.chip or f1_keys in {keys for keys, _ in row.help}:
            return row.guide
    return ()


def test_the_guide_key_table_equals_the_projection():
    """RC-9: the table is generated, never typed; its rows are the
    projection's, in F1's group order, and none is a fallback (a key-table
    row added without its guide text)."""
    rows = fs.guide_key_rows()
    assert _table_rows(PAGE) == rows
    assert all(row.guide for row in fs.KEY_TABLE), "a key-table row has no guide text"
    assert len(set(rows)) == len(rows)
    assert not [cell for row in rows for cell in row if "|" in cell]


def _regenerated_table() -> list[str]:
    """What this module docstring's regenerate command prints, run here."""
    (command,) = re.findall(r'python -c "(.+)"', __doc__ or "")
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        exec(command, {})
    return printed.getvalue().splitlines()


def test_the_marker_block_is_the_regenerate_commands_output():
    """RC-9, whole block: the lines between the markers are exactly what the
    docstring's command prints, the header and separator included, so a
    dropped separator (the table stops rendering) or a line typed between
    the markers fails, which the row comparison above skips."""
    lines = [line for line in _marker_block(PAGE).splitlines() if line.strip()]
    assert lines == _regenerated_table()
    assert lines[:2] == ["| Key | Action |", "|---|---|"]


@pytest.mark.parametrize(
    "state", [*_SWEEP_STATES, *_SAVE_STATES], ids=lambda state: ",".join(state)
)
def test_every_f1_row_of_every_b3_context_is_in_the_guide(state):
    """I4: F1 lists the keys that act where it opens (spec 4.9); each of them, in
    every control and state the footer sweep reads, has its row in the
    guide's table."""
    table = set(_table_rows(PAGE))
    seen = set()
    for control, (_, widget_id, where, role) in CLASSIFIED.items():
        focus = fs.FocusFacts(widget_id, WHERE[where], role, "Edit")
        ctx = fs.focus_context(focus, fs.KeyLayout())
        help_state = fs.help_state(ctx, focus, fs.KeyState(**state))
        for _, rows in help_state.groups:
            for keys, _what in rows:
                documented = _guide_rows_for(keys)
                assert documented, (control, keys)
                assert set(documented) <= table, (control, keys)
                seen.add(keys)
    assert {"enter", "esc", "/"} <= seen  # the sweep reads F1, not nothing


def _sentences(text: str) -> list[str]:
    """The page as table rows and prose sentences (lines joined); each list
    item is its own unit, so one item's wording never covers the next's."""
    units: list[str] = []
    for block in re.split(r"\n\s*\n", text):
        lines = block.splitlines()
        if lines and all(line.lstrip().startswith("|") for line in lines):
            units += lines
            continue
        items: list[list[str]] = []
        for line in lines:
            if not items or _LIST_ITEM.match(line):
                items.append([])
            items[-1].append(line.strip())
        for item in items:
            units += re.split(r"(?<=[.!?])\s+(?=[A-Z*(\"])", " ".join(item))
    return units


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.name)
def test_the_guide_documents_ctrl_enter_only_for_run_preview(page):
    """G9c: the screen-level Ctrl+Enter is retired, so a page names it only
    for the Try-it samples' Run preview (by that name or the preview's own:
    a sentence that only says "preview" is not enough), or to say it is
    switched off."""
    text = page.read_text(encoding="utf-8")
    mentions = [unit for unit in _sentences(text) if "ctrl+enter" in unit.lower()]
    stale = [
        unit
        for unit in mentions
        if not any(words in unit.lower() for words in RUN_PREVIEW)
        and " ".join(unit.split()) not in SWITCHED_OFF
    ]
    assert not stale, stale
    if page == PAGE:
        assert SWITCHED_OFF in " ".join(text.split())
