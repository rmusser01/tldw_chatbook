"""TASK-25825 / ADR-376 Task 9: command-drawer rows stay 1-row dense and left-aligned.

The anchored ConsoleCommandDrawer rows must keep compact 1-row height,
left-aligned labels, and zero trailing margin in the app stylesheet.
"""

from __future__ import annotations

import re
from pathlib import Path

_SHEET = Path("tldw_chatbook/css/features/_console_popovers.tcss")


def _rule(selector: str) -> str:
    match = re.search(
        rf"{re.escape(selector)}\s*\{{([^}}]*)\}}", _SHEET.read_text(), re.S
    )
    assert match, f"{selector} must be declared in the app stylesheet"
    return match.group(1)


def test_menu_rows_are_left_aligned() -> None:
    assert "text-align: left" in _rule(".console-command-drawer-row")
    assert "text-align: left" in _rule(".console-command-drawer-label")


def test_menu_rows_do_not_carry_a_trailing_gap() -> None:
    """Compact drawer rows carry 1-row height and zero vertical gap."""
    body = _rule(".console-command-drawer-row")
    margin = re.search(r"margin:\s*([^;]+);", body)
    assert margin, "the row rule must state its margin explicitly"
    assert margin.group(1).strip() == "$ds-space-0", (
        f"rows should not add a trailing gap, got margin: {margin.group(1)}"
    )
    height = re.search(r"(?<![a-z-])height:\s*([^;]+);", body)
    assert height and height.group(1).strip() == "$ds-control-height-compact"
