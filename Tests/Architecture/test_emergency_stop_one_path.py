"""TASK-33620.1.12: every emergency-stop reader and writer shares one path.

``emergency_stop.resolved_emergency_stop_path()`` resolves the stop's file once
per set of inputs and every reader and writer goes through it, so they all
read and write the same file even after a data-folder move the cache key
cannot see. A site that resolves ``default_emergency_stop_path()`` itself can
read a different file from the rest, and a stop written there would not hold
for them.
"""

from __future__ import annotations

import ast
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[2] / "tldw_chatbook"
OWNER = PACKAGE / "emergency_stop.py"
#: Sites that must resolve fresh, and why.
FRESH = {
    # Its guarded config read is refused while a native backup intent is
    # pending, and that refusal holds dispatch
    # (Tests/Backup_Recovery/test_scheduler_native_pause_intent.py); the cached
    # path would skip it. TASK-33620.1.22 tracks the reader/writer agreement.
    PACKAGE / "Scheduling" / "scheduler" / "loop.py",
}


def _callers() -> list[str]:
    found = []
    for path in sorted(PACKAGE.rglob("*.py")):
        if path == OWNER or path in FRESH:
            continue
        text = path.read_text(encoding="utf-8")
        if "default_emergency_stop_path" not in text:
            continue
        for node in ast.walk(ast.parse(text)):
            name = (
                node.id
                if isinstance(node, ast.Name)
                else node.attr
                if isinstance(node, ast.Attribute)
                else node.name
                if isinstance(node, ast.alias)
                else None
            )
            if name == "default_emergency_stop_path":
                found.append(f"{path.relative_to(PACKAGE.parent)}:{node.lineno}")
    return found


def test_only_the_stop_module_resolves_the_default_path():
    assert _callers() == [], (
        "resolve the stop's path through "
        "emergency_stop.resolved_emergency_stop_path() so every reader and "
        "writer shares one file"
    )
