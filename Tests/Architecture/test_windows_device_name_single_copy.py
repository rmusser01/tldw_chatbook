"""The Windows device-name list has one copy in the package (TASK-46333).

A dozen modules each kept their own, and they disagreed: some missed
``CONIN$``, the superscript ports, or a space before the extension. A new copy
fails here; call ``Utils.path_validation.is_windows_device_name`` instead.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[2] / "tldw_chatbook"
OWNER = "Utils/path_validation.py"
#: Generated from the owner; ``Tests/Tools/test_remote_worker_bundle.py``
#: proves it matches.
GENERATED = "Tools/remote_worker_bundle.py"

# Every copy found had PRN, and nothing else in the package says it.
_MARKER = re.compile(r"(?<![a-z0-9])prn(?![a-z0-9])", re.IGNORECASE)


def device_list_lines(source: str) -> list[int]:
    """Return the lines whose string literals (docstrings aside) name PRN."""
    if _MARKER.search(source) is None:
        return []
    tree = ast.parse(source)
    prose = {
        id(node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
    }
    return sorted(
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, (str, bytes))
        and id(node) not in prose
        and _MARKER.search(
            node.value if isinstance(node.value, str) else node.value.decode("latin-1")
        )
    )


def test_only_the_shared_rule_lists_the_device_names():
    found = {}
    for path in PACKAGE.rglob("*.py"):
        lines = device_list_lines(path.read_text(encoding="utf-8-sig"))
        if lines:
            found[path.relative_to(PACKAGE).as_posix()] = lines
    assert found.pop(OWNER, None), "the shared rule moved: update OWNER"
    found.pop(GENERATED, None)
    assert not found, (
        "private Windows device-name list; call "
        f"Utils.path_validation.is_windows_device_name instead: {found}"
    )


@pytest.mark.parametrize(
    "copy",
    [
        'NAMES = {"CON", "PRN", "AUX"}',
        'NAMES = frozenset({"con", "prn"})',
        'R = re.compile(r"^(CON|PRN|AUX|NUL|COM[1-9])")',
        'NAMES = "con prn aux nul".split()',
        'NAMES = (b"CON", b"PRN")',
    ],
)
def test_the_guard_sees_each_shape_a_copy_has_taken(copy):
    assert device_list_lines(copy) == [1]


def test_the_guard_ignores_prose_and_longer_words():
    source = '"""CON, PRN and AUX are devices."""\n# PRN\nX = "uprn prnt"\n'
    assert device_list_lines(source) == []
