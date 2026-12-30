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

#: One literal naming PRN is a copy: no other Python string in the package
#: says it. A regex may write ``\\b`` right before the word.
_MARKER = re.compile(r"(?:(?<![a-z0-9])|(?<=\\b))prn(?![a-z0-9])", re.IGNORECASE)
#: A list without PRN still spells at least two of the other names.
_OTHER_STEMS = frozenset({"con", "aux", "nul", "conin$", "conout$"})
_OTHER_WORD = re.compile(
    r"(?:(?<![a-z0-9])|(?<=\\b))(con|aux|nul)(?![a-z0-9])", re.IGNORECASE
)
_WORTH_PARSING = re.compile(
    rb"prn|isreserved|is_reserved\(|(?:con|aux|nul|conin\$|conout\$)(?![a-z0-9])",
    re.IGNORECASE,
)


def device_list_lines(source: str) -> list[int]:
    """Return the lines that spell a device list or ask the standard library.

    Args:
        source: Python source text.

    Returns:
        Lines whose literals (docstrings aside) name PRN, or two or more
        other device names in one string or as separate strings, and lines
        that use ``ntpath.isreserved`` or call a path's ``is_reserved()``.
    """
    if _WORTH_PARSING.search(source.encode("utf-8")) is None:
        return []
    tree = ast.parse(source)
    prose = {
        id(node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
    }
    lines: set[int] = set()
    others: dict[str, int] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "isreserved":
            lines.add(node.lineno)
        elif isinstance(node, ast.ImportFrom) and any(
            alias.name == "isreserved" for alias in node.names
        ):
            lines.add(node.lineno)
        elif (
            # A call: ``ipaddress`` has an unrelated ``is_reserved`` property.
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "is_reserved"
        ):
            lines.add(node.lineno)
        elif isinstance(node, ast.Constant) and id(node) not in prose:
            value = node.value
            if isinstance(value, bytes):
                value = value.decode("latin-1")
            if not isinstance(value, str):
                continue
            words = {word.casefold() for word in _OTHER_WORD.findall(value)}
            if _MARKER.search(value) or len(words) > 1:
                lines.add(node.lineno)
            elif value.casefold() in _OTHER_STEMS:
                others.setdefault(value.casefold(), node.lineno)
    if len(others) > 1:
        lines.update(others.values())
    return sorted(lines)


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
        'NAMES = {"CON", "AUX", "NUL"}',
        r'R = re.compile(r"\bprn\b")',
        "bad = ntpath.isreserved(name)",
        "from ntpath import isreserved",
        "bad = PureWindowsPath(name).is_reserved()",
        'R = re.compile(r"con|aux|nul")',
        'NAMES = "con aux nul".split()',
    ],
)
def test_the_guard_sees_each_shape_a_copy_has_taken(copy):
    assert device_list_lines(copy) == [1]


def test_the_guard_ignores_prose_and_longer_words():
    source = '"""CON, PRN and AUX are devices."""\n# PRN\nX = "uprn prnt"\nY = "con"\nZ = ip.is_reserved\n'
    assert device_list_lines(source) == []
