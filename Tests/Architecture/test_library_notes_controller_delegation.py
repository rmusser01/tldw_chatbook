"""Every name the Library screen reaches on its notes controller exists there.

TASK-34000.30.20 review round r1 (F5): the cutover rename moved the receipts
retry handler to ``handle_library_notes_lasting_receipts_retry`` on both the
screen and the controller. That delegator joined after the notes
decomposition, so the moved-set census in ``test_library_notes_wiring.py``
(``_NOTES_CLUSTER_METHOD_NAMES``) does not list it. A rename of only one
side would pass every test and raise ``AttributeError`` at run time, when a
user retried unreadable receipts. This check reads every
``self._notes_controller.<name>`` the screen spells and asks the controller
class for each, so any one-sided rename fails here.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

_SCREEN = (
    Path(__file__).resolve().parents[2]
    / "tldw_chatbook"
    / "UI"
    / "Screens"
    / "library_screen.py"
)


def _names_the_screen_reaches() -> dict[str, int]:
    """Map each ``self._notes_controller.<name>`` to its first line."""
    tree = ast.parse(_SCREEN.read_text(encoding="utf-8"))
    reached: dict[str, int] = {}
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Attribute)
            and node.value.attr == "_notes_controller"
            and isinstance(node.value.value, ast.Name)
            and node.value.value.id == "self"
        ):
            reached.setdefault(node.attr, node.lineno)
    return reached


@pytest.mark.unit
def test_every_notes_controller_name_the_screen_reaches_exists() -> None:
    from tldw_chatbook.UI.Library_Modules.library_notes_controller import (
        LibraryNotesController,
    )

    reached = _names_the_screen_reaches()
    assert "handle_library_notes_lasting_receipts_retry" in reached, (
        "the receipts-retry delegator no longer reaches the controller; "
        "update this guard's anchor if it moved on purpose"
    )
    missing = {
        name: line
        for name, line in sorted(reached.items())
        if not hasattr(LibraryNotesController, name)
    }
    assert not missing, (
        "library_screen.py calls notes-controller names the controller does "
        f"not define (name: first line): {missing}"
    )
