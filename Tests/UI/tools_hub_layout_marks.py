"""Marks for Tools & MCP checks the Settings pane cannot fit yet (TASK-47118).

Kept apart from the full-app test modules so a file can mark a parameter
without importing them at collection.
"""

import pytest


def too_small(raises, match):
    """Strict xfail bound to one check's own failure (TASK-47114).

    ``raises`` and ``match`` name that failure, so any other error, or another
    assertion in the node, still fails (lessons: TASK-42659). Remove the mark
    when TASK-47118 lands: a pass then fails as XPASS(strict).
    """
    return pytest.mark.xfail(
        strict=True,
        raises=pytest.RaisesExc(raises, match=match),
        reason=(
            "TASK-47118: Settings ▸ Tools & MCP is too small for the workbench "
            "at 80x24 (the inspector's Test form at 100x30 too)"
        ),
    )
