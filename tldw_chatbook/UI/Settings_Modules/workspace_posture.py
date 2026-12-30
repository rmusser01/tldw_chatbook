"""Settings ▸ Workspaces' tool-permission preview widgets (TASK-47895).

The preview used to be one ``<tool_id>: <state> — <layer>`` row per tool,
about 30 snake_case rows. It now leads with one plain line per state and keeps
the raw rows behind a collapsed fold. Kept out of ``settings_screen.py``,
which is under a size ratchet.
"""

from textual.widget import Widget
from textual.widgets import Collapsible, Static

from ...Workspaces.assistant_defaults import summarize_posture_preview


def posture_preview_widgets(lines: list[str]) -> list[Widget]:
    """The summary line per state, then the raw per-tool rows, folded.

    Args:
        lines: ``compose_posture_preview`` rows, one per tool.

    Returns:
        The summary ``Static`` and a collapsed "Tool ids" fold of the rows.
    """
    return [
        Static(
            "\n".join(summarize_posture_preview(lines)),
            id="settings-workspace-posture-summary",
            classes="settings-detail-row",
            markup=False,
        ),
        Collapsible(
            Static(
                "\n".join(lines),
                id="settings-workspace-posture-preview",
                classes="settings-detail-row",
                markup=False,
            ),
            title="Tool ids",
            collapsed=True,
            id="settings-workspace-posture-ids",
        ),
    ]
