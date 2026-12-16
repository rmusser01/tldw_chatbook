"""TASK-25826 / ADR-210 Step 1: primary-slot widths stay jitter-free within each state.

Under ADR-210 Step 1, Send no longer carries a `` | $`` price suffix (price
lives in `#console-status-chips` and hover tooltips), so idle ``Send`` keeps
a fixed 6-cell width on keystrokes (`0`-cell snap), while ``Queue`` (`7`),
``Arm...`` / ``Locked`` (`8`), and ``Run (Host)`` (`12`) match their own labels.
"""

from __future__ import annotations

from tldw_chatbook.Widgets.Console.console_composer_bar import (
    send_button_width_for,
)


def test_send_width_is_fixed_for_idle_draft_and_queue_width() -> None:
    assert send_button_width_for("Send") == 6
    assert send_button_width_for("Queue") == 7
    assert send_button_width_for("Arm…") == 8
    assert send_button_width_for("Locked") == 8
    assert send_button_width_for("Run (Host)") == 12


def test_send_width_covers_label_plus_horizontal_chrome() -> None:
    from rich.cells import cell_len

    for label in ("Send", "Queue", "Arm…", "Arm...", "Locked", "Run (Host)"):
        assert send_button_width_for(label) >= cell_len(label) + 2
