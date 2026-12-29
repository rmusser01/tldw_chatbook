"""The Roleplay header's blocked chip (frame slice B3, R11)."""

from __future__ import annotations

from textual.binding import Binding
from textual.message import Message

from tldw_chatbook.UI.Workbench.workbench_widgets import FittedText


class BlockedChip(FittedText):
    """The header's blocked chip (frame slice B3, R11): a Tab stop whose
    Enter opens Settings for the chat provider, as a click does.

    It is in ``LEAVES_SCREEN_IDS`` (spec I2): no F6 target names it, and
    arrival falls back to the active kind's chip before Tab's region walk
    could start on it (``PersonasScreen.arrival_focus_target``). On dev (B1's
    interim) it was click-only.
    """

    can_focus = True
    BINDINGS = [Binding("enter", "open_settings", "Open Settings", show=False)]

    class Activated(Message):
        """Enter on the focused chip."""

    def action_open_settings(self) -> None:
        self.post_message(self.Activated())
