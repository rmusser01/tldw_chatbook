"""Compatibility command palette with stable keyboard selection."""

from typing import Any

from textual.await_complete import AwaitComplete
from textual.command import CommandList, CommandPalette


class StableCommandPalette(CommandPalette):
    """Freeze an actionable result snapshot when keyboard selection begins."""

    def dismiss(self, result: Any = None) -> AwaitComplete:
        """Close the palette -- but only while it is the app's top screen.

        TASK-43106. Textual 8.2.8's ``Screen.dismiss`` pops whatever is on TOP.
        A second click outside the palette, or a click queued beside Escape,
        reaches the palette after the first one popped it, and popped the
        screen under it. Every close of the palette comes through here: a click
        outside, Escape, choosing a command. ``SafeModalDismissMixin.dismiss``
        is the same rule for the app's own modals (TASK-33622.10).

        Args:
            result: Passed on to Textual unchanged.

        Returns:
            Textual's pop awaitable, or an already-complete one when refused.
        """
        if not self.is_active:
            return AwaitComplete.nothing()
        return super().dismiss(result)

    def _action_command_list(self, action: str) -> None:
        command_list = self.query_one(CommandList)
        if (
            self._list_visible
            and command_list.option_count
            and command_list.get_option_at_index(0).id != self._NO_MATCHES
        ):
            self._cancel_gather_commands()
        super()._action_command_list(action)
