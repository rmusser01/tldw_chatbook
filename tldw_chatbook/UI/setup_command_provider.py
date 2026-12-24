"""Setup's command-palette commands.

``SetupWizardProvider`` ("Setup: Run setup wizard…") moved verbatim out of
``app_command_providers.py`` (TASK-34100.20 AC#7), so setup palette commands
have a module of their own. Its handler opens setup only through the guarded
entry (``UI/Wizards/setup_entry.py``, TASK-34100.10), imported lazily inside
the try that reports a failure to open.
"""

from functools import partial

from textual.command import Hit, Hits, Provider


class SetupWizardProvider(Provider):
    """Provider for re-running the first-run setup wizard."""

    COMMANDS = (
        (
            "Setup: Run setup wizard…",
            "run_setup_wizard",
            "Walk through providers, models, and app configuration",
        ),
    )

    async def search(self, query: str) -> Hits:
        matcher = self.matcher(query)
        for command_text, action_id, help_text in self.COMMANDS:
            score = matcher.match(command_text)
            if score > 0:
                yield Hit(
                    score,
                    matcher.highlight(command_text),
                    partial(self.handle_setup_wizard_action, action_id),
                    help=help_text,
                )

    async def discover(self) -> Hits:
        for command_text, action_id, help_text in self.COMMANDS:
            yield Hit(
                1.0,
                command_text,
                partial(self.handle_setup_wizard_action, action_id),
                help=help_text,
            )

    def handle_setup_wizard_action(self, action_id: str) -> None:
        try:
            if action_id == "run_setup_wizard":
                from tldw_chatbook.UI.Wizards.setup_entry import (
                    ORIGIN_PALETTE,
                    open_setup_wizard,
                )

                # TASK-34100.10: the one guarded entry. A re-run's cancel stays
                # put (TASK-31813); a second request says setup is open.
                open_setup_wizard(self.app, origin=ORIGIN_PALETTE)
        except Exception as e:
            self.app.notify(f"Failed to open setup wizard: {e}", severity="error")
