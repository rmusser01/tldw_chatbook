"""Shell-level dashboard for the Study destination."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widget import Widget
from textual.widgets import Button, Static

from ...Utils.input_validation import escape_markup


RESUME_DISABLED_TOOLTIP = (
    "No study session to resume. Open flashcards or quizzes to start a session."
)
RESUME_ENABLED_TOOLTIP = "Resume the most recent study session."
SOURCE_GENERATION_DISABLED_TOOLTIP = (
    "Open Study from selected Library sources in server mode to generate a study pack."
)


class StudyDashboard(Widget):
    """Summarize due work, recents, and resume actions."""

    DEFAULT_CSS = """
    StudyDashboard {
        width: 100%;
        height: auto;
        margin-bottom: 1;
    }

    #study-dashboard {
        border: round $surface;
        padding: 1;
        width: 100%;
        height: auto;
    }

    .study-dashboard-title {
        text-style: bold;
        margin-bottom: 1;
    }

    .study-dashboard-meta {
        color: $text-muted;
        margin-bottom: 1;
    }

    /* TASK-34000.6 (S-05): Textual's Horizontal/Vertical default to
       `height: 1fr`. Inside this auto-height card that made the columns row
       take every remaining screen row (29 of them at 160x45, measured) and
       pushed the actions row below the screen edge. */
    .study-dashboard-columns {
        height: auto;
    }

    .study-dashboard-column {
        width: 1fr;
        height: auto;
        margin-right: 1;
    }

    .study-dashboard-heading {
        text-style: bold;
        margin-bottom: 1;
    }

    .study-dashboard-value {
        margin-bottom: 1;
    }

    .study-dashboard-actions {
        height: auto;
        margin-top: 1;
    }

    Button.study-dashboard-action-btn {
        width: auto;
        min-width: 0;
        padding: 0 1;
        margin-right: 1;
    }

    #study-resume-last {
        width: auto;
        min-width: 0;
    }
    """

    def compose(self) -> ComposeResult:
        with Vertical(id="study-dashboard"):
            yield Static("Study Dashboard", classes="study-dashboard-title")
            yield Static(
                "Global study", id="study-scope-summary", classes="study-dashboard-meta"
            )
            with Horizontal(classes="study-dashboard-columns"):
                with Vertical(classes="study-dashboard-column"):
                    yield Static("Due Today", classes="study-dashboard-heading")
                    yield Static(
                        "0 due today",
                        id="study-due-today",
                        classes="study-dashboard-value",
                    )
                with Vertical(classes="study-dashboard-column"):
                    yield Static("Recent Decks", classes="study-dashboard-heading")
                    # Deck and quiz names print as typed.
                    yield Static(
                        "No recent decks yet.",
                        id="study-recent-decks",
                        classes="study-dashboard-value",
                        markup=False,
                    )
                with Vertical(classes="study-dashboard-column"):
                    yield Static("Recent Quizzes", classes="study-dashboard-heading")
                    yield Static(
                        "No recent quizzes yet.",
                        id="study-recent-quizzes",
                        classes="study-dashboard-value",
                        markup=False,
                    )
            with Horizontal(classes="study-dashboard-actions"):
                yield Button(
                    "Resume last session",
                    id="study-resume-last",
                    classes="study-dashboard-action-btn",
                    disabled=True,
                    variant="primary",
                    tooltip=RESUME_DISABLED_TOOLTIP,
                )
                yield Button(
                    "Open flashcards",
                    id="study-open-flashcards",
                    classes="study-dashboard-action-btn",
                )
                yield Button(
                    "Open quizzes",
                    id="study-open-quizzes",
                    classes="study-dashboard-action-btn",
                )
                yield Button(
                    "Generate source pack",
                    id="study-generate-source-pack",
                    classes="study-dashboard-action-btn",
                    disabled=True,
                    tooltip=SOURCE_GENERATION_DISABLED_TOOLTIP,
                )
            yield Static(
                "Source generation is unavailable until Study has selected source items.",
                id="study-source-generation-status",
                classes="study-dashboard-meta",
                # Server pack titles and error text print as typed.
                markup=False,
            )

    def update_scope_summary(self, summary: str) -> None:
        if self.is_mounted:
            self.query_one("#study-scope-summary", Static).update(summary)

    def update_due_today(self, due_count: int) -> None:
        if self.is_mounted:
            self.query_one("#study-due-today", Static).update(f"{due_count} due today")

    def update_recent_decks(self, deck_names: list[str]) -> None:
        text = ", ".join(deck_names) if deck_names else "No recent decks yet."
        if self.is_mounted:
            self.query_one("#study-recent-decks", Static).update(text)

    def update_recent_quizzes(self, quiz_names: list[str]) -> None:
        text = ", ".join(quiz_names) if quiz_names else "No recent quizzes yet."
        if self.is_mounted:
            self.query_one("#study-recent-quizzes", Static).update(text)

    def update_resume_action(self, summary: str | None) -> None:
        if not self.is_mounted:
            return
        button = self.query_one("#study-resume-last", Button)
        if summary:
            button.label = f"Resume {escape_markup(summary)}"
            button.disabled = False
            button.tooltip = RESUME_ENABLED_TOOLTIP
        else:
            button.label = "Resume last session"
            button.disabled = True
            button.tooltip = RESUME_DISABLED_TOOLTIP
        button.refresh(layout=True)

    def update_source_generation_action(
        self,
        *,
        enabled: bool,
        status: str,
        tooltip: str,
    ) -> None:
        """Update the source-pack generation action state.

        Args:
            enabled: Whether the generation button should be interactive.
            status: Status text shown beside the generation action.
            tooltip: Tooltip explaining the current action state.
        """
        if not self.is_mounted:
            return
        button = self.query_one("#study-generate-source-pack", Button)
        button.disabled = not enabled
        button.tooltip = tooltip
        self.query_one("#study-source-generation-status", Static).update(status)
