"""Focused shell widget for starting and monitoring quiz sessions."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widget import Widget
from textual.widgets import Button, Static


QUIZ_START_ENABLED_TOOLTIP = "Start the selected quiz."
QUIZ_START_SELECT_TOOLTIP = "Select a quiz before starting."
QUIZ_START_NO_QUIZZES_TOOLTIP = "Create or import a quiz before starting a session."
QUIZ_START_SCOPE_UNAVAILABLE_TOOLTIP = (
    "Switch to an available study scope before starting a quiz."
)
QUIZ_START_ATTEMPT_ACTIVE_TOOLTIP = (
    "Finish the current quiz attempt before starting another."
)
QUIZ_REVIEW_ENABLED_TOOLTIP = "Review the selected quiz in Chat."
QUIZ_REVIEW_SELECT_TOOLTIP = "Select a quiz before reviewing it in Chat."
QUIZ_REVIEW_HANDOFF_UNAVAILABLE_TOOLTIP = (
    "Chat handoff is unavailable from this app state."
)


class QuizSessionWidget(Widget):
    """Compact shell-level summary for quiz launch and progress."""

    DEFAULT_CSS = """
    QuizSessionWidget {
        width: 100%;
        height: auto;
        margin-bottom: 0;
    }

    #quiz-session {
        border: round $surface;
        padding: 0 1;
        width: 100%;
        height: auto;
    }

    .quiz-session-top {
        width: 100%;
        height: auto;
    }

    .quiz-session-details {
        width: 100%;
        height: auto;
    }

    .quiz-session-title {
        text-style: bold;
        width: auto;
        margin-right: 1;
    }

    .quiz-session-meta {
        color: $text-muted;
        width: 1fr;
    }

    .quiz-session-summary {
        width: auto;
        margin-right: 2;
    }

    .quiz-session-status {
        width: 1fr;
    }

    .quiz-session-actions {
        width: auto;
        height: auto;
    }

    Button.quiz-session-btn {
        height: 1;
        min-width: 0;
        width: auto;
        padding: 0 1;
        margin-left: 1;
    }
    """

    def compose(self) -> ComposeResult:
        with Vertical(id="quiz-session"):
            with Horizontal(classes="quiz-session-top"):
                yield Static("Quiz Session", classes="quiz-session-title")
                yield Static(
                    "Global study",
                    id="quiz-scope-summary",
                    classes="quiz-session-meta",
                )
                with Horizontal(classes="quiz-session-actions"):
                    yield Button(
                        "Start quiz",
                        id="quiz-start",
                        classes="quiz-session-btn",
                        variant="primary",
                        disabled=True,
                        tooltip=QUIZ_START_SELECT_TOOLTIP,
                    )
                    yield Button(
                        "Review in chat",
                        id="quiz-open-in-chat",
                        classes="quiz-session-btn",
                        disabled=True,
                        tooltip=QUIZ_REVIEW_SELECT_TOOLTIP,
                    )
            with Horizontal(classes="quiz-session-details"):
                # The quiz name and the attempt status print as typed.
                yield Static(
                    "Select a quiz to begin.",
                    id="quiz-session-summary",
                    classes="quiz-session-summary",
                    markup=False,
                )
                yield Static(
                    "",
                    id="quiz-session-status",
                    classes="quiz-session-status",
                    markup=False,
                )

    def update_scope_summary(self, summary: str) -> None:
        if self.is_mounted:
            self.query_one("#quiz-scope-summary", Static).update(summary)

    def update_session_summary(self, summary: str) -> None:
        if self.is_mounted:
            self.query_one("#quiz-session-summary", Static).update(summary)

    def update_status(self, status: str) -> None:
        if self.is_mounted:
            self.query_one("#quiz-session-status", Static).update(status)

    def set_start_enabled(self, enabled: bool, tooltip: str | None = None) -> None:
        if self.is_mounted:
            button = self.query_one("#quiz-start", Button)
            button.disabled = not enabled
            button.tooltip = tooltip or (
                QUIZ_START_ENABLED_TOOLTIP if enabled else QUIZ_START_SELECT_TOOLTIP
            )

    def set_review_in_chat_enabled(
        self, enabled: bool, tooltip: str | None = None
    ) -> None:
        if self.is_mounted:
            button = self.query_one("#quiz-open-in-chat", Button)
            button.disabled = not enabled
            button.tooltip = tooltip or (
                QUIZ_REVIEW_ENABLED_TOOLTIP if enabled else QUIZ_REVIEW_SELECT_TOOLTIP
            )
