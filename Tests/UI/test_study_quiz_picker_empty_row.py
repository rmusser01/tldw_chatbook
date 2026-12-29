"""Choosing the quiz picker's empty row keeps the quizzes in it (TASK-56847)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from textual.widgets import Button, Label, OptionList, Select, Static, TextArea

from Tests.UI.test_study_flashcards_real_service_contract import _wait_until
from Tests.UI.test_study_quizzes_screen import (  # noqa: F401
    FakeQuizScopeService,
    _build_full_study_app,
    _disable_full_app_splash,
)

pytestmark = pytest.mark.bootstrap_profile


@pytest.mark.asyncio
async def test_choosing_the_empty_row_keeps_the_quizzes_in_the_picker():
    scope = FakeQuizScopeService()
    scope.quizzes.append({"backing_id": "quiz-local-2", "name": "Cardiology"})
    app = _build_full_study_app(
        SimpleNamespace(
            study_scope_service=None,
            study_quiz_scope_service=scope,
            current_runtime_backend="local",
            runtime_backend=None,
            app_config={},
            notify=lambda *args, **kwargs: None,
        )
    )

    def status() -> str:
        found = app.screen.query("#quiz-attempt-status").results(Static)
        return "".join(str(widget.render()) for widget in found)

    def rows() -> list[str]:
        labels = app.screen.query("#quiz-question-list Label").results(Label)
        return [str(label.render()) for label in labels]

    async with app.run_test(size=(160, 45)) as pilot:
        await _wait_until(
            pilot, lambda: bool(app.screen.query("#view-quizzes-btn")), what="Study"
        )
        app.screen.query_one("#view-quizzes-btn", Button).press()
        listed = [question["question_text"] for question in scope.questions]
        await _wait_until(
            pilot,
            lambda: "Ready" in status() and rows() == listed,
            what="the first quiz",
        )
        await pilot.pause()
        picker = app.screen.query_one("#quiz-select", Select)
        draft = app.screen.query_one("#quiz-question-text", TextArea)
        draft.text = "An unsaved question"

        # The empty row, as a user picks it.
        picker.focus()
        await pilot.press("enter", "home", "enter")
        await _wait_until(
            pilot, lambda: "Select a quiz" in status(), what="the empty choice"
        )
        await pilot.pause()

        offered = [str(o.prompt) for o in picker.query_one(OptionList).options]
        assert offered[1:] == ["Renal Review", "Cardiology"]
        assert picker.is_blank()
        assert rows() == []
        history = app.screen.query_one("#quiz-attempt-history-select", Select)
        assert history.is_blank()
        assert draft.text == "An unsaved question"

        picker.focus()
        await pilot.press("enter", "end", "enter")
        await _wait_until(pilot, lambda: "Ready" in status(), what="the second quiz")
        assert picker.value == "quiz-local-2"
