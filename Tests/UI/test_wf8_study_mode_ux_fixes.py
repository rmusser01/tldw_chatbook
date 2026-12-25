"""Focused regression tests for Workflow #8 (Study Mode UX fixes)."""

from __future__ import annotations

import time
from collections.abc import Callable

import pytest
from textual.css.query import QueryError
from textual.widgets import Button, Input, ListView, Select, Static, TextArea

from Tests.UI.test_study_flashcards_real_service_contract import (  # noqa: F401
    _build_real_study_app,
    _disable_full_app_splash,
    _flashcards_view_up,
    _study_screen_up,
    _text,
    _wait_for_study_workers,
    _wait_until,
)
from tldw_chatbook.Study_Interop.local_quiz_service import LocalQuizService
from tldw_chatbook.Study_Interop.quiz_scope_service import QuizScopeService
from tldw_chatbook.UI.Screens.study_screen import StudyScreen
from tldw_chatbook.UI.Study_Window import StudyWindow
from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog

pytestmark = pytest.mark.bootstrap_profile


def _build_full_local_study_app():
    """Real StudyScopeService + real LocalQuizService over one in-memory DB."""
    app, db = _build_real_study_app()
    app.study_quiz_scope_service = QuizScopeService(
        local_service=LocalQuizService(db=db),
        server_service=None,
    )
    return app, db


async def _wait_for_condition(
    pilot, predicate: Callable[[], bool], *, what: str, timeout_seconds: float = 10.0
) -> None:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        try:
            if predicate():
                return
        except (AssertionError, KeyError, AttributeError, LookupError, QueryError):
            pass
        await pilot.pause(0.02)
    raise AssertionError(f"Timed out waiting for {what}")


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(120, 40), (80, 24)])
async def test_wf8_01_and_06_section_bar_and_quizzes_geometry_fit_both_viewports(size):
    """WF8-01 & WF8-06: section bar fits without clipping and quizzes editor/container render."""
    width, height = size
    app, db = _build_full_local_study_app()
    try:
        async with app.run_test(size=size) as pilot:
            await _wait_until(
                pilot, lambda: _study_screen_up(app), what="StudyScreen mount"
            )
            await _wait_for_study_workers(pilot, app, what="initial Study load")
            screen = app.screen

            # WF8-07: Initial focus moves off #nav-* onto a Study control
            assert app.focused is not None
            assert not str(getattr(app.focused, "id", "") or "").startswith("nav-")

            # WF8-06: Compact #study-section-bar fits on 1 row without clipping
            bar = screen.query_one("#study-section-bar")
            assert bar.region.height == 1
            for button in bar.query(Button):
                assert button.region.height == 1
                assert button.region.width > 0
                assert button.region.right <= width, (button.id, button.region, size)

            # Open Quizzes and verify .quiz-editor & .quizzes-container & inputs
            await pilot.click("#view-quizzes-btn")
            await _wait_for_condition(
                pilot,
                lambda: (
                    screen.current_section == "quizzes"
                    and bool(screen.query(".quiz-editor"))
                ),
                what="Quizzes view",
            )
            await _wait_for_study_workers(pilot, app, what="Quizzes load")

            quiz_editor = screen.query_one(".quiz-editor")
            quizzes_container = screen.query_one(".quizzes-container")
            assert quiz_editor.region.height >= 10, quiz_editor.region
            assert quizzes_container.region.height >= 10, quizzes_container.region

            for selector in (
                "#new-quiz-name-input",
                "#new-quiz-description-input",
                "#quiz-correct-answer-input",
                "#quiz-answer-input",
            ):
                inp = screen.query_one(selector, Input)
                assert inp.region.width >= 12, (selector, inp.region)
                assert inp.region.right <= width, (selector, inp.region, size)

            # WF8-05: Question sits above answer input, which sits above Attempt History
            q_static = screen.query_one("#quiz-attempt-question", Static)
            ans_input = screen.query_one("#quiz-answer-input", Input)
            hist_select = screen.query_one("#quiz-attempt-history-select", Select)
            assert q_static.region.y < ans_input.region.y < hist_select.region.y
    finally:
        db.close()


@pytest.mark.asyncio
async def test_wf8_02_and_04_flashcards_hotkeys_80x24_ratings_and_live_dashboard_refresh():
    """WF8-02 & WF8-04: 80x24 ratings fit, Space/0-5/Enter work, Dashboard refreshes live."""
    app, db = _build_full_local_study_app()
    try:
        async with app.run_test(size=(80, 24)) as pilot:
            await _wait_until(
                pilot, lambda: _study_screen_up(app), what="StudyScreen mount"
            )
            await _wait_for_study_workers(pilot, app, what="initial Study load")
            screen = app.screen
            window = screen.query_one(StudyWindow)

            await pilot.click("#view-flashcards-btn")
            await _wait_until(
                pilot, lambda: _flashcards_view_up(app), what="Flashcards view"
            )
            await _wait_for_study_workers(pilot, app, what="Flashcards load")

            # Create deck and 2 cards
            screen.query_one("#new-deck-name-input", Input).value = "Physics"
            screen.query_one("#create-deck-button", Button).press()
            await _wait_for_study_workers(pilot, app, what="create deck")

            for front, back in (
                ("Unit of force?", "Newton"),
                ("Unit of energy?", "Joule"),
            ):
                screen.query_one("#card-front", TextArea).text = front
                screen.query_one("#card-back", TextArea).text = back
                screen.query_one("#create-card-btn", Button).press()
                await _wait_for_study_workers(pilot, app, what="create card")

            # WF8-04: Enter in search box filters cards immediately
            search_input = screen.query_one("#flashcard-search-input", Input)
            search_input.focus()
            search_input.value = "force"
            await pilot.press("enter")
            await _wait_for_study_workers(pilot, app, what="flashcard search")
            card_list = screen.query_one("#card-list", ListView)
            assert len(card_list.children) == 1
            assert "Unit of force?" in _text(card_list.children[0].children[0])

            # Reset search
            search_input.value = ""
            await pilot.press("enter")
            await _wait_for_study_workers(pilot, app, what="flashcard search clear")

            # WF8-04: All 6 rating buttons fit inside 80x24 with SM-2 labels and tooltips
            for rating in range(6):
                btn = screen.query_one(f"#review-rating-{rating}", Button)
                btn.scroll_visible(animate=False)
                await pilot.pause(0.02)
                assert btn.region.width >= 7, (rating, btn.region)
                assert btn.region.right <= 80, (rating, btn.region)
                assert btn.tooltip and str(rating) in str(btn.tooltip)

            # Start review -> records flashcards study session & loads first card
            start_btn = screen.query_one("#start-review-btn", Button)
            start_btn.focus()
            start_btn.press()
            await _wait_for_study_workers(pilot, app, what="start review")
            assert window.flashcards_controller.current_review_card is not None
            first_id = window.flashcards_controller.current_review_card["backing_id"]
            assert screen.current_study_session is not None
            assert screen.current_study_session["section"] == "flashcards"
            assert screen.current_study_session["topic"] == "Physics"

            # Space reveals answer
            assert screen.query_one("#review-back", Static).display is False
            await pilot.press("space")
            await pilot.pause(0.05)
            assert screen.query_one("#review-back", Static).display is True

            # '4' rates the card and loads next card
            await pilot.press("4")
            await _wait_for_study_workers(pilot, app, what="rate flashcard")
            next_card = window.flashcards_controller.current_review_card
            assert next_card is None or next_card["backing_id"] != first_id

            # WF8-02: Switching back to Dashboard refreshes Due Today, Recent Decks, and Resume
            await pilot.click("#view-dashboard-btn")
            await _wait_for_condition(
                pilot,
                lambda: (
                    screen.current_section == "dashboard"
                    and "Physics"
                    in _text(screen.query_one("#study-recent-decks", Static))
                ),
                what="Dashboard live refresh",
            )
            await _wait_for_study_workers(pilot, app, what="dashboard refresh")

            assert "1 due today" in _text(screen.query_one("#study-due-today", Static))
            resume = screen.query_one("#study-resume-last", Button)
            assert not resume.disabled
            assert str(resume.label) == "Resume flashcards: Physics"
            assert resume.region.width >= len(str(resume.label))
    finally:
        db.close()


@pytest.mark.asyncio
async def test_wf8_03_destructive_deletes_require_confirmation_dialog():
    """WF8-03: Delete Deck, Card, Quiz, and Question buttons open ConfirmationDialog."""
    app, db = _build_full_local_study_app()
    deck_id = db.learning.create_deck("Organic Chem")
    db.learning.create_flashcard(
        {"deck_id": deck_id, "front": "CH4 name?", "back": "Methane"}
    )
    quiz_id = db.learning.create_quiz(name="Chem Drill")
    db.learning.create_question(
        quiz_id=quiz_id,
        question_type="fill_blank",
        question_text="Symbol for gold?",
        correct_answer="Au",
    )
    try:
        async with app.run_test(size=(120, 40)) as pilot:
            await _wait_until(
                pilot, lambda: _study_screen_up(app), what="StudyScreen mount"
            )
            await _wait_for_study_workers(pilot, app, what="initial Study load")
            screen = app.screen
            window = screen.query_one(StudyWindow)

            # Flashcards: select deck and card
            await pilot.click("#view-flashcards-btn")
            await _wait_until(
                pilot, lambda: _flashcards_view_up(app), what="Flashcards view"
            )
            await _wait_for_study_workers(pilot, app, what="Flashcards load")

            screen.query_one("#deck-select", Select).value = str(deck_id)
            await _wait_for_study_workers(pilot, app, what="deck selection")

            card_list = screen.query_one("#card-list", ListView)
            await window.flashcards_controller.handle_card_selected(
                type("E", (), {"item": card_list.children[0]})()
            )

            # Delete Card -> Cancel keeps card; Confirm deletes card
            screen.query_one("#delete-selected-card-button", Button).press()
            await _wait_for_condition(
                pilot,
                lambda: isinstance(app.screen, ConfirmationDialog),
                what="Delete Card dialog",
            )
            assert "CH4 name?" in app.screen.message
            app.screen.query_one("#cancel-button", Button).press()
            await _wait_for_condition(
                pilot, lambda: isinstance(app.screen, StudyScreen), what="dismiss cancel"
            )
            assert len(db.learning.list_flashcards(deck_id=deck_id)) == 1

            screen.query_one("#delete-selected-card-button", Button).press()
            await _wait_for_condition(
                pilot,
                lambda: isinstance(app.screen, ConfirmationDialog),
                what="Delete Card dialog confirm",
            )
            app.screen.query_one("#confirm-button", Button).press()
            await _wait_for_condition(
                pilot, lambda: isinstance(app.screen, StudyScreen), what="dismiss confirm"
            )
            await _wait_for_study_workers(pilot, app, what="delete card worker")
            assert len(db.learning.list_flashcards(deck_id=deck_id)) == 0

            # Delete Deck -> Cancel keeps deck; Confirm deletes deck
            screen.query_one("#delete-deck-button", Button).press()
            await _wait_for_condition(
                pilot,
                lambda: isinstance(app.screen, ConfirmationDialog),
                what="Delete Deck dialog",
            )
            assert "Organic Chem" in app.screen.message
            app.screen.query_one("#cancel-button", Button).press()
            await _wait_for_condition(
                pilot, lambda: isinstance(app.screen, StudyScreen), what="dismiss cancel"
            )
            assert db.learning.get_deck(deck_id) is not None

            screen.query_one("#delete-deck-button", Button).press()
            await _wait_for_condition(
                pilot,
                lambda: isinstance(app.screen, ConfirmationDialog),
                what="Delete Deck dialog confirm",
            )
            app.screen.query_one("#confirm-button", Button).press()
            await _wait_for_condition(
                pilot, lambda: isinstance(app.screen, StudyScreen), what="dismiss confirm"
            )
            await _wait_for_study_workers(pilot, app, what="delete deck worker")
            assert db.learning.get_deck(deck_id) is None

            # Quizzes: Delete Question and Delete Quiz open ConfirmationDialog
            await pilot.click("#view-quizzes-btn")
            await _wait_for_condition(
                pilot,
                lambda: (
                    screen.current_section == "quizzes"
                    and bool(screen.query("#delete-quiz-question-button"))
                ),
                what="Quizzes view",
            )
            await _wait_for_study_workers(pilot, app, what="Quizzes load")

            screen.query_one("#delete-quiz-question-button", Button).press()
            await _wait_for_condition(
                pilot,
                lambda: isinstance(app.screen, ConfirmationDialog),
                what="Delete Question dialog",
            )
            assert "Symbol for gold?" in app.screen.message
            app.screen.query_one("#cancel-button", Button).press()
            await _wait_for_condition(
                pilot, lambda: isinstance(app.screen, StudyScreen), what="dismiss cancel"
            )
            assert len(db.learning.list_questions(quiz_id)["items"]) == 1

            screen.query_one("#delete-quiz-button", Button).press()
            await _wait_for_condition(
                pilot,
                lambda: isinstance(app.screen, ConfirmationDialog),
                what="Delete Quiz dialog",
            )
            assert "Chem Drill" in app.screen.message
            app.screen.query_one("#confirm-button", Button).press()
            await _wait_for_condition(
                pilot, lambda: isinstance(app.screen, StudyScreen), what="dismiss confirm"
            )
            await _wait_for_study_workers(pilot, app, what="delete quiz worker")
            assert db.learning.list_quizzes()["items"] == []
    finally:
        db.close()


@pytest.mark.asyncio
async def test_wf8_05_quiz_enter_submits_cancel_unlocks_and_inner_start_records_session():
    """WF8-05: Enter submits answer, Cancel Attempt unlocks quiz editing, inner Start records session."""
    app, db = _build_full_local_study_app()
    quiz_id = db.learning.create_quiz(name="Astronomy Quiz")
    db.learning.create_question(
        quiz_id=quiz_id,
        question_type="fill_blank",
        question_text="Closest planet to the Sun?",
        correct_answer="Mercury",
    )
    try:
        async with app.run_test(size=(120, 40)) as pilot:
            await _wait_until(
                pilot, lambda: _study_screen_up(app), what="StudyScreen mount"
            )
            await _wait_for_study_workers(pilot, app, what="initial Study load")
            screen = app.screen
            window = screen.query_one(StudyWindow)

            await pilot.click("#view-quizzes-btn")
            await _wait_for_condition(
                pilot,
                lambda: (
                    screen.current_section == "quizzes"
                    and bool(screen.query("#start-quiz-attempt-button"))
                ),
                what="Quizzes view",
            )
            await _wait_for_study_workers(pilot, app, what="Quizzes load")

            cancel_btn = screen.query_one("#cancel-quiz-attempt-button", Button)
            assert cancel_btn.disabled is True

            # Start via inner button -> records session and enables Cancel Attempt
            screen.query_one("#start-quiz-attempt-button", Button).press()
            await _wait_for_study_workers(pilot, app, what="start attempt")
            assert window.quizzes_controller.current_attempt_id is not None
            assert cancel_btn.disabled is False
            assert screen.query_one("#delete-quiz-button", Button).disabled is True
            assert screen.current_study_session is not None
            assert screen.current_study_session["section"] == "quizzes"
            assert screen.current_study_session["topic"] == "Astronomy Quiz"

            # Cancel Attempt unlocks controls
            cancel_btn.press()
            await pilot.pause(0.05)
            assert window.quizzes_controller.current_attempt_id is None
            assert cancel_btn.disabled is True
            assert screen.query_one("#delete-quiz-button", Button).disabled is False
            assert screen.query_one("#start-quiz-attempt-button", Button).disabled is False
            assert "cancelled" in _text(
                screen.query_one("#quiz-attempt-status", Static)
            ).lower()

            # Start again and submit via Enter in #quiz-answer-input
            screen.query_one("#start-quiz-attempt-button", Button).press()
            await _wait_for_study_workers(pilot, app, what="restart attempt")
            answer_input = screen.query_one("#quiz-answer-input", Input)
            answer_input.focus()
            answer_input.value = "Mercury"
            await pilot.press("enter")
            await _wait_for_study_workers(pilot, app, what="submit attempt via Enter")
            assert "Score: 1 / 1" in _text(
                screen.query_one("#quiz-attempt-status", Static)
            )
            assert window.quizzes_controller.current_attempt_id is None
    finally:
        db.close()
