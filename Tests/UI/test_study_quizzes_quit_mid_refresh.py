"""A quiz refresh still loading when the app quits, or when the user opens
another Study section or picks another quiz, does no harm (TASK-55943).

The same fault as the flashcards one in
``test_study_flashcards_quit_mid_rebuild.py`` (TASK-34751): once the app is
exiting every widget reads as detached, so the question list refused its rows
with ``MountError``; once the section is swapped out the panel's widgets are
gone, so the next lookup raised ``NoMatches``. Either one ended the app with a
traceback.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from textual.widgets import Button, Label, Select, Static

from Tests.UI.test_study_flashcards_real_service_contract import _wait_until
from Tests.UI.test_study_quizzes_screen import (  # noqa: F401
    FakeQuizScopeService,
    _build_full_study_app,
    _disable_full_app_splash,
)

pytestmark = pytest.mark.bootstrap_profile


def _app_with_two_quizzes():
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
    return app, scope


def _hold(scope, method: str) -> SimpleNamespace:
    """Hold what ``scope.method`` returns to the panel until a test releases it.

    The Study dashboard lists three quizzes for itself. That call goes through,
    or a test could hold it and never reach the panel's own. A held refresh can
    block the Study window's message queue, so a test must not use ``pilot``
    (it waits for every queue) until it has released it.
    """
    held = SimpleNamespace(
        reached=asyncio.Event(), release=asyncio.Event(), resumed=asyncio.Event()
    )
    real = getattr(scope, method)

    async def wait_for_release(**kwargs):
        result = await real(**kwargs)
        if kwargs["limit"] == 3:
            return result
        held.reached.set()
        await held.release.wait()
        held.resumed.set()
        return result

    setattr(scope, method, wait_for_release)
    return held


async def _reached(event: asyncio.Event) -> None:
    await asyncio.wait_for(event.wait(), 15)


async def _open_quizzes(app, pilot) -> None:
    await _wait_until(
        pilot, lambda: bool(app.screen.query("#view-quizzes-btn")), what="Study"
    )
    app.screen.query_one("#view-quizzes-btn", Button).press()


def _rows(app) -> list[str]:
    labels = app.screen.query("#quiz-question-list Label").results(Label)
    return [str(label.render()) for label in labels]


def _ready(app) -> bool:
    status = app.screen.query_one("#quiz-attempt-status", Static)
    return "Ready" in str(status.render())


@pytest.mark.asyncio
async def test_quitting_while_a_chosen_quiz_loads_ends_quietly():
    app, scope = _app_with_two_quizzes()
    async with app.run_test(size=(160, 45)) as pilot:
        await _open_quizzes(app, pilot)
        await _wait_until(pilot, lambda: _ready(app), what="the first quiz")
        await pilot.pause()
        held = _hold(scope, "list_questions")
        app.screen.query_one("#quiz-select", Select).value = "quiz-local-2"
        await _reached(held.reached)
        # The load resumes on the next loop turn, with ``App._exit`` set.
        held.release.set()
        app.exit()
    assert held.resumed.is_set(), "the refresh never resumed past its fetch"


@pytest.mark.asyncio
@pytest.mark.parametrize("fetch", ["list_quizzes", "list_questions", "list_attempts"])
async def test_leaving_quizzes_while_it_loads_keeps_the_app_running(fetch):
    app, scope = _app_with_two_quizzes()
    async with app.run_test(size=(160, 45)) as pilot:
        held = _hold(scope, fetch)
        await _open_quizzes(app, pilot)
        await _reached(held.reached)
        app.screen.query_one("#view-structured-btn", Button).press()
        async with asyncio.timeout(15):
            while app.screen.query("QuizzesWidget"):  # noqa: ASYNC110 - no event
                await asyncio.sleep(0.01)
        held.release.set()
        await _reached(held.resumed)
        await pilot.pause(0.1)
        assert app._exception is None


@pytest.mark.asyncio
async def test_opening_quizzes_lists_each_question_once():
    app, scope = _app_with_two_quizzes()
    async with app.run_test(size=(160, 45)) as pilot:
        await _open_quizzes(app, pilot)
        await _wait_until(pilot, lambda: _ready(app), what="the first quiz")
        await pilot.pause()
        assert _rows(app) == [question["question_text"] for question in scope.questions]
    # A second fetch is a second refresh, racing the first one for the list.
    assert [call[0] for call in scope.calls].count("list_questions") == 1


@pytest.mark.asyncio
async def test_choosing_a_quiz_while_another_loads_lists_only_its_questions():
    """Delete takes the highlighted row's number, so a row left over from the
    other quiz would delete the wrong question."""
    app, scope = _app_with_two_quizzes()
    async with app.run_test(size=(160, 45)) as pilot:
        held = _hold(scope, "list_questions")
        await _open_quizzes(app, pilot)
        await _reached(held.reached)
        app.screen.query_one("#quiz-select", Select).value = "quiz-local-2"
        await asyncio.sleep(0.2)  # the pick's own refresh starts, or waits its turn
        held.release.set()
        chosen = ["No questions in this quiz."]
        await _wait_until(pilot, lambda: _rows(app) == chosen, what="the chosen quiz")
        await pilot.pause()
        assert _rows(app) == chosen


@pytest.mark.asyncio
async def test_a_late_answer_does_not_list_the_left_quizs_attempts():
    app, scope = _app_with_two_quizzes()
    reached, release = asyncio.Event(), asyncio.Event()

    async def list_attempts(*, quiz_id, **kwargs):
        if quiz_id == "quiz-local-1":
            reached.set()
            await release.wait()
        return [{"backing_id": f"attempt-of-{quiz_id}"}]

    scope.list_attempts = list_attempts
    async with app.run_test(size=(160, 45)) as pilot:
        await _open_quizzes(app, pilot)
        await _reached(reached)
        app.screen.query_one("#quiz-select", Select).value = "quiz-local-2"
        history = app.screen.query_one("#quiz-attempt-history-select", Select)
        chosen = "attempt-of-quiz-local-2"
        await _wait_until(pilot, lambda: history.value == chosen, what="its attempts")
        release.set()
        await pilot.pause(0.1)
        assert history.value == chosen


@pytest.mark.asyncio
async def test_returning_to_quizzes_starts_without_the_unfinished_attempt():
    """A new panel cannot show the old one's question, so none may be running:
    the picker would stay locked beside an answer box with no question."""
    app, _ = _app_with_two_quizzes()
    async with app.run_test(size=(160, 45)) as pilot:
        await _open_quizzes(app, pilot)
        await _wait_until(pilot, lambda: _ready(app), what="the first quiz")
        app.screen.query_one("#start-quiz-attempt-button", Button).press()
        select = app.screen.query_one("#quiz-select", Select)
        await _wait_until(pilot, lambda: select.disabled, what="the attempt")
        app.screen.query_one("#view-structured-btn", Button).press()
        await _wait_until(
            pilot, lambda: not app.screen.query("#quiz-select"), what="the swap"
        )
        await _open_quizzes(app, pilot)
        await _wait_until(
            pilot,
            lambda: bool(app.screen.query("#quiz-attempt-status")) and _ready(app),
            what="the new panel",
        )
        await pilot.pause()
        assert not app.screen.query_one("#quiz-select", Select).disabled
