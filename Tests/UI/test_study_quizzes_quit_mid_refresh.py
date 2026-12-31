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
from textual.css.query import NoMatches
from textual.widgets import Button, Input, Label, Select, Static

from Tests.UI.test_study_flashcards_real_service_contract import _wait_until
from Tests.UI.test_study_flashcards_screen import (
    FakeStudyScopeService,
    _review_candidates,
)
from Tests.UI.test_study_quizzes_screen import (  # noqa: F401
    FakeQuizScopeService,
    _build_full_study_app,
    _disable_full_app_splash,
)
from tldw_chatbook.Research_Workspace.contracts import (
    QualifiedWorkspaceRef,
    WorkspaceDataSource,
)
from tldw_chatbook.UI.Navigation.pending_handoff_store import (
    HandoffChannel,
    ResearchStudyOutputTarget,
)
from tldw_chatbook.UI.Study_Modules.flashcards_handler import _quiet_when_swapped_out
from tldw_chatbook.tldw_api.exceptions import APIConnectionError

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
        if kwargs.get("limit") == 3:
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


def _asked_from_research(app, channel, owner_id: str):
    """Stage a Research "open this item" request; return the notices shown and
    a check that the request was used up, not merely claimed."""
    notices: list[str] = []
    app.notify = lambda message, **kwargs: notices.append(str(message))
    ref = QualifiedWorkspaceRef(WorkspaceDataSource.LOCAL, "study")
    store = app.pending_handoffs
    revision = store.stage(channel, ResearchStudyOutputTarget(ref, owner_id))
    return notices, lambda: store.exact_revision_status(channel, revision) == "settled"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("section", "channel"),
    [
        ("quizzes", HandoffChannel.RESEARCH_QUIZ_TARGET),
        ("flashcards", HandoffChannel.RESEARCH_STUDY_DECK_TARGET),
    ],
)
async def test_a_research_item_waits_when_its_panel_closes_first(section, channel):
    """A closed panel says nothing about the item: it opens on the next visit."""
    app, _ = _app_with_two_quizzes()
    async with app.run_test(size=(160, 45)) as pilot:
        await _wait_until(
            pilot, lambda: bool(app.screen.query("#view-quizzes-btn")), what="Study"
        )
        notices, _ = _asked_from_research(app, channel, "item-2")
        app.screen.current_section = section

        @_quiet_when_swapped_out
        async def closed(controller, **kwargs):
            raise NoMatches("the panel is gone")

        window = SimpleNamespace(is_attached=False)
        controller = SimpleNamespace(window=window, SUB_VIEW=section)
        handled = await app.screen.initialize_research_output(
            section, lambda **kwargs: closed(controller, **kwargs)
        )
        assert handled
        assert notices == []
        assert app.pending_handoffs.has_pending(channel)


@pytest.mark.asyncio
async def test_picking_another_quiz_does_not_call_the_research_one_unavailable():
    app, scope = _app_with_two_quizzes()
    async with app.run_test(size=(160, 45)) as pilot:
        await _wait_until(
            pilot, lambda: bool(app.screen.query("#view-quizzes-btn")), what="Study"
        )
        channel = HandoffChannel.RESEARCH_QUIZ_TARGET
        notices, used_up = _asked_from_research(app, channel, "quiz-local-2")
        held = _hold(scope, "list_questions")
        await _open_quizzes(app, pilot)
        await _reached(held.reached)
        picker = app.screen.query_one("#quiz-select", Select)
        assert picker.value == "quiz-local-2"
        picker.value = "quiz-local-1"
        await asyncio.sleep(0.2)  # the pick's own refresh waits its turn
        held.release.set()
        await _wait_until(
            pilot, lambda: _ready(app) and used_up(), what="the picked quiz"
        )
        await pilot.pause()
        assert notices == []


@pytest.mark.asyncio
async def test_picking_another_deck_does_not_call_the_research_one_unavailable():
    app, _ = _app_with_two_quizzes()
    scope = app.study_scope_service = FakeStudyScopeService()
    async with app.run_test(size=(160, 45)) as pilot:
        await _wait_until(
            pilot, lambda: bool(app.screen.query("#view-flashcards-btn")), what="Study"
        )
        channel = HandoffChannel.RESEARCH_STUDY_DECK_TARGET
        notices, used_up = _asked_from_research(app, channel, "deck-local-2")
        held = _hold(scope, "list_flashcards")
        app.screen.query_one("#view-flashcards-btn", Button).press()
        await _reached(held.reached)
        picker = app.screen.query_one("#deck-select", Select)
        assert picker.value == "deck-local-2"
        picker.value = "deck-local-1"
        await asyncio.sleep(0.2)  # the pick's own refresh waits its turn
        held.release.set()
        await _wait_until(
            pilot,
            lambda: used_up() and bool(app.screen.query("#card-list Label")),
            what="the picked deck",
        )
        await pilot.pause()
        assert notices == []
        assert picker.value == "deck-local-1"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("section", "channel"),
    [
        ("quizzes", HandoffChannel.RESEARCH_QUIZ_TARGET),
        ("flashcards", HandoffChannel.RESEARCH_STUDY_DECK_TARGET),
    ],
)
async def test_a_missing_research_item_is_reported_once(section, channel):
    app, _ = _app_with_two_quizzes()
    app.study_scope_service = FakeStudyScopeService()
    async with app.run_test(size=(160, 45)) as pilot:
        button = f"#view-{section}-btn"
        await _wait_until(pilot, lambda: bool(app.screen.query(button)), what="Study")
        notices, used_up = _asked_from_research(app, channel, "deleted-item")
        app.screen.query_one(button, Button).press()
        await _wait_until(pilot, used_up, what="the answer about the missing item")
        await pilot.pause()
        assert notices == [
            "The saved Research item is unavailable in this Study scope."
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize("left", ["panel gone", "leaf gone", "new panel shown"])
async def test_leaving_study_while_a_research_decks_cards_load_keeps_the_request(left):
    app, _ = _app_with_two_quizzes()
    scope = app.study_scope_service = FakeStudyScopeService()
    async with app.run_test(size=(160, 45)) as pilot:
        await _wait_until(
            pilot, lambda: bool(app.screen.query("#view-flashcards-btn")), what="Study"
        )
        channel = HandoffChannel.RESEARCH_STUDY_DECK_TARGET
        notices, used_up = _asked_from_research(app, channel, "deck-local-2")
        held = _hold(scope, "list_flashcards")
        app.screen.query_one("#view-flashcards-btn", Button).press()
        await _reached(held.reached)
        window = app.screen.query_one("StudyWindow")
        if left == "new panel shown":  # left and came back; this load is the old one's
            window.view_swaps += 1
        else:
            # A tab switch hides the window and takes its panel first, leaves
            # before parents; the window's workers end only with the window.
            window.display = False
            gone = "AnkiFlashcardsWidget" if left == "panel gone" else "#review-status"
            window.query(gone).remove()
            async with asyncio.timeout(15):
                while window.query(gone):  # noqa: ASYNC110 - no event
                    await asyncio.sleep(0.01)
        held.release.set()
        await _wait_until(
            pilot,
            lambda: used_up() or app.pending_handoffs.has_pending(channel),
            what="the request let go",
        )
        assert app.pending_handoffs.has_pending(channel)
        assert notices == []


@pytest.mark.asyncio
@pytest.mark.parametrize("away", ["dashboard", "structured"])
@pytest.mark.parametrize(
    ("section", "load"),
    [
        ("flashcards", "list_decks"),
        ("flashcards", "list_flashcards"),
        ("quizzes", "list_quizzes"),
        ("quizzes", "list_questions"),
    ],
)
async def test_coming_back_opens_the_research_item_left_while_it_loaded(
    section, load, away
):
    app, quizzes = _app_with_two_quizzes()
    decks = app.study_scope_service = FakeStudyScopeService()
    if section == "flashcards":
        channel, item, scope, picker = (
            HandoffChannel.RESEARCH_STUDY_DECK_TARGET, "deck-local-2", decks, "deck",
        )
    else:
        channel, item, scope, picker = (
            HandoffChannel.RESEARCH_QUIZ_TARGET, "quiz-local-2", quizzes, "quiz",
        )
    button = f"#view-{section}-btn"
    async with app.run_test(size=(160, 45)) as pilot:
        await _wait_until(pilot, lambda: bool(app.screen.query(button)), what="Study")
        notices, used_up = _asked_from_research(app, channel, item)
        held = _hold(scope, load)
        app.screen.query_one(button, Button).press()
        await _reached(held.reached)
        app.screen.query_one(f"#view-{away}-btn", Button).press()
        async with asyncio.timeout(15):
            while app.screen.current_section == section:  # noqa: ASYNC110 - no event
                await asyncio.sleep(0.01)
        held.release.set()
        await _wait_until(
            pilot,
            lambda: used_up() or app.pending_handoffs.has_pending(channel),
            what="the request let go",
        )
        assert app.pending_handoffs.has_pending(channel)
        app.screen.query_one(button, Button).press()
        await _wait_until(pilot, used_up, what="the item on the next visit")
        await pilot.pause()
        assert app.screen.query_one(f"#{picker}-select", Select).value == item
        assert notices == []


def _fails_once(scope, method: str) -> None:
    real, failures = getattr(scope, method), iter([APIConnectionError("offline")])

    async def fails_once(**kwargs):
        for failure in failures:
            raise failure
        return await real(**kwargs)

    setattr(scope, method, fails_once)


async def _to_the_dashboard_and_back(app, pilot, section: str) -> None:
    for button in ("dashboard", section):
        app.screen.query_one(f"#view-{button}-btn", Button).press()
        await _wait_until(
            pilot, lambda b=button: app.screen.current_section == b, what=button
        )
    await pilot.pause(0.3)


@pytest.mark.asyncio
@pytest.mark.parametrize("quiz", ["quiz-local-1", "quiz-local-2"])
async def test_coming_back_keeps_an_attempt_started_after_a_research_load_failed(quiz):
    """The request waits after a lost connection; the attempt is newer."""
    app, scope = _app_with_two_quizzes()
    _fails_once(scope, "list_attempts")
    async with app.run_test(size=(160, 45)) as pilot:
        await _wait_until(
            pilot, lambda: bool(app.screen.query("#view-quizzes-btn")), what="Study"
        )
        notices, used_up = _asked_from_research(
            app, HandoffChannel.RESEARCH_QUIZ_TARGET, "quiz-local-2"
        )
        await _open_quizzes(app, pilot)
        await _wait_until(pilot, lambda: bool(notices), what="the failed load")
        picker = app.screen.query_one("#quiz-select", Select)
        assert picker.value == "quiz-local-2"
        assert not used_up()
        if quiz != picker.value:
            picker.value = quiz
            await _wait_until(pilot, used_up, what="the pick to replace the request")
        await _wait_until(pilot, lambda: _ready(app), what="the quiz")
        app.screen.query_one("#start-quiz-attempt-button", Button).press()
        await _wait_until(pilot, lambda: picker.disabled, what="the attempt")
        await _to_the_dashboard_and_back(app, pilot, "quizzes")
        assert picker.value == quiz
        assert picker.disabled


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("section", "channel", "load", "item"),
    [
        (
            "flashcards",
            HandoffChannel.RESEARCH_STUDY_DECK_TARGET,
            "list_flashcards",
            "deck-local",
        ),
        ("quizzes", HandoffChannel.RESEARCH_QUIZ_TARGET, "list_questions", "quiz-local"),
    ],
)
async def test_coming_back_keeps_what_was_picked_while_the_research_item_loaded(
    section, channel, load, item
):
    app, quizzes = _app_with_two_quizzes()
    decks = app.study_scope_service = FakeStudyScopeService()
    async with app.run_test(size=(160, 45)) as pilot:
        button = f"#view-{section}-btn"
        await _wait_until(pilot, lambda: bool(app.screen.query(button)), what="Study")
        notices, used_up = _asked_from_research(app, channel, f"{item}-2")
        held = _hold(decks if section == "flashcards" else quizzes, load)
        app.screen.query_one(button, Button).press()
        await _reached(held.reached)
        picker = app.screen.query_one(f"#{item.split('-')[0]}-select", Select)
        picker.value = f"{item}-1"
        await asyncio.sleep(0.2)  # the pick's own refresh waits its turn
        app.screen.query_one("#view-dashboard-btn", Button).press()
        async with asyncio.timeout(15):
            while app.screen.current_section == section:  # noqa: ASYNC110 - no event
                await asyncio.sleep(0.01)
        held.release.set()
        await _wait_until(pilot, used_up, what="the pick to replace the request")
        await _to_the_dashboard_and_back(app, pilot, section)
        assert picker.value == f"{item}-1"
        assert notices == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "newer",
    [
        "start a review",
        "create a deck",
        "delete the deck",
        "attempt still starting",
        "attempt during the reload",
        "create a quiz",
        "delete the quiz",
    ],
)
async def test_coming_back_keeps_what_was_done_after_a_research_load_failed(newer):
    """The waiting request is older than what the user did in its section."""
    app, quizzes = _app_with_two_quizzes()
    decks = app.study_scope_service = FakeStudyScopeService()
    if newer in {"start a review", "create a deck", "delete the deck"}:
        section, item, scope, load, channel = (
            "flashcards", "deck", decks, "list_flashcards",
            HandoffChannel.RESEARCH_STUDY_DECK_TARGET,
        )
        decks.candidates = _review_candidates(1)
    else:
        section, item, scope, load, channel = (
            "quizzes", "quiz", quizzes, "list_attempts",
            HandoffChannel.RESEARCH_QUIZ_TARGET,
        )
    _fails_once(scope, load)
    async with app.run_test(size=(160, 45)) as pilot:
        button = f"#view-{section}-btn"
        await _wait_until(pilot, lambda: bool(app.screen.query(button)), what="Study")
        notices, used_up = _asked_from_research(app, channel, f"{item}-local-2")
        app.screen.query_one(button, Button).press()
        await _wait_until(pilot, lambda: bool(notices), what="the failed load")
        await pilot.pause()
        window = app.screen.study_window_widget
        picker = app.screen.query_one(f"#{item}-select", Select)
        assert picker.value == f"{item}-local-2"
        assert app.pending_handoffs.has_pending(channel)
        del notices[:]
        kept = picker.value
        if newer == "start a review":
            await window.flashcards_controller.start_review()
            assert window.flashcards_controller.current_review_card
            await _to_the_dashboard_and_back(app, pilot, section)
            assert window.flashcards_controller.current_review_card
        elif newer == "create a deck":
            app.screen.query_one("#new-deck-name-input", Input).value = "Mine"
            await window.flashcards_controller.create_deck()
            kept = picker.value
            assert kept != "deck-local-2"
            await _to_the_dashboard_and_back(app, pilot, section)
        elif newer == "delete the deck":
            await window.flashcards_controller.delete_selected_deck()
            await _to_the_dashboard_and_back(app, pilot, section)
            kept = picker.value
            assert kept != "deck-local-2"
        elif newer == "attempt still starting":
            held = _hold(scope, "start_attempt")
            app.screen.query_one("#start-quiz-attempt-button", Button).press()
            await _reached(held.reached)
            reload = _hold(scope, "list_quizzes")
            for name in ("dashboard", section):
                app.screen.query_one(f"#view-{name}-btn", Button).press()
                await asyncio.sleep(0.2)
            held.release.set()
            async with asyncio.timeout(15):
                while not picker.disabled:  # noqa: ASYNC110 - no event
                    await asyncio.sleep(0.01)
            reload.release.set()  # Lands last, had it begun.
            await pilot.pause(0.3)
            assert picker.disabled
        elif newer == "attempt during the reload":
            held = _hold(scope, "list_quizzes")
            for name in ("dashboard", section):
                app.screen.query_one(f"#view-{name}-btn", Button).press()
                await asyncio.sleep(0.2)
            await _reached(held.reached)
            await window.quizzes_controller.start_attempt()
            held.release.set()
            await _wait_until(pilot, used_up, what="the reload")
            await pilot.pause(0.3)
            assert picker.disabled
        elif newer == "create a quiz":
            app.screen.query_one("#new-quiz-name-input", Input).value = "Mine"
            await window.quizzes_controller.create_quiz()
            kept = picker.value
            assert kept != "quiz-local-2"
            await _to_the_dashboard_and_back(app, pilot, section)
        else:
            await window.quizzes_controller.delete_quiz()
            await _to_the_dashboard_and_back(app, pilot, section)
            kept = "quiz-local-1"
        assert picker.value == kept
        assert used_up()
        assert not any("unavailable" in notice for notice in notices)
