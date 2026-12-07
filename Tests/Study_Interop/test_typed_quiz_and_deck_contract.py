"""The Study scope consumes the production client's typed responses on both surfaces."""

from types import SimpleNamespace

import pytest
from textual.widgets import Input

from Tests.UI.test_study_quizzes_screen import (
    _build_full_study_app,
    _disable_full_app_splash,
)
from tldw_chatbook.Study_Interop import (
    QuizScopeService,
    ServerQuizService,
    ServerStudyService,
    StudyScopeService,
)
from tldw_chatbook.Study_Interop.quiz_scope_service import QuizBackend
from tldw_chatbook.UI.Study_Window import StudyWindow
from tldw_chatbook.tldw_api import TLDWAPIClient


@pytest.fixture
async def quiz_api(monkeypatch):
    client = TLDWAPIClient("http://127.0.0.1:9")
    rows = [
        {"id": 7, "name": "Global", "total_questions": 1},
        {"id": 8, "name": "Scoped", "workspace_id": "w"},
        {"id": 9, "name": "Other", "workspace_id": "other"},
    ]
    question = {
        "id": 21,
        "quiz_id": 91,
        "question_type": "fill_blank",
        "question_text": "Which place?",
        "points": 1,
        "order_index": 0,
    }
    attempt = {
        "id": 26,
        "quiz_id": 91,
        "started_at": "2026-01-01T00:00:00Z",
        "total_possible": 1,
        "questions": [question],
        "answers": [{"question_id": 21, "user_answer": "Paris", "is_correct": True}],
    }
    calls = []

    async def request(method, path, **options):
        calls.append((method, path))
        if path == "/api/v1/quizzes" and method == "POST":
            row = {"id": 91, "name": options["json_data"]["name"], "total_questions": 1}
            rows.append(row)
            return row
        if path == "/api/v1/quizzes":
            workspace_id = options["params"].get("workspace_id")
            selected = [row for row in rows if row.get("workspace_id") == workspace_id]
            return {"items": selected, "count": len(selected)}
        if path.endswith("/questions"):
            return {"items": [question], "count": 1}
        if path.endswith("/attempts") and method == "GET":
            return {"items": [], "count": 0}
        if path.endswith("/attempts") or path.endswith("/attempts/26"):
            return attempt
        raise AssertionError((method, path))

    monkeypatch.setattr(client, "_request", request)
    try:
        yield QuizScopeService(server_service=ServerQuizService(client)), calls
    finally:
        await client.close()


async def test_quiz_scope_consumes_real_typed_list_writes_and_nested_records(quiz_api):
    scope, called = quiz_api
    global_rows = await scope.list_quizzes(mode="server", scope_type="global")
    workspace_rows = await scope.list_quizzes(
        mode="server", scope_type="workspace", workspace_id="w"
    )
    assert [r["backing_id"] for r in global_rows] == ["7"]
    assert [r["backing_id"] for r in workspace_rows] == ["8"]
    assert (await scope.create_quiz(mode="server", name="Geography"))[
        "backing_id"
    ] == "91"
    assert (await scope.list_questions(mode="server", quiz_id=91))[0][
        "backing_id"
    ] == "21"
    attempt = await scope.start_attempt(mode="server", quiz_id=91)
    assert attempt["backing_id"] == "26"
    assert attempt["questions"][0]["backing_id"] == "21"
    assert attempt["answers"][0]["question_record_id"] == "server:quiz_question:21"
    assert sum(method == "POST" for method, _ in called) == 2


@pytest.mark.bootstrap_profile
async def test_mounted_quiz_create_and_start_publish_each_returned_id_once(
    quiz_api, monkeypatch
):
    _disable_full_app_splash.__wrapped__(monkeypatch)
    scope, called = quiz_api
    notices = []
    app = _build_full_study_app(
        SimpleNamespace(
            study_scope_service=None,
            study_quiz_scope_service=scope,
            current_runtime_backend="server",
            notify=lambda note, **kwargs: notices.append(str(note)),
        )
    )
    async with app.run_test(size=(145, 52)) as pilot:
        await pilot.click("#view-quizzes-btn")
        await pilot.pause()
        controller = app.screen.query_one(StudyWindow).quizzes_controller
        name = app.screen.query_one("#new-quiz-name-input", Input)
        name.value = "Geography"
        app.screen.query_one("#create-quiz-button").focus()
        await pilot.press("enter")
        await pilot.pause()
        assert name.value == ""
        assert controller._selected_quiz_id() == "91"
        app.screen.query_one("#start-quiz-attempt-button").focus()
        await pilot.press("enter")
        await pilot.pause()
        assert str(controller.current_attempt_id) == "26"
        assert sum(method == "POST" for method, _ in called) == 2
        assert all("failed" not in message.lower() for message in notices)


@pytest.mark.parametrize("mode", list(QuizBackend))
def test_quiz_backend_enum_uses_the_same_routing_as_its_value(mode):
    scope = QuizScopeService()
    assert scope._resolve_backend(mode) is scope._resolve_backend(mode.value)
    assert scope.list_unsupported_capabilities(
        mode=mode
    ) == scope.list_unsupported_capabilities(mode=mode.value)
    assert scope._resolve_backend(None) is QuizBackend.LOCAL
    with pytest.raises(ValueError, match="Invalid quiz backend"):
        scope._resolve_backend("typo")


@pytest.mark.parametrize("size", [500, 5000])
@pytest.mark.parametrize("workspace_id", [None, "w"])
async def test_quiz_picker_requests_the_selected_page(monkeypatch, size, workspace_id):
    client = TLDWAPIClient("http://127.0.0.1:9")
    calls = []
    rows = [
        {"id": i, "name": f"Selected {i}", "workspace_id": "w" if i % 2 else None}
        for i in range(size)
    ]
    matching = [row for row in rows if row["workspace_id"] == workspace_id]

    async def request(method, path, *, params):
        assert (method, path) == ("GET", "/api/v1/quizzes")
        selected = [
            row for row in rows if row["workspace_id"] == params.get("workspace_id")
        ]
        items = selected[params["offset"] : params["offset"] + params["limit"]]
        calls.append((params, len(items)))
        return {"items": items, "count": len(selected)}

    monkeypatch.setattr(client, "_request", request)
    scope = QuizScopeService(server_service=ServerQuizService(client))
    try:
        for offset in (0, 17, len(matching) - 3):
            calls.clear()
            result = await scope.list_quizzes(
                mode="server",
                scope_type="workspace" if workspace_id else "global",
                workspace_id=workspace_id,
                q="Selected",
                limit=100,
                offset=offset,
            )
            expected = matching[offset : offset + 100]
            assert [row["backing_id"] for row in result] == [
                str(row["id"]) for row in expected
            ]
            params = {
                "q": "Selected",
                "limit": 100,
                "offset": offset,
                "include_workspace_items": False,
            }
            if workspace_id:
                params["workspace_id"] = workspace_id
            assert calls == [(params, len(expected))]
    finally:
        await client.close()


async def test_quiz_picker_rewinds_when_server_ignores_scope_filters(monkeypatch):
    client = TLDWAPIClient("http://127.0.0.1:9")
    rows = [
        {"id": 1, "name": "WS A", "workspace_id": "w"},
        {"id": 2, "name": "WS B", "workspace_id": "w"},
        {"id": 3, "name": "Global 0", "workspace_id": None},
        {"id": 4, "name": "Global 1", "workspace_id": None},
    ]

    async def request(method, path, *, params):
        assert (method, path) == ("GET", "/api/v1/quizzes")
        # Older server ignores workspace_id / include_workspace_items and slices mixed rows.
        items = rows[params["offset"] : params["offset"] + params["limit"]]
        return {"items": items, "count": len(rows)}

    monkeypatch.setattr(client, "_request", request)
    scope = QuizScopeService(server_service=ServerQuizService(client))
    try:
        result = await scope.list_quizzes(
            mode="server",
            scope_type="global",
            limit=2,
            offset=1,
        )
        assert [row["backing_id"] for row in result] == ["4"]
    finally:
        await client.close()


@pytest.mark.parametrize("size", [500, 1000, 5000])
@pytest.mark.parametrize(("scope_type", "ws"), [("global", None), ("workspace", "w")])
async def test_deck_picker_reads_one_scoped_page_from_typed_client(
    monkeypatch, size, scope_type, ws
):
    client = TLDWAPIClient("http://127.0.0.1:9")
    rows = [
        {"id": i, "name": f"Deck {i}", "workspace_id": None if i % 2 == 0 else "w"}
        for i in range(size)
    ]
    matched = [r for r in rows if r["workspace_id"] == ws]
    calls = []

    async def request(method, path, *, params):
        assert (method, path) == ("GET", "/api/v1/flashcards/decks")
        calls.append(params)
        if params.get("workspace_id"):
            found = [r for r in rows if r["workspace_id"] == params["workspace_id"]]
        elif params.get("include_workspace_items") is False:
            found = [r for r in rows if r["workspace_id"] is None]
        else:
            found = rows
        return found[params["offset"] : params["offset"] + params["limit"]]

    monkeypatch.setattr(client, "_request", request)
    try:
        scope = StudyScopeService(
            local_service=None, server_service=ServerStudyService(client)
        )
        for offset in (0, 17):
            calls.clear()
            result = await scope.list_decks(
                mode="server",
                scope_type=scope_type,
                workspace_id=ws,
                limit=100,
                offset=offset,
            )
            assert [r["backing_id"] for r in result] == [
                r["id"] for r in matched[offset : offset + 100]
            ]
            assert len(calls) == 1
    finally:
        await client.close()
