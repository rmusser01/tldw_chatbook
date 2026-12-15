"""Exercise Studio comparison and review through Textual's mounted controls."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from textual.app import App
from textual.widgets import Button, Input, Select, SelectionList, Static, TextArea
from textual.widgets.select import InvalidSelectValueError

from Tests.UI.pump_probe import until


class StudioApp(App):
    def __init__(self, service):
        super().__init__()
        self.studio = service
        self.account = object()

    def on_mount(self):
        from tldw_chatbook.Widgets.Library.studio_compare_modal import (
            StudioCompareModal,
        )

        self.push_screen(StudioCompareModal(self.studio, lambda: self.account))


def studio_service(*, supports_save=True):
    return SimpleNamespace(
        list_projects=AsyncMock(return_value={"data": [{"id": 8, "name": "Minutes"}]}),
        list_prompts=AsyncMock(
            return_value={
                "data": [
                    {
                        "id": 35,
                        "name": "Rewrite",
                        "version_number": 3,
                        "parent_version_id": 18,
                    }
                ]
            }
        ),
        get_prompt_lineage=AsyncMock(
            return_value={
                "data": [
                    {"id": 18, "name": "Original", "version_number": 2},
                    {
                        "id": 35,
                        "name": "Rewrite",
                        "version_number": 3,
                        "parent_version_id": 18,
                    },
                ],
                "metadata": {"reviewed_case_capture_v1": supports_save},
            }
        ),
        execute_prompt=AsyncMock(),
        create_test_case=AsyncMock(),
        list_test_cases=AsyncMock(),
    )


async def choose_loaded_option(app, selector, value):
    def select_when_loaded():
        if not app.screen.query(selector):
            return False
        try:
            app.screen.query_one(selector, Select).value = value
        except InvalidSelectValueError:
            return False
        return True

    assert await until(select_when_loaded, seconds=10.0), (
        f"{selector} did not load option {value}"
    )


async def choose_versions(app, pilot):
    await choose_loaded_option(app, "#project", 8)
    await choose_loaded_option(app, "#candidate", 35)
    screen = app.screen
    assert await until(
        lambda: screen.query_one("#baseline", Select).value == 18
        and not screen.query_one("#compare", Button).disabled,
        seconds=10.0,
    ), "The candidate's parent did not become the comparison baseline"
    app.screen.query_one("#variables", TextArea).text = '{"q":"original"}'
    app.screen.query_one("#provider", Input).value = "local"
    app.screen.query_one("#model", Input).value = "mock"
    await pilot.pause()


async def open_scoring(app, case_ids):
    app.screen.query_one("#score", Button).press()
    assert await until(
        lambda: bool(app.screen.query("#cases"))
        and app.screen.query_one("#cases", SelectionList).selected == case_ids,
        seconds=5.0,
    ), "Scoring dialog did not load the selected project cases"
    return app.screen


async def wait_for_text(screen, selector, expected):
    widget = screen.query_one(selector, Static)
    assert await until(lambda: expected in str(widget.content), seconds=5.0), (
        f"{selector} shows {widget.content!r}, expected {expected!r}"
    )


@pytest.mark.asyncio
async def test_compare_retry_and_account_change():
    service = studio_service(supports_save=False)
    calls = []

    async def execute(request):
        future = asyncio.get_running_loop().create_future()
        calls.append((request, future))
        return await future

    service.execute_prompt.side_effect = execute
    app = StudioApp(service)
    async with app.run_test(size=(62, 34)) as pilot:
        await choose_versions(app, pilot)
        app.screen.query_one("#compare", Button).press()
        await pilot.pause()
        assert [req["prompt_id"] for req, _ in calls] == [18, 35]
        calls[1][1].set_result({"output": "Sam"})
        await pilot.pause()
        assert "Sam" in str(app.screen.query_one("#candidate-output", Static).content)
        assert app.screen.query_one("#save-candidate", Button).disabled
        calls[0][1].set_result({"output": "  "})
        await pilot.pause()
        assert not app.screen.query_one("#retry-baseline", Button).disabled
        app.screen.query_one("#variables", TextArea).text = '{"q":"edited"}'
        app.screen.query_one("#retry-baseline", Button).press()
        await pilot.pause()
        assert calls[2][0] == {
            "prompt_id": 18,
            "inputs": {"q": "original"},
            "provider": "local",
            "model": "mock",
        }
        app.account = object()
        calls[2][1].set_result({"output": "Private old result"})
        await pilot.pause()
        assert not app.screen.query("#baseline-output") or "Private" not in str(
            app.screen.query_one("#baseline-output", Static).content
        )


@pytest.mark.asyncio
async def test_review_draft_cancel_then_confirm_replay():
    service = studio_service()
    service.execute_prompt.side_effect = [{"output": "Unassigned"}, {"output": "Sam"}]
    service.create_test_case.side_effect = [TimeoutError(), {"id": 91}]
    app = StudioApp(service)
    async with app.run_test(size=(84, 38)) as pilot:
        await choose_versions(app, pilot)
        app.screen.query_one("#compare", Button).press()
        await pilot.pause()
        app.screen.query_one("#save-candidate", Button).press()
        await pilot.pause()
        assert app.screen.query_one("#expected", TextArea).text == ""
        app.screen.query_one("#cancel-draft", Button).press()
        await pilot.pause()
        service.create_test_case.assert_not_awaited()
        app.screen.query_one("#save-candidate", Button).press()
        await pilot.pause()
        app.screen.query_one("#case-input", TextArea).text = '{"q":"edited"}'
        app.screen.query_one("#note", TextArea).text = "No speaker accepted ownership."
        app.screen.query_one("#expected", TextArea).text = "Unassigned"
        app.screen.query_one("#confirm-case", Button).press()
        await pilot.pause()
        app.screen.query_one("#confirm-case", Button).press()
        await pilot.pause()
        first, retry = [
            call.args[0] for call in service.create_test_case.await_args_list
        ]
        assert first == retry
        assert first["review_capture"]["run_inputs"] == {"q": "original"}
        assert first["review_capture"]["observed_output"] == "Sam"
        assert first["inputs"] == {"q": "edited"}
        assert first["expected_outputs"] == {"response": "Unassigned"}
        assert "91" in str(app.screen.query_one("#feedback", Static).content)


@pytest.mark.asyncio
async def test_family_case_reruns_selected_version_and_opens_manual_history():
    service = studio_service()
    service.list_test_cases.return_value = {
        "data": [{"id": 90, "description": "No owner"}]
    }
    service.get_test_case = AsyncMock(
        return_value={
            "id": 90,
            "inputs": {"q": "latest"},
            "description": "No owner",
            "review_capture": {
                "run_inputs": {"q": "original"},
                "observed_output": "Sam",
                "source_prompt_id": 12,
                "grading_mode": "human_review",
            },
        }
    )
    scores = {
        "aggregate_score": None,
        "grading_mode": "human_review",
        "outcome": "human_review",
    }
    service.run_test_cases = AsyncMock(
        return_value={
            "results": [
                {
                    "id": 901,
                    "test_case_id": 90,
                    "scores": scores,
                    "actual": {"response": "Unassigned"},
                }
            ]
        }
    )
    service.get_test_run = AsyncMock(
        return_value={
            "id": 901,
            "test_case_id": 90,
            "prompt_id": 35,
            "outputs": {"response": "Unassigned"},
            "scores": scores,
        }
    )
    app = StudioApp(service)
    async with app.run_test(size=(80, 24)) as pilot:
        await choose_versions(app, pilot)
        app.screen.query_one("#family-cases", Button).press()
        await pilot.pause()
        assert service.list_test_cases.call_args.kwargs["family_prompt_id"] == 35
        app.screen.query_one("#case", Select).value = 90
        await pilot.pause()
        assert "Sam" in str(app.screen.query_one("#evidence", Static).content)
        app.screen.query_one("#rerun", Button).press()
        await pilot.pause()
        assert service.run_test_cases.call_args.args[0] == {
            "project_id": 8,
            "prompt_id": 35,
            "test_case_ids": [90],
            "provider": "local",
            "model": "mock",
        }
        app.screen.query_one("#run-history", Button).press()
        await pilot.pause()
        assert "Human review" in str(
            app.screen.query_one("#run-detail", Static).content
        )
        assert "Unassigned" in str(app.screen.query_one("#run-detail", Static).content)
        service.get_test_run.assert_awaited_once_with(901)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error_body",
    [None, ["unavailable"], "unavailable"],
    ids=["timeout", "array", "string"],
)
async def test_held_out_preview_launch_replay_and_report(error_body):
    from tldw_chatbook.tldw_api.exceptions import APIResponseError

    launch_error = (
        TimeoutError()
        if error_body is None
        else APIResponseError(503, "Unavailable", response_data=error_body)
    )
    service = studio_service()
    service.list_test_cases.return_value = {"data": [{"id": i} for i in (2, 3, 4)]}
    service.list_optimizations = AsyncMock(return_value={"data": []})
    service.preview_bootstrap = AsyncMock(
        return_value={
            "protocol": "bootstrap_holdout_v1",
            "ready": True,
            "digest": "f" * 64,
            "raw_count": 3,
            "eligible_count": 3,
            "training_ids": [3],
            "held_out_ids": [2, 4],
            "exclusions": [],
            "aliases": {},
            "model_config": {"model": "mock", "provider": "local"},
            "target_metric": "aggregate_score",
        }
    )
    service.create_optimization = AsyncMock(
        side_effect=[
            launch_error,
            {"optimization": {"id": 51}, "job_id": "job-1"},
        ]
    )
    report = {
        "id": 51,
        "status": "completed",
        "final_metrics": {
            "held_out": {
                "protocol": "bootstrap_holdout_v1",
                "graded_pair_count": 2,
                "held_out_count": 2,
                "eligible_count": 3,
                "gained": 1,
                "regressed": 0,
                "unchanged": 1,
                "incomplete": 0,
                "failed_side_count": 0,
                "not_run_side_count": 0,
                "baseline_mean": 0.5,
                "candidate_mean": 1.0,
                "recommended_prompt_id": 71,
                "decision_reason": "candidate_improved",
                "pairs": [
                    {
                        "case_id": 2,
                        "grader": "exact_response",
                        "baseline": {"outcome": "graded", "score": 0, "run_id": 80},
                        "candidate": {
                            "outcome": "graded",
                            "score": 1,
                            "run_id": 81,
                        },
                    }
                ],
            }
        },
    }
    service.get_optimization = AsyncMock(
        side_effect=[{"id": 51, "status": "running"}, report]
    )
    app = StudioApp(service)
    async with app.run_test(size=(80, 24)) as pilot:
        await choose_versions(app, pilot)
        scoring = await open_scoring(app, [2, 3, 4])
        scoring.query_one("#preview", Button).press()
        await wait_for_text(scoring, "#split", "Training: 3")
        service.create_optimization.assert_not_called()
        launch = scoring.query_one("#launch", Button)
        launch.press()
        await wait_for_text(scoring, "#feedback", "Retry to recover the same job")
        launch.press()
        await wait_for_text(scoring, "#feedback", "Optimization #51")
        first, second = service.create_optimization.await_args_list
        assert first == second
        assert first.kwargs["idempotency_key"]
        assert first.args[0]["preview_digest"] == "f" * 64
        await wait_for_text(scoring, "#report", "Optimization running")
        scoring.query_one("#refresh-report", Button).press()
        await wait_for_text(scoring, "#report", "2 of 2 pairs graded")
        assert "candidate_improved" in str(scoring.query_one("#report", Static).content)


@pytest.mark.asyncio
@pytest.mark.parametrize("width", [80, 120])
async def test_library_entry_keyboard_results_and_clear_project(width, monkeypatch):
    import json
    from datetime import datetime, timezone
    import httpx
    from tldw_chatbook.Library.library_prompts_state import build_prompts_list_state
    from tldw_chatbook.Prompt_Studio_Interop import (
        PromptStudioScopeService,
        ServerPromptStudioService,
    )
    from tldw_chatbook.UI.Screens.library_screen import LibraryScreen
    from tldw_chatbook.Widgets.Library.library_prompts_canvas import (
        LibraryPromptsListCanvas,
    )
    from tldw_chatbook.tldw_api import TLDWAPIClient

    versions = [
        {"id": 18, "uuid": "v-18", "name": "Original", "version_number": 2},
        {
            "id": 35,
            "uuid": "v-35",
            "name": "Rewrite",
            "version_number": 3,
            "parent_version_id": 18,
        },
    ]
    executed = []

    def respond(request):
        path = request.url.path
        if path.endswith("/projects/"):
            data = [{"id": 8, "name": "Minutes"}]
        elif path.endswith("/prompts/list/8"):
            data = versions
        elif path.endswith("/prompts/35/lineage"):
            return httpx.Response(
                200,
                json={
                    "success": True,
                    "data": versions,
                    "metadata": {"reviewed_case_capture_v1": True, "family_uuid": "f"},
                },
            )
        elif path.endswith("/prompts/execute"):
            body = json.loads(request.content)
            executed.append(body)
            return httpx.Response(
                200, json={"output": "Sam" if body["prompt_id"] == 35 else "Unassigned"}
            )
        else:
            return httpx.Response(404)
        return httpx.Response(200, json={"success": True, "data": data})

    client = TLDWAPIClient("http://studio.test")
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(respond), base_url="http://studio.test"
    ) as http:
        monkeypatch.setattr(client, "_get_client", AsyncMock(return_value=http))

        class LibraryApp(App):
            open_library_prompt_studio = LibraryScreen.open_library_prompt_studio

            def compose(self):
                self.app_instance = self
                self.prompt_studio_scope_service = PromptStudioScopeService(
                    server_service=ServerPromptStudioService(client=client)
                )
                self.server_context_provider = SimpleNamespace(
                    build_client=lambda: client
                )
                state = build_prompts_list_state(
                    [{"id": 999, "name": "Catalog record"}],
                    query="",
                    sort="name",
                    now=datetime.now(timezone.utc),
                )
                yield LibraryPromptsListCanvas(state, selected_prompt_id=999)

        app = LibraryApp()
        async with app.run_test(size=(width, 24)) as pilot:
            app.query_one("#library-open-prompt-studio", Button).press()
            await choose_versions(app, pilot)
            compare = app.screen.query_one("#compare", Button)
            compare.focus()
            await pilot.press("enter")
            await wait_for_text(app.screen, "#baseline-output", "Unassigned")
            await wait_for_text(app.screen, "#candidate-output", "Sam")
            assert [body["prompt_id"] for body in executed] == [18, 35]
            reachable = set()
            for _ in range(7):
                await pilot.press("tab")
                reachable.add(app.focused.id)
            assert {"baseline-output", "candidate-output"} <= reachable
            app.screen.query_one("#project", Select).clear()
            await pilot.pause()
            assert app.screen.query_one("#compare", Button).disabled
            assert app.screen.query_one("#save-candidate", Button).disabled
            assert "Sam" not in str(
                app.screen.query_one("#candidate-output", Static).content
            )


def test_report_displays_incomplete_pairs_and_legacy_run():
    from tldw_chatbook.Widgets.Library.studio_scoring_modal import report_text

    text, runs = report_text(
        {
            "status": "cancelled",
            "final_metrics": {
                "held_out": {
                    "protocol": "bootstrap_holdout_v1",
                    "graded_pair_count": 8,
                    "held_out_count": 10,
                    "eligible_count": 50,
                    "gained": 1,
                    "regressed": 1,
                    "unchanged": 6,
                    "incomplete": 2,
                    "failed_side_count": 1,
                    "not_run_side_count": 2,
                    "baseline_mean": None,
                    "candidate_mean": None,
                    "recommended_prompt_id": 2,
                    "decision_reason": "incomplete_coverage",
                    "pairs": [
                        {
                            "case_id": 7,
                            "grader": "program",
                            "baseline": {"outcome": "graded", "score": 0, "run_id": 51},
                            "candidate": {"outcome": "failed", "reason": "timeout"},
                        },
                        {
                            "case_id": 8,
                            "grader": "program",
                            "baseline": {"outcome": "not_run", "reason": "cancelled"},
                            "candidate": {"outcome": "not_run", "reason": "cancelled"},
                        },
                    ],
                }
            },
        }
    )
    assert "8 of 10 pairs graded" in text
    assert "Failed sides 1 · not run 2" in text
    assert "score 0" in text and "timeout" in text and "cancelled" in text
    assert "Mean score" not in text
    assert runs[0][1] == 51
    assert (
        "Unverified"
        in report_text({"status": "completed", "final_metrics": {"accuracy": 1.0}})[0]
    )


@pytest.mark.asyncio
async def test_stale_preview_and_insufficient_groups_require_new_preview():
    from tldw_chatbook.tldw_api.exceptions import APIResponseError

    service = studio_service()
    service.list_test_cases.return_value = {"data": [{"id": i} for i in (1, 2, 3)]}
    service.list_optimizations = AsyncMock(return_value={"data": []})
    insufficient = {
        "ready": False,
        "protocol": "bootstrap_holdout_v1",
        "digest": "d",
        "raw_count": 3,
        "eligible_count": 1,
        "training_ids": [],
        "held_out_ids": [],
        "model_config": {"model": "mock", "provider": "local"},
        "target_metric": "aggregate_score",
        "aliases": {"1": [2, 3]},
        "exclusions": [],
    }
    service.preview_bootstrap = AsyncMock(
        side_effect=[
            insufficient,
            {
                **insufficient,
                "ready": True,
                "eligible_count": 3,
                "training_ids": [3],
                "held_out_ids": [1, 2],
                "aliases": {},
            },
        ]
    )
    service.create_optimization = AsyncMock(
        side_effect=APIResponseError(
            409, "Changed", response_data={"detail": {"code": "preview_changed"}}
        )
    )
    app = StudioApp(service)
    async with app.run_test() as pilot:
        await choose_versions(app, pilot)
        scoring = await open_scoring(app, [1, 2, 3])
        preview = scoring.query_one("#preview", Button)
        launch = scoring.query_one("#launch", Button)
        preview.press()
        await wait_for_text(scoring, "#split", "2, 3")
        assert launch.disabled
        preview.press()
        assert await until(lambda: not launch.disabled, seconds=5.0), (
            "The refreshed preview did not enable launch"
        )
        launch.press()
        await wait_for_text(scoring, "#feedback", "Preview again")
        assert launch.disabled
        service.create_optimization.assert_awaited_once()


@pytest.mark.asyncio
async def test_changed_confirmation_after_lost_response_uses_new_capture():
    service = studio_service()
    service.execute_prompt.return_value = {"output": "Observed"}
    service.create_test_case.side_effect = [TimeoutError(), {"id": 62}]
    app = StudioApp(service)
    async with app.run_test() as pilot:
        await choose_versions(app, pilot)
        app.screen.query_one("#compare", Button).press()
        await pilot.pause()
        app.screen.query_one("#save-candidate", Button).press()
        await pilot.pause()
        app.screen.query_one("#grading", Select).value = "human_review"
        app.screen.query_one("#case-input", TextArea).text = '{"value": 1}'
        app.screen.query_one("#confirm-case", Button).press()
        await pilot.pause()
        app.screen.query_one("#case-input", TextArea).text = '{"value": true}'
        app.screen.query_one("#confirm-case", Button).press()
        await pilot.pause()
        first, second = [
            call.args[0] for call in service.create_test_case.await_args_list
        ]
        assert (
            first["review_capture"]["capture_uuid"]
            != second["review_capture"]["capture_uuid"]
        )
        assert "expected_outputs" not in second


@pytest.mark.asyncio
async def test_nonfinite_template_input_is_rejected_before_execute():
    service = studio_service()
    app = StudioApp(service)
    async with app.run_test() as pilot:
        await choose_versions(app, pilot)
        app.screen.query_one("#variables", TextArea).text = '{"q": 1e9000}'
        app.screen.query_one("#compare", Button).press()
        await pilot.pause()
        service.execute_prompt.assert_not_awaited()
        assert "JSON object" in str(app.screen.query_one("#feedback", Static).content)


@pytest.mark.asyncio
async def test_clearing_case_or_run_removes_evidence_and_invalidates_pending_detail():
    service = studio_service()
    service.list_test_cases.return_value = {"data": [{"id": 90}]}
    service.get_test_case = AsyncMock(
        return_value={
            "id": 90,
            "inputs": {},
            "review_capture": {
                "source_prompt_id": 18,
                "run_inputs": {},
                "observed_output": "old evidence",
                "grading_mode": "human_review",
            },
        }
    )
    service.list_test_runs = AsyncMock(
        return_value={
            "data": [
                {"id": 81, "test_case_id": 90, "prompt_id": 18},
                {"id": 82, "test_case_id": 90, "prompt_id": 35},
            ]
        }
    )
    wait_for_detail = asyncio.get_running_loop().create_future()

    async def get_run(run_id):
        if run_id == 82:
            await wait_for_detail
        return {"id": run_id, "outputs": {"response": f"old answer {run_id}"}}

    service.get_test_run = AsyncMock(side_effect=get_run)
    service.run_test_cases = AsyncMock()
    app = StudioApp(service)
    async with app.run_test() as pilot:
        await choose_versions(app, pilot)
        app.screen.query_one("#family-cases", Button).press()
        await pilot.pause()
        cases = app.screen.query_one("#case", Select)
        cases.value = 90
        await pilot.pause()
        app.screen.query_one("#browse-history", Button).press()
        await pilot.pause()
        history = app.screen.query_one("#prior-run", Select)
        history.value = 81
        await pilot.pause()
        assert "old answer 81" in str(
            app.screen.query_one("#run-detail", Static).content
        )
        history.value = 82
        await pilot.pause()
        history.clear()
        await pilot.pause()
        wait_for_detail.set_result(None)
        await pilot.pause()
        assert str(app.screen.query_one("#run-detail", Static).content) == ""
        cases.clear()
        await pilot.pause()
        assert str(app.screen.query_one("#evidence", Static).content) == ""
        assert app.screen.query_one("#rerun", Button).disabled
        app.screen.query_one("#rerun", Button).press()
        await pilot.pause()
        service.run_test_cases.assert_not_awaited()


@pytest.mark.asyncio
async def test_clearing_report_selection_removes_prior_report():
    service = studio_service()
    service.list_test_cases.return_value = {"data": []}
    service.list_optimizations = AsyncMock(
        return_value={"data": [{"id": 66, "optimizer_type": "bootstrap"}]}
    )
    service.get_optimization = AsyncMock(return_value={"status": "completed"})
    app = StudioApp(service)
    async with app.run_test() as pilot:
        await choose_versions(app, pilot)
        app.screen.query_one("#score", Button).press()
        await pilot.pause()
        reports = app.screen.query_one("#saved-reports", Select)
        reports.value = 66
        await pilot.pause()
        assert "Unverified" in str(app.screen.query_one("#report", Static).content)
        reports.clear()
        await pilot.pause()
        assert str(app.screen.query_one("#report", Static).content) == ""
        assert app.screen.query_one("#refresh-report", Button).disabled


@pytest.mark.asyncio
async def test_late_comparison_reply_survives_removed_result_control():
    service = studio_service()
    baseline = asyncio.get_running_loop().create_future()

    async def execute(request):
        if request["prompt_id"] == 18:
            return await baseline
        return {"output": "Candidate answer"}

    service.execute_prompt.side_effect = execute
    app = StudioApp(service)
    async with app.run_test() as pilot:
        await choose_versions(app, pilot)
        app.screen.query_one("#compare", Button).press()
        await pilot.pause()
        await app.screen.query_one("#baseline-output", Static).remove()
        baseline.set_result({"output": "Baseline answer"})
        await pilot.pause()
        app.screen.query_one("#save-candidate", Button).press()
        await pilot.pause()
        assert app.screen.query_one("#confirm-case", Button).is_attached
