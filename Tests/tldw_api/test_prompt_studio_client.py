import json
from unittest.mock import AsyncMock

import httpx
import pytest
from pydantic import ValidationError

from tldw_chatbook.tldw_api import (
    PromptStudioCompareStrategiesRequest,
    PromptStudioEvaluationCreate,
    PromptStudioEvaluationListResponse,
    PromptStudioEvaluationResponse,
    PromptStudioOptimizationConfig,
    PromptStudioOptimizationCreate,
    PromptStudioOptimizationIterationCreate,
    PromptStudioOptimizationSimpleCreateRequest,
    PromptStudioPromptConvertRequest,
    PromptStudioPromptCreate,
    PromptStudioPromptExecuteRequest,
    PromptStudioPromptPreviewRequest,
    PromptStudioPromptUpdate,
    PromptStudioProjectCreate,
    PromptStudioProjectUpdate,
    PromptStudioRunTestCasesRequest,
    PromptStudioStandardResponse,
    PromptStudioStatusResponse,
    PromptStudioTestCaseBase,
    PromptStudioTestCaseBulkCreate,
    PromptStudioTestCaseCreate,
    PromptStudioTestCaseExportRequest,
    PromptStudioTestCaseImportRequest,
    PromptStudioTestCaseUpdate,
    ReadingExportResponse,
    TLDWAPIClient,
)


@pytest.mark.asyncio
async def test_prompt_studio_projects_prompts_and_test_cases_routes(monkeypatch):
    client = TLDWAPIClient("http://localhost:8000")
    mocked = AsyncMock(
        side_effect=[
            {
                "success": True,
                "data": {"id": 1, "name": "Eval Lab", "status": "active"},
            },
            {
                "success": True,
                "data": [{"id": 1, "name": "Eval Lab", "status": "active"}],
                "metadata": {"page": 2, "per_page": 10, "total": 1, "total_pages": 1},
            },
            {"success": True, "data": {"id": 1, "name": "Eval Lab"}},
            {
                "success": True,
                "data": {"id": 1, "name": "Eval Lab v2", "status": "active"},
            },
            {"success": True, "data": {"message": "Project soft deleted"}},
            {"success": True, "data": {"id": 1, "status": "archived"}},
            {"success": True, "data": {"id": 1, "status": "active"}},
            {"success": True, "data": {"prompt_count": 2, "test_case_count": 3}},
            {
                "success": True,
                "data": {
                    "id": 11,
                    "project_id": 1,
                    "name": "Summarizer",
                    "version_number": 1,
                },
            },
            {
                "success": True,
                "data": [
                    {
                        "id": 11,
                        "project_id": 1,
                        "name": "Summarizer",
                        "version_number": 1,
                    }
                ],
                "metadata": {"page": 1, "per_page": 20, "total": 1, "total_pages": 1},
            },
            {
                "success": True,
                "data": {
                    "id": 11,
                    "project_id": 1,
                    "name": "Summarizer",
                    "version_number": 1,
                },
            },
            {
                "success": True,
                "data": {
                    "id": 12,
                    "project_id": 1,
                    "name": "Summarizer",
                    "version_number": 2,
                },
            },
            {
                "success": True,
                "data": [
                    {"id": 11, "version_number": 1},
                    {"id": 12, "version_number": 2},
                ],
            },
            {
                "success": True,
                "data": {
                    "id": 13,
                    "project_id": 1,
                    "name": "Summarizer",
                    "version_number": 3,
                },
            },
            {
                "success": True,
                "data": {"assembled_messages": [{"role": "user", "content": "Hi"}]},
            },
            {
                "success": True,
                "data": {"prompt_format": "structured", "prompt_schema_version": 1},
            },
            {"output": "ok", "tokens_used": 7, "execution_time": 0.2},
            {
                "success": True,
                "data": {
                    "id": 21,
                    "project_id": 1,
                    "name": "Smoke",
                    "inputs": {"text": "Hi"},
                },
            },
            {
                "success": True,
                "data": [
                    {
                        "id": 21,
                        "project_id": 1,
                        "name": "Smoke",
                        "inputs": {"text": "Hi"},
                    }
                ],
                "metadata": {"page": 1, "per_page": 20, "total": 1, "total_pages": 1},
            },
            {
                "success": True,
                "data": {
                    "id": 21,
                    "project_id": 1,
                    "name": "Smoke",
                    "inputs": {"text": "Hi"},
                },
            },
            {
                "success": True,
                "data": {
                    "id": 21,
                    "project_id": 1,
                    "name": "Smoke v2",
                    "inputs": {"text": "Hi"},
                },
            },
            {"success": True, "data": {"message": "Test case soft deleted"}},
            {"success": True, "data": [{"id": 22}, {"id": 23}]},
            {
                "success": True,
                "data": {"imported": 2, "errors": [], "total_test_cases": 3},
            },
            {
                "success": True,
                "data": {
                    "format": "json",
                    "data": "[{}]",
                    "content_type": "application/json",
                },
            },
            {"success": True, "data": [{"id": 24, "is_generated": True}]},
            {"results": [{"test_case_id": 21, "passed": True}]},
        ]
    )
    monkeypatch.setattr(client, "_request", mocked)

    created_project = await client.create_prompt_studio_project(
        PromptStudioProjectCreate(
            name="Eval Lab", description="Prompt experiments", status="active"
        ),
        idempotency_key="project-key",
    )
    projects = await client.list_prompt_studio_projects(
        page=2,
        per_page=10,
        status="active",
        include_deleted=True,
        search="Eval",
    )
    project = await client.get_prompt_studio_project(1)
    updated_project = await client.update_prompt_studio_project(
        1,
        PromptStudioProjectUpdate(name="Eval Lab v2", status="active"),
    )
    deleted_project = await client.delete_prompt_studio_project(1, permanent=False)
    archived_project = await client.archive_prompt_studio_project(1)
    unarchived_project = await client.unarchive_prompt_studio_project(1)
    project_stats = await client.get_prompt_studio_project_stats(1)
    created_prompt = await client.create_prompt_studio_prompt(
        PromptStudioPromptCreate(
            project_id=1,
            name="Summarizer",
            system_prompt="Summarize clearly.",
            user_prompt="{{text}}",
        ),
        idempotency_key="prompt-key",
    )
    prompts = await client.list_prompt_studio_prompts(1, include_deleted=True)
    prompt = await client.get_prompt_studio_prompt(11)
    updated_prompt = await client.update_prompt_studio_prompt(
        11,
        PromptStudioPromptUpdate(
            system_prompt="Summarize tersely.", change_description="tighten"
        ),
    )
    prompt_history = await client.get_prompt_studio_prompt_history(11)
    reverted_prompt = await client.revert_prompt_studio_prompt(11, 1)
    preview = await client.preview_prompt_studio_prompt(
        PromptStudioPromptPreviewRequest(
            project_id=1, user_prompt="{{text}}", variables={"text": "Hi"}
        )
    )
    converted = await client.convert_prompt_studio_prompt(
        PromptStudioPromptConvertRequest(
            project_id=1, system_prompt="S", user_prompt="{{text}}"
        )
    )
    execution = await client.execute_prompt_studio_prompt(
        PromptStudioPromptExecuteRequest(
            prompt_id=11, inputs={"text": "Hi"}, provider="openai", model="gpt-4o-mini"
        )
    )
    created_case = await client.create_prompt_studio_test_case(
        PromptStudioTestCaseCreate(project_id=1, name="Smoke", inputs={"text": "Hi"})
    )
    cases = await client.list_prompt_studio_test_cases(
        1, is_golden=True, tags=["smoke", "gold"], search="Smoke"
    )
    case = await client.get_prompt_studio_test_case(21)
    updated_case = await client.update_prompt_studio_test_case(
        21,
        PromptStudioTestCaseUpdate(name="Smoke v2", is_golden=True),
    )
    deleted_case = await client.delete_prompt_studio_test_case(21)
    bulk_cases = await client.create_prompt_studio_test_cases_bulk(
        PromptStudioTestCaseBulkCreate(
            project_id=1, test_cases=[PromptStudioTestCaseBase(name="A", inputs={})]
        )
    )
    imported_cases = await client.import_prompt_studio_test_cases(
        PromptStudioTestCaseImportRequest(project_id=1, format="json", data="[]")
    )
    exported_cases = await client.export_prompt_studio_test_cases(
        1,
        PromptStudioTestCaseExportRequest(
            format="json", include_golden_only=False, tag_filter=["smoke"]
        ),
    )
    generated_cases = await client.generate_prompt_studio_test_cases(
        project_id=1, prompt_id=11, num_cases=2
    )
    run_cases = await client.run_prompt_studio_test_cases(
        PromptStudioRunTestCasesRequest(
            project_id=1, prompt_id=11, test_case_ids=[21], model="gpt-4o-mini"
        )
    )

    assert mocked.await_args_list[0].args[:2] == (
        "POST",
        "/api/v1/prompt-studio/projects/",
    )
    assert mocked.await_args_list[0].kwargs["headers"] == {
        "Idempotency-Key": "project-key"
    }
    assert mocked.await_args_list[1].args[:2] == (
        "GET",
        "/api/v1/prompt-studio/projects/",
    )
    assert mocked.await_args_list[1].kwargs["params"] == {
        "page": 2,
        "per_page": 10,
        "status": "active",
        "include_deleted": "true",
        "search": "Eval",
    }
    assert mocked.await_args_list[3].args[:2] == (
        "PUT",
        "/api/v1/prompt-studio/projects/update/1",
    )
    assert mocked.await_args_list[3].kwargs["json_data"] == {
        "name": "Eval Lab v2",
        "status": "active",
    }
    assert mocked.await_args_list[4].args[:2] == (
        "DELETE",
        "/api/v1/prompt-studio/projects/delete/1",
    )
    assert mocked.await_args_list[4].kwargs["params"] == {"permanent": "false"}
    assert mocked.await_args_list[8].args[:2] == (
        "POST",
        "/api/v1/prompt-studio/prompts/create",
    )
    assert mocked.await_args_list[8].kwargs["headers"] == {
        "Idempotency-Key": "prompt-key"
    }
    assert mocked.await_args_list[9].args[:2] == (
        "GET",
        "/api/v1/prompt-studio/prompts/list/1",
    )
    assert mocked.await_args_list[9].kwargs["params"] == {
        "page": 1,
        "per_page": 20,
        "include_deleted": "true",
    }
    assert mocked.await_args_list[14].args[:2] == (
        "POST",
        "/api/v1/prompt-studio/prompts/preview",
    )
    assert mocked.await_args_list[16].args[:2] == (
        "POST",
        "/api/v1/prompt-studio/prompts/execute",
    )
    assert mocked.await_args_list[18].args[:2] == (
        "GET",
        "/api/v1/prompt-studio/test-cases/list/1",
    )
    assert mocked.await_args_list[18].kwargs["params"]["tags"] == "smoke,gold"
    assert mocked.await_args_list[22].args[:2] == (
        "POST",
        "/api/v1/prompt-studio/test-cases/bulk",
    )
    assert mocked.await_args_list[25].args[:2] == (
        "POST",
        "/api/v1/prompt-studio/test-cases/generate",
    )
    assert mocked.await_args_list[26].args[:2] == (
        "POST",
        "/api/v1/prompt-studio/test-cases/run",
    )
    assert isinstance(created_project, PromptStudioStandardResponse)
    assert projects.metadata["page"] == 2
    assert project.data["name"] == "Eval Lab"
    assert updated_project.data["name"] == "Eval Lab v2"
    assert deleted_project.data["message"] == "Project soft deleted"
    assert archived_project.data["status"] == "archived"
    assert unarchived_project.data["status"] == "active"
    assert project_stats.data["prompt_count"] == 2
    assert created_prompt.data["name"] == "Summarizer"
    assert prompts.data[0]["name"] == "Summarizer"
    assert prompt.data["id"] == 11
    assert updated_prompt.data["version_number"] == 2
    assert prompt_history.data[1]["version_number"] == 2
    assert reverted_prompt.data["version_number"] == 3
    assert preview.data["assembled_messages"][0]["content"] == "Hi"
    assert converted.data["prompt_format"] == "structured"
    assert execution.output == "ok"
    assert created_case.data["name"] == "Smoke"
    assert cases.data[0]["id"] == 21
    assert case.data["inputs"]["text"] == "Hi"
    assert updated_case.data["name"] == "Smoke v2"
    assert deleted_case.data["message"] == "Test case soft deleted"
    assert bulk_cases.data[1]["id"] == 23
    assert imported_cases.data["imported"] == 2
    assert exported_cases.data["content_type"] == "application/json"
    assert generated_cases.data[0]["is_generated"] is True
    assert run_cases.results[0]["passed"] is True


@pytest.mark.asyncio
async def test_prompt_studio_evaluations_optimizations_and_status_routes(monkeypatch):
    client = TLDWAPIClient("http://localhost:8000")
    mocked = AsyncMock(
        side_effect=[
            {
                "id": 31,
                "project_id": 1,
                "prompt_id": 11,
                "status": "running",
                "metrics": {},
                "config": {},
                "tags": [],
            },
            {
                "evaluations": [
                    {
                        "id": 31,
                        "project_id": 1,
                        "prompt_id": 11,
                        "status": "running",
                        "metrics": {},
                        "config": {},
                        "tags": [],
                    }
                ],
                "total": 1,
                "limit": 50,
                "offset": 0,
            },
            {
                "id": 31,
                "project_id": 1,
                "prompt_id": 11,
                "status": "completed",
                "metrics": {},
                "config": {},
                "tags": [],
            },
            {"message": "Evaluation 31 deleted successfully"},
            {
                "success": True,
                "data": {
                    "optimization": {"id": 41, "status": "pending"},
                    "job_id": "job-1",
                },
            },
            {"id": "job-2", "status": "pending"},
            {
                "success": True,
                "data": [{"id": 41, "project_id": 1, "status": "pending"}],
                "metadata": {"page": 1, "per_page": 20, "total": 1, "total_pages": 1},
            },
            {"success": True, "data": {"id": 41, "project_id": 1, "status": "running"}},
            {"id": "job-1", "status": "processing", "progress": 0.5},
            {"success": True, "data": {"message": "Optimization cancelled"}},
            {"success": True, "data": [{"name": "iterative"}]},
            {
                "success": True,
                "data": {
                    "optimization": {"id": 41},
                    "progress": {"status": "running"},
                    "timeline": [],
                },
            },
            {"success": True, "data": {"id": 51}},
            {
                "success": True,
                "data": {"iterations": [{"iteration_number": 1}]},
                "metadata": {"page": 1},
            },
            {
                "success": True,
                "data": {"optimization_ids": [41, 42], "job_ids": ["job-1", "job-2"]},
            },
            {
                "success": True,
                "data": {
                    "queue_depth": 1,
                    "processing": 2,
                    "leases": {"active": 2},
                    "by_status": {"queued": 1},
                    "by_type": {"optimization": 1},
                    "avg_processing_time_seconds": 3.0,
                    "success_rate": 99.0,
                },
            },
        ]
    )
    monkeypatch.setattr(client, "_request", mocked)

    evaluation = await client.create_prompt_studio_evaluation(
        PromptStudioEvaluationCreate(
            project_id=1,
            prompt_id=11,
            name="Baseline",
            config={"model_name": "gpt-4o-mini"},
            test_case_ids=[21],
            run_async=True,
        )
    )
    evaluations = await client.list_prompt_studio_evaluations(
        project_id=1, prompt_id=11, limit=50, offset=0
    )
    fetched_evaluation = await client.get_prompt_studio_evaluation(31)
    deleted_evaluation = await client.delete_prompt_studio_evaluation(31)
    optimization = await client.create_prompt_studio_optimization(
        PromptStudioOptimizationCreate(
            project_id=1,
            initial_prompt_id=11,
            optimization_config=PromptStudioOptimizationConfig(
                optimizer_type="iterative",
                max_iterations=5,
                target_metric="accuracy",
            ),
            test_case_ids=[21],
            name="Refine",
        ),
        idempotency_key="opt-key",
    )
    simple_optimization = await client.create_prompt_studio_optimization_simple(
        PromptStudioOptimizationSimpleCreateRequest(
            prompt_id=11, strategy="iterative", config={"max_iterations": 2}
        )
    )
    optimizations = await client.list_prompt_studio_optimizations(1, status="pending")
    fetched_optimization = await client.get_prompt_studio_optimization(41)
    job_status = await client.get_prompt_studio_optimization_job_status("job-1")
    cancelled = await client.cancel_prompt_studio_optimization(41, reason="stop")
    strategies = await client.get_prompt_studio_optimization_strategies()
    history = await client.get_prompt_studio_optimization_history(41)
    iteration = await client.add_prompt_studio_optimization_iteration(
        41,
        PromptStudioOptimizationIterationCreate(
            iteration_number=1, metrics={"accuracy": 0.8}
        ),
    )
    iterations = await client.list_prompt_studio_optimization_iterations(
        41, page=1, per_page=25
    )
    comparison = await client.compare_prompt_studio_optimization_strategies(
        PromptStudioCompareStrategiesRequest(
            prompt_id=11,
            test_case_ids=[21],
            strategies=["iterative", "random_search"],
            model_configuration={"model": "gpt-4o-mini"},
        )
    )
    status = await client.get_prompt_studio_status(warn_seconds=60)

    assert mocked.await_args_list[0].args[:2] == (
        "POST",
        "/api/v1/prompt-studio/evaluations",
    )
    assert mocked.await_args_list[0].kwargs["json_data"]["run_async"] is True
    assert mocked.await_args_list[1].args[:2] == (
        "GET",
        "/api/v1/prompt-studio/evaluations",
    )
    assert mocked.await_args_list[1].kwargs["params"] == {
        "project_id": 1,
        "prompt_id": 11,
        "limit": 50,
        "offset": 0,
    }
    assert mocked.await_args_list[4].args[:2] == (
        "POST",
        "/api/v1/prompt-studio/optimizations/create",
    )
    assert mocked.await_args_list[4].kwargs["headers"] == {"Idempotency-Key": "opt-key"}
    assert mocked.await_args_list[5].args[:2] == (
        "POST",
        "/api/v1/prompt-studio/optimizations",
    )
    assert mocked.await_args_list[6].args[:2] == (
        "GET",
        "/api/v1/prompt-studio/optimizations/list/1",
    )
    assert mocked.await_args_list[9].args[:2] == (
        "POST",
        "/api/v1/prompt-studio/optimizations/cancel/41",
    )
    assert mocked.await_args_list[9].kwargs["json_data"] == "stop"
    assert mocked.await_args_list[13].args[:2] == (
        "GET",
        "/api/v1/prompt-studio/optimizations/iterations/41",
    )
    assert mocked.await_args_list[14].args[:2] == (
        "POST",
        "/api/v1/prompt-studio/optimizations/compare",
    )
    assert mocked.await_args_list[15].args[:2] == (
        "GET",
        "/api/v1/prompt-studio/status",
    )
    assert isinstance(evaluation, PromptStudioEvaluationResponse)
    assert isinstance(evaluations, PromptStudioEvaluationListResponse)
    assert fetched_evaluation.status == "completed"
    assert deleted_evaluation.message.endswith("successfully")
    assert optimization.data["job_id"] == "job-1"
    assert simple_optimization.id == "job-2"
    assert optimizations.data[0]["status"] == "pending"
    assert fetched_optimization.data["status"] == "running"
    assert job_status["progress"] == 0.5
    assert cancelled.data["message"] == "Optimization cancelled"
    assert strategies.data[0]["name"] == "iterative"
    assert history.data["progress"]["status"] == "running"
    assert iteration.data["id"] == 51
    assert iterations.data["iterations"][0]["iteration_number"] == 1
    assert comparison.data["optimization_ids"] == [41, 42]
    assert isinstance(status, PromptStudioStatusResponse)
    assert status.data["queue_depth"] == 1


@pytest.mark.asyncio
async def test_prompt_studio_csv_upload_template_and_sse_routes(monkeypatch):
    client = TLDWAPIClient("http://localhost:8000")
    request_mock = AsyncMock(
        return_value={
            "success": True,
            "data": {"imported": 1, "errors": [], "total_test_cases": 4},
        }
    )
    binary_mock = AsyncMock(
        return_value=ReadingExportResponse(
            content=b"name,input.text,expected.summary\n",
            content_type="text/csv; charset=utf-8",
            content_disposition='attachment; filename="prompt_studio_test_cases_template.csv"',
            filename="prompt_studio_test_cases_template.csv",
        )
    )
    sse_calls = []

    async def fake_sse_request(method, endpoint, params=None, headers=None):
        sse_calls.append((method, endpoint, params, headers))
        yield {
            "event": "message",
            "data": {"type": "connection", "status": "connected"},
            "event_id": None,
        }
        yield {
            "event": "message",
            "data": {"type": "initial_state", "project_id": 1, "jobs": []},
            "event_id": None,
        }

    monkeypatch.setattr(client, "_request", request_mock)
    monkeypatch.setattr(client, "_binary_request", binary_mock)
    monkeypatch.setattr(client, "_sse_request", fake_sse_request)

    upload_result = await client.import_prompt_studio_test_cases_csv_upload(
        project_id=1,
        csv_content="name,input.text\nSmoke,Hello\n",
        filename="cases.csv",
        signature_id=7,
        auto_generate_names=False,
    )
    template = await client.get_prompt_studio_test_cases_csv_template(signature_id=7)
    events = [
        event
        async for event in client.stream_prompt_studio_events(
            client_id="chatbook-1", project_id=1
        )
    ]

    assert request_mock.await_args_list[0].args[:2] == (
        "POST",
        "/api/v1/prompt-studio/test-cases/import/csv-upload",
    )
    assert request_mock.await_args_list[0].kwargs["data"] == {
        "project_id": "1",
        "signature_id": "7",
        "auto_generate_names": "false",
    }
    assert request_mock.await_args_list[0].kwargs["files"] == [
        ("file", ("cases.csv", b"name,input.text\nSmoke,Hello\n", "text/csv"))
    ]
    assert binary_mock.await_args_list[0].args[:2] == (
        "GET",
        "/api/v1/prompt-studio/test-cases/import/template",
    )
    assert binary_mock.await_args_list[0].kwargs["params"] == {"signature_id": 7}
    assert sse_calls == [
        (
            "GET",
            "/api/v1/prompt-studio/ws",
            {"client_id": "chatbook-1", "project_id": 1},
            {"Accept": "text/event-stream"},
        )
    ]
    assert upload_result.data["imported"] == 1
    assert template.filename == "prompt_studio_test_cases_template.csv"
    assert events[0]["data"]["status"] == "connected"
    assert events[1]["data"]["project_id"] == 1


@pytest.mark.asyncio
async def test_reviewed_case_and_lineage_survive_both_studio_adapters(monkeypatch):
    from tldw_chatbook.Prompt_Studio_Interop import (
        PromptStudioScopeService,
        ServerPromptStudioService,
    )

    client = TLDWAPIClient("http://localhost:8000")
    row = dict(
        id=20, uuid="version-20", parent_version_id=4, name="Renamed", version_number=2
    )
    request = AsyncMock(
        side_effect=[
            {
                "success": True,
                "data": [row],
                "metadata": {"reviewed_case_capture_v1": True},
            },
            {"success": True, "data": {"id": 30}},
            {"success": True, "data": [], "metadata": {}},
            {"results": [{"test_case_id": 30, "scores": {"aggregate_score": None}}]},
        ]
    )
    monkeypatch.setattr(client, "_request", request)
    service = PromptStudioScopeService(
        server_service=ServerPromptStudioService(client=client)
    )
    lineage = await service.get_prompt_lineage(20, page=2)
    assert lineage["metadata"]["reviewed_case_capture_v1"] is True
    assert lineage["data"][0]["parent_version_id"] == 4
    assert request.call_args.args == ("GET", "/api/v1/prompt-studio/prompts/20/lineage")
    assert request.call_args.kwargs["params"]["page"] == 2
    capture = dict(
        source_prompt_id=20,
        capture_uuid="3dce7fdf-7d45-4d36-bde4-6e24d29e50e0",
        run_inputs={"q": "original"},
        observed_output="Sam",
        provider="local",
        model="mock",
        grading_mode="human_review",
    )
    await service.create_test_case(
        dict(project_id=3, inputs={"q": "edited"}, review_capture=capture)
    )
    assert request.call_args.kwargs["json_data"]["review_capture"] == capture
    await service.list_test_cases(3, family_prompt_id=21)
    assert request.call_args.kwargs["params"]["family_prompt_id"] == 21
    runs = await service.run_test_cases(
        dict(
            project_id=3,
            prompt_id=21,
            test_case_ids=[30],
            provider="local",
            model="mock",
        )
    )
    assert request.call_args.kwargs["json_data"]["provider"] == "local"
    assert runs["results"][0]["scores"]["aggregate_score"] is None


@pytest.mark.asyncio
async def test_scoring_preview_launch_and_run_detail_wire(monkeypatch):
    from tldw_chatbook.Prompt_Studio_Interop import (
        PromptStudioScopeService,
        ServerPromptStudioService,
    )

    client = TLDWAPIClient("http://localhost:8000")
    preview = {
        "protocol": "bootstrap_holdout_v1",
        "ready": False,
        "digest": "b" * 64,
        "raw_count": 3,
        "eligible_count": 1,
        "training_ids": [],
        "held_out_ids": [],
        "exclusions": [],
        "aliases": {"10": [11, 12]},
        "target_metric": "aggregate_score",
        "model_config": {"provider": "local", "model": "mock"},
    }
    wire = AsyncMock(
        side_effect=[
            {"success": True, "data": preview},
            {"success": True, "data": {"optimization": {"id": 71}, "job_id": "job"}},
            {
                "success": True,
                "data": {
                    "id": 91,
                    "scores": {"outcome": "human_review", "aggregate_score": None},
                },
            },
        ]
    )
    monkeypatch.setattr(client, "_request", wire)
    service = PromptStudioScopeService(
        server_service=ServerPromptStudioService(client=client)
    )
    body = {
        "project_id": 8,
        "initial_prompt_id": 35,
        "test_case_ids": [10, 11, 12],
        "optimization_config": {
            "optimizer_type": "bootstrap",
            "target_metric": "aggregate_score",
            "model_config": {"provider": "local", "model": "mock"},
        },
    }
    assert (await service.preview_bootstrap(body))["aliases"] == {"10": [11, 12]}
    assert wire.call_args.args[1].endswith("/optimizations/bootstrap/preview")
    assert (
        wire.call_args.kwargs["json_data"]["optimization_config"]["model_config"][
            "model"
        ]
        == "mock"
    )
    await service.create_optimization(
        dict(body, preview_digest="b" * 64), idempotency_key="confirmed-key"
    )
    assert wire.call_args.kwargs["json_data"]["preview_digest"] == "b" * 64
    assert wire.call_args.kwargs["headers"]["Idempotency-Key"] == "confirmed-key"
    assert (await service.get_test_run(91))["scores"]["outcome"] == "human_review"
    assert wire.call_args.args[1].endswith("/test-cases/runs/91")


def _ablation_request():
    return {
        "project_id": 8,
        "initial_prompt_id": 18,
        "rewrite_prompt_id": 35,
        "test_case_ids": [10, 11, 12],
        "target_metric": "aggregate_score",
        "model_config": {"provider": "local", "model": "fixture"},
    }


def _ablation_preview():
    return {
        "protocol": "studio_ablation_v1",
        "initial_prompt_id": 18,
        "rewrite_prompt_id": 35,
        "ready": True,
        "reason": None,
        "digest": "a" * 64,
        "raw_count": 3,
        "eligible_count": 3,
        "training_count": 1,
        "held_out_count": 2,
        "training_ids": [10],
        "held_out_ids": [11, 12],
        "aliases": {},
        "exclusions": [],
        "target_metric": "aggregate_score",
        "model_config": {
            "provider": "local",
            "model": "fixture",
            "parameters": {"temperature": 0.7, "max_tokens": 1000},
        },
        "max_examples": 3,
        "examples_digest": "b" * 64,
        "example_ids": [10],
        "examples": [
            {
                "source_case_id": 10,
                "source_task_digests": ["c" * 64, "d" * 64],
                "inputs": {"question": "two plus two"},
                "outputs": {"response": "four"},
            }
        ],
        "skipped_training": [],
        "evaluation_count": 8,
    }


def _ablation_report():
    roles = {
        "original": 18,
        "rewrite": 35,
        "original_examples": 36,
        "rewrite_examples": 37,
    }
    variants = {
        role: {
            "prompt_id": pid,
            "source_prompt_id": roles[role.removesuffix("_examples")],
            "available": True,
            "unavailable_reason": None,
            "graded": 0,
            "failed": 0,
            "not_run": 2,
            "mean": None,
            "gained": 0,
            "regressed": 0,
            "unchanged": 0,
            "usage": {
                "input_tokens": {"observed": 0, "mean": None},
                "latency_ms": {"observed": 0, "mean": None},
                "cost": {"observed": 0, "mean": None, "currency": None},
            },
        }
        for role, pid in roles.items()
    }
    variants["original"].update(graded=1, not_run=1)
    variants["rewrite"].update(available=False, unavailable_reason="source_changed")
    rows = [
        {
            "case_id": case,
            "grader": "exact_response",
            "cells": {
                role: {
                    "outcome": "not_run",
                    "score": None,
                    "run_id": None,
                    "reason": "running",
                }
                for role in roles
            },
        }
        for case in [11, 12]
    ]
    rows[0]["cells"]["original"].update(
        outcome="graded", score=0, run_id=51, reason=None
    )
    return {
        **_ablation_preview(),
        "rows": rows,
        "variants": variants,
        "contrasts": {
            "rewrite_without_examples": None,
            "rewrite_with_examples": None,
            "examples_on_original": None,
            "examples_on_rewrite": None,
            "combined": None,
            "interaction": None,
        },
        "complete_count": 0,
        "recommended_prompt_id": 18,
        "decision_reason": "running",
    }


@pytest.fixture
async def ablation_wire():
    from tldw_chatbook.Prompt_Studio_Interop import (
        PromptStudioScopeService,
        ServerPromptStudioService,
    )

    requests = []
    replies = []

    def respond(request):
        requests.append(request)
        return replies.pop(0)

    client = TLDWAPIClient("http://studio.test")
    async with httpx.AsyncClient(
        base_url=client.base_url, transport=httpx.MockTransport(respond)
    ) as transport:
        client._client = transport
        service = PromptStudioScopeService(
            server_service=ServerPromptStudioService(client=client)
        )
        yield service, requests, replies


@pytest.mark.asyncio
async def test_ablation_previews_and_launches_only_the_reviewed_payload(ablation_wire):
    service, requests, replies = ablation_wire
    preview = _ablation_preview()
    replies.extend(
        [
            httpx.Response(200, json={"success": True, "data": preview}),
            httpx.Response(
                200,
                json={
                    "success": True,
                    "data": {
                        "optimization": {
                            "id": 71,
                            "project_id": _ablation_request()["project_id"],
                            "initial_prompt_id": 18,
                            "test_case_ids": [10, 11, 12],
                            "approval": {
                                "rewrite_prompt_id": 35,
                                "preview_digest": "a" * 64,
                                "approved_examples_digest": "b" * 64,
                            },
                            "optimization_config": {
                                "optimizer_type": "bootstrap",
                                "model_config": preview["model_config"],
                                "max_examples": 3,
                                "target_metric": "aggregate_score",
                            },
                            "final_metrics": {
                                "held_out": {"protocol": "studio_ablation_v1"}
                            },
                        },
                        "job_id": "job",
                    },
                },
            ),
        ]
    )
    reviewed = await service.preview_ablation(_ablation_request())
    assert reviewed["model_config"] == preview["model_config"]
    assert reviewed["examples"] == preview["examples"]
    assert len(requests) == 1
    launch = dict(
        _ablation_request(),
        preview_digest=reviewed["digest"],
        approved_examples_digest=reviewed["examples_digest"],
    )
    result = await service.create_ablation(launch, idempotency_key="retry-1")
    assert result["optimization"]["id"] == 71
    assert result["job_id"] == "job"
    assert result["record_id"] == "server:prompt_studio_optimization:71"
    check, submit = requests
    assert check.method == submit.method == "POST"
    assert check.url.path == "/api/v1/prompt-studio/optimizations/ablation/preview"
    assert submit.url.path == "/api/v1/prompt-studio/optimizations/ablation/create"
    assert "Idempotency-Key" not in check.headers
    assert submit.headers["Idempotency-Key"] == "retry-1"
    expected = dict(
        _ablation_request(), model_config=preview["model_config"], max_examples=3
    )
    assert json.loads(check.content) == expected
    assert json.loads(submit.content) == dict(
        expected, preview_digest="a" * 64, approved_examples_digest="b" * 64
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "operation,status,detail",
    [
        ("preview", 404, "Not Found"),
        ("create", 409, {"code": "preview_changed"}),
        ("create", 503, {"code": "dispatch_pending", "optimization_id": 71}),
    ],
)
async def test_ablation_keeps_structured_refusals_without_paired_fallback(
    ablation_wire, operation, status, detail
):
    from tldw_chatbook.tldw_api.exceptions import APIResponseError

    service, requests, replies = ablation_wire
    replies.append(httpx.Response(status, json={"detail": detail}))
    with pytest.raises(APIResponseError) as error:
        if operation == "preview":
            await service.preview_ablation(_ablation_request())
        else:
            await service.create_ablation(
                dict(
                    _ablation_request(),
                    preview_digest="a" * 64,
                    approved_examples_digest="b" * 64,
                ),
                idempotency_key="retry-1",
            )
    assert error.value.status_code == status
    assert error.value.response_data["detail"] == detail
    assert [r.url.path for r in requests] == [
        f"/api/v1/prompt-studio/optimizations/ablation/{operation}"
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "changes",
    [
        {"initial_prompt_id": 35},
        {"rewrite_prompt_id": True},
        {"project_id": 2**63},
        {"test_case_ids": [1, 1]},
        {"test_case_ids": []},
        {"test_case_ids": list(range(1, 1002))},
        {"max_examples": 21},
        {"target_metric": "custom"},
        {"extra": "prompt body"},
        {
            "model_config": {
                "provider": "local",
                "model": "fixture",
                "api_key": "secret",
            }
        },
        {
            "model_config": {
                "provider": "local",
                "model": "fixture",
                "parameters": {"api_key": "secret"},
            }
        },
        {
            "model_config": {
                "provider": "local",
                "model": "fixture",
                "parameters": {"temperature": True},
            }
        },
        {
            "model_config": {
                "provider": "local",
                "model": "fixture",
                "parameters": {"timeout_seconds": None},
            }
        },
    ],
)
async def test_ablation_rejects_unreviewable_settings_before_transport(
    ablation_wire, changes
):
    service, requests, _ = ablation_wire
    with pytest.raises(ValidationError):
        await service.preview_ablation({**_ablation_request(), **changes})
    assert requests == []


@pytest.mark.asyncio
async def test_ablation_requires_two_digests_and_nonblank_key(ablation_wire):
    service, requests, _ = ablation_wire
    launch = dict(_ablation_request(), preview_digest="a" * 64)
    with pytest.raises(ValidationError):
        await service.create_ablation(launch, idempotency_key="retry")
    with pytest.raises(ValidationError):
        await service.create_ablation(
            dict(launch, approved_examples_digest="G" * 64), idempotency_key="retry"
        )
    with pytest.raises(ValueError):
        await service.create_ablation(
            dict(launch, approved_examples_digest="b" * 64), idempotency_key=" "
        )
    assert requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "changes",
    [
        {"protocol": "bootstrap_holdout_v1"},
        {"examples_digest": None},
        {"evaluation_count": 4},
        {"training_ids": [11]},
        {"examples": []},
    ],
)
async def test_ablation_preview_rejects_incomplete_or_unsupported_payload(
    ablation_wire, changes
):
    service, _, replies = ablation_wire
    replies.append(
        httpx.Response(
            200, json={"success": True, "data": {**_ablation_preview(), **changes}}
        )
    )
    with pytest.raises(ValidationError):
        await service.preview_ablation(_ablation_request())


@pytest.mark.asyncio
async def test_ablation_detail_preserves_zero_missing_scores_and_unavailable_variants(
    ablation_wire,
):
    from tldw_chatbook.tldw_api import (
        PromptStudioAblationReport,
        PromptStudioHeldOutReport,
    )

    service, _, replies = ablation_wire
    report = _ablation_report()
    result = {"id": 71, "final_metrics": {"held_out": report}}
    replies.append(httpx.Response(200, json={"success": True, "data": result}))
    detail = await service.get_optimization(71)
    typed = PromptStudioAblationReport.model_validate(
        detail["final_metrics"]["held_out"]
    )
    assert typed.rows[0].cells.original.score == 0
    assert typed.rows[0].cells.rewrite.score is None
    assert not typed.variants.rewrite.available
    assert typed.variants.rewrite.mean is None
    with pytest.raises(ValidationError):
        PromptStudioHeldOutReport.model_validate(report)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "problem", ["cell", "count", "availability", "run", "score", "contrast"]
)
async def test_ablation_rejects_malformed_saved_report(ablation_wire, problem):
    service, _, replies = ablation_wire
    report = _ablation_report()
    cells = report["rows"][0]["cells"]
    if problem == "cell":
        del cells["rewrite"]
    elif problem == "count":
        report["variants"]["original"]["graded"] = 0
    elif problem == "availability":
        del report["variants"]["rewrite"]["available"]
    elif problem == "run":
        cells["rewrite"].update(outcome="graded", score=1, run_id=51, reason=None)
        report["variants"]["rewrite"].update(graded=1, not_run=1)
    elif problem == "score":
        cells["rewrite"]["score"] = 0.0
    else:
        del report["contrasts"]["interaction"]
    replies.append(
        httpx.Response(
            200,
            json={
                "success": True,
                "data": {"id": 71, "final_metrics": {"held_out": report}},
            },
        )
    )
    with pytest.raises(ValidationError):
        await service.get_optimization(71)


@pytest.mark.asyncio
async def test_ablation_keeps_paired_report_distinct(ablation_wire):
    from tldw_chatbook.tldw_api import (
        PromptStudioAblationReport,
        PromptStudioHeldOutReport,
    )

    service, _, replies = ablation_wire
    paired = dict(
        protocol="bootstrap_holdout_v1",
        eligible_count=1,
        held_out_count=0,
        graded_pair_count=0,
        gained=0,
        regressed=0,
        unchanged=0,
        incomplete=0,
        failed_side_count=0,
        not_run_side_count=0,
    )
    replies.append(
        httpx.Response(
            200,
            json={
                "success": True,
                "data": {"id": 72, "final_metrics": {"held_out": paired}},
            },
        )
    )
    detail = await service.get_optimization(72)
    assert (
        PromptStudioHeldOutReport.model_validate(
            detail["final_metrics"]["held_out"]
        ).held_out_count
        == 0
    )
    with pytest.raises(ValidationError):
        PromptStudioAblationReport.model_validate(paired)


@pytest.mark.asyncio
async def test_ablation_preserves_experiment_lineage_and_run_binding(ablation_wire):
    service, _, replies = ablation_wire
    version = dict(
        id=36,
        name="Child",
        version_number=1,
        uuid="child",
        experiment_uuid="exp",
        experiment_variant="original_examples",
    )
    binding = dict(
        optimization_uuid="exp",
        protocol="studio_ablation_v1",
        variant="original_examples",
        case_id=11,
        prompt_id=36,
        preview_digest="a" * 64,
    )
    run = dict(
        id=52,
        test_case_id=11,
        prompt_id=36,
        ablation=binding,
        output_state="truncated",
        output_limit=4000,
    )
    replies.extend(
        [
            httpx.Response(200, json={"success": True, "data": [version]}),
            httpx.Response(200, json={"success": True, "data": run}),
        ]
    )
    lineage = await service.get_prompt_lineage(18)
    assert lineage["data"][0]["experiment_uuid"] == "exp"
    assert lineage["data"][0]["experiment_variant"] == "original_examples"
    result = await service.get_test_run(52)
    assert result["ablation"] == binding
    assert result["output_state"] == "truncated"
    assert result["output_limit"] == 4000


@pytest.mark.asyncio
@pytest.mark.parametrize("user_id", [19, True, -1, None, "19"])
async def test_ablation_account_only_binds_verified_server_identity(
    ablation_wire, user_id
):
    service, requests, replies = ablation_wire
    replies.append(
        httpx.Response(
            200,
            json={
                "profile_version": "1",
                "catalog_version": "1",
                "user": {"id": user_id},
            },
        )
    )
    if user_id == 19:
        assert await service.ablation_account() == ("http://studio.test", 19)
    else:
        with pytest.raises(ValueError):
            await service.ablation_account()
    assert requests[0].url.path == "/api/v1/users/me/profile"
    assert dict(requests[0].url.params) == {"sections": "identity"}


@pytest.mark.asyncio
async def test_ablation_run_refuses_mismatched_case_or_missing_storage_state(
    ablation_wire,
):
    service, _, replies = ablation_wire
    binding = dict(
        optimization_uuid="exp",
        protocol="studio_ablation_v1",
        variant="original",
        case_id=11,
        prompt_id=18,
        preview_digest="a" * 64,
    )
    run = dict(
        id=52, test_case_id=11, prompt_id=18, ablation=binding, output_limit=4000
    )
    for invalid in (run, dict(run, test_case_id=99, output_state="complete")):
        replies.append(httpx.Response(200, json={"success": True, "data": invalid}))
        with pytest.raises(ValidationError):
            await service.get_test_run(52)


@pytest.mark.asyncio
async def test_ablation_preview_rejects_other_version_pair(ablation_wire):
    service, _, replies = ablation_wire
    other = dict(_ablation_preview(), rewrite_prompt_id=99)
    replies.append(httpx.Response(200, json={"success": True, "data": other}))
    with pytest.raises(ValueError):
        await service.preview_ablation(_ablation_request())


@pytest.mark.asyncio
async def test_ablation_blocked_preview_retains_diagnostics_without_calls(
    ablation_wire,
):
    service, _, replies = ablation_wire
    blocked = dict(
        _ablation_preview(),
        ready=False,
        reason="no_eligible_examples",
        examples_digest=None,
        examples=[],
        example_ids=[],
        evaluation_count=0,
        skipped_training=[{"case_id": 10, "reason": "not_reviewed_exact_response"}],
    )
    replies.append(httpx.Response(200, json={"success": True, "data": blocked}))
    assert await service.preview_ablation(_ablation_request()) == dict(
        blocked, backend="server"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", ["alias", "exclusion", "provider"])
async def test_ablation_preview_rejects_out_of_scope_inputs(ablation_wire, bad):
    service, _, replies = ablation_wire
    result = _ablation_preview()
    if bad == "alias":
        result["aliases"] = {"10": [999]}
    elif bad == "exclusion":
        result["exclusions"] = [{"case_id": 999, "reason": "invalid_inputs"}]
    else:
        result["model_config"]["provider"] = "unrelated"
    replies.append(httpx.Response(200, json={"success": True, "data": result}))
    with pytest.raises(ValueError):
        await service.preview_ablation(_ablation_request())


@pytest.mark.asyncio
async def test_ablation_preview_allows_server_canonical_provider(ablation_wire):
    service, _, replies = ablation_wire
    result = _ablation_preview()
    request = _ablation_request()
    request["model_config"]["provider"] = "oai"
    result["model_config"]["provider"] = "openai"
    replies.append(httpx.Response(200, json={"success": True, "data": result}))
    assert (await service.preview_ablation(request))["model_config"][
        "provider"
    ] == "openai"


def test_ablation_report_rejects_contradictory_decision_and_contrasts():
    from tldw_chatbook.tldw_api import PromptStudioAblationReport

    data = _ablation_report()
    for i, row in enumerate(data["rows"]):
        for j, (role, cell) in enumerate(row["cells"].items()):
            cell.update(
                outcome="graded",
                score=float(role == "rewrite_examples"),
                reason=None,
                run_id=100 + 4 * i + j,
            )
    for role, variant in data["variants"].items():
        winner = role == "rewrite_examples"
        variant.update(
            graded=2,
            not_run=0,
            mean=float(winner),
            gained=2 if winner else 0,
            unchanged=0 if winner else 2,
        )
    data.update(
        complete_count=2, decision_reason="variant_improved", recommended_prompt_id=37
    )
    data["contrasts"] = dict(
        rewrite_without_examples=0,
        rewrite_with_examples=1,
        examples_on_original=0,
        examples_on_rewrite=1,
        combined=1,
        interaction=1,
    )
    assert PromptStudioAblationReport.model_validate(data).recommended_prompt_id == 37
    for change in (
        {"decision_reason": "cancelled"},
        {"decision_reason": "original_best", "recommended_prompt_id": 18},
        {"decision_reason": "tie", "recommended_prompt_id": 18},
        {"recommended_prompt_id": 35},
        {"contrasts": dict(data["contrasts"], interaction=20)},
    ):
        with pytest.raises(ValueError):
            PromptStudioAblationReport.model_validate({**data, **change})


@pytest.mark.asyncio
async def test_ready_preview_needs_an_explanation_for_every_selected_id(ablation_wire):
    service, _, replies = ablation_wire
    replies.append(
        httpx.Response(
            200, json={"success": True, "data": dict(_ablation_preview(), raw_count=4)}
        )
    )
    with pytest.raises(ValueError):
        await service.preview_ablation(
            dict(_ablation_request(), test_case_ids=[10, 11, 12, 13])
        )
