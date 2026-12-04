"""Exercise all public Study document operations through the typed HTTP client."""

from unittest.mock import AsyncMock

from tldw_chatbook.Study_Interop import ServerStudyService, StudyScopeService
from tldw_chatbook.tldw_api import TLDWAPIClient


async def test_server_document_scope_reaches_jobs_documents_prompts_and_bulk(
    monkeypatch,
):
    client = TLDWAPIClient("http://127.0.0.1:9")
    scope = StudyScopeService(
        local_service=None, server_service=ServerStudyService(client)
    )
    base = "/api/v1/chat/documents"
    target = {
        "conversation_id": "c",
        "document_type": "study_guide",
        "provider": "test",
        "model": "test",
    }
    doc = {
        **target,
        "title": "Guide",
        "content": "Body",
        "generation_time_ms": 3,
        "created_at": "2026-01-01T00:00:00Z",
    }
    prompt = {
        "document_type": "study_guide",
        "system_prompt": "Describe",
        "user_prompt": "Explain",
    }
    config = {**prompt, "temperature": 0.7, "max_tokens": 1000, "is_custom": True}
    routes = {
        ("POST", "/generate"): {**doc, "document_id": 9},
        ("GET", "/jobs/job-7"): {
            **target,
            "job_id": "job-7",
            "status": "completed",
            "created_at": doc["created_at"],
        },
        ("DELETE", "/jobs/job-7"): {"status": "cancelled"},
        ("GET", ""): {"documents": [{**doc, "id": 9}], "total": 1},
        ("GET", "/9"): {**doc, "id": 9},
        ("DELETE", "/9"): {"status": "deleted"},
        ("POST", "/prompts"): config,
        ("GET", "/prompts/study_guide"): config,
        ("POST", "/bulk"): {"total_jobs": 1, "job_ids": ["job-7"], "message": "Queued"},
        ("GET", "/statistics"): {
            "total_documents": 1,
            "by_type": {"study_guide": 1},
            "by_provider": {"test": 1},
            "average_generation_time_ms": 3,
        },
    }

    async def request(method, path, **options):
        return routes[method, path.removeprefix(base)]

    transport = AsyncMock(side_effect=request)
    monkeypatch.setattr(client, "_request", transport)
    try:
        results = [
            await scope.generate_study_document(mode="server", payload=target),
            await scope.get_study_document_job_status(mode="server", job_id="job-7"),
            await scope.cancel_study_document_job(mode="server", job_id="job-7"),
            await scope.list_study_documents(
                mode="server", conversation_id="c", document_type="study_guide", limit=7
            ),
            await scope.get_study_document(mode="server", document_id=9),
            await scope.delete_study_document(mode="server", document_id=9),
            await scope.save_study_document_prompt_config(
                mode="server", payload=prompt
            ),
            await scope.get_study_document_prompt_config(
                mode="server", document_type="study_guide"
            ),
            await scope.bulk_generate_study_documents(
                mode="server",
                payload={
                    "conversation_ids": ["c"],
                    "document_types": ["study_guide"],
                    "provider": "test",
                    "model": "test",
                    "api_key": "fixture",
                },
            ),
            await scope.get_study_document_statistics(mode="server"),
        ]
        assert all(result["source"] == "server" for result in results)
        assert [
            results[0]["document_id"],
            results[3]["documents"][0]["id"],
            results[4]["id"],
        ] == [9, 9, 9]
        assert results[1]["job_id"] == "job-7"
        assert results[7]["user_prompt"] == "Explain"
        assert results[8]["job_ids"] == ["job-7"]
        assert results[9]["total_documents"] == 1
        assert transport.await_count == len(routes)
        assert transport.await_args_list[3].kwargs["params"] == {
            "conversation_id": "c",
            "document_type": "study_guide",
            "limit": 7,
        }
    finally:
        await client.close()
