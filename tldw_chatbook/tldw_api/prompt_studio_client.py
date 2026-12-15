"""Prompt Studio client methods extracted from ``TLDWAPIClient``."""

from __future__ import annotations

from typing import Any

from .prompt_studio_schemas import (
    PromptStudioBootstrapPreviewResponse,
    PromptStudioLineageResponse,
    PromptStudioListResponse,
    PromptStudioOptimizationCreate,
    PromptStudioRunDetailResponse,
)


class PromptStudioClientMixin:
    """Prompt Studio version lineage, test-run, and bootstrap-preview endpoints."""

    _request: Any

    async def get_prompt_studio_prompt_lineage(
        self, prompt_id: int, *, page: int = 1, per_page: int = 20
    ) -> PromptStudioLineageResponse:
        response = await self._request(
            "GET",
            f"/api/v1/prompt-studio/prompts/{prompt_id}/lineage",
            params={"page": page, "per_page": per_page},
        )
        return PromptStudioLineageResponse.model_validate(response)

    async def list_prompt_studio_test_cases(
        self,
        project_id: int,
        *,
        page: int = 1,
        per_page: int = 20,
        is_golden: bool | None = None,
        tags: list[str] | str | None = None,
        search: str | None = None,
        signature_id: int | None = None,
        family_prompt_id: int | None = None,
    ) -> PromptStudioListResponse:
        tags_param = ",".join(tags) if isinstance(tags, list) else tags
        params = {
            "page": page,
            "per_page": per_page,
            "is_golden": str(is_golden).lower() if is_golden is not None else None,
            "tags": tags_param,
            "search": search,
            "signature_id": signature_id,
            "family_prompt_id": family_prompt_id,
        }
        response = await self._request(
            "GET",
            f"/api/v1/prompt-studio/test-cases/list/{project_id}",
            params={key: value for key, value in params.items() if value is not None},
        )
        return PromptStudioListResponse.model_validate(response)

    async def get_prompt_studio_test_run(
        self, run_id: int
    ) -> PromptStudioRunDetailResponse:
        response = await self._request(
            "GET", f"/api/v1/prompt-studio/test-cases/runs/{run_id}"
        )
        return PromptStudioRunDetailResponse.model_validate(response)

    async def list_prompt_studio_test_runs(
        self, project_id: int, *, page: int = 1, per_page: int = 20
    ) -> PromptStudioListResponse:
        response = await self._request(
            "GET",
            "/api/v1/prompt-studio/test-cases/runs",
            params={"project_id": project_id, "page": page, "per_page": per_page},
        )
        return PromptStudioListResponse.model_validate(response)

    async def preview_prompt_studio_bootstrap(
        self, request_data: PromptStudioOptimizationCreate
    ) -> PromptStudioBootstrapPreviewResponse:
        response = await self._request(
            "POST",
            "/api/v1/prompt-studio/optimizations/bootstrap/preview",
            json_data=request_data.model_dump(
                exclude_none=True, by_alias=True, mode="json"
            ),
        )
        return PromptStudioBootstrapPreviewResponse.model_validate(response)
