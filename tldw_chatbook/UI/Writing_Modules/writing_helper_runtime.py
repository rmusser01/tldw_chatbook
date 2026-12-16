"""App-lived background execution runtime for Writing harness helper jobs (ADR-383).

Owns bounded concurrency, isolated per-job provider completions, research
source retrieval (Project corpus, Library RAG, Web search), explicit Story
Bible / Citation promotion, subscriber notifications, and graceful shutdown.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from loguru import logger

from .writing_assistant_controller import GatewayWritingAssistantBackend
from .writing_helper_models import (
    MAX_ENTITY_NAME_CHARS,
    MAX_RESEARCH_EXCERPT_CHARS,
    MAX_RESEARCH_SOURCES,
    RESEARCH_SOURCE_KEYS,
    ResearchSourceCandidate,
    ResearchSourceDiagnostic,
    ResearchSourceKey,
    WritingHelperCounts,
    WritingHelperRequest,
    build_helper_messages,
    derive_job_title,
    extract_grounded_citations,
    format_helper_preview_markdown,
    normalize_character_draft,
    normalize_world_info_draft,
    summarize_helper_counts,
)

logger = logger.bind(module="WritingHelperRuntime")

_INTERRUPTED_REASON = "Interrupted when app closed — click Retry to run again"
_CANCELLED_REASON = "Cancelled by user"
_MAX_ERROR_SUMMARY_CHARS = 200
_EXISTING_CONTEXT_LIMIT = 50
_PROJECT_RESEARCH_TIMEOUT_S = 10.0
_LIBRARY_RESEARCH_TIMEOUT_S = 15.0
_WEB_RESEARCH_TIMEOUT_S = 20.0
_RESEARCH_TOP_K = 5
_RETRYABLE_STATUSES = frozenset({"failed", "interrupted", "cancelled"})

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b"),
    re.compile(r"\bBearer\s+\S+", re.IGNORECASE),
    re.compile(r"\b(?:api[_-]?key|token|secret|password)\s*[:=]\s*\S+", re.IGNORECASE),
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sanitize_error_message(
    exc: BaseException, *, default: str = "Helper task failed"
) -> str:
    """Return a bounded, single-line, secret-scrubbed error summary."""
    if isinstance(exc, asyncio.TimeoutError):
        return "Request timed out — click Retry to run again"
    raw = str(exc or "")
    first_line = next((line.strip() for line in raw.splitlines() if line.strip()), "")
    if not first_line:
        return f"{default} ({type(exc).__name__})"
    cleaned = " ".join(first_line.split())
    for pattern in _SECRET_PATTERNS:
        cleaned = pattern.sub("[redacted]", cleaned)
    if len(cleaned) > _MAX_ERROR_SUMMARY_CHARS:
        cleaned = cleaned[: _MAX_ERROR_SUMMARY_CHARS - 1].rstrip() + "…"
    return cleaned or f"{default} ({type(exc).__name__})"


def _bound_excerpt(text: Any, *, max_chars: int = MAX_RESEARCH_EXCERPT_CHARS) -> str:
    cleaned = " ".join(str(text or "").split())
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 1].rstrip() + "…"


@dataclass(frozen=True)
class SaveJobResult:
    """Outcome of promoting a ready helper job into Story Bible or Citations."""

    saved: bool
    already_saved: bool = False
    target_ids: tuple[str, ...] = ()
    warning: str | None = None
    error: str | None = None
    job: dict[str, Any] | None = None


class WritingHelperRuntime:
    """App-lived background job runtime for Writing harness helpers."""

    def __init__(
        self,
        scope_service: Any,
        *,
        config_provider: Callable[[], Mapping[str, Any]],
        app_instance: Any | None = None,
        completion_runner: Callable[..., Awaitable[tuple[str, str]]] | None = None,
        provider_label_resolver: Callable[[], tuple[str, str | None]] | None = None,
        rag_search_runner: Callable[[str, int], Awaitable[Any]] | None = None,
        web_search_runner: Callable[[str, int], Awaitable[tuple[str, tuple[Any, ...]]]]
        | None = None,
        max_concurrency: int = 2,
        llm_timeout_s: float = 90.0,
    ) -> None:
        self._scope_service = scope_service
        self._config_provider = config_provider
        self._app_instance = app_instance
        self._completion_runner = completion_runner
        self._provider_label_resolver = provider_label_resolver
        self._rag_search_runner = rag_search_runner
        self._web_search_runner = web_search_runner
        self._max_concurrency = max(1, int(max_concurrency))
        self._llm_timeout_s = float(llm_timeout_s) if float(llm_timeout_s) > 0 else 90.0

        self._backend: GatewayWritingAssistantBackend | None = None
        self._semaphore: asyncio.Semaphore | None = None
        self._init_lock: asyncio.Lock | None = None
        self._initialized = False
        self._shutting_down = False
        self._shutdown_task: asyncio.Task[None] | None = None

        self._subscribers: list[Callable[[str, str, str], None]] = []
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._cancel_events: dict[str, asyncio.Event] = {}
        self._cancel_reasons: dict[str, str] = {}
        self._saving_job_ids: set[str] = set()

    def _ensure_backend(self) -> GatewayWritingAssistantBackend:
        if self._backend is None:
            self._backend = GatewayWritingAssistantBackend(
                config_provider=self._config_provider
            )
        return self._backend

    def _ensure_semaphore(self) -> asyncio.Semaphore:
        if self._semaphore is None:
            self._semaphore = asyncio.Semaphore(self._max_concurrency)
        return self._semaphore

    def _ensure_init_lock(self) -> asyncio.Lock:
        if self._init_lock is None:
            self._init_lock = asyncio.Lock()
        return self._init_lock

    def subscribe(self, callback: Callable[[str, str, str], None]) -> None:
        """Register a listener notified with ``(event_kind, source, project_id)``."""
        if callback not in self._subscribers:
            self._subscribers.append(callback)

    def unsubscribe(self, callback: Callable[[str, str, str], None]) -> None:
        """Remove a previously registered subscriber callback."""
        with contextlib.suppress(ValueError):
            self._subscribers.remove(callback)

    def _notify(self, event_kind: str, source: str, project_id: str) -> None:
        for callback in tuple(self._subscribers):
            try:
                callback(event_kind, source, project_id)
            except Exception as exc:
                logger.bind(
                    event_kind=event_kind,
                    error_type=type(exc).__name__,
                ).warning("Writing helper subscriber callback failed.")

    def resolve_provider_label(self) -> tuple[str, str | None]:
        """Return ``(provider_label, block_reason)`` for background helper runs."""
        if self._provider_label_resolver is not None:
            return self._provider_label_resolver()
        return self._ensure_backend().resolve_provider_label()

    async def ensure_initialized(self) -> int:
        """Recover interrupted jobs and prune stale discarded rows once per instance."""
        if self._initialized:
            return 0
        async with self._ensure_init_lock():
            if self._initialized:
                return 0
            try:
                recovered = int(
                    await self._scope_service.recover_interrupted_helper_jobs()
                )
                await self._scope_service.prune_discarded_helper_jobs(
                    older_than_days=30
                )
            except Exception as exc:
                logger.bind(error_type=type(exc).__name__).warning(
                    "Writing helper runtime startup recovery skipped."
                )
                return 0
            self._initialized = True
            return recovered

    async def dispatch(self, request: WritingHelperRequest) -> dict[str, Any]:
        """Persist a queued helper job and schedule bounded background execution."""
        if self._shutting_down:
            raise RuntimeError("Writing helper runtime is shutting down")

        provider_label, block_reason = self.resolve_provider_label()
        if block_reason:
            raise RuntimeError(block_reason)

        title = derive_job_title(request.kind, request.prompt)
        options: dict[str, Any] = (
            {"research_sources": list(request.research_sources)}
            if request.kind == "research"
            else {}
        )
        snapshot = request.to_context_snapshot()

        job = await self._scope_service.create_helper_job(
            source=request.source,
            project_id=request.project_id,
            kind=request.kind,
            title=title,
            prompt=request.prompt,
            origin_scene_id=request.origin_scene_id,
            origin_scene_title=request.origin_scene_title,
            options=options,
            context_snapshot=snapshot,
            provider_label=provider_label,
            status="queued",
        )
        if self._shutting_down:
            interrupted = await self._safe_update_job(
                job["id"],
                status="interrupted",
                error_message=_INTERRUPTED_REASON,
                completed_at=None,
            )
            if interrupted is not None:
                self._notify(
                    "interrupted", interrupted["source"], interrupted["project_id"]
                )
            raise RuntimeError("Writing helper runtime is shutting down")
        self._enqueue_job(job["id"], request, provider_label)
        self._notify("queued", job["source"], job["project_id"])
        return job

    async def retry(self, job_id: str) -> dict[str, Any]:
        """Re-queue a ``failed``, ``interrupted``, or ``cancelled`` helper job."""
        if self._shutting_down:
            raise RuntimeError("Writing helper runtime is shutting down")

        job = await self._scope_service.get_helper_job(job_id)
        if self._shutting_down:
            raise RuntimeError("Writing helper runtime is shutting down")
        if job is None:
            raise ValueError(f"Helper job not found: {job_id}")
        status = str(job.get("status") or "")
        if status not in _RETRYABLE_STATUSES:
            raise ValueError(f"Cannot retry helper job in status {status!r}")

        provider_label, block_reason = self.resolve_provider_label()
        if block_reason:
            raise RuntimeError(block_reason)

        request = WritingHelperRequest.from_job_record(job)
        updated = await self._scope_service.update_helper_job(
            job_id,
            status="queued",
            error_message=None,
            completed_at=None,
            provider_label=provider_label,
        )
        if updated is None:
            raise ValueError(f"Helper job not found: {job_id}")
        if self._shutting_down:
            interrupted = await self._safe_update_job(
                job_id,
                status="interrupted",
                error_message=_INTERRUPTED_REASON,
                completed_at=None,
            )
            if interrupted is not None:
                self._notify(
                    "interrupted", interrupted["source"], interrupted["project_id"]
                )
            raise RuntimeError("Writing helper runtime is shutting down")

        self._enqueue_job(job_id, request, provider_label)
        self._notify("queued", updated["source"], updated["project_id"])
        return updated

    async def cancel(self, job_id: str) -> bool:
        """Cancel a queued or running helper job on behalf of the user."""
        task = self._tasks.get(job_id)
        if task is not None and not task.done():
            self._cancel_reasons[job_id] = "user"
            cancel_event = self._cancel_events.get(job_id)
            if cancel_event is not None:
                cancel_event.set()
            task.cancel()
            _done, pending = await asyncio.wait({task}, timeout=1.0)
            if task in pending or task.cancelled():
                updated = await self._safe_update_job(
                    job_id,
                    status="cancelled",
                    error_message=_CANCELLED_REASON,
                    completed_at=_utc_now_iso(),
                )
                if updated is not None:
                    self._notify("cancelled", updated["source"], updated["project_id"])
            return True

        job = await self._scope_service.get_helper_job(job_id)
        if job is None or job.get("status") not in {"queued", "running"}:
            return False
        updated = await self._safe_update_job(
            job_id,
            status="cancelled",
            error_message=_CANCELLED_REASON,
            completed_at=_utc_now_iso(),
        )
        if updated is None:
            return False
        self._notify("cancelled", updated["source"], updated["project_id"])
        return True

    async def discard(self, job_id: str) -> dict[str, Any] | None:
        """Cancel if active and mark the helper job as discarded."""
        task = self._tasks.get(job_id)
        if task is not None and not task.done():
            self._cancel_reasons[job_id] = "discard"
            cancel_event = self._cancel_events.get(job_id)
            if cancel_event is not None:
                cancel_event.set()
            task.cancel()
            await asyncio.wait({task}, timeout=1.0)

        updated = await self._scope_service.update_helper_job(
            job_id, status="discarded"
        )
        if updated is not None:
            self._notify("discarded", updated["source"], updated["project_id"])
        return updated

    async def delete_saved(self, job_id: str) -> bool:
        """Hard-delete a helper job row and notify subscribers."""
        job = await self._scope_service.get_helper_job(job_id)
        deleted = bool(await self._scope_service.delete_helper_job(job_id))
        if deleted and job is not None:
            self._notify("deleted", job["source"], job["project_id"])
        return deleted

    async def mark_done(self, job_id: str) -> dict[str, Any] | None:
        """Transition a ``ready`` helper job to ``saved`` without Story Bible writes."""
        job = await self._scope_service.get_helper_job(job_id)
        if job is None:
            return None
        status = str(job.get("status") or "")
        if status == "saved":
            return job
        if status != "ready":
            raise ValueError(f"Cannot mark helper job done from status {status!r}")
        updated = await self._scope_service.update_helper_job(
            job_id,
            status="saved",
            completed_at=job.get("completed_at") or _utc_now_iso(),
        )
        if updated is not None:
            self._notify("saved", updated["source"], updated["project_id"])
        return updated

    async def check_duplicate_names(
        self, jobs: Sequence[Mapping[str, Any]]
    ) -> dict[str, str]:
        """Batch-check duplicate entity names for ready character/world-info drafts.

        Fetches ``list_characters`` at most once per ``(source, project_id)`` when
        any ready ``character`` draft is present, and ``list_world_info`` at most
        once per ``(source, project_id)`` when any ready ``world_info`` draft is
        present.
        """
        grouped: dict[tuple[str, str, str], list[tuple[str, str]]] = {}
        for job in jobs:
            if not isinstance(job, Mapping):
                continue
            job_id = str(job.get("id") or "").strip()
            if not job_id:
                continue
            raw_status = job.get("status")
            if raw_status is not None and str(raw_status).strip().lower() != "ready":
                continue
            kind = str(job.get("kind") or "").strip().lower()
            if kind not in {"character", "world_info"}:
                continue
            payload = job.get("result_payload")
            if not isinstance(payload, Mapping) or not payload.get("structured_valid"):
                continue
            draft = payload.get("draft")
            if not isinstance(draft, Mapping):
                continue
            name = str(draft.get("name") or "").strip()
            if not name:
                continue
            source = str(job.get("source") or "local").strip() or "local"
            project_id = str(job.get("project_id") or "").strip()
            if not project_id:
                continue
            grouped.setdefault((kind, source, project_id), []).append((job_id, name))

        warnings: dict[str, str] = {}
        for (kind, source, project_id), entries in grouped.items():
            try:
                if kind == "character":
                    existing = await self._scope_service.list_characters(
                        mode=source, project_id=project_id
                    )
                else:
                    existing = await self._scope_service.list_world_info(
                        mode=source, project_id=project_id
                    )
            except Exception as exc:
                logger.bind(kind=kind, error_type=type(exc).__name__).warning(
                    "Could not check duplicate name for writing helper draft."
                )
                continue

            existing_names: set[str] = set()
            for item in existing or ():
                if isinstance(item, Mapping):
                    existing_name = str(item.get("name") or "").strip()
                    if existing_name:
                        existing_names.add(existing_name.casefold())

            entity_label = "character" if kind == "character" else "world-info entry"
            for job_id, name in entries:
                if name.casefold() in existing_names:
                    warnings[job_id] = (
                        f"A {entity_label} named '{name}' already exists in this project"
                    )
        return warnings

    async def check_duplicate_name(self, job: Mapping[str, Any]) -> str | None:
        """Return a duplicate-name warning for one structured character/world-info draft."""
        if not isinstance(job, Mapping):
            return None
        job_id = str(job.get("id") or "").strip()
        if job_id:
            return (await self.check_duplicate_names((job,))).get(job_id)
        synthetic_id = "__single__"
        return (
            await self.check_duplicate_names(({**dict(job), "id": synthetic_id},))
        ).get(synthetic_id)

    async def save_job(
        self,
        job_id: str,
        *,
        override_name: str | None = None,
        fallback_scene_id: str | None = None,
    ) -> SaveJobResult:
        """Explicitly promote a ``ready`` helper job to Story Bible or Citations."""
        if job_id in self._saving_job_ids:
            return SaveJobResult(saved=False, warning="Save already in progress")

        self._saving_job_ids.add(job_id)
        try:
            job = await self._scope_service.get_helper_job(job_id)
            if job is None:
                return SaveJobResult(saved=False, error="Helper job not found")

            status = str(job.get("status") or "")
            if status == "saved":
                return SaveJobResult(
                    saved=True,
                    already_saved=True,
                    target_ids=tuple(job.get("saved_target_ids") or ()),
                    job=job,
                )
            if status != "ready":
                return SaveJobResult(
                    saved=False,
                    error=f"Helper job is not ready to save (status: {status})",
                    job=job,
                )

            kind = str(job.get("kind") or "")
            if kind == "character":
                return await self._save_character_job(
                    job, override_name=override_name
                )
            if kind == "world_info":
                return await self._save_world_info_job(
                    job, override_name=override_name
                )
            if kind == "research":
                return await self._save_research_job(
                    job, fallback_scene_id=fallback_scene_id
                )
            if kind == "custom":
                updated = await self.mark_done(job_id)
                return SaveJobResult(saved=True, job=updated)
            return SaveJobResult(
                saved=False,
                error=f"Unsupported helper kind: {kind}",
                job=job,
            )
        finally:
            self._saving_job_ids.discard(job_id)

    async def _save_character_job(
        self,
        job: dict[str, Any],
        *,
        override_name: str | None,
    ) -> SaveJobResult:
        job_id = str(job["id"])
        source = str(job["source"])
        project_id = str(job["project_id"])
        payload = job.get("result_payload")
        if (
            not isinstance(payload, Mapping)
            or not payload.get("structured_valid")
            or not isinstance(payload.get("draft"), Mapping)
        ):
            return SaveJobResult(
                saved=False,
                error="Character draft could not be parsed as structured JSON",
                job=job,
            )

        draft = dict(payload["draft"])
        if override_name is not None:
            cleaned = str(override_name).strip()[:MAX_ENTITY_NAME_CHARS].strip()
            if cleaned:
                draft["name"] = cleaned

        try:
            created = await self._scope_service.create_character(
                mode=source,
                project_id=project_id,
                **draft,
            )
        except Exception as exc:
            logger.bind(
                job_id=job_id, kind="character", error_type=type(exc).__name__
            ).warning("Failed to create character from writing helper job.")
            return SaveJobResult(
                saved=False,
                error=_sanitize_error_message(exc, default="Could not save character"),
                job=job,
            )

        created_id = str(created.get("id") or "")
        warning: str | None = None
        origin_scene_id = job.get("origin_scene_id")
        if origin_scene_id and created_id:
            try:
                await self._scope_service.link_scene_character(
                    mode=source,
                    scene_id=str(origin_scene_id),
                    character_id=created_id,
                )
            except Exception as exc:
                logger.bind(
                    job_id=job_id, kind="character", error_type=type(exc).__name__
                ).warning("Character saved but linking to originating scene failed.")
                warning = "Saved to project (originating scene no longer exists)"

        target_ids = [created_id] if created_id else []
        updated = await self._scope_service.update_helper_job(
            job_id,
            status="saved",
            saved_target_ids=target_ids,
            completed_at=job.get("completed_at") or _utc_now_iso(),
        )
        self._notify("saved", source, project_id)
        return SaveJobResult(
            saved=True,
            target_ids=tuple(target_ids),
            warning=warning,
            job=updated or job,
        )

    async def _save_world_info_job(
        self,
        job: dict[str, Any],
        *,
        override_name: str | None,
    ) -> SaveJobResult:
        job_id = str(job["id"])
        source = str(job["source"])
        project_id = str(job["project_id"])
        payload = job.get("result_payload")
        if (
            not isinstance(payload, Mapping)
            or not payload.get("structured_valid")
            or not isinstance(payload.get("draft"), Mapping)
        ):
            return SaveJobResult(
                saved=False,
                error="World-info draft could not be parsed as structured JSON",
                job=job,
            )

        draft = dict(payload["draft"])
        if override_name is not None:
            cleaned = str(override_name).strip()[:MAX_ENTITY_NAME_CHARS].strip()
            if cleaned:
                draft["name"] = cleaned

        try:
            created = await self._scope_service.create_world_info(
                mode=source,
                project_id=project_id,
                **draft,
            )
        except Exception as exc:
            logger.bind(
                job_id=job_id, kind="world_info", error_type=type(exc).__name__
            ).warning("Failed to create world-info from writing helper job.")
            return SaveJobResult(
                saved=False,
                error=_sanitize_error_message(exc, default="Could not save world-info"),
                job=job,
            )

        created_id = str(created.get("id") or "")
        warning: str | None = None
        origin_scene_id = job.get("origin_scene_id")
        if origin_scene_id and created_id:
            try:
                await self._scope_service.link_scene_world_info(
                    mode=source,
                    scene_id=str(origin_scene_id),
                    world_info_id=created_id,
                )
            except Exception as exc:
                logger.bind(
                    job_id=job_id, kind="world_info", error_type=type(exc).__name__
                ).warning("World-info saved but linking to originating scene failed.")
                warning = "Saved to project (originating scene no longer exists)"

        target_ids = [created_id] if created_id else []
        updated = await self._scope_service.update_helper_job(
            job_id,
            status="saved",
            saved_target_ids=target_ids,
            completed_at=job.get("completed_at") or _utc_now_iso(),
        )
        self._notify("saved", source, project_id)
        return SaveJobResult(
            saved=True,
            target_ids=tuple(target_ids),
            warning=warning,
            job=updated or job,
        )

    @staticmethod
    def _extract_research_cursor_offset(job: Mapping[str, Any]) -> int | None:
        raw_options = job.get("options")
        options: Mapping[str, Any] = (
            raw_options if isinstance(raw_options, Mapping) else {}
        )
        raw_snapshot = job.get("context_snapshot")
        snapshot: Mapping[str, Any] = (
            raw_snapshot if isinstance(raw_snapshot, Mapping) else {}
        )
        raw_cursor = options.get("cursor_offset")
        if raw_cursor is None:
            raw_cursor = snapshot.get("cursor_offset")
        if (
            isinstance(raw_cursor, int)
            and not isinstance(raw_cursor, bool)
            and raw_cursor >= 0
        ):
            return raw_cursor
        return None

    @staticmethod
    def _is_missing_scene_error(exc: Exception) -> bool:
        status_code = getattr(exc, "status_code", None)
        if status_code is None:
            response = getattr(exc, "response", None)
            status_code = getattr(response, "status_code", None)
        if status_code == 404:
            return True
        msg = str(exc).lower()
        return any(
            token in msg
            for token in ("scene not found", "not found", "does not exist", "deleted")
        )

    async def _save_research_job(
        self,
        job: dict[str, Any],
        *,
        fallback_scene_id: str | None,
    ) -> SaveJobResult:
        job_id = str(job["id"])
        source = str(job["source"])
        project_id = str(job["project_id"])
        origin_scene_id = str(job.get("origin_scene_id") or "").strip() or None
        clean_fallback = str(fallback_scene_id or "").strip() or None
        target_scene_id = origin_scene_id or clean_fallback
        if not target_scene_id:
            return SaveJobResult(
                saved=False,
                error="Open a scene to attach citations",
                job=job,
            )

        raw_payload = job.get("result_payload")
        payload: dict[str, Any] = (
            dict(raw_payload) if isinstance(raw_payload, Mapping) else {}
        )
        raw_citations = payload.get("citations")
        if not isinstance(raw_citations, list) or not raw_citations:
            return SaveJobResult(
                saved=False,
                error="No grounded citations to save",
                job=job,
            )

        cursor_offset = self._extract_research_cursor_offset(job)
        anchor_offset: int | None = (
            cursor_offset if origin_scene_id and target_scene_id == origin_scene_id else None
        )
        warning: str | None = None

        saved_target_ids: list[str] = [
            str(item) for item in (job.get("saved_target_ids") or ())
        ]
        raw_saved_indices = payload.get("saved_citation_indices")
        saved_index_set: set[int] = {
            int(idx)
            for idx in (raw_saved_indices or ())
            if isinstance(idx, int) and not isinstance(idx, bool)
        }

        current_job = job
        prompt = str(job.get("prompt") or "")
        for idx, cit in enumerate(raw_citations):
            if idx in saved_index_set:
                continue
            cit_map = cit if isinstance(cit, Mapping) else {}
            cit_source_type = (
                str(cit_map.get("source_type") or "research").strip() or "research"
            )
            raw_source_id = cit_map.get("source_id") or cit_map.get("url")
            raw_source_title = cit_map.get("source_title")
            raw_excerpt = cit_map.get("excerpt")

            create_kwargs: dict[str, Any] = {
                "mode": source,
                "source_type": cit_source_type,
                "source_id": str(raw_source_id) if raw_source_id is not None else None,
                "source_title": (
                    str(raw_source_title) if raw_source_title is not None else None
                ),
                "excerpt": str(raw_excerpt) if raw_excerpt is not None else None,
                "query_used": prompt,
                "anchor_offset": anchor_offset,
            }

            try:
                created = await self._scope_service.create_citation(
                    scene_id=str(target_scene_id),
                    **create_kwargs,
                )
            except Exception as exc:
                if (
                    origin_scene_id
                    and target_scene_id == origin_scene_id
                    and not saved_index_set
                    and self._is_missing_scene_error(exc)
                ):
                    if clean_fallback and clean_fallback != origin_scene_id:
                        target_scene_id = clean_fallback
                        anchor_offset = None
                        create_kwargs["anchor_offset"] = None
                        warning = (
                            "Originating scene was deleted — attached citations to active scene"
                        )
                        try:
                            created = await self._scope_service.create_citation(
                                scene_id=str(target_scene_id),
                                **create_kwargs,
                            )
                        except Exception as fallback_exc:
                            logger.bind(
                                job_id=job_id,
                                kind="research",
                                citation_index=idx,
                                error_type=type(fallback_exc).__name__,
                            ).warning(
                                "Failed to attach citation to fallback scene from writing helper job."
                            )
                            return SaveJobResult(
                                saved=False,
                                target_ids=tuple(saved_target_ids),
                                error=_sanitize_error_message(
                                    fallback_exc, default="Could not save citations"
                                ),
                                job=current_job,
                            )
                    else:
                        return SaveJobResult(
                            saved=False,
                            target_ids=tuple(saved_target_ids),
                            error=(
                                "Originating scene was deleted — open a scene to attach citations"
                            ),
                            job=current_job,
                        )
                else:
                    logger.bind(
                        job_id=job_id,
                        kind="research",
                        citation_index=idx,
                        error_type=type(exc).__name__,
                    ).warning("Failed to attach citation from writing helper job.")
                    payload["saved_citation_indices"] = sorted(saved_index_set)
                    partial_job = await self._safe_update_job(
                        job_id,
                        result_payload=payload,
                        saved_target_ids=saved_target_ids,
                    )
                    return SaveJobResult(
                        saved=False,
                        target_ids=tuple(saved_target_ids),
                        error=_sanitize_error_message(
                            exc, default="Could not save citations"
                        ),
                        job=partial_job or current_job,
                    )

            created_id = str(created.get("id") or "")
            if created_id:
                saved_target_ids.append(created_id)
            saved_index_set.add(idx)
            payload["saved_citation_indices"] = sorted(saved_index_set)
            persisted = await self._safe_update_job(
                job_id,
                result_payload=payload,
                saved_target_ids=saved_target_ids,
            )
            if persisted is not None:
                current_job = persisted

        updated = await self._scope_service.update_helper_job(
            job_id,
            status="saved",
            result_payload=payload,
            saved_target_ids=saved_target_ids,
            completed_at=current_job.get("completed_at") or _utc_now_iso(),
        )
        self._notify("saved", source, project_id)
        return SaveJobResult(
            saved=True,
            target_ids=tuple(saved_target_ids),
            warning=warning,
            job=updated or current_job,
        )

    async def list_jobs(self, *, source: str, project_id: str) -> list[dict[str, Any]]:
        """List non-discarded helper jobs for ``(source, project_id)``."""
        return await self._scope_service.list_helper_jobs(
            source=source,
            project_id=project_id,
            include_discarded=False,
        )

    async def counts_for_project(
        self, *, source: str, project_id: str
    ) -> WritingHelperCounts:
        """Return aggregate helper job counts for ``(source, project_id)``."""
        jobs = await self.list_jobs(source=source, project_id=project_id)
        return summarize_helper_counts(jobs)

    async def shutdown(self, *, timeout_s: float = 2.0) -> None:
        """Cancel all active helper tasks as ``interrupted`` within a bounded grace period.

        Idempotent across overlapping or repeated callers: shares and shields one
        internal shutdown task so teardown runs once.
        """
        self._shutting_down = True
        if self._shutdown_task is None:
            self._shutdown_task = asyncio.create_task(
                self._run_shutdown(timeout_s=timeout_s),
                name="writing-helper-runtime-shutdown",
            )
        await asyncio.shield(self._shutdown_task)

    async def _run_shutdown(self, *, timeout_s: float = 2.0) -> None:
        active_items = [
            (job_id, task)
            for job_id, task in list(self._tasks.items())
            if not task.done()
        ]
        if not active_items:
            return

        tasks: list[asyncio.Task[None]] = []
        for job_id, task in active_items:
            self._cancel_reasons[job_id] = "shutdown"
            cancel_event = self._cancel_events.get(job_id)
            if cancel_event is not None:
                cancel_event.set()
            task.cancel()
            tasks.append(task)

        _done, pending = await asyncio.wait(tasks, timeout=max(0.0, float(timeout_s)))

        for job_id, task in active_items:
            if task in pending or task.cancelled():
                existing: dict[str, Any] | None = None
                with contextlib.suppress(Exception):
                    existing = await self._scope_service.get_helper_job(job_id)
                if existing is None or existing.get("status") in {"queued", "running"}:
                    updated = await self._safe_update_job(
                        job_id,
                        status="interrupted",
                        error_message=_INTERRUPTED_REASON,
                        completed_at=None,
                    )
                    if updated is not None:
                        self._notify(
                            "interrupted", updated["source"], updated["project_id"]
                        )
            else:
                with contextlib.suppress(Exception):
                    task.exception()

    def _enqueue_job(
        self,
        job_id: str,
        request: WritingHelperRequest,
        provider_label: str,
    ) -> None:
        cancel_event = asyncio.Event()
        self._cancel_events[job_id] = cancel_event
        self._cancel_reasons.pop(job_id, None)
        task = asyncio.create_task(
            self._run_job(job_id, request, provider_label, cancel_event),
            name=f"writing-helper-{job_id}",
        )
        self._tasks[job_id] = task

        def _cleanup_done_task(done_task: asyncio.Task[None]) -> None:
            if self._tasks.get(job_id) is done_task:
                self._tasks.pop(job_id, None)
                self._cancel_events.pop(job_id, None)
                self._cancel_reasons.pop(job_id, None)

        task.add_done_callback(_cleanup_done_task)

    async def _safe_update_job(
        self, job_id: str, **fields: Any
    ) -> dict[str, Any] | None:
        try:
            return await self._scope_service.update_helper_job(job_id, **fields)
        except Exception as exc:
            logger.bind(job_id=job_id, error_type=type(exc).__name__).warning(
                "Could not persist writing helper job update."
            )
            return None

    async def _run_job(
        self,
        job_id: str,
        request: WritingHelperRequest,
        provider_label: str,
        cancel_event: asyncio.Event,
    ) -> None:
        current_task = asyncio.current_task()

        def _is_current() -> bool:
            return self._tasks.get(job_id) is current_task

        try:
            if not _is_current():
                return
            if cancel_event.is_set():
                raise asyncio.CancelledError()

            async with self._ensure_semaphore():
                if not _is_current() or self._cancel_reasons.get(job_id) == "discard":
                    return
                if cancel_event.is_set():
                    raise asyncio.CancelledError()

                running = await self._safe_update_job(
                    job_id,
                    status="running",
                    error_message=None,
                )
                if (
                    running is None
                    or not _is_current()
                    or self._cancel_reasons.get(job_id) == "discard"
                ):
                    return
                self._notify("running", request.source, request.project_id)

                final_label, result_markdown, result_payload = await self._execute_job(
                    job_id, request, provider_label, cancel_event
                )
                if not _is_current() or self._cancel_reasons.get(job_id) == "discard":
                    return
                if cancel_event.is_set():
                    raise asyncio.CancelledError()

                ready = await self._safe_update_job(
                    job_id,
                    status="ready",
                    provider_label=final_label or provider_label,
                    result_markdown=result_markdown,
                    result_payload=result_payload,
                    error_message=None,
                    completed_at=_utc_now_iso(),
                )
                if ready is not None and _is_current():
                    self._notify("ready", request.source, request.project_id)
        except asyncio.CancelledError:
            if not _is_current():
                return
            reason = self._cancel_reasons.get(job_id)
            if reason == "discard":
                return
            if reason == "shutdown" or self._shutting_down:
                interrupted = await self._safe_update_job(
                    job_id,
                    status="interrupted",
                    error_message=_INTERRUPTED_REASON,
                    completed_at=None,
                )
                if interrupted is not None and _is_current():
                    self._notify("interrupted", request.source, request.project_id)
            else:
                cancelled = await self._safe_update_job(
                    job_id,
                    status="cancelled",
                    error_message=_CANCELLED_REASON,
                    completed_at=_utc_now_iso(),
                )
                if cancelled is not None and _is_current():
                    self._notify("cancelled", request.source, request.project_id)
        except Exception as exc:
            if not _is_current() or self._cancel_reasons.get(job_id) == "discard":
                return
            logger.bind(
                job_id=job_id,
                kind=request.kind,
                error_type=type(exc).__name__,
            ).warning("Writing helper job execution failed.")
            failed = await self._safe_update_job(
                job_id,
                status="failed",
                error_message=_sanitize_error_message(exc),
                completed_at=_utc_now_iso(),
            )
            if failed is not None and _is_current():
                self._notify("failed", request.source, request.project_id)
        finally:
            if self._tasks.get(job_id) is current_task:
                self._tasks.pop(job_id, None)
            if self._cancel_events.get(job_id) is cancel_event:
                self._cancel_events.pop(job_id, None)
                self._cancel_reasons.pop(job_id, None)

    async def _run_completion(
        self,
        messages: list[dict[str, str]],
        *,
        cancel_event: asyncio.Event,
    ) -> tuple[str, str]:
        if cancel_event.is_set():
            raise asyncio.CancelledError()
        if self._completion_runner is None:
            return await self._ensure_backend().complete_isolated_messages(
                messages,
                cancel_event=cancel_event,
                timeout_s=self._llm_timeout_s,
            )

        kwargs: dict[str, Any] = {}
        accepts_timeout = False
        try:
            sig = inspect.signature(self._completion_runner)
            has_varkw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            if has_varkw or "cancel_event" in sig.parameters:
                kwargs["cancel_event"] = cancel_event
            if has_varkw or "timeout_s" in sig.parameters:
                kwargs["timeout_s"] = self._llm_timeout_s
                accepts_timeout = True
        except (TypeError, ValueError):
            kwargs = {"cancel_event": cancel_event, "timeout_s": self._llm_timeout_s}
            accepts_timeout = True

        coro = self._completion_runner(messages, **kwargs)
        if accepts_timeout:
            return await coro
        return await asyncio.wait_for(coro, timeout=self._llm_timeout_s)

    async def _execute_job(
        self,
        job_id: str,
        request: WritingHelperRequest,
        provider_label: str,
        cancel_event: asyncio.Event,
    ) -> tuple[str, str, dict[str, Any]]:
        if request.kind == "research":
            return await self._execute_research_job(job_id, request, cancel_event)
        if request.kind == "character":
            return await self._execute_character_job(job_id, request, cancel_event)
        if request.kind == "world_info":
            return await self._execute_world_info_job(job_id, request, cancel_event)
        return await self._execute_custom_job(request, cancel_event)

    async def _execute_custom_job(
        self,
        request: WritingHelperRequest,
        cancel_event: asyncio.Event,
    ) -> tuple[str, str, dict[str, Any]]:
        messages = build_helper_messages(request)
        used_label, text = await self._run_completion(
            messages, cancel_event=cancel_event
        )
        return used_label, text, {}

    async def _execute_character_job(
        self,
        job_id: str,
        request: WritingHelperRequest,
        cancel_event: asyncio.Event,
    ) -> tuple[str, str, dict[str, Any]]:
        existing_characters: list[Mapping[str, Any]] = []
        try:
            rows = await self._scope_service.list_characters(
                mode=request.source,
                project_id=request.project_id,
            )
            existing_characters = list(rows or [])[:_EXISTING_CONTEXT_LIMIT]
        except Exception as exc:
            logger.bind(job_id=job_id, error_type=type(exc).__name__).warning(
                "Could not fetch existing characters for writing helper context."
            )

        messages = build_helper_messages(
            request, existing_characters=existing_characters
        )
        used_label, text = await self._run_completion(
            messages, cancel_event=cancel_event
        )
        draft, valid = normalize_character_draft(text)
        payload: dict[str, Any] = {
            "structured_valid": valid,
            "draft": draft,
        }
        markdown = (
            format_helper_preview_markdown(
                {
                    "kind": "character",
                    "status": "ready",
                    "result_payload": payload,
                    "result_markdown": text,
                }
            )
            if valid
            else text
        )
        return used_label, markdown, payload

    async def _execute_world_info_job(
        self,
        job_id: str,
        request: WritingHelperRequest,
        cancel_event: asyncio.Event,
    ) -> tuple[str, str, dict[str, Any]]:
        existing_world_info: list[Mapping[str, Any]] = []
        try:
            rows = await self._scope_service.list_world_info(
                mode=request.source,
                project_id=request.project_id,
            )
            existing_world_info = list(rows or [])[:_EXISTING_CONTEXT_LIMIT]
        except Exception as exc:
            logger.bind(job_id=job_id, error_type=type(exc).__name__).warning(
                "Could not fetch existing world-info for writing helper context."
            )

        messages = build_helper_messages(
            request, existing_world_info=existing_world_info
        )
        used_label, text = await self._run_completion(
            messages, cancel_event=cancel_event
        )
        draft, valid = normalize_world_info_draft(text)
        payload: dict[str, Any] = {
            "structured_valid": valid,
            "draft": draft,
        }
        markdown = (
            format_helper_preview_markdown(
                {
                    "kind": "world_info",
                    "status": "ready",
                    "result_payload": payload,
                    "result_markdown": text,
                }
            )
            if valid
            else text
        )
        return used_label, markdown, payload

    async def _fetch_project_research(
        self,
        job_id: str,
        request: WritingHelperRequest,
    ) -> tuple[list[dict[str, Any]], ResearchSourceDiagnostic]:
        if not request.origin_scene_id:
            return [], ResearchSourceDiagnostic(
                source="project",
                status="unavailable",
                detail="No active scene for project search",
                hit_count=0,
            )
        try:
            response = await asyncio.wait_for(
                self._scope_service.research_scene(
                    mode=request.source,
                    scene_id=request.origin_scene_id,
                    query=request.prompt,
                    top_k=_RESEARCH_TOP_K,
                ),
                timeout=_PROJECT_RESEARCH_TIMEOUT_S,
            )
        except asyncio.TimeoutError:
            return [], ResearchSourceDiagnostic(
                source="project",
                status="failed",
                detail="Timed out after 10s",
                hit_count=0,
            )
        except Exception as exc:
            logger.bind(job_id=job_id, error_type=type(exc).__name__).warning(
                "Project research source failed."
            )
            return [], ResearchSourceDiagnostic(
                source="project",
                status="failed",
                detail=_sanitize_error_message(exc, default="Project search failed"),
                hit_count=0,
            )

        raw_results = (
            response.get("results", []) if isinstance(response, Mapping) else []
        )
        hits: list[dict[str, Any]] = []
        for item in raw_results or ():
            if not isinstance(item, Mapping):
                continue
            title = (
                str(item.get("title") or item.get("source_title") or "").strip()
                or "Project match"
            )
            source_id = item.get("source_id")
            hits.append(
                {
                    "source_type": "project",
                    "source_id": str(source_id) if source_id is not None else None,
                    "source_title": title,
                    "excerpt": _bound_excerpt(item.get("excerpt") or ""),
                    "url": None,
                }
            )
        if not hits:
            return [], ResearchSourceDiagnostic(
                source="project",
                status="empty",
                detail="No matches",
                hit_count=0,
            )
        return hits, ResearchSourceDiagnostic(
            source="project",
            status="ok",
            detail=f"{len(hits)} matches",
            hit_count=len(hits),
        )

    async def _fetch_library_research(
        self,
        job_id: str,
        request: WritingHelperRequest,
    ) -> tuple[list[dict[str, Any]], ResearchSourceDiagnostic]:
        try:
            if self._rag_search_runner is not None:
                outcome = await asyncio.wait_for(
                    self._rag_search_runner(request.prompt, _RESEARCH_TOP_K),
                    timeout=_LIBRARY_RESEARCH_TIMEOUT_S,
                )
            elif self._app_instance is not None:
                from ...Library.library_rag_service import (
                    LibraryRagSearchRequest,
                    run_library_rag_search,
                )

                rag_req = LibraryRagSearchRequest(
                    query=request.prompt,
                    source_types=("notes", "media", "conversations"),
                    mode="rag",
                    top_k=_RESEARCH_TOP_K,
                    include_citations=True,
                )
                outcome = await asyncio.wait_for(
                    run_library_rag_search(self._app_instance, rag_req),
                    timeout=_LIBRARY_RESEARCH_TIMEOUT_S,
                )
            else:
                return [], ResearchSourceDiagnostic(
                    source="library",
                    status="unavailable",
                    detail="Library RAG unavailable",
                    hit_count=0,
                )
        except asyncio.TimeoutError:
            return [], ResearchSourceDiagnostic(
                source="library",
                status="failed",
                detail="Timed out after 15s",
                hit_count=0,
            )
        except Exception as exc:
            logger.bind(job_id=job_id, error_type=type(exc).__name__).warning(
                "Library RAG research source failed."
            )
            return [], ResearchSourceDiagnostic(
                source="library",
                status="failed",
                detail=_sanitize_error_message(exc, default="Library search failed"),
                hit_count=0,
            )

        status = str(getattr(outcome, "status", "") or "").strip().lower()
        if status == "blocked":
            why = getattr(getattr(outcome, "recovery_state", None), "why", None)
            return [], ResearchSourceDiagnostic(
                source="library",
                status="unavailable",
                detail=str(why or "Library RAG unavailable"),
                hit_count=0,
            )
        if status == "failed":
            why = getattr(getattr(outcome, "recovery_state", None), "why", None)
            return [], ResearchSourceDiagnostic(
                source="library",
                status="failed",
                detail=str(why or "Library RAG failed"),
                hit_count=0,
            )

        if hasattr(outcome, "results"):
            raw_rows = getattr(outcome, "results", ()) or ()
        elif isinstance(outcome, Mapping):
            raw_rows = outcome.get("results") or outcome.get("items") or ()
        elif isinstance(outcome, Sequence) and not isinstance(outcome, (str, bytes)):
            raw_rows = outcome
        else:
            raw_rows = ()

        hits: list[dict[str, Any]] = []
        for row in raw_rows:
            if isinstance(row, Mapping):
                title = (
                    str(
                        row.get("title")
                        or row.get("document_title")
                        or row.get("source_title")
                        or ""
                    ).strip()
                    or "Library source"
                )
                source_id = row.get("source_id") or row.get("result_id")
                snippet = (
                    row.get("snippet") or row.get("excerpt") or row.get("text") or ""
                )
            else:
                title = (
                    str(getattr(row, "title", "") or "").strip() or "Library source"
                )
                source_id = getattr(row, "source_id", None) or getattr(
                    row, "result_id", None
                )
                snippet = (
                    getattr(row, "_snippet_plain", None)
                    or getattr(row, "snippet", None)
                    or ""
                )
            hits.append(
                {
                    "source_type": "library",
                    "source_id": str(source_id) if source_id else None,
                    "source_title": title,
                    "excerpt": _bound_excerpt(snippet),
                    "url": None,
                }
            )
        if not hits:
            return [], ResearchSourceDiagnostic(
                source="library",
                status="empty",
                detail="No matches",
                hit_count=0,
            )
        return hits, ResearchSourceDiagnostic(
            source="library",
            status="ok",
            detail=f"{len(hits)} matches",
            hit_count=len(hits),
        )

    async def _fetch_web_research(
        self,
        job_id: str,
        request: WritingHelperRequest,
    ) -> tuple[list[dict[str, Any]], ResearchSourceDiagnostic]:
        try:
            if self._web_search_runner is not None:
                _backend_note, items = await asyncio.wait_for(
                    self._web_search_runner(request.prompt, _RESEARCH_TOP_K),
                    timeout=_WEB_RESEARCH_TIMEOUT_S,
                )
            else:
                from ...Tools.web_tool_impls import web_search_items

                _backend_note, items = await asyncio.wait_for(
                    asyncio.to_thread(
                        web_search_items,
                        request.prompt,
                        result_count=_RESEARCH_TOP_K,
                    ),
                    timeout=_WEB_RESEARCH_TIMEOUT_S,
                )
        except asyncio.TimeoutError:
            return [], ResearchSourceDiagnostic(
                source="web",
                status="failed",
                detail="Timed out after 20s",
                hit_count=0,
            )
        except Exception as exc:
            logger.bind(job_id=job_id, error_type=type(exc).__name__).warning(
                "Web research source failed."
            )
            return [], ResearchSourceDiagnostic(
                source="web",
                status="failed",
                detail=_sanitize_error_message(exc, default="Web search failed"),
                hit_count=0,
            )

        hits: list[dict[str, Any]] = []
        for item in items or ():
            if isinstance(item, Mapping):
                url = str(item.get("url") or "").strip() or None
                title = str(item.get("title") or "").strip() or url or "Web result"
                snippet = item.get("snippet") or item.get("excerpt") or ""
            else:
                url = str(getattr(item, "url", "") or "").strip() or None
                title = (
                    str(getattr(item, "title", "") or "").strip()
                    or url
                    or "Web result"
                )
                snippet = getattr(item, "snippet", "") or ""
            hits.append(
                {
                    "source_type": "web",
                    "source_id": url,
                    "source_title": title,
                    "excerpt": _bound_excerpt(snippet),
                    "url": url,
                }
            )
        if not hits:
            return [], ResearchSourceDiagnostic(
                source="web",
                status="empty",
                detail="No matches",
                hit_count=0,
            )
        return hits, ResearchSourceDiagnostic(
            source="web",
            status="ok",
            detail=f"{len(hits)} matches",
            hit_count=len(hits),
        )

    async def _execute_research_job(
        self,
        job_id: str,
        request: WritingHelperRequest,
        cancel_event: asyncio.Event,
    ) -> tuple[str, str, dict[str, Any]]:
        enabled = set(request.research_sources)
        source_tasks: dict[
            ResearchSourceKey,
            asyncio.Task[tuple[list[dict[str, Any]], ResearchSourceDiagnostic]],
        ] = {}
        fetchers: dict[
            ResearchSourceKey,
            Callable[
                [str, WritingHelperRequest],
                Awaitable[tuple[list[dict[str, Any]], ResearchSourceDiagnostic]],
            ],
        ] = {
            "project": self._fetch_project_research,
            "library": self._fetch_library_research,
            "web": self._fetch_web_research,
        }

        for src in RESEARCH_SOURCE_KEYS:
            if src in enabled:
                source_tasks[src] = asyncio.create_task(
                    fetchers[src](job_id, request),
                    name=f"writing-research-{src}-{job_id}",
                )

        raw_hits: list[dict[str, Any]] = []
        diagnostics: list[ResearchSourceDiagnostic] = []
        try:
            if source_tasks:
                await asyncio.gather(*source_tasks.values())
            for src in RESEARCH_SOURCE_KEYS:
                if src not in source_tasks:
                    diagnostics.append(
                        ResearchSourceDiagnostic(
                            source=src,
                            status="skipped",
                            detail="Not selected",
                            hit_count=0,
                        )
                    )
                    continue
                hits, diag = source_tasks[src].result()
                raw_hits.extend(hits)
                diagnostics.append(diag)
        except BaseException:
            for subtask in source_tasks.values():
                if not subtask.done():
                    subtask.cancel()
            if source_tasks:
                await asyncio.gather(*source_tasks.values(), return_exceptions=True)
            raise

        if cancel_event.is_set():
            raise asyncio.CancelledError()

        candidates: list[ResearchSourceCandidate] = []
        seen_keys: set[tuple[str, str]] = set()
        for hit in raw_hits:
            if len(candidates) >= MAX_RESEARCH_SOURCES:
                break
            src_type = hit["source_type"]
            dedup_id = str(
                hit.get("url") or hit.get("source_id") or hit.get("source_title") or ""
            ).strip().casefold()
            dedup_key = (src_type, dedup_id)
            if dedup_id and dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)
            tag = f"S{len(candidates) + 1}"
            candidates.append(
                ResearchSourceCandidate(
                    tag=tag,
                    source_type=src_type,
                    source_id=hit.get("source_id"),
                    source_title=hit["source_title"],
                    excerpt=_bound_excerpt(hit.get("excerpt") or ""),
                    url=hit.get("url"),
                )
            )

        messages = build_helper_messages(request, sources=candidates)
        used_label, text = await self._run_completion(
            messages, cancel_event=cancel_event
        )
        citations = extract_grounded_citations(text, candidates)
        payload: dict[str, Any] = {
            "citations": citations,
            "all_sources": [cand.to_dict() for cand in candidates],
            "diagnostics": [diag.to_dict() for diag in diagnostics],
            "ungrounded": len(candidates) == 0,
            "saved_citation_indices": [],
        }
        return used_label, text, payload


__all__ = [
    "SaveJobResult",
    "WritingHelperRuntime",
]
