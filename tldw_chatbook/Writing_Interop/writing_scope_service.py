"""Mode-aware routing for the writing-suite parity seam."""

from __future__ import annotations

import asyncio
import contextvars
import functools
import inspect
import threading
import time
from contextlib import nullcontext

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from enum import Enum
from typing import Any, Mapping

from tldw_chatbook.Backup_Recovery.runtime_producer_lifetime import (
    ProducerLifetime,
    producer_call,
)

from .server_writing_service import (
    REASON_DIRECT_MANUSCRIPT_SCENE,
    REASON_SCENE_REPARENT,
    REASON_TRASH_RESTORE,
    REASON_VERSION_HISTORY,
)
from .writing_normalizers import normalize_writing_record, normalize_writing_structure


_UNSET = object()

_LOCAL_UNSUPPORTED_CAPABILITIES: list[dict[str, Any]] = []

_SERVER_UNSUPPORTED_CAPABILITIES = [
    {
        "operation_id": "writing.scenes.direct_manuscript_level.server",
        "source": "server",
        "supported": False,
        "reason_code": "server_contract_missing",
        "user_message": REASON_DIRECT_MANUSCRIPT_SCENE,
        "affected_action_ids": [
            "writing.scenes.create.server",
            "writing.scenes.list.server",
        ],
    },
]


class WritingBackend(str, Enum):
    LOCAL = "local"
    SERVER = "server"


def is_async_callable(candidate: Any) -> bool:
    """True when calling ``candidate`` returns an awaitable by contract."""
    if inspect.iscoroutinefunction(candidate):
        return True
    call = getattr(candidate, "__call__", None)
    return call is not None and inspect.iscoroutinefunction(call)


_BACKEND_EXECUTOR: ThreadPoolExecutor | None = None
_BACKEND_EXECUTOR_LOCK = threading.Lock()


def _backend_executor() -> ThreadPoolExecutor:
    """The single thread every synchronous writing-backend call runs on.

    ONE worker, deliberately (review fix, TASK-21125). The local backend's
    update/delete/restore/reorder paths read-and-version-check in one committed
    transaction and write in the next; before the offload every scope call ran
    inline on the event loop, so those two halves could never interleave. A
    default-pool dispatch reintroduced that window as a real lost update
    (measured: 59 of 60 concurrent same-version writes silently discarded one
    writer's content while both were told they succeeded). Serialising the
    backend on one thread restores the loop's ordering guarantee and keeps the
    whole latency win -- the work simply happens off the loop instead of on it.
    """
    global _BACKEND_EXECUTOR
    if _BACKEND_EXECUTOR is None:
        with _BACKEND_EXECUTOR_LOCK:
            if _BACKEND_EXECUTOR is None:
                _BACKEND_EXECUTOR = ThreadPoolExecutor(
                    max_workers=1,
                    thread_name_prefix="writing-backend",
                )
    return _BACKEND_EXECUTOR


async def _run_on_backend_thread(call: Any, *, lifetime=None, pending=None) -> Any:
    """Await ``call()`` on the shared single backend thread.

    Mirrors ``asyncio.to_thread``'s contextvar propagation, which
    ``run_in_executor`` does not do on its own.
    """
    operation = lifetime.operation() if lifetime is not None else nullcontext()
    with operation:
        loop = asyncio.get_running_loop()
        context = contextvars.copy_context()
        future = loop.run_in_executor(
            _backend_executor(), functools.partial(context.run, call)
        )
        if pending is not None:
            pending.add(future)

            def finished(completed):
                pending.discard(completed)
                if not completed.cancelled():
                    completed.exception()

            future.add_done_callback(finished)
        return await asyncio.shield(future)


class _ThreadOffloadedBackend:
    """Runs a synchronous writing backend's calls on the backend thread.

    TASK-21125: the local backend is plain blocking SQLite, and every scope
    method invoked it inline -- so an outline click or an autosave opened,
    queried and committed on the Textual event loop. Wrapping the backend here
    (rather than at each of the ~70 call sites) keeps every scope method's
    ``_maybe_await`` seam working unchanged: the wrapper returns a coroutine.

    Backends that are already asynchronous pass straight through, so the server
    backend never pays a thread hop.
    """

    __slots__ = ("_backend", "_lifetime", "_pending")

    def __init__(self, backend: Any, *, lifetime=None, pending=None) -> None:
        self._backend = backend
        self._lifetime = lifetime
        self._pending = pending

    def __getattr__(self, name: str) -> Any:
        attribute = getattr(self._backend, name)
        if not callable(attribute) or is_async_callable(attribute):
            return attribute

        @functools.wraps(attribute)
        def _offloaded(*args: Any, **kwargs: Any) -> Any:
            return _run_on_backend_thread(
                functools.partial(attribute, *args, **kwargs),
                lifetime=self._lifetime,
                pending=self._pending,
            )

        return _offloaded


class WritingScopeService:
    """Route writing operations to local or server backends with policy enforcement."""

    def __init__(
        self, *, local_service: Any, server_service: Any, policy_enforcer: Any = None
    ):
        self._producer_lifetime = ProducerLifetime()
        self._pending_backend_work = set()
        self._maintenance_close_task = None
        self.local_service = local_service
        self.server_service = server_service
        self.policy_enforcer = policy_enforcer

    def _maintenance_close_admission(self):
        """Fence new scope calls before local persistence admission closes."""
        self._producer_lifetime.close()

    async def _maintenance_drain(self, deadline):
        """Settle accepted calls and retire the local cache on its executor."""
        if not await self._producer_lifetime.drain(deadline):
            return False
        while self._pending_backend_work:
            if time.monotonic() >= deadline:
                return False
            await asyncio.sleep(min(0.01, max(0, deadline - time.monotonic())))
        if self.local_service is None:
            return True
        from .local_writing_service import LocalWritingService

        if type(self.local_service) is not LocalWritingService:
            raise RuntimeError("runtime_owner_unqualified")
        from tldw_chatbook.Backup_Recovery.participants import (
            close_settled_core_cache,
        )

        if self._maintenance_close_task is None or (
            self._maintenance_close_task.done()
            and not self._maintenance_close_task.result()
        ):
            self._maintenance_close_task = asyncio.create_task(
                _run_on_backend_thread(
                    functools.partial(close_settled_core_cache, self.local_service)
                )
            )
        try:
            return await asyncio.wait_for(
                asyncio.shield(self._maintenance_close_task),
                max(0, deadline - time.monotonic()),
            )
        except TimeoutError:
            return False

    def _maintenance_resume(self):
        """Reopen the same service after its native work has settled."""
        if self._pending_backend_work or (
            self._maintenance_close_task is not None
            and not self._maintenance_close_task.done()
        ):
            raise RuntimeError("runtime_work_not_settled")
        if self._maintenance_close_task is not None:
            self._maintenance_close_task.result()
            self._maintenance_close_task = None
        self._producer_lifetime.resume()

    def _normalize_mode(self, mode: WritingBackend | str | None) -> WritingBackend:
        if mode is None:
            return WritingBackend.LOCAL
        if isinstance(mode, WritingBackend):
            return mode
        try:
            return WritingBackend(str(mode))
        except ValueError as exc:
            raise ValueError(f"Invalid writing backend: {mode}") from exc

    def _service_for_mode(self, mode: WritingBackend) -> Any:
        """Return the backend for ``mode``, offloading synchronous calls.

        ``self.local_service`` / ``self.server_service`` keep their identity --
        callers (and the packaging wiring test) still see the objects that were
        passed in; only the dispatch path is wrapped (TASK-21125).
        """
        if mode == WritingBackend.LOCAL:
            if self.local_service is None:
                raise ValueError("Local writing backend is unavailable.")
            return _ThreadOffloadedBackend(
                self.local_service, lifetime=self._producer_lifetime,
                pending=self._pending_backend_work,
            )
        if self.server_service is None:
            raise ValueError("Server writing backend is unavailable.")
        return _ThreadOffloadedBackend(
            self.server_service, lifetime=self._producer_lifetime,
            pending=self._pending_backend_work,
        )

    async def _maybe_await(self, value: Any) -> Any:
        if inspect.isawaitable(value):
            return await value
        return value

    def _enforce_policy(self, action_id: str) -> None:
        if self.policy_enforcer is None:
            return
        self.policy_enforcer.require_allowed(action_id=action_id)

    @staticmethod
    def _action_id(resource: str, action: str, mode: WritingBackend) -> str:
        return f"writing.{resource}.{action}.{mode.value}"

    @staticmethod
    def _normalize_result(mode: WritingBackend, kind: str, value: Any) -> Any:
        if isinstance(value, list):
            return [normalize_writing_record(mode.value, kind, item) for item in value]
        if isinstance(value, dict):
            return normalize_writing_record(mode.value, kind, value)
        return value

    def list_unsupported_capabilities(
        self,
        *,
        mode: WritingBackend | str | None = None,
    ) -> list[dict[str, Any]]:
        normalized_mode = self._normalize_mode(mode)
        if normalized_mode == WritingBackend.LOCAL:
            return [dict(item) for item in _LOCAL_UNSUPPORTED_CAPABILITIES]
        return [dict(item) for item in _SERVER_UNSUPPORTED_CAPABILITIES]

    def get_capability(
        self,
        *,
        mode: WritingBackend | str | None = None,
        action: str,
        entity_kind: str,
        parent_kind: str | None = None,
        **metadata: Any,
    ) -> Any:
        normalized_mode = self._normalize_mode(mode)
        reason = None
        if action == "search_project":
            reason = "Project-wide Writing search is unavailable for this source."
        elif action in {"create_version", "restore_version"} and entity_kind not in {
            "scene",
            "chapter",
            "manuscript",
        }:
            reason = (
                "Version history is available for manuscripts, chapters and scenes."
            )
        elif normalized_mode == WritingBackend.SERVER:
            try:
                service = self._service_for_mode(normalized_mode)
            except ValueError:
                service = None
                reason = "Server writing service is not configured."
            if reason is None:
                if action == "reparent" and entity_kind == "scene":
                    reason = REASON_SCENE_REPARENT
                elif (
                    action in {"create", "move"}
                    and entity_kind == "scene"
                    and parent_kind == "manuscript"
                ):
                    reason = REASON_DIRECT_MANUSCRIPT_SCENE
                elif action == "restore" and entity_kind == "trash":
                    if not callable(getattr(service, "restore_trash", None)):
                        reason = REASON_TRASH_RESTORE
                elif action == "list" and entity_kind == "trash":
                    if not callable(getattr(service, "list_trash", None)):
                        reason = REASON_TRASH_RESTORE
                elif (
                    action in {"create", "list", "restore"}
                    and entity_kind == "version"
                ):
                    version_method = (
                        "list_versions" if action == "list" else f"{action}_version"
                    )
                    if not callable(getattr(service, version_method, None)):
                        reason = REASON_VERSION_HISTORY
                elif action in {"create_version", "restore_version"}:
                    if not callable(getattr(service, action, None)):
                        reason = REASON_VERSION_HISTORY
        elif self.local_service is None:
            reason = "Local writing service is not configured."
        capability_metadata = {
            "mode": normalized_mode.value,
            "action": action,
            "entity_kind": entity_kind,
            "parent_kind": parent_kind,
            **metadata,
        }
        return SimpleNamespace(
            supported=reason is None,
            reason=reason,
            metadata=capability_metadata,
        )

    def _require_method(
        self, service: Any, method_name: str, mode: WritingBackend
    ) -> Any:
        method = getattr(service, method_name, None)
        if callable(method):
            return method
        raise NotImplementedError(
            f"{mode.value} writing backend does not implement {method_name}."
        )

    @producer_call
    async def list_projects(
        self,
        *,
        mode: WritingBackend | str | None = None,
        limit: int = 100,
        offset: int = 0,
        status: str | None = None,
    ) -> list[dict[str, Any]]:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("projects", "list", normalized_mode))
        result = await self._maybe_await(
            self._service_for_mode(normalized_mode).list_projects(
                limit=limit, offset=offset, status=status
            )
        )
        return self._normalize_result(normalized_mode, "project", result)

    @producer_call
    async def create_project(
        self,
        *,
        mode: WritingBackend | str | None = None,
        title: str,
        **kwargs: Any,
    ) -> dict[str, Any]:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("projects", "create", normalized_mode))
        result = await self._maybe_await(
            self._service_for_mode(normalized_mode).create_project(
                title=title, **kwargs
            )
        )
        return self._normalize_result(normalized_mode, "project", result)

    @producer_call
    async def get_project(
        self,
        *,
        mode: WritingBackend | str | None = None,
        project_id: str,
    ) -> dict[str, Any] | None:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("projects", "detail", normalized_mode))
        result = await self._maybe_await(
            self._service_for_mode(normalized_mode).get_project(project_id)
        )
        return self._normalize_result(normalized_mode, "project", result)

    @producer_call
    async def get_structure(
        self,
        *,
        mode: WritingBackend | str | None = None,
        project_id: str,
    ) -> dict[str, Any]:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("projects", "structure", normalized_mode))
        result = await self._maybe_await(
            self._service_for_mode(normalized_mode).get_structure(project_id)
        )
        return normalize_writing_structure(normalized_mode.value, result)

    @producer_call
    async def update_project(
        self,
        *,
        mode: WritingBackend | str | None = None,
        project_id: str,
        expected_version: int | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("projects", "update", normalized_mode))
        result = await self._maybe_await(
            self._service_for_mode(normalized_mode).update_project(
                project_id,
                expected_version=expected_version,
                **kwargs,
            )
        )
        return self._normalize_result(normalized_mode, "project", result)

    @producer_call
    async def delete_project(
        self,
        *,
        mode: WritingBackend | str | None = None,
        project_id: str,
        expected_version: int | None = None,
    ) -> bool:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("projects", "delete", normalized_mode))
        return bool(
            await self._maybe_await(
                self._service_for_mode(normalized_mode).delete_project(
                    project_id,
                    expected_version=expected_version,
                )
            )
        )

    @producer_call
    async def create_manuscript(
        self,
        *,
        mode: WritingBackend | str | None = None,
        project_id: str,
        title: str,
        **kwargs: Any,
    ) -> dict[str, Any]:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("manuscripts", "create", normalized_mode))
        result = await self._maybe_await(
            self._service_for_mode(normalized_mode).create_manuscript(
                project_id, title=title, **kwargs
            )
        )
        return self._normalize_result(normalized_mode, "manuscript", result)

    @producer_call
    async def list_manuscripts(
        self,
        *,
        mode: WritingBackend | str | None = None,
        project_id: str,
    ) -> list[dict[str, Any]]:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("manuscripts", "list", normalized_mode))
        result = await self._maybe_await(
            self._service_for_mode(normalized_mode).list_manuscripts(project_id)
        )
        return self._normalize_result(normalized_mode, "manuscript", result)

    @producer_call
    async def get_manuscript(
        self,
        *,
        mode: WritingBackend | str | None = None,
        manuscript_id: str,
    ) -> dict[str, Any] | None:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("manuscripts", "detail", normalized_mode))
        result = await self._maybe_await(
            self._service_for_mode(normalized_mode).get_manuscript(manuscript_id)
        )
        return self._normalize_result(normalized_mode, "manuscript", result)

    @producer_call
    async def update_manuscript(
        self,
        *,
        mode: WritingBackend | str | None = None,
        manuscript_id: str,
        expected_version: int | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("manuscripts", "update", normalized_mode))
        result = await self._maybe_await(
            self._service_for_mode(normalized_mode).update_manuscript(
                manuscript_id,
                expected_version=expected_version,
                **kwargs,
            )
        )
        return self._normalize_result(normalized_mode, "manuscript", result)

    @producer_call
    async def delete_manuscript(
        self,
        *,
        mode: WritingBackend | str | None = None,
        manuscript_id: str,
        expected_version: int | None = None,
    ) -> bool:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("manuscripts", "delete", normalized_mode))
        return bool(
            await self._maybe_await(
                self._service_for_mode(normalized_mode).delete_manuscript(
                    manuscript_id,
                    expected_version=expected_version,
                )
            )
        )

    @producer_call
    async def create_chapter(
        self,
        *,
        mode: WritingBackend | str | None = None,
        project_id: str,
        title: str,
        manuscript_id: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("chapters", "create", normalized_mode))
        result = await self._maybe_await(
            self._service_for_mode(normalized_mode).create_chapter(
                project_id,
                title=title,
                manuscript_id=manuscript_id,
                **kwargs,
            )
        )
        return self._normalize_result(normalized_mode, "chapter", result)

    @producer_call
    async def list_chapters(
        self,
        *,
        mode: WritingBackend | str | None = None,
        project_id: str,
        manuscript_id: str | None = None,
    ) -> list[dict[str, Any]]:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("chapters", "list", normalized_mode))
        result = await self._maybe_await(
            self._service_for_mode(normalized_mode).list_chapters(
                project_id,
                manuscript_id=manuscript_id,
            )
        )
        return self._normalize_result(normalized_mode, "chapter", result)

    @producer_call
    async def get_chapter(
        self,
        *,
        mode: WritingBackend | str | None = None,
        chapter_id: str,
    ) -> dict[str, Any] | None:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("chapters", "detail", normalized_mode))
        result = await self._maybe_await(
            self._service_for_mode(normalized_mode).get_chapter(chapter_id)
        )
        return self._normalize_result(normalized_mode, "chapter", result)

    @producer_call
    async def update_chapter(
        self,
        *,
        mode: WritingBackend | str | None = None,
        chapter_id: str,
        expected_version: int | None = None,
        manuscript_id: Any = _UNSET,
        **kwargs: Any,
    ) -> dict[str, Any]:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("chapters", "update", normalized_mode))
        if manuscript_id is not _UNSET:
            kwargs["manuscript_id"] = manuscript_id
        result = await self._maybe_await(
            self._service_for_mode(normalized_mode).update_chapter(
                chapter_id,
                expected_version=expected_version,
                **kwargs,
            )
        )
        return self._normalize_result(normalized_mode, "chapter", result)

    @producer_call
    async def delete_chapter(
        self,
        *,
        mode: WritingBackend | str | None = None,
        chapter_id: str,
        expected_version: int | None = None,
    ) -> bool:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("chapters", "delete", normalized_mode))
        return bool(
            await self._maybe_await(
                self._service_for_mode(normalized_mode).delete_chapter(
                    chapter_id,
                    expected_version=expected_version,
                )
            )
        )

    @producer_call
    async def create_scene(
        self,
        *,
        mode: WritingBackend | str | None = None,
        chapter_id: str | None,
        manuscript_id: str | None = None,
        title: str,
        content_markdown: str = "",
        **kwargs: Any,
    ) -> dict[str, Any]:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("scenes", "create", normalized_mode))
        result = await self._maybe_await(
            self._service_for_mode(normalized_mode).create_scene(
                chapter_id,
                manuscript_id=manuscript_id,
                title=title,
                content_markdown=content_markdown,
                **kwargs,
            )
        )
        return self._normalize_result(normalized_mode, "scene", result)

    @producer_call
    async def list_scenes(
        self,
        *,
        mode: WritingBackend | str | None = None,
        chapter_id: str | None = None,
        manuscript_id: str | None = None,
    ) -> list[dict[str, Any]]:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("scenes", "list", normalized_mode))
        result = await self._maybe_await(
            self._service_for_mode(normalized_mode).list_scenes(
                chapter_id,
                manuscript_id=manuscript_id,
            )
        )
        return self._normalize_result(normalized_mode, "scene", result)

    @producer_call
    async def get_scene(
        self,
        *,
        mode: WritingBackend | str | None = None,
        scene_id: str,
    ) -> dict[str, Any] | None:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("scenes", "detail", normalized_mode))
        result = await self._maybe_await(
            self._service_for_mode(normalized_mode).get_scene(scene_id)
        )
        return self._normalize_result(normalized_mode, "scene", result)

    @producer_call
    async def update_scene(
        self,
        *,
        mode: WritingBackend | str | None = None,
        scene_id: str,
        expected_version: int | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("scenes", "update", normalized_mode))
        result = await self._maybe_await(
            self._service_for_mode(normalized_mode).update_scene(
                scene_id,
                expected_version=expected_version,
                **kwargs,
            )
        )
        return self._normalize_result(normalized_mode, "scene", result)

    @producer_call
    async def delete_scene(
        self,
        *,
        mode: WritingBackend | str | None = None,
        scene_id: str,
        expected_version: int | None = None,
    ) -> bool:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("scenes", "delete", normalized_mode))
        return bool(
            await self._maybe_await(
                self._service_for_mode(normalized_mode).delete_scene(
                    scene_id,
                    expected_version=expected_version,
                )
            )
        )

    @producer_call
    async def create_character(
        self,
        *,
        mode: WritingBackend | str | None = None,
        project_id: str,
        name: str,
        **kwargs: Any,
    ) -> dict[str, Any]:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("characters", "create", normalized_mode))
        service = self._service_for_mode(normalized_mode)
        result = await self._maybe_await(
            self._require_method(service, "create_character", normalized_mode)(
                project_id, name=name, **kwargs
            )
        )
        return self._normalize_result(normalized_mode, "character", result)

    @producer_call
    async def list_characters(
        self,
        *,
        mode: WritingBackend | str | None = None,
        project_id: str,
        role: str | None = None,
        cast_group: str | None = None,
    ) -> list[dict[str, Any]]:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("characters", "list", normalized_mode))
        service = self._service_for_mode(normalized_mode)
        result = await self._maybe_await(
            self._require_method(service, "list_characters", normalized_mode)(
                project_id,
                role=role,
                cast_group=cast_group,
            )
        )
        return self._normalize_result(normalized_mode, "character", result)

    @producer_call
    async def get_character(
        self,
        *,
        mode: WritingBackend | str | None = None,
        character_id: str,
    ) -> dict[str, Any] | None:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("characters", "detail", normalized_mode))
        service = self._service_for_mode(normalized_mode)
        result = await self._maybe_await(
            self._require_method(service, "get_character", normalized_mode)(
                character_id
            )
        )
        return self._normalize_result(normalized_mode, "character", result)

    @producer_call
    async def update_character(
        self,
        *,
        mode: WritingBackend | str | None = None,
        character_id: str,
        expected_version: int | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("characters", "update", normalized_mode))
        service = self._service_for_mode(normalized_mode)
        result = await self._maybe_await(
            self._require_method(service, "update_character", normalized_mode)(
                character_id,
                expected_version=expected_version,
                **kwargs,
            )
        )
        return self._normalize_result(normalized_mode, "character", result)

    @producer_call
    async def delete_character(
        self,
        *,
        mode: WritingBackend | str | None = None,
        character_id: str,
        expected_version: int | None = None,
    ) -> bool:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("characters", "delete", normalized_mode))
        service = self._service_for_mode(normalized_mode)
        return bool(
            await self._maybe_await(
                self._require_method(service, "delete_character", normalized_mode)(
                    character_id,
                    expected_version=expected_version,
                )
            )
        )

    @producer_call
    async def create_relationship(
        self,
        *,
        mode: WritingBackend | str | None = None,
        project_id: str,
        **kwargs: Any,
    ) -> dict[str, Any]:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(
            self._action_id("relationships", "create", normalized_mode)
        )
        service = self._service_for_mode(normalized_mode)
        result = await self._maybe_await(
            self._require_method(service, "create_relationship", normalized_mode)(
                project_id, **kwargs
            )
        )
        return self._normalize_result(normalized_mode, "relationship", result)

    @producer_call
    async def list_relationships(
        self,
        *,
        mode: WritingBackend | str | None = None,
        project_id: str,
    ) -> list[dict[str, Any]]:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("relationships", "list", normalized_mode))
        service = self._service_for_mode(normalized_mode)
        result = await self._maybe_await(
            self._require_method(service, "list_relationships", normalized_mode)(
                project_id
            )
        )
        return self._normalize_result(normalized_mode, "relationship", result)

    @producer_call
    async def delete_relationship(
        self,
        *,
        mode: WritingBackend | str | None = None,
        relationship_id: str,
        expected_version: int | None = None,
    ) -> bool:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(
            self._action_id("relationships", "delete", normalized_mode)
        )
        service = self._service_for_mode(normalized_mode)
        return bool(
            await self._maybe_await(
                self._require_method(service, "delete_relationship", normalized_mode)(
                    relationship_id,
                    expected_version=expected_version,
                )
            )
        )

    @producer_call
    async def create_world_info(
        self,
        *,
        mode: WritingBackend | str | None = None,
        project_id: str,
        kind: str,
        name: str,
        **kwargs: Any,
    ) -> dict[str, Any]:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("world_info", "create", normalized_mode))
        service = self._service_for_mode(normalized_mode)
        result = await self._maybe_await(
            self._require_method(service, "create_world_info", normalized_mode)(
                project_id,
                kind=kind,
                name=name,
                **kwargs,
            )
        )
        return self._normalize_result(normalized_mode, "world_info", result)

    @producer_call
    async def list_world_info(
        self,
        *,
        mode: WritingBackend | str | None = None,
        project_id: str,
        kind: str | None = None,
    ) -> list[dict[str, Any]]:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("world_info", "list", normalized_mode))
        service = self._service_for_mode(normalized_mode)
        result = await self._maybe_await(
            self._require_method(service, "list_world_info", normalized_mode)(
                project_id, kind=kind
            )
        )
        return self._normalize_result(normalized_mode, "world_info", result)

    @producer_call
    async def get_world_info(
        self,
        *,
        mode: WritingBackend | str | None = None,
        item_id: str,
    ) -> dict[str, Any] | None:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("world_info", "detail", normalized_mode))
        service = self._service_for_mode(normalized_mode)
        result = await self._maybe_await(
            self._require_method(service, "get_world_info", normalized_mode)(item_id)
        )
        return self._normalize_result(normalized_mode, "world_info", result)

    @producer_call
    async def update_world_info(
        self,
        *,
        mode: WritingBackend | str | None = None,
        item_id: str,
        expected_version: int | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("world_info", "update", normalized_mode))
        service = self._service_for_mode(normalized_mode)
        result = await self._maybe_await(
            self._require_method(service, "update_world_info", normalized_mode)(
                item_id,
                expected_version=expected_version,
                **kwargs,
            )
        )
        return self._normalize_result(normalized_mode, "world_info", result)

    @producer_call
    async def delete_world_info(
        self,
        *,
        mode: WritingBackend | str | None = None,
        item_id: str,
        expected_version: int | None = None,
    ) -> bool:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("world_info", "delete", normalized_mode))
        service = self._service_for_mode(normalized_mode)
        return bool(
            await self._maybe_await(
                self._require_method(service, "delete_world_info", normalized_mode)(
                    item_id,
                    expected_version=expected_version,
                )
            )
        )

    @producer_call
    async def create_plot_line(
        self,
        *,
        mode: WritingBackend | str | None = None,
        project_id: str,
        title: str,
        **kwargs: Any,
    ) -> dict[str, Any]:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("plot_lines", "create", normalized_mode))
        service = self._service_for_mode(normalized_mode)
        result = await self._maybe_await(
            self._require_method(service, "create_plot_line", normalized_mode)(
                project_id, title=title, **kwargs
            )
        )
        return self._normalize_result(normalized_mode, "plot_line", result)

    @producer_call
    async def list_plot_lines(
        self,
        *,
        mode: WritingBackend | str | None = None,
        project_id: str,
    ) -> list[dict[str, Any]]:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("plot_lines", "list", normalized_mode))
        service = self._service_for_mode(normalized_mode)
        result = await self._maybe_await(
            self._require_method(service, "list_plot_lines", normalized_mode)(
                project_id
            )
        )
        return self._normalize_result(normalized_mode, "plot_line", result)

    @producer_call
    async def update_plot_line(
        self,
        *,
        mode: WritingBackend | str | None = None,
        plot_line_id: str,
        expected_version: int | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("plot_lines", "update", normalized_mode))
        service = self._service_for_mode(normalized_mode)
        result = await self._maybe_await(
            self._require_method(service, "update_plot_line", normalized_mode)(
                plot_line_id,
                expected_version=expected_version,
                **kwargs,
            )
        )
        return self._normalize_result(normalized_mode, "plot_line", result)

    @producer_call
    async def delete_plot_line(
        self,
        *,
        mode: WritingBackend | str | None = None,
        plot_line_id: str,
        expected_version: int | None = None,
    ) -> bool:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("plot_lines", "delete", normalized_mode))
        service = self._service_for_mode(normalized_mode)
        return bool(
            await self._maybe_await(
                self._require_method(service, "delete_plot_line", normalized_mode)(
                    plot_line_id,
                    expected_version=expected_version,
                )
            )
        )

    @producer_call
    async def create_plot_event(
        self,
        *,
        mode: WritingBackend | str | None = None,
        plot_line_id: str,
        title: str,
        **kwargs: Any,
    ) -> dict[str, Any]:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("plot_events", "create", normalized_mode))
        service = self._service_for_mode(normalized_mode)
        result = await self._maybe_await(
            self._require_method(service, "create_plot_event", normalized_mode)(
                plot_line_id,
                title=title,
                **kwargs,
            )
        )
        return self._normalize_result(normalized_mode, "plot_event", result)

    @producer_call
    async def list_plot_events(
        self,
        *,
        mode: WritingBackend | str | None = None,
        plot_line_id: str,
    ) -> list[dict[str, Any]]:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("plot_events", "list", normalized_mode))
        service = self._service_for_mode(normalized_mode)
        result = await self._maybe_await(
            self._require_method(service, "list_plot_events", normalized_mode)(
                plot_line_id
            )
        )
        return self._normalize_result(normalized_mode, "plot_event", result)

    @producer_call
    async def update_plot_event(
        self,
        *,
        mode: WritingBackend | str | None = None,
        plot_event_id: str,
        expected_version: int | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("plot_events", "update", normalized_mode))
        service = self._service_for_mode(normalized_mode)
        result = await self._maybe_await(
            self._require_method(service, "update_plot_event", normalized_mode)(
                plot_event_id,
                expected_version=expected_version,
                **kwargs,
            )
        )
        return self._normalize_result(normalized_mode, "plot_event", result)

    @producer_call
    async def delete_plot_event(
        self,
        *,
        mode: WritingBackend | str | None = None,
        plot_event_id: str,
        expected_version: int | None = None,
    ) -> bool:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("plot_events", "delete", normalized_mode))
        service = self._service_for_mode(normalized_mode)
        return bool(
            await self._maybe_await(
                self._require_method(service, "delete_plot_event", normalized_mode)(
                    plot_event_id,
                    expected_version=expected_version,
                )
            )
        )

    @producer_call
    async def create_plot_hole(
        self,
        *,
        mode: WritingBackend | str | None = None,
        project_id: str,
        title: str,
        **kwargs: Any,
    ) -> dict[str, Any]:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("plot_holes", "create", normalized_mode))
        service = self._service_for_mode(normalized_mode)
        result = await self._maybe_await(
            self._require_method(service, "create_plot_hole", normalized_mode)(
                project_id, title=title, **kwargs
            )
        )
        return self._normalize_result(normalized_mode, "plot_hole", result)

    @producer_call
    async def list_plot_holes(
        self,
        *,
        mode: WritingBackend | str | None = None,
        project_id: str,
        status: str | None = None,
    ) -> list[dict[str, Any]]:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("plot_holes", "list", normalized_mode))
        service = self._service_for_mode(normalized_mode)
        result = await self._maybe_await(
            self._require_method(service, "list_plot_holes", normalized_mode)(
                project_id, status=status
            )
        )
        return self._normalize_result(normalized_mode, "plot_hole", result)

    @producer_call
    async def update_plot_hole(
        self,
        *,
        mode: WritingBackend | str | None = None,
        plot_hole_id: str,
        expected_version: int | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("plot_holes", "update", normalized_mode))
        service = self._service_for_mode(normalized_mode)
        result = await self._maybe_await(
            self._require_method(service, "update_plot_hole", normalized_mode)(
                plot_hole_id,
                expected_version=expected_version,
                **kwargs,
            )
        )
        return self._normalize_result(normalized_mode, "plot_hole", result)

    @producer_call
    async def delete_plot_hole(
        self,
        *,
        mode: WritingBackend | str | None = None,
        plot_hole_id: str,
        expected_version: int | None = None,
    ) -> bool:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("plot_holes", "delete", normalized_mode))
        service = self._service_for_mode(normalized_mode)
        return bool(
            await self._maybe_await(
                self._require_method(service, "delete_plot_hole", normalized_mode)(
                    plot_hole_id,
                    expected_version=expected_version,
                )
            )
        )

    @producer_call
    async def link_scene_character(
        self,
        *,
        mode: WritingBackend | str | None = None,
        scene_id: str,
        character_id: str,
        is_pov: bool = False,
    ) -> list[dict[str, Any]]:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(
            self._action_id("scene_characters", "create", normalized_mode)
        )
        service = self._service_for_mode(normalized_mode)
        result = await self._maybe_await(
            self._require_method(service, "link_scene_character", normalized_mode)(
                scene_id,
                character_id=character_id,
                is_pov=is_pov,
            )
        )
        return self._normalize_result(normalized_mode, "scene_character_link", result)

    @producer_call
    async def list_scene_characters(
        self,
        *,
        mode: WritingBackend | str | None = None,
        scene_id: str,
    ) -> list[dict[str, Any]]:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(
            self._action_id("scene_characters", "list", normalized_mode)
        )
        service = self._service_for_mode(normalized_mode)
        result = await self._maybe_await(
            self._require_method(service, "list_scene_characters", normalized_mode)(
                scene_id
            )
        )
        return self._normalize_result(normalized_mode, "scene_character_link", result)

    @producer_call
    async def unlink_scene_character(
        self,
        *,
        mode: WritingBackend | str | None = None,
        scene_id: str,
        character_id: str,
    ) -> bool:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(
            self._action_id("scene_characters", "delete", normalized_mode)
        )
        service = self._service_for_mode(normalized_mode)
        return bool(
            await self._maybe_await(
                self._require_method(
                    service, "unlink_scene_character", normalized_mode
                )(scene_id, character_id)
            )
        )

    @producer_call
    async def link_scene_world_info(
        self,
        *,
        mode: WritingBackend | str | None = None,
        scene_id: str,
        world_info_id: str,
    ) -> list[dict[str, Any]]:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(
            self._action_id("scene_world_info", "create", normalized_mode)
        )
        service = self._service_for_mode(normalized_mode)
        result = await self._maybe_await(
            self._require_method(service, "link_scene_world_info", normalized_mode)(
                scene_id,
                world_info_id=world_info_id,
            )
        )
        return self._normalize_result(normalized_mode, "scene_world_info_link", result)

    @producer_call
    async def list_scene_world_info(
        self,
        *,
        mode: WritingBackend | str | None = None,
        scene_id: str,
    ) -> list[dict[str, Any]]:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(
            self._action_id("scene_world_info", "list", normalized_mode)
        )
        service = self._service_for_mode(normalized_mode)
        result = await self._maybe_await(
            self._require_method(service, "list_scene_world_info", normalized_mode)(
                scene_id
            )
        )
        return self._normalize_result(normalized_mode, "scene_world_info_link", result)

    @producer_call
    async def unlink_scene_world_info(
        self,
        *,
        mode: WritingBackend | str | None = None,
        scene_id: str,
        world_info_id: str,
    ) -> bool:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(
            self._action_id("scene_world_info", "delete", normalized_mode)
        )
        service = self._service_for_mode(normalized_mode)
        return bool(
            await self._maybe_await(
                self._require_method(
                    service, "unlink_scene_world_info", normalized_mode
                )(scene_id, world_info_id)
            )
        )

    @producer_call
    async def create_citation(
        self,
        *,
        mode: WritingBackend | str | None = None,
        scene_id: str,
        source_type: str,
        **kwargs: Any,
    ) -> dict[str, Any]:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("citations", "create", normalized_mode))
        service = self._service_for_mode(normalized_mode)
        result = await self._maybe_await(
            self._require_method(service, "create_citation", normalized_mode)(
                scene_id,
                source_type=source_type,
                **kwargs,
            )
        )
        return self._normalize_result(normalized_mode, "citation", result)

    @producer_call
    async def list_citations(
        self,
        *,
        mode: WritingBackend | str | None = None,
        scene_id: str,
    ) -> list[dict[str, Any]]:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("citations", "list", normalized_mode))
        service = self._service_for_mode(normalized_mode)
        result = await self._maybe_await(
            self._require_method(service, "list_citations", normalized_mode)(scene_id)
        )
        return self._normalize_result(normalized_mode, "citation", result)

    @producer_call
    async def delete_citation(
        self,
        *,
        mode: WritingBackend | str | None = None,
        citation_id: str,
        expected_version: int | None = None,
    ) -> bool:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("citations", "delete", normalized_mode))
        service = self._service_for_mode(normalized_mode)
        return bool(
            await self._maybe_await(
                self._require_method(service, "delete_citation", normalized_mode)(
                    citation_id,
                    expected_version=expected_version,
                )
            )
        )

    @producer_call
    async def research_scene(
        self,
        *,
        mode: WritingBackend | str | None = None,
        scene_id: str,
        query: str,
        top_k: int = 5,
    ) -> dict[str, Any]:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("research", "launch", normalized_mode))
        service = self._service_for_mode(normalized_mode)
        result = await self._maybe_await(
            self._require_method(service, "research_scene", normalized_mode)(
                scene_id, query=query, top_k=top_k
            )
        )
        if isinstance(result, dict):
            payload = dict(result)
            payload["results"] = self._normalize_result(
                normalized_mode,
                "research_result",
                list(payload.get("results", [])),
            )
            return payload
        return result

    @producer_call
    async def analyze_scene(
        self,
        *,
        mode: WritingBackend | str | None = None,
        scene_id: str,
        analysis_types: list[str],
        provider: str | None = None,
        model: str | None = None,
    ) -> list[dict[str, Any]]:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("analysis", "launch", normalized_mode))
        service = self._service_for_mode(normalized_mode)
        result = await self._maybe_await(
            self._require_method(service, "analyze_scene", normalized_mode)(
                scene_id,
                analysis_types=analysis_types,
                provider=provider,
                model=model,
            )
        )
        return self._normalize_result(normalized_mode, "analysis", result)

    @producer_call
    async def analyze_chapter(
        self,
        *,
        mode: WritingBackend | str | None = None,
        chapter_id: str,
        analysis_types: list[str],
        provider: str | None = None,
        model: str | None = None,
    ) -> list[dict[str, Any]]:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("analysis", "launch", normalized_mode))
        service = self._service_for_mode(normalized_mode)
        result = await self._maybe_await(
            self._require_method(service, "analyze_chapter", normalized_mode)(
                chapter_id,
                analysis_types=analysis_types,
                provider=provider,
                model=model,
            )
        )
        return self._normalize_result(normalized_mode, "analysis", result)

    @producer_call
    async def analyze_project_plot_holes(
        self,
        *,
        mode: WritingBackend | str | None = None,
        project_id: str,
        analysis_types: list[str] | None = None,
        provider: str | None = None,
        model: str | None = None,
    ) -> list[dict[str, Any]]:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("analysis", "launch", normalized_mode))
        service = self._service_for_mode(normalized_mode)
        result = await self._maybe_await(
            self._require_method(
                service, "analyze_project_plot_holes", normalized_mode
            )(
                project_id,
                analysis_types=analysis_types,
                provider=provider,
                model=model,
            )
        )
        return self._normalize_result(normalized_mode, "analysis", result)

    @producer_call
    async def analyze_project_consistency(
        self,
        *,
        mode: WritingBackend | str | None = None,
        project_id: str,
        analysis_types: list[str] | None = None,
        provider: str | None = None,
        model: str | None = None,
    ) -> list[dict[str, Any]]:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("analysis", "launch", normalized_mode))
        service = self._service_for_mode(normalized_mode)
        result = await self._maybe_await(
            self._require_method(
                service, "analyze_project_consistency", normalized_mode
            )(
                project_id,
                analysis_types=analysis_types,
                provider=provider,
                model=model,
            )
        )
        return self._normalize_result(normalized_mode, "analysis", result)

    @producer_call
    async def list_analyses(
        self,
        *,
        mode: WritingBackend | str | None = None,
        project_id: str,
        scope_type: str | None = None,
        analysis_type: str | None = None,
        include_stale: bool = False,
    ) -> dict[str, Any]:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("analysis", "list", normalized_mode))
        service = self._service_for_mode(normalized_mode)
        result = await self._maybe_await(
            self._require_method(service, "list_analyses", normalized_mode)(
                project_id,
                scope_type=scope_type,
                analysis_type=analysis_type,
                include_stale=include_stale,
            )
        )
        if isinstance(result, dict):
            payload = dict(result)
            payload["analyses"] = self._normalize_result(
                normalized_mode,
                "analysis",
                list(payload.get("analyses", [])),
            )
            return payload
        return {
            "analyses": self._normalize_result(
                normalized_mode, "analysis", list(result or [])
            )
        }

    @producer_call
    async def create_version(
        self,
        *,
        mode: WritingBackend | str | None = None,
        entity_type: str,
        entity_id: str,
        label: str | None = None,
    ) -> dict[str, Any]:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("versions", "create", normalized_mode))
        result = await self._maybe_await(
            self._service_for_mode(normalized_mode).create_version(
                entity_type,
                entity_id,
                label=label,
            )
        )
        return self._normalize_result(normalized_mode, "version", result)

    @producer_call
    async def list_versions(
        self,
        *,
        mode: WritingBackend | str | None = None,
        entity_type: str,
        entity_id: str,
    ) -> list[dict[str, Any]]:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("versions", "list", normalized_mode))
        result = await self._maybe_await(
            self._service_for_mode(normalized_mode).list_versions(
                entity_type, entity_id
            )
        )
        return self._normalize_result(normalized_mode, "version", result)

    @producer_call
    async def get_version(
        self,
        *,
        mode: WritingBackend | str | None = None,
        entity_type: str,
        entity_id: str,
        version_number: int,
    ) -> dict[str, Any]:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("versions", "detail", normalized_mode))
        result = await self._maybe_await(
            self._service_for_mode(normalized_mode).get_version(
                entity_type,
                entity_id,
                version_number,
            )
        )
        return self._normalize_result(normalized_mode, "version", result)

    @producer_call
    async def restore_version(
        self,
        *,
        mode: WritingBackend | str | None = None,
        entity_type: str,
        entity_id: str,
        version_number: int,
        expected_version: int | None = None,
    ) -> dict[str, Any]:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("versions", "restore", normalized_mode))
        result = await self._maybe_await(
            self._service_for_mode(normalized_mode).restore_version(
                entity_type,
                entity_id,
                version_number,
                expected_version=expected_version,
            )
        )
        return self._normalize_result(normalized_mode, entity_type, result)

    @producer_call
    async def list_trash(
        self,
        *,
        mode: WritingBackend | str | None = None,
        entity_type: str | None = None,
    ) -> list[dict[str, Any]]:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("trash", "list", normalized_mode))
        result = await self._maybe_await(
            self._service_for_mode(normalized_mode).list_trash(entity_type=entity_type)
        )
        if entity_type is None:
            return result
        return self._normalize_result(normalized_mode, entity_type, result)

    @producer_call
    async def restore_trash(
        self,
        *,
        mode: WritingBackend | str | None = None,
        entity_type: str,
        entity_id: str,
        expected_version: int | None = None,
    ) -> dict[str, Any]:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("trash", "restore", normalized_mode))
        result = await self._maybe_await(
            self._service_for_mode(normalized_mode).restore_trash(
                entity_type,
                entity_id,
                expected_version=expected_version,
            )
        )
        return self._normalize_result(normalized_mode, entity_type, result)

    @producer_call
    async def reorder_entities(
        self,
        *,
        mode: WritingBackend | str | None = None,
        project_id: str,
        entity_type: str,
        items: list[dict[str, Any]],
    ) -> bool:
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(self._action_id("outline", "reorder", normalized_mode))
        return bool(
            await self._maybe_await(
                self._service_for_mode(normalized_mode).reorder_entities(
                    project_id,
                    entity_type,
                    items,
                )
            )
        )

    def _local_helper_service(self) -> Any:
        if self.local_service is None:
            raise RuntimeError("Local writing service is unavailable")
        return _ThreadOffloadedBackend(
            self.local_service,
            lifetime=self._producer_lifetime,
            pending=self._pending_backend_work,
        )

    @producer_call
    async def create_helper_job(
        self,
        *,
        source: str,
        project_id: str,
        kind: str,
        title: str,
        prompt: str,
        origin_scene_id: str | None = None,
        origin_scene_title: str | None = None,
        options: Mapping[str, Any] | None = None,
        context_snapshot: Mapping[str, Any] | None = None,
        provider_label: str | None = None,
        status: str = "queued",
        job_id: str | None = None,
    ) -> dict[str, Any]:
        return await self._maybe_await(
            self._local_helper_service().create_helper_job(
                source=source,
                project_id=project_id,
                kind=kind,
                title=title,
                prompt=prompt,
                origin_scene_id=origin_scene_id,
                origin_scene_title=origin_scene_title,
                options=options,
                context_snapshot=context_snapshot,
                provider_label=provider_label,
                status=status,
                job_id=job_id,
            )
        )

    @producer_call
    async def get_helper_job(self, job_id: str) -> dict[str, Any] | None:
        return await self._maybe_await(
            self._local_helper_service().get_helper_job(job_id)
        )

    @producer_call
    async def list_helper_jobs(
        self,
        *,
        source: str,
        project_id: str,
        include_discarded: bool = False,
    ) -> list[dict[str, Any]]:
        return await self._maybe_await(
            self._local_helper_service().list_helper_jobs(
                source=source,
                project_id=project_id,
                include_discarded=include_discarded,
            )
        )

    @producer_call
    async def update_helper_job(
        self, job_id: str, **fields: Any
    ) -> dict[str, Any] | None:
        return await self._maybe_await(
            self._local_helper_service().update_helper_job(job_id, **fields)
        )

    @producer_call
    async def delete_helper_job(self, job_id: str) -> bool:
        return bool(
            await self._maybe_await(
                self._local_helper_service().delete_helper_job(job_id)
            )
        )

    @producer_call
    async def recover_interrupted_helper_jobs(
        self,
        *,
        reason: str = "Interrupted when app closed — click Retry to run again",
    ) -> int:
        return int(
            await self._maybe_await(
                self._local_helper_service().recover_interrupted_helper_jobs(
                    reason=reason
                )
            )
        )

    @producer_call
    async def prune_discarded_helper_jobs(
        self, *, older_than_days: int = 30
    ) -> int:
        return int(
            await self._maybe_await(
                self._local_helper_service().prune_discarded_helper_jobs(
                    older_than_days=older_than_days
                )
            )
        )

    @producer_call
    async def purge_helper_jobs_for_project(
        self, *, source: str, project_id: str
    ) -> int:
        return int(
            await self._maybe_await(
                self._local_helper_service().purge_helper_jobs_for_project(
                    source=source,
                    project_id=project_id,
                )
            )
        )
