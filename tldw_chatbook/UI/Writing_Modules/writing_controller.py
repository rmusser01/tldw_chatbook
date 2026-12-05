"""Controller for Writing Suite UI source routing."""

from __future__ import annotations

import asyncio
import inspect
from typing import Any, Callable, Mapping


def _is_async_callable(candidate: Any) -> bool:
    """True when calling ``candidate`` returns an awaitable by contract.

    Kept local rather than imported from ``Writing_Interop`` so the UI module
    does not pull the interop package (and its server client) into its import
    graph for a three-line predicate.
    """
    if inspect.iscoroutinefunction(candidate):
        return True
    call = getattr(candidate, "__call__", None)
    return call is not None and inspect.iscoroutinefunction(call)


class WritingController:
    """Thin async controller over the source-aware writing scope service."""

    def __init__(self, scope_service: Any):
        self.scope_service = scope_service
        self.current_projects: list[Any] = []
        self.current_structure: Mapping[str, Any] | None = None
        self.selected_node: Mapping[str, Any] | None = None

    async def _call(self, method: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Invoke a backend method without ever blocking the event loop.

        TASK-21125: the old ``_maybe_await(service.method(...))`` form evaluated
        the call *before* the await, so a synchronous backend (the local
        SQLite writing service) ran open/query/commit on the Textual loop --
        every outline click and every autosave. Asynchronous backends are
        awaited directly; synchronous ones are dispatched to a worker thread.
        """
        if _is_async_callable(method):
            return await method(*args, **kwargs)
        result = await asyncio.to_thread(method, *args, **kwargs)
        if inspect.isawaitable(result):
            return await result
        return result

    def _require_scope_service(self) -> Any:
        if self.scope_service is None:
            raise ValueError("Writing scope service is unavailable.")
        return self.scope_service

    async def load_projects(self, source: str) -> list[Any]:
        service = self._require_scope_service()
        projects = await self._call(service.list_projects, mode=source)
        self.current_projects = list(projects or [])
        return self.current_projects

    async def load_project_structure(
        self, source: str, project_id: str
    ) -> Mapping[str, Any]:
        service = self._require_scope_service()
        structure = await self._call(
            service.get_structure, project_id=project_id, mode=source
        )
        project = await self._call(
            service.get_project, mode=source, project_id=project_id
        )
        if project is None:
            raise ValueError("This writing project is unavailable.")
        self.current_structure = {**dict(structure or {}), "project": project}
        return self.current_structure

    async def select_node(self, node_data: Mapping[str, Any]) -> Mapping[str, Any]:
        self.selected_node = dict(node_data)
        return self.selected_node

    async def load_entity_detail(
        self,
        source: str,
        entity_kind: str,
        entity_id: str,
    ) -> Any:
        service = self._require_scope_service()
        method_name = {
            "project": "get_project",
            "manuscript": "get_manuscript",
            "chapter": "get_chapter",
            "scene": "get_scene",
        }.get(entity_kind)
        if method_name is None:
            raise ValueError(f"Unsupported writing entity kind: {entity_kind}")
        method = getattr(service, method_name)
        return await self._call(method, mode=source, **{f"{entity_kind}_id": entity_id})

    async def autosave_current(
        self,
        source: str,
        entity_kind: str,
        entity_id: str,
        payload: Mapping[str, Any],
        expected_version: int | None,
    ) -> Any:
        data = dict(payload)
        if entity_kind == "scene" and "body_markdown" in data:
            data["content_markdown"] = str(data.pop("body_markdown") or "")
        else:
            data.pop("body_markdown", None)
        return await self.save_current(
            source,
            entity_kind,
            entity_id,
            data,
            expected_version,
        )

    async def create_project(self, source: str, payload: Mapping[str, Any]) -> Any:
        service = self._require_scope_service()
        return await self._call(service.create_project, mode=source, **dict(payload))

    async def create_child(
        self,
        source: str,
        parent_context: Mapping[str, Any],
        payload: Mapping[str, Any],
    ) -> Any:
        service = self._require_scope_service()
        parent_kind = parent_context.get("kind")
        if parent_kind == "project":
            return await self._call(
                service.create_manuscript,
                project_id=parent_context["id"],
                mode=source,
                **dict(payload),
            )
        if parent_kind in {"manuscript", "unassigned_chapters"}:
            return await self._call(
                service.create_chapter,
                project_id=parent_context["project_id"],
                mode=source,
                manuscript_id=parent_context.get("id")
                if parent_kind == "manuscript"
                else None,
                **dict(payload),
            )
        if parent_kind == "chapter":
            fields = dict(payload)
            if "body_markdown" in fields:
                fields["content_markdown"] = fields.pop("body_markdown")
            return await self._call(
                service.create_scene,
                mode=source,
                chapter_id=parent_context["id"],
                **fields,
            )
        raise ValueError(f"Unsupported writing parent kind: {parent_kind}")

    async def save_current(
        self,
        source: str,
        entity_kind: str,
        entity_id: str,
        payload: Mapping[str, Any],
        expected_version: int | None,
    ) -> Any:
        service = self._require_scope_service()
        method_name = {
            "project": "update_project",
            "manuscript": "update_manuscript",
            "chapter": "update_chapter",
            "scene": "update_scene",
        }.get(entity_kind)
        if method_name is None:
            raise ValueError(f"Unsupported writing entity kind: {entity_kind}")
        method = getattr(service, method_name)
        return await self._call(
            method,
            mode=source,
            expected_version=expected_version,
            **{f"{entity_kind}_id": entity_id},
            **dict(payload),
        )

    async def delete_current(
        self,
        source: str,
        entity_kind: str,
        entity_id: str,
        expected_version: int | None,
    ) -> Any:
        service = self._require_scope_service()
        method_name = {
            "project": "delete_project",
            "manuscript": "delete_manuscript",
            "chapter": "delete_chapter",
            "scene": "delete_scene",
        }.get(entity_kind)
        if method_name is None:
            raise ValueError(f"Unsupported writing entity kind: {entity_kind}")
        method = getattr(service, method_name)
        return await self._call(
            method,
            mode=source,
            expected_version=expected_version,
            **{f"{entity_kind}_id": entity_id},
        )

    async def assign_chapter(
        self,
        source: str,
        chapter_id: str,
        *,
        manuscript_id: str | None,
        expected_version: int | None,
        sort_order: float | None = None,
    ) -> Any:
        service = self._require_scope_service()
        return await self._call(
            service.update_chapter,
            chapter_id=chapter_id,
            manuscript_id=manuscript_id,
            mode=source,
            expected_version=expected_version,
            **({"sort_order": sort_order} if sort_order is not None else {}),
        )

    async def reorder_items(
        self,
        source: str,
        project_id: str,
        entity_type: str,
        items: list[Mapping[str, Any]],
    ) -> Any:
        service = self._require_scope_service()
        return await self._call(
            service.reorder_entities,
            project_id=project_id,
            entity_type=entity_type,
            items=list(items),
            mode=source,
        )

    async def move_scene(
        self,
        source: str,
        scene_id: str,
        *,
        manuscript_id: str | None,
        chapter_id: str | None,
        expected_version: int | None,
        sort_order: float | None = None,
    ) -> Any:
        service = self._require_scope_service()
        capability = self.get_capability(source, action="reparent", entity_kind="scene")
        if not capability.supported:
            raise NotImplementedError(capability.reason)
        return await self._call(
            service.update_scene,
            scene_id=scene_id,
            mode=source,
            manuscript_id=manuscript_id,
            chapter_id=chapter_id,
            expected_version=expected_version,
            **({"sort_order": sort_order} if sort_order is not None else {}),
        )

    def get_capability(self, source: str, **kwargs: Any) -> Any:
        service = self._require_scope_service()
        return service.get_capability(mode=source, **kwargs)

    async def create_version(
        self,
        source: str,
        entity_kind: str,
        entity_id: str,
        *,
        label: str | None = None,
    ) -> Any:
        service = self._require_scope_service()
        return await self._call(
            service.create_version,
            entity_type=entity_kind,
            entity_id=entity_id,
            mode=source,
            label=label,
        )

    async def list_versions(
        self,
        source: str,
        entity_kind: str,
        entity_id: str,
    ) -> list[Any]:
        service = self._require_scope_service()
        versions = await self._call(
            service.list_versions,
            entity_type=entity_kind,
            entity_id=entity_id,
            mode=source,
        )
        return list(versions or [])

    async def restore_version(
        self,
        source: str,
        entity_kind: str,
        entity_id: str,
        version_number: int,
        *,
        expected_version: int | None = None,
    ) -> Any:
        service = self._require_scope_service()
        return await self._call(
            service.restore_version,
            entity_id=entity_id,
            version_number=version_number,
            mode=source,
            entity_type=entity_kind,
            expected_version=expected_version,
        )

    async def list_trash(
        self,
        source: str,
        project_id: str | None,
    ) -> list[Any]:
        service = self._require_scope_service()
        entries = await self._call(service.list_trash, mode=source)
        result = []
        for entry in entries or []:
            if not isinstance(entry, Mapping):
                if (
                    project_id is None
                    or getattr(entry, "project_id", None) == project_id
                ):
                    result.append(entry)
                continue
            kind = str(entry.get("record_type") or "").removeprefix("writing_") or entry.get("entity_type")
            entity_id = entry.get("entity_id") or entry.get("id")
            parent = entity_id if kind == "project" else entry.get("project_id")
            if project_id is None or parent == project_id:
                result.append(
                    {
                        **entry,
                        "entity_kind": kind,
                        "entity_id": entity_id,
                        "project_id": parent,
                    }
                )
        return result

    async def restore_deleted(
        self,
        source: str,
        entity_kind: str,
        entity_id: str,
        *,
        expected_version: int | None = None,
    ) -> Any:
        service = self._require_scope_service()
        return await self._call(
            service.restore_trash,
            mode=source,
            entity_type=entity_kind,
            entity_id=entity_id,
            expected_version=expected_version,
        )
