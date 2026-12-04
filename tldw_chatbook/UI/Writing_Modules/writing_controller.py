"""Controller for Writing Suite UI source routing and coalescing autosave."""

from __future__ import annotations

import asyncio
import inspect
from typing import Any, Callable, Mapping

_ALLOWED_UPDATE_FIELDS: dict[str, frozenset[str]] = {
    "project": frozenset(
        {
            "title",
            "subtitle",
            "author",
            "genre",
            "status",
            "synopsis",
            "target_word_count",
        }
    ),
    "manuscript": frozenset({"title", "synopsis", "status", "sort_order"}),
    "chapter": frozenset(
        {"title", "synopsis", "status", "sort_order", "manuscript_id"}
    ),
    "scene": frozenset(
        {
            "title",
            "synopsis",
            "status",
            "sort_order",
            "content_markdown",
            "chapter_id",
            "manuscript_id",
        }
    ),
}

_GET_DISPATCH: dict[str, tuple[str, str]] = {
    "project": ("get_project", "project_id"),
    "manuscript": ("get_manuscript", "manuscript_id"),
    "chapter": ("get_chapter", "chapter_id"),
    "scene": ("get_scene", "scene_id"),
}

_UPDATE_DISPATCH: dict[str, tuple[str, str]] = {
    "project": ("update_project", "project_id"),
    "manuscript": ("update_manuscript", "manuscript_id"),
    "chapter": ("update_chapter", "chapter_id"),
    "scene": ("update_scene", "scene_id"),
}

_DELETE_DISPATCH: dict[str, tuple[str, str]] = {
    "project": ("delete_project", "project_id"),
    "manuscript": ("delete_manuscript", "manuscript_id"),
    "chapter": ("delete_chapter", "chapter_id"),
    "scene": ("delete_scene", "scene_id"),
}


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


def _node_field(node: Any, key: str, default: Any = None) -> Any:
    if isinstance(node, Mapping):
        return node.get(key, default)
    return getattr(node, key, default)


class WritingController:
    """Thin async controller over the source-aware writing scope service."""

    def __init__(self, scope_service: Any):
        self.scope_service = scope_service
        self.current_projects: list[dict[str, Any]] = []
        self.current_structure: dict[str, Any] | None = None
        self.selected_node: dict[str, Any] | None = None

    async def _call(self, method: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Invoke a backend method without ever blocking the event loop.

        TASK-21125: asynchronous backends are awaited directly; synchronous
        doubles are dispatched to a worker thread.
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

    @staticmethod
    def _validate_update_fields(
        entity_kind: str, fields: Mapping[str, Any]
    ) -> dict[str, Any]:
        allowed = _ALLOWED_UPDATE_FIELDS.get(entity_kind)
        if allowed is None:
            raise ValueError(f"Unsupported writing entity kind: {entity_kind}")
        validated: dict[str, Any] = {}
        for key, value in fields.items():
            if key not in allowed:
                raise ValueError(f"Unsupported field for {entity_kind}: {key}")
            validated[key] = value
        return validated

    async def load_projects(self, source: str) -> list[dict[str, Any]]:
        service = self._require_scope_service()
        projects = await self._call(service.list_projects, mode=source)
        self.current_projects = list(projects or [])
        return self.current_projects

    async def load_project_structure(
        self, source: str, project_id: str
    ) -> dict[str, Any]:
        service = self._require_scope_service()
        structure = await self._call(
            service.get_structure, mode=source, project_id=project_id
        )
        self.current_structure = dict(structure or {})
        return self.current_structure

    async def load_entity_detail(
        self,
        source: str,
        entity_kind: str,
        entity_id: str,
    ) -> dict[str, Any] | None:
        service = self._require_scope_service()
        dispatch = _GET_DISPATCH.get(entity_kind)
        if dispatch is None:
            raise ValueError(f"Unsupported writing entity kind: {entity_kind}")
        method_name, id_kwarg = dispatch
        method = getattr(service, method_name)
        return await self._call(method, mode=source, **{id_kwarg: entity_id})

    async def save_scene(
        self,
        source: str,
        scene_id: str,
        content_markdown: str,
        *,
        expected_version: int | None = None,
    ) -> dict[str, Any]:
        service = self._require_scope_service()
        return await self._call(
            service.update_scene,
            mode=source,
            scene_id=scene_id,
            expected_version=expected_version,
            content_markdown=content_markdown,
        )

    async def save_metadata(
        self,
        source: str,
        entity_kind: str,
        entity_id: str,
        fields: Mapping[str, Any],
        *,
        expected_version: int | None = None,
    ) -> dict[str, Any]:
        service = self._require_scope_service()
        validated = self._validate_update_fields(entity_kind, fields)
        method_name, id_kwarg = _UPDATE_DISPATCH[entity_kind]
        method = getattr(service, method_name)
        return await self._call(
            method,
            mode=source,
            expected_version=expected_version,
            **{id_kwarg: entity_id},
            **validated,
        )

    async def create_project(
        self,
        source: str,
        payload: Mapping[str, Any] | None = None,
        *,
        title: str | None = None,
        **fields: Any,
    ) -> dict[str, Any]:
        service = self._require_scope_service()
        merged: dict[str, Any] = dict(payload) if payload is not None else {}
        merged.update(fields)
        resolved_title = title if title is not None else merged.pop("title", None)
        if not resolved_title:
            raise ValueError("Project title is required.")
        merged.pop("title", None)
        return await self._call(
            service.create_project,
            mode=source,
            title=str(resolved_title),
            **merged,
        )

    async def create_child(
        self,
        source: str,
        parent_context: Mapping[str, Any],
        payload: Mapping[str, Any],
    ) -> dict[str, Any]:
        service = self._require_scope_service()
        parent_kind = parent_context.get("kind")
        data = dict(payload)
        if parent_kind == "project":
            return await self._call(
                service.create_manuscript,
                mode=source,
                project_id=parent_context["id"],
                **data,
            )
        if parent_kind == "manuscript" and parent_context.get("child_kind") == "scene":
            if "body_markdown" in data and "content_markdown" not in data:
                data["content_markdown"] = data.pop("body_markdown")
            return await self._call(
                service.create_scene,
                mode=source,
                chapter_id=None,
                manuscript_id=parent_context["id"],
                **data,
            )
        if parent_kind in {"manuscript", "unassigned_chapters"}:
            return await self._call(
                service.create_chapter,
                mode=source,
                project_id=parent_context["project_id"],
                manuscript_id=(
                    parent_context.get("id") if parent_kind == "manuscript" else None
                ),
                **data,
            )
        if parent_kind == "chapter":
            if "body_markdown" in data and "content_markdown" not in data:
                data["content_markdown"] = data.pop("body_markdown")
            return await self._call(
                service.create_scene,
                mode=source,
                chapter_id=parent_context["id"],
                **data,
            )
        raise ValueError(f"Unsupported writing parent kind: {parent_kind}")

    async def delete_entity(
        self,
        source: str,
        entity_kind: str,
        entity_id: str,
        *,
        expected_version: int | None = None,
    ) -> bool:
        service = self._require_scope_service()
        dispatch = _DELETE_DISPATCH.get(entity_kind)
        if dispatch is None:
            raise ValueError(f"Unsupported writing entity kind: {entity_kind}")
        method_name, id_kwarg = dispatch
        method = getattr(service, method_name)
        return bool(
            await self._call(
                method,
                mode=source,
                expected_version=expected_version,
                **{id_kwarg: entity_id},
            )
        )

    async def reorder_items(
        self,
        source: str,
        project_id: str,
        entity_type: str,
        items: list[dict[str, Any]],
    ) -> bool:
        service = self._require_scope_service()
        return bool(
            await self._call(
                service.reorder_entities,
                mode=source,
                project_id=project_id,
                entity_type=entity_type,
                items=[dict(item) for item in items],
            )
        )

    async def create_version(
        self,
        source: str,
        entity_kind: str,
        entity_id: str,
        *,
        label: str | None = None,
    ) -> dict[str, Any]:
        service = self._require_scope_service()
        return await self._call(
            service.create_version,
            mode=source,
            entity_type=entity_kind,
            entity_id=entity_id,
            label=label,
        )

    async def list_versions(
        self,
        source: str,
        entity_kind: str,
        entity_id: str,
    ) -> list[dict[str, Any]]:
        service = self._require_scope_service()
        versions = await self._call(
            service.list_versions,
            mode=source,
            entity_type=entity_kind,
            entity_id=entity_id,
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
    ) -> dict[str, Any]:
        service = self._require_scope_service()
        return await self._call(
            service.restore_version,
            mode=source,
            entity_type=entity_kind,
            entity_id=entity_id,
            version_number=version_number,
            expected_version=expected_version,
        )

    async def list_trash(
        self,
        source: str,
        entity_type: str | None = None,
    ) -> list[dict[str, Any]]:
        service = self._require_scope_service()
        entries = await self._call(
            service.list_trash,
            mode=source,
            entity_type=entity_type,
        )
        return list(entries or [])

    async def restore_deleted(
        self,
        source: str,
        entity_kind: str,
        entity_id: str,
        *,
        expected_version: int | None = None,
    ) -> dict[str, Any]:
        service = self._require_scope_service()
        restored = await self._call(
            service.restore_trash,
            mode=source,
            entity_type=entity_kind,
            entity_id=entity_id,
            expected_version=expected_version,
        )
        if isinstance(restored, Mapping) and "deleted" in restored:
            normalized = dict(restored)
            normalized["deleted"] = bool(normalized["deleted"])
            return normalized
        return restored

    def get_capability(
        self,
        source: str,
        *,
        action: str,
        entity_kind: str,
        parent_kind: str | None = None,
        **metadata: Any,
    ) -> Any:
        service = self._require_scope_service()
        return service.get_capability(
            mode=source,
            action=action,
            entity_kind=entity_kind,
            parent_kind=parent_kind,
            **metadata,
        )

    @staticmethod
    def filter_structure_nodes(
        structure: Mapping[str, Any] | None, query: str
    ) -> list[dict[str, Any]]:
        """Flatten structure nodes and filter case-insensitively by title or synopsis."""
        if not structure:
            return []
        needle = str(query or "").strip().lower()
        source = str(structure.get("source") or "local")
        project_id = structure.get("project_id")
        results: list[dict[str, Any]] = []

        def _maybe_append(
            kind: str,
            node: Any,
            *,
            parent_id: str | None,
            breadcrumb_parts: list[str],
        ) -> None:
            node_id = _node_field(node, "id")
            if not node_id:
                return
            title = str(_node_field(node, "title") or "")
            synopsis = str(_node_field(node, "synopsis") or "")
            haystack = f"{title} {synopsis}".lower()
            if needle and needle not in haystack:
                return
            results.append(
                {
                    "kind": kind,
                    "id": str(node_id),
                    "title": title,
                    "synopsis": synopsis or None,
                    "project_id": _node_field(node, "project_id", project_id),
                    "parent_id": parent_id,
                    "source": str(_node_field(node, "source") or source),
                    "breadcrumb": " / ".join(part for part in breadcrumb_parts if part),
                }
            )

        project = structure.get("project")
        project_title = str(_node_field(project, "title") or "") if project else ""
        if project is not None:
            _maybe_append(
                "project",
                project,
                parent_id=None,
                breadcrumb_parts=[project_title],
            )

        for ms_entry in structure.get("manuscripts") or []:
            ms = (
                ms_entry.get("manuscript", ms_entry)
                if isinstance(ms_entry, Mapping)
                else ms_entry
            )
            ms_id = _node_field(ms, "id")
            ms_title = str(_node_field(ms, "title") or "")
            ms_crumb = [p for p in (project_title, ms_title) if p]
            _maybe_append(
                "manuscript",
                ms,
                parent_id=str(project_id) if project_id is not None else None,
                breadcrumb_parts=ms_crumb,
            )

            chapters = (
                ms_entry.get("chapters")
                if isinstance(ms_entry, Mapping) and "chapters" in ms_entry
                else _node_field(ms, "chapters", [])
            )
            for ch_entry in chapters or []:
                ch = (
                    ch_entry.get("chapter", ch_entry)
                    if isinstance(ch_entry, Mapping)
                    else ch_entry
                )
                ch_id = _node_field(ch, "id")
                ch_title = str(_node_field(ch, "title") or "")
                ch_crumb = [*ms_crumb, ch_title]
                _maybe_append(
                    "chapter",
                    ch,
                    parent_id=str(ms_id) if ms_id is not None else None,
                    breadcrumb_parts=ch_crumb,
                )
                scenes = (
                    ch_entry.get("scenes")
                    if isinstance(ch_entry, Mapping) and "scenes" in ch_entry
                    else _node_field(ch, "scenes", [])
                )
                for scene in scenes or []:
                    sc_title = str(_node_field(scene, "title") or "")
                    _maybe_append(
                        "scene",
                        scene,
                        parent_id=str(ch_id) if ch_id is not None else None,
                        breadcrumb_parts=[*ch_crumb, sc_title],
                    )

            direct_scenes = (
                ms_entry.get("scenes")
                if isinstance(ms_entry, Mapping) and "scenes" in ms_entry
                else (
                    ms_entry.get("direct_scenes")
                    if isinstance(ms_entry, Mapping) and "direct_scenes" in ms_entry
                    else _node_field(ms, "scenes", [])
                )
            )
            for scene in direct_scenes or []:
                sc_title = str(_node_field(scene, "title") or "")
                _maybe_append(
                    "scene",
                    scene,
                    parent_id=str(ms_id) if ms_id is not None else None,
                    breadcrumb_parts=[*ms_crumb, sc_title],
                )

        for ch_entry in structure.get("unassigned_chapters") or []:
            ch = (
                ch_entry.get("chapter", ch_entry)
                if isinstance(ch_entry, Mapping)
                else ch_entry
            )
            ch_id = _node_field(ch, "id")
            ch_title = str(_node_field(ch, "title") or "")
            ch_crumb = [p for p in (project_title, ch_title) if p]
            _maybe_append(
                "chapter",
                ch,
                parent_id=str(project_id) if project_id is not None else None,
                breadcrumb_parts=ch_crumb,
            )
            scenes = (
                ch_entry.get("scenes")
                if isinstance(ch_entry, Mapping) and "scenes" in ch_entry
                else _node_field(ch, "scenes", [])
            )
            for scene in scenes or []:
                sc_title = str(_node_field(scene, "title") or "")
                _maybe_append(
                    "scene",
                    scene,
                    parent_id=str(ch_id) if ch_id is not None else None,
                    breadcrumb_parts=[*ch_crumb, sc_title],
                )

        return results

    # --- Thin backward-compatible shims for legacy WritingWindow (retired in Task 7) ---

    async def select_node(self, node_data: Mapping[str, Any]) -> dict[str, Any]:
        self.selected_node = dict(node_data)
        return self.selected_node

    async def autosave_current(
        self,
        source: str,
        entity_kind: str,
        entity_id: str,
        payload: Mapping[str, Any],
        expected_version: int | None,
    ) -> dict[str, Any]:
        data = dict(payload)
        if entity_kind == "scene" and (
            "content_markdown" in data or "body_markdown" in data
        ):
            content = data.get("content_markdown", data.get("body_markdown"))
            return await self.save_scene(
                source,
                entity_id,
                str(content or ""),
                expected_version=expected_version,
            )
        data.pop("body_markdown", None)
        return await self.save_metadata(
            source,
            entity_kind,
            entity_id,
            data,
            expected_version=expected_version,
        )

    async def save_current(
        self,
        source: str,
        entity_kind: str,
        entity_id: str,
        payload: Mapping[str, Any],
        expected_version: int | None,
    ) -> dict[str, Any]:
        data = dict(payload)
        if entity_kind == "scene" and "body_markdown" in data:
            body = data.pop("body_markdown")
            data.setdefault("content_markdown", str(body or ""))
        else:
            data.pop("body_markdown", None)
        return await self.save_metadata(
            source,
            entity_kind,
            entity_id,
            data,
            expected_version=expected_version,
        )

    async def delete_current(
        self,
        source: str,
        entity_kind: str,
        entity_id: str,
        expected_version: int | None,
    ) -> bool:
        return await self.delete_entity(
            source,
            entity_kind,
            entity_id,
            expected_version=expected_version,
        )


class SingleFlightSceneSaver:
    """Coalesce overlapping scene saves so optimistic versions never collide."""

    def __init__(self, controller: WritingController) -> None:
        self._controller = controller
        self._in_flight_task: asyncio.Task[dict[str, Any] | None] | None = None
        self._active_scene_id: str | None = None
        self._resave_needed: bool = False
        self._tracked_version: int | None = None
        self._content_provider: Callable[[], str] | None = None

    def mark_dirty(self, scene_id: str) -> None:
        """Schedule one trailing re-save if a save is currently running for ``scene_id``."""
        if (
            self._in_flight_task is not None
            and not self._in_flight_task.done()
            and self._active_scene_id == scene_id
        ):
            self._resave_needed = True

    async def flush(
        self,
        source: str,
        scene_id: str,
        content_provider: Callable[[], str],
        *,
        expected_version: int | None = None,
    ) -> dict[str, Any] | None:
        """Save the latest scene content, coalescing edits arriving mid-flight."""
        while (
            self._in_flight_task is not None
            and not self._in_flight_task.done()
            and self._active_scene_id != scene_id
        ):
            try:
                await asyncio.shield(self._in_flight_task)
            except Exception:
                pass

        if (
            self._in_flight_task is not None
            and not self._in_flight_task.done()
            and self._active_scene_id == scene_id
        ):
            self._content_provider = content_provider
            self._resave_needed = True
            return await asyncio.shield(self._in_flight_task)

        self._active_scene_id = scene_id
        self._resave_needed = False
        self._tracked_version = expected_version
        self._content_provider = content_provider
        task = asyncio.create_task(self._run_loop(source, scene_id))
        task.add_done_callback(self._consume_unretrieved_exception)
        self._in_flight_task = task
        return await asyncio.shield(task)

    @staticmethod
    def _consume_unretrieved_exception(
        task: asyncio.Task[dict[str, Any] | None],
    ) -> None:
        if not task.cancelled():
            task.exception()

    async def _run_loop(self, source: str, scene_id: str) -> dict[str, Any] | None:
        last_saved: dict[str, Any] | None = None
        current_version = self._tracked_version
        try:
            while True:
                provider = self._content_provider
                if provider is None:
                    break
                snapshot = provider()
                self._resave_needed = False
                saved = await self._controller.save_scene(
                    source,
                    scene_id,
                    snapshot,
                    expected_version=current_version,
                )
                last_saved = saved
                if isinstance(saved, Mapping) and "version" in saved:
                    current_version = saved["version"]
                    self._tracked_version = current_version
                if not self._resave_needed:
                    break
            return last_saved
        finally:
            self._in_flight_task = None
            self._active_scene_id = None
            self._resave_needed = False
            self._content_provider = None
