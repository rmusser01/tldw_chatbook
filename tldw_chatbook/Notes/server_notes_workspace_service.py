"""
Service helpers for server-backed notes and workspace resources.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, Mapping, Optional, Protocol, Sequence

from ..runtime_policy.bootstrap import build_runtime_api_client_provider_from_config

if TYPE_CHECKING:
    from ..tldw_api import (
        NoteCreateRequest,
        NoteUpdateRequest,
        WorkspaceArtifactCreateRequest,
        WorkspaceArtifactUpdateRequest,
        WorkspaceCreateRequest,
        WorkspaceNoteCreateRequest,
        WorkspaceNoteUpdateRequest,
        WorkspaceSourceCreateRequest,
        WorkspaceSourceUpdateRequest,
        WorkspaceUpdateRequest,
    )

_UNSET = object()


class ServerNotesWorkspaceClient(Protocol):
    """Client methods ServerNotesWorkspaceService calls (TASK-36953.1)."""

    async def create_note_link(self, *args: Any, **kwargs: Any) -> Any: ...
    async def create_server_note(self, *args: Any, **kwargs: Any) -> Any: ...
    async def create_workspace(self, *args: Any, **kwargs: Any) -> Any: ...
    async def create_workspace_artifact(self, *args: Any, **kwargs: Any) -> Any: ...
    async def create_workspace_note(self, *args: Any, **kwargs: Any) -> Any: ...
    async def create_workspace_source(self, *args: Any, **kwargs: Any) -> Any: ...
    async def delete_note_link(self, *args: Any, **kwargs: Any) -> Any: ...
    async def delete_server_note(self, *args: Any, **kwargs: Any) -> Any: ...
    async def delete_workspace(self, *args: Any, **kwargs: Any) -> Any: ...
    async def delete_workspace_artifact(self, *args: Any, **kwargs: Any) -> Any: ...
    async def delete_workspace_note(self, *args: Any, **kwargs: Any) -> Any: ...
    async def delete_workspace_source(self, *args: Any, **kwargs: Any) -> Any: ...
    async def get_note_neighbors(self, *args: Any, **kwargs: Any) -> Any: ...
    async def get_notes_graph(self, *args: Any, **kwargs: Any) -> Any: ...
    async def get_server_note(self, *args: Any, **kwargs: Any) -> Any: ...
    async def get_workspace(self, *args: Any, **kwargs: Any) -> Any: ...
    async def get_workspace_capabilities(self, *args: Any, **kwargs: Any) -> Any: ...
    async def get_workspace_source_preview(self, *args: Any, **kwargs: Any) -> Any: ...
    async def get_workspace_source_status(self, *args: Any, **kwargs: Any) -> Any: ...
    async def list_server_notes(self, *args: Any, **kwargs: Any) -> Any: ...
    async def list_workspace_artifacts(self, *args: Any, **kwargs: Any) -> Any: ...
    async def list_workspace_notes(self, *args: Any, **kwargs: Any) -> Any: ...
    async def list_workspace_sources(self, *args: Any, **kwargs: Any) -> Any: ...
    async def list_workspaces(self, *args: Any, **kwargs: Any) -> Any: ...
    async def reorder_workspace_sources(self, *args: Any, **kwargs: Any) -> Any: ...
    async def search_server_notes(self, *args: Any, **kwargs: Any) -> Any: ...
    async def set_workspace_source_selection(
        self, *args: Any, **kwargs: Any
    ) -> Any: ...
    async def update_server_note(self, *args: Any, **kwargs: Any) -> Any: ...
    async def update_workspace(self, *args: Any, **kwargs: Any) -> Any: ...
    async def update_workspace_artifact(self, *args: Any, **kwargs: Any) -> Any: ...
    async def update_workspace_note(self, *args: Any, **kwargs: Any) -> Any: ...
    async def update_workspace_source(self, *args: Any, **kwargs: Any) -> Any: ...


class ServerNotesWorkspaceService:
    """Thin service around server-backed notes and workspace resources."""

    def __init__(
        self,
        client: Optional[ServerNotesWorkspaceClient],
        policy_enforcer: Any | None = None,
        *,
        client_provider: Any | None = None,
    ):
        self.client = client
        self.client_provider = client_provider
        self.policy_enforcer = policy_enforcer

    @classmethod
    def from_config(
        cls,
        app_config: Mapping[str, Any],
        *,
        policy_enforcer: Any = None,
    ) -> "ServerNotesWorkspaceService":
        return cls(
            client=None,
            client_provider=build_runtime_api_client_provider_from_config(app_config),
            policy_enforcer=policy_enforcer,
        )

    @classmethod
    def from_server_context_provider(
        cls,
        provider: Any,
        *,
        policy_enforcer: Any | None = None,
    ) -> "ServerNotesWorkspaceService":
        return cls(
            client=None,
            client_provider=provider,
            policy_enforcer=policy_enforcer,
        )

    def _require_client(self) -> ServerNotesWorkspaceClient:
        if self.client is not None:
            return self.client
        if self.client_provider is not None:
            return self.client_provider.build_client()
        raise ValueError(
            "TLDW API client is required for server note and workspace operations."
        )

    def _enforce_policy(self, action_id: str) -> None:
        if self.policy_enforcer is None:
            return
        self.policy_enforcer.require_allowed(action_id=action_id)

    @staticmethod
    def _note_action_id(action: str, source_suffix: str) -> str:
        return f"notes.{action}.{source_suffix}"

    @staticmethod
    def _workspace_action_id(action: str) -> str:
        return f"notes.workspace.{action}.server"

    @staticmethod
    def _graph_action_id(action: str) -> str:
        return f"notes.graph.{action}.server"

    def _coerce_items(self, payload: Any) -> list[dict[str, Any]]:
        if isinstance(payload, list):
            return [dict(item) for item in payload if isinstance(item, Mapping)]
        if isinstance(payload, Mapping):
            for key in ("items", "notes", "results"):
                value = payload.get(key)
                if isinstance(value, list):
                    return [dict(item) for item in value if isinstance(item, Mapping)]
        return []

    def _coerce_resource(self, payload: Any, *keys: str) -> dict[str, Any]:
        if isinstance(payload, Mapping):
            for key in keys:
                value = payload.get(key)
                if isinstance(value, Mapping):
                    return dict(value)
            return dict(payload)
        return {}

    def _normalize_keywords(self, keywords: Any) -> list[str]:
        if keywords is None:
            return []
        if isinstance(keywords, str):
            return [part.strip() for part in keywords.split(",") if part.strip()]

        normalized: list[str] = []
        seen: set[str] = set()
        for item in keywords:
            value: Any = item
            if isinstance(item, Mapping):
                value = (
                    item.get("keyword")
                    or item.get("text")
                    or item.get("name")
                    or item.get("value")
                )
            if not isinstance(value, str):
                continue
            cleaned = value.strip()
            if not cleaned:
                continue
            lowered = cleaned.lower()
            if lowered in seen:
                continue
            seen.add(lowered)
            normalized.append(cleaned)
        return normalized

    def _normalize_workspace_keywords(self, keywords_json: Any) -> list[str]:
        if keywords_json in (None, ""):
            return []
        if isinstance(keywords_json, list):
            return self._normalize_keywords(keywords_json)
        if isinstance(keywords_json, str):
            try:
                decoded = json.loads(keywords_json)
            except (TypeError, ValueError):
                return []
            return self._normalize_keywords(decoded)
        return []

    def _with_optional_update_fields(self, **fields: Any) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        for key, value in fields.items():
            if value is _UNSET:
                continue
            payload[key] = value
        return payload

    def _require_value(self, value: Any, field_name: str) -> Any:
        if value is _UNSET or value is None:
            raise ValueError(f"{field_name} is required for create operations.")
        return value

    def normalize_server_note(self, note: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "id": note.get("id"),
            "title": note.get("title") or "",
            "content": note.get("content") or "",
            **(
                {"content_language": note["content_language"]}
                if "content_language" in note
                else {}
            ),
            "keywords": self._normalize_keywords(note.get("keywords")),
            "version": int(note.get("version") or 1),
        }

    def normalize_workspace_note(self, note: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "id": note.get("id"),
            "workspace_id": note.get("workspace_id"),
            "title": note.get("title") or "",
            "content": note.get("content") or "",
            "keywords": self._normalize_workspace_keywords(note.get("keywords_json")),
            "version": int(note.get("version") or 1),
        }

    def normalize_workspace(self, workspace: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "id": workspace.get("id"),
            "name": workspace.get("name") or "",
            "archived": bool(workspace.get("archived", False)),
            "study_materials_policy": workspace.get("study_materials_policy")
            or "general",
            "audio_provider": workspace.get("audio_provider"),
            "audio_model": workspace.get("audio_model"),
            "audio_voice": workspace.get("audio_voice"),
            "audio_speed": workspace.get("audio_speed"),
            "version": int(workspace.get("version") or 1),
        }

    def normalize_workspace_source(self, source: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "id": source.get("id"),
            "workspace_id": source.get("workspace_id"),
            "media_id": source.get("media_id"),
            "title": source.get("title") or "",
            "source_type": source.get("source_type") or "",
            "url": source.get("url"),
            "position": int(source.get("position") or 0),
            "selected": bool(source.get("selected", True)),
            "version": int(source.get("version") or 1),
        }

    def normalize_workspace_artifact(
        self, artifact: Mapping[str, Any]
    ) -> dict[str, Any]:
        return {
            "id": artifact.get("id"),
            "workspace_id": artifact.get("workspace_id"),
            "artifact_type": artifact.get("artifact_type") or "",
            "title": artifact.get("title") or "",
            "status": artifact.get("status") or "pending",
            "content": artifact.get("content"),
            "version": int(artifact.get("version") or 1),
        }

    def build_server_note_create_payload(
        self,
        *,
        title: str,
        content: str,
        note_id: Optional[str] = None,
        content_language: Any = _UNSET,
        keywords: Optional[Sequence[str]] = None,
    ) -> NoteCreateRequest:
        # Deferred import: avoid module-scope tldw_api schema import (task-285 phase 2).
        from ..tldw_api import NoteCreateRequest

        return NoteCreateRequest(
            **self._with_optional_update_fields(content_language=content_language),
            id=note_id,
            title=title,
            content=content,
            keywords=self._normalize_keywords(list(keywords or [])),
        )

    def build_server_note_update_payload(
        self,
        *,
        title: Any = _UNSET,
        content: Any = _UNSET,
        content_language: Any = _UNSET,
        keywords: Any = _UNSET,
    ) -> NoteUpdateRequest:
        # Deferred import: avoid module-scope tldw_api schema import (task-285 phase 2).
        from ..tldw_api import NoteUpdateRequest

        payload = self._with_optional_update_fields(
            title=title, content=content, content_language=content_language
        )
        if keywords is not _UNSET and keywords is not None:
            payload["keywords"] = self._normalize_keywords(keywords)
        return NoteUpdateRequest(**payload)

    def build_workspace_create_payload(
        self,
        *,
        name: str,
        archived: bool = False,
        study_materials_policy: str = "general",
    ) -> WorkspaceCreateRequest:
        # Deferred import: avoid module-scope tldw_api schema import (task-285 phase 2).
        from ..tldw_api import WorkspaceCreateRequest

        return WorkspaceCreateRequest(
            name=name,
            archived=archived,
            study_materials_policy=study_materials_policy,
        )

    def build_workspace_update_payload(
        self,
        *,
        version: int,
        name: Any = _UNSET,
        archived: Any = _UNSET,
        study_materials_policy: Any = _UNSET,
        banner_title: Any = _UNSET,
        banner_subtitle: Any = _UNSET,
        banner_color: Any = _UNSET,
        audio_provider: Any = _UNSET,
        audio_model: Any = _UNSET,
        audio_voice: Any = _UNSET,
        audio_speed: Any = _UNSET,
    ) -> WorkspaceUpdateRequest:
        # Deferred import: avoid module-scope tldw_api schema import (task-285 phase 2).
        from ..tldw_api import WorkspaceUpdateRequest

        return WorkspaceUpdateRequest(
            version=version,
            **self._with_optional_update_fields(
                name=name,
                archived=archived,
                study_materials_policy=study_materials_policy,
                banner_title=banner_title,
                banner_subtitle=banner_subtitle,
                banner_color=banner_color,
                audio_provider=audio_provider,
                audio_model=audio_model,
                audio_voice=audio_voice,
                audio_speed=audio_speed,
            ),
        )

    def build_workspace_note_create_payload(
        self,
        *,
        title: str,
        content: str,
        keywords: Optional[Sequence[str]] = None,
    ) -> WorkspaceNoteCreateRequest:
        # Deferred import: avoid module-scope tldw_api schema import (task-285 phase 2).
        from ..tldw_api import WorkspaceNoteCreateRequest

        return WorkspaceNoteCreateRequest(
            title=title,
            content=content,
            keywords=self._normalize_keywords(list(keywords or [])),
        )

    def build_workspace_note_update_payload(
        self,
        *,
        title: Any = _UNSET,
        content: Any = _UNSET,
        keywords: Any = _UNSET,
        version: int,
    ) -> WorkspaceNoteUpdateRequest:
        # Deferred import: avoid module-scope tldw_api schema import (task-285 phase 2).
        from ..tldw_api import WorkspaceNoteUpdateRequest

        payload = self._with_optional_update_fields(title=title, content=content)
        if keywords is not _UNSET and keywords is not None:
            payload["keywords_json"] = json.dumps(self._normalize_keywords(keywords))
        return WorkspaceNoteUpdateRequest(version=version, **payload)

    def build_workspace_source_create_payload(
        self,
        *,
        source_id: str,
        media_id: int,
        title: str,
        source_type: str,
        url: Optional[str] = None,
        position: int = 0,
        selected: bool = True,
    ) -> WorkspaceSourceCreateRequest:
        # Deferred import: avoid module-scope tldw_api schema import (task-285 phase 2).
        from ..tldw_api import WorkspaceSourceCreateRequest

        return WorkspaceSourceCreateRequest(
            id=source_id,
            media_id=media_id,
            title=title,
            source_type=source_type,
            url=url,
            position=position,
            selected=selected,
        )

    def build_workspace_source_update_payload(
        self,
        *,
        version: int,
        title: Any = _UNSET,
        source_type: Any = _UNSET,
        url: Any = _UNSET,
        position: Any = _UNSET,
        selected: Any = _UNSET,
    ) -> WorkspaceSourceUpdateRequest:
        # Deferred import: avoid module-scope tldw_api schema import (task-285 phase 2).
        from ..tldw_api import WorkspaceSourceUpdateRequest

        return WorkspaceSourceUpdateRequest(
            version=version,
            **self._with_optional_update_fields(
                title=title,
                source_type=source_type,
                url=url,
                position=position,
                selected=selected,
            ),
        )

    def build_workspace_artifact_create_payload(
        self,
        *,
        artifact_id: str,
        artifact_type: str,
        title: str,
        status: str = "pending",
        content: Optional[str] = None,
    ) -> WorkspaceArtifactCreateRequest:
        # Deferred import: avoid module-scope tldw_api schema import (task-285 phase 2).
        from ..tldw_api import WorkspaceArtifactCreateRequest

        return WorkspaceArtifactCreateRequest(
            id=artifact_id,
            artifact_type=artifact_type,
            title=title,
            status=status,
            content=content,
        )

    def build_workspace_artifact_update_payload(
        self,
        *,
        version: int,
        title: Any = _UNSET,
        status: Any = _UNSET,
        content: Any = _UNSET,
        total_tokens: Any = _UNSET,
        total_cost_usd: Any = _UNSET,
        completed_at: Any = _UNSET,
    ) -> WorkspaceArtifactUpdateRequest:
        # Deferred import: avoid module-scope tldw_api schema import (task-285 phase 2).
        from ..tldw_api import WorkspaceArtifactUpdateRequest

        return WorkspaceArtifactUpdateRequest(
            version=version,
            **self._with_optional_update_fields(
                title=title,
                status=status,
                content=content,
                total_tokens=total_tokens,
                total_cost_usd=total_cost_usd,
                completed_at=completed_at,
            ),
        )

    async def list_server_notes(
        self, limit: int = 100, offset: int = 0
    ) -> dict[str, Any]:
        self._enforce_policy(self._note_action_id("list", "server"))
        client = self._require_client()
        response = await client.list_server_notes(
            limit=limit, offset=offset, include_keywords=True
        )
        items = [
            self.normalize_server_note(item) for item in self._coerce_items(response)
        ]
        has_count = isinstance(response, Mapping) and "count" in response
        raw_count = response["count"] if has_count else len(items)
        return {
            "items": items,
            "count": int(raw_count),
            "count_exact": has_count and type(raw_count) is int and raw_count >= 0,
        }

    async def search_server_notes(
        self,
        query: str,
        limit: int = 10,
        offset: int = 0,
    ) -> dict[str, Any]:
        self._enforce_policy(self._note_action_id("list", "server"))
        client = self._require_client()
        response = await client.search_server_notes(
            query=query,
            limit=limit,
            offset=offset,
            include_keywords=True,
        )
        items = [
            self.normalize_server_note(item) for item in self._coerce_items(response)
        ]
        return {
            "items": items,
            "count": int(response.get("count", len(items)))
            if isinstance(response, Mapping)
            else len(items),
        }

    async def get_server_note(self, note_id: str) -> dict[str, Any]:
        self._enforce_policy(self._note_action_id("detail", "server"))
        client = self._require_client()
        response = await client.get_server_note(note_id)
        return self.normalize_server_note(
            self._coerce_resource(response, "note", "item")
        )

    async def save_server_note(
        self,
        *,
        title: Any = _UNSET,
        content: Any = _UNSET,
        note_id: Optional[str] = None,
        content_language: Any = _UNSET,
        keywords: Any = _UNSET,
        version: Optional[int] = None,
    ) -> dict[str, Any]:
        self._enforce_policy(
            self._note_action_id(
                "update" if note_id else "create",
                "server",
            )
        )
        client = self._require_client()
        runtime_context = getattr(self.client_provider, "runtime_context", None)
        runtime_snapshot = (
            runtime_context.snapshot() if runtime_context is not None else None
        )
        if content_language is not _UNSET:
            capability = await client.get_notes_language_capability()
            if self._require_client() is not client or (
                runtime_context is not None
                and runtime_context.snapshot() != runtime_snapshot
            ):
                raise ValueError(
                    "Server note client changed during language admission."
                )
            if not capability.available:
                if capability.reason == "unsupported_server":
                    raise ValueError("Server does not support content language writes.")
                raise ValueError(
                    "Cannot verify server content language support; "
                    "check the connection and sign-in, then retry Save."
                )
        if note_id:
            if version is None:
                raise ValueError("Version is required when updating a server note.")
            request = self.build_server_note_update_payload(
                title=title,
                content_language=content_language,
                content=content,
                keywords=keywords,
            )
            response = await client.update_server_note(
                note_id,
                request,
                expected_version=version,
            )
        else:
            request = self.build_server_note_create_payload(
                title=self._require_value(title, "title"),
                content=self._require_value(content, "content"),
                note_id=note_id,
                content_language=content_language,
                keywords=None if keywords is _UNSET else keywords,
            )
            response = await client.create_server_note(request)
        if content_language is not _UNSET and (
            self._require_client() is not client
            or (
                runtime_context is not None
                and runtime_context.snapshot() != runtime_snapshot
            )
        ):
            raise ValueError("Server note client changed before acknowledgement.")
        saved = self._coerce_resource(response, "note", "item")
        if content_language is not _UNSET and (
            "content_language" not in saved
            or saved["content_language"] != content_language
            or (content is not _UNSET and saved.get("content") != content)
            or not saved.get("id")
            or (note_id is not None and saved["id"] != note_id)
            or type(saved.get("version")) is not int
            or saved["version"] < 1
            or (version is not None and saved["version"] <= version)
        ):
            raise ValueError(
                "Server did not acknowledge the exact source and language."
            )
        return self.normalize_server_note(saved)

    async def delete_server_note(self, note_id: str, version: int) -> dict[str, Any]:
        self._enforce_policy(self._note_action_id("delete", "server"))
        client = self._require_client()
        return await client.delete_server_note(note_id, expected_version=version)

    async def get_notes_graph(self, **kwargs: Any) -> dict[str, Any]:
        # Deferred import: avoid module-scope tldw_api schema import (task-285 phase 2).
        from ..tldw_api import NoteGraphRequest

        self._enforce_policy(self._graph_action_id("list"))
        client = self._require_client()
        return await client.get_notes_graph(NoteGraphRequest(**kwargs))

    async def get_note_neighbors(self, note_id: str, **kwargs: Any) -> dict[str, Any]:
        self._enforce_policy(self._graph_action_id("detail"))
        client = self._require_client()
        return await client.get_note_neighbors(note_id, **kwargs)

    async def create_note_link(
        self,
        note_id: str,
        *,
        to_note_id: str,
        directed: bool = False,
        weight: float | None = 1.0,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        # Deferred import: avoid module-scope tldw_api schema import (task-285 phase 2).
        from ..tldw_api import NoteLinkCreate

        self._enforce_policy(self._graph_action_id("create"))
        client = self._require_client()
        return await client.create_note_link(
            note_id,
            NoteLinkCreate(
                to_note_id=to_note_id,
                directed=directed,
                weight=weight,
                metadata=metadata,
            ),
        )

    async def delete_note_link(
        self,
        edge_id: str,
        *,
        dataset_id: str | None = None,
        expected_version: int | None = None,
        idempotency_key: str | None = None,
        reason: str | None = None,
    ) -> dict[str, Any]:
        """Delete the selected link with caller-owned version preconditions.

        Args:
            edge_id: Identifier of the selected Notes graph link.
            dataset_id: Optional dataset containing the selected link.
            expected_version: Version observed when the link was selected; never
                refreshed here.
            idempotency_key: Caller-retained key reused for retries of the same logical
                operation.
            reason: Optional audit reason for deleting the link.

        Returns:
            The server deletion acknowledgement; conflicts are not retried
                automatically.

        Raises:
            ValueError: The requested scope or configured server service is unavailable.
            TLDWAPIError: Authentication, transport, or server rejection prevents
                completion.
                Server 409 and 428 precondition failures remain visible to the caller.
            PolicyDeniedError: The configured runtime policy denies this action.
        """
        self._enforce_policy(self._graph_action_id("delete"))
        client = self._require_client()
        preconditions = {
            key: value
            for key, value in {
                "dataset_id": dataset_id,
                "expected_version": expected_version,
                "idempotency_key": idempotency_key,
                "reason": reason,
            }.items()
            if value is not None
        }
        return await client.delete_note_link(edge_id, **preconditions)

    async def list_workspaces(self) -> list[dict[str, Any]]:
        self._enforce_policy(self._workspace_action_id("list"))
        client = self._require_client()
        response = await client.list_workspaces()
        return [self.normalize_workspace(item) for item in self._coerce_items(response)]

    async def save_workspace(
        self,
        *,
        workspace_id: str,
        name: Any = _UNSET,
        version: Optional[int] = None,
        archived: Any = _UNSET,
        study_materials_policy: Any = _UNSET,
        banner_title: Any = _UNSET,
        banner_subtitle: Any = _UNSET,
        banner_color: Any = _UNSET,
        audio_provider: Any = _UNSET,
        audio_model: Any = _UNSET,
        audio_voice: Any = _UNSET,
        audio_speed: Any = _UNSET,
    ) -> dict[str, Any]:
        self._enforce_policy(
            self._workspace_action_id("update" if version is not None else "create")
        )
        client = self._require_client()
        if version is None:
            request = self.build_workspace_create_payload(
                name=self._require_value(name, "name"),
                archived=False if archived is _UNSET else bool(archived),
                study_materials_policy="general"
                if study_materials_policy in {_UNSET, None}
                else study_materials_policy,
            )
            response = await client.create_workspace(workspace_id, request)
        else:
            request = self.build_workspace_update_payload(
                name=name,
                archived=archived,
                study_materials_policy=study_materials_policy,
                banner_title=banner_title,
                banner_subtitle=banner_subtitle,
                banner_color=banner_color,
                audio_provider=audio_provider,
                audio_model=audio_model,
                audio_voice=audio_voice,
                audio_speed=audio_speed,
                version=version,
            )
            response = await client.update_workspace(workspace_id, request)
        return self.normalize_workspace(
            self._coerce_resource(response, "workspace", "item")
        )

    async def delete_workspace(self, workspace_id: str) -> dict[str, Any]:
        self._enforce_policy(self._workspace_action_id("delete"))
        client = self._require_client()
        return await client.delete_workspace(workspace_id)

    def filter_workspace_notes(
        self,
        notes: Sequence[Mapping[str, Any]],
        *,
        workspace_id: str,
        query: str = "",
    ) -> list[dict[str, Any]]:
        lowered = query.strip().lower()
        filtered: list[dict[str, Any]] = []
        for item in notes:
            if item.get("workspace_id") != workspace_id:
                continue
            normalized = self.normalize_workspace_note(item)
            if not lowered:
                filtered.append(normalized)
                continue
            haystack = " ".join(
                [
                    normalized["title"],
                    normalized["content"],
                    " ".join(normalized["keywords"]),
                ]
            ).lower()
            if lowered in haystack:
                filtered.append(normalized)
        return filtered

    async def search_workspace_notes(
        self,
        workspace_id: str,
        query: str,
        notes: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> list[dict[str, Any]]:
        self._enforce_policy(self._note_action_id("list", "workspace"))
        working_notes = (
            list(notes)
            if notes is not None
            else (await self.list_workspace_notes(workspace_id))
        )
        return self.filter_workspace_notes(
            working_notes, workspace_id=workspace_id, query=query
        )

    async def list_workspace_notes(self, workspace_id: str) -> list[dict[str, Any]]:
        self._enforce_policy(self._note_action_id("list", "workspace"))
        client = self._require_client()
        response = await client.list_workspace_notes(workspace_id)
        return [
            self.normalize_workspace_note(item) for item in self._coerce_items(response)
        ]

    async def save_workspace_note(
        self,
        *,
        workspace_id: str,
        title: Any = _UNSET,
        content: Any = _UNSET,
        note_id: Optional[int] = None,
        keywords: Any = _UNSET,
        version: Optional[int] = None,
    ) -> dict[str, Any]:
        self._enforce_policy(
            self._note_action_id(
                "update" if note_id is not None else "create",
                "workspace",
            )
        )
        client = self._require_client()
        if note_id is None:
            request = self.build_workspace_note_create_payload(
                title=self._require_value(title, "title"),
                content=self._require_value(content, "content"),
                keywords=None if keywords is _UNSET else keywords,
            )
            response = await client.create_workspace_note(workspace_id, request)
        else:
            if version is None:
                raise ValueError("Version is required when updating a workspace note.")
            request = self.build_workspace_note_update_payload(
                title=title,
                content=content,
                keywords=keywords,
                version=version,
            )
            response = await client.update_workspace_note(
                workspace_id, note_id, request
            )
        return self.normalize_workspace_note(
            self._coerce_resource(response, "note", "item")
        )

    async def delete_workspace_note(
        self,
        workspace_id: str,
        note_id: int,
    ) -> dict[str, Any]:
        """Delete one workspace note. NOT optimistic-locked -- see below.

        (TASK-32893) This took a required ``version`` and threw it away, so
        callers believed they had the concurrency guard that
        :meth:`delete_server_note` really does have (it forwards
        ``expected_version``, which the client sends as an ``expected-version``
        header). The parameter is removed rather than threaded through: the
        workspaces surface does not use that header at all -- its optimistic
        locking is a ``version`` field in the request BODY
        (``WorkspaceNoteUpdateRequest``), and a DELETE has no body -- so
        sending one would be speculative and would re-create the same false
        guarantee the moment the server ignored it. With no parameter, the
        absence of the guard is visible at every call site instead.

        Args:
            workspace_id: The workspace holding the note.
            note_id: The note to delete, as identified within that workspace.

        Returns:
            The server's deletion response, forwarded unchanged.

        Raises:
            PolicyDeniedError: The ``notes.delete.workspace`` action is not
                permitted by the runtime policy.
            ValueError: No server client (or client provider) is configured.
        """
        self._enforce_policy(self._note_action_id("delete", "workspace"))
        client = self._require_client()
        return await client.delete_workspace_note(workspace_id, note_id)

    async def list_workspace_sources(self, workspace_id: str) -> list[dict[str, Any]]:
        self._enforce_policy(self._workspace_action_id("detail"))
        client = self._require_client()
        response = await client.list_workspace_sources(workspace_id)
        return [
            self.normalize_workspace_source(item)
            for item in self._coerce_items(response)
        ]

    async def save_workspace_source(
        self,
        *,
        workspace_id: str,
        source_id: str,
        media_id: Any = _UNSET,
        title: Any = _UNSET,
        source_type: Any = _UNSET,
        version: Optional[int] = None,
        url: Any = _UNSET,
        position: Any = _UNSET,
        selected: Any = _UNSET,
    ) -> dict[str, Any]:
        self._enforce_policy(self._workspace_action_id("update"))
        client = self._require_client()
        if version is None:
            request = self.build_workspace_source_create_payload(
                source_id=source_id,
                media_id=self._require_value(media_id, "media_id"),
                title=self._require_value(title, "title"),
                source_type=self._require_value(source_type, "source_type"),
                url=None if url is _UNSET else url,
                position=0 if position is _UNSET else position,
                selected=True if selected is _UNSET else selected,
            )
            response = await client.create_workspace_source(workspace_id, request)
        else:
            request = self.build_workspace_source_update_payload(
                title=title,
                source_type=source_type,
                url=url,
                position=position,
                selected=selected,
                version=version,
            )
            response = await client.update_workspace_source(
                workspace_id, source_id, request
            )
        return self.normalize_workspace_source(
            self._coerce_resource(response, "source", "item")
        )

    async def delete_workspace_source(
        self, workspace_id: str, source_id: str
    ) -> dict[str, Any]:
        self._enforce_policy(self._workspace_action_id("update"))
        client = self._require_client()
        return await client.delete_workspace_source(workspace_id, source_id)

    async def preview_workspace_source(
        self,
        workspace_id: str,
        source_id: str,
        *,
        max_chars: int = 3000,
        chunk_limit: int = 3,
    ) -> dict[str, Any]:
        """Return the server's bounded source preview projection."""

        self._enforce_policy(self._workspace_action_id("detail"))
        client = self._require_client()
        response = await client.get_workspace_source_preview(
            workspace_id,
            source_id,
            max_chars=max_chars,
            chunk_limit=chunk_limit,
        )
        return dict(response)

    async def get_workspace_source_status(self, workspace_id: str) -> dict[str, Any]:
        """Return the server's source readiness projection unchanged."""

        self._enforce_policy(self._workspace_action_id("detail"))
        client = self._require_client()
        return dict(await client.get_workspace_source_status(workspace_id))

    async def get_workspace_capabilities(self, workspace_id: str) -> dict[str, Any]:
        """Return the server's capability read projection unchanged."""

        self._enforce_policy(self._workspace_action_id("detail"))
        client = self._require_client()
        return dict(await client.get_workspace_capabilities(workspace_id))

    async def set_workspace_source_selection(
        self, workspace_id: str, selected_ids: Sequence[str]
    ) -> list[dict[str, Any]]:
        """Persist desired association IDs and return reconciled source rows."""

        from ..tldw_api import WorkspaceSourceSelectionRequest

        self._enforce_policy(self._workspace_action_id("update"))
        client = self._require_client()
        request = WorkspaceSourceSelectionRequest(selected_ids=list(selected_ids))
        response = await client.set_workspace_source_selection(workspace_id, request)
        rows = [
            self.normalize_workspace_source(item)
            for item in self._coerce_items(response)
        ]
        selected = set(request.selected_ids)
        if any(
            row["workspace_id"] != workspace_id
            or row["selected"] != (str(row["id"]) in selected)
            for row in rows
        ):
            raise ValueError("Server source selection reconciliation did not match.")
        if not selected.issubset({str(row["id"]) for row in rows}):
            raise ValueError("Server source selection reconciliation is incomplete.")
        return rows

    async def reorder_workspace_sources(
        self, workspace_id: str, ordered_ids: Sequence[str]
    ) -> list[dict[str, Any]]:
        """Persist association order and return post-write row versions."""

        from ..tldw_api import WorkspaceSourceReorderRequest

        self._enforce_policy(self._workspace_action_id("update"))
        client = self._require_client()
        request = WorkspaceSourceReorderRequest(ordered_ids=list(ordered_ids))
        response = await client.reorder_workspace_sources(workspace_id, request)
        rows = [
            self.normalize_workspace_source(item)
            for item in self._coerce_items(response)
        ]
        if [str(row["id"]) for row in rows] != request.ordered_ids or any(
            row["workspace_id"] != workspace_id or row["position"] != index
            for index, row in enumerate(rows)
        ):
            raise ValueError("Server source reorder reconciliation did not match.")
        return rows

    async def list_workspace_artifacts(self, workspace_id: str) -> list[dict[str, Any]]:
        self._enforce_policy(self._workspace_action_id("detail"))
        client = self._require_client()
        response = await client.list_workspace_artifacts(workspace_id)
        return [
            self.normalize_workspace_artifact(item)
            for item in self._coerce_items(response)
        ]

    async def save_workspace_artifact(
        self,
        *,
        workspace_id: str,
        artifact_id: str,
        artifact_type: Any = _UNSET,
        title: Any = _UNSET,
        version: Optional[int] = None,
        status: Any = _UNSET,
        content: Any = _UNSET,
    ) -> dict[str, Any]:
        self._enforce_policy(self._workspace_action_id("update"))
        client = self._require_client()
        if version is None:
            request = self.build_workspace_artifact_create_payload(
                artifact_id=artifact_id,
                artifact_type=self._require_value(artifact_type, "artifact_type"),
                title=self._require_value(title, "title"),
                status="pending" if status in {_UNSET, None} else status,
                content=None if content is _UNSET else content,
            )
            response = await client.create_workspace_artifact(workspace_id, request)
        else:
            request = self.build_workspace_artifact_update_payload(
                title=title,
                status=status,
                content=content,
                version=version,
            )
            response = await client.update_workspace_artifact(
                workspace_id, artifact_id, request
            )
        return self.normalize_workspace_artifact(
            self._coerce_resource(response, "artifact", "item")
        )

    async def delete_workspace_artifact(
        self, workspace_id: str, artifact_id: str
    ) -> dict[str, Any]:
        self._enforce_policy(self._workspace_action_id("update"))
        client = self._require_client()
        return await client.delete_workspace_artifact(workspace_id, artifact_id)

    async def load_workspace_context(self, workspace_id: str) -> dict[str, Any]:
        self._enforce_policy(self._workspace_action_id("detail"))
        client = self._require_client()
        workspace = self.normalize_workspace(
            self._coerce_resource(
                await client.get_workspace(workspace_id), "workspace", "item"
            )
        )
        notes = [
            self.normalize_workspace_note(item)
            for item in self._coerce_items(
                await client.list_workspace_notes(workspace_id)
            )
        ]
        sources = [
            self.normalize_workspace_source(item)
            for item in self._coerce_items(
                await client.list_workspace_sources(workspace_id)
            )
        ]
        artifacts = [
            self.normalize_workspace_artifact(item)
            for item in self._coerce_items(
                await client.list_workspace_artifacts(workspace_id)
            )
        ]
        return {
            "workspace": workspace,
            "notes": notes,
            "sources": sources,
            "artifacts": artifacts,
        }
