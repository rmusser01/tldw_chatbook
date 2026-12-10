"""Local prompt CRUD adapter for source-aware prompt parity."""

from __future__ import annotations

from typing import Any

from ..DB.Prompts_DB import ConflictError
from . import Prompts_Interop as prompts_interop
from .prompt_normalizers import prepare_retained_snapshot_for_restore
from .prompt_restore_errors import prompt_restore_error_from_conflict
from .prompt_source_capabilities import (
    local_prompt_capabilities,
    prepare_local_mixin_payload,
)


class LocalPromptService:
    """Expose local prompt interop operations through the source-scope contract."""

    def __init__(self, interop_module: Any = prompts_interop):
        self.interop = interop_module

    def _resolve_prompt(
        self, prompt_identifier: int | str, *, include_deleted: bool = True
    ) -> dict[str, Any] | None:
        return self.interop.fetch_prompt_details(
            prompt_identifier, include_deleted=include_deleted
        )

    async def list_prompts(
        self,
        *,
        include_deleted: bool = False,
        limit: int = 100,
        offset: int = 0,
        artifact_type: str | None = None,
    ) -> list[dict[str, Any]]:
        per_page = max(1, int(limit or 100))
        page = max(1, int(offset // per_page) + 1)
        prompts, _total_pages, _current_page, _total_count = self.interop.list_prompts(
            page=page,
            per_page=per_page,
            include_deleted=include_deleted,
            **({"artifact_type": artifact_type} if artifact_type is not None else {}),
        )
        return prompts

    async def count_prompts(self, *, artifact_type: str | None = None) -> int:
        """Count all non-deleted local prompts.

        Mirrors ``list_prompts`` above: a direct, un-offloaded call into
        the interop layer (this service's methods are all thin synchronous
        wrappers, not backed by a thread pool), fetching a single row
        (``per_page=1``) purely to read the paginated response's exact
        total rather than materializing a full page.

        Returns:
            The exact number of non-deleted prompts, taken from
            ``PromptsDatabase.list_prompts``'s ``total_items`` (the fourth
            element of its return tuple).
        """
        _prompts, _total_pages, _current_page, total_items = self.interop.list_prompts(
            page=1,
            per_page=1,
            include_deleted=False,
            **({"artifact_type": artifact_type} if artifact_type is not None else {}),
        )
        return int(total_items)

    # --- Library read seams (task-1337) ---

    async def list_library_prompts(
        self, *, limit: int = 20, offset: int = 0
    ) -> dict[str, Any]:
        """Page the active local prompt library for agent-facing list tools."""
        payload = self.interop.list_library_prompts_page(limit=limit, offset=offset)
        return {
            "items": payload["items"],
            "total": payload["total"],
            "offset": offset,
            "limit": limit,
        }

    async def search_library_prompts(
        self, query: str, *, limit: int = 20, offset: int = 0
    ) -> dict[str, Any]:
        """Search the local prompt library, forwarding totals and match fields."""
        payload = self.interop.search_library_prompts_page(
            query=query, limit=limit, offset=offset
        )
        return {
            "items": payload["items"],
            "total": payload["total"],
            "offset": offset,
            "limit": limit,
        }

    async def get_library_prompt_overview(
        self, prompt_uuid: str
    ) -> dict[str, Any] | None:
        """Return a bounded overview of one active prompt."""
        return self.interop.get_library_prompt_overview(prompt_uuid)

    async def get_library_prompt_section(
        self, prompt_uuid: str, section: str, *, start: int = 0, max_chars: int = 8000
    ) -> dict[str, Any] | None:
        """Return a windowed section segment of one active prompt."""
        return self.interop.get_library_prompt_section(
            prompt_uuid, section=section, start=start, max_chars=max_chars
        )

    async def create_prompt(
        self,
        *,
        name: str,
        author: str | None = None,
        details: str | None = None,
        system_prompt: str | None = None,
        user_prompt: str | None = None,
        keywords: list[str] | None = None,
        overwrite: bool = False,
        prompt_format: str | None = "legacy",
        prompt_schema_version: int | None = None,
        prompt_definition: Any = None,
        artifact_type: str | None = None,
    ) -> dict[str, Any]:
        payload = prepare_local_mixin_payload(
            {
                "name": name,
                "author": author,
                "details": details,
                "keywords": keywords,
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "prompt_format": prompt_format,
                "prompt_schema_version": prompt_schema_version,
                "prompt_definition": prompt_definition,
                "artifact_type": artifact_type,
            }
        )
        system_prompt, user_prompt = payload["system_prompt"], payload["user_prompt"]
        prompt_definition = payload["prompt_definition"]
        prompt_id, prompt_uuid, message = self.interop.add_prompt(
            name=name,
            author=author,
            details=details,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            keywords=keywords,
            overwrite=overwrite,
            prompt_format=prompt_format,
            prompt_schema_version=prompt_schema_version,
            prompt_definition=prompt_definition,
            artifact_type=artifact_type,
        )
        created = (
            self._resolve_prompt(prompt_uuid or prompt_id, include_deleted=True)
            if (prompt_uuid or prompt_id)
            else None
        )
        return created or {
            "id": prompt_id,
            "uuid": prompt_uuid,
            "name": name,
            "message": message,
        }

    async def preview_prompt(self, **kwargs: Any) -> dict[str, Any]:
        return {
            "name": kwargs.get("name"),
            "author": kwargs.get("author"),
            "details": kwargs.get("details"),
            "system_prompt": kwargs.get("system_prompt"),
            "user_prompt": kwargs.get("user_prompt"),
            "prompt_format": kwargs.get("prompt_format") or "legacy",
            "prompt_schema_version": kwargs.get("prompt_schema_version"),
            "prompt_definition": kwargs.get("prompt_definition"),
            "artifact_type": kwargs.get("artifact_type", "prompt"),
        }

    async def update_prompt(
        self, prompt_id: int | str, **kwargs: Any
    ) -> dict[str, Any]:
        existing = self._resolve_prompt(prompt_id, include_deleted=True)
        if not existing:
            raise ValueError(f"Prompt '{prompt_id}' not found.")

        update_payload = prepare_local_mixin_payload(dict(kwargs), existing=existing)
        conditions = {"expected_version": update_payload.pop("expected_version", None)}
        if "expected_keywords" in update_payload:
            conditions["expected_keywords"] = update_payload.pop("expected_keywords")
        db = self.interop.get_db_instance()
        prompt_uuid, message = db.update_prompt_by_id(
            existing["id"], update_payload, **conditions
        )
        updated = self._resolve_prompt(
            prompt_uuid or existing["id"], include_deleted=True
        )
        return updated or {
            "id": existing["id"],
            "uuid": prompt_uuid,
            "message": message,
        }

    async def delete_prompt(
        self, prompt_id: int | str, *, expected_version: int | None = None
    ) -> bool:
        """Soft-delete one local Prompt/Recipe conditionally.

        Args:
            prompt_id: Numeric id, UUID, or name of the artifact.
            expected_version: Optional active-row version required for deletion.

        Returns:
            ``True`` when the artifact is soft-deleted.

        Raises:
            InputError: If the identifier or expected version is invalid.
            ConflictError: If no active artifact matches the identifier.
            ExpectedVersionConflictError: If the expected version is stale.
            DatabaseError: If persistence fails.
        """
        return bool(
            self.interop.soft_delete_prompt(
                prompt_id, expected_version=expected_version
            )
        )

    async def restore_deleted_prompt(
        self, prompt_id: int | str, *, expected_version: int
    ) -> dict[str, Any]:
        """Restore one exact local Prompt/Recipe tombstone.

        Args:
            prompt_id: Numeric id, UUID, or name of the tombstone.
            expected_version: Exact deleted-row version required for restore.

        Returns:
            The restored Prompt/Recipe record with canonical keywords.

        Raises:
            InputError: If the identifier or expected version is invalid.
            ExpectedVersionConflictError: If the tombstone version is stale.
            DatabaseError: If recovery metadata is unavailable or persistence fails.
        """
        return self.interop.get_db_instance().restore_deleted_prompt(
            prompt_id, expected_version=expected_version
        )

    async def list_prompt_versions(
        self,
        prompt_id: int | str,
        *,
        page_size: int = 25,
        before_change_id: int | None = None,
    ) -> dict[str, Any]:
        prompt = self._resolve_prompt(prompt_id, include_deleted=True)
        if not prompt:
            raise ValueError(f"Prompt '{prompt_id}' not found.")
        prompt_uuid = prompt.get("uuid")
        if not prompt_uuid:
            raise ValueError(f"Prompt '{prompt_id}' has no UUID.")
        return self.interop.get_db_instance().get_prompt_history_entries(
            prompt_uuid,
            page_size=page_size,
            before_change_id=before_change_id,
        )

    async def restore_prompt_version(
        self,
        prompt_id: int | str,
        *,
        change_id: int,
        version: int,
        expected_version: int,
    ) -> dict[str, Any]:
        prompt = self._resolve_prompt(prompt_id, include_deleted=True)
        if not prompt:
            raise ValueError(f"Prompt '{prompt_id}' not found.")
        prompt_uuid = prompt.get("uuid")
        if not prompt_uuid:
            raise ValueError(f"Prompt '{prompt_id}' has no UUID.")
        try:
            return self.interop.get_db_instance().restore_prompt_history_entry(
                prompt_uuid,
                change_id=change_id,
                version=version,
                expected_version=expected_version,
                snapshot_validator=lambda snapshot: (
                    prepare_retained_snapshot_for_restore(
                        snapshot,
                        capabilities=local_prompt_capabilities(),
                    )
                ),
            )
        except ConflictError as exc:
            classified = prompt_restore_error_from_conflict(exc)
            if classified is not None:
                raise classified from exc
            raise


# Original Library read interfaces; unknown replacements require OPAQUE custody.
from types import FunctionType as _LibraryFunction

_NATIVE_ORDINARY_LIBRARY_CLASS = LocalPromptService
_NATIVE_ORDINARY_LIBRARY_METHODS = tuple(
    (name, value)
    for name, value in vars(LocalPromptService).items()
    if isinstance(value, (_LibraryFunction, staticmethod, classmethod, property))
)
_NATIVE_ORDINARY_LIBRARY_FUNCTIONS = tuple(
    (
        function,
        function.__code__,
        function.__defaults__,
        function.__kwdefaults__,
        tuple((function.__kwdefaults__ or {}).items()),
        function.__closure__,
        tuple((cell, cell.cell_contents) for cell in function.__closure__ or ()),
    )
    for function in (
        *(
            value
            for value in tuple(globals().values())
            if type(value) is _LibraryFunction and value.__module__ == __name__
        ),
        *(
            value.__func__ if isinstance(value, (staticmethod, classmethod)) else value
            for _name, value in _NATIVE_ORDINARY_LIBRARY_METHODS
            if not isinstance(value, property)
        ),
    )
)
