"""Local chatbook adapter for source-aware prompt/chatbook parity."""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Callable, Set
from contextlib import AbstractContextManager
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tldw_chatbook.Backup_Recovery.local_content_lifetime import call as content_call
from tldw_chatbook.Chat.citation_artifact_ownership import (
    ARTIFACT_PROVENANCE_OUTBOX_MAX_ENTRIES,
    ArtifactBackendMode,
    ArtifactOwnerBinding,
    ArtifactOwnerOperation,
    ArtifactOwnerOutboxState,
    CitationArtifactOwnershipCoordinator,
    DeferredArtifactOwnerUnlink,
)
from tldw_chatbook.Chat.citation_trace_repository import (
    CitationArtifactOwnerRequest,
    CitationPersistenceUnavailable,
)
from tldw_chatbook.Utils.atomic_file_ops import atomic_write_json

from .chatbook_models import ContentType

if TYPE_CHECKING:
    from .artifact_registry_snapshot import ChatbookArtifactSnapshot

_REGISTRY_LOCKS_GUARD = threading.Lock()
_REGISTRY_LOCKS: dict[Path, threading.RLock] = {}
_SAFE_PROVENANCE_ERROR = re.compile(r"[a-z][a-z0-9_]{0,127}\Z")
_STALE_OWNER_REQUEST_REASONS = frozenset(
    {"artifact_owner_request_invalid", "fingerprint_key_unavailable"}
)


def _chatbook_creator_factory(*args: Any, **kwargs: Any) -> Any:
    """Construct the archive creator on first export."""

    from .chatbook_creator import ChatbookCreator as Creator

    return Creator(*args, **kwargs)


def _chatbook_importer_factory(*args: Any, **kwargs: Any) -> Any:
    """Construct the archive importer on first preview/import."""

    from .chatbook_importer import ChatbookImporter as Importer

    return Importer(*args, **kwargs)


# Existing callers and tests patch these names. Keep them as the stable lazy
# compatibility seams while the implementations follow function naming style.
ChatbookCreator = _chatbook_creator_factory
ChatbookImporter = _chatbook_importer_factory


def _registry_lock(path: Path) -> threading.RLock:
    resolved = path.resolve()
    with _REGISTRY_LOCKS_GUARD:
        return _REGISTRY_LOCKS.setdefault(resolved, threading.RLock())


def _content_sources(values):
    return (values["self"].registry_path,)


class ChatbookRevisionConflict(ValueError):
    """The captured artifact revision is stale."""

    #: Set when a repeated Copy operation finds the artifact it saved, edited since.
    chatbook_id: int | str | None = None


class LocalChatbookService:
    """Expose local chatbook import/export operations through a service contract."""

    artifact_backend_mode = ArtifactBackendMode.CROSS_STORE
    artifact_store_id = "local-chatbook-json-v1"

    def __init__(
        self,
        db_paths: dict[str, str] | None = None,
        *,
        registry_path: str | Path | None = None,
    ):
        self.db_paths = db_paths or {}
        self.registry_path = (
            Path(registry_path).expanduser()
            if registry_path is not None
            else self._default_registry_path()
        )
        # Guards every load -> mutate -> save span against overlapping registry
        # read-modify-writes from concurrent OS threads (e.g. two overlapping
        # `asyncio.run(...)` exports on separate `@work(thread=True)` workers).
        self._registry_lock = _registry_lock(self.registry_path)
        # Keep the parsed payload and its stat signature under the same lock
        # as writers so a concurrent reader cannot publish an outdated pair.
        self._registry_cache_key: tuple[Path, int, int] | None = None
        self._registry_cache: dict[str, Any] | None = None
        self._citation_ownership_coordinator: (
            CitationArtifactOwnershipCoordinator | None
        ) = None

    def set_citation_ownership_coordinator(
        self,
        coordinator: CitationArtifactOwnershipCoordinator | None,
    ) -> None:
        """Install the cross-store coordinator after both stores are available."""

        if coordinator is not None and coordinator.artifact_store is not self:
            raise ValueError("citation ownership coordinator store mismatch")
        self._citation_ownership_coordinator = coordinator

    def provenance_collection_guard(self) -> AbstractContextManager[Any]:
        """Hold registry mutation stable through one trace collection."""

        from contextlib import contextmanager

        from tldw_chatbook.Backup_Recovery.local_content_lifetime import operation

        @contextmanager
        def guarded():
            with operation((self.registry_path,)), self._registry_lock:
                yield

        return guarded()

    @property
    def artifact_collection_identity(self) -> tuple[str, Path]:
        """Return the stable identity of this registry-backed artifact store."""

        return self.artifact_store_id, self.registry_path.resolve()

    def _default_registry_path(self) -> Path:
        for key in ("Prompts", "ChaChaNotes", "Media"):
            db_path = self.db_paths.get(key)
            if db_path:
                return (
                    Path(db_path).expanduser().with_name("tldw_chatbook_chatbooks.json")
                )
        from ..Utils.paths import get_user_data_dir

        return get_user_data_dir() / "tldw_chatbook_chatbooks.json"

    @staticmethod
    def _utc_now() -> str:
        return datetime.now(UTC).isoformat()

    @staticmethod
    def _coerce_string_list(values: Any) -> list[str]:
        if values is None:
            return []
        if isinstance(values, str):
            return [values]
        return [str(value) for value in values if str(value).strip()]

    @staticmethod
    def _coerce_metadata(value: Any) -> dict[str, Any]:
        if value is None:
            return {}
        return deepcopy(dict(value))

    def _registry_stat_key(self) -> tuple[Path, int, int] | None:
        """Return the (path, size, mtime_ns) signature, or None when missing."""

        try:
            stat = self.registry_path.stat()
        except FileNotFoundError:
            return None
        return (self.registry_path, stat.st_size, stat.st_mtime_ns)

    @staticmethod
    def _copy_registry_payload(registry: dict[str, Any]) -> dict[str, Any]:
        """Hand each caller a private registry payload (task-20a).

        Callers mutate what ``_load_registry`` returns (append/reassign records,
        rewrite outbox entries, reassign scalars), so the cached parsed payload
        must never be shared. Per-item dict copies cover every mutation in this
        class: nested values (tags/categories/metadata lists, provenance_owner
        dicts) are only ever reassigned, never mutated in place, and external
        callers only ever see ``_record_copy`` output.
        """

        return {
            "next_id": registry["next_id"],
            "records": [dict(record) for record in registry["records"]],
            "provenance_outbox": [dict(item) for item in registry["provenance_outbox"]],
            "provenance_reconcile_cursor": registry["provenance_reconcile_cursor"],
        }

    def _load_registry(self) -> dict[str, Any]:
        with self._registry_lock:
            key = self._registry_stat_key()
            if self._registry_cache is not None and self._registry_cache_key == key:
                return self._copy_registry_payload(self._registry_cache)
            registry = self._parse_registry()
            self._registry_cache = registry
            self._registry_cache_key = key
            return self._copy_registry_payload(registry)

    def _parse_registry(self) -> dict[str, Any]:
        """Read, json-parse, and validate the registry file (uncached)."""

        if not self.registry_path.exists():
            return {
                "next_id": 1,
                "records": [],
                "provenance_outbox": [],
                "provenance_reconcile_cursor": 0,
            }
        with self.registry_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, dict):
            raise ValueError(f"Invalid local chatbook registry: {self.registry_path}")  # noqa: TRY004 - preserve owner validation contract
        records = payload.get("records")
        if not isinstance(records, list):
            raise ValueError(  # noqa: TRY004 - preserve owner validation contract
                f"Invalid local chatbook registry records: {self.registry_path}"
            )
        raw_outbox = payload.get("provenance_outbox", [])
        if (
            not isinstance(raw_outbox, list)
            or len(raw_outbox) > ARTIFACT_PROVENANCE_OUTBOX_MAX_ENTRIES
        ):
            raise ValueError(
                f"Invalid local chatbook provenance_outbox: {self.registry_path}"
            )
        try:
            outbox = [self._parse_outbox_entry(item) for item in raw_outbox]
            normalized_records = []
            for raw_record in records:
                record = dict(raw_record)
                if "provenance_owner" in record:
                    binding = ArtifactOwnerBinding.model_validate_json(
                        json.dumps(record["provenance_owner"]),
                        strict=True,
                    )
                    record_id = str(record.get("chatbook_id") or record.get("id") or "")
                    record_revision = record.get("artifact_revision")
                    if (
                        binding.artifact_store_id != self.artifact_store_id
                        or binding.artifact_id != record_id
                        or isinstance(record_revision, bool)
                        or not isinstance(record_revision, int)
                        or record_revision != binding.artifact_revision
                    ):
                        raise ValueError("artifact owner binding mismatch")
                    record["provenance_owner"] = binding.model_dump(mode="json")
                normalized_records.append(record)
            next_id = int(payload.get("next_id") or 1)
            reconcile_cursor = payload.get("provenance_reconcile_cursor", 0)
            if (
                isinstance(reconcile_cursor, bool)
                or not isinstance(reconcile_cursor, int)
                or not 0 <= reconcile_cursor < ARTIFACT_PROVENANCE_OUTBOX_MAX_ENTRIES
            ):
                raise ValueError("invalid provenance reconciliation cursor")
        except (TypeError, ValueError):
            raise ValueError(
                f"Invalid local chatbook provenance registry: {self.registry_path}"
            ) from None
        return {
            "next_id": next_id,
            "records": normalized_records,
            "provenance_outbox": outbox,
            "provenance_reconcile_cursor": reconcile_cursor,
        }

    @staticmethod
    def _parse_outbox_entry(item: Any) -> dict[str, Any]:
        model_type = (
            DeferredArtifactOwnerUnlink
            if isinstance(item, dict) and item.get("entry_kind") == "deferred_unlink"
            else ArtifactOwnerOperation
        )
        return model_type.model_validate_json(
            json.dumps(item),
            strict=True,
        ).model_dump(mode="json")

    def _save_registry(self, payload: dict[str, Any]) -> None:
        atomic_write_json(self.registry_path, payload)
        # Refresh the parse cache from what was just persisted so the next
        # read is served without re-reading the file and without depending on
        # mtime_ns granularity of the just-completed atomic write.
        self._registry_cache = self._copy_registry_payload(payload)
        self._registry_cache_key = self._registry_stat_key()

    def _find_record(
        self, registry: dict[str, Any], chatbook_id: int | str
    ) -> dict[str, Any]:
        wanted = str(chatbook_id)
        for record in registry["records"]:
            if (
                str(record.get("chatbook_id")) == wanted
                or str(record.get("id")) == wanted
            ):
                return record
        raise KeyError(f"Local chatbook not found: {chatbook_id}")

    @staticmethod
    def _record_copy(record: dict[str, Any]) -> dict[str, Any]:
        copied = dict(record)
        copied.pop("provenance_owner", None)
        copied["tags"] = list(copied.get("tags") or [])
        copied["categories"] = list(copied.get("categories") or [])
        copied["metadata"] = LocalChatbookService._coerce_metadata(copied.get("metadata"))
        return copied

    @staticmethod
    def _canonical_artifact_body(record: dict[str, Any]) -> str:
        persisted = dict(record)
        persisted.pop("provenance_owner", None)
        return json.dumps(
            persisted,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )

    @staticmethod
    def _as_dict(payload: Any) -> dict[str, Any]:
        if payload is None:
            return {}
        if isinstance(payload, dict):
            return dict(payload)
        model_dump = getattr(payload, "model_dump", None)
        if callable(model_dump):
            return dict(model_dump(mode="json", exclude_none=True))
        return dict(payload)

    @staticmethod
    def _normalize_content_selections(
        selections: dict[Any, list[Any]] | None,
    ) -> dict[ContentType, list[str]]:
        normalized: dict[ContentType, list[str]] = {}
        for content_type, ids in (selections or {}).items():
            key = (
                content_type
                if isinstance(content_type, ContentType)
                else ContentType(str(content_type))
            )
            normalized[key] = [str(item_id) for item_id in ids]
        return normalized

    @content_call(_content_sources)
    async def preview_chatbook(self, chatbook_file_path: str | Path) -> dict[str, Any]:
        warnings: list[str] = []
        manifest, error = ChatbookImporter(self.db_paths).preview_chatbook(
            Path(chatbook_file_path), warnings
        )
        return {
            "success": error is None,
            "message": error,
            "manifest": manifest.to_dict() if manifest is not None else None,
            "warnings": warnings,
        }

    @content_call(_content_sources)
    async def list_chatbooks(
        self,
        *,
        q: str | None = None,
        limit: int = 100,
        offset: int = 0,
        **_: Any,
    ) -> list[dict[str, Any]]:
        registry = self._load_registry()
        records = [self._record_copy(record) for record in registry["records"]]
        query = str(q or "").strip().lower()
        if query:
            records = [
                record
                for record in records
                if query in str(record.get("name") or "").lower()
                or query in str(record.get("description") or "").lower()
                or any(query in tag.lower() for tag in record.get("tags") or [])
                or any(
                    query in category.lower()
                    for category in record.get("categories") or []
                )
            ]
        return records[int(offset) : int(offset) + int(limit)]

    @staticmethod
    def _is_console_saved_artifact(record: dict[str, Any]) -> bool:
        metadata = (
            record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
        )
        return (
            str(metadata.get("artifact_source") or "").strip().lower() == "console"
            and str(metadata.get("artifact_kind") or "").strip().lower()
            == "assistant-response"
        )

    @classmethod
    def _home_artifact_sort_key(cls, record: dict[str, Any]) -> tuple[float, int]:
        timestamp = str(
            record.get("updated_at") or record.get("created_at") or ""
        ).strip()
        try:
            normalized = (
                timestamp[:-1] + "+00:00" if timestamp.endswith("Z") else timestamp
            )
            parsed = datetime.fromisoformat(normalized)
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=UTC)
            timestamp_value = parsed.timestamp()
        except (TypeError, ValueError):
            timestamp_value = 0.0
        try:
            chatbook_id = int(record.get("chatbook_id") or record.get("id") or 0)
        except (TypeError, ValueError):
            chatbook_id = 0
        return timestamp_value, chatbook_id

    @content_call(_content_sources)
    def list_home_artifact_snapshot(self, *, limit: int = 20) -> list[dict[str, Any]]:
        """Return latest Console-saved Chatbook artifacts for synchronous Home rendering."""
        registry = self._load_registry()
        records = [
            self._record_copy(record)
            for record in registry["records"]
            if self._is_console_saved_artifact(record)
        ]
        records.sort(key=self._home_artifact_sort_key, reverse=True)
        return records[: int(limit)]

    @content_call(_content_sources)
    def artifact_read_snapshot(
        self, *, chatbook_ids: Set[str] | None = None
    ) -> ChatbookArtifactSnapshot:
        """Read the registry once, optionally for a set of exact Chatbook IDs.

        The detached snapshot never writes or reopens the registry. Window,
        rank, and selected-record reads share its request-owned content.
        """
        from .artifact_registry_snapshot import ChatbookArtifactSnapshot

        with self._registry_lock:
            registry = self._load_registry()
        return ChatbookArtifactSnapshot(
            [
                self._record_copy(record)
                for record in registry["records"]
                if chatbook_ids is None
                or str(record.get("id", record.get("chatbook_id"))) in chatbook_ids
            ]
        )

    @content_call(_content_sources)
    async def get_chatbook(self, chatbook_id: int | str) -> dict[str, Any]:
        registry = self._load_registry()
        return self._record_copy(self._find_record(registry, chatbook_id))

    @content_call(_content_sources)
    async def create_chatbook(
        self,
        *,
        name: str,
        description: str = "",
        file_path: str | Path | None = None,
        tags: list[Any] | None = None,
        categories: list[Any] | None = None,
        metadata: dict[str, Any] | None = None,
        provenance_owner_request: CitationArtifactOwnerRequest | None = None,
        copy_operation_key: str | None = None,
        **extra: Any,
    ) -> dict[str, Any]:
        with self._registry_lock:
            registry = self._load_registry()
            chatbook_id = int(registry["next_id"])
            now = self._utc_now()
            record = {
                "id": str(chatbook_id),
                "chatbook_id": chatbook_id,
                "name": str(name),
                "description": str(description or ""),
                "file_path": str(file_path) if file_path is not None else None,
                "tags": self._coerce_string_list(tags),
                "categories": self._coerce_string_list(categories),
                "metadata": self._coerce_metadata(metadata),
                "created_at": now,
                "updated_at": now,
                "artifact_revision": 1,
            }
            if extra:
                record["metadata"].update(
                    self._coerce_metadata(
                        {key: value for key, value in extra.items() if value is not None}
                    )
                )
            if copy_operation_key is not None:
                if (
                    not re.fullmatch(r"[a-f0-9]{64}", copy_operation_key)
                    or provenance_owner_request is not None
                ):
                    raise ValueError("Copy requires a canonical artifact operation key")
                previous = next(
                    (row for row in registry["records"] if row.get("research_copy_key") == copy_operation_key), None
                )
                if previous is not None:
                    fields = ("name", "description", "file_path", "tags", "categories", "metadata")
                    if any(previous.get(field) != record[field] for field in fields):
                        conflict = ChatbookRevisionConflict("The saved Copy artifact changed")
                        conflict.chatbook_id = previous["chatbook_id"]
                        raise conflict
                    return self._record_copy(previous)
                record["research_copy_key"] = copy_operation_key
            coordinator = self._citation_ownership_coordinator
            if (
                provenance_owner_request is not None
                and coordinator is not None
                and coordinator.writes_enabled
            ):
                operation = self._prepare_optional_link(
                    coordinator,
                    provenance_owner_request,
                    artifact_id=str(chatbook_id),
                    artifact_revision=1,
                    artifact_body=self._canonical_artifact_body(record),
                )
                if operation is not None:
                    self._append_provenance_operation(registry, operation)
                    record["provenance_owner"] = operation.binding.model_dump(
                        mode="json"
                    )
            registry["records"].append(record)
            registry["next_id"] = chatbook_id + 1
            self._save_registry(registry)
        return self._record_copy(record)

    @content_call(_content_sources)
    async def update_chatbook(
        self,
        chatbook_id: int | str,
        *,
        provenance_owner_request: CitationArtifactOwnerRequest | None = None,
        expected_revision: int | None = None,
        **fields: Any,
    ) -> dict[str, Any]:
        with self._registry_lock:
            registry = self._load_registry()
            record = self._find_record(registry, chatbook_id)
            self._check_revision(record, expected_revision)
            research_artifact = record["metadata"].get("artifact_source") in {
                "research",
                "research_import",
            }
            coordinator = self._citation_ownership_coordinator
            previous_binding = self._record_owner_binding(record)
            if previous_binding is not None:
                self._append_unlink_or_defer(
                    registry,
                    previous_binding,
                    record=record,
                    coordinator=coordinator,
                )
            if "name" in fields:
                record["name"] = str(fields["name"])
            if "description" in fields:
                record["description"] = str(fields["description"] or "")
            if "file_path" in fields:
                record.pop("__chatbook_archive_reference", None)
                file_path = fields["file_path"]
                record["file_path"] = str(file_path) if file_path is not None else None
            if "tags" in fields:
                record["tags"] = self._coerce_string_list(fields["tags"])
            if "categories" in fields:
                record["categories"] = self._coerce_string_list(fields["categories"])
            if "metadata" in fields:
                record["metadata"] = self._coerce_metadata(fields["metadata"])
            can_link = (
                provenance_owner_request is not None
                and coordinator is not None
                and coordinator.writes_enabled
                and coordinator.artifact_binding_verification_available
            )
            if previous_binding is not None or can_link or research_artifact:
                next_revision = int(record.get("artifact_revision") or 0) + 1
                record["artifact_revision"] = next_revision
                record.pop("provenance_owner", None)
            record["updated_at"] = self._utc_now()
            if previous_binding is not None or can_link:
                link = (
                    self._prepare_optional_link(
                        coordinator,
                        provenance_owner_request,
                        artifact_id=str(record.get("chatbook_id") or record.get("id")),
                        artifact_revision=next_revision,
                        artifact_body=self._canonical_artifact_body(record),
                    )
                    if can_link
                    else None
                )
                if link is not None:
                    self._append_provenance_operation(registry, link)
                    record["provenance_owner"] = link.binding.model_dump(mode="json")
            self._save_registry(registry)
        return self._record_copy(record)

    @content_call(_content_sources)
    async def delete_chatbook(
        self, chatbook_id: int | str, *, expected_revision: int | None = None,
    ) -> bool:
        with self._registry_lock:
            registry = self._load_registry()
            wanted = str(chatbook_id)
            record = self._find_record(registry, chatbook_id)
            self._check_revision(record, expected_revision)
            binding = self._record_owner_binding(record)
            coordinator = self._citation_ownership_coordinator
            if binding is not None:
                self._append_unlink_or_defer(
                    registry,
                    binding,
                    record=record,
                    coordinator=coordinator,
                )
            remaining = [
                record
                for record in registry["records"]
                if str(record.get("chatbook_id")) != wanted
                and str(record.get("id")) != wanted
            ]
            if len(remaining) == len(registry["records"]):
                raise KeyError(f"Local chatbook not found: {chatbook_id}")
            registry["records"] = remaining
            self._save_registry(registry)
        return True

    def _append_unlink_or_defer(
        self,
        registry: dict[str, Any],
        binding: ArtifactOwnerBinding,
        *,
        record: dict[str, Any],
        coordinator: CitationArtifactOwnershipCoordinator | None,
    ) -> None:
        if (
            coordinator is None
            or not coordinator.writes_enabled
            or not coordinator.artifact_binding_verification_available
        ):
            self._append_deferred_unlink(registry, binding)
            return
        coordinator.verify_artifact_binding(
            binding,
            artifact_body=self._canonical_artifact_body(record),
        )
        self._append_provenance_operation(
            registry,
            coordinator.prepare_unlink_operation(binding),
        )

    @staticmethod
    def _check_revision(record: dict[str, Any], expected_revision: int | None) -> None:
        if expected_revision is not None and (
            type(expected_revision) is not int or record.get("artifact_revision") != expected_revision
        ):
            raise ChatbookRevisionConflict("The artifact changed. Reload it and try again.")

    @staticmethod
    def _prepare_optional_link(
        coordinator: CitationArtifactOwnershipCoordinator,
        request: CitationArtifactOwnerRequest,
        *,
        artifact_id: str,
        artifact_revision: int,
        artifact_body: str,
    ) -> ArtifactOwnerOperation | None:
        try:
            return coordinator.prepare_link_operation(
                request,
                artifact_id=artifact_id,
                artifact_revision=artifact_revision,
                artifact_body=artifact_body,
            )
        except CitationPersistenceUnavailable as exc:
            if exc.reason_code in _STALE_OWNER_REQUEST_REASONS:
                return None
            raise

    @staticmethod
    def _record_owner_binding(
        record: dict[str, Any],
    ) -> ArtifactOwnerBinding | None:
        raw = record.get("provenance_owner")
        if raw is None:
            return None
        return ArtifactOwnerBinding.model_validate_json(
            json.dumps(raw),
            strict=True,
        )

    @staticmethod
    def _append_provenance_operation(
        registry: dict[str, Any],
        operation: ArtifactOwnerOperation,
    ) -> None:
        outbox = registry["provenance_outbox"]
        for existing in outbox:
            if existing["operation_id"] == operation.operation_id:
                current = ArtifactOwnerOperation.model_validate_json(
                    json.dumps(existing),
                    strict=True,
                )
                if (
                    current.operation_kind is not operation.operation_kind
                    or current.binding != operation.binding
                ):
                    raise ValueError("provenance operation identity conflict")
                return
        if len(outbox) >= ARTIFACT_PROVENANCE_OUTBOX_MAX_ENTRIES:
            raise ValueError("local chatbook provenance_outbox is full")
        outbox.append(operation.model_dump(mode="json"))

    @staticmethod
    def _append_deferred_unlink(
        registry: dict[str, Any],
        binding: ArtifactOwnerBinding,
    ) -> None:
        tombstone = DeferredArtifactOwnerUnlink(
            tombstone_id=binding.binding_id,
            binding=binding,
            created_at=datetime.now(UTC),
        )
        outbox = registry["provenance_outbox"]
        for existing in outbox:
            if (
                existing.get("entry_kind") == "deferred_unlink"
                and existing.get("tombstone_id") == tombstone.tombstone_id
            ):
                current = DeferredArtifactOwnerUnlink.model_validate_json(
                    json.dumps(existing),
                    strict=True,
                )
                if current.binding != binding:
                    raise ValueError("deferred unlink identity conflict")
                return
        if len(outbox) >= ARTIFACT_PROVENANCE_OUTBOX_MAX_ENTRIES:
            raise ValueError("local chatbook provenance_outbox is full")
        outbox.append(tombstone.model_dump(mode="json"))

    @content_call(_content_sources)
    def list_provenance_outbox(
        self,
        *,
        limit: int,
        advance_cursor: bool = False,
    ) -> list[ArtifactOwnerOperation]:
        """Read a bounded copy of the durable cross-store outbox."""

        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 1 <= limit <= ARTIFACT_PROVENANCE_OUTBOX_MAX_ENTRIES
        ):
            raise ValueError("provenance outbox limit is invalid")
        with self._registry_lock:
            registry = self._load_registry()
            indexed_operations = [
                (
                    index,
                    ArtifactOwnerOperation.model_validate_json(
                        json.dumps(item),
                        strict=True,
                    ),
                )
                for index, item in enumerate(registry["provenance_outbox"])
                if item.get("entry_kind") != "deferred_unlink"
            ]
            if not indexed_operations:
                return []
            if not advance_cursor:
                return [operation for _index, operation in indexed_operations[:limit]]
            pending_links = {
                operation.binding
                for _index, operation in indexed_operations
                if operation.operation_kind.value == "link"
            }
            eligible = [
                (index, operation)
                for index, operation in indexed_operations
                if operation.operation_kind.value != "unlink"
                or operation.binding not in pending_links
            ]
            cursor = registry["provenance_reconcile_cursor"] % len(
                registry["provenance_outbox"]
            )
            eligible.sort(
                key=lambda item: (
                    item[0] < cursor,
                    (item[0] - cursor) % len(registry["provenance_outbox"]),
                )
            )
            selected = eligible[:limit]
            if selected:
                registry["provenance_reconcile_cursor"] = (selected[-1][0] + 1) % len(
                    registry["provenance_outbox"]
                )
                self._save_registry(registry)
            operations: list[ArtifactOwnerOperation] = []
            for _index, operation in selected:
                operations.append(operation)
            return operations

    @content_call(_content_sources)
    def materialize_deferred_provenance_unlinks(
        self,
        coordinator: CitationArtifactOwnershipCoordinator,
        *,
        limit: int,
    ) -> None:
        """Replace deferred signed bindings with stable unlink operations."""

        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 1 <= limit <= ARTIFACT_PROVENANCE_OUTBOX_MAX_ENTRIES
        ):
            raise ValueError("deferred provenance limit is invalid")
        with self._registry_lock:
            registry = self._load_registry()
            outbox = registry["provenance_outbox"]
            if not outbox:
                return
            changed = False
            operation_ids = {
                item["operation_id"]
                for item in outbox
                if item.get("entry_kind") != "deferred_unlink"
            }
            cursor = registry["provenance_reconcile_cursor"] % len(outbox)
            attempted = 0
            scanned = 0
            scan_limit = len(outbox)
            while attempted < limit and scanned < scan_limit:
                item = outbox[cursor]
                scanned += 1
                if item.get("entry_kind") != "deferred_unlink":
                    cursor = (cursor + 1) % len(outbox)
                    continue
                deferred = DeferredArtifactOwnerUnlink.model_validate_json(
                    json.dumps(item),
                    strict=True,
                )
                try:
                    operation = coordinator.prepare_unlink_operation(deferred.binding)
                except CitationPersistenceUnavailable as exc:
                    reason = (
                        exc.reason_code
                        if _SAFE_PROVENANCE_ERROR.fullmatch(exc.reason_code)
                        else "artifact_reconciliation_failed"
                    )
                    outbox[cursor] = deferred.model_copy(
                        update={"error_code": reason}
                    ).model_dump(mode="json")
                    cursor = (cursor + 1) % len(outbox)
                else:
                    if operation.operation_id in operation_ids:
                        outbox.pop(cursor)
                        if not outbox:
                            registry["provenance_reconcile_cursor"] = 0
                            changed = True
                            break
                        cursor %= len(outbox)
                    else:
                        outbox[cursor] = operation.model_dump(mode="json")
                        operation_ids.add(operation.operation_id)
                        cursor = (cursor + 1) % len(outbox)
                changed = True
                attempted += 1
                registry["provenance_reconcile_cursor"] = cursor
            if changed:
                registry["provenance_outbox"] = outbox
                self._save_registry(registry)

    @content_call(_content_sources)
    def list_provenance_barrier_trace_ids(self, *, limit: int) -> tuple[str, ...]:
        """Return bounded barriers from normal and deferred outbox entries."""

        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 1 <= limit <= ARTIFACT_PROVENANCE_OUTBOX_MAX_ENTRIES
        ):
            raise ValueError("provenance barrier limit is invalid")
        with self._registry_lock:
            registry = self._load_registry()
            trace_ids: list[str] = []
            for item in registry["provenance_outbox"][:limit]:
                if item.get("entry_kind") == "deferred_unlink":
                    entry = DeferredArtifactOwnerUnlink.model_validate_json(
                        json.dumps(item),
                        strict=True,
                    )
                else:
                    entry = ArtifactOwnerOperation.model_validate_json(
                        json.dumps(item),
                        strict=True,
                    )
                trace_ids.append(entry.binding.trace_id)
            return tuple(trace_ids)

    @content_call(_content_sources)
    def validate_provenance_operation(
        self,
        operation: ArtifactOwnerOperation,
        coordinator: CitationArtifactOwnershipCoordinator,
    ) -> None:
        """Verify persisted operation and link-body integrity under registry lock."""

        with self._registry_lock:
            registry = self._load_registry()
            persisted = next(
                (
                    ArtifactOwnerOperation.model_validate_json(
                        json.dumps(item),
                        strict=True,
                    )
                    for item in registry["provenance_outbox"]
                    if item.get("entry_kind") != "deferred_unlink"
                    and item.get("operation_id") == operation.operation_id
                ),
                None,
            )
            if persisted != operation:
                raise CitationPersistenceUnavailable("artifact_operation_invalid")
            if operation.operation_kind.value != "link":
                return
            record = next(
                (
                    candidate
                    for candidate in registry["records"]
                    if candidate.get("provenance_owner")
                    == operation.binding.model_dump(mode="json")
                ),
                None,
            )
            if record is not None:
                coordinator.verify_artifact_binding(
                    operation.binding,
                    artifact_body=self._canonical_artifact_body(record),
                )
                return
            has_signed_unlink = any(
                item.get("entry_kind") != "deferred_unlink"
                and item.get("operation_kind") == "unlink"
                and item.get("binding") == operation.binding.model_dump(mode="json")
                for item in registry["provenance_outbox"]
            )
            if not has_signed_unlink:
                raise CitationPersistenceUnavailable("artifact_body_integrity_invalid")

    @content_call(_content_sources)
    def mark_provenance_operation_acknowledged(self, operation_id: str) -> None:
        """Durably record trace-side application before release."""

        with self._registry_lock:
            registry = self._load_registry()
            for index, item in enumerate(registry["provenance_outbox"]):
                if item.get("entry_kind") == "deferred_unlink":
                    continue
                operation = ArtifactOwnerOperation.model_validate_json(
                    json.dumps(item),
                    strict=True,
                )
                if operation.operation_id != operation_id:
                    continue
                if operation.state is ArtifactOwnerOutboxState.ACKNOWLEDGED:
                    return
                registry["provenance_outbox"][index] = operation.model_copy(
                    update={
                        "state": ArtifactOwnerOutboxState.ACKNOWLEDGED,
                        "acknowledged_at": datetime.now(UTC),
                        "error_code": None,
                    }
                ).model_dump(mode="json")
                self._save_registry(registry)
                return
            raise KeyError(f"Unknown provenance operation: {operation_id}")

    @content_call(_content_sources)
    def prune_provenance_operation(self, operation_id: str) -> None:
        """Remove only an artifact-acknowledged, trace-finalized entry."""

        with self._registry_lock:
            registry = self._load_registry()
            kept = []
            found = False
            for item in registry["provenance_outbox"]:
                if item.get("entry_kind") == "deferred_unlink":
                    kept.append(item)
                    continue
                operation = ArtifactOwnerOperation.model_validate_json(
                    json.dumps(item),
                    strict=True,
                )
                if operation.operation_id != operation_id:
                    kept.append(item)
                    continue
                found = True
                if operation.state is not ArtifactOwnerOutboxState.ACKNOWLEDGED:
                    raise ValueError("pending provenance operation cannot be pruned")
            if not found:
                return
            registry["provenance_outbox"] = kept
            self._save_registry(registry)

    @content_call(_content_sources)
    def record_provenance_operation_failure(
        self,
        operation_id: str,
        reason_code: str,
    ) -> None:
        """Persist only one bounded sanitized reason code."""

        bounded_reason = str(reason_code)
        if _SAFE_PROVENANCE_ERROR.fullmatch(bounded_reason) is None:
            bounded_reason = "artifact_reconciliation_failed"
        with self._registry_lock:
            registry = self._load_registry()
            for index, item in enumerate(registry["provenance_outbox"]):
                if item.get("entry_kind") == "deferred_unlink":
                    continue
                operation = ArtifactOwnerOperation.model_validate_json(
                    json.dumps(item),
                    strict=True,
                )
                if operation.operation_id != operation_id:
                    continue
                registry["provenance_outbox"][index] = operation.model_copy(
                    update={"error_code": bounded_reason}
                ).model_dump(mode="json")
                self._save_registry(registry)
                return

    @content_call(_content_sources)
    async def export_chatbook(
        self,
        request_data: Any,
        *,
        progress_callback: Callable[[Any], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        payload = self._as_dict(request_data)
        output_path = payload.pop("output_path", None)
        if output_path is None:
            raise ValueError("output_path is required for local chatbook export.")

        creator = ChatbookCreator(self.db_paths)
        success, message, dependency_info = creator.create_chatbook(
            name=payload.get("name") or "Chatbook",
            description=payload.get("description") or "",
            content_selections=self._normalize_content_selections(
                payload.get("content_selections")
            ),
            output_path=Path(output_path),
            author=payload.get("author"),
            include_media=bool(payload.get("include_media", False)),
            media_quality=payload.get("media_quality") or "thumbnail",
            include_embeddings=bool(payload.get("include_embeddings", False)),
            tags=payload.get("tags") or [],
            categories=payload.get("categories") or [],
            progress_callback=progress_callback,
            cancel_check=cancel_check,
        )
        cancelled = (
            bool(dependency_info.get("cancelled", False))
            if isinstance(dependency_info, dict)
            else False
        )
        return {
            "success": success,
            "message": message,
            "path": str(output_path),
            "dependency_info": dependency_info,
            "archive_version": (
                dependency_info.get("archive_version")
                if isinstance(dependency_info, dict)
                else None
            ),
            "canvas_included": (
                bool(dependency_info.get("canvas_included", False))
                if isinstance(dependency_info, dict)
                else False
            ),
            "name": payload.get("name") or Path(output_path).stem,
            "cancelled": cancelled,
        }

    @content_call(_content_sources)
    async def import_chatbook(
        self, chatbook_file_path: str | Path, request_data: Any
    ) -> dict[str, Any]:
        # Deferred import: avoid module-scope tldw_api schema import (task-285 phase 2).
        from tldw_chatbook.tldw_api.prompt_chatbook_schemas import ChatbookImportRequest

        payload = self._as_dict(request_data)
        conflict_value = payload.get(
            "conflict_resolution", ChatbookImportRequest().conflict_resolution
        )
        from .conflict_resolver import ConflictResolution

        conflict_resolution = ConflictResolution(str(conflict_value))
        importer = ChatbookImporter(self.db_paths)
        # No `import_embeddings` is forwarded: the local importer takes no
        # such option (it cannot write embeddings, and chatbooks contain
        # none because the exporter never writes them -- task-19868). The
        # shared ChatbookImportRequest schema keeps the field for the
        # SERVER import path, which does consume it.
        success, message = importer.import_chatbook(
            Path(chatbook_file_path),
            content_selections=self._normalize_content_selections(
                payload.get("content_selections")
            ),
            conflict_resolution=conflict_resolution,
            prefix_imported=bool(payload.get("prefix_imported", False)),
            import_media=bool(payload.get("import_media", True)),
        )
        return {
            "success": success,
            "message": message,
            "path": str(chatbook_file_path),
            "name": Path(chatbook_file_path).stem,
        }
