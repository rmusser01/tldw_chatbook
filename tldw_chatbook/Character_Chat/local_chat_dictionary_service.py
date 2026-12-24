"""Local chat dictionary adapter for the source-aware dictionary seam."""

from __future__ import annotations

import errno
import json
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from loguru import logger

from tldw_chatbook.Backup_Recovery import chat_source_participants as _chat_sources
from . import Chat_Dictionary_Lib as cdl
from .Chat_Dictionary_Lib import _coerce_bool


_ENTRY_ID_RE = re.compile(
    r"^local:chat_dictionary_entry:(?P<dictionary_id>\d+):(?P<index>\d+)$"
)


def _payload(value: Any, *, exclude_none: bool = True) -> dict[str, Any]:
    if hasattr(value, "model_dump"):
        return value.model_dump(
            exclude_none=exclude_none, exclude_unset=True, mode="json"
        )
    return dict(value or {})


def _entry_from_payload(value: Any) -> cdl.ChatDictionary:
    data = _payload(value)
    pattern = data.get("pattern", data.get("key", ""))
    if data.get("type") == "regex" and not str(pattern).startswith("/"):
        pattern = f"/{pattern}/"
    replacement = data.get("replacement", data.get("content", ""))
    probability = data.get("probability", 1.0)
    if isinstance(probability, float) and probability <= 1:
        probability = int(probability * 100)
    return cdl.ChatDictionary(
        key=str(pattern),
        content=str(replacement),
        probability=int(probability),
        group=data.get("group"),
        timed_effects=data.get("timed_effects"),
        max_replacements=int(data.get("max_replacements", 1) or 1),
        enabled=data.get("enabled", True),
        case_sensitive=data.get("case_sensitive", False),
        priority=data.get("priority", 0),
    )


def _entry_to_response(
    entry: cdl.ChatDictionary, *, dictionary_id: int, index: int
) -> dict[str, Any]:
    entry_type = "regex" if entry.is_regex else "literal"
    return {
        "id": f"local:chat_dictionary_entry:{dictionary_id}:{index}",
        "dictionary_id": dictionary_id,
        "index": index,
        "pattern": entry.raw_key,
        "replacement": entry.content,
        "probability": entry.probability / 100,
        "group": entry.group,
        "timed_effects": entry.timed_effects,
        "max_replacements": entry.max_replacements,
        "type": entry_type,
        "enabled": entry.enabled,
        "case_sensitive": entry.case_sensitive,
        "priority": entry.priority,
        "source": "local",
    }


def _parse_entry_id(entry_id: str) -> tuple[int, int]:
    match = _ENTRY_ID_RE.match(str(entry_id))
    if match is None:
        raise ValueError(
            "Local chat dictionary entry ids must use local:chat_dictionary_entry:<dictionary_id>:<index>."
        )
    return int(match.group("dictionary_id")), int(match.group("index"))


def _parse_markdown_entries(content: str) -> list[cdl.ChatDictionary]:
    entries: list[cdl.ChatDictionary] = []
    current_key: str | None = None
    current_lines: list[str] = []
    key_pattern = re.compile(r"^\s*([^:\n]+?)\s*:(.*)$")
    terminator = re.compile(r"^\s*---@@@---\s*$")

    def flush_current() -> None:
        nonlocal current_key, current_lines
        if current_key is None:
            return
        entries.append(
            cdl.ChatDictionary(
                key=current_key, content="\n".join(current_lines).strip()
            )
        )
        current_key = None
        current_lines = []

    for raw_line in str(content or "").splitlines():
        if terminator.match(raw_line):
            flush_current()
            continue
        match = key_pattern.match(raw_line)
        if match:
            flush_current()
            key = match.group(1).strip()
            value = match.group(2).strip()
            if value == "|":
                current_key = key
                current_lines = []
            else:
                entries.append(cdl.ChatDictionary(key=key, content=value))
            continue
        if current_key is not None:
            current_lines.append(raw_line)

    flush_current()
    return entries


def statistics_from_record(
    record: Mapping[str, Any], *, dictionary_id: int | None = None
) -> dict[str, Any]:
    """Derive the ``get_statistics`` payload from an already-loaded record.

    Byte-for-byte the payload
    :meth:`LocalChatDictionaryService.get_statistics` returns, computed
    without a second full load of the same row. Accepts either a raw
    ``load_chat_dictionary`` record (entries are ``ChatDictionary`` objects)
    or a normalized service record (entries are dicts) -- only the entry
    COUNT and the enabled flag are read, and both shapes agree on those.
    An explicit ``entry_count`` wins over ``len(entries)`` for the same reason
    it does in ``_normalize_dictionary``: a list ROW carries the cheap SQL
    count without materializing entries.

    Args:
        record: The loaded dictionary record.
        dictionary_id: The id to report. Defaults to the record's own ``id``.

    Returns:
        ``{"dictionary_id", "entry_count", "enabled", "source": "local"}``.
    """
    resolved_id = int(record["id"] if dictionary_id is None else dictionary_id)
    entry_count = record.get("entry_count")
    return {
        "dictionary_id": resolved_id,
        "entry_count": int(entry_count)
        if entry_count is not None
        else len(record.get("entries") or []),
        "enabled": bool(record.get("enabled")),
        "source": "local",
    }


def _entries_payload(entries: list[Any]) -> list[dict[str, Any]]:
    payloads: list[dict[str, Any]] = []
    for entry in entries:
        if hasattr(entry, "to_dict"):
            payloads.append(entry.to_dict())
        elif isinstance(entry, Mapping):
            payloads.append(dict(entry))
    return payloads


class LocalChatDictionaryService:
    """Wrap local chat dictionary storage behind server-shaped methods."""

    def __init__(self, db: Any, *, history_store_path: str | Path | None = None):
        self.db = db
        self.history_store_path = (
            Path(history_store_path).expanduser()
            if history_store_path is not None
            else None
        )
        # The in-memory history and its JSON sidecar are shared mutable state,
        # and since task-15469 the scope service runs these methods on
        # `asyncio.to_thread` workers -- they are no longer serialized by the
        # event loop. Two threads recording history would interleave appends to
        # the same bucket list AND race on the single `<sidecar>.tmp` write +
        # replace, which can publish a half-written file. Every mutate+persist
        # and every read snapshot is taken under this lock.
        #
        # RLock, not Lock: `_ensure_history_baseline` holds it across
        # `_record_history`. Held across `get_dictionary()`'s DB read in that
        # one path, which cannot deadlock -- no caller holds an open DB
        # transaction while acquiring this lock (every `_record_history` call
        # site runs after its DB write has committed), so there is no lock
        # ordering cycle to close.
        self._history_lock = threading.RLock()
        self._history: dict[str, dict[str, list[dict[str, Any]]]] = {}
        #: The file is behind ``_history``: its last write failed.
        self._history_unwritten = False
        self._load_history()

    @_chat_sources.guarded
    def _require_db(self) -> Any:
        if self.db is None:
            raise ValueError("Local chat dictionary backend is unavailable.")
        return self.db

    @property
    def generation(self) -> int:
        """Monotonic dictionary-store generation (ADR-221); 0 until the first
        successful write.

        Reads the shared per-db counter (``cdl.dictionary_store_generation``)
        so the service, the lib's write functions and the send path all agree;
        every successful dictionary write — row CRUD via :mod:`Chat_Dictionary_Lib`
        and this service's conversation-attachment / character-embedded-snapshot
        writes — bumps it. Failed writes and reads never bump. In-memory cell
        read only; deliberately not a guarded DB operation."""
        if self.db is None:
            raise ValueError("Local chat dictionary backend is unavailable.")
        return cdl.dictionary_store_generation(self.db)

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    @_chat_sources.guarded
    def _load_history(self) -> None:
        if self.history_store_path is None or not self.history_store_path.exists():
            return
        try:
            payload = json.loads(_chat_sources.read_text(self))
        except (OSError, json.JSONDecodeError):
            with self._history_lock:
                self._history = {}
            return
        dictionaries = (
            payload.get("dictionaries", payload) if isinstance(payload, dict) else {}
        )
        with self._history_lock:
            if not isinstance(dictionaries, dict):
                self._history = {}
                return
            self._history = {}
            for dictionary_id, bucket in dictionaries.items():
                if not isinstance(bucket, dict):
                    continue
                activity = bucket.get("activity", [])
                versions = bucket.get("versions", [])
                self._history[str(dictionary_id)] = {
                    "activity": [
                        dict(item) for item in activity if isinstance(item, dict)
                    ]
                    if isinstance(activity, list)
                    else [],
                    "versions": [
                        dict(item) for item in versions if isinstance(item, dict)
                    ]
                    if isinstance(versions, list)
                    else [],
                }

    @_chat_sources.guarded
    def _persist_history(self) -> None:
        """Rewrite the history sidecar. Callers must hold ``_history_lock``.

        The temp path is a single fixed name, so two unserialized writers would
        interleave their `write_text` + `replace` and could publish a
        half-written file.
        """
        if self.history_store_path is None:
            return
        _chat_sources.write_text(
            self,
            json.dumps({"dictionaries": self._history}, indent=2, sort_keys=True, default=str),
        )
        self._history_unwritten = False

    @_chat_sources.guarded
    def _history_bucket(self, dictionary_id: int) -> dict[str, list[dict[str, Any]]]:
        """Return (creating if needed) one dictionary's history bucket.

        Callers must hold ``_history_lock`` -- both the create-if-missing and
        every use of the returned lists are shared mutable state.
        """
        key = str(int(dictionary_id))
        if key not in self._history:
            self._history[key] = {"activity": [], "versions": []}
        return self._history[key]

    @staticmethod
    def _dictionary_snapshot(record: Mapping[str, Any]) -> dict[str, Any]:
        dictionary_id = int(record["id"])
        return {
            "id": dictionary_id,
            "name": record.get("name"),
            "description": record.get("description"),
            "content": record.get("content"),
            "entries": _entries_payload(list(record.get("entries") or [])),
            "strategy": record.get("strategy"),
            "max_tokens": record.get("max_tokens"),
            "enabled": bool(record.get("enabled", True)),
            "created_at": record.get("created_at"),
            "last_modified": record.get("last_modified"),
            "version": int(record.get("version", 1) or 1),
            "source": "local",
        }

    @_chat_sources.guarded
    def _record_history(
        self, dictionary_id: int, action: str, record: Mapping[str, Any]
    ) -> None:
        snapshot = self._dictionary_snapshot(record)
        with self._history_lock:
            bucket = self._history_bucket(dictionary_id)
            now = self._now()
            revision = int(snapshot.get("version", 1) or 1)
            bucket["activity"].append(
                {
                    "id": f"local:chat_dictionary_activity:{int(dictionary_id)}:{len(bucket['activity']) + 1}",
                    "dictionary_id": int(dictionary_id),
                    "action": action,
                    "revision": revision,
                    "created_at": now,
                    "source": "local",
                }
            )
            existing_index = next(
                (
                    index
                    for index, item in enumerate(bucket["versions"])
                    if int(item.get("revision", -1)) == revision
                ),
                None,
            )
            version_record = {
                "dictionary_id": int(dictionary_id),
                "revision": revision,
                "action": action,
                "name": snapshot.get("name"),
                "created_at": now,
                "snapshot": snapshot,
                "source": "local",
            }
            if existing_index is None:
                bucket["versions"].append(version_record)
            else:
                bucket["versions"][existing_index] = version_record
            try:
                self._persist_history()
            except OSError as exc:
                # A change is already stored: a caller told otherwise would
                # store it again. The next write publishes this history.
                _chat_sources.keep_unpublished(self, exc)
                self._history_unwritten = True
                logger.warning(
                    "Chat dictionary history kept in memory only; its file was not "
                    "written: {} {}",
                    type(exc).__name__,
                    errno.errorcode.get(exc.errno or 0, ""),
                )

    @_chat_sources.guarded
    def _ensure_history_baseline(
        self, dictionary_id: int, record: Mapping[str, Any] | None = None
    ) -> None:
        """Seed the version history with a baseline snapshot if it has none.

        Args:
            dictionary_id: The dictionary to seed.
            record: An already-loaded record for it, when the caller has one.
                Passing it avoids a redundant full load of the same row
                (task-15469); it is used only when a baseline is actually
                missing.
        """
        with self._history_lock:
            bucket = self._history_bucket(dictionary_id)
            if bucket["versions"]:
                return
            if record is None:
                record = self.get_dictionary(int(dictionary_id))
            if record is not None:
                self._record_history(int(dictionary_id), "baseline", record)

    @_chat_sources.guarded
    def _normalize_dictionary(
        self, record: dict[str, Any] | None
    ) -> dict[str, Any] | None:
        if record is None:
            return None
        normalized = dict(record)
        dictionary_id = int(normalized["id"])
        normalized["source"] = "local"
        normalized["is_active"] = bool(normalized.get("enabled", True))
        normalized["default_token_budget"] = normalized.get("max_tokens")
        raw_entries = normalized.get("entries") or []
        # list_chat_dictionaries() supplies entry_count directly (cheap SQL
        # count) without materializing entries; get/load paths populate
        # entries in full, so derive the count from them when absent.
        entry_count = normalized.get("entry_count")
        normalized["entries"] = [
            _entry_to_response(entry, dictionary_id=dictionary_id, index=index)
            for index, entry in enumerate(raw_entries)
        ]
        normalized["entry_count"] = (
            int(entry_count) if entry_count is not None else len(normalized["entries"])
        )
        return normalized

    @_chat_sources.guarded
    def _load_required_dictionary(self, dictionary_id: int) -> dict[str, Any]:
        record = cdl.load_chat_dictionary(self._require_db(), int(dictionary_id))
        if record is None:
            raise ValueError(f"Local chat dictionary '{dictionary_id}' was not found.")
        return record

    @staticmethod
    def _dictionary_update_payload(request_data: Any) -> dict[str, Any]:
        payload = _payload(request_data, exclude_none=False)
        updates: dict[str, Any] = {}
        for key in ("name", "description", "content", "strategy"):
            if key in payload:
                updates[key] = payload[key]
        if "default_token_budget" in payload:
            updates["max_tokens"] = payload["default_token_budget"]
        if "max_tokens" in payload:
            updates["max_tokens"] = payload["max_tokens"]
        if "is_active" in payload:
            updates["enabled"] = payload["is_active"]
        if "enabled" in payload:
            updates["enabled"] = payload["enabled"]
        if "entries" in payload:
            updates["entries"] = [
                _entry_from_payload(entry) for entry in payload["entries"] or []
            ]
        return updates

    @_chat_sources.guarded
    def list_dictionaries(
        self,
        *,
        include_inactive: bool = False,
        include_usage: bool = False,
        query: str = "",
        limit: int = 1000,
        offset: int = 0,
        with_counts: bool = False,
        sort_key: str | None = None,
    ) -> dict[str, Any]:
        """Read one name-ordered page, optionally with exact catalog counts."""
        db = self._require_db()
        limit = max(0, min(limit, 1000))
        counts = {}
        with db.transaction() as cursor:
            if with_counts:
                where = (
                    "WHERE deleted = 0"
                    if include_inactive
                    else "WHERE deleted = 0 AND enabled = 1"
                )
                match = (
                    "COALESCE(SUM(instr(tldw_dictionary_lower(name), ?) > 0), 0)"
                    if query
                    else "COUNT(*)"
                )
                total, matched, enabled = cursor.execute(
                    f"SELECT COUNT(*), {match}, COALESCE(SUM(enabled != 0), 0) FROM chat_dictionaries {where}",
                    (query.lower(),) if query else (),
                ).fetchone()
                counts = {"total": total, "matched": matched, "enabled_count": enabled}
            records = (
                cdl.list_chat_dictionaries(
                    db,
                    limit=limit,
                    offset=max(0, offset),
                    include_disabled=include_inactive,
                    name_query=query,
                    sort_key=sort_key,
                    raise_on_error=True,
                )
                if limit
                else []
            )
        dictionaries = []
        for record in records:
            normalized = self._normalize_dictionary(record)
            if normalized is None:
                continue
            if include_usage:
                conversation_count = len(
                    self.list_dictionary_conversations(normalized["id"])[
                        "conversations"
                    ]
                )
                normalized.setdefault(
                    "usage", {"conversation_count": conversation_count}
                )
            dictionaries.append(normalized)
        result: dict[str, Any] = {
            "dictionaries": dictionaries,
            "source": "local",
            **counts,
        }
        if sort_key in cdl._DICTIONARY_SORT_CLAUSES:
            result["sorted_by"] = sort_key
        return result

    @_chat_sources.guarded
    def create_dictionary(self, request_data: Any) -> dict[str, Any]:
        payload = _payload(request_data)
        dictionary_id = cdl.save_chat_dictionary(
            self._require_db(),
            name=payload["name"],
            description=payload.get("description") or "",
            content=payload.get("content"),
            entries=[
                _entry_from_payload(entry) for entry in payload.get("entries") or []
            ],
            max_tokens=int(
                payload.get("default_token_budget") or payload.get("max_tokens") or 1000
            ),
            enabled=bool(payload.get("is_active", payload.get("enabled", True))),
        )
        if dictionary_id is None:
            raise ValueError("Local chat dictionary could not be created.")
        record = self.get_dictionary(int(dictionary_id))
        if record is None:
            raise ValueError("Created local chat dictionary could not be loaded.")
        self._record_history(int(dictionary_id), "create", record)
        return record

    @_chat_sources.guarded
    def get_dictionary(self, dictionary_id: int) -> dict[str, Any] | None:
        return self._normalize_dictionary(
            cdl.load_chat_dictionary(self._require_db(), int(dictionary_id))
        )

    @_chat_sources.guarded
    def update_dictionary(
        self,
        dictionary_id: int,
        request_data: Any,
        *,
        expected_version: int | None = None,
    ) -> dict[str, Any]:
        updates = self._dictionary_update_payload(request_data)
        updated = cdl.update_chat_dictionary(
            self._require_db(),
            int(dictionary_id),
            expected_version=expected_version,
            **updates,
        )
        if not updated:
            raise ValueError(
                f"Local chat dictionary '{dictionary_id}' could not be updated."
            )
        record = self.get_dictionary(int(dictionary_id))
        if record is None:
            raise ValueError(
                f"Local chat dictionary '{dictionary_id}' could not be loaded after update."
            )
        self._record_history(int(dictionary_id), "update", record)
        return record

    @_chat_sources.guarded
    def delete_dictionary(
        self,
        dictionary_id: int,
        *,
        expected_version: int | None = None,
        hard_delete: bool = False,
    ) -> dict[str, Any]:
        if hard_delete:
            raise ValueError("Local chat dictionaries support soft delete only.")
        record = self._load_required_dictionary(int(dictionary_id))
        deleted = cdl.delete_chat_dictionary(
            self._require_db(), int(dictionary_id), expected_version=expected_version
        )
        if not deleted:
            raise ValueError(
                f"Local chat dictionary '{dictionary_id}' could not be deleted."
            )
        record["deleted"] = True
        record["version"] = int(record.get("version", 1) or 1) + 1
        self._record_history(int(dictionary_id), "delete", record)
        return {
            "status": "deleted",
            "dictionary_id": int(dictionary_id),
            "source": "local",
        }

    @_chat_sources.guarded
    def add_entry(self, dictionary_id: int, request_data: Any) -> dict[str, Any]:
        record = self._load_required_dictionary(int(dictionary_id))
        entries = list(record.get("entries") or [])
        entries.append(_entry_from_payload(request_data))
        self.update_dictionary(
            int(dictionary_id),
            {"entries": _entries_payload(entries)},
            expected_version=record.get("version"),
        )
        return _entry_to_response(
            entries[-1], dictionary_id=int(dictionary_id), index=len(entries) - 1
        )

    @_chat_sources.guarded
    def list_entries(
        self, dictionary_id: int, *, group: str | None = None
    ) -> dict[str, Any]:
        record = self._load_required_dictionary(int(dictionary_id))
        entries = []
        for index, entry in enumerate(record.get("entries") or []):
            if group is not None and entry.group != group:
                continue
            entries.append(
                _entry_to_response(entry, dictionary_id=int(dictionary_id), index=index)
            )
        return {
            "dictionary_id": int(dictionary_id),
            "entries": entries,
            "source": "local",
        }

    @_chat_sources.guarded
    def update_entry(self, entry_id: str, request_data: Any) -> dict[str, Any]:
        dictionary_id, index = _parse_entry_id(entry_id)
        record = self._load_required_dictionary(dictionary_id)
        entries = list(record.get("entries") or [])
        if index >= len(entries):
            raise ValueError(f"Local chat dictionary entry '{entry_id}' was not found.")
        current = entries[index].to_dict()
        current.update(_payload(request_data, exclude_none=False))
        entries[index] = _entry_from_payload(current)
        self.update_dictionary(
            dictionary_id,
            {"entries": _entries_payload(entries)},
            expected_version=record.get("version"),
        )
        return _entry_to_response(
            entries[index], dictionary_id=dictionary_id, index=index
        )

    @_chat_sources.guarded
    def delete_entry(self, entry_id: str) -> dict[str, Any]:
        dictionary_id, index = _parse_entry_id(entry_id)
        record = self._load_required_dictionary(dictionary_id)
        entries = list(record.get("entries") or [])
        if index >= len(entries):
            raise ValueError(f"Local chat dictionary entry '{entry_id}' was not found.")
        del entries[index]
        self.update_dictionary(
            dictionary_id,
            {"entries": _entries_payload(entries)},
            expected_version=record.get("version"),
        )
        return {"status": "deleted", "entry_id": str(entry_id), "source": "local"}

    @_chat_sources.guarded
    def reorder_entries(self, dictionary_id: int, request_data: Any) -> dict[str, Any]:
        payload = _payload(request_data)
        record = self._load_required_dictionary(int(dictionary_id))
        entries = list(record.get("entries") or [])
        selected_indexes = []
        for entry_id in payload.get("entry_ids") or []:
            parsed_dictionary_id, index = _parse_entry_id(entry_id)
            if parsed_dictionary_id != int(dictionary_id):
                raise ValueError(
                    "Local chat dictionary entry ids must belong to the dictionary being reordered."
                )
            selected_indexes.append(index)
        selected = [
            entries[index] for index in selected_indexes if index < len(entries)
        ]
        remainder = [
            entry
            for index, entry in enumerate(entries)
            if index not in set(selected_indexes)
        ]
        reordered = selected + remainder
        self.update_dictionary(
            int(dictionary_id),
            {"entries": _entries_payload(reordered)},
            expected_version=record.get("version"),
        )
        return {
            "dictionary_id": int(dictionary_id),
            "entry_ids": list(payload.get("entry_ids") or []),
            "source": "local",
        }

    @_chat_sources.guarded
    def process_text(self, request_data: Any) -> dict[str, Any]:
        payload = _payload(request_data)
        text = str(payload.get("text") or "")
        dictionary_id = payload.get("dictionary_id")
        group = payload.get("group")
        token_budget = int(payload.get("token_budget") or 5000)
        dictionaries = []
        if dictionary_id is not None:
            dictionaries.append(self._load_required_dictionary(int(dictionary_id)))
        else:
            dictionaries = [
                self._load_required_dictionary(int(item["id"]))
                for item in cdl.list_chat_dictionaries(self._require_db(), limit=1000)
            ]
        entries: list[cdl.ChatDictionary] = []
        entry_ids: list[str] = []
        strategy = "sorted_evenly"
        for dictionary in dictionaries:
            strategy = dictionary.get("strategy") or strategy
            record_id = int(dictionary.get("id") or 0)
            for stored_index, entry in enumerate(dictionary.get("entries") or []):
                if group is not None and entry.group != group:
                    continue
                entries.append(entry)
                # Append-time id tracking: input_index == len-1 at append time,
                # correct under the group filter and the all-dictionaries path.
                entry_ids.append(
                    f"local:chat_dictionary_entry:{record_id}:{stored_index}"
                )
        processed_text, diagnostics = cdl.process_user_input_with_diagnostics(
            text, entries, max_tokens=token_budget, strategy=strategy
        )
        response = {
            "text": text,
            "processed_text": processed_text,
            "dictionary_id": dictionary_id,
            "source": "local",
        }
        try:
            diagnostics_payload = diagnostics.to_dict()
            for record in diagnostics_payload.get("entries") or []:
                input_index = record.get("input_index")
                if isinstance(input_index, int) and 0 <= input_index < len(entry_ids):
                    record["entry_id"] = entry_ids[input_index]
            response["diagnostics"] = diagnostics_payload
        except Exception:
            logger.opt(exception=True).warning(
                "Chat dictionary diagnostics assembly failed; returning substitution only."
            )
        return response

    @_chat_sources.guarded
    def import_markdown(self, request_data: Any) -> dict[str, Any]:
        payload = _payload(request_data)
        dictionary_id = cdl.save_chat_dictionary(
            self._require_db(),
            name=payload["name"],
            description=payload.get("description") or "",
            content=payload.get("content") or "",
            entries=_parse_markdown_entries(payload.get("content") or ""),
            enabled=bool(payload.get("activate", True)),
        )
        if dictionary_id is None:
            raise ValueError("Local chat dictionary markdown import failed.")
        record = self.get_dictionary(int(dictionary_id))
        if record is not None:
            self._record_history(int(dictionary_id), "import", record)
        return {"dictionary_id": int(dictionary_id), "source": "local"}

    @_chat_sources.guarded
    def export_markdown(self, dictionary_id: int) -> dict[str, Any]:
        record = self._load_required_dictionary(int(dictionary_id))
        content = record.get("content")
        if not content:
            lines = []
            for entry in record.get("entries") or []:
                if "\n" in entry.content:
                    lines.extend([f"{entry.raw_key}: |", entry.content, "---@@@---"])
                else:
                    lines.append(f"{entry.raw_key}: {entry.content}")
            content = "\n".join(lines) + ("\n" if lines else "")
        return {
            "dictionary_id": int(dictionary_id),
            "name": record.get("name"),
            "content": content,
            "source": "local",
        }

    @_chat_sources.guarded
    def import_json(self, request_data: Any) -> dict[str, Any]:
        """Import a dictionary from a JSON payload, preserving the strategy field for round-trip.

        If strategy is not provided, defaults to 'sorted_evenly'.

        Args:
            request_data: The import payload; either a mapping/model with a
                ``data`` key holding the dictionary fields (name,
                description, content, entries, strategy, max_tokens,
                enabled), or those fields directly at the top level.

        Returns:
            A dict with the newly created ``dictionary_id`` and
            ``source: "local"``.

        Raises:
            ValueError: If the underlying save fails.
        """
        payload = _payload(request_data)
        data = dict(payload.get("data") or {})
        dictionary_id = cdl.save_chat_dictionary(
            self._require_db(),
            name=data.get("name") or payload.get("name") or "Imported Dictionary",
            description=data.get("description") or "",
            content=data.get("content"),
            entries=[_entry_from_payload(entry) for entry in data.get("entries") or []],
            strategy=str(data.get("strategy") or "sorted_evenly"),
            max_tokens=int(
                data.get("default_token_budget") or data.get("max_tokens") or 1000
            ),
            enabled=bool(payload.get("activate", data.get("enabled", True))),
        )
        if dictionary_id is None:
            raise ValueError("Local chat dictionary JSON import failed.")
        record = self.get_dictionary(int(dictionary_id))
        if record is not None:
            self._record_history(int(dictionary_id), "import", record)
        return {"dictionary_id": int(dictionary_id), "source": "local"}

    @_chat_sources.guarded
    def export_json(self, dictionary_id: int) -> dict[str, Any]:
        """Export a dictionary to a JSON-serializable payload for round-trip import.

        The strategy field is included to support lossless round-trips.

        Args:
            dictionary_id: The id of the dictionary to export.

        Returns:
            A dict with ``dictionary_id``, a nested ``data`` mapping holding
            all dictionary fields (name, description, content, entries,
            strategy, max_tokens, enabled, version), and ``source: "local"``.

        Raises:
            ValueError: If the dictionary does not exist.
        """
        record = self._load_required_dictionary(int(dictionary_id))
        return {
            "dictionary_id": int(dictionary_id),
            "data": {
                "name": record.get("name"),
                "description": record.get("description"),
                "content": record.get("content"),
                "entries": _entries_payload(record.get("entries") or []),
                "strategy": record.get("strategy"),
                "max_tokens": record.get("max_tokens"),
                "enabled": bool(record.get("enabled")),
                "version": record.get("version"),
            },
            "source": "local",
        }

    @_chat_sources.guarded
    def list_activity(
        self, dictionary_id: int, *, limit: int = 20, offset: int = 0
    ) -> dict[str, Any]:
        self._ensure_history_baseline(int(dictionary_id))
        with self._history_lock:
            # Snapshot under the lock: a concurrent `_record_history` appends
            # to this very list.
            activity = list(
                reversed(self._history_bucket(int(dictionary_id))["activity"])
            )
        page = activity[offset : offset + limit]
        return {
            "dictionary_id": int(dictionary_id),
            "activity": page,
            "total": len(activity),
            "limit": limit,
            "offset": offset,
            "source": "local",
        }

    @_chat_sources.guarded
    def list_versions(
        self,
        dictionary_id: int,
        *,
        limit: int = 20,
        offset: int = 0,
        record: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """List version summaries, newest first.

        Args:
            dictionary_id: The dictionary whose history to page.
            limit: Page size.
            offset: Page offset.
            record: An already-loaded record for this dictionary, when the
                caller has one. Used only to seed a missing history baseline
                without a second full load (task-15469).

        Returns:
            The page under ``versions`` plus paging fields. ``unwritten`` is
            True while the history file is missing changes held in memory.
        """
        self._ensure_history_baseline(int(dictionary_id), record)
        with self._history_lock:
            # Snapshot under the lock: a concurrent `_record_history` appends
            # to (or replaces an item in) this very list.
            versions = sorted(
                list(self._history_bucket(int(dictionary_id))["versions"]),
                key=lambda item: int(item.get("revision", 0)),
                reverse=True,
            )
        summaries = [
            {key: value for key, value in version.items() if key != "snapshot"}
            for version in versions
        ]
        page = summaries[offset : offset + limit]
        return {
            "dictionary_id": int(dictionary_id),
            "versions": page,
            "unwritten": self._history_unwritten,
            "total": len(summaries),
            "limit": limit,
            "offset": offset,
            "source": "local",
        }

    @_chat_sources.guarded
    def get_version(self, dictionary_id: int, revision: int) -> dict[str, Any]:
        self._ensure_history_baseline(int(dictionary_id))
        with self._history_lock:
            for version in list(self._history_bucket(int(dictionary_id))["versions"]):
                if int(version.get("revision", -1)) == int(revision):
                    return dict(version)
        raise ValueError(
            f"local_chat_dictionary_version_not_found:{dictionary_id}:{revision}"
        )

    @_chat_sources.guarded
    def revert_version(self, dictionary_id: int, revision: int) -> dict[str, Any]:
        version = self.get_version(int(dictionary_id), int(revision))
        snapshot = dict(version["snapshot"])
        current = self._load_required_dictionary(int(dictionary_id))
        updated = cdl.update_chat_dictionary(
            self._require_db(),
            int(dictionary_id),
            name=snapshot.get("name"),
            description=snapshot.get("description") or "",
            content=snapshot.get("content"),
            entries=[
                _entry_from_payload(entry) for entry in snapshot.get("entries") or []
            ],
            strategy=snapshot.get("strategy"),
            max_tokens=snapshot.get("max_tokens"),
            enabled=bool(snapshot.get("enabled", True)),
            expected_version=current.get("version"),
        )
        if not updated:
            raise ValueError(
                f"Local chat dictionary '{dictionary_id}' could not be reverted."
            )
        record = self.get_dictionary(int(dictionary_id))
        if record is None:
            raise ValueError(
                f"Local chat dictionary '{dictionary_id}' could not be loaded after revert."
            )
        self._record_history(int(dictionary_id), "revert", record)
        record["reverted_to_revision"] = int(revision)
        return record

    @_chat_sources.guarded
    def get_statistics(self, dictionary_id: int) -> dict[str, Any]:
        """Load the dictionary and summarize it.

        Callers that already hold the record (the Personas selection path, and
        every save/revert refresh) should use :func:`statistics_from_record`
        instead -- it returns this exact payload without a second full load of
        the same row (task-15469).
        """
        record = self._load_required_dictionary(int(dictionary_id))
        return statistics_from_record(record, dictionary_id=int(dictionary_id))

    @_chat_sources.guarded
    def _load_conversation_or_raise(self, conversation_id: str) -> dict[str, Any]:
        record = self._require_db().get_conversation_by_id(str(conversation_id))
        if record is None:
            raise ValueError(f"Conversation '{conversation_id}' was not found.")
        return record

    @staticmethod
    def _active_dictionaries(record: Mapping[str, Any]) -> list[int]:
        try:
            meta = json.loads(record.get("metadata") or "{}")
        except (TypeError, ValueError):
            meta = {}
        if not isinstance(meta, dict):
            meta = {}
        raw = meta.get("active_dictionaries") or []
        if not isinstance(raw, list):
            raw = []
        result: list[int] = []
        for value in raw:
            try:
                result.append(int(value))
            except (TypeError, ValueError):
                continue
        return result

    @_chat_sources.guarded
    def _write_active_dictionaries(
        self, record: dict[str, Any], conversation_id: str, ids: list[int]
    ) -> None:
        try:
            meta = json.loads(record.get("metadata") or "{}")
        except (TypeError, ValueError):
            meta = {}
        if not isinstance(meta, dict):
            meta = {}
        meta["active_dictionaries"] = ids
        self._require_db().update_conversation(
            str(conversation_id),
            {"metadata": json.dumps(meta)},
            expected_version=record["version"],
        )
        # ADR-221: the attachment set is part of the dictionary store the
        # send-path bundle cache keys on -- bump so cached bundles invalidate.
        cdl._bump_generation(self._require_db())

    @_chat_sources.guarded
    def attach_to_conversation(
        self, dictionary_id: int, conversation_id: str
    ) -> dict[str, Any]:
        """Attach a dictionary to a conversation's active_dictionaries (idempotent).

        Args:
            dictionary_id: The dictionary to attach.
            conversation_id: The conversation to attach it to.

        Returns:
            ``{"dictionary_id", "conversation_id", "active_dictionaries", "source": "local"}``.

        Raises:
            ValueError: If the conversation does not exist.
            ConflictError: If the conversation's version is stale at write time.
        """
        record = self._load_conversation_or_raise(conversation_id)
        ids = self._active_dictionaries(record)
        did = int(dictionary_id)
        if did not in ids:
            ids.append(did)
            self._write_active_dictionaries(record, conversation_id, ids)
        return {
            "dictionary_id": did,
            "conversation_id": str(conversation_id),
            "active_dictionaries": ids,
            "source": "local",
        }

    @_chat_sources.guarded
    def detach_from_conversation(
        self, dictionary_id: int, conversation_id: str
    ) -> dict[str, Any]:
        """Detach a dictionary from a conversation (no-op when not attached).

        Args:
            dictionary_id: The dictionary to detach.
            conversation_id: The conversation to detach it from.

        Returns:
            ``{"dictionary_id", "conversation_id", "active_dictionaries", "source": "local"}``.

        Raises:
            ValueError: If the conversation does not exist.
            ConflictError: If the conversation's version is stale at write time.
        """
        record = self._load_conversation_or_raise(conversation_id)
        ids = self._active_dictionaries(record)
        did = int(dictionary_id)
        if did in ids:
            ids = [i for i in ids if i != did]
            self._write_active_dictionaries(record, conversation_id, ids)
        return {
            "dictionary_id": did,
            "conversation_id": str(conversation_id),
            "active_dictionaries": ids,
            "source": "local",
        }

    #: One indexed lookup for "which conversations use this dictionary?".
    #: Replaces a leading-wildcard ``metadata LIKE '%active_dictionaries%'``
    #: full scan of ``conversations`` (task-15469). Two branches, one
    #: statement: rows the trigger-maintained index resolved for this
    #: dictionary, and rows whose metadata shape the index could not resolve
    #: (see the V34->V35 migration header) -- the latter carry ``metadata`` so
    #: the byte-for-byte Python predicate can decide them. ``rowid`` is
    #: selected so the result keeps the old scan's ordering (``conversations``
    #: table order); ``metadata`` is NULL on the resolved branch so a big JSON
    #: blob is never pulled for a row that does not need parsing.
    #:
    #: Both joins are CROSS JOINs, which is what makes this an indexed lookup
    #: rather than a scan wearing a join's clothes: SQLite's planner otherwise
    #: picks `conversations` as the outer loop of the second branch (measured:
    #: `SCAN conversation` + a covering-index probe per row -- a full scan of
    #: the very table this index exists to avoid reading). CROSS JOIN pins the
    #: derived table as the outer loop; the index tables drive, `conversations`
    #: is only probed by primary key.
    _USED_BY_SQL = """
        SELECT conversation.rowid AS conversation_rowid,
               conversation.id    AS conversation_id,
               conversation.title AS title,
               NULL               AS metadata,
               0                  AS needs_python_check
          FROM conversation_dictionary_attachments AS attachment
          CROSS JOIN conversations AS conversation
            ON conversation.id = attachment.conversation_id
         WHERE attachment.dictionary_id = ?
           AND conversation.deleted = 0
        UNION ALL
        SELECT conversation.rowid,
               conversation.id,
               conversation.title,
               conversation.metadata,
               1
          FROM conversation_dictionary_unresolved AS unresolved
          CROSS JOIN conversations AS conversation
            ON conversation.id = unresolved.conversation_id
         WHERE conversation.deleted = 0
         ORDER BY conversation_rowid
    """

    @_chat_sources.guarded
    def list_dictionary_conversations(self, dictionary_id: int) -> dict[str, Any]:
        """Reverse used-by: conversations whose active_dictionaries include this id.

        Answered from the trigger-maintained attachment index rather than a
        full scan of ``conversations``. Rows the index could not resolve
        (exotic metadata shapes; see the V34->V35 migration) are decided here
        by the unchanged :meth:`_active_dictionaries` predicate, and that
        verdict overrides the index for those conversations -- the two can
        legitimately disagree (a duplicated JSON key resolves last-wins in
        Python, first-wins in SQLite), and Python is the definition.

        Args:
            dictionary_id: The dictionary to find attachments for.

        Returns:
            ``{"conversations": [{"conversation_id": str, "title": str}], "source": "local"}``.
        """
        did = int(dictionary_id)
        conn = self._require_db().get_connection()
        rows = conn.execute(self._USED_BY_SQL, (did,)).fetchall()
        unresolved_ids = {
            str(row["conversation_id"]) for row in rows if row["needs_python_check"]
        }
        conversations: list[dict[str, Any]] = []
        seen: set[str] = set()
        for row in rows:
            conversation_id = str(row["conversation_id"])
            if conversation_id in seen:
                continue
            if row["needs_python_check"]:
                try:
                    is_member = did in self._active_dictionaries(
                        {"metadata": row["metadata"]}
                    )
                except Exception:
                    # One pathological row's metadata must never break used-by
                    # for every other conversation.
                    continue
            elif conversation_id in unresolved_ids:
                # The unresolved branch owns this conversation's verdict; its
                # row decides it (and is reached by this same loop).
                continue
            else:
                is_member = True
            if is_member:
                seen.add(conversation_id)
                conversations.append(
                    {
                        "conversation_id": conversation_id,
                        "title": str(row["title"] or ""),
                    }
                )
        return {"conversations": conversations, "source": "local"}

    @_chat_sources.guarded
    def _load_character_or_raise(self, character_id: int) -> dict[str, Any]:
        record = self._require_db().get_character_card_by_id(int(character_id))
        if record is None:
            raise ValueError(f"Character '{character_id}' was not found.")
        return record

    @staticmethod
    def _normalize_extensions(record: Mapping[str, Any]) -> dict[str, Any]:
        """Return a character record's ``extensions`` as a dict (defensive)."""
        ext = record.get("extensions")
        if isinstance(ext, str):
            try:
                ext = json.loads(ext or "{}")
            except (TypeError, ValueError):
                ext = {}
        if not isinstance(ext, dict):
            ext = {}
        return ext

    @staticmethod
    def _embedded_dictionaries(record: Mapping[str, Any]) -> list[dict[str, Any]]:
        ext = LocalChatDictionaryService._normalize_extensions(record)
        raw = ext.get("chat_dictionaries") or []
        if not isinstance(raw, list):
            raw = []
        return [b for b in raw if isinstance(b, dict) and b.get("name")]

    @_chat_sources.guarded
    def _write_embedded_dictionaries(
        self, record: dict[str, Any], character_id: int, blocks: list[dict[str, Any]]
    ) -> None:
        ext = self._normalize_extensions(record)
        ext["chat_dictionaries"] = blocks
        self._require_db().update_character_card(
            int(character_id), {"extensions": ext}, expected_version=record["version"]
        )
        # ADR-221: embedded-snapshot writes change what the send path resolves
        # for this character -- bump (mirrors the world-book attach/detach bump).
        cdl._bump_generation(self._require_db())

    @_chat_sources.guarded
    def attach_to_character(
        self, dictionary_id: int, character_id: int
    ) -> dict[str, Any]:
        """Embed a dictionary's content snapshot into a character (idempotent by name).

        Embedded block names are compared as strings so a hostile/imported
        card whose ``name`` is a non-str (e.g. an int) still dedups correctly
        against the freshly exported dictionary's (always-str) name.

        Args:
            dictionary_id: The local dictionary to export and embed.
            character_id: The character to embed it into.

        Returns:
            ``{"dictionary_id", "character_id", "dictionary_name",
            "character_dictionaries": [str, ...], "source": "local"}``.

        Raises:
            ValueError: If the dictionary or the character does not exist.
            ConflictError: If the character's version is stale at write time.
        """
        block = self.export_json(int(dictionary_id))["data"]
        name = block.get("name")
        record = self._load_character_or_raise(character_id)
        blocks = self._embedded_dictionaries(record)
        if not any(str(b.get("name")) == str(name) for b in blocks):
            blocks = blocks + [block]
            self._write_embedded_dictionaries(record, character_id, blocks)
        return {
            "dictionary_id": int(dictionary_id),
            "character_id": int(character_id),
            "dictionary_name": name,
            "character_dictionaries": [str(b.get("name")) for b in blocks],
            "source": "local",
        }

    @_chat_sources.guarded
    def detach_from_character(
        self, character_id: int, dictionary_name: str
    ) -> dict[str, Any]:
        """Remove an embedded dictionary from a character by name (no-op when absent).

        Embedded block names are compared as strings so a hostile/imported
        card whose ``name`` is a non-str (e.g. an int) still matches the
        (always-str) ``dictionary_name`` passed by the UI.

        Args:
            character_id: The character to detach the dictionary from.
            dictionary_name: The embedded block's ``name`` to remove (matched
                as a string).

        Returns:
            ``{"character_id", "dictionary_name", "character_dictionaries":
            [str, ...], "source": "local"}``.

        Raises:
            ValueError: If the character does not exist.
            ConflictError: If the character's version is stale at write time.
        """
        record = self._load_character_or_raise(character_id)
        blocks = self._embedded_dictionaries(record)
        if any(str(b.get("name")) == str(dictionary_name) for b in blocks):
            blocks = [b for b in blocks if str(b.get("name")) != str(dictionary_name)]
            self._write_embedded_dictionaries(record, character_id, blocks)
        return {
            "character_id": int(character_id),
            "dictionary_name": str(dictionary_name),
            "character_dictionaries": [str(b.get("name")) for b in blocks],
            "source": "local",
        }

    @_chat_sources.guarded
    def list_character_dictionaries(self, character_id: int) -> dict[str, Any]:
        """Summarize a character's embedded dictionaries (from the snapshots only).

        Names are normalized to str and entry counts degrade to 0 (instead of
        raising) for a malformed imported block whose ``entries`` is a
        truthy non-list -- this reads untrusted, imported card content.

        Args:
            character_id: The character whose embedded dictionaries to list.

        Returns:
            ``{"dictionaries": [{"name": str, "entry_count": int, "enabled":
            bool}, ...], "source": "local"}``.

        Raises:
            ValueError: If the character does not exist.
        """
        record = self._load_character_or_raise(character_id)
        dictionaries = []
        for b in self._embedded_dictionaries(record):
            raw_entries = b.get("entries")
            entry_count = len(raw_entries) if isinstance(raw_entries, list) else 0
            dictionaries.append(
                {
                    "name": str(b.get("name")),
                    "entry_count": entry_count,
                    "enabled": _coerce_bool(b.get("enabled"), True),
                }
            )
        return {"dictionaries": dictionaries, "source": "local"}

    @_chat_sources.guarded
    def summarize_active_dictionaries(
        self, conversation_id, character_id
    ) -> dict[str, Any]:
        """What's-in-play summary for a chat: conversation dicts (by id) + a character's embedded dicts."""
        from . import Chat_Dictionary_Lib as cdl

        char_data = None
        if character_id is not None:
            char_data = self._require_db().get_character_card_by_id(int(character_id))
        conv_id = str(conversation_id) if conversation_id is not None else None
        return cdl.summarize_active_dictionaries(self._require_db(), conv_id, char_data)


__all__ = ["LocalChatDictionaryService", "statistics_from_record"]
