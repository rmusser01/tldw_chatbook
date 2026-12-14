"""Strict conversation-owned reasoning pins; transient state stays in memory."""

from __future__ import annotations

from dataclasses import dataclass

from tldw_chatbook.Chat.reasoning_prefill import (
    PrefillRead,
    PrefillValidationError,
    PrefillValue,
    merge_prefill_metadata,
    read_prefill_metadata,
    reset_prefill_metadata,
)
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB, ConflictError


class PrefillUnavailableError(ValueError):
    """The durable owner or supported persistence backend is unavailable."""


class ReasoningPrefillRepository:
    """Merge only the owned key under the conversation's SQLite version guard."""

    def __init__(self, db: CharactersRAGDB) -> None:
        self.db = db

    def read(self, conversation_id: str) -> tuple[PrefillRead, int]:
        try:
            row = self.db.get_conversation_by_id(conversation_id)
        except Exception:  # noqa: BLE001, S110 - reject without retaining DB error inputs
            pass
        else:
            if row is not None:
                return read_persisted_prefill(row.get("metadata")), row["version"]
        raise PrefillUnavailableError("Conversation is unavailable.")

    def write(
        self, conversation_id: str, value: PrefillValue | None, *, expected_version: int
    ) -> int:
        return self._guarded_write(
            conversation_id, value, expected_version=expected_version, reset=False
        )

    def reset(self, conversation_id: str, *, expected_version: int) -> int:
        return self._guarded_write(
            conversation_id, None, expected_version=expected_version, reset=True
        )

    def _guarded_write(self, conversation_id, value, *, expected_version, reset):
        try:
            return self._write(
                conversation_id, value, expected_version=expected_version, reset=reset
            )
        except (PrefillValidationError, PrefillUnavailableError, ConflictError):
            raise
        except Exception:  # noqa: BLE001, S110 - content-free boundary, no cause/log body
            pass
        raise PrefillUnavailableError("Reasoning prefill save failed.")

    def _write(self, conversation_id, value, *, expected_version, reset):
        with self.db.transaction(immediate=True):
            row = self.db.get_conversation_by_id(conversation_id)
            if row is None:
                raise PrefillUnavailableError("Conversation is unavailable.")
            if type(expected_version) is not int or row["version"] != expected_version:
                raise ConflictError(
                    "Conversation changed before reasoning prefill save."
                )
            metadata = merge_durable_prefill_metadata(
                row.get("metadata"), value, reset=reset
            )
            self.db.update_conversation(
                conversation_id,
                {"metadata": metadata},
                expected_version=expected_version,
            )
            return self.db.get_conversation_by_id(conversation_id)["version"]


@dataclass
class PrefillPinPersistence:
    """Content-free durable baseline; canonical state owns all literal slots."""

    metadata_status: str = "absent"
    conversation_version: int | None = None
    saved_revision: int = 0
    save_status: str = "clean"
    sync_pending: bool = False


def load_prefill_exchange_document(raw: str) -> dict:
    """Parse a lossless document without discarding duplicate nested JSON keys."""
    import json

    from .reasoning_prefill import PrefillValidationError, _unique_object

    invalid_json = False
    try:
        value = json.loads(raw, object_pairs_hook=_unique_object)
        if isinstance(value, dict):
            return value
    except json.JSONDecodeError:
        invalid_json = True
    except (ValueError, TypeError, RecursionError):
        pass
    if invalid_json:
        raise json.JSONDecodeError("Conversation exchange data is invalid.", "", 0)
    raise PrefillValidationError("Conversation exchange data is invalid.")


def prefill_exchange_metadata(raw: object) -> str | None:
    """Project durable pin and clear provenance into the lossless exchange owner."""
    validate_persisted_prefill_exchange(raw)
    read = read_persisted_prefill(raw)
    return (
        merge_durable_prefill_metadata(None, read.value)
        if has_configured_prefill(raw)
        else None
    )


def supports_prefill_backend(persistence: object, runtime_backend: str) -> bool:
    """Only an exact versioned contract, never a truthy flag, permits saving."""
    version = getattr(persistence, "supports_reasoning_prefill_version", None)
    server_version = getattr(
        persistence, "supports_server_reasoning_prefill_version", None
    )
    return (
        type(version) is int
        and version == 1
        and (
            runtime_backend == "local"
            or (
                runtime_backend == "server"
                and type(server_version) is int
                and server_version == 1
            )
        )
    )


@dataclass(frozen=True, repr=False)
class PrefillPinSave:
    """Memory-only save ownership captured before crossing to a DB worker."""

    session_id: str
    session_owner: object
    persistence_owner: object
    conversation_id: str | None
    revision: int
    expected_version: int | None
    value: PrefillValue | None
    reset: bool

    def commit_pin(self) -> int | None:
        """Commit the captured change without consulting live session state."""
        if self.conversation_id is None:
            return None
        if self.reset:
            return self.persistence_owner.reset_reasoning_prefill(
                self.conversation_id, expected_version=self.expected_version
            )
        return self.persistence_owner.write_reasoning_prefill(
            self.conversation_id,
            self.value,
            expected_version=self.expected_version,
        )


PREFILL_CONFIGURED_KEY = "reasoning_prefill_configured_version"


def read_persisted_prefill(raw: object) -> PrefillRead:
    """Classify the pin and its content-free clear provenance; reject unreadable JSON."""
    from .reasoning_prefill import _outer_metadata

    try:
        parsed = _outer_metadata(raw)
    except (ValueError, TypeError, RecursionError, OverflowError):
        pass
    else:
        if PREFILL_CONFIGURED_KEY in parsed:
            version = parsed[PREFILL_CONFIGURED_KEY]
            if type(version) is not int:
                return PrefillRead("invalid")
            if version != 1:
                return PrefillRead("unknown")
        return read_prefill_metadata(parsed)
    raise PrefillValidationError("Reasoning prefill metadata is invalid.")


def validate_persisted_prefill_exchange(raw: object) -> None:
    """Validate authored text and clear provenance before ingress mutation."""
    if read_persisted_prefill(raw).status not in {"valid", "absent"}:
        raise PrefillValidationError("Reasoning prefill metadata is invalid.")


def has_configured_prefill(raw: object) -> bool:
    """Distinguish never-configured conversations from durable explicit clears."""
    import json

    validate_persisted_prefill_exchange(raw)
    parsed = json.loads(raw) if isinstance(raw, str) else raw or {}
    return PREFILL_CONFIGURED_KEY in parsed or "reasoning_prefill" in parsed


def merge_durable_prefill_metadata(
    raw: object, value: PrefillValue | None, *, reset: bool = False
) -> str:
    """Merge only the pin and its content-free configured marker atomically."""
    import json

    if not reset:
        validate_persisted_prefill_exchange(raw)
    merged = (
        reset_prefill_metadata(raw) if reset else merge_prefill_metadata(raw, value)
    )
    parsed = json.loads(merged)
    parsed[PREFILL_CONFIGURED_KEY] = 1
    return json.dumps(parsed, ensure_ascii=True, allow_nan=False)
