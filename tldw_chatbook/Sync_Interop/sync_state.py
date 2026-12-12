"""State shapes for sync dry-run/readiness flows.

This module intentionally models sync state only. It does not enqueue replay work
or dispatch remote mutations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping

from tldw_chatbook.runtime_policy.server_parity_models import (
    FrozenJSONDict,
    SourceAuthority,
)

NOTE_LANGUAGE_UNSET = object()


@dataclass(frozen=True, slots=True)
class NotesLanguageCapability:
    """Bounded result of an authenticated Notes support probe."""

    available: bool
    reason: str | None = None

    @classmethod
    def from_response(cls, value: Any) -> NotesLanguageCapability:
        if isinstance(value, Mapping) and value.get("content_language") is True:
            return cls(True)
        return cls(False, "unsupported_server")


def validate_note_language(value: Any) -> None:
    """Preserve opaque language identifiers, rejecting malformed metadata."""
    if value is not None and (not isinstance(value, str) or not 1 <= len(value) <= 100):
        raise ValueError(
            "content_language must be null or a string of 1 to 100 characters"
        )


_SOURCE_AUTHORITIES = {"local", "server"}

# Keep the domain census in this lightweight, already-resident state module so
# startup orchestration can recognize Notes organization traffic without
# importing the full wire-contract validator before the UI is ready (ADR-097).
NOTES_ORGANIZATION_DOMAINS = (
    "notes.keyword",
    "notes.keyword_link",
    "notes.keyword_collection",
    "notes.keyword_collection_link",
    "notes.folder",
    "notes.folder_link",
)


SERVER_TRUSTED_SYNC_POLICY = "server_trusted_v1"


class SyncV2EnrollmentError(ValueError):
    """Enrollment refusal with safe, user-facing Settings copy."""


class ConflictStrategy(str, Enum):
    """Conflict strategies available to future sync execution paths."""

    PRESERVE_LOCAL = "preserve_local"
    REMOTE_WINS = "remote_wins"
    LOCAL_WINS = "local_wins"
    MANUAL_REVIEW = "manual_review"


class SyncV2ProfileMode(str, Enum):
    """Top-level operating mode for Sync v2 profiles."""

    LOCAL_ONLY = "local_only"
    LOCAL_FIRST = "local_first"
    LOCAL_FIRST_SYNC = "local_first_sync"
    SERVER_FRONTEND = "server_frontend"


@dataclass(frozen=True, slots=True)
class ConflictPolicy:
    """Default policy is conservative for the dry-run substrate."""

    strategy: ConflictStrategy = ConflictStrategy.PRESERVE_LOCAL
    allow_remote_overwrite: bool = False

    @classmethod
    def default(cls) -> "ConflictPolicy":
        return cls()


@dataclass(slots=True)
class SyncProfileState:
    """Per-server profile state for dry-run sync discovery."""

    server_profile_id: str
    profile_mode: SyncV2ProfileMode = SyncV2ProfileMode.LOCAL_ONLY
    workspace_id: str | None = None
    device_id: str | None = None
    dataset_id: str | None = None
    dataset_cursors: dict[str, str | int] = field(default_factory=dict)
    dataset_key_available: bool = False
    key_recovery_available: bool = False
    enabled_domains: set[str] = field(default_factory=set)
    conflict_policy: ConflictPolicy = field(default_factory=ConflictPolicy.default)

    def __post_init__(self) -> None:
        if not self.server_profile_id:
            raise ValueError("server_profile_id is required")
        if not isinstance(self.profile_mode, SyncV2ProfileMode):
            self.profile_mode = SyncV2ProfileMode(str(self.profile_mode))


LOCAL_FIRST_SYNC_PROFILE_MODES = {
    SyncV2ProfileMode.LOCAL_FIRST.value,
    SyncV2ProfileMode.LOCAL_FIRST_SYNC.value,
}


def is_local_first_sync_profile_mode(
    profile_mode: SyncV2ProfileMode | str | None,
) -> bool:
    """Return whether a profile mode enables local-first Sync v2 behavior.

    Args:
        profile_mode: Profile mode enum or serialized mode value to check.

    Returns:
        True when the mode represents local-first Sync v2 behavior.
    """

    if isinstance(profile_mode, SyncV2ProfileMode):
        return profile_mode.value in LOCAL_FIRST_SYNC_PROFILE_MODES
    return str(profile_mode or "") in LOCAL_FIRST_SYNC_PROFILE_MODES


class SyncProfileStateStore:
    """In-memory profile state keyed by server profile and workspace IDs."""

    def __init__(self) -> None:
        self._states: dict[tuple[str, str | None], SyncProfileState] = {}

    def get_or_create(
        self,
        server_profile_id: str,
        *,
        workspace_id: str | None = None,
    ) -> SyncProfileState:
        if not server_profile_id:
            raise ValueError("server_profile_id is required")
        key = (server_profile_id, workspace_id)
        if key not in self._states:
            self._states[key] = SyncProfileState(
                server_profile_id=server_profile_id,
                workspace_id=workspace_id,
            )
        return self._states[key]

    def get(
        self,
        server_profile_id: str,
        *,
        workspace_id: str | None = None,
    ) -> SyncProfileState | None:
        return self._states.get((server_profile_id, workspace_id))


@dataclass(frozen=True, slots=True)
class RemotePullCursor:
    """Remote pull cursor scoped to source, server profile, workspace, domain, and collection."""

    server_profile_id: str | None
    domain: str
    remote_collection: str
    cursor: str | None = None
    workspace_id: str | None = None
    source_authority: SourceAuthority = "server"

    def __post_init__(self) -> None:
        if self.source_authority not in _SOURCE_AUTHORITIES:
            raise ValueError("source_authority must be one of: local, server")
        if self.source_authority == "server" and not self.server_profile_id:
            raise ValueError(
                "server_profile_id is required for server remote pull cursors"
            )
        for field_name in ("domain", "remote_collection"):
            if not getattr(self, field_name):
                raise ValueError(f"{field_name} is required")

    def storage_key(self) -> str:
        server_key = self.server_profile_id or "none"
        workspace_key = self.workspace_id or "none"
        return (
            f"{self.source_authority}:{server_key}:{workspace_key}:"
            f"{self.domain}:{self.remote_collection}"
        )


@dataclass(frozen=True, slots=True)
class LocalOutboxEntry:
    """Local outbox entry shape only; no replay or dispatch behavior."""

    entry_id: str
    server_profile_id: str
    domain: str
    workspace_id: str | None
    local_entity_id: str
    operation: str
    payload_hash: str
    payload: Mapping[str, Any] = field(default_factory=dict)
    remote_collection: str | None = None
    created_at: str | None = None

    def __post_init__(self) -> None:
        for field_name in (
            "entry_id",
            "server_profile_id",
            "domain",
            "local_entity_id",
            "operation",
            "payload_hash",
        ):
            if not getattr(self, field_name):
                raise ValueError(f"{field_name} is required")
        object.__setattr__(self, "payload", FrozenJSONDict(self.payload))

    def storage_key(self) -> str:
        workspace_key = self.workspace_id or "none"
        return f"{self.server_profile_id}:{self.domain}:{workspace_key}:{self.entry_id}"
