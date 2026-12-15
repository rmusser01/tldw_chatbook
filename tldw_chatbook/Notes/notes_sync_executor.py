"""Durable, recovery-first execution for reviewed lasting-sync actions."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import threading
import time
from collections.abc import Awaitable, Callable, Coroutine
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol, TypeVar, cast

from tldw_chatbook.Notes.notes_device_state_store import (
    NotesDeviceStateError,
    NotesDeviceStateStore,
    NotesSyncBindingRecord,
    NotesSyncOperationRecord,
    NotesSyncRecoveryRecord,
    notes_sync_recovery_envelope_digest,
)
from tldw_chatbook.Notes.notes_sync_authority import (
    ConflictNoteRequest,
    ManualFolderRequest,
    ManualPlacementRequest,
    NotesSyncAuthorityError,
    NotesSyncNoteSnapshot,
    VerifiedFolder,
    VerifiedPlacement,
)
from tldw_chatbook.Notes.notes_sync_filesystem import (
    NotesSyncFilesystemError,
    NotesSyncFilesystemPartialError,
    NotesSyncFileSnapshot,
    NotesSyncPrivateCleanupHandle,
    PosixNotesSyncFilesystem,
    WindowsNotesSyncObservation,
    proven_profile,
    represented_digest,
)
from tldw_chatbook.Notes.notes_sync_conflicts import linked_undo_operation_id
from tldw_chatbook.Notes.notes_sync_models import (
    NotesSyncActionKind,
    NotesSyncBindingState,
    NotesSyncDirection,
    NotesSyncFileIdentity,
    NotesSyncFileObservation,
    NotesSyncOperationState,
    NotesSyncRootState,
    NotesSyncSerializationProfile,
    normalize_notes_sync_relative_path,
    validate_notes_sync_opaque_id,
    validate_notes_sync_reason_code,
)
from tldw_chatbook.Notes.sync_paths import SafeSyncBytes, SafeSyncFileIdentity


CONFLICT_RECOVERY_RETENTION_NS = 30 * 24 * 60 * 60 * 1_000_000_000
CONFLICT_SUBSTAGES = (
    "recovery_admitted",
    "folders_established",
    "copy_created",
    "placement_created",
    "copy_verified",
    "bound_note_updated",
    "file_reverified",
    "binding_updated",
    "verified",
)
UNDO_SUBSTAGES = (
    "recovery_admitted",
    "authority_restored",
    "opposite_verified",
    "binding_updated",
    "copy_cleanup_complete",
    "verified",
)
_CONFLICT_OPAQUE_ID_CAPACITY = 256
_CONFLICT_VERSION_CAPACITY = 20
_RESOLUTION_JOURNAL_ACTIONS = {
    "resolve_keep_file": NotesSyncActionKind.UPDATE_NOTE,
    "resolve_keep_note": NotesSyncActionKind.UPDATE_FILE,
    "resolve_keep_both": NotesSyncActionKind.UPDATE_NOTE,
}


_T = TypeVar("_T")

_WORKER_LOOPS = threading.local()


def run_worker_coroutine(coro: Coroutine[Any, Any, _T]) -> _T:
    """Run one authority coroutine to completion on this worker thread.

    Drop-in replacement for the retired per-call ``asyncio.run(...)`` inside
    the executor's thread-offloaded seams (TASK-23027). The authority seam is
    async-shaped but its work is synchronous (or already thread-offloaded), so
    these coroutines must be finished on the worker thread that was handed
    them. ``asyncio.run`` did that by building and tearing down a full event
    loop per call -- ~684 microseconds each, nine calls per synced note -- and,
    whenever the coroutine itself used ``asyncio.to_thread`` (the folder
    repository seam), a throwaway default-executor thread whose thread-local
    SQLite connection was abandoned with it: ~1 leaked connection per synced
    note at N=1000.

    This keeps ONE event loop alive per worker thread instead. The coroutine
    still runs exactly where and how it always did: on this thread, to
    completion, unreachable by cancellation of the awaiting task (the same
    property ``asyncio.run`` provided). Only the per-call loop construction,
    executor churn, and connection churn disappear. The kept loops are bounded
    by the width of the thread pools that host these calls
    (``asyncio.to_thread`` reuses pooled threads); each loop is reclaimed with
    its thread.
    """

    loop = getattr(_WORKER_LOOPS, "loop", None)
    if loop is None or loop.is_closed():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        _WORKER_LOOPS.loop = loop
    return loop.run_until_complete(coro)


def _resolution_override_required(
    action: NotesSyncActionKind,
    direction: NotesSyncDirection,
) -> bool:
    return (
        action is NotesSyncActionKind.UPDATE_NOTE
        and direction is NotesSyncDirection.NOTES_TO_FOLDER
    ) or (
        action is NotesSyncActionKind.UPDATE_FILE
        and direction is NotesSyncDirection.FOLDER_TO_NOTES
    )


class NotesSyncRecoveryChoice(StrEnum):
    """Bounded choices exposed for an unresolved operation."""

    RESUME = "resume"
    RESTORE = "restore"
    DISCONNECT = "disconnect"


@dataclass(frozen=True, slots=True, repr=False)
class NotesSyncDirectionOverride:
    """Private provenance for one reviewed out-of-direction conflict choice."""

    review_id: str
    action_kind: NotesSyncActionKind
    observation_token: str

    def __post_init__(self) -> None:
        validate_notes_sync_opaque_id(self.review_id, field_name="review_id")
        validate_notes_sync_opaque_id(
            self.observation_token,
            field_name="observation_token",
        )
        if type(self.action_kind) is not NotesSyncActionKind:
            raise TypeError("action_kind must be a NotesSyncActionKind.")

    def __repr__(self) -> str:
        return "NotesSyncDirectionOverride(<private>)"


@dataclass(frozen=True, slots=True, repr=False)
class NotesSyncKeepBothAuthority:
    """Private deterministic conflict-copy authority admitted before mutation."""

    parent_folder_id: str
    parent_folder_name: str
    root_folder_id: str
    root_folder_name: str
    copy_note_id: str
    copy_title: str

    def __post_init__(self) -> None:
        for name, value in (
            ("parent_folder_id", self.parent_folder_id),
            ("root_folder_id", self.root_folder_id),
            ("copy_note_id", self.copy_note_id),
        ):
            validate_notes_sync_opaque_id(value, field_name=name)
        for name, value in (
            ("parent_folder_name", self.parent_folder_name),
            ("root_folder_name", self.root_folder_name),
            ("copy_title", self.copy_title),
        ):
            if (
                type(value) is not str
                or not value
                or len(value) > 4096
                or "\x00" in value
            ):
                raise ValueError(f"{name} must be bounded non-empty text.")

    def __repr__(self) -> str:
        return "NotesSyncKeepBothAuthority(<private>)"


class NotesSyncExecutionPartialError(RuntimeError):
    """A committed cleanup authority could not be made durable."""

    def __init__(
        self,
        reason_code: str,
        cleanup_handle: NotesSyncPrivateCleanupHandle,
    ) -> None:
        self.reason_code = validate_notes_sync_reason_code(reason_code)
        if type(cleanup_handle) is not NotesSyncPrivateCleanupHandle:
            raise TypeError("cleanup_handle must be private cleanup authority.")
        self.cleanup_handle = cleanup_handle
        super().__init__(reason_code)

    def __repr__(self) -> str:
        return "NotesSyncExecutionPartialError(<private>)"


def _encoded_override(
    override: NotesSyncDirectionOverride | None,
) -> dict[str, str] | None:
    if override is None:
        return None
    return {
        "action": override.action_kind.value,
        "observation_token": override.observation_token,
        "review_id": override.review_id,
    }


def _cleanup_padding(metadata: dict[str, object]) -> str:
    """Reserve the exact encoded delta for the worst cleanup intent."""

    relative_path = metadata.get("file_relative_path")
    reviewed_state = metadata.get("file_reviewed_state")
    if type(relative_path) is not str:
        raise RuntimeError("recovery_authority_changed")
    identity: object = None
    if isinstance(reviewed_state, dict):
        identity = reviewed_state.get("identity")
    if identity is None:
        identity = [18446744073709551615] * 3
    baseline = metadata.copy()
    baseline["cleanup_padding"] = ""
    baseline["cleanup_pending"] = False
    for key in (
        "cleanup_identity",
        "cleanup_relative_path",
        "cleanup_reason_code",
    ):
        baseline.pop(key, None)
    target = Path(relative_path)
    displaced = target.parent / f".{target.name}.tmp-{'f' * 32}"
    partial = baseline.copy()
    partial.pop("cleanup_padding", None)
    partial["cleanup_pending"] = True
    partial["cleanup_identity"] = identity
    partial["cleanup_relative_path"] = (
        displaced.parent / f".{displaced.name}.cleanup-{'f' * 32}"
    ).as_posix()
    partial["cleanup_reason_code"] = "replacement_cleanup_pending"
    return " " * max(
        0,
        len(_encode_recovery_intent(partial)) - len(_encode_recovery_intent(baseline)),
    )


def _encode_recovery_intent(metadata: dict[str, object]) -> bytes:
    """Encode the sole private recovery-intent representation."""

    return json.dumps(
        metadata,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


_ATTENTION_CHOICES = (
    NotesSyncRecoveryChoice.RESUME,
    NotesSyncRecoveryChoice.RESTORE,
    NotesSyncRecoveryChoice.DISCONNECT,
)
_INTERNAL_REASONS = frozenset(
    {
        "binding_authority_changed",
        "changed_since_resolution",
        "direction_disallows_action",
        "file_observation_failed",
        "folder_owner_missing",
        "operation_already_completed",
        "operation_needs_attention",
        "postcondition_failed",
        "recovery_authority_changed",
        "restore_postcondition_failed",
        # TASK-34000.51: an automatic ``update_file`` fenced ONLY because its
        # note (the source) moved on while the file (the target) is exactly
        # as expected. The runtime settles such an entry itself and re-plans;
        # a target that changed too keeps ``stale_observation`` /
        # ``postcondition_failed`` and stays Recovery's.
        "source_moved_on",
        "stale_observation",
        "stale_operation_token",
        "stale_restore_observation",
        "undo_expired",
    }
)
MAX_SYNC_KEYWORD_LENGTH = 256
"""Longest keyword one execution request may carry (task-32535).

The contract a file-reading caller has to honour: a frontmatter tag or alias
longer than this is dropped at the lift, not carried here to throw.
"""

MAX_SYNC_TITLE_LENGTH = 4096
"""Longest title one execution request may carry (task-32535).

Same contract as the keyword bound, opposite remedy: a title is the note's
only name, so a frontmatter `title:` longer than this is truncated at the
lift rather than dropped -- the first 4096 characters still name the note,
while dropping it would silently rename the note to its file stem.
"""

_TYPED_REASON_CODES = frozenset(
    {
        "comparison_root_unavailable",
        "conflict_copy_collision",
        "destination_exists",
        "deletion_postcondition_failed",
        "duplicate_stable_identity",
        "expected_path_mismatch",
        "file_observation_failed",
        "folder_authority_changed",
        "folder_mutation_failed",
        "folder_observation_failed",
        "guarded_rename_unavailable",
        "invalid_relative_path",
        "link_or_reparse",
        "max_file_bytes_exceeded",
        "membership_mutation_failed",
        "missing_parent",
        "missing_target",
        "mixed_newlines",
        "move_commit_unverified",
        "move_postcondition_failed",
        "multiple_links",
        "non_directory_parent",
        "non_regular",
        "note_identity_changed",
        "note_missing",
        "note_mutation_failed",
        "note_observation_failed",
        "note_observation_invalid",
        "note_postcondition_failed",
        "note_scope_changed",
        "operation_failed",
        "parent_identity_changed",
        "placement_authority_changed",
        "placement_mutation_failed",
        "placement_observation_failed",
        "replacement_cleanup_pending",
        "replacement_commit_unverified",
        "replacement_postcondition_failed",
        "replacement_raced_after_exchange",
        "replacement_rollback_failed",
        "replacement_rollback_unverified",
        "root_identity_changed",
        "root_link_or_reparse",
        "root_not_directory",
        "root_unavailable",
        "same_destination",
        "server_contract_missing",
        "stale_note",
        "target_changed_during_read",
        "target_identity_changed",
        "temporary_name_exhausted",
        "unsupported_encoding",
        "unsupported_metadata",
        "unsupported_newline",
        "unsupported_platform",
        "writable_adapter_unavailable",
    }
)
_FileSnapshot = NotesSyncFileSnapshot | WindowsNotesSyncObservation


def _keywords_metadata(request: "NotesSyncExecutionRequest") -> dict[str, object]:
    """Return the keyword entry for one recovery envelope, or nothing.

    Omitted when empty: the envelope has a byte budget, and every action but
    a frontmatter-bearing create carries no keywords at all (task-32535).
    """

    if not request.desired_keywords:
        return {}
    return {"desired_keywords": list(request.desired_keywords)}


def _decoded_keywords(value: object) -> tuple[str, ...]:
    """Return the frontmatter keywords a resumed create must still apply."""

    if value is None:
        return ()
    if type(value) is not list or any(type(item) is not str for item in value):
        raise RuntimeError("recovery_authority_changed")
    return tuple(value)


def _file_relative_path(snapshot: _FileSnapshot) -> str:
    return (
        snapshot.relative_path
        if type(snapshot) is WindowsNotesSyncObservation
        else snapshot.observation.relative_path
    )


def _file_content_digest(snapshot: _FileSnapshot) -> str:
    return (
        snapshot.content_digest
        if type(snapshot) is WindowsNotesSyncObservation
        else snapshot.observation.content_digest
    )


def _file_serialization(snapshot: _FileSnapshot):
    return (
        snapshot.serialization
        if type(snapshot) is WindowsNotesSyncObservation
        else snapshot.observation.serialization
    )


def _bound_file_serialization(
    snapshot: _FileSnapshot,
    recorded: NotesSyncSerializationProfile | None,
) -> NotesSyncSerializationProfile:
    """Return the profile ``snapshot`` proves against the recorded one.

    TASK-34000.48: the executor's one way to read a file's profile wherever it
    is compared with, or committed over, a recorded convention (the binding's,
    the journal's, the reviewed snapshot's or a create's candidate). See
    :func:`notes_sync_filesystem.proven_profile`: a snapshot whose text has
    no line ending inherits the recorded ``newline``; nothing else is carried.
    ``Tests/Architecture/test_notes_sync_binding_profile_commits.py`` fails
    any site that reads ``_file_serialization`` raw into such a comparison or
    commit.
    """

    return proven_profile(_file_serialization(snapshot), snapshot.text, recorded)


def _file_representation_digest(snapshot: _FileSnapshot) -> str:
    return snapshot.representation_digest


def _encoded_reviewed_state(snapshot: NotesSyncFileSnapshot) -> dict[str, object]:
    state = snapshot.reviewed_state
    return {
        "identity": [
            state.identity.device,
            state.identity.inode,
            state.identity.link_count,
        ],
        "mode": state.mode,
        "size": state.size,
        "mtime_ns": state.mtime_ns,
        "ctime_ns": state.ctime_ns,
        "owner_user": state.owner_user,
        "owner_group": state.owner_group,
        "flags": state.flags,
        "extended_attributes": [
            [
                name,
                base64.b64encode(value).decode("ascii"),
            ]
            for name, value in state.extended_attributes
        ],
        "has_extended_acl": state.has_extended_acl,
    }


def _decoded_reviewed_state(
    relative_path: str,
    value: object,
    content: bytes,
) -> SafeSyncBytes:
    if not isinstance(value, dict):
        raise RuntimeError("recovery_authority_changed")
    try:
        identity = value["identity"]
        integer_fields = (
            "mode",
            "size",
            "mtime_ns",
            "ctime_ns",
            "owner_user",
            "owner_group",
            "flags",
        )
        raw_attributes = value["extended_attributes"]
        if (
            not isinstance(identity, list)
            or len(identity) != 3
            or any(type(item) is not int for item in identity)
            or any(type(value[field]) is not int for field in integer_fields)
            or type(value["has_extended_acl"]) is not bool
            or not isinstance(raw_attributes, list)
            or any(
                not isinstance(pair, list)
                or len(pair) != 2
                or type(pair[0]) is not str
                or type(pair[1]) is not str
                for pair in raw_attributes
            )
        ):
            raise ValueError
        attributes = tuple(
            (
                pair[0],
                base64.b64decode(pair[1], validate=True),
            )
            for pair in raw_attributes
        )
        raw_identity = SafeSyncFileIdentity(
            device=identity[0],
            inode=identity[1],
            link_count=identity[2],
        )
        return SafeSyncBytes(
            relative_path=Path(relative_path),
            content=content,
            identity=raw_identity,
            mode=value["mode"],
            size=value["size"],
            mtime_ns=value["mtime_ns"],
            ctime_ns=value["ctime_ns"],
            owner_user=value["owner_user"],
            owner_group=value["owner_group"],
            flags=value["flags"],
            extended_attributes=attributes,
            has_extended_acl=value["has_extended_acl"],
        )
    except (KeyError, TypeError, ValueError):
        raise RuntimeError("recovery_authority_changed") from None


def _logical_text(payload: bytes, profile: NotesSyncSerializationProfile) -> str:
    encoded = payload[3:] if profile.utf8_bom else payload
    try:
        return encoded.decode("utf-8").replace("\r\n", "\n")
    except UnicodeDecodeError:
        raise RuntimeError("recovery_authority_changed") from None


def _represented_bytes(text: str, profile: NotesSyncSerializationProfile) -> bytes:
    return PosixNotesSyncFilesystem.serialize(text, profile)


#: TASK-34000.2: the automatic journal kinds ``settle_attention`` can close.
#: Resolution journals (``resolve_keep_*``) and creates/moves keep their own
#: undo/restore machinery and are never settled this way.
NOTES_SYNC_SETTLEABLE_ATTENTION_KINDS = frozenset(
    {NotesSyncActionKind.UPDATE_FILE.value, NotesSyncActionKind.UPDATE_NOTE.value}
)
#: How many trailing newlines a no-final-newline profile may have stripped
#: from a note before a settle stops trying to prove the write (each try is
#: one incremental hash step). Past this, the reviewed baseline is kept and
#: the planner asks -- never a wrong guess.
_TRAILING_NEWLINE_PROOF_LIMIT = 64


def _proven_written_note_text(
    file: NotesSyncFileSnapshot,
    desired_digest: object,
    note: NotesSyncNoteSnapshot | None,
    recorded: NotesSyncSerializationProfile,
) -> str | None:
    """Return the note text whose write ``file`` is, if the journal proves one.

    TASK-34000.2: an ``update_file`` journal keeps the digest of the note text
    it wrote, not the text. ``serialize`` only adds or strips trailing
    newlines, so the written text is the file's own text with its final
    newline removed, or with newlines added back -- or the current note, when
    it has not moved on. A candidate counts only if BOTH its digest matches
    the journal and it serializes to exactly the bytes on disk, under the
    profile the file proves against ``recorded`` (TASK-34000.48).
    """

    if type(desired_digest) is not str:
        return None
    profile = _bound_file_serialization(file, recorded)
    text = file.text
    candidates = [] if note is None else [note.content]
    candidates.append(text)
    if profile.final_newline and text.endswith("\n"):
        candidates.append(text[:-1])
    elif not profile.final_newline:
        running = hashlib.sha256(text.encode("utf-8"))
        for count in range(1, _TRAILING_NEWLINE_PROOF_LIMIT + 1):
            running.update(b"\n")
            if running.hexdigest() == desired_digest:
                candidates.append(text + "\n" * count)
                break
    for candidate in candidates:
        if (
            hashlib.sha256(candidate.encode("utf-8")).hexdigest() == desired_digest
            and _represented_bytes(candidate, profile) == file.raw_bytes
        ):
            return candidate
    return None


def _note_baseline_digest(
    note: NotesSyncNoteSnapshot,
    profile: NotesSyncSerializationProfile,
) -> str:
    """Return a note's digest in the form a binding baseline keeps.

    TASK-34000.2: a binding stores ONE content digest, the baseline for both
    the note and the file. The file side is the digest of its logical text;
    the note side must be the digest of the text the note WRITES under the
    binding's profile, or a note without a trailing newline never matches
    the file it was just written to. For a note that equals its file's text
    this is the note's own digest, so nothing else moves.
    """

    return represented_digest(note.content, profile)


def _note_matches_baseline(
    note: NotesSyncNoteSnapshot,
    baseline_digest: str,
    profile: NotesSyncSerializationProfile,
) -> bool:
    """Whether ``note`` still holds a binding's baseline, in either form.

    TASK-34000.2: baselines committed since this task keep the note's
    REPRESENTED digest (:func:`_note_baseline_digest`); every earlier baseline
    -- including a migrated binding's placeholder profile -- kept the RAW one.
    A note matching either has not changed since the baseline was taken.

    TASK-34000.49: this helper and the exact fresh re-observe
    (``note != request.note`` in ``_validate_initial`` / ``_classify``) carry
    the "note is still what we synced" invariant on their own.
    ``binding.note_version`` is the note's version at the last baseline
    commit; it is compared only against the journal-recorded copy of the
    binding itself (``reviewed.get("note_version")`` in
    ``_binding_matches_reviewed``) and is never a precondition against the
    live note -- neither the observed ``note.version`` nor the admitted
    ``expected_note_version`` recorded on the operation, which is the live
    version at admission and so a note fact, not a binding fact
    (``reconstruct_request`` used to require the two to be equal, which
    made an interrupted update_note unrecoverable). A soft-delete and
    restore, a keywords-only save or a title-only edit all move the version
    without touching the content, and the digest-only reconciler never
    re-bases a binding for them -- comparing the version here wedged every
    later ``update_note`` as ``stale_observation`` with nothing to review.
    """

    return note.content_digest == baseline_digest or (
        _note_baseline_digest(note, profile) == baseline_digest
    )


@dataclass(frozen=True, slots=True, repr=False)
class NotesSyncExecutionRequest:
    """Private reviewed authority bundle required to execute or resume."""

    operation_id: str
    root_id: str
    logical_folder_id: str
    direction: NotesSyncDirection
    binding_id: str
    observation_token: str
    action_kind: NotesSyncActionKind
    note: NotesSyncNoteSnapshot | None
    file: _FileSnapshot | None
    desired_title: str
    recovery_id: str
    recovery_expires_at: int
    desired_keywords: tuple[str, ...] = ()
    """Keywords lifted from the file's frontmatter for a create (task-32535)."""
    journal_kind: str | None = None
    direction_override: NotesSyncDirectionOverride | None = None
    keep_both: NotesSyncKeepBothAuthority | None = None
    candidate_note_scope_id: str | None = None
    candidate_note_id: str | None = None
    candidate_relative_path: str | None = None
    candidate_serialization: NotesSyncSerializationProfile | None = None
    move_destination_relative_path: str | None = None

    def __post_init__(self) -> None:
        for name, value in (
            ("operation_id", self.operation_id),
            ("root_id", self.root_id),
            ("logical_folder_id", self.logical_folder_id),
            ("binding_id", self.binding_id),
            ("observation_token", self.observation_token),
            ("recovery_id", self.recovery_id),
        ):
            validate_notes_sync_opaque_id(value, field_name=name)
        if type(self.action_kind) is not NotesSyncActionKind:
            raise TypeError("action_kind must be a NotesSyncActionKind.")
        if type(self.direction) is not NotesSyncDirection:
            raise TypeError("direction must be a NotesSyncDirection.")
        if self.action_kind not in {
            NotesSyncActionKind.CREATE_NOTE,
            NotesSyncActionKind.UPDATE_NOTE,
            NotesSyncActionKind.CREATE_FILE,
            NotesSyncActionKind.UPDATE_FILE,
            NotesSyncActionKind.MOVE_FILE,
        }:
            raise ValueError("action_kind is not executable by this boundary.")
        if self.action_kind is NotesSyncActionKind.CREATE_NOTE:
            if self.note is not None or type(self.file) not in {
                NotesSyncFileSnapshot,
                WindowsNotesSyncObservation,
            }:
                raise TypeError("create_note requires only file authority.")
            for name, value in (
                ("candidate_note_scope_id", self.candidate_note_scope_id),
                ("candidate_note_id", self.candidate_note_id),
            ):
                validate_notes_sync_opaque_id(value, field_name=name)
        elif self.action_kind is NotesSyncActionKind.CREATE_FILE:
            if type(self.note) is not NotesSyncNoteSnapshot or self.file is not None:
                raise TypeError("create_file requires only note authority.")
            normalize_notes_sync_relative_path(self.candidate_relative_path or "")
            if type(self.candidate_serialization) is not NotesSyncSerializationProfile:
                raise TypeError("candidate_serialization is required for create_file.")
        else:
            if type(self.note) is not NotesSyncNoteSnapshot:
                raise TypeError("note must be a NotesSyncNoteSnapshot.")
            if type(self.file) not in {
                NotesSyncFileSnapshot,
                WindowsNotesSyncObservation,
            }:
                raise TypeError("file must be a supported private file observation.")
        if self.action_kind is NotesSyncActionKind.MOVE_FILE:
            normalize_notes_sync_relative_path(
                self.move_destination_relative_path or ""
            )
        if (
            self.action_kind
            in {NotesSyncActionKind.UPDATE_FILE, NotesSyncActionKind.MOVE_FILE}
            and type(self.file) is WindowsNotesSyncObservation
        ):
            raise ValueError("Windows observations do not grant file write authority.")
        if (
            type(self.desired_title) is not str
            or not self.desired_title
            or len(self.desired_title) > MAX_SYNC_TITLE_LENGTH
            or "\x00" in self.desired_title
        ):
            raise ValueError("desired_title must be bounded non-empty text.")
        if type(self.desired_keywords) is not tuple or any(
            type(value) is not str
            or not value.strip()
            or len(value) > MAX_SYNC_KEYWORD_LENGTH
            or "\x00" in value
            for value in self.desired_keywords
        ):
            raise ValueError("desired_keywords must be bounded non-empty text.")
        if type(self.recovery_expires_at) is not int or self.recovery_expires_at <= 0:
            raise ValueError("recovery_expires_at must be positive.")
        if self.journal_kind is not None and (
            _RESOLUTION_JOURNAL_ACTIONS.get(self.journal_kind) is not self.action_kind
        ):
            raise ValueError("journal_kind must match the reviewed conflict action.")
        if (self.journal_kind == "resolve_keep_both") != (
            type(self.keep_both) is NotesSyncKeepBothAuthority
        ):
            raise ValueError("keep_both authority must match journal_kind.")
        if self.direction_override is not None:
            if type(self.direction_override) is not NotesSyncDirectionOverride:
                raise TypeError(
                    "direction_override must be a NotesSyncDirectionOverride or None."
                )
            if (
                self.direction_override.action_kind is not self.action_kind
                or self.direction_override.observation_token != self.observation_token
            ):
                raise ValueError(
                    "direction_override must match action_kind and observation_token."
                )
        if self.journal_kind is not None:
            override_required = _resolution_override_required(
                self.action_kind,
                self.direction,
            )
            if override_required and (
                self.direction_override is None
                or self.direction_override.review_id != self.operation_id
            ):
                raise ValueError(
                    "direction_override must bind the reviewed resolution operation."
                )
            if not override_required and self.direction_override is not None:
                raise ValueError(
                    "direction_override is invalid when configured direction permits "
                    "the reviewed resolution."
                )

    def __repr__(self) -> str:
        return "NotesSyncExecutionRequest(<private>)"


@dataclass(frozen=True, slots=True, repr=False)
class NotesSyncUndoRequest:
    """Private self-contained authority for one linked resolution Undo."""

    operation_id: str
    root_id: str
    binding_id: str
    source_operation_id: str
    recovery_id: str

    def __post_init__(self) -> None:
        for name, value in (
            ("operation_id", self.operation_id),
            ("root_id", self.root_id),
            ("binding_id", self.binding_id),
            ("source_operation_id", self.source_operation_id),
            ("recovery_id", self.recovery_id),
        ):
            validate_notes_sync_opaque_id(value, field_name=name)
        if self.operation_id != linked_undo_operation_id(
            self.root_id, self.source_operation_id
        ):
            raise ValueError("operation_id must be the deterministic linked Undo ID.")

    def __repr__(self) -> str:
        return "NotesSyncUndoRequest(<private>)"


@dataclass(frozen=True, slots=True, repr=False)
class NotesSyncExecutionResult:
    """Path-, content-, and hash-free result of one executor call."""

    operation_id: str
    state: NotesSyncOperationState
    recovery_required: bool
    reason_code: str | None = None
    choices: tuple[NotesSyncRecoveryChoice, ...] = ()

    def __post_init__(self) -> None:
        validate_notes_sync_opaque_id(self.operation_id, field_name="operation_id")
        if type(self.state) is not NotesSyncOperationState:
            raise TypeError("state must be a NotesSyncOperationState.")
        if type(self.recovery_required) is not bool:
            raise TypeError("recovery_required must be a boolean.")
        if (
            self.recovery_required
            and self.state is not NotesSyncOperationState.NEEDS_ATTENTION
        ):
            raise ValueError("recovery_required is only valid for attention.")
        validate_notes_sync_reason_code(self.reason_code)
        if type(self.choices) is not tuple or any(
            type(choice) is not NotesSyncRecoveryChoice for choice in self.choices
        ):
            raise TypeError("choices must be a tuple of NotesSyncRecoveryChoice.")
        expected = _ATTENTION_CHOICES if self.recovery_required else ()
        if self.choices != expected:
            raise ValueError("choices must match the durable operation state.")
        if self.state is NotesSyncOperationState.NEEDS_ATTENTION:
            if self.reason_code is None:
                raise ValueError("reason_code is required for attention.")
        elif self.reason_code is not None:
            raise ValueError("reason_code is only valid for attention.")

    def __repr__(self) -> str:
        return f"NotesSyncExecutionResult(state={self.state!r})"


@dataclass(frozen=True, slots=True, repr=False)
class NotesSyncUndoProjection:
    """Fresh private authority used to decorate one Undo projection."""

    undo_available: bool
    undo_reason: str | None
    state: str
    note_title: str | None
    relative_path: str | None

    def __post_init__(self) -> None:
        if type(self.undo_available) is not bool:
            raise TypeError("undo_available must be a boolean.")
        validate_notes_sync_reason_code(self.state)
        for value in (self.undo_reason, self.note_title, self.relative_path):
            if value is not None and type(value) is not str:
                raise TypeError("Undo projection labels must be strings or None.")

    def __repr__(self) -> str:
        return "NotesSyncUndoProjection(<private>)"


class _NoteAuthority(Protocol):
    async def observe(self, note_id: str) -> NotesSyncNoteSnapshot: ...

    async def replace(
        self,
        expected: NotesSyncNoteSnapshot,
        *,
        title: str,
        content: str,
    ) -> NotesSyncNoteSnapshot: ...

    async def create(
        self,
        *,
        note_id: str,
        title: str,
        content: str,
        keywords: tuple[str, ...] = (),
    ) -> NotesSyncNoteSnapshot: ...

    async def delete(self, expected: NotesSyncNoteSnapshot) -> None: ...

    async def create_or_verify_manual_folder(
        self, request: ManualFolderRequest
    ) -> VerifiedFolder: ...

    async def verify_manual_folder(
        self,
        request: ManualFolderRequest,
        expected: VerifiedFolder,
    ) -> VerifiedFolder: ...

    async def create_or_verify_conflict_note(
        self, request: ConflictNoteRequest
    ) -> NotesSyncNoteSnapshot: ...

    async def create_or_verify_manual_placement(
        self, request: ManualPlacementRequest
    ) -> VerifiedPlacement: ...

    async def verify_conflict_note(
        self, request: ConflictNoteRequest
    ) -> NotesSyncNoteSnapshot: ...

    async def verify_manual_placement(
        self, request: ManualPlacementRequest
    ) -> VerifiedPlacement: ...

    async def reconcile_managed_memberships(
        self,
        *,
        owner_id: str,
        desired: tuple[tuple[str, str], ...],
    ) -> None: ...


class _Filesystem(Protocol):
    def observe(self, *args: str) -> _FileSnapshot | tuple[_FileSnapshot, ...]: ...

    def replace(
        self,
        relative_path: str,
        text: str,
        *,
        expected: NotesSyncFileSnapshot,
        profile: NotesSyncSerializationProfile | None = None,
    ) -> NotesSyncFileSnapshot: ...

    def create(
        self,
        relative_path: str,
        text: str,
        *,
        profile: NotesSyncSerializationProfile,
    ) -> NotesSyncFileSnapshot: ...

    def delete(self, *, expected: NotesSyncFileSnapshot) -> None: ...

    def move(
        self,
        destination_path: str,
        *,
        expected: NotesSyncFileSnapshot,
    ) -> NotesSyncFileSnapshot: ...

    def resolve_cleanup(self, handle: NotesSyncPrivateCleanupHandle) -> None: ...


class NotesSyncExecutor:
    """Advance one reviewed operation through durable recovery stages.

    Callers must hold the root lease across store instances; executors sharing
    one store coalesce same-operation calls in process.
    """

    def __init__(
        self,
        store: NotesDeviceStateStore,
        note_authority: _NoteAuthority,
        filesystem: _Filesystem,
        *,
        recovery_capacity_bytes: int,
        after_stage: Callable[[NotesSyncOperationState], None] | None = None,
    ) -> None:
        if type(store) is not NotesDeviceStateStore:
            raise TypeError("store must be a NotesDeviceStateStore.")
        if type(recovery_capacity_bytes) is not int or recovery_capacity_bytes <= 0:
            raise ValueError("recovery_capacity_bytes must be positive.")
        self._store = store
        self._notes = note_authority
        self._filesystem = filesystem
        self._capacity = recovery_capacity_bytes
        self._after_stage = after_stage

    @staticmethod
    def stable_identity_digest(snapshot: _FileSnapshot) -> str:
        """Return the device-private binding fingerprint for one stable identity."""

        if type(snapshot) is WindowsNotesSyncObservation:
            return snapshot.stable_identity_digest
        if type(snapshot) is not NotesSyncFileSnapshot:
            raise TypeError("snapshot must be a supported private file observation.")
        identity = snapshot.observation.identity
        return NotesSyncExecutor.identity_digest(identity.device, identity.inode)

    @staticmethod
    def identity_digest(device: int, inode: int) -> str:
        """Return the binding fingerprint of one POSIX ``(device, inode)``.

        What :meth:`stable_identity_digest` computes for a POSIX snapshot,
        exposed for the caller that holds a bare descriptor stat and no
        snapshot yet: the runtime's claimed-identity check on a file about to
        be written (TASK-34789).

        It is not the only place a fingerprint is computed.
        ``notes_sync_filesystem._windows_stable_identity_digest`` repeats this
        formula for Windows observations (that module cannot import this
        one), and the legacy migration records a different one
        (``notes_sync_legacy``'s ``file-identity`` digest), which a migrated
        binding keeps until its first commit.
        """

        value = f"{device}\0{inode}".encode("ascii")
        return hashlib.sha256(value).hexdigest()

    async def execute(
        self,
        request: NotesSyncExecutionRequest,
    ) -> NotesSyncExecutionResult:
        """Execute a new reviewed operation or return its durable result."""

        return await self._serialized(
            request.operation_id,
            lambda: self._execute(request),
        )

    async def _execute(
        self,
        request: NotesSyncExecutionRequest,
    ) -> NotesSyncExecutionResult:
        """Run ``request``, or a new attempt if its entry was closed unlanded.

        TASK-34794: an automatic update's id is a hash of the observation it
        was planned from. A write that failed before it landed is settled by
        Recovery at the reviewed baseline, so the next pass observes the same
        state, derives the same id, and used to get the completed entry back:
        "up to date" over a stale file. A completed entry whose binding still
        holds this request's baseline now runs again as a new attempt under a
        derived id. That is safe even though a settle that cannot prove a
        landed write also leaves the binding unchanged: the same id means the
        same observation token (content digests, file identity, note
        version), which a landed write changes, so a fresh plan never repeats
        it; and an old request run again is refused by ``_validate_initial``'s
        exact re-observe and the guarded replace before anything is written.
        """

        try:
            closed = self._closed_unlanded(request)
        except Exception as exc:
            # Never the completed entry's answer on a failed look. Nothing
            # was admitted, so there is nothing to recover: the caller holds
            # the folder for review, as for any failure before admission.
            return NotesSyncExecutionResult(
                operation_id=request.operation_id,
                state=NotesSyncOperationState.NEEDS_ATTENTION,
                recovery_required=False,
                reason_code=self._bounded_reason(exc),
            )
        if not closed:
            return await self._run(request, allow_attention=False)
        operation_id = hashlib.sha256(
            f"retry\0{request.operation_id}".encode("ascii")
        ).hexdigest()
        attempt = replace(
            request,
            operation_id=operation_id,
            recovery_id=f"recovery-{operation_id}",
        )
        return await self._serialized(operation_id, lambda: self._execute(attempt))

    def _closed_unlanded(self, request: NotesSyncExecutionRequest) -> bool:
        """Whether ``request``'s completed entry left the binding where it was.

        A validator's refusal (a plain ``RuntimeError``) or an absent root or
        binding (``NotesDeviceStateError``) is not such an entry; ``_run``
        answers it as before. Any other error, such as a failed database
        read, propagates, so the caller never falls back to the completed
        answer.
        """

        if (
            type(request) is not NotesSyncExecutionRequest
            or request.journal_kind is not None
            or request.action_kind.value not in NOTES_SYNC_SETTLEABLE_ATTENTION_KINDS
        ):
            return False
        operation = self._store.find_operation(request.operation_id)
        if (
            operation is None
            or operation.state is not NotesSyncOperationState.COMPLETED
        ):
            return False
        try:
            self._validate_operation(request, operation)
            binding = self._require_owner_identity(request)
        except RuntimeError as refusal:
            if type(refusal) not in {RuntimeError, NotesDeviceStateError}:
                raise
            return False
        return self._holds_request_baseline(request, binding)

    async def resume(
        self,
        request: NotesSyncExecutionRequest | NotesSyncUndoRequest,
    ) -> NotesSyncExecutionResult:
        """Resume only when current authorities match reviewed or intended state."""

        if isinstance(request, NotesSyncUndoRequest):
            return await self._serialized(
                request.operation_id,
                lambda: self._run_undo(request, admit=False),
            )
        return await self._serialized(
            request.operation_id,
            lambda: self._run(request, allow_attention=True),
        )

    async def undo_resolution(
        self,
        root_id: str,
        source_operation_id: str,
        *,
        now: int | None = None,
    ) -> NotesSyncExecutionResult:
        """Admit or resume the deterministic linked Undo for one resolution."""

        validate_notes_sync_opaque_id(root_id, field_name="root_id")
        validate_notes_sync_opaque_id(
            source_operation_id, field_name="source_operation_id"
        )
        operation_id = linked_undo_operation_id(root_id, source_operation_id)

        async def run() -> NotesSyncExecutionResult:
            operation = self._store.find_operation(operation_id)
            if operation is not None:
                if operation.state is NotesSyncOperationState.COMPLETED:
                    return self._result(operation_id, operation.state)
                try:
                    request = await self._reconstruct_undo_request(operation)
                except Exception as error:
                    reason = self._undo_failure_reason(error)
                    self._persist_attention_best_effort(operation_id, reason)
                    return self._result(
                        operation_id,
                        NotesSyncOperationState.NEEDS_ATTENTION,
                        reason,
                    )
                return await self._run_undo(request, admit=False)
            source = self._store.get_operation(source_operation_id)
            if source.root_id != root_id:
                raise ValueError("wrong_root")
            if (
                source.kind not in _RESOLUTION_JOURNAL_ACTIONS
                or source.state is not NotesSyncOperationState.COMPLETED
                or source.binding_id is None
            ):
                return self._result(
                    operation_id,
                    NotesSyncOperationState.NEEDS_ATTENTION,
                    "undo_unavailable",
                )
            source_recovery = self._store.find_operation_recovery(source_operation_id)
            current_time = time.time_ns() if now is None else now
            if type(current_time) is not int or current_time <= 0:
                raise ValueError("now must be positive.")
            if source_recovery is None or source_recovery.expires_at <= current_time:
                return self._result(
                    operation_id,
                    NotesSyncOperationState.NEEDS_ATTENTION,
                    "undo_expired",
                )
            request = NotesSyncUndoRequest(
                operation_id,
                root_id,
                source.binding_id,
                source_operation_id,
                f"recovery-{operation_id}",
            )
            return await self._run_undo(request, admit=True, now=now)

        return await self._serialized(operation_id, run)

    async def inspect_resolution_undo(
        self,
        root_id: str,
        source_operation_id: str,
        *,
        now: int | None = None,
    ) -> NotesSyncUndoProjection:
        """Return fresh Undo availability and private display authority."""

        validate_notes_sync_opaque_id(root_id, field_name="root_id")
        validate_notes_sync_opaque_id(
            source_operation_id, field_name="source_operation_id"
        )
        current_time = time.time_ns() if now is None else now
        if type(current_time) is not int or current_time <= 0:
            raise ValueError("now must be positive.")
        source = self._store.get_operation(source_operation_id)
        if source.root_id != root_id:
            raise ValueError("wrong_root")
        linked_id = linked_undo_operation_id(root_id, source_operation_id)
        linked = self._store.find_operation(linked_id)
        if linked is not None and linked.state is NotesSyncOperationState.COMPLETED:
            title, relative_path = await self._projection_labels(source_operation_id)
            return NotesSyncUndoProjection(
                False, "Undone", "undone", title, relative_path
            )
        if linked is not None:
            try:
                recovery = self._store.load_operation_recovery(linked_id)
                self._require_recovery_envelope(linked, recovery)
                metadata = self._recovery_metadata(recovery)
                payload, source_metadata = self._undo_material(recovery, metadata)
                request = NotesSyncUndoRequest(
                    linked_id,
                    root_id,
                    linked.binding_id
                    or self._required_metadata_text(metadata, "binding_id"),
                    source_operation_id,
                    recovery.recovery_id,
                )
                stage = self._required_metadata_text(metadata, "undo_substage")
                if stage == "recovery_admitted":
                    await self._require_undo_post_authority(request, metadata)
                else:
                    note, file = await self._require_undo_restored(
                        payload, source_metadata, metadata
                    )
                    if stage in {
                        "binding_updated",
                        "copy_cleanup_complete",
                        "verified",
                    }:
                        self._require_undo_binding(request, note, file, source_metadata)
                    if metadata.get("source_kind") == "resolve_keep_both":
                        if stage in {"copy_cleanup_complete", "verified"}:
                            await self._require_undo_copy_missing(source_metadata)
                        else:
                            await self._require_undo_copy(
                                source_metadata,
                                base64.b64decode(
                                    str(payload["source_payload"]), validate=True
                                ),
                            )
                title, relative_path = await self._projection_labels_from_metadata(
                    source_metadata
                )
                return NotesSyncUndoProjection(
                    False,
                    "Undo in progress",
                    linked.state.value,
                    title,
                    relative_path,
                )
            except Exception as error:
                if not self._undo_inspection_proves_change(error):
                    return NotesSyncUndoProjection(
                        False, "Unavailable", "unavailable", None, None
                    )
                title, relative_path = await self._projection_labels(
                    source_operation_id
                )
                return NotesSyncUndoProjection(
                    False,
                    "Changed since resolution",
                    linked.state.value,
                    title,
                    relative_path,
                )
        source_recovery = self._store.find_operation_recovery(source_operation_id)
        if source_recovery is None or source_recovery.expires_at <= current_time:
            title, relative_path = await self._projection_labels(source_operation_id)
            return NotesSyncUndoProjection(
                False, "Undo expired", source.state.value, title, relative_path
            )
        try:
            metadata = self._recovery_metadata(source_recovery)
            note_id = self._required_metadata_text(metadata, "note_id")
            relative_path = self._required_metadata_text(metadata, "file_relative_path")
            note = await self._observe_note(note_id)
            file = await self._observe_file_path(relative_path)
            if not isinstance(file, NotesSyncFileSnapshot) or source.binding_id is None:
                raise RuntimeError("changed_since_resolution")
            binding = self._store.get_binding(source.binding_id)
            self._require_source_resolution_recovery(
                source, source_recovery, metadata, binding, note, file
            )
            if source.kind == "resolve_keep_both":
                await self._require_undo_copy(metadata, source_recovery.payload)
            return NotesSyncUndoProjection(
                True, None, source.state.value, note.title, relative_path
            )
        except Exception as error:
            if not self._undo_inspection_proves_change(error):
                return NotesSyncUndoProjection(
                    False, "Unavailable", "unavailable", None, None
                )
            title, relative_path = await self._projection_labels(source_operation_id)
            return NotesSyncUndoProjection(
                False,
                "Changed since resolution",
                source.state.value,
                title,
                relative_path,
            )

    @staticmethod
    def _undo_inspection_proves_change(error: Exception) -> bool:
        if type(error) is RuntimeError:
            return str(error) == "changed_since_resolution"
        if isinstance(error, NotesSyncAuthorityError):
            return error.reason_code in {
                "note_identity_changed",
                "note_missing",
                "note_scope_changed",
            }
        return (
            isinstance(error, NotesSyncFilesystemError)
            and error.reason_code == "missing_target"
        )

    @classmethod
    def _undo_failure_reason(cls, error: Exception) -> str:
        if cls._undo_inspection_proves_change(error):
            return "changed_since_resolution"
        reason = cls._bounded_reason(error)
        if reason in {
            "stale_observation",
            "binding_authority_changed",
            "postcondition_failed",
            "recovery_authority_changed",
        }:
            return "changed_since_resolution"
        if reason in {
            "note_observation_failed",
            "file_observation_failed",
            "root_unavailable",
            "root_not_directory",
            "root_link_or_reparse",
        }:
            return "unavailable"
        return reason

    async def _projection_labels(
        self, source_operation_id: str
    ) -> tuple[str | None, str | None]:
        try:
            source = self._store.find_operation(source_operation_id)
            recovery = self._store.find_operation_recovery(source_operation_id)
            if source is None or recovery is None:
                return None, None
            self._require_recovery_envelope(source, recovery)
            return await self._projection_labels_from_metadata(
                self._recovery_metadata(recovery)
            )
        except Exception:
            return None, None

    async def _projection_labels_from_metadata(
        self, metadata: dict[str, object]
    ) -> tuple[str | None, str | None]:
        note = await self._observe_note(
            self._required_metadata_text(metadata, "note_id")
        )
        relative_path = self._required_metadata_text(metadata, "file_relative_path")
        file = await self._observe_file_path(relative_path)
        if not isinstance(file, NotesSyncFileSnapshot):
            return note.title, None
        return note.title, file.observation.relative_path

    async def reconstruct_request(
        self,
        operation_id: str,
    ) -> NotesSyncExecutionRequest | NotesSyncUndoRequest:
        """Rebuild one private request from durable intent and fresh authorities."""

        operation = self._store.get_operation(operation_id)
        if operation.kind == "undo_resolution":
            return await self._reconstruct_undo_request(operation)
        resolution_action = _RESOLUTION_JOURNAL_ACTIONS.get(operation.kind)
        try:
            operation_action = resolution_action or NotesSyncActionKind(operation.kind)
        except ValueError:
            raise RuntimeError("recovery_authority_changed") from None
        if operation_action in {
            NotesSyncActionKind.CREATE_NOTE,
            NotesSyncActionKind.CREATE_FILE,
            NotesSyncActionKind.MOVE_FILE,
        }:
            return await self._reconstruct_new_request(operation)
        if (
            operation.state is NotesSyncOperationState.COMPLETED
            or operation.binding_id is None
            or operation.expected_note_version is None
            or operation.expected_file_digest is None
        ):
            raise RuntimeError("operation_already_completed")
        recovery = self._store.load_operation_recovery(operation_id)
        metadata = self._recovery_metadata(recovery)
        if resolution_action is not None:
            self._require_recovery_envelope(operation, recovery)
            reviewed_file_digest = self._reviewed_file_representation_digest(metadata)
        else:
            reviewed_file_digest = operation.expected_file_digest
        if operation.kind == "resolve_keep_both":
            self._require_keep_both_payload(recovery, metadata)
        try:
            action = NotesSyncActionKind(metadata["action"])
            direction = NotesSyncDirection(metadata["direction"])
            logical_folder_id = self._required_metadata_text(
                metadata, "logical_folder_id"
            )
            note_scope_id = self._required_metadata_text(metadata, "note_scope_id")
            note_id = self._required_metadata_text(metadata, "note_id")
            relative_path = self._required_metadata_text(metadata, "file_relative_path")
            desired_title = self._required_metadata_text(metadata, "desired_title")
            desired_keywords = _decoded_keywords(metadata.get("desired_keywords"))
            recovery_title = self._required_metadata_text(metadata, "recovery_title")
        except (KeyError, TypeError, ValueError):
            raise RuntimeError("recovery_authority_changed") from None
        if action is not operation_action or metadata.get("underlying_action_kind") != (
            action.value if resolution_action is not None else None
        ):
            raise RuntimeError("recovery_authority_changed")
        raw_override = metadata.get("direction_override")
        try:
            direction_override = (
                NotesSyncDirectionOverride(
                    review_id=raw_override["review_id"],
                    action_kind=NotesSyncActionKind(raw_override["action"]),
                    observation_token=raw_override["observation_token"],
                )
                if isinstance(raw_override, dict)
                else None
            )
        except (KeyError, TypeError, ValueError):
            raise RuntimeError("recovery_authority_changed") from None
        if resolution_action is not None:
            override_required = _resolution_override_required(action, direction)
            if (
                override_required
                and (
                    direction_override is None
                    or direction_override.review_id != operation.operation_id
                )
            ) or (not override_required and direction_override is not None):
                raise RuntimeError("recovery_authority_changed")
        current_note = await asyncio.to_thread(
            lambda: run_worker_coroutine(self._notes.observe(note_id))
        )
        current_file = await self._observe_reconstructed_file(
            relative_path,
            windows=metadata.get("windows_observation") is True,
        )
        binding = self._store.get_binding(operation.binding_id)
        reviewed_binding = metadata.get("binding")
        if not isinstance(reviewed_binding, dict):
            raise RuntimeError("recovery_authority_changed")
        if operation.state not in {
            NotesSyncOperationState.BINDING_UPDATED,
            NotesSyncOperationState.VERIFIED,
        } and not self._binding_matches_reviewed(binding, metadata):
            raise RuntimeError("recovery_authority_changed")
        if action is NotesSyncActionKind.UPDATE_NOTE:
            try:
                original_content = recovery.payload.decode("utf-8")
            except UnicodeDecodeError:
                raise RuntimeError("recovery_authority_changed") from None
            payload_digest = hashlib.sha256(recovery.payload).hexdigest()
            if (
                (
                    resolution_action is None
                    and (
                        # TASK-34000.2: the payload is the RAW note; a
                        # baseline may keep it raw or in represented form.
                        # TASK-34000.49: the admitted note's version
                        # (operation.expected_note_version) is NOT required
                        # to equal the journaled binding's note_version --
                        # a version-only move is admitted on the content
                        # baseline, and the journaled binding
                        # (_binding_matches_reviewed above), this payload
                        # digest and the exact re-observe on resume carry
                        # the invariant.
                        reviewed_binding.get("content_digest")
                        not in {
                            payload_digest,
                            represented_digest(
                                original_content,
                                self._decoded_binding_serialization(reviewed_binding),
                            ),
                        }
                    )
                )
                or self.stable_identity_digest(current_file)
                != reviewed_binding.get("stable_identity_digest")
                or _bound_file_serialization(current_file, binding.serialization)
                != binding.serialization
                or binding.serialization
                != self._decoded_binding_serialization(reviewed_binding)
            ):
                raise RuntimeError("recovery_authority_changed")
            note = NotesSyncNoteSnapshot(
                note_scope_id=note_scope_id,
                note_id=note_id,
                title=recovery_title,
                content=original_content,
                version=operation.expected_note_version,
                content_digest=payload_digest,
                updated_at=(
                    self._optional_metadata_text(metadata, "recovery_updated_at")
                    if operation.kind == "resolve_keep_both"
                    else None
                ),
            )
            file = current_file
            if _file_representation_digest(file) != reviewed_file_digest:
                raise RuntimeError("stale_observation")
        else:
            if type(current_file) is not NotesSyncFileSnapshot:
                raise RuntimeError("recovery_authority_changed")
            if (
                current_note.note_scope_id != note_scope_id
                or current_note.note_id != note_id
                or current_note.version != operation.expected_note_version
                or current_note.content_digest != metadata.get("desired_digest")
            ):
                raise RuntimeError("stale_observation")
            note = current_note
            file = self._reconstructed_original_file(
                relative_path,
                recovery.payload,
                reviewed_file_digest,
                metadata,
            )
            if (
                hashlib.sha256(recovery.payload).hexdigest() != reviewed_file_digest
                or (
                    resolution_action is None
                    and file.observation.content_digest
                    != reviewed_binding.get("content_digest")
                )
                or self.stable_identity_digest(file)
                != reviewed_binding.get("stable_identity_digest")
                or _bound_file_serialization(
                    file, self._decoded_binding_serialization(reviewed_binding)
                )
                != self._decoded_binding_serialization(reviewed_binding)
            ):
                raise RuntimeError("recovery_authority_changed")
        keep_both = None
        if operation.kind == "resolve_keep_both":
            try:
                keep_both = NotesSyncKeepBothAuthority(
                    parent_folder_id=self._required_metadata_text(
                        metadata, "conflict_parent_folder_id"
                    ),
                    parent_folder_name=self._required_metadata_text(
                        metadata, "conflict_parent_folder_name"
                    ),
                    root_folder_id=self._required_metadata_text(
                        metadata, "conflict_root_folder_id"
                    ),
                    root_folder_name=self._required_metadata_text(
                        metadata, "conflict_root_folder_name"
                    ),
                    copy_note_id=self._required_metadata_text(
                        metadata, "conflict_copy_note_id"
                    ),
                    copy_title=self._required_metadata_text(
                        metadata, "conflict_copy_title"
                    ),
                )
            except (KeyError, TypeError, ValueError):
                raise RuntimeError("recovery_authority_changed") from None
        return NotesSyncExecutionRequest(
            operation_id=operation.operation_id,
            root_id=operation.root_id,
            logical_folder_id=logical_folder_id,
            direction=direction,
            binding_id=operation.binding_id,
            observation_token=operation.observation_token,
            action_kind=action,
            note=note,
            file=file,
            desired_title=desired_title,
            desired_keywords=desired_keywords,
            recovery_id=recovery.recovery_id,
            recovery_expires_at=recovery.expires_at,
            journal_kind=(operation.kind if resolution_action is not None else None),
            direction_override=direction_override,
            keep_both=keep_both,
        )

    async def _reconstruct_new_request(
        self,
        operation: NotesSyncOperationRecord,
    ) -> NotesSyncExecutionRequest:
        if operation.state is NotesSyncOperationState.COMPLETED:
            raise RuntimeError("operation_already_completed")
        recovery = self._store.load_operation_recovery(operation.operation_id)
        metadata = self._recovery_metadata(recovery)
        try:
            action = NotesSyncActionKind(operation.kind)
            direction = NotesSyncDirection(metadata["direction"])
            logical_folder_id = self._required_metadata_text(
                metadata, "logical_folder_id"
            )
            note_scope_id = self._required_metadata_text(metadata, "note_scope_id")
            note_id = self._required_metadata_text(metadata, "note_id")
            file_path = self._required_metadata_text(metadata, "file_relative_path")
            desired_title = self._required_metadata_text(metadata, "desired_title")
            desired_keywords = _decoded_keywords(metadata.get("desired_keywords"))
        except (KeyError, TypeError, ValueError):
            raise RuntimeError("recovery_authority_changed") from None
        raw_override = metadata.get("direction_override")
        try:
            direction_override = (
                NotesSyncDirectionOverride(
                    review_id=raw_override["review_id"],
                    action_kind=NotesSyncActionKind(raw_override["action"]),
                    observation_token=raw_override["observation_token"],
                )
                if isinstance(raw_override, dict)
                else None
            )
        except (KeyError, TypeError, ValueError):
            raise RuntimeError("recovery_authority_changed") from None
        if direction_override is not None and (
            direction_override.action_kind is not action
            or direction_override.observation_token != operation.observation_token
        ):
            raise RuntimeError("recovery_authority_changed")
        note: NotesSyncNoteSnapshot | None
        file: _FileSnapshot | None
        candidate_profile: NotesSyncSerializationProfile | None = None
        if action is NotesSyncActionKind.CREATE_NOTE:
            windows_observation = metadata.get("windows_observation")
            windows = isinstance(windows_observation, dict)
            file = await self._observe_reconstructed_file(file_path, windows=windows)
            if (
                operation.expected_file_digest is None
                or _file_representation_digest(file) != operation.expected_file_digest
                or hashlib.sha256(recovery.payload).hexdigest()
                != operation.expected_file_digest
            ):
                raise RuntimeError("recovery_authority_changed")
            if windows and (
                type(file) is not WindowsNotesSyncObservation
                or file.stable_identity_digest
                != windows_observation.get("stable_identity_digest")
                or file.freshness_digest != windows_observation.get("freshness_digest")
            ):
                raise RuntimeError("recovery_authority_changed")
            if not windows and (
                type(file) is not NotesSyncFileSnapshot
                or file.reviewed_state
                != _decoded_reviewed_state(
                    file_path,
                    metadata.get("file_reviewed_state"),
                    recovery.payload,
                )
            ):
                raise RuntimeError("recovery_authority_changed")
            note = None
        elif action is NotesSyncActionKind.CREATE_FILE:
            note = await self._observe_note(note_id)
            if (
                note.note_scope_id != note_scope_id
                or note.note_id != note_id
                or operation.expected_note_version != note.version
                or note.content_digest != metadata.get("note_content_digest")
                or recovery.payload != b""
            ):
                raise RuntimeError("recovery_authority_changed")
            file = None
            candidate_profile = self._decoded_candidate_serialization(metadata)
        else:
            note = await self._observe_note(note_id)
            if (
                note.note_scope_id != note_scope_id
                or note.note_id != note_id
                or operation.expected_note_version != note.version
                or note.content_digest != metadata.get("note_content_digest")
            ):
                raise RuntimeError("recovery_authority_changed")
            file = self._reconstructed_original_file(
                file_path,
                recovery.payload,
                operation.expected_file_digest or "",
                metadata,
            )
            if (
                hashlib.sha256(recovery.payload).hexdigest()
                != operation.expected_file_digest
            ):
                raise RuntimeError("recovery_authority_changed")
        return NotesSyncExecutionRequest(
            operation_id=operation.operation_id,
            root_id=operation.root_id,
            logical_folder_id=logical_folder_id,
            direction=direction,
            binding_id=(
                operation.binding_id
                or self._required_metadata_text(metadata, "binding_id")
            ),
            observation_token=operation.observation_token,
            action_kind=action,
            note=note,
            file=file,
            desired_title=desired_title,
            desired_keywords=desired_keywords,
            recovery_id=recovery.recovery_id,
            recovery_expires_at=recovery.expires_at,
            direction_override=direction_override,
            candidate_note_scope_id=(note_scope_id if note is None else None),
            candidate_note_id=(note_id if note is None else None),
            candidate_relative_path=(file_path if file is None else None),
            candidate_serialization=candidate_profile,
            move_destination_relative_path=(
                metadata.get("move_destination_relative_path")
                if action is NotesSyncActionKind.MOVE_FILE
                else None
            ),
        )

    async def _reconstruct_undo_request(
        self,
        operation: NotesSyncOperationRecord,
    ) -> NotesSyncUndoRequest:
        if (
            operation.kind != "undo_resolution"
            or operation.binding_id is None
            or operation.state is NotesSyncOperationState.COMPLETED
        ):
            if operation.state is NotesSyncOperationState.COMPLETED:
                recovery = self._store.load_operation_recovery(operation.operation_id)
                self._require_recovery_envelope(operation, recovery)
                metadata = self._recovery_metadata(recovery)
                source_id = self._required_metadata_text(
                    metadata, "source_operation_id"
                )
                return NotesSyncUndoRequest(
                    operation.operation_id,
                    operation.root_id,
                    operation.binding_id
                    or self._required_metadata_text(metadata, "binding_id"),
                    source_id,
                    recovery.recovery_id,
                )
            raise RuntimeError("recovery_authority_changed")
        recovery = self._store.load_operation_recovery(operation.operation_id)
        self._require_recovery_envelope(operation, recovery)
        metadata = self._recovery_metadata(recovery)
        source_id = self._required_metadata_text(metadata, "source_operation_id")
        if (
            operation.observation_token != source_id
            or operation.operation_id
            != linked_undo_operation_id(operation.root_id, source_id)
        ):
            raise RuntimeError("recovery_authority_changed")
        self._undo_material(recovery, metadata)
        return NotesSyncUndoRequest(
            operation.operation_id,
            operation.root_id,
            operation.binding_id,
            source_id,
            recovery.recovery_id,
        )

    async def _run_undo(
        self,
        request: NotesSyncUndoRequest,
        *,
        admit: bool,
        now: int | None = None,
    ) -> NotesSyncExecutionResult:
        admitted = not admit
        try:
            if admit:
                if not await self._admit_undo(request, now=now):
                    return self._result(
                        request.operation_id,
                        NotesSyncOperationState.NEEDS_ATTENTION,
                        "recovery_capacity_exceeded",
                    )
                admitted = True
                self._stage(NotesSyncOperationState.RECOVERY_ADMITTED)
            operation = self._store.get_operation(request.operation_id)
            if operation.state is NotesSyncOperationState.COMPLETED:
                return self._result(request.operation_id, operation.state)
            if operation.state is NotesSyncOperationState.NEEDS_ATTENTION:
                self._restore_undo_operation_state(request.operation_id)
            return await self._advance_undo(request)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            reason = self._undo_failure_reason(error)
            if admitted:
                self._persist_attention_best_effort(request.operation_id, reason)
            return self._result(
                request.operation_id,
                NotesSyncOperationState.NEEDS_ATTENTION,
                reason,
            )

    async def _admit_undo(
        self,
        request: NotesSyncUndoRequest,
        *,
        now: int | None,
    ) -> bool:
        source = self._store.get_operation(request.source_operation_id)
        source_recovery = self._store.load_operation_recovery(
            request.source_operation_id
        )
        source_metadata = self._recovery_metadata(source_recovery)
        if (
            source.root_id != request.root_id
            or source.binding_id != request.binding_id
            or source.kind not in _RESOLUTION_JOURNAL_ACTIONS
            or source.state is not NotesSyncOperationState.COMPLETED
        ):
            raise RuntimeError("recovery_authority_changed")
        root = self._store.get_root(request.root_id)
        if root.state is not NotesSyncRootState.ACTIVE:
            raise RuntimeError("binding_authority_changed")
        binding = self._store.get_binding(request.binding_id)
        note_id = self._required_metadata_text(source_metadata, "note_id")
        relative_path = self._required_metadata_text(
            source_metadata, "file_relative_path"
        )
        note = await self._observe_note(note_id)
        file = await self._observe_file_path(relative_path)
        if not isinstance(file, NotesSyncFileSnapshot):
            raise RuntimeError("changed_since_resolution")
        if (
            binding.root_id != request.root_id
            or binding.state is not NotesSyncBindingState.ACTIVE
            or binding.note_id != note.note_id
            or binding.note_scope_id != note.note_scope_id
            or binding.normalized_relative_path != relative_path
            or not _note_matches_baseline(
                note, binding.content_digest, binding.serialization
            )
            or binding.serialization
            != _bound_file_serialization(file, binding.serialization)
            or binding.stable_identity_digest != self.stable_identity_digest(file)
        ):
            raise RuntimeError("changed_since_resolution")
        self._require_source_resolution_recovery(
            source,
            source_recovery,
            source_metadata,
            binding,
            note,
            file,
        )
        if source.kind == "resolve_keep_both":
            await self._require_undo_copy(source_metadata, source_recovery.payload)
        payload = json.dumps(
            {
                "post_file_payload": base64.b64encode(file.raw_bytes).decode("ascii"),
                "post_note_content": note.content,
                "source_payload": base64.b64encode(source_recovery.payload).decode(
                    "ascii"
                ),
            },
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        longest = max(map(len, UNDO_SUBSTAGES))
        metadata: dict[str, object] = {
            "binding_id": request.binding_id,
            "current_binding": self._encoded_binding(binding),
            "file_relative_path": relative_path,
            "post_file_representation_digest": file.representation_digest,
            "post_file_reviewed_state": _encoded_reviewed_state(file),
            "post_note_content_digest": note.content_digest,
            "post_note_scope_id": note.note_scope_id,
            "post_note_id": note.note_id,
            "post_note_title": note.title,
            "post_note_updated_at": note.updated_at,
            "post_note_version": note.version,
            "post_authority_digest": self._resolution_authority_digest(
                binding, note, file
            ),
            "restored_authority_digest": "",
            "restored_authority_digest_padding": " " * 64,
            "source_kind": source.kind,
            "source_metadata": base64.b64encode(source_recovery.metadata).decode(
                "ascii"
            ),
            "source_operation_id": request.source_operation_id,
            "undo_payload_digest": hashlib.sha256(payload).hexdigest(),
            "undo_substage": "recovery_admitted",
            "undo_substage_padding": " " * (longest - len("recovery_admitted")),
        }
        encoded_metadata = _encode_recovery_intent(metadata)
        transaction_time = time.time_ns() if now is None else now
        try:
            decision = self._store.admit_operation_recovery(
                NotesSyncOperationRecord(
                    operation_id=request.operation_id,
                    root_id=request.root_id,
                    binding_id=request.binding_id,
                    kind="undo_resolution",
                    state=NotesSyncOperationState.PENDING,
                    reason_code=None,
                    observation_token=request.source_operation_id,
                    expected_note_version=note.version,
                    expected_file_digest=notes_sync_recovery_envelope_digest(
                        "undo_resolution", payload, encoded_metadata
                    ),
                ),
                NotesSyncRecoveryRecord(
                    recovery_id=request.recovery_id,
                    operation_id=request.operation_id,
                    payload=payload,
                    metadata=encoded_metadata,
                    expires_at=source_recovery.expires_at,
                ),
                capacity_bytes=self._capacity,
                retention_ns=CONFLICT_RECOVERY_RETENTION_NS,
                required_source_operation_id=request.source_operation_id,
                required_source_expires_after=transaction_time,
            )
        except NotesDeviceStateError as error:
            if str(error) == "undo_expired":
                raise RuntimeError("undo_expired") from None
            raise
        return decision.admitted

    @staticmethod
    def _encoded_binding(binding: NotesSyncBindingRecord) -> dict[str, object]:
        return {
            "binding_id": binding.binding_id,
            "content_digest": binding.content_digest,
            "normalized_relative_path": binding.normalized_relative_path,
            "note_id": binding.note_id,
            "note_scope_id": binding.note_scope_id,
            "note_version": binding.note_version,
            "root_id": binding.root_id,
            "serialization": {
                "final_newline": binding.serialization.final_newline,
                "mode": binding.serialization.mode,
                "newline": binding.serialization.newline,
                "utf8_bom": binding.serialization.utf8_bom,
            },
            "stable_identity_digest": binding.stable_identity_digest,
            "state": binding.state.value,
        }

    def _resolution_authority_digest(
        self,
        binding: NotesSyncBindingRecord,
        note: NotesSyncNoteSnapshot,
        file: NotesSyncFileSnapshot | WindowsNotesSyncObservation,
    ) -> str:
        authority = self._note_file_authority(note, file)
        authority["binding"] = self._encoded_binding(binding)
        return hashlib.sha256(_encode_recovery_intent(authority)).hexdigest()

    def _note_file_authority(
        self,
        note: NotesSyncNoteSnapshot,
        file: NotesSyncFileSnapshot | WindowsNotesSyncObservation,
    ) -> dict[str, object]:
        file_authority: dict[str, object] = {
            "content_digest": _file_content_digest(file),
            "relative_path": _file_relative_path(file),
            "representation_digest": _file_representation_digest(file),
            "serialization": {
                "final_newline": _file_serialization(file).final_newline,
                "mode": _file_serialization(file).mode,
                "newline": _file_serialization(file).newline,
                "utf8_bom": _file_serialization(file).utf8_bom,
            },
            "stable_identity_digest": self.stable_identity_digest(file),
        }
        if type(file) is NotesSyncFileSnapshot:
            file_authority["reviewed_state"] = _encoded_reviewed_state(file)
        else:
            file_authority["freshness_digest"] = file.freshness_digest
        return {
            "file": file_authority,
            "note": {
                "content_digest": note.content_digest,
                "note_id": note.note_id,
                "note_scope_id": note.note_scope_id,
                "title": note.title,
                "updated_at": note.updated_at,
                "version": note.version,
            },
        }

    def _note_file_authority_digest(
        self,
        note: NotesSyncNoteSnapshot,
        file: NotesSyncFileSnapshot | WindowsNotesSyncObservation,
    ) -> str:
        return hashlib.sha256(
            _encode_recovery_intent(self._note_file_authority(note, file))
        ).hexdigest()

    def _require_source_resolution_recovery(
        self,
        source: NotesSyncOperationRecord,
        recovery: NotesSyncRecoveryRecord,
        metadata: dict[str, object],
        binding: NotesSyncBindingRecord,
        note: NotesSyncNoteSnapshot,
        file: NotesSyncFileSnapshot,
    ) -> None:
        self._require_recovery_envelope(source, recovery)
        action = _RESOLUTION_JOURNAL_ACTIONS[source.kind]
        reviewed_binding = metadata.get("binding")
        if not isinstance(reviewed_binding, dict):
            raise RuntimeError("recovery_authority_changed")
        payload_digest = hashlib.sha256(recovery.payload).hexdigest()
        if (
            recovery.operation_id != source.operation_id
            or metadata.get("action") != action.value
            or metadata.get("underlying_action_kind") != action.value
            or metadata.get("note_id") != note.note_id
            or metadata.get("note_scope_id") != note.note_scope_id
            or metadata.get("file_relative_path") != file.observation.relative_path
            or source.expected_note_version != metadata.get("reviewed_note_version")
            or payload_digest != metadata.get("recovery_payload_digest")
        ):
            raise RuntimeError("recovery_authority_changed")
        if action is NotesSyncActionKind.UPDATE_NOTE:
            valid_payload = True
        else:
            valid_payload = payload_digest == self._reviewed_file_representation_digest(
                metadata
            )
            reviewed = _decoded_reviewed_state(
                file.observation.relative_path,
                metadata.get("file_reviewed_state"),
                recovery.payload,
            )
            identity = hashlib.sha256(
                f"{reviewed.identity.device}\0{reviewed.identity.inode}".encode("ascii")
            ).hexdigest()
            valid_payload = (
                valid_payload
                and identity == reviewed_binding.get("stable_identity_digest")
                and reviewed.mode
                == self._decoded_binding_serialization(reviewed_binding).mode
            )
        post_digest = metadata.get("resolution_post_authority_digest")
        if (
            not valid_payload
            or type(post_digest) is not str
            or len(post_digest) != 64
            or metadata.get("resolution_post_authority_digest_padding") != ""
        ):
            raise RuntimeError("recovery_authority_changed")
        if post_digest != self._resolution_authority_digest(binding, note, file):
            raise RuntimeError("changed_since_resolution")

    def _undo_material(
        self,
        recovery: NotesSyncRecoveryRecord,
        metadata: dict[str, object],
    ) -> tuple[dict[str, object], dict[str, object]]:
        if (
            metadata.get("undo_payload_digest")
            != hashlib.sha256(recovery.payload).hexdigest()
        ):
            raise RuntimeError("recovery_authority_changed")
        stage = metadata.get("undo_substage")
        longest = max(map(len, UNDO_SUBSTAGES))
        if (
            type(stage) is not str
            or stage not in UNDO_SUBSTAGES
            or metadata.get("undo_substage_padding") != " " * (longest - len(stage))
        ):
            raise RuntimeError("recovery_authority_changed")
        try:
            payload = json.loads(recovery.payload.decode("utf-8"))
            encoded_source = metadata["source_metadata"]
            if not isinstance(payload, dict) or type(encoded_source) is not str:
                raise ValueError
            source_metadata = json.loads(
                base64.b64decode(encoded_source, validate=True).decode("utf-8")
            )
            if not isinstance(source_metadata, dict):
                raise ValueError
            for field in (
                "post_file_payload",
                "post_note_content",
                "source_payload",
            ):
                if type(payload.get(field)) is not str:
                    raise ValueError
        except (
            KeyError,
            TypeError,
            ValueError,
            UnicodeDecodeError,
            json.JSONDecodeError,
        ):
            raise RuntimeError("recovery_authority_changed") from None
        return payload, source_metadata

    async def _advance_undo(
        self,
        request: NotesSyncUndoRequest,
    ) -> NotesSyncExecutionResult:
        while True:
            operation = self._store.get_operation(request.operation_id)
            recovery = self._store.load_operation_recovery(request.operation_id)
            self._require_recovery_envelope(operation, recovery)
            metadata = self._recovery_metadata(recovery)
            payload, source_metadata = self._undo_material(recovery, metadata)
            if operation.state is NotesSyncOperationState.RECOVERY_ADMITTED:
                restored = await self._undo_restore_already_applied(
                    request, payload, source_metadata, metadata
                )
                if restored:
                    cancelled = False
                else:
                    await self._require_undo_post_authority(request, metadata)
                    _, cancelled = await self._joined_thread_call(
                        lambda: run_worker_coroutine(
                            self._restore_undo_authority_anchored(
                                request, payload, source_metadata
                            )
                        )
                    )
                note, file = await self._require_undo_restored(
                    payload, source_metadata, metadata
                )
                self._require_current_recovery_envelope(request.operation_id)
                self._store.transition_operation(
                    request.operation_id,
                    NotesSyncOperationState.FIRST_AUTHORITY_APPLIED,
                )
                self._checkpoint_undo(
                    request,
                    "recovery_admitted",
                    "authority_restored",
                    restored_authority_digest=self._note_file_authority_digest(
                        note, file
                    ),
                )
                self._stage(NotesSyncOperationState.FIRST_AUTHORITY_APPLIED)
                if cancelled:
                    raise asyncio.CancelledError
                continue
            if operation.state is NotesSyncOperationState.FIRST_AUTHORITY_APPLIED:
                if metadata.get("undo_substage") == "recovery_admitted":
                    note, file = await self._require_undo_restored(
                        payload, source_metadata, metadata
                    )
                    self._checkpoint_undo(
                        request,
                        "recovery_admitted",
                        "authority_restored",
                        restored_authority_digest=self._note_file_authority_digest(
                            note, file
                        ),
                    )
                await self._verify_undo_opposite(payload, source_metadata, metadata)
                self._require_current_recovery_envelope(request.operation_id)
                self._store.transition_operation(
                    request.operation_id,
                    NotesSyncOperationState.SECOND_AUTHORITY_APPLIED,
                )
                self._checkpoint_undo(
                    request, "authority_restored", "opposite_verified"
                )
                self._stage(NotesSyncOperationState.SECOND_AUTHORITY_APPLIED)
                continue
            if operation.state is NotesSyncOperationState.SECOND_AUTHORITY_APPLIED:
                if metadata.get("undo_substage") == "authority_restored":
                    await self._verify_undo_opposite(payload, source_metadata, metadata)
                    self._checkpoint_undo(
                        request, "authority_restored", "opposite_verified"
                    )
                note, file = await self._require_undo_restored(
                    payload, source_metadata, metadata
                )
                binding = self._store.get_binding(request.binding_id)
                original = source_metadata.get("binding")
                if not isinstance(original, dict):
                    raise RuntimeError("recovery_authority_changed")
                replacement = replace(
                    binding,
                    normalized_relative_path=self._required_metadata_text(
                        source_metadata, "file_relative_path"
                    ),
                    stable_identity_digest=self.stable_identity_digest(file),
                    serialization=self._decoded_binding_serialization(original),
                    content_digest=self._required_metadata_text(
                        original, "content_digest"
                    ),
                    note_version=note.version,
                    state=NotesSyncBindingState.ACTIVE,
                )
                _, cancelled = await self._joined_thread_call(
                    lambda: self._commit_undo_binding_anchored(
                        request.operation_id, binding, replacement
                    )
                )
                self._checkpoint_undo(request, "opposite_verified", "binding_updated")
                self._stage(NotesSyncOperationState.BINDING_UPDATED)
                if cancelled:
                    raise asyncio.CancelledError
                continue
            if operation.state is NotesSyncOperationState.BINDING_UPDATED:
                stage = metadata.get("undo_substage")
                if stage == "opposite_verified":
                    note, file = await self._require_undo_restored(
                        payload, source_metadata, metadata
                    )
                    self._require_undo_binding(request, note, file, source_metadata)
                    self._checkpoint_undo(
                        request, "opposite_verified", "binding_updated"
                    )
                    stage = "binding_updated"
                if stage == "binding_updated":
                    if metadata.get("source_kind") == "resolve_keep_both":
                        _, cancelled = await self._joined_thread_call(
                            lambda: run_worker_coroutine(
                                self._cleanup_undo_copy_anchored(
                                    request.operation_id, source_metadata, payload
                                )
                            )
                        )
                    else:
                        cancelled = False
                    self._checkpoint_undo(
                        request, "binding_updated", "copy_cleanup_complete"
                    )
                    if cancelled:
                        raise asyncio.CancelledError
                self._require_current_recovery_envelope(request.operation_id)
                self._store.transition_operation(
                    request.operation_id,
                    NotesSyncOperationState.VERIFIED,
                )
                self._checkpoint_undo(request, "copy_cleanup_complete", "verified")
                self._stage(NotesSyncOperationState.VERIFIED)
                continue
            if operation.state is NotesSyncOperationState.VERIFIED:
                stage = metadata.get("undo_substage")
                if stage == "binding_updated":
                    if metadata.get("source_kind") == "resolve_keep_both":
                        await self._cleanup_undo_copy_anchored(
                            request.operation_id, source_metadata, payload
                        )
                    self._checkpoint_undo(
                        request, "binding_updated", "copy_cleanup_complete"
                    )
                    stage = "copy_cleanup_complete"
                if stage == "copy_cleanup_complete":
                    self._checkpoint_undo(request, "copy_cleanup_complete", "verified")
                note, file = await self._require_undo_restored(
                    payload, source_metadata, metadata
                )
                self._require_undo_binding(request, note, file, source_metadata)
                if metadata.get("source_kind") == "resolve_keep_both":
                    await self._require_undo_copy_missing(source_metadata)
                self._require_current_recovery_envelope(request.operation_id)
                self._store.transition_operation(
                    request.operation_id,
                    NotesSyncOperationState.COMPLETED,
                )
                return self._result(
                    request.operation_id, NotesSyncOperationState.COMPLETED
                )
            if operation.state is NotesSyncOperationState.COMPLETED:
                return self._result(request.operation_id, operation.state)
            raise RuntimeError("changed_since_resolution")

    def _checkpoint_undo(
        self,
        request: NotesSyncUndoRequest,
        current: str,
        following: str,
        *,
        restored_authority_digest: str | None = None,
    ) -> None:
        recovery = self._store.load_operation_recovery(request.operation_id)
        self._store.advance_undo_substage(
            operation_id=request.operation_id,
            recovery_id=request.recovery_id,
            expected_substage=current,
            next_substage=following,
            expected_metadata_length=len(recovery.metadata),
            restored_authority_digest=restored_authority_digest,
        )

    def _restore_undo_operation_state(self, operation_id: str) -> None:
        self._require_current_recovery_envelope(operation_id)
        recovery = self._store.load_operation_recovery(operation_id)
        metadata = self._recovery_metadata(recovery)
        stage = metadata.get("undo_substage")
        if type(stage) is not str:
            raise RuntimeError("recovery_authority_changed")
        target = {
            "recovery_admitted": NotesSyncOperationState.RECOVERY_ADMITTED,
            "authority_restored": NotesSyncOperationState.FIRST_AUTHORITY_APPLIED,
            "opposite_verified": NotesSyncOperationState.SECOND_AUTHORITY_APPLIED,
            "binding_updated": NotesSyncOperationState.BINDING_UPDATED,
            "copy_cleanup_complete": NotesSyncOperationState.BINDING_UPDATED,
            "verified": NotesSyncOperationState.VERIFIED,
        }.get(stage)
        if target is None:
            raise RuntimeError("recovery_authority_changed")
        current = self._store.transition_operation(
            operation_id, NotesSyncOperationState.RECOVERY_ADMITTED
        ).state
        for state in (
            NotesSyncOperationState.FIRST_AUTHORITY_APPLIED,
            NotesSyncOperationState.SECOND_AUTHORITY_APPLIED,
            NotesSyncOperationState.BINDING_UPDATED,
            NotesSyncOperationState.VERIFIED,
        ):
            if current is target:
                break
            current = self._store.transition_operation(operation_id, state).state

    async def _require_undo_post_authority(
        self,
        request: NotesSyncUndoRequest,
        metadata: dict[str, object],
    ) -> None:
        note = await self._observe_note(
            self._required_metadata_text(metadata, "post_note_id")
        )
        file = await self._observe_file_path(
            self._required_metadata_text(metadata, "file_relative_path")
        )
        if not isinstance(file, NotesSyncFileSnapshot):
            raise RuntimeError("changed_since_resolution")
        binding = self._store.get_binding(request.binding_id)
        if self._encoded_binding(binding) != metadata.get(
            "current_binding"
        ) or self._resolution_authority_digest(
            binding, note, file
        ) != self._required_metadata_text(metadata, "post_authority_digest"):
            raise RuntimeError("changed_since_resolution")

    async def _undo_restore_already_applied(
        self,
        request: NotesSyncUndoRequest,
        payload: dict[str, object],
        source_metadata: dict[str, object],
        metadata: dict[str, object],
    ) -> bool:
        try:
            note, file = await self._require_undo_restored(
                payload, source_metadata, metadata
            )
        except RuntimeError as error:
            if str(error) == "changed_since_resolution":
                return False
            raise
        return self._encoded_binding(
            self._store.get_binding(request.binding_id)
        ) == metadata.get("current_binding") and bool(note and file)

    async def _restore_undo_authority(
        self,
        request: NotesSyncUndoRequest,
        payload: dict[str, object],
        source_metadata: dict[str, object],
    ) -> None:
        action = NotesSyncActionKind(
            self._required_metadata_text(source_metadata, "underlying_action_kind")
        )
        source_payload = base64.b64decode(str(payload["source_payload"]), validate=True)
        note_id = self._required_metadata_text(source_metadata, "note_id")
        relative_path = self._required_metadata_text(
            source_metadata, "file_relative_path"
        )
        if action is NotesSyncActionKind.UPDATE_NOTE:
            current = await self._observe_note(note_id)
            original_digest = hashlib.sha256(source_payload).hexdigest()
            if (
                current.content_digest == original_digest
                and current.title
                == self._required_metadata_text(source_metadata, "recovery_title")
            ):
                return
            if current.version != self._required_metadata_int(
                self._recovery_metadata(
                    self._store.load_operation_recovery(request.operation_id)
                ),
                "post_note_version",
            ) or current.content_digest != self._required_metadata_text(
                self._recovery_metadata(
                    self._store.load_operation_recovery(request.operation_id)
                ),
                "post_note_content_digest",
            ):
                raise RuntimeError("changed_since_resolution")
            self._require_current_recovery_envelope(request.operation_id)
            await self._notes.replace(
                current,
                title=self._required_metadata_text(source_metadata, "recovery_title"),
                content=source_payload.decode("utf-8"),
            )
            return
        current_file = await self._observe_file_path(relative_path)
        if not isinstance(current_file, NotesSyncFileSnapshot):
            raise RuntimeError("changed_since_resolution")
        if current_file.raw_bytes == source_payload:
            return
        post_payload = base64.b64decode(
            str(payload["post_file_payload"]), validate=True
        )
        if current_file.raw_bytes != post_payload:
            raise RuntimeError("changed_since_resolution")
        original = source_metadata.get("binding")
        if not isinstance(original, dict):
            raise RuntimeError("recovery_authority_changed")
        self._require_current_recovery_envelope(request.operation_id)
        await asyncio.to_thread(
            self._filesystem.replace,
            relative_path,
            _logical_text(
                source_payload, self._decoded_binding_serialization(original)
            ),
            expected=current_file,
        )

    async def _restore_undo_authority_anchored(
        self,
        request: NotesSyncUndoRequest,
        payload: dict[str, object],
        source_metadata: dict[str, object],
    ) -> None:
        self._require_current_recovery_envelope(request.operation_id)
        await self._restore_undo_authority(request, payload, source_metadata)

    def _commit_undo_binding_anchored(
        self,
        operation_id: str,
        expected: NotesSyncBindingRecord,
        replacement: NotesSyncBindingRecord,
    ) -> None:
        self._require_current_recovery_envelope(operation_id)
        self._store.commit_binding_stage(
            operation_id,
            expected=expected,
            replacement=replacement,
        )

    async def _verify_undo_opposite(
        self,
        payload: dict[str, object],
        source_metadata: dict[str, object],
        metadata: dict[str, object],
    ) -> None:
        action = NotesSyncActionKind(
            self._required_metadata_text(source_metadata, "underlying_action_kind")
        )
        if action is NotesSyncActionKind.UPDATE_NOTE:
            file = await self._observe_file_path(
                self._required_metadata_text(source_metadata, "file_relative_path")
            )
            current_binding = metadata.get("current_binding")
            if not isinstance(current_binding, dict):
                raise RuntimeError("recovery_authority_changed")
            if (
                not isinstance(file, NotesSyncFileSnapshot)
                or file.raw_bytes
                != base64.b64decode(str(payload["post_file_payload"]), validate=True)
                or file.representation_digest
                != self._required_metadata_text(
                    metadata, "post_file_representation_digest"
                )
                or _encoded_reviewed_state(file)
                != metadata.get("post_file_reviewed_state")
                or _bound_file_serialization(
                    file, self._decoded_binding_serialization(current_binding)
                )
                != self._decoded_binding_serialization(current_binding)
                or self.stable_identity_digest(file)
                != self._required_metadata_text(
                    current_binding, "stable_identity_digest"
                )
            ):
                raise RuntimeError("changed_since_resolution")
        else:
            note = await self._observe_note(
                self._required_metadata_text(source_metadata, "note_id")
            )
            if (
                note.content != payload["post_note_content"]
                or note.content_digest
                != self._required_metadata_text(metadata, "post_note_content_digest")
                or note.note_scope_id
                != self._required_metadata_text(metadata, "post_note_scope_id")
                or note.note_id
                != self._required_metadata_text(metadata, "post_note_id")
                or note.title
                != self._required_metadata_text(metadata, "post_note_title")
                or note.updated_at != metadata.get("post_note_updated_at")
                or note.version
                != self._required_metadata_int(metadata, "post_note_version")
            ):
                raise RuntimeError("changed_since_resolution")

    async def _require_undo_restored(
        self,
        payload: dict[str, object],
        source_metadata: dict[str, object],
        metadata: dict[str, object],
    ) -> tuple[NotesSyncNoteSnapshot, NotesSyncFileSnapshot]:
        note = await self._observe_note(
            self._required_metadata_text(source_metadata, "note_id")
        )
        file = await self._observe_file_path(
            self._required_metadata_text(source_metadata, "file_relative_path")
        )
        if not isinstance(file, NotesSyncFileSnapshot):
            raise RuntimeError("changed_since_resolution")
        source_payload = base64.b64decode(str(payload["source_payload"]), validate=True)
        action = NotesSyncActionKind(
            self._required_metadata_text(source_metadata, "underlying_action_kind")
        )
        if action is NotesSyncActionKind.UPDATE_NOTE:
            if (
                note.note_scope_id
                != self._required_metadata_text(source_metadata, "note_scope_id")
                or note.note_id
                != self._required_metadata_text(source_metadata, "note_id")
                or note.title
                != self._required_metadata_text(source_metadata, "recovery_title")
                or note.content_digest != hashlib.sha256(source_payload).hexdigest()
            ):
                raise RuntimeError("changed_since_resolution")
        else:
            original = source_metadata.get("binding")
            if not isinstance(original, dict):
                raise RuntimeError("recovery_authority_changed")
            if (
                file.raw_bytes != source_payload
                or file.observation.relative_path
                != self._required_metadata_text(source_metadata, "file_relative_path")
                or _bound_file_serialization(
                    file, self._decoded_binding_serialization(original)
                )
                != self._decoded_binding_serialization(original)
            ):
                raise RuntimeError("changed_since_resolution")
        await self._verify_undo_opposite(payload, source_metadata, metadata)
        restored_digest = metadata.get("restored_authority_digest")
        if (
            type(restored_digest) is not str
            or type(metadata.get("restored_authority_digest_padding")) is not str
            or metadata.get("restored_authority_digest_padding")
            != " " * (64 - len(restored_digest))
            or (
                restored_digest
                and restored_digest != self._note_file_authority_digest(note, file)
            )
        ):
            raise RuntimeError("changed_since_resolution")
        return note, file

    async def _require_undo_copy(
        self,
        source_metadata: dict[str, object],
        source_payload: bytes,
    ) -> NotesSyncNoteSnapshot:
        copy = await self._observe_note(
            self._required_metadata_text(source_metadata, "conflict_copy_note_id")
        )
        raw_version = source_metadata.get("conflict_copy_note_version")
        if (
            type(raw_version) is not str
            or str(copy.version) != raw_version
            or copy.title
            != self._required_metadata_text(source_metadata, "conflict_copy_title")
            or copy.content != source_payload.decode("utf-8")
        ):
            raise RuntimeError("changed_since_resolution")
        placement = await self._notes.verify_manual_placement(
            ManualPlacementRequest(
                self._required_metadata_text(
                    source_metadata, "conflict_root_actual_folder_id"
                ),
                copy.note_id,
                copy.version,
            )
        )
        raw_placement_version = source_metadata.get("conflict_placement_version")
        if (
            type(raw_placement_version) is not str
            or placement.membership_id
            != self._required_metadata_text(
                source_metadata, "conflict_placement_membership_id"
            )
            or str(placement.version) != raw_placement_version
            or placement.note_id != copy.note_id
            or placement.folder_id
            != self._required_metadata_text(
                source_metadata, "conflict_root_actual_folder_id"
            )
        ):
            raise RuntimeError("changed_since_resolution")
        return copy

    async def _cleanup_undo_copy(
        self,
        source_metadata: dict[str, object],
        payload: dict[str, object],
        *,
        operation_id: str | None = None,
    ) -> None:
        source_payload = base64.b64decode(str(payload["source_payload"]), validate=True)
        try:
            copy = await self._require_undo_copy(source_metadata, source_payload)
        except NotesSyncAuthorityError as error:
            if error.reason_code == "note_missing":
                return
            raise
        if operation_id is not None:
            self._require_current_recovery_envelope(operation_id)
        await self._notes.delete(copy)

    async def _cleanup_undo_copy_anchored(
        self,
        operation_id: str,
        source_metadata: dict[str, object],
        payload: dict[str, object],
    ) -> None:
        self._require_current_recovery_envelope(operation_id)
        await self._cleanup_undo_copy(
            source_metadata, payload, operation_id=operation_id
        )

    async def _require_undo_copy_missing(
        self,
        source_metadata: dict[str, object],
    ) -> None:
        note_id = self._required_metadata_text(source_metadata, "conflict_copy_note_id")
        try:
            await self._observe_note(note_id)
        except NotesSyncAuthorityError as error:
            if error.reason_code == "note_missing":
                return
            raise
        raise RuntimeError("changed_since_resolution")

    def _require_undo_binding(
        self,
        request: NotesSyncUndoRequest,
        note: NotesSyncNoteSnapshot,
        file: NotesSyncFileSnapshot,
        source_metadata: dict[str, object],
    ) -> None:
        binding = self._store.get_binding(request.binding_id)
        original = source_metadata.get("binding")
        if not isinstance(original, dict):
            raise RuntimeError("recovery_authority_changed")
        if (
            binding.root_id != request.root_id
            or binding.note_id != note.note_id
            or binding.note_scope_id != note.note_scope_id
            or binding.normalized_relative_path
            != self._required_metadata_text(source_metadata, "file_relative_path")
            or binding.state is not NotesSyncBindingState.ACTIVE
            or binding.content_digest
            != self._required_metadata_text(original, "content_digest")
            or binding.serialization != self._decoded_binding_serialization(original)
            or binding.stable_identity_digest != self.stable_identity_digest(file)
        ):
            raise RuntimeError("changed_since_resolution")

    async def resolve_filesystem_cleanup(
        self,
        operation_id: str,
    ) -> NotesSyncExecutionResult:
        """Resolve one persisted private filesystem cleanup authority."""

        return await self._serialized(
            operation_id,
            lambda: self._resolve_filesystem_cleanup(operation_id),
        )

    async def _resolve_filesystem_cleanup(
        self,
        operation_id: str,
    ) -> NotesSyncExecutionResult:
        operation = self._store.get_operation(operation_id)
        if operation.state is not NotesSyncOperationState.NEEDS_ATTENTION:
            raise RuntimeError("operation_needs_attention")
        recovery = self._store.load_operation_recovery(operation_id)
        if operation.kind in _RESOLUTION_JOURNAL_ACTIONS:
            self._require_recovery_envelope(operation, recovery)
        metadata = self._recovery_metadata(recovery)
        if metadata.get("cleanup_pending") is not True:
            raise RuntimeError("recovery_authority_changed")
        relative_path = metadata.get("cleanup_relative_path")
        cleanup_reason = metadata.get("cleanup_reason_code")
        cleanup_identity = self._decoded_cleanup_identity(
            metadata.get("cleanup_identity")
        )
        resolver = getattr(self._filesystem, "resolve_cleanup", None)
        if (
            type(relative_path) is not str
            or type(cleanup_reason) is not str
            or cleanup_reason != operation.reason_code
            or not callable(resolver)
        ):
            raise RuntimeError("recovery_authority_changed")
        relative_path = normalize_notes_sync_relative_path(relative_path)
        handle = NotesSyncPrivateCleanupHandle(
            relative_path,
            cleanup_reason,
            cleanup_identity,
        )
        try:
            _, cancelled = await self._joined_thread_call(lambda: resolver(handle))
        except NotesSyncFilesystemPartialError as error:
            self._set_cleanup_intent(metadata, error.cleanup_handle, error.reason_code)
            encoded = _encode_recovery_intent(metadata)
            self._store.mark_operation_partial_attention(
                operation_id,
                recovery.recovery_id,
                error.reason_code,
                encoded,
                capacity_bytes=self._capacity,
            )
            return self._result(
                operation_id,
                NotesSyncOperationState.NEEDS_ATTENTION,
                error.reason_code,
            )
        if cancelled:
            self._persist_attention_best_effort(
                operation_id, "cancelled_after_admission"
            )
            raise asyncio.CancelledError
        metadata.pop("cleanup_relative_path", None)
        metadata.pop("cleanup_reason_code", None)
        metadata.pop("cleanup_identity", None)
        metadata["cleanup_pending"] = False
        metadata["cleanup_padding"] = _cleanup_padding(metadata)
        encoded = _encode_recovery_intent(metadata)
        reason = operation.reason_code or "operation_needs_attention"
        self._store.mark_operation_partial_attention(
            operation_id,
            recovery.recovery_id,
            reason,
            encoded,
            capacity_bytes=self._capacity,
        )
        return self._result(
            operation_id,
            NotesSyncOperationState.NEEDS_ATTENTION,
            reason,
        )

    def cleanup_pending(self, operation_id: str) -> bool:
        """Whether this operation still holds a private filesystem cleanup."""

        return self._cleanup_pending(operation_id)

    async def settle_attention(self, operation_id: str) -> NotesSyncExecutionResult:
        """Close one fenced automatic update at the baseline its authorities prove.

        TASK-34000.2: an ``update_file``/``update_note`` that reached attention
        held its root forever -- the runtime refuses every Check while an
        operation is incomplete, startup never resumes an attention entry,
        and Recovery only knew how to clear a private temp file. A folder
        wedged by the old final-newline postcondition could not get out.

        This mutates neither the note nor the file. It records the most
        precise baseline that is PROVEN and completes the entry:

        * the binding still holds the reviewed baseline and the operation's
          own write is exactly what is on the target side now (proved by the
          journal's desired digest) -> the post-write baseline;
        * the binding still holds the reviewed baseline and that cannot be
          proved -> the reviewed baseline, unchanged;
        * the binding already moved past review -> it was this operation's
          verified commit; it is kept as it is.

        Whatever changed since is then the planner's to classify against
        that baseline: a one-sided change syncs, a change on both sides
        becomes an ordinary conflict review. Nothing here picks a winner.

        Args:
            operation_id: An automatic update in ``needs_attention``.

        Returns:
            A completed result (also for an entry already completed).

        Raises:
            RuntimeError: ``recovery_authority_changed`` for an entry this
                cannot settle, ``operation_needs_attention`` while a private
                cleanup is still pending, ``binding_authority_changed`` when
                the root or binding no longer owns the pair.
            NotesSyncFilesystemError: When the file cannot be read for a
                reason other than being gone (the folder is offline).
            NotesSyncAuthorityError: Likewise for the note.
        """

        return await self._serialized(
            operation_id,
            lambda: self._settle_attention(operation_id),
        )

    async def _settle_attention(self, operation_id: str) -> NotesSyncExecutionResult:
        operation = self._store.get_operation(operation_id)
        if operation.state is NotesSyncOperationState.COMPLETED:
            return self._result(operation_id, NotesSyncOperationState.COMPLETED)
        if (
            operation.state is not NotesSyncOperationState.NEEDS_ATTENTION
            or operation.kind not in NOTES_SYNC_SETTLEABLE_ATTENTION_KINDS
            or operation.binding_id is None
        ):
            raise RuntimeError("recovery_authority_changed")
        if self._cleanup_pending(operation_id):
            raise RuntimeError("operation_needs_attention")
        metadata = self._recovery_metadata(
            self._store.load_operation_recovery(operation_id)
        )
        if (
            metadata.get("action") != operation.kind
            or metadata.get("underlying_action_kind") is not None
        ):
            raise RuntimeError("recovery_authority_changed")
        note_id = self._required_metadata_text(metadata, "note_id")
        relative_path = self._required_metadata_text(metadata, "file_relative_path")
        root = self._store.get_root(operation.root_id)
        binding = self._store.get_binding(operation.binding_id)
        if (
            root.state is not NotesSyncRootState.ACTIVE
            or binding.state is not NotesSyncBindingState.ACTIVE
            or binding.root_id != operation.root_id
            or binding.note_id != note_id
            or binding.note_scope_id != metadata.get("note_scope_id")
        ):
            raise RuntimeError("binding_authority_changed")
        replacement = binding
        if self._binding_matches_reviewed(binding, metadata):
            proven = await self._proven_post_write_baseline(
                operation, metadata, binding, note_id, relative_path
            )
            replacement = binding if proven is None else proven
        try:
            self._store.settle_operation_attention(
                operation_id,
                expected=binding,
                replacement=replacement,
            )
        except NotesDeviceStateError:
            # The binding or the entry moved between the read and the
            # compare-and-set; nothing was written. Recovery can look again.
            raise RuntimeError("stale_observation") from None
        return self._result(operation_id, NotesSyncOperationState.COMPLETED)

    async def _proven_post_write_baseline(
        self,
        operation: NotesSyncOperationRecord,
        metadata: dict[str, object],
        binding: NotesSyncBindingRecord,
        note_id: str,
        relative_path: str,
    ) -> NotesSyncBindingRecord | None:
        """Return the post-write baseline when the write is provably on disk.

        ``update_file``: the file holds ``serialize(c, profile)`` for the one
        note text ``c`` whose digest the journal recorded at admission. The
        note may have moved on since (the user kept typing) -- that is a
        later note change, not part of this write.
        ``update_note``: the note holds the file text the journal recorded,
        one version past admission, and the file is still the source the
        operation read.
        """

        try:
            note: NotesSyncNoteSnapshot | None = await self._observe_note(note_id)
        except NotesSyncAuthorityError as error:
            if error.reason_code != "note_missing":
                raise
            note = None
        try:
            file = await self._observe_file_path(relative_path)
        except NotesSyncFilesystemError as error:
            if error.reason_code != "missing_target":
                raise
            return None
        if type(file) is not NotesSyncFileSnapshot:
            return None
        desired = metadata.get("desired_digest")
        # TASK-34000.48: the profile the file proves against the recorded one;
        # a newline-free write keeps the binding's convention.
        profile = _bound_file_serialization(file, binding.serialization)
        if operation.kind == NotesSyncActionKind.UPDATE_FILE.value:
            if profile != binding.serialization:
                return None
            if _proven_written_note_text(file, desired, note, profile) is None:
                return None
            note_version = operation.expected_note_version
        else:
            if (
                note is None
                or note.content_digest != desired
                or operation.expected_note_version is None
                or note.version != operation.expected_note_version + 1
                or file.representation_digest != operation.expected_file_digest
            ):
                return None
            note_version = note.version
        if note_version is None:
            return None
        return replace(
            binding,
            normalized_relative_path=file.observation.relative_path,
            stable_identity_digest=self.stable_identity_digest(file),
            serialization=profile,
            content_digest=file.observation.content_digest,
            note_version=note_version,
        )

    async def restore(
        self,
        request: NotesSyncExecutionRequest,
    ) -> NotesSyncExecutionResult:
        """Restore the admitted authority, verify it, then disconnect the item."""

        return await self._serialized(
            request.operation_id,
            lambda: self._restore(request),
        )

    async def _restore(
        self,
        request: NotesSyncExecutionRequest,
    ) -> NotesSyncExecutionResult:
        if type(request) is not NotesSyncExecutionRequest:
            raise TypeError("request must be a NotesSyncExecutionRequest.")
        if request.action_kind in {
            NotesSyncActionKind.CREATE_NOTE,
            NotesSyncActionKind.CREATE_FILE,
        }:
            return await self._restore_create(request)
        if request.action_kind is NotesSyncActionKind.MOVE_FILE:
            return await self._restore_move(request)
        admitted = False
        try:
            operation = self._store.get_operation(request.operation_id)
            admitted = True
            self._validate_operation(request, operation)
            binding = self._store.get_binding(request.binding_id)
            if operation.state is NotesSyncOperationState.COMPLETED:
                if binding.state is NotesSyncBindingState.DISCONNECTED:
                    return self._result(
                        request.operation_id,
                        NotesSyncOperationState.COMPLETED,
                    )
                raise RuntimeError("operation_already_completed")
            self._validate_recovery(request)
            if self._cleanup_pending(request.operation_id):
                raise RuntimeError("operation_needs_attention")
            if operation.state is not NotesSyncOperationState.NEEDS_ATTENTION:
                self._store.mark_operation_attention(
                    request.operation_id,
                    "restore_requested",
                )
            self._transition(
                request.operation_id,
                NotesSyncOperationState.RECOVERY_ADMITTED,
            )
            return await self._advance_restore(request)
        except asyncio.CancelledError:
            if admitted:
                self._persist_attention_best_effort(
                    request.operation_id, "cancelled_after_admission"
                )
            raise
        except Exception as exc:
            reason = self._bounded_reason(exc)
            if admitted:
                self._record_failure_attention(request, exc, reason)
            return self._result(
                request.operation_id,
                NotesSyncOperationState.NEEDS_ATTENTION,
                reason,
            )

    async def disconnect(
        self,
        request: NotesSyncExecutionRequest,
    ) -> NotesSyncExecutionResult:
        """Relinquish one binding without mutating either content authority."""

        return await self._serialized(
            request.operation_id,
            lambda: self._disconnect(request),
        )

    async def _disconnect(
        self,
        request: NotesSyncExecutionRequest,
    ) -> NotesSyncExecutionResult:
        if type(request) is not NotesSyncExecutionRequest:
            raise TypeError("request must be a NotesSyncExecutionRequest.")
        if request.action_kind in {
            NotesSyncActionKind.CREATE_NOTE,
            NotesSyncActionKind.CREATE_FILE,
        }:
            return await self._disconnect_create(request)
        admitted = False
        try:
            operation = self._store.get_operation(request.operation_id)
            admitted = True
            self._validate_operation(request, operation)
            binding = self._store.get_binding(request.binding_id)
            if operation.state is NotesSyncOperationState.COMPLETED:
                if binding.state is NotesSyncBindingState.DISCONNECTED:
                    return self._result(
                        request.operation_id,
                        NotesSyncOperationState.COMPLETED,
                    )
                raise RuntimeError("operation_already_completed")
            if self._cleanup_pending(request.operation_id):
                raise RuntimeError("operation_needs_attention")
            if operation.state is not NotesSyncOperationState.NEEDS_ATTENTION:
                self._store.mark_operation_attention(
                    request.operation_id,
                    "disconnect_requested",
                )
            cancelled = await self._reconcile_without_binding(request)
            if cancelled:
                raise asyncio.CancelledError
            self._store.resolve_operation_disconnect(
                request.operation_id,
                binding_id=request.binding_id,
            )
            return self._result(
                request.operation_id,
                NotesSyncOperationState.COMPLETED,
            )
        except asyncio.CancelledError:
            if admitted:
                self._persist_attention_best_effort(
                    request.operation_id, "cancelled_after_admission"
                )
            raise
        except Exception as exc:
            reason = self._bounded_reason(exc)
            if admitted:
                self._record_failure_attention(request, exc, reason)
            return self._result(
                request.operation_id,
                NotesSyncOperationState.NEEDS_ATTENTION,
                reason,
            )

    async def _disconnect_create(
        self,
        request: NotesSyncExecutionRequest,
    ) -> NotesSyncExecutionResult:
        admitted = False
        try:
            operation = self._store.get_operation(request.operation_id)
            admitted = True
            self._validate_new_operation(request, operation)
            if operation.state is NotesSyncOperationState.COMPLETED:
                return self._result(request.operation_id, operation.state)
            if self._cleanup_pending(request.operation_id):
                raise RuntimeError("operation_needs_attention")
            if operation.state is not NotesSyncOperationState.NEEDS_ATTENTION:
                self._store.mark_operation_attention(
                    request.operation_id,
                    "disconnect_requested",
                )
            self._require_new_root(request)
            self._require_new_candidate_owner(request)
            desired = await self._desired_managed_memberships(request)
            _, cancelled = await self._joined_thread_call(
                lambda: run_worker_coroutine(
                    self._notes.reconcile_managed_memberships(
                        owner_id=request.root_id,
                        desired=desired,
                    )
                )
            )
            if cancelled:
                raise asyncio.CancelledError
            self._require_new_root(request)
            self._require_new_candidate_owner(request)
            self._store.resolve_unbound_operation_disconnect(request.operation_id)
            return self._result(
                request.operation_id,
                NotesSyncOperationState.COMPLETED,
            )
        except asyncio.CancelledError:
            if admitted:
                self._persist_attention_best_effort(
                    request.operation_id,
                    "cancelled_after_admission",
                )
            raise
        except Exception as exc:
            reason = self._bounded_reason(exc)
            if admitted:
                self._record_failure_attention(request, exc, reason)
            return self._result(
                request.operation_id,
                NotesSyncOperationState.NEEDS_ATTENTION,
                reason,
            )

    async def _restore_create(
        self,
        request: NotesSyncExecutionRequest,
    ) -> NotesSyncExecutionResult:
        admitted = False
        try:
            operation = self._store.get_operation(request.operation_id)
            admitted = True
            self._validate_new_operation(request, operation)
            if operation.state is NotesSyncOperationState.COMPLETED:
                return self._result(request.operation_id, operation.state)
            if self._cleanup_pending(request.operation_id):
                raise RuntimeError("operation_needs_attention")
            if operation.state is not NotesSyncOperationState.NEEDS_ATTENTION:
                self._store.mark_operation_attention(
                    request.operation_id,
                    "restore_requested",
                )
            self._store.transition_operation(
                request.operation_id,
                NotesSyncOperationState.RECOVERY_ADMITTED,
            )
            return await self._advance_create_restore(request)
        except asyncio.CancelledError:
            if admitted:
                self._persist_attention_best_effort(
                    request.operation_id,
                    "cancelled_after_admission",
                )
            raise
        except Exception as exc:
            reason = self._bounded_reason(exc)
            if admitted:
                self._record_failure_attention(request, exc, reason)
            return self._result(
                request.operation_id,
                NotesSyncOperationState.NEEDS_ATTENTION,
                reason,
            )

    async def _advance_create_restore(
        self,
        request: NotesSyncExecutionRequest,
    ) -> NotesSyncExecutionResult:
        self._require_new_root(request)
        self._require_new_candidate_owner(request)
        restored = await self._create_is_restored(request)
        cancelled = False
        if not restored:
            note, file = await self._require_new_desired(request)
            if request.action_kind is NotesSyncActionKind.CREATE_NOTE:
                _, cancelled = await self._joined_thread_call(
                    lambda: run_worker_coroutine(self._notes.delete(note))
                )
            else:
                assert type(file) is NotesSyncFileSnapshot
                _, cancelled = await self._joined_thread_call(
                    lambda: self._filesystem.delete(expected=file)
                )
        self._transition(
            request.operation_id,
            NotesSyncOperationState.FIRST_AUTHORITY_APPLIED,
        )
        if cancelled:
            raise asyncio.CancelledError
        self._require_new_root(request)
        self._require_new_candidate_owner(request)
        if not await self._create_is_restored(request):
            raise RuntimeError("restore_postcondition_failed")
        self._transition(
            request.operation_id,
            NotesSyncOperationState.SECOND_AUTHORITY_APPLIED,
        )
        desired = await self._desired_managed_memberships(request)
        _, cancelled = await self._joined_thread_call(
            lambda: run_worker_coroutine(
                self._notes.reconcile_managed_memberships(
                    owner_id=request.root_id,
                    desired=desired,
                )
            )
        )
        if cancelled:
            raise asyncio.CancelledError
        self._require_new_root(request)
        self._require_new_candidate_owner(request)
        if not await self._create_is_restored(request):
            raise RuntimeError("restore_postcondition_failed")
        self._transition(request.operation_id, NotesSyncOperationState.BINDING_UPDATED)
        self._transition(request.operation_id, NotesSyncOperationState.VERIFIED)
        self._transition(request.operation_id, NotesSyncOperationState.COMPLETED)
        return self._result(request.operation_id, NotesSyncOperationState.COMPLETED)

    async def _create_is_restored(self, request: NotesSyncExecutionRequest) -> bool:
        if request.action_kind is NotesSyncActionKind.CREATE_NOTE:
            assert request.file is not None
            try:
                await self._observe_note(self._request_note_id(request))
            except NotesSyncAuthorityError as error:
                if error.reason_code != "note_missing":
                    raise
            else:
                return False
            current = await self._observe_reconstructed_file(
                _file_relative_path(request.file),
                windows=type(request.file) is WindowsNotesSyncObservation,
            )
            return current == request.file
        assert request.note is not None
        if await self._observe_note(request.note.note_id) != request.note:
            return False
        try:
            await self._observe_file_path(self._request_file_path(request))
        except NotesSyncFilesystemError as error:
            if error.reason_code == "missing_target":
                return True
            raise
        return False

    async def _restore_move(
        self,
        request: NotesSyncExecutionRequest,
    ) -> NotesSyncExecutionResult:
        admitted = False
        try:
            operation = self._store.get_operation(request.operation_id)
            admitted = True
            self._validate_new_operation(request, operation)
            binding = self._store.get_binding(request.binding_id)
            if operation.state is NotesSyncOperationState.COMPLETED:
                if binding.state is NotesSyncBindingState.DISCONNECTED:
                    return self._result(request.operation_id, operation.state)
                raise RuntimeError("operation_already_completed")
            if self._cleanup_pending(request.operation_id):
                raise RuntimeError("operation_needs_attention")
            if operation.state is not NotesSyncOperationState.NEEDS_ATTENTION:
                self._store.mark_operation_attention(
                    request.operation_id,
                    "restore_requested",
                )
            self._store.transition_operation(
                request.operation_id,
                NotesSyncOperationState.RECOVERY_ADMITTED,
            )
            return await self._advance_move_restore(request)
        except asyncio.CancelledError:
            if admitted:
                self._persist_attention_best_effort(
                    request.operation_id,
                    "cancelled_after_admission",
                )
            raise
        except Exception as exc:
            reason = self._bounded_reason(exc)
            if admitted:
                self._record_failure_attention(request, exc, reason)
            return self._result(
                request.operation_id,
                NotesSyncOperationState.NEEDS_ATTENTION,
                reason,
            )

    async def _advance_move_restore(
        self,
        request: NotesSyncExecutionRequest,
    ) -> NotesSyncExecutionResult:
        state, note, file = await self._classify_move_restore(request)
        if state == "stale":
            raise RuntimeError("stale_restore_observation")
        self._require_move_restore_owner(request, note, file)
        cancelled = False
        if state == "desired":
            assert type(file) is NotesSyncFileSnapshot
            _, cancelled = await self._joined_thread_call(
                lambda: self._filesystem.move(
                    _file_relative_path(request.file),
                    expected=file,
                )
            )
        self._transition(
            request.operation_id,
            NotesSyncOperationState.FIRST_AUTHORITY_APPLIED,
        )
        if cancelled:
            raise asyncio.CancelledError
        state, note, file = await self._classify_move_restore(request)
        if state != "restored":
            raise RuntimeError("restore_postcondition_failed")
        self._require_move_restore_owner(request, note, file)
        self._transition(
            request.operation_id,
            NotesSyncOperationState.SECOND_AUTHORITY_APPLIED,
        )
        cancelled = await self._reconcile_without_binding(request)
        if cancelled:
            raise asyncio.CancelledError
        state, note, file = await self._classify_move_restore(request)
        if state != "restored":
            raise RuntimeError("restore_postcondition_failed")
        self._require_move_restore_owner(request, note, file)
        binding = self._store.get_binding(request.binding_id)
        profile = _bound_file_serialization(file, binding.serialization)
        self._store.commit_binding_stage(
            request.operation_id,
            expected=binding,
            replacement=replace(
                binding,
                state=NotesSyncBindingState.DISCONNECTED,
                stable_identity_digest=self.stable_identity_digest(file),
                serialization=profile,
                content_digest=_note_baseline_digest(note, profile),
                note_version=note.version,
            ),
        )
        self._stage(NotesSyncOperationState.BINDING_UPDATED)
        self._transition(request.operation_id, NotesSyncOperationState.VERIFIED)
        self._transition(request.operation_id, NotesSyncOperationState.COMPLETED)
        return self._result(request.operation_id, NotesSyncOperationState.COMPLETED)

    async def _classify_move_restore(
        self,
        request: NotesSyncExecutionRequest,
    ) -> tuple[str, NotesSyncNoteSnapshot, _FileSnapshot]:
        assert request.note is not None and request.file is not None
        note = await self._observe_note(request.note.note_id)
        if note != request.note:
            return "stale", note, request.file
        try:
            destination = await self._observe_file_path(
                request.move_destination_relative_path or ""
            )
        except NotesSyncFilesystemError as error:
            if error.reason_code != "missing_target":
                raise
        else:
            reviewed = _file_serialization(request.file)
            desired = (
                type(destination) is NotesSyncFileSnapshot
                and destination.raw_bytes == request.file.raw_bytes
                and _bound_file_serialization(destination, reviewed) == reviewed
                and self.stable_identity_digest(destination)
                == self.stable_identity_digest(request.file)
            )
            return ("desired" if desired else "stale"), note, destination
        source = await self._observe_file_path(_file_relative_path(request.file))
        reviewed = _file_serialization(request.file)
        restored = (
            type(source) is NotesSyncFileSnapshot
            and source.raw_bytes == request.file.raw_bytes
            and _bound_file_serialization(source, reviewed) == reviewed
            and self.stable_identity_digest(source)
            == self.stable_identity_digest(request.file)
        )
        return ("restored" if restored else "stale"), note, source

    def _require_move_restore_owner(
        self,
        request: NotesSyncExecutionRequest,
        note: NotesSyncNoteSnapshot,
        file: NotesSyncFileSnapshot | WindowsNotesSyncObservation,
    ) -> None:
        root = self._store.get_root(request.root_id)
        binding = self._store.get_binding(request.binding_id)
        if (
            root.state is not NotesSyncRootState.ACTIVE
            or root.logical_folder_id != request.logical_folder_id
            or root.direction is not request.direction
            or binding.state
            not in {NotesSyncBindingState.ACTIVE, NotesSyncBindingState.DISCONNECTED}
            or binding.root_id != request.root_id
            or binding.note_scope_id != note.note_scope_id
            or binding.note_id != note.note_id
            or binding.normalized_relative_path != _file_relative_path(request.file)
        ):
            raise RuntimeError("binding_authority_changed")
        self._require_direction(request)
        if binding.state is NotesSyncBindingState.ACTIVE:
            self._require_reviewed_owner(request)
        elif not (
            binding.stable_identity_digest == self.stable_identity_digest(file)
            and binding.serialization
            == _bound_file_serialization(file, binding.serialization)
            and _note_matches_baseline(
                note, binding.content_digest, binding.serialization
            )
        ):
            raise RuntimeError("binding_authority_changed")

    async def _run(
        self,
        request: NotesSyncExecutionRequest,
        *,
        allow_attention: bool,
    ) -> NotesSyncExecutionResult:
        if type(request) is not NotesSyncExecutionRequest:
            raise TypeError("request must be a NotesSyncExecutionRequest.")
        if request.journal_kind == "resolve_keep_both":
            return await self._run_keep_both(request, allow_attention=allow_attention)
        if request.action_kind in {
            NotesSyncActionKind.CREATE_NOTE,
            NotesSyncActionKind.CREATE_FILE,
            NotesSyncActionKind.MOVE_FILE,
        }:
            return await self._run_create_or_move(
                request,
                allow_attention=allow_attention,
            )
        admitted = False
        try:
            operation = self._store.find_operation(request.operation_id)
            if operation is None:
                await self._validate_initial(request)
                admission = self._admit(request)
                if not admission:
                    return self._result(
                        request.operation_id,
                        NotesSyncOperationState.NEEDS_ATTENTION,
                        "recovery_capacity_exceeded",
                    )
                admitted = True
                self._stage(NotesSyncOperationState.RECOVERY_ADMITTED)
            else:
                admitted = True
                if (
                    operation.state is NotesSyncOperationState.COMPLETED
                    and request.journal_kind is not None
                ):
                    self._validate_resolution_operation_identity(request, operation)
                    return self._result(request.operation_id, operation.state)
                self._validate_operation(request, operation)
                if operation.state is NotesSyncOperationState.COMPLETED:
                    return self._result(
                        request.operation_id,
                        NotesSyncOperationState.COMPLETED,
                    )
                self._validate_recovery(request)
                if operation.state is NotesSyncOperationState.NEEDS_ATTENTION:
                    if not allow_attention or self._cleanup_pending(
                        request.operation_id
                    ):
                        return self._result(
                            request.operation_id,
                            operation.state,
                            operation.reason_code or "operation_needs_attention",
                        )
                    self._store.transition_operation(
                        request.operation_id,
                        NotesSyncOperationState.RECOVERY_ADMITTED,
                    )
            return await self._advance(request)
        except asyncio.CancelledError:
            if admitted:
                self._persist_attention_best_effort(
                    request.operation_id, "cancelled_after_admission"
                )
            raise
        except Exception as exc:
            reason = self._bounded_reason(exc)
            if admitted:
                self._record_failure_attention(request, exc, reason)
            return self._result(
                request.operation_id,
                NotesSyncOperationState.NEEDS_ATTENTION,
                reason,
            )

    async def _run_create_or_move(
        self,
        request: NotesSyncExecutionRequest,
        *,
        allow_attention: bool,
    ) -> NotesSyncExecutionResult:
        admitted = False
        try:
            operation = self._store.find_operation(request.operation_id)
            if operation is None:
                await self._validate_new_initial(request)
                if not self._admit_new(request):
                    return self._result(
                        request.operation_id,
                        NotesSyncOperationState.NEEDS_ATTENTION,
                        "recovery_capacity_exceeded",
                    )
                admitted = True
                self._stage(NotesSyncOperationState.RECOVERY_ADMITTED)
            else:
                admitted = True
                self._validate_new_operation(request, operation)
                if operation.state is NotesSyncOperationState.COMPLETED:
                    return self._result(request.operation_id, operation.state)
                if operation.state is NotesSyncOperationState.NEEDS_ATTENTION:
                    if not allow_attention or self._cleanup_pending(
                        request.operation_id
                    ):
                        return self._result(
                            request.operation_id,
                            NotesSyncOperationState.NEEDS_ATTENTION,
                            operation.reason_code or "operation_needs_attention",
                        )
                    self._store.transition_operation(
                        request.operation_id,
                        NotesSyncOperationState.RECOVERY_ADMITTED,
                    )
            return await self._advance_new(request)
        except asyncio.CancelledError:
            if admitted:
                self._persist_attention_best_effort(
                    request.operation_id, "cancelled_after_admission"
                )
            raise
        except Exception as exc:
            reason = self._bounded_reason(exc)
            if admitted:
                self._record_failure_attention(request, exc, reason)
            return self._result(
                request.operation_id,
                NotesSyncOperationState.NEEDS_ATTENTION,
                reason,
            )

    async def _run_keep_both(
        self,
        request: NotesSyncExecutionRequest,
        *,
        allow_attention: bool,
    ) -> NotesSyncExecutionResult:
        admitted = False
        try:
            operation = self._store.find_operation(request.operation_id)
            if operation is None:
                await self._validate_initial(request)
                if not self._admit_keep_both(request):
                    return self._result(
                        request.operation_id,
                        NotesSyncOperationState.NEEDS_ATTENTION,
                        "recovery_capacity_exceeded",
                    )
                admitted = True
                self._stage(NotesSyncOperationState.RECOVERY_ADMITTED)
            else:
                admitted = True
                if operation.state is NotesSyncOperationState.COMPLETED:
                    self._validate_resolution_operation_identity(request, operation)
                    return self._result(request.operation_id, operation.state)
                self._validate_operation(request, operation)
                self._validate_keep_both_recovery(request)
                if operation.state is NotesSyncOperationState.NEEDS_ATTENTION:
                    if not allow_attention:
                        return self._result(
                            request.operation_id,
                            operation.state,
                            operation.reason_code or "operation_needs_attention",
                        )
                    self._restore_keep_both_operation_state(request.operation_id)
            return await self._advance_keep_both(request)
        except asyncio.CancelledError:
            # Deliberately NOT the sibling
            # `_persist_attention_best_effort(..., "cancelled_after_admission")`
            # that `_run` and `_run_create_or_move` do here. Keep-both carries
            # its late progress in `operation.state`, and
            # `reconstruct_request` only tolerates a binding that no longer
            # matches the reviewed one while that state is BINDING_UPDATED or
            # VERIFIED (:1270). Writing NEEDS_ATTENTION over it makes a
            # cancelled late-substage operation unresumable --
            # `test_keep_both_cancellation_joins_effect_and_checkpoint_then_fresh_resumes`
            # [binding_update] and [final_verification] both fail on that.
            # The cancellation is still durable: `conflict_substage` in the
            # recovery metadata is what `_restore_keep_both_operation_state`
            # replays from.
            raise
        except Exception as exc:
            reason = self._bounded_reason(exc)
            if admitted:
                self._record_failure_attention(request, exc, reason)
            return self._result(
                request.operation_id,
                NotesSyncOperationState.NEEDS_ATTENTION,
                reason,
            )

    async def _validate_new_initial(self, request: NotesSyncExecutionRequest) -> None:
        self._require_new_root(request)
        if request.action_kind is not NotesSyncActionKind.MOVE_FILE:
            self._require_new_candidate_owner(request)
        if request.action_kind is NotesSyncActionKind.CREATE_NOTE:
            assert request.file is not None
            observed = await self._observe_reconstructed_file(
                _file_relative_path(request.file),
                windows=type(request.file) is WindowsNotesSyncObservation,
            )
            if observed != request.file:
                raise RuntimeError("stale_observation")
            await self._require_note_missing(self._request_note_id(request))
        elif request.action_kind is NotesSyncActionKind.CREATE_FILE:
            assert request.note is not None
            note = await self._observe_note(request.note.note_id)
            if note != request.note:
                raise RuntimeError("stale_observation")
            await self._require_file_missing(self._request_file_path(request))
        else:
            assert request.note is not None and request.file is not None
            await self._validate_initial(request)
            await self._require_file_missing(
                request.move_destination_relative_path or ""
            )

    def _admit_new(self, request: NotesSyncExecutionRequest) -> bool:
        note_scope_id = self._request_note_scope_id(request)
        note_id = self._request_note_id(request)
        file_path = self._request_file_path(request)
        file_snapshot = (
            request.file if type(request.file) is NotesSyncFileSnapshot else None
        )
        existing_binding = (
            self._store.get_binding(request.binding_id)
            if request.action_kind is NotesSyncActionKind.MOVE_FILE
            else None
        )
        intent: dict[str, object] = {
            "action": request.action_kind.value,
            "binding": (
                None
                if existing_binding is None
                else {
                    "content_digest": existing_binding.content_digest,
                    "note_version": existing_binding.note_version,
                    "serialization": {
                        "final_newline": existing_binding.serialization.final_newline,
                        "mode": existing_binding.serialization.mode,
                        "newline": existing_binding.serialization.newline,
                        "utf8_bom": existing_binding.serialization.utf8_bom,
                    },
                    "stable_identity_digest": existing_binding.stable_identity_digest,
                }
            ),
            "binding_id": request.binding_id,
            "cleanup_pending": False,
            **_keywords_metadata(request),
            "desired_title": request.desired_title,
            "direction": request.direction.value,
            "direction_override": _encoded_override(request.direction_override),
            "file_relative_path": file_path,
            "file_reviewed_state": (
                _encoded_reviewed_state(file_snapshot)
                if file_snapshot is not None
                else None
            ),
            "logical_folder_id": request.logical_folder_id,
            "move_destination_relative_path": request.move_destination_relative_path,
            "note_id": note_id,
            "note_scope_id": note_scope_id,
            "note_content_digest": (
                None if request.note is None else request.note.content_digest
            ),
            "windows_observation": (
                {
                    "freshness_digest": request.file.freshness_digest,
                    "stable_identity_digest": request.file.stable_identity_digest,
                }
                if type(request.file) is WindowsNotesSyncObservation
                else None
            ),
            "candidate_serialization": (
                None
                if request.candidate_serialization is None
                else {
                    "utf8_bom": request.candidate_serialization.utf8_bom,
                    "newline": request.candidate_serialization.newline,
                    "final_newline": request.candidate_serialization.final_newline,
                    "mode": request.candidate_serialization.mode,
                }
            ),
        }
        intent["cleanup_padding"] = _cleanup_padding(intent)
        payload = (
            file_snapshot.raw_bytes
            if file_snapshot is not None
            else (
                _represented_bytes(request.file.text, request.file.serialization)
                if type(request.file) is WindowsNotesSyncObservation
                else b""
            )
        )
        operation_binding = (
            request.binding_id
            if request.action_kind is NotesSyncActionKind.MOVE_FILE
            else None
        )
        decision = self._store.admit_operation_recovery(
            NotesSyncOperationRecord(
                operation_id=request.operation_id,
                root_id=request.root_id,
                binding_id=operation_binding,
                kind=request.action_kind.value,
                state=NotesSyncOperationState.PENDING,
                reason_code=None,
                observation_token=request.observation_token,
                expected_note_version=(
                    None if request.note is None else request.note.version
                ),
                expected_file_digest=(
                    None
                    if request.file is None
                    else _file_representation_digest(request.file)
                ),
            ),
            NotesSyncRecoveryRecord(
                recovery_id=request.recovery_id,
                operation_id=request.operation_id,
                payload=payload,
                metadata=_encode_recovery_intent(intent),
                expires_at=request.recovery_expires_at,
            ),
            capacity_bytes=self._capacity,
        )
        return decision.admitted

    async def _advance_new(
        self,
        request: NotesSyncExecutionRequest,
    ) -> NotesSyncExecutionResult:
        while True:
            state = self._store.get_operation(request.operation_id).state
            if state is NotesSyncOperationState.RECOVERY_ADMITTED:
                self._require_new_root(request)
                self._require_new_candidate_owner(request)
                cancelled = await self._apply_new_first_authority(request)
                self._transition(
                    request.operation_id,
                    NotesSyncOperationState.FIRST_AUTHORITY_APPLIED,
                )
                if cancelled:
                    raise asyncio.CancelledError
                continue
            if state is NotesSyncOperationState.FIRST_AUTHORITY_APPLIED:
                self._require_new_root(request)
                self._require_new_candidate_owner(request)
                note, file = await self._require_new_desired(request)
                self._transition(
                    request.operation_id,
                    NotesSyncOperationState.SECOND_AUTHORITY_APPLIED,
                )
                continue
            if state is NotesSyncOperationState.SECOND_AUTHORITY_APPLIED:
                self._require_new_root(request)
                self._require_new_candidate_owner(request)
                note, file = await self._require_new_desired(request)
                desired = list(await self._desired_managed_memberships(request))
                if request.action_kind is not NotesSyncActionKind.MOVE_FILE:
                    desired.append((request.logical_folder_id, note.note_id))
                _, cancelled = await self._joined_thread_call(
                    lambda: run_worker_coroutine(
                        self._notes.reconcile_managed_memberships(
                            owner_id=request.root_id,
                            desired=tuple(sorted(set(desired))),
                        )
                    )
                )
                if cancelled:
                    raise asyncio.CancelledError
                self._require_new_root(request)
                self._require_new_candidate_owner(request)
                # TASK-34000.48: the recorded convention a new file keeps is
                # the candidate profile it was created under; a moved file
                # keeps its binding's; a file that creates a note has none
                # recorded yet -- its own observation is the record.
                expected = (
                    self._store.get_binding(request.binding_id)
                    if request.action_kind is NotesSyncActionKind.MOVE_FILE
                    else None
                )
                profile = _bound_file_serialization(
                    file,
                    (
                        request.candidate_serialization
                        if request.action_kind is NotesSyncActionKind.CREATE_FILE
                        else expected.serialization
                        if expected is not None
                        else None
                    ),
                )
                replacement = NotesSyncBindingRecord(
                    binding_id=request.binding_id,
                    root_id=request.root_id,
                    note_scope_id=note.note_scope_id,
                    note_id=note.note_id,
                    normalized_relative_path=_file_relative_path(file),
                    stable_identity_digest=self.stable_identity_digest(file),
                    state=NotesSyncBindingState.ACTIVE,
                    serialization=profile,
                    content_digest=_note_baseline_digest(note, profile),
                    note_version=note.version,
                )
                if expected is not None:
                    self._store.commit_binding_stage(
                        request.operation_id,
                        expected=expected,
                        replacement=replacement,
                    )
                else:
                    self._store.create_binding_stage(
                        request.operation_id,
                        replacement,
                    )
                self._stage(NotesSyncOperationState.BINDING_UPDATED)
                continue
            if state is NotesSyncOperationState.BINDING_UPDATED:
                await self._require_new_desired(request)
                self._transition(request.operation_id, NotesSyncOperationState.VERIFIED)
                continue
            if state is NotesSyncOperationState.VERIFIED:
                await self._require_new_desired(request)
                self._transition(
                    request.operation_id, NotesSyncOperationState.COMPLETED
                )
                return self._result(
                    request.operation_id,
                    NotesSyncOperationState.COMPLETED,
                )
            if state is NotesSyncOperationState.COMPLETED:
                return self._result(request.operation_id, state)
            raise RuntimeError("operation_needs_attention")

    async def _apply_new_first_authority(
        self,
        request: NotesSyncExecutionRequest,
    ) -> bool:
        try:
            await self._require_new_desired(request)
        except NotesSyncAuthorityError as error:
            if error.reason_code != "note_missing":
                raise
        except NotesSyncFilesystemError as error:
            if error.reason_code != "missing_target":
                raise
        else:
            return False
        if request.action_kind is NotesSyncActionKind.CREATE_NOTE:
            assert request.file is not None
            await self._require_note_missing(self._request_note_id(request))
            _, cancelled = await self._joined_thread_call(
                lambda: run_worker_coroutine(
                    self._notes.create(
                        note_id=self._request_note_id(request),
                        title=request.desired_title,
                        content=request.file.text,
                        keywords=request.desired_keywords,
                    )
                )
            )
            return cancelled
        if request.action_kind is NotesSyncActionKind.CREATE_FILE:
            assert request.note is not None
            path = self._request_file_path(request)
            await self._require_file_missing(path)
            _, cancelled = await self._joined_thread_call(
                lambda: self._filesystem.create(
                    path,
                    request.note.content,
                    profile=request.candidate_serialization,
                )
            )
            return cancelled
        assert type(request.file) is NotesSyncFileSnapshot
        destination = request.move_destination_relative_path or ""
        await self._require_file_missing(destination)
        _, cancelled = await self._joined_thread_call(
            lambda: self._filesystem.move(destination, expected=request.file)
        )
        return cancelled

    async def _require_new_desired(
        self,
        request: NotesSyncExecutionRequest,
    ) -> tuple[NotesSyncNoteSnapshot, _FileSnapshot]:
        note = await self._observe_note(self._request_note_id(request))
        path = (
            request.move_destination_relative_path
            if request.action_kind is NotesSyncActionKind.MOVE_FILE
            else self._request_file_path(request)
        )
        file = await self._observe_reconstructed_file(
            path or "",
            windows=type(request.file) is WindowsNotesSyncObservation,
        )
        if note.note_scope_id != self._request_note_scope_id(request):
            raise RuntimeError("postcondition_failed")
        if request.action_kind is NotesSyncActionKind.CREATE_NOTE:
            assert request.file is not None
            valid = (
                file == request.file
                and note.title == request.desired_title
                and note.content == request.file.text
            )
        elif request.action_kind is NotesSyncActionKind.CREATE_FILE:
            assert request.note is not None
            assert request.candidate_serialization is not None
            expected_bytes = _represented_bytes(
                request.note.content,
                request.candidate_serialization,
            )
            # TASK-34000.2: the bytes ARE the comparison. The raw note text is
            # not what a final-newline profile writes, so the old extra
            # ``file.text == note.content`` refused correct creates too.
            valid = (
                type(file) is NotesSyncFileSnapshot
                and note == request.note
                and file.raw_bytes == expected_bytes
                and file.representation_digest
                == hashlib.sha256(expected_bytes).hexdigest()
                and _bound_file_serialization(file, request.candidate_serialization)
                == request.candidate_serialization
            )
        else:
            assert request.note is not None and request.file is not None
            reviewed = _file_serialization(request.file)
            valid = (
                note == request.note
                and file.raw_bytes == request.file.raw_bytes
                and _bound_file_serialization(file, reviewed) == reviewed
                and self.stable_identity_digest(file)
                == self.stable_identity_digest(request.file)
            )
        if not valid:
            raise RuntimeError("postcondition_failed")
        return note, file

    async def _observe_note(self, note_id: str) -> NotesSyncNoteSnapshot:
        return await asyncio.to_thread(
            lambda: run_worker_coroutine(self._notes.observe(note_id))
        )

    async def _observe_file_path(self, relative_path: str) -> _FileSnapshot:
        observed = await asyncio.to_thread(self._filesystem.observe, relative_path)
        if type(observed) not in {NotesSyncFileSnapshot, WindowsNotesSyncObservation}:
            raise RuntimeError("file_observation_failed")
        return observed

    async def _require_note_missing(self, note_id: str) -> None:
        try:
            await self._observe_note(note_id)
        except NotesSyncAuthorityError as error:
            if error.reason_code == "note_missing":
                return
            raise
        raise RuntimeError("stale_observation")

    async def _require_file_missing(self, relative_path: str) -> None:
        try:
            await self._observe_file_path(relative_path)
        except NotesSyncFilesystemError as error:
            if error.reason_code == "missing_target":
                return
            raise
        raise RuntimeError("stale_observation")

    def _require_new_root(self, request: NotesSyncExecutionRequest) -> None:
        root = self._store.get_root(request.root_id)
        if (
            root.state is not NotesSyncRootState.ACTIVE
            or root.logical_folder_id != request.logical_folder_id
            or root.direction is not request.direction
        ):
            raise RuntimeError("binding_authority_changed")
        self._require_direction(request)

    def _require_new_candidate_owner(
        self,
        request: NotesSyncExecutionRequest,
    ) -> None:
        if request.action_kind is NotesSyncActionKind.MOVE_FILE:
            self._require_reviewed_owner(request)
            return
        try:
            self._store.get_binding(request.binding_id)
        except NotesDeviceStateError:
            pass
        else:
            raise RuntimeError("binding_authority_changed")
        # TASK-21129: this guard stays synchronous on purpose. Every caller
        # relies on nothing else running between the check and the mutation it
        # admits, so it must not gain an await point; the cost is removed by
        # asking the store an indexed LIMIT-1 question instead of hydrating
        # every binding of the root and answering it in Python.
        if self._store.has_binding_for_note_or_path(
            request.root_id,
            note_scope_id=self._request_note_scope_id(request),
            note_id=self._request_note_id(request),
            relative_path=self._request_file_path(request),
        ):
            raise RuntimeError("binding_authority_changed")

    async def _desired_managed_memberships(
        self,
        request: NotesSyncExecutionRequest,
        *,
        exclude_binding_id: str | None = None,
    ) -> tuple[tuple[str, str], ...]:
        """Project this root's active managed memberships off the event loop.

        The five reconcile stages that need this set all run as coroutines on
        the application's event loop and all hand the result straight to an
        awaited ``reconcile_managed_memberships``, so reading it on a worker
        thread widens no critical section: the loop already yields on the very
        next statement, and each stage re-checks its authority after the
        reconcile returns. See TASK-21129.
        """

        note_ids = await asyncio.to_thread(
            self._store.active_binding_note_ids,
            request.root_id,
            exclude_binding_id=exclude_binding_id,
        )
        return tuple((request.logical_folder_id, note_id) for note_id in note_ids)

    @staticmethod
    def _request_note_scope_id(request: NotesSyncExecutionRequest) -> str:
        return (
            request.candidate_note_scope_id
            if request.note is None
            else request.note.note_scope_id
        ) or ""

    @staticmethod
    def _request_note_id(request: NotesSyncExecutionRequest) -> str:
        return (
            request.candidate_note_id if request.note is None else request.note.note_id
        ) or ""

    @staticmethod
    def _request_file_path(request: NotesSyncExecutionRequest) -> str:
        return (
            request.candidate_relative_path
            if request.file is None
            else _file_relative_path(request.file)
        ) or ""

    def _validate_new_operation(
        self,
        request: NotesSyncExecutionRequest,
        operation: NotesSyncOperationRecord,
    ) -> None:
        expected_binding = (
            request.binding_id
            if request.action_kind is NotesSyncActionKind.MOVE_FILE
            else None
        )
        if (
            operation.root_id != request.root_id
            or operation.binding_id not in {expected_binding, request.binding_id}
            or operation.kind != request.action_kind.value
            or operation.observation_token != request.observation_token
        ):
            raise RuntimeError("stale_operation_token")

    def _cleanup_pending(self, operation_id: str) -> bool:
        recovery = self._store.find_operation_recovery(operation_id)
        if recovery is None:
            return False
        metadata = self._recovery_metadata(recovery)
        pending = metadata.get("cleanup_pending")
        if type(pending) is not bool:
            raise RuntimeError("recovery_authority_changed")
        return pending and not self._cleanup_names_the_landed_target(metadata)

    @staticmethod
    def _cleanup_names_the_landed_target(metadata: dict[str, object]) -> bool:
        """Whether a recorded cleanup intent has nothing private to remove.

        TASK-34000.48 (AC#5): ``PosixNotesSyncFilesystem.replace`` /
        ``create`` raise ``replacement_postcondition_failed`` as a PARTIAL
        error whose handle names the operation's own target file with no
        private identity -- the write landed and only the re-observe
        disagreed (on dev: a one-line note into a CRLF file). There is no
        displaced temp file to clean up, and the filesystem's
        ``resolve_cleanup`` refuses such a handle anyway
        (``cleanup_requires_review``), while the executor's own decode
        raised ``recovery_authority_changed`` first: every root that hit
        this kept a dead folder with "Recovery failed". Such an intent is
        not a pending private cleanup; Recovery's settle then proves the
        bytes on disk against the journal digest and re-plans. A handle
        with a private identity, or one naming any other path, is still
        a cleanup.
        """

        relative_path = metadata.get("cleanup_relative_path")
        return (
            # Fix round 1 (review Important 2): scoped to the two kinds a
            # settle can close. A create_file that hit the same handle shape
            # keeps today's Recovery cleanup path exactly (it refuses with
            # ``recovery_authority_changed``, as on 9413696ea1) rather than
            # a quiet "Review" that nothing can act on.
            metadata.get("action") in NOTES_SYNC_SETTLEABLE_ATTENTION_KINDS
            and metadata.get("cleanup_reason_code") == "replacement_postcondition_failed"
            and metadata.get("cleanup_identity") is None
            and type(relative_path) is str
            and relative_path == metadata.get("file_relative_path")
        )

    def _persist_attention_best_effort(
        self,
        operation_id: str,
        reason_code: str,
    ) -> None:
        try:
            self._store.mark_operation_attention(operation_id, reason_code)
        except Exception:
            pass

    def _record_failure_attention(
        self,
        request: NotesSyncExecutionRequest,
        error: Exception,
        reason_code: str,
    ) -> None:
        if type(error) is NotesSyncFilesystemPartialError:
            try:
                self._persist_partial_attention(request, error, reason_code)
            except Exception:
                raise NotesSyncExecutionPartialError(
                    reason_code,
                    error.cleanup_handle,
                ) from None
            return
        try:
            self._store.mark_operation_attention(request.operation_id, reason_code)
        except NotesDeviceStateError:
            pass

    def _persist_partial_attention(
        self,
        request: NotesSyncExecutionRequest,
        error: NotesSyncFilesystemPartialError,
        reason_code: str,
    ) -> None:
        recovery = self._store.load_recovery(request.recovery_id)
        metadata = self._recovery_metadata(recovery)
        handle = error.cleanup_handle
        if type(handle) is not NotesSyncPrivateCleanupHandle:
            raise NotesDeviceStateError("The private cleanup authority is invalid.")
        self._set_cleanup_intent(metadata, handle, reason_code)
        encoded = _encode_recovery_intent(metadata)
        self._store.mark_operation_partial_attention(
            request.operation_id,
            request.recovery_id,
            reason_code,
            encoded,
            capacity_bytes=self._capacity,
        )

    @staticmethod
    def _set_cleanup_intent(
        metadata: dict[str, object],
        handle: NotesSyncPrivateCleanupHandle,
        reason_code: str,
    ) -> None:
        relative_path = (
            normalize_notes_sync_relative_path(handle.private_relative_path)
            if handle.private_relative_path is not None
            else None
        )
        metadata.pop("cleanup_padding", None)
        metadata["cleanup_pending"] = True
        metadata["cleanup_relative_path"] = relative_path
        metadata["cleanup_reason_code"] = reason_code
        metadata["cleanup_identity"] = (
            None
            if handle.private_identity is None
            else [
                handle.private_identity.device,
                handle.private_identity.inode,
                handle.private_identity.link_count,
            ]
        )

    def _holds_request_baseline(
        self,
        request: NotesSyncExecutionRequest,
        binding: NotesSyncBindingRecord,
    ) -> bool:
        """Whether ``binding`` is the baseline an automatic update was planned on."""

        if request.action_kind is NotesSyncActionKind.UPDATE_NOTE:
            # TASK-34000.49: the content baseline alone decides. The binding's
            # note_version is never compared against the live note here (see
            # _note_matches_baseline); _validate_initial's fresh re-observe
            # still refuses a note that moved between observation and execution.
            return _note_matches_baseline(
                request.note, binding.content_digest, binding.serialization
            )
        return (
            binding.content_digest == _file_content_digest(request.file)
            and binding.serialization
            == _bound_file_serialization(request.file, binding.serialization)
            and binding.stable_identity_digest
            == self.stable_identity_digest(request.file)
        )

    async def _validate_initial(self, request: NotesSyncExecutionRequest) -> None:
        binding = self._require_owner_identity(request)
        if request.journal_kind is None and not self._holds_request_baseline(
            request, binding
        ):
            raise RuntimeError("stale_observation")
        note, file = await self._observe(request)
        if note != request.note or file != request.file:
            raise RuntimeError(
                "source_moved_on"
                if self._source_moved_only(
                    request,
                    target_intact=file == request.file,
                    source_unchanged=note == request.note,
                )
                else "stale_observation"
            )

    @staticmethod
    def _source_moved_only(
        request: NotesSyncExecutionRequest,
        *,
        target_intact: bool,
        source_unchanged: bool,
    ) -> bool:
        """Whether a fence is owed only to the note moving on (TASK-34000.51).

        True for an AUTOMATIC ``update_file`` (the note is the source, the
        file the target) whose target is exactly what this operation expects
        while its source is not: the user kept typing, nothing else happened.
        The runtime settles that entry itself. A reviewed resolution (a
        journal kind), an ``update_note`` (the file is the source; a disk
        edit mid-pass stays Recovery's), or any target that changed too is
        never classified this way, so a two-sided change keeps today's
        reason and still stops for review.
        """

        return (
            request.journal_kind is None
            and request.action_kind is NotesSyncActionKind.UPDATE_FILE
            and target_intact
            and not source_unchanged
        )

    def _admit(self, request: NotesSyncExecutionRequest) -> bool:
        binding = self._store.get_binding(request.binding_id)
        if request.action_kind is NotesSyncActionKind.UPDATE_NOTE:
            payload = request.note.content.encode("utf-8")
            desired_digest = _file_content_digest(request.file)
        else:
            assert type(request.file) is NotesSyncFileSnapshot
            payload = request.file.raw_bytes
            desired_digest = request.note.content_digest
        intent: dict[str, object] = {
            "action": request.action_kind.value,
            "binding": {
                "content_digest": binding.content_digest,
                "note_version": binding.note_version,
                "serialization": {
                    "final_newline": binding.serialization.final_newline,
                    "mode": binding.serialization.mode,
                    "newline": binding.serialization.newline,
                    "utf8_bom": binding.serialization.utf8_bom,
                },
                "stable_identity_digest": binding.stable_identity_digest,
            },
            "cleanup_pending": False,
            "desired_digest": desired_digest,
            **_keywords_metadata(request),
            "desired_title": request.desired_title,
            "direction": request.direction.value,
            "direction_override": _encoded_override(request.direction_override),
            "file_relative_path": _file_relative_path(request.file),
            "file_reviewed_state": (
                _encoded_reviewed_state(request.file)
                if type(request.file) is NotesSyncFileSnapshot
                and request.action_kind is NotesSyncActionKind.UPDATE_FILE
                else None
            ),
            "logical_folder_id": request.logical_folder_id,
            "note_id": request.note.note_id,
            "note_scope_id": request.note.note_scope_id,
            "recovery_title": request.note.title,
            "windows_observation": type(request.file) is WindowsNotesSyncObservation,
        }
        if request.journal_kind is not None:
            reviewed_note = request.note
            if type(reviewed_note) is not NotesSyncNoteSnapshot:
                raise RuntimeError("recovery_authority_changed")
            intent["recovery_payload_digest"] = hashlib.sha256(payload).hexdigest()
            intent["reviewed_note_version"] = cast(
                NotesSyncNoteSnapshot, reviewed_note
            ).version
            intent["underlying_action_kind"] = request.action_kind.value
            intent["resolution_post_authority_digest"] = ""
            intent["resolution_post_authority_digest_padding"] = " " * 64
            intent["reviewed_file_representation_digest"] = _file_representation_digest(
                request.file
            )
            if type(request.file) is NotesSyncFileSnapshot:
                intent["file_reviewed_state"] = _encoded_reviewed_state(request.file)
        intent["cleanup_padding"] = _cleanup_padding(intent)
        metadata = _encode_recovery_intent(intent)
        operation_kind = request.journal_kind or request.action_kind.value
        expected_file_digest = (
            notes_sync_recovery_envelope_digest(operation_kind, payload, metadata)
            if request.journal_kind is not None
            else _file_representation_digest(request.file)
        )
        decision = self._store.admit_operation_recovery(
            NotesSyncOperationRecord(
                operation_id=request.operation_id,
                root_id=request.root_id,
                binding_id=request.binding_id,
                kind=operation_kind,
                state=NotesSyncOperationState.PENDING,
                reason_code=None,
                observation_token=request.observation_token,
                expected_note_version=request.note.version,
                expected_file_digest=expected_file_digest,
            ),
            NotesSyncRecoveryRecord(
                recovery_id=request.recovery_id,
                operation_id=request.operation_id,
                payload=payload,
                metadata=metadata,
                expires_at=request.recovery_expires_at,
            ),
            capacity_bytes=self._capacity,
            retention_ns=(
                CONFLICT_RECOVERY_RETENTION_NS
                if request.journal_kind is not None
                else None
            ),
        )
        return decision.admitted

    def _admit_keep_both(self, request: NotesSyncExecutionRequest) -> bool:
        authority = request.keep_both
        assert authority is not None
        note, file = self._keep_both_authorities(request)
        binding = self._store.get_binding(request.binding_id)
        longest = max(map(len, CONFLICT_SUBSTAGES))
        intent: dict[str, object] = {
            "action": NotesSyncActionKind.UPDATE_NOTE.value,
            "binding": {
                "content_digest": binding.content_digest,
                "note_version": binding.note_version,
                "serialization": {
                    "final_newline": binding.serialization.final_newline,
                    "mode": binding.serialization.mode,
                    "newline": binding.serialization.newline,
                    "utf8_bom": binding.serialization.utf8_bom,
                },
                "stable_identity_digest": binding.stable_identity_digest,
            },
            "conflict_copy_note_id": authority.copy_note_id,
            "conflict_copy_title": authority.copy_title,
            "conflict_copy_note_version": "",
            "conflict_copy_note_version_padding": " " * _CONFLICT_VERSION_CAPACITY,
            "conflict_parent_folder_id": authority.parent_folder_id,
            "conflict_parent_folder_name": authority.parent_folder_name,
            "conflict_parent_actual_folder_id": "",
            "conflict_parent_actual_folder_id_padding": " "
            * _CONFLICT_OPAQUE_ID_CAPACITY,
            "conflict_parent_actual_folder_version": "",
            "conflict_parent_actual_folder_version_padding": " "
            * _CONFLICT_VERSION_CAPACITY,
            "conflict_placement_membership_id": "",
            "conflict_placement_membership_id_padding": " "
            * _CONFLICT_OPAQUE_ID_CAPACITY,
            "conflict_placement_version": "",
            "conflict_placement_version_padding": " " * _CONFLICT_VERSION_CAPACITY,
            "conflict_root_folder_id": authority.root_folder_id,
            "conflict_root_folder_name": authority.root_folder_name,
            "conflict_root_actual_folder_id": "",
            "conflict_root_actual_folder_id_padding": " "
            * _CONFLICT_OPAQUE_ID_CAPACITY,
            "conflict_root_actual_folder_version": "",
            "conflict_root_actual_folder_version_padding": " "
            * _CONFLICT_VERSION_CAPACITY,
            "conflict_substage": "recovery_admitted",
            "conflict_substage_padding": " " * (longest - len("recovery_admitted")),
            "desired_digest": _file_content_digest(file),
            **_keywords_metadata(request),
            "desired_title": request.desired_title,
            "direction": request.direction.value,
            "direction_override": _encoded_override(request.direction_override),
            "file_relative_path": _file_relative_path(file),
            "logical_folder_id": request.logical_folder_id,
            "note_id": note.note_id,
            "note_scope_id": note.note_scope_id,
            "recovery_title": note.title,
            "recovery_updated_at": note.updated_at,
            "recovery_payload_digest": note.content_digest,
            "reviewed_note_version": note.version,
            "resolution_post_authority_digest": "",
            "resolution_post_authority_digest_padding": " " * 64,
            "reviewed_file_representation_digest": _file_representation_digest(file),
            "file_reviewed_state": _encoded_reviewed_state(file),
            "underlying_action_kind": NotesSyncActionKind.UPDATE_NOTE.value,
        }
        payload = note.content.encode("utf-8")
        metadata = _encode_recovery_intent(intent)
        decision = self._store.admit_operation_recovery(
            NotesSyncOperationRecord(
                operation_id=request.operation_id,
                root_id=request.root_id,
                binding_id=request.binding_id,
                kind="resolve_keep_both",
                state=NotesSyncOperationState.PENDING,
                reason_code=None,
                observation_token=request.observation_token,
                expected_note_version=note.version,
                expected_file_digest=notes_sync_recovery_envelope_digest(
                    "resolve_keep_both", payload, metadata
                ),
            ),
            NotesSyncRecoveryRecord(
                recovery_id=request.recovery_id,
                operation_id=request.operation_id,
                payload=payload,
                metadata=metadata,
                expires_at=request.recovery_expires_at,
            ),
            capacity_bytes=self._capacity,
            retention_ns=CONFLICT_RECOVERY_RETENTION_NS,
        )
        return decision.admitted

    def _validate_operation(
        self,
        request: NotesSyncExecutionRequest,
        operation: NotesSyncOperationRecord,
    ) -> None:
        if request.journal_kind is not None:
            self._validate_resolution_operation_identity(request, operation)
            recovery = self._store.load_operation_recovery(operation.operation_id)
            self._require_recovery_envelope(operation, recovery)
            if self._reviewed_file_representation_digest(
                self._recovery_metadata(recovery)
            ) != _file_representation_digest(request.file):
                raise RuntimeError("stale_operation_token")
            return
        if (
            operation.root_id != request.root_id
            or operation.binding_id != request.binding_id
            or operation.kind != request.action_kind.value
            or operation.observation_token != request.observation_token
            or operation.expected_note_version != request.note.version
            or operation.expected_file_digest
            != _file_representation_digest(request.file)
        ):
            raise RuntimeError("stale_operation_token")

    @staticmethod
    def _validate_resolution_operation_identity(
        request: NotesSyncExecutionRequest,
        operation: NotesSyncOperationRecord,
    ) -> None:
        note = request.note
        if type(note) is not NotesSyncNoteSnapshot:
            raise RuntimeError("stale_operation_token")
        if (
            request.journal_kind not in _RESOLUTION_JOURNAL_ACTIONS
            or operation.root_id != request.root_id
            or operation.binding_id != request.binding_id
            or operation.kind != request.journal_kind
            or operation.observation_token != request.observation_token
            or operation.expected_note_version
            != cast(NotesSyncNoteSnapshot, note).version
            or operation.expected_file_digest is None
        ):
            raise RuntimeError("stale_operation_token")

    async def _advance(
        self,
        request: NotesSyncExecutionRequest,
    ) -> NotesSyncExecutionResult:
        while True:
            state = self._store.get_operation(request.operation_id).state
            if state is NotesSyncOperationState.RECOVERY_ADMITTED:
                self._require_reviewed_owner(request)
                note, file = await self._observe(request)
                target, source = self._classify(request, note, file)
                if not source or target == "stale":
                    # Nothing is written from a stale source. TASK-34000.51:
                    # with the target intact ("original" or "desired") the
                    # fence is the note's alone. The settle then proves the
                    # post-write baseline when the target is already
                    # "desired" (a previous attempt crashed between its write
                    # and the stage transition, so the write IS on disk), and
                    # otherwise keeps the reviewed baseline.
                    raise RuntimeError(
                        "source_moved_on"
                        if self._source_moved_only(
                            request,
                            target_intact=target != "stale",
                            source_unchanged=source,
                        )
                        else "stale_observation"
                    )
                cancelled = False
                if target == "original":
                    self._require_reviewed_owner(request)
                    if request.action_kind is NotesSyncActionKind.UPDATE_NOTE:
                        _, cancelled = await self._joined_thread_call(
                            lambda: run_worker_coroutine(
                                self._notes.replace(
                                    request.note,
                                    title=request.desired_title,
                                    content=request.file.text,
                                )
                            )
                        )
                    else:
                        # TASK-34000.48: write under the RECORDED convention.
                        # The reviewed file parses to ``lf`` when its text has
                        # no line ending, whatever the file's convention is.
                        profile = self._recorded_write_profile(request)
                        _, cancelled = await self._joined_thread_call(
                            lambda: self._filesystem.replace(
                                _file_relative_path(request.file),
                                request.note.content,
                                expected=request.file,
                                profile=profile,
                            )
                        )
                self._transition(
                    request.operation_id,
                    NotesSyncOperationState.FIRST_AUTHORITY_APPLIED,
                )
                if cancelled:
                    raise asyncio.CancelledError
                continue
            if state is NotesSyncOperationState.FIRST_AUTHORITY_APPLIED:
                self._require_reviewed_owner(request)
                await self._require_desired(request)
                self._transition(
                    request.operation_id,
                    NotesSyncOperationState.SECOND_AUTHORITY_APPLIED,
                )
                continue
            if state is NotesSyncOperationState.SECOND_AUTHORITY_APPLIED:
                self._require_reviewed_owner(request)
                note, file = await self._require_desired(request)
                desired = await self._desired_managed_memberships(request)
                self._require_reviewed_owner(request)
                _, cancelled = await self._joined_thread_call(
                    lambda: run_worker_coroutine(
                        self._notes.reconcile_managed_memberships(
                            owner_id=request.root_id,
                            desired=desired,
                        )
                    )
                )
                if cancelled:
                    raise asyncio.CancelledError
                self._require_reviewed_owner(request)
                binding = self._store.get_binding(request.binding_id)
                profile = _bound_file_serialization(file, binding.serialization)
                self._store.commit_binding_stage(
                    request.operation_id,
                    expected=binding,
                    replacement=replace(
                        binding,
                        normalized_relative_path=_file_relative_path(file),
                        stable_identity_digest=self.stable_identity_digest(file),
                        serialization=profile,
                        content_digest=_note_baseline_digest(note, profile),
                        note_version=note.version,
                    ),
                )
                self._stage(NotesSyncOperationState.BINDING_UPDATED)
                continue
            if state is NotesSyncOperationState.BINDING_UPDATED:
                note, file = await self._require_desired(request)
                self._require_current_owner(request, note=note, file=file)
                self._transition(
                    request.operation_id,
                    NotesSyncOperationState.VERIFIED,
                )
                continue
            if state is NotesSyncOperationState.VERIFIED:
                note, file = await self._require_desired(request)
                self._require_current_owner(request, note=note, file=file)
                self._checkpoint_resolution_post_authority(request, note, file)
                self._transition(
                    request.operation_id,
                    NotesSyncOperationState.COMPLETED,
                )
                return self._result(
                    request.operation_id,
                    NotesSyncOperationState.COMPLETED,
                )
            if state is NotesSyncOperationState.COMPLETED:
                return self._result(request.operation_id, state)
            raise RuntimeError("operation_needs_attention")

    async def _advance_keep_both(
        self,
        request: NotesSyncExecutionRequest,
    ) -> NotesSyncExecutionResult:
        while True:
            stage = self._keep_both_substage(request)
            await self._require_keep_both_stage_owner(request, stage)
            if stage != "recovery_admitted":
                await self._verify_checkpointed_conflict_folders(request)
            if stage in {"copy_verified", "bound_note_updated", "file_reverified"}:
                await self._verify_conflict_copy_pair(request, checkpoint=False)
            if stage in {"recovery_admitted", "folders_established", "copy_created"}:
                note, file = await self._observe(request)
                if self._classify(request, note, file) != ("original", True):
                    raise RuntimeError("stale_observation")
            cancelled = False
            if stage == "recovery_admitted":
                _, cancelled = await self._joined_thread_call(
                    lambda: run_worker_coroutine(
                        self._establish_conflict_folders(request, checkpoint=True)
                    )
                )
            elif stage == "folders_established":
                _, cancelled = await self._joined_thread_call(
                    lambda: run_worker_coroutine(
                        self._create_conflict_copy(request, checkpoint=True)
                    )
                )
            elif stage == "copy_created":
                _, cancelled = await self._joined_thread_call(
                    lambda: run_worker_coroutine(
                        self._create_conflict_placement(request, checkpoint=True)
                    )
                )
            elif stage == "placement_created":
                _, cancelled = await self._joined_thread_call(
                    lambda: run_worker_coroutine(
                        self._verify_conflict_copy_pair(request, checkpoint=True)
                    )
                )
            elif stage == "copy_verified":
                _, cancelled = await self._joined_thread_call(
                    lambda: run_worker_coroutine(self._update_bound_note(request))
                )
            elif stage == "bound_note_updated":
                _, cancelled = await self._joined_thread_call(
                    lambda: run_worker_coroutine(self._reverify_keep_both_file(request))
                )
            elif stage == "file_reverified":
                _, cancelled = await self._joined_thread_call(
                    lambda: run_worker_coroutine(
                        self._commit_keep_both_binding(request)
                    )
                )
            elif stage == "binding_updated":
                _, cancelled = await self._joined_thread_call(
                    lambda: run_worker_coroutine(self._final_verify_keep_both(request))
                )
            elif stage == "verified":
                await self._verify_conflict_copy_pair(request, checkpoint=False)
                note, file = await self._require_keep_both_desired(request)
                self._require_current_owner(request, note=note, file=file)
                self._checkpoint_resolution_post_authority(request, note, file)
                self._transition(
                    request.operation_id, NotesSyncOperationState.COMPLETED
                )
                return self._result(
                    request.operation_id, NotesSyncOperationState.COMPLETED
                )
            else:  # pragma: no cover - validated by _keep_both_substage
                raise RuntimeError("recovery_authority_changed")
            if cancelled:
                raise asyncio.CancelledError

    async def _require_keep_both_stage_owner(
        self,
        request: NotesSyncExecutionRequest,
        stage: str,
    ) -> None:
        if stage in {"binding_updated", "verified"}:
            note, file = await self._require_keep_both_desired(request)
            self._require_current_owner(request, note=note, file=file)
            return
        if stage == "file_reverified":
            binding = self._require_owner_identity(request)
            metadata = self._recovery_metadata(
                self._store.load_operation_recovery(request.operation_id)
            )
            if self._binding_matches_reviewed(binding, metadata):
                return
            note, file = await self._require_keep_both_desired(request)
            self._require_current_owner(request, note=note, file=file)
            return
        self._require_reviewed_owner(request)

    async def _establish_conflict_folders(
        self,
        request: NotesSyncExecutionRequest,
        *,
        checkpoint: bool,
    ) -> VerifiedFolder:
        authority = request.keep_both
        assert authority is not None
        parent = await self._notes.create_or_verify_manual_folder(
            ManualFolderRequest(
                authority.parent_folder_id,
                None,
                authority.parent_folder_name,
                (authority.parent_folder_name,),
            )
        )
        child = await self._notes.create_or_verify_manual_folder(
            ManualFolderRequest(
                authority.root_folder_id,
                parent.folder_id,
                authority.root_folder_name,
                (authority.parent_folder_name, authority.root_folder_name),
            )
        )
        if checkpoint:
            self._checkpoint_keep_both(
                request,
                "recovery_admitted",
                "folders_established",
                NotesSyncOperationState.RECOVERY_ADMITTED,
                folder_authority=(
                    parent.folder_id,
                    parent.version,
                    child.folder_id,
                    child.version,
                ),
            )
            self._stage(NotesSyncOperationState.RECOVERY_ADMITTED)
        return child

    def _conflict_note_request(
        self, request: NotesSyncExecutionRequest
    ) -> ConflictNoteRequest:
        authority = request.keep_both
        assert authority is not None
        note, _ = self._keep_both_authorities(request)
        return ConflictNoteRequest(
            authority.copy_note_id,
            authority.copy_title,
            note.content,
        )

    async def _create_conflict_copy(
        self,
        request: NotesSyncExecutionRequest,
        *,
        checkpoint: bool,
    ) -> NotesSyncNoteSnapshot:
        copy = await self._notes.create_or_verify_conflict_note(
            self._conflict_note_request(request)
        )
        if checkpoint:
            self._checkpoint_keep_both(
                request,
                "folders_established",
                "copy_created",
                NotesSyncOperationState.RECOVERY_ADMITTED,
                copy_authority=(copy.note_id, copy.version),
            )
            self._stage(NotesSyncOperationState.RECOVERY_ADMITTED)
        return copy

    async def _placement_request(
        self, request: NotesSyncExecutionRequest
    ) -> ManualPlacementRequest:
        _, child = self._checkpointed_conflict_folders(request)
        copy_version, _placement = self._checkpointed_conflict_effect_authority(request)
        if copy_version is None:
            raise RuntimeError("recovery_authority_changed")
        copy = await self._notes.verify_conflict_note(
            self._conflict_note_request(request)
        )
        if copy.version != copy_version:
            raise RuntimeError("recovery_authority_changed")
        return ManualPlacementRequest(child.folder_id, copy.note_id, copy.version)

    async def _create_conflict_placement(
        self,
        request: NotesSyncExecutionRequest,
        *,
        checkpoint: bool,
    ) -> VerifiedPlacement:
        placement_request = await self._placement_request(request)
        placement = await self._notes.create_or_verify_manual_placement(
            placement_request
        )
        if checkpoint:
            self._checkpoint_keep_both(
                request,
                "copy_created",
                "placement_created",
                NotesSyncOperationState.RECOVERY_ADMITTED,
                placement_authority=(placement.membership_id, placement.version),
            )
            self._stage(NotesSyncOperationState.RECOVERY_ADMITTED)
        return placement

    async def _verify_conflict_copy_pair(
        self,
        request: NotesSyncExecutionRequest,
        *,
        checkpoint: bool,
    ) -> tuple[NotesSyncNoteSnapshot, VerifiedPlacement]:
        note_request = self._conflict_note_request(request)
        copy = await self._notes.verify_conflict_note(note_request)
        placement_request = await self._placement_request(request)
        placement = await self._notes.verify_manual_placement(placement_request)
        _copy_version, expected_placement = (
            self._checkpointed_conflict_effect_authority(request)
        )
        if (
            expected_placement is None
            or copy.note_id != placement.note_id
            or (
                placement.membership_id,
                placement.version,
            )
            != expected_placement
        ):
            raise RuntimeError("recovery_authority_changed")
        if checkpoint:
            self._checkpoint_keep_both(
                request,
                "placement_created",
                "copy_verified",
                NotesSyncOperationState.RECOVERY_ADMITTED,
            )
            self._stage(NotesSyncOperationState.RECOVERY_ADMITTED)
        return copy, placement

    async def _update_bound_note(self, request: NotesSyncExecutionRequest) -> None:
        reviewed_note, reviewed_file = self._keep_both_authorities(request)
        self._require_reviewed_owner(request)
        note, file = await self._observe(request)
        target, source = self._classify(request, note, file)
        if not source or target == "stale":
            raise RuntimeError("stale_observation")
        if target == "original":
            await self._notes.replace(
                reviewed_note,
                title=request.desired_title,
                content=reviewed_file.text,
            )
        await self._require_keep_both_desired(request)
        self._checkpoint_keep_both(
            request,
            "copy_verified",
            "bound_note_updated",
            NotesSyncOperationState.RECOVERY_ADMITTED,
        )
        self._stage(NotesSyncOperationState.FIRST_AUTHORITY_APPLIED)

    async def _reverify_keep_both_file(
        self, request: NotesSyncExecutionRequest
    ) -> None:
        await self._require_keep_both_desired(request)
        self._checkpoint_keep_both(
            request,
            "bound_note_updated",
            "file_reverified",
            NotesSyncOperationState.FIRST_AUTHORITY_APPLIED,
        )
        self._stage(NotesSyncOperationState.SECOND_AUTHORITY_APPLIED)

    async def _commit_keep_both_binding(
        self, request: NotesSyncExecutionRequest
    ) -> None:
        note, file = await self._require_keep_both_desired(request)
        binding = self._require_owner_identity(request)
        if self._binding_matches_reviewed(
            binding,
            self._recovery_metadata(
                self._store.load_operation_recovery(request.operation_id)
            ),
        ):
            profile = _bound_file_serialization(file, binding.serialization)
            self._store.commit_binding_stage(
                request.operation_id,
                expected=binding,
                replacement=replace(
                    binding,
                    normalized_relative_path=_file_relative_path(file),
                    stable_identity_digest=self.stable_identity_digest(file),
                    serialization=profile,
                    content_digest=_note_baseline_digest(note, profile),
                    note_version=note.version,
                ),
            )
        elif self._binding_matches_current(request, binding, note, file):
            operation = self._store.get_operation(request.operation_id)
            if operation.state is NotesSyncOperationState.SECOND_AUTHORITY_APPLIED:
                self._store.transition_operation(
                    request.operation_id, NotesSyncOperationState.BINDING_UPDATED
                )
        else:
            raise RuntimeError("binding_authority_changed")
        self._checkpoint_keep_both(
            request,
            "file_reverified",
            "binding_updated",
            NotesSyncOperationState.BINDING_UPDATED,
        )
        self._stage(NotesSyncOperationState.BINDING_UPDATED)

    async def _final_verify_keep_both(self, request: NotesSyncExecutionRequest) -> None:
        note, file = await self._require_keep_both_desired(request)
        self._require_current_owner(request, note=note, file=file)
        await self._verify_conflict_copy_pair(request, checkpoint=False)
        self._checkpoint_keep_both(
            request,
            "binding_updated",
            "verified",
            NotesSyncOperationState.BINDING_UPDATED,
        )
        self._stage(NotesSyncOperationState.VERIFIED)

    async def _require_keep_both_desired(
        self, request: NotesSyncExecutionRequest
    ) -> tuple[
        NotesSyncNoteSnapshot,
        NotesSyncFileSnapshot | WindowsNotesSyncObservation,
    ]:
        note, file = await self._observe(request)
        target, source = self._classify(request, note, file)
        if not source or target != "desired":
            raise RuntimeError("postcondition_failed")
        return note, file

    def _checkpoint_resolution_post_authority(
        self,
        request: NotesSyncExecutionRequest,
        note: NotesSyncNoteSnapshot,
        file: _FileSnapshot,
    ) -> None:
        if request.journal_kind not in _RESOLUTION_JOURNAL_ACTIONS:
            return
        recovery = self._store.load_operation_recovery(request.operation_id)
        binding = self._store.get_binding(request.binding_id)
        self._store.checkpoint_resolution_post_authority(
            request.operation_id,
            self._resolution_authority_digest(binding, note, file),
            expected_metadata_length=len(recovery.metadata),
        )

    def _checkpoint_keep_both(
        self,
        request: NotesSyncExecutionRequest,
        current: str,
        following: str,
        expected_state: NotesSyncOperationState,
        folder_authority: tuple[str, int, str, int] | None = None,
        copy_authority: tuple[str, int] | None = None,
        placement_authority: tuple[str, int] | None = None,
    ) -> None:
        recovery = self._store.load_operation_recovery(request.operation_id)
        metadata = self._recovery_metadata(recovery)
        expected_payload_digest = metadata.get("recovery_payload_digest")
        if type(expected_payload_digest) is not str:
            raise RuntimeError("recovery_authority_changed")
        self._store.advance_conflict_substage(
            operation_id=request.operation_id,
            recovery_id=request.recovery_id,
            expected_operation_state=expected_state,
            expected_substage=current,
            next_substage=following,
            expected_payload_digest=expected_payload_digest,
            expected_metadata_length=len(recovery.metadata),
            folder_authority=folder_authority,
            copy_authority=copy_authority,
            placement_authority=placement_authority,
        )

    def _keep_both_substage(self, request: NotesSyncExecutionRequest) -> str:
        recovery = self._store.load_operation_recovery(request.operation_id)
        metadata = self._recovery_metadata(recovery)
        self._require_keep_both_payload(recovery, metadata)
        stage = metadata.get("conflict_substage")
        if type(stage) is not str or stage not in CONFLICT_SUBSTAGES:
            raise RuntimeError("recovery_authority_changed")
        longest = max(map(len, CONFLICT_SUBSTAGES))
        if metadata.get("conflict_substage_padding") != " " * (longest - len(stage)):
            raise RuntimeError("recovery_authority_changed")
        checkpointed = self._checkpointed_conflict_folders_from_metadata(metadata)
        if (stage == "recovery_admitted") != (checkpointed is None):
            raise RuntimeError("recovery_authority_changed")
        copy_version, placement = self._checkpointed_conflict_effects_from_metadata(
            metadata
        )
        stage_index = CONFLICT_SUBSTAGES.index(stage)
        if (copy_version is not None) != (
            stage_index >= CONFLICT_SUBSTAGES.index("copy_created")
        ) or (placement is not None) != (
            stage_index >= CONFLICT_SUBSTAGES.index("placement_created")
        ):
            raise RuntimeError("recovery_authority_changed")
        return stage

    async def _verify_checkpointed_conflict_folders(
        self, request: NotesSyncExecutionRequest
    ) -> tuple[VerifiedFolder, VerifiedFolder]:
        authority = request.keep_both
        assert authority is not None
        parent, child = self._checkpointed_conflict_folders(request)
        await self._notes.verify_manual_folder(
            ManualFolderRequest(
                authority.parent_folder_id,
                None,
                authority.parent_folder_name,
                (authority.parent_folder_name,),
            ),
            parent,
        )
        await self._notes.verify_manual_folder(
            ManualFolderRequest(
                authority.root_folder_id,
                parent.folder_id,
                authority.root_folder_name,
                (authority.parent_folder_name, authority.root_folder_name),
            ),
            child,
        )
        return parent, child

    def _checkpointed_conflict_folders(
        self, request: NotesSyncExecutionRequest
    ) -> tuple[VerifiedFolder, VerifiedFolder]:
        recovery = self._store.load_operation_recovery(request.operation_id)
        checkpointed = self._checkpointed_conflict_folders_from_metadata(
            self._recovery_metadata(recovery)
        )
        if checkpointed is None:
            raise RuntimeError("recovery_authority_changed")
        return checkpointed

    def _checkpointed_conflict_effect_authority(
        self,
        request: NotesSyncExecutionRequest,
    ) -> tuple[int | None, tuple[str, int] | None]:
        recovery = self._store.load_operation_recovery(request.operation_id)
        return self._checkpointed_conflict_effects_from_metadata(
            self._recovery_metadata(recovery)
        )

    @staticmethod
    def _checkpointed_conflict_effects_from_metadata(
        metadata: dict[str, object],
    ) -> tuple[int | None, tuple[str, int] | None]:
        copy_version = metadata.get("conflict_copy_note_version")
        copy_padding = metadata.get("conflict_copy_note_version_padding")
        placement_id = metadata.get("conflict_placement_membership_id")
        placement_id_padding = metadata.get("conflict_placement_membership_id_padding")
        placement_version = metadata.get("conflict_placement_version")
        placement_version_padding = metadata.get("conflict_placement_version_padding")
        if not all(
            type(value) is str
            for value in (
                copy_version,
                copy_padding,
                placement_id,
                placement_id_padding,
                placement_version,
                placement_version_padding,
            )
        ):
            raise RuntimeError("recovery_authority_changed")
        assert isinstance(copy_version, str)
        assert isinstance(copy_padding, str)
        assert isinstance(placement_id, str)
        assert isinstance(placement_id_padding, str)
        assert isinstance(placement_version, str)
        assert isinstance(placement_version_padding, str)
        if (
            copy_padding != " " * (_CONFLICT_VERSION_CAPACITY - len(copy_version))
            or placement_id_padding
            != " " * (_CONFLICT_OPAQUE_ID_CAPACITY - len(placement_id))
            or placement_version_padding
            != " " * (_CONFLICT_VERSION_CAPACITY - len(placement_version))
        ):
            raise RuntimeError("recovery_authority_changed")
        try:
            parsed_copy_version = int(copy_version) if copy_version else None
            parsed_placement_version = (
                int(placement_version) if placement_version else None
            )
            if placement_id:
                validate_notes_sync_opaque_id(placement_id, field_name="placement_id")
        except (TypeError, ValueError):
            raise RuntimeError("recovery_authority_changed") from None
        if (
            (
                parsed_copy_version is not None
                and str(parsed_copy_version) != copy_version
            )
            or (parsed_copy_version is not None and parsed_copy_version < 0)
            or (placement_id == "") != (parsed_placement_version is None)
            or (
                parsed_placement_version is not None
                and str(parsed_placement_version) != placement_version
            )
            or (parsed_placement_version is not None and parsed_placement_version < 0)
        ):
            raise RuntimeError("recovery_authority_changed")
        placement = (
            (placement_id, parsed_placement_version)
            if parsed_placement_version is not None
            else None
        )
        return parsed_copy_version, placement

    @staticmethod
    def _checkpointed_conflict_folders_from_metadata(
        metadata: dict[str, object],
    ) -> tuple[VerifiedFolder, VerifiedFolder] | None:
        values: list[tuple[str, int]] = []
        for prefix in ("conflict_parent", "conflict_root"):
            folder_id = metadata.get(f"{prefix}_actual_folder_id")
            folder_id_padding = metadata.get(f"{prefix}_actual_folder_id_padding")
            version = metadata.get(f"{prefix}_actual_folder_version")
            version_padding = metadata.get(f"{prefix}_actual_folder_version_padding")
            if not all(
                type(value) is str
                for value in (
                    folder_id,
                    folder_id_padding,
                    version,
                    version_padding,
                )
            ):
                raise RuntimeError("recovery_authority_changed")
            assert isinstance(folder_id, str)
            assert isinstance(folder_id_padding, str)
            assert isinstance(version, str)
            assert isinstance(version_padding, str)
            if folder_id_padding != " " * (
                _CONFLICT_OPAQUE_ID_CAPACITY - len(folder_id)
            ) or version_padding != " " * (_CONFLICT_VERSION_CAPACITY - len(version)):
                raise RuntimeError("recovery_authority_changed")
            if not folder_id and not version:
                values.append(("", 0))
                continue
            try:
                validate_notes_sync_opaque_id(folder_id, field_name="folder_id")
                parsed_version = int(version)
            except (TypeError, ValueError):
                raise RuntimeError("recovery_authority_changed") from None
            if parsed_version < 0 or str(parsed_version) != version:
                raise RuntimeError("recovery_authority_changed")
            values.append((folder_id, parsed_version))
        if values == [("", 0), ("", 0)]:
            return None
        if any(not folder_id for folder_id, _version in values):
            raise RuntimeError("recovery_authority_changed")
        parent_id, parent_version = values[0]
        child_id, child_version = values[1]
        return (
            VerifiedFolder(parent_id, None, "", parent_version),
            VerifiedFolder(child_id, parent_id, "", child_version),
        )

    @staticmethod
    def _require_keep_both_payload(
        recovery: NotesSyncRecoveryRecord,
        metadata: dict[str, object],
    ) -> str:
        expected = metadata.get("recovery_payload_digest")
        if (
            type(expected) is not str
            or hashlib.sha256(recovery.payload).hexdigest() != expected
        ):
            raise RuntimeError("recovery_authority_changed")
        return expected

    def _validate_keep_both_recovery(self, request: NotesSyncExecutionRequest) -> None:
        recovery = self._store.load_recovery(request.recovery_id)
        authority = request.keep_both
        assert authority is not None
        note, file = self._keep_both_authorities(request)
        metadata = self._recovery_metadata(recovery)
        payload_digest = self._require_keep_both_payload(recovery, metadata)
        if (
            recovery.operation_id != request.operation_id
            or recovery.payload != note.content.encode("utf-8")
            or payload_digest != note.content_digest
            or metadata.get("action") != NotesSyncActionKind.UPDATE_NOTE.value
            or metadata.get("underlying_action_kind")
            != NotesSyncActionKind.UPDATE_NOTE.value
            or metadata.get("direction") != request.direction.value
            or metadata.get("direction_override")
            != _encoded_override(request.direction_override)
            or metadata.get("desired_digest") != _file_content_digest(file)
            or metadata.get("desired_title") != request.desired_title
            or metadata.get("logical_folder_id") != request.logical_folder_id
            or metadata.get("conflict_parent_folder_id") != authority.parent_folder_id
            or metadata.get("conflict_parent_folder_name")
            != authority.parent_folder_name
            or metadata.get("conflict_root_folder_id") != authority.root_folder_id
            or metadata.get("conflict_root_folder_name") != authority.root_folder_name
            or metadata.get("conflict_copy_note_id") != authority.copy_note_id
            or metadata.get("conflict_copy_title") != authority.copy_title
            or metadata.get("recovery_updated_at") != note.updated_at
        ):
            raise RuntimeError("recovery_authority_changed")
        self._keep_both_substage(request)

    def _restore_keep_both_operation_state(self, operation_id: str) -> None:
        recovery = self._store.load_operation_recovery(operation_id)
        metadata = self._recovery_metadata(recovery)
        stage = metadata.get("conflict_substage")
        if type(stage) is not str:
            raise RuntimeError("recovery_authority_changed")
        target = {
            "recovery_admitted": NotesSyncOperationState.RECOVERY_ADMITTED,
            "folders_established": NotesSyncOperationState.RECOVERY_ADMITTED,
            "copy_created": NotesSyncOperationState.RECOVERY_ADMITTED,
            "placement_created": NotesSyncOperationState.RECOVERY_ADMITTED,
            "copy_verified": NotesSyncOperationState.RECOVERY_ADMITTED,
            "bound_note_updated": NotesSyncOperationState.FIRST_AUTHORITY_APPLIED,
            "file_reverified": NotesSyncOperationState.SECOND_AUTHORITY_APPLIED,
            "binding_updated": NotesSyncOperationState.BINDING_UPDATED,
            "verified": NotesSyncOperationState.VERIFIED,
        }.get(stage)
        if target is None:
            raise RuntimeError("recovery_authority_changed")
        current = self._store.transition_operation(
            operation_id, NotesSyncOperationState.RECOVERY_ADMITTED
        ).state
        path = (
            NotesSyncOperationState.FIRST_AUTHORITY_APPLIED,
            NotesSyncOperationState.SECOND_AUTHORITY_APPLIED,
            NotesSyncOperationState.BINDING_UPDATED,
            NotesSyncOperationState.VERIFIED,
        )
        for state in path:
            if current is target:
                break
            current = self._store.transition_operation(operation_id, state).state

    @staticmethod
    def _keep_both_authorities(
        request: NotesSyncExecutionRequest,
    ) -> tuple[
        NotesSyncNoteSnapshot,
        NotesSyncFileSnapshot | WindowsNotesSyncObservation,
    ]:
        note = request.note
        file = request.file
        if type(note) is not NotesSyncNoteSnapshot or type(file) not in {
            NotesSyncFileSnapshot,
            WindowsNotesSyncObservation,
        }:
            raise RuntimeError("recovery_authority_changed")
        return note, file

    def _validate_recovery(self, request: NotesSyncExecutionRequest) -> None:
        recovery = self._store.load_recovery(request.recovery_id)
        if recovery.operation_id != request.operation_id:
            raise RuntimeError("recovery_authority_changed")
        if request.action_kind is NotesSyncActionKind.UPDATE_NOTE:
            expected_payload = request.note.content.encode("utf-8")
        else:
            assert type(request.file) is NotesSyncFileSnapshot
            expected_payload = request.file.raw_bytes
        if recovery.payload != expected_payload:
            raise RuntimeError("recovery_authority_changed")
        reviewed_note = request.note
        if (
            request.journal_kind is not None
            and type(reviewed_note) is not NotesSyncNoteSnapshot
        ):
            raise RuntimeError("recovery_authority_changed")
        reviewed_note_version = (
            cast(NotesSyncNoteSnapshot, reviewed_note).version
            if request.journal_kind is not None
            and type(reviewed_note) is NotesSyncNoteSnapshot
            else None
        )
        metadata = self._recovery_metadata(recovery)
        if (
            not isinstance(metadata, dict)
            or metadata.get("action") != request.action_kind.value
            or metadata.get("desired_digest")
            != (
                _file_content_digest(request.file)
                if request.action_kind is NotesSyncActionKind.UPDATE_NOTE
                else request.note.content_digest
            )
            or metadata.get("desired_title") != request.desired_title
            or metadata.get("direction") != request.direction.value
            or metadata.get("direction_override")
            != _encoded_override(request.direction_override)
            or metadata.get("logical_folder_id") != request.logical_folder_id
            or metadata.get("recovery_title") != request.note.title
            or metadata.get("underlying_action_kind")
            != (request.action_kind.value if request.journal_kind is not None else None)
            or metadata.get("reviewed_note_version") != reviewed_note_version
            or (
                request.journal_kind is not None
                and metadata.get("recovery_payload_digest")
                != hashlib.sha256(expected_payload).hexdigest()
            )
        ):
            raise RuntimeError("recovery_authority_changed")

    @staticmethod
    def _recovery_metadata(
        recovery: NotesSyncRecoveryRecord,
    ) -> dict[str, object]:
        try:
            metadata = json.loads(recovery.metadata.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise RuntimeError("recovery_authority_changed") from None
        if not isinstance(metadata, dict):
            raise RuntimeError("recovery_authority_changed")
        return metadata

    @staticmethod
    def _require_recovery_envelope(
        operation: NotesSyncOperationRecord,
        recovery: NotesSyncRecoveryRecord,
    ) -> None:
        try:
            actual = notes_sync_recovery_envelope_digest(
                operation.kind, recovery.payload, recovery.metadata
            )
        except (NotesDeviceStateError, TypeError, ValueError):
            raise RuntimeError("recovery_authority_changed") from None
        if operation.expected_file_digest != actual:
            raise RuntimeError("recovery_authority_changed")

    @staticmethod
    def _reviewed_file_representation_digest(
        metadata: dict[str, object],
    ) -> str:
        value = metadata.get("reviewed_file_representation_digest")
        if type(value) is not str or len(value) != 64:
            raise RuntimeError("recovery_authority_changed")
        return value

    def _require_current_recovery_envelope(self, operation_id: str) -> None:
        operation = self._store.get_operation(operation_id)
        recovery = self._store.load_operation_recovery(operation_id)
        self._require_recovery_envelope(operation, recovery)

    @staticmethod
    def _required_metadata_text(
        metadata: dict[str, object],
        field_name: str,
    ) -> str:
        value = metadata.get(field_name)
        if type(value) is not str:
            raise RuntimeError("recovery_authority_changed")
        return value

    @staticmethod
    def _required_metadata_int(
        metadata: dict[str, object],
        field_name: str,
    ) -> int:
        value = metadata.get(field_name)
        if type(value) is not int or value < 0:
            raise RuntimeError("recovery_authority_changed")
        return value

    @staticmethod
    def _optional_metadata_text(
        metadata: dict[str, object],
        field_name: str,
    ) -> str | None:
        value = metadata.get(field_name)
        if value is not None and type(value) is not str:
            raise RuntimeError("recovery_authority_changed")
        return value

    @staticmethod
    def _decoded_binding_serialization(
        reviewed_binding: dict[str, object],
    ) -> NotesSyncSerializationProfile:
        raw = reviewed_binding.get("serialization")
        if not isinstance(raw, dict):
            raise RuntimeError("recovery_authority_changed")
        try:
            return NotesSyncSerializationProfile(
                utf8_bom=raw["utf8_bom"],
                newline=raw["newline"],
                final_newline=raw["final_newline"],
                mode=raw["mode"],
            )
        except (KeyError, TypeError, ValueError):
            raise RuntimeError("recovery_authority_changed") from None

    @staticmethod
    def _decoded_cleanup_identity(value: object) -> SafeSyncFileIdentity:
        if (
            not isinstance(value, list)
            or len(value) != 3
            or any(type(item) is not int for item in value)
        ):
            raise RuntimeError("recovery_authority_changed")
        return SafeSyncFileIdentity(
            device=value[0],
            inode=value[1],
            link_count=value[2],
        )

    @staticmethod
    def _decoded_candidate_serialization(
        metadata: dict[str, object],
    ) -> NotesSyncSerializationProfile:
        raw = metadata.get("candidate_serialization")
        if not isinstance(raw, dict):
            raise RuntimeError("recovery_authority_changed")
        try:
            return NotesSyncSerializationProfile(
                utf8_bom=raw["utf8_bom"],
                newline=raw["newline"],
                final_newline=raw["final_newline"],
                mode=raw["mode"],
            )
        except (KeyError, TypeError, ValueError):
            raise RuntimeError("recovery_authority_changed") from None

    async def _serialized(
        self,
        operation_id: str,
        operation: Callable[[], Awaitable[NotesSyncExecutionResult]],
    ) -> NotesSyncExecutionResult:
        """Coalesce callers sharing one executor and durable operation id."""

        lock = self._store.operation_lock(operation_id)
        async with lock:
            return await operation()

    async def _observe_reconstructed_file(
        self,
        relative_path: str,
        *,
        windows: bool,
    ) -> _FileSnapshot:
        if windows:
            candidates = await asyncio.to_thread(self._filesystem.observe)
            if type(candidates) is not tuple:
                raise RuntimeError("file_observation_failed")
            matching = tuple(
                candidate
                for candidate in candidates
                if type(candidate) is WindowsNotesSyncObservation
                and candidate.relative_path == relative_path
            )
            if len(matching) != 1:
                raise RuntimeError("file_observation_failed")
            return matching[0]
        observed = await asyncio.to_thread(self._filesystem.observe, relative_path)
        if type(observed) is not NotesSyncFileSnapshot:
            raise RuntimeError("file_observation_failed")
        return observed

    @staticmethod
    def _reconstructed_original_file(
        relative_path: str,
        payload: bytes,
        representation_digest: str,
        metadata: dict[str, object],
    ) -> NotesSyncFileSnapshot:
        binding = metadata.get("binding")
        if not isinstance(binding, dict):
            raise RuntimeError("recovery_authority_changed")
        raw_profile = binding.get("serialization")
        if not isinstance(raw_profile, dict):
            raise RuntimeError("recovery_authority_changed")
        try:
            profile = NotesSyncSerializationProfile(
                utf8_bom=raw_profile["utf8_bom"],
                newline=raw_profile["newline"],
                final_newline=raw_profile["final_newline"],
                mode=raw_profile["mode"],
            )
        except (KeyError, TypeError, ValueError):
            raise RuntimeError("recovery_authority_changed") from None
        state = _decoded_reviewed_state(
            relative_path,
            metadata.get("file_reviewed_state"),
            payload,
        )
        logical = _logical_text(payload, profile)
        identity = NotesSyncFileIdentity(
            device=state.identity.device,
            inode=state.identity.inode,
            link_count=state.identity.link_count,
        )
        return NotesSyncFileSnapshot(
            observation=NotesSyncFileObservation(
                relative_path=relative_path,
                identity=identity,
                content_digest=hashlib.sha256(logical.encode("utf-8")).hexdigest(),
                size_bytes=len(payload),
                serialization=profile,
            ),
            text=logical,
            raw_bytes=payload,
            reviewed_state=state,
            representation_digest=representation_digest,
        )

    async def _advance_restore(
        self,
        request: NotesSyncExecutionRequest,
    ) -> NotesSyncExecutionResult:
        note, file = await self._observe(request)
        self._require_restore_owner(request, note, file)
        state = self._classify_restore(request, note, file)
        if state == "stale":
            raise RuntimeError("stale_restore_observation")
        cancelled = False
        if state == "desired":
            self._require_restore_owner(request, note, file)
            if request.action_kind is NotesSyncActionKind.UPDATE_NOTE:
                _, cancelled = await self._joined_thread_call(
                    lambda: run_worker_coroutine(
                        self._notes.replace(
                            note,
                            title=request.note.title,
                            content=request.note.content,
                        )
                    )
                )
            else:
                # TASK-34000.48: the restore writes the reviewed text back
                # under the RECORDED convention, not under whatever the
                # newline-free desired file parses to.
                profile = self._recorded_write_profile(request)
                _, cancelled = await self._joined_thread_call(
                    lambda: self._filesystem.replace(
                        _file_relative_path(request.file),
                        request.file.text,
                        expected=file,
                        profile=profile,
                    )
                )
        self._transition(
            request.operation_id,
            NotesSyncOperationState.FIRST_AUTHORITY_APPLIED,
        )
        if cancelled:
            raise asyncio.CancelledError
        note, file = await self._require_restored(request)
        self._require_restore_owner(request, note, file)
        self._transition(
            request.operation_id,
            NotesSyncOperationState.SECOND_AUTHORITY_APPLIED,
        )
        self._require_restore_owner(request, note, file)
        cancelled = await self._reconcile_without_binding(request)
        if cancelled:
            raise asyncio.CancelledError
        self._require_restore_owner(request, note, file)
        binding = self._store.get_binding(request.binding_id)
        profile = _bound_file_serialization(file, binding.serialization)
        self._store.commit_binding_stage(
            request.operation_id,
            expected=binding,
            replacement=replace(
                binding,
                state=NotesSyncBindingState.DISCONNECTED,
                normalized_relative_path=_file_relative_path(file),
                stable_identity_digest=self.stable_identity_digest(file),
                serialization=profile,
                content_digest=_note_baseline_digest(note, profile),
                note_version=note.version,
            ),
        )
        self._stage(NotesSyncOperationState.BINDING_UPDATED)
        note, file = await self._require_restored(request)
        self._require_restore_owner(request, note, file)
        self._transition(
            request.operation_id,
            NotesSyncOperationState.VERIFIED,
        )
        note, file = await self._require_restored(request)
        self._require_restore_owner(request, note, file)
        self._transition(
            request.operation_id,
            NotesSyncOperationState.COMPLETED,
        )
        return self._result(request.operation_id, NotesSyncOperationState.COMPLETED)

    def _require_restore_owner(
        self,
        request: NotesSyncExecutionRequest,
        note: NotesSyncNoteSnapshot,
        file: _FileSnapshot,
    ) -> None:
        root = self._store.get_root(request.root_id)
        binding = self._store.get_binding(request.binding_id)
        if (
            root.state is not NotesSyncRootState.ACTIVE
            or root.logical_folder_id != request.logical_folder_id
            or root.direction is not request.direction
            or binding.state
            not in {NotesSyncBindingState.ACTIVE, NotesSyncBindingState.DISCONNECTED}
            or binding.root_id != request.root_id
            or binding.note_scope_id != request.note.note_scope_id
            or binding.note_id != request.note.note_id
            or binding.normalized_relative_path != _file_relative_path(request.file)
        ):
            raise RuntimeError("binding_authority_changed")
        self._require_direction(request)
        metadata = self._recovery_metadata(
            self._store.load_recovery(request.recovery_id)
        )
        disconnected_match = (
            binding.state is NotesSyncBindingState.DISCONNECTED
            and binding.stable_identity_digest == self.stable_identity_digest(file)
            and binding.serialization
            == _bound_file_serialization(file, binding.serialization)
            and _note_matches_baseline(
                note, binding.content_digest, binding.serialization
            )
        )
        if not (
            self._binding_matches_reviewed(binding, metadata)
            or self._binding_matches_current(request, binding, note, file)
            or disconnected_match
        ):
            raise RuntimeError("binding_authority_changed")

    def _classify_restore(
        self,
        request: NotesSyncExecutionRequest,
        note: NotesSyncNoteSnapshot,
        file: NotesSyncFileSnapshot,
    ) -> str:
        if request.action_kind is NotesSyncActionKind.UPDATE_NOTE:
            if file != request.file:
                return "stale"
            restored = (
                note.note_scope_id == request.note.note_scope_id
                and note.note_id == request.note.note_id
                and note.title == request.note.title
                and note.content == request.note.content
                and note.version >= request.note.version
            )
            desired = (
                note.note_scope_id == request.note.note_scope_id
                and note.note_id == request.note.note_id
                and note.title == request.desired_title
                and note.content == request.file.text
                and note.version >= request.note.version + 1
            )
        else:
            if (
                type(file) is not NotesSyncFileSnapshot
                or type(request.file) is not NotesSyncFileSnapshot
            ):
                return "stale"
            if note != request.note:
                return "stale"
            reviewed = _file_serialization(request.file)
            restored = (
                file.observation.relative_path == request.file.observation.relative_path
                and file.raw_bytes == request.file.raw_bytes
                and _bound_file_serialization(file, reviewed) == reviewed
            )
            desired = self._file_holds_note(
                file, request.note, request.file, self._recorded_profile(request)
            )
        return "restored" if restored else "desired" if desired else "stale"

    async def _require_restored(
        self,
        request: NotesSyncExecutionRequest,
    ) -> tuple[NotesSyncNoteSnapshot, _FileSnapshot]:
        note, file = await self._observe(request)
        if self._classify_restore(request, note, file) != "restored":
            raise RuntimeError("restore_postcondition_failed")
        return note, file

    async def _reconcile_without_binding(
        self,
        request: NotesSyncExecutionRequest,
    ) -> bool:
        root = self._store.get_root(request.root_id)
        selected_binding = self._store.get_binding(request.binding_id)
        if (
            root.logical_folder_id != request.logical_folder_id
            or root.direction is not request.direction
            or root.state is not NotesSyncRootState.ACTIVE
            or selected_binding.state
            not in {NotesSyncBindingState.ACTIVE, NotesSyncBindingState.DISCONNECTED}
            or selected_binding.root_id != request.root_id
            or selected_binding.note_scope_id != request.note.note_scope_id
            or selected_binding.note_id != request.note.note_id
        ):
            raise RuntimeError("binding_authority_changed")
        desired = await self._desired_managed_memberships(
            request, exclude_binding_id=request.binding_id
        )
        _, cancelled = await self._joined_thread_call(
            lambda: run_worker_coroutine(
                self._notes.reconcile_managed_memberships(
                    owner_id=request.root_id,
                    desired=desired,
                )
            )
        )
        return cancelled

    @staticmethod
    def _require_direction(request: NotesSyncExecutionRequest) -> None:
        allowed = {
            NotesSyncDirection.BIDIRECTIONAL: {
                NotesSyncActionKind.CREATE_NOTE,
                NotesSyncActionKind.UPDATE_NOTE,
                NotesSyncActionKind.CREATE_FILE,
                NotesSyncActionKind.UPDATE_FILE,
                NotesSyncActionKind.MOVE_FILE,
            },
            NotesSyncDirection.FOLDER_TO_NOTES: {
                NotesSyncActionKind.CREATE_NOTE,
                NotesSyncActionKind.UPDATE_NOTE,
                NotesSyncActionKind.MOVE_FILE,
            },
            NotesSyncDirection.NOTES_TO_FOLDER: {
                NotesSyncActionKind.CREATE_FILE,
                NotesSyncActionKind.UPDATE_FILE,
            },
        }
        if (
            request.action_kind not in allowed[request.direction]
            and request.direction_override is None
        ):
            raise RuntimeError("direction_disallows_action")

    def _require_reviewed_owner(self, request: NotesSyncExecutionRequest) -> None:
        binding = self._require_owner_identity(request)
        recovery = self._store.load_recovery(request.recovery_id)
        if not self._binding_matches_reviewed(
            binding,
            self._recovery_metadata(recovery),
        ):
            raise RuntimeError("binding_authority_changed")

    @staticmethod
    def _binding_matches_reviewed(
        binding: NotesSyncBindingRecord,
        metadata: dict[str, object],
    ) -> bool:
        reviewed = metadata.get("binding")
        if not isinstance(reviewed, dict):
            return False
        serialization = reviewed.get("serialization")
        return not (
            not isinstance(serialization, dict)
            or binding.stable_identity_digest != reviewed.get("stable_identity_digest")
            or binding.content_digest != reviewed.get("content_digest")
            or binding.note_version != reviewed.get("note_version")
            or binding.serialization.utf8_bom != serialization.get("utf8_bom")
            or binding.serialization.newline != serialization.get("newline")
            or binding.serialization.final_newline != serialization.get("final_newline")
            or binding.serialization.mode != serialization.get("mode")
        )

    def _require_current_owner(
        self,
        request: NotesSyncExecutionRequest,
        *,
        note: NotesSyncNoteSnapshot,
        file: _FileSnapshot,
    ) -> None:
        binding = self._require_owner_identity(request)
        if not self._binding_matches_current(request, binding, note, file):
            raise RuntimeError("binding_authority_changed")

    def _binding_matches_current(
        self,
        request: NotesSyncExecutionRequest,
        binding: NotesSyncBindingRecord,
        note: NotesSyncNoteSnapshot,
        file: _FileSnapshot,
    ) -> bool:
        """Whether the binding describes ``note``/``file`` as just committed.

        The update_file arm checks the FILE against the binding only: it
        relies on every caller having first run ``_require_desired`` /
        ``_require_keep_both_desired`` / ``_classify_restore`` (the exact
        re-observe of the admitted note). Do not re-add a note-version
        clause here "for safety" -- see ``_note_matches_baseline``
        (TASK-34000.49).
        """

        digest_matches = (
            _note_matches_baseline(note, binding.content_digest, binding.serialization)
            if request.action_kind is NotesSyncActionKind.UPDATE_NOTE
            else binding.content_digest == _file_content_digest(file)
        )
        return not (
            binding.stable_identity_digest != self.stable_identity_digest(file)
            or binding.serialization
            != _bound_file_serialization(file, binding.serialization)
            or not digest_matches
        )

    def _require_owner_identity(
        self,
        request: NotesSyncExecutionRequest,
    ) -> NotesSyncBindingRecord:
        root = self._store.get_root(request.root_id)
        binding = self._store.get_binding(request.binding_id)
        if (
            root.state is not NotesSyncRootState.ACTIVE
            or root.logical_folder_id != request.logical_folder_id
            or root.direction is not request.direction
            or binding.state is not NotesSyncBindingState.ACTIVE
            or binding.root_id != request.root_id
            or binding.note_scope_id != request.note.note_scope_id
            or binding.note_id != request.note.note_id
            or binding.normalized_relative_path != _file_relative_path(request.file)
        ):
            raise RuntimeError("binding_authority_changed")
        self._require_direction(request)
        return binding

    async def _observe(
        self,
        request: NotesSyncExecutionRequest,
    ) -> tuple[NotesSyncNoteSnapshot, _FileSnapshot]:
        note = await asyncio.to_thread(
            lambda: run_worker_coroutine(self._notes.observe(request.note.note_id))
        )
        if type(request.file) is WindowsNotesSyncObservation:
            candidates = await asyncio.to_thread(self._filesystem.observe)
            if type(candidates) is not tuple:
                raise RuntimeError("file_observation_failed")
            matching = tuple(
                candidate
                for candidate in candidates
                if type(candidate) is WindowsNotesSyncObservation
                and candidate.relative_path == request.file.relative_path
            )
            if len(matching) != 1:
                raise RuntimeError("file_observation_failed")
            return note, matching[0]
        observed = await asyncio.to_thread(
            self._filesystem.observe, _file_relative_path(request.file)
        )
        if type(observed) is not NotesSyncFileSnapshot:
            raise RuntimeError("file_observation_failed")
        return note, observed

    @staticmethod
    async def _joined_thread_call(
        function: Callable[[], object],
    ) -> tuple[object, bool]:
        """Finish one admitted mutation before re-delivering cancellation."""

        task = asyncio.create_task(asyncio.to_thread(function))
        try:
            return await asyncio.shield(task), False
        except asyncio.CancelledError:
            if task.cancelled():
                raise
            return await task, True

    def _classify(
        self,
        request: NotesSyncExecutionRequest,
        note: NotesSyncNoteSnapshot,
        file: _FileSnapshot,
    ) -> tuple[str, bool]:
        if request.action_kind is NotesSyncActionKind.UPDATE_NOTE:
            source_unchanged = file == request.file
            original = note == request.note
            desired = (
                note.note_scope_id == request.note.note_scope_id
                and note.note_id == request.note.note_id
                and note.version == request.note.version + 1
                and note.title == request.desired_title
                and note.content == request.file.text
            )
        else:
            if (
                type(file) is not NotesSyncFileSnapshot
                or type(request.file) is not NotesSyncFileSnapshot
            ):
                return "stale", False
            source_unchanged = note == request.note
            original = file == request.file
            desired = self._file_holds_note(
                file, request.note, request.file, self._recorded_profile(request)
            )
        return ("original" if original else "desired" if desired else "stale"), (
            source_unchanged
        )

    def _recorded_profile(
        self, request: NotesSyncExecutionRequest
    ) -> NotesSyncSerializationProfile:
        """The convention the binding records for the request's file (TASK-34000.48).

        Raises:
            RuntimeError: ``binding_authority_changed`` when the request's
                binding no longer exists -- the owner check's own answer,
                never a storage error (fix round 1, review Minor 5).
        """

        try:
            return self._store.get_binding(request.binding_id).serialization
        except NotesDeviceStateError:
            raise RuntimeError("binding_authority_changed") from None

    def _recorded_write_profile(
        self, request: NotesSyncExecutionRequest
    ) -> NotesSyncSerializationProfile:
        """The profile an ``update_file`` / restore write goes out under.

        TASK-34000.48: the reviewed snapshot's own parse, with ``newline``
        taken from the binding when the reviewed text carries no line ending
        -- ``_validate_initial`` has already required this to equal the
        binding's profile, so a multi-line write over a one-line CRLF file
        comes out CRLF.
        """

        assert request.file is not None
        return _bound_file_serialization(request.file, self._recorded_profile(request))

    @staticmethod
    def _file_holds_note(
        file: NotesSyncFileSnapshot,
        note: NotesSyncNoteSnapshot,
        reviewed: NotesSyncFileSnapshot,
        recorded: NotesSyncSerializationProfile,
    ) -> bool:
        """Whether ``file`` is exactly what writing ``note`` over ``reviewed`` leaves.

        TASK-34000.2: like is compared with like -- the bytes on disk against
        ``serialize(note, profile)`` under the reviewed file's own profile.
        The old check compared the file's decoded text with the RAW note, so
        a note without a trailing newline never matched its own correctly
        written file (the profile re-adds the newline) and every such write
        was fenced at ``postcondition_failed``.

        TASK-34000.48: "the reviewed file's own profile" is what it proves
        against ``recorded`` (the binding's convention): a reviewed text with
        no line ending keeps the recorded newline, and so does the written
        file when the note has none either.
        """

        profile = proven_profile(reviewed.observation.serialization, reviewed.text, recorded)
        return (
            file.observation.relative_path == reviewed.observation.relative_path
            and proven_profile(file.observation.serialization, file.text, profile)
            == profile
            and file.raw_bytes == _represented_bytes(note.content, profile)
        )

    async def _require_desired(
        self,
        request: NotesSyncExecutionRequest,
    ) -> tuple[NotesSyncNoteSnapshot, _FileSnapshot]:
        note, file = await self._observe(request)
        target, source = self._classify(request, note, file)
        if not source or target != "desired":
            # TASK-34000.51: the write is exactly on disk and only the note
            # moved on -> ``source_moved_on``; the settle proves the write
            # from the file and commits the post-write baseline. A target
            # that is not the desired one keeps ``postcondition_failed``.
            raise RuntimeError(
                "source_moved_on"
                if self._source_moved_only(
                    request,
                    target_intact=target == "desired",
                    source_unchanged=source,
                )
                else "postcondition_failed"
            )
        return note, file

    def _stage(self, state: NotesSyncOperationState) -> None:
        if self._after_stage is not None:
            self._after_stage(state)

    def _transition(
        self,
        operation_id: str,
        state: NotesSyncOperationState,
    ) -> None:
        self._store.transition_operation(operation_id, state)
        self._stage(state)

    @staticmethod
    def _bounded_reason(error: Exception) -> str:
        candidate: object | None = None
        if type(error) in {
            NotesSyncAuthorityError,
            NotesSyncFilesystemError,
            NotesSyncFilesystemPartialError,
        }:
            typed = error.reason_code
            candidate = typed if typed in _TYPED_REASON_CODES else None
        if candidate is None:
            raw = str(error)
            candidate = (
                raw
                if type(error) is RuntimeError and raw in _INTERNAL_REASONS
                else None
            )
        if candidate is None:
            return "executor_failed"
        try:
            selected = validate_notes_sync_reason_code(candidate)
        except (TypeError, ValueError):
            return "executor_failed"
        return selected or "executor_failed"

    def _result(
        self,
        operation_id: str,
        state: NotesSyncOperationState,
        reason_code: str | None = None,
    ) -> NotesSyncExecutionResult:
        recovery_required = (
            state is NotesSyncOperationState.NEEDS_ATTENTION
            and self._store.find_operation_recovery(operation_id) is not None
        )
        return NotesSyncExecutionResult(
            operation_id=operation_id,
            state=state,
            recovery_required=recovery_required,
            reason_code=reason_code,
            choices=_ATTENTION_CHOICES if recovery_required else (),
        )


__all__ = [
    "NOTES_SYNC_SETTLEABLE_ATTENTION_KINDS",
    "NotesSyncDirectionOverride",
    "NotesSyncExecutionPartialError",
    "NotesSyncExecutionRequest",
    "NotesSyncExecutionResult",
    "NotesSyncExecutor",
    "NotesSyncRecoveryChoice",
    "NotesSyncUndoRequest",
]
