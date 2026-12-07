"""Local workspace registry service."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
import base64
from contextlib import closing, contextmanager, nullcontext
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
import hashlib
import inspect
from itertools import batched
import json
from pathlib import Path, PurePosixPath
import re
from secrets import token_urlsafe
import sqlite3
import sys
import threading
from types import ModuleType
from typing import TYPE_CHECKING, Any, ContextManager, Protocol
from uuid import NAMESPACE_URL, RFC_4122, UUID, uuid4, uuid5

if TYPE_CHECKING:
    from tldw_chatbook.Utils.filesystem_identity import DirectoryChain
    from .project_index.models import IndexAuthorityReader, IndexAuthorityFence


from loguru import logger

from tldw_chatbook.Chat.rag_scope import (
    RagScope,
    ScopeItem,
    parse_scope,
    serialize_scope,
)
from tldw_chatbook.DB.Workspace_DB import WorkspaceDB
from tldw_chatbook.DB.base_db import operation_owned_connection
from tldw_chatbook.Utils.input_validation import validate_workspace_name
from tldw_chatbook.Utils.path_validation import fold_path_part
from tldw_chatbook.Utils.sensitive_paths import find_root_binding_conflict

from .models import (
    _membership_from_row,
    _quick_note_receipt_from_row,
    DEFAULT_WORKSPACE_DESCRIPTION,
    DEFAULT_WORKSPACE_ID,
    DEFAULT_WORKSPACE_NAME,
    BindingExclusion,
    RuntimeBindingKind,
    RuntimeBindingStatus,
    ResearchQuickNoteReceipt,
    WorkspaceAuthority,
    WorkspaceAssistantDefaults,
    WorkspaceMembership,
    WorkspaceRecord,
    WorkspaceRuntimeBinding,
    WorkspaceSyncStatus,
    WorkspaceTransferPolicy,
    _WorkspaceOutputMembershipAccess,
    registry_now_iso,
)
from .change_review_consent import (
    ChangeReviewConsent,
    ChangeReviewState,
    ChangeReviewStateConflict,
    MISSING_CHANGE_REVIEW_REVISION,
)


_STORAGE_FAILURE_MESSAGE = "Workspace registry storage failed."
_MEMBERSHIP_KEYS_PER_QUERY = 200  # Two SQL parameters per key.
_OMITTED_ASSISTANT_DEFAULTS = object()
_QUICK_NOTE_LEASE_SECONDS = 30
_QUICK_NOTE_ABANDON_SECONDS = 7 * 24 * 60 * 60
_QUICK_NOTE_MAX_FAILURES = 3
_QUICK_NOTE_FAILURE_REASONS = {
    "proof_mismatch",
    "owner_conflict",
    "owner_missing",
    "owner_unavailable",
    "registry_failure",
}


def _parse_utc_timestamp(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _future_timestamp(value: str, seconds: int) -> str:
    return (_parse_utc_timestamp(value) + timedelta(seconds=seconds)).isoformat()


def _monotonic_timestamp(previous: str, candidate: str) -> str:
    return (
        previous
        if _parse_utc_timestamp(previous) >= _parse_utc_timestamp(candidate)
        else candidate
    )


def _length_prefixed_identity(*axes: str) -> str:
    payload = bytearray()
    for axis in axes:
        encoded = axis.encode("utf-8")
        payload.extend(len(encoded).to_bytes(4, "big"))
        payload.extend(encoded)
    return base64.urlsafe_b64encode(bytes(payload)).decode("ascii")


def _validate_quick_note_operation_token(value: str) -> None:
    if not value.startswith("research-note-") or len(value) != 46:
        raise ValueError("operation_token is not an app-minted Quick Note token")
    try:
        operation_uuid = UUID(hex=value.removeprefix("research-note-"))
    except ValueError as exc:
        raise ValueError(
            "operation_token is not an app-minted Quick Note token"
        ) from exc
    if (
        operation_uuid.version != 4
        or operation_uuid.variant != RFC_4122
        or value != f"research-note-{operation_uuid.hex}"
    ):
        raise ValueError("operation_token is not an app-minted Quick Note token")


def _opaque_receipt_token(factory: Callable[[], str], field_name: str) -> str:
    raw = _normalize_required_text(factory(), field_name)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class _ChangeReviewBindingOwner(Protocol):
    def binding_added(
        self,
        workspace_id: str,
        binding: WorkspaceRuntimeBinding,
    ) -> None: ...


class WorkspaceToolProfileGuard(Protocol):
    """Dependency-inverted lifecycle boundary for assistant-default writes."""

    def mutation_scope(
        self,
        *,
        action: str,
        workspace_id: str,
        current_defaults: WorkspaceAssistantDefaults | None,
        intended_defaults: WorkspaceAssistantDefaults | None,
        confirmation_token: str | None,
    ) -> ContextManager[None]: ...


class DeferredWorkspaceToolProfileGuard:
    """Fail closed until the deferred portable-profile authority is complete.

    Ordinary assistant-default edits that leave the Tool Profile reference
    unchanged may proceed during startup. Any create, replace, or clear that
    changes that reference is rejected until one complete lifecycle guard is
    activated. Activation validates before assignment and cannot replace a
    different active guard.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active_guard: WorkspaceToolProfileGuard | None = None

    @property
    def active_guard(self) -> WorkspaceToolProfileGuard | None:
        """Return the complete delegate, or ``None`` while fail-closed."""
        with self._lock:
            return self._active_guard

    def activate(self, guard: WorkspaceToolProfileGuard) -> bool:
        """Install the complete guard once after validating its interface."""
        if guard is self or not callable(getattr(guard, "mutation_scope", None)):
            raise WorkspaceRegistryServiceError(
                "Tool profile authority is unavailable."
            )
        with self._lock:
            if self._active_guard is guard:
                return False
            if self._active_guard is not None:
                raise WorkspaceRegistryServiceError(
                    "Tool profile authority is already active."
                )
            self._active_guard = guard
        return True

    @contextmanager
    def mutation_scope(
        self,
        *,
        action: str,
        workspace_id: str,
        current_defaults: WorkspaceAssistantDefaults | None,
        intended_defaults: WorkspaceAssistantDefaults | None,
        confirmation_token: str | None,
    ):
        """Delegate when ready; otherwise reject Tool Profile changes."""
        with self._lock:
            active = self._active_guard
        if active is None:
            current_profile = (
                current_defaults.tool_policy_profile_id
                if current_defaults is not None
                else None
            )
            intended_profile = (
                intended_defaults.tool_policy_profile_id
                if intended_defaults is not None
                else None
            )
            if current_profile != intended_profile:
                raise WorkspaceRegistryServiceError(
                    "Tool profile authority is unavailable."
                )
            yield
            return
        with active.mutation_scope(
            action=action,
            workspace_id=workspace_id,
            current_defaults=current_defaults,
            intended_defaults=intended_defaults,
            confirmation_token=confirmation_token,
        ):
            yield


def _filesystem_binding_missing(locator: str) -> bool:
    """Whether a local-filesystem binding's locator no longer resolves safely.

    A bound folder counts as missing not only once it no longer exists, but
    also once the path has been replaced by a symlink or its resolved form
    no longer matches the stored locator. ``add_folder_binding`` always
    stores an already-resolved path, so any drift here means a symlink or
    mount trick appeared along the path after binding -- trusting it could
    silently widen the sandboxed root at enforcement time (ADR-028).

    Args:
        locator: The binding's stored (already-resolved) folder path.

    Returns:
        True if the locator no longer points at a real, non-symlinked
        directory matching its own resolved form; False otherwise.
    """
    folder = Path(locator)
    if folder.is_symlink():
        return True
    if not folder.is_dir():
        return True
    try:
        return folder.resolve() != folder
    except OSError:
        return True


class WorkspaceRegistryServiceError(Exception):
    """Base exception for workspace registry failures."""


class WorkspacePinStale(WorkspaceRegistryServiceError):
    """A reviewed workspace folder proposal no longer matches its source."""


@dataclass(frozen=True, slots=True)
class WorkspaceFolderPin:
    """Committed folder or exact existing binding and its actual access."""

    binding: WorkspaceRuntimeBinding
    inserted: bool


class WorkspaceMembershipConflict(WorkspaceRegistryServiceError):
    """The output membership changed after the caller captured it."""
    def __init__(self) -> None:
        super().__init__("The workspace output link changed. Refresh and try again.")


class WorkspaceArchiveConflict(WorkspaceRegistryServiceError):
    """The captured workspace archive episode or name no longer matches."""

    def __init__(self, workspace_id: str) -> None:
        super().__init__("Workspace archive state changed. Refresh and try again.")
        self.workspace_id = workspace_id


class WorkspaceNotFound(WorkspaceRegistryServiceError):
    """Raised when a workspace operation targets a missing workspace."""


class DuplicateWorkspace(WorkspaceRegistryServiceError):
    """Raised when a workspace id already exists."""


class BindingNotFound(WorkspaceRegistryServiceError):
    """Raised when a runtime binding id does not exist."""

    def __init__(self, binding_id: str) -> None:
        super().__init__(f"Runtime binding not found: {binding_id}")
        self.binding_id = binding_id


def _validate_folder_path_rules(path: str | Path) -> Path:
    """Validate filesystem and sensitive-path rules for a candidate folder.

    Private helper; does not check existing bindings. Resolves and vets the
    path itself: existence, root/home rejection, and sensitive-path denylist.
    Raises WorkspaceRegistryServiceError on failure.
    """
    candidate = Path(path).expanduser()
    try:
        resolved = candidate.resolve()
    except OSError as exc:
        raise WorkspaceRegistryServiceError(
            f"Folder path could not be resolved: {candidate}"
        ) from exc
    if not resolved.is_dir():
        raise WorkspaceRegistryServiceError(
            f"Folder does not exist or is not a directory: {resolved}"
        )
    if resolved == Path(resolved.anchor):
        raise WorkspaceRegistryServiceError(
            "The filesystem root cannot be bound to a workspace."
        )
    if resolved == Path.home().resolve():
        raise WorkspaceRegistryServiceError(
            "Your home directory itself cannot be bound; choose a "
            "project folder inside it."
        )
    # TASK-857: the sensitive-path denylist used to only be consulted
    # at file-tool READ/WRITE time, never here at the binding gate --
    # so binding e.g. ~/.config/tldw_cli (this app's own config,
    # API keys included), get_user_data_dir() (every app database), or
    # ~/.ssh as a workspace folder root all passed this check, widening
    # what the agent file tools can reach up to the edge of whatever
    # the denylist enumerates. See ``find_root_binding_conflict`` for
    # the exact "is, or contains, or is contained by" rule.
    conflict = find_root_binding_conflict(resolved)
    if conflict is not None:
        raise WorkspaceRegistryServiceError(
            f"'{resolved}' cannot be bound: it is, or contains, the "
            f"protected path '{conflict}'. Choose a folder that does "
            f"not overlap this application's own data, configuration, "
            f"or credential directories."
        )
    return resolved


def same_local_folder(left: Path, right: Path) -> bool:
    """Whether two paths name one folder, also in another case where that is so."""
    if left == right:
        return True
    if fold_path_part(left.as_posix()) != fold_path_part(right.as_posix()):
        return False
    try:
        return left.samefile(right)
    except OSError:
        return False


def _validate_folder_overlap(
    resolved: Path,
    existing_locators: Sequence[str],
) -> None:
    """Validate that a folder does not duplicate or nest existing bindings.

    Private helper; assumes path has already passed filesystem/sensitive checks.
    Raises WorkspaceRegistryServiceError if the path duplicates or nests
    any existing binding, or if any existing binding nests within the path.
    """
    for locator in existing_locators:
        existing_path = Path(locator)
        if same_local_folder(resolved, existing_path):
            raise WorkspaceRegistryServiceError(
                f"{resolved} is already bound to this workspace."
            )
        if any(same_local_folder(parent, existing_path) for parent in resolved.parents):
            raise WorkspaceRegistryServiceError(
                f"{resolved} is inside the already-bound folder {existing_path}."
            )
        if any(same_local_folder(parent, resolved) for parent in existing_path.parents):
            raise WorkspaceRegistryServiceError(
                f"The already-bound folder {existing_path} is inside "
                f"{resolved}; remove it first."
            )


#: Interpreter command charset for SSH bindings (spec: "Charset
#: validation, three distinct sets"). The value crosses the remote
#: command line, so it is one whitespace-free token of basename/path
#: characters — no shell metacharacters — and must not start with ``-``
#: (enforced separately in :func:`_validate_ssh_python_interpreter`,
#: mirroring the locator-component dash rule).
_SSH_PYTHON_INTERPRETER_RE = re.compile(r"[A-Za-z0-9_./-]+")


def _validate_ssh_python_interpreter(value: Any) -> None:
    """Vet the remote python interpreter command for an SSH binding.

    Args:
        value: Candidate interpreter command (expected ``str``).

    Raises:
        WorkspaceRegistryServiceError: If the value is not a string of
            one or more ``[A-Za-z0-9_./-]`` characters (no spaces or
            shell metacharacters) or starts with ``-``.
    """
    if not isinstance(value, str) or not _SSH_PYTHON_INTERPRETER_RE.fullmatch(value):
        raise WorkspaceRegistryServiceError(
            f"Invalid python interpreter {value!r}: allowed charset is "
            "[A-Za-z0-9_./-] with no spaces"
        )
    if value.startswith("-"):
        raise WorkspaceRegistryServiceError(
            f"Invalid python interpreter {value!r}: leading '-' is not allowed"
        )


def _ssh_canonical_identity(
    metadata: Mapping[str, Any],
) -> tuple[str, int, str | None] | None:
    """Read a stored SSH binding's canonical identity from its metadata.

    Private helper for the overlap check. Returns ``None`` for rows whose
    metadata lacks a well-formed identity (hand-edited or foreign writes):
    such rows cannot be grouped by destination and are skipped rather
    than crashing admission — the same defensive-read posture as
    ``binding_exclusion_entries``.
    """
    host = metadata.get("canonical_host")
    port = metadata.get("canonical_port")
    user = metadata.get("canonical_user")
    if not isinstance(host, str) or not host:
        return None
    if not isinstance(port, int) or isinstance(port, bool):
        return None
    if user is not None and not isinstance(user, str):
        return None
    return (host, port, user)


def _validate_ssh_overlap(
    identity: tuple[str, int, str | None],
    path: PurePosixPath,
    existing_bindings: Sequence[WorkspaceRuntimeBinding],
) -> None:
    """Validate that an SSH root does not duplicate or nest existing ones.

    Private helper; keyed on the ``ssh -G``-resolved canonical identity
    (hostname, port, user) so alias-vs-hostname spellings of one
    destination collide, while different hosts (or ports) never do.
    Local-filesystem bindings never participate: the caller passes only
    SSH bindings, and a remote path never conflicts with a laptop path.
    Raises WorkspaceRegistryServiceError on duplicate or nesting in
    either direction.
    """
    # Deferred (ADR-097 boot ratchet): the registry loads at UI-ready, the
    # SSH locator module only when an SSH binding is added or checked.
    from tldw_chatbook.Tools.remote_binding_locator import (
        RemoteLocatorError,
        parse_remote_locator,
    )

    for binding in existing_bindings:
        if _ssh_canonical_identity(binding.metadata) != identity:
            continue
        try:
            existing_path = parse_remote_locator(binding.locator).path
        except RemoteLocatorError:
            # Defensive: rows are written via locator_string(), so an
            # unparseable locator means a foreign/hand-edited row; it
            # cannot be compared and must not crash admission.
            logger.debug(
                "ssh binding overlap check skipped an unparseable locator",
                binding_id=binding.binding_id,
            )
            continue
        if path == existing_path:
            raise WorkspaceRegistryServiceError(
                f"{binding.locator} is already bound to this workspace."
            )
        if existing_path in path.parents:
            raise WorkspaceRegistryServiceError(
                f"{path} is inside the already-bound SSH root {binding.locator}."
            )
        if path in existing_path.parents:
            raise WorkspaceRegistryServiceError(
                f"The already-bound SSH root {binding.locator} is inside "
                f"{path}; remove it first."
            )


def validate_folder_binding_path(
    path: str | Path,
    existing_locators: Sequence[str] = (),
) -> Path:
    """Resolve and vet a candidate folder-binding path (spec 2026-08-17 §4.2).

    Pure with respect to the registry: consults only the filesystem and the
    sensitive-path denylist, so creation UIs can vet folders before any
    workspace exists. Raises WorkspaceRegistryServiceError with the same
    user-facing messages ``add_folder_binding`` raised before extraction.

    Args:
        path: Candidate folder path (str or Path; supports ~ expansion).
        existing_locators: Already-bound folder paths to check against for
            duplicates and nesting conflicts. Defaults to empty sequence.

    Returns:
        The resolved, canonical folder path as a Path object.

    Raises:
        WorkspaceRegistryServiceError: If the path does not exist, is not a
            directory, is the filesystem root, is the home directory, overlaps
            a sensitive path, or duplicates/nests any existing binding.
    """
    resolved = _validate_folder_path_rules(path)
    _validate_folder_overlap(resolved, existing_locators)
    return resolved


_MAX_BINDING_EXCLUSIONS = 200

#: Serializes the exclusion read-modify-write cycle (Finding C, PR #2767):
#: ``add_binding_exclusion``/``remove_binding_exclusion`` read the binding,
#: mutate the entry list, and save; without this lock two concurrent edits
#: each write back the stale list they read and the last write silently
#: drops the other's entry.
_BINDING_EXCLUSION_EDIT_LOCK = threading.Lock()


def binding_exclusion_entries(binding: Any) -> tuple[BindingExclusion, ...]:
    """Read a binding's exclusions defensively (unknown shapes dropped).

    Malformed persisted metadata must never crash enforcement or the
    Settings pane, so entries whose shape does not match ``BindingExclusion``
    are silently dropped from the result -- a deliberately fail-open read
    (``metadata_json`` is loosely typed across this codebase; a strict
    Pydantic rewrite was considered and declined). Dropped entries are
    counted and logged at WARNING so an exclusion that silently stopped
    protecting is visible in diagnostics; the message never embeds the
    malformed payload or any path.

    Also accepts snapshot-shaped inputs (anything without ``metadata``):
    they read as no entries.

    Args:
        binding: A ``WorkspaceRuntimeBinding``-like object whose
            ``metadata`` mapping may carry an ``"exclusions"`` list.

    Returns:
        Valid ``BindingExclusion`` entries in stored order; empty when the
        binding carries no exclusions, the metadata is malformed, or the
        input has no metadata at all.
    """
    raw = (getattr(binding, "metadata", None) or {}).get("exclusions")
    if not isinstance(raw, list):
        if raw:
            logger.warning(
                "Workspace binding exclusions metadata is malformed; "
                "treating it as empty"
            )
        return ()
    entries: list[BindingExclusion] = []
    dropped = 0
    for item in raw:
        if not isinstance(item, dict):
            dropped += 1
            continue
        path = item.get("path")
        kind = item.get("kind", "directory")
        added_at = item.get("added_at", "")
        if (
            isinstance(path, str)
            and path
            and kind in {"file", "directory"}
            and isinstance(added_at, str)
        ):
            entries.append(BindingExclusion(path=path, kind=kind, added_at=added_at))
        else:
            dropped += 1
    if dropped:
        logger.warning(
            "Workspace binding exclusions: {} malformed entr{} dropped; "
            "treated as absent",
            dropped,
            "y" if dropped == 1 else "ies",
        )
    return tuple(entries)


def _validated_exclusion_relative(binding: Any, path: str) -> PurePosixPath:
    """Vet one binding-relative exclusion path (spec §1).

    Rejects empty, home-relative, absolute, and parent-escaping text, then
    resolves against the binding root to catch symlink escapes; the root
    itself is not excludable (users remove the binding instead).

    This is registry-level RELATIVE-path validation, deliberately not
    ``path_validation.validate_path``: that helper is confinement-based and
    needs an already-resolvable root set, while an exclusion may target a
    path that does not exist yet (pre-excluding build output) and is only
    ever interpreted relative to the binding root recorded here.
    """
    raw = str(path).strip()
    candidate = PurePosixPath(raw)
    if (
        not raw
        or raw.startswith("~")
        or candidate.is_absolute()
        or ".." in candidate.parts
    ):
        raise WorkspaceRegistryServiceError(
            "Exclusion path must be relative to the binding root."
        )
    root = Path(str(binding.locator))
    try:
        resolved_root = root.resolve(strict=True)
        target = (root / candidate).resolve(strict=False)
    except (OSError, ValueError, RuntimeError) as exc:
        # ValueError: embedded NUL bytes; RuntimeError: symlink loops.
        # Both must surface as the service's own error contract, not crash
        # the Settings handler with an unexpected exception type.
        raise WorkspaceRegistryServiceError("Binding root is not resolvable.") from exc
    if target != resolved_root and resolved_root not in target.parents:
        raise WorkspaceRegistryServiceError("Exclusion path escapes the binding root.")
    if target == resolved_root:
        raise WorkspaceRegistryServiceError(
            "Exclude specific paths; remove the binding to exclude the whole root."
        )
    return candidate


def _validated_remote_exclusion_relative(binding: Any, path: str) -> PurePosixPath:
    """Vet one SSH-binding exclusion path LEXICALLY (Task 17, Phase 3c).

    The remote host owns the filesystem, so the laptop resolve/stat in
    :func:`_validated_exclusion_relative` is structurally impossible:
    validation reduces to what is decidable from the stored locator —
    the same relative-text rules (empty/home-relative/absolute/parent-
    escaping refused) plus a lexical root check against the locator's
    path component (``.`` names the root; users remove the binding
    instead).

    Documented choice: NO ping-style validation call at edit time (a
    probe was considered and declined — add-binding's advisory probe
    keeps setup offline-safe, and exclusions must match that posture).
    Real validation is worker-side at apply time: the exclusion rides
    every request as a serialized relative string and the worker's
    matcher refuses reads/writes/enumeration under it.
    """
    raw = str(path).strip()
    candidate = PurePosixPath(raw)
    if (
        not raw
        or raw.startswith("~")
        or candidate.is_absolute()
        or ".." in candidate.parts
    ):
        raise WorkspaceRegistryServiceError(
            "Exclusion path must be relative to the binding root."
        )
    try:
        from tldw_chatbook.Tools.remote_binding_locator import (
            RemoteLocatorError,
            parse_remote_locator,
        )

        root = parse_remote_locator(str(binding.locator)).path
    except (RemoteLocatorError, ValueError, TypeError) as exc:
        raise WorkspaceRegistryServiceError("Binding root is not resolvable.") from exc
    if candidate == PurePosixPath(".") or root == root / candidate:
        raise WorkspaceRegistryServiceError(
            "Exclude specific paths; remove the binding to exclude the whole root."
        )
    return candidate


class LocalWorkspaceRegistryService(_WorkspaceOutputMembershipAccess):
    """SQLite-backed local workspace registry."""

    def __init__(
        self,
        db: WorkspaceDB,
        *,
        id_factory: Callable[[], str] | None = None,
        now_factory: Callable[[], str] | None = None,
        receipt_token_factory: Callable[[], str] | None = None,
        active_workspace_changed: Callable[[str | None], None] | None = None,
        agent_provisioner: Callable[
            [WorkspaceRecord], WorkspaceAssistantDefaults | None
        ]
        | None = None,
    ) -> None:
        self.db = db
        self._id_factory = id_factory or (lambda: f"workspace-link-{uuid4().hex}")
        self._now_factory = now_factory or registry_now_iso
        self._mutation_generation = 0
        self._active_workspace_changed = active_workspace_changed
        self._project_index_listeners: set[Callable[[str], None]] = set()
        self._change_review_binding_owner: _ChangeReviewBindingOwner | None = None
        self._receipt_token_factory = receipt_token_factory or (
            lambda: token_urlsafe(32)
        )
        self._agent_provisioner = agent_provisioner
        self._tool_profile_guard: WorkspaceToolProfileGuard | None = None

    @property
    def mutation_generation(self) -> int:
        """Monotonic version for in-process registry display caches.

        Workspace record changes, active/default selection, runtime binding
        writes/repairs and membership links bump it (TASK-21118/22201).
        An unchanged Default ensure, scope writes and Change Review consent
        writes do not affect this display read set.

        Console keystrokes and run ticks use it to reuse workspace, binding
        and membership reads instead of repeating SQLite queries. All UI
        selection changes go through this app-owned service. A different
        process writing the registry is outside this in-memory cache contract.
        """
        return self._mutation_generation

    def _bump_mutation_generation(self) -> None:
        """Record one committed workspace-record mutation."""
        self._mutation_generation += 1

    def attach_change_review_consent_service(
        self,
        service: _ChangeReviewBindingOwner,
    ) -> None:
        """Attach the app-owned Change Review binding lifecycle observer."""
        self._change_review_binding_owner = service

    def attach_tool_profile_guard(
        self, guard: WorkspaceToolProfileGuard | None
    ) -> None:
        """Attach the app-owned Tool Profile lifecycle guard."""
        self._tool_profile_guard = guard

    @property
    def tool_profile_guard(self) -> WorkspaceToolProfileGuard | None:
        """Return the currently attached app-owned lifecycle boundary."""
        return self._tool_profile_guard

    def _tool_profile_mutation_scope(
        self,
        *,
        action: str,
        workspace_id: str,
        current_defaults: WorkspaceAssistantDefaults | None,
        intended_defaults: WorkspaceAssistantDefaults | None,
        confirmation_token: str | None,
    ) -> ContextManager[None]:
        guard = self._tool_profile_guard
        if guard is None:
            return nullcontext()
        return guard.mutation_scope(
            action=action,
            workspace_id=workspace_id,
            current_defaults=current_defaults,
            intended_defaults=intended_defaults,
            confirmation_token=confirmation_token,
        )

    def set_agent_provisioner(
        self,
        hook: Callable[[WorkspaceRecord], WorkspaceAssistantDefaults | None] | None,
    ) -> None:
        """Attach (or detach) the create-time agent provisioner hook.

        ``app.py`` wires the registry before persona services exist, so the
        hook -- normally passed to the constructor -- has to be attachable
        after construction too. Creates after the attach point are
        provisioned; creations before are left untouched (the startup
        backfill covers them).

        Args:
            hook: Callable invoked by ``create_workspace`` for each freshly
                created workspace, or ``None`` to detach.
        """
        self._agent_provisioner = hook

    def create_workspace(
        self,
        *,
        workspace_id: str,
        name: str,
        description: str = "",
        authority: WorkspaceAuthority | str = WorkspaceAuthority.LOCAL_ONLY,
        sync_status: WorkspaceSyncStatus | str = WorkspaceSyncStatus.NOT_CONFIGURED,
        assistant_defaults: WorkspaceAssistantDefaults
        | None
        | object = _OMITTED_ASSISTANT_DEFAULTS,
        confirm_read_write: bool = False,
        tool_profile_confirmation_token: str | None = None,
    ) -> WorkspaceRecord:
        """Create a workspace; omitted defaults allow provisioning, explicit None opts out."""

        explicit_none = assistant_defaults is None
        if assistant_defaults is _OMITTED_ASSISTANT_DEFAULTS:
            assistant_defaults = None
        if assistant_defaults is not None and not isinstance(
            assistant_defaults, WorkspaceAssistantDefaults
        ):
            raise WorkspaceRegistryServiceError("Invalid assistant defaults.")

        if (
            assistant_defaults is not None
            and assistant_defaults.persona_memory_mode == "read_write"
            and not confirm_read_write
        ):
            raise WorkspaceRegistryServiceError(
                "read_write persona memory requires explicit confirmation "
                "(pass confirm_read_write=True)."
            )
        now = self._now_factory()
        record = WorkspaceRecord(
            workspace_id=workspace_id,
            name=name,
            description=description,
            authority=authority,
            sync_status=sync_status,
            assistant_defaults=assistant_defaults,
            assistant_defaults_explicit_none=explicit_none,
            created_at=now,
            updated_at=now,
        )
        if self._tool_profile_guard is not None:
            # Report an existing collision before consuming a profile confirmation.
            self._reject_duplicate_name(record.name)
        try:
            with self._tool_profile_mutation_scope(
                action="create",
                workspace_id=record.workspace_id,
                current_defaults=None,
                intended_defaults=record.assistant_defaults,
                confirmation_token=tool_profile_confirmation_token,
            ):
                with self.db.transaction(immediate=True) as conn:
                    self._reject_duplicate_name(record.name)
                    conn.execute(
                        """
                        INSERT INTO workspace_records (
                            workspace_id,
                            name,
                            description,
                            authority,
                            sync_status,
                            active,
                            archived,
                            assistant_defaults,
                            assistant_defaults_explicit_none,
                            created_at,
                            updated_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            record.workspace_id,
                            record.name,
                            record.description,
                            record.authority.value,
                            record.sync_status.value,
                            int(record.active),
                            int(record.archived),
                            _assistant_defaults_to_json(record.assistant_defaults),
                            int(record.assistant_defaults_explicit_none),
                            record.created_at,
                            record.updated_at,
                        ),
                    )
        except sqlite3.IntegrityError as exc:
            if "idx_workspace_records_name_ci" in str(exc):
                raise WorkspaceRegistryServiceError(
                    f"A workspace named {record.name} already exists."
                ) from exc
            raise DuplicateWorkspace(record.workspace_id) from exc
        except sqlite3.Error as exc:
            raise WorkspaceRegistryServiceError(_STORAGE_FAILURE_MESSAGE) from exc
        self._bump_mutation_generation()
        created = self.get_workspace(record.workspace_id)
        if created is None:
            raise WorkspaceRegistryServiceError("Workspace creation failed.")
        return self._provision_created_workspace_agent(created)

    def _provision_created_workspace_agent(
        self, created: WorkspaceRecord
    ) -> WorkspaceRecord:
        """Run the agent provisioner hook for a freshly created workspace.

        Convenience auto-create only: invoked after the INSERT has committed
        and the row was re-read, so a provisioning failure can never roll
        back workspace creation. Any failure -- the hook raising, returning
        ``None``, or the defaults UPDATE failing -- just leaves
        ``assistant_defaults`` NULL with a warning (task-8).
        """
        hook = self._agent_provisioner
        if (
            hook is None
            or created.assistant_defaults is not None
            or created.assistant_defaults_explicit_none
        ):
            return created
        if created.workspace_id == DEFAULT_WORKSPACE_ID:
            # The built-in Default workspace never carries an agent (the
            # backfill skips it too); ``ensure_default_workspace`` reaches
            # this path whenever its row is missing.
            return created
        try:
            defaults = hook(created)
        except Exception as exc:
            # TASK-39060: constant message; the forwarder appends the class.
            logger.bind(exception_type=type(exc).__name__).warning(
                "Workspace agent provisioning hook failed"
            )
            return created
        if defaults is None:
            logger.warning("Workspace agent provisioning returned no defaults")
            return created
        try:
            return self.set_assistant_defaults(
                created.workspace_id, defaults, confirm_read_write=True
            )
        except Exception as exc:
            logger.bind(exception_type=type(exc).__name__).warning(
                "Workspace agent defaults could not be persisted"
            )
            return created

    def list_workspaces(
        self, *, include_archived: bool = False
    ) -> tuple[WorkspaceRecord, ...]:
        """List local workspaces in stable creation order."""

        if include_archived:
            query = """
                SELECT *
                FROM workspace_records
                ORDER BY created_at ASC, workspace_id ASC
                """
            params: tuple[object, ...] = ()
        else:
            query = """
                SELECT *
                FROM workspace_records
                WHERE archived = ?
                ORDER BY created_at ASC, workspace_id ASC
                """
            params = (0,)
        try:
            with operation_owned_connection(self.db), self.db.connection() as conn:
                rows = conn.execute(query, params).fetchall()
        except sqlite3.Error as exc:
            raise WorkspaceRegistryServiceError(_STORAGE_FAILURE_MESSAGE) from exc
        return tuple(_workspace_from_row(row) for row in rows)

    def get_workspace(self, workspace_id: str) -> WorkspaceRecord | None:
        """Return one workspace record if it exists."""

        safe_workspace_id = _normalize_required_text(workspace_id, "workspace_id")
        try:
            with operation_owned_connection(self.db), self.db.connection() as conn:
                row = conn.execute(
                    """
                    SELECT *
                    FROM workspace_records
                    WHERE workspace_id = ?
                    """,
                    (safe_workspace_id,),
                ).fetchone()
        except sqlite3.Error as exc:
            raise WorkspaceRegistryServiceError(_STORAGE_FAILURE_MESSAGE) from exc
        return _workspace_from_row(row) if row is not None else None

    def rename_workspace(self, workspace_id: str, name: str) -> WorkspaceRecord:
        """Rename an active named workspace while retaining its description."""
        return self.update_workspace_metadata(workspace_id, name=str(name or ""))

    def update_workspace_metadata(
        self,
        workspace_id: str,
        *,
        name: str | None = None,
        description: str | None = None,
        expected: WorkspaceRecord | None = None,
    ) -> WorkspaceRecord:
        """Save edited fields with an optional witness from the workspace details form."""
        from .registry_lifecycle import update_workspace_metadata

        return update_workspace_metadata(
            self,
            workspace_id,
            name=name,
            description=description,
            expected=expected,
        )

    def archive_workspace(
        self, workspace_id: str, *, expected_archive_revision: int | None = None
    ) -> WorkspaceRecord:
        """Archive a workspace with an atomic lifecycle revision check.

        Args:
            workspace_id: Workspace to archive.
            expected_archive_revision: Captured revision, or current state when omitted.

        Returns:
            The archived record. Conversations and memberships retain their identity.

        Raises:
            WorkspaceArchiveConflict: Captured lifecycle state no longer matches.
            WorkspaceNotFound: Unknown or already-archived workspace without a snapshot.
            WorkspaceRegistryServiceError: Default workspace or storage failure.
        """
        from .registry_lifecycle import archive_in_transaction

        safe_workspace_id = _normalize_required_text(workspace_id, "workspace_id")
        if safe_workspace_id == DEFAULT_WORKSPACE_ID:
            raise WorkspaceRegistryServiceError(
                "The Default workspace cannot be archived."
            )
        now = self._now_factory()
        try:
            with self.db.transaction(immediate=True) as conn:
                record = self._archive_lifecycle_record(
                    conn,
                    safe_workspace_id,
                    archived=False,
                    expected_archive_revision=expected_archive_revision,
                )
                index_bindings = archive_in_transaction(conn, record, now)
                archived = self.get_workspace(safe_workspace_id)
        except sqlite3.Error as exc:
            raise WorkspaceRegistryServiceError(_STORAGE_FAILURE_MESSAGE) from exc
        self._workspace_change_committed(index_bindings, record.active)
        if archived is None:
            raise WorkspaceRegistryServiceError("Workspace archive failed.")
        return archived

    def _workspace_change_committed(
        self, bindings: tuple[str, ...], activated_default: bool
    ) -> None:
        """Invalidate registry views and notify observers after the owning commit."""
        self._bump_mutation_generation()
        for binding_id in bindings:
            self._notify_project_index_change(binding_id)
        if activated_default:
            self._notify_active_workspace_change(DEFAULT_WORKSPACE_ID)

    def unarchive_workspace(
        self,
        workspace_id: str,
        *,
        name: str | None = None,
        expected_archive_revision: int | None = None,
        expected_name: str | None = None,
    ) -> WorkspaceRecord:
        """Restore the captured archive episode without activating the workspace.

        Args:
            workspace_id: Archived workspace to restore.
            name: Optional replacement display name.
            expected_archive_revision: Captured revision, or current state when omitted.
            expected_name: Captured display name, or current name when omitted.

        Returns:
            The restored workspace record.

        Raises:
            WorkspaceArchiveConflict: Captured lifecycle state or name changed.
            WorkspaceNotFound: Unknown or active workspace without a snapshot.
            WorkspaceRegistryServiceError: Invalid/duplicate name or storage failure.
        """
        from .registry_lifecycle import restore_in_transaction

        safe_workspace_id = _normalize_required_text(workspace_id, "workspace_id")
        now = self._now_factory()
        try:
            with self.db.transaction(immediate=True) as conn:
                record = self._archive_lifecycle_record(
                    conn,
                    safe_workspace_id,
                    archived=True,
                    expected_archive_revision=expected_archive_revision,
                    expected_name=expected_name,
                )
                try:
                    safe_name = validate_workspace_name(
                        record.name if name is None else name
                    )
                except ValueError as exc:
                    raise WorkspaceRegistryServiceError(str(exc)) from exc
                self._reject_duplicate_name(
                    safe_name, exclude_workspace_id=safe_workspace_id
                )
                restore_in_transaction(conn, record, safe_name, now)
                restored = self.get_workspace(safe_workspace_id)
        except sqlite3.IntegrityError as exc:
            raise WorkspaceRegistryServiceError(
                f"A workspace named {safe_name} already exists. Choose Restore as with another name."
            ) from exc
        except sqlite3.Error as exc:
            raise WorkspaceRegistryServiceError(_STORAGE_FAILURE_MESSAGE) from exc
        self._bump_mutation_generation()
        if restored is None:
            raise WorkspaceRegistryServiceError("Workspace unarchive failed.")
        return restored

    @staticmethod
    def _archive_lifecycle_record(
        conn: sqlite3.Connection,
        workspace_id: str,
        *,
        archived: bool,
        expected_archive_revision: int | None,
        expected_name: str | None = None,
    ) -> WorkspaceRecord:
        """Capture and validate lifecycle state inside the reserved write transaction."""
        row = conn.execute(
            "SELECT * FROM workspace_records WHERE workspace_id = ?", (workspace_id,)
        ).fetchone()
        record = _workspace_from_row(row) if row is not None else None
        captured = expected_archive_revision is not None or expected_name is not None
        if record is None or record.archived != archived:
            if captured:
                raise WorkspaceArchiveConflict(workspace_id)
            raise WorkspaceNotFound(workspace_id)
        if (
            expected_archive_revision is not None
            and (
                type(expected_archive_revision) is not int
                or record.archive_revision != expected_archive_revision
            )
        ) or (expected_name is not None and record.name != expected_name):
            raise WorkspaceArchiveConflict(workspace_id)
        return record

    def set_assistant_defaults(
        self,
        workspace_id: str,
        defaults: WorkspaceAssistantDefaults,
        *,
        confirm_read_write: bool = False,
        tool_profile_confirmation_token: str | None = None,
        expected_record: WorkspaceRecord | None = None,
    ) -> WorkspaceRecord:
        """Persist a workspace's reference-backed default assistant.

        ``read_write`` persona memory can silently widen what an agent may
        remember across sessions, so it is refused unless the caller passes
        ``confirm_read_write=True`` (server-contract confirmation gate).

        Args:
            workspace_id: Workspace to update.
            defaults: The default-assistant record to store.
            confirm_read_write: Explicit confirmation required when
                ``defaults.persona_memory_mode`` is ``read_write``.
            expected_record: Optional captured identity/defaults checked inside
                the write transaction; stale choices never replace newer defaults.

        Returns:
            The updated workspace record.

        Raises:
            WorkspaceNotFound: Unknown workspace.
            WorkspaceRegistryServiceError: Unconfirmed ``read_write`` memory
                mode or storage failure.
        """
        safe_workspace_id = _normalize_required_text(workspace_id, "workspace_id")
        if defaults.persona_memory_mode == "read_write" and not confirm_read_write:
            raise WorkspaceRegistryServiceError(
                "read_write persona memory requires explicit confirmation "
                "(pass confirm_read_write=True)."
            )
        current = self.get_workspace(safe_workspace_id)
        if current is None:
            raise WorkspaceNotFound(safe_workspace_id)
        action = "set" if current.assistant_defaults is None else "replace"
        payload = _assistant_defaults_to_json(defaults)
        now = self._now_factory()
        try:
            with self._tool_profile_mutation_scope(
                action=action,
                workspace_id=safe_workspace_id,
                current_defaults=current.assistant_defaults,
                intended_defaults=defaults,
                confirmation_token=tool_profile_confirmation_token,
            ):
                with self.db.transaction(immediate=True) as conn:
                    self._check_assistant_defaults_record(
                        conn, safe_workspace_id, expected_record
                    )
                    conn.execute(
                        """
                        UPDATE workspace_records
                        SET assistant_defaults = ?, assistant_defaults_explicit_none = 0,
                            updated_at = ?
                        WHERE workspace_id = ?
                        """,
                        (payload, now, safe_workspace_id),
                    )
        except sqlite3.Error as exc:
            raise WorkspaceRegistryServiceError(_STORAGE_FAILURE_MESSAGE) from exc
        updated = self.get_workspace(safe_workspace_id)
        if updated is None:
            raise WorkspaceRegistryServiceError("Assistant defaults update failed.")
        return updated

    def clear_assistant_defaults(
        self, workspace_id: str, *, expected_record: WorkspaceRecord | None = None
    ) -> WorkspaceRecord:
        """Remove a workspace's default assistant (falls back to none).

        Args:
            workspace_id: Workspace to update.
            expected_record: Optional captured identity/defaults checked inside
                the write transaction.

        Returns:
            The updated workspace record.

        Raises:
            WorkspaceNotFound: Unknown workspace.
            WorkspaceRegistryServiceError: Storage failure.
        """
        safe_workspace_id = _normalize_required_text(workspace_id, "workspace_id")
        current = self.get_workspace(safe_workspace_id)
        if current is None:
            raise WorkspaceNotFound(safe_workspace_id)
        now = self._now_factory()
        try:
            with self._tool_profile_mutation_scope(
                action="clear",
                workspace_id=safe_workspace_id,
                current_defaults=current.assistant_defaults,
                intended_defaults=None,
                confirmation_token=None,
            ):
                with self.db.transaction(immediate=True) as conn:
                    self._check_assistant_defaults_record(
                        conn, safe_workspace_id, expected_record
                    )
                    conn.execute(
                        """
                        UPDATE workspace_records
                        SET assistant_defaults = NULL, assistant_defaults_explicit_none = 1,
                            updated_at = ?
                        WHERE workspace_id = ?
                        """,
                        (now, safe_workspace_id),
                    )
        except sqlite3.Error as exc:
            raise WorkspaceRegistryServiceError(_STORAGE_FAILURE_MESSAGE) from exc
        updated = self.get_workspace(safe_workspace_id)
        if updated is None:
            raise WorkspaceRegistryServiceError("Assistant defaults clear failed.")
        return updated

    @staticmethod
    def _check_assistant_defaults_record(
        conn: sqlite3.Connection,
        workspace_id: str,
        expected: WorkspaceRecord | None,
    ) -> None:
        if expected is None:
            return
        row = conn.execute(
            "SELECT * FROM workspace_records WHERE workspace_id = ?", (workspace_id,)
        ).fetchone()
        current = _workspace_from_row(row) if row is not None else None
        fields = (
            "workspace_id",
            "created_at",
            "authority",
            "archived",
            "assistant_defaults",
            "assistant_defaults_explicit_none",
        )
        if current is None or any(
            getattr(current, field) != getattr(expected, field) for field in fields
        ):
            raise WorkspaceRegistryServiceError(
                "Workspace default changed. Reopen to review it."
            )

    def _reject_duplicate_name(
        self, name: str, *, exclude_workspace_id: str | None = None
    ) -> None:
        """Raise when a non-archived workspace already uses ``name``.

        Case-insensitive; archived workspaces do not block reuse (spec §2).
        """
        from .registry_lifecycle import conflicting_name_owner

        try:
            with self.db.connection() as conn:
                if conflicting_name_owner(conn, name, exclude_workspace_id) is not None:
                    raise WorkspaceRegistryServiceError(
                        f"A workspace named {name} already exists."
                    )
        except sqlite3.Error as exc:
            raise WorkspaceRegistryServiceError(_STORAGE_FAILURE_MESSAGE) from exc

    def set_active_workspace(self, workspace_id: str) -> WorkspaceRecord:
        """Set exactly one active workspace.

        Activating the built-in Default workspace also strips any stale
        runtime bindings from it (TASK-21118): this switch seam took over
        that repair from the per-keystroke context read, which used to run
        it via ``ensure_default_workspace`` up to ~1.25x per key.
        """

        safe_workspace_id = _normalize_required_text(workspace_id, "workspace_id")
        now = self._now_factory()
        try:
            with self.db.transaction(immediate=True) as conn:
                target = conn.execute(
                    "SELECT archived, active FROM workspace_records WHERE workspace_id = ?",
                    (safe_workspace_id,),
                ).fetchone()
                if target is None or target["archived"]:
                    raise WorkspaceNotFound(safe_workspace_id)
                conn.execute("UPDATE workspace_records SET active = 0")
                conn.execute(
                    """
                    UPDATE workspace_records
                    SET active = 1,
                        updated_at = ?
                    WHERE workspace_id = ?
                    """,
                    (now, safe_workspace_id),
                )
        except sqlite3.Error as exc:
            raise WorkspaceRegistryServiceError(_STORAGE_FAILURE_MESSAGE) from exc
        self._bump_mutation_generation()
        if safe_workspace_id == DEFAULT_WORKSPACE_ID:
            self._delete_default_runtime_bindings()
        active = self.get_active_workspace()
        if active is None:
            raise WorkspaceRegistryServiceError("Active workspace update failed.")
        if not target["active"]:
            self._notify_active_workspace_change(active.workspace_id)
        return active

    def clear_active_workspace(self) -> None:
        """Deselect every workspace, leaving no active record.

        task-15120 (owner ruling): the workspace context follows the
        conversation being viewed, and a GLOBAL conversation's context is the
        global scope -- which this registry represents as "no active
        workspace" (`get_active_workspace()` -> None), the same state a fresh
        registry starts in. Capability gates that require an explicit active
        workspace read exactly that, so a global conversation carries global
        capabilities rather than borrowing the previous workspace's.

        Raises:
            WorkspaceRegistryServiceError: If workspace storage cannot be
                updated.
        """
        try:
            with self.db.transaction() as conn:
                cleared = conn.execute("UPDATE workspace_records SET active = 0 WHERE active = 1").rowcount
        except sqlite3.Error as exc:
            raise WorkspaceRegistryServiceError(_STORAGE_FAILURE_MESSAGE) from exc
        self._bump_mutation_generation()
        if cleared:
            self._notify_active_workspace_change(None)

    def _notify_active_workspace_change(self, workspace_id: str | None) -> None:
        """Notify the app after the active selection has committed."""
        if self._active_workspace_changed is not None:
            try:
                self._active_workspace_changed(workspace_id)
            except Exception:
                logger.warning(
                    "Active workspace observer unavailable (workspace_observer_failed)."
                )

    def get_active_workspace(self) -> WorkspaceRecord | None:
        """Return the active workspace if one is selected."""

        try:
            with self.db.connection() as conn:
                row = conn.execute(
                    """
                    SELECT *
                    FROM workspace_records
                    WHERE active = 1
                        AND archived = 0
                    ORDER BY updated_at DESC, workspace_id ASC
                    LIMIT 1
                    """
                ).fetchone()
        except sqlite3.Error as exc:
            raise WorkspaceRegistryServiceError(_STORAGE_FAILURE_MESSAGE) from exc
        return _workspace_from_row(row) if row is not None else None

    def ensure_default_workspace(self) -> WorkspaceRecord:
        """Ensure there is an active safe workspace for normal Console chat.

        The built-in Default workspace gives users a concrete active workspace
        without granting filesystem/runtime capabilities. Users can still browse
        and chat normally, but tool/file access requires an explicit workspace.

        Returns:
            Existing active workspace, or the restored/created built-in Default
            workspace when no active workspace exists.

        Raises:
            WorkspaceRegistryServiceError: If workspace storage cannot be read
                or updated.
        """

        active_workspace = self.get_active_workspace()
        if active_workspace is not None:
            if active_workspace.workspace_id == DEFAULT_WORKSPACE_ID:
                self._delete_default_runtime_bindings()
            return active_workspace

        default_workspace = self.get_workspace(DEFAULT_WORKSPACE_ID)
        if default_workspace is None:
            self.create_workspace(
                workspace_id=DEFAULT_WORKSPACE_ID,
                name=DEFAULT_WORKSPACE_NAME,
                description=DEFAULT_WORKSPACE_DESCRIPTION,
                authority=WorkspaceAuthority.LOCAL_ONLY,
                sync_status=WorkspaceSyncStatus.NOT_CONFIGURED,
            )
        elif default_workspace.archived:
            self._restore_default_workspace()

        # `set_active_workspace(DEFAULT_WORKSPACE_ID)` performs the stale-
        # runtime-binding repair itself (TASK-21118), so no separate
        # `_delete_default_runtime_bindings()` call is needed here.
        return self.set_active_workspace(DEFAULT_WORKSPACE_ID)

    def link_membership(
        self,
        workspace_id: str,
        *,
        item_type: str,
        item_id: str,
        role: str = "source",
        transfer_policy: WorkspaceTransferPolicy
        | str = WorkspaceTransferPolicy.REFERENCE,
        title: str = "",
    ) -> WorkspaceMembership:
        """Link a visible item to a workspace without hiding other memberships."""

        safe_workspace_id = _normalize_required_text(workspace_id, "workspace_id")
        if self.get_workspace(safe_workspace_id) is None:
            raise WorkspaceNotFound(safe_workspace_id)
        membership = WorkspaceMembership(
            membership_id=self._id_factory(),
            workspace_id=safe_workspace_id,
            item_type=item_type,
            item_id=item_id,
            role=role,
            transfer_policy=transfer_policy,
            title=title,
            created_at=self._now_factory(),
        )
        try:
            with self.db.transaction() as conn:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO workspace_memberships (
                        membership_id,
                        workspace_id,
                        item_type,
                        item_id,
                        role,
                        transfer_policy,
                        title,
                        created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        membership.membership_id,
                        membership.workspace_id,
                        membership.item_type,
                        membership.item_id,
                        membership.role,
                        membership.transfer_policy.value,
                        membership.title,
                        membership.created_at,
                    ),
                )
        except sqlite3.Error as exc:
            raise WorkspaceRegistryServiceError(_STORAGE_FAILURE_MESSAGE) from exc
        # Membership rows feed the Console context build's display reads,
        # so generation-keyed caches (TASK-22201) must revalidate. INSERT OR
        # IGNORE may have been a no-op; the occasional spurious bump merely
        # costs one re-read.
        self._bump_mutation_generation()
        try:
            with self.db.connection() as conn:
                row = conn.execute(
                    """
                    SELECT *
                    FROM workspace_memberships
                    WHERE workspace_id = ?
                        AND item_type = ?
                        AND item_id = ?
                        AND role = ?
                    """,
                    (
                        membership.workspace_id,
                        membership.item_type,
                        membership.item_id,
                        membership.role,
                    ),
                ).fetchone()
        except sqlite3.Error as exc:
            raise WorkspaceRegistryServiceError(_STORAGE_FAILURE_MESSAGE) from exc
        if row is not None:
            return _membership_from_row(row)
        raise WorkspaceRegistryServiceError("Workspace membership link failed.")

    def unlink_membership(
        self,
        workspace_id: str,
        *,
        item_type: str,
        item_id: str,
        role: str = "source",
    ) -> bool:
        """Remove one association without deleting the item."""

        safe_workspace_id = _normalize_required_text(workspace_id, "workspace_id")
        safe_item_type = _normalize_required_text(item_type, "item_type")
        safe_item_id = _normalize_required_text(item_id, "item_id")
        safe_role = _normalize_required_text(role, "role")
        try:
            with self.db.transaction() as conn:
                cursor = conn.execute(
                    """
                    DELETE FROM workspace_memberships
                    WHERE workspace_id = ?
                        AND item_type = ?
                        AND item_id = ?
                        AND role = ?
                    """,
                    (safe_workspace_id, safe_item_type, safe_item_id, safe_role),
                )
                if cursor.rowcount == 0:
                    return False
                if safe_role == "source":
                    self._remove_unlinked_scope_item(
                        conn, safe_workspace_id, safe_item_type, safe_item_id
                    )
        except sqlite3.Error as exc:
            raise WorkspaceRegistryServiceError(_STORAGE_FAILURE_MESSAGE) from exc

        self._bump_mutation_generation()
        return True

    def _remove_unlinked_scope_item(
        self, conn: sqlite3.Connection, workspace_id: str, item_type: str, item_id: str
    ) -> None:
        """Narrow an explicit scope in the transaction that removed its membership."""
        row = conn.execute(
            """
            SELECT payload
            FROM workspace_rag_scopes
            WHERE workspace_id = ?
            """,
            (workspace_id,),
        ).fetchone()
        if row is None:
            return
        try:
            raw_scope = json.loads(row["payload"])
        except (TypeError, ValueError):
            return
        scope = parse_scope(raw_scope)
        if scope is None:
            return
        remaining = tuple(
            item
            for item in scope.items
            if not (item.source_type == item_type and item.source_id == item_id)
        )
        if remaining == scope.items:
            return
        if not remaining and not scope.empty_is_scoped:
            conn.execute(
                "DELETE FROM workspace_rag_scopes WHERE workspace_id = ?",
                (workspace_id,),
            )
            return
        updated_scope = RagScope(
            items=remaining,
            updated_at=self._now_factory(),
            empty_is_scoped=scope.empty_is_scoped,
        )
        conn.execute(
            """
            UPDATE workspace_rag_scopes
            SET payload = ?, updated_at = ?
            WHERE workspace_id = ?
            """,
            (
                json.dumps(serialize_scope(updated_scope)),
                updated_scope.updated_at,
                workspace_id,
            ),
        )

    def get_item_memberships(
        self,
        item_type: str,
        item_id: str,
    ) -> tuple[WorkspaceMembership, ...]:
        """Return all workspace memberships for one visible item."""

        safe_item_type = _normalize_required_text(item_type, "item_type")
        safe_item_id = _normalize_required_text(item_id, "item_id")
        try:
            with self.db.connection() as conn:
                rows = conn.execute(
                    """
                    SELECT *
                    FROM workspace_memberships
                    WHERE item_type = ?
                        AND item_id = ?
                    ORDER BY created_at ASC, workspace_id ASC, role ASC
                    """,
                    (safe_item_type, safe_item_id),
                ).fetchall()
        except sqlite3.Error as exc:
            raise WorkspaceRegistryServiceError(_STORAGE_FAILURE_MESSAGE) from exc
        return tuple(_membership_from_row(row) for row in rows)

    def get_memberships_for_items(
        self, items: Iterable[tuple[str, str]]
    ) -> dict[tuple[str, str], tuple[WorkspaceMembership, ...]]:
        """Read memberships for exact item pairs under one admitted connection.

        Args:
            items: Item type and ID pairs to normalize and look up.

        Returns:
            Memberships keyed by normalized pair, in the single-item ordering.
            Pairs with no memberships are omitted.

        Raises:
            ValueError: A pair contains an invalid item type or ID.
            WorkspaceRegistryServiceError: The registry could not be read.
        """
        keys = dict.fromkeys(
            (
                _normalize_required_text(item_type, "item_type"),
                _normalize_required_text(item_id, "item_id"),
            )
            for item_type, item_id in items
        )
        if not keys:
            return {}

        grouped: dict[tuple[str, str], list[WorkspaceMembership]] = {}
        try:
            with self.db.connection() as conn:
                for batch in batched(keys, _MEMBERSHIP_KEYS_PER_QUERY):
                    placeholders = ", ".join(["(?, ?)"] * len(batch))
                    params = tuple(value for pair in batch for value in pair)
                    rows = conn.execute(
                        f"""
                        SELECT *
                        FROM workspace_memberships
                        WHERE (item_type, item_id) IN (VALUES {placeholders})
                        ORDER BY created_at ASC, workspace_id ASC, role ASC
                        """,
                        params,
                    ).fetchall()
                    for row in rows:
                        membership = _membership_from_row(row)
                        key = (membership.item_type, membership.item_id)
                        grouped.setdefault(key, []).append(membership)
        except sqlite3.Error as exc:
            raise WorkspaceRegistryServiceError(_STORAGE_FAILURE_MESSAGE) from exc
        return {key: tuple(memberships) for key, memberships in grouped.items()}

    def list_workspace_memberships(
        self,
        workspace_id: str,
    ) -> tuple[WorkspaceMembership, ...]:
        """Return item memberships for a workspace."""

        safe_workspace_id = _normalize_required_text(workspace_id, "workspace_id")
        try:
            with self.db.connection() as conn:
                rows = conn.execute(
                    """
                    SELECT *
                    FROM workspace_memberships
                    WHERE workspace_id = ?
                    ORDER BY created_at ASC, item_type ASC, item_id ASC, role ASC
                    """,
                    (safe_workspace_id,),
                ).fetchall()
        except sqlite3.Error as exc:
            raise WorkspaceRegistryServiceError(_STORAGE_FAILURE_MESSAGE) from exc
        return tuple(_membership_from_row(row) for row in rows)

    def list_workspace_media_source_ids(self, workspace_id: str) -> tuple[str, ...]:
        """List the exact implicit Research selection without hydrating other associations."""
        workspace_id = _normalize_required_text(workspace_id, "workspace_id")
        try:
            with self.db.connection() as conn:
                rows = conn.execute(
                    """SELECT item_id FROM research_workspace_sources WHERE workspace_id = ?
                       ORDER BY position, created_at, item_id, membership_id""",
                    (workspace_id,),
                )
                return tuple(row["item_id"] for row in rows)
        except sqlite3.Error as exc:
            raise WorkspaceRegistryServiceError(_STORAGE_FAILURE_MESSAGE) from exc

    def list_workspace_source_memberships(
        self,
        workspace_id: str,
        *,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[tuple[WorkspaceMembership, ...], int]:
        """Return one bounded page of canonical Media source associations."""

        safe_workspace_id = _normalize_required_text(workspace_id, "workspace_id")
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("limit must be between 1 and 100")
        if type(offset) is not int or not 0 <= offset <= 10_000:
            raise ValueError("offset must be between 0 and 10000")
        try:
            with self.db.connection() as conn:
                total = int(
                    conn.execute(
                        """
                        SELECT COUNT(*)
                        FROM workspace_memberships
                        WHERE workspace_id = ?
                            AND item_type = 'media'
                            AND role = 'source'
                        """,
                        (safe_workspace_id,),
                    ).fetchone()[0]
                )
                rows = conn.execute(
                    """
                    SELECT * FROM research_workspace_sources WHERE workspace_id = ?
                    ORDER BY position, created_at, item_id, membership_id
                    LIMIT ? OFFSET ?
                    """,
                    (safe_workspace_id, limit, offset),
                ).fetchall()
        except sqlite3.Error as exc:
            raise WorkspaceRegistryServiceError(_STORAGE_FAILURE_MESSAGE) from exc
        return tuple(_membership_from_row(row) for row in rows), total

    def reorder_workspace_sources(
        self, workspace_id: str, ordered_ids: tuple[str, ...]
    ) -> None:
        """Persist the exact native membership order, fencing concurrent attachments."""
        workspace_id = _normalize_required_text(workspace_id, "workspace_id")
        if not isinstance(ordered_ids, tuple) or not 1 <= len(ordered_ids) <= 100:
            raise ValueError("Reorder requires a complete page of workspace sources")
        if any(not isinstance(value, str) or not value.strip() for value in ordered_ids):
            raise ValueError("Source identities must be nonempty strings")
        with self.db.transaction(immediate=True) as conn:
            current = {
                row[0]
                for row in conn.execute(
                    "SELECT membership_id FROM research_workspace_sources WHERE workspace_id=? LIMIT 101",
                    (workspace_id,),
                )
            }
            if len(current) != len(ordered_ids) or current != set(ordered_ids):
                raise ValueError("Workspace source membership changed before reorder")
            write_source_order(conn, workspace_id, ordered_ids)
        self._bump_mutation_generation()

    def iter_workspace_note_ids(self, workspace_id: str) -> Iterator[tuple[str, ...]]:
        """Stream ordered Quick Note membership IDs from one SQLite read cursor."""
        workspace_id = _normalize_required_text(workspace_id, "workspace_id")
        try:
            with (
                self.db.connection() as conn,
                closing(
                    conn.execute(
                        """SELECT item_id FROM workspace_memberships
                   WHERE workspace_id = ? AND item_type = 'note' AND role = 'note'
                   ORDER BY created_at DESC, item_id ASC, membership_id ASC""",
                        (workspace_id,),
                    )
                ) as cursor,
            ):
                while rows := cursor.fetchmany(100):
                    yield tuple(row["item_id"] for row in rows)
        except sqlite3.Error as exc:
            raise WorkspaceRegistryServiceError(_STORAGE_FAILURE_MESSAGE) from exc

    def list_workspace_note_memberships(
        self,
        workspace_id: str,
        *,
        limit: int = 100,
        offset: int = 0,
        role: str = "note",
    ) -> tuple[tuple[WorkspaceMembership, ...], int]:
        """Return one bounded page of canonical Notes associations."""

        safe_workspace_id = _normalize_required_text(workspace_id, "workspace_id")
        safe_role = _normalize_required_text(role, "role")
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("limit must be between 1 and 100")
        if type(offset) is not int or not 0 <= offset <= 10_000:
            raise ValueError("offset must be between 0 and 10000")
        try:
            with self.db.connection() as conn:
                total = int(
                    conn.execute(
                        """
                        SELECT COUNT(*)
                        FROM workspace_memberships
                        WHERE workspace_id = ?
                            AND item_type = 'note'
                            AND role = ?
                        """,
                        (safe_workspace_id, safe_role),
                    ).fetchone()[0]
                )
                rows = conn.execute(
                    """
                    SELECT *
                    FROM workspace_memberships
                    WHERE workspace_id = ?
                        AND item_type = 'note'
                        AND role = ?
                    ORDER BY created_at DESC, item_id ASC, membership_id ASC
                    LIMIT ? OFFSET ?
                    """,
                    (safe_workspace_id, safe_role, limit, offset),
                ).fetchall()
        except sqlite3.Error as exc:
            raise WorkspaceRegistryServiceError(_STORAGE_FAILURE_MESSAGE) from exc
        return tuple(_membership_from_row(row) for row in rows), total

    @staticmethod
    def _quick_note_identity(
        *,
        workspace_id: str,
        local_user_id: str,
        operation_token: str,
        kind: str,
        data_source: str = "local",
        server_profile_id: str = "",
        principal_id: str = "",
    ) -> tuple[str, str]:
        seed = _length_prefixed_identity(
            "chatbook-quick-note-v2",
            data_source,
            server_profile_id,
            principal_id,
            workspace_id,
            local_user_id,
            operation_token,
        )
        canonical_note_id = f"research-note-{uuid5(NAMESPACE_URL, seed).hex}"
        receipt_seed = _length_prefixed_identity(seed, kind)
        receipt_id = f"quick-note-receipt-{uuid5(NAMESPACE_URL, receipt_seed).hex}"
        return receipt_id, canonical_note_id

    def claim_quick_note_create(
        self,
        workspace_id: str,
        *,
        local_user_id: str,
        operation_token: str,
    ) -> ResearchQuickNoteReceipt:
        """Idempotently claim an owner-qualified Local note create intent."""

        safe_workspace_id = _normalize_required_text(workspace_id, "workspace_id")
        safe_user_id = _normalize_required_text(local_user_id, "local_user_id")
        safe_token = _normalize_required_text(operation_token, "operation_token")
        _validate_quick_note_operation_token(safe_token)
        if self.get_workspace(safe_workspace_id) is None:
            raise WorkspaceNotFound(safe_workspace_id)
        receipt_id, note_id = self._quick_note_identity(
            workspace_id=safe_workspace_id,
            local_user_id=safe_user_id,
            operation_token=safe_token,
            kind="create",
        )
        now = self._now_factory()
        owner_proof = _opaque_receipt_token(self._receipt_token_factory, "owner_proof")
        lease_token = _opaque_receipt_token(self._receipt_token_factory, "lease_token")
        lease_expires_at = _future_timestamp(now, _QUICK_NOTE_LEASE_SECONDS)
        abandon_after = _future_timestamp(now, _QUICK_NOTE_ABANDON_SECONDS)
        try:
            with self.db.transaction(immediate=True) as conn:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO research_quick_note_receipts (
                        receipt_id, data_source, server_profile_id, principal_id,
                        workspace_id, local_user_id,
                        operation_token, operation_kind, canonical_note_id,
                        owner_proof, lease_token, lease_expires_at, abandon_after,
                        expected_version, state, revision, failure_count,
                        next_retry_at, blocked_reason_code, created_at, updated_at
                    ) VALUES (?, 'local', '', '', ?, ?, ?, 'create', ?, ?, ?, ?, ?,
                              NULL, 'pending', 1, 0, ?, '', ?, ?)
                    """,
                    (
                        receipt_id,
                        safe_workspace_id,
                        safe_user_id,
                        safe_token,
                        note_id,
                        owner_proof,
                        lease_token,
                        lease_expires_at,
                        abandon_after,
                        now,
                        now,
                        now,
                    ),
                )
                row = conn.execute(
                    "SELECT * FROM research_quick_note_receipts WHERE receipt_id = ?",
                    (receipt_id,),
                ).fetchone()
                if (
                    row is not None
                    and row["state"] == "pending"
                    and _parse_utc_timestamp(str(row["lease_expires_at"]))
                    <= _parse_utc_timestamp(now)
                    and _parse_utc_timestamp(str(row["next_retry_at"]))
                    <= _parse_utc_timestamp(now)
                ):
                    updated_at = _monotonic_timestamp(str(row["updated_at"]), now)
                    renewed_until = _future_timestamp(
                        updated_at, _QUICK_NOTE_LEASE_SECONDS
                    )
                    conn.execute(
                        """
                        UPDATE research_quick_note_receipts
                        SET lease_token = ?, lease_expires_at = ?,
                            revision = revision + 1, updated_at = ?
                        WHERE receipt_id = ? AND local_user_id = ?
                          AND operation_token = ? AND operation_kind = 'create'
                          AND canonical_note_id = ? AND state = 'pending'
                          AND lease_token = ? AND revision = ?
                        """,
                        (
                            lease_token,
                            renewed_until,
                            updated_at,
                            receipt_id,
                            safe_user_id,
                            safe_token,
                            note_id,
                            str(row["lease_token"]),
                            int(row["revision"]),
                        ),
                    )
                    row = conn.execute(
                        "SELECT * FROM research_quick_note_receipts WHERE receipt_id = ?",
                        (receipt_id,),
                    ).fetchone()
        except sqlite3.Error as exc:
            raise WorkspaceRegistryServiceError(_STORAGE_FAILURE_MESSAGE) from exc
        if row is None:
            raise WorkspaceRegistryServiceError(_STORAGE_FAILURE_MESSAGE)
        receipt = _quick_note_receipt_from_row(row)
        if (
            receipt.workspace_id != safe_workspace_id
            or receipt.local_user_id != safe_user_id
            or receipt.operation_token != safe_token
            or receipt.canonical_note_id != note_id
            or receipt.operation_kind != "create"
        ):
            raise WorkspaceRegistryServiceError("Quick Note receipt identity mismatch.")
        return receipt

    def claim_quick_note_delete(
        self,
        workspace_id: str,
        *,
        local_user_id: str,
        canonical_note_id: str,
        expected_version: int,
    ) -> ResearchQuickNoteReceipt:
        """Durably record a delete before mutating its canonical Notes owner."""

        safe_workspace_id = _normalize_required_text(workspace_id, "workspace_id")
        safe_user_id = _normalize_required_text(local_user_id, "local_user_id")
        safe_note_id = _normalize_required_text(canonical_note_id, "canonical_note_id")
        if type(expected_version) is not int or expected_version < 1:
            raise ValueError("expected_version must be a positive integer")
        delete_seed = _length_prefixed_identity(
            "chatbook-quick-note-delete-v2",
            "local",
            "",
            "",
            safe_workspace_id,
            safe_user_id,
            safe_note_id,
            str(expected_version),
        )
        operation_token = (
            "research-note-delete-" + uuid5(NAMESPACE_URL, delete_seed).hex
        )
        receipt_id, _ = self._quick_note_identity(
            workspace_id=safe_workspace_id,
            local_user_id=safe_user_id,
            operation_token=operation_token,
            kind="delete",
        )
        now = self._now_factory()
        owner_proof = _opaque_receipt_token(self._receipt_token_factory, "owner_proof")
        lease_token = _opaque_receipt_token(self._receipt_token_factory, "lease_token")
        lease_expires_at = _future_timestamp(now, _QUICK_NOTE_LEASE_SECONDS)
        abandon_after = _future_timestamp(now, _QUICK_NOTE_ABANDON_SECONDS)
        try:
            with self.db.transaction(immediate=True) as conn:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO research_quick_note_receipts (
                        receipt_id, data_source, server_profile_id, principal_id,
                        workspace_id, local_user_id,
                        operation_token, operation_kind, canonical_note_id,
                        owner_proof, lease_token, lease_expires_at, abandon_after,
                        expected_version, state, revision, failure_count,
                        next_retry_at, blocked_reason_code, created_at, updated_at
                    ) VALUES (?, 'local', '', '', ?, ?, ?, 'delete', ?, ?, ?, ?, ?,
                              ?, 'pending', 1, 0, ?, '', ?, ?)
                    """,
                    (
                        receipt_id,
                        safe_workspace_id,
                        safe_user_id,
                        operation_token,
                        safe_note_id,
                        owner_proof,
                        lease_token,
                        lease_expires_at,
                        abandon_after,
                        expected_version,
                        now,
                        now,
                        now,
                    ),
                )
                row = conn.execute(
                    "SELECT * FROM research_quick_note_receipts WHERE receipt_id = ?",
                    (receipt_id,),
                ).fetchone()
                if (
                    row is not None
                    and row["state"] != "blocked"
                    and _parse_utc_timestamp(str(row["lease_expires_at"]))
                    <= _parse_utc_timestamp(now)
                    and _parse_utc_timestamp(str(row["next_retry_at"]))
                    <= _parse_utc_timestamp(now)
                ):
                    updated_at = _monotonic_timestamp(str(row["updated_at"]), now)
                    renewed_until = _future_timestamp(
                        updated_at, _QUICK_NOTE_LEASE_SECONDS
                    )
                    conn.execute(
                        """
                        UPDATE research_quick_note_receipts
                        SET lease_token = ?, lease_expires_at = ?,
                            revision = revision + 1, updated_at = ?
                        WHERE receipt_id = ? AND local_user_id = ?
                          AND workspace_id = ? AND operation_kind = 'delete'
                          AND canonical_note_id = ? AND expected_version = ?
                          AND lease_token = ? AND revision = ?
                        """,
                        (
                            lease_token,
                            renewed_until,
                            updated_at,
                            receipt_id,
                            safe_user_id,
                            safe_workspace_id,
                            safe_note_id,
                            expected_version,
                            str(row["lease_token"]),
                            int(row["revision"]),
                        ),
                    )
                    row = conn.execute(
                        "SELECT * FROM research_quick_note_receipts WHERE receipt_id = ?",
                        (receipt_id,),
                    ).fetchone()
        except sqlite3.Error as exc:
            raise WorkspaceRegistryServiceError(_STORAGE_FAILURE_MESSAGE) from exc
        if row is None:
            raise WorkspaceRegistryServiceError(_STORAGE_FAILURE_MESSAGE)
        receipt = _quick_note_receipt_from_row(row)
        if (
            receipt.workspace_id != safe_workspace_id
            or receipt.local_user_id != safe_user_id
            or receipt.canonical_note_id != safe_note_id
            or receipt.expected_version != expected_version
            or receipt.operation_kind != "delete"
        ):
            raise WorkspaceRegistryServiceError("Quick Note receipt identity mismatch.")
        return receipt

    def list_quick_note_receipts(
        self,
        local_user_id: str,
        *,
        workspace_id: str | None = None,
        operation_kind: str | None = None,
        include_blocked: bool = False,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[tuple[ResearchQuickNoteReceipt, ...], int]:
        """List a bounded, owner-filtered receipt page for reconciliation."""

        safe_user_id = _normalize_required_text(local_user_id, "local_user_id")
        safe_workspace_id = (
            _normalize_required_text(workspace_id, "workspace_id")
            if workspace_id is not None
            else None
        )
        if operation_kind is not None and operation_kind not in {"create", "delete"}:
            raise ValueError("operation_kind is invalid")
        if type(include_blocked) is not bool:
            raise TypeError("include_blocked must be a bool")
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("limit must be between 1 and 100")
        if type(offset) is not int or not 0 <= offset <= 10_000:
            raise ValueError("offset must be between 0 and 10000")
        now = self._now_factory()
        params: tuple[object, ...] = (
            safe_user_id,
            safe_workspace_id,
            safe_workspace_id,
            operation_kind,
            operation_kind,
        )
        actionable_sql = ""
        if not include_blocked:
            actionable_sql = """
              AND state <> 'blocked'
              AND julianday(next_retry_at) <= julianday(?)
              AND julianday(lease_expires_at) <= julianday(?)
            """
            params += (now, now)
        try:
            with self.db.connection() as conn:
                total = int(
                    conn.execute(
                        f"""
                        SELECT COUNT(*) FROM research_quick_note_receipts
                        WHERE local_user_id = ?
                          AND (? IS NULL OR workspace_id = ?)
                          AND (? IS NULL OR operation_kind = ?)
                          {actionable_sql}
                        """,
                        params,
                    ).fetchone()[0]
                )
                rows = conn.execute(
                    f"""
                    SELECT * FROM research_quick_note_receipts
                    WHERE local_user_id = ?
                      AND (? IS NULL OR workspace_id = ?)
                      AND (? IS NULL OR operation_kind = ?)
                      {actionable_sql}
                    ORDER BY
                        julianday(next_retry_at) ASC,
                        julianday(updated_at) ASC,
                        receipt_id ASC
                    LIMIT ? OFFSET ?
                    """,
                    params + (limit, offset),
                ).fetchall()
        except sqlite3.Error as exc:
            raise WorkspaceRegistryServiceError(_STORAGE_FAILURE_MESSAGE) from exc
        return tuple(_quick_note_receipt_from_row(row) for row in rows), total

    def claim_quick_note_recovery(
        self,
        receipt_id: str,
        local_user_id: str,
        *,
        expected_revision: int,
        expected_lease_token: str,
    ) -> ResearchQuickNoteReceipt:
        """Claim one expired receipt before inspecting either durable owner."""

        safe_receipt_id = _normalize_required_text(receipt_id, "receipt_id")
        safe_user_id = _normalize_required_text(local_user_id, "local_user_id")
        safe_lease_token = _normalize_required_text(
            expected_lease_token, "expected_lease_token"
        )
        if type(expected_revision) is not int or expected_revision < 1:
            raise ValueError("expected_revision must be a positive integer")
        now = self._now_factory()
        new_lease_token = _opaque_receipt_token(
            self._receipt_token_factory, "lease_token"
        )
        try:
            with self.db.transaction(immediate=True) as conn:
                current = conn.execute(
                    """
                    SELECT * FROM research_quick_note_receipts
                    WHERE receipt_id = ? AND local_user_id = ?
                      AND revision = ? AND lease_token = ?
                      AND state <> 'blocked'
                      AND julianday(next_retry_at) <= julianday(?)
                      AND julianday(lease_expires_at) <= julianday(?)
                    """,
                    (
                        safe_receipt_id,
                        safe_user_id,
                        expected_revision,
                        safe_lease_token,
                        now,
                        now,
                    ),
                ).fetchone()
                if current is None:
                    raise WorkspaceRegistryServiceError(
                        "Quick Note receipt changed; reload and retry."
                    )
                updated_at = _monotonic_timestamp(str(current["updated_at"]), now)
                lease_expires_at = _future_timestamp(
                    updated_at, _QUICK_NOTE_LEASE_SECONDS
                )
                cursor = conn.execute(
                    """
                    UPDATE research_quick_note_receipts
                    SET lease_token = ?, lease_expires_at = ?,
                        revision = revision + 1, updated_at = ?
                    WHERE receipt_id = ? AND local_user_id = ?
                      AND data_source = ? AND server_profile_id = ?
                      AND principal_id = ? AND workspace_id = ?
                      AND operation_token = ? AND operation_kind = ?
                      AND canonical_note_id = ? AND revision = ?
                      AND lease_token = ?
                    """,
                    (
                        new_lease_token,
                        lease_expires_at,
                        updated_at,
                        safe_receipt_id,
                        safe_user_id,
                        current["data_source"],
                        current["server_profile_id"],
                        current["principal_id"],
                        current["workspace_id"],
                        current["operation_token"],
                        current["operation_kind"],
                        current["canonical_note_id"],
                        expected_revision,
                        safe_lease_token,
                    ),
                )
                if cursor.rowcount != 1:
                    raise WorkspaceRegistryServiceError(
                        "Quick Note receipt changed; reload and retry."
                    )
                row = conn.execute(
                    "SELECT * FROM research_quick_note_receipts WHERE receipt_id = ?",
                    (safe_receipt_id,),
                ).fetchone()
        except sqlite3.Error as exc:
            raise WorkspaceRegistryServiceError(_STORAGE_FAILURE_MESSAGE) from exc
        if row is None:
            raise WorkspaceRegistryServiceError(_STORAGE_FAILURE_MESSAGE)
        return _quick_note_receipt_from_row(row)

    def mark_quick_note_owner_committed(
        self,
        receipt_id: str,
        local_user_id: str,
        *,
        expected_revision: int,
        expected_lease_token: str,
    ) -> ResearchQuickNoteReceipt:
        """Advance one receipt from pending to owner_committed exactly once."""

        safe_receipt_id = _normalize_required_text(receipt_id, "receipt_id")
        safe_user_id = _normalize_required_text(local_user_id, "local_user_id")
        safe_lease_token = _normalize_required_text(
            expected_lease_token, "expected_lease_token"
        )
        if type(expected_revision) is not int or expected_revision < 1:
            raise ValueError("expected_revision must be a positive integer")
        now = self._now_factory()
        try:
            with self.db.transaction(immediate=True) as conn:
                current = conn.execute(
                    """
                    SELECT * FROM research_quick_note_receipts
                    WHERE receipt_id = ? AND local_user_id = ?
                      AND lease_token = ?
                    """,
                    (safe_receipt_id, safe_user_id, safe_lease_token),
                ).fetchone()
                if current is None:
                    raise WorkspaceRegistryServiceError(
                        "Quick Note receipt changed; reload and retry."
                    )
                updated_at = _monotonic_timestamp(str(current["updated_at"]), now)
                lease_expires_at = _future_timestamp(
                    updated_at, _QUICK_NOTE_LEASE_SECONDS
                )
                cursor = conn.execute(
                    """
                    UPDATE research_quick_note_receipts
                    SET state = 'owner_committed', revision = revision + 1,
                        lease_expires_at = ?, next_retry_at = ?,
                        blocked_reason_code = '', updated_at = ?
                    WHERE receipt_id = ? AND local_user_id = ?
                      AND operation_kind = ? AND canonical_note_id = ?
                      AND state = 'pending' AND revision = ? AND lease_token = ?
                    """,
                    (
                        lease_expires_at,
                        updated_at,
                        updated_at,
                        safe_receipt_id,
                        safe_user_id,
                        current["operation_kind"],
                        current["canonical_note_id"],
                        expected_revision,
                        safe_lease_token,
                    ),
                )
                row = conn.execute(
                    """
                    SELECT * FROM research_quick_note_receipts
                    WHERE receipt_id = ? AND local_user_id = ?
                      AND lease_token = ?
                    """,
                    (safe_receipt_id, safe_user_id, safe_lease_token),
                ).fetchone()
                if row is None or (
                    cursor.rowcount == 0
                    and not (
                        row["state"] == "owner_committed"
                        and int(row["revision"]) >= expected_revision + 1
                    )
                ):
                    raise WorkspaceRegistryServiceError(
                        "Quick Note receipt changed; reload and retry."
                    )
        except sqlite3.Error as exc:
            raise WorkspaceRegistryServiceError(_STORAGE_FAILURE_MESSAGE) from exc
        return _quick_note_receipt_from_row(row)

    def discard_quick_note_receipt(
        self,
        receipt_id: str,
        local_user_id: str,
        *,
        expected_revision: int,
        expected_lease_token: str,
    ) -> bool:
        """Discard a receipt after proving no canonical recovery work remains."""

        safe_receipt_id = _normalize_required_text(receipt_id, "receipt_id")
        safe_user_id = _normalize_required_text(local_user_id, "local_user_id")
        safe_lease_token = _normalize_required_text(
            expected_lease_token, "expected_lease_token"
        )
        try:
            with self.db.transaction(immediate=True) as conn:
                cursor = conn.execute(
                    """
                    DELETE FROM research_quick_note_receipts
                    WHERE receipt_id = ? AND local_user_id = ?
                      AND revision = ? AND lease_token = ?
                    """,
                    (
                        safe_receipt_id,
                        safe_user_id,
                        expected_revision,
                        safe_lease_token,
                    ),
                )
                return cursor.rowcount > 0
        except sqlite3.Error as exc:
            raise WorkspaceRegistryServiceError(_STORAGE_FAILURE_MESSAGE) from exc

    def discard_abandoned_quick_note_receipt(
        self,
        receipt_id: str,
        local_user_id: str,
        *,
        expected_revision: int,
        expected_lease_token: str,
    ) -> bool:
        """Discard missing-owner recovery only after its durable grace."""

        safe_receipt_id = _normalize_required_text(receipt_id, "receipt_id")
        safe_user_id = _normalize_required_text(local_user_id, "local_user_id")
        safe_lease_token = _normalize_required_text(
            expected_lease_token, "expected_lease_token"
        )
        now = self._now_factory()
        try:
            with self.db.transaction(immediate=True) as conn:
                cursor = conn.execute(
                    """
                    DELETE FROM research_quick_note_receipts
                    WHERE receipt_id = ? AND local_user_id = ?
                      AND revision = ? AND lease_token = ?
                      AND julianday(abandon_after) <= julianday(?)
                    """,
                    (
                        safe_receipt_id,
                        safe_user_id,
                        expected_revision,
                        safe_lease_token,
                        now,
                    ),
                )
                return cursor.rowcount == 1
        except sqlite3.Error as exc:
            raise WorkspaceRegistryServiceError(_STORAGE_FAILURE_MESSAGE) from exc

    def record_quick_note_failure(
        self,
        receipt_id: str,
        local_user_id: str,
        *,
        expected_revision: int,
        expected_lease_token: str,
        reason_code: str,
        permanent: bool = False,
    ) -> ResearchQuickNoteReceipt:
        """Record one sanitized failure with bounded backoff and CAS fencing."""

        safe_receipt_id = _normalize_required_text(receipt_id, "receipt_id")
        safe_user_id = _normalize_required_text(local_user_id, "local_user_id")
        safe_lease_token = _normalize_required_text(
            expected_lease_token, "expected_lease_token"
        )
        if type(expected_revision) is not int or expected_revision < 1:
            raise ValueError("expected_revision must be a positive integer")
        if reason_code not in _QUICK_NOTE_FAILURE_REASONS:
            raise ValueError("reason_code is invalid")
        if type(permanent) is not bool:
            raise TypeError("permanent must be a bool")
        now = self._now_factory()
        try:
            with self.db.transaction(immediate=True) as conn:
                current = conn.execute(
                    """
                    SELECT * FROM research_quick_note_receipts
                    WHERE receipt_id = ? AND local_user_id = ?
                      AND revision = ? AND lease_token = ?
                    """,
                    (
                        safe_receipt_id,
                        safe_user_id,
                        expected_revision,
                        safe_lease_token,
                    ),
                ).fetchone()
                if current is None:
                    raise WorkspaceRegistryServiceError(
                        "Quick Note receipt changed; reload and retry."
                    )
                failure_count = min(
                    _QUICK_NOTE_MAX_FAILURES, int(current["failure_count"]) + 1
                )
                blocked = permanent or (
                    reason_code != "owner_missing"
                    and failure_count >= _QUICK_NOTE_MAX_FAILURES
                )
                state = "blocked" if blocked else str(current["state"])
                updated_at = _monotonic_timestamp(str(current["updated_at"]), now)
                next_retry_at = _future_timestamp(
                    updated_at,
                    300
                    if reason_code == "owner_missing"
                    else min(300, 2**failure_count),
                )
                conn.execute(
                    """
                    UPDATE research_quick_note_receipts
                    SET state = ?, revision = revision + 1,
                        failure_count = ?, next_retry_at = ?,
                        lease_expires_at = ?, blocked_reason_code = ?, updated_at = ?
                    WHERE receipt_id = ? AND local_user_id = ? AND revision = ?
                      AND operation_kind = ? AND canonical_note_id = ?
                      AND lease_token = ?
                    """,
                    (
                        state,
                        failure_count,
                        next_retry_at,
                        updated_at,
                        reason_code,
                        updated_at,
                        safe_receipt_id,
                        safe_user_id,
                        expected_revision,
                        current["operation_kind"],
                        current["canonical_note_id"],
                        safe_lease_token,
                    ),
                )
                row = conn.execute(
                    """
                    SELECT * FROM research_quick_note_receipts
                    WHERE receipt_id = ? AND local_user_id = ?
                    """,
                    (safe_receipt_id, safe_user_id),
                ).fetchone()
        except sqlite3.Error as exc:
            raise WorkspaceRegistryServiceError(_STORAGE_FAILURE_MESSAGE) from exc
        if row is None:
            raise WorkspaceRegistryServiceError(_STORAGE_FAILURE_MESSAGE)
        return _quick_note_receipt_from_row(row)

    def project_quick_note_create(
        self,
        receipt_id: str,
        local_user_id: str,
        *,
        expected_revision: int,
        expected_lease_token: str,
        title: str,
    ) -> ResearchQuickNoteReceipt:
        """Atomically link the owner and persist proof-cleanup-pending state."""

        safe_receipt_id = _normalize_required_text(receipt_id, "receipt_id")
        safe_user_id = _normalize_required_text(local_user_id, "local_user_id")
        safe_lease_token = _normalize_required_text(
            expected_lease_token, "expected_lease_token"
        )
        safe_title = str(title).strip()
        now = self._now_factory()
        try:
            with self.db.transaction(immediate=True) as conn:
                row = conn.execute(
                    """
                    SELECT * FROM research_quick_note_receipts
                    WHERE receipt_id = ? AND local_user_id = ?
                      AND operation_kind = 'create'
                      AND state = 'owner_committed' AND revision = ?
                      AND lease_token = ?
                    """,
                    (
                        safe_receipt_id,
                        safe_user_id,
                        expected_revision,
                        safe_lease_token,
                    ),
                ).fetchone()
                if row is None:
                    raise WorkspaceRegistryServiceError(
                        "Quick Note receipt changed; reload and retry."
                    )
                conn.execute(
                    """
                    INSERT OR IGNORE INTO workspace_memberships (
                        membership_id, workspace_id, item_type, item_id, role,
                        transfer_policy, title, created_at
                    ) VALUES (?, ?, 'note', ?, 'note', 'reference', ?, ?)
                    """,
                    (
                        self._id_factory(),
                        row["workspace_id"],
                        row["canonical_note_id"],
                        safe_title,
                        now,
                    ),
                )
                updated_at = _monotonic_timestamp(str(row["updated_at"]), now)
                lease_expires_at = _future_timestamp(
                    updated_at, _QUICK_NOTE_LEASE_SECONDS
                )
                cursor = conn.execute(
                    """
                    UPDATE research_quick_note_receipts
                    SET state = 'projection_committed', revision = revision + 1,
                        lease_expires_at = ?, next_retry_at = ?,
                        blocked_reason_code = '', updated_at = ?
                    WHERE receipt_id = ? AND local_user_id = ?
                      AND operation_kind = 'create'
                      AND canonical_note_id = ? AND state = 'owner_committed'
                      AND revision = ? AND lease_token = ?
                    """,
                    (
                        lease_expires_at,
                        updated_at,
                        updated_at,
                        safe_receipt_id,
                        safe_user_id,
                        row["canonical_note_id"],
                        expected_revision,
                        safe_lease_token,
                    ),
                )
                if cursor.rowcount != 1:
                    raise WorkspaceRegistryServiceError(
                        "Quick Note receipt changed; reload and retry."
                    )
                projected = conn.execute(
                    "SELECT * FROM research_quick_note_receipts WHERE receipt_id = ?",
                    (safe_receipt_id,),
                ).fetchone()
        except sqlite3.Error as exc:
            raise WorkspaceRegistryServiceError(_STORAGE_FAILURE_MESSAGE) from exc
        if projected is None:
            raise WorkspaceRegistryServiceError(_STORAGE_FAILURE_MESSAGE)
        return _quick_note_receipt_from_row(projected)

    def complete_quick_note_create(
        self,
        receipt_id: str,
        local_user_id: str,
        *,
        expected_revision: int,
        expected_lease_token: str,
    ) -> bool:
        """Consume a projection only after the caller removed its owner proof."""

        safe_receipt_id = _normalize_required_text(receipt_id, "receipt_id")
        safe_user_id = _normalize_required_text(local_user_id, "local_user_id")
        safe_lease_token = _normalize_required_text(
            expected_lease_token, "expected_lease_token"
        )
        try:
            with self.db.transaction(immediate=True) as conn:
                cursor = conn.execute(
                    """
                    DELETE FROM research_quick_note_receipts
                    WHERE receipt_id = ? AND local_user_id = ?
                      AND operation_kind = 'create'
                      AND state = 'projection_committed' AND revision = ?
                      AND lease_token = ?
                    """,
                    (
                        safe_receipt_id,
                        safe_user_id,
                        expected_revision,
                        safe_lease_token,
                    ),
                )
                return cursor.rowcount == 1
        except sqlite3.Error as exc:
            raise WorkspaceRegistryServiceError(_STORAGE_FAILURE_MESSAGE) from exc

    def complete_quick_note_delete(
        self,
        receipt_id: str,
        local_user_id: str,
        *,
        expected_revision: int,
        expected_lease_token: str,
    ) -> bool:
        """Atomically remove every projection and consume a committed delete."""

        safe_receipt_id = _normalize_required_text(receipt_id, "receipt_id")
        safe_user_id = _normalize_required_text(local_user_id, "local_user_id")
        safe_lease_token = _normalize_required_text(
            expected_lease_token, "expected_lease_token"
        )
        try:
            with self.db.transaction(immediate=True) as conn:
                row = conn.execute(
                    """
                    SELECT * FROM research_quick_note_receipts
                    WHERE receipt_id = ? AND local_user_id = ?
                      AND operation_kind = 'delete'
                      AND state = 'owner_committed' AND revision = ?
                      AND lease_token = ?
                    """,
                    (
                        safe_receipt_id,
                        safe_user_id,
                        expected_revision,
                        safe_lease_token,
                    ),
                ).fetchone()
                if row is None:
                    return False
                note_id = str(row["canonical_note_id"])
                conn.execute(
                    "DELETE FROM workspace_memberships WHERE item_type = 'note' AND item_id = ?",
                    (note_id,),
                )
                scope_rows = conn.execute(
                    "SELECT workspace_id, payload FROM workspace_rag_scopes"
                ).fetchall()
                for scope_row in scope_rows:
                    try:
                        scope = parse_scope(json.loads(scope_row["payload"]))
                    except (TypeError, ValueError):
                        scope = None
                    if scope is None:
                        conn.execute(
                            "DELETE FROM workspace_rag_scopes WHERE workspace_id = ?",
                            (scope_row["workspace_id"],),
                        )
                        continue
                    remaining = tuple(
                        item
                        for item in scope.items
                        if not (
                            item.source_type == "note" and item.source_id == note_id
                        )
                    )
                    if remaining == scope.items:
                        continue
                    if not remaining and not scope.empty_is_scoped:
                        conn.execute(
                            "DELETE FROM workspace_rag_scopes WHERE workspace_id = ?",
                            (scope_row["workspace_id"],),
                        )
                        continue
                    updated = RagScope(
                        items=remaining,
                        updated_at=self._now_factory(),
                        empty_is_scoped=scope.empty_is_scoped,
                    )
                    conn.execute(
                        """
                        UPDATE workspace_rag_scopes SET payload = ?, updated_at = ?
                        WHERE workspace_id = ?
                        """,
                        (
                            json.dumps(serialize_scope(updated)),
                            updated.updated_at,
                            scope_row["workspace_id"],
                        ),
                    )
                conn.execute(
                    """
                    DELETE FROM research_quick_note_receipts
                    WHERE receipt_id = ? AND local_user_id = ?
                      AND canonical_note_id = ? AND revision = ?
                      AND lease_token = ?
                    """,
                    (
                        safe_receipt_id,
                        safe_user_id,
                        note_id,
                        expected_revision,
                        safe_lease_token,
                    ),
                )
                return True
        except sqlite3.Error as exc:
            raise WorkspaceRegistryServiceError(_STORAGE_FAILURE_MESSAGE) from exc

    def get_workspace_source_membership(
        self, workspace_id: str, membership_id: str
    ) -> WorkspaceMembership | None:
        """Return one source membership by its association identity."""

        memberships = self.get_workspace_source_memberships(workspace_id, (membership_id,))
        return next(iter(memberships.values()), None)

    def get_workspace_source_memberships(
        self, workspace_id: str, membership_ids: tuple[str, ...]
    ) -> dict[str, WorkspaceMembership]:
        """Resolve a bounded page of Media source association identities."""
        safe_workspace_id = _normalize_required_text(workspace_id, "workspace_id")
        if len(membership_ids) > 100:
            raise ValueError("membership_ids must be a bounded tuple")
        safe_ids = [_normalize_required_text(item, "membership_id") for item in membership_ids]
        if not safe_ids:
            return {}
        try:
            with self.db.connection() as conn:
                rows = conn.execute(
                    """SELECT * FROM workspace_memberships
                       WHERE workspace_id = ? AND item_type = 'media' AND role = 'source'
                       AND membership_id IN (SELECT value FROM json_each(?))""",
                    (safe_workspace_id, json.dumps(safe_ids)),
                ).fetchall()
        except sqlite3.Error as exc:
            raise WorkspaceRegistryServiceError(_STORAGE_FAILURE_MESSAGE) from exc
        return {row["membership_id"]: _membership_from_row(row) for row in rows}

    def list_workspace_conversations(
        self,
        workspace_id: str,
    ) -> tuple[WorkspaceMembership, ...]:
        """Return conversation memberships for one workspace."""

        safe_workspace_id = _normalize_required_text(workspace_id, "workspace_id")
        try:
            with self.db.transaction() as conn:
                rows = conn.execute(
                    """
                    SELECT *
                    FROM workspace_memberships
                    WHERE workspace_id = ?
                        AND item_type = ?
                    ORDER BY created_at ASC, item_id ASC, role ASC
                    """,
                    (safe_workspace_id, "conversation"),
                ).fetchall()
        except sqlite3.Error as exc:
            raise WorkspaceRegistryServiceError(_STORAGE_FAILURE_MESSAGE) from exc
        return tuple(_membership_from_row(row) for row in rows)

    def subscribe_project_index_changes(
        self, listener: Callable[[str], None]
    ) -> Callable[[], None]:
        """Subscribe to post-commit hints; durable fences remain authoritative."""
        self._project_index_listeners.add(listener)
        return lambda: self._project_index_listeners.discard(listener)

    def _notify_project_index_change(self, binding_id: str) -> None:
        for listener in tuple(self._project_index_listeners):
            try:
                listener(binding_id)
            except Exception:  # noqa: BLE001 - observers cannot roll back a committed mutation.
                logger.debug("Project index invalidation observer failed")

    def project_index_authority_adapters(
        self, current_data_authority: Callable[[], str]
    ) -> tuple[IndexAuthorityReader, IndexAuthorityFence]:
        """Bind code-owned profile authority to exact-key readers and short fences.

        Composition supplies a live admitted data/restore generation reader.
        User input and the process-global selected workspace are never consulted.
        """
        from tldw_chatbook.Tools.remote_root_types import LocalRoot
        from tldw_chatbook.Utils.filesystem_identity import capture_directory_chain
        from tldw_chatbook.Utils.sensitive_paths import (
            SensitiveExclusion,
            sensitive_exclusions_under,
        )
        from .project_index.models import ProjectIndexAuthority, ProjectIndexKey

        @contextmanager
        def fence(key: ProjectIndexKey):
            if type(key) is not ProjectIndexKey:
                raise TypeError("index_key_required")
            with self.binding_authority_fence(key.binding_id) as row:
                authority = None
                try:
                    if (
                        row is not None
                        and row["workspace_id"] == key.workspace_id
                        and row["binding_kind"] == RuntimeBindingKind.LOCAL_FILESYSTEM.value
                        and current_data_authority() == key.data_authority_id
                    ):
                        binding = _runtime_binding_from_row(row)
                        root = Path(binding.locator)
                        chain = capture_directory_chain(root)
                        if root.absolute() == chain.canonical_root:
                            exclusions = sensitive_exclusions_under(root) + tuple(
                                SensitiveExclusion(
                                    "subtree" if e.kind == "directory" else "file", e.path
                                )
                                for e in binding_exclusion_entries(binding)
                            )
                            authority = ProjectIndexAuthority(
                                key,
                                LocalRoot(root),
                                chain,
                                exclusions,
                                int(row["revision"]),
                            )
                except (OSError, ValueError, RuntimeError):
                    authority = None
                yield authority

        def reader(key: ProjectIndexKey):
            with fence(key) as authority:
                return authority

        return reader, fence

    @contextmanager
    def project_index_detached_fence(self, workspace_id: str, binding_id: str, revision: int):
        """Accept cleanup-only ownership after a later detach/archive witness.

        No locator is read and this does not grant source or query authority.
        Caller already holds every native generation capability for the group.
        """
        with self.db.transaction(immediate=True) as conn:
            from tldw_chatbook.DB.mobile_import_authority import authority_allowed

            if not authority_allowed(conn, "binding", binding_id):
                yield False
                return
            witness = conn.execute(
                "SELECT revision FROM workspace_binding_authority WHERE binding_id=?",
                (binding_id,),
            ).fetchone()
            row = conn.execute(
                "SELECT b.workspace_id,w.archived FROM workspace_runtime_bindings b "
                "JOIN workspace_records w USING(workspace_id) WHERE b.binding_id=?",
                (binding_id,),
            ).fetchone()
            yield bool(witness and witness[0] > revision and (
                row is None or (row[0] == workspace_id and row[1])
            ))

    def binding_authority_revision(self, binding_id: str) -> int:
        """Read the durable witness, including a detached binding's tombstone."""
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT revision FROM workspace_binding_authority WHERE binding_id=?",
                (binding_id,),
            ).fetchone()
            return int(row[0]) if row else 0

    @contextmanager
    def binding_authority_fence(self, binding_id: str):
        """Serialize bounded index acceptance against other processes' mutations.

        Acquire this registry lock before an index-store transaction. Never hold
        it for chunking, scanning, worker joins, network calls or cleanup.
        """
        with self.db.transaction(immediate=True) as conn:
            from tldw_chatbook.DB.mobile_import_authority import authority_allowed

            if not authority_allowed(conn, "binding", binding_id):
                yield None
                return
            row = conn.execute(
                "SELECT b.*,a.revision FROM workspace_runtime_bindings b JOIN workspace_binding_authority a USING(binding_id) JOIN workspace_records w ON w.workspace_id=b.workspace_id WHERE b.binding_id=? AND w.archived=0",
                (binding_id,),
            ).fetchone()
            yield row

    def save_runtime_binding(
        self,
        binding: WorkspaceRuntimeBinding,
    ) -> WorkspaceRuntimeBinding:
        """Create or update a workspace runtime binding."""

        if binding.workspace_id == DEFAULT_WORKSPACE_ID:
            raise WorkspaceRegistryServiceError(
                "Default workspace does not allow runtime bindings."
            )
        if self.get_workspace(binding.workspace_id) is None:
            raise WorkspaceNotFound(binding.workspace_id)
        safe_binding = WorkspaceRuntimeBinding(
            workspace_id=binding.workspace_id,
            binding_id=binding.binding_id,
            binding_kind=binding.binding_kind,
            label=binding.label,
            locator=binding.locator,
            status=binding.status,
            metadata=binding.metadata,
            created_at=binding.created_at,
            updated_at=self._now_factory(),
        )
        try:
            with self.db.transaction() as conn:
                self._write_runtime_binding(conn, safe_binding)
        except sqlite3.Error as exc:
            raise WorkspaceRegistryServiceError(_STORAGE_FAILURE_MESSAGE) from exc
        self._bump_mutation_generation()
        self._notify_project_index_change(safe_binding.binding_id)
        stored = self.get_runtime_binding(safe_binding.binding_id)
        if stored is None:
            raise WorkspaceRegistryServiceError("Runtime binding save failed.")
        return stored

    @staticmethod
    def _write_runtime_binding(conn: sqlite3.Connection, safe_binding: WorkspaceRuntimeBinding) -> None:
        metadata_json = _metadata_to_json(safe_binding.metadata)
        conn.execute(
            """
            INSERT INTO workspace_runtime_bindings (
                binding_id,
                workspace_id,
                binding_kind,
                label,
                locator,
                status,
                metadata_json,
                created_at,
                updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(binding_id) DO UPDATE SET
                workspace_id = excluded.workspace_id,
                binding_kind = excluded.binding_kind,
                label = excluded.label,
                locator = excluded.locator,
                status = excluded.status,
                metadata_json = excluded.metadata_json,
                updated_at = excluded.updated_at
            """,
            (
                safe_binding.binding_id,
                safe_binding.workspace_id,
                safe_binding.binding_kind.value,
                safe_binding.label,
                safe_binding.locator,
                safe_binding.status.value,
                metadata_json,
                safe_binding.created_at,
                safe_binding.updated_at,
            ),
        )

    def add_folder_binding(
        self,
        workspace_id: str,
        path: str | Path,
        *,
        allow_write: bool = False,
    ) -> WorkspaceRuntimeBinding:
        """Bind a folder as a file-tool access root (spec §2).

        Read-only by default; canonical (resolved) locator; denies the
        filesystem root, the home directory itself, non-directories,
        duplicate/nested roots within the same workspace, and any root
        that is or contains a path ``Utils.sensitive_paths`` protects
        (TASK-857). Workspace lifecycle and overlap are checked
        in the same transaction as the save.
        """
        resolved = _validate_folder_path_rules(path)
        return self._add_local_folder(
            workspace_id, resolved, allow_write=allow_write
        ).binding

    def pin_reviewed_folder(
        self,
        workspace: WorkspaceRecord,
        directory: DirectoryChain,
        *,
        reviewed_consent: ChangeReviewConsent | None = None,
        admit: Callable[[], bool] | None = None,
    ) -> WorkspaceFolderPin:
        """Commit a read-only pin after exact proposal and workspace revalidation."""
        return self._add_local_folder(
            workspace.workspace_id,
            directory.canonical_root,
            allow_write=False,
            reviewed_workspace=workspace,
            reviewed_directory=directory,
            reviewed_consent=reviewed_consent,
            admit=admit,
        )

    def _add_local_folder(
        self,
        workspace_id: str,
        resolved: Path,
        *,
        allow_write: bool,
        reviewed_workspace: WorkspaceRecord | None = None,
        reviewed_directory: DirectoryChain | None = None,
        reviewed_consent: ChangeReviewConsent | None = None,
        admit: Callable[[], bool] | None = None,
    ) -> WorkspaceFolderPin:
        from tldw_chatbook.Utils.filesystem_identity import (
            DirectoryIdentityError,
            capture_directory_chain,
        )

        workspace_id = _normalize_required_text(workspace_id, "workspace_id")
        if workspace_id == DEFAULT_WORKSPACE_ID:
            raise WorkspaceRegistryServiceError("Default workspace does not allow runtime bindings.")
        try:
            with operation_owned_connection(self.db), self.db.transaction(immediate=True) as conn:
                workspace_row = conn.execute(
                    "SELECT * FROM workspace_records WHERE workspace_id = ?", (workspace_id,)
                ).fetchone()
                if workspace_row is None:
                    raise WorkspaceNotFound(workspace_id)
                workspace = _workspace_from_row(workspace_row)
                if workspace.archived:
                    raise WorkspacePinStale("The workspace is archived.")
                if (
                    reviewed_workspace is not None
                    and workspace.name != reviewed_workspace.name
                ):
                    raise WorkspacePinStale(
                        "The workspace name changed. Review the folder again."
                    )
                if (
                    reviewed_workspace is not None
                    and workspace.archive_revision != reviewed_workspace.archive_revision
                ):
                    raise WorkspacePinStale("The workspace archive state changed. Review the folder again.")
                if (
                    reviewed_consent is not None
                    and self._read_change_review_consent(conn, workspace_id) != reviewed_consent
                ):
                    raise WorkspacePinStale("Change Review settings changed. Review the folder again.")
                if reviewed_directory is not None:
                    try:
                        actual = capture_directory_chain(_validate_folder_path_rules(resolved))
                    except (DirectoryIdentityError, WorkspaceRegistryServiceError, OSError, ValueError):
                        raise WorkspacePinStale("The reviewed folder is unavailable. Review it again.") from None
                    if actual != reviewed_directory:
                        raise WorkspacePinStale("The folder identity changed. Review it again.")
                rows = conn.execute(
                    """
                    SELECT * FROM workspace_runtime_bindings
                    WHERE workspace_id = ? AND binding_kind = ?
                    """,
                    (workspace_id, RuntimeBindingKind.LOCAL_FILESYSTEM.value),
                ).fetchall()
                existing = [_runtime_binding_from_row(row) for row in rows]
                duplicate = None
                if reviewed_directory is not None:
                    duplicate = next(
                        (binding for binding in existing if same_local_folder(Path(binding.locator), resolved)),
                        None,
                    )
                if duplicate is None:
                    _validate_folder_overlap(resolved, [binding.locator for binding in existing])
                if admit is not None and not admit():
                    raise WorkspacePinStale("The Console turn ended before the folder could be saved.")
                if duplicate is not None:
                    return WorkspaceFolderPin(duplicate, inserted=False)
                now = self._now_factory()
                binding = WorkspaceRuntimeBinding(
                    workspace_id=workspace_id,
                    binding_id=f"folder-{uuid4().hex[:12]}",
                    binding_kind=RuntimeBindingKind.LOCAL_FILESYSTEM,
                    label=resolved.name or str(resolved),
                    locator=str(resolved),
                    status=RuntimeBindingStatus.READY,
                    metadata={"access": "rw" if allow_write else "ro"},
                    created_at=now,
                    updated_at=now,
                )
                self._write_runtime_binding(conn, binding)
        except sqlite3.Error as error:
            raise WorkspaceRegistryServiceError(_STORAGE_FAILURE_MESSAGE) from error
        self._bump_mutation_generation()
        self._notify_project_index_change(binding.binding_id)
        try:
            if self._change_review_binding_owner is not None:
                self._change_review_binding_owner.binding_added(workspace_id, binding)
        except Exception:  # noqa: BLE001 -- persistence must never fail on observer
            logger.opt(exception=True).debug(
                "change_review: binding observer failed after registration"
            )
        return WorkspaceFolderPin(binding, inserted=True)

    def add_ssh_binding(
        self,
        workspace_id: str,
        raw_locator: str,
        *,
        allow_write: bool = False,
        python_interpreter: str = "python3",
        ssh_bin: str = "ssh",
    ) -> WorkspaceRuntimeBinding:
        """Bind an SSH remote directory as a file-tool access root.

        Mirrors ``add_folder_binding`` for remote roots (spec
        2026-09-24 "Binding model & data layer"): the locator is parsed
        and component-validated, then canonicalized via ``ssh -G`` (a
        local config dump — no connection, no DNS, no remote command —
        run only here at add time, never in the send path). Duplicate
        and nesting checks run between SSH bindings on the same
        canonical identity only — never across hosts, and never against
        local-filesystem bindings. Default-workspace and
        unknown-workspace rejection is delegated to
        ``save_runtime_binding``.

        The stored ``status`` is ``READY`` and stays informational:
        admission reads the in-memory status cache (Task 13), never this
        column. Metadata carries the access flag, the remote interpreter,
        and the canonical identity/fingerprint for retarget detection —
        never credentials (the model-level
        ``scrub_secret_metadata`` discipline applies on construction).

        Args:
            workspace_id: Owning (non-Default) workspace id.
            raw_locator: ``ssh://[user@]host[:port]/absolute/path`` as
                typed by the user; the host may be an ssh_config alias.
            allow_write: Bind read-write instead of read-only.
            python_interpreter: Remote python command (charset
                ``[A-Za-z0-9_./-]``, no leading ``-``, no spaces).
            ssh_bin: ssh binary used for the one ``ssh -G`` resolution
                (injected by tests).

        Returns:
            The stored binding, kind ``ssh-filesystem``.

        Raises:
            WorkspaceRegistryServiceError: If the locator is malformed,
                the interpreter is invalid, ``ssh -G`` cannot resolve the
                destination, or the root duplicates/nests an existing SSH
                binding on the same canonical identity.
            WorkspaceNotFound: If the workspace does not exist.
        """
        from tldw_chatbook.Tools.remote_binding_locator import (
            RemoteLocatorError,
            canonical_fingerprint,
            canonicalize_locator,
            locator_string,
            parse_remote_locator,
        )

        try:
            loc = parse_remote_locator(raw_locator)
        except RemoteLocatorError as exc:
            raise WorkspaceRegistryServiceError(f"Invalid SSH locator: {exc}") from exc
        _validate_ssh_python_interpreter(python_interpreter)
        try:
            target = canonicalize_locator(loc, ssh_bin=ssh_bin)
        except RemoteLocatorError as exc:
            raise WorkspaceRegistryServiceError(f"Invalid SSH locator: {exc}") from exc
        _validate_ssh_overlap(
            (target.hostname, target.port, target.user),
            loc.path,
            self.list_ssh_bindings(workspace_id),
        )
        binding = WorkspaceRuntimeBinding(
            workspace_id=workspace_id,
            binding_id=f"ssh-{uuid4().hex[:12]}",
            binding_kind=RuntimeBindingKind.SSH_FILESYSTEM,
            label=loc.path.name or locator_string(loc),
            locator=locator_string(loc),
            status=RuntimeBindingStatus.READY,
            metadata={
                "access": "rw" if allow_write else "ro",
                "python": python_interpreter,
                "canonical_fingerprint": canonical_fingerprint(target, loc.path),
                "canonical_host": target.hostname,
                "canonical_port": target.port,
                "canonical_user": target.user,
            },
        )
        binding_result = self.save_runtime_binding(binding)
        try:
            if self._change_review_binding_owner is not None:
                self._change_review_binding_owner.binding_added(
                    workspace_id,
                    binding_result,
                )
        except Exception:  # noqa: BLE001 -- persistence must never fail on observer
            logger.opt(exception=True).debug(
                "change_review: binding observer failed after registration"
            )
        return binding_result

    def add_binding_exclusion(
        self, workspace_id: str, binding_id: str, path: str
    ) -> WorkspaceRuntimeBinding:
        """Mark one binding-relative path invisible to agent file tools.

        Spec §1: validates the path stays inside the binding root, infers
        file/directory from disk (nonexistent paths read as directories for
        pre-excluding build output), rejects case/Unicode-insensitive duplicates,
        and persists via binding metadata so the live run is untouched.

        Task 17 (Phase 3c): SSH-filesystem bindings learn exclusions too.
        The laptop resolve/stat is structurally impossible for a remote
        root, so validation is LEXICAL and the entry stores the RAW
        relative string with kind ``"directory"`` — the worker-side
        matcher applies subtree semantics, which covers not-yet-existing
        targets and files alike (a remote stat was considered to infer
        file/dir and declined: it would make the edit depend on the
        remote being reachable, and add-binding's own probe is advisory
        for exactly that reason). Validation beyond the lexical rules is
        worker-side at apply time.

        Args:
            workspace_id: Owning workspace of the folder binding.
            binding_id: Folder binding whose metadata gains the exclusion.
            path: Binding-relative POSIX path to exclude; must stay inside
                the binding root and not name the root itself.

        Returns:
            The updated binding with the exclusion appended to its metadata.

        Raises:
            WorkspaceRegistryServiceError: If the binding is unknown, not a
                local-filesystem or ssh-filesystem binding of this
                workspace, the path is invalid (empty/absolute/home-
                relative/parent-escaping/root itself/unresolvable or
                symlink-escaping), duplicates an existing exclusion
                case/Unicode-insensitively, or the per-binding cap (200) is reached.
        """
        with _BINDING_EXCLUSION_EDIT_LOCK:
            binding = self._binding_for_exclusion_edit(workspace_id, binding_id)
            if str(binding.binding_kind) in (
                "ssh-filesystem",
                str(RuntimeBindingKind.SSH_FILESYSTEM),
            ):
                relative = _validated_remote_exclusion_relative(binding, path)
                kind = "directory"
            else:
                relative = _validated_exclusion_relative(binding, path)
                absolute = Path(str(binding.locator)) / relative
                kind = (
                    "directory"
                    if not absolute.exists() or absolute.is_dir()
                    else "file"
                )
            key = fold_path_part(relative.as_posix())  # tools' fold (TASK-37655)
            entries = list(binding_exclusion_entries(binding))
            if any(fold_path_part(entry.path) == key for entry in entries):
                raise WorkspaceRegistryServiceError("Path is already excluded.")
            if len(entries) >= _MAX_BINDING_EXCLUSIONS:
                raise WorkspaceRegistryServiceError(
                    f"Exclusion limit reached ({_MAX_BINDING_EXCLUSIONS})."
                )
            entries.append(
                BindingExclusion(
                    path=relative.as_posix(), kind=kind, added_at=self._now_factory()
                )
            )
            return self._save_binding_exclusions(binding, entries)

    def remove_binding_exclusion(
        self, workspace_id: str, binding_id: str, path: str
    ) -> WorkspaceRuntimeBinding:
        """Remove one exclusion (effective for new runs, not the live one).

        Args:
            workspace_id: Owning workspace of the folder binding.
            binding_id: Folder binding whose metadata loses the exclusion.
            path: Binding-relative POSIX path whose exclusion is removed
                (matched case/Unicode-insensitively, as the tools match).

        Returns:
            The updated binding with the matching exclusion removed from
            its metadata (unchanged entries preserved even when ``path``
            matches nothing).

        Raises:
            WorkspaceRegistryServiceError: If the binding is unknown or not
                a local-filesystem binding of this workspace.
        """
        with _BINDING_EXCLUSION_EDIT_LOCK:
            binding = self._binding_for_exclusion_edit(workspace_id, binding_id)
            relative = PurePosixPath(str(path).strip())
            key = fold_path_part(relative.as_posix())
            entries = [
                e
                for e in binding_exclusion_entries(binding)
                if fold_path_part(e.path) != key
            ]
            return self._save_binding_exclusions(binding, entries)

    def list_binding_exclusions(self, binding_id: str) -> tuple[BindingExclusion, ...]:
        """Return the binding's exclusions (empty when binding is unknown).

        Args:
            binding_id: Folder binding whose exclusions are listed.

        Returns:
            The binding's valid exclusion entries; ``()`` when the binding
            is unknown or its metadata carries no well-formed exclusions.
        """
        binding = self.get_runtime_binding(binding_id)
        if binding is None:
            return ()
        return binding_exclusion_entries(binding)

    def _binding_for_exclusion_edit(
        self, workspace_id: str, binding_id: str
    ) -> WorkspaceRuntimeBinding:
        binding = self.get_runtime_binding(binding_id)
        if (
            binding is None
            or str(binding.workspace_id) != str(workspace_id)
            or str(binding.binding_kind)
            not in (
                "local-filesystem",
                str(RuntimeBindingKind.LOCAL_FILESYSTEM),
                # Task 17: exclusions apply to SSH bindings as raw
                # relative strings, validated worker-side at apply time.
                "ssh-filesystem",
                str(RuntimeBindingKind.SSH_FILESYSTEM),
            )
        ):
            raise WorkspaceRegistryServiceError(
                "Folder binding not found in this workspace."
            )
        return binding

    def _save_binding_exclusions(
        self, binding: WorkspaceRuntimeBinding, entries: list[BindingExclusion]
    ) -> WorkspaceRuntimeBinding:
        metadata = dict(binding.metadata)
        metadata["exclusions"] = [
            {"path": e.path, "kind": e.kind, "added_at": e.added_at} for e in entries
        ]
        return self.save_runtime_binding(replace(binding, metadata=metadata))

    def list_folder_bindings(
        self, workspace_id: str
    ) -> tuple[WorkspaceRuntimeBinding, ...]:
        """Local-filesystem bindings with status recomputed from disk."""
        bindings = self.list_runtime_bindings(workspace_id)
        # Filter to only local-filesystem bindings
        filtered = [
            b
            for b in bindings
            if str(b.binding_kind)
            in ("local-filesystem", str(RuntimeBindingKind.LOCAL_FILESYSTEM))
        ]
        refreshed: list[WorkspaceRuntimeBinding] = []
        for binding in filtered:
            actual = (
                RuntimeBindingStatus.BLOCKED
                if not self.db.imported_binding_allowed(binding.binding_id)
                else RuntimeBindingStatus.MISSING
                if _filesystem_binding_missing(binding.locator)
                else RuntimeBindingStatus.READY
            )
            refreshed.append(
                WorkspaceRuntimeBinding(
                    workspace_id=binding.workspace_id,
                    binding_id=binding.binding_id,
                    binding_kind=binding.binding_kind,
                    label=binding.label,
                    locator=binding.locator,
                    status=actual,
                    metadata=binding.metadata,
                    created_at=binding.created_at,
                    updated_at=binding.updated_at,
                    import_review_required=binding.import_review_required,
                )
            )
        return tuple(refreshed)

    def list_ssh_bindings(
        self,
        workspace_id: str,
    ) -> tuple[WorkspaceRuntimeBinding, ...]:
        """SSH-filesystem bindings with status returned as stored.

        Unlike ``list_folder_bindings`` (which recomputes status from the
        local disk), the SSH lister never probes the remote: live status
        is owned by the in-memory status cache consulted at admission
        (Task 13). The stored ``status`` column stays informational.

        Args:
            workspace_id: Workspace whose SSH bindings are listed.

        Returns:
            Stored ``ssh-filesystem`` bindings in registry order.
        """
        bindings = self.list_runtime_bindings(workspace_id)
        return tuple(
            b
            for b in bindings
            if str(b.binding_kind)
            in ("ssh-filesystem", str(RuntimeBindingKind.SSH_FILESYSTEM))
        )

    def remove_runtime_binding(self, binding_id: str) -> None:
        """Delete a runtime binding row (spec §2)."""
        safe_binding_id = _normalize_required_text(binding_id, "binding_id")
        try:
            with self.db.transaction() as conn:
                cursor = conn.execute(
                    "DELETE FROM workspace_runtime_bindings WHERE binding_id = ?",
                    (safe_binding_id,),
                )
        except sqlite3.Error as exc:
            raise WorkspaceRegistryServiceError(_STORAGE_FAILURE_MESSAGE) from exc
        if cursor.rowcount == 0:
            raise BindingNotFound(safe_binding_id)
        self._bump_mutation_generation()
        self._notify_project_index_change(safe_binding_id)

    def set_folder_binding_access(
        self, binding_id: str, *, allow_write: bool
    ) -> WorkspaceRuntimeBinding:
        """Flip a folder binding's ro/rw access flag (spec §4 toggle)."""
        existing = self.get_runtime_binding(binding_id)
        if existing is None:
            raise BindingNotFound(binding_id)
        metadata = dict(existing.metadata)
        metadata["access"] = "rw" if allow_write else "ro"
        return self.save_runtime_binding(
            WorkspaceRuntimeBinding(
                workspace_id=existing.workspace_id,
                binding_id=existing.binding_id,
                binding_kind=existing.binding_kind,
                label=existing.label,
                locator=existing.locator,
                status=existing.status,
                metadata=metadata,
                created_at=existing.created_at,
            )
        )

    def set_ssh_binding_access(
        self, binding_id: str, *, allow_write: bool
    ) -> WorkspaceRuntimeBinding:
        """Flip an SSH binding's ro/rw access flag (folder toggle mirror).

        Kind-checked unlike the folder-era toggle: the ro/rw flag lives in
        ``metadata["access"]`` either way, but a folder binding id must
        not be silently flipped through the SSH surface.

        Args:
            binding_id: SSH binding whose access flag is flipped.
            allow_write: True for read-write, False for read-only.

        Returns:
            The updated binding.

        Raises:
            BindingNotFound: If the binding id does not exist.
            WorkspaceRegistryServiceError: If the binding exists but is
                not an ``ssh-filesystem`` binding.
        """
        existing = self.get_runtime_binding(binding_id)
        if existing is None:
            raise BindingNotFound(binding_id)
        if str(existing.binding_kind) not in (
            "ssh-filesystem",
            str(RuntimeBindingKind.SSH_FILESYSTEM),
        ):
            raise WorkspaceRegistryServiceError(f"SSH binding not found: {binding_id}")
        metadata = dict(existing.metadata)
        metadata["access"] = "rw" if allow_write else "ro"
        return self.save_runtime_binding(
            WorkspaceRuntimeBinding(
                workspace_id=existing.workspace_id,
                binding_id=existing.binding_id,
                binding_kind=existing.binding_kind,
                label=existing.label,
                locator=existing.locator,
                status=existing.status,
                metadata=metadata,
                created_at=existing.created_at,
            )
        )

    def _import_binding_projection(
        self, binding: WorkspaceRuntimeBinding
    ) -> WorkspaceRuntimeBinding:
        from dataclasses import replace

        if not self.db.imported_binding_allowed(binding.binding_id):
            return replace(
                binding,
                status=RuntimeBindingStatus.BLOCKED,
                import_review_required=True,
            )
        return binding

    def get_runtime_binding(self, binding_id: str) -> WorkspaceRuntimeBinding | None:
        """Return one runtime binding if it exists."""

        safe_binding_id = _normalize_required_text(binding_id, "binding_id")
        with operation_owned_connection(self.db):
            try:
                with self.db.connection() as conn:
                    row = conn.execute(
                        """
                        SELECT *
                        FROM workspace_runtime_bindings
                        WHERE binding_id = ?
                        """,
                        (safe_binding_id,),
                    ).fetchone()
            except sqlite3.Error as exc:
                raise WorkspaceRegistryServiceError(_STORAGE_FAILURE_MESSAGE) from exc
            if row is None:
                return None
            if row["workspace_id"] == DEFAULT_WORKSPACE_ID:
                self._delete_default_runtime_bindings()
                return None
            return self._import_binding_projection(_runtime_binding_from_row(row))

    def list_runtime_bindings(
        self,
        workspace_id: str,
    ) -> tuple[WorkspaceRuntimeBinding, ...]:
        """Return runtime bindings for a workspace."""

        safe_workspace_id = _normalize_required_text(workspace_id, "workspace_id")
        if safe_workspace_id == DEFAULT_WORKSPACE_ID:
            self._delete_default_runtime_bindings()
            return ()
        try:
            with self.db.connection() as conn:
                rows = conn.execute(
                    """
                    SELECT *
                    FROM workspace_runtime_bindings
                    WHERE workspace_id = ?
                    ORDER BY created_at ASC, binding_id ASC
                    """,
                    (safe_workspace_id,),
                ).fetchall()
        except sqlite3.Error as exc:
            raise WorkspaceRegistryServiceError(_STORAGE_FAILURE_MESSAGE) from exc
        return tuple(
            self._import_binding_projection(_runtime_binding_from_row(row))
            for row in rows
        )

    def read_change_review_consent(self, workspace_id: str) -> ChangeReviewConsent:
        """Read explicit per-workspace Change Review consent and revision.

        Args:
            workspace_id: Workspace identifier.

        Returns:
            Enabled/disabled state with its opaque revision. A missing row is
            disabled with the missing sentinel; storage failure is unavailable.
        """
        safe_workspace_id = _normalize_required_text(workspace_id, "workspace_id")
        try:
            with self.db.connection() as conn:
                return self._read_change_review_consent(conn, safe_workspace_id)
        except sqlite3.Error:
            logger.debug("change_review: workspace consent read unavailable")
            return ChangeReviewConsent(ChangeReviewState.UNAVAILABLE)

    @staticmethod
    def _read_change_review_consent(
        conn: sqlite3.Connection, workspace_id: str
    ) -> ChangeReviewConsent:
        row = conn.execute(
            """
            SELECT enabled, updated_at FROM workspace_change_review
            WHERE workspace_id = ?
            """,
            (workspace_id,),
        ).fetchone()
        if row is None:
            return ChangeReviewConsent(
                ChangeReviewState.DISABLED,
                MISSING_CHANGE_REVIEW_REVISION,
            )
        return ChangeReviewConsent(
            ChangeReviewState.ENABLED
            if bool(row["enabled"])
            else ChangeReviewState.DISABLED,
            str(row["updated_at"]),
        )

    def change_review_enabled(self, workspace_id: str) -> bool:
        """Whether this workspace has explicit enabled Change Review consent."""
        return (
            self.read_change_review_consent(workspace_id).state
            is ChangeReviewState.ENABLED
        )

    def compare_and_set_change_review_consent(
        self,
        workspace_id: str,
        *,
        expected: ChangeReviewConsent,
        enabled: bool,
    ) -> ChangeReviewConsent:
        """Persist consent only when state and opaque revision still match.

        Args:
            workspace_id: Workspace identifier.
            expected: Exact state/revision previously observed by the caller.
            enabled: New explicit consent value.

        Returns:
            The newly committed consent observation.

        Raises:
            ChangeReviewStateConflict: If ``expected`` is stale.
            WorkspaceRegistryServiceError: If the transaction fails.
        """
        safe_workspace_id = _normalize_required_text(workspace_id, "workspace_id")
        new_revision = f"{self._now_factory()}:{uuid4().hex}"
        try:
            with self.db.transaction() as conn:
                row = conn.execute(
                    """
                    SELECT enabled, updated_at FROM workspace_change_review
                    WHERE workspace_id = ?
                    """,
                    (safe_workspace_id,),
                ).fetchone()
                current = (
                    ChangeReviewConsent(
                        ChangeReviewState.DISABLED,
                        MISSING_CHANGE_REVIEW_REVISION,
                    )
                    if row is None
                    else ChangeReviewConsent(
                        ChangeReviewState.ENABLED
                        if bool(row["enabled"])
                        else ChangeReviewState.DISABLED,
                        str(row["updated_at"]),
                    )
                )
                if current != expected:
                    raise ChangeReviewStateConflict(
                        "Change Review state changed; refresh and try again."
                    )
                conn.execute(
                    """
                    INSERT INTO workspace_change_review
                        (workspace_id, enabled, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(workspace_id) DO UPDATE SET
                        enabled = excluded.enabled,
                        updated_at = excluded.updated_at
                    """,
                    (safe_workspace_id, 1 if enabled else 0, new_revision),
                )
        except ChangeReviewStateConflict:
            raise
        except sqlite3.Error as exc:
            raise WorkspaceRegistryServiceError(_STORAGE_FAILURE_MESSAGE) from exc
        return ChangeReviewConsent(
            ChangeReviewState.ENABLED if enabled else ChangeReviewState.DISABLED,
            new_revision,
        )

    def set_change_review_enabled(self, workspace_id: str, enabled: bool) -> None:
        """Unconditionally persist explicit consent for administrative callers.

        Args:
            workspace_id: Workspace identifier.
            enabled: Whether the workspace's roots are tracked.

        Raises:
            WorkspaceRegistryServiceError: If the write fails.
        """
        safe_workspace_id = _normalize_required_text(workspace_id, "workspace_id")
        new_revision = f"{self._now_factory()}:{uuid4().hex}"
        try:
            with self.db.transaction() as conn:
                conn.execute(
                    """
                    INSERT INTO workspace_change_review
                        (workspace_id, enabled, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(workspace_id) DO UPDATE SET
                        enabled = excluded.enabled,
                        updated_at = excluded.updated_at
                    """,
                    (
                        safe_workspace_id,
                        1 if enabled else 0,
                        new_revision,
                    ),
                )
        except sqlite3.Error as exc:
            raise WorkspaceRegistryServiceError(_STORAGE_FAILURE_MESSAGE) from exc

    def get_workspace_scope(self, workspace_id: str) -> RagScope | None:
        """Return a workspace's stored RAG retrieval scope, guarded.

        Reads the ``workspace_rag_scopes`` table -- co-located with the
        workspace registry (this database), not ``ChaChaNotes_DB``, since a
        workspace has no row there to hang metadata off of (design spec
        section 2). Guarded end to end, mirroring
        ``Chat.rag_scope.read_conversation_scope``: a missing row, malformed
        payload JSON, a non-dict payload, or a malformed/forward-versioned
        scope payload (``parse_scope``'s own guards) all fail closed to an
        explicit empty scope. A missing row remains unscoped. An ordinary
        stored zero-item scope still reads as ``None``; only Research's
        explicit-empty encoding and corrupt existing rows narrow retrieval.

        Args:
            workspace_id: Workspace identifier.

        Returns:
            The stored ``RagScope``; ``None`` only when missing, cleared, or
            ordinarily empty. Malformed existing rows return explicit empty.

        Raises:
            WorkspaceRegistryServiceError: If the underlying read fails.
        """

        safe_workspace_id = _normalize_required_text(workspace_id, "workspace_id")
        try:
            with self.db.connection() as conn:
                row = conn.execute(
                    """
                    SELECT payload, updated_at
                    FROM workspace_rag_scopes
                    WHERE workspace_id = ?
                    """,
                    (safe_workspace_id,),
                ).fetchone()
        except sqlite3.Error as exc:
            raise WorkspaceRegistryServiceError(_STORAGE_FAILURE_MESSAGE) from exc
        if row is None:
            return None
        try:
            raw = json.loads(row["payload"])
        except (TypeError, ValueError):
            logger.warning(
                "workspace rag_scope payload malformed for {}; failing closed",
                safe_workspace_id,
            )
            return RagScope(
                items=(),
                updated_at=str(row["updated_at"] or "corrupt"),
                empty_is_scoped=True,
            )
        scope = parse_scope(raw)
        if scope is None:
            safe_stamp = raw.get("updated_at") if isinstance(raw, dict) else None
            return RagScope(
                items=(),
                updated_at=(
                    safe_stamp
                    if isinstance(safe_stamp, str)
                    else str(row["updated_at"] or "corrupt")
                ),
                empty_is_scoped=True,
            )
        if scope is not None and not scope.items and not scope.empty_is_scoped:
            return None
        return scope

    def reconcile_research_source_selection(
        self,
        workspace_id: str,
        *,
        media_id: str,
        desired_selected: bool,
    ) -> RagScope | None:
        """Atomically reconcile one attached Media item into Research scope.

        A missing scope means every workspace source is implicitly selected.
        Selecting another source therefore leaves the row absent, while
        deselecting one materializes all other representable source
        memberships. Existing explicit scopes change only the target Media
        item. Malformed stored state starts from explicit empty so a repair
        cannot widen retrieval.

        Args:
            workspace_id: Workspace owning the source association.
            media_id: Canonical Local Media id already linked as a source.
            desired_selected: Whether that Media item should be desired.

        Returns:
            The persisted explicit scope, or ``None`` when implicit selection
            remains authoritative.

        Raises:
            ValueError: If an identity is invalid or selection is not boolean.
            WorkspaceRegistryServiceError: If the item is not attached or the
                storage update fails.
        """

        safe_workspace_id = _normalize_required_text(workspace_id, "workspace_id")
        safe_media_id = _normalize_required_text(media_id, "media_id")
        if type(desired_selected) is not bool:
            raise ValueError("desired_selected must be a bool")
        try:
            with self.db.transaction(immediate=True) as conn:
                memberships = conn.execute(
                    """
                    SELECT item_type, item_id
                    FROM workspace_memberships
                    WHERE workspace_id = ?
                        AND role = 'source'
                        AND item_type IN ('media', 'note')
                    ORDER BY created_at ASC, item_type ASC, item_id ASC,
                        membership_id ASC
                    """,
                    (safe_workspace_id,),
                ).fetchall()
                if not any(
                    row["item_type"] == "media" and row["item_id"] == safe_media_id
                    for row in memberships
                ):
                    raise WorkspaceRegistryServiceError(
                        "Research source is not attached to this workspace."
                    )

                row = conn.execute(
                    """
                    SELECT payload
                    FROM workspace_rag_scopes
                    WHERE workspace_id = ?
                    """,
                    (safe_workspace_id,),
                ).fetchone()
                if row is None and desired_selected:
                    return None

                if row is None:
                    existing = [
                        ScopeItem(item["item_type"], item["item_id"])
                        for item in memberships
                        if not (
                            item["item_type"] == "media"
                            and item["item_id"] == safe_media_id
                        )
                    ]
                else:
                    try:
                        raw_scope = json.loads(row["payload"])
                    except (TypeError, ValueError):
                        raw_scope = None
                    scope = parse_scope(raw_scope)
                    existing = list(scope.items if scope is not None else ())
                    existing = [
                        item
                        for item in existing
                        if not (
                            item.source_type == "media"
                            and item.source_id == safe_media_id
                        )
                    ]
                    if desired_selected:
                        existing.append(ScopeItem("media", safe_media_id))

                scope = RagScope(
                    items=tuple(existing),
                    updated_at=self._now_factory(),
                    empty_is_scoped=True,
                )
                conn.execute(
                    """
                    INSERT INTO workspace_rag_scopes (
                        workspace_id, payload, updated_at
                    )
                    VALUES (?, ?, ?)
                    ON CONFLICT(workspace_id) DO UPDATE SET
                        payload = excluded.payload,
                        updated_at = excluded.updated_at
                    """,
                    (
                        safe_workspace_id,
                        json.dumps(serialize_scope(scope)),
                        scope.updated_at,
                    ),
                )
                return scope
        except sqlite3.Error as exc:
            raise WorkspaceRegistryServiceError(_STORAGE_FAILURE_MESSAGE) from exc

    def set_workspace_scope(
        self, workspace_id: str, scope: RagScope | None, *,
        require_attached_media: bool = False,
    ) -> None:
        """Persist or clear a workspace's RAG retrieval scope.

        ``scope=None`` deletes the stored row entirely. A zero-item scope
        also normalizes to a delete, mirroring
        ``Chat.rag_scope.write_conversation_scope``'s "save with zero
        selected clears the scope" contract (design spec section 4). Research
        explicitly opts into a distinct zero-item scope with
        ``empty_is_scoped=True``; ordinary Console callers do not.

        Deleting a scope for a workspace id that has none (or that does not
        exist) is a harmless no-op. Setting a non-empty scope for a
        workspace id that does not exist in ``workspace_records`` raises
        ``WorkspaceNotFound`` (enforced by the table's foreign key, mirroring
        ``link_membership``'s existence check).

        Args:
            workspace_id: Workspace identifier.
            scope: The scope to persist, or ``None``/empty to clear it.
            require_attached_media: Require every Research selection to still be
                an attached Media source when the scope is committed.

        Raises:
            WorkspaceNotFound: If ``scope`` is non-empty and ``workspace_id``
                does not reference an existing workspace.
            WorkspaceRegistryServiceError: If the underlying write fails.
        """

        safe_workspace_id = _normalize_required_text(workspace_id, "workspace_id")
        if scope is not None and not scope.items and not scope.empty_is_scoped:
            scope = None
        try:
            with self.db.transaction(immediate=require_attached_media) as conn:
                if require_attached_media and scope is not None and scope.items:
                    desired = [
                        item.source_id for item in scope.items if item.source_type == "media"
                    ]
                    admitted = conn.execute(
                        """SELECT COUNT(*) FROM workspace_memberships
                           WHERE workspace_id = ? AND role = 'source' AND item_type = 'media'
                             AND item_id IN (SELECT value FROM json_each(?))""",
                        (safe_workspace_id, json.dumps(desired)),
                    ).fetchone()[0]
                    if admitted != len(scope.items):
                        raise ValueError("source_ids must use attached canonical Media ids")
                if scope is None:
                    conn.execute(
                        "DELETE FROM workspace_rag_scopes WHERE workspace_id = ?",
                        (safe_workspace_id,),
                    )
                else:
                    payload = json.dumps(serialize_scope(scope))
                    conn.execute(
                        """
                        INSERT INTO workspace_rag_scopes (
                            workspace_id, payload, updated_at
                        )
                        VALUES (?, ?, ?)
                        ON CONFLICT(workspace_id) DO UPDATE SET
                            payload = excluded.payload,
                            updated_at = excluded.updated_at
                        """,
                        (safe_workspace_id, payload, scope.updated_at),
                    )
        except sqlite3.IntegrityError as exc:
            raise WorkspaceNotFound(safe_workspace_id) from exc
        except sqlite3.Error as exc:
            raise WorkspaceRegistryServiceError(_STORAGE_FAILURE_MESSAGE) from exc

    def _delete_default_runtime_bindings(self) -> None:
        """Remove stale runtime bindings from the safe built-in Default workspace."""

        try:
            with self.db.connection() as conn:
                has_bindings = (
                    conn.execute(
                        """
                        SELECT 1
                        FROM workspace_runtime_bindings
                        WHERE workspace_id = ?
                        LIMIT 1
                        """,
                        (DEFAULT_WORKSPACE_ID,),
                    ).fetchone()
                    is not None
                )

            if not has_bindings:
                return

            with self.db.transaction() as conn:
                conn.execute(
                    """
                    DELETE FROM workspace_runtime_bindings
                    WHERE workspace_id = ?
                    """,
                    (DEFAULT_WORKSPACE_ID,),
                )
        except sqlite3.Error as exc:
            raise WorkspaceRegistryServiceError(_STORAGE_FAILURE_MESSAGE) from exc
        # A binding row changed, so generation-keyed display-read caches
        # (TASK-22201) must revalidate; only reached when rows were deleted.
        self._bump_mutation_generation()

    def _restore_default_workspace(self) -> None:
        """Restore the built-in Default workspace when it is the only safe active fallback."""

        now = self._now_factory()
        try:
            with self.db.transaction(immediate=True) as conn:
                row = conn.execute(
                    "SELECT * FROM workspace_records WHERE workspace_id = ?",
                    (DEFAULT_WORKSPACE_ID,),
                ).fetchone()
                if row is None or not row["archived"]:
                    return
                record = _workspace_from_row(row)
                cursor = conn.execute(
                    """
                    UPDATE workspace_records
                    SET name = ?,
                        description = ?,
                        authority = ?,
                        sync_status = ?,
                        archived = 0, archived_at = NULL,
                        archive_revision = archive_revision + 1,
                        updated_at = ?
                    WHERE workspace_id = ? AND archived = 1 AND archive_revision = ?
                    """,
                    (
                        DEFAULT_WORKSPACE_NAME,
                        DEFAULT_WORKSPACE_DESCRIPTION,
                        WorkspaceAuthority.LOCAL_ONLY.value,
                        WorkspaceSyncStatus.NOT_CONFIGURED.value,
                        now,
                        DEFAULT_WORKSPACE_ID,
                        record.archive_revision,
                    ),
                )
                if cursor.rowcount != 1:
                    raise WorkspaceArchiveConflict(DEFAULT_WORKSPACE_ID)
        except sqlite3.Error as exc:
            raise WorkspaceRegistryServiceError(_STORAGE_FAILURE_MESSAGE) from exc
        self._bump_mutation_generation()


def _workspace_from_row(row: sqlite3.Row) -> WorkspaceRecord:
    return WorkspaceRecord(
        workspace_id=row["workspace_id"],
        name=row["name"],
        description=row["description"],
        authority=WorkspaceAuthority(row["authority"]),
        sync_status=WorkspaceSyncStatus(row["sync_status"]),
        active=bool(row["active"]),
        archived=bool(row["archived"]),
        archived_at=row["archived_at"],
        archive_revision=row["archive_revision"],
        assistant_defaults=_assistant_defaults_from_json(row["assistant_defaults"]),
        assistant_defaults_explicit_none=bool(row["assistant_defaults_explicit_none"]),
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def write_source_order(
    conn: sqlite3.Connection, workspace_id: str, ordered_ids: Sequence[str]
) -> None:
    """Set native Research positions inside the transaction that checked membership."""
    conn.executemany(
        """INSERT INTO research_source_positions(workspace_id,membership_id,position)
           VALUES(?,?,?) ON CONFLICT(membership_id) DO UPDATE SET position=excluded.position""",
        (
            (workspace_id, membership_id, position)
            for position, membership_id in enumerate(ordered_ids)
        ),
    )


def _runtime_binding_from_row(row: sqlite3.Row) -> WorkspaceRuntimeBinding:
    metadata = _metadata_from_json(row["metadata_json"], binding_id=row["binding_id"])
    return WorkspaceRuntimeBinding(
        workspace_id=row["workspace_id"],
        binding_id=row["binding_id"],
        binding_kind=RuntimeBindingKind(row["binding_kind"]),
        label=row["label"],
        locator=row["locator"],
        status=RuntimeBindingStatus(row["status"]),
        metadata=metadata,
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _metadata_to_json(metadata: dict[str, object]) -> str:
    try:
        return json.dumps(metadata, sort_keys=True)
    except (TypeError, ValueError) as exc:
        raise WorkspaceRegistryServiceError(
            "Runtime binding metadata must be JSON-serializable."
        ) from exc


def _metadata_from_json(value: str, *, binding_id: str) -> dict[str, object]:
    try:
        decoded = json.loads(value or "{}")
    except json.JSONDecodeError:
        logger.warning(
            "Invalid workspace runtime binding metadata JSON; using empty metadata",
            binding_id=binding_id,
        )
        return {}
    return decoded if isinstance(decoded, dict) else {}


def _assistant_defaults_to_json(
    defaults: WorkspaceAssistantDefaults | None,
) -> str | None:
    if defaults is None:
        return None
    try:
        return json.dumps(
            {
                "assistant_kind": defaults.assistant_kind,
                "assistant_id": defaults.assistant_id,
                "persona_memory_mode": defaults.persona_memory_mode,
                "voice": None,
                "style": None,
                "tool_policy_profile_id": defaults.tool_policy_profile_id,
            },
            sort_keys=True,
        )
    except (TypeError, ValueError) as exc:
        raise WorkspaceRegistryServiceError(
            f"assistant_defaults not serializable: {exc}"
        )


def _assistant_defaults_from_json(value: Any) -> WorkspaceAssistantDefaults | None:
    if not value:
        return None
    try:
        payload = json.loads(value)
        if not isinstance(payload, dict):
            raise ValueError("not a dict")
        return WorkspaceAssistantDefaults(
            assistant_kind=str(payload.get("assistant_kind") or "persona"),
            assistant_id=str(payload.get("assistant_id") or ""),
            persona_memory_mode=str(payload.get("persona_memory_mode") or "read_only"),
            tool_policy_profile_id=payload.get("tool_policy_profile_id"),
        )
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        # TASK-39060: constant message; the forwarder appends the class.
        logger.bind(exception_type=type(exc).__name__).warning(
            "Ignoring malformed workspace assistant_defaults"
        )
        return None


def _normalize_required_text(value: str, field_name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be text")
    normalized = value.strip()
    if not normalized:
        raise ValueError(f"{field_name} is required")
    return normalized


def next_local_workspace_identity(
    registry_service: LocalWorkspaceRegistryService,
) -> tuple[str, str]:
    """Return a collision-free local workspace id and display name.

    Scans the registry for existing workspace ids and names, then returns the
    first ``workspace-local-<n>`` / ``Workspace <n>`` pair that is not already
    in use. The helper is shared between Library and Console so both create
    local workspaces with the same naming scheme.

    Args:
        registry_service: The local workspace registry to check for collisions.

    Returns:
        A tuple of ``(workspace_id, workspace_name)``.
    """
    existing_workspaces = tuple(registry_service.list_workspaces(include_archived=True))
    existing_ids = {workspace.workspace_id for workspace in existing_workspaces}
    existing_names = {workspace.name for workspace in existing_workspaces}
    index = 1
    while True:
        workspace_id = f"workspace-local-{index}"
        workspace_name = f"Workspace {index}"
        if workspace_id not in existing_ids and workspace_name not in existing_names:
            return workspace_id, workspace_name
        index += 1


# Definition-time originals for the finite stock run-log availability read.
_RUN_LOG_PROBE_SOURCE = (
    globals(),
    __file__,
    __spec__,
    getattr(__spec__, "origin", None),
    (
        (globals(), "LocalWorkspaceRegistryService", LocalWorkspaceRegistryService),
        (globals(), "WorkspaceDB", WorkspaceDB),
        *(
            (
                LocalWorkspaceRegistryService,
                name,
                vars(LocalWorkspaceRegistryService)[name],
            )
            for name in (
                "__init__",
                "get_active_workspace",
                "list_folder_bindings",
                "list_runtime_bindings",
            )
        ),
        *(
            (globals(), name, globals()[name])
            for name in (
                "_workspace_from_row",
                "_runtime_binding_from_row",
                "_filesystem_binding_missing",
                "_assistant_defaults_from_json",
                "_metadata_from_json",
            )
        ),
    ),
    tuple(
        (
            function,
            function.__code__,
            function.__globals__,
            function.__defaults__,
            function.__kwdefaults__,
            tuple((function.__kwdefaults__ or {}).items()),
            function.__closure__,
            tuple((cell, cell.cell_contents) for cell in function.__closure__ or ()),
            vars(function).get("__wrapped__"),
        )
        for _owner, _name, descriptor in (
            (globals(), "LocalWorkspaceRegistryService", LocalWorkspaceRegistryService),
            (globals(), "WorkspaceDB", WorkspaceDB),
            *(
                (
                    LocalWorkspaceRegistryService,
                    name,
                    vars(LocalWorkspaceRegistryService)[name],
                )
                for name in (
                    "__init__",
                    "get_active_workspace",
                    "list_folder_bindings",
                    "list_runtime_bindings",
                )
            ),
            *(
                (globals(), name, globals()[name])
                for name in (
                    "_workspace_from_row",
                    "_runtime_binding_from_row",
                    "_filesystem_binding_missing",
                    "_assistant_defaults_from_json",
                    "_metadata_from_json",
                )
            ),
        )
        if callable(descriptor) or isinstance(descriptor, (staticmethod, classmethod))
        for outer in (
            descriptor.__func__
            if isinstance(descriptor, (staticmethod, classmethod))
            else descriptor,
        )
        if hasattr(outer, "__code__")
        for function in (
            outer,
            *((outer.__wrapped__,) if hasattr(outer, "__wrapped__") else ()),
            *(
                (outer.__wrapped__.__wrapped__,)
                if hasattr(outer, "__wrapped__")
                and hasattr(outer.__wrapped__, "__wrapped__")
                else ()
            ),
        )
    ),
)


_HOOK_WORKSPACE_READERS = tuple(
    (
        LocalWorkspaceRegistryService,
        name,
        function,
        function.__code__,
        function.__defaults__,
        function.__kwdefaults__,
        function.__closure__,
    )
    for name in ('get_workspace', 'read_change_review_consent')
    for function in (getattr(LocalWorkspaceRegistryService, name),)
)


_DEFAULT_BINDING_DISPLAY_MISSING = object()


def _stock_default_bindings_are_empty(
    service: object,
    workspace_id: object,
    source: tuple,
) -> bool:
    """Qualify only the immutable stock Default policy for disposable display."""
    try:
        if (
            source is not _DEFAULT_BINDING_DISPLAY_SOURCE
            or type(workspace_id) is not str
        ):
            return False
        namespace, path, spec, origin, bindings, descriptors, functions = source
        module = sys.modules.get(namespace.get("__name__"))
        if (
            type(module) is not ModuleType
            or vars(module) is not namespace
            or namespace.get("__file__") != path
            or namespace.get("__spec__") is not spec
            or getattr(spec, "origin", None) != origin
            or any(namespace.get(name) is not value for name, value in bindings)
        ):
            return False
        if (
            type(service) is not LocalWorkspaceRegistryService
            or workspace_id != DEFAULT_WORKSPACE_ID
        ):
            return False
        if any(
            inspect.getattr_static(owner, name, _DEFAULT_BINDING_DISPLAY_MISSING)
            is not value
            for owner, name, value in descriptors
        ):
            return False
        for (
            function,
            code,
            defining,
            defaults,
            keywords,
            items,
            closure,
            cells,
            wrapped,
        ) in functions:
            if (
                function.__code__ is not code
                or function.__globals__ is not defining
                or function.__defaults__ is not defaults
                or function.__kwdefaults__ is not keywords
                or len(function.__kwdefaults__ or {}) != len(items)
                or any(
                    (function.__kwdefaults__ or {}).get(key) is not value
                    for key, value in items
                )
                or function.__closure__ is not closure
                or any(cell.cell_contents is not value for cell, value in cells)
                or vars(function).get("__wrapped__") is not wrapped
            ):
                return False
        fields = vars(service)
        if type(fields) is not dict or any(
            name in fields
            for owner, name, _value in descriptors
            if owner is LocalWorkspaceRegistryService and name != "db"
        ):
            return False
        database = fields.get("db")
        return (
            type(database) is WorkspaceDB
            and inspect.getattr_static(database, "is_memory_db", None) is False
        )
    except (AttributeError, TypeError, ValueError):
        return False


# Producer-owned originals survive custom changes installed before UI import.
_DEFAULT_BINDING_DISPLAY_SOURCE = (
    globals(),
    __file__,
    __spec__,
    getattr(__spec__, "origin", None),
    tuple(
        (name, globals()[name])
        for name in (
            "LocalWorkspaceRegistryService",
            "WorkspaceDB",
            "DEFAULT_WORKSPACE_ID",
            "_normalize_required_text",
            "_stock_default_bindings_are_empty",
            "_DEFAULT_BINDING_DISPLAY_MISSING",
        )
    ),
    tuple(
        (
            owner,
            name,
            inspect.getattr_static(owner, name, _DEFAULT_BINDING_DISPLAY_MISSING),
        )
        for owner, names in (
            (
                LocalWorkspaceRegistryService,
                (
                    "__getattribute__",
                    "__getattr__",
                    "__dict__",
                    "db",
                    "list_runtime_bindings",
                    "list_folder_bindings",
                    "_delete_default_runtime_bindings",
                ),
            ),
            (
                WorkspaceDB,
                ("__getattribute__", "__getattr__", "__dict__", "is_memory_db"),
            ),
        )
        for name in names
    ),
    tuple(
        (
            function,
            function.__code__,
            function.__globals__,
            function.__defaults__,
            function.__kwdefaults__,
            tuple((function.__kwdefaults__ or {}).items()),
            function.__closure__,
            tuple((cell, cell.cell_contents) for cell in function.__closure__ or ()),
            vars(function).get("__wrapped__"),
        )
        for outer in (
            _normalize_required_text,
            _stock_default_bindings_are_empty,
            LocalWorkspaceRegistryService.list_runtime_bindings,
            LocalWorkspaceRegistryService.list_folder_bindings,
            LocalWorkspaceRegistryService._delete_default_runtime_bindings,
        )
        for function in (
            outer,
            *((outer.__wrapped__,) if hasattr(outer, "__wrapped__") else ()),
            *(
                (outer.__wrapped__.__wrapped__,)
                if hasattr(outer, "__wrapped__")
                and hasattr(outer.__wrapped__, "__wrapped__")
                else ()
            ),
        )
    ),
)
_DEFAULT_BINDING_DISPLAY_POLICY = (
    _stock_default_bindings_are_empty,
    _stock_default_bindings_are_empty.__code__,
    _DEFAULT_BINDING_DISPLAY_SOURCE,
)


def _default_binding_display_current(
    service: object,
    workspace_id: object,
    policy: tuple = _DEFAULT_BINDING_DISPLAY_POLICY,
) -> bool:
    """Retain the definition-owned policy even before a display module imports."""
    if _DEFAULT_BINDING_DISPLAY_POLICY is not policy:
        return False
    checker, code, source = policy
    return checker.__code__ is code and checker(service, workspace_id, source)


_DEFAULT_BINDING_DISPLAY_CHECK = (
    _default_binding_display_current,
    _default_binding_display_current.__code__,
    _default_binding_display_current.__defaults__,
    _default_binding_display_current.__kwdefaults__,
)


_NATIVE_ORDINARY_REVIEW_READS = tuple(
    (
        name,
        getattr(LocalWorkspaceRegistryService, name),
        getattr(LocalWorkspaceRegistryService, name).__code__,
    )
    for name in ("read_change_review_consent", "list_folder_bindings")
)
