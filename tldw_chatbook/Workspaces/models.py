"""Workspace operating-context domain models."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import TYPE_CHECKING, Any, Mapping, NamedTuple

if TYPE_CHECKING:
    import sqlite3

    from tldw_chatbook.DB.Workspace_DB import WorkspaceDB

    from .change_turn_tracker import TurnHandle
    from .output_membership import OutputCopyProvenance
    from .workspace_output_store import WorkspaceOutputMemberships


class WorkspaceAuthority(str, Enum):
    """Source of authority for a workspace record."""

    LOCAL_ONLY = "local-only"
    SERVER_BACKED = "server-backed"
    SYNCING_TO_SERVER = "syncing-to-server"
    SYNCING_FROM_SERVER = "syncing-from-server"
    CONFLICT = "conflict"
    DETACHED = "detached"
    REMOTE_ONLY = "remote-only"
    RUNTIME_MISSING = "runtime-missing"


class WorkspaceSyncStatus(str, Enum):
    """Current local/server sync state for a workspace."""

    NOT_CONFIGURED = "not-configured"
    READY = "ready"
    SYNCING = "syncing"
    BLOCKED = "blocked"
    CONFLICT = "conflict"


class WorkspaceTransferPolicy(str, Enum):
    """How an item should move during an explicit handoff."""

    COPY = "copy"
    REFERENCE = "reference"
    METADATA_ONLY = "metadata-only"
    LOCAL_ONLY = "local-only"


class RuntimeBindingKind(str, Enum):
    """Runtime resource type attached to a workspace."""

    LOCAL_FILESYSTEM = "local-filesystem"
    # SSH remote directory bound with LOCAL_FILESYSTEM-style agent
    # semantics (same tools, admission, consent flows). A distinct kind —
    # not the reserved REMOTE_RUNTIME, which means "the agent *runtime*
    # executes remotely" (future VM/container runtimes). Spec:
    # ``Docs/superpowers/specs/2026-09-24-ssh-remote-workspace-bindings-design.md``
    # ("Binding model & data layer"); no schema migration — the registry
    # stores ``binding_kind`` as text.
    SSH_FILESYSTEM = "ssh-filesystem"
    GIT_WORKTREE = "git-worktree"
    CONTAINER = "container"
    VM = "vm"
    REMOTE_RUNTIME = "remote-runtime"
    ACP_SESSION = "acp-session"


class RuntimeBindingStatus(str, Enum):
    """Readiness state for a runtime binding."""

    READY = "ready"
    MISSING = "missing"
    INSPECT_ONLY = "inspect-only"
    BLOCKED = "blocked"


class WorkspaceOperation(str, Enum):
    """Workspace-sensitive operations used by eligibility checks."""

    BROWSE = "browse"
    SEARCH = "search"
    OPEN = "open"
    EDIT = "edit"
    STAGE_IN_CONSOLE = "stage_in_console"
    RAG_GROUND = "rag_ground"
    AGENT_MANIPULATE = "agent_manipulate"
    TOOL_USE = "tool_use"


#: Secret-looking key fragments dropped from persisted binding metadata.
#: Kept in step with ``MCP/redaction._SECRET_KEY_RE``, the shared policy for
#: the same question (TASK-32901): these three were missing here while
#: ``private_key`` was missing there. Matching is substring-of-normalized, so
#: ``bearer`` also covers ``bearer_token`` and ``passwd`` covers ``db_passwd``.
#: This scrubber deliberately *drops* the key rather than storing ``"***"``.
_SECRET_METADATA_PARTS = (
    "api_key",
    "apikey",
    "authorization",
    "bearer",
    "credential",
    "passwd",
    "password",
    "private_key",
    "secret",
    "token",
)

DEFAULT_WORKSPACE_ID = "workspace-default"
DEFAULT_WORKSPACE_NAME = "Default"
DEFAULT_WORKSPACE_DESCRIPTION = (
    "Built-in local chat workspace. Filesystem and runtime bindings are disabled "
    "until the user creates an explicit workspace."
)

WORKSPACE_ASSISTANT_KINDS = ("persona",)
WORKSPACE_PERSONA_MEMORY_MODES = ("read_only", "read_write")


def registry_now_iso() -> str:
    """Return the workspace registry's stored UTC timestamp shape.

    Deliberately NOT ``Utils.timestamps.utc_now_iso``: this returns the
    aware-offset ``...+00:00`` form already committed to ``workspaces`` and
    ``workspace_memberships``, while the canonical helper returns a
    fixed-width millisecond ``Z``. The two used to share a name here, so
    adopting the canonical one looked like an import fix while silently
    writing a second shape into a lexically-ordered column (TASK-32901).
    Switching shapes requires a read-side migration, not a rename.

    Returns:
        The current instant as an aware UTC ISO-8601 string carrying an
        explicit ``+00:00`` offset (``"2026-09-22T21:04:05.123456+00:00"``),
        at microsecond precision -- not the canonical fixed-width millisecond
        ``Z`` form.
    """

    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class WorkspaceAssistantDefaults:
    """Reference-backed default assistant for a workspace (server contract shape)."""

    assistant_kind: str = "persona"
    assistant_id: str = ""
    persona_memory_mode: str = "read_only"
    voice: None = None
    style: None = None
    tool_policy_profile_id: str | None = None

    def __post_init__(self) -> None:
        if self.assistant_kind not in WORKSPACE_ASSISTANT_KINDS:
            raise ValueError(f"unsupported assistant_kind: {self.assistant_kind!r}")
        if self.persona_memory_mode not in WORKSPACE_PERSONA_MEMORY_MODES:
            raise ValueError(
                f"invalid persona_memory_mode: {self.persona_memory_mode!r}"
            )
        if not _required_text(self.assistant_id, "assistant_id"):
            raise ValueError("assistant_id must be a non-empty string")
        if self.voice is not None or self.style is not None:
            raise ValueError("voice/style are reserved and must be null")


@dataclass(frozen=True)
class WorkspaceRecord:
    """One user-visible workspace."""

    workspace_id: str
    name: str
    description: str = ""
    authority: WorkspaceAuthority | str = WorkspaceAuthority.LOCAL_ONLY
    sync_status: WorkspaceSyncStatus | str = WorkspaceSyncStatus.NOT_CONFIGURED
    active: bool = False
    archived: bool = False
    assistant_defaults: WorkspaceAssistantDefaults | None = None
    assistant_defaults_explicit_none: bool = False
    created_at: str = field(default_factory=registry_now_iso)
    updated_at: str = field(default_factory=registry_now_iso)
    archived_at: str | None = None
    archive_revision: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "workspace_id", _required_text(self.workspace_id, "workspace_id")
        )
        object.__setattr__(self, "name", _required_text(self.name, "name"))
        object.__setattr__(self, "description", _optional_text(self.description))
        object.__setattr__(
            self,
            "authority",
            _coerce_enum(self.authority, WorkspaceAuthority, "authority"),
        )
        object.__setattr__(
            self,
            "sync_status",
            _coerce_enum(self.sync_status, WorkspaceSyncStatus, "sync_status"),
        )


@dataclass(frozen=True)
class WorkspaceMembership:
    """Association between a visible item and a workspace."""

    workspace_id: str
    item_type: str
    item_id: str
    role: str = "source"
    transfer_policy: WorkspaceTransferPolicy | str = WorkspaceTransferPolicy.REFERENCE
    title: str = ""
    created_at: str = field(default_factory=registry_now_iso)
    membership_id: str | None = None
    metadata: Mapping[str, object] = field(default_factory=dict, repr=False)
    updated_at: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "workspace_id", _required_text(self.workspace_id, "workspace_id")
        )
        object.__setattr__(
            self, "item_type", _required_text(self.item_type, "item_type")
        )
        object.__setattr__(self, "item_id", _required_text(self.item_id, "item_id"))
        object.__setattr__(self, "role", _required_text(self.role, "role"))
        object.__setattr__(self, "title", _optional_text(self.title))
        if isinstance(self.metadata, Mapping) and not self.metadata:
            metadata = {}
        else:
            from .output_membership import output_membership_metadata

            metadata = output_membership_metadata(self.metadata, self.role)
        object.__setattr__(self, "metadata", metadata)
        if self.updated_at is not None:
            if self.role != "output":
                raise ValueError(
                    "Only output memberships include a provenance update timestamp"
                )
            object.__setattr__(
                self, "updated_at", _required_text(self.updated_at, "updated_at")
            )
        object.__setattr__(
            self,
            "transfer_policy",
            _coerce_enum(
                self.transfer_policy, WorkspaceTransferPolicy, "transfer_policy"
            ),
        )
        if self.membership_id is not None:
            object.__setattr__(
                self,
                "membership_id",
                _required_text(self.membership_id, "membership_id"),
            )


def _membership_from_row(row: sqlite3.Row) -> WorkspaceMembership:
    # Here, not beside the output store: every Console send reads memberships, and
    # that module must not load on the UI loop (``console_first_send_modules``).
    return WorkspaceMembership(
        membership_id=row["membership_id"],
        workspace_id=row["workspace_id"],
        item_type=row["item_type"],
        item_id=row["item_id"],
        role=row["role"],
        transfer_policy=WorkspaceTransferPolicy(row["transfer_policy"]),
        title=row["title"],
        created_at=row["created_at"],
        metadata=json.loads(row["metadata_json"])
        if row["metadata_json"] is not None
        else {},
        updated_at=row["updated_at"],
    )


class _WorkspaceOutputMembershipAccess:
    """Expose output operations to the registry without loading their store at boot."""

    if TYPE_CHECKING:
        db: WorkspaceDB
        _now_factory: Callable[[], str]
        _bump_mutation_generation: Callable[[], None]

    def _output_memberships(self) -> WorkspaceOutputMemberships:
        from .workspace_output_store import WorkspaceOutputMemberships

        return WorkspaceOutputMemberships(
            self.db, self._now_factory, self._bump_mutation_generation
        )

    def upsert_membership_metadata(
        self,
        membership: WorkspaceMembership,
        *,
        expected_updated_at: str | None = None,
    ) -> WorkspaceMembership:
        return self._output_memberships().upsert_membership_metadata(
            membership, expected_updated_at=expected_updated_at
        )

    def list_workspace_artifact_copy_proofs(
        self, workspace_id: str, *, owner_id: str | None = None
    ) -> dict[tuple[str, str], tuple[int, OutputCopyProvenance]]:
        return self._output_memberships().list_workspace_artifact_copy_proofs(
            workspace_id, owner_id=owner_id
        )

    def list_workspace_output_memberships(
        self,
        workspace_id: str,
        *,
        limit: int = 20,
        offset: int = 0,
        operation_id: str | None = None,
        copied_owner_ids: tuple[str, ...] = (),
    ) -> tuple[tuple[WorkspaceMembership, ...], int]:
        return self._output_memberships().list_workspace_output_memberships(
            workspace_id,
            limit=limit,
            offset=offset,
            operation_id=operation_id,
            copied_owner_ids=copied_owner_ids,
        )


@dataclass(frozen=True)
class WorkspaceRuntimeBinding:
    """Runtime resource associated with a workspace."""

    workspace_id: str
    binding_id: str
    binding_kind: RuntimeBindingKind | str
    label: str
    locator: str
    status: RuntimeBindingStatus | str = RuntimeBindingStatus.INSPECT_ONLY
    metadata: Mapping[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=registry_now_iso)
    updated_at: str = field(default_factory=registry_now_iso)

    # Projection-only native hold; never persisted by save_runtime_binding.
    import_review_required: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "workspace_id", _required_text(self.workspace_id, "workspace_id")
        )
        object.__setattr__(
            self, "binding_id", _required_text(self.binding_id, "binding_id")
        )
        object.__setattr__(self, "label", _required_text(self.label, "label"))
        object.__setattr__(self, "locator", _required_text(self.locator, "locator"))
        object.__setattr__(
            self,
            "binding_kind",
            _coerce_enum(self.binding_kind, RuntimeBindingKind, "binding_kind"),
        )
        object.__setattr__(
            self,
            "status",
            _coerce_enum(self.status, RuntimeBindingStatus, "status"),
        )
        object.__setattr__(self, "metadata", scrub_secret_metadata(dict(self.metadata)))


class BindingExclusion(NamedTuple):
    """One user-managed path excluded from agent access under a binding.

    ``path`` is binding-relative POSIX text; ``kind`` is display metadata
    only — enforcement always matches the path itself and everything under
    it (a file has nothing under it).
    """

    path: str
    kind: str  # "file" | "directory"
    added_at: str


@dataclass(frozen=True)
class ResearchQuickNoteReceipt:
    """Payload-free durable intent for one Local Quick Note mutation."""

    receipt_id: str
    workspace_id: str
    local_user_id: str
    operation_token: str
    operation_kind: str
    canonical_note_id: str
    expected_version: int | None
    owner_proof: str
    lease_token: str
    lease_expires_at: str
    abandon_after: str
    state: str = "pending"
    revision: int = 1
    failure_count: int = 0
    next_retry_at: str = field(default_factory=registry_now_iso)
    blocked_reason_code: str = ""
    created_at: str = field(default_factory=registry_now_iso)
    updated_at: str = field(default_factory=registry_now_iso)
    data_source: str = "local"
    server_profile_id: str = ""
    principal_id: str = ""

    def __post_init__(self) -> None:
        for field_name in (
            "receipt_id",
            "workspace_id",
            "local_user_id",
            "operation_token",
            "canonical_note_id",
            "owner_proof",
            "lease_token",
            "lease_expires_at",
            "abandon_after",
            "next_retry_at",
            "created_at",
            "updated_at",
        ):
            object.__setattr__(
                self, field_name, _required_text(getattr(self, field_name), field_name)
            )
        if self.data_source != "local":
            raise ValueError("data_source is invalid")
        if self.server_profile_id or self.principal_id:
            raise ValueError("Local receipt server identity must be empty")
        if len(self.owner_proof) < 32 or len(self.lease_token) < 32:
            raise ValueError("receipt proof or lease token is invalid")
        if self.operation_kind not in {"create", "delete"}:
            raise ValueError("operation_kind is invalid")
        if self.state not in {
            "pending",
            "owner_committed",
            "projection_committed",
            "blocked",
        }:
            raise ValueError("state is invalid")
        if type(self.revision) is not int or self.revision < 1:
            raise ValueError("revision is invalid")
        if self.state != "pending" and self.revision < 2:
            raise ValueError("state and revision are inconsistent")
        if self.state == "projection_committed" and self.revision < 3:
            raise ValueError("state and revision are inconsistent")
        if type(self.failure_count) is not int or not 0 <= self.failure_count <= 3:
            raise ValueError("failure_count is invalid")
        if self.blocked_reason_code not in {
            "",
            "proof_mismatch",
            "owner_conflict",
            "owner_missing",
            "owner_unavailable",
            "registry_failure",
        }:
            raise ValueError("blocked_reason_code is invalid")
        if self.state == "blocked" and not self.blocked_reason_code:
            raise ValueError("blocked receipt requires a reason")
        if self.operation_kind == "create":
            if self.expected_version is not None:
                raise ValueError("create receipt cannot have expected_version")
        elif type(self.expected_version) is not int or self.expected_version < 1:
            raise ValueError("delete receipt requires expected_version")


@dataclass(frozen=True)
class WorkspaceEligibility:
    """Decision for a workspace-sensitive item operation."""

    visible: bool
    active_context_eligible: bool
    reason_code: str
    recovery_copy: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "reason_code", _required_text(self.reason_code, "reason_code")
        )
        object.__setattr__(self, "recovery_copy", _optional_text(self.recovery_copy))


def scrub_secret_metadata(value: Mapping[str, Any]) -> dict[str, Any]:
    """Return metadata with secret-looking keys removed recursively."""

    scrubbed: dict[str, Any] = {}
    for key, item in value.items():
        if _is_secret_metadata_key(str(key)):
            continue
        scrubbed[str(key)] = _scrub_metadata_value(item)
    return scrubbed


def _scrub_metadata_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return scrub_secret_metadata(value)
    if isinstance(value, list):
        return [_scrub_metadata_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_scrub_metadata_value(item) for item in value)
    return value


def _is_secret_metadata_key(key: str) -> bool:
    key_normalized = _normalize_metadata_key(key)
    return any(
        _normalize_metadata_key(part) in key_normalized
        for part in _SECRET_METADATA_PARTS
    )


def _normalize_metadata_key(key: str) -> str:
    return "".join(character for character in key.lower() if character.isalnum())


def _required_text(value: str, field_name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be text")
    normalized = value.strip()
    if not normalized:
        raise ValueError(f"{field_name} is required")
    return normalized


def _optional_text(value: str | None) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError("text value must be text")
    return value.strip()


def _coerce_enum(value: Any, enum_type: type[Enum], field_name: str) -> Any:
    try:
        return value if isinstance(value, enum_type) else enum_type(value)
    except ValueError as exc:
        raise ValueError(f"{field_name} is invalid") from exc


class ChangeReviewCompletion(Enum):
    """Original terminal disposition; physical idle never implies publication."""

    PENDING = "pending"
    OBSERVED = "observed"
    UNADMITTED = "unadmitted"
    PUBLISHED = "published"
    DISCLOSED_FAILURE = "disclosed_failure"
    CANCELLED = "cancelled"
    UNRESOLVED = "unresolved"


@dataclass
class _Completion:
    disposition: ChangeReviewCompletion = ChangeReviewCompletion.PENDING
    ticket: object = None
    admission_error: str = ""


@dataclass(frozen=True)
class ChangeReviewReservation:
    """Caller-facing handle for one admitted root-ordered window."""

    id: str
    roots: tuple[str, ...]
    _handle: TurnHandle
    _admission_error: str = ""
    _publication_reserved: bool = False
    _terminal_lock: threading.Lock = field(
        default_factory=threading.Lock,
        compare=False,
        repr=False,
    )
    _terminal_claimed: threading.Event = field(
        default_factory=threading.Event,
        compare=False,
        repr=False,
    )

    _completion: _Completion = field(
        default_factory=_Completion, compare=False, repr=False
    )
    _baseline_completion: _Completion = field(
        default_factory=_Completion, compare=False, repr=False
    )
    _on_unadmitted: Callable[[], None] | None = field(
        default=None, compare=False, repr=False
    )
    _notice_sent: threading.Event = field(
        default_factory=threading.Event, compare=False, repr=False
    )

    @property
    def admission_error(self) -> str:
        return self._admission_error or self._completion.admission_error

    def notify_unadmitted(self) -> None:
        """Disclose once to the captured display target, outside native locks."""
        if not self.admission_error:
            return
        with self._terminal_lock:
            if self._notice_sent.is_set() or self._on_unadmitted is None:
                return
            self._notice_sent.set()
        try:
            self._on_unadmitted()
        except Exception:  # noqa: BLE001, S110 - vanished display cannot stop drain
            pass

    @property
    def completion(self) -> ChangeReviewCompletion:
        if (
            self._completion.ticket is not None
            and not self._completion.ticket.retired.is_set()
        ):
            return ChangeReviewCompletion.PENDING
        if self.admission_error:
            return ChangeReviewCompletion.UNADMITTED
        return self._completion.disposition

    @property
    def baseline_completion(self) -> ChangeReviewCompletion:
        """Actual read handoff; the legacy bounded-wait event is not drain proof."""
        if self._admission_error:
            return ChangeReviewCompletion.UNADMITTED
        result = self._baseline_completion
        if result.ticket is not None and not result.ticket.retired.is_set():
            return ChangeReviewCompletion.PENDING
        return result.disposition

    def await_baseline(self, timeout: float = 120.0) -> bool:
        return self._handle.await_baseline(timeout)

    @property
    def baseline_ready(self) -> bool:
        return self._handle._baseline_ready.is_set()

    def _claim_terminal(self) -> bool:
        """Claim the caller-owned terminal path exactly once."""
        with self._terminal_lock:
            if self._terminal_claimed.is_set():
                return False
            self._terminal_claimed.set()
            return True


def _quick_note_receipt_from_row(row: sqlite3.Row) -> ResearchQuickNoteReceipt:
    return ResearchQuickNoteReceipt(
        receipt_id=row["receipt_id"],
        data_source=row["data_source"],
        server_profile_id=row["server_profile_id"],
        principal_id=row["principal_id"],
        workspace_id=row["workspace_id"],
        local_user_id=row["local_user_id"],
        operation_token=row["operation_token"],
        operation_kind=row["operation_kind"],
        canonical_note_id=row["canonical_note_id"],
        owner_proof=row["owner_proof"],
        lease_token=row["lease_token"],
        lease_expires_at=row["lease_expires_at"],
        abandon_after=row["abandon_after"],
        expected_version=row["expected_version"],
        state=row["state"],
        revision=int(row["revision"]),
        failure_count=int(row["failure_count"]),
        next_retry_at=row["next_retry_at"],
        blocked_reason_code=row["blocked_reason_code"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )
