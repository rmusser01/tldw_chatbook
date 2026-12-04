"""Immutable, content-free identities for validated purge control receipts.

A receipt is integrity evidence, not permission to destroy content. Destruction
requires the later committed-journal boundary and owning cleanup services.
"""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import asdict, dataclass, field, fields
from datetime import UTC, datetime, timedelta
from pathlib import Path

from tldw_profile_core.canonical import canonical_json_bytes

from .runtime_policy import GLOBAL_POLICY_ID

_MAX_DISPATCH_RECORDS = 256


def _control_text(value: str, *, maximum: int = 512) -> None:
    if type(value) is not str or not value.strip() or len(value) > maximum:
        raise ValueError("personal_context_purge_binding_invalid")


def _control_integer(value: int, *, minimum: int) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError("personal_context_purge_integer_invalid")


@dataclass(frozen=True, slots=True)
class PersonalContextOwner:
    """Canonical installation owner, independent of the selected HTTP peer."""

    canonical_db_path: str
    profile_id: str

    def __post_init__(self) -> None:
        _control_text(self.canonical_db_path, maximum=4096)
        _control_text(self.profile_id)
        if self.canonical_db_path == ":memory:":
            raise ValueError("personal_context_purge_owner_not_durable")
        object.__setattr__(
            self,
            "canonical_db_path",
            str(Path(self.canonical_db_path).expanduser().resolve()),
        )


@dataclass(frozen=True, slots=True)
class PersonalContextDispatchPolicy:
    """Exact peer-local revisions selected by an authorized automatic read."""

    revisions: tuple[tuple[str, str | None], ...] = field(repr=False)
    workspace_binding: tuple[str, str] | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if type(self.revisions) is not tuple or len(self.revisions) not in (2, 3):
            raise ValueError("personal_context_dispatch_policy_invalid")
        for entry in self.revisions:
            if type(entry) is not tuple or len(entry) != 2:
                raise ValueError("personal_context_dispatch_policy_invalid")
            scope_id, version_id = entry
            _control_text(scope_id)
            if version_id is not None:
                _control_text(version_id)
        if (
            self.revisions[0][0] != GLOBAL_POLICY_ID
            or self.revisions[0][1] is None
            or len({entry[0] for entry in self.revisions}) != len(self.revisions)
        ):
            raise ValueError("personal_context_dispatch_policy_invalid")
        binding = self.workspace_binding
        if binding is None:
            if len(self.revisions) != 2:
                raise ValueError("personal_context_dispatch_binding_missing")
            return
        if (
            type(binding) is not tuple
            or len(binding) != 2
            or len(self.revisions) != 3
            or binding[0] != self.revisions[-1][0]
        ):
            raise ValueError("personal_context_dispatch_binding_invalid")
        _control_text(binding[0])
        _control_text(binding[1])


@dataclass(frozen=True, slots=True)
class PersonalContextDispatchRecord:
    """Content-free identity and retention bound of one serialized record."""

    record_id: str = field(repr=False)
    version_id: str = field(repr=False)
    scope_id: str = field(repr=False)
    expires_at: datetime | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        for value in (self.record_id, self.version_id, self.scope_id):
            _control_text(value)
        expires = self.expires_at
        if expires is not None and (
            type(expires) is not datetime
            or expires.tzinfo is None
            or expires.utcoffset() != timedelta(0)
            or expires.microsecond % 1000
        ):
            raise ValueError("personal_context_dispatch_expiry_invalid")


@dataclass(frozen=True, slots=True)
class PersonalContextDispatchReference:
    """Captured snapshot identity to verify, never a grant of send authority."""

    owner: PersonalContextOwner
    generation: int
    policy: PersonalContextDispatchPolicy | None = field(default=None, repr=False)
    records: tuple[PersonalContextDispatchRecord, ...] | None = field(
        default=None, repr=False
    )
    interview_scope: tuple[str, str, str | None] | None = field(
        default=None, repr=False
    )

    def __post_init__(self) -> None:
        if not isinstance(self.owner, PersonalContextOwner):
            raise TypeError("personal_context_dispatch_owner_invalid")
        _control_integer(self.generation, minimum=0)
        if (
            self.policy is not None
            and type(self.policy) is not PersonalContextDispatchPolicy
        ):
            raise TypeError("personal_context_dispatch_policy_invalid")
        scope = self.interview_scope
        if scope is not None:
            if (
                type(scope) is not tuple
                or len(scope) != 3
                or self.policy is not None
                or self.records is None
            ):
                raise ValueError("personal_context_dispatch_interview_invalid")
            _control_text(scope[0])
            _control_text(scope[1])
            if scope[2] is not None:
                _control_text(scope[2])
        if self.records is not None:
            if (
                type(self.records) is not tuple
                or (
                    self.policy is not None
                    and len(self.records) > _MAX_DISPATCH_RECORDS
                )
                or (self.policy is None and scope is None)
            ):
                raise ValueError("personal_context_dispatch_records_invalid")
            selected_scopes = (
                {scope[0]}
                if scope is not None
                else {scope_id for scope_id, _ in self.policy.revisions[1:]}
            )
            identities = set()
            for record in self.records:
                if type(record) is not PersonalContextDispatchRecord:
                    raise TypeError("personal_context_dispatch_record_invalid")
                if (
                    record.record_id in identities
                    or record.scope_id not in selected_scopes
                ):
                    raise ValueError("personal_context_dispatch_records_invalid")
                identities.add(record.record_id)


def canonical_profile_key_reference(owner: PersonalContextOwner) -> str:
    """Use one canonical installation address for ordinary and recovery custody."""
    return (
        "personal-context:"
        + hashlib.sha256(os.fsencode(owner.canonical_db_path)).hexdigest()
    )


def canonical_memory_key_prefix(owner: PersonalContextOwner) -> str:
    """Namespace volatile named accounts to this exact installation path."""
    digest = hashlib.sha256(os.fsencode(owner.canonical_db_path)).hexdigest()
    return "personal-context:profile_" + digest + "_"


def canonical_key_reference_matches(
    owner: PersonalContextOwner, reference: object, protector_id: object
) -> bool:
    """Check address ownership, independently of any mutable profile pointer."""
    if not isinstance(reference, str) or not isinstance(protector_id, str):
        return False
    if reference == canonical_profile_key_reference(owner):
        return True
    prefix = canonical_memory_key_prefix(owner)
    return (
        protector_id.startswith("profile-key-memory-v1:")
        and reference.startswith(prefix)
        and re.fullmatch(r"[0-9a-f]{32}", reference[len(prefix):]) is not None
    )


def interview_session_key_reference(
    owner: PersonalContextOwner, session_id: str
) -> str:
    """Derive a session address from the fixed owned draft database."""
    _control_text(session_id, maximum=128)
    if "\x00" in session_id:
        raise ValueError("personal_context_purge_custody_invalid")
    path = Path(owner.canonical_db_path).with_name(
        "tldw_chatbook_personal_context_interviews.db"
    )
    return (
        "personal-context-interview:"
        + hashlib.sha256(
            os.fsencode(path) + b"\x00" + session_id.encode("utf-8")
        ).hexdigest()
    )


@dataclass(frozen=True, slots=True)
class PersonalContextPurgeBinding:
    """Exact authenticated link captured separately from the server payload."""

    owner: PersonalContextOwner
    server_profile_id: str
    authority_id: str
    dataset_id: str
    device_id: str
    profile_id: str
    integrity_key_id: str
    key_record_id: str
    authenticated_principal_id: str | None
    linked_generation: int

    def __post_init__(self) -> None:
        if (
            not isinstance(self.owner, PersonalContextOwner)
            or self.owner.profile_id != self.profile_id
        ):
            raise ValueError("personal_context_purge_owner_mismatch")
        for item in fields(self):
            if item.name not in {
                "owner",
                "authenticated_principal_id",
                "linked_generation",
            }:
                _control_text(getattr(self, item.name))
        if self.authenticated_principal_id is not None:
            _control_text(self.authenticated_principal_id)
        _control_integer(self.linked_generation, minimum=0)


@dataclass(frozen=True, slots=True)
class PersonalContextPurgeReceipt:
    """Validated barrier identity; contains neither key bytes nor record bodies."""

    binding: PersonalContextPurgeBinding
    envelope_id: str
    client_envelope_id: str
    server_cursor: int
    purge_generation: int
    publication_batch_id: str
    profile_publication_sequence: int
    batch_ordinal: int
    batch_size: int
    payload_hash: str
    barrier_digest: str
    ack_idempotency_key: str

    def __post_init__(self) -> None:
        if not isinstance(self.binding, PersonalContextPurgeBinding):
            raise TypeError("personal_context_purge_binding_invalid")
        for name in (
            "envelope_id",
            "client_envelope_id",
            "publication_batch_id",
            "ack_idempotency_key",
        ):
            _control_text(getattr(self, name))
        for name in (
            "server_cursor",
            "purge_generation",
            "profile_publication_sequence",
            "batch_size",
        ):
            _control_integer(getattr(self, name), minimum=1)
        _control_integer(self.batch_ordinal, minimum=0)
        if (
            self.batch_size > 100
            or self.batch_ordinal >= self.batch_size
            or self.purge_generation <= self.binding.linked_generation
        ):
            raise ValueError("personal_context_purge_receipt_invalid")
        _control_text(self.payload_hash)
        _control_text(self.barrier_digest)
        if not re.fullmatch(r"hmac-sha256-v1:[0-9a-f]{64}", self.payload_hash):
            raise ValueError("personal_context_purge_hash_invalid")
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", self.barrier_digest):
            raise ValueError("personal_context_purge_digest_invalid")


PURGE_JOURNAL_PHASES = (
    "received",
    "canonical_removed",
    "drafts_removed",
    "sync_removed",
    "keys_removed",
    "acknowledged",
)
MAX_SEALED_PURGE_JOURNAL_BYTES = 1024 * 1024


def purge_binding_digest(binding: PersonalContextPurgeBinding) -> str:
    """Derive the stable custody/index identity from the entire exact binding."""

    if not isinstance(binding, PersonalContextPurgeBinding):
        raise TypeError("personal_context_purge_binding_invalid")
    return hashlib.sha256(canonical_json_bytes(asdict(binding))).hexdigest()


@dataclass(frozen=True, slots=True)
class PersonalContextPurgeCustodyTarget:
    """Authenticated owner reference, never a content key or deletion path."""

    owner_kind: str
    owner: PersonalContextOwner
    binding: PersonalContextPurgeBinding | None = None
    session_id: str | None = None
    custody_reference: str = ""
    deleted: bool = False
    key_reference: str | None = None
    key_protector_id: str | None = None

    def __post_init__(self) -> None:
        if self.owner_kind not in {
            "canonical",
            "interview",
            "link_integrity",
            "link_storage",
        }:
            raise ValueError("personal_context_purge_custody_invalid")
        if (
            not isinstance(self.owner, PersonalContextOwner)
            or type(self.deleted) is not bool
        ):
            raise ValueError("personal_context_purge_custody_invalid")
        if self.owner_kind.startswith("link_"):
            if (
                not isinstance(self.binding, PersonalContextPurgeBinding)
                or self.binding.owner != self.owner
                or self.session_id is not None
            ):
                raise ValueError("personal_context_purge_custody_invalid")
        elif self.binding is not None:
            raise ValueError("personal_context_purge_custody_invalid")
        if self.owner_kind == "interview":
            _control_text(self.session_id)
        elif self.session_id is not None:
            raise ValueError("personal_context_purge_custody_invalid")
        expected_reference = None
        protector_pattern = r"profile-key-(memory|keyring|passphrase)-v1:[0-9a-f]{64}"
        if self.owner_kind == "canonical":
            expected_reference = canonical_profile_key_reference(self.owner)
        elif self.owner_kind == "interview":
            expected_reference = interview_session_key_reference(
                self.owner, self.session_id
            )
            protector_pattern = r"(profile-key-(memory|keyring)|interview-key-passphrase)-v1:[0-9a-f]{64}"
        elif self.owner_kind.startswith("link_"):
            from .link_key_custody import link_key_reference

            expected_reference = link_key_reference(
                self.owner_kind,
                **{
                    key: getattr(self.binding, key)
                    for key in (
                        "server_profile_id",
                        "dataset_id",
                        "device_id",
                        "profile_id",
                        "integrity_key_id",
                        "key_record_id",
                    )
                },
            )
            protector_pattern = r"link-key-memory-v1:[0-9a-f]{64}"
        if (self.key_reference is not None or self.key_protector_id is not None) and (
            expected_reference is None
            or (
                self.key_reference != expected_reference
                and not (
                    self.owner_kind == "canonical"
                    and canonical_key_reference_matches(
                        self.owner, self.key_reference, self.key_protector_id
                    )
                )
            )
            or type(self.key_protector_id) is not str
            or re.fullmatch(
                protector_pattern,
                self.key_protector_id,
            )
            is None
        ):
            raise ValueError("personal_context_purge_custody_invalid")
        identity = {
            "owner_kind": self.owner_kind,
            "owner": asdict(self.owner),
            "binding": None if self.binding is None else asdict(self.binding),
            "session_id": self.session_id,
        }
        if self.key_reference is not None:
            identity.update(
                key_reference=self.key_reference, key_protector_id=self.key_protector_id
            )
        reference = (
            "personal-context-purge-custody-v1:"
            + hashlib.sha256(canonical_json_bytes(identity)).hexdigest()
        )
        if type(self.custody_reference) is not str or (
            self.custody_reference and self.custody_reference != reference
        ):
            raise ValueError("personal_context_purge_custody_invalid")
        object.__setattr__(self, "custody_reference", reference)


@dataclass(frozen=True, slots=True)
class PersonalContextPurgeJournal:
    """Content-free exact-barrier decision and fixed cleanup inventory."""

    receipt: PersonalContextPurgeReceipt
    applied_at: str
    phase: str = "received"
    inventory_complete: bool = False
    custody_targets: tuple[PersonalContextPurgeCustodyTarget, ...] = ()
    attention_code: str | None = None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.receipt, PersonalContextPurgeReceipt)
            or self.phase not in PURGE_JOURNAL_PHASES
            or type(self.inventory_complete) is not bool
        ):
            raise ValueError("personal_context_purge_journal_invalid")
        _control_text(self.applied_at, maximum=64)
        try:
            applied_at = datetime.fromisoformat(self.applied_at)
            if applied_at.tzinfo is None or applied_at.utcoffset() is None:
                raise ValueError
        except ValueError:
            raise ValueError("personal_context_purge_journal_invalid") from None
        object.__setattr__(self, "applied_at", applied_at.astimezone(UTC).isoformat())
        if self.attention_code is not None and (
            type(self.attention_code) is not str
            or re.fullmatch(r"[a-z][a-z0-9_]{0,127}", self.attention_code) is None
        ):
            raise ValueError("personal_context_purge_attention_invalid")
        if type(self.custody_targets) is not tuple or len(self.custody_targets) > 512:
            raise ValueError("personal_context_purge_inventory_invalid")
        if any(
            not isinstance(target, PersonalContextPurgeCustodyTarget)
            or target.owner != self.receipt.binding.owner
            for target in self.custody_targets
        ):
            raise ValueError("personal_context_purge_inventory_invalid")
        references = [target.custody_reference for target in self.custody_targets]
        if len(references) != len(set(references)):
            raise ValueError("personal_context_purge_inventory_invalid")
        if not self.inventory_complete:
            if self.phase != "received" or self.custody_targets:
                raise ValueError("personal_context_purge_inventory_incomplete")
            return
        if (
            sum(target.owner_kind == "canonical" for target in self.custody_targets)
            != 1
        ):
            raise ValueError("personal_context_purge_inventory_invalid")
        links = {self.receipt.binding}
        links.update(
            target.binding
            for target in self.custody_targets
            if target.binding is not None
        )
        for link in links:
            if link.linked_generation >= self.receipt.purge_generation or {
                target.owner_kind
                for target in self.custody_targets
                if target.binding == link
            } != {"link_integrity", "link_storage"}:
                raise ValueError("personal_context_purge_inventory_invalid")
        if self.phase in {"keys_removed", "acknowledged"} and not all(
            target.deleted for target in self.custody_targets
        ):
            raise ValueError("personal_context_purge_keys_pending")


@dataclass(frozen=True, slots=True)
class PersonalContextPurgeJournalRecord:
    """Untrusted discovery metadata requiring sealed authentication before use."""

    binding: PersonalContextPurgeBinding
    sealed_journal: bytes

    def __post_init__(self) -> None:
        if (
            not isinstance(self.binding, PersonalContextPurgeBinding)
            or type(self.sealed_journal) is not bytes
            or not 0 < len(self.sealed_journal) <= MAX_SEALED_PURGE_JOURNAL_BYTES
        ):
            raise ValueError("personal_context_purge_journal_invalid")


@dataclass(frozen=True, slots=True)
class PersonalContextPurgeResult:
    """Bounded, content-free recovery status for the later coordinator."""

    state: str
    generation: int | None = None
    reason: str | None = None

    def __post_init__(self) -> None:
        if self.state not in {
            "no_barrier",
            "retry_required",
            "acknowledged",
            "attention_required",
        }:
            raise ValueError("personal_context_purge_result_invalid")
        if self.generation is not None:
            _control_integer(self.generation, minimum=1)
        if self.reason is not None and (
            type(self.reason) is not str
            or re.fullmatch(r"[a-z][a-z0-9_]{0,127}", self.reason) is None
        ):
            raise ValueError("personal_context_purge_result_invalid")
