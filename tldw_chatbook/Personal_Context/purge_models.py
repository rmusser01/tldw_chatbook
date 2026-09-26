"""Immutable, content-free identities for validated purge control receipts.

A receipt is integrity evidence, not permission to destroy content. Destruction
requires the later committed-journal boundary and owning cleanup services.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, fields
from pathlib import Path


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
