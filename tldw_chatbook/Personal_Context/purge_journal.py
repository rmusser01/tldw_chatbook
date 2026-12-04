"""Seal bounded control decisions with independent custody; never own SQL."""

from __future__ import annotations

import base64
import json
import sqlite3
from dataclasses import asdict
from typing import TYPE_CHECKING

from cryptography.exceptions import InvalidTag
from tldw_profile_core.canonical import canonical_json_bytes

from .crypto import EncryptedEnvelope, EnvelopeCipher
from .key_protector import (
    PassphraseProfileKeyProtector,
    ProfileKeyProtector,
    ProfileLockedError,
)
from .purge_models import (
    MAX_SEALED_PURGE_JOURNAL_BYTES,
    PURGE_JOURNAL_PHASES,
    PersonalContextOwner,
    PersonalContextPurgeBinding,
    PersonalContextPurgeCustodyTarget,
    PersonalContextPurgeJournal,
    PersonalContextPurgeReceipt,
    purge_binding_digest,
)

if TYPE_CHECKING:
    from .lifecycle import PersonalContextLifecycle

_FORMAT = "tldw-personal-context-purge-journal-v1"
_LINK_SOURCE_FORMAT = "tldw-personal-context-link-custody-v1"
_BINARY_FIELDS = {"nonce", "wrap_nonce", "ciphertext", "wrapped_dek"}


class PurgeJournalError(ProfileLockedError):
    """Fail closed without echoing untrusted journal content or keys."""

    def __init__(self) -> None:
        super().__init__("personal_context_purge_journal_invalid")


def decode_purge_binding(value: dict) -> PersonalContextPurgeBinding:
    """Validate an untrusted index binding; this does not authorize destruction."""

    try:
        body = dict(value)
        body["owner"] = PersonalContextOwner(**body["owner"])
        return PersonalContextPurgeBinding(**body)
    except (KeyError, TypeError, ValueError, OSError, RuntimeError):
        raise PurgeJournalError() from None


def _decode_journal(value: dict) -> PersonalContextPurgeJournal:
    body = dict(value)
    receipt = dict(body["receipt"])
    receipt["binding"] = decode_purge_binding(receipt["binding"])
    body["receipt"] = PersonalContextPurgeReceipt(**receipt)
    targets = []
    for raw in body["custody_targets"]:
        target = dict(raw)
        target["owner"] = PersonalContextOwner(**target["owner"])
        if target["binding"] is not None:
            target["binding"] = decode_purge_binding(target["binding"])
        targets.append(PersonalContextPurgeCustodyTarget(**target))
    body["custody_targets"] = tuple(targets)
    return PersonalContextPurgeJournal(**body)


class PurgeReceiptProtector:
    """Encrypt journal metadata using the existing envelope cipher and custody.

    `create=True` is only for first admission. Recovery always loads protected
    material and never substitutes a freshly generated key for missing custody.
    """

    def __init__(self, key_protector: ProfileKeyProtector) -> None:
        if isinstance(key_protector, PassphraseProfileKeyProtector):
            raise PurgeJournalError()
        self._protector = key_protector

    @staticmethod
    def key_reference(binding: PersonalContextPurgeBinding) -> str:
        """Return the exact domain-separated independent receipt reference."""

        return "personal-context-purge-receipt-v1:" + purge_binding_digest(binding)

    @staticmethod
    def _aad(binding: PersonalContextPurgeBinding) -> bytes:
        return canonical_json_bytes(
            {"format": _FORMAT, "version": 1, "binding": asdict(binding)}
        )

    def seal(
        self, journal: PersonalContextPurgeJournal, *, create: bool = False
    ) -> bytes:
        """Seal a validated immutable journal after successful key protection."""

        if (
            not isinstance(journal, PersonalContextPurgeJournal)
            or type(create) is not bool
        ):
            raise PurgeJournalError()
        try:
            plaintext = canonical_json_bytes(asdict(journal))
            if len(plaintext) > MAX_SEALED_PURGE_JOURNAL_BYTES // 2:
                raise PurgeJournalError()
            ref = self.key_reference(journal.receipt.binding)
            keys = (
                self._protector.load_or_create(ref)
                if create
                else self._protector.load(ref)
            )
            envelope = EnvelopeCipher(
                keys.encryption_key, key_version=keys.key_version
            ).encrypt(plaintext, self._aad(journal.receipt.binding))
            body = asdict(envelope)
            for name in _BINARY_FIELDS:
                body[name] = base64.b64encode(body[name]).decode("ascii")
            return canonical_json_bytes(
                {"format": _FORMAT, "version": 1, "envelope": body}
            )
        except (ProfileLockedError, TypeError, ValueError, OSError):
            raise PurgeJournalError() from None

    def open(
        self, sealed: bytes, *, binding: PersonalContextPurgeBinding
    ) -> PersonalContextPurgeJournal:
        """Authenticate the entire control record against its exact binding."""

        try:
            if (
                type(sealed) is not bytes
                or not 0 < len(sealed) <= MAX_SEALED_PURGE_JOURNAL_BYTES
            ):
                raise PurgeJournalError()
            value = json.loads(sealed)
            if (
                set(value) != {"format", "version", "envelope"}
                or value["format"] != _FORMAT
                or type(value["version"]) is not int
                or value["version"] != 1
            ):
                raise PurgeJournalError()
            body = dict(value["envelope"])
            if type(body.get("key_version")) is not int:
                raise PurgeJournalError()
            for name in _BINARY_FIELDS:
                body[name] = base64.b64decode(body[name], validate=True)
            envelope = EncryptedEnvelope(**body)
            keys = self._protector.load(self.key_reference(binding))
            plaintext = EnvelopeCipher(
                keys.encryption_key, key_version=keys.key_version
            ).decrypt(envelope, self._aad(binding))
            journal = _decode_journal(json.loads(plaintext))
            if journal.receipt.binding != binding:
                raise PurgeJournalError()
            return journal
        except (
            InvalidTag,
            ProfileLockedError,
            KeyError,
            TypeError,
            ValueError,
            OSError,
            RecursionError,
        ):
            raise PurgeJournalError() from None

    def seal_link_custody(
        self, target: PersonalContextPurgeCustodyTarget, *, create: bool = False
    ) -> bytes:
        """Seal ordinary key origin, not a fabricated purge decision."""

        try:
            if not isinstance(target, PersonalContextPurgeCustodyTarget):
                raise PurgeJournalError()
            target = _decode_link_custody(asdict(target))
            if type(create) is not bool:
                raise PurgeJournalError()
            ref = self.key_reference(target.binding)
            keys = (
                self._protector.load_or_create(ref)
                if create
                else self._protector.load(ref)
            )
            envelope = EnvelopeCipher(
                keys.encryption_key, key_version=keys.key_version
            ).encrypt(
                canonical_json_bytes(asdict(target)), _link_source_aad(target.binding)
            )
            body = asdict(envelope)
            for name in _BINARY_FIELDS:
                body[name] = base64.b64encode(body[name]).decode("ascii")
            return canonical_json_bytes(
                {"format": _LINK_SOURCE_FORMAT, "version": 1, "envelope": body}
            )
        except (ProfileLockedError, TypeError, ValueError, OSError):
            raise PurgeJournalError() from None

    def open_link_custody(
        self, sealed: bytes, *, binding: PersonalContextPurgeBinding
    ) -> PersonalContextPurgeCustodyTarget:
        """Authenticate exact content-free origin using existing custody only."""

        try:
            if (
                type(sealed) is not bytes
                or not 0 < len(sealed) <= MAX_SEALED_PURGE_JOURNAL_BYTES
            ):
                raise PurgeJournalError()
            value = json.loads(sealed)
            if (
                set(value) != {"format", "version", "envelope"}
                or value["format"] != _LINK_SOURCE_FORMAT
                or type(value["version"]) is not int
                or value["version"] != 1
            ):
                raise PurgeJournalError()
            body = dict(value["envelope"])
            if type(body.get("key_version")) is not int:
                raise PurgeJournalError()
            for name in _BINARY_FIELDS:
                body[name] = base64.b64decode(body[name], validate=True)
            keys = self._protector.load(self.key_reference(binding))
            plaintext = EnvelopeCipher(
                keys.encryption_key, key_version=keys.key_version
            ).decrypt(EncryptedEnvelope(**body), _link_source_aad(binding))
            target = _decode_link_custody(json.loads(plaintext))
            if target.binding != binding:
                raise PurgeJournalError()
            return target
        except (
            InvalidTag,
            ProfileLockedError,
            KeyError,
            TypeError,
            ValueError,
            OSError,
            RecursionError,
        ):
            raise PurgeJournalError() from None


def _link_source_aad(binding: PersonalContextPurgeBinding) -> bytes:
    return canonical_json_bytes(
        {"format": _LINK_SOURCE_FORMAT, "version": 1, "binding": asdict(binding)}
    )


def _decode_link_custody(value: dict) -> PersonalContextPurgeCustodyTarget:
    body = dict(value)
    body["owner"] = PersonalContextOwner(**body["owner"])
    body["binding"] = decode_purge_binding(body["binding"])
    target = PersonalContextPurgeCustodyTarget(**body)
    if target.owner_kind not in {"link_integrity", "link_storage"} or target.deleted:
        raise PurgeJournalError()
    return target


class PurgeJournalVerifier:
    """Require committed, authenticated complete proof at an owner boundary.

    The owning service must retain its outer lifecycle mutation guard from this
    verification through its SQL/custody work. A returned DTO is a snapshot, not
    a transferable destruction capability. No content keys are loaded here.
    """

    def __init__(
        self,
        *,
        lifecycle: PersonalContextLifecycle,
        receipt_protector: PurgeReceiptProtector,
    ) -> None:
        self._lifecycle = lifecycle
        self._protector = receipt_protector

    def require_committed(
        self,
        receipt: PersonalContextPurgeReceipt,
        *,
        allowed_phases: tuple[str, ...],
        require_inventory: bool = True,
    ) -> PersonalContextPurgeJournal:
        """Reload exact sealed proof, its complete inventory and atomic fence.

        Inventory preparation alone may read an incomplete received decision;
        destructive callers retain the default complete-inventory requirement.
        A complete `received` decision may be replayed before the canonical
        fence exists. Discovery authenticates ALL indexed entries before path
        filtering; its Sync snapshot verifies journal/fence consistency.
        """

        if (
            not isinstance(receipt, PersonalContextPurgeReceipt)
            or type(require_inventory) is not bool
            or type(allowed_phases) is not tuple
            or not allowed_phases
            or any(
                type(phase) is not str or phase not in PURGE_JOURNAL_PHASES
                for phase in allowed_phases
            )
        ):
            raise PurgeJournalError()
        owner = receipt.binding.owner
        with self._lifecycle.mutation(owner):
            try:
                records = self._lifecycle.committed_records(owner)
                journals = tuple(
                    self._protector.open(record.sealed_journal, binding=record.binding)
                    for record in records
                )
                matched = next(
                    (
                        value
                        for value in journals
                        if value.receipt.binding == receipt.binding
                    ),
                    None,
                )
                if (
                    matched is None
                    or matched.receipt != receipt
                    or matched.phase not in allowed_phases
                    or (require_inventory and not matched.inventory_complete)
                ):
                    raise PurgeJournalError()
                # A later retained binding may share every coarse account/dataset
                # scope. Require its full custody identity, not those closures.
                retained = set()
                for value in journals:
                    if value.receipt.binding.owner == owner:
                        retained.add(value.receipt.binding)
                        retained.update(
                            target.binding
                            for target in value.custody_targets
                            if target.binding is not None
                        )
                inventoried = {
                    target.binding
                    for target in matched.custody_targets
                    if target.binding is not None
                }
                if matched.inventory_complete and not retained <= inventoried:
                    raise PurgeJournalError()
                if matched.inventory_complete:
                    state = self._lifecycle.state_repository
                    state._require_purge_history_coverage(
                        matched,
                        state.list_personal_context_link_custody(),
                        inventoried,
                        require_targets=True,
                    )
                return matched
            except (
                ProfileLockedError,
                OSError,
                RuntimeError,
                ValueError,
                TypeError,
                LookupError,
                sqlite3.Error,
            ):
                raise PurgeJournalError() from None
