"""Backup owner for the Personal Context repository (TASK-40133, TASK-40134).

Importing opens no store. The repository is ordinary SQLite with ciphertext
columns, so it is captured as it is, without its key, through the SQLite backup
route, and validated against the exact Dev v9 and combined catalogs below. The profile key
travels only as an encrypted credential record (``Backup_Recovery.credentials``).
A replace restore publishes it and always rewrites its key reference, to a
fresh account holding a key that authenticated it or to a marker naming why it
stays locked (TASK-40135); isolated restores still hold it back (TASK-40136).
While a first link is frozen or committing, capture is refused.

Every SQL catalog a Personal Context repository at schema v9 can have.

The repository migrates in place with ``ALTER TABLE`` (``repository.py``
``_inspect_schema``), so a fresh v9 database and a migrated one differ
textually, and backup validation compares the exact catalog. These are the
reachable layouts, in ``sqlite_schema`` order (type, name): the fresh one and
one per historical fresh schema (v1 ca75629011, v2 90a82c2dcd, v4 7e10c08f66,
v5 70e6a25935, v6 ab416d4612, v7 9f49e47dc4, v8 fd8e1ec4b9) migrated by the
current repository. v3 never had a constructor; it is only a migration step.
v1/v2 and v5/v6 migrate to the same catalog. The v7 build's own 6 -> 7 step
created the rebaseline table without ``target_key_record_id`` (added later by
the v8 step), so a v1-v6 database that build migrated has three more layouts.
Captured from the real constructors; ``Tests/Personal_Context/test_repository.py``
rebuilds each.
"""

import hashlib
import json
import os
import re
import sqlite3
import zipfile
from contextlib import closing, suppress
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from threading import Event

from tldw_chatbook.Backup_Recovery.models import (
    OwnerAdapter,
    StorageItem,
    discovery_context,
    storage_logical_id,
)
from tldw_chatbook.DB.recovery_sqlite import _SQLiteDeclaration

OWNER = "personal_context.repository"
LEAF = "tldw_chatbook_personal_context.db"
FIRST_LINK_IN_PROGRESS = "personal_context_first_link_in_progress"
VERSION_QUERY = "SELECT version FROM personal_context_schema WHERE singleton = 1"
REPOSITORY_SCHEMA_VERSION = 9

_QUARANTINE_INDEX = 'CREATE INDEX quarantine_object_idx ON quarantine(object_type, object_id, version_id)'
_ENCRYPTED_OBJECTS = 'CREATE TABLE encrypted_objects (\n        object_type TEXT NOT NULL,\n        object_id TEXT NOT NULL,\n        version_id TEXT NOT NULL,\n        scope_id TEXT,\n        is_tombstone INTEGER NOT NULL DEFAULT 0,\n        algorithm TEXT NOT NULL,\n        nonce BLOB NOT NULL,\n        ciphertext BLOB NOT NULL,\n        wrapped_dek BLOB NOT NULL,\n        key_version INTEGER NOT NULL,\n        integrity_tag TEXT NOT NULL,\n        created_at TEXT NOT NULL,\n        PRIMARY KEY (object_type, object_id, version_id)\n    )'
_OUTBOX = 'CREATE TABLE encrypted_outbox (\n        outbox_id TEXT PRIMARY KEY,\n        sequence INTEGER NOT NULL UNIQUE,\n        object_type TEXT NOT NULL,\n        object_id TEXT NOT NULL,\n        version_id TEXT NOT NULL,\n        envelope_version TEXT NOT NULL,\n        status TEXT NOT NULL,\n        created_at TEXT NOT NULL,\n        destination_envelope_id TEXT,\n        quarantine_reason TEXT,\n        updated_at TEXT NOT NULL\n    )'
_FREEZE = 'CREATE TABLE first_link_freeze (\n        singleton INTEGER PRIMARY KEY CHECK (singleton = 1),\n        plan_id TEXT NOT NULL,\n        snapshot_token TEXT NOT NULL,\n        source_profile_id TEXT NOT NULL,\n        source_purge_generation INTEGER NOT NULL,\n        source_key_version INTEGER NOT NULL,\n        created_at TEXT NOT NULL\n    )'
_REBASELINE = 'CREATE TABLE first_link_rebaseline_commit (\n        singleton INTEGER PRIMARY KEY CHECK (singleton = 1),\n        plan_id TEXT NOT NULL,\n        target_profile_id TEXT NOT NULL,\n        target_integrity_key_id TEXT NOT NULL,\n        target_key_record_id TEXT NOT NULL,\n        target_purge_generation INTEGER NOT NULL,\n        rebaseline_version INTEGER NOT NULL,\n        created_at TEXT NOT NULL\n    )'
_LOCAL_RECORD_LINKS = 'CREATE TABLE local_record_links (\n        record_id TEXT PRIMARY KEY,\n        encrypted_link_version TEXT NOT NULL\n    )'
_LOCAL_RUNTIME_POLICY = 'CREATE TABLE local_runtime_policy (\n        scope_id TEXT PRIMARY KEY,\n        encrypted_policy_version TEXT NOT NULL\n    )'
_LOCAL_SCOPE_BINDINGS = 'CREATE TABLE local_scope_bindings (\n        scope_id TEXT PRIMARY KEY,\n        encrypted_binding_version TEXT NOT NULL\n    )'
_LOCAL_UNDO = 'CREATE TABLE local_undo (\n        undo_id TEXT PRIMARY KEY,\n        record_id TEXT NOT NULL,\n        encrypted_undo_version TEXT NOT NULL,\n        expires_at TEXT NOT NULL,\n        created_at TEXT NOT NULL\n    )'
_LOCAL_UNLINKED_SCOPES = 'CREATE TABLE local_unlinked_scopes (\n        scope_id TEXT PRIMARY KEY,\n        reviewed_plan_id TEXT NOT NULL\n    )'
_OBJECT_HEADS = 'CREATE TABLE object_heads (\n        object_type TEXT NOT NULL,\n        object_id TEXT NOT NULL,\n        version_id TEXT NOT NULL,\n        PRIMARY KEY (object_type, object_id)\n    )'
_SCHEMA_MARKER = 'CREATE TABLE personal_context_schema (\n        singleton INTEGER PRIMARY KEY CHECK (singleton = 1),\n        version INTEGER NOT NULL\n    )'
_PROFILE_META = "CREATE TABLE profile_meta (\n        singleton INTEGER PRIMARY KEY CHECK (singleton = 1),\n        profile_id TEXT NOT NULL,\n        purge_generation INTEGER NOT NULL,\n        destroyed INTEGER NOT NULL DEFAULT 0,\n        current_manifest_version TEXT NOT NULL,\n        created_at TEXT NOT NULL,\n        key_account TEXT NOT NULL DEFAULT ''\n    )"
_QUARANTINE = 'CREATE TABLE quarantine (\n        quarantine_id TEXT PRIMARY KEY,\n        object_type TEXT NOT NULL,\n        object_id TEXT NOT NULL,\n        version_id TEXT,\n        reason_code TEXT NOT NULL,\n        created_at TEXT NOT NULL\n    )'
_OUTBOX_SEQUENCE_INDEX_FROM_V1_V2 = 'CREATE UNIQUE INDEX encrypted_outbox_sequence_idx ON encrypted_outbox(sequence)'
_OUTBOX_FROM_V1_V2 = 'CREATE TABLE encrypted_outbox (\n        outbox_id TEXT PRIMARY KEY,\n        object_type TEXT NOT NULL,\n        object_id TEXT NOT NULL,\n        version_id TEXT NOT NULL,\n        envelope_version TEXT NOT NULL,\n        status TEXT NOT NULL,\n        created_at TEXT NOT NULL\n    , destination_envelope_id TEXT, quarantine_reason TEXT, updated_at TEXT, sequence INTEGER)'
_FREEZE_FROM_V4 = 'CREATE TABLE first_link_freeze (\n                    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),\n                    plan_id TEXT NOT NULL,\n                    snapshot_token TEXT NOT NULL,\n                    created_at TEXT NOT NULL\n                , source_profile_id TEXT, source_purge_generation INTEGER, source_key_version INTEGER)'
_PROFILE_META_MIGRATED = "CREATE TABLE profile_meta (\n        singleton INTEGER PRIMARY KEY CHECK (singleton = 1),\n        profile_id TEXT NOT NULL,\n        purge_generation INTEGER NOT NULL,\n        destroyed INTEGER NOT NULL DEFAULT 0,\n        current_manifest_version TEXT NOT NULL,\n        created_at TEXT NOT NULL\n    , key_account TEXT NOT NULL DEFAULT '')"
_FREEZE_FROM_V5_V6 = 'CREATE TABLE first_link_freeze (\n        singleton INTEGER PRIMARY KEY CHECK (singleton = 1),\n        plan_id TEXT NOT NULL,\n        snapshot_token TEXT NOT NULL,\n        created_at TEXT NOT NULL\n    , source_profile_id TEXT, source_purge_generation INTEGER, source_key_version INTEGER)'
_REBASELINE_FROM_V7 = 'CREATE TABLE first_link_rebaseline_commit (\n        singleton INTEGER PRIMARY KEY CHECK (singleton = 1),\n        plan_id TEXT NOT NULL,\n        target_profile_id TEXT NOT NULL,\n        target_integrity_key_id TEXT NOT NULL,\n        target_purge_generation INTEGER NOT NULL,\n        rebaseline_version INTEGER NOT NULL,\n        created_at TEXT NOT NULL\n    , target_key_record_id TEXT)'

REPOSITORY_SCHEMAS = (
    # fresh v9
    (
        REPOSITORY_SCHEMA_VERSION,
        (_QUARANTINE_INDEX, _ENCRYPTED_OBJECTS, _OUTBOX, _FREEZE, _REBASELINE, _LOCAL_RECORD_LINKS, _LOCAL_RUNTIME_POLICY, _LOCAL_SCOPE_BINDINGS, _LOCAL_UNDO, _LOCAL_UNLINKED_SCOPES, _OBJECT_HEADS, _SCHEMA_MARKER, _PROFILE_META, _QUARANTINE),
    ),
    # migrated from v1 or v2
    (
        REPOSITORY_SCHEMA_VERSION,
        (_OUTBOX_SEQUENCE_INDEX_FROM_V1_V2, _QUARANTINE_INDEX, _ENCRYPTED_OBJECTS, _OUTBOX_FROM_V1_V2, _FREEZE_FROM_V4, _REBASELINE, _LOCAL_RECORD_LINKS, _LOCAL_RUNTIME_POLICY, _LOCAL_SCOPE_BINDINGS, _LOCAL_UNDO, _LOCAL_UNLINKED_SCOPES, _OBJECT_HEADS, _SCHEMA_MARKER, _PROFILE_META_MIGRATED, _QUARANTINE),
    ),
    # migrated from v4
    (
        REPOSITORY_SCHEMA_VERSION,
        (_QUARANTINE_INDEX, _ENCRYPTED_OBJECTS, _OUTBOX, _FREEZE_FROM_V4, _REBASELINE, _LOCAL_RECORD_LINKS, _LOCAL_RUNTIME_POLICY, _LOCAL_SCOPE_BINDINGS, _LOCAL_UNDO, _LOCAL_UNLINKED_SCOPES, _OBJECT_HEADS, _SCHEMA_MARKER, _PROFILE_META_MIGRATED, _QUARANTINE),
    ),
    # migrated from v5 or v6
    (
        REPOSITORY_SCHEMA_VERSION,
        (_QUARANTINE_INDEX, _ENCRYPTED_OBJECTS, _OUTBOX, _FREEZE_FROM_V5_V6, _REBASELINE, _LOCAL_RECORD_LINKS, _LOCAL_RUNTIME_POLICY, _LOCAL_SCOPE_BINDINGS, _LOCAL_UNDO, _LOCAL_UNLINKED_SCOPES, _OBJECT_HEADS, _SCHEMA_MARKER, _PROFILE_META_MIGRATED, _QUARANTINE),
    ),
    # migrated from v7
    (
        REPOSITORY_SCHEMA_VERSION,
        (_QUARANTINE_INDEX, _ENCRYPTED_OBJECTS, _OUTBOX, _FREEZE, _REBASELINE_FROM_V7, _LOCAL_RECORD_LINKS, _LOCAL_RUNTIME_POLICY, _LOCAL_SCOPE_BINDINGS, _LOCAL_UNDO, _LOCAL_UNLINKED_SCOPES, _OBJECT_HEADS, _SCHEMA_MARKER, _PROFILE_META_MIGRATED, _QUARANTINE),
    ),
    # migrated from v8
    (
        REPOSITORY_SCHEMA_VERSION,
        (_QUARANTINE_INDEX, _ENCRYPTED_OBJECTS, _OUTBOX, _FREEZE, _REBASELINE, _LOCAL_RECORD_LINKS, _LOCAL_RUNTIME_POLICY, _LOCAL_SCOPE_BINDINGS, _LOCAL_UNDO, _LOCAL_UNLINKED_SCOPES, _OBJECT_HEADS, _SCHEMA_MARKER, _PROFILE_META_MIGRATED, _QUARANTINE),
    ),
    # v1 or v2, migrated by the v7 build, then by the current repository
    (
        REPOSITORY_SCHEMA_VERSION,
        (_OUTBOX_SEQUENCE_INDEX_FROM_V1_V2, _QUARANTINE_INDEX, _ENCRYPTED_OBJECTS, _OUTBOX_FROM_V1_V2, _FREEZE_FROM_V4, _REBASELINE_FROM_V7, _LOCAL_RECORD_LINKS, _LOCAL_RUNTIME_POLICY, _LOCAL_SCOPE_BINDINGS, _LOCAL_UNDO, _LOCAL_UNLINKED_SCOPES, _OBJECT_HEADS, _SCHEMA_MARKER, _PROFILE_META_MIGRATED, _QUARANTINE),
    ),
    # v4, migrated by the v7 build, then by the current repository
    (
        REPOSITORY_SCHEMA_VERSION,
        (_QUARANTINE_INDEX, _ENCRYPTED_OBJECTS, _OUTBOX, _FREEZE_FROM_V4, _REBASELINE_FROM_V7, _LOCAL_RECORD_LINKS, _LOCAL_RUNTIME_POLICY, _LOCAL_SCOPE_BINDINGS, _LOCAL_UNDO, _LOCAL_UNLINKED_SCOPES, _OBJECT_HEADS, _SCHEMA_MARKER, _PROFILE_META_MIGRATED, _QUARANTINE),
    ),
    # v5 or v6, migrated by the v7 build, then by the current repository
    (
        REPOSITORY_SCHEMA_VERSION,
        (_QUARANTINE_INDEX, _ENCRYPTED_OBJECTS, _OUTBOX, _FREEZE_FROM_V5_V6, _REBASELINE_FROM_V7, _LOCAL_RECORD_LINKS, _LOCAL_RUNTIME_POLICY, _LOCAL_SCOPE_BINDINGS, _LOCAL_UNDO, _LOCAL_UNLINKED_SCOPES, _OBJECT_HEADS, _SCHEMA_MARKER, _PROFILE_META_MIGRATED, _QUARANTINE),
    ),
)


@lru_cache(maxsize=1)
def canonical_storage_catalogs() -> frozenset[tuple[int, tuple[str, ...]]]:
    """Exact release layouts, including both unrelated v9 catalogs."""
    from .repository import (
        SCHEMA_VERSION, _CANONICAL_KEY_CUSTODY_SCHEMA, _CANONICAL_PURGE_FENCE_SCHEMA,
        _canonical_key_custody_triggers, _canonical_purge_triggers,
    )

    def ordered(definitions: tuple[str, ...]) -> tuple[str, ...]:
        def key(sql: str) -> tuple[str, str]:
            words = sql.split()
            ddl = 2 if words[1] == "UNIQUE" else 1
            return words[ddl], words[ddl + 1]

        return tuple(sorted((sql.strip() for sql in definitions), key=key))

    fence = (_CANONICAL_PURGE_FENCE_SCHEMA, *_canonical_purge_triggers().values())
    custody = (_CANONICAL_KEY_CUSTODY_SCHEMA, *_canonical_key_custody_triggers().values())
    catalogs = set(REPOSITORY_SCHEMAS)
    for _, named in REPOSITORY_SCHEMAS:
        fixed = tuple(
            sql.replace(",\n        key_account TEXT NOT NULL DEFAULT ''", "")
            .replace(", key_account TEXT NOT NULL DEFAULT ''", "")
            for sql in named
        )
        catalogs.update((
            (8, fixed),
            (9, ordered((*fixed, *fence))),
            (10, ordered((*fixed, *fence, *custody))),
            (SCHEMA_VERSION, ordered((*named, *fence, *custody))),
        ))
    return frozenset(catalogs)


def purge_replacement_issues(path: Path) -> tuple[str, ...]:
    """Check the live owner catalog and purge fence in one read transaction."""

    from tldw_chatbook.Backup_Recovery.purge_preservation import canonical_purge_issue
    from tldw_chatbook.DB.private_sqlite import connect_private_sqlite
    from tldw_chatbook.DB.recovery_sqlite import _validate_sqlite

    catalogs = tuple(sorted(canonical_storage_catalogs()))
    with closing(
        connect_private_sqlite(
            "recovery.personal_context.repository", path, read_only=True
        )
    ) as connection:
        connection.execute("BEGIN")
        issues = _validate_sqlite(
            connection,
            tuple(sorted({version for version, _ in catalogs})),
            catalogs,
            version_query=VERSION_QUERY,
        )
        if not issues and (issue := canonical_purge_issue(connection)):
            return (issue,)
        return issues


class _Repository(_SQLiteDeclaration):
    def _state(self, connection) -> tuple[str, ...]:
        from tldw_chatbook.DB.recovery_sqlite import _validate_sqlite

        issues = _validate_sqlite(
            connection, self.versions, self.schemas, version_query=VERSION_QUERY
        )
        if issues:
            return issues
        if connection.execute(VERSION_QUERY).fetchone()[0] != REPOSITORY_SCHEMA_VERSION:
            if connection.execute("SELECT 1 FROM canonical_purge_fence").fetchone():
                return ("personal_context_purge_fenced",)
        # Mid-link state is never captured (decision 7).
        if connection.execute(
            "SELECT 1 FROM first_link_freeze UNION ALL "
            "SELECT 1 FROM first_link_rebaseline_commit LIMIT 1"
        ).fetchone():
            return (FIRST_LINK_IN_PROGRESS,)
        return ()

    def validate(self, candidate: Path) -> tuple[str, ...]:
        import sqlite3

        from tldw_chatbook.DB.private_sqlite import connect_private_sqlite

        try:
            with closing(
                connect_private_sqlite(
                    "recovery.personal_context.repository", candidate, read_only=True
                )
            ) as connection:
                return self._state(connection)
        except (OSError, ValueError, sqlite3.Error):
            return ("personal_context_validation_unavailable",)

    def discover(self, config) -> tuple[StorageItem, ...]:
        items = super().discover(config)
        item = items[0]
        if item.status != "included":
            return items
        issues = self.validate(item.path)
        if not issues:
            return items
        if issues != (FIRST_LINK_IN_PROGRESS,):
            return (replace(item, status="unsupported"),)
        return (
            replace(item, status="unavailable"),
            StorageItem(
                OWNER,
                storage_logical_id(discovery_context(config), OWNER, "first_link"),
                None,
                "unavailable",
                item.dependencies,
            ),
        )

    def capture(self, item: StorageItem, destination: Path, cancel: Event) -> None:
        from tldw_chatbook.DB.private_sqlite import copy_private_sqlite
        from tldw_chatbook.DB.recovery_sqlite import _checked_capture

        with _checked_capture(
            self.owner_id, item, destination, cancel, self.validate
        ) as guard:
            # Mid-link state is refused before a byte is copied, not after.
            if FIRST_LINK_IN_PROGRESS in self.validate(item.path):
                raise ValueError(FIRST_LINK_IN_PROGRESS)
            copy_private_sqlite(
                "recovery.personal_context.repository",
                item.path,
                destination,
                progress_guard=guard,
            )



# Personal Context sync needs both owners approved for every restored
# generation. This review approves only the repository (TASK-40134 AC#9-10);
# after a restore that published either owner it first clears the restored
# Personal Context link state, so the next link is a fresh first link
# (TASK-40139). `config` and `runtime.sync_state` keep their own sync-identity
# review (Sync_Interop.recovery), so sync does not resume here.
SYNC_OWNERS = (OWNER, "runtime.sync_state")
REVIEW_AVAILABLE = "personal_context_restore_review_available"
RESTORED_LINK_STATE = "personal_context_restored_link_state"
REVIEW_UNAVAILABLE = "personal_context_restore_review_unavailable"
# Review r14pccB: after this review, sync stays off until the sync identity is.
SYNC_IDENTITY_PENDING = "personal_context_sync_identity_pending"


SYNC_REVIEW_REQUIRED = "personal_context_sync_restore_review_required"


def sync_allowed(db_path: Path | None = None) -> bool:
    """Whether Personal Context sync may load; false for any unreviewed restore.

    Like Sync V2's ``_sync_call``, the check without a path covers the selected
    profile's own generations; a repository path is checked as well.
    """
    from tldw_chatbook.Backup_Recovery.activation import execution_allowed

    paths = dict.fromkeys((None, None if db_path is None else Path(db_path)))
    return all(execution_allowed(SYNC_OWNERS, path) for path in paths)


def require_sync_allowed(db_path: Path | None = None) -> None:
    """Refuse to load Personal Context sync until every restore is reviewed."""
    if not sync_allowed(db_path):
        raise ValueError(SYNC_REVIEW_REQUIRED)


def _published_owners(witness) -> frozenset[str] | None:
    """Owners whose payload the generation's restore plan published, if known."""
    from tldw_chatbook.Backup_Recovery import bootstrap
    from tldw_chatbook.Backup_Recovery.journal import Journal
    from tldw_chatbook.Backup_Recovery.plan_records import load_plan

    try:
        control = Path(witness["store_root"]).parent
        operation = witness["operation_id"]
        # A read never creates the operation directory (as activation.py does).
        if not (control / ("operation-" + bootstrap._key(operation))).is_dir():
            return None
        restored = load_plan(Journal(control, operation)).restore
    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
        return None
    return frozenset(key.split(":")[2] for key, _ in restored if key.count(":") >= 2)


def _restore_reviews(db_path: Path, *, approve: bool) -> tuple[str, ...]:
    from tldw_chatbook.Backup_Recovery.activation import ActivationStore
    from tldw_chatbook.Backup_Recovery.generation_witnesses import _witnesses_now as _witnesses
    from tldw_chatbook.Backup_Recovery.storage_admission import acquire_storage

    states = []
    with acquire_storage(db_path) as lease:
        for witness in _witnesses(db_path, lease):
            store = ActivationStore(Path(witness["store_root"]))
            if OWNER not in witness["owners"] or store.allowed(
                witness["generation"], OWNER
            ):
                continue
            published = _published_owners(witness)
            # Unknown counts as published.
            relink = published is None or bool(published & set(SYNC_OWNERS))
            if not approve:
                states.append(RESTORED_LINK_STATE if relink else REVIEW_AVAILABLE)
                continue
            if relink:
                _clear_link_state(db_path)
            store.approve(witness["generation"], OWNER)
    return tuple(states)


def _clear_link_state(db_path: Path) -> None:
    """Forget the restored link before the review approves (TASK-40139 AC#2)."""
    from tldw_chatbook.runtime_policy.server_parity_state import SYNC_STATE_DB_FILENAME
    from tldw_chatbook.Sync_Interop.sync_state_repository import SyncStateRepository

    path = Path(db_path).parent / SYNC_STATE_DB_FILENAME
    if not path.exists():
        return
    repository = SyncStateRepository(path)
    try:
        repository.clear_personal_context_link_state()
    finally:
        repository.close()


def restore_review(db_path: Path) -> str | None:
    """The restore review Settings shows: None, available, or a named reason.

    A failed read names the reason only while the (fail-closed) gate keeps sync
    off; an ordinary profile then shows nothing.
    """
    try:
        states = _restore_reviews(Path(db_path), approve=False)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError):
        return None if sync_allowed(db_path) else REVIEW_UNAVAILABLE
    if RESTORED_LINK_STATE in states:
        return RESTORED_LINK_STATE
    if states:
        return REVIEW_AVAILABLE
    return None if sync_allowed(db_path) else SYNC_IDENTITY_PENDING


def approve_restore_review(db_path: Path) -> None:
    """Approve only ``personal_context.repository``; a restored link is cleared first."""
    _restore_reviews(Path(db_path), approve=True)


def recovery_adapters() -> tuple[OwnerAdapter, ...]:
    from .repository import SCHEMA_VERSION

    return (
        _Repository(
            OWNER, None, LEAF, (REPOSITORY_SCHEMA_VERSION, SCHEMA_VERSION),
            tuple(sorted(
                item for item in canonical_storage_catalogs()
                if item[0] in (REPOSITORY_SCHEMA_VERSION, SCHEMA_VERSION)
                and any("key_account TEXT" in sql for sql in item[1])
            )),
            optional_default=True,
        ),
    )


# TASK-40135: a restore never adopts, overwrites or deletes an entry it did not
# create (ADR-126 decision 8). Key material is used only after it authenticates
# the restored copy's manifest head; it then goes into a fresh account. Anything
# else leaves the marker, whose reason survives a restart. Staging only names
# the account; the entry is written just before publication (and again,
# idempotently, by ``recover --finish``), so an abandoned review leaves none.
MARKER = "recovery:setup_required:"
KEY_NOT_IN_BACKUP = "personal_context_key_not_in_backup"
KEY_INSTALL_UNAVAILABLE = "personal_context_key_install_unavailable"
KEYRING_UNAVAILABLE = "personal_context_keyring_unavailable"
RESTORE_READABLE = "personal_context_restore_readable"
RESTORE_LOCKED = "personal_context_restore_locked"
# TASK-40136: each locked case is acknowledged before staging writes anything.
LOCKED_ACKNOWLEDGEMENT = "credential_" + RESTORE_LOCKED + ":"
KEY_UNVERIFIED = "personal_context_key_unverified"
KEY_CHECK_UNAVAILABLE = "personal_context_key_check_unavailable"
_RECOVERY_ACCOUNT = "personal-context:recovery_"


def _device_protector():
    """This device's secure profile keyring, or None; never a null backend."""
    from tldw_chatbook.Backup_Recovery.credentials import _credential_store

    from .key_protector import KeyringProfileKeyProtector

    try:
        return KeyringProfileKeyProtector(_credential_store()._keyring)
    except Exception:  # noqa: BLE001 - unavailable or insecure keyring
        return None


KEYRING_READ_FAILED = "personal_context_keyring_read_failed"


def _stored_value(protector, account: str):
    """The stored value, or None when the account is empty.

    A keyring that does not answer is never "no key": it refuses, so a restore
    never plans or stamps a lock (or deletes an entry) on a failed read.
    """
    from .key_protector import _KEYRING_SERVICE

    try:
        return protector._keyring.get_password(_KEYRING_SERVICE, account)
    except Exception:  # noqa: BLE001 - backend errors can contain secret values
        raise ValueError(KEYRING_READ_FAILED) from None


def restore_key(connection, *, record_value, target: Path, protector, rollback=False):
    """Pick the key a restore may install: ``(value, None)`` or ``(None, reason)``.

    Candidates are the archive's record, then the account the archived copy
    names on this device (the target path's legacy account for an empty
    reference). A value counts only once it authenticates this copy. A copy
    with no live profile holds no key: ``(None, None)``.

    A later rollback (TASK-41122) keeps the account its copy names:
    ``(None, None)``, unless that account holds nothing on this device and the
    rollback copy's escrowed record authenticates the copy.
    """
    from .repository_keys import KEY_ACCOUNT, profile_key_opens

    meta = connection.execute(
        "SELECT destroyed, key_account FROM profile_meta WHERE singleton = 1"
    ).fetchone()
    if meta is None or meta[0]:
        return None, None
    stored = meta[1]
    candidates = [] if record_value is None else [(stored, record_value)]
    if protector is not None:
        account = (
            stored
            if isinstance(stored, str) and KEY_ACCOUNT.fullmatch(stored)
            else "personal-context:"
            + hashlib.sha256(os.fsencode(str(Path(target).absolute()))).hexdigest()
            if stored == ""
            else None
        )
        if account is not None:
            candidates.append((account, _stored_value(protector, account)))
    if rollback:
        lost = protector is not None and account is not None and candidates[-1][1] is None
        if lost and record_value is not None and profile_key_opens(
            connection, stored, record_value
        ):
            return record_value, None
        return None, None
    for account, value in candidates:
        if value is not None and profile_key_opens(connection, account, value):
            if protector is None:
                return None, KEY_INSTALL_UNAVAILABLE
            return value, None
    if record_value is not None and protector is None:
        return None, KEY_INSTALL_UNAVAILABLE
    return None, KEY_NOT_IN_BACKUP


def _isolated(record_value, value, reason):
    """An isolated copy has no keyring (decision 6): always locked, never written.

    ``key_not_in_backup`` only when the archive had no key and no account on this
    device opens the copy (spec Q2 row 1); otherwise "Restore with Replace" is true.
    """
    if value is None and reason is None:
        return None, None
    if record_value is None and value is None:
        return None, KEY_NOT_IN_BACKUP
    return None, KEYRING_UNAVAILABLE


def unacknowledged_locks(plan) -> tuple[str, ...]:
    """The locked-case acknowledgements a plan still needs (TASK-40136 AC#4)."""
    return tuple(
        code
        for issue in plan.issues
        if issue.startswith(RESTORE_LOCKED + ":")
        if (code := "credential_" + issue) not in plan.acknowledged_credential_issues
    )


def _issue(value, reason, logical_id: str) -> str | None:
    """The plan line for one repository; its logical id keeps profiles apart."""
    if reason is not None:
        return RESTORE_LOCKED + ":" + reason + ":" + logical_id
    return None if value is None else RESTORE_READABLE + ":" + logical_id


def restore_account(candidate: Path, logical_id: str) -> str:
    """The fresh account one staged restore names; unique per staging."""
    seed = os.fsencode(str(candidate)) + b"\x00" + logical_id.encode()
    return _RECOVERY_ACCOUNT + hashlib.sha256(seed).hexdigest()[:32]


def _archived_key(
    archive, doc, logical_id: str, target: Path, *, isolated=False, rollback=False
):
    """``restore_key`` against the sealed archive's own copy and record."""
    row = next(row for row in doc.files if row.logical_id == logical_id)
    with zipfile.ZipFile(archive.path) as container:
        data = container.read(row.payload)
        record = None
        material = next(
            (r for r in doc.files if r.owner_id == "recovery.credentials"), None
        )
        if doc.credential_policy != "exclude" and material is not None:
            records = json.loads(container.read(material.payload))["records"]
            record = next(
                (
                    r.get("value")
                    for r in records
                    if r.get("kind") == "personal_context"
                    and r.get("file") == row.payload
                    and r.get("status") == "captured"
                ),
                None,
            )
    if hashlib.sha256(data).hexdigest() != row.sha256:
        raise ValueError("sealed_changed")
    from tldw_chatbook.DB.private_sqlite import connect_private_sqlite

    with closing(
        connect_private_sqlite("recovery.personal_context.repository", ":memory:")
    ) as connection:
        # An in-memory image cannot be in WAL mode; the bytes on disk are untouched.
        connection.deserialize(data[:18] + b"\x01\x01" + data[20:])
        found = restore_key(
            connection,
            record_value=record,
            target=target,
            protector=_device_protector(),
            rollback=rollback,
        )
    return _isolated(record, *found) if isolated else found


def restore_plan_issue(
    archive,
    doc,
    logical_id: str,
    target: Path,
    *,
    isolated: bool = False,
    rollback: bool = False,
) -> str | None:
    """What the plan says before a restore runs: readable or locked, and why."""
    try:
        return _issue(
            *_archived_key(
                archive, doc, logical_id, target, isolated=isolated, rollback=rollback
            ),
            logical_id,
        )
    except (OSError, KeyError, sqlite3.Error, zipfile.BadZipFile, json.JSONDecodeError):
        raise ValueError("personal_context_validation_unavailable") from None


def stamp_restored_key(
    candidate: Path,
    *,
    record_value,
    target: Path,
    logical_id: str,
    planned: str | None,
    account: str,
    isolated: bool = False,
    rollback: bool = False,
) -> None:
    """Rewrite a staged copy's key reference; nothing is written to the keyring.

    Readable: the copy names ``account``, which must be unused. Locked: the
    copy names the marker. A removed profile names nothing. Only
    ``key_account`` changes. A result other than the reviewed plan's refuses
    before any write. A later rollback that keeps its account writes nothing.
    """
    from tldw_chatbook.DB.private_sqlite import open_recovery_validation

    protector = _device_protector()
    with open_recovery_validation(
        OWNER, candidate, writable=True, with_restrictions=True
    ) as (connection, restrictions):
        value, reason = restore_key(
            connection,
            record_value=record_value,
            target=target,
            protector=protector,
            rollback=rollback,
        )
        if isolated:
            value, reason = _isolated(record_value, value, reason)
        if _issue(value, reason, logical_id) != planned:
            raise ValueError("personal_context_restore_changed")
        if value is None and reason is None:
            if rollback:
                return  # TASK-41122: the copy keeps the account it names
            reference = ""
        elif reason is not None:
            reference = MARKER + reason
        elif _stored_value(protector, account) is not None:
            raise ValueError("personal_context_key_account_in_use")
        else:
            reference = account
        restrictions.stamping_key_account = True
        try:
            with connection:
                connection.execute(
                    "UPDATE profile_meta SET key_account = ? WHERE singleton = 1",
                    (reference,),
                )
        finally:
            restrictions.stamping_key_account = False


def install_restored_keys(archive, doc, plan, candidate: Path) -> None:
    """Write each readable restore's key into its fresh account before publication.

    Set-if-absent and read back; a rerun (``recover --finish``) accepts the same
    value already there. The key is re-derived from the archive and must still
    authenticate; anything else refuses before publication.
    """
    from .key_protector import decode_keyring_material

    for key, target in plan.restore:
        if RESTORE_READABLE + ":" + key not in plan.issues:
            continue
        value, reason = _archived_key(
            archive, doc, key, target, rollback=plan.local_snapshot is not None
        )
        if reason is not None or value is None:
            raise ValueError("personal_context_restore_changed")
        protector = _device_protector()
        account = restore_account(candidate, key)
        material = decode_keyring_material(value)
        existing = _stored_value(protector, account)
        if existing is None:
            protector.install(account, material)
        elif existing != value:
            raise ValueError("personal_context_key_account_in_use")
        if protector.load(account) != material:
            raise ValueError("personal_context_key_install_failed")


def stored_restore_marker(db_path: Path) -> str | None:
    """A live profile's restore marker, read-only; None for anything else.

    The repository reads it when no secure keyring exists, so a restore's
    reason shows instead of the keyring's refusal (TASK-40136). It never
    creates the database.
    """
    from tldw_chatbook.DB.private_sqlite import connect_private_sqlite

    if not Path(db_path).exists():
        return None
    try:
        with closing(
            connect_private_sqlite(
                "recovery.personal_context.repository", db_path, read_only=True
            )
        ) as connection:
            row = connection.execute(
                "SELECT key_account FROM profile_meta "
                "WHERE singleton = 1 AND destroyed = 0"
            ).fetchone()
    except (OSError, ValueError, sqlite3.Error):
        return None
    stored = None if row is None else row[0]
    return stored if isinstance(stored, str) and stored.startswith(MARKER) else None


def forget_restored_keys(plan, candidate: Path) -> None:
    """After a rollback, delete the fresh accounts this restore created (spec Q4).

    Their names are unique to this staging, and the rolled-back database names
    its own account again; nothing else is touched. A keyring that fails here
    leaves an entry no database names, never a failed rollback.
    """
    protector = _device_protector()
    if protector is None:
        return
    prefix = RESTORE_READABLE + ":"
    for issue in plan.issues:
        if issue.startswith(prefix):
            with suppress(Exception):
                protector.delete(restore_account(candidate, issue[len(prefix) :]))


def verify_restored_key(path: Path) -> str | None:
    """After publication: the restored copy opens with the key its account holds.

    On failure only the ``recovery_`` account the restore created is deleted;
    the database stays in place and Personal Context is locked.
    """
    from tldw_chatbook.DB.private_sqlite import connect_private_sqlite

    from .repository_keys import profile_key_authenticates

    try:
        with closing(
            connect_private_sqlite(
                "recovery.personal_context.repository", path, read_only=True
            )
        ) as connection:
            row = connection.execute(
                "SELECT destroyed, key_account FROM profile_meta WHERE singleton = 1"
            ).fetchone()
            if row is None or row[0] or not str(row[1]).startswith(_RECOVERY_ACCOUNT):
                return None
            account = row[1]
            protector = _device_protector()
            if protector is None:
                return KEY_CHECK_UNAVAILABLE
            # A keyring that does not answer raises: that is not a wrong key.
            value = _stored_value(protector, account)
            verdict = (
                False
                if value is None
                else profile_key_authenticates(connection, account, value)
            )
    except (OSError, ValueError, sqlite3.Error):
        return KEY_CHECK_UNAVAILABLE
    if verdict is None:
        return KEY_CHECK_UNAVAILABLE  # could not tell: keep the entry
    if verdict:
        return None
    # Definite: the entry is missing, or its key does not open the copy.
    with suppress(Exception):
        protector.delete(account)
    return KEY_UNVERIFIED


def verify_restored_keys(plan) -> tuple[str, ...]:
    """Check every Personal Context repository a finished restore published."""
    return tuple(
        sorted(
            {
                issue
                for key, path in plan.restore
                if key.count(":") >= 2 and key.split(":")[2] == OWNER
                if (issue := verify_restored_key(path)) is not None
            }
        )
    )


def reencrypt_profile(repository, *, expected_damaged=None) -> str:
    """TASK-40140: re-encrypt a profile so an old archive's key reads no live row.

    Owner decision 2026-11-13: confirming "Review restored profile" calls this
    (``PersonalContextService.reencrypt_after_restore``). Owner decisions
    2026-11-14 and 2026-11-15: the unreadable versions the review showed, by
    kind in ``expected_damaged``, are removed in the same transaction; other
    counts refuse. The old account stays while a recovery copy may name it: its
    later rollback would then open nothing (ADR-126 decision 8). TASK-41120
    records it, and deleting the last such copy deletes it.
    """
    from tldw_chatbook.Backup_Recovery.service_storage import default_control_root

    control = default_control_root()
    listed = _listed(control)
    copies = None if listed is None else _copies_naming(listed)

    def kept(account: str) -> None:
        with suppress(Exception):  # unrecorded, the entry only stays (as before)
            _record_kept(control, account, repository.db_path, copies)

    return repository.reencrypt_profile(
        keep_old_account=copies is None or bool(copies),
        expected_damaged=expected_damaged,
        on_kept=kept if copies else None,
    )


# TASK-41120: an account re-encryption kept for recovery copies is recorded in
# the recovery control root with those copies, and goes with the last of them.
_KEPT = re.compile(r"personal-context-kept-[0-9a-f]{32}\.json")


def _listed(control_root: Path):
    """The listed recovery copies, or None when they cannot be listed."""
    from tldw_chatbook.Backup_Recovery.recovery_copies import list_recovery_copies

    try:
        return list_recovery_copies(control_root)
    except Exception:  # noqa: BLE001 - unreadable copies count as naming it
        return None


def _copies_naming(copies) -> frozenset[str]:
    """Recovery copies that may name a Personal Context account.

    Copies are encrypted, so which account one names cannot be read. One whose
    ciphertext is gone (deleted) or that captured no Personal Context
    repository names none; one whose evidence cannot be read may.
    """
    return frozenset(
        copy.operation_id
        for copy in copies
        if copy.status != "missing"
        and (
            copy.status == "recovery_required"
            or any(key.split(":")[2:3] == [OWNER] for key, _ in copy.coverage)
        )
    )


def _record_kept(control_root: Path, account: str, database, copies) -> None:
    from tldw_chatbook.Backup_Recovery.control_records import _write

    record = {
        "version": 1,
        "account": account,
        "database": str(Path(database).absolute()),
        "copies": sorted(copies),
    }
    name = "personal-context-kept-" + os.urandom(16).hex() + ".json"
    _write(control_root, name, json.dumps(record, sort_keys=True).encode())


def _names_account(database: Path, account: str) -> bool:
    """Whether a live database may name ``account``: the recorded one, or the
    current default one. A missing recorded database may have moved, so it
    counts (review r15pc-rev1); so does any read that cannot tell."""
    from tldw_chatbook.DB.private_sqlite import connect_private_sqlite

    from .paths import get_personal_context_db_path

    if not database.exists():
        return True
    try:
        paths = dict.fromkeys((database, get_personal_context_db_path()))
        for path in paths:
            if not path.exists():
                continue
            with closing(
                connect_private_sqlite(
                    "recovery.personal_context.repository", path, read_only=True
                )
            ) as connection:
                if connection.execute(
                    "SELECT 1 FROM profile_meta WHERE key_account = ?", (account,)
                ).fetchone():
                    return True
    except Exception:  # noqa: BLE001 - could not tell: keep the account
        return True
    return False


def forget_kept_keys(control_root: Path) -> None:
    """After a recovery copy is deleted, delete each kept account that no
    remaining copy may name and no live database names (TASK-41120).

    A record lists the copies that existed at re-encryption. A copy made later
    usually names the new account; if a later rollback revived the kept
    account, the TASK-41122 reinstall covers it (a rollback to a copy whose
    account is gone puts that copy's escrowed key into a fresh account), so
    later copies need no record. While any copy's evidence
    cannot be read (its listed id is not the one recorded), nothing is deleted.
    Never raises: the copy is already gone, and an entry left behind holds
    only an old key that reads no live row.
    """
    from tldw_chatbook.Backup_Recovery.bootstrap import _read
    from tldw_chatbook.Backup_Recovery.native_files import pinned_directory
    from tldw_chatbook.Utils.platform_files import os as native_os

    from .repository_keys import KEY_ACCOUNT

    with suppress(Exception):
        listed = _listed(control_root)
        protector = _device_protector()
        if (
            listed is None
            or protector is None
            or any(copy.status == "recovery_required" for copy in listed)
        ):
            return
        remaining = _copies_naming(listed)
        with pinned_directory(control_root) as parent:
            for name in sorted(native_os.listdir(parent)):
                if not _KEPT.fullmatch(name):
                    continue
                with suppress(Exception):
                    record = _read(parent, name)
                    account = record["account"]
                    if (
                        not KEY_ACCOUNT.fullmatch(account)
                        or remaining & set(record["copies"])
                        or _names_account(Path(record["database"]), account)
                    ):
                        continue
                    protector.delete(account)
                    native_os.unlink(name, dir_fd=parent)
