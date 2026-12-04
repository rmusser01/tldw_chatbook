"""Dedicated encrypted SQLite repository for Personal Context objects."""

from __future__ import annotations

import asyncio
import contextvars
import hashlib
import hmac
import json
import os
import sqlite3
import stat
import threading
import uuid
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from contextlib import (
    AbstractContextManager,
    asynccontextmanager,
    closing,
    contextmanager,
)
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from functools import wraps
from pathlib import Path
from threading import local
from typing import TYPE_CHECKING, Any

from cryptography.exceptions import InvalidTag
from pydantic import BaseModel, ValidationError
from tldw_profile_core import (
    AgentVisibility,
    ActorType,
    ProfileManifest,
    ProfileProposal,
    ProfileRecord,
    ProfileScope,
    ProposalState,
    RecordState,
    ScopeKind,
    SemanticKey,
    SyncMode,
    canonical_bytes,
)
from tldw_profile_core.canonical import canonical_json_bytes

from tldw_chatbook.DB.private_sqlite import connect_private_sqlite
from tldw_chatbook.DB.sql_validation import validate_identifier
from tldw_chatbook.Utils.private_paths import verify_trusted_directory

from .crypto import EncryptedEnvelope, EnvelopeCipher
from .key_protector import (
    KeyringProfileKeyProtector,
    ProfileKeyMaterial,
    ProfileKeyProtector,
    ProfileLockedError,
    canonical_key_protector_id,
)
from .lifecycle import PersonalContextLifecycle, PersonalContextPurgeFenced
from .purge_journal import PurgeJournalError, PurgeJournalVerifier
from .purge_models import (
    PURGE_JOURNAL_PHASES,
    PersonalContextDispatchPolicy,
    PersonalContextDispatchReference,
    PersonalContextOwner,
    PersonalContextPurgeCustodyTarget,
    PersonalContextPurgeJournal,
    PersonalContextPurgeReceipt,
    canonical_key_reference_matches,
    canonical_profile_key_reference,
)
from .repository_keys import RepositoryKeyCustody
from .repository_models import QuarantineEntry
from .runtime_policy import GLOBAL_POLICY_ID

if TYPE_CHECKING:
    from .native_compatibility import ProfileCompatibilityView


SCHEMA_VERSION = 11
_ENVELOPE_SCHEMA_VERSION = 1
_WRAP_NONCE_BYTES = 12
_PEER_ENVELOPE = "chatbook-local-v1"
MAX_UNRESOLVED_PROPOSALS = 200
_COLLECTION_PAGE_SIZE = 128
# Device, inode, owner, mode and link count; size/timestamps track content only.
_STORAGE_IDENTITY_FIELD_COUNT = 5
_REBASELINE_TABLES = ("local_runtime_policy", "local_scope_bindings")
_PROFILE_CONTENT_TABLES = (
    "encrypted_outbox",
    "local_runtime_policy",
    "local_scope_bindings",
    "local_unlinked_scopes",
    "local_undo",
    "local_record_links",
    "object_heads",
    "encrypted_objects",
    "quarantine",
)
_PURGE_CONTENT_TABLES = (
    *_PROFILE_CONTENT_TABLES,
    "first_link_freeze",
    "first_link_rebaseline_commit",
)
_CANONICAL_PURGE_FENCE_SCHEMA = """
    CREATE TABLE canonical_purge_fence (
        singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
        profile_id TEXT NOT NULL,
        source_generation INTEGER NOT NULL CHECK (source_generation >= 0),
        target_generation INTEGER NOT NULL CHECK (target_generation > source_generation),
        journal_identity TEXT NOT NULL
    )
    """
_CANONICAL_KEY_CUSTODY_SCHEMA = """
    CREATE TABLE canonical_key_custody (
        singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
        key_reference TEXT NOT NULL,
        key_protector_id TEXT NOT NULL
    )
    """


def _canonical_key_custody_triggers() -> dict[str, str]:
    """Keep the installation's recorded address immutable, including REPLACE."""
    # Identifiers and operations come only from the fixed enum below.
    return {
        f"canonical_key_custody_{operation.lower()}": (
            f"CREATE TRIGGER canonical_key_custody_{operation.lower()} "  # nosec B608
            f"BEFORE {operation} ON canonical_key_custody "
            "WHEN EXISTS (SELECT 1 FROM canonical_key_custody) BEGIN "
            "SELECT RAISE(ABORT, 'canonical_key_custody_invalid'); END"
        )
        for operation in ("INSERT", "UPDATE", "DELETE")
    }


def _canonical_purge_triggers() -> dict[str, str]:
    """Keep baseline SQL writers fenced, including creation and first-link state."""

    result = {}
    # Identifiers below come only from the fixed canonical owner's table inventory.
    for table in (*_PURGE_CONTENT_TABLES, "profile_meta"):
        for operation in ("INSERT", "UPDATE"):
            name = f"canonical_purge_{table}_{operation.lower()}"
            predicate = "EXISTS (SELECT 1 FROM canonical_purge_fence)"
            if table == "profile_meta" and operation == "UPDATE":
                predicate += (
                    " AND NOT EXISTS (SELECT 1 FROM canonical_purge_fence f "
                    "WHERE OLD.profile_id = f.profile_id AND OLD.destroyed = 0 "
                    "AND OLD.purge_generation = f.source_generation "
                    "AND NEW.profile_id = f.profile_id AND NEW.destroyed = 1 "
                    "AND NEW.purge_generation = f.target_generation "
                    "AND NEW.current_manifest_version = '')"
                )
            result[name] = (
                f"CREATE TRIGGER {name} BEFORE {operation} ON {table} "
                f"WHEN {predicate} BEGIN "
                "SELECT RAISE(ABORT, 'personal_context_purge_fenced'); END"
            )
    for table, operation in (
        ("profile_meta", "DELETE"),
        ("canonical_purge_fence", "INSERT"),
        ("canonical_purge_fence", "UPDATE"),
        ("canonical_purge_fence", "DELETE"),
    ):
        name = f"canonical_purge_{table}_{operation.lower()}"
        result[name] = (
            f"CREATE TRIGGER {name} BEFORE {operation} ON {table} "  # nosec B608
            "WHEN EXISTS (SELECT 1 FROM canonical_purge_fence) BEGIN "
            "SELECT RAISE(ABORT, 'personal_context_purge_fenced'); END"
        )
    return result


_FIRST_LINK_WRITE_PLAN: ContextVar[str | None] = ContextVar(
    "personal_context_first_link_write_plan", default=None
)


class RepositorySchemaError(RuntimeError):
    """Report an unversioned, foreign, or unsupported repository schema."""


class ProfileAlreadyExistsError(RuntimeError):
    """Report an attempt to create a second profile in one installation."""


class ConcurrentProfileUpdateError(RuntimeError):
    """Report a compare-and-set head mismatch."""


class ProfileIntegrityError(RuntimeError):
    """Report an authenticated-envelope or canonical-integrity failure."""


class ProfileDestroyedError(ProfileLockedError):
    """Report an attempt to mutate a durably destroyed profile."""


class ProfileKeyActivationPendingError(ProfileLockedError):
    """Report a committed rebaseline awaiting secure key-store activation."""


class PersonalContextLinkInProgressError(RuntimeError):
    """Reject ordinary writes while an exact first-link review is frozen."""


class ProposalLimitExceededError(RuntimeError):
    """Report that the durable unresolved proposal ceiling was reached."""


class RecordCollisionError(RuntimeError):
    """Report an active semantic-key collision found inside a write transaction."""

    def __init__(self, record_id: str) -> None:
        self.record_id = record_id
        super().__init__("record_collision")


def _validated_rebaseline_identifier(value: str, identifier_type: str) -> str:
    if not validate_identifier(value, identifier_type):
        raise RepositorySchemaError("Personal Context schema is incomplete.")
    return value


@dataclass(frozen=True, slots=True)
class AgentAuthorityFence:
    """Peer-local authority versions that must still match at commit time."""

    scope_id: str
    global_policy_version: str | None
    scope_policy_version: str | None
    binding_version: str | None
    binding_required: bool


@dataclass(slots=True, repr=False)
class _SyncDispatchOwner:
    repository: PersonalContextRepository
    reference: PersonalContextDispatchReference
    initial: AbstractContextManager[None] | None
    pid: int = field(default_factory=os.getpid)
    live: threading.Event = field(default_factory=threading.Event)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def assert_active(self) -> None:
        if self.pid != os.getpid() or not self.live.is_set():
            raise ProfileLockedError("canonical_dispatch_inactive")
        if self.reference.records is None:
            raise ProfileLockedError("canonical_dispatch_owner_invalid")

    def close_initial(self) -> None:
        with self.lock:
            initial, self.initial = self.initial, None
            if initial is not None:
                try:
                    initial.__exit__(None, None, None)
                except BaseException:
                    self.live.clear()
                    raise


_CURRENT_SYNC_DISPATCH: ContextVar[_SyncDispatchOwner | None] = ContextVar(
    "personal_context_sync_dispatch", default=None
)


async def _settle_dispatch_worker(operation: Callable[..., Any], *args: Any) -> None:
    work = asyncio.get_running_loop().run_in_executor(
        None, contextvars.copy_context().run, operation, *args
    )
    cancellation = None
    while not work.done():
        try:
            await asyncio.shield(work)
        except asyncio.CancelledError as error:
            cancellation = cancellation or error
        except Exception:  # noqa: BLE001 - propagate settled failures below, preserving cancellation
            break
    if cancellation is not None:
        # Native retirement/creator-owned SQL must settle before cancellation.
        work.exception()
        raise cancellation
    work.result()


@asynccontextmanager
async def physical_dispatch() -> AsyncIterator[None]:
    """Hand verified preparation ownership to fresh physical-request admission."""
    owner = _CURRENT_SYNC_DISPATCH.get()
    if owner is None:
        yield
        return
    if type(owner) is not _SyncDispatchOwner:
        raise ProfileLockedError("canonical_dispatch_owner_invalid")
    owner.assert_active()
    await _settle_dispatch_worker(owner.close_initial)
    owner.assert_active()
    async with owner.repository.dispatch(owner.reference):
        owner.assert_active()
        yield


@contextmanager
def _standalone_operation(
    db_path: str | os.PathLike[str],
    *,
    receipt_passphrase_provider: Callable[[], str | None] | None = None,
) -> Iterator[None]:
    """Admit content-free recovery SQL without constructing a keyed owner."""

    from .purge_registry import open_purge_registry

    candidate = Path(db_path)
    registry = open_purge_registry(
        data_dir=candidate.absolute().parent,
        canonical_db_path=candidate,
        passphrase_provider=receipt_passphrase_provider,
    )
    owner = PersonalContextOwner(str(candidate), "repository-recovery")
    with registry.lifecycle.mutation(owner):
        registry.lifecycle.assert_admissible(owner)
        yield


def _require_unfenced_standalone_storage(connection: sqlite3.Connection) -> None:
    schema = connection.execute(
        "SELECT singleton, version FROM personal_context_schema"
    ).fetchall()
    if len(schema) != 1 or schema[0][0] != 1:
        raise RepositorySchemaError("Personal Context schema marker is invalid.")
    PersonalContextRepository._verify_storage_catalog(connection, schema[0][1])
    if (
        connection.execute(
            "SELECT 1 FROM sqlite_schema WHERE name = 'canonical_purge_fence'"
        ).fetchone()
        and connection.execute("SELECT 1 FROM canonical_purge_fence").fetchone()
    ):
        raise PersonalContextPurgeFenced()


def _first_link_apply_recovery_state(
    connection: sqlite3.Connection,
    *,
    plan_id: str,
    target_profile_id: str,
    target_integrity_key_id: str,
    target_key_record_id: str,
    target_purge_generation: int,
) -> tuple[str, int | None]:
    """Classify only metadata still owned by the current canonical generation."""

    marker = connection.execute(
        "SELECT * FROM first_link_rebaseline_commit WHERE singleton = 1"
    ).fetchone()
    freeze = connection.execute(
        "SELECT * FROM first_link_freeze WHERE singleton = 1"
    ).fetchone()
    meta = connection.execute(
        "SELECT profile_id, purge_generation, destroyed FROM profile_meta "
        "WHERE singleton = 1"
    ).fetchone()
    versions = {
        int(row["key_version"])
        for row in connection.execute(
            "SELECT DISTINCT key_version FROM encrypted_objects"
        )
    }
    if (
        meta is None
        or meta["destroyed"] != 0
        or (freeze is not None and freeze["plan_id"] != plan_id)
    ):
        return ("ambiguous", None)
    if marker is not None:
        exact = (
            marker["plan_id"] == plan_id
            and marker["target_profile_id"] == target_profile_id == meta["profile_id"]
            and marker["target_integrity_key_id"] == target_integrity_key_id
            and marker["target_key_record_id"] == target_key_record_id
            and int(marker["target_purge_generation"])
            == target_purge_generation
            == int(meta["purge_generation"])
            and int(marker["rebaseline_version"]) >= 1
            and versions == {int(marker["rebaseline_version"])}
        )
        return (
            ("committed", int(marker["rebaseline_version"]))
            if exact
            else ("ambiguous", None)
        )
    if (
        freeze is not None
        and freeze["source_profile_id"] is not None
        and freeze["source_purge_generation"] is not None
        and freeze["source_key_version"] is not None
        and meta["profile_id"] == freeze["source_profile_id"]
        and int(meta["purge_generation"]) == int(freeze["source_purge_generation"])
        and versions == {int(freeze["source_key_version"])}
    ):
        return ("uncommitted", None)
    return ("ambiguous", None)


def first_link_apply_recovery_state_for_custody(
    db_path: str | os.PathLike[str],
    *,
    plan_id: str,
    target_profile_id: str,
    target_integrity_key_id: str,
    target_key_record_id: str,
    target_purge_generation: int,
    receipt_passphrase_provider: Callable[[], str | None] | None = None,
) -> tuple[str, int | None]:
    """Read existing canonical evidence before interrupted staged-key access."""

    with _standalone_operation(
        db_path, receipt_passphrase_provider=receipt_passphrase_provider
    ):
        try:
            with closing(
                connect_private_sqlite(
                    "personal_context.repository",
                    db_path,
                    read_only=True,
                    must_exist=True,
                )
            ) as connection:
                connection.row_factory = sqlite3.Row
                connection.execute("BEGIN")
                _require_unfenced_standalone_storage(connection)
                return _first_link_apply_recovery_state(
                    connection,
                    plan_id=plan_id,
                    target_profile_id=target_profile_id,
                    target_integrity_key_id=target_integrity_key_id,
                    target_key_record_id=target_key_record_id,
                    target_purge_generation=target_purge_generation,
                )
        except (
            OSError, sqlite3.Error, TypeError, ValueError,
            PurgeJournalError, RepositorySchemaError,
        ):
            raise ProfileLockedError("personal_context_link_recovery_stale") from None


def profile_presence_hint(
    db_path: str | os.PathLike[str],
    *,
    receipt_passphrase_provider: Callable[[], str | None] | None = None,
) -> bool:
    """Read only content-free profile presence without creating or migrating."""

    candidate = Path(db_path)
    try:
        if not candidate.is_file():
            return False
        with (
            _standalone_operation(
                candidate, receipt_passphrase_provider=receipt_passphrase_provider
            ),
            closing(
                connect_private_sqlite(
                    "personal_context.repository",
                    candidate,
                    read_only=True,
                    must_exist=True,
                )
            ) as connection,
        ):
            table = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' "
                "AND name = 'profile_meta'"
            ).fetchone()
            if table is None:
                return False
            row = connection.execute(
                "SELECT destroyed FROM profile_meta WHERE singleton = 1"
            ).fetchone()
        return row is not None and row[0] == 0
    except (OSError, sqlite3.Error, TypeError, ValueError, ProfileLockedError):
        return False


def release_first_link_freeze_for_recovery(
    db_path: str | os.PathLike[str],
    *,
    plan_id: str,
    receipt_passphrase_provider: Callable[[], str | None] | None = None,
) -> bool:
    """Release one content-free freeze while encrypted profile access is locked."""

    candidate = Path(db_path)
    if not candidate.is_file():
        return False
    with (
        _standalone_operation(
            candidate, receipt_passphrase_provider=receipt_passphrase_provider
        ),
        closing(
            connect_private_sqlite(
                "personal_context.repository",
                candidate,
                read_only=False,
                must_exist=True,
            )
        ) as connection,
        connection,
    ):
        connection.execute("BEGIN IMMEDIATE")
        table = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' "
            "AND name = 'first_link_freeze'"
        ).fetchone()
        if table is None:
            return False
        _require_unfenced_standalone_storage(connection)
        deleted = connection.execute(
            "DELETE FROM first_link_freeze WHERE singleton = 1 AND plan_id = ?",
            (plan_id,),
        )
    return deleted.rowcount == 1


_LOCAL_UNDO_SCHEMA = """
    CREATE TABLE local_undo (
        undo_id TEXT PRIMARY KEY,
        record_id TEXT NOT NULL,
        encrypted_undo_version TEXT NOT NULL,
        expires_at TEXT NOT NULL,
        created_at TEXT NOT NULL
    )
    """
_LOCAL_RECORD_LINK_SCHEMA = """
    CREATE TABLE local_record_links (
        record_id TEXT PRIMARY KEY,
        encrypted_link_version TEXT NOT NULL
    )
    """
_LOCAL_UNLINKED_SCOPE_SCHEMA = """
    CREATE TABLE IF NOT EXISTS local_unlinked_scopes (
        scope_id TEXT PRIMARY KEY,
        reviewed_plan_id TEXT NOT NULL
    )
    """
_FIRST_LINK_REBASELINE_SCHEMA = """
    CREATE TABLE IF NOT EXISTS first_link_rebaseline_commit (
        singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
        plan_id TEXT NOT NULL,
        target_profile_id TEXT NOT NULL,
        target_integrity_key_id TEXT NOT NULL,
        target_key_record_id TEXT NOT NULL,
        target_purge_generation INTEGER NOT NULL,
        rebaseline_version INTEGER NOT NULL,
        created_at TEXT NOT NULL
    )
    """


_SCHEMA_STATEMENTS = (
    """
    CREATE TABLE personal_context_schema (
        singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
        version INTEGER NOT NULL
    )
    """,
    """
    CREATE TABLE profile_meta (
        singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
        profile_id TEXT NOT NULL,
        purge_generation INTEGER NOT NULL,
        destroyed INTEGER NOT NULL DEFAULT 0,
        current_manifest_version TEXT NOT NULL,
        created_at TEXT NOT NULL,
        key_account TEXT NOT NULL DEFAULT ''
    )
    """,
    """
    CREATE TABLE encrypted_objects (
        object_type TEXT NOT NULL,
        object_id TEXT NOT NULL,
        version_id TEXT NOT NULL,
        scope_id TEXT,
        is_tombstone INTEGER NOT NULL DEFAULT 0,
        algorithm TEXT NOT NULL,
        nonce BLOB NOT NULL,
        ciphertext BLOB NOT NULL,
        wrapped_dek BLOB NOT NULL,
        key_version INTEGER NOT NULL,
        integrity_tag TEXT NOT NULL,
        created_at TEXT NOT NULL,
        PRIMARY KEY (object_type, object_id, version_id)
    )
    """,
    """
    CREATE TABLE object_heads (
        object_type TEXT NOT NULL,
        object_id TEXT NOT NULL,
        version_id TEXT NOT NULL,
        PRIMARY KEY (object_type, object_id)
    )
    """,
    """
    CREATE TABLE local_runtime_policy (
        scope_id TEXT PRIMARY KEY,
        encrypted_policy_version TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE local_scope_bindings (
        scope_id TEXT PRIMARY KEY,
        encrypted_binding_version TEXT NOT NULL
    )
    """,
    _LOCAL_UNLINKED_SCOPE_SCHEMA,
    _LOCAL_UNDO_SCHEMA,
    _LOCAL_RECORD_LINK_SCHEMA,
    """
    CREATE TABLE encrypted_outbox (
        outbox_id TEXT PRIMARY KEY,
        sequence INTEGER NOT NULL UNIQUE,
        object_type TEXT NOT NULL,
        object_id TEXT NOT NULL,
        version_id TEXT NOT NULL,
        envelope_version TEXT NOT NULL,
        status TEXT NOT NULL,
        created_at TEXT NOT NULL,
        destination_envelope_id TEXT,
        quarantine_reason TEXT,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE quarantine (
        quarantine_id TEXT PRIMARY KEY,
        object_type TEXT NOT NULL,
        object_id TEXT NOT NULL,
        version_id TEXT,
        reason_code TEXT NOT NULL,
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE first_link_freeze (
        singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
        plan_id TEXT NOT NULL,
        snapshot_token TEXT NOT NULL,
        source_profile_id TEXT NOT NULL,
        source_purge_generation INTEGER NOT NULL,
        source_key_version INTEGER NOT NULL,
        created_at TEXT NOT NULL
    )
    """,
    _FIRST_LINK_REBASELINE_SCHEMA,
    "CREATE INDEX quarantine_object_idx ON quarantine(object_type, object_id, version_id)",
    _CANONICAL_PURGE_FENCE_SCHEMA,
    *_canonical_purge_triggers().values(),
    _CANONICAL_KEY_CUSTODY_SCHEMA,
    *_canonical_key_custody_triggers().values(),
)


def _now() -> datetime:
    now = datetime.now(UTC)
    return now.replace(microsecond=now.microsecond // 1000 * 1000)


def _now_text() -> str:
    return _now().isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _uuid(label: str) -> str:
    return f"{label}-{uuid.uuid4()}"


def _admitted_operation(function: Callable[..., Any]) -> Callable[..., Any]:
    """Keep one logical canonical call admitted through decryption and custody."""

    @wraps(function)
    def admitted(
        repository: PersonalContextRepository, *args: Any, **kwargs: Any
    ) -> Any:
        with repository._operation():
            return function(repository, *args, **kwargs)

    return admitted


class PersonalContextRepository(RepositoryKeyCustody):
    """Persist canonical profile objects as independently encrypted versions."""

    def __init__(
        self,
        db_path: str | os.PathLike[str],
        *,
        key_protector: ProfileKeyProtector | None = None,
        recovery_integrity_key: bytes | None = None,
        expected_recovery_profile_id: str | None = None,
        receipt_passphrase_provider: Callable[[], str | None] | None = None,
    ) -> None:
        if (recovery_integrity_key is None) != (expected_recovery_profile_id is None):
            raise ValueError("link_recovery_binding_incomplete")
        if recovery_integrity_key is not None and (
            not isinstance(recovery_integrity_key, bytes)
            or len(recovery_integrity_key) != 32
        ):
            raise ValueError("link_recovery_integrity_key_invalid")
        if expected_recovery_profile_id is not None and (
            not isinstance(expected_recovery_profile_id, str)
            or not expected_recovery_profile_id
            or len(expected_recovery_profile_id) > 512
        ):
            raise ValueError("link_recovery_profile_id_invalid")
        selected_path = Path(db_path)
        owner = PersonalContextOwner(str(selected_path), "repository-bootstrap")
        self.db_path = Path(owner.canonical_db_path)
        self._profile_ref = canonical_profile_key_reference(owner)
        self._keys: ProfileKeyMaterial | None = None
        self._purge_recovery_only = False
        self._bound_identity: tuple[str, int, int] | None = None
        self._bound_account: str | None = None
        self._owner_binding_ready = False
        self._key_custody: tuple[str, str] | None = None
        self._operation_local = threading.local()
        self._read_operation = local()

        from .purge_registry import open_purge_registry

        self._purge_registry = open_purge_registry(
            data_dir=selected_path.absolute().parent,
            canonical_db_path=selected_path,
            passphrase_provider=receipt_passphrase_provider,
        )
        self._lifecycle = self._purge_registry.lifecycle
        self._owner = owner

        with self._lifecycle.mutation(owner):
            self._lifecycle.assert_admissible(owner)
            self._protector = key_protector or self._or_marker(KeyringProfileKeyProtector)
            self._protector_id = canonical_key_protector_id(
                self._protector, canonical_db_path=self.db_path
            )
            with self._transaction(full_durability=True) as connection:
                is_new = self._inspect_schema(connection, migrate=False)
                source = self._bootstrap_state(connection, is_new=is_new)
                source_version = source[0]
                had_purge_schema = connection.execute(
                    "SELECT 1 FROM sqlite_schema WHERE name = 'canonical_purge_fence'"
                ).fetchone() is not None
                # Dev structurally upgrades a recognized store even if its key
                # cannot be loaded. Do not stamp custody until authentication.
                if not is_new and not had_purge_schema:
                    self._inspect_schema(connection)
                snapshot = self._bootstrap_state(connection, is_new=is_new)
                version, meta, custody, versions = snapshot
                storage_identity = self.storage_signature()[1][
                    :_STORAGE_IDENTITY_FIELD_COUNT
                ]
            if version == 10 and custody is None:
                raise ProfileLockedError("canonical_key_custody_unknown")
            if custody is not None and custody[1] != self._protector_id:
                raise ProfileLockedError("canonical_key_custody_changed")

            account = None
            protected = None
            if meta is not None and not meta[3]:
                stored = meta[5]
                if stored == "" and source_version == 9 and not had_purge_schema:
                    # The Dev v9 legacy lookup used the original absolute path.
                    account = "personal-context:" + hashlib.sha256(
                        os.fsencode(str(selected_path.absolute()))
                    ).hexdigest()
                else:
                    account = self._named_key_account(stored)
                protected = self._protector.load(account)
            keys = protected
            if recovery_integrity_key is not None:
                if protected is None or len(versions) != 1:
                    raise ProfileLockedError("Interrupted profile link rebaseline is incomplete.")
                keys = ProfileKeyMaterial(
                    protected.encryption_key, recovery_integrity_key, versions[0]
                )
            if (
                meta is not None and meta[3] and had_purge_schema
                and version in (9, 10) and not meta[6] and custody is None
            ):
                raise ProfileLockedError("canonical_key_custody_unknown")

            self._lifecycle.assert_admissible(owner)
            if self._current_protector_id() != self._protector_id:
                raise ProfileLockedError("canonical_key_custody_changed")
            with self._transaction(full_durability=True) as connection:
                still_new = self._inspect_schema(connection, migrate=False)
                current_identity = self.storage_signature()[1][:_STORAGE_IDENTITY_FIELD_COUNT]
                if (
                    current_identity != storage_identity
                    or self._bootstrap_state(connection, is_new=still_new) != snapshot
                ):
                    raise ProfileLockedError("personal_context_bootstrap_changed")
                if still_new:
                    self._initialize_schema(connection)
                elif version != SCHEMA_VERSION:
                    self._inspect_schema(connection)
                if keys is not None:
                    try:
                        decoded = self._authenticate_keys(connection, keys)
                    except ProfileLockedError as exc:
                        if isinstance(exc.__context__, ProfileIntegrityError):
                            exc.reason_code = "personal_context_key_mismatch"
                        raise
                    if expected_recovery_profile_id is not None and (
                        decoded is None
                        or decoded.value.profile_id != expected_recovery_profile_id
                        or decoded.schema_version != 1
                    ):
                        raise ProfileLockedError("Interrupted profile link binding could not be authenticated.")
                    connection.execute(
                        "UPDATE profile_meta SET key_account = ? "
                        "WHERE singleton = 1 AND key_account = ''",
                        (account,),
                    )
                    self._record_key_custody(connection, account)
                self._bound_identity = self._canonical_identity(connection)
                self._bound_account = self._stored_key_account(connection)
                self._key_custody = self._read_key_custody(connection, allow_absent=True)
            self._owner_binding_ready = True
            if recovery_integrity_key is not None:
                try:
                    self._lifecycle.assert_admissible(owner)
                    self._protector.replace(account, keys)
                except BaseException:
                    self._keys = protected
                    raise

    def _current_protector_id(self) -> str:
        return canonical_key_protector_id(self._protector, canonical_db_path=self.db_path)

    def _bootstrap_state(
        self, connection: sqlite3.Connection, *, is_new: bool
    ) -> tuple:
        """Capture source identity and custody before any protected-store I/O."""
        if is_new:
            return None, None, None, ()
        version = connection.execute(
            "SELECT version FROM personal_context_schema"
        ).fetchone()[0]
        columns = {row[1] for row in connection.execute("PRAGMA table_info(profile_meta)")}
        named = "key_account" in columns
        rows = connection.execute(
            "SELECT singleton, profile_id, purge_generation, destroyed, "
            "current_manifest_version" + (", key_account" if named else ", ''")
            + " FROM profile_meta"
        ).fetchall()
        if len(rows) > 1 or (rows and rows[0][0] != 1):
            raise RepositorySchemaError("Personal Context profile identity is invalid.")
        meta = (*rows[0], named) if rows else None
        custody = self._read_key_custody(connection, allow_absent=True) if version >= 10 else None
        versions = tuple(
            row[0] for row in connection.execute(
                "SELECT DISTINCT key_version FROM encrypted_objects ORDER BY key_version"
            )
        )
        return version, meta, custody, versions

    @staticmethod
    def _stored_key_account(connection: sqlite3.Connection) -> str | None:
        row = connection.execute(
            "SELECT key_account FROM profile_meta WHERE singleton = 1"
        ).fetchone()
        return None if row is None else row[0]

    def _record_key_custody(self, connection: sqlite3.Connection, account: str) -> None:
        # Record the first authenticated address only; never relabel old proof.
        if self._read_key_custody(connection, allow_absent=True) is None:
            connection.execute(
                "INSERT INTO canonical_key_custody VALUES (1, ?, ?)",
                (account, self._protector_id),
            )

    def _read_key_custody(
        self, connection: sqlite3.Connection, *, allow_absent: bool = False
    ) -> tuple[str, str] | None:
        rows = connection.execute(
            "SELECT singleton, key_reference, key_protector_id FROM canonical_key_custody"
        ).fetchall()
        if not rows and allow_absent and not self._purge_recovery_only:
            return None
        if len(rows) != 1 or rows[0][0] != 1:
            raise PurgeJournalError()
        reference, protector_id = rows[0][1:]
        if not isinstance(reference, str) or not isinstance(protector_id, str):
            raise PurgeJournalError()
        if self._purge_recovery_only:
            if protector_id.startswith("profile-key-keyring-v1:"):
                raise ProfileLockedError("canonical_key_custody_unproven")
            try:
                PersonalContextPurgeCustodyTarget(
                    "canonical", self._owner, key_reference=reference,
                    key_protector_id=protector_id,
                )
            except (TypeError, ValueError):
                raise PurgeJournalError() from None
            # P v10 recorded the fixed account without a profile_meta lookup hint.
            columns = {row[1] for row in connection.execute("PRAGMA table_info(profile_meta)")}
            active = (
                self._stored_key_account(connection)
                if "key_account" in columns
                else canonical_profile_key_reference(self._owner)
            )
            if active != reference:
                raise ProfileLockedError("canonical_key_custody_unproven")
        return reference, protector_id

    def _authenticate_keys(
        self, connection: sqlite3.Connection, keys: ProfileKeyMaterial,
        *, storage_version: int = SCHEMA_VERSION,
    ):
        """Adopt keys only when they authenticate the canonical manifest head."""
        previous = self._keys
        self._keys = keys
        try:
            return self._manifest_on_connection(
                connection,
                consumer_id="repository._authenticate_keys",
                storage_version=storage_version,
            )
        except BaseException:
            self._keys = previous
            raise

    def _connect(self, *, existing_only: bool = False) -> sqlite3.Connection:
        """Open a new owner-checked autocommit connection for this operation."""

        connection = connect_private_sqlite(
            "personal_context.repository",
            self.db_path,
            isolation_level=None,
            read_only=existing_only,
            must_exist=existing_only or self._purge_recovery_only,
        )
        try:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA busy_timeout = 5000")
            secure_delete = connection.execute("PRAGMA secure_delete = ON").fetchone()
            if secure_delete is None or int(secure_delete[0]) != 1:
                raise ProfileIntegrityError(
                    "Personal Context requires SQLite secure deletion."
                )
            connection.execute("PRAGMA foreign_keys = ON")
            return connection
        except BaseException:
            connection.close()
            raise

    @staticmethod
    def _canonical_identity(
        connection: sqlite3.Connection,
    ) -> tuple[str, int, int] | None:
        """Read the owning database's bounded empty/active/removed identity."""

        rows = connection.execute(
            "SELECT singleton, profile_id, purge_generation, destroyed "
            "FROM profile_meta"
        ).fetchall()
        if not rows:
            return None
        row = rows[0]
        if (
            len(rows) != 1
            or row["singleton"] != 1
            or not isinstance(row["profile_id"], str)
            or not row["profile_id"]
            or type(row["purge_generation"]) is not int
            or row["purge_generation"] < 0
            or type(row["destroyed"]) is not int
            or row["destroyed"] not in (0, 1)
        ):
            raise ProfileLockedError("personal_context_owner_invalid")
        return row["profile_id"], row["purge_generation"], row["destroyed"]

    def _assert_canonical_owner(self, connection: sqlite3.Connection) -> None:
        """Do not let a cached handle borrow a successor's content keys."""
        if not self._owner_binding_ready:
            return
        identity = self._canonical_identity(connection)
        if identity != self._bound_identity or self._stored_key_account(connection) != self._bound_account:
            self._keys = None
            if identity is not None and identity[2] and self._bound_identity is not None and identity[0] == self._bound_identity[0]:
                raise ProfileDestroyedError("The Personal Context profile was destroyed.")
            raise ProfileLockedError("personal_context_owner_stale")
        if identity is not None and not identity[2]:
            self._authenticate_keys(connection, self._require_keys())

    def storage_signature(self) -> tuple:
        """Read content-free identity/change metadata under the trusted path guard.

        This can invalidate an absent-state cache; it never grants profile access.
        SQLite sidecars may be created or retired by another connection.

        Returns:
            Parent identity followed by DB, WAL, SHM and journal metadata tuples.
            Missing or content-neutral sidecars are represented by None.
        """

        verify_trusted_directory(self.db_path.parent, allow_shared_sticky=False)
        parent = self.db_path.parent.stat()
        metadata = [(parent.st_dev, parent.st_ino, parent.st_uid, parent.st_mode)]
        for suffix in ("", "-wal", "-shm", "-journal"):
            try:
                observed = Path(f"{self.db_path}{suffix}").lstat()
            except FileNotFoundError:
                if not suffix:
                    raise
                metadata.append(None)
                continue
            if (
                not stat.S_ISREG(observed.st_mode)
                or observed.st_nlink != 1
                or (
                    os.name == "posix"
                    and (
                        observed.st_uid != os.geteuid()
                        or stat.S_IMODE(observed.st_mode) != 0o600
                    )
                )
            ):
                raise ProfileIntegrityError(
                    "Personal Context storage authority changed."
                )
            # SHM contains coordination, not committed data. Opening a WAL reader
            # creates SHM and an empty WAL; their retirement must not defeat an
            # absent cache. Still validate their ownership/privacy above.
            if suffix == "-shm" or (suffix and observed.st_size == 0):
                metadata.append(None)
                continue
            metadata.append(
                (
                    observed.st_dev,
                    observed.st_ino,
                    observed.st_uid,
                    observed.st_mode,
                    observed.st_nlink,
                    observed.st_size,
                    observed.st_mtime_ns,
                    observed.st_ctime_ns,
                )
            )
        return tuple(metadata)

    @contextmanager
    def operation(self) -> Iterator[None]:
        """Reuse one lazy autocommit read connection within this synchronous thread.

        Nested operations borrow the outer lifetime. Mutations retain their own
        transactions; no read snapshot spans the live authorization fences.

        Returns:
            A context manager yielding None and closing its owned read connection
            when the outermost operation exits, including on errors.
        """

        if getattr(self._read_operation, "state", None) is not None:
            yield
            return
        state = {"connection": None, "identity": None}
        self._read_operation.state = state
        try:
            yield
        finally:
            del self._read_operation.state
            if state["connection"] is not None:
                state["connection"].close()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        state = getattr(self._read_operation, "state", None)
        if state is None:
            with closing(self._connect()) as connection:
                yield connection
            return
        signature = self.storage_signature()
        # Content/WAL changes are expected: final fences must observe them live.
        identity = signature[0], signature[1][:_STORAGE_IDENTITY_FIELD_COUNT]
        if state["connection"] is None:
            state["connection"] = self._connect()
            state["identity"] = identity
            signature = self.storage_signature()
            identity = signature[0], signature[1][:_STORAGE_IDENTITY_FIELD_COUNT]
        if identity != state["identity"]:
            raise ProfileIntegrityError("Personal Context storage identity changed.")
        yield state["connection"]

    def _iter_head_rows(
        self,
        object_type: str,
        *,
        consumer_id: str,
        connection: sqlite3.Connection | None = None,
    ) -> Iterator[sqlite3.Row]:
        """Yield bounded pages from one guarded read snapshot."""
        if object_type not in {"record", "scope", "proposal"}:
            raise ValueError("Unsupported collection object type.")
        if connection is None:
            with self._read_connection(consumer_id=consumer_id) as owned:
                yield from self._iter_head_rows(
                    object_type, consumer_id=consumer_id, connection=owned
                )
            return
        self._require_legacy_on_connection(
            connection, consumer_id=consumer_id, allow_absent=True
        )
        after_object_id = ""
        while True:
            rows = connection.execute(
                "SELECT encrypted_objects.* FROM object_heads "
                "JOIN encrypted_objects USING (object_type, object_id, version_id) "
                "WHERE object_type = ? AND object_id > ? ORDER BY object_id LIMIT ?",
                (object_type, after_object_id, _COLLECTION_PAGE_SIZE),
            ).fetchall()
            if not rows:
                return
            yield from rows
            after_object_id = rows[-1]["object_id"]

    def close(self) -> None:
        """Close the repository; operations own no persistent connection."""

    @_admitted_operation
    def current_key_version(self) -> int:
        """Return the active authenticated profile-key generation."""

        return self._require_keys().key_version

    @_admitted_operation
    def is_destroyed(self) -> bool:
        """Return the content-free durable local-removal marker."""

        with self._connection() as connection:
            row = connection.execute(
                "SELECT destroyed FROM profile_meta WHERE singleton = 1"
            ).fetchone()
        return row is not None and bool(row["destroyed"])

    def _inspect_schema(
        self, connection: sqlite3.Connection, *, migrate: bool = True
    ) -> bool:
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' "
                "AND name NOT LIKE 'sqlite_%'"
            )
        }
        if not tables:
            return True
        if "personal_context_schema" not in tables:
            raise RepositorySchemaError(
                "Refusing to open a nonempty unversioned or foreign database."
            )
        rows = connection.execute(
            "SELECT singleton, version FROM personal_context_schema"
        ).fetchall()
        if len(rows) != 1 or rows[0]["singleton"] != 1:
            raise RepositorySchemaError("Personal Context schema marker is invalid.")
        version = rows[0]["version"]
        if type(version) is not int or not 1 <= version <= SCHEMA_VERSION:
            raise RepositorySchemaError(
                f"Unsupported Personal Context schema version: {version!r}."
            )
        v1_expected = {
            "personal_context_schema",
            "profile_meta",
            "encrypted_objects",
            "object_heads",
            "local_runtime_policy",
            "local_scope_bindings",
            "encrypted_outbox",
            "quarantine",
        }
        if not v1_expected.issubset(tables):
            raise RepositorySchemaError("Personal Context schema is incomplete.")
        if version >= 8:
            self._verify_storage_catalog(connection, version)
        if "canonical_purge_fence" in tables:
            self._verify_purge_schema(connection)
            if (
                not self._purge_recovery_only
                and connection.execute("SELECT 1 FROM canonical_purge_fence").fetchone()
            ):
                raise PersonalContextPurgeFenced()
        if "canonical_key_custody" in tables:
            self._verify_key_custody_schema(connection)
        if not migrate:
            return False
        if version == 1:
            connection.execute(_LOCAL_UNDO_SCHEMA)
            connection.execute(_LOCAL_RECORD_LINK_SCHEMA)
            version = 2
            tables.add("local_undo")
            tables.add("local_record_links")
        if version == 2:
            outbox_columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(encrypted_outbox)")
            }
            for column_name, definition in (
                ("destination_envelope_id", "destination_envelope_id TEXT"),
                ("quarantine_reason", "quarantine_reason TEXT"),
                ("updated_at", "updated_at TEXT"),
            ):
                if column_name not in outbox_columns:
                    connection.execute(
                        f"ALTER TABLE encrypted_outbox ADD COLUMN {definition}"
                    )
            connection.execute(
                "UPDATE encrypted_outbox SET updated_at = created_at "
                "WHERE updated_at IS NULL"
            )
            version = 3
        if version == 3:
            outbox_columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(encrypted_outbox)")
            }
            if "sequence" not in outbox_columns:
                connection.execute(
                    "ALTER TABLE encrypted_outbox ADD COLUMN sequence INTEGER"
                )
            rows = connection.execute(
                "SELECT outbox_id FROM encrypted_outbox ORDER BY created_at, rowid"
            ).fetchall()
            for sequence, row in enumerate(rows, start=1):
                connection.execute(
                    "UPDATE encrypted_outbox SET sequence = ? WHERE outbox_id = ?",
                    (sequence, row["outbox_id"]),
                )
            connection.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS encrypted_outbox_sequence_idx "
                "ON encrypted_outbox(sequence)"
            )
            if (
                connection.execute(
                    "SELECT 1 FROM encrypted_outbox WHERE sequence IS NULL LIMIT 1"
                ).fetchone()
                is not None
            ):
                raise RepositorySchemaError("Personal Context outbox order is invalid.")
            version = 4
        if version == 4:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS first_link_freeze (
                    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                    plan_id TEXT NOT NULL,
                    snapshot_token TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            version = 5
            tables.add("first_link_freeze")
        if version == 5:
            connection.execute(_LOCAL_UNLINKED_SCOPE_SCHEMA)
            version = 6
            tables.add("local_unlinked_scopes")
        if version == 6:
            freeze_columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(first_link_freeze)")
            }
            for column, definition in (
                ("source_profile_id", "TEXT"),
                ("source_purge_generation", "INTEGER"),
                ("source_key_version", "INTEGER"),
            ):
                if column not in freeze_columns:
                    connection.execute(
                        f"ALTER TABLE first_link_freeze ADD COLUMN {column} {definition}"
                    )
            connection.execute(_FIRST_LINK_REBASELINE_SCHEMA)
            version = 7
            tables.add("first_link_rebaseline_commit")
        if version == 7:
            marker_columns = {
                row["name"]
                for row in connection.execute(
                    "PRAGMA table_info(first_link_rebaseline_commit)"
                )
            }
            if "target_key_record_id" not in marker_columns:
                connection.execute(
                    "ALTER TABLE first_link_rebaseline_commit "
                    "ADD COLUMN target_key_record_id TEXT"
                )
            version = 8
        if version == 8:
            self._verify_storage_catalog(connection, version)
        if "canonical_purge_fence" not in tables:
            connection.execute(_CANONICAL_PURGE_FENCE_SCHEMA)
            for statement in _canonical_purge_triggers().values():
                connection.execute(statement)
        if "canonical_key_custody" not in tables:
            connection.execute(_CANONICAL_KEY_CUSTODY_SCHEMA)
            for statement in _canonical_key_custody_triggers().values():
                connection.execute(statement)
        self._add_key_account_column(connection)
        self._verify_storage_catalog(connection, SCHEMA_VERSION)
        connection.execute(
            "UPDATE personal_context_schema SET version = ? WHERE singleton = 1",
            (SCHEMA_VERSION,),
        )
        if not {
            "local_undo",
            "local_record_links",
            "local_unlinked_scopes",
            "first_link_rebaseline_commit",
        }.issubset(tables):
            raise RepositorySchemaError("Personal Context schema is incomplete.")
        profile_meta_columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(profile_meta)")
        }
        if not {"destroyed", "key_account"}.issubset(profile_meta_columns):
            raise RepositorySchemaError("Personal Context schema is incomplete.")
        return False

    @staticmethod
    def _verify_storage_catalog(connection: sqlite3.Connection, version: int) -> None:
        from .recovery import canonical_storage_catalogs

        actual = tuple(
            row[0] for row in connection.execute(
                "SELECT sql FROM sqlite_schema WHERE sql IS NOT NULL "
                "ORDER BY type, name LIMIT 100"
            )
        )
        if (version, actual) not in canonical_storage_catalogs():
            raise RepositorySchemaError("Personal Context storage catalog is unsupported.")

    def _initialize_schema(self, connection: sqlite3.Connection) -> None:
        for statement in _SCHEMA_STATEMENTS:
            connection.execute(statement)
        connection.execute(
            "INSERT INTO personal_context_schema(singleton, version) VALUES (1, ?)",
            (SCHEMA_VERSION,),
        )

    @staticmethod
    def _verify_purge_schema(connection: sqlite3.Connection) -> None:
        """Reject newer markers with missing or modified durable owner guards."""

        table = connection.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' "
            "AND name = 'canonical_purge_fence'"
        ).fetchone()
        triggers = {
            row[0]: row[1]
            for row in connection.execute(
                "SELECT name, sql FROM sqlite_master WHERE type = 'trigger' "
                "AND name GLOB 'canonical_purge_*'"
            )
        }
        if (
            table is None
            or table[0].strip() != _CANONICAL_PURGE_FENCE_SCHEMA.strip()
            or any(
                triggers.get(name) != sql
                for name, sql in _canonical_purge_triggers().items()
            )
        ):
            raise PurgeJournalError()

    @staticmethod
    def _verify_key_custody_schema(connection: sqlite3.Connection) -> None:
        table = connection.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' "
            "AND name = 'canonical_key_custody'"
        ).fetchone()
        triggers = {
            row[0]: row[1]
            for row in connection.execute(
                "SELECT name, sql FROM sqlite_master WHERE type = 'trigger' "
                "AND name GLOB 'canonical_key_custody_*'"
            )
        }
        if (
            table is None
            or table[0].strip() != _CANONICAL_KEY_CUSTODY_SCHEMA.strip()
            or any(
                triggers.get(name) != sql
                for name, sql in _canonical_key_custody_triggers().items()
            )
        ):
            raise PurgeJournalError()

    @staticmethod
    def _set_full_durability(connection: sqlite3.Connection) -> None:
        """Require checked FULL outside SQL before a control transaction starts."""

        if connection.in_transaction:
            raise PurgeJournalError()
        connection.execute("PRAGMA synchronous = FULL")
        if connection.execute("PRAGMA synchronous").fetchone()[0] != 2:
            raise PurgeJournalError()

    @classmethod
    def for_server_purge(
        cls,
        *,
        owner: PersonalContextOwner,
        lifecycle: PersonalContextLifecycle,
        journal_verifier: PurgeJournalVerifier,
    ) -> PersonalContextRepository:
        """Compose keyless recovery only; do not bootstrap or open canonical SQL.

        Authority is reloaded on each control operation while the service holds
        the same lifecycle. No ordinary operation or key custody is available.
        """

        if (
            not isinstance(owner, PersonalContextOwner)
            or not isinstance(lifecycle, PersonalContextLifecycle)
            or not isinstance(journal_verifier, PurgeJournalVerifier)
            or journal_verifier._lifecycle is not lifecycle
        ):
            raise PurgeJournalError()
        repository = cls.__new__(cls)
        repository.db_path = Path(owner.canonical_db_path)
        repository._owner = owner
        repository._lifecycle = lifecycle
        repository._purge_verifier = journal_verifier
        repository._purge_recovery_only = True
        repository._keys = None
        return repository

    def _require_purge_storage(self, connection: sqlite3.Connection) -> None:
        try:
            if self._inspect_schema(connection, migrate=False) or [
                row[0] for row in connection.execute(
                    "SELECT version FROM personal_context_schema"
                )
            ] not in ([10], [SCHEMA_VERSION]):
                raise PurgeJournalError()
        except RepositorySchemaError as exc:
            raise PurgeJournalError() from exc

    @contextmanager
    def _server_purge_transaction(
        self, journal: PersonalContextPurgeJournal
    ) -> Iterator[sqlite3.Connection]:
        """Reverify committed proof before SQL, keeping one exclusive guard."""

        if (
            not self._purge_recovery_only
            or not isinstance(journal, PersonalContextPurgeJournal)
            or journal.receipt.binding.owner != self._owner
        ):
            raise PurgeJournalError()
        with self._lifecycle.mutation(self._owner):
            committed = self._purge_verifier.require_committed(
                journal.receipt, allowed_phases=PURGE_JOURNAL_PHASES
            )
            if committed != journal:
                raise PurgeJournalError()
            with closing(self._connect()) as connection:
                self._set_full_durability(connection)
                connection.execute("BEGIN IMMEDIATE")
                try:
                    self._require_purge_storage(connection)
                    yield connection
                    connection.commit()
                    self._truncate_wal_if_possible(connection)
                except BaseException:
                    connection.rollback()
                    raise

    @staticmethod
    def _server_purge_identity(journal: PersonalContextPurgeJournal) -> tuple:
        """Bind the persisted fence to the full verified immutable receipt."""

        return (
            journal.receipt.binding.profile_id,
            journal.receipt.binding.linked_generation,
            journal.receipt.purge_generation,
            hashlib.sha256(canonical_json_bytes(asdict(journal.receipt))).hexdigest(),
        )

    def _check_server_purge_owner(
        self, connection: sqlite3.Connection, journal: PersonalContextPurgeJournal
    ) -> tuple | None:
        """Compare exact source or already-cleaned identity inside destination SQL."""

        expected = self._server_purge_identity(journal)
        target = next(t for t in journal.custody_targets if t.owner_kind == "canonical")
        if (target.key_reference, target.key_protector_id) != self._read_key_custody(
            connection
        ):
            raise PurgeJournalError()
        fence = connection.execute(
            "SELECT profile_id, source_generation, target_generation, journal_identity "
            "FROM canonical_purge_fence WHERE singleton = 1"
        ).fetchone()
        if fence is not None and tuple(fence) != expected:
            raise PurgeJournalError()
        identity = self._canonical_identity(connection)
        source = (expected[0], expected[1], 0)
        removed = (expected[0], expected[2], 1)
        if identity != source and not (fence is not None and identity == removed):
            raise PurgeJournalError()
        # Do not erase an owner's last recovery-key reference before inventory.
        inventoried = {
            (
                target.binding.profile_id,
                target.binding.linked_generation,
                target.binding.integrity_key_id,
                target.binding.key_record_id,
            )
            for target in journal.custody_targets
            if target.binding is not None
        }
        markers = connection.execute(
            "SELECT target_profile_id, target_purge_generation, "
            "target_integrity_key_id, target_key_record_id "
            "FROM first_link_rebaseline_commit"
        )
        if any(tuple(marker) not in inventoried for marker in markers):
            raise PurgeJournalError()
        return None if fence is None else tuple(fence)

    def canonical_purge_custody_target(
        self, receipt: PersonalContextPurgeReceipt
    ) -> PersonalContextPurgeCustodyTarget:
        """Read recorded custody from the exact active owner, without content keys."""
        if (
            not self._purge_recovery_only
            or not isinstance(receipt, PersonalContextPurgeReceipt)
            or receipt.binding.owner != self._owner
        ):
            raise PurgeJournalError()
        with self._lifecycle.mutation(self._owner):
            self._purge_verifier.require_committed(
                receipt, allowed_phases=("received",), require_inventory=False
            )
            with closing(self._connect()) as connection:
                connection.execute("PRAGMA query_only = ON")
                if connection.execute("PRAGMA query_only").fetchone()[0] != 1:
                    raise PurgeJournalError()
                connection.execute("BEGIN")
                self._require_purge_storage(connection)
                if self._canonical_identity(connection) != (
                    receipt.binding.profile_id,
                    receipt.binding.linked_generation,
                    0,
                ):
                    raise PurgeJournalError()
                reference, protector_id = self._read_key_custody(connection)
                return PersonalContextPurgeCustodyTarget(
                    "canonical",
                    self._owner,
                    key_reference=reference,
                    key_protector_id=protector_id,
                )

    def validate_purge_inventory(
        self, *, journal: PersonalContextPurgeJournal
    ) -> frozenset[tuple[str, str]]:
        """Check the canonical source/markers without keys or destructive SQL."""
        if (
            not self._purge_recovery_only
            or not isinstance(journal, PersonalContextPurgeJournal)
            or journal.receipt.binding.owner != self._owner
            or not journal.inventory_complete
        ):
            raise PurgeJournalError()
        with self._lifecycle.mutation(self._owner):
            committed = self._purge_verifier.require_committed(
                journal.receipt, allowed_phases=("received",), require_inventory=False
            )
            if (
                journal.applied_at != committed.applied_at
                or journal.phase != committed.phase
            ):
                raise PurgeJournalError()
            with closing(self._connect()) as connection:
                connection.execute("PRAGMA query_only = ON")
                if connection.execute("PRAGMA query_only").fetchone()[0] != 1:
                    raise PurgeJournalError()
                connection.execute("BEGIN")
                self._require_purge_storage(connection)
                self._check_server_purge_owner(connection, journal)
                return frozenset(
                    ("personal_context." + row[0], row[1])
                    for row in connection.execute(
                        "SELECT object_type, object_id FROM encrypted_objects "
                        "UNION SELECT object_type, object_id FROM object_heads "
                        "UNION SELECT object_type, object_id FROM encrypted_outbox "
                        "UNION SELECT object_type, object_id FROM quarantine"
                    )
                )

    def fence_server_purge(self, *, journal: PersonalContextPurgeJournal) -> None:
        """Durably fence the exact committed barrier without touching content."""

        with self._server_purge_transaction(journal) as connection:
            if self._check_server_purge_owner(connection, journal) is None:
                connection.execute(
                    "INSERT INTO canonical_purge_fence "
                    "(singleton, profile_id, source_generation, target_generation, "
                    "journal_identity) VALUES (1, ?, ?, ?, ?)",
                    self._server_purge_identity(journal),
                )

    def destroy_server_purge_content(
        self, *, journal: PersonalContextPurgeJournal
    ) -> None:
        """Erase canonical owners only after an exact durable fence; never keys."""

        with self._server_purge_transaction(journal) as connection:
            if self._check_server_purge_owner(connection, journal) is None:
                raise PurgeJournalError()
            for table in _PURGE_CONTENT_TABLES:
                # No caller-selected identifiers: this is the fixed owner inventory.
                connection.execute(f"DELETE FROM {table}")  # nosec B608
            if self._canonical_identity(connection)[2] == 0:
                connection.execute(
                    "UPDATE profile_meta SET destroyed = 1, purge_generation = ?, "
                    "current_manifest_version = '' WHERE singleton = 1",
                    (journal.receipt.purge_generation,),
                )

    def delete_server_purge_key(
        self,
        *,
        journal: PersonalContextPurgeJournal,
        key_protector: ProfileKeyProtector,
    ) -> None:
        """Retire only proven canonical custody after the exact owner was swept."""
        with self._lifecycle.mutation(self._owner):
            with self._server_purge_transaction(journal) as connection:
                if (
                    self._check_server_purge_owner(connection, journal) is None
                    or self._canonical_identity(connection)
                    != (
                        journal.receipt.binding.profile_id,
                        journal.receipt.purge_generation,
                        1,
                    )
                    or any(
                        # Fixed owner tables only, never caller-selected SQL.
                        connection.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone()  # nosec B608
                        for table in _PURGE_CONTENT_TABLES
                    )
                ):
                    raise PurgeJournalError()
                recorded = self._read_key_custody(connection)
            protector_id = canonical_key_protector_id(
                key_protector, canonical_db_path=self.db_path
            )
            if recorded[1] != protector_id or not canonical_key_reference_matches(
                self._owner, recorded[0], protector_id
            ):
                raise PurgeJournalError()
            # Destination/control SQL is closed; retain admission through custody.
            key_protector.delete(recorded[0])

    def verify_server_purge_key_custody(
        self,
        *,
        journal: PersonalContextPurgeJournal,
        key_protector: ProfileKeyProtector,
    ) -> None:
        """Match the selected protector to current recorded and committed custody."""
        if not self._purge_recovery_only or journal.receipt.binding.owner != self._owner:
            raise PurgeJournalError()
        with self._lifecycle.mutation(self._owner):
            committed = self._purge_verifier.require_committed(
                journal.receipt, allowed_phases=PURGE_JOURNAL_PHASES
            )
            if committed != journal:
                raise PurgeJournalError()
            protector_id = canonical_key_protector_id(
                key_protector, canonical_db_path=self.db_path
            )
            with closing(self._connect(existing_only=True)) as connection:
                connection.execute("BEGIN")
                self._require_purge_storage(connection)
                # Includes the exact immutable address, active pointer, and journal target.
                self._check_server_purge_owner(connection, committed)
                reference, recorded_id = self._read_key_custody(connection)
                if recorded_id != protector_id or not canonical_key_reference_matches(
                    self._owner, reference, protector_id
                ):
                    raise PurgeJournalError()

    @contextmanager
    def dispatch_sync(
        self, reference: PersonalContextDispatchReference
    ) -> Iterator[None]:
        """Authenticate a captured owner before retaining its sync send lifetime."""
        self._validate_dispatch_reference(reference)
        initial = self._lifecycle.dispatch_sync(
            reference.owner, generation=reference.generation
        )
        initial.__enter__()
        owner = _SyncDispatchOwner(self, reference, initial)
        token = None
        try:
            self._assert_dispatch_identity(reference)
            self._assert_dispatch_freshness(reference)
            owner.live.set()
            token = _CURRENT_SYNC_DISPATCH.set(owner)
            yield
        finally:
            owner.live.clear()
            if token is not None:
                _CURRENT_SYNC_DISPATCH.reset(token)
            owner.close_initial()

    @asynccontextmanager
    async def dispatch(
        self, reference: PersonalContextDispatchReference
    ) -> AsyncIterator[None]:
        """Settle off-loop identity verification before relinquishing admission."""
        self._validate_dispatch_reference(reference)
        async with self._lifecycle.dispatch(
            reference.owner, generation=reference.generation
        ):
            await _settle_dispatch_worker(self._assert_dispatch_identity, reference)
            # Verification can settle before a delayed async continuation resumes.
            self._assert_dispatch_freshness(reference)
            yield

    def _validate_dispatch_reference(
        self, reference: PersonalContextDispatchReference
    ) -> None:
        if (
            not isinstance(reference, PersonalContextDispatchReference)
            or reference.owner.canonical_db_path != self._owner.canonical_db_path
            or self._purge_recovery_only
            or not self._owner_binding_ready
            or (reference.policy is not None and reference.records is None)
        ):
            raise ProfileLockedError("canonical_dispatch_owner_invalid")

    def _assert_dispatch_identity(
        self, reference: PersonalContextDispatchReference
    ) -> None:
        """Read genuine current metadata/custody/manifest under an owned lease."""
        self._validate_dispatch_reference(reference)
        try:
            if (
                self._keys is None
                or self._bound_identity is None
                or self._current_protector_id() != self._protector_id
            ):
                raise ProfileLockedError("canonical_dispatch_custody_changed")
            with closing(self._connect(existing_only=True)) as connection:
                connection.execute("BEGIN")
                self._inspect_schema(connection, migrate=False)
                version = connection.execute(
                    "SELECT version FROM personal_context_schema WHERE singleton = 1"
                ).fetchone()
                if version is None or version[0] != SCHEMA_VERSION:
                    raise ProfileLockedError("canonical_dispatch_schema_invalid")
                if self._read_key_custody(connection) != self._key_custody:
                    self._keys = None
                    raise ProfileLockedError("canonical_dispatch_custody_changed")
                self._assert_canonical_owner(connection)
                self._require_legacy_on_connection(
                    connection, consumer_id="repository._assert_dispatch_identity"
                )
                if self._canonical_identity(connection) != (
                    reference.owner.profile_id,
                    reference.generation,
                    0,
                ):
                    raise ProfileLockedError("canonical_dispatch_owner_stale")
                if reference.policy is not None:
                    self._assert_dispatch_policy(
                        connection,
                        reference.policy,
                        profile_id=reference.owner.profile_id,
                    )
                if reference.interview_scope is not None:
                    self._assert_dispatch_interview_scope(connection, reference)
                if reference.records is not None:
                    self._assert_dispatch_records(connection, reference)
        except (
            OSError,
            sqlite3.Error,
            ProfileIntegrityError,
            RepositorySchemaError,
            PurgeJournalError,
            ValidationError,
            TypeError,
            ValueError,
        ):
            raise ProfileLockedError("canonical_dispatch_unverifiable") from None

    def _assert_dispatch_records(
        self,
        connection: sqlite3.Connection,
        reference: PersonalContextDispatchReference,
    ) -> None:
        """Authenticate current selected heads without reopening admitted readers."""
        if reference.records is None:
            raise ProfileLockedError("canonical_dispatch_records_unavailable")
        for expected in reference.records:
            row = connection.execute(
                "SELECT encrypted_objects.* FROM object_heads "
                "JOIN encrypted_objects USING (object_type, object_id, version_id) "
                "WHERE object_type = 'record' AND object_id = ?",
                (expected.record_id,),
            ).fetchone()
            if row is None or row["version_id"] != expected.version_id:
                raise ProfileLockedError("canonical_dispatch_record_stale")
            record = ProfileRecord.model_validate_json(
                self._decrypt_row(
                    row,
                    consumer_id="repository._assert_dispatch_records",
                    connection=connection,
                )
            )
            if (
                record.profile_id != reference.owner.profile_id
                or record.record_id != expected.record_id
                or record.version_id != expected.version_id
                or record.scope_id != expected.scope_id
                or record.expires_at != expected.expires_at
                or record.state is not RecordState.ACTIVE
                or record.payload is None
                or record.controls.agent_visibility is not AgentVisibility.AGENT_VISIBLE
                or record.controls.sync_mode is not SyncMode.SYNCABLE
            ):
                raise ProfileLockedError("canonical_dispatch_record_ineligible")

    @staticmethod
    def _assert_dispatch_freshness(reference: PersonalContextDispatchReference) -> None:
        """Check selected expiry after SQL/worker settlement, immediately before yield."""
        if reference.records is None:
            return
        deadline = min(
            (
                record.expires_at
                for record in reference.records
                if record.expires_at is not None
            ),
            default=None,
        )
        if deadline is None:
            return
        try:
            expired = deadline <= datetime.now(UTC)
        except (OSError, TypeError, ValueError, OverflowError):
            raise ProfileLockedError("canonical_dispatch_clock_unavailable") from None
        if expired:
            raise ProfileLockedError("canonical_dispatch_record_expired")

    def _assert_dispatch_policy(
        self,
        connection: sqlite3.Connection,
        policy: PersonalContextDispatchPolicy,
        *,
        profile_id: str,
    ) -> None:
        """Authenticate exact captured local authority before SQL-free dispatch."""
        from .runtime_policy import (
            GLOBAL_POLICY_ID,
            GlobalRuntimePolicy,
            ScopeRuntimePolicy,
        )

        if type(policy) is not PersonalContextDispatchPolicy:
            raise ProfileLockedError("canonical_dispatch_policy_invalid")
        for index, (scope_id, version_id) in enumerate(policy.revisions):
            if index:
                scope = self._dispatch_scope(
                    connection, scope_id, profile_id=profile_id
                )
                if scope.kind is not (
                    ScopeKind.GLOBAL if index == 1 else ScopeKind.WORKSPACE
                ):
                    raise ProfileLockedError("canonical_dispatch_scope_invalid")
            body = self._dispatch_local_body(
                connection, "runtime_policy", scope_id, version_id
            )
            if scope_id == GLOBAL_POLICY_ID:
                if body is None or not GlobalRuntimePolicy.model_validate(body).enabled:
                    raise ProfileLockedError("canonical_dispatch_policy_disabled")
            elif body is not None:
                # Absent scope policy retains the service's default PROPOSE grant.
                ScopeRuntimePolicy.model_validate(body)
        if policy.workspace_binding is not None:
            scope_id, version_id = policy.workspace_binding
            body = self._dispatch_local_body(
                connection, "scope_binding", scope_id, version_id
            )
            self._validated_workspace_binding(body)

    def _dispatch_scope(
        self, connection: sqlite3.Connection, scope_id: str, *, profile_id: str
    ) -> ProfileScope:
        """Authenticate a typed current scope in the original dispatch read."""
        row = connection.execute(
            "SELECT encrypted_objects.* FROM object_heads "
            "JOIN encrypted_objects USING (object_type, object_id, version_id) "
            "WHERE object_type = 'scope' AND object_id = ?",
            (scope_id,),
        ).fetchone()
        if row is None:
            raise ProfileLockedError("canonical_dispatch_scope_unavailable")
        scope = ProfileScope.model_validate_json(
            self._decrypt_row(
                row, consumer_id="repository._dispatch_scope", connection=connection
            )
        )
        if (
            scope.scope_id != scope_id
            or scope.profile_id != profile_id
            or scope.version_id != row["version_id"]
        ):
            raise ProfileLockedError("canonical_dispatch_scope_invalid")
        return scope

    def _assert_dispatch_interview_scope(
        self,
        connection: sqlite3.Connection,
        reference: PersonalContextDispatchReference,
    ) -> None:
        """Recheck explicit scope and mapping without requiring automatic policy."""
        scope_id, version_id, binding_version = reference.interview_scope
        scope = self._dispatch_scope(
            connection, scope_id, profile_id=reference.owner.profile_id
        )
        if scope.version_id != version_id or scope.kind is not (
            ScopeKind.GLOBAL if binding_version is None else ScopeKind.WORKSPACE
        ):
            raise ProfileLockedError("canonical_dispatch_scope_invalid")
        if binding_version is not None:
            body = self._dispatch_local_body(
                connection, "scope_binding", scope_id, binding_version
            )
            self._validated_workspace_binding(body)

    def _dispatch_local_body(
        self,
        connection: sqlite3.Connection,
        object_type: str,
        scope_id: str,
        expected_version: str | None,
    ) -> dict[str, Any] | None:
        """Match fixed local pointers and authenticated heads in the same read."""
        if object_type == "runtime_policy":
            local = connection.execute(
                "SELECT encrypted_policy_version FROM local_runtime_policy WHERE scope_id = ?",
                (scope_id,),
            ).fetchone()
        elif object_type == "scope_binding":
            local = connection.execute(
                "SELECT encrypted_binding_version FROM local_scope_bindings WHERE scope_id = ?",
                (scope_id,),
            ).fetchone()
        else:
            raise ProfileLockedError("canonical_dispatch_policy_invalid")
        head = connection.execute(
            "SELECT version_id FROM object_heads WHERE object_type = ? AND object_id = ?",
            (object_type, scope_id),
        ).fetchone()
        if (None if local is None else local[0]) != expected_version or (
            None if head is None else head[0]
        ) != expected_version:
            raise ProfileLockedError("canonical_dispatch_policy_stale")
        if expected_version is None:
            return None
        row = connection.execute(
            "SELECT * FROM encrypted_objects WHERE object_type = ? AND object_id = ? AND version_id = ?",
            (object_type, scope_id, expected_version),
        ).fetchone()
        if row is None:
            raise ProfileLockedError("canonical_dispatch_policy_unavailable")
        body = json.loads(
            self._decrypt_row(
                row, consumer_id="repository._dispatch_local_body", connection=connection
            )
        )
        if not isinstance(body, dict):
            raise ProfileLockedError("canonical_dispatch_policy_invalid")
        return body

    @contextmanager
    def _operation(self) -> Iterator[None]:
        """Authenticate before SQL and retain the cooperating installation lock.

        Same-holder reentry may contain another owner's committed replacement.
        Recheck admission outside canonical SQL; custody I/O must never run
        inside a nested canonical transaction.
        """

        if self._purge_recovery_only:
            raise PersonalContextPurgeFenced()
        with self._lifecycle.mutation(self._owner):
            pid = os.getpid()
            if getattr(self._operation_local, "pid", None) != pid:
                self._operation_local.pid = pid
                self._operation_local.depth = 0
                self._operation_local.transaction_depth = 0
            depth = getattr(self._operation_local, "depth", 0)
            transaction_depth = getattr(self._operation_local, "transaction_depth", 0)
            if depth == 0 or transaction_depth == 0:
                self._lifecycle.assert_admissible(self._owner)
            if (
                self._owner_binding_ready
                and self._current_protector_id() != self._protector_id
            ):
                self._keys = None
                raise ProfileLockedError("canonical_key_custody_changed")
            self._operation_local.depth = depth + 1
            try:
                if transaction_depth == 0 and self._owner_binding_ready:
                    self._check_or_adopt_initial_owner()
                yield
            finally:
                self._operation_local.depth = depth

    def _check_or_adopt_initial_owner(self) -> None:
        """An empty opener may join only the installation's first key epoch."""
        with self._connection() as connection:
            identity = self._canonical_identity(connection)
            if self._bound_identity is not None or identity is None:
                self._assert_canonical_owner(connection)
                return
            account = self._stored_key_account(connection)
            custody = self._read_key_custody(connection, allow_absent=True)
        if identity[1:] != (0, 0) or custody != (account, self._protector_id):
            raise ProfileLockedError("personal_context_owner_stale")
        keys = self._protector.load(account)
        if keys.key_version != 1:
            raise ProfileLockedError("personal_context_owner_stale")
        with self._connection() as connection:
            if (
                self._canonical_identity(connection) != identity
                or self._stored_key_account(connection) != account
            ):
                raise ProfileLockedError("personal_context_owner_stale")
            self._authenticate_keys(connection, keys)
        self._bound_identity, self._bound_account, self._key_custody = (
            identity, account, custody
        )

    @contextmanager
    def _transaction(
        self, *, full_durability: bool = False
    ) -> Iterator[sqlite3.Connection]:
        with self._operation():
            transaction_depth = getattr(self._operation_local, "transaction_depth", 0)
            connection = self._connect()
            try:
                if full_durability:
                    self._set_full_durability(connection)
                connection.execute("BEGIN IMMEDIATE")
                self._operation_local.transaction_depth = transaction_depth + 1
                self._assert_canonical_owner(connection)
                yield connection
                if self._owner_binding_ready:
                    identity = self._canonical_identity(connection)
                    account = self._stored_key_account(connection)
                    custody = self._read_key_custody(connection, allow_absent=True)
                connection.commit()
                if self._owner_binding_ready:
                    self._bound_identity = identity
                    self._bound_account = account
                    self._key_custody = custody
                self._truncate_wal_if_possible(connection)
            except BaseException:
                try:
                    connection.rollback()
                except BaseException:
                    pass
                raise
            finally:
                self._operation_local.transaction_depth = transaction_depth
                connection.close()

    @staticmethod
    def _truncate_wal_if_possible(connection: sqlite3.Connection) -> bool:
        """Scrub checkpointed WAL frames without waiting on active readers."""

        try:
            row = connection.execute("PRAGMA journal_mode").fetchone()
            if row is None or str(row[0]).lower() != "wal":
                return True
            prior_timeout = connection.execute("PRAGMA busy_timeout").fetchone()
            connection.execute("PRAGMA busy_timeout = 0")
            try:
                checkpoint = connection.execute(
                    "PRAGMA wal_checkpoint(TRUNCATE)"
                ).fetchone()
            finally:
                timeout = 5000 if prior_timeout is None else int(prior_timeout[0])
                connection.execute(f"PRAGMA busy_timeout = {timeout}")
            return checkpoint is not None and int(checkpoint[0]) == 0
        except (sqlite3.Error, TypeError, ValueError):
            return False

    def _checkpoint_after_snapshot(self) -> None:
        """Release WAL history that a completed repository snapshot had pinned."""

        try:
            with self._connection() as connection:
                self._truncate_wal_if_possible(connection)
        except (OSError, sqlite3.Error, ProfileIntegrityError):
            return

    @contextmanager
    def _mutation(
        self,
        *,
        profile_id: str | None = None,
        allow_empty: bool = False,
        consumer_id: str,
    ) -> Iterator[sqlite3.Connection]:
        """Open a write transaction and reject absent or destroyed profile state."""

        with self._transaction() as connection:
            freeze = connection.execute(
                "SELECT plan_id FROM first_link_freeze WHERE singleton = 1"
            ).fetchone()
            if freeze is not None and freeze["plan_id"] != _FIRST_LINK_WRITE_PLAN.get():
                raise PersonalContextLinkInProgressError(
                    "personal_context_link_in_progress"
                )
            meta = connection.execute(
                "SELECT profile_id, destroyed FROM profile_meta WHERE singleton = 1"
            ).fetchone()
            if meta is None:
                if not allow_empty:
                    raise ProfileDestroyedError(
                        "No active Personal Context profile exists."
                    )
            elif meta["destroyed"]:
                raise ProfileDestroyedError(
                    "The Personal Context profile was destroyed."
                )
            elif profile_id is not None and meta["profile_id"] != profile_id:
                raise ValueError("Object does not belong to the local profile.")
            self._require_legacy_on_connection(
                connection, consumer_id=consumer_id, allow_absent=allow_empty
            )
            yield connection

    @_admitted_operation
    def acquire_first_link_freeze(
        self,
        *,
        plan_id: str,
        snapshot_token: str,
    ) -> None:
        """Persist a conservative write freeze for one exact reviewed snapshot."""

        if not plan_id or not snapshot_token:
            raise ValueError("personal_context_link_freeze_binding_invalid")
        from .reconciliation import _snapshot_token

        with self._transaction() as connection:
            self._require_legacy_on_connection(
                connection, consumer_id="repository.acquire_first_link_freeze"
            )
            current = connection.execute(
                "SELECT plan_id, snapshot_token FROM first_link_freeze "
                "WHERE singleton = 1"
            ).fetchone()
            if current is not None:
                if (
                    current["plan_id"] == plan_id
                    and current["snapshot_token"] == snapshot_token
                ):
                    return
                raise PersonalContextLinkInProgressError(
                    "personal_context_link_in_progress"
                )

            def current_values(object_type: str, model: type[BaseModel]) -> list[Any]:
                rows = connection.execute(
                    "SELECT encrypted_objects.* FROM object_heads "
                    "JOIN encrypted_objects USING (object_type, object_id, version_id) "
                    "WHERE object_type = ? ORDER BY object_id",
                    (object_type,),
                ).fetchall()
                return [
                    model.model_validate_json(
                        self._decrypt_row(
                            row,
                            consumer_id="repository.acquire_first_link_freeze",
                            connection=connection,
                        )
                    )
                    for row in rows
                ]

            manifests = current_values("manifest", ProfileManifest)
            if len(manifests) != 1:
                raise ValueError("personal_context_link_snapshot_stale")
            bindings: dict[str, Mapping[str, object]] = {}
            for row in connection.execute(
                "SELECT encrypted_objects.* FROM local_scope_bindings "
                "JOIN encrypted_objects ON encrypted_objects.object_type = "
                "'scope_binding' AND encrypted_objects.object_id = "
                "local_scope_bindings.scope_id AND encrypted_objects.version_id = "
                "local_scope_bindings.encrypted_binding_version"
            ).fetchall():
                bindings[str(row["object_id"])] = json.loads(
                    self._decrypt_row(
                        row,
                        consumer_id="repository.acquire_first_link_freeze",
                        connection=connection,
                    )
                )
            current_token = _snapshot_token(
                manifests[0],
                current_values("scope", ProfileScope),
                current_values("record", ProfileRecord),
                current_values("proposal", ProfileProposal),
                bindings,
            )
            if not hmac.compare_digest(current_token, snapshot_token):
                raise ValueError("personal_context_link_snapshot_stale")
            meta = connection.execute(
                "SELECT profile_id, purge_generation FROM profile_meta "
                "WHERE singleton = 1"
            ).fetchone()
            if meta is None:
                raise ValueError("personal_context_link_snapshot_stale")
            connection.execute(
                "INSERT INTO first_link_freeze("
                "singleton, plan_id, snapshot_token, source_profile_id, "
                "source_purge_generation, source_key_version, created_at"
                ") VALUES (1, ?, ?, ?, ?, ?, ?)",
                (
                    plan_id,
                    snapshot_token,
                    str(meta["profile_id"]),
                    int(meta["purge_generation"]),
                    self.current_key_version(),
                    _now_text(),
                ),
            )

    @_admitted_operation
    def release_first_link_freeze(self, *, plan_id: str) -> bool:
        """Release only the exact plan's durable review freeze."""

        with self._transaction() as connection:
            deleted = connection.execute(
                "DELETE FROM first_link_freeze WHERE singleton = 1 AND plan_id = ?",
                (plan_id,),
            )
        return deleted.rowcount == 1

    @_admitted_operation
    def first_link_freeze_plan_id(self) -> str | None:
        """Return the content-free durable freeze owner for restart recovery."""

        with self._connection() as connection:
            row = connection.execute(
                "SELECT plan_id FROM first_link_freeze WHERE singleton = 1"
            ).fetchone()
        return None if row is None else str(row["plan_id"])

    @_admitted_operation
    def first_link_rebaseline_commit_plan_id(self) -> str | None:
        """Return the durable rebaseline-marker owner without key material."""

        with self._connection() as connection:
            row = connection.execute(
                "SELECT plan_id FROM first_link_rebaseline_commit WHERE singleton = 1"
            ).fetchone()
        return None if row is None else str(row["plan_id"])

    @_admitted_operation
    def legacy_first_link_rebaseline_commit_matches(
        self,
        *,
        plan_id: str,
        target_profile_id: str,
        target_integrity_key_id: str,
        target_purge_generation: int,
        rebaseline_version: int,
    ) -> bool:
        """Return whether the exact v7 marker still lacks key-record identity."""

        with self._connection() as connection:
            row = connection.execute(
                "SELECT 1 FROM first_link_rebaseline_commit "
                "WHERE singleton = 1 AND target_key_record_id IS NULL "
                "AND plan_id = ? AND target_profile_id = ? "
                "AND target_integrity_key_id = ? "
                "AND target_purge_generation = ? AND rebaseline_version = ?",
                (
                    plan_id,
                    target_profile_id,
                    target_integrity_key_id,
                    target_purge_generation,
                    rebaseline_version,
                ),
            ).fetchone()
        return row is not None

    @_admitted_operation
    def active_integrity_key_matches(self, value: bytes) -> bool:
        """Authenticate staged integrity material against the active generation."""

        return isinstance(value, bytes) and hmac.compare_digest(
            value, self._require_keys().integrity_key
        )

    @_admitted_operation
    def first_link_apply_recovery_state(
        self,
        *,
        plan_id: str,
        target_profile_id: str,
        target_integrity_key_id: str,
        target_key_record_id: str,
        target_purge_generation: int,
    ) -> tuple[str, int | None]:
        """Classify an interrupted apply using only exact content-free evidence."""

        with closing(self._connect()) as connection:
            return _first_link_apply_recovery_state(
                connection,
                plan_id=plan_id,
                target_profile_id=target_profile_id,
                target_integrity_key_id=target_integrity_key_id,
                target_key_record_id=target_key_record_id,
                target_purge_generation=target_purge_generation,
            )

    @_admitted_operation
    def clear_first_link_rebaseline_commit(
        self,
        *,
        plan_id: str,
        target_profile_id: str,
        target_integrity_key_id: str,
        target_key_record_id: str,
        target_purge_generation: int,
        rebaseline_version: int,
    ) -> bool:
        """Clear only the exact durable marker after safe terminal cleanup."""

        with self._transaction() as connection:
            deleted = connection.execute(
                "DELETE FROM first_link_rebaseline_commit WHERE singleton = 1 "
                "AND plan_id = ? AND target_profile_id = ? "
                "AND target_integrity_key_id = ? AND target_key_record_id = ? "
                "AND target_purge_generation = ? "
                "AND rebaseline_version = ?",
                (
                    plan_id,
                    target_profile_id,
                    target_integrity_key_id,
                    target_key_record_id,
                    target_purge_generation,
                    rebaseline_version,
                ),
            )
        return deleted.rowcount == 1

    @_admitted_operation
    def bind_legacy_first_link_rebaseline_commit(
        self,
        *,
        plan_id: str,
        target_profile_id: str,
        target_integrity_key_id: str,
        target_key_record_id: str,
        target_purge_generation: int,
        rebaseline_version: int,
    ) -> bool:
        """Bind one exact authenticated legacy marker to its durable key record."""

        if not isinstance(target_key_record_id, str) or not target_key_record_id:
            return False
        with self._transaction() as connection:
            updated = connection.execute(
                "UPDATE first_link_rebaseline_commit "
                "SET target_key_record_id = ? "
                "WHERE singleton = 1 AND target_key_record_id IS NULL "
                "AND plan_id = ? AND target_profile_id = ? "
                "AND target_integrity_key_id = ? "
                "AND target_purge_generation = ? AND rebaseline_version = ? "
                "AND EXISTS ("
                "SELECT 1 FROM profile_meta WHERE singleton = 1 "
                "AND profile_id = ? AND purge_generation = ? AND destroyed = 0"
                ") AND NOT EXISTS ("
                "SELECT 1 FROM encrypted_objects WHERE key_version != ?"
                ") AND EXISTS ("
                "SELECT 1 FROM encrypted_objects WHERE key_version = ?"
                ")",
                (
                    target_key_record_id,
                    plan_id,
                    target_profile_id,
                    target_integrity_key_id,
                    target_purge_generation,
                    rebaseline_version,
                    target_profile_id,
                    target_purge_generation,
                    rebaseline_version,
                    rebaseline_version,
                ),
            )
        return updated.rowcount == 1

    @contextmanager
    def first_link_reconciliation_writes(self, *, plan_id: str) -> Iterator[None]:
        """Authorize only dedicated reconciliation writes under the exact freeze."""

        with self._operation():
            with closing(self._connect()) as connection:
                row = connection.execute(
                    "SELECT plan_id FROM first_link_freeze WHERE singleton = 1"
                ).fetchone()
            if row is None or row["plan_id"] != plan_id:
                raise ValueError("personal_context_link_freeze_mismatch")
            token = _FIRST_LINK_WRITE_PLAN.set(plan_id)
            try:
                yield
            finally:
                _FIRST_LINK_WRITE_PLAN.reset(token)

    @staticmethod
    def _require_authority_fence(
        connection: sqlite3.Connection,
        fence: AgentAuthorityFence | None,
    ) -> None:
        if fence is None:
            return

        def version(table: str, column: str, scope_id: str) -> str | None:
            row = connection.execute(
                f"SELECT {column} FROM {table} WHERE scope_id = ?",
                (scope_id,),
            ).fetchone()
            return None if row is None else row[0]

        current = (
            version(
                "local_runtime_policy",
                "encrypted_policy_version",
                GLOBAL_POLICY_ID,
            ),
            version(
                "local_runtime_policy",
                "encrypted_policy_version",
                fence.scope_id,
            ),
            version(
                "local_scope_bindings",
                "encrypted_binding_version",
                fence.scope_id,
            ),
        )
        expected = (
            fence.global_policy_version,
            fence.scope_policy_version,
            fence.binding_version,
        )
        if current != expected or (fence.binding_required and current[2] is None):
            raise ConcurrentProfileUpdateError(
                "Personal Context authority changed concurrently."
            )

    def _require_keys(self) -> ProfileKeyMaterial:
        if self._keys is None:
            raise ProfileLockedError("Profile key material is unavailable.")
        return self._keys

    @staticmethod
    def _fresh_native_v1(kind: str, value: Any) -> BaseModel:
        from .native_codec import (
            NativeProfileDecodeError,
            decode_native_profile,
            native_v1_bytes,
        )
        from .native_compatibility import ProfileCompatibilityError

        try:
            return decode_native_profile(kind, native_v1_bytes(kind, value)).value
        except NativeProfileDecodeError:
            raise ProfileCompatibilityError() from None

    @staticmethod
    def _canonical_payload(value: BaseModel | Mapping[str, Any]) -> bytes:
        if isinstance(value, BaseModel):
            return canonical_bytes(value)
        return canonical_json_bytes(value)

    @staticmethod
    def _aad(object_type: str, object_id: str, version_id: str) -> bytes:
        return canonical_json_bytes(
            {
                "peer_envelope": _PEER_ENVELOPE,
                "object_type": object_type,
                "object_id": object_id,
                "version_id": version_id,
                "schema_version": _ENVELOPE_SCHEMA_VERSION,
            }
        )

    @staticmethod
    def _integrity_tag(key: bytes, aad: bytes, plaintext: bytes) -> str:
        digest = hmac.new(key, aad + b"\x00" + plaintext, hashlib.sha256).hexdigest()
        return f"hmac-sha256-v1:{digest}"

    def _insert_encrypted(
        self,
        connection: sqlite3.Connection,
        *,
        object_type: str,
        object_id: str,
        version_id: str,
        value: BaseModel | Mapping[str, Any],
        scope_id: str | None = None,
        is_tombstone: bool = False,
    ) -> None:
        keys = self._require_keys()
        if object_type in {"manifest", "scope", "record", "proposal"}:
            from .native_codec import (
                NativeProfileDecodeError,
                decode_native_profile,
                native_v1_bytes,
            )
            from .native_compatibility import ProfileCompatibilityError

            try:
                plaintext = native_v1_bytes(object_type, value)
                canonical = decode_native_profile(object_type, plaintext).value
            except NativeProfileDecodeError:
                raise ProfileCompatibilityError() from None
            expected_id = getattr(
                canonical,
                {
                    "manifest": "profile_id",
                    "scope": "scope_id",
                    "record": "record_id",
                    "proposal": "proposal_id",
                }[object_type],
            )
            expected_version = getattr(
                canonical,
                "current_version_id" if object_type == "manifest" else "version_id",
                None,
            )
            expected_scope = None if object_type == "manifest" else canonical.scope_id
            if (
                object_id != expected_id
                or (object_type != "proposal" and version_id != expected_version)
                or scope_id != expected_scope
            ):
                raise ProfileCompatibilityError()
        else:
            plaintext = self._canonical_payload(value)
        aad = self._aad(object_type, object_id, version_id)
        envelope = EnvelopeCipher(
            keys.encryption_key, key_version=keys.key_version
        ).encrypt(plaintext, aad)
        connection.execute(
            """
            INSERT INTO encrypted_objects(
                object_type, object_id, version_id, scope_id, is_tombstone,
                algorithm, nonce, ciphertext, wrapped_dek, key_version,
                integrity_tag, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                object_type,
                object_id,
                version_id,
                scope_id,
                int(is_tombstone),
                envelope.algorithm,
                envelope.nonce,
                envelope.ciphertext,
                envelope.wrap_nonce + envelope.wrapped_dek,
                envelope.key_version,
                self._integrity_tag(keys.integrity_key, aad, plaintext),
                _now_text(),
            ),
        )

    def _decrypt_row_authenticated(self, row: sqlite3.Row) -> bytes:
        keys = self._require_keys()
        for column in (
            "object_type",
            "object_id",
            "version_id",
            "algorithm",
            "integrity_tag",
        ):
            if not isinstance(row[column], str):
                raise ProfileIntegrityError(
                    f"Encrypted object {column} has an invalid type."
                )
        for column in ("nonce", "ciphertext", "wrapped_dek"):
            if not isinstance(row[column], (bytes, bytearray, memoryview)):
                raise ProfileIntegrityError(
                    f"Encrypted object {column} has an invalid type."
                )
        key_version = row["key_version"]
        if (
            type(key_version) is not int
            or key_version < 1
            or key_version != keys.key_version
        ):
            raise ProfileIntegrityError("Encrypted object key version is untrusted.")
        wrapped = bytes(row["wrapped_dek"])
        if len(wrapped) <= _WRAP_NONCE_BYTES:
            raise ProfileIntegrityError("Encrypted object wrapper is invalid.")
        envelope = EncryptedEnvelope(
            algorithm=row["algorithm"],
            nonce=bytes(row["nonce"]),
            wrap_nonce=wrapped[:_WRAP_NONCE_BYTES],
            ciphertext=bytes(row["ciphertext"]),
            wrapped_dek=wrapped[_WRAP_NONCE_BYTES:],
            key_version=key_version,
        )
        aad = self._aad(row["object_type"], row["object_id"], row["version_id"])
        try:
            plaintext = EnvelopeCipher(
                keys.encryption_key, key_version=keys.key_version
            ).decrypt(envelope, aad)
        except (InvalidTag, TypeError, ValueError) as exc:
            raise ProfileIntegrityError(
                "Encrypted object authentication failed."
            ) from exc
        expected = self._integrity_tag(keys.integrity_key, aad, plaintext)
        if not hmac.compare_digest(expected, row["integrity_tag"]):
            raise ProfileIntegrityError("Canonical object integrity failed.")
        return plaintext

    @contextmanager
    def _read_connection(self, *, consumer_id: str) -> Iterator[sqlite3.Connection]:
        """Own a current-manifest check and all metadata reads in one snapshot."""
        with self._connection() as connection:
            connection.execute("BEGIN")
            try:
                self._require_legacy_on_connection(
                    connection, consumer_id=consumer_id, allow_absent=True
                )
                yield connection
            finally:
                connection.rollback()

    def _require_supported_storage(
        self, connection: sqlite3.Connection, *, consumer_id: str,
        storage_version: int = SCHEMA_VERSION,
    ) -> None:
        from .native_compatibility import (
            ProfileCompatibilityError,
            require_native_consumer,
        )

        require_native_consumer(consumer_id)
        storage = connection.execute(
            "SELECT version FROM personal_context_schema WHERE singleton=1"
        ).fetchone()
        if (
            storage is None
            or type(storage[0]) is not int
            or storage[0] != storage_version
        ):
            raise ProfileCompatibilityError()

    def _manifest_on_connection(
        self, connection: sqlite3.Connection, *, consumer_id: str,
        storage_version: int = SCHEMA_VERSION,
    ):
        from .native_codec import NativeProfileDecodeError, decode_native_profile

        self._require_supported_storage(
            connection, consumer_id=consumer_id, storage_version=storage_version
        )
        meta = connection.execute(
            "SELECT profile_id,current_manifest_version,purge_generation,destroyed FROM profile_meta WHERE singleton=1"
        ).fetchone()
        if meta is None:
            if (
                connection.execute("SELECT 1 FROM encrypted_objects LIMIT 1").fetchone()
                is not None
            ):
                raise ProfileLockedError("Personal Context is unavailable.")
            return None
        if meta["destroyed"]:
            raise ProfileDestroyedError("Personal Context is unavailable.")
        row = connection.execute(
            "SELECT encrypted_objects.* FROM encrypted_objects JOIN object_heads USING(object_type,object_id,version_id) "
            "WHERE object_type='manifest' AND object_id=? AND version_id=?",
            (meta["profile_id"], meta["current_manifest_version"]),
        ).fetchone()
        if row is None:
            raise ProfileLockedError("Personal Context is unavailable.")
        try:
            decoded = decode_native_profile(
                "manifest", self._decrypt_row_authenticated(row)
            )
        except (NativeProfileDecodeError, ProfileIntegrityError):
            raise ProfileLockedError("Personal Context is unavailable.") from None
        manifest = decoded.value
        if (
            manifest.profile_id,
            manifest.current_version_id,
            manifest.purge_generation,
        ) != (
            meta["profile_id"],
            meta["current_manifest_version"],
            meta["purge_generation"],
        ):
            raise ProfileLockedError("Personal Context is unavailable.")
        return decoded

    def _compatibility_on_connection(
        self, connection: sqlite3.Connection, *, consumer_id: str
    ):
        from .native_compatibility import profile_compatibility, require_native_consumer

        require_native_consumer(consumer_id)
        manifest = self._manifest_on_connection(connection, consumer_id=consumer_id)
        return (
            None
            if manifest is None
            else profile_compatibility(manifest, consumer_id=consumer_id)
        )

    def _require_legacy_on_connection(
        self,
        connection: sqlite3.Connection,
        *,
        consumer_id: str,
        allow_absent: bool = False,
    ):
        from .native_compatibility import ProfileCompatibilityError

        view = self._compatibility_on_connection(connection, consumer_id=consumer_id)
        if view is None:
            if allow_absent:
                return None
            raise ProfileDestroyedError("Personal Context is unavailable.")
        if view.state != "legacy_v1" or view.schema_version != 1:
            raise ProfileCompatibilityError()
        return view

    @_admitted_operation
    def read_compatibility(self) -> ProfileCompatibilityView | None:
        """Return manifest-only current compatibility; None means actual absence."""
        with self._connection() as connection:
            connection.execute("BEGIN")
            try:
                return self._compatibility_on_connection(
                    connection, consumer_id="repository.read_compatibility"
                )
            finally:
                connection.rollback()

    def _decrypt_row(
        self,
        row: sqlite3.Row,
        *,
        consumer_id: str,
        connection: sqlite3.Connection | None = None,
    ) -> bytes:
        """Check current profile compatibility before authenticating any body."""
        from .native_codec import (
            NativeProfileDecodeError,
            NativeV1ProfileCorruptionError,
            decode_native_profile,
        )
        from .native_compatibility import ProfileCompatibilityError

        if connection is None:
            with self._read_connection(consumer_id=consumer_id) as owned:
                return self._decrypt_row(row, consumer_id=consumer_id, connection=owned)
        self._require_legacy_on_connection(connection, consumer_id=consumer_id)
        plaintext = self._decrypt_row_authenticated(row)
        if row["object_type"] in {"manifest", "scope", "record", "proposal"}:
            try:
                decoded = decode_native_profile(row["object_type"], plaintext)
            except NativeV1ProfileCorruptionError:
                raise ProfileIntegrityError("Canonical V1 object is invalid.") from None
            except NativeProfileDecodeError:
                raise ProfileCompatibilityError() from None
            if decoded.schema_version != 1:
                raise ProfileCompatibilityError()
        return plaintext

    def _head_row(
        self, object_type: str, object_id: str, *, consumer_id: str
    ) -> sqlite3.Row | None:
        with self._read_connection(consumer_id=consumer_id) as connection:
            return connection.execute(
                """
                SELECT encrypted_objects.*
                FROM object_heads
                JOIN encrypted_objects USING (object_type, object_id, version_id)
                WHERE object_type = ? AND object_id = ?
                """,
                (object_type, object_id),
            ).fetchone()

    @staticmethod
    def _set_head(
        connection: sqlite3.Connection,
        *,
        object_type: str,
        object_id: str,
        version_id: str,
        expected_version_id: str | None,
    ) -> None:
        current = connection.execute(
            "SELECT version_id FROM object_heads WHERE object_type = ? AND object_id = ?",
            (object_type, object_id),
        ).fetchone()
        if current is None:
            if expected_version_id is not None:
                raise ConcurrentProfileUpdateError("Object head does not exist.")
            connection.execute(
                "INSERT INTO object_heads VALUES (?, ?, ?)",
                (object_type, object_id, version_id),
            )
            return
        if current["version_id"] != expected_version_id:
            raise ConcurrentProfileUpdateError("Object head changed concurrently.")
        updated = connection.execute(
            """
            UPDATE object_heads SET version_id = ?
            WHERE object_type = ? AND object_id = ? AND version_id = ?
            """,
            (version_id, object_type, object_id, expected_version_id),
        )
        if updated.rowcount != 1:
            raise ConcurrentProfileUpdateError("Object head changed concurrently.")

    @_admitted_operation
    def create_provisional_profile(self) -> ProfileManifest:
        """Create the installation's only local profile manifest."""

        now = _now()
        profile_id = _uuid("profile-local")
        version_id = _uuid("manifest-version")
        manifest = ProfileManifest(
            profile_id=profile_id,
            revision=0,
            purge_generation=0,
            created_at=now,
            updated_at=now,
            current_version_id=version_id,
        )
        with self._new_profile_key() as (account, keys), self._mutation(
            allow_empty=True, consumer_id="repository.create_provisional_profile"
        ) as connection:
            if (
                connection.execute(
                    "SELECT 1 FROM profile_meta WHERE singleton = 1"
                ).fetchone()
                is not None
            ):
                raise ProfileAlreadyExistsError(
                    "One Personal Context profile already exists for this installation."
                )
            self._keys = keys
            self._insert_encrypted(
                connection,
                object_type="manifest",
                object_id=profile_id,
                version_id=version_id,
                value=manifest,
            )
            self._set_head(
                connection,
                object_type="manifest",
                object_id=profile_id,
                version_id=version_id,
                expected_version_id=None,
            )
            connection.execute(
                """
                INSERT INTO profile_meta(
                    singleton, profile_id, purge_generation, destroyed,
                    current_manifest_version, created_at, key_account
                ) VALUES (1, ?, 0, 0, ?, ?, ?)
                """,
                (profile_id, version_id, _now_text(), account),
            )
            self._record_key_custody(connection, account)
            self._insert_outbox(
                connection,
                object_type="manifest",
                object_id=manifest.profile_id,
                version_id=manifest.current_version_id,
                body={"version": 1, "manifest": manifest.model_dump(mode="json")},
            )
        return manifest

    @_admitted_operation
    def create_profile_with_global_scope(
        self, manifest: ProfileManifest, global_scope: ProfileScope
    ) -> None:
        """Atomically persist one manifest and its required global scope."""

        manifest = self._fresh_native_v1("manifest", manifest)
        global_scope = self._fresh_native_v1("scope", global_scope)
        if (
            global_scope.profile_id != manifest.profile_id
            or global_scope.kind is not ScopeKind.GLOBAL
        ):
            raise ValueError("Global scope must belong to the new profile.")
        with self._new_profile_key() as (account, keys), self._mutation(
            allow_empty=True, consumer_id="repository.create_profile_with_global_scope"
        ) as connection:
            if (
                connection.execute(
                    "SELECT 1 FROM profile_meta WHERE singleton = 1"
                ).fetchone()
                is not None
            ):
                raise ProfileAlreadyExistsError(
                    "One Personal Context profile already exists for this installation."
                )
            self._keys = keys
            self._insert_encrypted(
                connection,
                object_type="manifest",
                object_id=manifest.profile_id,
                version_id=manifest.current_version_id,
                value=manifest,
            )
            self._set_head(
                connection,
                object_type="manifest",
                object_id=manifest.profile_id,
                version_id=manifest.current_version_id,
                expected_version_id=None,
            )
            self._insert_scope(connection, global_scope, expected_version_id=None)
            connection.execute(
                """
                INSERT INTO profile_meta(
                    singleton, profile_id, purge_generation, destroyed,
                    current_manifest_version, created_at, key_account
                ) VALUES (1, ?, ?, 0, ?, ?, ?)
                """,
                (
                    manifest.profile_id,
                    manifest.purge_generation,
                    manifest.current_version_id,
                    _now_text(),
                    account,
                ),
            )
            self._record_key_custody(connection, account)
            self._insert_outbox(
                connection,
                object_type="manifest",
                object_id=manifest.profile_id,
                version_id=manifest.current_version_id,
                body={"version": 1, "manifest": manifest.model_dump(mode="json")},
            )
            self._insert_outbox(
                connection,
                object_type="scope",
                object_id=global_scope.scope_id,
                version_id=global_scope.version_id,
                body={"version": 1, "scope": global_scope.model_dump(mode="json")},
            )

    @_admitted_operation
    def reinitialize_destroyed_profile(
        self, manifest: ProfileManifest, global_scope: ProfileScope
    ) -> None:
        """Explicitly replace one destroyed local generation with a fresh profile."""

        manifest = self._fresh_native_v1("manifest", manifest)
        global_scope = self._fresh_native_v1("scope", global_scope)
        if (
            global_scope.profile_id != manifest.profile_id
            or global_scope.kind is not ScopeKind.GLOBAL
        ):
            raise ValueError("Global scope must belong to the new profile.")
        with self._connection() as connection:
            state = self._bootstrap_state(connection, is_new=False)
            meta = state[1]
            if meta is None or not meta[3] or meta[5] != "":
                raise ProfileDestroyedError("A fresh profile requires a confirmed local removal.")
        with self._new_profile_key() as (account, keys), self._transaction() as connection:
            self._require_supported_storage(
                connection, consumer_id="repository.reinitialize_destroyed_profile"
            )
            if self._bootstrap_state(connection, is_new=False) != state:
                raise ProfileLockedError("personal_context_bootstrap_changed")
            self._keys = keys
            connection.execute("DELETE FROM profile_meta WHERE singleton = 1")
            self._insert_encrypted(
                connection,
                object_type="manifest",
                object_id=manifest.profile_id,
                version_id=manifest.current_version_id,
                value=manifest,
            )
            self._set_head(
                connection,
                object_type="manifest",
                object_id=manifest.profile_id,
                version_id=manifest.current_version_id,
                expected_version_id=None,
            )
            self._insert_scope(connection, global_scope, expected_version_id=None)
            connection.execute(
                """
                INSERT INTO profile_meta(
                    singleton, profile_id, purge_generation, destroyed,
                    current_manifest_version, created_at, key_account
                ) VALUES (1, ?, ?, 0, ?, ?, ?)
                """,
                (
                    manifest.profile_id,
                    manifest.purge_generation,
                    manifest.current_version_id,
                    _now_text(),
                    account,
                ),
            )
            self._record_key_custody(connection, account)
            self._insert_outbox(
                connection,
                object_type="manifest",
                object_id=manifest.profile_id,
                version_id=manifest.current_version_id,
                body={"version": 1, "manifest": manifest.model_dump(mode="json")},
            )
            self._insert_outbox(
                connection,
                object_type="scope",
                object_id=global_scope.scope_id,
                version_id=global_scope.version_id,
                body={"version": 1, "scope": global_scope.model_dump(mode="json")},
            )

    @_admitted_operation
    def get_manifest(self) -> ProfileManifest | None:
        """Return only a supported current V1 manifest through its owner guard."""
        with self._read_connection(consumer_id="repository.get_manifest") as connection:
            decoded = self._manifest_on_connection(
                connection, consumer_id="repository.get_manifest"
            )
            return None if decoded is None else decoded.value

    @staticmethod
    def _transform_link_body(
        object_type: str,
        value: Mapping[str, Any],
        *,
        old_profile_id: str,
        new_profile_id: str,
        scope_mapping: Mapping[str, str],
    ) -> Any:
        """Rebind schema identity fields without touching user-controlled strings."""

        body = dict(value)
        if object_type == "outbox":
            canonical_types = tuple(
                name
                for name in ("manifest", "scope", "record", "proposal")
                if isinstance(body.get(name), Mapping)
            )
            if len(canonical_types) != 1:
                return body
            nested_type = canonical_types[0]
            body[nested_type] = PersonalContextRepository._transform_link_body(
                nested_type,
                body[nested_type],
                old_profile_id=old_profile_id,
                new_profile_id=new_profile_id,
                scope_mapping=scope_mapping,
            )
            return body
        if object_type == "undo":
            before_record = body.get("before_record")
            if isinstance(before_record, Mapping):
                body["before_record"] = PersonalContextRepository._transform_link_body(
                    "record",
                    before_record,
                    old_profile_id=old_profile_id,
                    new_profile_id=new_profile_id,
                    scope_mapping=scope_mapping,
                )
            return body
        if object_type not in {"manifest", "scope", "record", "proposal"}:
            return body
        if body.get("profile_id") == old_profile_id:
            body["profile_id"] = new_profile_id
        scope_id = body.get("scope_id")
        if isinstance(scope_id, str) and scope_id in scope_mapping:
            body["scope_id"] = scope_mapping[scope_id]
        if object_type == "proposal" and isinstance(
            body.get("proposed_record"), Mapping
        ):
            body["proposed_record"] = PersonalContextRepository._transform_link_body(
                "record",
                body["proposed_record"],
                old_profile_id=old_profile_id,
                new_profile_id=new_profile_id,
                scope_mapping=scope_mapping,
            )
        return body

    @_admitted_operation
    def apply_reviewed_link(
        self,
        *,
        plan: Any,
        remote: Any,
        decisions: Mapping[str, str],
        integrity_key: bytes,
    ) -> dict[str, Any]:
        """Adopt one reviewed canonical snapshot and rebaseline every retained artifact.

        SQLite convergence is one transaction. Secure key-custody activation occurs
        immediately afterward and is deliberately not described as cross-store atomic;
        callers retain the staged integrity key until this method returns.
        """

        from .reconciliation import build_reconciliation_plan

        self._fresh_native_v1("manifest", remote.manifest)
        for kind, values in (
            ("scope", remote.scopes),
            ("record", remote.records),
            ("proposal", remote.proposals),
        ):
            for value in values:
                self._fresh_native_v1(kind, value)
        old_keys = self._require_keys()
        link_account = self._checked_key_account(old_keys)
        if not isinstance(integrity_key, bytes) or len(integrity_key) != 32:
            raise ValueError("integrity_key_invalid")
        if integrity_key == old_keys.encryption_key:
            raise ValueError("integrity_key_invalid")
        if (
            plan.dataset_id != remote.dataset_id
            or plan.bootstrap_cursor != remote.cursor
        ):
            raise ValueError("link_binding_stale")

        current_manifest = self.get_manifest()
        if current_manifest is None:
            raise ValueError("link_local_profile_absent")
        current_scopes = self.list_scopes()
        current_records = self.list_records()
        current_proposals = self.list_proposals()
        current_plan = build_reconciliation_plan(
            local_manifest=current_manifest,
            local_scopes=current_scopes,
            local_records=current_records,
            local_proposals=current_proposals,
            remote=remote,
            local_workspace_bindings=self.list_validated_scope_bindings(),
            plan_id=plan.plan_id,
        )
        if current_plan.local_snapshot_token != plan.local_snapshot_token:
            raise ValueError("link_plan_stale")
        if (
            current_plan.workspace_new_scope_ids != plan.workspace_new_scope_ids
            or current_plan.workspace_mapping_conflicts
            != plan.workspace_mapping_conflicts
        ):
            raise ValueError("link_plan_stale")
        if set(decisions) != set(plan.required_decision_ids):
            raise ValueError("link_decisions_incomplete")
        if "device_only_identity_collision" in getattr(plan, "attention_codes", ()):
            raise ValueError("device_only_identity_collision")
        if getattr(plan, "proposal_conflict_ids", ()):
            raise ValueError("proposal_same_id_diverged")

        remote_scope_ids = {scope.scope_id for scope in remote.scopes}
        remote_workspace_scope_ids = {
            scope.scope_id
            for scope in remote.scopes
            if scope.kind is ScopeKind.WORKSPACE
        }
        scope_mapping = {plan.global_scope_mapping[0]: plan.global_scope_mapping[1]}
        unlinked_scope_ids: set[str] = set()
        mapped_remote_scope_ids: set[str] = set()
        reviewed_new_scope_ids = dict(plan.workspace_new_scope_ids)
        blocked_workspace_mappings = {
            (item.local_scope_id, item.remote_scope_id)
            for item in plan.workspace_mapping_conflicts
        }
        for local_scope_id in plan.local_workspace_scope_ids:
            choice = decisions[f"workspace:{local_scope_id}"]
            if choice == "new":
                try:
                    scope_mapping[local_scope_id] = reviewed_new_scope_ids[
                        local_scope_id
                    ]
                except KeyError:
                    raise ValueError("workspace_mapping_invalid") from None
            elif choice == "unlinked":
                unlinked_scope_ids.add(local_scope_id)
            elif choice in remote_scope_ids:
                if choice not in remote_workspace_scope_ids:
                    raise ValueError("workspace_mapping_invalid")
                if (local_scope_id, choice) in blocked_workspace_mappings:
                    raise ValueError("workspace_mapping_collision_requires_review")
                if choice in mapped_remote_scope_ids:
                    raise ValueError("workspace_mapping_not_one_to_one")
                mapped_remote_scope_ids.add(choice)
                scope_mapping[local_scope_id] = choice
            else:
                raise ValueError("workspace_mapping_invalid")

        selected_local_records = {
            record.record_id: record.model_copy(
                update={
                    "profile_id": remote.manifest.profile_id,
                    "scope_id": scope_mapping.get(record.scope_id, record.scope_id),
                }
            )
            for record in current_records
        }
        selected_remote_records = {
            record.record_id: record for record in remote.records
        }
        selected_local_proposals = {
            proposal.proposal_id: ProfileProposal.model_validate(
                self._transform_link_body(
                    "proposal",
                    proposal.model_dump(mode="python"),
                    old_profile_id=current_manifest.profile_id,
                    new_profile_id=remote.manifest.profile_id,
                    scope_mapping=scope_mapping,
                )
            )
            for proposal in current_proposals
        }
        selected_remote_proposals = {
            proposal.proposal_id: proposal for proposal in remote.proposals
        }
        losing_local_ids: set[str] = set()
        losing_remote_ids: set[str] = set()
        for conflict in plan.version_conflicts:
            choice = decisions[conflict.decision_id]
            if choice == "local":
                local = selected_local_records[conflict.record_id]
                server = selected_remote_records[conflict.record_id]
                if local.kind is not server.kind or local.scope_id != server.scope_id:
                    raise ValueError("record_merge_identity_incompatible")
                selected_local_records[conflict.record_id] = (
                    ProfileRecord.model_validate(
                        {
                            **server.model_dump(mode="python"),
                            "payload": local.payload,
                            "semantic_key": local.semantic_key,
                            "state": local.state,
                            "controls": local.controls,
                            "provenance": local.provenance,
                            "updated_at": max(local.updated_at, server.updated_at),
                            "expires_at": local.expires_at,
                            "no_expiry": local.no_expiry,
                            "version_id": _uuid("record-merge-version"),
                            "parent_version_id": server.version_id,
                        }
                    )
                )
                losing_remote_ids.add(conflict.record_id)
            elif choice == "server":
                losing_local_ids.add(conflict.record_id)
            else:
                raise ValueError("record_decision_invalid")
        for collision in plan.key_collisions:
            choice = decisions[collision.decision_id]
            if choice in {"local", "server"}:
                candidates = [
                    record_id
                    for record_id in collision.record_ids
                    if (
                        record_id in selected_local_records
                        if choice == "local"
                        else record_id in selected_remote_records
                    )
                ]
                if len(candidates) != 1:
                    raise ValueError("record_decision_invalid")
                choice = candidates[0]
            elif choice not in collision.record_ids:
                raise ValueError("record_decision_invalid")
            for record_id in collision.record_ids:
                if record_id == choice:
                    continue
                if record_id in selected_local_records:
                    losing_local_ids.add(record_id)
                if record_id in selected_remote_records:
                    losing_remote_ids.add(record_id)

        remote_tombstones: dict[str, ProfileRecord] = {}
        for record_id in losing_remote_ids:
            if record_id in selected_local_records:
                continue
            server = selected_remote_records[record_id]
            remote_tombstones[record_id] = ProfileRecord.model_validate(
                {
                    **server.model_dump(mode="python"),
                    "payload": None,
                    "semantic_key": None,
                    "state": RecordState.DELETED,
                    "version_id": _uuid("record-tombstone-version"),
                    "parent_version_id": server.version_id,
                    "expires_at": None,
                    "no_expiry": False,
                }
            )

        active_occupants: dict[tuple[str, str, str, str], str] = {}
        collision_candidates = [
            item
            for record_id, item in selected_local_records.items()
            if record_id not in losing_local_ids
        ] + [
            item
            for record_id, item in selected_remote_records.items()
            if record_id not in losing_remote_ids
        ]
        for item in collision_candidates:
            if item.state is not RecordState.ACTIVE or item.semantic_key is None:
                continue
            semantic = (
                item.scope_id,
                item.kind.value,
                item.semantic_key.namespace,
                item.semantic_key.subject,
            )
            occupant = active_occupants.setdefault(semantic, item.record_id)
            if occupant != item.record_id:
                raise ValueError("workspace_mapping_collision_requires_review")

        new_keys = ProfileKeyMaterial(
            encryption_key=old_keys.encryption_key,
            integrity_key=integrity_key,
            key_version=old_keys.key_version + 1,
        )
        old_profile_id = current_manifest.profile_id
        reviewed_lineage: set[tuple[str, str, str]] = {
            (
                "personal_context.manifest",
                remote.manifest.profile_id,
                remote.manifest.current_version_id,
            ),
            *(
                ("personal_context.scope", item.scope_id, item.version_id)
                for item in remote.scopes
            ),
            *(
                ("personal_context.record", item.record_id, item.version_id)
                for item in remote.records
            ),
            *(
                (
                    "personal_context.record",
                    item.record_id,
                    item.parent_version_id,
                )
                for item in remote.records
                if item.parent_version_id is not None
            ),
        }
        try:
            with self._transaction() as connection:
                self._require_legacy_on_connection(
                    connection, consumer_id="repository.apply_reviewed_link"
                )
                if self._account_on(connection) != link_account:
                    raise ProfileLockedError("Profile key account changed.")
                freeze = connection.execute(
                    "SELECT plan_id, snapshot_token FROM first_link_freeze "
                    "WHERE singleton = 1"
                ).fetchone()
                if (
                    freeze is None
                    or freeze["plan_id"] != plan.plan_id
                    or not hmac.compare_digest(
                        str(freeze["snapshot_token"]), plan.local_snapshot_token
                    )
                ):
                    raise ValueError("personal_context_link_freeze_mismatch")

                def current_values(
                    object_type: str, model: type[BaseModel]
                ) -> list[Any]:
                    current_rows = connection.execute(
                        "SELECT encrypted_objects.* FROM object_heads "
                        "JOIN encrypted_objects USING (object_type, object_id, version_id) "
                        "WHERE object_type = ? ORDER BY object_id",
                        (object_type,),
                    ).fetchall()
                    return [
                        model.model_validate_json(
                            self._decrypt_row(
                                row,
                                consumer_id="repository.apply_reviewed_link",
                                connection=connection,
                            )
                        )
                        for row in current_rows
                    ]

                transactional_manifests = current_values("manifest", ProfileManifest)
                transactional_bindings: dict[str, Mapping[str, object]] = {}
                for binding_row in connection.execute(
                    "SELECT encrypted_objects.* FROM local_scope_bindings "
                    "JOIN encrypted_objects ON encrypted_objects.object_type = 'scope_binding' "
                    "AND encrypted_objects.object_id = local_scope_bindings.scope_id "
                    "AND encrypted_objects.version_id = "
                    "local_scope_bindings.encrypted_binding_version"
                ).fetchall():
                    transactional_bindings[str(binding_row["object_id"])] = json.loads(
                        self._decrypt_row(
                            binding_row,
                            consumer_id="repository.apply_reviewed_link",
                            connection=connection,
                        )
                    )
                if len(transactional_manifests) != 1:
                    raise ValueError("link_plan_stale")
                transactional_plan = build_reconciliation_plan(
                    local_manifest=transactional_manifests[0],
                    local_scopes=current_values("scope", ProfileScope),
                    local_records=current_values("record", ProfileRecord),
                    local_proposals=current_values("proposal", ProfileProposal),
                    remote=remote,
                    local_workspace_bindings=transactional_bindings,
                    plan_id=plan.plan_id,
                )
                if transactional_plan.local_snapshot_token != plan.local_snapshot_token:
                    raise ValueError("link_plan_stale")
                heads = connection.execute(
                    "SELECT object_type, object_id, version_id FROM object_heads"
                ).fetchall()
                transformed_heads: list[tuple[str, str, str]] = []
                for head in heads:
                    object_type = str(head["object_type"])
                    object_id = str(head["object_id"])
                    if (
                        object_type == "scope_binding"
                        and object_id in unlinked_scope_ids
                    ):
                        continue
                    if object_type == "record" and object_id in losing_local_ids:
                        continue
                    if object_type == "outbox":
                        outbox = connection.execute(
                            "SELECT object_id FROM encrypted_outbox WHERE outbox_id = ?",
                            (object_id,),
                        ).fetchone()
                        if (
                            outbox is not None
                            and outbox["object_id"] in losing_local_ids
                        ):
                            continue
                    if object_type == "manifest" and object_id == old_profile_id:
                        object_id = remote.manifest.profile_id
                    elif object_type in {
                        "scope",
                        "scope_binding",
                        "scope_runtime_policy",
                    }:
                        object_id = scope_mapping.get(object_id, object_id)
                    transformed_heads.append(
                        (object_type, object_id, str(head["version_id"]))
                    )
                rows = connection.execute(
                    "SELECT * FROM encrypted_objects ORDER BY rowid"
                ).fetchall()
                transformed: list[tuple[dict[str, Any], dict[str, Any]]] = []
                for row in rows:
                    if (
                        row["object_type"] == "scope_binding"
                        and row["object_id"] in unlinked_scope_ids
                    ):
                        continue
                    if (
                        row["object_type"] == "record"
                        and row["object_id"] in losing_local_ids
                    ):
                        continue
                    if row["object_type"] == "outbox":
                        outbox = connection.execute(
                            "SELECT object_id FROM encrypted_outbox WHERE outbox_id = ?",
                            (row["object_id"],),
                        ).fetchone()
                        if (
                            outbox is not None
                            and outbox["object_id"] in losing_local_ids
                        ):
                            continue
                    body = json.loads(
                        self._decrypt_row(
                            row,
                            consumer_id="repository.apply_reviewed_link",
                            connection=connection,
                        )
                    )
                    object_id = row["object_id"]
                    if row["object_type"] == "manifest" and object_id == old_profile_id:
                        object_id = remote.manifest.profile_id
                    elif row["object_type"] in {
                        "scope",
                        "scope_binding",
                        "scope_runtime_policy",
                    }:
                        object_id = scope_mapping.get(object_id, object_id)
                    transformed.append(
                        (
                            {
                                "object_type": row["object_type"],
                                "object_id": object_id,
                                "version_id": row["version_id"],
                                "scope_id": scope_mapping.get(
                                    row["scope_id"], row["scope_id"]
                                ),
                                "is_tombstone": bool(row["is_tombstone"]),
                            },
                            self._transform_link_body(
                                str(row["object_type"]),
                                body,
                                old_profile_id=old_profile_id,
                                new_profile_id=remote.manifest.profile_id,
                                scope_mapping=scope_mapping,
                            ),
                        )
                    )

                if losing_local_ids:
                    connection.execute(
                        f"DELETE FROM encrypted_outbox WHERE object_id IN ({','.join('?' for _ in losing_local_ids)})",
                        tuple(losing_local_ids),
                    )
                connection.execute("DELETE FROM encrypted_objects")
                connection.execute("DELETE FROM object_heads")
                self._keys = new_keys
                # Keep a valid current root throughout the private rebaseline.
                # Later comparisons remain guarded; no temporary permit is needed.
                self._insert_encrypted(
                    connection,
                    object_type="manifest",
                    object_id=remote.manifest.profile_id,
                    version_id=remote.manifest.current_version_id,
                    value=remote.manifest,
                )
                connection.execute(
                    "INSERT INTO object_heads VALUES (?, ?, ?)",
                    (
                        "manifest",
                        remote.manifest.profile_id,
                        remote.manifest.current_version_id,
                    ),
                )
                connection.execute(
                    "UPDATE profile_meta SET profile_id = ?, purge_generation = ?, "
                    "current_manifest_version = ? WHERE singleton = 1",
                    (
                        remote.manifest.profile_id,
                        remote.purge_generation,
                        remote.manifest.current_version_id,
                    ),
                )
                for metadata, body in transformed:
                    if (
                        metadata["object_type"],
                        metadata["object_id"],
                        metadata["version_id"],
                    ) == (
                        "manifest",
                        remote.manifest.profile_id,
                        remote.manifest.current_version_id,
                    ):
                        continue
                    self._insert_encrypted(connection, value=body, **metadata)
                for object_type, object_id, version_id in transformed_heads:
                    if object_type in {"manifest", "scope", "record", "proposal"}:
                        continue
                    exists = connection.execute(
                        "SELECT 1 FROM encrypted_objects WHERE object_type = ? "
                        "AND object_id = ? AND version_id = ?",
                        (object_type, object_id, version_id),
                    ).fetchone()
                    if exists is not None:
                        connection.execute(
                            "INSERT OR REPLACE INTO object_heads VALUES (?, ?, ?)",
                            (object_type, object_id, version_id),
                        )

                def ensure_object(
                    object_type: str,
                    object_id: str,
                    version_id: str,
                    value: BaseModel,
                    scope_id: str | None = None,
                ) -> None:
                    existing = connection.execute(
                        "SELECT * FROM encrypted_objects WHERE object_type = ? "
                        "AND object_id = ? AND version_id = ?",
                        (object_type, object_id, version_id),
                    ).fetchone()
                    if existing is not None:
                        if self._decrypt_row(
                            existing,
                            consumer_id="repository.apply_reviewed_link",
                            connection=connection,
                        ) != self._canonical_payload(value):
                            connection.execute(
                                "DELETE FROM encrypted_objects WHERE object_type = ? "
                                "AND object_id = ? AND version_id = ?",
                                (object_type, object_id, version_id),
                            )
                        else:
                            return
                    self._insert_encrypted(
                        connection,
                        object_type=object_type,
                        object_id=object_id,
                        version_id=version_id,
                        scope_id=scope_id,
                        is_tombstone=(
                            object_type == "record"
                            and getattr(value, "state", None) is RecordState.DELETED
                        ),
                        value=value,
                    )

                selected_scopes: dict[str, ProfileScope] = {
                    scope.scope_id: scope for scope in remote.scopes
                }
                for scope in current_scopes:
                    if scope.kind is ScopeKind.GLOBAL:
                        continue
                    mapped_id = scope_mapping.get(scope.scope_id, scope.scope_id)
                    if mapped_id in selected_scopes:
                        continue
                    selected_scopes[mapped_id] = scope.model_copy(
                        update={
                            "profile_id": remote.manifest.profile_id,
                            "scope_id": mapped_id,
                        }
                    )
                for scope in selected_scopes.values():
                    ensure_object(
                        "scope", scope.scope_id, scope.version_id, scope, scope.scope_id
                    )
                    connection.execute(
                        "INSERT OR REPLACE INTO object_heads VALUES (?, ?, ?)",
                        ("scope", scope.scope_id, scope.version_id),
                    )

                merged_records = {
                    record_id: record
                    for record_id, record in selected_local_records.items()
                    if record_id not in losing_local_ids
                }
                merged_records.update(
                    {
                        record_id: record
                        for record_id, record in selected_remote_records.items()
                        if record_id not in losing_remote_ids
                    }
                )
                merged_records.update(remote_tombstones)
                for record in merged_records.values():
                    ensure_object(
                        "record",
                        record.record_id,
                        record.version_id,
                        record,
                        record.scope_id,
                    )
                    connection.execute(
                        "INSERT OR REPLACE INTO object_heads VALUES (?, ?, ?)",
                        ("record", record.record_id, record.version_id),
                    )

                merged_proposals = dict(selected_local_proposals)
                merged_proposals.update(selected_remote_proposals)
                for proposal in merged_proposals.values():
                    proposal_version = (
                        "sync-proposal-sha256:"
                        + hashlib.sha256(canonical_bytes(proposal)).hexdigest()
                    )
                    ensure_object(
                        "proposal",
                        proposal.proposal_id,
                        proposal_version,
                        proposal,
                        proposal.scope_id,
                    )
                    connection.execute(
                        "INSERT OR REPLACE INTO object_heads VALUES (?, ?, ?)",
                        ("proposal", proposal.proposal_id, proposal_version),
                    )

                for selected_table in _REBASELINE_TABLES:
                    table = _validated_rebaseline_identifier(
                        selected_table, "Personal Context rebaseline table"
                    )
                    metadata = connection.execute(f"SELECT * FROM {table}").fetchall()
                    connection.execute(f"DELETE FROM {table}")
                    columns = (
                        tuple(
                            _validated_rebaseline_identifier(
                                column,
                                "Personal Context rebaseline column",
                            )
                            for column in metadata[0].keys()  # noqa: SIM118 — sqlite3.Row iterates values.
                        )
                        if metadata
                        else ()
                    )
                    for item in metadata:
                        if (
                            table == "local_scope_bindings"
                            and item[0] in unlinked_scope_ids
                        ):
                            continue
                        values = list(item)
                        values[0] = scope_mapping.get(values[0], values[0])
                        connection.execute(
                            f"INSERT OR REPLACE INTO {table}({','.join(columns)}) "
                            f"VALUES ({','.join('?' for _ in columns)})",
                            values,
                        )
                connection.execute("DELETE FROM local_unlinked_scopes")
                connection.executemany(
                    "INSERT INTO local_unlinked_scopes(scope_id, reviewed_plan_id) "
                    "VALUES (?, ?)",
                    (
                        (scope_id, plan.plan_id)
                        for scope_id in sorted(unlinked_scope_ids)
                    ),
                )
                for outbox in connection.execute(
                    "SELECT outbox_id, object_type, object_id FROM encrypted_outbox"
                ).fetchall():
                    mapped_object_id = outbox["object_id"]
                    if (
                        outbox["object_type"] == "manifest"
                        and mapped_object_id == old_profile_id
                    ):
                        mapped_object_id = remote.manifest.profile_id
                    elif outbox["object_type"] == "scope":
                        mapped_object_id = scope_mapping.get(
                            mapped_object_id, mapped_object_id
                        )
                    connection.execute(
                        "UPDATE encrypted_outbox SET object_id = ? WHERE outbox_id = ?",
                        (mapped_object_id, outbox["outbox_id"]),
                    )

                # Replace the provisional journal with the exact reviewed canonical
                # materialization delta. Remote winners and exact server heads must
                # never be echoed, and no stale provisional body may survive rebind.
                connection.execute("DELETE FROM encrypted_outbox")
                connection.execute(
                    "DELETE FROM object_heads WHERE object_type = 'outbox'"
                )
                connection.execute(
                    "DELETE FROM encrypted_objects WHERE object_type = 'outbox'"
                )
                linked_scope_ids = {
                    str(row["scope_id"])
                    for row in connection.execute(
                        "SELECT scope_id FROM local_scope_bindings"
                    ).fetchall()
                }
                linked_scope_ids.add(plan.global_scope_mapping[1])
                remote_heads = {
                    ("manifest", remote.manifest.profile_id): (
                        remote.manifest.current_version_id
                    ),
                    **{
                        ("scope", item.scope_id): item.version_id
                        for item in remote.scopes
                    },
                    **{
                        ("record", item.record_id): item.version_id
                        for item in remote.records
                    },
                    **{
                        ("proposal", item.proposal_id): (
                            "sync-proposal-sha256:"
                            + hashlib.sha256(canonical_bytes(item)).hexdigest()
                        )
                        for item in remote.proposals
                    },
                }
                materialization: list[tuple[str, str, str, BaseModel]] = []
                materialization.extend(
                    ("scope", item.scope_id, item.version_id, item)
                    for item in selected_scopes.values()
                    if item.scope_id in linked_scope_ids
                )
                local_history_ids = set(plan.local_only_record_ids)
                for record_id in sorted(local_history_ids):
                    final_head = merged_records.get(record_id)
                    if (
                        final_head is None
                        or final_head.scope_id not in linked_scope_ids
                    ):
                        continue
                    history_rows = connection.execute(
                        "SELECT * FROM encrypted_objects WHERE object_type = 'record' "
                        "AND object_id = ?",
                        (record_id,),
                    ).fetchall()
                    history = {
                        str(row["version_id"]): ProfileRecord.model_validate_json(
                            self._decrypt_row(
                                row,
                                consumer_id="repository.apply_reviewed_link",
                                connection=connection,
                            )
                        )
                        for row in history_rows
                    }
                    lineage: list[ProfileRecord] = []
                    version_id: str | None = final_head.version_id
                    seen: set[str] = set()
                    while version_id is not None:
                        if version_id in seen or version_id not in history:
                            raise ValueError("local_record_lineage_invalid")
                        seen.add(version_id)
                        item = history[version_id]
                        lineage.append(item)
                        version_id = item.parent_version_id
                    materialization.extend(
                        ("record", item.record_id, item.version_id, item)
                        for item in reversed(lineage)
                    )
                materialization.extend(
                    ("record", item.record_id, item.version_id, item)
                    for item in merged_records.values()
                    if item.record_id not in local_history_ids
                    and item.scope_id in linked_scope_ids
                    and item.controls.sync_mode is SyncMode.SYNCABLE
                )
                materialization.extend(
                    (
                        "proposal",
                        item.proposal_id,
                        "sync-proposal-sha256:"
                        + hashlib.sha256(canonical_bytes(item)).hexdigest(),
                        item,
                    )
                    for item in merged_proposals.values()
                    if item.scope_id in linked_scope_ids
                    and (
                        item.proposed_record is None
                        or item.proposed_record.controls.sync_mode is SyncMode.SYNCABLE
                    )
                )
                for object_type, object_id, version_id, item in materialization:
                    reviewed_lineage.add(
                        (f"personal_context.{object_type}", object_id, version_id)
                    )
                    if remote_heads.get((object_type, object_id)) == version_id:
                        continue
                    self._insert_outbox(
                        connection,
                        object_type=object_type,
                        object_id=object_id,
                        version_id=version_id,
                        body={
                            "version": 1,
                            object_type: item.model_dump(mode="json"),
                        },
                    )
                connection.execute(
                    "INSERT OR REPLACE INTO first_link_rebaseline_commit("
                    "singleton, plan_id, target_profile_id, "
                    "target_integrity_key_id, target_key_record_id, "
                    "target_purge_generation, rebaseline_version, created_at) "
                    "VALUES (1, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        plan.plan_id,
                        remote.manifest.profile_id,
                        remote.integrity_key_id,
                        remote.key_record_id,
                        remote.purge_generation,
                        new_keys.key_version,
                        _now_text(),
                    ),
                )
        except BaseException:
            self._keys = old_keys
            raise

        replace = getattr(self._protector, "replace", None)
        if not callable(replace):
            raise ProfileKeyActivationPendingError(
                "Profile link key activation is pending."
            )
        self._lifecycle.assert_admissible(self._owner)
        try:
            replace(link_account, new_keys)
        except BaseException as exc:
            raise ProfileKeyActivationPendingError(
                "Profile link key activation is pending."
            ) from exc
        return {
            "rebaseline_version": new_keys.key_version,
            "reviewed_lineage": [list(item) for item in sorted(reviewed_lineage)],
        }

    @_admitted_operation
    def first_link_head_rows(self) -> tuple[tuple[str, str, str], ...]:
        """Return content-free canonical head identities for convergence checks."""

        with self._read_connection(
            consumer_id="repository.first_link_head_rows"
        ) as connection:
            rows = connection.execute(
                "SELECT object_type, object_id, version_id FROM object_heads "
                "WHERE object_type IN ('manifest', 'scope', 'record', 'proposal') "
                "ORDER BY object_type, object_id"
            ).fetchall()
        return tuple(
            (str(row["object_type"]), str(row["object_id"]), str(row["version_id"]))
            for row in rows
        )

    @_admitted_operation
    def first_link_sync_heads(self) -> dict[str, dict[str, str]]:
        """Return exact eligible heads, excluding unlinked and device-only objects."""

        manifest = self.get_manifest()
        if manifest is None:
            raise ValueError("link_local_profile_absent")
        bindings = self.list_validated_scope_bindings()
        scopes = self.list_scopes()
        linked_scope_ids = {
            scope.scope_id
            for scope in scopes
            if scope.kind is ScopeKind.GLOBAL or scope.scope_id in bindings
        }
        heads: dict[str, dict[str, str]] = {
            "personal_context.manifest": {
                manifest.profile_id: manifest.current_version_id
            },
            "personal_context.scope": {
                scope.scope_id: scope.version_id
                for scope in scopes
                if scope.scope_id in linked_scope_ids
            },
            "personal_context.record": {
                record.record_id: record.version_id
                for record in self.list_records()
                if record.scope_id in linked_scope_ids
                and record.controls.sync_mode is SyncMode.SYNCABLE
            },
            "personal_context.proposal": {},
        }
        proposal_versions = {
            object_id: version_id
            for object_type, object_id, version_id in self.first_link_head_rows()
            if object_type == "proposal"
        }
        heads["personal_context.proposal"] = {
            proposal.proposal_id: proposal_versions[proposal.proposal_id]
            for proposal in self.list_proposals()
            if proposal.scope_id in linked_scope_ids
            and (
                proposal.proposed_record is None
                or proposal.proposed_record.controls.sync_mode is SyncMode.SYNCABLE
            )
        }
        return heads

    @_admitted_operation
    def first_link_reviewed_lineage(self) -> list[list[str]]:
        """Return content-free eligible heads plus retained materialization history."""

        heads = self.first_link_sync_heads()
        lineage = {
            (domain, object_id, version_id)
            for domain, objects in heads.items()
            for object_id, version_id in objects.items()
        }
        with self._read_connection(
            consumer_id="repository.first_link_reviewed_lineage"
        ) as connection:
            lineage.update(
                (
                    f"personal_context.{row['object_type']}",
                    str(row["object_id"]),
                    str(row["version_id"]),
                )
                for row in connection.execute(
                    "SELECT object_type, object_id, version_id FROM encrypted_outbox"
                )
                if str(row["object_type"])
                in {"manifest", "scope", "record", "proposal", "purge"}
            )
        return [list(item) for item in sorted(lineage)]

    @_admitted_operation
    def commit_manifest_version(
        self,
        manifest: ProfileManifest,
        *,
        expected_version_id: str,
    ) -> None:
        """Commit one exact synced manifest revision without an outbound echo."""

        manifest = self._fresh_native_v1("manifest", manifest)
        with self._mutation(
            profile_id=manifest.profile_id,
            consumer_id="repository.commit_manifest_version",
        ) as connection:
            meta = connection.execute(
                "SELECT current_manifest_version FROM profile_meta WHERE singleton = 1"
            ).fetchone()
            if meta is None or meta["current_manifest_version"] != expected_version_id:
                raise ConcurrentProfileUpdateError(
                    "Profile manifest changed concurrently."
                )
            row = connection.execute(
                "SELECT * FROM encrypted_objects WHERE object_type = 'manifest' "
                "AND object_id = ? AND version_id = ?",
                (manifest.profile_id, expected_version_id),
            ).fetchone()
            if row is None:
                raise ProfileIntegrityError("Current manifest is unavailable.")
            current = ProfileManifest.model_validate_json(
                self._decrypt_row(
                    row,
                    consumer_id="repository.commit_manifest_version",
                    connection=connection,
                )
            )
            if (
                manifest.revision != current.revision + 1
                or manifest.purge_generation != current.purge_generation
                or manifest.created_at != current.created_at
                or manifest.current_version_id == expected_version_id
                or manifest.updated_at < current.updated_at
            ):
                raise ConcurrentProfileUpdateError("Manifest lineage changed.")
            self._insert_encrypted(
                connection,
                object_type="manifest",
                object_id=manifest.profile_id,
                version_id=manifest.current_version_id,
                value=manifest,
            )
            self._set_head(
                connection,
                object_type="manifest",
                object_id=manifest.profile_id,
                version_id=manifest.current_version_id,
                expected_version_id=expected_version_id,
            )
            connection.execute(
                "UPDATE profile_meta SET current_manifest_version = ?, "
                "purge_generation = ? WHERE singleton = 1",
                (manifest.current_version_id, manifest.purge_generation),
            )

    @_admitted_operation
    def commit_record_version(
        self,
        record: ProfileRecord,
        *,
        expected_version_id: str | None,
        outbox_body: Mapping[str, Any] | None = None,
        allow_orphan_tombstone: bool = False,
    ) -> None:
        """Atomically insert an immutable record, CAS its head, and queue sync."""

        record = self._fresh_native_v1("record", record)
        orphan_tombstone = (
            allow_orphan_tombstone
            and expected_version_id is None
            and record.parent_version_id is not None
            and record.state is RecordState.DELETED
            and record.payload is None
        )
        with self._mutation(
            profile_id=record.profile_id, consumer_id="repository.commit_record_version"
        ) as connection:
            if record.parent_version_id != expected_version_id and not orphan_tombstone:
                raise ConcurrentProfileUpdateError(
                    "Record parent does not match the expected head."
                )
            self._insert_encrypted(
                connection,
                object_type="record",
                object_id=record.record_id,
                version_id=record.version_id,
                scope_id=record.scope_id,
                is_tombstone=record.state.value == "deleted",
                value=record,
            )
            self._set_head(
                connection,
                object_type="record",
                object_id=record.record_id,
                version_id=record.version_id,
                expected_version_id=expected_version_id,
            )
            if (
                outbox_body is not None
                and record.controls.sync_mode is SyncMode.SYNCABLE
            ):
                self._insert_outbox(
                    connection,
                    object_type="record",
                    object_id=record.record_id,
                    version_id=record.version_id,
                    body=outbox_body,
                )

    @_admitted_operation
    def commit_record_and_manifest(
        self,
        record: ProfileRecord,
        manifest: ProfileManifest,
        *,
        expected_record_version: str | None,
        expected_manifest_version: str,
        undo_id: str | None = None,
        undo_body: Mapping[str, Any] | None = None,
        undo_expires_at: str | None = None,
        consume_undo_id: str | None = None,
        outbox_body: Mapping[str, Any] | None = None,
        authority_fence: AgentAuthorityFence | None = None,
    ) -> None:
        """Atomically CAS a record, next manifest, outbox, and optional Undo."""

        record = self._fresh_native_v1("record", record)
        manifest = self._fresh_native_v1("manifest", manifest)
        if record.profile_id != manifest.profile_id:
            raise ValueError("Record and manifest profile identities differ.")
        if record.parent_version_id != expected_record_version:
            raise ConcurrentProfileUpdateError(
                "Record parent does not match the expected head."
            )
        if (undo_body is None) != (undo_id is None) or (undo_body is None) != (
            undo_expires_at is None
        ):
            raise ValueError("Undo metadata must be supplied together.")

        with self._mutation(
            profile_id=record.profile_id,
            consumer_id="repository.commit_record_and_manifest",
        ) as connection:
            self._require_authority_fence(connection, authority_fence)
            meta = connection.execute(
                "SELECT current_manifest_version FROM profile_meta WHERE singleton = 1"
            ).fetchone()
            if (
                meta is None
                or meta["current_manifest_version"] != expected_manifest_version
            ):
                raise ConcurrentProfileUpdateError(
                    "Profile manifest changed concurrently."
                )
            current_manifest_row = connection.execute(
                "SELECT * FROM encrypted_objects WHERE object_type = 'manifest' "
                "AND object_id = ? AND version_id = ?",
                (manifest.profile_id, expected_manifest_version),
            ).fetchone()
            if current_manifest_row is None:
                raise ProfileIntegrityError("Current manifest is unavailable.")
            current_manifest = ProfileManifest.model_validate_json(
                self._decrypt_row(
                    current_manifest_row,
                    consumer_id="repository.commit_record_and_manifest",
                    connection=connection,
                )
            )
            if (
                manifest.revision != current_manifest.revision + 1
                or manifest.purge_generation != current_manifest.purge_generation
                or manifest.created_at != current_manifest.created_at
            ):
                raise ValueError("Next manifest is not a valid revision successor.")

            self._insert_encrypted(
                connection,
                object_type="record",
                object_id=record.record_id,
                version_id=record.version_id,
                scope_id=record.scope_id,
                is_tombstone=record.state.value == "deleted",
                value=record,
            )
            self._set_head(
                connection,
                object_type="record",
                object_id=record.record_id,
                version_id=record.version_id,
                expected_version_id=expected_record_version,
            )
            if record.state is RecordState.DELETED:
                self._retire_record_content(
                    connection,
                    record.record_id,
                    keep_version_id=record.version_id,
                )
            self._insert_encrypted(
                connection,
                object_type="manifest",
                object_id=manifest.profile_id,
                version_id=manifest.current_version_id,
                value=manifest,
            )
            self._set_head(
                connection,
                object_type="manifest",
                object_id=manifest.profile_id,
                version_id=manifest.current_version_id,
                expected_version_id=expected_manifest_version,
            )
            connection.execute(
                "UPDATE profile_meta SET current_manifest_version = ?, "
                "purge_generation = ? WHERE singleton = 1",
                (manifest.current_version_id, manifest.purge_generation),
            )
            self._insert_outbox(
                connection,
                object_type="manifest",
                object_id=manifest.profile_id,
                version_id=manifest.current_version_id,
                body={"version": 1, "manifest": manifest.model_dump(mode="json")},
            )
            if undo_body is not None:
                assert undo_id is not None and undo_expires_at is not None
                prior_undo = connection.execute(
                    "SELECT undo_id FROM local_undo WHERE record_id = ?",
                    (record.record_id,),
                ).fetchall()
                for row in prior_undo:
                    self._delete_undo(connection, row["undo_id"])
                undo_version = _uuid("undo-version")
                self._insert_encrypted(
                    connection,
                    object_type="undo",
                    object_id=undo_id,
                    version_id=undo_version,
                    scope_id=record.scope_id,
                    value=undo_body,
                )
                connection.execute(
                    "INSERT INTO local_undo VALUES (?, ?, ?, ?, ?)",
                    (
                        undo_id,
                        record.record_id,
                        undo_version,
                        undo_expires_at,
                        _now_text(),
                    ),
                )
            if consume_undo_id is not None:
                self._delete_undo(connection, consume_undo_id)
            if (
                outbox_body is not None
                and record.controls.sync_mode is SyncMode.SYNCABLE
            ):
                self._insert_outbox(
                    connection,
                    object_type="record",
                    object_id=record.record_id,
                    version_id=record.version_id,
                    body=outbox_body,
                )

    @_admitted_operation
    def commit_interview_batch(
        self,
        records: tuple[ProfileRecord, ...],
        manifest: ProfileManifest,
        *,
        expected_record_versions: Mapping[str, str | None],
        expected_manifest_version: str,
    ) -> None:
        """Atomically commit selected interview records and one manifest revision."""

        manifest = self._fresh_native_v1("manifest", manifest)
        records = tuple(self._fresh_native_v1("record", record) for record in records)
        record_ids = tuple(record.record_id for record in records)
        if len(set(record_ids)) != len(record_ids):
            raise ValueError("Interview batch contains duplicate record IDs.")
        if set(expected_record_versions) != set(record_ids):
            raise ValueError("Interview batch record fences are incomplete.")
        if any(record.profile_id != manifest.profile_id for record in records):
            raise ValueError("Interview batch crosses profile identities.")
        if any(
            record.parent_version_id != expected_record_versions[record.record_id]
            for record in records
        ):
            raise ConcurrentProfileUpdateError(
                "Interview record parent does not match its expected head."
            )

        with self._mutation(
            profile_id=manifest.profile_id,
            consumer_id="repository.commit_interview_batch",
        ) as connection:
            meta = connection.execute(
                "SELECT current_manifest_version FROM profile_meta WHERE singleton = 1"
            ).fetchone()
            if (
                meta is None
                or meta["current_manifest_version"] != expected_manifest_version
            ):
                raise ConcurrentProfileUpdateError(
                    "Profile manifest changed concurrently."
                )
            current_manifest_row = connection.execute(
                "SELECT * FROM encrypted_objects WHERE object_type = 'manifest' "
                "AND object_id = ? AND version_id = ?",
                (manifest.profile_id, expected_manifest_version),
            ).fetchone()
            if current_manifest_row is None:
                raise ProfileIntegrityError("Current manifest is unavailable.")
            current_manifest = ProfileManifest.model_validate_json(
                self._decrypt_row(
                    current_manifest_row,
                    consumer_id="repository.commit_interview_batch",
                    connection=connection,
                )
            )
            if (
                manifest.revision != current_manifest.revision + 1
                or manifest.purge_generation != current_manifest.purge_generation
                or manifest.created_at != current_manifest.created_at
                or manifest.current_version_id == expected_manifest_version
            ):
                raise ValueError("Next manifest is not a valid revision successor.")
            for record in records:
                current = connection.execute(
                    "SELECT version_id FROM object_heads "
                    "WHERE object_type = 'record' AND object_id = ?",
                    (record.record_id,),
                ).fetchone()
                expected = expected_record_versions[record.record_id]
                if (current is None and expected is not None) or (
                    current is not None and current["version_id"] != expected
                ):
                    raise ConcurrentProfileUpdateError(
                        "Interview record changed concurrently."
                    )

            for record in records:
                expected = expected_record_versions[record.record_id]
                self._insert_encrypted(
                    connection,
                    object_type="record",
                    object_id=record.record_id,
                    version_id=record.version_id,
                    scope_id=record.scope_id,
                    is_tombstone=record.state is RecordState.DELETED,
                    value=record,
                )
                self._set_head(
                    connection,
                    object_type="record",
                    object_id=record.record_id,
                    version_id=record.version_id,
                    expected_version_id=expected,
                )
                if record.state is RecordState.DELETED:
                    self._retire_record_content(
                        connection,
                        record.record_id,
                        keep_version_id=record.version_id,
                    )
                if record.controls.sync_mode is SyncMode.SYNCABLE:
                    self._insert_outbox(
                        connection,
                        object_type="record",
                        object_id=record.record_id,
                        version_id=record.version_id,
                        body={"version": 1, "record": record.model_dump(mode="json")},
                    )

            self._insert_encrypted(
                connection,
                object_type="manifest",
                object_id=manifest.profile_id,
                version_id=manifest.current_version_id,
                value=manifest,
            )
            self._set_head(
                connection,
                object_type="manifest",
                object_id=manifest.profile_id,
                version_id=manifest.current_version_id,
                expected_version_id=expected_manifest_version,
            )
            connection.execute(
                "UPDATE profile_meta SET current_manifest_version = ?, "
                "purge_generation = ? WHERE singleton = 1",
                (manifest.current_version_id, manifest.purge_generation),
            )
            self._insert_outbox(
                connection,
                object_type="manifest",
                object_id=manifest.profile_id,
                version_id=manifest.current_version_id,
                body={"version": 1, "manifest": manifest.model_dump(mode="json")},
            )

    @_admitted_operation
    def commit_device_only_split(
        self,
        tombstone: ProfileRecord,
        private_record: ProfileRecord,
        manifest: ProfileManifest,
        *,
        expected_record_version: str,
        expected_manifest_version: str,
    ) -> None:
        """Atomically tombstone a shared identity and create its private successor."""

        tombstone = self._fresh_native_v1("record", tombstone)
        private_record = self._fresh_native_v1("record", private_record)
        manifest = self._fresh_native_v1("manifest", manifest)
        if (
            tombstone.profile_id != manifest.profile_id
            or private_record.profile_id != manifest.profile_id
            or tombstone.record_id == private_record.record_id
            or tombstone.parent_version_id != expected_record_version
            or private_record.parent_version_id is not None
            or tombstone.state is not RecordState.DELETED
            or tombstone.controls.sync_mode is not SyncMode.SYNCABLE
            or private_record.state is not RecordState.ACTIVE
            or private_record.controls.sync_mode is not SyncMode.DEVICE_ONLY
        ):
            raise ValueError("Device-only split records are invalid.")
        with self._mutation(
            profile_id=manifest.profile_id,
            consumer_id="repository.commit_device_only_split",
        ) as connection:
            meta = connection.execute(
                "SELECT current_manifest_version FROM profile_meta WHERE singleton = 1"
            ).fetchone()
            if (
                meta is None
                or meta["current_manifest_version"] != expected_manifest_version
            ):
                raise ConcurrentProfileUpdateError(
                    "Profile manifest changed concurrently."
                )
            current_manifest_row = connection.execute(
                "SELECT * FROM encrypted_objects WHERE object_type = 'manifest' "
                "AND object_id = ? AND version_id = ?",
                (manifest.profile_id, expected_manifest_version),
            ).fetchone()
            if current_manifest_row is None:
                raise ProfileIntegrityError("Current manifest is unavailable.")
            current_manifest = ProfileManifest.model_validate_json(
                self._decrypt_row(
                    current_manifest_row,
                    consumer_id="repository.commit_device_only_split",
                    connection=connection,
                )
            )
            if (
                manifest.revision != current_manifest.revision + 1
                or manifest.purge_generation != current_manifest.purge_generation
                or manifest.created_at != current_manifest.created_at
            ):
                raise ValueError("Next manifest is not a valid revision successor.")

            for record, expected in (
                (tombstone, expected_record_version),
                (private_record, None),
            ):
                self._insert_encrypted(
                    connection,
                    object_type="record",
                    object_id=record.record_id,
                    version_id=record.version_id,
                    scope_id=record.scope_id,
                    is_tombstone=record.state is RecordState.DELETED,
                    value=record,
                )
                self._set_head(
                    connection,
                    object_type="record",
                    object_id=record.record_id,
                    version_id=record.version_id,
                    expected_version_id=expected,
                )

            self._retire_record_content(
                connection,
                tombstone.record_id,
                keep_version_id=tombstone.version_id,
            )

            self._insert_encrypted(
                connection,
                object_type="manifest",
                object_id=manifest.profile_id,
                version_id=manifest.current_version_id,
                value=manifest,
            )
            self._set_head(
                connection,
                object_type="manifest",
                object_id=manifest.profile_id,
                version_id=manifest.current_version_id,
                expected_version_id=expected_manifest_version,
            )
            connection.execute(
                "UPDATE profile_meta SET current_manifest_version = ?, "
                "purge_generation = ? WHERE singleton = 1",
                (manifest.current_version_id, manifest.purge_generation),
            )
            self._insert_outbox(
                connection,
                object_type="manifest",
                object_id=manifest.profile_id,
                version_id=manifest.current_version_id,
                body={"version": 1, "manifest": manifest.model_dump(mode="json")},
            )

            link_version = _uuid("record-link-version")
            self._insert_encrypted(
                connection,
                object_type="record_link",
                object_id=private_record.record_id,
                version_id=link_version,
                scope_id=private_record.scope_id,
                value={"version": 1, "source_record_id": tombstone.record_id},
            )
            connection.execute(
                "INSERT INTO local_record_links VALUES (?, ?)",
                (private_record.record_id, link_version),
            )
            self._insert_outbox(
                connection,
                object_type="record",
                object_id=tombstone.record_id,
                version_id=tombstone.version_id,
                body={"version": 1, "record": tombstone.model_dump(mode="json")},
            )

    @staticmethod
    def _retire_record_content(
        connection: sqlite3.Connection,
        record_id: str,
        *,
        keep_version_id: str,
    ) -> None:
        """Remove prior record versions and unsent outbox bodies on tombstone."""

        pending = connection.execute(
            "SELECT outbox_id, envelope_version FROM encrypted_outbox "
            "WHERE object_type = 'record' AND object_id = ? AND status = 'pending'",
            (record_id,),
        ).fetchall()
        connection.execute(
            "DELETE FROM encrypted_outbox WHERE object_type = 'record' "
            "AND object_id = ? AND status = 'pending'",
            (record_id,),
        )
        for row in pending:
            connection.execute(
                "DELETE FROM object_heads WHERE object_type = 'outbox' "
                "AND object_id = ? AND version_id = ?",
                (row["outbox_id"], row["envelope_version"]),
            )
            connection.execute(
                "DELETE FROM encrypted_objects WHERE object_type = 'outbox' "
                "AND object_id = ? AND version_id = ?",
                (row["outbox_id"], row["envelope_version"]),
            )
        connection.execute(
            "DELETE FROM encrypted_objects WHERE object_type = 'record' "
            "AND object_id = ? AND version_id != ?",
            (record_id, keep_version_id),
        )
        stale_undo = connection.execute(
            "SELECT undo_id FROM local_undo WHERE record_id = ?",
            (record_id,),
        ).fetchall()
        for row in stale_undo:
            PersonalContextRepository._delete_undo(connection, row["undo_id"])

    @staticmethod
    def _retire_pending_outbox_content(
        connection: sqlite3.Connection,
        *,
        object_type: str,
        object_id: str,
    ) -> None:
        """Remove superseded pending snapshots while preserving durable receipts."""

        pending = connection.execute(
            "SELECT outbox_id, envelope_version FROM encrypted_outbox "
            "WHERE object_type = ? AND object_id = ? AND status = 'pending'",
            (object_type, object_id),
        ).fetchall()
        for row in pending:
            PersonalContextRepository._shred_outbox_body(
                connection,
                row["outbox_id"],
                row["envelope_version"],
            )
            connection.execute(
                "DELETE FROM encrypted_outbox WHERE outbox_id = ?",
                (row["outbox_id"],),
            )

    def _get_canonical_head(
        self, kind: str, object_id: str, model: Any, *, consumer_id: str
    ) -> Any:
        """Read head, quarantine and body in one fresh guarded snapshot."""
        with self._read_connection(consumer_id=consumer_id) as connection:
            row = connection.execute(
                "SELECT encrypted_objects.* FROM object_heads "
                "JOIN encrypted_objects USING (object_type, object_id, version_id) "
                "WHERE object_type=? AND object_id=?",
                (kind, object_id),
            ).fetchone()
            if (
                row is None
                or connection.execute(
                    "SELECT 1 FROM quarantine WHERE object_type=? AND object_id=? "
                    "AND version_id IS ?",
                    (kind, object_id, row["version_id"]),
                ).fetchone()
                is not None
            ):
                return None
            try:
                return model.model_validate_json(
                    self._decrypt_row(
                        row, consumer_id=consumer_id, connection=connection
                    )
                )
            except (ProfileIntegrityError, ValidationError):
                corrupt_version = row["version_id"]
        # Release the reader before quarantine takes its write lock (including DELETE mode).
        self.quarantine_object(kind, object_id, corrupt_version, "integrity_failure")
        return None

    @_admitted_operation
    def get_record(self, record_id: str) -> ProfileRecord | None:
        """Return one current record, quarantining corrupt content."""
        return self._get_canonical_head(
            "record", record_id, ProfileRecord, consumer_id="repository.get_record"
        )

    @_admitted_operation
    def get_record_derivation(self, record_id: str) -> str | None:
        """Return the encrypted peer-local source identity for a private record."""

        with self._read_connection(
            consumer_id="repository.get_record_derivation"
        ) as connection:
            metadata = connection.execute(
                "SELECT encrypted_link_version FROM local_record_links "
                "WHERE record_id = ?",
                (record_id,),
            ).fetchone()
            if metadata is None:
                return None
            row = connection.execute(
                "SELECT * FROM encrypted_objects WHERE object_type = 'record_link' "
                "AND object_id = ? AND version_id = ?",
                (record_id, metadata["encrypted_link_version"]),
            ).fetchone()
        if row is None:
            raise ProfileIntegrityError("Encrypted record link is unavailable.")
        body = json.loads(
            self._decrypt_row(row, consumer_id="repository.get_record_derivation")
        )
        if (
            not isinstance(body, dict)
            or set(body) != {"version", "source_record_id"}
            or body["version"] != 1
            or not isinstance(body["source_record_id"], str)
            or not body["source_record_id"]
        ):
            raise ProfileIntegrityError("Encrypted record link is invalid.")
        return body["source_record_id"]

    def _list_canonical_heads(
        self, kind: str, model: type[BaseModel], *, consumer_id: str
    ) -> list[Any]:
        values = []
        corrupt = []
        with self._read_connection(consumer_id=consumer_id) as connection:
            for row in self._iter_head_rows(
                kind, consumer_id=consumer_id, connection=connection
            ):
                if (
                    connection.execute(
                        "SELECT 1 FROM quarantine WHERE object_type=? AND object_id=? AND version_id=?",
                        (kind, row["object_id"], row["version_id"]),
                    ).fetchone()
                    is not None
                ):
                    continue
                try:
                    values.append(
                        model.model_validate_json(
                            self._decrypt_row(
                                row, consumer_id=consumer_id, connection=connection
                            )
                        )
                    )
                except (ProfileIntegrityError, ValidationError):
                    corrupt.append((row["object_id"], row["version_id"]))
        # Release the read snapshot before a writer takes its lock (also works in DELETE journal mode).
        for object_id, version_id in corrupt:
            self.quarantine_object(kind, object_id, version_id, "integrity_failure")
        return values
    @_admitted_operation
    def list_records(self) -> list[ProfileRecord]:
        """Read supported current heads, then quarantine genuine corrupt V1 rows."""
        return self._list_canonical_heads(
            "record", ProfileRecord, consumer_id="repository.list_records"
        )

    def _insert_scope(
        self,
        connection: sqlite3.Connection,
        scope: ProfileScope,
        *,
        expected_version_id: str | None,
    ) -> None:
        self._insert_encrypted(
            connection,
            object_type="scope",
            object_id=scope.scope_id,
            version_id=scope.version_id,
            scope_id=scope.scope_id,
            value=scope,
        )
        self._set_head(
            connection,
            object_type="scope",
            object_id=scope.scope_id,
            version_id=scope.version_id,
            expected_version_id=expected_version_id,
        )

    @_admitted_operation
    def commit_scope(
        self, scope: ProfileScope, *, expected_version_id: str | None = None
    ) -> None:
        """Commit one encrypted canonical scope revision."""

        scope = self._fresh_native_v1("scope", scope)
        with self._mutation(
            profile_id=scope.profile_id, consumer_id="repository.commit_scope"
        ) as connection:
            self._insert_scope(
                connection,
                scope,
                expected_version_id=expected_version_id,
            )

    @_admitted_operation
    def commit_scope_with_binding(
        self, scope: ProfileScope, binding: Mapping[str, Any]
    ) -> None:
        """Atomically create a canonical scope and its encrypted local binding."""

        scope = self._fresh_native_v1("scope", scope)
        binding_version = _uuid("scope-binding-version")
        with self._mutation(
            profile_id=scope.profile_id,
            consumer_id="repository.commit_scope_with_binding",
        ) as connection:
            self._require_unique_workspace_binding(connection, binding)
            self._insert_scope(
                connection,
                scope,
                expected_version_id=None,
            )
            self._insert_encrypted(
                connection,
                object_type="scope_binding",
                object_id=scope.scope_id,
                version_id=binding_version,
                scope_id=scope.scope_id,
                value=binding,
            )
            self._set_head(
                connection,
                object_type="scope_binding",
                object_id=scope.scope_id,
                version_id=binding_version,
                expected_version_id=None,
            )
            connection.execute(
                "INSERT INTO local_scope_bindings VALUES (?, ?)",
                (scope.scope_id, binding_version),
            )
            self._insert_outbox(
                connection,
                object_type="scope",
                object_id=scope.scope_id,
                version_id=scope.version_id,
                body={"version": 1, "scope": scope.model_dump(mode="json")},
            )

    @_admitted_operation
    def get_scope(self, scope_id: str) -> ProfileScope | None:
        """Return one current scope through its guarded read snapshot."""
        return self._get_canonical_head(
            "scope", scope_id, ProfileScope, consumer_id="repository.get_scope"
        )

    @_admitted_operation
    def list_scopes(self) -> list[ProfileScope]:
        """Read supported current heads, then quarantine genuine corrupt V1 rows."""
        return self._list_canonical_heads(
            "scope", ProfileScope, consumer_id="repository.list_scopes"
        )

    @_admitted_operation
    def commit_proposal(
        self,
        proposal: ProfileProposal,
        *,
        unresolved_limit: int = MAX_UNRESOLVED_PROPOSALS,
        expire_before: datetime | None = None,
        authority_fence: AgentAuthorityFence | None = None,
        enqueue_outbox: bool = True,
    ) -> None:
        """Commit a new immutable proposal head."""

        proposal = self._fresh_native_v1("proposal", proposal)
        if proposal.state is not ProposalState.PENDING:
            raise ValueError("Only pending proposals may be committed.")
        version_id = _uuid("proposal-version")
        with self._mutation(
            profile_id=proposal.profile_id, consumer_id="repository.commit_proposal"
        ) as connection:
            self._require_authority_fence(connection, authority_fence)
            if expire_before is not None:
                self._expire_due_proposals_in_connection(connection, expire_before)
            pending = 0
            rows = connection.execute(
                "SELECT encrypted_objects.* FROM object_heads "
                "JOIN encrypted_objects USING (object_type, object_id, version_id) "
                "WHERE object_type = 'proposal'"
            ).fetchall()
            for row in rows:
                current = ProfileProposal.model_validate_json(
                    self._decrypt_row(
                        row,
                        consumer_id="repository.commit_proposal",
                        connection=connection,
                    )
                )
                pending += current.state is ProposalState.PENDING
            if pending >= unresolved_limit:
                raise ProposalLimitExceededError("unresolved_proposal_limit")
            self._insert_encrypted(
                connection,
                object_type="proposal",
                object_id=proposal.proposal_id,
                version_id=version_id,
                scope_id=proposal.scope_id,
                value=proposal,
            )
            self._set_head(
                connection,
                object_type="proposal",
                object_id=proposal.proposal_id,
                version_id=version_id,
                expected_version_id=None,
            )
            proposed_record = proposal.proposed_record
            syncable = (
                proposed_record is None
                or proposed_record.controls.sync_mode is not SyncMode.DEVICE_ONLY
            )
            if enqueue_outbox and syncable:
                self._insert_outbox(
                    connection,
                    object_type="proposal",
                    object_id=proposal.proposal_id,
                    version_id=version_id,
                    body={
                        "version": 1,
                        "proposal": proposal.model_dump(mode="json"),
                    },
                )

    @_admitted_operation
    def commit_synced_proposal(self, proposal: ProfileProposal) -> None:
        """Commit one exact inbound proposal revision without an outbound echo."""

        proposal = self._fresh_native_v1("proposal", proposal)
        with self._mutation(
            profile_id=proposal.profile_id,
            consumer_id="repository.commit_synced_proposal",
        ) as connection:
            row = connection.execute(
                "SELECT encrypted_objects.* FROM object_heads "
                "JOIN encrypted_objects USING (object_type, object_id, version_id) "
                "WHERE object_type = 'proposal' AND object_id = ?",
                (proposal.proposal_id,),
            ).fetchone()
            if row is None:
                version_id = _uuid("proposal-version")
                self._insert_encrypted(
                    connection,
                    object_type="proposal",
                    object_id=proposal.proposal_id,
                    version_id=version_id,
                    scope_id=proposal.scope_id,
                    value=proposal,
                )
                self._set_head(
                    connection,
                    object_type="proposal",
                    object_id=proposal.proposal_id,
                    version_id=version_id,
                    expected_version_id=None,
                )
                return

            current = ProfileProposal.model_validate_json(
                self._decrypt_row(
                    row,
                    consumer_id="repository.commit_synced_proposal",
                    connection=connection,
                )
            )
            if current == proposal:
                return
            if (
                current.state is ProposalState.PENDING
                and proposal.state is not ProposalState.PENDING
            ):
                resolved = self._resolve_proposal_in_connection(
                    connection,
                    row,
                    proposal.state,
                    version_id=_uuid("proposal-version"),
                    enqueue_outbox=False,
                )
                if resolved != proposal:
                    raise ConcurrentProfileUpdateError(
                        "Synced proposal receipt differs from the pending proposal."
                    )
                return
            raise ConcurrentProfileUpdateError("Proposal changed concurrently.")

    @_admitted_operation
    def expire_due_proposals(self, expire_before: datetime) -> int:
        """Transactionally replace every due pending proposal with a receipt."""

        with self._mutation(
            consumer_id="repository.expire_due_proposals"
        ) as connection:
            return self._expire_due_proposals_in_connection(connection, expire_before)

    def _expire_due_proposals_in_connection(
        self, connection: sqlite3.Connection, expire_before: datetime
    ) -> int:
        rows = connection.execute(
            "SELECT encrypted_objects.* FROM object_heads "
            "JOIN encrypted_objects USING (object_type, object_id, version_id) "
            "WHERE object_type = 'proposal'"
        ).fetchall()
        expired = 0
        for row in rows:
            proposal = ProfileProposal.model_validate_json(
                self._decrypt_row(
                    row,
                    consumer_id="repository._expire_due_proposals_in_connection",
                    connection=connection,
                )
            )
            if (
                proposal.state is ProposalState.PENDING
                and proposal.expires_at <= expire_before
            ):
                self._resolve_proposal_in_connection(
                    connection,
                    row,
                    ProposalState.EXPIRED,
                    version_id=_uuid("proposal-version"),
                )
                expired += 1
        return expired

    @_admitted_operation
    def get_proposal(self, proposal_id: str) -> ProfileProposal | None:
        """Return one authenticated current proposal head."""
        return self._get_canonical_head(
            "proposal",
            proposal_id,
            ProfileProposal,
            consumer_id="repository.get_proposal",
        )

    @_admitted_operation
    def list_proposals(self) -> list[ProfileProposal]:
        """Read supported current heads, then quarantine genuine corrupt V1 rows."""
        return self._list_canonical_heads(
            "proposal", ProfileProposal, consumer_id="repository.list_proposals"
        )

    @_admitted_operation
    def read_export_snapshot(
        self,
        *,
        include_proposals: bool = True,
    ) -> tuple[
        ProfileManifest,
        tuple[ProfileScope, ...],
        tuple[ProfileRecord, ...],
        tuple[ProfileProposal, ...],
    ]:
        """Read authenticated heads in one transaction, with proposals for full exports."""

        with self._connection() as connection:
            return self._read_export_snapshot(
                connection, include_proposals=include_proposals
            )

    def _read_export_snapshot(
        self, connection: sqlite3.Connection, *, include_proposals: bool
    ) -> tuple:
        try:
            connection.execute("BEGIN")
            self._require_legacy_on_connection(
                connection, consumer_id="repository.read_export_snapshot"
            )
            meta = connection.execute(
                "SELECT profile_id, current_manifest_version, destroyed "
                "FROM profile_meta WHERE singleton = 1"
            ).fetchone()
            if meta is None or meta["destroyed"]:
                raise ProfileDestroyedError(
                    "No active Personal Context profile exists."
                )
            manifest_row = connection.execute(
                "SELECT * FROM encrypted_objects WHERE object_type = 'manifest' "
                "AND object_id = ? AND version_id = ?",
                (meta["profile_id"], meta["current_manifest_version"]),
            ).fetchone()
            if manifest_row is None:
                raise ProfileIntegrityError("Current manifest is unavailable.")
            manifest = ProfileManifest.model_validate_json(
                self._decrypt_row(
                    manifest_row,
                    consumer_id="repository.read_export_snapshot",
                    connection=connection,
                )
            )

            def current_rows(object_type: str) -> list[sqlite3.Row]:
                return connection.execute(
                    "SELECT encrypted_objects.* FROM object_heads "
                    "JOIN encrypted_objects "
                    "USING (object_type, object_id, version_id) "
                    "WHERE object_type = ? ORDER BY object_id",
                    (object_type,),
                ).fetchall()

            scopes = tuple(
                ProfileScope.model_validate_json(
                    self._decrypt_row(
                        row,
                        consumer_id="repository.read_export_snapshot",
                        connection=connection,
                    )
                )
                for row in current_rows("scope")
            )
            records = tuple(
                ProfileRecord.model_validate_json(
                    self._decrypt_row(
                        row,
                        consumer_id="repository.read_export_snapshot",
                        connection=connection,
                    )
                )
                for row in current_rows("record")
            )
            proposals = tuple(
                ProfileProposal.model_validate_json(
                    self._decrypt_row(
                        row,
                        consumer_id="repository.read_export_snapshot",
                        connection=connection,
                    )
                )
                for row in (current_rows("proposal") if include_proposals else ())
            )
            connection.commit()
            return manifest, scopes, records, proposals
        except (ValidationError, sqlite3.Error) as exc:
            connection.rollback()
            raise ProfileIntegrityError(
                "Canonical export snapshot is invalid."
            ) from exc
        except BaseException:
            connection.rollback()
            raise
        finally:
            self._checkpoint_after_snapshot()

    @_admitted_operation
    def resolve_proposal(
        self, proposal_id: str, state: ProposalState
    ) -> ProfileProposal:
        """Replace a pending proposal head with a content-free resolution receipt."""

        if state is ProposalState.PENDING:
            raise ValueError("A proposal resolution must be terminal.")
        version_id = _uuid("proposal-version")
        with self._mutation(consumer_id="repository.resolve_proposal") as connection:
            row = connection.execute(
                """
                SELECT encrypted_objects.*
                FROM object_heads
                JOIN encrypted_objects USING (object_type, object_id, version_id)
                WHERE object_type = 'proposal' AND object_id = ?
                """,
                (proposal_id,),
            ).fetchone()
            if row is None:
                raise KeyError(proposal_id)
            resolved = self._resolve_proposal_in_connection(
                connection, row, state, version_id=version_id
            )
        return resolved

    def _resolve_proposal_in_connection(
        self,
        connection: sqlite3.Connection,
        row: sqlite3.Row,
        state: ProposalState,
        *,
        version_id: str,
        enqueue_outbox: bool = True,
    ) -> ProfileProposal:
        current = ProfileProposal.model_validate_json(
            self._decrypt_row(
                row,
                consumer_id="repository._resolve_proposal_in_connection",
                connection=connection,
            )
        )
        if current.state is not ProposalState.PENDING:
            raise ValueError("Only a pending proposal can be resolved.")
        resolved = ProfileProposal.model_validate(
            {
                **current.model_dump(mode="python"),
                "state": state,
                "proposed_record": None,
                "confidence": None,
            }
        )
        self._insert_encrypted(
            connection,
            object_type="proposal",
            object_id=current.proposal_id,
            version_id=version_id,
            scope_id=resolved.scope_id,
            value=resolved,
        )
        self._set_head(
            connection,
            object_type="proposal",
            object_id=current.proposal_id,
            version_id=version_id,
            expected_version_id=row["version_id"],
        )
        connection.execute(
            "DELETE FROM encrypted_objects WHERE object_type = 'proposal' "
            "AND object_id = ? AND version_id != ?",
            (current.proposal_id, version_id),
        )
        self._retire_pending_outbox_content(
            connection,
            object_type="proposal",
            object_id=current.proposal_id,
        )
        if enqueue_outbox:
            self._insert_outbox(
                connection,
                object_type="proposal",
                object_id=resolved.proposal_id,
                version_id=version_id,
                body={
                    "version": 1,
                    "proposal": resolved.model_dump(mode="json"),
                },
            )
        return resolved

    @_admitted_operation
    def accept_proposal_and_record(
        self,
        proposal_id: str,
        record: ProfileRecord,
        manifest: ProfileManifest,
        *,
        expected_record_version: str | None,
        expected_manifest_version: str,
        outbox_body: Mapping[str, Any] | None = None,
        expire_before: datetime | None = None,
        allow_user_review_rewrite: bool = False,
    ) -> ProfileProposal:
        """Atomically accept a proposal and commit its canonical record effects."""

        record = self._fresh_native_v1("record", record)
        manifest = self._fresh_native_v1("manifest", manifest)
        if record.profile_id != manifest.profile_id:
            raise ValueError("Record and manifest profile identities differ.")
        if record.parent_version_id != expected_record_version:
            raise ConcurrentProfileUpdateError(
                "Record parent does not match the expected head."
            )
        with self._mutation(
            profile_id=record.profile_id,
            consumer_id="repository.accept_proposal_and_record",
        ) as connection:
            if expire_before is not None:
                self._expire_due_proposals_in_connection(connection, expire_before)
            proposal_row = connection.execute(
                "SELECT encrypted_objects.* FROM object_heads "
                "JOIN encrypted_objects USING (object_type, object_id, version_id) "
                "WHERE object_type = 'proposal' AND object_id = ?",
                (proposal_id,),
            ).fetchone()
            if proposal_row is None:
                raise KeyError(proposal_id)
            proposal = ProfileProposal.model_validate_json(
                self._decrypt_row(
                    proposal_row,
                    consumer_id="repository.accept_proposal_and_record",
                    connection=connection,
                )
            )
            if proposal.state is ProposalState.EXPIRED:
                return proposal
            if proposal.state is not ProposalState.PENDING:
                raise ValueError("Only a pending proposal can be accepted.")
            self._require_no_record_collision_in_connection(
                connection,
                record,
                at=expire_before or datetime.now(UTC),
            )
            if proposal.operation.value in {"create", "update"}:
                assert proposal.proposed_record is not None
                proposed_with_approval = ProfileRecord.model_validate(
                    {
                        **proposal.proposed_record.model_dump(mode="python"),
                        "provenance": record.provenance,
                    }
                )
                provenance_invalid = (
                    record.provenance.source != proposal.provenance.source
                    or record.provenance.actor is not ActorType.USER
                    or record.provenance.reason_code != "user_approved_agent_proposal"
                    or record.provenance.source_references
                    != proposal.provenance.source_references
                    or record.provenance.source_hashes
                    != proposal.provenance.source_hashes
                    or record.provenance.derived_from_record_id
                    != proposal.provenance.derived_from_record_id
                )
                proposed_record = proposal.proposed_record
                assert record.payload is not None
                expected_semantic_key = SemanticKey(
                    namespace=record.payload.kind,
                    subject=getattr(record.payload, "subject", record.payload.kind),
                )
                expected_expires_at = (
                    record.updated_at + timedelta(days=30)
                    if record.kind.value == "working_context"
                    and not proposed_record.no_expiry
                    else proposed_record.expires_at
                )
                user_edit_invalid = allow_user_review_rewrite and (
                    record.profile_id != proposal.proposed_record.profile_id
                    or record.record_id != proposal.proposed_record.record_id
                    or record.scope_id != proposal.proposed_record.scope_id
                    or record.kind is not proposal.proposed_record.kind
                    or record.parent_version_id
                    != proposal.proposed_record.parent_version_id
                    or record.state is not proposal.proposed_record.state
                    or record.controls != proposal.proposed_record.controls
                    or record.created_at != proposal.proposed_record.created_at
                    or record.updated_at < proposal.proposed_record.updated_at
                    or record.expires_at != expected_expires_at
                    or record.no_expiry != proposal.proposed_record.no_expiry
                    or record.semantic_key != expected_semantic_key
                    or record.version_id == proposal.proposed_record.version_id
                )
                if (
                    provenance_invalid
                    or user_edit_invalid
                    or (
                        not allow_user_review_rewrite
                        and proposed_with_approval != record
                    )
                ):
                    raise ValueError("Accepted record differs from the proposal.")
            elif proposal.operation.value == "archive":
                if (
                    record.record_id != proposal.target_record_id
                    or record.parent_version_id != proposal.base_version_id
                    or record.state is not RecordState.ARCHIVED
                    or record.provenance.actor is not ActorType.USER
                ):
                    raise ValueError("Archive acceptance differs from the proposal.")
            else:
                if (
                    record.record_id == proposal.target_record_id
                    or record.provenance.derived_from_record_id
                    != proposal.target_record_id
                    or record.provenance.actor is not ActorType.USER
                ):
                    raise ValueError("Promotion acceptance differs from the proposal.")
                source_row = connection.execute(
                    "SELECT encrypted_objects.* FROM object_heads "
                    "JOIN encrypted_objects USING (object_type, object_id, version_id) "
                    "WHERE object_type = 'record' AND object_id = ?",
                    (proposal.target_record_id,),
                ).fetchone()
                if (
                    source_row is None
                    or source_row["version_id"] != proposal.base_version_id
                ):
                    raise ConcurrentProfileUpdateError(
                        "Promotion source changed concurrently."
                    )
                source = ProfileRecord.model_validate_json(
                    self._decrypt_row(
                        source_row,
                        consumer_id="repository.accept_proposal_and_record",
                        connection=connection,
                    )
                )
                if (
                    source.scope_id != proposal.scope_id
                    or record.kind is not source.kind
                    or record.payload != source.payload
                    or record.semantic_key != source.semantic_key
                    or record.state is not source.state
                    or record.controls != source.controls
                    or record.expires_at != source.expires_at
                    or record.no_expiry != source.no_expiry
                ):
                    raise ValueError("Promotion acceptance differs from the source.")

            meta = connection.execute(
                "SELECT current_manifest_version FROM profile_meta WHERE singleton = 1"
            ).fetchone()
            if (
                meta is None
                or meta["current_manifest_version"] != expected_manifest_version
            ):
                raise ConcurrentProfileUpdateError(
                    "Profile manifest changed concurrently."
                )
            current_manifest_row = connection.execute(
                "SELECT * FROM encrypted_objects WHERE object_type = 'manifest' "
                "AND object_id = ? AND version_id = ?",
                (manifest.profile_id, expected_manifest_version),
            ).fetchone()
            if current_manifest_row is None:
                raise ProfileIntegrityError("Current manifest is unavailable.")
            current_manifest = ProfileManifest.model_validate_json(
                self._decrypt_row(
                    current_manifest_row,
                    consumer_id="repository.accept_proposal_and_record",
                    connection=connection,
                )
            )
            if (
                manifest.revision != current_manifest.revision + 1
                or manifest.purge_generation != current_manifest.purge_generation
                or manifest.created_at != current_manifest.created_at
            ):
                raise ValueError("Next manifest is not a valid revision successor.")

            self._insert_encrypted(
                connection,
                object_type="record",
                object_id=record.record_id,
                version_id=record.version_id,
                scope_id=record.scope_id,
                value=record,
            )
            self._set_head(
                connection,
                object_type="record",
                object_id=record.record_id,
                version_id=record.version_id,
                expected_version_id=expected_record_version,
            )
            self._insert_encrypted(
                connection,
                object_type="manifest",
                object_id=manifest.profile_id,
                version_id=manifest.current_version_id,
                value=manifest,
            )
            self._set_head(
                connection,
                object_type="manifest",
                object_id=manifest.profile_id,
                version_id=manifest.current_version_id,
                expected_version_id=expected_manifest_version,
            )
            connection.execute(
                "UPDATE profile_meta SET current_manifest_version = ?, "
                "purge_generation = ? WHERE singleton = 1",
                (manifest.current_version_id, manifest.purge_generation),
            )
            self._insert_outbox(
                connection,
                object_type="manifest",
                object_id=manifest.profile_id,
                version_id=manifest.current_version_id,
                body={"version": 1, "manifest": manifest.model_dump(mode="json")},
            )
            if (
                outbox_body is not None
                and record.controls.sync_mode is SyncMode.SYNCABLE
            ):
                self._insert_outbox(
                    connection,
                    object_type="record",
                    object_id=record.record_id,
                    version_id=record.version_id,
                    body=outbox_body,
                )
            return self._resolve_proposal_in_connection(
                connection,
                proposal_row,
                ProposalState.ACCEPTED,
                version_id=_uuid("proposal-version"),
            )

    def _require_no_record_collision_in_connection(
        self,
        connection: sqlite3.Connection,
        record: ProfileRecord,
        *,
        at: datetime,
    ) -> None:
        """Reject active semantic-key collisions within the caller's transaction."""

        if (
            record.state is not RecordState.ACTIVE
            or record.semantic_key is None
            or (record.expires_at is not None and record.expires_at <= at)
        ):
            return
        rows = connection.execute(
            "SELECT encrypted_objects.* FROM object_heads "
            "JOIN encrypted_objects USING (object_type, object_id, version_id) "
            "WHERE object_type = 'record'"
        ).fetchall()
        for row in rows:
            existing = ProfileRecord.model_validate_json(
                self._decrypt_row(
                    row,
                    consumer_id="repository._require_no_record_collision_in_connection",
                    connection=connection,
                )
            )
            if existing.record_id == record.record_id:
                continue
            if (
                existing.scope_id == record.scope_id
                and existing.kind is record.kind
                and existing.semantic_key == record.semantic_key
                and existing.state is RecordState.ACTIVE
                and (existing.expires_at is None or existing.expires_at > at)
            ):
                raise RecordCollisionError(existing.record_id)

    @_admitted_operation
    def commit_runtime_policy(
        self,
        scope_id: str,
        body: Mapping[str, Any],
        *,
        expected_version_id: str | None = None,
    ) -> str:
        """Encrypt and compare-and-set one peer-local runtime policy."""

        return self._commit_local_body(
            table="local_runtime_policy",
            version_column="encrypted_policy_version",
            object_type="runtime_policy",
            scope_id=scope_id,
            body=body,
            expected_version_id=expected_version_id,
            consumer_id="repository.commit_runtime_policy",
        )

    @_admitted_operation
    def get_runtime_policy(self, scope_id: str) -> dict[str, Any] | None:
        return self._get_local_body(
            "local_runtime_policy",
            "encrypted_policy_version",
            "runtime_policy",
            scope_id,
            consumer_id="repository.get_runtime_policy",
        )

    @_admitted_operation
    def get_runtime_policy_version(self, scope_id: str) -> str | None:
        return self._get_local_version(
            "local_runtime_policy",
            "encrypted_policy_version",
            scope_id,
            consumer_id="repository.get_runtime_policy_version",
        )

    @_admitted_operation
    def commit_scope_binding(
        self,
        scope_id: str,
        body: Mapping[str, Any],
        *,
        expected_version_id: str | None = None,
        require_unique_local_workspace_id: bool = False,
    ) -> str:
        """Encrypt and compare-and-set one peer-local workspace binding."""

        return self._commit_local_body(
            table="local_scope_bindings",
            version_column="encrypted_binding_version",
            object_type="scope_binding",
            scope_id=scope_id,
            body=body,
            expected_version_id=expected_version_id,
            require_unique_local_workspace_id=require_unique_local_workspace_id,
            clear_explicit_unlinked=True,
            consumer_id="repository.commit_scope_binding",
        )

    @_admitted_operation
    def is_scope_explicitly_unlinked(self, scope_id: str) -> bool:
        """Return whether first-link review retained this workspace as local-only."""

        with self._read_connection(
            consumer_id="repository.is_scope_explicitly_unlinked"
        ) as connection:
            row = connection.execute(
                "SELECT 1 FROM local_unlinked_scopes WHERE scope_id = ?",
                (scope_id,),
            ).fetchone()
        return row is not None

    @_admitted_operation
    def get_scope_binding(self, scope_id: str) -> dict[str, Any] | None:
        return self._get_local_body(
            "local_scope_bindings",
            "encrypted_binding_version",
            "scope_binding",
            scope_id,
            consumer_id="repository.get_scope_binding",
        )

    @_admitted_operation
    def get_scope_binding_version(self, scope_id: str) -> str | None:
        return self._get_local_version(
            "local_scope_bindings",
            "encrypted_binding_version",
            scope_id,
            consumer_id="repository.get_scope_binding_version",
        )

    @_admitted_operation
    def list_scope_bindings(self) -> dict[str, dict[str, Any]]:
        with self._read_connection(
            consumer_id="repository.list_scope_bindings"
        ) as connection:
            rows = connection.execute(
                "SELECT scope_id FROM local_scope_bindings ORDER BY scope_id"
            ).fetchall()
        return {
            row["scope_id"]: body
            for row in rows
            if (body := self.get_scope_binding(row["scope_id"])) is not None
        }

    @_admitted_operation
    def get_validated_scope_binding(self, scope_id: str) -> dict[str, Any] | None:
        """Return one exact v1 workspace mapping or quarantine it as unlinked."""

        version = self.get_scope_binding_version(scope_id)
        if version is None:
            return None
        try:
            body = self.get_scope_binding(scope_id)
            if body is None:
                return None
            local_workspace_id, label = self._validated_workspace_binding(body)
        except (ProfileIntegrityError, TypeError, ValueError):
            self.quarantine_object(
                "scope_binding",
                scope_id,
                version,
                "invalid_workspace_binding",
            )
            return None
        return {
            "version": 1,
            "local_workspace_id": local_workspace_id,
            "label": label,
        }

    @_admitted_operation
    def list_validated_scope_bindings(self) -> dict[str, dict[str, Any]]:
        """Return only authenticated exact-v1 workspace mappings."""

        with self._read_connection(
            consumer_id="repository.list_validated_scope_bindings"
        ) as connection:
            scope_ids = [
                row["scope_id"]
                for row in connection.execute(
                    "SELECT scope_id FROM local_scope_bindings ORDER BY scope_id"
                )
            ]
        return {
            scope_id: body
            for scope_id in scope_ids
            if (body := self.get_validated_scope_binding(scope_id)) is not None
        }

    def _get_local_version(
        self, table: str, version_column: str, scope_id: str, *, consumer_id: str
    ) -> str | None:
        with self._read_connection(consumer_id=consumer_id) as connection:
            row = connection.execute(
                f"SELECT {version_column} FROM {table} WHERE scope_id = ?",
                (scope_id,),
            ).fetchone()
        return None if row is None else row[0]

    def _commit_local_body(
        self,
        *,
        table: str,
        version_column: str,
        object_type: str,
        scope_id: str,
        body: Mapping[str, Any],
        expected_version_id: str | None,
        require_unique_local_workspace_id: bool = False,
        clear_explicit_unlinked: bool = False,
        consumer_id: str,
    ) -> str:
        version_id = _uuid(f"{object_type}-version")
        with self._mutation(consumer_id=consumer_id) as connection:
            was_explicitly_unlinked = bool(
                clear_explicit_unlinked
                and connection.execute(
                    "SELECT 1 FROM local_unlinked_scopes WHERE scope_id = ?",
                    (scope_id,),
                ).fetchone()
            )
            if require_unique_local_workspace_id:
                self._require_unique_workspace_binding(
                    connection,
                    body,
                    excluding_scope_id=scope_id,
                )
            current = connection.execute(
                f"SELECT {version_column} FROM {table} WHERE scope_id = ?",
                (scope_id,),
            ).fetchone()
            current_version = None if current is None else current[0]
            if current_version != expected_version_id:
                raise ConcurrentProfileUpdateError(
                    "Local metadata head changed concurrently."
                )
            self._insert_encrypted(
                connection,
                object_type=object_type,
                object_id=scope_id,
                version_id=version_id,
                scope_id=scope_id,
                value=body,
            )
            self._set_head(
                connection,
                object_type=object_type,
                object_id=scope_id,
                version_id=version_id,
                expected_version_id=expected_version_id,
            )
            connection.execute(
                f"INSERT INTO {table}(scope_id, {version_column}) VALUES (?, ?) "
                f"ON CONFLICT(scope_id) DO UPDATE SET {version_column} = excluded.{version_column}",
                (scope_id, version_id),
            )
            if clear_explicit_unlinked:
                if was_explicitly_unlinked:
                    self._rebuild_newly_linked_scope_outbox(connection, scope_id)
                connection.execute(
                    "DELETE FROM local_unlinked_scopes WHERE scope_id = ?",
                    (scope_id,),
                )
        return version_id

    def _rebuild_newly_linked_scope_outbox(
        self,
        connection: sqlite3.Connection,
        scope_id: str,
    ) -> None:
        """Stage an unlinked workspace's retained canonical lineage in server order."""

        scope_row = connection.execute(
            "SELECT encrypted_objects.* FROM object_heads "
            "JOIN encrypted_objects USING (object_type, object_id, version_id) "
            "WHERE object_type = 'scope' AND object_id = ?",
            (scope_id,),
        ).fetchone()
        if scope_row is None:
            raise ProfileIntegrityError("Linked workspace scope is unavailable.")
        scope = ProfileScope.model_validate_json(
            self._decrypt_row(
                scope_row,
                consumer_id="repository._rebuild_newly_linked_scope_outbox",
                connection=connection,
            )
        )
        if scope.kind is not ScopeKind.WORKSPACE:
            raise ValueError("Only workspace scopes may have local mappings.")
        self._retire_pending_outbox_content(
            connection,
            object_type="scope",
            object_id=scope_id,
        )
        self._insert_outbox(
            connection,
            object_type="scope",
            object_id=scope.scope_id,
            version_id=scope.version_id,
            body={"version": 1, "scope": scope.model_dump(mode="json")},
        )

        record_heads = connection.execute(
            "SELECT encrypted_objects.* FROM object_heads "
            "JOIN encrypted_objects USING (object_type, object_id, version_id) "
            "WHERE object_type = 'record' AND encrypted_objects.scope_id = ? "
            "ORDER BY object_id",
            (scope_id,),
        ).fetchall()
        for head_row in record_heads:
            record_id = str(head_row["object_id"])
            current = ProfileRecord.model_validate_json(
                self._decrypt_row(
                    head_row,
                    consumer_id="repository._rebuild_newly_linked_scope_outbox",
                    connection=connection,
                )
            )
            self._retire_pending_outbox_content(
                connection,
                object_type="record",
                object_id=record_id,
            )
            if (
                current.controls.sync_mode is not SyncMode.SYNCABLE
                or current.state is RecordState.DELETED
            ):
                continue
            history_rows = connection.execute(
                "SELECT * FROM encrypted_objects WHERE object_type = 'record' "
                "AND object_id = ?",
                (record_id,),
            ).fetchall()
            history = {
                str(row["version_id"]): ProfileRecord.model_validate_json(
                    self._decrypt_row(
                        row,
                        consumer_id="repository._rebuild_newly_linked_scope_outbox",
                        connection=connection,
                    )
                )
                for row in history_rows
            }
            lineage: list[ProfileRecord] = []
            version_id_cursor: str | None = current.version_id
            seen: set[str] = set()
            while version_id_cursor is not None:
                if version_id_cursor in seen or version_id_cursor not in history:
                    raise ValueError("local_record_lineage_invalid")
                seen.add(version_id_cursor)
                item = history[version_id_cursor]
                if (
                    item.scope_id != scope_id
                    or item.controls.sync_mode is not SyncMode.SYNCABLE
                ):
                    raise ValueError("workspace_private_lineage_requires_review")
                lineage.append(item)
                version_id_cursor = item.parent_version_id
            for item in reversed(lineage):
                self._insert_outbox(
                    connection,
                    object_type="record",
                    object_id=item.record_id,
                    version_id=item.version_id,
                    body={"version": 1, "record": item.model_dump(mode="json")},
                )

        proposal_heads = connection.execute(
            "SELECT encrypted_objects.* FROM object_heads "
            "JOIN encrypted_objects USING (object_type, object_id, version_id) "
            "WHERE object_type = 'proposal' AND encrypted_objects.scope_id = ? "
            "ORDER BY object_id",
            (scope_id,),
        ).fetchall()
        for proposal_row in proposal_heads:
            proposal = ProfileProposal.model_validate_json(
                self._decrypt_row(
                    proposal_row,
                    consumer_id="repository._rebuild_newly_linked_scope_outbox",
                    connection=connection,
                )
            )
            self._retire_pending_outbox_content(
                connection,
                object_type="proposal",
                object_id=proposal.proposal_id,
            )
            if (
                proposal.proposed_record is not None
                and proposal.proposed_record.controls.sync_mode is not SyncMode.SYNCABLE
            ):
                continue
            self._insert_outbox(
                connection,
                object_type="proposal",
                object_id=proposal.proposal_id,
                version_id=str(proposal_row["version_id"]),
                body={"version": 1, "proposal": proposal.model_dump(mode="json")},
            )

    @staticmethod
    def _validated_workspace_binding(body: Any) -> tuple[str, str]:
        if (
            not isinstance(body, dict)
            or set(body) != {"version", "local_workspace_id", "label"}
            or type(body.get("version")) is not int
            or body["version"] != 1
            or not isinstance(body.get("local_workspace_id"), str)
            or not body["local_workspace_id"].strip()
            or len(body["local_workspace_id"]) > 16_384
            or not isinstance(body.get("label"), str)
            or len(body["label"]) > 16_384
        ):
            raise ProfileIntegrityError("Encrypted workspace binding is invalid.")
        return body["local_workspace_id"], body["label"]

    def _require_unique_workspace_binding(
        self,
        connection: sqlite3.Connection,
        candidate: Mapping[str, Any],
        *,
        excluding_scope_id: str | None = None,
    ) -> None:
        candidate_id, _ = self._validated_workspace_binding(dict(candidate))
        metadata = connection.execute(
            "SELECT scope_id, encrypted_binding_version "
            "FROM local_scope_bindings ORDER BY scope_id"
        ).fetchall()
        for item in metadata:
            if item["scope_id"] == excluding_scope_id:
                continue
            row = connection.execute(
                "SELECT * FROM encrypted_objects WHERE object_type = 'scope_binding' "
                "AND object_id = ? AND version_id = ?",
                (item["scope_id"], item["encrypted_binding_version"]),
            ).fetchone()
            if row is None:
                raise ProfileIntegrityError(
                    "Encrypted workspace binding is unavailable."
                )
            try:
                body = json.loads(
                    self._decrypt_row(
                        row,
                        consumer_id="repository._require_unique_workspace_binding",
                        connection=connection,
                    )
                )
            except (TypeError, ValueError) as exc:
                raise ProfileIntegrityError(
                    "Encrypted workspace binding is invalid."
                ) from exc
            existing_id, _ = self._validated_workspace_binding(body)
            if existing_id == candidate_id:
                raise ValueError("Local workspace is already mapped.")

    def _get_local_body(
        self,
        table: str,
        version_column: str,
        object_type: str,
        scope_id: str,
        *,
        consumer_id: str,
    ) -> dict[str, Any] | None:
        with self._read_connection(consumer_id=consumer_id) as connection:
            version = connection.execute(
                f"SELECT {version_column} FROM {table} WHERE scope_id = ?", (scope_id,)
            ).fetchone()
            if version is None:
                return None
            row = connection.execute(
                "SELECT * FROM encrypted_objects WHERE object_type = ? "
                "AND object_id = ? AND version_id = ?",
                (object_type, scope_id, version[0]),
            ).fetchone()
        if row is None:
            raise ProfileIntegrityError("Encrypted local metadata is unavailable.")
        return json.loads(self._decrypt_row(row, consumer_id=consumer_id))

    @staticmethod
    def _delete_undo(connection: sqlite3.Connection, undo_id: str) -> None:
        row = connection.execute(
            "SELECT encrypted_undo_version FROM local_undo WHERE undo_id = ?",
            (undo_id,),
        ).fetchone()
        if row is None:
            raise ConcurrentProfileUpdateError("Undo artifact is unavailable.")
        connection.execute("DELETE FROM local_undo WHERE undo_id = ?", (undo_id,))
        connection.execute(
            "DELETE FROM encrypted_objects WHERE object_type = 'undo' "
            "AND object_id = ? AND version_id = ?",
            (undo_id, row["encrypted_undo_version"]),
        )

    @_admitted_operation
    def list_undo_ids(self, *, now: str) -> list[str]:
        """Return unexpired encrypted Undo identifiers and purge expired rows."""

        with self._mutation(consumer_id="repository.list_undo_ids") as connection:
            expired = connection.execute(
                "SELECT undo_id FROM local_undo WHERE expires_at <= ?", (now,)
            ).fetchall()
            for row in expired:
                self._delete_undo(connection, row["undo_id"])
            rows = connection.execute(
                "SELECT undo_id FROM local_undo ORDER BY rowid DESC"
            ).fetchall()
        return [row["undo_id"] for row in rows]

    @_admitted_operation
    def get_undo(self, undo_id: str, *, now: str) -> dict[str, Any] | None:
        with self._mutation(consumer_id="repository.get_undo") as connection:
            metadata = connection.execute(
                "SELECT * FROM local_undo WHERE undo_id = ?", (undo_id,)
            ).fetchone()
            if metadata is None:
                return None
            if metadata["expires_at"] <= now:
                self._delete_undo(connection, undo_id)
                return None
            row = connection.execute(
                "SELECT * FROM encrypted_objects WHERE object_type = 'undo' "
                "AND object_id = ? AND version_id = ?",
                (undo_id, metadata["encrypted_undo_version"]),
            ).fetchone()
            if row is None:
                raise ProfileIntegrityError("Encrypted Undo artifact is unavailable.")
            return json.loads(
                self._decrypt_row(
                    row, consumer_id="repository.get_undo", connection=connection
                )
            )

    def _insert_outbox(
        self,
        connection: sqlite3.Connection,
        *,
        object_type: str,
        object_id: str,
        version_id: str,
        body: Mapping[str, Any],
    ) -> str:
        from .native_codec import NativeProfileDecodeError, native_v1_bytes
        from .native_compatibility import ProfileCompatibilityError

        if isinstance(body, Mapping):
            for kind in ("manifest", "scope", "record", "proposal"):
                if kind in body:
                    try:
                        native_v1_bytes(kind, body[kind])
                    except NativeProfileDecodeError:
                        raise ProfileCompatibilityError() from None
        outbox_id = _uuid("outbox")
        envelope_version = _uuid("outbox-envelope")
        self._insert_encrypted(
            connection,
            object_type="outbox",
            object_id=outbox_id,
            version_id=envelope_version,
            value=body,
        )
        self._set_head(
            connection,
            object_type="outbox",
            object_id=outbox_id,
            version_id=envelope_version,
            expected_version_id=None,
        )
        now = _now_text()
        row = connection.execute(
            "SELECT COALESCE(MAX(sequence), 0) + 1 AS next_sequence "
            "FROM encrypted_outbox"
        ).fetchone()
        sequence = int(row["next_sequence"])
        connection.execute(
            """
            INSERT INTO encrypted_outbox (
                outbox_id, sequence, object_type, object_id, version_id,
                envelope_version, status, created_at,
                destination_envelope_id, quarantine_reason, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, 'pending', ?, NULL, NULL, ?)
            """,
            (
                outbox_id,
                sequence,
                object_type,
                object_id,
                version_id,
                envelope_version,
                now,
                now,
            ),
        )
        return outbox_id

    @_admitted_operation
    def commit_outbox_body(
        self,
        *,
        object_type: str,
        object_id: str,
        version_id: str,
        body: Mapping[str, Any],
    ) -> str:
        """Commit an independently encrypted exact-wire outbox body."""

        with self._mutation(consumer_id="repository.commit_outbox_body") as connection:
            return self._insert_outbox(
                connection,
                object_type=object_type,
                object_id=object_id,
                version_id=version_id,
                body=body,
            )

    @_admitted_operation
    def get_outbox_body(self, outbox_id: str) -> dict[str, Any] | None:
        with self._read_connection(
            consumer_id="repository.get_outbox_body"
        ) as connection:
            outbox = connection.execute(
                "SELECT envelope_version FROM encrypted_outbox WHERE outbox_id = ?",
                (outbox_id,),
            ).fetchone()
            if outbox is None:
                return None
            row = connection.execute(
                "SELECT * FROM encrypted_objects WHERE object_type = 'outbox' "
                "AND object_id = ? AND version_id = ?",
                (outbox_id, outbox["envelope_version"]),
            ).fetchone()
        if row is None:
            return None
        return json.loads(
            self._decrypt_row(row, consumer_id="repository.get_outbox_body")
        )

    @_admitted_operation
    def list_pending_outbox(self, *, limit: int = 100) -> tuple[dict[str, Any], ...]:
        """Return bounded content-free metadata for pending encrypted entries."""

        if type(limit) is not int or not 1 <= limit <= 500:
            raise ValueError("Outbox limit must be between 1 and 500.")
        with self._read_connection(
            consumer_id="repository.list_pending_outbox"
        ) as connection:
            rows = connection.execute(
                "SELECT outbox_id, object_type, object_id, version_id, status, "
                "created_at FROM encrypted_outbox WHERE status = 'pending' "
                "ORDER BY sequence LIMIT ?",
                (limit,),
            ).fetchall()
        return tuple(dict(row) for row in rows)

    @_admitted_operation
    def list_dispatchable_outbox(
        self,
        *,
        limit: int = 100,
    ) -> tuple[dict[str, Any], ...]:
        """Return pending entries whose canonical scope is currently sync-eligible.

        Unlinked workspace bodies remain encrypted and pending. A later authenticated
        workspace binding makes those same entries eligible for the next dispatch.
        Invalid entries with no canonical routing row still reach validation so they
        can be quarantined rather than silently hidden.
        """

        if type(limit) is not int or not 1 <= limit <= 500:
            raise ValueError("Outbox limit must be between 1 and 500.")
        eligible_scope_ids = {
            scope.scope_id
            for scope in self.list_scopes()
            if scope.kind is ScopeKind.GLOBAL
        }
        eligible_scope_ids.update(self.list_validated_scope_bindings())
        ordered_scope_ids = tuple(sorted(eligible_scope_ids))
        scope_filter = "0"
        if ordered_scope_ids:
            placeholders = ",".join("?" for _ in ordered_scope_ids)
            scope_filter = f"canonical.scope_id IN ({placeholders})"
        with self._read_connection(
            consumer_id="repository.list_dispatchable_outbox"
        ) as connection:
            rows = connection.execute(
                "SELECT outbox.outbox_id, outbox.object_type, outbox.object_id, "
                "outbox.version_id, outbox.status, outbox.created_at "
                "FROM encrypted_outbox AS outbox "
                "LEFT JOIN encrypted_objects AS canonical ON "
                "canonical.object_type = outbox.object_type AND "
                "canonical.object_id = outbox.object_id AND "
                "canonical.version_id = outbox.version_id "
                "WHERE outbox.status = 'pending' AND ("
                "outbox.object_type IN ('manifest', 'purge') OR "
                "outbox.object_type NOT IN ('scope', 'record', 'proposal') OR "
                "canonical.object_id IS NULL OR "
                f"{scope_filter}) "
                "ORDER BY outbox.sequence LIMIT ?",
                (*ordered_scope_ids, limit),
            ).fetchall()
        return tuple(dict(row) for row in rows)

    @_admitted_operation
    def acknowledge_outbox(self, outbox_id: str, destination_envelope_id: str) -> None:
        """Record an idempotent destination receipt and shred the source body."""

        if not isinstance(destination_envelope_id, str) or not destination_envelope_id:
            raise ValueError("Destination envelope id is required.")
        with self._mutation(consumer_id="repository.acknowledge_outbox") as connection:
            row = connection.execute(
                "SELECT envelope_version, destination_envelope_id FROM encrypted_outbox "
                "WHERE outbox_id = ?",
                (outbox_id,),
            ).fetchone()
            if row is None:
                raise KeyError(outbox_id)
            existing = row["destination_envelope_id"]
            if existing is not None and existing != destination_envelope_id:
                raise ConcurrentProfileUpdateError(
                    "Outbox receipt changed concurrently."
                )
            self._shred_outbox_body(connection, outbox_id, row["envelope_version"])
            connection.execute(
                "UPDATE encrypted_outbox SET status = 'dispatched', "
                "destination_envelope_id = ?, quarantine_reason = NULL, updated_at = ? "
                "WHERE outbox_id = ?",
                (destination_envelope_id, _now_text(), outbox_id),
            )

    @_admitted_operation
    def quarantine_outbox(
        self,
        outbox_id: str,
        reason_code: str,
        *,
        preserve_body: bool = False,
    ) -> None:
        """Quarantine an entry, optionally retaining its authenticated source body."""

        if (
            not isinstance(reason_code, str)
            or not reason_code
            or len(reason_code) > 128
        ):
            raise ValueError("Outbox quarantine reason is invalid.")
        with self._mutation(consumer_id="repository.quarantine_outbox") as connection:
            row = connection.execute(
                "SELECT envelope_version FROM encrypted_outbox WHERE outbox_id = ?",
                (outbox_id,),
            ).fetchone()
            if row is None:
                raise KeyError(outbox_id)
            if not preserve_body:
                self._shred_outbox_body(connection, outbox_id, row["envelope_version"])
            connection.execute(
                "UPDATE encrypted_outbox SET status = 'quarantined', "
                "quarantine_reason = ?, updated_at = ? WHERE outbox_id = ?",
                (reason_code, _now_text(), outbox_id),
            )

    @_admitted_operation
    def get_outbox_receipt(self, outbox_id: str) -> str | None:
        with self._read_connection(
            consumer_id="repository.get_outbox_receipt"
        ) as connection:
            row = connection.execute(
                "SELECT destination_envelope_id FROM encrypted_outbox WHERE outbox_id = ?",
                (outbox_id,),
            ).fetchone()
        return None if row is None else row["destination_envelope_id"]

    @_admitted_operation
    def get_outbox_quarantine_reason(self, outbox_id: str) -> str | None:
        with self._read_connection(
            consumer_id="repository.get_outbox_quarantine_reason"
        ) as connection:
            row = connection.execute(
                "SELECT quarantine_reason FROM encrypted_outbox WHERE outbox_id = ?",
                (outbox_id,),
            ).fetchone()
        return None if row is None else row["quarantine_reason"]

    @staticmethod
    def _shred_outbox_body(
        connection: sqlite3.Connection,
        outbox_id: str,
        envelope_version: str,
    ) -> None:
        connection.execute(
            "DELETE FROM object_heads WHERE object_type = 'outbox' "
            "AND object_id = ? AND version_id = ?",
            (outbox_id, envelope_version),
        )
        connection.execute(
            "DELETE FROM encrypted_objects WHERE object_type = 'outbox' "
            "AND object_id = ? AND version_id = ?",
            (outbox_id, envelope_version),
        )

    @_admitted_operation
    def quarantine_object(
        self,
        object_type: str,
        object_id: str,
        version_id: str | None,
        reason_code: str,
    ) -> None:
        """Record a content-free quarantine receipt once per object version."""

        with self._mutation(consumer_id="repository.quarantine_object") as connection:
            exists = connection.execute(
                "SELECT 1 FROM quarantine WHERE object_type = ? AND object_id = ? "
                "AND version_id IS ?",
                (object_type, object_id, version_id),
            ).fetchone()
            if exists is None:
                connection.execute(
                    "INSERT INTO quarantine VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        _uuid("quarantine"),
                        object_type,
                        object_id,
                        version_id,
                        reason_code,
                        _now_text(),
                    ),
                )

    def _is_quarantined(
        self, object_type: str, object_id: str, version_id: str | None
    ) -> bool:
        with self._read_connection(
            consumer_id="repository._is_quarantined"
        ) as connection:
            return (
                connection.execute(
                    "SELECT 1 FROM quarantine WHERE object_type = ? AND object_id = ? "
                    "AND version_id IS ?",
                    (object_type, object_id, version_id),
                ).fetchone()
                is not None
            )

    @_admitted_operation
    def list_quarantine(self) -> list[QuarantineEntry]:
        """Return content-free quarantine metadata."""

        with self._read_connection(
            consumer_id="repository.list_quarantine"
        ) as connection:
            rows = connection.execute(
                "SELECT * FROM quarantine ORDER BY created_at, quarantine_id"
            ).fetchall()
        return [QuarantineEntry(**dict(row)) for row in rows]

    @_admitted_operation
    def destroy_profile_content(self) -> None:
        """Durably fence writes, purge content, then delete protected keys."""

        with self._connection() as connection:
            initial = self._bootstrap_state(connection, is_new=False)
        meta = initial[1]
        if meta is None:
            raise ProfileDestroyedError("No active Personal Context profile exists.")
        record = meta[5]
        if not meta[3]:
            keys = self._require_keys()
            account = self._checked_key_account(keys)
            record = self._removal_record(account, keys)
        with self._transaction() as connection:
            if self._bootstrap_state(connection, is_new=False) != initial:
                raise ProfileLockedError("Profile key account changed.")
            if not meta[3]:
                self._manifest_on_connection(
                    connection, consumer_id="repository.destroy_profile_content"
                )
                for table in _PROFILE_CONTENT_TABLES:
                    connection.execute(f"DELETE FROM {table}")
                connection.execute(
                    """
                    UPDATE profile_meta
                    SET purge_generation = purge_generation + 1, destroyed = 1,
                        key_account = ?
                    WHERE singleton = 1
                    """,
                    (record,),
                )
        self._lifecycle.assert_admissible(self._owner)
        try:
            self._delete_removed_account(record)
        finally:
            self._keys = None
