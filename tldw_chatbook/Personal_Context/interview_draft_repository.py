"""Encrypted, local-only persistence for expiring interview drafts."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import weakref
from collections.abc import Callable, Iterator, Mapping
from contextlib import closing, contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import RLock
from typing import Any

from cryptography.exceptions import InvalidTag
from tldw_profile_core.canonical import canonical_json_bytes

from tldw_chatbook.DB.private_sqlite import connect_private_sqlite

from .crypto import ALGORITHM, NONCE_BYTES, EncryptedEnvelope, EnvelopeCipher
from .key_protector import (
    KeyringProfileKeyProtector,
    ProfileKeyProtector,
    ProfileLockedError,
    _new_material,
    interview_key_protector_id,
)
from .lifecycle import PersonalContextLifecycle
from .purge_journal import PurgeJournalError, PurgeJournalVerifier
from .purge_models import (
    PURGE_JOURNAL_PHASES,
    PersonalContextOwner,
    PersonalContextPurgeCustodyTarget,
    PersonalContextPurgeJournal,
    interview_session_key_reference,
)

_MAX_RETENTION = timedelta(days=30)
_WRAP_NONCE_BYTES = 12
_MEMORY_REPOSITORIES: weakref.WeakSet[InterviewDraftRepository] = weakref.WeakSet()
_MEMORY_REPOSITORIES_LOCK = RLock()

_FENCE_TRIGGERS = {
    "interview_purge_drafts_insert": "CREATE TRIGGER interview_purge_drafts_insert BEFORE INSERT ON interview_drafts WHEN EXISTS (SELECT 1 FROM interview_draft_purge_fence) BEGIN SELECT RAISE(ABORT, 'personal_context_purge_fenced'); END",
    "interview_purge_drafts_update": "CREATE TRIGGER interview_purge_drafts_update BEFORE UPDATE ON interview_drafts WHEN EXISTS (SELECT 1 FROM interview_draft_purge_fence) BEGIN SELECT RAISE(ABORT, 'personal_context_purge_fenced'); END",
    "interview_purge_fence_insert": "CREATE TRIGGER interview_purge_fence_insert BEFORE INSERT ON interview_draft_purge_fence WHEN EXISTS (SELECT 1 FROM interview_draft_purge_fence) BEGIN SELECT RAISE(ABORT, 'personal_context_purge_fenced'); END",
    "interview_purge_fence_update": "CREATE TRIGGER interview_purge_fence_update BEFORE UPDATE ON interview_draft_purge_fence BEGIN SELECT RAISE(ABORT, 'personal_context_purge_fenced'); END",
    "interview_purge_fence_delete": "CREATE TRIGGER interview_purge_fence_delete BEFORE DELETE ON interview_draft_purge_fence BEGIN SELECT RAISE(ABORT, 'personal_context_purge_fenced'); END",
}
_CUSTODY_TRIGGERS = {
    "interview_custody_update": "CREATE TRIGGER interview_custody_update BEFORE UPDATE ON interview_drafts WHEN NEW.key_reference IS NOT OLD.key_reference OR NEW.key_protector_id IS NOT OLD.key_protector_id BEGIN SELECT RAISE(ABORT, 'interview_key_custody_immutable'); END",
    "interview_custody_insert": "CREATE TRIGGER interview_custody_insert BEFORE INSERT ON interview_drafts WHEN EXISTS (SELECT 1 FROM interview_drafts WHERE session_id = NEW.session_id) BEGIN SELECT RAISE(ABORT, 'interview_key_custody_immutable'); END",
}


class InterviewDraftExpiredError(RuntimeError):
    """Report an expired draft after its protector key is destroyed."""


class InterviewDraftConflictError(RuntimeError):
    """Report that another interview flow changed the draft first."""


@dataclass(frozen=True, slots=True)
class StoredInterviewDraft:
    session_id: str
    expires_at: datetime
    revision: int
    payload: Mapping[str, Any] = field(repr=False)


def _clock() -> datetime:
    return datetime.now(UTC)


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        raise ValueError("draft expiry must be timezone-aware")
    return value.astimezone(UTC)


def _session_id(value: str) -> str:
    if (
        not isinstance(value, str)
        or not value.strip()
        or len(value) > 128
        or "\x00" in value
    ):
        raise ValueError("session ID must be bounded nonblank text")
    return value


class InterviewDraftRepository:
    """Store draft ciphertext without any Sync or ordinary-backup surface."""

    def __init__(
        self,
        db_path: str | os.PathLike[str] | None,
        *,
        key_protector: ProfileKeyProtector | None = None,
        clock: Callable[[], datetime] = _clock,
        owner: PersonalContextOwner | None = None,
        generation: int | None = None,
        lifecycle: PersonalContextLifecycle | None = None,
        identity_provider: Callable[[], tuple[str, int]] | None = None,
    ) -> None:
        if (
            db_path is not None
            or any(
                value is not None
                for value in (owner, generation, lifecycle, identity_provider)
            )
        ) and (
            not isinstance(owner, PersonalContextOwner)
            or type(generation) is not int
            or generation < 0
            or not isinstance(lifecycle, PersonalContextLifecycle)
            or not callable(identity_provider)
        ):
            raise ValueError("interview_draft_owner_invalid")
        self._path = None if db_path is None else Path(db_path)
        if self._path is not None and self._path.absolute() != Path(
            owner.canonical_db_path
        ).with_name("tldw_chatbook_personal_context_interviews.db"):
            raise ValueError("interview_draft_owner_path_invalid")
        self._protector = key_protector
        self._clock = clock
        self._owner = owner
        self._generation = generation
        self._lifecycle = lifecycle
        self._identity_provider = identity_provider
        self._purge_verifier: PurgeJournalVerifier | None = None
        self._purge_recovery_only = False
        self._memory: dict[str, StoredInterviewDraft] = {}
        self._memory_lock = RLock()
        if self._path is not None:
            if key_protector is None:
                raise ValueError("protected drafts require a key protector")
            with (
                self._operation(owner=owner, generation=generation),
                closing(self._connect()) as connection,
            ):
                connection.execute("PRAGMA journal_mode = WAL")
                self._set_full_durability(connection)
                connection.execute("BEGIN IMMEDIATE")
                try:
                    self._ensure_schema(connection)
                    self._assert_draft_admissible(connection)
                    connection.commit()
                except BaseException:
                    connection.rollback()
                    raise
        elif owner is not None:
            with self._operation(owner=owner, generation=generation):
                pass
            with _MEMORY_REPOSITORIES_LOCK:
                _MEMORY_REPOSITORIES.add(self)

    @staticmethod
    def _ensure_schema(connection: sqlite3.Connection, *, migrate: bool = True) -> None:
        """Forward-migrate old drafts without guessing absent owner or custody."""

        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        if "interview_draft_schema" in tables:
            versions = tuple(
                tuple(row)
                for row in connection.execute(
                    "SELECT singleton, version FROM interview_draft_schema"
                )
            )
            if versions == ((1, 1),):
                InterviewDraftRepository._check_schema(connection, version=1)
                if (
                    not migrate
                    or connection.execute(
                        "SELECT 1 FROM interview_draft_purge_fence"
                    ).fetchone()
                ):
                    raise ProfileLockedError("interview_key_custody_unproven")
                connection.execute(
                    "ALTER TABLE interview_drafts ADD COLUMN key_reference TEXT"
                )
                connection.execute(
                    "ALTER TABLE interview_drafts ADD COLUMN key_protector_id TEXT"
                )
                connection.execute("DROP TABLE interview_draft_schema")
                connection.execute(
                    "CREATE TABLE interview_draft_schema "
                    "(singleton INTEGER PRIMARY KEY CHECK (singleton = 1), "
                    "version INTEGER NOT NULL CHECK (version = 2))"
                )
                connection.execute("INSERT INTO interview_draft_schema VALUES (1, 2)")
                for sql in _CUSTODY_TRIGGERS.values():
                    connection.execute(sql)
            InterviewDraftRepository._check_schema(connection)
            return
        if tables - {"interview_drafts"} or (tables and not migrate):
            raise ProfileLockedError("interview_draft_schema_invalid")
        connection.execute(
            """
                    CREATE TABLE IF NOT EXISTS interview_drafts (
                        session_id TEXT PRIMARY KEY,
                        expires_at TEXT NOT NULL,
                        algorithm TEXT NOT NULL,
                        nonce BLOB NOT NULL,
                        ciphertext BLOB NOT NULL,
                        wrapped_dek BLOB NOT NULL,
                        key_version INTEGER NOT NULL,
                        revision INTEGER NOT NULL DEFAULT 1,
                        cleanup_pending INTEGER NOT NULL DEFAULT 0
                            CHECK (cleanup_pending IN (0, 1)),
                        owner_db_path TEXT,
                        owner_profile_id TEXT,
                        owner_generation INTEGER,
                        key_reference TEXT,
                        key_protector_id TEXT
                    )
                    """
        )
        columns = {
            row[1] for row in connection.execute("PRAGMA table_info(interview_drafts)")
        }
        for name, definition in (
            ("revision", "INTEGER NOT NULL DEFAULT 1"),
            ("cleanup_pending", "INTEGER NOT NULL DEFAULT 0"),
            ("owner_db_path", "TEXT"),
            ("owner_profile_id", "TEXT"),
            ("owner_generation", "INTEGER"),
            ("key_reference", "TEXT"),
            ("key_protector_id", "TEXT"),
        ):
            if name not in columns:
                connection.execute(
                    f"ALTER TABLE interview_drafts ADD COLUMN {name} {definition}"
                )  # nosec B608
        connection.execute(
            "CREATE TABLE IF NOT EXISTS interview_draft_schema "
            "(singleton INTEGER PRIMARY KEY CHECK (singleton = 1), "
            "version INTEGER NOT NULL CHECK (version = 2))"
        )
        connection.execute("INSERT OR IGNORE INTO interview_draft_schema VALUES (1, 2)")
        if (
            connection.execute(
                "SELECT version FROM interview_draft_schema WHERE singleton = 1"
            ).fetchone()[0]
            != 2
        ):
            raise ProfileLockedError("interview_draft_schema_invalid")
        connection.execute(
            "CREATE TABLE IF NOT EXISTS interview_draft_purge_fence "
            "(singleton INTEGER PRIMARY KEY CHECK (singleton = 1), "
            "owner_db_path TEXT NOT NULL, owner_profile_id TEXT NOT NULL, "
            "source_generation INTEGER NOT NULL, target_generation INTEGER NOT NULL, "
            "journal_identity TEXT NOT NULL)"
        )
        for sql in (*_FENCE_TRIGGERS.values(), *_CUSTODY_TRIGGERS.values()):
            connection.execute(sql)
        InterviewDraftRepository._check_schema(connection)

    @staticmethod
    def _check_schema(connection: sqlite3.Connection, *, version: int = 2) -> None:
        versions = tuple(
            tuple(row)
            for row in connection.execute(
                "SELECT singleton, version FROM interview_draft_schema"
            )
        )
        triggers = dict(
            connection.execute(
                "SELECT name, sql FROM sqlite_master WHERE type = 'trigger'"
            )
        )
        columns = {
            row[1] for row in connection.execute("PRAGMA table_info(interview_drafts)")
        }
        if (
            versions != ((1, version),)
            or (version == 2 and not {"key_reference", "key_protector_id"} <= columns)
            or not {
                "session_id",
                "expires_at",
                "algorithm",
                "nonce",
                "ciphertext",
                "wrapped_dek",
                "key_version",
                "revision",
                "cleanup_pending",
                "owner_db_path",
                "owner_profile_id",
                "owner_generation",
            }
            <= columns
            or any(triggers.get(name) != sql for name, sql in _FENCE_TRIGGERS.items())
            or (
                version == 2
                and any(
                    triggers.get(name) != sql for name, sql in _CUSTODY_TRIGGERS.items()
                )
            )
        ):
            raise ProfileLockedError("interview_draft_schema_invalid")

    @classmethod
    def memory_only(
        cls,
        *,
        clock: Callable[[], datetime] = _clock,
        owner: PersonalContextOwner | None = None,
        generation: int | None = None,
        lifecycle: PersonalContextLifecycle | None = None,
        identity_provider: Callable[[], tuple[str, int]] | None = None,
    ) -> InterviewDraftRepository:
        return cls(
            None,
            clock=clock,
            owner=owner,
            generation=generation,
            lifecycle=lifecycle,
            identity_provider=identity_provider,
        )

    @property
    def is_memory_only(self) -> bool:
        return self._path is None

    def _connect(self, *, must_exist: bool = False) -> sqlite3.Connection:
        assert self._path is not None
        connection = connect_private_sqlite(
            "personal_context.interview_drafts",
            self._path,
            isolation_level=None,
            must_exist=must_exist,
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA secure_delete = ON")
        return connection

    @contextmanager
    def _operation(
        self,
        *,
        owner: PersonalContextOwner | None = None,
        generation: int | None = None,
    ) -> Iterator[None]:
        if self._purge_recovery_only:
            raise PurgeJournalError()
        if self._owner is None:
            if owner is not None or generation is not None:
                raise ProfileLockedError("interview_draft_owner_invalid")
            yield
            return
        owner = self._owner if owner is None else owner
        generation = self._generation if generation is None else generation
        if (
            owner != self._owner
            or type(generation) is not int
            or generation != self._generation
        ):
            raise ProfileLockedError("interview_draft_owner_stale")
        if self._lifecycle is None or self._identity_provider is None:
            raise ProfileLockedError("interview_draft_owner_invalid")
        with self._lifecycle.mutation(owner):
            self._lifecycle.assert_admissible(owner, generation=generation)
            if self._identity_provider() != (owner.profile_id, generation):
                raise ProfileLockedError("interview_draft_owner_stale")
            yield

    @staticmethod
    def _assert_draft_admissible(connection: sqlite3.Connection) -> None:
        InterviewDraftRepository._check_schema(connection)
        if connection.execute(
            "SELECT 1 FROM interview_draft_purge_fence WHERE singleton = 1"
        ).fetchone():
            raise ProfileLockedError("personal_context_purge_fenced")

    @staticmethod
    def _set_full_durability(connection: sqlite3.Connection) -> None:
        if connection.in_transaction:
            raise PurgeJournalError()
        connection.execute("PRAGMA synchronous = FULL")
        if connection.execute("PRAGMA synchronous").fetchone()[0] != 2:
            raise PurgeJournalError()

    @classmethod
    def for_server_purge(
        cls,
        db_path: str | os.PathLike[str],
        *,
        key_protector: ProfileKeyProtector,
        owner: PersonalContextOwner,
        lifecycle: PersonalContextLifecycle,
        journal_verifier: PurgeJournalVerifier,
    ) -> InterviewDraftRepository:
        if (
            not isinstance(owner, PersonalContextOwner)
            or not isinstance(lifecycle, PersonalContextLifecycle)
            or not isinstance(journal_verifier, PurgeJournalVerifier)
            or journal_verifier._lifecycle is not lifecycle
            or key_protector is None
            or Path(db_path).expanduser().resolve()
            != Path(owner.canonical_db_path).with_name(
                "tldw_chatbook_personal_context_interviews.db"
            )
        ):
            raise PurgeJournalError()
        repository = cls.__new__(cls)
        repository._path = Path(owner.canonical_db_path).with_name(
            "tldw_chatbook_personal_context_interviews.db"
        )
        repository._protector = key_protector
        repository._clock = _clock
        repository._owner = owner
        repository._generation = None
        repository._lifecycle = lifecycle
        repository._identity_provider = None
        repository._purge_verifier = journal_verifier
        repository._purge_recovery_only = True
        repository._memory = {}
        repository._memory_lock = RLock()
        return repository

    @staticmethod
    def _purge_identity(
        journal: PersonalContextPurgeJournal,
    ) -> tuple[str, str, int, int, str]:
        receipt = journal.receipt
        return (
            receipt.binding.owner.canonical_db_path,
            receipt.binding.profile_id,
            receipt.binding.linked_generation,
            receipt.purge_generation,
            hashlib.sha256(canonical_json_bytes(asdict(receipt))).hexdigest(),
        )

    @contextmanager
    def _purge_transaction(
        self, journal: PersonalContextPurgeJournal
    ) -> Iterator[sqlite3.Connection | None]:
        if (
            not self._purge_recovery_only
            or not isinstance(journal, PersonalContextPurgeJournal)
            or journal.receipt.binding.owner != self._owner
            or self._lifecycle is None
            or self._purge_verifier is None
        ):
            raise PurgeJournalError()
        with self._lifecycle.mutation(self._owner):
            # Logical native settings do not pin the original concrete store.
            if isinstance(self._protector, KeyringProfileKeyProtector):
                raise ProfileLockedError("interview_key_custody_unproven")
            if (
                self._purge_verifier.require_committed(
                    journal.receipt, allowed_phases=PURGE_JOURNAL_PHASES
                )
                != journal
            ):
                raise PurgeJournalError()
            for target in journal.custody_targets:
                if target.owner_kind == "interview":
                    self._require_custody(
                        target.key_reference,
                        target.key_protector_id,
                        session_id=target.session_id,
                        purge=True,
                    )
            try:
                self._path.lstat()
            except FileNotFoundError:
                if any(t.owner_kind == "interview" for t in journal.custody_targets):
                    raise PurgeJournalError() from None
                for suffix in ("-wal", "-shm", "-journal"):
                    try:
                        self._path.with_name(self._path.name + suffix).lstat()
                    except FileNotFoundError:
                        continue
                    raise PurgeJournalError() from None
                yield None
                return
            with closing(self._connect(must_exist=True)) as connection:
                self._set_full_durability(connection)
                connection.execute("BEGIN IMMEDIATE")
                try:
                    self._check_schema(connection)
                    rows = connection.execute(
                        "SELECT * FROM interview_drafts"
                    ).fetchall()
                    targets = {
                        target.session_id: target
                        for target in journal.custody_targets
                        if target.owner_kind == "interview"
                    }
                    for row in rows:
                        if any(
                            row[name] is None
                            for name in (
                                "owner_db_path",
                                "owner_profile_id",
                                "owner_generation",
                                "key_reference",
                                "key_protector_id",
                            )
                        ):
                            raise PurgeJournalError()
                        if row["session_id"] in targets and (
                            row["owner_db_path"],
                            row["owner_profile_id"],
                            row["owner_generation"],
                        ) != (
                            self._owner.canonical_db_path,
                            self._owner.profile_id,
                            journal.receipt.binding.linked_generation,
                        ):
                            raise PurgeJournalError()
                        if (row["owner_db_path"], row["owner_profile_id"]) == (
                            self._owner.canonical_db_path,
                            self._owner.profile_id,
                        ):
                            target = targets.get(row["session_id"])
                            if (
                                target is None
                                or row["owner_generation"]
                                != journal.receipt.binding.linked_generation
                                or (row["key_reference"], row["key_protector_id"])
                                != (target.key_reference, target.key_protector_id)
                            ):
                                raise PurgeJournalError()
                    fence = connection.execute(
                        "SELECT owner_db_path, owner_profile_id, source_generation, "
                        "target_generation, journal_identity FROM interview_draft_purge_fence "
                        "WHERE singleton = 1"
                    ).fetchone()
                    if fence is not None and tuple(fence) != self._purge_identity(
                        journal
                    ):
                        raise PurgeJournalError()
                    yield connection
                    connection.commit()
                except BaseException:
                    connection.rollback()
                    raise

    def preflight_server_purge(self, *, journal: PersonalContextPurgeJournal) -> None:
        """Check the selected existing store without content-key loads or repair."""
        with self._purge_transaction(journal):
            pass

    def purge_custody_targets(
        self, *, owner: PersonalContextOwner, generation: int | None = None
    ) -> tuple[PersonalContextPurgeCustodyTarget, ...]:
        generation = self._generation if generation is None else generation
        if (
            owner != self._owner
            or type(generation) is not int
            or generation < 0
            or self._lifecycle is None
        ):
            raise PurgeJournalError()
        if self._path is None:
            return ()
        with self._lifecycle.mutation(owner):
            if isinstance(self._protector, KeyringProfileKeyProtector):
                raise ProfileLockedError("interview_key_custody_unproven")
            try:
                self._path.lstat()
            except FileNotFoundError:
                for suffix in ("-wal", "-shm", "-journal"):
                    try:
                        self._path.with_name(self._path.name + suffix).lstat()
                    except FileNotFoundError:
                        continue
                    raise PurgeJournalError()
                return ()
            with closing(self._connect(must_exist=True)) as connection:
                self._check_schema(connection)
                rows = connection.execute(
                    "SELECT * FROM interview_drafts ORDER BY session_id"
                ).fetchall()
            if any(
                any(
                    row[name] is None
                    for name in (
                        "owner_db_path",
                        "owner_profile_id",
                        "owner_generation",
                    )
                )
                for row in rows
            ):
                raise PurgeJournalError()
            try:
                for row in rows:
                    self._require_custody(
                        row["key_reference"],
                        row["key_protector_id"],
                        session_id=row["session_id"],
                        purge=True,
                    )
                    self._authenticate_row(row)
            except (ValueError, TypeError, ProfileLockedError):
                raise PurgeJournalError() from None
            if any(
                row["owner_db_path"] == owner.canonical_db_path
                and row["owner_profile_id"] == owner.profile_id
                and row["owner_generation"] != generation
                for row in rows
            ):
                raise PurgeJournalError()
            return tuple(
                PersonalContextPurgeCustodyTarget(
                    owner_kind="interview",
                    owner=owner,
                    session_id=row["session_id"],
                    key_reference=row["key_reference"],
                    key_protector_id=row["key_protector_id"],
                )
                for row in rows
                if row["owner_db_path"] == owner.canonical_db_path
                and row["owner_profile_id"] == owner.profile_id
                and row["owner_generation"] == generation
            )

    def fence_server_purge(self, *, journal: PersonalContextPurgeJournal) -> None:
        with self._purge_transaction(journal) as connection:
            if connection is None:
                return
            expected = self._purge_identity(journal)
            row = connection.execute(
                "SELECT owner_db_path, owner_profile_id, source_generation, "
                "target_generation, journal_identity FROM interview_draft_purge_fence "
                "WHERE singleton = 1"
            ).fetchone()
            if row is None:
                connection.execute(
                    "INSERT INTO interview_draft_purge_fence VALUES (1, ?, ?, ?, ?, ?)",
                    expected,
                )
            elif tuple(row) != expected:
                raise PurgeJournalError()

    def destroy_server_purge_drafts(
        self, *, journal: PersonalContextPurgeJournal
    ) -> None:
        if self._lifecycle is None or self._protector is None:
            raise PurgeJournalError()
        with self._lifecycle.mutation(self._owner):
            self._destroy_server_purge_drafts(journal=journal)

    def _destroy_server_purge_drafts(
        self, *, journal: PersonalContextPurgeJournal
    ) -> None:
        expected = self._purge_identity(journal)
        inventoried = {
            target.session_id
            for target in journal.custody_targets
            if target.owner_kind == "interview" and target.owner == self._owner
        }
        with self._purge_transaction(journal) as connection:
            if connection is not None:
                fence = connection.execute(
                    "SELECT owner_db_path, owner_profile_id, source_generation, "
                    "target_generation, journal_identity FROM interview_draft_purge_fence "
                    "WHERE singleton = 1"
                ).fetchone()
                if fence is None or tuple(fence) != expected:
                    raise PurgeJournalError()
        for session_id in sorted(inventoried):
            target = next(
                target
                for target in journal.custody_targets
                if target.owner_kind == "interview" and target.session_id == session_id
            )
            self._require_custody(
                target.key_reference,
                target.key_protector_id,
                session_id=session_id,
                purge=True,
            )
            self._protector.delete(target.key_reference)
            with self._purge_transaction(journal) as connection:
                if connection is None:
                    raise PurgeJournalError()
                connection.execute(
                    "DELETE FROM interview_drafts WHERE session_id = ? AND "
                    "owner_db_path = ? AND owner_profile_id = ? AND owner_generation = ?",
                    (session_id, *expected[:3]),
                )
        with _MEMORY_REPOSITORIES_LOCK:
            for repository in tuple(_MEMORY_REPOSITORIES):
                if repository._owner == self._owner:
                    with repository._memory_lock:
                        repository._memory.clear()

    def _key_ref(self, session_id: str) -> str:
        session_id = _session_id(session_id)
        if self._path is not None and self._owner is not None:
            return interview_session_key_reference(self._owner, session_id)
        location = "memory" if self._path is None else str(self._path.absolute())
        digest = hashlib.sha256(
            os.fsencode(location) + b"\x00" + session_id.encode("utf-8")
        ).hexdigest()
        return f"personal-context-interview:{digest}"

    def _custody_id(self) -> str:
        if self._protector is None or self._owner is None:
            raise ProfileLockedError("interview_key_custody_unproven")
        return interview_key_protector_id(
            self._protector, canonical_db_path=Path(self._owner.canonical_db_path)
        )

    def _require_custody(
        self,
        reference: str | None,
        protector_id: str | None,
        *,
        session_id: str,
        purge: bool = False,
    ) -> None:
        if (
            reference != self._key_ref(session_id)
            or protector_id is None
            or protector_id != self._custody_id()
            or (purge and protector_id.startswith("profile-key-keyring-v1:"))
        ):
            raise ProfileLockedError("interview_key_custody_unproven")

    def _aad(
        self,
        session_id: str,
        expires_at: str,
        revision: int,
        *,
        owner: PersonalContextOwner,
        generation: int,
        key_protector_id: str | None = None,
    ) -> bytes:
        identity = {
            "format": "tldw-chatbook:interview-draft:v3"
            if key_protector_id is None
            else "tldw-chatbook:interview-draft:v4",
            "session_id": session_id,
            "expires_at": expires_at,
            "revision": revision,
            "owner": asdict(owner),
            "generation": generation,
            "key_reference": self._key_ref(session_id),
        }
        if key_protector_id is not None:
            identity["key_protector_id"] = key_protector_id
        return canonical_json_bytes(identity)

    def save(
        self,
        session_id: str,
        payload: Mapping[str, Any],
        *,
        expires_at: datetime,
        expected_revision: int | None = None,
        owner: PersonalContextOwner | None = None,
        generation: int | None = None,
    ) -> StoredInterviewDraft:
        with self._operation(owner=owner, generation=generation):
            return self._save_unlocked(
                session_id,
                payload,
                expires_at=expires_at,
                expected_revision=expected_revision,
            )

    def _save_unlocked(
        self,
        session_id: str,
        payload: Mapping[str, Any],
        *,
        expires_at: datetime,
        expected_revision: int | None,
    ) -> StoredInterviewDraft:
        session_id = _session_id(session_id)
        now = _utc(self._clock())
        expires_at = _utc(expires_at)
        if expires_at <= now:
            raise ValueError("draft expiry must be an aware future timestamp")
        if expires_at - now > _MAX_RETENTION:
            raise ValueError("interview drafts may be retained for at most 30 days")
        try:
            safe_payload = json.loads(
                json.dumps(
                    dict(payload),
                    ensure_ascii=True,
                    sort_keys=True,
                    separators=(",", ":"),
                )
            )
        except (TypeError, ValueError):
            raise ValueError("interview draft payload must be a JSON object") from None
        if not isinstance(safe_payload, dict):
            raise ValueError("interview draft payload must be a JSON object")
        expires_text = expires_at.isoformat()
        if self._path is None:
            with self._memory_lock:
                current = self._memory.get(session_id)
                if current is None:
                    if expected_revision is not None:
                        raise InterviewDraftConflictError(
                            "Interview draft changed concurrently."
                        )
                    revision = 1
                else:
                    if expected_revision != current.revision:
                        raise InterviewDraftConflictError(
                            "Interview draft changed concurrently."
                        )
                    revision = current.revision + 1
                stored_payload = deepcopy(safe_payload)
                self._memory[session_id] = StoredInterviewDraft(
                    session_id, expires_at, revision, stored_payload
                )
                return StoredInterviewDraft(
                    session_id, expires_at, revision, deepcopy(stored_payload)
                )

        assert self._protector is not None
        if self._owner is None:
            raise ProfileLockedError("interview_draft_owner_invalid")
        with closing(self._connect()) as connection:
            self._assert_draft_admissible(connection)
            row = connection.execute(
                "SELECT * FROM interview_drafts WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if row is None:
                if expected_revision is not None:
                    raise InterviewDraftConflictError(
                        "Interview draft changed concurrently."
                    )
                revision = 1
            else:
                if row["cleanup_pending"] != 0:
                    raise InterviewDraftConflictError(
                        "Interview draft cleanup is already pending."
                    )
                if expected_revision != row["revision"]:
                    raise InterviewDraftConflictError(
                        "Interview draft changed concurrently."
                    )
                if (
                    row["owner_db_path"],
                    row["owner_profile_id"],
                    row["owner_generation"],
                ) != (
                    self._owner.canonical_db_path,
                    self._owner.profile_id,
                    self._generation,
                ):
                    raise ProfileLockedError("interview_draft_owner_stale")
                try:
                    self._authenticate_row(row)
                except (TypeError, ValueError):
                    raise ProfileLockedError("interview_draft_owner_invalid") from None
                revision = row["revision"] + 1
            plaintext = json.dumps(
                {
                    "version": 1,
                    "expires_at": expires_text,
                    "revision": revision,
                    "payload": safe_payload,
                },
                ensure_ascii=True,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
            keys = (
                _new_material()
                if row is None
                else self._protector.load(self._key_ref(session_id))
            )
            protector_id = (
                self._custody_id() if row is None else row["key_protector_id"]
            )
            envelope = EnvelopeCipher(
                keys.encryption_key, key_version=keys.key_version
            ).encrypt(
                plaintext,
                self._aad(
                    session_id,
                    expires_text,
                    revision,
                    owner=self._owner,
                    generation=self._generation,
                    key_protector_id=protector_id,
                ),
            )
            values = (
                expires_text,
                envelope.algorithm,
                envelope.nonce,
                envelope.ciphertext,
                envelope.wrap_nonce + envelope.wrapped_dek,
                envelope.key_version,
                revision,
            )
            if protector_id is not None:
                self._require_custody(
                    self._key_ref(session_id), protector_id, session_id=session_id
                )
            self._set_full_durability(connection)
            connection.execute("BEGIN IMMEDIATE")
            try:
                self._assert_draft_admissible(connection)
                current = connection.execute(
                    "SELECT * FROM interview_drafts WHERE session_id = ?",
                    (session_id,),
                ).fetchone()
                if (tuple(current) if current is not None else None) != (
                    tuple(row) if row is not None else None
                ):
                    raise InterviewDraftConflictError(
                        "Interview draft changed concurrently."
                    )
                if row is None:
                    connection.execute(
                        "INSERT INTO interview_drafts(session_id, expires_at, algorithm, "
                        "nonce, ciphertext, wrapped_dek, key_version, revision, "
                        "owner_db_path, owner_profile_id, owner_generation, key_reference, key_protector_id, cleanup_pending) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)",
                        (
                            session_id,
                            *values,
                            self._owner.canonical_db_path,
                            self._owner.profile_id,
                            self._generation,
                            self._key_ref(session_id),
                            protector_id,
                        ),
                    )
                else:
                    updated = connection.execute(
                        "UPDATE interview_drafts SET expires_at = ?, algorithm = ?, "
                        "nonce = ?, ciphertext = ?, wrapped_dek = ?, key_version = ?, "
                        "revision = ? WHERE session_id = ? AND revision = ? AND cleanup_pending = 0",
                        (*values, session_id, expected_revision),
                    )
                    if updated.rowcount != 1:
                        raise InterviewDraftConflictError(
                            "Interview draft changed concurrently."
                        )
                reservation = connection.execute(
                    "SELECT * FROM interview_drafts WHERE session_id = ?", (session_id,)
                ).fetchone()
                connection.commit()
            except BaseException:
                connection.rollback()
                raise
            if row is None:
                # Publish the complete pending ciphertext/reference before its key.
                # Interrupted activation stays discoverable and cannot be resumed.
                self._require_custody(
                    self._key_ref(session_id), protector_id, session_id=session_id
                )
                self._protector.replace(self._key_ref(session_id), keys)
                if self._protector.load(self._key_ref(session_id)) != keys:
                    raise ProfileLockedError("interview_draft_key_activation_failed")
                self._require_custody(
                    self._key_ref(session_id), protector_id, session_id=session_id
                )
                with self._operation():
                    self._set_full_durability(connection)
                    connection.execute("BEGIN IMMEDIATE")
                    try:
                        self._assert_draft_admissible(connection)
                        current = connection.execute(
                            "SELECT * FROM interview_drafts WHERE session_id = ?",
                            (session_id,),
                        ).fetchone()
                        if current is None or tuple(current) != tuple(reservation):
                            raise InterviewDraftConflictError(
                                "Interview draft changed concurrently."
                            )
                        connection.execute(
                            "UPDATE interview_drafts SET cleanup_pending = 0 WHERE session_id = ?",
                            (session_id,),
                        )
                        connection.commit()
                    except BaseException:
                        connection.rollback()
                        raise
        return StoredInterviewDraft(session_id, expires_at, revision, safe_payload)

    def load(
        self,
        session_id: str,
        *,
        owner: PersonalContextOwner | None = None,
        generation: int | None = None,
    ) -> StoredInterviewDraft | None:
        with self._operation(owner=owner, generation=generation):
            return self._load_unlocked(session_id)

    def _load_unlocked(self, session_id: str) -> StoredInterviewDraft | None:
        session_id = _session_id(session_id)
        if self._path is None:
            with self._memory_lock:
                draft = self._memory.get(session_id)
                if draft is not None and draft.expires_at <= _utc(self._clock()):
                    self._memory.pop(session_id, None)
                    return None
                return (
                    None
                    if draft is None
                    else StoredInterviewDraft(
                        draft.session_id,
                        draft.expires_at,
                        draft.revision,
                        deepcopy(draft.payload),
                    )
                )
        with closing(self._connect()) as connection:
            self._assert_draft_admissible(connection)
            row = connection.execute(
                "SELECT * FROM interview_drafts WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        if row is None:
            return None
        if row["owner_db_path"] is not None and self._owner is None:
            raise ProfileLockedError("interview_draft_owner_stale")
        if self._owner is not None and (
            row["owner_db_path"],
            row["owner_profile_id"],
            row["owner_generation"],
        ) != (self._owner.canonical_db_path, self._owner.profile_id, self._generation):
            raise ProfileLockedError("interview_draft_owner_stale")
        if row["cleanup_pending"] != 0:
            return None
        try:
            stored = self._authenticate_row(row)
        except (TypeError, ValueError):
            # Unauthenticated metadata cannot authorize loss of custody evidence.
            raise ProfileLockedError("interview_key_custody_unproven") from None
        if stored.expires_at <= _utc(self._clock()):
            self.delete(session_id)
            return None
        return stored

    def _authenticate_row(self, row: sqlite3.Row) -> StoredInterviewDraft:
        """Authenticate provenance without invalidating rows during inventory."""

        session_id = _session_id(row["session_id"])
        owner = PersonalContextOwner(row["owner_db_path"], row["owner_profile_id"])
        generation = row["owner_generation"]
        if (
            owner.canonical_db_path != row["owner_db_path"]
            or type(generation) is not int
            or generation < 0
        ):
            raise ValueError("Interview draft owner metadata is invalid.")
        expires_text = row["expires_at"]
        revision = row["revision"]
        try:
            expires_at = _utc(datetime.fromisoformat(expires_text))
            if expires_text != expires_at.isoformat():
                raise ValueError("non-canonical expiry")
            if type(revision) is not int or revision < 1:
                raise ValueError("invalid revision")
        except (TypeError, ValueError):
            raise ValueError("Interview draft expiry metadata is invalid.") from None
        assert self._protector is not None
        if row["key_reference"] is not None or row["key_protector_id"] is not None:
            self._require_custody(
                row["key_reference"], row["key_protector_id"], session_id=session_id
            )
        keys = self._protector.load(self._key_ref(session_id))
        if (
            row["algorithm"] != ALGORITHM
            or not isinstance(row["nonce"], (bytes, bytearray, memoryview))
            or len(row["nonce"]) != NONCE_BYTES
            or not isinstance(row["ciphertext"], (bytes, bytearray, memoryview))
            or not isinstance(row["wrapped_dek"], (bytes, bytearray, memoryview))
            or type(row["key_version"]) is not int
            or row["key_version"] < 1
        ):
            raise ValueError("Interview draft envelope is invalid.")
        wrapped = bytes(row["wrapped_dek"])
        if len(wrapped) <= _WRAP_NONCE_BYTES:
            raise ValueError("Interview draft envelope is invalid.")
        envelope = EncryptedEnvelope(
            algorithm=row["algorithm"],
            nonce=bytes(row["nonce"]),
            wrap_nonce=wrapped[:_WRAP_NONCE_BYTES],
            ciphertext=bytes(row["ciphertext"]),
            wrapped_dek=wrapped[_WRAP_NONCE_BYTES:],
            key_version=row["key_version"],
        )
        try:
            body = json.loads(
                EnvelopeCipher(
                    keys.encryption_key,
                    key_version=keys.key_version,
                )
                .decrypt(
                    envelope,
                    self._aad(
                        session_id,
                        expires_text,
                        revision,
                        owner=owner,
                        generation=generation,
                        key_protector_id=row["key_protector_id"],
                    ),
                )
                .decode("utf-8")
            )
        except (InvalidTag, TypeError, ValueError, UnicodeDecodeError):
            raise ValueError("Interview draft expiry authentication failed.") from None
        if (
            not isinstance(body, dict)
            or set(body) != {"version", "expires_at", "revision", "payload"}
            or type(body["version"]) is not int
            or body["version"] != 1
            or body["expires_at"] != expires_text
            or body["revision"] != revision
            or not isinstance(body["payload"], dict)
        ):
            raise ValueError("Interview draft expiry authentication failed.")
        return StoredInterviewDraft(session_id, expires_at, revision, body["payload"])

    def require_active(
        self,
        session_id: str,
        *,
        owner: PersonalContextOwner | None = None,
        generation: int | None = None,
    ) -> StoredInterviewDraft:
        with self._operation(owner=owner, generation=generation):
            return self._require_active_unlocked(session_id)

    def _require_active_unlocked(self, session_id: str) -> StoredInterviewDraft:
        session_id = _session_id(session_id)
        existed = False
        if self._path is not None:
            with closing(self._connect()) as connection:
                self._assert_draft_admissible(connection)
                row = connection.execute(
                    "SELECT 1 FROM interview_drafts WHERE session_id = ?",
                    (session_id,),
                ).fetchone()
            existed = row is not None
        else:
            existed = session_id in self._memory
        draft = self.load(session_id)
        if draft is None:
            if existed:
                raise InterviewDraftExpiredError("interview draft expired")
            raise KeyError(session_id)
        return draft

    def delete(
        self,
        session_id: str,
        *,
        owner: PersonalContextOwner | None = None,
        generation: int | None = None,
    ) -> None:
        with self._operation(owner=owner, generation=generation):
            self._delete_unlocked(session_id)

    def _delete_unlocked(self, session_id: str) -> None:
        session_id = _session_id(session_id)
        if self._path is None:
            with self._memory_lock:
                self._memory.pop(session_id, None)
            return
        with closing(self._connect()) as connection:
            self._assert_draft_admissible(connection)
            row = connection.execute(
                "SELECT * FROM interview_drafts WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if row is None:
                return
            if (
                row is not None
                and row["owner_db_path"] is not None
                and self._owner is None
            ):
                raise ProfileLockedError("interview_draft_owner_stale")
            if (
                row is not None
                and self._owner is not None
                and (
                    row["owner_db_path"],
                    row["owner_profile_id"],
                    row["owner_generation"],
                )
                != (
                    self._owner.canonical_db_path,
                    self._owner.profile_id,
                    self._generation,
                )
            ):
                raise ProfileLockedError("interview_draft_owner_stale")
            self._require_custody(
                row["key_reference"], row["key_protector_id"], session_id=session_id
            )
        # Ordinary cleanup has no independent sealed proof after key loss.
        # Keep the source discoverable rather than trusting plaintext custody.
        try:
            self._authenticate_row(row)
        except (TypeError, ValueError):
            raise ProfileLockedError("interview_key_custody_unproven") from None
        self._mark_cleanup_pending(session_id)
        assert self._protector is not None
        self._protector.delete(self._key_ref(session_id))
        self._require_custody(
            row["key_reference"], row["key_protector_id"], session_id=session_id
        )
        self._delete_row(session_id)

    def _mark_cleanup_pending(self, session_id: str) -> None:
        with closing(self._connect()) as connection:
            self._set_full_durability(connection)
            connection.execute("BEGIN IMMEDIATE")
            try:
                self._assert_draft_admissible(connection)
                connection.execute(
                    "UPDATE interview_drafts SET cleanup_pending = 1 "
                    "WHERE session_id = ?",
                    (session_id,),
                )
                connection.commit()
            except BaseException:
                connection.rollback()
                raise

    def _delete_row(self, session_id: str) -> None:
        with closing(self._connect()) as connection:
            self._set_full_durability(connection)
            connection.execute("BEGIN IMMEDIATE")
            try:
                self._assert_draft_admissible(connection)
                connection.execute(
                    "DELETE FROM interview_drafts WHERE session_id = ?",
                    (session_id,),
                )
                connection.commit()
            except BaseException:
                connection.rollback()
                raise

    def _row_exists(self, session_id: str) -> bool:
        with closing(self._connect()) as connection:
            return (
                connection.execute(
                    "SELECT 1 FROM interview_drafts WHERE session_id = ?",
                    (session_id,),
                ).fetchone()
                is not None
            )

    def expire(self) -> tuple[str, ...]:
        with self._operation():
            return self._expire_unlocked()

    def _expire_unlocked(self) -> tuple[str, ...]:
        now = _utc(self._clock())
        if self._path is None:
            with self._memory_lock:
                expired = tuple(
                    session_id
                    for session_id, draft in self._memory.items()
                    if draft.expires_at <= now
                )
            for session_id in expired:
                self.delete(session_id)
            return expired
        else:
            with closing(self._connect()) as connection:
                rows = tuple(
                    (row["session_id"], row["cleanup_pending"])
                    for row in connection.execute(
                        "SELECT session_id, cleanup_pending "
                        "FROM interview_drafts ORDER BY rowid"
                    )
                )
        expired: list[str] = []
        for session_id, cleanup_pending in rows:
            try:
                if cleanup_pending != 0:
                    self.delete(session_id)
                else:
                    self.load(session_id)
            except Exception:
                pass
            if not self._row_exists(session_id):
                expired.append(session_id)
        return tuple(expired)
