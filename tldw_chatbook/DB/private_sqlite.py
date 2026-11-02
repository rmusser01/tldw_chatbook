"""Checked ownership and private connection boundary for SQLite targets."""

from __future__ import annotations

import contextlib
import errno
import functools
import sqlite3
import stat
import sys
import warnings
import weakref
from dataclasses import dataclass, field
from collections.abc import Callable, Iterator, Mapping
from enum import StrEnum
from pathlib import Path, PureWindowsPath
from threading import Lock, RLock, get_ident
from types import MappingProxyType
from typing import Any, cast
from urllib.parse import quote

from tldw_chatbook.DB.private_sqlite_process import (
    HELPER_ADMISSION,
    HelperLease,
    HelperProtocolError,
    HelperReservation,
    HelperTimeoutError,
    HelperUnavailableError,
    OperationDeadline,
)
from tldw_chatbook.DB.private_sqlite_protocol import (
    FileIdentity,
    PrepareRequest,
    PrepareResult,
)
from tldw_chatbook.Utils import private_paths
from tldw_chatbook.Utils.platform_files import os
from tldw_chatbook.Utils.private_paths import (
    PrivatePathError,
    PrivatePathResult,
    PrivatePathStatus,
    lexical_path,
    secure_private_directory,
    verify_trusted_directory,
)

_SQLITE_CONNECT = sqlite3.connect
_ORIGINAL_DESCRIPTOR_DUP = os.dup
# Identity lookup only. Actual ordinary leases and core participants own lifetimes.
_ordinary_connections = weakref.WeakKeyDictionary()


class SQLiteTargetKind(StrEnum):
    """Supported SQLite storage target classifications."""

    PRIVATE_FILE = "private_file"
    MEMORY = "memory"
    READ_ONLY_URI = "read_only_uri"


class SQLitePrivacyUnverifiedWarning(RuntimeWarning):
    """Warn that a successful SQLite file open lacks verified ACL privacy."""


class SQLiteRestoreBusyError(sqlite3.OperationalError):
    """Report that a live database cannot be restored safely."""


class SQLiteRestoreIndeterminateError(sqlite3.OperationalError):
    """Report that a committed restore could not be rolled back reliably."""

    def __init__(
        self,
        destination_path: str | os.PathLike[str],
        pre_restore_path: str | os.PathLike[str],
    ) -> None:
        self.destination_path = Path(destination_path)
        self.pre_restore_path = Path(pre_restore_path)
        super().__init__(
            "The live database may already contain restored data because "
            "automatic recovery failed. Inspect "
            f"{self.destination_path} and the pre-restore snapshot at "
            f"{self.pre_restore_path}. Do not retry automatically."
        )


@dataclass(frozen=True, slots=True)
class SQLiteOwnerPolicy:
    """Immutable storage policy for one registered production owner."""

    production_module: str
    allowed_target_kinds: frozenset[SQLiteTargetKind]
    reason: str
    centralized_backup_allowed: bool = False
    preserve_read_only_source_mode: bool = False
    foreign_read_only_source: bool = False
    recovery_capture_allowed: bool = False


_PRIVATE_FILE = frozenset({SQLiteTargetKind.PRIVATE_FILE})
_MEMORY = frozenset({SQLiteTargetKind.MEMORY})
_PRIVATE_OR_MEMORY = frozenset({SQLiteTargetKind.PRIVATE_FILE, SQLiteTargetKind.MEMORY})
_READ_ONLY_URI = frozenset({SQLiteTargetKind.READ_ONLY_URI})
_PRIVATE_AND_READ_ONLY = frozenset(
    {SQLiteTargetKind.PRIVATE_FILE, SQLiteTargetKind.READ_ONLY_URI}
)
_PRIVATE_MEMORY_AND_READ_ONLY = frozenset(
    {
        SQLiteTargetKind.PRIVATE_FILE,
        SQLiteTargetKind.MEMORY,
        SQLiteTargetKind.READ_ONLY_URI,
    }
)

_SQLITE_OWNER_POLICIES = {
    "recovery.mobile.completion.read": SQLiteOwnerPolicy(
        "tldw_chatbook/Backup_Recovery/mobile_consolidation_recovery",
        _READ_ONLY_URI,
        "Ordinary admitted completion/schema reads; SQLite SHM coordination only.",
        preserve_read_only_source_mode=True,
    ),
    "recovery.mobile.preview": SQLiteOwnerPolicy(
        "tldw_chatbook/Backup_Recovery/mobile_consolidation",
        _READ_ONLY_URI,
        "Read-only legacy inventory over native checked SQLite snapshots.",
        preserve_read_only_source_mode=True,
        recovery_capture_allowed=True,
    ),
    "plugins.registry": SQLiteOwnerPolicy(
        "tldw_chatbook/Plugins/registry",
        _PRIVATE_MEMORY_AND_READ_ONLY,
        "Private plugin intent and process recovery metadata; disk mutation requires the runtime owner.",
    ),
    "recovery.plugins.registry": SQLiteOwnerPolicy(
        "tldw_chatbook/Plugins/backup", _PRIVATE_AND_READ_ONLY,
        "Installed plugin registry snapshot; restored plugins stay inactive until authority recovery.",
        centralized_backup_allowed=True, preserve_read_only_source_mode=True, recovery_capture_allowed=True,
    ),
    "recovery.credentials": SQLiteOwnerPolicy(
        "tldw_chatbook/Backup_Recovery/credentials",
        _PRIVATE_FILE,
        "Fresh disposable credential reconstruction from installed schema and parameterized rows.",
    ),
    "recovery.validation": SQLiteOwnerPolicy(
        "tldw_chatbook/DB/private_sqlite",
        _PRIVATE_AND_READ_ONLY,
        "Restricted disposable imported candidate, never a live repository open.",
    ),
    "recovery.rag_projection_validation": SQLiteOwnerPolicy(
        "tldw_chatbook/Backup_Recovery/rag_projection_validation",
        _READ_ONLY_URI,
        "Restricted disposable Chroma candidate metadata with copied WAL visibility; never a live root.",
    ),
    "recovery.validation_schema": SQLiteOwnerPolicy(
        "tldw_chatbook/DB/recovery_workflow_schema",
        _MEMORY,
        "Installed SQL only, in-memory reference for exact physical schema metadata.",
    ),
    "recovered.media": SQLiteOwnerPolicy(
        "tldw_chatbook/Backup_Recovery/recovered_media",
        _PRIVATE_FILE,
        "Profile-owned durable recovered-media catalog and operation journal.",
    ),
    "recovery.recovered_media": SQLiteOwnerPolicy(
        "tldw_chatbook/Backup_Recovery/recovered_media",
        _PRIVATE_AND_READ_ONLY,
        "Installed recovered-media catalog capture and validation.",
        centralized_backup_allowed=True,
        recovery_capture_allowed=True,
    ),
    "app.prompts_parent": SQLiteOwnerPolicy(
        "tldw_chatbook/app",
        _PRIVATE_FILE,
        "Prompts startup participates in configured database parent policy.",
    ),
    "chat.launch_wake": SQLiteOwnerPolicy(
        "tldw_chatbook/Chat/console_launch_wake",
        _READ_ONLY_URI,
        "Native launch discovers pending agent results without creating, "
        "migrating, or reconciling the runs database (ADR-135).",
    ),
    "agents.full_agent_tools_upgrade": SQLiteOwnerPolicy(
        "tldw_chatbook/Agents/full_agent_tools_upgrade",
        _READ_ONLY_URI,
        "The one-time light-surface upgrade reads whether the existing runs "
        "database shows agent use, without creating, migrating or writing it.",
    ),
    "config.server_sqlite_parent": SQLiteOwnerPolicy(
        "tldw_chatbook/config",
        _PRIVATE_FILE,
        "Stale server-only SQLite directory creation has no connection consumer.",
    ),
    "config.server_user_db_base": SQLiteOwnerPolicy(
        "tldw_chatbook/config",
        _PRIVATE_FILE,
        "Stale server user-database creation has no connection consumer.",
    ),
    "config.user_data_directory": SQLiteOwnerPolicy(
        "tldw_chatbook/config",
        _PRIVATE_FILE,
        "The application-owned default data directory is the private root.",
    ),
    "cookies.chrome": SQLiteOwnerPolicy(
        "tldw_chatbook/Web_Scraping/cookie_scraping/cookie_cloner",
        _READ_ONLY_URI,
        "Chrome cookie clones are validated read-only SQLite sources.",
        foreign_read_only_source=True,
    ),
    "cookies.edge": SQLiteOwnerPolicy(
        "tldw_chatbook/Web_Scraping/cookie_scraping/cookie_cloner",
        _READ_ONLY_URI,
        "Edge cookie clones are validated read-only SQLite sources.",
        foreign_read_only_source=True,
    ),
    "cookies.firefox": SQLiteOwnerPolicy(
        "tldw_chatbook/Web_Scraping/cookie_scraping/cookie_cloner",
        _READ_ONLY_URI,
        "Firefox cookie clones are validated read-only SQLite sources.",
        foreign_read_only_source=True,
    ),
    "db.base": SQLiteOwnerPolicy(
        "tldw_chatbook/DB/base_db",
        _PRIVATE_OR_MEMORY,
        "BaseDB is the shared file and memory connection owner for subclasses.",
    ),
    "db.workspaces.preflight": SQLiteOwnerPolicy(
        "tldw_chatbook/DB/Workspace_DB",
        _READ_ONLY_URI,
        "Fixed incompatible-preview metadata rejection before native schema initialization.",
        preserve_read_only_source_mode=True,
    ),
    "db.chachanotes.read": SQLiteOwnerPolicy(
        "tldw_chatbook/DB/ChaChaNotes_DB", _READ_ONLY_URI,
        "Canonical saved-history and notes reads without schema initialization.",
        preserve_read_only_source_mode=True,
    ),
    "db.media.read": SQLiteOwnerPolicy(
        "tldw_chatbook/DB/Client_Media_DB_v2", _READ_ONLY_URI,
        "Canonical Library reads without schema initialization.",
        preserve_read_only_source_mode=True,
    ),
    "db.agent_runs.read": SQLiteOwnerPolicy(
        "tldw_chatbook/DB/AgentRuns_DB",
        _READ_ONLY_URI,
        "Non-owning Console inspection without schema initialization or recovery.",
        preserve_read_only_source_mode=True,
    ),
    "db.subscriptions.agent_read": SQLiteOwnerPolicy(
        "tldw_chatbook/DB/Subscriptions_DB",
        _READ_ONLY_URI,
        "External agent tools read the existing Watchlists database without "
        "creating, migrating, or writing it.",
        preserve_read_only_source_mode=True,
    ),
    "db.subscriptions.site_configs": SQLiteOwnerPolicy(
        "tldw_chatbook/DB/Subscriptions_DB",
        _PRIVATE_FILE,
        "ensure_site_configs_schema declares site_configs on a caller-supplied "
        "path without opening the whole SubscriptionsDB.",
    ),
    "recovery.operations.dreams": SQLiteOwnerPolicy(
        "tldw_chatbook/DB/recovery_dreams_guardian", _PRIVATE_AND_READ_ONLY,
        "Installed Dreams history snapshot; restored behavior remains inactive.",
        centralized_backup_allowed=True, preserve_read_only_source_mode=True,
        recovery_capture_allowed=True,
    ),
    "recovery.operations.guardian": SQLiteOwnerPolicy(
        "tldw_chatbook/DB/recovery_dreams_guardian", _PRIVATE_AND_READ_ONLY,
        "Installed local Guardian snapshot; restored behavior remains inactive.",
        centralized_backup_allowed=True, preserve_read_only_source_mode=True,
        recovery_capture_allowed=True,
    ),
    "recovery.operations.workspaces": SQLiteOwnerPolicy(
        "tldw_chatbook/DB/recovery_operations", _PRIVATE_AND_READ_ONLY,
        "Installed operational history snapshot; imported claims remain inactive.",
        centralized_backup_allowed=True, preserve_read_only_source_mode=True,
        recovery_capture_allowed=True,
    ),
    "recovery.operations.agent_runs": SQLiteOwnerPolicy(
        "tldw_chatbook/DB/recovery_operations", _PRIVATE_AND_READ_ONLY,
        "Installed operational history snapshot; imported claims remain inactive.",
        centralized_backup_allowed=True, preserve_read_only_source_mode=True,
        recovery_capture_allowed=True,
    ),
    "recovery.operations.subscriptions": SQLiteOwnerPolicy(
        "tldw_chatbook/DB/recovery_operations", _PRIVATE_AND_READ_ONLY,
        "Installed operational history snapshot; imported claims remain inactive.",
        centralized_backup_allowed=True, preserve_read_only_source_mode=True,
        recovery_capture_allowed=True,
    ),
    "recovery.operations.scheduled_tasks": SQLiteOwnerPolicy(
        "tldw_chatbook/Scheduling/recovery", _PRIVATE_AND_READ_ONLY,
        "Installed operational history snapshot; imported claims remain inactive.",
        centralized_backup_allowed=True, preserve_read_only_source_mode=True,
        recovery_capture_allowed=True,
    ),
    "recovery.operations.notifications": SQLiteOwnerPolicy(
        "tldw_chatbook/Notifications/recovery", _PRIVATE_AND_READ_ONLY,
        "Installed operational history snapshot; imported claims remain inactive.",
        centralized_backup_allowed=True, preserve_read_only_source_mode=True,
        recovery_capture_allowed=True,
    ),
    "recovery.operations.events": SQLiteOwnerPolicy(
        "tldw_chatbook/Notifications/recovery", _PRIVATE_AND_READ_ONLY,
        "Installed operational history snapshot; imported claims remain inactive.",
        centralized_backup_allowed=True, preserve_read_only_source_mode=True,
        recovery_capture_allowed=True,
    ),
    "recovery.operations.sync": SQLiteOwnerPolicy(
        "tldw_chatbook/Sync_Interop/recovery", _PRIVATE_AND_READ_ONLY,
        "Installed operational history snapshot; imported claims remain inactive.",
        centralized_backup_allowed=True, preserve_read_only_source_mode=True,
        recovery_capture_allowed=True,
    ),
    "recovery.operations.file_notes": SQLiteOwnerPolicy(
        "tldw_chatbook/Notes/recovery", _PRIVATE_AND_READ_ONLY,
        "Installed operational history snapshot; imported claims remain inactive.",
        centralized_backup_allowed=True, preserve_read_only_source_mode=True,
        recovery_capture_allowed=True,
    ),
    "recovery.operations.agent_logs": SQLiteOwnerPolicy(
        "tldw_chatbook/Agents/recovery", _READ_ONLY_URI,
        "Read exact workspace and historical change roots for retained run logs.",
        preserve_read_only_source_mode=True, recovery_capture_allowed=True,
    ),
    "recovery.operations.kanban": SQLiteOwnerPolicy(
        "tldw_chatbook/Kanban_Interop/recovery", _PRIVATE_AND_READ_ONLY,
        "Installed Kanban content/history snapshot with explicit schema metadata.",
        centralized_backup_allowed=True, preserve_read_only_source_mode=True,
        recovery_capture_allowed=True,
    ),
    "recovery.operations.note_bindings": SQLiteOwnerPolicy(
        "tldw_chatbook/Notes/recovery", _READ_ONLY_URI,
        "Semantic sync/member validation of core-owned shared payload.",
        preserve_read_only_source_mode=True, recovery_capture_allowed=True,
    ),
    "recovery.domain.study": SQLiteOwnerPolicy(
        "tldw_chatbook/Study_Interop/recovery", _READ_ONLY_URI,
        "Semantic study/quiz validation of the core-owned shared physical payload.",
        preserve_read_only_source_mode=True, recovery_capture_allowed=True,
    ),
    "recovery.domain.research": SQLiteOwnerPolicy(
        "tldw_chatbook/Research_Interop/recovery", _PRIVATE_AND_READ_ONLY,
        "Fixed native-held lossless domain recovery; ordinary exports unchanged.",
        centralized_backup_allowed=True, preserve_read_only_source_mode=True,
        recovery_capture_allowed=True,
    ),
    "recovery.domain.writing": SQLiteOwnerPolicy(
        "tldw_chatbook/Writing_Interop/recovery", _PRIVATE_AND_READ_ONLY,
        "Fixed native-held lossless domain recovery; ordinary exports unchanged.",
        centralized_backup_allowed=True, preserve_read_only_source_mode=True,
        recovery_capture_allowed=True,
    ),
    "recovery.domain.evals": SQLiteOwnerPolicy(
        "tldw_chatbook/Evals/recovery", _PRIVATE_AND_READ_ONLY,
        "Fixed native-held lossless domain recovery; ordinary exports unchanged.",
        centralized_backup_allowed=True, preserve_read_only_source_mode=True,
        recovery_capture_allowed=True,
    ),
    "recovery.rag_indexing": SQLiteOwnerPolicy(
        "tldw_chatbook/Backup_Recovery/rag_indexing", _PRIVATE_AND_READ_ONLY,
        "Exact installed RAG indexing schema; no vector engine startup.",
        centralized_backup_allowed=True, preserve_read_only_source_mode=True,
        recovery_capture_allowed=True,
    ),
    "recovery.core.chachanotes": SQLiteOwnerPolicy(
        "tldw_chatbook/DB/recovery_core", _PRIVATE_AND_READ_ONLY,
        "Native-held complete recovery snapshot; selective export policy unchanged.",
        centralized_backup_allowed=True, preserve_read_only_source_mode=True,
        recovery_capture_allowed=True,
    ),
    "recovery.core.media": SQLiteOwnerPolicy(
        "tldw_chatbook/DB/recovery_core", _PRIVATE_AND_READ_ONLY,
        "Native-held complete recovery snapshot; selective export policy unchanged.",
        centralized_backup_allowed=True, preserve_read_only_source_mode=True,
        recovery_capture_allowed=True,
    ),
    "recovery.core.prompts": SQLiteOwnerPolicy(
        "tldw_chatbook/DB/recovery_core", _PRIVATE_AND_READ_ONLY,
        "Native-held complete recovery snapshot; selective export policy unchanged.",
        centralized_backup_allowed=True, preserve_read_only_source_mode=True,
        recovery_capture_allowed=True,
    ),
    "recovery.core.library_collections": SQLiteOwnerPolicy(
        "tldw_chatbook/DB/recovery_core", _PRIVATE_AND_READ_ONLY,
        "Native-held complete recovery snapshot; selective export policy unchanged.",
        centralized_backup_allowed=True, preserve_read_only_source_mode=True,
        recovery_capture_allowed=True,
    ),
    "recovery.core.library_ingest_jobs": SQLiteOwnerPolicy(
        "tldw_chatbook/DB/recovery_core", _PRIVATE_AND_READ_ONLY,
        "Native-held complete recovery snapshot; selective export policy unchanged.",
        centralized_backup_allowed=True, preserve_read_only_source_mode=True,
        recovery_capture_allowed=True,
    ),
    "db.chachanotes.backup": SQLiteOwnerPolicy(
        "tldw_chatbook/DB/ChaChaNotes_DB",
        _PRIVATE_FILE,
        "ChaChaNotes backup targets require centralized private creation.",
        centralized_backup_allowed=True,
    ),
    "db.chachanotes.primary": SQLiteOwnerPolicy(
        "tldw_chatbook/DB/ChaChaNotes_DB",
        _PRIVATE_OR_MEMORY,
        "ChaChaNotes owns private file and in-memory primary databases.",
    ),
    "chat.trace_maintenance": SQLiteOwnerPolicy(
        "tldw_chatbook/Chat/console_trace_maintenance",
        _PRIVATE_FILE,
        "Physical trace maintenance reopens the existing private conversation "
        "database under its compaction lease; no separate backup authority.",
    ),
    "db.evals": SQLiteOwnerPolicy(
        "tldw_chatbook/DB/Evals_DB",
        _PRIVATE_OR_MEMORY,
        "Evaluation storage supports private files and exact in-memory targets.",
    ),
    "db.chunking_lab": SQLiteOwnerPolicy(
        "tldw_chatbook/DB/Chunking_Lab_DB",
        _PRIVATE_FILE,
        "Chunking Lab owns profile-local recovery checkpoints and immutable payloads.",
    ),
    "db.library_ingest_jobs": SQLiteOwnerPolicy(
        "tldw_chatbook/DB/Library_Ingest_Jobs_DB",
        _PRIVATE_OR_MEMORY,
        "Library ingest jobs override the shared connection owner.",
    ),
    "db.media.backup": SQLiteOwnerPolicy(
        "tldw_chatbook/DB/Client_Media_DB_v2",
        _PRIVATE_FILE,
        "Media backup targets require centralized private creation.",
        centralized_backup_allowed=True,
    ),
    "db.media.integrity": SQLiteOwnerPolicy(
        "tldw_chatbook/DB/Client_Media_DB_v2",
        _READ_ONLY_URI,
        "Media integrity checks use a validated read-only SQLite URI.",
    ),
    "db.media.primary": SQLiteOwnerPolicy(
        "tldw_chatbook/DB/Client_Media_DB_v2",
        _PRIVATE_OR_MEMORY,
        "Media owns private file and in-memory primary databases.",
    ),
    "db.prompts.backup": SQLiteOwnerPolicy(
        "tldw_chatbook/DB/Prompts_DB",
        _PRIVATE_FILE,
        "Prompts backup targets require centralized private creation.",
        centralized_backup_allowed=True,
    ),
    "db.prompts.primary": SQLiteOwnerPolicy(
        "tldw_chatbook/DB/Prompts_DB",
        _PRIVATE_OR_MEMORY,
        "Prompts owns private file and in-memory primary databases.",
    ),
    "db.workspace_project_index": SQLiteOwnerPolicy(
        "tldw_chatbook/DB/Workspace_Project_Index_DB",
        _PRIVATE_FILE,
        "Rebuildable per-binding keyword cache; excluded from backup and sync.",
    ),
    "db.rag_indexing": SQLiteOwnerPolicy(
        "tldw_chatbook/DB/RAG_Indexing_DB",
        _PRIVATE_OR_MEMORY,
        "RAG indexing supports private files and exact in-memory targets.",
    ),
    "eval.orchestrator_parent": SQLiteOwnerPolicy(
        "tldw_chatbook/Evals/eval_orchestrator",
        _PRIVATE_FILE,
        "The evaluation orchestrator participates in default parent setup.",
    ),
    "kanban.local": SQLiteOwnerPolicy(
        "tldw_chatbook/Kanban_Interop/local_kanban_db",
        _PRIVATE_OR_MEMORY,
        "Local Kanban supports private files and exact in-memory targets.",
    ),
    "library.legacy_recovery": SQLiteOwnerPolicy(
        "tldw_chatbook/Library/collections_legacy_recovery",
        _READ_ONLY_URI,
        "Legacy recovery reads an existing Collections database without creating "
        "or migrating it, preserving the source owner's file modes.",
        preserve_read_only_source_mode=True,
    ),
    "notes.file_notes_replica": SQLiteOwnerPolicy(
        "tldw_chatbook/Notes/file_notes_replica",
        _PRIVATE_OR_MEMORY,
        "The File Notes recovery replica contains private note bytes and "
        "supports private files or an exact in-memory test target.",
    ),
    "notes.library_parent": SQLiteOwnerPolicy(
        "tldw_chatbook/Notes/Notes_Library",
        _PRIVATE_FILE,
        "The Notes library owns a per-user database parent.",
    ),
    "notes.sync_state": SQLiteOwnerPolicy(
        "tldw_chatbook/Notes/notes_device_state_store",
        _PRIVATE_AND_READ_ONLY,
        "Device-private import receipts and lasting-sync state remain "
        "profile-local; planning may inspect an existing ledger read-only, and "
        "the owner remains outside centralized backup.",
    ),
    "notifications.client": SQLiteOwnerPolicy(
        "tldw_chatbook/Notifications/client_notifications_db",
        _MEMORY,
        "Client notifications currently use only an in-memory database.",
    ),
    "notifications.event_state": SQLiteOwnerPolicy(
        "tldw_chatbook/Notifications/event_state_repository",
        _PRIVATE_OR_MEMORY,
        "The durable server-event ledger. The app gives it a private file "
        "under the user data directory (`build_server_parity_state_"
        "repositories`) and falls back to an exact in-memory target when "
        "that directory cannot be trusted. TASK-21131: the file branch used "
        "to be opened by `BaseDB._get_connection` under `db.base`, so this "
        "entry described only half of it; the enforced target kinds are "
        "unchanged (`db.base` allows exactly the same two).",
    ),
    "personal_context.repository": SQLiteOwnerPolicy(
        "tldw_chatbook/Personal_Context/repository", _PRIVATE_AND_READ_ONLY,
        "The encrypted Personal Context repository owns one private local database.", preserve_read_only_source_mode=True,
    ),
    "recovery.personal_context.repository": SQLiteOwnerPolicy(  # TASK-40134/40135
        "tldw_chatbook/Personal_Context/recovery", _PRIVATE_MEMORY_AND_READ_ONLY, "Personal Context repository snapshot; ciphertext only, its key travels as an encrypted credential record.",
        centralized_backup_allowed=True, preserve_read_only_source_mode=True, recovery_capture_allowed=True),
    "personal_context.interview_drafts": SQLiteOwnerPolicy(
        "tldw_chatbook/Personal_Context/interview_draft_repository", _PRIVATE_FILE,
        "Encrypted interview drafts are local-only and excluded from centralized backup.",
    ),
    "rag.chachanotes_keyword_leg": SQLiteOwnerPolicy(
        "tldw_chatbook/RAG_Search/simplified/rag_service",
        _READ_ONLY_URI,
        "The RAG keyword leg reads notes and conversations out of the live "
        "ChaChaNotes database. Read-only URI only: search must never write "
        "to, create, or migrate the user's main database, and this owner "
        "preserves the source file's mode rather than reasserting private "
        "permissions on a file another owner already governs.",
        preserve_read_only_source_mode=True,
    ),
    "rag.prompts_keyword_leg": SQLiteOwnerPolicy(
        "tldw_chatbook/RAG_Search/simplified/rag_service",
        _READ_ONLY_URI,
        "The RAG keyword leg reads saved prompts out of the live Prompts "
        "database (TASK-15020/B2) -- the only retrieval path prompts have, "
        "since nothing indexes them semantically. Read-only URI only: "
        "search must never write to, create, or migrate the user's prompts "
        "database, and this owner preserves the source file's mode rather "
        "than reasserting private permissions on a file another owner "
        "already governs.",
        preserve_read_only_source_mode=True,
    ),
    "research.local": SQLiteOwnerPolicy(
        "tldw_chatbook/Research_Interop/local_research_service",
        _PRIVATE_OR_MEMORY,
        "Local research accepts private files and Path(':memory:').",
    ),
    "runtime.server_parity_parent": SQLiteOwnerPolicy(
        "tldw_chatbook/runtime_policy/server_parity_state",
        _PRIVATE_FILE,
        "Server parity repositories use file-backed storage below this parent.",
    ),
    "sync.notes_mirror": SQLiteOwnerPolicy(
        "tldw_chatbook/Sync_Interop/notes_mirror",
        _PRIVATE_OR_MEMORY,
        "Notes mirror supports an optional private file or exact memory target.",
    ),
    "sync.state": SQLiteOwnerPolicy(
        "tldw_chatbook/Sync_Interop/sync_state_repository",
        _MEMORY,
        "Sync state currently uses only an in-memory database.",
    ),
    "recovery.files.persona": SQLiteOwnerPolicy(
        "tldw_chatbook/Persona_Visual/recovery",
        _READ_ONLY_URI,
        "Read current/retained installed core asset references without activation.",
        preserve_read_only_source_mode=True,
        recovery_capture_allowed=True,
    ),
    "recovery.files.tts": SQLiteOwnerPolicy(
        "tldw_chatbook/TTS/recovery",
        _PRIVATE_AND_READ_ONLY,
        "Installed TTS profile schema4 and embedded clone-reference recovery.",
        centralized_backup_allowed=True,
        preserve_read_only_source_mode=True,
        recovery_capture_allowed=True,
    ),
    "tts.profile_store": SQLiteOwnerPolicy(
        "tldw_chatbook/TTS/profile_schema",
        _PRIVATE_FILE,
        "TTS profile storage requires a checked writable private database.",
    ),
    "tts.profile_store_descriptor": SQLiteOwnerPolicy(
        "tldw_chatbook/TTS/profile_schema",
        _READ_ONLY_URI,
        "TTS shared startup proves the exact current store through an immutable "
        "view bound to its retained descriptor before opening the live path.",
        preserve_read_only_source_mode=True,
    ),
    "tts.profile_candidate": SQLiteOwnerPolicy(
        "tldw_chatbook/TTS/profile_schema",
        _READ_ONLY_URI,
        "TTS candidate validation reads an owner-only immutable snapshot.",
    ),
    "tts.profile_candidate_upgrade": SQLiteOwnerPolicy(
        "tldw_chatbook/TTS/profile_schema",
        _PRIVATE_FILE,
        "TTS candidate validation briefly reopens its own disposable "
        "pre-copied snapshot read-write to run the same in-place schema "
        "upgrade the live open flow uses, before revalidating it through "
        "the existing immutable read-only handle. The caller-supplied "
        "candidate file itself is never opened for write.",
    ),
    "tts.profile_store_version_peek": SQLiteOwnerPolicy(
        "tldw_chatbook/TTS/profile_schema",
        _READ_ONLY_URI,
        "TTS repository lease orchestration cheaply peeks the live store's "
        "on-disk schema version before deciding whether an upgrade needs an "
        "exclusive lease; never validates structure or migrates.",
    ),
    "tts.profile_backup": SQLiteOwnerPolicy(
        "tldw_chatbook/TTS/profile_repository",
        _PRIVATE_FILE,
        "TTS profile backups use the centralized caller-connection seam.",
        centralized_backup_allowed=True,
    ),
    "tts.profile_migration_backup": SQLiteOwnerPolicy(
        "tldw_chatbook/TTS/profile_repository",
        _PRIVATE_AND_READ_ONLY,
        "TTS profile v2 migration sources and retained backups require "
        "private exact-version validation and centralized online backup.",
        centralized_backup_allowed=True,
    ),
    "tts.profile_migration_boundary": SQLiteOwnerPolicy(
        "tldw_chatbook/TTS/profile_migration_candidate",
        _PRIVATE_MEMORY_AND_READ_ONLY,
        "TTS migration boundaries use an isolated in-memory source and one "
        "exclusive owner-private future-artifact destination.",
        centralized_backup_allowed=True,
        preserve_read_only_source_mode=True,
    ),
    "tts.profile_migration_publication": SQLiteOwnerPolicy(
        "tldw_chatbook/TTS/profile_migration_publication",
        _READ_ONLY_URI,
        "TTS migration publication immutably revalidates exact prepared and "
        "retained artifacts before and after durable namespace replacement.",
        preserve_read_only_source_mode=True,
    ),
    "tts.profile_migration_recovery": SQLiteOwnerPolicy(
        "tldw_chatbook/TTS/profile_migration_recovery",
        _READ_ONLY_URI,
        "TTS startup recovery immutably validates journal-classified exact "
        "active and retained backup authority before profile-store open.",
        preserve_read_only_source_mode=True,
    ),
    "tts.profile_migration_publication_descriptor": SQLiteOwnerPolicy(
        "tldw_chatbook/TTS/profile_migration_publication",
        _READ_ONLY_URI,
        "TTS migration publication validates an immutable "
        "read-only view bound to an already verified descriptor.",
        preserve_read_only_source_mode=True,
    ),
    "tts.profile_migration_recovery_descriptor": SQLiteOwnerPolicy(
        "tldw_chatbook/TTS/profile_migration_recovery",
        _READ_ONLY_URI,
        "TTS startup recovery validates an immutable read-only view bound to "
        "an already verified descriptor.",
        preserve_read_only_source_mode=True,
    ),
    "tts.profile_restore_stage": SQLiteOwnerPolicy(
        "tldw_chatbook/TTS/profile_repository",
        _PRIVATE_AND_READ_ONLY,
        "TTS restore staging copies a checked candidate into a private target.",
        centralized_backup_allowed=True,
        preserve_read_only_source_mode=True,
    ),
    "tts.profile_recovery": SQLiteOwnerPolicy(
        "tldw_chatbook/TTS/profile_repository",
        _PRIVATE_FILE,
        "TTS pre-restore recovery uses the centralized caller-connection seam.",
        centralized_backup_allowed=True,
    ),
    "tts.profile_snapshot": SQLiteOwnerPolicy(
        "tldw_chatbook/TTS/profile_repository",
        _READ_ONLY_URI,
        "TTS standalone snapshots use immutable read-only access for incremental BLOB validation.",
    ),
    "tamagotchi.sqlite": SQLiteOwnerPolicy(
        "tldw_chatbook/Widgets/Tamagotchi/tamagotchi_storage",
        _PRIVATE_OR_MEMORY,
        "All SQLiteStorage methods share private file and Path(':memory:') support.",
    ),
    "utils.db_upgrade_notice": SQLiteOwnerPolicy(
        "tldw_chatbook/Utils/db_upgrade_notice",
        _READ_ONLY_URI,
        "The pre-boot upgrade notice reads only the schema-version row, "
        "read-only, before the app constructs (task-21100).",
    ),
    "utils.legacy_user_database_path": SQLiteOwnerPolicy(
        "tldw_chatbook/Utils/paths",
        _PRIVATE_FILE,
        "The unused legacy user database helper is an explicit exclusion.",
    ),
    "utils.project_databases_directory": SQLiteOwnerPolicy(
        "tldw_chatbook/Utils/paths",
        _PRIVATE_FILE,
        "Project template and demonstration databases are explicit exclusions.",
    ),
    "workflows.local": SQLiteOwnerPolicy(
        "tldw_chatbook/DB/Workflows_DB",
        _PRIVATE_OR_MEMORY,
        "Workflow authoring owns private definitions, immutable revisions and drafts.",
    ),
    "writing.local": SQLiteOwnerPolicy(
        "tldw_chatbook/Writing_Interop/local_writing_service",
        _PRIVATE_OR_MEMORY,
        "Local writing accepts private files and Path(':memory:').",
    ),
}

SQLITE_OWNER_REGISTRY: Mapping[str, SQLiteOwnerPolicy] = MappingProxyType(
    _SQLITE_OWNER_POLICIES
)

_WARNED_UNVERIFIED_OWNER_IDS: set[str] = set()
_UNVERIFIED_WARNING_LOCK = Lock()
_RESTORE_LOCK = RLock()

_PRIVATE_FILE_MODE = 0o600
_SIDECAR_SUFFIXES = ("-wal", "-shm", "-journal")
_PROFILE_MIGRATION_BOUNDARY_VERSIONS = frozenset({2, 3})
_PROFILE_MIGRATION_BOUNDARY_OWNER = "tts.profile_migration_boundary"
_PROFILE_DESTINATION_FACTORY_TOKEN = object()


class SQLitePrivateDestinationError(OSError):
    """Bounded failure for an opaque private SQLite destination."""

    def __init__(self, code: str = "destination_invalid") -> None:
        self.code = code
        super().__init__(f"SQLite private destination failed: {code}")

    def __repr__(self) -> str:
        return f"SQLitePrivateDestinationError({self.code!r})"


class ProfileMigrationBoundaryDestination:
    """Opaque, thread-confined owner for one future boundary artifact."""

    __slots__ = (
        "__connection",
        "__file_identity",
        "__file_fd",
        "__parent_identity",
        "__parent_fd",
        "__path",
        "__schema_version",
        "__state",
        "__thread_id",
    )

    def __init__(
        self,
        factory_token: object,
        *,
        connection: sqlite3.Connection,
        file_identity: os.stat_result,
        file_fd: int = -1,
        parent_identity: os.stat_result,
        parent_fd: int = -1,
        path: Path,
        schema_version: int,
    ) -> None:
        if factory_token is not _PROFILE_DESTINATION_FACTORY_TOKEN:
            raise SQLitePrivateDestinationError()
        self.__connection: sqlite3.Connection | None = connection
        self.__file_identity = file_identity
        self.__file_fd = file_fd
        self.__parent_identity = parent_identity
        self.__parent_fd = parent_fd
        self.__path = path
        self.__schema_version = schema_version
        self.__state = "open"
        self.__thread_id = get_ident()

    def __repr__(self) -> str:
        return "ProfileMigrationBoundaryDestination(<private>)"

    def close(self) -> None:
        """Retry teardown only; never resume failed migration or publication."""
        close_profile_migration_destination(self)

    def __enter__(self) -> ProfileMigrationBoundaryDestination:
        if self.__state != "open" or self.__thread_id != get_ident():
            raise SQLitePrivateDestinationError()
        return self

    def __exit__(
        self,
        _exc_type: object,
        _exc: object,
        _traceback: object,
    ) -> None:
        _close_profile_migration_destination(self)


def _warn_unverified_platform(owner_id: str) -> None:
    with _UNVERIFIED_WARNING_LOCK:
        if owner_id in _WARNED_UNVERIFIED_OWNER_IDS:
            return
        warnings.warn(
            "SQLite permission verification is unavailable on this platform; "
            "database operation continues with an unverified privacy posture",
            SQLitePrivacyUnverifiedWarning,
            stacklevel=3,
        )
        _WARNED_UNVERIFIED_OWNER_IDS.add(owner_id)


def _failure(
    selected: Path,
    status: PrivatePathStatus,
    reason: str,
) -> PrivatePathError:
    return PrivatePathError(PrivatePathResult(selected, status, reason=reason))


def _open_artifact_fd(
    parent_fd: int,
    leaf: str,
    *,
    writable: bool,
    create: bool,
    _outcome: private_paths._NativeOpenOutcome | None = None,
) -> int:
    flags = os.O_RDWR if writable else os.O_RDONLY
    flags |= (
        getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_NOCTTY", 0)
    )
    if create:
        flags |= os.O_CREAT | os.O_EXCL
    open = os.open
    try:
        descriptor = open(leaf, flags, _PRIVATE_FILE_MODE, dir_fd=parent_fd)
    except OSError:
        if _outcome is not None and open is private_paths._ORIGINAL_NATIVE_OPEN:
            _outcome.rejected = True
        raise
    if _outcome is not None:
        _outcome.descriptor = descriptor
    return descriptor


def _artifact_postcondition_holds(
    file_fd: int,
    parent_fd: int,
    leaf: str,
    *,
    expected_identity: os.stat_result,
    selected: Path,
    enforce_private_mode: bool = True,
) -> bool:
    del selected
    opened = os.fstat(file_fd)
    entry = os.stat(leaf, dir_fd=parent_fd, follow_symlinks=False)
    return (
        private_paths._same_identity(opened, expected_identity)
        and private_paths._same_identity(entry, expected_identity)
        and stat.S_ISREG(opened.st_mode)
        and opened.st_nlink == 1
        and entry.st_nlink == 1
        and opened.st_uid == os.geteuid()
        and (
            not enforce_private_mode
            or stat.S_IMODE(opened.st_mode) == _PRIVATE_FILE_MODE
        )
    )


def _path_error_from_oserror(selected: Path, exc: OSError) -> PrivatePathError:
    status = (
        PrivatePathStatus.LINK_OR_NON_REGULAR
        if exc.errno in {errno.ELOOP, errno.ENOTDIR}
        else PrivatePathStatus.OPERATION_FAILED
    )
    return _failure(selected, status, type(exc).__name__)


class _OptionalSQLiteGenerationChanged(Exception):
    """Restart optional-sidecar validation against the current named inode."""


_OPTIONAL_SIDECAR_REVALIDATION_ATTEMPTS = 4


def _optional_sidecar_restart_or_absent(
    parent_fd: int,
    leaf: str,
    selected: Path,
) -> bool:
    try:
        current = os.stat(leaf, dir_fd=parent_fd, follow_symlinks=False)
    except FileNotFoundError:
        return False
    except OSError as exc:
        raise _path_error_from_oserror(selected, exc) from None

    rejected = private_paths._classify_private_file_stat(
        current,
        expected_uid=os.geteuid(),
    )
    if rejected is not None:
        raise _failure(selected, rejected, "unsafe_sqlite_artifact")
    raise _OptionalSQLiteGenerationChanged


def _prepare_posix_artifact_generation(
    selected: Path,
    *,
    writable: bool,
    create_if_missing: bool,
    optional: bool,
    enforce_private_mode: bool,
    _pin_job: _SQLiteSourcePinJob | None = None,
) -> bool:
    if _pin_job is None:
        parent_fd, leaf = private_paths._artifact_parent(
            selected,
            missing_leaf_allowed=create_if_missing,
        )
    else:
        parent_fd, leaf = _pin_job.preflight_parent(selected, create_if_missing)
    file_fd = -1
    writable_fd = -1
    try:
        try:
            entry_stat = os.stat(leaf, dir_fd=parent_fd, follow_symlinks=False)
        except FileNotFoundError:
            if optional:
                return False
            if not create_if_missing:
                raise _failure(
                    selected,
                    PrivatePathStatus.OPERATION_FAILED,
                    "missing_sqlite_artifact",
                ) from None
            entry_stat = None
        except OSError as exc:
            raise _path_error_from_oserror(selected, exc) from None

        if entry_stat is not None and not stat.S_ISREG(entry_stat.st_mode):
            raise _failure(
                selected,
                PrivatePathStatus.LINK_OR_NON_REGULAR,
                "non_regular_sqlite_artifact",
            )
        if (
            optional
            and entry_stat is not None
            and entry_stat.st_nlink == 0
            and entry_stat.st_uid == os.geteuid()
        ):
            return _optional_sidecar_restart_or_absent(
                parent_fd,
                leaf,
                selected,
            )
        if entry_stat is not None:
            entry_rejected = private_paths._classify_private_file_stat(
                entry_stat,
                expected_uid=os.geteuid(),
            )
            if entry_rejected is not None:
                raise _failure(
                    selected,
                    entry_rejected,
                    "unsafe_sqlite_artifact",
                )

        created = entry_stat is None
        try:
            file_fd = (
                _open_artifact_fd if _pin_job is None else _pin_job.preflight_file
            )(
                parent_fd,
                leaf,
                writable=created,
                create=created,
            )
        except FileNotFoundError:
            if optional:
                return _optional_sidecar_restart_or_absent(
                    parent_fd,
                    leaf,
                    selected,
                )
            raise _failure(
                selected,
                PrivatePathStatus.OPERATION_FAILED,
                "missing_sqlite_artifact",
            ) from None
        except OSError as exc:
            raise _path_error_from_oserror(selected, exc) from None

        opened_stat = os.fstat(file_fd)
        if optional and opened_stat.st_nlink == 0:
            if not stat.S_ISREG(opened_stat.st_mode):
                raise _failure(
                    selected,
                    PrivatePathStatus.LINK_OR_NON_REGULAR,
                    "unsafe_sqlite_artifact",
                )
            if opened_stat.st_uid != os.geteuid():
                raise _failure(
                    selected,
                    PrivatePathStatus.WRONG_OWNER,
                    "unsafe_sqlite_artifact",
                )
            return _optional_sidecar_restart_or_absent(
                parent_fd,
                leaf,
                selected,
            )
        rejected = private_paths._classify_private_file_stat(
            opened_stat,
            expected_uid=os.geteuid(),
        )
        if rejected is not None:
            raise _failure(selected, rejected, "unsafe_sqlite_artifact")
        if entry_stat is not None and not private_paths._same_identity(
            entry_stat,
            opened_stat,
        ):
            if optional:
                return _optional_sidecar_restart_or_absent(
                    parent_fd,
                    leaf,
                    selected,
                )
            raise _failure(
                selected,
                PrivatePathStatus.OPERATION_FAILED,
                "private_sqlite_identity_changed",
            )

        if (
            enforce_private_mode
            and stat.S_IMODE(opened_stat.st_mode) != _PRIVATE_FILE_MODE
        ):
            os.fchmod(file_fd, _PRIVATE_FILE_MODE)
        try:
            postcondition_holds = _artifact_postcondition_holds(
                file_fd,
                parent_fd,
                leaf,
                expected_identity=opened_stat,
                selected=selected,
                enforce_private_mode=enforce_private_mode,
            )
        except FileNotFoundError:
            if optional:
                return _optional_sidecar_restart_or_absent(
                    parent_fd,
                    leaf,
                    selected,
                )
            raise _failure(
                selected,
                PrivatePathStatus.OPERATION_FAILED,
                "private_sqlite_postcondition_failed",
            ) from None
        if not postcondition_holds:
            if optional:
                return _optional_sidecar_restart_or_absent(
                    parent_fd,
                    leaf,
                    selected,
                )
            raise _failure(
                selected,
                PrivatePathStatus.OPERATION_FAILED,
                "private_sqlite_postcondition_failed",
            )

        if writable and not created:
            try:
                writable_fd = (
                    _open_artifact_fd if _pin_job is None else _pin_job.preflight_file
                )(
                    parent_fd,
                    leaf,
                    writable=True,
                    create=False,
                )
            except FileNotFoundError:
                if optional:
                    return _optional_sidecar_restart_or_absent(
                        parent_fd,
                        leaf,
                        selected,
                    )
                raise _failure(
                    selected,
                    PrivatePathStatus.OPERATION_FAILED,
                    "missing_sqlite_artifact",
                ) from None
            except OSError as exc:
                raise _path_error_from_oserror(selected, exc) from None

            writable_stat = os.fstat(writable_fd)
            if optional and writable_stat.st_nlink == 0:
                if not stat.S_ISREG(writable_stat.st_mode):
                    raise _failure(
                        selected,
                        PrivatePathStatus.LINK_OR_NON_REGULAR,
                        "unsafe_sqlite_artifact",
                    )
                if writable_stat.st_uid != os.geteuid():
                    raise _failure(
                        selected,
                        PrivatePathStatus.WRONG_OWNER,
                        "unsafe_sqlite_artifact",
                    )
                return _optional_sidecar_restart_or_absent(
                    parent_fd,
                    leaf,
                    selected,
                )
            rejected = private_paths._classify_private_file_stat(
                writable_stat,
                expected_uid=os.geteuid(),
            )
            if rejected is not None:
                raise _failure(selected, rejected, "unsafe_sqlite_artifact")
            if not private_paths._same_identity(opened_stat, writable_stat):
                if optional:
                    return _optional_sidecar_restart_or_absent(
                        parent_fd,
                        leaf,
                        selected,
                    )
                raise _failure(
                    selected,
                    PrivatePathStatus.OPERATION_FAILED,
                    "private_sqlite_identity_changed",
                )
            try:
                writable_postcondition_holds = _artifact_postcondition_holds(
                    writable_fd,
                    parent_fd,
                    leaf,
                    expected_identity=opened_stat,
                    selected=selected,
                    enforce_private_mode=enforce_private_mode,
                )
            except FileNotFoundError:
                if optional:
                    return _optional_sidecar_restart_or_absent(
                        parent_fd,
                        leaf,
                        selected,
                    )
                raise _failure(
                    selected,
                    PrivatePathStatus.OPERATION_FAILED,
                    "private_sqlite_postcondition_failed",
                ) from None
            if not writable_postcondition_holds:
                if optional:
                    return _optional_sidecar_restart_or_absent(
                        parent_fd,
                        leaf,
                        selected,
                    )
                raise _failure(
                    selected,
                    PrivatePathStatus.OPERATION_FAILED,
                    "private_sqlite_postcondition_failed",
                )
        return True
    except PrivatePathError as error:
        if _pin_job is not None:
            _pin_job.preflight_body_errors.append(error)
        raise
    except OSError as exc:
        if _pin_job is not None:
            _pin_job.preflight_body_errors.append(exc)
        raise _path_error_from_oserror(selected, exc) from None
    except BaseException as error:
        if _pin_job is not None:
            _pin_job.preflight_body_errors.append(error)
        raise
    finally:
        if _pin_job is not None:
            _pin_job.close_preflight((writable_fd, file_fd, parent_fd))
        else:
            if writable_fd >= 0:
                os.close(writable_fd)
            if file_fd >= 0:
                os.close(file_fd)
            private_paths._release_artifact_parent(parent_fd)


def _prepare_posix_artifact(
    selected: Path,
    *,
    writable: bool,
    create_if_missing: bool,
    optional: bool = False,
    enforce_private_mode: bool = True,
    _pin_job: _SQLiteSourcePinJob | None = None,
) -> bool:
    attempts = _OPTIONAL_SIDECAR_REVALIDATION_ATTEMPTS if optional else 1
    for attempt in range(attempts):
        try:
            return _prepare_posix_artifact_generation(
                selected,
                writable=writable,
                create_if_missing=create_if_missing,
                optional=optional,
                enforce_private_mode=enforce_private_mode,
                _pin_job=_pin_job,
            )
        except _OptionalSQLiteGenerationChanged:
            if attempt + 1 == attempts:
                raise _failure(
                    selected,
                    PrivatePathStatus.OPERATION_FAILED,
                    "optional_sqlite_generation_churn",
                ) from None
    raise AssertionError("unreachable optional SQLite revalidation state")


def _prepare_windows_artifact(
    selected: Path,
    *,
    writable: bool,
    create_if_missing: bool,
    optional: bool = False,
) -> bool:
    del writable
    try:
        file_stat = os.stat(selected, follow_symlinks=False)
    except FileNotFoundError:
        if optional:
            return False
        if not create_if_missing:
            raise _failure(
                selected,
                PrivatePathStatus.OPERATION_FAILED,
                "missing_sqlite_artifact",
            ) from None
        file_fd = os.open(
            selected,
            os.O_RDWR | os.O_CREAT | os.O_EXCL,
            _PRIVATE_FILE_MODE,
        )
        os.close(file_fd)
        return True

    if not stat.S_ISREG(file_stat.st_mode) or file_stat.st_nlink != 1:
        raise _failure(
            selected,
            PrivatePathStatus.LINK_OR_NON_REGULAR,
            "unsafe_sqlite_artifact",
        )
    return True


def _prepare_artifact(
    selected: Path,
    *,
    writable: bool,
    create_if_missing: bool,
    optional: bool = False,
    enforce_private_mode: bool = True,
    _pin_job: _SQLiteSourcePinJob | None = None,
) -> bool:
    if private_paths._posix_guards_available():
        return _prepare_posix_artifact(
            selected,
            writable=writable,
            create_if_missing=create_if_missing,
            optional=optional,
            enforce_private_mode=enforce_private_mode,
            _pin_job=_pin_job,
        )
    if private_paths._WINDOWS_PLATFORM:
        return _prepare_windows_artifact(
            selected,
            writable=writable,
            create_if_missing=create_if_missing,
            optional=optional,
        )
    raise _failure(
        selected,
        PrivatePathStatus.OPERATION_FAILED,
        "required_posix_guards_unavailable",
    )


def _build_read_only_uri(
    database: str | os.PathLike[str],
    *,
    windows: bool | None = None,
    immutable: bool = False,
) -> str:
    raw = os.fspath(database)
    if not isinstance(raw, str):
        raise TypeError("SQLite paths must be text paths")
    if "\x00" in raw:
        raise ValueError("Path must not contain NUL")
    windows = os.name == "nt" if windows is None else windows
    if windows:
        path = PureWindowsPath(raw)
        posix_path = path.as_posix()
        if posix_path.startswith("//"):
            authority_and_path = posix_path[2:].split("/", 1)
            authority = authority_and_path[0]
            remainder = authority_and_path[1] if len(authority_and_path) == 2 else ""
            encoded = quote(remainder, safe="/")
            uri = f"file://{authority}/{encoded}?mode=ro"
            return f"{uri}&immutable=1" if immutable else uri
        encoded = quote(posix_path, safe="/:")
        uri = f"file:///{encoded}?mode=ro"
        return f"{uri}&immutable=1" if immutable else uri

    uri = f"{Path(raw).as_uri()}?mode=ro"
    return f"{uri}&immutable=1" if immutable else uri


def _build_existing_writable_uri(
    database: str | os.PathLike[str],
    *,
    windows: bool | None = None,
) -> str:
    """Build a seam-owned ``mode=rw`` URI that cannot create a database."""

    return _build_read_only_uri(database, windows=windows).replace(
        "?mode=ro",
        "?mode=rw",
        1,
    )


def _validated_owner_policy(owner_id: str) -> SQLiteOwnerPolicy:
    try:
        return SQLITE_OWNER_REGISTRY[owner_id]
    except KeyError:
        raise ValueError(f"Unknown SQLite owner: {owner_id}") from None


def _classify_target(
    database: str | os.PathLike[str],
    *,
    read_only: bool,
) -> tuple[str, SQLiteTargetKind]:
    raw = os.fspath(database)
    if not isinstance(raw, str):
        raise TypeError("SQLite paths must be text paths")
    if "\x00" in raw:
        raise ValueError("Path must not contain NUL")
    if raw.startswith("file:"):
        raise ValueError("Caller-supplied file: SQLite URIs are not supported")
    if raw == ":memory:":
        if read_only:
            raise ValueError("A read-only memory database is not supported")
        return raw, SQLiteTargetKind.MEMORY
    return raw, (
        SQLiteTargetKind.READ_ONLY_URI if read_only else SQLiteTargetKind.PRIVATE_FILE
    )


@contextlib.contextmanager
def _helper_operation(
    transient: int,
    deadline: OperationDeadline,
    reservation: HelperReservation | None = None,
) -> Iterator[HelperReservation]:
    """Own a whole public operation, or borrow its explicit internal envelope."""
    if reservation is not None:
        with reservation.operation_scope():
            yield reservation
        return
    with (
        HELPER_ADMISSION.reserve(
            transient=transient, retained=0, deadline=deadline
        ) as owned,
        owned.operation_scope(),
    ):
        yield owned


def _helper_result(selected: Path, response: dict[str, object]) -> PrepareResult:
    """Translate validated, source-free helper refusals at the parent boundary."""
    status = response["status"]
    if status == "private_path_error":
        raise _failure(
            selected,
            PrivatePathStatus(response["privacy_status"]),
            str(response["reason"]),
        )
    if status == "timeout":
        raise HelperTimeoutError()
    if status == "protocol_error":
        raise HelperProtocolError()
    if status != "ok":
        raise HelperUnavailableError()
    return PrepareResult.from_payload(response["result"])


@contextlib.contextmanager
def _owned_helper(lease: HelperLease) -> Iterator[HelperLease]:
    """Close a captured helper without replacing active control-flow exceptions."""
    try:
        yield lease
    finally:
        primary = sys.exception()
        try:
            lease.close()
        except BaseException as cleanup:
            if primary is not None and (
                not isinstance(primary, Exception) or isinstance(cleanup, Exception)
            ):
                primary.add_note("private_sqlite_helper_cleanup_failed")
            else:
                raise


def prepare_in_helper(
    request: PrepareRequest,
    *,
    reservation: HelperReservation,
    deadline: OperationDeadline,
) -> PrepareResult:
    """Validate all four fixed artifacts without opening their inodes locally."""
    with _owned_helper(
        HelperLease.start(
            request, operation="prepare", reservation=reservation, deadline=deadline
        )
    ) as lease:
        return _helper_result(Path(request.path), lease.initial_response)


def verify_expected_named_identity(
    selected: Path, expected_identity: os.stat_result | FileIdentity | None
) -> None:
    """Keep the last stat-only check; SQLite's pathname-open race still exists."""
    if expected_identity is None:
        return
    observed = os.stat(selected, follow_symlinks=False)
    matches = (
        (observed.st_dev, observed.st_ino)
        == (expected_identity.dev, expected_identity.ino)
        if isinstance(expected_identity, FileIdentity)
        else private_paths._same_identity(observed, expected_identity)
    )
    if not matches:
        raise _failure(
            selected,
            PrivatePathStatus.OPERATION_FAILED,
            "private_sqlite_expected_identity_changed",
        )


@dataclass(eq=False)
class _SQLiteDescriptorOutcome:
    """Per-call native evidence only; the supplied caller owns source admission."""

    entered: bool = False
    duplicate_pending: bool = False
    duplicate: int | None = None
    duplicate_close_attempted: bool = False
    duplicate_closed: bool = False
    connector_pending: bool = False
    connection_pending: bool = False
    connection: sqlite3.Connection | None = None
    connection_close_attempted: bool = False
    connection_closed: bool = False
    errors: list[BaseException] = field(default_factory=list)


@dataclass
class _SQLiteAdmissionOutcome:
    """Per-call proof of admission refusal before source/native preflight."""

    admission_refused: bool = False


@contextlib.contextmanager
def _independent_sqlite_helpers() -> Iterator[None]:
    """Keep outer raw ownership live while independently admitted SQLite opens."""
    raw = sys.modules.get("tldw_chatbook.Backup_Recovery.raw_participants")
    discover = getattr(raw, "runtime_operation", None)
    previous = discover() if discover is not None else None
    if previous is None:
        yield
        return
    # This is discovery suspension only: the outer source remains registered,
    # locked and leased. Native SQLite checks use its separately acquired lease.
    raw._local.operation = None
    try:
        yield
    finally:
        primary = sys.exception()
        try:
            raw.check(previous)
        except BaseException as cleanup:
            if primary is not None and (
                not isinstance(primary, Exception) or isinstance(cleanup, Exception)
            ):
                BaseException.add_note(
                    primary, "private_sqlite_outer_scope_revalidation_failed"
                )
            else:
                raise
        finally:
            raw._local.operation = previous


def _with_storage_admission(function):
    @functools.wraps(function)
    def admitted(owner_id, database, **kwargs):
        from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired
        from tldw_chatbook.Backup_Recovery.storage_admission import acquire_storage

        outcome = kwargs.pop("_admission_outcome", None)
        if outcome is not None and type(outcome) is not _SQLiteAdmissionOutcome:
            raise TypeError("invalid_private_admission_outcome")
        policy = _validated_owner_policy(owner_id)
        if "uri" in kwargs:
            raise ValueError("The SQLite uri option is owned by the private seam")
        if kwargs.get("_verified_descriptor_fd") is None:
            _classify_target(database, read_only=kwargs.get("read_only", False))
        if (
            owner_id in {
                "recovery.validation", "recovery.credentials",
                "recovery.rag_projection_validation",
            }
            or kwargs.get("_verified_descriptor_fd") is not None
            or os.fspath(database) == ":memory:"
            or (kwargs.get("read_only", False) and policy.foreign_read_only_source)
        ):
            return function(owner_id, database, **kwargs)
        from tldw_chatbook.Backup_Recovery.storage_admission import (
            _acquire_capture_storage,
            _acquire_mobile_storage,
            _CaptureLease,
            _MobileScope,
        )

        factory = kwargs.get("factory", sqlite3.Connection)
        try:
            lease = _acquire_mobile_storage(
                Path(database),
                owner_id=owner_id,
                factory=factory,
                read_only=kwargs.get("read_only", False),
                must_exist=kwargs.get("must_exist", False),
                immutable=kwargs.get("immutable", False),
            )
            if lease is None:
                lease = _acquire_capture_storage(
                    Path(database),
                    owner_id=owner_id,
                    read_only=kwargs.get("read_only", False),
                )
        except BaseException:
            if outcome is not None:
                outcome.admission_refused = True
            raise
        factory = kwargs.get("factory", sqlite3.Connection)
        capture_lease = type(lease) is _CaptureLease
        mobile_lease = capture_lease and type(lease.scope) is _MobileScope
        if lease is not None and factory is not sqlite3.Connection and not mobile_lease:
            # Custom __new__/__init__ may retain a native handle then raise before
            # the seam receives it. Capture qualifies only the native constructor;
            # ordinary owner factory compatibility remains unchanged below.
            lease.close()
            raise RecoveryRequired("capture_factory_not_qualified")
        if lease is None:
            try:
                lease = acquire_storage(Path(database))
            except BaseException:
                # The underlying resource/preflight function was never entered.
                # Constructor/preflight/connector errors below remain unknown.
                if outcome is not None:
                    outcome.admission_refused = True
                raise
            lease._attach_sqlite(policy, Path(database))
        allocation_started = False
        constructing = True
        try:
            if not isinstance(factory, type) or not issubclass(
                factory, sqlite3.Connection
            ):
                raise RecoveryRequired("connection_factory_not_qualified")

            if mobile_lease:

                class MobileCursor(sqlite3.Cursor):
                    def execute(self, *args, **options):
                        _MobileScope.check(lease.scope)
                        return super().execute(*args, **options)

                    def executemany(self, *args, **options):
                        _MobileScope.check(lease.scope)
                        return super().executemany(*args, **options)

                    def executescript(self, *args, **options):
                        _MobileScope.check(lease.scope)
                        return super().executescript(*args, **options)

            class AdmittedConnection(factory):
                _admission_close_attempted = False

                if capture_lease:

                    def __init__(self, *args, **options):
                        lease.resource_closed = False
                        super().__init__(*args, **options)
                        # Bind the actual native handle before connector-level
                        # post-open validation can reject it.
                        lease.attach(self)

                if mobile_lease:

                    def cursor(self, factory=None):
                        sqlite3.Connection.in_transaction.__get__(self)
                        from tldw_chatbook.DB.base_db import _QuiescentSQLiteCursor

                        _MobileScope.check(lease.scope)
                        if factory not in (
                            None,
                            sqlite3.Cursor,
                            _QuiescentSQLiteCursor,
                        ):
                            raise RecoveryRequired("mobile_cursor_factory_unqualified")

                        return super().cursor(MobileCursor)

                    def execute(self, *args, **options):
                        return self.cursor().execute(*args, **options)

                    def executemany(self, *args, **options):
                        return self.cursor().executemany(*args, **options)

                    def executescript(self, *args, **options):
                        return self.cursor().executescript(*args, **options)

                    def commit(self):
                        _MobileScope.check(lease.scope)
                        return super().commit()

                    def rollback(self):
                        _MobileScope.check(lease.scope)
                        return super().rollback()

                def __new__(cls, *args, **options):
                    nonlocal allocation_started
                    # A custom __new__ can allocate/retain self before raising.
                    allocation_started = True
                    if factory.__new__ is sqlite3.Connection.__new__:
                        return factory.__new__(cls)
                    return factory.__new__(cls, *args, **options)

                def close(self):
                    if capture_lease and lease.resource_close_failed:
                        raise RecoveryRequired("capture_resources_not_retired")
                    self._admission_close_attempted = True
                    try:
                        super().close()
                        # Pooling overrides may leave the native handle alive.
                        sqlite3.Connection.close(self)
                    except BaseException:
                        if hasattr(lease, "resource_close_failed"):
                            lease.resource_close_failed = True
                        raise
                    if capture_lease:
                        lease.native_closed()
                    if not constructing:
                        lease.close()
                        from tldw_chatbook.Backup_Recovery import (
                            storage_admission as storage,
                        )

                        with storage._changed:
                            _ordinary_connections.pop(self, None)
                            participant = getattr(lease, "resource_participant", None)
                            if participant is not None:
                                from tldw_chatbook.Backup_Recovery.participants import (
                                    retired_core_connections,
                                )

                                retired_core_connections.add(self)
                                participant.connections.pop(self, None)
                                lease.resource_participant = None
                            storage._changed.notify_all()

                def __del__(self):
                    # Match sqlite's abandoned-connection retirement, including rollback.
                    # If a custom close fails, retain the fence until process exit.
                    try:
                        if not self._admission_close_attempted:
                            self.close()
                    except BaseException:
                        pass

            kwargs["factory"] = AdmittedConnection
            # Custom constructor callbacks retain their existing raw context.
            # Bypass/capture routes do not receive this ordinary-owner scope.
            scope = (
                _independent_sqlite_helpers()
                if factory is sqlite3.Connection and not capture_lease
                else contextlib.nullcontext()
            )
            connection = None
            try:
                with scope:
                    connection = function(owner_id, database, **kwargs)
            except BaseException as error:
                if type(connection) is AdmittedConnection:
                    try:
                        connection.close()
                    except BaseException:  # noqa: BLE001 - keep the primary refusal/cancellation and uncertain lease.
                        # close() retains the existing uncertain lease on failure.
                        error.add_note("private_sqlite_outer_scope_close_failed")
                    else:
                        # Positive native close permits the existing error path
                        # to release the independently acquired connection lease.
                        allocation_started = False
                raise
            constructing = False
            if getattr(connection, "_admission_close_attempted", False):
                connection._admission_close_attempted = False
            if type(connection) is AdmittedConnection and hasattr(
                lease, "resource_policy"
            ):
                from tldw_chatbook.Backup_Recovery import storage_admission as storage

                with storage._lock:
                    _ordinary_connections[connection] = lease
            if hasattr(lease, "attach"):
                lease.attach(connection)
            return connection
        except BaseException:
            constructing = False
            if capture_lease and lease.resource_closed:
                lease.close()
            elif allocation_started and hasattr(lease, "resource_close_failed"):
                # No constructor-time close proves final retirement: a factory
                # may subsequently reinitialize self, retain it and then raise.
                # Ambiguous default-init errors also conservatively need restart.
                lease.resource_close_failed = True
            else:
                lease.close()
            raise

    return admitted


def _windows_descriptor_snapshot(descriptor: int, before: os.stat_result) -> bytearray:
    """Copy a frozen main database from its held descriptor, never its pathname.

    The existing profile-artifact ceiling also bounds this Windows-only reader.
    Deserialization temporarily holds roughly two copies (up to 1152 MiB at the
    576 MiB ceiling); larger sources fail before allocating. As with immutable
    POSIX reads, the caller owns exclusion and validation of any WAL sidecars.
    """
    from tldw_chatbook.TTS.profile_migration_journal import (
        MAX_PROFILE_MIGRATION_ARTIFACT_BYTES,
    )

    if not 100 <= before.st_size <= MAX_PROFILE_MIGRATION_ARTIFACT_BYTES:
        raise ValueError("descriptor_snapshot_limit")
    offset = os.lseek(descriptor, 0, os.SEEK_CUR)
    data = bytearray()
    try:
        os.lseek(descriptor, 0, os.SEEK_SET)
        while len(data) < before.st_size:
            chunk = os.read(descriptor, min(1024 * 1024, before.st_size - len(data)))
            if not chunk:
                raise ValueError("descriptor_snapshot_changed")
            data.extend(chunk)
        after = os.fstat(descriptor)
        fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
        if any(getattr(before, key) != getattr(after, key) for key in fields):
            raise ValueError("descriptor_snapshot_changed")
    finally:
        os.lseek(descriptor, offset, os.SEEK_SET)
    if data[:16] != b"SQLite format 3\x00":
        raise ValueError("descriptor_snapshot_invalid")
    # deserialize cannot open a WAL-mode image. This immutable main-file view
    # deliberately ignores WAL, exactly like the existing immutable=1 route;
    # change only the in-memory header, never the source or its sidecars.
    if data[18:20] == b"\x02\x02":
        data[18:20] = b"\x01\x01"
    return data


class _ReadonlyDescriptorMixin:
    """Keep SQL query-only even when an installed validator adds an authorizer."""

    def set_authorizer(self, callback):
        def authorize(action, first, second, database, source):
            if (
                action == sqlite3.SQLITE_PRAGMA
                and first.lower() == "query_only"
                and second is not None
                and second.lower() not in {"1", "on", "true", "yes"}
            ):
                return sqlite3.SQLITE_DENY
            return (
                sqlite3.SQLITE_OK
                if callback is None
                else callback(action, first, second, database, source)
            )

        super().set_authorizer(authorize)


@_with_storage_admission
def _connect_registered_sqlite(
    owner_id: str,
    database: str | os.PathLike[str],
    *,
    read_only: bool = False,
    must_exist: bool = False,
    immutable: bool = False,
    expected_identity: os.stat_result | FileIdentity | None = None,
    _verified_descriptor_fd: int | None = None,
    _descriptor_outcome: _SQLiteDescriptorOutcome | None = None,

    operation_deadline: float | None = None,
    reservation: HelperReservation | None = None,
    **kwargs: Any,
) -> sqlite3.Connection:
    if "uri" in kwargs:
        raise ValueError("The SQLite uri option is owned by the private seam")
    if immutable and not read_only:
        raise ValueError("Immutable SQLite connections must be read-only")
    if expected_identity is not None and not isinstance(
        expected_identity,
        (os.stat_result, FileIdentity),
    ):
        raise TypeError("expected_identity must be an os.stat_result")
    policy = _validated_owner_policy(owner_id)
    if _verified_descriptor_fd is not None:
        if not read_only or not immutable or not must_exist:
            raise ValueError("Descriptor SQLite views are immutable read-only")
        if SQLiteTargetKind.READ_ONLY_URI not in policy.allowed_target_kinds:
            raise ValueError("SQLite owner does not allow descriptor reads")
        opened = os.fstat(_verified_descriptor_fd)
        if (
            not stat.S_ISREG(opened.st_mode)
            or opened.st_uid != os.geteuid()
            or stat.S_IMODE(opened.st_mode) != 0o600
            or opened.st_nlink != 1
        ):
            raise ValueError("SQLite descriptor must be a regular file")
        if (
            _descriptor_outcome is not None
            and type(_descriptor_outcome) is not _SQLiteDescriptorOutcome
        ):
            raise TypeError("invalid_descriptor_outcome")
        if os.name == "nt":
            snapshot = _windows_descriptor_snapshot(_verified_descriptor_fd, opened)
            factory = kwargs.get("factory", sqlite3.Connection)
            if not isinstance(factory, type) or not issubclass(
                factory, sqlite3.Connection
            ):
                raise ValueError("descriptor_snapshot_requires_connection_factory")

            class WindowsDescriptorConnection(_ReadonlyDescriptorMixin, factory):
                pass

            if _descriptor_outcome is not None:
                _descriptor_outcome.connection_pending = True
            connection = _SQLITE_CONNECT(
                ":memory:", **{**kwargs, "factory": WindowsDescriptorConnection}
            )
            if _descriptor_outcome is not None:
                _descriptor_outcome.connection = connection
                _descriptor_outcome.connection_pending = False
            try:
                connection.deserialize(snapshot)
                connection.execute("PRAGMA query_only = ON")
                connection.set_authorizer(None)
                connection.execute("SELECT count(*) FROM sqlite_schema").fetchone()
            except BaseException:
                if _descriptor_outcome is not None:
                    _descriptor_outcome.connection_close_attempted = True
                connection.close()
                # A factory override may return without closing native SQLite.
                sqlite3.Connection.close(connection)
                if _descriptor_outcome is not None:
                    _descriptor_outcome.connection_closed = True
                raise
            return connection
        if _descriptor_outcome is not None:
            if type(_descriptor_outcome) is not _SQLiteDescriptorOutcome:
                raise TypeError("invalid_descriptor_outcome")
            _descriptor_outcome.connection_pending = True
        connection = _SQLITE_CONNECT(
            f"file:/dev/fd/{_verified_descriptor_fd}?mode=ro&immutable=1",
            uri=True,
            **kwargs,
        )
        if _descriptor_outcome is not None:
            _descriptor_outcome.connection = connection
            _descriptor_outcome.connection_pending = False
        return connection
    raw, target_kind = _classify_target(database, read_only=read_only)
    if target_kind is SQLiteTargetKind.MEMORY and must_exist:
        raise ValueError("must_exist is only valid for file-backed SQLite")
    if target_kind not in policy.allowed_target_kinds:
        if not read_only and policy.allowed_target_kinds == _READ_ONLY_URI:
            raise ValueError(f"SQLite owner {owner_id} is read-only")
        raise ValueError(
            f"SQLite target kind {target_kind.value} is not allowed for {owner_id}"
        )

    connection_target = raw
    use_uri = False
    capture_path = None
    if target_kind is not SQLiteTargetKind.MEMORY:
        selected = lexical_path(raw)
        if read_only and policy.recovery_capture_allowed:
            from tldw_chatbook.Backup_Recovery.storage_admission import (
                _capture_sqlite_target,
                _verify_capture_sqlite_target,
            )

            capture_target = _capture_sqlite_target(owner_id, selected)
            if capture_target is not None:
                verify_expected_named_identity(selected, expected_identity)
                selected = capture_target
                expected_identity = None
            capture_path = selected
        directory_result = verify_trusted_directory(
            selected.parent,
            allow_shared_sticky=False,
        )
        if read_only and policy.recovery_capture_allowed:
            from tldw_chatbook.Backup_Recovery.storage_admission import (
                _preview_sqlite_target,
            )

            preview_target = _preview_sqlite_target(selected)
            if preview_target is not None:
                selected = preview_target
        connection_target = os.fspath(selected)
        if read_only:
            connection_target = _build_read_only_uri(
                selected,
                windows=os.name == "nt",
                immutable=immutable,
            )
            use_uri = True
        elif must_exist:
            connection_target = _build_existing_writable_uri(
                selected,
                windows=os.name == "nt",
            )
            use_uri = True
        if directory_result.status is PrivatePathStatus.UNVERIFIED_PLATFORM:
            _warn_unverified_platform(owner_id)
        deadline = OperationDeadline(operation_deadline)
        from tldw_chatbook.Backup_Recovery.storage_admission import (
            _mobile_private_preparation,
        )

        require_private_mode = _mobile_private_preparation(selected)
        with _helper_operation(1, deadline, reservation) as envelope:
            request = PrepareRequest(
                path=str(selected),
                writable=not read_only,
                create_if_missing=not read_only and not must_exist,
                preserve_source_mode=(
                    read_only
                    and policy.preserve_read_only_source_mode
                    and not require_private_mode
                ),
                require_private_mode=require_private_mode,
            )
            if private_paths._WINDOWS_PLATFORM:
                if require_private_mode:
                    from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired

                    raise RecoveryRequired("mobile_native_preparation_unqualified")
                deadline.remaining(5.0)
                # One checked walk to the folder serves the database and its
                # three sidecar names (TASK-40608); each file is still checked.
                with private_paths._one_artifact_parent(selected):
                    for suffix in ("", *_SIDECAR_SUFFIXES):
                        _prepare_artifact(
                            Path(f"{selected}{suffix}") if suffix else selected,
                            writable=request.writable,
                            create_if_missing=request.create_if_missing and not suffix,
                            optional=bool(suffix),
                            enforce_private_mode=not request.preserve_source_mode,
                        )
            else:
                prepare_in_helper(request, reservation=envelope, deadline=deadline)
            deadline.remaining(5.0)
            verify_expected_named_identity(selected, expected_identity)
            if capture_path is not None:
                _verify_capture_sqlite_target(capture_path)
            if require_private_mode:
                # Preparation cannot turn a foreign generation into SQLite ownership.
                _mobile_private_preparation(selected)
            connection = sqlite3.connect(connection_target, uri=use_uri, **kwargs)
            try:
                if capture_path is not None:
                    _verify_capture_sqlite_target(capture_path)
                return connection
            except BaseException:
                _close_owned_connections((("capture source", connection),))
                raise

    if capture_path is not None:
        _verify_capture_sqlite_target(capture_path)
    connection = sqlite3.connect(connection_target, uri=use_uri, **kwargs)
    verified = False
    try:
        if capture_path is not None:
            _verify_capture_sqlite_target(capture_path)
        verified = True
        return connection
    finally:
        if not verified:
            _close_owned_connections((("capture source", connection),))


def connect_private_sqlite(
    owner_id: str,
    database: str | os.PathLike[str],
    *,
    read_only: bool = False,
    must_exist: bool = False,
    immutable: bool = False,
    expected_identity: os.stat_result | None = None,
    operation_deadline: float | None = None,
    **kwargs: Any,
) -> sqlite3.Connection:
    """Open SQLite after private preparation within an optional monotonic budget.

    The absolute deadline bounds helper admission/IPC, not SQLite's lock timeout.
    The returned connection and any custom factory result remain caller-owned.
    """

    if expected_identity is not None and not isinstance(
        expected_identity, os.stat_result
    ):
        raise TypeError("expected_identity must be an os.stat_result")

    return _connect_registered_sqlite(
        owner_id,
        database,
        read_only=read_only,
        must_exist=must_exist,
        immutable=immutable,
        expected_identity=expected_identity,
        operation_deadline=operation_deadline,
        **kwargs,
    )


def _connect_recovery_candidate(
    candidate: Path, *, writable: bool
) -> sqlite3.Connection:
    return _connect_registered_sqlite(
        "recovery.validation",
        candidate,
        read_only=not writable,
        must_exist=True,
        immutable=not writable,
        isolation_level=None,
        cached_statements=0,
        timeout=0,
    )


@contextlib.contextmanager
def open_recovery_validation(
    owner_id: str,
    candidate: Path,
    *,
    writable: bool,
    with_restrictions: bool = False,
    cancel=None,
    _custody=None,
) -> Iterator[sqlite3.Connection | tuple[sqlite3.Connection, Any]]:
    """Open a disposable candidate with restrictions before any imported query.

    The caller owns staging and must never pass a live destination. This authority
    deliberately does not enroll the candidate as an ordinary profile resource.
    Internal validators may request the original restriction budget alongside
    the connection so catalog inspection and later checks share one deadline.
    """
    from tldw_chatbook.Backup_Recovery.sqlite_validation import (
        _installed_owner,
        _recovery_restriction_scope,
        _restrict_connection,
    )

    _installed_owner(owner_id)
    with contextlib.ExitStack() as resources:
        if _custody is None:
            connection = resources.enter_context(
                contextlib.closing(
                    _connect_recovery_candidate(candidate, writable=writable)
                )
            )
        else:
            if writable:
                raise ValueError("captured_validation_is_read_only")
            from tldw_chatbook.Backup_Recovery.archive_reader import _regular
            from tldw_chatbook.Backup_Recovery.storage_admission import _CaptureLease

            stream = resources.enter_context(_regular(candidate, _custody=_custody))
            lease = _CaptureLease(_custody.scope)
            lease.descriptor_outcome = _SQLiteDescriptorOutcome()
            resources.callback(lease.retire)
            connection = connect_private_sqlite_descriptor(
                "recovery.validation",
                stream.fileno(),
                _native_outcome=lease.descriptor_outcome,
                isolation_level=None,
                cached_statements=0,
                timeout=0,
            )
            lease.attach(connection)
        restrictions = _restrict_connection(connection, cancel)
        restrictions.capture_scope = None if _custody is None else _custody.scope
        restrictions.capture_stream = None if _custody is None else stream
        with _recovery_restriction_scope(connection, restrictions):
            yield (connection, restrictions) if with_restrictions else connection


_ORIGINAL_DESCRIPTOR_CONNECTOR = _connect_registered_sqlite

def connect_private_sqlite_descriptor(
    owner_id: str,
    file_fd: int,
    _native_outcome: _SQLiteDescriptorOutcome | None = None,
    **kwargs: Any,
) -> sqlite3.Connection:
    """Open an immutable SQLite view bound to an already verified descriptor."""

    if _native_outcome is not None:
        if (
            type(_native_outcome) is not _SQLiteDescriptorOutcome
            or _native_outcome.entered
        ):
            raise TypeError("invalid_descriptor_outcome")
        _native_outcome.entered = True
    policy = _validated_owner_policy(owner_id)
    if SQLiteTargetKind.READ_ONLY_URI not in policy.allowed_target_kinds:
        raise ValueError("SQLite owner does not allow descriptor reads")
    opened = os.fstat(file_fd)
    if (
        not stat.S_ISREG(opened.st_mode)
        or opened.st_uid != os.geteuid()
        or stat.S_IMODE(opened.st_mode) != 0o600
        or opened.st_nlink != 1
    ):
        raise ValueError("SQLite descriptor must be a regular file")
    # Closing even a duplicate POSIX fd releases this process's SQLite locks.
    # Borrow the owner's pin there; Windows retains its native duplicate outcome.
    duplicate = file_fd
    owns_duplicate = os.name == "nt"
    if owns_duplicate:
        duplicate_primitive = os.dup
        if _native_outcome is not None:
            _native_outcome.duplicate_pending = True
        try:
            duplicate = duplicate_primitive(file_fd)
        except OSError:
            if (
                _native_outcome is not None
                and duplicate_primitive is _ORIGINAL_DESCRIPTOR_DUP
            ):
                _native_outcome.duplicate_pending = False
            raise
        if _native_outcome is not None:
            _native_outcome.duplicate = duplicate
            _native_outcome.duplicate_pending = False
    connector = _connect_registered_sqlite
    if _native_outcome is not None:
        _native_outcome.connector_pending = True
    try:
        connection = connector(
            owner_id,
            ":memory:",
            read_only=True,
            must_exist=True,
            immutable=True,
            _verified_descriptor_fd=duplicate,
            _descriptor_outcome=_native_outcome,
            **kwargs,
        )
        if _native_outcome is not None:
            _native_outcome.connector_pending = False
        return connection
    except BaseException as error:
        if _native_outcome is not None:
            _native_outcome.errors.append(error)
            if (
                connector is _ORIGINAL_DESCRIPTOR_CONNECTOR
                and not _native_outcome.connection_pending
                and (
                    _native_outcome.connection is None
                    or _native_outcome.connection_closed
                )
            ):
                _native_outcome.connector_pending = False
        raise
    finally:
        if owns_duplicate:
            if _native_outcome is not None:
                _native_outcome.duplicate_close_attempted = True
            try:
                os.close(duplicate)
            except BaseException as error:
                if _native_outcome is not None:
                    _native_outcome.errors.append(error)
                raise
            if _native_outcome is not None:
                _native_outcome.duplicate_closed = True


@dataclass(slots=True)
class _PinnedSQLiteSource:
    selected: Path
    identity: os.stat_result | FileIdentity | None = None
    parent_fd: int = -1
    file_fd: int = -1
    enforce_private_mode: bool = True
    lease: HelperLease | None = None
    attempted: set[str] = field(default_factory=set)
    cleanup_errors: list[BaseException] = field(default_factory=list)
    native_close: Callable[[int], None] | None = field(default=None, repr=False)

    def close(self) -> None:
        if self.lease is not None:
            self.lease.close()
            self.lease = None
        # Each returned descriptor is attempted once, even when its sibling fails.
        # An error after close is still uncertainty: never retry a recycled number.
        for role in ("file_fd", "parent_fd"):
            descriptor = getattr(self, role)
            if descriptor < 0 or role in self.attempted:
                continue
            self.attempted.add(role)
            try:
                (self.native_close or os.close)(descriptor)
            except BaseException as error:
                self.cleanup_errors.append(error)
            else:
                setattr(self, role, -1)
        if self.cleanup_errors:
            raise next(
                (e for e in self.cleanup_errors if not isinstance(e, Exception)),
                self.cleanup_errors[0],
            )


class _SQLiteSourcePinJob:
    """Retain one checked source pin under existing ordinary/capture ownership."""

    def __init__(self, owner_id: str, selected: Path, private_mode: bool) -> None:
        from tldw_chatbook.Backup_Recovery import storage_admission as storage

        self.storage = storage
        self.owner_id = owner_id
        self.source = _PinnedSQLiteSource(selected, enforce_private_mode=private_mode)
        self.pid = os.getpid()
        self.thread = storage.threading.current_thread()
        self.leases = []
        self.capture_lease = None
        self.preflight_descriptors = []
        self.preflight_body_errors = []
        self.traversal_failures = {}
        self.traversal_descriptors = []
        self.allocation_pending = False
        self.allocation_failures = []
        self.body_error = None
        self.cleanup_errors = []
        self.active = True
        self.source.native_close = self.close_final
        with storage._changed:
            storage._raw_operations.add(self)
            storage._changed.notify_all()

    def admit(self) -> None:
        lease = self.storage._acquire_capture_storage(
            self.source.selected, owner_id=self.owner_id, read_only=True
        )
        if lease is not None:
            self.capture_lease = lease
            # Failed job retirement must precede removal of its validating lease.
            lease.scope.resources.insert(lease.scope.resources.index(lease), self)
            return
        for selected in (self.source.selected, self.source.selected.parent):
            self.check()
            self.leases.append(self.storage.acquire_storage(selected))
            self.check()

    def check(self) -> None:
        if (
            os.getpid() != self.pid
            or self.storage.threading.current_thread() is not self.thread
        ):
            raise RuntimeError("sqlite_pin_execution_changed")
        if self.capture_lease is not None:
            self.capture_lease.scope.check()
        else:
            # An ordinary helper cannot borrow an inherited source callback grant.
            with self.storage._lock:
                if self.storage._pause is not None:
                    from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired

                    raise RecoveryRequired("storage_locally_paused")

    def open_traversal(self, *args, **kwargs) -> int:
        self.check()
        self.allocation_pending = True
        outcome = private_paths._NativeOpenOutcome()
        try:
            descriptor = private_paths._native_open(*args, _outcome=outcome, **kwargs)
        except BaseException as error:
            if outcome.descriptor is not None:
                self.traversal_descriptors.append([outcome.descriptor, None, False])
                self.allocation_pending = False
            elif outcome.rejected:
                self.allocation_pending = False
            else:
                self.allocation_failures.append(error)
            raise
        self.traversal_descriptors.append([descriptor, None, False])
        self.allocation_pending = False
        return descriptor

    def close_final(self, descriptor: int) -> None:
        if any(r[0] == descriptor and not r[2] for r in self.traversal_descriptors):
            self.close_traversal(descriptor)
        else:
            os.close(descriptor)

    def close_traversal(self, descriptor: int) -> None:
        # Preserve the helper's existing raw/visual attribution at this close edge.
        if descriptor in self.traversal_failures:
            raise self.traversal_failures[descriptor]
        record = next(
            (
                r
                for r in reversed(self.traversal_descriptors)
                if r[0] == descriptor and not r[2]
            ),
            None,
        )
        if record is None:
            record = [descriptor, None, False]
            self.traversal_descriptors.append(record)
        try:
            info = os.fstat(descriptor)
            record[1] = (info.st_dev, info.st_ino)
        except BaseException as error:
            self.cleanup_errors.append(error)
        try:
            private_paths._native_close(descriptor)
        except BaseException as error:
            self.traversal_failures[descriptor] = error
            self.cleanup_errors.append(error)
            raise
        else:
            record[2] = True

    def preflight_parent(self, selected: Path, create: bool) -> tuple[int, str]:
        self.check()
        descriptor, leaf = private_paths._open_verified_parent(
            selected,
            missing_leaf_allowed=create,
            _close=self.close_traversal,
            _open=self.open_traversal,
        )
        self.preflight_descriptors.append([descriptor, selected.parent, False, False])
        return descriptor, leaf

    def preflight_file(self, parent_fd: int, leaf: str, **kwargs) -> int:
        parent = next(
            r[1]
            for r in reversed(self.preflight_descriptors)
            if r[0] == parent_fd and not r[3]
        )
        return self.open_file(parent_fd, leaf, parent / leaf, final=False, **kwargs)

    def open_file(
        self, parent_fd: int, leaf: str, selected: Path, *, final: bool, **kwargs
    ) -> int:
        self.check()
        self.allocation_pending = True
        outcome = private_paths._NativeOpenOutcome()
        try:
            descriptor = _open_artifact_fd(parent_fd, leaf, _outcome=outcome, **kwargs)
        except BaseException as error:
            if outcome.descriptor is not None:
                self.record_file(outcome.descriptor, selected, final=final)
                self.allocation_pending = False
            elif outcome.rejected:
                self.allocation_pending = False
            else:
                self.allocation_failures.append(error)
            raise
        self.record_file(descriptor, selected, final=final)
        self.allocation_pending = False
        return descriptor

    def record_file(self, descriptor: int, selected: Path, *, final: bool) -> None:
        if final:
            self.source.file_fd = descriptor
        else:
            self.preflight_descriptors.append([descriptor, selected, False, False])

    def close_preflight(self, descriptors: tuple[int, ...]) -> None:
        failures = []
        for descriptor in descriptors:
            if descriptor < 0:
                continue
            record = next(
                r
                for r in reversed(self.preflight_descriptors)
                if r[0] == descriptor and not r[3]
            )
            if record[2]:
                continue
            record[2] = True
            try:
                self.close_final(descriptor)
            except BaseException as error:
                self.cleanup_errors.append(error)
                failures.append(error)
            else:
                record[3] = True
        if failures:
            raise next(
                (e for e in failures if not isinstance(e, Exception)), failures[0]
            )

    def finish(self, body_error: BaseException | None) -> None:
        self.body_error = (
            self.preflight_body_errors[0] if self.preflight_body_errors else body_error
        )
        self.active = False
        try:
            self.close_preflight(
                tuple(r[0] for r in self.preflight_descriptors if not r[2] and not r[3])
            )
        except BaseException as error:
            if not any(error is retained for retained in self.cleanup_errors):
                self.cleanup_errors.append(error)
        try:
            self.source.close()
        except BaseException as error:
            self.cleanup_errors.append(error)
        for descriptor, _identity, retired in tuple(self.traversal_descriptors):
            if not retired and descriptor not in self.traversal_failures:
                try:
                    self.close_traversal(descriptor)
                except BaseException:
                    pass  # Original native failure is retained by the observer.
        if (
            not self.allocation_pending
            and not self.allocation_failures
            and not self.cleanup_errors
        ):
            self.retire()
        if self.cleanup_errors:
            selected = next(
                (e for e in self.cleanup_errors if not isinstance(e, Exception)),
                self.cleanup_errors[0],
            )
            if body_error is not None and not isinstance(body_error, Exception):
                raise body_error from selected
            raise selected from body_error

    def retire(self) -> None:
        if (
            self.active
            or self.allocation_pending
            or self.allocation_failures
            or self.cleanup_errors
            or self.source.lease is not None
            or self.source.file_fd >= 0
            or self.source.parent_fd >= 0
            or any(not r[3] for r in self.preflight_descriptors)
            or any(not r[2] for r in self.traversal_descriptors)
        ):
            from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired

            raise RecoveryRequired("sqlite_pin_resources_not_retired")
        for lease in tuple(self.leases):
            try:
                lease.close()
            except BaseException as error:
                self.cleanup_errors.append(error)
                raise
            self.leases.remove(lease)
        if self.capture_lease is not None:
            scope = self.capture_lease.scope
            self.capture_lease.close()
            if self in scope.resources:
                scope.resources.remove(self)
        with self.storage._changed:
            self.storage._raw_operations.discard(self)
            self.storage._changed.notify_all()


def _validate_backup_owner(
    owner_id: str,
    *,
    required_kinds: frozenset[SQLiteTargetKind],
) -> SQLiteOwnerPolicy:
    policy = _validated_owner_policy(owner_id)
    if not policy.centralized_backup_allowed:
        raise ValueError(f"SQLite owner {owner_id} does not allow centralized backup")
    missing = required_kinds - policy.allowed_target_kinds
    if missing:
        kinds = ", ".join(sorted(kind.value for kind in missing))
        raise ValueError(f"SQLite backup owner {owner_id} does not allow {kinds}")
    return policy


def _source_selection(
    database: str | os.PathLike[str],
    *,
    allow_memory: bool,
) -> tuple[str, Path | None]:
    raw = os.fspath(database)
    if not isinstance(raw, str):
        raise TypeError("SQLite paths must be text paths")
    if "\x00" in raw:
        raise ValueError("Path must not contain NUL")
    if raw.startswith("file:"):
        raise ValueError("Caller-supplied file: SQLite URIs are not supported")
    if raw == ":memory:":
        if not allow_memory:
            raise ValueError("A file-backed SQLite source is required")
        return raw, None
    return raw, lexical_path(raw)


def _prepare_source_artifacts(
    owner_id: str,
    selected: Path,
    *,
    enforce_private_mode: bool,
    _pin_job: _SQLiteSourcePinJob | None = None,
) -> None:
    directory_result = verify_trusted_directory(
        selected.parent,
        allow_shared_sticky=False,
        **(
            {"_close": _pin_job.close_traversal, "_open": _pin_job.open_traversal}
            if _pin_job is not None
            else {}
        ),
    )
    _prepare_artifact(
        selected,
        writable=False,
        create_if_missing=False,
        enforce_private_mode=enforce_private_mode,
        _pin_job=_pin_job,
    )
    for suffix in _SIDECAR_SUFFIXES:
        _prepare_artifact(
            Path(f"{selected}{suffix}"),
            writable=False,
            create_if_missing=False,
            optional=True,
            enforce_private_mode=enforce_private_mode,
            _pin_job=_pin_job,
        )
    if directory_result.status is PrivatePathStatus.UNVERIFIED_PLATFORM:
        _warn_unverified_platform(owner_id)


def _source_postcondition_holds(source: _PinnedSQLiteSource) -> bool:
    if source.file_fd < 0:
        try:
            named = os.stat(source.selected, follow_symlinks=False)
        except OSError:
            return False
        if private_paths._WINDOWS_PLATFORM:
            return (
                private_paths._same_identity(named, source.identity)
                and stat.S_ISREG(named.st_mode)
                and named.st_nlink == 1
            )
        return (
            private_paths._same_identity(named, source.identity)
            and private_paths._classify_private_file_stat(
                named,
                expected_uid=os.geteuid(),
            )
            is None
        )
    try:
        opened = os.fstat(source.file_fd)
        named = os.stat(
            source.selected.name,
            dir_fd=source.parent_fd,
            follow_symlinks=False,
        )
    except OSError:
        return False
    return (
        private_paths._same_identity(opened, source.identity)
        and private_paths._same_identity(named, source.identity)
        and private_paths._classify_private_file_stat(
            opened,
            expected_uid=os.geteuid(),
        )
        is None
        and private_paths._classify_private_file_stat(
            named,
            expected_uid=os.geteuid(),
        )
        is None
        and (
            not source.enforce_private_mode
            or stat.S_IMODE(opened.st_mode) == _PRIVATE_FILE_MODE
        )
    )


def _reverify_source(source: _PinnedSQLiteSource, *, deadline: OperationDeadline | None = None) -> None:
    if source.lease is not None:
        deadline = deadline or OperationDeadline(None)
        result = _helper_result(source.selected, source.lease.request("recheck_source", deadline=deadline))
        if not source.identity.same_inode(result.main_identity):
            raise _failure(source.selected, PrivatePathStatus.OPERATION_FAILED, "private_sqlite_source_identity_changed")
        return
    if not _source_postcondition_holds(source):
        raise _failure(
            source.selected,
            PrivatePathStatus.OPERATION_FAILED,
            "private_sqlite_source_identity_changed",
        )


@contextlib.contextmanager
def _pin_sqlite_source(
    owner_id: str,
    database: str | os.PathLike[str],
    *,
    allow_memory: bool,
    reservation: HelperReservation,
    deadline: OperationDeadline,
) -> Iterator[_PinnedSQLiteSource | None]:
    _raw, selected = _source_selection(database, allow_memory=allow_memory)
    if selected is None:
        yield None
        return

    policy = _validated_owner_policy(owner_id)
    enforce_private_mode = not policy.preserve_read_only_source_mode
    job = _SQLiteSourcePinJob(owner_id, selected, enforce_private_mode)
    source = job.source
    body_error = None
    try:
        job.admit()
        if not private_paths._WINDOWS_PLATFORM:
            job.check()
            source.lease = HelperLease.start(
                PrepareRequest(str(selected), False, False, not enforce_private_mode),
                operation="pin_source", reservation=reservation, deadline=deadline,
            )
            result = _helper_result(selected, source.lease.initial_response)
            source.identity = result.main_identity
            _reverify_source(source, deadline=deadline)
            yield source
            return
        _prepare_source_artifacts(
            owner_id,
            selected,
            enforce_private_mode=enforce_private_mode,
            _pin_job=job,
        )
        if private_paths._posix_guards_available():
            job.check()
            source.parent_fd, leaf = private_paths._open_verified_parent(
                selected,
                missing_leaf_allowed=False,
                _close=job.close_traversal,
                _open=job.open_traversal,
            )
            job.allocation_pending = False
            job.open_file(
                source.parent_fd,
                leaf,
                selected,
                final=True,
                writable=False,
                create=False,
            )
            source.identity = os.fstat(source.file_fd)
        else:
            source.identity = os.stat(selected, follow_symlinks=False)
        _reverify_source(source)
        yield source
    except BaseException as error:
        body_error = error
        raise
    finally:
        job.finish(body_error)


def _private_destination(database: str | os.PathLike[str]) -> Path:
    raw, kind = _classify_target(database, read_only=False)
    if kind is not SQLiteTargetKind.PRIVATE_FILE:
        raise ValueError("A file-backed private SQLite destination is required")
    return lexical_path(raw)


def _existing_entry_stat(selected: Path) -> os.stat_result | None:
    try:
        return os.stat(selected, follow_symlinks=False)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise _path_error_from_oserror(selected, exc) from None


def _reject_unsafe_or_aliased_destination(
    source: _PinnedSQLiteSource | None,
    destination: Path,
) -> None:
    if source is not None and source.selected == destination:
        raise ValueError("SQLite source and destination cannot be the same path")
    destination_stat = _existing_entry_stat(destination)
    if destination_stat is None:
        return
    rejected = (
        (
            None
            if stat.S_ISREG(destination_stat.st_mode) and destination_stat.st_nlink == 1
            else PrivatePathStatus.LINK_OR_NON_REGULAR
        )
        if private_paths._WINDOWS_PLATFORM
        else private_paths._classify_private_file_stat(
            destination_stat,
            expected_uid=os.geteuid(),
        )
    )
    if rejected is not None:
        raise _failure(destination, rejected, "unsafe_sqlite_backup_target")
    source_identity = (
        source.identity if source is not None and isinstance(source.identity, FileIdentity)
        else FileIdentity.from_stat(source.identity) if source is not None else None
    )
    if source_identity is not None and source_identity.same_inode(FileIdentity.from_stat(destination_stat)):
        raise ValueError("SQLite source and destination cannot be the same file")


def _reject_path_pair_alias(left: Path, right: Path) -> None:
    if left == right:
        raise ValueError("SQLite backup paths cannot be the same")
    left_stat = _existing_entry_stat(left)
    right_stat = _existing_entry_stat(right)
    if (
        left_stat is not None
        and right_stat is not None
        and private_paths._same_identity(left_stat, right_stat)
    ):
        raise ValueError("SQLite backup paths cannot reference the same file")


def _restore_busy(_exc: BaseException) -> SQLiteRestoreBusyError:
    return SQLiteRestoreBusyError(
        "Close database users and retry; if Chatbook already opened this "
        "database, live restore is unavailable in this session and requires "
        "offline maintenance."
    )


def _close_owned_connections(
    connections: tuple[tuple[str, sqlite3.Connection | None], ...],
) -> None:
    for label, connection in connections:
        if connection is None:
            continue
        try:
            connection.close()
        except Exception as exc:
            try:
                warnings.warn(
                    f"SQLite {label} close failed: {exc}",
                    RuntimeWarning,
                    stacklevel=3,
                )
            except Exception:
                pass


def _guard_destination(
    destination: sqlite3.Connection,
    *,
    restore: bool,
) -> str:
    journal_mode = ""
    changed_wal_to_delete = False
    try:
        destination.execute("PRAGMA busy_timeout = 0")
        row = destination.execute("PRAGMA journal_mode").fetchone()
        journal_mode = str(row[0]).lower() if row else ""
        if restore and journal_mode not in {"delete", "wal"}:
            raise ValueError(
                f"Live restore does not support {journal_mode or 'unknown'} "
                "journal mode"
            )
        locking_row = destination.execute("PRAGMA locking_mode = EXCLUSIVE").fetchone()
        if not locking_row or str(locking_row[0]).lower() != "exclusive":
            raise sqlite3.OperationalError("SQLite refused exclusive locking mode")
        if journal_mode == "wal":
            mode_row = destination.execute("PRAGMA journal_mode = DELETE").fetchone()
            if not mode_row or str(mode_row[0]).lower() != "delete":
                raise sqlite3.OperationalError(
                    "SQLite refused the DELETE journal quiescence probe"
                )
            changed_wal_to_delete = True
        destination.execute("BEGIN EXCLUSIVE")
        destination.rollback()
        return journal_mode
    except sqlite3.OperationalError as exc:
        if changed_wal_to_delete:
            try:
                mode_row = destination.execute("PRAGMA journal_mode = WAL").fetchone()
                if not mode_row or str(mode_row[0]).lower() != "wal":
                    raise sqlite3.OperationalError(
                        "SQLite refused to roll back the journal-mode probe"
                    )
            except sqlite3.OperationalError as recovery_exc:
                if restore:
                    raise _restore_busy(recovery_exc) from recovery_exc
                raise
        if restore:
            raise _restore_busy(exc) from exc
        raise


def _restore_destination_mode(
    destination: sqlite3.Connection,
    journal_mode: str,
    *,
    restore: bool,
) -> None:
    if journal_mode not in {"delete", "wal"}:
        raise ValueError(f"Cannot restore unsupported SQLite mode {journal_mode!r}")
    try:
        row = destination.execute(
            f"PRAGMA journal_mode = {journal_mode.upper()}"
        ).fetchone()
        if not row or str(row[0]).lower() != journal_mode:
            raise sqlite3.OperationalError(
                f"SQLite refused to restore {journal_mode.upper()} mode"
            )
    except sqlite3.OperationalError as exc:
        if restore:
            raise _restore_busy(exc) from exc
        raise


def _backup_pages(
    source: sqlite3.Connection,
    destination: sqlite3.Connection,
    *,
    restore: bool,
    progress_guard: Callable[[], None] | None = None,
    pages: int = 1,
) -> None:
    def abort_busy(status: int, _remaining: int, _total: int) -> None:
        if status in {sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED}:
            error = sqlite3.OperationalError(
                "SQLite backup could not acquire the required lock"
            )
            if restore:
                raise _restore_busy(error) from error
            raise error
        if progress_guard is not None:
            progress_guard()

    source.backup(
        destination,
        pages=pages,
        progress=abort_busy,
        sleep=0.0,
    )


def _raise_private_destination_failure(error: BaseException) -> None:
    if not isinstance(error, Exception):
        raise error
    raise SQLitePrivateDestinationError() from None


def _profile_destination_connection(
    destination: ProfileMigrationBoundaryDestination,
) -> sqlite3.Connection:
    connection = object.__getattribute__(
        destination,
        "_ProfileMigrationBoundaryDestination__connection",
    )
    if connection is None:
        raise SQLitePrivateDestinationError()
    return connection


def _unattached_database_rows(
    rows: list[sqlite3.Row | tuple[object, ...]],
) -> tuple[object, ...] | None:
    main_rows = [row for row in rows if len(row) >= 3 and row[1] == "main"]
    if len(main_rows) != 1 or any(
        len(row) < 3
        or row[1] not in {"main", "temp"}
        or (row[1] == "temp" and row[2] not in {"", None})
        for row in rows
    ):
        return None
    return tuple(main_rows[0])


def _profile_destination_sidecars_absent(parent_fd: int, leaf: str) -> bool:
    for suffix in _SIDECAR_SUFFIXES:
        try:
            os.stat(
                f"{leaf}{suffix}",
                dir_fd=parent_fd,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            continue
        return False
    return True


def _profile_destination_namespace_holds(
    destination: ProfileMigrationBoundaryDestination,
    parent_fd: int,
    file_fd: int,
    leaf: str,
) -> bool:
    return (
        private_paths._same_identity(
            os.fstat(parent_fd),
            object.__getattribute__(
                destination,
                "_ProfileMigrationBoundaryDestination__parent_identity",
            ),
        )
        and _artifact_postcondition_holds(
            file_fd,
            parent_fd,
            leaf,
            expected_identity=object.__getattribute__(
                destination,
                "_ProfileMigrationBoundaryDestination__file_identity",
            ),
            selected=cast(
                Path,
                object.__getattribute__(
                    destination,
                    "_ProfileMigrationBoundaryDestination__path",
                ),
            ),
        )
        and _profile_destination_sidecars_absent(parent_fd, leaf)
    )


def _verify_profile_migration_destination(
    destination: ProfileMigrationBoundaryDestination,
    *,
    require_empty: bool,
) -> sqlite3.Connection:
    if (
        type(destination) is not ProfileMigrationBoundaryDestination
        or object.__getattribute__(
            destination,
            "_ProfileMigrationBoundaryDestination__thread_id",
        )
        != get_ident()
        or object.__getattribute__(
            destination,
            "_ProfileMigrationBoundaryDestination__state",
        )
        != "open"
    ):
        raise SQLitePrivateDestinationError()
    selected = cast(
        Path,
        object.__getattribute__(
            destination,
            "_ProfileMigrationBoundaryDestination__path",
        ),
    )
    parent_result = verify_trusted_directory(
        selected.parent,
        allow_shared_sticky=False,
    )
    if parent_result.status is PrivatePathStatus.UNVERIFIED_PLATFORM:
        raise SQLitePrivateDestinationError()
    parent_stat = os.stat(selected.parent, follow_symlinks=False)
    file_stat = os.stat(selected, follow_symlinks=False)
    if (
        not private_paths._same_identity(
            parent_stat,
            object.__getattribute__(
                destination,
                "_ProfileMigrationBoundaryDestination__parent_identity",
            ),
        )
        or parent_stat.st_uid != os.geteuid()
        or stat.S_IMODE(parent_stat.st_mode) != 0o700
        or not private_paths._same_identity(
            file_stat,
            object.__getattribute__(
                destination,
                "_ProfileMigrationBoundaryDestination__file_identity",
            ),
        )
        or private_paths._classify_private_file_stat(
            file_stat,
            expected_uid=os.geteuid(),
        )
        is not None
        or stat.S_IMODE(file_stat.st_mode) != _PRIVATE_FILE_MODE
    ):
        raise SQLitePrivateDestinationError()
    connection = _profile_destination_connection(destination)
    if connection.in_transaction:
        raise SQLitePrivateDestinationError()
    database_rows = list(connection.execute("PRAGMA database_list"))
    main_row = _unattached_database_rows(database_rows)
    if main_row is None or not main_row[2]:
        raise SQLitePrivateDestinationError()
    opened_path = lexical_path(os.fsdecode(cast(str, main_row[2])))
    verify_trusted_directory(opened_path.parent, allow_shared_sticky=False)
    if not private_paths._same_identity(os.stat(opened_path, follow_symlinks=False), file_stat):
        raise SQLitePrivateDestinationError()
    parent_fd, leaf = private_paths._open_verified_parent(
        selected,
        missing_leaf_allowed=False,
    )
    try:
        if not private_paths._same_identity(
            parent_stat, os.fstat(parent_fd)
        ) or not _profile_destination_sidecars_absent(parent_fd, leaf):
            raise SQLitePrivateDestinationError()
    finally:
        os.close(parent_fd)
    if require_empty:
        version_row = connection.execute("PRAGMA user_version").fetchone()
        objects_row = connection.execute(
            "SELECT COUNT(*) FROM sqlite_schema WHERE name NOT GLOB 'sqlite_*'"
        ).fetchone()
        if (
            version_row is None
            or len(version_row) != 1
            or type(version_row[0]) is not int
            or version_row[0] != 0
            or objects_row is None
            or len(objects_row) != 1
            or type(objects_row[0]) is not int
            or objects_row[0] != 0
        ):
            raise SQLitePrivateDestinationError()
    return connection


def _close_profile_migration_destination(
    destination: ProfileMigrationBoundaryDestination,
) -> None:
    if type(destination) is not ProfileMigrationBoundaryDestination:
        raise SQLitePrivateDestinationError()
    connection = object.__getattribute__(
        destination,
        "_ProfileMigrationBoundaryDestination__connection",
    )
    errors: list[BaseException] = []
    if connection is not None:
        try:
            connection.close()
        except BaseException as close_error:
            errors.append(close_error)
        else:
            object.__setattr__(
                destination,
                "_ProfileMigrationBoundaryDestination__connection",
                None,
            )
    if errors:
        for pending_error in errors:
            if not isinstance(pending_error, Exception):
                raise pending_error
        raise errors[0]
    if (
        object.__getattribute__(
            destination,
            "_ProfileMigrationBoundaryDestination__state",
        )
        == "open"
    ):
        object.__setattr__(
            destination,
            "_ProfileMigrationBoundaryDestination__state",
            "closed",
        )
    for attribute in ("__file_fd", "__parent_fd"):
        private_name = f"_ProfileMigrationBoundaryDestination{attribute}"
        descriptor = cast(int, object.__getattribute__(destination, private_name))
        if descriptor >= 0:
            object.__setattr__(destination, private_name, -1)
            try:
                os.close(descriptor)
            except BaseException as close_error:
                errors.append(close_error)
    for pending_error in errors:
        if not isinstance(pending_error, Exception):
            raise pending_error
    if errors:
        raise errors[0]


def close_profile_migration_destination(
    destination: ProfileMigrationBoundaryDestination,
) -> None:
    """Close and revoke one opaque migration destination."""

    error: BaseException | None = None
    try:
        _close_profile_migration_destination(destination)
    except BaseException as caught:
        error = caught
    if error is not None:
        from tldw_chatbook.TTS.profile_errors import _raise_migration_cleanup_failure

        _raise_migration_cleanup_failure(destination, error)


def discard_profile_migration_destination(
    destination: ProfileMigrationBoundaryDestination,
    *,
    tombstone_key: object,
) -> None:
    """Descriptor-verify and quarantine one unpublished candidate."""

    body_error: BaseException | None = None
    try:
        from tldw_chatbook.TTS.profile_migration_namespace import (
            MigrationTombstoneKey,
            ParentAuthority,
            remove_exact,
        )

        if (
            type(destination) is not ProfileMigrationBoundaryDestination
            or type(tombstone_key) is not MigrationTombstoneKey
            or object.__getattribute__(
                destination,
                "_ProfileMigrationBoundaryDestination__thread_id",
            )
            != get_ident()
        ):
            raise ValueError
        selected = cast(
            Path,
            object.__getattribute__(
                destination,
                "_ProfileMigrationBoundaryDestination__path",
            ),
        )
        parent_fd = cast(
            int,
            object.__getattribute__(
                destination,
                "_ProfileMigrationBoundaryDestination__parent_fd",
            ),
        )
        file_fd = cast(
            int,
            object.__getattribute__(
                destination,
                "_ProfileMigrationBoundaryDestination__file_fd",
            ),
        )
        if (
            parent_fd < 0
            or file_fd < 0
            or not _profile_destination_namespace_holds(
                destination,
                parent_fd,
                file_fd,
                selected.name,
            )
        ):
            raise ValueError
        connection = object.__getattribute__(
            destination,
            "_ProfileMigrationBoundaryDestination__connection",
        )
        if connection is not None:
            connection.close()
            object.__setattr__(
                destination,
                "_ProfileMigrationBoundaryDestination__connection",
                None,
            )
        if not _profile_destination_namespace_holds(
            destination,
            parent_fd,
            file_fd,
            selected.name,
        ):
            raise ValueError
        identity = cast(
            os.stat_result,
            object.__getattribute__(
                destination,
                "_ProfileMigrationBoundaryDestination__file_identity",
            ),
        )
        parent = cast(
            os.stat_result,
            object.__getattribute__(
                destination,
                "_ProfileMigrationBoundaryDestination__parent_identity",
            ),
        )
        if file_fd < 0 or not private_paths._same_identity(os.fstat(file_fd), identity):
            raise ValueError
        remove_exact(
            selected,
            parent_authority=ParentAuthority(parent),
            file_identity=identity,
            tombstone_key=tombstone_key,
        )
        object.__setattr__(
            destination,
            "_ProfileMigrationBoundaryDestination__state",
            "discarded",
        )
    except BaseException as error:
        body_error = error
    close_error: BaseException | None = None
    try:
        _close_profile_migration_destination(destination)
    except BaseException as error:
        close_error = error
    for pending in (body_error, close_error):
        if pending is not None and not isinstance(pending, Exception):
            raise pending
    if body_error is not None or close_error is not None:
        raise SQLitePrivateDestinationError() from None


def open_canonical_profile_migration_destination(
    path: str | os.PathLike[str],
    *,
    schema_version: int,
    tombstone_key: object,
) -> ProfileMigrationBoundaryDestination:
    """Acquire one fixed migration leaf while retaining exact descriptors."""

    error: BaseException | None = None
    connection: sqlite3.Connection | None = None
    parent_fd = -1
    file_fd = -1
    destination: ProfileMigrationBoundaryDestination | None = None
    try:
        if type(schema_version) is not int or not 0 <= schema_version <= 4:
            raise ValueError
        selected = _private_destination(path)
        parent_result = secure_private_directory(
            selected.parent,
            create=False,
            application_owned=True,
        )
        if parent_result.status is PrivatePathStatus.UNVERIFIED_PLATFORM:
            raise ValueError
        from tldw_chatbook.TTS.profile_migration_namespace import (
            MigrationTombstoneKey,
            ParentAuthority,
            open_new_or_reused_private_file,
        )

        if type(tombstone_key) is not MigrationTombstoneKey:
            raise ValueError
        parent_fd, file_fd, file_identity, authority = open_new_or_reused_private_file(
            selected,
            parent_authority=ParentAuthority(os.stat(selected.parent, follow_symlinks=False)),
            tombstone_key=tombstone_key,
        )
        connection = _connect_registered_sqlite(
            _PROFILE_MIGRATION_BOUNDARY_OWNER,
            selected,
            must_exist=True,
            expected_identity=file_identity,
            timeout=0,
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        destination = ProfileMigrationBoundaryDestination(
            _PROFILE_DESTINATION_FACTORY_TOKEN,
            connection=connection,
            file_identity=file_identity,
            file_fd=file_fd,
            parent_identity=authority.identity,
            parent_fd=parent_fd,
            path=selected,
            schema_version=schema_version,
        )
        _verify_profile_migration_destination(destination, require_empty=True)
        connection = None
        parent_fd = -1
        file_fd = -1
    except BaseException as caught:
        error = caught
    if connection is not None:
        try:
            connection.close()
        except BaseException as close_error:
            from tldw_chatbook.TTS.profile_errors import (
                _ProfileMigrationValidationOwner,
                _raise_migration_cleanup_failure,
            )

            retained = _ProfileMigrationValidationOwner(file_fd, parent_fd)
            retained.connection = connection
            _raise_migration_cleanup_failure(retained, error, close_error)
    for descriptor in (file_fd, parent_fd):
        if descriptor >= 0:
            try:
                os.close(descriptor)
            except BaseException as close_error:
                if error is None or not isinstance(close_error, Exception):
                    error = close_error
    if error is not None:
        _raise_private_destination_failure(error)
    assert destination is not None
    return destination


def open_profile_migration_boundary_destination(
    path: str | os.PathLike[str],
    *,
    schema_version: int,
) -> ProfileMigrationBoundaryDestination:
    """Exclusively create one opaque owner-private boundary destination."""

    error: BaseException | None = None
    connection: sqlite3.Connection | None = None
    destination: ProfileMigrationBoundaryDestination | None = None
    try:
        if (
            type(schema_version) is not int
            or schema_version not in _PROFILE_MIGRATION_BOUNDARY_VERSIONS
        ):
            raise ValueError
        selected = _private_destination(path)
        if _existing_entry_stat(selected) is not None:
            raise ValueError
        parent_result = secure_private_directory(
            selected.parent,
            create=False,
            application_owned=True,
        )
        if parent_result.status is PrivatePathStatus.UNVERIFIED_PLATFORM:
            raise ValueError
        parent_identity = os.stat(selected.parent, follow_symlinks=False)
        parent_fd, leaf = private_paths._open_verified_parent(
            selected,
            missing_leaf_allowed=True,
        )
        try:
            if not private_paths._same_identity(
                os.fstat(parent_fd),
                parent_identity,
            ) or not _profile_destination_sidecars_absent(parent_fd, leaf):
                raise ValueError
        finally:
            os.close(parent_fd)
        connection = _connect_registered_sqlite(
            _PROFILE_MIGRATION_BOUNDARY_OWNER,
            selected,
            timeout=0,
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        file_identity = os.stat(selected, follow_symlinks=False)
        destination = ProfileMigrationBoundaryDestination(
            _PROFILE_DESTINATION_FACTORY_TOKEN,
            connection=connection,
            file_identity=file_identity,
            parent_identity=parent_identity,
            path=selected,
            schema_version=schema_version,
        )
        _verify_profile_migration_destination(destination, require_empty=True)
        connection = None
    except BaseException as caught:
        error = caught
    if connection is not None:
        try:
            connection.close()
        except BaseException as close_error:
            if error is None or not isinstance(close_error, Exception):
                error = close_error
    if error is not None:
        _raise_private_destination_failure(error)
    assert destination is not None
    return destination


def _snapshot_connection_to_memory(
    source: sqlite3.Connection,
) -> sqlite3.Connection:
    """Create one isolated in-memory SQLite copy for a migration callback."""

    if not isinstance(source, sqlite3.Connection) or source.in_transaction:
        raise SQLitePrivateDestinationError()
    database_rows = list(source.execute("PRAGMA database_list"))
    if _unattached_database_rows(database_rows) is None:
        raise SQLitePrivateDestinationError()
    snapshot = _connect_registered_sqlite(
        _PROFILE_MIGRATION_BOUNDARY_OWNER,
        ":memory:",
        isolation_level=None,
    )
    try:
        snapshot.row_factory = sqlite3.Row
        snapshot.execute("PRAGMA foreign_keys = ON")
        _backup_pages(source, snapshot, restore=False)
        return snapshot
    except BaseException as primary_error:
        close_error: BaseException | None = None
        try:
            snapshot.close()
        except BaseException as error:
            close_error = error
        for pending_error in (primary_error, close_error):
            if pending_error is not None and not isinstance(pending_error, Exception):
                raise pending_error
        raise primary_error


def _validate_closed_profile_migration_destination(
    destination: ProfileMigrationBoundaryDestination,
    validate: Callable[[sqlite3.Connection], None],
    *,
    file_fd: int,
    parent_fd: int,
) -> None:
    from tldw_chatbook.TTS.profile_errors import _ProfileMigrationValidationOwner

    owner = _ProfileMigrationValidationOwner(file_fd, parent_fd)
    selected = cast(
        Path,
        object.__getattribute__(
            destination,
            "_ProfileMigrationBoundaryDestination__path",
        ),
    )
    connection: sqlite3.Connection | None = None
    body_error: BaseException | None = None
    try:
        connection = _connect_registered_sqlite(
            _PROFILE_MIGRATION_BOUNDARY_OWNER,
            selected,
            read_only=True,
            must_exist=True,
            immutable=True,
            isolation_level=None,
        )
        owner.connection = connection
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA query_only = ON")
        validate(connection)
    except BaseException as error:
        body_error = error
    owner.close_sqlite(body_error)
    if body_error is not None:
        raise body_error


def backup_profile_migration_boundary(
    source: sqlite3.Connection,
    destination: ProfileMigrationBoundaryDestination,
    *,
    schema_version: int,
    validate: Callable[[sqlite3.Connection], None],
) -> None:
    """Back up one isolated boundary into its exact private destination."""

    from tldw_chatbook.TTS.profile_errors import (
        _migration_cleanup_owner,
        _raise_migration_cleanup_failure,
    )

    body_error: BaseException | None = None
    close_error: BaseException | None = None
    connection: sqlite3.Connection | None = None
    try:
        if (
            type(destination) is not ProfileMigrationBoundaryDestination
            or type(schema_version) is not int
            or schema_version
            != object.__getattribute__(
                destination,
                "_ProfileMigrationBoundaryDestination__schema_version",
            )
            or not callable(validate)
        ):
            raise ValueError
        connection = _verify_profile_migration_destination(
            destination,
            require_empty=True,
        )
        _backup_pages(source, connection, restore=False)
        _verify_profile_migration_destination(destination, require_empty=False)
        validate(connection)
        checkpoint = connection.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        if checkpoint is None or len(checkpoint) != 3 or checkpoint[0] != 0:
            raise sqlite3.OperationalError
        journal_mode = connection.execute("PRAGMA journal_mode = DELETE").fetchone()
        if journal_mode is None or str(journal_mode[0]).lower() != "delete":
            raise sqlite3.OperationalError
        _verify_profile_migration_destination(destination, require_empty=False)
    except BaseException as caught:
        body_error = caught
    if connection is not None:
        try:
            connection.close()
            object.__setattr__(
                destination,
                "_ProfileMigrationBoundaryDestination__connection",
                None,
            )
        except BaseException as caught:
            close_error = caught
    if close_error is not None:
        _raise_migration_cleanup_failure(destination, body_error, close_error)
    if body_error is None and close_error is None:
        try:
            selected = cast(
                Path,
                object.__getattribute__(
                    destination,
                    "_ProfileMigrationBoundaryDestination__path",
                ),
            )
            parent_fd, leaf = private_paths._open_verified_parent(
                selected,
                missing_leaf_allowed=False,
            )
            file_fd = -1
            try:
                file_fd = _open_artifact_fd(
                    parent_fd,
                    leaf,
                    writable=False,
                    create=False,
                )
                if not _profile_destination_namespace_holds(
                    destination,
                    parent_fd,
                    file_fd,
                    leaf,
                ):
                    raise SQLitePrivateDestinationError()
                os.fsync(file_fd)
                os.fsync(parent_fd)
                if not _profile_destination_namespace_holds(
                    destination,
                    parent_fd,
                    file_fd,
                    leaf,
                ):
                    raise SQLitePrivateDestinationError()
                try:
                    _validate_closed_profile_migration_destination(
                        destination,
                        validate,
                        file_fd=file_fd,
                        parent_fd=parent_fd,
                    )
                except BaseException as error:
                    if _migration_cleanup_owner(error) is not None:
                        # The failed view owns these exact additional pins now.
                        file_fd = parent_fd = -1
                    raise
                if not _profile_destination_namespace_holds(
                    destination,
                    parent_fd,
                    file_fd,
                    leaf,
                ):
                    raise SQLitePrivateDestinationError()
                object.__setattr__(
                    destination,
                    "_ProfileMigrationBoundaryDestination__state",
                    "ready",
                )
                return
            finally:
                if file_fd >= 0:
                    os.close(file_fd)
                if parent_fd >= 0:
                    os.close(parent_fd)
        except BaseException as caught:
            body_error = caught
    if _migration_cleanup_owner(body_error) is not None:
        _raise_migration_cleanup_failure(destination, body_error)
    object.__setattr__(
        destination,
        "_ProfileMigrationBoundaryDestination__state",
        "failed",
    )
    for pending in (body_error, close_error):
        if pending is not None and not isinstance(pending, Exception):
            raise pending
    raise SQLitePrivateDestinationError() from None


def migrate_profile_store_to_candidate(
    source: sqlite3.Connection,
    destination: ProfileMigrationBoundaryDestination,
    *,
    migrate: Callable[[sqlite3.Connection], Any],
    validate: Callable[[sqlite3.Connection], None],
    progress_guard: Callable[[], None] | None = None,
) -> Any:
    """Copy and migrate one candidate while its exact descriptors stay pinned."""

    connection: sqlite3.Connection | None = None
    result: Any = None
    body_error: BaseException | None = None
    try:
        if (
            not callable(migrate)
            or not callable(validate)
            or (progress_guard is not None and not callable(progress_guard))
            or source.in_transaction
        ):
            raise ValueError
        if progress_guard is not None:
            progress_guard()
        connection = _verify_profile_migration_destination(
            destination,
            require_empty=True,
        )
        _backup_pages(
            source,
            connection,
            restore=False,
            progress_guard=progress_guard,
        )
        _verify_profile_migration_destination(destination, require_empty=False)
        object.__setattr__(
            destination,
            "_ProfileMigrationBoundaryDestination__state",
            "migrating",
        )
        result = migrate(connection)
        # The callback must settle its borrowed view, including escaped aliases.
        # Keep the operation owner until the native handle proves closed.
        try:
            _ = connection.in_transaction
        except sqlite3.ProgrammingError:
            pass
        else:
            raise SQLitePrivateDestinationError()
        object.__setattr__(
            destination, "_ProfileMigrationBoundaryDestination__connection", None
        )
        connection = None
        if progress_guard is not None:
            progress_guard()
        file_fd = cast(
            int,
            object.__getattribute__(
                destination,
                "_ProfileMigrationBoundaryDestination__file_fd",
            ),
        )
        parent_fd = cast(
            int,
            object.__getattribute__(
                destination,
                "_ProfileMigrationBoundaryDestination__parent_fd",
            ),
        )
        if file_fd < 0 or parent_fd < 0:
            raise ValueError
        os.fsync(file_fd)
        os.fsync(parent_fd)
        immutable = connect_private_sqlite_descriptor(
            "tts.profile_migration_publication_descriptor",
            file_fd,
            isolation_level=None,
        )
        object.__setattr__(
            destination, "_ProfileMigrationBoundaryDestination__connection", immutable
        )
        validation_error = None
        try:
            immutable.row_factory = sqlite3.Row
            immutable.execute("PRAGMA foreign_keys = ON")
            immutable.execute("PRAGMA query_only = ON")
            validate(immutable)
            if progress_guard is not None:
                progress_guard()
        except BaseException as error:  # noqa: BLE001 - retain teardown before control-flow redelivery
            validation_error = error
        try:
            immutable.close()
        except BaseException as close_error:  # noqa: BLE001 - native failure retains the complete owner
            from tldw_chatbook.TTS.profile_errors import (
                _raise_migration_cleanup_failure,
            )

            _raise_migration_cleanup_failure(destination, validation_error, close_error)
        object.__setattr__(
            destination, "_ProfileMigrationBoundaryDestination__connection", None
        )
        if validation_error is not None:
            raise validation_error
        selected = cast(
            Path,
            object.__getattribute__(
                destination,
                "_ProfileMigrationBoundaryDestination__path",
            ),
        )
        parent_check, leaf = private_paths._open_verified_parent(
            selected,
            missing_leaf_allowed=False,
        )
        try:
            if not _profile_destination_namespace_holds(
                destination,
                parent_check,
                file_fd,
                leaf,
            ):
                raise ValueError
        finally:
            os.close(parent_check)
        object.__setattr__(
            destination,
            "_ProfileMigrationBoundaryDestination__state",
            "ready",
        )
        return result
    except BaseException as error:
        body_error = error
    from tldw_chatbook.TTS.profile_errors import (
        _migration_cleanup_owner,
        _raise_migration_cleanup_failure,
    )

    if _migration_cleanup_owner(body_error) is not None:
        _raise_migration_cleanup_failure(destination, body_error)
    object.__setattr__(
        destination,
        "_ProfileMigrationBoundaryDestination__state",
        "failed",
    )
    if connection is not None:
        try:
            connection.close()
        except BaseException as close_error:
            _raise_migration_cleanup_failure(destination, body_error, close_error)
        object.__setattr__(
            destination, "_ProfileMigrationBoundaryDestination__connection", None
        )
    assert body_error is not None
    if not isinstance(body_error, Exception):
        raise body_error
    raise SQLitePrivateDestinationError() from None


def backup_connection_to_private(
    owner_id: str,
    source_connection: sqlite3.Connection,
    source_database: str | os.PathLike[str],
    target: str | os.PathLike[str],
    *,
    progress_guard: Callable[[], None] | None = None,
    operation_deadline: float | None = None,
) -> None:
    """Back up a caller-owned connection to a checked private target."""

    _validate_backup_owner(owner_id, required_kinds=_PRIVATE_FILE)
    if getattr(source_connection, "in_transaction", False):
        raise sqlite3.OperationalError(
            "Finish the source transaction before starting a backup"
        )
    destination_path = _private_destination(target)
    deadline = OperationDeadline(operation_deadline)
    with (
        _helper_operation(2, deadline) as reservation,
        _pin_sqlite_source(
            owner_id,
            source_database,
            allow_memory=True,
            reservation=reservation,
            deadline=deadline,
        ) as source_pin,
    ):
        _reject_unsafe_or_aliased_destination(source_pin, destination_path)
        if source_pin is not None:
            _reverify_source(source_pin, deadline=deadline)
        destination = _connect_registered_sqlite(
            owner_id,
            destination_path,
            timeout=0,
            operation_deadline=operation_deadline,
            reservation=reservation,
        )
        try:
            journal_mode = _guard_destination(destination, restore=False)
            _restore_destination_mode(
                destination,
                journal_mode,
                restore=False,
            )
            if source_pin is not None:
                _reverify_source(source_pin, deadline=deadline)
            _backup_pages(
                source_connection,
                destination,
                restore=False,
                progress_guard=progress_guard,
            )
            if source_pin is not None:
                _reverify_source(source_pin, deadline=deadline)
        finally:
            _close_owned_connections((("backup destination", destination),))


def _connection_main_database(connection: sqlite3.Connection) -> Path:
    rows = connection.execute("PRAGMA database_list").fetchall()
    main_rows = [row for row in rows if len(row) >= 3 and row[1] == "main"]
    if len(main_rows) != 1 or not main_rows[0][2]:
        raise ValueError("SQLite connection must have one file-backed main database")
    return Path(os.fsdecode(main_rows[0][2]))


def backup_open_connections_to_private(
    owner_id: str,
    source_connection: sqlite3.Connection,
    destination_connection: sqlite3.Connection,
    *,
    progress_guard: Callable[[], None] | None = None,
    operation_deadline: float | None = None,
) -> None:
    """Back up two caller-owned file connections through the checked boundary."""

    _validate_backup_owner(owner_id, required_kinds=_PRIVATE_FILE)
    if getattr(source_connection, "in_transaction", False):
        raise sqlite3.OperationalError(
            "Finish the source transaction before starting a backup"
        )
    deadline = OperationDeadline(operation_deadline)
    with _helper_operation(2, deadline) as reservation:
        source_database = _connection_main_database(source_connection)
        destination_path = _private_destination(
            _connection_main_database(destination_connection)
        )
        with _pin_sqlite_source(
            owner_id,
            source_database,
            allow_memory=False,
            reservation=reservation,
            deadline=deadline,
        ) as source_pin:
            assert source_pin is not None
            _reject_unsafe_or_aliased_destination(source_pin, destination_path)
            _reverify_source(source_pin, deadline=deadline)
            journal_mode = _guard_destination(destination_connection, restore=False)
            _restore_destination_mode(
                destination_connection,
                journal_mode,
                restore=False,
            )
            _reverify_source(source_pin, deadline=deadline)
            _backup_pages(
                source_connection,
                destination_connection,
                restore=False,
                progress_guard=progress_guard,
            )
            _reverify_source(source_pin, deadline=deadline)


def copy_private_sqlite(
    owner_id: str,
    source_path: str | os.PathLike[str],
    target_path: str | os.PathLike[str],
    *,
    progress_guard: Callable[[], None] | None = None,
    operation_deadline: float | None = None,
) -> None:
    """Copy a checked file source to a checked private target via SQLite."""

    _validate_backup_owner(
        owner_id,
        required_kinds=_PRIVATE_AND_READ_ONLY,
    )
    from tldw_chatbook.Backup_Recovery.storage_admission import _capture_sqlite_source

    destination_path = _private_destination(target_path)
    deadline = OperationDeadline(operation_deadline)
    with (
        _helper_operation(2, deadline) as reservation,
        _capture_sqlite_source(owner_id, source_path, progress_guard) as copy_source,
        _pin_sqlite_source(
            owner_id,
            copy_source,
            allow_memory=False,
            reservation=reservation,
            deadline=deadline,
        ) as source_pin,
    ):
        assert source_pin is not None
        _reject_unsafe_or_aliased_destination(source_pin, destination_path)
        _reverify_source(source_pin, deadline=deadline)
        source = _connect_registered_sqlite(
            owner_id,
            source_pin.selected,
            expected_identity=source_pin.identity,
            read_only=True,
            timeout=0,
            operation_deadline=operation_deadline,
            reservation=reservation,
        )
        try:
            _reverify_source(source_pin, deadline=deadline)
            destination = _connect_registered_sqlite(
                owner_id,
                destination_path,
                timeout=0,
                operation_deadline=operation_deadline,
                reservation=reservation,
            )
            try:
                journal_mode = _guard_destination(destination, restore=False)
                _restore_destination_mode(
                    destination,
                    journal_mode,
                    restore=False,
                )
                _reverify_source(source_pin, deadline=deadline)
                _backup_pages(
                    source,
                    destination,
                    restore=False,
                    progress_guard=progress_guard,
                )
                # A native capture owns this new staged snapshot. Normalize its
                # copied WAL header on the existing destination connection before
                # read validators can create sidecars. Ordinary copies keep their
                # historical mode; live/source journal modes are never changed.
                from tldw_chatbook.Backup_Recovery.admission import _local
                from tldw_chatbook.Backup_Recovery.storage_admission import (
                    _CaptureScope,
                )

                scope = getattr(_local, "capture_scope", None)
                if type(scope) is _CaptureScope:
                    scope.check()
                    if (
                        not SQLITE_OWNER_REGISTRY[owner_id].recovery_capture_allowed
                        or scope.staging not in destination_path.resolve().parents
                    ):
                        raise ValueError("capture_snapshot_scope_invalid")
                    _restore_destination_mode(destination, "delete", restore=False)
                _reverify_source(source_pin, deadline=deadline)
            finally:
                _close_owned_connections((("copy destination", destination),))
        finally:
            _close_owned_connections((("copy source", source),))


def restore_private_sqlite(
    owner_id: str,
    pre_restore_owner_id: str,
    source_path: str | os.PathLike[str],
    destination_path: str | os.PathLike[str],
    pre_restore_path: str | os.PathLike[str],
    *,
    operation_deadline: float | None = None,
) -> None:
    """Restore a live database after a private safety snapshot and quiescence."""

    _validate_backup_owner(
        owner_id,
        required_kinds=_PRIVATE_AND_READ_ONLY,
    )
    _validate_backup_owner(
        pre_restore_owner_id,
        required_kinds=_PRIVATE_AND_READ_ONLY,
    )
    selected_destination = _private_destination(destination_path)
    selected_pre_restore = _private_destination(pre_restore_path)
    deadline = OperationDeadline(operation_deadline)
    with (
        _RESTORE_LOCK,
        _helper_operation(2, deadline) as reservation,
        _pin_sqlite_source(
            owner_id,
            source_path,
            allow_memory=False,
            reservation=reservation,
            deadline=deadline,
        ) as source_pin,
    ):
        assert source_pin is not None
        _reject_unsafe_or_aliased_destination(
            source_pin,
            selected_destination,
        )
        if _existing_entry_stat(selected_destination) is None:
            raise FileNotFoundError("Live SQLite destination must exist before restore")
        _reject_unsafe_or_aliased_destination(
            source_pin,
            selected_pre_restore,
        )
        _reject_path_pair_alias(
            selected_destination,
            selected_pre_restore,
        )
        _reverify_source(source_pin, deadline=deadline)
        source = _connect_registered_sqlite(
            owner_id,
            source_pin.selected,
            expected_identity=source_pin.identity,
            read_only=True,
            timeout=0,
            operation_deadline=operation_deadline,
            reservation=reservation,
        )
        destination: sqlite3.Connection | None = None
        pre_restore: sqlite3.Connection | None = None
        original_mode = ""
        mode_restored = False
        final_backup_completed = False
        try:
            _reverify_source(source_pin, deadline=deadline)
            destination = _connect_registered_sqlite(
                owner_id,
                selected_destination,
                timeout=0,
                operation_deadline=operation_deadline,
                reservation=reservation,
            )
            original_mode = _guard_destination(destination, restore=True)
            mode_restored = original_mode != "wal"

            pre_restore = _connect_registered_sqlite(
                pre_restore_owner_id,
                selected_pre_restore,
                timeout=0,
                operation_deadline=operation_deadline,
                reservation=reservation,
            )
            pre_mode = _guard_destination(pre_restore, restore=False)
            _restore_destination_mode(
                pre_restore,
                pre_mode,
                restore=False,
            )
            _backup_pages(
                destination,
                pre_restore,
                restore=False,
            )

            _restore_destination_mode(
                destination,
                original_mode,
                restore=True,
            )
            mode_restored = True
            _reverify_source(source_pin, deadline=deadline)
            try:
                mode_restored = False
                _backup_pages(source, destination, restore=True)
                final_backup_completed = True
                _restore_destination_mode(
                    destination,
                    original_mode,
                    restore=True,
                )
                mode_restored = True
                _reverify_source(source_pin, deadline=deadline)
            except BaseException as restore_exc:
                if final_backup_completed:
                    try:
                        mode_restored = False
                        _backup_pages(pre_restore, destination, restore=True)
                        _restore_destination_mode(
                            destination,
                            original_mode,
                            restore=True,
                        )
                        mode_restored = True
                    except BaseException as recovery_exc:
                        indeterminate = SQLiteRestoreIndeterminateError(
                            selected_destination,
                            selected_pre_restore,
                        )
                        indeterminate.add_note(
                            f"Restore validation failure: {restore_exc!r}"
                        )
                        raise indeterminate from recovery_exc
                raise
        finally:
            active_error = sys.exception()
            cleanup_error: BaseException | None = None
            try:
                if destination is not None and original_mode and not mode_restored:
                    _restore_destination_mode(
                        destination,
                        original_mode,
                        restore=True,
                    )
            except BaseException as exc:
                cleanup_error = exc
            finally:
                _close_owned_connections(
                    (
                        ("destination", destination),
                        ("pre-restore backup", pre_restore),
                        ("source", source),
                    )
                )
            if cleanup_error is not None:
                if active_error is None:
                    raise cleanup_error
                active_error.add_note(
                    f"SQLite restore cleanup also failed: {cleanup_error!r}"
                )


__all__ = [
    "ProfileMigrationBoundaryDestination",
    "SQLITE_OWNER_REGISTRY",
    "SQLiteOwnerPolicy",
    "SQLitePrivacyUnverifiedWarning",
    "SQLitePrivateDestinationError",
    "SQLiteRestoreBusyError",
    "SQLiteRestoreIndeterminateError",
    "SQLiteTargetKind",
    "backup_connection_to_private",
    "backup_open_connections_to_private",
    "backup_profile_migration_boundary",
    "close_profile_migration_destination",
    "connect_private_sqlite",
    "connect_private_sqlite_descriptor",
    "copy_private_sqlite",
    "discard_profile_migration_destination",
    "migrate_profile_store_to_candidate",
    "open_canonical_profile_migration_destination",
    "open_profile_migration_boundary_destination",
    "restore_private_sqlite",
]
