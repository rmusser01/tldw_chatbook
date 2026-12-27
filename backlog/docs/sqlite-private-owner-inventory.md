# SQLite Private Owner Inventory

Status: migrated and behaviorally verified for TASK-489

This inventory is the migration ledger for the SQLite private-storage
boundary established by ADR-029. Module paths are relative to the repository
root and omit the `.py` suffix. A row's owner ID is a literal key in
`SQLITE_OWNER_REGISTRY`.

Classifications have these meanings:

- `private_file`: a writable Chatbook-owned SQLite file whose main file,
  sidecars, and backups require the private path boundary.
- `memory`: SQLite's exact `:memory:` token; no filesystem artifact exists.
- `read_only_uri`: a path-based `mode=ro` URI built by the private SQLite
  boundary after validating the source file.

## Direct connection inventory

| ID | Module | Symbol | Owner ID | Classification | Intent | Migration disposition |
| --- | --- | --- | --- | --- | --- | --- |
| C01 | tldw_chatbook/Writing_Interop/local_writing_service | LocalWritingService._connect | writing.local | private_file, memory | read/write | Migrated via `connect_private_sqlite`. Preserve the accepted `Path(":memory:")` form and route files through the checked seam. |
| C02 | tldw_chatbook/Research_Interop/local_research_service | LocalResearchService._connect | research.local | private_file, memory | read/write | Migrated via `connect_private_sqlite`. Preserve the accepted `Path(":memory:")` form and route files through the checked seam. |
| C03 | tldw_chatbook/Web_Scraping/cookie_scraping/cookie_cloner | get_chrome_cookies | cookies.chrome | read_only_uri | read-only clone | Migrated via `connect_private_sqlite`. Open the owner-only temporary clone with a validated read-only URI. |
| C04 | tldw_chatbook/Web_Scraping/cookie_scraping/cookie_cloner | get_firefox_cookies | cookies.firefox | read_only_uri | read-only clone | Migrated via `connect_private_sqlite`. Open the owner-only temporary clone with a validated read-only URI. |
| C05 | tldw_chatbook/Web_Scraping/cookie_scraping/cookie_cloner | get_edge_cookies | cookies.edge | read_only_uri | read-only clone | Migrated via `connect_private_sqlite`. Open the owner-only temporary clone with a validated read-only URI. |
| C06 | tldw_chatbook/Sync_Interop/notes_mirror | NotesMirror.__init__ | sync.notes_mirror | private_file, memory | read/write | Migrated via `connect_private_sqlite`. Preserve `:memory:` and route an optional file target through the private seam. |
| C07 | tldw_chatbook/Sync_Interop/sync_state_repository | SyncStateRepository._get_connection | sync.state | memory | read/write | Migrated via `connect_private_sqlite`. Preserve the exact in-memory contract through the checked seam. |
| C11 | tldw_chatbook/DB/RAG_Indexing_DB | RAGIndexingDB._get_connection | db.rag_indexing | private_file, memory | read/write | Migrated via `connect_private_sqlite`. Preserve memory support and route files through the checked seam. |
| C12 | tldw_chatbook/DB/ChaChaNotes_DB | CharactersRAGDB._get_thread_connection | db.chachanotes.primary | private_file, memory | read/write | Migrated via `connect_private_sqlite`. Preserve connection options while routing the target through the checked seam. |
| C13 | tldw_chatbook/DB/ChaChaNotes_DB | CharactersRAGDB.backup_database | db.chachanotes.backup | private_file | backup target | Migrated via `backup_connection_to_private`. Uses the centralized caller-connection backup operation. |
| C14 | tldw_chatbook/DB/base_db | BaseDB._get_connection | db.base | private_file, memory | read/write | Migrated via `connect_private_sqlite`. Make the shared base connection the checked seam for its subclasses. |
| C15 | tldw_chatbook/DB/Evals_DB | EvalsDB._get_connection | db.evals | private_file, memory | read/write | Migrated via `connect_private_sqlite`. Preserve memory and thread options while routing files through the checked seam. |
| C16 | tldw_chatbook/DB/Client_Media_DB_v2 | MediaDatabase._get_thread_connection | db.media.primary | private_file, memory | read/write | Migrated via `connect_private_sqlite`. Preserve connection options while routing the target through the checked seam. |
| C17 | tldw_chatbook/DB/Client_Media_DB_v2 | MediaDatabase.backup_database | db.media.backup | private_file | backup target | Migrated via `backup_connection_to_private`. Uses the centralized caller-connection backup operation. |
| C18 | tldw_chatbook/DB/Client_Media_DB_v2 | check_database_integrity | db.media.integrity | read_only_uri | integrity read | Migrated via `connect_private_sqlite`. Replace the interpolated URI with the validated URI builder. |
| C19 | tldw_chatbook/DB/Prompts_DB | PromptsDatabase._get_thread_connection | db.prompts.primary | private_file, memory | read/write | Migrated via `connect_private_sqlite`. Preserve connection options while routing the target through the checked seam. |
| C20 | tldw_chatbook/DB/Prompts_DB | PromptsDatabase.backup_database | db.prompts.backup | private_file | backup target | Migrated via `backup_connection_to_private`. Uses the centralized caller-connection backup operation. |
| C21 | tldw_chatbook/DB/Library_Ingest_Jobs_DB | LibraryIngestJobsDB._get_connection | db.library_ingest_jobs | private_file, memory | read/write | Migrated via `connect_private_sqlite`. Route the override through the checked seam without changing its WAL contract. |
| C22 | tldw_chatbook/Kanban_Interop/local_kanban_db | open_connection | kanban.local | private_file, memory | read/write | Migrated via `connect_private_sqlite`. Preserve `:memory:` and route files through the checked seam. |
| C23 | tldw_chatbook/Widgets/Tamagotchi/tamagotchi_storage | SQLiteStorage._init_db | tamagotchi.sqlite | private_file, memory | read/write | Migrated via `connect_private_sqlite`. Preserve the accepted `Path(":memory:")` form and use the common checked owner. |
| C24 | tldw_chatbook/Widgets/Tamagotchi/tamagotchi_storage | SQLiteStorage.load | tamagotchi.sqlite | private_file, memory | read | Migrated via `connect_private_sqlite`. Preserve the accepted `Path(":memory:")` form and use the common checked owner. |
| C25 | tldw_chatbook/Widgets/Tamagotchi/tamagotchi_storage | SQLiteStorage.save | tamagotchi.sqlite | private_file, memory | write | Migrated via `connect_private_sqlite`. Preserve the accepted `Path(":memory:")` form and use the common checked owner. |
| C26 | tldw_chatbook/Widgets/Tamagotchi/tamagotchi_storage | SQLiteStorage.delete | tamagotchi.sqlite | private_file, memory | write | Migrated via `connect_private_sqlite`. Preserve the accepted `Path(":memory:")` form and use the common checked owner. |
| C27 | tldw_chatbook/Widgets/Tamagotchi/tamagotchi_storage | SQLiteStorage.list_pets | tamagotchi.sqlite | private_file, memory | read | Migrated via `connect_private_sqlite`. Preserve the accepted `Path(":memory:")` form and use the common checked owner. |
| C28 | tldw_chatbook/Widgets/Tamagotchi/tamagotchi_storage | SQLiteStorage.get_statistics | tamagotchi.sqlite | private_file, memory | read | Migrated via `connect_private_sqlite`. Preserve the accepted `Path(":memory:")` form and use the common checked owner. |
| C29 | tldw_chatbook/Notifications/client_notifications_db | ClientNotificationsDB._get_connection | notifications.client | memory | read/write | Migrated via `connect_private_sqlite`. Preserve the exact in-memory contract through the checked seam. |
| C30 | tldw_chatbook/Notifications/event_state_repository | EventStateRepository._open_connection | notifications.event_state | private_file, memory | read/write | Migrated via `connect_private_sqlite`. TASK-21131 corrected the classification: the app gives this store a private file (`build_server_parity_state_repositories`) and only falls back to `:memory:`; that file branch was previously opened by `BaseDB._get_connection` under `db.base`, which allows exactly the same two target kinds, so the enforced boundary is unchanged. |
| C31 | tldw_chatbook/TTS/profile_schema | open_profile_store | tts.profile_store | private_file | read/write | Migrated via `connect_private_sqlite`. Preserve the repository's exclusive lease and explicit create-versus-existing contract while enforcing the private path boundary. |
| C32 | tldw_chatbook/TTS/profile_schema | validate_profile_candidate | tts.profile_candidate | read_only_uri | immutable validation read | Migrated via `connect_private_sqlite`. Validate an owner-only immutable snapshot rather than opening the caller-selected candidate directly. |
| C33 | tldw_chatbook/TTS/profile_repository | TTSProfileRepository._worker_backup_to | tts.profile_backup | private_file | backup destination | Migrated via `connect_private_sqlite`. Open the already-created private temporary destination through the checked writable seam before online backup. |
| C34 | tldw_chatbook/TTS/profile_repository | TTSProfileRepository._worker_validate_standalone_snapshot | tts.profile_snapshot | read_only_uri | immutable validation read | Migrated via `connect_private_sqlite`. Run full integrity and incremental BLOB checks through a repository-controlled immutable snapshot handle. |
| C35 | tldw_chatbook/DB/Subscriptions_DB | ensure_site_configs_schema | db.subscriptions.site_configs | private_file | declare one table | Migrated via `connect_private_sqlite`. Declares `site_configs` on a caller-supplied path without opening the whole `SubscriptionsDB`, so the one table `SiteConfigManager` needs exists without imposing ~15 unrelated tables on that file. |
| C36 | tldw_chatbook/Notes/file_notes_replica | FileNotesReplica.__init__ | notes.file_notes_replica | private_file, memory | read/write recovery replica | Migrated via `connect_private_sqlite`. The independent File Notes replica stores exact private note bytes, so file targets use the checked private boundary while preserving the exact in-memory test target. |
| C37 | tldw_chatbook/TTS/profile_schema | validate_profile_candidate | tts.profile_candidate_upgrade | private_file | disposable snapshot upgrade | Migrated via `connect_private_sqlite`. Briefly reopens the already-copied disposable snapshot read-write to run the same schema-version upgrade the live open flow uses, before the existing immutable read-only handle revalidates it. The caller-supplied candidate file is never opened for write. |
| C38 | tldw_chatbook/TTS/profile_schema | peek_profile_store_schema_version | tts.profile_store_version_peek | read_only_uri | schema-version peek | Migrated via `connect_private_sqlite`. Provides a validated read-only diagnostic peek. Repository startup instead keeps one shared lease continuously while descriptor-checking journal absence, reading the exact version, and opening a proven current v4 store; every journal, legacy, or unknown case releases shared and recovers under exclusive ownership. |
| C39 | tldw_chatbook/RAG_Search/simplified/rag_service | RAGService._connect_chacha_readonly | rag.chachanotes_keyword_leg | read_only_uri | keyword-leg notes/conversation read | Migrated via `connect_private_sqlite`. The hybrid FTS leg reads `notes_fts`/`messages_fts` out of the live ChaChaNotes database (TASK-3996); the seam gives it the same per-component `O_NOFOLLOW` path walk the media sub-leg gets, and a read-only URI so a search can never write to, create, or migrate the user's main database. `preserve_read_only_source_mode` keeps this reader from reasserting permissions on a file `db.chachanotes.primary` owns. |
| C40 | tldw_chatbook/TTS/profile_repository | TTSProfileRepository._worker_publish_migrated_store / _worker_exact_schema_version | tts.profile_migration_backup | read_only_uri | exact active migration source and version read | Migrated via `connect_private_sqlite`. Under the repository's exclusive lease, recover first and then retain the exact active source read-only through candidate copy and migration without exposing bare-path authority. |
| C41 | tldw_chatbook/RAG_Search/simplified/rag_service | RAGService._connect_prompts_readonly | rag.prompts_keyword_leg | read_only_uri | keyword-leg prompts read | Migrated via `connect_private_sqlite`. The hybrid FTS leg reads `prompts_fts` out of the live Prompts database (TASK-15020/B2) -- the only retrieval path saved prompts have, since nothing indexes them semantically. Same treatment as C40: the seam's per-component `O_NOFOLLOW` path walk, and a read-only URI so a search can never write to, create, or migrate the user's prompts database. `preserve_read_only_source_mode` keeps this reader from reasserting permissions on a file `db.prompts.primary` owns. |
| C42 | tldw_chatbook/TTS/profile_migration_candidate | ProfileMigrationBoundarySnapshot.backup_to | tts.profile_migration_boundary | private_file, read_only_uri, memory | isolated boundary snapshot and future artifact | Migrated via `open_profile_migration_boundary_destination`. The centralized memory snapshot seam supplies exact revocable snapshot authority, an opaque owner-private destination, and immutable final validation; repository integration additionally uses `open_canonical_profile_migration_destination` to retain the fixed candidate leaf's parent/file descriptors from bounded tombstone acquisition through migration and publisher handoff. Neither raw connection nor bare-path authority crosses the candidate API. |
| C43 | tldw_chatbook/TTS/profile_migration_publication | prepare/revalidate prepared and retained artifacts | tts.profile_migration_publication | read_only_uri | immutable publication evidence validation | Migrated via `connect_private_sqlite`. The journaled publisher reopens only exact pinned candidates, new active state, rollback identities, and retained backups through immutable read-only validation before or after each durable namespace transition. |
| C44 | tldw_chatbook/TTS/profile_migration_recovery | recover_profile_migration_publication | tts.profile_migration_recovery | read_only_uri | immutable pre-open recovery authority validation | Migrated via `connect_private_sqlite`. Startup recovery opens only journal-classified exact active and retained-backup authority after descriptor-pinned content validation and before any profile-store open. The shared total-file policy caps each observed or journal-recorded artifact at 576 MiB (512 MiB reference quota plus 64 MiB operational headroom) before incremental hashing. |
| C45 | tldw_chatbook/TTS/profile_migration_publication | connect_private_sqlite_descriptor | tts.profile_migration_publication_descriptor | read_only_uri | immutable descriptor-bound publication validation | Migrated via `connect_private_sqlite_descriptor`. Publisher validation uses an immutable `/dev/fd` URI derived from an already verified descriptor, then rechecks the original descriptor's exact identity and content. Path substitution cannot redirect validation. |
| C46 | tldw_chatbook/TTS/profile_migration_recovery | connect_private_sqlite_descriptor | tts.profile_migration_recovery_descriptor | read_only_uri | immutable descriptor-bound recovery validation | Migrated via `connect_private_sqlite_descriptor`. Recovery validation uses an immutable `/dev/fd` URI derived from an already verified descriptor, then rechecks the original descriptor's exact identity and content. Path substitution cannot redirect validation. |
| C47 | tldw_chatbook/TTS/profile_repository | restore version/qualification/publication source | tts.profile_restore_stage | read_only_uri | exact admitted restore source | Migrated via `connect_private_sqlite`. Every restore-stage connection is repository-owned under the exclusive lease. A close failure retains the live handle and exclusive lease, leaves the repository unavailable, and is retried only by later cleanup. |
| C48 | tldw_chatbook/TTS/profile_schema | _open_native_exact_current_profile_store | tts.profile_store_descriptor | read_only_uri | immutable descriptor-bound shared-startup proof | Migrated via `connect_private_sqlite_descriptor`. Shared startup retains the canonical parent/file descriptors, validates an immutable exact-v4 logical image, and requires the query-only path connection to serialize to the same image before writes are enabled; the returned live handle owns the proof descriptors for its lifetime. POSIX current-store proof uses the retained helper process; this descriptor owner is retained for native Windows. |
| C49 | tldw_chatbook/DB/Subscriptions_DB | SubscriptionsDB._get_connection | db.subscriptions.agent_read | read_only_uri | external agent Watchlists read | Migrated via `connect_private_sqlite`. Opens only an existing Watchlists database through a read-only URI, preserves the source file mode owned by the mutable application database, and cannot create or migrate the database or write the main database file, schema, or rows. A WAL reader may create or update SQLite-managed `-wal`/`-shm` sidecars; suppressing that with `immutable=1` could ignore committed, uncheckpointed WAL frames. |
| C50 | tldw_chatbook/Notes/notes_device_state_store | NotesDeviceStateStore._connect | notes.sync_state | private_file, read_only_uri | device-private import receipts and lasting-sync state | Migrated via `connect_private_sqlite`. The profile-local owner stores private import receipts plus bounded roots, bindings, cursors, journals, recovery, migration, and settings; public projections omit paths, content, hashes, recovery bytes, cursors, and exception text, read-only planning cannot create or migrate the owner, and it is excluded from portable export and centralized backup. |
| C51 | tldw_chatbook/Utils/db_upgrade_notice | print_db_upgrade_notice_if_pending | utils.db_upgrade_notice | read_only_uri | pre-boot schema-version probe | Migrated via `connect_private_sqlite`. The pre-boot "upgrading database..." notice (task-21100) reads exactly one `db_schema_version` row through a validated read-only URI before the app constructs; it cannot create, migrate, or write the database, and every failure is swallowed so the courtesy line can never become a boot failure of its own. A WAL reader may create or update SQLite-managed `-wal`/`-shm` sidecars. |
| C52 | tldw_chatbook/Personal_Context/repository | PersonalContextRepository._connect | personal_context.repository | private_file | encrypted profile read/write | Migrated via `connect_private_sqlite`. The dedicated profile store contains encrypted canonical objects and peer-local encrypted policy, binding, and outbox bodies directly below the secured user data directory; centralized backup copies it only through `recovery.personal_context.repository` (TASK-40134). |
| C53 | tldw_chatbook/Personal_Context/interview_draft_repository | InterviewDraftRepository._connect | personal_context.interview_drafts | private_file | encrypted local interview draft read/write | Migrated via `connect_private_sqlite`. The dedicated draft store contains only short-lived encrypted interview state under per-session protector keys, is local-only, and is excluded from centralized backup. |
| C54 | tldw_chatbook/DB/Chunking_Lab_DB | CheckpointStore._connection | db.chunking_lab | private_file | profile-local experiment recovery | Migrated via `connect_private_sqlite`. One lazily opened worker-owned connection publishes checkpoint/blob references with WAL and synchronous FULL, epoch/generation CAS, and current/previous/undo retention. Clear commits a content-free tombstone; private storage and deletion are not encryption or secure erasure. Excluded from centralized backup. |
| C55 | tldw_chatbook/Chat/console_trace_maintenance | PhysicalTraceCompactor._open_maintenance_connection | chat.trace_maintenance | private_file | same-file maintenance write | Migrated via `connect_private_sqlite`. Registered under its actual module owner. Reopens the existing conversation database with `must_exist=True` for leased physical maintenance, preserving path hardening, connection options and PRAGMAs. Memory compaction remains deferred; no centralized backup permission. |
| C56 | tldw_chatbook/Library/collections_legacy_recovery | LegacyCollectionsRecovery._read_transaction | library.legacy_recovery | read_only_uri | schema-independent legacy recovery read | Migrated via `connect_private_sqlite`. Existing-file, read-only access without schema initialization or mode changes; namespace checks fail closed. No centralized backup authority. SQLite may maintain WAL/SHM sidecars while reading committed WAL frames. |
| C57 | tldw_chatbook/Chat/console_launch_wake | _read_pending_launch_conversations | chat.launch_wake | read_only_uri | native fleet launch discovery | Migrated via `connect_private_sqlite`. TASK-32037 / ADR-135 reads identities from an existing private sibling runs database without creating, migrating, or reconciling it. TASK-41607 runs that read on a finite startup worker. Claimed results remain discoverable without attention badges; the native runtime separately owns recovery. The read-only WAL view includes committed frames and retains the normal private file and sidecar policy. |
| C58 | tldw_chatbook/Backup_Recovery/core_adapters | _CoreAdapter.validate / _CoreAdapter.validate_dependencies | recovery.core.chachanotes | private_file, read_only_uri | exact current staged core schema/reference validation | Migrated via `connect_private_sqlite`. Frozen installed owner dispatch; source reads and private staging opens require directional fixed-authority capture scope during maintenance. |
| C59 | tldw_chatbook/Backup_Recovery/core_adapters | _CoreAdapter.validate / _CoreAdapter.validate_dependencies | recovery.core.media | private_file, read_only_uri | exact current staged core schema/reference validation | Migrated via `connect_private_sqlite`. Frozen installed owner dispatch; source reads and private staging opens require directional fixed-authority capture scope during maintenance. |
| C60 | tldw_chatbook/Backup_Recovery/core_adapters | _CoreAdapter.validate / _CoreAdapter.validate_dependencies | recovery.core.prompts | private_file, read_only_uri | exact current staged core schema/reference validation | Migrated via `connect_private_sqlite`. Frozen installed owner dispatch; source reads and private staging opens require directional fixed-authority capture scope during maintenance. |
| C61 | tldw_chatbook/Backup_Recovery/core_adapters | _CoreAdapter.validate / _CoreAdapter.validate_dependencies | recovery.core.library_collections | private_file, read_only_uri | exact current staged core schema/reference validation | Migrated via `connect_private_sqlite`. Frozen installed owner dispatch; source reads and private staging opens require directional fixed-authority capture scope during maintenance. |
| C62 | tldw_chatbook/Backup_Recovery/core_adapters | _CoreAdapter.validate / _CoreAdapter.validate_dependencies | recovery.core.library_ingest_jobs | private_file, read_only_uri | exact current staged core schema/reference validation | Migrated via `connect_private_sqlite`. Frozen installed owner dispatch; source reads and private staging opens require directional fixed-authority capture scope during maintenance. |

| C63 | tldw_chatbook/Research_Interop/recovery | _Adapter.validate | recovery.domain.research | private_file, read_only_uri | exact schema/domain validation | Migrated via `connect_private_sqlite`. Installed literal authority; no runtime constructor or migration. |
| C64 | tldw_chatbook/Writing_Interop/recovery | _Adapter.validate | recovery.domain.writing | private_file, read_only_uri | exact schema/domain validation | Migrated via `connect_private_sqlite`. Installed literal authority; no runtime constructor or migration. |
| C65 | tldw_chatbook/Evals/recovery | _Adapter.validate / _Adapter.validate_dependencies | recovery.domain.evals | private_file, read_only_uri | exact schema/domain validation | Migrated via `connect_private_sqlite`. Installed literal authority; no runtime constructor or migration. |
| C66 | tldw_chatbook/Study_Interop/recovery | _SharedAdapter.validate | recovery.domain.study | read_only_uri | exact schema/domain validation | Migrated via `connect_private_sqlite`. Installed literal authority; no runtime constructor or migration. |

## SQLite backup and restore inventory

### TASK-32160 exclusive descriptor disposition (ADR-125)

C48 is retained only for native Windows. On POSIX, the former
`tts.profile_store_descriptor` parent SHARED-startup registration is removed.
`open_exact_current_profile_store` retains the Task4/5 helper proof and a
directory-only local FD. No parent database/sidecar proof FD or full-image
serialization remains in that live entry point. The separate child-only raw
`TTSProof.initialize` seam in `TTS/profile_sqlite_proof.py` uses exactly its
verified `self.file_fd` in the immutable `/dev/fd` URI. Its sole production
constructor is the fixed helper request handler in `DB/private_sqlite_helper.py`;
`_close_evidence` retains SQLite on close failure and `close` releases sidecar,
main and directory pins only afterward. The inventory guard admits precisely
that callsite and URI shape, alongside the existing exact literal-memory native
capability probe; aliases, extra calls and other owners remain rejected.

C45/C46 borrow the caller's verified descriptor during open. There is no
`os.dup` or immediate raw close. Public descriptor arguments remain borrowed.
Ordinary close failure transfers a source-free `ProfileMigrationCleanupError`
whose `owner.close()` retries teardown only. Recovery transfers its borrowed
invocation parent FD too. Publication cannot hash, rename, dispose candidates,
or resume publication after that failure. Repository initialization/restore
retain their EXCLUSIVE lease, all affected candidate owners and the worker;
the existing `_has_cleanup_ownership` includes these owners. This retry is
distinct from terminal helper-proof quarantine and does not latch admission.
Original control-flow exceptions retain identity via guarded private exception
dictionary metadata. Earlier carried owners are preserved, and ordinary public
cleanup errors have no cause/context chain.
The candidate stepper retains its own failed native close as well as any earlier
boundary owner; later cancellation preserves its original identity. The outer
candidate destination joins that carried owner before propagation, retaining its
raw pins even when a callback itself supplies the cleanup error.
The multi-slot publication rollback loop also stops at the first carried owner;
the enclosing publisher retains it before another slot, journal update or
namespace cleanup. Both that rollback handoff and a direct post-PONR close
failure preserve the earlier deferred control-flow object. Ordinary rollback
failure without a retained teardown owner keeps its bounded indeterminate
`unavailable` reporting policy.

The following is the concrete raw-close census, grouped by exact function. Each
listed `os.close` is accounted for; directory-only closes cannot cancel SQLite
file-inode locks. The precondition belongs to the operation, not an owner string,
absence of sidecars, `_RECOVERY_LOCK`, or the immutable flag.

| Module / exact functions | Raw descriptors and ownership proof |
| --- | --- |
| `DB/private_sqlite`: `_verify_profile_migration_destination`; `open_profile_migration_boundary_destination`; `migrate_profile_store_to_candidate` | Verified parent-directory/check FDs only. The migration callback's SQLite connection stays in the destination until closed; a returned live alias is refused and closed before any immutable validation. |
| `DB/private_sqlite`: `_close_profile_migration_destination` | Original candidate file then directory, only after the destination's native close succeeds. Failed close leaves the exact connection and both pins in the destination. |
| `DB/private_sqlite`: `open_canonical_profile_migration_destination` | Initialization-failure file/directory pins are released only after successful SQLite close; an unpublished setup failure transfers connection plus both pins through the typed cleanup owner. |
| `DB/private_sqlite`: `backup_profile_migration_boundary` | Additional verified boundary file/directory pins; writable view is closed before these are opened. `_validate_closed_profile_migration_destination` transfers its failed immutable view and both additional pins; the carried cleanup group then closes the original destination pins. |
| `TTS/profile_schema`: `_ExactCurrentProfileConnection._verify_directory`, `.close`; `open_exact_current_profile_store` | Directory-only parent-local verification/cleanup. Live main/sidecar pins belong to the helper, including failures. |
| `TTS/profile_schema`: `capture_post_init_profile_store_authority` | Exact main file and parent, called by `_worker_initialize_store` after closing its initializing SQLite connection and before releasing EXCLUSIVE. Capture is skipped if any SQL close failed. |
| `TTS/profile_schema`: `_close_candidate_fd` | Disposable snapshot and source-copy FDs. `_ProfileCandidateCleanupOwner` settles both upgrade/read-only SQLite views before either FD or temporary snapshot removal. The two product callers are `_worker_backup_to` (after destination native close) and `_worker_create_recovery_backup` (after source close and completed owned backup), via `_worker_validate_standalone_snapshot`. The exported leaf requires a closed standalone source; it is not admission for arbitrary live databases. |
| `TTS/profile_errors`: `_ProfileMigrationValidationOwner.close` | Exact failed-validation file then parent pins; connection remains owned until native retry succeeds. Owner repr is source-free. |
| `TTS/profile_migration_publication`: `_open_exact`, `_pin_content`, `_rename_exact`, `_fsync_exact` | Closed canonical candidate/prior/rollback artifacts under the repository EXCLUSIVE operation. All preflight SQL views settle before namespace work; `_open_exact` failure closes only its own acquired raw pins. Rename's original/reopened file pins are both closed artifacts. |
| `TTS/profile_migration_publication`: `_immutable_validate` | Reopened file/check-directory pins only after its SQLite view closes successfully; the initial file/parent pair now belongs to the validation owner. Close-failure tests prohibit post-failure hashing and observe actual raw-close attempts. |
| `TTS/profile_migration_publication`: `retain_profile_migration_destination`, `_require_absent` | Directory-only absence checks. |
| `TTS/profile_migration_publication`: `_append_journal`, `_write_new_journal` | Operation-owned JSON journal file and parent; these are never SQLite connections. |
| `TTS/profile_migration_recovery`: `_observe_artifact`, `_move_exact` | Journal-admitted closed prior/candidate/rollback files under repository EXCLUSIVE, before any live store open. The authoritative validator settles SQL before fresh content observations or journal removal. |
| `TTS/profile_migration_recovery`: `_read_journal` | Fixed JSON journal, never a SQLite inode. |
| `TTS/profile_migration_recovery`: `_require_configured_parent`, `recover_profile_migration_publication` | Directory-only reopened/invocation parent FDs. A failed authoritative SQLite close transfers the invocation FD and bypasses replay, final close and error remapping. |
| `TTS/profile_migration_namespace`: `_open_parent` | Directory only. |
| `TTS/profile_migration_namespace`: `require_reusable_tombstone`, `admit_zero_reusable_tombstone`, `prepare_reusable_tombstone`, `remove_zero_reusable_tombstone` | Exact retained cleanup or zero tombstones plus parent directories. These inodes have already left active/candidate SQL ownership; nonzero unknown tombstones are refused, not reused. Normal live repository close only settles its known retired tombstones, never its live main/sidecars. |
| `TTS/profile_migration_namespace`: `move_exact_noreplace`, `remove_exact` | File pins for already-closed EXCLUSIVE publication/recovery artifacts, plus directory reopens. Callers stop before namespace disposal if any immutable close failed. Exact inode/content/link tests remain unchanged. |
| `TTS/profile_migration_namespace`: `open_new_or_reused_private_file` | New O_EXCL file or exact zero tombstone, before SQLite is opened; acquisition failure closes file/holding FD and all directory checks. Successful returned pins transfer to canonical destination/journal owners. |
| `TTS/profile_repository`: `_fsync_directory` | Closed disposable recovery directory, for restore's recovery copy only, after all validation SQL closes. Failed validation retains its source artifact and bypasses fsync/publication/unlink. (`_fsync_file` had no caller and was removed by TASK-47530.) |
| `TTS/profile_repository`: `_worker_open_if_proven_current`, `_worker_prepare_reusable_tombstones` | Directory-only namespace observations. |
| `TTS/profile_repository`: `_worker_backup_to`, `_worker_create_recovery_backup` | Fresh mkstemp empty-file FD, closed before first SQLite open. Subsequent validation handles are retained on close failure; no post-failure original-file inspection runs. |
| `TTS/profile_sqlite_proof`: `_recheck_original_pins`, `close` | Helper-process directory check and sidecar/main/directory teardown. The isolated child first settles `_close_evidence`; these are never parent live-file FDs. |

Qualification uses the DB/publication/recovery/schema/lifecycle selections and
real temporary databases: close-once proxies, actual raw-close observations,
callback escapes/failures, journal-authorized recovery with deferred cancellation,
repository SHARED contenders refused during exclusive validation, closed source
handle observations, and repeated cleanup with lease/worker retention. The
multi-slot rollback evidence includes actual failed-close raw FD observations,
no later rename/fsync/hash/validation/journal/cleanup work, unchanged retained
journal/namespace through teardown-only retry, and real initialization retaining
its EXCLUSIVE lease and worker until that retry succeeds. Existing
shared-reader refusal, exact tombstone/content checks and source-immutability
tests remain required. The three unrelated strict inventory failures (Collections
legacy raw connection, console trace owner mismatch, base_db backup census) remain
visible; this census does not waive or repair them. Windows and the previously
SemLock-blocked spawned cases remain separate qualification limits.

| ID | Module | Symbol | Owner ID | Classification | Operation | Migration disposition |
| --- | --- | --- | --- | --- | --- | --- |
| B01 | tldw_chatbook/DB/ChaChaNotes_DB | CharactersRAGDB.backup_database | db.chachanotes.backup | private_file | backup_connection_to_private | Migrated via `backup_connection_to_private`. Verifies the explicit caller-owned source and creates the private target centrally. |
| B02 | tldw_chatbook/DB/Client_Media_DB_v2 | MediaDatabase.backup_database | db.media.backup | private_file | backup_connection_to_private | Migrated via `backup_connection_to_private`. Verifies the explicit caller-owned source and creates the private target centrally. |
| B03 | tldw_chatbook/DB/Prompts_DB | PromptsDatabase.backup_database | db.prompts.backup | private_file | backup_connection_to_private | Migrated via `backup_connection_to_private`. Verifies the explicit caller-owned source and creates the private target centrally. |
| B13 | tldw_chatbook/TTS/profile_repository | TTSProfileRepository._worker_online_backup | tts.profile_backup | private_file | backup_open_connections_to_private | Migrated via `backup_open_connections_to_private`. Preserve the repository's caller-owned connection and deadline callback contract while centralizing source pinning and page backup. |
| B14 | tldw_chatbook/TTS/profile_repository | TTSProfileRepository._worker_publish_migrated_store | tts.profile_restore_stage | private_file, read_only_uri | migrate_profile_store_to_candidate | Migrated via `migrate_profile_store_to_candidate`. Copy the exact active or admitted restore source into fixed descriptor-owned canonical candidate leaves, retain per-page deadline checks, step only the private active candidate, validate it immutably, and hand the same authority to the journaled publisher. |
| B15 | tldw_chatbook/TTS/profile_repository | TTSProfileRepository._worker_create_recovery_backup | tts.profile_recovery | private_file | backup_open_connections_to_private | Migrated via `backup_open_connections_to_private`. The actual recovery caller owns its destination connection and close result; existing source pin, alias and per-page deadline checks remain, with exact observed journal identity protection. |
| B17 | tldw_chatbook/TTS/profile_migration_candidate | ProfileMigrationBoundarySnapshot.backup_to | tts.profile_migration_boundary | private_file, memory | backup_profile_migration_boundary | Migrated via `backup_profile_migration_boundary`. Copy an isolated exact v2/v3 snapshot into one exclusive `0600` destination, recheck identity and validation, normalize journaling, fsync, close, and refuse any raw destination connection. The repository's canonical active-candidate path uses the companion `migrate_profile_store_to_candidate` operation, which pins the fixed leaf descriptors across online copy, version stepping, immutable validation, fsync, publication handoff, and exact bounded-tombstone cleanup; nonzero cleanup artifacts are never reused. |
| B18 | tldw_chatbook/Backup_Recovery/core_adapters | _CoreAdapter.capture | recovery.core.chachanotes | private_file, read_only_uri | copy_private_sqlite | Migrated via `copy_private_sqlite`. Complete recovery authority only; committed WAL snapshot under native maintenance, with exact read-only sources and private staging, cancellation and resource retirement. Selective exports unchanged. |
| B19 | tldw_chatbook/Backup_Recovery/core_adapters | _CoreAdapter.capture | recovery.core.media | private_file, read_only_uri | copy_private_sqlite | Migrated via `copy_private_sqlite`. Complete recovery authority only; committed WAL snapshot under native maintenance, with exact read-only sources and private staging, cancellation and resource retirement. Selective exports unchanged. |
| B20 | tldw_chatbook/Backup_Recovery/core_adapters | _CoreAdapter.capture | recovery.core.prompts | private_file, read_only_uri | copy_private_sqlite | Migrated via `copy_private_sqlite`. Complete recovery authority only; committed WAL snapshot under native maintenance, with exact read-only sources and private staging, cancellation and resource retirement. Selective exports unchanged. |
| B21 | tldw_chatbook/Backup_Recovery/core_adapters | _CoreAdapter.capture | recovery.core.library_collections | private_file, read_only_uri | copy_private_sqlite | Migrated via `copy_private_sqlite`. Complete recovery authority only; committed WAL snapshot under native maintenance, with exact read-only sources and private staging, cancellation and resource retirement. Selective exports unchanged. |
| B22 | tldw_chatbook/Backup_Recovery/core_adapters | _CoreAdapter.capture | recovery.core.library_ingest_jobs | private_file, read_only_uri | copy_private_sqlite | Migrated via `copy_private_sqlite`. Complete recovery authority only; committed WAL snapshot under native maintenance, with exact read-only sources and private staging, cancellation and resource retirement. Selective exports unchanged. |

`restore_private_sqlite` remains a regression-tested generic seam with no
current production caller. It retains one exclusive destination connection
across the quiescence probe, private safety snapshot, final transactional page
backup, and reassertion of the destination's original DELETE/WAL journal mode.
A post-commit validation or journal-mode failure triggers rollback from the
private snapshot; rollback failure raises an indeterminate-state error that
identifies the snapshot and warns against automatic retry. Active readers,
writers, and previously queried idle WAL connections fail closed when SQLite
cannot prove exclusivity rather than replacing the database file.

| B23 | tldw_chatbook/Research_Interop/recovery | _Adapter.capture | recovery.domain.research | private_file, read_only_uri | copy_private_sqlite | Migrated via `copy_private_sqlite`. Native maintenance scope; default SQLite factory and full committed database only. |
| B24 | tldw_chatbook/Writing_Interop/recovery | _Adapter.capture | recovery.domain.writing | private_file, read_only_uri | copy_private_sqlite | Migrated via `copy_private_sqlite`. Native maintenance scope; default SQLite factory and full committed database only. |
| B25 | tldw_chatbook/Evals/recovery | _Adapter.capture | recovery.domain.evals | private_file, read_only_uri | copy_private_sqlite | Migrated via `copy_private_sqlite`. Native maintenance scope; default SQLite factory and full committed database only. |

## Database parent creator inventory

The disposition vocabulary is checked by the inventory test:
`secure_default`, `remove_custom_creation`, `centralize_backup`,
`remove_obsolete_creation`, or `justified_exclusion`.
`current` rows must retain the exact qualified creator-call anchor shown
below. A migration changes the row to `migrated`, after which the test requires
that legacy anchor to be absent; rows are not deleted when their call is
removed.

One exception, because its module no longer exists: `P20` (the legacy settings
window's backup directory) left with `UI/Tools_Settings_Window.py`
(TASK-33244), together with connection rows `C08`/`C09`, backup rows
`B04`-`B09`, and the three `settings.*` owner policies nothing calls any more.

Parent discovery is intentionally curated because arbitrary `mkdir` calls do
not reveal whether a directory will own SQLite data. The guard derives and
checks every listed current anchor from production AST, but does not freeze all
production directory creation. A new non-direct database-parent owner must add
a checked `P` row when it is introduced.

| ID | Module | Qualified containing symbol | Creator call | State | Owner ID | Disposition | Rationale |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P01 | tldw_chatbook/config | get_user_data_dir | user_dir.mkdir(parents=True, exist_ok=True) | migrated | config.user_data_directory | secure_default | This application-owned default data directory becomes the explicit `0700` creation boundary. |
| P02 | tldw_chatbook/config | load_settings | main_db_file_path_server.parent.mkdir(parents=True, exist_ok=True) | migrated | config.server_sqlite_parent | remove_obsolete_creation | The `DATABASE_URL` branch has no Chatbook connection consumer, so its stale mkdir side effect is removed. |
| P03 | tldw_chatbook/config | load_settings | user_data_base_dir_server.mkdir(parents=True, exist_ok=True) | migrated | config.server_user_db_base | remove_obsolete_creation | The `USER_DB_BASE_DIR` branch has no Chatbook connection consumer, so its stale mkdir side effect is removed. |
| P04 | tldw_chatbook/Utils/paths | get_project_databases_dir | PROJECT_DATABASES_DIR.mkdir(parents=True, exist_ok=True) | migrated | utils.project_databases_directory | remove_obsolete_creation | TASK-32807.6 deleted the unreachable project-* helpers (their PROJECT_DATABASES_DIR import always raised ImportError, so the creator never ran); no database touched. |
| P05 | tldw_chatbook/Utils/paths | get_user_database_path | USER_DB_DIR.mkdir(parents=True, exist_ok=True) | migrated | utils.legacy_user_database_path | remove_obsolete_creation | TASK-865 removed the unreachable creator without touching any database. |
| P06 | tldw_chatbook/DB/base_db | BaseDB.__init__ | self.db_path.parent.mkdir(parents=True, exist_ok=True) | migrated | db.base | remove_custom_creation | Constructors stop resolving selected paths or creating arbitrary parents. |
| P07 | tldw_chatbook/DB/ChaChaNotes_DB | CharactersRAGDB.__init__ | self.db_path.parent.mkdir(parents=True, exist_ok=True) | migrated | db.chachanotes.primary | remove_custom_creation | The caller must supply an existing trusted custom parent or the secured default data directory. |
| P08 | tldw_chatbook/DB/ChaChaNotes_DB | CharactersRAGDB.backup_database | backup_db_path_obj.parent.mkdir(parents=True, exist_ok=True) | migrated | db.chachanotes.backup | centralize_backup | The centralized backup seam owns target-parent validation. |
| P09 | tldw_chatbook/DB/Client_Media_DB_v2 | MediaDatabase.__init__ | self.db_path.parent.mkdir(parents=True, exist_ok=True) | migrated | db.media.primary | remove_custom_creation | The caller must supply an existing trusted custom parent or the secured default data directory. |
| P10 | tldw_chatbook/DB/Client_Media_DB_v2 | MediaDatabase.backup_database | backup_db_path.parent.mkdir(parents=True, exist_ok=True) | migrated | db.media.backup | centralize_backup | The centralized backup seam owns target-parent validation. |
| P11 | tldw_chatbook/DB/Prompts_DB | PromptsDatabase.__init__ | self.db_path.parent.mkdir(parents=True, exist_ok=True) | migrated | db.prompts.primary | remove_custom_creation | The caller must supply an existing trusted custom parent or the secured default data directory. |
| P12 | tldw_chatbook/DB/Prompts_DB | PromptsDatabase.backup_database | backup_db_path_obj.parent.mkdir(parents=True, exist_ok=True) | migrated | db.prompts.backup | centralize_backup | The centralized backup seam owns target-parent validation. |
| P13 | tldw_chatbook/DB/RAG_Indexing_DB | RAGIndexingDB.__init__ | self.db_path.parent.mkdir(parents=True, exist_ok=True) | migrated | db.rag_indexing | remove_custom_creation | Constructors stop creating arbitrary selected parents. |
| P14 | tldw_chatbook/DB/Evals_DB | EvalsDB.__init__ | self.db_path.parent.mkdir(parents=True, exist_ok=True) | migrated | db.evals | remove_custom_creation | Constructors stop creating arbitrary selected parents. |
| P16 | tldw_chatbook/Kanban_Interop/local_kanban_db | open_connection | Path(db_path).expanduser().parent.mkdir(parents=True, exist_ok=True) | migrated | kanban.local | remove_custom_creation | The connection helper stops creating arbitrary selected parents. |
| P17 | tldw_chatbook/Research_Interop/local_research_service | LocalResearchService.__init__ | self.db_path.parent.mkdir(parents=True, exist_ok=True) | migrated | research.local | remove_custom_creation | The path-backed constructor stops creating arbitrary selected parents. |
| P18 | tldw_chatbook/Writing_Interop/local_writing_service | LocalWritingService.__init__ | self.db_path.parent.mkdir(parents=True, exist_ok=True) | migrated | writing.local | remove_custom_creation | The constructor stops creating arbitrary selected parents. |
| P19 | tldw_chatbook/Widgets/Tamagotchi/tamagotchi_storage | SQLiteStorage.__init__ | self.db_path.parent.mkdir(parents=True, exist_ok=True) | migrated | tamagotchi.sqlite | remove_custom_creation | The constructor stops creating arbitrary selected parents. |
| P23 | tldw_chatbook/Evals/eval_orchestrator | EvaluationOrchestrator._initialize_database | Path(db_path).parent.mkdir(parents=True, exist_ok=True) | migrated | eval.orchestrator_parent | secure_default | Secure only the application-owned default; custom parents must already be trusted. |
| P25 | tldw_chatbook/app | TldwCli._init_prompts_service | prompts_db_path.parent.mkdir(parents=True, exist_ok=True) | migrated | app.prompts_parent | remove_custom_creation | Startup delegates parent policy to the configured default/custom path boundary. |
| P26 | tldw_chatbook/Notes/Notes_Library | NotesInteropService.__init__ | self.base_db_directory.mkdir(parents=True, exist_ok=True) | migrated | notes.library_parent | secure_default | Secure the application-owned per-user database root without changing a custom namespace. |
| P28 | tldw_chatbook/runtime_policy/server_parity_state | build_server_parity_state_repositories | resolved_data_dir.mkdir(parents=True, exist_ok=True) | migrated | runtime.server_parity_parent | secure_default | Preserve the lexical file-backed repository directory; secure the default and require a trusted custom namespace. |

## Explicit exclusions

| ID | Module | Symbol | Exclusion |
| --- | --- | --- | --- |
| X01 | tldw_chatbook/Widgets/Tamagotchi/tamagotchi_storage | JSONStorage._create_backup | Copies a JSON adapter file, not a SQLite database or sidecar. |
| X02 | tldw_chatbook/DB/Client_Media_DB_v2 | create_incremental_backup | No-op placeholder; it creates no backup artifact. |
| X03 | tldw_chatbook/DB/Client_Media_DB_v2 | create_automated_backup | No-op placeholder; it creates no backup artifact. |
| X04 | production tree | aiosqlite.connect | No production `aiosqlite.connect` owner exists. |

The migrated boundary retains 89 classified connection sites and thirty-three
classified backup/restore operations. The centralized filesystem seam owns
three raw `sqlite3.connect` calls inside `DB/private_sqlite.py`. One separate
raw call in `TTS/profile_sqlite_policy.require_native_close_policy_support` is
admitted only as an argument-free capability probe whose source is guarded to
contain exactly `sqlite3.connect(":memory:")`, with no keywords, forwarded
input, file, URI, or variable target. That probe creates no filesystem owner
and therefore has no `C` row or registry entry. The child-only immutable proof
call is separately admitted by the exact pinned-descriptor AST guard described
above, not by a general raw-connection exemption.

Both direct `Connection.backup()` calls are qualified by exact module, symbol,
receiver and multiplicity. `DB/private_sqlite._backup_pages` invokes
`source.backup()` for the existing centralized operations. When that source is
the quiescent ChaChaNotes connection, virtual dispatch reaches
`DB/base_db._QuiescentSQLiteConnection.backup`, whose `super().backup()` holds a
use reservation for the same operation and releases it in `finally`. The wrapper
does not open a destination or grant another owner backup authority. Negative
scanner controls reject extra, duplicate, moved, receiver-changed and
other-module calls; real SQLite tests cover reservation release after success
and callback failure. Settings has no SQLite database `shutil.copy2()` site.
## Core complete recovery authority (TASK-31989)

`recovery.core.*` is a separate installed backup policy for the five core stores.
The ordinary selective export and operational-store exclusions remain unchanged.
Only the reviewed frozen factory may dispatch these IDs dynamically; the AST guard
checks exact symbols, expressions and factory membership, including negative cases.
Capture requires the fixed bootstrap authority, verified selected bindings, all
source namespaces and `bootstrap.unbound`. Every returned native SQLite handle is
retired before capture scope exit. See [core owner qualification](backup-recovery-core-owners.md).

## Installed operational recovery qualification (TASK-31991)

| C67 | tldw_chatbook/Backup_Recovery/sqlite_adapters | _WorkspacesAdapter.validate | recovery.operations.workspaces | private_file, read_only_uri | exact installed schema/history validation | Migrated via `connect_private_sqlite`. Literal owner authority; no constructor or replay. |
| C68 | tldw_chatbook/Backup_Recovery/sqlite_adapters | _AgentRunsAdapter.validate | recovery.operations.agent_runs | private_file, read_only_uri | exact installed schema/history validation | Migrated via `connect_private_sqlite`. Literal owner authority; no constructor or replay. |
| C69 | tldw_chatbook/Backup_Recovery/sqlite_adapters | _SubscriptionsAdapter.discover / _SubscriptionsAdapter.validate_dependencies / _SubscriptionsAdapter.validate | recovery.operations.subscriptions | private_file, read_only_uri | exact installed schema/history validation | Migrated via `connect_private_sqlite`. Literal owner authority; no constructor or replay. |
| C70 | tldw_chatbook/Scheduling/recovery | _ScheduledTasksAdapter.validate | recovery.operations.scheduled_tasks | private_file, read_only_uri | exact installed schema/history validation | Migrated via `connect_private_sqlite`. Literal owner authority; no constructor or replay. |
| C71 | tldw_chatbook/Notifications/recovery | _NotificationsAdapter.validate | recovery.operations.notifications | private_file, read_only_uri | exact installed schema/history validation | Migrated via `connect_private_sqlite`. Literal owner authority; no constructor or replay. |
| C72 | tldw_chatbook/Notifications/recovery | _EventsAdapter.validate | recovery.operations.events | private_file, read_only_uri | exact installed schema/history validation | Migrated via `connect_private_sqlite`. Literal owner authority; no constructor or replay. |
| C73 | tldw_chatbook/Sync_Interop/recovery | _SyncAdapter.validate | recovery.operations.sync | private_file, read_only_uri | exact installed schema/history validation | Migrated via `connect_private_sqlite`. Literal owner authority; no constructor or replay. |
| C74 | tldw_chatbook/Notes/recovery | _FileNotesAdapter.validate | recovery.operations.file_notes | private_file, read_only_uri | exact installed schema/history validation | Migrated via `connect_private_sqlite`. Literal owner authority; no constructor or replay. |
| C76 | tldw_chatbook/Agents/recovery | _RunLogs.discover | recovery.operations.agent_logs | read_only_uri | exact installed schema/history validation | Migrated via `connect_private_sqlite`. Literal owner authority; no constructor or replay. |
| C77 | tldw_chatbook/Kanban_Interop/recovery | _KanbanAdapter.validate | recovery.operations.kanban | private_file, read_only_uri | exact installed schema/history validation | Migrated via `connect_private_sqlite`. Literal owner authority; no constructor or replay. |
| C78 | tldw_chatbook/Notes/recovery | _SyncBindings.validate | recovery.operations.note_bindings | read_only_uri | exact installed schema/history validation | Migrated via `connect_private_sqlite`. Literal owner authority; no constructor or replay. |

| B26 | tldw_chatbook/Backup_Recovery/sqlite_adapters | _WorkspacesAdapter.capture | recovery.operations.workspaces | private_file, read_only_uri | copy_private_sqlite | Migrated via `copy_private_sqlite`. Exact checked maintenance snapshot; historical claims remain inactive. |
| B27 | tldw_chatbook/Backup_Recovery/sqlite_adapters | _AgentRunsAdapter.capture | recovery.operations.agent_runs | private_file, read_only_uri | copy_private_sqlite | Migrated via `copy_private_sqlite`. Exact checked maintenance snapshot; historical claims remain inactive. |
| B28 | tldw_chatbook/Backup_Recovery/sqlite_adapters | _SubscriptionsAdapter.capture | recovery.operations.subscriptions | private_file, read_only_uri | copy_private_sqlite | Migrated via `copy_private_sqlite`. Exact checked maintenance snapshot; historical claims remain inactive. |
| B29 | tldw_chatbook/Scheduling/recovery | _ScheduledTasksAdapter.capture | recovery.operations.scheduled_tasks | private_file, read_only_uri | copy_private_sqlite | Migrated via `copy_private_sqlite`. Exact checked maintenance snapshot; historical claims remain inactive. |
| B30 | tldw_chatbook/Notifications/recovery | _NotificationsAdapter.capture | recovery.operations.notifications | private_file, read_only_uri | copy_private_sqlite | Migrated via `copy_private_sqlite`. Exact checked maintenance snapshot; historical claims remain inactive. |
| B31 | tldw_chatbook/Notifications/recovery | _EventsAdapter.capture | recovery.operations.events | private_file, read_only_uri | copy_private_sqlite | Migrated via `copy_private_sqlite`. Exact checked maintenance snapshot; historical claims remain inactive. |
| B32 | tldw_chatbook/Sync_Interop/recovery | _SyncAdapter.capture | recovery.operations.sync | private_file, read_only_uri | copy_private_sqlite | Migrated via `copy_private_sqlite`. Exact checked maintenance snapshot; historical claims remain inactive. |
| B33 | tldw_chatbook/Notes/recovery | _FileNotesAdapter.capture | recovery.operations.file_notes | private_file, read_only_uri | copy_private_sqlite | Migrated via `copy_private_sqlite`. Exact checked maintenance snapshot; historical claims remain inactive. |
| B35 | tldw_chatbook/Kanban_Interop/recovery | _KanbanAdapter.capture | recovery.operations.kanban | private_file, read_only_uri | copy_private_sqlite | Migrated via `copy_private_sqlite`. Exact checked maintenance snapshot; historical claims remain inactive. |

## Installed durable-file reference authority (TASK-31992)

| C79 | tldw_chatbook/TTS/recovery | _Profiles.validate | recovery.files.tts | private_file, read_only_uri | exact installed TTS schema 4 validation | Migrated via `connect_private_sqlite`. Literal owner authority; no runtime constructor or migration replay. |
| C80 | tldw_chatbook/Persona_Visual/recovery | _Assets._references | recovery.files.persona | read_only_uri | core schema 42 qualified current and retained locators | Migrated via `connect_private_sqlite`. Read-only reference proof; no publication authority. |
| C81 | tldw_chatbook/TTS/profile_repository | TTSProfileRepository._worker_create_recovery_backup | tts.profile_recovery | private_file | exact caller-owned recovery destination | Migrated via `connect_private_sqlite`. Existing literal policy; actual outer record retains destination close uncertainty independently of public restore result. |
| B36 | tldw_chatbook/TTS/recovery | _Profiles.capture | recovery.files.tts | private_file, read_only_uri | copy_private_sqlite | Migrated via `copy_private_sqlite`. Checked maintenance snapshot includes clone-reference BLOBs. |

`_CoreAdapter.discover` additionally reads qualified core schema 42 using literal
`recovery.core.chachanotes` to derive present reference groups; it does not change
the existing C/B owner policy or admit an arbitrary dynamic call site.

## Recovered media catalog (TASK-31994, ADR-126)

| C82 | tldw_chatbook/Backup_Recovery/recovered_media | RecoveredMedia._connection | recovered.media | private_file | finite catalog/file lifecycle | Migrated via `connect_private_sqlite`. Native connection holds admission through publication or retirement; no cached worker connection. |
| C83 | tldw_chatbook/Backup_Recovery/recovered_media | _RecoveredAdapter.validate | recovery.recovered_media | private_file, read_only_uri | installed v1 catalog validation | Migrated via `connect_private_sqlite`. Exact schema and tombstone/reference validation, no media decoding. |
| C84 | tldw_chatbook/Backup_Recovery/recovered_media | _RecoveredAdapter.discover | recovery.recovered_media | private_file, read_only_uri | catalog-owned payload discovery | Migrated via `connect_private_sqlite`. Baseline payloads independent of temporary-media selection. |
| C85 | tldw_chatbook/Backup_Recovery/recovered_media | _RecoveredAdapter.validate_dependencies | recovery.recovered_media | private_file, read_only_uri | validated catalog to payload dependency group | Migrated via `connect_private_sqlite`. Registered SHA256/size checked against staged candidates; deleted rows need valid tombstones. |
| B37 | tldw_chatbook/Backup_Recovery/recovered_media | _RecoveredAdapter.capture | recovery.recovered_media | private_file, read_only_uri | copy_private_sqlite | Migrated via `copy_private_sqlite`. Existing native maintenance scope and page-progress checks remain mandatory. |

## Restricted imported SQLite validation (TASK-31996, ADR-126)

| C86 | tldw_chatbook/Backup_Recovery/sqlite_validation | _open_recovery_validation | recovery.validation | private_file, read_only_uri | disposable staged import inspection and installed migration | Migrated via `open_recovery_validation`. DB compatibility wrapper delegates the complete operation to the restricted-validation owner; physical connectors remain live DB ports. Explicit installed logical owner lookup, mandatory security primitives, one restricted candidate connection. No live resource enrollment, ordinary repository, or unrestricted retry. |
| C87 | tldw_chatbook/DB/recovery_workflow_schema | open_installed_schema | recovery.validation_schema | memory | exact installed schema reference and fixed migration catalog | Migrated via `connect_private_sqlite`. The restricted validator delegates its reference open here. Only frozen installed SQL enters this memory database; candidate SQL is compared before metadata/version/domain inspection. |
| C88 | tldw_chatbook/Backup_Recovery/credentials | _rewrite_database | recovery.credentials | private_file | fresh staged credential-free logical reconstruction | Migrated via `connect_private_sqlite`. Exact installed catalog from restricted validated source, explicit hidden rowids and parameterized rows, installed triggers created after data copy, then restricted output validation. Never opens a live destination or copies freed pages/sidecars. |
| C89 | tldw_chatbook/Backup_Recovery/recovered_media | _RecoveredAdapter.validate_restore_dependencies | recovery.recovered_media | read_only_uri | staged catalog to archive-relative payload dependency group | Migrated via `connect_private_sqlite`. Literal installed owner, checked schema and parameter-free ready-asset read; explicit logical edges and relative topology select staged payloads for size/digest validation. No original absolute path or live destination authority. |
| C90 | tldw_chatbook/Backup_Recovery/rag_projection_validation | _preflight | recovery.rag_projection_validation | read_only_uri | disposable installed Chroma metadata before native candidate open | Migrated via `connect_private_sqlite`. Exact literal read-only policy, immutable disabled so copied WAL remains visible, checked private path and restricted exact schema/locator inspection. Only disposable copies enter; no ordinary runtime enrollment, live root, centralized backup or recovery capture authority. |
| C91 | tldw_chatbook/Backup_Recovery/rag_indexing | _Indexing.validate | recovery.rag_indexing | read_only_uri | exact current staged indexing-state validation | Migrated via `connect_private_sqlite`. Fixed installed owner, exact SQLite schema and private candidate path; no vector engine or runtime constructor. |
| B38 | tldw_chatbook/Backup_Recovery/rag_indexing | _Indexing.capture | recovery.rag_indexing | private_file, read_only_uri | copy_private_sqlite | Migrated via `copy_private_sqlite`. Checked maintenance scope and cancellation guard retain native source and destination authority. |

The candidate entry compares complete ordered catalogs plus columns, autoindexes,
indexes, views and FTS/shadow metadata. It checks versions, integrity, foreign keys
and existing owned BLOB/domain rules. Research v0→v1 is the installed supported
migration; it runs transactionally on the same restricted candidate connection
and repeats validation before commit. Cancellation and statement/deadline budgets
interrupt work without suppressing rollback. Extension loading, ATTACH, ordinary
writes, unsafe functions and schema-trust changes are refused. Limits include
64 MiB values/rows, 1 MiB SQL, 250,000 compiled operations and a 2 MiB page cache.
Each check may run 5 million progress steps plus 8 per byte of the candidate, and
the whole validation 30 seconds plus 1 microsecond per byte of the validating
thread's processor time. A non-empty `-journal` beside a candidate opened for
writing, or a non-empty `-wal` beside a restore candidate, is refused.

The caller supplies a disposable private staged path, never a live destination.
Cross-owner asset bytes require the executor's staged dependency map and are
checked by existing dependency validation; this single-candidate interface cannot
resolve those paths and never opens them. Source/profile binding remains Task20.

C75 and B34 are retired: current Notes device-local state is explicitly excluded
from centralized backup. Its ordinary `notes.sync_state` owner remains in C50.

| C92 | tldw_chatbook/DB/Workflows_DB | WorkflowsDB.__init__ | workflows.local | private_file, memory | authoring read/write | Migrated via `connect_private_sqlite`. Private definitions, immutable revisions and recoverable drafts; existing v1-v4 migration bytes retained. No execution API, runtime lock, or centralized backup authority. |

Workflow authoring (C92) uses only the existing checked connection factory.
Its v1-v4 schema preserves historical file compatibility; no execution lock or
execution API is initialized. It is excluded from centralized backup.

## Managed plugin registry (TASK-32669, ADR-162)

| C93 | tldw_chatbook/Plugins/registry | PluginRegistry.__init__ | plugins.registry | private_file, memory, read_only_uri | owner-gated mutation and validated secondary browsing | Migrated via `connect_private_sqlite`. Exact v1 schema and integrity validation. Disk mutation requires the acquired runtime owner. No centralized backup authority. |
| C94 | tldw_chatbook/Plugins/registry | PluginRegistry._reference_schema | plugins.registry | memory | installed schema reference | Migrated via `connect_private_sqlite`. Only packaged SQL enters; no execution or backup authority. |

## Guardian installed recovery (TASK-34792, ADR-204/126)

| C95 | tldw_chatbook/DB/recovery_dreams_guardian | _GuardianAdapter.validate | recovery.operations.guardian | private_file, read_only_uri | exact installed Guardian v1/v2 schema/history validation | Migrated via `connect_private_sqlite`. Immutable measured catalogs; no runtime constructor or authority inference from current rules. |
| B39 | tldw_chatbook/DB/recovery_dreams_guardian | _GuardianAdapter.capture | recovery.operations.guardian | private_file, read_only_uri | copy_private_sqlite | Migrated via `copy_private_sqlite`. Owner-checked private snapshot; restored rules and history remain inactive until explicit approval. |

| C96 | tldw_chatbook/DB/recovery_dreams_guardian | _DreamsAdapter.validate | recovery.operations.dreams | private_file, read_only_uri | exact installed historical Dreams v1–v6 catalogs | Migrated via `connect_private_sqlite`. Complete measured catalogs and positive historical version markers; no runtime reference-store construction. |
| B40 | tldw_chatbook/DB/recovery_dreams_guardian | _DreamsAdapter.capture | recovery.operations.dreams | private_file, read_only_uri | copy_private_sqlite | Migrated via `copy_private_sqlite`. Owner-checked private snapshot preserves historical data; restoration grants no automatic execution. |

ADR-232 adds one exact restricted-validation caller, not a new SQLite owner:
`DB/recovery_response_rules.py::prepare_imported_candidate` resolves only the
installed `db.chachanotes.primary` adapter, validates that same disposable
candidate without migration, and opens it via `open_recovery_validation` with
restrictions. Its preparation flag permits only binding state/revision and
assessment state/JSON updates. This path is selected-import preparation only;
internal rollback does not disable local rules. The private-call census pins
this symbol, literal adapter selection, candidate argument, and validation call.

TASK-40135/40136 add a second one: `Personal_Context/recovery.py::stamp_restored_key`
opens the staged Personal Context copy (already validated against the exact
catalogs) via `open_recovery_validation(OWNER, candidate, writable=True,
with_restrictions=True)`; its `stamping_key_account` flag admits only an `UPDATE`
of `profile_meta.key_account`, to a fresh restore account or the
`recovery:setup_required:<reason>` marker. The census pins the symbol, the
literal `OWNER` and the call.

| C98 | tldw_chatbook/DB/Workspace_Project_Index_DB | WorkspaceProjectIndexDB._open_connection | db.workspace_project_index | private_file | derived cache read/write | Migrated via `connect_private_sqlite`. Through SQLiteStoreKernel. Opaque workspace/binding accounting parent, complete-key namespace children, and stable per-authority native lifetime files. All nested DB, sidecar, control, and lease bytes are excluded from centralized backup payload; the service retains storage admission until native worker and DB owner-thread retirement. Fresh v2 uses incremental reclamation; binding-wide Clear preserves DB identity, control history, and stable lease files. |

## Managed plugin backup (TASK-40132, ADR-126)

The runtime `plugins.registry` owner keeps no backup authority. Backup reads and
copies the registry through its own recovery owner, which only the installed
`plugins` backup owner in `Plugins/backup.py` uses.

| C99 | tldw_chatbook/Plugins/backup | _Plugins._inspect | recovery.plugins.registry | private_file, read_only_uri | exact installed v5 registry catalog and live plugin-process check | Migrated via `connect_private_sqlite`. Frozen measured catalog; reads only the `processes` states to refuse capture while a plugin process may run. No runtime owner or registry construction. |
| B41 | tldw_chatbook/Plugins/backup | _Plugins.capture | recovery.plugins.registry | private_file, read_only_uri | copy_private_sqlite | Migrated via `copy_private_sqlite`. Holds the plugin runtime lock and the checked maintenance scope; committed WAL frames fold into the snapshot. Restored plugins stay inactive until plugin authority recovery approves them. |

## Personal Context backup (TASK-40134, ADR-126)

The runtime `personal_context.repository` owner keeps no backup authority. Backup
validates and copies the repository through its own recovery owner, which only the
installed `personal_context.repository` backup owner in `Personal_Context/recovery.py` uses.

| C100 | tldw_chatbook/Personal_Context/recovery | _validate_repository | recovery.personal_context.repository | private_file, read_only_uri | exact installed v9 repository catalogs and first-link marker check | Migrated via `connect_private_sqlite`. Frozen measured catalogs (`REPOSITORY_SCHEMAS`); version from `personal_context_schema`; reads only the freeze and rebaseline markers to refuse mid-link capture. No repository construction, no key. |
| B42 | tldw_chatbook/Personal_Context/recovery | _capture_repository | recovery.personal_context.repository | private_file, read_only_uri | copy_private_sqlite | Migrated via `copy_private_sqlite`. Checked maintenance snapshot of ciphertext rows; committed WAL frames fold into it. The key travels only as an encrypted credential record; a replace restore publishes the copy with a fresh key account or the recovery marker (TASK-40135). |
| C101 | tldw_chatbook/Personal_Context/recovery | _archived_key | recovery.personal_context.repository | memory | restore plan and pre-publication key check (TASK-40135) | Migrated via `connect_private_sqlite`. An in-memory image of the archived copy (header set to rollback journal; nothing on disk), read only to authenticate a candidate key against its manifest head. |
| C102 | tldw_chatbook/Personal_Context/recovery | verify_restored_key | recovery.personal_context.repository | private_file, read_only_uri | published repository after restore (TASK-40135) | Migrated via `connect_private_sqlite`. Read-only: authenticates the manifest head with the key its fresh account holds; no repository construction. |
| C103 | tldw_chatbook/Personal_Context/repository_keys | stored_restore_marker | personal_context.restore_marker | read_only_uri | live repository's `profile_meta.key_account` when no secure keyring exists (TASK-40136; PR3534 dependency correction) | Migrated via `connect_private_sqlite`. Read-only; returns a `recovery:setup_required:<reason>` marker or nothing, so the restore's reason shows instead of the keyring's refusal. Never creates the database; no key, backup or capture authority. Preserves the source mode. |

## Light-surface upgrade signals (TASK-34100.5.3.2)

| C104 | tldw_chatbook/Agents/full_agent_tools_upgrade | _read_runs_signal | agents.full_agent_tools_upgrade | read_only_uri | one-time agent-use detection | Migrated via `connect_private_sqlite`. The once-per-profile Full agent tools upgrade reads whether an existing runs database (the Console's sibling `agent_runs.db`, and the served mobile companion's `mobile/runs.db`) holds a live sub-agent definition, a sub-agent run or a non-light tool-call step that was not refused, without creating, migrating, reconciling or writing it (an absent file is no signal). A progress-handler time budget bounds the read; the read-only WAL view includes committed frames. No backup or recovery authority. |

## Workspace project index peer preflight

| C105 | tldw_chatbook/DB/Workspace_Project_Index_DB | WorkspaceProjectIndexDB._probe_peer | db.workspace_project_index | read_only_uri | existing-only peer catalog preflight | Migrated via `connect_private_sqlite`. Serial, must-exist mode=ro inspection of each validated namespace before a write-capable group unit opens its target; native close and inventory precede the next peer or target. The absent-gate legacy bootstrap uses the same read-only site to refuse existing v4 without creating control. |

## Local Calendar parity (PR #3019, ADR-353 / ADR-126)

| C106 | tldw_chatbook/Calendar_Interop/local_calendar_db | LocalCalendarDB._open_connection | calendar.local | private_file, memory | read/write | Migrated via `connect_private_sqlite`. Through SQLiteStoreKernel. Preserve `:memory:` and route private files through the checked seam. |
| C107 | tldw_chatbook/Calendar_Interop/recovery | _CalendarAdapter.validate | recovery.operations.calendar | private_file, read_only_uri | exact installed schema/history validation | Migrated via `connect_private_sqlite`. Literal owner authority; no constructor or replay. |
| B43 | tldw_chatbook/Calendar_Interop/recovery | _CalendarAdapter.capture | recovery.operations.calendar | private_file, read_only_uri | copy_private_sqlite | Migrated via `copy_private_sqlite`. Exact checked maintenance snapshot; historical claims remain inactive. |

## Canonical Console Library readers (TASK-36767, ADR-244)

| C108 | tldw_chatbook/DB/ChaChaNotes_DB | CharactersRAGDB._get_thread_connection | db.chachanotes.read | read_only_uri | existing canonical current schema only | Migrated via `connect_private_sqlite`. Ordinary storage admission and Core participant custody; must-exist SQLite read-only, no migration or execution authority. |
| C109 | tldw_chatbook/DB/Client_Media_DB_v2 | MediaDatabase._get_thread_connection | db.media.read | read_only_uri | existing canonical current schema only | Migrated via `connect_private_sqlite`. Ordinary storage admission and Media participant custody; active/trash filtering and physical retirement remain native. |

| C110 | tldw_chatbook/Backup_Recovery/profile_paths | _open_runs_history | db.agent_runs.read | read_only_uri | canonical run history without initialization or reconciliation | Migrated via `connect_private_sqlite`. Existing module-owned read role; physical execution fence grants no reader write authority. |
| C111 | tldw_chatbook/Backup_Recovery/mobile_consolidation | _open_preview_read | recovery.mobile.preview | read_only_uri | native discovery snapshots under maintenance custody | Migrated via `connect_private_sqlite`. Fixed read-only connection; callers retain discovery scope, restrictions, cancellation and exact terminal schema/hash checks. |
| C112 | tldw_chatbook/Backup_Recovery/mobile_consolidation_recovery | _open_completion_read | recovery.mobile.completion.read | read_only_uri | ordinary admitted canonical completion/schema reads | Migrated via `connect_private_sqlite`. Fixed non-immutable read-only must-exist connection and same accounting/custody; SQLite SHM coordination allowed, no SQL writes, capture or backup authority (ADR-244 R160). |

ADR-244 candidate validation uses `sqlite_validation._open_installed_candidate`:
resolve a frozen installed owner before the existing restricted read-only seam,
forward cancellation and physical custody unchanged, and retain caller-owned
schema/version/hash/citation checks and accounting. The source guard pins the
helper's complete structure and rejects writable, unrestricted, unqualified,
cancellation-dropping or custody-dropping variants. It adds no role or budget.

## Fixed incompatible-preview metadata guards (ADR-244 R171–R173)

| C113 | tldw_chatbook/DB/ChaChaNotes_DB | _reject_incompatible_preview_target | db.chachanotes.read | read_only_uri | fixed live metadata refusal before native initialization | Migrated via `connect_private_sqlite`. Existing module-owned read role; must-exist nonimmutable admitted connection, finite SQL/helper deadlines, physical close. |
| C114 | tldw_chatbook/DB/Workspace_DB | _reject_incompatible_preview_target | db.workspaces.preflight | read_only_uri | fixed live metadata refusal before native initialization | Migrated via `connect_private_sqlite`. Module-owned read-only role; no writer/memory/capture/backup/foreign authority; same admission and retirement. |
| C115 | tldw_chatbook/Backup_Recovery/profile_paths | _reject_incompatible_runs_preview | db.agent_runs.read | read_only_uri | fixed live metadata refusal before native initialization | Migrated via `connect_private_sqlite`. Existing module-owned read role; no writer getter, migration or execution grant. |

These refusal guards preserve main and pre-existing WAL identity/mode/content.
Native SQLite SHM coordination and new empty-WAL allocation may occur; files are
retained. No explicit sidecar manipulation or checkpoint is allowed. Mobile
custody retains existing require-private-mode validation without hardening;
ordinary source reads preserve modes. Strict capture/source preservation is unchanged.

## Existing detached normalization exception (ADR-256 / ADR-244 R174)

`Backup_Recovery/detached_layout._normalize_sqlite` delegates to the installed
owner's restricted validation service. The service creates one exclusive private
output, opens it through `DB/private_sqlite._connect_recovery_candidate`, and
copies with the native 64-page cancellation and progress checks. It disables
extensions and trusted schema on the output, closes it physically, and
revalidates the closed copy. This path uses the existing owner role and adds no
C/B row. The semantic AST guard also fixes `_owner_items`' hashed
private target derivation beneath the producer's separate `work/normalized` root.
Source/WAL acquisition, source evidence and publication remain ADR-256 duties.
The global census rejects extra/moved/duplicate opens/backups; mutation controls
reject altered source/target, owner, restriction, cancellation, validation,
private creation, backup receiver/pages/progress, or caller escape.
