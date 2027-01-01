# Database layer

This document describes the SQLite layer: the `BaseDB` infrastructure (private connections, quiescence, semantic-mutation guards), the ChaChaNotes schema and its file-backed migrations, the Media DB and its in-code migrations, the cross-DB patterns (transactions, optimistic locking, soft deletion, FTS5), and the satellite databases.

## Authoritative files

| File | Role |
| --- | --- |
| `DB/base_db.py` | `BaseDB` ABC (path handling, `':memory:'`, client ids, private connections, vacuum, integrity check) plus process-wide machinery: `SQLiteConnectionQuiescenceRegistry`, quiescent connection/cursor wrappers, `_SemanticMutationAuthorization` + `register_semantic_mutation_guard` |
| `DB/ChaChaNotes_DB.py` | `CharactersRAGDB` — conversations, messages, characters, notes, keywords, world books, learning tables (their queries live in `DB/learning_repository.py`, reached as `db.learning`), console policy columns. Schema version is defined by `_CURRENT_SCHEMA_VERSION` |
| `DB/transaction_observer.py` | Managed-transaction completion callbacks, plus the ports through which `CharactersRAGDB` reaches domain code without importing it: semantic-revision coordination, chat-record hashing, and Safe-capture trimming for the v52→v53 migration. Each is a process-wide slot that every composition root installs and that fails closed when empty (TASK-36949.3/.4/.6). `ChaChaNotes_DB` imports no `Chat` module (`Tests/Architecture/test_layer_direction.py`) and no `Sync_Interop` module (`Tests/DB/test_chat_record_hashing_port.py`) |
| `DB/assistant_generation_state.py` | The persisted assistant-generation lifecycle vocabulary and its pure helpers (moved from `Chat/`, TASK-36949.6) |
| `DB/Client_Media_DB_v2.py` | `MediaDatabase` — media items, chunks, transcripts, document versions, chunking templates. Schema v9 |
| `DB/migrations/chachanotes_vN_to_vN+1_*.sql` | File-backed ChaChaNotes migration steps (v16→v67+ present) |
| `DB/store_kernel.py` | `SQLiteStoreKernel` mixin — the one held-connection/transaction implementation (ADR-353): autocommit held thread-local connections, 30s liveness probe, BEGIN IMMEDIATE `transaction()` with BaseException rollback, participants wiring. A new handle is refused and closed when backup admission closes during its open or its setup (TASK-41035). `RAG_Indexing_DB`, `Workspace_DB`, `AgentRuns_DB`, `Library_Collections_DB`, `ClientNotificationsDB`, `Guardian_DB`, `Dreams_DB` and `Workspace_Project_Index_DB` consume it; Guardian and Dreams repeat the two checks in their own setup; Dreams retains BaseDB `db.base` provenance, before/after setup admission and operation deadlines, without a new schema or role; remaining stores migrate one per PR |
| `DB/sql_validation.py` | Identifier validation (`escape_identifier`, `validate_table_name`, `validate_column_name`) |
| `DB/Prompts_DB.py`, `Evals_DB.py`, `Subscriptions_DB.py`, `AgentRuns_DB.py`, `Library_*_DB.py`, `RAG_Indexing_DB.py`, `Workspace_DB.py`, `VisualIdentity_DB.py`, `Chunking_Lab_DB.py` | Satellite databases |

Note: the "schema v37" figure that circulates in older docs is stale — read `_CURRENT_SCHEMA_VERSION` in `DB/ChaChaNotes_DB.py` for the current version.

## BaseDB infrastructure

- **Private connections** (`connect_private_sqlite`) harden the SQLite build for user-data files. The POSIX file helper and its parent share the length-prefixed reader in `DB/private_sqlite_protocol.py`. It bounds each payload at 64 KiB before reading it. Each side enforces its own deadline, and the parent retains the child until reaping (ADR-125).
- **Finite Workspace reads**: registry `get_workspace`, `list_workspaces` and `get_runtime_binding` use `operation_owned_connection` to retire newly acquired exact file-backed handles on their producer thread. The binding read includes Default-binding repair; borrowed handles/transactions and custom/in-memory owners keep their lifetimes. Awaiter cancellation does not retire a running callback (ADR-353).
- **Quiescence registry**: an exclusive maintenance barrier per canonical file identity. Cursors hold use reservations until result exhaustion; `quiesce_connections()` drains and closes same-file handles so maintenance (vacuum, migration) can run without "database is locked" races.
- **Semantic-mutation guards**: `register_semantic_mutation_guard` registers SQLite functions plus a trace callback and an authorizer that **denies COMMIT/ROLLBACK escape mid-scope** — fail-closed guards consumed by DB triggers protecting console trace/semantic state.

## ChaChaNotes (CharactersRAGDB)

### Schema

Core tables: `character_cards`, `conversations` (TEXT UUID PK, `root_id`, `forked_from_message_id`, character FK), `messages` (with `parent_message_id` for the branch tree), `keywords` / `keyword_collections` + link tables, `notes` (with folders and organization sync ids), `research_quick_note_owner_proofs` (local-only), `sync_log` (trigger-populated change feed for server sync), plus later additions: `world_books`, learning/flashcard tables, `message_attachments`, `message_generation_metadata`, canvas revisions, and the console policy/memory columns (`console_project_context_json`, `console_conversation_memories`, `active_leaf_message_id`).

### Migrations

Steps are `.sql` files under `DB/migrations/`, executed **statement-by-statement through a cursor inside the step transaction** (an earlier `executescript` approach auto-committed and was replaced). Idempotent-replay guards handle re-runs: require-entry-version checks, skip-already-applied `ADD COLUMN`, drop-superseded-trigger. The runner is kept aligned with the folder by test.

Schema 82 (ADR-239) permits tied Canvas sibling sequences without rewriting any
immutable rows. The file-backed 81→82 transaction verifies the exact predecessor
index, replaces its uniqueness with `(canvas_id, sequence, id)` lookup ordering,
adds a unique partial root index, and guards the version update. Fresh installs
replay the same step. Recovery retains every frozen predecessor catalog, all four
v81 lineages and their exact v82 successors, including installed shared-file
Subscriptions catalogs; only those exact catalogs can enable the pure Canvas
payload CHECK during bounded validation. Restricted connections relinquish that
temporary authority before returning.

Schema85 appends local conversation `archived_at` chronology and its archive lookup index after the existing schema83 portrait and schema84 region migrations. Existing immutable Canvas and semantic columns remain unchanged; real archive/restore transitions advance local conversation versions while archive-only writes emit no sync event or payload field. Workspace schema10 follows the schema9 binding-authority migration and adds local `archived_at` and `archive_revision`, preserving unknown historical dates and compare-and-swap restoration. Archive search uses finite operation deadlines through existing BaseDB/SQLiteStoreKernel connection custody, including borrowed transactions.

### ChaChaNotes split history and schema 98

After the common v90, dev v91 installed the sequence-based Console lineage
trigger and dev v92 installed tool preferences. The December 2 v91–97
constructors instead installed Notes replica, publication, review and purge
records, followed by Chat replica and attachment records. A version stamp
alone cannot select the next migration. [ADR-401](../../backlog/decisions/401-converge-native-sync-schema-histories.md)

The native constructor checks the entire installed catalog before applying
the absent history's files in a single transaction. The primary, supported
shared Subscriptions and optional manual Notes graph catalogs qualify by exact
declaration. The three graph objects must all be present with their installed
definitions. `SiteConfigManager` adds its one table, `site_configs`, to whatever
file it is given, so the comparison with the primary catalog leaves out that
table and its index. The constructor checks the merged catalog before stamping 98.
Detached restore uses the same script selection and its restricted connection.
[Installed history selection](../../tldw_chatbook/DB/chachanotes_history.py) ·
[Original populated databases and reopen tests](../../Tests/DB/test_chachanotes_history_convergence.py)

### Patterns (the load-bearing conventions)

- **Transactions**: `with db.transaction(*, immediate=False) as cur:` — thread-local depth counter; the outermost context issues `BEGIN`/`BEGIN IMMEDIATE`. `immediate=True` avoids SQLite's non-retryable deferred-upgrade deadlock for read-then-write flows. Nested contexts defer to the outer; a caller-owned native transaction is borrowed without committing it.
- **Optimistic locking**: mutable rows carry `version`; updates/deletes guard `WHERE id = ? AND version = ?`; mismatches raise `ConflictError`; unique-constraint `IntegrityError` maps to `ConflictError` too.
- **Soft deletion**: `deleted` columns; FTS triggers index only live rows.
- **FTS5**: external-content virtual tables (`notes_fts`, `messages_fts`, `character_cards_fts`) maintained by `_ai/_au/_ad` triggers; query building goes through `Utils/fts5_match_forms` (prefix/AND forms, searchable checks). ChaChaNotes FTS is **trigger-driven** — contrast the Media DB below.
- **Parameterized everything**: identifiers only through `sql_validation`; values always bound; debug param previews are lazy and redactable.

## Media DB (Client_Media_DB_v2)

Tables: `Media` (unique url/content_hash/uuid, `vector_embedding` BLOB, `chunking_status`, version lineages with `prev_version`/`merge_parent_uuid`), `Keywords`/`MediaKeywords`, `Transcripts` (unique per `(media_id, whisper_model)`), `MediaChunks`, `UnvectorizedMediaChunks` (with `chunk_engine_version`, `chunking_template` stamps), `DocumentVersions`, `sync_log`, `ReadingProgress`, read-it-later state, and `ChunkingTemplates` (with server built-ins). Migrations are an **in-code registry**, not SQL files. FTS (`media_fts`, `keyword_fts`) is maintained **in Python**, not triggers.

The single write seam is `add_media_with_keywords`: URL/content-hash dedup with an `overwrite` flag, opt-in `restore_trashed` (only the Library ingest writer passes it — other duplicate matches against trashed rows are skipped), and post-commit post-ingest callbacks that feed RAG indexing.

## Satellite databases (one-liners)

- `Prompts_DB` — prompts + keywords, own migrations to v6, Python-side FTS, soft deletes, expected-version conflicts, and Prompt/Recipe/Mix-in discriminator. The v5-to-v6 file-backed rebuild preserves IDs, sequence, references, indexes, FTS and retained sync history; recovery accepts exact v4/v5 catalogs and migrates staged copies under its restricted authorizer.
- `Evals_DB` — eval tasks/models/runs/results + FTS; version tracked via `PRAGMA user_version` (no version table).
- `Subscriptions_DB` — watchlist/subscription state + briefing provenance; FTS-with-LIKE-fallback at the search boundary ("the search box must never raise into the reader").
- `AgentRuns_DB` — agent run/step records, automatic-work accounting, private Goal history, and native workflow admission/history (schema v33). Multi-instance orphan reconciliation (`DB/agent_run_leases.py`, TASK-48309, ADR-428) coordinates concurrent processes via non-blocking OS advisory lock files and per-run claim files so sibling instances never orphan each other's active runs while `SIGKILL`ed processes are reconciled immediately.
- `Library_Collections_DB` / `Library_Ingest_Jobs_DB` — collections and the durable ingest job queue.
- `RAG_Indexing_DB` — incremental indexing state (see [rag.md](./rag.md)).
- `Workspace_DB`, `VisualIdentity_DB`, `Chunking_Lab_DB` — workspace bindings, visual identity, chunking experiments.

`Agents/workflow_models.py` and `DB/workflow_runs.py` implement the passive portion of [ADR-285](../../backlog/decisions/285-native-phased-agent-workflows.md). Workflow launches and their automatic chains are created together through the existing connection-taking FULL transaction. Immutable request/plan records, normalized phases/tasks, native run/attempt links, decisions, active-interval rows and required results stay in AgentRunsDB; separate control revisions and progress cursors prevent result publication from acting as approval. The passive history store never starts a coordinator, dispatch, startup audit or resume capability.

Plans are limited to 128 KiB, six phases, twelve task definitions and 64 footprint entries per task. Required result slots are reserved before effects, capped at 128 KiB per record, 4 MiB per workflow and 128 MiB across workflow payloads (including retained request/plan/decision bytes). Publication checks exact workflow/attempt/native run ownership; missing mandatory results fail explicitly. Settled result removal retains immutable plans, accounting and reservation tombstones; active, paused, uncertain or physically undrained records cannot be removed. The passive retirement field records an existing native owner's observation and never retires an ExecutionOwner itself.

`agent_runs_v24_to_v25_workflow_runs.sql` introduced passive history; `agent_runs_v25_to_v26_workflow_admission.sql` adds typed planning/execution attempts, task launch claims and interval clock anchors. Versions 27–29 add native checkpoints, change-window records and immutable repair-instruction digests. The installed `DB/recovery_operations.py` owner, frozen `DB/recovery_workflow_schema.py` catalog and narrow `Backup_Recovery/sqlite_validation.py` staging allowlist qualify actual constructor and migration SQL without rewriting historical catalogs. Validators check payload hashes, plan structural rows, reservation capacity and cross-owner references without opening captured binding paths. Recovery contract imports remain constructor-free; restored history and saved decisions grant no execution authority and remain subject to existing recovered-content activation.

`DB/automatic_work.py` now admits `workflow_phase` attempts using the same FULL
transaction and resource reservations as Goal/fleet work. Planning has a nullable
phase reference and explicit purpose, not a fabricated executable plan. Execution
preparation reserves mandatory task-result capacity; task claims expose one native
child reservation and stable requested run ID. Native launch consumes that same
reservation once. Duplicate decision IDs return their original reference; changed
payloads and revoked control revisions refuse.

Workflow active time uses one open interval per workflow, charged through physical
cleanup uncertainty. Positive drain plus durable required results closes an interval;
planning publication and closure commit atomically. Within-phase quiescence closes
only a positively drained interval, retaining acceptance and unlaunched claims;
explicit resume and native provider/child dispatch reopen it transactionally. Planning
failed/cancelled settlement retains statuses `failed`/`closed`, consumed charges and
control revision without publishing a plan; only confirmed drain releases unused
result capacity. Unknown usage refuses closure. Drained review/capacity waits consume no
time. Foreign open intervals retain uncertainty and conservatively exhaust the
captured allowance at startup. When every unknown native row is already
`review_required`, passive accounting returns unknown before importing Console.
Mixed and accepted rows retain the original live-witness evaluation. Goal/fleet absolute deadlines are unchanged. The
phase coordinator must supply the native physical-drain observation; a logical
terminal row or user acknowledgment is insufficient.

Database helpers in `config.py` resolve explicit path overrides first, then profile-aware defaults under `get_user_data_dir()`. Eval private configuration follows the separate effective-config-owned selector described in [evals.md](./evals.md).

## Failure behaviors

| Case | Behavior |
| --- | --- |
| Version mismatch on update/delete | `ConflictError` (optimistic locking) |
| Corrupt/wrong-version store (permission store JSON, not SQLite) | `.bak` + fresh default — never raise out of load |
| FTS5 unavailable | LIKE fallback at search boundaries (Subscriptions pattern) |
| Migration crash mid-step | Step transaction rolls back; statement-by-statement keeps earlier statements of the same step atomic with it |
| Seeded character row vs FTS triggers | The seed row must be inserted after its triggers exist or the first edit raises `SQLITE_CORRUPT_VTAB` (companion repair exists for old DBs) |

## Verified gotchas

1. ChaChaNotes migrations are `.sql` files; the Media DB's are an in-code registry — two different mechanisms in one app.
2. ChaChaNotes FTS is trigger-driven; Media DB FTS is Python-driven.
3. `execute_query(commit=True)` only commits when the connection is not already inside a managed transaction.
4. Only the Library ingest writer restores trashed duplicates; every other writer skips them.
5. The branch tree (`parent_message_id`) plus the local-only `active_leaf_message_id` pointer is what swipes and rewind navigate — see [chat-pipeline.md](./chat-pipeline.md).

The scheduled sync-log retention pass invokes each original DB callback through
`Backup_Recovery.participants.run_finite_local_worker` on its existing worker.
The helper closes newly acquired installed file-backed caches through the
original owner after callback return. Preexisting/foreign caches, transactions,
custom/in-memory owners and uncertain retirement keep their existing custody.

## Related docs

- [chat-pipeline.md](./chat-pipeline.md) — the messages/conversations consumers
- [notes-sync.md](./notes-sync.md) — the notes tables' sync authority
- [media-ingestion.md](./media-ingestion.md) — the Media DB write seam


### Review-boundary wake linkage (ADR281)

Exact AgentRuns recovery catalogs preserve SQL comments as stored data. The
ADR renumbering from ADR-147 to ADR-344 changed native fresh v21/v23 table strings;
`DB/recovery_operations.py` retains both complete native pairs, both fresh v22
chain layouts and their qualified descendants. Validation compares exact SQL;
mixed pairs, changed comments and unknown schemas remain refused. The native
constructor keeps the current ADR-344 form; older databases require no rewrite.

AgentRuns schema25 extends existing `automatic_wake_attempts` with a nullable opaque
`review_boundary_id` and `automatic_review_boundary_claims`. `AutomaticWorkLedger`
validates an in-process host receipt at claim and acceptance; persisted identities
cannot restore that authority. Prepared abort removes its exact active link and
reservation, while accepted/completed/uncertain attempts retain links and charges.
The existing restart audit requires review and cannot recover ephemeral bundles.
Source, report and grant bodies are never stored in this link.

## Console session tool overrides (ADR-375)

ChaChaNotes v92 installs `chachanotes_v91_to_v92_tool_overrides.sql` (through
`DB/ChaChaNotes_DB.py::_migrate_from_v91_to_v92` via `DB/chachanotes_sql_steps.py::run_sql_version_step`),
adding the local-only `console_tool_override_preferences` satellite table
(`conversation_id PRIMARY KEY REFERENCES conversations(id) ON DELETE CASCADE`,
`schema_version = 1`, CAS monotonic `revision >= 0`, and `overrides_json <= 131072`
bytes). Like `console_prompt_mixin_preferences` (v86), the table carries zero
sync triggers, is excluded from sync outbox payloads, is allowlisted in
`DB/sql_validation.py`, and participates in ADR-126 backup/restore
(`DB/recovery_core_schema.py`, `DB/recovery_core.py`, `DB/recovery_operations.py`,
`Backup_Recovery/sqlite_validation.py`). CAS CRUD and fail-closed reads live in
`DB/console_tool_overrides.py`, verified by
`Tests/DB/test_chachanotes_tool_overrides_migration.py`.

## Replacement lineage from stored sequences (TASK-42130)

ChaChaNotes v91 installs
`chachanotes_v90_to_v91_replacement_lineage_by_sequence.sql`. It rewrites
`console_trace_surface_replacements_lineage`, which since v56 walked the
predecessor chain node by node for every replacement row, so a chained
replacement cost links x stored depth (about 38 s of write lock at the
256-link cap). The rewritten trigger makes the same nine checks, but answers
"is X on Y's chain" from X's stored segment and sequence and Y's segment
lineage (one step per fork level), because the node triggers already fix each
chain's shape: one node per segment sequence, each predecessor at sequence - 1
in the same segment or the segment's inherited head, immutable rows, and
foreign keys on every connection. On every state the schema admits, that is
the lineage `ConsoleTraceRepository.read_lineage_surface_nodes` reads by; on a
file where only the node guards were bypassed the two still agree. "Immutable"
holds by convention against `INSERT OR REPLACE`, which fires neither the
no-update nor the GC-gated delete triggers; no product code issues one on a
trace table, and TASK-43080 tracks a guard. The owner guard is recreated
unchanged after it, so it still fires first. No table, column or index
changes.

`Tests/DB/test_console_trace_replacement_lineage_refusals.py` pins every
refusal on v90 and v91; `Tests/DB/test_chachanotes_v91_replacement_lineage_trigger.py`
compares the two triggers' decisions row by row on a forked graph and on
generated fork forests, counts the VM work of one row at depth 64 and 4,096,
and upgrades a real v90 file. The restore sandbox admits only the drop and
create of those two triggers, on their own table, during the v90-to-v91 step
(`Tests/Backup_Recovery/test_lineage_trigger_sandbox.py`).

## Provider-call chains indexed by run_id (TASK-42857)

ChaChaNotes v90 installs `chachanotes_v89_to_v90_trace_call_run_index.sql`,
which adds `idx_console_trace_calls_run_sequence` on
`console_trace_calls(run_id, call_sequence)`. Every earlier index on the table
led with another column, so without `sqlite_stat1` the two chain lookups by
`run_id` walked the whole table: `ConsoleTraceRepository.get_run_origin` (once
per chain the trace walks while it validates a captured send, through
`run_chains`) and `read_next_call_sequence` (once per reservation).
`Tests/DB/test_chachanotes_v56_console_trace_query_plans.py::test_chain_lookups_by_run_id_use_their_index_without_statistics`
plans the statement each method executes, on a fresh file and on one upgraded
from v89, with the index dropped as its negative control. The restore sandbox
admits only that `CREATE INDEX`, on its own table, during the v89-to-v90 step
(`Tests/Backup_Recovery/test_locator_indexes_sandbox.py`).

## Superseded response-revision index dropped (TASK-42544)

ChaChaNotes v89 installs
`chachanotes_v88_to_v89_drop_superseded_response_revision_index.sql`, which
drops v56's partial `idx_console_trace_response_revision`. Since v72 the full
`idx_console_trace_response_links_semantic_revision_exact` on the same column
wins the reads of `console_trace_response_links.semantic_revision_id` without
`sqlite_stat1`. The partial index was maintained on every response-link write
and read by none.
`Tests/DB/test_chachanotes_v56_console_trace_query_plans.py` plans four of them
on a fresh file and on one upgraded from v88: the test's own exact locator
(`RESPONSE_REVISION_LOCATOR`), the semantic-revision policy join
(`SemanticRevisionCoordinator._reachable_policy_ids`), the voice-promotion
locator check (`ChatPersistenceService._voice_promotion_locator_exists`) and the
completed-replay terminal lookup (`ConsoleTraceService._completed_replay_values`).
The last three run the product's own SQL. The restore sandbox
admits only that `DROP INDEX`, on its own table, during the v88-to-v89 step
(`Tests/Backup_Recovery/test_locator_indexes_sandbox.py`). Its census row is
`dropped` (`scripts/check_index_plan_pins.py`), because v56's migration still
creates it.

## Indexed voice-promotion locators (TASK-42517)

ChaChaNotes v88 installs `chachanotes_v87_to_v88_message_locator_indexes.sql`:
one leading-column index for each locator that joined the voice-promotion
census (`chat_persistence_service._VOICE_PROMOTION_*_LOCATORS`) after schema 72.
They are the hook-continuation and machine-follow-up receipts'
`assistant_message_id`/`parent_assistant_message_id`, the four response-rule
tables' `message_id`, and the v86 mix-in attempts' `result_revision_id` (a
revision locator, classified in v88). v72 gave every census locator such an
index so a reconciliation is one indexed search per locator, never a table
scan; these nine planned as `SCAN` until v88.
`Tests/DB/test_chachanotes_v72_voice_trace_provenance_migration.py` pins every
locator's plan without `sqlite_stat1`, on a fresh file and on one upgraded from
v87. The restore sandbox admits the v87-to-v88 step's nine `CREATE INDEX`
statements by name and table only (`Tests/Backup_Recovery/test_locator_indexes_sandbox.py`).

## Spawned child trace segments (ADR-337 amendment, TASK-41310)

ChaChaNotes v87 installs `chachanotes_v86_to_v87_console_trace_child_segments.sql`.
`console_trace_child_segments` links one root-less trace segment per spawned
child run, keyed by the child's provider-call chain, to the parent's owner and
turn. The five owner guards (calls, events, surface nodes, surface replacements,
response links) and `ConsoleTraceRepository.get_effective_owner` resolve a linked
segment to its owner's root lineage. GC roots include the child segments of
attached or retained owners, so they are collected with their owner after
detachment. Fork lineage is unchanged: a child segment is never a fork parent.

## Operational Console prompt mix-ins (ADR-286)

ChaChaNotes v86 installs `chachanotes_prompt_mixins.sql`. The caller-cursor
repository `DB/console_prompt_mixins.py` stores local conversation preferences,
immutable used definitions, attempts and ordered attempt items in four
`console_prompt_mixin_*` tables. Preferences have their own CAS revision; corrupt
or future formats are preserved and unavailable to ordinary saves. Definitions
are bounded by the existing Prompt limits. A digest narrows reuse candidates,
but complete source/version/name/placement/body equality decides reuse.

Attempts retain exact instructions independently of diagnostic capture. Explicit
zero-item records mean recorded-empty; missing marked records, damaged item counts
or invalid snapshots mean unavailable. Body-free `mixin_attempt_id` and
`mixin_snapshot_schema_version` facts live in assistant metadata; an update trigger
preserves them through terminal projections. Active dispatch checkpoints also
carry the nullable schema marker. Legacy unmarked attempts remain distinguishable.

`MixinAttemptContribution` uses the existing transaction writer's narrow
`append_mixin_attempt` capability. Fresh durable acceptance persists staged native
IDs unchanged and passes an exact identity map; promotion passes its existing
native-to-durable map. Legacy contributions retain their separate role aliases.
The contribution's frozen values participate in durable acceptance fingerprints;
bodies are never generic metadata or log fields.

Fork transactions copy each referenced snapshot once into destination ownership,
remap anchors and preserve historical retry markers without copying preferences.
Message deletion nulls anchors; conversation hard purge cascades records. The v86
migration also fixes `conversations_ad` to avoid deleting an already soft-deleted
FTS posting twice. Historical v81–v85 catalogs remain unchanged.

Qualification uses disposable real databases for v85→v86 candidate migration, capture-off restore, temporary promotion, copy/fork and source purge; source candidate bytes remain unchanged during restore validation. The installed-distribution contract checks SQL migration inclusion in both wheel and source archive. These snapshots retain exact instruction content even when diagnostic capture is off: trace deletion alone does not delete operational Retry content. See [QA evidence and limits](../superpowers/qa/2026-11-01-prompt-mix-ins/verification.md).

The migration statement parser and leading-comment scanner live in
`DB/sql_validation.py`; ChaChaNotes supplies its original schema error type.
The public `Prompts_DB.export_prompts_formatted` delegates lazily to
`DB/prompt_export.py`, keeping current DB dependency bindings and legacy export
formats. A filtered selection containing Mix-ins is refused before output creation;
the typed Library/Chatbook export preserves their canonical definition and placement.
Sealed citation row-set comparison lives in
`Chat/citation_artifact_ownership.py` and uses the repository's already acquired
connection; transaction and seal ownership remain on the repository.

## AgentRuns execution and inspection (ADR-244)

File-backed `AgentRunsDB` construction now requires a current
`ConsoleExecutionOwner` before schema initialization or orphan reconciliation.
All mutation methods, transaction entry points (including automatic-work/Goals),
and vacuum require the same owner. In-memory isolated stores require no OS lease.
`AgentRunsDB.open_read_only(path)` opens an existing store through the
`db.agent_runs.read` private-SQLite policy and participants provenance; it never
initializes/migrates schema or sweeps runs, and refuses mutation/recovery.

The stable adjacent lock is never unlinked. After winning it, native private-path
admission securely hardens a trusted owned legacy file to 0600; symlinks, multiple
links, foreign ownership and unsafe parents fail closed. A contender cannot
harden, create or sweep the run store. Ownership is independent of maintenance
admission, which continues to gate all native connections.


## Console remote command evidence (ADR-244)

AgentRuns v32 executes `agent_runs_v31_to_v32_console_command_receipts.sql`
through the native owner and the exact backup migration registry. Its
`command_receipts` repository uses the existing execution lease and SQLite
transaction owner; read-only handles can query without migrating or sweeping.
Rows contain identities, keyed payload fingerprints, monotonic issuance/expiry,
native outcome state and fixed reason codes, never submitted text.

An atomic `claim` returns explicit `inserted` ownership. A pending row does not
permit dispatch. The internal total bound is 4,096 receipts: capacity refuses
new non-idempotent effects. Pre-claim pruning can remove known acceptance,
queue, application or refusal evidence only after expiry in that same owner
clock domain. Prior-owner known outcomes remain queryable after restart; only
at full capacity does a new claim atomically reclaim one oldest known prior-owner
outcome to admit one command. Matching retries reclaim nothing. Pending/unknown
and current-owner valid evidence are never reclaimed under pressure.
A new served owner changes prior pending handoffs to `outcome_unknown`, without
replaying them or changing the original native run/dispatch recovery facts.
Unresolved reads use bounded keyset pages, including receipts for closed chats.


## Imported history authority (ADR-244)

The installed heads are ChaChaNotes 91, Workspaces 11, and AgentRuns 33. Their
file-backed `*_mobile_consolidation.sql` migrations add
`mobile_consolidation_batches(operation_id, source_fingerprint, batch_key,
mapping_json, committed_at)` with primary key `(operation_id, batch_key)`.
AgentRuns and Workspace also own `mobile_import_authority_holds`, keyed by
`(authority_kind, authority_id)` with an operation identity and nullable
`reviewed_at`. These schemas provide native storage; they do not perform imports.
`DB/mobile_import_authority.py` also owns the fixed installed table/column and
typed identity/composite catalog consumed by historical receipt decoding. The
higher recovery planners import those exact canonical values; planning, native
read scopes and capture custody remain outside this DB catalog.

`AgentRunsDB.hold_imported_authority(cursor, operation_id, authorities)` borrows
its active owner transaction, so imported rows, holds and batch evidence can
commit or roll back together. It requires the execution owner and refuses a
foreign cursor. Exact kinds identify native `agent_runs.id` (`run`),
`automatic_work_chains.id` (`chain`), `goal_runs.id` (`goal`),
`automatic_wake_attempts.id` (`wake_attempt`), progress message identity
(`progress`), and `automatic_chat_start_attempts.id` (`chat_start_attempt`).
Holding a chain marks it review-required without rewriting runs or accounting.
`WorkspaceDB.hold_imported_bindings(cursor, operation_id, binding_ids)` similarly
holds exact `workspace_runtime_bindings.binding_id` values. The corresponding
`imported_authority_allowed` / `imported_binding_allowed` methods read exact
holds; `DB/mobile_import_authority.py` adds linked run and allowance-family
checks for automatic consumers. There is no release API: manual work or saving
a binding never constitutes review.


The internal consolidation owner scope in `Backup_Recovery/storage_admission.py`
can construct these three exact installed repositories under native maintenance.
`participants.py` checks the actual tagged repository before core operations and
connection registration; `private_sqlite.py` accepts only the exact native
ChaChaNotes quiescent factory or the native base SQLite factory for its matching
owner/path. Retained cursors and transaction commits revalidate the live grant,
selector binding and object witnesses. Ordinary maintenance constructors and
foreign factories remain refused.

For AgentRuns, `ConsoleExecutionOwner._acquire_consolidation(scope)` accepts only
the actual live native run-owner scope. It uses the ordinary stable adjacent lock,
nonblocking flock and identity/refcount checks. After acquiring that lock, native
consolidation journals any required main/sidecar 0644-to-0600 transition before
constructing the repository. Ordinary acquisition retains its existing hardening
behavior. The native scope holds an execution use through physical SQLite
retirement; a call to `close()` while users remain cannot release the execution fence. No imported
transaction or batch receipt is manufactured by this admission machinery.

The mobile scope supplies an internal `require_private_mode` requirement to the
strict v2 private-SQLite helper request. This is derived from the real bound grant,
not a public connect flag or owner string. Every existing DB/sidecar must already
be 0600 after its journaled transition; a late nonprivate generation refuses
without mutation. The connection seam also rechecks the initial fixed cohort
after helper completion and before SQLite allocation, refusing even a private
replacement generation. The helper leaves absent optional sidecars absent.
Optional-sidecar revalidation during SQLite ownership and native 0600 main-file
creation remain unchanged. Fixed sidecar observations at ownership retirement or
recovery allow ordinary WAL generations to change without weakening permanent DB/ancestor
witnesses or writing per-row journal records.


### Passive imported command history (ADR-244)

`DB/console_command_history.py::_retain_command_history` borrows the actual native
AgentRuns transaction and supplied original `_TraceReadBudget`. It validates fixed
operational-history rows and complete readability before writing children plus a
passive manifest in `mobile_consolidation_batches`. Foreign connections, absent
transactions, duplicate records and repeat retention refuse. The primitive never
commits the caller's transaction; source/mapped-ownership proof and all-owner
readiness belong to the consolidation importer.

The manifest key is `history.command`; children append `:` and the original
command ID. Strict versioned JSON preserves all twelve SQL fields, including raw
epoch/target strings, with original/mapped Run pairs separately represented.
The manifest certifies passive history only, never completion of the Runs owner.

`ConsoleCommandReceiptRepository.list_imported_history(operation_id,
source_fingerprint, *, cursor=None, limit=50)` returns immutable historical DTOs
and a bound continuation. It refuses an already-active transaction and owns a
single deferred read snapshot, including on admitted read-only handles. Missing,
foreign, malformed and incomplete manifests refuse; empty retention is explicit.
It checks count/source/key coverage and each returned record's exact grammar.

SQL BLOB byte lengths gate master/child materialization; children have a 16 MiB
encoded ceiling and pages share one 16 MiB representation allowance covering keys,
metadata, JSON/native decoding and results. Default/max record counts are 50/100.
Allowance pressure returns complete records plus continuation; an individually
unreadable record refuses. These limits are representation admission, not heap
measurement or whole-profile capacity. No full-history JSON is materialized.

Live command lookup, claims, transitions, unresolved queries, invalidation,
pruning and 4,096 capacity still address only `console_command_receipts`.
Passive records have no expiry or new deletion API; database backup/lifecycle and
applicable privacy semantics remain. This component introduces no RunLog reader,
imported-definition activation, schema migration or owner-readiness handoff.

## Read-only SQLite seam qualification

Fixed mobile preview reads are opened by the existing module-owned
`mobile_consolidation._open_preview_read`; installed disposable candidates use
`sqlite_validation._open_installed_candidate`. The latter resolves the installed
owner and forwards the same cancellation/custody objects to restricted read-only
validation. Callers retain their transaction, exact schema, hash and receipt
checks. Structural inventory controls reject changes to owner resolution,
writable/restriction flags and cancellation/custody forwarding. Neither helper
adds a registered role or grants live repository write authority.

The two Notes startup probes use `NotesDeviceStateStore._connect(read_only=True,
must_exist=True)`, retaining their exact SELECT and missing/corrupt error policy.
They do not initialize schema or create a parent/store; each connection and
store closes after observation. The probe result remains startup evidence, not
permission to import or activate Notes sync.

## Native mobile compatibility and preflight (ADR-244)

Integrated ChaChaNotes 92, Workspaces 11, and AgentRuns 33 append mobile
consolidation receipts and holds after all native migrations. Authenticated
legacy sources retain exact physical catalog variants across ChaChaNotes 81–91,
Workspaces 8–10, and AgentRuns 24–25 (including both ADR-147 and ADR-344
AgentRuns SQL variants). Unsupported populated source portrait, review, and
prompt-mixin history refuses before writing; canonical portrait, review,
prompt-mixin, and archive state remains native. Source workspace binding
witnesses, including tombstones, retain their mapped revisions and import holds;
Workspace 8 uses the native revision-1 insertion witness with explicit
provenance rather than fabricating a source row.

`Backup_Recovery/profile_paths.py` owns metadata-only classification and cohort
checks of the actual atomic-selected owner paths. `DB/mobile_preview_lineage.py`
is the canonical compatibility shim. Each native DB constructor repeats its
actual-path guard and retains its own admitted connection and physical close. Known colliding unmerged mobile previews refuse with retained
copy/matching-build guidance. These are refusal checks, never schema acceptance.
Core and Runs reuse native read roles; Workspace owns `db.workspaces.preflight`.
All opens are must-exist, nonimmutable, admitted read-only connections with finite
helper and SQL deadlines and physical close. They see current WAL metadata, issue
no schema/stamp/checkpoint SQL, and do not lend recovery or writer authority.

SQLite may coordinate SHM and create a new empty WAL. Retain those files; main
bytes/identity/mode and every pre-existing WAL remain unchanged. A new nonempty WAL
or modified existing WAL is outside this allowance. Ordinary reads preserve modes;
inside mobile custody the existing helper requires already-private artifacts and
refuses rather than chmod. This exception applies only to the fixed preflight,
not strict capture, legacy-source, ciphertext or rollback preservation. Existing
older-writer quiescence remains required; preflight is no external-writer lock.

Recent ChaChaNotes migration bodies (v81→92) live in
`DB/chachanotes_recent_migrations.py` alongside the file-backed SQL migrations;
the original `CharactersRAGDB` entrypoints, transaction custody and errors remain.

Receipt schema views are loaded lazily inside the existing bounded decoder.
Empty Chat, note and definition censuses still execute their original SQL and
budget checks, without importing the historical schema registry. Actual receipt
validation loads the same canonical table/domain/composite declarations; cached
views and the existing six schema ports preserve their original identities.
Unknown module/import probes do not trigger loading. This changes import timing,
not grammar, checksums, quarantine, native ownership or write authority.

`Backup_Recovery/mobile_runs_history.py::_qualify_history_census` always performs
the first generic sealed-manifest verification and document equality check.
Within the existing registered RowData lifetime, its final revalidation reuses
that frozen tuple/model data while retaining two fresh budgeted whole-seal hashes
and checking current owner, source, partition and encrypted provenance. This
removes one parse/serialization cycle while preserving all four physical hashes,
full fresh inverse-inventory proof and the original native 16 MiB allowance.
Unframed callers retain both generic verifications (ADR-244).
