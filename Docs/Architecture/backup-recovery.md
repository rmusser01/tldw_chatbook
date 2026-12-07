# Backup and recovery

This document describes the ADR-126 complete local backup and restore subsystem: inventory and data groups, admission/quiescing, capture and encrypted archives, replace/isolated restore with journaled publication and encrypted rollback, recovered-media review, and the startup fence. "Recovery" elsewhere (notes-sync crash recovery, server-sync account recovery, fleet worktree recovery) belongs to those subsystems' own docs.

Qualification keeps native identity and operation verdicts fresh on every call. Only parsed installed evidence is cached, by its path and descriptor-verified file generation (device, file identity, size, nanosecond modification and change times). Windows uses native ChangeTime. Changed, missing, malformed or concurrently replaced evidence is refused; a prior refusal is never retained as an authorization cache.

## Authoritative files

| Concern | File | Key symbols |
| --- | --- | --- |
| Service | `Backup_Recovery/recovery_service.py` | `RecoveryService` — one worker composing all engines: backup/restore previews, inspection, extraction, rollback, recovery-copies, profiles |
| CLI + startup unlock | `Backup_Recovery/launcher.py` | `python -m tldw_chatbook.Backup_Recovery` (`inspect / extract / restore / recover / profiles / copies / consolidate-mobile`); `startup_preflight` / `startup_unlock` (master-password prompt, rekey, reset); `minimal_recovery` host |
| Admission | `Backup_Recovery/storage_admission.py`, `admission.py` | `admit_startup()` (called before runtime imports — the fence), `MaintenanceSession`, capture scopes/leases; nested admission forbidden |
| Participants | `Backup_Recovery/participants.py` | `run_finite_local_worker`, installed persistence participants, exact-repository-type → owner-id mapping, participant-coverage requirement |
| Agent worktree directory | `Backup_Recovery/agent_worktree_storage.py` | `prepare_agent_worktrees_base` — ordinary fresh admission for the fixed profile directory while retaining and restoring an enclosing core DB operation |
| Inventory & groups | `Backup_Recovery/inventory.py`, `data_groups.py` | `discover` (no guessed targets on config failure), the 16 `BACKUP_GROUPS` and owner→group map |
| Capture & archives | `capture_service.py`, `capture.py`, `archive_writer.py`, `archive_reader.py` | coherent capture, strict-manifest archive publication, bounded inspection (`CompressionReviewRequired`) |
| Encryption | `crypto.py`, `age_worker.py` | package-owned **age v1**; isolated `python -I` single-scrypt pipe worker; no PATH lookup, no plaintext fallback |
| Restore | `restore_plan.py`, `publication.py`, `journal.py`, `replacement.py`, `later_rollback.py`, `isolated_restore.py`, `inert_extraction.py` | reviewed plans (restore/retire/preserve/issues), journaled publication ("never releases admission"), replace-mode with held original + encrypted rollback, separate-profile restore, inert bytes-only extraction |
| Credentials & copies | `credentials.py`, `rollback_credentials.py`, `recovery_copies.py` | credential-aware staged copies, `--acknowledge-credential-issue`, retained rollback copies |
| Post-restore gating | `activation.py`, `recovered_media*.py` | `execution_allowed` per-owner review gating (imported by app.py), recovered-media review (keep/delete) |
| Profiles | `profile_catalog.py`, `profile_open.py`, `profile_paths.py` | restored-profile locators, open/acknowledge, effective path resolution |
| Schema catalogs | `DB/recovery_core_schema.py`, `DB/recovery_operations.py`, `DB/recovery_goal_schema.py` | exact installed catalogs and migration SQL remain DB-owned |
| SQLite recovery adapters | `Backup_Recovery/core_adapters.py`, `sqlite_adapters.py`, `sqlite_validation.py` | installed discovery/capture/restore coordination and bounded semantic validation; old DB entry points retain compatibility without changing physical SQLite roles |
| UI | `UI/Screens/backup_restore_screen.py` (+state), `app_lifecycle.py` | the in-app Backup & Restore screen; `action_backup_restore` entry (Settings Storage + Overview); `request_recovery_restart` guarded quit → CLI restart |
| Legacy helpers | `Backup_Recovery/settings_backup_helpers.py` | the retired settings-backup UI's surviving contracts (named-DB manifest publication, character-card serialization) kept for tests/TTS-profile backup |

Control root is fixed at `<config dir>/recovery/control` (`service_storage.py`); there is no `[backup]` config section — destinations are chosen per operation.

The fixed agent worktree directory is prepared under its own ordinary native
storage admission. Its no-argument Backup_Recovery helper retains a counted outer
AgentRuns operation, suspends only its discovery during that concrete directory
preparation, then restores and revalidates it. The DB operation never grants
filesystem authority; new acquisition still refuses on pause, profile selection
changes or native private-path checks. A refused preparation returns a typed
worktree storage refusal so the retained parent can terminalize an unstarted run.
See ADR-126/228's TASK-35582 AC23-B amendment.


## Backup creation (dataflow)

1. Settings → Storage "Backup & Restore" (or the Overview button) pushes the screen.
2. Preview → `inventory.discover` over the selected configs; group resolution via the owner→group map (unknown owners get no group).
3. `start_backup` → admission: a `MaintenanceSession` with participant coverage checks → coherent capture (SQLite through lock-safe checked capture).
4. Optional age-v1 encryption via the isolated worker.
5. `write_archive` stages payloads under strict manifest names and publishes atomically; publishing inside a selected external source requires an explicit exclusion.

The preview discovers its sources once, and `start_backup` discovers them four more times (five with selected data
groups). If the profile was replaced earlier, every pass reads that Replace's journal several times.
`journal.share_parsed_records` lets the passes of one preview, or of one backup, share the parsed records: each record
file is still opened and checked on every read, but an unchanged record is parsed once.

## Restore (dataflow)

The version 2 group-scope check validates payload membership before adding synthetic directory IDs. Directory checks then reuse the resulting set of admitted IDs throughout the manifest.

1. `start_inspection` → bounded archive inspection (groups, profiles, scope).
2. `preview_restore(mode = isolated | replace)` → a reviewed plan (`restore/retire/preserve/issues/safety_scope`); the CLI prints it and requires typing `restore`.
3. Replace mode additionally requires verified capability, an explicit `--target-config`, typed confirmation, and a **fresh rollback password**.
4. `start_restore` → journal evidence → `finalize_candidate` (fsync, retire originals); the original capture is held and an encrypted rollback archive created. Unselected stored data is **preserved**, not deleted (ADR-126 rev 4).
5. Post-restore: `activation.execution_allowed` gates features per owner until restored generations are reviewed; recovered media lands under `<user_data>/recovered_media` with a keep/delete review flow.

### ChaChaNotes archives from both schema histories

ChaChaNotes v91 and v92 were released with two different catalogs. The Console
history contains conversation replacement lineage and tool preferences. The sync
history adds Notes receipts and publication state and continues through v97 with
Chat intents and attachment metadata. Restore matches the complete installed
catalog and version before choosing migration files. It checks the merged v98
catalog, foreign keys, Canvas payloads and database integrity before committing.
An interrupted migration rolls back the entire staged transaction.

The same check covers a Subscriptions database that shares its physical file with
ChaChaNotes, including its independent Subscriptions stamp. A database with
manual Note links must carry the shipped link table and both indexes. For a
profile archive, staging checks that the Study, Quiz, Note bindings and Chat
attachment payloads match the selected primary bytes after credential handling.
Those readers then validate the same migrated database. [ADR-401](../../backlog/decisions/401-converge-native-sync-schema-histories.md)

The empty Reading List writer lock beside the selected Collections database and
resumable Media download prefixes beside the selected Media database stay local.
Capture records them as exclusions. Replacing the Collections database preserves
its Reading List lock. The archive includes the Collections bookmark
tables and the Media database's verified original bytes.

### Permanently deleted synced Notes

An enrolled ChaChaNotes v95 library records the home deletion authority, device identity and latest
applied deletion receipt. The local Notes device store, excluded from ordinary backups, independently
retains a content-free receipt for each enrolled source and authority. Before reading restored Notes or
their search results, Chatbook checks the recovery generation, physical source and witnessed receipt.
This also detects an older product database copied back over its original inode after this device
observed a deletion.

A recovered source needs a fresh device enrollment and the home server's complete deletion feed before
its Notes become available. A matching adopted row is removed even if the old backup shows it active.
If the backup predates adoption and the row could be an independent local note with the same ID,
Chatbook keeps it behind the recovery gate and withholds the device acknowledgement pending identity
review. External Markdown files retain their own lifecycle. The home server retains its separate
deletion ledger across restores under ADR-414.

Interrupted operations recover through `recover <operation-id> --finish|--rollback|--abort` with typed confirmation; rollback needs the rollback password; retained copies are listable/inspectable.

## Startup fence and unlock

`admit_startup()` runs before runtime/config imports in `app.py`, `config.py`, `Web_Server/serve.py`, and the `Web_Server` and `RAG_Search` package initializers. Importing the `TTS` package is inert; its `__getattr__` calls the same fence before resolving a requested runtime export. In these entry paths, enrollment failure is a hard `SystemExit("Recovery required: …")`. When config encryption is enabled with a verifier, `startup_unlock` prompts pre-TUI: a wrong-but-readable password offers rekey; an empty one resets encrypted config values (keys removed; chats/notes untouched). Served children refuse the unlock with a plain-language error rather than hanging. Non-unlock recovery reasons get the minimal recovery host. A recovery restart (app → CLI handoff) checks no running operation and no unsaved editors, quits guarded, and spawns a fresh process into the minimal recovery host.

Same-process initialization followers wait on the existing `_changed` condition (TASK-35595). Initializer retirement/error, acquisition close and local-pause cancellation notify under the same lock. The original acquisition/path/provenance checks run at entry and after waking; native admission still follows before any dependent effect. Removing the 10 ms wake timer avoids repeating native path checks under the shared lock while the leader is unchanged. This does not change native cross-process lock polling, deadlines, source validation or lease retirement.

Creation-intent ancestry validation uses the internal visitor of `native_files.pinned_directory` to inspect every existing parent in a single nofollow traversal (ADR-126, TASK-35595). Each descriptor reaches the visitor only after its original owner/mode check and is borrowed only for that call. Missing descendants do not hide existing ancestor intents; visitor errors and native close errors propagate. No settled verdict or directory handle is cached between acquisitions.

## Failure behaviors and boundaries

| Case | Behavior |
| --- | --- |
| Config parse failure at inventory | No guessed targets — discovery yields nothing |
| FIFO/non-regular config | Refused (non-blocking open, regular-file check) |
| Journal/publication crash | Admission never released by record labels; recovery resumes via `recover` |
| Restore without review | `execution_allowed` blocks feature execution per owner |
| Extract request | Inert bytes to a chosen directory — never profile/schema restoration |
| Fresh-install securing failure | `~/.tldw_cli-data` fallback (ADR-127) with a plain-language diagnostic |
| `run_finite_local_worker` cancel | Only that worker's file-backed caches retire; in-transaction/foreign handles survive |

## Native workflow history

AgentRunsDB schema 34 includes immutable plans, decisions, task results, native
verifier checkpoints, change-window references, reservations and active-time
accounting. Complete profile capture carries these required records through
the existing exact-SQL owner catalogs. Optional agent logs may be absent.
Restored history requires current profile activation and explicit Resume
through the current app owner. The original startup audit projects stopped,
drained and uncertain attempts conservatively. A restored approval supplies
history only. Unknown active intervals keep their charge.

The [workflow qualification receipts](../superpowers/qa/2026-11-01-native-phased-agent-workflows/README.md)
identify actual process boundaries, archives and source versions.

## Governing decisions

ADR-126 (`126-complete-local-backup-and-recovery.md`, rev 4 with amendments), ADR-127 (`127-fresh-install-private-data-root-recovery.md`), ADR-125 (`125-lock-safe-private-sqlite-validation.md`). Specs/plans: the `2026-09-07-complete-local-backup-restore*` series, `2026-09-15-selectable-backup-groups*`, `2026-09-12-python-backup-encryption*` (under `Docs/superpowers/{specs,plans}/`). Tests: `Tests/Backup_Recovery/`.

## Verified gotchas

1. Prompt archives at schema v4 and v5 are retained and migrate to v6 on a staged copy; v6 is validated against the installed catalog. The schema catalogs are **exact-SQL**: requalification compares actual installed schema text, not version labels — relabeling is forbidden by the module header.
2. `run_finite_local_worker` closes only caches that worker acquired; exact repository classes confer authority ("subclasses confer no authority").
3. `settings_backup_helpers.py` documents a **retired** UI kept alive by tests and the TTS-profile backup contract — the user-facing surface is the Backup & Restore screen.
4. Restoring an old DB does not auto-activate its contents — imported history stays inert until fresh live claims are allocated.
5. The Settings Storage card warns that path changes apply on next launch (active DB handles keep current paths) — backup/restore works on the admitted set, not mid-flight handles.

`Backup_Recovery/models.py::SchemaPolicy.__post_init__` checks primitive strings
and integers inline and recurses only through exact tuple containers. Repeated
installed policy construction still validates every value in its original order;
no policy or validation verdict is cached. Exact catalogs, version checks,
restricted SQLite connections and native ownership/durability remain unchanged.

## Related docs

- [database-layer.md](./database-layer.md) — the stores being captured
- [server-sync.md](./server-sync.md) — the separate server-sync account/key recovery
- [notes-sync.md](./notes-sync.md) — the notes-sync recovery executor

## Archive chronology schema integration (ADR166)

Core recovery retains the frozen predecessor catalogs and appends exact schema85 successors after the preserved schema81/82/83/84 lineages and installed shared Subscriptions layouts. Canvas payload validation remains limited to those exact catalogs. Restricted backup migration admits only the fixed chat84→85 chronology step and its declared column/index/trigger effects. Workspace backup validation retains the frozen schema 8–10 catalogs and recognizes the exact catalog of every later installed schema through 18, including Studio membership metadata in schema 17 and Research Copy receipts in schema 18. Restricted restore can migrate staged copies through each installed step from 9→10 to 17→18. Capture accepts schema 8. Restore migration starts at schema 9. Existing source, quiescence, payload and native-handle guards remain binding.


Portable detached relocation (ADR-256) records outer publication intent only after
`restore_isolated` has durably written `candidate_staged` and retired its source
lease, before namespace registration or publication. A pre-receipt interruption
leaves an inert retained attempt; a completed outer marker resumes the existing
receipt-bound operation. Malformed or ambiguous older pending states still refuse.

The installed `tamagotchi.config` owner (per-profile since TASK-42000) holds the
profile's `tamagotchi_pets.json` and the `tamagotchi_pets.seeded` marker beside
the selected config, and restores them beside the restored profile's config like
its other settings files. Its exact dated backups are listed as intentionally
excluded (TASK-42114): the store deletes them as it rotates, and a captured
file is registered as an admission root of its own, so capturing them bound
roots that later vanished, after which every admission refused. Archives made
before that hold dated rows; plan time skips them (`restore_plan.plan_restore`,
through the owner's `rotating_copy`), so a restore never recreates them, a
target's own same-named copy is preserved without a collision, and a later
rollback finds no created dated copy to retire. The current pet file still
restores. Portable import lists the dated copies as excluded too
(`detached_layout`). A portable
copy made before pets were per-profile keeps them in the roaming
`tldw_chatbook` folder; detached import takes those only when the profile has
neither its own pet file nor its marker (a dated copy alone does not count, and
stays behind), and reports them as not imported otherwise. Other
files under that roaming folder remain unsupported durable content. After
committed profile validation, both fresh selection and launch derive portable
home/roaming selectors from the attempt, ignoring inherited APPDATA.

Fixed config companions (TASK-42115). The default config folder holds
`recovery-bootstrap`, so it is never an admission root. Files beside a bound
`config.toml` reach admission only as the config route's own members or as the
fixed leaves in `storage_admission._CONFIG_CAPTURE_LEAVES` (owner → {local id:
leaf}): `ui_state.toml`, `recent_emojis.json`, `runtime_policy.json`, and the
pet owner's `tamagotchi_pets.json` and `tamagotchi_pets.seeded`. Capture
(`_config_capture_sources`), Replace publication (`_config_publication_scopes`,
which projects a leaf onto its selector) and later rollback
(`_config_file_relations`, `_created_config_file_targets`) treat each leaf as a
companion of the selector, so a bound profile never registers it as a root; the
pet route's `sibling_selector` makes the footer pet a companion too, and its
dated copies are checked under the companion guard instead of leased (one a
pre-TASK-42114 backup registered is still leased). A later rollback proves a
created leaf as a config file, not as a stage-read created file, and a Replace
or rollback session reads a leaf created after the binding as a companion of
the selector it holds (`storage_admission._session_config_sources`, used by
`preserved_groups._read_scope`). The pet owner lists its marker only while it
exists, so a marker a Replace creates has no target row; its absence stands for
the row in `_config_publication_scopes` and `_config_file_relations`. A
profile's first binding, and a backup of a profile that is not bound yet, still
register each captured config-folder file as a root of its own.

Deleted file roots (TASK-42115). `Admission.register` records each regular-file
root's folder (`file:<folder inode>:<root>`). A registered root is a deleted
file root (`effective_roots.deleted_file_roots`) when it was registered with
that evidence, is absent, and its folder is present, is not a mount point and
is still the registered folder. It holds nothing and scopes exactly its own
path, at every root consumer: grouping (`Admission._groups`, history kept),
publication roots (`Admission._publication_roots`, so finalization coverage),
the recovery journal's staging names and aliases
(`replacement._recovery_staging_roots`, `_groups` under a journal: a root the
journal moved still needs the journal's move proof, and
`_recovery_admission_aliases` passes over only a deleted root it never moved),
containment (`storage_admission._contains_owned_path`, so
activation, the abort, sessions and later rollback), the staging-overlap check,
a bound profile's binding check (`bootstrap._binding`) and capture naming
(`capture_service._capture_names`). Without a journal, a file inside an
enrolled folder root still meets `effective_roots`' alias proof first, with
its profile co-ownership check. Absent folder roots, files whose folder is
gone, replaced or a mount point, roots registered before the evidence existed,
and any root while a remap is pending stay strict. The folder evidence is
an inode number only (TASK-34200 dropped the device), so one residual risk
remains: on a different drive mounted at the same path, a folder at the
registered path whose inode number matches passes for the registered folder.
The mount-point check covers only a file directly in the mounted folder.
`_deleted_file_root_scopes` always reads the default bootstrap root's
registry, so under any other authority an absent root stays strict. While a deleted root exists,
admission evidence is not reused (`_metadata_evidence`), so admission takes the
full derivation.

## Prompt mix-in operational content (ADR-286)

The four conversation-owned `console_prompt_mixin_*` tables belong to the existing
whole-ChaChaNotes backup cohort. They need no sidecar owner, new source authority,
separate data group or reference-counting service. Maintenance capture retains
preferences and exact used bodies even when diagnostic trace capture is off.

The installed v87 catalog adds the child trace segment link table, its three
guards and the five owner guards recreated with the child link
(`CHACHANOTES_V87_SCHEMAS`); disposable candidate migration runs the installed
v86-to-v87 file through the same restricted authorizer, allowing exactly those
objects. The v86 schema catalog includes the operational tables, immutable-row
and marker-preservation triggers, dispatch marker, and corrected conversation FTS
purge trigger. Retained v81–v85 catalogs stay historical. Disposable candidate
migration executes only the installed `chachanotes_prompt_mixins.sql` through the
existing restricted authorizer; validation compares the complete resulting SQL
catalog and foreign keys. Runtime constructors and source files are not used as
restore candidates. Existing restored-profile admission and activation gates
remain authoritative.

## Plugins owner (TASK-40132)

`Plugins/backup.py` installs the `plugins` owner: one tree over `<user data>/plugins`
in the `tools` group, shaped like `recovered.media` (`inventory.sqlite_tree_member`
names each mixed tree's single SQLite member for sidecar declaration and capture
dispatch). `registry.sqlite3` is captured through the `recovery.plugins.registry`
SQLite owner (backup route, WAL folded) against the frozen v5 catalog
`REGISTRY_SCHEMAS`; everything else is raw bytes. Excluded: `runtime.lock`,
`authority-changes.json` (TASK-41105: the advisory change list the coordinator
appends after each commit; replace restore preserves the excluded target file,
so adopting a restored authority can name the changes it undoes; its write's
temporary `authority-changes.json.tmp` too), every set-aside folder `reset-<id>/`
(whole, and kept whole by replace restores through `kept_whole`): setup after a
post-restore reset moves the restored registry, download records, downloads and
package bytes there (TASK-40308, TASK-41107), and setup after a reset outside a
restore moves the old authority's download records and downloads there
(TASK-41108). Also excluded, inside each
`staging/<name>/`, every member but `snapshot/` (an allow-list: only
`snapshot/` and the custody record serve recovery). The owner passes
`_staging_excluded` to the tree walk as `prune`, so each excluded member is one
row whose contents are never listed (a local-source `repository.git` can hold
tens of thousands of files), and replace restore keeps such a directory whole
when the archive excluded it too (`restore_plan`'s unknown-children rule skips
it). A fetch folder the archive lacks that holds excluded members cannot be
retired around them, so `plan_restore` calls `refuse_added_fetch_folders`, which
raises `FetchRemovalRequired` (`plugin_fetch_removal_required`) naming every such
member. The Backup screen, and the recovery CLI's `restore` (TASK-41106: its
`--remove-newer-plugin-downloads` flag, then a typed `remove`), list them with
the shared `fetch_removal_review` text; on the user's confirmation
`remove_fetch_members` deletes exactly those, holding the runtime lock and never
following a link, before the restore is planned again, so they never reach the
safety copy or any archive. The snapshot-only folder and its custody record are
then retired into the safety copy like any other target (TASK-40309, owner
decision 2026-11-12: remove after the user confirms). Capture refuses rather than waits: an unsettled `processes` row or a
held runtime lock reduces the owner to one unavailable root plus a
`writers_active` row, and the inventory adds `plugin_writers_active` after group
selection; each item's copy creates if needed and holds the lock. Restore is in
place only: `staging._config_targets` refuses the owner for a different profile,
`relocate_restore` refuses a registry whose data-root or package paths name
another root (`owner_relocation_unverified:plugins`; the destination root is
resolved as `PluginRuntimeOwner` names it), and detached import refuses
a plugin root by name. The owner is activation-required:
`PluginAdmission.capture` refuses `plugin_restore_review_required` while a restored
generation that lists `plugins` is unapproved, and `PluginService` approves it once
its authority recovery completes. The keyring generation marker is never captured,
so a restored profile without it reports `recovery_required`.

## Legacy mobile history preview and consolidation (ADR-244)

### Preflight and legacy observation

`Backup_Recovery/profile_paths.py::preflight_selected_console_stores` owns
full-cohort selection and read-only compatibility checks. It takes the paths
from the running settings (retaining explicit owner overrides and `:memory:`), so
a `config.toml` saved broken while the app runs does not stop Console. Known colliding
unmerged preview stamps (receipt-bearing Chat v86–v92 previews) refuse before
writer initialization via must-exist, nonimmutable read-only connections
(`db.workspaces.preflight` plus existing Chat/Runs read roles). SQLite may
coordinate SHM and allocate an empty WAL without altering main or pre-existing
WAL bytes, identity, or modes. `DB/mobile_preview_lineage.py` retains canonical
compatibility exports.

`Backup_Recovery/mobile_consolidation.py` observes the three legacy files under
`<user_data_dir>/mobile` independently of canonical DB overrides. Read-only
private SQLite inspection validates exact legacy catalogs (ChaChaNotes v81–v92,
Workspaces v8–v10, AgentRuns v24–v25 including both ADR-147 and ADR-344 SQL
variants) against the installed canonical heads (**ChaChaNotes v101, Workspaces
v16, AgentRuns v34**). A finished import keeps the schema versions it was recorded
with: the startup recheck accepts a store that a later app version has upgraded and
refuses one that is older. Notes, Chat and Research sync state stays with the
canonical profile. Legacy imports cannot create sync bindings. Unknown content, unsupported schemas, unresolved artifact
or physical Git/worktree dependencies, unsafe aliases, and unsupported populated
source portrait, review, prompt-mixin, or tool preference tables refuse before any write. Historical
note file locators remain admitted DB metadata without capturing external files
or activating Notes Sync.

### Service, CLI, and exclusive maintenance admission

`RecoveryService.preview_mobile_consolidation` / `consolidate-mobile --preview`
is strictly observational. `start_mobile_consolidation(...,
destination_confirmed=True, rollback_password=...)` / `consolidate-mobile
--apply` obtains a fresh preview, requires typed `consolidate` confirmation and
an encrypted rollback-archive password, and runs under exclusive ADR-126
maintenance (`MaintenanceSession.prepare_mobile_consolidation`). Required
canonical owners must already be initialized and capturable; optional canonical
Runs and missing parents use journaled exclusive temp-inode creation
(`mobile_path_intended` → `mobile_path_staged` → `mobile_path_observed`) with no
name-only adoption.

Two fixed native capture partitions (legacy source + canonical rollback) run
under one exclusive maintenance session. `session.mobile_consolidation_owner`
yields one bound repository grant (`db.chachanotes.primary`, `db.workspaces`,
`db.agent_runs`); for AgentRuns, `ConsoleExecutionOwner._acquire_consolidation`
holds the OS execution lease through physical retirement and journals any
required 0644→0600 transition before repository construction.

### Planning, writers, and authority quarantine

Inside `_CapturedMobile.consolidate` (`Backup_Recovery/mobile_native_operation.py`),
all planning and qualification run in one call frame on one cumulative
`_TraceReadBudget` before any file publication or owner write:

- **Read & Plan (`mobile_captured_sqlite.py`, `mobile_plan_manifest.py`, `mobile_identity_plan.py`, `mobile_content_*.py`, `mobile_trace_*.py`, `mobile_sync_plan.py`, `mobile_runs_preflight.py`, `mobile_integrated_plan.py`):** Authenticates sealed captures and exact typed scalar row fingerprints, resolves primary/foreign-key identity mappings across Chat/Workspace/AgentRuns domains, verifies trace lineage (including proved detached-owner attach/replay/one-way-detach schedules and native child segments while refusing unproved populated detached traces and `post_dispatch_promoted` voice calls), validates RunLog framing and `agents.history` custody, and computes fixed-point closure over all owners.
- **Reader retirement & atomic owner commits (`mobile_native_rows.py`, `mobile_native_receipts.py`, `mobile_native_history.py`, `mobile_native_sync.py`):** All native readers retire before publication or owner admission. Each Chat, Workspace, and AgentRuns transaction atomically commits mapped rows, typed identity maps, body-free provenance, passive `history.command` records, immutable `mobile_import_authority_holds`, and completion receipts (`DB/mobile_consolidation_receipts.py`).
- **Imported history custody & SafetyCopy preservation (`mobile_history_files.py`, `mobile_builtin_preservation.py`, `mobile_canonical_copy.py`):** Imported `agents.history` trees publish under `agent_history/imports/<dest>/<source>` with pinned descriptors. Canonical-copy replacement preserves unchanged installed builtin artwork and proven-empty default `agents.history` directories via authenticated SafetyCopy capture and direct-restored-generation observation.

### Recovery, cutover, and accounting bounds

`start_recovery` / `recover OPERATION_ID --finish` resumes receipt-first: a
valid committed owner receipt skips cleanly, an absent receipt writes once, and
partial/mismatched state refuses. Pre-cutover `--rollback` authenticates the
canonical rollback archive with the supplied password, restores the coherent
SQLite snapshot and absence state, retains displaced objects, and leaves legacy
source bytes untouched. `mobile_committed` binds owner receipts, captures, and
targets before releasing the physical source claim and retiring the pending
pointer.

Materialization allowances bound work without promising universal profile fit:
**4 GiB** public coordinator coupled to the **16 MiB** private native proof
child, **64 MiB** ordinary `require_mobile_cutover` observer, and bounded 4 KiB
single-entry rollback verification reads. Ordinary post-cutover completion
checks (`require_mobile_cutover`) use the fixed `recovery.mobile.completion.read`
role (must-exist `mode=ro` deferred read transactions) so concurrent `--serve`
app writes do not fail cutover; preview and maintenance keep strict private copy
checks. See the
[qualification summary](../superpowers/qa/2026-10-25-shared-console-mobile-supervision/README.md)
for verified software scope and release boundaries.
