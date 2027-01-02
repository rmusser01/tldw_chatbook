# ADR-126: Complete local backup and recovery

Status: Accepted — revision 4 approved by the user on 2026-09-07
Date: 2026-09-07

2026-09-12 user correction: the Go implementation/build/delivery choice in decision
6 is superseded by the [Python encryption correction](../../Docs/superpowers/specs/2026-09-12-python-backup-encryption-design.md)
(TASK-32561). The existing age v1 format, isolated worker, integrity checks and
recovery boundaries remain. See the [verification record](../../Docs/Development/backup-python-verification-2026-09-12.md).

2026-09-12 platform correction (TASK-32562), explicitly requested by the user:
the existing recovery feature must operate on macOS, Linux and Windows. Use the
[cross-platform correction spec](../../Docs/superpowers/specs/2026-09-12-cross-platform-backup-correction.md).
Native APFS, ext4 and local NTFS contracts replace exact OS/Python patch matching;
actual identity acquisition and every operation still enforce supported volumes,
privacy, containment, no-overwrite publication, locking and persistence barriers.
POSIX callers retain the standard library operations. Windows callers use a local
Python ctypes filesystem interface with native handles and ACL checks. No global
standard-library monkeypatch, new language, archive format or encryption dependency
is introduced. Real installed product tests on each platform are required before
claiming completion; native primitive tests alone are insufficient.

The correction is verified by actual installed backup/restore/replacement/rollback
workflows on all three platforms and final Windows owner support tests. Exact
revisions, artifact receipts and remaining merge limitations are recorded in the
[cross-platform verification record](../../Docs/Development/backup-cross-platform-verification-2026-09-12.md).

Revision: 4 — incorporates the fourth user-requested design review.

2026-09-15 user-authorized architecture migration (TASK-32628): expose selectable
data groups within the existing Python backup set and recovery coordinator.
Everything remains the default; shared physical stores remain indivisible.
Restore replaces reviewed selected/required groups after a verified safety copy
and preserves unselected stored data. Configuration support is distinct from
permission to replace Settings. Version-one archives remain readable. The
[selectable-group spec](../../Docs/superpowers/specs/2026-09-15-selectable-backup-groups-design.md)
and [implementation plan](../../Docs/superpowers/plans/2026-09-15-selectable-backup-groups.md)
define the migration and its cross-platform verification. This amendment does
not authorize record merging, scheduling, cloud storage, or unrelated changes.

Refinement explicitly approved by the user on 2026-09-15 after static review:
use existing registered directory authority for an absent redundant
child alias only after historical canonical-path, native parent-identity and
per-profile ownership checks. Raw registry/profile records and historical alias
tokens remain unchanged, and the absent alias adds no actual source authority.
This also accepts external absence of that same redundant child; missing roots
without such already owned coverage still refuse. The selectable-group spec
records admission, fresh recovery and finalization requirements for this case.

2026-09-29 owner-approved amendment (PERF-07/PERF-08, TASK-33266/33267):
ordinary storage admission may reuse the allowed result of an unmodified
derivation while per-call `lstat` stamps of every walked chain and the
records/registry/selector content stay identical. See "PERF-07/PERF-08
amendment" at the end of this ADR.

2026-10-03 owner-approved amendment (TASK-34100.17): provider keys a user chose
to keep in the OS keychain are Chatbook-owned keyring values for backup and
isolated restore. See "TASK-34100.17 amendment" at the end of this ADR.

Task: [TASK-31978](../tasks/task-31978%20-%20Design-complete-local-backup-and-restore.md)

Design: [Complete local backup and restore](../../Docs/superpowers/specs/2026-09-07-complete-local-backup-restore-design.md)

Implementation: [Roadmap and component plans](../../Docs/superpowers/plans/2026-09-07-complete-local-backup-restore.md)

Extends: ADR-004, ADR-029, ADR-030, ADR-036, ADR-059, ADR-060

Supersedes: None. Existing selective Chatbook export and storage-settings Save
contracts remain unchanged.

Allocation: 126 was free across 425 locally available branch/remote refs and 68
worktrees on 2026-09-07. Recheck upstream/open-branch allocations before merge.

## Context

Users need an exposed, complete recovery workflow covering Chatbook-owned local
data, both replacement and isolated-profile restoration, and explicitly selected
external files/models. Existing selective Chatbook bundles are not a lossless
installation image; the legacy bulk database backup covers only three databases.
Configuration and databases can live outside default roots. Other stores own
assets, recoverable journals, indexes, credentials, and device-local operational state.

Current profile instance locking is advisory. Individual SQLite snapshots do not
coordinate multiple stores and referenced files. A full restore spans filesystems
and cannot be one SQLite or portable filesystem transaction. Normal startup can
migrate databases, start workers, or erase temporary media before a restore is
known safe. A copied profile can alias original databases or reuse shared credentials.

Portable credential exclusion also conflicts with exact rollback: a safety copy
cannot remove the credentials needed to recreate the old installation state.
Device-bound journals and permissions contain useful recovery data but cannot grant
new filesystem or execution authority when imported.

## Decision

1. Add an explicit versioned recovery archive and app-owned recovery service,
   exposed through canonical F9 Settings, first-run setup, and a dependency-light
   pre-bootstrap recovery launcher. Keep selective content import/export separate.

2. Use a declared storage-owner inventory and explicit profile list. Default coverage
   includes identified app-owned durable data and configured custom storage. External
   folders, models, and currently available temporary media are optional. Unknown or
   unavailable required data blocks a complete result. Partial archives are labeled
   partial and cannot perform installation replacement in v1. Server data is excluded.
   Valid current configuration is required for complete backup-source discovery, not
   archive inspection or isolated restore. Restore destination discovery uses the
   archive and independently verified local targets; damaged config never causes a
   silent fallback to default database paths. Unverifiable replacement targets block
   replacement while inspection and new-destination recovery remain available.
   Revalidate selected owners, effective mappings, shared aliases, dependencies, and
   required assets after maintenance admission closes and writers drain. Scope or
   budget changes require release, renewed preview, and ordered reacquisition; normal
   growth within approved owners is captured within rechecked limits. Reconcile the
   final manifest with the fenced capture inventory before writers resume. Discovery-
   time counts cannot establish completeness.

3. Coordinate protocol-aware persistence participants through enforced maintenance
   admission over stable logical namespaces outside replaced data. Verified file/path
   identity establishes shared-store aliases; replacement of an inode does not create
   a new unlocked namespace. Reserve both namespaces during remapping, acquire locks
   deterministically, and drain without circular waits. For ordinary backup, resume
   after coherent capture, before packaging. Replacement/later rollback remains fenced
   through encrypted rollback verification, publication, and installed validation.
   Known incompatible activity blocks maintenance. Arbitrary legacy/external processes
   do not honor the protocol and are outside its exclusion guarantee; PID scans are
   not proof of their absence. Native safety qualification remains required. External
   folders receive per-file consistency, not a whole-folder point-in-time guarantee.

4. Use a ZIP64 container with a manifest, dependency groups, schema versions, sizes,
   digests, coverage, and relocation metadata. Inspect/execute only a completed private
   source copy or qualified immutable snapshot bound to the preview by digest; a
   pinned handle alone does not prevent in-place modification. Enforce source-copy,
   decrypted-container, header, extraction, and crypto budgets before/during streaming.
   Authenticated bytes remain untrusted application input. Owner-specific schema
   allowlists, trusted_schema=OFF, restricted functions/authorizers, and SQL execution
   budgets apply before and during staged migration. Installed migration SQL must
   not activate unvalidated imported schema; no unrestricted-connection fallback.
   Represent selected folder topology, empty directories, and versioned supported
   directory metadata explicitly in the manifest. Directory/file names share bounded
   collision/containment checks. Restore parents before children and metadata last;
   unsupported metadata requires an explicit partial-metadata result. New archives
   and rollback copies publish atomically to new files only, never overwrite an
   existing destination, and reject protected source/control aliases or unexcluded
   output-inside-source layouts. Check-then-replace publication is insufficient.

5. Exclude managed credentials by default using typed owner adapters on staged
   copies, including qualified treatment of SQLite secret remnants. Explicit export
   of supported readable credentials requires encryption. Arbitrary user content is
   not promised secret-free. Environment contents and unrelated keychain entries are
   not exported; existing memory-only Sync key boundaries remain intact.

6. Encrypt the whole recovery container with age v1 passphrase encryption using a
   small bundled helper built from the official age Go library. Do not invent a
   cryptographic format or repurpose config-value encryption for large files. Secrets
   pass through anonymous pipes, never command arguments/environment or persistent
   request files. Qualify streaming, resource limits, packaging, interoperability,
   dependency licensing, and every advertised platform as an early delivery gate.
   Define the helper protocol, integrity/version checks, release/update ownership,
   and wheel/source/editable install behavior before dependent feature implementation.
   Release installs must not unexpectedly need Go or download/resolve a helper at
   backup time. Missing/unqualified helpers fail capability preflight before passwords
   or maintenance; change the ADR if the selected integration cannot qualify. There
   is no plaintext fallback when encryption is requested or required.

7. Restore through private staging, immutable target mappings, qualified publication
   primitives, and a durable operation journal outside replacement targets. Check
   pending recovery before ordinary configuration fallback, migrations, cleanup, or
   service composition. Durable associations in a fixed bootstrap admission directory
   make custom control roots discoverable by every supported launch route, independent
   of the convenience catalog and restored config. Register before publication and
   clear only after a durable verified outcome. Ambiguous interruption blocks affected
   storage and preserves both generations. Other profiles may launch only if intact
   evidence proves their namespaces disjoint. Cross-volume replacement is recoverable,
   not globally atomic, and is enabled only on qualified platforms/filesystems.
   Before clearing an operation fence, persist its installed generation's independent
   activation-required state. Completing recovery is not permission to start work.

8. Replacement first creates and verifies an encrypted local rollback archive of the
   exact stored-data snapshot and supported captured managed credentials.
   The user supplies a rollback password before any live mutation. Portable export
   redaction does not apply to this artifact. Never overwrite shared keyring entries.
   Retain recovery copies until explicit deletion; protect unresolved evidence. A
   later rollback preserves intervening changes with another verified recovery copy.
   Replacement previews restore, retire into rollback storage, and preserve-outside-
   scope sets. Archive absence alone cannot authorize deletion; unknown files or
   unsupported old-owner mappings block publication until reviewed. Owners retire
   obsolete managed objects only after verified rollback, and final inventory checks
   reject accidentally active newer objects/sidecars outside the desired generation.
   Optional exclusions preserve only independent content. Invalidate affected query
   caches and disable dependent projections before restored sources become queryable;
   omitted indexes are retired into rollback or quarantined through their owners.
   Under ADR-030, restored and retained indexes need verified source identity/state,
   schema/embedding compatibility, and active-source reconciliation before retrieval.
   Missing provenance leaves retrieval unavailable with explicit prerequisites; no
   rebuild starts automatically. Apply the same contract to isolated restore and
   later rollback, with shared-index scope expansion/refusal and no activation bypass.
   Capture readable affected Chatbook-owned keyring values and scope mappings; old
   references alone do not guarantee later credential recovery. If an existing scope
   no longer matches, restore into a new scope through the owning adapter rather
   than overwrite shared credentials. Journal those references/scopes. Disclose
   unsupported/unreadable credentials before replacement and require acknowledgement
   of the missing credential coverage if proceeding. Exact local stored-data recovery
   does not imply that revoked tokens, expired sessions, or environment credentials
   become available; no provider authentication check runs automatically.

9. Isolated restoration uses a new data namespace, dedicated config, explicit fresh
   process launch, owner-aware path remapping, and new device/credential scopes. A
   small owner-private recovery catalog makes the profile reopenable without hot
   switching or building a general profile manager. Reject writable aliases to the
   original profile. Shared settings and ambient credential references do not silently
   become active in the recovered profile.

10. Restore external folders only to newly created destinations in v1. Original
    overwrite is deferred. Retain included temporary media under a durable recovered
    asset owner with stable catalog/reference identity and transcript resolution.
    Recovered assets enter baseline subsequent backups even when temporary-media
    capture is off. Explicit deletion/cleanup rechecks references and recovery holds;
    unexpected missing bytes render a missing-media state instead of resolving a
    different file. Explicit asset deletion journals a versioned owner tombstone and
    payload retirement, retaining references marked intentionally deleted. Validated
    tombstones round-trip without requiring deleted bytes or making a backup partial;
    missing files or failed digests never imply intentional deletion. Restored deleted
    references show Deleted recovered media and cannot revive unrelated retained bytes.
    Temporary-store TTL/startup sweeps cannot remove committed recovered assets.
    Store models inertly; restoration does not launch/download them.

11. Restore operational definitions and history without restoring active authority.
    Schedules, queues, agents, model processes, network activity, tool permissions,
    sync bindings, claims, cursors, and pending journals stay paused/quarantined until
    existing owners complete explicit review/reconciliation. This defines the explicit
    recovery exception anticipated by ADR-060 without adding those fields to ordinary
    Chatbook export or activating imported device-local journals.
    A durable per-generation activation record is authoritative for every supported
    launch route, including later ordinary/headless launches. Per-owner approvals
    do not grant other owners permission. Completed-operation fence clearing, UI
    closure, report rebuilding, or imported approval claims cannot clear this state.
    Missing/corrupt state for a known restored generation keeps capabilities inactive.
    Every restore/rollback creates a new locally reviewed generation.

12. Distinguish Archive verified, Restoration validated, Opened successfully, and
    Needs setup. Release requires real data round trips, both destinations, startup
    independence, process/crash fault injection, credential isolation, and a first
    open with no unintended execution or network activity.

Second-review evidence additionally covers lock continuity across inode changes,
known incompatible participants, restore/retire/preserve reconciliation, in-place
archive mutation, resource failure before manifest parsing, schema-trigger attacks
during installed migrations, custom-root discovery through normal launchers, scoped
startup blocking, separate maintenance intervals, packaged helper availability, and
recovered-media deletion/re-backup. These extend the existing release gate rather
than claiming those runtime checks have already been performed.

Third-review evidence adds recovery without parseable current configuration,
activation persistence after ordinary relaunch and operation-fence clearing, changed
or unavailable keyring values, publication races against an existing good backup,
and empty-directory/metadata round trips. These are contract corrections; they do
not enlarge the feature into server credential repair or general filesystem backup.

Fourth-review evidence covers scope changes and in-scope growth between preview and
maintenance, stale/incompatible projections across restore and rollback, and explicit
media-deletion tombstones versus unexpected payload loss. Require final captured
coverage, unavailable stale retrieval until reconciliation, no automatic rebuild,
and complete tombstone round trips with interruption recovery. These remain required
implementation checks, not runtime evidence claimed by this documentation change.

## Alternatives considered

| Alternative | Reason not selected |
| --- | --- |
| Extend selective Chatbook export into total recovery | Requires every data domain to maintain a lossless logical serializer and still leaves settings, assets, device state, and exact rollback unsolved. |
| Copy the application directories | Misses custom paths and coordinated writes, can capture unrelated links, and cannot prove total coverage. |
| Restore each database from the Settings screen | Cannot safely publish a whole installation, survive broken startup, or coordinate cross-store rollback. |
| Rename a data folder to make a second profile | Config/custom paths and credentials can still alias the original installation. |
| Use credential-excluded export as the rollback copy | Cannot recreate the exact pre-restore credential/config state. |
| Restore imported permissions/journals unchanged | Transfers device-local authority and can replay writes against changed files or servers. |
| Custom chunked archive encryption | Adds unnecessary cryptographic protocol design and interoperability risk; use a maintained standard file-encryption implementation. |
| Overwrite original external folders in v1 | Requires independent conflict, metadata, multi-volume recovery, and external-writer contracts beyond app-owned replacement. |

## Consequences

This is a new recovery subsystem, not an extension of legacy Settings handlers.
It introduces storage-owner capture/relocation declarations, maintenance admission,
a recovery catalog/journal plus independent bootstrap admission records, an encryption
helper packaging dependency, a recovered-media owner, and a pre-bootstrap recovery
path. New schemas follow normal migration/version rules. Helper delivery and the
maintenance/bootstrap protocol must be qualified before dependent feature slices.

The main UI remains usable for inspection/progress, but coherent capture can pause
writes for the duration of snapshot work. Space is required for staging, encrypted
output, and retained rollback. Password loss prevents decrypting an encrypted
backup/rollback; passwords are not persisted automatically. Private plaintext
working files may exist during capture/restore, and no forensic-erasure claim is made.

Complete means complete for the shown profile inventory and selected content, not
proof that an unknown custom profile or remote server has been backed up. Restored
data is intentionally inactive until reviewed, so recovery is not a clone of live
execution state. The design preserves this distinction in UI and verification.

The approved implementation is decomposed into component plans and atomic tasks.
This decision does not claim the feature implemented or authorize a full test sweep.
Platform qualification can restrict destructive replacement while inspection and
safe extraction remain available.

## Related contracts

- [ADR-004](004-settings-storage-defaults-restart-boundary.md): ordinary path Save is restart-required and does not relocate live stores.
- [ADR-029](029-local-private-data-boundary.md): private files, checked paths, and metadata-only diagnostics.
- [ADR-030](030-derived-index-lifecycle-and-atomic-media-migrations.md): authoritative media lifecycle, derived-index reconciliation, and query-cache invalidation.
- [ADR-036](036-application-service-composition-lifecycle.md): one application composition root and memory-only Sync dataset keys.
- [ADR-021](021-file-backed-notes-disk-authority-and-recovery.md): File Notes filesystem authority and independent recovery ownership.
- [ADR-059](059-notes-folder-import-and-device-local-sync-ownership.md), [ADR-060](060-notes-sync-round-trip-and-interoperability-constraints.md): device-local Notes sync and explicit paused recovery boundary.
- [ADR-317](317-console-project-instruction-local-state-and-preflight.md): imported/local context state does not grant tool authority.
- [ADR-051](051-private-tts-clone-reference-assets.md): private voice reference assets and repository-owned validation.
- [age v1 format](https://age-encryption.org/v1) and [official implementation](https://github.com/FiloSottile/age): standard encrypted-container boundary selected here.

## Concrete chat source compound lifetimes (Task10 phase10)

An admitted dictionary mutation can commit its core row before a pause refuses its
history publication. Independent raw and SQLite scopes therefore do not establish
a coherent source boundary. The actual installed Persona/dictionary/citation source
pairs may preadmit their existing core and raw scopes and expose both discoveries
on the same PID, Thread and Task only after exact source/config/profile/DB/sidecar
identity and both gates are rechecked. Acquisition races unwind before body effects.
No transferable token, owner-string flag, arbitrary callback or post-pause member
addition is introduced. Factories bind the actual configured services before their
constructor loads; custom/no-file/memory/subclass sources remain ordinary and
unqualified. Existing native borrowers retain their actual owner-thread lifetime.

Dictionary history RLock and the narrow Persona/compatibility-cache path lock cover
body, result/cache restoration and native retirement. Canonical citation migration
retains its existing SQL claim/generation fencing and concurrent behavior: a new
shared citation lock deadlocked the real stale-generation test and was rejected.
That SQL fencing does not serialize unrelated raw cache writes. Exact service and
migration companions are preselected together without changing ADR-024 provenance,
ADR-037 persona identity, schema or migration/replay policy.

A failed mixed publication restores usable prior cache and retains sticky process
failure evidence; it does not roll back a committed DB. Native total_changes is
conservative evidence of possible effects (including rolled-back statements), not
proof of durable commit. Benign no-change optimistic conflicts remain usable.
Unrelated later reads/successes never clear mixed uncertainty. No new journal or
automatic reconciliation is added; restart is not proof of repair, and subsequent
source/archive validation must assess actual durable consistency.

The exact Chat_Dictionary_Lib parser/import/export/listing routes may finish fixed
external file IO across pause only through actual qualified ordinary native leases
and checked lexical/resolved/parent identities. Default export reads/materializes
its record under retained core admission before fixing its output name; no write
precedes complete member admission. External paths never enlarge capture ownership
and uncooperative external editors are outside the maintenance guarantee. Ordinary
unsupported platforms stay explicitly unqualified. No None lease grants paired
pause authority. Copy metadata uses retained descriptors; Darwin's missing Python
fchflags binding is filled narrowly by libc.fchflags(int, uint32_t), with explicit
ctypes signatures/use_errno and checked results. Only EOPNOTSUPP/ENOTSUP is ignored,
as in shutil.copystat; missing descriptor support cannot silently qualify fallback
path IO. Owned temporary/native uncertainty remains retained on failed retirement.

The concrete dictionary scope executor job reserves pending work before dispatch,
uses actual worker-thread admission, cancels queued entry atomically, and waits for
actual completion under running/repeated or independent executor cancellation.
Only a newly opened native worker connection is closed on its source thread;
preexisting worker borrowers remain live. Startup plus pending/result bookkeeping
composition remains distinct from source-only native retirement evidence. Full
application safe points, startup release/reacquire, responder and Complete product
qualification remain unavailable until the rest of Task10 is implemented/reviewed.

## Concrete MCP local persistence lifetimes (Task10 phase11)

Actual LocalMCPStore, ConfiguredServerTargetStore, UnifiedMCPContextStore,
MCPPermissionStore and MCPExecutionLog constructor/read/RMW operations may bind
only their canonical selected data files to the actual config module/profile.
Admission precedes default selector IO; later source validation uses the selected
config cache without new folder effects. Custom/subclass/unqualified sources keep
ordinary behavior; an installed source cannot retarget or demote to bypass a gate.
The target class lock and other source instance locks cover complete operation,
native retirement and caller timestamp publication. This adds no cross-process
CRUD serialization promise or imported permission/launch authority.

Permission read corruption recovery fixes active/temp/backup before mutation.
History fixes active/.1 and both exact private temporaries/parent before migration,
rotation or append. Only installed history extends existing private-helper discovery
to those fixed binary-read, atomic-write, append-stream and secure-parent routes;
actual PID/Thread/Task/native checks and existing private posture algorithms remain.
No generic callback, caller-selected owner, arbitrary companion, directory scan or
unqualified/None native hold grants post-pause authority. Owned publication updates
its destination expectation from the positively published inode, never from a new
path lookup; a foreign replacement or recreated consumed temporary is preserved.

A failed partial-generation publication or uncertain explicit native close leaves
sticky source failure even after unrelated successful operations. Caller timestamp
restoration does not claim disk rollback. There is no new automatic repair/journal;
actual source/archive validation remains necessary. Corruption reset and JSONL
migration are ordinary runtime behavior, never archive inspection/capture readers.

The five sources do not qualify the surrounding MCP runtime. Permission downgrade
marker then best-effort history append, tool/process work followed by execution
history, lifecycle/discovery followed by runtime snapshots, mutable service context
followed by persistence, and credential value/index operations need their later
exact service/job boundaries. A cancelled awaiter is not native worker/transport
completion. Source-only private test children retire only their own quiescent
startup for independent native evidence; production startup/responder/Complete
qualification remains unavailable pending whole Task10 implementation and review.

### Task10 phase12 — concrete Persona Visual lifetimes (rulings70–73)

Actual Persona Visual repository/core operations, runtime asset file readers,
issued authoring workspaces, imported review candidates and immutable publication
now participate through `Backup_Recovery/persona_visual_participants.py`. This
private bridge reuses storage pending/native leases and existing core operations;
it adds no generic owner/coordinator or transferable callback authority. Source
selection validates the exact loaded config, registered canonical core repository
and profile. Candidate issuance uses actual object identity, complete dataclass
shape and native candidate/marker/member identities; copied fields or tokens do
not create installed authority. Custom roots retain their ordinary contracts.

Each actual producer fixes all selected inputs, UUID outputs and private directory
paths before effects. Native gates and identities are rechecked before activating
the compound scope. Native descriptors are strongly adopted immediately and held
until a positively successful close. Partial construction and uncertain closes
remain visible to local drain and independent native maintenance. The private
helper extension is limited to `secure_private_directory` on selected exact dirs.
Archive external read/validation and fixed candidate extraction remain separately
admitted phases. Runtime decode reads bounded bytes under its actual file scope.

Installed publication source/profile overlap is permitted only for exact current
core graph locators/metadata or actual issued candidate members. Source and output
candidate trees remain disjoint; existing destination candidates refuse before
effects. The concrete Personas UI publication worker retains its exact bound local
Persona source before visual scopes so the existing late eligibility guard can
finish after pause. A real public-guard/UI concurrency schedule proved that adding
a profile-global visual mutex here inverted Persona and visual locks. Only the
authenticated actual publication producer omits that new mutex: unique output
paths, immutable source checks and existing optimistic core activation remain its
correctness boundary. Workspace, import and cleanup serialization is unchanged.

The existing `_drain_to_thread` now waits for actual callback completion despite
independent Task/Future cancellation; this is lifetime bookkeeping, never IO
permission. Concrete Persona job reservations span selectors, source/native work,
result/cache/cleanup handling and new source-thread DB borrower retirement.
Preexisting DB borrowers remain owned by their existing source. Dirty drafts and
failed cleanup references are retained by nondestructive maintenance inspection.
Successful cleanup retires only the matched issued candidate's filesystem blocker
after reference checks and positive native retirement; uncertain native failures
and unrelated blockers cannot be erased by another successful operation.

This establishes source and concrete Persona UI evidence only. Shared Visual
Identity candidate/generation/publication lifetimes, other app/headless owners and
aggregate responder/startup composition still require their own Task10 work.
Required-state clear continues to produce a reviewable, unpublishable dirty draft;
clearing an optional state preserves existing valid publication behavior. No new
visual feature, capture reader, archive capability or Complete claim is introduced.

### Task10 phase13 — Shared Visual Identity source/native lifetimes (rulings74–75)

`Backup_Recovery/visual_identity_participants.py` binds the actual loaded config,
canonical profile, registered CharactersRAGDB, original candidate and fixed source
and publication members. The existing storage pending/native and core operations
carry publication through file rename, optimistic core activation and positive
native retirement. This is a separate concrete source bridge; the Persona Visual
bridge and generic callback lifetime do not grant this source permission. Existing
candidate and Samira seed locks remain; no new global source mutex is introduced.

Public publication, cleanup, runtime readers and the config builtin seed caller
reserve before selectors, native allocation and candidate publication flags.
Filesystem package sources are finite and read-only. Custom package roots and
non-filesystem resources keep ordinary contracts without across-pause authority.
Seeding preserves its two commits: a card remains usable after pack failure.
Public injectable `atomic_replace` and repository guards retain ordinary behavior.
Builtin/shared pack saves retain their fork and binding-version rules.

Cleanup keeps its relpath API. Only the exact module-issued relpath object, original
repository/source association and captured directory/member native identities may
reconcile that publication's blocker. An equal rebuilt string may use ordinary
fresh admission and existing reference/namespace checks; it does not inherit an
installed scope or clear a source failure. Foreign native members remain intact.
Only verified unreferenced cleanup followed by positive native retirement clears
the matching failure. Partial allocation and close-before/close-after uncertainty
retain strong native state and maintenance exclusion, including committed results.

The actual canonical UI restoration method may append only missing canonical
path-free rows under the original candidate lock. Issuance validates the entire old
graph and exact appended metadata; copied, changed and unstageable candidates
cannot refresh issuance. Restoration alone is an unsaved draft. Every retained
placeholder needs staged replacement bytes before publication; clearing remains
the existing explicit author action. A private copy-surviving refusal marker adds
no authority: only the registry's original object/source relationship does.

Concrete Personas reaction jobs retain pending state through queued/running
cancellation, native callback completion, result/cache handling and retirement of
new source-thread DB borrowers. Borrowed connections remain with their owner.
Inspection reports pending/dirty/failure state without navigation discard. External
`_generate_visual_identity_assets_admitted` provider work is still unqualified:
its UI pending lifetime is evidence of outstanding work, not runtime retirement.
App/headless aggregation, responder/startup release and remaining persistence
cohorts require Task10 continuation and whole-task review. No Complete promotion.

Rulings76–77 close actual public callback borrowing found during phase13 review.
The publication's `atomic_replace` call and both repository `publication_guard`
invocations suppress Shared Visual and core discovery only while evaluating the
public callback. Exact loaded producer code/globals authenticate these narrow
callsites; original pending/native/transaction/lease registries stay retained.
Discovery is restored in `finally` before rename verification or original core
activation. Ordinary callbacks can perform fresh admitted work before pause; they
cannot borrow the original core operation for unrelated work after pause. The
actual internal filesystem guard requires no privileged callback registry.

Ruling78 permits only three original same-repository result-read edges to retain
their validated core operation: `activate_pack`/`publish_version` to
`get_active_actor_pack`, and `get_active_actor_pack` to `list_version_assets`.
Both exact loaded producer/callee codes, globals, receiver, source and current
operation participant must match. Public guards still suppress discovery,
including their truth-value evaluation. Original result materialization therefore
finishes without admitting an independent new source operation after pause.
If source failure and borrower retirement both fail, the UI retains the original
exception, exact cleanup token and truthful result on the retirement error; it
does not turn an unrelated error into publication success or clear uncertainty.

### Task10 phase14 — TTS repository lifecycle foundation (ruling79)

The existing TTSProfileRepository owner loop, lifecycle/state locks and serialized
executor now supply a private reversible maintenance boundary. Ordinary first-open,
CRUD and restore requests reserve before their lifecycle/native entry. Construction
remains pure. Sealing admission preserves the generation of admitted work; actual
concurrent worker futures and explicit owner-loop result-publication futures settle
before the source worker closes its exact connection and ProfileStoreLease. A
quiescent executor may remain for later reuse. Only positive native cleanup permits
CLOSED and a generation advance. Definitive public close remains terminal with its
existing quarantine and ordinary cleanup-failure behavior.

Sealing and resumption each register the exact repository in the existing local
raw-operation set before cleanup or new allocation can drop native SQLite leases.
That strong registration is pending/failure evidence, never filesystem authority or
a cross-process lease. Timeout and caller cancellation retain the owned transition;
uncertain close, including an error after native close, retains source state and
blocks local drain. Resume rechecks the original configured path, canonical path,
parent and main-file identities on the worker before and after open. It never
automatically opens an originally closed, unavailable or terminal repository.
Cancelled successful resume settles native open and admission before redelivery;
failed resume retains its source blocker and cannot be cleared by unrelated retry.

This foundation introduces no installed across-pause IO capability, generic callback
authority or source/config binding. Exact migration/backup/reference native scopes,
residual resources, app-owned source registration, dirty editors and runtime jobs
remain immediate Task10 work. Ordinary domain backup/restore behavior is preserved;
finite additional-file selection and native uncertainty are not qualified by this
lifecycle alone. Independent native tests distinguish the TTS profile lock from the
shared admission lock and keep diagnostic-child startup evidence separate from
production startup. No repository, startup, responder or Complete promotion follows.

### Task10 phase14b — outer TTS backup native retention (ruling80)

The actual repository now retains each outer `backup_to` operation before native
allocation, with its source connection, configured/active path, admitted generation,
selected destination, temporary inode, parent/file descriptors, destination SQLite
connection and independent ordinary storage lease. Explicit attempted-close state
is separate from positive retirement. Before/after-close uncertainty preserves the
actual resources and local blocker through public terminal close, cancelled callers,
and unrelated successful backups. Public errors remain sanitized and definitive
close keeps its existing contract. This is retention, not an installed source binding
or a new across-pause capability.

Outer cleanup checks original parent/main identity and never removes a substituted
file or an unproven remaining SQLite sidecar. Normal SQLite backup leaves a journal
until native close; that existing close remains allowed against the unchanged main
and parent. Exact delegated journal allocation/substitution/close authority still
requires the immediate phase14c source/native work. File fsync and parent directory
fsync descriptors belong to the retained outer record. A completed rename and its
receipt remain distinct from directory durability, positive native retirement and
the eventual public result, including an observed rename followed by an exception.

The mandatory next phase owns `validate_profile_candidate`'s source FD, private
snapshot directory/file, copy FD, upgrade/read SQLite and reference readers, plus
`_worker_validate_standalone_snapshot`'s additional immutable reader and the checked
backup helper's native source pins. Existing pause refusal occurs at subordinate
SQLite admission after validation has already opened/copied files; it is not proof
of admission before file effects. Finite original source selection must precede
those effects before any full backup/source qualification. Migration, restore,
reference BLOB/materializer/bundle and actual app/runtime owners remain Task10 work.
No startup release, responder, full repository or Complete qualification follows.


### Task10 phase14c — ordinary candidate validation native job (ruling81)

The standalone synchronous `validate_profile_candidate` API has no repository
receiver and authenticates no installed source. It now registers its actual call
in the existing raw-operation set before ordinary admission, callbacks or selectors.
Each new native allocation obtains ordinary admission. It creates no operation token,
callback permission or directory-descendant authority; a later pause refuses new
allocation even when another installed operation called the helper.

The concrete job retains supplied/resolved source and observed source identity,
source/copy descriptors, returned upgrade/read SQLite connections, private snapshot
and directory identities, parent pins, ordinary leases and body/cleanup association.
Resources become owned immediately on return, before subsequent metadata probes.
Attempted close and positive native retirement are distinct. Independent closes
continue after errors with original first control-flow precedence; uncertain native
state, allocation return, substituted namespace or unproven sidecars retain the job
and actual leases. No uncertain close is retried (except a raised SQLite close, on the same connection object; see the 2026-12-16 amendment) or foreign namespace removed.
Parent-pinned removal and mode changes apply only to the observed private cohort.
Positive ordinary cleanup removes only that job. Another successful validation
cannot retire older uncertainty. Disposable-copy-only historical migration, schema4,
source bytes, deadline and public sanitized error contracts remain unchanged.

Explicit missing-parent-pin primitives select the pre-existing ordinary path with
identity checks; actual pin, IO or admission failures never downgrade. Every acquired
lease is retained, including real native leases on a host missing only a pin primitive.
Host-simulated portability is not Windows-native, source or capture qualification.

This is the bounded ordinary native repair, not whole candidate/repository ownership:
internal historical migration/BLOB lifetimes, delegated SQLite source pins and journals,
the repository's additional immutable snapshot reader, configured app source binding,
finite preselection, restore/publication/materializer/runtime and all-owner startup
remain immediate Task10 work. Successful schema inspection never proves those resources
retired. No Complete/replacement/responder/startup capability or task AC is promoted.

### Task10 phase14d — configured TTS source and delegated pin ownership (rulings82–88)

Bind only the original repository created by actual app composition to its original
loaded configuration source/functions, selected profile and exact database path.
Check source identity before ordinary admission effects, on the worker with its
admitted generation, and before publishing results. Preserve harmless config/cache
changes, pure standalone constructors, ordinary custom behavior and definitive
cleanup of original resources after a source mismatch. This binding grants no
across-pause IO capability and does not register whole-app/runtime coverage.

The shared checked SQLite source-pin helper retains concrete jobs through preflight,
final source pin and native cleanup. Ordinary exact source/parent leases remain
separate from existing validated capture leases. The latter associate the job with
the same capture scope and preserve native maintenance quarantine on failed
retirement. No owner policy, source/staging scope, registry or callback permission
is widened. Existing private preflight helpers receive the job explicitly; the
trusted-directory verifier's optional private open/close observers preserve their
default native calls and existing raw/visual attribution. The concrete job marks
allocation only after admission, associates actual returned descriptors immediately,
and retains unreturned allocation failures separately from later successful opens. Independent close attempts retain
original body/cleanup association and never retry an uncertain descriptor number.

A disposable, unpublished ordinary backup validation can finish at the spec's
completed boundary with its truthful refusal after pause blocks allocation. Actual
worker/result completion and positive temporary/native retirement are required;
failed ownership remains a blocker. Successful user operation is not the only
completed boundary. This decision grants no new validation IO after pause and
waives none of the native journal/BLOB/outer-reader/migration/restore/runtime graph.
Task10 remains incomplete and startup/responder/Complete/replacement unavailable.


Ruling87 distinguishes confirmed native rejection from unknown provider outcome
with one explicit per-call outcome record at the original native-open boundary.
Only rejection by the exact original native primitive proves no descriptor; its
returned FD is recorded before raw registration or outer wrapper work. Known
wrapper failures can therefore retire their actual FDs. Substituted/delegated
unreturned failures retain uncertainty, regardless of exception type or later
successful opens. Existing raw/visual attribution and trust/scope rules remain.
This corrects the demonstrated trusted-alias regression: default TTS profile paths
can remain lexical, while custom TTS database selections resolve canonically.
Ordinary alias copies and actual adapter capture must both positively retire;
no normal supported alias is waived as an unqualified-platform limitation.


Ruling88 carries the same per-call outcome into the existing SQLite artifact-open
primitive, preserving its non-raw/visual attribution and unrelated callers. Concrete
preflight and final pins attach known returned FDs before wrapper errors, recognize
only original-native rejection as absence, and retain unknown substituted outcomes.
This repairs a confirmed disappearing-optional-sidecar retirement regression against
BASE. Real ordinary/capture copies cover all three suffixes; actual replacement retry
retires, while a successful retry after an unknown allocation cannot erase that
older uncertainty. Privacy, no-follow, generation/absence retries and source identity
checks remain unchanged. No new capture/source/descendant permission is introduced.

### Task10 phase14e — outer snapshot and native journal ownership (rulings89–91)

Use the existing concrete `_BackupNativeState` for both ordinary public backup and
pre-restore recovery backup. Associate nested snapshot validation uncertainty with
that exact outer pathname before cleanup. The existing SQLite admission registry
continues to retain native readers; this adds no second connection registry or
capture authority. Each ordinary allocation is admitted before marking its pending
outcome. Returned native descriptors and exact path/parent identities are recorded
immediately; genuinely unreturned allocations retain the actual outer lease and
unknown state. No error class, subsequent success or cancelled caller proves native
retirement.

The recovery caller explicitly owns its `tts.profile_recovery` destination and uses
`backup_open_connections_to_private` with the existing literal policy. Hidden helper
close warnings can no longer let this caller report a successful restore. Keep the
original source-close failure handoff to the repository's exclusive profile lease;
its exact wrapper and lock retry behavior remains mandatory phase14f work.

Observe the exact temporary `-journal` during the existing ordinary native progress
and completion boundaries, and recheck it before native close. First observed native
identity is preserved; observed replacement refuses close before SQLite can remove a
foreign pathname. Native SQLite retires its own journal normally. No manual residual
sidecar deletion or permission for directory descendants is introduced. Callback
errors retain the original body/control-flow signal together with namespace errors;
existing migration authority quarantine retains its public unavailable contract.
This is cooperative coordination, not atomic hostile-process substitution detection
before the first observation or inside a native primitive.

Publication/receipt and durability remain distinct from positive resource retirement.
Partial/uncertain outcomes retain exact outer ownership after unrelated success,
caller cancellation and terminal repository close. Ordinary completed refusals must
still retire positively. Exact current wrapper/dual native handles/ProfileStoreLease,
BLOBs, migration/restore/rebind/quarantine, materialization/bundles, dirty UI/service,
voice/model/audio/process and app/headless/startup aggregation remain Task10; no
Complete/replacement/responder capability or acceptance criterion is promoted.

Ruling92 associates the newly created existing `_CandidateValidationJob` with the
actual outer record through private `_outer_job` before first admission/callback or
native effect. Cleanup consults that exact job's uncertainty; standalone validation
and positively completed refusals keep their ordinary behavior. This is ownership
association only, with no registry scan or new source/IO/capture permission.

Ruling93 adds one private per-call `_SQLiteAdmissionOutcome`, consumed and removed
at the original SQLite admission boundary before preflight/constructor/factory
entry. Only refusal at that concrete boundary can clear the current outer pending
connection attempt. An identical sanitized error raised by a substituted connector
after opening a native handle remains unknown. Memory, foreign-source, descriptor,
capture and custom-factory branches retain their original behavior; factories never
receive this record. Older uncertainty cannot be cleared by a later successful call.

Ruling94 stops the existing standalone candidate lease-retirement loop immediately
when its existing error recorder marks uncertainty. A real close-then-wrapper-error
previously left the candidate job locally retained while releasing every native
hold. Keep the remaining actual leases, original error and ordinary positive release;
no retry, registry or interface is added. Outer association is additional protection,
not a substitute for standalone native exclusion.

### Task10 phase14f — exact TTS connection and profile-lock retirement (rulings95–99)

The existing exact-current wrapper is created before pin allocation and retained
through ordinary source leases in existing strong lease membership. Separate native
attempts retain their returned descriptors, dual SQLite handles, source identities,
unknown outcomes and cleanup errors. The existing exact cleanup exception carries
partial ownership to the repository. Native close uncertainty cannot be healed by
retrying a descriptor number, a closed property, later successful allocation or a
terminal repository result (see the 2026-12-16 amendment). Remaining ordinary leases survive uncertain release.
Standalone wrapper close revalidates the original WAL/SHM namespace before its first
live SQLite close, preserving the repository's foreign-namespace quarantine.

Original verifier traversal uses its existing private-path open/close attribution;
main and sidecar opens retain their original direct OS attribution. The retained
parent's final close remains the original direct OS close. Per-attempt native
rejection evidence and the existing SQLite admission outcome distinguish positively
refused allocations from substituted providers that allocate then raise. A later
optional-sidecar result cannot clear an earlier unknown attempt.

Each ProfileStoreLease acquisition owns a separate native outcome and ordinary
source holds before lock-file open. Its primary/residual compatibility slots, public
retry behavior and error precedence remain. Successful original native close can
retire despite an unlock error; unknown open/close remains independently retained
through closed-field normalization or later successful acquisition. This introduces
no second mutex, native registry, source binding or callback/capture permission.

Real reference BLOBs remain owned by their original SQLite parent. Source-worker
native observations prove parent close retires returned and unreturned BLOBs after
read/write close faults; failed parent close retains actual native exclusion. The
existing sanitized BLOB error codes and first control-flow identity are preserved;
secondary ordinary error detail remains intentionally unmapped (ruling98). No BLOB
registry or diagnostic exception payload is added. These host-specific native tests
are not Windows qualification, whole TTS runtime drain or startup release. Migration,
restore publication/rebind, reference materialization, bundles, voices, dirty UI,
service/audio/model/process and app/headless aggregation remain Task10 obligations.


### Task10 phase14g: live TTS migration and restore outcomes (rulings100–108)

Actual migration/restore/publication/recovery operations retain a concrete ordinary
native record on existing source leases and repository membership. Exact source,
parent and validated recovery-row associations constrain helper use; original opaque
namespace and destination policies remain decisive. Scalar standalone helpers own
actual supplied sources, while returned-FD namespace helpers preserve their existing
destination owner. No ambient callback/capture permission, duplicate global native
registry or second mutex is added.

A private descriptor-connector outcome records duplication and actual native SQLite
return before subsequent wrapper/finally failures, because verified-descriptor SQLite
bypasses ordinary path admission. Source readers and initialized connections retain
constructor and first-close outcomes before later configuration/callback failures.
Original public source cleanup retries remain compatible but cannot heal native
uncertainty; positive first cleanup retires, including historical BLOB children under
their original native parent. New final cleanup propagates original control flow by
identity when no body error exists, preserving original publication body precedence.

Shared-open scalar parent checks use the same ordinary record. Existing exact-current
revalidation observes its bounded parent reopen on the held exact owner without new
admission during close. Traversal/final primitive attribution and positive descriptor
reuse stay intact. Proven query-only DELETE-mode partial construction may close only
after exact parent/main/security/publication checks and explicit WAL/SHM absence;
full-current WAL authority and foreign-namespace quarantine remain unchanged.

The existing schema-version-aware migration reference validator qualifies genuine v3
restore before migration; no schema or archive validation policy changes. Public open
maps errors outside its catch while retaining the original reservation-finally timing.
Actual pause evidence preserves preflight or durable publishing bytes and recovers
convergently after ordinary resume. A journal is not capture readiness, and this phase
grants no PONR continuation authority. TTS materializer/bundle/voice/runtime/dirty UI,
app/headless aggregation and startup release remain mandatory Task10 obligations.

### Task10 phase14h: private clone materializer ownership (rulings109–112)

Retain actual materializer native outcomes on ordinary source leases and its
original opaque reference records. Reserve before queued workers; retain known
returned descriptors before outer constructor errors and distinguish original
native rejection from unreturned allocation. Every new allocation still obtains
ordinary admission. Only exact selected root/owner/lock/asset members and known
parents belong to direct helpers; secure-directory traversal observers preserve
original trust/attribution and do not confer child or capture authority.

First failed native close remains unresolved, including after actual closure.
Close distinct known resources independently; never retry ambiguous numeric FDs,
release remaining holds after uncertain lease retirement, or substitute registry
size/closed fields for positive native retirement. Preserve original no-body
control flow and existing body precedence. Failed-create cleanup checks earliest
returned-native identities before removal, preserving substituted/renamed bytes
and unknown siblings. Namespace residue remains a full safe-point blocker.

Bind only the original default factory materializer to its original configured
source/functions/profile/root. Recheck before async admission, worker/native IO,
handle publication and resume; source drift cannot retarget existing cleanup.
Explicit custom constructors retain ordinary behavior without source qualification.
The existing factory selector may create/harden base/profile config directories
before binding; no clone sweep, model/adapter work or capture is added by binding.

Reversible maintenance closes new admission and waits for actual work but never
deletes a live consumer's WAV. The existing generation-to-response cleanup transfer
retains the reference until its native cleanup succeeds, including failures after
response closure is marked. Whole service/backend/process/consumer shutdown and
runtime-root inventory remain separate mandatory Task10 composition work.

The first globally injected traversal fault was subsequently found to hit storage
admission instead of the materializer's own selected-directory traversal. Only the
corrected runtime-inode fault and observer-disabled counterfactual establish that
shared edge; neither is an exported-BASE claim. Native POSIX evidence does not
promote complete backup/replacement, Windows support, or startup/runtime readiness.

### Task10 phase14i: retained voice bundle operations (rulings113–114)

The original bundle service retains each concrete native worker operation on
ordinary storage leases. Fixed runtime and selected caller paths/parents receive
ordinary admission before their IO; runtime admission alone cannot authorize a
selected external file. Every new native allocation rechecks exact source and
path admission. Only the original finite operation/member/temp selection edges
can extend an operation's selected names. Traversal observers remain outcome
observers, not descendant permission.

Native descriptor and buffered-stream creators record returned resources before
outer wrappers can fail. Buffered member streams use `closefd=False`; the concrete
operation is the sole descriptor closer. Unknown stream ownership retains its
associated descriptor to avoid later writes through a reused number. The first
ambiguous close/allocation or namespace residue remains a blocker, independent
of public sanitization and task completion. No descriptor close is replayed;
distinct known resources retire independently. New allocations stop once an
operation has uncertain ownership. Uncertain lease release retains remaining
holds. Failed-create disposal requires the earliest observed original native
inode and matching current private empty directory, preserving substitutions.

Reversible service maintenance closes admission and waits for actual calls,
queued/native workers, retained repository calls, and result publication. Pending
opaque inspection sessions survive unchanged, including their existing expiry
and consumption rules. Terminal sealing/session disposal remains separate.
A successful export acknowledgement survives late native cleanup failure only
when the original publisher recorded its exact destination/inode after both
existing durability/convergence checks. A successful fingerprint boolean is not
publication evidence. Native uncertainty independently blocks maintenance;
existing body/control outcomes retain their precedence. Published bytes and the
intentional pre-publication private temporary residue are never pathname-deleted
for readiness.

Only the actual original lazy app factory can bind a configured bundle source.
Checks retain original app/service/config selectors, selected profile/root,
configured repository, dependency/profile/coordinator receivers and original
bound mutation fence. Custom constructor/selector/profile/fence routes remain
ordinary and unqualified. Source checks do not invoke custom accessors. Binding
is pure; the preceding ordinary app selectors/repository open retain their IO.
Native cleanup keeps its original descriptors and namespace after source drift.

This cohort qualifies concrete POSIX native behavior on the execution host.
Runtime-root inventory classification (including empty roots and foreign residue),
whole service/backend/process and dirty UI/consumer safe points, app/startup
release, shared voice paths and whole-Task10 review remain required. No Complete
backup, replacement, startup release, or other-platform qualification is added.


### Task10 phase14j ruling118 — original concurrent first initialization

The same-process first authority initializer reserves its resolved root on its actual pending acquisition record under the existing coordinator condition. Followers wait outside the lock and recheck original cancellation and provenance before proceeding. The initializer runs original startup/native qualification and authority construction outside the coordinator lock and releases its reservation in finally. Same-thread recursion refuses rather than waiting for itself. Incomplete, failed, crashed or foreign-process evidence retains the original fail-closed behavior; this does not repair or retry durable uncertainty, add a registry/mutex, or qualify whole-app startup. Required evidence includes deterministic marker-before-register follower ordering and the supported uninitialized128-sample service case. Exact shared-source BASE reproduces the prior follower refusal at startup_permission; unchanged external dependencies do not make that a whole-repository BASE run.


### Task10 phase14j rulings115–117 — profile evidence and Library work

Original profile-service admission/drain/resume counts actual PID/Thread/Task callers through final evidence/result work; synchronous evidence legitimately runs on a worker thread. Original same-receiver nested calls can settle while admission closes, preserving artifact coordinator before consumer fence lock order. Fresh sample FD/codec work always reacquires ordinary selected file and required-parent admission before metadata/allocation. Optional private native outcomes preserve known returned resources before late errors, unknown allocations and first uncertain native/lease closes independently of content validity. Original body controls win over cleanup controls while both outcomes stay accounted. Default standalone/shared Settings validators keep their existing API/behavior.

The original lazy app profile-service factory binds its exact original repository/config/profile/dependency/coordinator and static no-shadow identities through profile_source. It checks before admission, new native work, final evidence/result publication and resume. Custom/prebinding/proxy sources are not replayed or promoted; a source relationship does not qualify artifact runtime work.

Profile Library readiness preserves exact mounted typed input, submitted conflict or maintenance-refused drafts, review handles and their original service sessions. Maintenance neither dismisses nor saves/discards them. It closes new action/page admission, defers late page/search publication, and retains actual result/cleanup lifetimes. Reopened-conflict Cancel preserves submitted text; original refresh/retry Save resolves it. Already submitted text is retained before stale action-target refusal. Sanitized export retains actual queued/running writer and native stream through repeated cancellation, original overwrite bytes/result and first uncertain cleanup; caller destinations are not baseline resources. Service/file completion alone cannot retire the remaining Speech caller's queued/post-thread UI work. Whole-app composition and all other Task10 debts remain open.


### Task10 phase14j ruling119 — selected export before truncation

A reached output-parent replacement after original path validation redirected the sanitized writer. The exact existing export operation now snapshots selected identities after ordinary admission, owns/verifies the parent descriptor, opens an existing output without truncation and verifies the selected regular-file FD before truncating it. Missing output uses exclusive creation beneath the verified parent; this preserves ordinary new/overwrite behavior without replacing or deleting existing output. Stream and parent/target FDs have explicit separate owning closers and retained first/unknown outcomes. Later pathname replacement cannot redirect writes through the already selected FD. This is one caller-selected writer, not a generic filesystem capability or baseline resource.


### Task10 phase14j ruling120 — ordinary platform compatibility

Pinned export is selected upfront from original primitive identity, required flags and original dir_fd support. When those primitives are unavailable before allocation, retain the original ordinary pathname stream route and its complete operation/stream outcomes; Library maintenance remains explicitly unqualified. A failed or unknown pinned allocation never selects fallback. OS Independent ordinary use is preserved without a Windows/native-platform qualification claim, mutation of global capability metadata or use of fallback as a capture capability.


### Task10: finite loose voice operations

The unfinished recursive Python frame/code/closure/MRO authority machinery is
replaced by finite scopes at installed voice constructors and file operations.
Original revision4 section6 limits coordination to declared owners and
protocol-aware entrypoints; arbitrary out-of-protocol same-user modification is
outside the guarantee. Actual source binding, containment, native descriptor
settlement and related audio/JSON operation consistency remain required.

Existing service, registry, profile, repository and runtime ordering remains in
place. Accepted nested operations may finish while fresh intake is paused; failed
partial publication or uncertain native close keeps capture blocked. Whole live
app/capture and standalone-root inventory coverage remain separate qualification
requirements. The prior uncommitted proposal and tests were preserved before
replacement; this decision adds no execution/restore feature or global attestation
framework.


### PERF-07/PERF-08 amendment — reusable admission evidence (TASK-33266, TASK-33267)

Status: **Approved by the owner on 2026-09-29.** The owner approved the direction
as decisions D1 and D2 of the
[2026-09-27 structural perf audit](../../qa/perf-structural-audit-2026-09-27/report.md)
(§4 PERF-07, PERF-08), then settled the mechanism with a criterion: choose
whichever option aligns with the planned Python 3.13 then 3.14 migration.

Held descriptors and per-call `lstat` stamps are equally version-neutral, but
only stamps meet the invariant (see below). So the amendment uses stamps, plus
the version-alignment requirements in "Python 3.13 and 3.14" at the end of this
section.

**Deviation from the approved wording.** D1/D2 said ancestors would be re-checked
"via held handles". Research showed that cannot work. `fstat` on a held
descriptor describes the inode that was opened, so it cannot see a directory
renamed away and replaced at the same path. Holding one directory descriptor per
registered root (about 100) also risks macOS's 256-descriptor soft limit.
Ancestors are therefore re-checked with a per-call `lstat` of every path
component. The guarantee is the one D1/D2 asked for; only the mechanism differs.
Held descriptors stay where I/O already goes through them (raw pins, `openat`).

**Context.** Every outermost guarded call re-derives admission from disk:
- about 245 `open()` calls per DB transaction;
- `registry.json` read 7 times;
- a directory walk from `/` for every chain;
- all of it serialized per bootstrap root inside `_Acquisition.initializing`,
  which caps unrelated DBs at about 200 transactions/s together.

This re-derivation is not what detects a cooperating backup or restore. The
live hold's shared lease lock already blocks them, and the 10 Hz monitor and
`pause_requested` observe pauses. What the re-read does detect is changes to:
- control records;
- the registry;
- the config selector;
- directory posture.

The amendment keeps detecting exactly those.

**Decision.** Ordinary storage admission (`acquire_storage`) may reuse the
*allowed* result of an unmodified full derivation only while all of these hold:

1. **Same hold and namespaces.** The same live `_Hold` for `(pid, bootstrap
   root)` is still ready, not stopped, and has no error. Its namespaces are
   identical.
2. **Same epoch.** The in-process admission epoch is unchanged. In-process
   writers of records, the registry and the selector advance it. This is
   hardening; the stamps below are the correctness mechanism.
3. **Same stamps, re-observed on every call.**
   - *Posture:* `lstat` values `(dev, ino, type, permission bits, owner)` for
     every component from `/`, for every chain the derivation walked. That
     includes every verified ancestor and the admitted path's own chain and leaf
     state.
   - *Content:* `(dev, ino, size, mtime_ns, ctime_ns)` for:
     - the bootstrap and admission directories;
     - `registry.json`, `registry.lock` and the enrollment marker;
     - every control record file (a directory stamp misses an in-place edit);
     - the config selector file.
4. **Per-call gates unchanged.** Every in-memory gate is still evaluated on
   every call, with the same reason codes:
   - local pause and participant closure;
   - fork;
   - pid/thread/task provenance;
   - execution selection and maintenance thread;
   - hold readiness.

The lease is counted before a final re-observation of every stamp and the
epoch, which keeps today's "counted before the final permission read" ordering:
a change landing between the first look and the count is still seen. The reuse
path never enters `initializing`. (The first implementation re-read only
content stamps after counting, and stamped the selector only when bound; both
were narrowed to this text after review on #2919.)

**Recording rule.** Evidence is recorded only when all of these hold:
- the unmodified derivation *allowed* the call;
- the complete stamp set was identical just before and just after that
  derivation;
- every content change time is at least a settle margin (1 s) older than the
  first stamp. This is git's "racily clean" rule for coarse filesystem clocks.

Evidence is never recorded with:
- pending records;
- absence-proved roots;
- a symlink anywhere in a chain;
- unqualified native storage;
- startup reacquisition;
- a maintenance or capture session.

**Refusal.** Any mismatch runs the unmodified derivation. It remains the only
source of refusals and reason codes. Evidence is process-local and never
persisted. It is discarded with its hold, on fork, and when the epoch advances.

**Preserved invariant.** Reuse never admits what the unmodified derivation
would refuse at that moment. Each of these changes a stamp or trips a per-call
gate, and so goes back through the full derivation before dependent I/O:
- a moved, replaced or re-permissioned admitted directory or verified ancestor;
- a storage pause or participant closure;
- a registry, binding or selection change.

The derivation then decides exactly as it does today. It refuses some of these,
such as a group-writable ancestor, a pending record or a registry intent. It
admits others, such as an admitted data directory renamed away and recreated
at the same path, which the private-path checks at open time then govern. The
implementation's oracle test pins that reuse and derivation agree on every
mutation in its catalog.

**D2 corollary (PERF-07).** `get_user_data_dir` may memoize its verified
directory *inside* the guarded body, after the handshake. The memo is keyed on:
- the config cache object and its generation;
- source and selector;
- HOME / default data base;
- `data_dir` and `users_name`;
- bound/unbound.

It is re-checked every call against:
- posture stamps from `/` to the directory, which must still be 0700 and owned
  by the effective user;
- the default-root ambiguity inputs;
- the lock file's stamp.

Any mismatch runs today's create/harden/refuse path. The "no process-scope
caching" note in `resolve_sensitive_context` is amended to this key.

**Unchanged.** All of these stay as they are:
- the native gate, lease and incompatible-lock protocol;
- maintenance;
- pending and activation semantics;
- the module attributes that tests and thread diagnostics wrap by name.

Out-of-protocol modification stays outside the guarantee, and detection is never
weaker than today.

**Required evidence before merge.**
- A differential oracle test: reuse verdict equals full-derivation verdict after
  each mutation in a catalog. The catalog includes:
  - ancestor chmod;
  - ancestor rename+recreate;
  - symlink swap;
  - leaf replace;
  - a pending record or registry replace from a subprocess;
  - the registry intent file;
  - an in-place record edit;
  - marker replace;
  - selector edit;
  - bootstrap-root deletion;
  - fallback-root creation.
- A dependency-completeness trace test.
- A full `Tests/Backup_Recovery` run with the settle margin at 0.
- Benchmarks for PERF-08 AC#3/#4.

**Python 3.13 and 3.14.** The owner plans to move from 3.12 to 3.13 and then
3.14. The reuse path must not need rework at either step:

- **Version-neutral fields.** Stamps use only `stat` fields that have the same
  POSIX meaning on 3.12, 3.13 and 3.14: `st_dev`, `st_ino`, `st_mode`, `st_uid`,
  `st_size`, `st_mtime_ns` and `st_ctime_ns`. They are compared as Python ints,
  never packed to a fixed width; on Windows `st_ino` can be up to 128 bits
  since 3.12.
- **No raw `st_ctime` on Windows.** Since 3.12 it holds the creation time,
  deprecated, and a future release changes it to change time. A Windows stamp
  must take change time from the repository's `platform_files` /
  `windows_files` shim. Windows still keeps the full derivation until that is
  verified (below).
- **Free-threading safe.** Free-threaded builds are officially supported from
  3.14 (PEP 779). All shared evidence state (`hold.evidence`, the epoch) is
  read and written only under the existing coordinator `_lock`. Nothing may
  rely on the GIL making dict or int operations atomic.
- **Tested on the supported versions.** The oracle and trace-completeness tests
  must run on each Python version the project supports when this lands.

**Open until measured.**
- Windows keeps the full derivation until its `stat` cost and NTFS directory
  change-time behaviour are verified.
- The visual native scope's `_check_path` interaction is unverified. Reuse is
  disabled inside that scope unless it is shown harmless.

### TASK-34200 amendment — file identity is path + inode, not the device

Status: **Approved by the owner on 2026-10-03** (chosen over a volume-UUID
identity and over filing only).

**Context.** The owner's Mac rebooted on 2026-09-28 and its data volume came
back with a different `st_dev` (16777234 → 16777230). The admission registry
pinned `inode:<st_dev>:<st_ino>`. So the bootstrap marker, the same file with
the same inode at the same path, no longer matched its own registration, and
every start of the app, on any profile, failed closed with "Recovery required:
recovery_scope_uncertain". No recovery operation was pending. The recovery CLI
has no re-enroll for this; the owner's machine was unblocked by moving the
registry aside.

**Decision.** Identity tokens are the path tokens plus `inode:<st_ino>`
(`bootstrap.inode_token`). Every comparison against stored tokens goes through
`bootstrap.identity_view`, which reads a token recorded before this amendment
(`inode:<dev>:<ino>`) as `inode:<ino>`. Existing registries therefore keep
matching across a renumbering; new registrations record the device-free form.

**Consequences.** Replacing or copying a file at a registered path still
produces a new inode, so that fence is unchanged (pinned by
`Tests/Backup_Recovery/test_admission_device_renumber.py`). One case is weaker:
a different volume mounted at the same path whose file has the same inode number
would now match. That needs a volume swap at the same mount point and an inode
collision, and it was accepted. Matches are now a superset of before, and every
comparison a false inode match could flip fails closed: admission groups more
namespaces (more locking), and the activation, publication, replacement,
storage-admission and later-rollback scope checks refuse. Nothing that was
refused before is admitted. A malformed stored token is never normalized, so it
cannot match. The PERF-08 per-call posture stamps keep
`st_dev`: they never outlive a process, so a renumbering cannot reach them.

### TASK-34100.17 amendment — first-run setup confirmation and keychain-held provider keys (2026-10-03)

Source: the [first-run setup shape spec](../../Docs/superpowers/specs/2026-10-03-first-run-setup-shape-design.md), approved by the owner on
2026-10-03, and [TASK-34100.17](../tasks/task-34100.17%20-%20Owner-approved-design-spec-for-the-setup-flow-Quick-track-tldw-server-re-run-dashboard-Say-hello.md).

**Confirmed.** Restore stays reachable from first-run setup (decision 1: "exposed
through canonical F9 Settings, first-run setup, and a dependency-light
pre-bootstrap recovery launcher"). It stays on Welcome, and plain-text setup names
the recovery command.

**Amendment.** Provider keys a user chose to keep in the OS keychain (an opt-in; the
default store stays config.toml) are Chatbook-owned keyring values under decisions 5
and 8: excluded from portable export by default, and captured in local rollback
archives through a typed owner adapter. Under decision 9, isolated restore remaps the
persisted `credential_scope_id`, so a restored profile never reads or overwrites
another profile's keys.

### TASK-33560 amendment — ordinary raw and witness evidence reuse (2026-10-06)

Status: **Accepted implementation direction; targeted qualification recorded, independent implementation review pending.**
Independent preflight, meaningful warm-path RED, and a retained-owner actual-app
idle baseline preceded production changes. This
extends the owner-approved PERF-07/PERF-08 stamp model above. The already approved
one-second maintenance probe interval remains unchanged; no new polling or
pause-latency tradeoff is proposed.

**Problem.** `acquire_storage` already reuses ordinary admission evidence, but
MCP selection also calls the shared `generation_witnesses._witnesses` reader.
That reader independently re-derives source scope, startup permission, paired
control records and registry state. Raw operations separately derive pause
groups, parent pin chains and config companion scope. Reusing only a store
getter or storage acquisition leaves those original paths active.

**Decision.** The same live `_Hold` may keep bounded, process-local positive
evidence for these exact ordinary derivations, using the existing `_Evidence`
posture/content fields, settle margin and epoch. Each entry is tied to its
actual hold, namespace tuple, bootstrap root, selector and selected paths.
Results containing mutable records or witnesses are defensively copied; a
consumer cannot change cached authority by editing a returned list or dict.

The permitted derivations are:

- The complete shared `_witnesses(path, lease)` result, including
  `_source_scope_admitted` and `_paired_witnesses`. The actual lease's execution
  context and all existing provenance/selection gates remain per-call checks.
  Dependencies include every fixed control record and registry input, all
  registry roots needed for source relevance/containment, the complete chains
  of every consulted historical `path:` token (their resolution is an input
  even when registry bytes are unchanged), the selector, and every relevant
  activation store/generation chain and `required.json` read. A stage whose
  historical/alias dependencies cannot qualify stays on its original fresh path.
  This caches passive evidence, never activation approval or tool permission.
- The registry/group derivation in `Admission.pause_requested`. Its dependencies
  include all registered roots, including foreign namespaces, and every input
  to absence/overlap determination. The actual registry lock and every gate's
  fresh open, identity observations and nonblocking flock remain per-call.
  A cached group never substitutes for a current native contention result.
- A successful raw parent-chain proof. Each operation still owns a physical
  parent descriptor and its original cleanup/uncertainty lifetime. Reuse needs
  the complete chain to match before and after descriptor acquisition, and the
  descriptor's identity/posture to match the fully derived parent. A held
  descriptor or leaf-only check does not prove current pathname ancestry.
- Config companion metadata derived under the existing registry shared lock.
  Every current member's inode/type/link checks, foreign overlap checks, source
  selection, parent posture and original lock lifetime remain in place.

Fresh history temporary children may reuse only confirmed directory containment
within the same ordinary group, while their own complete chain/leaf state is
observed on the current call and after its independent lease is counted. The
directory itself must receive two full positive containment derivations under
the complete selector/group evidence; an admitted file never proves its parent.
`read_recent` can migrate legacy content, so its
temporary creation and publication authority is never omitted on a warm read.

**Recording and fallback.** Two full positive derivations must bracket identical
complete dependencies/stamps at an unchanged epoch, with the existing one-second
content settle margin. Evidence is read/published under the coordinator lock;
filesystem work stays outside it. No reuse is recorded for pending/intent state,
absence-proved roots, symlinked chains, unqualified storage, startup reacquisition,
maintenance/capture, or Windows. Any stamp, epoch, hold or dependency mismatch
runs the original derivation with its original result and refusal reason.
Allocation or uncertain-close failures retain their original resource custody;
they do not select a weaker fallback. All counted-before-final-check ordering
and independent participant/lease lifetimes remain unchanged.

**Required evidence.** Actual warm readers for all five MCP sources must reach
their bodies while skipping the expensive derivations. Differential mutation
oracles must compare exact results/reasons against reuse disabled, including the
  existing catalog, foreign roots/historical path retargeting, activation
  requirements, leaf replacement, fallback creation and fresh history members.
  A dependency-completeness trace
must cover every skipped input, with an omitted-dependency negative control.
Native gate contention must still request pause after a warm false observation;
physical FD identity, cancellation and retirement must remain observable.
A task-owned paired real-app boot/settled-idle probe must bill unchanged work at
the existing cadence and demonstrate at least a further 50% idle-open reduction.
Original completed PR performance budgets are retained, not replayed as this
task's measurement. New verification is targeted to the changed paths.


**TASK-33560 qualification checkpoint (2026-10-06).** The retained-owner actual
app pair uses the same frozen script and unchanged real timers: 884 to 286
native opens in ten seconds (67.65% lower rate), ten native maintenance probes
and forty credential polls in both runs. The intermediate 574-open result failed
the further-50% requirement and is preserved. The earlier unbound probes are
setup evidence only. A near-worst-phase real native pause was noticed in 0.976 s,
began actual local pause in 1.070 s and entered exclusive maintenance in 1.109 s
at the already owner-approved one-second interval. Fifty-two new safety controls
passed; two additional exact permission parse-pause controls preserve the
original `storage_locally_paused` refusal and unchanged bytes with reuse enabled
and disabled. A related selection remains non-green (six passed, one default-
False setup failure), and nested permission RMW completion across pause is not
claimed. The [portable report and manifest](../../Docs/superpowers/qa/2026-10-06-task33560-raw-evidence/report.md)
bind raw setup/failure history, exact source snapshots, measurement scope and
unchanged baseline static diagnostics. These targeted checks do not renew the
original completed PR budgets or certify broader platform/capture coverage.


### TASK-34408 clarification — bootstrap directory creation durability (2026-10-04)

Registration must durably establish newly created bootstrap ancestry before it
publishes a pending fence. Use the existing intent-before-mutation pattern: an
exclusive private `.tldw-bootstrap-directory-create.pending` in the pinned parent
is flushed before mkdir; mkdir, its parent barrier and intent retirement use
that same native parent handle. Any surviving intent in the ancestry refuses a
retry, including one using different case or a Windows short-name alias. No
permission change can reinterpret an interrupted creation as completed.

A fixed private `ancestry-settled.json` records the bootstrap directory identity
and canonical path only after creation settles, before any new pending record.
It cannot be established over an unresolved legacy pending record. Readers
validate it as local control evidence. New publication reflushes the pending
record and its containing directory; unchanged system ancestors need no write
access. Legacy pending evidence without this receipt retains the previous
required ancestor barriers, and failures remain refusals. No recovery evidence
is automatically repaired or removed after an interrupted creation.

Receipt identity follows the TASK-34200 amendment: Windows persists its NTFS
volume serial and inode; POSIX persists the inode and canonical path with a null
device field, because POSIX device numbers can change across a reboot. Readers
compare the receipt with the actual pinned directory, not an earlier path probe.

This corrects the Windows system-directory flush failure while preserving the
existing native identity, privacy and required persistence contracts. See
`Docs/superpowers/plans/2026-10-04-windows-recovery-verification-fixes.md`.

## Dreams, Guardian and capture provenance ownership (2026-10-12)

The PR2921 integration declares optional Dreams v6 and Guardian v2 stores with
exact selected default/custom paths, participant drains and installed schema
catalogs. Absent unused optional stores remain absent. Supported populated Dreams
v1-v5 predecessors and Guardian v1 (migrated to v2 per ADR204) require exact admission, rollback/reopen and
unknown/future/hybrid refusal before their catalogs are accepted. Collections v5
and Subscriptions v3 preserve conservative URL lineage across capture, relocation
and restore. Recovery cannot turn a legacy unmarked URL into USER_ENTERED.

Restored Dreams/Guardian automatic behavior is inert until current activation
review accepts the selected owners; restored settings/rules alone grant no runtime
authority. Ordinary startup need not open Subscriptions to reconstruct source
provenance: the source store and actual fetch boundary own that decision. New
finite thread work drains under existing maintenance owners and retires only its
own acquired native handles. No namespace exemption, borrowed-handle closure or
weakened schema validator is authorized by adding these owners.


## Current-owner Send integration (2026-10-13)

Finite callback admission covers the complete synchronous body, before exact newly acquired worker handles retire. Current Goal, Dreams, Guardian, RAG, borrowed/open-transaction, memory and custom owner boundaries remain; no foreign or mass closure is permitted. Issued native futures must settle through repeated cancellation before their creator closes, with actual ordinary commit outcomes retained for recovery. Preserve current schema/recovery catalogs and Rules helper physical capacity/deadline ownership. This introduces no schema or new lease authority.

Raw pin derivation consults the existing ordinary-hold eligibility only for optional evidence. Ineligible evidence is omitted; actual operation holds, fresh native checks and descriptor retirement remain unchanged. Windows batching/security projection is a separate prerequisite requiring actual native qualification; POSIX controls never establish Windows acceptance.

### 2026-10-13 current Console canonical MCP observation

An accepted installed MCP raw operation retains its exact canonical-path storage lease alongside destination leases through its full callback. Nested recovery selection may consume only that operation-owned canonical lease after original source, participant, process, thread, task and live native custody checks; selected recovery-destination authority cannot substitute for canonical authority. Source and parent proofs execute outside the coordinator lock with custody rechecked afterward. New/later/foreign reads still acquire admission, and all actual path, generation, source and pin checks remain. This reconciles the accepted catalog maintenance lifetime under ADR230; it grants no cached permission or Windows qualification.


### Current checked Console presentation — 2026-10-13

A finite original configuration operation may issue detached display-only data tagged with its checked generation/path and exact screen/session/settings/database owner. The operation and native handles retire before synchronous UI consumption; the result carries no lease, permission, dispatch or persistence authority. Original live action/configuration callers remain fresh. The current config_sync owner may use this issued warm presentation only while its source/participant/owner, original one-second age and publication checks hold before and after rendering. Cold owners defer to the existing coalesced refresh; exact expired pending refreshes request retry. Custom/unqualified direct reads retain the original checked native route, with nonblocking maintenance/REBUILD/FILE and error policy preserved.

Pending-only Inspector data uses current selected-session in-memory decision facts with exact owner fencing; it never claims old provider, scope, evidence, recipe, readiness or action facts are fresh. First persistence may recognize only the original exact Session/host/incarnation transition from its completed full predecessor. Unknown fields stay explicit, Review retains live authority, and full refresh/retry remains required. Rules phase-only chip and bound-controller Stop remain independent of these reads. Pricing/context metadata may be detached only under directly consumed stock source checks; replacement/custom routes preserve their existing behavior. Finite reads retain physical custody through repeated/all-task cancellation and shutdown.


## Current PR3023 compact lifecycle reconciliation (2026-10-13)

### TASK-34406 clarification: finite compact model setup reads

The compose and mount lifecycle paths in the stock compact model selector must avoid running the public checked provider-settings reader on the UI loop. They use one finite background invocation of the original public reader, retain its native checks, and apply the returned options and defaults only to the same mounted widget, App, configuration mapping, selection and source generation. The compose phase may yield controls from the current in-memory options while the checked refresh is pending. The original explicit provider-change action and custom reader contract remain fresh.

Capture definition-time stock reader metadata and reject source or owner changes before invocation and before publication. Retain and drain the exact worker on cancellation, repeated cancellation or unmount, including physical resource retirement, before accepting another lifecycle result. Do not publish over user choices made during the wait. Preserve the existing default-provider resolution, model fallback, Select-change suppression, temperature and control-bar synchronization. No permission or native posture verdict is cached; no TTL, timer, source guard, startup or Send budget changes.

Acceptance requires genuine held original-reader evidence for both lifecycle paths, actual UI-loop progress during the hold, normal worker and native retirement, current-source and owner controls, and the original provider/default-selection tests. Cross-platform and whole-app performance gates remain separate.


#### Compact model display inputs and transient cache replacement

The stock App retains its constructor settings mapping while ordinary original settings reloads may replace the global cache. Object identity with that transient cache, or its last source marker, is therefore not an eligibility proof for a finite stock provider read. Exact plain App mappings and nested display/default values may select that read under the existing defining callback/class/lookup, current lexical configuration identity, parent, loop and owner fences. These input values grant no native authority; the original public callback retains fresh permission, path and posture checks for each invocation.

Capture and recheck the exact App mapping and its plain inputs without rebinding either App or cache. Custom mapping classes or nested coercions, customized readers/bodies/classes and unsupported sources retain the direct lifecycle contract. A preinstalled exact plain dict is display data under the same rule; it cannot grant storage or Send permission. Mid-read mapping, user selection, source or generation changes still refuse publication, and the exact original callback Task still drains before retirement.




## Current PR3023 Collections finite setup and reconciliation

### TASK-34406 clarification: finite deferred Collections capture setup

The stock post-ready timer currently calls the synchronous Collections capture initializer on the UI loop. The source-current contained whole probe records this original caller during the idle UI pause; detached setup must preserve the fresh path, data-root, schema, offline-store and legacy checks. This amendment refines this ADR's finite callback lifetime and preserves ADR113 Local/Server authority selection. ADR085 concerns the activity receipt switcher and does not govern this initializer.

Only the original deferred timer with the exact existing stock file-backed LibraryCollectionsDB may select one finite background build. Keep constructor and synchronous first-use/custom/memory routes unchanged. The callback invokes the captured original native readers and builders, returns detached pieces, and physically retires only its newly created worker connection/resources on that same worker; existing borrowers remain live. The UI loop constructs the non-native scope/service, publishes fields and performs original authority activation only after exact App, deferred scope, database, original defining source bindings, selected configuration path/generation and runtime owner still match. A first-use winner, replacement, changed source or shutdown cannot be overwritten.

Retain the exact initializer Task and native callback through cancellation, repeated cancellation and failure. Capture shutdown seals new initializer admission and deactivates the current scope before cancelling/draining the initializer, and completes the existing extraction shutdown before creator-resource close. A cancelled Task alone cannot prove native retirement. Late timer calls cannot start after this boundary; no result or authority survives retirement for another initialization. Generic unmount cancellation occurring later is insufficient.

Keep the original timer interval, source/permission checks, reconciliation behavior and direct APIs. No configuration or native permission cache, longer TTL, constructor-wide guard, await-held native scope or performance ceiling change is introduced. Original Collections app-wiring contracts and genuine held native build/source/owner/first-use/cancellation/shutdown controls establish acceptance. Whole-app startup, Send and platform gates remain independent.


The current reconciliation owner also retains its two original ordered callbacks (interruption then offline batch limit25) under the same finite read primitive. Capture shutdown closes admission and drains that owner set before extraction shutdown/creator resource close. Direct source callbacks, exact captured database and operation-owned scopes remain unchanged.


### Current Character finite callback custody — 2026-10-13

The existing Character controller retains each issued exact file-backed CharactersRAGDB callback through physical return before cancellation reaches its caller. It reuses the Console concurrent-Future preparation lifetime around the same operation_owned_connection and _core_operation scopes as the existing DB offload; only newly acquired handles close, and existing borrowed connections/transactions remain caller-owned. No global DB offload cancellation behavior changes. Memory, subclass and custom database routes keep their original offload and callback arguments, errors and values. The controller and current view-worker owner retain the issued lifetime; an asyncio Task cancellation alone is not native retirement.

The accepted TASK33620.15.1 run-active one-second _scope_checked cache and _scope_invalidations remain authoritative, including unsettled observations and invalidation during refresh. Display-only cadence and paired/inner batching are separate qualifications: preserve original ambient midpoint checks on the loop, direct/custom reads, complete source checks before adopting stock bodies and all post-retirement owner/publication fences. No permission cache, new service, longer deadline or whole-Send performance claim follows from a finite callback reduction.

The exact file-backed Character scope may keep its existing before/after metadata reads on one finite owned handle. The intervening ambient identity check still runs on the issuing event loop through a bounded concurrent Future, with the source ten-second handoff limit, cancellation of expired checks and the final original post-return validation. This neither caches metadata nor changes admission/transaction scope. Memory, subclass and custom DB routes retain their preceding two-await callback behavior; current run-active one-second scope reuse and invalidation remain unchanged.

The stock active display may carry that same original display-owner closure through refresh_if_scope_changed into the existing finite inner batch. This does not establish a two-second memo on the active path or alter the original one-second _scope_checked/invalidation policy. Recheck original definitions after run/owner callbacks and scope awaits before optional keyword dispatch; dynamically customized no-argument callbacks retain the original route.

TASK-33620.15.6 (2026-10-19): the stock display, active and idle, may also decide inside that one inner batch. The batch receives the displayed fingerprint, ends after its first fresh pair when that still matches, and otherwise loads and fence-reads as before, so a changed check opens one finite handle (one ADR-125 helper) instead of a probe handle and a batch handle. Publication waits for the callback's retirement and advances the generation as _begin would. Outcomes keep the two-callback route's semantics: owner drift or a changed qualified body during the read publishes nothing and, as the original route's refresh did on entry, drops the last-successful-refresh marker so the idle two-second memo cannot be re-armed from a list the check never reloaded; a scope that moved during the load, and a first read that did not decide for a current owner, take the original refresh and probe routes; dynamically customized no-argument callbacks retain the original route. No metadata cache, new coordinator, admission or retirement change follows; forced, direct and custom routes are unchanged.

TASK-35961 (2026-10-27): a display check whose display shows a settled fingerprint no longer qualifies every stock reader on the UI loop before its finite callback. The loop qualifies what runs on it (the display entry's checks, the identity readers the selection calls, `_await_database_work`, which then receives the finite callback on the loop, and the readers each midpoint of the first scope read calls, on every attempt); the callback qualifies every reader in the worker before and after each read, as before, so no changed body runs, and a reader changed after the selection is refused before anything is read (no handle opens) and the check takes the original route. A first scope read that does not settle, or a callback that fails (in that read or after it), for a current owner is the probe's outcome: the caller takes the original route's branch for it without a second probe handle. No metadata cache, coordinator, admission or retirement change follows.

The accepted Character display memo is optional stock presentation only: two-second same-owner reuse never changes explicit/custom fresh actions. Current run-active one-second scope reuse/invalidation remains the preceding owner and is not replaced by the older source removal. Display work holds its existing lock through finite callback retirement, rechecks the captured source/ambient owner after awaits, and cannot establish a memo from error, cancellation, displaced publication or an unrelated prior successful state. No private asyncio coordinator is needed around the existing physically owned await.

### 2026-10-13 — Literal Windows argv codec prerequisite (TASK-34406)

Frozen source TASK-34404 AC13 and commit `7f0b51a172` supplied a narrow
prerequisite for valid Windows executable paths containing literal `\x`.
That task is absent from the current branch; only this outcome is reconciled
under TASK-34406. The current original private writer reproduces a
`ConfigSerializationError` for the literal `\x64` path, while the ordinary
path control succeeds (current-writer RED r2: one failure/one pass).

The three existing config serialization consumers use the original TOML
codec for ordinary values, including its one-argument fault seam. Only an
exact builtin string containing literal `\x` selects the special string
encoder; the helper is imported on that first affected use. Keys, other
values/codecs, argv spelling and consent fingerprints are unchanged. The
writer's original parse-back, atomic private admission, selected-source
checks, publication/cache ownership and error boundaries remain mandatory.
This does not extend the writer to promise fidelity for unrelated legacy
control-character behavior, normalize arguments, or add a dependency.

Cross-platform codec and original writer/Hook Save controls are distinct
from actual Windows native execution/retirement evidence. The remaining
source-only TASK-34404 outcomes are not completed by this amendment.

### 2026-10-13 — Current Change Review marker read reconciliation (TASK-34406 AC20/42)

A real SQLite authorizer on the current bridge reproduces reads of unrelated
legacy run fields and child/step payloads for both file and memory stores,
while primary ordering, anchors and durable snapshots already match. Add the
source's read-only primary ID/assistant-anchor query to the existing
AgentRunsDB connection owner. An exact stock `list_runs` definition selects
that projection; legacy adapters, subclasses and replaced callbacks keep
their preceding `list_runs(..., include_superseded=False)` route. No schema,
status, history or native admission policy changes.

The marker reader captures the selected DB and existing render callback,
keeps caller-owned `operation_owned_connection` custody and preserves the
optional snapshot-error fallback. Shared-loop offloading and late-publication
fences require separate current-owner native/cancellation qualification
before integration; SQL projection alone does not establish that lifetime.

The original-return native control separately reproduces zero shared-loop
progress while the actual stock marker SELECT is held. The existing marker
projection may prepare one exact stock file-backed read through
`run_preparation_read`, observed by that projection and the current runtime.
The callback owns its finite core operation and retires only the connection
it acquired; a prior same-worker borrower and a replaced foreign cache remain
owned by their original callers. Source/body/default, DB/local/path, runtime,
coordinator, conversation and publication-revision changes refuse publication.
Cancellation, including repeated cancellation, waits for physical retirement.

The existing transcript caller awaits preparation before capturing messages,
then uses the current shared screen-closure predicate. Custom and memory
readers retain their preceding direct contract; the current send-ack overlay
and all subsequent transcript work stay in their existing order. No storage
permission, broad cache, timer cadence, shutdown deadline or native platform
claim is introduced.


### Current PR3023 browser finite pair reconciliation

The current flat persisted browser retains its global/Default scopes, generic-character query filter, pagination, partial-error/custom-service ABI and newer archive/membership/cache-token publication checks. Actual original-source qualification reproduces two physical opens for the stock pair, changed-source publication and captured-handle retirement gaps; original App shutdown also returns while its issued browser callback is still native-live. Only the qualified stock pair shares one finite counted worker interval. Its existing controller preparation-read owner retains the private executor Future through cancellation, and its captured Notes handle retires after operation exit without touching caller borrowers or a replacement cache. Definition-time consumed producer records select or decline this optional path; custom/memory readers keep the previous route. The shared Notes close policy is extracted with its ordinary default error/rollback behavior preserved; strict captured retirement is internal to this finite reader. No global DB cancellation contract, new service, schema, deadline or authority change.

### 2026-10-13 — Native metadata prerequisite test plan (TASK34406/34563.36)

Root released test-only qualification preparation before any Windows optimization selection. Keep current Windows full derivation, actual owner/security projection, ordinary-hold exclusion and accepted TASK34408 fixed creation-intent durability unchanged. Exact source invalid-ancestor and ancestor-replacement controls are distinct from newly authored standalone fresh descriptor/absence/order/native retirement/uncertain-close controls. Source OPT74 native counters assume both one-name validation and TokenOwner queries; retain them unchanged for their later stage, never label them a current-security/full-ancestor baseline. Source binding-tree custody controls require their original missing owner and cannot be silently imported as facade tests. An independently reviewed exact test snapshot and actual supported Windows execution precede any product prerequisite release. Portable collection/skips establish no native qualification; elevated original-token policy and acquisition reuse need separate review.

### 2026-10-14 — Fresh Windows metadata prerequisite, before optimization selection

The independently reviewed supported Windows capability run38515921962 keeps
the original73 controls passing and records12 failures solely for absent
metadata APIs/retained-close type. These are capability failures, not evidence
that any new native metadata behavior ran. Under TASK34406/34563.36 add only
fresh named scalar and batch metadata observations with the current TokenUser
security projection and copied exact self-relative descriptor bytes. Both APIs
use the same checked native handle custody. Full component chains remain
validated before native access; one-name validation is not selected.

Every newly acquired handle incarnation enters custody before metadata/NTFS
validation can fail. Retire each once, including failures before publication;
a false or raising CloseHandle retains the exact native owner, numeric handle,
known identity, path and close error in the defining exception, without retry.
A retained numeric handle alone never authorizes later cleanup. Ordinary
stat/fstat, their custom callback arguments and existing error behavior remain
unchanged. No process-wide closer or authority cache is introduced.

Keep current fixed creation-intent durability, full derivation, Windows reuse
exclusions, TokenUser policy and all ordinary security guards. TokenOwner,
scoped acquisition reuse and OPT09/36/74/task22 require separate release. The
scalar and batch uncertainty tests must each exercise real protected-HANDLE
failure plus injected before/after/raising outcomes, with exact incarnation
cleanup and no blind retry. Independent frozen review and actual Windows
behavior/refusal/retirement qualification precede optimization selection.

### 2026-10-14 — Current metadata optimization preselection tests

The separately reviewed metadata prerequisite passed105 actual Windows controls
on exact snapshot e1b9c7e30617ee9c1c9c94a930ee438b5b68baf6. This releases only
current full-ancestor counter and config-observation test preparation for
TASK34563.36/.28. Preserve current TokenUser, opener-captured identity and exact
five-field config posture projection. Original source TokenOwner counters,
six-field descriptor stamps and absent reuse helpers are historical contracts,
not current baseline fixtures. Native birth observers must be passive and
assert only after owned cleanup. The config proposal must preserve ordinary
error/custom/duplicate/order/memo behavior while retaining and propagating any
new metadata-close uncertainty before fallback or further work. Exact test
review and supported-native baseline precede any product selection or a
bounded amendment for that boundary. No reuse, elevated policy, OPT09/task22
or optimization product is released by this test-preparation note.

### 2026-10-14 — Connected Collections defining ownership

Move only the existing connected Collections construction/deferred setup,
finite read, publication/reconciliation and shutdown chain into actual
app_collections_wiring functions and a real CollectionsServiceWiringMixin.
ServiceWiringMixin inherits the original callable descriptors and original
module importing/patch slots hold the actual implementations. Keep the current
setup source checker in its original owner and enroll only source records
already consumed by the selected route; constructor-only/custom functions do
not gain a blanket refusal predicate. Original live collaborator slots, bound
partials, defaults, scopes, result fields, transactions and borrowed ownership
remain with the same App/database/runtime.

The already recorded defining-module pointer is retained in the captured setup
source. Validate it before the retained request/currentness entry reads a task,
exception class, namespace or proof reader. The issued initializer uses that
captured original module through its existing await/refusal/finally path, while
reading the module's collaborator slots live. Preserve exact obsolete/optional
unavailable/cancellation categories and physical read retirement before setup
clearance or creator shutdown. There is no new storage authority, task owner,
closer, retry, fallback, service or source policy.

The exact connected proposal4be7147c and scoped independent reviewf17aa6ea
release the four-file current integration after declared plan recording. Actual
stock held-pointer negatives and3 prospective passes qualify guard ordering,
not whole native/latency acceptance. Existing native metadata and all withheld
optimization policies remain separate; original affected cancellation, source,
custom, borrowed, first-use and shutdown controls precede final acceptance.

### Current PR3023 original receipt hydration and fleet recovery lifetime

TASK34406 AC53/54 retain the actual current runtime hydration service, authority token and runs owner. Exact stock file-backed Runs and standard marks/Characters storage use existing operation_owned_connection scopes around the complete synchronous hydration callback; pre-existing borrowers and transactions remain owned by their caller. Memory/custom runs retain their preceding close branch. The existing runtime preparation-read set retains the original callback through repeated cancellation, and the original hydration Task remains referenced until physical callback and task retirement.

Fleet recovery stays with its existing coordinator and run_owned_db_call API. Runtime disposal selects only the exact stock coordinator already installed in the controller's ordinary _fleet_wake field; custom presentation facades acquire no required getter, method or refusal policy. The same captured stock coordinator is synchronously fenced before the first disposal await, then carried to the inner join before store/creator cleanup and the outer finally backstop. Controller shutdown also joins its exact recovery task before its no-stream return; recorded waiter cancellation is delivered after cleanup. Disposed new/deferred scheduling, post-native-await steps and locked final readiness/error publication remain fenced. Current loop task-factory, original grace, errors and generic DB callback policy are unchanged. Original7 source controls plus4 actual early-worktree-close/replaced-controller/facade/getter controls qualify this scoped change; unrelated incomplete slots fixtures remain negative evidence. No generic custody registry, storage authority cache or optimization selection follows.

### Current PR3023 original citation-count callback lifetime

TASK34406 AC55 retains the already-issued Console citation-count Worker through its original database callback. Only the exact stock CitationTraceRepository with exact file-backed CharactersRAGDB shields the captured run_owned_db_call Task through repeated cancellation, consumes its original outcome, then delivers cancellation. The existing generic DB callback/operation-owned connection and query argument ABI remain unchanged; custom, subclass and memory routes keep the preceding direct await. Existing generation, signature, eligibility and repository-token publication checks remain current. Newly acquired native handles retire in their original worker scope, borrowers remain usable, and original callback errors retain identity. Existing host group membership already includes this Worker; it now waits on its actual producer rather than relying on synthetic group controls. No global database cancellation policy or custody registry is added.

### Current PR3023 original retrieval-display callback lifetime

TASK34406 AC56 opts only stock file-backed retrieval display into the existing finite read owner. The synchronous conversation, world-book and dictionary producers keep their exact current callback, database and original operation-owned connection policy. Retain and shield the already issued coroutine/Task through repeated waiter cancellation, consume its original completion/error, then deliver cancellation before later reads, cache writes or UI publication. The shared resolver's optional retain_display_reads selector defaults off; ordinary prompt/default calls, custom getters/services, subclass and memory routes preserve direct cancellation and the existing error boundary. Qualification is checked inside the original workspace registry try, so getter failures retain their prior category. No generic DB cancellation change, new owner registry, source authority, timeout, retry or cross-owner close is introduced. Creator and borrowed connection retirement remain with their original synchronous scopes. Exact c287 three-source proposal and original314 per-case reconciliation authorize saved-source qualification; parent summaries without retained raw native child receipts remain limited evidence.

### Current run-log preparation lifetime

The run-log context optimization remains inside the original synchronous acquire_storage scope. The exact acquired lease and native hold retire before bind returns or its nonfatal error boundary completes. No lease spans an await, no fallback retries an uncertain close, and source-sharing fallback retains the original native operation. This is the existing finite lifetime contract, not a new admission or recovery authority.

### Context display database affinity in current PR3023 integration

The disposable Context reader uses its finite worker only with known stock repository and persistence collaborators whose actual databases are file-backed. Memory databases and unknown/custom collaborators run the same captured probe and projection on the issuing thread, preserving their existing connection and borrowed transaction affinity. Keep current owner checks around that read. Supplied global policy, including explicit None, remains an input; an unset policy still uses the original optional reader. This fallback adds no permission, cache, native authority or general DB cancellation policy.

Exact source and controlled qualification are recorded in the Context affinity proposal and prospective result binding in the PR3023 evidence directory. They include real generated-prefix memory, explicit policy, custom borrowed transactions and the original file-backed held/repeated-cancellation controls. Saved real-path qualification precedes final integration acceptance.

### Complete Eval persistence safe point during current participant drain

The installed Eval participant asks its existing persistence_safe_point callback for readiness outside the coordinator lock. This preserves the complete effective-config, explicit-profile-overrides and failed-save contract, including an explicit override equal to a shipped default. The original admission, pending operation, hold and post-callback source/closed-state checks remain unchanged. Callback errors retain their original identity, and custom or uninstalled loaders keep their existing route. No partial mirror, native authority or new refusal policy is introduced.

The original override-only dirty cases and the scoped error, admission, selector, writer and coordinator controls qualify this correction. The selector fixture exercises actual source rejection at the original scope boundary both while closed and after resume; gate closure alone grants no capture authority. Saved real-path results precede final integration acceptance.

### Character ambient cancellation transport in current integration

Both existing worker-to-issuer ambient handoffs transport the original BaseException through their existing concurrent Future wrapper. Supported accessor cancellation retains its exact object and cause, reaches the original coroutine error boundary, and retires the actual native callback before creator cleanup. Existing reader-change handling, custom and memory routes, source checks, publication policy and ten-second timeout remain unchanged. No general cancellation or retry policy is added.

The current native cancellation failures and custom comparison remain distinct from the reviewed candidate results. The candidate passes the corrected three cases and thirteen original error, source, borrowed and native lifetime controls. Saved real-path qualification precedes final acceptance.

### One pause probe for a repeated current stock hold

The final raw scope check may share a False pause query only across the same exact stock hold, authority and namespace object in that finite operation. Every counted lease remains live and independently retires through its original path. Admission records its own original query at definition; Raw rechecks its callback, code, globals, defaults, closure and class lookup/dictionary identities on each occurrence. A custom or changed callback follows the original dynamic per-lease route. No pause result survives the operation, and no permission, native evidence or recovery authority is cached.

The original six stock/custom/mapping/mid-call/maintenance controls and three default/lookup controls qualify the bounded selection. Their native claims are limited to the original asserted boundaries; neither every physical close nor Windows work is inferred from lease-set cleanup. The complete Eval persistence safe-point correction remains intact. Saved source qualification precedes final integration acceptance.

### Historical display task creation failure retains its issued callback

The existing stock file-backed historical display loader captures the same database callback and arguments before task creation. If the loop factory raises after issuing that exact coroutine, the loader recovers and joins only Tasks owning that coroutine, without cancelling the inner to_thread operation. It consumes the issued outcome before re-raising the original creation error outside the existing business read-error handler. Only an unissued coroutine is closed. The defining owner's pending flag resets in finally after known work retirement, so retry cannot overtake a live callback.

This local recovery follows the existing view-worker pattern and adds no generic task registry, database cancellation policy, source permission or timeout. Original successful creation, repeated waiter cancellation, borrowed connection, currentness, cache and publication behavior remain. The real App/view-drain factory cases and original five controls qualify these bounded paths; they do not establish universal immediate-terminal or arbitrary custom factory recovery. Saved real-path qualification precedes final integration acceptance.

### Checked standalone cost derivation — 2026-10-14

TASK34406 AC5/51 routes the existing zero-argument cost builder through the existing checked synchronous presentation owner. Select the current session and store once in the original order; ownerless state clears before configuration/pricing work. The original derivation body and optional error boundary remain. A before-body or post-body refusal retains the last accepted display, cache classification and two outer pricing memo references, so refused work cannot change the real TTL timer or seed a later memo hit. The existing coalesced refresh selects a fresh pair on retry. Custom zero-argument builders and the original ten-second timer keep their dispatch contract.

Original direct-entry and actual armed-TTL controls reproduced blocked loop progress under held configuration locks. Candidate d0d88f61 and independently reviewed original/new controls require genuine installed-path qualification with original bounds, real post-check refusal, ownerless Timer.stop/task join and fresh-owner/source replay. This extends the existing checked display contract; it adds no authority, general rollback or scheduler. Full branch/current-base/native/latency acceptance remains open.

### Exact owned descriptor retirement — current Task17 integration

Known descriptor cleanup uses only the existing exact issued raw operation, active process/thread/task ownership and registered FD membership. It does not re-admit new work through source/parent checks after revocation. Voice/visual precedence and the preceding checked fallback for unrelated, copied, foreign or inactive ownership remain. Uncertain known custody still reaches the original close owner, which refuses native retry and retains resources/leases. Subsequent open/read/write/publication gates remain fresh. The current source review and original ownership/count/uncertainty plus affected lock/posture controls qualify this bounded seam; no general native retirement, platform or whole-Send timing claim follows.

### Current draft-cost settings freshness

Current cost R3 correction before qualification: independently reviewed source77069a2f/a3fc4cd2 fixes two reached draft-estimate regressions in R2 while preserving checked warm behavior, original getter/error/ownerless/zero-arg ABI and three-reference refusal rollback. Only an existing same complete stock owner/source/current-Runtime projection with settings-revision-only drift selects the existing fresh nonblocking native config owner. No fallback follows presentationFalse; actual native post-body full-key/closing/Runtime/disposed checks retain prior display and request existing fresh retry. Qualify exact original two draft regressions, original four causal/ownerless/checked refusal cases and seven real held-settings/native postbody/lifecycle controls; all original bounds/native/Timer/error/source gates retained. Root source and TEST reviews precede guarded temporary installation only of a3fc, freshfa612 baseline and explicit current Task-governance rebind with all79AC unchanged. No task/source/nativeall/platform/base/latency/wholebranch completion. ADR required:no new ADR; existing126/230 clarified for this same-owner native selection. Original active-edit Mock failure reproduces on baseline and remains separate.


### TASK-34406 AC77: successful settled missing companion metadata

A complete successful result that the exact profile record is absent may use the existing ordinary POSIX hold-owned derived-metadata protocol. This is passive negative metadata, not admission authority. The original registry shared lock is still acquired on every call; successful complete derivations must bracket identical selector, registry, member, source and ancestor inputs at the same epoch and original one-second settle margin. The original temporary companion guard must close successfully before a missing result is published. The API still returns None and the caller still acquires both original fallback leases. Pending publication, uncertain cleanup, unsupported storage and Windows remain ineligible.

Only absence of the fixed creation-intent inputs already validated by selector evidence may participate in those stamps. A missing registered root, uncertain observation or arbitrary missing dependency does not qualify. Original fresh-result branches retain their member inode/type/link, overlap, selected-source, parent-posture and lock-lifetime checks at the same boundaries. The original missing branch returns passive None before the found-record-only companion-guard checks; absence metadata must preserve that branch and cannot create a companion guard or admission authority. Both independent fallback acquisitions and their original current native scope, source and custody checks still run on every call. This clarification adds no found-record-only checks to the missing route. Publication, profile enrollment, selector/registry changes and callback or defining-body changes invalidate evidence and retain the original fresh result/refusal route. Two complete successful observations are required even when the observed profile record is missing; a cold refusal never proves invalidation of engaged evidence.

The original six controls ran unchanged on actual Darwin and Linux before this clarification: each reached3PASS/3FAIL, with one avoided-record-walk RED and separate original post-retirement guard/reason-specific reference mismatches. Later controls must observe an active guard inside its operation, keep original retirement assertions after exit, preserve the actual earlier pre-body refusal and establish engaged negative evidence before mutation. No latency/census/platform-wide or task completion follows from the baseline. Existing authority, storage and lock-order boundaries are unchanged; no new ADR or cache is introduced.

### TASK-34563.28 / OPT36: current shipping config posture adapter

Under Task34563.28, the existing synchronous config user-data-directory posture helper may combine one eligible stock Windows observation through the already-qualified fresh metadata API. Its result remains exactly the current ordered five-field posture tuple, including duplicates/missing entries; copied descriptors are never memo/authority fields. The original bound verification, configured/default selection, guarded resolver, memo key/timing/brackets, locks and admission/native custody remain unchanged. POSIX and known custom callback/facade routes retain their original scalar invocation and error behavior.

Only a finite captured original definition/binding record may select the optional batch. It retains no native or permission result and introduces no generalized source service or acquisition reuse. Direct customization declines before optional work; a consumed source change within a live batch/projection invalidates that whole observation after original retirement, so no mixed tuple is published. This is not an atomic transaction across calls or immunity to arbitrary Python tampering.

The exact stock descriptor representability PermissionError13/marker may reach the original scalar observation only after the fresh producer has drained all metadata-owned births. Ordinary OSError remains unavailable. The defining retained metadata-close error is an intentional exception to that broad OSError-to-None policy: retain and propagate its exact failed native owners and original exception chain before fallback, None conversion, resolver retry or further work. Failed/raising close is not retried, and a numeric handle alone is never cleanup authority. Original owned cleanup still runs; the refusal forbids subsequent observation/acquisition/resolver work, not required retirement. Independently reviewed current-source causal, custom/held-source, actual descriptor and protected/raised-close controls plus supported-native results precede release. Historical prototype/counter/source results retain their original scope; no TokenOwner/elevation, Windows acquisition reuse, OPT74, whole-Send or latency acceptance follows.


### Workspace kernel source and layout compatibility (PR3023, 2026-10-15)

The existing optional finite stock run-log probe follows Workspace's current Kernel-first declaration under `backlog/decisions/353-sqlite-store-kernel.md`; that ADR's Proposed status is unchanged. Its finite source metadata must bind both effective Workspace lookups and the actual declaring Kernel methods, consumed local overrides/global hooks, wrapped/code/default identities and fixed class layout. It must not index inherited methods as if they were local definitions or copy older connection methods back into Workspace.

Cold and cached stock admission recognize only the canonical inherited `is_memory_db=False` layout, with no local field/method shadow and the same exact instance fields/native owner. Memory/custom/subclass/replaced source, body/default/global or class/instance shadow routes retain the original direct callback once with original return/error and lifetime. Generic source/function-current checks, Kernel implementation, `db.base` provenance, transactions, finite worker and owned/borrowed/uncertain retirement contracts remain unchanged; no permission or cleanup authority comes from this metadata.

The rebase incident is a saved-path collection `KeyError('_get_connection')` at Workspace's old own-class registry, before any test body; inherited-False cached eligibility is a separate source-supported mismatch, not evidence of a native leak. Existing cold/cached native and custom controls plus a small inherited-source refusal family qualify the repair. No whole-platform, latency or branch acceptance follows.


### AgentRuns inherited kernel qualification — PR3023 current integration

After TASK-33132 moves AgentRuns onto SQLiteStoreKernel, finite run-log and
Change Review reads retain the incoming MRO, db.base provenance and transaction
policy. Their existing exact stock qualification records the actual inherited
and defining kernel callbacks, own connection hooks, BaseDB connector and
consumed module globals. Fixed factory slots are shared as data by the two
existing readers; this adds no general MRO registry or new authority. Changed
sources decline before capture or invalidate an issued read through its existing
obsolete-result path, after the acquired handle retires. Borrowed, custom and
memory routes retain their preceding lifetimes and errors. Workspace's deferred
default and the kernel/AgentRuns immediate default remain unchanged; explicit
transaction keywords still win. Existing ADR-230 governs preparation ownership.


### Default-only Console binding display (TASK34406 AC22, Linux census follow-up)

Under [ADR028](028-settings-workspaces-category-and-folder-roots.md), Default
cannot have runtime folder bindings. The exact source-current stock file-backed
registry may therefore derive an empty tuple for the Console display read-view
and a wholly Default availability snapshot without opening a native callback.
This is immutable presentation policy, not a cached permission or DB observation.
Definition-owned policy methods, normalizer, Default identity and plain receiver
lookup must remain current; custom, memory, changed-source, named and mixed reads
keep their preceding route. Public/direct Default listers still freshly remove
legacy bindings. Keep the existing worker, generation, selected registry/database,
runtime, publication and cancellation checks, and recheck policy before accepting
the derived snapshot. A previously issued native callback still retires through
its original owner. No TTL, admission, native authority, deadline or census budget
changes follow from this exception.

### TASK-34406.2 — Admit explicit run writers and saved history at use (2026-10-16)

A stock Console run whose actual injected stock writer has an explicit root
admits that root before binding, instead of resolving an unrelated global
history root. Initial config/profile, database, workspace and permission admission
and physical worker/resource lifetimes still apply. Exact writer class, original
path/bind callbacks and consumed root must qualify; implicit, custom, changed or
stale public writers retain the global entry route. No admission decision is cached.

Conversation-scope saved-run search selects its current global root while the
profile/workspace scope is held, then retains history admission through directory
probes and actual segment loading. The canonical resolver consumes that admitted
root explicitly; a missing root never triggers a second implicit selection.
Custom readers retain their preceding one-argument ABI under the same scope.
This deliberately moves refusal for an unrelated global history source to its
actual search; refusal for the live writer remains before bind/provider entry.
Prompt-history persistence, audit order and durable checkpoints are unchanged.

Rejected: simply skipping global entry admission without guarding older-history
loads, or admitting one root and then reselecting another. Qualify real native
refusal/retirement and matched first/later sends; a successful reply alone does
not establish the broad latency or platform targets. See TASK-34406.2 and the
companion ADR-126/ADR-230 amendment.

The explicit writer root may be passively qualified from already loaded stock
source objects before entry and included in the initial admission observation.
That single execution scope still freshly admits every actual source before the
run body starts; it avoids re-admitting the same profile/config/database sources
in a nested scope. Qualification never imports or calls an optional source before
admission. Missing or custom source objects keep the admitted global fallback.


## TASK-35582 AC23-B: independently prepare the fixed agent worktree root

The fleet launch keeps its original AgentRuns repository operation live through
child admission or refused-launch cleanup. That operation owns exactly its DB
path; it cannot authorize private directory creation under the selected profile.
A real isolated-child regression exposed `operation_path_outside_scope` when
`_worktrees_base` called the native private-directory helper inside that DB span.

The Backup_Recovery owner provides one no-argument preparation function for the
existing `get_user_data_dir() / "agent_worktrees"` directory. It validates and
retains an enclosing core operation, temporarily suspends its discovery inside
that owner module, performs ordinary fresh native directory admission, then
restores and revalidates the original core operation in `finally`. The original
operation/lease remains counted throughout. Pause gates, current profile/path
validation, private ownership/mode/symlink checks and `_Operation.check` remain
unchanged. There is no caller-selected path, callback, source-root override or
permission grant, and no storage TLS mutation in AgentService/private_paths.
Git creation and routing keep their existing captured repository authority and
uncertain-cleanup custody. A refused root preparation becomes a body-free typed
worktree refusal under the still-live parent DB span, allowing existing durable
terminalization/refund without claiming that a child launched.

This follows the retained-core/independent-admission boundary already used by raw
source scopes. Reject widening DB path authority, dropping the parent launch
operation, caching an unreviewed root, or replacing native private preparation.
Qualification must cover real root preparation and selected-repository child
writes, unrelated-path refusal after restoration, native preparation failure,
pause before filesystem admission and during launch handoff, refused-child
cleanup/refunds and uncertain retained worktrees. See the AC23 repair follow-up
in the multi-model review implementation plan and its current QA packet.

Creation translates exactly native `RecoveryRequired` and `PrivatePathError` from
this fixed-root preparation into the same body-free `storage_unavailable` refusal.
The latter includes unsafe symlink/ownership/mode posture. Native helper callers
retain their original exception type; neither private paths nor exception bodies
are added to logging or public results. Other exception classes are not swallowed.

### TASK-35595 — Check creation intents during one native ancestry walk (2026-10-19)

Same-process initialization waits use the existing owner/pause notifications;
they do not poll native path checks while the owner is unchanged. Every admission
still validates its original source, path, provenance and native scope.

The native `pinned_directory` traversal may invoke an internal visitor on each
directory after its original owner/mode validation, including the anchor and final
directory. The visitor borrows the descriptor only during that call: it must not
close, retain or grant authority from it. Nofollow opens, current native metadata
and cleanup remain the traversal's responsibility; visitor errors propagate.
Creation-intent verification uses this visitor for the bootstrap root's parent,
checking the same intent filename at every existing ancestor. Missing descendants
end the walk only after the existing ancestors have been checked. No filesystem
decision or descriptor survives the traversal.

This replaces repeated root-to-parent traversals, whose native opens grow
quadratically with path depth. Reject skipping ancestor intent checks, caching a
settled verdict, or bypassing admission when a process already owns a live lease:
surviving creation intent and changed path/security evidence must still refuse.

### 2026-11-10 note (TASK-39148, owner-approved)

Personal Context's repository is captured with its profile key as a `personal_context` credential record, only in encrypted archives (`include` and `rollback` modes).
- A backup without credentials carries the database alone.
- The database's key reference (`profile_meta.key_account`, Personal Context schema v9) is a non-secret account name. `exclude` mode leaves it unchanged, unlike the citation column.

Restore still never overwrites a keyring entry (decision 8). The stored key reference keeps that rule workable:
- Every replace-restore installs key material into a fresh account and rewrites the staged reference.
- The material comes from the archive or, for a key-less archive, from the account the archive names on this device. If that reference is empty, it comes from the target path's legacy account.
- The material is used only after it authenticates the restored database.
- A restore that installs no key, including every isolated restore (which has no keyring), stamps the marker `recovery:setup_required:<reason>` instead. The reason records the restore case.
- No two databases, live or retained, therefore name one account.
- A restore deletes only an account it created itself.

This is the first non-server credential that restore writes back to the keyring. Link keys (the device wrapping key, staged integrity keys and dataset staging keys) are never captured, and a restored repository does not resume its link. Isolated restored profiles keep Personal Context locked.

Design: [Personal Context backup and key custody](../../Docs/superpowers/specs/2026-11-10-personal-context-backup-key-custody-design.md). Implementation: TASK-40133 to TASK-40136, TASK-40138 and TASK-40139.

### TASK-33620.15.47 — One-walk path resolution in admission (2026-11-05)

Every storage-admission operation resolves its participant path, and every
acquisition records the resolved config selector and source in its execution
selection; `_Operation.check` resolves the path again for each descendant use.
Those five resolutions per transaction entry, their values and every comparison
made with them are unchanged. Only the way a value is computed changes, in
`storage_admission._resolved` and its `profile_paths._verified_resolved_path` helper:

- An absolute, normalized path with no symbolic link in any component resolves
  to itself. On macOS 11+ (Darwin 20+), one `O_NOFOLLOW_ANY` open of the
  parent, which the kernel refuses if any component is a link, plus an lstat of
  the leaf proves that in three filesystem calls instead of one lstat per
  component (a warm ChaChaNotes transaction entry made 59 resolution calls of
  its 93 filesystem calls; 15 of 49 after).
- Only the parent directory is opened, never the leaf. The leaf is often a
  SQLite database, and closing any descriptor of it would drop every POSIX lock
  this process holds on that file.
- A link anywhere, any error, a relative or non-normalized path, an older kernel
  (which may ignore the flag) or another platform runs `Path.resolve()` itself.
  Linux and Windows therefore keep today's cost.

So a link swapped into a participant, selector or source chain is seen exactly
as before (`operation_path_outside_scope`, `execution_selection_changed`).
`Tests/Backup_Recovery/test_admission_path_resolution.py` pins the value against
`Path.resolve()` over a catalog of path shapes, with the walk on and off, and
pins those refusals. It also pins the never-open-the-leaf rule directly: while
this process holds `BEGIN EXCLUSIVE` on a database, no resolution of it lets
another process write. Mutation checks show each guard is load-bearing. No stamp,
evidence rule, refusal reason or lock order changes, nothing is cached, and the
resolution still runs on whatever thread enters the transaction. Moving it to a
worker was rejected: a hop costs more than the walk it would hide
(TASK-33620.15.5).

The storage-unit census (`Tests/Performance/test_console_keystroke_work_census.py`)
counts `os.open`, not `lstat`. Its macOS `os_opens` rows therefore rise while
total filesystem calls fall: trace GC pass goes from 54 to 110, and admissions
are unchanged. Re-pinning that macOS row is an owner decision recorded in
TASK-33620.15.47. The Linux rows cannot change, because Linux keeps the fallback.

### 2026-11-13 note (TASK-40304): Actor Pack activation admission

`ActorPackActivationService.activate` holds ordinary storage admission on both trees it publishes into (`visual_identities/actor_packs/<digest>/` and `actor_packs/<digest>/`) from before its first write through its commit or the cleanup of its own files. It follows the fixed-root precedent above (TASK-35582) and adds no source bridge: the two trees' rows commit through the existing ChaChaNotes core operation, and the published files are content-addressed, private and owned by this one call.
- A capture's or restore's local pause refuses a new activation (`actor_pack_import_storage_unavailable`) before it writes, and the pause's drain waits for an activation already inside.
- A failure before commit, including a store read the pause refuses, removes the attempt's own files before the lease closes, so a drain never completes over an uncommitted asset.
- After the persona commit nothing removes files: a refused intent cleanup (a pause beginning in that window) returns the committed actor with `cleanup_pending`, and startup `recover()` finishes the committed intent if the persona store is unchanged; a persona edit in between leaves it quarantined (`authority_mismatch`), and later activations then refuse `actor_pack_creation_blocked` (existing coordinator rule).
- Rejected: registering activation as a Persona Visual or Shared Visual Identity producer. Those bridges authenticate their own modules' callsites and candidate objects; activation has neither, and a third copy of that machinery buys no stronger guarantee for immutable files that one call creates and removes.

### 2026-11-21 note (TASK-40608, owner-approved): Windows checks storage once per window and keeps Console handles open

Status: **approved by the owner on 2026-11-20** as decisions O1 and O3 of the check-once redesign plan (`Docs/superpowers/plans/2026-11-20-task-40608-console-check-once-redesign.md`). Built on `dev`, not on the branch pull request #3575 then had; this work later replaced that branch, and the plan and the task file were brought over on 2026-11-28. Every change this note makes to a check is Windows only; POSIX keeps the per-call checks unchanged. (The listeners a beginning pause calls, further down, run on every platform.) Later notes say for each change whether it is Windows only. "D1" in these notes and in code comments is the first design item of that plan (check storage once per window and keep handles open; the owner's decisions O1 and O3 are about it); it is not the D1 of the PERF-07/PERF-08 amendment above.

**Why.** On Windows every checked `stat` or open is a native handle open per path component, and the admission rule re-derived the whole profile enrollment on every operation. The original Windows journey (README question, approved edit) spent 258 s and 362 s of application time on `dev` `e5626ea043`, almost all of it in these checks. The PERF-07/PERF-08 amendment above left Windows on the full derivation "until its `stat` cost and NTFS directory change-time behaviour are verified"; this note records that verification and the Windows rule that replaces it.

**What a held handle guarantees on Windows** (measured on Windows 10 build 19045, 2026-11-20). While a SQLite connection or a directory handle opened without `FILE_SHARE_DELETE` is open, Windows refuses to rename, replace or delete the file, its folder and every folder above it. The PERF-07/PERF-08 amendment rejected held handles because on POSIX `fstat` on a held descriptor cannot see a folder renamed away and replaced at the same path. On Windows that rename is refused while the handle is held, so the reason does not apply there.

**The rule.**

- **Pinned profile folders.** While the app runs it holds directory handles on the data, config and recovery-bootstrap folders (`Utils/windows_files.py`, `storage_admission.pin_profile_roots`). A checked walk to a path below a pin starts at the pin. A local pause releases the pins and resume takes them again.
- **Evidence reuse with an observation window.** The PERF-07/PERF-08 evidence reuse is on for Windows. A positive re-observation of confirmed evidence is kept for one second (`storage_admission._EVIDENCE_OBSERVATION_SECONDS`) instead of being repeated on every call, and one checked `stat` per path is shared by every evidence entry inside that second. The first two acquisitions of a path still run the full derivation (a new path in a folder whose own proof was already derived twice is admitted from that proof on its first acquisition, as on POSIX since PERF-07/08), and refusals still come only from the full derivation.
- **Control-record reads.** `bootstrap._registry` and `bootstrap._control_records` return a private copy of their previous result while the live hold's confirmed selector evidence is current (`storage_admission._control_snapshot`). That evidence stamps exactly the files and folders these readers open.
- **Other per-call re-checks use the same one-second window:** path resolution in admission for paths inside a pinned folder, the off-loop config posture check, the default data-root selection, and the folders above a pin in a verified parent walk. The pinned folder and everything below it are still checked on every walk. The parent-folder identity of a running operation uses the window only when the parent is itself a pinned folder, which cannot be replaced; any other parent is read on every check, so a replaced folder is refused at once. (This list first included the raw scope's maintenance-request probe. That reuse was withdrawn in two steps, on 2026-11-27 and 2026-11-28: a pause request is seen at once. The complete list of what is reused, as the code stands, is the table in the 2026-11-28 review note.)
- **Console handles stay open.** An owned call that opens a ChaChaNotes, AgentRuns or Workspace connection leaves it in its worker thread's cache (`Backup_Recovery/held_connections.py`, at most 96 handles; above that, and for every other store, the per-call close applies). `retire_held_connections` closes the idle ones when a local pause begins, at app quit, in `participants.close_settled_core_cache`, in the Console's `retire_agent_runs_db` and when the agent settings panel is left; a handle whose worker thread ended or whose store object is gone is closed the next time any handle is held. A store's own `close()` closes the calling thread's handle only, as before. A handle in use is left for the next call, so `pause.drain()` still waits for it.
- **No volume query below a verified parent (narrowed 2026-11-22).** A name opened relative to a parent handle is on the parent's volume, because the only way off it is a reparse point, which is refused; the NTFS and local-volume queries were therefore run once per chain, at the drive root or the pin. That removed the query from the leaf, and `Tests/Backup_Recovery/test_windows_metadata_prerequisites.py` pins that a failed query on the selected file retires its handle (4 cases passed on dev and failed here; found in the wider comparison). Measured single-threaded on Windows 10, the query costs about 7 us against about 2,500 us for one checked `stat`, and on that number every native open ran it again (the commit "fix(windows): restore three checks the wider comparison found broken"). **That measurement was wrong for the app, and the restore was narrowed the same day.** Inside a Console turn the query is two more calls that give up the interpreter lock, on every folder of every chain: the journey went from about 11 s per turn to 55-68 s (README) and 33-68 s (edit), with `_reuse_evidence` at 29-54 ms a call instead of 1.5-5 ms. Now the query runs on every chain root and on every name a caller asked about that is opened by name (`open_handle(walk=False)`, the default; a pinned folder opened or stat'ed through its own held handle, and a reused stat of a folder above a pin, run no query, because a held handle's volume cannot change), and is skipped only for a folder opened below a parent handle solely to open names below it (`walk=True`: the parent walk, and admission's folders that are not themselves selected). The four prerequisite cases pass, a pinned folder is now queried when it is pinned, and the journey measures 11.8-13.9 s (README) and 13.5-16.6 s (edit) on a machine at about 40% other load.

**The trade the owner accepted (O3).** A change made by another process to the owner or permissions of a folder above the profile, to the bytes of a control record, the registry or the config selector, or a replaced config file, is seen within one second instead of on the same call. (Until the 2026-11-28 review that bound was two seconds for a folder above a pin, because two one-second reuses stacked; see that note.) The same one-second delay applies to the other timed looks in the table of the 2026-11-28 review note (three rows of that table have no time limit: the hook-permission read is bound by a stamp, the entry read by one line of code, the walk shared by the files of one SQLite connect by one `with` block): a file or folder replaced below a pin on an admitted path, path resolution inside a pinned folder, the qualification file, the data directory's own path posture, the default data-root selection and the volume's writable state. Not delayed:

- A change this process makes to admission state (a control record, the registry, an enrollment, a config binding) advances the admission epoch and is seen at once. Its other writes to stamped inputs (creating an admitted file, hardening a folder) are seen when the window ends.
- A local pause discards every window, releases the pins and closes the idle held handles before backup or restore work starts, and no look is kept while the pause lasts. (Before the 2026-11-28 review the config posture, data-directory and default-root looks and the qualification file's survived a pause. Until its second pass a look of the qualification file made during a pause still stood for a second, and a look whose window had been read just before the pause began could be kept; see that note. Since its third pass each kept look of `profile_paths` and of the qualification file carries the generation it was read under and is used only while that is current, so one stored late is never used.)
- Approvals, the kill switch, workspace binding access, sensitive-path protection and the before/after file proofs of an edit are policy checks on user paths. They run where they ran before.
- A step's commit still lands before its UI or tool callback.

**Close proofs that had to change.** `Workspaces/project_index/runtime.py::project_index_registry_connections` proved that each operation's Workspace registry handle was closed. A handle held on purpose failed that proof whenever the worker had no cached handle, which refused every later index operation and failed shutdown. It now accepts a held handle (`held_connections.is_held_connection`); with handles not held the proof is unchanged.

**Verified on Windows** (branch `claude/task-40608-check-once`, 2026-11-21):

- `Tests/Backup_Recovery/test_windows_admission_evidence_window.py`: with the window at 0, reuse and the full derivation give the same verdict after each of nine mutations and one no-change control (bound and unbound), which is the NTFS change-time verification the earlier amendment asked for; a warm acquisition neither derives nor observes; a change from outside is refused once the window ends; an epoch change and a local pause end the window at once.
- `Tests/DB/test_held_operation_connections.py`: an owned call keeps and reuses its handle; a handle in use, in a transaction or under a running owned call is not retired; a local pause closes the idle handles and then drains; a handle whose worker thread ended is closed; POSIX and the other stores keep the per-call close.
- `Tests/Utils/test_windows_folder_pins.py` for the pins.
- Tests that are about the full derivation or the per-call close now select it explicitly (`_EVIDENCE_REUSE` off, or handles not held): `test_storage_initialization_wait.py`, `test_raw_source_coordinator_io.py`, `test_finite_db_retirement.py`, `test_console_backup_worker_retirement.py`, `Tests/DB/test_operation_owned_connection_retirement.py` and one test in `Tests/Workspaces/test_project_index_service.py`. Two of them passed before only because evidence had not settled yet when they ran.
- The original journey passes, three runs in a row on the final tree: README 14.4 s, 15.2 s, 12.5 s; edit 15.6 s, 20.4 s, 14.4 s, with other programs using about 44% of the machine's CPU (from 258 s and 362 s on `dev` `e5626ea043`). The two earlier sets of three, on a quieter machine, ranged from 10.6 s to 14.1 s for README and from 10.8 s to 19.8 s for the edit.

**Not covered here.** TASK-40608 AC#5 (under five seconds) is still open. Decisions O2 and O4 concern the external runtime and the elected profile writer, which existed only on the branch pull request #3575 had before this work replaced it; `dev` has neither, so there is nothing to remove.

**Later the same day (2026-11-21).**

- The config posture window covers the UI loop too. `config._posture_unchanged` kept one check per batch of loop callbacks; the 0.2 s Console tick and every transcript refresh therefore walked the config path again (1.3 s of UI-thread time across two turns). On Windows a positive check now covers every thread for one second (`profile_paths.posture_holds`); other platforms keep the per-batch check. `Tests/test_config_warm_settings_no_handshake_perf06.py` selects the per-hit rule for its own cases and has one case for the window.
- `storage_admission._pause_listeners` is called, off the coordinator lock, when a local pause begins. It has two users: one ends the idle workspace tool worker (ADR-101, 2026-11-21 note), the other drops the trace credential filter's remembered results (2026-11-28 review note). A listener must not take storage; a failure in one is ignored and the pause proceeds.

**2026-11-22: held handles are the app's rule, not the suite's default.**

- 324 further test files were compared with clean dev. 68 tests failed on Windows with handles held and passed on dev; all but a few pin that a finite operation closes the handle it opened and releases its storage lease (`registered_connection_count()`, `worker_leases`, the `_retired` probes). That is still the contract on POSIX and, on Windows, for every other store, a paused profile and the cap. More files outside the 324 use the same helpers.
- `held_connections._holding()` now decides: on by default on Windows, off under pytest (`PYTEST_CURRENT_TEST`, as the screen pre-importer does), and `TLDW_HOLD_DB_CONNECTIONS` overrides in either direction (`0` is also an operator's off switch). `Tests/DB/test_held_operation_connections.py` and the project-chat UAT journey set it to `1`. The suite therefore checks on Windows what it checks on dev; the held path is covered by its own tests and the journey, not by the broad suite. The owner chose this on 2026-11-22 over adapting each affected test ("Go with your recommendations on all three").
- `Tests/Backup_Recovery/test_task37_original_hook_pin.py` lost its `windows-default` case: it pinned that Windows never serves evidence, which was the platform refusal this note removed. `test_pause_cancels_independent_nested_admission_and_keeps_outer_live` selects the full derivation, because its barrier is inside the authority read.

- **The OpenAI reconnect gates read with no window.** `Tests/Backup_Recovery/test_activation_openai_reconnect.py` deletes or rewrites the activation pairing record and requires the review, its approval and the next request to refuse. Inside the one-second window the paired witnesses were served from evidence, and the damaged history was accepted (4 cases failed in the first comparison, 2 more once the review itself read fresh). `storage_admission.fresh_observation()` turns the window off for the calling thread; `LLM_Calls.recovery_review._history` reads inside it, so those three gates observe every input, as POSIX does. Cost: about two witness reads per provider request (journey README 7.6 -> 8.3-8.8 s, approved edit 8.4 -> 9.0-9.6 s).
- **Correction, 2026-11-23: the next item of an admitted stream uses the window.** The cost line above was wrong. `_OpenAIStream.__next__` ran the same check before taking every item of a response stream, so the gate read fresh twice per request and once more per item: 1.3 of its 2.2 CPU seconds in a sampled two-turn journey, and a real streamed answer has hundreds of items. The review, its approval and the admission of each request (`_Operation.__init__`, `check_request`, and `_using` at every call entry) still read with no window. Taking the next item of a stream whose request was admitted that way sends nothing; it now passes `fresh=False` and uses the window like the other gates, so a pairing record changed by another process stops a running stream up to a second late. Measured on Windows 10 with 23-38% of the CPU in use: the journey's response-handling phase went from 1.3-1.6 s to 0.3-0.9 s per turn (2 runs before, 5 after); whole-turn times overlap (README 9.1-10.4 s before, 9.1-12.4 s after; edit 10.3-12.5 s before, 8.9-11.2 s after, plus one 22.9 s run during a load spike), so the gain shows in the phase and the profile, not yet in the total. The nine reconnect and streaming test files give the same results as clean `dev` (357 passed, the same 3 failures on both). Not measured: a real provider stream.
- **Decided by the owner on 2026-11-22: the other gates keep the window.** Every other caller of the paired witnesses still uses the window (the MCP, rollback, recovery-service and recovered-media gates, and the Notes, Personal Context, Plugins, Skills, Sync, RAG activation and RAG model-recovery gates; the question put to the owner named only "MCP, agents, rollback"), so a pairing record changed by another process is seen up to a second late there. No existing test in the files compared so far fails because of it. Reading fresh on every gate cost the same journey 4-6 s per turn (README 7.7 -> 11.5 s, edit 8.1 -> 14.6 s). The owner was given both options with that cost and chose the window ("Go with your recommendations on all three"). **Changed on 2026-11-28 by the review:** only the gates the question named keep the window (MCP and rollback), with the next item of an admitted stream; the other nine families read with no window again, at no cost to the two journeys, which run none of them. See that note.

- **The RAG query gate reads with no window (later on 2026-11-22).** `Tests/Backup_Recovery/test_projection_generation.py::test_dependency_damage_and_unknown_control_still_refuse` writes an unknown or a broken control record into the bootstrap root and requires the next search to refuse; inside the window the paired witnesses were served from evidence and the search ran (2 cases passed on dev and failed here). `RAG_Search.generation.query_scope` now enters its scope inside `fresh_observation()`. This gate is outside the owner's "keep the window" answer because an existing test requires it; its cost per search is not measured yet.
- **Two callers never rest a refusal on the kept default-root selection.** `profile_paths.selected_default_base_data_dir` keeps its answer for a second on Windows. When the conventional root was moved away and the fallback created, the kept and the fresh selection disagreed and `config_participants.selection` refused (`config_directory_selection_changed`; `Tests/Backup_Recovery/test_prompt_history_path_memo.py`, 1 case). `selection` now drops the kept answer and decides once more before it refuses (since 2026-11-28 only before the refusal that compares the directory, the one a kept selection can cause). `config_participants.verified_user_data_directory` reads the selection with no window at both of its edges (2026-11-28): its second read used to repeat the kept first one.

**2026-11-26: what a turn still paid for, counted, and what changed.** All of it is Windows only unless it says otherwise; the one-second windows and the owner decisions above are unchanged. Sizes come from exact call counts times a timing of the call alone, or from the thread's own cycle counter; a sampled profile hid every item below (see the lessons of this date).

- **The folders above a pin stay open.** Every checked stat of a path beside or above a pinned profile folder re-opened the whole chain from the drive root: 10,600 of 22,900 native opens in one README turn, for 98 distinct paths. `Utils/windows_files.py` now keeps the folders above each held pin open (`_ancestors`, `_keep_ancestors`: walked once after the pin is held, kept only if the walk ends at the pin, closed with the pins; the drive root is never handed out through a kept handle). `Backup_Recovery/native_files.py::pinned_directory` (through `_open_at_pin`) and `Utils/private_paths.py::verify_trusted_directory` start at the pin, or at the folder holding it, for one second after their own full walk: the same rule as `_walk_verified_parent` above. Native opens per journey 37,216 -> 14,528.
- **An ordinary security read asks the kernel.** `_Native.security` used `GetSecurityInfo` for every read: 59 us a call, because the access-control library also examines the parent folder to mark inherited entries and adds the group. `GetKernelObjectSecurity` into the call's own 4,096-byte buffer costs 3.5 us, and a turn makes about 4,400 reads. The ordinary read (`with_descriptor=False`) now asks the kernel; a descriptor over 4,096 bytes, one that is not self-relative, or any refusal falls through to the unchanged `GetSecurityInfo` route, which raises the original error. The admission read (`with_descriptor=True`, `stat_many_for_admission`) is unchanged and still returns the library's bytes. The two reads differ only in the inherited mark on each entry (flag 0x10) and the group; `_acl_mode` reads the entry kind, mask, SID and the inherit-only flag (8) and ignores order, so owner and mode are identical. `Tests/Utils/test_windows_security_decode.py` runs every property over both routes and compares them on 13 real objects, one of them a folder whose children inherit a public entry.
- **Accepted path components are remembered.** `_component` scanned every component of every path character by character: 7,656 path splits and 108,960 component checks in one approved-edit turn at about 2.4 us each, about a quarter of a second. An accepted name (exact `str` only) is now kept in a bounded set and costs one lookup; a refused name is never kept, nor one longer than 255 characters; the set is emptied at 4,096 names. The answer depends on the characters alone. `Tests/Utils/test_windows_component_memo.py` compares it with the full check on generated names.
- **Smaller ones.** One file-information read per walked stat (`open_handle(_info=)`); the provider-call entry does not read the reconnect history a second time right after its operation read it fresh (`recovery_review._using(just_read=True)`; request admission still reads with no window; Windows only since 2026-11-28, `_SKIP_REPEATED_ENTRY_READ`: before that review it had been skipped on every platform without this note saying so); one deny set per write in `Tools/local_tool_impls.py::resolve_workspace_path` (every platform, and in the remote worker bundle: the set was built twice within one call from the same context, microseconds apart, and is now built once).
- **The one-shot tool worker (every platform).** Each local file tool runs in a fresh worker process. A served request loaded 106 modules there, because `Utils/path_validation.py::validate_path` fetched the logger at its first line and recorded a metric. The validators now fetch the logger where they write a refusal and record a metric only in a process that has already loaded the metrics module. Their nine log statements are word for word the same (diagnostic inventory refreshed after reading each). A file read in a lone worker went from 93-125 ms to 8-14 ms. `Tools/remote_worker_bundle.py` is regenerated from the same sources.
- **Owner inventory.** `backlog/docs/backup-recovery-owner-inventory.md` has a row for `native_files._open_at_pin` (a read-only open of the held pin, same boundary and cohort as `pinned_directory`).

**Measured** (the original journey, application seconds without the test's reading time, Windows 10 with 17-20% of the CPU in use including the run): three back-to-back runs on the tree of this note gave README 3.64, 3.54, 3.49 s and approved edit 4.57, 4.40, 4.92 s. The same morning's tree, before the items of this note, the Console resume request of ADR-198's 2026-11-26 amendment and the skipped tick work listed in the 2026-11-28 review note, gave 5.59-5.61 s and 5.40-5.80 s. The owner approved two journey conditions that day: the first Send comes after the app's own background warm-up, and the app's idle heap maintenance finishes before each Send. The edit turn's slowest run is close to the limit; no run on an idle machine or under heavier load is claimed.

**Not verified when this note was written.** The comparison of this tree with clean `dev` had covered 155 of 274 focus files on the tree before the last two items and 44 of 280 after; the rest was still to run. Not measured on Linux or macOS.

**2026-11-27: the branch on `dev` `c0a999302f`, and two findings from running what had not been run.**

- **Rebase.** The work is 16 commits on `dev` `c0a999302f` plus the two below. Three things had to change for the new base: the Console resume helper moved out of `chat_screen.py` (at its size budget); 21 entries left the project-chat warm-up block so the warm-up's closing re-freeze books about 44,300 objects (44,271, 44,322 and 44,305 in three measurements), under the 50,000 floor `dev` now enforces (ADR-198, ADR-097 row 2026-11-27); and the message-handler fast path is installed when the app object is created, because `import tldw_chatbook.app` reads 687 of 688 allowed modules on `dev` and a module-level import made it 688 (Perf Guard on Linux and a local Windows run).
- **The config posture window and the compact-setup gates.** `Tests/Performance/test_compact_setup_ownership.py` and `test_compact_model_original_checked_read.py` edit the config file and hold the read that notices the edit. With one positive posture check covering a second (O3), that read came up to a second late or not at all, the gate was never entered, and 11 tests failed on Windows that pass on clean `dev`. Shown by turning the window off: 17 of 17 pass. Their shared gate (`_compact_original_config_gate.py::install`) now selects the check on every read, as other tests of the per-read path already do. These two files are in CI's Perf Guard job and had been in none of this task's comparisons; the whole job's file list has now been run on both trees (16 files: nothing else passes on `dev` and fails here).
- **The file tool's read.** See ADR-101, 2026-11-27 note: `fs_read` refused nearly every real file on Windows, and the journey that measured this task read specially prepared files. Fixed; the journey now uses ordinary files.

**Measured on this tree** (the original journey with ordinary fixture files, application seconds without the test's reading time, Windows 10, three back-to-back runs each):

- with 10-22% of the CPU in use including the run: README 4.17 / 3.37 / 3.32 s, approved edit 4.90 / 4.24 / 4.20 s;
- with 30-57% in use (other programs busy): README 4.29 / 8.14 / 4.79 s, approved edit 7.82 / 6.42 / 5.60 s.

So the five-second target held on a quiet machine in these runs and not on a busy one. (The 2026-11-28 note qualifies this: on this machine Windows ran the app on its efficiency cores, and quiet runs without the request that stops it measured 5.6-6.0 s for the edit turn.) The tracked journey `Tests/QA/test_project_chat_uat.py` passes on Windows for the first time in this work: 4 of 4 variants in 238 s (before the read fix 4 of 4 failed in 259 s; clean `dev` `c0a999302f` gave no result in 25 minutes).

**2026-11-27, later: from Send to the agent run, counted, and two more checks under the window (a third was withdrawn the same day).**

Between the Send press and the creation of the agent run a turn spends 1.0 s (approved edit) to 1.3 s (README), and the process is busy the whole time: 1.05 and 1.27 CPU-seconds. Measured on Windows with the thread cycle counter around every event-loop callback, half of it is the UI thread (0.52 and 0.63 s) and half is every other thread (0.52 and 0.64 s).

- *UI thread.* Screen updates 0.20-0.26 s (23 to 28 passes: the Send and Stop buttons, the status line and the reason strip each change several times while the turn is received, accepted and handed to the agent, and the user's message and the reply's frame are mounted); the Send path's own coroutine 0.13 s, of which the reconnect history is read twice with no window (36-48 ms, `recovery_review._history`, once when the operation is made and once when a nested wrapped call checks it); the 0.2 s tick 0.06 s.
- *Other threads.* A chain of separately admitted reads, each waiting for the one before: the hook-permission read twice (once when the turn is received and once as the final admission before dispatch, both by ADR-230; 66-90 ms each alone), the MCP permission reads, the character context, the project-index scopes (96 ms; 270 ms and more on a session's first turn) and the first request plan. Together about 200 storage admissions and 1,300 to 1,850 native opens.

Two checks were repeated far more often than the observation window (O3) intends, and now use it; nothing changes on other platforms or inside `fresh_observation()`. A third change, to the pause probe, was pushed with them and withdrawn the same day:

- **The qualification evidence file.** Every folder check of an admission and every pause probe looked at `native_qualification.json`, a file inside the package, with a checked stat that opens every folder down to it: 88 looks in an approved-edit turn and 174 in a README turn, about a sixth of all native opens. One confirming look now stands for the window (`qualification._load_evidence`); the window starts when that look began, a failed look confirms nothing, and a parsed document is still never reused once the file's stamp moves.
- **The data directory's path posture.** `config.get_user_data_dir()` reuses its resolution only while every path component has the stamped posture, and looked on every call: 32 native opens a call, 23 calls in an edit turn and 58 in a README turn, about a fifth of all native opens. One confirming look now stands for the window (`profile_paths.data_dir_holds`). It is matched by the identity of the resolution it confirmed, so a changed setting, environment or config generation is still resolved at once; a refusal ends an earlier confirmation.
- **The pause probe: tried per hold, withdrawn.** D1 lets a raw operation reuse a quiet "is maintenance waiting?" answer for a second, but keeps it in one slot for the last holds asked about, so it is reused only when the very same holds are asked about again with nothing in between: 49 probes in an edit turn and 80 in a README turn, each opening the control folder, its registry lock and every gate. The commit "perf(storage): three more repeated checks use the observation window (Windows)" kept the answer per hold instead (49 -> 12 probes) and sent the config lock wait through the same window. That made the window real, and it broke a property `dev` has: a config read made within a second of a quiet answer no longer saw a backup's request before the maintenance monitor did, so the scheduler dispatched due work under a pending native intent. `Tests/Backup_Recovery/test_scheduler_native_pause_intent.py` passes on clean `dev`, passed here before only because other operations kept replacing the one slot, and failed two runs of two with the per-hold answer. It was not caught before the push because the comparison with clean `dev` was still running (171 of 229 files) and that file was among the rest. The one slot and the direct lock-wait probe are restored, with tests of the rule as it is (`Tests/Backup_Recovery/test_pause_probe_window.py`, including the interleaved case) and three mutations run against them. (The slot and that file were removed on 2026-11-28: the review showed the slot itself still missed a request. It also showed this paragraph's premise to be wrong for the app: with one hold per bootstrap root, two config reads in a row do ask "the very same holds", and the slot had answered 26 to 31 of a turn's 47 to 58 questions. The 49 and 80 above are the probes that were still made. With the slot gone, the weak-reference fix that had stayed here is gone with it, and the question this paragraph left to the owner is settled the strict way: a pause request is seen by the next raw operation. See that note.)

**Counted** (one approved-edit turn, quiet machine): with all three changes native opens went 3,619 -> 1,936, pause probes 49 -> 12, looks at the evidence file 88 -> 6 and looks at the data directory 23 -> 5, and between Send and the agent run the other threads' CPU went from 0.52 s to 0.40 s (one ledger run each). Without the withdrawn pause change the two remaining ones account for about 1,200 of those opens (82 looks of 7 opens and 18 looks of 32); the tree as it now stands has not been counted on a quiet machine. The UI thread's share is unchanged.

**What this note does not change, and why it is written down.** The two hook-permission reads per Send are ADR-230's design (the attempt's first read, and a final pre-dispatch admission that is always fresh). The second read of the reconnect history is a per-entry gate of the security fix of 2026-11-22. Each could be shared exactly within one Send, and each is the owner's call. The screen updates are not a matter of frame rate: with Textual's cap lowered from 60 to 20 updates a second (`TEXTUAL_FPS`, two interleaved pairs on a busy machine) the turns were no shorter. What remains on the other threads is one or two dozen checked reads of 5 to 20 ms each, most of that in the Python layers that verify a parent folder before every open.

**2026-11-27, evening: SQLite connects counted; one folder walk per connect; pool work stays on warm threads.**

The owner chose SQLite connections as the next thing to look at. Counted with the local journey, every connect logged with its thread, its caller and the store object it belongs to (nine runs, busy machine, so these are counts and not times):

- **How many.** A Console turn opened 23 to 31 connections before its reply in the README turn and 19 to 20 in the approved-edit turn.
- **Where from.** 14 to 21 were a pool thread's first use of a store object: the loop's default pool has min(32, cores + 4) threads (24 on the 20-processor machine used here, which earlier working notes of this task, outside this record, had called a 12-processor one), `queue.SimpleQueue` hands sequential work to a different idle thread each time, and a connection belongs to the thread that opened it. 4 or 5 were on threads that live for one turn: the model-call loop's thread, that loop's own pool thread (also named `asyncio_0`, which misled the first reading of the log) and one thread per tool call. 1 or 2 reopened what one call had closed: the project index makes a new store object per call, and the dictionary job and a guarded worker close what they opened. There are also two `WorkspaceDB` objects for the one workspace file (the registry service's and `workspace_file_roots`' default registry), each with its own per-thread connection.
- **What one costs.** 16 to 22 ms alone on one thread (40 opens of each Console store, nothing else running in the process), almost all of it before SQLite is called: `connect_private_sqlite` walked to the database's folder five times, once in `verify_trusted_directory` and once for each of the four files it prepares (the database and the `-wal`, `-shm` and `-journal` names), about 61 native opens and 250 native calls. 124 of the README turn's 156 checked parent walks were these, and 21 to 30% of all native opens of a turn were made inside connects.

Three changes:

- **One walk for the four files of a connect** (`Utils/private_paths.py::_one_artifact_parent`, `_artifact_parent`, `_release_artifact_parent`; used by the in-process preparation in `DB/private_sqlite.py::_connect_registered_sqlite`, which only Windows runs). The first file walks as before and the other three take its descriptor of the folder. Every file is still opened and checked through that descriptor, with the same checks as before, and a refused file still refuses the connect. What is no longer repeated is the check of the folder chain itself, three more times within the few milliseconds of one connect; `verify_trusted_directory` still makes its own walk first. A file in another folder, a stricter question than the shared walk answered (creating a file where the walk was made for an existing one) and a voice, visual or raw-source operation keep their own walk. POSIX prepares its files in the helper process and is unchanged. Alone on one thread a connect went from 20-22 ms to 10-11 ms (median of 40 for each store; native opens per connect 61 -> 40).
- **A full folder verification also stamps for the files' walk** (`verify_trusted_directory`, one line). The 2026-11-26 rule lets a walk below a pinned profile folder start at the pin for a second after a full walk has checked the folders above it, and the folder verification and the files' walk kept separate stamps. A connect makes the verification and then the files' walk, so once the second had passed it went from the drive root twice (28 folders opened per connect in the approved-edit turn, median; 14 after). The verification checks more on each folder than the files' walk does, so its full walk now stamps for both. A files' walk still never stands for a verification, and a verification that began beside the pin stamps nothing. The files' walk below a pin had no test of its own until now; `Tests/Utils/test_windows_folder_pins.py` has eight, with five mutations run against them.
- **The pool's most recently idle thread takes the next job** (`Utils/text_selection_crash_guard.py::_MostRecentIdleFirst`, installed by `FreshContextExecutor`). Items are still served in the order they were put and a burst still spreads over as many threads as it needs; only the choice among idle threads changes, so sequential work stays on threads that already hold their connections. No shared lock guards the queue's state (each sleeping thread waits on a lock of its own), because `ThreadPoolExecutor` puts its wake-up from a weak-reference callback that may run inside another `put` or `get` on the same thread. It replaces CPython's private `ThreadPoolExecutor._work_queue`; when that is not a `queue.SimpleQueue` the stock queue stays and `Tests/App/test_thread_pool_reuses_warm_threads.py` fails.

With all three, connections before the reply: README 23 to 31 -> 13, approved edit 19 to 20 -> 12 to 16; native opens of the turn: README 3,734 -> 2,751, approved edit 4,772 -> 3,141 (the run before all three and the run after; a second run after two of them gave 13 and 12 connections). Not timed: the machine was at 50-99% CPU from other programs the whole evening.

**Left for the owner, with what each is worth.** None of these is changed here.

- *A connect to a database this process already has open.* A handle is kept open (2026-11-21) because, as the docstring of `held_connections.py` then put it, nothing a reopen would check can change while it is open. The same argument covers a second handle to that file from another thread, which today still walks and checks: about 8 of the 10 ms that are left of each connect.
- *`verify_trusted_directory`'s walk could serve the four files as well* (five walks became two here, and the second now starts at the pin; this would make it one). It checks more on each folder than the files' own walk, so the reuse is sound, but it changes that function's contract: about 2.5 ms a connect.
- *Threads that live for one turn.* The model-call loop, its thread and its HTTP client are built for every turn by design (`_ModelCallLifeline`, "one loop per run"), and each tool call gets a new thread so that a timed-out call can be abandoned. That is 4 or 5 connects a turn, and with a real provider a new TLS connection every turn, which the journey's local stand-in does not show.
- *Two `WorkspaceDB` objects for one file, and a new project-index object per call.*

**2026-11-27, night: a connect to a database that is already open keeps every check.**

The evening note left one question for the owner: may a connect to a database this process already has open skip the folder and file checks? The owner's answer the same night was yes, **only if doing so does not compromise the security**. It would, so it is not done.

- **The file preparation also repairs.** SQLite creates its write-ahead-log and shared-memory files itself, with the permissions their folder hands down, and each connect's preparation of the `-wal`, `-shm` and `-journal` names sets what it finds private. Probed on Windows with a database in a folder other users may read but not write (mode 0o744, which `verify_trusted_directory` accepts): after the first connect and a write the database is 0o600 and its `-wal` and `-shm` files are 0o644; after the second connect both are 0o600. A database that stays open would never get that second pass, and the log holds recent pages of the database.
- **Permissions can drift under an open handle.** An open handle stops the database file and its folders from being renamed, replaced or deleted. It does not stop their permissions or owner from being changed, another hard link from being made, or a file from being created beside the database once the folder allows it. A connect notices those today. With the skip nothing would, until the database had been closed and opened again.

So what an open handle makes certain is narrower than the sentence then in `held_connections.py`'s docstring ("nothing a reopen would check can change"; the 2026-11-21 note itself never said it): only that the name still leads to the same file. That note's own use of it stands, because a kept handle goes on reading the file it was checked for. It is not a reason to open further handles unchecked.

What keeping the checks costs: after the evening's changes a turn makes 12 to 16 connects of about 5 to 10 ms each.

Seen while probing and not changed here: in a folder others may read, the write-ahead log is readable by them from the moment SQLite creates it until the next connect to that database, and a rollback journal, which exists only during a write, for its whole life. The same probe on clean `dev` `585d8ab46a` gives the same modes. Keeping connections open (2026-11-21) and keeping pool work on fewer threads (this evening) make connects rarer, so the next connect comes later than on `dev`; the model-call thread still connects to the conversation database every turn and every tool call to the workspace database. Making those files private when they are created, rather than at the next connect, would close that gap and is the owner's to ask for.

**2026-11-27, late night: what a file tool call does before its own code starts. Counted; nothing changed.**

On the three quiet runs of midday, 0.12 to 0.21 s of every file tool call passed between the call being marked started and the workspace tool executor being entered: 0.32 s of the README turn's 0.64 s of file tools and 0.57 s of the edit turn's 1.03 s. That stretch was recorded with the exact start and end of every function on the path and each thread's processor cycles (`QueryThreadCycleTime`), three times, on a busy machine. The counts below are exact and were the same in every call. The times are from recorded runs on a busy machine and are not timings.

**The order of work.** The agent's thread writes two rows to the run database (the "execution started" row and the "tool call" row, one transaction each) and calls the Console's two observers, validates the call, and starts a new thread for it. That thread then:

1. admits the agent's storage sources again, as every worker thread must: 8 execution scopes, 16 activation checks;
2. checks the workspace root's authority;
3. reads the kill switch from the MCP permission store: 12 storage admissions, 19 witness checks, 82 requests for a resolved path;
4. reads the tool's permission state from the same store, directly after: 12 storage admissions, 16 witness checks, 70 requests for a resolved path;
5. checks the root's authority again;
6. for `fs_read`, reads and hashes the target itself for the stale-write ledger (2 admissions, 36 requests for a resolved path, one resolution of the protected-path set); for `fs_edit`, the stale check does the same.

Before the tool's own code, then, the call's thread makes 32 to 34 storage admissions, 35 witness checks and 184 to 221 requests for a resolved path. 24 of the admissions, all 35 witness checks and 152 of the requests belong to the two reads of one file in steps 3 and 4. Inside the one-second observation window a storage admission is served from recorded evidence and a path in a pinned folder from `_resolutions`; after a pause longer than that (a person reading an approval card) the first of each looks at the disk again.

**Most of the stretch is waiting.** In the recorded runs the call's thread was on a processor for 30 to 51% of the stretch. Single calls show it: one `acquire_storage` took 52 ms and used 1.4 ms of processor; one root-authority check took 74 ms and used 0.4 ms. Each native file call gives up the interpreter lock, and the thread then waits for whoever holds it: the screen's thread, which repaints at exactly that moment because the approval card has just closed, or a collector pass. So the same step's time varies widely between runs: the agent thread's work between the first row and the start of the tool's thread took 127 ms in one run and 8 ms in the next.

**Collector passes, measured again with the app's idle heap maintenance on** (one run each, busy machine, a watcher that records nothing else): with CPython's thresholds (700, 10, 10) a turn had 336 to 339 passes taking 0.46 to 0.67 s, 6 to 7% of the turn: about 307 young passes (0.11 to 0.14 s), 27 to 29 of the middle generation (0.13 to 0.26 s) and 2 or 3 full passes of 60 to 205 ms each (0.22 to 0.27 s). With (10000, 10, 10), set through the journey's own local switch, a turn had 17 or 18 passes and no full pass: 0.19 s of a 6.7 s README turn (3%), but 0.66 s of an edit turn that took 13.4 s on a machine that had become much busier (5%), where 17 young passes alone took 0.51 s. So the one pair says the passes become few and long, and does not say the turn gets shorter. Thresholds belong to ADR-198 (Decision 3: a change amends that ADR with measurements), and a quiet pair is still owed.

**Not changed, and why.** Every step above is a protection, and none may be skipped (the owner's condition of the same night). What could change without removing one is the owner's to decide:

- steps 3 and 4 read one store twice, back to back, and each read admits the MCP family's sources again (the config file and the local, permission, target and context stores); one admitted scope around both would let the second read use the first's leases, which is what a nested execution already does;
- the two reads ask for a resolved path 6 to 7 times per storage admission (`storage_admission._resolved`; `_execution_selection_for` asks twice on every admission);
- whether the native layer's short metadata calls should keep the interpreter lock instead of giving it up about ten times per checked stat. A local switch for that experiment exists in the journey's recorder; it has not been measured on a quiet machine, and a call that blocks on a slow disk would then hold the screen too.

**2026-11-28: Windows ran every step of a turn on efficiency cores; the app now asks not to be power-throttled.**

**What was found.** The test machine has an Intel i5-14500: six performance cores with two threads each (logical processors 0 to 11) and eight efficiency cores (12 to 19), under Windows 10 Home 22H2 (build 19045), on the High performance plan with Windows' default settings for mixed cores (heterogeneous policy 4, thread scheduling "Automatic", short-running threads "Automatic"). On a quiet machine (1 to 10% load):

- The journey's two turns took 4.68 / 4.87 / 4.81 s (README) and 5.99 / 5.65 / 5.62 s (approved edit) in three back-to-back runs. The edit turn is over the 5 s limit.
- The three SQLite-connect commits of 2026-11-27 changed nothing measurable: 4.53 to 4.51 s and 5.72 to 5.69 s, means of three interleaved pairs.
- Restricted to the performance cores by an affinity mask the same runs took 2.20 / 2.05 / 2.06 s and 2.59 / 2.35 / 2.46 s; restricted to the efficiency cores, 4.68 and 5.20 s. So left alone the turn ran at efficiency-core speed.
- Asked directly: the journey recorded the logical processor at each of its 250 marks of the two turns, and all 250 were on processors 12 to 19.
- Two plain compute threads passing the interpreter lock back and forth, started from the same shell, ran on performance cores for over 99% of their slices. So Windows does not slow down everything started from that shell; what makes this app's process eligible was not determined.

**Which request helps**, each made by the process that runs the app, one or two runs each, same quiet machine:

| Request | README | Edit | Marks on performance cores |
|---|---|---|---|
| none | 4.44 / 4.34 s | 5.79 / 4.91 s | 0 of 250 |
| Above Normal priority | 4.49 s | 5.28 s | 0 of 250 |
| power throttling switched off for the process | 2.21 s | 2.61 s | 228 of 250 |
| prefer the performance cores' CPU sets | 2.13 / 2.11 s | 2.58 / 2.60 s | 249 of 250 |

**Decision.** The app makes the third request when it loads: `SetProcessInformation(ProcessPowerThrottling)` with the execution-speed control bit set and its state bit clear, the documented way for a program to say that a person is waiting for its work (`Utils/text_selection_crash_guard.py::opt_out_of_windows_power_throttling`, called first in `ThreadWorkerContextGuard.on_load`, beside the Windows timer-sleep install that already lives there for the same reason: no `app.py` line, no new boot-path module). It was chosen over CPU sets because it names no cores: Windows still schedules, on any processor, and a machine with one kind of core is asked nothing it could get wrong. It changes no priority and pins nothing. A refusal, an older Windows without the call and every other platform leave the process as it was; the call never raises. Like the idle heap re-freeze and the screen pre-import it is on by default and off under pytest (`PYTEST_CURRENT_TEST`), and `TLDW_POWER_THROTTLING_OPT_OUT` (`1` or `0`) decides either way when set.

**Measured with the product code** (the journey turns the request on with its own switch, as it does the app's other two start-up policies; `TLDW_TEST_THROTTLED=1` leaves it off), three interleaved pairs, 5 to 6% load:

| | README | Approved edit |
|---|---|---|
| request off | 4.41 / 4.49 / 4.67 s | 5.39 / 5.56 / 5.39 s |
| product | 2.29 / 2.21 / 2.32 s | 2.73 / 2.59 / 2.55 s |

Per action, means of the three (request off to product): Send to run created 1.56 to 0.79 s and 1.31 to 0.65 s; preparing requests 0.65 to 0.31 s and 1.06 to 0.38 s; approval asked to shown 0.59 to 0.21 s and 0.57 to 0.25 s; click to tool started 0.29 to 0.07 s and 0.48 to 0.16 s; file tools 0.65 to 0.43 s and 1.09 to 0.56 s. In the product runs 243 of 250 marks were on performance cores.

**What this does not cover.**

- The work before the app's `Load` event (importing the package and building the app object) still runs as Windows schedules it.
- A tool worker is a child process and does not inherit the request. Whether making it there too shortens the file-tool rows (0.43 and 0.56 s) has not been measured.
- Whether a terminal that has the keyboard already keeps the app out of throttling is not known: the journey's process has no window. Running the journey from a terminal in front, with `TLDW_TEST_THROTTLED=1`, would show it.
- Every TASK-40608 timing before this date was taken without the request, so on efficiency cores whenever the machine was otherwise quiet. Those figures compare with each other, not with these.
- Not measured on Windows 11, on a CPU with one kind of core, or on battery.

**Tests.** `Tests/App/test_windows_power_throttling_opt_out.py`, written before the code: the request's information class and bytes written out by hand, the default in and out of pytest, the switch, another platform, three kinds of refusal, a loading app making the request, and the real call being accepted on Windows. Ten deliberate breaks of the code (`asks to be throttled`, wrong class, no control bit, on under pytest, off by default, `0` meaning on, any platform, a refusal raising, the app never asking, wrong size) each fail the test meant for them.

**2026-11-28, morning: the owner keeps the request on by default; making it for tool workers was measured and not adopted.**

Asked whether the app's request not to be power-throttled stays on by default, the owner answered yes.

The note above left tool workers uncovered: a worker is a child process and does not inherit the request. The parent can make it for a child (`OpenProcess` with `PROCESS_SET_INFORMATION`, then the same `SetProcessInformation` call), and that was built test-first in the one place a worker is started (`Tools/workspace_tool_executor.py::_spawn_worker`), with sixteen deliberate breaks each failing a test. Timed against the pushed tree in interleaved pairs, with 14 to 22% of the machine in use by another session's tests, it changed nothing that could be measured. The worker exchange of a turn's file tools (request written to reply read) was 181 ms without and 190 ms with it in the README turn, and 241 ms and 212 ms in the edit turn (means of two runs). A worker's own measured time is 0 to 31 ms for a file operation, and the idle worker kept ready starts before it is needed, so there was little for the request to shorten. `git_diff` is the exception at 100 to 117 ms, and that time is `git` itself, a child of the worker that this request would not reach either.

So the change was not committed: it would add a process open per tool call for no measured gain. The patch and its tests are kept outside the tree (`worker-throttle-not-adopted.patch`).

The pushed tree's three runs in that set are the first with the request on a busy machine: with 14 to 27% of the machine in use its turns took 2.40 / 2.47 / 2.54 s (README) and 2.99 / 3.10 / 4.48 s (edit). One run of the worker variant at 38% average load (62% peak) took 6.24 s for the README turn. The 5 s limit is met on a quiet machine with about 2 s to spare; on a busy one it can still be missed.

**2026-11-28, afternoon: rebased onto `dev` `cf788f548e`; what the screen-leak guard reports under load is work in flight, not a kept screen.**

**The rebase.** With the owner's go-ahead the branch was rebased onto `dev`, in two steps because `dev` moved during the checks: onto `2df861ec7d` (one conflict, the import block of `Backup_Recovery/qualification.py`, where `dev` added `import sqlite3` and this branch `import sys` and `import time`; all three are kept) and onto `cf788f548e` (no conflict). After each step the new head differed from the head before it in exactly the files and line counts `dev` itself had changed.

**The screen-leak guard.** `Tests/Performance/test_screen_leaks.py::test_departed_screens_are_collectable` visits Settings and Personas ten times each and requires every departed screen to be gone after a collection. On this branch it twice reported `PersonasScreen: 1/10 retained; holder chain: Context -> hamt -> hamt_bitmap_node -> PersonasScreen`, both times inside a batch of test files on a busy machine (2026-11-27 and 2026-11-28), and passed 3 of 3 when run one at a time. This branch changed the queue of the loop's default executor (`_MostRecentIdleFirst`, the evening note of 2026-11-27), and that executor is the one TASK-33264 added against a screen pinned by a pool thread's context, so the report was taken as possibly this branch's own. A scratch copy of the test's tour, which keeps only weak references and walks the referrers of a surviving screen up to a true root (the app, a module, or a frame running on some thread), gave:

- **Not the queue.** Same tree, the branch's queue against CPython's `queue.SimpleQueue`: 22 runs each, one occurrence in each arm.
- **Not a kept screen.** With eight copies running at once a screen was still alive at the check in 7 of 16 runs: always one or both of the last two Personas visits, in generation 2 (not frozen), with no chain of referrers to a root. The holders that nothing visible referred to were a closure cell holding the screen and a thread-pool work item. At the next collections, 0.25 to 1.25 s later, every one of those screens was gone.
- **What it is.** The test collects half a second after leaving a screen. Under load a thread job the Personas screen started is still running then and holds the screen until it returns (the objects on the way from the screen to that job include the screen's start-up loader `_load_after_mount` and the character-library handle).

Nothing was changed in the product or in the test. Clean `dev` could not be compared: under the same load it does not get through the tour on this machine (the pilot's waits time out first), which is also why its failure of this test in the 2026-11-27 comparison was a different failure from this branch's and should not have been counted as the same.

### 2026-11-28, evening: the review of the pull request, and what it changed

Five reviewers each read one part of this work against this record (the local code review that stands in for the repository's review bot; pass 1 on head `18746918e8`). None of them found data loss or a refusal that had become an acceptance without a time limit, with one exception listed first below. They found a binding rule the code did not meet, several places where this record promised more than the code did, one visible regression, and tests that could not have noticed their own subject being removed. Every finding was checked against the code before anything was changed. What changed:

- **A hook edit could go on running the old hook on Windows.** A tool call reuses the last full hook-permission read while a stamp of the two hook files is unchanged (ADR-197, 2026-11-21 note). The stamp came from the standard `os.lstat`, which on Windows has no owner, a fixed mode, and the creation time in `st_ctime_ns`. A rewrite of the hook section that kept its size and put the modified time back left the stamp equal, with no time limit (reproduced: "the edited hook still ran"). The stamp now comes from the checked stat (owner, permissions and the real change time). The reuse is Windows only now; it had been on every platform without the record saying so.
- **A pause request is seen at once.** The raw scope's maintenance-request probe kept a quiet answer in one slot for a second (2026-11-27 note). In the app there is one hold per bootstrap root, so two config reads in a row asked "the same holds", and a backup's request that arrived between them was not seen by the second. The slot is removed: every raw operation asks every hold natively, on every platform, as on `dev`. Counted in the two journeys: 47 to 58 questions a turn, of which the slot had answered 26 to 31 without asking. `Tests/Backup_Recovery/test_pause_probe_seen_at_once.py` replaces the file that pinned the reuse.
- **"Within one second" was two for a folder above a pin.** The native layer reuses a stat of a folder above a pin for a second, and the evidence layer stamped that result with its own call time and believed it for another second. The evidence layer's stat is now taken by the native layer at that moment (`windows_files.fresh_stats`), so the bound is the one second this record states.
- **`fresh_observation()` and a local pause reach every reused look.** `storage_admission._observation_window()` is the one switch: no window inside `fresh_observation()`, while a local pause lasts, or with evidence reuse off. Before, path resolution, a pinned parent's identity, the volume state, two looks in `profile_paths` (the config posture and the default-root selection; the data-directory look did ask) and the native layer's two reuses ignored `fresh_observation()`, and all three `profile_paths` looks and the qualification file's survived a pause. A look that began before a pause is no longer kept after it (a generation counter in the storage layer and one in `profile_paths`).
- **Only the gates the owner was asked about keep the window.** The 2026-11-22 question named "MCP, agents, rollback"; the code had given the window to nine more gate families. Counted with the journey: a turn makes 300 to 400 witness reads, all of them the MCP gates and the OpenAI reconnect history (which already reads with no window); none of the nine runs in either journey. They read through `generation_witnesses._witnesses_now` now, so a pairing record changed by another process is seen on the same call there, and a before/after pair of reads (recovery service, recovered media) can again see a change made between the two. `Tests/Backup_Recovery/test_gate_reads_look_now.py` holds the list of modules that may use the window; a new gate that imports the reader looks now unless it is added to it. If one of those nine turns out to run often enough to matter in another flow, giving it the window is the owner's decision.

**Every reused look, as the code stands after the review.** "Now" means the look is taken on the call.

| Reused look | Where | Stands for | Inside `fresh_observation()` | When a local pause begins | Platform |
| --- | --- | --- | --- | --- | --- |
| Evidence stamps of an admitted scope (one checked stat per path, shared) | `storage_admission._current_stamps`, `_observed_stat` | 1 s from when the confirming look began | now | dropped | Windows |
| Control-record and registry reads | `storage_admission._control_snapshot` | while the stamps above are current and the admission epoch is unchanged | now | not served during a pause | Windows |
| Path resolution inside a pinned folder | `storage_admission._resolved` | 1 s | now | dropped | Windows |
| Identity of a running operation's parent, when that parent is itself pinned | `storage_admission._parent_stat` | 1 s | now | dropped | Windows |
| The volume is writable | `storage_admission._mount_read_only` | 1 s | now | dropped | Windows |
| The qualification file | `qualification._load_evidence` | 1 s | now | dropped | Windows |
| Config file posture for a warm settings hit | `profile_paths.posture_holds` | 1 s | now | dropped | Windows |
| Posture of the data directory's path | `profile_paths.data_dir_holds` | 1 s | now | dropped | Windows |
| Default data-root selection | `profile_paths.selected_default_base_data_dir` | 1 s | now | dropped | Windows |
| Stat of a folder above a pin | `windows_files._pinned_stat` | 1 s | now | dropped with the pins | Windows |
| A checked walk starts at a pin after a full walk of its own; the walk behind a file open also after a full directory verification of that folder (three walks; 2026-11-27 evening note) | `native_files.pinned_directory`, `private_paths._walk_verified_parent`, `private_paths.verify_trusted_directory` | 1 s after the full walk began | full walk | dropped with the pins | Windows |
| The four files of one SQLite connect share the first one's checked walk to their folder | `private_paths._one_artifact_parent` | one `with` block (one connect) | not affected | not affected | Windows |
| Paired witnesses of the MCP and rollback gates, and of the next item of an admitted response stream | `generation_witnesses._witnesses` | as the evidence stamps | every other gate reads with no window | dropped | Windows |
| Three more results kept on the same terms as the witnesses (`storage_admission._derived_reuse`): the registry read and pending check inside the pause probe (its contention check is native on every call), the config companion metadata, and a raw operation's parent-folder proof | `admission.py` (the probe's `("pause", ...)` key), `config_participants.py` (`("companions", ...)`), `raw_participants._pin_parent` (`("raw-pin", ...)`) | as the evidence stamps | now | dropped | Windows |
| The last full hook-permission read, for a tool call | `hook_permissions._reused_read` | no time limit: while the stamp of both files, their locks and folders, the config selection, the environment, the admission epoch and the in-memory sealing state is unchanged | not affected (Send and review always read in full) | not used during a pause | Windows |
| The history read a provider-call entry's own line before just made | `recovery_review._using(just_read=True)` | one line of code | not affected | not affected | Windows |

Not looks at the disk, and on every platform: the trace filter's remembered results (keyed by content; its outputs are dropped after 30 idle seconds, see below), the accepted path-component names (keyed by the name's characters, Windows file layer only), one deny set per file-tool write, and the thread pool's choice of an idle thread. The message-handler plans are a reuse that can go stale in ways the module's docstring lists (`Utils/textual_dispatch_fastpath.py`, "Not seen": for example `__bases__` set on a plain mixin); nothing in the app or its tests does any of them. Held Console connections, the folder pins and the kept handles of the folders above them are identity, not a look: a walk starts at a pin with no time limit because the pin itself holds that folder open (2026-11-21 and 2026-11-27 night notes).

**Other changes of the review.**

- *Held connections.* A held handle whose store object had been dropped stayed open on a live pool thread, with its storage lease, until the next pause or quit, and counted toward the cap (the agent settings panel makes its own store per visit). It is closed the next time any handle is held, and the panel retires its store's held handles when it is left. A handle left inside a transaction is not held (the per-call close rolls it back, as on `dev`). Finding a handle idle and closing it are one step for its thread now: the thread is reserved as retiring (`participant.retiring_threads`) in the same coordinator-lock section as the idle test, so an operation that starts there meanwhile gets `core_connection_retiring` instead of a handle closed under it. The thread that holds a local pause takes no reservation for its own retire (second pass; narrowed to that thread in the third, because only it can end the pause, and a retire on another thread could see the pause end while it closes): the pause already refuses new operations, with the reason callers retry on. An owner thread's own close of the same handle that overlaps the retire's close is refused for those milliseconds, where the two closes used to run unguarded; three callers that require their close then report the store as not retired. Only a ChaChaNotes handle carries the registry it joined, so only its handle leaves that registry at once when its store object is gone; an AgentRuns or Workspace handle leaves when the registry next prunes closed handles.
- *The walk behind every private file open* re-checks that the pin is still held after opening it, as its two siblings already did.
- *The idle tool worker:* ADR-101, 2026-11-28 note.
- *The trace filter's memory (every platform).* The credential filter remembers its result for each string by a keyed digest (`Chat/console_trace_redaction.py`; until now recorded only in a lesson). For a string it changes, the remembered value is its whole output: conversation text with the credentials replaced. The table of long strings was bounded by 8,192 entries only, and nothing in the app ever cleared it, so a closed conversation's text stayed in memory for the life of the process. It now holds at most 4,000,000 code points of outputs, never one over 262,144. Its outputs are dropped once the filter has gone 30 seconds without storing or serving one, and everything is dropped at once when storage pauses and when a conversation is deleted through the conversation service. (The first pass also cleared it from the Console's session close. That clear grew `console_chat_controller.py` past its size row, and it left out the Console's own delete and an import that replaces a conversation. (The app's character-chat delete goes through the conversation service and was covered.) The idle rule needs no caller: a timer in the filter's own module, alive only while an output is held. While requests keep coming with no 30-second gap only the size limits apply. A result being computed when a clear runs is not stored after it. A remembered answer to "is this mapping key a credential name" is a marker and holds no text: it is kept, and storing or serving one does not count as use.) The request after a gap filters its changed strings once more: about 0.4 ms per 1,000 code points, 13 ms for this repository's README (measured 2026-11-28).
- *Model and key files of the local llama.cpp server.* This work stopped comparing a path's `st_ctime_ns` with a handle's on Windows (`LLM_Management/snapshot_admission.py`, the commit "fix(llamacpp): accept model and key files changed after creation on Windows"): the first is the creation time there, so every file changed after it was created was refused. No note recorded that, and it left the hash of a model file and the read of a key file without any change-time evidence on Windows. Each read is now bracketed by two handle stats compared on all five fields, on every platform.
- *Console.* A running tool's elapsed time stayed clipped once it passed 10 s ("10.…"): the 0.1 s tick writes the text without a layout, and the reconcile that used to lay the row out again now skips copy the row already shows. The tick asks for the one layout when the text's length changes. The skipped tick work this record had not listed: the archive-recovery view returns early while it is idle and every input of a pass says "nothing" (`archive_recovery._still_idle`), the workflow line's mounted check uses its own reference before searching (`console_workflow_line_is_mounted`), an activity row's label, status and preview are not updated with the copy they already show, and a mode chip's label is written only when its copy changes (`UI/Workbench/workbench_widgets.py`). Every platform.
- *Textual.* `Utils/textual_dispatch_fastpath.py` replaces three Textual internals on every platform (`MessagePump._get_dispatch_methods`, `_callback.count_parameters` and `Widget._check_refresh`), and `Utils/textual_css_fastpath.py::_match_on_subject` replaces the matcher of widget searches. Both are installed only on the Textual release they were compared with (8.2.8, the exact pin); on any other, upstream stays in place. The release is trusted only when its metadata describes the folder Textual was imported from and is the only set of Textual metadata beside that folder, so an editable install of Textual, a checkout on `PYTHONPATH` and a build without Textual's distribution metadata all run on upstream's code, and the log names each fast path that was left out. The message-pump fast path is also left out if upstream's metaclass ever has attribute hooks of its own. **A frozen build is such a build unless it is given the metadata:** `Packaging/windows/build_exe.py` asks Nuitka for the `textual` package and not for its distribution metadata, so the packaged Windows program may run without the two fast paths this work measured. That was not built or measured here; adding `--include-distribution-metadata=textual` to the build is the owner's decision.
- *Smaller, and not recorded until now:* `storage_admission._mount_read_only` asks `windows_files.volume_read_only` (one drive-root open) on Windows; the reuse path, the pre-derivation observation and the post-derivation stamps (`_reuse_evidence`, `_observe_candidates`, `_acquire_storage`) treat an `OSError` or `ValueError` from a checked stat as "no evidence" on Windows and leave the decision to the derivation, because a checked Windows stat refuses what `lstat` merely reports; `WindowsOS.open` opens a pinned folder itself by file ID through its pin (`_reopen_exact_pin`); `storage_admission.py` writes four diagnostics about folder pins, each an error type and nothing else.

**Tests that existed before this work and were changed by it,** with the ruling on each (the owner's rule: only to select the rule a test is about, never to make a failure go away).

- Select the full derivation or the per-call close, change no assertion: `test_storage_initialization_wait.py`, `test_raw_source_coordinator_io.py`, one test of `test_core_participant_lifetimes.py`, `test_finite_db_retirement.py`, `test_console_backup_worker_retirement.py`, `Tests/DB/test_operation_owned_connection_retirement.py`, one test of `Tests/Workspaces/test_project_index_service.py`, the compact-setup gate. Select the per-call look: `test_qualification_cache.py`, `Tests/test_config_warm_settings_no_handshake_perf06.py`, and since the review the two evidence-reuse suites, which run on Windows for the first time. In those two suites: the cases that need a POSIX mode bit, a symbolic link or a FIFO are skipped on Windows, each with its reason (the ten that failed there on the first run, and since the second pass `ancestor_mode`, which passed there without testing anything: `chmod` changes no access control on Windows); one more test skips only its last three lines there, which use a symbolic link; `test_a_failed_recheck_after_counting_closes_the_reused_lease` expects the acquisition to succeed on Windows where POSIX expects the failure to propagate (the checked stat refuses what `lstat` reports, so the derivation decides), and asserts the lease count, its subject, on both; `_derivations` counts through `inspect.unwrap`, because on Windows two readers share one wrapper's code object; a subprocess script writes its path into TOML with forward slashes.
- Not in this list before the second pass: `Tests/QA/test_project_chat_uat.py` (the `uat_environment` fixture sets `TLDW_HOLD_DB_CONNECTIONS=1`, the app's rule, which is off under pytest); `Tests/App/test_construct_runtime_imports.py` (one reviewed row for the message-pump fast path); `Tests/Performance/test_ui_ready_module_census.py` and `test_screen_preimport_payload_budget.py` (the two limits and their snapshots, recorded in ADR-097); `Tests/Agents/test_hook_permissions.py::_count_reads` (the helper turns tool-call reuse on for every platform, so the mechanism is tested where its default is off).
- `test_task37_original_hook_pin.py` lost its `windows-default` case, which pinned the platform refusal decision O1 removed. A removal, recorded in the 2026-11-22 note.
- `Tests/UI/test_console_first_send_preimport.py`: one of two modules left a record of what the reply step alone warms, because the project-chat warm-up block (owner decision 2026-11-21) now loads it too. The other still proves the rule. An adaptation to an approved change.
- `Tests/Utils/test_windows_security_decode.py`: the counts of which native call is made were rewritten (`GetSecurityInfo` 11 became `GetKernelObjectSecurity` 11 and `GetSecurityInfo` 0), because the approved change replaced the call; every property is kept and now asserted for both routes.
- `Tests/Tools/test_remote_worker_denylist.py` sets `USERPROFILE` as well as `HOME`: on Windows the tests had never selected the home folder they meant to.
- `Tests/UI/test_console_internals_decomposition.py::test_console_composer_ranks_actions_by_current_availability` gained a wait for the Console's start-up. **This one is a timing accommodation, and the owner should know it is here.** The test writes composer state by hand in a harness with no ready provider; the Console's own first credential pass then derives the real state. On `dev` that pass came after the test had ended; with this work's faster start-up it landed inside the test (5 failures in 6 runs). The assertions are unchanged and the wait now fails loudly if start-up does not settle, but it is a change that made a failing test pass.
- `Tests/conftest.py` gained a fixture that ends the idle tool worker after each test.

**Where this record's timings come from.** Every timing of a journey in these notes was taken with `Tests/QA/test_task40608.py`, a local copy of the tracked journey `Tests/QA/test_project_chat_uat.py` with a trace of marks added. It differs in more than the marks: it turns on three start-up policies that are off under pytest and on in the app (the warm-up after UI ready, the idle heap re-freeze and the request not to be power-throttled), it waits for the warm-up and the heap maintenance to finish before each Send (2026-11-26 and 2026-11-28 notes), and inside a timed turn its clicks take no pilot wait afterwards (the lesson "A test pilot's pause after a click is work inside what you are timing" says what that changes). It is not in the repository (it is excluded locally), and neither are the tools named in the lessons (`regress.ps1`, `tools/replay_worker.py`). The tracked journey runs the same two turns without any of that and will not reproduce these timings.

**The task file and the plan.** `backlog/tasks/task-40608 - Investigate-slow-Windows-Console-workspace-chat-and-edits.md` and the plan that defines decisions O1 to O4 existed only on the branch this work replaced. Both are in the tree now, the task file with its history as it stood (except that seven links to files on the earlier session's own disk lost their targets in the second pass) and the notes of this work added.

### 2026-11-28, night: the second to fifth passes of the review, the pull request's CI, and timings of the reviewed code

**Second pass.** The five reviewers read the ten commits of the first pass (made on top of the pushed head `18746918e8`). Every first-pass finding was reported as fixed, as fixed with a remainder (seven of them), or as not changed for a reason the reviewer accepted, and none of the five reports was clean: 5 new issues rated important and 28 minor ones, the seven remainders among them. All were checked against the code. What changed is written into the evening note above where it corrects a sentence there; the rest:

- **Two files were over their size rows** because of first-pass fixes (`app.py` by 3 lines, `console_chat_controller.py` by 4), a failing required test. The fast-path guard moved into `Utils/textual_css_fastpath.py`, and the trace filter's session-close clear was replaced by the idle rule described above.
- **A look could still be kept across the start of a pause.** Each reused look read its window before its generation, so a pause beginning between the two reads handed it the new generation. The generation is read first everywhere. The qualification file's look was stored whatever the window was; it is stored only where there is a window.
- **Two tests would have failed on Linux and macOS** (folders made with the default mode where the check wants owner-only), and two more (with a third written the same way) passed only when a rewrite landed in a later clock tick than the file's creation. Found by reading; fixed before any CI run of them.
- **Deliberate breaks of the second-pass fixes:** 54, all caught. One was first counted as caught when it had only produced a syntax error; see the lesson "A caught deliberate break that never ran the tests is not caught".
- **While fixing,** I changed the parameters of `storage_admission._observed_stat` and missed its second caller. Two existing tests failed on the next run and showed it.
- **A limitation that was recorded only in code:** when a pause ends, the same folders are pinned again. If a restore moved the data folder, the new folder is not pinned until the app starts again (walks to it are made in full: slower, nothing unchecked), and the old folder, if it still exists, is held open again (`storage_admission._restore_folder_pins`).

**The pull request's CI on the pushed head (`18746918e8`) failed three checks.** One is `dev`'s own (the voice census, fixed on `dev` since). Two were this work's, and both were in tests the Windows runs made here cannot see:

- `Tests/test_keyring_isolation.py` censuses every Python child a test starts and requires its environment to keep the null keyring backend and HOME. It could not read the environment of a harness this work added, written as `helper() | {...}`. The harness environment is now built by a function the census can read.
- `Tests/Backup_Recovery/test_config_companion_missing_record_evidence.py` (skipped on Windows) pins the hash of the whole of `Backup_Recovery/bootstrap.py`, to which this work added the Windows-only `_snapshot_on_windows` decorator. Re-pinned with a line saying what changed, as the file's two earlier changes were; the function the test is about is untouched. **This is one more pre-existing test changed by this work**, and belongs to the list in the evening note. No other test pins a whole file this work changed (each of the 50 changed files was searched for by its hash).

**Comparison with clean `dev`, on the first-pass head.** 226 test files, 5,428 tests: 307 fail here, 298 of them also on clean `dev`. Of the other nine: two were the size rows (fixed since); two are the same test on both trees whose id embeds the checkout's path; five are Console start-up tests of `Tests/UI/test_console_internals_decomposition.py` and `test_console_command_popup.py`. Those were run as a group of 18, three times on each tree: 11, 11 and 10 fail here, 14, 13 and 13 on `dev`, and every test that failed here failed on `dev` in at least one of its three runs with the same text. Two of them fail more often here (`test_console_composer_empty_setup_blocked_state_shows_reason` 3 of 3 against 1 of 3, `..._active_run_blocker_keeps_generic_placeholder` 2 of 3 against 1 of 3): the same race with the Console's own first credential pass that the evening note describes for a third test of that file. They were not changed. The 44 files around the second-pass fixes were run again after them: no test fails that passed before.

**Timings of the reviewed code** (after the second-pass fixes), taken with the local journey as before. The machine was not quiet: another session's tests were running (11 to 14% of the machine in use before the first run, 35 to 48% a few minutes later). Seconds, three runs back to back:

| Action | README 1 | README 2 | README 3 | Edit 1 | Edit 2 | Edit 3 |
| --- | --- | --- | --- | --- | --- | --- |
| Send to run created | 1.13 | 1.02 | 1.09 | 0.80 | 0.91 | 0.78 |
| Disclosure shown (simulated human wait) | 0.19 | 0.19 | 0.14 | | | |
| Run created to first request | 0.17 | 0.15 | 0.19 | 0.02 | 0.02 | 0.02 |
| Preparing requests | 0.31 | 0.30 | 0.45 | 0.67 | 0.77 | 0.58 |
| HTTP exchange (local stand-in) | 0.04 | 0.02 | 0.03 | 0.04 | 0.05 | 0.02 |
| Handling responses | 0.08 | 0.13 | 0.28 | 0.22 | 0.29 | 0.27 |
| Tool proposed to approval asked | 0.14 | 0.02 | 0.03 | 0.25 | 0.17 | 0.22 |
| Approval asked to shown | 0.23 | 0.30 | 0.37 | 0.57 | 0.48 | 0.41 |
| Approval shown (simulated human wait) | 0.81 | 0.72 | 0.69 | 1.23 | 1.63 | 1.21 |
| Click to tool started | 0.08 | 0.12 | 0.14 | 0.51 | 0.34 | 0.22 |
| Auto-approved tool | 0.04 | 0.10 | 0.06 | 0.27 | 0.22 | 0.10 |
| Tool runs | 0.56 | 0.53 | 0.52 | 0.73 | 0.95 | 0.79 |
| Tool done to next request | 0.04 | 0.04 | 0.04 | 0.15 | 0.20 | 0.07 |
| Last response to reply seen | 0.03 | 0.03 | 0.04 | 0.04 | 0.03 | 0.02 |
| **Send to reply seen** | **3.83** | **3.68** | **4.07** | **5.50** | **6.05** | **4.71** |
| **Less the simulated waits** | **2.84** | **2.76** | **3.24** | **4.27** | **4.42** | **3.49** |

The table is the split of a turn up to the reply being seen on the screen; its last row is the sum of the rows that are not waits, taken before rounding, so it can differ by 0.01 from the difference of the rounded figures above it. The acceptance criterion's own measure ends a little earlier, at the completed persisted reply, and deducts the waits as the journey measures them: 2.81 / 2.74 / 3.21 s for the README turn and 4.25 / 4.42 / 3.49 s for the edit turn. The pairs below are in that measure.

Every run is under 5 s once the simulated waits are deducted, and none of them is a quiet-machine figure. To see whether the review's changes or the load made these slower than the morning's 2.2 to 2.7 s, three pairs were run interleaved, the code before the review against the reviewed code (seconds in the criterion's measure, README / edit, with the share of the machine in use just before each run):

| Run | Machine in use | Before the review | Reviewed |
| --- | --- | --- | --- |
| 1 | 46% / 38% | 4.96 / 4.91 | 3.60 / 3.98 |
| 2 | 25% / 41% | 2.88 / 2.95 | 3.11 / 4.61 |
| 3 | 9% rising to 43% / 48% | 4.35 / 5.87 | 4.16 / 4.18 |

These pairs cannot separate the code from the load: in no pair did the two arms run at a similar load. The one run that began at 25% (the code before the review) took 2.9 s a turn; every run that began at 38% or more, or whose load rose to that while it ran, took 3.1 to 5.9 s, whichever code it was. Nothing here shows the reviewed code to be slower. Nothing here shows it to be as fast on a quiet machine either: that run had not been made when this was written, because the machine was in use throughout. (It was made later that night: see the end of this note.) The first review pass did add work to a turn (26 to 31 native pause probes, a stat taken now under each evidence observation, a checked stat of both hook files per tool call), and the cost of the review's changes taken together was looked for later that night (the end of this note). How much of it is these three was not counted.

**Rebased once more that night** onto `dev` `c1eb4691ab`, the fifth rebase: no conflict, and every commit unchanged (`git range-diff`). One commit message was reworded in the same step, as the first pass had asked: the tick commit described a test change it does not contain. The fourth is in no note above, nor is the second (the bases, in order: `c0a999302f`, `585d8ab46a`, `cf788f548e`, `9ab5622f3d`, `c1eb4691ab`). After the afternoon note, which names the third base `cf788f548e`, the branch was rebased onto `9ab5622f3d` and pushed as `18746918e8`, the head the first pass read; `dev` had gained 23 commits in between (tests, one workflow file and notes, no product code), there was no conflict and every commit was unchanged. A sixth rebase, onto `6e69d986b7`, was made to push the fourth-pass commits (no conflict, every commit unchanged). The quiet timings at the end of this note were taken before it, on `c1eb4691ab`; `dev` gained one product change in between (6 lines of `Chat/console_chat_store.py`).

**Third pass.** The five reviewers read the second-pass commits. None of the reports was clean and none had anything rated above minor: 20 points, eight of them in these documents. All were checked against the code. What changed:

- **A kept look carries its generation.** In `profile_paths` no lock joins a look's comparison of the generation with its store, so a discard could run between the two and the store put back a look from before the pause. Each kept look there, and the qualification file's, now carries the generation it was read under and is used only while that is the current one.
- **`qualification.forget_window` takes no lock.** The storage layer calls it under its coordinator lock, while a look holds the qualification lock for its whole length. Two finalizers on `dev` (`AdmittedConnection.__del__` for an abandoned connection, `_AdmittedStream.__del__`) take the coordinator lock from wherever the collector runs them; run on a thread inside a look, with a pause beginning on another, that was a cycle. The first-pass fix had added that edge; it is gone.
- **The same shape existed for three locks this work added. Two are gone since the fourth pass; one remains and is not fixed.** `private_paths._pinned_ancestors_lock` (taken in the walk to the control records, which runs under the coordinator lock) and its twin in `native_files.py` (taken when the scope derivation, under the same lock, proves a missing enrolled root absent: `storage_admission._scope`, `bootstrap.effective_roots`, `effective_roots.py`) each guarded one dictionary read or one or two writes of an immutable tuple; that needs no lock, and both were removed. The one that remains: on Windows `windows_files._pin_lock` is taken under the coordinator lock (every checked stat of a running operation's parent goes through it) and is held in sections where the collector can run. An abandoned connection or stream that the collector finalizes on a thread inside such a section, while another thread holds the coordinator lock and is about to take the pin lock, would stop storage. It needs an object that was never closed, in a reference cycle, collected on that thread in those microseconds; it has not been seen. The pin lock cannot go the way of the other two: a checked stat borrows and returns a pin under it, and that count decides when a native handle is closed. The cause is the finalizers blocking on the coordinator lock, which is `dev`'s code and reaches any lock taken under it, so the fix belongs there (a finalizer that defers its close instead of waiting) and is not part of this change. **The owner should know this is open.**
- **A look made now that fails ends the kept answer** for the volume look and for the three looks of `profile_paths`, as a look that returns another answer already did.
- **Held connections:** the reservation is skipped only by the pause's own thread (above).
- **The Textual release check** also requires that there is only one set of Textual metadata beside the imported package, and a test now fails if the release reported is not the metadata's own.
- **The trace filter:** an answer about a mapping key is not an output (above).
- **The list of modules that may read the witnesses with the window:** the scan behind it now ends on every input (it did not when one module bound both readers to one name) and says what it does not follow: a call to another module's function that reads the witnesses itself.
- **In these documents:** the timing table's last row and the sentence after the pairs (the pairs do not separate the code from the load; an earlier wording said they did), three phrases of the task file's criteria, the pause-probe lesson, and the sentences this pass's own code had made stale.
- **Deliberate breaks of the third-pass fixes:** 20, all caught. The one second-pass break whose valid rerun had not been saved was run again and its result kept with the others.

**Fourth pass.** The reviewers read the two third-pass commits. One report was clean (Textual). The other four had 8 points between them, none above minor. The two that judged the open pin-lock hazard (storage admission and the file layer) accepted the reason for leaving that lock as it is. What changed:

- **The trace filter's running total** counted the three code points of a credential-key answer held in the long table, while the idle drop, which keeps those answers since the third pass, set it to 0: it drifted by 3 for each such answer and could go below zero. It counts outputs only now. A defect of the third-pass fix, found by the reviewer who had asked for that fix.
- **The two stamp locks are removed** (above).
- **`profile_paths.forget_selected_default_base_data_dir` advances the generation** too, so a selection in flight when `config_participants.selection` drops the kept one is not stored after the drop. The generation's values now come from a counter, because two functions advance it with no lock.
- **A test of this work ended its local pause by hand** instead of `resume()`, which also takes the folder pins again (`test_a_local_pause_forgets_every_observation`). It resumes now.
- Comments and one docstring made exact; the base the first pass read is named (above); "a new gate that imports the reader" in the evening note.
- **Deliberate breaks of the fourth-pass fixes:** 5, all caught.

**One observation made on the way, closed.** Six tests of `Tests/Backup_Recovery/test_core_participant_lifetimes.py` fail when that file runs in one process after `test_config_participant_lifetimes.py` (a pause does not drain within the second they allow), and pass when it runs alone. The pair fails the same 30 tests on clean `dev` (`cf788f548e`): 17 in the first file, the six among them, and 13 in the second. So it is not this work's. Both files are `dev`'s; this work changes one test of the first (it selects the full derivation; see the evening note), and that test is among the 30 on both trees.

**Quiet-machine timing of the final code** (after the fourth-pass fixes; three runs back to back with 2 to 7% of the machine in use). Seconds:

| Action | README 1 | README 2 | README 3 | Edit 1 | Edit 2 | Edit 3 |
| --- | --- | --- | --- | --- | --- | --- |
| Send to run created | 0.90 | 0.92 | 0.83 | 0.68 | 0.65 | 0.63 |
| Disclosure shown (simulated human wait) | 0.19 | 0.16 | 0.17 | | | |
| Run created to first request | 0.15 | 0.12 | 0.10 | 0.01 | 0.01 | 0.01 |
| Preparing requests | 0.35 | 0.36 | 0.44 | 0.47 | 0.47 | 0.54 |
| HTTP exchange (local stand-in) | 0.04 | 0.07 | 0.04 | 0.10 | 0.12 | 0.17 |
| Handling responses | 0.09 | 0.10 | 0.11 | 0.15 | 0.22 | 0.16 |
| Tool proposed to approval asked | 0.02 | 0.02 | 0.02 | 0.09 | 0.09 | 0.11 |
| Approval asked to shown | 0.26 | 0.22 | 0.33 | 0.16 | 0.29 | 0.25 |
| Approval shown (simulated human wait) | 0.71 | 0.59 | 0.64 | 1.17 | 1.22 | 1.15 |
| Click to tool started | 0.17 | 0.07 | 0.07 | 0.11 | 0.16 | 0.11 |
| Auto-approved tool | 0.04 | 0.05 | 0.03 | 0.04 | 0.12 | 0.11 |
| Tool runs | 0.38 | 0.43 | 0.40 | 0.65 | 0.65 | 0.67 |
| Tool done to next request | 0.03 | 0.03 | 0.03 | 0.06 | 0.04 | 0.08 |
| Last response to reply seen | 0.03 | 0.05 | 0.05 | 0.03 | 0.03 | 0.02 |
| **Send to reply seen** | **3.37** | **3.19** | **3.27** | **3.73** | **4.08** | **4.01** |
| **Less the simulated waits** | **2.47** | **2.45** | **2.45** | **2.57** | **2.86** | **2.86** |

In the acceptance criterion's measure: 2.44 / 2.42 / 2.43 s for the README turn and 2.57 / 2.85 / 2.86 s for the edit turn. All six are under 5 s, with 2.1 to 2.6 s to spare.

**What the review cost: three quiet pairs, and what they do not settle.** Minutes later, with the machine still quiet (2 to 8% in use), three interleaved pairs were run: the code before the review (the pushed head `18746918e8`) against the final code. Seconds in the criterion's measure, README / edit:

| Pair | Before the review | Final |
| --- | --- | --- |
| 1 | 2.31 / 2.88 | 2.67 / 2.98 |
| 2 | 2.19 / 2.85 | 2.49 / 3.10 |
| 3 | 2.40 / 2.85 | 2.46 / 3.01 |

The final code was the slower in every pair: by 0.06 to 0.36 s in the README turn (0.24 on average) and by 0.10 to 0.25 s in the edit turn (0.17 on average). All threads' processor time per turn rose by a like amount (2.69 to 2.94 s and 3.35 to 3.64 s). In these three pairs, then, the final code took about 0.2 s more a turn, and both turns stay about 2 s under the limit. Two things keep that from being the measured cost of the review's fixes. The arms were on different bases: `18746918e8` is on `dev` `9ab5622f3d` and the final code was on `c1eb4691ab`, and `dev` gained ten commits in between, four product files among them (26 lines in the Console's dispatch recovery); their share was not measured. And the same final code, run back to back minutes earlier (the table above), took 2.43 s and 2.76 s on average against 2.54 s and 3.03 s in the pairs; for the edit turn that is below the earlier code's 2.86 s. A second attempt, with both arms on one base, was abandoned after three pairs because the machine was at 23 to 48% again (before 2.34 / 3.39, 3.00 / 3.81, 4.40 / 5.09; final 2.74 / 3.17, 2.82 / 3.68, 2.93 / 3.77; the load rose from 8% to 48% across them, so they say nothing either way). So the direction is supported (six comparisons of six, and processor time with them) and the size is not: between nothing that can be measured and about a quarter of a second a turn. (Withdrawn on 2026-11-29: with both arms on one base the direction did not hold. See "Timings on one base" below.) By action, the averages moved most in "Send to run created" (0.84 to 0.93 s for the README turn, 0.64 to 0.74 s for the edit turn), in the tool rows (README "Tool runs" 0.39 to 0.46 s; edit "Auto-approved tool" 0.06 to 0.15 s) and in "Handling responses" (0.03 to 0.05 s more). How much each change of the review accounts for was not counted. The candidates are the 26 to 31 native pause probes a turn that the removed slot used to answer, the stats now taken at that moment under each evidence observation, and the checked stat of both hook files on a tool call. No work counts were taken with these runs, and nothing here says that time cannot be won back.

**Fifth pass.** Four reviewers read the two fourth-pass commits (the fifth had been clean). The trace filter's reviewer was clean, and the storage reviewer found nothing in the code or the tests. What remained was sentences, six points in all: the comment that replaced the stamp lock in `native_files.py` named the path of the other module (corrected; the two reviewers disagreed on whether that lock had been reachable under the coordinator lock, and the path was traced again: it was, through the absence proof of a missing enrolled root); this note said four reviewers had accepted leaving the pin lock, where the two who review that code did; and four statements in this note were wrong or said more than was shown (a test file called unchanged, the 0.2 s given to three named items, the comparison's two bases, and the last base). All are corrected above. No code changed in this pass apart from that comment and one test docstring.

**Sixth pass.** The three reviewers who had points left read that one commit. Two were clean. The third had one sentence left, which had come to stand after the sixth rebase and belongs to the fifth; it is moved. With that, each of the five reviewers has reported that nothing is left.

### 2026-11-29: timings on one base, pairs against clean `dev`, two CI failures and the rebase onto `dev`

**Timings on one base.** The night note's comparison had its arms on different `dev` bases. It was repeated with both on `dev` `6e69d986b7`: the code before the review's fixes (`5a573be7f5`) and the final code (`9ed5d7dae9`), three interleaved pairs, the machine at 1 to 2% before and after every run, all six runs passing. In the criterion's measure:

| Pair | Before the review, README / edit (s) | Final code, README / edit (s) |
|---|---|---|
| 1 | 2.14 / 2.62 | 2.30 / 2.66 |
| 2 | 2.35 / 2.92 | 2.06 / 2.60 |
| 3 | 2.22 / 2.55 | 2.28 / 2.78 |

The final code was the slower in four of the six comparisons and the faster in two, and the averages are 0.02 s apart in both turns (README 2.24 against 2.21 s, edit 2.70 against 2.68 s), the final code the lower. So the night note's "the direction is supported" is withdrawn: with both arms on one base, these runs show no cost of the review's fixes. No work counts were taken, and three pairs cannot show a difference of a few hundredths of a second either way.

**Pairs against clean `dev`.** Acceptance criterion #5 asks for baseline and candidate pairs. Three runs on each tree, interleaved (dev, final, final, dev, dev, final), the machine at 1 to 4% before and after every run, all six passing. Each cell gives the three runs in seconds.

| Action | `dev` README | Final README | `dev` edit | Final edit |
|---|---|---|---|---|
| Send to run created | 15.86 / 15.02 / 15.87 | 0.76 / 0.82 / 0.80 | 15.66 / 14.91 / 14.51 | 0.60 / 0.70 / 0.67 |
| Run created to first request | 0.72 / 0.80 / 0.78 | 0.12 / 0.11 / 0.09 | 0.40 / 0.27 / 0.52 | 0.02 / 0.01 / 0.05 |
| Preparing requests | 8.59 / 7.39 / 8.60 | 0.29 / 0.33 / 0.32 | 7.98 / 8.62 / 8.73 | 0.37 / 0.48 / 0.52 |
| HTTP exchanges | 0.09 / 0.07 / 0.06 | 0.06 / 0.05 / 0.05 | 0.05 / 0.03 / 0.05 | 0.04 / 0.08 / 0.11 |
| Handling responses | 3.51 / 4.47 / 3.64 | 0.12 / 0.08 / 0.09 | 5.79 / 5.63 / 4.68 | 0.26 / 0.23 / 0.21 |
| Tool proposed to approval asked | 2.90 / 3.78 / 3.65 | 0.02 / 0.02 / 0.02 | 4.03 / 4.31 / 4.63 | 0.08 / 0.07 / 0.07 |
| Approval asked to shown | 5.74 / 5.57 / 5.45 | 0.19 / 0.28 / 0.28 | 8.52 / 8.61 / 9.40 | 0.30 / 0.39 / 0.22 |
| Click to tool started | 1.37 / 0.99 / 1.18 | 0.16 / 0.07 / 0.15 | 2.25 / 1.87 / 2.11 | 0.10 / 0.15 / 0.13 |
| Auto-approved tool | 2.75 / 2.69 / 3.26 | 0.04 / 0.03 / 0.03 | 3.57 / 3.20 / 3.62 | 0.18 / 0.11 / 0.11 |
| Tool runs | 7.25 / 7.42 / 8.25 | 0.36 / 0.43 / 0.42 | 11.68 / 11.98 / 12.37 | 0.62 / 0.63 / 0.72 |
| Tool done to next request | 2.15 / 2.53 / 1.94 | 0.04 / 0.04 / 0.04 | 2.98 / 3.75 / 3.10 | 0.06 / 0.04 / 0.13 |
| Last response to reply seen | 0.69 / 0.93 / 0.87 | 0.09 / 0.03 / 0.02 | 0.84 / 0.81 / 0.84 | 0.11 / 0.02 / 0.02 |
| Human wait: disclosure | 0.73 / 0.33 / 0.18 | 0.15 / 0.17 / 0.11 | none | none |
| Human wait: approval | 1.77 / 2.04 / 1.47 | 0.60 / 0.66 / 0.60 | 3.33 / 3.09 / 2.87 | 0.85 / 0.99 / 1.10 |
| **Send to reply seen** | 54.11 / 54.03 / 55.19 | 2.98 / 3.10 / 3.03 | 67.07 / 67.08 / 67.44 | 3.60 / 3.91 / 4.05 |
| **The same, less the human waits** | 51.62 / 51.66 / 53.54 | 2.23 / 2.28 / 2.32 | 63.74 / 63.99 / 64.57 | 2.75 / 2.91 / 2.95 |
| Criterion's measure (Send to persisted reply, less the waits) | 51.27 / 51.17 / 53.02 | 2.21 / 2.26 / 2.29 | 63.27 / 63.58 / 64.16 | 2.74 / 2.91 / 2.94 |
| Processor seconds, all threads | 62.41 / 62.86 / 64.03 | 2.55 / 2.56 / 2.66 | 76.58 / 76.98 / 77.66 | 3.16 / 3.25 / 3.45 |

Two things to know about these pairs. The `dev` tree was `cf788f548e`, 48 commits behind this branch's base at the time. And both arms were given fixture files with LF line endings and equal timestamps (`TLDW_TEST_SEED_READABLE=1`), because clean `dev` fails the journey as it is written: its file tool refuses an ordinary CRLF file on Windows ("file changed while reading: README.md"), which this branch fixes. No work counts were taken with these runs. Nothing here says a turn cannot be made faster.

**Two CI failures on `9ed5d7dae9`, both in tests this branch had not edited.** The required check, "Derived artifacts reproduce from their sources", failed at its "Require successful UI fast lane" step: branch protection names that one job, and the job fails when any lane in its `needs` list did not succeed.

- `Tests/UI/test_library_file_notes_workspace.py::test_recently_deleted_survives_a_second_workspace` read a restored note back empty (`assert b'' == b'recover me exactly\r\n'`). `FileNotesService.restore_file` creates the file and writes its bytes afterwards, on a worker thread, and the test reads as soon as the path exists. A probe that holds the worker between the create and the write, and lets the test's first 20 ms pause end late, reads `b''` on this branch and on clean `dev` (two of two each); the note is complete one second later. Neither the service, the widget nor the test is changed by this branch. How often it happens unprovoked was not measured on either tree. Not fixed here: it is `dev`'s restore, and a fix belongs in a change of its own.
- `Tests/UI/test_console_send_window_reflows.py::test_a_stock_later_send_keeps_the_composer_one_row_tall` counted three whole-transcript moves where two are allowed (`[(0, 9), (2, 8), (10, 8)]`). It was reproduced on Windows by pinning the test to one logical processor shared with two busy loops: 2 of 17 rounds of a light probe on the final code, one of them with CI's list exactly. In the failing rounds every row is one line high at Enter while the transcript's scroll position already reads its final value, and the first recorded reflow moves all nine rows down one line before the send has laid anything out. The cause is in the test's setup. `load_draft` measures the 65-character prompt beside the empty composer's Send reason strip (two rows), hides the strip, and measures again after the next refresh (one row); Textual corrects the transcript's scroll one refresh after that. The test started its record 0.3 s after loading the draft, and on a slow machine the last of those refreshes was still owed. The composer is `dev`'s and unchanged here, and so was the test until the wait described below. Whether this branch makes the late case more likely than `dev` is not known: clean `dev` cannot run this test on Windows, and the code before the review's fixes had no such round in 16 starved rounds against 3 in 33 for the final code, which is too few to tell apart.

The test now waits, before it starts its record, until the composer is one row tall and every row has kept its place across three pauses in a row (`_draft_load_settled`), and then asks for the compositor's full map, which a scroll-only refresh leaves stale and which the ledger compares against. The measured window, Enter to the reply placeholder, is unchanged, so no reflow the send causes can be hidden. On the rebased commit, starved the same way: without the wait 1 of 11 completed rounds had three whole-transcript moves (4 of 44 counting the rounds on the head before the rebase), and with it none of 31 did. Thirty-one clean rounds are not proof on their own; what shows the wait doing its work is one of the 16 rounds in which the wait itself was watched: the nine rows moved down one line while it waited, with the scroll position already final, and that round then recorded two moves. Starved rounds that timed out before the measured send ("no provider call" and the like: 9 of 40 with the wait, 9 of 20 without) are counted on neither side. One independent reviewer read the change; its two corrections to the docstring and the explicit map read are in. What `dev` does when a wrapping draft is loaded into an empty composer (two full reflows, a scroll refresh and a one-line jiggle of the transcript) is left as it is.

**Rebase.** The branch conflicted with `dev` in one file, `Tests/Performance/boot_budget_snapshots/ui_ready_modules.txt`: `dev` had refreshed the list (1,038 to 1,039 modules) with the same three changes this branch carried, and this branch adds three modules of its own (`Backup_Recovery.held_connections`, `Utils.textual_dispatch_fastpath`, `Utils.windows_files`), 1,042 in all, which is the owner's limit. The 52 commits were rebased onto `dev` `f25b733e25`; only the two commits that touch that file changed, and the branch's diff is otherwise the same file for file. On the rebased tree 148 test files were run (this branch's 51, the 16 `dev` changed since the old base, all of `Tests/Architecture`, the UI-ready census and the two files above), while the starved runs had the machine busy. Against the head before the rebase, six tests failed that had passed, all in `Tests/UI/test_console_internals_decomposition.py`. Run again under less load, four of the six passed and the other two failed on clean `dev` `f25b733e25` as well. In that second run three more start-up tests of the file failed on the rebased tree and passed on `dev`; run alone four times on each tree, one of the three failed in two of the four runs on each (`test_console_composer_active_run_blocker_keeps_generic_placeholder` here, `test_console_composer_empty_setup_blocked_state_shows_reason` on `dev`), each time with the composer showing the add-an-API-key reason where the test expects another. That file's start-up tests have failed now and then on both trees since this branch was first compared with `dev`; whether they should wait for the Console's first credential pass is still the owner's decision. Two tests `dev` added since the old base fail on this Windows machine on clean `dev` as well, with the same text, twice each on both trees (`test_v2_bridge_uses_pinned_owner_and_holds_model_and_normal_completion`, `test_no_bare_custom_literals_outside_the_audited_allowlist`). In `Tests/UI/test_library_file_notes_workspace.py`, six tests failed on both trees; one more, `test_maintenance_disclosure_keeps_secondary_file_actions_reachable[size0]`, failed in both whole-file runs on the rebased tree and passed in the one whole-file run on `dev` (which was stopped at its time limit eleven tests before its end), and passes alone four of four on both trees. This branch changes no file-notes code, and that difference is not explained. Preflight passes except the Mermaid asset check, which needs Python 3.12.11 exactly and is 3.12.10 here.

**The first CI run of the rebased head, and a second rebase.** On `d4a617dd73` the required check failed once without a failing test: UI shard 4 of 42 was cancelled at its 20-minute limit at 99%. Re-run, it passed (286 passed, 1 skipped, 17.6 minutes) and the required check went green. The same shard took 17.5 minutes on the head before and 15.3 and 15.4 minutes on two other branches; between two runs of the same kind a single shard differs by up to five minutes; and pytest's own time over all 42 shards is the same here as on those branches (28,188 and 29,301 s against 28,496 and 29,344 s). Whether this branch adds to that one shard is not established, and it can meet the limit again on a slow runner.

The Windows plugin-qualification job, which is not part of the required check, failed two tests on that head. `test_tool_pack_implementation_imports_only_in_deferred_worker` has failed in every Windows run of that job on every branch since early 2026-11-29; pull request #3822 (TASK-43010) corrects it, and its change to that one test file is carried here unaltered, so that this branch's Windows check does not wait for it. `test_close_stops_live_process_and_refuses_new_guards` allowed one second from `close()` to the hook fire returning, where the engine's own kill may take one second on Windows (`taskkill`, in `_kill_process_group`) and its reap `HOOK_POST_KILL_REAP_TIMEOUT_S`. Measured from `close()` to the return: 0.08 to 0.11 s on an idle machine, on this branch and on `dev` alike (12 rounds each); over a second, up to 2.1 s, in 77 of 80 rounds with the test pinned to one processor shared with three busy loops, again on both. This branch changes neither the hook engine nor anything it calls. The test now allows the engine's own bound plus a second, and the hook's own timeout is raised from 2 to 30 s, so that only `close()` can end the fire inside the allowance; the wait for the hook's process to start is 10 s where it was 2. `close()` must still return within 0.2 s, the fire must still report blocked, a later fire must still be refused and the process must still be gone. With `close()` replaced by a no-op the test fails, and starved the same way it passed ten of ten. In CI it had failed on two of six Windows runs of this branch and on none of four of other branches, which is too few to say the branch matters.

The queue's own "Merge queue tick" job failed on that head because the queue could not rebase its front pull request, #3423 (GitHub answered "Something went wrong while executing your query" five times in three and a half hours, which the queue treats as passing); the queue later removed #3423 for conflicts and ran again. The branch was then rebased onto `dev` `3b7af8cd64` without conflict (`git range-diff`: all 56 commits equal). On the rebased tree 62 test files were run (this branch's, the eight `dev` changed in that merge, the size ratchet, the layer-direction guard and the two boot censuses). Against the run before this rebase, two start-up tests of `Tests/UI/test_console_internals_decomposition.py` failed that had passed; that file's start-up tests fail now and then on both trees, as recorded above. Two files `dev` changed in the merge, `Tests/Backup_Recovery/test_canvas_policy_worker.py` and `Tests/UI/test_console_worktree_recovery.py`, fail on this Windows machine, and fail on clean `dev` `3b7af8cd64` in the same tests (six of the seven that fail there, and the same nine). `test_optional_deps_eager_env_still_initializes_dependency_checks` fails here and on clean `dev` alike. Preflight passes except the Mermaid asset check. The journey on this head, three runs with 2 to 20% of the machine in use, all passing: README 2.51 / 2.26 / 2.46 s and edit 3.00 / 2.89 / 2.63 s in the criterion's measure.

### 2026-11-28 note (TASK-42749, owner-approved): SQLite's log files are created private on Windows

**The gap.** On Windows SQLite creates a database's write-ahead log (`-wal`), the log's index (`-shm`) and its rollback journal (`-journal`) itself, with whatever access the folder hands down. `verify_trusted_directory` accepts a folder other users may read (it refuses only folders they may write), so in such a folder the log, which holds recent database pages, was readable by other local users. A connect's preparation made an existing log private, but only at the next connect, and even that did not hold: with connection A using the database and B connected but not yet used, A's close deleted both files and B's first statement created them again readable. A repair after creation also cannot take back a handle another user opened in between. Probed on Windows 10, Python 3.12.10, SQLite 3.49.1, `dev` `2df861ec7d`, in a folder where BUILTIN\Users may read (mode 0o744): after a write the database read 0o600 and the log and index 0o644; with four threads connecting, writing and closing, the log was readable by others after 155-160 of 160 writes. POSIX is unaffected: SQLite gives these files the database's own mode there.

**The rule (owner's choice of 2026-11-28, "pre-create, no pin").** SQLite treats a zero-length log or index as absent and opens it in place (probed: same file id, still 0o600, through the switch to WAL on a new database, reads, writes and crash recovery). So a writable connect on Windows now creates a missing `-wal` and `-shm` privately, after every existing name beside the database has been checked as before, and before `sqlite3.connect` (`Utils/private_paths.py::create_private_sqlite_logs`, called from `DB/private_sqlite.py::_connect_registered_sqlite`). Nothing is created:

- when the database's folder gives others nothing (mode without group or other bits). The connect's own `verify_trusted_directory` result now carries the folder's mode (`PrivatePathResult.directory_mode`, informational, not compared), so app-made private folders pay no extra walk; a test pins that;
- beside a rollback-journal database (header bytes 18-19 not 2);
- for an empty database file on a `must_exist` connect (the TTS backup and recovery temporaries, whose checks refuse any log name);
- for read-only connects and owners that preserve a source's mode.

A name that appears between the check and the create (another connection's SQLite) is opened, checked (regular, one link, this user's) and made private; a created name is checked after it is made. Either failure refuses the connect. The seam's own switch of a backup or restore destination from WAL to DELETE and back now also creates the new log privately (`create_private_sqlite_wal`, in `_restore_destination_mode`). No existing check is removed, skipped or moved after the creation, and nothing is cached.

**What is not covered.**

- *The rollback journal.* SQLite makes a new `-journal` for every write transaction and deletes it at commit; a pre-made one serves only the first transaction after a connect. In a folder others may read, a rollback-mode database's journal (earlier content of the pages a write changes) stays readable by them while each write transaction runs.
- *One interleaving.* If the last connection that opened the log closes while another connection is connected but has not yet run a statement, SQLite deletes both files and that connection's first statement creates them readable, until the next connect. Under deliberate churn (four threads, 160 writes, two runs) this left 2-12 writes with a readable log, against 155-160 before. The owner chose not to add a pin (one statement inside connect) that closed it in the probe.
- *Read-only connects* to a WAL database still let SQLite create the two files readable (the log is empty; the index holds no page content). The next writable connect makes them private.
- *A database switched to WAL later* (a rollback-mode database whose store sets WAL on this connection) gets readable files once, until the next connect.

**What it costs.** Nothing in a folder that gives others nothing: the step itself measured 0.03 ms (median of 30) and makes no walk. In a folder that does, only when a log or index is absent: one more checked walk to the folder, a 100-byte header read and one create per missing name, 6.6 ms for both names (median of 30, Windows 10, step timed alone; whole connects on this machine ranged 84-140 ms on both trees, too noisy to show it). A new database that never switches to WAL keeps two empty private files beside it in such a folder, and so does a backup copied into a new file there; SQLite ignores them and the next connect checks them like any other names.

**Verified on Windows** (`Tests/DB/test_private_sqlite_sidecar_privacy.py`): the reproduction fails on `dev` and passes here; eleven mutations each fail a test written for them (no call at connect; no folder shortcut; no check of the held folder; no header check; empty files always treated as new; read-only connects included; no recheck of a name that appeared first; no file classification; no check after creating; no hook after the switch back to WAL; creation before the existing checks). Compared with clean `dev` test by test (JUnit reports, Windows): `Tests/DB`, `Tests/Utils` and the 78 other test files that name the log files, 4,938 tests, no outcome differs; `Tests/Architecture` and the helper packaging test, 1,533 tests, one differs and is fixed here (two owner-inventory rows for the new opens). The suite cannot see this gap on its own: its temporary folders are private, so no existing test reached the new code. Not run on Linux or macOS; the reproduction and a rollback-journal test are written to run there.

### 2026-12-16 owner decisions (TASK-47519): a raised SQLite close is retried on the same object

**The decision.** A `sqlite3.Connection.close()` that raised keeps its owner for ADR-125's guarded retry ("Actual cleanup failures retain ownership for guarded retry", ADR-125 :143). A later cleanup may call `close()` again on the same `sqlite3.Connection` object, after the same guard as the first attempt, and a close that then succeeds retires the owner. It covers two paths: the repository's live `_ExactCurrentProfileConnection` on the POSIX helper path, where the guard is the repository's revalidation of the exact store and its PASSIVE checkpoint, then the wrapper's own revalidation before it closes; and the candidate validation job's connections, below.

**Current behaviour on the live path (a description, not part of the ruling).** Where the guard fails, the owner stays retained and the close is not called again. If the first close did close the handle before it raised, the first guard to fail in the next cleanup is `connection.in_transaction`, which raises `ProgrammingError` on the closed handle (the revalidation before it sends no SQL), so cleanup stops before any checkpoint or close. A failed PASSIVE checkpoint stops a retry the same way.

**Extended to the candidate validation job, on every platform.** `_CandidateValidationJob.close` (`profile_schema.py`; "Retry only retained SQLite closes; uncertain fd numbers are never reused") retries a SQLite close that raised, reached as `repo.close()` -> `job.close()`, after the same guard as the first attempt (`check_snapshot`). That job opens its connections in-process with `connect_private_sqlite` and runs on Windows too (its `close()` has no platform gate). The owner extended the decision to it on 2026-12-16, on every platform, Windows included; its code is unchanged. The reasoning put to the owner: the retry is on the same Python connection object, and CPython clears that object's handle before it calls `sqlite3_close_v2`, so a second `close()` is a no-op and can never reach a reused handle. (`check_snapshot` cannot tell a handle that closed and then raised; the no-op is what makes that harmless.) `Tests/TTS/test_profile_repository_lifecycle.py::test_snapshot_cleanup_owner_survives_actual_repository_callers` pins it in its four candidate cases: after the raised close, each `repo.close()` calls `close()` on the same object (three calls in all), and once a close succeeds the job's snapshot is removed and its owner retired.

**Why the retry can never reach a reused handle.** Python's sqlite3 makes a second `close()` of a closed connection a no-op, and a `close()` from the wrong thread raises `ProgrammingError` and leaves the handle open and usable (probed on Python 3.12.11). A retried close of the same object therefore closes it for the first time or does nothing.

**What the never-retry rule still covers.** Phase14c's "No uncertain close is retried" (:598), phase14f's "Native close uncertainty cannot be healed by retrying a descriptor number ..." (:733-735) and the rest of phase14f keep their full force for descriptor numbers, raw Windows native handles (`_NativeExactCurrentProfileConnection` records `attempted_connections` and never closes one twice), and any close whose target could be reused. Their text is unchanged apart from a pointer to this amendment at :598 and :735; this note narrows nothing else.

**How the owner decided.** The owner chose the live path on 2026-12-16 and extended the decision to the candidate validation job the same day. The reasoning put to the owner for the live path (TASK-47519, round 1): a candidate that never retried the raised live close turned twelve helper-path tests red that pin ADR-125's retry, and in the app such a close would hold its helper, lease and one of four retained TTS permits until exit; and the no-op fact above. `Tests/TTS/test_profile_exact_native_maintenance.py::test_raised_live_close_is_retried_on_the_same_connection` pins the live retry on the same object after the same checkpoint guard, and its retirement; `test_raised_live_close_is_not_retried_when_its_guard_fails` pins that a failed checkpoint stops the retry; `test_exact_native_close_is_never_replayed` keeps the descriptor cases and the closed-then-raised live case unretried.

### 2026-12-16 owner decision (TASK-47519): a backup temp file left after a candidate-branch failure is swept by a later backup

**What happens.** Since TASK-47519 (review round 1), when the candidate validation under an outer backup job fails with a cleanup owner, repository close no longer unlinks the outer job's temp file by name, because the job still retains it as uncertain. Nothing sweeps `.backup` temp files yet, so the hidden `.<destination>.<random>.backup` file stays in the user's backup folder: one more full copy of the profile store (reference audio included, up to 512 MiB of references) per such failure.

**The decision.** On the next backup to that folder after a restart, when no process can still hold the handle, the app deletes the stale `.<name>.*.backup` temp files it created. Until then the file stays. TASK-47519 does not implement the sweep; the follow-up is TASK-47530. Out of the sweep's scope: a failed restore's `<active>.pre-restore-<ts>-*.recovery.sqlite3` copy (`profile_repository.py` :3773), which an uncertain close also keeps, in the profile's own folder; it shares its name with valid recovery points, so a sweep could not tell the two apart.

### 2026-12-17 (TASK-47530): how the backup temp sweep tells its own stale temp files apart

**What it does.** This implements the owner's decision above. On POSIX, `_worker_backup_to` calls `hold_backup_folder` (`TTS/profile_backup_sweep.py`) after it opens the destination folder's descriptor and checks its identity, and before its `mkstemp`. If the backup wins the folder's exclusive lock, it deletes its own name's stale temp files, then holds the folder shared like every other backup.

**How it knows no process can still reference a file.** Every backup takes a shared `flock` on the folder descriptor it already keeps (`descriptors["parent"]`) before its `mkstemp`, and holds it until that descriptor closes. Retirement closes the descriptor only after the temp file was renamed into place or unlinked. An uncertain operation keeps it, so the lock lasts until its process exits, and the kernel drops it then, on SIGKILL too. The sweep runs only when the backup wins a non-blocking exclusive `flock` on the same folder, so no live or retained backup in any process can hold a temp file there. `flock` belongs to the open file description, so a retained backup in the same process blocks the sweep in the same way. As a second guard, the sweep also skips any name that an in-process raw operation still records as its `temporary_path`. That covers a retained record whose own shared lock was never taken.

**Why the folder and not each temp file.** Two probes decided it. On macOS 26.5 (APFS, Python 3.12.11, SQLite 3.49.1), `flock` and `fcntl` locks on one file conflict even within one process. With the process holding a `flock` exclusive lock on a database file, SQLite's own write failed with "database is locked". A per-file lock would therefore break the backup's own SQLite on macOS. On Linux (Docker, kernel 7.0, Python 3.12.16) the two locks are independent, but closing any descriptor on a file drops every `fcntl` lock the process holds on it. That is the trap of a sweeper that opens files this process holds through SQLite. The folder lock is on a directory SQLite never locks, and the sweep never opens a temp file. A per-file lock taken after `mkstemp` would also leave a window in which another sweep could delete a file just created. The shared folder lock is taken before `mkstemp`. On both systems the probes also showed the following: a held shared lock refuses another process's exclusive one and a second descriptor's in the same process; the lock is released when its holder is SIGKILLed; `os.listdir` and `os.scandir` on the held descriptor keep it; and an exclusive lock converts to shared.

**What counts as the app's own file.** The sweep considers only direct entries of the backup's folder, listed with `os.scandir` on the held descriptor, with no recursion. A name must fully match `.<this backup's name>.`, then 8 characters from `tempfile`'s name alphabet (`[a-z0-9_]`, unchanged in CPython 3.12-3.14), then `.backup`. `lstat` through the same descriptor must show a regular file with one link, owned by the effective user. Its device and inode must not be those of the repository's active store, taken once before the scan. The store's sidecars and migration files end in `-wal`, `-shm`, `-journal`, `.lock`, `.sqlite3` or `.json`, so they can never match the name. `get_tts_profiles_db_path()` accepts any path, so the live store itself can sit in the backup folder under a temp-shaped name: before this check, a store at `backups/.snap.sqlite.abcdefgh.backup` was unlinked while open by `backup_to(backups/"snap.sqlite")`. If the store exists but cannot be stat-ed, the sweep deletes nothing (a failure, reported as below). A file that passes every check is unlinked through the held descriptor. Symlinks, directories, FIFOs, hard-linked files, files of another owner, the live store, other suffixes (`-journal` included), other backup names and names that only look like ours stay. The sweep's own name match is case-sensitive. The 8-character random part always comes from mkstemp's lower-case alphabet; the name part follows the destination's case. A case-sensitive match therefore deletes nothing the sweep did not already delete.

**A backup never publishes under a temp file's name, in any letter case.** `_validate_backup_destination` refuses a destination whose name has the temp shape for any backup name: `.`, one or more characters, `.`, 8 characters from that alphabet, `.backup` (`_ANY_TEMP_NAME` in `profile_backup_sweep.py`, built from the sweep's own pieces). The match ignores case. The refusal is `backup_failed` and names no path. Without the refusal, `backup_to(folder/".snap.sqlite.20261217.backup")` published a valid backup that a later `backup_to(folder/"snap.sqlite")` deleted, because a date fits the 8-character part. Without ignoring case, `backup_to(folder/".snap.sqlite.ABCDEFGH.backup")` passed on case-insensitive APFS while the folder held `.snap.sqlite.abcdefgh.backup`. The file system kept the existing entry's lower-case name, so the backup was published under a temp name and the next sweep deleted it. Only the refusal ignores case; the sweep's own match does not (above).

**A failed sweep.** Each entry's `lstat` and `unlink` has its own `try`. A `FileNotFoundError` means the entry went away first, and is skipped silently. Any other error is counted, and the sweep goes on to the next entry. An error outside the per-entry work, such as listing the folder, ends the sweep. One warning then reports them all: `TTS profile backup temp sweep failed; error_type=<first error's type> failures=<count>`, with no path or message (the storage-admission convention). The backup continues either way. While another backup's sweep holds the folder exclusively, this backup retries its shared lock until its own deadline, then fails with `backup_failed`.

**Time.** The sweep may spend a tenth (`_SWEEP_TIME_SHARE`) of the time the backup has left when the sweep starts, 0.5 s of the default 5 s. It reads the backup's clock every 16 entries (`_CLOCK_EVERY`) and stops once less than nine tenths of that starting time is left; the files it did not reach wait for a later backup. The backup keeps the rest. A tenth leaves the copy and its validation, the work the user asked for, almost all of the budget, and stale files cost only disk space until the next sweep. Sixteen bounds the overrun to 16 entries' work: measured on APFS, one stale file's `lstat` plus `unlink` took 64 us, and a clock read 35 ns, so the overrun is about 1 ms locally. On a network share each call adds a round trip; that was not measured.

**Limits.**

- *Windows.* Backups open no folder descriptor there, so there is no lock and no sweep. The temp file stays, as before. Nothing here was run on Windows.
- *Network mounts.* On Linux NFS and CIFS, directories have no `.flock` op. The syscall falls back to a lock that only this machine sees, so the sweep does run. A second machine backing up the same name to the same share can then lose its in-progress temp file: its backup fails, but no published backup or source data is lost. No time guard was added: the damage is one failed backup on the other machine, and a guard would hold back the owner's "sweep on next start". macOS network mounts were not verified. Where `flock` fails outright, the exclusive lock fails, so nothing is swept there, and the backup goes on without its shared lock; no process can sweep there either.
- *Another program's exclusive lock.* While another program holds an exclusive `flock` on the folder, a backup there fails with `backup_failed` at its deadline (probed on macOS: after 0.50 s on a 0.5 s budget, with no temp file created). It fails rather than proceeding without the shared lock: once that program lets go, a backup in another process could win the exclusive lock and delete this backup's live temp file.
- *Names in the hidden temp shape.* A file the user, or another program, gave exactly that hidden shape can still be swept, because a name cannot prove who created it. Only the app's own publication under such a name is refused (above). The live store is spared only by identity, and only this repository's own store: the store of another app instance with a different profile path, placed in this folder under a temp-shaped name, could be swept while that instance is not backing up there.
- *One backup name.* A temp file left for another backup name in the same folder is swept only by a later backup to that name. On a case-insensitive volume, `Snap.sqlite` and `snap.sqlite` are one file but two names here: a temp file left by a backup to one is swept only by a later backup spelled the same way.
- *Coarse.* While any backup in any process holds the folder, a retained uncertain one included, no sweep runs there. Stale files wait for a backup after that process has exited: in practice, "after a restart". A sweep that runs out of its time share also leaves the rest for a later backup.
- *Older versions.* A build from before this change takes no folder lock. Its live temp file is not protected from a newer instance that sweeps the same folder at the same moment.
- *Journals.* A `-journal` left beside a crashed run's temp file is not swept (another suffix).
- *Replaced names.* Between `lstat` and `unlink`, someone else with write access to the folder could replace the name. `unlink` never follows a symlink, so at worst a file put under our exact temp name is removed.

**Tests** (`Tests/TTS/test_profile_backup_native_maintenance.py`, through the real `backup_to`; POSIX only, skipped on Windows):

- `test_next_backup_sweeps_stale_temp_files_a_dead_run_left`.
- `test_sweep_spares_a_second_process_temp_file_until_that_process_exits[paused|retained]`: a real second process holds the file, either as a live backup stopped at its rename or as a retained uncertain close. The file survives the parent's backup while that process lives. Once the process is SIGKILLed or exits, the parent's next backup removes it.
- `test_sweep_spares_this_process_retained_temp_file[False|True]`.
- `test_sweep_never_deletes_what_the_backup_did_not_create`.
- `test_failed_sweep_publishes_and_reports_without_the_path`.
- `test_one_failing_entry_does_not_stop_the_sweep[PermissionError|FileNotFoundError]`.
- `test_sweep_spares_a_temp_shaped_file_another_user_owns` (the effective uid is patched).
- `test_sweep_stops_at_its_time_share_and_the_backup_publishes` (the remaining-time reading is patched; no big folder).
- `test_backup_refuses_a_destination_shaped_like_a_temp_file` (upper-case variants included) and `test_a_published_backup_is_never_swept_by_a_later_backup[date|upper-case over an existing lower-case entry]`.
- `test_backup_fails_rather_than_run_without_its_folder_lock`: another descriptor holds the folder exclusively; the backup fails with `backup_failed`, retains nothing, and never calls `mkstemp` there.
- `test_sweep_spares_the_live_store_at_a_temp_shaped_path` and `test_sweep_deletes_nothing_when_the_live_store_cannot_be_identified`.

### 2026-12-23 owner decision (TASK-48430): recovery mode uses the user's keyring for Replace

**The question.** TASK-34100.16.1.10 (filed on the branch of PR 4078) asked whether recovery mode may read the system keychain for Replace's safety copy. Until now the restart into recovery mode forced the null keyring, as for an isolated profile. So Replace started from the running app refused every encrypted backup with a saved server or calendar password (`credential_store_unavailable`), left Personal Context locked on a machine with a working keyring, and listed every credential the profile might hold as an omission of the safety copy. `tldw-cli recovery restore` and the recovery screen of an app that cannot start always ran with the user's keyring.

**The decision.** On 2026-12-23 the owner chose to allow it, on these terms:

- Replace restores saved passwords, always into new keychain entries. It never overwrites or deletes an existing entry (decision 8, unchanged).
- Its safety copy may also keep the current passwords (decision 8: "Capture readable affected Chatbook-owned keyring values").
- Recovery mode gains the keychain access that normal Chatbook already has, and no more. The OS may ask to unlock the keychain.
- Separately restored (isolated) profiles still get no keychain (decision 9, unchanged).

This goes further than that task's option 2, which was read-only: it includes writing the new entries for restored passwords and for the Personal Context key.

**What it means for the code.**

- Only the recovery restart changes. Its environment names no keyring of its own; it passes on what selects the user's (`PYTHON_KEYRING_BACKEND`, `KEYRING_PROPERTY_*`, the macOS keychain path, the folder of keyring's settings file, and the D-Bus session and desktop on Linux). Every other variable stays filtered, provider API keys included.
- A process that is pinned to the null keyring passes that pin on. So recovery mode started from an isolated or a portable profile has no keyring either.
- The environment of an isolated profile and of the portable relocation host still names the null keyring, whatever process starts it, and an isolated profile sets the null keyring again when it is selected.
- Chatbook keeps a server password under the profile's configuration path only when `TLDW_CONFIG_PATH` is set. The restart drops that variable, so it passes it on in the one case where the name depends on it: when it names the default configuration.
- Recovery mode now also does what normal Chatbook does with entries that a restore or a re-encryption created: a rollback removes the Personal Context account that its restore created, and deleting the last recovery copy that needs a kept account removes that account.
- Without a usable keyring nothing changes, except that the refusal says so, for a Replace and for a later rollback.
- Calendar passwords follow the same rules. This removes the keyring refusal for them too; PR 4338 fixed the other reason why a Replace that carries one stopped.

### ADR-244 mobile consolidation and recovery amendments

- **Unused default citation keys:** Export and archive reference verification share `citation_fingerprint_policy.fingerprint_bearing_rows_exist`; only a validated `default` context with zero fingerprint-bearing rows and a positively missing keyring entry may omit an unused key without provisioning one. Export reads the keyring; archive verification judges the captured rows alone, because recovery mode may have no keyring (an isolated or portable profile, or none usable).
- **Excluded `notes_sync_locks` directory:** `<user_data_dir>/notes_sync_locks` is excluded as local Notes device state only when bounded no-follow enumeration proves a private `0700` root containing exclusively empty `0600` single-link 64-hex `.lock` files; foreign, linked, or nonempty contents still block discovery.
- **Preserved builtin artwork and empty `agents.history` during canonical replacement:** Mobile canonical-copy replacement preserves unchanged installed builtin artwork (via held covering native source namespaces, never as write targets) and proven-empty default `agents.history` directories. On the empty-history replacement route, `MaintenanceSession._replacement_capture_scope` reuses its fresh `_checked_originals` `(prepared, inventory)` pair inside the 16 MiB source allowance (preserving three independent source proofs: pre-Prepared, in-scope, and post-capture). Installed-selector validation uses the held journal's verified private config copies to reconcile the new content-identical config inode across publication.
- **Thread-affine RAG SQL pools & failed group-entry custody:** `RuntimeMaintenance` retires thread-affine RAG SQLite pools on their originating threads after producer settlement (retaining failed owners until actual close/join succeeds). Failed first group-entry refusals retain invocation-owned descriptor custody and certify retirement only via successful stdlib `os.close` plus thread join.

### 2026-12-29 (TASK-66273): two processes that start together on a new profile

The first process on a new profile creates the control folder, its receipt, its marker and its registry. A second process that started in the same moment met that work half done and refused with `bootstrap_creation_unsettled`, `recovery_scope_uncertain` or `storage_admission_unavailable`. If the first process settled a folder between the second one's check and its mkdir, the second one's creation intent stayed behind and refused every later start.

- **A process waits for another one's first creation.** `startup_permission` and `admission_authority` look again while the folder looks as it does during its first creation, for at most ten seconds (`bootstrap.CREATION_WAIT_SECONDS`). Every look applies the unchanged checks.
- **Waiting repairs and removes nothing.** What is still unfinished after the wait is refused with the same reason as before, so an interrupted creation still refuses every start; it now takes up to ten seconds to say so. A process does not repeat a wait that ran out, and does not wait at all after its own creation of the folder failed: then nobody is left to finish it. A folder that holds anything other than the receipt, the marker and the `admission` folder, that lost only its marker, or that has a damaged registry file is refused at once. Damage that looks like an interrupted first creation, such as a lost `admission` folder or registry file, is refused after the wait.
- **The look at the registry holds the registry lock.** Windows cannot replace a file that another process has open. Without the lock, the look could make the first registration fail and leave its pending file behind, and that refuses every later start.
- **An intent retires when another process settled its folder.** The intent is exclusive in its parent, so a process that holds its own and then finds the folder there knows that no other creation is open in that parent. It flushes the parent and removes its own intent, never another one's.
- **`_ensure` looks for the folder before it walks the ancestors.** A folder that another process is still creating has its intent beside it, so one that was there first and passes the walk is settled.

Rejected: a lock file, because the only fixed place for it is the folder being created, where older versions refuse an unknown name.
