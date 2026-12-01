# ADR-244: Shared Console ownership and mobile agent supervision

Status: Accepted 2026-10-25 (design only; written review and corrections complete)
Date: 2026-10-25
Related Task: [TASK-39433](../tasks/task-39433%20-%20Design-shared-Console-ownership-and-mobile-agent-supervision.md)
Spec: [Shared Console ownership and mobile supervision](../../Docs/superpowers/specs/2026-10-25-shared-console-mobile-supervision-design.md)
Plan: [Shared Console mobile supervision implementation](../../Docs/superpowers/plans/2026-10-25-shared-console-mobile-supervision-implementation.md)
Supersedes: [ADR-234](234-served-mobile-companion-surface.md), its separate mobile execution/storage contract
Amends: [ADR-236](236-served-desktop-approval-relay.md), its mounted-card, browser-lifetime and Canvas-coupled relay contract
Implementation: Not started; existing production behavior remains until verified cutover

## Context

### 2026-11-23 integration amendment: retain native trace-child version 87

Native dev b31e3e9 owns ChaChaNotes version 87 for ADR337 child trace segments.
Move the unmerged mobile receipt migration to version 88, after that migration.
Retain every exact native87 catalog and its86→87 migration, compose receipts
with each lineage for87→88, and preserve subscription shared-file version stamps
and all earlier native recovery lineages. Unmerged mobile87 test artifacts remain
archived evidence, following the same policy as the earlier unmerged mobile86
artifacts. Their conflicting version number grants no native87 schema authority.
No real-profile migration is authorized by this continuation.

The operator needs to inspect and correct existing Console agents from a phone
over VPN, including individual subagents, and switch between existing chats.
Work must survive browser closure and network loss while `--serve` remains alive.
Served mode is first; native process attachment follows later.

The existing Console already supports viewless execution. `ConsoleRuntime` owns
the store/controller/bridge and accepted turns above the screen lifetime. The
current mobile service instead constructs a separate engine graph over three
databases under `user_data_dir()/mobile`. That isolates phone-created chats,
workspace bindings and run history from the normal Console. Its partial desktop
approval relay does not make those chats shared. Separately, served terminal
WebSocket teardown stops the owning AppService child.

`AgentRunsDB.reconcile_orphaned_runs` also assumes one app instance per data
directory: its default constructor sweep can mark another process's live runs as
errors. Consolidating paths without qualifying that recovery owner is unsafe.

The private control broker also disconnects on event-queue overflow, while its
relay drainer starts only on first mobile use. Applying owner-loss shutdown to
that unchanged transport would stop healthy agents after ordinary event traffic.

The storage split is an implementation divergence documented in ADR-234's
2026-10-16 amendment. It must be corrected as part of this work, not retained as
a second execution system behind an improved mobile UI.

## Decision

1. All served interfaces use canonical profile conversation, workspace and run
   stores. Remove mobile-only database selection and the separate mobile engine
   construction. Existing database responsibilities stay separate; phone-created
   chats become ordinary Console chats.
2. Keep execution in the existing Console runtime and domain owners. Retain one
   served child App/runtime per canonical profile/storage identity, containing
   that profile's open chats. A small served registry routes clients and live
   chat identities. The executing child/native process holds the OS-backed fence
   for the actual secured `agent_runs.db` resource before execution-capable opens,
   run recovery and dispatch. Profile tuples cannot partition a shared run file;
   validate aliases and safe creation identity. The parent owns routing only.
   Parent loss closes child admission and begins shutdown without releasing the
   fence until physical retirement. Native/served entry points, explicit sweeps
   and auxiliary execution writers must honor it; non-owning reads cannot sweep
   or migrate another owner's store. No new engine or scheduler is introduced.
3. Browser connections are revocable attachments. Retain the owning process and
   output drain across disconnect, and restore terminal modes (mouse, bracketed
   paste, cursor, alternate screen and sync) plus a full render on reattachment,
   without restarting the driver input thread or agent. Permit one terminal
   input/viewport attachment per Console at a time plus concurrent independent
   phone views. Stale attachments
   cannot mutate or tear down their successor. Server shutdown and explicit
   native lifecycle actions retain their cancellation boundaries.
4. Extend the existing authenticated mobile API and bounded process transport
   with runtime-owned snapshots, events and explicit commands. Control transport
   availability is independent of Canvas enablement; Canvas capabilities retain
   their existing session fences and feature revocation. Mobile view selection
   never changes the desktop active tab as an implementation shortcut.
   The served lifecycle starts private event draining before child publication
   and retains it without phone subscribers or mobile-surface use. Projection
   overflow drops/coalesces replaceable events and retains bounded reset state
   until a current snapshot reconciles affected views. It cannot close the host
   control channel, release its execution fence or trigger owner-loss shutdown.
   Native decisions and command responses/receipts retain their authority;
   genuine parent/control-channel loss still invokes bounded shutdown.
5. Commands identify the owning epoch/runtime, exact chat/session incarnation
   and applicable run/handle/round/revision. Reuse native admission, queues,
   hooks, workspace authority, permissions, decision resolution and subagent
   mailboxes. Add explicit-target seams where native active-tab operations need
   them; keep existing active-tab callers on the same underlying behavior. Phone
   Send owns immutable submitted text and checked target revisions. Extend native
   admission without capturing, clearing or invalidating on desktop drafts,
   attachments, prefill or staged RAG. Those phone composition features are not
   introduced in this release; normal committed chat context still applies.
6. Assign mutations stable command IDs and body-free receipts. Reconnection
   reconciles authoritative outcomes and a bounded snapshot/event boundary;
   it never blindly replays a mutation. Preserve unknown outcomes through owner
   loss instead of claiming exactly-once external effects. Server-issued command
   tickets bind action, target and epochs to an authenticated immutable five-minute
   monotonic submission expiry. Keep deduplication evidence for valid tickets;
   pruning never makes an expired ID executable. Retain unknown outcomes through
   review/recovery and reuse native turn/round identities where sufficient.
   Capacity pressure refuses new non-idempotent submissions without blocking
   exact-target native Stop. Ticket expiry does not cancel accepted work. Answer
   decisions once through their retained owner, including background/viewless rounds.
7. Consolidate legacy mobile data using existing maintenance/capture/recovery
   machinery with explicit coverage of legacy stores and referenced files.
   Journal source/destination identities, conflict mappings, per-DB committed
   batches and final verification. Preserve complete history, references and
   authority restrictions. Legacy source identity is physical, not implied by the
   active configuration; review ambiguous destination attribution and claim each
   source once with a receipt bound to its reviewed destination. Quarantine all
   imported automatic-work/result-delivery authority, including completed runs
   with undelivered results, until fresh native review. Preserve truthful statuses
   and delivery stamps; ordinary startup recovery and new manual turns do not
   approve imported chains. Fence writes through interruption; cut over only
   after verification. Keep originals as recovery copies; no automatic deletion
   or replay of imported pending agent work is authorized.
8. Build on the existing `/m` page, auth and static assets. Open on Chats and
   provide live transcript/decisions, main-agent controls, and direct subagent
   guidance/Stop with an always-visible target. Keep page-local navigation and
   drafts independent, make connection uncertainty visible, and queue no offline
   commands. Existing browser Library reading remains available.
9. Scope phone control first to the served runtime. Native discovery/attachment
   requires the later phase; exclusive native-or-served execution per canonical
   profile is the first release's coexistence limit. An active native owner or
   another served server prevents competing execution, while ordinary read-only
   access can continue without recovery sweeps. Never treat unregistered native
   rows as remotely controllable or infer owner death from a timeout. Existing
   dispatch recovery and maintenance admission remain separate authorities.

## Alternatives considered

| Alternative | Reason rejected |
| --- | --- |
| Keep mobile databases and add more desktop relay features | Preserves split chat/workspace identities and a second engine that can drift from native hooks, permissions and runtime behavior. |
| Point the mobile engine at the desktop DB paths | Sharing rows does not share live controllers, pending decisions, mailboxes or cancellation; duplicate runtime ownership remains. |
| Move agent execution into a new headless daemon | Viewless execution and its native owners already exist. A new daemon would expand the task and duplicate established runtime behavior. |
| Make the character-grid terminal the primary phone UI | Does not provide adequate touch navigation, reading or explicit per-worker targeting for this use case. |
| Switch desktop active tabs to implement phone commands | Races with desktop input and can apply the wrong draft, settings or command target. |
| Persist and replay every disconnected command | Can repeat uncertain sends, approvals or tool effects. Reconciliation must preserve uncertainty instead. |
| Delete legacy mobile stores or leave them indefinitely active | Deletion loses user history; leaving a normal second write path preserves the rejected design. Verified consolidation and retained recovery copies resolve both. |

## Consequences

The implementation needs served-host lifecycle/attachment handling, a shared
ownership registry, explicit-target native seams, authenticated projections and
command receipts, and a recoverable legacy consolidation. This is more than a
responsive stylesheet change. It does not replace the agent loop or invent a
second runtime state machine.

Durable mapping/receipt changes require the normal schema version increments,
executed SQL migrations, exact schema-catalog and backup/restore coverage.
Legacy mobile backup coverage must be established rather than assumed.
Consolidation cannot claim atomicity across three independent DB owners; the
journal and startup fence govern partial progress.

The operator's app authentication continues to authorize phone control; VPN
access alone grants no app permissions. Existing local-file exclusions, project
instruction consent, capture/privacy policies and tool gates remain in force.
Server/child crashes remain normal durable recovery boundaries. UI snapshots,
timeouts and persisted run rows do not prove dispatch or external effects ended.

The spec records targeted storage/runtime/API tests and real served-browser
qualification. Full-suite execution remains opt-in. Written-spec review precedes
the implementation plan and atomic implementation tasks; this ADR records the
approved design direction without claiming shipped behavior.

### Native lifecycle implementation details

Legacy source and canonical rollback are two fixed native capture partitions under
one positively qualified exclusive maintenance session. The native archive format
assigns one schema version per owner; legacy81/8/25 and canonical82/9/26 share real
owner IDs and cannot honestly share that slot. Projection derives solely from the
admitted installed inventory. Both encrypted archives bind the original source,
reviewed destination, operation and exact verification identities; no import writes
or release of the enclosing source/maintenance custody occurs between captures.
Generic mixed-version refusal remains unchanged. Empty source has a no-data proof,
never an invented source archive or legacy database.

Missing canonical ancestors and stores use empty native private siblings. Typed
intent precedes creation, exact temp inode/parent/final witnesses precede native
no-replace publication, and final observation records the same inode. Recovery may
finish only the witnessed object at exactly temp or final. Unknown pre-witness
objects and foreign replacements remain retained and refused. No name-only
adoption, overwrite or expanded caller path authority is introduced.

Credential review uses disposable native capture before actual capture intent.
It returns body-free native issues without acknowledgement or publication. Exact
separately acknowledged manual-only issue sets are immutable per partition in the
reviewed preview, preparation and capture intent. Actual capture re-exports and
checks both issue sets and captured bytes; destination confirmation never grants
credential consent. Manual-only archives are coherent but do not establish
automatic credential rollback readiness. Required missing/unreadable/unsupported
material refuses. The conservative unused-default-key rule and its shared native
predicate are specified in ADR-126; it permits no fabricated keys or records.

The private lifecycle retains source-addressed claim custody and real native owner
retirement. It provides no public import success, completion, rollback terminal or
cutover. Cold source validation keeps Chat package server exports lazy so reading
Goal models cannot bootstrap config inside recovery; explicit public service
access preserves its normal runtime and admission behavior.

### Imported Goal digest provenance and native mutation guards

[ADR-227](227-native-console-goal-runs.md) binds a Goal request to its canonical
serialized request hash. Consolidation maps only declared typed binding and
owner references and recomputes that request hash using the native serializer.
The original checkpoint fingerprint hashes the complete GoalIterationResult,
which need not remain stored. The original artifact digest also identifies the
source result review. Preserve both as historical provenance; rewriting saved
checkpoint JSON cannot reconstruct either original execution or fresh approval.
The owning import batch receipt must retain original and mapped request hashes
and original digest/identity associations together with mapped records and holds.

Exact imported Goal, chain and attempt holds prevent checkpoint acceptance,
current completion verification, result approval, provisioning, resume and
recovery/state transitions from reusing or rewriting that evidence. Guards belong
at the actual native transactional owners, including direct GoalRunsStore callers,
and at service callbacks before external effects. Pure history/evidence reads,
unrelated fresh Goals/manual work and cancellation of unheld live work remain
available. No hold-release or new result-review workflow is introduced.

Source row fingerprints encode each actual SQLite scalar with its type: NULL,
integer, real, text or BLOB. BLOB bytes use hex and real values use Python's stable
hex float representation; unknown values refuse. Native AgentRuns result columns
can contain BLOB or TEXT values with identical printed representations, despite
passing exact schema/domain validation. Metadata digests and namespace identities
keep their existing format. An old prepared source fingerprint that no longer
matches requires native recovery/fresh review; it is never relabeled or accepted
through a lossy compatibility fallback.

Explicit native Goal payload erasure remains available under ADR-227's existing
eligible-status, unsettled-root and immutable-launch trigger checks. It retains
accounting/identity tombstones, every import hold and every batch receipt. Neither
import nor automatic recovery invokes erasure. Later completed-cutover verification
must respect native erased-payload tombstones and must never restore erased bodies
from retained source archives merely to reproduce a historical receipt.

### Native imported-history file custody

Consolidation retains the registered `agents.history` owner's captured bytes at
`user_data_dir(target_config)/agent_history/imports/<destination-identity>/<source-fingerprint>`.
Both components come from the same qualified operation's selectors and encrypted
capture. Each authenticated original root has a separate stable root-ID component;
its relative topology and original framed-record IDs remain unchanged. Legacy
store discovery does not treat the canonical import namespace as legacy input.
Ordinary native recovery discovery owns and captures the imported namespace.

A separate MaintenanceSession-issued file capability binds the actual live claim,
operation, native journal, selectors, captures and fixed destination. It cannot
accept caller paths, file lists or mapper callbacks, and does not expand the three
DB targets. Typed intent, staged, observed and verified evidence precedes/records
native no-replace publication of the complete tree. Staging remains private and
pinned. Recovery accepts only the exact witnessed object at temp XOR final, with
unchanged parents, topology and bytes; unknown pre-witness objects and foreign
conflicts are retained and refused. Existing bytes are never accepted by name.

File evidence establishes custody, not a committed database batch. Later native
owner receipts must bind original root/run IDs to mapped runs/conversations and
file locations/hashes before historical lookup becomes available. Lookup must
retain native recovery admission, byte witnesses, bounded paging and original-ID
primary/subagent filtering. No global fallback, scratch activation, writable root,
permission, hook, tool grant or blind JSON/path rewriting follows. Bindings,
exclusions and change-snapshot root meaning remain historical; change tracking
continues to belong to its separate owner. Unknown associations fail complete
preflight before any database import. The private file increment supplies this
contract; the run-owner increment qualifies actual committed-receipt consumers.

The private file path reuses the existing descriptor owner through extraction,
staging, capacity/pinning, recursive flush, native publication/qualification and
artifact observation. Optional private helper custody does not change ordinary
validation or grant paths. Uncertain closes retain native exclusion and are never
retried. Pre-import canonical absence is native `unused` producer evidence;
existing trees retain ordinary complete capture coverage. The existing restore
selection handles same-operation local topology; cross-profile `agents.history`
relocation stays `owner_relocation_unverified`. Public rollback after file
publication plus committed DB batches remains the later terminal qualification.
Custody reuse retains native per-component `O_NOFOLLOW`; it does not substitute
bootstrap's trusted-system-symlink traversal. The resource owner supplies close
bookkeeping only, never an alternate pathname resolver.


### Fixed Chat/Workspace consolidation and shared selector proof

The native mobile pending owner re-observes every prepared selector's content
fingerprint and physical witnesses: source, target and the complete reviewed
candidate cohort. This proof is shared by native database admission, each native
owner transaction and history-file custody. Same-byte replacement is a changed
reviewed object. Enrollment content/namespaces alone are insufficient; no
history-only or public-wrapper guard substitutes for this owner check. Ordinary
non-mobile admission remains unchanged.

Chat/Workspace import uses fixed table/column dispositions and a pure typed
cross-owner identity/dependency plan before effects. Unused identities survive;
reuse requires native schema and authority equivalence. Colliding UUIDs may map
deterministically; numeric identities stay integers and their allocations commit
with the owning rows, exact holds and receipt. Only declared typed references
map, including actual console_trace_calls.run_id. Original file roots, binding
locators, exclusions and instruction restrictions retain their meaning without
activation, permission grants or manual-send release. Unsupported populated
families or unresolved dependencies refuse prewrite with an actionable reason.

Only Console trace maintenance/graph epoch/migration/compaction and character
search state/revision receive operational-singleton disposition: exact typed
source row digests/identity associations plus authenticated capture provenance in
the Chat receipt, with no body-bearing shadow history. Destination lease, GC,
cursor and index authority remain native; ordinary mapped inserts retain their
normal monotonic/index effects. Busy/unresolved maintenance and populated
unsupported GC marks/scopes/runs refuse; no expiry repair. Every imported exchange
must have a complete readable semantic graph, independent of the destination
migration cursor. Schema version, FTS and sqlite_sequence remain native metadata
or derived state, never source schema replay.

The installed nine-entity sync frontier uses fixed typed payload references and
native mapped hashes. Native INSERT-generated current proof remains unique;
required representable v-1 live-message proof survives, and deleted entities
retain only body-free native tombstones. Missing, ambiguous or unrepresentable
required proof refuses. Original proof digests remain capture provenance, never
receipt body copies. Source Sync profiles, grants, outbox and receipts are not
imported, and consolidation does not reconcile Sync. Configured native restore
keeps its idempotent outbox policy; qualification must cover continuation,
previous hashes, deletion privacy and zero provider/tool dispatch.

Default remains workspace-default, with its Chats placement and no imported
runtime bindings. Source activation/timestamps cannot replace desktop selection;
Default policy/content conflicts require explicit prewrite refusal rather than
silent settings merge or ensure_default_workspace repair/deletion. Named
conflicts use native casefold/suffix uniqueness and retain original names in
identity associations. Citation identity is outside the singleton exception:
only ADR126's exact unused-default predicate permits inert seed disposition.
Populated key/fingerprint/provenance requires an actually readable native mapping
or prewrite refusal; no second context, key provisioning or invented approval.

The private Chat/Workspace increment cannot claim complete import. The run-owner
increment supplies Goal/AgentRuns mappings, all-owner preflight before file
publication and the first database batch, receipt-first resume and full closure;
public terminal recovery/cutover remains separate. ADR227's historical Goal
digests and explicit removed-payload tombstones retain the rules above. Retained
captures never authorize resurrection of erased bodies. These fixed rules avoid
replaying mutable process authority or silently discarding user history; failures
require revising the specific disposition while preserving recovery copies.

### Fixed legacy-exchange preflight disposition

A-chat refuses a populated `message_exchanges` table before imported rows, exact
holds, batch receipts or history-file publication. Already-normalized
`console_trace_*` graph rows and artifact BLOBs remain in the fixed import scope.
Native `LegacyTraceMaintenance.run_batch` deletes each old exchange only
after `normalize_exchange` reports verified semantic equivalence, and its cursor
is local to that database. Copying either the raw exchange or its source cursor
cannot establish readable imported trace history. The mapper neither invokes a
second normalizer nor mutates the source.

The actionable refusal identifies the populated legacy exchange family and
requires the supported native source-normalization path, followed by a fresh
review/capture. It does not promise that a repair command exists or authorize
writes while the current consolidation operation is pending. Retirement/recovery
of that operation belongs to the terminal recovery workflow. The cost is an
explicitly blocked legacy capture until its native semantic history is ready;
the retained source and authenticated captures remain unchanged.

### Private typed Chat/Workspace planning boundary

The pure planning increment reads only authenticated fixed owner members from the
admitted source and rollback captures. It verifies the actual capture declaration,
sealed archive and member size/hash before restricted disposable SQLite validation.
Its connections and descriptors belong to the existing maintenance resource owner;
uncertain physical retirement retains staging and native exclusion. A returned
context manager alone is not proof of retirement. No caller path, connection,
factory or authority predicate substitutes for these native checks.

The plan records fixed table-and-column dispositions and typed identity domains,
including composite graph references and integer ordering. It preserves native
message metadata and checkpoint discriminators, provider continuation, normalized
trace BLOBs, generated-memory lineage/selection proofs and the nine sync frontiers.
Only declared ownership references map; opaque provider identities and historical
digests retain their meaning. Mapped generated-memory prefix proofs use the native
persisted-lineage representation. Persona and permission-profile references require
actual captured native authority equivalence, never equal names or labels.

This boundary produces immutable transformations and body-free source associations
for later native owner transactions. It produces no imported row, hold, receipt,
file publication or successful public composition. The later write increment must
revalidate destination identity reservations and commit rows, identity/provenance
associations, exact holds and receipt atomically per owner. AgentRuns retains full
all-owner preflight and Goal/run handlers; terminal recovery retains cutover. This
split makes native transformation proofs reviewable before effects, at the cost
of serial review and revalidation; it does not reduce required history/settings
coverage or turn source evidence into current execution permission.

Captured raw authority reuse keeps the fixed capture partitions. Canonical raw
material may satisfy a source Persona/profile reference only when authenticated
native owner/member provenance proves it covers that exact source reference and
destination meaning. Same selector, path, label or ID alone proves nothing;
different selectors may share one actually proved owner. Equivalence includes the
complete native effective authority: named-profile inheritance, default/global
kill policy, lifecycle and provenance. No raw policy or grant is imported.
Missing, unknown, ambiguous, changed or non-equivalent authority produces an
actionable body-free exact-reference blocker before effects, without rejecting
unrelated history or otherwise supported defaults.


### Stable native source-claim control discovery

The fixed source-addressed claim/lock declarations retain stable discovery scope
across native missing-to-created transitions, including distinct enrolled selector
aliases. Only the exact safe intentionally-excluded control objects produced by
native mobile inventory are outside discovery's automatic physical-alias grouping.
Every declaration remains in the complete scope digest; unknown, unsafe and other
recovery controls keep ordinary classification. This does not declare a shared
payload identity or change generic alias/capture policy.

Native claim contents, operation/journal/session identity, current source fingerprint
and the complete selector cohort's physical/path/ancestor/mode witnesses remain
mandatory at their existing boundaries. An excluded control row cannot authorize
adoption of a substituted claim, release old ownership, or suppress payload/shared
owner changes. Qualify actual distinct-selector encrypted capture and authenticated
SQLite reads before typed planning; this correction supplies no import, receipt,
history publication, public recovery or cutover authority.


### Authenticated fixed SQLite alias member selection

After the native control-discovery correction, distinct-selector encrypted capture
reaches the private SQLite reader with multiple native declarations for one fixed
owner file. The reader may select one deterministic logical-ID representative only
after fresh native discovery/projection and current physical identity prove the
same shared owner, and every relevant authenticated producer matches its native
logical ID, owner, status, dependencies and shared group. Every included alias must
have its exact authenticated member with equal size/hash semantics. Missing,
changed, mixed or unproved declarations refuse; owner/path/group labels alone do
not qualify a shared resource. All-native-unused declarations without payloads
retain absence and grant no shared-file authority.

This consumes the existing native capture's alias semantics; it does not widen
fixed families/paths, change complete inventory or source/cohort/claim checks, or
issue additional connections, schemas, transactions or publication authority.
Captured-SQLite custody, physical retirement and quarantine remain unchanged.


### Fixed captured Persona and permission-reference proof

The private identity/Workspace planning increment may read only the `personas`
and `mcp.permissions` raw owners already included by the canonical capture
partition. The actual live captured-mobile, maintenance, source-claim, operation,
selector and capture-cohort objects issue this fixed read/proof scope. No caller
path, connection, callback, predicate or asserted shared/authenticated flag
confers authority; no raw owner is added to the legacy capture partition.

Before returning immutable private reference evidence, the scope authenticates
the exact producer/member/schema/bytes and requalifies source and destination
owner coverage, physical identity and current native generation/root-binding/
activation provenance under maintained exclusion. A same-selector or shared-owner
match still requires that complete proof. Equal paths, labels, IDs or logical
scope digests alone are insufficient. Retained backups/history and inactive or
unreviewed generations are recovery evidence, never active permission policy.

Use installed pure Persona/MCP validation and resolution, including inherited
defaults, global kill policy, lifecycle and provenance. A policy digest alone
does not represent full effective authority. A necessary narrow read-only native
gate must preserve the existing execution gate and its error/default behavior.
Do not instantiate/load/repair authority stores or borrow execution admission
and ambient effective-profile state to inspect the captured material. Missing,
unknown, mismatched or unprovable dependencies yield body-free exact-reference
prewrite blockers while unrelated supported history/defaults remain supported.

The scope reuses admitted archive/custody primitives with strict nofollow checks,
actual retained pins, bounded bytes and sticky uncertain retirement. New reached
acquisition/read/substitution/retirement boundaries require actual native proof,
including captured shared-owner and active-generation positives and absent,
mismatched, inherited-policy and lifecycle negatives. Bodies remain private and
out of logs, receipts and public plan metadata. This grants no policy activation,
raw-policy import, key provisioning, owner write, hold, receipt or publication.

This finite seam supplies an already-required proof that the SQLite-only reader
cannot express. It does not replace the complete fixed table/column manifest,
typed identity reservations or Workspace transformation plan; C/T/S remain
required pending handlers and the integrated plan is reviewed before owner writes.
If native proof cannot be retained, the dependency remains refusing; qualification
may require a narrow correction or serial extraction before the plan completes.


### Workspace backfill frontier and audit payload disposition

The installed `workspace_agent_backfill` assistant_defaults key is a database-wide
completion frontier. Preserve its exact source row/state as typed historical
capture provenance, while retaining canonical marker rows and pending work. Do
not import the source marker, coerce explicit-none flags, provision raw authority
records, or add a per-workspace lifecycle. Preserve source default/null/archive
flags. For imported named, nonarchived rows with NULL defaults and explicit_none
false, differing source/canonical completion booleans refuse before effects with
an exact-workspace blocker. Matching states preserve native eligibility. Default,
archived, explicit-none and already-referenced rows are exempt; marker mismatch
alone cannot block them. Unknown populated source marker keys refuse explicitly.
Later owner-write/recovery qualification must verify actual post-import startup
and no accidental authority creation; a pure plan proves no startup effect.

Workspace handoff audit rows support their fixed fields and typed audit/workspace
identities only when manifest_json is a valid empty object, retaining the original
text and original/mapped identity association. Nonempty, invalid or unknown
manifests refuse with the exact audit/workspace reference before effects. The
installed schema supplies no versioned manifest reference grammar; no guessed
recursive rewrite, silent drop or invented grammar is safe. This narrow refusal
leaves ordinary supported Workspace and unrelated history semantics intact.

These dispositions preserve both databases' intent without replaying a global
completion marker or pretending opaque audit references are understood. Some
legacy rows consequently require a supported explicit default choice, matching
native completion state or a separately reviewed manifest grammar before import.
Originals and captures remain intact when preflight refuses.


### Typed identity and ordering reservations

Unused genuine identities survive. Global memory-selection and fleet sequence
positions are ordered domains, separate from stable selection/message identities:
allocate their complete source order deterministically against destination
occupancy/native frontiers rather than preserving an unused position that would
reverse history after a lower collision. Keep original/mapped position
associations; C/S may rewrite only proved typed references. Do not infer relative
chronology between profiles. Per-parent/per-segment ordinals remain local to
their mapped owners and are never shifted as a global sequence. Unrepresentable
ordering or relationships refuse with the exact source association.

Native validators govern every identity's format/version. Deterministic collision
identities must satisfy those actual validators; a blanket UUIDv5 transformation
is invalid where the native record requires UUIDv4. Ordinary integer identities
remain integers; no ID-looking strings or arbitrary JSON values are rewritten.


### Fixed I/C/T/S native family ownership (2026-10-26)

Ruling: Set finite family ownership from the approved Console-history/dependency scope, not the retired draft's zero-row blockers or a generic whole-library merger. I supplies explicit literal table/column dispositions and typed domains; C owns required Chat history/context/settings and its native dependent content: the nine frontier entities' actual rows (messages, conversations, notes, character_cards, keywords, keyword_collections, chat_dictionaries, world_books, world_book_entries), their typed note/folder/keyword/collection/link and character/world-book/dictionary/conversation associations needed for native closure, Console response-rule revisions/bindings and their actual typed supporting records, and Canvas documents/revisions plus declared message/Canvas provenance. Preserve native body/version/deletion/restriction semantics; no arbitrary extension/body-string ID rewriting. C also owns typed logical assistant/Buddy/visual associations when required by chat/settings; physical asset reuse/closure must be actually proved through existing admitted captured native owners, otherwise an exact missing/unprovable dependency refuses before effects. This does not authorize I to widen raw capture/read owners or invent an asset publisher. Any concrete missing native file/proof seam is routed before implementation. T retains complete normalized trace/composite/BLOB and citation semantics; S retains nine native sync-frontier/proof transformation and integrated qualification, consuming C's actual entity maps. A-runs retains actual run/Goal handlers and ALL-owner preflight/closure. Mark these C/T/S families pending/refusing until implemented; absence of their current handler is not permanent unsupported status.

Standalone non-Console study/learning and visual/asset-library families without a supported Console dependency handler may have explicit unsupported-populated dispositions in this release, with exact family/record blockers and originals retained. Source Sync profiles/grants/routing/control/cursor/outbox/activation/reconciliation state remains non-importable; this includes Notes publication/organization sync intents/checkpoints/adoption/frontiers whose replay changes external dataset authority. Populated unsupported protocol/control/receipt families refuse explicitly rather than being silently omitted, replayed or treated as disposable caches. Ordinary Notes content/organization needed by the nine entity graph is C data, distinct from those Sync protocol obligations. Existing narrowly enumerated native derived/seed/singleton exceptions remain exact; no prefix/count/FK-only rule can classify a table or convert an unknown producer into a seed. A known inert installed seed must use an exact native predicate; every other populated unknown family refuses. If one allegedly standalone/unsupported record is required by an imported chat's native context, surface the exact dependency; do not relabel a required chat setting unsupported to avoid its handler. C may route further concrete native semantics, but no generic recursive copy or blanket library expansion is authorized.

Reason: spec7.3/7.6 requires conversations/settings and dependent records for readable history, explicitly permits unknown populated preflight refusal, and the native nine-entity frontier at ChaChaNotes_DB21514–21566 includes notes/character/organization/dictionary/lore rows. Hydration722 uses real character identity, dispatch checkpoints60 use typed note/media scope and message metadata declares Canvas origin; these are required dependencies, while Notes publication/org sync tables carry external routing, immutable requests and authority frontiers. Cost if wrong: a newly discovered Console dependency needs a narrowly reviewed handler/file-proof path or a conservative exact-reference blocker, and C may need a source-grounded internal split; standalone library/Sync-protocol sources may remain blocked. No required chat data is silently dropped, source authority replayed or public cutover permitted before complete closure.


### Fixed captured schema catalog for I (2026-10-26)

The private native `_CapturedSQLite.schema_catalog()` may return immutable exact table/column tuples from its already admitted, schema-validated fixed family connections. It accepts no SQL, path, table, predicate or reader callback. Verify the actual retained pin and live captured/session/operation scope before and after each family metadata batch, and retain the existing SQLite/resource limits, custody and native control checks. This supplies I's literal manifest only; it adds no data/owner authority or capture coverage.

The reached full-manifest test (`task-8-c2-i-manifest-green-output.txt`) failed `sqlite_resource_limit` at `mobile_captured_sqlite.page` after 81.47 seconds while repeating metadata reads for 230 literal source/canonical table definitions. Batching only native schema metadata replaces those redundant page calls without extending timeouts or falling back to broader data reads. Actual catalog equality, unknown column/schema refusal and connected custody qualification remain required. If incorrect, correct this narrow method and requalify before I review.


### Evals retained metadata during owned mobile capture (2026-10-26)


Ruling: Fix the reproduced Evals retained-definition passive-read boundary narrowly within current I before claiming restored-generation proof. Reuse the existing native _mobile_discovery_pending admission predicate for the exact actual _DiscoveryScope/MaintenanceSession/journal/prepared selector+namespace cohort, only for the current operation's recovery_pending case; no new token, caller assertion or ordinary execution admission. Root read _retained_definition_paths358–360, its subsequent binding/committed-or-rolled-back receipt/activation/manifest/root validation, bootstrap.startup_permission501–542 and _mobile_discovery_pending662–688. The native pending fence must continue refusing ordinary startup, eval execution, unrelated/foreign/stale discovery and recovery_scope_uncertain; every existing paired-generation, selector/root binding, receipt/plan/manifest/hash/retained-original check must still run unchanged. No adapter filtering, inventing empty definitions, skipping issues/activation, configuration reassignment or broad bootstrap permission change. The existing helper can observe its native data through this positively issued maintenance read exactly as other passive generation owners do. Qualify the actual restored/MCP-reviewed capture then raw proof, and wrong/no/foreign scope/selector/namespace/pending-state negatives plus targeted ordinary Evals retained/rollback discovery controls. No whole-suite or generic control-custody retrofit; inherited control-reader lifetime remains explicitly unqualified, while all new I resources retain positive custody. Snapshot/amend ADR policy before this Evals branch's code/tests, accurately listing existing dirty I files; keep I BASEb062 and complete I review range. Reason: real complete preflight succeeds, then the same operation's own pending revalidation fails before I on a read-only retained metadata adapter; existing native mobile discovery already supplies the exact bound passive exception without granting startup or eval authority. Cost if wrong: the narrow Evals discovery branch needs correction/requalification and restored-generation sources remain blocked before import; no broader execution, capture owner or source mutation is authorized.


### Captured Evals isolated descriptor verification

The Evals passive discovery path may read the same verified isolated-profile descriptor during its own native mobile recovery_pending operation. Factor the existing committed association, journal receipt, catalog identity/digest, activation-owner, prepared mapping and root-coverage checks once. The ordinary launch-state/descriptor entry and all launch, selection and requirements consumers retain their startup-permission gate and refusal behavior. A separate private Evals metadata entry may pass only the actual native current-mobile discovery/session/journal/selector/namespace predicate; it accepts no bypass flag or callback and does not grant execution. All descriptor validation remains mandatory, including exact selected config/profile/control and paired witness. Missing, foreign or retired scopes, mismatches and recovery_scope_uncertain refuse.

This corrects a second reached boundary after the first Evals pending gate: its shared isolated descriptor also enforced startup admission during passive capture. The alternative of weakening the shared launch gate is rejected because it would admit ordinary profile consumers. Qualify unwrapped restored/MCP-reviewed capture and raw reference proof, ordinary launch/requirements refusal under pending, and focused profile/catalog/retained controls. Existing inherited internal control-reader custody remains independently unqualified.


### Native note-link token relocation during private consolidation

The captured Note identity map may relocate only the identity capture group of
the installed `ChaChaNotes_DB._NOTE_LINK_TARGET_RE` grammar in `notes.content`.
Preserve the surrounding `(note://...)` syntax, visible link text and all other
body bytes exactly. Process every occurrence, including repeated links and
self-links; native backlink extraction excludes self-links from its edges, not
from the body's identity tokens. An unknown or unproved target, or a token that
cannot retain the native grammar, produces an exact body-free source/dependency
blocker before effects. Never guess a canonical match, replace arbitrary prose
or recursively rewrite extension JSON.

This is necessary because native `replace_note_links` regenerates `note_links`
from the note body on every write. Mapping only the relational edges would
silently revert their meaning on the next save. Validate the mapped body through
the installed extractor, native write and backlink reader, including collisions,
repeated/self/deleted notes and unchanged non-reference text. Later native sync
proof construction uses that actual relocated body, while source capture retains
the original body/digest association without a body-bearing receipt shadow or
replaying source Sync authority. A failed proof blocks writes; originals remain
retained.

Contemporary state at this amendment: released HEAD
`d74175b0fd319aef9d17f94d697bbbfd7fdf0895` already contains the private captured
SQLite reader, literal table manifest, typed identity reservations, Workspace
planning and captured Persona/MCP reference proof. No content-graph production
module or tests exist yet; only the private field-ownership matrix and initial
source-boundary handoff were written. Existing controller TASK-36766 metadata
remains outside this amendment. This records current policy before its new code
and tests; it does not reconstruct earlier A-files or hook chronology.


### Historical Notes locators in captured content planning

Retire only the legacy Notes `file_path_on_disk`/`sync_root_folder` presence
query from `_inspect_store`'s external-reference check. Those fields accompany
the complete DB note body and preserve historical locators, sync hashes and
state; their presence alone proves neither missing body bytes nor activated
file authority. Preserve all their values in the private content plan without
filesystem probes, external reads/copies, hash falsification, activation or
Sync protocol replay. Keep the external-reference default, dictionary and
visual-asset queries, and every preview count/fingerprint/schema/physical,
capture and claim check. Populated unsupported source protocol obligations
continue to refuse through the fixed manifest.

The actual preview currently refuses before preparation and encrypted capture
for this historical-field case. Qualify the real preview → native preparation →
encrypted capture → content-preservation path with unchanged profile bytes,
modes and journal events during planning. Do not simulate admission by changing
a fixture guard. Native `notes_sync_legacy.snapshot_legacy_notes_sync` performs
metadata/identity/freshness probes and creates PAUSED roots, CANDIDATE bindings
and pending-review plans; explicit fresh review/activation remains necessary.
Later startup qualification must separately exercise the marker-absent native
migrator and canonical cutover-marker semantics. Pure content planning does not
prove startup behavior or grant filesystem access. A genuinely unrepresentable
dependency still blocks before writes with its exact source identity.

Contemporary state: HEAD `0faa12dc91` already records native note-token policy.
Uncommitted partial `mobile_content_graph.py`, its captured-reader entry point,
`test_mobile_content_graph.py` and a test-only native seed callback now exist.
Two captured Note token tests passed; two native core tests reached missing
entity/uniqueness behavior. Earlier NOT NULL/attachment-guard fixture failures
are not product RED evidence. The historical Notes fixture reaches the actual
pre-capture presence refusal. This amendment precedes changing that guard; it
does not describe the current partial content handler as complete. Original
`d74175b0fd319aef9d17f94d697bbbfd7fdf0895` review base and all subsequent private
plan/integrated/write gates remain in force. Controller TASK-36766 metadata is
outside this amendment, and historical hook limitations remain unchanged.


### Imported response-rule history retains native execution restrictions

The private source-to-canonical projection follows
`DB/recovery_response_rules.prepare_imported_rules` and ADR-232 decision 10:
source enabled bindings become disabled with `binding_revision + 1`; disabled
and excluded bindings keep their state and revision. Source pending assessments
become cancelled in both relational state and the closed assessment JSON state
field, using the native canonical JSON encoding. Completed, cancelled and stale
assessments retain their state. This is an import; the exact local rollback
exception does not apply. Preserve authenticated original rows separately and
retain typed original-to-mapped associations and historical RuleSource fields,
including effective digests. Known conversation/message/branch references map
through their authenticated domains. Unproved global profile namespaces still
produce exact dependency blockers; historical strings never activate a scope.

Do not invoke the mutating native preparation helper against captured source or
canonical owners, change canonical/rollback rows, execute checks or repairs,
create receipts, or invent fresh authority/digests. Inconsistent native records
produce body-free source blockers. Qualify this pure projection with one native
import-restriction comparison in a disposable test owner and unchanged source
and canonical snapshots. This clarifies earlier broad state-preservation prose:
historical originals stay exact; imported execution-bearing states obey the
installed restriction. If wrong, correct and requalify this finite projection
before writes while retained originals remain untouched.

Contemporary state at HEAD `63ea05de48`: dirty C1 core/Note/message graph and
Canvas modules, captured-reader entry, narrow Notes preview guard change,
native fixture extension and three C1 test modules already exist. The rule
module now implements independent revision/validation/fixture/draft mapping;
binding and assessment restriction projection has not been written. Actual
rule RED reached missing validation rows/global-scope blocker in 111.98s after
native capture; Canvas native import/read consumers are still pending. The
earlier malformed Canvas fixtures failed native guards and are not product RED.
This snapshot precedes restriction-projection code and test changes. The exact
C review BASE `d74175b0fd319aef9d17f94d697bbbfd7fdf0895`, full integrated gate,
controller-only TASK-36766 metadata, and historical hook limitations are retained.


### Captured normalized trace reconstruction and historical locators

Private trace planning invokes native read-only reconstruction on the existing
retained immutable source and canonical Chat connections. Its internal transaction
adapter yields real cursors without BEGIN/COMMIT, authorizer relaxation or a new
reader role. No caller SQL, path, connection, cursor, factory or callback escapes.
Every retained member keeps its pre/post custody, named-object, hash, resource,
scope, claim, journal and cancellation checks and original limits. Bounded,
recursively immutable results bind the actual manifests and exact message/trace
inputs; neither record construction nor sample tests establishes readability.

Mapped preservation requires a closed field-specific isomorphism over every native
reader input: graph incidence, ordering and lineage; selected message fields and
sidecars; revisions and retired locators; frozen policies, bindings and masks;
headers and their declared structural metadata; exact artifact bytes and digests.
Native verification, omission, sanitizer-unavailable and uncertainty results retain
their original associations and cannot be upgraded. Uncovered or changed semantic
inputs refuse before effects. Disposable mapped native consumer tests qualify the
transformation independently; they provide no per-input capture or authority proof.
There is no production mapped SQL sink or staging writer. Later owning writes must
still establish legal native lifecycle and trigger ordering.

Message and conversation identity reservations also cover historical locators in
actual semantic-revision source_message_id/source_conversation_id fields. A live
identity and all its historical revisions share one reservation. Allocation checks
canonical live and historical occupancy plus every source/reserved target, rejects
ambiguous source ownership, and preserves predecessor, sequence and uniqueness
relations. A retired live_message_id remains NULL with its original retirement
stamp; no message, conversation, content or live authority is invented. Historical
materialized-envelope BLOBs retain their bytes and audit identities. Only declared
structural header references map; matching text inside content is not a reference.

The retained scope may invoke native citation context, shared no-fingerprint-history
and local-authority validators. Their bounded immutable result states the captured
context and SQL invariant only. It does not prove credential UNUSED status, backend
or key availability, readable fingerprints, namespace equivalence, or permission to
adopt canonical identity. Credential coverage and actual source/canonical namespace
and readability proof remain separate requirements. Missing proof produces exact
dependency blockers; canonical identity is never overwritten, keys are not
provisioned, and C-owned authority slots are discharged only with their full proof.

These constraints avoid a second production reconstruction database while requiring
complete input closure. An omitted native dependency could change history or expose
content, and a mistaken historical identity or key assumption could misattribute
ownership; any such gap must therefore refuse before effects. Plans remain private
and noninsertable pending integrated, run-owner and owning-write qualification.


### Opaque trace grouping and normalized legacy reconstruction

A normalized call's whole nonempty run_id is an opaque historical grouping
identity, separate from AgentRuns execution ownership. Runtime UUIDs, paired
runtime tags and already-normalized legacy tags share this native string grammar;
no colon parsing or textual equality creates an execution reference. Each source
group receives one deterministic reservation against canonical groups and every
source/reserved target, preserving call_sequence and typed original/mapped history.
Explicit AgentRuns dependencies retain their separate owner domain.

The fixed retained-connection reader also invokes the native LegacyTraceNormalizer
read_calls consumer for already-normalized legacy_snapshot calls. It uses the same
immutable native cursors, custody checks and original resource budgets, without
normalization, batch state, migrations or writes. Closed-input proof covers all
legacy metadata/request/response artifacts with exact bytes and native omissions,
uncertainty, verification, legacy_snapshot provenance and recorded_call_only
chronology. Historical metadata run_tag remains exact audit data inside its BLOB.

Original and mapped raw reader order remain auditable. Group reservations may change
lexical cross-group iteration without inventing cross-group chronology. Recorded
timestamps, within-group sequence, native lineage/event order and actual
ConsoleTraceProjection selection must survive mapping. Native semantic-key,
selection, ordering, tie and duplicate controls must establish that remapped groups
or call identities lose or merge no captures. Originally unavailable or uncertain
history remains so. A concrete collision that cannot preserve consumer behavior
with this fixed map and exact bytes produces an exact prewrite conflict; it does
not license a generic remapper, BLOB rewriting or invented chronology.

This prevents trace grouping from acquiring execution authority and prevents silent
history loss through viewer deduplication. It grants no source mutation,
insertability, normalization permission or later lifecycle-trigger bypass.


### Captured local-character association projection

A nonNULL C-owned local-character authority association may map from the captured
source default namespace to the captured canonical default namespace only with
native per-input ownership proof and the complete accepted C conversation/card map.
The fixed retained adapter obtains local authority through the native context
validator and invokes CharacterConversationSearchRepository against the actual
joined conversation and card. Its resolved-row predicate is necessary but not
sufficient: caller restrictions for local runtime, character kind, canonical decimal
assistant identity, captured authority, live joined card and conversation visibility
and deletion must also hold, with exact row provenance.

The mapped association uses the accepted mapped conversation/card/reservation and
canonical native context; it never substitutes a similarly named or occupied
canonical card. The same native predicate and complete caller filters qualify the
mapped inputs. Independent actual original and mapped native transcript-preview and
revalidation controls must cover distinct contexts, occupied card-ID remapping, and
foreign, unresolved, missing, deleted and explicit-None cases. Disposable mapped
consumers qualify the transformation; they do not create source authority.

Ownership and present UI eligibility remain distinct. Provably owned inactive
history retains its exact deletion and visibility state; two false predicates do
not prove foreign, missing or ambiguous ownership. Any unproved association keeps
an exact body-free per-conversation blocker and original provenance. Explicit None
stays None; remote and persona identities never enter this local-character rule.
Canonical local identity is unchanged. Citation profiles, fingerprint keys,
permissions and filesystem bindings retain their separate proof obligations.

This finite projection prevents a foreign or unavailable character chat from
becoming another character's live chat. No generic adapter, caller cursor or SQL,
indexing, repair, key provisioning, capture widening, owning write or authority
activation is granted; every existing retained-scope fence and resource limit
continues to apply.


### Preconstruction bounds for captured native trace reads

The captured trace operation owns one nonrenewable aggregate 16 MiB budget for
inputs, proof and native materialization. One fixed private budget object propagates
explicitly through its actual native reader, service, semantic projection and legacy
read paths. Optional private parameters default to None so ordinary native consumers
retain their existing behavior; no product option, caller callback, generic factory,
global state, cache, per-call allowance or budget renewal is introduced.

Budget reservations precede decoding, cloning, concatenation and repeated-reference
materialization, and every list, dictionary and result accumulation. Coverage includes
header components, semantic envelopes and batches, continuations, thinking, media and
base64, system composition, legacy messages and call tuples. A bounded raw value may
be inspected; charging an already completed unbounded reconstruction is insufficient.
Nested consumers receive the identical shared object and cannot silently use an
unbudgeted path.

A distinct body-free exhaustion exception propagates as a resource refusal. Native
reconstruction-unavailable handling, sanitizers and uncertainty conversion never
swallow it or represent exhausted resources as uncertain historical content. Existing
custody, context, schema, authorizer, cancellation, deadline and step restrictions
remain independent and unchanged. Fixed trace tuple acquisition uses actual retained
cursors in batches no larger than 1000, with full installed metadata and all six
members' complete pre/post checks; there is no general reader or mapped SQL writer.

Repeated-reference and pre-decode refusal controls must exercise the real captured
entry. Bounded complete, partial and normalized legacy output and ordinary unbudgeted
native callers require focused preservation controls. A missed nested path risks
excess allocation; overcharging or catching exhaustion risks false historical loss.
These are implementation qualification requirements, never new import authority.

A separate incidence-size preflight was considered and rejected: it would duplicate
native projection semantics without a complete faithful bound for JSON, base64,
masks, sanitizer and legacy expansion. The shared explicit native allowance keeps
those reservations beside the operations that allocate the representations.

### Retired world-book entry identity occupancy

The existing integer `world_book_entry` identity domain includes live rows and
native hard-delete proofs from the fixed captured `sync_log` table in both source
and canonical partitions. A qualifying proof has the exact native entity,
operation, version and body-free `{id, world_book_id}` payload. Its IDs obey
SQLite integer grammar and `entity_id` equals the native text cast of `id`;
booleans, coercions and fabricated positive-only constraints are invalid.

One native identity reserves once, including when a retained tombstone shares a
live identity. Allocation excludes canonical retired identities as well as live,
source and newly reserved targets under the existing signed-integer bounds.
Each original proof retains its parent association and authenticated provenance;
its `world_book_id` must resolve through the existing typed parent map or yield
an exact dependency refusal. Malformed, body-bearing or ambiguous required proofs
refuse before effects.

A historical reservation creates no live entry, parent, body or authority and
does not prove frontier completeness. Native retention and unique INSERT current
proof remain unchanged. The fixed captured read interface is sufficient; no new
SQL, reader, capture or callback capability is introduced. Pure plans remain
noninsertable until their integrated and native owning gates are qualified.

This union is necessary because native hard-delete retention keeps deletion
proofs after their entry rows disappear. Reserving only live IDs could associate
an imported deletion with a different canonical entry. Actual native deletion,
body privacy, retired/live collision, parent closure and no-effects retirement
checks qualify this rule; payload samples alone do not.

### Shared trace and sync proof materialization allowance

The fixed S composition owns one existing 16 MiB trace-read allowance. Its
private call into T passes that same object; subsequent fixed sync input,
JSON/proof, serialization and result construction consume its remaining
allowance. Standalone T with no supplied private allowance still creates its
original one. Captured public entry points take no arguments and return only
immutable proof values, never the mutable allowance.

New sync raw-row aggregation, decoding, cloning, serialization and repeated
reference expansion reserve before construction. A bounded raw page does not
permit an uncharged aggregate. Exhaustion propagates as the existing distinct
body-free resource refusal, never as uncertain or unavailable content. There is
no second allowance, reset, cache, larger cap or unbudgeted fallback.

This bounds the T and S representation work receiving the allowance; it does
not measure Python heap or retroactively bound existing R/I/C allocations.
Native six-member custody, scope, claim, journal, schema, cancellation, deadline,
step and authorizer checks remain unchanged. Actual composed predecode and
repeated-reference boundaries, standalone T behavior and no-effects retirement
must be qualified with the real allowance. A smaller injected limit is not
capacity evidence. This prevents disconnected proof phases from expanding the
same operation outside its existing bound without introducing a new reader or
capability.

### Exact pre-feature AgentRuns source24 compatibility

Fixed captured consolidation admits only native-validated legacy Chat81,
Workspace8 and AgentRuns24 or25; canonical AgentRuns26 is unchanged. The actual
authenticated owner declaration and observed installed catalog version must agree.
Source24 bytes, schema and version remain intact: no execution constructor,
migration, repair or synthesized25 catalog is permitted.

The sole version-bound table absence is `console_command_receipts` in an actual
legacy runs24 member authenticated by the active captured scope and validated
against its complete installed native catalog. Fixed manifest coverage accounts
for that absence, and typed identity/history occupancy may consume it as absent.
No table, row or proof is fabricated. Physical schema metadata remains exact and
public fixed `page()` still refuses nonexistent tables. Runs25 receipts remain
real A-runs-owned history. A missing25 table, unexpected24 table, declared/observed
version disagreement, unknown shape/type or arbitrary read error must refuse.
Whole optional-member absence remains a separate existing rule.

All six member pins, hashes, names, ancestors, schema, session, claim, journal,
authorizer, cancellation, deadline, step/resource and physical-retirement fences
remain. There is no new reader, capture owner, SQL role, callback, factory, cache,
allowance, reset or cap change. Plans remain noninsertable. Qualification must
exercise actual native81/8/24 preview, preparation, encrypted capture, identity
and complete integrated planning, exact absence/version negatives, unchanged25/26
controls, unchanged source/canonical/journal state and physical retirement before
any owning write or public cutover is released.


### Fixed runtime-owner and command historical facts

The source automatic-work runtime-owner singleton is immutable historical
provenance only. Canonical runtime authority or its absence remains unchanged.
Reservation/attempt owner IDs and chain clock-owner, monotonic, wall-clock and
accounting anchors retain their original historical meaning. Equal owner strings
do not discharge exact imported holds or existing native guards.

Source25 command receipts retain all twelve original recorded fields, validated
with the native decoder. Original epoch, Console target, fingerprint, status,
reason, timestamps and native ID are historical facts. Shape validation cannot
authenticate the unavailable HMAC key or monotonic execution context. Separate
mapped associations cover only proved persistent native ownership references;
session, incarnation, handle, epoch and unproved turn/native-ID strings stay
opaque. Source24's authenticated receipt-table absence remains distinct.

Each historical receipt carries an exact unresolved passive-history/retention
duty. The later owning writer must qualify bounded complete retention and reads
outside live command capacity, control observation, invalidation, pruning and
dispatch. This pure disposition creates no storage schema, hold type, release
workflow or native consumer, and never copies these facts into the active table.

### One bounded pure Run/Goal preflight composition

A fixed no-argument runs_preflight() on the actual issued captured SQLite scope
owns one existing 16 MiB _TraceReadBudget. A private optional _read_budget argument
passes that same object through integrated planning and its existing Sync/Trace
chain; the same remaining allowance covers every newly introduced Run/Goal,
operational fact, history proof, identity-domain and closure representation.
Reserve before raw accumulation, decoding/model construction, clones, indexes,
repeated references, serialization and retained result containers. Public
no-argument integrated planning and standalone default-None behavior remain.

The immutable output binds the actual source fingerprint, capture manifests and
original/typed mapped identities and carries unresolved native duties. It is
unconditionally noninsertable even when pending tuples are replaced. No mutable
allowance, caller plan, SQL/path, factory, callback, cached verdict or authority
predicate is accepted. Existing six-member qualification and scope, claim,
journal, schema, pin, hash, name, ancestor, authorizer, cancellation, deadline,
step and physical retirement fences remain, with a final complete native recheck.

This bounds new composed representations, not total Python heap or pre-existing
R/I/C allocations. Resource exhaustion propagates as the distinct body-free
_TraceReadLimit; no phase gets a new allowance or omitted fields. Archive/history
limits remain independent. This API creates no new history-reader/capture role,
execution owner, publication or write authority.


### Pure captured agents.history qualification

The actual issued captured SQLite/Run-preflight operation may qualify only its
own authenticated source agents.history partition and sealed archive. Reuse the
native history _members inventory/root/topology proof and archive reader's
_regular, _central_preflight, _local_ranges, _member_chunks and verify_sealed
primitives under the same existing custody. Preserve full member size, SHA/CRC,
producer/topology and sealed-archive qualification before and after consumption.
The existing archive/member limits and cancellation remain independent.

The same remaining preflight representation allowance pays before new metadata,
bytes, native framing decode, models, associations and retained proof containers.
Return immutable original root/run/member/size/digest facts and separately proved
mapped associations. Accept no caller paths, selectors, manifests, streams,
callbacks or independent history capability. Saved plans do not carry authority.

Native frames require complete byte association to actual source Run parentage
and native root semantics. A filename, header kind, equal ID or digest alone is
insufficient; the native parser's skipped torn/unframed/trailing bytes cannot be
claimed as complete ownership. Preserve raw bytes, original frame IDs and partial
or uncertain state. Unknown or foreign ownership, missing members and incomplete
association cause exact body-free blockers. This adds no other physical/Git/Goal
evidence owner and never relocates shadow Git metadata or core.worktree.

No history publication, journal event, imported hold/receipt, source write or
runtime/scratch/tool grant occurs. Existing HistoryFiles read_member still needs
published verified state, SQLite/history scopes stay mutually exclusive, and
runtime history needs later committed native receipts. All six native members,
actual scope/claim/journal/selector/resource fences and final rechecks remain;
uncertain retirement retains native exclusion.


### Retained change-note snapshot locators and allocator admission (R103)

The outer pure Run preflight extends the existing integer snapshot domain with
retained non-NULL note locators from both captured partitions. Native integer
bounds, live snapshot and note run/root ownership, canonical historical occupancy
and every previously reserved target constrain the extension. Existing I/S and
Workspace proofs and reservations remain exact; a conflicting base target is
refused. Missing snapshots remain missing, with original/mapped per-note
provenance and unchanged excerpts, line text and delivery state. No synthetic row
or NULL replacement repairs history.

The fixed native `runs.sqlite_sequence` entry for `change_snapshots` supplies
source/canonical allocator provenance. Its source value is never copied. The pure
result records the required mapped frontier and an unresolved native allocator
admission duty, atomic with eventual owning rows/maps/receipts, so a future INSERT
cannot attach an old note to a new snapshot. Unproved frontiers and int64
exhaustion refuse. This authorizes no sequence mutation, new capture/read role or
writer. Full diff/revert still requires actual Git bytes or its exact pending
physical consumer duty; native self-contained note history survives pruning.


### Fixed pure-history selector parsing under the same allowance (R104)

Only the actual active captured SQLite history operation may read its own source
selector through the exact preview provenance. Preserve native selector admission:
owned regular file, pinned nofollow parent/name, original ancestors/fingerprint,
and existing 1 MiB MAX_RECORD. Ordinary modes such as 0644 remain valid; unrelated
private-copy 0600/nlink1 restrictions do not apply. Descriptors and parent pins use
the same native custody. Reserve the same remaining preflight allowance before a
bounded size+1 read within the native limit; exact length, descriptor/name/ancestor
identity and original SHA must agree before parsing. Growth/change/short reads or
unproved provenance refuse and retire normally.

The installed inventory `_parse_profile_config` remains the UTF8/TOML/reserved-key/
Pydantic authority, with an optional private budget defaulting to None for existing
callers. Before decoding, a bounded lexical accounting pass reserves raw/text,
values/keys, arrays, inline tables, table prefixes (including implicit dotted
prefixes) and parser representations. It does not validate or reinterpret TOML;
native comments, quoted/multiline strings/keys and array-table grammar remain
native. Additional actual decoded-tree/model clones are reserved before construction.
No JSON-only charge, gross guessed multiplier or heap-measurement claim substitutes
for native structure accounting.

Parse checked bytes once and retain only immutable required native RunLog root/name
association facts. Any private `_members` plumbing checks the actual scope and
captured-object identity; ordinary behavior remains unchanged. Preserve the native
environment/directory-name fallback and inventory/root/topology semantics. There is
no caller selector/config/reader, cache, new capture role, altered permission,
publication, runtime grant or writer release. R101's same allowance and R102's
source/archive/member/fence/cancellation/final-check/retirement requirements remain.


### Native passive command-history storage and reads (R105)

AgentRuns26 retains imported command facts in its existing five-column
`mobile_consolidation_batches` table, which previously had no installed JSON
payload grammar, completion validator or reader. This new fixed contract changes
no schema, catalog or owner and never inserts into `console_command_receipts`.

The exact key `history.command` contains only `version: 1`,
`kind: "command_history"` and nonnegative integer `record_count`.
Each `history.command:<exact original command_id>` child contains only
`version: 1`, `record` with all twelve original SQL fields, and
`run_associations` with separately proved original/mapped Run pairs for actual
`target.run_id`. Original epoch/target JSON strings, native ID, clocks, state,
fingerprint, reason and timestamps remain verbatim. Native decoding validates
shape, never historical HMAC/monotonic authentication or current execution.
Session/incarnation/handle/epoch/unproved native IDs remain opaque.

A private retention primitive borrows the actual admitted native owner transaction
and original composed allowance. It preflights every complete record before
insertion. The eventual real Runs writer commits passive children and manifest
atomically with actual rows, maps, provenance, exact holds and a separate owning
receipt. This passive manifest certifies only command retention, never full Runs
completion. Component fixtures and saved planning rows do not grant import
readiness; no consolidation caller is enabled by this primitive.

The native reader requires both operation ID and source fingerprint on an
actually admitted AgentRuns handle. It validates strict stored key/version/type,
command-key, source, count and association consistency in one read snapshot.
Unknown, foreign, duplicate, incomplete or malformed data refuses without active
receipt fallback. A missing manifest refuses; a valid zero-count manifest alone
means completed empty retention. Authenticated source24 table absence remains
separate provenance for the later owner receipt. Pagination binds the actual
operation/source and existing child, retaining complete-record coverage.

New reader limits are default 50 / maximum 100 records, a 16 MiB encoded-byte ceiling per
child, and one nonrenewable 16 MiB representation allowance per page. SQL BLOB byte
lengths precede Python text/body materialization for both master and children.
Keys/cursors/metadata, raw text, JSON, native decoding/clones and results are
admitted before construction. Pages may return fewer complete records with a
continuation; they never skip/truncate records or return a nonprogressing empty
page. A single unreadable record refuses before any retention writes; its new
representations are charged on the original composed allowance without reset or
replacement. Coverage queries remain bounded with no full-JSON fallback. The
historical source count has no live 4,096-row quota.

Passive history has no expiry, invalidation, pruning, unresolved-control
observation, routing, claim, dispatch or permission integration. Native database
backup/lifecycle retains these records. Existing applicable privacy/deletion
semantics remain; future history deletion is an owning transaction, never live
receipt pruning. No deletion API is introduced.

### Native owner admission and history access (R106)

Captured SQLite/history readers and a native consolidation owner cannot be active
simultaneously. Their transition must preserve the actual operation/session/claim/
journal/capture cohort across physical reader retirement. Saved/replaced plans
and pending-duty strings never supply that authority; pure completion guards
remain hard refusals. A concrete readiness protocol and runtime RunLog receipt/
membership contract require separate qualification before implementation.
Maintenance HistoryFiles or an arbitrary path/Run ID grants no runtime access.

All populated owners and required dispositions must be supported and qualified
before file publication or owning import effects. Fixed Chat/Workspace/Run
transactions preserve legal lifecycle, maps/provenance/holds/receipts, snapshot
allocator admission, receipt-first recovery and actual definition/current Goal/
recovery consumers. Original-ID RunLog access must bind committed receipts and
distinguish root ownership, framed membership and historical references.
Passive component delivery grants no partial public activation or cutover.

### Same-operation native reader retirement and preopen admission (R107)

One private synchronous coordinator entered from the actual native-issued
`_CapturedMobile` accepts only password and cancellation. It derives complete
source/integrated/Run input internally under one original representation allowance;
`_plan_runs` may receive that allowance privately. New frame, association and
validation representations are admitted before construction. Exact session, claim,
journal, capture, selector, source fingerprint, manifest/member/schema and native
row proofs stay inside the synchronous operation frame. Caller plans, callbacks,
factories, flags, handler names and returned handoff tokens grant nothing. All pure
completion guards remain unconditional refusals.

Before native path creation, owner-open publication, constructors or import effects,
all captured SQLite/cursor/pin/history/crypto/worker/pipe/FD/staging resources must
physically retire. Cleared local markers or inactive Python objects are insufficient;
actual session resource cohorts and unresolved-close outcomes must be checked.
The source claim and maintenance exclusion deliberately remain live. Uncertain
retirement retains existing quarantine and never permits a retry to erase doubt.
Preopen revalidation binds the same actual cohort, prepared journal, captured
artifacts, selectors, source/target physical witnesses and cancellation. Subsequent
owner/file effects require the same checks using legitimate native journal and
receipt changes. Authenticated prepared snapshots under exclusion are not fresh
postretirement live-row fingerprints. Readers and allowances are never reopened
or renewed to cross this boundary.

The serial component may qualify actual same-operation physical retirement followed
by existing native owner admission on disposable fixtures without importing rows.
The production coordinator must refuse exact body-free required writer, physical
or consumer duties before effects until fixed owning handlers qualify them. A
component success is not all-owner readiness, and these temporary blockers are
not a permanent unsupported-content policy. No helper may bypass that production
guard via a flag, fake plan or callback. The next fixed-writer increment supplies
atomic rows/maps/provenance/holds/owning receipts inside this coordinator and proves
populated positive operations. Crash recovery reconstructs admission and consults
actual committed receipts first; saved frames and journal progress are not receipts.
Undefined definition, current Goal/binding, runtime RunLog membership, allocator
and Git dispositions still need their concrete native contracts.

### Fixed owning receipts and historical native consumers (R108)

The fixed coordinator must complete all supported Chat, Workspace and Run writers
inside the same operation frame. Existing Chat82/Workspace9/Runs26 tables remain
unchanged. This contract supersedes R106/R107's undefined receipt, definition and
RunLog consumer dispositions; it does not relax their custody, original allowance,
physical retirement, exact pre-effect refusal or hard pure-completion guards.

Each owner atomically commits its actual rows, typed identity mappings, provenance,
exact installed holds and a separate `mobile_consolidation_batches` completion.
Runs includes the existing passive `history.command` master/children in that same
transaction. A passive command receipt never certifies Runs completion. Native
transactions revalidate the original cohort and inspect committed owning receipts
first on fresh admission. Exact source/owner, full census/digest and current mapped
rows/holds establish only that owner's pending-import completion. Partial masters,
matching primary keys, journal progress and saved plans grant no completion.

Masters have keys `chat`, `workspaces`, `runs` and exactly these JSON fields:
`version` (integer 1), `kind` (`owner_completion`), `owner` (respectively
`db.chachanotes.primary`, `db.workspaces`, `db.agent_runs`),
`source_manifest_sha256`, `canonical_manifest_sha256` (lowercase 64-hex or null
only for authenticated absent partitions), `entry_count` (nonnegative integer),
`entries_sha256` (64-hex), `command_history_count` (nonnegative integer for Runs,
null otherwise), `source_runs_version` (24/25 for present source Runs, null for
actual absent source Runs and other owners). A source24 member has its real
capture hash and explicit zero passive command manifest; it is not source25-empty
or an absent member. Booleans are never accepted as integers.

Children are `<master>.entry:<canonical decimal ordinal>` numbered consecutively
from zero, without leading zeros. Each has exactly `version:1`, `kind`, `data`.
Kind order is `identity`, `row`, `provenance`, `runlog_root`, `runlog`,
`history_publication`; within each kind order by canonical `data` JSON bytes.
JSON uses UTF-8, ensure_ascii=False, allow_nan=False, sorted keys and compact
comma/colon separators. Reject duplicate keys and require exact re-encoding.
Numeric SQL ordering uses fixed-prefix key length then binary key order. The
master digest hashes, for every child in numeric order, uint64 big-endian key
byte length, key bytes, uint64 payload byte length, payload bytes. No gaps,
aliases, foreign source/owner/version or incomplete candidate is accepted.

Identity data has exactly `domain`, `original`, `mapped`: an installed typed domain
with its declared owner/table and native scalar or composite identity shape.
Domain names are data, never SQL identifiers or authority. Row data has exactly
`table`, `original`, `mapped`, `source_sha256`, `mapped_sha256`; identities are
arrays of native string/integer identity scalars and table is a fixed manifest
entry. Hash complete columns in manifest order with SHA256 over ASCII
`tldw-mobile-row-v1` plus NUL, length-framed UTF-8 table, uint64 column count,
then length-framed column name, scalar tag and length-framed scalar payload.
Tags are N (null/empty), I (canonical signed SQLite integer ASCII, excluding bool),
R (IEEE754 big-endian binary64), T (exact UTF-8), B (exact BLOB bytes). No repr,
normalization, recursive payload rewriting or JSON-body substitute is permitted.

Provenance data has exactly `family`, `record`; the eleven literal grammars are:

- `goal`: `table` (goal_runs/checkpoints/evidence/reports/iterations with their
  actual `goal_` prefix), `original` (identity array), `original_hash`,
  `mapped_hash` (64-hex), `artifact_digest` (64-hex/null).
- `note_snapshot`: `original_note` (SQLite integer), `original_snapshot`,
  `mapped_snapshot` (SQLite integer/null), `original_run`, `original_root`
  (strings), `missing` (boolean). A historical root never grants file access.
- `snapshot_allocator`: `source_sequence`, `canonical_sequence` (nonnegative
  SQLite integer/null for absent sequence row), `required_frontier` (0..2**63-2).
  Exactly one Runs record, including an empty snapshot population.
- `sync_source`: `change_id` (SQLite integer), `entity` (messages, conversations,
  notes, character_cards, keywords, keyword_collections, chat_dictionaries,
  world_books or world_book_entries), `original_id` (string), `operation`
  (create/update/delete), `timestamp`, `client_id` (strings), `version` (positive
  integer), `source_digest`, `source_manifest_digest` (64-hex).
- `sync_frontier`: `entity` (same enum), `original_id`, `mapped_id` (string/SQLite
  integer), `version` (positive integer), `operation` (same enum), `timestamp`,
  `client_id` (strings), `payload_sha256` (64-hex), `payload_hash` (native sha256:64-hex/null),
  `previous_payload_sha256` (bare64-hex/null), `previous_hash` (native sha256:64-hex/null), `previous_operation`
  (same enum/null), `previous_timestamp`, `previous_client_id` (string/null),
  `current_disposition` (native_insert_current_unique,
  replace_native_create_with_body_free_tombstone or retain_native_body_free_hard_delete),
  `source_change_ids` (integer array), `owner_table` (fixed table),
  `owner_original` (identity array). Receipt bodies are hashes only.
- `operational`: `table`, `original` (identity array), `source_digest`,
  `source_manifest_digest` (64-hex), `disposition`. Exactly the five
  character_conversation_search_{dirty,documents,generations,revision,state}
  tables pair with retain_destination_authority_native_derived; exactly
  console_trace_{graph_epoch,migration_state,maintenance_state,compaction_state}
  pair with retain_canonical_operational_authority.
- `runtime_owner`: `singleton` (integer 1), `owner_id` (string). Historical
  automatic_work_runtime_owner facts never replace current runtime authority.
- `semantic`: `table` (fixed table), `original` (identity array), `handler`
  (C2b/C2c/C3/T/S/A-runs/I), `domain` (fixed typed domain), `original_id`,
  `mapped_id` (string/SQLite integer).
- `citation`: `original` (identity array), `source_manifest_digest`,
  `canonical_manifest_digest` (64-hex), `disposition`
  (sql_no_history_context_not_adopted).
- `trace_incidence`: `original_call_id`, `mapped_call_id` (strings),
  `source_manifest_digest`, `canonical_manifest_digest` (64-hex), `inputs`
  (array of [fixed table, identity array]).
- `workflow`: `table` (message_trajectory_metadata/transcript_annotations),
  `original` (identity array), `source_identity`, `projected_identity` (strings),
  `meaning` (historical_source_event/native_sidecar_event for trajectory;
  native_message_anchor for annotation).

No arbitrary dataclass/asdict or semantic fallback is durable grammar. Exact
original and mapped bodies remain in owning rows and authenticated retained
captures. Receipts do not duplicate Sync, Goal request or trace reconstruction
bodies. Native privacy removal remains authoritative; runtime lookup must never
retrieve capture bodies or replay old hashes to undo later edits/erasure.

Encoded master/child size is at most16MiB, checked by SQL BLOB byte length before
Python body fetch. Each runtime lookup/page has one nonrenewable16MiB
representation allowance, default50/max100 returned receipt entries. All relevant
committed master/child grammar, complete census, ordering and digest validate
before any body or filtered roster is returned. Count/length queries and bounded
pages are used, never aggregate JSON or unbounded bodies. The existing PK indexes
operation+batch only; no mapped-ID index is implied. Bounded complete relevant
Runs receipt scans are required. Missing masters, malformed/foreign/incomplete or
oversized candidates and allowance exhaustion fail the whole consumer call
closed, never silently become native or yield a partly filtered result. Stores
without import candidates retain native behavior.

All fixed writer/consumer dispositions and prospective receipt readability must be
qualified on the original writer allowance before the first effect. Future native
publication/commit observations alone may be precharged at their exact bounded
shapes, filled only from actual observations after the legal effect, and validated
on the same remaining allowance before owner commit. A placeholder is never
proof of missing semantics. One existing fixed A-files streaming publication phase
is permitted after captured SQLite physical retirement and before DB owners. It
uses the same frame's already-qualified authenticated member proofs, without
replanning/reopening SQL, another allowance or a new reader role. All history,
crypto, file descriptors and staging resources retire before DB owner admission;
maintenance exclusion remains on failure.

Imported definitions retain every SQL field. Only enabled-roster queries exclude
exact `agent_definitions` rows identified by the installed `agent_definition`
identity domain in valid committed Runs mappings. Unfiltered
list/get remains historical/editor access. Both bridge and AgentService/named spawn
use the filtered roster. Preset provider/model precedence bypasses ad-hoc override
allowlists, so historical enabled fields cannot advertise current instructions or
routing. Editing an imported ID does not release it; fresh native IDs follow current
validation, duplicate-name constraints, routing and tool narrowing. No flag
rewrite, fuzzy matching, permission grant, new hold kind or release API is added.

The admitted canonical AgentRuns owner exposes
`read_imported_run_log_page(mapped_run_id, operation_id, source_fingerprint,
*, cursor=None)`. No caller root/path/manifest or maintenance HistoryFiles object
supplies runtime authority. Committed identity and actual per-root framed
membership resolve original IDs. Root ownership, historical MANIFEST references
and actual frames are distinct. A healthy root owner may locate its own filtered
(empty if descendant-only) evidence; it never inherits descendant frames.

`runlog_root` data has exactly `root_id`, `location`, `artifact`, one per original
root. `runlog` data has exactly `logical_id`, `root_id`, `relative_path`, `location`,
`size`, `sha256`, `owner`, `framed_runs`, `historical_run_ids`, `segment_ids`,
`artifact`: IDs/path strings; nonnegative integer size; raw member64-hex/null digest;
original/mapped owner pair or null; arrays of original/mapped framed pairs, original
historical IDs and segment IDs. Location is a confined relative path. Artifact
witnesses are actual native _Object values with exact `path`, `device`, `inode`,
`kind`, `size`, `sha256`: absolute path, nonnegative integers, file/directory kind,
and64-hex witness digest. File raw digest and native witness digest are separate.
`history_publication` has exactly `destination_identity`, `source_fingerprint`,
`location`, `artifact`, bound to the real journal observation. Its creation artifact
may be an ancestor: check binding/path/device/inode, but do not freeze that ancestor's
old size/tree digest against legitimate future sibling imports. Requested root and
member witnesses plus their complete census detect extras, omissions, symlinks,
foreign files and byte-identical inode replacement.

The only namespace is the actual prepared target profile's user_data_dir,
`agent_history/imports/<destination_identity>/<source_fingerprint>`, then native
_HistoryMember.location. Runtime requires the actual current selected canonical
DB/profile association and genuinely enrolled StorageLease.execution_context with
non-None namespaces. UNBOUND/unqualified lease acquisition is not admission.
Separate actual root/member leases precede no-follow descriptor-relative opens;
installed agents.history enrollment and pins remain through hashing and paging.
Check named/held identities before and after; physically retire handles before
leases. Failed close retains the actual lease and quarantine, never retrying a
numeric descriptor or clearing flags. Ordinary runtime admission still refuses
pending maintenance; it is not bypassed to manufacture a positive test.

The native pager receives only private pinned descriptors, never a validated path
it reopens. Preserve ORIGINAL Run-ID filtering, original historical headers,
100 fragments/256000 content bytes/4500000 scan bytes, MAX_HEADER_BYTES16384+9
allowance and UTF-8 continuation. Empty pages with progressing continuation remain
valid, distinct from R105 command paging. Pre-admit receipt/tree/name/JSON/frame/
output representations on the same runtime allowance. The requested root's declared
aggregate regular-file bytes must be <=16MiB before verification; at most two
bounded root/selected-member digest passes plus the unchanged native parser scan
are allowed. Never scan unrelated publication ancestors. Writer preflight must
qualify this complete runtime readability on its original allowance.

Existing exact Goal+chain mutation guards preserve get/evidence/privacy removal.
R103 allocator advancement remains atomic, without synthetic snapshots or ID reuse.
Git requires genuine native physical proof or exact pre-effect refusal. This ruling
grants no detached-trace import exception, voice terminal-call grant reuse, captured
Git role, source flag rewrite or disabled trigger. Those exact native cases must be
resolved separately. Public cutover, full Task8 and later review/hardware gates
remain mandatory; receipt delivery alone is not task completion.

### Exact unrepresentable native trace cases (R109)

A populated detached owner whose attached-fenced descendants have no proved
original conversation mapping or lawful native replay schedule fails the entire
preflight before any file publication, owner path/open/schema, row, mapping, hold
or receipt effect. The source native CHECK requires detached owners to have no
conversation; descendant mutations require an attached effective owner and the
owner update trigger permits only one-way detach (v55→56). Never invent a parent,
borrow an unrelated conversation, revive a detached prefix or rewrite chronology.
This is not an attached=0 blanket refusal: an empty lawful detached graph or an
actually proved original relationship may be qualified under unchanged constraints.

A source `post_dispatch_promoted` call fails whole-operation preflight at its exact
call/provenance dependency. The v71→72 native guard requires a current Voice-only
exact-connection terminal-insert grant; source SQL is not that current authority.
The transaction-owning voice importer rejects an existing owner transaction and
cannot be nested or repurposed as a historical copier. No terminal INSERT, grant
reuse, crash_durable_reserved relabel, immutable-provenance/status/clock rewrite,
trigger disabling or manufactured execution is authorized.

Both refusals preserve every original byte and identify only the exact body-free
owner/call and native reason. They do not permit silent omission, partial import or
leaving ordinary attached/crash_durable_reserved trace families unsupported. Native
source controls must demonstrate no first effect alongside the actual supported
populated positive. A future historical-restore seam requires its own explicit
source/transaction/custody/schema/authorization contract; this decision creates no
new seam or implied future work. Conservatively blocked profiles are an explicit
cost; fabricated parentage and execution authority are unacceptable alternatives.

### Native Sync hash spelling (R110)

The sync_frontier `payload_hash` and `previous_hash` retain the exact native
`sha256:` prefix followed by 64 lowercase hexadecimal characters, or null under
the existing frontier meaning. `payload_sha256` and `previous_payload_sha256`
remain separate bare-hex digests of raw payload strings. Do not strip the prefix,
substitute either digest, recompute unrelated hashes or change the producer version.
The initial bare-hex spelling was disproved by the actual native projection test
before owner writes; this correction preserves that evidence and original data.
Semantic provenance domains likewise retain the finite _SettingsSuccessor
producer/table/handler meanings, distinct from identity reservation domains.
No aliases, extra provenance families or authority are introduced.


### Cold original-capture recovery and coherent checks (R111)

An unresolved journal owner may outlive its process. Only a genuinely fresh native
exclusive MaintenanceSession for the original pending operation, with reacquired
source claim and no _MobileScope ever issued in that admission, may read the
original authenticated archives before recovering that owner. Preserve actual
scope issuance history and registry identity. Before creating any reader resource,
require native physical retirement of every prior scope, nested claim uncertainty,
execution handle, staging resource and retained lock. Current live owners and
ambiguous closure still refuse; no caller recovery flag or substitute scope list
grants access.

The actual issued reader binds the unmatched owner-open ordinal/content and the
observed journal tail sequence/previous/content fingerprint using native event
encoding, together with its original operation/cohort. Re-read the journal at
every check and require those observations unchanged. Only that reader's own
healthy resources may be live. Preserve all exact session/claim/archive/member/
candidate/schema/selector/target/cancel checks; no current target SQL or new role.
Pre-admit new anchor representations on the original operation allowance; no
budget, native 30-second/5M-step limit, or attempted-operation marker renewal.

After complete original all-owner preflight and physical reader retirement,
existing native owner recovery may settle an out-of-order stale owner under its
actual locks. This recovery-only opening inspects the expected receipt first and
physically retires; it does not import merely to clear journal state. Ordinary
owning transactions validate the complete local receipt/R105 census first, then
exact mapped rows, holds, Sync and allocator: valid committed receipt skips
insertion, absence permits only already-qualified writes, partial or mismatch
refuses. Journal events never substitute for committed receipts.

One fixed internal same-call path may share a fresh coherent journal read and
pending/prepared validation across the nested claim, captured lifecycle and
SQLite checks. Keep lock ordering and all physical descriptor/name/private claim
receipt/archive/candidate/hash/namespace/target checks. Standalone public checks
remain complete. No public trusted-record argument, reusable observation, cache,
callback, skipped hash or cross-call memoization is introduced. Subsequent calls
repeat current checks.

Qualify with actual process death after owning COMMIT and before retirement, cold
exclusive admission, original ciphertext reuse, complete three-owner receipts and
no duplicate insertion. Live owner, replaced scope/cohort, same-valued changed
owner event/tail, held lock/failed resource, changed archive/claim/target and
repeated attempt controls remain refusals. Prior ordinary retired-owner resource
failures and inclusive instrumentation are separate evidence, not performance or
replay correctness claims. RunLog publication and all remaining integration and
review gates remain required.


R111 native discovery child custody clarification: the existing captured-reader
inventory call may issue a native private SQLite-copy discovery child. The
native `_discovery_reads` issuer checks the actual registered current parent
before creating the child and pre-admits its finite identity binding on the
same original operation allowance. The actual admission registry binds only
that exact issued child, its originally constructed private-copy object and
both original resource-list identities; the reader retains the registry map's
identity. This gives no new inventory, SQL, source or target authority.

During stale-owner capture checks, only that active current-TLS child in the
same session may remain live with its own healthy resources. Native reciprocal
child/copy checks and installed source/read-only/root restrictions still apply.
Copied, substituted, foreign, retired-as-live, replaced-map/list and failed-close
states refuse. Retired children undergo the ordinary physical-retirement checks;
no retained map entry excuses resources or uncertainty. Before every owner
path/schema/transaction effect the no-reader-exception guard still requires all
actual reader, discovery and private-copy resources physically retired.


### Imported checkpoint Discard and live Fleet capacity (R112)

A complete, valid committed Chat receipt census identifies imported message,
fleet_message and exact checkpoint rows. An imported valid checkpoint remains
visible as QUARANTINED/imported_history with its actual checkpoint and assistant,
and only the native Discard action. Invalid, incomplete, conflicting or exhausted
evidence offers no action. The actual store action claim and controller/native
commit/repository transaction retain their current identity, state and all three
version comparisons. Only explicit Discard may settle that imported checkpoint:
retain USER, use the native discarded assistant, delete the exact checkpoint.
Fresh subsequent Send uses ordinary new identities and permissions. Reconcile,
retry, dispatch CAS, provider handoff and non-discard settlement cannot mutate or
execute imported recovery. No other imported hold or authority is released.

Runtime queue/preparation projections are None without rewriting stored facts.
Even forced hydration cannot recreate an imported queue, pending hydration, hook
admission or continuation. Historical ancestry remains data. Current offered
Discard and its actual native claim remain necessary; a terminal string alone
is not user authorization. Ordinary nonimported behavior stays unchanged.

Each complete consumer call uses one original 16-MiB allowance for the entire
strict canonical numeric/framed, source/operation-bound receipt census, bounded
fetches of at most 100 and every subsequent representation. Preadmit SQL encoded
byte lengths before body fetch; native character limits remain character limits.
Fleet load, append and in-memory restoration/capacity exclude exact committed
imported IDs before FIFO selection and global/child message and character limits.
Append uses that same live subset inside its actual immediate transaction.
Invalid evidence refuses delivery and mutation; raw historical rows, FIFO
sequences and explicit erase remain. Later explicit Discard/edit/erase never
causes historical row hashes to restore old data.

### Original scope after first history-root publication (R113)

Only the actual issued mobile partition in its original admission, source claim,
prepared operation, authenticated source/canonical capture and selector cohort
may reconcile the first creation of the installed canonical agent_history root.
Fresh native journal/pending/cohort checks and the same original budget apply on
every call. The authenticated original before-image and approved scope must prove
that exact root unused, resolved_path=None and metadata=None. Require one native
history intent selecting that wholly absent root, exact fixed imports/destination/
source namespace, parent witness, manifest/member digests and valid native phases.
Current no-follow named/held root and ancestor identities/kinds must match the
actual recorded publication and admission. Unknown, foreign, linked, replaced or
ambiguous objects refuse. A staged-only rename qualifies only when the publication
has the staged directory identity and the temporary name is absent under no-follow
checks, including broken links. Ordinary staging before rename stays with the
existing publisher.

Complete current discovery still runs. Solely for original-source scope and
inventory, reconstruct that one exact unused declaration and exclude its created
canonical descendants. Re-run native classification and selection and require the
unchanged prepared/partition approved digest. Every unrelated change refuses; no
published file gains a source/SQL role. This inverse is neither byte verification
nor write readiness. After all SQLite resources physically retire, the existing
single AFiles phase independently verifies full actual publication custody,
digest, census and member witnesses before owner effects. Extra/replaced files
remain retained with pending exclusion. Precharge new metadata/journal/identity/
comparison representations on the original allowance; no cache, alternate digest,
replan, new stream while SQLite lives or renewed budget. Runtime ancestor witness
semantics remain unchanged across later legitimate imports.

PublicB native final verification, cutover, completion and pending retirement,
and ordinary reader E2E on this same produced target, remain separate mandatory
gates. Neither R112 nor R113 releases maintenance or authorizes user migration.


### Explicit local Goal payload erasure (R114)

Implementation status: the earlier source write was rejected for missing human
authorization and did not occur. Explicit human approval for code and isolated
tests was subsequently received ("Approve code and isolated tests"). The bounded
transaction-local implementation follows the contract below; this approval does
not authorize deleting actual user data. The earlier RED evidence and rejected/no-edit history remain
separate from subsequent qualification.

Only the existing native remove_payloads transaction may exclude proven imported
historical unsettled accounting from its privacy decision. Keep its allowed Goal
statuses, already-removed idempotence and native deletion/result shape; general
unsettled_root and all current execution/mutation predicates stay unchanged.
Complete the relevant strict Runs receipt census on one original 16-MiB allowance,
with SQL encoded-byte preadmission and fetch<=100. Resolve the whole actual native
allowance-root family and its descendant Run/Goal/chain/wake/chat-start/progress,
attempt and reservation relationships. Require each exact committed mapped row
and applicable matching unreviewed hold; bounded current scalar-row digests must
still match that operation's mapped projection. Missing, conflicting, changed,
reviewed, exhausted or unproved evidence refuses without body mutation.

Exact imported reserved/uncertain/token-committed and prepared/accepted/review-
required facts may be historical for local erase only. Their uncertainty and
accounting remain unchanged: no settlement, cancellation, clock/owner/reservation
or authority release is implied. New/current/nonimported or unproved-uncertain
family facts still block. Canonical runtime-owner authority is neither compared
to nor replaced by historical source provenance. Only existing privacy body
removals (including native Goal payload-reservation deletion), emptied request,
removed/payload_removed state and revision update occur. All holds remain. Old
hashes/captures never restore erased bodies. Native owned-fixture qualification
is separate from ordinary access to the still-pending produced target after B.


### Native history observation resource accounting (R108 implementation clarification)

The fixed writer derives frozen numeric observation ceilings from its actual
authenticated member census and publication prefix, before any publication effect.
Bounded descriptor enumeration checks each name before retention, relative-path
construction, sorting or file streaming; the complete native DFS encoding, object
identity and named/held comparisons remain. The original one-call allowance prices
three full publication observations, four separately priced root/path/custody
probes (including a genuinely absent root), and each actual root/member observation. Iterator close uncertainty retains native
custody and maintenance exclusion. No refund, new allowance or caller-ready value
is introduced; prospective unsigned-64-bit scalar widths are discarded codec
reservations, and actual observed objects alone become committed receipt evidence.

The ordinary observer `_limits=None` retains its existing behavior. Bounded mode
requires actual supported descriptor enumeration and a finite native filename
ceiling before effects. The installed Windows scandir facade eagerly materializes
listdir output and is not streaming evidence; no wrapper bypass, Windows rewrite,
or cross-platform qualification is implied. Unavailable bounded native resources
refuse before effects. Current Mac/POSIX verification and later phone gates are
distinct. Source representation accounting and the exact failed-path schedule are
recorded in the owning implementation allocation ledger; it is not a heap or
performance claim.

### Public mobile completion and recoverable cutover (R115)

This contract is recorded before Public B behavior tests/code, at approved native
owner HEAD `417bba869a0337feba56fe8eaea77d9b0ec0d711`. It implements the remaining
[Task36766](../tasks/task-36766%20-%20Consolidate-legacy-mobile-history-with-recoverable-ownership-and-quarantine.md)
and [Task8 plan](../../Docs/superpowers/plans/2026-10-25-shared-console-mobile-supervision-implementation.md),
not a new importer or capture role. The contemporary native Python3.12 SHA/AST/
status checkpoint is retained as `task-8-public-cutover-start-checkpoint.json` in
the plan SDD workspace; it includes absent new filenames and the controller-owned
dirty task. The approved proposal snapshot SHA256 is
`1989fa4a33efca6debd11fe47ad725b22e25c3db5f6a5349b29fcd1e0722d6e4`;
R115 source-line SHA256 is
`92e3f075d84b45b891bb2b0467f7cdc8a5e2626df143bb74d85012991f4c6312`.
Those are pre-code design evidence, not implementation or runtime qualification.

One actual native coordinator retains the issued maintenance session, source flock,
capture/selector cohort and original16MiB representation allowance through terminal
publication and exact pending retirement. New raw JSON, newly read lineage journal
representations, hashes, SQL bodies, names, witnesses and output copies are admitted
BEFORE construction/fetch/decoding. No caller record, plan, callback, token, role or
ready flag grants completion. No per-link/page/move budget renewal, new deadline,
reader reopening or extra R108 history observation is permitted. Existing native
capture/parser limits remain distinct. Physical reader/owner/iterator/crypto/file/
staging retirement and uncertain-close quarantine remain mandatory.

New records are strict version1 with exact fields and duplicate-key rejection.
Hashes are lowercase64hex SHA256. Ref is `{sequence,sha256}` with sequence0..99999;
it hashes the actual same-journal `journal._encoded` event envelope, including
operation, sequence, previous and evidence. Native `_evidence_digest` retains its
sorted compact ASCII-escaped JSON encoding. Owner master hashes use exact stored
R108 UTF8 bytes and census hashes retain the existing length-framed child codec;
these encodings are not interchangeable. Counts use signed SQLite nonnegative
integers, excluding bool; new physical device/inode observations use unsigned64.
Paths retain the native absolute/no-parent/no-NUL predicate and representation
bounds; captured member paths retain1024bytes. Journal100000-event/64MiB-record,
bootstrap1MiB-record/4096-record and existing archive ceilings grant no additional
representation allowance.

`mobile_committed` has exactly version, kind(imported|no_data), source_fingerprint,
destination_identity, prepared Ref, claim Ref, captures(max2 purpose+verified Ref),
targets(exactly3 TargetFinal), owners(exactly3 OwnerFinal for imported or0 for
no_data), history Ref|null, pending Object and bootstrap Directory. TargetFinal
has owner_id, root-to-main witnesses(2..256), sidecars(exactly WAL/SHM/journal),
schema_version(exact82/9/26). OwnerFinal has owner_id, master_sha256, entry_count,
entries_sha256, command_history_count(Runs integer, others null). All final main
witnesses are present and physical. Three missing masters never prove no_data.

Complete native receipts, mapped rows, holds, Sync, allocator and current history
files are verified inside the real operation before terminal; all owner/reader
handles then physically retire. Under locked journal, recheck actual claim,
selectors, profile bindings, pending Object and native bootstrap Directory,
append+barrier mobile_committed, then descriptor-relative retire ONLY that exact
pending pointer and barrier while maintenance and bootstrap.unbound remain held.
The terminal is the rollback cutoff, not execution permission or hold release.
Service success requires actual scope retirement; failed close remains fenced.

A fixed terminal-only recovery entry reacquires native maintenance and the same
source flock for present or absent pending AFTER durable terminal. It rechecks
actual terminal/source/target/profile continuity, complete immutable receipts/maps
and current retained members. It does not weaken `_mobile_pending`, replay import,
fabricate replacement activation, recreate a pointer or treat missing pending
before terminal as success. `require_mobile_cutover` is observational: no import,
repair/finalizer on HTTP, and no lifetime historical-row equality after lawful native
edit, Discard or privacy erasure. Native replacement identities require actual
installed continuity; path equality never accepts an arbitrary new inode.

Verified empty/absent source uses source_empty plus canonical-only capture, zero
imported effects and no legacy constructors. Absent canonical mains initialize
BEFORE terminal through actual mobile_consolidation_owner and installed
mobile_path_intended/staged/observed, owner-open/schema/mode/sidecars/owner-retired
transitions. The witnessed empty inode is published before constructors; final
terminal stores real82/9/26 main identities. No future identity wildcard or fake
import receipt is needed (`storage_admission._mobile_create_path`,
`_mobile_publish_creation`, `mobile_consolidation_owner`).

Explicit pre-terminal rollback freezes direction at mobile_rollback_started and
restores EXACT authenticated coherent pre-import SQLite snapshot/state, original
absence and appropriate native modes/sidecar dispositions. Native adapters use
copy_private_sqlite: uncaptured main/WAL layout/inode and guessed WAL are never
claimed. Original source/ciphertexts and displaced current DB/sidecar/history
objects remain retained; unknown objects never become owned by assertion.

Fixed rollback evidence fields are:

- started: version, prepared Ref, claim Ref, canonical_capture Ref,
  source_fingerprint, destination_identity.
- stage_intended: version, started Ref, owner_id, logical_id, member_path,
  payload_sha256, payload_size, target, temporary, parent Directory, Metadata;
  stage_observed: version, intended Ref, staged Object.
- move_intended: version, started Ref, ordinal, Subject, step(retain_current|
  restore_snapshot|retain_created), source Object, destination,1..2native MoveParents;
  move_observed: version, intended Ref, destination Object,1..2DirectoryStates.
- metadata_intended: version, started Ref, Subject, Object, previous/applied Metadata,
  parent Directory; metadata_observed: version, intended Ref, Object, Metadata.
- rolled_back: version, started Ref, source_fingerprint, destination_identity,
  exactly3 native targets, exactly3 RestoreFinals, retained Refs(max781), pending
  Object, bootstrap Directory. RestoreFinal has owner_id, stage Ref|null, current
  Witness, snapshot_sha256|null; absent originals have null stage/hash.

Subject is exactly owner_id, component(main|wal|shm|journal|history|created_parent),
path. Null owner is allowed only for history/created_parent. Paths derive only from
three mains/nine sidecars, one actual history publication and proved created-chain
entries(max3*256), at most781 before dedup. At most3 staged snapshot payloads;
per-parent native census max100000 entries and the same whole rollback-call16MiB
allowance. Complete coverage/custody/representation preflight precedes staging or
moves; intended evidence precedes each effect, and recovery accepts only exact
before/after native no-replace positions. Metadata changes are journaled separately.
No eager unknown listdir, unpriced recursive helper or untracked raw descriptor is
implicitly qualified by replacement helper reuse. Actual mobile rollback evidence
may select a narrow native rename-gap admission counterpart, never caller roots or
fabricated replacement records. Cancellation keeps recoverable exclusion and never
selects automatic rollback. Verified rolled_back retires pending through the same
terminal discipline but is NOT cutover. After committed, old-snapshot rollback
always refuses, even while pending. Only authenticated completed-mobile canonical
capture binding is added to existing later-rollback review/current-target safety
capture/replacement; no stale automatic overwrite.

After verified rolled_back, explicit reviewed successor may use ONLY unchanged
source and the SAME physically proved restored destination/controlroot, with new
operation ID and fresh full preview/captures under the original never-unlinked
source flock. Original fixed claim/lock remain immutable. Successor claim is
ONLY `new_journal.root/mobile-source-claim.json`, not a source-adjacent new inventory
row. New prepared predecessor is null or operation_id/control_root/claim_path/
claim Object/rolled_back Ref; old absent-field records stay byte-valid. Predecessor
may append one successor_intended with version, rolled_back Ref, new operation_id,
control_root, claim_path, prepared Ref. Cross-journal references explicitly identify
their journal and reciprocally match actual immutable records. Fixed journal artifact
recognition requires a real typed successor, exact local claim-intended/observed and
derived path; no generic ignored filename or recursive claim resolver.

Source lock acquisition moves ahead of preparation in one native lexical lifetime.
Prepared/pending/parent-child claim gaps recover the SAME new ID, never a second
reservation; no nested journal locks. Follow authenticated links, not glob, at most
4096 and one shared16MiB allowance with raw bytes admitted before parse/copy.
Reject cycles, branching, duplicate IDs, foreign source/control/destination and
unknown files. No pruning, original claim rewrite/deletion or scope normalization.
Changed live source remains reviewed-new-operation-required; changed-history merge
and post-committed successor are outside this contract.

Public service/CLI binds actual immutable preview and typed selected destination,
native password handling and explicit same-operation review/finish/rollback/status;
a bool alone is never physical consent authority. Qualify canonical Personas rename
BEFORE preview, cold default selection and real retirement with source81 untouched.
Qualify Notes paused candidate visibility with absent/present marker and repeated
startup; any reproduced missing candidate boundary needs a concrete contract before
policy changes. Final evidence must use the SAME legitimately completed produced
target through ordinary cold enrollment/RunLog/command/trace/Discard/Goal/privacy/
manual-turn consumers, keeping old automatic/binding authority held and zero old
provider/tool dispatch. Exact visual/trace/Git/worktree and platform limits remain.
Full original Task8 review precedes Task9; no hardware/TaskDone claim follows from
this decision. Incorrect completion risks premature writes/stranded fences;
incorrect rollback/lineage risks lost pre-import state or duplicate history.

### R116: explicit canonical initialization before the no-data review

The installed full capture rejects missing required Chat/Workspace stores before
partition projection (`Backup_Recovery/capture.py:348–392`). It cannot authenticate
an original absent target by capturing a database initialized during consolidation.
R116 therefore narrows R115's all-absent canonical preference: an operator starts
the selected canonical app with its supported `--config PATH`, closes it and waits
for physical retirement, then obtains a **fresh** preview and complete inventory.
The ordinary app's Notes/Workspace wiring initializes those required native owners;
legacy storage stays absent or untouched. Consolidation does not initialize them
silently, relabel inventory failures, allow a partial capture, or add a capture role.

Public start applies the same complete-inventory refusal before preparation, pending
publication and source claim. Its guidance must preserve every actual inventory
issue and explain initialization/closure/fresh review where required target owners
are absent. Optional absent stores already supported by a complete capture, such
as AgentRuns, still use R115's actual journaled native first creation and terminal
witnesses. No-data has no imported receipts or legacy constructors. Its rollback
snapshot is the real post-initialization, pre-import state, including supported
optional absence; it does not cover pre-initialization absence.

The native operator qualification observed actual canonical Chat and Workspace
constructors, app-owned shutdown and process exit, followed by a separate complete
capture preview with absent legacy input; Runs remained absent (PID41789, one test
passed in 4.90 seconds). This establishes the prerequisite only. Full no-data
cutover, ordinary same-target access and repeated gate verification remain separate
requirements. R115's terminal, rollback, lineage, custody and budget rules remain.
The immutable R116 evidence snapshot and the contemporaneous eight-path SHA/AST/
status checkpoint are retained in the Task8 implementation evidence directory.

### R117: first enrollment at explicitly selected consolidation start

Ordinary canonical startup initializes stores but does not publish a native profile
binding. The actual R116 follow-through failed before preparation at that missing
association (PID76126, one failure and two independent early-refusal controls
passing). A selected consolidation start may now enroll only genuinely missing
source/target profiles through installed `bind_profile`, after complete inventory
and exact per-selector configured-root/container proof. Existing bindings remain
unchanged. Preview remains observational; enrollment is not a generic user mode.

Prove the configured source data container covers the exact fixed claim parent;
never enroll an arbitrary absent-source ancestor or assign another profile's data
through a union of inventories. Observe private complete containers, preserving
native historical-alias, overlap and busy/incompatible-client checks. The default
config parent is never enrolled over bootstrap/service controls. Only installed
`_fixed_control_exclusion` and `_service_control_exclusion` authenticate those exact
excluded subtrees; include actual selector/native leaves and trees. Unknown
siblings, unsupported shared narrower ownership or uncovered claim parents refuse.

Registration precedes maintenance because native admission forbids nesting it.
Then hold one real session covering unbound and all relevant overlapping namespaces,
including candidate writers; recheck physical roots, registry mappings, selectors,
candidate cohort, complete inventory and containers before profile publication.
Keep that exclusion through post-binding review, preparation, capture and import.
Partial enrollment is retained and must validate on a later explicit start.

Binding can reveal config siblings that unbound discovery did not expose. A fresh
native preview/inventory must preserve the exact reviewed source/destination,
selectors/candidates and user-data/capture/rollback/credential scope. Account only
for authenticated excluded control metadata changed by enrollment. Any additional
user data or unproved equivalence returns `mobile_fresh_review_required` before
preparation/pending/claim/capture; it requires another explicit review and start.
No automatic retry, readiness flag or silent expansion of consent is permitted.

Issue the same original mobile budget before new observations and carry the actual
object through maintenance and capture/import. Pre-admit every new raw/decoded/
census/hash representation, retain the native 1 MiB selector bound and parser
accounting, and physically retire all resources on every exit. No replacement
plan, new SQLite role, caller-built authority or budget renewal is introduced.
The immutable R117 source snapshot and current native Python 3.12 SHA/AST/status
checkpoint precede this implementation. R115/R116 rollback, terminal and lineage
requirements remain; full Task8 review still precedes Task9.

### R118: exact native default-service capture output

The actual ordinary-unbound no-data start reached native preparation and the
canonical capture intention, then refused `output_overlap`: the authenticated
default recovery service container includes its own installed `control-work`
directory. Preserve that refusal evidence and the existing failed operation.

Permit only the already native-issued, live, non-review mobile capture partition
to exempt the exact independently authenticated `recovery.control:service` item
from this one output-overlap check. Require its actual maintenance/session scopes,
claim, pending pointer and journal; literal legacy/canonical purpose; current
intended destination; default service control; exact installed work parent; and
the existing SHA256(operation_id)-purpose encrypted-backup filename. Reuse the
installed private service validator with bounded custody and the same original
mobile allowance. Prove admitted effective profile roots do not cover the service
container/output. Preserve physical parent/item continuity across every check.

Capture preflight and both archive-writer checks receive the actual partition.
All other source paths, including omitted producers, fixed bootstrap, capture
staging, unknown controls and normal external-output rules remain protected.
Forged, retired, review-only or custom-control partitions gain no exception;
credential review keeps its disposable temporary output. Native publication,
private modes and durable intended/staged/observed evidence remain unchanged.

This bounded exception introduces no replacement authority, caller boolean,
new role, output format, broad ancestor exclusion or unbounded validation pass.
The immutable R118 source snapshot and native Python 3.12 SHA/AST/full-status
checkpoint precede dependent code. Qualify the default no-data terminal and
ordinary same-target use, plus the exact refusal controls. R115–R117 and the
stopped rollback optimization remain unchanged; no integrity waiver is granted.

### Task 8 execution clarification: ordinary native config publication (R119)

The completed no-data target passed the ordinary gate, but an actual installed
theme save advanced its persisted profile fingerprint and made both same-process
and restarted gates reject the old selector proof. R119 permits this advancement
only in the ordinary observational gate after immutable committed-terminal and
pending-absence proof. Pending import, finish-pointer recovery, rollback and
successor preparation retain their original selector evidence.

Keep the exact reviewed selector cohort and strict unchanged-selector checks.
Changed config leaf bytes/inode require the actual current positive native
`bootstrap._binding`, equal current observed fingerprint, exact registry and
effective-root association, unchanged activation where applicable, and namespaces
within the operation's admitted set. Ancestor identities/modes remain exact; the
leaf must remain owned, private, regular and nonaliased. Parse bounded current
config through installed resolvers: preserve the claimed source, all three target
stores, and every selector's candidate membership and reviewed destination. A
previously unrelated selector joining the source group still refuses. Chosen
targets use authenticated terminal transitions; other candidates retain their
original physical witnesses.

After journal and owner reads, recheck the same current selector observations,
bindings and registry before returning. All new representations use the same
gate allowance and physical custody, including the native 1 MiB selector bound.
The gate writes no record, refreshes no binding and grants no execution authority.
External edits, redirects, cohort changes, unbound changed leaves, ancestor or
target replacement, concurrent publication and pending operations still refuse.

The immutable R119 snapshot and native Python 3.12 SHA/AST/full-status checkpoint
precede policy code. Earlier retained scripts had private HOME/network isolation
but omitted explicit profile guards; preserve that narrower evidence. Integrated
no-data explicit finish, native config save, restart and refusal children must
install both normal profile and network guards before application imports.
R115–R118 receipts, source claims, rollback integrity and lineage are unchanged.

### Task 8 execution clarification: fixed rollback source binding (R120)

The retained intended-only Workspace rename exposed a missing rollback restart
entry. A newly introduced live semantic source preview then refused because the
bounded RunLog reader requires an actual captured import scope. R120 removes
only that new preview from pre-cutover rollback continuation: restoration imports
and rewrites no live legacy source content. The original source fingerprint stays
an immutable operation reference, never a claim of freshly read semantic content.

Keep the actual claim/flock, original strict selectors and pending association,
physical source-root/ancestor witnesses, fresh supplied-password authentication
of the original canonical archive, exact immutable manifest/stage/move/metadata
receipts, and installed fixed-owner validation on fresh disposable candidates.
Use actual native discovery scope/custody and retire its resources before moves.
Do not rediscover a required live Workspace during its authenticated rename gap.
Every source/current/displaced/capture object remains retained; unknown physical
state, bad password/cipher/manifest/schema/stage or ambiguous close still refuses.

Import, finish and reviewed successor source checks remain strict, including the
unchanged-source limit. No unbudgeted preview fallback, fabricated captured reader,
new role, caller authority, source constructor or repair SQL is introduced.
One recovery-call allowance, native archive limits, full journal verification and
known before-effect capacity checks still apply. The earlier restart checkpoint
preceded archive-reader plumbing; the separate R120 checkpoint precedes this
rollback-only policy edit. Qualify the same retained operation under both guards
and report initial refusal separately from explicit recovery completion.

### Task 8 execution clarification: initial and held preview budgeting (R121)

The actual unbound populated public-start test reached legacy Chat inspection in
the initial genuine `_PreviewScope` without the one already-issued allowance.
Earlier no-data success did not exercise this path. R121 binds the immutable
enrollment-reader snapshot and requires budgeting both initial generic discovery
and the two subsequent native-held re-reviews, before materialization.

Keep the installed order: complete observational preflight and physical retirement,
namespace registration, all-overlap plus unbound maintenance, strict current
re-review, first binding, strict post-binding re-review, then preparation. Attach
the same early-issued allowance and actual custody to the existing `_preview_reads`
issuer/`_PreviewScope`, then to the actual `_DiscoveryScope` and its owned copy
scope. Check exact current identity, PID/thread/active state and source safety;
maintenance additionally enforces its real session roots. A budget grants no new
source, role, writer, captured-reader or caller-record authority.

Retain the entire installed owner registry, declarations, unknown-child/alias
census and Complete semantics. Thread optional budgeting through shared inventory,
file, fixed SQLite and required adapter helpers. No unpriced fallback, omitted
owner, parallel reduced inventory or incomplete-status relabel is permitted.
Pre-admit raw/decoded config, path/model/collection/resource/source-state/digest
representations and SQLite payloads before allocation, decoding or fetching.
For actual immutable private candidates, use fixed type/length/count projections,
admitted catalog identifiers, bounded pages and unchanged native restrictions.
Schema/metadata rereads consume that same allowance; copy-byte/member/catalog/
step/time limits remain independent. Defaults preserve ordinary existing callers.

RunLogs gains a distinct genuine current preview/discovery branch deriving its
names from `_run_log_names` and its locators from fixed installed queries on those
private copies. Its captured branch keeps the exact `_CapturedSQLite` requirement;
no caller-supplied names are admitted on the new branch. Directory iteration stays
bounded and custody-owned with unknown-child refusal. Preserve exact source
fingerprints, selector bytes/physical witnesses and the whole candidate cohort;
any post-binding scope change still requires fresh review before preparation.

The R121 checkpoint precedes policy changes and covers only its named paths.
Qualify actual populated unbound start, initial and held prefetch exhaustion before
effects, selector/candidate changes and physical retirement/source preservation.
A parameter-presence assertion is only RED evidence, not completed budget proof.
R115–R120 and the stopped verification-removal restriction remain unchanged.

### R122 — Separate public coordinator accounting from the original native proof bound

The original R93/R95 retained T plus S/native input and proof path still has ONE
shared nonrenewable 16 MiB `_TraceReadBudget`. Its ordinary constructor and all
optional/default planner behavior remain unchanged. R115–R121 had extended that
same allowance to every new public coordinator phase; a real minimal Core81 read
alone now consumes 14,909,407 representation bytes, and full unbound start refuses
in initial Complete inventory. Those failures are not success or fresh-review proof.

A genuine local mobile service start or explicit finish/rollback worker now issues
one fixed private pair: a 512 MiB cumulative public-operation aggregate and its
ONE original 16 MiB native child. Every child reservation debits both atomically;
refusal by either leaves both unchanged. No arbitrary constructor capacity/parent,
configuration/API limit, per-phase renewal, refund, hidden retry or new authority
is introduced. An accounting link does not grant paths, captured input or writes.
The fixed aggregate is an engineering envelope, not measured completion or a
resident-memory/single-object guarantee. All smaller native limits remain.

The actual maintenance admission ledger keeps slot 2 as the original child and
appends a distinct aggregate slot. Genuine pair association is checked whenever
that slot is present. Initial PreviewScope and held DiscoveryScope coordinator
reads use the same aggregate; original CapturedSQLite/T/S/history/planning/row/
receipt/sync/owner proof consumers retain the same child. New public selector,
claim, journal-frame, terminal and rollback envelopes explicitly use the aggregate.
Do not relabel original proof variables or create an unparented replacement child.
Private native callers without public issuance retain their original 16 MiB path.
Ordinary cutover observation, status, standalone readers and generic backup/restore
keep their existing default behavior. Before-effect nonconsuming capacity checks
must consider both counters whenever the child is involved.

This supersedes only the later global-single-16-MiB accounting extension and its
coordinator identity plumbing. Every prefetch/advance-allocation check, Complete
owner inventory, native validation, original full journal verification, custody,
failed-close fence, selector/source/target check, hold and receipt remains required.
No further metadata-equivalence machinery is needed merely to fit that old outer
cap. The stopped rollback integrity-check removal stays stopped.

Qualification must preserve original/default 16 MiB exhaustion, atomic coupled
refusal, one pair per actual worker, same native child through reconstruction and
owner proof, same aggregate across public phases, before-effect refusal, and the
remaining R121 adapter/prefetch coverage. Record actual phase deltas while forwarding
all charges unchanged on full populated/no-data/recovery paths under both guards;
512 MiB is not a success claim. Ordinary schema/default regressions and the original
Task8 gate remain required. The immutable R122 proposal snapshot and precode
`task-8-public-operation-budget-r122-checkpoint.json` record the exact boundary.


### Current Core82 shared Subscription catalog integration

Task8's native Core82 receipt table must remain readable in the installed shared
Subscription/Core file. The existing Subscription full-catalog declarations stop
at embedded Core80 although the native Core81 constructor predates this feature;
the current Core82 addition is a separate Task8 compatibility obligation. Append
only exact Core82 hybrid successors of the already frozen Core80 lineage, using
the installed eleven Core81 DDL declarations and the exact Core82 migration DDL.
Retain both already-qualified historical source-index absence and the current
native Subscriptions constructor's exact source index; each is a fixed full
catalog, never a wildcard or optional-object matcher. Their embedded Core stamp
must be82; Subscription2/3 retain their existing identical-DDL version policy.
Do not introduce a bare-Core81 accepted hybrid family. Preserve exact unknown
object/SQL/stamp refusals and all native SQLite/schema validation. No live source
is upgraded, repaired, or normalized by recovery. The source-origin evidence and
pre-edit checkpoint remain in the Task8 evidence directory.


### R124 — Correct the public cumulative envelope from measured phase costs

The public512MiB envelope exhausted on a small native profile before both required
captures completed. R124 supersedes ONLY that R122 literal with one fixed2GiB
aggregate, retaining the512-byte bookkeeping reservation, original16MiB native
child, ordinary16MiB default, exact no-argument private pair/ledger identities,
atomic coupled reservations and both-bound nonconsuming pre-effect checks. All
current journal, owner, schema, credential, scope, physical/custody and independent
resource limits remain. There is no configurable capacity, per-phase renewal,
refund, cache, hidden retry, or migration authority added to the served runtime.

Observed separate epochs consumed413.398MiB before first capture on fresh start,
58.257MiB before first capture on explicit continuation,295.873MiB for one complete
legacy capture, then157.869MiB of canonical work before refusal. These are
cumulative reservations, not measured heap usage or one combined successful run.
The2GiB choice allows engineering margin for the broader canonical phase and
public completion; it does not promise all profiles fit. Preserve bounded refusal
and require actual complete-path phase/child/source/guard evidence. The original
native16MiB proof remains an independent unchanged sub-bound.

Checkpoint and immutable R124 snapshot precede the edit. Five coupling/default/
refusal controls and a genuinely fresh guarded populated start with readable-empty
isolated credential storage are required. Previous retained-operation approvals
are consumed; this accounting decision does not authorize another such action.


### R125 — Live ancestor custody and mobile canonical-copy provenance

Controller Ruling125 and the immutable
`.superpowers/sdd/2026-10-25-shared-console-mobile-supervision-implementation/task-8-public-lineage-copy-r125-snapshot.md`
(SHA256 `f4427e275d736099e046ead15760350399e12eea9503705a263a9f286affc228`)
resolve the A6 child-frame composition and retained-copy evidence boundaries.

After the reciprocal parent reservation and new immutable claim are durable,
the actual SourceClaim authenticates ancestors under separate sequential native
SH locks before the child EX frame. It retains their actual pinned directory,
record, lock and claim descriptors under the same original source flock and
custody. Every ancestor use repeats complete names/physical/raw-hash checks and,
when records are needed, fresh raw decoding with the original full canonical,
sequence, hash, grammar and reference validation. There is no decoded-record
cache, caller-ready token, generic authority, nested ancestor flock, or temporary
removal of the current frame. All current child verification remains. The closure
ends with native claim custody; failed retirement keeps quarantine. A fresh call
reauthenticates every ancestor. Existing4096-link and journal limits remain, with
all new representations pre-admitted to the same actual public2GiB aggregate;
native16MiB and ordinary16MiB limits remain unchanged and no third worker budget
is issued.

Mobile canonical-copy provenance is distinct from replacement rollback proof:
mobile receipts contain ciphertext/manifest/partition hashes, not a plaintext ZIP
hash. Mobile no-archive calls authenticate source evidence only and cannot attest
a supplied plaintext digest. Mandatory actual SealedArchive paths at planning,
staging and publication bind encrypted_source to retained ciphertext, exact
manifest/policy, plaintext archive.digest to the reviewed plan and actual native
stage/publication receipt before effects. Fixed builtin/config/preserved/created
callers must use real mobile source/manifest/producer/current-target facts or
refuse unsupported shapes; they cannot invent an original replacement plan or
_Rollback. Existing replacement-copy checks remain exact. Later restoration still
requires Complete current-target review, explicit new operation/password and a
new encrypted safety capture before replacement. Committed mobile operations
never gain same-operation pre-import rollback.

Qualification remains open:57976 proves the actual first-operation frame identity
and pair only;63574 exposed a private16MiB fixture capture refusal before ordinary
consumer assertions. Neither is successor or later-copy success. The controller
owns the full original Task8 gate before Task9.

### R126 — Existing journal frame during public input planning

The first small-profile successor exhausted the fixed public aggregate during
input planning, before import. Diagnostic2496 preserved the initial local-claim
JSON reservation refusal; subsequent staging retirement also lacked capacity.
No descriptor close failure occurred. All failed bytes/quarantine remain evidence.

For a genuine public worker, derive the existing coupled native slot2/public slot4
association from the actual maintenance admission, then use `_locked_mobile`
only around the initial `captured.sqlite_reads` context and fixed planning,
input/group/hold/receipt preparation, final reader check and physical retirement
(`mobile_native_operation.py`, initial read block). The frame uses the actual
journal, session and SourceClaim custody; R125 ancestor custody is issued first.
It physically closes before history publication, mode, owner or target writes.
The unchanged private path uses its original unframed16MiB allowance.

All initial canonical/sequence/grammar checks, every nested full frame census,
raw hash and physical verification, source/ancestor/SQLite/candidate checks and
physical retirement remain. No new cache, caller record/ready token, cross-call
state, budget change/refund/reset or stopped rollback optimization is introduced.
Original native16MiB and public2GiB remain atomically coupled; ordinary defaults
remain16MiB. Only actual repeated materialization within this existing continuously
locked read phase is avoided. The immutable R126 snapshot and supplemental
precode checkpoint preserve exact source and failed-run chronology. Qualification
must cover private/default/current-frame behavior and the actual successor,
ordinary gate, counters, source preservation and guards after retirement.

### R127 — Existing journal frames during pure owner verification

After R126, successor33857 reached the Chat transaction but exhausted the public
aggregate during receipt verification. No successor commit or descriptor-close
failure was proven; subsequent rollback and retirement checks also refused.

For the genuine current public admission and its original coupled slot2/slot4
pair, use the existing `_locked_mobile` only inside the three fixed pure bodies
`verify_receipt`, `verify_rows`, and `verify_recovery_history`. Their installed
SELECT, census, row, sync, codec and command-history validators remain unchanged.
Each frame authenticates the actual journal/session/SourceClaim custody under the
original source flock; R125 ancestor custody already exists. Every initial
canonical/grammar check and nested full census/raw-hash/physical/ancestor check
remains. Each frame physically exits before the caller's next write, commit,
rollback, sidecar observation or owner retirement. No whole transaction, owner
construction, history publication, mode or target write is wrapped. Private
callers retain original unframed16MiB behavior; public2GiB/native16MiB and ordinary
16MiB defaults are unchanged. No cache, callback authority, ready flag, cap
change, refund, reset or stopped integrity optimization is introduced.

The initial R126 read frame is separate. R127 does not close the outstanding
before-effect capacity gap: codec capacity alone does not bound new coordinator
verification, rollback and retirement tails. A source-derived nonconsuming bound
and actual before-write refusal must still be qualified, forwarding all real
charges unchanged. A successful framed import alone proves neither that bound
nor the remaining full Task8 acceptance. The immutable R127 ruling/snapshot and
current native3.12 SHA/AST/status checkpoint precede this sequencing change.


### R128 — Existing native frame for the two fixed owner transactions

Controller Ruling128 permits exactly the stale-owner and normal fixed import
transaction sites to nest actual owner construction, existing PUBLIC journal
frame, then native transaction. The frame spans BEGIN, fixed SQL and COMMIT or
ROLLBACK, and fully verifies/closes before owner retirement or journal publication.
The native exclusive-in-frame refusal remains unchanged. Three pure verification
closures require the exact current journal/session/custody/cancel/public-pair frame
and retain full entry/normal-exit verification; they cannot issue a nested frame.
Private native callers remain unframed with the original16MiB; public2GiB and
all atomic reservations/checks remain. This is not an arbitrary callback facility:
the fixed import paths register no completion callbacks. Core cursor versus
Workspace/Runs connection Scope counts, getter liveness, holds, savepoints and
commit/rollback remain native. No decoded cache or caller readiness is introduced.

The before-first-data-write capacity bound remains separately open. Current-read
integer deltas can be terms only with source proof of an unchanged bounded path;
they cannot alone cover future sidecar/owner-retirement representations. No larger
cap, sampled-only estimator, refund/reset or validation removal is approved.
Evidence: R128 immutable transaction assessment and precode checkpoint in SDD;
76005 remains a failed successor,95465 remains a restored-target observer refusal.


### R129 — Direct native canonical restoration in the ordinary observer

Only ordinary require_mobile_cutover may recognize the direct, explicitly reviewed
native replacement restoring this exact mobile operation's canonical copy. The
immutable mobile terminal/claim consumes the source once; restored pre-import rows
need not retain imported batches. This does not synthesize receipts or reimport.
Current positive paired activation and native binding must identify the same-control
committed replacement, whose receipt-bound plan.local_snapshot matches the original
mobile operation/control/evidence. Native plan/manifest/installed/activation/terminal
and immutable required-record evidence remain exact; actual current three-store
paths, installed inodes/private ancestors and bounded nonmigrating native schema
observations establish the current generation. Existing sourceflock, claim, captures,
selector cohort/routes, ordinary storage hold and all pending refusals remain.
Both terminal histories, current binding and physical objects are rechecked.

Original-generation checks remain unchanged. Only the direct-restoration branch
replaces the now-inapplicable original target inode/imported-live-census assertions.
Legitimate subsequent native data/config writes must remain usable through same
physical generation and positive binding, without permanent old payload/profile
leaf hashes. No owner activation or execution permission is granted. Ordinary16MiB
and custody/pricing remain; no public pair/new role/service/mutation scope. Other
SafetyCopies/multiple generations/unsupported config or created-builtin histories
are not generalized. Evidence: immutable R129 snapshot, precode checkpoint and
actual95465 restored gate RED versus89275 replacement GREEN, separately retained.


### R130 — Exact early terminal pricing and fixed public accounting envelope

Controller Ruling130 corrects R127/R128's over-interpretation: R115 requires fixed
terminal representations before the first target effect, not a guarantee that all
future repeated import SQL/control/cleanup work fits before the first INSERT.
Per-materialization pre-admission and fail-closed pending/quarantine/recovery remain;
complete rollback representation/custody coverage before staging/moves remains.
No generalized sampled-delta estimator is introduced. A fixed disposable prospective
terminal shape prices exact native path/count/hash/scalar/model/encoding dimensions
after readonly planning/readers retire and before history/owner effects. NoData uses
its empty-owner form before owner creation. Actual completion derives fresh real
proof; EVERY late reservation/check remains, with no prepaid credit/refund/token.

The public coordinator envelope becomes fixed4GiB after actual post-R128 successor
exhaustion8599 at Workspace receipt verification after Chat retirement. This is an
engineering bound on cumulative representations, not a heap measurement, exact
remaining-cost prediction or universal completion guarantee. Original coupled
native16MiB, ordinary16MiB, atomic charging and independent native limits remain.
The exact precode checkpoint precedes capacity/helper/tests. Qualify early refusal,
five pair/default controls, private16, one fresh successor, and genuine late refusal
with durable fences plus explicitly requested fresh-process same-op recovery.
Retainedb025 authorization remains consumed. R129 observer edit remains separately
blocked by automatic review pending direct human authorization.


### Task8 cold native Subscription owner import correction

The Subscriptions database class/schema import must remain inert with respect to
application configuration. Retain its patchable module-level `get_cli_setting`
name as a typed lazy forwarder to the actual configuration getter: preserve all
positional/keyword arguments, omitted defaults and exceptions without caching or
fallback. Only the existing subscription threshold read imports configuration;
its native startup/configuration admission and pre-transaction ordering remain.
This corrects the standalone recovery fixture's observed eager startup lease,
without a fixture shutdown bypass, changed catalog or new runtime authority.

### Task 8 pure Media migration import correction

The real-home standalone fixture (64638) exposed a second eager configuration import: Media's v6→v7 migration imports the documented pure `Chunking._template_conversion`, but package initialization eagerly loaded the runtime engine and optional-dependency configuration. Preserve the exact existing 16 package exports with standard lazy resolution to their actual defining objects. Pure conversion imports must remain inert; accessing runtime exports still runs their native configuration and frozen-default behavior. This changes neither migration/schema semantics nor startup admission, and introduces no fixture lease-retirement bypass.

### R131 — unchanged installed builtin members in a mobile canonical copy

A new native replacement may preserve ordinary installed builtin package members from the authenticated mobile canonical capture only when current Complete inventory, unchanged selectors/positive bindings, exact installed root, producer/dependency/topology and each manifest size/hash match. Preview excludes precisely these package roots from destinations; the existing safety_scope/preserve rules and public pending refusals remain. Staging/publication use their actual new plan/session and native private bound-source copy/dependency validation; no fabricated old replacement plan, historical created-source proof or package mutation. Changed package/configuration/history shapes refuse.

Use one genuine current observational allowance, or one ordinary16MiB allowance per lexical validation, throughout new maps/models/paths/hashes/copies. Optional private accounting arguments on existing copy/digest loops charge every read/view/partial-write slice before allocation. Current scope allowance identity and exact native budget type are checked; CaptureScope keeps its original os.read path and gains no field or authority. None callers, native limits/custody/retirement and all existing validation remain unchanged. This avoids a >215MiB worst-case whole-copy slice forecast for the shipped31-asset Samira pack without changing any cap. R129 restored observer and R130 capacity/terminal pricing remain unapplied pending separate human approval.

### R132 — Notes source boundary assumption (withdrawn by R133)

The original design requires refusal for unproved dependencies, not invention of a legacy File Notes owner. R132 withdraws R115's tentative positive imported-file-locator candidate test: legacy notes with non-NULL `file_path_on_disk` or `sync_root_folder` require the exact native legacy dependency. Do not strip these fields, substitute the canonical owner, import partially, or grant file authority. Positive App tests use imported plain notes and genuinely admitted canonical File Notes state, natural absent/present migration markers, actual canonical Personas rename before a new preview, repeated cold startup, and no automatic activation. Imported linked-note candidate visibility remains unqualified.

Execution finding before test refinement: the installed Core semantic validator has this refusal, but mobile capture currently invokes semantic dependency validation only for recovered media; legacy declarations contain no Notes dependency edge. The requested capture-level refusal is therefore not yet established. Record the actual native refusal point before claiming public coverage; no new production dependency dispatch is authorized by this test clarification. The ignored R132 call-boundary artifact preserves exact source anchors and the earlier unexecuted linked-note fixture text.

R131 execution authorization update: after the original automatic-review rejection
and unchanged production bytes were preserved, the human explicitly approved the
exact bundled-artwork recovery code and isolated tests (question
call_cd6c9bc1fbbe471b9457618eab28daa3). Resume only the existing R131 contract through
normal tool review. Native16MiB, public2GiB, all custody/admission/default behavior
and package immutability remain. Empty manifest members use a positive native
probe limit with exact zero-size equality; accounting imports remain conditional
on an explicitly supplied allowance. Runtime support is not yet qualified.
R129/R130 remain stopped pending their separate human decisions.

### R133 — Correct the actual Notes capture entry path

R133 supersedes R132's claimed mobile capture refusal and plain-only test narrowing.
Core's semantic dependency validator is called by generic replacement staging and
publication, not the actual mobile capture/import path. Function presence did not
prove an entry-point fence. Preserve the R132 immutable evidence as chronology;
no linked-note fixture refinement or App run occurred under that assumption.

Restore R115's actual linked-note source/canonical capture, public import and
App-owned startup qualification, including natural absent/present marker cases.
First observe what a genuinely captured nonconflicting source accepts; label
capture separately from import/terminal/startup success. Imported file locators
remain historical data and grant no authority. Do not insert a generic Core
capture check, create a new legacy File Notes owner, substitute dependencies or
strip source fields. If actual accepted imported notes are skipped by a present
marker, record the proven candidate-enrollment gap before Notes policy changes.
Concrete guarded App bodies still need controller inspection before runtime.

### R134 — Native source namespaces without profile rebinding

The actual existing-bound public Samira fixture (35527) failed held discovery with `capture_source_outside_scope`. Initial complete discovery includes the installed package, but missing-only enrollment omitted its native capture namespace for existing profiles. Obtain the SAME reviewed inventory's native capture names before maintenance for both existing and missing profiles, retain existing profile records/fingerprints/roots/names unchanged, then hold and recheck all native registry/alias facts and exact fresh review. Native registration remains non-nested and all new helper/record/path representations use the same public allowance and custody; None/default behavior remains unchanged.

Only the authenticated mobile canonical-copy branch may acquire source exclusion for the unchanged global readonly package via this native current capture registry rather than pretending it is a private profile root. Its actual locked copy, acquired verified archive, current Complete plan, positive selector/store bindings, exact members/source bytes and new replacement session/receipts remain mandatory. Generic replacement profile-based builtin admission and non-package constraints remain unchanged. Package files remain read-only; source namespaces grant no agent/tool access. R131 human approval covers this necessary composition through normal review. Actual whole replacement and real stage ordinary16 fit remain unqualified; R129/R130 remain stopped, public2GiB/native16 unchanged.

R134 execution status: automatic review rejected the first production namespace/accounting edit before process creation, judging its namespace-registration boundary outside the existing artwork copy/hash approval. Both affected files remain byte-identical to the precode checkpoint. That admission composition is stopped pending explicit human authorization; R131's separately approved native copy/hash/member controls remain implemented and narrowly qualified. Current public capacity remains2GiB; R129/R130 remain stopped too.

R134 authorization update: the user explicitly approved the exact native backup-source namespace registration/holding code and isolated tests for already-bound profiles. The earlier automatic-review rejection remains recorded. Implementation proceeds through normal review with unchanged profile records, agent permissions, public2GiB/native16MiB limits and existing physical admission checks. R129/R130 remain awaiting separate authorization.


### R135 — Native ephemeral scratch and ordinary agent admission

The actual cold mounted Console v7 refuses the stock run writer's real temporary scratch at ordinary persistent admission before provider dispatch. Compose the existing ADR082 manager-issued snapshot/real lease with ADR126 selected-profile and owner admission, without registering temporary roots or weakening generic StorageLease/registry checks. Authenticate the exact stock AgentService/writer callbacks, actual partial(manager.lease, issued snapshot), manager creation PID and current physical generation. Preserve config, Runs, Core, Workspace, default sandbox, MCP, imported holds, cancellation and tool permission observations.

Only the genuine ephemeral writer observation uses that composition: from actual selected-config lease verify unchanged config/agents.history activation and source-scope checks. All other paths retain ordinary admission. Fixed native worker decorators transfer only a private issued association, validate parent at capture/entry and acquire independent actual worker leases/admission. Already running workers retire under their own frame even if their waiter cancels; copied foreign contexts and forked manager use refuse. Cleanup remains native lease-counted and leaves no persistent namespace for deleted scratch.

The stock writer's bind, append and byte-write sites also independently acquire storage; route those exact sites through a fixed private context requiring the current authenticated writer association and exact native root/logdir/generated segment/manifest, otherwise the original persistent acquire_storage. All actual write/close callbacks, path containment/sensitive checks, physical leases and publication remain. No generic temporary exemption or new public capability. Before production save the exact writer/worker caller supplement and current SHA/AST/status checkpoint; qualify negative identity/profile/hold/cancellation controls before a fresh mounted manual flow. Current public2GiB and original native/ordinary16MiB are unchanged; R129/R130 remain separately stopped.


### Task8 R136: native device-local Notes lock metadata

The fixed `user_data_dir(config)/notes_sync_locks` directory belongs to the existing excluded Notes device state. Native coordinator construction was observed to make Complete discovery fail before PRESENT-marker import (27084). Exclusion requires complete bounded native no-follow metadata enumeration: exact private0700 root, only direct children with64 lowercase hex plus `.lock`, empty0600 UID-owned single-link regular files, stable pinned root and child identities. Absent/empty/native retained locks are valid; unknown, nested, linked, nonempty, broad-mode, changed or unobservable content stays blocking. No content, portable owner, import destination, active lease, sync grant, marker change or cleanup is introduced. Existing native inventory limits/current allowance/custody apply; no new scanner, allowance or scope. Precode identities are in `task-8-public-r136-precode.json`; actual acquire/release closure and positive/refusal controls precede another PRESENT App flow. R129/R130 remain separately pending.


R135 implementation evidence: after explicit human code/test approval, the reviewed native composition passed bound/default admission, stock callback mutation refusal, independent worker cancellation, process identity and default regression controls. Fresh mounted45390 then completed the actual New Chat/Send path, native drains and ordinary persisted reopen on a public-produced target; imported identity-scoped holds/accounting stayed unchanged, with one scripted generation and zero catalog dispatches. This is character-estimate fallback/scripted-provider qualification, not a new authority contract or real-provider/hardware claim. The original rejection and all failed epochs remain recorded.


R134 held-preview accounting clarification: the fixed authenticated mobile canonical-copy path carries one original ordinary16MiB allowance explicitly through its new source-prefix, selector/mapping, bootstrap/journal and framed-observation representations, and its already budgeted package read/copy/view/slice work. The actual native `_capture_bound_sources` context remains the sole source-read authority; generic capture admission is unchanged. No PreviewScope may be issued during maintenance, no scope fields or generic role are added, and nested fixed callbacks reuse this exact allowance without reset. Original generic verify_sealed/plaintext and encrypted hash passes, Zip/config/native planner internals retain their existing ArchiveLimits and behavior; this counter is not a whole-engine or RSS bound. Factor the existing authenticated candidate prefix and preserve positive current nonpackage profile bindings, complete target/member/selector/store checks, cancellation and physical retirement. Optional private forwarding defaults preserve existing callers; component identity/refusal/cancel/exhaustion/default checks precede another full replacement. R129/R130 remain blocked separately.


### R137 — existing-marker imported Notes candidate review

A completed mobile import may add a canonical linked note after this device already has the current Notes cutover marker. Present-marker startup uses complete current canonical Chat owner receipts only to select imported note IDs, with one original ordinary16MiB allowance for the added projection/materializations. Any existing binding for the same scope/note in any state excludes it before version/file probes. Only genuinely new disjoint paused candidates may be added through native Notes evidence/planning/private persistence; complete current root geometry and binding ownership are rechecked in that transaction. Existing active/paused roots, bindings, operations, leases and watchers remain unchanged. Invalid, overlapping or oversized evidence refuses the new enrollment visibly. No legacy sync-session/config-root replay, note/file mutation, activation, schema or new trigger ledger is introduced.

Both boot construction and captured runtime start-evidence retain existing config/root checks, adding only exact CURRENT-marker evidence from an already existing Notes store and a constant-row receipt probe on the existing selected Core owner. No Notes store is created on the zero-profile/no-receipt path. The added callback runs after present-marker/cutover/sole-process/closing gates; absent-marker migration and marker write ordering remain unchanged. Native Core SELECT transactions are not physical mode=ro/no-checkpoint claims; only newly owned thread handles close, borrowed handles remain. Canonical baseline and private persistence are not cross-database atomicity.

A defaulted exact boolean import_review_required in the runtime and Library snapshots projects a separate markup=False Static using the existing status class. It does not replace action/failure messages or change status/next_action/root controls. Fixed copy: “At startup, some file links could not be added. Notes remain available in Notes; review folder setup before syncing.” No new review/activation action is advertised. R137 source snapshot and precode evidence precede implementation; actual receipt/default/refusal/overlap/start-gate/closure/UI controls must pass before another full PRESENT flow.


### R138 — fixed mobile source verification boundaries

When a genuine explicit/current native allowance already exists, derive fixed mobile source evidence and its terminal fact from one actual Journal-owned shared-lock read with the complete native parser, canonical grammar, pending/namespaces, custody and evidence checks. No caller rows, proof cache, new issuer or cross-call reuse. Original no-current/None generic AND mobile dispatch reads and budget behavior remain unchanged; an allowance selects accounting composition, never source authority/family.

The planner's adjacent source and preservation checks use one full verification only for the actual returned mobile canonical-copy proof. Generic rollback proofs retain both original verification calls, mode validation and hash counts. This explicitly removes one redundant fixed-mobile archive verifier invocation at this single boundary; entry/planner/exit still freshly verify all predicates, and the extra original entry manifest verification remains. Original generic hashes/Zip/config/planner ArchiveLimits and the original ordinary16 accounting domain remain unchanged. No predicted fit, cap/reset/frame or source grant. The source snapshot and precode artifact precede implementation; actual parse/count/tamper/terminal/pending/default/custody controls precede a new held-prefix component.


### R139 — local allocation reuse for explicit-budget file hashes

The existing native reader may reuse one prepaid local memoryview/bytearray of at most64KiB only for explicit-budget, digest-only, non-collecting reads with no native scope budget. This removes real repeated os.read byte allocations; it does not remove any source/archive/package verification. Charge width+1024 before the buffer, keep every actual loop's768 transient charge and the original requested-size/positive EOF/growth/cancellation checks. Native scoped buffers, defaultNone, collecting/non-digest readers, copy/write paths and missing-readv fallback retain their original behavior. No new buffer API, helper/role, scope field, cache, authority or allowance. Actual lease/identity/custody and physical retirement before lease release remain mandatory.

The source-only56174 arithmetic is not measured heap, a complete bound or predicted fit. Original ordinary/native16 and public2GiB remain; the adjacent verify_sealed-only alternative is not approved. Save precode identities before implementation; finite real native parity/short-read/empty/growth/identity/cancel/exhaustion/fallback/retirement controls and a source/static report precede a new full held-preview attempt. R129/R130 remain independently pending.


### R140 — one full archive validation at the canonical entry

Only the fixed mobile canonical preview omits the acquired archive from its first source verifier call. That call still owns the fresh native journal/terminal/evidence read and original-cipher match; the immediately following full archive verifier uses the actual proof just returned and validates the acquired archive before mapping/planning. Planner and exit retain full source plus archive checks. This removes the redundant adjacent entry invocation and its extra temporal sample: canonical archive verifiers4→3 and verify_sealed6→5 per completed fixed mobile preview; source reads/original matches3 and target/package passes2 remain. All predicates stay at entry/planner/exit, without an atomic-observation promise. Stable source failures precede archive checks; actual family change still refuses before mapping, possibly earlier than the old redundant generic archive validation. Cancellation and errors propagate with original native behavior.

This supersedes only the earlier duplicate-entry count promise. The fixed caller always issues or receives its original ordinary allowance, including outer None, and intentionally changes its entry count in both cases. Outside it, generic/no-current/None source dispatch, crypto/Zip/native limits, reads and defaults stay unchanged. No new API, returned-document cache, authority, frame, field, capacity or refund; public2GiB/native16/ordinary16 remain. Source arithmetic is not a fit claim. R129/R130 remain separately unimplemented pending approval.

Saved precode and focused caller-unit RED/GREEN count/order/actual-proof/budget/cancel/failure/default controls precede a new native sentinel. Its bounded test observer records existing phase counters and scope fields in finally at source_context_exit_before_staging; a staging count0 there is not an overall no-staging assertion. No new source read, allowance or cleanup is introduced. Actual integration retirement/staging/SafetyCopy remain unqualified until their own gates.


### R141 — capture-scoped digest byte workspace

The existing native CaptureScope may own one private byte workspace, initially None, for the explicit-budget digest-only non-collecting readv branch. Prepay 65,536+1,024 on the same validated allowance before its first bytearray/memoryview allocation. Reuse bytes only: each file/pass still hashes its own actual returned bytes and performs every native admission, identity, bounded read/EOF, cancellation and custody check. No budget/evidence/cache field, API, helper, role or limit changes. Ordinary adaptive buffers, native Preview/Discovery buffers, None/default/collect/non-digest/fallback and copy/write paths remain unchanged.

Clear the byte field in the existing retirement finally immediately after active=False, before unchanged physical cleanup, including verification/resource failures. Dropping bytes is neither FD retirement nor secure erasure; traceback locals can retain views without authority. Different native scopes remain independent. This supersedes only the earlier no-scope-byte-field/cross-call byte workspace restriction. A first tiny/empty eligible captured file now prepays the full66,560 and may refuse earlier near exhaustion; no capacity increase or refund. Public2GiB/native16/ordinary16 and all R140 check counts remain.

Save precode identities and prove actual native two-file/multipass reuse, distinct scopes, tiny-file admission, defaults, failures and physical retirement before any new held-preview sentinel. The failed84580 cleanup evidence and source allocation arithmetic do not establish full preview/staging/SafetyCopy fit. R129/R130 remain separately pending.


### R142 — preserved installed sources at native SafetyCopy capture

The actual R141 full replacement reached native stage and then refused SafetyCopy capture because the selected profile correctly does not own bundled artwork. Keep the original profile-containment route first and unchanged. Only an included preserved builtin outside those roots may freshly authenticate the committed mobile source, acquired archive, prepared receipt, unchanged installed member closure and all current witnesses. Its current held native namespace may cover the exact package or a broader directory; pin and reopen that current root, retain all profile checks for other sources, and grant no profile binding or agent permission. All three existing original-source checks remain fresh.

One distinct original ordinary16MiB allowance is issued after actual stage retirement for this SafetyCopy source-validation phase, forwarded unchanged through the fixed callbacks. It covers the new journal, selector, geometry and witness representations; unchanged generic archive/copy/encryption/SQLite work retains its original independent limits and accounting domain. Track one descriptor bucket on the actual maintenance session before new opens, borrow it only under exact current custody, reject failed buckets before opens, and retain native quarantine on ambiguous close. Reject self/physical journal identity before nested source SH; no new lock protocol, cache, role, namespace or allowance reset.

The authoritative R142 snapshot and task-8-public-r142-precode.json precede the reviewed five-source implementation. Finite genuine source/namespace/default/refusal/custody controls and a component report precede any new full integration. Retained98188 is not continued. Public2GiB/native16 remain unchanged; R129/R130 remain separately pending and no restored observer or early-pricing behavior is authorized here.


### R143 — lexical member-parent reuse within each fresh SafetyCopy check

R142 native57145 authenticated the first two complete source checks but exhausted its single original16MiB phase allowance during the third overlap loop. Preserve that failed operation and all original checks/cost units. Within each fresh fixed helper only, preprice a local parent-to-existing-member projection; pin each actual parent once, stat every leaf and verify the unchanged manifest/witness frame, then reopen the current parent name while the original FD remains held and compare device/inode. Check cancellation immediately before reopen pricing/IO. Keep the separate package/covering-root reopens, all14overlap observations, all35leaf checks and all3fresh source/archive/nativeSafetySource checks.

This removes real repeated parent-walk allocations, not checks at the three source boundaries. Group order is first parent appearance and member order within each parent; interleaved parents can change first-refusal timing. No global atomicity or rename-and-restore detection is promised. All representations and opens remain prepaid on the same original allowance and registered custody; no FD/proof cache, new helper/API/role, cap/reset, generic-path or permission change. Ambiguous close retains native exclusion/quarantine.

The exact R143 snapshot and precode artifact precede code. Local mechanics tests using explicit mocked upstream evidence qualify only representation/custody, then one fresh exact committed-source three-check component decides real fit. A passing exact component permits one combined genuine broader/unprefixed/multiroot registration variant before root review; full replacement remains gated. R129/R130 remain separately pending; public2GiB/native16 are unchanged.

### R144 — distinct write-path observations within one fresh SafetyCopy check

The fixed mobile SafetyCopy source helper may validate each equal existing write Path once per fresh call, in first-appearance order. All logical owner mappings and effects remain unchanged. Its local set/lookup/growth representations are prepaid with existing units; different lexical paths/aliases retain independent native overlap checks. This supersedes only R143's fourteen repeated overlap observations: the qualified fixture has ten distinct paths, so overlap samples decrease14→10 and resolves28→20 within each pure read boundary. Supported writers remain excluded; opportunistic detection of hostile changes between formerly repeated samples is reduced, and no global filesystem atomicity is promised. All three fresh journal/archive/namespace/member/parent checks, original native16/public2GiB/defaults and custody remain. No set survives the call or becomes authority. See immutable R144 snapshot and exact eight-line proposal; broader geometry qualification remains separate.


### R129/R130 explicit human approval and current-source rebase (2026-10-31)

The human explicitly approved code and isolated tests for both existing decisions; the prior missing-authorization block is resolved (SDD `task-8-r129-r130-explicit-human-approval.md`). The old rejected drafts and failing epochs remain historical evidence. Implementation is pending root drift review, not yet applied or qualified. No new ADR/ruling is required.

R129 remains an ordinary16-only direct restore of this mobile operation’s canonical copy: native committed replacement/receipt-bound plan/manifest/activation and current private-copy schema plus main-generation/ancestor continuity; original claim, retained encrypted captures/history, current selectors and pending fences remain checked. Ordinary imported-state census stays unchanged outside that authenticated transition. Ephemeral WAL/content timestamps are not permanent generation identity; every native copy and physical safety check still runs. No fabricated imported receipts, reimport, owner grant or activation bypass.

R130 changes only the public cumulative envelope to4GiB and constructs/discards fixed maximum-width terminal representations before no-data owner creation or populated history/owner effects. Every actual late reservation remains; no escrow, refund, future-SQL estimator or universal-fit/RSS claim. Existing JSON sizing covers non-BMP escaping for every new serialization/hash. Private no-public calls still use their original16 and must be checked proportionally. Ordinary/native16, atomic pair coupling, independent archive/SQL limits and full rollback preflight remain unchanged. Current production stays2GiB until the reviewed delta is applied.

Finite sequence: new local identity/manifest/Unicode/dimension controls plus existing five pair/default controls and affected capture-names debit; early refusal before first owner for populated/no-data; one proportional original private/preterminal native16 control; then one fresh direct-restore positive with native data/theme-save and tamper/refusal checks, and one fresh successor. Existing late-budget real-home two-process evidence is retained; any rerun is a new isolated fixture with unchanged reviewed harness, only if needed to qualify changed prepricing. No old-fixture continuation or accepted App/Notes/CLI repeats.


### R130 cold-resume implementation correction — original invocation reuse (2026-11-01)

Existing ADR244/R130; no new ADR or accounting policy. The first changed-code real-home Workspace cold run failed its original16 allowance before stale-owner settlement. Its new early-pricing helper repeated native journal/prepared/pending work. The reviewed v2 correction uses pricing-only local references from the actual PRE-R130 entry preopen for no-data or post-reader preopen for populated, after original validation and retirement. Default callers still return None and retain their original call shape/checks. The new two-reference collector and shallow sizing views are prepaid and discarded before effects; no readiness, cache, native scope or authority is issued. All future original-record Ref encoding costs, fixed maximum terminal representations, actual final checks/hashes/charges and independent native16/public4 bounds remain. No new unbudgeted invocation replaces the deleted duplicate work.

SDD `task-8-r130-cold-pricing-v2-reviewed-release.md` governs the exact two-file correction, affected local/default/codec controls, genuine populated/no-data refusal and private16 preterminal proof, then one fresh observed Workspace73→0. Actual fit remains unqualified until that run; the prior failed fixture and rejected v1 accounting rationale remain preserved. If green, the already released B–E integrations continue serially. No full Task8 completion follows from these components.

### R130 Event tree accounting correction (2026-10-31)

The cold3 native16 resume exhausted at final JSON scanning (requested256, remaining58). Before another runtime, the reviewed helper-only schedule replaces two coarse eight-text-copy Event-stage reservations with separate complete-tree reservations: the native terminal model dump, conservative Event evidence validation, and each of the two Event dumps. Constructor/model/field containers and a shallow six-field sizing view are prepaid separately. The first eight-copy `_MobileCommitted`/Path validation, existing pre-R130 input reuse, future Ref coverage, non-BMP serialization, record bound, JSON roundtrip, all final charges and native16/public4 limits remain unchanged. No authority or readiness value escapes. Pure retained-shape arithmetic is not a fit claim. Source contract and finite verification: `.superpowers/sdd/2026-10-25-shared-console-mobile-supervision-implementation/task-8-r130-event-tree-reviewed-release.md`; prior failed epochs remain preserved.

### R145 - production recovery qualification scope (2026-10-31)

Both production captured-consolidate entry points use a genuine public pair. Keep
the current early prototype and every late check on all callers; no private
exception or accounting change is made. The larger private Workspace cold4 fixture
now legitimately exhausts original16 after early pricing, and remains a recorded
failure rather than a parity or complete-path claim. R130 promises bounded
refusal, not universal fit. Replace only the added private-success gate with the
same committed Workspace/unmatched-owner graph through actual public start and
fresh-process public finish, each genuine4GiB/16MiB pair. The smaller private
three-receipt component retains its actual passing scope. Genuine restored-gate
B and C-E may proceed independently; complete public crash/receipt/no-replay and
all original Task8 qualification still precede Task9. Source contract: SDD
`task-8-r145-public-recovery-gate.md`.


### R146 — Complete ordinary cutover observation envelope

The B1 direct-restoration integration exposed an actual ordinary16MiB refusal while loading the native receipt-bound plan. Both full journal parses, plan/manifest validation, schema, retained captures/history and current exit rechecks remain required. R146 explicitly supersedes the earlier whole-cutover-call16MiB promise with one fixed nonrenewable64MiB coordinator allowance, issued by a private no-argument function before observation and debited512 for issuance. Both restored and unrestored ordinary cutover calls use it; it is not paired with a new16MiB child and never grants storage or execution authority.

Generic trace/Notes constructors and private migration remain16MiB. Public migration remains4GiB with the original coupled16MiB native child. Every existing validation, lease, source flock, physical/custody/retirement check and independent SQL/archive limit stays unchanged. No later reset, refund, cached proof or caller-selected capacity is introduced.64MiB is the controller's bounded engineering choice within the user's restored-profile implementation approval, not a user-specified number or RSS/universal-fit guarantee. Retained B1/builtin1892 selected-charge floors exclude other work; fresh B/C qualification decides actual fit. Preserve original failures and immutable decisions.

Before code save precode and finite local issuer/default/exhaustion controls, then one fresh B with actual success/failure counter evidence. Conditional C/D/E follow only on green. Public Workspace fresh-process qualification remains separate under R145; no full Task8/Task9 release follows.


### Task9 canonical read and saved identity seams

Core and Media expose explicit `open_read_only` constructors over existing current
schemas. Their dedicated read owner policies retain ordinary storage admission,
native participant registration and physical close, with SQLite mode=ro and no
initialization, migration, reconciliation or execution lease. Missing or incompatible
stores are unavailable. Parent Library reads use the canonical conversation service
and existing notes/media filtering; GET never starts a child. These are ordinary
read roles, not recovery, integrity or foreign-source capabilities.

Native runtime saved-open reserves the conversation before its first hydration
await and shares that operation through cancellation. Native persistence publishes
saved identity through the store's existing session state; lookup always checks
current sessions before hydrating. Host-level create/open use the same durable
command receipt owner as session actions and never select a desktop tab.


### Task9 R147 explicit first-host bootstrap

An authenticated, CSRF-protected `POST /api/v1/mobile/console/host` accepts only
`{protocol_version: 1}`. After verified cutover it reuses the canonical registry,
awaits connection and positively checks native run-store execution admission,
then returns the exact `ConsoleHostIdentity`. It creates no native chat, provider
request or ticket. An explicit Create/Open may bootstrap then issue one exact-host
ticket; races refuse. Reads and reconnects never bootstrap, reticket or replay.


### Task9 connected native project callback correction

The first native remote Send reached durable persistence, then the unchanged
project-provider composition invoked `project_authority_guard` on the controller
loop. Its local `on_owning_loop` unconditionally used Textual `call_from_thread`,
which refuses on that loop. Preserve the four original activation/authority/
dispatch callers and every project/source/permission check: invoke directly only
on a non-null matching controller owner loop; otherwise retain worker marshalling
and the existing no-App fallback. Catch only absence of a running loop, never a
callback exception. Original first-Send exception evidence is in Task9 agent10;
qualify actual native Send plus owner-loop/worker/error/default routing controls.
This is a routine shared bug fix under ADR244, with no new authority or API.


### Task9 cold viewless source metadata dependency

The un-warmed Library-mounted native first Send refused before execution because
`_resident_skill_wiring()` had no resident `Widgets.compact_model_bar` source
metadata. The existing cold stock catalog proof deliberately requires that
module's original source capsule; a mounted Console normally imports it. Explicit
remote Send loads this same dependency through `run_preparation_read`, observed by
controller/runtime physical teardown, before unchanged received-configuration
capture. Its import reads/compiles Textual parent source metadata, so it runs off
the owner loop. Exact native target and all five revisions are rechecked after
that await. No widget is mounted, trust/plugin getter invoked or cold/custom/
memory/source/permission qualification relaxed. Preserve cold refusal evidence
and qualify the actual un-warmed first Send plus no-retention negative control.


### Task9 fix1 — shared saved-session readiness and cleanup custody

ADR required: yes; this clarifies existing ADR244, with no new execution or file
authority. F02–F07 use ONE store-owned saved-conversation operation, reserved
before I/O/native creation's first durable commit. Every observer shields the
owned task/future. A provisional row is not a usable published owner: readiness
includes progress, native Library policy and membership reconciliation. Actual
failure/owner shutdown retains physical retirement and rolls back exact
provisional state once; observer loss alone cannot cancel another opener.

Presentation callers receive explicit exact cleanup custody. Terminal workspace,
Buddy and the outer Character activation retain it until their final successful
commit. Another successful opener adopts/publishes the ready owner and revokes
that cleanup capability. Failed solitary unpublished restores still roll back.
No blanket rollback suppression, hidden duplicate session, or extra registry.
Cold saved publication defaults to the durable ID to retain Goal's existing
sealed attempt/session contract; never renumber a live first-persisted owner,
and refuse conflicting explicit IDs. Remote scope comes from the durable row,
including explicit global, independently of terminal selection.

Native new_chat/fork reserve their preallocated durable ID in this same operation
before commit/copy. Their intended settings, assistant identity, opening draft
and existing new-session project controls must be durable before a phone can
observe publication; direct native completion joins the same readiness. Do not
overwrite an accepted phone turn or widen project/file/permission authority.
Source-close/orphan cleanup remains exact. Native shutdown drains owned physical
work and detached exceptions are consumed. Focused regressions cover mixed
native/phone readiness, presentation/cancellation, Goal iteration in both orders,
native create/fork publication races and close/reopen. F01 separately bounds the
saved discovery DTO (including scope/activity); F08 refreshes only current
nonstarting registry discovery and retains stale target refusal.

Fix1 implementation qualification: the common operation also joins the existing
first-identity reservations for manual Save and durable first Send; these already
live owners stay controllable while saved-open observers await publication. Native
new_chat controls commit through the existing project-context writer in the native
atomic creation transaction; fork's first commit and copy share the reservation.
Shutdown carries saved-read cancellation through existing physical native cleanup.
Host discovery refresh does not move a running event subscription: register and
disconnect use the exact child captured with its parent buffer.

The new native new_chat reservation hop does not extend approval lifetime: exact
source/approval is rechecked after that owner-loop hop and before initial SQL. A
Close observed there refuses and settles the exact reservation without saving;
native postcommit source-Close still retains its already-saved draft.


Task9 fix2 clarification: a policy-ready restored presentation remains provisional
until publication/adoption; remote snapshot and command resolution withhold that
unpublished target. Metadata reads do not adopt. Existing already-live first-save
owners remain published/controllable while saved-ID observers await persistence.
Successful joined Character presentation carries the exact current owner handle
to final publication; failure still requires the original creator cleanup proof.
Staged saved-observer registration and producer terminal outcome/reservation
removal share the existing preparation RLock. Record terminal failure even before
an observer Future exists; deliver callbacks after releasing that lock. No native
I/O, await or cross-loop blocking wait belongs in the atomic handoff.

### Task10 bounded chat metadata (R149; 2026-11-01)

The approved Chats view needs workspace and latest activity even for unsaved live
sessions. Its existing native projection supplies bounded `scope_type`,
`workspace_id`, `workspace_name` and `last_modified`; canonical saved-list metadata
remains bounded and read-only. Workspace names come only from the already-wired
native registry read service, with truthful unavailable fallback. Global and the
named Default workspace remain distinct. This adds no database owner, read-side
bootstrap/migration/reconciliation/write, automatic instruction body, execution
authority or protocol mode. Display changes participate in existing projection
invalidation and retain byte/cursor/reset limits. Task10 includes the small
projection producer/test change as well as its phone consumer.

### Task10 attention and finished-worker reads (R150; 2026-11-01)

Chat discovery includes a bounded pending-decision count from existing retained
owners, including unsupported pending decisions. Counts never claim answerability
and never require fetching every chat transcript. Live fleet display remains on
its pure native snapshot seam; only current live handle/run identities permit
commands. Finished history is readable through explicit canonical read-only
header and selected-result GETs under the existing mobile route family. Header
pages use the native keyset reader with explicit continuation. A selected result
is bound to its conversation and subagent run and returned in code-point pages of
at most 2000 characters, without loading steps, configuration, prompts, budgets or
arbitrary metadata. It uses the same ordinary read-only AgentRunsDB/finite-worker
boundary as receipt queries, requires the canonical conversation, starts no host
or work and adds no schema, owner, service or execution authority. Missing/removed
bodies remain unavailable. These bodies are explicit content reads, not discovery
metadata. Existing auth, byte bounds and imported-authority holds remain intact.

### Task10 independent snapshot completion (R151; 2026-11-01)

Transcript and unresolved-receipt pagination are independent within one bounded
capture. A completed component retains a valid end-position cursor while the
other continues, using existing native revision/saved-epoch or receipt keyset
semantics. Following the exact cursor pair yields no repeated body and finishes
without cycling both collections. Only both-complete yields two null next cursors
and acknowledgement. Stale content still resets; captured child/profile/target
and native-versus-parent sequence boundaries remain intact. Existing bounded
parent continuation state supports same-pair retries and two readers without one
consuming the other's state. Current chat/fleet/decision/recovery metadata precedes
bulk transcript content. This is a producer/consumer completion correction, not a
new registry, owner, query mode, protocol version or execution permission.

### Task10 live confirmation and history backfill (R152; 2026-11-01)

Current native target metadata and bulk history completion serve different roles.
Disconnect/reset disables mutation and invalidates target confirmation. A fresh
native first page may confirm the exact host/session/incarnation, current run/turn,
admitted published owner and revisions before the entire transcript is read.
Receipt-dependent reconciliation, immutable commands, duplicate suppression and
stale-draft ownership remain enforced. Stop/correction can then remain responsive
during long or changing history backfill, shown as connected/loading history.
Native tickets/commands still revalidate current facts; a metadata row grants no
new permission. The independent two-component history acknowledgement rule is
unchanged. No new service, owner, server mode or protocol authority is added.

### Task10 current output during changing history (R153; 2026-11-01)

A target-scoped snapshot includes a bounded `latest_message` content window for
current-output visibility while chronological history backfills. It prefers the
existing native active-assistant anchor if that message passes the same normal
visibility/role/quarantine/publication checks; otherwise it selects the latest
eligible message. This is explicit content, never chat-discovery metadata. Its
ID/role/status/code-point offset and tail occupy at most2000 code points and8KiB
serialized, inside the existing64KiB frame and receipt/metadata packing budget.
The client labels the excerpt as partial, keeps it inert and target-bound, and
removes the separate preview only after coherent history includes that exact
window. It does not invent a complete transcript or duplicate output. Existing
history cursor order/epoch/reset rules remain; no capture cache, owner, service,
protocol mode or execution permission is added.


### Task11 qualification prerequisite (R155, 2026-11-01, before code)

Final shared-Console qualification includes the five source-seam diagnostics and
two owner-role inventory omissions recorded before Task9. They are not waived as
whole-feature inheritance. Verify them against the original feature baseline and
repair using existing native module-owned read/validation seams, retaining read
restrictions, cancellation, physical custody, admission and accounting budgets.
Source-inventory guards remain strict; a new role or boundary, if unavoidable,
requires a code-backed proposal and amendment of this decision before code.
This adds no execution permission, schema, store owner or real-profile migration.


### Task11 module-owned read seams (R156, 2026-11-01, before code)

The two cross-module preview connections move behind a private opener in their
existing registered production module, `mobile_consolidation`. It uses the same
fixed read-only policy, autocommit and no statement cache; callers retain their
native discovery scope, explicit transaction, restriction installation and close
custody. Existing native preview may reuse this opener without changing its
schema/hash/accounting checks.

Three captured-candidate validators reuse one private `sqlite_validation` context
helper that resolves the installed native owner, requests only read-only restricted
`open_recovery_validation`, and propagates unchanged cancellation and custody.
It yields the installed owner and actual connection/restrictions; call sites keep
all original candidate/schema/version/hash/citation checks. Static source guards
qualify this fixed structure with negative mutation controls. No new role, worker,
resource lifetime, budget, execution permission or generic source exemption is added.


### Task11 Notes boot read qualification (R157, 2026-11-01, before code)

Both adjacent Notes boot-evidence reads use the existing `NotesDeviceStateStore`
read-only, must-exist connection seam, whose constructor does no I/O or schema
initialization and whose connection retains native resource admission/retirement.
The feature-added imported-marker probe and the inherited configured-roots probe
keep their exact SELECTs, missing-table/error semantics and final close. Neither
uses a schema-ready getter. No absent store is created, no source bytes/schema or
boot-start policy changes, and no role/census exemption is introduced. Focused
controls preserve imported-history verification and the fail-open startup contract.


### Task11 authoritative path selection (R158, 2026-11-01, before code)

`serve._canonical_console_selection` derives all Console, Media and legacy-source
paths from one existing `get_atomic_config_snapshot().values`. The normal runtime
settings projection drops the native paths/Paths section and can select a different
legacy claim directory despite correct explicit Console DB paths. The native atomic
snapshot preserves that section under the existing config lock/private read and
strict decryption. Existing path validators, stores, cutover claim and read-only
owners remain unchanged; the server adds no writer, cache or selection authority.


### Task11 read-only tokenizer availability (R159, 2026-11-01, before code)

The token estimator's existing availability gate must not create a custom-tokenizer
folder merely to report that no mappings exist. With the optional library absent,
it returns False without I/O. A cached manager retains its existing behavior. For
an uncached manager, only a fixed default root/mappings leaf proven absent through
native no-follow pinned directory metadata returns False without construction.
Existing mappings and unsafe, symlinked, non-directory, denied or uncertain paths
continue through the unchanged manager/storage admission path, without swallowing
its errors. There is no negative cache. Explicit constructor, install and mapping
writer semantics and pause/admission contracts remain unchanged.

This fixes ordinary fresh-profile token-counting without creating enrollment
scaffolds, widening a parent namespace, changing admission or adding writer
permissions. The fresh unseeded post-cutover served Send must be qualified; the
previous seeded cohort proves only its explicitly already-enrolled case.


### Ordinary live completion reads (R160, 2026-11-01, before code)

Ordinary `require_mobile_cutover` checks must work while the admitted Console
writes canonical SQLite databases. A maintenance preview copier requires unchanged
main/WAL metadata during copying and cannot guarantee that progress. The original
and authenticated-restored ordinary completion/schema reads therefore use a fixed
module-owned `recovery.mobile.completion.read` role in
`Backup_Recovery/mobile_consolidation_recovery`, restricted to READ_ONLY_URI,
non-immutable mode=ro, must-exist, fixed deferred read transactions and existing
restrictions. The role has no capture or centralized-backup permission. SQLite's
own SHM coordination is allowed; SQL row/schema writes, migrations and checkpoints
are not. It opens only the canonical targets already authenticated by the existing
claim/config/journal/generation checks and ordinary native storage admission.

This intentionally supersedes the ordinary verifier's prior physical-source-
unchanged/three-preview-copy expectation. Public preview, maintenance, import and
capture retain their existing strict copies, source proofs and budgets; the change
is not a generic exception in preview/discovery admission. Main/WAL content and
user records are never written by verification; independent legitimate writers
may continue during its consistent read transactions.

A private accounting-only observation context preserves the SAME original
64MiB ordinary allowance and existing implicit plan/catalog/model charges and
custody. It grants no storage, preview or capture authority and is incompatible
with active preview/discovery contexts. Its PID/thread/lifetime and actual live
connection association are checked through native admitted-connection/lease
provenance, never a caller Boolean. Installed in-memory schema references keep
their existing physical-resource retirement, without borrowing file authority.
Live admitted connections close only through their real ordinary wrapper so
normal retirement releases the exact lease and ambiguous close retains native
holds. Borrowed custody is not retired early. No new allowance, reset, refund,
cache, mutation replay, or weakened claim/schema/hash/generation check is added.

Qualification must include deterministic concurrent WAL writes, cold phone Create
and immediate Create→Send, authenticated restored ordinary reads, strict unchanged
maintenance-copy controls, budget association/progress, fake/wrong/closed/inactive
connection refusal, source/receipt/schema tampering and physical close/cancel/hold
behavior. The new role and exact source sites are documented and statically
inventoried; no broad guard waiver is permitted.


### Fleet wire qualification note (R161, 2026-11-01, before routine fix)

Live fleet metadata omits the unused optional float clock timestamps so snapshots
satisfy the existing strict private control protocol. IDs/status/task/activity/queue
fields and native clocks are unchanged. Qualification uses the actual ControlMessage
transport, not only JSON serialization. This implements the existing boundary;
no new protocol representation, authority or architectural decision is introduced.

### Explicit host selection completion (R162, 2026-11-01, before client fix)

The actual trusted-proxy cold journey witnessed an applied Create receipt while
the UI searched an older in-flight list only once; a later authoritative list
included the exact new chat but the composer stayed unselected. Explicit
Create/Open selection therefore follows a page-memory intent tied to its
original command ID, native host epoch/Console identity and the selection revision
captured before dispatch. Reuse the existing retained command receipt map; a
delayed original-ID query may complete that same intent without replaying it.

Only an applied/accepted receipt with a native session ID and a complete current
same-owner live list can select the exact row. Subsequent navigation, a newer
explicit host action or replacement owner invalidates the intent; unrelated late
receipts cannot replace it. Clear the intent before entering existing target
selection. The normal live detail, metadata revisions and connection confirmation
still gate controls. No target is synthesized from a receipt, no draft moves,
and no offline/persistent state, automatic mutation retry, style change or general
refresh redesign is introduced. Deterministic delayed-list/receipt, navigation
and owner-mismatch controls run in both engines, followed by the actual affected
cold journey. This corrects implementation of the existing explicit-selection
contract rather than granting new execution authority.

### Reset-fixture qualification (R163, 2026-11-01, before test correction)

The feature-era browser regression for stale approvals still mocked the retired
`/approvals` API and child-ID UI/reset strings after the canonical Task9/10
cutover. Adapt only that test to the existing authenticated canonical browser
helper and real stream reset/invalidation. First prove a visible enabled native
approval; while current metadata is withheld or unavailable, controls and
answerability must revoke with no decision ticket/effect. Fresh authoritative
metadata removes the obsolete round; only valid current metadata may restore
controls. Disabled retained cards need not reproduce retired literal UI text.
Both engines, exact owner/target checks and the Task2 no-stale-authority contract
remain. This is test qualification, with no production reset semantics, policy,
new helper harness, skip, deletion or permission change.

### Connected fixture composition (R164, 2026-11-01, before test corrections)

The private ticket/discovery test reuses a runtime created without an app but
then constructs its own native-control app. Bind that exact runtime to its
already-created app before requesting real projection metadata; do not add a
production fallback for an unwired runtime. The two Canvas setup-failure variants
need the existing `bootstrap_profile` node marker so guarded config reads retain
the collection-bound private source, as neighboring actual served flows do.
Keep actual receipt/projection/protocol checks and both injected TCPSite failure
and owned-resource rollback assertions. These three test-local corrections
change no production behavior, shared fixture/conftest, guard, config or admission
authority and add no skip or assertion waiver.

### Task11 bounded qualification status (2026-11-01)

R156–R164 are implemented and source-bound evidence is indexed in the
[qualification packet](../../Docs/superpowers/qa/2026-10-25-shared-console-mobile-supervision/README.md).
Actual retained-child, cold TLS/proxy, independent chat/worker, command-loss,
security and distinct process-failure cases have separate qualified epochs;
there is no synthetic aggregate all-green browser run. Current connected
migration/hold checks passed28, and physical staged/unwitnessed migration exits
plus final two-engine reset controls passed6. The historical transport attempt
without a third click/request witness remains unclassified. Source-unchanged
Dreams inventory and model-limit expectation mismatches remain explicit review
inputs, with no waiver or unrelated repair. Scoped static checks have no new
findings; incumbent findings and AST-equivalent formatting are recorded exactly.
Independent Task11/whole-feature review and physical phone/VPN qualification are
not claimed complete. Task36769 completion metadata remains with the coordinator.

### Passing exact inventory census (R165, 2026-11-01, before test correction)

Task11 AC6 requires the selected source-inventory checks to pass. Its only
remaining census mismatch is the existing `_DreamsAdapter.capture` call to
`copy_private_sqlite`, documented as B40 and already governed by the installed
`recovery.operations.dreams` role. Reconcile that one exact expected-call Counter
entry. This supersedes the earlier decision to defer this inherited test mismatch;
source equality alone is not a passing acceptance result. Keep the actual checked
capture, registered role, literal-module checker and all negative controls
unchanged. No production, authority, schema, capture permission or broad census
exclusion is introduced.

### Exact-socket answerability invalidation (R166, 2026-11-01, before client fix)

The same actual fleet journey captured1,341 WebSocket frames, including661 false
answerability advertisements and634 reset responses, mostly for the retired
question round. The client republishes its unchanged rendered false claim when
each reset marks the connection uncertain; native stale-round rejection correctly
produces another reset. Changing confirmation revisions can starve the fresh
snapshot after original command queries. This is a client feedback defect, not
a reason to relax the native decision/target floor or replay mutations.

Deduplicate only identical advertisements for the same actual socket, exact
rendered targets and Boolean, using one page-memory signature/socket cache. The
first invalidation must still immediately send false and disable controls.
Explicit target withdrawal before DOM replacement invalidates that cache; a new
socket and fresh confirmed current metadata must advertise their current claim
afresh. Keep native stale-round rejection, confirmation revisions, authentication,
owner/round targeting, no-replay and no-persistence policy unchanged. Qualify
stale rejection/reset plus original-ID query and withheld-metadata recovery in
both engines, then the same actual fleet/cold/transport paths. No server protocol,
permission, storage authority, native lifecycle, offline queue or general refresh
redesign is introduced.

The accompanying finite native-code-only diagnostic separately witnesses healthy
log writes/open hooks before disposal and later denial after explicit runtime
disposal/tombstoning. It does not retrospectively establish the original positive
warning cause or close R02/R03 without the strengthened live/retirement assertions.
No native lifecycle repair is authorized by this client correction.


### Current-dev integration: canonical schema compatibility (R168; 2026-11-01, before code)

This amendment reconciles pinned dev `4a38b3d2dba872e46ca8f9569908d9ccfd7aa2e9` with published feature `86c9f526044e0a9c127496a8e432965cc21073a0`. It supersedes earlier mobile schema numbers only for the integrated successor, preserves historical evidence at its original source, and is governed together with ADR239 Canvas, ADR241 binding authority, ADR242 portrait performance, ADR166 archive recovery and ADR281 review boundaries. No integrated passing evidence is claimed.


Continue the current-dev schema lineage, preserve populated canonical data, and import only explicitly supported legacy source shapes. Reuse existing native capture, identity domains, owner transactions, row receipts, quarantine and rollback. Add no store, service, role, permission, budget, general migration framework, or compatibility mode.

### Exact schema and source matrix

| Family | Accepted legacy consolidation sources | Integrated canonical member | Installed additive path |
|---|---|---|---|
| Chat | Exact native dev-lineage Core81,82(Canvas),83(portraits),84(regions),85(archive), including each already-qualified dictionary/physical catalog variant | Core86 | Retain native81→82→83→84→85; append85→86 mobile batch receipts |
| Workspaces | Exact native8,9(binding authority),10(archive) | Workspace11 | Retain normal owner8→9→10; append10→11 mobile batches/holds |
| Runs | Exact native24, and native25(review boundaries), including both fresh/upgraded wake-column orders | Runs27 | Retain24→25 review boundary; append25→26 command receipts and26→27 mobile batches/holds |

Each member qualifies independently within the existing coherent physical capture; no guessed tuple-wide migration or source rewrite is permitted. Existing authenticated optional store absence and empty-source proof remain supported. Integrated26/27 Runs and86/11 Chat/Workspace are canonical members, not new legacy-source permissions. Older native backup/restore predecessor catalogs remain registered exactly as before; this source matrix does not broaden consolidation to every backup predecessor or remove their native recovery support.

Shared Subscriptions2/3 catalogs retain every accepted dev predecessor (including embedded Core81–85 and both source-index layouts), then gain exact embedded Core86 successors. Keep stamps, canonical schema metadata, actual SQLite declarations and installed migration SQL aligned. Retain the two native Runs25 column-order catalogs, composing26/27 on both; normalize only the explicitly known semantic row projection after exact physical qualification. Unknown or reordered catalog text remains refused.

Restricted restore retains its own existing migration contracts, notably Workspace8→9 refusal. Normal owner upgrade of8 is not evidence authorizing a restricted archive upgrade. Add only fixed validated new predecessor→successor steps; preserve dev Canvas/portrait/archive authorizer gates, original cancellation and post-step exact catalog checks.

### Incompatible preview artifacts: refuse, do not convert

Do not add automatic upgrade support for unmerged feature Core82-mobile, Workspace9-mobile, Runs25-command-only or Runs26-mobile. Git evidence establishes those are branch-only conflicting declarations; this audit provides no evidence of a released compatibility promise for those artifacts. Their existing capture/journal evidence remains historical and must not be relabeled or replayed under integrated numbering.

Refuse an incompatible selected store before constructor schema/data writes, including before any guarded CREATE/ALTER, schema stamp, orphan sweep or dispatch. Preflight the selected existing stores before beginning their coordinated upgrade; retain source bytes and existing WAL/SHM. Use the already admitted module-owned read/discovery path and exact known catalog/version pair. Do not invoke a schema-ready getter or open writer as a probe. If native acquisition cannot prove a safe read without mutation, refuse without guessing. Absence remains its existing authenticated case; a failed read is not absence.

In particular, **Core82 Canvas is accepted; Core82 mobile receipts is not**. Numeric comparison or presence of one column is insufficient to accept a shape. Known mobile-era receipt/hold markers can conservatively trigger refusal before mutation, but cannot establish acceptance of the remaining catalog. Same for native review Runs25 versus command-only25 and binding Workspace9 versus mobile9.

Operator message: the selected database comes from an incompatible unmerged preview; keep its files/captures untouched, use its matching build on an isolated retained copy or retain it for a separately reviewed conversion, and select a compatible native profile for this integration. Do not recommend deleting tables, reducing stamps, or replacing source data. No profile cloning/conversion is performed by this change. Frozen mouse-investigation state is excluded from migration and UAT reuse.

### Authenticated absence and missing-field proofs

These are fixed allowances bound to the current native captured member, purpose, exact owner/catalog/version and active reader lifetime. A table-info result or version number alone is insufficient. The catalog, restrictions, candidate hash/custody and cancellation are rechecked through the existing captured reader; no arbitrary missing table becomes an empty list.

| Proven legacy shape | Permitted semantic destination value |
|---|---|
| Core81–84 without `conversations.archived_at` | `NULL`; source chronology is unknown |
| Workspace8/9 without `archived_at`/`archive_revision` | `NULL` and0 respectively |
| Workspace8 without witness table | No source witness row; the installed binding INSERT trigger creates destination revision1 for a newly imported binding |
| Runs24 without review table/column | Empty source review table; imported wake `review_boundary_id=NULL` |
| Native Runs24/25 without command receipt table | Empty source command receipts; never infer absence for command-only preview25 |
| Core81/82 without portrait tables, Core83 without region table/recipe column | Authenticated absent source tables/field; no fabricated portrait content |

Present source columns retain their exact value and type. Do not use `.get(..., default)` to accept a malformed newer schema. Do not mutate captured rows so their original fingerprints falsely describe a synthesized current shape: retain original source projection/hash and explicit destination projection/default as existing mapping/row proof does. The two known native Runs25 column orders map by authenticated names into one declared semantic projection without general SQL normalization.

### Populated source refusals and canonical preservation

Canonical Core86 portrait performance/frame/region records, recipes, original images, source references, revisions and blob hashes are retained unchanged through successful import and rollback. Canonical review claims/non-null wake references, binding witnesses/tombstones, archive chronology and local sync frontiers are similarly preserved. Canonical-only data does not block consolidation merely because a source handler cannot remap it.

For legacy source Core83–85, any row in `character_portrait_performances`, `character_portrait_performance_frames` or `character_portrait_regions` blocks consolidation with `mobile_source_portrait_history_unsupported` plus bounded table/record identity. This includes inactive/orphan-looking data; no deletion or regeneration is implied. For legacy Runs25, any row in `automatic_review_boundary_claims` **or any non-null** `automatic_wake_attempts.review_boundary_id` blocks with `mobile_source_review_boundary_history_unsupported`. The latter includes an aborted attempt whose claim was deleted, because dev retains the reference as body-free evidence.

Check these conditions with bounded native identity/existence projections, without materializing portrait blobs or every claim body just to refuse. Use the existing captured module/read restriction and allowance, not a new database opener. Refuse before any content owner transaction or canonical content effect. Preview/review may have existing native read/capture/claim lifecycle bookkeeping; it must not publish a successful terminal source claim or enable cutover. Existing native abort/retirement settles any captured operation; originals and captures remain available. These refusals deliberately avoid new portrait/review authority remapping, and must name the retained-copy recovery path in operator diagnostics.

Core85 and Workspace10 source archive values are imported exactly. Old sources receive only the authenticated native defaults above. Keep local archive-only updates out of sync payload/log generation; keep mixed updates and dev’s sync-log frontier trigger. If a current source has a local archive version above its retained shared payload frontier, qualify that actual native relationship in `mobile_sync_plan`/native proof; do not invent a matching sync event or decrease the local version to fit an old equality assumption. Reserved Default workspace semantics still preserve canonical selection/policy; compare source defaults only after the declared version-specific normalization, never overwrite canonical chronology to force a match.

### Binding witnesses and holds: complete minimal semantics

Dev’s witness table is a non-cascading revocation history (ADR241). It cannot be dropped, reset, treated as a permission grant, or reconstructed only from current bindings. Use the existing **binding** identity domain; no new identity domain or receipt kind is necessary.

1. For native Workspace9/10 source, validate every witness ID with the existing binding identity rules, and revision as SQLite integer in1..2^63−1. Every live source binding must have exactly one valid witness. Missing/invalid witness or unrepresentable identity refuses before effects. A witness with no binding is a valid tombstone, not an error. Workspace8 has authenticated table absence instead.
2. Reserve source binding identities from the deduplicated union of live binding IDs and witness IDs. Reserve canonical occupied identities from the same union, including canonical tombstones. Extend the existing historical-ID reservation pattern in `mobile_identity_plan._plan_identities`; never reuse a canonical tombstone’s identity. Map all source references consistently using that existing reservation.
3. Preserve each source witness under its mapped ID with its **exact source revision**. Do not increment merely because it crossed profiles. Import live bindings first through normal installed triggers; for those operation-new IDs assert their generated witness is exactly1 and then set the planned source revision in the same Workspace owner transaction. Tombstone-only IDs get one fixed INSERT after proving absence. No general UPSERT may overwrite an incumbent row. For Workspace8, keep the trigger-generated1 and record/verify that native-derived effect, without inventing an original source row.
4. Put an unreviewed existing `binding` hold on **every imported mapped identity**, including tombstone-only IDs, atomically with witness/binding rows and the existing batch receipt. A future recreation of a tombstoned identity must not acquire authority through this import. Existing canonical holds and revisions are untouched. No cache, cleanup receipt or live root capability is imported.
5. Record witness source/destination row hashes and identity mapping through the existing table row receipt mechanism; include this table in fixed census/field ownership/INSERT/verification logic and ordering. Resume is receipt-first and verifies committed rows/holds; it never reruns the trigger or adjusts revisions twice. Any unproved generated witness or competing row aborts the whole native owner transaction.
6. Read-only `binding_authority_revision` may still report its real revision. **Accepting** registry paths must enforce the hold: native `binding_authority_fence` yields no usable authority; `project_index_detached_fence` yields false for held identities, in addition to existing exact ownership checks. Project index Enable/refresh/query/cleanup, Console file-root selection and tool admission cannot treat a positive witness as fresh review. Reuse `imported_binding_allowed`/`authority_allowed`; no new gate service or automatic hold release.

Rollback restores canonical witnesses/tombstones and holds from the captured canonical member, including identities that collided before mapping. The exact source tombstone revision may be MAX_INT and retained; future mutation still follows native behavior. This integration does not create overflow headroom or weaken native revision constraints.

### Review acceptance and unchanged bounds

Retain dev’s `claim_wake(review_boundary=...)`, typed attempt field, review authority registration, durable claims and admit-before-SQLite acceptance scope. Place feature imported-authority checks in the actual accepting transaction and all new claim/delivery branches; do not collapse dev’s two-stage `_accept_attempt` back to the old implementation. Existing native unheld reviews continue to work; imported run/chain/wake holds deny even a current review grant. Startup/manual turns cannot approve imported work or reissue an ephemeral review bundle.

Keep ordinary completion64MiB, public aggregate4GiB and native child16MiB, including added catalogs, row projections, identity unions, receipts and terminal checks. Keep R160 ordinary completion mode=ro live transaction/provenance and strict unchanged-source maintenance copies distinct. Preserve source-once physical identity, two encrypted capture partitions, no-replace witnesses, reader retirement, batch crash recovery, built-in preservation and all generic native rollback/restore boundaries.



### Current-dev integration: terminal page authority over a retained Console (R169; 2026-11-01, before code)

ADR244's one retained child per canonical storage identity and one current terminal input/viewport attachment govern shared served execution. This amendment supersedes ADR251 only where ADR251 requires an independent AppService child for each terminal page, stops that child on WebSocket teardown, or excludes reattachment. ADR251's authenticated page isolation and Canvas protections remain required.

Each served HTML response continues to emit a fresh random 32-character lowercase hexadecimal `terminal_id`. The owned WebSocket shim adds it without replacing textual-serve's size query; the shell sends the same ID on Canvas session polls. The auth and shell scripts retain content-fingerprinted URLs. A supplied ID must occur exactly once and match `[a-f0-9]{32}`. Empty, malformed and repeated IDs receive the existing bad-request refusal before host admission or Canvas lookup; they never fall back to the login scope. An absent parameter retains ADR251's existing legacy login-only scope. The shipped client always supplies its page ID. Neither form grants authentication or selects storage.

An authenticated terminal connection attaches to the retained host selected by admitted server configuration. A successful new attachment replaces the host's previous terminal attachment; it does not create another execution owner. The active page scope is the authenticated login plus the validated page ID, or the legacy login-only scope when the parameter is absent. The binding also identifies the retained child incarnation and the current attachment generation. Reusing a valid page label cannot bypass replacement, authentication, readiness or generation checks. Phone views remain independent of this single terminal attachment.

Replacement immediately retires the predecessor's input and Canvas authority. Socket teardown may detach the terminal or revoke its binding only while its exact attachment generation remains current. Child ID equality alone is insufficient because successive attachments share a child. Late cleanup of a predecessor must not revoke its successor, including same-page-label and legacy-scope successors. Retained host execution and output draining survive page closure, refresh and network loss; terminal input resumes only after the existing matching-generation mode restoration and complete-render readiness boundary.

Canvas session polling and mounted gateway requests require an active terminal binding belonging to the authenticated login, together with the existing exact shell, cookie and capability checks. An awaited Canvas snapshot must revalidate the captured child incarnation, attachment generation, binding, broker and enabled state before publishing a launch. A retired page or replaced generation cannot recreate a shell or consume gateway capacity. Replacement and exact attachment retirement revoke that generation's Canvas session, pending shell and capabilities. Active bindings remain bounded by the existing capacity limit; HTML rendering reserves no slot, and retired attachments do not retain slots.

Logout, device revocation and expiry remain login-wide and close that login's registered channels. Their delayed socket cleanup still obeys the exact attachment-generation rule. These events revoke browser access; they do not stop the retained execution host. Canvas disabling revokes Canvas capabilities and launches while preserving terminal ownership, Console control transport, host execution and event draining. Server shutdown and genuine parent/control-channel loss retain ADR244's native admission-close, physical retirement and execution-fence rules.

This reconciliation adds no concurrent terminal inputs, per-page execution processes, new identity credential, persistent page registry, offline command replay or broader phone permissions. Existing native holds, privacy policy, tool consent, exact command/round targeting and truthful receipt uncertainty remain in force.

### R171 — Module-owned pre-constructor preview rejection (2026-11-01, before code)

R168’s rejection cannot use a native ready getter or a recovery validation role:
Workspace construction initializes schema immediately, its `db.base` opener
permits private writers/memory only, and recovery validation expressly excludes
live profile stores. Add only a Workspace-module-owned `db.workspaces.preflight`
policy permitting READ_ONLY_URI with `preserve_read_only_source_mode=True`. It
has no writable, memory, backup, capture, foreign-source or arbitrary-query
entitlement. Core and Runs metadata guards reuse their existing module-owned
`db.chachanotes.read` and `db.agent_runs.read` policies. No general read-only
WorkspaceDB constructor or generic cross-owner reader is introduced. The exact
source sites and inventory expectations are updated narrowly.

Each fixed module guard receives its own selected path and uses the normal
admitted `connect_private_sqlite` seam: existing trusted path/identity checks,
`read_only=True`, `must_exist=True`, `immutable=False`, a finite operation deadline,
and fixed metadata queries in one deferred read transaction. The live WAL must
remain visible. Memory retains its existing explicit case; authenticated missing
targets retain normal initialization, while unreadable, unsafe, replaced or failed
inspection refuses rather than becoming absence. No schema initialization,
CREATE/ALTER/DROP, stamps, journal-mode assignment, checkpoint, vacuum, orphan
reconciliation, seeding or close-time writer hook may run in these guards. SQL
work is bounded as well as helper admission; an operation deadline that covers
only connection preparation is not a query bound. Connections physically close
through their admitted native wrapper, retaining existing uncertainty behavior.

The known collisions are refusal predicates only: Core below86 with mobile batch
markers; Workspace below11 with mobile batch/hold markers; Runs below26 with
command receipts or below27 with mobile batch/hold markers. A missing marker is
not general catalog authentication. Normal native constructor and exact captured
schema validators retain their acceptance duties. A fixed coordinator checks the
three canonical paths from the existing selected configuration before the first
selected owner initialization, including explicit consolidation construction.
Each direct writer constructor repeats its own guard before schema/data setup;
no cached successful preflight authorizes a later writer.

Mode=ro forbids SQL/main/WAL mutations by the probe and preserves source modes.
SQLite’s own SHM coordination is allowed, as in R160; do not promise universal
SHM byte/existence immutability from the URI. No explicit sidecar creation,
rewriting, chmod, copying, checkpointing or deletion is authorized by this role.
This clarifies R168’s retain-source wording: database content, WAL and retained
captures are not changed; native read coordination is distinct. Stable-fixture
sidecar equality is tested where applicable, alongside real WAL-only markers,
missing-sidecar/read failures and observed native coordination. Never use an
immutable main-only probe to miss live WAL evidence.

As already required by the upgrade contract, older writers must quiesce before
upgrade. These repeated admitted guards are not a new atomic exclusion protocol
for an independently changing external process. Existing execution/maintenance
fences, identity/custody checks and SQLite transaction boundaries remain in force;
no read snapshot grants extra lock authority. Failed/current identity checks
refuse. No preview conversion, permission expansion or budget change is added.

Qualification includes all four preview lineages before constructor effects,
valid native82/9/25 and fresh/upgraded86/11/27, actual WAL-resident collision
metadata, failed-read versus absence, unsafe/replaced paths, repeat checks,
selected bad-third-store refusal before earlier owners initialize, physical
connection/lease retirement, and exact private-owner/source inventory negatives.
This amendment records the necessary seam before implementation and claims no
passing integrated result.

### R172 — Exact mobile-owner metadata admission (2026-11-01, before code)

R171’s repeated guard also runs during native consolidation construction inside
an already-authenticated `_MobileScope`. The existing scope accepts only the
actual Core primary/Quiescent writer or Workspace/Runs base writer. Compose the
read guard with that scope using one closed mapping: Core primary to
`db.chachanotes.read`, Workspace to `db.workspaces.preflight`, and Runs to
`db.agent_runs.read`. Only the active owner’s matching role, exact selected path,
actual repository and default `sqlite3.Connection` factory qualify. Forward the
actual open-mode arguments from private SQLite admission and require exactly
`read_only=True`, `must_exist=True`, `immutable=False` for this added branch.
Wrong owner/family/path/factory/mode, inactive/copied/foreign scope or repository
continues to refuse. The existing writer branch remains unchanged.

Keep `_MobileScope.require_repository`, all native scope/session/identity and
lifetime checks, original `_CaptureLease`, admitted connection wrappers and
physical/uncertain-close retirement. This adds no independent capability or
opener, generic callback, proof-token constructor bypass or new policy privilege.
The actual metadata connection closes before writable schema setup. Arrange the
repeated native guard after the constructor’s own path identity fields exist but
before its first writer connection/schema work; do not relax repository checking
to accept a partially bound object. Existing native sidecar handoff/observation
and execution ownership remain authoritative, including allowed R171 SHM
coordination and finite SQL work. No limit, refund or scope reset is introduced.

Qualification includes each exact owner’s allowed read and wrong-role/path/
factory/mode negatives, retired/copied/foreign scope, uncertain close retaining
retirement holds, actual WAL-resident preview rejection before writer setup,
valid native/integrated owner construction and receipt-first resume. Captured
proof reuse cannot replace the current metadata check. This amendment records
the necessary admission composition before implementation.

### R173 — Native read-coordination sidecars (2026-11-01, before test correction)

R171’s native nonimmutable mode=ro probe is correct for live WAL visibility, but
its initial preservation test promised too much about file existence. A real
checkpointed WAL-mode preview with both sidecars absent is refused before writer
setup while SQLite leaves a newly created zero-byte WAL and32768-byte SHM. The
main inode, mode and SHA remain exact. A separate existing-WAL test preserves
the original WAL tuple while observing newly committed collision metadata.
SQLite documents this coordination requirement for read-only WAL access:
[read-only WAL databases](https://sqlite.org/wal.html#read_only_databases).
`immutable` disables locking/change detection and is unsuitable for an unproven
live source: [URI immutable semantics](https://sqlite.org/uri.html#uriimmutable).

Treat only SQLite’s own new EMPTY-WAL allocation and SHM coordination as native
read coordination under R171, not as constructor schema/data effects. Do not add
a snapshot role, immutable fallback, stronger quiescence capability or profile
conversion for this case. The guard performs no SQL data/schema write, checkpoint
or explicit sidecar creation, alteration, chmod or deletion. Preserve exact main
content/identity/mode and every pre-existing WAL’s content/identity/mode; a newly
observed WAL may contain zero bytes only and must satisfy the existing admitted
native path policy. Nonempty new WAL content or changed existing data is not
covered by this clarification. Retain the native coordination files; no automatic
cleanup is introduced. Native SHM coordination is observed honestly without a
universal byte/existence guarantee. This supersedes only R171’s overstrong WAL-
existence preservation wording, not its read-only mode or before-writer checks.

This clarification applies only to the fixed selected-owner pre-constructor
metadata guard and its exact R172 mobile-owner composition. Legacy-source
capture/maintenance unchanged-source checks, ciphertext/capture retention,
rollback proofs and their budgets remain strict and unchanged. A metadata probe
must not borrow this clarification to rewrite source claims or captured evidence.
Older-writer quiescence and existing execution/maintenance/custody checks remain
required; no read snapshot becomes an atomic external-writer exclusion guarantee.

Preserve the actual failing source epochs and physical JSON. Correct the targeted
assertion to require exact main and pre-existing WAL preservation, meaningful
before-writer refusal, and observed allowed new zero-byte WAL/private-path/SHM
coordination. Keep existing-WAL/current metadata, native-compatible-store and
uncertain-close checks. Include this native behavior in operator/qualification
notes using the retained-directory guidance; do not claim wholly untouched file
existence or perform cleanup to make a test pass. No production acquisition or
permission widening is required by the demonstrated failure.

### R172 implementation clarification — existing strict private preparation

The admitted mobile scope already requires private-mode validation. Its helper
protocol deliberately forbids combining `preserve_source_mode=True` with
`require_private_mode=True`. Compose the existing flags by using
`preserve_source_mode=(read_only and policy.preserve_read_only_source_mode and
not require_private_mode)`, leaving `require_private_mode` unchanged. The existing
helper then rejects a non-0600 main/sidecar before its chmod branch; it does not
harden files. Ordinary read-only probes outside this mobile scope keep source-
mode preservation. Writable/create/identity/admission/factory/deadline/sidecar/
retirement checks and the existing Windows refusal remain unchanged. This is the
implementation of R172’s required strict private checks, not a new role or
protocol/helper policy. Qualify actual constructor/resume and nonprivate refusal
without chmod, plus unchanged ordinary read-mode behavior. The original protocol
failures remain separate evidence. Recorded before the one-expression correction.

### R174 — Exact inherited detached-normalizer census (2026-11-01, before tests)

Preserve dev’s byte-identical ADR256 detached portable importer. Its approved
`detached_layout._normalize_sqlite` copies acquired main/WAL into private scratch,
validates the disposable image through the installed owner and restricted recovery
validator, exclusively precreates a private destination, then opens that one
output with `sqlite3.connect(destination)`. It disables extension loading and
trusted schema, copies only the validated connection with64-page cancellation/
restriction-bounded backup, changes only destination journaling, physically
closes, and validates the installed output schema. The sole caller derives the
target below a newly created `work/normalized/<source-hash>` directory after
complete acquired-layout/evidence checks. Originals and ambiguous evidence stay
retained. This is ADR256’s disposable-copy path, not a live profile opener.

The inherited source census omitted its one raw output connection and one direct
backup call. Qualify those exact `(detached_layout,_normalize_sqlite)` sites and
the same function’s installed-owner validation call. Document their disposable-
copy disposition separately from migrated owner rows; invent no role or owner
C-ID. Require the reviewed semantic AST and structural caller/private destination
chain, with the sole qualified call path accounted for. A module/name-only or
generic raw-call exemption is not allowed. Existing arbitrary/alias/duplicate/
moved-call census guards stay intact. Mutation negatives reject source-for-
destination substitution, unqualified owner, removed restrictions/cancel/catalog/
private creation, changed backup receiver/pages/progress, duplicate or moved
raw/backup calls and escaped caller destination.

No detached production acquisition, private SQLite permission, source handling,
capture role, limits or runtime behavior changes. This corrects static governance
coverage of the existing accepted native contract; byte identity is evidence of
origin, while the reviewed disposable-copy chain supplies the safety basis.
Link ADR256 and retain failures/source epochs. Source census and mutation checks
must pass before integrated AC6 qualification.

### R175 — Pure native layout comparison at authenticated boundaries (2026-11-01, before code)

The integrated native-layout helper added full operation authentication twice
and a candidate check for every pure column-tuple comparison. A real minimal
import expires the unchanged60-second captured-reader deadline with no SQL
progress-step exhaustion. The bounded timing epoch observes2032 scope checks
(28.535s) and586 added layout comparisons(16.554s inclusive); those durations
are nested and must not be summed. Original failure and timing epochs remain
retained. No limit increase, cache or proof-token bypass is authorized.

Make only the layout membership calculation pure: accept the integer version
selected from the same native reader binding and the already authenticated
immutable column tuples, never a reader/connection/custody object. Its two fixed
metadata callers remain inside the native manifest/content-graph planners. The
third production caller, DB receipt `_source_row_digest`, also derives the
version from its authenticated native read and retains its existing
scope → candidate → scope verification around source row acquisition. The
initial two-caller inventory missed that receipt call; preserve the original
proposal and the failing signature epoch as diagnostic evidence. Exact schema
catalog pre/post checks and candidate authentication remain, as do every guarded
page’s scope/candidate pre/post checks, absence proofs, plan entry/exit, source
history refusal, cancellation, reader retirement and native preopen/owner checks.
The helper compares declared layouts; it cannot acquire data or certify liveness.

Preserve a single all-member candidate/restriction postcheck at the affected
manifest and content-plan return boundaries, in addition to their native scope
check. This keeps substitution after metadata extraction detectable before plan
return without repeating whole-operation authentication for each scalar tuple.
Reuse the existing fixed candidate verification and restrictions; no new
configurable validation mode, cache lifetime, source acceptance, snapshot, SQL
opener, allowance, reset/refund or deadline is introduced.

Qualification includes all registered native layouts and unknown-column refusal,
substituted/copied/retired scopes, actual restriction expiry, and a real candidate
mutation between authenticated metadata and downstream planning/row acquisition
that refuses before plan/import effects. The genuine three-owner import must pass
under the original60-second restriction on final bytes without timing observers.
If another limit fails, retain it and investigate separately.

### Latest-dev compaction composition (2026-11-01, before code)

Dev7b3b2371 adds the accepted ADR052 native manual compaction gates, command and
forecast without schema changes. Compose them under ADR230/244 immutable input
and native custody. Phone Send is a cardless explicit-user/MANUAL operation using
its exact captured text, not the active desktop forecast or composer. Refuse at
Ask before durable acceptance; keep target, queue identity, body-free receipt and
no-replay semantics. Existing native held preparations remain exact-target UI
owners, not remotely answerable decision rounds.

The native store already supports `cancel_preparation(..., restore_draft=False)`.
Use that exact option for preserve-composer cardless cancellation, threading it
through the controller’s existing exact CAS cleanup with the default unchanged.
Do not restore text after a cancellation that already rewrote its revision.
Preserve both desktop text and revision, native commit guards and echo cleanup.
Use the existing opaque user-proof producer only at the validated phone Send
boundary and carry/release it through native custody; no boolean or client proof,
generic/automatic producer grant, native answerability bypass or new recovery
surface. This fixes direct human-input composition, not a permission policy.

Preserve native `/compact` delayed origin, pending-only summary-fence exclusion,
qualified desktop forecast/cap ownership and existing limitations. No schema,
service, dependency, phone command or budget changes. The linked implementation
plan names exact source-backed checks; final combined7b evidence is still required.


## Landing integration with native prompt mix-ins (before resolution)

Native dev18482c1 owns ChaChaNotes version86 and ADR286 operational prompt mix-ins. The unmerged mobile receipt migration must follow at version87; it must never replace native86 or interpret its number alone as mobile authority. Retain every exact native86 catalog and its85→86 migration, append mobile receipt tables to each lineage for86→87, and preserve complete catalog/fingerprint checks, subscription shared-file stamps and all earlier recovery lineages. AgentRuns27 and Workspaces11 are independent and unchanged. Update canonical captured-SQLite destination87 and exact affected fixture/schema expectations; legacy source versions remain explicit. Existing isolated unmerged mobile86 test artifacts are historical evidence, not authority to accept a mismatched native86 catalog. No real-profile migration is authorized by this continuation.

Preserve prompt-mixin preference capture/revision fencing alongside command-origin input isolation: both desktop and remote turns capture the target chat's preferences, and native source changes refuse stale promotion without consuming desktop draft/attachments. Qualify both test families and actual current native DB migration/backup catalog fixtures before publication. All existing numeric limits remain unchanged.

### Captured SQLite retirement after exhausted accounting (before code, 2026-11-01)

ADR required: no new ADR. Existing ADR244's exact owning custody, finite accounting and conservative retirement contracts apply. This is an in-contract implementation correction, not a new owner, allowance or permission. Epoch37's actual exception chain proves that `_retire_staging` allocates a fresh512-byte descriptor custodian after the original native read allowance is exhausted. The outer maintenance hold is correct; it must not be dismissed to hide this allocation defect.

Reuse the exact already-prepaid `_CapturedSQLite.custody` until every other reader/resource and witnessed private staging root retires. Retain its registration, exact scope/type and `close_failed` state; drain handles only through the existing native close methods and remove each handle only after successful close. Per-root captured cleanup must neither allocate a new custodian nor retire the shared one. Retire that same owner only after all roots succeed. Genuine ambiguous close or changed inode/uid/mode/type still retains exclusion; never retry through a fresh owner. Noncaptured rollback-resume callers and their existing budgeted enumeration/finally behavior remain unchanged. No budget reset/refund/increase, new object/API/cleanup of old evidence or generic absence acceptance.

Move the initial custody allocation inside the existing try/finally. A genuinely failed initial reserve has no roots/resources and retires without manufacturing custody; later partial-state absence must refuse. Verify actual same-budget repeated exhaustion, initial-reserve refusal, both-root physical retirement, unchanged identity/cancellation controls, genuine ambiguous-close quarantine and noncaptured rollback-resume coverage. Original37 failure remains retained. Proposal: captured-sqlite-retirement-preflight-proposal.md in the integration evidence; implementation and final qualification are still pending.


### R176 — Preserve only the proven empty native default history container (2026-11-01; before code)

The actual epoch37/39 populated native85 import preserved canonical rows and authority, then public canonical rollback preview refused `owner_setup_destination_exists` for the still-existing `agents.history` default `tool_sandbox` directory. The native adapter legitimately inventories that empty container. This amendment supersedes the earlier package-only preservation restriction ONLY for this exact empty native container on the authenticated mobile canonical-snapshot replacement route. Ordinary deferred-owner setup/restore and all nonempty history refusals remain unchanged. No directory or history payload is restored, deleted, hidden from safety capture or granted execution authority.

Require exactly one authentic nonsynthetic top-level directory record per mapped native root, no archived file/descendant payload, and an exact current included-directory match: owner, native logical/root/parent/path geometry, same-profile native default sandbox derived from the authoritative scoped config for ordinary discovery (the Runs-derived branch applies only when the native caller actually supplies stores), metadata, shared group and mandatory config dependencies. Require no current included descendants, physical private ownership/mode, no-follow root/ancestor identity and actual bounded emptiness. Native directory link semantics apply. Unknown/duplicate/foreign/changed/overlapping roots or payloads refuse; no caller empty flag or success cache.

Reuse existing `_bounded_names(fd, 0, budget, custody)` and pinned-directory/registered native iterator/descriptor retirement. Prove emptiness and continuity in public preview, under the new replacement maintenance at source capture, before/after private candidate observations, installed validation and safety-source verification. Keep the same native budget/cancel/custody and every original archive/plan/config/profile/manifest/session check. The private empty candidate is validation input only and is never installed. Ambiguous close retains exclusion. No new allowance, SQL role, namespace, generic preservation API or source acquisition permission.

The installed package exception stays exclusive to `persona.visual_identity_builtin`. Empty history must pass ordinary positive selected-profile/physical-root/binding/session ownership first. Mobile-only source lists may union only the freshly authenticated fixed history mapping before those checks; generic `_builtin_sources`/`_stage_read_sources` stay unchanged. Exact mobile validation dispatch precedes the package-only early return. Safety verification partitions only these two fixed dispositions by root, rechecks the actual held registry covering and original observations independently, and matches each exact owner. A history-only mobile plan receives the same full safety proof even with no package source; malformed/missing partial mobile proof options refuse without a fresh budget. Generic nonmobile snapshots remain unchanged.

Verification before qualification: original populated public preview/start/wait plus public rollback preview/start/wait without diagnostics; exact canonical portrait/review/archive/witness restoration, default directory dev/inode/mode/emptiness preserved, safety-copy accounting and unchanged source bytes. Test archive/current/late physical payload, root swap/symlink/nonprivate mode, changed metadata/dependency/owner/root, copied proof/wrong profile, ordinary existing-destination refusal and native iterator/descriptor close quarantine. Retain package mutation controls and failed epochs. Nonempty deferred history remains an explicit release limit.

ADR required: amend existing ADR244 and ADR126. Reason: a second fixed preserve-only disposition and its cross-module source/candidate/installed safety contract. Source-backed precode proposal and exact native trace are retained in the integration evidence. Cost if wrong: a falsely empty or misbound root could invalidate rollback consistency or retain an incorrect history directory; original encrypted before-images, exact checks and refusal remain mandatory.


### R176 implementation correction: actual ordinary scoped-config selection (before code)

Epoch49 proved the initial mapper used the supplied-stores branch of native `Agents/recovery.py` for an ordinary inventory that actually calls `discover(config)` with stores=None. An explicit Runs DB override therefore selected the wrong root. Native ordinary selection is `profile_paths.user_data_dir(config)/tool_sandbox`, with its existing paths/Paths precedence, users_name sanitization and durable default-root choice; preserve only when native tools.file_sandbox_root selection equals that default. Original fixture/source/root and ordinary refusal remain unchanged. This corrects R176 implementation under the user's explicit code-and-isolated-test approval; it creates no new ruling, permission, role, budget or API.

Use existing `inventory.read_profile_config` with the SAME explicit original budget/custody: finite MAX_RECORD, no-follow regular/current-user/single-link, before/after FD and named identity and precharged native TOML parsing. Compare `mobile_consolidation._selector_observation` before/after to the exact matching authenticated proof.prepared.selector_review row and selected source/target config. Forward the freshly verified exact _CanonicalCopy at the three fixed mapping callers; no current-global config, supplied root/empty flag or proof cache. Price temporary config/path/descriptor work before allocation, including native path helpers when no ambient accounting scope exists.

Public preview legitimately has explicit original accounting without ambient current() custody. Reuse the existing fixed precharged `_CaptureFileDescriptors(None)` composition already used by `_current_canonical_target`, with physical retirement in finally; never manufacture a fresh budget or file-source lease. Actual held paths retain their supplied exact registered custody and native profile/session checks. Add ordinary config/default/Paths/case/users_name/custom Runs/nondefault sandbox and selector-witness/mismatch/copied-proof/wrong-profile controls; qualify the original public populated import/rollback and six partial tuples without diagnostic observers. Prior47–49 and v4 artifacts remain source-bound historical evidence.


### R176 implementation completion: publication preparation and directory-only observations (before code)

Epoch53 reached native `publication._prepare` and refused `safety_scope_capability_unavailable`: its ordinary directory eligibility correctly covers only the existing persona owners. The initial R176 caller trace missed this gate. Keep that generic whitelist and all other status/schema/preserve/shared-group checks unchanged; only the already-approved fixed history candidate receives the complete native qualification below. User R176 code/isolated-test authorization covers this completion; no new ruling, role, permission, allowance or general preservation API.

Forward the existing actual sealed source archive, original source budget/journal, live MaintenanceSession and cancellation through the two internal publication delegates from replacement only. Optional private defaults and ordinary call shape stay unchanged; isolated restore and ordinary tests receive no source grant. Reject every partial/wrong-type/expired/foreign tuple before new journal acquisition. Before a durable prepared append, build the same provisional _Prepared evidence with extra materialization precharged to the SAME budget, then run the existing COMPLETE _mobile_safety_members against the actual receipt/locked parent/original archive and journal/session. Keep its source/self-lock physical separation before original journal open, committed source proof, exact config/profile/root coverage, repeated emptiness/metadata/framing, native registered custody and all later checks. Every proposed history member must exactly match. No passed member set or Boolean proof is authority. Candidate/pending evidence on refusal remains recoverable; no owner replacement effects occur.

Before provisional history observations, establish live native session and positive held selected physical-root/namespace/publication-root coverage. Use precharged descriptor custody registered in that session before acquisition. Observe DIRECTORY-ONLY metadata through pinned no-follow parents/root and fstat; reject file/symlink substitutions before any payload read. Compute the existing native directory-state/Object framing with physical retirement/uncertain-close quarantine; never call a file-reader fallback. The history member observation uses that same narrow operation with its existing custody.

Connected shared matcher correction is also in scope: for an expected native _Object.kind directory, _safety_source_matches uses a directory-only observation. Legitimate directory metadata results and every file-source path remain unchanged; a directory replaced by a file already compared false, and now refuses before hashing its contents. This narrows I/O and adds no owner eligibility. Cover the five existing call sites (two finalization, installed validation, checked originals, originals proof), ordinary directory/file positives and actual directory-to-file/symlink zero-reader negatives. Generic _observe_safety_source behavior for other callers stays unchanged.

Run actual prepare-call missing/partial/wrong-source/session controls before journal acquisition, generic all-None/ordinary/isolated preparation, root-to-file and late-substitution zero-file-reader cases, original package mutations and native close quarantine. Then the original populated public rollback including six checked-originals source-tuple controls must complete without diagnostics and under unchanged budgets. Prior53 and all failed evidence remain retained; no success is inferred from preview/staging.


### R176 implementation correction: original source completion versus new pending (before code)

Epoch64 reached the complete held source proof and found that the lower history config helper incorrectly treats _CanonicalCopy.pending as original-source incompletion. Native _canonical_evidence sets that scalar for either an incomplete original OR any overlapping pending operation, including the legitimate new replacement. Existing later_rollback._verify_snapshot_source already requires the original terminal mobile_committed independently and accepts its own new pending only under the actual held native path.

Move the scalar pending refusal to the PUBLIC _mobile_preserved_members boundary, before its existing fresh _current_canonical_target no-pending check. Keep stageNames actual public no-pending check. Remove only that scalar from lower fixed config derivation; keep exact proof/model/selector/fingerprint/witness/config/custody/budget checks. Held sourceMembers still requires the full committed original journal/cipher/manifest/native live-session/root proof, with no flag or cached evidence replacing it. Public/new-operation overlap still refuses; original source not committed still refuses. This is faithful composition under existing user-approved R176, with no new ruling, authority, role, budget or reapproval.

Move the synthetic pending-bit oracle to its actual public boundary and retain actual native pending/source-completion controls. The original public populated rollback must pass through the new pending with its committed source, complete all existing canonical/source/directory preservation assertions and six checked-originals source-tuple controls without diagnostics. Prior64 remains retained; no success follows from lower mapping alone.


### R177 — Capture the empty-history rollback from its actual scope inventory (before code)

ADR required: amend existing ADR244 and ADR126; no duplicate ADR. The source-only `budget-design-audit.md` and native69/70 failures establish that adding R176's full pre-Prepared proof to the three existing proofs exceeds the unchanged16MiB SafetyCopy source allowance. Four unchanged checks need21,916,353 bytes; overlap-only optimization cannot close the deficit. Do not raise/reset/split/refund any allowance, add decoded-record/proof caching, reduce accounting coefficients or introduce a new lock protocol.

Only on the fixed mobile canonical replacement route containing a preserved included-directory `agents.history` item, replace the separate `capture_verify_rollback` entry proof with the existing full proof inside `MaintenanceSession._replacement_capture_scope`. Keep the complete pre-Prepared proof and post-capture proof: three independent fresh complete source authentications. Derive scheduling only from the existing complete archive/budget/original-journal tuple and exact RestorePlan/LocalSnapshotSource/Inventory safety/preserve membership. This local structural branch is never evidence of a previous proof or authority. Ordinary/all-None and mobile package-only paths retain their existing entry check, call shape and inventory behavior. Mixed history/package paths authenticate both fixed dispositions at every remaining boundary.

Keep cheap strict plan/mode/target, complete actual source types, live-session and cancellation validation before new workspace effects. The capture scope retains and yields the exact `(prepared, inventory)` already returned by its own fresh `_checked_originals`; the history capture consumes that inventory for entries, capture, manifest and coverage, with no old inventory, caller result, readiness flag or returned proof token. Native `_CaptureScope` remains the sole source acquisition authority. Check candidate descriptor path immediately inside that scope, before any source payload copy/adapter capture. Keep all source predicates, before/after native journal locking, physical-source/cipher/archive/config/namespace/history checks, original empty-directory identity/emptiness, cancellation and conservative close/retirement.

This explicitly supersedes R176's promise to retain all three later checks only at the separate function-entry sample for this exact route. It is a changed early-refusal guarantee: candidate validation IO and creation of private empty work/stage/payload directories may precede detection of a source change after Prepared append, and a transient hostile change visible only at the removed sample can go undetected. No supported writer is newly admitted, and no source capture, target publication, credential application or history installation precedes the full actual-scope proof. Retain the durable Prepared/pending evidence and any private artifacts on refusal; do not clean them to simulate the former ordering.

Reuse the already-returned pair and move the existing entries comprehension; do not create a second inventory/list. Precharge1,024 bytes on the same original source allowance for new bounded local routing/result bookkeeping. Retained exact-fixture arithmetic is1,118,509 +3*5,199,077 +1,536 +1,024 =16,718,300, leaving58,916. The post-capture proof is the last consumer of this source allowance; generic later archive/journal/publication work keeps its existing separate accounting. This is a source-feasibility bound, not runtime qualification or a promise that larger profiles fit. New source readers/clones invalidate the bound and require investigation before trial.

Implement only the two connected capture functions and their meaningful tests/fixtures. Required checks: actual history3/package-only3/ordinary call behavior; exact scope inventory consumption; partial/wrong/foreign source/session and malformed plan refusal before workspace effects; wrong candidate path before source payload; source/history/config/journal/root mutation after preparation or during workspace creation refusing before capture; actual close/retirement quarantine; unchanged source-budget object/limits and separate exhaustion negatives. The original populated native85 public import+rollback must complete unobserved with canonical portrait/archive/review/binding/witness data, SafetyCopy post-import edits, source bytes and default-directory identity asserted. Keep original failed epochs and current task In Progress until these and final review/UAT pass. Existing explicit user authorization covers code and isolated tests; no real-profile migration or data deletion is authorized.


### Latest-dev typed refusal and per-chat evidence composition (before code; ab9459cc)

ADR required: no new ADR; direct composition under ADR094/211/230/244 and existing native per-chat staging. Dev7b3b2371..ab9459cccc32a616a6d24c4de4e2af8d9b5c0714 adds PR3329/3330/3331,95paths, no storage/schema/migration/.github change. Root read the complete source audit `upstream-ab-runtime-audit.md` and connected actual received-source/runtime/trace-cancellation code. Preserve all accepted native typed blocker/provider/image facts, missing-trace-request exact preparation recovery, per-chat staged evidence/receipt/lifecycle and transient reply count behavior.

Compose both rules in require_received_source: explicit snapshot_console_staged_evidence(record.session_id) AND the existing composer-only staging guard. Bind release/lease/capture to the actual received/request session at every changed caller, retaining hook_read, phone preserve_composer, no borrowed launch/attachments/prefill, exact native user-proof transfer/one-use/release and immutable target. Phone create/open remains activate=False; no cold-staging adoption, desktop selection change or release of unrelated/replacement staging. Native admission clears only the target chat's prior receipt, not its staged launch; close retirement uses ticket.session_id only after actual successful finalization.

Native missing Capture-On trace request now enters exact MANUAL TRACE_CALL recovery with reservation_status=not_established; keep frozen continuation rebuild, identity/CAS/provider/unknown-contact rules and durable accepted facts. At _cancel_trace_recovery_preparation use captured continuation.prepared.preserve_composer to select restore_draft=False for phone input. Preserve desktop defaults, durable DISCARD settlement, native trace/CAS cleanup and conservative failures. This is the existing preservation contract, not new phone decision answerability, automatic replay or permission policy.

Carry typed fields through their existing result/exception/queue/outcome/presentation/message-copy owners; do not infer causes from display text, persist transient data, or change provider contact/retry meaning. Preserve both evidence count producers before lease release, actual copy/restore/retry clearing, session-only fields and canonical citation persistence. Preserve source census/token/layout contracts and native diagnostics inventory against ab, including census minimum1316; no numeric ratchet waiver or unrelated upstream follow-up repair.

After preserving the current source and proper rebase, run fresh candidate-bound selected native typed-failure/staged lifecycle and actual phone target/staging/proof controls, plus real phone missing-trace pause/Retry/Cancel preservation (text AND revision, empty/different/equal/late edits), no-provider/unknown-contact/stale-preparation and default desktop behavior. No historical pass aggregation or full suite. Root owns later whole integration review,15-case actual retained-native UAT and draftPR update. Storage R177 remains separate; no source work occurs during live epochs.


### R176 installed selector lifecycle completion (before code)

The original80 and bounded diagnostic81 both pass the complete R177 SafetyCopy source checks, then installed validation rejects mobile_canonical_selector_review_required and native publication reverses. The original mobile selector witnesses name the old config inode; native replacement publishes content-identical config at its recorded new inode. This is an implementation lifecycle mismatch under existing user-approved R176 and ADR126/244, not a new disposition, owner, role, permission, allowance, lock or phone API. R177 and strict original preview/staging/capture witnesses stay unchanged.

Adopt ONLY V2 of r176-installed-selector-proposal.md (SHA256 2d6dd1773bdf0fe20a09b6e1fc708c16e3e703d68e594ad26e953b19bf0e35d1). The frozen V1 fresh-current-journal/FD forwarding is rejected: one current64-event203030-byte parse costs7207204 units; repeated per-selector reads waste the fixed bound. Use the native installed owner's EXISTING current EX-held journal/records, typed receipt/Prepared/descriptor/source proof and already verified private config copies. No new current-journal parse, returned witness map, success token, borrowed FD, callback, frame, source-proof rewrite or cache crosses the boundary.

At that owner, uniquely match each needed real history config dependency and original selector row to actual restored logical ID/path, descriptor row, published artifact/progress and installed_paths. Keep original ancestor witnesses and content fingerprint exact. Observe the recorded new leaf identity with only native-supported mode: private0600 before metadata application or exact receipt-bound applied mode during an interrupted native metadata phase; an existing installed_validated record requires its exact unchanged metadata proof. Require stable full current mode/identity/content before and after reading ONLY the existing receipt-bound private config copy under this work directory, with no-follow private ownership/link/size/hash and actualFD/named-path continuity. Existing native verify() still surrounds preserved candidate production and metadata finalization. No payload read from an unbound original locator is added.

Only finite immutable (config logical ID, exact bytes) data flows down for pure native default-root calculation. Recheck exact dependency/selector membership, bounded size and original fingerprint; parse through existing inventory._parse_profile_config and reuse native profile_paths rules without duplicate selection behavior. Byte data grants no source scope or evidence of publication. The installed producer owns physical transition validation; _mobile_source_members still freshly validates registry/bindings/selected profiles, and actual held source scope plus repeated empty-directory proofs remain. Ordinary None input keeps its original live selector witness path and existing call shape; public preview/staging/allthree SafetyCopy proofs never supply installed data.

Move the ONE existing installed preservation budget and its existing registered metadata descriptor custodian up to cover these added byte/private-path/selector reads, forwarding that same budget/custody through supported fixed helpers. Reserve actual tuple/bytes/parse/model/path/hash resources BEFORE materialization; no extra issuance/reset/refund, global repricing or source-phase capacity change. Register before acquisition, retire/remove only after successful native close; ambiguous close retains hold and cannot retry through a fresh owner. Existing member capture scope/custodian stays native. Ordinary/package-only/default behavior remains. Four production files only: publication.py, later_rollback.py, mobile_builtin_preservation.py, mobile_empty_history.py, with meaningful tests.

Require real installed transition and original-proof immutability, strict default same-byte inode substitution refusal, unique two-config handling, wrong/cross-profile copied data and current evidence, source/private-copy byte/inode/mode/ancestor/symlink/link/late mutation failures, private0600 versus applied-mode/revalidated-phase behavior and actual uncertain-close quarantine. Then original public populated operation must complete unobserved under unchanged limits. Previous failures remain failures and arithmetic is not qualification.

Test-only AC4 completion also adopts r177-post-import-safety-row-control-proposal.md: preserve the original scenario; use a separate named scenario sharing its helper to write a real admitted post-import note before rollback preview. Assert live rollback removes that new note, and directly query the exact row/title/body/version from the retained encrypted SafetyCopy, selected by the actual returned journal operation ID. Use native _locked_copy/_acquire, bounded inert extraction into absent protected-root-safe private output, and actual readonly restricted copied-owner schema validation/query/physical close. No raw SQLite opener, live-profile validation-role loan, extra restore, ciphertext mutation or artifact cleanup. This is existing Task36766AC4 verification, not new product code or permission. Final whole integration review/UAT and real-profile exclusion remain.


Test-only SafetyCopy precision before code: use native update_conversation on the existing canonical archived conversation with exact expected_version, after ALL original post-import assertions and immediately before target preview. Keep original/edited full rows; after rollback require original live row and edited full row in exact retained encrypted SafetyCopy. This supersedes the earlier add_note/absence alternative and directly proves preservation of an edit to existing data. Native locked acquire/inert extraction/read-only restricted copied-owner validation and all source/authority/root/budget/no-real-profile constraints stay unchanged.


### Latest-dev physical speech preparation preservation (before rebase;2acbcd42)

ADR required: no new ADR; preserve accepted native ADR284 and existing mobile ADR244. Devab9459cc→2acbcd42f3e7b07fd122f5f6dc6b22e7385f10c5 adds PR3332,26paths and no DB/Backup_Recovery/schema change. Root FULL-read upstream-2ac-runtime-audit.md and native ADR284; current three speech implementation files are byte-identical to ab. Preserve the additive model guard and all native service/controller/session callers on proper rebase. No phone speech API or change to runtime ownership is introduced.

Keep the exact retained physical preparation daemon/service/transcriber/events and process-wide admission through native warmup, capture startup/publication or actual retirement. Logical Cancel/screen teardown never proves physical completion. Preserve capture cancellation checks, nonjoining release, actual maintenance_ready and failed-cleanup fencing. Propagate controller maintenance_ready through dictation session readiness before existing service readiness. Browser disconnect remains exact view/subscription detach; it never disposes this physical owner or retained runtime. Phone Stop remains exact turn/run control with truthful unconfirmed physical exit, not microphone/model control.

Final upstream DOES NOT override HF_HUB_DISABLE_XET; preserve the user's environment. Existing production download_progress_probe returns None, so opaque loading has no automatic stall bound and can retain admission until process exit. Keep positive-artifact attribution, bounded plain failure/10-second markup=False toast and narrow lazy tqdm repair; no global transport/default change or unrelated native follow-up repair. Preserve historical native qualification limits and no numerical ratchet waiver.

Merge native diagnostic entries with current feature entries (voice input42/digest527c446b948fe052faf5, model_download_guard1/digestc816a93c2246acba0b5a), then validate final actual source. After rebase run selected installed-stack private/no-download/no-microphone physical preparation/cancel/cleanup/readiness/source/diagnostic controls from the audit, plus existing phone detach/reconnect/exact Stop controls. Prior source audit is not runtime evidence. Final static/review/15UAT gates remain; no full sweep/dependency install or real profile.


### Current-dev missing trace-request Retry composition (before code)

ADR required: no new ADR; direct implementation correction under existing ADR094/230/244. The actual named-workspace phone/native gateway path rebuilds the frozen Capture-On request, then rejects the controller's retained missing-request error as if it were a gateway boundary. Source inspection and bounded post-outcome104 confirm: resume raises exact TraceCallPersistenceError(reservation_status=not_established) with boundary=None before gateway binding; the pause stores that object; successful _restore_missing_trace_request replaces its continuation without consuming that marker. Gateway correctly requires exact accepted-preparation ownership for every non-None recovery boundary.

Only the current missing-request TRACE_CALL/Capture-On continuation may consume its exact controller refusal marker. Before rebuild require exact TraceCallPersistenceError, reservation_status not_established and boundary None from that preparation's existing map. Use unchanged frozen continuation/provider/destination validation and request builder. Under the existing durable preparation lock require original continuation identity AND the same marker identity, publish the rebuilt continuation, then remove ONLY that marker. Failed rebuild or missing/replaced/unknown/established/foreign marker refuses and retains the pause/current evidence. No gateway change, rearmed user proof, borrowed boundary, new token/admission, dispatch replay or retry policy; normal native fresh reservation follows. Genuine gateway construction_failure/unknown-contact/established-boundary verification remains unchanged.

Add actual named-workspace phone Retry and failed-rebuild/Cancel draft-text+revision controls through the real gateway, exact-marker identity/status/missing/replaced negatives, and retain native desktop/unknown-contact boundaries. 102/104 are reached failure evidence; controlled setup is labeled. Native DISCARD on this first newly saved send removes its transient current-session user row and rebinds pre_send_conversation_id=None, so tests must follow that actual contract rather than demand retention; unrelated saved history is unaffected. Root source/proposal review precedes the edit; no new architectural ruling or permission is required within the authorized current-dev integration.


### Native dev62a video Stop preservation

The final dev integration preserves PR3333 typed video cancellation: cancelled, refused, deleted and unconfirmed stay distinct, and refusal alone proves neither remote running state nor billing. Native generation/Regenerate retain draft handling, publication fencing and physical cleanup. The independent phone Stop remains exact turn/run; no new phone video API, provider policy, storage/schema contract or physical-exit promise is introduced. Retain both native and feature diagnostic/census entries. This is direct accepted-native composition, not a new architectural decision.


## Canonical saved-session Canvas classification amendment (2026-11-02; R180)

Canonical saved Console session IDs may equal their persisted conversation IDs. Equality is never a temporary-storage discriminator. All four native Canvas scope factories capture immutable actual Console session ephemeral state; NativeConsoleCanvasAuthority refuses unknown or non-bool state. This is classification only and grants no new owner, capability, path, source or permission. Existing active-owner, branch, incarnation, promotion, persisted reachability and disposal checks remain mandatory. Captured classification participates in scope, selection, publication, awaited import/render and native bridge revalidation, including same-ID state transitions. Only a proven existing temporary-to-durable native promotion with its exact retained owner may carry a selection across that transition. Legacy data-only scope constructors may omit the fact only outside native classification, where their existing explicit lower-owner contract remains unchanged. No client-provided field, missing-owner fallback or guessed ID rule may assert durability. No transport, schema, work budget or numeric limit changes.

Evidence: the original unobserved served125 traceback reaches the real card handler after successful saved load and fails native read with temporary=True for a canonical durable session. Preserve canonical session IDs; correct the two classifiers and all captured-state guards. The semantic patch and existing fixture obligations are reviewed before release; original125 is functional RED, not a new constructor-setup failure. Native88 database and send-start contracts remain unchanged; source-bound126/127 separately qualify30 native controls and both public populated rollback/edited SafetyCopy scenarios.


## Native model-call cancellation identity amendment (2026-11-02; R181)

Every model call within a real AgentService run uses that run's exact final LoopDeps.should_cancel predicate, including the already composed child Event, configured parent coupling and automatic-chain kill/deadline checks. Bind it in the existing native run context alongside validated run identity before entering model scope/run_agent_loop, and restore it on every exit. Capture that exact callable synchronously on the requesting agent thread before scheduling provider work. Silent-provider watchdog and received-chunk cuts use the same captured predicate. Prompt text never chooses cancellation ownership; native primary redirect remains primary-only. Existing RunModelScope callback signatures and child model lifelines remain unchanged.

A completely absent native actor and binding retains the existing direct-adapter legacy behavior. Missing, partial or mismatched native state refuses before provider I/O and may never fall back to a parent predicate. This transfers an existing rejection probe only; it grants no execution permission, owner, source, path, budget, retry, deadline, thread or storage authority. A surviving child retains its own native Stop Event; configured coupled/inline children retain their original coupling. App/session shutdown continues through existing explicit child cancellation and physical retirement.

Whole132 preserved14P1F733.67: worker A's actual native record reports two empty model responses then stuck after parent Stop. Existing provider monitoring did not record yields or callback values, so those are not invented. The source's parent-probe/child-predicate mismatch must receive a deterministic real service/adapter RED/GREEN before qualification; the native empty-response threshold and original done/exact-reply assertion remain unchanged.


R181 physical-caller disposition before code: synchronously capture the existing native AutomaticWorkContext only for a valid native cancellation binding. Its actual ledger AgentRunsDB uses existing operation_owned_connection for the finite provider coroutine on the provider-loop thread; borrow pre-existing registered handles and retire newly acquired/replaced handles on that same caller before its model future completes. The scope adds no SQL transaction across an await. Existing Goal check/owned_goal_storage still retires Core/Runs/Workspace acquisitions per probe; nested ownership defers the same Runs handle to the outer finite caller. Admission remains in the original agent_async_worker_guard. Physical close failure propagates through native custody/held leases and never becomes False or a fresh acquisition retry. The original captured deps callback is delegated without replacing automatic checks or caching success. Do not repeatedly reopen a fresh SQLite handle per received chunk. No fourth production module or new lifetime registry is required. Real accepted automatic/Goal kill or deadline plus provider-thread handle retirement is mandatory qualification, not inferred from callback identity.


### R184 — Separate explicit cold bootstrap from steady-state connection waits (before code, 2026-11-02)

The isolated original direct cold journey142 captured native ControlProtocolError `connection_deadline_exceeded` at bootstrap after5.327826 seconds; the original UI assertion then failed, the same child later served admitted snapshots and exited0, and no ticket/Create command occurred. The temporary diagnostic was byte-exactly restored. This establishes142's cause;141 retains its uncaptured native reason and is not retroactively given that exception.

Installed textual-serve1.1.3 AppService.start returns after process creation and scheduling its run task. The native child starts its authenticated control client only at App.on_mount, after imports/App initialization. The shared mobile adapter incorrectly uses its ordinary5-second connection deadline for explicit cold startup.

Only `_owner(start=True)`, used by explicit authenticated/CSRF-protected host bootstrap after cutover, receives a fixed named20-second connection wait. Ordinary discovery/reconnect and broker requests keep5 seconds; the UI's original30-second enabled assertion remains unchanged. This is one awaited native connection, not repeated POST, command retry, polling or an optimistic admission receipt. Actual snapshot execution admission remains mandatory before host publication; no chat/ticket/provider effect precedes it. No configuration option, dependency, protocol, schema or numeric-governance exception is added.

Capture the selected native host/child before the startup wait and revalidate current registry ownership, closed/disposed state and broker-issued host identity after awaited connection/snapshot work. A successor cannot complete the old gesture. Keep reads/reconnects nonstarting and preserve the retained child's lifetime when a requesting browser disappears. Native shutdown, cutover refusal, broker connection errors and unproved admission still refuse normally.

Qualification must first fail against unchanged production with a real authenticated broker/client and native App handler whose connection arrives after the old5-second deadline. Then prove the same source-backed case, actual native admitted identity and one Create effect after the correction. Cover never-connected bounded refusal, ordinary discovery's unchanged nonstarting wait, shutdown/owner replacement and unadmitted native state without effects. Run original direct and proxy cold UAT with unchanged assertions/guards, then the whole15 targeted file on committed corrected source; preserve failed141/142 separately. Obtain scoped independent review and update draftPR3345. Module-size/startup-census limits remain unchanged under R178.


### R186 — Fair output and stable exact decision interaction (before production, 2026-11-02)

Actual component150 RED proves two defects on unchanged production:100 small buffered callbacks falsely detach an already-waiting receiver; shipped mobile JS replaces the current question input during public pointer-down/up when only another Chat attention count changes. Later command assertions were not reached in RED. These are source-backed defects, not retrospective proof of whole148/diagnostic149 causes.

Add one asyncio.sleep(0) after successful bounded enqueue. It gives runnable receivers a turn without waiting for browser/network acknowledgement, creating another task/buffer or changing exact64-frame/1MiB overflow refusal. Slow/blocked consumers still detach; cancellation/generation replacement cannot alter successor/native child ownership.

Keep the strict decision-form key: exact current Chat target, complete native round metadata except existing answerable, and recoveries. Actual target/epoch/incarnation/run/round/body/options/recovery changes still withdraw old answerability and replace controls. Unrelated Chat attention updates refresh the existing overview independently while preserving current form/selection/text/pointer. The overview gets one UI-only signature for exact current target/title, round kinds and complete Chat rows; identical refresh preserves its buttons, while changed metadata refreshes callback identity. This render key is not persistence or command authority. Existing disabled-state, native ticket/admission, stale-round rejection and no-replay rules remain. No CSS/token/copy/theme/API/schema/configuration/permission change.

Adopt only the two-file fleet150-proposed-production-v2.patch and overview amendment after the completed frontend policy reads. Qualify direct GREEN in both installed browser engines, preserved answer/exactly-one original-round command, unchanged-overview pointer navigation, exact frame/byte caps with a truly stalled receiver, cancellation/replacement during yield and target/round/uncertainty negatives. Then run one original unobserved full fleet case with original assertions/deadlines/guards. Root gates source/evidence, obtains focused review, commits and releases final whole15. Preserve prior failures separately; no full sweep, broader design drift, dependency/real-profile/cleanup or numeric-governance waiver.


### R189 authenticated startup before heartbeat (pre-implementation)

ADR required: yes, existing ADR amendment
ADR path: backlog/decisions/244-shared-console-ownership-and-mobile-supervision.md
Reason: Correct the existing native terminal upgrade/startup service boundary while preserving current auth and retained-child ownership.

Actual155 reproduces a healthy client answering one native Ping/Pong then closing1006 while awaited startup remains pending, with one child/no ready frames. Adopt only startup155-proposed-production-v2.patch (SHA cc83c412ed07ade7e42fa2fe6c048d1385b1000057f3cc6fc8cee5c28f267c98): native can_prepare rejects malformed upgrade before child effects; same server-admitted profile/shared shielded start precedes prepare; native touch_session and exact registry/host checks precede upgrade. Pre-upgrade auth refusal401, unavailable503, native HTTP exceptions propagate; only prepared sockets are closed. Existing heartbeat15/Pong7.5, sole receive loop, generation/64frame/1MiB limits, established revocation/expiry channels, agent lifetime and permission/admission stay. No retry, timeout increase, input queue, helper or new authority.

Qualify original slow-start node GREEN and minimum malformed-upgrade, revoked/expired pending start, cancelled observer/same-child reconnect, held-start shutdown, and established takeover/logout/expiry/Canvas controls using native fixtures. Historical148/153 causes remain unobserved and154 remains a diagnostic pass without qualification credit. Root review of final diff/evidence and focused independent correction review precede commit and one unchanged original whole15 acceptance. Numeric limits remain unchanged; Task stays In Progress.


### R145 current-dev qualification extension (2026-11-03)

Extend R145's public-entry qualification to the committed-Chat/next-Workspace rollback case and the Chat/Runs commit-before-retirement process-death cases. Use actual `RecoveryService.preview_mobile_consolidation`/`start_mobile_consolidation` and fresh-process `start_recovery(action="finish")`; each production worker issues its existing coupled 4 GiB coordinator/16 MiB native pair. Tests must not attach a pair to private helpers, supply a public flag, alter accounting, skip checks or claim private-path parity.

Preserve the same populated graph, exact three-owner receipts, original encrypted captures and physical source claim, unchanged source bytes, rejection of committed Chat replay, actual cold exit73, original180-second children, native guards and unreviewed authority holds. The original same-captured-object `already_attempted` denial remains required in the proportional private preterminal three-receipt component. Retain native default/coupled exhaustion and private unframed16 MiB,30-second/5M-step checks; no universal private whole-operation fit is promised. The 20 original checks are mapped in the retained review packet.

The original207106-pass/3-failure matrix,211private resource refusals,212diagnostic-only pass and219failed private-frame experiment remain source-bound historical outcomes. The unfit frame was preserved and reverted; no production optimization or private allowance change is included. New public qualification must pass before these whole-operation acceptance gates close. Existing R122/R126/R130/R145 contracts govern; no storage, authority, interface or resource-limit decision changes.


### Current-dev borrowed roster snapshot correction (2026-11-03)

An enabled agent-definition roster still requires a fresh committed imported-owner receipt snapshot. When the exact writable, file-backed native AgentRuns owner already has a borrowed transaction, use its existing independent read-only participant for that snapshot; preserve the caller's connection, transaction and uncommitted changes. Never advertise an imported definition by trusting uncommitted receipt or hold deletion. The original nonborrowed snapshot path is unchanged. Memory, read-only and subclass borrowed cases remain refused. The owned reader must be physically closed and the original execution owner/path rechecked before rows publish; uncertain retirement refuses publication. A failing read-only constructor also closes its opened native connection. Existing admission, quarantine, 16 MiB accounting, permissions and ownership checks remain authoritative; no new issuer or relaxed resource limit is introduced.


### Current-dev private component qualification scope (2026-11-03)

The private derivation/no-effect component case uses real native source records from all three store families and one explicitly unproved physical snapshot. This focused graph witnesses the original 16 MiB allowance, reader/claim/custody retirement, refusal before writes, nonrenewal and cohort/reissue checks. It does not establish a universal private graph fit. Whole-operation fault/recovery qualification uses the genuine public workers and their existing coupled allowance under R145. The earlier malformed full-fixture conflicts and bounded resource refusals remain failed historical evidence; changing this atomic fixture does not relabel them as passes or relax a production limit.


### CI ownership correction (2026-11-03, before source moves)

Bounded event projections belong to the existing Chat value/projection owner,
not the Web transport. Native receipt construction and mobile declarations
belong to recovery consumers; DB retains literal decoding/catalog policy.
The fixed materialization value budget and its single weak provenance registry
belong to existing recovery value contracts; they confer no path, source,
SQLite or execution authority. Installed literal table/identity catalogs belong
to the existing DB import-policy owner. Exact generic UTF-8/opaque validation
belongs to the existing pure text utility; Canvas retains canonical aliases.
These moves preserve all native checks, live patch ports, accounting, quotas,
annotations and caller behavior. They neither authorize new roles nor waive
layer, size, startup, source inventory or final qualification gates.

The instrumented component epoch 241 completed under the original limits with
29.27–29.78 seconds remaining at plan entry and no expiry. Earlier deadline
failures remain retained; instrumentation is removed before release runs, and
this single passing diagnostic is not a claim to have fixed their timing.


### Ordinary leases and installed recovery coordinators (2026-11-03)

Ordinary execution leases have one DB-layer class and registry; Chat exports
the same objects. Consolidation-specific acquisition remains in the existing
native operation and retains exact scope checks, FD/stream custody before lock,
post-lock hardening, retained use and final native revalidation.

The existing profile-path owner performs complete selected-cohort preflight;
config supplies one atomic snapshot and explicit native overrides. The whole
custom-tokenizer service belongs to Chat, with its old Utils path aliasing the
same module object so live manager/flag patches retain one namespace.

Installed recovery core/SQLite coordinators and complete semantic validators
belong to Backup_Recovery. DB keeps literal installed catalogs, transforms and
physical checked capture. Compatibility entry points expose whole operations;
source-role registrations and literal-path/persistence inventories follow the
actual implementations one for one with unchanged IDs, target kinds, flags and
native checks. Layer compatibility rows may only follow the existing whole-owner
move rule with at least as many obsolete rows removed; no numerical limit rises.
Every new canonical module counts under the unchanged startup/source gates.


### Imported RunLog service ownership correction (2026-11-03)

This supersedes the earlier unreleased DB-method interface.

The domain service
`Backup_Recovery.mobile_imported_run_log.read_imported_run_log_page(database,
mapped_run_id, operation_id, source_fingerprint, *, cursor=None)` accepts only the
actual admitted canonical AgentRuns owner. The unmerged feature's forwarding DB
method and DB service module are removed; no DB-to-domain shim remains. This is a
whole-service ownership correction: the one canonical `_PinnedHistory` class,
`_ACTIVE` and `_QUARANTINED` sets live together with native enrolled leases,
retained archive inventory, descriptor/iterator custody, verification and paging.
`Agents.run_log_paging` imports that exact class object. Existing DB connection,
owner, committed-receipt and private-SQL policies remain unchanged. No caller
root/path/manifest or maintenance HistoryFiles object supplies runtime authority.
Committed identity and actual per-root framed membership resolve original IDs.
Root ownership, historical MANIFEST references and actual frames are distinct.
A healthy root owner may locate its own filtered (empty if descendant-only)
evidence; it never inherits descendant frames.



### Cold remote configuration presentation dependency (2026-11-03)

The existing served App boundary supplies the stock metadata loader to the
native remote command owner. Send executes it through the original physical
preparation-read observers and exact revision/currentness checks; the unchanged
installed cold source capsule remains the acceptance proof. The callback is an
internal presentation dependency, never client/archive data or a permission grant.
Missing metadata dependency refuses Send before input custody; other controls
do not require it. No widget, trust service or configuration owner is constructed
by dependency composition, and no native source guard or resource bound changes.


### Final profile/validation ownership and current native catalogs (2026-11-03)

The complete preview-lineage classifier/cohort operation belongs to the existing
profile-path owner. Its DB path exports the same canonical operations for native
constructors; their physical openers, roles, expected identities and finite
bounds remain unchanged. Original lexical accounting, scope validation, stat
and SQL/error behavior remain exact. The one visible old-path shim row follows
the existing whole-owner move clause: the integrated allowlist changes from
4 added/12 removed to 5 added/12 removed, net seven fewer rows. This is not a
numerical exception. The actual layer/stale-row guards must verify composition.

The coordinated warm-start preflight reads the selected Runs schema through
the profile-path owner before importing the Runs repository or its execution
and log modules. The direct Runs constructor uses the same check before
writer setup. It retains the native `db.agent_runs.read` connector, file
identity, WAL visibility, five-second limits and connection close. Chat and
Workspace consult the canonical classifier directly. The existing DB
compatibility exports still resolve to the same operations. The transport
inventory records the relocated call under the same classification.

The complete restricted candidate-validation coordinator moves into the existing
SQLite validation owner, with its DB public contextmanager retaining the same
signature and forwarding. Native DB connectors/outcome objects remain live
bindings. The recovery.validation/C86 source location follows the actual operation
one for one; target kinds, flags, capture custody, restriction identity, cancel,
retirement order and twelve existing callers retain their contracts. Exact
source/coordinator/wrapper and closed transport-census negatives qualify the move.

ADR-223's installed RAG embedding cache adds a second exact schema-zero catalog
with its native table/index. The original five-object zero remains valid; the
new seven-object zero is accepted only in its exact installed form. No version,
unknown-column, partial-schema, migration or resource rule is relaxed. Native
cache values and unchanged validated bytes require fresh runtime evidence.

The global persistence table remains conservative discovery, separate from
source-role qualification and complete backup coverage. New or expanded uncertain
source/count candidates are unsupported pending owner review; removed rows remain
explicitly retired history. Recording these facts grants neither permission nor
backup coverage/exclusion. The existing exact census and native unknown/unsupported
refusals remain enforced.


### Captured authority accounting and existing manifest data (2026-11-03)

R122's roles remain authoritative: public held discovery uses its original
coordinator, and direct CapturedSQLite authority reads and semantic proof use
the original native 16 MiB child. Public child reservations debit the original
coupled aggregate atomically. Private generic inventory, installed-owner
discovery and partition projection preserve their original metadata accounting
role (`None`), consistent with R95's exclusion of retroactive R/I/C accounting.
That result requires the actual registered native reader, its original non-None
16 MiB counter/admission, exact child and four-resource binding, current marker
and native custody. It is never an ordinary fallback for a missing or changed
reader/counter/ledger. The reader's counter is neither cleared nor delayed.
Direct raw reads, selector/TOML proof, payload/four hashes/buffers, JSON and
native persona/permission semantics, document/member/provenance/result indices
and ledger bookkeeping retain explicit original native accounting. Complete
fresh inventory/projection/namespace/source checks, independent Archive/SQLite
limits and physical retirement remain mandatory. No counter is reset, renewed,
refunded, replaced or loaned to another role; no phase flag selects a larger role.

The live native reader already retains the immutable manifest reconstructed
from its authenticated canonical archive. Authority proof may reuse that data
without reconstructing the same full manifest for each reference. It must
derive the association from the actual native reader, require its exact
canonical sealed archive and manifest member, and requalify the partition,
original capture, encrypted/plaintext and manifest bindings. Preserve all four
fresh whole-archive hash checks around the actual payload read, cancellation,
native descriptor/name custody, payload size/digest and final source checks.
Persona and permission semantics are recomputed for every reference. No caller
supplies a trusted document, readiness flag or cached approval verdict. Generic
archive verification retains its existing contract.

Preprice every remaining representation before allocation. Budgeted hashing
uses unbuffered FileIO and one local bytearray/view, avoiding an implicit stream
buffer and a new view for each full read. The same original counter admits the
1024-unit context and actual workspace width, then 512 before each read. Full
reads reuse the prepaid view. Partial reads admit a 256-unit view before slicing;
EOF retains its additional 256-unit charge. Partial reads and EOF therefore keep
the original 768-unit total. Ordinary unbudgeted hashing keeps its original
buffered stream and call shape. All four fresh hashes, cancellation, identity
checks and native custody remain. Only actual removed full-view allocations earn
the 256-unit credit; no allowance is raised, renewed, refunded or loaned.
Concrete source review and original-limit native qualification are required;
failed epochs remain retained failure evidence.

The original complete private authority sequence is retained for both selector
configurations, including its warm-valid, malformed/inactive/missing reference,
raw-policy mutation, redaction, no-write and retirement assertions. It also checks
the actual original 16 MiB counter and absent aggregate parent. The provisional
split fixtures and custom seeder were removed after both complete sequences
passed with the original limits. Source-level parsed data reuse does not reuse
an authority verdict or replace fresh verification.


### One held private-copy scope for a member proof (2026-11-03)

The measured native authority case exceeded the original SQLite deadline while
two full member-discovery/projection pairs took 25.224 seconds. Preserve the
original 30-second/5-million-step guards and both complete fresh installed-owner
discovery passes. Within one member proof, retain one actual native-issued
DiscoveryScope and its existing private SQLite image data across inventory
discovery and partition projection. Retire it physically before the member
proof returns. No Inventory result, membership or authority verdict is reused.

An existing child may be borrowed by capture inventory only after the exact
active captured reader, admission, selected partition, current child, four
resource identities, original accounting role and native custody are checked.
The general nested-discovery refusal remains unchanged. Existing private-image
reuse must recheck original main/WAL/journal identities; retain source
verification immediately after discovery and final verification/cleanup after
projection. Every owner, namespace, selection, raw policy, seal and final source
check remains fresh. Missing or changed child/counter/ledger/custody, uncertain
retirement and cancellation retain their original refusal and holds. No
connection deadline, accounting coefficient, limit or permission changes.

### History census composition with the original held-discovery role (2026-11-03)

Epoch287's actual public history census refused mobile_preview_budget_changed because the retained-name proof's native16MiB argument was forwarded into a generic inventory held by the original public coordinator. Preserve the generic preview's exact counter-equality refusal. The scoped history member producer authenticates its actual current reader/admission/pair/custody before document debit; only when that authenticated original public coordinator is present must its incoming native proof argument equal the reader's original issued counter. Existing private pure diagnostic calls retain their separate bounded16MiB argument/default behavior; no budget is constructed, replaced, reset, renewed, refunded or loaned by this correction.

Selector/TOML proof, the once-selected immutable RunLog-name data, document/member/provenance and Run framing retain their original explicit native proof allowance. Only the complete generic inventory inside the actual issuer-created DiscoveryScope receives that child's original coordinator accounting. A legitimate private metadataNone result preserves its existing explicit native data argument; it requires a present actual child and the native helper's full exact reader, admission, canonical pair, four resource identities, active registry membership and custody/uncertain-close checks. A missing child marker is never passed as the helper's optional childNone role lookup and never selects an unaccounted fallback.

The fixed RunLogs consumer may compose the already selected frozenset data with this same authenticated child. Scoped input retains its explicit non-None counter requirement: a missing counter refuses before ambient accounting lookup, without charging either original counter or manufacturing a default. Only ordinary non-scoped metadata retains ambient default inheritance. It must bind the supplied exact current native reader, source-selector context and actual child through the existing native checks, including when metadata is legitimately None. Ordinary preview/no-scope/scoped-name refusals remain; wrong or missing scope/child/counter/resource/custody and uncertain retirement still refuse before generic adapter work. Names remain derived data under their existing type/flow contract, not a permission or a newly authenticated value ledger; no reselection, registry, ready flag or caller authority is added.

Every fresh inventory, namespace, source/selector, native row and archive/frame check, original counter coupling, cancellation, physical retirement and before-effect fence remains. The original16MiB native and public aggregate allowances and all SQLite/time/resource limits are unchanged. Real public and private native guards, original pure-budget compatibility and exact-source qualification are required; retained failed epochs are not completion evidence.


Qualification clarification, 2026-11-03: captured authority's local source and member consumers must authenticate the actual non-None issued discovery child before work, retain its original reader and coordinator role through generic discovery/projection, and refuse marker loss before I/O or allocation. Late retirement refusal does not authorize earlier unpriced work. This corrects an omitted precondition within the existing boundary; it creates no issuer, permission, counter or fallback role.

Installed schema comparison may retain a per-invocation ordered tuple of integer catalog row IDs as data. The original 10,000-entry/8 MiB catalog bounds precede a prepaid, count+1-limited projection with exact cardinality. Every original ordered SQL literal and alternative is freshly compared by row ID, with the same candidate filtering, native restrictions and cursor closure. No SQL text or validation verdict is cached; no allowance, deadline or VM-step limit changes. The real-SQLite regression exercises the original native 5-million-step/30-second guard.


The composed run preflight may omit the integrated planner's temporary `native_run_goal_handler_and_complete_closure` duties, which its caller immediately discards. A private, strictly Boolean default-on switch preserves standalone integrated planning; only the composed run handler disables that pass. All 22 source tables remain covered by the actual 15 run and seven Goal handlers with their native reads, semantic validation, closure and hold checks. No actual remaining read loses its checks or charges. The nested `plan.integrated.pending_duties` omits only those discarded temporary tags; final run duties and nonmatching integrated duties retain their contract. Neither planner gains completion authority: both `require_complete()` refusals remain unconditional. No read/verdict cache, scope, grant, deadline or allowance is introduced.


The native writer may retain bounded immutable SQLite page DATA for one lexical composed preflight. This narrow data lifetime is permitted only around `_consolidate`'s `_plan_runs` call and uses its exact original `admission[2]` native16MiB counter, with unchanged public aggregate coupling. Standalone diagnostics remain unframed. `_CapturedSQLite.page` and every remaining physical read retain their original pre/post scope, source, candidate, cursor and limit checks. Semantic, absence and version verdicts are never cached; validators rerun on every consumption. Data consists only of original immutable native columns/scalar-row tuples, with fresh caller dictionaries and no raw data added to IdentityPlan, journals, receipts or metadata surfaces.

The captured-reader owner keeps one DATA resource in its original resources list, with an exact expected self/origin binding. The native `_sqlite_reads` issuer initializes a private reader-owned slot to present None. During the span that slot, a ContextVar and the unique original-list resource must identify the same exact live owner. Native reader/session/admission/counter pair, member/connection/custody identities, exact selectors, cancellation and original restriction predicates authenticate before lookup or clone allocation. Missing slots, closed/foreign objects and every independent or pairwise association loss refuse before new data work; no invalid-present state selects an ordinary fallback. This adds neither a session scope nor a global grant registry. Arbitrary coherent rewriting of all three private issuer associations is outside the early-detection claim; the independently retained lexical expectation must still withhold the plan at exit.

One real MISS representation is charged once against that original native counter before retention. Relocating the corresponding caller scalar charge is not a credit or refund: the same actual allocation is funded once on the same counter. Hits share immutable scalar objects and omit only absent body-copy work. Every fresh frame, binding, key, cache entry, helper carrier, list, dictionary, tuple and retained reference is prepaid, including consumers whose old optional counter is None. Outside this lexical writer span, existing fee branches and separate bounded diagnostic counters remain unchanged. No allowance is constructed, increased, replaced, reset, borrowed or replenished.

Use the unchanged `_check_plan_candidates` at entry and successful exit, retaining its full all-member physical/digest/deadline proof and existing inner checks. No plan may escape to handler/effect preparation until exit succeeds. Early DATA retirement closes the owner and clears only original cached data authenticated through surviving native slot/context/resource associations, while retaining closed slot/resource/origin evidence that makes later use refuse. If those associations are ambiguous, release of the original data waits for the guaranteed issuer-local lexical cleanup; a replacement pages map is never cleared. Only lexical final cleanup may remove its exact associations after proof or failure handling; it never clears a replacement owner or alters file custody. Exceptions clear retained data and withhold the plan. This is reuse of previously read DATA, not a cached validation or a new read/write permission. Actual original16MiB private/public tests, physical retirement and unchanged native30-second/5-million-step checks remain required qualification.


### Preserve exact native SQL through ADR renumbering (2026-11-04)

SQLite retains comments inside CREATE TABLE SQL. Upstream ADR-147→344 reference edits therefore create a second native fresh AgentRuns format without changing its schema version. Recovery and mobile consolidation retain both complete, independently qualified v21/v23 table pairs and both fresh v22 chain lineages through the existing descendant transformations. Historical147 data remains literal; the current native constructor keeps344. Exact SQL equality, version checks and all unknown/mixed-format refusals remain enforced. No comment normalization, per-table cross product, schema relabeling, permission or resource-limit change is admitted. Frozen pre-renumber native SQL supplies independent regression evidence, alongside current-constructor and original migration controls.


### History revalidation materialization correction (2026-11-04)

The actual interrupted-publication finish in qualification361–363 reaches the original native16MiB limit while the required inverse inventory remains intact. History qualification currently reparses and canonical-serializes the retained frozen manifest twice. Preserve its first generic verification, including `checked != document`, before any retained-data optimization: the RowData origin is issued after acquisition and cannot authenticate a pre-frame model substitution. Only the existing registered native RowData lifetime may reuse that successfully validated immutable data for the late verification. Require the same current archive tuple, source, owner, partition, encrypted/plaintext/manifest provenance, cancellation and custody, with two fresh budgeted whole-seal hashes. Unframed callers retain both generic verifications; the native path retains all four physical hash passes. No new acquisition issuer/registry/token, public flag, generic verifier option, saved inventory, parent substitution, refund or larger bound is introduced. The complete fresh inverse inventory and all payload/effect checks remain authoritative. Actual fit remains unqualified until measured with substitution, mutation, binding-loss and accounting controls.


### Ordinary mobile change hints preserve confirmed input gestures (2026-11-04)

Epoch373 retained a cold-phone Send with no effect request. A passive natural probe375 passed and does not establish that occurrence's cause. Controlled real-asset browser probe377 established a separate concrete defect in Chromium and WebKit: a flag-free change hint between physical pointer-down/up disables the same Send button and suppresses click/submit. The no-hint control dispatched exactly once.

Clarify R152/R166: a normal flag-free `console.changed` is a refresh hint, not projection loss. It requests a fresh snapshot without revoking or renewing the last confirmed exact target. It never marks an uncertain connection connected. A `reset` event, a changed event carrying `payload.reset_required === true`, disconnect, transport error or failed refresh still immediately invalidates confirmation, pauses mutation and withdraws answerability. Fresh admitted metadata is still required after invalidation. Native exact host/session/incarnation, run/turn/worker/round, all five send revisions, ticket/payload and receipt checks remain unchanged and authoritative. No offline or deferred mutation queue, automatic retry/replay, target substitution or new permission is introduced.

Qualify one physical Send across a normal hint while its refresh metadata remains held; require exactly one original bound command before releasing that metadata. Retain both reset encodings, disconnection, replacement/unknown outcomes and native stale-target/revision refusal controls.


### Native child-segment history in mobile88 consolidation (2026-11-23, before production code)

Frozen native dev `b31e3e9241d7e384aa7312bb4d84d7bf1c1ec132` owns ChaChaNotes87 and `console_trace_child_segments`. The integrated mobile head is88, retaining the complete native87 catalog and appending only the existing mobile receipt SQL. The missing literal child-link disposition makes the current mobile planner refuse even an empty native table. A declaration alone cannot preserve the native ownership and insertion lifecycle.

Treat the exact five-column link `(segment_id, owner_id, turn_id, run_id, created_at)` as T-owned normalized trace history, with identity `segment_id`. Both canonical88 and native87 source require its installed table; supported native81–86 have authenticated table absence only through the existing native captured-reader predicate. Keep the canonical `_TABLES` object in `DB/mobile_import_authority.py` and its compatibility exports identical. Unknown/mixed catalogs and historical unmerged mobile87 artifacts remain refused; no missing-table or column-normalization fallback is added.

Map segment and owner through the existing trace domains, the spawning turn through the existing message/historical-locator rules, and the whole nonempty run string through the existing opaque `trace_group` domain. Reserve source and canonical group occupancy from links as well as calls: a child segment can have no calls. A trace group never becomes an AgentRuns execution reference through textual equality. Preserve source timestamps and graph/BLOB values, literal source-row fingerprints and receipt-bound mappings; do not synthesize live turns or original conversations when their native relationship cannot be proved.

ADR-337/092's native child contract remains authoritative. A child segment is rootless, neither an owner root nor a fork parent, and belongs to the linked parent's owner and spawning turn. Its surface never inherits the parent's surface. Complete preflight must bind each guarded child row and per-call inverse input proof to that link and its actual owner/turn/group; lost, conflicting or unproved relationships refuse before effects. Preserve ordinary native reader omissions and uncertainty. Per-message root-lineage reconstruction alone does not qualify child history: use the native child/effective-owner readers as independent evidence.

Owning import uses fixed literal SQL and the existing Chat transaction. Insert the empty child segment and attached owner before the link, the link before child surface/call/event rows, and any final owner detach after all guarded child rows and links. The existing proved-original-conversation rule governs temporarily attaching detached history; an unproved source remains an exact prewrite blocker. Retain native triggers, append-only/GC rules, legal call transitions and the actual linked-owner anchor. This is not permission to bypass a guard or convert children into fork edges.

The existing row receipts/digests, exact row matches, owner batch transaction and receipt-first recovery cover every imported link. A committed Chat batch must be verified and skipped on resume rather than inserted again; canonical links and encrypted before-images remain intact. Imported Run/chain/wake/Goal and workspace holds, current execution/preparation policy and approval gates remain unchanged. No imported trace link creates a dispatch, owner claim, review grant or new hold/release kind.

All added reads, occupancy unions, closure indexes, row projections, dependency edges and receipts are priced before materialization on the same original native allowance and its existing public coupling. Original source, native16MiB, ordinary completion64MiB, public aggregate4GiB, page/catalog/archive, SQLite30-second/5-million-step and physical-custody/uncertain-close controls remain unchanged. There is no new budget, reset, refund, cached verdict, reader role or authority service.

Qualification requires exact native86 absence/native87 presence against canonical88, zero-call group collisions, link-loss closure, actual attached and detached owning transactions with native guards enabled, child/effective-owner reader equality, canonical preservation and row receipts, fresh-admission receipt-first resume, and original resource/authority controls. Necessary literal coverage counts may change by one table and five columns; this integration does not change any original runtime/resource limit. The pre-fix RED and every later result must identify the exact frozen source and physically retired process.


### Native predecessor prompt-mixin catalogue boundary (2026-11-23)

Native Chat schemas86 and87 contain the four prompt-mixin tables already
preserved by canonical88's C handler. Their existence must not make an otherwise
exact empty predecessor catalogue fail manifest equality. Retain the canonical
C descriptors and ownership contract; enumerate those authenticated predecessor
tables explicitly as unsupported-populated source dispositions. Schemas81–85
retain their exact absence proof, and all catalogue, column, source-seal and
final candidate checks remain mandatory.

There is no typed legacy mix-in importer in this operation. Populated source
preferences, attempts, attempt items or revisions therefore refuse before
preparation or effects, using the existing bounded identity-only history probes
before full-row fingerprinting and before captured-reader publication. Do not
read body/selection fields, silently drop records, infer authority from a table
name, or copy canonical preservation into a source-import grant. Canonical88
mix-in history remains preserved under its existing C ownership. This uses the
existing unsupported-history boundary; no schema, reader role, permission,
accounting allowance or runtime limit changes.


Completion-schema integration clarification (2026-11-23): native source87 and
current mobile88 are distinct catalogue roles. Current terminal sizing, writer,
codec and per-owner terminal validator must report and enforce88/11/33. Ordinary
cutover retains the exact actual-database version comparison; an old87 label is
not reinterpreted as evidence for88. Historical source87 catalogues and all raw
receipts remain preserved. The new positive child-history journeys use the real
public start/wait and ordinary cutover boundary under R130/R145; private16MiB
component/refusal checks, every late charge, and the original genuine public
4GiB/native16MiB pair remain unchanged.


### First-root recovery refuses impossible descendant names (2026-11-23, before code)

The original private recovery refusal in qualifications1210/1217 reaches terminal pricing before rejecting an extra publication file. The latter observation identifies the extra-file iteration and unchanged native16MiB exhaustion; it does not establish an accounting defect or a complete per-line cost census. Preserve R130/R145 public/private roles and every original charge.

For the same live first-root recovery issuer, after authenticating the original captures, member/intent evidence and fresh publication parent/root custody, current installed metadata may refuse a name outside the exact publisher grammar. Derive only the publication root, checked structural prefix ancestors and authenticated member locations. Prepay the finite local set, path/string construction and current-name scan on the same issued read budget before allocation. No expected-name pruning of actual discovery is permitted.

This is negative evidence only. A known name supplies no successful byte/inode proof, readiness, cached authority, reusable payment or permission. Valid names continue through every existing positive-path reservation, restored classification/scope digest, current-source/native-owner checks and later fresh AFiles whole/member byte and tree qualification. Existing uncertain-custody refusal and physical retirement remain authoritative. No budget reset/refund/increase, smaller coefficient, new owner role, public pair injection, deadline, buffer, worker or permission change is allowed. Qualify the unchanged original three-fault refusal and real public cold first-root recovery with all original preservation and native resource assertions.

### 2026-11-26 integration of native message locator version 88

Dev 9926834 owns ChaChaNotes v88 and its nine message and mix-in locator
indexes. The unmerged mobile receipt migration follows at v89. It adds
the existing receipt table to each exact native v88 lineage. Recovery keeps
the exact v88 catalogs and their restricted index migration and validates
the v89 receipt catalog and the shared Subscription stamp separately.
Unmerged mobile v88 captures remain archived evidence for their matching
build. A receipt-bearing v88 store is refused before writer setup.

The [earlier mobile v87 draft SQL](../../Docs/superpowers/qa/2026-10-25-shared-console-mobile-supervision/retained-sources/chachanotes_v86_to_v87_mobile_consolidation.sql) is retained byte-for-byte as historical evidence. The live index census records both the native v88 plan test and the voice-promotion lookup test against the installed index names.

### 2026-11-27 integration of the native Chat version 89 index removal

Dev's native 88→89 step drops exactly
`idx_console_trace_response_revision`. Its nine message locators and frozen
native v89 catalogs remain valid. The mobile receipt migration follows at
v90, extending each exact native v89 layout. Restore checks the catalog
and owner stamp after each step. The shared Subscription catalog keeps
each native and mobile Chat stamp distinct.

A receipt-bearing v89 file from the unmerged mobile preview requires its
matching retained build and is refused before writer setup. Genuine native
v89 has no mobile receipt table and upgrades normally. Old captures and
journals remain evidence for their matching build. No writer, authorizer
allowlist beyond the native one-index step, or runtime budget changes.


### Native Chat 90 and mobile Chat 91

Dev's native v89-to-v90 step indexes trace calls by run and sequence. The
mobile receipt table is installed in the separate v90-to-v91 step. Restore
authenticates native v90 and then validates the v91 destination. Standalone
Chat and shared Subscriptions retain their separate exact catalog variants
and version stamps. A receipt-bearing preview stamped 90 requires its
matching build and is refused before writer setup.

The captured source range includes exact native Chat 81 through 90. The
canonical target and completion evidence require Chat 91, Workspace 11 and
AgentRuns 33. Native archive timestamps are retained when the predecessor has
that column. The existing refusal of populated, unmapped source prompt-mixin
history applies through native v90.


### Bounded content reads in rollback source verification

The final source proof exhausted the existing 16 MiB allowance with a
14,916,317-byte canonical ciphertext. The bounded single-entry path
reserves two live 4 KiB chunks for ordinary content reads. Trees, unbounded
callers, and the existing prepaid workspaces retain their original chunk
size. The topology pass, complete SHA-256, identity and retirement checks,
and all three fresh SafetyCopy source proofs still run.
