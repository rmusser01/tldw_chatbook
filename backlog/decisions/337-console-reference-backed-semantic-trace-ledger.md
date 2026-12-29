# ADR-337: Use a reference-backed semantic trace ledger

Status: Accepted

Date: 2026-08-28

Originating Task: [TASK-23026](../tasks/task-23026%20-%20Exchange-capture-stores-the-whole-conversation-on-every-send-forever.md), completed by the superseded bounded-retention implementation

Related Spec: [Console Reference-Backed Semantic Trace Ledger](../../Docs/superpowers/specs/2026-08-28-console-reference-backed-semantic-trace-ledger-design.md)

Supersedes: [ADR-096](096-console-safe-capture-retention.md), which bounded Safe
captures by discarding older semantic history.

Amends: the Console Full semantic-capture policy and
[ADR-334 Console chat fork](334-console-chat-fork-copy-and-authority-boundary.md).

## Context

Default Console exchange capture persists the complete accumulated provider message
list in every call's compressed `message_exchanges.capture_blob`. A production-shaped
200-turn conversation retained 15.40 MB because each later call copied all previous
messages. Soft deletion keeps the blobs and no automatic reclamation path exists.

ADR-096 chose a bounded Safe excerpt and one aggregate omission marker. That makes
future Safe storage linear, but it deliberately discards the historical context needed
to explain some provider behavior and leaves exact Full capture with the same repeated-
history architecture. The owner rejected that trade-off: ordinary conversation content
already has a durable owner and must not be copied into each exchange. Provider-only
semantic context should be stored once or explicitly omitted.

Fixing this requires new durable ownership for semantic revisions, provider-only
artifacts, call boundaries, fork prefixes, redaction projections, legacy normalization,
and deletion. It also changes Safe/Full meaning and the earlier rule that automatic
project-instruction bodies never enter default durable capture.

## Decision

1. **Make the saved conversation the ordinary-content source of truth.** A captured
   call references immutable semantic message revisions. Capturing a current revision
   creates metadata pointing to the live message row and does not copy its body.

2. **Use copy-on-write historical revisions.** Before an edit or hard deletion would
   destroy referenced content, the required sanitized trace projection is materialized
   once per unique disclosure policy and bound through an immutable
   `(revision, policy) -> artifact-or-omission` relation in the same transaction. A
   revision does not have one ambiguous materialized locator. Failure aborts the edit
   or deletion.

   Semantic revision identity is an opaque transactional identity, not a persisted
   raw, salted, or keyed digest of canonical conversation text. Ephemeral comparison
   fingerprints are discarded before commit.

3. **Add one append-only semantic trace ledger.** Typed events record turn/call
   boundaries, model-surface append/replacement, tool traffic, request-header
   selection, provider overlays, response selection, outcomes, usage, and explicit
   gaps. Events contain structural shells and content references, not repeated ordinary
   bodies.

4. **Give each provider call a trace boundary and header reference.** Calls are owned
   by conversation, lineage, turn, run, and call sequence rather than the eventual
   assistant message. Retries, tool-loop calls, failures, stops, interruptions, and
   abandoned generations remain distinct calls. No call stores a history array
   proportional to the conversation's age.

   Agent run identity binds the stable opaque actor/chain pair carried by route
   provenance, not the chain alone (PR2433 review, 2026-09-05). The existing
   `run_id` stores `actor_uuid:chain_uuid`; both inputs are canonical UUIDv4
   values, so this is an unambiguous content-free identity. No new schema,
   content hash, or process-local ownership registry is introduced. Historical
   chain-only runs remain readable, but cannot authorize a new continuation.

5. **Store request headers only when their effective value changes.** A complete
   logical header records provider/model configuration, rendered system references,
   tool-schema references, response/reasoning controls, endpoint's credential-free
   identity, and required provider overlays. Large components are content-addressed
   artifacts, so a new header does not duplicate their bodies.

6. **Store provider-only semantic material once.** Rendered automatic instructions,
   RAG/memory context, tool schemas, provider overlays, unmatched legacy rows, and
   responses not equal to a saved assistant revision enter a sanitized content-
   addressed artifact store. Binary bodies remain external or stubbed under existing
   attachment rules. Artifact reuse compares sanitized stored bytes and structure after
   digest lookup; a mismatch receives a separate opaque identity rather than aliasing.

7. **Define fidelity as semantic with disclosed omissions.** Reconstruction covers the
   final semantic kwargs handed to Chatbook's provider-call boundary, not provider-
   internal HTTP. Credential filtering, optional PII masking, binary stubbing,
   truncation, corruption, legacy loss, and sanitizer failure are explicitly disclosed;
   affected calls never claim byte-exact or complete semantics.

8. **Carry provenance through provider-neutral preparation.** `PreparedConsoleRequest`
   keeps semantic sections while parallel capture-only descriptors identify message
   revisions, settings, automatic context, tool values, and provider transforms.
   Descriptors never reach the provider or grant authority. The gateway binds them to
   the exact final semantic values before dispatch and fails capture closed on mismatch
   instead of persisting raw kwargs.

9. **Share immutable trace prefixes across forks.** A fork records the source trace
   boundary alongside its message snapshot fence and appends only its own suffix.
   Durable and temporary forks retain coherent inherited history without physical
   prefix copying. Source deletion cannot remove a prefix still owned by a fork.

10. **Keep historical trace immutable and non-editable.** Message edits, regeneration,
    and context compaction append model-surface replacements using one predecessor
    surface head plus a bounded contiguous range, never a variable list of shadowed
    events. The viewer may inspect, filter, search permitted projections, copy, export,
    or purge ownership; it never edits historical trace.

    The semantic revision covers the complete provider-visible message envelope,
    including ordered multimodal/tool/reasoning/attachment sidecars. Every mutation
    route passes through one coordinator enforced by transaction-scoped database
    guards; direct mutation of referenced semantic content fails closed.

11. **Separate capture, PII, and viewer controls.** Capture On/Off and optional PII
    redaction resolve at global, conversation, and eligible next-send scope and freeze
    for a run. PII defaults Off. Safe/Full is a local viewer/export disclosure profile
    over the same stored trace, not a different at-rest history. Forks inherit future
    settings while historical calls retain their frozen provenance. Both viewer modes
    apply each call's frozen credential/PII masks to canonical references; the ordinary
    conversation transcript remains unchanged.

12. **Filter credentials mandatorily and fail closed.** Known credential fields,
    credential-bearing URL components, nested credential fields, and recognized secret
    formats in provider-only text are removed before trace persistence. Arbitrary prose
    secrets cannot be guaranteed detectable and the UI says so. Sanitizer failure
    creates a content-free unavailable marker; no raw fallback is stored.

13. **Offer irreversible trace PII masking.** Built-in detectors and validated user-
    authored regex rules produce immutable structured-field-path plus Unicode-span
    projections. Custom regex runs in a bounded killable subprocess because CPython
    `re` has no portable hard timeout.
    Historical projections retain source identity, start/end codepoint ranges,
    detector/rule IDs, and an opaque ruleset revision identity, never matched values,
    value hashes, surrounding text, or regex source. Ranges necessarily reveal matched position and
    codepoint count; this is accepted so referenced canonical messages can be masked
    without copying them. PII masking protects traces but does not silently rewrite
    canonical conversation messages.

14. **Normalize legacy captures automatically and resumably.** A fast schema step
    enables normalized writes and dual reads. After UI readiness, idle bounded batches
    split legacy blobs into revision references and deduplicated provider-only
    artifacts. A blob is deleted only after reading back the normalized call and
    reproducing its sanitized legacy projection. Legacy calls become isolated immutable
    snapshot surfaces backed by persistent prefix sequence nodes; migration does not
    invent cross-call edit/fork chronology the old rows never recorded. Ambiguous rows
    remain individual legacy artifacts. ADR-096 aggregate markers become explicit
    irreversible legacy omissions.

15. **Reserve Capture On calls before provider dispatch.** A minimal content-free call
    reservation containing identity, lineage, and frozen capture policy commits before
    each Capture On dispatch, then durably becomes `dispatch_started` immediately before
    provider-adapter entry. Reservation failure blocks automatic dispatch and offers
    Retry or an explicit one-shot Send without capture action. Interactive tool/retry
    loops pause for that choice; autonomous runs fail safely. Cold recovery maps an
    untouched reservation to `not_dispatched`, an uncertain started call to
    `dispatch_unknown`, and a response-bearing open call to `interrupted`, but only
    after a bounded inactivity grace period so another live app process cannot have
    its newly active provider call terminated by startup recovery.

    Temporary conversations cannot make a durable Capture On call until Save & Send
    promotes their in-memory lineage. (Amended 2026-10-29, TASK-33621.17, owner
    decision 2026-10-27: a temporary conversation resolves Capture Off unless the user
    turns Capture On for it, so its sends never pause by default and Save & Send is
    that opt-in's choice; saving the chat hands Capture back to the conversation's
    own Capture choice, else the global setting, and a pending one-time next-send
    choice still decides that one send (TASK-37811).
    The default is resolved, never stored with the saved conversation.) Before
    dispatch, a component sanitization or
    descriptor-verification failure may proceed only after a content-free
    omission/incomplete marker and the remaining boundary/header state commit durably.
    Inability to persist the boundary, header, or incomplete state blocks dispatch and
    requires Retry or explicit Capture Off. After dispatch, component capture and sealing are
    best-effort and independently idempotent: they cannot roll back a provider result or
    saved assistant message. Destructive semantic edits/deletes are different: required
    preservation and canonical mutation commit together or all abort.

    A failed post-dispatch handoff remains explicitly owned by the store after its
    worker returns. App teardown waits for the worker and makes a final idempotent
    settlement attempt; any still-unsettled handoff remains visible in the definitive
    teardown diagnostic rather than being silently discarded.

16. **Use shared-owner garbage collection and honest physical maintenance.** Deletion
    detaches one conversation root. Database guards reject ordinary/direct deletion from
    append-only trace tables; a sweep receives a connection-local deletion grant only
    after its maintenance lease and exact marked epoch are validated in the sweep
    transaction. Background mark/sweep reclaims unreachable objects only after a global
    trace-graph epoch recheck. Every root or reachability-edge
    mutation advances that epoch, and sweep holds maintenance exclusion. SQLite
   physical compaction uses SQLite same-file `VACUUM` automatically at a later
   eligible visible idle pause. An app-wide ChaChaNotes connection registry first
   rejects new acquisitions, waits for all thread-owned connections to return, closes
   them, pauses provider dispatch, checkpoints WAL with `TRUNCATE`, verifies free disk
   for SQLite's temporary rewrite plus a safety margin, and retains the maintenance
   lease through reopen and integrity verification. `VACUUM` runs in a dedicated
   maintenance worker with bounded progress/cancellation checks where the Python
   SQLite API supports them. Every failure path reopens the database and resumes
   connection acquisition/provider dispatch from a `finally` boundary; incomplete
   admission or compaction remains visibly pending and retryable. Logical, freelist,
   WAL, and allocated bytes are reported separately; no action claims forensic erasure
   from backups or exports.

17. **Prove linear growth with the real gateway.** A semi-incompressible 200-turn
    production-shaped benchmark records normalized rows and bytes, legacy bytes,
    database/freelist/WAL size, and settlement costs. A second fixture repeatedly
    replaces 75 percent of the surface. Second-half trace bytes and rows may be at most
    1.25 times first-half growth; the pinned append-only fixture is capped at 2.0 MiB of
    trace-owned live bytes at 200 turns. Reservation p95 is capped at 10 ms, settlement
    p95 at 25 ms, and migration write batches at 100 ms. No normalized call or
    replacement may contain a list or blob proportional to prior transcript length.

    Latency-critical reservation, `dispatch_started`, and `response_started` writes
    temporarily disable automatic WAL checkpoints on their thread-local connection and
    restore the caller's exact setting in `finally`. This does not change SQLite
    durability or the connection default. Terminal settlement remains on the bounded
    off-UI persistence worker under the caller/default checkpoint policy, so it, a
    later ordinary commit, or connection close remains an explicit checkpoint owner.
    The reference benchmark reports phase WAL allocation and close cost as well as the
    timed samples; long-reader coverage proves the scoped policy does not retune another
    connection or hide terminal checkpoint behavior.

18. **Migrate disclosure settings conservatively and stage expensive features.** Old
   capture enablement maps to Capture On/Off, but old Safe/Full capture detail remains
   historical provenance and every upgraded profile starts with the Safe viewer. Full
   requires a new explicit viewer choice. Core ledger capture, mandatory filtering, and
   logical normalization must prove their gates before custom-regex execution or physical
   compaction is enabled.

19. **Keep token-chunk packing separate.** Raw token-level event capture and lossless
    chunk-row encoding are deferred to [TASK-24206](../tasks/task-24206%20-%20Add-lossless-chunk-row-encoding-for-streamed-trace-events.md)
    and are not required by the forthcoming ADR-337 implementation umbrella.

### Clarification recorded 2026-09-07: automatic project context

TASK-31976.1 applies decisions 6 and 8 to automatic `AGENTS.md` context: Capture
On retains the actual provider-visible context as a `project_instruction`
artifact under the frozen credential/PII policy. The owner explicitly requested
this trajectory fidelity, superseding ADR-317's earlier durable-capture
exclusion; its other ephemerality and authority rules remain in force. Capture
Off retains no such trace artifact. Context rows remain attached to their user
turn for windowing and cannot replace the admitted saved message as call owner.

When a completed turn is followed by another send, its bounded project/tool
suffix may be replaced by the saved assistant, new saved user and current project
context. This requires a witnessed terminal response link, unchanged prefix,
same disclosure policy and durable attribution of every removed artifact to
that completed run; it is revalidated when binding and works from durable
references after a restart. A matching context suffix is still renewed with the
new turn. Prior call reconstruction remains unchanged. Other replacement shapes
remain rejected. A completed llama.cpp fallback can witness that response only
when it immediately follows the failed streaming call with the same owner,
turn, disclosure policy, surface, provider and model; removed artifacts must
still belong to the verified source stream run. Artifact equality compares the frozen credential/PII projection
without modifying the actual provider input.

### Amendment recorded 2026-09-08: per-call rendered system rows

TASK-32048 reproduces a llama.cpp discovery run that reaches two provider calls,
then fails with `unsupported_surface_change` after `load_tools`. Its fenced tool
protocol changes the leading system row while new tool traffic is appended.
The following saved send can also change that row while replacing the completed
tool suffix. Treating the system row as ordinary shared history cannot represent
both legitimate changes with the existing bounded surface operation.

Retain the immutable leading `rendered_system` artifact slot and record its
current value in the call header as a `rendered_system_row` component. This is
limited to the same first message slot with direct rendered-system artifact
provenance and a system-role value. Saved system revisions, moved slots and
other history remain subject to exact reference/value matching. Preparation and
atomic dispatch binding verify slot identity, incoming frozen policy and the
exact final sanitized row; raw provider values remain disposable. Reconstruction
applies the header component only to that eligible slot. Older headers keep
their existing reads, and earlier calls and artifact bytes never change.

This uses the existing header artifact ownership, deduplication and collection
paths. There is no schema migration, new retention policy, transcript-sized
header or additional surface replacement permission. The provider receives the
original message sequence and content.

### Clarification recorded 2026-09-05: retained soft-delete envelopes

The accepted design's mutation-boundary section and TASK-23113.2 AC8 specify
that soft deletion changes visibility/ownership while retaining semantic bytes.
For that operation, this supersedes ADR-090's older deletion-sidecar clearing
amendment: thinking and continuation remain with the retained message envelope,
not as active transcript or replay content. Hard deletion and semantic edits
still use the preservation/mutation boundary above. This clarification records
the already-implemented contract; it does not add retention or disclosure rights.
It resolves the stale tombstone expectation discovered during TASK-31232's
baseline repair. See the [accepted mutation boundary](../../Docs/superpowers/specs/2026-08-28-console-reference-backed-semantic-trace-ledger-design.md#semantic-message-revisions)
and [TASK-23113.2](../tasks/task-23113.2%20-%20Enforce-semantic-revisions-for-every-model-visible-mutation.md).

### Amendment recorded 2026-09-05: completed tool-turn surface transition

TASK-31742's real production-factory integration probes exposed a missing composed
operation: a completed run's bounded tool suffix must become the exact saved
assistant revision while the next saved user is appended. The owner approved the
focused repair and its review corrections before implementation.

Permit one explicitly typed replacement-plus-append for eligible `AGENT_FIRST`
and `FRESH` next sends, not arbitrary multi-item replacement. The same attached
owner, lineage, frozen policy, completed prior run, exact response-revision link,
unchanged prefix and bounded active tool suffix must be proven. Response linkage
alone is never authority. Recheck the predecessor and call witness when persisting
both operations, header and dispatch binding in the existing atomic transaction;
historical call heads remain unchanged. Keep the 256-node range limit, existing
schema, disclosure rules, and growth/latency gates.

Across saved turns, policy agreement compares every persisted disclosure setting
(credential-filter version, PII enabled state, and exact ruleset revision), with
both records required. Accepted turns allocate fresh opaque policy IDs even for
identical settings. Exact prior-run policy identity and exact incoming reservation
and retry identity remain required; historical artifacts are never relabeled.
This clarification follows the real-controller regression and does not admit
changed disclosure settings or replace final-value verification.

Pre-dispatch Retry must prove and reuse its exact still-unbound reservation via
accepted-turn recovery ownership. Never skip unrelated reservations or revive a
terminal call. A write exception is not proof of rollback: reconcile the exact
call and expected head/header to committed, rolled-back or unknown. Preserve
committed dispatch state, invalidate stale capabilities, and allow no automatic
redispatch on uncertainty. Only the original live invocation retaining its exact
unconsumed gateway entry grant may proceed after a proven commit.

The [approved repair contract](../../Docs/superpowers/specs/2026-09-05-console-tool-turn-surface-transition-design.md)
defines exclusions and recovery proofs; the
[implementation plan](../../Docs/superpowers/plans/2026-09-05-console-tool-turn-surface-transition.md)
defines staged verification. This amendment authorizes the contract, not a claim
that implementation or merge verification is complete. It adds no Canvas
privileges, dependency, synchronization contract or new persistence registry.

### Amendment recorded 2026-09-08: current-turn transformed request ownership

TASK-32032 reproduced a Capture-On dictionary send failing before provider entry:
the admitted current user text was transformed after persistence, so its request
row became an unowned artifact. Preserve that row as a typed current-turn
transform with exactly one admitted saved-revision source and one policy-owned
`active_request` artifact. The artifact retains the transformed provider value;
the source remains the exact saved value. Only the accepted current user owner
from the pre-transform snapshot may receive this descriptor. Changed historical
rows, unknown owners, and changes outside the current text field gain no authority.

Record the factory's exact current revision on the existing
`call_boundary.semantic_revision_id` foreign key, atomically with reservation.
Schema v69 permits that reference on call boundaries and verifies that its source
message and conversation own the call. Older NULL boundaries stay readable and
do not gain a guessed source. Existing event-reference reachability rules govern
copy-on-write, archival and collection; no new ownership registry is introduced.
A tool-loop continuation must retain its origin's exact pinned revision; the
same message identity and equal artifact bytes cannot substitute a newer source
revision. Legacy NULL boundaries grant no transformed-source continuation proof.

Extend the existing completed-turn witness with an optional exact transformed
source revision. An eligible next fresh/agent send may replace the prior bounded
current-request suffix with its exact saved source and append the verified saved
assistant plus the next admitted user. A next user may itself carry the same
typed transform. The source must equal the original call-boundary pin, and the
removed source artifact must belong to that origin call. Any removed tool suffix
must satisfy the existing same-run tool proof. Require the latest eligible terminal call,
unchanged prefix, exact tail, attached owner, bounded range, verified assistant
response link, exact saved values, and equal persisted disclosure settings.
Recheck the full witness during final persistence and owned pre-dispatch recovery.
The replacement, appends, header and dispatch binding remain one transaction;
historical call heads retain their original transformed values.
An unchanged continuation suffix may follow the current user in physical node
order. Locate the original last active message at its exact call head, and replace
only the proven contiguous message range; preserve the continuation domain and
its values. An unchanged continuation inside a proposed replacement range still
makes that range ineligible.

If the preceding transformed run ended ERROR, STOPPED or INTERRUPTED and the
next request has no assistant row for it, the same bounded witness may restore
only the exact pinned user source and append the next user. Require a settled
terminal call and the same owner, tail, range, source, policy and tool lineage
proofs. Do not invent a response link or an assistant row. Pending, reserved,
dispatch-open, unknown-outcome and superseded calls remain ineligible. A real
controller regression establishes the durable ERROR outcome before testing its
successor; provider-shaped error text is not evidence of terminal failure.
When a stopped/failed run has a saved partial assistant in the next request, that
row requires the same exact verified response-revision link and value comparison
as a completed response. Terminal state alone never authorizes assistant content.
A real streaming-controller Stop regression verifies the saved partial answer,
durable STOPPED outcome and exact response link before a cold-factory next send.

The source pin retains revision identity only. It creates no new policy binding
or retained source body. If a later operation needs a retired source projection
that existing policy retention cannot supply, that operation remains unavailable.

The current-turn source proof and automatic-project-context proof compose over
one bounded replacement. The exact pinned user source precedes its verified saved
assistant (when present), the next admitted user and only the declared current
project-context rows. Each removed source/context/tool artifact must still belong
to the proven origin or tool chain; changed or disabled project context never
replaces the saved call owner. An unchanged continuation suffix remains outside
that message range. Warm/cold controller tests cover ordinary, tool and llama.cpp
fallback predecessors with current-user dictionary transforms and context renewal.
This integration preserves both proofs and adds no new ownership authority.

Selected saved continuation values cross the trace service as canonical V1 JSON.
The service issues an immutable tuple of strictly parsed checkpoint objects for
provider dispatch; verification still requires that exact issued tuple and checks
the canonical value against its saved source. This preserves the existing provider
contract without asking the JSON sanitizer to accept runtime dataclasses.
Retained saved continuation artifacts are rehydrated from that exact live saved
source for dispatch, then compared under their frozen artifact masks. Compare
the raw supplied checkpoint before filtering: equal redacted bytes cannot grant
source ownership. Provider-only attachment owners retain exact artifact-value
comparison and receive no saved-source normalization authority.
When selected displayable thinking actually changes a serialized message, its
existing MESSAGE_REWRITE descriptor carries a policy-owned thinking artifact of
the exact final provider message, plus the original owner and typed attachments.
An unchanged message keeps its original descriptor, including continuation-only
attachment cases. A rendered thinking message is not an exact raw saved revision.
These artifacts use existing disclosure and retention policy; no reader-side
guessing, new retained canonical bodies or new ownership storage is introduced.

For newly captured supported typed-thinking responses, freeze an explicit
versioned response projection in the existing request-header defaults. Settlement
and the native reader use that same profile to project the exact saved visible
answer and strict terminal ThinkingEnvelope. Displayable blocks project their
exact text and provenance; proprietary blocks project only their content-free
provider evidence. Only consecutive displayable fragments
with identical provider, model, protocol and source-format metadata coalesce;
literal tags are never parsed by the trace ledger. Old headers without this
profile retain their previous visible-message response projection. Unsupported,
malformed, differently owned or mismatched thinking remains artifact-backed.

Before filtering the response, the existing ephemeral settlement handoff records
a process-keyed HMAC of its canonical semantic value, hidden from representations.
The coordinator compares this proof to the exact saved revision before creating
a new thinking-response revision link. The proof and process key never enter the
ledger, diagnostics or exported captures; the existing bounded queue retains
credential-filtered response bytes and this opaque process-local proof, not raw response
bodies. Equal credential masks alone cannot establish response-source equality.
Frozen PII masks use the existing source-span records. Typed-response paths have
an explicit response-profile prefix, alongside the ordinary visible-message
paths, so each projection consumes only its own mask domain. Copy-on-write retains
the same canonical envelope through the response link's existing policy reachability.
A new handoff cannot establish raw equality from a retired masked body; that
terminal retry remains unavailable while the original linked capture stays readable.

Every newly stored response applies its frozen PII policy, including verified
visible-message links and artifact fallbacks without a response profile. If the
detector is unavailable, persist a bounded content-free omission. Terminal artifact
retries compare the same policy projection; existing stored captures are not rewritten.

Rejected alternatives: treating transformed text as an exact saved revision,
disabling capture after failure, accepting arbitrary historical replacements,
or inferring the source from the current message version or timestamp. A call's
turn identifies a message but not its historical revision; response links identify
the assistant, and artifact nodes do not persist transient derived inputs. A
creation-version-only restriction would exclude supported edited/retry inputs.
The existing nullable event FK is therefore the smallest precise durable source
contract. This amendment does not relax other routes or artifact transforms.

### Amendment recorded 2026-09-05: owner-approved latency reference replacement

For TASK-31742, the owner explicitly approved replacing the latency reference
machine with the current host after a direct hardware check: Mac17,6, Apple M5
Max, 18 logical CPUs, 137438953472 bytes (128 GiB). Fixture version 5 identifies
this host as `tldw-mac17-6-m5-max-18c-128gb-apfs-v5`, replacing the M4 Pro
14-core/48-GiB version 4 reference. Keep arm64/APFS, CPython 3.12.11, SQLite
3.49.1, sample counts/order, SQLite settings, checkpoint policy and all numerical
thresholds unchanged. Non-reference hosts still fail release qualification;
correctness-only opt-in is not release evidence.

This is an explicit reference-platform change, not proof of equivalent performance
on the old hardware. Retain the new raw benchmark artifact and report its exact
environment and whether thresholds were applied. The previous M5 diagnostic run
against version 4 remains non-reference evidence and is not retroactively promoted.
Retaining the old reference would require another machine; silently bypassing
identity checks or raising thresholds was rejected. This changes no runtime or
storage contract and does not waive current-head integration/PR gates.

## Consequences

- Safe remains diagnostically useful because the stored trace can explain provider-
  visible context without repeating the transcript. Safe and Full differ in disclosure,
  not historical availability.
- Automatic project-instruction and injected-context bodies may be stored once under
  the default capture path after mandatory filtering and optional PII masking. They
  remain excluded from ordinary transcripts, metadata, logs, permission decisions, and
  authority grants.
- The normalized data model is larger than ADR-096's bounded-excerpt patch, but it
  resolves future Full growth, message-edit fidelity, fork coherence, and legacy
  reclamation with one ownership system instead of parallel exceptions.
- Current messages remain unduplicated until an edit or deletion makes one historical
  copy necessary. Repeated calls and forks reuse that copy.
- Capture On adds one small synchronous reservation write before each provider call.
  Users may explicitly bypass a reservation failure for one send; that choice is shown
  in live run/UI state but, consistently with Capture Off, is not guaranteed a durable
  trace record.
- A trace with intentional masking or legacy omission is structurally reconstructable
  but not content-complete, and the UI must say so.
- Source hard deletion may fail safely when required historical materialization cannot
  complete.
- Shared fork prefixes mean purging one conversation may not reclaim bytes retained by
  another owner; the UI reports remaining forks.
- Optional PII masking cannot remove PII from the canonical conversation and does not
  retroactively rewrite legacy traces without explicit later work.
- Legacy logical reclamation occurs in the background; allocated database bytes may
  remain until automatic physical compaction is admitted.
- TASK-23026 remains the completed historical record of ADR-096's implementation.
  Implementation requires a new umbrella task and multiple dependency-ordered Backlog
  work packages. The design spec defines their boundaries; exact IDs are created
  during implementation planning.

## Alternatives considered

### Retain a fixed Safe excerpt

Rejected. It discards causal context, leaves Full quadratic, and makes debugging depend
on choosing Full before the failure occurs.

### Store one fingerprint per omitted message

Rejected. Reference metadata still grows quadratically across calls and hashes can
confirm guesses about private content.

### Keep compressed full-request blobs

Rejected. Compression reduces some bytes but preserves repeated logical ownership and
does not solve edits, forks, deletion, or exact component reuse.

### Store arbitrary JSON deltas

Rejected. A custom patch language duplicates representation and introduces brittle
diff/apply/fallback behavior. Typed surface events and immutable references retain one
logical model.

### Replace Chatbook conversations with a wholly event-sourced session system

Rejected. Existing messages, variants, sync, and conversation ownership remain useful.
The trace ledger references them and event-sources only provider-visible historical
projection.

### Copy the trace prefix on fork

Rejected. It recreates the storage defect for fork-heavy workflows and complicates
deletion. Immutable shared prefixes provide coherent reads without copying.

### Run user regex in-process

Rejected. Validation cannot eliminate every catastrophic-backtracking pattern and
CPython `re` cannot be portably interrupted. A killable subprocess provides a hard
runtime boundary without making a transitive regex engine a core dependency.

## Links

- [Approved design](../../Docs/superpowers/specs/2026-08-28-console-reference-backed-semantic-trace-ledger-design.md)
- [TASK-23026](../tasks/task-23026%20-%20Exchange-capture-stores-the-whole-conversation-on-every-send-forever.md)
- [Superseded ADR-096](096-console-safe-capture-retention.md)
- [Console chat fork ADR](334-console-chat-fork-copy-and-authority-boundary.md)
- [TASK-24206](../tasks/task-24206%20-%20Add-lossless-chunk-row-encoding-for-streamed-trace-events.md)
- [DeepSeek Harness session model](https://github.com/deepseek-ai/deepseek-harness/blob/master/docs/subsystems/session.md)
- [DeepSeek reconstructable requests](https://github.com/deepseek-ai/deepseek-harness/blob/master/.agents/notes/implemented/architecture/2026-07-05-reconstructable-requests.md)

### Amendment recorded 2026-09-08: explicit discard after a tool-run capture failure

TASK-32075 reproduces a third-request construction failure leaving previous calls
at RESPONSE_STARTED. Reopening the conversation and explicitly discarding its
pending assistant commits `assistant_generation_state=discarded` and removes the
active dispatch checkpoint, but the previous tool/context surface remains.
A following captured send may replace that bounded suffix using an optional exact
discarded-assistant owner in the existing completed-turn witness. Recheck that the
current saved user is a direct child of that live discarded assistant, the assistant
is a direct child of the prior call's saved user in the attached conversation, and
no active dispatch checkpoint remains for that prior user. Multiple assistant
children (including soft-deleted siblings) make run ownership ambiguous and remain
ineligible. The prior user's source
must match the exact origin call and incoming retained history. The latest prior
call must be response-bearing (RESPONSE_STARTED or a settled terminal outcome);
dispatch-open/unknown calls remain ineligible.

This explicit durable discard substitutes only for the completed assistant response
proof. It does not synthesize an answer, a response link, or a successful trace
outcome. Retain all existing owner, policy, tail, source, bounded tool/context range,
and same-run lineage checks, and repeat the discard proof during final persistence
and owned reservation recovery. Transformed sources retain their exact call-boundary
pin. Historical call records and request heads remain unchanged. No schema or new
ownership registry is needed. An absent, deleted, changed, unrelated or still-active
response owner grants no replacement authority.

Already-failed follow-up sends can have committed additional user messages
without a provider call. Extend the same witness with a bounded ordered tuple of
(saved user revision, discarded assistant message ID) pairs. Each pair must be an
exact saved-user descriptor in the incoming replacement, and the direct-parent
and unique-assistant proof must link the original traced user through every pair
to the current admitted user. Validate all saved values and recheck the full chain
at final binding. Missing, active, changed, cyclic, ambiguous or over-limit chains
remain ineligible. This adds only bounded revision/owner identities to the existing
in-memory witness; it does not store transcript copies or modify historical calls.

### Amendment recorded 2026-09-09: closed unanswered runs and untraced follow-ups

TASK-32197 reproduces a request-construction failure after successful tool calls:
the individual trace calls settle COMPLETE while the saved assistant settles FAILED
with an empty semantic envelope and no dispatch checkpoint. That failed owner has
no pending response to discard. Permit this exact durable closure as an alternative
to explicit discard in the existing bounded tool-turn replacement witness. Require
one undeleted assistant child, empty text and no image, attachment, thinking or
provider-continuation sidecars, no active checkpoint, and a settled response-bearing
prior call. Failed state alone never supplies an answer or successful run outcome.

The user may have continued with Capture Off before returning to Capture On. The
same witness may carry a bounded exact saved-parent chain through intervening closed
unanswered turns and complete untraced user/assistant pairs. Require live exact saved
revisions for every provider-visible intervening row, unique undeleted parent owners,
no intervening captured calls or active dispatch checkpoints, and the same strict
sidecar exclusions for the newly admitted closure/history cases. These rows become
ordinary saved history of the incoming request; do not fabricate captures, outcomes
or response links for their earlier untraced delivery. Retain the prior explicit
Discard contract and its existing descriptor representation. When a completed
uncaptured follow-up requires the closed representation, re-read the original
owner's durable Discard state at every validation, including final binding, before
allowing its existing RESPONSE_STARTED evidence. Failed-empty owners still require
settled response-bearing calls. (Relaxed 2026-11-24 by TASK-42534, owner-approved:
the terminal call may instead be a settled ERROR that never started a response;
every removed tool-loop node must then follow a predecessor in the same run that
bore a response (RESPONSE_STARTED, COMPLETE, INTERRUPTED with a response start,
or a failed stream whose llama.cpp resend bore one); nothing is relabeled; and
the failed turn is cut from the next request, not sent. See "Amendment recorded
2026-11-24 (owner-approved): a closed run whose calls failed before any
response".)

Recheck the full closure and chain at final dispatch binding, along with the existing
attached owner, latest settled call, exact source, unchanged prefix and tail, matching
disclosure settings, same-run tool/project artifact ownership and 256-node bound.
Partial failed answers, active or uncertain delivery, changed values, ambiguous or
deleted siblings, gaps, unknown owners and over-limit chains remain ineligible.
Historical calls, request heads and reconstructed requests stay immutable. This adds
only bounded transient identity evidence to the existing witness; no schema, durable
registry, retention change or general history-replacement permission is introduced.

### Integration recorded 2026-09-10: local terminal receipts

The closed-history proof composes with ADR-336 terminal publication. In addition
to its existing empty metadata forms, it permits exactly the serialized
`MessageMetadata` defaults plus one canonical, validated terminal receipt ID.
Compare JSON field types as well as values; numeric zero is not a false boolean.
The receipt is local control metadata, not provider content or delivery evidence.
Nonempty provider, engine, model, media, unknown fields and malformed receipts
remain ineligible. All parent, revision, sidecar, checkpoint and final-binding
revalidation requirements above remain unchanged.

### Integration recorded 2026-10-04: failed intermediate model calls

A provider-call failure with no captured response is settled as a trace-owned
terminal ERROR before the agent can retry. It cannot await the overall assistant
message's terminal save: that message also owns the later successful retry.
Successful and partial response handoffs retain canonical message linking.

If sealing the failed attempt cannot complete, the sanitized handoff remains
owned through cancellation and enters the existing store settlement custody.
Its canonical assistant ID remains absent even when the overall assistant is
later saved: changing that ID would change the pending settlement fingerprint
and would incorrectly attach the successful retry's answer to the failed call.

The existing TOOL_LOOP route includes subsequent model attempts within a run.
After a durable ERROR it admits only an unchanged request surface, under the
same attached owner, actor/chain, turn, source pin, frozen policy and latest
call-boundary proof. The failed call must be settled and provider-inactive.
Compare rendered system content against the immediately preceding call in
both distinct-role and single-preamble wire formats. The final header comparison
runs in the dispatch-binding transaction before capability promotion; changed
system content cannot bypass unchanged-message checks. Provider, model, endpoint,
generation parameters, response format, reasoning controls, tool schemas and
literal provider envelope must also match the preceding failed attempt. The
AGENT_FIRST to TOOL_LOOP route transition is allowed; it grants no target change.
(A provider fallback is not such a retry: it starts a new chain, amendment
2026-11-24, TASK-42525.)
An appended or replaced surface, unknown/open dispatch, stale or foreign chain,
or unsaved settlement remains ineligible. Each retry reserves a distinct ordered
call; it never rewrites the failed call or relabels it as a tool response.


### Amendment recorded 2026-11-24 (owner-approved): a closed run whose calls failed before any response (TASK-42534)

The owner approved this relaxation on 2026-11-24.

The 2026-10-04 integration lets a run retry a call that failed with no
captured response. When the retries fail too, the run's assistant settles
Failed and empty, and its terminal call is a settled ERROR that never started a
response. The 2026-09-09 closed-run witness required a response-bearing
terminal, so the next captured send was refused (`completed_tool_turn_unavailable`)
whenever its request replaced the run's suffix: project context, or tool
history from earlier in the run. A failed call authorizes an unchanged retry,
never tool history, so it adds nothing the witness must vouch for, and the
witness may close the turn on it. In exchange, the witness now checks directly
that every removed tool-loop node was appended by a call whose predecessor in
the run bore a response: RESPONSE_STARTED, COMPLETE, or INTERRUPTED with a
response start (startup recovery settles an open response as INTERRUPTED, the
only way an existing call reaches that state), or a failed stream whose resend
bore one. A closed terminal that completed or stopped without a response, and
every check above, are unchanged. No call is relabeled as response-bearing and
no response link is created. The failed turn's empty assistant is cut from the
next request, as for any closed turn; it is not sent.

### Integration recorded 2026-11-24: stream resends inside a run (TASK-42530, TASK-42532)

A llama.cpp stream that returns no content is resent without streaming on
its own `llama_fallback` run (task-19324). That resend is compared at dispatch
binding like a retry, with the call whose boundary directly precedes its own
(same owner, segment, turn, policy and surface, in ERROR): provider, model,
endpoint, generation settings, response format, reasoning controls, system
composition, rendered system parts, tool schemas and literal envelope must
match, except the overlay-proven streaming flip, which the envelope's `stream`
key carries too (the stream's envelope must read `"stream": true` and equal the
resend's with that turned false; a missing envelope refuses). TASK-42472 let a failed resend stand aside for the agent's
unchanged retry of the streamed call. A resend that bore a response is that
call's answer instead: the next TOOL_LOOP call of the run is admitted after it
as the step that carries its reply and tool results, and is refused if it
appends nothing. A resend of a tool-loop call takes the loop's turn from the
request, and is admitted only directly after the settled failed tool-loop call
it repeats, with nothing appended. The completed-turn witness counts a failed
or answering resend directly after a call of the run as part of that run, and
a resend that ends the turn is witnessed from the run origin of the call it
resent, with or without project context.

A self-hosted or Custom endpoint's refused stream, and a llama.cpp stream
with tools in the request, are resent as the run's next TOOL_LOOP call. When
that resend fails, an in-place retry that streams again is compared with the
streamed call the resend repeated, not with the resend, when that call failed
before any response and its stored settings equal the resend's apart from the
streaming flag (the resend was admitted only as that verified True -> False
flip). Every other target, setting and surface change remains refused.

### Amendment recorded 2026-11-24 (owner-approved): a provider fallback starts a new chain (TASK-42525)

The owner approved this on 2026-11-24 ("2 ok", approving the task's
recommendation). An agent's provider fallback (ADR-110) goes to another
provider, model or endpoint, and may re-encode the run's history for that
provider's tool protocol. It is not a retry, so the 2026-10-04 rule ("a failed
call authorizes an unchanged retry") refused it at dispatch, and a captured run
planned no fallback at all. Under Capture On a fallback now starts a new chain
of the same run. The retry rule inside a chain is unchanged.

1. **Identity.** A run's chains share its actor. The fallback mints a new
   chain, so its calls are run `actor:new_chain`. Its first call is that
   chain's sequence 0, on the TOOL_LOOP route: it is the run's next model call
   and carries the run's history. That shared actor, plus the call boundary
   order below, is the link to the failed chain. It is content-free and needs
   no schema.
2. **Who mints a chain.** Only the Console agent adapter of a primary
   Capture-On run. It does so when the runtime's call names a target other
   than its chain's, and only if that target's endpoint is an entry of the
   run's configured fallback list after the last entry a fallback used. Any
   such later entry qualifies, in list order, not only the next one: the
   runtime skips an entry that is not ready, and an entry passed over is spent.
   Each entry is used at most once, and the list is never walked back. Any
   other target change is refused before preparation, so nothing is reserved.
   A spawned child's preset fallback follows the 2026-11-26 amendment
   below. (Reworded
   2026-11-25 to match the adapter; the rule is unchanged.)
3. **Admitting the chain's first call** (in the reservation transaction, so a
   refusal rolls back and leaves no reserved call). The call whose boundary
   directly precedes it must be a call of another chain of the same actor. If
   that call is a failed llama.cpp resend, the streamed call it resent counts
   instead. That failed call must:
   - be a settled ERROR that never started a response, with no answering
     resend;
   - have the same owner, segment, turn and frozen policy;
   - still hold the surface tail.

   The new call must append and replace nothing: the run's history on the
   surface is what its earlier chains earned. Its provider or model must differ
   from the failed call's, because a call to the same target is a retry and
   stays in its chain. Its rendered system row, tool schemas and generation
   settings belong to its own header and are not compared with the failed
   call's.
4. **The run's origin** is the AGENT_FIRST call. A fallback chain reaches it
   through these links, followed back through earlier fallbacks. Every TOOL_LOOP
   origin check (owner, segment, turn, policy, source pin) applies to it as
   before. Later calls in the new chain are ordinary TOOL_LOOP calls of that
   chain: an in-place retry after one of them fails is compared with it, under
   the unchanged retry rule.
5. **Completed-turn witness.** A run is its AGENT_FIRST chain plus the fallback
   chains linked from it. The witness's origin is the AGENT_FIRST call. Every
   removed node must have been appended by a tool-loop call (sequence 1 or
   later) of one of those chains, and that call's predecessor in its own chain
   must have borne a response (TASK-42534). Every call boundary between origin
   and terminal must belong to one of those chains, or be a llama.cpp resend of
   one of their calls. A chain's first call appends nothing, so it never vouches
   for tool history.

Still refused:
- A fallback whose history projection rewrites rows already on the surface
  (native and fenced tool protocols, after tool activity). It needs a
  replacement, which this amendment does not grant. (Granted by the next
  amendment.)
- A fallback between providers that place the system prompt differently
  (llama.cpp sends it as the first message, a hosted provider does not). The
  new call does not continue the surface even before any tool call. (Granted
  by the next amendment.)
- A spawned child's preset fallback. (Granted by the 2026-11-26 amendment
  "a spawned child's preset fallback starts a new chain" below.)

### Amendment recorded 2026-11-26 (owner-approved): a spawned child's preset fallback starts a new chain (TASK-42564)

The owner approved this on 2026-11-26 ("Yes, new chain (Recommended)"):
"New ADR-337 amendment. The sub-agent's fallback is sent and traced as a new
chain. It only happens before any tool call, so no history rewrite is
needed." A spawned child's preset fallback (ADR-200) switches to the
preset's next `fallback_models` target before the child's first tool batch.
The amendment above refused it, and TASK-42556 made that refusal a visible
skip before any call. Under Capture On it now starts a new chain of the
child's run. The child amendment (2026-11-17) and the primary rules above
apply, with these differences:

1. **Identity and segment.** A child's chains share its actor. The fallback
   mints a new chain, so its calls are run `actor:new_chain`. The schema
   (v87) ties a child segment to the calls of one run identity, so the new
   chain opens a child segment of its own. It is linked, like the first
   one, to the same owner and spawning turn. The shared actor is the link
   between the chains. No schema change.
2. **Who mints a chain.** Only the Console agent adapter, for a child's call
   that names a target other than its chain's. The child's run must have
   durably selected that target as its active preset fallback: ADR-200
   persists the selected index before dispatch, and the index only rises.
   The index must also be later than the one the child's current chain uses.
   So only the preset's `fallback_models` entries qualify, once each, in list
   order. Any other target change is refused before preparation, so nothing
   is reserved. The new chain's first call is its segment's AGENT_FIRST, at
   sequence 0.
3. **Admitting the chain's first call** (in the reservation transaction, so
   a refusal rolls back and nothing is reserved). Every other chain of the
   child's actor must:
   - belong to the same owner and turn;
   - have no call that started a response (so no tool call came first, and
     no rewrite is needed).

   The latest of those calls, in insertion order, must be a settled ERROR
   with the same frozen policy, to another provider or model than the new
   call. Only that call is compared with the new target, as for a primary
   fallback: an earlier chain may have used it, so a preset `[B, A]` on
   primary A goes A, then B, then A. (Clarified 2026-11-26 after review.)
4. **Rechecked at dispatch binding.** The binding transaction repeats point
   3 for a child chain's AGENT_FIRST call. A failure there is an ordinary
   binding refusal.
5. **Later calls** of the new chain are ordinary TOOL_LOOP calls of its own
   segment, under the unchanged retry rule.
6. **Fail closed, visibly.** Under Capture On, a preset alternate that would
   not change the (execution provider, model) target is a visible skip
   before any call, with TASK-42556's copy (an unready alternate keeps its
   own reason). ADR-200 already keeps the switch before the first tool batch
   and walks the list once, so a fallback after a tool call or beyond the
   list is never attempted.
7. **The parent is unaffected.** The child's chains stay in child segments.
   They never append to, replace in, or get judged against the parent's
   surface, and the parent's next message is witnessed as before.

The Trace view numbers a child's calls by actor, so its fallback chain reads
as the same sub-agent (`sub-agent 1 · call 2 · agent first`).

### Amendment recorded 2026-11-24 (owner-approved): a fallback chain's first call may rewrite the run's tail (TASK-42525)

The owner approved this on 2026-11-24 ("Allow it, do it now"). It grants the
replacement the previous amendment withheld. It applies to one call only: the
first call of a provider fallback's new chain, admitted as that amendment
describes. That call may record one bounded rewrite of the surface.

1. **What it may remove.**
   - The surface's leading rendered-system slot. This is allowed only when
     that slot is the first active entry, the failed call's own request
     header carried it (a `rendered_system_row` component), and the new
     call's request has no leading system row: a provider that takes the
     system prompt outside the message list.
   - The run's own tool rows at the surface's tail, replaced by the new
     call's rows in the same places. This is ADR-110's re-encoding for the new
     provider's tool-call format.

   Nothing else is removed. Every other row must match the request unchanged,
   before and after the removal. That includes user and assistant rows,
   project context and provider continuations.
2. **Checks.** The removed tool rows are one contiguous run at the tail.
   - Every one of them is a tool-call or tool-result artifact.
   - Each was appended by a tool-loop call of one of the run's chains (same
     owner, segment, turn and policy) whose predecessor in its own chain bore
     a response. This is the completed-turn witness's TASK-42534 rule. A row
     may instead have been written by an earlier fallback rewrite of the run
     (a second fallback re-encoding the first one's rows), in which case the
     rows that rewrite removed must pass this check too.
   - The new rows match them one for one, kind for kind (tool call for tool
     call, tool result for tool result).
3. **Bound.** At most 256 rows are replaced, in one replacement with no
   chained links; more is refused. The removed system slot is one more row.
4. **Recording.** The slot is removed by a replacement whose node is a
   content-free removal marker. The service's surface projection, from which
   every planner, checkpoint and reader takes the active rows, drops it.
   Readers of raw nodes by sequence (the completed-turn witness's lineage
   query and the rewrite's own checks) see the marker; they count it as one
   of the run's dead rows, like the rows the rewrite replaced, and only when a
   fallback chain's first call of that run wrote it. The tool rows are
   replaced by an ordinary bounded replacement: the first new row takes the
   range's place and the rest follow at the end. Historical calls, request
   heads and the removed rows' bytes stay as they were. (Point 4 reworded
   2026-11-25: it said "every surface projection drops" the marker, which
   was not true of the raw readers.)
5. **Recheck.** The rewrite is rechecked in the dispatch-binding transaction.
   A later completed-turn witness accepts the rewritten rows only by
   rechecking, from the ledger, the rows they replaced, wherever those rows
   are. Its range starts at the run's first row and reaches down over the
   run's dead rows.

Anything outside this is refused, as before. That covers a rewrite on any
call other than a fallback chain's first, a removed row of another run,
actor or turn, a removed row that is not the leading system slot or a tool
row, and more than 256 rows. Refusal happens before the reservation commits.

Not granted here: putting a leading system row back. After a llama.cpp run
falls back to a hosted provider, the next captured send to llama.cpp was
refused, as any captured switch from a hosted provider to llama.cpp already
was. (Granted by the next amendment.)

### Amendment recorded 2026-11-25 (owner-approved): a new turn's first call may put the leading system slot back (TASK-42525)

The owner approved this on 2026-11-25 ("Allow it, do it now"): "A new turn's
first call may put the leading system-prompt slot back when the recorded call
had no system slot and the new request starts with a system prompt; it is the
mirror of the removal you approved." It covers the send that went back to
llama.cpp after a llama.cpp run fell back to a hosted provider, and a captured
manual switch from a hosted provider to llama.cpp. Both were refused
(`unsupported_surface_change`): llama.cpp sends the system prompt as the first
message, and the surface had no slot for it.

1. **Which call.** Only a new turn's first call, on the AGENT_FIRST or FRESH
   route. Never a retry, a fallback chain's call or a tool-loop call; those
   keep their refusals.
2. **Which shape.** The surface has no active rendered-system row: it never
   had one (the turn's earlier calls went to a provider that takes the system
   prompt outside the message list), or a fallback's removal marker removed
   it. The request's first row is a rendered-system row. Every other row is
   planned by the existing rules, unchanged, as if the slot were already in
   place: retained rows must match, and an append, a completed-turn
   replacement or project context follows its own rules. So a second system
   row is a changed row those rules refuse, and the request builder carries
   none after a message. Nothing else is relaxed.
3. **Recording.** Before its other writes, the call appends one
   rendered-system node directly after the surface tail, holding the
   request's system row as a first call's slot does. After its replacements,
   the surface projection moves the active rendered-system rows to the front
   in sequence order, so the slot leads again (and two leading system rows
   keep their order). The call's header carries the row as every later slot
   call's header does (`rendered_system_row`), so the reader rebuilds the
   request exactly. Nothing is removed; earlier calls, heads and bytes stay as
   they were. (Wording corrected 2026-11-25: it said "at most one is ever
   active", which a first call with two leading system rows contradicts.)
4. **Recheck.** The planner proves the shape in the reservation transaction
   and checks the slot like any leading slot (a system row, under the call's
   frozen policy). The dispatch-binding transaction checks the shape again
   before writing: the call is still its turn's first and the surface still
   has no slot. From then on the slot is an ordinary leading slot, which the
   run's tool-loop calls and the next send match under the existing rules.
   Its sequence sits mid-history, so a later Compact now or Edit & resend
   whose rewritten range starts before it stores that range as links that
   skip it: the slot stays where it is, and the dispatch-binding check of the
   chain accepts that one skipped row only as the projection's leading
   rendered-system row. (Added 2026-11-25 after the round-3 re-review: such
   a send was refused for a sequence gap.)

Still refused: a slot put back by any other call; a system row anywhere but
first; a request with two system rows; a second slot over a surface that
already has one (a different system prompt in an existing slot is the
existing header-owned rule, unchanged); and a change to any other row that
the existing rules refuse. Out of scope: a captured manual switch from
llama.cpp to a hosted provider with project instructions, which needs a slot
removed outside a fallback (a follow-up). (Granted by the next amendment.)

### Amendment recorded 2026-11-26 (owner-approved): a new turn's first call may drop the leading system slot (TASK-42550)

The owner approved this on 2026-11-26. The question asked was: "Should a new
turn's first call be allowed to drop that leading system slot (the mirror of
the 2026-11-25 slot-restore amendment, with the same checks and the existing
removal marker)?" The owner answered "Allow it (Recommended)". It covers a
captured manual switch from llama.cpp to a hosted provider. With project
instructions (`AGENTS.md`) the next message was refused
(`unsupported_surface_change`): llama.cpp sends the system prompt as the
first message, so the surface leads with a rendered-system slot, and the
hosted request has no row for it. Only a fallback chain's first call could
remove the slot (the second 2026-11-24 amendment).

1. **Which call.** Only a new turn's first call, on the AGENT_FIRST or FRESH
   route, as for putting the slot back. Never a retry, a fallback chain's
   call or a tool-loop call. A fallback chain's first call keeps its own
   rule (the second 2026-11-24 amendment); this one does not apply to it.
2. **Which shape.** The surface's leading active entry is the rendered-system
   slot, and the request has no leading system row: its first row is neither
   a rendered-system row nor a system-role message. Only the slot is removed.
   Every other row is planned by the existing rules, unchanged, as if the
   slot were already gone: retained rows must match, and an append, a
   completed-turn replacement, a rewritten tail or project context follows
   its own rules. Nothing else is relaxed.
3. **Recording.** Before its other writes, the call removes the slot with the
   existing content-free removal marker (`surface_removal`,
   `TraceOmissionReason.SURFACE_SLOT_REMOVED`): a removal-only replacement of
   the slot's sequence whose node is the marker, directly after the surface
   tail. The call's other rows follow the marker. The surface projection drops
   the marker, so nothing takes the slot's place. No schema changes. Earlier
   calls, their heads and the slot's bytes stay as they were.
4. **Recheck.** The planner proves the shape in the reservation transaction.
   The dispatch-binding transaction checks it again before writing: the call
   is still its turn's first, the slot still leads the surface, and the
   request still has no leading system row. A refusal there writes nothing
   and leaves the call reserved, like any binding refusal.
5. **After a drop.** The surface has no slot, so a later switch back to
   llama.cpp puts it back under the 2026-11-25 amendment. The marker sits
   mid-history: a later Compact now or Edit & resend whose rewritten range
   starts before it spans it as a dead sequence, which counts toward the
   range's 256-sequence bound like the rows an earlier replacement left
   dead. Because the marker comes before the call's own rows, the next
   send's completed-turn replacement (project context, the run's tool rows)
   starts after it, and the raw-node readers that count a fallback's marker
   as one of its run's dead rows (`rewritten_sequences`) are unchanged.

Still refused: dropping the slot on any other call; dropping a leading row
that is not the rendered-system slot; dropping the slot from a request that
still leads with a system row; and a change to any other row that the
existing rules refuse.

### Amendment recorded 2026-11-26 (owner-approved): Edit & resend, Regenerate and Continue are traced (TASK-42560)

The owner decided this on 2026-11-26. The question asked was: "TASK-42560: in
a captured chat with AGENTS.md, after Edit & resend, Continue or Regenerate
(and Retry, the same family), the next message is refused with 'Trace capture
could not start'. It happens even when the provider never changes. Those
replies go out with capture off (per the 2026-10-27 ruling), and the rule that
admits the next send after them (the rewritten-tail rule) refuses
project-instruction rows. Without AGENTS.md the next send works. What should
happen?" The owner chose "Capture those actions": "Reverse the 2026-10-27
ruling: Edit & resend, Continue and Regenerate are traced themselves, as Retry
will be (TASK-42555). This is larger work, and it overlaps #3717."

This supersedes the 2026-10-27 sentence "Edit & resend and Regenerate
themselves remain uncaptured". Retry, Impersonate and citation repair are
unchanged: Retry is TASK-42555's; Impersonate never adds to the transcript.

1. **Capture mode.** Each action freezes the Capture-On request a manual
   send of the chat would: the chat's effective capture policy (global,
   conversation and the one-time next-send choice), the saved rows it read
   before any per-send transform, and its prompt mix-ins composed into the
   request. Under Capture Off it sends as before. Three kinds of action
   still send with Capture Off whatever the policy, as before, each a
   follow-up (corrected 2026-11-26 after review):
   - one that sends the pinned response prefill: Edit & resend, Regenerate,
     and Resend (a plain Continue sends none and is traced). A captured send
     with a pinned prefill already stops at the chat's second message,
     `surface_prefix_mismatch` (TASK-42583);
   - any action in a chat whose provider replays its own continuation
     checkpoints (Kimi reasoning), whose agent requests carry the saved
     replies as provider artifacts that the proofs below cannot name
     (TASK-42584); when that lookup fails, the action sends this way too and
     the stream refuses the conflict itself;
   - a Continue of a message with later rows after it (other than
     transcript-only system rows): its request runs only through the
     selected message, but its reply is appended at the end of the chat, so
     its call would re-record that turn and drop the later ones (TASK-42586).

   An action that follows the policy (traced, or Capture Off) uses up the
   one-time choice as a send does; one of the three above leaves a one-time
   Capture On for the next send (corrected 2026-11-26: the first build left
   every choice armed for a second send). A temporary chat with Capture On
   refuses an action that would be traced before any row is created
   ("Capture On needs a saved chat. Save the chat or turn Capture off, then
   try again."), as decision 15 allows no durable call before Save; the
   three above send as before. Resend of a broken turn that re-runs from its
   user message uses Continue's body and route, so it is traced the same
   way; its in-place Retry of a failed reply is Retry's.

2. **Which call is the action's.** On the plain provider path the call's
   route names it (EDIT, REGENERATE, CONTINUE). On the agent path the run's
   first call is AGENT_FIRST, and every call of the run carries the action in
   its route descriptor, copied from the request the action froze; a
   llama.cpp resend of one of its calls keeps it. The descriptor is
   content-free, is not stored, and grants nothing by itself: only the rules
   below read it. A plain-path action call counts as its turn's first call
   for the leading system slot (the 2026-11-25 and 2026-11-26 slot
   amendments), and an unresolved earlier call of its turn refuses it, as
   for a FRESH call.

3. **The call's turn.** Edit & resend: the edited user, a new turn.
   Regenerate and Continue: the saved user that the replaced or continued
   reply answers. A Continue's request ends with a provider-only
   continuation instruction (a user-role `active_request` artifact) after the
   saved reply it extends, then the turn's project context. The call belongs
   to the saved user before that reply: the planner steps back over the
   instruction and one or more saved assistant replies, which must lead
   directly to a saved user row. A Regenerate of a continued reply has the
   same shape. Only a call naming Continue or Regenerate steps back, and
   only when the trailing row's text ends with Console's instruction
   ("Continue and extend the selected message.", after any prompt mix-in
   body); an Edit & resend's call, or one naming no action, never does
   (2026-11-26, after review). A later call of the run (a tool loop, a resend) takes its turn
   from its last saved user row, and the existing origin checks then apply.

4. **The action's call re-records its turn.** The call replaces the recorded
   surface's tail from its turn's user row, even when that row matches the
   recorded one, so that afterwards every row of the turn was written by this
   call, the shape a normal send of that turn leaves. Nothing after the user
   row is retained; the completed-turn transition, the both-domains append and
   a retained suffix do not apply to this call. The replacement rows are, in
   order:
   - saved history before the user, only when the matched prefix stops
     earlier, under the rewritten tail's rules (2026-10-27);
   - the user (its saved revision or its admitted current-turn transform);
   - for a Continue, its saved replies and then its instruction;
   - the turn's project context (`project_instruction` artifacts).

   The proof is the rewritten tail's: every saved row's message is the direct
   parent of the next; the user is the call's own turn; a Continue's replies
   are saved assistant revisions; the oldest row hangs off the last retained
   saved row, an active memory's boundary, or the root; without it the call
   is refused, even for a one-row replacement. Engineering clarification
   (2026-11-27, after review): the oldest row may instead hang off a failed
   reply whose parent is the last retained row and that holds no image,
   attachment, continuation or thinking (it may keep the partial text of a
   stream that failed); the request skips that reply (a send's provider
   outage, or a failed Continue or Edit & resend, before the turn the action
   works on), and the dispatch-binding transaction rechecks it, as for the
   send after an action's run (point 5). Before, an action on
   the turn after such a reply was always refused. The instruction and the
   project rows are provider artifacts under the call's frozen policy.
   The replaced span keeps the 256-sequence and 256-link bounds (2026-11-06),
   and incoming rows count toward the 256-row bound. The planner proves it
   in the reservation transaction; the dispatch-binding transaction rechecks
   the chain and anchor, as for any rewritten tail.

5. **The send after an action's run.** A normal FRESH or AGENT_FIRST send
   whose segment's latest call belongs to a run that re-recorded its turn
   is planned by the rewritten tail instead of the completed-turn transition.
   The run is recognised from the ledger: its first call (sequence 0, AGENT_FIRST
   or an action route) wrote its pinned user row as the first row of a
   replacement that started at a user row (or at a chain's placeholders),
   which a normal send's own call does only when its one-item replacement
   removed a deleted message's user row or a Continue's instruction (an
   `active_request` artifact), on the agent path (2026-12-03; the rewritten
   tail then proves the next send as here); every call after it belongs to
   the run (or is a llama.cpp resend of one of its calls); the latest call is
   settled. Engineering clarification (2026-11-26, after review): a later
   call of the run the trace refused and marked not dispatched before it
   bound any row (point 7) is passed over, and a latest call whose response
   the trace holds only as a provider artifact (a tool-call response after
   which the run ended: the emergency stop holding its tool turns, a
   breaker, the turn budget) bore no saved reply, so the run counts as
   bearing none; a saved response the trace cannot verify still refuses.
   The completed-turn transition finds a turn's last call the same way,
   passing over a call settled not dispatched before it bound any row: it
   reached no provider and changed no surface. A canceled trace pause
   leaves one too; on the agent path its next send was refused before
   (`unsupported_surface_change`), and now it is planned as after the
   turn before it.
   The replacement then:
   - removes only rows the run wrote after its user row, or from that row
     when it is a transform, whose saved source then leads the replacement;
   - carries, before the new user, the latest call's verified saved
     response when the run bore one (complete or stopped); when the run bore
     none (it failed before any response), nothing, or the reply an earlier
     call of the same turn bore with a verified link (a failed Regenerate
     leaves the original reply on the path);
   - ends with the new user and its project context;
   - may hang off the run's own failed reply when that reply holds no image,
     attachment, continuation or thinking (it may keep the partial text of
     a stream that failed; corrected 2026-11-27 after review) and its parent
     is the last retained row (a failed Continue or Edit & resend; the next
     request skips it), and only when the run bore no response the trace
     can name: a failed call's response link, partial or not, is never
     carried.
   A reply the run did not bear, such as one a later Capture Off Retry wrote,
   is refused here: Retry is TASK-42555's. The dispatch-binding transaction
   recomputes the run from the call directly before the reserved one and
   rechecks every point. A replacement that starts before the run's user row
   (after Compact now, say), or that starts at it but carries another row
   there (a Capture Off Edit & resend of that message, or a switch back to
   the branch the action replaced; 2026-11-26, after review), is an ordinary
   rewritten tail, as before, with no project context.

6. **What the trace shows.** Historical calls and heads stay as they were
   (decision 10): a Regenerate's or Edit & resend's earlier call keeps its
   request and response, and the action's call is a new call of its turn
   with the new reply, so the turn lists both. A Continue's continued reply
   is found through its response link. A Regenerate on a provider other than
   the replaced reply's is admitted under the rules for a turn's first call,
   like any send.

7. **Refusal.** A shape outside these rules is refused before the provider is
   contacted. When the action's prompt mix-ins cannot be composed, it is
   refused as the reply path refuses them ("Mix-in attempt could not be
   saved; response was not sent."), and a one-time next-send choice stays
   armed. Amended 2026-11-26 by the owner's decision below: when the trace
   refuses the action's own call (its reservation or dispatch binding)
   before anything is sent, or the action's trace request cannot be frozen,
   on the agent path and the plain path alike, the action is undone:
   - a refused binding's established reservation is first marked not
     dispatched, as a canceled trace pause does. A refusal that holds no
     reservation is undone only when no call of the action's turn was
     reserved since it began (a factory that fails after its own commit
     leaves one, whose state is unknown);
   - the active branch is set back to the leaf before the action, then its
     empty reply (for an Edit & resend, the edited message with it) is
     removed, then any skipped-skill note it added (a note that cannot be
     removed stays off the branch; the action is still undone);
   - a one-time next-send choice stays armed; the citation-repair
     "original attempt" previews that Regenerate and Edit & resend clear
     before streaming are restored; Edit & resend records its "message
     edited" event once its stream ends (or raises) and the action was not
     undone, so the event follows the reply's own events (corrected
     2026-11-27 after review);
   - the status line and a notification say "Not sent: trace capture could
     not start. Choose Capture off for the next send, or turn Capture off
     for this chat." (with " Your edit was not kept." for an Edit & resend).

   What stays (corrected 2026-11-26 after review): on the agent path the
   failed agent run is still listed in the Run log; the mix-in attempt
   record saved for the removed reply stays; the undo's own writes (the
   reply's tombstone, the branch selection) are recorded as for any delete
   or branch switch.

   The reply is kept, and fails with "Trace capture could not be saved, so
   this reply stopped." (for a Regenerate, whose earlier reply is shown
   again: "Trace capture could not be saved, so the regenerated reply
   stopped. The earlier reply is shown."), when it holds any content (text,
   an image, an attachment, a continuation, thinking, tool output or a diff),
   when a call of the action's own turn reserved since it began was
   dispatched (a later tool-loop call refused; calls of other turns or chats
   never count), when the refused call's dispatch is unknown, its reservation
   could not be marked not dispatched or is unknown, or when an undo write
   before the reply's removal fails (the branch is then set back to the
   reply). The run is settled either way, and a one-time choice is used up
   only when a call of the action's turn was dispatched. After a kept reply
   whose run was sent, the next captured send is planned by point 5 (its
   refused later call is passed over). A kept reply whose request was never
   sent: with an unknown reservation, or one that could not be marked not
   dispatched, its reserved call can stop later captured messages at "Trace
   capture could not start" (Send without capture sends them) until startup
   recovery settles the call: after an Edit & resend always, and after a
   Regenerate or Continue with project instructions on the agent path; other
   shapes plan the next send as usual. Even where the next send goes out, a
   further Regenerate of the turn that holds the reserved call is refused
   (`trace_fresh_turn_requires_owned_recovery`) and undone until startup
   recovery settles the call, and so is a Continue right after a kept
   Regenerate. A Continue right after a kept Continue, and any Continue
   once a later message was sent, continues a reply that is no longer the
   chat's last message, so it is sent with Capture Off (point 1,
   TASK-42586): no call is recorded and nothing is undone. An Edit & resend
   of that turn is sent and traced as a new turn (corrected 2026-11-27
   after review). When the reservation was settled and only a
   later undo write failed, the next send after a kept Regenerate or Continue is planned as
   usual, while a kept Edit & resend's edited branch is one no rule names, so
   the next captured message after it may stop at "Trace capture could not
   start" (Send without capture sends it). Corrected four times on
   2026-11-27 after review. Its Retry is Retry's
   (TASK-42555).

   Owner decision (2026-11-26). The question was: "When the trace refuses
   one of these actions' own call (rare), the empty reply it already saved
   stays as a failed reply. Every later captured send in that chat then
   stops at 'Trace capture could not start' until the user picks Send
   without capture. Which fix should go in?" The answer was "Drop the empty
   reply (Recommended)": "When the trace refuses before anything is sent,
   remove the action's empty reply and say why. The chat is left as it was
   before the action, so the user can try again or turn Capture off. Small,
   and stays clear of PR #3717." The copy's "Try again" was replaced after
   review: retrying repeats a structural refusal, while the one-time Capture
   off for the next send applies to actions too.

8. **A skipped failed reply** (2026-11-26, after review). After an action's
   run that bore no response, when the run's user was a transform (prompt
   mix-ins), the replacement starts at the run's user row and restores the
   user's saved source as its one history row; the new user then hangs off
   the run's failed reply, which holds no image, attachment, continuation
   or thinking (it may keep a failed stream's partial text; 2026-11-27) and
   whose parent is that source. The request skips that reply. The witness
   names it, and the dispatch-binding transaction rechecks that it is still
   failed and holds none of those, and is still the user's parent. No other rewritten tail skips a reply: a
   wider rule (any tail) admitted a legacy wrong-owner ledger that
   `test_legacy_artifact_history_remains_frozen_and_has_explicit_recovery`
   keeps frozen. (Lifted for a tail's oldest row by owner decision 15,
   2026-12-03: any rewritten tail may hang off a reply the request skips;
   that test still passes. A skip inside the history stays refused.)
   (Corrected 2026-12-19, owner decision; TASK-47821: since owner decision 17,
   2026-12-06, that legacy ledger is no longer frozen in every case. When the
   stopped run's failed, empty reply hangs off the last history row, the next
   message skips it and is captured. Its call records the saved revision in
   place of the legacy row, and the legacy calls stay as they were. The test
   failed on dev until #4197 (TASK-46527) re-pinned it to that case, with a
   negative control in which the reply cannot be skipped and the message is
   refused. A skip inside the history is still refused, and keeps its explicit
   recovery: Send without capture or Cancel. A Retry of the unchanged ledger
   refuses again but keeps the same turn and a fresh recovery.)

Still refused: an action call over provider continuations in the replaced
range (as for any rewritten tail); a re-record whose matched prefix stops
before history the rewritten tail cannot prove; project context in a
rewritten tail of any other send (lifted for the send's own turn by the
amendment of 2026-11-30, owner decision 5); and every shape the rules above do not
name. An action the trace refused before dispatch no longer leaves a failed,
empty reply on the path (point 7, 2026-11-26), so the sends after it are
planned as after no action; a kept reply's next send is planned by point 5.
Out of scope: citation repair (TASK-42585).

### Amendment recorded 2026-11-28 (owner-approved): a trace card's Retry re-dispatches its turn (TASK-33621.6)

The owner approved this amendment on 2026-11-28 ("Approve (Recommended)"). Its
first text named only the prompt mix-in rows and the `AGENTS.md` rows, while the
code also accepted the rows of a turn a chat dictionary or another turn
transformation changed. On 2026-11-29 UTC (2026-11-28, the owner's date) the owner
approved naming those rows as well ("Approve (Recommended)"): the code stays as it
is, under the same conditions.

A turn's first call fails, the agent's in-place retry reserves nothing, and the
send pauses on the trace card. The card's Retry re-dispatches the same turn in a
new run. Nothing changed in the request, so the new run appends nothing: it
reuses the rows the failed first call appended. The completed-turn transition
(amendment 2026-09-05; clarification 2026-09-07 for project context) required
every removed row to have been appended under a call of the answered run, and
so refused the next captured message (`completed_tool_turn_lineage`).

A removed row may now have been appended under the earlier failed first call:

- It is the turn's own transformed row (the prompt mix-ins composed into the
  user message, or the `active_request` row of a turn a chat dictionary or
  another turn transformation changed), a project-instruction row (`AGENTS.md`)
  of the turn, or both.
- The earlier call is the first call (sequence 0) of another run, under the
  same owner, segment, turn and disclosure policy, with the answered run's first
  route.
- The answered run's first call re-dispatches it: same turn, same segment, with a
  later call boundary.
- Every other sent call of the turn in that segment before the answered run's
  first call ended in `error`: the earlier run's own calls, its provider fallback
  chains and llama.cpp resends (each on a run id of its own), and the runs of any
  cards in between. One call that is open, has an unknown delivery, was stopped or
  was answered refuses the next message. A never-sent call (settled not dispatched
  before it bound any row; amendment 2026-11-26, point 5) is passed over.
- Ported on 2026-11-29 from the PR's parallel rebase (957fc4c769; the owner chose
  this version, with the other's refusals ported): a call with no call boundary, a
  call of one of those earlier runs after the answered run's first call, and a turn
  of more than 256 calls refuse.

The reply that answered the turn still passes its own proof, and the other rules
of the transition (range, order, values, tool history, surface replacement,
foreign calls) are unchanged. Historical calls and heads stay as they were. A
re-dispatched attempt's `trace_call_id` is ADR-286's (Operational replacement
proof). The trace recorded no explicit re-dispatch then; TASK-33621.181's record
(amendment 2026-11-29, point 2) replaces the inference.

### Amendment recorded 2026-11-29 (owner-approved): a Retry is traced as a new run of its turn (TASK-42555, TASK-33621.171, TASK-33621.181)

The owner decided on 2026-11-26 for a Retry of a failed turn, "Trace as a new run
(Recommended)": "New ADR-337 amendment: the Retry is traced as a new run of the
same turn. The next message's checks count the turn's failed runs plus the Retry
run as one set. A Retry's first call may drop the failed run's own tool rows,
bounded like the fallback rewrite. Built after #3717 merges, reusing its retry
record (TASK-33621.181)." On 2026-11-21 the owner decided for **Retry anyway**:
"record the retry. While Capture is on, Retry anyway reserves and records its own
trace call like any other send. The killed call it replaces is closed as abandoned
or unknown." On 2026-11-28 the owner decided to build it right after #3717
("Merge, build .171 next (Recommended)"). On 2026-11-29 the owner approved this
text ("Approve (Recommended)"), told of three points beyond the earlier words: the
one set is implemented by re-recording the turn under the Retry's run, with the
set proved on the rows removed (points 4 and 5); a user's Retry goes ahead over a
delivery that stays unknown, and Regenerate and Continue work afterwards (point
8); an unchanged Kimi Retry appends nothing (point 4). The owner decided the same
day that a shape the trace cannot record is refused ("Refuse with the copy
(Recommended)", point 9). This supersedes "Retry ... is unchanged" in the
2026-11-26 amendment; Impersonate and citation repair stay Capture Off.

1. **Which Retries.** Retry of a failed reply (also from Resend and the queue),
   Retry anyway, and a Retry response that rebuilds its request. Each freezes the
   Capture-On request an action does (2026-11-26, points 1 and 2): the chat's
   policy now, the saved rows read before any transform, its mix-ins composed.
   Under Capture Off it sends as before. A Retry response that resumes a request
   the app still holds, and the trace card's Retry, are the send's own calls, as
   before. A Retry uses up the one-time next-send choice it honours.

2. **The record.** The reservation that re-dispatches a turn writes a
   `turn_boundary` event with the turn's id directly before its `call_boundary`,
   in the same transaction, when the turn already holds a call under the owner. A
   Retry's first call re-dispatches; so does the first call of the run the trace
   card's Retry starts. No other call does. The record is content-free, adds no
   schema, and replaces the inference of the 2026-11-28 amendment: the mix-in
   binding, its reader and the rule for a trace card's Retry recognise a
   re-dispatch by it (ADR-286, Operational replacement proof).

3. **The call.** The first call is the turn's first call of a new run: RETRY on
   the plain path, AGENT_FIRST naming RETRY on the agent path. It belongs to the
   saved user the reply answers; a Retry of a failed Continue steps back over the
   instruction and the continued replies, as a Continue does. It counts as a
   turn's first call for the leading system slot.

4. **The call re-records its turn** (2026-11-26, point 4), and appends it when the
   trace holds no row of it. The replaced range is one replacement of at most 256
   stored sequences, with no chained links, as for a fallback chain's rewrite. One
   exception: a request that carries provider continuations and equals the
   recorded surface exactly appends nothing; anything else over continuations is
   refused.

5. **One run set.** The turn's run set is every call of the turn under the owner
   before the Retry's first call (the failed runs, their fallback chains and
   resends, the runs of any cards and earlier Retries) plus the Retry's run. Every
   row the Retry removes after its turn's user row must have been appended under a
   call of the set (or be inherited from a fork's source) and must not be a user
   row. So a Retry drops the failed runs' own tool rows and project rows, and
   nothing of another turn. It is proved in the reservation transaction; the
   binding transaction rechecks the surface head, and rows and call identities are
   immutable.

6. **The next message** is planned as after an action's run (2026-11-26, point 5):
   the replacement removes only rows the Retry's run wrote. An action that
   appended its turn (nothing of it was recorded) may be the origin of the
   completed-turn transition, under every check of that transition.

7. **The call a Retry anyway replaces.** Before the Retry is sent, each
   `dispatch_started` call of the turn is closed as `dispatch_unknown`, as startup
   recovery closes it, without the grace period: the user confirmed that the
   request may have been delivered. It is never reported as answered, failed or
   never sent. A call whose response started settles as before; a reservation is
   left to startup recovery.

8. **Unresolved calls.** A Retry's first call is not refused by an unresolved call
   of its turn: it is always the user's explicit action on a reply that failed, or
   on a delivery shown as unknown. A call before a re-dispatch record of its turn
   no longer counts as unresolved, so Regenerate and Continue work after an
   answered Retry anyway. No other first call is relaxed, and the 2026-11-28 rule
   still refuses to prove a turn by a run reused over a call that did not fail.

9. **Refusal.** When the trace cannot record the Retry, nothing is sent and the
   user is told: "Not sent: trace capture could not start. Choose Capture off for
   the next send, or turn Capture off for this chat." The failed reply keeps its
   text and its Retry; a Retry anyway keeps its panel. An established reservation
   is marked not dispatched. Refused: a failed reply with later messages; a pinned
   response prefill; provider continuations outside point 4; a removed row outside
   point 5; more than 256 sequences; a temporary chat with Capture On ("Capture On
   needs a saved chat...").

Historical calls and heads stay as they were: the failed or killed calls keep
their requests, and the turn lists them and the Retry. No schema change.

The points above are the approved text, unchanged. What the build and the owner
added on 2026-11-29 follows; a bullet that adds to a point names it.

- **Added to point 5: turns off the branch (owner decision 2026-11-29, "Allow
  off-branch rows (Recommended)").** Verbatim: "Point 5 gets one sentence: rows of
  turns that are no longer on the chat's active branch (deleted, or on another
  branch) may also be dropped, as for an ordinary message. Rows of any turn still
  on the branch stay protected; the rule is proved from the saved messages, not
  guessed." As built: the run set counts from the turn's own user row (its saved
  message, or its mix-in or active-request row under a call of the turn), wherever
  it sits; rows before it are history, proved as a rewritten tail. After it a row
  goes when its message and the call that wrote it belong to the turn or to a turn
  off the branch, or when its message alone is off the branch. The retried turn is
  the branch's last (point 9: its press found no later message on the active
  path), so the branch is the way up from its message. A turn is off the branch
  when its user message is deleted; when its way up joins the branch, also at the
  retried turn itself (below another of its replies, or below the retried one after
  a /rewind); or when it starts at another root and one of the two roots is marked
  as a branch of the first message. Anything else is no proof and refuses: a
  missing or deleted parent, an old row saved without its parent, a message of
  another chat, a row no call wrote. A row of a turn the chat's saved active leaf
  hangs below, after the retried one, contradicts the press and refuses wherever it
  sits. It is read in the reservation transaction. An Undo or a branch
  switch before the binding ends as one after the Retry, or after a Regenerate,
  does: the trace holds the request that was sent, and the next message proves its
  branch again or stops at the card.

- **Point 4's bound** counts the whole removed range, the history before the
  turn's user row included (what Compact now dropped, for example).

- **Added to points 2 and 8: Resend (TASK-33621.171, AC #5).** Point 2 says "No
  other call does" and point 8 "No other first call is relaxed". Both now also
  name one more call: the first call of a Resend that starts its turn again from
  the user message (the 2026-11-26 amendment's Continue call). It is the same
  explicit decision to send the turn again, whatever ended the turn (a Discard, a
  Stop, a deleted reply), so it is recorded (point 2) and not refused by an
  unresolved call (point 8). It closes no call: the user said nothing about the
  delivery.

- **Added to point 2: an accepted send's own call.** Its first call is recorded
  as a re-dispatch when the turn already holds a call: the trace card's Retry, and
  a Retry response that resumes the held request. Point 8 stays: that Retry
  response is refused over a call whose delivery is unknown, as before (the plain
  path after a failed dispatch checkpoint, TASK-33621.213; superseded by decision
  11 of 2026-11-30 below). A direct call with a
  response prefill records nothing and is sent and captured as before.

- **Added to point 9.** A failed reply with no saved user message before it (a chat
  that opens with an automatic turn) is refused too: a call belongs to a saved user
  turn. "Later messages" are a user message, or a reply that did not fail and holds
  something (an answered Continue of the failed reply, for example). A Retry whose
  branch was switched away while it prepared is refused with "Turn changed before
  replay; try again."

- **Prompt hook context (owner decision 2026-11-29, "withhold").** As for a new
  send (TASK-33620.1.18.1.6): under Capture On, a UserPromptSubmit hook's context
  stays out of the request of every action that runs the hook again (Retry and
  Resend of a failed reply, Resend from the user message, Continue of the latest
  reply), and the request is captured. The hook still runs and can still block.
  The chat's last hook-origin row says what the last request did with the context:
  the send's own notice, or one added when the row before says something else or
  is gone. The added row, a Retry's skipped-skill note and the use of the one-time
  choice wait until the request goes out; a replay that stops before that has
  nothing to take back. For a reply with later turns (a Capture Off Retry) the row
  stands at the end of the chat, as a row cannot be put between saved ones without
  moving a later message off its siblings; it names the retried message, so it
  reads true there. A request sent with Capture Off carries the context. What a
  plugin hook adds to the request is not withheld, as for a new send, and refuses a
  Retry (point 9). TASK-33620.1.18.1.9 (a captured turn that carries the context)
  replaces this.

- **A run hook's rows in the branch (owner decision 2026-11-29, "Approve
  (Recommended)").** The proof of a re-recorded turn
  (2026-10-27; 2026-11-26, point 4) links each row's message to the next row's
  parent. A run hook's SYSTEM row (the context it printed, that notice, or "Send
  blocked by hook: ...") is saved below the reply it follows, and the next user
  message below it; no request carries it. The proof passes over these three, and
  over no other row (widened by the amendments of 2026-12-23 and 2026-12-29). Before, every Regenerate,
  Edit & resend, Continue and Retry was refused from the chat's second message on.

- **A crash or a Stop during a Retry (owner decisions 2026-11-29: the documented
  limit stays for a crash, "ok do so", and for a Stop, "Same: document it
  (Recommended)").** A Retry has no recovery card. Pressing Retry or
  Resend again goes ahead (point 8). A new message instead is refused where one
  after a crash or a Stop of a send or a Regenerate is: the Retry's call may have
  been answered. After a crash that is a chat with prompt mix-ins, or with
  AGENTS.md on the agent path (TASK-33621.207); after a Stop likewise
  (TASK-33621.216). Before, the Retry was untraced, so a message after one
  stopped in a mix-in chat was captured. Superseded by the amendment of
  2026-11-30 below.

### Amendment recorded 2026-11-30 (owner-approved): the next message may re-record a turn of unknown delivery (TASK-33621.207, TASK-33621.216, TASK-42658)

The owner decided on 2026-11-30, "Re-record the turn (Recommended)". The question,
verbatim: "Three cases: Stop before any reply arrives; the app crashes during a
Retry or Regenerate; or Send without capture is used after a captured call failed.
In each, the trace can't know whether that call's request was answered. In chats
with AGENTS.md or prompt mix-ins, the next message then stops at "Trace capture
could not start" every time. Proposed rule (an ADR-337 amendment): the next
message may re-record that turn's rows, the way an approved Retry does. The
unknown call stays "delivery unknown" in the trace, and the trace records exactly
the new request. Nothing is ever reported as answered or not sent." The option,
verbatim: "The next message is sent and captured in every shape measured. Rows of
other turns stay protected, and the bound is the same 256 rows. Earlier calls stay
in the trace history."

1. **When.** Only when the proofs of the 2026-09-05, 2026-11-26 and 2026-11-29
   amendments refuse the next message's first call (a send's, not an action's,
   in the chat's own segment), so a shape captured before keeps its proof. The
   segment's latest sent call (calls never sent passed over, as in point 7 of
   2026-11-26) belongs to an earlier turn T, bore no response (no response start,
   no response link; its run bore none either), and is:
   - `dispatch_unknown`, or `dispatch_started` left by a crash before startup
     recovery; or
   - `error`, when the request carries a saved reply of T that no call of T
     bore: T was answered without capture (Send without capture, a Capture Off
     Retry). The reply may be a partial one that was stopped.

   The existing proofs' refusal must be one of the surface shape's
   (`_REFUSALS_A_RERECORD_MAY_LIFT`). After a Continue stopped before any reply
   the next message needs no re-record outside AGENTS.md agent chats: it is a
   one-item replacement of the Continue's instruction row, and the message
   after it is captured too (clarification of 2026-12-03, TASK-33621.221; the
   documented limit recorded here before is lifted). An action's first call is never planned this way (the
   runtime tries a re-record only for a send's first call): planned as a send,
   it would skip the action's own rules, such as a Retry's one-link bound and
   its run-set check. A refusal is recorded once: the first plan's record is
   kept back while a re-record may follow. When no re-record goes ahead (none
   qualifies, its plan is refused, or an error is raised meanwhile), the
   re-record plan's own record is written if it made one, else the first plan's.
2. **How.** As the send after an action's run (2026-11-26, point 5): the
   replacement starts at or after T's user row, the row the run of that latest
   call appended (a send's first call) or re-recorded (an action's); every row
   after it was written by that run (a send's call that itself re-recorded the
   turn before it, as after two Stops in a row, replaced that turn's context
   rows with its user row: that replacement counts too); the rows the request carries are the saved
   branch, parent-linked through the new user (rewritten tail; run-hook rows
   passed over, 2026-11-29); between T's user row and the new user only T's saved
   replies that no call of T bore, or a reply the request skips; the new turn's
   project rows may follow; one replacement of at most 256 stored sequences.
3. **What the trace says.** T's calls keep their states: an unknown delivery stays
   unknown, a failed call failed. Nothing is reported answered, failed or never
   sent. The new call records exactly its request; T's earlier calls and heads stay.
4. **A reply the request skips.** The proofs' skipped reply (2026-11-26) is a
   failed reply, or now any reply that holds nothing (no text, image, attachment,
   continuation or thinking): a Stop before any response leaves one, and so does a
   crash during a Regenerate. The request skips both, in every state. After two
   Stops in a row in a mix-in chat both replies hold nothing: the one above the
   re-recorded turn's user row and the one below it are skipped together.
5. **Still refused.** A latest call that is reserved or answering, or that bore a
   response (only the completed-turn proof may carry a response); a failed turn
   with no answer outside the trace (its own proofs); a replacement reaching before
   T's user row (an ordinary rewritten tail); another turn's message between T and
   the new message; another owner's or a child's rows. Binding re-reads the latest
   call (it must be the one planned) and the saved chain. A reply of T is never
   carried when a call of T bore a response linked only as a sanitized artifact
   (an Emote-stripped character reply, or any unverified response): that link
   names no message, and only a verification proof may carry a reply a call bore.

This supersedes the documented limits of 2026-11-29 for a crash or a Stop during a
Retry, and TASK-42658's refusal after Send without capture. No schema change.

### Amendment recorded 2026-11-30 (owner-approved): after a request sent with Capture Off, the next message records its own turn's context rows (TASK-33621.220)

The owner decided on 2026-11-30 (decision 5 of that day, from the hook-context
design TASK-33620.1.18.1.9), "Admit them (Recommended)". The question, verbatim:
"With full support, a prompt hook's context is recorded like AGENTS.md. Today
AGENTS.md agent chats already stop the next captured message at 'Trace capture
could not start' after any request sent with Capture Off: Send without capture,
Continue from an earlier message, a one-time Capture Off send or Edit & resend
(measured on dev). Hook chats would inherit that. Proposed ADR-337 change: a
message after such a request may record its own turn's context rows (hook
context and AGENTS.md) at the end of the rewritten history, under its frozen
policy, as Edit & resend and Retry already may." The option, verbatim: "Measured:
all four journeys are sent and captured in every shape (hook, AGENTS.md, mix-ins,
agent and plain path). It also fixes four AGENTS.md reds that are on dev today.
About 4 product lines; the earlier history is proved as before."

1. **Rule.** An ordinary rewritten tail (2026-10-27) may end with the current
   turn's own context rows, under the call's frozen policy. Everything before
   them is proved as before: the saved branch, parent-linked through the current
   user, with its anchor; one replacement of at most 256 stored sequences. The
   dispatch binding rechecks the rows' kind.
2. **The turn's context rows** are one named family
   (`console_trace_provenance.TURN_CONTEXT_SOURCES`): today project
   instructions; a prompt hook's context joins it with TASK-33620.1.18.1.9.
3. **Lifted.** "Project context in a rewritten tail of any other send" (Still
   refused, 2026-11-26) for the send's own turn. The owner kept this reach on
   2026-12-01 (decision 12, "Keep the wider reach (Recommended)", verbatim: "Those
   messages are captured too (measured two shapes, two messages each). The ADR
   lists every case the rule now lifts."). In AGENTS.md agent chats, with and
   without prompt mix-ins, the next messages are now captured after:
   - Send without capture (after a trace pause, or after a binding refused over its
     reservation, TASK-33621.206);
   - a one-time Capture Off send, or a one-time Capture Off Edit & resend;
   - a Continue of an earlier message (the documented limit of TASK-42586);
   - a captured Edit & resend, then a switch back to the original branch;
   - a later turn deleted;
   - Compact now.
   Each has a test in `Tests/Chat/test_console_trace_action_calls.py`, red on dev
   a1e85a8fc9.
4. **Still refused.** Context rows of another policy; history the rewritten tail
   cannot prove. The message after a Regenerate sent with Capture Off (a one-time
   choice, or the chat's Capture turned off and on again) in an AGENTS.md chat on
   the agent path may stay refused (`completed_tool_turn_revision`; measured
   refused with AGENTS.md alone, captured with AGENTS.md and prompt mix-ins): the
   completed-turn transition is chosen there although the reply before the new
   user is not the one its finished call bore. That is an applicability
   clarification of the transition, left to TASK-33620.1.18.1.9.

### Amendment recorded 2026-11-30 (owner-approved): decisions 9, 10, 11 and 13 (TASK-33621.208, TASK-33621.215, TASK-33621.213, TASK-33621.206)

The owner answered four questions on 2026-11-30, each with the recommended option.

**Decision 9, TASK-33621.208, "Replace inherited rows (Recommended)"**, verbatim:
"The fork's first message may replace the inherited trailing project-context rows
of the source's last turn, as the re-record rule does. Project context is sent
fresh for each turn anyway. The source chat and its calls are untouched."

- **How.** The turn's context rows (`TURN_CONTEXT_SOURCES`) at the end of a request
  are never matched as an unchanged suffix, as the current turn's transformed user
  row is not (TASK-33621.217): they belong to the turn that asked for them. The
  fork's first message is then planned as an ordinary rewritten tail (2026-10-27,
  with decision 5 of 2026-11-30). No inherited row matches the fork's rows by
  value: the fork's messages are copies with revisions of their own, so the
  rewritten tail replaces the whole inherited surface (the planner keeps no
  prefix in all three fork shapes measured, as plain-path forks already did) and
  proves every history row from the fork's saved branch, ending with the new
  user and its own context rows. So the fork's first message is bound by the
  rewritten tail's span: a fork whose history needs more than 256 rows
  (`MAX_SURFACE_REPLACEMENT_SPAN`, the witness's `descriptor_count`) is refused
  (read from the code, not measured).
- **Untouched.** The source chat's calls and events; the fork writes only its own
  segment.

**Decision 10, TASK-33621.215, "Admit saved image rows (Recommended)"**, verbatim:
"Only the request's own image rows built from a saved generated-image message on
the chat's branch are allowed there, checked the way voice media already is. The
trace records the image as part of the new call."

- **The row.** Provider history sends a saved generated image as its text only, so
  the request carries it as a provider artifact (`active_request`) of the new call.
  Such a row is admitted only where it stands for the next message up the saved
  branch: an undeleted assistant message of the conversation with generation
  metadata, whose saved text the row carries exactly, each row for its own message
  in order (`saved_image_messages`, `Chat/console_trace_rewritten_tail.py`). A row
  of a plain reply, of an image on another branch, of a deleted image, a row whose
  text is not the image's current saved text, or a second row for one image is
  refused, as is an image that does not hang off the row kept before it. An image
  whose text was edited keeps its generation record, and the next request carries
  the edited text, which is admitted.
- **Where.** The rewritten tail (2026-10-27) carries the rows in its history, and
  the rows a request keeps may end with them. Binding proves both again from the
  bound values: history rows by the chain, kept image rows by the image messages
  and the kept saved row named at planning, which must still be undeleted
  (review round 1, 2026-12-01). The message after an image is therefore planned as a rewritten
  tail ending with its own context rows (decision 5); the completed-turn
  transition is unchanged. After an action's run the image's row is passed over
  by the run's own proof (2026-11-26) and proved by the chain.
- **Measured** (real controller, only the provider faked): the message after an
  image in AGENTS.md and mix-in chats, agent and plain path; after a Capture Off
  message or an Edit & resend (AGENTS.md agent path; mix-ins plain path); after a
  deleted message (AGENTS.md agent path; the other chats since the
  clarification of 2026-12-03, TASK-33621.222); after an Edit & resend,
  Regenerate or Continue. Each is captured; dev refuses each of them.
  Deleting the image itself after the next message is captured too since
  2026-12-03 (TASK-33621.222).

**Decision 11, TASK-33621.213, "Let it go ahead (Recommended)"**, verbatim: "Relax
point 8 for this one case. A held Retry response, your explicit press resending the
exact accepted request, may proceed over its own unresolved call. The call stays
"delivery unknown" and is never reported as not sent."

- **Which call.** The first call of the request Chatbook still holds, sent again by
  the user's press of **Retry response** on its "waiting for dispatch" card. The
  controller marks only that press (`held` on the route descriptor, never part of
  its identity); it is the plain path's case after a failed dispatch checkpoint,
  where the call was committed as dispatching and then closed `dispatch_unknown`.
  Since 2026-12-03 it is the agent path's case too (TASK-33621.223): ADR-079's
  decision 14 moved a held Retry response's start to provider entry, after the
  trace's dispatch commit, so a press whose start was refused (its press ended,
  or its own checkpoint write failed) leaves its call `dispatch_unknown`. The
  agent's first primary call of the next press carries `held`; its child calls
  never do.
- **What the trace says.** The earlier call keeps `dispatch_unknown`. The new call
  is recorded after a re-dispatch record of the turn (2026-11-29, point 2) and
  records exactly its request.
- **Still refused.** Point 8 is unchanged for every other first call, a new send
  included. In the app only the press resumes a held request (a restart drops
  it); a held request resumed without the press is refused, which a code-level
  negative control pins. Retry
  anyway never reaches a held request: Chatbook holds it only behind a "waiting
  for dispatch" card, and Retry anyway is offered only on a "delivery unknown"
  card, where the request is rebuilt (four journeys measured, 2026-12-01).
- **The next message.** It proves the turn from the press's call. When the
  turn's first row is a transform (prompt mix-ins), the lineage rule
  (2026-11-28, TASK-33621.6) reads the rows the first call appended; that call
  may be a lone first call of unknown delivery (the turn's only earlier call).
  The rule does not check for the press, but only the held Retry response
  reaches it (629 nodes instrumented, review round 2, 2026-12-01).
  Otherwise every earlier call of the turn must still have failed.

**Decision 13, TASK-33621.206, "Clarify the ADR (Recommended)"** (2026-11-30),
verbatim: "ADR-337 says `not_dispatched` means 'the captured path never sent it',
not 'nothing reached a provider'. No code or schema change; the task notes say
why a new record is unnecessary." It covers the reservation that Send without
capture leaves after a refused binding: Chatbook sends that request uncaptured,
and the call stays `reserved` and is settled `not_dispatched` at startup. The
never-sent skips (TASK-42560) and the lineage rule (TASK-33621.6) pass it over
under that meaning; no proof reads it as the turn's answer, and the next messages
are captured (bare, AGENTS.md, mix-ins and both, on the agent and plain paths,
and after startup recovery).

### Engineering clarification recorded 2026-12-03: a one-item replacement over a cold parent, and the message after it (TASK-33621.222, TASK-33621.221)

Within the rules above; no new kind of row, no schema change.

1. **A one-item replacement over a cold parent.** The planner admits an append
   or a one-item replacement (Decision 10; 2026-10-27). The planner sets the
   live surface checkpoint aside when an artifact row of the recorded surface
   carries another policy id (each accepted turn has its own), or when the
   route or head differs; a surface of saved rows only keeps it, and a new
   turn's first call is then planned warm. Over a cold parent the parent is
   built from committed references, as the completed-turn transition and the
   rewritten tail already build theirs: every retained row matches its
   committed reference, and every recorded row's reference must resolve.
   Review of 2026-12-03: when those rows' policies also disagree with the
   call's (PII redaction or another disclosure setting changed), the
   checkpoint is set aside as well; before, the live factory refused
   `trace_policy_mismatch` where a restarted one planned cold and captured.
   Now both plan alike (measured after a deleted message, mix-ins, plain path,
   and after a stopped Continue, bare agent; warm and after a restart), and
   the cold parent proves every kept row again under the call's policy, byte
   for byte. Before, a one-item replacement over such a parent was refused
   `surface_replacement_checkpoint_unavailable`; that refusal is gone. The one
   incoming row is the new user (or its transform); it removes the recorded
   rows after the matched prefix, at most 256 stored sequences, and, like an
   append, carries no history row to prove. It now plans:
   - the message after a deleted message: the deleted user's row is replaced
     (TASK-33621.222);
   - the message after a deleted generated image, after the next message:
     that message's row is replaced (TASK-33621.222);
   - the message after a Continue stopped before any reply: the Continue's
     instruction row is replaced (TASK-33621.221). With AGENTS.md on the
     agent path the request also carries the turn's project rows, and the
     re-record (2026-11-30) still plans it, as before.

   The stopped Continue's call keeps `dispatch_unknown` and bears no response;
   nothing reports it answered, failed or never sent.
2. **The message after it.** That call wrote its own user row as its one
   replacement row, not as an appended row.
   - The completed-turn transition (2026-09-08) restores the row's saved source
     when it is a transform: "the removed source artifact must belong to that
     origin call". Its lineage check took only appended rows of the origin; it
     now also takes the origin's own transformed row written as the origin's
     replacement row (same writer: the origin call, sequence 0, its route, the
     run's turn and policy).
   - The send after an action's run (2026-11-26, point 5) is recognised by a
     replacement that started at a user row, a transformed (`active_request`
     or `prompt_mixins`) row included, and takes a send's run only on the
     agent path (`agent_first`; a plain-path `fresh` run only for a
     re-record). On the agent path a send's one-item replacement of a
     deleted message's user row, or of a Continue's instruction (an
     `active_request` artifact), therefore reads as an action's run, and the
     next send is proven there: by the rewritten tail with prompt mix-ins
     (after a stopped Continue its oldest row, the run's user, hangs off the
     stopped Continue's empty reply, which owner decision 15 below admits),
     or as an append in a bare chat. With AGENTS.md on the agent path the
     first message is itself a rewritten tail (or a re-record), not a
     one-item replacement. On the plain path the next send is proven by the
     completed-turn transition (prompt mix-ins) or is an append (measured in
     16 shapes, review round 4). A first build
     named the instruction by its stored text so that this send went to the
     completed-turn transition instead; with decision 15 that clause decided
     no measured journey, and review round 3 removed it.
3. **Measured** (real controller, agent bridge, gateway, store and trace
   factory; only the hosted provider faked; two messages each). After a deleted
   message: bare, AGENTS.md, mix-ins and both chats, agent and plain path, with
   and without a generated image before it, and with the image itself deleted
   (24 shapes, 15 refused on dev 6b4da075a2). After a stopped Continue: the
   eight shapes (seven refused on that dev). Each is captured. The same
   corrections capture, in mix-in chats, the message after the next one
   following a failed Continue (a provider outage; four shapes, refused on that
   dev with `unsupported_surface_change` on the agent path and
   `completed_tool_turn_lineage` on the plain path).
4. **Still refused.** A one-item replacement whose recorded rows cannot be
   resolved (the parent builder refuses), and every anchor the proofs above do
   not name. Two anchor limits measured here (the 12 shapes of TASK-33621.240,
   and a Capture Off message right after a Stop) are lifted, mostly, by the
   owner-approved amendment below. Measured after it (review of 2026-12-03):
   - Compact now after a stopped Continue, then a message, on the agent path
     (bare, AGENTS.md, mix-ins, both): `unsupported_surface_change`, the same
     on dev, and so is every later captured message; Send without capture
     sends one but does not clear it, and a Continue or Regenerate of the
     last reply is refused (`trace_fresh_turn_requires_owned_recovery`).
     Captured on the plain path. Lifted on 2026-12-06 by owner decision 17
     (amendment below; TASK-33621.242).
   - After the message that followed a deleted message, deleting that
     message's reply, then a message, on the agent path with AGENTS.md or
     prompt mix-ins (AGENTS.md, mix-ins, both; the bare agent chat and the
     plain path are captured): `unsupported_surface_change`. At dev
     6b4da075a2 the AGENTS.md agent chats stop the same way; the mix-ins
     agent chat stops one step earlier (the message after the deleted
     message is itself refused `surface_replacement_checkpoint_unavailable`).
     That send reads as after an action's run (it replaced a user row), whose
     proof carries the run's verified reply. Send without capture sends it but
     does not clear it; a Regenerate of the last reply does. Lifted on
     2026-12-06 by owner decision 18 (amendment below; TASK-33621.243).
   - A Regenerate of the stopped Continue's reply: refused
     `trace_fresh_turn_requires_owned_recovery`, the same on dev. Its turn
     holds the stopped call, still of unknown delivery, and an unresolved
     earlier call of its turn refuses an action's call (2026-11-26, point 2);
     only a send's first call may re-record such a turn (2026-11-30, point
     1). Retry and Resend do not apply to it ("Only failed messages can be
     retried.", "Only the last broken turn can be resent."). The next
     message is captured.
   - Captured after decision 15 (refused at the TASK-33621.221 commit): a
     message after a stopped Continue, edited in place, then the next ones.

### Engineering clarification recorded 2026-12-03: the source-only completed-turn witness (TASK-33621.241)

The completed-turn transition may restore a transformed user's saved source
without an assistant row only after a run that ended ERROR, STOPPED or
INTERRUPTED (2026-09-08). The runtime built that witness after a COMPLETE run
too (the user deleted its reply), and its validation could only refuse
(`completed_tool_turn_unavailable`), while "validation errors are not caught to
retry with another proof". It is no longer built for a COMPLETE run, so the
rewritten tail proves that request: the turn's saved user, then the new one,
parent-linked. Measured: the message after a deleted last reply, in mix-in
chats (prompt mix-ins, with and without AGENTS.md; agent and plain path),
refused on dev 6b4da075a2, now captured (two messages each); the call that bore
the deleted reply keeps its row.

### Amendment recorded 2026-12-03 (owner-approved, decision 15): any rewritten tail may hang off a reply the request skips (TASK-33621.240)

The owner decided on 2026-12-03, "Admit the skipped reply (Recommended)",
verbatim: "Amend ADR-337 as proposed and build it under TASK-33621.240 with a
full covering run. The skipped reply stays in the trace history as it was;
nothing is reported as answered. The stopped-send shape stays partly refused
(4/8)." The proposal: a rewritten tail's oldest kept row may hang off a reply
the request skips (failed, or empty after a Stop or crash) when that reply's
parent is the last kept row, as an action's own call already may since
2026-11-27; the skip is rechecked at dispatch binding.

1. **Rule.** The oldest row of any rewritten tail (2026-10-27, and the send
   after an action's run, 2026-11-26 point 5) may hang off a reply the
   request skips: a failed reply, or one that holds nothing (2026-11-30,
   point 4), with no image, attachment, continuation or thinking, whose
   parent is the last kept row. Before, only an action's own call (point 4
   and the 2026-11-27 clarification) and the send after a run that bore no
   response could. Point 8's other skip, the run's own failed reply after a
   transformed user (`skipped_reply_id`), is unchanged: only when the run
   bore no response.
2. **Binding.** The dispatch-binding transaction proves the skip again: the
   reply must still be one the request skips, undeleted, and the oldest row
   must still hang off it. Anything else refuses (`rewritten_tail_unavailable`)
   before the provider is contacted, and the reservation stays for the trace
   card (`test_a_skipped_reply_that_changes_before_binding_is_refused`: the
   stopped reply gains text between planning and binding).
3. **What the trace says.** The skipped reply's call keeps its row: state,
   response start, settlement, outcome and response links. Nothing is
   reported answered, failed or never sent; the new call records exactly its
   request.
4. **Measured** (real controller, only the hosted provider faked). A Continue
   stopped before any reply, then one message sent with Capture Off, then
   captured messages: 8 of 8 shapes captured (none before). TASK-33621.240's
   journeys (in a mix-in chat, a failed reply the request skips, the next
   turn, an Edit & resend, Regenerate or Continue of it, then a message):
   18 of 18 (6 before). A send stopped before any reply, then one Capture Off
   message, then a captured message: 4 of 8 (3 before; AGENTS.md on the
   agent path is new).
5. **Still refused.** That stopped send in mix-in chats (prompt mix-ins, with
   or without AGENTS.md; agent and plain path): the next request restores
   the stopped turn's saved user, and the Capture Off message hangs off the
   stopped reply inside the history, not at its oldest row. A skip inside
   the history is not admitted (`unsupported_surface_change`,
   `count_or_span`), and the re-record refuses another turn's message there
   (2026-11-30, point 5). **Send without capture** sends it, but the next
   captured message stops again, and a Continue or Regenerate of the last
   reply is refused and undone. Measured to clear it (mix-ins, agent and
   plain path): deleting the empty reply the Stop left, deleting the Capture
   Off message, or an Edit & resend of the stopped message.

### Amendment recorded 2026-11-30: a run hook's context is its own turn component (TASK-33620.1.18.1.9, TASK-33620.1.18.1.10)

Status: approved by the owner on 2026-11-30 ("Approve as written (Recommended)"),
after two reviews checked the text against the code. The same day the owner
decided to support forks and `/rewind` (point 7), and to leave the Capture Off
Regenerate limit (point 8) to TASK-33620.1.18.1.14.
Point 1's wording was clarified after the approval (the compactable-history
category and the Compact now limit); no rule changed.
Reconciled on 2026-12-03 (the owner approved this note the same day, "Approve
the note (Recommended)"), when TASK-33620.1.18.1.9 was rebased onto dev
6d60c2b7b1. Three owner-approved amendments of the same day now govern parts of
points 7 and 8, and the code follows them:
- The TASK-33621.220 amendment (decision 5; its reach kept by decision 12):
  an ordinary rewritten tail may end with the turn's own context rows of
  either kind. This lifts point 7's "never with project context or a mix of
  both" and its first remaining refusal. An agent-path `/rewind`, or a send
  after deleting the last turn, is captured when its request carries context
  rows (hook context or AGENTS.md). With none, it stays refused: a one-row
  replacement with no live checkpoint. The hook-only rule and the agent-path
  gate were removed from the rewritten-tail proof in the rebase.
- Decision 9 (TASK-33621.208): the first message in an agent-path fork of an
  AGENTS.md chat is captured, with or without a hook (point 7's second
  refusal).
- The re-record amendment (TASK-33621.207, TASK-33621.216, TASK-42658): after
  a Stop before any response, the next message records that turn again. With a
  hook's context it does too, on both paths (measured), so point 8's
  stopped-reply limit no longer holds.

The Capture Off Regenerate limit stays (TASK-33620.1.18.1.14), as the
TASK-33621.220 amendment's point 4 also says.

This is the full support the owner's 2026-11-26 ruling on TASK-33620.1.18.1.6
asked for next ("Notice now, full support next"; option C there). Until it,
a `UserPromptSubmit` run hook's context was withheld while Capture was On,
with a notice in its hook row, because the ledger could not own a turn whose
request carried it; the 2026-11-29 amendment's "Prompt hook context" reading
did the same for replayed turns and named this task as its replacement. The
notice and the withholding are gone: the context is sent in both capture
modes, by a new send and by every replay that runs the hook.

1. **Its own component kind.** The hook's context row is marked with the
   ephemeral origin `run_hook_context` (stripped, like every ephemeral origin,
   before a provider sees the row) and is a `hook_context` provider artifact
   (`TraceProvenanceSource.HOOK_CONTEXT`), stored once under the call's
   frozen policy like any other artifact. It is admitted in the active
   request and in the compactable-history provenance category, never in the
   system, memory or mandatory categories. (Compact now stops at the first turn
   that carries a hook row: TASK-33620.1.18.1.11.)
2. **On the wire it is still a plain user row.** The marker is for the trace
   only. The row is not runtime guidance: the provider projection does not
   treat it as a control, so a reviewed Qwen template does not wrap it in
   `<tool_response>` and Gemma 4 does not fold it into a tool result, with
   Capture On or Off, on the agent and the plain path (before this, the marker
   made it a control, and a captured send failed with "runtime guidance
   requires its result/control source"). It does not start a reasoning
   exchange (`starts_reasoning_exchange`), as project context does not, so
   its user row starts the active request; nothing sits between the two, so
   thinking replay is unchanged.
3. **Turn context.** Project context (clarification 2026-09-07) and hook
   context are now one family, *turn context*: provider-only rows that ride a
   user turn after its saved row, each with its own marker and source
   (`TURN_CONTEXT_SOURCE_BY_ORIGIN`). Every rule that named project context
   names the family:
   - turn ownership steps back over trailing turn-context rows to the saved
     user only while each row's marker and its artifact source agree (a hook
     marker on a project artifact, or the reverse, is refused,
     `trace_turn_unavailable`);
   - a response prefill may follow the turn context (either kind; before
     this, a prefill had to follow the saved user directly): ownership steps
     past the prefill and then over the turn context under the same rule, so
     a first send of [user, hook context, prefill] belongs to the saved user;
   - the completed-turn transition and the rewritten tail count turn-context
     rows after the current user (`project_context_count` counts both kinds),
     and binding checks that each row's marker names its descriptor's source;
   - a prior run's removed suffix may hold turn-context rows of either kind,
     and `has_completed_project_context` and the call's message tail look past
     both.
   Any other vanished provider-only row is still refused
   (`completed_tool_turn_range`).
4. **Replay rule.** A turn's hook context is that turn's own row. A later send
   does not replay it, with Capture On or Off: its saved row is a hook-origin
   System row, which provider history excludes. The trace accounts for it as a
   vanished per-turn component, as for project context: the earlier call keeps
   its `hook_context` component, and the next send's call replaces it with the
   saved reply, the new user and that send's own hook context.
5. **Message actions.** Retry, Resend and Continue run the hook again and append
   the same marked row (`HookContextRow`), so a captured Retry, Resend or
   Continue of the latest reply records it as its turn's `hook_context`, and
   the chat's last hook row shows the context sent (the 2026-11-29 reading's
   row rules, with the context in place of the notice). Regenerate, Edit &
   resend, Retry anyway and Retry response do not run the hook (unchanged).
6. **Closed turns look past hook rows too.** The 2026-11-29 reading "A run
   hook's rows in the branch" lets the re-recorded turn's proof pass over a run
   hook's SYSTEM rows (`history_parents`). With the context in the surface, the
   message after a failed turn must drop that turn's `hook_context`, so the
   closed-turn proofs (`_closed_turn_assistant`, `operational_replacement_attempt`)
   now find the current user's parent the same way; before, they wanted it
   directly below the failed reply and refused the message (TASK-33621.212's
   shape). They pass over a run hook's System rows (hook origin: its
   context, also in the "Hook context sent with the retry of …" form, the old
   withholding notice, and "Send blocked by hook: …") and no other row.
7. **Forks, `/rewind` and other rewritten tails (owner decision 2026-11-30:
   support them).** The 2026-11-26 amendment left "project context in a
   rewritten tail of any other send" refused. A rewritten tail of any other
   send (a `fresh` or `agent_first` call that is neither an action's call nor
   the send after an action's run, which keep their 2026-11-26 rules) may now
   end with hook-context rows, counted in `project_context_count` under the
   call's frozen policy, but never with project context or a mix of both. The
   app puts one row there, the send's own context; the trace records the
   hook-context rows the request carries, as on a first send. Binding rechecks
   that each row's marker names its descriptor's source (point 3). Such sends
   include the first message in a fork, the message after a `/rewind` or
   after the last turn was deleted, and the message after a send, a Capture
   Off Edit & resend or a Continue of an earlier message that went out with
   capture off. The replaced tail, including the cut or
   earlier turn's `hook_context`, is removed like any other replaced rows. No
   earlier context is carried: saved hook rows are System rows that provider
   history leaves out, and the witness proves every history row against the
   saved branch, as for any rewritten tail. Two refusals stay as they are on
   dev:
   - On the agent path (`agent_first`), a rewritten tail whose only new rows
     are the current user and hook-context rows, with no history row, is not
     admitted. That is an agent-path `/rewind`, or a send after deleting the
     last turn. The same send without the context is a one-row replacement
     with no live checkpoint there, and is refused in every shape, so the
     context does not widen it.
   - The first message in an agent-path fork of an AGENTS.md chat stays
     refused, with or without a hook (TASK-33621.208).
8. **Limits.** On both paths, after a reply stopped before any text
   (TASK-33621.216) and after a Capture Off Regenerate of the latest reply
   (`completed_tool_turn_revision`, TASK-33620.1.18.1.14), the next captured
   message is refused in a chat whose hook prints context. Project context
   has both limits on the agent path only. In the Regenerate case the
   completed-turn transition is selected, and its proof wants the reply the
   call bore; another proof is not tried after it fails. After a Continue of
   an earlier message, hook context no longer has TASK-42586's limit: point 7
   admits the next message.

There is no schema change. An older build does not know `hook_context`. In
a chat whose surface ends with one, its next captured send is refused there
before anything is sent ("Trace capture could not start"): the reservation
fails reading that component (`'hook_context' is not a valid
TraceProvenanceSource`), on the agent and the plain path, and the send is
never admitted under another rule. Its viewer still rebuilds the call, the
hook row included. (Measured 2026-11-30 on dev cad3453e54 with a chat this
build wrote; a silent-hook control is sent and captured there.) Historical
calls and their reconstruction are unchanged. The dispatch checkpoint needs no
rule of its own: TASK-33621.70's request comparison already counts a sent hook
context as something Retry cannot rebuild.

## Current-owner integration amendment (2026-10-13)

Canonical message/revision identity and predecessor ancestry remain reachable independently of archived payload. The existing admitted checkpoint roots and graph-epoch invalidation remain authoritative before reservation; metadata roots cannot retain deleted payload through another call sharing a policy. Retry capture compares canonical JSON bytes (including boolean/integer/float identity), and frozen arrays thaw only when forming PersistRequest fields.


## Live native continuation advance amendment (TASK-35582, 2026-10-27)

Actual native CaptureOn tool loops exposed a missing admission shape after the
custom-hosted endpoint projection was repaired: a completed new native batch
appends message rows while extending one live continuation surface value. The
existing one-value replacement and completed-saved-turn witness cannot authorize
that live mixed-domain operation. This amendment is adopted before implementation.
Detailed design and controller boundary: [focused design](../../Docs/superpowers/qa/2026-10-18-multi-model-code-review/ac24/native-trace-delta-design/design.md),
[controller adoption](../../Docs/superpowers/qa/2026-10-18-multi-model-code-review/ac24/native-trace-delta-design/controller-adoption.md).

- Add one separately typed, host-issued live-native witness to existing capture
  admission/capability machinery. It is restricted to the exact tool-loop run,
  originating source/turn, segment, previous eligible call and predecessor head.
  Completed-turn authorization and ordinary append/replacement/retry rules retain
  their existing meaning; witness construction alone grants no authority.
- Revalidate the current assistant generation, active path, acknowledged message/
  checkpoint version, raw selected-provider identity and canonical protocol/model/
  full-base binding under existing custody/CAS. Reuse host projection/signing
  provenance where raw and durable checkpoints differ. Broad ignored-field or
  redacted-byte equality cannot establish raw custody.
- Admit exactly one changed current continuation: old rounds are byte/structure
  exact, one new finished native batch has exact IDs/names/raw arguments/results,
  no pending/executing calls remain, and its attachment is the newest exact batch.
  The prior message domain is an unchanged prefix; the appended suffix and any
  steering retain host provenance/order. Other continuation groups retain exact
  value/order/descriptor. Bind suffix/span to existing limits and frozen policy.
- Replace only that continuation node (span1) and append the message suffix using
  existing surface_replace/surface_append events in the same transaction as header
  and call dispatch binding. Preserve per-domain ordinals and old call heads.
  Recheck predecessor and owner/version at final binding; rollback/ambiguous
  commit uses existing owned reconciliation, with no automatic redispatch.
- Preserve linear trace-owned storage: after the first full base, a distinct
  versioned trace-only continuation-advance projection stores bounded top-level
  metadata, prior round count and the single new sanitized round. Its predecessor
  comes from the exact existing one-node replacement edge, never a caller-supplied
  JSON reference. Do not store full growing checkpoints or growing prior-ID arrays.
  Provider kwargs and current assistant V3 remain their full original formats.
- Sanitize the full candidate under frozen policy and verify the old projected
  prefix before compacting it. A projection change, missing/corrupt/cyclic/wrong-
  lineage/policy edge, count/depth/byte overflow or failed custody is an explicit
  refusal/unavailable outcome. Encoded deltas never become execution/Resume state.
- Use a shared node-aware resolver in durable comparisons and native readers.
  Legacy full values stay readable without reinterpretation. Fork/archive/copy
  and GC must preserve actual graph dependencies, and final-owner deletion must
  reclaim them. Verify raw artifact/metadata growth; reconstruction CPU and other
  checkpoint owners are separate costs. No new mutable owner/table is planned.
- Cold live advance requires existing explicit host custody evidence or refuses
  before provider entry. Matching old bytes or a historical trace reference cannot
  recreate execution authority. This does not add durable review-job recovery.

Rejected alternatives: moving checkpoints into headers would lose their surface
lineage; raising replacement counts admits unauthenticated history changes; using
completed-turn proof mislabels a live chain; full-checkpoint snapshots duplicate
old rounds; mutable-latest references lose old calls; dropping capture/private
groups changes fidelity; a general patch engine or new registry is unnecessary.

Existing ADR063/179 owns provider/current-checkpoint custody and is unchanged.
TASK-35582/ADR281 links this amendment. No SQL migration is asserted until artifact
codec/enum/archive constraints are audited; any required DDL uses normal versioned
migration and a revised plan before source work. Required evidence includes actual
normal Console2/3-round/multicall CaptureOn, strict owner/prefix/policy negatives,
atomicity/races/privacy, legacy/corrupt graph reads, retention/forks and linear
artifact-plus-metadata growth. No live provider allowance follows from this ADR.


Runtime custody prerequisite (Ruling61, before this runtime edit): the existing
continuation persistence callback receives only projected checkpoints/events and
returns None. Exact raw-to-projected provenance is currently discarded. Add one
optional capture-only host acknowledgment after that callback succeeds; carry
exact invocation raw/projected relation to bounded current adapter custody, then
existing store projection/sealing and final owner/version/CAS validation. Keep
ordinary/CaptureOff behavior, durable persistence barriers and transition semantics.
Raw values never enter generic event serialization, provider kwargs, DB bodies,
logs, diagnostics or a history registry. Failed/missing/stale acknowledgment grants
no capture witness or execution power. Cover private-body projection, managed
sealing, persistence callback failure and no duplicated side effects explicitly.
No SQL/checkpoint-format or review-job owner change is introduced.


### Canonical completed-history replay amendment (Ruling64, before code)

Adopt QA/ac24/review-wake-repair-design/completed-replay-correction.md and
completed-replay-controller-assessment.md. Preserve the corrected existing
transcript SYSTEM/payload USER policy; carrier-only work is removed. The real
accepted-wake failure is retained complete checkpoint forwarding without its
canonical native owner rows, alongside the independently proved capacity/tool loss.

After existing host owner/target admission, derive canonical recorded assistant/
tool history at final preparation from the exact complete persisted checkpoint.
Reuse the existing translator; keep one collapsed semantic owner plus attachment
as the atomic budget/eviction unit. Preserve exact IDs/args/results and one final
content, private reasoning sidecar, all retained complete groups alongside current
active groups, child isolation and explicit active Resume gates. No re-execution,
fuzzy owner match, missing group tolerance or engine relaxation. Count the same
projection before fit and avoid duplicate completed-expanded body charge.

A narrowly deterministic one-to-many trace derivation may reuse existing completed
owner/revision, private attachment and terminal lineage/range machinery. Recompute
all output rows under frozen policy; derived rows are not fabricated saved ordinary
revisions. Preserve count/span/source/actor/turn/CAS and final shadow gates. No
arbitrary tool span acceptance, active-custody resurrection, growing per-call
history arrays, codec/GC change, registry or new schema. Any needed durable shape
requires concrete assessment before adding it. Existing provider/checkpointV3 and
legacy readers remain. Actual handler-backed [2,1] plus CaptureOff/On, replay/live
coexistence, counting/eviction and strict negatives are required before closure.


Completed replay compound-transition clarification (Ruling67): the actual later
MANUAL CaptureOn request changes both the old native tool span and its same-owner
active checkpoint attachment. Permit only this exact compound replacement under
the existing saved-response/terminal witness, canonical replay derivation and
frozen-policy recorded-round/target proof. Preserve the whole unchanged prefix,
other attachments, source/run/turn/policy lineage,256 span/count and CAS/final
shadow checks. Changed/foreign checkpoints, altered recorded rounds and pending/
executing ownership cannot pass. Use the existing graph transaction and retention;
no generic mixed span, codec/GC/schema or active custody extension. The required
negative controls and independent review must establish this boundary.


Completed-history plus live-group append clarification (Ruling68): when old message
and continuation domains each remain exact prefixes, append only the new native
message rows/current checkpoint through existing surface_append and domain
ordinals. The flat request concatenation may otherwise misclassify the unchanged
historical checkpoint as a mixed replacement. Retain every historical node,
exact descriptor/value/policy and the separate current host live-custody proof.
Preserve final reconstruction/count/CAS, quotas/atomic rollback and all target/
permission gates; reject changed history, insertion/reordering or foreign/changed
attachments. No new durable shape, generic replacement, codec/GC/schema change or
historical-to-live authority transfer.


Recorded-value/privacy clarification (Ruling69): exact replay follows the admitted
persisted checkpoint after existing tool-record projection. In particular the
unchanged CodeReviewToolProvider intentionally persists schema_version/tool_name
and body-free results rather than original ephemeral review args/source/report
bodies. Do not restore those raw values or equate saved replay to old volatile
wire bytes. Compare exact canonical saved strings/IDs/results; apply existing
frozen credential/PII projection only when comparing disclosure trace artifacts.
Raw provider/recompute/live-custody checks remain separate and strict. Masked
byte equality cannot create custody; no ignored fields, disclosure or policy
change. The final oracle and focused mask regression must state this distinction.


Implementation evidence through c3f99ec: the corrected accepted-wake/completed
replay contract passes scoped independent review after transient-credential and
incoming-owner fixes. Canonical persisted replay, eligible MANUAL Safe/Full,
strict negatives and final binding are covered in
Docs/superpowers/qa/2026-10-18-multi-model-code-review/ac24/review-wake-repair-fix/.
One nonblocking precedence-fixture coverage gap and retained pending-refusal
shutdown limitation remain explicit. No automatic capture-policy, durable format,
codec/GC, execution authority or recovery expansion follows. Live qualification
remains incomplete.
### Clarification recorded 2026-10-18: thinking-serialized tool-call surface identity

[TASK-33164](../tasks/task-33164%20-%20Preserve-captured-archive-recovery-follow-up-ownership.md) reproduced a completed native tool run whose compatible thinking serialization correctly produced MESSAGE_REWRITE provenance, with a THINKING artifact over its original TOOL_CALL artifact and matching THINKING_ATTACHMENT. Surface storage classified the whole rewritten tool-call row as thinking, so the existing completed-tool range validator refused the next captured user turn. The typed rewrite and the strict validator are both required; the surface classification must retain the causal tool-call identity.

For new surface references, only an exact DerivedTraceProvenance MESSAGE_REWRITE with an outer THINKING artifact and direct ProviderArtifactTraceProvenance TOOL_CALL first input retains the tool_call component kind. Existing typed attachment validation remains mandatory. The complete serialized artifact bytes, causal inputs, capture policy, credential/PII projection and thinking/privacy semantics do not change. Ordinary assistant-thinking rewrites, standalone thinking artifacts, unknown transforms and other inputs retain their existing classification. Reference creation, lookup, durable comparison and node matching use the same classification.

Completed-tool source, response-link, exact-value, bounded-range, run/owner/turn, route and policy checks remain unchanged. This does not add thinking to the generic permitted replacement kinds. Existing stored thinking nodes lack per-node causal descriptor proof; their bytes or labels alone cannot authorize retrospective promotion. They remain immutable and subject to the existing refusals. No schema migration or historical trace rewrite is introduced.

This corrects the existing provenance handoff under [ADR090](090-console-thinking-block-ownership-and-replay.md), rather than creating a new authority or provider contract. [Implementation plan](../../Docs/superpowers/plans/2026-09-27-agent-archive-recovery-capture-on.md) records the bounded correction and qualification limits.

### Amendment recorded 2026-10-18: version2 local-thinking response formats

The owner approved a prospective versioned response-profile repair after native Qwen reasoning_content responses failed exact version1 tagged-thinking projection. New displayable local profiles use version2 and source_formats instead of scalar source_format, with the other existing profile fields unchanged. The closed adapter keys are llama_cpp, local_llamacpp, vllm and local_vllm, with a nonblank model. Canonical formats are start_anchored_think followed by reasoning_content, except a model name containing kimi case-insensitively permits only start_anchored_think because the existing structured parser excludes it. Producer and canonical projector share one closed rule; the profile must match its complete ordered result exactly. This declares supported parser formats, not template/native-tool/replay authority.

The exact terminal block retains its concrete source_format and provider/model/protocol/status/text. Version2 validates the exact shape and integer versions, unchanged terminal-round/type/single-block evidence and process-keyed raw equality proof. Credential/PII projection and completed-tool revision/range/lineage/policy checks are unchanged. A scalar version1 profile remains strict; hosted proprietary profiles and legacy visible-only responses retain their meanings. Old headers, links, artifacts, revisions and reconstructions remain immutable; no relinking, migration or retrospective source inference is permitted. Fresh captures establish the new contract.

The contract uses the existing immutable request-header defaults JSON; no schema/storage expansion or new retained raw bodies. Rejected alternatives are widening v1, rewriting old artifact links, relabeling actual parser provenance, weakening equality/completed-tool checks, or disabling capture/thinking. Design: Docs/superpowers/specs/2026-10-18-versioned-thinking-response-profile-design.md; recovery task TASK-33164 and its existing correction plan link this amendment.

### Amendment recorded 2026-10-27: rewritten surface tail after Compact now or Edit & resend

TASK-33621.29 and TASK-33621.7 (Console UX review, 2026-09-29) reproduced two
ordinary actions that blocked capture for the rest of a chat. Compact now commits a
conversation memory. The next request drops the compacted turns from
`messages_payload` and carries the memory as a system message outside the history
rows. Edit &
resend dispatches its own call with Capture Off, because it has no turn
preparation, so the edited sibling branch never reaches the surface. In both cases
the next captured FRESH or AGENT_FIRST send carried a replacement of the recorded
surface's tail plus the new turn. The planner admits only an append or a one-item
replacement, so it refused the send with `count_or_span`, and every later send
stopped at "Trace capture blocked". Measured live on dev `f9baac8706`: after Compact
now, prefix 0, 13 recorded entries changed, 3 incoming; after Edit & resend, prefix
2, 1 recorded entry changed, 3 incoming.

Permit one more typed replacement-plus-append, the rewritten tail, for FRESH and
AGENT_FIRST sends only, when no completed tool-turn transition applies. That
transition's applicability requires matching descriptors and the permitted start
sequence relative to its origin call, not merely an equal descriptor count. A
selected completed transition still undergoes every durable ownership and range
check; validation errors are not caught to retry with another proof. The replaced
range is the recorded surface's whole tail after the matched prefix (no retained
suffix), messages only, within the 256-node range limit. The limit is measured in
stored sequences, the way the replacement is persisted and read back: sequences an
earlier replacement left dead inside the range count, so the planner bounds the
range's span, not its live row count. Every replacement row
except the current user must be an exact saved revision; a saved response may carry
its typed thinking replay. The current user may carry its admitted current-turn
transform. Each row's live message must be an undeleted message of the attached
conversation and the direct parent of the next row's message, and the last row must
be the call's own turn. The oldest row's parent must be one proven anchor:

- the message of the last retained saved row (an edited or switched branch);
- the boundary of an active conversation memory (compaction). The memory reaches the
  provider as a system message outside the history rows, so the active memory's
  boundary is the durable proof of the dropped rows. Retained saved rows may precede
  the gap, the shape a manual range memory sends; no link from them to the memory's
  range is proven yet, and the anchor is any active memory of the conversation rather
  than the one in effect on the branch (tightening both is TASK-37601); or
- no parent, when no saved row is retained (a branch from the conversation root).

Recheck the chain, the anchor and the memory's active state in the dispatch-binding
transaction; any change fails capture closed. Removed rows contribute no disclosure
policy or structural metadata to the composed request.

This is not a general history-replacement permission. Retained suffixes, tool or
project artifacts in the replacement, provider continuations, unsaved or foreign
rows, gaps, deleted rows, inactive memories and unmatched anchors stay refused.
Historical calls and heads stay immutable. No schema, retention change or durable
registry is added; the proof is a bounded transient witness, like the completed
tool-turn witness. Edit & resend and Regenerate themselves remain uncaptured: the
edited branch enters the trace at the next captured send, not at the edit.
(Superseded on 2026-11-26 by TASK-42560, owner-approved: Edit & resend,
Regenerate and Continue are traced themselves. See "Amendment recorded
2026-11-26 (owner-approved): Edit & resend, Regenerate and Continue are
traced". The rewritten tail itself, for Compact now and for a Capture Off
edit followed by a captured send, is unchanged.)

Known limit (review, 2026-10-29). A rewritten tail wider than 256 stored sequences
stays refused, so Compact now in a chat of more than about 128 recorded exchanges, or
Edit & resend on an early message of one, still blocks every later captured send.
Admitting it would reach the over-span fallback, which records an
`unsupported_replacement_span` omission in place of the first new row and keeps
every replaced row in the surface, so the trace would stop matching the request.
Recording a wider replacement changes the durable format (`SurfaceReplacement`
rejects a wider span when it is read back), so it needs its own owner decision
(TASK-38298). Superseded on 2026-11-12: the owner accepted the chained replacement
recorded in the next amendment, which lifts this limit up to 256 links.

The owner ruled on 2026-10-27 that TASK-33621.7 fixes the edited-branch trace
defect only, with no remembered per-chat capture bypass. This amendment records
the mechanism that fix and TASK-33621.29 share. It is recorded with the
implementing change and is subject to the owner's review of that change.

### Amendment 2026-11-06, accepted 2026-11-12: a rewritten tail wider than 256 stored sequences

Status: **Accepted.** Owner decision 2026-11-12 (TASK-38298 AC#1): "Approve the
chain". The owner was asked: "record a rewritten history wider than 256 stored
rows as a chain of ordinary replacement rows, each at most 256; content-free
placeholders collapsed by a final link; cap 256 links (about 32,000 exchanges); no
schema change, today's reader already reconstructs it exactly, old traces
unaffected". TASK-38298 implements the decision below. It supersedes the known
limit of the 2026-10-27 amendment.

**Measured on dev `8ae979d81b`** (scratch probes, deleted; their source and output
are kept with the TASK-38298 evidence):

- Through the real controller, store, gateway preparation, compaction service and
  trace runtime (agent path; only the provider adapter is a recorder): 130
  exchanges (259 recorded rows), then Compact now ("Conversation memory updated"),
  then a send. The send stops at the card: run BLOCKED, no reservation, no provider
  call, `count_or_span` with prefix 0, 259 recorded entries changed, 3 incoming,
  span 259. Edit & resend on the chat's first message, then a send, gives the same
  refusal and the same numbers.
- One replacement row wider than 256 sequences, written directly: every read of
  that trace segment fails, because `SurfaceReplacement` rejects the row when the
  segment's replacements are read. That includes the calls recorded before the
  wide row and the planning of every later send in the chat. So a wider bound,
  read by this or any earlier version, loses the conversation's whole trace and
  blocks its captured sends, not just one call.
- A chain of ordinary replacement rows, each spanning at most 256 sequences,
  written with today's repository and read with today's reader (the fold is
  unchanged since `c78f641adf`): the 259-row compaction and the 131-live-rows-over-
  261-sequences shape both reconstruct to exactly the new request. The head
  recorded before the chain still reconstructs its 259 rows. The next send plans
  as a plain append. Trace GC keeps every link and sweeps nothing. A 1,999-row
  history needs 8 links plus the final link (11 nodes, 9 replacement rows and 11
  events), and its cold projection reads in 0.02 s.

**Decision: record it as a chained replacement.** This applies only where the
rewritten tail is already admitted: FRESH or AGENT_FIRST, the whole tail after the
matched prefix, messages only, and the same proofs and dispatch-binding recheck.
The one difference is that the replaced range's stored span exceeds 256.

1. The planner groups the replaced live rows, in stored-sequence order, so that each
   group spans at most 256 stored sequences. Dead sequences inside a group count;
   a run of dead sequences between groups is not replaced again. The existing
   check that no unchanged live row lies inside the replaced range still applies
   to the whole range.
2. Each group becomes one ordinary replacement row, a link: one predecessor head,
   one contiguous range and one replacement node. That node is a content-free
   placeholder (`reference_kind` omission, component `surface_replacement`, a new
   reason code `replacement_chain_link`). It carries no conversation content, and
   no gap event is written for it.
3. A final link replaces the contiguous placeholder sequences with the first new
   row. The remaining new rows append as they do today. The links, placeholders,
   appends, header and dispatch binding commit in the one dispatch-binding
   transaction. Every link's range is revalidated there, and the witness is
   rechecked as today.
4. The final link spans the placeholders, so at most 256 groups are allowed: about
   65,536 stored sequences, roughly 32,000 exchanges. A wider rewrite is refused
   as today.

In this amendment a link is one group's replacement row. The final link is
counted separately, so a chain of N links writes N + 1 replacement rows.

Truthfulness: the call's reconstructed request is exactly what the provider
received. No call's head lies between links, so no call's surface contains a
placeholder. Historical heads are unchanged, and no omission is recorded in place
of real content. Compatibility: no schema change. Every reader since the ledger
landed folds replacement rows in replacement-node sequence order and accepts
links of at most 256 sequences, so older versions read these chats normally.

What this changes in the ADR: decision 10 and the 2026-10-27 amendment allow one
bounded replacement per surface change. A chain keeps that shape for each row,
but one send writes up to 257 replacement rows plus their placeholder nodes, about
one per 256 replaced sequences. The count is proportional to that send's replaced
span, not to every call, so decision 17's per-call growth bound is untouched. The
implementation must still re-measure the reservation p95 with a chain.

**Alternatives and their measured costs.**

- *Raise the bound for this shape behind a format guard.* Per the second
  measurement, any version that enforces 256 loses the whole conversation's
  trace when it reads one wider row. The guard would have to be a schema-version
  bump, so that an older app refuses the whole database instead. That blocks
  downgrades for every user to admit one shape.
- *Keep the bound and name the cause on the card.* This fixes the unexplained
  card but nothing else. Every later send in a long chat still costs a click,
  because the owner ruled out a remembered per-chat bypass on 2026-10-27.
- *The over-span omission (declined in the 2026-10-29 review).* It records an
  omission in place of the first new row and keeps every replaced row, so the
  trace stops matching the request.
- *Start a new trace segment when the whole tail is replaced.* That changes owner
  and segment lineage, fork inheritance and GC roots. It is a far larger change
  for the same outcome.

The rewritten-tail witness separately bounds the rows sent after the rewrite point
to 256: 255 saved rows plus the current user. That bound is transient, with no
durable format, and it did not bind in either measured shape (3 incoming rows).
This decision keeps it. A compaction that keeps more than 255 rows after the
memory boundary still stops at the card.

**Question put to the owner (2026-11-06).** Do you approve the chained replacement
above: links of at most 256 stored sequences, content-free placeholders collapsed
by a final link carrying the first new row, capped at 256 links (about 65,536
stored sequences), with no schema change? Or do you choose a format-guarded wider
bound, or keeping the 256 bound with a cause-specific card? The owner approved the
chain on 2026-11-12.

**Implementation (TASK-38298).** The planner cuts the replaced live rows into links
by stored sequence and refuses more than `MAX_SURFACE_REPLACEMENT_CHAIN_LINKS`
(256) links as `count_or_span`. The admission and the verified delta carry the
links on the replacement range; only a rewritten tail may have them. The writer
validates every link's range, that no live row lies between links, and that each
link holds at least one live row (TASK-40577: the reader refuses a link with none,
so committing one would leave the new head and every later head unreadable, and,
after a restart, every later send unable to plan; heads recorded before it still
read), in preparation and again in the dispatch-binding transaction, then writes
the placeholders, their links and the final link in that transaction. Placeholder
sequences precede the new rows, and the warm projection checkpoint records them
in its lineage as the cold reader does.

Reservation re-measured 2026-11-12 (reserve plus dispatch binding, preparation
excluded, as the reference gate times it; 20 interleaved rounds per shape on an M4
Pro under a shared load average of 28 to 48, so wall times are noisy and thread
CPU is the steadier figure):

| Shape | Links (plus the final link) | Wall p50 / p95 | Thread CPU p50 / p95 |
| --- | --- | --- | --- |
| Append, 259 recorded rows | 0 | 3.2 / 10.0 ms | 3.2 / 4.9 ms |
| One replacement, 256 rows | 0 | 7.8 / 20.4 ms | 6.5 / 10.1 ms |
| Chain, 259 rows | 2 | 11.9 / 55.5 ms | 9.1 / 12.6 ms |
| Chain, 1,999 rows | 8 | 109 / 146 ms | 73 / 89 ms |

A chain costs about one replacement's time per 256 replaced rows, mostly the
per-link range reads and the replacement rows' lineage trigger. (Superseded by the
2026-11-20 re-measure below: each link's cost grows with the segment's stored depth,
so a chain costs about links x depth, not a fixed amount per link.) It is paid once,
by the send after the rewrite. Ordinary sends, which the 10 ms reservation gate
measures, take no new work.

Dispatch binding re-measured 2026-11-20 (TASK-40578; thread CPU, load1 4 to 7). The
lineage trigger, not the range reads, is most of a chain's cost. That trigger walks the
node chain toward the segment root once per replacement row. At 1,999 rows (8 links)
binding takes 36 ms, of which the two validation passes are 18% and the trigger about
64%. At the 256-link cap (65,536 stored rows) binding takes about 38 s, so it holds
the write lock for that long. The validation passes are 0.6% of that and the trigger
99%; TASK-42130 tracks the trigger cost.

The review measured the sizes between those two points. At 5,000 rows (20 links)
binding takes 164 ms of CPU. At 10,000 rows (40 links) it takes 1.03 s of CPU, and
7.0 s of wall time at load1 82. The cost grows about as links x stored depth. A
captured request carries at most about 20,000 messages, so about 80 links.
`Tests/Benchmarks/test_console_trace_chain_binding.py` reruns these shapes on
request.

Lineage trigger rewritten 2026-11-28 (TASK-42130, ChaChaNotes schema v91). The
replacement lineage trigger no longer walks the node chain. It makes the same nine
checks, but decides whether a node is on another node's chain from that node's
stored segment and sequence and the other node's segment lineage, one step per fork
level. The node guards already fix the shape of every chain: one node per segment
sequence, each predecessor at sequence - 1 in the same segment or the fork's
inherited head, rows that never change, and foreign keys on every connection. So on
every state the schema admits, the two definitions name the same nodes; this is the
lineage the repository's range reads already use. The owner guard is recreated
unchanged after it, so a row both refuse keeps its message. Every refusal is pinned
by condition, green on v90 and v91, and the two triggers' decisions are compared row
by row.

The premise is write-time enforcement of those guards, and it has one known gap
(TASK-42130 review, 2026-11-29). `INSERT OR REPLACE` and `REPLACE INTO` replace a
conflicting node or segment row without firing the `*_no_update` triggers or the
GC-gated delete triggers, because SQLite fires no delete trigger for a REPLACE while
`recursive_triggers` is off. No product code issues REPLACE on a `console_trace_*`
table; TASK-43080 tracks a guard that refuses it. The gap also bypasses the GC delete
authorization, which predates this change. Outside the premise, on a hand-built file
(a restore checks the catalog, not each row's history), the two triggers can differ.
On a file where only the node guards were bypassed, the rewritten trigger agrees
with the range reads. A file whose segment rows break the parent and inherited-head
rules can make all three disagree: the range reads follow `parent_segment_id` and
clamp with `min()`, while the trigger follows each inherited head and stops where a
step does not reach a lower sequence, which also ends its recursion on a cyclic file.

Re-measured with the same benchmark on an M4 Pro (n=3 per shape, thread CPU and
wall of the bind call; "inserts" is the CPU of the replacement-row inserts):

| Shape | Before: wall / CPU / inserts (share) | After: wall / CPU / inserts (share) | load1 before / after |
| --- | --- | --- | --- |
| 1,999 rows, 8 links | 36.0 / 35.9 / 24.0 ms (67%) | 13.3 / 13.2 / 0.72 ms (5.5%) | 4.1 / 4.3 |
| 20,000 rows, 79 links | 2.90 / 2.84 / 2.74 s (96%) | 98.1 / 97.3 / 4.6 ms (4.7%) | 4.1-4.3 / 6.1-6.3 |
| 65,536 rows, 256 links | 37.7 / 37.3 / 37.0 s (99%) | 320 / 320 / 18.4 ms (5.8%) | 2.3-3.5 / 3.4-3.7 |

One replacement row now costs about 60 to 80 microseconds at any stored depth (it
was about 2.7 ms at 2,000 rows and 144 ms at 65,536), so a chain costs about one
row's time per link. What remains at the cap is mostly the two link-validation
passes (235 ms of 320 ms), TASK-40578's duplicate pass among them.

### Amendment recorded 2026-11-13: append in each domain when a send grows both domains

Status: approved by the owner on 2026-11-13. It was proposed on 2026-11-12 with
its implementing change (TASK-34100.3, folding in TASK-34100.3.1), under the
title "append in each domain for replayed reasoning", and the branch was held
from merging until the owner decided. The pre-merge review of 2026-11-13
tightened the rule and this text (a side-effect-free probe, the precedence and
scope below, and what the owner check can and cannot prove).

TASK-34100.3 made saved-chat Moonshot (Kimi) replies persist, which made a third
turn reachable. Every model Moonshot lists returns reasoning on each reply, and
Console replays each earlier reply's saved reasoning checkpoint on the next turn.
With capture on (the default), turns 1 and 2 traced normally. Every later
FRESH or AGENT_FIRST send stopped before the provider with "Trace capture blocked".
Measured on dev `26b2e677dd`: `count_or_span`, prefix 3, suffix 1, 3 incoming
entries changed, 0 recorded entries changed, domains `messages_payload` and
`provider_continuations`. Turn N's request is the recorded messages, then the
previous reply and the new user message, then every recorded checkpoint, then
the previous reply's checkpoint. Nothing recorded changes. Flattened, though, the
new messages sit before the old checkpoints and the new checkpoint sits after
them, so the planner saw two change points. It already admits growth in one
domain: a plain append, and new messages before an unchanged continuation
suffix. Dropping the optional replay is no workaround, because removing a
recorded continuation is itself refused (TASK-34100.3 review round 2 probe).

Admit one more append shape, for FRESH and AGENT_FIRST sends without live
native custody and outside a completed project-context transition. The rule is
not specific to Kimi: any provider's send of that kind qualifies when it grows
exactly in both domains. Replayed reasoning is the case that produced it and,
today, the only one known. Every condition must hold:

- Every recorded message equals, through the planner's existing durable
  comparison, the incoming message at the same index. The planner's flat
  prefix already compares them and stops at the first recorded continuation,
  so it must cover exactly the recorded messages; the rule does not compare
  them again.
- Every recorded continuation equals the incoming continuation at the same
  index, through the same comparison.
- At least one message and at least one continuation are new.
- Every incoming continuation is a typed `CONTINUATION_ATTACHMENT`. One in a
  recorded position must be owned by a message equal to a recorded message,
  and a new one by a message equal to a new message.

What the owner check proves: only which side of the history a checkpoint
belongs to, by descriptor equality. For a recorded slot it checks that the
owner is some recorded message, and the slot's bytes must equal the recorded
checkpoint. The guarantee that no recorded reply gains, loses or swaps a
checkpoint therefore comes from content, not from the owner reference. A Kimi
checkpoint carries its own reply's content, so two recorded checkpoints can
only trade places if they are byte-identical, and then the request carries the
same bytes either way. That is the strength of the existing rule for new
messages before an unchanged continuation suffix, which also matches
continuations by content.

The owner reference cannot be made an identity proof. The pre-merge review
asked that each owner occur exactly once among the incoming messages (or be a
saved revision). The mounted Console carries every assistant reply as the same
`ProviderArtifactTraceProvenance(ACTIVE_REQUEST, policy)` descriptor, so every
Kimi checkpoint's owner occurs once per reply, and that requirement refused
every turn 3+ again (all Kimi pilot rows, 2026-11-13); it was reverted. Only an
owner that carries an identity (a saved revision) lets the rule refuse a new
checkpoint attached to an earlier reply. With the Console's reply artifacts
such a checkpoint is appended like any new one; the ledger stores
continuations without owners and still records exactly the request sent.

Precedence: the rule is tried first. It takes precedence over the
completed-tool-turn replacement for a non-project witness, and when it admits a
request the compound replacement is not attempted (a witnessed turn whose
recorded entries all match needs no replacement). A completed project-context
turn is outside the rule and keeps the existing rules.

The probe has no side effects. The planner's comparison records each matched
artifact's original value for the dispatch boundary, so when the rule refuses
it restores those retained values to what they were before it ran. It never
compares incoming index 0, so it never touches the rendered-system slot.

Defensive invariants, not gates: the rule also refuses domains out of provider
order (all messages, then all continuations) on either side, interleaved
domains, and a recorded surface with no continuation. None of these can reach
it through the planner, which builds both sequences domain-sorted and calls the
rule only when its flat prefix stopped short of the recorded surface.

The new messages and continuations append at the end of their own domains, through
the existing surface append, per-domain ordinals and final binding. This is the
delta shape cold bootstrap (`_bootstrap_surface_parent`) and dispatch binding
already accept. No recorded node is replaced, no history is rewritten, and no
schema, retention, codec, registry or witness is added. The delta's tool-loop
overlay names each marked message by its position in the admitted indices. An
edited, removed or reordered recorded entry, an untyped continuation, or a new
checkpoint whose owner is not a new message (detectable only for an
identity-bearing owner, above) falls through to the existing rules, which
refuse it as before. The rule lives in
`Chat/console_trace_domain_append.py`.
Its rule-level negative controls are in
`Tests/Chat/test_console_trace_domain_append.py`, including a refused probe
that must leave the retained values unchanged and the Console's own reply
descriptors (equal artifacts), which pin both the admission and the limitation
above.
`Tests/Chat/test_console_trace_domain_append_planner.py` drives the real
planner (`prepare_current_surface_delta`) over a real ledger, warm and cold:
it admits exactly the new entries of each domain and reads the ledger back as
the request sent, and it still refuses an edited saved message the ledger
never recorded, new bytes for a recorded revision, changed checkpoint bytes,
reordered checkpoints, a second checkpoint on an earlier reply (its fixture's
replies are saved revisions) and a dropped replay, plus the tool-loop, Continue and Regenerate routes, live native
custody and a completed project-context turn. It also checks that a refused
probe leaves the planner's retained values as it found them, and that the
tool-loop overlay survives the non-contiguous delta.
`Tests/UI/test_console_trace_retry_refusal.py` drives a really dropped replay
through the mounted Console and records that it is still refused.

The same change drains the reply's pending trace settlement when the final
continuation's atomic dispatch settlement completes it. That path set the reply
complete without the drain the ordinary terminal write performs, so every saved
Kimi call stayed `response_started` and the Trace view showed none. This adds no
admission authority. Evidence: `Tests/UI/test_console_moonshot_reasoning_reply.py`
runs five saved turns per Kimi model with capture on and reconstructs each call's
request from the ledger.

### Amendment 2026-11-17 (owner decision, TASK-41310): a spawned child's calls have their own segment

Decision 3 of ADR-092 captures surviving fleet calls, but this ledger had no
owner for them. A child's request carries no saved revision of its own (its
system prompt and task are new rows), so the runtime refused it as
`trace_owner_unavailable`; a task byte-equal to a saved user message borrowed
that message's reference and the child was then judged against the parent's turn
and surface. Every sub-agent failed under Capture On, the shipped default.

1. A child's provider calls belong to the parent's owner and to the spawning
   turn, under the child's own run identity (its actor and chain).
2. Each child run has one root-less segment of its own, linked to that owner and
   turn by its run identity (`console_trace_child_segments`, schema v87). (A
   child's preset fallback chain opens one more, under the same actor:
   amendment 2026-11-26, TASK-42564.) The
   child's surface fence compares only against that segment. Nothing a child
   sends can append to, replace in, or be judged against the parent's surface,
   and the parent's own refusals are unchanged.
3. The child's request names the spawning turn in its route provenance
   (`parent_revision_id`); its rows never reuse the parent's saved references.
   The turn comes from the admitted request the parent run was built from, not
   from anything the child produced.
4. Ownership guards treat a linked child segment as owned exactly like its
   owner's root. A child segment is never a fork parent, and a fork does not
   carry the source's child segments.
5. Retention follows the owner: GC keeps a child segment while its owner is
   attached or retained, and collects it after detachment.
6. An unresolved child call never blocks the parent's turn
   (`has_unresolved_call_for_turn` counts only the owner's own segments); it is
   abandoned on restart like any fleet child.

Readers that walk the owner's root lineage do not show child calls yet; that is
a follow-up, not a change to this contract.

Note 2026-11-18 (TASK-41650): the Trace view now lists them. It reads the
calls of every child segment linked to the conversation's attached owner
(`ConsoleTraceRepository.read_child_calls`) and shows each as a `Child call`
row of the spawning turn. The root-lineage readers above are unchanged, so the
Conversation Inspector's per-message reconstruction still omits child calls.

## Renumbering provenance

Renumbered from ADR-097 to ADR-337 on 2026-11-03 under TASK-36943.3 (owner decision 2026-10-25: the younger file of a shared number is renumbered). ADR-097 now refers to 097-boot-budget-ratchets.md.


### Amendment recorded 2026-12-06 (owner-approved, decisions 17 and 18): a skip at the end of a compacted history, and a deleted verified reply (TASK-33621.242, TASK-33621.243)

Decision 17, "Admit the skip (Recommended)": the message may skip an unanswered
reply at the end of the compacted history, using the existing skipped-reply
link; the empty reply stays in the trace as it was and nothing is reported as
answered. Decision 18, "Accept the deletion (Recommended)": the proof also
accepts a history without the run's verified reply when that reply's message is
deleted, checked when the message is planned and again just before it is sent;
the deleted reply's call stays in the trace untouched.

1. **Point 5 of the 2026-12-03 clarification ("a skip inside the history is not
   admitted") now names exactly one skip.** An ordinary rewritten tail whose
   current user hangs off an unanswered reply (`unanswered_reply`: failed, or
   holding nothing, with no image, attachment, continuation or thinking) whose
   parent is the last history row may use the existing `skipped_reply_id`
   chain: the user's parent is the skipped reply, whose own parent is the row
   before the user. Measured cause: after a Continue stopped before any reply
   and Compact now, the next message hangs off the stopped Continue's empty
   reply, and the history's chain broke at it. `RewrittenTailWitness` takes a
   skipped reply without an action's run when its history is not empty; with
   an action's run it still needs exactly its one restored row. A skip
   anywhere else inside the history, a skipped reply that holds text, and a
   skip over no history row stay refused. Binding proves the skip again
   (`rewritten_tail_unavailable` when the reply gained content or the chain
   changed).
2. **Point 4's second limit.** `_after_action_proof` accepts an empty history
   after the run's user when the run's verified reply's saved message has
   `deleted = 1`, read when planned and again at binding (a reply undeleted in
   between refuses at binding). Only a deleted verified reply qualifies: an
   edited or replaced reply, or one missing for another reason, still refuses.
3. **What the trace says.** The stopped Continue's call and the deleted reply's
   call keep their rows as they were: no response, outcome or response link is
   added, and nothing is reported answered, failed or never sent.
4. **Measured** (real controller, only the hosted provider faked; the message
   after the compaction or the deletion and the two after it). Compact now after
   a stopped Continue: bare, AGENTS.md, mix-ins and both agent chats, refused
   4 of 4 on dev 69c2bc04d5, captured 4 of 4. The deleted reply of the message
   after a deleted message: AGENTS.md, mix-ins, both, refused 3 of 3, captured
   3 of 3; the bare agent chat was captured before and after.

### Amendment recorded 2026-12-23: a request sent to a named agent is passed over (TASK-41282)

ADR-137 (owner-approved) saves a queued request to a named agent as a user row
that no Main request carries. It hangs between the rows a request does carry,
like a run hook's row (2026-11-29), so the branch proof passes over it in the
same way: an undeleted `user` row whose metadata origin is `queued_delegation`.
Before, the next message was refused after a failed reply, Edit & resend,
Continue, Regenerate or Compact now, in chats with AGENTS.md or prompt mix-ins.

### Amendment recorded 2026-12-29 (owner-approved): the proof passes over every ordinary saved notice (TASK-56408)

The owner chose "All ordinary notices (Recommended)". The question, verbatim:
"With Capture On, once a chat holds a saved notice such as "Citation repair
canceled by user.", the message after Compact now and every Regenerate or Edit &
resend below that notice is refused (measured on dev today). The model never
receives these notices. ADR-337 lets the trace check pass over a prompt hook's
notices "and over no other row". The image-edit failure note and /help notes in a
saved temporary chat are stored the same way. Which saved notices may the check
pass over?" The option, verbatim: "Every saved app notice, including ones already
in chats. Notices of automatic turns (agent wake, goal) stay refused, because a
request does carry those. Forks already pass over saved notices this way. About 2
changed lines, no schema change."

1. **Rule.** This widens "A run hook's rows in the branch" (2026-11-29). A
   message's history parent is its parent, or the first ancestor past the saved
   SYSTEM rows above it whose metadata names the origin `hook`, an empty origin or
   none, or that have no metadata. The rows must be undeleted and in the same
   conversation, as before.
2. **Still refused.** A SYSTEM row with any other origin (`agent_wake`,
   `goal_iteration` and the rest), or with metadata that cannot be read; a user row
   that is not a request to a named agent (2026-12-23); an assistant row; a deleted
   row; a row of another chat.
3. **What the trace says.** Nothing about the notice, as for a hook's row: it is in
   no request. The call records exactly its request.
4. **Measured** (real controller and store, agent path, only the provider faked; a
   citation notice after the third of four turns). The message after Compact now,
   Regenerate, and Edit & resend: refused 3 of 3 on dev 0af25831b4
   (`unsupported_surface_change`), captured 3 of 3, and so are the two messages
   after each. A plain next message was captured before and after.

### Amendment recorded 2026-12-25 (owner-approved): a fork skill's turn may leave the history out (TASK-49610)

The owner approved the proposal of `fork-skill-trace-rule-draft.md`, option A,
on 2026-12-25: "approve accepting declared forks, pass it on". Its wording:

A skill with `context: fork` sends the session's system prompt and its own
rendered text, without the conversation's earlier messages. When the request
also carries the turn's own context rows, its call may replace the recorded
surface's whole message tail with exactly these rows: the current user's row,
then those context rows.

The call must still prove all of the following, at planning and again at
dispatch binding:

1. **Declared.** The step that rendered the fork skill declared this send a
   fork, in a typed value bound to this turn and this preparation. The planner
   never infers a fork from missing rows, row counts or the text of the message.
2. **The user's row.** It is a current-turn text transform of the saved message
   that owns the call. That message is undeleted and belongs to the attached
   conversation.
3. **The context rows.** Each is project or hook context of this turn, under
   the call's frozen policy, with its marker naming its source.
4. **Nothing else.** No history row, tool row, provider continuation, saved
   reply or instruction. No recorded message row is kept; only the leading
   system slot may be.
5. **The route.** An ordinary send's first call (`agent_first` or `fresh`).

The call no longer has to prove one thing: that the oldest row it sends hangs
off a kept row, a memory boundary or the start of the conversation.

Earlier calls and heads stay as they were. The call's reconstructed request is
exactly what the provider received. The next message proves its history from
the saved branch, as today.

Not included, so still refused: Regenerate, Edit & resend, Resend and Retry of a
fork-skill message, and a fork whose user row also carries prompt mix-ins, which
is another transform kind (TASK-49610). A request with one new row, a fork skill's
without context rows, keeps the rule it had; the declaration is not consulted.

Implementation. `ForkSkillTurn` (attempt and user message) is the declaration.
`declare_fork_turn` has one caller, the fork branch of `_substitute_skills`;
`mark_fork_turn` puts it on the frozen send's `fresh` route only when both ids
match; the agent's first call carries it, and no later call, child call,
fallback or action can. `build_fork_turn_witness` plans it and
`validate_rewritten_tail` proves every point again. The declaration is not
stored and never reaches the provider.

**Addition 2026-12-26 (owner-approved): the message after a captured fork may
record a long chat again.** The owner approved it on 2026-12-26: "Lift it after
forks", and "Lift the limit" when asked again for exactly this message.

A captured fork leaves only its own rows in the recorded surface, so the next
message records the whole chat again. The rewritten-tail witness bounds a call
to 256 new rows. The 2026-11-06 amendment kept that bound ("This decision keeps
it", in its paragraph on the rows sent after the rewrite point); this addition
narrows that paragraph for this one message only. In a longer chat the bound
refused the next message, and every later one: measured with 258 saved
messages, 264 rows, also after a message sent with Capture Off.

1. **Only this message.** The bound does not apply to an ordinary send's first
   call that directly follows a recorded surface holding a fork's own turn. An
   action (Regenerate, Continue, Edit & resend, Resend) keeps it, and so does
   every other rewrite.
2. **Proven, not declared.** The declaration is not stored, so the ledger and
   the saved messages must show it: the first recorded message row is a turn's
   first call's text transform of its own user, the call wrote nothing after it
   but context rows, and that message has an earlier user message which no
   conversation memory stands for. The call may be an action's (see below), which
   the plain path stores under the action's own route. No recorded message row
   is kept. Planning and dispatch binding both prove this (`_follows_fork_turn`).
   In a chat forked after such a call the recorded surface is inherited, so its
   message and the history above it are read in the source chat; only a row
   inherited through the trace's own lineage may be another chat's.
3. **Everything else stands.** Every new row still proves its place on the saved
   branch. Replaced rows keep their own bound: links of at most 256 sequences,
   at most 256 links. Nothing durable changes: the first new row is the
   replacement and the rest are appends, as when a long chat's first message is
   captured, which has no row bound either.

The evidence also covers a fork without context rows, which the one-row rule
captures in a chat of up to 256 recorded rows.

**Also approved 2026-12-26: any recorded message sent without the earlier chat.**
The ledger does not store that a call was a fork, or what changed its user's
text. So the same evidence is left by any first call that recorded only its own
changed user row and context rows, below earlier history. The owner approved
these in steps, each found while this was built:

- a skill whose text filled the model's window, so that its whole history was
  trimmed (TASK-45922), as the first message captured in the chat: "Yes, cover
  that case too";
- the same message changed by a plugin rule, a plugin command or a dictionary:
  "Cover those too", and "yes" in the coordinating session;
- the general rule, for the message after any recorded message that was sent
  without the earlier chat: "Yes, cover them all". It was asked because the
  trimmed message need not be the first one captured; because world info,
  attached Library evidence and archive selections can change the text as well;
  and because a Regenerate, Edit & resend or Resend of such a message leaves the
  same rows when it is the chat's first captured call.

The rule is about the recorded call. The call that uses the lift is still an
ordinary send, and its rows are proven the same way. A character's greeting, a
deleted message, and history that a conversation memory stands for are not
earlier chat here. A user row stored as another kind (a prompt mix-in, or
unchanged saved text) gives no evidence, so the bound stays.

**Cost, measured 2026-12-26.** A real send in an agent chat with an
`AGENTS.md`, one run per size on a busy machine. The message after a fork
records the chat again once; the ones after it are ordinary.

| Recorded rows | Ordinary message | The message after a fork | Added to the trace |
|---|---|---|---|
| about 260 | 0.4 s CPU, 1.1-1.2 s in all | 0.45 s CPU, 1.1 s in all | 0.3 MB |
| about 2,000 | 1.25 s CPU, 2.0-2.2 s in all | 1.7 s CPU, 2.7 s in all | 2 MB |

The first measurement at 2,000 rows was several times slower (an ordinary
message 3.7 s CPU, those after a fork 6-8 s). Two ownership lookups scanned
every event of the trace for each row they checked, in any long chat with an
`AGENTS.md`. Their join order is now fixed, which changes no rule.
