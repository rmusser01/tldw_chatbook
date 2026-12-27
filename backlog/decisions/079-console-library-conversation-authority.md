# ADR-079: Per-conversation Console Library authority and activity

Status: Accepted
Amended by: [ADR-210](210-console-region-ownership.md) (accepted 2026-10-01)
Date: 2026-08-22
Related Task: [TASK-19900 - Make Console Library controls explicit per conversation](../tasks/task-19900%20-%20Make-Console-Library-controls-explicit-per-conversation.md)
Amends: ADR-003's Settings ownership for future-session defaults, ADR-298's
Console provider availability, and ADR-063's initial-dispatch-to-continuation
ownership handoff; preserves ADR-298's Direct-versus-RAG selector

Partially superseded by: [ADR-166](166-agent-assisted-archive-recovery.md) for a narrowly authenticated, interactive Console recovery capability available in either retrieval mode under the same captured Assistant Library authority. Recovery searches local archives across workspace/item scopes; other policies and general retrieval remain governed here.

## Decision

Console will treat manual Library search, application-initiated pre-send
retrieval, and assistant-initiated Library tools as three different mechanisms
with different authorities.

Manual **Search Library** remains a user action available in every
conversation. Two independent per-conversation controls govern the other
mechanisms:

- `auto_retrieve_on_send`: Never or Automatic.
- `assistant_library_access`: Blocked or Allowed.

The controls are private device policy. Persist them in a dedicated
`console_conversation_library_policy` table with one row per locally governed
conversation, a row schema version, optimistic `policy_revision`, update time,
and no sync projection. Do not write them into synced conversation metadata,
message payloads, Chatbook exports, or server state.

Shipped global defaults are Never and Blocked and seed only a newly created
local Console session. Once captured, a session/conversation does not inherit
later global-default changes; its captured policy is inserted atomically when
that new local conversation is first persisted. A conversation first observed
through sync or import without a local policy row resolves to Never and
Blocked rather than inheriting a global value, and remains write-free until an
explicit local policy save. A missing row or read error is never permission.
**Amended by TASK-33620.3 (2026-10-29):** the first durable turn commit
that finds an existing conversation's row missing (such a synced or imported
conversation, or one saved before these controls existed) is the one other
write. Inside that commit's own `BEGIN IMMEDIATE` transaction it inserts the
row, but only when the turn ran under
the missing-row default (frozen authority source `missing`, Never and
Blocked) and the session's candidate is still Never and Blocked. Any other
candidate, a row that cannot be read, or a row that appeared meanwhile is
still refused, so the commit never stores a policy broader than the one the
turn already ran under. Opening or restoring the conversation stays
write-free. Before this, the commit refused every turn of such a
conversation, so a legacy or imported chat could not send at all until its
policy was saved by hand. A missing or unreadable row is still never
permission: the write only records the Never/Blocked default the turn used.

Every production opener supplies the v44→v45 migration one sanitized effective
legacy automatic-retrieval boolean. The database module does not read config.
The migration-capable initializer acquires `BEGIN IMMEDIATE` before its first
schema-version read rather than trying to upgrade a deferred outer transaction;
inside that transaction it applies the seed (defaulting it when absent, per the
amendment in the trade-offs below), creates the policy table plus a
dedicated `console_dispatch_checkpoints` table/index, inserts final policy rows
for the active conversations present in the migration transaction (soft-deleted
ones were included as first written; amended by TASK-22225 -- see the
trade-offs below), adds nullable `messages.assistant_generation_state`, and
advances the version.
The same v45 transaction replaces all four final message Sync-v1
create/update/delete/undelete triggers so payloads serialize the new field and
updates watch it. The historical v4 bootstrap schema stays unchanged: fresh
databases traverse the migrations and receive the final trigger definitions in
v45 only after the column exists. No later task relies on rerunning v45 to
repair triggers.
Because Sync-v2 source proof compares exact message payloads, the same
foundation delivery also updates its record, source-reader, and envelope
normalization before the new Sync-v1 payload can reach the outbox. New payloads
carry the field explicitly; an older payload missing only this field normalizes
it to NULL without weakening rejection of unknown, malformed, or mismatched
data. The automatic-send task consumes this compatibility seam rather than
introducing it later.
Those policy rows use the seeded automatic value and
assistant Allowed to preserve the previously always-advertised built-in Library
provider. A malformed seed or a failure rolls the whole migration back rather
than guessing; an ABSENT seed defaults to automatic retrieval off (amended by
TASK-21441 -- see the trade-offs below). Conversations inserted later cannot be swept into a backfill because
there is no later initializer.

An app/store-owned coordinator publishes every committed CAS result to all
live holders for the same conversation and re-reads durable policy at the
execution linearization point. A stale in-memory Allowed value is never
authority after another process has committed Blocked. A commit after capture
affects the next turn; the current turn remains immutable.

At actual turn execution, Console first captures immutable Library authority
after that durable read. After the provider gateway applies endpoint fallback,
normalization, and readiness, it freezes a separate resolved destination record
classified as on-device, private network, public network, or external/unknown.
Unknown/custom destinations never default to on-device. The final execution
context combines both records. Queued sends capture after dequeue, not when
typed. The primary agent and all subagents share that context. A later policy,
selector, or provider change applies only to later executed turns.

When assistant access is Blocked, the built-in Library provider is absent.
The complete built-in Library namespace remains statically reserved in every
mode, derived from ADR-298's descriptor registry plus the RAG tool-name
constant: all 18 direct names and `search_library_rag`. Skills and MCP
profiles cannot claim a name simply because the current conversation blocks
or selects the other provider. This policy governs the built-in local Library
capability only; MCP and workspace/file tools retain their own ADR-300
permission principals and disclosures.

Temporary sessions do not broadly trust the catalog source string `library`.
When Allowed, their ephemeral gate admits only an authenticated built-in
Library provider and exact names from that audited read-only reserved set;
unknown names and source spoofing fail closed.

When assistant access is Allowed, ADR-298's existing global
`direct_library_tools` value remains a selector, not an enable switch:
`true` composes the six-category, 18-tool Direct provider; `false` composes
the bounded RAG provider over Notes, Media, and Conversations. Provider/model
changes do not silently clear the conversation policy. If either Automatic or
Assistant Allowed can place Library data in the request, moving from on-device
inference to a private/public/unknown external destination updates the expanded
runtime detail from the gateway-resolved record and shows a persistent
non-blocking inline disclosure before dispatch while preserving the stored
choice. This includes Automatic + Blocked.

Automatic retrieval uses the executed draft and a fixed source-category set:
Notes, Media, and Conversations. It never inherits the source toggles from a
manual search. The existing conversation/workspace item scope still narrows
eligible Note and Media items; an active item scope excludes Conversations
under the established scope semantics. Explicitly staged evidence suppresses
automatic retrieval for that send.

Automatic retrieval is a pre-dispatch gate backed by a store-owned
`ConsoleTurnPreparation` state machine. Draft, attachments, staged evidence,
prefill, optimistic echo, queue claim, authority, and resolved destination
remain preparation-owned until one compare-and-set commit. Timeout or service
failure pauses before provider dispatch and offers Retry, Send once without
Library, or Cancel. Manual cancel restores composer state; queued cancel
releases the exact entry back to pending and pauses later entries. Navigation
does not orphan a paused preparation. Retry keeps the same authority and
provider intent, creates a new retrieval attempt, and refuses a silently
changed resolved destination.

Ordinary-session persistence identity and auto-title are also preparation
state. A new durable conversation ID or computed title is published to the
session only after the transaction containing the conversation, policy, USER
turn, and preparation disclosure commits. A pre-commit failure restores the
exact prior session identity/title and moves committing back to a recoverable
paused state; post-commit failure follows interrupted-turn recovery and is
never automatically replayed.
**Amended by TASK-49213 (2026-12-25):** cancelling or rolling back a send never
unsaves a chat. When the chat was unsaved at the start of the send and has been
saved since (a raw command, a temporary-chat save, or the send's own commit), it
keeps that identity and its committed title. A session that does move to another
conversation takes its Library policy holder with it.

That atomicity boundary is the ChaChaNotes database. WorkspaceDB membership is
a separate idempotent post-commit projection: validate the workspace before the
Chat transaction, persist `conversations.workspace_id` as durable authority,
then link membership after commit. Projection failure never rolls the committed
conversation back to ephemeral and never causes a new UUID on retry; pending
projection is reconciled from the durable conversation on restore or another
safe lifecycle point.

For a durable manual or queued user-text turn, that transaction also creates the
empty assistant recovery owner and a row in the dedicated device-local
`console_dispatch_checkpoints` table. Stored state and revision columns provide
conditional CAS; strict bounded JSON columns contain authority,
credential-free destination, origin/queue, and reconstructability metadata but
no draft, prefill text, evidence body, attachment bytes, credential, or provider
request. The table is not `message_trajectory_metadata`, has no sync/import or
ADR-313 export mapping, and is removed after the assistant reaches a durable
terminal state.

The assistant owner carries a closed nullable
`messages.assistant_generation_state`. Historical `NULL` assistant state means
complete unless canonical `provider_continuation_json` is active. A valid active
ADR-063 continuation is authoritative regardless of NULL or a stale new-state
value. Its recovery surface may be exposed first, but actions remain disabled
while the loader lazily normalizes `continuation_active` under
message-version/deletion CAS. Success returns the committed version/hash and
rebinds the recovery handle before Resume/Discard is enabled. CAS conflict
forces a fresh ownership read: changed, invalid, missing, or deleted owners lose
their stale actions and are quarantined; the same valid continuation at a newer
version is rebound/retried from that observed row. A known rolled-back write
failure preserves recovery only after a fresh read confirms the original valid
owner and version. New owners progress through `accepted`, `dispatch_started`,
`continuation_active`, or one of `complete`/`stopped`/`failed`/`discarded`. The
field participates in
the message version/hash, Sync v1/v2, `.chatbook`, JSON, deletion, and conflict
contracts. A remote/imported unresolved owner is inert and visibly attributed
to the source device rather than rendered as a blank assistant or given access
to the device-local checkpoint.

This deliberately amends ADR-063's rejection of persisting every ordinary
empty assistant before the first provider request. That rejection assumed no
durable pre-dispatch acceptance owner was needed. Here the assistant is not an
unexplained blank: its synchronized closed state is the portable inert owner,
while the local checkpoint supplies source-device recovery and atomic handoff
to ADR-063 if a tool batch arrives.

An `accepted` checkpoint proves provider invocation has not started and offers
Retry response or Discard. A `dispatch_started` checkpoint makes provider
delivery indeterminate and offers warned Retry anyway or Discard; neither state
is auto-replayed. Retry reuses the same durable USER/assistant owners and frozen
authority, and is unavailable with a reason when transient inputs cannot be
reconstructed. Discard keeps the USER turn, marks the assistant interrupted,
and settles an accepted queued entry without returning it to pending; later
queue work stays paused until recovery settles.

**Amended 2026-11-30 (owner decision 14, TASK-33621.209): a Retry response
rotates its attempt at the press.** The owner chose "Rotate at the press
(Recommended)": "Add an accepted→accepted edge: the press gives the checkpoint
a new attempt id (as Retry anyway's existing dispatch_started→dispatch_started
already does), and it moves to dispatch_started only as the request goes out.
A refusal before that leaves "never sent / Retry response". Costs one extra
trace revision per press; not yet built or verified." A Retry response that
rebuilds its request therefore makes two checkpoint writes. At the press, the
new edge `accepted -> accepted` gives the checkpoint the Retry's new attempt
id (also in its frozen authority, whose attempt an `accepted` checkpoint must
name; the authority's policy, scope and intent stay frozen) and raises its
revision and the assistant's message version by one. Immediately before the
provider is invoked, `accepted -> dispatch_started` follows with the same
attempt; on the agent path the bridge's first primary call that reaches the
provider makes it. The repository takes `accepted -> accepted` only as this
rotation: a new attempt id, from the press's own checkpoint revision and
versions. The same attempt again is refused, a stale checkpoint conflicts, and
nothing moves back to `accepted`. A Retry response that stops before its
request goes out (the trace refuses its reservation or binding, its task is
cancelled) keeps an `accepted` card that offers Retry response; a crash after
the rotation reopens the same way, and a crash after the second write reopens
as Retry anyway. Moving the single write to provider entry alone could not
work: the Retry's mix-in attempt save (`write_attempt`), made before the
provider and before the trace, refuses an attempt the checkpoint does not
name, and the trace's reservation binds its call to the mix-in attempt the
checkpoint names (`bind_attempt_trace_call`); both need the new attempt id
before the trace reserves. The rotation keeps the closed `accepted` state and
payload hash; like the existing writes it bumps the message version, so it
records one more sync-log update. Measured, it adds no trace semantic
revision (state and content are unchanged), although the option text expected
one. Retry anyway is unchanged: its press rotates its `dispatch_started`
attempt. A Retry response that sends the request Chatbook still holds keeps
its single write, `accepted -> dispatch_started`, but makes it at provider
entry on both paths (2026-12-03, TASK-33621.223): the agent path used to write
it before its worker existed, so a trace refusal left no card and a crash
there reopened as Retry anyway. Its start is fenced like a rebuilt one (below);
a held press that ends before its request goes out keeps a card, and a start
whose own write fails refuses itself, so the card comes back as it was. A held
press that ends while its own write is in flight first waits for that write,
however long its thread takes (it never races a committing write; the plain
path already waited so), and the request never goes out after the press ended
(review round 3). A cancelled press's card then follows what the write left:
Retry response if it did not commit, Retry anyway if it did (the conservative
record). A Stop does the same on the plain path when the write did not commit
and on the agent path when it did; otherwise the Stop settles the turn as
stopped, with no card, and the next message goes out (review round 4). A
refused held start leaves its call `dispatch_unknown`; the next held press may
proceed over it, on the agent path too, under owner decision 11's rule for a
held Retry response (the agent's first call carries the held mark).

The start names its own press's attempt, and the store and the repository
refuse it unless the checkpoint is still `accepted` with that attempt. Every
exit of the press, a held one's included, also marks its start refused before
the card comes back. Each agent run keeps its own press's start: a later press
re-arms the held turn's shared run signals, never an earlier run's calls.
That mark applies only to a start that has not been written: once a call has
started the checkpoint, the run's later calls (a fleet child that outlives the
turn among them) go out as before (review round 3). An unwritten start checks
the mark on the controller's loop before it writes, and again once its write
returns, since a held start's write runs off the loop. So an agent worker that
outlives a cancelled press can never start the checkpoint or send (review
rounds 1 and 2). Retry anyway has the same fence since 2026-12-03
(TASK-33621.225): its request goes out through a start that writes nothing,
and its press's exit marks it refused the same way, so a worker that outlives
a cancelled Retry anyway sends nothing and a second press never joins two
replies. A refused start is handed back as a trace refusal
before dispatch, and the card keeps its action (Retry response, or Retry
anyway). The trace has already
committed that call's dispatch start, so the call stays `dispatch_unknown`.
This is a conservative record of a request that was not sent, and it is
deliberate. The start must follow the trace's dispatch commit, because the
trace's binding refusal happens inside that commit. If the start came first,
a binding refusal would again leave the checkpoint `dispatch_started` with
nothing sent. The trace lifecycle has no edge from a committed dispatch back
to `not_dispatched`. A crash between the two writes leaves the same pair: the
call recovers as delivery unknown, and the card offers Retry response, which
is true.

A recovery Retry whose run fails before its request reaches provider entry
sent nothing, so it keeps its card and checkpoint, on both paths (2026-12-05,
TASK-33621.235): the same start gate that fences a refused start tells the two
cases apart (a gate that never ran is "before entry"; one that ran is "after",
and the turn ends as before, its reply failed and no card). Three exits had
failed the reply and deleted the checkpoint: the agent run's failed outcome and
its catch-all (a bridge error), the plain path's catch-all, and the agent
path's project-setup refusal (reachable when the chat pins a folder binding
whose locator changed since the turn, so it no longer resolves). Each now
raises the refusal's copy through `_block_context_preflight`, as the
mix-in refusals already did (TASK-33621.224); a reply with no card fails as
before.

**Amended 2026-12-17 (owner decision, TASK-46522): a card whose turn stopped
at the compaction threshold also offers Send without compacting.** The Ask
hold's answer (ADR-052: Ask offers a decision before a cost-bearing summary
call) lives only in controller memory, so a relaunch, or a first attempt that
spent it and then failed to start, brought the card's Retry back to the
threshold with compacting as the only way through. When a dispatch-recovery
card's turn stops at the Ask threshold after commit, the card offers a third
action beside its Retry, enabled exactly as that Retry is: **Send without
compacting** on an `accepted` card, **Send anyway without compacting** on a
`dispatch_started` (delivery-unknown) card. It is the card's own Retry press
(it claims Retry response or Retry anyway) carrying the hold's one-shot
answer, so that press makes no summary call and the answer is that press's
only; if the trace refuses that press, the answer goes back with the trace
card (TASK-46520), so its Retry capture or Send without capture then sends
uncompacted. No checkpoint state or edge changes: the press makes exactly its
Retry's writes. The offer ends when the turn's request reaches provider entry
(a card press's start, or the held request's own entry, such as a trace
card's Retry capture or Send without capture). A card press's start goes
through the provider-entry gate: if it fails with an ordinary error, nothing
was sent, so the offer comes back, with the warned label if the card now reads
delivery unknown; a press refused before provider entry keeps it. The held
request's own entry is not gated, so the offer can also end though nothing
went out: an ungated resend whose own write fails, an agent-path resend whose
run fails before its first provider call, a gate's follow-up step raising
after its start, or a cancel landing before a held write commits. A cancel of
any press's start, gated or not, never restores the offer either: the gate
restores it only for an ordinary error. Once a request may have gone out, the
offer is never restored: the card that comes back offers only its Retry and
Discard. The offer is in memory and belongs to a threshold stop, so such a
card, like a card after a relaunch, offers it only when its own Retry stops at
the threshold again.

Terminal completion and Discard use one expected-revision transaction to write
the assistant terminal state/content, guard the frozen USER/assistant
`messages.version` values and both `deleted = 0`, record sync intent, and delete
its checkpoint. Loader reconciliation treats
a terminal assistant as authoritative over a stale checkpoint, hydrates valid
nonterminal pairs, and quarantines missing/cross-conversation/wrong-role
ownership without invoking a provider. Ephemeral turns use only the
runtime-owned in-memory analogue and cannot be promoted while preparation or
dispatch recovery remains unresolved.

If a supported provider emits a tool batch, one transaction writes ADR-063's
validated `provider_continuation_json`, sets continuation-active, bumps message
version/hash and sync intent, and deletes the dispatch checkpoint before any
tool executes. ADR-063 then becomes the only recovery owner. If both owners are
observed after corruption or an older partial implementation, the active
provider continuation wins and the stale dispatch checkpoint is removed; two
Retry/Discard surfaces are never composed.

Zero-match and one-shot-bypass sends atomically store a bounded device-local
`library_preparation` sidecar event with the USER turn. That event contains no
query or source identity and owns the persistent sent-turn disclosure. A
cancelled preparation persists neither the transient echo nor the sidecar. The
one-shot bypass never changes future policy.

**Clarified (owner decision 2026-11-29 UTC; TASK-33621.70, TASK-33621.83):**
evidence found by Automatic retrieval is not a transient input in the sense
above. It alone never makes Retry unavailable: a Retry that rebuilds the request
searches again under its new attempt, so its evidence may differ. A one-shot
bypass holds for its own turn's Retry, which does not search. Retry reads the
choice from the turn's sidecar event (a temporary chat's in-memory checkpoint
holds it) and sends nothing when the event cannot be read.

Sidecar contributions participate through an insert-only
`ConsoleTransactionWriter`, not a raw `sqlite3.Cursor`. The writer additionally
supplies `next_trajectory_sequence() -> int`, bound internally to the accepted
conversation and accepting no conversation, table, column, count, or range input.
One writer spans the complete contribution loop and is revoked afterward. Its first
allocator call reads `MAX(seq)` through the private cursor inside the same
`BEGIN IMMEDIATE`; subsequent calls allocate consecutive values across all
contributions. Missing rows start at `1`; corrupt, negative, or SQLite 64-bit-limit
maxima fail closed. Rollback creates no durable reservation, so a later transaction
derives from committed state.

The persistence owner keeps the cursor private and supplies only the exact grammar
`INSERT INTO simple_table (simple_column, ...) VALUES (?, ...)`, with one VALUES
row, unquoted/unqualified ASCII identifiers, and equal non-zero column, placeholder, and
tuple arity; batch writes require at least one same-arity tuple. Conflict
modifiers/clauses, literal or comment pseudo-placeholders, INSERT...SELECT,
RETURNING, multiple VALUES rows, and extra clauses are outside the capability. It
also exposes no connection, authorizer, transaction/savepoint or ATTACH/DETACH
control, commit/rollback, connection factory, or publication/session state.
Contribution exceptions propagate through the same caller-owned `BEGIN IMMEDIATE`
transaction. This is a public API capability boundary for trusted in-process
components, not a claim that Python code is a hostile-code sandbox.

Assistant Library use is reviewable but is not evidence staging. Capture a
bounded `library_activity` event in the existing device-local
`message_trajectory_metadata` sidecar at the built-in Library provider result
seam before result truncation or delivery to the model. Anchor it to the
durable turn opener and identify attempt/run, primary or subagent actor,
provider identity, Direct/RAG mode, operation, status, result count, and
bounded source references. Store only a bounded query preview, opaque IDs,
bounded titles, and scrubbed errors—never source bodies, excerpts, local
paths, credentials, or unbounded tool output.

The app/store-owned in-memory activity sink must accept the record before a
Library result is released to the model; failure to capture withholds the
result. Durable persistence may retry after the model-visible step. A failed
write remains in the store-owned buffer across navigation with an explicit
“not saved in this session” warning and a final bounded flush on close,
promotion, or shutdown. Process crash may lose an unsaved event. This provides
trustworthy ordinary review without claiming audit-grade availability coupling.

`library_activity` is an event about its anchor, not the anchor message's own
trajectory row. The generic trajectory projection must explicitly exclude it
from message-row ownership and ordinary tool nesting so it cannot displace
timing or appear twice. A separate pure projection supplies the Console's
Selected turn Inspector group. It never enters Sources, staged context,
prompts, provider history, or the next send. Default trajectory export redacts
its query and source-reference details; full export remains an explicit user
opt-in under ADR-313.

Device-local means never synchronized automatically, not a promise that
explicit trajectory export cannot copy bounded/redacted data out of the device.
Soft deletion and synchronized tombstones retain policy and sidecars in an
inert state so restore resumes the same local authority. Only permanent local
deletion cascades them.

The always-visible Console status uses one fixed-order two-axis chip:
`Library · Auto {off|on} · Agent {blocked|allowed}`. Runtime readiness and
provider destination are separate expanded details, not additional chip axes.
The chip opens a Library Access policy modal with explicit Save/Cancel and
revision-conflict handling. Manual Search Library uses a separate search
surface, prefilled directly from the composer and labeled so its source
filters apply to that search only. Staged/cited evidence and assistant
activity are separate review concepts; activity belongs under a Selected turn
Inspector group rather than in Sources.

## Context

Console currently exposes three ways to consult a user's Library but presents
them as one loosely named RAG feature. A user can run Search Library, a global
`rag_auto_retrieve_on_send` switch can retrieve before every text send, and an
agent can receive either ADR-298 Direct tools or the RAG fallback whenever the
agent runtime is active. The current status chip reports whether evidence is
staged, not who is authorized to retrieve it.

The inherited PR proposed one Off/Manual/Auto mode in synced
`conversations.metadata` and interpreted `direct_library_tools=false` as no
assistant access. That model conflates the user, application, and assistant;
it cannot express automatic retrieval with an assistant blocked, or manual
only with an assistant allowed. It also contradicts ADR-298, where `false`
selects RAG rather than disabling the provider.

This decision changes storage and migration, sync ownership, assistant
permission and runtime composition, per-turn configuration, data minimization,
and long-lived Console disclosure. A new ADR is required rather than editing
accepted ADR-003, ADR-298, ADR-300, ADR-066, or ADR-313 in place.

## Alternatives Considered

| Option | Why rejected |
| --- | --- |
| One Off/Manual/Auto conversation mode | It merges automatic retrieval and assistant authorization and cannot represent the four required policy combinations. Manual search also remains available in every state, so “Manual” is not an exclusive mode. |
| Store policy in `conversations.metadata` | That metadata participates in sync and import, spreading a device's local model-access decision to other devices and reusing a corruption-prone merge seam for a privacy control. |
| Let a missing row inherit current global settings | A synced/imported or unreadable conversation could silently acquire Library access because of unrelated device defaults. Missing authority must fail closed. |
| Create pending rows in migration and read config later | A crash or competing process could change which value is preserved. Supplying one sanitized seed to the schema transaction makes the upgrade deterministic. |
| Enter `BEGIN IMMEDIATE` inside a nested v44 migration step | The existing outer deferred transaction has already read the version and cannot be safely upgraded under competing openers. The migration runner must acquire the write lock before that first read. |
| Trust a session's cached policy at execution | Another tab or process could revoke access while the stale holder continued to expose Library tools. Durable execution-time re-read provides a clear linearization point. |
| Classify egress from provider name/API-key presence | Custom endpoints and provider fallbacks make those signals unreliable. Only the gateway-resolved credential-free endpoint can support conservative classification. |
| Interpret `direct_library_tools=false` as disabled | ADR-298 defines it as the RAG fallback selector; changing that meaning would break existing Settings, tests, and user expectations. |
| Reserve only names advertised in the current mode | A Skill or MCP tool could occupy a dormant built-in name, then shadow or break the trusted provider when policy or selector changes. |
| Add `library` to the temporary-session audited-source whitelist | A future write tool or source-spoofing provider would become eligible automatically. Temporary execution instead requires the authenticated built-in provider and exact audited name. |
| Keep retrieval pause state in the mounted Screen | Navigation, shutdown, and queued background work could orphan a claim or lose staged state. Store ownership plus compare-and-set transitions makes recovery lifecycle-safe. |
| Publish first-persistence ID/title before commit | A rolled-back SQLite transaction could leave the session pointing at a nonexistent conversation or carrying a title for a send that never happened. Publication is a post-commit effect. |
| Create the assistant/recovery owner after USER commit | A crash between those writes would leave an accepted USER with no durable owner capable of recovery. The assistant placeholder and dispatch checkpoint belong in the same transaction. |
| Pass the raw SQLite cursor to a generic contribution and try to police it with a temporary authorizer | The supplied cursor exposes its connection and authorizer mutator, so a contribution can clear the guard and commit irreversibly before a postcondition runs. An insert-only writer capability keeps transaction control out of the public contribution API. |
| Store dispatch recovery in `message_trajectory_metadata` | That event ledger has no checkpoint revision column and ADR-313 exports its rows. A dedicated temporary table gives CAS, atomic settlement, and explicit non-export ownership. |
| Update the terminal assistant and delete its checkpoint separately | A crash could hydrate Retry anyway beside a completed response or lose a Discard halfway through. One expected-revision settlement transaction makes the pair indivisible. |
| Keep assistant generation state in memory while syncing the empty owner | Another device or export would receive a blank checkpoint-free assistant. A closed message field makes unresolved and empty-terminal rows inert and truthful across every projection. |
| Keep dispatch recovery beside an ADR-063 continuation | Two recovery owners could replay the provider request or its tool batch. The tool-batch transaction must hand ownership to ADR-063 before tools execute. |
| Let assistant activity appear in Sources | Sources govern evidence staged/sent/cited by the application. Agent tool reads are historical activity and must not be staged into a later prompt or misrepresented as cited evidence. |
| Add a second Library-activity table | The existing device-local sidecar already owns turn-attributed event metadata and supports new unconstrained event kinds; another ledger would duplicate sequencing, ownership, export, and deletion rules. |
| Infer activity by parsing tool-marker text or provider capture | Tool markers are deliberately lossy/session-only and provider captures occur after transformations; neither is an authoritative minimized local event. |
| Store complete Library tool results for review | Full Notes, Media, Conversations, Prompts, Skills, or Collections would duplicate private bodies, increase local retention, and make review/export a larger privacy surface. |
| Make activity persistence a hard prerequisite for the entire model turn | This would provide audit-grade coupling at the cost of failing useful turns for a local review-sidecar outage. Capture-before-release plus visible persistence failure is the proportional boundary. |
| Let automatic retrieval inherit manual source filters | A one-off manual filter would silently change future sends. Fixed Notes/Media/Conversations behavior is predictable and matches the bounded RAG provider. |
| Proceed automatically after retrieval failure | A user who selected Automatic has asked for Library preparation; silently dispatching without it makes the control untruthful. A one-shot, explicit bypass preserves agency without changing policy. |

## Consequences

### Benefits

- Users can independently control what the application does before a send and
  what the assistant may initiate during a turn.
- New or unreadable local policy fails closed without removing manual user
  access to Search Library.
- Existing conversations retain their effective behavior once, while later
  global changes cannot rewrite them.
- ADR-298's Direct/RAG capability distinction stays intact behind an explicit
  authorization gate.
- Assistant Library reads are attributable and reviewable without becoming
  prompt context or a second copy of Library content.
- The fixed chip grammar and separate policy/search surfaces make authority
  visible without turning the status strip into a workflow form.

### Accepted trade-offs

- The main conversation database gains a device-local policy table and a
  sanitized migration seed for the policy step; production database openers
  must pass it. **Amended by TASK-21441:** the seed is no longer *required*.
  Making it mandatory meant `CharactersRAGDB` could not upgrade a pre-existing
  database at all unless the caller could read the user's configuration, which
  is a property only the TUI has -- an installed distribution's non-TUI
  consumer could not open the database, and the packaging migration test caught
  it. An absent seed now defaults to automatic retrieval off, which is both
  `config.load_console_library_migration_seed`'s own fallback for a missing key
  and what a fresh database has always received, so the trade-off's intent
  (deterministic, config-read-free migration; no guessing) is preserved while
  the database stays self-migrating. A wrong-typed seed still rolls the whole
  migration back rather than guessing.
- Existing conversations are intentionally backfilled to Allowed and their
  current automatic default, so privacy-tight defaults apply prospectively
  rather than silently changing established behavior. **Amended by
  TASK-22225:** the backfill covers LIVE conversations only. Seeding
  soft-deleted ones bought nothing the stated intent needs -- a tombstone has
  no established behavior to preserve, because `ConsoleLibraryPolicy
  Repository` joins `conversations` and fail-closes on `deleted`, both writers
  refuse a deleted conversation, and the durable-turn commit raises before it
  reads policy -- while costing one insert per tombstone inside the boot
  version-bump transaction and storing device policy for conversations the
  user deleted, permanently. The seed now excludes them and a v49 -> v50 step
  removes the rows already written, so a profile that upgraded before the fix
  and one that upgrades after it hold the same policy rows.
- Global policy defaults apply only at local session creation, which means two
  devices may intentionally hold different policy for the same synced
  conversation.
- Failing closed can make an existing conversation temporarily behave more
  restrictively when its policy cannot be read.
- The activity record is sufficient for ordinary review but not a complete
  audit log and not a retained copy of the model's full tool result.
- The auto-retrieval pause adds latency and an explicit decision on failure;
  users can bypass it once without weakening future turns.
- Accepted durable sends briefly retain a row in the device-local operational
  dispatch-checkpoint table; this bounded state is required to recover
  post-commit failures without persisting a complete provider request.
- Message sync/export gains a closed assistant-generation state so another
  device can render unresolved owners inertly without receiving local recovery
  authority.
- Trajectory projection/export redaction must understand `library_activity`
  and `library_preparation` even though no sidecar schema migration is required
  for either event kind.

## Rollback

- Disable policy editing and automatic retrieval while continuing to read
  stored rows as Never/Blocked; do not reinterpret them through globals.
- Omit the built-in Library provider if policy or activity capture is
  unavailable.
- Retain the v45 column/tables and sidecar events during rollback; do not
  down-migrate or copy device-local state into synchronized metadata. Keep the
  checkpoint loader, ADR-063 precedence handoff, inert remote projection, and
  atomic Discard drain available until no dispatch checkpoints remain; a build
  without that drain must refuse v45 writes.
- The manual Search Library action remains available throughout rollback.

## Links

- [TASK-19900](../tasks/task-19900%20-%20Make-Console-Library-controls-explicit-per-conversation.md)
- [Design specification](../../Docs/superpowers/specs/2026-08-22-console-library-controls-design.md)
- [ADR-003: Settings Library/RAG Defaults Boundary](003-settings-library-rag-defaults.md)
- [ADR-024: Canonical RAG Citation Provenance](024-rag-citation-provenance-and-source-resolution.md)
- [ADR-298: Direct Local Library Tool Boundary](298-local-library-agent-tool-boundary.md)
- [ADR-299: TUI Keybinding and Footer-Hint Conventions](299-tui-keybinding-and-footer-hint-conventions.md)
- [ADR-300: Local Agent Tool Permission Boundary](300-local-agent-tool-permission-boundary.md)
- [ADR-033: Application Session State Ownership](033-application-session-state-ownership.md)
- [ADR-052: Console Conversation Memory and Compaction Policy](052-console-conversation-memory-and-compaction-policy.md)
- [ADR-063: Hosted Provider Wire and Durable Tool Continuation](063-hosted-provider-wire-and-durable-tool-continuation.md)
- [ADR-066: Console Trajectory View](066-console-trajectory-view-and-trace-metadata.md)
- [ADR-313: Trajectory Export Format](313-trajectory-export-format.md)
