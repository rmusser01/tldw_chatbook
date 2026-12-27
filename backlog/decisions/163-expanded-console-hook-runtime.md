# ADR-163: Expanded Console hook runtime

Status: Accepted (2026-09-15) — written specification reviewed; implementation pending.
Date: 2026-09-15
Related Task: [TASK-32645](../tasks/task-32645%20-%20Design-managed-plugins-and-expanded-hook-runtime.md)
Supersedes: N/A; explicitly extends ADR-345's v1 scope while preserving legacy behavior.
Companion: [ADR-162](162-managed-agent-plugins.md)

## Decision

Task 8D2B2a qualification: app-bound plugin hook preparation has its own original
finite native custody before engine creation. Existing PluginService callbacks
perform real admission, so they and their exact NativeHooks host handoff must
return before release even after cancellation or shutdown. The captured selected
maximum is metadata; it neither grants permission nor substitutes for those
callbacks. PluginRuntimeOwner keeps its separate persistent infrastructure
ownership. This preparation-only stage does not qualify planned v2 handler,
nested MCP, host-effect or SessionEnd custody; those remain Task 8D2B2b.

Extend the shared Console hook runtime with versioned events and structured
effects, including input proposals, narrowing child constraints, MCP-backed
handlers and bounded scheduler continuations. Preserve Chatbook's permission
authority, legacy hook behavior and explicit lifecycle ownership.

## Context

[ADR-345](345-console-run-hooks.md) provides six user-configured argv-command
events with deny-only permission effects and bounded execution. Plugin
interoperability benefits from additional session, subagent, compaction,
failure and interruption events. The user approved extending these hooks
as a shared foundation rather than keeping vendor hooks inert.

The expansion must not convert a hook response into permission bypass, recursively
invoke itself, block cancellation, or attach late output to another conversation.
Package discovery and shared execution need separate module boundaries.

## Contracts

1. Keep legacy user [[hooks.hook]] interpretation. Add explicit v2 handlers and
   a closed native plugin hook file. Do not infer a new protocol from stdout.
2. Add SessionStart/End, SubagentStart, PostToolUseFailure, PreCompact/PostCompact
   and Interrupt. Event boundaries belong to actual host runtime operations.
   Tab focus is not a session boundary.
3. A live hook session is tied to conversation/workspace and an immutable active
   hook set. Idle configuration replacement starts a new set explicitly;
   required initialization precedes dependent capability admission. Reserve a
   provisional session/run under normal authority and budgets; MCP initialization
   needs already-connected, independently eligible dependencies and rejects
   cycles. Failed initialization publishes no dependent capabilities or root Stop.
4. Hooks may deny, add bounded untrusted context, propose complete tool inputs,
   narrow child limits or request continuation only where the event allows it.
   Unknown/undeclared effects do not become authority. Explicit required and
   require_context fields distinguish successful completion from mandatory
   nonempty context, including standalone user handlers. Dependency edges retain
   their narrower scope; explicit required handlers control their owning event.
   Required post-events establish pending admission checkpoints before completion
   consumers can start the next model step or normal settlement. Validated effects
   and checkpoint release commit together; failure preserves settled results and
   blocks subsequent input/use. Disabling hooks cannot erase active requirements;
   required teardown, approval-observation and Stop dependencies are invalid.
5. Run input transformers in deterministic order, validate each proposal, freeze
   final arguments, run non-transforming validators and remaining optional context
   handlers, then perform full existing permission review. Mixed transform/deny
   handlers run once in the transformation phase and cannot establish a guard
   guarantee about final arguments. Required final constraints use distinct qualified
   guards; effect-free optional observers use their bounded queue. Fresh dispatch
   checks bind approval to the actual call.
6. MCP hooks use ordinary tool schemas, profiles, approval and cancellation.
   Causal-cycle detection never silently skips required guards. Observation of
   an approval cannot recursively create another approval request. Retain typed
   MCP results and reject tool/transport errors before interpreting effects;
   normalize only qualified structured, single-text or empty-success forms.
   Conflicting representations, unsupported shapes and overflow cannot become
   pass decisions or merged effects.
7. Stop continuation is one deduplicated scheduler proposal with chain/time
   limits and inherited budgets. User work, cancellation, revocation and update
   draining prevent stale automatic follow-up.
8. Seal the affected live installation/workspace/run scope and begin host
   cancellation before waiting for durable writes or trust unlock. Suppress
   affected plugin cleanup callbacks and stale checkpoint results immediately;
   persistence failure cannot reopen live admission or claim durable disable.
   Workspace disable preserves other scopes' authorized hooks and approvals;
   shared MCP requests retain scope ownership and cannot kill another authorized
   user's transport. Host cleanup owns process reaping, counted unresolved
   resources and surviving-child recovery, without claiming sandbox containment.
   File/data deletion follows ADR-162's durable fence and confirmed drain rules.
9. V2 has explicit input/output/time/concurrency/context limits and safe
   metadata-only ordinary diagnostics. Legacy output/logging remains its named
   contract; plugins are never silently placed into legacy raw-output logging.
   Per-runtime and application-wide v2 admission limits include provisional,
   child, late and cleanup work, with fair queues and counted surviving children.
   The teardown notification deadline and subsequent host-reaping allowance
   are distinct; neither delays immediate cancellation/admission sealing.
10. Runtime interfaces consume owned definitions and authority validators;
    they do not depend on marketplace discovery. Adapters qualify complete
    event/matcher/payload/output behavior and report stricter adaptations.
11. V2 definitions have a closed host-owned event projection and closed nested
    effect shapes. A resolved active dependency is supplied to phase selection
    by the host, not authored in a handler. Transformation takes precedence over
    validation, context and observation. A strict bounded raw JSON gate retains
    duplicate-key evidence for command/text results; already decoded objects
    receive shape validation only. Matcher availability comes from qualified
    producer identities, never names or untrusted result properties. Child cap
    proposals are intersected with current child authority by the accepting
    owner; zero denotes unlimited only for the specified token, tool-result and
    tool-call caps. PreCompact turn-lifetime context belongs to its pending
   compaction candidate and is discarded if that candidate aborts.
12. Whole-batch v2 rejection retains bounded event/scope metadata so invalid
    selected guards and explicit requirements cannot vanish. Invalid optional
    context remains optional: `require_context` checks accepted output, not
    failure scope. Unresolved malformed declarations refuse their v2 definition
    set's activation; they do not create a blanket requirement on unrelated
    legacy/user work. Active dependency state stays with the host owner.

## Alternatives considered

| Alternative | Why rejected |
| --- | --- |
| Keep six events and reject all richer hooks | Misses the approved shared functionality and useful interop. |
| Treat vendor event names as direct aliases | Session timing, payloads, failures and output effects differ. |
| Permit hook allow to bypass permission review | Violates the existing permission floor and turns imported code into policy authority. |
| Execute vendor command strings through an implicit shell | Adds quoting/substitution execution without a reviewed argv contract. |
| Suppress all hooks for hook-origin MCP calls | Avoids recursion by bypassing required guards. |
| Run Stop follow-ups recursively | Loses scheduler ownership, user priority, deduplication and budgets. |
| Rewrite legacy config semantics | Breaks existing user hooks to introduce optional new functionality. |

## Consequences

- The companion spec defines an event/effect/failure matrix and exact budgets.
- Direct MCP transport and permission integration precede MCP-backed hooks.
- Vendor compatibility remains qualified per handler; prompt/agent handlers,
  editor-only events and permission-bypass semantics remain unsupported.
- Tests need real runtime entries, positive controls, causal-cycle cases and
  process-death evidence on each supported platform.
- ADR-345 remains the authoritative legacy contract. This ADR
  extends its previously deferred scope; it does not rewrite its historical
  behavior or automatically enable new hooks.

## Links

- [Expanded hook runtime design](../../Docs/superpowers/specs/2026-09-15-expanded-hook-runtime-design.md)
- [Managed plugins design](../../Docs/superpowers/specs/2026-09-15-managed-plugins-design.md)
- [Hook implementation plan](../../Docs/superpowers/plans/2026-09-15-expanded-hooks.md)

## H2 execution seam (TASK-32677, 2026-09-16)

One `HookBudgetOwner`, created lazily on the running Console application loop,
serves every immutable v2 engine from `ConsoleRuntime.ensure_hooks_v2`. Its
thread-safe reservations retain queued, active and suspended lifetimes;
`HookTicket.suspend()` frees only execution capacity and `acquire()` rejoins the
fair queue. Observations have separate pending and active counts. No per-call
loop or plugin import is introduced.

`HookEngine.begin_event(event)` issues a read-only execution handle with engine-controlled private accounting, the
original 180-second wall deadline and cumulative 60-second active allowance.
`fire_handler_async(scope, handler_id, event)` and agent-thread `fire_handler`
execute only an engine-owned definition with the same top-level event identity.
H3 may change validated event data between invocations; it owns transformer
ordering, argument validation, final permission review and atomic checkpoint/
effect acceptance. Closing the scope irreversibly forbids reuse. Public construction, transfer and
state reassignment are refused without retaining a new application registry. `fire` rejects calls from its owner loop; async producers
use `fire_async`. `from_config` preserves the master switch and H1's scoped
invalid-admission records rather than activating part of an invalid batch.

`begin_close()` synchronously seals ordinary engine admission and fixes the
teardown deadline once. `fire_teardown_async`/`notify_teardown` accept only
still-authorized Interrupt/SessionEnd during that window; `close()` closes this
last admission seam and shields its retained drain. Per-run Interrupt does not
require closing a session engine. H4/H5 own actual event publication and per-run
cancellation; an unrelated authorized runtime keeps its application allowance.
Console disposal retains cleanup through cancelled callers, permits teardown
until the fixed seal-plus-three deadline, then joins through seal-plus-eight.
An unresolved owner keeps the disposed runtime attached rather than being
mistaken for quiescence. Exact session closure also retains its fleet/wake
fences while that session engine has unresolved delivery or process custody;
a bounded close return alone cannot release them.

The plugin-independent `HookProcessOwner` reserve/publish/settle protocol is
adapted by plugin composition to F8's exact-root owner: all roots and dirty
checkpoint custody precede launch. Pending launch tasks, actual transports,
terminal callbacks and execution tickets remain owned across cancelled waiters
and late publication. PID metadata alone is not restart identity; the adapter
must record its platform-qualified identity. Only actual direct-child reap and
absence of its POSIX group permit terminal settlement here. Signal attempts,
pipe EOF and callback completion do not. A failed owner settlement retains the
record and counters for explicit reconciliation. Darwin local process groups
are qualified by controlled children; deliberately escaped descendants and
Windows tree-terminal proof remain outside this qualification. R47 refuses
Windows v2 commands with `unsupported_platform` before launch, root reservation
or environment access; no execution/lifetime ticket leaks. Linux POSIX qualification was initially deferred. Legacy hooks are unchanged.

**Linux qualification, 2026-10-28 (TASK-37204):** Ubuntu 24.04 / Python 3.12.15
ran the complete command-execution and tool-pipeline controls together with
native/fenced schema recovery, working-set replacement and skill gates: 142
passed, zero failures/errors/skips (59.68s). The [run and retained JUnit artifact](https://github.com/rmusser01/tldw_chatbook/actions/runs/40742429112)
identify implementation head `5157f909ac`. This qualifies those controlled Linux
paths, preserving the process-group/escaped-descendant limits above; it does not
establish the reporting user's exact Fedora configuration or live-model behavior.

Authority callback exceptions become fixed `authority_check_failed` outcomes at
admission and final acceptance. Dependency metadata failures become
`dependency_check_failed` and retain conservative dependency-required state;
this does not promote a dependency-only requirement into an owning-event veto.
Explicit/event-control requiredness remains intact. Cancellation propagates
through the retained cleanup path, never as a secret-bearing error message.

### H3 dependency admission and dispatch provenance (R48–R49)

Use host-resolved qualified handler IDs when checking dependent input readiness;
keep dependency-only failure separate from owning-event requirements. Empty means
positively independent, while unknown mapping refuses. Normal terminal admission
joins all pending required postevents before applying their failure scopes. I1
supplies admitted graph-to-handler mapping; Hooks does not own another graph.

Carry optional host `ToolResult.dispatch_state` (`not_started`, `settled`,
`uncertain`) from actual dispatch owners to H3's common result boundary. This
resolves existing ambiguous timeout/cancelled outcomes without inspecting prose.
Not-started gates emit no tool postevent; uncertain completion cannot establish a
known execution failure or authorize replay. Preserve permission owners, exact
approval identity, resource ownership and legacy observational callbacks.

R50 extends the existing live context carrier with separate hook origins and a
host-neutral mixed send-budget check. This preserves existing whole-block copy
and transformation behavior without a second carrier or fake package identity.
Hook blocks use hook limits even when genuinely package-attributed; linked dual
provenance is charged once. Required acceptance includes the whole rendered
contribution before checkpoint release, and final model transport validates the
actual combined send before stripping live sidecars.

H3 R51 uses the installed jsonschema validator with an explicit empty
`referencing.Registry()` so embedded refs resolve and missing external/file refs
refuse without retrieval. Diagnostics contain fixed metadata only. A schema is
not network/filesystem authority; future remote-schema adapters must provide
reviewed local resources, not discard constraints or enable automatic fetches.

H3 retains the original issued event scope across the legacy final guard:
transforms/final validators precede that guard, optional context/observations
follow its acceptance, and ordinary permission review remains authoritative.
The catalog snapshot and exact argument bytes are rechecked after existing
argument repair. Owned call objects and exact host reconstruction bindings keep
repeated/missing model call IDs independent. Idempotent post requirements precede
all service completion consumers (including definitive and inline-skill callbacks)
and common publication. Terminal settlement joins all pending required events
before reporting an existing scoped failure. H4/H5 use the shared context carrier;
I1 supplies the actual dependency selector and genuine package attribution.

R52 promotes jsonschema into core (`>=4.26,<5`) and declares the direct referencing
runtime dependency (`>=0.37,<1`), matching qualified installed APIs. Development
extras cannot supply a production validation boundary implicitly. The dev-only
duplicate is removed; unrelated pins/extras stay unchanged. Built-wheel metadata
and isolated offline imports qualify packaging against available dependency files;
fresh complete dependency resolution remains I7 distribution qualification.


## Current-dev integration: standalone v2 consent (TASK-32679)

The Console next-Send review and canonical F9 Hooks settings include standalone
`hooks.handler` v2 definitions as well as legacy `hooks.hook` entries. V2 consent
uses the existing app-owned HookPermissions store and grant epochs; its fingerprint
covers the complete normalized closed-schema definition, including event, effects,
arguments, environment, matcher, required policy and timeout. Legacy fingerprints
and grants remain unchanged. A rejected v2 batch stays visible and cannot be
approved or partially activated. V2 definitions have the schema's master switch,
without inventing a per-handler enable field.

Runtime admission reads the canonical saved configuration, rather than an app's
possibly stale dictionary. Configured v2 engines capture exact grants. The existing
permission owner serializes actual subprocess creation against config/consent
changes; revocation and changed definitions fence staged effects and queued work.
Host-injected engines retain their explicit authority resolver and never become
standalone config grants. Lifecycle session replacement remains idle-only.


### H4 clarification: session, provisional and manual owners

Automatic compaction precedes AgentService run construction, while explicit
manual summarization has no root agent run. One runtime-session checkpoint
coordinator therefore carries explicit host-owned subordinate scopes and is
shared with the tool pipeline. This preserves atomic currentness/context/input
admission without inventing durable runs or a competing gate. Manual operations
may lazily initialize the session only after actual validation, authority and
capacity admission; previews/focus do not, and manual operations never arm root
Stop. Required PostCompact is installed at actual successful memory commit and
fences relevant next input while preserving that commit.

Manual PostCompact context uses one bounded exact-memory handoff owned by the
still-live session: accept before manual completion, bind and consume once at
the first matching accepted turn, then apply turn lifetime. Capture session,
workspace, immutable hook set, branch and committed memory identity/revision.
Invalid submissions, stale/late output, cancellation or ownership changes cannot
consume or retarget it. Required failures remain fences; dropped material never
counts as delivered. The alternative of putting synthetic AgentRuns IDs on
manual actions misrepresents the existing runtime, while independent session and
run gates would lose atomic effect acceptance. A general cross-run context queue
is not introduced.

Actual H4 producers also extend the closed event projection with inherited child
task/tool IDs/budget caps/model/provider, pending auxiliary compaction
candidate/reason, and committed memory ID/prefix digest/reason. These are bounded
descriptive data, not permission or model-replacement effects. Local visual
projection alone has no committed-memory PostCompact boundary.


H4 closed scope IDs remain as identifier-only anti-rebind tombstones for their
hook-session owner's lifetime. Context bodies, delivery maps, parent/currentness
mappings and settled checkpoint state retire with their scope; pending cleanup
retains its original bounded custody. The tombstones do not cross sessions and
are never a durable or global registry. Their metadata grows with the number of
closed scopes in a long-lived session; this is not a constant-memory guarantee.
This preserves rejection of stale string-ID reuse without introducing a second
owner-handle protocol. Review actual lifecycle disposal and retention alongside
that tradeoff.


Current-dev H4 integration publishes the transaction's exact USER parent and
assistant parent with both live accepted/recovery owners. This fixes missing
ancestry at its common publication boundary and preserves the current batched
version projection; compaction does not restore per-message database reads on
every dispatch. Configured v2 lifecycle execution uses the ADR-197 exact grant
owner described above. Worker-refreshed source/epoch checks precede execution and
result parsing; checkpoint effect publication uses the same owner's cached
fences without disk I/O or config locks on the app loop. Process creation remains
inside the existing owner transaction on a worker, with transport custody on the
app loop. V2 settings reuse the existing Advanced Config editor and review modal;
no parallel guided schema or per-handler enable switch is introduced.

### F8 saved-root lifetime handoff (2026-09-16)

ADR-162's R18/R43 amendment owns exact-root grants and the separate protected
clean/dirty checkpoint. H2/H6 and M4 register all grants before launch/access,
retain them through idle connection and pending/active/reader lifetime, and report
actual terminal evidence through PluginRuntimeOwner. Cancelled waiters and request
completion do not release a surviving writer's grant. Graceful shutdown closes
admission before drain and publishes the final clean checkpoint only after joined
ownership settlement. No additional hook cleanup owner or permission gate is added.

## H5 continuation admission and retention (TASK-32680)

The existing ConsolePromptQueueCoordinator alone chooses Stop follow-ups. A
host-issued continuation identity travels with queued custody, separately from
the existing `queued` dispatch origin: its initiator is `hook_continuation`, never
a fresh human UserPromptSubmit or child wake. It pins the accepted parent turn,
Stop event, chain start/count and inherited configuration. Only successful
accepted root settlement can issue it; retired operation/run scopes are never
rebound. Required post gates settle before transfer to the live session owner.

ChaChaNotes schema 75 adds `console_hook_continuation_receipts`, keyed uniquely
by `(parent_turn_id, stop_event_id)`. The existing acceptance transaction inserts
the receipt, user-role attributed untrusted input, assistant owner and active
dispatch checkpoint together. A duplicate rolls the competing acceptance back.
Receipt metadata names machine initiation and the parent assistant/conversation;
it contains no proposal body. Receipts survive terminal checkpoint deletion and
soft deletion, and cascade only with permanent parent/conversation removal.
The active checkpoint remains the sole uncertain-dispatch recovery owner; neither
a lost response nor restart replays Stop or automatically replays model/tools.
Ephemeral conversations retain only live-process deduplication.

Each settlement admits at most one combined proposal in declaration order, with
whole-message refusal above 4 KiB and whole-combination refusal above 8 KiB.
Three admitted continuations and 120 elapsed seconds bound a host-minted chain.
Exhausted parent budgets, queued human work, veto, current authority failure,
reviewed update drain, cancellation and closure discard proposals. Machine work
is never retained behind newly arrived foreground work. New turns keep normal
provider/tool authorization, inherited budgets, and the H3 context carrier.

Interrupt observation is installed only after immediate queue/run admission
sealing, once per cancellation identity, on the shared view-independent interrupt
host. H2's one-second Interrupt and three-second SessionEnd observation windows
are separate from retained process cleanup. Revoked callbacks are suppressed;
repeated cancellation neither releases cleanup custody nor resets deadlines, and
no hook can veto cleanup. The schema resource is
`tldw_chatbook/DB/migrations/chachanotes_v74_to_v75_hook_continuation_receipts.sql`;
its migration test is `Tests/DB/test_chachanotes_v75_hook_continuation_receipts_migration.py`.


### H5 admission point across the database worker (R56)

A coordinator-issued, body-free one-use gate is written through the existing
`ConsoleTransactionContribution` seam after messages/checkpoint/receipt insertion
and before transaction commit. Admitted human work and Stop synchronously
invalidate pending gates. Invalidation first rolls the entire transaction back;
consumption first establishes admission and later human work follows the normal
queue. Consumption never proves a commit and is never reset after failure or
uncertainty; the existing checkpoint/receipt owns reconciliation without replay.
The short gate lock covers only pending/invalidation/consumption. Authority,
reviewed plugin drain and deadline checks run outside it; no SQL, callbacks,
cleanup or event-loop waits occur under it. Its canonical fingerprint contains
only host-issued gate/session/entry/parent/Stop lineage. Ephemeral acceptance
consumes the same gate without claiming restart durability. Exact claimed-entry
cleanup releases live captures. The repository Library-policy validator remains
unchanged; the first-save continuation handoff accepts only identical full policy
values changing from new_session/no revision to the accepted durable revision 1.

The 120-second clock begins at the accepted root, and actual remaining AgentService
budgets include time spent waiting for Stop and queue admission. Event envelopes
use the existing `continuation` initiator; persisted custody/receipts use
`hook_continuation`, and scheduled roots retain `scheduled`. Hook messages carry
H3 hook attribution without invented package installation origins; the host's
untrusted-input label is separate from each contributed message's byte count.

A typed admission refusal permits only synchronous cleanup of the exact owned
preparation and transient echo. The coordinator acknowledges only that verified
cleanup epoch; unrelated context changes preserve the normal pause. Other errors
and uncertain acceptance retain ordinary recovery. User Stop seals its affected
turn and emits Interrupt once; SessionEnd belongs to graceful session disposal.
A later ordinary authorized turn can use the same session without reopening the
cancelled turn's admission.

## H5 pending Stop cancellation ownership (R57)

The accepted parent's original provider cancellation Event may be retained by the
existing queue coordinator only for that exact session, assistant and turn while
its Stop settlement is pending. Bind it while the accepted parent is still known;
provider-map removal does not revoke the coordinator's pending-settlement custody.
Retire the reference when that settlement finishes. No synthetic cancellation
identity, retired-scope rebind or later-turn borrowing is permitted.

User Stop first seals admission for that parent, sets its original Event and
notifies the shared interrupt host once for the exact parent. A child task owned
by that settlement runs only its Stop fire_async call. Cancel and join that child
through the existing per-event cancellation path: fire_handler_async stops the
delivery, closes that event execution and retains the delivery/process cleanup
owner until actual terminal proof. Never cancel the encompassing queue/root drain,
close the session or emit SessionEnd for this operation. Suppress CancelledError
only when this exact settlement's recorded user seal caused the child cancellation;
unrelated cancellation propagates. Repeated Stop neither resets deadlines nor
releases unresolved cleanup. Existing Interrupt observation and cleanup bounds
remain unchanged. A fresh authorized turn on the live session remains usable.

The composer exposes this pending Stop availability separately from generation
activity. Expanded and collapsed Stop remain reachable while the hook is pending;
Redirect and the Generating indicator still require an actual active generation.

## Typed MCP transport evidence and shared execution (R58)

The external MCP typed entry runs through the existing local and unified control
services, preserving their governance, timeout, cancellation and single audit
owner. The legacy entry retains its explicit display projection. The five public
`MCPToolResult` fields carry protocol content, structured content, strict error
status, metadata and a separate sanitized transport failure. Private host evidence
retains the bounded, immutable original UTF-8 result-value bytes, duplicate-key
validation and dispatch state. This is the result span, including unknown members
and internal whitespace, not the JSON-RPC envelope or a reserialization. Existing
frame/result/depth limits remain independent of the hook result cap.

Decoded mappings/models without original transport evidence remain unqualified
for hook effects. Remote members cannot populate host evidence. Nested mutable
fields or model copies cannot borrow qualification for changed effects; hook
normalization derives its effects from the immutable qualified bytes or verifies
exact agreement first. In-process built-in application mappings retain their
legacy contract; they are not silently reinterpreted as wire protocol results.

One per-call host observation may carry dispatch truth across cancelled awaits:
not_started before proven dispatch, uncertain immediately before the actual write
attempt, settled on a validated matching terminal protocol response. Invalid or
lost responses and after-write cancellation retain uncertainty. An unacknowledged
bridge-future cancellation is not proof that dispatch never occurred or cannot
still occur. This observation owns no authority, process, lease or timeout. No
uncertain result authorizes replay or late effects. Audit receives the explicit
display projection and records tool-declared/transport failure honestly.

M1 implements R58 with `call_tool_result`, `execute_external_tool_result` and
`execute_hub_tool_result` through the existing owners. The raw reader retains
exact result spans for single/batch responses; the frozen result's private
mutation check stores a 32-byte SHA-256 rather than a second full encoded copy.
`MCPDispatchObservation` is carried through the existing await chain and has no
resource or permission ownership. The ordinary provider formats only after
classifying typed errors and preserving host dispatch state. Builtin and legacy
adapter mappings remain unqualified. H6 must cap and interpret qualified original
bytes and reject unqualified mappings; M2 must qualify its own HTTP raw decoder,
framing and dispatch evidence before using this contract.

The same host observation classifies the existing builtin delegate await after
its governance gates, without reinterpreting its mapping as MCP wire data.
Unobserved legacy-session failures remain uncertain rather than claiming a
pre-dispatch refusal.


### Bounded MCP bridge audit publication (R59)

The provider and existing unified execution service share one host-owned,
per-invocation atomic audit publication claim. A bridge Future timeout or
cancellation cannot establish that service audit did not start, nor prove a
possibly dispatched operation was blocked. Claim before attempted publication;
keep claim/capacity locks out of audit I/O and preserve sanitized uncertainty.

The unified service may perform bridge-fallback metadata publication on at most
one in-flight daemon thread per service, with no waiting queue and no caller
join. This covers failed submissions even when the target loop is closed, while
keeping provider completion bounded. It adds no execution/permission owner or
durable schema and retains no tool arguments/results. Saturation or thread-start/
write failure may lose a best-effort row; it cannot permit a duplicate publication,
change execution authority, infer remote completion or authorize replay. An
unscheduled fallback does not consume an otherwise available service publication.
Capacity remains held until the actual writer exits. A stalled filesystem write
may retain that one daemon writer and metadata until it returns or process exit.

### R70 — Actual provisional MCP admission

H6 builds its private prospective MCP invocation view through the real validated Console admission path before SessionStart, using the resolved configuration and existing workspace/parent, registry and reservation owners. Host injection is an extension seam; the normal caller must supply the context. The view remains unadvertised and grants no temporary permission or accepted root turn. Missing native dependency declarations remain unavailable until I1 supplies the graph. Later invocations use the actual AgentService run context and existing ToolHookRun guards and post-event settlement.

Initialization uses only independently eligible, already-connected capabilities. Enforce this narrowing at the actual standalone and owned connection/dispatch boundaries so an intervening disconnect refuses instead of reconnecting. Preserve exact current authority, request provenance and lifetime ownership during approval/nested suspension. A cancelled reacquisition waiter cannot release a lifetime ticket for unresolved work. This adds a narrow preparation interface and may add preparation work; it does not add a second permission, budget or lifecycle runtime.

### R71 — Internal hook operations and outer barriers

An MCP operation performing a hook uses a scoped operation checkpoint in the existing shared store. It retains an exact live parent and queries actual parent/ancestor pending and failed requirements for the tool's declared dependencies, including owning-event requirement IDs. Unknown mappings refuse. It runs ordinary tool guards and joins its own required post events before returning.

The outer event's generic next-input and terminal barriers remain installed on that outer owner; they cannot block the internal work needed to complete the same event. They still prevent normal input/settlement until all required outer work, including sibling post events, settles. A fresh unrelated checkpoint or an empty dependency list cannot manufacture readiness. Parent closure/revocation, static and dynamic cycles, actual resource custody and the original event budgets remain controlling. This narrow continuation query avoids self-wait while preserving dependency authority; it requires direct pending/failed ancestor, independent initializer and two-post-event controls.

### R72 — Nested MCP context and pending turn admission

An MCP call that performs a hook still runs ordinary PreToolUse/PostToolUse hooks. Their accepted context keeps its original event/handler attribution and turn lifetime even when their internal operation scope settles before the next input. Stage those contributions through the existing context/checkpoint owners until the containing event succeeds and its current authority is rechecked. Do not publish them directly into a live parent while an enclosing sibling can still deny that event; preserve the parent and sibling joins and complete per-event/shared-send limits.

During SessionStart, nested turn context belongs only to the exact pending submission that triggered initialization. Use its existing admission/lifecycle reservation and release the contribution only to that submission's accepted turn; do not create a root run early, promote it to runtime context, or transfer it to a later submission. SessionStart's own direct context keeps its documented runtime lifetime. Failed or replaced admission, enclosing denial, cancellation, revocation or closed parent discards the nested batch. Required context that cannot be delivered safely fails its controlling admission; omission cannot count as success.

For an already admitted operation, use the actual receiving input scope and the existing context carrier. Normal retirement of the nested request does not by itself retire accepted parent-bound context; parent currentness, original effect/definition authority and the containing acceptance still govern delivery. There is no second context runtime or generic cross-turn transfer. Qualify actual first-input delivery, no next-turn leak, cancelled/failed/replaced admission, sibling denial, required overflow, normal admitted nested context and unchanged direct SessionStart runtime contributions.

### R73 — Session capability views and bounded teardown

A pending submission's MCP view has the exact input lifetime defined by R72. A successful live session may also retain the same prepared registry/configuration ceiling as a private runtime view, with no input-context destination or accepted root identity. Retiring a pending binding cannot overwrite a newer binding, retain a failed admission, or transfer its turn context to the runtime view. Events with an actual run still require their exact run authority.

Seal first closes ordinary admission and starts the original teardown clock through the immediate engine cancellation fence, before entering lifecycle/checkpoint locks. Before retiring ordinary checkpoint/input scopes, the existing lifecycle/checkpoint owner may issue a narrow teardown scope from its already-prepared capability view and positively checked dependency state; ordinary scopes then close without reopening. It must retain the exact source identity/readiness provenance and refuse unknown, pending, failed or changed requirements; a closed or discarded requirement is never evidence of independence. Capturing this host state must not delay cancellation on external I/O. This is one bounded transfer within the existing owner, not a new runtime, restored closed scope, new permission or standalone empty dependency store.

Only an actual host-issued Interrupt/SessionEnd delivery can carry this scope across the seal. Its nested normal tool preparation, guards and post-event joins execute as continuations of that delivery in the same engine and retain its original notification deadline, causal limits, counters and cleanup allowance. A public event label or boolean cannot create that authority. Current tool/configuration/credential/scope permissions and already-connected checks still apply at the real dispatch and acceptance boundaries. Guards are enforced; no approval prompt, connect/reconnect, continuation turn, replay or deadline reset is introduced. A runtime-only view supplies no destination for nested turn context, so an undeliverable required contribution refuses under its ordinary controlling policy.

Retire this scope/view at the bounded notification boundary without confusing that retirement with actual request/process cleanup. Unresolved resource custody stays with its existing owners. Repeated close must neither issue new authority nor extend deadlines. Qualify actual Console close after a completed turn, preserved ordinary post-seal refusal, a denying nested guard, stale/dependency/context refusal, and real notification/cleanup timing. Best-effort omission remains correct whenever ordinary current authority or the exact original deadline no longer permits dispatch.


#### TASK-33648: saved standalone SessionEnd during host disposal

Host disposal closes ordinary Console and HookPermissions admission immediately.
An already-live lifecycle may retain its one host-issued, effect-free SessionEnd
notification through that closure. The exception belongs to its exact existing
engine-issued execution state, event identity, session and original notification
deadline; event labels, public teardown booleans, copied events and ordinary calls
cannot acquire it. Repeated sealing or disposal cannot issue another notification
or extend the window. Managed-plugin authority and ordinary MCP dispatch retain
their existing boundaries.
Trusted per-handler projection retains the exact original host event and issued
execution through a private delivery-local witness. The callback must be the
exact projected object of that still-active delivery; a public replay creates
its own witness and cannot borrow ambient delivery state. Parallel handlers
keep separate projection witnesses, and retirement or cancellation fences them.

The standalone command still needs its original exact saved definition and grant.
At actual process creation, the existing permission owner reads canonical config
and local consent under their existing launch locks, compares the original
config/profile path and section identity, definition fingerprint and grant epoch,
and rechecks the authentic bounded delivery. Changed, revoked, reapproved,
disabled, locally sealed, refresh-pending, missing or unavailable state refuses.
This private teardown validation does not republish ordinary targets, reopen the
closed owner, create a grant, accept effects, prompt, reconnect or start a model
turn. Existing command launch, ticket, process and physical reaping custody remain
responsible through cancelled disposal callers and the unchanged cleanup allowance.

This is a narrow implementation of H2/R73 and
[ADR-197's standalone v2 consent](197-console-hook-configuration-review.md#current-dev-integration-standalone-v2-consent-task-32679),
recorded prospectively for
[TASK-33648](../tasks/task-33648%20-%20Preserve-authorized-SessionEnd-notification-during-Console-host-disposal.md).
No new permission owner, persistence schema, dependency or general post-disposal
authority is introduced. Qualification requires real saved/granted exact-close
and disposal controls, changed/revoked/forged negative controls and cancellation
with actual process, ticket and physical cleanup evidence.

### H6 integration and operational handoff

`MCPHookExecutor` consumes the ordinary `ToolCatalogRegistry`/`MCPToolProvider` path and the existing `ToolHookRun` preparation, guard and post-checkpoint owners. Original typed result capture is request-local and qualifies only the exact final returned `ToolResult`; display output grants no native effects. Current profile/persona/kill/schema/automatic-work and exact owned MCP authority remain in their existing owners, including checks after waits. Already-connected-only policy reaches both actual standalone and owned connection boundaries.

Console supplies its private prospective view from the validated submit reservation/configuration; AgentService supplies its actual run registry and dependency resolver. Independent supported standalone MCP is wired through the normal Console entry. Native managed graph/application composition remains I1: absent managed dependency declarations refuse. The same checkpoint store checks actual prerequisite states for internal operations and stages nested input context until its containing event accepts. Runtime and bounded teardown views have no input destination. Original provisional accounting labels preserve the same registry call-cap counters across those views.

Cancellation is not settlement. A hook ticket retires only after the local worker, actual bridge coroutine/lower result and every exact captured owned request prove completion. An uncertain standalone request with no later positive evidence retains cleanup-pending lifetime custody; it is never replayed. SessionEnd/Interrupt retain original deadlines and ordinary guards, cannot prompt/connect, and cannot acquire a later replacement view while queued. Platform qualification and exact evidence are recorded in the Task18 implementation report.


H6 Fix1 binds a private read-only currentness callback to the exact captured result and original call identity. The existing normal owner revalidates profile, definition, permission and owned mapping/scope/credential authority after required post-event settlement and after the final asynchronous hook-authority check, before native effects are accepted. The original one-time approval remains specific to that invocation; validation does not prompt, invoke, connect or recreate grants. Blocking owner validation remains off-loop under the same job/ticket and original deadline. A completed MCP request or cancelled waiter cannot settle a still-running validator.

### Current H3 approval projection integration

The normal provider may add its existing approval provenance to the captured result. Its single internal projection helper transfers the witness only from that exact captured object to the helper's approval-only dataclass replacement, under the capture lock. Unanswered metadata remains unanswered. Arbitrary replacements, late owned refusals, repeated capture or closed scopes cannot inherit the witness; result currentness still uses the original call authority. This fixes the six approved/session projection paths without changing permission or wire-result ownership.

The Console's hook currentness probe compares live workspace roots, project authority, permission profile and persona rules without rebuilding unrelated catalogs. The normal MCP provider reuses the service's exact live catalog resolver at hook dispatch and result acceptance; a vanished, stale, disconnected or changed definition refuses. Permission and kill-switch reads remain fresh at their normal boundaries. Custom host configuration providers retain their snapshot contract. This removes repeated catalog I/O from lifecycle polling without caching permission, restoring authority or extending the one/three-second notification deadlines.


I1 integrates selected owned hooks into the actual next-run configuration without
replacing the standalone scheduler. The native adapter reserves F2 command/root
custody before launch, publishes actual H2 process evidence, and releases only after
real terminal settlement. The existing checkpoint validates dependencies of the
actual tool definition and live typed material; unavailable graph nodes refuse the
affected operation while unrelated tools remain eligible. Manual preparation retains
an unchanged native configuration; changing workspace requires fresh configuration.


### Native command event custody (Task 8D2B2b1)

ADR-285 adds finite native custody to complete command-only events at their actual
planned/individual/notification producers. Coverage is frozen by the original host
from the complete potential handler set before effects; any reachable MCP target
keeps the whole event on its existing path until D2B2b2. Covered events cannot
downgrade on source loss or grow their target maximum later. Original permissions,
matching, dependency and required/best-effort decisions remain authoritative.

Existing command process/group evidence and plugin process settlement join the
actual lifecycle publish, tool checkpoint/transform and compaction ledger/prepare
consumer. Closing an execution scope is separate from host acceptance. Shutdown
retains authorized terminal holds before native capacity closes and joins actual
workers, host consumers and operation-release callbacks under cancellation.
No hook journal, new process owner, executor, queue or permission store is added.
MCP nested preselection and full ordinary borrowing remain mandatory next gates.

### I2 foreign hook qualification boundary

Pinned Codex/Cursor event correspondences are proposals, not HookHandlers. Native
payloads cannot currently reproduce full vendor cwd/model/permission/transcript,
input/output, success-only timing and timeout behavior. Every proposal records all
qualification axes; no incomplete mapping enters H2/H6. Shell syntax/substitution
and unqualified regex semantics never become argv/globs. Root/group/handler unknown
or required guard constraints are preserved and fence affected package activation;
known optional observers remain visible but unavailable. Ordinary user messages
remain possible without expanding blocked package material. No foreign allow result
can reach or bypass the native permission store. This documents the deliberately
unsupported runtime subset of TASK-32687, not original-host qualification.


### v75 receipt migration after the compaction v74 merge (2026-10-01)

PR #2939's v74 failure-reason migration is retained unchanged. Hook continuation
receipts migrate from v74 to v75, including genuine v73/v74 upgrade and atomic
rollback/reopen evidence. Current core and combined subscriptions recovery
catalogs are recaptured from actual constructors at v75; exact schema and version
validation remain required. The compaction retry latch and structural no-cost
fences run before the shared compact-once operation, which retains the same hook
owner. Required pre-hook failures record their content-free reason with no
summary call and do not claim a billed attempt. No consent, admission or cleanup
policy changes. Evidence: the PR #2946 integration report.


### Native component ownership and canonical restrictions (R74–R75)

Ruling: R74 — native command hooks select their exact existing process-owner adapter from the qualified handler at dispatch and retain that adapter on the original CommandJob through reserve, publish and terminal settlement; the shared HookEvent stays unchanged — concurrent handlers can belong to different installations, so one event-wide owner cannot identify their root/revision custody — cost if wrong: revise the narrow per-job selection seam; owner lookup failure must refuse before launch, and cancellation, late cleanup or replacement must never settle another handler’s custody.

Ruling: R75 — explicit canonical builtin/local tool IDs in native declarations are immutable narrowing constraints resolved against the actual eligible parent registry at use, while noncanonical tokens require reviewed exact owner mappings — a declaration can restrict existing rights without creating a durable generic tool grant or another permission owner — cost if wrong: narrow supported declarations or revise the resolver; missing or changed identities refuse, explicit empty stays empty, recovery creates no grants, and display-name fallback never authorizes a tool.


### I2 vendor command-hook codecs (R78)

Qualified vendor command hooks use an optional closed version/source-event marker on the existing immutable handler. Native declaration validation binds that marker to the supported command/event/effects combination. Pure bounded stdin/result codecs run inside the existing command executor, retaining the original handler, CommandJob, per-handler process owner, authority checks, deadlines, output caps, cancellation and terminal-custody rules. Success-only source post events and MCP-only source events retain their actual host filters. Source exit status 2 is interpreted only under the qualified event/result mapping and ordinary acceptance checks. Unknown markers and unsupported required semantics refuse; no dynamic codecs or vendor runtime are introduced. Package-root cwd and stricter Chatbook guard-failure behavior are reported as adaptations where they differ from the source host. Foreign allow/ask responses never grant permission.


## PR3148 current-owner hook reconciliation (2026-10-17, TASK32695)

Keep current dev's single `NativeHooks` facade and hook engine. Its existing
consent `launch_guard`, `effect_authority_check`, `event_projector`, authenticated
current-delivery and exactly-once SessionEnd/teardown paths remain authoritative.
Thread the actual optional keyword-only `scratch_manager`/`scratch_snapshot` pair
through `PluginService.hook_configuration` into that facade. Add the already
approved `process_owner_for` and `command_launch` engine callbacks alongside,
not instead of, those current gates. Engine copies/child/compaction replacements
carry both sets. The job captures one private adapter to the existing process/root
owner; native and fallback paths cannot both reserve the same job, and unavailable
native requirements cannot escape through fallback.

`CommandLaunchValues` remains frozen and repr-free; resolved protected values
stay launch locals. Bare host selection is absolute before child cwd/environment
overlays; explicit contained package executables remain separate. Preserve strict
standalone cwd validation, original matcher/event scope for unavailable required
constraints, current counters/deadlines, scratch incarnation and positive terminal
proof before resource release. Signature metadata contains no resolved secrets.

Current received-intent/configuration/native commit, saved consent, response-rule
settlement and machine-followup admission remain in their current owners under
ADR197/230/232. Do not restore removed facades, move work back to views, introduce
new schedulers or treat history as renewed authority. This is direct integration
of the accepted hook/ownership contracts; behavioral and native lifetime checks
must run on the rebased source before qualification.

### Explicit managed-plugin tests (R102)

ADR162 Task24/R101–R103 specifies the lazy Console-owned test review/reservation
adapter. An existing real session supplies captured authority, host event context,
permissions, budgets and process/MCP lifetime ownership. UI cannot fabricate these
inputs. Explicit Run may initialize disclosed SessionStart hooks; test effects are
displayed, not injected into conversation context; no model request is made.
Cancellation retains actual cleanup and remote uncertainty through existing owners.

### I6 current Console test admission (2026-10-17 integration)

Explicit managed-plugin tests use current asynchronous configuration capture and the actual originating Console session, runtime and received-turn/reservation owners. A shared private nonawaiting publication helper preserves the ordinary submission's existing admission checks. The explicit test path first refuses pending received turns/claims and busy or full capacity, then reserves without an intervening await; it never claims or consumes a received turn. Recapture/currentness, consent, persona/profile/parent ceilings, scope cancellation and original process/root terminal custody remain mandatory. Synthetic initialization and test effects stay outside later conversation context; test-only cleanup cannot retire another turn's or live session's resources.

The existing private MCP composer may retain its actual empty owned-provider group only on the explicit discovery path. That flag does not bypass its kill switch, source/currentness, permissions or captured maximums; normal callers still receive no empty catalog. Discovery uses the exact selected owned component and existing ConnectionOwnership, grants no tools, and detaches only leases acquired by the test's original owner. Review makes no connection/model request. The actual lazy app mixin owns management operations. Existing R4/R12 closed reference forms and complete-set configuration remain authoritative; do not import a later prefill helper into this increment. Current route-owned Plugins CSS and boot-loaded standalone modal rules stay under R15, with unchanged caps.

This directly integrates existing ADR162/163 contracts through current private seams. Original validation counts are historical; TASK32695 AC15 qualifies the latest dev source with real Console capture/reservation, empty discovery and normal-run controls, cancellation/cleanup, complete configuration and both modal visit orders.

## Final integration operation and launch contract (R163 / CLI44, 2026-10-17)

This implements the accepted canonical-operation, declared-value and root
contracts using existing hook/permission/process owners. ADR-162's R163 amendment
owns typed protected reference/configuration and scratch lifetime details.

`ToolDefinitionSnapshot` adds optional trailing `operation: str | None = None`;
`from_schema` accepts keyword `operation=None`. The exact resolved provider may
implement optional `hook_operation(tool_id)`; no required third-party protocol
method is added. Initial qualified host operations are `file.read`, `file.write`,
`file.edit`, `directory.list`, `file.search` and `mcp.call`; ADR-382's folder tools
add `file.external_search`, `file.external_read` and `workspace.pin_folder`. Every
operation a host provider declares must be on this list. Local descriptors and
actual built-in registrations own file classifications. Exact composed MCP
entries own `mcp.call`, including managed entries and accepted-name wrappers.
Unclassified providers remain unavailable; never infer file/shell behavior from
remote annotations or display names. Canonical operation participates in exact
snapshot/current-definition revalidation and PreToolUse/PostToolUse/
PostToolUseFailure events. Cursor beforeMCPExecution matches qualified `mcp.call`;
normal permission review still applies, and non-MCP tools remain nonmatches.

Native env values accept strings or exactly `{"variable":"DECLARED_NAME"}`,
with the runtime's declared-name, reserved-name and NUL validation. Reserve
`CHATBOOK_WORKSPACE_DATA` alongside PLUGIN_ROOT/PLUGIN_DATA in native declarations,
env, scanning and host-environment publication; scrub ambient host-root values.
Unknown vendor fields do not gain interpolation by analogy.

Keep reviewed handlers unresolved for host user values. An optional
`command_launch(handler,event,host_environment)` callback in the existing
HookEngine/CommandExecutor returns ephemeral repr-private
`CommandLaunchValues(argv,cwd,environment)`. This is a launch value, not a
persisted record or new owner. Capture the host baseline before package overlays.
Resolve consumed defaults/references once through existing offloop/worker
execution after reservation, before final currentness and launch checks;
preserve cancellation, deadlines and custody. Integer rendering is decimal and
boolean rendering is `true|false`; no recursive substitution. Keep raw resolved
values out of Handler/CommandJob/event/result metadata. Explicitly authored
secret argv remains ordinary privileged command execution; the host does not
promise to conceal argv from process inspection. Native cwd containment and
reviewed vendor scratch/selected-binding adaptation remain enforced.

All engine construction/copy/fork/child/compaction/Stop owners that carry native
handlers retain this callback and exact capability. Unowned/user/legacy handlers
keep their existing default path. One native-root projection uses immutable
PLUGIN_ROOT, exact shared PLUGIN_DATA, and exact scoped or live-scratch
CHATBOOK_WORKSPACE_DATA. The original process owner retains scratch leases and
persistent root custody until successful confirmed terminal settlement, with
currentness before use and acceptance.

Platform qualification gates actual success requirements at fixtures/individual
cases/parameters. Preserve applicable non-command/pure cases and native
unsupported/refusal controls, split positive tails from refusal tests, and keep
marker/collection audits distinct from native platform evidence. R47 Windows v2
command refusal and non-Darwin managed-owner refusal remain in force. No blanket
platform skip, permission broadening, cap increase or new runtime is authorized.

### Unavailable hook requirements remain occurrence-scoped (R166 / CLI47)

`RunPluginSnapshot` adds host-only defaulted `unavailable_hooks: tuple[str,...]`.
These selected valid unready explicit-required/controlling hook IDs are retained
requirements, outside executable selection. The authenticated inspection retains
their original event, matcher, effects and vendor protocol; no user value enters
the metadata. A requirement-only snapshot can construct the existing engine.

Internal `PluginAdmission.check_requirement` recaptures exact requirement
membership/currentness, including unavailable_hooks in snapshot identity.
Ordinary execution check still rejects these IDs. Internal metadata projection
may carry host-derived `plugin_constraint_only=True` and
`availability="needs_configuration"`; caller flags never grant authority, and
ordinary render/execute/schema/catalog validation does not accept these as
callable components. Preserve original requirements under retained/child ceilings;
refuse unsafe loss rather than erase a constraint or widen execution authority.

NativeHooks registers original valid declarations without resolving values.
The existing matcher skips nonmatches and classifies matching required/control
failure normally; currentness is false for unavailable IDs and process-owner
creation hard-refuses instead of falling back to the default owner. No process
or root custody is minted. Dependency-only readiness remains narrow. This avoids
both silent constraint loss and blanket capture refusal for unrelated reads.
There is no new persisted schema, runtime, invalid-admission variant or owner.

### Requirement custody through actors and resumes (R168 / CLI49)

The existing service's private native-projection gate validates requirement-only
rows at actor bind/check time without treating them as executable components.
Binding skips only the existing actor-exists precondition; producer identity,
retirement, fences and exact requirement recapture still apply. An existing
Console actor/whole-run lease does not grant an unavailable hook process/root
custody. Ordinary execution/render/schema gates remain execution-only.

A service-private resume wrapper preserves unavailable requirement metadata after
the existing continuation filter, using only the verified original signed
installation/revision/workspace/generation/mapping/root identities and pinned
executable subset. Input host snapshot custody must verify through the existing
pin/constraint contracts, including cross-session normalization. A fresh producer
can qualify under that same original identity; an old in-memory actor alone is
not authority. Restore no ready component or unrelated current installation.
If necessary original custody cannot be verified, refuse that scoped admission.
Zero and ordinary ready-only continuations keep existing behavior. No pin field,
schema/component meaning, continuation module, public signature or owner changes.
Actual child/checkpoint/archive controls preserve original matcher semantics.

### Current dev integration: required occurrences and capture failures (R18)

Native hook requirement parsing uses authenticated in-memory declarations and the unchanged public parser. Its private non-executable occurrence projection withholds package-relative cwd solely to preserve the declared event, matcher and effects when execution is unavailable. The complete original declaration, including cwd, remains bound to the revision. Execution rejoins and validates the contained existing absolute package cwd, current bytes, mappings and authority before launch. Unavailable occurrence metadata cannot supply a callable snapshot or fallback process owner.

The existing plugin service publishes constraint-verification failures atomically with its catalog. Exact affected installation/workspace scopes refuse; an attempted refresh that cannot authenticate the constraint set refuses as unknown. Verified inactive, unselected, untrusted or revoked scopes retain ordinary empty eligibility, including explicit workspace disable over global inheritance. Successful authoritative refresh clears the failure; failed reads never revive old executable snapshots or imply removal of a requirement. The private failure member stores only scope keys, with no new registry, body, secret or grant.

At the actual Console configuration capture boundary, only `PluginUnavailable("plugin_constraint_verification_failed")` becomes the existing `RecoveryRequired` with that fixed code. The synchronous optional-catalog wrapper propagates this recovery failure; the two existing preparation wrappers already do so. Ordinary optional failures keep their current behavior. Existing admission and final publication recheck the captured installation/workspace so a previously captured requirement cannot survive loss of its proof as an executable grant. Existing ADR162/163 govern this integration; no new storage or permission authority is introduced.


### Rebase qualification: captured refusal ceiling and actual submission custody (R31)

The plugin service retains one private immutable service/session/workspace/capture-bound requirement ceiling beside removable availability rows. It references exact existing snapshot identities and is never serialized or projected to model/UI text. Missing, foreign, stale or replaced proof refuses; an initialized genuinely empty capture carries explicit empty proof. Only original unavailable-hook occurrence metadata may be retained through the existing constraint-only path. Removing executable rows never restores a skill, command, rule, agent, MCP definition, executable hook or absent archive producer. Existing currentness, dependency, permission and sealed-resume owners remain authoritative.

Direct provider custody follows actual checked typed component origins as well as real skill bindings. Automatic submission checks the dependencies of that material after UserPromptSubmit and before acceptance. Each resumed attempt receives a fresh pending lifetime while retaining the same frozen maximum and refusal ceiling; it never recaptures broader selections. Consumed shared hook data requires its authenticated shared root. Bare executable lookup refuses an absent or wholly empty host PATH, preserving explicit empty segments in a nonempty PATH, absolute executables and explicit package-relative commands. These repairs implement existing ADR162/163 contracts with no new durable authority, schema or public API.


Legacy schema-v1 resume retains zero plugin authority. Only its existing service owner may validate a present captured requirement record, or establish absence of native rows, intersect to zero, and issue a private empty record. Ordinary missing proof still refuses. A verified zero record cannot reactivate substituted native rows: the existing zero intersection discards them. No current catalog supplies absent archive producers or requirements. (Rebase qualification R33.)


### Rebase qualification: MCP effect lane, scratch publication and attempt cleanup (R36)

MCP delivery currentness uses the existing nonblocking effect-authority callback only on the exact owning HookEngine loop. Other threads/loops retain full worker authority. Full admission/use/acceptance, context/dependency, cancellation/deadline/inherited-policy, definition, permissions, audit, provenance and terminal resource checks remain. The ordinary provider keeps its sanitized failure boundary. A disconnected definition refuses before approval; a test cannot reconnect or acquire authority by expecting an approval.

Native hook worker authority validates actual scratch physical identity with the existing is_live owner, including result acceptance. Effects consult only a new private published-current query under the existing scratch manager lock: exact issued snapshot/record, alive and not tombstoned/disposed, with no filesystem IO or resource acquisition. This memory check detects logical close/disposal; external filesystem replacement still requires the existing worker physical checks. Process/root custody remains until terminal and reap. Resumed attempts preserve the original frozen ceiling in an attempt-local context with a fresh pending ID. Input-hook failure abandons only the exact preaccept preparation through the existing store owner, which protects accepted commit custody. No new authority owner, persistent state, schema or public API is introduced.

### Native MCP event and nested teardown custody (Task 8D2B2b2)

Extend the original complete event owner to its metadata-selected reachable MCP
workers and conditional nested PreToolUse/PostToolUse/PostToolUseFailure workers.
Retain exact original context, registry/provider, schema, permission and causal
selection before queue publication; arguments/results cannot widen this maximum.
Each distinct reachable worker reserves its existing native operation while
capacity remains open; the same worker and sequential validator share one. The
existing causal/dependency limits and native capacity bound whole admission,
including conditional candidates. Disabled, impossible and selected DENY targets
create no holds; ASK remains subject to normal approval. Nested consumers borrow
only the exact original live branch, never a fresh opaque claim or returned hold.

Original MCP worker return, actual dispatch bridge finally, original plugin request
terminal/reaper and required settlement return join the existing host handoffs and
native operation.finish return. Persistent plugin infrastructure retains its own
owner; one request cannot prove it drained. Never-issued descendants settle only
after original refusal/discard or producer return. Unknown cleanup and failed
required writes retain stopping capacity/source/activity protection. No journal,
executor, queue, poller, permission store or budget ledger is introduced.

SessionEnd retains the full authorized prospective tree before capacity close.
Later nested execution uses those holds without post-close reservation. Existing
configured runtime disposal still revokes MCP currentness; custody supplies no new
terminal permission. Positive live-lifecycle execution after capacity close is
qualified separately from actual disposed-runtime refusal and physical drain.
Conservative conditional reservations may refuse events that previously ran
without native coordination. Standalone/unqualified behavior and shared platform
qualification remain unchanged; no Windows physical proof is claimed. Outer
ordinary-tree borrowing and public workflow capture/coordinator stay incomplete.


Accepted-result lifetime qualification (Task 8D2B2b2): exact original live context
registration remains mandatory for capture, admission, worker start/currentness
and nested borrowing. After actual host return, operation release and positive
native owner drain have conclusively retired the original custody, passive
accepted-context revalidation may use its retained original selection without
requiring the normally spent per-input registration. A retired custody flag alone
is insufficient: the existing owner drain observation must be positive. Provider,
schema/catalog maximum, plugin/permission/runtime/store and activation checks stay
in force. Closed scopes and returned operations cannot dispatch or be borrowed;
no caller flag or replacement context grants authority. This preserves legitimate
later Send reuse of accepted runtime context without reviving launch permission.


I1 permission qualification (Task 8D2B2b2 fix1): passive context retains the actual
MCP provider's original tool, arguments, grant decision, profile and exact service/
permission-store sources. Refresh only that original permission policy before
passive input preparation, outside bookkeeping locks; never reactivate spent
work, dispatch, prompt or consume a grant. The existing resolved-path permission
store fence publishes one shared quiescent token across same-path instances;
policy mutation invalidates it before effects, and uncertain writes remain
unavailable. Fresh successful reads may preserve unrelated permission edits;
deny, kill switch, profile/argument/session-grant narrowing or read/source
uncertainty refuses. Final context publication rechecks only original identities
and the positively observed token. No new permission store/ledger or passive-mode
flag. Cost is bounded original-policy reads per passive preparation and
conservative refusal during concurrent mutation. ADR required: no new ADR;
existing ADR-285/163 source-revocation qualification governs this correction.

Task8D2 source-composition qualification: before original SessionStart effects,
the actual Console submit captures the complete prospective agent storage tuple,
including its original DB/permission sources and run-log confinement root. The
real bridge and child workers reacquire that same selection. A recognized stock
writer's later bind validates its exact original descendant without introducing
a new source; replaced writers/roots and unrepresented late sources refuse.
Live dispatch and settled passive-context checks retain exact tuple equality,
original registration rules and fresh permission provenance. No guard reset,
subset fallback or spent owner activation is introduced. The required positive
is accepted MCP context in the actual child model input, not child-row creation.
Broader ordinary physical ownership remains a separate mandatory integration.


Task8D2 A effective project-authority qualification: for the original stock
capture, hook context identity is workspace, enabled state, the full selected
binding snapshot and complete options. Keep every binding/root/locator identity,
write flag and exclusion. Persisted choice/fingerprint and consent-notice
bookkeeping are redundant with that authority and do not invalidate unchanged
accepted context when normal first-folder adoption and independently validated
project consent record them. Custom/unknown readers retain their complete values.
Changed selection, disable and retarget still revoke; activation storage tuple
matching remains strict. This is not a new consent grant or ordinary physical
admission.


### Ordinary turn borrowing and late delivery (Task8D2)

The complete ordinary tree supplies original source/owner/claim to actual legacy,
v2, nested MCP and plugin-preparation workers before enqueue. Borrowers retire
only their actual operations after physical, required-write and original host
return; they never finish or settle the parent. Genuine Stop/SubagentStop and
post-tool/lifecycle obligations retain their original producer and finite holds
before capacity closes. Required admission bundles are atomic; existing optional
notification omissions, dependency and event-control policy remain unchanged.
Exact source/permission equality and positively retired passive MCP context stay
strict. This consumes existing ADR285 ownership, adding no hook journal, replay
permission, executor or capacity exception.
