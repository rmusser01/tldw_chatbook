# Queued Console prompts delegated to named agents

- Date: 2026-09-08
- Last revised: 2026-12-11 (wake acceptance ordering, descendant source ownership and Temporary Chat settlement catch-up).
- Status: Proposed. Implementation requires the user's explicit approval.
- Design task: [TASK-32472](../../../backlog/tasks/task-32472%20-%20Specify-direct-delegation-of-queued-Console-prompts.md)
- Decision: [ADR-137](../../../backlog/decisions/137-queued-console-agent-delegation.md)
- Implementation plan: [Queued sub-agent delegation](../plans/2026-11-07-queued-subagent-delegation.md) (execution not started).
- Existing contracts: [ADR-098](../../../backlog/decisions/098-visible-bounded-console-prompt-queue.md), [ADR-317](../../../backlog/decisions/317-console-project-instruction-local-state-and-preflight.md), [ADR-134](../../../backlog/decisions/134-fleet-admission-and-automatic-work-budgets.md), [ADR-135](../../../backlog/decisions/135-fleet-completion-delivery-and-crash-recovery.md).
- Authority, hooks and native execution: [ADR-325](../../../backlog/decisions/325-workspace-assistant-defaults.md), [ADR-082](../../../backlog/decisions/082-console-per-chat-private-scratch-space.md), [ADR-345](../../../backlog/decisions/345-console-run-hooks.md), [ADR-163](../../../backlog/decisions/163-expanded-console-hook-runtime.md), [ADR-356](../../../backlog/decisions/356-native-phase-orchestration-runtime-ownership.md). Current code paths are indexed in [the architecture reference](../../Architecture/README.md).

## 1. Outcome and confirmed choices

Users can assign an individual queued Console prompt to Main agent or a named
agent. A delegated entry launches through the native fleet without a main-agent
model call. Its child works in the background after acceptance. The queue
advances when the accepted request is recorded on its source path, independent
of child completion. The child receives the task text, its agent instructions, and the
ordinary permitted execution context; it does not receive conversation history.
Its completion becomes eligible for the existing bounded supervisor wake flow.

The user confirmed these choices during brainstorming:

| Question | Confirmed choice |
| --- | --- |
| Who chooses the executor? | User chooses a target per entry. |
| How does delegation execute? | Direct queue-to-fleet dispatch. |
| Does the queue wait for the child result? | No; launch and continue. |
| Who handles the result? | The main agent through a completion wake. |
| What conversational context does the child get? | Task text only. |
| What happens when child capacity is full? | Keep the entry at the front and resume automatically when capacity becomes available. |

The user subsequently requested an issue review and authorized incorporating
its corrections into this detailed design and ADR. The scheduling, acceptance,
and UI details below are proposed resolutions of that review, rather than claims
that each detail was individually selected or already implemented.

## 2. Scope and user-facing behavior

Each user-authored waiting entry has a target. Main agent remains the default. A named target
refers to the stable database identity of an enabled agent definition; its name
is a display label. The same target control is available before enqueueing and
in the manager for an entry that has not been claimed. Selecting before enqueue
avoids a race in which the main agent starts the task before the user opens the
manager. After successful enqueue, the next draft defaults to Main agent.

The queue also contains trusted machine followups from hooks and response-rule
corrections. These remain Main-only under their original host-issued input,
receipt, submission origin, work chain and bounded counters. Neither a target
edit nor dispatch may turn one into fresh manual delegated work. Determine this
from the coordinator's trusted admission/`_machine_entries` ownership, never
from task text or a UI-supplied origin flag. Reject a forged/stale named target
for machine work before preflight, reservations or acceptance; do not strip its
receipt and reroute it. Existing machine editing/refusal behavior is unchanged.

Named-target submission is available only behind an accepted turn or an existing
queue, matching the current queue's admission scope. If that scope disappears
between selection and submission, keep the draft and target with an explanation.
Never silently reroute it to Main agent. Starting a named agent from an otherwise
idle conversation is outside this version.

The first queued dispatch waits for the current main turn to complete
successfully. Thereafter, consecutive named-agent entries may launch in FIFO
order as capacity permits. A Main-agent entry starts when it reaches the head
and primary capacity is available. Only one primary turn can run in a session.

FIFO orders admission, not completion or dependencies. For example:

1. Research A is assigned to a named agent and launches.
2. Research B is assigned to a named agent and launches.
3. A Main-agent prompt saying "summarize the findings" may start before either
   child finishes. It has no implicit wait for A or B.

The manager explains: "Background tasks may still be running when the next
prompt starts." Users can inspect the fleet or wait for its completion follow-up.
Dependency barriers and automatic dependency inference are outside this design.
Thread scheduling and the order of physical provider requests are unconstrained;
the coordinator guarantees the order in which requests are accepted for launch.

The ten-entry and text-size limits remain. Waiting and starting entries count
toward the queue limit; accepted children count toward fleet/runtime limits.
Recognized slash commands retain their current immediate execution/refusal rules.
The target control applies to queued text, not to the slash-command dispatcher.

## 3. Architecture and ownership

| Owner | Responsibility |
| --- | --- |
| Queue registry | Immutable text/target entries, revisions, FIFO, claims, pause and visible wait state. Owner-thread confined. |
| Queue coordinator | Admission, one active drain per session, dispatch claims, acceptance reconciliation, projection gate, primary-slot reservations, stop/close ordering. |
| Console controller and store | Owning-session context, readiness and project-consent checks, source conversation/path identity, transcript writes and cursor checks. |
| Agent bridge and shared child-launch service | Resolve child configuration, acquire execution ownership, commit accepted launches, start/retain workers and clients, publish settlement. |
| Fleet coordinator | Child handles, conversation cap, steering, cancellation, status and retained continuation state. |
| Runtime capacity owner | Actual occupied child/tool/model resources across conversations, including cleanup after logical cancellation. |
| AgentRunsDB and its existing automatic-work ledger | Accepted launch identity, run/chain provenance, durable result claims, automatic allowances and restart fencing. |
| Wake coordinator | Saved completion intake, finite same-chain batches, primary admission, acceptance and delivery recovery. |

Reuse `AgentService._compose_native_child` and `_launch_prepared_child_result`,
which delegate to `Agents/agent_native_execution.py` on the committed base.
Keep model-spawn, continuation, skill and workflow admission at their existing
entry points. A direct launch supplies a trusted queue authorization to the
shared tail and uses its actual child registration, start and drain owners.
Classify it as a subagent throughout hook and terminal handling, including where
the legacy path uses a null parent to identify a primary.

Expose a child-only preparation entry through the bridge. Factor shared
owning-session resource preparation from `Chat/console_agent_preparation.py`
below the primary reply entry. The child path allocates no assistant message,
generation token, primary stream or primary service slot. Register the child
service with the existing conversation fleet and retain it by native child
ownership through teardown. A concurrent Main turn keeps its own primary
publication and lifecycle.

Select the run DB once from trusted native custody. A saved request uses the
bridge's durable DB. A temporary queued launch or its authorized wake uses the
original live in-memory scope. Carry that exact store through native source
capture and revalidation, service construction, worker borrows and settlement
readback. Fleet callbacks verify the row in the store that produced it. Keep
the bridge-wide DB unchanged so ordinary native work can run concurrently.
Keep the definition roster on its existing configuration source. A temporary
run store does not replace the roster or bypass authority checks for the
session, workspace, scratch, provider or permissions.

The bridge must retain each accepted child's service, cancellation event,
approval revocation capability, provider client/lifeline, run log and change-review
scope until their real owners settle. Registering only a FleetHandle is
insufficient. Queue completion and primary-turn teardown cannot release these
resources. No provider, database, join, or user callback runs under a fleet or
capacity lock.

Parentless support includes logs and messaging, not just completion eligibility.
When run logging is enabled and permitted by the session's storage policy, bind
a fresh native writer to the accepted child's actual run identity as its log-tree
root. Retain its admitted log-root/scratch authority through writes and final
flush, and finalize it under the real child owner. Do not borrow the last
primary's writer or fabricate a primary to bind it. Ordinary model children
retain their existing shared-parent writer behavior; logging-disabled execution
remains supported. A run kept only in a Temporary Chat's memory writes no log: a
log is a file, in the user's project when the chat has one. The configured run
webhook still fires for it, as for any Temporary Chat run; it sends the event
name, run ID and time only.

The shared launcher must use its parentless messaging path: without a real
spawning run, create no supervisor or peer sender capability that requires one.
Do not substitute the previous primary or the child itself as a fictitious
parent. Existing fleet status, steering, saved output and completion delivery
remain available; adding a new progress-message identity/channel is not required.

Recheck the ADR-134/135 lease and durable automatic-acceptance dependencies on
the execution branch. The source baseline and native seam are recorded in the
implementation plan.

## 4. Entry and launch identity

Extend the immutable queue entry and its body-free render projection with:

- A typed target: Main, or Named agent with `definition_id` and display name.
- A wait reason when applicable: child capacity, primary capacity, configuration,
  context review, or uncertain launch. Waiting is distinct from manual pause.
- A claim/attempt identity scoped to the entry, queue owner and runtime, carried
  privately to dispatch; UI snapshots expose only ordinary status and IDs.

Target edits for user-authored entries use the same entry identity and optimistic revision checks as text
edits and reordering. A claimed entry is locked. A capacity-waiting entry has not
been accepted and remains editable, reorderable and removable. Such mutations
invalidate any previously prepared context and schedule a fresh head check.

Resolve a definition once per launch attempt using its stable ID and current
enabled state. Freeze that definition/configuration for the accepted child and
record its fingerprint. A rename preserves identity. Deletion and recreation
under the same name do not retarget an existing entry. A missing/disabled
definition pauses dispatch with the entry intact; the user can retarget or remove
it. Definition edits affect attempts prepared afterward, not an accepted child.

Accepted delegated work requires explicit durable provenance. Extend run storage
with the equivalent of `launch_origin=queued_user`, a unique accepted queue-entry
identity, runtime owner identity, stable definition identity, and a source
transcript-owner/branch anchor. Existing model-spawned rows keep their current
parent relationship. Queued-user runs have no invented model parent.

Each accepted queued-user request creates a new immutable work-chain identity,
as an ordinary accepted queued Main-agent request already does. Its initial
child has manual budget/admission origin, queued submission origin, and a
contained child budget with depth one. Wake turns
and their descendants use that chain's automatic allowance. A later user request
never reparents old children or replenishes their automatic allowance.

Use the accepted run record as the launch receipt; add no durable waiting-task
table or general job scheduler. Add a uniqueness constraint for accepted
queue-entry identities and scope-checked lookup. Queue IDs alone grant no
execution permission. Number the schema migration from the implementation
branch's actual schema head; do not pin the version observed while designing.

## 5. Acceptance and failure boundaries

The shared launch operation returns a typed outcome: `accepted(receipt)`,
`already_accepted(receipt)`, `capacity_wait(reason)`, `refused(reason)`, or
`uncertain(identity)`. Only the first acceptance obtains execution authority.
The receipt contains run, entry, conversation, chain and runtime identities,
without task bodies. Rediscovering a receipt permits bookkeeping, not execution.

The required order is:

1. Claim the head and capture its revision, owning session, source path,
   target and lifecycle generation. Verify trusted user authorship. Machine
   followups keep their existing Main path. Resolve readiness and configuration
   without a task model call. Perform project/provider consent and required hook
   preflight under native host authority. Keep checks that require the accepted
   run ID on the native child path before dependent execution.
2. Acquire the shared physical child lease and conversation fleet reservation.
   If either is unavailable, release any partial acquisition, return the entry
   to the head and enter visible capacity waiting. No accepted row is created.
3. After every asynchronous boundary, recheck the claim, source context,
   session/queue lifecycle, runtime fence, authorship and target validity. Marshal queue
   operations to its owning thread; do not inspect mutable queue state from a
   child thread. Register the starting launch and its native cancellation event
   before accepting the run. Use the same cancellation registration through
   fleet attachment, worker entry and first child provider/tool admission.
4. At the shared native tail's existing run-create seam, atomically commit the
   work chain and accepted run/entry association in AgentRunsDB with the
   preallocated transcript-owner ID. Use this operation in place of the ordinary
   row insert for the queued branch. Only the current native launch that
   confirms its first acceptance through the normal commit path can claim
   worker entry. Host preflight and receipt readback cannot confer that authority.
5. Publish the receipt to the coordinator, remove the entry from the unsent
   count and keep the coordinator's next-generation ownership until the store
   confirms the transcript projection, even if the unsent count reaches zero.
   The shared tail can start the child concurrently. UI notification can lag
   both launch and claim settlement.
6. Stop All and close seal new starts and signal the already registered
   cancellation event, including during a run commit or before a fleet handle
   has a cancel callback. The worker claims first execution under that same
   fence. A stop that wins before entry prevents provider and tool calls. If
   the acceptance transaction has committed, settle the same run under native
   no-start handling and keep its receipt. The fence holds no database or
   provider call and does not interrupt independent, already running work on
   ordinary queue Pause.
7. Continue draining after verified projection and normal queue authorization.
   A failed or conflicted projection pauses dispatch for review while the child
   stays accepted. Never put its entry back among the unsent prompts. Resume
   first reconciles or retries projection under the original receipt and
   source. Clear may discard any remaining unsent work and release queue
   ownership. Keep those controls available during projection review even
   with zero unsent entries. Neither path waits for the child result.

Clear is a coordinator action even when the unsent count is zero. Clear removes
waiting entries and closes the projection to new writes or retries. If a writer
has already entered, keep next-generation ownership until that exact writer
returns and its transaction is reconciled. Publish a confirmed commit only
under its original source owner before releasing the gate. A confirmed rollback
leaves the accepted run available for review with no transcript row. If commit
is uncertain, retain the existing review fence until the outcome is known.
After releasing the gate, late callbacks cannot append the row, move the cursor
or resume the queue. Clear leaves accepted child execution and the receipt intact.

Commit grants permission to attempt starting the child, not a promise the task
will succeed. A thread-start failure after commit is an accepted failed child:
record the failure, release physical reservations that never started, and expose
it through the fleet. Do not put it back into an automatically draining queue.
Only a proven pre-acceptance refusal is eligible for the same entry's retry.

If the start succeeds but a receipt callback, transcript write, or queue update
fails, reconcile by accepted entry identity. Never call the launch again to
repair UI. If persistence/ownership is ambiguous, stop that queue in a review
state; absence of a visible message is not evidence that execution did not start.

An exception at the acceptance boundary can follow a real commit. Before any
retry, finish the original DB operation and resolve the exact entry/attempt
against its captured store. Before the writer can enter, register one
process-local launch attempt containing the exact session incarnation, runtime
owner, entry, run and message IDs, source parent, definition ID and fingerprint,
and the original run store. The native launch owner records the writer's return
and any proof that it never entered dispatch. Transfer an opaque reference to
the original attempt with an uncertain result. The queue retains the reference
and exact claimed input separately from any editable waiting prompt. Stop All
fences new entry and signals the original attempt without dropping either.

Resume first invokes the original attempt's read-only reconciliation before
reserving capacity or claiming anything. For a fresh observation of the
original store, compare the exact receipt and definition fingerprint from one
SQLite snapshot. Absence permits return to waiting only if the original writer
has retired and rollback or no write was proved. A matching receipt transfers
custody to projection without granting worker entry. Unreadable or conflicting
evidence retains the attempt in review. The Resume used for this check does not
launch the original request, including on verified rollback. A later Resume can
dispatch a now-retryable entry. A matching commit uses the existing projection
gate. Only the original native settlement owner can write a definitive
no-start outcome through its existing terminal path. Clear cannot bypass an
unresolved launch fence. Close revokes live reconciliation and queued authority
while the original native owner drains its resources.

A capacity retry never consumes a spawn allowance or automatic allowance. Direct
requests are not charged to the previous primary's per-turn spawn counter.
Existing model/skill spawns retain their shared per-turn limit. Accepted direct
children use the same physical caps, tools, bounded child duration and depth-one
configuration as other fleet children.

For an ephemeral session, pin a shared in-memory AgentRunsDB and ledger owner
to the original live session incarnation and runtime. Pass that owner and store
through child, result and wake custody, including wake descendants and their
admission, pause and settlement operations. Idempotence is process-local. All
launch paths honor existing ephemeral feature restrictions before reaching
either acceptance store. Temporary Chat Save follows section 9.

## 6. Queue scheduling and physical capacity

The queue coordinator remains the sole admission owner for its entries. It never
skips a capacity-blocked head. Capacity notifications are hints to retry atomic
admission, not transferable permits or proof that space is still free.

Keep the existing primary reservation across immediately runnable entries. When
the head is waiting for child capacity, release the primary reservation because
the queue has no primary work executing. Launching further child entries after
capacity opens does not need a primary slot. When a Main-agent entry reaches the
head, reacquire primary capacity; if unavailable, show "Waiting for main-agent
capacity" and retry on a capacity change. Never start two primaries in a session.

This explicitly extends ADR-098: automatic primary reacquisition is allowed for
an already admitted, visible queue that released its slot during delegation.
It does not create a hidden queue for an idle session's refused manual send.
Unchanged all-Main queues retain their current reservation behavior.

Read both per-conversation fleet capacity and the app-owned runtime lease pool.
A logically finished or cancelled child can still occupy a physical lease while
an abandoned worker or provider cleanup continues. Retry when actual resource
release is published, even if the resource belongs to another conversation or a
retired service. Logical settlement alone must not cause an endless retry loop.

Provide a content-free capacity-change notification from the existing capacity
owner, emitted after its lock is released, plus a monotonically changing revision
or equivalent subscribe-and-recheck contract. The queue registers its wait before
rechecking admission so a release between refusal and subscription cannot strand
it. Wake all relevant queue coordinators through the owning event loop; coalesce
notifications to one scheduled drain per session. Re-read live limits at admission.
Per-session FIFO is guaranteed; cross-session fairness beyond the existing
runtime policy is not introduced here.

Record the actual blocker separately: conversation fleet cap, runtime child cap,
or primary capacity. Give each wait a stable token scoped to the current session
incarnation/lifecycle, head entry, target and blocker. Claiming and returning
that same head or updating its reservation advances the queue revision while
retaining the token. Use the current revision for compare-and-set mutations.
Observe actual child lease release, fleet slot release or controller primary
capacity as appropriate. Ordinary tool-worker release cannot relieve these waits.
Publish child availability once when the existing capacity pool actually
removes the child owner, including on the return of its last operation after
root finish. An unproven settlement or cleanup outcome remains unproven after
the slot is returned. A retained owner still occupying a slot emits no release.

In particular, a full conversation fleet with spare runtime capacity must not
loop through acquire runtime lease -> refuse fleet slot -> release runtime lease
-> retry. That provisional release is unrelated to the fleet blocker. Delayed
callbacks for an old wait identity are inert. Coalescing alone is insufficient.
Install a subscription and perform one race-closing recheck when entering a new
wait identity; a refused retry for that same wait retains its subscription and
does not install another self-scheduled recheck. Callbacks revalidate the token,
current head and session authority on the owner loop. Editing, reordering,
retargeting or removing the head, changing its context or blocker, clearing,
pausing, stopping or closing retires the token. An append behind the same head
can preserve it. While primary capacity is released, a draining queue can claim
and launch a trusted named-agent head and still control next-generation priority.
Only a held primary reservation can admit a Main or machine head.

On successful Console Behavior settings Save and Advanced Config Apply or Reload,
notify the existing Console runtime on its owner loop. Re-read effective limits
using the normal settings precedence and update existing runtime and conversation
capacity owners in place. Recheck affected waits once when an effective cap
increases. Preserve blocked head ownership and apply new limits on the next
atomic attempt. Raw file edits take effect on reload or a normal retry. Failed
or unrelated settings updates cannot wake a blocked queue.

Queue mutations, relevant capacity changes and explicit Resume are retry
triggers. Manual pause, context review, missing definition,
uncertain acceptance and shutdown do not receive blind retry timers. A child
failure after acceptance does not fail an unrelated primary turn or restore its
queue entry. A Main-agent failure/Stop retains the current queue recovery rules.

## 7. Completion wakes and queue priority

On confirmed child settlement, publish the existing individual-completion event
with explicit queued-user provenance. Write `queued_settled_at` atomically with
the authoritative terminal state/result through the exact native acceptance
owner. Only the actual native outcome or a definitive no-start outcome can set
it. Logical cancellation, an uncertain start, a status-only fallback and orphan
reconciliation cannot. A proven `done`, `error` or `cancelled` result can be
eligible independently of any parent-terminal timestamp, even if the child
finishes before UI publication. Physical cleanup retains its own lifetime.

For a confirmed accepted no-start outcome, publish that same individual event
from the launch owner after the terminal write. This covers a failed thread
start and a cancellation that wins before dispatch. The actual worker remains
the settlement publisher once it enters. Both paths use the same accepted run
identity and normal projection/source gates. A no-start result can be handled
in the live Chat without a restart or history reseed.

Ordinary model children retain the existing distinction between results handled
within their spawning turn and survivor results. Require queued origin, chain,
an undelivered eligible terminal result and the settlement marker at live intake,
persistent discovery and SQL claim. Independently verify the exact transcript
projection against the current source path before claiming and finalizing wake
admission. During startup recovery, fence old-owner queued runs missing the
marker under their chain's existing `review_required` / `interrupted_work`
state, including terminal rows repaired to `error`. Publish their saved state
for inspection and leave them outside automatic delivery and retry.

Preserve ADR-135's coalescing, same-chain claims, automatic budgets, manual reserve,
one primary per conversation, global wake limit and durable acceptance. Multiple
independent queued-user entries create separate chains; do not merge their
results into one automatic allowance. The main agent can explicitly inspect other
results through fleet tools under its current permissions.

While a draining or paused queue owns the next generation, automatic completion
wakes remain pending. Show "Results ready; queued prompts have priority" with the
existing fleet status. An empty queue releases ownership after any accepted
projection gate settles. Normal wake admission can then resume. No completion
implicitly interrupts a primary or changes queue order.

The MVP defers "Handle ready results" and introduces no queue-priority exception
or one-shot yield grant. A paused queue continues to block automatic wakes;
Pause is not a request to handle results. Users can inspect saved fleet output
and use existing Resume or Remove/Clear controls to let the queue finish or
release ownership. Clear discards unsent work and retires any projection gate
as described in section 5. Accepted children and saved results remain available.
Both scheduler and controller retain their normal queue gates.

Once queue ownership is released, ordinary draft priority, source-path checks,
approvals, primary capacity, autowake settings and automatic budgets still govern
delivery. With autowake disabled, exhausted allowance, or a primary cap of one
under the manual-reserve policy, preserve results for review and show the blocked
reason; queue drain does not guarantee an immediate wake. New results arriving
during an accepted wake remain pending for a later eligible batch under ADR-135.

The accepted request anchors its chain's automatic work to the source path.
Resolve the original queued receipt by the chain's immutable root submission
identity, including when a batch contains only a survivor of a later wake or a
saved fleet progress report. A queued chain with missing or conflicting receipt
metadata stays in review. The root's confirmed settlement and exact transcript
projection remain required even after its own result has been delivered.

For a descendant result or progress report, also require the immediate spawning
wake's reply owner on the active path. A sibling branch can share the original
request while omitting that wake. Use the existing parent-run link and the
wake's reply-owner identity in the originating run store. Ordinary model
survivors keep their existing settlement eligibility. Off-path results stay
available for review. Linear appends remain compatible. Explicitly applying an
old result to a different path is new manual work.
An automatic wake for a queued chain can collect progress only from the exact
report IDs in its accepted batch. A same-chain report from a sibling path
or arriving after claim stays pending. The ordinary manual inbox reader
remains available.

Refuse `new_chat` with `mode="start"` from automatic work whose canonical
allowance root belongs to queued delegation. This includes a queued completion
wake and any automatic work sharing that root. Resolve lineage from the
trusted source run in its original AgentRuns store, even if receipt metadata is
missing. Refuse before preparing the approval or creating a conversation.
The native chat-start ledger also refuses preparation and acceptance for that
root. The source keeps its current allowance and eligibility. `mode="draft"`
continues to use the existing source, destination and confirmation checks.
The user can send manually from the new draft.

Filter off-path and missing-source results before selecting a chain from the
conversation's pending results. An older off-path result stays inspectable
while an eligible result in the same chat can proceed. Recheck path-blocked
results on actual branch selection or exact projection repair. Keep blocked
results out of the automatic retry loop until such a change. Missing or
deleted sources remain available for review without a claim.

Bind the exact source owners and session incarnation to the wake authorization.
Capture their path validity and a source revision under the store's mutation
boundary. Switching or rewinding branches, deleting or replacing a source and
closing or replacing the session invalidate prepared authority before mutation
can write, including operations whose durable write runs off the UI loop.
Switching away and back calls for a fresh path check.

The ledger acquires its SQLite write transaction first. Before it changes the
reservation or attempt, the worker atomically claims a short-lived commit
reservation against the captured source revision. The guard uses synchronized
ownership metadata only. It does no SQL, tree reads, callbacks or awaits.
A source mutation that registers first refuses the prepared wake and releases
its claim without a charge or chain pause. If the commit reservation wins,
source-invalidating mutations get a retryable busy result until the original
write and any required readback retire. The reservation is a token. No store mutex
spans SQLite work. A committed attempt keeps the charge. A proven rollback can
release the prepared claim. A commit exception requires exact attempt readback
from the original store. If readback is unavailable after the writer has
retired, leave the exact claim fenced for review and release the source
reservation so ordinary branch actions can proceed.

Revalidate the source after acceptance, during the owned publication of notice
and reply rows, and when native execution claims its first provider request.
After acceptance, loss of the source before provider entry leaves the charge
and undelivered result under interrupted-work review. Rows already published
stay on their original path. Stamping delivery requires the queued wake's
actual outcome and exact claim, independent of callback return.

## 8. Context, authority and supported configuration

Reuse the existing `ConsoleTurnConfigurationSnapshot` / `ConsoleTurnExecutionContext`
capture and resolution seams for the entry's owning session, never the visible
tab or a previous primary's mutable service fields. The snapshot includes
provider/model resolution, capabilities, generation settings, selected workspace
binding and locator identity, project-instruction configuration, base tool policy,
scratch generation, `tool_policy_profile_id` and `persona_policy_rules`. Do not
build a second queue-specific authority resolver. Revalidate existing live
authority and credentials at normal execution boundaries; never cache approval
decisions inside the queue.

Retain the owning live chat's immutable scratch snapshot and acquire its existing
generation-checked leases for every scratch consumer, including local file tools
and fallback run logs. Ordinary queue drain/navigation does not retire it; chat
close tombstones it before cancellation and rejects new leases while existing
work drains. A selected project binding keeps its explicit root and guards;
without one, use the chat's scratch under the existing tool policy, never
`[console] workspace_root`, cwd, or another chat's root. Scratch locators remain
process-local and are never added to durable launch receipts.

The child receives canonical task text, the fixed child system prompt plus the
selected definition's appended instructions, tool schemas/environment note, and
applicable ephemeral project instructions. It receives no inherited conversation
messages, summaries, private provider continuation, attachments, staged evidence,
persona/world-info history, or automatic RAG payload derived for a main turn.
The task-only label describes message inheritance, not a promise that permitted
tools cannot read authorized workspace resources. Tool restrictions still apply.
In particular, excluding persona prompt/history does not discard its narrowing
policy: resolve the owning workspace's permission profile with normal default
inheritance, then retain all existing deny/ask floors, definition-hash checks,
persona advertising restrictions and per-run call caps. A named definition may
only narrow that effective authority further.

Use existing explicit text/skill-reference validation without introducing a
main-model helper or silently expanding a reference into conversation context.
If a queued task depends on a skill execution path that ordinary depth-one
children cannot use, return an actionable pre-acceptance refusal. Do not route
that task through the main agent or give the child spawn/skill execution powers.

The selected definition only narrows the owning session's tool authority. Its own
tool list, when it has one, replaces the small default set of a chat with Full agent
tools off; an empty list means the chat's current tools (ADR-137, 2026-12-22).
Read-only bindings remain read-only. Startup and nested project instructions use
ADR-317's selected-binding/preflight boundaries and remain ephemeral. All child
tool approvals retain their own run identity and existing per-call review.
Project/provider consent required for this execution remains effective when the
session is not currently visible.

### Hook lifecycle

Keep queue submission origin separate from manual work-budget classification.
Direct queued dispatch does not fire manual-only `UserPromptSubmit` hooks or
reuse an earlier turn's hook output. Initialize/reuse the owning session's native
hook lifecycle and shared child wiring, including enabled v2 `SubagentStart`
constraints and required checkpoints. Apply permitted child-local hook context
through its existing bounded, untrusted-context path, not as inherited chat
history. No parallel hook dispatcher or weaker direct-launch policy is added.

Preserve `PreToolUse` deny-only guards before permission exemptions/review,
including fail-closed handling, plus ordinary `PostToolUse`, approval observation
and `SubagentStop` settlement with the actual child run identity. Required hook
initialization or child constraints must succeed before dependent execution;
refusal preserves unaccepted entries and cannot fall back to Main. Direct-child
completion does not synthesize a main-turn `Stop`. Real queued Main turns and
completion wakes retain their existing terminal hook behavior. Hook callbacks
and outstanding work retain their native lifecycle/resource owners.

### Supported configuration

MVP readiness requires native agent execution and background fleets enabled,
including compatible `max_live_subagents` and `subagents_outlive_turn` settings.
When settings disable that path, refuse before acceptance with the draft/entry
intact. Do not reinterpret a cap of one as a threaded fleet, run the child inline,
switch provider, or enable a disabled setting automatically. Definition model
overrides follow the existing provider/endpoint boundary.

Retain the existing admission refusal for staged attachments/evidence. A direct
dispatch must never consume composer state, one-shot prefill or staged riders.
For this MVP, a rider staged while waiting also pauses dispatch under ADR-098,
even though the direct child would not consume it; no second staging contract is
introduced. Task-only mode does not bypass existing context-epoch review.

## 9. Transcript, history, usage and review

Before acceptance, queued task text stays in the memory-only request custody.
AgentRunsDB retains its existing bounded, redacted task summary and execution
details. The delegated transcript projection is the durable copy of the exact
request for a saved Chat. Receipts and lifecycle diagnostics carry identities
without request text, instructions or credentials.

Show an accepted user-request record labeled "Delegated to <agent>" with its run
link. It uses stable message/run identity and carries explicit delegation origin.
It is a transcript record, not an assistant response. Main-agent provider-history
construction must exclude it as an outstanding user prompt so a later main turn
does not execute the same request again. The completion notice supplies the
bounded task/result attribution when the wake is admitted. Main-targeted entries
retain their normal user/assistant transcript behavior.

Treat the delegated request's text as an immutable record of accepted input.
Suppress Edit, Resend, Continue and Edit and Resend for that origin, and reject
the corresponding controller/store entry points before hooks, writes or model
calls. A delegated row at the end of the path cannot make Resend select an
earlier turn and clear the delegation's subtree. Apply these checks to live,
restored and promoted rows, including rows whose private run link was removed.
Ordinary copying, export and branch deletion remain available.

Fork Chat copies the literal delegated record with its origin and a new
message ID. Omit the run link from the copied row. The wake and result stay
with the original receipt and conversation. Preserve the origin through both
temporary and durable fork projection, including the fork-only metadata used
by a later Save and reopen. A copied row retains the same Main-history exclusion
and edit/replay restrictions. [ADR-334](../../../backlog/decisions/334-console-chat-fork-copy-and-authority-boundary.md)

Allocate the owner-message identity before acceptance and record it with the
source path. In a saved Chat use that exact ID for the persisted message row
and record its durable parent, using the existing native-to-persisted parent
mapping. In a Temporary Chat use the exact native message and parent IDs. The
store verifies the expected native leaf when appending. For a saved Chat, the
insert and cursor update share a transaction that compares the expected durable
cursor. Append idempotently after acceptance. Run storage and transcript storage
have separate transactions. The live owner can repair a failed projection
from the exact captured text after checking receipt and source. Release that
text when projection succeeds or ownership ends. On restart, reconcile an
existing persisted projection only if its message ID, run ID, origin,
conversation and parent/source match. If the row is absent or
unverifiable and the exact live input is gone, expose the receipt/result for
review with “Delegated request could not be restored.” Hold automatic delivery
and leave execution untouched. The summary, logs and result cannot reconstruct
the request. An exact projection on an inactive branch remains subject to the
normal source-path gate.

History restoration, prompt export and provider-payload builders must preserve
the distinction between a delegated request record and a normal user turn.
Retain ordinary user-authored export semantics; metadata projection is not a
second prompt execution path. Temporary sessions use their existing ephemeral
storage policy until explicit Save.

Delegated transcript rows stay local. Exclude them from immediate Chat Sync
publication and the committed-intent restore scan by their durable delegation
origin, including after Fork Chat or Save removes the run link. Exclude their
delete intents too. Otherwise syncable rows retain their own content and skip
local-only ancestors in outgoing parent hints and sequence counts. The local
transcript, export, branch relationships and wake authority continue to use
their original records.

Save and Save-and-send share the existing promotion reservation. Refuse
promotion with “Wait for background agent activity to finish before saving”
while an original temporary child is preparing, starting, executing or draining,
or an authorized completion wake holds prepared or accepted custody. Reserve
these operations and promotion mutually exclusively for the exact temporary
incarnation. A pending, unclaimed result can wait while Save takes its snapshot.
An unresolved launch attempt also holds the chat after its writer and worker
resources retire. Release that hold on verified rollback, or once the accepted
request's transcript projection settles. Unreadable or conflicting evidence keeps
it. It is separate from the child's own hold and from physical capacity. Close is
never blocked by either, and a late release cannot affect a replacement chat.
Transcript projection callbacks must hold the original temporary scope while
writing. Save and projection cannot mutate the tree concurrently.
The successful Save commits the existing transcript tree, including delegated
user text and completed wake notices/replies already in the tree. Preserve
delegation origin and omit the private run link on promoted request rows. The
snapshot preserves literal result text and attribution already in the transcript.
Child runs, receipts, steps, logs, saved-result records and allowances stay private.
Suppress fleet progress-sender capability for descendants of a queued completion
wake in a Temporary Chat. Enforce the restriction when the native sender is
bound, so that lineage cannot add private reports to the inbox that Save
promotes. Keep ordinary temporary fleet reports eligible for the existing
atomic promotion contribution.
On successful promotion retire the old temporary wake scope and its pending
deliveries before admitting saved work. A failed transaction keeps temporary
custody and pending eligibility. Late callbacks cannot write to the saved Chat.
If Save wins a race with queue dispatch, keep the unsent entry and recheck its
context through ordinary queue admission. Work accepted after Save gets the
saved Chat's durable store and its own chain.

Once accepted, the task moves from queue accounting to the fleet. An empty queue
does not imply all work is done. Keep the fleet running/approval indicators and
cross-session attention visible. Fleet history and details resolve temporary
results through the original live session incarnation and in-memory run store,
including when autowake is disabled. Closing or saving the Temporary Chat
revokes those inspection handles, including a history row selected before Save.
Retained continuations carry the originating run store and scope as well as
their route and transcript. Native resume requires the same run store before
returning the retained transcript to the caller or reading its frozen route,
seeding the child or reserving execution. Retained work in a queued chain also
requires the calling wake's authority for that chain and the retained source
owners on its current path. Check these before exposing the seed and again at
native child admission after any route setup. Saved branches share a store, so
store equality alone grants no continuation authority. Temporary continuation
also requires the exact live storage scope. Refuse a mismatch with “This
background agent can only be continued from its original run scope.”
In a Temporary Chat a turn never crosses between the in-memory run store and the
saved one, because its own steps would carry the other side's text. An ordinary
Main is told how many other background agents are running, without their names or
tasks, and neither side can steer the other's live agents. The user can still
steer and stop any of them from the agent list. In a saved Chat ordinary Main can
inspect or steer the live child through existing scoped controls. An authorized wake resumes under the existing automatic
budget and child gates. Save or close revokes temporary continuation authority.

Temporary completion discovery must survive a missed individual event while
the original Chat is live. After native drain or after the queue releases
ownership, coalesce a metadata-only pending-result check for the exact live
incarnation and pinned in-memory run store. Use the same confirmed-settlement
and survivor predicates as live intake. Stage only undelivered, unclaimed IDs
through the same deduplication and admission gates. The scan borrows the store
through its actual read, and revalidates the scope on the owner loop before
staging rows. While Save owns promotion, defer staging and admission. A
successful Save or close discards stale reads and hints. Rollback rechecks the
original scope. A failed check can retry on the next owner trigger without
polling. No restart recovery or persistent-store scan is needed for this path.
Child usage belongs to that child's accepted
run/request, not the previous main reply. Reuse ADR-131's durable run accounting
and existing billing separation. Never synthesize primary tokens or double-count
the child when a wake later reports its result.

The bridge's change-review scopes must cover a child launched without a primary.
Concurrent main/child file changes retain the existing shared-workspace
attribution limits; delegation does not allocate a worktree or isolate file
writes. Preserve aggregate/concurrent labels rather than claiming a diff belongs
exclusively to one agent when the evidence cannot establish that.

## 10. Pause, cancellation and lifecycle

| Action/event | Queue behavior | Accepted children |
| --- | --- | --- |
| Pause while only dispatching/waiting | Pause before the next claim; release idle primary reservation. | Continue. |
| Pause during a Main-agent turn | Existing pause-after-turn behavior. | Continue. |
| Remove/Clear | Remove waiting entries. Clear also retires the accepted projection gate once any in-flight write is reconciled. Starting claims stay locked until settled. | Unaffected. |
| Stop Main agent | Existing Stop plus queue pause. | Existing fleet stop policy applies. |
| Stop one child | Affect only that child; other entries retain their queue policy. | Revoke that child's outstanding approvals and request cancellation. |
| Stop all sub-agents | Pause dispatch and invalidate starting authorizations before cancellation. | Cancel all children in that conversation. |
| Confirmed session close | Tombstone queue before cancelling work and discarding unsent entries. | Cancel and retain actual resource ownership until cleanup finishes. |
| Leave Console | Existing count-aware queue discard and fleet survivor policy. | Accepted eligible survivors remain owned by the runtime. |
| Quit/process loss | Unsent memory-only entries are not restored. | Persistent accepted runs/results use existing interrupted-work recovery; no automatic relaunch. |

Stop all must pause even during a gap with zero live children but a delegated
entry waiting or starting. Child admission and cancel-all use the same lifecycle
generation and starting cancellation registration so a raced acceptance is
either prevented or included in cancellation.
Cancellation may not immediately release physical capacity. A later capacity
notification cannot override pause, closing, or shutdown.

A successfully accepted child that fails reports a fleet failure; its request
is not automatically retried by the queue. Explicit cancellation is reported as
a user decision and never causes the queue to recreate that task. Existing
manual fleet continuation/retry can create new work under fresh authority.

Persistent results remain discoverable without the original mounted screen or
attention badge. Active/uncertain work from a revoked runtime requires review,
following ADR-135. A completed result can enter ordinary pending delivery after
recovery proves its eligibility. Neither case restores the old unsent queue.
Keep the existing distinction between screen attachment and process restart.

## 11. Verification requirements for implementation

These are acceptance requirements, not claims of tests already run for this
feature. Use targeted registry, service/controller, real-SQLite and mounted
production-hierarchy UI tests. Use gated provider/tool doubles to prove ordering
and actual dispatch counts, then isolated live TUI verification for the visible
flows. A full-suite run requires the repository's explicit opt-in.

| Case | Required observable outcome |
| --- | --- |
| All entries target Main agent | Existing sequential acceptance, pause/retry and composer behavior remain intact. |
| Hook/response-rule followup, including forged or stale target edit/claim | Remains Main-only under its original input/receipt, automatic chain and counters; direct delegation refuses before resource acquisition and never creates a manual allowance. |
| Two delegated entries followed by Main | Launch acceptance preserves FIFO; Main can start while children are gated; no main-model call is made to launch a child. |
| First delegated projection is delayed or fails | Its child can enter the provider. The next named or Main claim waits for verified projection. Failure pauses with only unsent entries waiting. Repair and Resume produce one linear transcript with the accepted durable IDs and no second child launch. |
| Clear at zero unsent entries races an entered projection write | Clear prevents further writers. The gate remains until the exact write commits or rolls back and is reconciled. After release, a late callback cannot move the cursor or resume the queue. The accepted receipt and child remain. |
| Current main turn fails or is stopped | No queued entry starts until the existing recovery action permits it. |
| Enqueue races with the original turn ending | A named target is preserved or refused intact; never silently sent to Main. |
| Target edit races with claim | One revision wins; no mismatched text/agent pair or duplicate launch. |
| Definition rename, disable, delete/recreate | Stable ID governs resolution; disabled/missing target pauses without substitution. |
| Local or runtime child cap full | Head remains editable and later entries do not pass; no row/thread/allowance consumption. |
| Fleet cap held full with spare runtime capacity | Provisional cleanup and unrelated runtime/tool notifications do not sustain retries; the wait becomes quiet and one real fleet release permits one coalesced attempt. |
| Refused retry advances the queue revision on claim and return | Same wait token, one subscription and one initial race-closing recheck. Old callbacks are inert after retarget/reorder, context change, pause, Stop or close. |
| Cancelled worker still cleaning up | No new physical admission until real release, even if its fleet row is terminal. |
| Final child operation returns while cleanup outcome remains unproven | Pool removal emits one child availability event. The next waiter can claim the freed slot. Settlement and recovery still report the original uncertainty. |
| Release between refusal and wait registration | Subscribe/recheck observes release; queue cannot remain stranded. |
| Release in another conversation or retired owner | Waiting queue is retried on its event loop. |
| Primary capacity consumed while child wait released reservation | Child may launch; a later Main entry visibly waits and reacquires without bypassing FIFO. |
| Other primary finishes without a child/tool release | Existing primary-activity notification wakes the Main-head waiter; child/tool notifications are not required. |
| Effective capacity rises through Settings while every worker stays gated | Relevant fleet/runtime-child/primary waiter retries once from the saved settings change. Refused, unchanged or unrelated settings changes cause no attempt. |
| Two simultaneous capacity notifications | At most one drain/claim and one launch per entry. |
| DB acceptance commit fails | No child model/tool execution and no UI acceptance substitute; independently owned host preflight cannot authorize the child. |
| Acceptance write returns an exception | Proven rollback leaves the entry retryable. A committed matching receipt reconciles without worker entry on retry. Unreadable or conflicting readback holds review. |
| Resume after an unreadable acceptance outcome | Use the original store, run, message IDs and definition fingerprint. Verified rollback returns the same entry to paused waiting. A matching commit transfers it to projection once. Read failure or conflict leaves review in place. The reconciliation press acquires no capacity and starts no worker. |
| Start fails after accepted commit | Exactly one failed accepted run; resources unwind; no automatic queue retry. |
| Confirmed no-start with the Console still mounted | The launch owner publishes one confirmed completion after the terminal write. Once the projection and normal wake gates permit it, the result delivers without history reseed or restart. |
| Child finishes before receipt/UI callback | Receipt reconciles once; completion remains eligible despite having no model parent. |
| Callback/transcript write fails after launch, with exact live text retained | Repair uses the captured text and receipt/source once, even for text longer than the redacted run summary. Execution count stays at one. |
| Restart after accepted run, before or after transcript commit | A missing projection with no exact input is review-only, with no substitute transcript, wake or relaunch. An existing exact projection reconciles despite a lost callback. |
| Cold startup with an orphaned run or terminal status without confirmed settlement | Recovery makes the original result review-only. Pending discovery and direct claim both reject it. A confirmed terminal result with a valid projection remains eligible. |
| Queue empties but child runs or needs approval | Queue count is zero; fleet still shows running/waiting work with functioning controls. |
| Child completes behind draining/paused queue | Saved result and pending reason are visible; no implicit queue bypass. |
| Queue drains or remaining unsent entries are cleared | Normal queue gates release; accepted children/results remain; a wake starts only when ordinary admission permits it. |
| Autowake disabled, allowance exhausted or primary cap one | Saved output remains inspectable with an honest blocked reason; no yield control or budget/capacity bypass is offered. |
| Queued automatic lineage calls `new_chat(mode="start")` | Refuses before approval, target creation or provider dispatch. Direct ledger preparation and acceptance refuse without changing the source allowance. Draft and ordinary primary start retain their existing permission checks. |
| New result arrives during a completion wake | It remains pending; it is not accidentally marked delivered with the accepted batch. |
| Background session/provider/workspace changes | The owning-session snapshot and fresh project/permission checks govern execution. |
| Parentless child, logging enabled/disabled | Enabled logs bind and finalize under the actual child run and admitted authority; disabled logs do not block work; no prior-primary writer or fictitious parent is used. |
| Child-only preparation and teardown overlap a Main turn | No assistant generation, primary stream or primary publication for the child. Main keeps its exact service, provider stream and shutdown ownership. Fleet controls can still reach the child. |
| Parentless progress and steering | No fabricated supervisor/peer sender is created; fleet status, steering, saved output and completion delivery still function. |
| Temporary queued wake and descendant overlap ordinary native work | Exact sources, service, ledger, worker and settlement use the original in-memory DB and chain; ordinary work uses its own durable store and chain. |
| Two live chats, queue drain and chat close | Each child uses its owning scratch generation; drain retains it, close rejects new leases and defers cleanup until real users release it; no global-root fallback or durable scratch locator. |
| Workspace profile and persona floors with task-only context | Named-profile inheritance, deny/ask floors, definition hashes, advertising restrictions and per-run call caps remain enforced without injecting persona history. |
| Queued child under legacy and v2 hooks | No manual-only UserPromptSubmit or synthetic main Stop; actual child constraints, guards, approval observation and SubagentStop retain native origin, identities and failure behavior. |
| Required hook setup/constraint refuses | No dependent model/tool execution or Main fallback; pre-acceptance entry remains intact and all acquired resources unwind honestly. |
| Task-only provider payload capture | No history, summary, continuation or staged rider is inherited; applicable ephemeral guidance remains correctly scoped. |
| Delegated request restored/exported and a Main turn starts | User provenance is retained, but task text is not replayed as a pending Main-agent request. |
| Attempt Edit, Resend, Continue or Edit and Resend on a delegated row | Live, restored and promoted rows retain their original content. No hook, new branch, subtree trim, provider call or child relaunch occurs. Copy and export still work. |
| Fork a path containing a delegated request, Save or reopen, then send to Main | The copy keeps origin and literal text with no original run link or wake claim. Main excludes it and replay actions refuse. The original receipt still addresses its original row. |
| Branch changed after launch | Off-path result remains saved for review, with no automatic delivery into the new branch. |
| Older result is off-path and a later result is eligible in the same chat | The later result delivers once, with no claim or hot retry for the older result. Selecting the older result's original branch requests a fresh path check. |
| Branch switches while the wake waits for the SQLite write slot | The in-transaction source guard refuses the prepared wake. The attempt aborts with no charge, chain pause, transcript write or provider call. A branch mutation arriving after the commit reservation retries after the writer settles. |
| Branch switches after wake ledger acceptance or after notice publication | No wake provider dispatch, notice or reply on the replacement branch, or delivered stamp. An already published wake remains on the original path. The accepted charge and undelivered result enter review. |
| A wake descendant settles or reports progress on a different active branch | Live intake and persistent discovery preserve its queued source and spawning wake owner. A sibling sharing only the request cannot claim the result or report. The original branch can deliver it once. |
| An eligible queued wake calls the progress reader with an unclaimed same-chain report pending | The reader collects only accepted report IDs. An off-path or later report stays pending and its body stays out of the tool result. |
| Stop all races with a waiting/starting entry | Queue pauses first; no replacement child starts after cancellation. |
| Stop All lands after the accepted run commits but before per-handle cancellation is attached | The starting registration receives cancellation, the accepted run settles without execution, and no queued entry, provider request or tool call is recreated. |
| Reopen/remount/restart, with lost badges | Persistent accepted results remain discoverable; uncertain execution is never replayed; unsent queue is absent. |
| Ephemeral conversation | Acceptance remains idempotent in process and produces no newly durable user/task state. |
| Inspect a settled temporary result with autowake off | Fleet history and details show it in the original live chat after worker drain. A different, saved or closed incarnation cannot resolve it, including from a stale picker callback. |
| Resume a private retained child from ordinary Main or from its authorized temporary wake | Cross-store resume refuses before route lookup or new run construction. The authorized same-store resume retains its temporary scope, frozen route and chain budget. |
| Resume a retained queued child from another branch in the same saved store | The call refuses before reading retained text or route, or reserving execution. The authorized wake on the original path can resume it once under the original chain. |
| A proven temporary settlement loses its individual event | Drain or queue release discovers it from the pinned store once. A late duplicate cannot deliver again. A read returning after Save or close cannot stage work for a replacement scope. |
| Save while a temporary child prepares, runs or drains, or a wake holds custody | Save and Save-and-send refuse with a retryable explanation. An active Save also prevents new admission to that temporary scope. |
| Save after temporary custody drains, with another result pending | Existing transcript text keeps delegation origin with no private run link. The old wake cannot add a durable notice or reply. Durable run/receipt/log/allowance data appears only for newly accepted saved work. A failed Save preserves the original store and pending eligibility. |
| Temporary queued-wake descendant attempts a fleet progress report before Save | The private lineage cannot bind a native progress sender or produce an inbox report. Save still persists ordinary temporary progress and retires pending wakes for the private lineage. |
| Usage and change-review | Direct run stays inspectable without a primary parent; no duplicate billing or false exclusive change attribution. |

## 12. Delivery boundaries and review record

Implementation planning should sequence independently verifiable changes around
accepted-run provenance/recovery, reusable child execution, queue admission and
capacity waits, and the target/saved-result UI. Each implementation task must
read its Backlog record and link ADR-137. Keep the feature unavailable until its
complete acceptance-to-result path is integrated; an exposed target picker with
no working recovery/cancellation path is not a shippable slice.

No cross-provider agent routing, shared run ownership across forks, durable waiting queue,
dependency graph, nested delegation, automatic executor selection, new workspace
isolation, explicit queue-yield control, or separate worker subsystem is included.
Dependencies on the existing fleet contracts must be rechecked before coding.

The design review identified seven gaps. Their resolutions are launch/chain
provenance (sections 4 and 7), queue/wake arbitration (6 and 7), pre-enqueue target
selection and stable definition identity (2 and 4), acceptance receipts (5),
physical capacity waiting (6), session authority (8), and stop ordering (10).
Additional review covers provider-history exclusion, source-path recovery,
temporary conversations, usage and change-review ownership (7 through 11).

The 2026-11-07 revisions specify parentless logging and messaging, scratch and
permission policy, native hooks, user-only delegation, blocker-specific waits
and the deferred queue-yield control.

The 2026-12-11 reviews specify ordered projection and Clear reconciliation
(5, 9), confirmed settlement and branch-aware wake selection (7), actual
capacity release and settings publication (6), child-only preparation and
starting cancellation (3, 5), immutable delegated records and temporary
storage, inspection and progress boundaries (9). They also cover exact store
custody and retained continuation, fork metadata, live no-start settlement
and post-commit exception reconciliation. This revision specifies ledger and
source-mutation ordering, source ownership for queued descendants and retained
continuations, and live Temporary Chat catch-up. The plan links these contracts
to targeted regression cases. Implementation requires explicit user approval.
