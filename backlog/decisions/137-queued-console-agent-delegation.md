# ADR-137: Direct delegation of queued Console prompts

- Status: Proposed. Implementation is on hold pending review.
- Date: 2026-09-08
- Last revised: 2026-12-11 (acceptance recovery, source-path fencing, capacity waits, Temporary Chat Save and native launcher).
- Design task: [TASK-32472](../tasks/task-32472%20-%20Specify-direct-delegation-of-queued-Console-prompts.md)
- Spec: [Queued agent delegation](../../Docs/superpowers/specs/2026-09-08-task-32050-queued-agent-delegation-design.md)
- Proposed amendments: [ADR-098](098-visible-bounded-console-prompt-queue.md) for mixed-target admission/reservations, [ADR-134](134-fleet-admission-and-automatic-work-budgets.md) for direct user-child provenance, and [ADR-135](135-fleet-completion-delivery-and-crash-recovery.md) for parentless completion eligibility and recovery.
- Preserves: [ADR-317](317-console-project-instruction-local-state-and-preflight.md) authority/context boundary and [ADR-131](131-durable-agent-budget-accounting.md) accounting separation.
- Implementation plan: [Queued sub-agent delegation](../../Docs/superpowers/plans/2026-11-07-queued-subagent-delegation.md) (execution not started).
- Also preserves: [ADR-325](325-workspace-assistant-defaults.md) permission profiles/persona floors, [ADR-082](082-console-per-chat-private-scratch-space.md) scratch authority, [ADR-345](345-console-run-hooks.md)/[ADR-163](163-expanded-console-hook-runtime.md) native hooks, and [ADR-356](356-native-phase-orchestration-runtime-ownership.md) native launch ownership.
- Fork copies preserve the authority boundary in [ADR-334](334-console-chat-fork-copy-and-authority-boundary.md).

## Context

The current prompt queue admits text behind an accepted main turn and drains
separate Main-agent turns in FIFO order. Native fleet children are created from
an active model run and inherit its parent and work-chain identity. The user
wants to select a named agent for a queued request and have that agent execute
the task directly in the background. They selected launch-and-continue behavior,
task-only conversational context, supervisor wake on completion, and waiting
at the queue head when child capacity is unavailable.

Source review found that a new launch entry point alone is insufficient:

- Durable pending-result queries and chain validation currently depend on parent
  runs. A child without a parent is not automatically covered by those queries.
- Queue ownership blocks completion wakes even when the queue is paused.
- Selecting a target only after enqueueing can race with Main-agent dispatch.
- Thread launch, run persistence and UI callbacks have different failure points.
- Physical resource leases may remain occupied after a logical cancellation.
- Children inherit context/authority and resource cleanup from their spawning
  service; a direct child needs those owners without a primary model call.
- Stop-all currently cancels live fleet work; automatic queue launches could
  immediately replace those children unless dispatch is paused first.

Recheck the ADR-134/135 contracts on the execution branch. The implementation
plan identifies the committed source baseline used for this decision.

## Decision

### Route requests through the existing fleet

Add an explicit per-entry Main/Named-agent target, keyed by stable definition
identity. Offer selection before enqueueing as well as revision-checked edits
to waiting entries. Main remains the default; reset the next draft's target
after successful enqueue. Missing/disabled definitions refuse without consuming
the entry, and a deleted/recreated name cannot silently substitute another agent.

Named targets apply only to trusted user-authored queue entries. Hook and
response-rule machine followups remain Main-only, with their original input,
receipt, origin, chain and counters. Target editing, dispatch and acceptance
check the existing coordinator-owned provenance; UI flags and text confer no
user authorship. A forged/stale named target refuses before direct-launch
preflight or reservations, never by discarding machine authority and minting a
new manual allowance.

The queue registry/coordinator owns ordering and acceptance. A shared child-launch
service behind the existing bridge owns configuration and actual execution.
Fleet handles, approvals, cancellation, client lifelines, run logs, retained
continuations, accounting and change review retain their existing owners.
Do not ask a model to delegate, manufacture a primary run, or add another worker
subsystem.

Reuse `AgentService._compose_native_child` and `_launch_prepared_child_result`
in `Agents/agent_native_execution.py`. Commit queued acceptance at the shared
tail's run-create seam, then reuse native child registration, start and drain.
Share the owning-session resource preparation through a child-only entry.
Assistant generation, primary publication and primary teardown stay with Main.
Pin the exact run DB from native source issuance through service creation,
worker borrow and settlement verification. Temporary delegations and their
wakes use the original live in-memory owner. The bridge-wide default and
configured definition roster remain available to ordinary work.
A parentless child binds its optional native log writer to its accepted run as
the log-tree root and owns final flush under admitted storage authority. Model
children keep their shared-parent logs. Without a real parent, mint no supervisor
or peer sender requiring one. Fleet status, steering, saved output and completion
delivery remain available. Never use a dummy primary or the last main run to
satisfy these interfaces. Disabled logging remains supported.

Only an already admitted visible queue can dispatch this way. A named-target
draft racing with queue teardown is retained/refused intact; it cannot fall back
to a Main-agent send. Idle named-agent launches and slash-command changes are
outside this decision.

### Establish independent accepted-work provenance

A directly delegated user request is a child execution with explicit queued-user
launch origin and its own work-chain identity. It has no fictitious model parent.
It receives manual admission classification, a contained child budget and
depth-one restrictions. Its completion wakes and automatic descendants consume
the finite allowance of that same chain. Old survivors keep their own chains.

Persist a unique accepted queue-entry/run association, source owner/path,
definition identity/fingerprint and runtime ownership in AgentRunsDB. Create the
chain and accepted run association atomically under the existing durable fence
policy before starting child model/tool work. Existing host preflight, including
required hook setup, keeps its own native authority/resource ownership and cannot
authorize child execution. Use the accepted run as the receipt;
waiting queue bodies remain memory-only. Allocate the actual schema version at
implementation time.

Repeated launch requests may return the existing receipt but cannot obtain
execution authority again. Proven pre-acceptance capacity/refusal releases any
partial reservations and preserves the queue entry. Failure to start after an
accepted commit becomes a failed child, not an automatically retried queue item.
Unknown ownership/outcome requires review. Repairing a callback or transcript
projection cannot rerun the task. These are acceptance/replay rules, not an
exactly-once guarantee for external tool side effects.

Resolve acceptance exceptions against the captured store after the original
write returns. Proven rollback can permit a retry. A matching committed receipt
permits reconciliation only, and unreadable or conflicting readback keeps the
queue in review. The native owner may settle a committed run after proving no
worker entered.

### Preserve FIFO while releasing unused primary capacity

The first queued entry still waits for the current Main-agent turn's successful
completion. Remove a delegated entry from the unsent count at acceptance. Keep
next-generation ownership until its transcript projection confirms the exact
source and receipt ID. The child can run while projection settles. Projection
failure pauses the queue with the accepted child still owned by the fleet. Later
Main-agent entries have no implicit dependency on earlier child results.
At zero unsent entries, Clear can still retire a projection gate. It revokes
further writes, then waits for an entered writer's commit or rollback to be
reconciled before releasing generation ownership. The accepted child is unaffected.

When the head is blocked on child capacity, keep it at the head and release the
unused primary reservation. Observe both the conversation cap and actual shared
runtime leases. A relevant physical release triggers atomic re-admission through
the queue's event loop, including releases in other conversations. Subscribe and
recheck to avoid losing a release event; coalesce to one drain per session.

Wait on the specific blocker: conversation fleet, runtime child capacity or
primary capacity. Releasing a provisional runtime lease after fleet refusal
does not relieve the fleet blocker and cannot trigger another attempt. Retain
one wait identity/subscription across refused retries, perform the race-closing
recheck only when entering a new wait, and validate the token and current head
in each callback. The token is scoped to the session incarnation/lifecycle,
head, target and blocker. Claim/return/reservation revisions are for queue CAS
and preserve that token. Head edits, context/blocker changes and queue controls
that invalidate the wait retire its subscription. Primary waits observe existing
controller occupancy/limit changes. A draining queue with a released reservation
keeps priority and can admit named children while its Main-only entries wait
for a primary slot.
Child availability changes when a child owner leaves the capacity pool.
The drain proof remains a separate fact for recovery and settlement.

Successful Console Behavior Save and Advanced Config Apply/Reload notify the
existing runtime to refresh effective caps in place. A relevant increase wakes
the matching waiter even if every worker stays active. Raw file edits apply on
reload or the next ordinary retry.

After a delegation wait, a later Main-agent entry automatically reacquires a
primary slot or remains visibly waiting for it. This amends ADR-098 only for an
already admitted queue that released its reservation during delegation. It does
not queue an idle session's otherwise-refused manual send. All-Main queues keep
their existing reservation behavior.

### Reuse bounded completion delivery without a queue exception

Queued-user eligibility requires accepted launch provenance, chain, an exact
transcript projection on the source path, and a terminal result confirmed by
the native acceptance owner. Store `queued_settled_at` with the authoritative
terminal write. Live intake, persistent discovery and claim all require it.
The launch owner publishes confirmed no-start settlement after the terminal
write when no worker entered. Eligible no-start results can wake in the live
chat without history reseeding or restart.
An orphan-repaired `error` or other terminal row without proof enters the
existing interrupted-work review state on recovery, with saved inspection and
no automatic wake or relaunch. Its notice ends once the chat's run history has
shown the user that run with its present status (TASK-48452): the run's
`wake_delivered_at`, which no wake can ever set, records that, so later starts do
not announce it again. An end that went to review while the app ran is closed the
same way; an agent of this app run that has not ended is left alone. The review
also reaches a Temporary Chat's private store, but the Console shows no Agent
section state there yet (TASK-48480). Keep the in-turn/survivor distinction for model
children and ADR-135's same-chain batching, limits and claims.

Automatic wakes wait behind queued work, including a paused queue. Show saved
results and the queue-priority reason. The MVP defers "Handle ready results";
there is no scoped grant or exception at either scheduler or acceptance gate.
Users can inspect fleet output and use existing Resume or Remove/Clear controls
to let the queue finish or release ownership. Clear removes unsent entries and
can retire the exact projection gate after any entered write returns.

After queue ownership releases, normal draft priority, approvals, source-path
validity, autowake configuration, manual primary reserve and finite automatic
budgets still govern delivery. Disabled autowake, exhausted allowance or a
primary cap of one can leave results saved for review; show the reason without
resetting limits or promising an immediate wake. Later results remain a separate
batch under ADR-135.

Results from an off-path/deleted source remain saved for review. Automatic
delivery resolves the queue receipt through the immutable chain root, even
after its own result has been delivered. A descendant completion or progress
report also requires its spawning wake's reply owner on the active path.
Screen candidates before selecting a chain and recheck each selected item.
Projection repair or branch selection can make a blocked item eligible.
The progress reader for an accepted queued wake uses its exact claimed report
IDs so the shared inbox cannot supply off-path or later reports to that wake.

The canonical queued allowance root blocks `new_chat(mode="start")` before
approval or target creation, including automatic work sharing that root. The
native chat-start ledger enforces the same restriction. Draft creation retains
its existing permission checks and a user can send from the resulting draft.

After acquiring the SQLite write slot, wake acceptance atomically reserves the
current source revision before committing the charge. An earlier source
mutation invalidates the prepared wake and releases its claim without a
charge. A later source mutation can retry after the commit outcome is known.
No source mutex spans SQLite work. Reconcile a raised write using the exact
attempt in its original ledger. Recheck the source during transcript
publication and provider entry. A refusal after acceptance keeps the charge
and undelivered result under review.

### Resolve authority from the owning session

Reuse the existing Console configuration/execution-context capture and resolution
from the owning session at dispatch. Include provider/model/workspace/tool policy,
project binding identity/consent, the live chat's scratch generation, workspace
permission profile and persona policy rules. Retain generation-checked scratch
leases, normal profile inheritance, deny/ask and definition-hash floors,
advertising restrictions and per-run call caps. The named definition may narrow
this authority, never widen it; task-only context does not remove policy.

Owner ruling, 2026-12-22: a named agent gets its own tool list when its definition
has one, otherwise the chat's current tools. A list replaces only the small default
set that a chat offers while Full agent tools is off. Tools switched off for the
chat, deny/ask and persona rules, workspace scope and the availability of each tool
still apply, and actions that no list can name (new and forked chats, skill install
and scripts, worktree merge) stay off when the chat's Full agent tools is off.
Revalidate live permissions and cancellation at existing boundaries. No parallel
authority resolver, global/cwd root fallback or persisted scratch locator is added.
Queue drain/navigation retains live scratch; chat close tombstones it before
cancellation and defers deletion until existing leases drain (ADR-082).

Task-only means no inherited conversation history, summary, private continuation,
staged attachments/evidence or Main-agent RAG payload. The fixed child prompt,
definition instructions, tool protocol and permitted ephemeral project guidance
still apply. It does not imply filesystem isolation from authorized resources.
Keep existing staging refusals and depth-one skill/spawn restrictions. Unsupported
background fleet configuration refuses visibly; it never falls back to inline
execution or changes settings automatically.

### Preserve native hook origin and lifecycle

Manual budget classification is not manual submission origin. Queued direct
launches do not fire manual-only `UserPromptSubmit` or reuse previous hook output.
Use the owning session's native hook lifecycle and shared child wiring, including
enabled v2 initialization, `SubagentStart` constraints and required checkpoints.
Permitted child-local hook context keeps its bounded, untrusted provenance.
Preserve deny-only/fail-closed `PreToolUse`, post-tool and approval observation,
and `SubagentStop` with the actual child run identity. Required hook failure
prevents dependent execution; pre-acceptance refusal preserves the entry without
Main fallback. Direct-child completion emits no fictitious main-turn `Stop`.
Real queued Main turns and wakes keep their existing terminal hooks. Hook work
retains its native resource and settlement owners; no alternate dispatcher is added.

### Keep controls and projections honest

At acceptance, show a user-request record labeled with its delegated agent and
run link. A Chatbook export keeps the label and drops the link, so an imported
request still stays out of Main's prompts. Exclude this record from pending Main-agent provider prompts to prevent
duplicate execution. Preserve origin through history and export. Repair a missing
projection while the exact live text and source are still available. After
restart only an existing projection matching receipt and source can reconcile.
Keep a receipt/result with missing or unverifiable projection review-only when
the live text is gone. Clearing an unwritten projection does the same: the agent
keeps running, and its result is listed for review instead of waiting for a branch
that cannot exist. Check the saved chat's cursor before launch, so a copy that
another window moved on starts no agent. AgentRunsDB's redacted task summary stays bounded and
serves as a label. Transcript and run storage keep their separate transactions.
The receipt's message ID is the durable transcript row ID for a saved Chat.
The transcript write compares the expected cursor and updates it with the row.
Keep delegated request text immutable. Suppress Edit and Main replay actions
in the UI and refuse them in the controller and store for live, restored and
promoted records. Copy and export retain the original text.
Fork Chat copies the origin and literal text under a new message ID without a
run link, including when the fork is later saved or reopened. The original
conversation retains the receipt and wake authority.
Delegated rows stay local. Both immediate Chat Sync and durable intent
reconciliation exclude their origin, including copied rows and tombstones.
Ordinary rows can still sync across a local-only row in their ancestry.

Accepted children remain visible and cancellable after queue count reaches zero.
Usage belongs to their own runs; reporting a result does not rebill it. Child-only
work retains client/resource and change-review ownership without a primary run.
Shared-workspace changes retain existing concurrent-attribution limits.

Stop-all pauses dispatch and seals starting registrations before cancelling
children. Register each starting cancellation event before acceptance and carry
it through fleet attachment to first dispatch. Stop All and close can signal
the same event before a handle owns cancellation. Individual cancellation affects
that child only. Pause affects future dispatch. Close tombstones the queue first.
Capacity release never overrides pause/close. Accepted failures and explicit
cancellation do not recreate queue entries automatically.

Ambiguous acceptance retains the original attempt, exact claimed input and
original run store under the queue's review fence. Resume reads the original
attempt after its writer retires and compares the receipt and definition
fingerprint in the same observation. A matching commit goes to projection.
Only proved rollback or no write allows the original entry to return to paused
waiting. A read failure or conflict retains review. The reconciliation press
cannot start a worker or reserve capacity.

A queued prompt whose send to Main is unfinished (at a decision card, or being
retried from one) keeps Main as its target, Continue never sends a named entry to
Main, and no named entry starts while such a send is unresolved.

A result whose end could not be proved is not delivered. When its delivery comes
due, its chain goes to review with the status and reason the restart audit uses.
While automatic wakes are off it waits until they are on, or for that audit. An end
whose record was never written waits for the audit. After a failed audit no queued
agent starts, in any chat, until the next app start.

Unsent queues keep ADR-098's memory-only lifetime. Accepted persistent work uses
existing run/result storage and conservative recovery, with no automatic replay
of uncertain execution. Ephemeral conversations use equivalent process-local
acceptance and pin child/wake custody to the original in-memory store. Fleet
history and details use that store for the original live incarnation, including
after child drain with autowake disabled. Coalesced checks after native drain
and queue release can discover a proven result when the individual event was
missed. They use only the pinned live store and normal wake gates. Discard any
late scan after Save or close. A failed Save rechecks the original scope.
Native wake descendants in that
temporary lineage cannot bind a progress sender. The ordinary temporary inbox
promotion remains available. Save and
Save-and-send share a promotion reservation with that custody and refuse while
a child or prepared/accepted wake owns it. A successful Save includes the
existing transcript tree, preserving delegation origin and stripping private
run links. Retire undelivered temporary wakes at commit. Private runs, logs,
results and allowances stay outside the saved Chat, and late callbacks cannot
add a wake notice or reply. A failed Save preserves the original scope. Newly
accepted saved work gets a durable store and its own chain.

Retained continuation requires the original run store. For queued work, it
also requires a wake authorized for the original chain and the retained
source owners on its active path. Check before transcript or route access and
again before child admission. Temporary work additionally requires the
original live scope, which Save or close revokes. In a Temporary Chat no turn
reads or steers an agent whose run is in the other store: a turn's own steps are
kept, so they would carry that agent's text across. An ordinary Main there is only
told how many private agents are running. In a saved Chat, ordinary Main can inspect
or steer the live child through existing controls.

## Alternatives considered

| Alternative | Reason not selected |
| --- | --- |
| Synthetic main-agent delegation prompt | Requires a main-model call and makes the chosen executor depend on model compliance. |
| Independent queued-worker subsystem | Duplicates execution, permissions, resource lifetime, cancellation and recovery contracts. |
| Attach new work to the previous primary | Misrepresents user-request lineage, budgets and supersession. |
| Create a dummy primary row | Avoids updating parent assumptions by introducing a model run that never happened. |
| Persist the entire waiting queue | Adds restart replay and private unsent-text storage beyond the selected scope. |
| Let later entries pass a blocked head | Violates the selected FIFO behavior. |
| Hold a primary slot throughout child-capacity waits | Occupies capacity with no primary execution and delays unrelated manual/wake work. |
| Automatically let wakes interrupt the queue | Changes next-turn ownership and can surprise a user who paused queued work. |
| Handle ready results with a one-shot queue exception | Deferred from MVP: adds two-gate scheduling/grant races without solving disabled autowake, exhausted budgets or the cap-one manual reserve. Saved output and ordinary post-queue delivery cover the selected scope. |
| Resolve agent definitions solely by name | Deletion/recreation can silently route work to a different definition. |
| Rerun after missing callback or uncertain start | Can repeat tools already executed; durable acceptance is the authority. |

## Consequences and validation

The change needs explicit accepted-run provenance, schema migration, shared
launch machinery, capacity-release notification, preserved queue/wake priority and
target/saved-result presentation. It is an architectural feature, not a target field alone.
An approved implementation plan must keep those boundaries coordinated.

The specification's acceptance matrix covers mixed FIFO dispatch, target/close
races, fast completion, failed acceptance/start, duplicate callbacks, physical
cleanup, cross-conversation release, ordinary post-queue wakes, branch changes,
parentless logs/progress, scratch isolation, profile/persona floors, hook origin
and failure, Main-only machine followups, provisional-release retry suppression,
primary-only release, ephemeral sessions, usage and restart recovery. Tests must observe
actual child/main dispatch counts and durable state, followed by isolated live
TUI verification. Documentation-only review is not execution evidence.

The 2026-11-07 revision defers the queue-yield action. The 2026-12-11 revisions
specify projection ordering and Clear, early cancellation registration,
immutable request records, branch-aware wake selection, capacity retirement,
and temporary inspection and progress boundaries. They also specify exact
native run-store custody, fork origin, retained continuation, live no-start
settlement and acceptance readback. The latest review adds contention at the
wake ledger's commit boundary, descendant source ownership and Temporary Chat
catch-up after a lost completion event. ADR-137 remains Proposed.

This proposed ADR does not yet supersede or edit the accepted decisions it
amends. After user review, update their metadata/references as appropriate while
preserving their historical decision text. Recheck task/ADR number uniqueness on
the implementation branch before merge.
