# Notes Import Safety and Interrupted-Approval Recovery

**Date:** 2026-08-23

**Task:** [TASK-21533](../../../backlog/tasks/task-21533%20-%20Fail-closed-destructive-Notes-import-replacement-and-recover-interrupted-approvals.md)

**Reviewed against dev:** 2026-09-07 at `29442a160`

**Status:** Revised after current-dev review

## Problem

The shipped one-time Database Notes import flow exposes **Update existing** with
an independently selectable **Replace note content** effect. Review shows a
bounded diff, but execution overwrites the current note body and the durable
receipt stores only identifiers, digests, states, and counts. It stores no prior
note content and offers no Undo or restore path. A user can therefore approve an
irreversible destructive replacement even though the approved umbrella design
and ADR-055 require that replacement to be reversible.

The same flow also loses recovery authority when execution raises after the
durable receipt session has entered `RUNNING`. The controller restores the
pre-approval review snapshot. Approving again creates a new approval identifier,
while the original durable session and any completed effects remain under the
old identifier. Because created note and folder identities are derived from the
approval identifier, this can strand the interrupted session and duplicate work.

## Goals

- Prevent the production Import-once flow from authorizing note-content
  replacement until recovery bytes and Undo/restore exist.
- Keep the useful, non-destructive **Update existing** case that adds the imported
  manual folder placement without changing note content.
- Recover an interrupted durable session under the exact immutable approved plan
  and approval identifier.
- Keep recovery output count-only and free of note bodies, source paths, raw
  exceptions, and other private values.
- Fence late recovery so superseded or unmounted workflow authority cannot
  republish stale state.

## Non-goals

- This slice does not add recovery-content storage, Undo, or content replacement.
- It does not change the durable receipt schema, Notes schema, lasting-sync
  journal, or server-backed Notes contract.
- It does not broaden Import once beyond local Database Notes.
- It does not reconstruct or resume an approved import after process restart.
  TASK-19003 intentionally guarantees revisitable authority only within the
  current application session, and the content-free receipt ledger cannot
  reconstruct the source-bound approved plan. Restart recovery requires a
  separately designed persisted-authority boundary.

## Design

### 1. Fail closed for destructive replacement

The review keeps **Update existing** for exact or user-confirmed matches, but in
this release it means a folder-placement-only update:

- `replace_content` is always `False` in review state reachable from the Library
  controller.
- The action is labeled **Update existing — folder only**. Selecting it defaults
  to `add_membership=True`, not content replacement.
- **Add folder placement** remains visible as the selected effect but is not a
  second toggle. To decline that effect, the user chooses **Skip** or **Import as
  new**. This preserves the plan invariant that Update existing always has at
  least one approved effect.
- The **Replace note content** control is disabled and accompanied by persistent
  in-step copy: replacement is unavailable because this import cannot yet restore
  the previous note content.
- The bounded before/after diff may remain as an ephemeral explanation of the
  detected change, but it is never serialized and cannot grant replacement
  authority.

The Library controller's production admission boundary revalidates every item
immediately before calling the injected approval function and revalidates the
returned `ApprovedNoteImportPlan` before changing state or scheduling execution.
Any plan carrying `replace_content=True` is rejected, even if a caller bypasses
or races the presentation controls or an injected approval function returns
different authority. This is the fail-closed invariant. The shared approval
model, receipt repository, and executor keep their existing replacement contract
for future recovery work and focused lower-level tests; destructive replacement
is not reachable through the production Library controller.

### 2. Preserve exact authority after interruption

Each admitted execution receives a private operation token tied to the exact
`ApprovedNoteImportPlan`. The token, approval identifier, and current approved
plan must still match before any asynchronous progress, recovery, receipt, error,
or refresh result mutates controller state.

If execution raises, the controller inspects the durable receipt repository using
the original approval identifier:

1. If no session exists, execution failed before durable admission. The
   controller returns to the original review state with safe retry copy. A later
   approval may create a new identifier because no durable effects exist under
   the old one.
2. If a session exists, the controller aggregates its count-only receipt and
   enters the in-memory `INTERRUPTED` workflow phase while retaining the exact
   approved plan. A `RUNNING` receipt with unfinished work is presented as
   **Import interrupted** with **Retry unfinished**; it is not described as an
   unknown or completed import.
3. Retry invokes `retry_failed` with the retained `ApprovedNoteImportPlan`.
   Existing applied effects are reconciled from the durable ledger and only
   unfinished or retryable effects run. No new approval identifier is generated.
4. If durable inspection itself is temporarily unavailable, the controller enters
   `INTERRUPTED` with no receipt and keeps the exact approved plan. It does not
   grant fresh approval authority. **Retry recovery** uses the same approved plan
   and lets the repository reconcile or create its session safely.

Raw exception text is never projected or logged by this flow. User copy states
what can safely be done next without claiming whether an unobserved effect ran.

`NoteImportPhase.INTERRUPTED` is application-session state, not a persisted
session state. It requires an approved plan, accepts an optional count-only
receipt, cannot be approved again, and permits retry when either the receipt has
unfinished/retryable work or receipt inspection was unavailable. Beginning a
retry moves back to `IMPORTING` without changing the approval identifier.

### 3. Lifecycle and stale-result fencing

Starting a new selection or resetting the workflow is rejected while the phase is
`IMPORTING` or `INTERRUPTED`; unresolved authority cannot be discarded or replaced
by a fresh approval. Ordinary Library route changes retain the controller and its
exact authority while the existing screen publication guard avoids off-route DOM
updates.

The controller owns one admitted task and exposes an awaited shutdown operation.
Shutdown requests cooperative cancellation, joins admitted off-thread work through
receipt return or durable recovery inspection, and only then invalidates the
operation token and publication callbacks. Full owner disposal cannot leave a
worker publishing or refreshing through a detached screen.

Recovery checks the operation token, approval identity, current approved plan,
and disposal state both before and after every await or worker boundary. A stale
result may complete repository work, but it cannot replace newer controller state,
publish into an unmounted owner, restore old focus, or trigger a stale Notes/tree
refresh.

Cancellation remains cooperative. A cancelled await still joins admitted
off-thread execution long enough to reach either a returned receipt or the same
durable recovery inspection. Invalidating presentation authority never cancels or
relabels already-persisted effects.

### 4. State and copy

No persisted schema changes are required. The workflow adds the in-memory
`INTERRUPTED` phase and projects these distinct states:

- review failure before durable admission;
- active import;
- interrupted durable import with retry available;
- temporarily unobservable interrupted import retaining exact authority; and
- settled completed, cancelled, or needs-attention receipt.

Folder-only review, progress, and receipt copy consistently says an existing note
was **filed** or **added to a folder**. It does not say the note content was
updated. The underlying count-only receipt model remains unchanged.

Receipt and progress projections remain bounded and count-only. Selection paths,
note content, diff text, payload fingerprints, target identifiers, and exception
details remain outside public representations and ordinary logs.

## Verification

Tests are written red-first and cover these boundaries:

- controller and canvas tests prove content replacement is disabled,
  **Update existing — folder only** stays usable, outcome copy is truthful, and
  selected effects are unambiguous at compact width;
- controller-admission tests prove `replace_content=True` cannot cross production
  admission while lower-level approval/executor contracts remain unchanged;
- real SQLite execution tests prove an existing title/body/version remain
  unchanged while an approved manual membership is added;
- interruption tests fail after durable `RUNNING` admission and after a partial
  applied effect, then prove the receipt is recoverable, retry uses the same
  approval identifier, and no note, folder, or membership is duplicated;
- pre-admission failure tests prove review is restored only when the repository
  has no session for that approval;
- lifecycle tests prove reset is rejected while authority is unresolved and that
  awaited shutdown cancels and joins admitted work before publication is revoked;
- delayed-recovery tests dispose the workflow before inspection returns and prove
  no stale state, focus, or refresh is published;
- privacy tests inspect representations, projected copy, and captured logs for
  note bodies, source paths, raw exceptions, digests, and target identifiers;
- responsiveness tests gate repository inspection and executor work off the
  Textual event loop.

After rebasing to `origin/dev` at `29442a160` and making the newly declared
`rfc8785` dependency available in an isolated environment, the focused state,
controller, canvas, screen-flow, approval, executor, and receipt baseline is
**436 passed in 72.00 seconds**. Completion evidence must show that all in-scope
new and affected tests continue to pass without exclusions.

## ADR Check

**ADR required:** no

**ADR path:**
[ADR-055](../../../backlog/decisions/055-library-destructive-action-reversibility-rule.md),
[ADR-059](../../../backlog/decisions/059-notes-folder-import-and-device-local-sync-ownership.md),
and [ADR-073](../../../backlog/decisions/073-notes-sync-round-trip-and-interoperability-constraints.md)

**Reason:** This change enforces existing reversibility, authority, privacy, and
interruption-recovery decisions. It adds no storage, ownership, service-contract,
or long-lived UX decision.
