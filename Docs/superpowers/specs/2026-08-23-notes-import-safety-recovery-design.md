# Notes Import Safety and Interrupted-Approval Recovery

**Date:** 2026-08-23

**Task:** [TASK-21533](../../../backlog/tasks/task-21533%20-%20Fail-closed-destructive-Notes-import-replacement-and-recover-interrupted-approvals.md)

**Reviewed against dev:** 2026-12-10 at `de1e1eca1b7deae96f3275a780b443bb528d41b6`

**Status:** Revised design; implementation pending

## Problem

The shipped one-time Database Notes import flow exposes **Update existing** with
an independently selectable **Replace note content** effect. Review shows a
bounded diff, but execution overwrites the current note body and the durable
receipt stores only identifiers, digests, states, and counts. It stores no prior
note content and offers no Undo or restore path. The
[umbrella design](2026-08-12-notes-folder-import-sync-design.md#one-time-preview)
requires recovery for replacement. A diff and approval are not recovery
([ADR-055](../../../backlog/decisions/055-library-destructive-action-reversibility-rule.md)).

The same flow also loses recovery authority when execution raises after the
durable receipt session has entered `RUNNING`. The controller restores the
pre-approval review snapshot. Approving again creates a new approval identifier,
while the original durable session and any completed effects remain under the
old identifier. Because created note and folder identities are derived from the
approval identifier, this can strand the interrupted session and duplicate work.
The latest app also constructs a new Library screen on each destination visit;
keeping approval on the screen cannot satisfy same-session recovery.

## Goals

- Prevent the production Import-once flow from authorizing note-content
  replacement until recovery bytes and Undo/restore exist.
- Keep the useful, non-destructive **Update existing** case that adds the imported
  manual folder placement without changing note content.
- Recover an interrupted durable session under the exact immutable approved plan
  and approval identifier.
- Keep durable recovery output count-only and free of note bodies, source paths,
  raw exceptions, and other private values.
- Let users leave Library without cancelling their approved work. A new Library
  visit in the same app can reopen the import or its latest receipt. Fence
  stale view callbacks separately from execution.

## Non-goals

- This slice does not add recovery-content storage, Undo, or content replacement.
- It does not change the durable receipt schema, Notes schema, lasting-sync
  journal, or server-backed Notes contract.
- It does not broaden Import once beyond local Database Notes.
- It does not reconstruct or resume an approved import after process restart.
  TASK-19003's scope is the current application session. The content-free
  receipt ledger cannot reconstruct the source-bound approved plan.
- No import queue, historical receipt browser, or new Notes-list filter/reveal
  action. Lasting sync, File Notes, and server-backed Notes keep their own
  authorities and UI.

## Design

### 1. Fail closed for destructive replacement

Keep the current defaults: skip unchanged sources, and create a new note for a
changed source. Group actions remain **Skip** and **Create new**. On a single
versioned exact or user-confirmed match with a reviewed folder placement, offer
**Update existing — folder only**. Selecting it authorizes that one effect
(`replace_content=False`, `add_membership=True`); the row names the existing note
and intended folder. The placement is manual and may already be present, in
which case attachment is idempotent. Do not change the title, body, keywords,
links, version, other memberships, or the source file. A source that fans out
into multiple notes cannot update one existing note.

Remove both effect toggles and the production replacement diff. In review show
one persistent sentence: **“Update existing only adds a folder placement. To
keep the file's changes, choose Create new.”** Do not obscure the explanation
behind a hover or color. Keep uncertain-match confirmation, grouping, keyboard
actions, conservative collision defaults, and compact layout. If selecting or
reselecting a folder effect makes a previously all-skipped root operative again,
restore a still-valid prior collision choice for the exact reviewed root and
rewrite, or re-run collision analysis and the existing safe default before
approval. Never apply the old consent to a different root.

All Library admission paths use the same folder-only policy: validate the exact
review before approval, require a real `ApprovedNoteImportPlan` wrapping the same
plan object, and validate its effects again before starting either execution or
retry. Invalid or substituted authority is rejected before any worker or ledger
write. Do not weaken the shared planner, approval model, or executor contract for
other callers and their lower-level replacement tests.

Filing a note is not evidence that the source content was copied. An otherwise
valid, completed, membership-only receipt must not displace the earlier
content-bearing match for that source. Retain the prior fingerprint/version,
including for lasting sync's read-only lookup. A changed source that was only
filed still reads as **Changed repeat**. Restrict this adjustment to positively
identified folder-only outcomes; do not bypass ambiguous/corrupt receipts or
change selection of later skip, failure, or incompatible content evidence.

### 2. Preserve exact authority after interruption

The app retains the exact approved plan, private approval ID, original local
storage binding and one task. Each attempt gets its own identity and stop
event. Every scheduled progress, error, recovery and settlement checks the
attempt and exact approval; a stale callback cannot change even one count.

After a worker error, join the underlying work before inspecting that approval.
Inspect off the event loop using the existing owner's read-only SQLite boundary;
validate the approval ID and ledger plan binding in the same read. Inspection
must not create or migrate the ledger or change an outcome. Distinguish typed
absence (verified missing ledger or no exact session row in the verified ledger)
from an unavailable, invalid, or inconsistent read. Never infer absence from
`except Exception`, arbitrary `KeyError`, opaque SQLite errors, or an inaccessible
path. Durable admission once observed on a matching progress event, receipt, or
inspection is a sticky fact for that approval.

| Verified result after interruption | UI and next action |
| --- | --- |
| Absent on the original binding, with no prior durable admission | Restore the exact unapproved review. No durable effects were observed; the user may explicitly approve again. If the executor was never invoked, this is also the pre-admission outcome for an initial attempt. |
| `PENDING` or `RUNNING` | **Import interrupted** with verified counts; **Retry unfinished items**. If all units are settled but the ledger is still running, **Finish recovery** settles it under the same approval. |
| `COMPLETED` | Show the completed receipt directly; no retry. |
| `CANCELLED` | Show the cancelled receipt directly; **Retry unfinished items** if there is pending work, or **Retry N failures** if only retryable failures remain. Retry must revisit the failures it advertises. |
| `NEEDS_ATTENTION` | Show that receipt directly; **Retry N failures** for retryable failures, or **Retry unfinished items** if an earlier retry left unfinished work. Hide retry when neither exists. |
| Invalid or unobservable receipt, binding mismatch, or previously observed session now missing | **Import status could not be verified**; retain the exact approval, show no invented counts, and offer **Retry recovery** to inspect again. |

`INTERRUPTED` is an in-memory phase requiring exact approval, with either a
verified nonterminal count-only receipt or no receipt. It cannot issue new
approval. **Retry recovery** is inspection only: newly verified terminal
results settle, and newly verified nonterminal results enable an explicit
resume action. Newly verified absence returns to Review only if no durable
admission was ever seen. Record durable admission on the worker before it
can apply effects; do not rely solely on UI delivery of a progress event.

To resume verified nonterminal work or an eligible terminal receipt, run
`retry_failed` with the retained object and its existing-session requirement.
Check for the exact session and digest inside durable admission as well as
during readback: if the session disappears between those steps, do not reseed
it. Existing effects reconcile in place; a new approval or reconstructed plan
is not a retry.

### 3. Lifecycle and stale-result fencing

One lazily composed Library Notes import controller belongs to `TldwCli` for
the selected profile, outside `ApplicationServices` and `ScreenStateStore`.
Its service dependencies do not capture a screen. It pins the exact local Notes
DB, folder repository and private receipt locator used for review; approval and
retry recheck that binding and keep the normal storage identity and version
guards. Do not redirect an existing approval to a different profile or store.
Unused apps neither create the owner nor open the ledger merely to shut down.

Each Library visit takes a fresh private subscription and reads the current
presentation. Detach the exact subscription first on unmount; do not cancel
approved work on navigation. On a visible local Database Notes route, completion
refreshes through the current view's list/count/tree seam. When off-route,
remember that a refresh is owed and load fresh state on the next Notes entry.
Neither stale callbacks nor observer/refresh failure rewrites a settled outcome.
After leaving the import panel, **View import** reopens active progress,
**Recover import** reopens an interrupted approval, and **Last import** reopens
the latest settled receipt. If a pre-admission failure returns to Review while
the panel is closed, **Review import** returns to those exact choices.
Do not focus Cancel/Retry on re-entry; focus the status/body region. Edits to
other routes cannot disappear or lose focus because of import settlement.

While `IMPORTING` or `INTERRUPTED`, reject new approval, `begin_selection()`,
`clear_selection()`, and every `accept_selected_path()` including
`replace=True`, as well as destination changes, Obsidian mode changes, check,
and attempts to revisit an older receipt. Guard before changing state or saving
picker preferences. Picker callbacks, Obsidian recognition and checks must
match their original visit/selection; a late result may not supersede an
approved plan. Keep the existing Notes mutation interlock while work/inspection
is active. Once a worker has joined and the import is interrupted, unrelated
Notes actions may proceed; on explicit retry, check the current write
interlock, and keep existing version checks and effect reconciliation. A
verified terminal receipt is not unresolved authority:
starting a new import drops old retry eligibility but retains the latest receipt
for viewing.

Application shutdown closes import admission, requests cooperative cancellation
of active work and joins the exact task through worker return and any durable
readback, before generic teardown and SQLite retirement. A cancelled observer
cannot cancel the underlying job; repeated cancellation of a shutdown waiter
cannot make the app treat a still-running thread as joined. Keep worker/ledger
retirement independent of view callbacks. If no worker is running and an approval
is still unresolved, shutdown does not auto-retry or manufacture a receipt; the
in-memory approval ends with the process, durable rows stay, and startup does not
resume them. The normal app watchdog remains the last resort for forced exit, not
evidence of settlement or rollback.

### 4. State and copy

Keep the durable counts and denominator. For this Library flow only,
`imported` means notes **created**, and `updated` means existing notes
**filed** (the approved membership is present, not necessarily newly added).
For example: **“2 notes created · 1 existing note filed · 3 files skipped”**.
In the presentation, keep created and filed counts separate. Remove
`notes_written = imported + updated`. Show **View Notes** when either count is
nonzero on a filed-only, partial, or recovery receipt. It goes to the normal
Notes list without revealing a specific note. An ordinary completed creation
receipt preserves dev's TASK-34000.30 destination reveal; its **View N imported
notes** label counts only created notes. Never call a filed note imported or
updated in the action or the count. Retry buttons depend on valid retained
authority, not just counts.

An interrupted result does not imply a rollback or a failure count. Only a
confirmed receipt can say what finished, and recovery results (including later
revisit) are count-only. Do not claim plan-derived Obsidian link/embed totals in
partial or unobservable results; keep these details on confirmed complete runs.
Preserve ordinary settled receipts' existing bounded, user-visible relative
skipped paths outside recovery. Source selections and review rows belong only on
their own screens. Diagnostic projections, receipts, status and logs never
expose absolute paths, note titles, bodies, approval IDs, fingerprints or raw
exceptions. Use the existing semantic warning/status tokens with a label and
glyph. Color is supplementary at compact widths and in high contrast.

## Verification

On the December dev base above (before product changes), private-profile guarded
runs produced:

- State/controller/canvas/approval model: **204 passed**.
- Receipt repository: **119 passed, 1 failed**. The negative inventory sentinel
  opens the removed `UI/Tools_Settings_Window.py`. Retarget it to the surviving
  backup surface; the run also reported file-descriptor growth, which should not
  be attributed to the new owner.
- First mounted import-flow test and first real SQLite executor fixture:
  **1 failed and 1 setup error**, respectively, in separate runs. Both hit
  `raw_source_selection_changed` before exercising import, because the test
  switches config paths after collection binds the process profile. Use the
  canonical profile fixtures; do not bypass admission or skip the assertions.
  A test-only control assigned `bootstrap_profile` to the two exact failing
  nodes and the existing real membership-only executor test. All three passed
  their original assertions; no repository files were changed for the control.

Write red-first regressions for destructive and substituted approval; real
SQLite filing (including repeat provenance); every durable transition and
unknown/absent case; applied-effect replay under the same approval; cancellation,
late picker/scan/worker results, actual screen recreation and app shutdown;
privacy, keyboard focus, compact layout, and event-loop responsiveness. Exercise
the old retired-view failure with a real mounted route switch, not just a
source-order assertion or Back within one instance. Rerun all affected tests,
including the original assertions after fixture repair; a pre-existing failure
is baseline evidence, not a pass.

## ADR Check

**ADR required:** yes — amendment, not a new ADR number

**ADR path:** [ADR-059](../../../backlog/decisions/059-notes-folder-import-and-device-local-sync-ownership.md#amendment-2026-12-10-import-once-execution-and-recovery)

**Reason:** Defines the app-session ownership and shutdown boundary for one-time
import while preserving [ADR-033](../../../backlog/decisions/033-application-session-state-ownership.md)'s
fresh-screen model. No durable schema, server contract, or lasting-sync change.
