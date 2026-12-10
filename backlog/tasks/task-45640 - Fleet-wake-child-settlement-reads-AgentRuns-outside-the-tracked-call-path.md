---
id: TASK-45640
title: Fleet-wake child settlement reads AgentRuns outside the tracked call path
status: Done
assignee:
  - '@claude'
created_date: '2026-12-10 05:41'
updated_date: '2026-12-10 22:36'
labels:
  - follow-up
  - architecture-review-2026-10-25
dependencies: []
priority: low
references:
  - tldw_chatbook/Chat/console_fleet_wake.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-45340 and TASK-45341 made Console disposal account for every fleet-wake AgentRuns call: each call is registered, AgentRuns is not retired while one is registered, and no call starts after the AgentRuns fence. One read is still outside that path.

A child settlement (`on_child_settled` or `on_fleet_drained`, which may run on a child thread) goes through `ConsoleFleetWakeCoordinator._intake`. When it excludes a child, it calls `_discard_pending_results(..., clear_attention=True)`. If the conversation is then idle, that method reads `undelivered_wake_runs` from AgentRuns synchronously, without `run_owned_db_call` and without registering the call. Its only guard is a `_disposed` check taken under `_registry_lock`, and the lock is released before the read. So disposal can set the fence and retire AgentRuns while the read runs. When the same method is reached from `_rows_for`, it already runs inside a registered call, so only the settlement path is uncovered.

Found in TASK-45340's review; not reproduced.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 AgentRuns is never retired while a child settlement's attention read runs, and that read does not start after the AgentRuns fence
- [x] #2 A test holds that read across Console disposal and shows AgentRuns is not retired under it; it is red before the fix
- [x] #3 Outside disposal, an excluded child still clears the conversation's unseen-completion attention exactly when AgentRuns has no undelivered wake run for it
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Route a child settlement's attention read through the coordinator's existing tracked AgentRuns seam (`_agent_runs_call`, TASK-45340) inside a tracked intake task (`_intake_tasks`, TASK-45341): `_discard_pending_results` hops the read to the bound loop instead of reading synchronously on the settlement thread; disposal then cancels and joins it, the call is registered while it runs, and it raises `AgentRunsClosed` after the fence.
2. Reuse the progress-intake scheduler for both intakes (generalize `_schedule_progress_intake` to take the intake coroutine), so no new mechanism is added.
3. Tests in Tests/Chat/test_console_fleet_wake.py: hold the read across `runtime.dispose()` and assert AgentRuns is not retired under it (red before the fix); a settlement after the fence starts no read (red before the fix); an excluded child clears attention exactly when no wake run is owed (both outcomes; red under a temporary inverted-condition edit).
4. Lane entries for the new node ids handed to the coordinator (recovered-suites, beside the fleet-wake siblings); run them under --storage-lease-guard.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The settlement path's attention read now uses the mechanism the other fleet-wake AgentRuns calls already use. `_discard_pending_results` no longer reads `undelivered_wake_runs` on the settlement thread. It hops to the bound loop (`call_soon_threadsafe`) and runs `_clear_attention_if_nothing_owed` as an intake task: the TASK-45341 `_intake_tasks` set, which `dispose()` cancels and runtime disposal joins. The read itself goes through `_agent_runs_call("intake", ...)` (TASK-45340: registered while it runs, `AgentRunsClosed` after the fence) and so `run_owned_db_call_to_end` (TASK-44744: a cancelled awaiter waits for the read). The progress-intake scheduler is now shared: `_schedule_progress_intake` became `_schedule_intake(intake, *args)`. No new mechanism. The `_rows_for` caller reaches the same code: its clear now also runs as a tracked intake, not inline inside the delivery's registered call. The clear condition is unchanged. A refusal names the read under the existing `fleet-wake intake` category; ADR-225's Bounded grace bullet now says so.

Behaviour note (reported to the coordinator, not decided here): the clear now runs on the loop after the settlement thread's remaining fan-out instead of before it. On the native path the bridge fires `FleetChildSettled` and then, for the last child, `FleetDrained`, whose attention consumer writes the mark. Before, an excluded last child's clear always ran before that write. Now it usually runs after it. With the receipt service ready, a `fleet_survivor` receipt keeps the badge either way. That covers done, error, stuck and cancelled. For a status outside the receipt map (for example `superseded`), the fallback mark can now be cleared when nothing is owed. Before, it stayed.

Evidence (worktree p4-bl-fleet, base dev 9fc2b5ae5b):
- Red before the fix (`pytest Tests/Chat/test_console_fleet_wake.py -k "..." -p no:xdist --storage-lease-guard`): `test_a_child_settlements_attention_read_keeps_agent_runs_unretired` failed with "AgentRuns was retired under the attention read", and `test_a_child_settlement_starts_no_attention_read_after_the_agent_runs_fence` with "the attention read started after the AgentRuns fence". The two `test_an_excluded_child_clears_attention_exactly_when_no_wake_run_is_owed` cases passed at base, which is the behaviour being kept.
- Green: those 4 plus the two progress-intake siblings, 6/6 under `--storage-lease-guard`.
- Negative control for #3: a temporary `if eligible:` inversion turned both parametrized cases red, then it was reverted.
- Covering set (25 files, `-n 4`, twice): 316 passed, 20 failed both times. The 20 are UI nodes that fail identically at base with `RecoveryRequired: raw_source_selection_changed`, the known local trap. All 22 nodes of those 4 UI files pass at head under a temporary `bootstrap_profile` module marker, since removed.

Files: `tldw_chatbook/Chat/console_fleet_wake.py`, `Tests/Chat/test_console_fleet_wake.py`, `backlog/decisions/225-app-scoped-sqlite-retirement.md`. The three new node ids need recovered-suites lane entries (handed to the coordinator).
<!-- SECTION:NOTES:END -->
