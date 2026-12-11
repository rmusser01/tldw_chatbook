---
id: TASK-45640
title: Fleet-wake child settlement reads AgentRuns outside the tracked call path
status: Done
assignee:
  - '@claude'
created_date: '2026-12-10 05:41'
updated_date: '2026-12-11 01:59'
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

Round 2 (coordinator review: steps 1-2 moved the clear after the bridge's FleetDrained fan-out, which breaks #3's "exactly as now"):
5. Keep the read and clear on the settlement thread, in their old place, and track the read with a synchronous twin of `_agent_runs_call` that shares its registry and fence; revert the loop hop and the shared scheduler.
6. Own the SQLite handles the inline read and clear open on that thread.
7. Add a test that pins the edge case's end state (the drain's badge stays): red on db4c8e5e8d, green after; keep the hold and fence tests green and re-run the #3 negative control.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The attention read stays where it was, on the settlement thread, but it is now a tracked AgentRuns call. `_agent_runs_call`'s registration and fence check moved into a context manager, `_agent_runs_owner(path)`. `_agent_runs_call` wraps its await in it, and `_discard_pending_results` wraps its synchronous `undelivered_wake_runs` read in it, under the existing `intake` category. So the read is registered while it runs, and after `close_agent_runs` it raises `AgentRunsClosed` and attention is kept. The clear still runs before the bridge's `FleetDrained` fan-out, exactly as before. The `_rows_for` caller is unchanged apart from the same registration, nested inside its delivery call.

The read and the clear now own the SQLite handles they open: `operation_owned_connection` on AgentRuns and on the ChaChaNotes marks database, the attention consumer's pattern. A direct native child thread has no storage stack, so the old inline read leaked its handles there. The storage-lease guard caught that as soon as the hold test settled on a child thread. The marks service is reached explicitly, through `app.services.chat.conversation_local_marks_service` (ADR-250; `except AttributeError` for an app without the bundle), and its database as the attention consumer reaches it, via `vars(service)["db"]` under an exact type check. A literal `getattr(app, ...)` here was one over the Chat pin of `Tests/Architecture/test_app_string_lookup_census.py`.

Why this approach and not sequencing `FleetDrained` behind a loop intake: the twin keeps the old order by construction, and the change stays in `console_fleet_wake.py`. Sequencing would have changed `console_agent_bridge.py` (also touched by open PR #3345), and the child thread would have had to wait on the loop before its drain fan-out.

Disposal stays bounded: it never waits on this registry. After its bounded drain, runtime disposal calls `close_agent_runs()` and then `agent_runs_calls()`. If the read is still running, AgentRuns is not retired and disposal raises `sqlite_retirement_incomplete:AgentRuns (fleet-wake intake)`, the TASK-45340 refusal. A read that never returns cannot hang it. The hold test shows this with a read held through `dispose(timeout_seconds=0.2)`.

Trade-off: round 1's intake task was joined inside the grace. This read is not. A read that happens to be running at the instant of the check gives a refusal rather than a retirement; that is the safe direction.

Round 1 (replaced): the read moved to the loop as a tracked intake task, which put the clear after the drain's mark.

Correction to round 1's behaviour note:
- The changed end state needs the attention consumer to write the plain mark, i.e. no receipt service.
- With a receipt service, a `superseded` child makes the drain's receipt publication incomplete. The service turns degraded and the later clear keeps the badge.
- Production always has a receipt service: `ensure_agent_bridge` builds no bridge without one. So in production the badge stayed either way.
- The consumer also marks a drain only when one of its survivors has a supported status. A lone superseded last child never gets a mark, so the regressing case needs a marked sibling (here a stuck one).
- `test_an_excluded_last_child_leaves_its_drains_badge` pins both paths.

Evidence (worktree p4-bl-fleet, base dev 9fc2b5ae5b):
- `test_an_excluded_last_child_leaves_its_drains_badge[plain-mark]`: with round 1's module (db4c8e5e8d) it fails 5/5 with "the excluded last child cleared the badge its own drain set". At head it passes 3/3 under `--storage-lease-guard`, and it passes on plain dev. `[receipt-service]` passes everywhere.
  - In round 2 the test joined the child off the loop, so a loop-side clear could come first; the review measured 2 failures in 7 against round 1's module.
  - It now joins on the loop, settles on the read count, and checks the badge stays through a quiet window.
- Handle ownership control: with the marks service forced to None, the hold test and both badge cases fail the guard on `chacha.sqlite` left open on the child thread. Reverted.
- `Tests/Architecture/test_app_string_lookup_census.py`: 68 passed (Chat back at its pin of 167).
- `test_a_child_settlements_attention_read_keeps_agent_runs_unretired`: red on plain dev (AgentRuns retired under the held read), green now.
- `test_a_child_settlement_starts_no_attention_read_after_the_agent_runs_fence`: its spy now wraps `_agent_runs_owner`, which plain dev lacks, so the test cannot run there. Negative control: with the closed check in `_agent_runs_owner` disabled, it fails on "the attention read started after the AgentRuns fence". Reverted.
- Negative control for #3, re-run: an `if eligible:` inversion turned both `test_an_excluded_child_clears_attention_exactly_when_no_wake_run_is_owed` cases red. Reverted.
- The TASK-45640 tests plus the progress-intake siblings: 8/8 under `--storage-lease-guard`.
- Covering set (25 files, `-n 4`), re-run in rounds 2 and 3: 318 passed, 20 failed each time. The 20 are the same UI nodes that fail identically on plain dev with `RecoveryRequired: raw_source_selection_changed`, the known local trap (diffed against round 1's two runs and the base set).
- Tests/Architecture, serial, at round 3's head (d1611c6416): 2 failed, 1607 passed, 5 skipped. The two failures are dev's `test_code_identity_ratchet.py` nodes (`test_package_identity_reads_do_not_rise`, `test_one_new_site_trips_the_pin`); diffed, nothing fails only at head.

Round 3 (review fixes):
- The census red: the explicit services route above.
- The badge test's join is now on the loop.
- The three new tests no longer wait on `_intake_tasks`; this path never creates one, and their comments now describe the synchronous read and clear. `_intake_tasks` is still used by progress intakes.
- ADR-225 now lists the attention read under "Not retired while a call is registered", not "Bounded grace".

Files: `tldw_chatbook/Chat/console_fleet_wake.py`, `Tests/Chat/test_console_fleet_wake.py`, `backlog/decisions/225-app-scoped-sqlite-retirement.md`. The new node ids need recovered-suites lane entries (handed to the coordinator).
<!-- SECTION:NOTES:END -->
