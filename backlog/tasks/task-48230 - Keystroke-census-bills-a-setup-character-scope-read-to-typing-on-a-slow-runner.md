---
id: TASK-48230
title: Keystroke census bills a setup character-scope read to typing on a slow runner
status: Done
assignee:
  - '@claude'
created_date: '2026-12-21 19:42'
updated_date: '2026-12-22 15:00'
labels:
  - performance
  - console
  - flake
  - tests
priority: medium
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/Performance/test_console_keystroke_work_census.py::test_console_storage_units_stay_within_their_ratchets[untested]` failed twice in CI with `typing (whole burst) helper_spawns: 1 > ceiling 0`:
- on PR 4283's CI;
- on PR 4257's Perf Guard run 50867560558, 2026-12-21.

Neither PR touches the Console. It did not fail locally.

The failure message named only six frames, all in the DB layer (`ChaChaNotes_DB._get_thread_connection` opening a connection on a fresh executor thread). It did not name the code that asked for the connection.

Each failure blocks an unrelated PR until its job is re-run.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Work that Console setup starts before the typing burst is not billed to typing, however slowly it runs.
- [x] #2 A census failure names the application code that caused the billed unit, not only the DB layer.
- [x] #3 The census still passes locally with its existing ceilings unchanged, and fails no phase that unchanged dev passes under the same load.
- [x] #4 The enrolled-Notes deletion poll that launch schedules on timers is not billed to typing, however late its first tick fires.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Find the caller: deepen the recorded stack in a scratch copy and slow executor-thread ChaChaNotes lookups until the failure reproduces.
2. Reproduce CI's exact failure on dev with a scratch-only delay on that caller. Then fix the census settle and show the same delay passes.
3. Widen the recorded stack so the next sighting names its caller.
4. Review round 1: settle on the Console's finite worker groups, not one more name; correct the notes.
5. Review round 2: module-level import, an ordering comment, and notes that claim only what the evidence shows.
6. Review round 3: give the ordering comment its real reason, rename the settle, and repeat the delayed control on the last code change.
7. CI on 4848fb0061 failed again, from a second source the wider stack named: make the enrolled-Notes deletion poll inert in the storage-unit census, and show the same poll-in-burst control that reproduces CI's failure passes with it.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Before typing, the census now waits until no worker in the Console's finite groups is running, not only the five groups through which a cold projection read publishes. The change is in the settle helper in `Tests/Performance/test_console_keystroke_work_census.py`, renamed from `_settle_publications` to `_settle_console_workers` because it now waits on more than publications. The list it waits on is `view_workers._GROUPS` (`tldw_chatbook/UI/Console_Modules/view_workers.py`), the groups the Console itself drains at teardown. It includes the old five, so the local `_PUBLICATION_GROUPS` set is gone. Collection already loads the package, so the import sits at module level, where a rename of `_GROUPS` fails at collection.

**Cause.**
- The read that leaked was a `console-character-context-refresh` worker. Setup starts one in two ways:
  - each full Console sync asks for one (`ChatScreen._sync_native_console_chat_ui` calls `wiring.request_console_character_context_refresh`, which skips the request while the controller is busy or a screen-owned read is still running);
  - the character widget's mount asks for one too. It is owned by the widget, so the screen's skip does not see it, and both can run at once.
- The executor-thread stack cannot tell which of the two leaked; settling on the group covers both.
- On a fast machine the read finishes before the first key. On a starved runner it ran into the burst, on an executor thread with no ChaChaNotes connection yet, and typing was billed its helper spawn.
- Only `[untested]` flaked. `[tested]` runs an extra settle before this one.
- Settling on the one group would fix this read. Review round 1 pointed out that setup starts other finite workers no settle waited for, such as `console-skill-discovery`. So the census now waits on the Console's whole finite list.
- `Tests/UI/test_console_sync_tick_storage.py` already waits for the character group before it measures. TASK-36390 fixed the same class of leak for the full sync itself.

**Diagnostics.** `_caller` records `_CALLER_FRAMES` = 12 innermost app frames instead of 6. Six showed only `DB/ChaChaNotes_DB.py` and `DB/private_sqlite*.py`; twelve reach `character_context.read_current`. DB frames are kept on purpose: they show which DB path paid (a connect or an admission). Nothing parses the caller text beyond its leading unit name.

**How it was found (2026-12-21, dev 87eb18e611, all scratch-only).**
- Deeper stacks and a 2.5 s pause mid-burst showed no burst-time ChaChaNotes read. So the 2 s character presentation TTL lapsing during typing is not the trigger.
- A 0.4 s delay on every executor-thread `_get_thread_connection` reproduced a burst-time spawn on `asyncio_4`, from `character_context.read_current`.

**Controls (`[untested]`, scratch-only 1.5 s delay before `character_presentation_work`).**
- Unchanged dev fails with CI's exact message, `typing (whole burst) helper_spawns: 1 > ceiling 0`, and the same DB-only caller stack.
- With the round-0 fix (one more group) and the same delay, it passes.
- With the round-1 form and the same delay, typing passed. That run then failed the census's `credential poll (per tick)` `storage_admissions == 0` check (0.5 per tick, 4 admissions over 8 ticks), a check dev passed in its delayed run. I did not trace which worker paid them.
- I repeated the delayed run twice on the round-3 code change (run as 9087af1087; the same patch is a1bca4e3ae on this branch after the later rebases), at load average about 80-88:
  - run 1 passed;
  - run 2 failed only `visit helper_spawns: 10 > ceiling 9`, the overshoot unchanged dev also shows under load.
  In both runs typing billed 0 helper spawns and the credential-poll check passed, so that earlier failure did not recur.

**Settle cost and deadline (round-1 form).**
- The wider wait lengthens a settle exactly when a newly covered read is still running, which is the case being fixed. The extra time is bounded by that read.
- It cannot hang. Review round 2 traced every group in `_GROUPS`, and each worker is finite. No running timer starts a covered group:
  - the census stops the credential poll and parks the draft refresh, and the transcript poll runs only during a run;
  - the intervals that keep running (the environment poll, the cost-TTL repaint, the 0.5 s progress sweeps) start none of these groups.
- Reads that expire on a TTL are started only by syncs, and they publish only on a change, so each chain ends.
- So the settle must stay after the credential poll stops. At rest a tick returns at its pre-gate. A tick whose readiness snapshot moved runs the settings-summary and control-bar syncs, which can re-ask those re-reads, and a cold-config tick past the pre-gate can start a `console-readiness-config` worker. If the settle ran first, such a tick before the stop would start work that lands in the burst. A comment at the call says so.
- Observed: four timed settles (scratch print, polled every 0.05 s) took 0.30-3.02 s. The only busy entries seen were `console-context-publication` and an in-progress sync, which the old five already covered.

**Verified (macOS, load average 60-87).**
- Round-1 form:
  - the storage-unit test, both variants, plus `test_typing_census_excludes_elapsed_draft_pause_work`: 3 passed;
  - a whole-file run: 9 passed, and both storage variants failed only `visit helper_spawns: 10 > ceiling 9`.
- Round-0 form: one whole-file run passed (11 passed). A second failed the same visit pin, and `[tested]`'s trace maintenance went over (storage admissions 2.5 > 2, helper spawns 1.125 > 1). A third storage-unit run passed.
- Unchanged dev 6c94ae77cb, the same storage-unit test twice under the same load:
  - one run failed `visit helper_spawns: 10 > ceiling 9`;
  - the other passed.
  So the visit overshoot is dev's own load sensitivity, not this change.
- Preflight passes (mypy ratchet OK), and so do `ruff --select F` and `ruff format --check`.
- Ceilings are unchanged.

**What the wider settle can move.** The pre-typing settle runs with counting off, so it can only move uncounted setup work earlier. The phases that go through `phase()` (pause, idle, visit, trace, cleanup and the canary) drain their own workers; the GC pass bills one call window. None of them calls this settle.

The one settle that runs with counting on is in `test_typing_census_excludes_elapsed_draft_pause_work`, after its `spend_refresh.refresh()`. That refresh's settings-summary sync can start the 1 s workspace-availability, 10 s persisted-browser-cache and 2 s sub-agent-count re-reads, all newly covered, so this settle now waits for them while counting. That test asserts its readiness-build, snapshot and row counters, which those reads do not touch, and it passed.

**Second source: the enrolled-Notes deletion poll (AC #4).**
- CI run 50914835617 on 4848fb0061 (2026-12-21) failed again with `typing (whole burst) helper_spawns: 1 > ceiling 0`. The wider stack named the caller on its first sighting: `Sync_Interop/notes_purge_sync.py` `for_library_database` → `_selected_library`, whose ChaChaNotes transaction opened a connection on executor thread `asyncio_1`.
- That read is the app's deletion poll: `app_manual_sync.poll_enrolled_notes_deletions` → `ServerSyncService.reconcile_library_note_purges` → `for_verified_library`, which runs `for_library_database` with `asyncio.to_thread`.
- Launch schedules the poll in `app_startup.schedule_enrolled_notes_polls`: a 5 s timer (`DEFERRED_NOTES_ORGANIZATION_WIRING_DELAY_SECONDS`), then every 60 s. It runs in the app's `notes_deletion_feed` worker group, not a Console group, so the settle does not wait for it. On a slow runner its first tick can fire after the settle, or the read it started can still be running then.
- Fix: the storage-unit census replaces `TldwCli._poll_enrolled_notes_deletions` with a no-op, next to the TASK-33802 media-cleanup hold. Only those two launch timers call it, and no phase measures it: it is app sync work, not Console work. `monkeypatch.setattr` fails if the method is renamed.
- Why not hold its timers paused, as the cleanup hold does: the first attempt did, and a scratch check on the real app found only one of the two timers left at the burst. `schedule_enrolled_notes_polls` keeps no reference to either timer, and the event loop keeps only weak references to tasks. So a paused timer waiting on its own `Event` can be garbage-collected. It still never fires, but there is nothing left to assert on, so the no-op is the simpler, checkable hold.
- Control (scratch only, `[untested]`, 2026-12-22, on base dev a7ab512ee3):
  - Calling the poll just before the burst on 4848fb0061 reproduced CI's exact failure: `typing (whole burst) helper_spawns: 1 > ceiling 0`, with the same `notes_purge_sync` caller stack (on `asyncio_2`).
  - The same call on f556b7508b, the fix, passed.
- The whole census file then passed on f556b7508b, 11 of 11, at a load average of about 55.
- 236068f548 is f556b7508b rebased onto dev ea7c6ad61f, with an identical patch. These runs were not repeated on the rebased head.
- Not fixed here: the required check also fails on this PR because `Tests/Performance/test_console_native_pause_probe.py` is red on dev (TASK-46509). It imports this file's `_scratch_env`, so any change here selects it.

**Other launch timers, not changed here.** The census does not hold two more launch timers: `schedule_media_cleanup` arms change-review and sync-log retention at 65 s, and both run on executor threads and can open owned connections. They did not reach the burst in CI's runs, which took about 30 s each, though nothing caps the time before the burst below 65 s. A run slow enough to pass 65 s could bill them to a phase after the burst. The visit overshoot below is consistent with that but was not traced to it.

**Observation, not changed here.** Under load averages above 60 the visit phase can bill one more helper spawn than its pin (`10 > 9`), with either form and on unchanged dev. Trace maintenance went over once, with the round-0 form only; it was not seen in the round-1 form's runs or on dev. CI has not shown either.
<!-- SECTION:NOTES:END -->
