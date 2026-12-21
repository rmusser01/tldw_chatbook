---
id: TASK-48230
title: Keystroke census bills a setup character-scope read to typing on a slow runner
status: Done
assignee:
  - '@claude'
created_date: '2026-12-21 19:42'
updated_date: '2026-12-21 21:31'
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
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Find the caller: deepen the recorded stack in a scratch copy and slow executor-thread ChaChaNotes lookups until the failure reproduces.
2. Reproduce CI's exact failure on dev with a scratch-only delay on that caller. Then fix the census settle and show the same delay passes.
3. Widen the recorded stack so the next sighting names its caller.
4. Review round 1: settle on every finite Console worker group, not one more name; correct the notes.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Before typing, the census now waits until no finite Console worker is running, not only the five groups through which a cold projection read publishes. The change is in `_settle_publications` in `Tests/Performance/test_console_keystroke_work_census.py`. The list it now waits on is `view_workers._GROUPS` (`tldw_chatbook/UI/Console_Modules/view_workers.py`). The Console already keeps that list of its own finite worker groups, and it includes the old five, so the local `_PUBLICATION_GROUPS` set is gone.

**Cause.**
- The read that leaked was a `console-character-context-refresh` worker. Setup starts one in two ways:
  - each full Console sync asks for one (`ChatScreen._sync_native_console_chat_ui` calls `wiring.request_console_character_context_refresh`, which skips the request while one is already running or the controller is busy);
  - the character widget's mount asks for one too.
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
- With the round-1 form and the same delay, typing passed. The run then failed the credential poll's `storage_admissions == 0` check (0.5 per tick): the delayed read also lands in later phases, which no settle covers.

**Settle cost (round-1 form).** I timed four settles with a scratch print. They took 0.30-3.02 s, and the only busy entries ever seen were `console-context-publication` and an in-progress sync, which the old five already covered. No added group was ever busy, so the wider set does not lengthen the wait or risk its 60 s deadline here.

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

**What the wider settle can move.** The pre-typing settle runs with counting off, so it can only move uncounted setup work earlier. The storage-unit phases (pause, idle, visit, trace) drain their own workers and never call this settle.

The one settle that runs with counting on is in `test_typing_census_excludes_elapsed_draft_pause_work`'s pause, after typing. Typing starts no full sync, as `test_typing_never_snapshots_the_transcript` asserts, so nothing new is waiting there, and that test passed.

**Observation, not changed here.** Under load averages above 60 the visit phase can bill one more helper spawn than its pin (`10 > 9`), on dev as well, and trace maintenance went over once. CI has not shown either.
<!-- SECTION:NOTES:END -->
