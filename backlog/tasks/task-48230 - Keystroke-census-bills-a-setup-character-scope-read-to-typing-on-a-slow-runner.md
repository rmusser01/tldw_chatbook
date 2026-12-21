---
id: TASK-48230
title: Keystroke census bills a setup character-scope read to typing on a slow runner
status: Done
assignee:
  - '@claude'
created_date: '2026-12-21 19:42'
updated_date: '2026-12-21 20:08'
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
- [x] #3 The census still passes on an unloaded machine with its existing ceilings unchanged.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Find the caller: deepen the recorded stack in a scratch copy and slow executor-thread ChaChaNotes lookups until the failure reproduces.
2. Reproduce CI's exact failure on dev with a scratch-only delay on that caller. Then fix the census settle and show the same delay passes.
3. Widen the recorded stack so the next sighting names its caller.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The census setup now waits for `console-character-context-refresh` workers. In `Tests/Performance/test_console_keystroke_work_census.py`, `_PUBLICATION_GROUPS` gains that group, beside the five publication groups `_settle_publications` already waited for before typing.

**Cause.**
- Every full Console sync (`ChatScreen._sync_native_console_chat_ui`) ends by asking for a character-scope refresh. That is `wiring.request_console_character_context_refresh`, which starts a worker in that group.
- Typing itself runs no full sync; the census asserts that.
- The read in the burst was left over from setup. On a fast machine it finishes before the first key. On a starved runner it ran into the burst, on an executor thread with no ChaChaNotes connection yet, and typing was billed its helper spawn.
- `Tests/UI/test_console_sync_tick_storage.py` already waits for this group before it measures. TASK-36390 fixed the same class of leak for the full sync itself.

**Diagnostics.** `_caller` records the twelve innermost app frames instead of six. Six showed only `DB/ChaChaNotes_DB.py` and `DB/private_sqlite*.py`; twelve reach `character_context.read_current`.

**How it was found (2026-12-21, dev 87eb18e611, all scratch-only).**
- Deeper stacks and a 2.5 s pause mid-burst: no burst-time ChaChaNotes read. So the 2 s character presentation TTL lapsing during typing is not the trigger.
- A 0.4 s delay on every executor-thread `_get_thread_connection` reproduced a burst-time spawn on `asyncio_4`, from `character_context.read_current`.

**Controls (`[untested]`, scratch-only 1.5 s delay before `character_presentation_work`).**
- Unchanged dev fails with CI's exact message, `typing (whole burst) helper_spawns: 1 > ceiling 0`, and the same DB-only caller stack.
- With the fix and the same delay, it passes.

**Verified (macOS, load average 60-87).**
- The whole census file passed once (11 passed).
- A third run of the storage-unit test passed (both variants, 5 minutes).
- Preflight passes (mypy ratchet OK), and so do `ruff --select F` and `ruff format --check`.
- Ceilings are unchanged.

**Observation, not changed here.** A second whole-file run took 15 minutes at load average 87. Two other phases rose above their pins:
- `visit helper_spawns: 10 > ceiling 9` in `[untested]`;
- `trace maintenance (per tick)` storage admissions 2.5 > 2 and helper spawns 1.125 > 1 in `[tested]`.

Typing stayed at 0 helper spawns. This change only makes the settles before typing and in the pause phase wait for one more group, which can move work out of later phases but not into them. CI has not shown either overshoot.
<!-- SECTION:NOTES:END -->
