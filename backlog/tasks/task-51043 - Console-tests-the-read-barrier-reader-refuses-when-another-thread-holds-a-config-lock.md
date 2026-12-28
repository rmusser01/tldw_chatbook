---
id: TASK-51043
title: >-
  Console tests: the read-barrier reader refuses when another thread holds a
  config lock
status: Done
assignee:
  - '@claude'
created_date: '2026-12-26 17:10'
updated_date: '2026-12-26 17:10'
labels:
  - console
  - tests
  - flake
dependencies: []
priority: medium
references:
  - Tests/UI/test_console_tab_publication_read_barrier.py
  - Tests/UI/test_console_tab_publication_maintenance.py
  - tldw_chatbook/UI/Console_Modules/console_spend_projection.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/UI/test_console_tab_publication_read_barrier.py::test_actual_close_publishes_real_tabs_before_stock_read_release[coalesced]` failed in CI on PR 4514, which touches no Console code, with "released original held reader never returned" and `future_exception_type: "_DisplayConfigBusy"`. The same file passed on `dev` the same day.

The test holds the Console's display read at its entry, closes a tab, releases the read and expects that exact read to return. The read only probes the two config locks: if another thread holds one at that instant it refuses, and the app reads again shortly after. So the test fails whenever it releases the read at such a moment.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The holder of the lock is shown by a probe, and a controlled holder makes the old test fail on every run
- [x] #2 It is shown whether the app gets a current display by itself after a refused read
- [x] #3 The `coalesced` case passes while another thread holds a config lock at the moment of release, and still requires the same held read to reach native code and return checked source proof
- [x] #4 All three cases, and the maintenance test that shares the gate, pass in repeated runs
- [x] #5 `coalesced`, `same_session_drain` and the three other tests that hold a full sync pass while another thread holds a config lock as the held full sync starts
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Sample who holds the config locks right after the release, with a scratch-only probe.
2. Force the collision to reproduce the failure, and record the display's state 10 s later.
3. Fix the side at fault, and keep the forced collision in the `coalesced` case.
4. Repeat all cases that use the gate.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The app was right and the test was wrong, so only the test changed. Before the released read tries the two config locks, the test's gate now waits for them on the read's own thread. The same read must still reach native code and return checked source proof.

**Who holds the lock.** The Console's Canvas policy poll (`Canvas/config_policy.py::_poll_runtime_canvas_enabled`). It runs on a worker thread every 0.25 s and holds both locks while it checks the config file's stamp. A probe made the held read try its locks at the moment another thread had them: the old test then failed with CI's error, and the holder's stack was that poll. The CI log does not name its holder, so for that run the poll is inferred.

**Does the app recover?** Yes. In both forced runs the refused read was replaced by a new one within about a second, and the display was current for the same chat 10 s later. `test_a_busy_lock_never_grows_the_refusal_backoff` (TASK-48721) already covers the replay after a busy lock.

**The change**, in `Tests/UI/test_console_tab_publication_read_barrier.py`:
- `_OriginalReadGate._take_config_locks` takes both locks in the app's order after the release. Callbacks on the read's own future free them, whether it returned or raised. Nothing is held while the read is held.
- `release_while_config_is_busy` makes another thread hold the config file lock at the release. `coalesced` and `after_close` use it, so the collision happens on every run instead of rarely. `same_session_drain` releases earlier and uses only the wait.
- `test_console_tab_publication_maintenance.py` shares the gate and gets the same protection without an edit.

**Runs** (scratch profile, each started at a load just under 40):
- old test, collision with the real poll: 1 failed; old test, forced holder: 1 failed; both with `_DisplayConfigBusy`.
- new test with only the lock wait removed: `coalesced` failed with `_DisplayConfigBusy`.
- new test, all three cases: 3 runs, 9 passed.
- maintenance file: 2 runs, 6 passed.
- `preflight.sh` and `Tests/lint/ruff_gate.py` pass.

**A second collision, same cause, earlier in the test (2026-12-28).** `same_session_drain` failed in CI on PR 4504 at `_console_session_tabs_sync_calls >= 2`. The full sync that the test holds at the Surface await also probes the config locks as it starts (`config_sync.sync_console_core_state`). If another thread holds one, it owes a whole replay, and until that replay runs every other full sync returns before its tab publication, the closing tab's included. The replay waits for the held sync, so the second publication never comes. In the app that sync's waits end by themselves and the replay follows about 0.2 s later, so a closed tab can stay in the strip a little longer but not for good. Only the test holds the sync open.
- `_own_config_locks` holds both locks on the loop's thread while that sync starts. `_busy_config_lock` makes another thread hold the file lock for 0.3 s just before, so the collision is there on every run.
- Three more tests hold a full sync the same way and use both helpers: one each in `test_console_tab_publication_maintenance.py`, `test_console_session_lock_screen_pump.py` and `test_console_poll_tab_source_boundaries.py` (all three drift cases).
- Old test with a forced holder: `same_session_drain` and `coalesced` both failed at that assertion, with one publication and the replay owed. Without the holder: 1 passed.
- With only `_own_config_locks` taken out, all seven protected cases failed: three with "the held sync owes a replay", the pump test with "screen pump never queued behind the holder", the drift cases with "Overlapping original FULL did not retain demand".
- With it: 3 rounds of the four files' tests, 30 passed (each started at a load below 40; only the drift test was run in the boundaries file).
- `test_console_poll_reconciliation.py`'s late-full-poll test might share the exposure. That is unproven, and it holds the app's own poll, so these helpers do not fit; it was left alone.
- The CI log does not show the replay flag, so for that run the cause is inferred.

**Not covered.** A real config save at that moment would still fail the test, because a save changes the config generation and the read then gets no proof. That was so before, and no probe showed one.

TASK-37040 (the session lock taken before the screen's pump is idle) has a different cause and stays open.
<!-- SECTION:NOTES:END -->
