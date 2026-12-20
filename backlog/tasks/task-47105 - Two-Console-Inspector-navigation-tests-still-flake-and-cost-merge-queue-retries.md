---
id: TASK-47105
title: Two Console Inspector navigation tests still flake and cost merge-queue retries
status: Done
assignee:
  - '@claude'
created_date: '2026-12-14 02:08'
updated_date: '2026-12-17 12:50'
labels:
  - flaky-test
  - console
  - ci
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-43298's notes recorded two nodes of `Tests/UI/test_console_inspector_navigation.py` failing intermittently on dev, and said neither was looked into:
- `test_outer_hint_slot_stays_but_copy_blanks_at_scroll_end`: alone, 3 of 4 runs failed on dev (`assert '' == '▼ more sections — scroll'`).
- `test_disappearing_target_recovers_next_then_previous_and_keeps_outside_focus`: alone, 2 of 4 failed on dev ("Timed out waiting for next recovery target").

Those counts are TASK-43298's, measured on Windows 10 at dev 3b7af8cd64/d7bab8ee25. They say nothing yet about macOS or Linux; the CI failure below was on Linux.

The file is in the UI fast lane, which gates the required check. On 2026-12-14 the first node failed in UI Fast Lane (15) on #4186's merge-queue run (run 49182035530, job 151298882559). #4186 does not touch the Console. The queue re-ran the check, so that one flake cost a whole CI cycle for every PR waiting behind it.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each node's failure is traced to its cause with evidence: a test race, or a product bug in the hint slot or recovery path
- [x] #2 A product bug is fixed with a test that fails before the fix; a test race is fixed without weakening what the test asserts
- [x] #3 Each node passes 20 of 20 alone and in the whole file, on macOS and in a CI-like Linux run
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce: each node alone 20 times, then the whole file, through the wrapper, recording `uptime` per batch.
2. Read the product code each node drives (`ConsoleInspectorRail` outer fold and focus recovery, `ConsoleBoundedSection` reconcile) and instrument a probe copy of each node to log the timeline of hint paints, fold passes, focus moves and recovery calls.
3. Show each cause with an instrumented run or a forced-timing run that fails every time.
4. Fix: a product bug gets a red-first test; a test race gets a bounded wait on the state the assertion needs, keeping every assertion.
5. Stability: 20 of 20 alone and in the whole file, on macOS (wrapper) and in a CI-like Linux container (ubuntu:24.04).
6. Run the file `-n 4`, ruff F + ruff_gate, preflight; write notes.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Each count below names the head it was measured at. The branch now sits on dev `54d02af728`; the first counts were taken before the rebase, on dev `799a8432db` and on the fix commit `69742dfa30` (rebased as `9470c3e98b`). The two nodes had two different causes: the hint node had a test race, and the recovery node exposed a product bug.

**`test_outer_hint_slot_stays_but_copy_blanks_at_scroll_end`: a test race.** `ConsoleInspectorRail._reconcile_outer_fold` shows the outer hint slot and blanks its copy in one pass (`hint.update("")`, `hint.display = True`). It paints the copy in the geometry pass it schedules (`_request_outer_geometry_reconcile`). The test waited for `hint.display and body.max_scroll_y > 0`, but the body already overflowed (`max_scroll_y` 67) before the slot appeared. So the wait held from the first pass. An instrumented run (wrappers on `hint.update` and the fold) logged the slot shown with copy `''` at 1351.6 ms and the copy painted at 1441.8 ms: a 90 ms window on macOS in which a poll reads `''`. In that run `_open_inspector`'s pauses happened to span the window; a slower runner polls inside it. Forced timing: each `_run_scheduled_outer_reconcile` was delayed 0.3 s, installed before the rail opens. The stock wait then failed 5 of 5 with CI's exact `assert '' == '▼ more sections — scroll'`. The repaired wait passed 5 of 5 under the same delay. The product behaviour is intended (the fold blanks the copy before a layout change and re-measures). **Fix:** the wait also requires `not rail._outer_reconcile_scheduled`, the settled-fold condition `test_terminal_resize_drives_counterfactual_hint_without_feedback_loop` already uses. No assertion changed. Dev now carries the same wait: TASK-47814 landed it as c8852d600f (with the matching scroll-end wait), so this PR's own copy of it dropped out when the branch was rebased onto dev 25b29cdea8.

**`test_disappearing_target_recovers_next_then_previous_and_keeps_outside_focus`: a product bug in the recovery path.** `App._prune` calls `Screen._reset_focus` at once, which moves focus to the previous control (`first`). The removed `middle` stays attached until its own message loop exits. `ConsoleInspectorRail.on_descendant_focus` detected the removal with `not previous.is_attached`. When the rail handled `DescendantFocus(first)` before `middle` detached, it saw no removal, cleared its history and recorded `first`. Nothing then recovered, and focus stayed on `first`: "Timed out waiting for next recovery target". In a natural macOS run the rail handled the event 13 ms after the detach, which is why the node passes there; nothing guarantees that order. Forced timing: holding `middle._message_loop_exit` for 0.3 s, an instrumented run logged the rail handling the focus while `middle` read `att=True, prun=True`. History became `(recovery-first, 2 controls)` and the node timed out with the reported message. With the fix, the same forced run passed. Textual's own `display` already reads False while pruning, so `_body_controls` dropped `middle` while the history check kept it. **Fix:** `ConsoleInspectorRail._is_removed` (`not is_attached or _pruning`, the repo idiom from `lessons-textual.md`). It replaces the three `is_attached` removal checks: `recover_section_focus`, `_reconcile_focus_recovery_state` and `on_descendant_focus`. **New test** `test_removed_target_recovers_next_when_focus_moves_before_detach` holds `middle`'s exit until the rail's history no longer names it, asserts the hook released for that reason and not at its 5 s deadline, and waits for focus on `last`. It was red 3 of 3 before the fix (`focused: recovery-first`) and green after.

**Counts** (pass of runs; macOS through `run.sh` with `RUN_NO_CONFIG_PATH=1`; Linux `ubuntu:24.04`, Python 3.12.3, SQLite 3.45.1, Textual 8.2.8; container uid 1001 with named volumes for `/tmp` and `/home/runner`; CI's UI-lane pip line, network disconnected; pytest serial with `--timeout=180`, as the lane runs it):

"Detach node" is `test_removed_target_recovers_next_when_focus_moves_before_detach`; "outer node" is `test_outer_reconcile_inside_a_pending_removal_keeps_the_removed_index` (added in review round 1).

| Head | Run | hint node | recovery node | detach node | outer node |
|---|---|---|---|---|---|
| dev `799a8432db` | macOS, alone (load 8.9 to 9.9) | 20/20 | 20/20 | - | - |
| dev `799a8432db` | macOS, whole file `-n 4` (3 runs, load 9.7 to 13.3) | 3/3 | 3/3 | - | - |
| dev `799a8432db` | Linux, hint node alone (load 0.9 to 4.1) | 20/20 | - | - | - |
| fix `69742dfa30` | macOS, alone (load 10.7 to 22.8) | 20/20 | 20/20 | 20/20 | - |
| fix `69742dfa30` | macOS, whole file `-n 4` (20 runs, load 10.7 to 20) | 20/20 | 20/20 | 20/20 | - |
| fix `69742dfa30` | Linux, alone (load 0.9 to 4.1) | 20/20 | 20/20 | 20/20 | - |
| fix `69742dfa30` | Linux, whole file serial (4 loops x 5, load 1.1 to 3.9) | 20/20 | 20/20 | 20/20 | - |
| round 1 `bfdfc3adc6` | macOS, alone (load 7.0 to 13.2) | - | 10/10 | 10/10 | 10/10 |
| round 1 `bfdfc3adc6` | macOS, whole file `-n 4` (3 runs) | 3/3 | 3/3 | 3/3 | 3/3 |
| round 2 `5f2c90c040` | macOS, alone (load 10.9 to 18.8) | - | 10/10 | 10/10 | 10/10 |
| round 2 `5f2c90c040` | macOS, whole file `-n 4` (3 runs, load 10.9 to 15.5) | 3/3 | 3/3 | 3/3 | 3/3 |
| round 2 `5f2c90c040` | Linux, alone (load 0.5 to 4.8) | 20/20 | 20/20 | 20/20 | 20/20 |
| round 2 `5f2c90c040` | Linux, whole file serial (2 loops x 2, load 0.7 to 2.1) | 4/4 | 4/4 | 4/4 | 4/4 |

Neither failure reproduced naturally on dev on macOS, on Linux, or on macOS under `taskpolicy -b` (20/20 recovery runs at load 13). The forced-timing runs above are the evidence for each cause. Every whole-file run had exactly one failure: `test_responsive_hide_and_reveal_hands_off_focus_without_losing_offset` ("Timed out waiting for responsive Inspector reveal-control handoff"). It also failed 3/3 on dev with the same command, it is not in `scripts/ui_pr_gate_census.txt`, and TASK-43298 records it red on every run (TASK-24705).

**Commands.** `loop.sh` ran `( ulimit -u 3000; RUN_NO_CONFIG_PATH=1 $WS/run.sh <wt> insp-<x> pytest -q <node> )` 20 times per node, and `... pytest -q -n 4 -rA Tests/UI/test_console_inspector_navigation.py` 20 times. Linux used `python -m pytest -p no:cacheprovider --basetemp=... --timeout=180 --tb=short -q -rA <target>`, with a private HOME and TMPDIR per loop. Probes were temporary tests in the same file, removed before the commits.

**Other checks.** `Tests/UI/test_console_right_rail.py`: 70 passed. `test_console_rail_reconciliation.py`, `test_console_staged_context.py`, `test_console_shutdown_recompose.py`, `test_console_resize_reflow.py`, `test_console_left_rail_focus_walk.py` and `Tests/Backup_Recovery/test_console_bounded_layout.py` (`-n 4`): 135 passed. The same 7 failed with the local `RecoveryRequired: raw_source_selection_changed` trap on dev and on the branch. On Linux the same 7 hit `RecoveryRequired` too. One more test, `test_console_resize_reflow.py::test_resize_priority_hands_inspector_focus_to_reveal_button`, failed at its first `focused is collapse` line. It failed 3/3 alone with dev's `right_rail.py` swapped in and 3/3 alone with the fix, and it is not in the census. Ruff `--select F` on the changed files and `Tests/lint/ruff_gate.py`: clean. `scripts/preflight.sh` (Python 3.12 through `run.sh`): all checks passed. The Linux pip line was CI's, after a pip self-upgrade.

**Files.** `tldw_chatbook/UI/Console_Modules/right_rail.py`; `Tests/UI/test_console_inspector_navigation.py`; `scripts/ui_pr_gate_census.txt`; `scripts/check_ui_pr_gate_census.py`; `backlog/docs/lessons-textual.md` (an addendum to the existing `is_attached`-while-pruning entry, and a line in the TASK-23025 list of `_pruning` readers); `backlog/tasks/task-47532 - Console-bounded-section-treats-a-pruning-focus-target-as-live.md` (description and criteria).

**Lane.** The navigation file is listed node by node in `scripts/ui_pr_gate_census.txt`. Both new nodes are at the census tail under a TASK-47105 comment, and `MINIMUM_FILES` is 3232.

**Review round 1 (2026-12-17).** The reviewer found two of the three `_is_removed` sites unpinned. Reverting only `_reconcile_focus_recovery_state`'s check or only `recover_section_focus`'s check left the file green. The first guards a second reachable failure. Suppose an outer reconcile finishes while `middle` is pruning but still attached and the rail has not seen the replacement focus. The old check kept `middle` as live history and refreshed its control list from `_body_controls`, which already lacked `middle`. The later recovery then had no index and focused `first`. Changes:
- New test `test_outer_reconcile_inside_a_pending_removal_keeps_the_removed_index`. It holds the Inspector body's queue (so the bubbling focus event cannot reach the rail) and `middle`'s exit. It then calls the public `request_outer_reconcile`, waits for the reconcile to finish on the event loop alone (`pilot.pause` cannot return while the app awaits the held removal), asserts `middle` is still attached and pruning, releases both and waits for focus on `last`.
- Mutation proof, each site reverted alone and the three recovery tests run 3 times. `_reconcile_focus_recovery_state` reverted: the new test failed 3/3 (`focused: recovery-first`) and the other two passed. `on_descendant_focus` reverted: the focus-before-detach test failed 3/3 (`rail dropped the removal it saw before detach`) and the other two passed. `recover_section_focus` reverted: all passed 3/3.
- `recover_section_focus` stays unpinned on purpose; review round 2 below records the evidence.
- The focus-before-detach test's `attached_when_rail_saw_focus_move == [True]` could not fail, because the hook runs before `_detach()`. Round 1 replaced it with a snapshot of the rail's pending incident; round 2 removed that snapshot (see below). The docstring names the real release condition.
- `_mount_focused_recovery_controls` holds the setup the three recovery tests shared; `_poll_without_pilot` is the pilot-free wait.
- The census lines moved to the tail, and the floor rose to 3232. The lesson now says the Windows failures are consistent with these orders, not shown to be them, and covers the outer-reconcile order. TASK-47532's description names both shapes of the bounded-section gap.

Round 1 counts (macOS, load 7.0 to 13.2): each of the three recovery tests alone passed 10/10. The whole file `-n 4` ran 3 times; every run had exactly one failure, the known `test_responsive_hide_and_reveal_hands_off_focus_without_losing_offset`. `scripts/check_ui_pr_gate_census.py`: OK, 3232 entries, floor 3232. `Tests/CI` `-n 4`: 2469 passed, 2 skipped. Ruff `--select F` on the changed files and `Tests/lint/ruff_gate.py`: clean. `Tests/Architecture/test_module_size_ratchet.py`: 217 passed. `scripts/preflight.sh`: all checks passed.

**Review round 2 (2026-12-17).** Changes:
- The round-1 incident snapshot gave false reds. An outer reconcile that finishes inside the held exit schedules and consumes the pending incident in one call, so the hook could read an empty map while focus still ended on `last`. The snapshot and both incident assertions are gone. The hook now sets a flag only when it releases because the rail's history moved off `middle`, not at its deadline, and the test asserts that flag. With `on_descendant_focus`'s check reverted, the test still fails at the final wait for `last`.
- The outer-reconcile test asserts that Sources sits under the Inspector body before it holds the body's queue. Both pilot-free waits poll with `asyncio.sleep(0.001)`.
- `recover_section_focus`: verified, no test added. A temporary probe test called `rail.recover_section_focus(section)` inside the held window (body queue and `middle`'s exit held, `middle` attached and pruning, history still `middle`). At HEAD the call cleared the history and left a pending incident (`recovery-middle`, index 1); after release, focus ended on `last`, 3/3. With only that site reverted, the call recovered at once (history `recovery-last`, no incident) and focus ended on `last`, 3/3. A committed copy would pass either way, so it would pin nothing about the site. The section calls the rail only from two places: `_recover_removed_focus_target` notifies after its target leaves the viewport's ancestry, which happens at detach, and `_set_viewport_focusable` notifies when the viewport itself holds focus and stops being a scroll owner. No test here reaches either while a target is pruning. The probe was removed before the commits.
- `scripts/check_ui_pr_gate_census.py` has one TASK-47105 floor line, `MINIMUM_FILES = 3232` (3230 + 2). TASK-47532 has description markers and numbered criteria, and criterion 1 names the section's own reconcile taking the live branch.

Round 2 checks at `5f2c90c040` (the counts table has the node counts). Mutation proof, each site reverted alone and the three recovery tests run 3 times. With `on_descendant_focus` reverted, the detach test failed 3/3 (`focused: recovery-first`) and the other two passed. With `_reconcile_focus_recovery_state` reverted, the outer test failed 3/3 (`focused: recovery-first`) and the other two passed. Every macOS whole-file run had exactly one failure, the known `test_responsive_hide_and_reveal_hands_off_focus_without_losing_offset`. The Linux whole-file runs had the same single failure each time. `scripts/check_ui_pr_gate_census.py`: OK, 3232 entries, floor 3232. `Tests/CI` `-n 4`: 2469 passed, 2 skipped. Ruff `--select F` on the changed files and `Tests/lint/ruff_gate.py`: clean. `scripts/preflight.sh`: all checks passed. The Linux container, its volumes and the scratch tree were removed.
<!-- SECTION:NOTES:END -->
