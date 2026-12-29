---
id: TASK-58237
title: Repair restore plan, ordinary tree and Windows folder pin tests
status: Done
created_date: 2026-12-29 17:58
assignee:
- '@claude'
labels:
- tests
- recovery
- console
- windows
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Four restore plan tests (27 cases) have been red on dev since PR 3345 landed on 2026-12-24. Two Console tests are red when the thread that ends a turn is slow. One Windows-only test passes its first check for the wrong reason and should fail its second one. As long as that is so, none of them can report the next real fault. The second Console test was found in review, the others while TASK-56219 repaired tests with the same two causes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 For each of the four places, evidence shows whether the test or the app was wrong
- [x] #2 All cases of the four restore plan tests pass, with no second failure behind the first
- [x] #3 Both Console tests pass while the turn is retired late
- [x] #4 The Windows test tells a disturbed read from an undisturbed one, shown on macOS with the real app function because no active workflow runs the test on Windows
- [x] #5 Each repaired test fails before the change and passes after it
- [x] #6 Each repaired test still fails when the behaviour it guards is broken
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Run each test on unmodified dev. Hold the retiring thread back instead of waiting for a busy machine, and call the real app function with the Windows test's stand-ins on macOS.
2. Read the app code behind each failure and decide which side is wrong.
3. Repair the stand-ins and the wait, and look for other tests with the same fault.
4. Run the forced case and the whole files again, and plant faults to check that the tests still catch them.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
In every place the test was wrong, not the app. No app code changes.

| Place | Why the test was wrong | Repair |
|---|---|---|
| Restore plan: `test_restore_plan.py`, fixture `reviewed_instance_lock` (27 cases in four tests) | PR 3345 added `_custody` and `_buffering` to `archive_reader._regular`, and `_hash` passes `_custody` on. The fixture's stand-in accepted only the path. | The stand-in passes every keyword on to the real function. |
| Deadline test: `test_console_ordinary_tree.py`, `test_personal_context_deadline_retains_original_preparation_worker[False]` | It waited until no execution was left and then expected the worktree claim to be free. The worker's thread releases the claim only after it has removed the execution. ADR-285 wants that order: a turn is complete only after its lease exit and every settlement callback. | It waits until the runtime holds no turn. The app's own shutdown waits for the same registry. |
| Sub-agent test: same file, `test_actual_child_joins_original_claim_before_its_row[2-normal]` | The same early check. With two workers the sub-agent has its own thread, and when that thread ends last, it releases the claim. | The same wait is added. After a failed write the claim is kept on purpose, so that case does not wait for it. |
| Windows test: `test_windows_folder_pins.py`, `test_backup_preview_sees_a_control_record_written_while_it_reads` | PR 3345 also added `_budget` and `_custody` to `bootstrap._registry` and `bootstrap._control_records`. The stand-ins refused them, and the app turns the `TypeError` into "unavailable". The first check expects exactly that, so it passed for the wrong reason. The second one failed. | The three stand-ins accept the keywords. |

The two Console tests have checked too early since they were written (11d71e5db5, 2026-11-11). The app released the claim after the execution then, too. Three other tests in the file have the same wait, but they do not look at the claim afterwards.

Runs on macOS, with a scratch profile and no sound. "Before" is an unmodified copy of dev 88764bf709.

| Run | Before | After |
|---|---|---|
| Restore plan, the tests that use the fixture | 27 failed, 4 passed | 31 passed |
| Deadline test, turn retired 0.5 s late | `[False]` failed, `[True]` passed | both passed |
| Sub-agent test, with the sub-agent's thread made to end last and the turn retired 0.5 s late | `[2-normal]` failed | passed |
| Whole Console test file, nothing held back | not run | 96 passed |
| Windows test's real function with the real app function, only the folder pins faked | failed | passed |

Faults planted in the app code, one at a time, and what caught them:
- Restore plan: the lock's content is read after all (12 cases fail), the exception for the lock applies on every system (1), it ignores the lock's reviewed status (1), file contents are not read (19), the last check before the restore accepts changed files (5).
- Console: the claim is never released (both cases of the deadline test, four of five of the sub-agent test; the fifth keeps the claim anyway and was left out), or it is released while the worker still runs (both cases of the deadline test).
- Windows preview: the folder is not compared before and after the read (the first check fails, on macOS).

The Windows test itself has not been run. macOS and Linux skip it, and no active workflow runs it on Windows; `nightly-deep.yml` would, but it is switched off.

PR checks do not run `test_restore_plan.py`, not even for this change. The nightly job "Backup_Recovery owner suites (push to dev)" and the release run do. The nightly job has reported the 27 cases every night since 2026-12-25; they last passed there on 2026-12-24, before PR 3345.

Left for a follow-up: one case of `test_config_file_retirement.py` passes for the wrong reason, and `test_config_companion_missing_record_eligibility.py` compares with an outdated signature.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
