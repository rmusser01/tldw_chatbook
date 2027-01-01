---
id: TASK-64853
title: Run or remove three recovery checks that nothing starts
status: Done
assignee:
  - '@claude'
created_date: '2026-12-30 02:05'
labels:
  - backup-recovery
  - ci
  - tests
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Three files that PR 3345 added to `Tests/Backup_Recovery/` are named like tests but hold none. They run only when someone starts them by hand as scripts, with the account's real `HOME`, and nothing does. The runner that one of them names was never committed. So these rules can break without a red test:

- A move of the legacy mobile history can use up its read allowance before it is complete. Then the moved stores must stay closed, and a second attempt must be able to finish the same move.
- The real app, started on moved stores, must start nothing from the old history by itself. A new message must still work.
- Only the code that owns a chat's scratch folder may write there, and only during its own agent run.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 None of the three files is left as a script that only runs by hand
- [x] #2 Every rule that the scripts checked has an ordinary pytest test in a scratch home, and the notes name the older tests that already covered parts of them
- [x] #3 Each new test fails when the rule it protects is broken
- [x] #4 The nightly run on dev runs the new tests. A pull request into dev runs them when it changes `Agents/` or `console_scratch_space.py` (scratch folder), `mobile_consolidation_recovery.py` (unfinished move), or `mobile_import_authority.py` or `console_launch_wake.py` (old work)
- [x] #5 No test code is left that only served the scripts
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: N/A
Reason: only tests and the list of tests that a pull request runs change; ADR-366 already decides how those lanes work.

1. For each script, list what it checks and find the ordinary tests that already check it.
2. Delete `test_mobile_late_budget_recovery.py`. Add the one part no other test checks to `test_fresh_service_resumes_import_before_terminal_publication`: the move stops on a used-up allowance, and the stores stay closed until a second attempt is done.
3. Rewrite `test_mobile_mounted_manual.py` as one pytest test, `test_app_on_moved_mobile_history.py`: move a history with data, then start the real app on it. Remove `test_mobile_mounted_manual_cleanup.py`, which only tests the script's own scaffolding.
4. Turn `test_mobile_scratch_admission.py` into a pytest test in place.
5. List them in `SUBSYSTEM_TESTS`. The quick one runs for every change below `Agents/`, the two slow ones only for the modules that hold their rule. The nightly run on `dev` starts all of them.
6. Break each rule in a scratch copy and see the test fail, then run the affected tests, preflight and the Ruff gate.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
None of the three files is a hand-started script any more. No application code changes.

**Deleted: `test_mobile_late_budget_recovery.py`.** These tests cover it:

- `test_mobile_public_cutover.py::test_fresh_service_resumes_import_before_terminal_publication` now stops the move on the real allowance limit (before: an injected `OSError`), and checks that the moved stores stay closed until a second service has finished it.
- `test_mobile_owning_transactions.py::test_public_worker_faults_finish_receipt_first_in_fresh_process`: a really fresh process finishes a stopped move, and the source stays unchanged.
- `test_mobile_terminal_pricing.py::test_terminal_cost_refusal_precedes_first_native_target_owner`: a used-up allowance ends in `recovery_required`.
- `test_mobile_operation_budget.py`: the limits themselves.

**Rewritten and renamed: `test_mobile_mounted_manual.py`, now `test_app_on_moved_mobile_history.py`.** It writes an old history with an undelivered sub-agent result, moves it, and starts the real app on it, each in its own process and in a scratch home. Automatic delivery is on, and still nothing old may start. A new message must work, and the old rows must stay as they were. `test_mobile_mounted_manual_cleanup.py` only checked the old script's helpers and is deleted. `Tests/test_keyring_isolation.py` lists the new test, because its scan cannot read an environment that another helper builds.

**Converted in place: `test_mobile_scratch_admission.py`.** Two checks were weak in the script and are repaired: one raced with the clean-up thread, and one was refused because of a `TypeError`, not because the swapped method was noticed.

**Lanes** (`SUBSYSTEM_TESTS` in `scripts/ci/tier_policy.py`): the scratch test runs for `Agents/` and `console_scratch_space.py`, the resume test (`finish` and `rollback`) for `mobile_consolidation_recovery.py`, the app test for `mobile_import_authority.py` and `console_launch_wake.py`. The two `Chat/` modules and the `rollback` case were added after a review; `test_owners_of_the_moved_mobile_rules_select_their_tests` in `Tests/CI/test_tiered_ci.py` pins all of them. The nightly run on `dev` starts all three. The other tests named above run in the release run, and in a PR that changes them. Parts of the rules also live in `participants.py`, `automatic_work.py` and `AgentRuns_DB.py`; there only the nightly run catches a break.

**Evidence:** 24 breaks, each in a scratch copy, turn the tests red: 4 in the app test, 2 in the resume test, 18 in the scratch test. The app test also passes when it is started under `umask 002`, which the shared set-up alone does not survive.

**Older tests, run on `dev`:** the fresh-process test passes in all three cases, but on this busy Mac two of them only with its own limits of 180 s and 300 s raised.

**Lesson recorded** in `lessons-testing-evidence.md`: a refusal test can pass for the wrong reason.
<!-- SECTION:NOTES:END -->
