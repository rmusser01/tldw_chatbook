---
id: TASK-52147
title: Repair three tests that fail on dev unseen
status: Done
assignee:
- '@claude'
created_date: 2026-12-27 23:45
updated_date: 2026-12-28 01:04
labels:
- test-debt
- console
- tts
priority: medium
references:
- Tests/UI/test_console_turn_navigation_continuity.py
- Tests/DB/test_sqlite_source_pin_lifetime.py
- Tests/UI/test_settings_permission_summary_journeys.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Three tests fail on `dev`, one always and two now and then on a busy machine. No PR check runs them, so nobody sees it. They were found on 2026-12-27 while repairing eight other tests (TASK-51953, PR 4542). A test that keeps failing no longer protects what it was written for, and one that fails now and then teaches people to ignore it. For each one, find out whether the product or the test is wrong, and repair that side.

- `Tests/UI/test_console_turn_navigation_continuity.py::test_pre_durable_custody_does_not_publish_sensitive_inputs`
- `Tests/TTS/test_profile_materializer_maintenance.py::test_native_allocation_outcomes_are_distinct[rejected-sweep]`
- `Tests/UI/test_settings_permission_summary_journeys.py::test_permission_summary_failure_retains_values_and_keyboard_retry[size0-screen]`

The other 15 cases in the first one's file fail on `dev` too, for further reasons of their own. They are not part of this task.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 All three tests pass on a branch from the current `dev`, the second and third also when the slow machine is forced
- [x] #2 The notes say for each test whether the product or the test was wrong, and why
- [x] #3 A check that expects a held lock still answers after 0.15 seconds, and a slow machine is no longer taken for a held lock
- [x] #4 No assertion is dropped or loosened, and each repaired test still fails when what it protects is broken
- [x] #5 Pull requests that change UI code or the first test's file run that test
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Run the three on unchanged `dev` and record each failure.
2. Trace each cause in the product, the test and the Textual source.
3. Repair the side that is wrong with the smallest change.
4. In throw-away copies, force the slow case on the old and the new version, and break what each test protects.
5. Run every file that uses a changed helper, and the tests a PR check picks for this change.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
In all three the test was wrong, not the product. Only tests and the list of tests that PR checks run change.

**1. `test_pre_durable_custody_does_not_publish_sensitive_inputs`** (always failed). It had three faults, each hidden by the one before:
- It lacked the `bootstrap_profile` mark that tests mounting the real app need since TASK-33370, so the app refused to start.
- It read the turn configuration directly. Since 11d71e5db5 the Console refuses that outside a prepared capture. The test now uses `_capture_console_configuration_async`, the product's own way.
- The app removes every log handler while it starts, the test's own one too. The check that no private text is logged therefore looked at an empty list. The handler is now added after the start, and the test asserts that it caught something.

**2. `test_native_allocation_outcomes_are_distinct[rejected-sweep]`** (now and then). The shared helper `_probe` asked for the maintenance lock with a limit of 0.15 seconds and reported any timeout as "blocked", so a slow machine looked like a held lock. It now reports "blocked" only if the last lock request was refused. If the time ran out without a refusal it tries again with twice the limit. A held lock is still reported after 0.15 seconds.

**3. `test_permission_summary_failure_retains_values_and_keyboard_retry[size0-screen]`** (now and then). `focus()` in Textual only queues the scroll to the button and then animates it. The test paused once and then checked, so on a slow machine the button was still off screen. It now repeats the same check until it passes, for at most 10 seconds.

**Evidence**
- With the slow case forced, the old versions of 2 and 3 fail with the reported messages and the new ones pass.
- Each test still fails when what it protects is broken: 1 when the hidden fields are shown or the draft is logged, 2 when a refused open keeps its lock, 3 when the button is not scrolled into view.
- All files that use `_probe` pass, except `test_native_allocation_outcomes_are_distinct[rejected-traversal]`, which fails on `dev` for another reason and is repaired by TASK-51953 (PR 4542).

**PR checks.** `scripts/ui_pr_gate_census.txt` now names the first test. It runs on PRs that change UI code or its own file, not on PRs that change only `tldw_chatbook/Chat/`. The other 15 cases of its file still fail and are not run. No PR check runs the second and third test or the other files that use `_probe`.

**Not changed.** `Tests/Backup_Recovery/test_activation_openai_reconnect.py` has three copies of the 0.15-second probe. All expect a refusal, so a slow machine cannot make them fail, only pass without proof.
<!-- SECTION:NOTES:END -->
