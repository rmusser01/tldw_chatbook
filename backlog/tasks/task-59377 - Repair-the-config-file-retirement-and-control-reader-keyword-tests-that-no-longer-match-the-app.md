---
id: TASK-59377
title: >-
  Repair the config file retirement and control reader keyword tests that no longer match the app
status: Done
created_date: 2026-12-29 19:15
assignee:
- '@claude'
labels:
- tests
- recovery
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Two backup tests do not match the app, so they cannot report the next real fault there. The activation case of the config file live witness test passes without reaching the check it is meant to guard. The control reader keyword test has been red on dev since PR 3345 landed on 2026-12-24. No active nightly job and no push to dev runs either file. The release run (a PR into main or a push to main) includes both, but each part of it stops at its first failure. A dev PR runs a file when it changes that file or, for the keyword test, one of the two test files it imports from. PR 3345 did change one of those, but its `ci:full` label replaces this selection with fixed lanes, and none of them runs the keyword test. Two checks that someone has to start by hand include them as well: the full test suite (both) and the Windows backup check (the first file). The review of TASK-58237, which repairs tests in three other places, found both.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 For each of the two tests, evidence shows whether the test or the app was wrong
- [x] #2 The activation case is refused by the comparison with the generation the restore recorded, not by an earlier or later check
- [x] #3 With that comparison removed from the app, the old activation case still passes and the repaired one fails
- [x] #4 The keyword test fails before the change and passes after it, with no second failure behind the first
- [x] #5 The repaired keyword test fails when the app no longer notices a changed keyword default
- [x] #6 Every test in the two files passes
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Run both tests on unmodified dev and record which line of the app refuses in the activation case.
2. Read the app code behind each result and decide which side is wrong.
3. Repair the stand-in and the comparison in the tests. For the activation case, try the smallest repair (accept the keywords, match the message) against the planted fault first.
4. Plant the faults again to check that the repaired tests catch them, then run both files whole.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
In both cases the test was wrong, not the app. Only the two tests, one lesson and this file change.

**Activation case** (`Tests/Backup_Recovery/test_config_file_retirement.py`)

- The stand-in for `bootstrap._control_records` took no keywords, but `bootstrap._records` already passed `activation=False` when the test was added on 2026-09-16. `startup_permission` turns an unexpected error into a refusal on purpose, so storage was refused with `recovery_scope_uncertain` before `_created_config_file_targets` looked at any generation. The test accepted every `ValueError` and `RecoveryRequired`.
- The stand-in now passes the keywords on, and both cases must show `local_snapshot_created_scope_unverified`. The `foreign` case already reached its own check with that message.
- That alone was not enough. The stand-in changed only the profile row, and the same `if` also compares it with the association row and raises the same message, so the planted fault stayed unnoticed. The stand-in now changes both rows.
- With the generation comparison removed from the app, the old test passes, the smaller repair passes too, and the repaired case fails.

**Keyword test** (`Tests/Backup_Recovery/test_config_companion_missing_record_eligibility.py`)

- It compared all keyword defaults of `_control_records` with `{"activation": True}`. PR 3345 added `_budget` and `_custody`, both `None` by default, for the bounded mobile reads. The default the test changes is the same as before, so it now checks only that one.
- Nothing else was hidden behind the failure: the rest of the test and the other six tests of the file pass.
- With the app's check for changed keyword defaults removed, the repaired test fails.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
