---
id: TASK-43602
title: >-
  test_workflow_launch_freshness.py has one test red on dev and two that time
  out joining a thread in CI
status: To Do
assignee: []
created_date: '2026-12-01 06:55'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - tests
dependencies: []
priority: medium
references:
  - Tests/Agents/test_workflow_launch_freshness.py
  - Tests/Chat/test_console_native_preparation.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found when PR #3856 (TASK-36947.4.1) changed one line of `Tests/Agents/test_workflow_launch_freshness.py`. The dev light tier then ran the file on its own, and 3 of its 9 tests failed (run 46585656407, job 142435490421, 2026-12-01).

- **Red on dev.** `test_exclusion_after_native_preparation_retains_original_unknown_custody` fails with `AssertionError: Regex pattern did not match. Regex: 'G_EXCLUDED_PATH_RETAINED_ORIGINAL_CUSTODY'`. The captured input holds only ChaChaNotes transaction logs. It fails the same way when the file runs alone on dev afc574736d, before that one-line change (1 failed, 8 passed on both trees, macOS).
- **Thread join under CI load.** `test_final_collector_is_owned_before_rows_and_drains_on_refusal[False]` and `test_preparation_and_launch_cover_real_dependency_shell_and_sources[_dependency_plan]` fail at `Tests/Chat/test_console_native_preparation.py:703`, `assert not thread.is_alive()`, on a `fleet-*` daemon thread. Both pass locally on dev and on the branch.

Neither failure comes from #3856's change, which moves one late patch onto the shared helper with the same meaning. Each one blocks any PR that changes this file or samples it.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 `test_exclusion_after_native_preparation_retains_original_unknown_custody` passes on dev, or the notes show the diagnostic it expects was retired on purpose and the test is updated to match
- [ ] #2 The native-preparation settle helper waits for the fleet thread without a fixed join timeout that fails under CI load, and the two tests pass in the light tier's one-file run
- [ ] #3 The file passes 3 of 3 when run on its own, the way `scripts/ci/run_light.py` runs it
<!-- AC:END -->
