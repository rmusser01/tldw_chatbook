---
id: TASK-45928
title: Workflow launch freshness tests fail under heavy local load
status: To Do
assignee: []
created_date: '2026-12-11 20:25'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - testing
  - flaky
dependencies: []
priority: medium
references:
  - Tests/Agents/test_workflow_launch_freshness.py
  - Tests/Chat/test_console_native_preparation.py
---

## Description

`Tests/Agents/test_workflow_launch_freshness.py` fails on plain dev (d8e6e3b175) whenever the machine is heavily loaded. Measured 2026-12-11 at load averages 62-77 with `-n 4`: three runs on dev gave 2-3 failures plus 3-10 errors each; three runs on PR #4095's branch gave 1-3 failures. The first CI run of #4095 passed the file, so this is a local-load flake and not a CI red.

Failure shapes:
- `assert not thread.is_alive()` after the 5 s `thread.join` in `_settle_native_for_test` (`Tests/Chat/test_console_native_preparation.py`);
- teardown `assert (ExecutionSnapshot...) == ()`, meaning an execution was still held when the test ended;
- `assert 1 == 0` and `Regex pattern did not match`, mostly in `test_dependency_source_change_refuses_before_child_commit[*]`.

The nodes that fail most often are `test_final_collector_is_owned_before_rows_and_drains_on_refusal[False]` and `test_exclusion_after_native_preparation_retains_original_unknown_custody`. Local verification is not trustworthy while these nodes fail at random.

## Acceptance Criteria
- [ ] The cause of each failure shape is recorded: a fixed wait that a slow worker exceeds, or a real ordering bug in the product.
- [ ] The file passes 5 consecutive `-n 4` runs on a machine at load average >= 60.
- [ ] Any product ordering bug found is fixed or filed separately, with a test that fails without the fix.
