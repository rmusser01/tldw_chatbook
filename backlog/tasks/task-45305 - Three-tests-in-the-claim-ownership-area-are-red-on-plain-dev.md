---
id: TASK-45305
title: "Three tests in the claim-ownership area are red on plain dev"
status: To Do
assignee: []
created_date: '2026-12-06 08:24'
updated_date: '2026-12-06 08:24'
labels:
- follow-up
- tests
priority: medium
references:
- Tests/Workspaces/test_native_change_review_ownership.py
- Tests/Agents/test_unproven_tool_cleanup_run.py
dependencies:
- TASK-42605
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in round 32 (TASK-42605 review), all red at dev 69c2bc04d5 with and without that task's change, and named by no earlier task.

- `Tests/Workspaces/test_native_change_review_ownership.py::test_borrowed_tree_keeps_its_unsettled_claim_after_both_publications_fail` fails serially with "native transition did not complete" (the 5 s `wait_for` deadline), twice in a row on a quiet single run.
- `Tests/Agents/test_unproven_tool_cleanup_run.py::test_host_return_is_visible_only_with_its_decided_durability` fails with `AttributeError: 'OrdinaryTurn' object has no attribute 'runtime'`: the test builds a turn without the `runtime` attribute that `host_returned` now reaches.
- `Tests/Workspaces/test_native_change_review_ownership.py::test_original_opaque_claim_is_borrowed_and_bounded_claim_refuses` fails deterministically alone at the base with `ValueError: native change-review source unavailable` (then `AttributeError` in its finally).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 All three tests pass on a quiet machine, 3 of 3
- [ ] #2 Each fix names its cause with evidence, and keeps the test's behaviour assertions
<!-- AC:END -->
