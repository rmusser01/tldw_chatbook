---
id: TASK-45305
title: "Three tests in the claim-ownership area are red on plain dev"
status: Done
assignee:
- '@claude'
created_date: '2026-12-06 08:24'
updated_date: '2026-12-06 17:40'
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
- [x] #1 All three tests pass on a quiet machine, 3 of 3
- [x] #2 Each fix names its cause with evidence, and keeps the test's behaviour assertions
<!-- AC:END -->

## Implementation Plan

1. Re-measure each node on the base, find the drift per test, fix in the test.

## Implementation Notes

All three were test drift or test races; no product change.

- `test_host_return_is_visible_only_with_its_decided_durability`: `OrdinaryTurn.host_returned` (TASK-42605, TASK-40716) now calls `member.settlement.settle(durable=False)` for a never-durable member and `self.runtime._wake_first_send()`. The hand-built turn had `settlement=None` and no `runtime` (red at base: the first error is `'NoneType' object has no attribute 'settle'`; the `runtime` AttributeError in the task text is the next one). The test now uses a REAL claim (`WorktreeActivity().try_acquire(...)`) and an autospecced `ConsoleRuntime`, asserting `restart_refusal(...) is not None` after the returns (the real `settle(durable=False)` effect) and `_wake_first_send.assert_called_once_with()`. Mutations each red: settle call removed, `durable=True`, wake call removed.
- `test_borrowed_tree_keeps_its_unsettled_claim_after_both_publications_fail`: waited for `reservation.completion` to leave "pending", but an unresolved publication keeps its ticket unretired, so the public completion stays "pending" by design (`ChangeReviewReservation.completion`, models.py; the sibling `test_original_end_owner_survives_actual_publication` asserts the same). The test now waits on `_completion.disposition` == unresolved, asserts completion is still "pending", and asserts the original owner stays admitted (the unretired ticket holds it) instead of `not is_admitted`; the contender-refused assertion is unchanged (message reworded; retirement is intentionally unreached when both publications fail). The old `not owner.is_admitted` was green when written (e88d5c6990, 2026-11-01) and went stale at 11d71e5db5 (2026-11-02), which passes `durable=False` for an unresolved publication so the ticket stays unretired (`_failed_write`); 7627d3067e pinned that in the sibling test. The flip matches ADR-285 (failed required writes retain protection; clarification added 2026-12-06). Open PR #3345 (codex) edits `test_unproven_tool_cleanup_run.py` from the line after test 1's last edited line: a trivial rebase for whoever lands second.
- `test_original_opaque_claim_is_borrowed_and_bounded_claim_refuses`: race. The first claim retires on the owner drain callback about 20 ms after `finish_root()` (probe: claims gone after 0.018-0.021 s); the second `try_acquire` ran immediately and got `None`, then `register` raised "native change-review source unavailable" and the finally hit `None.settle`. It is a race: reviewers saw it red 2 of 3 and 5 of 5 at different loads, and it passed once alone for the first implementer. Green 3 of 3 after; the test now waits for the opaque footprint to be acquirable.

Evidence: each node 3 of 3 alone; both files whole at -n 2 (54 passed, 40 s, load about 12). Serial: test_worktree_activity 1.5 s, test_native_legacy_hook_handoff 28.4 s, test_native_change_review_ownership 73.7 s.
