---
id: TASK-43140
title: >-
  Bound the persistent malformed owner Inspector test by the rail recovery
  passes, not a 10-poll wall clock
status: Done
assignee:
  - '@claude'
created_date: '2026-11-29T12:30:00Z'
labels:
  - tests
  - flaky
  - console
  - ui
dependencies: []
references:
  - Tests/UI/test_console_inspector_navigation.py
  - tldw_chatbook/UI/Console_Modules/right_rail.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/UI/test_console_inspector_navigation.py::test_persistent_malformed_owner_drains_recovery_with_outer_fallback` checks that the Inspector rail's focus recovery for a section that never settles stops retrying and falls back to the outer body. It bounded that with `attempts=10` polls of 20 ms. The rail's retry budget (`_FocusRecoveryIncident.remaining_reconcile_passes`) was 2 when the test was written (87488c4283, 2026-08-21) and has been 8 on dev since the #2050 merge (8ca6b14740, 2026-08-28), so the drain now needs nine recovery passes and the 10-poll cap has no margin. It timed out in UI Fast Lane (23) on PR #3823 (run 46239855837), which changes no Console code, and in UI Fast Lane (20) on `codex/shared-console-mobile-pr` (run 46165046685, 2026-11-28). The required "Derived artifacts reproduce from their sources" check fails whenever a UI shard does, so this flake turns it red on unrelated PRs. On #3823 it was the only failure. In the other branch's run, UI Fast Lane (33) and (36) also failed, on other tests.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The test passes on a loaded host however long each recovery pass takes, within the file's usual 5 s wait
- [x] #2 The test still fails when the rail never stops retrying, and when it spends more or fewer passes than its declared retry budget
- [x] #3 The test reads the retry budget from the rail rather than repeating the number, and its failure message says how many passes ran
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Measure the drain: polls, seconds, outer reconcile generations and recovery passes per run.
2. Replace the poll cap with a count of the rail's recovery passes that find the incident pending, pinned to the budget plus the final fallback pass.
3. Repeat the test, and run it against an unbounded, an overspending and two underspending rails.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Cause.** A scratch probe (wrapped wait, counting wrappers on `_finish_scheduled_outer_reconcile` and `_reconcile_focus_recovery_state`, local only) on Windows, private test profile, 6 runs: every run took exactly 10 outer reconcile generations and 9 recovery passes (8 retries plus the fallback), but 10 or 11 polls (0.53-1.06 s). The unchanged test failed 5 of 6, then 2 of 6. The product's behaviour is fixed; only the wall-clock time per pass varies.

**Fix** (`Tests/UI/test_console_inspector_navigation.py`, test only). The test wraps the rail instance's `_reconcile_focus_recovery_state` with `monkeypatch` and counts the passes that find the Sources incident still pending. It waits with the file's default 5 s bound and then asserts `passes == budget + 1`, where the budget is the `remaining_reconcile_passes` field default of `_FocusRecoveryIncident`. The owner never settles, so the rail must spend the whole budget: an early fallback would skip the retries a transient owner needs. A first version asserted `0 < passes <= budget + 1`; review pass 2 showed that passed a rail with no retries or one retry. The timeout message names the pass count. The other assertions are unchanged; the node id and its census row are unchanged. `_FocusRecoveryIncident` is imported inside the test: nothing else in the file loads `right_rail` at collection time, and a first draft with a module-level import is what the structural-removal comparison below was run against.

**Verified** 2026-11-29 on Windows 10, Python 3.12.10, private test profile, on dev ad116fca2a:
- Fixed test: 10 of 10 passed, and 6 of 6 again after the import moved (16 of 16).
- Unbounded rail (the retry never decrements): 2 of 2 failed, timing out after 97 and 121 incident passes.
- Overspending rail (incidents created with 20 retries while the field declares 8): 2 of 2 failed, `assert 21 <= (8 + 1)`.
- With the exact pin, on dev 3b7af8cd64: each mutation failed once.
  - No retries: `assert 1 == (8 + 1)`.
  - One retry: `assert 2 == (8 + 1)`.
  - 20 retries: `assert 21 == (8 + 1)`.
  - Never decrementing: timed out after 67 incident passes.
- Exact pin, repeated: 8 of 8 passed, on a host loaded by the mutation and pin runs.
- Whole file `-n 4`, first draft: 38 passed, 2 failed. `test_responsive_hide_and_reveal_hands_off_focus_without_losing_offset` is the known red TASK-24705 node, which is not on the UI census. `test_structural_control_and_boundary_removal_recovers_without_stale_reentry` timed out at "removed boundary recovery to outer body", the same 8-retry drain under a 5 s bound. Run alone, the first draft failed it 3 of 3 while the id sweep loaded the host, and base passed 3 of 3 just after. In three interleaved pairs on a quieter host, base failed 1 of 6 and the first draft 2 of 6, so it is flaky on base too. The import was then moved into the test anyway.
- Whole file `-n 4`, final: 37 passed, 3 failed, none of them this test: the TASK-24705 node, `test_navigation_focuses_overflow_viewport_contains_header_and_preserves_state` and `test_run_boundary_focus_never_leaks_to_sibling_group_control[header]`. Base in the next run: 35 passed, 5 failed (the TASK-24705 node, `test_run_boundary_focus_never_leaks_to_sibling_group_control[body]`, `test_structural_run_recompose_restores_same_stable_action_id`, the structural-removal node and `test_run_sync_preserves_in_place_offsets_then_structural_shrink_clamps`), while this test passed. On both trees the nodes that fail change from run to run at this load.
- ruff 0.16.6 check clean; format leaves my block unchanged (two older spots in the file are unformatted on dev too and were left alone).

Not fixed here: the same CI scan (200 Derived Artifacts runs, 65 failed lane jobs) found two other nodes in this file timing out once each on `codex/shared-console-mobile-pr` (`test_run_boundary_focus_never_leaks_to_sibling_group_control[body]`, `test_run_sync_preserves_in_place_offsets_then_structural_shrink_clamps`). Neither uses `attempts=`.
<!-- SECTION:NOTES:END -->
