---
id: TASK-45342
title: run_citation_db_call repeats run_owned_db_call_to_end's shield-and-wait loop
status: Done
assignee:
- '@claude'
created_date: 2026-12-06 20:57
labels:
- follow-up
updated_date: 2026-12-09 22:28
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Chat/citation_key_first_use.run_citation_db_call carries its own copy of the loop that DB/base_db.run_owned_db_call_to_end (TASK-44744) now provides: shield the owned call, keep waiting through cancellation, retrieve a late error, re-raise. Two copies of a cancellation contract drift apart; one should delegate to the other.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 run_citation_db_call keeps its memory-database inline path and otherwise delegates to run_owned_db_call_to_end, with no second copy of the loop
- [x] #2 The existing citation-key cancellation tests pass unchanged
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Keep run_citation_db_call's inline path for a missing or memory database exactly as it is.
2. Replace the rest (its create_task + shield + wait-through-cancel + late-error retrieval loop) with one await of DB/base_db.run_owned_db_call_to_end, whose contract is the same: shield the owned call, keep waiting through cancellation, drop a late error, re-raise the cancel.
3. No test edits (criterion #2): run the existing citation-key cancellation tests unchanged (Tests/Chat/test_citation_key_first_use.py, test_citation_key_publication_races.py, Tests/Performance/test_console_citation_count_host_shutdown.py, Tests/UI/test_console_citation_readiness.py) and the owned-call contract tests in Tests/Backup_Recovery/test_finite_db_retirement.py. As a check that the cancellation tests reach this code, show one red under a temporary mutation of the delegated path, then revert.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Summary: run_citation_db_call keeps its inline path for a missing or memory database and otherwise awaits DB/base_db.run_owned_db_call_to_end; its own copy of the shield, wait-through-cancel and late-error loop is gone.

The two loops had the same contract (shield the owned call; on cancel keep waiting until it ends; retrieve and drop a late error; re-raise the cancel). run_owned_db_call_to_end passes _read_only=False, run_owned_db_call's default, so the owned call is the same. The import stays function-local and names a module already loaded at boot, so no boot-import pin moves.

Changes: Chat/citation_key_first_use.py only. No test was edited (criterion #2).

Evidence (2026-12-09, branch arch/fu-wake-dispose2, not rebased onto newer dev):
- Existing tests unchanged, -n 4 --dist loadfile: Tests/Chat/test_citation_key_first_use.py, test_citation_key_publication_races.py, Tests/Performance/test_console_citation_count_host_shutdown.py, Tests/UI/test_console_citation_readiness.py and Tests/Backup_Recovery/test_finite_db_retirement.py (the owned-call contract tests): 101 passed.
- Reach check: with the delegated line temporarily put on bare run_owned_db_call, test_citation_key_first_use.py::test_cancellation_during_issued_cas_drains_its_actual_commit failed (AssertionError: the cancelled task was done while its issued commit still ran); reverted.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
