---
id: TASK-45343
title: Lane the seven non-UI test nodes TASK-44744 added
status: To Do
created_date: 2026-12-06 23:26
labels:
- follow-up
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-44744 added regression tests for AgentRuns calls that outlived a cancelled wake delivery, review admission, wake settlement or mount seed, and direct tests of the shared wait-to-end helper. Seven of those nodes sit in files no PR lane runs, so a regression there would only show in the nightly suite. A task PR may not edit workflow files, so they were left for a lanes change: Tests/Chat/test_console_fleet_wake.py::test_dispose_retires_agent_runs_after_a_cancelled_deliverys_read_ends, ::test_a_cancelled_mount_seed_ends_only_after_its_agent_runs_read, ::test_a_cancel_while_joining_the_deadline_watcher_still_settles_the_wake and ::test_a_refusal_ready_when_the_turn_completes_does_not_stop_the_session; Tests/Agents/test_code_review_boundary_ledger.py::test_cancelled_review_admission_ends_only_after_its_agent_runs_read; Tests/Backup_Recovery/test_finite_db_retirement.py::test_owned_call_to_end_raises_one_cancel_after_its_callback_ends and ::test_owned_call_to_end_passes_an_uncancelled_result_and_error_through.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each listed node runs in a named PR lane, or the lane census records why it should not
- [ ] #2 The chosen lanes keep their margins, with measured serial seconds recorded
- [ ] #3 Each newly laned node is shown collected by its lane's exact argv
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->

<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
