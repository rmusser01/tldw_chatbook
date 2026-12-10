---
id: TASK-45343
title: Lane the seven non-UI test nodes TASK-44744 added
status: Done
assignee:
- '@claude'
created_date: 2026-12-06 23:26
updated_date: 2026-12-10 01:20
labels:
- follow-up
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-44744 added regression tests for AgentRuns calls that outlived a cancelled wake delivery, review admission, wake settlement or mount seed, and direct tests of the shared wait-to-end helper. Seven of those nodes sit in files no PR lane runs, so a regression there would only show in the nightly suite. A task PR may not edit workflow files, so they were left for a lanes change: Tests/Chat/test_console_fleet_wake.py::test_dispose_retires_agent_runs_after_a_cancelled_deliverys_read_ends, ::test_a_cancelled_mount_seed_ends_only_after_its_agent_runs_read, ::test_a_cancel_while_joining_the_deadline_watcher_still_settles_the_wake and ::test_a_refusal_ready_when_the_turn_completes_does_not_stop_the_session; Tests/Agents/test_code_review_boundary_ledger.py::test_cancelled_review_admission_ends_only_after_its_agent_runs_read; Tests/Backup_Recovery/test_finite_db_retirement.py::test_owned_call_to_end_raises_one_cancel_after_its_callback_ends and ::test_owned_call_to_end_passes_an_uncancelled_result_and_error_through.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each listed node runs in a named PR lane, or the lane census records why it should not
- [x] #2 The chosen lanes keep their margins, with measured serial seconds recorded
- [x] #3 Each newly laned node is shown collected by its lane's exact argv
<!-- AC:END -->

## Implementation Plan

1. Find where each node's file or subsystem already runs (derived-artifacts.yml PR lanes, Tests/CI target tuples), and each lane's recent CI job times from the Actions API.
2. Measure each node's serial seconds (`-p no:xdist`, the lane's flags) through run.sh.
3. Add the nodes that run in no lane to the lane that fits, with a budget comment in the precedent's form and the matching Tests/CI target tuple entries; nodes a whole-file entry already runs get a note, not a second entry.
4. Show each node collected by its lane's exact argv (`--collect-only -q`).
5. Tests/CI (-n 4), preflight, ruff gates; commit with the task id.

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Five of the seven nodes were on no PR lane and now are; the two finite-retirement nodes already ran on one. Budget comments in `.github/workflows/derived-artifacts.yml` and the matching `Tests/CI/test_ci_queue_pressure_contract.py` target tuples changed together.

- **Four fleet-wake nodes, in `recovered-suites` (PR lane (recovered suites)).** They follow TASK-39119's three fleet-wake nodes, which come from the same file and are also private-profile tests (each body runs in a child process). They pass under that step's `--storage-lease-guard`. `pr-fast-lane`, the other lane that runs this file by node, ran up to 32.7 of its 35 min.
- **Review-admission node, last in `pr-fast-lane-admission` (admission-sensitive).** That step holds the owned-connection retirement suites (operation-owned connection retirement, run-log connection ownership) and two other bootstrap_profile Tests/Agents files. The node's file is bootstrap_profile, and the node leaves a WorkspaceDB lease (`left 1 new live storage lease(s) open: ... tldw_chatbook_workspaces.db`). The lease-guarded jobs, `recovered-suites` and `dreams-boundary`, refuse that lease. In `dreams-tracking`, run ahead of the finite-retirement file in one process, it gave 18 failed, 49 passed ("a backup's local pause could not drain"). `pr-fast-lane-admission-4`, which runs the Console wake files, hit its 35-min cap twice (runs 47878425919 and 47405252134).
- **Two finite-retirement nodes (3 cases): no new entry.** `dreams-tracking` has run `Tests/Backup_Recovery/test_finite_db_retirement.py` whole since round 24 (2026-11-23), so the description's "no PR lane runs" is wrong for them. A step comment records that they run there and must run once.
- **Serial seconds** (`-p no:xdist`, the steps' flags, through run.sh):
  - the four wake nodes: 16.4 s for the four (calls 3.2-3.9 s) at load 15-17, and 5.0-5.4 s each at load 55-57;
  - the review node: 2.3-2.7 s at load 16;
  - the three finite cases: 1.8-1.9 s.
- **Margins.** Job times are the 24 completed runs from 2026-12-04 to 12-09 (Actions API):
  - `recovered-suites`: median 29.2 / max 33.0 of 40 min. At 2.6x the four add about 0.7 min, so about 33.7 at worst and 6.3 left.
  - `pr-fast-lane-admission`: median 24.2 / max 30.8 of 35 min. The node adds about 6 s, so about 4.1 min left.
  - `dreams-tracking`: unchanged (max 23.6 of 30).
- **Collected by each lane's exact argv** (`--collect-only -q` appended, through run.sh):
  - `recovered-suites`: 2278/2279 collected, the four ids right after `test_a_wake_reply_is_the_durable_active_leaf[True]`;
  - `pr-fast-lane-admission`: 800 collected, the review node the 800th;
  - `dreams-tracking`: 1767 collected, including `test_owned_call_to_end_raises_one_cancel_after_its_callback_ends[returns]`, `[raises]` and `test_owned_call_to_end_passes_an_uncancelled_result_and_error_through`.
  - `pr-fast-lane-arch` is unchanged (1609).
- **Checks run:**
  - the recovered-suites fleet-wake neighbourhood with that step's flags: 11 passed;
  - the admission step's last two files plus the node: 85 passed;
  - `Tests/CI` plus `Tests/Packaging/test_python_runtime_floor.py` at `-n 4`: 2451 passed, 2 skipped;
  - the preflight job's lane-target overlap and resolve check: 2 passed;
  - preflight (Python 3.12), `ruff --select F` and `Tests/lint/ruff_gate.py`: all pass;
  - `Tests/Architecture` serially: 1609 passed, 5 skipped.
- **Red evidence:** with the five tuple entries removed and the workflow kept, `test_recovered_suites_lane_is_one_serial_guarded_minimal_python_312_job` and `test_admission_target_set_is_exact` failed on their argv assertions. Both were green again after the restore.
- **Light-tier side effect:** after this change, a light-tier PR that edits the review ledger file runs only the laned node, not the whole file. `scripts/ci/tier_policy.py` runs a file the lanes name only by node "never whole".
- **Files changed:**
  - `.github/workflows/derived-artifacts.yml`
  - `Tests/CI/test_ci_queue_pressure_contract.py`
- **Follow-up round (2026-12-10, stacked on TASK-45340/45341/45342's branch):** four more fleet-wake nodes joined `recovered-suites` right after the four above. They are TASK-45341's `test_dispose_retires_agent_runs_after_a_cancelled_progress_intakes_read_ends` and the TASK-45340/45341 past-the-grace nodes: `test_a_delivery_read_past_the_grace_is_named_in_the_retirement_refusal`, `test_a_settlement_past_the_grace_starts_no_agent_runs_call_after_retirement` and `test_a_queued_intake_read_past_the_grace_keeps_agent_runs_unretired`.
  - All four are `@private_profile_test` and pass under the step's `--storage-lease-guard`: 4 passed in 11.4 s serially at load 7. The neighbourhood with the eight wake nodes and the retry file gave 15 passed.
  - Collected by the lane's exact argv: 2282/2283, the four right after `test_a_refusal_ready_when_the_turn_completes_does_not_stop_the_session`.
  - Margin: the job's max is still 33.0 of 40 over 25 runs to 12-09. At 2.6x the four add about 0.5 min, so about 34.2 at worst with all eight.
  - `Tests/CI` at `-n 4` gave 2445 passed, 2 skipped.
- **Second follow-up round (2026-12-10, after TASK-45340/45341's review fixes):** four more nodes.
  - Three are `@private_profile_test` nodes that join `recovered-suites` after the four above: `test_a_returned_wakes_fenced_settlement_goes_to_review_and_is_not_woken_again`, `test_the_deadline_watcher_returns_quietly_at_the_agent_runs_fence` and `test_a_mount_seed_past_the_grace_is_named_in_the_retirement_refusal`. Under the lease guard they took 7.3 s serially at load 5, and the lane's wake neighbourhood gave 18 passed. The lane projects to about 34.5 of 40 min at worst.
  - `Tests/Agents/test_code_review_boundary_ledger.py::test_review_admission_agent_runs_read_is_registered_and_fenced` leaves the same WorkspaceDB lease as its sibling. It runs last in `pr-fast-lane-admission`, after the sibling: 1.3 s alone at load 5. The whole step run serially by its exact argv gave 796 passed, 2 skipped, 3 xfailed in 1145.8 s at load 5-17, both ledger nodes passing at its tail.
  - Collected by the exact argv: `recovered-suites` 2285/2286, the three at the end of the wake block; `pr-fast-lane-admission` 801, the new node the 801st.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
