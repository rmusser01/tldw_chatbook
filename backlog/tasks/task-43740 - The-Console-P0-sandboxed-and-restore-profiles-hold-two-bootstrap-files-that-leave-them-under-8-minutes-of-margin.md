---
id: TASK-43740
title: "The Console P0 sandboxed and restore profiles hold two bootstrap files that leave them under 8 minutes of margin"
status: In Progress
assignee:
- '@claude'
created_date: '2026-11-30 21:56'
updated_date: '2026-12-03 16:48'
labels:
- follow-up
- ci
- console
priority: medium
references:
- .github/workflows/derived-artifacts.yml
- Tests/CI/test_response_rules_critical_gate.py
- Tests/UI/test_console_trace_recovery_after_provider_error.py
- Tests/Chat/test_console_trace_action_calls.py
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in round 30 (2026-11-30) while rebalancing the Console P0 gate on nightly data (TASK-42652, owner decision 4: move files by measured times, nothing new into the admission-sensitive profiles, every P0 profile at least 8 minutes under its 35-minute cap).

#3717 put the mounted trace-recovery file last in the sandboxed profile, and #3844 grew it (38 to 109 tests) and the traced-actions file in the restore profile (about 182 to 300 tests, the new Retry tests). Both files are bootstrap_profile, so each must run last in its invocation. Measured from the CI logs (progress-line timestamps) since those merged, on the 2026-11-30 nightly and the seven full PR runs of 2026-11-30:

| Profile | Job time | Its big file |
|---|---|---|
| sandboxed | 19.7-28.3 min (8 runs) | trace-recovery file 747-1135 s |
| restore | 20.0-31.9 min (8 runs) | traced-actions file 1057-1671 s |

Before #3717 the sandboxed profile took 5.9-8.1 min; before #3844 restore took 12.8-16.9.

Rebalancing inside the gate cannot fix it:
- The two profiles hold about 49.8 test-minutes at a median runner (each profile's runs scaled by their speed on shared files), about 25 each, with 1-1.6 min of setup a job. Moving files between them changes nothing at the median.
- The admission-sensitive profiles may take nothing new (owner decision 4), and after TASK-42652's move they replay at 16.4-24.6 min.
- The traced-actions file alone took 27.9 min on the slowest run, so no profile holding it whole can keep 8 minutes of margin.

Options (an owner question; not decided here):
1. **Split the traced-actions file by node ids into a fifth profile (Recommended).** The Retry tests (#3844, about 10 median minutes) run in a new "restore 2" profile. A pin requires every test function of the file to run in exactly one of the two profiles. Cost: one more runner on each nightly and each PR into main. Projected: restore about 15 and restore 2 about 12 at a median runner, both under 20 at the slowest runner seen.
2. **Split the file itself.** Move the Retry tests into a new test file run by that fifth profile. Cleaner pins, but other round-30 streams edit the file now.
3. **Accept** about 3-8 minutes of margin for these two profiles.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The owner's choice among the options is recorded
- [ ] #2 Over the next 10 nightly runs after the change, the sandboxed and restore profiles (and any new one) each end at least 8 minutes under the cap, or the accepted margin is recorded
- [x] #3 The lane pins match the new lists, and every test of a file split by node ids runs in exactly one profile
<!-- AC:END -->

## Implementation Plan

1. Measure each test function of the two files serially with the lane flags, and each profile's other parts from the CI logs.
2. Scale each function to its file's slowest CI run, and choose whole functions for a fifth profile so that all three profiles land about 20 min at that speed.
3. The home steps run their file whole with those functions deselected; the new profile runs them by node id. Pin exactly-one, and let the tier policy treat such a split file as laned.

## Implementation Notes

Round 30 (ci stream). **AC#1:** owner decision 8 of 2026-11-30, "Add one P0 profile (Recommended)": "One more Console P0 runner on each nightly run and each PR into main. The two big files' tests are spread over three profiles by node id, each targeted at least 8 minutes under the cap. A pin makes every test run in exactly one profile."

**Measured.**
- Serially with `--timeout=180`, `-p no:xdist`, load 13-17, dev a1e85a8fc9 + this branch:
  - the trace-recovery file: 109 passed in 829.8 s (826.3 s of tests, 40 functions);
  - the traced actions file: 300 passed in 1342.4 s (1341.4 s, 73 functions).
- Their slowest CI runs were 1135 s and 1671 s, so the factors are x1.374 and x1.246.
- From the logs since #3717/#3844, slowest runs: the sandboxed profile's other targets 438 s, restore's other targets 181 s. Setup and collection take about 1.6 and 1.0 min.

**Split.** The new matrix profile `traced` runs these functions by node id. Their home step runs the file whole with exactly these functions deselected (`--deselect=<file>::<function>`).
- Five trace-recovery functions (343.2 s serially): `test_a_retry_may_drop_rows_of_turns_off_its_branch`, `test_retry_anyway_is_disabled_when_the_send_changed_its_rows`, `test_a_recovered_retry_keeps_regenerate_and_the_next_turn_captured`, `test_a_replay_that_was_not_sent_changes_no_hook_row_and_no_choice`, `test_retry_response_resumes_the_request_the_app_still_holds`.
- Seven traced-actions functions (596.6 s): `test_a_recovered_retry_keeps_the_next_messages_captured`, `test_an_action_on_the_turn_after_a_skipped_failed_reply`, `test_an_action_is_traced_and_so_is_the_next_message`, `test_a_recovered_retry_is_proved_by_every_call_its_turn_sent_before_it`, `test_a_refused_action_leaves_the_chat_as_it_was`, `test_a_recovered_retry_is_refused_unless_every_earlier_call_failed`, `test_after_a_failed_action_the_next_message_is_sent`.
- **At each file's slowest CI speed:**
  - sandboxed: 1.6 + 7.3 + 11.1 = about 20.0 min;
  - restore: 1.0 + 3.0 + 15.5 = about 19.5;
  - traced: 1.5 + 7.9 + 12.4 = about 21.8.
  
  So each lands 5-7 min under the 27-min target. New test functions go to the two home profiles.
- **Collection check:** the trace-recovery file collects 109 items: home 67, traced 42, 0 overlap, 0 missing. The traced actions file collects 300: home 192, traced 108, 0 overlap, 0 missing.

**Pins (AC#3).**
- `Tests/CI/test_console_p0_regression_gate.py`: `test_every_test_of_the_split_files_runs_in_exactly_one_p0_profile`.
  - It checks that every traced node is a function of its file, deselected in its home step and run nowhere else.
  - It checks that no deselect lacks a traced node.
  - It checks that no named function is a prefix of another function in its file (`--deselect` matches prefixes), and that every traced target is `bootstrap_profile`.
  - Its negative controls each fail the pin: a node not deselected, an orphan deselect, a foreign node, a prefix collision and a renamed function.
- `Tests/CI/test_response_rules_critical_gate.py`: `validate` lets a `--deselect=` token hand only a traced node over; its INHERITED lists now include the traced step.
- Also updated: the matrix and step pins in `test_ci_queue_pressure_contract.py`, `test_self_hosted_runner_routing.py` and `test_derived_artifacts_workflow.py`, plus ADR-103's counts (33 eligible test jobs, 33 runners, 34 with perf-guard) and a dated amendment.

**Light tier.** `scripts/ci/tier_policy.py`'s `lane_reason` now refuses only deselected nodes that no PR lane step runs. Without that, a dev PR editing either file would no longer run it in the light job. A new test in `Tests/CI/test_tiered_ci.py` was red without the change.

**AC#2** needs the 10 nightlies after merge, so this task stays In Progress.

**Review round 1 (2026-11-30).** Three more targets join the gate's profiles:
- **traced:** the prompt mix-in retry file (whole, last; 132.2 s serially), from dreams-boundary, so this profile is about 24.0-24.8 of 35.
- **sandboxed:** the async MCP snapshot file (about 105 s, before the trace-recovery file), about 22.4.
- **restore:** the default-config send file (about 98 s, last), about 21.5.

The split pin now allows the named whole files in `TRACED_EXTRA_FILES` in the traced profile.

**Overlap with open PR #3804** (review round 1, correcting the earlier report's "no textual conflict").
- **Workflow:** both branches insert at the admission-sensitive 2 step's comment block, after the TASK-42513 line.
- **ADR-103:** both change its counts; combined 34 eligible test jobs, 34 runners, 35 with perf-guard.
- **Time:** #3804 also puts the native workflow planning file (328-600 s on the 11-30 PR runs) into that tail, so with both the tail replays at 22.1-38.3. The traced profile cannot take that file either (about 24.8 now), so whoever lands second re-places it.

**AC#2 record (round 31, 2026-12-03).** Nightly regression runs since #3852 merged (2026-12-01 03:17Z); each head contains it. Console P0 job wall time (job start to end, setup included) from the run's job records, cap 35 min, so 27 is the 8-minute line:

| Nightly run (date, head) | sandboxed | restore | traced | admission-sensitive | admission-sensitive 2 |
|---|---|---|---|---|---|
| 46617169240 (12-01, a427772225; run cancelled, the P0 jobs completed) | 16.2 | 23.3 | 21.4 | 20.8 | 16.2 |
| 46851863567 (12-02, dd853d98f3) | 18.2 | 18.8 | 23.2 | 17.2 | 19.5 |
| 47078066782 (12-03, 8915d6bede) | 18.2 | 23.5 | 19.0 | 21.3 | 15.1 |

Every profile ended at least 11.5 minutes under the cap (slowest: restore 23.5). 3 of the 10 nightlies have run, so the task stays In Progress.
