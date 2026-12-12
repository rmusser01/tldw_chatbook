---
id: TASK-40637
title: "Eight test_console_headless_approval.py nodes pass or fail run to run, on dev and on a branch, under load"
status: Done
assignee: []
created_date: '2026-11-12 15:21'
labels:
  - follow-up
  - tests
  - console
  - flaky
dependencies: []
priority: low
references:
  - Tests/UI/test_console_headless_approval.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found while reviving PR #3446 (TASK-33620.15.53) on 2026-11-12. Other sessions' pytest runs kept the host heavily loaded throughout. The PR does not touch the approval code. On origin/dev 4b90eb860b and on the rebased branch alike, these nodes in `Tests/UI/test_console_headless_approval.py` failed in some runs and passed in others. Evidence: whole file 2x per side, run in parallel; node-only reruns 2-3x per side; one node at a time 3x per side.

- `test_background_decision_updates_runtime_attention_until_resolution`: alone, dev passed 1/3 and the branch 2/3. It passed in all four whole-file runs. `runtime.console_needs_attention` is still False just after `_settle` sees the armed round (`:1151`).
- `test_each_hidden_decision_id_emits_one_sanitized_notice`: alone, 2/3 on each side, with two notices of three (`:1186`).
- `test_hidden_announcer_rejects_session_type_and_id_mismatch`: alone, dev 2/3 and the branch 3/3. Whole file: dev 1/2, the branch 2/2.
- `test_two_rapid_background_rounds_announce_exact_ids_without_legacy_park`: whole file, dev 1/2 and the branch 0/2. Node-only, 1/2 on each side.
- `test_reprojection_never_renders_an_exhausted_head[over-approval]`: whole file, dev 1/2 and the branch 1/2.
- `test_reprojection_never_renders_an_exhausted_head[exact-skill_script]`: whole file, dev 1/2 and the branch 2/2.
- `test_reprojection_never_renders_an_exhausted_head[over-skill_script]`: red once, in a whole-file run on the branch. Green in five node-only reruns, three of them on dev.
- `test_mixed_background_rounds_announce_individually_and_cleanup_exactly`: whole file, dev 2/2 and the branch 1/2.

The first two share a shape, and the others may too. The test waits until a worker thread's approval round shows up in `_pending_approval_rounds`, then asserts state that the same thread publishes only afterwards: the attention projection, or the third notice. Under load the assertion can run between the two. The file runs on no PR lane. Eight other nodes in it fail in every run on both sides; they are not in this task's scope.

2026-11-29, from TASK-41058: all eight nodes now wait on the state they assert. The three reprojection nodes and `test_hidden_announcer_rejects_session_type_and_id_mismatch` wait for the answerable head, `test_background_decision_updates_runtime_attention_until_resolution` for the published attention, and `test_each_hidden_decision_id_emits_one_sanitized_notice`, `test_two_rapid_background_rounds_announce_exact_ids_without_legacy_park` and `test_mixed_background_rounds_announce_individually_and_cleanup_exactly` for the announcement markers. No sleep and no wider timeout (criterion 2). TASK-41058 then ran the file 6 times at `-n 4` (load 18 to 27): these eight passed every time. The 20 of 20 runs of criterion 1 were not run and stay open here.

<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each of the eight nodes passes 20 of 20 consecutive runs, alone and in file order, on a loaded host (for example beside a `-n 8` run of another suite)
- [x] #2 Each fix waits on the state it asserts rather than on an earlier signal from the same worker thread, and adds no fixed sleep and no wider timeout
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Close-out, 2026-12-11 (branch docs/backlog-close-out-fixed-flake-tasks, base origin/dev 647f3e6484). No code changed here. The fix is ad868f2481 (TASK-41058).

**AC#1.** Windows 10, private-profile runner (`run_private.py <worktree> ...` -> `Tests.windows_private_fixture_runner`). `pytest-repeat` is not installed, so the file path is passed 20 times with `--keep-duplicates`, which repeats the selection in one process the way `--count` would.
- Alone: one process per node, each running only that node 20 times in a row: `-q -p no:xdist --keep-duplicates Tests/UI/test_console_headless_approval.py` (20 times) `-k "<node>"`. All eight printed `20 passed, 1200 deselected`. These 20 repeats share one process, unlike the fresh process per run used for TASK-31881 and TASK-35713. So they cover a cold-start flake (first import, first app boot in the process) only once per node, which is weaker coverage of that kind of flake. For the three parametrised nodes, `-k` was `test_reprojection_never_renders_an_exhausted_head and over-approval`, `... and exact-skill_script` and `... and over-skill_script`. Times 15:52 to 16:09.
- File order: one process ran the whole 61-node file 20 times in order: `-q -p no:xdist --keep-duplicates -rA Tests/UI/test_console_headless_approval.py` (20 times). Result `1220 passed in 2962.94s`, 16:09 to 16:59. The `-rA` lines show every node of the file, the eight included, PASSED 20 times, with no FAILED or ERROR result. The eight other nodes this description calls always red passed too.
- Load, from `typeperf "\Processor(_Total)\% Processor Time"` every 10 s on 20 logical CPUs. Alone runs: each node's median was 77-95 % (overall min 70, max 98 %). File-order run: min 29, p25 55, median 60, p75 67, max 91 %, and at least 50 % in 92 % of the 298 samples. Other sessions' test runs made most of it; this work added two pytest processes at most. That is at least as heavy as a `-n 8` run of another suite on this machine.

**AC#2, read from ad868f2481.**
- The three reprojection nodes and `test_hidden_announcer_rejects_session_type_and_id_mismatch` wait for the answerable head (`_wait_for_answerable`).
- `test_background_decision_updates_runtime_attention_until_resolution` waits until `runtime.console_needs_attention` is True and the last attention update is True.
- The notice, two-rapid-rounds and mixed-rounds nodes wait for their announcement markers (`_wait_for_announced`).
- Every wait keeps the 5.0 s `_settle` default, or the 3.0 s the call had before. No sleep was added.
<!-- SECTION:NOTES:END -->
