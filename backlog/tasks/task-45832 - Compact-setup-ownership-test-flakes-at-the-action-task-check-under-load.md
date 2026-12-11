---
id: TASK-45832
title: Compact-setup ownership test flakes at the action-task check under load
status: To Do
assignee:
  - '@claude'
created_date: '2026-12-10 23:37'
updated_date: '2026-12-11 06:08'
labels:
  - follow-up
  - flaky-test
dependencies:
  - TASK-36511
priority: medium
references:
  - Tests/Performance/test_compact_setup_ownership.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`test_compact_setup_retains_owner_source_choices_and_native_callback` fails intermittently at its child script's `assert gate.action_task is not None and gate.action_task.done()` (script line 224), right after mount and the remove/dispose jobs are awaited. The test is run by Perf Guard's "UI latency guardrails" job.

Seen on 2026-12-10:
- CI: PR #4068 ([choice] and [missing_providers]); codex/verify-4059-ci-* (two runs, 3 and 1 failing lines).
- Locally on dev: 1 failure in 3 runs of the file (15 params each); 2–4 per run under heavier machine load.

Line 224 assumes the gated action has finished once the jobs it raced are awaited. Under load it has not always finished yet. This is distinct from TASK-43844 (a child retired at its deadline).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The cause is named: either the product lets the action outlive the awaited jobs (a product bug, fixed in the product), or the test checks before a completion it never awaited
- [ ] #2 The file passes 40/40 runs under 4 concurrent loops of 10, against a measured failure rate on dev under the same load
- [x] #3 The assertion still fails when the action is left unfinished (negative control)
- [ ] #4 `test_compact_model_original_checked_read.py`, which failed in the same runs from the same UI-loop stall, passes 40/40 runs under the same 4 concurrent loops of 10, against its measured failure rate on dev under the same load
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Diagnose under load: run both compact gate files in 4 concurrent loops with a temporary, uncommitted probe that records the loop probe's lag, the release time, the main-thread stack at the 100 ms timeout (`TLDW_LOCAL_COMPACT_STACKS=1`) and every UI-loop step over 20 ms (wall and CPU) in the probe window. Read the gate (`CompactSetupControlGate`, `OriginalCompactModelReadGate._control`) against that data to name which completion the line-232 check depends on, and cite the commits that introduced it.
2. Measure the dev failure rate: 4 concurrent loops of 10 runs of both files at `-n 4` on plain dev, recording the load.
3. Fix at the cause (product if the product lets the action outlive the awaited jobs; the gate if the test checks a completion it never awaited), keeping the owner-ruled 100 ms probe bound and every existing assertion.
4. AC#2: 4 concurrent loops of 10 on the branch under the same load. AC#3: leave the action unfinished under a temporary edit and show the check still fails.
5. If `test_compact_model_original_checked_read` shares the cause, add an AC and give it the same evidence; otherwise report the diagnosis.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Cause (AC#1).** Neither framing in AC#1 holds: the action never starts at all. The gate's controller (`_control`, `3e618d7119`) queues `_probe` on the UI loop and waits at most 100 ms (owner ruling, TASK-36511) before it sets `release`. A UI-loop step longer than that runs `_probe` after the release, so `action_task` is never created and line 224 fails. Every failing receipt showed `called_after_release=True` and `action_task=None`.

The stall at ordinary load is the Console tool-cost `landed` callback. It repaints through `load_settings`, which blocks on the config lock the gate holds. PR #4070 (TASK-36511, branch `codex/console-compact-36511`) moves that repaint off the held read.

Under heavy load (43-84) a second stall appears: the 5 s startup timer (`f1f7f6a5d8`) seeds the agent-lessons root on the UI loop, under an IMMEDIATE transaction (`cb03520e65`), and held the loop 230-750 ms. The same stalls fail `test_compact_model_original_checked_read` (AC#4).

**Evidence.** A reviewer ran interleaved serial runs of the ownership file (15 nodes each), at load 9-36:
- dev: 3 of 5 runs failed (4 of 75 nodes);
- dev plus #4070's `context_spend.py` hunk: 0 of 10 runs (0 of 150 nodes), p = 0.012 on nodes.

**Change tried and dropped.** Moving the startup seed onto a worker (`run_owned_db_call_to_end`) made no measurable difference:
- with #4070's hunk, 0 of 10 runs on both arms;
- without it, 3 of 5 runs on both arms (7 against 4 failing nodes, p = 0.53).

An earlier un-interleaved soak suggested otherwise (0 of 40 against 2 of 40, p = 0.49); it does not hold. The worker seed also brought costs:
- each boot closes a fresh ChaChaNotes connection with `wal_checkpoint(TRUNCATE)`. TASK-34100.16.1 records that close as the trigger for SQLITE_BUSY_SNAPSHOT in another connection's DEFERRED transaction.
- the server-mode seed would have stayed on the loop.

So no product change is made here. The flake is #4070's to fix.

**Negative control (AC#3).** A temporary edit kept the action unfinished, and the check still failed at line 224 for the `choice` and `remove` outcomes.

**Open.** AC#2 and AC#4 need 4 concurrent loops of 10 runs on a dev that includes #4070, against the dev failure rate measured above. Close this task when they pass. If they don't, the startup seed is the next suspect.
<!-- SECTION:NOTES:END -->
