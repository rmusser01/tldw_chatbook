---
id: TASK-43751
title: "Tests/CI test_ui_lane_hybrid's deadline test fails under machine load: the stream is stopped before its first test runs"
status: Done
assignee:
- '@claude'
created_date: '2026-11-30 22:50'
updated_date: '2026-12-03 19:03'
labels:
- follow-up
- ci
- tests
- flaky
priority: low
references:
- Tests/CI/test_ui_lane_hybrid.py
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/CI/test_ui_lane_hybrid.py::test_a_stream_stopped_at_its_deadline_keeps_its_junit_and_failed_ids` starts a child pytest (two tests: `test_fails`, then `test_hangs`, which sleeps 120 s) and stops it 10 s in (`deadline=time.monotonic() + 10 + 2 * 2 + 2`). It then expects the child's output and JUnit file to name `test_fails` as failed.

Under machine load the child has not finished collecting and running `test_fails` within those 10 s. The stream is stopped first, and the assertion `runner.failed_tests(outputs[0]) == {"Tests/UI/test_stop.py": ["test_fails"]}` sees `{}`. The captured output ends right after `collected 2 items`.

Seen in three local merge-simulation gates in round 30 (2026-11-30), each in the fast PR contract step, at load averages of about 20-30:
- the ci stream's gate;
- the console stream's gate;
- the trace stream's gate (fu-r30-gtop-trace, dev afc574736d).

The same test passed 3 of 3 alone on the gate tree and on dev, and passed in the same gate's `Tests/CI -n 2` step. No round-30 branch touches the file.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The test stops the stream only after the child has reported `test_fails` (for example, the deadline counts from that line, or `test_hangs` signals it has started), so machine load cannot reorder the stop and the first result
- [x] #2 The test still proves that a stream stopped at its deadline keeps its JUnit file and its failed ids
- [x] #3 A soak under load (within the process-safety limits) shows it no longer fails
<!-- AC:END -->

## Implementation Plan

1. Reproduce the gate's failure with a forced delay in the child's collection.
2. Let `test_hangs` signal its start, and end run_tagged's deadline wait on that signal (the real deadline stays as a bound); keep the stop, junit and summary assertions real.
3. Show a mutation of the SIGINT-first stop still fails it, and soak under load.

## Implementation Notes

Round 31 (ci stream).

- **Race (evidence).** The deadline was absolute from before the child started (`time.monotonic() + 10 + 2*2 + 2`), so the 10 s had to cover the child's interpreter start, pytest import, collection and `test_fails`. Forced-delay reproduction on the unchanged test: a `time.sleep(12)` inside the child's `test_fails` gives exactly the gate's failure, `assert {} == {'Tests/UI/test_stop.py': ['test_fails']}` with the output ending at `collected 2 items` (corrected in review round 1: the sleep at the module's top, recorded here first, stops at `collected 0 items` instead).
- **Fix (test synchronisation, in the test).** `test_hangs` touches a marker as it starts. A `subprocess.Popen` subclass (monkeypatched for this test only) makes run_tagged's first timed wait, its deadline wait, end once that marker exists, so `test_fails` has a result before the stop; the real deadline (120 s + stop budget) is only a bound. The stop (`stop_groups`, SIGINT first), the junit file and the summary parse are the runner's own, unchanged. New assertion: the marker exists (the stop came after `test_hangs` started).
- **AC#2 kept.** Mutation: `stop_groups` without SIGINT (SIGTERM first) fails the test (`failed_tests` sees no FAILED line). With the 12 s sleep inside `test_fails` the fixed test passes (12.5 s call).
- **AC#3 soak** (`-n 4`, scratch soak plugin, process count 1,113-1,126): fixed test 100 of 100 in 20.8 s at load 19.5-23.5. The original under the same soak passed 100 of 100 in 262 s at load 24-36: this machine's soak load does not reach the gate's contention, so the forced delay is the deterministic evidence.
- Time: the node now takes about 1.3 s, not about 11 s (it no longer waits out a fixed 10 s).

File: `Tests/CI/test_ui_lane_hybrid.py`.

**Review round 1 (2026-12-03).** The `hanging.exists()` and `codes` assertions now print the child's output when they fail. The forced-delay record above is corrected: base (the pre-fix test) with `time.sleep(12)` inside `test_fails`: red, output ending at `collected 2 items`, as in the gate; head: green, 12.5 s.
