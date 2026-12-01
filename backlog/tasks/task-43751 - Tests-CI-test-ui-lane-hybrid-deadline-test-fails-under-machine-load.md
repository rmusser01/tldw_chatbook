---
id: TASK-43751
title: "Tests/CI test_ui_lane_hybrid's deadline test fails under machine load: the stream is stopped before its first test runs"
status: To Do
assignee: []
created_date: '2026-11-30 22:50'
updated_date: '2026-11-30 22:50'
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
- [ ] #1 The test stops the stream only after the child has reported `test_fails` (for example, the deadline counts from that line, or `test_hangs` signals it has started), so machine load cannot reorder the stop and the first result
- [ ] #2 The test still proves that a stream stopped at its deadline keeps its JUnit file and its failed ids
- [ ] #3 A soak under load (within the process-safety limits) shows it no longer fails
<!-- AC:END -->
