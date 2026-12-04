---
id: TASK-43753
title: "Tests/UI test_terminal_capture_gets_escape_before_active_voice times out under machine load"
status: Done
assignee:
- '@claude'
created_date: '2026-12-03 08:16'
updated_date: '2026-12-03 19:36'
labels:
- follow-up
- tests
- flaky
- ui
priority: low
references:
- Tests/UI/test_console_terminal_return_input.py
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Seen in PR #3859's local gate (dev b6af34c6f1) at a load average of about 28: `Tests/UI/test_console_terminal_return_input.py::test_terminal_capture_gets_escape_before_active_voice` failed with "Timed out waiting for #console-terminal-viewport". It passed 3 of 3 alone on the same tree. Recorded in review round 1 of TASK-33621.209 (2026-12-01).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The test waits for the terminal viewport by a condition, not a fixed time, or its cause under load is named with evidence
- [x] #2 It passes in a gate at a load average of about 30
<!-- AC:END -->

## Implementation Plan

1. Read the gate log's timeout text and probe how long the viewport takes to mount; name the cause.
2. Reproduce with a forced delay of the center swap.
3. Wait for the swapped center by event-loop rounds, re-checked after the last round, in this file; soak under load.

## Implementation Notes

Round 31 (ci stream). **Cause named, and the wait no longer has a wall-clock budget.**

- **Evidence.** The round-30 gate log (`fu-r30-gtop-tracew`, admission-sensitive step, serial, load ~28): the timeout's visible text already shows the Terminal workspace with its projection ("HOST TERMINAL - FULL USER ACCESS ... Persistent shell · running · ... · 80×24"). So the center swap (`action_open_console_terminal` -> `call_later(_swap_console_center)`, which removes the transcript column and mounts the workspace) finished during the helper's last `pause(0.01)`. The shared `_wait_for_selector` (Tests/UI/test_destination_shells.py) then left its loop on the 2 s wall-clock deadline without checking again. Probe at load ~25: the viewport normally lands after one pause, 0.12-0.21 s wall and about 0.1 s CPU.
- Forced reproduction: delaying the swap by a 2.5 s timer (temporary product edit, reverted) fails the unchanged test with the gate's error, "Timed out waiting for #console-terminal-viewport".
- **Fix (test).** A local `_wait_for_selector(screen, pilot, selector)` in `Tests/UI/test_console_terminal_return_input.py` replaces the imported one for this file's four swap waits (three viewport waits after Open, one transcript wait after Return). It is bounded by 400 event-loop rounds, not wall time, and checks once more after the last round. The shared helper (4,339 uses in 386 files) is unchanged. With the forced 2.5 s delay the test passes (17.3 s).
- **AC#2 soak** (`-n 4`, process count 1,147-1,163): the node 60 of 60 in 115 s at load 28.9-39.9; the whole file 18 passed at load ~31.

File: `Tests/UI/test_console_terminal_return_input.py`.

**Review round 1 (2026-12-03).**
- The local wait's failure message carries the shared helper's "Visible text" diagnostic again (`_visible_text` from `Tests/UI/test_destination_shells.py`).
- **The shared helper is fixed too.** `_wait_for_selector` in `Tests/UI/test_destination_shells.py` (imported across Tests/UI) now queries once more after its loop before raising, so a selector its last pause landed no longer reads as a timeout.
- New test `Tests/UI/test_console_fixture_ownership.py::test_shared_selector_wait_checks_again_after_its_last_pause`: a stub screen whose node lands during a pause that outlasts the deadline.
  - Red on the old helper: "Timed out waiting for #late".
  - Green on the new one.
  - It sits in that census-whole file because `test_destination_shells.py` is on no PR lane.
- Soak (`-n 4`, process count 1,143-1,165): the node 60/60 in 93 s at load 26-41.
- The file and the fixture-ownership file together, `-n 2`: all passed.

