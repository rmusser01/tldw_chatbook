---
id: TASK-46513
title: First Console Send imports the Canvas gateway on the UI loop and can stall it past 1 s
status: To Do
assignee: []
created_date: '2026-12-13 08:16'
labels:
  - performance
  - console
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The 1 s UI-stall budget of `Tests/Performance/test_console_native_pause_probe.py::test_native_console_pause_probe` failed once during TASK-46509 measurement runs on dev 7a796aa887 (macOS, host load 33-38): `('send_1', 'UI stall', 1.12)`. Send_1 took 6.3 s against 2.6 s in passing runs. Fourteen of the probe's stack samples (about 0.7 s) were the first Send's lazy imports on the UI loop. `ConsoleRuntime._materialize_canvas_native_authority` (`Chat/console_runtime.py`) imports `tldw_chatbook.Canvas.native_authority`, which imports `.compiler` and `.gateway` when it loads. The chain, as a review run caught it in send_1: `_publish_settlement > _forward_canvas_settlement > _materialize_canvas_native_authority > Canvas/native_authority.py:<module> > Canvas/gateway.py:<module>`. (The `CanvasGateway` import inside `ensure_canvas_gateway` is a different site.) The three runs that followed at load ~21 passed.

A user's first Send in a session pays that import on the UI loop, and under load it freezes the screen for over a second. It also makes the probe's stall budget flaky under CI load.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The first Send no longer imports the Canvas native-authority modules (`native_authority`, `compiler`, `gateway`) on the UI loop (they are imported off the loop or before the first Send, without raising the screen pre-import payload budget)
- [ ] #2 The native pause probe's send_1 UI stall stays under its 1 s budget at host load ~35 in 5 consecutive runs
- [ ] #3 A test fails when any of the native-authority imports returns to the UI loop on the first Send
<!-- AC:END -->
