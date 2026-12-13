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
The 1 s UI-stall budget of `Tests/Performance/test_console_native_pause_probe.py::test_native_console_pause_probe` failed once during TASK-46509 measurement runs on dev 7a796aa887 (macOS, host load 33-38): `('send_1', 'UI stall', 1.12)`. Send_1 took 6.3 s against 2.6 s in passing runs. Fourteen of the probe's stack samples (about 0.7 s) were the first Send's lazy import of `tldw_chatbook/Canvas/gateway.py` on the UI loop, reached from `ConsoleRuntime._materialize_canvas_native_authority` (`Chat/console_runtime.py`, the import of `CanvasGateway` inside the lazy gateway getter). The three runs that followed at load ~21 passed.

A user's first Send in a session pays that import on the UI loop, and under load it freezes the screen for over a second. It also makes the probe's stall budget flaky under CI load.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The first Send no longer imports the Canvas gateway module on the UI loop (it is imported off the loop or before the first Send, without raising the screen pre-import payload budget)
- [ ] #2 The native pause probe's send_1 UI stall stays under its 1 s budget at host load ~35 in 5 consecutive runs
- [ ] #3 A test fails when the gateway import returns to the UI loop on the first Send
<!-- AC:END -->
