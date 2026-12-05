---
id: TASK-43611
title: HookEngine._drain waits on native-command custody with no deadline, so Console disposal after the red stop-button test never returns
status: To Do
assignee: []
created_date: '2026-12-04 05:03'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - tests
dependencies: []
priority: medium
references:
  - tldw_chatbook/Agents/hooks_v2/engine.py
  - tldw_chatbook/Chat/console_runtime.py
  - Tests/Chat/test_hooks_v2_teardown.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-41029 traced the 2026-11-30 13 h `-n 4` hang to `Tests/Chat/test_hooks_v2_teardown.py::test_mounted_stop_button_cancels_pending_stop_proposal[*]`, which is red on dev:
- `:347`: the hook was never entered;
- `:379`: Stop was still displayed after the tab switch;
- otherwise the test hit its timeout during disposal.

After it fails, its `finally` (`disposed_mounted_hook_rig` → `_shutdown_app_owned_lifecycles` → `ConsoleRuntime.dispose` → `_dispose_owned`) never returns.

What holds it, from task dumps on dev a0005ed972 (TASK-41029, runs `D-dev-r1` and `q03-r1`):
- `ConsoleRuntime._drain_ordinary_turns` (`Chat/console_runtime.py:6048-6076`) waits for an ordinary turn's `retired` future. It catches `CancelledError`, so cancellation cannot end it.
- The `console-v2-hook-cleanup` task waits in `HookEngine.close` → `_drain` → `self._native_commands.join_closed()` (`Agents/hooks_v2/engine.py:1323`). That is the only wait in `_drain` that `cleanup_end` does not bound. Its executor thread slices through `legacy_hook_ownership.wait_closed` every 0.25 s and never sees the custody close.
- pytest-asyncio's runner close (`_cancel_all_tasks`) then waits on those tasks, because they survive cancellation.

Since TASK-41029 the node ends at 2.5 timeouts with a named backstop crash instead of hanging. The disposal hang itself remains, and the app would hit the same wait at Quit after this flow. ADR-285/148 keeps unproven custody on purpose, so the fix is a deadline or a retained-custody exit, not dropping the custody.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The task notes name the native-command custody (event or admission) that stays open after the stop-button flow, with the evidence
- [ ] #2 Console disposal after that flow returns within a stated bound and keeps any unproven custody held for process exit (ADR-285/148), instead of waiting forever
- [ ] #3 Every param of test_mounted_stop_button_cancels_pending_stop_proposal passes on dev at `-n 4`, or each red param gets a named cause and is fixed or retargeted
<!-- AC:END -->
