---
id: TASK-45330
title: A Library first send loads the tools-check module cold on the UI thread
status: Done
assignee:
  - '@claude'
created_date: '2026-12-06 20:50'
updated_date: '2026-12-06 21:25'
labels:
  - follow-up
  - performance
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/UI/test_console_first_send_preimport.py::test_an_automatic_library_send_loads_only_the_two_library_modules_lazily` has been red on dev since #4013 (TASK-43755's tools-check hold). Every send path imported `Agents.full_agent_tools_upgrade` cold on the UI loop even when the one-time check had long settled.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The red node passes and the module stays cold when no check is pending
- [x] #2 Behaviour with a pending check is unchanged (the hold, its refusal copy and queue behaviour)
- [x] #3 ADR-097's warm-up module ratchet is untouched
- [x] #4 With the guard removed at the submit_draft site the red node fails again
<!-- AC:END -->

## Implementation Plan

1. Show the node red at e257a84819.
2. Guard each send-path hold on the existing `ConsoleRuntime.tools_check_is_pending()`, and return early in the two runtime holds.
3. Run every file that pins the warm list, the hold and the size ratchets.

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Cause: `hold_for_tools_check` and its callers (`console_chat_controller` queue admission and `submit_draft`, `prompt_queue` edit and dispatch) imported `Agents.full_agent_tools_upgrade` before asking whether anything was pending. The hold already returns at once when nothing is pending, so the import was pure cost.

First attempt (rejected): warm the module in `FIRST_SEND_MODULES`. It fixes the node but makes the census 204 against ADR-097's `MAX_FIRST_SEND_WARMUP_ADDED_MODULES` 203, and that ratchet does not rise without an owner exception. Reverted.

Fix (the approach came from the parallel attempt TASK-45310, unpushed and withdrawn; re-derived and run here): `if runtime is not None and runtime.tools_check_is_pending():` at the four sites, plus `if not self.tools_check_is_pending(): return` at the top of `hold_for_tools_check` and `hold_automatic_work_for_tools_check`. The two prompt-queue fakes in `Tests/UI/test_console_prompt_queue.py` gain `tools_check_is_pending=lambda: True`; `console_runtime.py` size row 7207 -> 7211. `composer_run_controls.py` and `chat_screen.py` import the module only in an except path; `change_revert_ownership.py` is not a send path; left alone. The boot worker imports the module after UI-ready, but a send can arrive before it, which is what the hold is for.

Evidence: red alone at base; green at head; with the guard removed at `submit_draft` only, the node fails again. The main first-send test does not reach `_first_send_source_scope_async`'s hold, hence it never caught this.

Files: console_chat_controller.py, console_runtime.py, prompt_queue.py, Tests/UI/test_console_prompt_queue.py, Tests/Architecture/test_module_size_ratchet.py.
Pins (fix round 1): four tests at the end of `Tests/UI/test_console_prompt_queue.py` install a poison stand-in for the module in `sys.modules` and on the `Agents` package, then drive `dispatch`, `queue_prompt` and `hold_automatic_work_for_tools_check` with a runtime whose `tools_check_is_pending()` is False; a fourth shows a pending runtime still reaches the hold on all three. Mutation table, each guard removed alone: `console_chat_controller` `submit_draft` guard (red node, `test_console_first_send_preimport`), queue-admission guard (`test_queue_prompt_does_not_load...`), `prompt_queue.dispatch` guard (`test_dispatch_does_not_load...`), `hold_automatic_work_for_tools_check` early return (`test_automatic_work_hold_does_not_load...`), `prompt_queue.edit_waiting` guard (red node path via its pinned fakes) and `hold_for_tools_check` early return (red node): all six caught.
<!-- SECTION:NOTES:END -->
