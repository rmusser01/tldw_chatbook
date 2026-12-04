---
id: TASK-43755
title: "A send in flight when the one-time Full agent tools check writes config fails instead of getting the light set"
status: Done
assignee:
- '@claude'
created_date: '2026-12-03 16:48'
updated_date: '2026-12-04 06:30'
labels:
- follow-up
- console
- agents
priority: medium
references:
- tldw_chatbook/Agents/full_agent_tools_upgrade.py
- tldw_chatbook/Agents/native_source_storage.py
- Tests/Chat/test_console_default_send_capture.py
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in round 31 (TASK-43748) while tracing `test_default_config_second_chat_reaches_provider_while_first_reply_runs[writable]`, red in every run on dev 6b4da075a2.

The one-time Full agent tools check (TASK-34100.5.3.2) runs as the second staggered boot worker after the UI is ready. On a profile with a workspace binding (or another agent-feature signal) it writes `[tools] full_agent_tools_enabled` once (`insert_absent_cli_config_bool`), which bumps `config.current_config_identity()`. Its module docstring says "a Console send planned before the worker lands gets the light set, the safe default. The window is recorded, not closed."

Measured: a send in flight when that write lands does not get the light set; it fails.
- In the private child of the test above, the config-write stack was `run_full_agent_tools_upgrade < _write_full_agent_tools_on < insert_absent_cli_config_bool`.
- One run: the first send raised `OriginalSourceChanged: original agent storage source changed` from `native_source_storage._check_original_sources` (the config-identity clause), reached through `admit_ordinary_turn < tree.check_local_sources`.
- Other runs: the turn was accepted, its native commit ended caller-cancelled, and `submit_draft` returned `blocker=SETTLEMENT_FAILED`, `provider_started=False`, run state "Response recovery failed. Try again or discard." No provider call was made.

The writable case now sets `full_agent_tools_enabled = false` in its config, so the check records `EXPLICIT` and writes nothing (that case pins two chats' concurrency on the light set, not this window); it does not wait for the check. The `held_check` case pins the window. Owner decision 2026-12-03 (decision 16 of round 31): "Hold until the check lands (Recommended)": "The send waits (usually well under a second) for the one-time check to finish, then goes out with the tool set the check chose. No error, and nothing to retry."
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A Console send planned while the one-time check waits for its slot or runs waits for it, then plans with the tool set the check chose (owner decision 2026-12-03, "Hold until the check lands"); a send with no pending check does not wait
- [x] #2 The wait is bounded; a check that outlasts it refuses the send by name with its draft kept, never "Response recovery failed" with no provider call
- [x] #3 A test sends while the check's config write is held, then released, and pins one provider call with the set the check chose; tests pin the no-wait and the bound
- [x] #4 The upgrade module's docstring describes the hold, and the User Guide says what a user sees
<!-- AC:END -->

## Implementation Plan

1. Test first, red at 5252218e0b on an assertion: a `held_check` case of the default-send capture test (a real app, a workspace binding as the check's signal, its config write held, a composer Send, then the write released); runtime-scope tests in the upgrade module's suite (waits while pending or running, no wait when no check is pending, the bound); a mounted Console test that the bound's refusal is shown by name with the draft kept.
2. `hold_send_until_checked` in the upgrade module: waits while the check is pending or in flight on the app's boot gate (a closed gate or none: no wait), bounded by `SEND_HOLD_SECONDS`, then raises `FullAgentToolsCheckPending` with a named copy. Called at the top of `ConsoleRuntime._first_send_source_scope_async`, which every Console send route enters before it captures the turn's configuration.
3. The visible send shows that copy instead of the generic "Draft or chat changed".
4. Docstrings (upgrade module, boot worker policy) and the User Guide describe the hold. A mutation per new clause.

## Implementation Notes

**The hold.** `hold_send_until_checked(pending)` (Agents/full_agent_tools_upgrade.py) is awaited first in `ConsoleRuntime._first_send_source_scope_async`, which the visible send, prompt-queue dispatch, `submit_draft` and `queue_prompt` enter before they capture a turn's configuration. It polls (50 ms) a predicate the app hands the runtime at construction: `TldwCli._full_agent_tools_check_pending` asks the app's own boot gate, `StaggeredBootWorkerGate.holds(FULL_AGENT_TOOLS_UPGRADE_KEY)` (pending behind Actor Pack recovery, or running; a closed gate holds nothing). A runtime built without the predicate never holds. A first version read `getattr(app, "_boot_worker_gate")`; the app string-lookup census (Tests/Architecture) refused a private app attribute read by name, so the app passes the predicate instead.

**The bound.** `SEND_HOLD_SECONDS = 20` (the 5 s detection budget, the one write, and recovery ahead of it). Past it the send is refused before it captures anything: `FullAgentToolsCheckPending`, "Agent tools are still being set up. Your draft was kept; send again in a moment.", shown by the visible send (composer_run_controls passes that copy through instead of "Draft or chat changed"). A check that fails ends its worker, so the gate releases the send, which goes out on the light set.

**Tests, red at 5252218e0b on assertions.**
- `test_default_config_second_chat_reaches_provider_while_first_reply_runs[held_check]` (a real app in a private child; a folder binding is the check's signal; its config write is held; a composer Send; released after 1.5 s): no provider call and no notice while held, then one call with Full agent tools (opaque, Canvas, builtin MCP; the second chat BUSY). At 5252218e0b the send planned the light set and never reached the provider.
- Upgrade suite: `test_a_console_send_waits_for_the_check_then_goes_on[pending|in_flight]` (red: entered at once), `test_a_check_that_does_not_land_in_time_refuses_the_send_by_name` (red: DID NOT RAISE), `test_a_console_send_with_no_pending_check_is_not_delayed[no_gate|done|closed]` (a guard: there was no hold to delay; its mutation is below).
- `test_console_send_the_tools_check_outlasts_is_refused_by_name` (mounted Console): red at 5252218e0b on the notices assertion.
- Mutations, each red: the hold call removed (5 pins, `held_check` included); `holds` ignoring a running check; ignoring a pending one; the closed-gate clause; the bound's raise; an unconditional yield; the copy pass-through; the app not passing the predicate; the predicate not reading the gate.
- `test_persona_buddy_is_app_owned_and_shutdown_after_console_producers` pinned the text `= ConsoleRuntime(self)`; it now reads `= ConsoleRuntime(` (red 2 of 2 before, green at base).

**`[writable]`** keeps `full_agent_tools_enabled = false`: its bindings come after mount, so whether the check reads them (and, held, turns Full agent tools on) depends on timing; that case pins the light set.

**Measured.** Serial, the lane flags (`-p no:xdist --timeout=180 --tb=short`): the default-send file 4 passed in 107.0 s (load 24-28; `held_check` 16.3 s); the new hold tests 11.8 s together (the mounted refusal test 4.5 s, the scope tests under 1 s). Three mounted tests timed with and without the hold at the same load: 19.1/20.6 s with, 18.3 s without (the hold adds nothing when the check has landed).

Files: tldw_chatbook/Agents/full_agent_tools_upgrade.py, Chat/console_runtime.py, UI/Console_Modules/composer_run_controls.py, Utils/boot_worker_policy.py, app.py; Tests/Agents/test_full_agent_tools_upgrade.py, Tests/Chat/test_console_default_send_capture.py, Tests/UI/test_console_send_draft_snapshot.py, Tests/UI/test_console_runtime_ownership.py, Tests/Architecture/test_module_size_ratchet.py (app.py 5,739 -> 5,747, console_runtime.py 7,164 -> 7,169, composer_run_controls.py 1,568 -> 1,571 on dev, by this change's lines); Docs/User_Guide/console/agent-runs-and-tools.md.

**Review round 2 (r31 mcpsend fix 2).**
- *Change revert (item 6).* Kept the hold, with its own copy. `_UndoConfirmation.check_memory` refuses an Undo whose `config.get_runtime_config_generation()` changed between capture and admit, and the check's write refreshes the runtime config, so a revert is exposed to the same race. `_admit` now calls `ConsoleRuntime.hold_for_tools_check(copy=UNDO_CHECK_PENDING_COPY)` and raises `RevertRefusedError("Agent tools are still being set up. Your changes were kept; undo again in a moment.")`. Pinned by `test_a_change_revert_waiting_on_the_check_says_the_changes_were_kept` (red at 87660aa0f8: the send copy, as a `FullAgentToolsCheckPending`).
- *Other routes (item 7).* `ConsoleRuntime.hold_for_tools_check()` is the hold; `queue_prompt` (returns `INVALID` with the copy as detail, entries kept), `submit_draft` (wake, mobile; `ConsoleSubmitResult(False, False, copy)`) and the queue UI's `dispatch` (notify + `REFUSED`) call it before entering the scope, so the raw exception no longer escapes. Tests `test_a_queued_prompt_...`, `test_a_submit_from_a_wake_or_mobile_route_...`, `test_a_queue_dispatch_...`, all red at 87660aa0f8 with the raw `FullAgentToolsCheckPending`.
- *Held check test (item 5).* `held_check` waits for the product's hold to be entered (`parked` event set by a wrapper of `hold_send_until_checked`) instead of `sleep(1.5)` before asserting no provider call.
- *Accepted limit (item 8).* A send before the boot gate exists (`_full_agent_tools_check_pending` is False while `_boot_worker_gate is None`, app.py) is not held. The gate is created in `_start_staggered_boot_workers`, the last step of `_post_mount_setup` after `_ui_ready`, and the check itself cannot start earlier, so before that point there is no check to wait for; the window is first paint to `_ui_ready`. I could not show the composer is unusable in that window (the dictation and stop-hold code wait for `_ui_ready`; the send path does not), so this is an accepted limit by construction, not by proof. The docstring and User Guide already say it.
