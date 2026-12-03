---
id: TASK-43755
title: "A send in flight when the one-time Full agent tools check writes config fails instead of getting the light set"
status: In Progress
assignee:
- '@claude'
created_date: '2026-12-03 16:48'
updated_date: '2026-12-03 19:17'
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
- [ ] #1 A Console send planned while the one-time check waits for its slot or runs waits for it, then plans with the tool set the check chose (owner decision 2026-12-03, "Hold until the check lands"); a send with no pending check does not wait
- [ ] #2 The wait is bounded; a check that outlasts it refuses the send by name with its draft kept, never "Response recovery failed" with no provider call
- [ ] #3 A test sends while the check's config write is held, then released, and pins one provider call with the set the check chose; tests pin the no-wait and the bound
- [ ] #4 The upgrade module's docstring describes the hold, and the User Guide says what a user sees
<!-- AC:END -->

## Implementation Plan

1. Test first, red at 5252218e0b on an assertion: a `held_check` case of the default-send capture test (a real app, a workspace binding as the check's signal, its config write held, a composer Send, then the write released); runtime-scope tests in the upgrade module's suite (waits while pending or running, no wait when no check is pending, the bound); a mounted Console test that the bound's refusal is shown by name with the draft kept.
2. `hold_send_until_checked(app)` in the upgrade module: waits while the app's boot gate has the check pending or in flight (a closed gate or none: no wait), bounded by `SEND_HOLD_SECONDS`, then raises `FullAgentToolsCheckPending` with a named copy. Called at the top of `ConsoleRuntime._first_send_source_scope_async`, which every Console send route enters before it captures the turn's configuration.
3. The visible send shows that copy instead of the generic "Draft or chat changed".
4. Docstrings (upgrade module, boot worker policy) and the User Guide describe the hold. A mutation per new clause.
