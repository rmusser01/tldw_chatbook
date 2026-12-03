---
id: TASK-43755
title: "A send in flight when the one-time Full agent tools check writes config fails instead of getting the light set"
status: To Do
assignee: []
created_date: '2026-12-03 16:48'
updated_date: '2026-12-03 16:48'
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

The test now waits for the boot check to finish before its first send (it pins two chats' concurrency, not this window). Whether a send in the window should get the light set (as documented), be refused with a clear notice, or be held until the check lands is a product decision.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A send in flight when the one-time check writes config ends the way the owner chooses (light set, a clear refusal, or held), never as "Response recovery failed" with no provider call
- [ ] #2 A test sends while the check's config write is held and pins that outcome
- [ ] #3 The upgrade module's docstring describes what the window actually does
<!-- AC:END -->
