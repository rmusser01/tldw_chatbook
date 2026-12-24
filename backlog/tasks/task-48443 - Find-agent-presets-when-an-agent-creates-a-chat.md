---
id: TASK-48443
title: Find agent presets when an agent creates a chat
status: Done
created_date: 2026-12-24 00:28
assignee:
- '@claude'
labels:
- bug
- console
- agents
priority: medium
references:
- tldw_chatbook/Chat/console_chat_controller.py
- tldw_chatbook/Chat/console_interrupt_rounds.py
modified_files:
- tldw_chatbook/Chat/console_chat_controller.py
- tldw_chatbook/Chat/console_interrupt_rounds.py
- Tests/Chat/test_console_chat_create_integration.py
- Tests/Chat/test_console_chat_create_confirm.py
- Tests/Chat/test_console_chat_create_connection_ownership.py
- backlog/docs/lessons-testing-evidence.md
updated_date: 2026-12-24 04:09
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
When a Console agent used fork_chat or new_chat with an agent preset, every preset was refused as unknown_preset ("no enabled agent preset named ..."), even one that was saved, enabled and routed in Settings > Agents, and no chat was created. For fork_chat the user had already approved the card by then. Two lookups read agent_runs_db from the Console agent bridge, which has never had that attribute; its public name is runs_db. The tests passed because their stand-in bridges carried the wrong name. ADR required: no. Reason: this restores the documented behaviour of TASK-32874 and changes no contract, storage or dependency.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 fork_chat with an enabled, routed preset creates a chat that uses the provider, model and generation parameters of the preset
- [x] #2 new_chat with an enabled, routed preset creates a chat that uses the provider, model and generation parameters of the preset
- [x] #3 An unknown preset and a preset without a provider or model are still refused with unknown_preset and preset_unrouted, and nothing is created
- [x] #4 The approval card still names the requesting agent run and its kind
- [x] #5 The preset tests run against a real bridge and a real run store, and no stand-in bridge carries the old name
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Point the preset tests at a real ConsoleAgentBridge and AgentRunsDB and watch them fail
2. Replace the two preset lookups with one that reads the existing runs_db property and closes its worker-thread connection
3. Remove the dead agent_runs_db fallback from the approval card lookup and rename it in its stand-ins
4. Run the chat-creation tests, Tests/Architecture, preflight, ruff and mypy
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Agent presets are found again when an agent calls fork_chat or new_chat.

- Both preset lookups now go through one method, ConsoleChatController._enabled_agent_preset_row, which reads the existing ConsoleAgentBridge.runs_db property. It runs inside operation_owned_connection, because the lookup happens on a worker thread and would otherwise leave a SQLite handle open there.
- The approval card lookup in console_interrupt_rounds.py already worked, because it tried runs_db first. Its dead agent_runs_db fallback is removed.
- fork_chat now keeps the generation parameters of the preset when a saved Console default or model profile sets the same field. Forks passed them only through a lower-priority layer; new_chat already reapplied them. Local code review found this, and AC 1 was widened to cover it.
- With no agent bridge attached, the lookup now raises instead of looking like an unknown preset.
- The preset tests now use a real ConsoleAgentBridge and AgentRunsDB. Four of them failed before the lookup fix, and the fork parameter test failed before its fix. Refusals are checked on both tools for an unknown, a disabled and an unrouted preset, including that no chat is created. The remaining stand-in bridges in the confirm tests use the real name, runs_db.
- The User Guide already described the restored behaviour, so it is unchanged.

Verification (2026-12-23), before the rebase and the review fixes, on dev 9c38840516: chat-creation integration tests 119 passed; confirm and connection-ownership tests 36 passed; preflight, ruff, mypy and the size limits passed. In Tests/Architecture, 1344 passed and 2 timed out on a heavily loaded machine; both passed when re-run, on this branch and on dev. In test_console_chat_start.py, 167 passed and 4 failed with OriginalSourceChanged (both cases of test_native_start_child_and_wake_share_original_allowance and of test_native_configured_v2_initialization_and_stop_proposal); the same 4 fail on dev without this change. The full test suite was not run.

After the rebase onto dev 9d1b9c7283 and the review fixes: integration tests 125 passed; confirm, connection-ownership and size-limit tests 337 passed; preflight, ruff and mypy passed. Tests/Architecture (other than the size limits) and test_console_chat_start.py were not repeated.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
