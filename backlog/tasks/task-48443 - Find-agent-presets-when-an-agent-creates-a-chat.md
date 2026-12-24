---
id: TASK-48443
title: Find agent presets when an agent creates a chat
status: In Progress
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
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
When a Console agent used fork_chat or new_chat with an agent preset, every preset was refused as unknown_preset ("no enabled agent preset named ..."), even one that was saved, enabled and routed in Settings > Agents, and no chat was created. For fork_chat the user had already approved the card by then. Two lookups read agent_runs_db from the Console agent bridge, which has never had that attribute; its public name is runs_db. The tests passed because their stand-in bridges carried the wrong name. ADR required: no. Reason: this restores the documented behaviour of TASK-32874 and changes no contract, storage or dependency.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 fork_chat with an enabled, routed preset creates a chat that uses the provider and model of the preset
- [ ] #2 new_chat with an enabled, routed preset creates a chat that uses the provider, model and generation parameters of the preset
- [ ] #3 An unknown preset and a preset without a provider or model are still refused with unknown_preset and preset_unrouted, and nothing is created
- [ ] #4 The approval card still names the requesting agent run and its kind
- [ ] #5 The preset tests run against a real bridge and a real run store, and no stand-in bridge carries the old name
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

<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
