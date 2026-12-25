---
id: TASK-49160
title: Toggling a rail while a send is prepared refuses it
status: Done
created_date: 2026-12-25 04:30
assignee:
- '@claude'
labels:
- bug
- console
- agents
priority: medium
dependencies:
- TASK-48853
references:
- tldw_chatbook/Chat/console_configuration_preparation.py
- tldw_chatbook/Chat/console_received_dispatch.py
- tldw_chatbook/app_skill_wiring.py
- backlog/decisions/285-native-phased-agent-workflows.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-48853 let running agents survive a rail toggle but left the checks made while a send or a workflow phase is still being prepared. Opening or closing a Console rail in that short time refuses the send, or fails the phase, although nothing the work reads has changed. The user has to send again, or rerun the workflow, for no visible reason.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A Send that is being prepared while a Console rail is opened or closed reaches the provider and is answered.
- [x] #2 A workflow phase that is being prepared while rail state is saved runs, both at planning and at execution.
- [x] #3 An `@file` reference and a reasoning prefill that are being prepared while rail state is saved are accepted.
- [x] #4 Any other setting, another config file, and an outside edit that a rail save brings in are still refused.
- [x] #5 Values used as cache keys still move on every config write.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce with tests that save rail state while the preparation is held; pair each with a tool gate that must still refuse.
2. Compare the source identity of TASK-48853 in the preparation checks; leave cache keys, polls and projections.
3. Fix what still refuses after that, and record the rule in ADR-285.
4. Run the related tests on this branch and compare each failure with the unchanged base.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Preparation compared `current_config_identity()`, whose generation every config write raises. A rail saved meanwhile looked like a changed source: a received Send was refused with `console_snapshot_owner_changed`, an ordinary Send never reached the provider, workflow planning failed with `RecoveryRequired`, and an execution phase paused before its first task. No workspace was held.

**The change.** The preparation checks compare `config_source_identity()` (TASK-48853) instead: received and ordinary Send, workflow phase configuration, run-start tools, `@file` references and reasoning prefill. The ruling is in ADR-285.

**One check needed more.** The skill-trust source also compared the identity of the cached settings mapping, which every save replaces. It now compares what the config mapping holds without view state. That comparison has to stay, because an outside edit that a plain read takes up raises no generation. While another thread saves, the mapping is briefly empty, and only then does an empty one count as unchanged. A file that cannot be read or a new encryption password also empties it, and that is refused.

**Left on the plain generation**
- Cache keys, polls and view projections.
- Hook permission reads, where a mismatch only causes a fresh read.
- Speculative voice entry and the short raw operations on the config directory. Neither was tested with a rail save.

**Tests.** `Tests/UI/test_console_view_state_during_preparation.py` drives the real rail action while a Send is prepared. `Tests/Chat/test_workflow_view_state_during_preparation.py` saves during planning and execution. References, prefill, the run-start tools, the mounted capture, the received checks and the settings comparison have cases in the existing files beside them. On the unchanged base every rail case fails.

**Compared with the base.** 150 related test files were run on an earlier version of this branch and every failing test was rerun on both trees. One test failed only here, because an emptied config cache passed the settings comparison whatever had emptied it; that is what the save condition above corrects. Every other failure is the same on both trees.

<!-- SECTION:IMPLEMENTATION_NOTES:END -->
