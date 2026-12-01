---
id: TASK-43340
title: A wake turn whose provider call fails can end stopped with no failure row
status: To Do
assignee: []
created_date: '2026-11-29 23:50'
labels:
  - console
  - errors-recovery
  - automatic-work
dependencies: []
references:
  - >-
    backlog/tasks/task-33621.26 -
    Console-automatic-work-runs-still-blame-the-model-when-a-provider-rejects-a-tool-definition.md
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found while testing TASK-33621.26 (2026-11-29). When a background sub-agent's wake turn makes a provider call that fails (a 400 refusing a tool definition, in that task's tests), the failed call's usage is unknown, so the automatic-work chain becomes `review_required` with pause reason `usage_unknown`. The wake's deadline watcher (`ConsoleFleetWakeCoordinator._watch_deadline`) polls the chain every 0.25 s. When its poll lands after that pause but before the turn has settled, it stops the session and cancels the delivery. The turn then ends "stopped" ("Response stopped.") and the transcript gets no failure row, so the user never sees what failed or, for a refused tool definition, which tool to turn off.

Measured on the real controller, fleet-wake coordinator, bridge, gateway and `chat_api_call`, with only the provider's HTTP answer local: under load (load average 7-15 on the dev machine), 3 of about 100 wake turns in that task's test runs lost the race. One of two early probes on unchanged origin/dev d7bab8ee25 code ended the same way, so the race predates TASK-33621.26. `Tests/Chat/test_background_tool_definition_rejection.py` holds the watcher until the failure row is down so its copy assertions stay deterministic; that hold is the workaround this task should make unnecessary.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A wake turn whose provider call fails ends failed with its failure row, whatever the order in which the chain's review pause and the turn's settlement happen
- [ ] #2 A wake turn stopped by a real deadline, budget or kill-switch refusal still ends stopped
- [ ] #3 A test forces the watcher's poll between the failed call's settlement and the turn's finalisation, and is red before the fix
- [ ] #4 The watcher hold in Tests/Chat/test_background_tool_definition_rejection.py is removed
<!-- AC:END -->
