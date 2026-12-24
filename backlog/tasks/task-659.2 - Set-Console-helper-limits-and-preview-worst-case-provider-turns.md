---
id: TASK-659.2
title: Set Console helper limits and preview worst-case provider turns
status: Done
assignee:
  - '@codex'
created_date: '2026-12-14T04:31:11Z'
updated_date: '2026-12-14T04:52:29Z'
labels:
  - console
  - settings
  - agents
dependencies: []
references:
  - backlog/decisions/422-console-helper-limits.md
  - Docs/superpowers/plans/2026-12-13-console-helper-limits.md
  - backlog/decisions/134-fleet-admission-and-automatic-work-budgets.md
  - Docs/Architecture/agent-runtime.md
parent_task_id: TASK-659
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Let people limit the helpers a Console run can launch and how much of each result it receives. Show the impact on provider turns before they save a change.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Console Behavior exposes per-run helper launches and per-helper result characters. Defaults stay at 2 and 4000. Zero launches disables new helpers. Invalid values cannot be saved.
- [x] #2 The preview updates with edited turns and launches, shows turns × (1 + helpers) including zero helpers, and explains separate concurrency, retry, wrap-up and token limits. Reverting restores the saved preview.
- [x] #3 Saved limits reach the next Console RunBudget without restarting. Existing child, fleet and automatic-work restrictions remain in force. Tests cover validation, preview and persistence.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: backlog/decisions/422-console-helper-limits.md
Reason: Expose two existing runtime limits through saved Console settings.

1. Test and wire the two integer settings into Console run budgets while retaining child and fleet restrictions.
2. Extend Console Behavior with the two fields, validation and a preview that tracks the draft.
3. Verify save, revert, next-run behavior and keyboard layout. Update the guide and check the changed files.

See Docs/superpowers/plans/2026-12-13-console-helper-limits.md.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Implemented the two Console Behavior limits and a live estimate of ordinary provider turns in UI/Screens/settings_screen.py. The preview follows edits and reverts. config.py, default_config.toml and Chat/console_agent_bridge.py apply the saved values to the next run. Chat/console_fleet_wake.py preserves each helper’s result limit when grouping background completions. See backlog/decisions/422-console-helper-limits.md, the Console guide and the agent runtime reference.

Verified 125 distinct targeted tests across configuration, runtime, fleet, Settings and keyboard journeys, including both themes at 80×24 and 170×48. Isolated the fleet probes and limited their short shutdown timeout to teardown. No new Ruff, formatting or Bandit findings, dependencies or license changes. Settings preimport passed. The separate first-send warmup check exceeds its 94-module limit on both HEAD and this checkout at 95 modules, with identical counts for every entry. Left that baseline and its limit unchanged.
<!-- SECTION:NOTES:END -->
