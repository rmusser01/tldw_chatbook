---
id: TASK-659.5
title: Coordinate Console model turns and step limits
status: Done
assignee:
  - '@codex'
created_date: '2026-12-14T06:12:04Z'
updated_date: '2026-12-14T06:31:20Z'
labels:
  - console
  - settings
  - agents
dependencies: []
references:
  - backlog/decisions/406-console-turn-and-step-limits.md
  - backlog/decisions/405-workspace-console-run-budgets.md
parent_task_id: TASK-659
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Keep the model-turn limit reachable for single-tool rounds without silently increasing a user’s step budget.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Settings shows the minimum steps and attainable turns and blocks saving incompatible changes. The draft and saved settings survive rejection. The maximum step limit remains 199999.
- [x] #2 Check General and affected named workspaces after inheritance, including hidden drafts and cleared overrides. Identify the scope that needs correction and allow valid simultaneous edits.
- [x] #3 Existing incompatible configuration limits effective turns to the step capacity after workspace resolution without rewriting the file. The preview and next run agree. Unrelated edits remain saveable.
- [x] #4 Tests cover exact and adjacent limits, inheritance, save recovery and next-run resolution. Document the single-tool assumption and other limits.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: backlog/decisions/406-console-turn-and-step-limits.md
Reason: Replace the warning-only policy in TASK-18600 with a coordinated save rule and a conservative runtime fallback after ADR-405 inheritance.

1. Reproduce incompatible turn and step budgets at runtime and in an 80×24 Settings save journey.
2. Share the single-tool step calculation. Apply it to the final resolved Console budget without changing the engine defaults.
3. Validate changed General and workspace pairs including inheritance and cleared overrides. Keep rejected drafts editable and show the attainable provider-turn estimate.
4. Document examples and verify targeted runtime, UI, performance, security and lint checks.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Settings now keeps incompatible turn and step edits in the draft and names the scope to correct. General and workspace limits are checked together after inheritance. The turn hint and helper estimate use the attainable count. Older profiles keep their stored values and step ceiling.

config.py shares the single-tool calculation with Chat/console_agent_bridge.py, UI/Screens/settings_screen.py and UI/Settings_Modules/workspace_budgets.py. Workspace resolution precedes the runtime cap so larger workspace step limits can support the full requested turn count. See backlog/decisions/406-console-turn-and-step-limits.md and Docs/superpowers/plans/2026-12-13-console-turn-and-step-limits.md. Updated the Console guide, runtime architecture and UI testing lessons.

Verified 96 distinct targeted checks. The loop finished three tool rounds and a final reply in ten steps. After separating Escape from Save and reducing repeated navigation in the test, all four keyboard cases passed across both themes at 80×24 and 170×48. The preimport check passed with one module of headroom. Lint and suppression gates passed with no new Ruff, formatting or Bandit findings. No new dependencies or license changes.
<!-- SECTION:NOTES:END -->
