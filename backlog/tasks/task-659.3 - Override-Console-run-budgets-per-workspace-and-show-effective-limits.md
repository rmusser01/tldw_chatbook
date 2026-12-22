---
id: TASK-659.3
title: Override Console run budgets per workspace and show effective limits
status: Done
assignee:
  - '@codex'
created_date: '2026-12-14T04:57:14Z'
updated_date: '2026-12-14T05:51:05Z'
labels:
  - console
  - settings
  - workspaces
dependencies: []
references:
  - backlog/decisions/405-workspace-console-run-budgets.md
  - Docs/superpowers/plans/2026-12-13-workspace-console-run-budgets.md
  - backlog/decisions/325-workspace-assistant-defaults.md
  - backlog/decisions/422-console-helper-limits.md
parent_task_id: TASK-659
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Let users tune the run budget for a named workspace while keeping general defaults for all other chats. Make the effective limits and their source visible before the next run.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Console Behavior shows the effective value and source of each of the seven run limits for the selected workspace. General defaults remain editable.
- [x] #2 A named workspace can override individual limits and clear them to inherit current general values. Validation, Save and Revert preserve other settings and isolate workspaces.
- [x] #3 The next Console run uses the chat workspace’s saved limits without restarting. Unset, Default and unscoped values use general settings. Previews and tests cover inheritance, persistence, switching and existing runtime restrictions.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: backlog/decisions/405-workspace-console-run-budgets.md
Reason: Define ownership, precedence and admission for workspace budgets.

1. Test and implement sparse profile settings and resolve them from the chat workspace in previews, admission and dispatch. Retain live narrowing.
2. Add a scope selector, inherited values, validation and atomic Save and Revert to Console Behavior. Exercise a mounted Settings session.
3. Update user and architecture docs. Check targeted regressions, static analysis and change scope.

See Docs/superpowers/plans/2026-12-13-workspace-console-run-budgets.md.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Implemented Budget for in Settings → Console Behavior. The seven limits inherit independently, blank restores inheritance and zero retains its field semantics. The scope selector leaves chat membership unchanged. See backlog/decisions/405-workspace-console-run-budgets.md.

config.py and UI/Settings_Modules/workspace_budgets.py validate and save literal workspace IDs in one profile transaction. settings_screen.py and staged_save_ack.py separate General and workspace drafts, preserve subsequent edits, and publish refreshed values after Save. The Console bridge, capture adapters, agent preparation and tool preview use the chat workspace. Execution retains admission ceilings. Updated the Console guide and agent runtime reference.

Verified 144 distinct passing checks across runtime, Settings, keyboard workflows and preimport. The final focused budget rerun passed all 68 tests. Six adjacent configuration capture assertions failed identically with the pre-task code in a separate copy, covering MCP capture, change review, mounted authority and a removed capture symbol. Kept those unrelated behaviors unchanged. Ruff and suppression gates passed, with no new formatting or Bandit findings, dependency or license changes.
<!-- SECTION:NOTES:END -->
