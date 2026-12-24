---
id: TASK-659.4
title: Warn about Console tool deadlines shorter than the MCP execution window
status: Done
assignee:
  - '@codex'
created_date: '2026-12-14T05:50:04Z'
updated_date: '2026-12-14T06:00:49Z'
labels:
  - console
  - settings
  - agents
dependencies: []
references:
  - backlog/decisions/314-indefinite-human-approval-waits.md
  - backlog/decisions/405-workspace-console-run-budgets.md
parent_task_id: TASK-659
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Help users avoid retrying an MCP action while its first attempt may still be running. Show the risk using the configured execution time instead of the obsolete approval wait.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Console Behavior warns before saving a positive per-tool deadline shorter than the configured MCP execution timeout plus result wait allowance. The warning names the threshold and explains the risk of duplicate work on retry.
- [x] #2 General and named workspace previews follow edits, inheritance and Revert. Zero stays unlimited. The warning clears at or above the threshold, and human approval time is excluded.
- [x] #3 A warning leaves the chosen value editable and saveable. Tests verify the next run, the default and a custom MCP timeout.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: backlog/decisions/314-indefinite-human-approval-waits.md
Reason: Apply the existing execution clock and workspace inheritance rules from backlog/decisions/405-workspace-console-run-budgets.md. The warning does not change admission, execution or storage.

1. Pin the configured MCP deadline, its result wait allowance and the approval exclusion in failing tests.
2. Reuse the MCP timeout values for live Console Behavior guidance on general and workspace drafts.
3. Check narrow keyboard editing, Revert, save and next-run parity. Refresh the guide and run targeted checks.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Console Behavior now warns when a positive tool deadline is shorter than the configured MCP execution timeout plus five seconds for the result. Shorter deadlines remain saveable. Zero remains unlimited, and human approval pauses the timer. The warning follows General and workspace drafts, inheritance and Revert.

Settings and the MCP runtime share the timeout defaults in MCP/tool_results.py. Updated the client, control plane, agent provider, Console and config comments, user guide and runtime architecture. This applies backlog/decisions/314-indefinite-human-approval-waits.md and backlog/decisions/405-workspace-console-run-budgets.md.

Verified 89 runtime checks, five Settings tests including an 80×24 keyboard save and next-run resolution, and the screen preimport budget. Lint and suppression gates passed. No new Ruff, formatting or Bandit findings, dependency or license changes.
<!-- SECTION:NOTES:END -->
