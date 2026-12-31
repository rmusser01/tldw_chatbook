---
id: TASK-71838
title: Repair inherited tool permission markers during workspace setup
status: In Progress
assignee:
  - '@codex'
created_date: '2026-12-31T21:09:00Z'
updated_date: '2026-12-31T21:42:44Z'
labels:
  - mcp
  - workspaces
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A changed MCP tool inherited from the default profile can leave a marker without a tool state. Strict validation then rejects the entire store and new workspaces lose their assistant defaults.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Console and control plane downgrades mark the owning grant once and leave inheriting profiles valid.
- [x] #2 Existing affected profiles repair automatically without granting permission, losing exact-input rules or rewriting unrelated invalid stores.
- [x] #3 Workspace creation persists assistant defaults after both a real definition change and a restart with a damaged profile.
- [x] #4 Binding failures retain bounded categories in diagnostics without disclosing user data.
- [x] #5 Targeted regression tests cover these paths and the permission architecture documents the repair.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Cover the reported inherited downgrade, existing on-disk damage and workspace binding with real stores.
2. Route the write to the resolved grant owner and reject stale or incomplete writes.
3. Repair only the known legacy shape under the existing permission fence before Tool Pack binding. Validate the full candidate before one atomic save.
4. Preserve safe error categories and verify persistence, diagnostics and Console behavior.

ADR required: yes
ADR path: backlog/decisions/437-inherited-tool-permission-markers.md
Reason: Automatic correction of persisted permission policy needs an explicit safety boundary.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Implemented ADR-437 (backlog/decisions/437-inherited-tool-permission-markers.md). The MCP resolver identifies the owning profile for the Console and control plane. The writer refuses missing and rule-only entries and rechecks live grants. Tool Pack composition repairs the original stateless markers under the permission lock, keeps argument rules and restrictive defaults, and validates before publishing. The binding warning adds only a fixed error code and an allowlisted snapshot category. Reviewed the single new warning in Tool_Packs/binding.py and updated the diagnostic inventory and Docs/Architecture/mcp-hub.md.

All 23 new cases passed across the permission store, control plane, Console snapshot and workspace provisioning tests. An unmodified 4a8adc0b0b Console created a broken profile from a real inherited definition change. The patched app reopened the same disposable home, repaired the profile and saved defaults twice, including after another change. A real Windows sharing violation left the file byte-identical. No preexisting workspace choices were replaced.

The full diagnostic inventory matched after formatting. Ruff found no new lint issues and every changed range passed formatting. Four existing findings in console_snapshot.py also occur on the unmodified revision. On Windows the broader targeted checks include six unreadable-file cases where chmod does not prevent reads and eight Tool Pack export or receipt cases. Each of these fourteen failures also reproduced on the unmodified revision. No permission validation or platform restrictions were relaxed to make these tests pass.
<!-- SECTION:NOTES:END -->
