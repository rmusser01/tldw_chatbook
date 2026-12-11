---
id: TASK-45841
title: Propose a read-only workspace folder pin in Console
status: To Do
assignee: []
created_date: '2026-12-10'
labels:
  - console
  - workspaces
  - approvals
dependencies:
  - TASK-45840
---

## Description

Let the assistant propose an exact read-only folder pin for the current workspace and leave lasting access to the user's separate decision.

## Acceptance Criteria

- [ ] The user can review the exact folder, workspace, read-only mode and applicable Change Review disclosure before pinning.
- [ ] The registry records only an approved binding and settles conflicting or duplicate Settings and Console actions atomically.
- [ ] Later turns see the saved folder under normal workspace and tool policy.

## References

- [ADR-382](../decisions/382-console-approved-external-folder-access.md)
- [Implementation plan](../../Docs/superpowers/plans/2026-12-10-console-external-folder-access.md)
