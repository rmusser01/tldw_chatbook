---
id: TASK-46116
title: 'Workflows readiness line briefly says Run unavailable on first paint'
status: To Do
assignee: []
created_date: '2026-12-10 20:00'
labels:
  - workflows
  - ux
dependencies: []
references:
  - tldw_chatbook/UI/Screens/workflows_screen.py
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On first entry Workflows paints a temporary tree before the authoring recompose, and its readiness line briefly reads "Run unavailable in this authoring release…" even when runs are available (seen while repairing test_destination_shells, TASK-46101). It exists on dev today; the burn-down does not fix it. Found during the B3 follow-up burn-down (Roleplay frame B3, TASK-33910.5; TASK-46101's review; ledger .worktrees/.b3-fu/ledger.md).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The readiness line never claims runs are unavailable while the authoring load is still settling; a mounted test that holds the recompose pins it, with a named mutation
<!-- AC:END -->
