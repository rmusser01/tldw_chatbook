---
id: TASK-45712
title: Add irreversible one-way door floor to Console permissions and hooks
status: To Do
assignee: []
created_date: '2026-12-14T04:30:00Z'
labels:
  - console
  - permissions
  - hooks
  - security
dependencies: []
references:
  - Docs/Architecture/console-run-hooks.md
  - Docs/Architecture/mcp-hub.md
  - backlog/decisions/325-workspace-assistant-defaults.md
  - backlog/decisions/345-console-run-hooks.md
  - https://www.youtube.com/watch?v=O_zcc6Xl12g
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Workspace permission profiles (ADR-325) and deny-only `PreToolUse` hooks (ADR-345) let users narrow tool execution, but broad session or workspace "Allow always" grants can still inadvertently cover high-impact, irreversible actions (such as destructive deletes, git force-push/hard-reset, database drops, or external sends/publishes).

Introduce an explicit, non-bypassable **one-way door** safety floor across Console permissions, workspace profiles, and hooks so irreversible operations always require explicit per-call human confirmation (or explicit deny), regardless of broader session or profile auto-allow grants. Requires an ADR amendment to ADR-325 / ADR-345.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 An ADR (or amendment to ADR-325 / ADR-345) defines the one-way door classification taxonomy, precedence rules, and non-bypassability guarantee before implementation begins.
- [ ] #2 Classified irreversible tool invocations (across local tools, git/shell wrappers, and MCP tools tagged or matched as destructive/irreversible) cannot be silently auto-approved by wildcard or session "Allow always" grants and always pause for explicit per-call confirmation (or deny if policy forbids).
- [ ] #3 Settings → Tools & MCP → Permissions and Console approval cards clearly label one-way door actions and explain why explicit confirmation is required.
- [ ] #4 Unit and integration tests verify that broad allow rules, workspace assistant defaults, and `PreToolUse` hooks cannot weaken or bypass the one-way door floor, while reversible actions preserve existing approval ergonomics.
<!-- AC:END -->
