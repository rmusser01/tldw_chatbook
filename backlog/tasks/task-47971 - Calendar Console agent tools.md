---
id: TASK-47971
title: 'Calendar: Console agent tools (calendar_*)'
status: To Do
assignee: []
created_date: '2026-12-20 11:55'
updated_date: '2026-12-20 11:55'
labels:
  - calendar
  - agents
  - tools
dependencies: []
priority: medium
references:
  - backlog/decisions/386-calendar-local-server-interop-and-screen.md
  - Docs/superpowers/specs/2026-12-08-calendar-feature-design.md
  - tldw_chatbook/Agents/tool_catalog.py
  - tldw_chatbook/Chat/console_agent_bridge.py
  - tldw_chatbook/Calendar_Interop/calendar_scope_service.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
PR #4193 deferred Console agent tool integration to keep Calendar v1 focused on core storage, API parity, and the F11 Calendar screen. Users working in the Console should be able to ask the assistant to inspect upcoming agendas/week schedules and (with standard permission approvals) create, update, annotate, tag, or set reminders on calendar items across the active local or server Calendar backend.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A Calendar `ToolProvider` registers bounded `calendar_*` read and write tools with `ToolCatalogRegistry` and composes cleanly into Console agent runs via `console_agent_bridge.py`.
- [ ] #2 Calendar tools are gated behind an explicit `[tools]` config key and route mutating operations through the MCP permission store and workspace/persona policy narrowing without bypassing existing approval floors.
- [ ] #3 Tool execution respects `CalendarScopeService` source authority (`local` vs `server`), preserves read-only protection on provider-owned and linked-projection items, and returns structured, markup-safe outputs without leaking secrets or raw credentials.
- [ ] #4 Automated tests verify tool discovery, config gating, permission-store denial/approval flows, read-only item refusal, and zero startup/pre-import budget regressions.
<!-- AC:END -->
