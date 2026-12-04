---
id: TASK-44247
title: Keep local and server Kanban record IDs distinct
status: Done
created_date: 2026-12-02 17:16
priority: low
references:
- tldw_chatbook/Kanban_Interop/kanban_scope_service.py
- tldw_chatbook/Kanban_Interop/server_kanban_service.py
- tldw_chatbook/Kanban_Interop/local_kanban_service.py
assignee:
- '@codex'
updated_date: 2026-12-02 19:24
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding INT-03 on 23b402e74f47f5f5377f5829dd376da8396a945c.

Read local board 1 and server board 1 through the scoped Kanban facade. Both records receive the same public identity. An API consumer using record_id as a key cannot distinguish the two sources. The current Kanban screen uses its separate board implementation.

Reached through Public app.kanban_scope_service → KanbanScopeService.create_board/list_boards → LocalKanbanService or ServerKanbanService. Affected code is KanbanScopeService.invoke/_rewrite_backend (kanban_scope_service.py:127,152), ServerKanbanService._with_record_id (server_kanban_service.py:846).

Evidence (measured). interop-wiring.py created an actual SQLite local board through the production scope and compared the result with the real server service over a controlled client. Create and list both returned backend=local and record_id=server:kanban_board:1. The server list returned backend=server and that identical record_id. Source scanning confirmed the lazy app facade, with no current first-party screen caller.

Smallest improvement. Supply the selected backend to record normalization so generated IDs and backend fields agree, including nested board/list/card results. Preserve legitimate caller-supplied record IDs when appropriate.

Related work. Searched for kanban record_id, local:kanban, server:kanban and source identity collisions. TASK-21239 documented zero first-party consumers and made creation lazy. TASK-18934 introduced the separate board UI. Neither covers the public record collision.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Identically numbered local and remote boards have different source-qualified IDs for create, detail and list.
- [x] #2 Nested local lists and cards carry local IDs, while established server IDs are unchanged.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no. ADR path: backlog/decisions/237-kanban-board-port-and-data-ownership.md. Reproduce local/server identity collisions with the real local store and adapter, then qualify generated nested IDs at normalization and recheck custom identifiers.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The selected backend participates in ID generation throughout nested Kanban normalization; adapter-supplied IDs are retained. A new real SQLite regression collided before the fix and now distinguishes equal local/remote board ID 1 across create/detail/list plus nested export lists/cards. All 28 targeted service and routing tests passed, with Ruff and git diff --check clean.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
