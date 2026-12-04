---
id: TASK-44246
title: Use scope-aware pagination for the server flashcard deck picker
status: Done
created_date: 2026-12-02 17:16
priority: medium
references:
- tldw_chatbook/Study_Interop/study_scope_service.py
- tldw_chatbook/Study_Interop/server_study_service.py
- tldw_chatbook/tldw_api/client.py
- tldw_chatbook/UI/Study_Modules/flashcards_handler.py
assignee:
- '@codex'
updated_date: 2026-12-02 19:19
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding INT-02 on 23b402e74f47f5f5377f5829dd376da8396a945c.

Open or refresh a server-backed flashcard deck picker on an account with many global and workspace decks. The screen asks for the first 100 matches. Every deck page is transferred, decoded and retained before the first page is shown. The quantity of unrelated or later decks drives request count and memory.

Reached through StudyFlashcardsController.refresh_decks → StudyScopeService.list_decks → ServerStudyService.list_decks → TLDWAPIClient.list_flashcard_decks. Affected code is StudyScopeService._load_scoped_server_decks (study_scope_service.py:859), ServerStudyService.list_decks (server_study_service.py:231), TLDWAPIClient.list_flashcard_decks (client.py:9843).

Evidence (measured). interop-study.py used the real scope, server service and typed client against mixed global/workspace JSON. With 100/500/1,000/5,000 total rows, the first page made 2/6/11/51 requests and returned 50/100/100/100 rows. Median traced Python peaks across three runs were 0.12/0.42/0.84/4.19 MiB. Only limit and offset reached the client despite its workspace_id and include_workspace_items parameters. No network latency was included.

Smallest improvement. Forward the selected scope to the existing typed deck-list filters and apply requested offset and limit to the selected scope. Retain a local scope check; when a compatibility fallback is needed, stop as soon as the requested slice is complete.

Related work. Searched task/archive/draft records for list_flashcard_decks, _load_scoped_server_decks, all-pages overfetch, scope filters and deck pagination. The April 20 Study workspace design required an exhaustive scan because the client then lacked these parameters. Current client.py:9843 supplies them. TASK-34000.6 concerns redundant card keywords and TASK-34000.56 a due-count endpoint.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 At 500, 1,000 and 5,000 rows the first 100 matching decks require a bounded number of requests when the endpoint honors its scope filters.
- [x] #2 Global and workspace pages, sparse matches, nonzero offsets, ordering, and fallback behavior match the existing scoped contracts.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no. ADR path: backlog/decisions/033-application-session-state-ownership.md. This restores compatibility with the existing Study routing and HTTP boundaries. Measure paged deck reads against the typed HTTP filters. Forward scope, stop after enough matches, and verify offsets, sparse server fixtures and legacy adapters.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The picker forwards the global/workspace filter to the typed client. First and offset pages of 100 use one request at 500, 1,000 and 5,000 mixed records. Legacy mixed-page fixtures retain ordering and stop when enough rows match. The scoped adapter, routing and mounted regression run passed 110 cases.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
