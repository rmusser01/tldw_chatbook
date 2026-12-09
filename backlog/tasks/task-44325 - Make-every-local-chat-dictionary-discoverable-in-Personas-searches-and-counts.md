---
id: TASK-44325
title: Make every local chat dictionary discoverable in Personas searches and counts
status: Done
created_date: 2026-12-02 17:26
priority: medium
references:
- tldw_chatbook/UI/Screens/personas_screen.py
- tldw_chatbook/Character_Chat/local_chat_dictionary_service.py
- tldw_chatbook/Character_Chat/Chat_Dictionary_Lib.py
- tldw_chatbook/Character_Chat/chat_dictionary_scope_service.py
assignee:
- '@codex'
updated_date: 2026-12-02 20:00
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding MED-04 on 23b402e74f47f5f5377f5829dd376da8396a945c.

Store at least 1,001 active dictionaries and search by the exact name of a dictionary sorting after entry 1,000. The list reports only 1,000 stored items, hides the remaining rows without a further page, and reports zero matches for a valid dictionary. The cross-kind search also reports a definitive zero.

Reached through Personas → Dictionaries / Also in → ChatDictionaryScopeService.list_dictionaries(local) → LocalChatDictionaryService.list_dictionaries → SQLite ORDER BY name LIMIT 1000 OFFSET 0. Affected code is PersonasScreen._render_dictionary_rows and _count_kind_matches; LocalChatDictionaryService.list_dictionaries; list_chat_dictionaries.

Evidence (measured). mediaextras-dictionary-result.json: real SQLite fixtures with 4, 1,000, 1,001 and 2,000 names, real async local service, and both real screen methods. The last sorted sentinel appeared at 4 and 1,000, disappeared at 1,001 and 2,000. The last two counts were 1,000 total and 0 matches, lower-bound=false and more_available=false. Two dictionary SELECTs for two actions. EXPLAIN used idx_chat_dictionaries_deleted and a temporary B-tree for ordering. The presentation sink recorded real output arguments.

Smallest improvement. Search/count the whole eligible dictionary set and page results from the database. Surface the continuation state in the list and use the same full-set semantics for Also in.

Related work. Searched tasks and archives for dictionary/dictionaries with limit=1000, 1,000, pagination, truncation, browsing, also-in and _render_dictionary_rows. TASK-15469 addressed attachment/statistics query performance; TASK-488 and TASK-33781 address workbench modes and layout. No active matching task found.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A catalog of at least 2,000 entries reports the complete total, and exact search and Also in find dictionaries sorting beyond position 1,000.
- [x] #2 Users can browse through the final eligible dictionary using bounded pages, without duplicate rows or a false end-of-list state.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no. ADR path: backlog/decisions/287-personas-destination-native-workbench.md. Reason: apply the existing workbench list paging and search semantics to the local dictionary source. Use bounded SQL pages, consistent counts, and the existing list-window intents. Exercise a 2,000-row database, final page and cross-kind search.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The local dictionary service now reads bounded name-ordered pages with Unicode literal search and exact catalog counts. A mounted 2,000-entry workbench loaded 200 items initially, reached the last dictionary with End, found it by exact search, and reported one Also in match. Create, copy and import name checks use the catalog independently of the visible page.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
