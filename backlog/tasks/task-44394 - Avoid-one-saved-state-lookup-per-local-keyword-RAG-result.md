---
id: TASK-44394
title: Avoid one saved-state lookup per local keyword RAG result
status: Done
created_date: 2026-12-02 17:36
priority: low
references:
- tldw_chatbook/Library/library_local_rag_search_service.py
- tldw_chatbook/Media/media_reading_scope_service.py
- tldw_chatbook/Media/local_media_reading_service.py
- tldw_chatbook/DB/Client_Media_DB_v2.py
updated_date: 2026-12-02 19:34
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding LIB-11 on 23b402e74f47f5f5377f5829dd376da8396a945c.

Run a local keyword RAG search for a term that matches a full result page of media. Preparing the evidence rows issues one redundant indexed saved-state query per media result even though the RAG projection does not use this state.

Reached through Library local BM25-only search → media scope search → local media result projection → SQLite. Affected code is LibraryLocalRagSearchService._search_media and LocalMediaReadingService._enrich_rows_with_read_it_later_state → get_media_read_it_later_state.

Evidence (measured). Real SQLite statement traces on the keyword media route counted 8/23/53 total SELECTs for 5/20/50 returned rows; 5/20/50 individually read MediaReadItLaterState. EXPLAIN QUERY PLAN showed an INTEGER PRIMARY KEY lookup for each result. Three-run median local times were 1.55/2.75/3.78 ms. This is the complete result-building stage of one media search, excluding answering-provider latency.

Smallest improvement. Skip saved-state enrichment for the keyword retrieval projection, or use a single bounded page lookup when a caller actually needs this metadata. No persistent cache or write-path invalidation is required.

Related work. Searched MediaReadItLaterState, _enrich_rows_with_read_it_later_state, saved-state N+1 and batched lookups. LIB-04 addresses missing evidence text; correcting the text alone would retain every redundant SELECT.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The traced saved-state SELECT count for local keyword RAG stays constant for 5, 20 and 50 media hits.
- [x] #2 Result ordering, source identities, evidence text and existing saved states for ordinary Library browsing remain correct.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no. ADR path: N/A. Use a narrow keyword search row, verify statement counts at three result sizes, and preserve the existing saved-state browsing contract.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The local keyword media projection returns stable IDs, title and excerpts directly. SQLite tracing recorded zero saved-state selects for 5, 20 and 50 results, down from 5, 20 and 50. Ordinary browsing still applies its own read-it-later enrichment. The real allowlist test returned only the requested media.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
