---
id: TASK-44145
title: Scope RAG backfill progress to the active vector collection
status: Done
created_date: 2026-12-02 16:50
priority: high
references:
- tldw_chatbook/DB/RAG_Indexing_DB.py
- tldw_chatbook/RAG_Search/ingestion_indexing.py
- tldw_chatbook/RAG_Search/simplified/collection_fingerprint.py
- tldw_chatbook/RAG_Search/simplified/rag_service.py
- tldw_chatbook/UI/Screens/settings_screen.py
updated_date: 2026-12-02 19:26
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding LIB-03 on 23b402e74f47f5f5377f5829dd376da8396a945c.

Index media, change only chunk size, and run the Backfill action prescribed by Settings. A clean and empty vector collection is reported up to date. Semantic retrieval from unchanged sources returns nothing and ordinary retries keep skipping them.

Reached through Settings changes an index-determining profile field → creates a new fingerprinted collection → ordinary Backfill checks the common indexed_items table.. Affected code is RAGIndexingDB.get_indexed_items_by_ids:686; index_entries:766; fingerprinted_collection_name.

Evidence (measured). library-fingerprints.json: real persistent Chroma and SQLite, same two documents, deterministic project encoder, identical persist directory. Chunk size 40 created 4 chunks and queries returned both source IDs. Size 90 opened a different real collection; its chunks stayed at 0 before/after Backfill, indexed=0/skipped=2, and the same query returned zero. Tracking primary key contains only (item_id,item_type).

Smallest improvement. Bind incremental state and removal bookkeeping to the vector destination/generation that actually received the chunks. Accommodate historical tracking rows and preserve independently reusable collections.

Related work. Searched per-profile index isolation, fingerprints, fresh collections, tracked/indexed_items and Backfill records. TASK-476 (Done) implemented collection identity/empty-state and explicitly expects reindexing; it did not scope the shared progress table. TASK-223 is the embedding-cache ADR, a separate store.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Two distinct index fingerprints can each populate and retrieve the same unchanged sources; repeating the same collection skips them.
- [x] #2 A query-only profile change reuses the same projection; switching back preserves prior results and cleanup cannot remove another generation’s only progress record.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes. ADR path: backlog/decisions/370-rag-collection-progress-and-complete-transcripts.md. Isolate progress by actual native collection identity and source format, qualify existing rows conservatively, and check reconfiguration, switch-back and deletion.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Tracking is qualified by native Chroma directory and collection UUID. A query-only change reuses progress, both chunking fingerprints retain their own searchable data and cleanup, and exact migration of both historic backup schemas passed. See backlog/decisions/370-rag-collection-progress-and-complete-transcripts.md.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
