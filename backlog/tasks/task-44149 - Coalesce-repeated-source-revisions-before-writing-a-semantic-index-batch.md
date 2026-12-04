---
id: TASK-44149
title: Coalesce repeated source revisions before writing a semantic-index batch
status: Done
created_date: 2026-12-02 16:52
priority: high
references:
- tldw_chatbook/RAG_Search/ingestion_indexing.py
- tldw_chatbook/RAG_Search/simplified/indexing_helpers.py
- tldw_chatbook/RAG_Search/simplified/vector_store.py
updated_date: 2026-12-02 19:03
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding LIB-07 on 23b402e74f47f5f5377f5829dd376da8396a945c.

Overwrite a document with shorter replacement text while a prior, unrelated embedding call holds the worker. Chroma retains stale old chunks while tracking records the current timestamp. The worker reports success for both revisions, and ordinary Backfill cannot repair the wrong content.

Reached through Two committed imports/overwrites for the same URL enter one pending ingestion batch while an earlier document is embedding.. Affected code is IngestionIndexer._process_batch:1318; index_entries:766; store_documents_batch; ChromaVectorStore.add:373.

Evidence (measured). library-revisions.json: real SQLite and persistent Chroma, project deterministic encoder, barrier only on the unrelated first document. Worker next batch was [media_2, media_2]. SQLite contained 'current turquoise replacement description'. All eight stored chunks were previous content; none contained the replacement. Worker reported indexed=3/failed=0; ordinary Backfill skipped both source records.

Smallest improvement. Collapse same-source revisions to the newest authoritative write before issuing chunk IDs/deletes, or ensure per-revision replacement is ordered. Track success for the exact content installed and preserve delete/restore ordering.

Related work. Searched duplicate ID/chunk IDs, same document or source in one batch, indexing coalescing, queue order. TASK-34398 (Done) batched store writes; TASK-38591 (Done) handles partial embedding failures, not duplicate revisions. No matching repair found.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Held-worker tests with two overwrites in a batch leave only the newest shorter body and its exact chunk count in a real persistent store.
- [x] #2 Interleaved delete/restore and failed latest writes cannot advance tracking for stale or partial content.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no. ADR path: backlog/decisions/288-invest-in-local-rag-mirroring-tldw-server.md. Keep the current indexing transaction and source ownership. Reproduce overwrites with a blocked provider and persistent Chroma; collapse duplicate logical writes within the indexing segment, preserve deletion barriers and check retry tracking.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Index each logical source at most once per contiguous write segment, taking the newest revision and the last arrival on a tie. Removals preserve their ordering barriers. Persistent Chroma reproduced six old chunks before the fix; now stores one exact replacement and SQLite records its count. A partial latest write does not advance tracking. Full targeted ingestion indexing module: 58 passed, with existing bootstrap-profile fixture for native configuration. Updated Docs/Architecture/rag.md. ADR-288 applies.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
