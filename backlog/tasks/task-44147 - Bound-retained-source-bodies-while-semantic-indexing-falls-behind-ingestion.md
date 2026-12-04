---
id: TASK-44147
title: Bound retained source bodies while semantic indexing falls behind ingestion
status: Done
created_date: 2026-12-02 16:51
priority: medium
references:
- tldw_chatbook/RAG_Search/ingestion_indexing.py
- tldw_chatbook/DB/Client_Media_DB_v2.py
- tldw_chatbook/Local_Ingestion/local_file_ingestion.py
updated_date: 2026-12-02 19:02
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding LIB-05 on 23b402e74f47f5f5377f5829dd376da8396a945c.

A folder import writes documents faster than the embedding provider processes its first batch. The unbounded queue holds a complete, newly read body for every waiting document. Process memory grows with total unindexed content and can greatly exceed the bounded parse-worker window.

Reached through Local import → persist_parsed_media → committed media callback → get_media_by_id → IngestionIndexer.submit. Affected code is IngestionIndexer.__init__:1089; submit:1115; _media_post_ingest_hook:1519.

Evidence (measured). library-queue.json: with one deterministic embedding call held, actual DB writes and the registered callback queued 8/32/64 distinct 128 KiB media bodies. Queue inspection found 1,048,640 / 4,194,584 / 8,389,176 UTF-8 body bytes (excludes Python overhead). Releasing the provider drained 65/65 records. This is retained payload, not process RSS or a live network measurement.

Smallest improvement. Keep bounded in-memory work or lightweight source revisions/identities and recover unprocessed work from storage. Preserve ordering with deletion and do not block the UI writer on a slow embedding provider.

Related work. Searched IngestionIndexer, queue+memory/bytes, unbounded indexing, backpressure, pending payloads. TASK-34398 (Done) concerns indexing/store concurrency; it does not bound accepted source bodies.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Behind a held provider, byte-sized source payloads retained by the queue remain bounded as source count grows.
- [x] #2 Once released, eligible sources converge to their latest committed revisions; deletes stay deleted and the import writer can still finish.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no. ADR path: backlog/decisions/288-invest-in-local-rag-mirroring-tldw-server.md. Keep source ownership, daemon lifetime reservations and the post-commit hook contract. Reproduce body retention under a held provider; queue references for durable committed media, then verify release, delete and restore.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Post-commit file-backed media queues carry the committed row owner and ID. The indexer reads eligible bodies on its own thread and closes its per-batch owner connections. Thread-private in-memory owners continue to submit snapshots. Held-worker tests measured zero queued body bytes at 4 and 16 waiting 64 KiB items; the writer finished and all 17 records indexed. Full targeted ingestion indexing module: 58 passed, including actual SQLite/Chroma delete and restore. Updated Docs/Architecture/rag.md. ADR-288 applies.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
