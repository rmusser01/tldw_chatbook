---
id: TASK-44150
title: Reject nonpositive RAG backfill page sizes before walking source databases
status: Done
created_date: 2026-12-02 16:52
priority: medium
references:
- tldw_chatbook/RAG_Search/backfill.py
- tldw_chatbook/RAG_Search/ingestion_indexing.py
updated_date: 2026-12-02 19:08
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding LIB-08 on 23b402e74f47f5f5377f5829dd376da8396a945c.

Supply --page-size 0 with the default media tracking store or a notes/conversation source. The command never progresses, repeatedly executing the same LIMIT 0/OFFSET 0 SQL even on an empty profile. Negative page sizes also break monotone pagination.

Reached through The documented backfill CLI passes --page-size directly to backfill_semantic_index and the source iterators.. Affected code is backfill.main:38; _active_media_ids:1725; _iter_note_entries:1766; _iter_conversation_entries:1780.

Evidence (measured). library-zero.json: traced six consecutive reads with (limit=0,offset=0) on an empty real SQLite MediaDatabase before the probe intentionally interrupted. The loop's len(rows) < page_size comparison never succeeds and offset advances by zero. EXPLAIN captured for the actual query.

Smallest improvement. Validate that page_size and batch_size are positive at the public backfill and CLI boundaries; give the CLI a clear argument error.

Related work. Searched page-size/backfill, _active_media_ids, non-positive/zero page size, LIMIT 0, RAG validation in current, archive and draft tasks. No matching record found.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Zero and negative page sizes return immediately with an actionable argument error and issue no corpus queries.
- [x] #2 Valid page sizes including one preserve normal source paging and repeated incremental behavior.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no. ADR path: N/A. Reject nonpositive sizes at both CLI and service entry points before service resolution or source queries. Check valid single-record paging.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
CLI refuses nonpositive page sizes with a diagnostic and exit code 2. Direct Backfill raises ValueError before resolving the RAG service; instrumented tests cover 0 and -1 and verify valid size one. Targeted suite 6 passed. ADR unnecessary.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
