---
id: TASK-44190
title: Skip unchanged chat bodies and image blobs before loading messages during semantic
  backfill
status: Done
created_date: 2026-12-02 17:02
priority: medium
references:
- tldw_chatbook/RAG_Search/ingestion_indexing.py
- tldw_chatbook/DB/ChaChaNotes_DB.py
- tldw_chatbook/DB/RAG_Indexing_DB.py
updated_date: 2026-12-02 19:26
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding LIB-09 on 23b402e74f47f5f5377f5829dd376da8396a945c.

Rerun Backfill after active chats containing images have already been indexed. Each unchanged chat still causes one payload query that reads every selected message body and attachment blob into Python. Large image histories make even an entirely unchanged backfill do sustained synchronous database and memory work.

Reached through Settings → RAG → Backfill and the public backfill_semantic_index entry point. Affected code is _iter_conversation_entries, get_messages_for_conversation, backfill_semantic_index.

Evidence (measured). Real SQLite control at 8/32/96 unchanged chats, each with two 16 KiB image attachments: 8/32/96 message SELECTs, 16/64/192 message dictionaries and 262,144/1,048,576/3,145,728 image bytes materialized into Python, despite all sources reporting skipped. Median of three runs 13.79/24.46/58.10 ms. EXPLAIN uses idx_msgs_conv_ts; the payload is read before the freshness test, and image_data defaults to true. See library-nochange.json and library_data_runner.py backfill_scan.

Smallest improvement. Page lightweight owner, source ID and revision descriptors and compare them to tracking before hydrating changed chats. Request text-only messages for embedding.

Related work. Searched task names and bodies for backfill, unchanged, no-op, hydrate, blob, image and indexing tracker. TASK-39117 addressed connection retirement; TASK-247 addressed source coverage. Neither covers avoided payload reads on a no-change run.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 An all-unchanged rerun reads no message bodies or image BLOBs and preserves the skipped count.
- [x] #2 Adding or editing a chat rehydrates only that chat; its current text becomes searchable with or without images.
- [x] #3 SQL statement counts and payload bytes stay bounded by changed sources across increasing unchanged-corpus sizes.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes. ADR path: backlog/decisions/370-rag-collection-progress-and-complete-transcripts.md. Check owner-scoped revision metadata before hydrating transcripts and exclude image bytes from input. Trace unchanged and changed reruns.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Backfill compares grouped message revisions and reads only changed transcript text. At 5, 20 and 50 unchanged chats, SQLite traced exactly two source SELECTs and zero message bodies or image blobs. Editing or adding one message rehydrated one transcript. See backlog/decisions/370-rag-collection-progress-and-complete-transcripts.md.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
