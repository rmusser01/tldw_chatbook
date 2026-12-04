---
id: TASK-44144
title: Index the complete eligible conversation in ordinary RAG backfill
status: Done
created_date: 2026-12-02 16:50
priority: high
references:
- tldw_chatbook/RAG_Search/ingestion_indexing.py
- tldw_chatbook/DB/ChaChaNotes_DB.py
- tldw_chatbook/RAG_Search/recovery.py
updated_date: 2026-12-02 19:26
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding LIB-02 on 23b402e74f47f5f5377f5829dd376da8396a945c.

A conversation contains more than 500 active messages, including an otherwise unique fact after message 500. Ordinary backfill silently omits the newest messages from the semantic transcript and marks the source timestamp current. Retrying does not add them.

Reached through Settings → Library & RAG → Backfill → backfill_semantic_index → _iter_conversation_entries. Affected code is _iter_conversation_entries:1780; _backfill_with:1985; conversation_index_entry:681.

Evidence (measured). library-conversations.json: a real 501-message SQLite conversation with deterministic chronological timestamps produced a captured index document with exactly 500 lines, including record00000 and omitting record00500. The next backfill reported skipped=1. get_messages_for_conversation defaults to ascending order. Explicit recovery already pages beyond 500.

Smallest improvement. Page eligible text in deterministic chronological order and mark the conversation current only after all eligible pages have been indexed. Provide a way for previously truncated current entries to be repaired.

Related work. Searched messages_per_conversation, _iter_conversation_entries, first 500 messages, transcript backfill, content truncation. TASK-247 (Done) is the original backfill; TASK-260 (Done) addresses another search path. No matching task found.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 501- and 1,001-message conversations can retrieve distinctive text from their first and last eligible messages after ordinary Backfill.
- [x] #2 Interrupted or bounded work is observable and remains eligible for retry; already-truncated entries can be repaired.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes. ADR path: backlog/decisions/370-rag-collection-progress-and-complete-transcripts.md. Page all eligible transcript text in deterministic order and invalidate historical capped progress. Check 501 and 1001 messages and a failed page.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Ordinary and recovery Backfill now stream all eligible message text in stable chronological order. A pre-migration receipt triggers repair, both ends of 501- and 1001-message chats are retrievable, and an interrupted source read reports partial with no advance. See backlog/decisions/370-rag-collection-progress-and-complete-transcripts.md.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
