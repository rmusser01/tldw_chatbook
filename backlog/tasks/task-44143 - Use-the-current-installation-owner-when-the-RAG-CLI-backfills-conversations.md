---
id: TASK-44143
title: Use the current installation owner when the RAG CLI backfills conversations
status: Done
created_date: 2026-12-02 16:49
priority: high
references:
- tldw_chatbook/RAG_Search/backfill.py
- tldw_chatbook/RAG_Search/ingestion_indexing.py
- tldw_chatbook/DB/ChaChaNotes_DB.py
- tldw_chatbook/app_services.py
updated_date: 2026-12-02 19:08
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding LIB-01 on 23b402e74f47f5f5377f5829dd376da8396a945c.

Run ordinary CLI Backfill against a profile containing an active, global conversation created by the installed TUI. The CLI exits successfully after indexing zero regular conversations. The same wrong handle is supplied to explicit reconciliation, so owner-scoped source selection warrants a regression guard there as well.

Reached through python -m tldw_chatbook.RAG_Search.backfill --types conversation → open_profile_storage → _iter_conversation_entries. Affected code is backfill.main:122; CharactersRAGDB.list_all_active_conversations:11539.

Evidence (measured). library-conversations.json: seeded one 501-message conversation with the installation client identity, using real SQLite and sanctioned chat writes. The actual CLI main exited 0 with indexed=skipped=failed=0. Via the app-owned handle to that same file, indexed=1 on the first pass and skipped=1 on the next. Synthetic backend captured the submitted document. SQL filters on client_id, global scope and active rows; EXPLAIN uses idx_conversations_archive.

Smallest improvement. Open the CLI’s conversation source using the installed profile’s conversation reader identity. Preserve existing client and scope restrictions in the database.

Related work. Searched literal rag_backfill_cli, client_id/backfill, get_messages_for_conversation, archive, current and historical task bodies. TASK-36947.7 (Done) tested opening/closing of shared owners with a fake backfill. TASK-247 (Done) introduced backfill. Neither covers this owner mismatch.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A seeded app-owned active chat is indexed by ordinary CLI Backfill and skipped on an unchanged repeat.
- [x] #2 Chats outside the selected ownership/scope stay excluded, and explicit reconciliation uses the same source authority.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no. ADR path: backlog/decisions/288-invest-in-local-rag-mirroring-tldw-server.md. Exercise the real CLI owner and use the application installation identity for ordinary and recovery dispatch.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
CLI opens source storage with the installation client identity used by the app in both ordinary and reconciliation modes. Seeded two owners in real SQLite; the CLI indexed only the active installation owner, then skipped its unchanged chat on a repeat at page size one. Targeted suite 6 passed. ADR-288 applies.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
