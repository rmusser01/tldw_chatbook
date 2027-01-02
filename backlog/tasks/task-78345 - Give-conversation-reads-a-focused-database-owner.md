---
id: TASK-78345
title: Give conversation reads a focused database owner
status: To Do
created_date: 2027-01-01 05:45
labels:
- refactor-2026-12-31
- phase-5a
- database
priority: medium
references:
- tldw_chatbook/DB/ChaChaNotes_DB.py
- Tests/ChaChaNotesDB/test_chat_conversation_parity.py
- Tests/DB/test_character_conversation_seek_pagination.py
- Tests/DB/test_search_conversations_fts.py
documentation:
- Docs/superpowers/plans/2026-12-31-dev-refactoring-roadmap.md
- Docs/superpowers/qa/2026-12-31-refactoring-baseline.md
- backlog/decisions/036-application-service-composition-lifecycle.md
- backlog/decisions/250-application-services-bundle.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Conversation lookups and search should be testable without moving cross-aggregate writes, chat sync intent or semantic revision ownership.

Roadmap section 5A at dev 8a51e84cb6. No prerequisite task. Recheck current callers and open PRs before taking this slice.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The existing facade routes conversation metadata, page and search reads to one focused owner. Preserve legacy filters, cursor behavior, errors and row shape.
- [ ] #2 Empty, tied, archived, soft-deleted and multi-character fixtures return identical ordered IDs and FTS matches before and after the move.
- [ ] #3 A caller inside a transaction sees its pending metadata change, an outside reader cannot, and a rollback restores the original result.
- [ ] #4 No message mutations, connection lifecycle changes or duplicate conversation services are included. Tests prove the real browse route calls the new owner.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->

<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
