---
id: TASK-44427
title: Project character search summaries without loading avatar BLOBs for skipped
  results
status: Done
created_date: 2026-12-02 17:57
priority: medium
references:
- tldw_chatbook/Tools/character_tool_service.py
- tldw_chatbook/Agents/local_tool_provider.py
- tldw_chatbook/Character_Chat/local_character_persona_service.py
- tldw_chatbook/DB/ChaChaNotes_DB.py
assignee:
- '@codex'
updated_date: 2026-12-02 19:05
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding CX-02 on b2ecb269f0b01355e40ff65c99afedf8fa561491.

Search character cards by text with avatars stored and request a later page, even a one-card page. The agent worker copies avatars and complete card bodies for all earlier matching cards plus lookahead, solely to return summary text and a boolean. The memory cost scales with skipped avatar bytes.

Reached through The Console constructs the native CharacterToolService in console_chat_controller.py:16196 and local_tool_provider.py:5403 publishes character_search.. Affected code is CharacterToolService._search.

Evidence (measured). With 25 matched cards carrying 256 KiB each in a real file-backed CharactersRAGDB, a one-item character_search peaked at 534,022 traced Python bytes for offset 0 and 5,797,174 bytes for offset 20. The unfiltered image-free listing at offset 20 used 10,309 bytes. tool service lines 463, 482 request offset + limit + 1 and reduce image data to bool; SQL at ChaChaNotes_DB.py:10704 selects cc.*.

Smallest improvement. Add a dedicated ranked summary read for this tool, with SQL LIMIT/OFFSET and an avatar-presence projection. Preserve full-card retrieval for callers that need the body or actual image. Small-to-medium change.

Related work. Searched open, done and archived tasks plus the original report for character_search, search_character_cards, avatar BLOB/offset and image-free projections. Done TASK-15474 made ordinary list and picker reads image-free, not FTS lookups. Done TASK-32954 introduced the Console tool and offset behavior. Neither covers the projection for filtered search.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 One-card pages return the same IDs, rank, next_offset and has_avatar values at offsets 0 and 20.
- [x] #2 The search summary query fetches no avatar bytes and materializes at most page size plus one rows, independent of the requested offset.
- [x] #3 Existing full-card consumers continue to return their original avatar bytes.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Measure a deep character search page with large avatars. Read summary columns, avatar presence, limit and offset in one ranked query, preserve legacy full-card search and verify page lookahead.

ADR required: no
ADR path: N/A
Reason: Project existing data for the existing agent-facing search without changing schema or authority.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Ranked FTS search now paginates in SQLite and projects the displayed fields plus an avatar presence flag. Full-card reads preserve avatar bytes. On one-card pages at offsets 0, 20 and 22 the real tool returns the same ID and presence as full search, while fetching at most two narrow rows. All 77 targeted tests passed; the repository Ruff ratchet passed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
