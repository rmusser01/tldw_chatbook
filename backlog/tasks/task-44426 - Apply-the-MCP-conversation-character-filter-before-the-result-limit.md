---
id: TASK-44426
title: Apply the MCP conversation character filter before the result limit
status: Done
created_date: 2026-12-02 17:57
priority: high
references:
- tldw_chatbook/MCP/tools.py
- tldw_chatbook/MCP/local_runtime_delegate.py
- tldw_chatbook/DB/ChaChaNotes_DB.py
assignee:
- '@codex'
updated_date: 2026-12-02 19:05
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding CX-01 on b2ecb269f0b01355e40ff65c99afedf8fa561491.

Search for a term matching several characters, limit results, and request a character ranked after the global cutoff. The agent receives a false empty result even though matching conversations for the requested character exist.

Reached through Standalone MCP/server.py:782 and local_runtime_delegate.py:600 both forward the public character_id and limit to this implementation.. Affected code is MCPTools.search_conversations.

Evidence (measured). console-search-controls.py seeded three different character owners with the same matching message in a real file-backed CharactersRAGDB. For the third-ranked owner the public tool returned zero rows at limits 1 and 2, then the one matching conversation at limit 3. MCP/tools.py:244 sends an unfiltered limit to SQL and line 251 discards wrong-owner rows afterward.

Smallest improvement. Pass the optional character ID into the FTS conversation query and apply the owner predicate before ORDER BY/LIMIT. Preserve query ranking and current snippet behavior. Small cross-layer change.

Related work. Searched active, archived, draft tasks and original report for search_conversations, character_id, filter-before-limit and filtered conversation pagination. Done TASK-985 restored a nonexistent accessor and checked a negative owner case; its test has no competing matching owners. TASK-33261 concerns a different search_conversations_page plan.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 With two or more characters matching the same term and a limit of one, the selected character's best match is returned even when another owner's match ranks first globally.
- [x] #2 Unfiltered queries retain their existing rank order, result cap, preview and soft-delete behavior.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Add a competing-owner FTS test through MCP, pass the optional owner into the SQLite query before ranking and LIMIT, and verify the unfiltered projection.

ADR required: no
ADR path: N/A
Reason: The public owner filter and FTS ranking already exist.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Applied the optional conversation owner predicate before SQLite ranking and LIMIT in the public MCP search. A real three-owner test confirms a one-item filtered page returns the requested owner and the existing snippet and unfiltered ordering survive. All 77 targeted MCP, character-tool and service tests passed. No schema change or new ADR.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
