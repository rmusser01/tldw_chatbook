---
id: TASK-44730
title: Return the strongest SQLite FTS hit first for Media relevance sorting
status: To Do
assignee: []
created_date: '2026-12-03 01:47'
labels:
  - code-audit
dependencies: []
references:
  - 'tldw_chatbook/DB/Client_Media_DB_v2.py:3192'
  - 'tldw_chatbook/Research_Workspace/local_adapter.py:911'
  - 'Tests/DB/test_client_media_pagination.py:224'
documentation:
  - Docs/Development/codebase-audit.md
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remote dev cc4b278db5f5 · audit media-rank (P3).

MediaDatabase.search_media_db(sort_by='relevance') orders the raw SQLite FTS rank descending. In a 303-row fixture, the top-one public query returned Weak (-1.562288) before Strong (-9.577887). The Research catalog accepts this value; the current picker exposes date/title.

Order the lower-is-better FTS value appropriately and preserve stable tie/pagination behavior.

Related work and boundaries

The existing pagination test covers equal ranks. Reach is limited to consumers explicitly requesting relevance.

Evidence locations

- tldw_chatbook/DB/Client_Media_DB_v2.py:3192
- tldw_chatbook/Research_Workspace/local_adapter.py:911
- Tests/DB/test_client_media_pagination.py:224
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A real FTS5 search for a discriminating term returns the strongest row at limit 1 and both rows in relevance order across pages.
- [ ] #2 Equal-score tie order and date/title ordering stay stable, with explicit tests for both.
<!-- AC:END -->
