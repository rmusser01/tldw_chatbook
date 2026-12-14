---
id: TASK-44730
title: Return the strongest SQLite FTS hit first for Media relevance sorting
status: Done
assignee:
  - '@codex'
created_date: '2026-12-03 01:47'
updated_date: '2026-12-12 23:52'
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
- [x] #1 A real FTS5 search for a discriminating term returns the strongest row at limit 1 and both rows in relevance order across pages.
- [x] #2 Equal-score tie order and date/title ordering stay stable, with explicit tests for both.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: N/A
Reason: Restore the existing public behavior and ownership contract identified in the audit.

1. Reproduce the triggering behavior through tldw_chatbook/DB/Client_Media_DB_v2.py and add or run the focused regression before modifying production code.
2. Order the lower-is-better FTS value appropriately and preserve stable tie/pagination behavior.
3. Verify the affected public callers and edge cases with the focused tests, including this acceptance outcome: Equal-score tie order and date/title ordering stay stable, with explicit tests for both.
4. Review the patch and publish the fix against dev with verification evidence.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
40 focused tests passed. Filtered pages at offsets 0, 250 and 325 transfer 25, 25 and 5 full Media rows. Both FTS projections return the strongest match first. Six wider ingestion/profile tests failed separately. [Implementation PR #3937](https://github.com/rmusser01/tldw_chatbook/pull/3937).

On December 12, 2026, verified the fix delivered by [#4000](https://github.com/rmusser01/tldw_chatbook/pull/4000) on [dev at abf3c256bf](https://github.com/rmusser01/tldw_chatbook/commit/abf3c256bf6d59cde568090daac2b0a7768e85e0). Focused regression checks passed in `Tests/DB/test_client_media_pagination.py`. The existing plan applies. Closing this record changes no architecture.
<!-- SECTION:NOTES:END -->
