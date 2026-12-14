---
id: TASK-44728
title: Read only the requested Media page when adding local Research sources
status: Done
assignee:
  - '@codex'
created_date: '2026-12-03 01:46'
updated_date: '2026-12-12 23:52'
labels:
  - code-audit
dependencies: []
references:
  - 'tldw_chatbook/Research_Workspace/local_adapter.py:925'
  - 'tldw_chatbook/Media/local_media_reading_service.py:578'
  - 'tldw_chatbook/Media/local_media_reading_service.py:591'
  - 'tldw_chatbook/DB/Client_Media_DB_v2.py:2651'
  - Tests/Research_Workspace/test_source_adapters.py
documentation:
  - Docs/Development/codebase-audit.md
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remote dev cc4b278db5f5 · audit research-picker (P2).

Add Sources → Local Library → Next requests B rows at offset kB. A real limit-25 request at offset 250 executed LIMIT 275 OFFSET 0 and materialized 275 rows. Over P pages this transfers B×P(P+1)/2 rows to Python for BP displayed.

Pass the existing database offset and page size through the non-summary branch. Target BP rows materialized over P pages, O(B) per page; SQLite may still traverse offset entries internally.

Related work and boundaries

TASK-44673 concerns already-attached source readiness. PR #3771 leaves this available-catalog query in place.

Evidence locations

- tldw_chatbook/Research_Workspace/local_adapter.py:925
- tldw_chatbook/Media/local_media_reading_service.py:578
- tldw_chatbook/Media/local_media_reading_service.py:591
- tldw_chatbook/DB/Client_Media_DB_v2.py:2651
- Tests/Research_Workspace/test_source_adapters.py
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Page 1 and a deep filtered page return the same ordered identities, totals and read-later state.
- [x] #2 Instrument database rows returned at offsets 0, 250 and a later offset with limit 25. At most 25 full projection rows cross the SQLite/Python boundary per page.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: backlog/decisions/322-research-workspace-authority-and-screen-boundaries.md
Reason: Restore the existing public behavior and ownership contract identified in the audit.

1. Reproduce the triggering behavior through tldw_chatbook/Research_Workspace/local_adapter.py and add or run the focused regression before modifying production code.
2. Pass the existing database offset and page size through the non-summary branch. Target BP rows materialized over P pages, O(B) per page; SQLite may still traverse offset entries internally.
3. Verify the affected public callers and edge cases with the focused tests, including this acceptance outcome: Instrument database rows returned at offsets 0, 250 and a later offset with limit 25. At most 25 full projection rows cross the SQLite/Python boundary per page.
4. Review the patch and publish the fix against dev with verification evidence.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
40 focused tests passed. Filtered pages at offsets 0, 250 and 325 transfer 25, 25 and 5 full Media rows. Both FTS projections return the strongest match first. Six wider ingestion/profile tests failed separately. [Implementation PR #3937](https://github.com/rmusser01/tldw_chatbook/pull/3937).

On December 12, 2026, verified the fix delivered by [#4000](https://github.com/rmusser01/tldw_chatbook/pull/4000) on [dev at abf3c256bf](https://github.com/rmusser01/tldw_chatbook/commit/abf3c256bf6d59cde568090daac2b0a7768e85e0). Focused regression checks passed in `Tests/DB/test_client_media_pagination.py`. No new ADR is needed for this status update. The implementation plan retains the original ADR reference.
<!-- SECTION:NOTES:END -->
