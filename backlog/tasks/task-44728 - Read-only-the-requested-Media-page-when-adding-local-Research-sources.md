---
id: TASK-44728
title: Read only the requested Media page when adding local Research sources
status: To Do
assignee: []
created_date: '2026-12-03 01:46'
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
- [ ] #1 Page 1 and a deep filtered page return the same ordered identities, totals and read-later state.
- [ ] #2 Instrument database rows returned at offsets 0, 250 and a later offset with limit 25. At most 25 full projection rows cross the SQLite/Python boundary per page.
<!-- AC:END -->
