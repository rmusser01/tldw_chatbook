---
id: TASK-44658
title: Keep Local Research Sources usable after linked Media is trashed
status: To Do
assignee: []
created_date: '2026-12-02 23:01'
labels:
  - code-audit
  - research
dependencies: []
references:
  - 'tldw_chatbook/DB/Client_Media_DB_v2.py:6645-6656'
  - 'tldw_chatbook/Media/local_media_reading_service.py:223-235'
  - 'tldw_chatbook/Media/local_media_reading_service.py:659-672'
  - 'tldw_chatbook/Research_Workspace/local_adapter.py:868-885'
  - 'tldw_chatbook/Research_Workspace/source_readiness.py:172-204'
documentation:
  - Docs/Development/codebase-audit.md
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Codebase audit AUD-04 (P1) on dev f6f6e6c5a4.

Trashing an attached item removes it from active Media queries. The detail service attempts dict(None), and the Sources page's gather rejects the whole result. In a real SQLite probe, two normal rows rendered before trashing one and the entire page call raised TypeError afterward.

Source evidence

- tldw_chatbook/DB/Client_Media_DB_v2.py:6645-6656
- tldw_chatbook/Media/local_media_reading_service.py:223-235,659-672
- tldw_chatbook/Research_Workspace/local_adapter.py:868-885
- tldw_chatbook/Research_Workspace/source_readiness.py:172-204

Existing work checked

TASK-21508 covers initial association and readiness. Searched for Local Research trashed or missing source handling, stale memberships and media detail None.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A missing or trashed association has a typed unavailable state and stays visible with the appropriate recovery actions.
- [ ] #2 Healthy rows and readiness remain available on the same Sources page.
- [ ] #3 A real Media trash and restore lifecycle verifies unavailable and recovered readiness without allowing a missing item into retrieval.
<!-- AC:END -->
