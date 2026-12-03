---
id: TASK-44657
title: Use actual Media indexing state for Local Research FTS readiness
status: To Do
assignee: []
created_date: '2026-12-02 23:01'
labels:
  - code-audit
  - research
dependencies: []
references:
  - 'tldw_chatbook/DB/Client_Media_DB_v2.py:6645-6656'
  - 'tldw_chatbook/Media/media_reading_normalizers.py:69-76'
  - 'tldw_chatbook/Media/media_reading_normalizers.py:185'
  - 'tldw_chatbook/Research_Workspace/source_readiness.py:149-204'
  - 'tldw_chatbook/Research_Workspace/source_readiness.py:209-234'
  - 'tldw_chatbook/UI/Research_Workspace_Modules/sources_region.py:670-672'
documentation:
  - Docs/Development/codebase-audit.md
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Codebase audit AUD-03 (P1) on dev f6f6e6c5a4.

Normal Local Media detail omits the chunk metadata that Research uses as its FTS readiness flag. Two attached items in real Media and Workspace SQLite stores had keyword matches, while the production Research adapter marked both Indexing. The Sources Ready filter consequently hides them, and the durable readiness receipt remains pending.

Source evidence

- tldw_chatbook/DB/Client_Media_DB_v2.py:6645-6656
- tldw_chatbook/Media/media_reading_normalizers.py:69-76,185
- tldw_chatbook/Research_Workspace/source_readiness.py:149-204,209-234
- tldw_chatbook/UI/Research_Workspace_Modules/sources_region.py:670-672

Existing work checked

TASK-21508 is Done and used Media test data with a populated chunk flag. ADR-322 owns the Research boundary.

Scope rechecked on remote dev cc4b278db5f5. With real Media and Research stores, a source inserted with chunks=None has pending chunking status and is already returned by SQLite FTS MATCH. It still reports Indexing through the workspace adapter. PR #3771 handles the completed-chunk variant under TASK-21508/TASK-21509. This task covers the searchable pending-chunk variant and its Ready filter and receipt.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 An attached Media item with pending chunking status, no supplied chunks and a real FTS match reports FTS-ready through the actual Local workspace adapter, appears in the Sources Ready filter and settles its readiness receipt.
- [ ] #2 Unindexed and missing items do not claim readiness, and vector and hybrid labels are accurate.
- [ ] #3 Integration coverage uses real Media and Workspace stores and verifies the status and durable receipt.
<!-- AC:END -->
