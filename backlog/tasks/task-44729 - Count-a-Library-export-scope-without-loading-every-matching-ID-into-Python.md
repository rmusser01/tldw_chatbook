---
id: TASK-44729
title: Count a Library export scope without loading every matching ID into Python
status: To Do
assignee: []
created_date: '2026-12-03 01:47'
labels:
  - code-audit
dependencies: []
references:
  - 'tldw_chatbook/Library/library_export_scope.py:136'
  - 'tldw_chatbook/UI/Library_Modules/library_export_controller.py:839'
  - Tests/Library/test_library_export_scope.py
documentation:
  - Docs/Development/codebase-audit.md
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remote dev cc4b278db5f5 · audit export-count (P3).

The preview asks count_export_scope for four scalar counts. For N=303 matching Media rows the owner converted 303 IDs into a Python list only to take len(). Everything preview does this for each included source; submitting separately enumerates IDs again.

Use source-owned count projections with the same active/trash and availability predicates; preserve explicit selections. Target O(1) Python result rows and memory per source instead of O(N). The engine may still scan matching index entries.

Related work and boundaries

TASK-32353 concerns export preview metadata and sizes. Full ID enumeration is necessary for the actual export.

Evidence locations

- tldw_chatbook/Library/library_export_scope.py:136
- tldw_chatbook/UI/Library_Modules/library_export_controller.py:839
- Tests/Library/test_library_export_scope.py
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Counts for Media, conversations, notes and prompts match actual eligible IDs, including soft deletion, explicit selections and unavailable optional sources.
- [ ] #2 At two collection sizes (including more than 300 items) count-only preview transfers a bounded number of scalar results and does not call the all-ID enumeration path.
<!-- AC:END -->
