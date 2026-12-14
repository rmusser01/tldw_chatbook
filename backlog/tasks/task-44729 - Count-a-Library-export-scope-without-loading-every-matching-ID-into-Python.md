---
id: TASK-44729
title: Count a Library export scope without loading every matching ID into Python
status: Done
assignee:
  - '@codex'
created_date: '2026-12-03 01:47'
updated_date: '2026-12-12 23:52'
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
- [x] #1 Counts for Media, conversations, notes and prompts match actual eligible IDs, including soft deletion, explicit selections and unavailable optional sources.
- [x] #2 At two collection sizes (including more than 300 items) count-only preview transfers a bounded number of scalar results and does not call the all-ID enumeration path.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: N/A
Reason: Restore the existing public behavior and ownership contract identified in the audit.

1. Reproduce the triggering behavior through tldw_chatbook/Library/library_export_scope.py and add or run the focused regression before modifying production code.
2. Use source-owned count projections with the same active/trash and availability predicates; preserve explicit selections. Target O(1) Python result rows and memory per source instead of O(N). The engine may still scan matching index entries.
3. Verify the affected public callers and edge cases with the focused tests, including this acceptance outcome: At two collection sizes (including more than 300 items) count-only preview transfers a bounded number of scalar results and does not call the all-ID enumeration path.
4. Review the patch and publish the fix against dev with verification evidence.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
All 69 export scope, selection and execution tests passed. SQLite issued four scalar reads for four sources at both 3 and 305 rows per source. [Implementation PR #3938](https://github.com/rmusser01/tldw_chatbook/pull/3938).

On December 12, 2026, verified the fix delivered by [#4000](https://github.com/rmusser01/tldw_chatbook/pull/4000) on [dev at abf3c256bf](https://github.com/rmusser01/tldw_chatbook/commit/abf3c256bf6d59cde568090daac2b0a7768e85e0). Focused regression checks passed in `Tests/Library/test_library_export_scope.py`. The existing plan applies. Closing this record changes no architecture.
<!-- SECTION:NOTES:END -->
