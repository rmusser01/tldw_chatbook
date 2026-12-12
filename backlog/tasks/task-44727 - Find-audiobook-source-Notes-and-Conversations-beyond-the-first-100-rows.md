---
id: TASK-44727
title: Find audiobook source Notes and Conversations beyond the first 100 rows
status: Done
assignee:
  - '@codex'
created_date: '2026-12-03 01:46'
updated_date: '2026-12-12 23:52'
labels:
  - code-audit
dependencies: []
references:
  - 'tldw_chatbook/UI/STTS_Window.py:637'
  - 'tldw_chatbook/UI/STTS_Window.py:747'
  - 'tldw_chatbook/Widgets/conversation_selection_dialog.py:246'
documentation:
  - Docs/Development/codebase-audit.md
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remote dev cc4b278db5f5 · audit speech-catalog (P2).

Speech Lab requests one 100-row page for each picker, then filters only those rows in memory. With 105 real records per source, searching an omitted title in either mounted picker produced zero matches.

Search or page at the Note/Conversation owner while preserving selection by original ID. Retain bounded per-page work for large collections.

Related work and boundaries

TASK-19576/TASK-16471 cover retrieval/selection. PR #3917 concerns the subsequently edited chapters. TASK-36130 covers truncation after a document has been selected.

Evidence locations

- tldw_chatbook/UI/STTS_Window.py:637
- tldw_chatbook/UI/STTS_Window.py:747
- tldw_chatbook/Widgets/conversation_selection_dialog.py:246
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Both pickers can find and select a uniquely titled record beyond row 100 and still find first-page records.
- [x] #2 With 1,000 records, an initial load or individual result page materializes at most the page limit; tests assert results and rows read for later-page selection and empty searches.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: N/A
Reason: Restore the existing public behavior and ownership contract identified in the audit.

1. Reproduce the triggering behavior through tldw_chatbook/UI/STTS_Window.py and add or run the focused regression before modifying production code.
2. Search or page at the Note/Conversation owner while preserving selection by original ID. Retain bounded per-page work for large collections.
3. Verify the affected public callers and edge cases with the focused tests, including this acceptance outcome: With 1,000 records, an initial load or individual result page materializes at most the page limit; tests assert results and rows read for later-page selection and empty searches.
4. Review the patch and publish the fix against dev with verification evidence.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
15 mounted UI tests, nine Notes search tests and two source-to-Generate tests passed, including late source matches, stable UUIDs and bulk selection. Ten paging/dialog tests additionally verified that original Note title/body and Conversation title/model labels preserve literal bracketed text. [Implementation PR #3956](https://github.com/rmusser01/tldw_chatbook/pull/3956).

The hosted markup gate found that a failed page load could reinterpret the loader error as Rich markup. The mounted Next-button regression now preserves the literal message and the canonical markup check passes with the existing 533 census pins. [CI fix](https://github.com/rmusser01/tldw_chatbook/commit/47618bab2924d73bcd3cfdc93168b8675899598c).

On December 12, 2026, verified the fix delivered by [#4002](https://github.com/rmusser01/tldw_chatbook/pull/4002) on [dev at abf3c256bf](https://github.com/rmusser01/tldw_chatbook/commit/abf3c256bf6d59cde568090daac2b0a7768e85e0). Focused regression checks passed in `Tests/UI/test_audiobook_source_picker_paging.py`. The existing plan applies. Closing this record changes no architecture.
<!-- SECTION:NOTES:END -->
