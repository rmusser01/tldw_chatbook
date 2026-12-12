---
id: TASK-44733
title: Count selected audiobook Notes once per bulk action
status: Done
assignee:
  - '@codex'
created_date: '2026-12-03 01:49'
updated_date: '2026-12-12 23:52'
labels:
  - code-audit
dependencies: []
references:
  - 'tldw_chatbook/Widgets/Note_Widgets/note_selection_dialog.py:215'
  - 'tldw_chatbook/Widgets/Note_Widgets/note_selection_dialog.py:248'
  - 'tldw_chatbook/UI/STTS_Window.py:675'
  - 'Tests/UI/test_bulk_selection_tooltips.py:27'
documentation:
  - Docs/Development/codebase-audit.md
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remote dev cc4b278db5f5 · audit notes-bulk (P2).

Select All and Clear All set N checkbox values and each Changed event rescans all N rows. Counting widget lookups on a mounted picker measured 120 at N=10, 1,680 at 40, and 10,200 at 100 for each action with all values changing. That is N²+2N per gesture; the current picker admits 100.

Coalesce the bulk recount or track selection incrementally so changing and counting N visible rows takes O(N). Preserve filtering, individual toggles and a truthful button state.

Related work and boundaries

TASK-34000.112 covers a different Library link picker. The tooltip test stubs loading.

Evidence locations

- tldw_chatbook/Widgets/Note_Widgets/note_selection_dialog.py:215
- tldw_chatbook/Widgets/Note_Widgets/note_selection_dialog.py:248
- tldw_chatbook/UI/STTS_Window.py:675
- Tests/UI/test_bulk_selection_tooltips.py:27
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Select All and Clear All produce the correct selected IDs, counter and enabled state after all queued events settle, including filtered and partially selected lists.
- [x] #2 Instrument mounted pickers at 10, 40 and 100 rows. Each bulk gesture does at most a fixed linear budget of checkbox visits; one manual toggle still updates the counter.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: N/A
Reason: Restore the existing public behavior and ownership contract identified in the audit.

1. Reproduce the triggering behavior through tldw_chatbook/Widgets/Note_Widgets/note_selection_dialog.py and add or run the focused regression before modifying production code.
2. Coalesce the bulk recount or track selection incrementally so changing and counting N visible rows takes O(N). Preserve filtering, individual toggles and a truthful button state.
3. Verify the affected public callers and edge cases with the focused tests, including this acceptance outcome: Instrument mounted pickers at 10, 40 and 100 rows. Each bulk gesture does at most a fixed linear budget of checkbox visits; one manual toggle still updates the counter.
4. Review the patch and publish the fix against dev with verification evidence.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
15 mounted UI tests, nine Notes search tests and two source-to-Generate tests passed, including late source matches, stable UUIDs and bulk selection. Ten paging/dialog tests additionally verified that original Note title/body and Conversation title/model labels preserve literal bracketed text. [Implementation PR #3956](https://github.com/rmusser01/tldw_chatbook/pull/3956).

On December 12, 2026, verified the fix delivered by [#4002](https://github.com/rmusser01/tldw_chatbook/pull/4002) on [dev at abf3c256bf](https://github.com/rmusser01/tldw_chatbook/commit/abf3c256bf6d59cde568090daac2b0a7768e85e0). Focused regression checks passed in `Tests/UI/test_audiobook_source_picker_paging.py`. The existing plan applies. Closing this record changes no architecture.
<!-- SECTION:NOTES:END -->
