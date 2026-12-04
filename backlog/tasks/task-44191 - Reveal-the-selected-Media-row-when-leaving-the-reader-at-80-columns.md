---
id: TASK-44191
title: Reveal the selected Media row when leaving the reader at 80 columns
status: Done
created_date: 2026-12-02 17:03
priority: medium
references:
- tldw_chatbook/UI/Library_Modules/library_media_controller.py
- tldw_chatbook/Widgets/Library/library_browse_reader_shell.py
- tldw_chatbook/Library/library_media_reader_state.py
updated_date: 2026-12-04 01:51
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding LIB-10 on 23b402e74f47f5f5377f5829dd376da8396a945c.

At 80×24, reveal Items, filter, move to page two and open its second item with the keyboard. Leave the read-only reader with Escape or press its visible Back control. The screen switches its internal view to list but keeps the rows hidden and focus on the same Back control. A user must discover and activate the secondary Items grip to return to the row list.

Reached through Library → Media → Items grip → filtered list → media reader → Escape or ‹ Back. Affected code is _exit_library_media_viewer, _apply_library_media_list_return, _library_media_reader_exit_available.

Evidence (measured). Mounted production Library screen and stylesheet with 2,000 real SQLite media entries. On page 2 of 500 filtered results, opened Atlas 001916. Before Escape: viewer, items_open=false, focused library-media-back, selected row width 0. After Escape: list, items_open=false, same focus and zero-width row. Explicit Back+Enter also left these values unchanged. Opening the visible Items grip restored a 31-cell selected row and preserved filter/page. 160×45 control retained visible rows of width 51. See library-ui-80.json, library-ui-160.json and the keyboard probe.

Smallest improvement. When compact Back/Escape returns to the source list, reveal its Items pane and settle focus on the visible previously selected row, while preserving current filter and page.

Related work. Searched Library media viewer/back/return, hidden Items and row focus. Closed TASK-40293 concerns entry focus and empty compact page returns; TASK-38981 concerns explicitly expanding a too-narrow list; TASK-32065 concerns the empty stage below 64; TASK-31272 removed an ineffective wide-reader Back. This reproduces on a populated page at 80.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 From a populated filtered page at 80×24, both the visible Back button and Escape expose and focus the previously selected row.
- [x] #2 The same page, filter and row identity survive the return without manual grip activation.
- [x] #3 Wide readers continue to display their visible Items list and compact edit or confirmation forms retain their current Escape behavior.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no. ADR path: N/A. Restore the selected row through the adaptive reader shell and verify Back, Escape, compact edit guards, and a wide control.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The compact reader now remembers its origin row, prioritizes the Items pane on return, and restores focus through the shared guarded settlement. In a real 2000-item database, a lotus filter retained page two of 25 and the original selected row at 80 columns. Back and Escape are independently covered and the wide control kept its Items pane.

The Media reader tests now use the disposable profile that the mounted Library harness opens at startup. Previously 38 of 42 cases stopped during setup, including both 80-column return gestures. All 42 now pass. Restoring the previous dev controller made Back and Escape fail on the visible-row focus assertion after both had reached the reader.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
