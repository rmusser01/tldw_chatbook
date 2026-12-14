---
id: TASK-44679
title: Avoid rescanning and remounting all Workspace Files on each page
status: Done
assignee:
  - '@codex'
created_date: '2026-12-02 23:01'
updated_date: '2026-12-12 23:52'
labels:
  - code-audit
  - performance
dependencies: []
references:
  - 'tldw_chatbook/Workspaces/file_inspector.py:290-371'
  - 'tldw_chatbook/Widgets/Console/console_workspace_files_modal.py:622-639'
  - 'tldw_chatbook/Widgets/Console/console_workspace_files_modal.py:678-729'
  - 'tldw_chatbook/Widgets/Console/console_workspace_files_modal.py:797-866'
  - 'tldw_chatbook/Widgets/Console/console_workspace_files_modal.py:1183-1190'
documentation:
  - Docs/Development/codebase-audit.md
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Codebase audit AUD-25 (P2) on dev f6f6e6c5a4.

Workspace Files rescans, reclassifies and sorts a full directory before slicing each continuation page. The modal then removes and rebuilds all loaded rows. Loading three pages from one real 450-file directory made 1,350 entry classifications for 450 distinct files, and the mounted tree grows with all rows loaded.

Source evidence

- tldw_chatbook/Workspaces/file_inspector.py:290-371
- tldw_chatbook/Widgets/Console/console_workspace_files_modal.py:622-639,678-729,797-866,1183-1190

Existing work checked

TASK-26042 shipped revision-checked paging. Searched directory scan limit, continuation, remount, rescanning and WorkspaceFileInspector in Backlog.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Stable continuations reuse safe directory snapshot work or otherwise avoid classifying each admitted entry on every page.
- [x] #2 Loading more preserves existing rows or windows the display instead of remounting the full prefix.
- [x] #3 Counters over multiple pages verify the improvement while revision changes, raw path identity and one-shot continuation checks remain correct.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: backlog/decisions/326-workspace-file-inspector-direct-user-authority-and-save-publication.md
Reason: Restore the existing public behavior and ownership contract identified in the audit.

1. Reproduce the triggering behavior through tldw_chatbook/Workspaces/file_inspector.py and add or run the focused regression before modifying production code.
2. Stable continuations reuse safe directory snapshot work or otherwise avoid classifying each admitted entry on every page.
3. Verify the affected public callers and edge cases with the focused tests, including this acceptance outcome: Counters over multiple pages verify the improvement while revision changes, raw path identity and one-shot continuation checks remain correct.
4. Review the patch and publish the fix against dev with verification evidence.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
22 directory and continuation tests passed. Three pages classified 450 entries once, down from 1,350, and retained the original first-row widget. One adjacent UI test failed in profile recovery. [Implementation PR #3948](https://github.com/rmusser01/tldw_chatbook/pull/3948).

On December 12, 2026, verified the fix delivered by [#4002](https://github.com/rmusser01/tldw_chatbook/pull/4002) on [dev at abf3c256bf](https://github.com/rmusser01/tldw_chatbook/commit/abf3c256bf6d59cde568090daac2b0a7768e85e0). Focused regression checks passed in `Tests/UI/test_console_workspace_files_modal.py`, `Tests/Workspaces/test_workspace_file_inspector.py`. No new ADR is needed for this status update. The implementation plan retains the original ADR reference.
<!-- SECTION:NOTES:END -->
