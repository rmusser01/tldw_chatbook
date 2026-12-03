---
id: TASK-44679
title: Avoid rescanning and remounting all Workspace Files on each page
status: To Do
assignee: []
created_date: '2026-12-02 23:01'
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
- [ ] #1 Stable continuations reuse safe directory snapshot work or otherwise avoid classifying each admitted entry on every page.
- [ ] #2 Loading more preserves existing rows or windows the display instead of remounting the full prefix.
- [ ] #3 Counters over multiple pages verify the improvement while revision changes, raw path identity and one-shot continuation checks remain correct.
<!-- AC:END -->
