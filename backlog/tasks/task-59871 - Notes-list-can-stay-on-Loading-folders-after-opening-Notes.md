---
id: TASK-59871
title: The Notes list can stay on "Loading folders…" after opening Notes
status: Done
assignee:
  - '@claude'
created_date: '2026-12-29 14:50'
labels:
  - library
  - notes
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Opening Notes in the Library sometimes leaves the list on "Loading folders…" and "Loading notes…" although both have loaded. Nothing repaints it until the user does something else. It usually stays hidden because the Recently deleted read, which starts at the same time, repaints the list when it lands.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 It is shown with evidence whether a user can hit it
- [x] #2 Folders and notes read while the list is being built are shown once it is mounted, on the routes that rebuild the screen and on the Media swap
- [x] #3 An automated test forces that order and fails on the old code
- [x] #4 A list that was built from current data is not repainted a second time
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Trace list builds, mounts and tree repaints on unchanged dev, with and without a failing Recently deleted read.
2. Write a test that holds the mount until the reads have landed.
3. Compare the list's tree with the current one when the list mounts, and repaint only if they differ.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Opening Notes starts the root folder and note reads first and builds the list after that. `_sync_library_notes_tree_canvas_if_present` does nothing while the list is not mounted, so a read that ended between the list's construction and its mount was never painted.

The list now compares its tree with the current one in `on_mount` and repaints if they differ (`repaint_if_notes_tree_moved` in `Widgets/Library/library_canvas_sync.py`). That covers every path that builds a list, without a change in each of them. A list of server notes has no tree and may be repainted once for nothing.

Evidence, on dev 084ae8e78a, 160x45, with no added delays:

- Recently deleted read fails: 4 of 12 openings from Prompts stayed on "Loading folders…". With the fix 0 of 12. From Media 0 of 12 before and after, because that route keeps its list mounted after the first visit.
- Recently deleted read works: it repaints the list or rebuilds the whole screen when it lands, which hides the fault. No stuck list in 34 openings from Conversations and Prompts, also with folder reads slowed by 0.05 to 1.8 s. With the tree delivered during that second rebuild, the list did stay stuck.

So a user can hit it when the Recently deleted read fails. With a working read it needs a narrower moment, which was only seen when forced.

The new test holds the reads until the list is built and the mount until they have landed; it fails without the call in `on_mount`. The Media swap was checked with a tracing script only, not by an automated test.

Changed: `library_canvas_sync.py`, `library_notes_canvas.py`, `Docs/Architecture/library-shell.md`, `Tests/UI/test_library_notes_tree_keeps_folders_after_create.py`. No User Guide page describes the loading rows.
<!-- SECTION:NOTES:END -->
