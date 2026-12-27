---
id: TASK-47541
title: Chunking Lab navigation drops an edit still on its way to the screen
status: To Do
assignee: []
created_date: '2026-12-17 15:20'
labels:
  - bug
  - chunking
  - ui
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by the review of #4258 (TASK-47537, 2026-12-17, at e707848e96). `confirm_navigation` sets `_leaving = True` before it drains, and `queue_edit` drops any edit that reaches the screen while `confirm_navigation` runs (`_leaving` is reset in its `finally`). An edit the user made just before leaving, whose Changed or Edited message is still bubbling through the region's ancestors to the screen, is therefore missing from the saved recovery draft. A deterministic probe (hold the EditorRegion, `load_text('{"broken":')`, `drain_edits()`, then `confirm_navigation()`, releasing the region during `coordinator.cancel`) left the in-memory session with the old recipe right after `confirm_navigation`: the same assertion as #4258's lane failure. By reading `queue_edit`, this applies to every Lab field and the sample editor (only the JSON editor was probed); the review could not force it in that CI test's own flow, where `pilot.pause()` waited for the edit every time.

The text editors and, since TASK-47538, the Input and Select fields carry revision counts (`RevisionCounter`), so a bounded wait for unhandled changes is possible for all of them.

The same gap sits in `drain_edits` itself, which Run, Save, export and navigation all await before taking a snapshot: it returns while a change is still on its way (TASK-47538, 2026-12-25; a run with every control edit delayed by 0.3 s drained without the second one).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 An edit made in any Lab field just before navigating away is in the saved recovery draft, or navigation waits (bounded) until it is.
- [ ] #2 A test that holds the edit in flight across confirm_navigation pins it, red on the current code.
<!-- AC:END -->
