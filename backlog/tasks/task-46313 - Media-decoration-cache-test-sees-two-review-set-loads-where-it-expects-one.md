---
id: TASK-46313
title: Media decoration cache test sees two review-set loads where it expects one
status: To Do
assignee: []
created_date: '2026-12-12 10:16'
labels:
  - library
  - media
  - tests
  - flaky
  - follow-up
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/UI/test_library_media_render_fixes.py::test_marking_an_item_done_invalidates_the_decoration_cache` failed in UI Fast Lane shard 13 in run 48924868092, attempt 1 (PR #4136, 2026-12-12), and passed on re-run.

The failure was at line 4499, `assert len(loads) == 1, loads`, straight after `_decoration_fixture`: the tally held two identical loads of the active review set. On origin/dev 87e7233194 the fixture (line 4434-4453) starts counting, syncs the Media canvas, and then waits three bare `pilot.pause()` calls. A second canvas build (a late sync, for example) inside or after those pauses loads the set again, and the test counts it.

`test_decorating_a_page_loads_the_active_set_once_not_per_build` (line 4461) uses the same fixture and may share the exposure.

Source: CI failure seen during the 2026-12-12 PR reviews (PR #4136).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Where the second load comes from is identified and recorded: a second build the product should not make, or a legitimate late build the fixture does not wait for
- [ ] #2 The fixture waits for a settled condition rather than a fixed number of pauses, and the cache assertions still fail if decoration loads the set once per build
- [ ] #3 Both tests that use the fixture pass repeatedly in a loaded run that reproduced the failure before the fix, with the counts recorded
<!-- AC:END -->
