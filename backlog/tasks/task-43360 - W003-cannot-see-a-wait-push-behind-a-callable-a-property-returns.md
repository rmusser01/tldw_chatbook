---
id: TASK-43360
title: W003 cannot see a wait push behind a callable a property returns
status: To Do
assignee: []
created_date: '2026-11-29 16:05'
labels:
  - tests
  - textual
  - guards
  - p3
dependencies: []
references:
  - scripts/check_textual_worker_contract.py
  - scripts/textual_wait_push_census.tsv
  - tldw_chatbook/UI/Library_Modules/library_media_controller.py
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by the review of TASK-33621.25's census prune on 2026-11-29 (dev d7bab8ee25).

The W003 row for `LibraryScreen.handle_library_media_empty_import` left the census because the body moved into `LibraryMediaController.handle_library_media_empty_import` (f1d9f2b9b7). The path still reaches the same code:
- that handler awaits `self._select_library_rail_row(...)` (`library_media_controller.py:7754`);
- `_select_library_rail_row` is a `@property` that returns `self._screen.select_library_rail_row` (`:1515`);
- that attribute is a `_Forward("_select_library_rail_row")` on `LibraryScreen` (`library_screen.py:32719`).

That chain is a false positive today: it ends at the same by-name `flush_pending_work` join as the other Library rows. The row vanished only because W003 cannot follow a callable that a property returns. A real wait push behind the same seam would be invisible too.

A probe with the checker's own `collect_w003` on a synthetic module shows the gap. `Screen.pick` awaits `push_screen_wait`, and a controller calls it two ways:
- `await self._screen.pick()` is reported;
- `await self._pick()`, where `_pick` is a property returning `self._screen.pick`, is not.

The seam is common. 177 properties across 22 files return `self._screen.<attr>`, 61 of them in `library_media_controller.py`. `library_screen.py` defines 41 `_Forward(...)` attributes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 W003 reports a wait push reached through a property that returns a bound callable (`self._x()` where `_x` returns `self._screen.f`), and through a `_Forward`-style attribute, pinned by unit tests that were red before the change
- [ ] #2 The real-tree census is re-pinned after the change, and every row it gains has a review note
<!-- AC:END -->
