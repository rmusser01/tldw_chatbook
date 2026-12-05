---
id: TASK-45013
title: >-
  A Media page asked for by the filter box or the pager takes focus back from a
  control the user moved to outside the list while it loaded
status: To Do
assignee: []
created_date: '2026-12-03T23:40:00Z'
labels:
  - library
  - focus
  - follow-up
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found during TASK-43528 (2026-12-03), measured on TASK-43527's branch (pull request 3985, tip 2462f328db on dev bacc7da38f); paths are under `tldw_chatbook/` unless they start with `Tests/`.

**Why.** A Media page request carries the control that should hold focus when the page arrives. TASK-43528 made the rail press's first-row request (`#library-media-row-0`) yield to the user's own input. The other requests still go through the old branch of `_sync_library_media_browse_state` (`UI/Library_Modules/library_media_controller.py`), which applies the request's control whenever focus is not on a control inside `#library-media-canvas`. A user who asks for a page from inside the list and then moves to the rail's search box while it loads is taken back into the list: the search box no longer has the keyboard. (What a key typed next then does was not run.)

**Measured.** A scratch probe held `LibraryMediaBrowseController._search`, made one real click during the hold and released the page. One run per case on unchanged code, and one with TASK-43528's change, which leaves these requests alone; both trees gave the same result.
- Pager: click `#library-media-next`, then click `#library-search-input` while page 2 loads. Focus is on the search box until the page arrives, then ends on `#library-media-next`.
- Filter: type in `#library-media-filter`, then click `#library-search-input` while the page loads. Focus is written back to `#library-media-filter` about 140 ms after the click, before the page arrives. The trace shows a second page request starting about 94 ms after the click; its own first sync applies the control. (The loop clock on the test machine ticks every 15.6 ms.) Why that request starts was not run down.

**Not run.** The sort and type choosers, `#library-media-empty-clear-type`, Retry, and a Tab instead of a click.

**Related.** TASK-43528's rule and its reasons (the user's own input withdraws a landing that waits on a load; where focus sits does not say who moved it) are in that task's notes and in `backlog/docs/lessons-textual.md`.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A click or a key that moves focus to a control outside the Media list, while a page asked for by the filter box or the pager is loading, is not overridden when the page arrives or before it; tests hold the page and fail on the current code
- [ ] #2 The sort chooser, the type chooser, the empty page's clear action and Retry are measured the same way, and fixed or recorded as not affected
- [ ] #3 A request the user leaves alone still puts focus on its own control when the page arrives
- [ ] #4 The notes name what starts a second page request after a click on the rail's search box in the filter case
<!-- AC:END -->
