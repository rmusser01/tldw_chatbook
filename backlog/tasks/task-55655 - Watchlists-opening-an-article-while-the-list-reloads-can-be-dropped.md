---
id: TASK-55655
title: 'Watchlists: opening an article while the list reloads can be dropped'
status: Done
assignee: []
created_date: '2026-12-28 20:00'
labels:
  - watchlists
  - bug
dependencies:
  - task-46172
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A reader who changes the article filter and opens an article before the new list has loaded can lose the open: the row is highlighted, but the reader stays empty and the article stays unread. On a wide terminal, pressing the same row again does nothing. With one article in the list there is no other row to move to, so the reader is stuck.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 An article opened just before or during a filter, search or refresh reload opens and is marked read when the new list still holds it
- [x] #2 Pressing the highlighted row opens it when the reader is not showing that article, and does nothing more when it is
- [x] #3 An open is still dropped after a scope, page, backend or section change, or when the new list lacks the article
- [x] #4 Tests that force the order of events cover this, including a one-row list, and fail without the fix
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Write tests that hold the page query and the article body, so each order of events is forced.
2. Let a reload of the same list keep an open whose article it still lists; make every scope change retire opens explicitly.
3. Let a filter change that closes the old article leave a newer open alone.
4. Let a press on the selected row open it when the reader lacks it.
5. Try the old and new behaviour in the real app with a scratch profile.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Cause.** Every page load moved the snapshot generation, and an open in flight was dropped whenever that generation, the snapshot or the page index changed. So any reload that started or finished during an open dropped it. On a wide terminal, a press on the already selected row was ignored, so nothing brought the article back.

**Fix.**
- An open now survives a reload whose new page still lists the article, and it shows the reloaded row. A committed page without the article ends the open for good, so going back to an earlier list cannot revive it.
- Scope changes used to be covered only by the snapshot check. They now retire opens explicitly, when requested and when committed.
- A filter change that closes the previous article leaves alone the one opened since.
- A press on the selected row opens it when the reader is not showing that article. A click sends both a highlight and a press, so a repeat for an open already in flight is ignored.
- In the one-pane layout, a slow open no longer takes the screen away from someone typing in a search or date box.

**Left as it was.** On a full 50-article page, keeping the open article in the filtered list can push the pressed article to page 2. That open is still dropped.

**Files.** `watchlists_collections_screen.py` (close to its size limit, so the logic sits in `reader_actions.py`), `article_list.py` and `test_watchlists_pagination.py`. The User Guide still describes the behaviour correctly.

**Checked.** The tests hold the page query and the article body, so the order of events is forced. On 2026-12-28, on top of PR 4148's branch, the real app with a scratch profile was driven through the same steps before and after the fix: before, the reader stayed empty and pressing again did nothing; after, the article opened and was marked read.

**Known unreliable test.** `test_transfer_cancel_then_open_exact_article_copy_in_library` sometimes times out waiting for the Library note editor. It fails the same way without this change (5 of 36 runs without it, 11 of 35 with it, not all run under equal load). The wait is in Library, after the Watchlists screen has closed; the exact cause is not known.
<!-- SECTION:NOTES:END -->
