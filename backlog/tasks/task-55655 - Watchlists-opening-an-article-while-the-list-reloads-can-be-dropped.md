---
id: TASK-55655
title: 'Watchlists: opening an article while the list reloads can be dropped'
status: In Progress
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
- [ ] #1 An article opened just before or during a filter, search or refresh reload opens and is marked read when the new list still holds it
- [ ] #2 Pressing the highlighted row opens it when the reader is not showing that article, and does nothing more when it is
- [ ] #3 An open is still dropped after a scope, page, backend or section change, or when the new list lacks the article
- [ ] #4 Tests that force the order of events cover this, including a one-row list, and fail without the fix
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Write tests that hold the page query and the article body, so each order of events is forced.
2. Let a reload of the same list keep an open whose article it still lists; make every scope change retire opens explicitly.
3. Let a filter change that closes the old article leave a newer open alone.
4. Let a press on the selected row open it when the reader lacks it.
5. Try the old and new behaviour in the real app with a scratch profile.
<!-- SECTION:PLAN:END -->
