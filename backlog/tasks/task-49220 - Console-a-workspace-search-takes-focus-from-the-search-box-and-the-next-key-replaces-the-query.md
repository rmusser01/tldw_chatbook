---
id: TASK-49220
title: >-
  Console: a workspace search takes focus from the search box, and the next key
  replaces the query
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-25 18:45'
labels:
  - console
  - left-rail
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Two older bugs make the Console's 'Search workspaces' box lose typing. Typing 'kay', pausing past the search debounce and typing 'ak' leaves 'ak' (the part of TASK-38010 a user meets first). And when the workspace tree has a cursor row and a search leaves it empty, focus goes to the Workspaces toggle even though the tree never had it, so later keys go elsewhere. That also takes focus from a user who has already moved on to the composer.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A key typed after the results for 'Search workspaces' land extends the query, with focus still in the box
- [ ] #2 A search that empties the workspace tree leaves focus in the box, or in the composer if the user moved there before the results landed
- [ ] #3 When the tree itself had focus and becomes empty, focus still goes to the Workspaces toggle, also when the tree lost focus before the rail handled the request
- [ ] #4 Mounted tests with the real search box fail without each fix and pass with it
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Trace focus when the tree posts its recovery request and when the rail handles it.
2. Write the failing mounted tests.
3. Set `select_on_focus=False` on the Workspaces search, as the Conversations filter has.
4. Post the recovery request only while the tree holds focus.
<!-- SECTION:PLAN:END -->
