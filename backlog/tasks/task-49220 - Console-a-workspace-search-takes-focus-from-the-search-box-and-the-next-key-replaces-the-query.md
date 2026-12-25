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

A key pressed while a search rebuilds the section is lost as well: the box is removed and replaced, and in between focus sits on the Workspaces toggle. In the same section, Space with no tree row selected opens or closes the last workspace.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A key typed after the results for 'Search workspaces' land extends the query, with focus still in the box
- [ ] #2 A search that empties the workspace tree leaves focus in the box, or in the composer if the user moved there before the results landed
- [ ] #3 When the tree itself had focus and becomes empty, focus still goes to the Workspaces toggle, also when the tree lost focus before the rail handled the request
- [ ] #4 A search never replaces the box or moves focus while the user types in it
- [ ] #5 Space on the workspace tree does nothing when no row is selected
- [ ] #6 Mounted tests with the real search box fail without each fix and pass with it
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Trace focus when the tree posts its recovery request and when the rail handles it.
2. Write the failing mounted tests.
3. Keep the mounted search input across tray rebuilds, as TASK-33622.6 does for the Conversations filter, and set `select_on_focus=False`.
4. Post the recovery request only while the tree holds focus.
5. Ignore Space on the tree when it has no cursor row (reported by the review of PR 4416).
<!-- SECTION:PLAN:END -->
