---
id: TASK-59871
title: The Notes list can stay on "Loading folders…" after opening Notes
status: In Progress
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
- [ ] #1 It is shown with evidence whether a user can hit it
- [ ] #2 Folders and notes read while the list is being built are shown once it is mounted, on every route into Notes
- [ ] #3 An automated test forces that order and fails on the old code
- [ ] #4 A list that was built from current data is not repainted a second time
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Trace list builds, mounts and tree repaints on unchanged dev, with and without a failing Recently deleted read.
2. Write a test that holds the mount until the reads have landed.
3. Compare the list's tree with the current one when the list mounts, and repaint only if they differ.
<!-- SECTION:PLAN:END -->
