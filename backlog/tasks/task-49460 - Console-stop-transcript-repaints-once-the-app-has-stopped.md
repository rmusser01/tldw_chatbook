---
id: TASK-49460
title: Console stop transcript repaints once the app has stopped
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-26 14:55'
labels:
  - console
  - bug
  - tests
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Console tests fail now and then with `DuplicateIds: 'console-transcript-empty-state'` from the transcript's `refresh_messages`. In `test_installed_activation_rejects_stale_or_failed_owner_and_preserves_visit`, the `open-failure`, `transcript` and `overlay` cases failed 9 of 12 runs on unchanged `dev` under load. PRs that did not cause it get red checks.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The cause is shown by a trace, and it is known whether the shipped app can reach it
- [ ] #2 Repaints that run after the app has stopped leave the transcript's rows alone and raise nothing
- [ ] #3 A deterministic test fails on the old code and passes on the new code
- [ ] #4 The three cases no longer raise `DuplicateIds` over repeated runs
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Trace the transcript's reconciles, removals and mounts, and the app's state, through the failing cases.
2. Write a deterministic test that repaints twice in the window the trace shows.
3. Make the smallest fix where every reconcile step already checks that it may change the DOM.
4. Repeat the three cases and run the related transcript files.
<!-- SECTION:PLAN:END -->
