---
id: TASK-47434
title: Run the start-up speech-stack diagnostic later or with a cheaper package check
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-15T03:46:00Z'
labels:
  - performance
  - startup
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-47433 moved the start-up speech-stack diagnostic to a worker thread and did not keep it: on top of PR 4213 the first frame and the first key did not come sooner, because the worker's package scans held the interpreter's import lock that start-up imports on the UI thread waited on. The owner asked to try the two options that task named but did not test: running the diagnostic after the start-up imports finish, and a cheaper package check. Either is kept only if it measurably moves the first frame or the first key and weakens nothing the diagnostic checks.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 What the diagnostic checks is written down before any change, and each variant records the same line with the same fields in the healthy, fallback and degraded cases
- [ ] #2 A private-profile A/B of the real app on top of PR 4213's head, at least 5 alternating runs per side on a quiet machine with the CPU each run saw, reports launch and mount to first frame and the wait and echo of keys typed at the first frame and later, for each variant against the unchanged diagnostic
- [ ] #3 A variant is kept only if it measurably moves the first frame or the first key without slowing later keys or weakening what the diagnostic checks; a kept variant is pinned by a test that fails before it
- [ ] #4 The findings, per-action wall-clock times first, with run counts, machine load and a not-verified list, are in the Implementation Notes
<!-- AC:END -->
