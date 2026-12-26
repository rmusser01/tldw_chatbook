---
id: TASK-49430
title: Keep an automation running after its schedule advance fails once
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-26 00:45'
labels:
  - scheduling
  - bug
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
When a scheduled automation is dispatched, its run row is inserted before the schedule is advanced. If that advance fails once (for example a locked database), or the app stops in between, the automation keeps its past run time. Every later dispatch then finds the existing run for the same slot and stops there, so the automation never runs on schedule again until the user edits it, and nothing tells them.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria

<!-- AC:BEGIN -->
- [ ] #1 After one failed schedule advance, the next dispatch of the same slot moves the automation to its next run time
- [ ] #2 That dispatch does not execute the slot or add a second run for it, and the following slot runs normally
- [ ] #3 A stale queued copy of an automation does not overwrite the next run time of one that has since advanced or been edited
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce with a test that fails the advance once and dispatches the same slot again.
2. Finish the missed advance where the duplicate slot is detected, only while the stored row still has that slot and version.
3. Cover the stale-row cases, run the scheduling suite and preflight.
<!-- SECTION:PLAN:END -->
