---
id: TASK-48442
title: Measure the Personas arrival gap on CI and the class flips other screens make while opening
status: To Do
assignee: []
created_date: '2026-12-23 15:10'
labels:
  - performance
  - ui
  - tests
dependencies:
  - TASK-48431
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-48431 removed one of two whole-tree style passes when a destination screen opens. Two things were left open. The longest event-loop gap while Personas opens has not been measured on a CI runner since the fix, so its test still allows 0.45 s. And a screen that flips a class on itself while opening still restyles its whole tree: Schedules does this with `schedules-workbench-compact`, and the writing, trajectory, watchlists, workflows, settings, plugins and chunking-lab screens also set screen-level classes but were not checked.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The longest arrival gap on Personas is recorded from several CI runs
- [ ] #2 The arrival test's limit is lowered to fit those numbers, or the notes say why it stays
- [ ] #3 Each listed screen is checked for whole-tree style passes caused by its own class flips while opening, and avoidable ones are removed or given a task
<!-- AC:END -->
