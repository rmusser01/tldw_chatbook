---
id: TASK-47538
title: Chunking Lab render can reset a field before its change is handled
status: To Do
assignee: []
created_date: '2026-12-17 14:10'
labels:
  - bug
  - chunking
  - ui
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found while fixing TASK-47537 (2026-12-17, by reading the code; not reproduced). The Lab's render resets the configure fields (`Input`s and the method `Select`) to the draft whenever no edit is queued. A field change that has been posted but not yet handled is not queued, so a render in that window shows the old value again. The posted change still carries the new value, so on its own nothing is lost. But a keystroke typed before the next render builds on the reset text: type "a" then "b", and if a render lands between them the field ends as "b", not "ab".

TASK-47537 closed the same window for the JSON editor with a revision count. The fields need an equivalent, or a reason they don't.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A keystroke in a Lab configure field is never lost to a render that runs before the previous keystroke's change is handled, or the window is shown to be unreachable.
- [ ] #2 A test that holds a field's change in the queue across a render pins the outcome.
<!-- AC:END -->
