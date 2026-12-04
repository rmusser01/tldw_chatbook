---
id: TASK-43117
title: Saving the same Dreams field twice can keep the older value
status: To Do
assignee: []
created_date: '2026-11-30 03:10'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - settings
  - dreams
dependencies:
  - TASK-41049
priority: low
references:
  - tldw_chatbook/UI/Screens/settings_screen.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
If the first of two saves of the same Dreams field is blocked in its write, the second can finish first and the older value ends on file, while the pane reads saved. TASK-41049's review measured it with a held write; from the code it is older than that task. A backup pause drains the write before it captures.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The last value the user saved is the one on file, whatever order the writes finish in, shown red first
- [ ] #2 The other instant Settings saves that share the pattern are checked, and the notes list them
<!-- AC:END -->
