---
id: TASK-83903
title: >-
  A turn started at the moment a temporary chat's save reads the chat is not
  saved
status: To Do
assignee: []
created_date: '2027-01-01 10:00'
labels:
- bug
- console
priority: medium
dependencies:
- TASK-58637
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A turn waits while a temporary chat is being saved (TASK-58637). One short gap is left. If the save reads the chat after the turn's last check and before the turn has added its rows, the turn is shown in the chat but is in neither the save nor the saved chat. After a restart its reply is gone, or its question and its reply. Forcing the save into the gap in a throwaway test showed both losses.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A save that starts between a turn's check and its first row either contains the turn or makes the turn wait, and the question and reply are there after a restart
- [ ] #2 The same holds for Continue, Regenerate and Retry response
- [ ] #3 A save that is cancelled before it starts never leaves the chat's later sends waiting
- [ ] #4 A regression test forces the save into the gap and fails without the change
<!-- AC:END -->
