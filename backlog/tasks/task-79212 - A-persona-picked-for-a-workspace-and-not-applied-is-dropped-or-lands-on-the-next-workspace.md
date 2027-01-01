---
id: TASK-79212
title: >-
  A persona picked for a workspace and not applied is dropped, or lands on the
  next workspace
status: To Do
assignee: []
created_date: '2027-01-01 10:00'
labels:
- bug
- settings
priority: low
dependencies:
- TASK-73119
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Settings asks before it opens another workspace while text on the open card is not saved. A persona or profile that is picked on the card but not applied yet is not text, so it is dropped without a question. If the pick and the press on another workspace's row arrive in the same instant, the pick is shown as the pending choice of the workspace that opens, where applying it would change the wrong workspace.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Opening another workspace with a picked but not applied persona or profile asks first, as it does for text
- [ ] #2 A pick made on one workspace's card is never shown as the pending choice of another workspace
- [ ] #3 Regression tests cover both and fail without the change
<!-- AC:END -->
