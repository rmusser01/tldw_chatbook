---
id: TASK-43108
title: A created study deck or quiz toasts its title twice
status: To Do
assignee: []
created_date: '2026-11-29 19:05'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - study
  - ux
dependencies: []
priority: low
references:
  - tldw_chatbook/Study_Interop/local_study_service.py
  - tldw_chatbook/Study_Interop/local_quiz_service.py
  - tldw_chatbook/Notifications/notification_dispatch_service.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Creating a local study deck toasts "Local study deck created: Local study deck created: Biology", and creating a quiz does the same. The notification's message repeats its title, and the toast puts the title in front of the message. Found by the review of TASK-41051; the copy is older than that task.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Creating a deck and creating a quiz each toast their title once, shown red first
- [ ] #2 The stored notification still reads well on its own in the notifications list
- [ ] #3 The notes say whether any other notification repeats its title in its message
<!-- AC:END -->
