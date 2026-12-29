---
id: TASK-50464
title: 'Console: a prompt mix-in leads the text personal context is chosen by'
status: To Do
assignee: []
created_date: '2026-12-26 18:30'
labels:
  - console
  - personal-context
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Personal context is chosen by the first 32 terms of the user's message as the provider receives it. A prompt mix-in placed before the message comes first in that text, so a long one can push out the user's own words. Plugin rules had the same effect and are left out since TASK-49394 (`last_user_words`).
Found by reading in the review of PR 4485; not reproduced yet, and older than that change.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Personal context is chosen by the user's own words when a mix-in is placed before the message
<!-- AC:END -->
