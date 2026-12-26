---
id: TASK-49620
title: 'Console: a manual plugin rule shows a wrong @-references notice'
status: To Do
assignee: []
created_date: '2026-12-26 05:20'
labels:
  - console
  - plugins
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A message that names a manual plugin rule (`@plugin:rule`) in a chat with no project folder is answered, but the Console also shows "@-references: REFUSED" with "no allowed workspace roots". The rule is read as a file reference too, so the user is told that something was refused when the rule was used. Seen in the real app on 2026-12-25, while checking TASK-49395. It is older than that change.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A message that names a manual plugin rule shows no @-references notice about that rule
- [ ] #2 A file reference that is refused still shows the notice, also in a message that names a rule
<!-- AC:END -->
