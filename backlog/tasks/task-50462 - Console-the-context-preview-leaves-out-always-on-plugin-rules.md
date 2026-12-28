---
id: TASK-50462
title: 'Console: the context preview leaves out always-on plugin rules'
status: To Do
assignee: []
created_date: '2026-12-26 18:30'
labels:
  - console
  - plugins
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The context preview (`Chat/console_context_snapshot.py`) runs the skill step without a turn's frozen inputs, so it does not show an always-on plugin rule that the next send will carry, and it refuses a draft that names a manual rule. Its size estimate is short by the rules' text.
Found by reading in the review of PR 4485; not reproduced yet, and older than that change.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The preview shows and counts the plugin rules the next send carries
- [ ] #2 A draft that names a manual rule is previewed with that rule
<!-- AC:END -->
