---
id: TASK-43702
title: >-
  Meetings keep a managed speech model resident after the meeting, so Lab
  Delete is refused until restart
status: To Do
assignee: []
created_date: '2026-11-30 13:24'
labels:
  - stt
  - meetings
  - model-artifacts
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Follow-up from TASK-33621.110.1 review round 2 (2026-11-30). Meetings keep one transcription service for the app's lifetime (`Audio/meeting_owner.py`, `_default_facade_factory` and `self._facade`) and never clean it up. With a managed parakeet-mlx model, that service keeps the model and its artifact lease resident after the meeting ends, so Lab > Models Delete... stays refused until the app restarts or a Backup drops the idle model. Console dictation releases its model when each press ends; Meetings should release theirs at a comparable boundary without slowing the next meeting's start more than necessary.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 After a meeting ends, the managed speech model it used is released at a defined boundary, so Lab > Models Delete... succeeds without a restart or a Backup
- [ ] #2 The next meeting loads the model from the managed store again without contacting the Hugging Face hub
- [ ] #3 A test drives a real meeting start and stop with an installed pinned parakeet-mlx model, asserts its artifact lease is held during the meeting, and asserts it is released after stop
- [ ] #4 A meeting started after a pin is installed uses the managed copy even if an earlier meeting in the same session loaded the library download (today the resident library copy is reused until restart)
<!-- AC:END -->
