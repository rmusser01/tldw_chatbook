---
id: TASK-47124
title: Quitting mid bulk delete leaves the remaining marked items undeleted
status: To Do
assignee: []
created_date: '2026-12-14 11:00'
labels:
  - personas
  - needs-owner-decision
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
**Needs an owner decision before any code: should quitting the app wait for a confirmed bulk delete to finish?**

TASK-47109 made a confirmed Roleplay bulk delete finish when the user switches to another screen. The worker shields its delete task and, when Personas' Unmount cancels it, waits for that task before re-raising. Quitting is different. In Textual 8.2.8 the worker is cancelled twice: first by `self.workers.cancel_all()` when the app's message loop ends (`textual/app.py`, the `finally` after `_process_messages_loop`), then again by the screen's Unmount when `_close_all` prunes the screen stack. The second cancel lands on the worker's unshielded `await deleting`, which cancels the delete task, and `asyncio.run`'s teardown would cancel a still-pending task anyway. The item whose backend call is already running in its thread still completes; the marked items after it are not deleted. Nothing is lost (an item is either deleted or still there), and dev behaves the same way, so this is not a regression. The User Guide's Deleting section (`Docs/User_Guide/roleplay-chat-dictionaries.md`) says so.

Options for the owner: leave it as documented; have quit wait (bounded) for confirmed deletes, as `confirm_navigation` already joins save owners (`UI/Persona_Modules/roleplay_draft_guard.py`); or ask at quit, as the unsaved-draft guard does.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The owner's decision on quitting mid bulk delete is recorded in this task
- [ ] #2 Quitting mid bulk delete behaves as decided, shown by a test that quits the app while a delete is held, and the User Guide's Deleting section matches
<!-- AC:END -->
