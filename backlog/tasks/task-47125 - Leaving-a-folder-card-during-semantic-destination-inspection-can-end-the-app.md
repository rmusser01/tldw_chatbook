---
id: TASK-47125
title: Leaving a folder card during semantic destination inspection can end the app
status: To Do
assignee: []
created_date: '2026-12-14 17:45'
labels:
  - ui
  - bug
  - textual
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found while fixing TASK-47110 (base c44b958915). In `Widgets/Settings_Widgets/project_index_binding_card.py`, Approve destination starts `_confirm_semantic` with `run_worker(..., exclusive=True)` and the default `exit_on_error=True`. The worker awaits `asyncio.to_thread(self._inspect_semantic_destination, ...)`, then on a failed or changed inspection calls `self._feedback(...)`, which queries `.project-index-feedback`. If the card is removed during that inspection (leaving the folder's Settings detail), removal drops the feedback row before Unmount cancels the worker, the lookup raises `NoMatches`, and the worker error ends the app. On a matching inspection it instead pushes the disclosure dialog for a card that is leaving. TASK-47110 guarded the card's other worker (`_launch`'s `run`) with Textual's removal state; this one was out of its scope. TASK-47112's helper-indirect scan would also list it.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A real-path test removes the card while the destination inspection is pending (Tests/UI/removal_window.py) and fails before the fix
- [ ] #2 After the fix the app keeps running, nothing paints, and no disclosure dialog opens once the card is leaving
<!-- AC:END -->
