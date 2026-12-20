---
id: TASK-47533
title: Console Context rail misses a removal when focus moves before the removed control detaches
status: To Do
assignee: []
created_date: '2026-12-17 12:40'
labels:
  - console
  - focus
  - follow-up
dependencies: []
priority: low
references:
  - tldw_chatbook/UI/Console_Modules/left_rail.py
  - tldw_chatbook/UI/Console_Modules/right_rail.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-47105 found that Textual moves focus off a removed widget as soon as its pruning starts, while the widget stays attached until its own message loop exits. The Inspector rail now treats a pruning focus target as removed (`ConsoleInspectorRail._is_removed`). The Context rail's `on_descendant_focus` (`left_rail.py`, `removed_target_snapshot`) still decides with `not previous_target.is_attached`. When the replacement focus arrives in that window, it sees no removal: it schedules no recovery, records Textual's fallback control as the section's focus, and leaves focus there instead of on the next control. Found by TASK-47105's round-2 review; no failure has been observed in the Context rail yet.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 When a focused Context rail control is removed and the replacement focus reaches the rail while the control is still pruning, focus recovers to the same control as for a detached one
- [ ] #2 A Pilot test holds the removed control's message-loop exit until the rail has reacted, fails before the fix and passes after
- [ ] #3 The new test is laned in the UI census
<!-- AC:END -->
