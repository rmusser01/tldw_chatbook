---
id: TASK-47532
title: Console bounded section treats a pruning focus target as live
status: To Do
assignee: []
created_date: '2026-12-17 11:20'
labels:
  - console
  - focus
  - follow-up
dependencies: []
priority: low
references:
  - tldw_chatbook/Widgets/Console/console_bounded_section.py
  - tldw_chatbook/UI/Console_Modules/right_rail.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-47105 found that Textual moves focus off a removed widget as soon as its pruning starts, while the widget stays mounted and attached until its message loop exits. The Inspector rail's recovery now treats a pruning target as removed. `ConsoleBoundedSection._recover_removed_focus_target` still decides liveness with `is_mounted` and ancestry alone. In that window it takes the live branch, which has two shapes. If Textual's fallback lands outside the section's viewport, it clears its remembered target and returns. If the fallback lands inside the same viewport, it keeps the stale target and returns, and its own `on_descendant_focus` then overwrites the target with the fallback. Neither shape raises the focus-recovery notice, so a section whose focused control is removed can lose focus to Textual's fallback without the recovery the section promises. A test should cover both shapes. No failure has been observed yet; the rail fix covered the one that was.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 When a bounded section's focused control is removed and the section's own reconcile (`_recover_removed_focus_target`) runs while the control is still pruning, the section raises its focus-recovery notice as for a detached control instead of taking the live branch
- [ ] #2 Pilot tests for both shapes (Textual's fallback outside and inside the section's viewport) hold the removed control's message-loop exit until the section has reacted (as TASK-47105's rail test does), fail before the fix and pass after
- [ ] #3 The new tests are laned in the UI census
<!-- AC:END -->
