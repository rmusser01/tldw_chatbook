---
id: TASK-47531
title: Personas resize sync queries the conversation panes when the compact state is unchanged
status: To Do
assignee: []
created_date: '2026-12-17 11:10'
labels:
  - testing
  - personas
  - follow-up
dependencies: []
priority: low
references:
  - tldw_chatbook/UI/Screens/personas_screen.py
  - Tests/UI/test_personas_workbench.py
---

## Description

`TestWorkbenchShell::test_resize_sync_skips_work_when_compact_state_is_unchanged` in `Tests/UI/test_personas_workbench.py` fails on dev (54d02af728, and 799a8432db before it): `PersonasScreen._sync_responsive_workbench` queries `#personas-conversation-actions` and its rows on every resize, before its early return for an unchanged compact/narrow state. The test pins that an unchanged state does no pane work. The query block arrived in 12836ce11c3 (2026-09-05) and its height fitting in ae9093a714d (2026-09-14). No lane runs this node (the workbench file is node-split in the UI census), so the red went unseen.

The block sizes the conversation action rows from the number of visible navigation buttons, which can change without a resize. Either the resize sync skips the block when nothing changed and the button-visibility changes size the rows themselves, or the test's claim is wrong for that block and the pin is narrowed to the panes the early return guards. That choice is part of this task.

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] The test passes on dev, with a stated reason for whichever side changed (the code's early return or the test's pinned selectors).
- [ ] The conversation action rows still fit their visible navigation buttons at 52, 60 and 80+ columns after a button's visibility changes without a resize.
- [ ] The node is laned (UI census) so a regression is seen by the PR gate.
<!-- AC:END -->
