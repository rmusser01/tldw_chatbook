---
id: TASK-43118
title: Leaving Settings drops some edits without asking
status: To Do
assignee: []
created_date: '2026-11-30 03:10'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - settings
  - ux
dependencies:
  - TASK-41049
priority: low
references:
  - tldw_chatbook/UI/Settings_Modules/unsaved_state.py
  - tldw_chatbook/UI/Settings_Modules/settings_quit_guard.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Quitting or switching category drops edits that no draft holds without asking: the Dreams model field, an agent definition, the workspace forms, Exchange capture, and a colour the Theme editor refuses. Since TASK-41049 the backup check counts them as unsaved. Whether quit and category switches should ask about them too is a product decision for the owner.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The owner's decision is recorded: which of these edits ask on quit, on a category switch, or neither
- [ ] #2 The app does what was decided, shown red first
<!-- AC:END -->
