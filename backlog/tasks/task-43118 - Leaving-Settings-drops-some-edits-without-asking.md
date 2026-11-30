---
id: TASK-43118
title: Leaving Settings drops some edits without asking
status: In Progress
assignee: ['@claude']
created_date: '2026-11-30 03:10'
updated_date: '2026-11-30 06:15'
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

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Measure at base, in the real app, whether each of the five edits (Dreams form, agent definition, workspace forms and picks, Exchange capture, a colour the Theme editor refuses) survives a category switch and back, and Settings -> Home -> Settings. Ask on a screen switch only for those it drops.
2. Red tests in a new `Tests/UI/test_settings_leave_asks.py` (lane entry needed): each edit x quit, category switch and screen switch where it drops; never asked when pristine, saved, reverted, typed back or only a filter changed; a dialog already open, quit pressed twice, Ctrl+Q while a save is in flight, Escape (Stay) and a vanished prompt end in a defined state.
3. `UI/Settings_Modules/settings_quit_guard.py`: one function names what the showing pane holds that no draft keeps, read through TASK-41049's pane check in `unsaved_state.py`, so the guard and the backup check agree; an unknown answer is asked about as unsaved. The quit prompt names it beside the drafts. A category switch and a screen switch ask through one leave question: `ConfirmationDialog` (Stay, the default, and Discard) for four of them, and Theme's existing `ThemeLeaveModal` for the editor, without Save while a colour is refused (its Save cannot keep that colour). A Dreams save in flight is waited for first, as the snapshot save is.
4. `UI/Screens/settings_screen.py`: the Theme leave path (`_select_category`, its worker, `confirm_navigation`) serves all five; its flags become `_category_leave_*`. Raise the size row by the change's own lines with a dated comment.
5. User Guide Settings page; covering tests, serial `Tests/Architecture`, preflight, ruff gates, markup check; live check through `vfa.sh` for each edit, by category switch and by quit.
<!-- SECTION:PLAN:END -->
