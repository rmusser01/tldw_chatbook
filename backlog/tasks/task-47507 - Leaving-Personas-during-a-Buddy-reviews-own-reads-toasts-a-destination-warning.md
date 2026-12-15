---
id: TASK-47507
title: Leaving Personas during a Buddy review's own reads toasts a destination warning
status: To Do
assignee: []
created_date: '2026-12-14 16:40'
labels:
  - personas
  - ui
  - bug
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by reading during TASK-47123 (not reproduced). `UI/Persona_Modules/buddy_conversion._review_buddy_character` re-checks `current()` after each of its own awaits (the archive or saved-Buddy read, the mapping suggestion, `snapshot.is_current`). Since TASK-47109, `destination_current()` refuses a Personas screen that is being removed (`_pruning`/`_closing`), so a user who leaves Personas while one of those reads runs gets "Buddy or destination changed. Start a fresh review." for a review they walked away from. TASK-47123 made the Import picker's Buddy route quiet when the user leaves before the review starts (`capture_buddy_import_guard` and `_route_roleplay_import`); the review's own checks still speak. Same family: a leave abandons the work silently, as New > Actor Pack's checks do.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Leaving Personas while a Buddy review reads its archive or saved Buddy ends with no toast, no review dialog and the app running, shown by a removal-window test that fails on dev
- [ ] #2 A destination that really changed while the user stays still gets its warning
<!-- AC:END -->
