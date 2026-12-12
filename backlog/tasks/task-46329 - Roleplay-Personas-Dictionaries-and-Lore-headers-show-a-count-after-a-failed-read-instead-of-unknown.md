---
id: TASK-46329
title: Roleplay Personas, Dictionaries and Lore headers show a count after a failed read instead of unknown
status: To Do
assignee: []
created_date: '2026-12-12 11:03'
labels:
  - roleplay
  - ui
  - bug
  - follow-up
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-39101 (PR #4132) stops the Roleplay header saying "Characters ... · 0" when the Characters read fails: it shows "(?)", the marker the list title already uses. The other three modes still give a count in the header after a failed read, while their own list titles already say "(?)" (`items_border_title(..., failed=...)`, `UI/Screens/personas_screen.py:4072-4077`, 4416-4422, 4585-4591).

The header text comes from `_purpose_line_text` (`personas_screen.py:4844-4864` on origin/dev 87e7233194):
- **Personas** uses `len(self._profiles)`. A failed refresh sets `_profiles` to an empty list (line 3997-4010), so the header says "· 0". `Tests/UI/test_personas_workbench.py::test_profile_save_refresh_failure_updates_purpose_line_and_recovery` pins that "· 0" (line 1540).
- **Dictionaries** uses `_dictionary_total`. A failed read leaves it unchanged (line 4403-4407), so the header shows 0 if the first read failed, or the last good count after a later failure.
- **Lore** uses `len(self._lore_books_cache)`. A failed read leaves the cache unchanged (line 4577-4578), with the same effect.

Either way, the header gives a number the app did not read, beside a list that says the read failed.

Source: local review of PR #4132 (TASK-39101), 2026-12-12.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 After a failed read, the Personas, Dictionaries and Lore headers each show the same unknown marker as the Characters header ("(?)"), never 0 or a stale count
- [ ] #2 After the next successful read, each header shows the real count again
- [ ] #3 The test pinning "· 0" after a failed profile refresh is updated, with the reason recorded
- [ ] #4 A mounted test per mode, failing its read, fails on dev and passes with the fix
<!-- AC:END -->
