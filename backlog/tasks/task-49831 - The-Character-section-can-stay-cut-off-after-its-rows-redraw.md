---
id: TASK-49831
title: The Character section can stay cut off after its rows redraw
status: To Do
assignee: []
created_date: '2026-12-26 13:20'
updated_date: '2026-12-26 13:20'
labels:
  - console
  - layout
priority: medium
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
When a search or a refresh changes the chats listed in the Console's open Character section, the section can keep its old height. The new rows are then cut off: no result is in view, no hint says there is more, and the section cannot take focus to scroll. It stays that way until something else asks the rail to measure again, such as a resize, a section toggle or another update.

The rail measures the section once per update (`ConsoleLeftRail.sync_character_context`), but the browser mounts its new rows in a separate task. When the measurement runs first, nothing asks for another.

Found while fixing flaky tests in PR 4403. Without the tests' own requests for another measurement, 8 of 24 cases were still unmeasured after 3 seconds, and 2 of 5 were after 10 seconds. `results_fit` and `_avatar_fit_settled` in `Tests/UI/test_console_character_avatar.py` ask again and cite this task.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 After a search result or a refresh redraws the open Character section, its height matches its new rows without any other layout
- [ ] #2 The size test sees its search results fit without asking the rail for another measurement, and fails without the fix
<!-- AC:END -->
