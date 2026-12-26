---
id: TASK-50118
title: Console pressing Enter in the chat switcher while its list reloads can do nothing
status: To Do
assignee: []
created_date: '2026-12-26 18:05'
labels:
  - console
  - bug
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
When Enter is pressed in the chat switcher while its list is reloading, the switcher refreshes the list before it opens the selected chat. If another reload overtakes that refresh, the Enter is dropped: no chat opens and no message appears. A slow computer makes this more likely. It was found through a test that hung (see TASK-49460); it has not been reproduced by hand in the app.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Enter pressed during a reload opens the selected chat once the list settles, or says why it did not
- [ ] #2 Enter does not open a different chat from the one selected when it was pressed
- [ ] #3 Changing the search text, switching the view or closing the switcher after pressing Enter cancels that Enter
- [ ] #4 A test overtakes the refresh that Enter starts and covers the outcome
<!-- AC:END -->
