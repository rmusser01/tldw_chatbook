---
id: TASK-49037
title: A slow private database helper start can stop the app
status: To Do
assignee: []
created_date: '2026-12-25 17:45'
labels:
  - bug
  - database
  - reliability
dependencies: []
references:
  - tldw_chatbook/DB/private_sqlite_process.py
  - tldw_chatbook/UI/Screens/scheduling/schedules_workbench.py
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found while working on TASK-49035. The app opens a private database through a helper process and gives it 5 seconds to start and answer. On a very busy machine that is not always enough, and the open then raises `HelperTimeoutError`. In at least two places nothing handles it, so one slow start ends the whole app instead of showing an error or trying again:

- the start-up worker `resume_startup` (group `research_source_association_startup`), seen once while the full app was starting;
- the Schedules page's `on_mount`, through `_refresh_owner_select`, seen once while the page was opening. That read runs on the UI thread, so a slow start also freezes the page.

Both were seen on dev b1fa51f79b with the tests held to a Mac's efficiency cores (`taskpolicy -b`) at a one-minute load of about 65 to 190. It was not seen at normal speed. TASK-45990 and TASK-46140 cover a helper that closes without a reply, not one that is slow.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A helper that starts too slowly during start-up or while the Schedules page opens does not stop the app
- [ ] #2 The user is told what could not be opened and can try again, or the app tries again itself
- [ ] #3 Other start-up workers and page openings that read a private database are checked, and the result is recorded
- [ ] #4 A test that makes the helper time out is red before the fix and green after
<!-- AC:END -->
