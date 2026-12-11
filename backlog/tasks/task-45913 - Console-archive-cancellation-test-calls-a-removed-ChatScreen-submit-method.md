---
id: TASK-45913
title: Console archive cancellation test calls a removed ChatScreen submit method
status: To Do
assignee: []
created_date: '2026-12-11 12:23'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - tests
dependencies: []
priority: low
references:
  - Tests/UI/test_console_archive_cancellation.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found while fixing TASK-43105 (dev 2bb0e6277d, 2026-12-11). `Tests/UI/test_console_archive_cancellation.py:50` calls `ChatScreen._submit_console_native_draft_observed`, which no module under `tldw_chatbook/` defines any more. It is the same drift TASK-43105 fixed in `test_console_terminal_lifetime.py`: the screen's private submit coroutines were removed in 2026-09, and sends now go through the composer. The test cannot exercise archive cancellation as written.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The test sends through the composer (or another live public route) and checks the same archive-cancellation behaviour it was written for
- [ ] #2 Every node of the file passes, and a negative control shows the test still fails when the cancellation it checks is broken
- [ ] #3 The file runs on a pull-request lane, or the task notes say why not
<!-- AC:END -->
