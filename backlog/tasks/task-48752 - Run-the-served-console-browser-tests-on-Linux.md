---
id: TASK-48752
title: Run the served-console browser tests on Linux
status: To Do
assignee: []
created_date: 2026-12-24 22:50
updated_date: 2026-12-24 22:50
labels:
- mobile
- tests
priority: medium
references:
- Tests/Web_Server/test_mobile_served_console_browser.py
- Tests/Backup_Recovery/test_mobile_live_completion.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
11 of the 15 tests in `test_mobile_served_console_browser.py` stop on Linux before they test anything. Their setup asserts that the temporary folder is private, and Linux's `/tmp` is shared. Most of them also need Playwright, which the PR tier does not install, so a PR that changes this file cannot get a green check.

The same setup allows 180 s for each of its two steps. On a Mac at a load of about 120 the setup took 727 s, so the tests in this file and in `test_mobile_live_completion.py` fail there.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The tests in the file run on Linux in a tier that installs Playwright
- [ ] #2 A PR that changes the file can get a green check in the PR tier
- [ ] #3 The setup does not fail only because the machine is slow
<!-- AC:END -->
