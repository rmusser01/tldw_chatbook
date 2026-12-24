---
id: TASK-48754
title: Land the repairs of five slow mobile backup test files
status: To Do
assignee: []
created_date: 2026-12-24 23:45
updated_date: 2026-12-24 23:45
labels:
- backup
- mobile
- tests
priority: high
references:
- Tests/Backup_Recovery/test_mobile_history_files.py
- Tests/Backup_Recovery/test_mobile_content_settings.py
- Tests/Backup_Recovery/test_mobile_empty_history.py
- Tests/Backup_Recovery/test_mobile_consolidation_admission.py
- Tests/Backup_Recovery/test_mobile_live_completion.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
These files have tests that fail on `dev`. The repairs are written and reviewed in commit 9d7ba69fb0, kept on the branch `fix/task-48754-slow-mobile-test-repairs`. Take only these five files from it: the rest of the branch is older than what TASK-48504 merged. They were left out because the PR tier runs every changed test file and one job went over its 40 minutes.

Causes:

- `test_mobile_history_files.py`: accepts only `/private/var` as the macOS system alias.
- `test_mobile_content_settings.py`, `test_mobile_empty_history.py`: stand-ins do not follow a moved function and a new `_config_bytes` argument.
- `test_mobile_consolidation_admission.py`: waits 10 s for a worker that first builds two profiles.
- `test_mobile_live_completion.py`: its setup refuses Linux's shared `/tmp`. With the repair it gets past that check; it has not passed on Linux yet.

CI times on a normal machine: history files 14 minutes, content settings 6.5, admission 3.5, empty history 3. On a slow one they were 1.5 times longer.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The listed files pass on `dev`, on macOS and Linux
- [ ] #2 No CI job of the PR gets close to its 40 minutes, also on a slow machine
- [ ] #3 A test that needs more than 100 s in CI carries its own pytest limit
<!-- AC:END -->
