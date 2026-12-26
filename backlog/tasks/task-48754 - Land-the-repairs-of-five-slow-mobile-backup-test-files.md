---
id: TASK-48754
title: Land the repairs of five slow mobile backup test files
status: In Progress
assignee: []
created_date: 2026-12-24 23:45
updated_date: 2026-12-26 06:20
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
- `test_mobile_live_completion.py`: its setup refuses Linux's shared `/tmp`. It has not passed on Linux yet.

CI times on one worker: history files 14 minutes (cancelled after more than 18 on a slow machine), content settings 6.5 (10 on a slow one), admission 2 to 3.5, empty history 2 to 3.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The listed files pass on `dev`, on macOS and Linux
- [ ] #2 No CI job of the PR gets close to its 40 minutes, also on a slow machine
- [ ] #3 A test that needs more than 100 s in CI carries its own pytest limit
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Take the five files from 9d7ba69fb0 onto the current `dev`; nothing else from that branch.
2. Simulate the PR tier. History files and content settings land in the same shard, an estimated 30 minutes normally and 40 on a slow machine with live completion, so run both on two xdist workers through the existing list in `scripts/ci/run_light.py`. No cap changes and no test is skipped.
3. Let CI show the Linux result, above all for live completion.
<!-- SECTION:PLAN:END -->
