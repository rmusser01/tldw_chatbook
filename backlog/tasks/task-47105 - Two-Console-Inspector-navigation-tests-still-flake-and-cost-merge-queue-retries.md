---
id: TASK-47105
title: Two Console Inspector navigation tests still flake and cost merge-queue retries
status: To Do
assignee: []
created_date: '2026-12-14 02:08'
labels:
  - flaky-test
  - console
  - ci
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-43298's notes recorded two nodes of `Tests/UI/test_console_inspector_navigation.py` failing intermittently on dev, and said neither was looked into:
- `test_outer_hint_slot_stays_but_copy_blanks_at_scroll_end`: alone, 3 of 4 runs failed on dev (`assert '' == '▼ more sections — scroll'`).
- `test_disappearing_target_recovers_next_then_previous_and_keeps_outside_focus`: alone, 2 of 4 failed on dev ("Timed out waiting for next recovery target").

Those counts are TASK-43298's, measured on Windows 10 at dev 3b7af8cd64/d7bab8ee25. They say nothing yet about macOS or Linux; the CI failure below was on Linux.

The file is in the UI fast lane, which gates the required check. On 2026-12-14 the first node failed in UI Fast Lane (15) on #4186's merge-queue run (run 49182035530, job 151298882559). #4186 does not touch the Console. The queue re-ran the check, so that one flake cost a whole CI cycle for every PR waiting behind it.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each node's failure is traced to its cause with evidence: a test race, or a product bug in the hint slot or recovery path
- [ ] #2 A product bug is fixed with a test that fails before the fix; a test race is fixed without weakening what the test asserts
- [ ] #3 Each node passes 20 of 20 alone and in the whole file, on macOS and in a CI-like Linux run
<!-- AC:END -->
