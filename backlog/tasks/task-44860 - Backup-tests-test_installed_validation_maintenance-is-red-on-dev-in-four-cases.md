---
id: TASK-44860
title: 'Backup tests: test_installed_validation_maintenance is red on dev in four cases'
status: To Do
assignee: []
created_date: '2026-12-03 10:15'
labels:
  - follow-up
  - tests
  - backup-recovery
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found while fixing the `opened` fixture import in `Tests/Backup_Recovery/test_sqlite_validation.py` (PR #3975), on dev 6d60c2b7b1. No PR lane runs `Tests/Backup_Recovery/test_installed_validation_maintenance.py`; only the whole-suite core tests do, so these reds go unseen.

**Four failing cases**
- `test_actual_study_quiz_core_aliases_validate_as_one_private_file[False]` and `[True]`.
- `test_actual_validation_keeps_native_writer_blocked_until_callback_retires[False-sqlite]` and `[True-sqlite]`.

**The two study-quiz cases fail first with a `TypeError`.** `_shared_case` calls `study_store.__wrapped__(root)` with one argument. Since ae24fc151e (TASK-41035), `study_store` also takes the `opened` fixture, so the call raises `TypeError: study_store() missing 1 required positional argument: 'opened'`.

**They still fail after that is fixed.** Passing a keeper fixes the `TypeError`: an `ExitStack` that closes each handle, closed in the existing `finally`. Both cases then fail later on an assertion over a child process's output. So there is a second cause behind the first.

**The two `[*-sqlite]` native-writer cases fail independently.** Their cause has not been investigated.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The four cases pass on dev, each for a cause that is identified and stated in this task (product bug or test harness)
- [ ] #2 The direct `study_store` call supplies the same close-on-every-path keeper the `opened` fixture provides
- [ ] #3 If any cause is a product bug, a test that is red before its fix pins it
<!-- AC:END -->
