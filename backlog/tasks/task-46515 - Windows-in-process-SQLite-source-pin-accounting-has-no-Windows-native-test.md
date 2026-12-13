---
id: TASK-46515
title: Windows in-process SQLite source pin accounting has no Windows-native test
status: To Do
assignee: []
created_date: '2026-12-13 10:01'
labels:
  - db
  - windows
  - testing
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-45924 found that `_pin_sqlite_source`'s in-process descriptor branch (`tldw_chatbook/DB/private_sqlite.py`) is the only pin that holds a descriptor on Windows. `private_paths` reads `os` from `platform_files.os`, which is `windows_files.WindowsOS()` there, so the POSIX-guard check is true on Windows. That branch does its own accounting: partial allocation across phases, parent and traversal descriptor close uncertainty, and quarantine.

The old `Tests/DB/test_sqlite_source_pin_lifetime.py` harness drove that accounting on POSIX only, where the branch never ships, and could never run on Windows. TASK-45924 retired those nodes against the shipped POSIX helper path and added one Windows-only check that the pin holds its descriptors, `Tests/DB/test_sqlite_source_pin_lifetime.py::test_windows_pin_holds_its_descriptors_in_process`. That check has never run. Nightly Deep, the only workflow that ran `Tests/` on Windows, is disabled (`disabled_manually`; ADR-366 and the `test.yml` header), so it runs in no enabled lane, and neither do `Tests/DB/test_private_sqlite.py`'s backup and copy tests on Windows. This task owns its first Windows run. The existing Windows home for such tests is `_PRODUCT_TESTS` in `Tests/Backup_Recovery/run_platform_product.py`, which the dispatch-only backup product qualification runs (`test.yml`, job `backup-platform-windows`). No test proves the accounting on a Windows host.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 On a Windows host, a test proves each in-process pin phase that can fail keeps its already-acquired resources and is refused retirement until they are released
- [ ] #2 Parent and traversal descriptor close uncertainty on Windows keeps the pin job unretired, with a negative control
- [ ] #3 The tests, and TASK-45924's `test_windows_pin_holds_its_descriptors_in_process`, run in a Windows CI lane (for example `run_platform_product.py`'s `_PRODUCT_TESTS`), proposed as lane lines in the notes, and each has had a Windows run
<!-- AC:END -->
