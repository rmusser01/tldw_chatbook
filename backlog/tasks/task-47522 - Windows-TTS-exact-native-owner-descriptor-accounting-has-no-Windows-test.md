---
id: TASK-47522
title: Windows TTS exact native owner's descriptor accounting has no Windows test
status: To Do
assignee: []
created_date: '2026-12-15 06:57'
labels:
  - tts
  - windows
  - testing
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found during TASK-47503. On Windows, `profile_schema.open_exact_current_profile_store` builds `_NativeExactCurrentProfileConnection` (`private_paths._WINDOWS_PLATFORM`). That owner holds the store's parent, main, WAL and SHM descriptors and an evidence connection in-process. It keeps its own accounting: `leases`, `native_descriptors`, `attempted_descriptors`, `attempted_connections` and `pending`. Off Windows the `tts_exact_current` helper holds those resources instead, and this process keeps only the live handle, one parent descriptor and one storage lease.

TASK-47503 retired 10 nodes of `Tests/TTS/test_profile_exact_native_maintenance.py` that drove the Windows owner's attributes on POSIX, where they never exist:
- `test_exact_native_close_is_never_replayed[*-main|wal|shm|evidence]` (8);
- `test_exact_unreturned_allocation_survives_later_results[main|optional_wal]` (2).

Their harness (a `SimpleNamespace` copy of `os`, and `_probe`) was never run on Windows, and no enabled lane runs `Tests/` on Windows (TASK-45924's notes: Nightly Deep is `disabled_manually`). So no test proves on a Windows host that this owner never replays an uncertain descriptor or connection close, or that an unreturned allocation survives later results.

TASK-46515 covers only the in-process SQLite source pin (`_pin_sqlite_source`), not this owner.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 On a Windows host, a test proves that an uncertain close of each of the Windows exact owner's descriptors (parent, main, WAL, SHM) and of its evidence connection is never replayed, and that the owner keeps native exclusion
- [ ] #2 On a Windows host, an unreturned main or optional-WAL allocation keeps the store excluded from independent maintenance after later results
- [ ] #3 Each test has a negative control and a Windows lane home is proposed (for example `Tests/Backup_Recovery/run_platform_product.py`'s `_PRODUCT_TESTS`), with one Windows run recorded
<!-- AC:END -->
