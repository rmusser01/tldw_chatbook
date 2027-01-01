---
id: TASK-62619
title: 'Tests that watch who closes a folder handle still expect the close in the function that opened it'
status: To Do
assignee: []
created_date: '2026-12-30 08:45'
labels:
  - backup-recovery
  - dev-red
dependencies: []
references:
  - TASK-46190
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found on 2026-12-30 by running every backup test file that no workflow names (table: `backlog/docs/backup-tests-without-a-job-2026-12-30.md`, dev 0dd8cc6063).

**Side: the tests.** The handles are closed, in the same place in the sequence, by a small helper.

**Evidence.** Six cases in two files fail. All five cases of `Tests/Backup_Recovery/test_config_companion_r4_affected.py` fail with `AssertionError: assert (not ['AssertionError', 'AssertionError'])`. The failing assertions sit in the tests' own observer (`sys.setprofile`): it accepts an `os.close` only when the calling frame is the generator frame of `native_files.pinned_directory` itself.

**Cause.** 40dc6c053a ([PR 3345](https://github.com/rmusser01/tldw_chatbook/pull/3345), on dev since 2026-12-24) lets `pinned_directory` close through the helper `_close_owned(fd, custody)`. For a handle without a custody scope the helper calls `os.close(fd)` at once, but from its own frame, so the observer never marks the row as closed.

The same commit moved the close of the registry lock: `Admission._lock` in `admission.py` now closes through `_close_registration`. Without a custody scope that helper calls `os.close` itself, with one it calls `_close_owned`. The observer in `Tests/Backup_Recovery/test_config_companion_post_reuse_drift.py` watches both. Its case `test_engaged_missing_source_change_after_true_reuse_keeps_fresh_error` fails for that reason, and so does `test_restored_post_reuse_reader_cannot_republish_custom_fresh_result`, which borrows that observer.

**Proof.** With `os.close` put back into the frames of `pinned_directory` and `_lock`, for one run and only in memory, all six cases pass. Unchanged, all six fail, also alone.

**A trap for the repair.** `generation_witnesses.py` records its reader functions when it is imported. A probe that changes `pinned_directory` after that import turns the reuse of evidence off, and the same tests then fail with `assert [] == [True]`. Change it before the tests are collected.

**Direction:** the observer accepts a close whose caller is the opening frame, directly or through `_close_owned` and `_close_registration`.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The named cases pass on dev
- [ ] #2 With a planted fault that leaves the handle open, or that closes another handle, they fail
<!-- AC:END -->
