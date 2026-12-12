---
id: TASK-45990
title: Private SQLite helper closes without a reply under parallel test load
status: To Do
assignee: []
created_date: '2026-12-11 22:12'
labels:
  - sqlite
  - tests
  - flaky
  - follow-up
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Under parallel test load, opening a `SubscriptionsDB` connection sometimes raises `HelperUnavailableError: private_sqlite_helper_unavailable`. The error comes from `HelperLease._exchange` in `DB/private_sqlite_process.py`. The shared helper closed its output without replying (`read_frame_from` returned `None`, line 553). It was not a timeout, which raises `HelperTimeoutError` instead. The same message is raised from 17 sites in that module; every captured traceback with a location (7 of them, from two 12-11 runs) names line 553.

TASK-45545 found this while working on `Tests/Watchlists/test_startup_reconcile_scheduler_race.py::test_the_sweep_still_fails_a_run_the_previous_process_stranded`. That test failed once in four whole-directory runs.

A probe on macOS ran the test 64 times at -n 10, load 31-39, and 6 runs failed, all from this error:
- **2 timeouts.** The scheduled check failed before reaching its fetch, so the test waited out its 20 s. The watchlist handler classifies an unknown exception as `connection_failure`, so the scheduler log names only that category.
- **4 `KeyError('runs')`.** The startup reconcile's runs sweep raised, logged a warning and skipped, so the result had no `runs` count.

The same error appeared 5 times in one `-n 6` run of three Watchlists files at load about 30.

Since TASK-43480, one reused helper prepares every ordinary POSIX connection. Why it closes early under load is not known.

A lead to check first: on 12-11 between about 21:59 and 22:35Z, macOS refused some reads under `~/Documents` (the venv included) in short bursts. In a run during that window, three tests failed with this error and a fourth with a plain `PermissionError` at import; rerun once the burst had passed, all 58 passed. The helper is a fresh Python process that imports from the venv, so a refused read at its start would make it exit without replying. Whether the earlier failures (the 64-run probe) also fell in denial bursts is not known; the helper's stderr at exit would show it.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Why the helper closes without a reply under load is established from captured evidence (its exit status, signal or stderr at that moment)
- [ ] #2 Opening a connection under that load no longer fails with private_sqlite_helper_unavailable, shown by repeated runs of the scheduler race test at -n 10 under load
<!-- AC:END -->
