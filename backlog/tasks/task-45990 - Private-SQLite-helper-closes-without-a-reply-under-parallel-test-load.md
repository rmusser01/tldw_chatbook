---
id: TASK-45990
title: Private SQLite helper closes without a reply under parallel test load
status: Done
assignee:
  - '@claude'
created_date: '2026-12-11 22:12'
updated_date: '2026-12-12 08:42'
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
- [x] #1 Why the helper closes without a reply under load is established from captured evidence (its exit status, signal or stderr at that moment)
- [x] #2 Opening a connection under that load no longer fails with private_sqlite_helper_unavailable, shown by repeated runs of the scheduler race test at -n 10 under load
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Capture the evidence first. Under pytest every prepare starts its own one-shot helper (the shared helper is off while `PYTEST_CURRENT_TEST` is set), so line 553 is a one-shot helper that ended before its first reply byte. Its stderr goes to DEVNULL and every entry failure exits 1 silently, so a temporary, uncommitted probe records, for each such helper, its exit status, its stderr, and which no-reply path it took. Run Tests/Watchlists and the scheduler race test under load with it.
2. Fix the cause the evidence names, where it lives.
3. Decide from step 1 whether the swallowed exit reason needs a permanent, private-safe diagnostic.
4. Prove AC #2 with repeated -n 10 runs of the scheduler race test under load.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Cause (AC #1).** Under pytest every preparation starts its own helper: the shared helper is off while `PYTEST_CURRENT_TEST` is set. So line 553 is a one-shot helper ending before its first reply byte. It is not a timeout: when the parent's budget runs out first, the parent raises `HelperTimeoutError`. A temporary, uncommitted probe captured what DEVNULL and the entry's silent `exit 1` had hidden: each helper's stderr went to a file, the entry printed the traceback it swallows, `run()` logged its no-reply exits, and the parent recorded the exit status.
- **Before the fix:** 26,445 helper spawns over four runs (whole Tests/Watchlists at -n 6, and the scheduler race test 64 and 512 times at -n 10), at load 18 to 29.
- **The 15 failures:** 15 helpers ended without a reply. All 15 exited 1 from their bootstrap import: `No module named 'tldw_chatbook.DB.private_sqlite_helper'`, or `cannot import name 'private_paths' from 'tldw_chatbook.Utils'`. No other no-reply path fired.
- **The refusals:** in 7 of the 9 helpers checked, the helper's own `listdir` of `DB` and `Utils` returned `PermissionError(1, 'Operation not permitted')` at that moment.
- **Burst length:** a sampler read the package folder every 5 ms for 10 minutes. It saw 3 refusal bursts of 6 to 15 ms, all EPERM. One of them, at 05:18:20.855, matched two helper failures 15 ms later.
- **Why so short a burst kills a helper:** CPython's `FileFinder` treats a `PermissionError` from `listdir` as an empty folder and caches that until the folder's mtime changes or `importlib.invalidate_caches()` runs. A 10 ms refusal therefore fails the import, and every later import in that process.

**Fix.** The entry imports its serving loop through `_import_run()`. After a failed attempt (`ImportError` or `OSError`), it drops the cached listings by clearing `sys.path_importer_cache` and retries, pausing 0.05, 0.1, 0.2, 0.4 and 0.8 s, for 1.55 s at most. It does this before it reads its request, and the parent's five-second budget bounds the whole wait. If the last attempt still fails, the helper ends as before. The shared helper uses the same entry, so the app benefits too. The protocol, the parent and ADR-125's fallback rules are unchanged.

The review caught the first version calling `importlib.invalidate_caches()` instead. In Python 3.12 that call imports `importlib.metadata`, which loads `tempfile` and about 110 other modules the read helper must not load (`test_read_helper_does_not_load_atomic_write_dependencies` pins `tempfile`). Because the import ran inside the `except` clause, an import failure there would also have ended the retries. `sys.path_importer_cache.clear()` imports nothing.

**Cost under a lasting refusal or a broken install.** When the bootstrap import cannot succeed at all, for example while `~/Documents` access is lost or a DB/Utils leaf is missing, each connect now takes about 1.6 s to be refused by a one-shot helper. A shared attempt plus its fallback takes about 3.2 s, instead of about 50 ms. The shared helper's lock or a transient slot is held throughout, so queued connects can come back as `HelperTimeoutError` rather than `HelperUnavailableError`. All of this stays within ADR-125's single five-second budget.

**Tests.** Two new tests in `Tests/DB/test_private_sqlite_helper_launch.py` launch the real entry with its first listing of `tldw_chatbook/DB` refused through `posix.listdir`. The child also refuses `tempfile`, so the retry path keeps the read helper's import rule. With `importlib.invalidate_caches()` back in place, the first test fails.
- A single refusal: the helper still answers `close` with `ok`. On origin/dev's entry this fails, with reply `None`.
- Refusals throughout: the helper ends without a reply, with exit 1, in under 5 s.

**AC #2.** The fix and the probe ran together for two rounds of whole Tests/Watchlists at -n 6 alongside the race test 512 times at -n 10, at load 26 to 47:
- 32,962 helper spawns.
- 10 imports were refused, and each succeeded on its first retry.
- No helper ended without a reply.
- The race test passed 1024 of 1024. Before the fix it failed 3 of 512.

**Not covered.** The TTS proof's lazy imports (`private_sqlite_helper.py`, inside `run()`) are not retried. A refused read there makes the helper reply `helper_unavailable`, a clean refusal, and that path is rare.

**Seen alongside.** Five Tests/Watchlists tests failed for reasons that have nothing to do with the helper, at load 18 to 47. They are filed as TASK-46080.

**Regression check.**
- **Scope:** every private SQLite test file in Tests/DB plus Tests/Backup_Recovery, with the fix: 8,419 tests, of which 274 failed and 66 errored (94 of them read refusals).
- **Comparison:** the 340 failed nodes were rerun side by side on dev's own code (a detached worktree at 3a9adfec6a) and on the fix. dev had 119 failed and 15 errors; the fix had 118 and 15.
- **Differences:** three nodes failed only on the fix. Each was rerun 4 times on both trees with identical results (two fail every time on both, one passes every time on both).
- **The rest is dev's own:** these Backup_Recovery reds are dev's on this machine.
- **Packaging:** `Tests/Packaging/test_private_sqlite_helper_distribution.py` fails the same 13 tests on dev, filed as TASK-46110. Its missing-leaf case still passes and is unaffected. It deletes `TTS/profile_validation.py`, which `run()` imports lazily, so the helper still answers `helper_unavailable` at once. Only a missing bootstrap leaf (DB/Utils) takes the 1.55 s retry path, and the refused-throughout launch test is its closest check.
<!-- SECTION:NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The helper's silent exits were macOS refusing reads under `~/Documents` for 6 to 15 ms. CPython's import system cached each refused listing of the package folder as empty, so one refusal failed the helper's bootstrap import. The entry now clears `sys.path_importer_cache` and retries that import, for 1.55 s at most, before it reads its request. Under the same load afterwards, 32,962 spawns lost no helper, and the scheduler race test passed 1024 of 1024. Two launch tests pin the fix, and the helper's import rule on the retry path. The local review's seven findings are fixed. Follow-ups: TASK-46080 (five Watchlists races at load 18 to 47) and TASK-46110 (the stale distribution audit).
<!-- SECTION:FINAL_SUMMARY:END -->
