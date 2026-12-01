---
id: TASK-42654
title: "Four real-profile guard tests fail under umask 0002 because the directories they and their fixture create are group-writable"
status: Done
assignee:
- '@claude'
created_date: 2026-11-28 19:37
updated_date: '2026-11-30 21:44'
labels:
- follow-up
- tests
priority: low
references:
- Tests/test_real_profile_guard.py
- tldw_chatbook/Utils/private_paths.py
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in round 29 (2026-11-28) while checking TASK-42651. Under umask `0002`, four tests in `Tests/test_real_profile_guard.py` fail. That is Ubuntu's default for regular users. The failures reproduce in an `ubuntu:24.04` container run as uid 1001, and on macOS with the umask set for the pytest process. Under umask `022` the file gives 65 passed and 2 skipped. In the container 61 of the other 63 pass and 2 are skipped, on dev 2df861ec7d and with TASK-42651's change alike. The app's refusals are correct; the tests depend on the developer's umask. There are two causes.

1. **The three `test_an_xdist_workers_session_end_refusal_fails_the_run` params** (`both-conftests`, `root-conftest-only`, `ui-rooted`).
   - The test creates `(tmp_path / "sandbox").mkdir()` and passes it to its child session as `TLDW_TEST_CONFIG_ROOT`. Under umask 0002 that directory is 0775.
   - The child refuses to start: "Chatbook cannot start: its private storage location is not secure on this machine". The cause is `shared_writable_parent`, from the ancestor walk in `Utils/private_paths.py`.
2. **`test_the_incidents_own_dir_fd_writer_cannot_replace_the_profile_file`.**
   - It runs in-process and has no sandbox. The shared `fake_profile` fixture creates `home/.config/tldw_cli/sub` with `mkdir(parents=True)`, so the whole chain is 0775.
   - `ChatScreen._save_sidebar_state` then fails with `PrivatePathError` before the guarded replace, the guard records nothing, and the test's `_take_about` assertion sees `[]`.

`Path.mkdir(parents=True, mode=0o700)` applies the mode to the leaf only; parents get the default permissions. So each ancestor has to be created private explicitly. This is the trap in the lesson "Private test parents must be private too" (TASK-32560/TASK-32561). A test-wide umask change would be riskier, because the umask is process-wide and these tests run late writer threads.

**CI status:**
- No PR lane runs the file. `test.yml`'s core shards (`pytest Tests --ignore=Tests/UI`, called by release qualification and publish) collect it.
- No CI log has reached these four nodes yet:
  - in release candidate qualification run 44955437105 their shards stopped at `--maxfail=1` first;
  - its other runs (the 2026-10-03 direct runs and the 2026-11-19 publish runs on `main`) tested commits without the file; it reached dev on 2026-10-03 (#2976; 4f6718c7ba).
- The hosted runners' umask is not verified.
- The three child sessions run `pytest -n 2`, so a lane for this file must install pytest-xdist. No PR job in `derived-artifacts.yml` installs it today, so AC #3 needs a PR job's install line changed (or a new job).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The four tests pass under umask `0002` with every assertion kept, because every directory the tests and the `fake_profile` fixture create is created private (each ancestor explicitly), not by changing the process umask
- [x] #2 A test builds those directories under a forced umask `0002` (in a child process, or with the umask set and restored around the setup only) and checks none is group- or world-writable; it fails on the unfixed tree
- [x] #3 The file runs in a PR lane that installs pytest-xdist
<!-- AC:END -->

## Implementation Plan

1. Reproduce: the file under a forced umask 0o002 (set inside the pytest process, so the wrapper's own dirs stay private).
2. One helper in the test file creates each directory below a private base at 0o700, ancestors included; the `fake_profile` fixture and the xdist test's sandbox use it.
3. A new test builds both layouts under umask 0o002 (set and restored around the setup only) and asserts no directory is group- or world-writable; show it red with the old `mkdir(parents=True)` body.
4. Lane the file in a PR lane that installs pytest-xdist, placed by measured time.

## Implementation Notes

Round 30 (ci stream). The four tests pass under umask 0002 with every assertion kept; the file runs in `architecture-guards`, whose install line now adds pytest-xdist.

**Cause, confirmed.** Under a forced umask 0o002 (set inside the pytest process, so the wrapper's own directories stay 0755) the file gave 4 failed, 61 passed, 2 skipped on dev a1e85a8fc9: the three `test_an_xdist_workers_session_end_refusal_fails_the_run` params and `test_the_incidents_own_dir_fd_writer_cannot_replace_the_profile_file`.

**Fix (tests only, no product code).**
- `Tests/test_real_profile_guard.py`: `_private_dirs(base, *parts)` creates each level at 0o700; the `fake_profile` fixture (`home/.config/tldw_cli/sub`) and the xdist test (`child/ui`, `sandbox`) use it. No process-wide umask change.
- With the test's directories private, `[ui-rooted]` still failed: `Tests/UI/conftest.py` created its sandbox's worker, `config` and `home` directories without a mode (`shared_writable_parent` on `sandbox/config`). They are now 0o700, as `Tests/conftest.py` already creates the same directories.
- The xdist test's child session now runs with `umask=0o002` (`subprocess.run`'s own parameter, no preexec_fn), so the conftests' directories are checked under Ubuntu's default on every machine.
- AC#2: `test_the_guard_tests_directories_stay_private_under_a_shared_umask` sets umask 0o002 around the two builders only and checks none of the seven directories is group- or world-writable.

**Red, then green.**
- The new test with the builders' old mkdir (no mode): `{'child': '0o775', ...}` (7 entries), FAILED. With the fix: passed.
- Old builders, whole file under umask 0002: 5 failed (the four and the new test). Fixed: 66 passed, 2 skipped, twice under umask 0002 and twice under 022 (`-n 2`, load 12-22).
- `Tests/UI/conftest.py` reverted alone (the child now runs under umask 0002): `[ui-rooted]` FAILED under the normal umask; restored: green.
- Covering: `Tests/UI/test_environment_isolation.py` and `Tests/CI/test_bootstrap_root_cleanup.py` 12 passed; the CI pin suites (queue-pressure, derived-artifacts, tiered, response-rules, P0 gate) 832 passed.

**Lane (AC#3).** `architecture-guards`, which already runs the network and keyring isolation guards, now installs pytest-xdist (the step itself stays serial) and runs the file after the timer-path census, before the bootstrap block: its one `bootstrap_profile` node is its second-last test. 66 passed, 2 skipped in 11.0 s serially with the step's flags at load 17. The job took 10.0-11.7 of its 20 min on the 2026-11-28..30 nightlies. Pin: `ARCHITECTURE_GUARD_TARGETS` and the install-line assertion in `Tests/CI/test_ci_queue_pressure_contract.py`.

