---
id: TASK-43610
title: A test the timeout backstop ends crash-loops under --dist loadscope, and the shard drops its unrun tests unreported
status: To Do
assignee: []
created_date: '2026-12-04 05:03'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - tests
  - ci
dependencies: []
priority: medium
references:
  - Tests/private_profile.py
  - .github/workflows/test.yml
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-41029 added a timeout backstop (`pytest_timeout_set_timer` in `Tests/private_profile.py`, registered by `Tests/conftest.py`). It ends a test that no repeated SIGALRM failure could end, at 2.5 timeouts after its first arming. It does this by naming the test, writing its stacks and calling `os._exit(1)`. Under xdist the controller reports `worker 'gwN' crashed while running '<nodeid>'` and starts a new worker.

Under `--dist loadscope` or `loadfile` that crash is not the end of it. pytest-xdist 3.8's `LoadScopeScheduling.remove_node` puts the unfinished work unit, crashed test included, back in the queue:
- A test that always hangs runs again on each replacement worker until `--max-worker-restart` is used up.
- Then `maximum crashed workers reached` shuts the session down. Every test not yet run in the shard is dropped without a report, not only those in that scope.
- Crash reports do not count toward `--maxfail`.

Both release-qualification lanes run this way (`.github/workflows/test.yml:133,271`: `-n auto --dist loadscope --max-worker-restart=3`; core `--timeout=300`, UI `--timeout=180` in a 45 min job). So one deterministic hang costs 4 × 2.5 T, about 30 min in the UI lane, and then hides the rest of the shard.

Evidence:
- TASK-41029's first review, run `rvft-b3` (`-n 2 --dist loadscope --max-worker-restart=2`): the same swallow-forever test crashed 3 times, then `maximum crashed workers reached: 2`. Its same-scope sibling `test_after` never ran and is absent from JUnit.
- TASK-41029's `D-fix-r1` (`--dist loadfile`): `test_mounted_stop_button_cancels_pending_stop_proposal[size0-False]` was backstopped on gw0 and again on gw4.
- With `-n 4` (load), as the light tier runs, the crashed test is not re-run and the session continues.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Under `--dist loadscope` and `loadfile`, a test the backstop ended is reported once as failed by name and is not run again
- [ ] #2 After a backstop crash, every test of the shard that has not run is either run or reported; none is missing from the JUnit report
- [ ] #3 A pin reproduces the case with a deliberately hanging test at `-n 2 --dist loadscope`, red before the change and green after
<!-- AC:END -->
