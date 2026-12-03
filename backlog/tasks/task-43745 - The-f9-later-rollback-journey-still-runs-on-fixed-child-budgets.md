---
id: TASK-43745
title: "The f9 later-rollback journey still runs on fixed child budgets"
status: In Progress
assignee:
- '@claude'
created_date: '2026-11-30 23:42'
updated_date: '2026-12-03 22:25'
labels:
- follow-up
- backup
- tests
priority: low
references:
- Tests/Backup_Recovery/test_later_rollback_credential_ui.py
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in round 30 (TASK-41116), which re-admitted `Tests/Backup_Recovery/test_later_rollback_credential_ui.py::test_f9_later_rollback_requires_explicit_credential_review` after 3 of 3 passes with the owner-suite job's flags at load 14-17. Its review round moved it to the "Backup_Recovery recovery and first-binding suites" job. That job is nightly-only under tiered CI; it ran on pushes to dev while tiering was off. Its call took 271-287 s there.

The node still runs on fixed budgets:
- its child subprocess gets `timeout=300` (the comment says Linux measured 189 s);
- the child's script waits with fixed `asyncio.timeout(...)` values of 1-65 s, and `recovery_service.wait(..., timeout=20..120)`.

In round 15, at load ~100, it failed on the restart driver's 20 s timeout. Round 15 replaced the other owner-suite children's fixed budgets with a CPU-idleness wait (`_wait_while_busy`). The job is not required, so a red there is visible without blocking a merge.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The child's waits and the parent's subprocess timeout fail on lack of progress (CPU idleness or a measured bound), not on fixed wall-clock budgets
- [ ] #2 The node passes 3 of 3 at load 80 or more with the job's flags
<!-- AC:END -->

## Implementation Plan

1. Replace the later child's fixed `asyncio.timeout(...)` waits and `recovery_service.wait(..., timeout=...)` calls with one wait that fails only when the child's process tree stops using CPU (a hang).
2. Replace the parent's `subprocess.run(timeout=300)` with `_wait_while_busy` (round 15's helper), bounded by the test's own limit.
3. Run the node with the job's flags at the highest load reachable within the process limits.

## Implementation Notes

Round 31 (ci stream). **AC#1 done; AC#2 left open: the highest load reached was 23.9, not 80.**

- **Child.** Every fixed wait in the later child (`_LATER`) now goes through one helper, `until(done, what, idle=60)`. It polls every 30 ms and fails only when the child's process tree (psutil, the child and its descendants) used under 5% of a CPU for 60 s, i.e. a hang. A loaded run that is only slow keeps going, because the native reviews and publication burn CPU however loaded the host is. Replaced:
  - the eleven `asyncio.timeout(1..65)` polling blocks, including the 1 s wait for the Start button's `-active` class;
  - the four `recovery_service.wait(..., timeout=20..120)` calls, through `settled(app, op, what)`, which polls `wait(op, timeout=0)`;
  - the held preview's `release.wait(10)`, now unbounded: main's `finally` always releases it, and a wedged child is the parent's to stop.
- **Parent.** `subprocess.run(timeout=300)` is now `subprocess.Popen` plus round 15's `_wait_while_busy(process, idle=60, timeout=600)` (2400 on Windows). The child is killed, with its descendants, only after 60 s with no CPU, within the test's own 600 s mark.
- **Self-check of `until`** (its code exec'd from the child script, no app): a never-true condition on an idle process raised "no progress for 3s" after 3.0 s (idle=3). With a thread burning CPU it waited the full 6 s without failing.
- **Runs** with the recovery job's flags (`-n 4 --timeout=300 --tb=short`): 3 of 3 passed, in 346.0 / 363.2 / 367.3 s, with the 1-minute load sampled every 15 s at 16.3-23.9 (process count 1,123-1,156). The machine never got near 80 within the process limits (no artificial load was added, since other sessions share it), so AC#2 stays open.
- The earlier F9 replacement children this node runs first (`Tests/Backup_Recovery/test_f9_replacement_workflow.py`, shared with other tests) keep their own budgets; the task names this file's child and parent only.

File: `Tests/Backup_Recovery/test_later_rollback_credential_ui.py`.

**Review round 1 (2026-12-03).**
- **Two awaits had no bound left.** `await screen.workers.wait_for_complete()` (the stale-preview discard) and `asyncio.to_thread(app.recovery_service.recovery_copies)` (the copy catalog) waited unbounded once the child's own 300 s limit was gone. The start-worker `gather` joins them in one helper, `awaited(awaitable, what)`, which runs `until()` on the task.
- **The parent's limits never fired, and two comments were wrong.** `timeout=600` equalled the test's own `@pytest.mark.timeout(600)`, which also covers `_earn_replacement`. The idle kill seldom fires, because the child's `observe_threads(..., interval=10)` wakes every 10 s. The parent now bounds the child at what is left of the test's limit less 30 s (`_LIMIT - 30 - elapsed`), so a stuck child fails with its log, not pytest-timeout's dump. The two comments now say this.
- **Self-check of `awaited`** (exec'd from the child script, idle=3): a hung `to_thread(time.sleep, 6)` raised "blocked read: no progress for 3s" after 3.0 s; a thread burning CPU for 5 s returned normally.
- **Runs** with the job's flags:
  - the node passed in 375.5 s at load 22-26;
  - two earlier attempts, a normal run and a forced 90 s hang in the catalog read, at load 27-41, failed before the later child ran. They failed in `_earn_replacement`'s fresh driver (`Tests/Backup_Recovery/test_f9_replacement_workflow.py`), at its fixed 55 s `asyncio.timeout` after `FRESH_REPLACEMENT_REVIEWED`. That shared replacement workflow keeps its own fixed budgets; this task names this file's child and parent only, so they are filed as TASK-43760 (review round 2).
- **Forced hang, real node** (load 12-16, the replacement stage passing this time): a 90 s blocked catalog read (temporary edit, restored) failed the child with "recovery copy catalog: no progress for 60s" (call 467 s, under the parent's bound).
- AC#2 stays open.

**Review round 2 (2026-12-03).**
- **The parent's bound fired after pytest-timeout.** The 600 s mark also timed fixture setup, and the module-scoped `native_package` fixture pip-installs the wheel in this test's setup (49.7 s at load ~22, Lens B), while `started` is taken in the body. The mark is now `@pytest.mark.timeout(_LIMIT, func_only=True)`, so it times the body that `started` measures; the comment says so.
- **A thread that never returns.** CPython's `asyncio.run` waits up to 300 s for the default executor before an `until()` error surfaces, and interpreter exit then joins the thread. So `until()` now writes `later-child-failure.json.log` and calls `os._exit(1)` on a hang. The parent turns a `TimeoutExpired` into a failure that carries the log tail.
- **Probe** (one child, run first under `ulimit -u`), the child's own helpers awaiting `to_thread(threading.Event().wait)` with idle=3:
  - exited 1 after 3.2 s, record written;
  - with `os._exit` mutated back to `raise`, still running at 60 s (killed).
- **Run** with the job's flags: the node passed in 387.3 s at load 14-24.
- **Follow-up filed:** TASK-43760, the replacement workflow's children (id checked free on origin/dev, every remote branch and the open PRs).
- AC#2 stays open.

**Review round 3 (2026-12-03).**
- **The "later child stopped" line was lost** (Lens A): it was `print()`ed inside `app.run_test()`, where Textual captures stdout, and `os._exit` dropped it. It is now written to `sys.__stderr__` and flushed before `os._exit(1)`.
- **Probe** (one child, run first under `ulimit -u`): the child's own helpers inside a Textual `App().run_test()` awaiting a never-returning `to_thread`.
  - Exited 1 after 3.2 s with `later child stopped: stuck read: no progress for 3s` as its last output line.
  - With the round-2 `print()` put back, the same child exited 1 with no line at all.
- **Real-node forced hang** (a never-returning catalog read), at load ~31: it failed earlier, in the replacement stage, on that child's parent deadline ("timed out after 149.99 seconds", TASK-43760), so the later child did not run. A retry at load ~21 also failed in the replacement stage (its child exited 1), so the probe above is the evidence for this change.

