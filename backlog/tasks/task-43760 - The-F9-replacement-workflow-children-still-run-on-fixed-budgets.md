---
id: TASK-43760
title: "The F9 replacement workflow's children still run on fixed budgets"
status: Done
assignee:
  - '@claude'
created_date: '2026-12-03 21:19'
updated_date: '2026-12-06 02:10'
labels:
- follow-up
- backup
- tests
priority: low
references:
- Tests/Backup_Recovery/test_f9_replacement_workflow.py
- Tests/Backup_Recovery/test_later_rollback_credential_ui.py
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in round 31 (TASK-43745, review round 1, 2026-12-03). The f9 later-rollback node (`Tests/Backup_Recovery/test_later_rollback_credential_ui.py::test_f9_later_rollback_requires_explicit_credential_review`) first runs the whole F9 replacement workflow through `_earn_replacement`, which is `Tests/Backup_Recovery/test_f9_replacement_workflow.py`'s own test.

TASK-43745 moved the later child onto lack-of-progress waits. The replacement workflow (`Tests/Backup_Recovery/test_f9_replacement_workflow.py`, line numbers at dev 6b4da075a2; Linux values, Windows has larger ones) still waits on fixed budgets:
- the fresh driver (`_MINIMAL_DRIVER`, lines 272-375): `asyncio.timeout` 20, 25, 25, 55, 10, 15, 25 and 90 s, and `recovery_service.wait(..., timeout=55/20/90)`;
- the seed child (`_SEED`): `asyncio.timeout(65)` and `(5)` (lines 185, 190), and `service.wait(..., timeout=15)` and `timeout=30` (lines 167, 196);
- the normal child (`_NORMAL`): three `asyncio.timeout(20)` blocks (lines 456, 464, 472);
- the ordinary reopen child (`_ORDINARY_REOPEN`): `asyncio.timeout(20)` (line 34);
- the parents: `subprocess.run(timeout=45)` for the reopen check, `timeout=110` for the seed, and a 150 s deadline for the replacement child.

At load 27-41 on 2026-12-03, two runs of the f9 later-rollback node failed in the fresh driver before the later child ran. The child printed `FRESH_REPLACEMENT_REVIEWED` and then raised `TimeoutError` from `async with asyncio.timeout(300 if sys.platform=='win32' else 55):` (line 323), the block that waits for the `backup-restore-start` worker and the replacement operation. Round 15 saw the same driver fail at load ~100 on its 20 s budget.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The replacement workflow's child waits and its parents' subprocess bounds fail on lack of progress (CPU idleness or a measured bound), not on fixed wall-clock budgets
- [x] #2 The replacement test and the f9 later-rollback node each pass 3 of 3 at a load of 40 or more with their jobs' flags
<!-- AC:END -->

## Implementation Plan

1. Move TASK-43745's `until`/`awaited`/`settled` helpers out of the later child into one shared source module and splice it into every child of the replacement workflow (no second helper).
2. Replace each fixed `asyncio.timeout` and `recovery_service.wait(timeout=...)` in the seed, fresh driver, normal child and ordinary-reopen child with them.
3. Move the two parents that still used `subprocess.run(timeout=)` onto `_wait_while_busy` (no CPU in the child's tree), bounded by what is left of the test body's limit.
4. Soak the replacement test and the f9 later-rollback node at load 40 or more with their jobs' flags.

## Implementation Notes

Round 32 (ci stream), base dev 69c2bc04d5.

- **One helper.** `Tests/Backup_Recovery/progress_wait.py` holds 43745's helpers as source text (`with_progress_wait(script, failure_log)` splices them at a `#PROGRESS_WAIT#` line, because each child is a fresh `python -c`, one of them re-exec'd by the product). The later child now uses it instead of its inline copy; `settled` takes the service, not the app. Windows keeps a larger bound (`idle` 180 s against 60 s) where its old budgets were larger.
- **Children.** Seed (`_SEED`): the packaging wait, the storage-pause wait and the three `service.wait(timeout=15/30)` calls now fail on no progress; the held writer's `release.wait(15)` is unbounded (main's `finally` always releases it, as 43745 did for the held preview). Fresh driver (`_MINIMAL_DRIVER`): all eight `asyncio.timeout` blocks and the three `wait(timeout=55/20/90)` calls, including `pilot.pause()` and the worker `gather`, which the old block also bounded; the blocker branches (`CONCRETE_*_BLOCKER`) are kept. Normal child: its four timeouts. Ordinary reopen child: the 20 s mount wait.
- **Parents.** The seed's parent already used `_wait_while_busy` since TASK-41117 (idle 110 s), so it is unchanged. The replacement child's parent (fixed 150 s deadline) and the ordinary-reopen check (fixed 45 s) now use `_wait_while_busy`: killed after 60 s with no CPU in the child's tree, or at what is left of the test body's limit less 30 s. The replacement test gets `@pytest.mark.timeout(_LIMIT, func_only=True)`, which also replaces the job's `--timeout=300` for it; `_LIMIT` lives in that module and the later node imports it (and passes its own `started`, since the replacement runs inside it).
- **`_LIMIT` is 1000 s on Linux, not 600** (review round 1 lowered it from 1200, the cap of the 20-minute step that runs the later node, so pytest and not Actions ends a CPU-burning hang). First loaded run of the later node (30 busy loops added, load 69-73): it failed at 570 s because the replacement took 283 s and the later child was 290 s in, burning CPU the whole time. A backstop at 600 s failed a healthy run; hangs are caught by the idle rule, not by this bound.
- **Tests** (in `Tests/Backup_Recovery/test_later_failure_diagnostics.py`): `test_progress_wait_fails_only_a_child_that_stopped_using_cpu[idle|busy]` (idle: exit 1 after 2 s with "idle wait: no progress for 2s" and the failure log written; busy: 5 s of CPU against `idle=2` completes). Negative control: with the CPU-progress rule disabled, `[busy]` fails ("busy work: no progress for 2s"); restored. Five tests in the same file were already red on plain dev (`test_parent_records_immediate_later_child_failure[3]`, `test_diagnostic_metadata_failure_does_not_replace_parent_error[2]`): TASK-43745 moved the parent from `subprocess.run` to `Popen` and they still patched `run`. They now patch `Popen` and `_wait_while_busy` and expect the converted failure; 45 passed.
- **Forced hang on the real node:** the fresh driver's "restore review" wait made never-true (temporary edit, restored): failed after 95.5 s with `child stopped: restore review: no progress for 60s`.
- **Soak, job flags `-n 4 --timeout=300 --tb=short`, one node per invocation, `uptime` 1-minute load at start:**
  - Replacement test: 3 of 3 passed at load 52-85 (call 283 s at load 69, 247 s at load 69-73, 278 s at load 52-85), with 30 and then 24 extra busy-loop shells (self-terminating, killed after) on top of the other sessions. Four earlier passes at load 36-40 (175-198 s) and 17-23 (106-119 s).
  - Later node: 3 of 3 passed at load 43-85 (call 507 s at 85 falling to 52, 381 s at 52, 347 s at 43-46) after the `_LIMIT` change; one earlier loaded run failed at the 600 s backstop (above); three runs at load 17-40 passed (245-302 s).
  - Process count 886-942 throughout.
- **Fix round 1 (2026-12-06):** one idle constant, `progress_wait.IDLE` (60 s Linux, 180 s Windows), now serves the children and both parents (the later parent had `idle=60` on Windows). The 180 s is scaled from the old Windows budgets (90-360 s) and was not measured; no Windows run was made. With `_LIMIT` 1000 at head: the replacement test passed at load 33-74 (call 237 s); the later node passed at load 62-75 (call 460 s, 504 s total). One run at load 85-107 failed in the later child after `later_body_complete`: `NoMatches('#backup-root-0')` raised by a `BackupRestoreScreen._sync_replacement_host` worker while the app closed (a product teardown race, not a wait; filed as a proposed follow-up, not changed here). No run needed more than 1000 s.
- AC#2 met at load 43 or more (final code at load 62-75 for the later node). The Windows values were not run.

Files: `Tests/Backup_Recovery/progress_wait.py` (new), `test_f9_replacement_workflow.py`, `test_later_rollback_credential_ui.py`, `test_later_failure_diagnostics.py`.

**Fix round 2 (2026-12-06).**
- AC#2's earlier 3 of 3 did not show the flake rate: the f9 later node also hit the `NoMatches('#backup-root-0')` teardown race (TASK-45308) at load 85-107 and, in review, 1 of 2 runs at load about 30. That race is fixed in this PR (a mounted-state guard in `_sync_replacement_host`) and the node was re-measured after it; see TASK-45308 and the runs below.
- The seed parent (`_run(timeout=110)` in `Tests/Backup_Recovery/test_home_citation_retirement.py`, idle-based since TASK-41117 with a 4x backstop) keeps its own value.
- The `_LIMIT` comment no longer promises more than it gives: 1000 s is under the step's 1200 s cap, so pytest usually ends a CPU-burning hang first, but the node can start minutes into the step, so a hang that starts late can still hit the cap.
- The `_sync_replacement_host` guard was widened in review round 3 to the delivery seam (`_deliver`); see TASK-45308.
