---
id: TASK-32744
title: Resolve the deferred environment polling boot-closure regression test
status: To Do
assignee: []
created_date: '2026-09-17 17:38'
updated_date: '2026-12-11 18:05'
labels:
  - llamacpp
  - catapult-review
  - test-debt
  - bug
dependencies:
  - TASK-32721
documentation:
  - Docs/superpowers/plans/2026-09-17-llamacpp-management-roadmap.md
  - Docs/superpowers/reviews/2026-09-17-catapult-llamacpp-management-review.md
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Restore trustworthy deferred-I/O coverage for an independently reproduced environment-poll assertion failure.

### Scope

Investigate Tests/Packaging/test_console_interaction_boot_closure.py::test_console_defers_setup_and_environment_io_until_requested, where the second environment poll has an unexpected queued-job count.

### Explicit exclusions

No assumed llama.cpp regression, startup-budget increase, arbitrary sleep, full-suite cleanup or unconditional environment probing at boot.

### Architecture gate

ADR required: no new ADR for a contract-preserving repair. ADR path: backlog/decisions/036-application-service-composition-lifecycle.md. Reason: preserve lazy startup and owned worker behavior while correcting the proven cause.

### Affected areas

- `Tests/Packaging/test_console_interaction_boot_closure.py`
- `tldw_chatbook/UI/Screens/chat_screen.py`

### Validation contract

Primary targeted run after implementing the scoped behavior:

```bash
.venv/bin/python -m pytest -q Tests/Packaging/test_console_interaction_boot_closure.py
```

New test paths are planned deliverables. Run Ruff on changed Python files, `git diff --check`, and mounted/CSS governance checks for affected UI. Live cases are opt-in with isolated state and explicit assets; skips are not qualification. No full suite without user opt-in.

### Execution boundary

This is a scoped To Do ticket. Read its dependencies and the linked roadmap before starting. Move it to In Progress, then add its detailed Implementation Plan (including the actual governing ADR path) before changing application code. Acceptance criteria and evidence govern completion; this planning pass authorizes no automatic execution.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Reproduction separates child-program deferred-import assertions from first/second poll worker admission and records current and baseline outcomes.
- [x] #2 The actual scheduling contract determines the expected jobs; the repair uses explicit scheduler gates or owner state rather than timing sleeps or relaxed assertions.
- [x] #3 Startup still defers setup/environment I/O until requested and repeated requests cannot create duplicate owned work or run it on the UI thread.
- [ ] #4 The complete named file and any directly affected startup/preload guards pass with unchanged budgets; the milestone verification report links the cause and result.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Close-out, 2026-12-11 (branch docs/backlog-close-out-fixed-flake-tasks, base origin/dev 647f3e6484). No code changed here. The test was repaired by 3601b7134f (2026-10-03, PR #2995 Task 1) and adapted by 3296bd9162 (2026-10-27, TASK-33620.15.1.6).

**Cause.** The test was stale, not the controller. When the workspace scope changes, `ConsoleEnvironmentController` queues the local tier first. The local job's landing then releases the network tier. So after the test ran the first local job, the second `poll_tick()` saw two queued jobs, the released network job and the poll's own local job, where the test asserted one. No llama.cpp change was involved.

**AC#1: current and baseline, with the failure separated.** `closure_ab.py` (scratch, not committed) takes the test's child program from a tree's own test file and runs it as the test does: that tree as cwd and `PYTHONPATH`, the same environment keys, a private temp root and a redirected home.
- Baseline: `git archive 3939bbcdad` (3601b7134f's parent) of `tldw_chatbook/` and the test file. The child exits 1 at its line 53, the `assert len(jobs) == 1` after the second poll. Lines 26-27 passed: the deferred modules were not imported and the unbound poll queued nothing. Line 47 passed: the first scoped poll queued one job. A probe copy that prints instead of asserting at line 53 shows the two jobs, `_dispatch_net.<locals>.job` and `_dispatch_local.<locals>.job`. The baseline needs the home redirect: without it, the October code reads this machine's real recovery-bootstrap records, which it cannot parse (`unknown_record`), and stops at `recovery_scope_uncertain` before the child program starts.
- Current (647f3e6484): the same harness exits 0 with `CONSOLE_INTERACTION_CLOSURE_OK`.
- PR #2995's own baseline record agrees: `Docs/superpowers/qa/2026-10-03-console-pr2995-review-and-merge/closure-base.log`, macOS, the child failing at line 53.

**AC#2.** The repaired child program asserts what the scheduler queued, by worker group, with no sleeps and no looser counts:
- the scoped poll queues one `LOCAL_WORKER_GROUP` job;
- the local landing releases one `NET_WORKER_GROUP` job, which is inspected but not run;
- the next poll queues one `LOCAL_WORKER_GROUP` job and keeps the same scanner.
3296bd9162 runs `ROOT_WORKER_GROUP` jobs inline in the fake `run_worker`, because the automatic refresh now reads the workspace root on a worker.

**AC#3.** The same program asserts that importing `chat_screen`, constructing the controller and an unbound poll import none of `vllm_setup`, `environment_status` or `git_workspace`, and queue no job. After explicit first use, each poll hands exactly one job to `run_worker` rather than running it inline, and a repeated poll reuses the scanner. The environment-controller file covers the rest of the owned-worker behaviour; below, it passed except for one Windows-only path assertion.

**AC#4 is not met, so this task stays open.** Windows 10, private-profile runner (`run_private.py <worktree> ...` -> `Tests.windows_private_fixture_runner`). Load is from `typeperf "\Processor(_Total)\% Processor Time"` every 10 s on 20 logical CPUs; other sessions' test runs made most of it, and this work added two pytest processes at most.
- The named file, `Tests/Packaging/test_console_interaction_boot_closure.py -q -p no:xdist -rA`, printed `1 passed in 19.93s` (17:47, CPU median 62 %).
- 3601b7134f changed seven other test files alongside the closure test. Two of them guard startup and the deferred environment polling, so they are the directly affected guards: `Tests/Performance/test_ui_ready_module_census.py` and `Tests/UI/test_console_environment_controller.py`. The other five (Console hook admission, composer cursor, native chat flow, runtime ownership and send-draft snapshot) are not startup or preload guards. Run in one process (17:48 to 17:50, CPU median 63 %), they printed `2 failed, 71 passed`. No budget changed here, and `test_ui_ready_module_census_stays_at_the_pinned_size` passed at 1042/1042.
- PR #2995's other startup and import ratchets were run too: `Tests/Performance/test_app_import_weight.py`, `Tests/Performance/test_screen_preimport_payload_budget.py` and `Tests/Packaging/test_console_interaction_import_closure.py`. In one process (17:13 to 17:18, CPU median 68 %) they printed `1 failed, 19 passed, 4 skipped`. The skips are the Darwin-only runtime-ownership check (two) and the tests that need torch, which is not installed (two).
- Each of the three failures was rerun alone (17:48 to 17:57, CPU median 60-72 %) on what is origin/dev's code. All three failed alone too:
  - `test_ui_ready_module_census.py::test_console_interaction_helpers_load_only_on_first_use`: its child prints `Recovery required: recovery_scope_uncertain`. The child sets HOME but not USERPROFILE, so on Windows it reads this machine's real recovery records. TASK-43260 recorded the same failure on dev's code on this machine (2026-11-29). This is the local environment, not evidence about the code.
  - `test_console_environment_controller.py::test_bound_to_bound_switch_retires_the_previous_roots_pr_immediately`: `assert '\\w\\other' == '/w/other'`. The test compares a POSIX path string that Windows normalises. It predates this task (added 2026-09-06 in 1d49796fea) and is a Windows-only test defect.
  - `test_app_import_weight.py::test_app_import_stays_well_under_pre_fix_baseline`: `import tldw_chatbook.app took 13.53s (limit 8.0s); heavy modules loaded: []`, after 17.52 s in the group run. It is a wall-clock tripwire. No heavy module loaded, and its module-count companion `test_app_import_own_module_count_stays_at_the_post_diet_size` passed.
- None of the three tests the boot-closure contract. But AC#4 asks the guards to pass, and on this Windows machine three do not. Closing this needs a Linux or macOS run of these guards (CI's Perf Guard runs `test_ui_ready_module_census.py`), or fixes for the two Windows test defects.

The report half of AC#4 also cannot be met as written. The milestone verification report that TASK-32721 cites for "known unrelated failures" (`Docs/superpowers/reviews/2026-09-17-llamacpp-milestone-verification.md`) is in no git ref (`git log --all -- <path>` prints nothing), so there is no report to update. This note records the cause and result instead, and TASK-32721's notes now point here and to TASK-32743. Whether that counts as the report is the owner's call.
<!-- SECTION:NOTES:END -->
