---
id: TASK-43103
title: Four test helpers can still outlive a killed pytest, and one teardown kills a bare PID
status: Done
assignee:
  - '@claude'
created_date: '2026-11-29 12:35'
updated_date: '2026-12-03 22:08'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - tests
dependencies: []
priority: low
references:
  - Tests/ProductionApp/test_backup_restore_end_to_end.py
  - Tests/TTS/fixtures/fake_audiocpp_server.py
  - Tests/Workspaces/test_project_index_recovery.py
  - Tests/Packaging/test_mcp_unified_distribution.py
  - Tests/LLM_Management/test_server_process_groups.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-41030 stopped or bounded every detached test helper it could run. These are left:
- `Tests/ProductionApp/test_backup_restore_end_to_end.py:438` starts a Windows console child (`CREATE_NEW_CONSOLE`). It is killed in `finally`, but nothing ends its UI child when pytest is killed. It could not be run on macOS.
- `Tests/TTS/fixtures/fake_audiocpp_server.py`'s server loops until it is stopped, with stdin at `/dev/null`.
- `Tests/Workspaces/test_project_index_recovery.py`'s child loops on a release file that a killed pytest never writes.
- `Tests/Packaging/test_mcp_unified_distribution.py`'s packaged MCP server is meant to end at stdin EOF. It was not observed, because the local venv has no `mcp` package and the server exits at once.

Also, the fixture teardown of `Tests/LLM_Management/test_server_process_groups.py` runs `os.kill(worker_pid, 9)` on a recorded PID without checking that the process is still that worker.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 After pytest is killed, each of the four helpers ends by itself within a stated bound, or the task notes say why it already does, with what was observed
- [x] #2 The teardown in test_server_process_groups.py signals only a process it has identified as its own worker
<!-- AC:END -->

## Implementation Plan

1. Measure at the base, red first, under `ulimit -u 3000`: for each helper, kill the process that owns it (pytest itself, or a stand-in owner for a direct test) while the helper runs, then find survivors by command line under this worktree, record them, and kill those PIDs.
2. `fake_audiocpp_server.py`: the wrapper written by the test records the PID that writes it (the process that then spawns the server). The server leaves its request loop once its parent is no longer that PID; it already wakes every 0.05 s. A test starts the server under a stand-in owner, kills the owner, and requires the server gone within a bound.
3. `test_project_index_recovery.py`: the child must outlive its parent by design, so it gets a 60 s wall deadline on its release-file loop (the TASK-41030 precedent for a worker that must outlive its parent). Shown with a temporary pause and a SIGKILLed pytest.
4. `test_mcp_unified_distribution.py`: observe the packaged server at stdin EOF with the `mcp` extra actually installed, and pytest killed while it runs; fix only if it does not end.
5. `test_backup_restore_end_to_end.py` (Windows only): the console wrapper ends when its owner (pytest, identified by PID and creation time passed on its command line) ends. The watch is checked on macOS by a scratch probe; the Windows run is not possible here.
6. `test_server_process_groups.py`: the fixture keeps a `psutil.Process` handle of the worker, checked by command line when recorded; teardown kills through that handle, which refuses a PID that now names another process. Negative control: a decoy process under the recorded PID.
7. Covering runs head against base, ids compared.

## Implementation Notes

Each helper now ends by itself after pytest is killed, or was seen to already. Every probe below ran under `ulimit -u 3000`. A scratch script started pytest itself, waited for a temporary pause in the test, and SIGKILLed only that pytest PID. It then listed survivors by command lines naming its own basetemp, and killed only those recorded PIDs.

| helper | bound | at the base | now |
|---|---|---|---|
| `Tests/TTS/fixtures/fake_audiocpp_server.py` | one 0.05 s tick of its request loop after its parent is gone | `test_fake_server_ends_when_the_process_that_started_it_is_killed` red: "the fake server outlived the process that started it" after 5 s | 1 passed in 1.2 s |
| child of `test_hard_parent_death_does_not_release_child_inherited_ownership` | 60 s from its start (POSIX, and Windows `[True]`; not Windows `[False]`, see below) | `[True]`, pytest SIGKILLed while the child waits: alive at t+70 s with ppid 1, then killed by the probe | gone between t+55 s and t+65 s |
| packaged MCP server of `Tests/Packaging/test_mcp_unified_distribution.py` | stdin EOF (unchanged) | `[wheel]`, pytest SIGKILLed after a tools/list exchange, with `mcp-unified` 0.2.1 really installed from the built wheel: the server and its `multiprocessing` resource tracker were gone within 0.2 s | no change needed |
| Windows console child of `Tests/ProductionApp/test_backup_restore_end_to_end.py` | ends when its owner's process ends (an event wait on Windows) | scratch probe on macOS of the wrapper's own text: the child was alive 10 s after its owner's SIGKILL | ended 0.01 s after it; a mismatched owner identity ends it in 0.1 s |

- **Fake audio.cpp server.** `write_executable_wrapper` records the PID of the process that writes the wrapper, which is the process that then spawns it. The server leaves its loop once `os.getppid()` is no longer that PID. The PID is recorded before the spawn, so a parent that dies before the server starts is caught too (the late-`getppid()` trap in `lessons-testing-evidence.md`). It goes through the wrapper's exec namespace, so the child's argv stays exact. The new test runs the server under a stand-in owner that it kills. Fix round 1 (review M1): the owner prints the server's PID only after `GET /health` answers, and the test asserts the server is not a zombie before it kills the owner. That way a server that exits at once for any other reason fails the test instead of passing it. With the wrapper's `_OWNER_PID` set to 1 (temporary, reverted), it fails with "the fake server never served under its owner". Against the base fixture it still fails with "outlived", and with the fix it passes.
- **Project index child.** It must outlive its parent, or the test proves nothing, so it gets a 60 s wall deadline rather than a parent check. This is the TASK-41030 precedent for `test_server_process_groups.py`'s worker. The test needs well under a second of it. **Windows `[False]` is not bounded** (review M2): there the parent creates the child suspended (`creationflags=4`, `CREATE_SUSPENDED`), so its deadline loop never runs, and only the test's `TerminateProcess` ends it. A pytest killed between the parent's spawn and that call leaves a suspended child holding the lifetime handle until the runner is torn down. No one-line change bounds it, because a suspended process runs no code. One way: pytest puts the child in a job object with `KILL_ON_JOB_CLOSE`; that is left as a follow-up below.
- **Packaged MCP server.** TASK-41030 could not see it, because the server had no `mcp_unified` and exited at once. This time the `[wheel]` node built and installed the artifact and the server served requests. That run fails on the dev base after the server is up, on its tool inventory (32 tools against 31 expected) and on `artifact cleanup failed`. Neither is in this task's scope (see the report's proposed follow-ups).
- **Windows console child.** pytest passes its own PID and creation time. A daemon thread in the wrapper waits on that process (`psutil.Process.wait`, an event wait on Windows) and calls `os._exit(1)` when it ends, or at once if the identity does not match. That covers a PID already reused. It was not run on Windows; no host is available here.
- **AC#2.** The fixture takes a `psutil.Process` handle of the worker as soon as the worker reports its PID, and checks that its command line names this fixture's marker file. Teardown kills through that handle. psutil refuses to signal it once its PID names a process with another creation time (`NoSuchProcess`, suppressed). Negative control, temporary tests through pytest: after the server is stopped, the fixture's recorded worker was pointed at a live decoy process. For head, the handle kept its creation time, as a reused PID would. Base: "teardown killed the decoy: rc=-9". Head: 2 passed, decoy alive.

**Covering runs** (`-n 4`, head against base, failing ids compared): `test_audio_cpp_supervisor.py`, `test_audio_cpp_managed_integration.py`, `test_project_index_recovery.py`, `test_server_process_groups.py`, `Tests/test_keyring_isolation.py` (it pins `_run_windows_console`'s one launch): head 3 failed, 274 passed; base 3 failed, 273 passed. The same 3 ids fail on both and none is touched here: `test_spawn_uses_exact_argv_cwd_stdin_and_environment` expects `start_new_session`, which TASK-32892 removed, and the two project-index restore nodes stop at `RecoveryRequired`. Ruff reports the same findings and format state on the five files at base and head. `Tests/ProductionApp/test_backup_restore_end_to_end.py` on macOS, which runs the POSIX path and not the changed Windows one: head 1 failed, 4 passed; base the same. `[encrypted_credentials]` fails on both.

**Proposed follow-ups** (found here, not fixed):
- `Tests/Packaging/test_mcp_unified_distribution.py::test_mcp_extra_installs_and_runs_from_each_isolated_artifact[wheel]` is red on the dev base. Run once at the base (`-p no:xdist`, 103 s), the artifact installed and its server answered. The node then failed at `_assert_tool_inventory`: `assert 32 == 31`, a duplicate tool name or an unlisted one. It also reported `artifact cleanup failed`. The file is on no lane.
- `Tests/TTS/test_audio_cpp_supervisor.py`'s `_terminate_fixture_pid` (used by `test_real_child_inherited_pipes_finish_cleanup_without_killing_descendant`) SIGKILLs the descriptor holder by a bare recorded PID, after `_pid_exists`. This is the same shape as AC#2, and the same psutil-handle fix applies.
- `Tests/TTS/test_audio_cpp_supervisor.py::test_spawn_uses_exact_argv_cwd_stdin_and_environment` is red on the dev base, with identical results at the base and head of this batch. It still expects `start_new_session: True` in the launcher's spawn arguments, which TASK-32892 removed on purpose (see the comment in `_default_process_launcher`).
- Windows `[False]` of `test_hard_parent_death_does_not_release_child_inherited_ownership` (above): bound the suspended child with a job object.

**Files.** `Tests/TTS/fixtures/fake_audiocpp_server.py`, `Tests/TTS/test_audio_cpp_supervisor.py`, `Tests/Workspaces/test_project_index_recovery.py`, `Tests/ProductionApp/test_backup_restore_end_to_end.py`, `Tests/LLM_Management/test_server_process_groups.py`.
