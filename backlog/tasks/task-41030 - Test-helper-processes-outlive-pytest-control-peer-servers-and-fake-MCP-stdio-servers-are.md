---
id: TASK-41030
title: "Test helper processes outlive pytest: control-peer servers and fake MCP stdio servers are orphaned to launchd"
status: Done
assignee:
- '@claude'
created_date: 2026-11-15 02:03
updated_date: 2026-11-29 10:51
labels:
- follow-up
- architecture-review-2026-10-25
- tests
- ci
priority: medium
references:
- Tests/Chat/test_console_ssh_custody.py
- Tests/Backup_Recovery/test_activation_mcp.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Two test helpers start child processes that nothing stops when the test fails, times out, or loses its pytest process. These children are reparented to ppid 1 and run until someone kills them by hand:
- **The control-peer server.** `Tests/Chat/test_console_ssh_custody.py::test_unknown_peer_proof_keeps_original_model_worker_and_storage[*]` reruns itself in a child pytest (`subprocess.run(..., timeout=40)`). In the `ambiguous_master` mode, the fake ssh `launch` starts `control-peer.py serve` with `start_new_session=True`, and that server exits only when it receives an `exit` message.
- **The fake MCP stdio server.** The `_REQUEST_SETTLEMENT` / `_FAILED_STOP` family in `Tests/Backup_Recovery/test_activation_mcp.py` (for example `test_mcp_failed_termination_retains_admission_until_natural_exit`) loops on `while not Path(sys.argv[3]).exists(): time.sleep(.01)`. It never exits if the test does not write the release file.

Evidence:
- On 2026-11-15 this machine held 12 such orphans with ppid 1 from other sessions' runs. The oldest was 1 day 20 h old.
  - 10 were `control-peer.py serve` processes under `test_unknown_peer_proof_keeps_*` basetemps, each still holding its socket under `/tmp/tldw-cs-test-*`.
  - 2 were MCP stubs under `test_mcp_failed_termination_re*`.
- The architecture-review coordinator killed 4 leaked MCP stubs on 2026-11-07, and 7 more orphans from its own runs on 2026-11-13.

On 2026-11-15 a verification run of the six unknown-peer-proof params on dev left one more `control-peer.py serve` behind (all six children hit their 40 s timeout; TASK-40716's parked workers are a likely reason a child cannot exit). Each orphan keeps its basetemp directory alive, and the control-peer servers also leave `/tmp/tldw-cs-test-*` directories. They were also alive each time the Agents covering set or its 85 outside files stalled (TASK-41029).

Why medium, not high: a GitHub Actions runner kills a job's leftover processes when the job ends, so these orphans do not hang CI. The cost falls on developer machines and long local runs.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 After either file runs, whether it passes, fails or is interrupted, no process it started is still running
- [x] #2 A case that fails or times out still stops its helper process, shown by forcing one failure
- [x] #3 The task notes list any other test helper found that starts a detached or new-session process, and each one is fixed or filed
<!-- AC:END -->

## Implementation Plan

1. Run both files at the base under a process limit, with a process snapshot before and after, to see what each leaves behind.
2. Control peer: the server ends by itself once its test process is gone or its socket directory is removed; the `ssh_console` fixture removes that directory and waits for the recorded server PIDs; the release-file loops in the same file also end with their test process. The child pytest runs (`test_unknown_peer_proof_*` and the startup one) go through one runner that kills the child's whole tree at its bound or when cancelled, reusing `restart_observation`'s tree kill.
3. MCP stub: it ends when the script that started it is gone (TASK-41117's tree kill stays and covers a live script).
4. Forced failures, red first: a child pytest that fails, and one that is killed, after its control peer is up; an MCP script that dies while its stub waits on the release file. Each test kills a leftover it finds, by recorded PID and checked command line.
5. Interrupted: send SIGINT to my own pytest process once per file, and compare processes before and after.
6. AC#3: triage the 39 detached or new-session sites in 30 files (grep re-run at the base). Fix the local and small ones; list the rest with what leaks, for the coordinator to file.

## Implementation Notes

**What still leaked at the base.** TASK-41117's `restart_observation` tree kill (2026-11-16, after this task was filed) already stops a live MCP script and its stub at the bound. It cannot reach a stub whose script is already gone, and nothing covered the control peer.

**Control peer** (`Tests/Chat/test_console_ssh_custody.py`).
- The server ends by itself within 0.2 s of its test process ending (`os.kill(SSH_TEST_PID, 0)`) or of its socket's directory going away. The `ssh_console` fixture removes that directory, which also stops the `/tmp/tldw-cs-test-*` directories piling up, and then waits for every server PID the peer recorded. A server still there after 10 s is stopped by that recorded PID, if its command line names this test's peer script, and fails the test.
- The child pytest runs (`test_unknown_peer_proof_*` and `test_unproven_startup_instruction_read_*`) share `run_child_test`: the same bounds as before (40 s and 180 s), but the whole tree is killed at the bound and when the parent test is cancelled. It reuses `restart_observation`'s tree kill, split out as `_kill_tree`. A child test uses its parent's state directory, because a killed child cannot remove its own.
- The file's release-file loops (four `sh` loops on the ssh stderr, one in the `ssh -G` helper, one in the session relay) also end with the test process. They are released in `finally` blocks, so only a killed pytest leaked them.

**MCP stub** (`Tests/Backup_Recovery/test_activation_mcp.py`). The stub records the PID that started it and leaves its release-file loop once `os.getppid()` changes. The script itself gets `faulthandler.dump_traceback_later(240, exit=True)`, above `_run`'s 180 s, so a script that hangs after pytest was SIGKILLed ends too. The task's reason for "never exits" is still live on dev: since TASK-38582 a wire deadline keeps the session, so `test_mcp_failed_termination_*` hangs to the 180 s bound on every run (see "Pre-existing reds").

**AC#1, AC#2.** First run of every changed file under `ulimit -u 3000`, `-p no:xdist`, with a process snapshot before and after.

| case | control peer file | MCP file |
|---|---|---|
| forced failure, red first | `test_control_peer_ends_when_its_test[fails]` and `[is_killed]`: with both checks taken out, "control peers outlived their test: [pid]" on each; with only the directory check out, `[fails]` is red through the child's own teardown. Green with them: 2 passed | `test_mcp_stub_ends_with_a_script_that_dies`: without the parent check, "the stub outlived its script"; green with it |
| whole file, passes and fails | 4 failed, 42 passed (base: the same 4 failed, 40 passed); nothing of the run's left | 4 failed, 41 passed (base: the same 4 failed, 40 passed); nothing left |
| times out | `[ambiguous_master]` with its bound lowered to 12 s and a hang added while the peer is up (temporary): `TimeoutExpired`, nothing left | the whole-file run itself: `test_mcp_failed_termination_*` hangs to the 180 s bound and is tree-killed, nothing left |
| interrupted: SIGINT to my own pytest | during `[ambiguous_master]`, peer up: `KeyboardInterrupt`, ended in 9 s, no process and no `/tmp` directory left | during `test_mcp_failed_termination_*`, stub in its loop: `KeyboardInterrupt`, ended in 4 s, nothing left |
| pytest SIGKILLed | peer up, stderr loop, `ssh -G` loop, relay loop, one run each: nothing left (the peer within 0.2 s; its `/tmp` directory stays) | script bound shortened to 12 s for the run: script and stub both gone after it |

**AC#3.** The triage grep finds 44 sites in 30 files at the base: 38 of the 39 triaged lines (`Tests/App/test_app_shutdown.py:59` is a test name, not a spawn) plus six in `Tests/CI/test_bootstrap_root_cleanup.py` (TASK-42651, since). A wider grep (`start_new_session` as a keyword value or dict key, `creationflags`) adds `Tests/Audio/test_local_voice_stt_process.py:715`. "Bounded" means the helper ends itself after the time given, whatever happens to pytest.

- **Not a spawn (text, fake `Popen` or a source pin):** `Tests/Tools/test_git_tool_impls.py` (2), `Tests/Tools/test_remote_transport_call.py:25`, `Tests/Terminal/test_dependency_qualification.py` (3), `Tests/Terminal/test_posix_backend.py` (2), `Tests/Notes/test_git_process_containment.py`, `Tests/TTS/test_audio_player_process_group.py:183`, and two comment lines of `Tests/CI/test_bootstrap_root_cleanup.py`.
- **Already stopped on every path:** `Tests/Packaging/test_mcp_unified_distribution.py` (tree kill on any exception; the server also ends at stdin EOF), `Tests/Audio/test_voice_process_entry.py` (2; killed in `finally`, stdin EOF ends it), `Tests/Audio/test_local_voice_stt_process.py` (group kill in `finally`, stdin EOF), `Tests/Backup_Recovery/test_startup_unlock.py` (killed in `finally`; its terminal hangs up with pytest), `Tests/fixtures/terminal/job_control_tree.py` (3; hangup ends the leader, whose `finally` ends the rest), `Tests/Tools/test_remote_session_serve.py`, `Tests/Tools/test_workspace_worker_test_support.py`, and the four fork sites of `Tests/CI/test_bootstrap_root_cleanup.py` (fork budget, `os._exit`).
- **Bounded, left as they are:** `Tests/Plugins/acquisition_process_support.py` (60 s), `Tests/CI/test_task598_external_parakeet_evidence.py` (30 s), `Tests/Agents/test_run_hooks.py` (20 s; its kill sits after the assertions), `Tests/Agents/test_agent_worktree_confirmed_recovery.py` (20 s), `Tests/Canvas/browser/test_canvas_process_restart.py:67` (60 s) and `:123` (a nested pytest, its own 300 s timeout), `Tests/TTS/fixtures/fake_audiocpp_server.py` (30 s).
- **Fixed here (each ran on without a bound):**
  - `Tests/LLM_Management/test_server_process_groups.py`: the worker looped forever, and a setup that timed out never stopped it. Now 60 s. It must outlive its parent, or the tests prove nothing, so it has a count and not a parent check.
  - `Tests/fixtures/terminal/descendant_holds_tty.py` and `terminal_child.py`'s `sleep` mode (the detached child of the crash probe): `signal.alarm(300)`.
  - `Tests/Performance/run_console_three_turn_profile.py`: `run_child_with_watchdog` handled only its own timeout, so an interrupt left the new-session child. It now kills the group on any other exit. Checked by scratch probe: at base the child is alive after a `KeyboardInterrupt`; now it is gone.
  - `Tests/Audio/test_audiotap_helper_macos.py` (opt-in): the sound loop runs only while pytest is alive. The loop was checked with a silent stand-in; the test itself needs an audio grant and was not run.
  - A forked child that blocks would outlive a parent that is killed alone: `Tests/Backup_Recovery/test_bootstrap.py:449`, `Tests/TTS/test_profile_first_use_maintenance.py:65` and `Tests/Plugins/test_runtime_owner.py:196` (a fork inside a child Python that `subprocess.run`'s timeout kills), and `Tests/DB/test_private_sqlite_process.py:524` (a fork of pytest itself). It takes a regression of the product's fork guard into a block. Each child now gets `signal.alarm(60)`. The four tests pass (10 passed with the parametrized cases); the block itself was not forced.
- **Not a test helper:** `Tests/fixtures/longtail/capture_local.py` (2) is a capture script run by hand. It stops its server in `finally`; a SIGKILLed capture leaves a real llama-server or ollama running.
- **Proposed follow-up, outside this criterion:** `Tests/Workspaces/test_project_index_recovery.py`'s child is not detached by the test but has the filed shape: it loops on a release file that a killed pytest never writes.

**Pre-existing reds, same at the base with the same command** (none on a PR lane).
- `test_console_ssh_custody.py`: the four footprint nodes TASK-41060 records.
- `test_activation_mcp.py`: `test_mcp_real_stdio_admission_and_cleanup[lifecycle]` (`mcp_connection_failed`), `test_mcp_established_request_settles_before_admission_release[timeout]` (`mcp_tool_timeout`, since TASK-38582 keeps the session past a wire deadline), `test_mcp_asyncio_run_shutdown_*` and `test_mcp_failed_termination_*` (it waits for a stop that no longer comes, to the 180 s bound). Proposed follow-up: retarget these four to the current contract; the hang costs 3 minutes a run.

**Covering runs.** `Tests/Terminal/test_posix_backend.py` 52 passed. `Tests/LLM_Management/test_server_process_groups.py` and the three watchdog nodes of `Tests/Performance/test_console_three_turn_profile.py`: 7 passed. The users of `_wait_while_busy` (`test_config_sibling_capture.py`, `test_workflow_pause_partial_native.py`, `test_workflow_phase_wave_native.py`, `-n 4`): 47 passed, 6 failed; the same 6 fail at the base (6 failed, 16 passed for `test_workflow_phase_wave_native.py`, which holds all of them).

**Files.** `Tests/Chat/test_console_ssh_custody.py`, `Tests/Backup_Recovery/test_activation_mcp.py`, `Tests/Backup_Recovery/restart_observation.py`, `Tests/LLM_Management/test_server_process_groups.py`, `Tests/fixtures/terminal/descendant_holds_tty.py`, `Tests/fixtures/terminal/terminal_child.py`, `Tests/Performance/run_console_three_turn_profile.py`, `Tests/Audio/test_audiotap_helper_macos.py`, `Tests/Backup_Recovery/test_bootstrap.py`, `Tests/TTS/test_profile_first_use_maintenance.py`, `Tests/Plugins/test_runtime_owner.py`, `Tests/DB/test_private_sqlite_process.py`.
