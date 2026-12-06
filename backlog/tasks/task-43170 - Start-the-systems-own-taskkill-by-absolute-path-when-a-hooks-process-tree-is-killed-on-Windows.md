---
id: TASK-43170
title: >-
  Start the system's own taskkill by absolute path when a hook's process tree is
  killed on Windows
status: Done
assignee:
  - '@claude'
created_date: '2026-11-29T18:14:00Z'
updated_date: '2026-11-29T20:15:00Z'
labels:
  - security
  - agents
  - hooks
  - windows
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Both hook engines kill a hook's process tree on Windows by starting `taskkill` by bare name (`Agents/run_hooks.py::_kill_process_group` and `Agents/hooks_v2/command_executor.py::CommandExecutor._terminate`). Windows looks for a bare program name in the directory of the running executable, then in the process's current directory, and only then in the system directory. Verified on Windows 10 on 2026-11-29 with a harmless stand-in (a copy of `whoami.exe` saved as `taskkill.exe` in the current directory): the stand-in ran, unless the environment variable `NoDefaultCurrentDirectoryInExePath` was set. So a `taskkill.exe` in the folder the app is started from, for example a cloned repository, would run with the user's rights whenever a hook's process tree is killed.

The kill has to start the system's own program, whatever the current directory or the environment says. Found while reviewing the kill path for PR #3575; this is dev's own code and is not part of that pull request.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Both Windows kill paths start the system's own `taskkill.exe` by absolute path, resolved from the Windows system directory in a way that neither an environment variable nor the current directory can redirect; the notes say why that source was chosen
- [x] #2 When the system `taskkill.exe` cannot be resolved the kill counts as failed, exactly as a failed kill already does, and the bare name is never started
- [x] #3 For each site, a Windows test plants a stand-in `taskkill.exe` in the current directory and shows the stand-in is not the program started; it fails before the change and is skipped with a stated reason on other systems
- [x] #4 Which of the two sites the shipped app can reach on Windows is established from the code, and by a test where that is safe, and recorded in the notes
- [x] #5 Other programs started by bare name under `tldw_chatbook/` are listed in the pull request with a one-line assessment each
- [x] #6 The existing hook tests in `Tests/Agents/` still pass and `./scripts/preflight.sh` passes
- [x] #7 The kill is not cut off by its own time allowance when the process environment lacks `SystemDrive` or carries a wrong `SystemRoot`: `taskkill.exe` is told both from the Windows system directory
- [x] #8 The Windows leg of the plugin qualification workflow runs the planting tests, and a change to either kill site, the helper or the test file triggers that workflow
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Read both kill sites and everything that reaches them; record which the shipped app can reach on Windows.
2. Measure the hazard and the candidate fixes on Windows 10 with a harmless stand-in (a copy of whoami.exe).
3. Write the planting tests first and see them fail on dev: one per site, plus a control that a bare-name start does run the stand-in in the test's own process.
4. Add one shared helper that asks Windows for its system directory and starts taskkill.exe from there; use it at both sites; a missing program is an OSError, which both sites already treat as a failed kill.
5. Survey other bare-name program starts under tldw_chatbook/ and list them for the pull request.
6. Run the hook tests, the architecture guards and preflight; open a draft pull request into dev.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Both Windows kill paths now start the system's own `taskkill.exe` by absolute path, through one shared helper, `tldw_chatbook/Utils/windows_system_programs.py` (`system_program`, `taskkill_process_tree`). Everything below was measured on Windows 10 (Python 3.12.10) on 2026-11-29 against dev 3b7af8cd64 unless it says "read".

**Where the directory comes from.** `GetSystemDirectoryW`, not `%SystemRoot%`. An environment variable is whatever the launching process, a wrapper script or the app's own code last set; the Win32 answer is none of those. With `SystemRoot` and `windir` pointed at another folder the call still answered `C:\WINDOWS\system32`. An attacker who controls the environment is still a different threat from one who controls a folder (they could change `PATH` for every other program); this change only makes sure the kill does not depend on either. The program is passed as `executable=` too, and `taskkill.exe` gets the system directory as its current directory, so it does not run inside the folder the app was started from.

**Failing closed.** A missing `taskkill.exe`, a failed directory call or a directory answer that is not absolute raises `OSError`. Both sites already catch `OSError` around the kill and carry on to their bounded reap, which then reports the kill as unproven; nothing falls back to the bare name. No log line was added.

**Reachability on Windows (AC #4).** Neither site is reached by the shipped app today.
- `hooks_v2/command_executor.py::_terminate`: read. `_run` returns `unsupported_platform` when `sys.platform == "win32"`, before reserve, environment or launch, and `_terminate` runs only when a transport exists. Already pinned by `test_windows_command_refuses_before_root_access_or_launch`.
- `run_hooks.py::_kill_process_group`: measured with a scratch test (not committed). A runtime published on its app object, as `TldwCli.__init__` does, attaches native custody in `ensure_run_hooks`, and `_capture_hook` then raises "native hook group proof unavailable" before `subprocess_exec`: the hook did not run, PreToolUse was blocked with "hook raised; failing closed", Stop was skipped, no kill was attempted. The same hook on a runtime that is not the app's (`ConsoleRuntime(None)`, as `test_unqualified_policy_keeps_actual_granted_ordinary_hooks` builds it) is not attached, and ran.
- That second result disagrees with `Docs/Architecture/console-run-hooks.md` ("Unqualified platforms, including Windows, retain ordinary granted app hooks ... without native attachment"). e3634a51a6 made attachment depend on `native_workflow_qualified()`; 39231aac3e (2026-11-07) replaced that condition with "this runtime is the app's published one". So on Windows every configured legacy hook is refused, and the kill site becomes reachable again the moment that is put back. Not changed here; reported to the owner.
- Current directory: read. The app process never changes its own (the `os.chdir` calls are in the isolated-restore child and the POSIX terminal launcher), so for the two kill sites the exposed folder is the one the app is started from, which is often the project itself. Helper processes do move: `Tools/workspace_root_pin.py` sets a worker's current directory to the admitted workspace root (`SetCurrentDirectoryW` on Windows), which matters for the `shutil.which("git")` sites listed in the pull request.

**Tests** (`Tests/Agents/test_hook_kill_system_taskkill.py`, 18 cases).
- Windows only, with a copy of `whoami.exe` planted as `taskkill.exe` in the current directory and `NoDefaultCurrentDirectoryInExePath` removed: one test per site kills a real hook process that has a child, reads from each process the kill starts which program Windows loaded (created suspended, asked, resumed), and checks the child died. A control in the fixture first shows that a bare-name start in the same process does load the stand-in.
- On dev's code both fail with "the stand-in planted in the current directory was started (the hook's child survived)". With the change all 18 pass.
- Every system: both sites against a simulated system directory (the argv names the program by its path there; nothing is started when it is missing).
- Four mutations of the helper each turn the expected tests red: directory read from `%SystemRoot%`, fallback to the bare name, no current directory for taskkill, a relative directory accepted.
- Existing hook tests in `Tests/Agents/` plus `Tests/Plugins/test_owned_hook_acceptance.py`: with the change, 548 passed, 206 skipped, 21 failed, 3 errors; the same selection on unchanged dev code without the new file, 530 passed, 206 skipped, and the same 21 failures and 3 errors by name (symlink privilege, real hook execution that Windows refuses, timing). None is in test_run_hooks.py or the new file.
- `./scripts/preflight.sh`: 12 of 13 checks pass here. "Canvas Mermaid generated assets" cannot run on this machine (it needs Python 3.12.11, this one has 3.12.10) and does not read any file this change touches; the required CI job runs it. Ruff 0.16.6 ratchet gate: OK.

**Not verified.** No Linux or macOS run here (this machine has neither); the pull request's CI runs the file on Linux, where the three Windows tests skip. Whether `taskkill.exe` itself would load anything from its current directory was not measured; it is given the system directory regardless. 32-bit Python was not tried.

**Other bare-name starts (AC #5).** Listed in the pull request. Only the two `taskkill` sites changed: none of the others is a program in the system directory started the same way. The larger finding is that `shutil.which` on Windows returns a match in the current directory first, also with an explicit `path=`, and that `os.path.abspath` on the result is not a check.

**Files.** `tldw_chatbook/Utils/windows_system_programs.py` (new), `tldw_chatbook/Agents/run_hooks.py`, `tldw_chatbook/Agents/hooks_v2/command_executor.py`, `Tests/Agents/test_hook_kill_system_taskkill.py` (new), `Docs/Architecture/console-run-hooks.md`, `backlog/docs/lessons-testing-evidence.md`.

**Added after the first push (2026-11-29, owner asked for the planting tests in the Windows CI job).**

- A dry run of the tests inside the workflow's own guarded child process (its environment allowlist, guards and default owner, reproduced locally) failed where the direct run passed: the right program was started, but the hook's child outlived the kill. An existing test, `test_run_hooks.py::TestEngineHardening::test_close_stops_live_process_and_refuses_new_guards`, failed there the same way, on the bare name too.
- Cause, measured: `taskkill /F /T` takes 1.1 to 1.5 s when the process environment has no `SystemDrive`, against 0.13 to 0.2 s with it. The workflow's allowlist does not pass `SystemDrive`. Both kill sites allow taskkill one second, so the kill was cut off and the tree survived. The bare name was exactly as slow, so this predates the change. Without `/T` the kill took 0.15 s; the tree walk is the slow part.
- Fix: the helper now passes taskkill this process's environment with `SystemRoot` and `SystemDrive` replaced by values derived from the system directory (duplicates under another letter case removed). Measured in a stripped environment: 0.17 to 0.22 s. With only those two variables it also worked (0.14 to 0.21 s); the rest of the environment is still passed through, to change as little as possible.
- The planting fixture now also removes `SystemDrive` from the test process, so the tests fail if the kill merely inherits the environment (fifth mutation control: red). The third Windows test now runs a real kill under a wrong `SystemRoot` and `windir`.
- A second trap from the same dry run: Windows cannot start a program whose full path reaches 260 characters (error 206, measured at 261). The stand-in is now planted in a short directory of its own, and the fixture fails with a clear message if the temporary root is too deep.
- `.github/workflows/plugin-qualification.yml`: the new test file is in the job's list, and `Utils/windows_system_programs.py`, the test file and `Tests/Agents/hook_test_utils.py` are in its `paths:`. `hooks_v2/**` already was, and so is `Agents/run_hooks.py` since TASK-43046 landed on `dev` (2026-12-04, before this change merged; this branch's own line for it was dropped as a duplicate).
- The same TASK-43046 added a guard, `Tests/CI/test_plugin_qualification_workflow.py`, that pins the code behind each listed test's platform assertions. This test file has a row there now (`_PLATFORM_CODE_BEHIND`: the helper, both kill sites and `hook_test_utils.py`), so removing one of them from `paths:` turns that guard red (checked for `hook_test_utils.py`: red without its line, naming it).
- `hook_test_utils.py` was added after Qodo's review of 2026-12-05: its `trusted_hook_engine` is how the test reaches the `run_hooks` kill, and a change to it alone did not start the workflow. `test_run_hooks.py` imports it too, so that gap predates this change. It imports only the standard library and `run_hooks.py`, and `dev` has not changed it since 2026-09-27, so the line adds no runs. The guard does not follow imports from the listed test files in general: doing so on 2026-12-05 reached 68 more `Tests` modules, 56 of them outside `paths:` (among them `Tests/private_profile.py`, `Tests/hooks_v2_process_support.py` and many `Tests/Chat/test_*.py` files other tests import). Whether to list those is a cost decision for the whole workflow, left out of this change.
- Local results with these changes: the new file, `test_run_hooks.py`, `test_hooks_v2_execution.py` and `Tests/CI/test_plugin_qualification_workflow.py`: 138 passed, 38 skipped. The new file plus `test_run_hooks.py` inside the workflow's guarded child (no `SystemDrive`): 113 passed, 3 skipped. Five mutation controls red.
- Not verified when this was written: the GitHub Windows runner itself. Since then the pull request's `qualify (windows-latest)` job has run this file on the four heads pushed from 2026-11-29 to 2026-12-04, and none of its cases failed. The first of those runs was red only through `dev`'s own Tool Pack test (TASK-43010); the other three were green whole (350 passed, 511 skipped).
<!-- SECTION:NOTES:END -->
