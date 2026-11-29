---
id: TASK-43170
title: >-
  Start the system's own taskkill by absolute path when a hook's process tree is
  killed on Windows
status: Done
assignee:
  - '@claude'
created_date: '2026-11-29T18:14:00Z'
updated_date: '2026-11-29T18:47:00Z'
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
<!-- SECTION:NOTES:END -->
