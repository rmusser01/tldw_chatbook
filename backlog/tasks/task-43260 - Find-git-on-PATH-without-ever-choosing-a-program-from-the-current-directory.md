---
id: TASK-43260
title: Find git on PATH without ever choosing a program from the current directory
status: Done
assignee:
  - '@claude'
created_date: '2026-11-29T19:22:00Z'
updated_date: '2026-12-05T18:30:00Z'
labels:
  - security
  - windows
  - git
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On Windows, `shutil.which("git")` looks in the process's current directory before `PATH`, also when it is given an explicit `path=`, and a program started by bare name does the same. Making the answer absolute (`os.path.abspath`, `Path.resolve`) only gives the planted file's full path. Verified on Windows 10, Python 3.12.10, on 2026-11-29 with harmless stand-ins (a copy of `whoami.exe` saved as `git.exe`, and a two-line text file saved as `git.cmd`): `which` returned `.\git.EXE` and `.\git.CMD`, and the text file ran when started by the absolute path made from that answer. Both stop only when the environment variable `NoDefaultCurrentDirectoryInExePath` is set, which Windows does not set for the app.

In an ordinary launch the app process never changes its current directory, so that directory is the folder the app was launched from, which is normally the project the agent works in. The app looks `git` up this way at several places (Console `@diff`/`@staged` references, the git tools, workspace change tracking, git workspaces, plugin acquisition).

The app needs one way to find a program on `PATH` that cannot return a match from the current directory or from a relative or empty `PATH` entry, on any system, and the `git` lookups the app process makes on Windows must use it. This task builds beside TASK-43170 (draft PR #3830), which covers only programs in the Windows system directory. Other program families from that task's survey are filed as their own tasks.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A shared resolver under `tldw_chatbook/Utils/` finds a program on `PATH` and never returns a match from the current directory or from a relative, drive-relative or empty `PATH` entry, on any system; it does not depend on an environment variable set in the app's own process; the notes say how it searches and why
- [x] #2 For each `git` lookup listed in TASK-43170's survey, whether the app reaches it on Windows and what the process's current directory is there is established from the code and recorded in the notes
- [x] #3 Every `git` lookup the app process reaches on Windows uses the resolver
- [x] #4 Each adopted site has a Windows test that plants a harmless stand-in in the current directory and shows it is not the program chosen; it fails on dev's code, includes a control that the plant bites, and is skipped elsewhere with a stated reason
- [x] #5 The resolver's refusals (relative, drive-relative, empty and current-directory entries, names that are not a plain program name) are tested on every system
- [x] #6 One follow-up task is filed per remaining group from the survey, with its site list and what is still untraced
- [x] #7 Existing tests for the changed modules still pass and `./scripts/preflight.sh` has been run, with its result stated
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce the two measurements (`shutil.which` and a bare-name start picking a stand-in planted in the current directory) before relying on them.
2. Trace each `git` site from TASK-43170's survey: whether Windows reaches it, in which process, and that process's current directory.
3. Write the resolver: split `PATH` itself, keep only fully qualified entries, skip an entry that is the current directory, accept only `.exe` on Windows, and test its refusals on every system.
4. Write the Windows planting tests per site first and see them fail on dev's code, then adopt the resolver at the sites the app process reaches.
5. File one follow-up task per remaining group of the survey.
6. Run the changed modules' tests and preflight; open a draft pull request into dev.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The `git` lookups the app process reaches on Windows now go through one resolver, `tldw_chatbook/Utils/path_programs.py` (`find_path_program`), which never answers from the current directory.

**Measured first** (Windows 10, Python 3.12.10, 2026-11-29). Both of TASK-43170's facts were reproduced with harmless stand-ins: a copy of `whoami.exe` as `git.exe`, and a text `git.cmd`. With `NoDefaultCurrentDirectoryInExePath` absent:
- `shutil.which("git")` returned `.\git.EXE`, also with `path=`, and `.\git.CMD` when only the text file was there.
- Starting the absolute path made from that answer ran the text file.
- A bare-name start ran the stand-in even with `cwd=` elsewhere.

With the variable set, real Git ran in both cases. Python 3.12.10's `ntpath.isabs("\\tools")` is True although that path depends on the current drive.

**How the resolver searches, and why.**
- It splits `PATH` itself instead of calling `shutil.which`, because `which` adds the current directory on Windows whenever that variable is unset.
- It keeps only fully qualified entries (POSIX: absolute; Windows: drive and root, from `ntpath.splitroot`).
- It skips an absolute entry that names the current directory, compared by `samestat` and by normalised spelling.
- On Windows it looks only for `<name>.exe`. Batch files go through `cmd.exe`, which re-parses their arguments, and `PATHEXT` is an environment variable.
- No environment variable is set or consulted for protection.

**Reachability on Windows (AC #2).** The app process's current directory is the launch folder, except a profile launch, which moves it to the profile config's folder (`cli.py:64` → `isolated_restore.select_profile`, `os.chdir` at `:422`).
- Reached, and adopted:
  - `Chat/console_reference_preparation.py:113` and `Chat/console_references.py:419`: a manual Console send with an `@` candidate; Git runs for `@diff`/`@staged`. Measured by the end-to-end test.
  - `Workspaces/change_tracking.py:413`: the Console agent bridge at mount (`console_runtime.py:4742` on dev `3b7af8cd64`, `:4790` on dev `1337f4e2fb`; seen in an import trace), the Settings Workspaces card, Change Review consent, and retention.
  - `Tools/git_tool_impls.py:268`/`:751`: git tool path targets in `local_tool_provider.py:1934` and the code-review reader in `code_review_source.py:1455`/`:1467`/`:1488`, all with no executable.
  - `Workspaces/git_workspace.py:226`: Change Review git modes and agent worktrees.
  - `Notes/file_notes_git_service.py:2863`: built in `TldwCli.__init__`. Discovery measured starting the relative `.\git.CMD`.
- Not changed, each with its reason (TASK-43268):
  - `Tools/workspace_tool_dispatch.py:251`: the worker. Its environment sets the variable and filters `PATH`, `workspace_tool_executor.py:129`-`142`.
  - `Agents/agent_worktree_git.py:48`: refused first by `_read_primitives`.
  - `Plugins/acquisition.py:455`: darwin only.
  - `Workspaces/change_retention.py:130`: unreachable.
  - `Chat/console_voice_process.py:161`: dead code.
  - `Notes/file_notes_git_network.py:1425`/`:2198`: behind `_require_posix`.

Two read-only subagents traced the chains; I checked the gates they cited at the lines given.

**Remote worker bundle.** `git_tool_impls` is in its closure. The lazy import becomes the builder's `ImportError` raise there, on a path the worker never takes, because dispatch passes an executable or refuses first. `Tools/remote_worker_bundle.py` is regenerated: the section and the stamp changed, nothing else. `_git_on_path` joins `_STUB_RAISE_ALLOWED` in `Tests/Tools/test_remote_worker_bundle.py`, beside the PERF-07 precedent. The bundle grows by 13 lines (the helper and its docstring, less `import shutil`); its size ratchet row was raised by exactly that under the owner's standing rule (2026-10-04: raise the row by the change's own lines rather than squeeze unrelated code). The old head's Linux CI had failed on that row (5,877 against 5,864).

**Startup budget (ADR-097).** UI-ready census on this machine (2026-11-29, dev `3b7af8cd64`): dev 1040/1040, this branch 1041; the new resident is `Utils.path_programs`. Deferring `ShadowRepoService`'s lookup to first use was tried and measured, and still read 1041. The Console's mount asks `ChangeTurnTracker.available`, so the lookup runs before ready wherever it lives. The deferral was reverted. Boot import weight is unchanged (686/688). The owner approved the exception ("Approve 1040→1041", 2026-11-29), and the branch carried `MAX_TLDW_MODULES_AT_UI_READY` 1041 with an ADR-097 ledger row until the rebase. **After rebasing onto dev `1337f4e2fb` (2026-12-05) no raise is needed, so none is made:** dev's own limit had moved to 1042 (TASK-40608), and two alternating dev/branch pairs here read dev 1040, 1040 and the branch 1041, 1041 (exactly one module more). The branch fits dev's limit with headroom 1, so the census file and the ADR-097 ledger are dev's, unchanged. The owner's approval allowed at most +1 over dev's limit (relayed 2026-12-05); taking none keeps the guard where dev has it. The old head's Linux CI read 1040 against 1041. `test_console_interaction_helpers_load_only_on_first_use` in the same file failed on dev's code too here on 2026-11-29 ("Recovery required: recovery_scope_uncertain").

**Tests.**
- `Tests/windows_program_planting.py` is a shared helper: it plants either stand-in, proves it bites, and records the image of every started process.
- `Tests/Security/test_git_lookup_planting.py` has 12 Windows cases: 6 sites, each with an `.exe` and a `.cmd` plant.
- `Tests/Utils/test_path_programs.py` covers the resolver's refusals on every system.
- Two existing tests followed the change (`test_git_tool_impls.py`, `test_file_notes_git_commit_integration.py`).

**Evidence** (Windows 10, private test profile, 2026-11-29).
- The 12 planting cases on dev's product code: 12 failed. 6 report that Windows loaded the planted `git.exe`; 6 report that `cmd.exe` was started with the planted `git.CMD`.
- With the change: the planting cases, the resolver tests, `test_remote_worker_bundle.py` and `test_git_tool_impls.py` gave 121 passed and 2 skipped (POSIX-only). The 3 failures are dev's own Windows failures in `test_git_tool_impls.py` (`os.killpg`, POSIX paths, a shell-script fake Git).
- Six mutations of the resolver, each red: relative entries accepted (3 failed); current-directory entry not skipped (3); skip by spelling only (1, the junction test); `ntpath.isabs` in place of drive and root (2); batch files accepted (8); `shutil.which` used (26).
- The 63 non-UI test files that import a changed module, `-n 4`: 2,423 passed, 709 failed, 145 errors. Rerun on dev's code, 835 of the 842 failing node ids also fail there.
  - Of the other 7, one was mine: the bundle's stub-raise allowlist, now fixed.
  - Three passed when rerun serially.
  - Two failed in alternating dev/change pairs on both arms (dev 1 of 3, change 2 of 3, as roughly 60 s timeouts). The resolver picks the same binary and measured 0.095 ms per call against 0.217 ms for `which` plus `abspath`.
- Preflight: 12 of 13 checks pass. "Canvas Mermaid generated assets" needs Python 3.12.11 (3.12.10 here) and reads no file this change touches.
- Ruff 0.16.6: `--select F` clean; the ratchet gate passes.

**After the rebase onto dev `1337f4e2fb`** (2026-12-05, same machine and profile).
- Conflicts: the lessons file (dev's two new end entries kept, this one after them); the bundle (dev's taken and regenerated: only the `git_tool_impls` section and the stamp differ); the census file and the ADR-097 ledger (dev's, see Startup budget).
- Dev added no `git` lookup since the base (grep of `which("git")` and of added `git` starts): the six adopted and six left sites are the same.
- The planting tests, resolver tests, `test_git_tool_impls.py`, `test_remote_worker_bundle.py`, `test_file_notes_git_commit_integration.py`, the census file and the size ratchet, `-n 4`: 394 passed, 3 skipped, 78 failed. Eight were size rows: this change's `file_notes_git_service.py` (raised by its own 4 lines), and seven rows dev itself is over. The other 70 failing nodes also fail on dev's product code (70 of 70).
- All of `Tests/Architecture`, both arms, `-n 4`: 1,530 passed, 68 failed, 6 skipped on each, with the same 68 node ids.
- Preflight (`PYTHON=/c/Python312/python.exe`): 12 of 13 checks pass. The Mermaid check needs 3.12.11; this machine's is 3.12.10.
- Ruff gate: passes with the pinned ruff 0.16.6. The system ruff 0.4.5 that comes first on Git Bash's `PATH` reports rules 0.16.6 does not have.
- Rebased again onto dev `c86bf2528e` (7 commits: run hooks, and #3973's catch-up of the seven size rows dev was over), without conflict; the bundle is still a fresh build. On that tree, the size ratchet, the bundle test, the planting and resolver tests and the census file: 307 passed, 2 skipped, 1 failed (the census helper test, which fails on dev's code too); the census reads 1041/1042.

**Not verified.**
- No Linux or macOS run locally.
- No CI lane runs the Windows cases on a dev pull request.
- `Tests/UI` files that import the changed modules were not run locally.
- The "read" reachability chains were not driven in the app.
- What Windows does with File Notes' relative `.\git.CMD` when the notes root differs from the launch folder was not measured.
- 32-bit Python, `WindowsApps` alias entries and UNC entries were not tried.

**Modified or added files.**
- `Utils/path_programs.py` (new).
- The six adopted modules.
- `Tools/remote_worker_bundle.py`.
- Three new test files and three edited ones.
- `Docs/Architecture/console.md`.
- `Tests/Architecture/test_module_size_ratchet.py`: the bundle's row 5,864 -> 5,875, the exact fresh build (dev 5,862 + this change's 13), under the owner's standing rule (2026-10-04, raise by the change's own lines).
- One lesson in `backlog/docs/lessons-testing-evidence.md`.
- Follow-up tasks TASK-43261 to TASK-43268.
<!-- SECTION:NOTES:END -->
