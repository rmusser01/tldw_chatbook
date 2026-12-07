---
id: TASK-43268
title: Decide the git lookups TASK-43260 left on shutil.which
status: To Do
assignee: []
created_date: '2026-11-29T20:10:00Z'
updated_date: '2026-11-29T20:10:00Z'
labels:
  - security
  - git
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-43260 converted the `git` lookups the app process reaches on Windows. The others were left as they are, each for a recorded reason; this task decides whether each should still change, for POSIX's relative and empty `PATH` entries or as defence in depth.

Found by the survey in TASK-43170 (draft PR #3830, section "Other programs started by name") and carried over by TASK-43260, which made the `git` lookups the app process makes on Windows use `tldw_chatbook/Utils/path_programs.py` (`find_path_program`). Measured on Windows 10, Python 3.12.10, 2026-11-29, with harmless stand-ins: a program started by bare name, and `shutil.which` (also with an explicit `path=`), pick a same-named `.exe` or `.cmd` from the current directory before `PATH`; making the answer absolute only gives the planted file's full path; and a planted text `.cmd` runs. Both stop only when `NoDefaultCurrentDirectoryInExePath` is set, which Windows does not set for the app. The app process's current directory is the folder it was launched from (a profile launch moves it to the profile's config folder, `Backup_Recovery/isolated_restore.py:422`). Line numbers are at dev `3b7af8cd64`.

Sites:

- `Tools/workspace_tool_dispatch.py:251`: the workspace worker. Its environment sets `NoDefaultCurrentDirectoryInExePath=1` and drops relative `PATH` entries and those inside the root (`Tools/workspace_tool_executor.py:129`-`142`), so the current directory is not searched; that rests on an environment variable. The module is in the remote worker bundle, so changing it changes `Tools/remote_worker_bundle.py` (`BUNDLE_MODULES` would gain `Utils.path_programs`), and the remote copy runs on the remote host
- `Agents/agent_worktree_git.py:48`: `which("git", path=os.defpath)`; on Windows `os.defpath` is `.;C:\bin`. Not reached on Windows: `agent_worktree_recovery.py` refuses first (`_read_primitives`, `_primitives` at `:129`-`:141`)
- `Plugins/acquisition.py:455`: not reached on Windows: `Plugins/runtime_owner.py:65` requires darwin
- `Workspaces/change_retention.py:130`: bare `git` fallback, unreachable because `run_retention_for_app` returns when the service is unavailable (`:228`)
- `Chat/console_voice_process.py:161`: bare `git rev-parse`, dead: no caller passes `checkout_identity`
- `Notes/file_notes_git_network.py:1425`, `:2198`: `which("git", path=...)`, behind `_require_posix` (`:2784`)
- `Workspaces/change_tracking.py` `ShadowRepoService.available`: `shutil.which(self._git)` fallback, which only a bare-name test override can reach

Not traced: Whether the remote host's own `PATH` can hold relative entries for the bundled worker was not checked.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each listed site is either converted to `find_path_program` with a test, or recorded as left with the reason
- [ ] #2 If the worker or the bundle changes, the regenerated bundle passes its drift guard and the change says what remote hosts now run
<!-- AC:END -->
