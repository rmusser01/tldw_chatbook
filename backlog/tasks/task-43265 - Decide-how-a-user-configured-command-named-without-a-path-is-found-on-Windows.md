---
id: TASK-43265
title: Decide how a user-configured command named without a path is found on Windows
status: To Do
assignee: []
created_date: '2026-11-29T20:10:00Z'
updated_date: '2026-11-29T20:10:00Z'
labels:
  - security
  - windows
  - design
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Several features start a command the user configured, as written. If the setting is a bare name (`npx`, `python`), Windows resolves it through the same search, current directory first. Unlike a fixed program name, the value is the user's, so the fix is a decision: resolve bare names through `find_path_program`, require absolute paths, or warn.

Found by the survey in TASK-43170 (draft PR #3830, section "Other programs started by name") and carried over by TASK-43260, which made the `git` lookups the app process makes on Windows use `tldw_chatbook/Utils/path_programs.py` (`find_path_program`). Measured on Windows 10, Python 3.12.10, 2026-11-29, with harmless stand-ins: a program started by bare name, and `shutil.which` (also with an explicit `path=`), pick a same-named `.exe` or `.cmd` from the current directory before `PATH`; making the answer absolute only gives the planted file's full path; and a planted text `.cmd` runs. Both stop only when `NoDefaultCurrentDirectoryInExePath` is set, which Windows does not set for the app. The app process's current directory is the folder it was launched from (a profile launch moves it to the profile's config folder, `Backup_Recovery/isolated_restore.py:422`). Line numbers are at dev `3b7af8cd64`.

Sites:

- `MCP/client.py:1634` (after `screen_spawn_command`)
- `ACP_Interop/runtime_process.py:203`
- `Agents/run_hooks.py:777` and `Agents/hooks_v2/command_executor.py:282` (hook argv; neither launches on Windows today, per TASK-43170)
- `Event_Handlers/LLM_Management_Events/server_lifecycle.py:669`
- `Image_Generation/adapters/stable_diffusion_cpp_adapter.py:116`
- `TTS/audio_cpp_supervisor.py:480`
- `UI/LLM_Management/vllm_setup.py:527`, `:545`

Not traced: Whether each setting requires, produces or merely accepts an absolute path was not checked, nor which of them Windows reaches.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 For each listed site, what values the setting accepts and whether Windows reaches it is recorded
- [ ] #2 One rule for bare-name configured commands is chosen with the owner and recorded in the notes
- [ ] #3 Each reached site follows that rule, with a Windows planting test where it starts a program
<!-- AC:END -->
