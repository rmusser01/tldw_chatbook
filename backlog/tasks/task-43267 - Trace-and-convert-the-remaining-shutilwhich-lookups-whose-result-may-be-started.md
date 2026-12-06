---
id: TASK-43267
title: Trace and convert the remaining shutil.which lookups whose result may be started
status: To Do
assignee: []
created_date: '2026-11-29T20:10:00Z'
updated_date: '2026-11-29T20:10:00Z'
labels:
  - security
  - windows
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The survey listed `shutil.which` lookups whose result is shown, checked or possibly started, and starts whose argv source it did not follow. None is in another follow-up group; this task keeps them from being lost.

Found by the survey in TASK-43170 (draft PR #3830, section "Other programs started by name") and carried over by TASK-43260, which made the `git` lookups the app process makes on Windows use `tldw_chatbook/Utils/path_programs.py` (`find_path_program`). Measured on Windows 10, Python 3.12.10, 2026-11-29, with harmless stand-ins: a program started by bare name, and `shutil.which` (also with an explicit `path=`), pick a same-named `.exe` or `.cmd` from the current directory before `PATH`; making the answer absolute only gives the planted file's full path; and a planted text `.cmd` runs. Both stop only when `NoDefaultCurrentDirectoryInExePath` is set, which Windows does not set for the app. The app process's current directory is the folder it was launched from (a profile launch moves it to the profile's config folder, `Backup_Recovery/isolated_restore.py:422`). Line numbers are at dev `3b7af8cd64`.

Sites:

- `Event_Handlers/LLM_Management_Events/llm_management_events_ollama.py:176`; `UI/LLM_Management_Window.py:864`, `:905`, `:962` (`which("ollama")` and similar, put in a path field; what starts it later not traced)
- `UI/Speech/settings_speech_tts.py:1415` (`audiocpp_server`); `UI/LLM_Management/vllm_setup.py:666` (a Python environment)
- `Tools/raw_cli_executor.py:533` (`pwsh` / `powershell` / `cmd.exe` through an injected lookup, then made absolute)
- `LLM_Management/snapshot_admission.py:718`; `MCP/local_control_service.py:318`, `:328`; `Plugins/hooks.py:450` (`which(name, path=...)`)
- `Skills_Interop/skill_script_runner.py:201` (`which(name, path="/usr/bin:/bin")`; its support check at `:150` answers False on Windows)
- Presence checks that can report a planted file as installed: `UI/Settings_Modules/settings_image_gen_defaults.py:945`, `UI/Settings_Modules/settings_video_gen_defaults.py:211`
- Starts whose argv source was not followed: `Backup_Recovery/recovery_restart.py:64`, `Chat/console_trace_regex_worker.py:203`, `Chunking/lab_runner.py:446`, `Notes/git_process_containment.py:190`, `:1167`, `Notes/file_notes_git_service.py:1988`, `Skills_Interop/skill_script_runner.py:448`, `Tools/remote_session_worker.py:231`, `Tools/remote_workspace_executor.py:529`, `Tools/workspace_tool_executor.py:1799`, `:1810`, `Workspaces/project_index/lifetime.py:224`, `Workspaces/change_tracking.py:576`
- Bare names on paths that look POSIX-only, gate not checked: `app_lifecycle.py:1241` (`killall afplay`), `Web_Server/artifact_share_manifest.py:333` (`ps`)

Not traced: Everything above: each entry needs its reachability and argv source traced first.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each listed site is classified, with the code that shows it: started on Windows, shown or checked only, or not reached on Windows
- [ ] #2 Every site whose result is started on Windows uses `find_path_program` or an absolute path, with a Windows planting test
- [ ] #3 Presence checks that decide whether a feature is offered use the same lookup as the start they guard
<!-- AC:END -->
