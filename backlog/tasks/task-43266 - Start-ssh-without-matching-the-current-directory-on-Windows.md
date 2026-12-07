---
id: TASK-43266
title: Start ssh without matching the current directory on Windows
status: To Do
assignee: []
created_date: '2026-11-29T20:10:00Z'
updated_date: '2026-11-29T20:10:00Z'
labels:
  - security
  - windows
  - remote
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remote workspaces and plugin acquisition start `ssh` by its default bare name or by what `shutil.which` returned.

Found by the survey in TASK-43170 (draft PR #3830, section "Other programs started by name") and carried over by TASK-43260, which made the `git` lookups the app process makes on Windows use `tldw_chatbook/Utils/path_programs.py` (`find_path_program`). Measured on Windows 10, Python 3.12.10, 2026-11-29, with harmless stand-ins: a program started by bare name, and `shutil.which` (also with an explicit `path=`), pick a same-named `.exe` or `.cmd` from the current directory before `PATH`; making the answer absolute only gives the planted file's full path; and a planted text `.cmd` runs. Both stop only when `NoDefaultCurrentDirectoryInExePath` is set, which Windows does not set for the app. The app process's current directory is the folder it was launched from (a profile launch moves it to the profile's config folder, `Backup_Recovery/isolated_restore.py:422`). Line numbers are at dev `3b7af8cd64`.

Sites:

- `Tools/remote_workspace_transport.py:279` (default `ssh_bin="ssh"`, used at `:365`, `:616`, `:660`); presence check at `:129`
- `Tools/remote_binding_locator.py:373`
- `Plugins/acquisition.py:731` (`which("ssh")`; acquisition is darwin-only today, `Plugins/runtime_owner.py:65`)
- `Notes/file_notes_git_network.py:1720` (`which("ssh", path=...)`; POSIX-only, `_require_posix` at `:2784`)

Not traced: What callers pass as `ssh_bin`, and whether Windows reaches the remote transport, was not traced.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 For each listed site, whether the app reaches it on Windows and what its callers pass is recorded
- [ ] #2 Every reached site starts `ssh` found through `find_path_program` or a configured absolute path
- [ ] #3 Each changed site has a Windows test that plants a harmless stand-in in the current directory (`Tests/windows_program_planting.py`), shows the plant bites, and shows it is not the program started; it fails before the change and is skipped elsewhere with a stated reason
<!-- AC:END -->
