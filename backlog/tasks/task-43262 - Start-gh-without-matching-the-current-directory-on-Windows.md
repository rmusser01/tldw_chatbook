---
id: TASK-43262
title: Start gh without matching the current directory on Windows
status: To Do
assignee: []
created_date: '2026-11-29T20:10:00Z'
updated_date: '2026-11-29T20:10:00Z'
labels:
  - security
  - windows
  - workspaces
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The workspace environment status starts `gh` by bare name. It passes `cwd=` the workspace, but Windows searches the app's own current directory, so that argument does not protect it.

Found by the survey in TASK-43170 (draft PR #3830, section "Other programs started by name") and carried over by TASK-43260, which made the `git` lookups the app process makes on Windows use `tldw_chatbook/Utils/path_programs.py` (`find_path_program`). Measured on Windows 10, Python 3.12.10, 2026-11-29, with harmless stand-ins: a program started by bare name, and `shutil.which` (also with an explicit `path=`), pick a same-named `.exe` or `.cmd` from the current directory before `PATH`; making the answer absolute only gives the planted file's full path; and a planted text `.cmd` runs. Both stop only when `NoDefaultCurrentDirectoryInExePath` is set, which Windows does not set for the app. The app process's current directory is the folder it was launched from (a profile launch moves it to the profile's config folder, `Backup_Recovery/isolated_restore.py:422`). Line numbers are at dev `3b7af8cd64`.

Sites:

- `Workspaces/environment_status.py:85`: bare `gh`

Not traced: Which screen or action reaches it on Windows was not traced.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Whether the app reaches the site on Windows is established from the code and recorded
- [ ] #2 `gh` is found through `find_path_program` and started by absolute path; a missing `gh` reads as unavailable, as today
- [ ] #3 Each changed site has a Windows test that plants a harmless stand-in in the current directory (`Tests/windows_program_planting.py`), shows the plant bites, and shows it is not the program started; it fails before the change and is skipped elsewhere with a stated reason
<!-- AC:END -->
