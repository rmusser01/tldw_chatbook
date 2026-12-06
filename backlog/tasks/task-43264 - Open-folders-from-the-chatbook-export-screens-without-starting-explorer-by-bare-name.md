---
id: TASK-43264
title: Open folders from the chatbook export screens without starting explorer by bare name
status: To Do
assignee: []
created_date: '2026-11-29T20:10:00Z'
updated_date: '2026-11-29T20:10:00Z'
labels:
  - security
  - windows
  - ui
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The two "open folder" buttons start `explorer` by bare name on Windows. `explorer.exe` lives in the Windows directory, which Windows searches after the current directory, so a same-named file in the launch folder runs when the button is pressed.

Found by the survey in TASK-43170 (draft PR #3830, section "Other programs started by name") and carried over by TASK-43260, which made the `git` lookups the app process makes on Windows use `tldw_chatbook/Utils/path_programs.py` (`find_path_program`). Measured on Windows 10, Python 3.12.10, 2026-11-29, with harmless stand-ins: a program started by bare name, and `shutil.which` (also with an explicit `path=`), pick a same-named `.exe` or `.cmd` from the current directory before `PATH`; making the answer absolute only gives the planted file's full path; and a planted text `.cmd` runs. Both stop only when `NoDefaultCurrentDirectoryInExePath` is set, which Windows does not set for the app. The app process's current directory is the folder it was launched from (a profile launch moves it to the profile's config folder, `Backup_Recovery/isolated_restore.py:422`). Line numbers are at dev `3b7af8cd64`.

Sites:

- `UI/ChatbookExportManagementWindow.py:1168`
- `UI/Wizards/ChatbookCreationWizard.py:1102`

Not traced: `UI/Screens/chat_screen.py:19105` already uses `os.startfile` for the same job; whether that suits both buttons (it opens the folder with its registered handler) or the Windows directory should be asked of Win32 (`GetWindowsDirectoryW`, beside TASK-43170's `Utils/windows_system_programs.py`) is the design question. Neither was measured.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Both buttons open the folder without a bare-name program start on Windows; the notes say which mechanism was chosen and why
- [ ] #2 Each changed site has a Windows test that plants a harmless stand-in in the current directory (`Tests/windows_program_planting.py`), shows the plant bites, and shows it is not the program started; it fails before the change and is skipped elsewhere with a stated reason
<!-- AC:END -->
