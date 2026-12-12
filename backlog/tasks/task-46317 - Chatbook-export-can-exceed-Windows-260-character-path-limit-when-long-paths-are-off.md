---
id: TASK-46317
title: Chatbook export can exceed the Windows 260-character path limit when long paths are off
status: To Do
assignee: []
created_date: '2026-12-12 10:16'
labels:
  - chatbooks
  - export
  - windows
  - bug
  - follow-up
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On Windows with long paths turned off (the default unless `LongPathsEnabled` is set), a file path longer than 260 characters cannot be created. The Chatbook exporter writes each note to a per-run folder under its temporary directory: `tempfile.mkdtemp(prefix=f"chatbook_{timestamp}_", dir=self.temp_dir)` (`Chatbooks/chatbook_creator.py:335-336` on origin/dev 87e7233194), then `notes/` and a file named from the title (line 1516-1517). A configured temporary directory deep in the user's folders, plus a long title, goes past 260 characters. That note is then logged and left out of the bundle (line 1562-1563).

PR #4116 (TASK-34000.81) caps the file name at 255 bytes, the per-component limit; on dev a longer name fails on every OS (probe here: a 264-character name raised OSError 22). The cap does not bound the full path, and the PR's follow-up list names this case.

Not reproduced here: this machine has `LongPathsEnabled = 1`, and a 286-character path wrote without error.

How a skipped note is reported to the user is TASK-46314. This task is about not skipping it.

Source: local review of PR #4116 (TASK-34000.81), 2026-12-12.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 On Windows with long paths off, a note with a long title exports and re-imports with its content, even when the export's temporary folder is deep
- [ ] #2 Notes whose names were shortened to fit still get distinct file names
- [ ] #3 A test that simulates the 260-character limit (or runs on such a system) fails on dev and passes with the fix
<!-- AC:END -->
