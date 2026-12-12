---
id: TASK-46318
title: Chatbook export drops a note whose title holds a control character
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
A note whose title contains a control character cannot be exported. `sanitize_filename` (`Utils/text.py:17-30` on origin/dev 87e7233194) removes only `<>:"/\|?*`, so the exporter (`Chatbooks/chatbook_creator.py:1516-1517`) passes control characters into the file name. NUL fails on every OS, and characters 1-31 fail on Windows. The note is then logged and left out (line 1562-1563).

Probe, 2026-12-12, Windows 10.0.19045: opening `a\x01b.md` for writing raised OSError 22, and `a\x00b.md` raised ValueError ("embedded null character").

Titles can pick up such characters from pasted or imported text. PR #4116 (TASK-34000.81) does not change this, and its follow-up list names it. How a skipped note is reported to the user is TASK-46314. This task is about not skipping it.

Source: local review of PR #4116 (TASK-34000.81), 2026-12-12.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A note whose title holds NUL or any character 1-31 exports on Windows, macOS and Linux, and re-imports with its title and content intact
- [ ] #2 Two titles that differ only in such characters still get distinct file names
- [ ] #3 A test with such titles fails on dev and passes with the fix
<!-- AC:END -->
