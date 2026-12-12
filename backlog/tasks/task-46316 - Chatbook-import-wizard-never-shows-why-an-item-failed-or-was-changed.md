---
id: TASK-46316
title: Chatbook import wizard never shows why an item failed or was changed
status: To Do
assignee: []
created_date: '2026-12-12 10:16'
labels:
  - chatbooks
  - import
  - ui
  - bug
  - follow-up
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
After a Chatbook import, the wizard's completion panel shows counts ("9 of 10 item(s) imported") but never the reason an item failed or was changed. The reason exists: the importer records it in `ImportStatus.warnings` (`Chatbooks/chatbook_importer.py:426-428`), and it goes only to the log.

On origin/dev 87e7233194, warnings the user never sees include:
- `Note file not found: <path>` and `Note metadata not found for ID: ...`, each counted as a failed note (line 2722-2741);
- `Conversation file not found: ...` (line 1486);
- `Conversation ... imported without its character because the associated card was not imported.` (line 1575);
- `Exact tool continuation was discarded for message N.` (line 1730, 2524);
- skipped or missing attachments (line 2568-2592).

The wizard's own comment says `status.warnings` "renders nowhere" (`UI/Wizards/ChatbookImportWizard.py:196-199`). It fixed this only for unsupported item types, by moving them into their own field. The server-import path builds an `ImportStatus` from the job's counts and reads no warnings either (around line 1216-1234).

Source: local review of PR #4116 (TASK-34000.81), 2026-12-12; that PR's follow-up list names this.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 When an import records warnings, the completion panel shows them, or a short count with a way to see them all
- [ ] #2 A failed note's reason is shown with the note's name, not the temporary extraction path
- [ ] #3 Warning text is rendered literally (it can hold titles and file names), following the repo's markup rule
- [ ] #4 An import with no warnings looks as it does today
- [ ] #5 A test importing a bundle with a missing note file fails on dev and passes with the fix
<!-- AC:END -->
