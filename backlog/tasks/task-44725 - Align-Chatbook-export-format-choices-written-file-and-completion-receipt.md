---
id: TASK-44725
title: 'Align Chatbook export format choices, written file and completion receipt'
status: To Do
assignee: []
created_date: '2026-12-03 01:45'
labels:
  - code-audit
dependencies: []
references:
  - 'tldw_chatbook/UI/Wizards/ChatbookCreationWizard.py:466'
  - 'tldw_chatbook/UI/Wizards/ChatbookCreationWizard.py:988'
  - 'tldw_chatbook/UI/Wizards/ChatbookCreationWizard.py:1017'
  - 'tldw_chatbook/Chatbooks/chatbook_creator.py:525'
  - Tests/UI/test_chatbook_wizard_open_folder.py
documentation:
  - Docs/Development/codebase-audit.md
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remote dev cc4b278db5f5 · audit chatbook-format (P2).

Selecting JSON previewed a .json file. The local creator published a .zip; the wizard then inspected the missing .json and displayed Export Failed. SQLite and Markdown enter the same non-ZIP branch. Retrying can create extra archives.

Select only formats the chosen backend actually writes and use the creator's committed output path for completion, inspection and Open Folder.

Related work and boundaries

PR #3903 covers selection and temporary-path fallback. It does not implement JSON/SQLite/Markdown exporters.

Evidence locations

- tldw_chatbook/UI/Wizards/ChatbookCreationWizard.py:466
- tldw_chatbook/UI/Wizards/ChatbookCreationWizard.py:988
- tldw_chatbook/UI/Wizards/ChatbookCreationWizard.py:1017
- tldw_chatbook/Chatbooks/chatbook_creator.py:525
- Tests/UI/test_chatbook_wizard_open_folder.py
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each selectable backend/format combination previews the extension it commits and reports the actual path on success.
- [ ] #2 A real local export verifies ZIP bytes and the success receipt. Unsupported formats are unavailable or have working exporters; genuine write failures still display failure.
<!-- AC:END -->
