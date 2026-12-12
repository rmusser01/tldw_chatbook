---
id: TASK-44725
title: 'Align Chatbook export format choices, written file and completion receipt'
status: Done
assignee:
  - '@codex'
created_date: '2026-12-03 01:45'
updated_date: '2026-12-12 23:52'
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
- [x] #1 Each selectable backend/format combination previews the extension it commits and reports the actual path on success.
- [x] #2 A real local export verifies ZIP bytes and the success receipt. Unsupported formats are unavailable or have working exporters; genuine write failures still display failure.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: backlog/decisions/057-portable-chatbook-prompt-records.md
Reason: Restore the existing public behavior and ownership contract identified in the audit.

1. Reproduce the triggering behavior through tldw_chatbook/UI/Wizards/ChatbookCreationWizard.py and add or run the focused regression before modifying production code.
2. Select only formats the chosen backend actually writes and use the creator's committed output path for completion, inspection and Open Folder.
3. Verify the affected public callers and edge cases with the focused tests, including this acceptance outcome: A real local export verifies ZIP bytes and the success receipt. Unsupported formats are unavailable or have working exporters; genuine write failures still display failure.
4. Review the patch and publish the fix against dev with verification evidence.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
All 21 targeted tests passed. Four regressions cover the supported backend options, real portable archive contents, effective filename and failed publication. [Implementation PR #3936](https://github.com/rmusser01/tldw_chatbook/pull/3936).

On December 12, 2026, verified the fix delivered by [#4002](https://github.com/rmusser01/tldw_chatbook/pull/4002) on [dev at abf3c256bf](https://github.com/rmusser01/tldw_chatbook/commit/abf3c256bf6d59cde568090daac2b0a7768e85e0). Focused regression checks passed in `Tests/Chatbooks/test_chatbook_wizard_export_capabilities.py`. No new ADR is needed for this status update. The implementation plan retains the original ADR reference.
<!-- SECTION:NOTES:END -->
