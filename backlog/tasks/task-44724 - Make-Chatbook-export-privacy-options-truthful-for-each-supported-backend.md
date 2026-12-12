---
id: TASK-44724
title: Make Chatbook export privacy options truthful for each supported backend
status: Done
assignee:
  - '@codex'
created_date: '2026-12-03 01:44'
updated_date: '2026-12-12 23:52'
labels:
  - code-audit
dependencies: []
references:
  - 'tldw_chatbook/UI/Wizards/ChatbookCreationWizard.py:511'
  - 'tldw_chatbook/UI/Wizards/ChatbookCreationWizard.py:819'
  - 'tldw_chatbook/UI/Wizards/ChatbookCreationWizard.py:943'
  - 'tldw_chatbook/Chatbooks/chatbook_creator.py:1029'
  - Tests/Chatbooks/test_chatbook_wizard_blocking_work_off_event_loop.py
documentation:
  - Docs/Development/codebase-audit.md
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remote dev cc4b278db5f5 · audit chatbook-privacy (P1).

The wizard offers Anonymize user names and Remove sensitive data. A real local SQLite-backed ZIP completed with both checked and retained two synthetic private provider continuation records. The local path maps anonymization only to character inclusion, and neither backend receives a scrub request.

Advertise only transformations the selected exporter can enforce. Disable unsupported promises or implement the promised transformation end to end.

Related work and boundaries

PR #3903 handles picker paging/export fallback. These promises affect the contents of an archive people may share.

Evidence locations

- tldw_chatbook/UI/Wizards/ChatbookCreationWizard.py:511
- tldw_chatbook/UI/Wizards/ChatbookCreationWizard.py:819
- tldw_chatbook/UI/Wizards/ChatbookCreationWizard.py:943
- tldw_chatbook/Chatbooks/chatbook_creator.py:1029
- Tests/Chatbooks/test_chatbook_wizard_blocking_work_off_event_loop.py
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 When a privacy control is offered and enabled, examination of a real exported archive proves that the promised names or sensitive records are absent.
- [x] #2 Unsupported options cannot convey that protection is active, including on the server route. Local export still retains the documented portable character dependencies when appropriate.
- [x] #3 Tests exercise the wizard-to-archive path with synthetic identifiable content and the capability contract for each backend.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: backlog/decisions/057-portable-chatbook-prompt-records.md
Reason: Restore the existing public behavior and ownership contract identified in the audit.

1. Reproduce the triggering behavior through tldw_chatbook/UI/Wizards/ChatbookCreationWizard.py and add or run the focused regression before modifying production code.
2. Advertise only transformations the selected exporter can enforce. Disable unsupported promises or implement the promised transformation end to end.
3. Verify the affected public callers and edge cases with the focused tests, including this acceptance outcome: Tests exercise the wizard-to-archive path with synthetic identifiable content and the capability contract for each backend.
4. Review the patch and publish the fix against dev with verification evidence.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
All 21 targeted tests passed. Four regressions cover the supported backend options, real portable archive contents, effective filename and failed publication. [Implementation PR #3936](https://github.com/rmusser01/tldw_chatbook/pull/3936).

On December 12, 2026, verified the fix delivered by [#4002](https://github.com/rmusser01/tldw_chatbook/pull/4002) on [dev at abf3c256bf](https://github.com/rmusser01/tldw_chatbook/commit/abf3c256bf6d59cde568090daac2b0a7768e85e0). Focused regression checks passed in `Tests/Chatbooks/test_chatbook_wizard_export_capabilities.py`. No new ADR is needed for this status update. The implementation plan retains the original ADR reference.
<!-- SECTION:NOTES:END -->
