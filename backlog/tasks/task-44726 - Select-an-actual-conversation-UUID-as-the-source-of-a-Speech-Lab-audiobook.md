---
id: TASK-44726
title: Select an actual conversation UUID as the source of a Speech Lab audiobook
status: Done
assignee:
  - '@codex'
created_date: '2026-12-03 01:45'
updated_date: '2026-12-12 23:52'
labels:
  - code-audit
dependencies: []
references:
  - 'tldw_chatbook/Widgets/conversation_selection_dialog.py:256'
  - 'tldw_chatbook/UI/STTS_Window.py:747'
  - 'tldw_chatbook/Chat/chat_conversation_service.py:443'
documentation:
  - Docs/Development/codebase-audit.md
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remote dev cc4b278db5f5 · audit speech-uuid (P1).

The audiobook picker serializes a conversation UUID in its radio button ID, then attempts int() on selection. Selecting a real SQLite conversation via the keyboard left the selected ID unset and generation disabled.

Return the original conversation identity from the choice and pass it through the Speech Lab callback.

Related work and boundaries

TASK-16470 addresses pointer geometry with numeric fixture IDs. PR #3917 changes chapter controls.

Evidence locations

- tldw_chatbook/Widgets/conversation_selection_dialog.py:256
- tldw_chatbook/UI/STTS_Window.py:747
- tldw_chatbook/Chat/chat_conversation_service.py:443
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Selecting a persisted UUID conversation by keyboard or pointer returns that exact identifier and enables generation.
- [x] #2 Cancellation clears the selection. Existing supported numeric fixtures/records continue to work without coercing UUIDs.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: N/A
Reason: Restore the existing public behavior and ownership contract identified in the audit.

1. Reproduce the triggering behavior through tldw_chatbook/Widgets/conversation_selection_dialog.py and add or run the focused regression before modifying production code.
2. Return the original conversation identity from the choice and pass it through the Speech Lab callback.
3. Verify the affected public callers and edge cases with the focused tests, including this acceptance outcome: Cancellation clears the selection. Existing supported numeric fixtures/records continue to work without coercing UUIDs.
4. Review the patch and publish the fix against dev with verification evidence.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
15 mounted UI tests, nine Notes search tests and two source-to-Generate tests passed, including late source matches, stable UUIDs and bulk selection. Ten paging/dialog tests additionally verified that original Note title/body and Conversation title/model labels preserve literal bracketed text. [Implementation PR #3956](https://github.com/rmusser01/tldw_chatbook/pull/3956).

On December 12, 2026, verified the fix delivered by [#4002](https://github.com/rmusser01/tldw_chatbook/pull/4002) on [dev at abf3c256bf](https://github.com/rmusser01/tldw_chatbook/commit/abf3c256bf6d59cde568090daac2b0a7768e85e0). Focused regression checks passed in `Tests/UI/test_audiobook_source_picker_paging.py`. The existing plan applies. Closing this record changes no architecture.
<!-- SECTION:NOTES:END -->
