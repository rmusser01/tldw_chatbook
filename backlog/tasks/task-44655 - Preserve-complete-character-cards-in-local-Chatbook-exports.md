---
id: TASK-44655
title: Preserve complete character cards in local Chatbook exports
status: Done
assignee:
  - '@codex'
created_date: '2026-12-02 23:00'
updated_date: '2026-12-12 23:52'
labels:
  - code-audit
  - chatbooks
dependencies: []
references:
  - 'tldw_chatbook/Chatbooks/chatbook_creator.py:1612-1628'
  - 'tldw_chatbook/Chatbooks/chatbook_creator.py:2121-2141'
  - 'tldw_chatbook/Chatbooks/chatbook_importer.py:3012-3019'
  - 'tldw_chatbook/Chatbooks/chatbook_importer.py:3077-3102'
  - 'tldw_chatbook/Chatbooks/chatbook_importer.py:3135-3143'
documentation:
  - Docs/Development/codebase-audit.md
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Codebase audit AUD-01 (P1) on dev f6f6e6c5a4.

Explicitly selected characters and automatically included Conversation dependencies both write a stub to the ZIP. An actual export and fresh SQLite import reported success while losing the original greeting and other portable card fields. Both export paths collect the full row and discard it before serialization.

Source evidence

- tldw_chatbook/Chatbooks/chatbook_creator.py:1612-1628,2121-2141
- tldw_chatbook/Chatbooks/chatbook_importer.py:3012-3019,3077-3102,3135-3143

Existing work checked

TASK-33926 covers portraits from server-produced archives and TASK-1744 covers prompt assembly.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 One portable serializer serves both selection paths under the existing archive contract.
- [x] #2 A real export and fresh import preserves the greeting, scenario, example dialogue, alternate greetings, tags, supported card metadata and portrait when present.
- [x] #3 Minimal character JSON from older archives still imports.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: backlog/decisions/057-portable-chatbook-prompt-records.md
Reason: Restore the existing public behavior and ownership contract identified in the audit.

1. Reproduce the triggering behavior through tldw_chatbook/Chatbooks/chatbook_creator.py and add or run the focused regression before modifying production code.
2. One portable serializer serves both selection paths under the existing archive contract.
3. Verify the affected public callers and edge cases with the focused tests, including this acceptance outcome: Minimal character JSON from older archives still imports.
4. Review the patch and publish the fix against dev with verification evidence.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
105 focused tests and two architecture ratchets passed. Six real-SQLite regressions cover included and dependency cards, colliding IDs, Skip, Rename and Replace. A separate legacy mocked suite failed in profile recovery. [Implementation PR #3929](https://github.com/rmusser01/tldw_chatbook/pull/3929).

On December 12, 2026, verified the fix delivered by [#3999](https://github.com/rmusser01/tldw_chatbook/pull/3999) on [dev at abf3c256bf](https://github.com/rmusser01/tldw_chatbook/commit/abf3c256bf6d59cde568090daac2b0a7768e85e0). Focused regression checks passed in `Tests/Chatbooks/test_chatbook_character_round_trip.py`, `Tests/Chatbooks/test_chatbook_importer.py`. No new ADR is needed for this status update. The implementation plan retains the original ADR reference.
<!-- SECTION:NOTES:END -->
