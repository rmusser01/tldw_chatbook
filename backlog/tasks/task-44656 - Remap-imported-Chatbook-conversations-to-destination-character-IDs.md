---
id: TASK-44656
title: Remap imported Chatbook conversations to destination character IDs
status: Done
assignee:
  - '@codex'
created_date: '2026-12-02 23:01'
updated_date: '2026-12-12 23:52'
labels:
  - code-audit
  - chatbooks
dependencies: []
references:
  - 'tldw_chatbook/Chatbooks/chatbook_importer.py:1247-1268'
  - 'tldw_chatbook/Chatbooks/chatbook_importer.py:1562-1576'
  - 'tldw_chatbook/Chatbooks/chatbook_importer.py:1629-1630'
  - 'tldw_chatbook/Chatbooks/chatbook_importer.py:3117-3143'
  - 'tldw_chatbook/DB/ChaChaNotes_DB.py:873-879'
  - 'tldw_chatbook/DB/ChaChaNotes_DB.py:11244-11260'
documentation:
  - Docs/Development/codebase-audit.md
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Codebase audit AUD-02 (P1) on dev f6f6e6c5a4.

The importer inserts the character before copying its conversation but persists the source database character ID on the conversation. A public export/import probe produced source Nora #2 and destination Nora #3, then associated the imported conversation with unrelated destination Lee #2. A missing destination ID can fail the conversation import.

Source evidence

- tldw_chatbook/Chatbooks/chatbook_importer.py:1247-1268,1562-1576,1629-1630,3117-3143
- tldw_chatbook/DB/ChaChaNotes_DB.py:873-879,11244-11260

Existing work checked

Searched for Chatbook character link remapping, import collisions and wrong-character associations.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Import consistently maps archived identities to the actual destination IDs selected or created under supported conflict policies.
- [x] #2 A conflicting numeric ID cannot associate an imported conversation with an unrelated character.
- [x] #3 Unresolved or omitted character dependencies have explicit, tested import behavior.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: backlog/decisions/057-portable-chatbook-prompt-records.md
Reason: Restore the existing public behavior and ownership contract identified in the audit.

1. Reproduce the triggering behavior through tldw_chatbook/Chatbooks/chatbook_importer.py and add or run the focused regression before modifying production code.
2. Import consistently maps archived identities to the actual destination IDs selected or created under supported conflict policies.
3. Verify the affected public callers and edge cases with the focused tests, including this acceptance outcome: Unresolved or omitted character dependencies have explicit, tested import behavior.
4. Review the patch and publish the fix against dev with verification evidence.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
105 focused tests and two architecture ratchets passed. Six real-SQLite regressions cover included and dependency cards, colliding IDs, Skip, Rename and Replace. A separate legacy mocked suite failed in profile recovery. [Implementation PR #3929](https://github.com/rmusser01/tldw_chatbook/pull/3929).

On December 12, 2026, verified the fix delivered by [#3999](https://github.com/rmusser01/tldw_chatbook/pull/3999) on [dev at abf3c256bf](https://github.com/rmusser01/tldw_chatbook/commit/abf3c256bf6d59cde568090daac2b0a7768e85e0). Focused regression checks passed in `Tests/Chatbooks/test_chatbook_character_round_trip.py`, `Tests/Chatbooks/test_chatbook_importer.py`. No new ADR is needed for this status update. The implementation plan retains the original ADR reference.
<!-- SECTION:NOTES:END -->
