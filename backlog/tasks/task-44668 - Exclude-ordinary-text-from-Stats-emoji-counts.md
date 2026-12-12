---
id: TASK-44668
title: Exclude ordinary text from Stats emoji counts
status: Done
assignee:
  - '@codex'
created_date: '2026-12-02 23:01'
updated_date: '2026-12-12 23:52'
labels:
  - code-audit
  - stats
dependencies: []
references:
  - 'tldw_chatbook/Stats/user_statistics.py:592-640'
  - 'tldw_chatbook/UI/Screens/stats_screen.py:456-461'
documentation:
  - Docs/Development/codebase-audit.md
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Codebase audit AUD-14 (P2) on dev f6f6e6c5a4.

The emoji pattern includes a contiguous range from U+24C2 to U+1F251, covering ordinary writing systems. A real in-memory SQLite run reported 100 percent emoji use for a plain Chinese message and put the entire message in the top emoji list.

Source evidence

- tldw_chatbook/Stats/user_statistics.py:592-640
- tldw_chatbook/UI/Screens/stats_screen.py:456-461

Existing work checked

Searched Stats emoji counts, CJK, false positives, and the UserStatistics symbol.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A plain multilingual message contributes zero emoji counts and never appears in the emoji list.
- [x] #2 Common emoji and supported joined sequences are detected consistently.
- [x] #3 A SQLite-backed regression covers ordinary multilingual text, emoji and a mixed message.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: N/A
Reason: Restore the existing public behavior and ownership contract identified in the audit.

1. Reproduce the triggering behavior through tldw_chatbook/Stats/user_statistics.py and add or run the focused regression before modifying production code.
2. A plain multilingual message contributes zero emoji counts and never appears in the emoji list.
3. Verify the affected public callers and edge cases with the focused tests, including this acceptance outcome: A SQLite-backed regression covers ordinary multilingual text, emoji and a mixed message.
4. Review the patch and publish the fix against dev with verification evidence.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Seven real-database and Stats screen tests passed. Dev reported 100% for Chinese and Korean text. With the fix the multilingual-only rate is zero, repeats count individually and the mounted card shows 50.0% with the exact joined favorite. [Implementation PR #3962](https://github.com/rmusser01/tldw_chatbook/pull/3962).

On December 12, 2026, verified the fix delivered by [#4001](https://github.com/rmusser01/tldw_chatbook/pull/4001) on [dev at abf3c256bf](https://github.com/rmusser01/tldw_chatbook/commit/abf3c256bf6d59cde568090daac2b0a7768e85e0). Focused regression checks passed in `Tests/Stats/test_user_statistics_db_api.py`. The existing plan applies. Closing this record changes no architecture.
<!-- SECTION:NOTES:END -->
