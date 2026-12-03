---
id: TASK-44668
title: Exclude ordinary text from Stats emoji counts
status: To Do
assignee: []
created_date: '2026-12-02 23:01'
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
- [ ] #1 A plain multilingual message contributes zero emoji counts and never appears in the emoji list.
- [ ] #2 Common emoji and supported joined sequences are detected consistently.
- [ ] #3 A SQLite-backed regression covers ordinary multilingual text, emoji and a mixed message.
<!-- AC:END -->
