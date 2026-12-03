---
id: TASK-44727
title: Find audiobook source Notes and Conversations beyond the first 100 rows
status: To Do
assignee: []
created_date: '2026-12-03 01:46'
labels:
  - code-audit
dependencies: []
references:
  - 'tldw_chatbook/UI/STTS_Window.py:637'
  - 'tldw_chatbook/UI/STTS_Window.py:747'
  - 'tldw_chatbook/Widgets/conversation_selection_dialog.py:246'
documentation:
  - Docs/Development/codebase-audit.md
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remote dev cc4b278db5f5 · audit speech-catalog (P2).

Speech Lab requests one 100-row page for each picker, then filters only those rows in memory. With 105 real records per source, searching an omitted title in either mounted picker produced zero matches.

Search or page at the Note/Conversation owner while preserving selection by original ID. Retain bounded per-page work for large collections.

Related work and boundaries

TASK-19576/TASK-16471 cover retrieval/selection. PR #3917 concerns the subsequently edited chapters. TASK-36130 covers truncation after a document has been selected.

Evidence locations

- tldw_chatbook/UI/STTS_Window.py:637
- tldw_chatbook/UI/STTS_Window.py:747
- tldw_chatbook/Widgets/conversation_selection_dialog.py:246
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Both pickers can find and select a uniquely titled record beyond row 100 and still find first-page records.
- [ ] #2 With 1,000 records, an initial load or individual result page materializes at most the page limit; tests assert results and rows read for later-page selection and empty searches.
<!-- AC:END -->
