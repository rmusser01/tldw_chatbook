---
id: TASK-46104
title: 'Decisions index: rows outside any table, duplicate and stale status rows, and no unindexed-ADR check'
status: To Do
assignee: []
created_date: '2026-12-10 23:00'
labels:
  - docs
  - adr
dependencies:
  - TASK-44964
references:
  - backlog/decisions/README.md
  - scripts/check_adr_numbers.py
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
backlog/decisions/README.md has drifted on dev. 47 rows render as plain text with no table header: 35 in blank-line groups after the main table and 12 under "## Naming". ADR-286 has two rows with different statuses, and the ADR-208 row has no Status column. In the ADR files, ADR-171, 322 and 349 carry a stale second "Proposed" status line, and ADR-370, 371 and 372 have no Status field. No checker fails when an NNN-*.md file has no index row. That is how 157 decision files (158 counting 000-template.md) came to have no row on dev today. TASK-44964 (burn-down) adds those rows, so this task's checker can only go green after it. It exists on dev today; TASK-44964 fixes only the missing rows. Out of scope: the four decisions filed under two numbers (093/094, 115/121, 092/331, 328/332). TASK-44964's rows already name each copy, and retiring one is a Superseded-by change under the README's immutability rule. Status lines are metadata, so that rule allows editing them; a Status value that is missing must come from the file's own text or an owner ruling. Found during the B3 follow-up burn-down (Roleplay frame B3, TASK-33910.5; ledger .worktrees/.b3-fu/ledger.md).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Every index row renders inside a table with a header
- [ ] #2 ADR-286 has exactly one index row
- [ ] #3 ADR-208's index row has a Status cell
- [ ] #4 ADR-171, ADR-322 and ADR-349 each carry one current Status line
- [ ] #5 ADR-370, ADR-371 and ADR-372 each carry a Status field, and the notes give the source of each value
- [ ] #6 A preflight check fails when an NNN-*.md decision file other than 000-template.md has no index row, with a negative control
<!-- AC:END -->
