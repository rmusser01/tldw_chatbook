---
id: TASK-44966
title: 'Dev''s module size ratchet is red on four rows grown by merged fixes'
status: Done
assignee: []
created_date: '2026-12-03 16:26'
updated_date: '2026-12-11 09:45'
labels:
  - ci
  - tests
dependencies: []
references:
  - Tests/Architecture/test_module_size_ratchet.py
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Tests/Architecture/test_module_size_ratchet.py fails on dev a0005ed972 (2026-12-03) on four rows: Agents/agent_service.py 7,757 lines against a 7,751 row, DB/ChaChaNotes_DB.py 22,916 against 22,898, Notes/notes_sync_runtime.py 5,253 against 5,220, and Personal_Context/repository.py 5,003 against 4,997. pr-fast-lane runs it, so every PR's required gate is red until it is fixed (PR #3981's ci:full run, 2026-12-03). It exists on dev today; Roleplay frame B3 touches none of the four files and does not fix it. PR #3973 (open, with no task file) raises the four rows. Found during Roleplay frame B3 (TASK-33910.5, plan Docs/superpowers/plans/2026-11-26-roleplay-b3-keyboard-foundations.md).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The four rows pass on dev, each raised row carrying a dated comment that names the change that grew it (PR #3973 or its successor)
- [x] #2 pr-fast-lane's module ratchet passes on the next dev PR run
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Check in `git log` that PR #3973 merged to dev and what it did to the four rows.
2. Measure the four files against their rows on the current base (Roleplay frame B3 101509dc77 on dev 4d35801ee9) and run the module ratchet there.
3. Find the first dev runs after #3973 in which pr-fast-lane ran the module ratchet.
4. Close in bookkeeping only; no code (controller ruling, 2026-12-10).
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Already fixed on dev by PR #3973 (merge commit c86bf2528e, 2026-12-05, "fix(ci): sync dev module size ratchets, backup owner census, and RAG projection smoke deps"), so this task changes no code. The red existed on dev (seen on a0005ed972, 2026-12-03) until #3973 merged; it does not exist on dev now. Closed by the B3 follow-up burn-down (controller ruling 2026-12-10, ledger .worktrees/.b3-fu/ledger.md).

**AC#1.** #3973 raised all four rows, each with a dated comment naming what grew it: `DB/ChaChaNotes_DB.py` 22,898 -> 22,955 and `Agents/agent_service.py` 7,751 -> 7,753 ("2026-12-05, dev ratchet catch-up (PR #3973, rebased onto dev 93a831b28e)"), `Notes/notes_sync_runtime.py` 5,220 -> 5,253 ("2026-12-03, dev ratchet catch-up after 1765b512b2 (+33)") and `Personal_Context/repository.py` 4,997 -> 5,003 ("after 4d53af8742 (+6)"). Later dev changes raised two of the rows again with their own comments. Measured on B3 101509dc77 (dev 4d35801ee9 plus B3, which touches none of the four files): agent_service.py 7,755 lines against a 7,777 row, ChaChaNotes_DB.py 22,998 against 23,002, notes_sync_runtime.py 5,253 against 5,253, repository.py 4,990 against 5,003. The module and Library module ratchet files pass whole there, plain pytest: 266 passed.

**AC#2.** pr-fast-lane runs `Tests/Architecture/test_module_size_ratchet.py` whole (derived-artifacts.yml); ordinary PRs skip that job under the light tier. The first runs after #3973 that ran it both passed: the dev nightly dispatch of 2026-12-06 (run 47632646877 on dev 69c2bc04d5, PR Fast Lane success, 5162 passed) and the ci:full PR run the same day (run 47639279593 on 8b09961e34, 5168 passed). Both trees contain c86bf2528e.
<!-- SECTION:NOTES:END -->
