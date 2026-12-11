---
id: TASK-46111
title: 'Roleplay Inspector delete toasts say "Deleted." while the list''s delete names the kind'
status: To Do
assignee: []
created_date: '2026-12-10 23:00'
labels:
  - roleplay
  - copy
dependencies:
  - TASK-33910.56
references:
  - tldw_chatbook/UI/Screens/personas_screen.py
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
After a successful delete from the Inspector, characters and personas get the toast "Deleted." (`_after_delete`, personas_screen.py ~16146), and dictionaries and lore books get no success toast at all (`_delete_entity`, ~15999 and ~16042). The list's marks-bar delete does name the kind. On dev it toasts `Deleted {n} {plural}.` through `_BULK_NOUNS` (~15690-15703, ~15746), so a one-item delete reads "Deleted 1 characters.". Before Roleplay frame B3 (TASK-33910.5, PR #3981) the list had no `del` key; B3 adds it, with the same toasts. TASK-33910.56 (burn-down; owner decision O-56, 2026-12-10, "Modal nouns + warn first") moves the list's toasts to the delete modal's nouns for each count, for example "Deleted 1 character.". The Inspector gap exists on dev today; TASK-33910.56 does not fix it, and this task reuses that task's toast helper. Found during the B3 follow-up burn-down (Roleplay frame B3, TASK-33910.5; ledger .worktrees/.b3-fu/ledger.md).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Every Roleplay delete success toast names the kind with the delete modal's noun for its count, pinned per kind by a test
<!-- AC:END -->
