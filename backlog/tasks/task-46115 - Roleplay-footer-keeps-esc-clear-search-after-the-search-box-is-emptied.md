---
id: TASK-46115
title: 'Roleplay footer keeps esc clear search after the search box is emptied'
status: To Do
assignee: []
created_date: '2026-12-11 01:30'
labels:
  - roleplay
  - keyboard
dependencies:
  - TASK-33910.65
references:
  - tldw_chatbook/UI/Screens/personas_screen.py
  - Tests/UI/test_roleplay_item_list_keys_app.py
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
With a no-match list showing, emptying the items search box leaves the footer advertising `esc clear search` until the next read lands, while Escape (rung 3) leaves the field: a search change does not re-project the footer. It came with Roleplay frame B3 (TASK-33910.5, PR #3981; before B3, dev's footer had no Escape-rung chip), so it exists on dev from B3 on, and the burn-down does not fix it; TASK-33910.65's test_escape_in_an_emptied_box_over_a_no_match_list_leaves_the_field pins the Escape half. Found during the B3 follow-up burn-down (Roleplay frame B3, TASK-33910.5; ledger .worktrees/.b3-fu/ledger.md).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A search change re-projects the footer, so the Escape chip always names the rung Escape runs, pinned by a mounted test with the read held and a named mutation
<!-- AC:END -->
