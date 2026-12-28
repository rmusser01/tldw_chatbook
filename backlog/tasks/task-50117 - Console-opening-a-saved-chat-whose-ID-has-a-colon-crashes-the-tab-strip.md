---
id: TASK-50117
title: Console opening a saved chat whose ID has a colon crashes the tab strip
status: Done
assignee:
  - '@claude'
created_date: '2026-12-26 17:18'
labels:
  - console
  - bug
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Opening a saved chat whose conversation ID is not a valid widget identifier (for example, one with a colon) raises `BadIdentifier` while its tab is built. `test_history_reuse_preserves_exact_saved_identity[native-prefix]` fails on every run on `dev`, and turns the "Dev smoke and affected contracts" check red on any PR that selects its file.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A saved chat with a colon in its ID opens, and opening it again returns to the same tab
- [x] #2 A saved chat with an ordinary ID still reopens under that ID
- [x] #3 `test_history_reuse_preserves_exact_saved_identity` passes
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Find where a reopened chat gets the ID that its tab uses.
2. Keep reusing the saved ID only when it can be part of a widget ID.
3. Cover both kinds of ID with a test.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Since `40dc6c053a` a reopened chat uses its saved conversation ID as its session ID, and the tab strip puts the session ID in widget IDs. `restore_persisted_session` now reuses the saved ID only when `message_dom_token` returns it unchanged, meaning that it is already a valid identifier, and it is at most 256 characters, the limit in `create_session`. Otherwise `create_session` makes a fresh ID, as it did for every reopened chat before that commit. The saved conversation ID itself does not change.

Fixing the ID at its source covers every widget named after a session, not only the two in the tab strip.

Files: `tldw_chatbook/Chat/console_saved_sessions.py`, `Docs/Architecture/console.md`, `Tests/UI/test_console_transcript_non_identifier_ids.py`.
<!-- SECTION:NOTES:END -->
