---
id: TASK-62585
title: Response rule choices fail in a temporary fork
status: Done
assignee:
  - '@claude'
created_date: '2026-12-29 23:25'
labels:
  - console
  - response-rules
  - bug
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Forking a temporary chat opens another temporary chat. In that fork, excluding or disabling a response rule for the chat fails until a reply in the fork has been checked against a rule: the choice is written to the database, where it must belong to a saved chat, so SQLite refuses it with `FOREIGN KEY constraint failed` and the rules manager says it could not save. The rule goes on applying to the fork.

Found by code review while lost settings in forked chats were fixed.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Excluding or disabling a rule in a temporary fork works, applies at once, and writes nothing to the database
- [x] #2 Saving the fork keeps the choice
- [x] #3 A saved fork is not treated as temporary, and a fork that could not be opened leaves no rule memory behind
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce with the real Console store, rules store and SQLite file.
2. Declare a temporary fork to the rules store when it is registered, and release it when the registration fails.
3. Keep the store within its size limit.
4. Tests, local review.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The rules store keeps a temporary chat's choices in memory once the chat is declared temporary. `create_session` declared new chats; `register_fork_snapshot` did not, so a fork's choice was written to SQLite under an id that is not a saved chat.

- `register_fork_snapshot` declares a temporary fork, and releases it when the registration fails. A saved fork is not declared.
- Two neighbouring statements were shortened without a change in behaviour, so `console_chat_store.py` stays at its limit of 22,401 lines.

Tests are in `Tests/Chat/test_console_temporary_fork_response_rules.py`, with the real Console store, rules store and SQLite file. The tests of a choice and of a failed registration failed first, with `FOREIGN KEY constraint failed`.

Known and unchanged, both also on `dev` at 084ae8e78a:

- `test_promotion_persists_sparse_context_policy_inside_the_bundle` and `test_resume_hydration_and_lifecycle_preserve_overrides` fail.
- A temporary chat that excludes or disables a global rule cannot be saved after that rule's last saved pin is deleted. This holds for ordinary temporary chats, and now for forks too.
<!-- SECTION:NOTES:END -->
