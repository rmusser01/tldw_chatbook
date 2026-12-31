---
id: TASK-64733
title: A chat made by the fork_chat tool drops the Capture Off and PII choices
status: Done
assignee:
  - '@claude'
created_date: '2026-12-30 01:45'
updated_date: '2026-12-30 01:45'
labels:
  - console
  - privacy
  - bug
dependencies:
  - TASK-64211
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The agent tool `fork_chat` saves a copy of a chat but drops the chat's own trace privacy choices. The copy follows the global default, so it records traces the user had turned off. TASK-64211 fixed the same loss for the Fork chat dialog. ADR-337 decision 11 says forks inherit these settings.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A chat made with `fork_chat` uses the Capture and PII choices of its source chat from the moment it opens
- [x] #2 A copy of a chat without its own choices follows the global default, and a one-time Next send choice is not copied
- [x] #3 If the choices cannot be saved, no new chat is left behind and the tool reports the failure
- [x] #4 If the source's saved choices could not be read, no chat is created and the reason says what to do
- [x] #5 A chat made with `new_chat` stays on the global default
- [x] #6 The user guide says what a `fork_chat` copy inherits
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce with the real executor on a real SQLite file.
2. Refuse unread choices, then write both choices in the transaction that creates the conversation, before the restore that reads them.
3. Correct the guide and ADR-348; run the chat-create, fork and capture policy tests; get a review.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
`execute_agent_chat_create` copied the messages and the conversation row, never the trace policy row. On the unfixed code a copy of a Capture Off, PII On chat had no choices of its own and resolved to Capture On, PII Off.

- `require_fork_trace_choices` (TASK-64211) refuses the fork before anything is created when the source's saved choices could not be read.
- The conversation row and `ConsoleCapturePolicyRepository.insert_for_fork` now share one transaction. The first version wrote the choices in a second transaction and relied on the existing discard. The review reproduced a locked database that stopped both the write and the discard, which left a chat that would record traces.
- Both choices come from one `capture_policy_state` read, so a change in the UI at that moment cannot mix old and new values.

Not copied: a one-time Next send choice, and the older Safe/Full detail. `new_chat` is unchanged; a test now pins that.

Tests on the final code: 131 chat-create, 43 fork privacy, capture policy and confirm, and 51 saved-owner tests passed. The CI-selected and boundary files gave 918 passed and 3 failed: two code-identity ratchet tests, also red on the base, and `test_session_owned_pending_projection_journeys`, which passed when repeated. Five more tests in `test_console_chat_start.py` and `test_chat_create_confirm_card.py` fail the same way on the base.

Checked in the real app with a fake local model: Capture Off and PII On set in the Trace Privacy dialog, `fork_chat` allowed on its card, and the new chat's saved row had both choices.

Files: `console_chat_create.py`, `Tests/Chat/test_console_chat_create_integration.py`, two User Guide pages, ADR-348.
<!-- SECTION:NOTES:END -->
