---
id: TASK-64211
title: A forked chat drops its Capture Off and PII choices
status: Done
assignee:
  - '@claude'
created_date: '2026-12-29 23:30'
updated_date: '2026-12-29 23:30'
labels:
  - console
  - privacy
  - bug
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A Console chat can have its own trace privacy choices: Capture Off and masked PII. A fork of that chat silently goes back to the global default, so it records traces the user had turned off. ADR-337 decision 11 says forks inherit these settings.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A saved fork uses the Capture and PII choices of its source chat, also after its policy is read back from the database
- [x] #2 A temporary fork has the same choices, and keeps them when it is saved
- [x] #3 A fork of a chat without its own choices follows the global default, and a one-time Next send choice is not copied
- [x] #4 A choice changed while the fork is being named refuses the fork as changed
- [x] #5 A chat whose saved choices could not be read is not forked, and the reason says what to do
- [x] #6 The user guide says what a fork inherits
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce with real forks on a real SQLite file.
2. Carry both choices in the fork configuration, its field checks and its fingerprint.
3. Give them to the registered session, and write them in the durable fork's own transaction.
4. Update the guide and ADR-334; run the fork, capture policy and architecture tests; get a review.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
`ConsoleForkConfigurationSnapshot` had no field for either choice, so both were lost for saved and temporary forks. On the unfixed code a fork of a Capture Off, PII On chat resolved to Capture On, PII Off.

- The snapshot carries `capture_enabled` and `pii_redaction_enabled`, with exact type checks and in the fingerprint, so a change while the fork is being named refuses it.
- `register_fork_snapshot` gives them to the live session. Saving a temporary fork then writes them through the existing `_flush_staged_capture_policy`.
- `fork_console_conversation_bundle` writes them with `ConsoleCapturePolicyRepository.insert_for_fork` in the fork's own transaction. The send policy reads that row before the first send. A failed write undoes the fork.
- Found in review: a failed policy read leaves both choices empty with the save pending, and the fork would have kept "no choice" for good. `require_fork_trace_choices` now refuses that fork and says to open Trace Privacy.

Not copied: a one-time Next send choice, and the retired Safe/Full capture detail (ADR-337 design).

`_flush_staged_capture_policy` was shortened, with the same behaviour, to keep `console_chat_store.py` within its size limit.

Not changed here: the agent's `fork_chat` tool copies messages by another path (`console_chat_create.py`) and still dropped both choices. TASK-64733 fixed that separately; the tool now copies both, and the guide says so.

Tests on the PR head: 361 fork, 197 capture policy, trace and promotion, 145 UI and 627 architecture and CI-selected tests passed. Two failed, both also on unfixed dev 084ae8e78a: `test_promotion_persists_sparse_context_policy_inside_the_bundle` every time, and `test_vllm_console_handoff_replaces_only_active_session_without_config_write` at random (it passed alone on this branch).

Files: `console_chat_fork.py`, `console_chat_store.py`, `chat_persistence_service.py`, `console_capture_policy_repository.py`, `Tests/Chat/test_console_fork_trace_privacy.py`, two User Guide pages, ADR-334.
<!-- SECTION:NOTES:END -->
