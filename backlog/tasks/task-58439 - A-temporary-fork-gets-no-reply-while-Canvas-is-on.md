---
id: TASK-58439
title: A temporary fork gets no reply while Canvas is on
status: Done
assignee:
  - '@claude'
created_date: '2026-12-29 18:00'
labels:
  - console
  - canvas
  - bug
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Forking a temporary chat opens another temporary chat. With Canvas on, which is the default, no message sent in that fork gets a reply: the reply fails before its request is sent, with `canvas_session_not_active`. New and restored temporary chats are not affected, and neither are saved forks.

Found by the review of PR 4581, which lets temporary chats be saved after a Canvas turn was deleted.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A message sent in a temporary fork gets a reply while Canvas is on
- [x] #2 A reply in a temporary fork can make a Canvas, and saving the fork saves that Canvas once
- [x] #3 A reply in a temporary fork that failed after it made a Canvas does not stop the fork from being saved
- [x] #4 A saved fork gets no temporary Canvas session, and a fork that could not be opened leaves none behind
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce with the real controller, agent bridge, Canvas tools and SQLite file.
2. Activate the fork's Canvas session when a temporary fork is registered, and discard it when the registration fails.
3. Share the lookup of the Canvas owners between the places that activate and discard, so the store stays within its size limit.
4. Tests, local review.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
A reply registers a Canvas run before its agent starts, and in a temporary chat that needs a live Canvas session. `create_session` and the state restore started one; `register_fork_snapshot` did not. The send raised `canvas_session_not_active` before any request.

- `register_fork_snapshot` starts the Canvas session of a temporary fork, and ends it when the registration fails. A saved fork gets none.
- `_canvas_session_owners` replaces the four hand-written lookups of the Canvas owners in the store, so the store is 10 lines shorter with both fixes.
- The local review found a second fault that only a working fork reaches: a reply that failed after it made a Canvas keeps its discarded cards, and saving a fork refused any failed message with metadata of its own. That record keeps a message's status, attachment label and trace id. A reply with cards was made in the fork and has no trace id to lose, so it is now saved as in any other temporary chat; like there, it reopens without its failed label. The refusal of other metadata stays as it was.
- Rebased on 2026-12-30 over TASK-58463 and PR 4622, which registers a fork's response rules at the same two places; both are kept. The store is 22,401 lines.

Tests are in `Tests/Chat/test_console_temporary_fork_canvas.py`, with the real controller, agent bridge, Canvas tools and SQLite file. The two that cover a send and a failed reply failed first, with `canvas_session_not_active` and `Console message metadata shape is invalid.`

Without the rollback the test of a failed registration fails, because the leftover Canvas session accepts a run.

Known and unchanged:

- A reply copied into a fork loses its Canvas card.
- A fork still cannot be saved while it holds a failed or stopped reply with other metadata of its own: a reasoning prefill that has to be retried, or a character's emote. By reading only.
- `test_promotion_persists_sparse_context_policy_inside_the_bundle` also fails on `dev` at 88764bf709.
<!-- SECTION:NOTES:END -->
