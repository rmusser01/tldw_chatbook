---
id: TASK-61231
title: A temporary fork cannot be saved with a failed prefill or character reply
status: Done
assignee:
  - '@claude'
created_date: '2026-12-29 22:15'
labels:
  - console
  - bug
dependencies:
  - TASK-58439
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Save chat fails in a temporary fork that holds a reply with facts of its own: a failed reply that ran with a reasoning prefill, or an unfinished reply in a character chat. The message is "Could not save this chat. It is still temporary." An ordinary temporary chat with the same history can be saved, so a user who forked can lose the whole fork.

Found by the review of PR 4610 (TASK-58439), which lets a fork's replies with Canvas cards through.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A temporary fork with a failed reply that ran with a reasoning prefill can be saved, and the reply keeps its prefill fact
- [x] #2 A temporary fork of a character chat with a stopped or failed reply can be saved, and the reply keeps its expression facts
- [x] #3 A copied failed reply that was retried in the fork does not stop the fork from being saved
- [x] #4 A reply without facts of its own keeps its stopped or failed label after saving, and a copied message with conflicting metadata is still refused
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce by sending in a temporary fork through the real controller, next to the same sends in an ordinary temporary chat.
2. Mark the messages a fork copies, and drop the mark when a new generation starts in such a row.
3. In the save, refuse own metadata only for a marked message; this replaces the Canvas condition.
4. Tests, local review.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
A message has one local metadata column. For a fork, the save put a fork-only record there (status, attachment label, trace id) for every message that needed one, and refused the whole save when that message also had metadata of its own.

- `ConsoleChatMessage.fork_copy` is true for the rows a fork copies from its source. It is cleared where every new generation in an existing row starts (`_begin_new_terminal_attempt`), so a copied failed reply that is retried in the fork is no longer a copy. The mark lives only in memory.
- The save now writes the fork record for every copy, and for a message made in the fork that has no metadata of its own. A message made in the fork with metadata is saved as in an ordinary temporary chat. This holds for all metadata and replaces the Canvas condition of TASK-58439.
- A missing `trace_turn_id` could not tell the two apart: rows copied from a temporary chat often have none either.
- A copied message with conflicting metadata is still refused, as `test_temporary_fork_promotion_rejects_conflicting_fork_and_ordinary_metadata` pins.

Tests are in `Tests/Chat/test_console_temporary_fork_save_metadata.py`, with the real controller, store and SQLite file. Four of its cases failed first with `Console message metadata shape is invalid.`: a failed reply with a reasoning prefill, a stopped and a failed character reply, and a copied reply whose retry failed again. The same sends in an ordinary temporary chat were saved before the change too.

Also checked in the running app (this branch, 2026-12-29) with a scratch profile and a scripted local model: a temporary character chat was forked, the next reply failed, and Save chat reported "Chat saved."

Known and unchanged:

- A failed or stopped reply that is saved with metadata of its own reopens without its label, as in ordinary temporary chats. `assistant_generation_state` is still stored.
- A reply that was discarded from its recovery card has the status `discarded`, which the fork record refuses, so it still stopped a temporary fork from being saved. Fixed separately by TASK-63877: it is saved without a fork record, as in an ordinary temporary chat, with `assistant_generation_state` `discarded`.
<!-- SECTION:NOTES:END -->
