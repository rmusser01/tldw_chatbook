---
id: TASK-54527
title: Summaries and compaction stop in a chat after a refused send
status: Done
assignee:
- '@claude'
created_date: '2026-12-28 16:40'
labels:
- bug
- console
priority: high
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
When a send is refused before it reaches the model (for example because the server is down), the question stays in the chat as a failed row and is not saved. From then on, until the app restarts, that chat is no longer compacted and a summary it already has is no longer used, so every later request carries the full history. The user is not told why: Compact now answers as if the chat were too short.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 After a refused send, a long chat is still compacted automatically
- [x] #2 After a refused send, Compact now and Summarize in `/rewind` still work, also when the refused question is the last row
- [x] #3 After a refused send, a summary the chat already has is still used
- [x] #4 The refused question is in no summary request and not in the next message sent to the model
- [x] #5 A question that is still being sent is treated as before
<!-- AC:END -->

## Implementation Plan

1. Reproduce it with tests that go through a real refused send and a chat long enough to be compacted, with automatic compaction and with the manual actions.
2. Skip a refused question where the saved history of a chat is captured, with the existing `is_refused_echo` check.
3. Check that the refused question is in no summary and no later request.

## Implementation Notes

A refused question stays in the chat as a failed row that was never saved. The capture of a chat's saved history (`_durable_context_snapshots`) returned nothing as soon as it met such a row, and every kind of summary needs that history.

What the user saw, reproduced on unfixed code through a real refused send:

- Automatic compaction never ran again: 12 long messages went out with the full history and no notice.
- Compact now said "There are not enough older complete turns to compact yet."
- `/rewind` ▸ Summarize said "The selected conversation range is not ready."
- A summary the chat already had was no longer used.

Changes:

- `console_chat_controller.py`: the capture skips a refused question, with the existing `is_refused_echo` check. An unsaved question that is not refused still ends the capture, so a question being sent behaves as before (`test_context_control_inputs_tolerate_unvalidatable_lineage` covers that).
- `chat_screen.py`: `/rewind` offers Summarize when the refused question is the last row. That happens when the provider check raises or is cancelled, because no notice row follows the question then.

The tests are in `test_console_compaction_live_session.py`: real database, store, controller and compaction service; only the provider network is replaced.

Left as is:

- Continue on an earlier reply still sends a refused question that stands above that reply. TASK-52063 repairs that.
- A send blocked by a hook also ends compaction, for another reason: its notice is saved as a system row between two turns. This lasts after a restart too.
