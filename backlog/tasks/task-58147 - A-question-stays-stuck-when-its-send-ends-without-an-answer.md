---
id: TASK-58147
title: A question stays stuck when its send ends without an answer
status: Done
assignee:
- '@claude'
created_date: '2026-12-29 18:30'
labels:
- bug
- console
priority: high
dependencies:
- TASK-55873
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A question is shown as soon as it is sent. Some ways a send can end leave it neither accepted nor refused: it looks sent, nothing is running, and there is no card to press. The chat then refuses every later message ("A run is already running in this tab" or "Another send is still preparing for this conversation"), or the unsent question goes to the model together with the next one.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A send that is cancelled or fails during the second context check leaves its question unsent, and the next message can be sent
- [x] #2 A held send that is resumed and then refused, or cancelled, does the same
- [x] #3 A held send that is refused before it starts again goes back to its card, and Retry works
- [x] #4 A hook follow-up that is no longer current leaves no question behind, and a message queued meanwhile is still sent
- [x] #5 A question whose own save fails is unsent, and the next message can be sent
- [x] #6 An accepted question is never marked as unsent or removed by this
- [x] #7 A held send goes back to its card when Retry finds Library results it cannot use
<!-- AC:END -->

## Implementation Plan

1. Reproduce each suspected exit with a test that checks the question, the run state and the next send.
2. Settle the question in one place that every exit of a send passes.
3. Let an unfinished commit be abandoned, because a resumed send is in that state until it is accepted.
4. Send a held message that is refused before it starts back to its card.

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
A send now settles its question on every way out. `_submit_draft_inner` calls `settle_unsent_question` for every exception and every refused result. It takes the question back (its text returns to the composer) or marks it as not sent, and ends the run state. A question that was accepted, refused, removed, waits on a card, or belongs to a running commit is left alone. A held question that Continue answered and a save stored stays too, but its own send ends.

Which of the suspected exits were real, each checked on the code before this change:

- Cancel or an error in the second context check: real, in saved and temporary chats. The next send was refused with "A run is already running in this tab."
- "Hook continuation is no longer current": real. The chat stayed blocked, or the unsent question went out with the next one.
- `_abandon_preparation` while COMMITTING: real, for every resumed send that was then refused, stopped or cancelled. COMMITTING cannot be cancelled directly, so it now goes through PAUSED first, and only while no commit runs or is done. The commit of an agent's chat start runs in its own worker, which outlives a cancelled caller, so `ConsoleChatStartCoordinator.commit_runs` protects it.
- `_continue_prepared_submission`: real when the send is refused before it starts. It now goes back to its card. A second press on the card is refused.
- "Prepared turn changed before provider dispatch": not a stuck question. It was only reached by cancelling the preparation, which already cleans up.
- Found in review: abandoning a Buddy or phone reply could replace the text the user has in the composer. `_abandon_preparation` now leaves the composer alone for such a reply, for every caller. A resumed send whose provider check fails inside the send is given back too; before, its row was marked as failed and a Retry would have left it out of the request.
- Found by CI: settling could also cancel a newer attempt that had taken over the same send. It now leaves any attempt but its own alone (`test_console_unreserved_commit_failure.py`).
- Found in the review of the second commit: a Retry after a failed Library search left the send preparing, with no card, when the new results could not be turned into evidence. Such results now count as a failed search, for a first send too, so the send waits on its card. Checked in the real app with a fake model: without the change the card disappears after Retry and the next message cannot be sent.
- Found on the way: a question whose own save fails stayed stuck too. `persist_message_if_needed` now keeps the "waiting" mark when the write fails.

Known limits, not changed here:

- A queued send that is resumed from its card and then refused by the emergency stop waits on its card again. It does not go on by itself after Clear. Nothing is lost.
- Two presses on a card's Retry that both wait for the provider check: if the second check fails, it can still pause the first press's send. This is older than this change. If Retry is then pressed a third time while the first press still runs, a refusal of the first can also end the third; that part is new, because a refused send no longer stays behind.
- A send first held for compaction has no entry on the unsent shelf. If it is later refused, its attachments are lost, and its text too when something else was typed meanwhile. This is older than this change, but one more way leads there now: its save fails and the Retry is refused. Before, that chat stayed blocked.
- After such a refusal the unsent shelf still offers the same text as the composer, because its entry holds the send's attachments.

Files: `console_automatic_submission.py`, `console_chat_controller.py`, `console_chat_start.py`, `console_chat_store.py`, `console_library_preparation.py`. Tests: `test_console_unsettled_send_exits.py` and one mounted test in `test_console_temporary_capture_flow.py`. The size limits went up by this change's own lines. The diagnostic inventory gained two warnings, which record only an exception's type name.
<!-- SECTION:NOTES:END -->
