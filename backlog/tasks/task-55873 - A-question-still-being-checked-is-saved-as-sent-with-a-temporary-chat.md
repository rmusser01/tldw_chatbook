---
id: TASK-55873
title: A question still being checked is saved as sent with a temporary chat
status: Done
assignee:
- '@claude'
created_date: '2026-12-28 19:58'
labels:
- bug
- console
priority: high
dependencies:
- TASK-52593
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A send first checks its provider, which can take up to about 30 seconds. Saving a temporary chat during that check saves the question as if it had been sent. When the check then refuses the send, the question is already in the database: marking it as not sent raises an error, and after a restart the question counts as sent and goes to the model with the next request.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A question whose send is still being checked is not saved with the chat
- [x] #2 A send refused after the save ends without an error, its question is shown as not sent, and it is in no request after a restart
- [x] #3 A send accepted after the save gets its reply, and a restart shows the question and the reply in order; a question accepted while the save is writing is saved too
- [x] #4 A temporary chat can be saved in every state it can be saved in today
- [x] #5 A question held on a card is left out as well, and a held send still works after the save, also when the save happens while the resumed send is checked again, or before the send was held
<!-- AC:END -->

## Implementation Plan

1. Reproduce it with a test: temporary chat, a provider check that waits, a save during the wait, then a refused and an accepted send, each with a restore from the database.
2. Mark the question while its send is being checked, and leave a marked question out of the save.
3. Save it when its send is accepted, also when that happens while the save is writing.
4. Say so in the User Guide.

## Implementation Notes

A question gets a session-only mark, `awaits_acceptance`, when its send starts. Accepting the send (`persist_message_if_needed`) or refusing it (`mark_message_send_blocked`) clears the mark. `_promote_ephemeral_session_atomically` leaves a marked question out of the bundle, together with the notes under it: a saved one would become the parent of the reply, and the question would be missing after a restart. `left_out_notice` says that the message is saved once its send is accepted. A question accepted while the bundle was being written is saved right after it.

**Why the question is left out, and the save is not refused.** Refusing the save was built first and dropped in review. Some exits leave a question with neither a running send nor a card, for example a cancel during the second compaction check. With a refusal such a chat could never be saved again, and the refusal's advice ("finish or discard the pending turn") pointed at a card that was not there. Leaving the question out costs nothing: the send saves it through the path it already used, and a stuck question only means that this one row is not saved.

**Sends that were under way.** A send decides at its start that its chat is temporary, and used to keep that decision: the Library authority, the choice between the two commit paths, and the ids that the received turn, the message box and the agent turn check. In the real Console a save in between therefore cost the send its reply, whether the send was new or held on a card. Now:

- `_submit_draft_body` looks again right before the commit. If the chat was saved since, it takes the saved chat's authority under the same attempt and uses the durable commit. One place covers the provider check, every later step and every card.
- The received turn, the message box and the agent turn accept that a temporary chat became a saved one. The other direction is still refused.

**Continued questions.** Continue can answer a question while it is still held on its card. That question has a recorded attempt, so it was sent, and the save keeps it. Leaving it out made the save fail, because the attempt names it. Cancelling the card, stopping its send or closing the tab after that keeps the question and its reply; a cancel used to delete both.

**Limits.**

- The note "Provider blocked" of a send refused after the save is not saved, as in any saved chat.
- If the app stops between the save and the acceptance, the question is lost, as it is in a saved chat whose send was never accepted.
- A question accepted while the save is writing: if its own write then fails, only the log says so; if its reply is written first, a restart shows the reply without the question. A reply that starts and finishes during that write is not saved, as before this change.
- A save that is still writing when the send reaches its commit is TASK-58637.
- A temporary chat with a built-in write tool switched on (`write_file`, `create_note`, `update_note`) gets no reply. That fault was there before, also without a save.
- Cancelling the card of a question that Continue answered still deletes the question with its reply, as before, in two cases: in a temporary chat that is not saved, and when the card says that a trace record failed.
- A question that Continue answered, and whose card is used after the save, is stored a second time with its second reply: it was sent twice.
- A held send that resumes after the save, fails to commit, and is retried after the chat's Library scope was changed is refused until the scope is changed back or the send is cancelled.

Files: `console_chat_store.py`, `console_chat_controller.py`, `console_chat_models.py`, `console_message_actions.py`, `console_received_turn.py`, `console_received_intent.py`, `Agents/ordinary_tree.py`, `Docs/User_Guide/console/semantic-trace-capture.md`; tests in `test_console_turn_resend.py`, `test_console_received_admission.py`, `test_console_received_intent_inputs.py`, `test_console_temporary_capture_flow.py` and `test_console_compaction_hold_flow.py`; two size rows raised by the change's own lines.
