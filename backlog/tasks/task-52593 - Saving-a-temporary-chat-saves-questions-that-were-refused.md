---
id: TASK-52593
title: Saving a temporary chat saves questions that were refused
status: Done
assignee:
- '@claude'
created_date: '2026-12-28 16:50'
labels:
- bug
- console
priority: high
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
When a send is refused before it reaches the model (for example because the llama.cpp server is down), the question stays in the chat as a failed row that is not part of the conversation. Saving a temporary chat saves that row as well. From then on the question counts as sent: Continue on a later reply sends it to the model, and after a restart every request does, because it looks like a question that was sent and never answered.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 After a temporary chat is saved, a question whose send was refused before it was accepted is in no request after a restart
- [x] #2 The refused question stays on screen and can still be sent again
- [x] #3 The notice after Save chat or Save & Send says that messages that were not sent are not saved
- [x] #4 A question refused only after its turn was accepted (Cancel in the folder picker) is still saved, as in a saved chat
- [x] #5 Every saved row hangs under the saved row before it, and a restart opens the chat at its last saved row
<!-- AC:END -->

## Implementation Plan

1. Reproduce it with a test that goes through a real refused send in a temporary chat, the save, and a restore from the database.
2. Leave refused questions out of the saved rows, as a chat saved from the start does (TASK-485).
3. Point parents, the active leaf and the summary boundary at the nearest saved row above.
4. Say so in the notice after saving, and in the User Guide.
5. Check the steps in the running app, on a scratch profile.

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Saving a temporary chat now leaves out every question whose send was refused before it was accepted. The question stays in the open chat, unsaved, and can be sent again.

**Why left out and not saved with a mark.** The database has no "refused" state: a restore loads every row as sent, which is why a chat that is saved from the start never writes such a question (TASK-485). Leaving it out makes both kinds of chat behave the same. A mark would need new metadata, and every reader that does not know it would still send the question. So that it does not vanish without a reason, the notice after **Save chat** and **Save & Send** says the messages that were not sent are lost when the chat is closed. The quit dialog already counted them. The System note that says why the send was refused is saved, as before.

**One exception.** A question refused only after its turn was accepted (Cancel in the folder picker) has a recorded mix-in attempt. Without the question's row that attempt cannot be saved, and the save would fail each time. It is saved, as in a saved chat.

**Parents.** Saved parents, the active leaf and the summary boundary use the nearest saved row above.

**Merge after PR 4551 (TASK-52063).** On dev, a reply continued from above a refused question names that question as the owner of its attempt. Then the exception above would still save it, and Continue after the save would find no saved question and be refused. PR 4551 corrects the owner. The two branches merge without a conflict, and a probe with Continue before and after the save passes on the merged tree.

**Evidence.** The new tests fail on unfixed dev and pass now. On unfixed dev the refused question was in the request of Continue and of the first send after a restart. Checked in the running app on a scratch profile with a fake llama.cpp server, before the Save & Send notice and the exception were added: those two are covered by tests only.

**Not changed, already on dev.** Deleting an answered turn in a temporary chat leaves its mix-in attempt behind, which can make the save fail. Saving while a send is still being checked stores that question as sent.

Files: `Chat/console_chat_store.py`, `Chat/console_message_actions.py`, `UI/Console_Modules/session.py`, `Docs/User_Guide/console/semantic-trace-capture.md`, and tests in `Tests/Chat` and `Tests/UI`.
<!-- SECTION:NOTES:END -->
