---
id: TASK-41282
title: Keep a queued agent request out of later prompts and message actions
status: Done
created_date: 2026-12-23 02:50
dependencies:
- TASK-41281
assignee: []
labels:
- console
- agents
priority: high
references:
- backlog/decisions/137-queued-console-agent-delegation.md
- Docs/superpowers/plans/2026-11-07-queued-subagent-delegation.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A request sent to a named agent is saved in the transcript as a user message. The main model must not read it as something the user asked it, and it must not be edited or sent again as an ordinary prompt. Copies of the chat must still know what it is.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Later prompts, Continue, retries and summaries for the main model never include a delegated request. Copy and export still show it.
- [x] #2 Edit, Resend, Continue and Edit and Resend are not offered on a delegated request. Calling them directly changes nothing, calls no model and starts no agent.
- [x] #3 When a delegated request follows a broken turn, Resend does not pick the older turn or delete anything.
- [x] #4 A forked, saved or reopened chat keeps the request's text and its delegated mark. A copy gets a new message ID, no link to the original run and no result to deliver.
- [x] #5 Chat Sync never sends a delegated request, live or during catch-up. The messages around it keep their order and parents.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Give messages one shared test for "a request to an agent" and one for "a user turn".
2. Use the first where history for a model is built (sends, estimates, Continue, retries, suggested replies, voice reconnect, summaries) and let compaction step over such a row.
3. Use the second where a reply looks for the user turn it belongs to.
4. Take Edit, Resend, Continue and rewind off the row and refuse direct calls. Resend never looks past it.
5. Copy the mark, not the run link, through fork, Save and reopen. Check Chat Sync against a real fork.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
A request to a named agent is still a user row, so the transcript, Copy and export show it as before. Two shared tests in `Chat/message_metadata.py` now tell it apart: `is_delegated_message` and `is_user_turn`.

- **What a model reads.** `_is_kept_from_model` (formerly `_is_empty_transcript_row`) leaves these rows out of sends, Continue, retries, suggested replies and spend estimates. The voice reconnect seed and range summaries leave them out too. Compaction steps over such a row, so it no longer ends the stretch of chat that can be summarized.
- **Which question a reply belongs to.** Trace capture, retry, resend, response rules, the memory banner and the rewind list look for a user turn, not just a user row.
- **Actions.** Edit, Resend, Continue and Regenerate are not offered. A direct call is refused before any model call. The refusal adds the usual notice row to the chat and leaves existing rows alone. If the request follows a broken turn, Resend offers nothing instead of reaching past it.
- **Copies.** Fork and Save keep the text and the mark and drop the link to the agent's run. The mark is stored where Chat Sync already looks for it, so a forked request is held back from sync as well.

- **Fixes after the independent review (2026-12-23).** All six findings were reproduced and fixed, each with a test seen failing first.
  - The next message was refused by trace capture when such a row sat below a failed reply, Edit & resend, Continue, Regenerate or Compact now, in chats with AGENTS.md or mix-ins. The saved-branch proof now steps over it as it does a run hook's row (ADR-337 amendment 2026-12-23).
  - `/generate-image` without a prompt no longer reads the request as part of the chat.
  - "Sync Chat now" and Research chat sync leave the row on this device and join later messages to the row above it. Before, every later message waited for good.
  - The agent tool `fork_chat` drops the run link, as Fork does.
  - A failed compaction's pause holds when the request is the last row.
  - A later reply is filed under the user's own prompt in activity, trajectory, mood and queue recovery labels.

- **Fixes after the second review (2026-12-23).**
  - Research chat sync counts only the rows it sends towards its size limit. A delegated request could hide that a thread was too long, so its last messages were left out of the upload.
  - A whole chat deleted on another device is deleted here even with a delegated request in it. That request never syncs, so the delete would have waited for good.

A message deleted on another device while a delegated request hangs directly below it is still held for review here, as for any reply that has not synced, so the request is never hidden by a remote delete.

- **Fixes after the third review (2026-12-30).**
  - Summarizing by hand works when a delegated request is the chat's last message. It was refused with "Finish the current exchange before summarizing." although Main owed no answer. Once the agent's result arrives it is refused again: its notice is a system row, and any system row in the last exchange still blocks summarizing (as on dev).
  - An agent is not started when its temporary chat is saved in the moment before the launch takes its hold. The launch went on under the chat's old id. A save a moment earlier was refused with "changed in another window"; it now says the chat is being saved.

Checks (2026-12-23, on `feat/queued-delegation`, merge base ea7c6ad61f):
- 27 tests in the first commit in `Tests/Chat/test_console_delegated_request.py`. The first 25 were seen failing before the change; the retry-fence and rewind tests were added after it.
- The suites for message actions, resend, fork, store, controller, compaction, spend, rewind, voice wiring, response rules and the sync outbox pass, except three response-rule tests that fail the same way on unmodified code (`test_actual_agent_send_binds_definitive_callback_to_response_owner` and two cases of `test_real_agent_remaining_budget_limits_native_repairs`).
- Ruff and mypy gates, size limits and the inventory and backlog scripts pass.
- After the review fixes: the trace, compaction, Chat Sync, Research sync, activity and image suites pass, except seven emote tests in `test_console_character_emotes.py` that fail the same way on unmodified code. In the running app, messages and Continue after a delegated request were accepted and its text never reached Main.
- In the running app, on a sandboxed scratch profile with a stand-in model that logs what it receives: an agent request queued between two prompts reached the agent only, and Main's next request held just the user's two prompts. Edit and Continue on the row were refused.
<!-- SECTION:NOTES:END -->
