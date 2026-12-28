---
id: TASK-49873
title: Retry response is refused when a queued turn failed before its reply started
status: Done
assignee:
  - '@claude'
created_date: '2026-12-26 15:10'
labels:
  - console
  - bug
dependencies:
  - TASK-49400
  - TASK-49707
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
When a queued message is saved, its trace record fails, and the write that closes its turn is refused as well, the chat offers Retry response or Discard. Retry response is then refused every time with "Mix-in attempt could not be saved; response was not sent.": nothing is sent and the card stays. Discard is the only choice that works, although the User Guide (semantic trace capture) says either one goes on. Canvas makes no difference, and neither does whether the queued message is the chat's first.

Found while checking TASK-49707. TASK-43742 (item 2) met the same refusal from a test and called the state unreachable in the product; the recovery card TASK-49400 added reaches it.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Retry response sends the request and its reply finishes in this case, with Canvas on and off, for a chat's first queued message and for a later one
- [x] #2 After that reply the card is gone and the chat's next message is sent
- [x] #3 A second attempt that does not name the attempt it replaces is still refused
- [x] #4 The User Guide's "choose Retry response or Discard to go on" is true as written
- [x] #5 When the turn is closed as failed instead, its reply offers Retry, and Retry sends the request
- [x] #6 After Discard, Resend in the same session names the attempt it follows
- [x] #7 A chat that never learned its saved id can still use Retry response with Capture off, as before
- [x] #8 Retry response also sends a turn that an agent started and that failed the same way
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce the refusal with the real controller, agent bridge and SQLite file, and trace why the retry does not name the attempt it replaces.
2. Fix it where the committed turn is copied into the chat, leaving the database's conflict check as it is.
3. Tests that fail without the fix: Canvas on and off, first and later message, and the test seam TASK-43742 replaced.
4. Check the button in the running app on a scratch profile; local review; preflight.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Retry response now sends the request and its reply finishes. The database's conflict check is unchanged.

**Cause.** Accepting a turn writes its messages and its mix-in attempt in one commit, and marks the reply's database row with that attempt. `_hydrate_durable_turn_owner_messages` copied the commit onto the chat's in-memory messages but left the mark out; only the stream added it later. A turn that failed before its stream started therefore had a mark in the database and none in memory. Its Retry named no earlier attempt, so the database refused it as a second, unrelated claim on the same reply. A Retry response that resumes the request Chatbook still holds was not affected: it goes on with the same attempt.

**Fix.** The same function now copies the whole mark as well, for every caller: the attempt, its status and how many mix-ins it used. The commit carries that number, not the mix-in text. One helper sets the mark here and where the stream publishes it, so the two cannot drift apart again. A mark already in memory is kept. A chat that never learned its saved id stays unmarked: it looks attempts up in memory, where this one is not, and marking it would have refused a Retry response that works today with Capture off. These small functions live in `console_prompt_mixin_service.py`, and so does the body of the store's `publish_prompt_mixin_attempt`, unchanged, because `console_chat_store.py` is at its size limit.

**Also fixed by it.** When the closing write succeeds, the reply is closed as failed. It offered "Regenerate with current mix-ins" until a restart, and a Retry of it failed again for the same reason. It now offers Retry, and that completes. So does Resend on that turn's message, which retries the same reply.

**A side effect.** Any Retry, Resend or Regenerate of a turn that ended before its stream now records in the same session which attempt it follows, however the turn ended: failed, stopped, discarded or cancelled. After a restart it already did. The exception is a chat that never learned its saved id, whose reply stays unmarked. Chat sync holds a chat with such a record for review, so it now holds these at once and not only after a restart.

**Left as it was.** When a first queued message's chat never learns its saved id, the chat's next message fails with "Couldn't save the prepared turn. Retry or cancel.", with or without this change. With Capture on, the trace record also stops that chat's Retry response, as before.

**Tests.**
- `test_console_queued_trace_failure.py`: Retry response with Canvas on and off, for a first and a later message, through the real controller, agent bridge and SQLite file, then the chat's next message; Retry offered and working on a reply that was closed as failed; Discard then Resend in one session; a chat that never learned its saved id; and Retry response on a turn an agent started, which was refused in the same way. That test's provider cannot be captured, so its retry goes out with Capture off.
- `test_console_durable_turn_fix_round1.py`: the seam TASK-43742 replaced is back as its own case. That task judged its state unreachable; the card TASK-49400 added reaches it.
- `test_console_prompt_mixins.py` (DB): a second attempt that does not name the first is refused, one that names it is saved, and a second retry of the same attempt is refused. The check had no test.
- `test_console_prompt_mixin_retry.py`: a committed reply knows its mix-in count before its stream starts, and publishing the turn again keeps a later attempt's mark.
- `test_console_fork_transition_census.py`: pins that the store calls the moved publish step inside its fork scope, because the census reads only the store's own file.

Each new or restored case fails without the part of the fix it covers, except the database one, which pins what was already there. On `dev` 097186b3c3 the recovery, Resend, fork, compaction, mix-in and trace suites pass with it, except four tests that fail with the same assertions on plain `dev`: `test_explicit_accepted_cancellation_settles_stopped_without_receipt` (three cases) and `test_settlement_failure_after_arming_keeps_the_armed_finalizer`.

**Checked in the running app** on 2026-12-28, on a scratch profile with a local fake model: `dev` 097186b3c3 with this change. A queued message failed its trace record and its closing write, and the card came up. Without the fix (checked on 2026-12-26, on `dev` a475cb983f with PR 4466 and PR 4488), two presses of Retry response sent nothing, showed the reported message and left the card. With it, one press sent the request, the reply finished and the card went; the retry's saved attempt names the one it replaced, and no open turn is left in the database.

Two limits: the live check covers only a later queued message, because the app opens a queue only behind an accepted send; and the fake model used no tools, so Canvas is covered by the tests alone.

**User Guide.** "Choose **Retry response** or **Discard** to go on" is now true. It also says when Retry response is disabled, and `chat-basics.md` no longer says Chatbook still holds the request in this case. Both pages also name a message an agent sends to start a chat.
<!-- SECTION:NOTES:END -->
