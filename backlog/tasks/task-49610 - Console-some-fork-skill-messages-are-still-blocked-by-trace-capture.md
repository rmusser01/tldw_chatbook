---
id: TASK-49610
title: 'Console: some fork-skill messages are still blocked by trace capture'
status: To Do
assignee: []
created_date: '2026-12-26 04:00'
labels:
  - console
  - plugins
  - trace
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
With trace capture on, some fork-skill messages (a skill with `context: fork`) are still refused with `unsupported_surface_change` in a chat that has earlier messages. All were refused before TASK-49395 too.

1. Fixed here: an ordinary send from an agent chat whose project folder has an `AGENTS.md`, or a send in either lane where a prompt hook adds context.
2. Regenerate, Edit & resend, Resend and Retry in a chat with earlier messages, once anything in it was captured, the fork skill's own message included (as the chat's first captured call there is nothing to replace). Measured with a plugin fork skill, both lanes; Retry with the user's own, with and without an `AGENTS.md`. Continue works, and so does the message after a failed fork-skill turn.
3. The plain message after a fork skill, when the turn before the fork failed. Measured with and without an `AGENTS.md`. Its history skips the failed reply in its middle, which ADR-337 does not admit.
4. A fork skill without an `AGENTS.md` or hook context, once the recorded chat is longer than 256 rows. Measured. One new row replaces the history, and that rule does not reach past 256 rows. The owner's approval left one-row requests out.
5. Regenerate or Edit & resend of an *earlier* message, when it is the first captured call after a fork skill and the chat is longer than 256 rows. Measured with Regenerate. The message after a fork may record a long chat again (owner-approved 2026-12-26); an action may not. Sending an ordinary message first clears it.
6. A fork skill sent with a prompt mix-in, in the situation of item 1. Measured. The mix-in makes the user's row another kind of transform than the one the owner approved. Without an `AGENTS.md` or hook context it is one new row and is captured. By reading: in a chat of more than 256 messages the plain message after that one is then refused, because its row does not show a fork's kind of change.
7. A fork skill with an `AGENTS.md` in a chat whose provider replays its own reasoning checkpoints (Kimi). By reading only: ADR-337 admits no rewritten tail over recorded checkpoints.
8. The first message of a chat of more than 256 rows that was forked right after a fork skill, when the *source* chat has since lost what the proof reads there: every earlier user message deleted, or the chat compacted up to the skill's turn. By reading and with hand-made tables.

The user sees "Not sent: trace capture could not start"; Capture Off for that send works around it.

A fork skill leaves the history out on purpose. ADR-337 admits that for item 1 because the step that runs the skill declares it. The others need their own wording and the owner's approval.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The owner has decided how a request that leaves the history out on purpose is proven, and ADR-337 records it
- [x] #2 With capture on, in a chat with earlier messages, a fork-skill message and the one after it are answered and captured when the project folder has an AGENTS.md or a prompt hook adds context
- [ ] #3 The same holds for Regenerate, Edit & resend, Resend and Retry of a fork-skill message, in both lanes
- [x] #4 A request that lost its history for any other reason is still refused
- [ ] #5 The plain message after a fork skill is captured when the turn before the fork failed
- [ ] #6 A fork-skill message without context rows is captured in a chat of more than 256 recorded rows
- [ ] #7 In a chat of more than 256 messages, Regenerate and Edit & resend of an earlier message are captured right after a fork skill
- [ ] #8 A fork-skill message sent with a prompt mix-in and an AGENTS.md is captured, and so is the plain message after a fork-skill message with a mix-in in a chat of more than 256 messages
- [ ] #9 The same is measured, and captured or its refusal explained, in a chat whose provider replays reasoning checkpoints
- [ ] #10 The first message of a long chat forked right after a fork skill is captured whatever happened to the source chat since, or the limit is accepted and the User Guide says so
<!-- AC:END -->
