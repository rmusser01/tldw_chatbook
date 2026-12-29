---
id: TASK-56408
title: Capture requests below a saved notice
status: Done
assignee:
- '@claude'
created_date: '2026-12-29 17:50'
labels:
- bug
- console
priority: medium
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
With Capture On, a chat that holds a saved notice such as "Citation repair canceled by user." stops at the trace-capture card: the message after Compact now, every Regenerate and every Edit & resend below the notice are refused. The model never receives these notices. The same goes for a failed image edit's note, and for /help notes in a temporary chat that was saved.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 With Capture On and a saved notice in the chat, the message after Compact now, a Regenerate and an Edit & resend are sent and captured
- [x] #2 The two messages after each of them are captured too, and no request holds the notice
- [x] #3 It also works for notices that are already saved in chats
- [x] #4 The notice of an agent wake or a goal turn still refuses the proof
- [x] #5 The owner's decision is recorded in ADR-337
<!-- AC:END -->

## Implementation Plan

1. Reproduce it through the real controller and store, for each action.
2. Get the owner's decision on the ADR-337 rule.
3. Widen the one query that finds the rows the proof passes over (`history_parents`).
4. Extend the test that pins the rule, and add a journey test.

## Implementation Notes

The trace proof links each message of a request to the one above it in the saved chat. It could pass over a prompt hook's notices only, so any other notice broke the link. The owner decided on 2026-12-29 that it may pass over every ordinary saved notice: one with the origin `hook`, an empty origin or no metadata. The notice of an agent wake or a goal turn, and any other origin, still refuse the proof. ADR-337 has the decision and the measurements.

The change is one SQL condition in `history_parents`. Planning a request and the check just before it is sent both use that function. It reads the saved rows, so chats that already hold such a notice work without a migration.

Checked with a journey test through the real controller and store (Compact now, Regenerate, Edit & resend, and the two messages after each) and with new cases in the test that pins the rule. Both fail on dev 0af25831b4. Three older negative controls in `test_console_hook_context_trace_component.py` removed a hook row's origin and expected a refusal, which the decision now allows. They use an agent wake's notice instead.

The User Guide describes no such limit, so it did not change.

Files: `Chat/console_trace_rewritten_tail.py`, two comments in `Chat/console_trace_service.py`, ADR-337, and three test files under `Tests/Chat`.
