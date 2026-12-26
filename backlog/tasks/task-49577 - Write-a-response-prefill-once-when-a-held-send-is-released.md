---
id: TASK-49577
title: Write a response prefill once when a held send is released
status: Done
assignee:
  - '@claude'
created_date: '2026-12-25 19:45'
labels:
  - console
  - bug
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A Console send with a response prefill can be held at the "Trace capture blocked" card. When the user releases it, the prefill appears twice in the finished reply (`Answer:Answer:...`), and that text is saved and sent back to the model as history on later turns. The request itself is correct, so the user sees a mistake the model did not make.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A held prefilled send released with "Send without capture" shows the prefill once
- [x] #2 A held prefilled send released with "Retry capture" shows the prefill once, also when it is held more than once
- [x] #3 Both hold for a pinned and for a one-shot prefill
- [x] #4 The saved reply has the same text as the reply on screen
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce with a controller test that holds a prefilled send at the trace card and releases it.
2. Fix where the direct route puts the prefill in the reply row, so that every way of sending the same row again is covered.
3. Check the other ways a held or failed prefilled reply is sent again.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The direct route shows the prefill in the reply row before the provider is entered. A send held at the trace card keeps that row, and each way out of the card runs the route again on it, so the prefill was appended once per run (three times after two holds). The doubled text was also what got saved.

- `ConsoleChatStore.start_stream_content` replaces what a pending or streaming reply holds instead of adding to it, and `_run_direct_provider_reply` uses it for that one write. The fix is there rather than on the card, so every way of sending the same row again is covered. A finished or failed reply still raises before anything changes, and a stopped one is left alone, as before.
- Other ways a prefilled reply is sent again, from reading the code: "Retry response" on a recovery card with a live continuation reaches the same call, so it had the same bug and is fixed with it. A compaction hold happens before the prefill is written. Retry of a failed reply empties the row first. Continue, Regenerate and Edit start a new row. The agent route never writes the prefill ahead of the provider.
- `start_stream_content` is listed in the fork transition census beside the two methods it calls.
- Checked in the running app on 2026-12-25 against `dev` at 548cf60297, with a local fake llama.cpp server: a pinned `Answer:` held at the card, held again by "Retry capture", then released with "Send without capture" gave `Answer:FAKE-REPLY` on screen and in the database.
- `Tests/Chat/test_console_prefill_held_send.py` covers both prefill kinds and both ways out. All four of those cases failed before the fix.
- Why the card appears on the second prefilled message is task-42583 and is unchanged.
<!-- SECTION:NOTES:END -->
