---
id: TASK-47855
title: Collapse long model thinking by default and show its live size
status: Done
created_date: 2026-12-19 21:11
labels:
- console
- ux
priority: medium
assignee:
- '@claude'
updated_date: 2026-12-21 18:57
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). A reasoning model's live thinking (several minutes of maze arithmetic) filled the transcript; the only status was 'Streaming reply…'.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Long live thinking is collapsed to a short preview with a live size count and a toggle to expand: past 1,200 characters a live block folds to its title, which shows its size and its latest words. Changed 2026-12-21: a short block still opens as before, because a few lines are readable inline and the existing open-then-close contract stays; the problem was minutes of thinking filling the transcript
- [x] #2 The run status distinguishes thinking from writing the reply
- [x] #3 Existing thinking-display tests stay green or are updated deliberately
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Fold: a live block past 1,200 characters collapses to its title (helpers in Chat/console_turn_grouping.py; the auto-open in console_transcript.py skips a long block and its pending auto-collapse fires once it grows long). A manual toggle is kept.
2. Title: live blocks are titled 'Thinking · N chars · …latest words'; ended blocks keep 'Thinking'.
3. Run status: ConsoleChatStore.live_reply_phase tells thinking from writing; console_send_activity_copy shows 'Thinking…' for the thinking phase.
4. Tests through the transcript and the store; update existing thinking-display tests deliberately where they pin the old copy.
5. User guide: chat-basics.md thinking disclosures.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Fold: Chat/console_turn_grouping.py adds LIVE_THINKING_FOLD_CHARS = 1200, `thinking_is_long` and `live_thinking_label`. In Widgets/Console/console_transcript.py (the thinking-ref loop, ~4295), a live block that is already long is not auto-opened, and a pending auto-collapse fires once the block grows long. A manual toggle is still kept, as before. A live block is titled "Thinking · N chars · …latest words" (the latest 72 characters, whitespace collapsed); an ended block is titled "Thinking" again. The label is a literal Content in a one-row header, so a long preview is clipped at the row edge and the status word stays visible.

Run status: ConsoleChatStore.live_reply_phase returns "writing" once answer text streams, "thinking" while only displayable thinking has arrived, and "" otherwise. has_live_reply_output now reads it, so its meaning is unchanged. console_send_activity_copy takes reply_phase and shows "Thinking…" for the thinking phase. Proprietary (text-free) thinking still reads "Waiting for reply…", as the TASK-34100 tests require.

Decision: fold past a size, not always. A short thought stays readable inline and the existing auto-open/auto-collapse behaviour (and its tests) is kept. AC #1 was reworded with that reason.

Tests: Tests/UI/test_console_thinking_fold.py covers three things: a block opens, then folds once long with its size and preview, and a manual open is kept; a block that arrives long starts folded; the store phase and status copy move from Waiting to Thinking to Streaming. Negative controls failed for each. Tests/UI/test_console_thinking_live_tail.py now opens the block the way a user would (the toggle), since a long block starts folded. That is the one deliberate update to existing thinking-display tests. test_console_thinking_presentation, test_console_turn_grouping, test_console_send_activity_copy and test_console_live_reply_output_proprietary_thinking pass unchanged.

Live (2026-12-21, sandboxed app at 235x52 against a fake llama.cpp): the title read "▸ Thinking · 55,254 chars · …pellet count -217. · live" and the status row read "Run: Thinking…". A click opened the block, which showed its live tail.

Files: Chat/console_turn_grouping.py, Chat/console_chat_store.py (+3, under its unchanged pin), UI/Console_Modules/agent.py, Widgets/Console/console_transcript.py (+2; the final pin is in TASK-47850's 2026-12-26 entry), the two test files, Docs/User_Guide/console/chat-basics.md.
PR #4333 merge-gate review fixes (2026-12-26): `ConsoleChatStore.has_live_reply_output` had no production caller (the run status reads `live_reply_phase`) and is deleted. Its tests now assert `live_reply_phase` itself, which keeps what they pinned ("" for proprietary-only thinking and a finished or quarantined reply, "writing" for answer text, "thinking" for displayable thinking): Tests/Chat/test_console_live_reply_output_proprietary_thinking.py, Tests/UI/test_console_send_activity_copy.py, Tests/UI/test_console_thinking_fold.py.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
