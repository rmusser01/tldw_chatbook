---
id: TASK-44742
title: >-
  Avoid formatting the full plain-text fallback on each changed Console Markdown
  paint
status: Done
assignee:
  - '@codex'
created_date: '2026-12-03 02:07'
updated_date: '2026-12-12 23:52'
labels:
  - code-audit
dependencies: []
references:
  - 'tldw_chatbook/Chat/console_streaming_request.py:660'
  - 'tldw_chatbook/Chat/console_chat_store.py:14403'
  - 'tldw_chatbook/UI/Screens/chat_screen.py:18089'
  - 'tldw_chatbook/Widgets/Console/console_transcript.py:618'
  - 'tldw_chatbook/Widgets/Console/console_transcript.py:895'
  - 'tldw_chatbook/Widgets/Console/console_transcript.py:1773'
  - 'tldw_chatbook/Widgets/Console/console_transcript.py:8071'
  - 'tldw_chatbook/Widgets/Console/console_transcript.py:8300'
  - 'Tests/UI/test_console_transcript_markdown_widget.py:135'
  - Tests/UI/test_console_transcript_sync_gate.py
  - 'Tests/UI/test_console_transcript_markdown_widget.py:471'
  - 'Tests/UI/test_console_transcript_fence_throttle.py:123'
documentation:
  - Docs/Development/codebase-audit.md
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Mounted characterization on dev cc4b278db5f5. All cited sources and tests are byte-identical on final Study merge 06f4dec310ff.

The stock 0.2-second Console poll sends just the new suffix to a mounted assistant Markdown row. Its changed-row signature first formats the same reply in full through the unused plain-text fallback. With 48 ordinary provider chunks and 12 changed paints, the visible Markdown received twelve 32-character suffixes, 384 characters total. The fallback formatter processed accumulated lengths 42, 74, …, 394, totaling 2,616 characters. If P changed paints add B characters apiece, that hidden formatter does B×P(P+1)/2 body-character work plus O(P) fixed decoration. Idle polls do not have this cost. At 24 and 48 changed paints the visible row appended 768 and 1,536 characters and the fallback processed 9,840 and 38,112 respectively. Completion did not update the visible body again.

Determine whether the active Markdown row changed without rendering its plain fallback solely to build the row signature. Keep actual plain rendering, non-append edits, variants, metadata and terminal presentation correct.

Related work and boundaries

TASK-259 caches unchanged row signatures and collapses chunk lists. TASK-34959 handles fence detection, TASK-34961 skips producer snapshots, TASK-41802.1 optimizes store projection and TASK-33272 concerns idle/row restyling and action parsing. PRs #3898 and #3900 address producer queues and agent gating. None removes this changed-row plain formatter.

Evidence locations

- tldw_chatbook/Chat/console_streaming_request.py:660
- tldw_chatbook/Chat/console_chat_store.py:14403
- tldw_chatbook/UI/Screens/chat_screen.py:18089
- tldw_chatbook/Widgets/Console/console_transcript.py:618
- tldw_chatbook/Widgets/Console/console_transcript.py:895
- tldw_chatbook/Widgets/Console/console_transcript.py:1773
- tldw_chatbook/Widgets/Console/console_transcript.py:8071
- tldw_chatbook/Widgets/Console/console_transcript.py:8300
- Tests/UI/test_console_transcript_markdown_widget.py:135
- Tests/UI/test_console_transcript_sync_gate.py
- Tests/UI/test_console_transcript_markdown_widget.py:471
- Tests/UI/test_console_transcript_fence_throttle.py:123
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 On a mounted default Markdown response, doubling P at a fixed B does not repeatedly format full prefixes through the plain fallback. Instrument formatter input at two or more sizes and verify zero fallback-only body characters, or linear total incremental work.
- [x] #2 The final visible text, Markdown append/replace behavior, selected variant, metadata-only changes, terminal status, and roleplay presentation remain correct.
- [x] #3 Selecting the actual plain-text renderer still produces its styled content. Unchanged polling does not trigger additional rows or formatter passes.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: N/A
Reason: Restore the existing public behavior and ownership contract identified in the audit.

1. Reproduce the triggering behavior through tldw_chatbook/Chat/console_streaming_request.py and add or run the focused regression before modifying production code.
2. Determine whether the active Markdown row changed without rendering its plain fallback solely to build the row signature. Keep actual plain rendering, non-append edits, variants, metadata and terminal presentation correct.
3. Verify the affected public callers and edge cases with the focused tests, including this acceptance outcome: Selecting the actual plain-text renderer still produces its styled content. Unchanged polling does not trigger additional rows or formatter passes.
4. Review the patch and publish the fix against dev with verification evidence.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
37 Console renderer, metadata, variant and roleplay checks and two size ratchets passed. Across eight and sixteen store-to-widget paints the mounted Markdown appended only 32 new characters each time. The plain-text fallback processed zero characters. All 53 Console turn-activity cases passed with cryptography. Eleven previously failing hosted Markdown cases also reproduced on clean dev. The final module passes all 24 under normal pytest selection after admitting its mounted profile. [Implementation PR #3959](https://github.com/rmusser01/tldw_chatbook/pull/3959).

On December 12, 2026, verified the fix delivered by [#4002](https://github.com/rmusser01/tldw_chatbook/pull/4002) on [dev at abf3c256bf](https://github.com/rmusser01/tldw_chatbook/commit/abf3c256bf6d59cde568090daac2b0a7768e85e0). Focused regression checks passed in `Tests/UI/test_console_transcript_markdown_widget.py`. The existing plan applies. Closing this record changes no architecture.
<!-- SECTION:NOTES:END -->
