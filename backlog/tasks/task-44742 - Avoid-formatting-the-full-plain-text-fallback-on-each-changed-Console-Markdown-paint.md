---
id: TASK-44742
title: >-
  Avoid formatting the full plain-text fallback on each changed Console Markdown
  paint
status: To Do
assignee: []
created_date: '2026-12-03 02:07'
updated_date: '2026-12-03 02:11'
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
- [ ] #1 On a mounted default Markdown response, doubling P at a fixed B does not repeatedly format full prefixes through the plain fallback. Instrument formatter input at two or more sizes and verify zero fallback-only body characters, or linear total incremental work.
- [ ] #2 The final visible text, Markdown append/replace behavior, selected variant, metadata-only changes, terminal status, and roleplay presentation remain correct.
- [ ] #3 Selecting the actual plain-text renderer still produces its styled content. Unchanged polling does not trigger additional rows or formatter passes.
<!-- AC:END -->
