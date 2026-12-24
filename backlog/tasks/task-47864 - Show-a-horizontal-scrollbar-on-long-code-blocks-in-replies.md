---
id: TASK-47864
title: Show a horizontal scrollbar on long code blocks in replies
status: Done
created_date: 2026-12-19 21:15
updated_date: '2026-12-19 22:30'
labels:
- console
- ux
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). Long code lines in replies look clipped: Textual's MarkdownFence sets overflow scroll hidden with scrollbar-size-horizontal: 0 and the repo never overrides it (Widgets/Console/console_transcript.py:1611).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Console reply code blocks show a horizontal scrollbar when a line overflows
- [x] #2 The CSS bundle is regenerated and preflight passes
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Confirm the cause: Textual 8.2.8 MarkdownFence DEFAULT_CSS sets overflow: scroll hidden with scrollbar-size-horizontal: 0, and no repo rule overrides it.
2. Regression test with the app stylesheets: a reply with one over-wide and one short fence; the wide fence reserves a horizontal scrollbar (scrollbar_size_horizontal >= 1), the short one does not.
3. Add a Console rule (.console-markdown-body MarkdownFence { overflow-x: auto; scrollbar-size-horizontal: 1; }) in css/features/_console.tcss and regenerate the bundle with css/build_css.py.
4. check_bundle_sync / preflight; note it in chat-basics.md.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Cause: Textual's MarkdownFence (textual/widgets/_markdown.py, DEFAULT_CSS) uses overflow: scroll hidden with scrollbar-size-horizontal: 0, so a wide code line was scrollable but showed no scrollbar and read as clipped; nothing in the repo overrode it.

Fix: one rule in tldw_chatbook/css/features/_console.tcss, scoped to reply bodies: `.console-markdown-body MarkdownFence { overflow-x: auto; scrollbar-size-horizontal: 1; }`. `auto` shows the bar only when a line overflows; Textual's auto height adds the bar's row when it is shown, so no code line is covered. Bundle regenerated with `python tldw_chatbook/css/build_css.py`; check_bundle_sync passes.

Tests: Tests/UI/test_console_transcript_markdown_widget.py::test_long_code_lines_show_a_horizontal_scrollbar_short_ones_do_not (red before: scrollbar_size_horizontal was 0 for the wide fence; green after).

Docs: Docs/User_Guide/console/chat-basics.md notes the scrollbar on wide code blocks.

Files: tldw_chatbook/css/features/_console.tcss, tldw_chatbook/css/tldw_cli_modular.tcss (generated), Tests/UI/test_console_transcript_markdown_widget.py, Docs/User_Guide/console/chat-basics.md.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
