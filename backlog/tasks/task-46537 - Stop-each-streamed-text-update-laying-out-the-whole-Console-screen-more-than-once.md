---
id: TASK-46537
title: Stop each streamed text update laying out the whole Console screen more than once
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-12 10:05'
labels:
  - console
  - performance
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
While a reply streams, every text update of the Console transcript lays out the whole screen, and the cost of one layout grows with the number of mounted turns. Three things make it worse than it has to be, all measured on 2026-12-11/12 (dev 3a9adfec6a, Windows, real app on screen, 400 words streamed in 20.4 s; study in the shared notes file `console-stream-layout-findings.md`):

1. The streamed paragraph asks for a layout on every update, though only 47 of 100 updates per reply changed its height.
2. Every update that does change the height is followed by a second whole-screen layout, asked for when the paragraph, its Markdown widget and the transcript record their new size. The other transcript rows have not asked for that second layout since 2026-11-14 (b5116d4690); these three were not covered.
3. The Chat settings summary sits in the Inspector rail, which is collapsed by default. Each context-estimate change (about 0.8 a second during a reply) re-shows its rows inside the hidden rail and repaints one, and Textual answers a repaint of a widget it is not showing by rebuilding its whole widget map (37 to 40 rebuilds per 60 s reply).

Together: 154 whole-screen layout passes per reply where 47 change anything, and about +0.17 UI-thread CPU-seconds per reply for every turn added to a live conversation (3.44 CPU-s per reply at 3 to 8 turns, 8.0 to 8.2 at about 32, quiet machine). The owner chose to fix these three (options A, B and F of the study) on 2026-12-12. Bounding the number of mounted turns (option C) is a separate product decision and is not part of this task.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A streamed text update that leaves the paragraph's wrapped height unchanged repaints the paragraph without asking for a layout, and the new text is what the screen shows
- [ ] #2 A streamed text update that changes the paragraph's wrapped height still lays out, the row grows, and a reader following the tail still sees the last line
- [ ] #3 Recording a new size on the streamed paragraph, its Markdown widget and the transcript asks for no second layout; the transcript's scrollbar still appears when a conversation first overflows and still tracks the content
- [ ] #4 While the Inspector rail is collapsed, a settings-summary change shows no row and asks the screen for no layout and no repaint, and a reader of a hidden row still finds the current text; when the rail opens, its first paint shows every row with the current text and the current shown or hidden state
- [ ] #5 With the Inspector rail open the settings summary behaves as before
- [ ] #6 A Textual version whose private size hook has another shape leaves the app running on Textual's own behaviour, and a test fails naming the hook
- [ ] #7 Tests cover criteria 1 to 6; those for behaviour that changes fail without the change
- [ ] #8 CPU and wall-clock time per action are measured on screen before and after at more than one conversation length, with alternated arms and machine load recorded
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. A (height check): the Console's own Markdown paragraph block (`ConsoleRoleplayMarkdownParagraph`, built in `Widgets/Console/console_transcript.py`) overrides the public `Static.update`. When the block is attached, laid out, not auto-width, and the new content wraps to the laid-out number of lines at the laid-out width, it passes `layout=False`. Anything it cannot establish takes Textual's ordinary path.
2. B (no second pass): move the existing `_size_updated` override out of `TranscriptCompositionMixin` into a shared mixin with the same hidden-overflow rule, guarded by a check of the private hook's signature, and add it to the paragraph block and `ConsoleRoleplayMarkdown` (both hidden overflow). `ConsoleTranscript` scrolls, so the hidden-overflow rule does not cover it; it opts in explicitly, on the ground that a scrollbar appearing or disappearing asks for its own layout (`show_vertical_scrollbar` is `layout=True`, and the scrollbar's `display` changes).
3. F (hidden settings rows): `ConsoleSettingsSummary.sync_state` follows the collapsed-rail pattern of TASK-37000 (`hidden_by_console_rail`, `set_display_under_console_rail`, `rebuild_if_deferred`): while the rail hides it, state updates at once, no row is written or shown, and the rail's opening cascade applies the held rows before its layout.
4. Tests: paragraph update with and without a height change in the real transcript; size echo on the three widgets and the ancestor chain of a streamed paragraph; the hook's signature and `layout=False` behaviour; settings summary hidden, opened and open throughout. Run the Console transcript, inspector and layout-request test files.
5. Measure on screen with the study's probe (product parts switched off by the probe on the same build, arms alternated), then lint, preflight and a draft PR to `dev`.
<!-- SECTION:PLAN:END -->
