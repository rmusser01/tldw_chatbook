---
id: TASK-56453
title: Focused buttons in the Console Prompts dialog lose their label
status: Done
assignee:
  - '@claude'
created_date: '2026-12-28 16:20'
updated_date: '2026-12-28 16:20'
labels:
  - console
  - ui
  - accessibility
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A keyboard user moving through the Console's Prompts dialog cannot read the button they are on. After opening Mix-ins and pressing Back, the focused "Mix-ins · N enabled" button shows only the top edge of a heavy frame. The same happens to the three Recipe starting points, to the title row of a focused Prompt, and on an 80x24 terminal to Improve, Previous, Next, Back and Close. Found while checking TASK-54907 in the real app.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The Mix-ins button keeps its full label readable while focused, including after Back returns focus to it.
- [x] #2 Every other button in the Browse and Recipe views of the dialog keeps its label readable while focused, at 235x60 and at 80x24.
- [x] #3 A focused button still shows a cue that does not depend on colour alone.
- [x] #4 An automated test fails when focus hides a label in this dialog.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: N/A
Reason: one style rule follows an existing focus pattern.

1. Compare the text on screen of every button in the dialog with and without focus on `origin/dev`.
2. Change the dialog's shared focus rule to the side rails that the Library and the file pickers use.
3. Rebuild the generated CSS, add a test on the composited screen, and check in the real app.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Cause: `#console-prompts-modal Button:focus` set `outline: heavy`. Textual draws an outline over the widget's own cells, so its top edge replaced the first text row, which is the whole label of a one-row button.

Fix: the rule in `css/features/_console_prompts.tcss` now sets only `outline-left` and `outline-right`, as `Button.library-canvas-action:focus` and `FileSystemPickerScreen Button:focus` already do. The rails land on the label's side padding. The bold underline from the app-wide `Button:focus` rule is unchanged. The Mix-ins view keeps its own fill-and-underline focus rule. `css/screen_modal_console_prompts.tcss` is rebuilt.

Trade-off: three-row buttons, which were readable before, lose the top and bottom of their frame. One rule for the whole dialog keeps focus looking the same at every size.

Test: `test_focused_buttons_keep_their_label_readable` reads the composited screen at 235x60 and 80x24 for ten buttons in Browse and Recipe. It fails with the stylesheet from `origin/dev` 51c7766b23.

Checked in the real app on 2026-12-28 with a scratch profile, at 235x60. With the `origin/dev` stylesheet, Back left `┏━━━┓` in place of the Mix-ins label; with this change it reads `┃Mix-ins · 0 enabled┃`, and the focused Recipe starting points are readable too. At 80x24 the real-app check covered only the focused Close button, which is readable; the test covers the rest at that size.
<!-- SECTION:NOTES:END -->
