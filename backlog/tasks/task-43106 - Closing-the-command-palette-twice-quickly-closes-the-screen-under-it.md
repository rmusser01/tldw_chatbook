---
id: TASK-43106
title: Closing the command palette twice quickly closes the screen under it
status: Done
assignee:
  - '@claude'
created_date: '2026-11-29 18:50'
updated_date: '2026-11-29 21:40'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - navigation
  - bug
dependencies: []
priority: medium
references:
  - tldw_chatbook/UI/stable_command_palette.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Two quick dismissals of the command palette close the palette and then the screen under it, and the app is left blank. TASK-41051's live check found it on dev f25b733e25 and on its branch: with Research open, Ctrl+P, type, then two fast clicks outside the palette (or Escape and a click). On the branch the next navigation then crashed with `ScreenStackError: No screens on stack`; whether it also crashes on dev was not recorded.

The app's palette is `StableCommandPalette`, which overrides only the keyboard selection. Other dialogs that close on a click outside were not checked.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Dismissing the command palette twice in a row, by two clicks outside, by Escape and a click, and by Escape twice, leaves the screen under it mounted and usable; shown red first
- [x] #2 Navigating afterwards works
- [x] #3 The notes say whether the app's other click-outside dialogs have the same fault
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce in `Tests/UI/test_command_palette_selection_race.py` (the palette's own file) with the real `StableCommandPalette` over a real pushed screen: two clicks outside, Escape plus click, click plus Escape, and Escape twice, each pair handed to the app before the palette's pump runs. Red on the base. Then navigate and press a key on the screen under it (AC#1, AC#2). Add the same journey once on the real `TldwCli` with Research open.
2. Confirm the cause in Textual 8.2.8: `Screen.dismiss` pops whatever is on top, so a second dismissal already queued on the palette pops the screen below. `SafeModalDismissMixin.dismiss` (TASK-33622.10) already refuses this for our dialogs; the palette is a Textual `CommandPalette` and does not use the mixin.
3. Guard `StableCommandPalette.dismiss`, the one method every close of the palette goes through (click outside, Escape, choosing a command).
4. Pin what must keep working: a single dismissal, choosing a command, and a command that opens another screen.
5. AC#3: survey every modal class by its method resolution order for a `dismiss` that does not go through the mixin's guard, and say which of those close on a click outside.
6. Covering tests, preflight, live check.
7. Round 1b (ruling): the theme search that the palette's "Theme" command opens is Textual's stock palette with the same fault. Route `App.search_themes` through `StableCommandPalette` if one small override does it; red first in the real-app journey.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Cause.** Textual 8.2.8's `Screen.dismiss` pops whatever is on top of the stack, not the screen that called it. A second dismissal that reaches the palette after the first one popped it therefore popped the screen under it. Two clicks in one batch are both forwarded to the palette before it handles the first. Escape beside a click does it when the app is briefly busy: Escape's binding runs on the app's own pump, so a click queued there first is forwarded to the palette, and the binding then closes the palette before it handles that click. `SafeModalDismissMixin.dismiss` (TASK-33622.10) has refused exactly this for our dialogs; the palette is Textual's `CommandPalette` and has no mixin.

**Fix.** `StableCommandPalette.dismiss` returns an already-complete awaitable unless the palette is the app's top screen. Every close goes through it (a click outside, Escape, choosing a command). No Textual private is overridden.

**Red first** (6 failed, 25 passed with this task's first commit's file on base code, `Tests/UI/test_command_palette_selection_race.py -n 4`; 7 failed, 25 passed with the final file, the seventh being the theme case below): `click-click-idle`, `escape-click-busy`, every-second-close, the covered palette, and both real-app cases. Each fails with the default screen on top where the screen under the palette is asserted (the covered case: the palette itself). **Escape twice and click-then-Escape are not red at the base** through real keys: Textual looks an Escape binding up on the current screen, which is no longer the palette by then. They are pinned all the same, and the palette's own Escape action run twice is red at the base (every-second-close).

**Still works** (green before and after): one dismissal, a chosen command, and a command that opens another screen.

**Live check**, 235x60, scratch profile, Research open, Ctrl+P, text typed, two SGR clicks in one write. Dev: the window goes blank (0 non-blank rows) and the next F4 ends the app with `ScreenStackError` (its scratch log), so dev does crash on the next navigation. Branch: Research stays after one click, two clicks, Escape plus click and Escape twice, and F4 then opens Settings.

**AC#3: the other click-outside dialogs do not have the fault.** A method-resolution survey of every modal class under `tldw_chatbook` found 224. 140 take `SafeModalDismissMixin`, whose `on_click` is the only code that closes a dialog of ours on a click outside (137 declare a content box; the image viewer closes on any click through the same guarded request), and whose `dismiss` already refuses when the dialog is not on top. `ConfirmationDialog` under two queued clicks outside keeps the screen under it. The other 84 are plain `ModalScreen`s (the palette among them). None of the other 83 closes on a click outside; their only mouse handler, `ChatbookTemplatesWindow.on_click`, selects a card. They use Textual's unguarded `dismiss`, so a second Escape action or button press on them is not protected. One exception outside our classes was Textual's own theme search (Ctrl+P, "Theme", `App.search_themes`), which pushes the stock `CommandPalette` and had the fault; fixed in round 1b below. The 83 plain dialogs, `_PrivateGGUFFileOpen.dismiss` (it calls `Screen.dismiss` directly and so skips the mixin's guard) and the double Enter below are proposed as follow-ups.

**Seen, not changed.** Enter twice in one batch runs the chosen command twice: the palette still handles the second Enter after the first closed it. Before the fix it also closed the screen under it; that part is gone.

**Round 1b: the theme search.** `TldwCli.search_themes` opens Textual's own theme provider in `StableCommandPalette`, so the palette's "Theme" command closes safely too. Red first: `test_the_real_app_keeps_its_screen_and_still_navigates[action_change_theme-click]` left the default screen where Research is asserted (1 failed, 2 passed), and passes with the override. `App.search_commands`, the only other place Textual pushes the stock palette, has no caller in the app.

**Files.** `tldw_chatbook/UI/stable_command_palette.py`, `tldw_chatbook/app.py`, `Tests/UI/test_command_palette_selection_race.py`. The test file runs on no PR lane; whole-file lane entry requested from the coordinator.
<!-- SECTION:NOTES:END -->
