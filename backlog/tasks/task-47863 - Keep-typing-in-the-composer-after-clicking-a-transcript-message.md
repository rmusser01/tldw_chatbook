---
id: TASK-47863
title: Keep typing in the composer after clicking a transcript message
status: Done
created_date: 2026-12-19 21:15
updated_date: '2026-12-19 22:30'
labels:
- console
- ux
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). Clicking a message focuses ConsoleTranscript (no FOCUS_ON_CLICK override), so typed letters fire bare-letter message actions (Widgets/Console/console_transcript.py:2813-2826): typing 'Projects' ran r = Regenerate (a paid call) and e = Edit. ADR-299 keeps the letters for keyboard list mode; the defect is the click path. Widgets/Console/console_session_surface.py:161 already sets FOCUS_ON_CLICK = False.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A click selects a message and shows its actions without moving keyboard focus out of the composer
- [x] #2 Keyboard list mode (F6 / j / k) and its letter actions keep working
- [x] #3 Regression test: click a message, type prose, the text lands in the composer and no action fires
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Confirm the cause: Textual's Screen._forward_event focuses the nearest focusable ancestor on MouseDown when its focus_on_click() is true; ConsoleTranscript is can_focus=True with the default FOCUS_ON_CLICK.
2. Regression test (real ChatScreen, app stylesheet): click a message row body (asserting what get_widget_at hits), expect it selected with actions shown, composer still focused, typed "Projects" lands in the draft and no transcript action fires.
3. Set FOCUS_ON_CLICK = False on ConsoleTranscript (precedent: ConsoleSessionTabButton, TASK-33622.7).
4. Re-run the key-ownership suite (F6/j/k/Esc list mode) and the transcript focus/selection files; update chat-basics.md.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Cause: Widgets/Console/console_transcript.py ConsoleTranscript set can_focus = True and kept Textual's default FOCUS_ON_CLICK = True, so textual/screen.py Screen._forward_event (MouseDown -> get_focusable_widget_at -> set_focus) moved focus from the composer to the transcript on any click on a row; the transcript's bare-letter BINDINGS (r Regenerate, e Edit, ...) then took typed prose.

Fix: ConsoleTranscript.FOCUS_ON_CLICK = False (same precedent as ConsoleSessionTabButton, console_session_surface.py). A click still selects the message and shows its action row (the row/transcript on_click handlers are unchanged); focus simply stays where it was. F6/Tab still give the transcript focus, so ADR-299's announced list mode is untouched.

Tests: Tests/UI/test_console_key_ownership.py::test_a_click_on_a_message_selects_it_and_typing_stays_in_the_composer (red before: "the click focused ConsoleTranscript"; green after). The rest of that file (F6/j/Esc ladder, y/u list-mode letters) stays green (28 passed). Also ran test_console_native_transcript, test_console_selection_menu, test_console_selection_copy, test_console_edge_rail_geometry, test_console_transcript_markdown_widget: green. test_console_composer_collapse.py (24) and test_console_hands_free_wiring.py (38) are red with the identical 62 node ids on the base f8f53b7bbd (RecoveryRequired raw_source_selection_changed / config-save and CSS-pin drift), not from this change.

Docs: Docs/User_Guide/console/chat-basics.md (selecting a message; Copy a reply) now says a click leaves the keyboard in the draft and the letter shortcuts work once the transcript has focus (F6, j/k).

Files: tldw_chatbook/Widgets/Console/console_transcript.py, Tests/UI/test_console_key_ownership.py, Docs/User_Guide/console/chat-basics.md.
Review fixes (2026-12-20, independent review of fix/console-ux-C-transcript):
- Major: only the message body was fixed. A clicked transcript button (Copy, More, the written-file Open/Reveal, Review approval, speech, citations, library activity) still took focus. `focus_in_transcript` (composer_run_controls.py:247) exempts that focus from type-to-compose, so the transcript's letter keys fired: typing "Projects" after Copy ran `r` Regenerate. New `TranscriptButton(Button)` with `FOCUS_ON_CLICK = False` (console_assistant_turn.py) is the base of `ConsoleTranscriptActionButton` and those buttons. Tab still lands on them and Enter presses them. A More menu opened by a click (`opener.console_pointer_opened`) returns focus to the composer when it closes (console_message_more_menu.py); a keyboard-opened one still returns to its opener.
- Test (red at 1a73363bf1 on the Copy focus, and again on the More close with only TranscriptButton applied): Tests/UI/test_console_key_ownership.py::test_clicking_a_message_button_leaves_typing_in_the_composer.
- Not changed: buttons in other card modules (canvas, generation, turn-file, video, cleanup-release cards) still take focus on click. That is a follow-up.
Round 3 review fix (2026-12-20):
- The click origin lived on the More button, so an action-row rebuild while More was open lost it. The rebuild retires the stale menu, and focus went to the new button with the transcript's letter keys live. `ConsoleMessageMoreMenu` now carries `pointer_opened` next to `opener_button_id`, and every restore path passes it (dismiss, Escape and dismiss_menu, captured action dispatch).
- Test (red first): Tests/UI/test_console_key_ownership.py::test_a_clicked_more_returns_to_the_composer_after_its_row_is_rebuilt.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
