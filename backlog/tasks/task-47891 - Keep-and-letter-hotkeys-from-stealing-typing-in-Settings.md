---
id: TASK-47891
title: Keep '/' and letter hotkeys from stealing typing in Settings
status: Done
created_date: 2026-12-19 21:26
labels:
- settings
- ux
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). In Settings '/' jumps to the category filter unless an Input/TextArea is focused (UI/Screens/settings_screen.py:34885-34902) and each further '/' selects all; typing in Providers with no focus triggered 't' = Test; after Escape, Tab did not move focus into the form ('Focused setting: None').
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 '/' opens the filter only when focus is in the rail or nowhere editable
- [x] #2 Single-letter hotkeys do not fire while a value is being edited, and Tab after Escape moves into the form
- [x] #3 Pinned tests (test_slash_refocus_selects_existing_filter_text, test_slash_in_one_pane_mode_opens_the_rail_with_its_filter) still hold or are updated deliberately
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce in a real mounted Settings screen (Providers): type '/', 't', 's' into a focused field; press Esc then Tab and record where focus lands.
2. Trace the cause in `SettingsScreen.on_key` before changing it.
3. TDD: pin typing-in-a-field (AC1/AC2 first half), Tab-after-Esc returns to the released field, and the landing Tab still starts at the rail.
4. Fix in `on_key` only (remember the field Esc released; Tab with nothing focused returns to it while it is still in the focus chain), keeping settings_screen.py's line count flat.
5. Re-run the pinned slash tests and the Settings focus/search/key suites.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Tab after Esc now returns to the field Esc released; '/' and letter keys typed into a focused field stay in the field (pinned).

Cause (traced before the change, branch fix/console-ux-F-settings at f8f53b7bbd, 2026-12-19): `SettingsScreen.on_key`, the Tab branch (settings_screen.py:34940-34947 on base), sent Tab with nothing focused to `_focus_category(OVERVIEW)`. The Esc branch just above it (34903-34918, task-1560) releases a field with `set_focus(None)`, so Esc then Tab always landed on the rail's Overview row ("Focused setting: None"), and the letters typed next were s/r/t on the rail. Reproduced in a mounted Settings ▸ Providers (endpoint, API key and provider filter fields): after Esc, Tab focused `settings-category-overview`.

What changed (settings_screen.py, net 0 lines; its budget had no headroom):
- The Esc branch records the released field's id; Tab with nothing focused looks that id up in the focus chain and refocuses it. An id lookup, not a widget reference, so a save or test that rebuilds the form still finds the field. With nothing released (landing, or the field gone after a category switch) Tab keeps its rail target.
- The two '/' branches did the same thing and are now one condition. Behaviour is unchanged: '/' opens the filter from the rail, a button, the nav bar or with nothing focused, and a focused Input/TextArea types it. An open Select overlay type-searches and stops the key itself (Textual 8.2.8 `SelectOverlay._on_key`).

Decisions:
- AC2's "while a value is being edited": the s/r/t actions already return early while an Input/TextArea has focus (`_settings_text_entry_has_focus`), and those widgets consume printable keys first. After Esc the field is released on purpose: task-1560's "Esc, s save" contract, which the footer advertises. That is unchanged, so letters after Esc still act; Tab is now the way back to typing.
- A closed Select is not treated as being edited: a user picks a value and then presses s to save.

Tests: Tests/UI/test_settings_typing_hotkeys.py (3 tests; the Tab test failed on base, landing on settings-category-overview). Pinned tests test_slash_refocus_selects_existing_filter_text and test_slash_in_one_pane_mode_opens_the_rail_with_its_filter pass unchanged. The related run (typing file, category sweep, scope inspector, rail labels, hub -k slash/tab/escape/search: 53 passed) had 5 reds. 3 in test_settings_scope_inspector_focus.py fail identically on base (RecoveryRequired: raw_source_selection_changed from the scratch profile; these tests are not private-profile tests). 2 in test_settings_console_rail_labels.py pass when re-run alone (load ~90).

Docs: Docs/User_Guide/settings.md keyboard table (/ and Tab rows).
Review r1 (2026-12-20): Tab walks `focus_chain` only when nothing is focused and Esc released a field with an id, and the released id is cleared on every Tab, so it is used once. New test `test_the_released_field_is_returned_to_once` (red before: the second Tab went back into the field).
`test_slash_and_letter_keys_type_into_a_focused_field` is kept only as an end-to-end pin of AC1's behaviour, not as a regression test for this change. Base already typed "/" and letters into the field, because Input consumes printable keys before Settings' `on_key` and its s/r/t bindings see them; the walkthrough lost typing because Tab had landed on the rail. It passed with the fix reverted and under two mutations (2026-12-20): the screen's Input/TextArea exemption for "/" removed, and "t" made a priority binding. So it guards no code path in this screen.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
