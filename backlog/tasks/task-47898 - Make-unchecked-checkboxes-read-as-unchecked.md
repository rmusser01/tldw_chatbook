---
id: TASK-47898
title: Make unchecked checkboxes read as unchecked
status: Done
created_date: 2026-12-19 21:28
labels:
- design-system
- ux
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). Checkboxes render ▐X▌ whether on or off in the first-run wizard and dialogs (Textual default glyph). Check backlog/docs lessons for prior decisions first.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Unchecked and checked states are visually distinct at a glance in the app theme
- [x] #2 Regression snapshot or style test covers both states
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Read lessons-live-verification.md's checkbox entry and the existing per-surface fixes (MCPSchemaForm, the theme dark-mode toggle, StateCheckbox/SetupCheckbox) before choosing.
2. TDD: a style test against the production CSS bundle, in a dark and a light theme, that the off glyph is drawn in the box's own fill and the on glyph is not.
3. One app-wide rule in components/_forms.tcss for every stock Checkbox (off: X in the box fill; on: restated success tone), then rebuild the CSS bundle.
4. Run the checkbox, contrast and theme tests; update the User Guide where it describes the old look.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Every stock Checkbox now shows an empty box when off and its X in the success tone when on, in any theme.

Cause: Textual's `ToggleButton` draws the same `X` in both states and tells them apart by colour only. Its DEFAULT_CSS paints the off X `$panel-darken-2` on `$panel` (textual/widgets/_toggle_button.py, `& > .toggle--button`), a dark X that still reads as ticked (fg 0,15,24 on 36,47,56 in textual-dark; 166 on 208 grey in textual-light). The app had fixed this per surface only: SetupCheckbox (wizard), StateCheckbox (shared, glyph-based), StateGlyphCheckbox (Library ingest), GlyphCheckbox (prompt variables), and CSS for MCPSchemaForm and the theme dark-mode toggle. About 100 plain `Checkbox(` calls in 52 files kept the default, among them the first-run Summary step's "Get to know you after setup" (lessons-live-verification.md, TASK-34100.2.6).

Change: one app-wide rule in css/components/_forms.tcss. `Checkbox > .toggle--button` takes `color: $panel`, the box's own fill, so off is a blank box. `Checkbox.-on > .toggle--button` restates `$text-success`, because app CSS outranks DEFAULT_CSS whatever the specificity. The bundle (css/tldw_cli_modular.tcss) was rebuilt. Glyph subclasses draw a space when off, so they look the same as before; id- and container-scoped rules (MCPSchemaForm, #settings-theme-dark-mode) are app CSS too and more specific, so they still win. RadioButton is not a Checkbox and is unchanged.

Limit: the off cell still holds an `X` character painted in the background colour. A plain-text capture or a NO_COLOR terminal still shows `▐X▌`. Surfaces that must read in monochrome should use StateCheckbox; swapping all ~100 call sites was out of scope for "in the app theme".

Docs: Docs/User_Guide/settings.md (Appearance) says how checkboxes look.

Test: Tests/UI/test_checkbox_off_state_style.py::test_off_checkbox_glyph_is_blank_and_on_glyph_shows[textual-dark|textual-light], read against the production bundle (red before the rule in both themes).


Related run: test_checkbox_off_state_style, test_checkbox_height_render, test_settings_theme_card_contrast, test_personas_inspector_pane, test_task_25831_console_toggle_glyphs, test_theme_contrast, test_non_obscuring_focus_contract: 2057 passed, 3 failed. The three (test_personas_inspector_pane.py::test_avatar_thumbnail_falls_back_to_box_dims_for_non_text_renderable, test_theme_contrast.py::test_input_caret_paints_at_non_text_contrast_on_every_theme and ::test_roleplay_items_search_placeholder_and_typed_text_clear_aa_on_every_theme) fail the same way with the base CSS restored (an AttributeError and two 300 s timeouts), so they are not from this rule.
Review r1 (2026-12-20): the Personas inspector's disabled "include TTS" box was not covered. Its rule lives in the widget's DEFAULT_CSS, which is the widget-defaults tier, so the app rule's `$panel` X always won over its `color: $text`; the X was `$panel` on that box's `$surface` fill, a faint X on the box. (The note above wrongly listed this box among the overrides that still win.) The dead `color: $text` line is gone, and css/components/_forms.tcss has an app-tier `#personas-export-include-tts:disabled > .toggle--button { color: $surface; }`. Bundles rebuilt. `Tests/UI/test_personas_inspector_pane.py::test_disabled_tts_checkbox_stays_legible` now also checks that the box's glyph is painted in its own fill, against the production bundle (red before: 36,47,56 on 30,30,30). A `color: $surface` in the widget rule alone stayed red, which showed the tiering.
Review r2 (2026-12-20): r1 assumed the box is off whenever it is disabled. It is not: unsaved edits disable it and keep `value` (personas_inspector_pane.py `export_enabled = selected and not unsaved`), so a ticked box looked empty. `#personas-export-include-tts.-on:disabled > .toggle--button` now restates `$text-success`. The legibility test also checks the checked-and-disabled case (red before: $surface on $surface).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
