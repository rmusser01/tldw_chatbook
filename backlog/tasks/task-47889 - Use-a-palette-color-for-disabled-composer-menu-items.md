---
id: TASK-47889
title: Use a palette color for disabled composer menu items
status: Done
created_date: 2026-12-19 21:25
labels:
- console
- design-system
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). The impeccable detector flagged an off-palette literal: .console-composer-menu-item:disabled { color: rgb(245,245,245); } at tldw_chatbook/css/features/_console.tcss:2648.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The rule uses a design-system token
- [x] #2 The CSS bundle is regenerated and preflight passes
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Measure the painted colour of a disabled composer-menu row (compositor, shipping CSS) in the five shipped themes used by test_console_modal_theme_frames.py, before any change.
2. Replace the literal in .console-composer-menu-item:disabled with the design-system token for readable disabled text, and regenerate the bundle.
3. Measure again. Update the TASK-1801 contract test that pinned an rgb literal, and add a painted legibility test with a 3:1 floor across the themes.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Finding: the literal never painted. A disabled row's computed colour on the base was Color(255,255,255,a=0.6), which renders as #9E9E9E on #0D0D0D in textual-dark and #4E4E4E on #C3C3C3 in textual-light, not rgb(245,245,245). `Button.-style-default:disabled` (css/components/_buttons.tcss:52, bundle line 1219-1227) has higher specificity, (0,2,1) against (0,2,0) for `.console-composer-menu-item:disabled`, and paints `$ds-text-disabled-readable`. The menu rule's `text-style: none` and `text-opacity: 1` do apply. Only its colour line was dead.

Change: css/features/_console.tcss:2648 now reads `color: $ds-text-disabled-readable;` (one line; stream C's code-block scrollbar rules are elsewhere in the file). The painted colour is the same before and after, measured in all five themes: textual-dark 7.25:1, textual-light 4.72:1, paper_light 3.67:1, solarized_light 3.73:1, high_contrast_yellow_black 6.53:1. So there is no visible change and no User Guide edit. The bundle was regenerated with tldw_chatbook/css/build_css.py; check_bundle_sync passes.

Tests:
- Tests/UI/test_master_shell_design_system_contract.py::test_disabled_menu_rows_survive_textuals_compounded_dim pinned "rgb >= 240, not a token". That pin was written for a colour that never painted. It now requires the token and points at the painted check. It is red on the base source.
- New Tests/UI/test_console_modal_theme_frames.py::test_disabled_composer_menu_rows_read_in_every_theme[5 themes] measures a disabled row with the compositor against a 3:1 floor (TASK-1801's). It passes on the base and on the branch with the same values.
- Contract file and theme-frames file: 33 passed.

Preflight (HOME scratch): all derived-artifact checks passed, including the CSS bundle sync.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
