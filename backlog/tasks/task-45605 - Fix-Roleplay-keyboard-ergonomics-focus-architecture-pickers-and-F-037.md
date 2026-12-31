---
id: TASK-45605
title: "Fix Roleplay keyboard ergonomics, focus architecture, pickers, and F-037"
status: Done
assignee:
  - '@antigravity'
created_date: '2026-12-06 21:56'
updated_date: '2026-12-07 00:34'
priority: high
parent_task_id: TASK-45600
labels:
  - roleplay
  - keyboard
  - accessibility
  - ux
dependencies:
  - TASK-45601
documentation:
  - Docs/QA/roleplay-ux-review-2026-12-06.md
  - backlog/decisions/152-roleplay-mode-keys-single-letters-nav-layer-reserved.md
  - backlog/decisions/299-tui-keybinding-and-footer-hint-conventions.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Fix keyboard traps, single-letter mode-key leaks, F6/Tab focus ergonomics, mouse-only controls, modal Escape/SafeModalDismissMixin omissions, list mark affordances, and F-037/ADR-299 compliance across Roleplay (RP-11, RP-12, RP-22, RP-23, RP-24).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Single-letter mode keys (c/p/d/l) do not hijack focus when focused on Select/SelectCurrent/SelectOverlay or inside active editors, and focused PersonaBuddyWidget scopes keys consistently with Esc blur and compact focus hint (RP-11).
- [x] #2 F6 cycles cleanly back to RoleplayItemList and primary center controls, mode switches auto-highlight row 0 without loading, Header blocked chip and Inspector avatar thumbnail are keyboard-focusable/activatable, wrapper VerticalScrolls are removed from Tab order, and Console-return restores Roleplay focus instead of nav-home (RP-12).
- [x] #3 Server Characters re-enables + New/Ctrl+N using new_chooser_options() with disabled reasons, every gated button in Roleplay/Inspector/Studios carries a disabled-reason tooltip (F-037), and footer hints accurately reflect active context including m mark and 80x24 esc back (RP-22).
- [x] #4 ConversationAttachPicker, DictionaryAttachPicker (consolidated/safe), TagFilterPicker, PersonaVisualCustomStateDialog, and TTS portability dialogs all support Escape + SafeModalDismissMixin; attach pickers support Enter-select, Horizontal dialog-buttons, disabled Attach when unselected, and empty states; TTS portability dialogs display profile names and diffs (RP-23).
- [x] #5 Items list gutter marking offers a wider hit target (x=0..2) with clear mark/unmark affordance and tooltip flip, keeps Clear visible in Marks bar at 100-120 cols, indicates active Tag filters, and retains a subtle unfocused cursor marker (RP-24).
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: N/A (enforces existing ADR-152, ADR-299, and design-language.md section 3)
Reason: Fixes keyboard accessibility and focus-contract violations.

1. Guard single-letter mode keys on Select/SelectCurrent/SelectOverlay and active edit contexts; tighten PersonaBuddyWidget key handling and Esc blur.
2. Fix _WORKBENCH_FOCUS_TARGETS, auto-highlight row 0 on mode switch, make header blocked chip & avatar thumb focusable, set can_focus=False on wrapper scrolls, and restore focus on screen resume.
3. Re-enable + New/Ctrl+N in Server Characters mode, add missing disabled-reason tooltips across Roleplay/Inspector/Studios, and fix _shortcut_context() footer hints.
4. Upgrade attach pickers, TagFilterPicker, PersonaVisualCustomStateDialog, and TTS portability dialogs with SafeModalDismissMixin, Escape, Enter-select, empty states, and profile comparison summaries.
5. Improve list gutter hit zone/affordances, Marks bar Clear visibility, and active Tag filter styling.
6. Verify with keyboard, focus, picker, and footer tests.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
- Blocked single-letter mode keys (c/p/d/l/[ ]) while focused on or inside Select/SelectCurrent/SelectOverlay, and added Esc blur + key containment to PersonaBuddyWidget (RP-11).
- Fixed _WORKBENCH_FOCUS_TARGETS to target personas-library-rows first in Library and primary detail controls in Center, made #personas-header-blocked and #personas-inspector-avatar-thumb keyboard-focusable/activatable, set can_focus=False on wrapper VerticalScrolls, and restored Roleplay focus from nav-home on screen resume (RP-12).
- Kept + New / Ctrl+N enabled in Server Characters mode so new_chooser_options() works as designed, added F-037 disabled-reason tooltips across Roleplay/Inspector/Studios, and aligned _shortcut_context() footer hints (advertising m mark, list-scoped s/space, ctrl+s in Dict/Lore, prioritizing ctrl+s & esc at 80x24) (RP-22).
- Upgraded ConversationAttachPicker, DictionaryAttachPicker (unified inheritance), WorldBookPicker, DictionaryPicker, TagFilterPicker, PersonaVisualCustomStateDialog, and TTS portability dialogs with SafeModalDismissMixin, Escape, Horizontal dialog-buttons, Enter-select, empty states, and profile comparison summaries (RP-23).
- Widened gutter_mark_columns() to full gutter with mark/unmark tooltip flip, kept Clear visible in Marks bar at width >= 20, styled active Tag filter, and retained unfocused list cursor highlight via $ds-surface-sunken (RP-24).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
