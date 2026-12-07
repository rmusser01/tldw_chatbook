---
id: TASK-45604
title: "Fix Dictionary and Lore runtime honesty, form labeling, and Try-It"
status: Done
assignee:
  - '@antigravity'
created_date: '2026-12-06 21:56'
updated_date: '2026-12-07 00:34'
priority: high
parent_task_id: TASK-45600
labels:
  - roleplay
  - dictionaries
  - lore
  - console
  - ux
dependencies:
  - TASK-45603
documentation:
  - Docs/QA/roleplay-ux-review-2026-12-06.md
  - Docs/Architecture/character-chat.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Align live Console execution of Dictionaries and Lore with Roleplay authoring & Try-It, fix unlabeled/cramped entry forms and split-commit Enabled switches, and improve Try-It diagnostics (RP-04, RP-18, RP-26).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Live Console passes active character char_data into Dictionary and World Book collection (and Console inspector) so Character-attached Dictionaries and World Books genuinely execute in Console chats (RP-04).
- [x] #2 Live Console honors active Dictionary max_tokens/strategy and preserves entry list order as tie-breaker consistent with Roleplay Settings and Try-It, and Lore mode/Try-It display a clear warning whenever [character_chat] enable_world_info is False (RP-04).
- [x] #3 Dictionary and Lore entry/settings forms label every input, switch, and TextArea visibly, split the 8-control Dictionary entry row cleanly, unify Enabled switch commit semantics, promote Save settings to primary + add Discard, confirm entry Delete, show inline errors on empty Lore Add/Update, and guard Dictionary settings Save against races/stale selection (RP-18).
- [x] #4 Dictionary and Lore Try-It indicate when previewing saved vs unsaved edits, warn explicitly when testing a disabled Lore book, label Lore Position options honestly, add Before/After and Fired/Near-miss section headers with click-to-jump, and remove the disabled 'Include recent turns (soon)' stub (RP-26).
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: N/A
Reason: Aligns runtime prompt transforms and authoring forms with existing documented character-chat contracts.

1. Wire active character char_data into console_configuration_capture.py, console_runtime.py, and UI/Console_Modules/retrieval.py.
2. Honor dictionary max_tokens/strategy/order in Console runtime and surface enable_world_info=False warning in Lore detail & Try-It.
3. Re-layout PersonasDictionaryDetailWidget and PersonasLoreDetailWidget forms with visible labels, unified Enabled commit model, primary Save + Discard, destructive confirmed Delete, empty-field validation, and guarded Dictionary settings save.
4. Enhance Dictionary/Lore Try-It with dirty notice, disabled-book notice, honest Position labels, section headers, and click-to-jump.
5. Verify with dictionary, lore, and console prompt-transform tests.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
- Wired active character char_data into console_configuration_capture.py, console_runtime.py, and UI/Console_Modules/retrieval.py so Character-attached Dictionaries and World Books execute and appear in Console (RP-04).
- Added 'list_order' strategy and resolve_active_chatdict_settings() in Chat_Dictionary_Lib.py so Console honors active Dictionary max_tokens/strategy and list-order tie-breaking; added [character_chat] enable_world_info=false warning banners in Lore detail, Lore Try-It, and Console inspector (RP-04).
- Re-laid out Dictionary & Lore forms with visible labels on every input, switch, and TextArea, humanized strategy/position/validation labels, promoted Save settings to primary + added Discard, styled Delete destructive + disabled row actions when unselected, added inline empty/bounds validation for Lore, and guarded Dictionary settings save with is_current() + move_cursor=False (RP-18).
- Made Dictionary/Lore Try-It scrollable/collapsible with Before/After & Fired/Near-miss headers, unsaved-state and disabled-book warnings, honest Position labels, and removed the disabled 'Include recent turns (soon)' stub (RP-26).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
