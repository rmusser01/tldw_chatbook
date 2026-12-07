---
id: TASK-45602
title: "Fix Roleplay mental model copy, Inspector priority, and cross-mode parity"
status: Done
assignee:
  - '@antigravity'
created_date: '2026-12-06 21:56'
updated_date: '2026-12-07 00:34'
priority: high
parent_task_id: TASK-45600
labels:
  - roleplay
  - personas
  - ux
  - copy
dependencies: []
documentation:
  - Docs/QA/roleplay-ux-review-2026-12-06.md
  - Docs/Architecture/character-chat.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Resolve the ADR-037/325/346 mental-model contradiction and cross-mode/Inspector UX friction (RP-03, RP-14, RP-25, RP-27, RP-31, RP-34, RP-35): honest assistant-side Persona descriptors, Inspector CTA-first layout and dynamic avatar width, conversation search header preservation, honest Preview handoff copy and live Persona prompt drafts, cross-mode empty states and Inspector metadata parity, Roleplay-Console handoff polish, and raw-enum/jargon cleanup.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Roleplay mode descriptor and architecture docs accurately describe Personas as assistant profiles/workspace defaults per ADR-037/325/346 instead of 'who you play in the chat' (RP-03).
- [x] #2 Inspector renders primary CTAs above the fold at 120x40, dynamically fits avatar width at 80x24 without right clipping, keeps 'Conversations (N)' intact during keyword search, reduces transcript action bar bloat, honors user_display_name, and avoids cluttering non-Buddy modes (RP-14).
- [x] #3 Preview pane uses honest Console-draft tooltip copy, reads live unsaved Persona edits in system_prompt(), honors user_display_name, formats fallback provider cleanly, and preserves **bold** markdown (RP-25).
- [x] #4 Personas, Dictionaries, and Lore display helpful empty-state guidance, PersonaProfileCardWidget displays Mode/Enabled/Personality, Inspector shows accurate Dictionary/Lore validation and attachment summaries, and Personas/Dicts/Lore gain expected parity controls (RP-27).
- [x] #5 Roleplay-to-Console handoffs use clear user-facing toasts, keep Back to Console accessible whenever return_focus is active, and gate Chat now on roleplay_has_unsaved_work() (RP-31).
- [x] #6 Leaked snake_case enums, raw validation codes, roadmap stubs, dead mode constants, duplicate _update_purpose_line() calls, and punctuation/emoji drift are cleaned up (RP-34, RP-35).
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: N/A (aligns UI copy with existing ADRs 037, 046, 325, 346)
Reason: Aligns live copy and layout with already-ratified ADRs.

1. Update roleplay_frame_state.py MODE_DESCRIPTORS and Docs/Architecture/character-chat.md.
2. Reorder PersonasInspectorPane so CTAs sit above Avatar/Conversations, fit avatar width dynamically, separate search snapshot sub-line from Conversations header, and show accurate Dictionary/Lore status.
3. Update PersonasPreviewController/Pane copy, live Persona prompt draft support, user_display_name, and regex.
4. Add mode empty states, enrich PersonaProfileCardWidget fields, fix Console handoff toasts/Back button/dirty gate, and clean up raw enums/jargon/stubs.
5. Verify with Roleplay header, inspector, preview, and card tests.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
- Replaced contradictory MODE_DESCRIPTORS['personas'] copy in roleplay_frame_state.py and Docs/Architecture/character-chat.md with assistant-side Persona descriptions matching ADR-037/325/346 (RP-03).
- Reordered PersonasInspectorPane CTA-first above avatar/conversations, dynamically fitted avatar width to min(24, pane_inner_width), added dedicated #personas-conversations-snapshot sub-line so keyword search preserves 'Conversations (N)', contextualized independent Buddy buttons to characters/personas, set #personas-conversation-actions height to auto, and honored [chat_defaults].user_display_name (RP-14).
- Updated Preview promotion tooltip honestly, wired live unsaved Persona edits into system_prompt(), honored user_display_name and _provider_label(), and preserved **bold** markdown (RP-25).
- Added empty-selection guidance for Personas/Dictionaries/Lore, enriched PersonaProfileCardWidget (Personality, Mode, Status), enabled Sort for Dictionaries/Lore, wired Dictionary validation counts & attachment counts into Inspector, kept Back to Console visible whenever return_focus is active, gated Chat now on roleplay_has_unsaved_work(), updated launch toast, and cleaned up leaked enums/jargon/stubs/duplicate calls (RP-27, RP-31, RP-34, RP-35).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
