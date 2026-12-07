---
id: TASK-45606
title: "Upgrade Character editor progressive disclosure, macros, and TTS polish"
status: Done
assignee:
  - '@antigravity'
created_date: '2026-12-06 21:56'
updated_date: '2026-12-07 00:34'
priority: high
parent_task_id: TASK-45600
labels:
  - roleplay
  - characters
  - tts
  - ux
dependencies:
  - TASK-45601
  - TASK-45603
documentation:
  - Docs/QA/roleplay-ux-review-2026-12-06.md
  - backlog/decisions/046-roleplay-chat-display-identity-and-template-provenance.md
  - backlog/decisions/294-character-tts-generation-profile-ownership.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Fix missing message_example authoring, macro ambiguity, Character editor complexity/40-line empty thumbnail void, and Character TTS / audiobook voice defects (RP-10, RP-15, RP-30).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Example dialogue (message_example / mes_example) is displayed on PersonasCharacterCardWidget and editable in PersonasCharacterEditorWidget, prompt fields carry clear role captions, and a collapsible Composed Prompt & Macro Preview warns explicitly whenever {{persona}} appears (RP-10).
- [x] #2 PersonasCharacterEditorWidget collapses empty avatar/expression thumbnail containers (eliminating the 40-line void), streamlines Tab stops and progressive disclosure, keeps Dictionaries/World Books reachable without nested-scroll trapping, and guards/disables Alternate Greetings controls cleanly (RP-15).
- [x] #3 PersonasCharacterTTSWidget surfaces clear status/toast feedback on unassignable profile selection, aligns Voice profile copy and disabled guidance, and legacy CharacterVoiceWidget fixes recursive sample-text quote mutation and removes fake/unimplemented stubs (RP-30).
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: N/A (implements ADR-046 and ADR-294)
Reason: Authoring UX and bug fixes within existing character card and TTS contracts.

1. Add message_example to Character Card and Editor, add concise role subtitles, and add collapsible Composed Prompt & Macro Preview with {{persona}} warning.
2. Collapse empty thumbnail containers in PersonasCharacterEditorWidget, streamline section disclosure & Alternate Greetings controls, and improve attachment visibility.
3. Add rejection feedback and copy fixes in PersonasCharacterTTSWidget; fix quote accumulation and stub buttons in CharacterVoiceWidget.
4. Verify with character widget, editor, greeting, and TTS tests.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
- Added Example dialogue (message_example / mes_example) display and editing to PersonasCharacterCardWidget and PersonasCharacterEditorWidget, concise prompt role captions, and collapsible Composed prompt & macro preview with inline {{persona}} warning (RP-10).
- Collapsed empty avatar/expression thumbnail containers (eliminating the 40-line dead void), removed inconsistent sparkle emoji, and guarded/disabled Alternate Greetings row controls cleanly (RP-15, RP-35).
- Added inline status + toast explanation when PersonasCharacterTTSWidget rejects unassignable profiles, aligned Voice profile copy and disabled guidance/tooltips, and fixed recursive quote-nesting mutation and stub controls in CharacterVoiceWidget (RP-30).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
