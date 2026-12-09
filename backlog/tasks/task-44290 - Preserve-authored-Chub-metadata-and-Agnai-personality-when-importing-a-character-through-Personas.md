---
id: TASK-44290
title: Preserve authored Chub metadata and Agnai personality when importing a character
  through Personas
status: Done
created_date: 2026-12-02 17:23
priority: high
references:
- tldw_chatbook/UI/Screens/personas_screen.py
- tldw_chatbook/UI/CCP_Modules/ccp_character_handler.py
- tldw_chatbook/Character_Chat/Character_Chat_Lib.py
- tldw_chatbook/Character_Chat/character_card_formats.py
assignee:
- '@codex'
updated_date: 2026-12-02 20:00
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding MED-01 on 23b402e74f47f5f5377f5829dd376da8396a945c.

Import an ordinary Chub V2 card carrying top-level Chub extensions, or a named Agnai file with persona attributes, through local Personas. Imports report success. The saved/exported Chub card loses its rating, Chub attribution and version history. The Agnai character loses its authored personality before it can be used in chat.

Reached through PersonasScreen character file import at personas_screen.py:14518 → ccp_character_handler.import_character_card_with_outcome → public file importer → SQLite add_character_card → export_character_card_to_json. Affected code is import_character_card_from_json_string; import_and_save_character_from_file_with_outcome.

Evidence (measured). mediaextras-character-result.json: current public file handler persisted Chub extensions as {} and omitted extensions on export. The standalone detector kept id 42, slug, rating 4.5 and two versions. It converted the Agnai persona to “species: elf”, while both the saved and exported personality were empty. Real on-disk CharactersRAGDB; two fresh characters. A nameless generic JSON object was correctly rejected.

Smallest improvement. Recognize format-specific card envelopes before permissive V2/V1 normalization on the public file import route. Keep the existing lenient and nameless-card fallbacks.

Related work. Searched task and archive titles/contents for Chub, Agnai, detector symbols, public file import and metadata preservation. Completed TASK-38604 implemented the detector and tests that call only it; the measured fall-through in the distinct production importer requires a follow-up. TASK-429 covers separately embedded lorebooks.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Import both supported source files through the Personas handler, read the rows back and export them again. Each retains its source-specific fields and personality.
- [x] #2 Plain V1 and V2 cards, valid nested names and the rejection of nameless generic cards retain their current behavior.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no. ADR path: backlog/decisions/007-personas-workbench-route-consolidation.md. Reason: use the existing source format parsers in the established import path. Reproduce public import, persistence and export for Chub and Agnai. Preserve native and nameless card behavior.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Personas file import preserves Chub metadata and Agnai personality through real SQLite persistence and a second export. Native V1/V2, nested names and nameless generic cases retain their behavior. The four focused source and service suites passed 71 tests.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
