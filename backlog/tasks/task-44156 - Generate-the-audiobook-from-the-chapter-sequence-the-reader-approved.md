---
id: TASK-44156
title: Generate the audiobook from the chapter sequence the reader approved
status: Done
created_date: 2026-12-02 16:54
priority: medium
references:
- tldw_chatbook/UI/STTS_Window.py
- tldw_chatbook/Widgets/TTS/chapter_editor_widget.py
- tldw_chatbook/Event_Handlers/STTS_Events/stts_events.py
- tldw_chatbook/TTS/audiobook_generator.py
assignee:
- '@codex'
updated_date: 2026-12-02 20:19
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding AUD-06 on 23b402e74f47f5f5377f5829dd376da8396a945c.

Reorder, split, or edit detected chapters and press Generate with chapters enabled. The UI can display the edited sequence while synthesis uses freshly detected chapters from the original content.

Reached through Speech Lab → edit chapter order/content → Generate → AudioBookGenerator.generate_audiobook. Affected code is AudioBookGenerationWidget._generate_audiobook at STTS_Window.py:1125 and :1194; STTSEventHandler.handle_audiobook_generate.

Evidence (established by code inspection). The widget reads chapter_editor.get_chapters() for the book title but posts self.detected_chapters; the handler constructs AudioBookRequest without event.chapters; the generator calls ChapterDetector.detect_chapters on request.content. Inspected the edit methods and all three ownership transfers. The startup failure AUD-01 precedes this stage.

Smallest improvement. Freeze the approved chapter list at send and keep its order/content through the request and synthesis. Preserve the single-source-text path when chapter mode is off.

Related work. Done TASK-36100, TASK-36130 and TASK-36363 preserve detection/input freshness. None carries the edited list into generation.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A deliberately reordered or edited two-chapter book reaches the recording adapter in the approved order with the edited text.
- [x] #2 Turning chapter mode off still renders the current single text and later edits cannot mutate an already admitted run.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: N/A
Reason: Restore the established Speech Lab editor and generation request flow, existing optional estimate presentation and synthesis capabilities.
1. Reproduce the mounted submission, observed synthesis, field handling and retry with a recording backend.
2. Preserve the reviewed chapter snapshot across submission, and make optional presentation independent of generation.
3. Verify the affected Speech Lab flows and document their behavior.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Generate snapshots the active editor sequence and text when submitted and reads the current complete source as one chapter when chapter mode is off. Mounted tests run the full standalone generator through a WAV recording provider, check the approved texts and selected narrator in order, and verify that a later edit cannot mutate the submitted run. Programmatic preview updates no longer rename the replacement chapter, and each completed segment records its resolved voice so later chapters proceed. A combined run with the separate export engine change decoded an 18,000-frame WAV.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
