---
id: TASK-44235
title: Offer a valid background music choice in audiobook generation
status: Done
created_date: 2026-12-02 17:11
priority: low
references:
- tldw_chatbook/UI/STTS_Window.py
- tldw_chatbook/TTS/audiobook_generator.py
- tldw_chatbook/Event_Handlers/STTS_Events/stts_events.py
assignee:
- '@codex'
updated_date: 2026-12-02 20:10
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding AUD-10 on 23b402e74f47f5f5377f5829dd376da8396a945c.

Enable Background Music and submit any otherwise valid book. The control makes the request fail validation before synthesis.

Reached through Speech Lab → Audiobook → Background Music → Generate. Affected code is AudioBookGenerationWidget at STTS_Window.py:1173 and AudioBookRequest.background_music.

Evidence (measured). Submitting exactly the switch value through STTSEventHandler yielded a path_type validation error for input_value=True. The model expects a Path or None.

Smallest improvement. Offer a selectable track when supported, or omit the switch from the available settings until a track can be accepted.

Related work. Searched Background Music, audiobook and the request field. The estimate, voice and output defects have separate triggers.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each displayed music choice produces an accepted request or an actionable field-level correction before synthesis.
- [x] #2 The no-music option stays usable with the same narrator and text.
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
Removed the unsupported background-music switch from the Speech Lab audiobook form. The same narrator and text still reach the recording provider and a failing provider can be retried. Verified in the mounted form and the focused Speech Lab suites (40 tests).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
