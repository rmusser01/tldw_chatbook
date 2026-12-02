---
id: TASK-44151
title: Let Speech Lab start an audiobook after showing its cost estimate
status: Done
created_date: 2026-12-02 16:52
priority: high
references:
- tldw_chatbook/Event_Handlers/STTS_Events/stts_events.py
- tldw_chatbook/UI/STTS_Window.py
- tldw_chatbook/TTS/audiobook_generator.py
assignee:
- '@codex'
updated_date: 2026-12-02 20:17
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding AUD-01 on 23b402e74f47f5f5377f5829dd376da8396a945c.

Press Generate on a valid short book with any narrator or output format. The request fails before synthesis starts.

Reached through Speech Lab → Audiobook → Generate → STTSAudioBookGenerateEvent → handler. Affected code is STTSEventHandler.handle_audiobook_generate at stts_events.py:2765; AudioBookGenerationWidget._estimate_cost.

Evidence (measured). With the production handler, a short WAV request and a recording synthetic TTS service, the error notification said AudioBookGenerator has no attribute get_cost_estimate. The adapter received zero requests. The widget already calculates and displays an estimate before posting the event.

Smallest improvement. Use the existing estimate surface or a shared supported estimate function. Make generation independent of the optional estimate.

Related work. No match for get_cost_estimate or a Speech Lab generation admission failure. Done TASK-19576 restored source import, a different action.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A valid request reaches synthesis once and the UI displays eventual success or the actual synthesis error.
- [x] #2 Estimation failure cannot prevent a valid generation or disable retry.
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
The mounted Speech Lab now starts synthesis once per Generate action, displays the provider error and enables retry even when the optional estimate failed. An offline recording provider received both independent attempts. The UI persistent diagnostic records only the exception class; the handler dropped a redundant import-error diagnostic. Reviewed both inventory entries. The focused Speech Lab suites passed (40 tests), including the mounted retry case repeated with the real generator.
Inspected the persistent handler and estimate statements and recorded the two changes in the inventory. A real captured handler log contains only the exception class while the mounted UI receives the provider's original error.
A deterministic mounted regression submits while the narrator choices are reloading. Textual 8's real Select.NULL sentinel stays in the form with a field-level correction; choosing the narrator permits both attempts. This also covers the existing Kokoro separator/selection behavior.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
