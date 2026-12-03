---
id: TASK-44322
title: Exercise streaming dictation retry through the current controller owner
status: Done
created_date: 2026-12-02 17:25
priority: low
references:
- Tests/UI/test_console_dictation_streaming.py
- tldw_chatbook/UI/Console_Modules/dictation.py
assignee:
- '@codex'
updated_date: 2026-12-02 19:58
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding QA-06 on 23b402e74f47f5f5377f5829dd376da8396a945c.

Run the named repository test against the audited dev revision in a disposable checkout. The regression fails before it can observe segment classification or retained transcript text.

Reached through Console dictation retry test → streaming session → lazy controller. Affected code is test_streaming_retry_merges_prefix_and_classifies_each_logical_segment and ConsoleStreamingDictationSession._controller.

Evidence (measured). The test assigns session._controller and receives AttributeError because the active streaming session exposes a getter-only property. Two adjacent tests use the same assignment.

Smallest improvement. Seed the controller through its current lazy instance/factory seam in the affected retry tests.

Related work. Searched exact node, getter error and Console dictation retry test tasks. No matching task was found.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The retry test reaches the transcript merge and classifies each logical segment.
- [x] #2 Neighboring retry and clear cases use the supported seam and fail if their transcript or cleanup behavior changes.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: N/A
Reason: Test-only correction against the current runtime ownership and executable argv contracts.
1. Run the failing tests and inspect the current controller and launcher seam.
2. Exercise retry/clear through the factory and valid or unusable executable paths through argv.
3. Verify adjacent tests and document red/green evidence.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Retry and clear tests now create their recording controller through the lazy owner factory and use the admitted test profile for voice command classification. The real mounted retry merges the prefix, records the recovered text, dispatches stop once, and drops stale-generation replay.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
