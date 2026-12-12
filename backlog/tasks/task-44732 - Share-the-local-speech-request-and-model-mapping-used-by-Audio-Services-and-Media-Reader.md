---
id: TASK-44732
title: >-
  Share the local speech request and model mapping used by Audio Services and
  Media Reader
status: Done
assignee:
  - '@codex'
created_date: '2026-12-03 01:48'
updated_date: '2026-12-12 23:52'
labels:
  - code-audit
dependencies: []
references:
  - 'tldw_chatbook/Audio_Services_Interop/local_audio_services_service.py:184'
  - 'tldw_chatbook/Audio_Services_Interop/local_audio_services_service.py:254'
  - 'tldw_chatbook/Media/local_media_reading_service.py:3261'
  - 'tldw_chatbook/Media/local_media_reading_service.py:5393'
  - Tests/Audio_Services/test_local_audio_services_service.py
  - 'Tests/Media/test_media_reading_scope_service.py:5497'
documentation:
  - Docs/Development/codebase-audit.md
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remote dev cc4b278db5f5 · audit speech-reuse (P3).

The two active owners implement identical synthesis, provider routing, internal model IDs and content types. The four function bodies match after source locations/docstrings are removed. A new provider or MIME rule requires coordinated edits; tests injecting a generator bypass this shared decision.

Put the byte-producing adapter and pure mappings under one lazy TTS owner. Both callers should still own their admission, history and response envelopes.

Related work and boundaries

TASK-44669 concerns RIFF headers. ADR-023/304 distinguish TTS routing and settings owners.

Evidence locations

- tldw_chatbook/Audio_Services_Interop/local_audio_services_service.py:184
- tldw_chatbook/Audio_Services_Interop/local_audio_services_service.py:254
- tldw_chatbook/Media/local_media_reading_service.py:3261
- tldw_chatbook/Media/local_media_reading_service.py:5393
- Tests/Audio_Services/test_local_audio_services_service.py
- Tests/Media/test_media_reading_scope_service.py:5497
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Both public callers route the same model/voice/speed/format to the same internal provider and return the same joined bytes for multiple chunks, with errors propagated.
- [x] #2 Pin default and explicit speeds, supported and fallback MIME mappings, and the optional-import boundary.
- [x] #3 Audio history side effects and Media Reader filenames/metadata stay covered independently, including custom generator injection.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: backlog/decisions/023-tts-adapter-registry-and-audio-cpp-runtime-boundary.md
Reason: Restore the existing public behavior and ownership contract identified in the audit.

1. Reproduce the triggering behavior through tldw_chatbook/Audio_Services_Interop/local_audio_services_service.py and add or run the focused regression before modifying production code.
2. Put the byte-producing adapter and pure mappings under one lazy TTS owner. Both callers should still own their admission, history and response envelopes.
3. Verify the affected public callers and edge cases with the focused tests, including this acceptance outcome: Audio history side effects and Media Reader filenames/metadata stay covered independently, including custom generator injection.
4. Review the patch and publish the fix against dev with verification evidence.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
44 focused checks passed. Both callers shared eight model routes and six MIME types. The wider Audio/Media run had the same six failures as its base. [Implementation PR #3953](https://github.com/rmusser01/tldw_chatbook/pull/3953).

On December 12, 2026, verified the fix delivered by [#4000](https://github.com/rmusser01/tldw_chatbook/pull/4000) on [dev at abf3c256bf](https://github.com/rmusser01/tldw_chatbook/commit/abf3c256bf6d59cde568090daac2b0a7768e85e0). Focused regression checks passed in `Tests/Media/test_local_media_reading_service.py`. No new ADR is needed for this status update. The implementation plan retains the original ADR reference.
<!-- SECTION:NOTES:END -->
