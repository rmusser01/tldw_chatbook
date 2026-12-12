---
id: TASK-44719
title: >-
  Preserve both local speech history writes when two app instances use one
  profile
status: Done
assignee:
  - '@codex'
created_date: '2026-12-03 01:40'
updated_date: '2026-12-12 23:52'
labels:
  - code-audit
dependencies: []
references:
  - 'tldw_chatbook/Audio_Services_Interop/local_audio_services_service.py:71'
  - 'tldw_chatbook/Audio_Services_Interop/local_audio_services_service.py:147'
  - 'tldw_chatbook/Audio_Services_Interop/local_audio_services_service.py:169'
  - 'tldw_chatbook/Audio_Services_Interop/local_audio_services_service.py:363'
  - 'tldw_chatbook/app_service_wiring.py:3201'
  - 'Tests/Audio_Services/test_local_audio_services_service.py:11'
documentation:
  - Docs/Development/codebase-audit.md
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remote dev cc4b278db5f5 · audit audio-history (P1).

Two independently constructed app-scoped local audio services loaded one history JSON. Two successful sequential create_audio_speech calls returned the same ID (1). Reopening retained only the second text/audio. Atomic replacement protects a single write but each owner publishes its stale snapshot.

Allocate IDs and apply history changes against current durable state as one interprocess-safe operation. Preserve the existing history format or migrate it explicitly.

Related work and boundaries

Speech Lab PR #3909 concerns voice profiles. The current reload test exercises one writer.

Evidence locations

- tldw_chatbook/Audio_Services_Interop/local_audio_services_service.py:71
- tldw_chatbook/Audio_Services_Interop/local_audio_services_service.py:147
- tldw_chatbook/Audio_Services_Interop/local_audio_services_service.py:169
- tldw_chatbook/Audio_Services_Interop/local_audio_services_service.py:363
- tldw_chatbook/app_service_wiring.py:3201
- Tests/Audio_Services/test_local_audio_services_service.py:11
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Two independent owners of the same profile return distinct IDs and both successful audio records survive reopening, including payload and text.
- [x] #2 A favorite/delete interleaved with another owner's create preserves the independent mutation and unrelated entries.
- [x] #3 An interrupted write leaves readable previous history. A legacy single-owner history remains readable.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: backlog/decisions/023-tts-adapter-registry-and-audio-cpp-runtime-boundary.md
Reason: Restore the existing public behavior and ownership contract identified in the audit.

1. Reproduce the triggering behavior through tldw_chatbook/Audio_Services_Interop/local_audio_services_service.py and add or run the focused regression before modifying production code.
2. Allocate IDs and apply history changes against current durable state as one interprocess-safe operation. Preserve the existing history format or migrate it explicitly.
3. Verify the affected public callers and edge cases with the focused tests, including this acceptance outcome: An interrupted write leaves readable previous history. A legacy single-owner history remains readable.
4. Review the patch and publish the fix against dev with verification evidence.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
All 22 scoped Audio and maintenance tests passed. Two spawned processes retained both texts, byte payloads and IDs. A failed atomic rename preserved the file and permitted retry. [Implementation PR #3949](https://github.com/rmusser01/tldw_chatbook/pull/3949).

On December 12, 2026, verified the fix delivered by [#4000](https://github.com/rmusser01/tldw_chatbook/pull/4000) on [dev at abf3c256bf](https://github.com/rmusser01/tldw_chatbook/commit/abf3c256bf6d59cde568090daac2b0a7768e85e0). Focused regression checks passed in `Tests/Audio_Services/test_local_audio_history_writers.py`, `Tests/Backup_Recovery/test_audio_history_admission.py`. No new ADR is needed for this status update. The implementation plan retains the original ADR reference.
<!-- SECTION:NOTES:END -->
