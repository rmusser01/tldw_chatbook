---
id: TASK-44669
title: Reuse the shared PCM WAV header in speech and briefings
status: Done
assignee:
  - '@codex'
created_date: '2026-12-02 23:01'
updated_date: '2026-12-12 23:52'
labels:
  - code-audit
  - audio
dependencies: []
references:
  - 'tldw_chatbook/Audio/wav_writer.py:19-44'
  - 'tldw_chatbook/TTS/audio_service.py:257-281'
  - 'tldw_chatbook/Subscriptions/briefing_audio.py:279-312'
  - 'tldw_chatbook/Subscriptions/briefing_audio.py:722'
documentation:
  - Docs/Development/codebase-audit.md
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Codebase audit AUD-15 (P3) on dev f6f6e6c5a4.

TTS AudioService and Subscriptions both implement the same 44-byte RIFF/WAVE header byte by byte. Audio.wav_writer already exposes a stdlib-only constructor. Three fixtures at 8, 16 and 44.1 kHz produced byte-for-byte matches across all three implementations.

Source evidence

- tldw_chatbook/Audio/wav_writer.py:19-44
- tldw_chatbook/TTS/audio_service.py:257-281
- tldw_chatbook/Subscriptions/briefing_audio.py:279-312,722

Existing work checked

TASK-1719 covers briefing audio test residuals. Searched WAV header reuse and the two helper names.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 TTS and Briefings use the existing WAV header constructor or its single canonical equivalent without importing optional audio dependencies for header construction.
- [x] #2 Output bytes, mono 16-bit PCM format and caller-specific sample rates remain identical.
- [x] #3 Tests pin representative headers and both conversion call sites.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: backlog/decisions/023-tts-adapter-registry-and-audio-cpp-runtime-boundary.md
Reason: Restore the existing public behavior and ownership contract identified in the audit.

1. Reproduce the triggering behavior through tldw_chatbook/Audio/wav_writer.py and add or run the focused regression before modifying production code.
2. TTS and Briefings use the existing WAV header constructor or its single canonical equivalent without importing optional audio dependencies for header construction.
3. Verify the affected public callers and edge cases with the focused tests, including this acceptance outcome: Tests pin representative headers and both conversion call sites.
4. Review the patch and publish the fix against dev with verification evidence.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Both conversion paths produced identical PCM bytes at 8, 16, 24 and 44.1 kHz, including an empty stream. The standard library WAV reader confirmed sample rate, width and channels. [Implementation PR #3934](https://github.com/rmusser01/tldw_chatbook/pull/3934).

On December 12, 2026, verified the fix delivered by [#3999](https://github.com/rmusser01/tldw_chatbook/pull/3999) on [dev at abf3c256bf](https://github.com/rmusser01/tldw_chatbook/commit/abf3c256bf6d59cde568090daac2b0a7768e85e0). Focused regression checks passed in `Tests/Audio/test_wav_writer.py`. No new ADR is needed for this status update. The implementation plan retains the original ADR reference.
<!-- SECTION:NOTES:END -->
