---
id: TASK-44669
title: Reuse the shared PCM WAV header in speech and briefings
status: To Do
assignee: []
created_date: '2026-12-02 23:01'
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
- [ ] #1 TTS and Briefings use the existing WAV header constructor or its single canonical equivalent without importing optional audio dependencies for header construction.
- [ ] #2 Output bytes, mono 16-bit PCM format and caller-specific sample rates remain identical.
- [ ] #3 Tests pin representative headers and both conversion call sites.
<!-- AC:END -->
