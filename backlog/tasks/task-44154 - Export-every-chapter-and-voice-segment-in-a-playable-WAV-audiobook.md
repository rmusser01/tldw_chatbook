---
id: TASK-44154
title: Export every chapter and voice segment in a playable WAV audiobook
status: Done
created_date: 2026-12-02 16:53
priority: high
references:
- tldw_chatbook/TTS/audiobook_generator.py
- tldw_chatbook/TTS/audio_stitch.py
updated_date: 2026-12-02 19:49
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding AUD-04 on 23b402e74f47f5f5377f5829dd376da8396a945c.

Generate WAV output from multiple segments or chapters. A normal WAV reader stops at the first segment even though later bytes remain in the file.

Reached through generate_audiobook → chapter assembly → final export. Affected code is AudioBookGenerator._combine_segments and _combine_chapters at audiobook_generator.py:659 and :679.

Evidence (measured). Two valid mono 8 kHz WAVs of 800 and 1,200 frames with a zero pause went through both real assembly functions. Each result contained three RIFF headers and Python wave exposed only 800 of the 2,000 source frames. AUD-01 and AUD-03 mask this downstream defect in the stock screen.

Smallest improvement. Join decoded frames and write one correct container header. Reuse the existing WAV stitching semantics where formats match, accounting for bounded memory on long books.

Related work. Done TASK-1630 explicitly documents the same WAV failure while creating a separate stitcher for briefings. Its acceptance criteria do not cover audiobook export.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A WAV parser decodes exactly 2,000 frames from the no-gap fixture, with the second segment in order.
- [x] #2 A configured nonzero pause adds the expected number of silent frames in both multi-voice and multi-chapter exports.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: backlog/decisions/306-speech-lab-current-result-and-auto-play.md
Reason: implement the existing audiobook export, selected-voice, and cleanup contracts without changing provider authority or the public request schema.
1. Reproduce each failure through deterministic offline audio synthesis and normal generation.
2. Assemble audio frames in order, including configured pauses, and verify decoded length and sample boundaries on a deterministic WAV fixture.
3. Verify exported audio with independent decoders and run targeted engine and Speech Lab tests.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The WAV writer streams PCM frames and inserts exact frame-counted silence. Mixed-layout segments use optional pydub conversion. The two 1,000-frame segments, chapter and speaker pauses, and unsigned 8-bit conversion passed real parser checks. Targeted checks passed with the supported audio extra, including real ffmpeg exports. Ruff lint and format checks passed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
