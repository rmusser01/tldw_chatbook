---
id: TASK-44152
title: Synthesize supported intermediate audio for the default M4B audiobook export
status: Done
created_date: 2026-12-02 16:53
priority: high
references:
- tldw_chatbook/TTS/audiobook_generator.py
- tldw_chatbook/TTS/audio_schemas.py
- tldw_chatbook/UI/STTS_Window.py
updated_date: 2026-12-02 19:49
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding AUD-02 on 23b402e74f47f5f5377f5829dd376da8396a945c.

Choose the default M4B output for an ordinary chapter. The generator rejects the request before the first audio byte can be produced.

Reached through Speech Lab default M4B → AudioBookGenerator.generate_audiobook → speech request validation. Affected code is AudioBookGenerator._generate_chapter_audio at audiobook_generator.py:605 and OpenAISpeechRequest.response_format.

Evidence (measured). The public generator with one short chapter and a controlled service raised the Pydantic response_format error for m4b. The service had zero calls. WAV as a control reached the service. The estimate failure in AUD-01 masks this later failure in the screen.

Smallest improvement. Request a provider-supported segment format and mux the final chapters into the selected M4B container. Surface mux failure to the user.

Related work. Searched response_format, M4B, audiobook defaults and generation. TASK-1630 addresses a separate briefing renderer.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The default selection synthesizes each chapter using an admitted format and produces a decodable M4B with chapter metadata.
- [x] #2 A failed final encode reports failure without returning an incorrectly named success file.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: backlog/decisions/306-speech-lab-current-result-and-auto-play.md
Reason: implement the existing audiobook export, selected-voice, and cleanup contracts without changing provider authority or the public request schema.
1. Reproduce each failure through deterministic offline audio synthesis and normal generation.
2. Use playable PCM intermediates and encode the final M4B with real chapter metadata; exercise the installed ffmpeg/ffprobe if present.
3. Verify exported audio with independent decoders and run targeted engine and Speech Lab tests.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Speech providers receive WAV and pass one assembled timeline to the final encoder. The default M4B carries escaped metadata and chapter start/end times; encoder failure removes partial output. Verified AAC media and both chapter titles and offsets with ffprobe. Targeted checks passed with the supported audio extra, including real ffmpeg exports. Ruff lint and format checks passed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
