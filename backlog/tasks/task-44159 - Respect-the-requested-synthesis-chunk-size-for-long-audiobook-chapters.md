---
id: TASK-44159
title: Respect the requested synthesis chunk size for long audiobook chapters
status: Done
created_date: 2026-12-02 16:55
priority: medium
references:
- tldw_chatbook/TTS/audiobook_generator.py
- tldw_chatbook/Event_Handlers/STTS_Events/stts_events.py
updated_date: 2026-12-02 19:49
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding AUD-09 on 23b402e74f47f5f5377f5829dd376da8396a945c.

Synthesize a chapter or single-speaker segment longer than the configured request limit. The provider receives a single oversized input, which can be rejected or truncated by a limited backend.

Reached through Speech Lab → audiobook event max_chunk_size (default 4000) → per-segment provider requests. Affected code is AudioBookRequest.max_chunk_size and AudioBookGenerator._generate_chapter_audio.

Evidence (established by code inspection). The handler passes max_chunk_size; the request declares it, and the generator never reads it. Single-speaker segments use the entire chapter. The controlled provider boundary accepted the request shape and recorded its full text before metrics ran.

Smallest improvement. Split at text boundaries before synthesis, retain segment order, and avoid splitting control sequences for supported SSML.

Related work. Searched max_chunk_size, segment length and audiobook chunking in the active and archived records. The completed UI source-length work concerns editing.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A recording backend accepting at most 200 characters per request receives the complete text of a 9,800-character chapter, in order, with every request within that bound.
- [x] #2 Short segments still need one provider call and the narration and pauses match the original text.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: backlog/decisions/306-speech-lab-current-result-and-auto-play.md
Reason: implement the existing audiobook export, selected-voice, and cleanup contracts without changing provider authority or the public request schema.
1. Reproduce each failure through deterministic offline audio synthesis and normal generation.
2. Apply the requested provider input bound to every spoken slice without dropping or reordering content; preserve logical pauses.
3. Verify exported audio with independent decoders and run targeted engine and Speech Lab tests.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The effective provider text is bounded, with long single tokens and whole formatted SSML handled separately. Chunk joins carry no synthetic silence. Recorded all 9,800 characters in 49 calls of 200, retained valid SSML and checked one-call short narration. Targeted checks passed with the supported audio extra, including real ffmpeg exports. Ruff lint and format checks passed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
