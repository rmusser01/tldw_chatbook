---
id: TASK-44153
title: Finish synthesized audiobook segments with the selected voice
status: Done
created_date: 2026-12-02 16:53
priority: high
references:
- tldw_chatbook/TTS/audiobook_generator.py
updated_date: 2026-12-02 19:49
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding AUD-03 on 23b402e74f47f5f5377f5829dd376da8396a945c.

Use WAV or another accepted output and let a provider finish producing its first segment. Metrics raise after the provider has delivered the audio. The user can pay for a retry without receiving the first file.

Reached through Generate audiobook → generate_audiobook → _generate_chapter_audio → metrics. Affected code is AudioBookGenerator._generate_chapter_audio at audiobook_generator.py:631 and :638.

Evidence (measured). The controlled service yielded one valid 800-frame WAV for a 20-character segment, then the unmodified generator raised AttributeError because AudioBookRequest has narrator_voice and no voice field. This happens before chapter publication. AUD-01 currently masks it in the UI.

Smallest improvement. Use the effective segment voice within the existing bounded metrics policy. Make successful synthesis independent of the mistaken field access.

Related work. No match for AudioBookRequest.voice or _generate_chapter_audio failing after provider completion. The adjacent work tracks import and chapter detection.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 After the provider produces a valid single segment, the exported book is readable and no second provider request is issued.
- [x] #2 A multi-voice fixture completes the narrator and character segments and records permitted metric labels.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: backlog/decisions/306-speech-lab-current-result-and-auto-play.md
Reason: implement the existing audiobook export, selected-voice, and cleanup contracts without changing provider authority or the public request schema.
1. Reproduce each failure through deterministic offline audio synthesis and normal generation.
2. Normalize and label voice metadata for single and dialogue paths without resynthesizing successful responses.
3. Verify exported audio with independent decoders and run targeted engine and Speech Lab tests.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Each completed provider request reports the selected speaker voice. Overlapping dialogue patterns consume one attribution once. A recording backend verified single narration and distinct narrator/character WAV sample blocks and metric labels. Targeted checks passed with the supported audio extra, including real ffmpeg exports. Ruff lint and format checks passed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
