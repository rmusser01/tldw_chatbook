---
id: TASK-44155
title: Discard unfinished audiobook files when synthesis fails or is cancelled
status: Done
created_date: 2026-12-02 16:54
priority: medium
references:
- tldw_chatbook/TTS/audiobook_generator.py
updated_date: 2026-12-02 20:12
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding AUD-05 on 23b402e74f47f5f5377f5829dd376da8396a945c.

Interrupt synthesis after opening a chapter or fail validation before the chapter is returned. Temporary chapter files survive a failed attempt and accumulate on retry. Later failures can leave already synthesized speech on disk.

Reached through STTS event → generator → NamedTemporaryFile(delete=False). Affected code is AudioBookGenerator.generate_audiobook, _generate_chapter_audio and _combine_chapters.

Evidence (measured). In one isolated directory, the M4B validation failure left chapter_1_*.m4b (0 bytes). An independent WAV failure then left another chapter_1_*.wav (0 bytes). The successful-path cleanup does not own files until each chapter returns.

Smallest improvement. Track per-run temporary artifacts at creation. Clean them on exceptional exit and cancellation while preserving the published result on success.

Related work. TASK-39111 covers backup producer inventory and maintenance fencing. Its acceptance criteria do not cover cleanup of failed audiobook runs.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Injected failures before the first byte, after one chapter, during assembly and on cancellation leave zero run-owned intermediate files.
- [x] #2 An independently completed output in the same directory survives failure and a retry can complete.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: backlog/decisions/306-speech-lab-current-result-and-auto-play.md
Reason: implement the existing audiobook export, selected-voice, and cleanup contracts without changing provider authority or the public request schema.
1. Reproduce each failure through deterministic offline audio synthesis and normal generation.
2. Use run-owned temporary storage and remove all incomplete outputs on errors or cancellation, preserving independent successful outputs.
3. Verify exported audio with independent decoders and run targeted engine and Speech Lab tests.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Each operation uses private staging and atomically publishes to a unique reserved path. Cancellation drains the worker/encoder before cleanup. Injected provider and encoder failures and cancellation left only an independently completed output; same-title retry succeeded. Targeted checks passed with the supported audio extra, including real ffmpeg exports. Ruff lint and format checks passed.
Reviewed the export engine's persistent diagnostic statements and rebuilt the inventory. The engine discarded eight prior statements and records only the exception class on synthesis failure. Its transient progress still exposes the provider's original error. A captured Loguru sink verifies this on first and later provider failures.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
