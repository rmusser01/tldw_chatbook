---
id: TASK-48341
title: Join long Parakeet MLX audio at pauses and keep sentence times
status: Done
created_date: 2026-12-22 18:49
labels:
- stt
- audio
- bug
priority: high
updated_date: 2026-12-22 20:00
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Recordings longer than the Parakeet MLX chunk duration (120 s by default) are cut into chunks that overlap by 0.5 s. The chunk texts are joined without removing what was heard twice, a word on a cut can be split, and each chunk becomes one segment, so sentence times are lost and neighbouring segments overlap. With a recogniser that makes no mistakes, ten minutes of speech at 3 words per second (1800 words) comes back as 1811 words in 6 segments. Parakeet MLX is the preferred provider on Apple Silicon, so saved transcripts, search and speaker labels (which are assigned per segment) are affected without any error. ADR required: no. Reason: corrects chunk boundaries inside one provider method; no contract, storage or dependency change.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 When the recogniser makes no mistakes, a long recording with pauses returns every spoken word exactly once with the default settings
- [x] #2 Segments follow the recogniser's own sentences, with times measured from the start of the whole recording
- [x] #3 A chunk whose result has no sentences gives one segment spanning that chunk, and a chunk with no text gives none
- [x] #4 Segment times never overlap and never run past the end of the recording
- [x] #5 Chunks cover the whole recording with no gap or repeat and never exceed the configured chunk duration, including audio without any pause
- [x] #6 Progress is still reported after every chunk
- [x] #7 A chunk that cannot be written fails the transcription instead of repeating the whole recording in its place
- [x] #8 The meaning and default of transcription.parakeet_overlap_duration are documented
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Decide between parakeet_mlx's own chunk merge and pause cuts
2. Write failing tests with an error-free fake recogniser
3. End each chunk at the quietest 300 ms of its search window and start the next one there
4. Offset each chunk's sentences and keep them ordered; fall back to one segment per chunk
5. Document parakeet_overlap_duration as the search window
6. Run the Parakeet MLX suites, size ratchets and preflight
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Long Parakeet MLX recordings are now cut at pauses instead of overlapping, and keep the model's own sentence times.

Approach: `_pause_chunk_spans` ends each chunk at the centre of the quietest 300 ms in its search window and starts the next one there, so nothing is transcribed twice. This is the design of tldw_server PR 5967. Each chunk's sentences get the chunk's start time added and are kept in order inside the chunk; a result without sentences gives one segment for its chunk, and a silent chunk gives none.

parakeet_mlx's own `chunk_duration`/`overlap_duration` merge was read (upstream main, 0.8.x) and not used. It matches tokens up to half the overlap apart (7.5 s at its default), so a phrase repeated inside the overlap can be lined up at the wrong place and lose words. With our 0.5 s overlap it often has fewer than two tokens to match and falls back to a midpoint cut. This is from reading the code; it was not run.

`transcription.parakeet_overlap_duration` keeps its name and is now the search window. Its default goes from 0.5 to 15 s, as on the server, because 0.5 s seldom holds a pause. A value set in config is still honoured, so an old explicit 0.5 stays narrow; Docs/Features/TRANSCRIPTION.md says to remove or raise it. The result dict's `overlap` key keeps its name and reports the same setting.

Also changed: when a temporary chunk could not be written, the old code transcribed the whole file in its place, once per chunk. That now fails the transcription with the write error. The chunk-setting parsing that was written out twice is one helper, which keeps the file under its size ratchet (4809 -> 4789 lines).

Verification (macOS, base origin/dev 6527c65bef): the 13 cases in Tests/Local_Ingestion/test_parakeet_mlx_chunk_joins.py pass; before the fix 10 of the first 12 failed (1800 words spoken, 1811 returned, one segment per chunk). Forcing a hard cut, or the old 0.5 s window, turns 3 of them red. The managed, lazy-load and buffer Parakeet MLX files pass (56). `parakeet_mlx` and `mlx` are not installed here, so the three Tests/Transcription/test_mlx_parakeet_*.py files ran with a stub `mlx`: 41 pass, and test_model_reload_on_config_change and test_precision_options fail with and without this change. `test_extreme_audio_lengths` described an hour of audio with 100 samples; its data now matches its length.

Limits: not run against the real model or a real recording. Audio with no pause inside the search window can still be split mid-word, but is not repeated.
Preflight: every check passes, with the diagnostic inventory regenerated after reading its drift (two log statements removed, one added; they carry a chunk count and a number of seconds). Tests/STT/test_boundaries.py::test_contracts_import_without_runtime_or_legacy_dependencies fails locally; the module it imports loads nothing from Local_Ingestion.
Local code review of the PR: a failed delete of the temporary chunk folder no longer discards a finished transcript, and an infinite parakeet_chunk_duration transcribes the file whole instead of failing. Both have a test that failed first (15 cases in the new file now pass).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Long Parakeet MLX transcripts no longer repeat or cut words at chunk joins when the recording has pauses, and their segments are the model's own sentences with times from the start of the recording.
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
