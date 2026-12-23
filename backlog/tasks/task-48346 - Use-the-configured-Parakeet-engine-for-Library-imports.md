---
id: TASK-48346
title: Use the configured Parakeet engine for Library imports
status: Done
created_date: 2026-12-22 23:30
labels:
- stt
- library
- bug
priority: high
updated_date: 2026-12-22 23:30
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Library imports ignore the transcription engine chosen in the configuration. On a Mac set to Parakeet MLX, every audio or video import runs Faster Whisper, and the import form does not offer Parakeet MLX at all, so the long-recording fix in TASK-48341 cannot reach an import. ADR required: yes, an amendment to ADR-025, which owns batch routing.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 With Parakeet MLX or Parakeet ONNX configured as the default engine, an Auto import in a language it supports uses that engine
- [x] #2 Parakeet MLX can be chosen directly in the import form
- [x] #3 The line beside Start names the engine and model the import will use, and a queued job keeps them when the configuration changes
- [x] #4 Auto uses Faster Whisper for translation and for languages the configured Parakeet model does not support; choosing Parakeet directly for these is refused with a reason before anything is queued
- [x] #5 A missing Parakeet MLX package or model is reported before anything is queued, and nothing is downloaded
- [x] #6 The configured Parakeet MLX model is used, never a Whisper model name
- [x] #7 The saved item records Parakeet MLX and its model as the source of the transcript
- [x] #8 Imports with any other configured engine behave as before
<!-- AC:END -->

## Implementation Plan

1. Reproduce through the real import form with real models
2. Write failing tests for routing, form, readiness, submission and queue options
3. Make batch routing read the configured engine and offer Parakeet MLX
4. Repeat the same imports on the fix and compare the saved transcripts

## Implementation Notes

Library batch routing never read `transcription.default_provider`: Auto was hard-wired to Faster Whisper, and the form's engine list had no Parakeet MLX entry. `resolve_batch_stt_route` now takes the configured engine, offers `parakeet-mlx`, and keeps Faster Whisper for translation and unsupported languages. `freeze_batch_stt_options` replaces Auto with the resolved engine and model, so the form line, the readiness check and the queued job share one rule.

- The Parakeet MLX model travels under its own key. The greyed-out Whisper model field keeps its value and would otherwise be sent to Parakeet.
- The Parakeet MLX loader has no local-only mode. The parse worker repeats the model check, so a job queued outside the form, or after its model was deleted, fails with a reason instead of downloading.
- The queue also resolves Auto for submitters that do not freeze it.
- Behaviour change: an Auto import on a Mac configured for Parakeet MLX without the model now stops with an instruction, where it used to run Faster Whisper.

Verified on 2026-12-22 on `fix/import-respects-parakeet` (from dev 106ae994d5) in the real app with real models and a scratch profile. A 377-second recording of a 1,106-word script came back word for word through Parakeet MLX. A short clip, a video and a clip just over the 120-second chunk length also matched their script. A corrupt file was refused. German, translation and a missing model behaved as the criteria say.

The `parakeet-onnx` Auto route is covered by tests only; its package was not installed.

Main files: `Local_Ingestion/stt_batch_routing.py`, `Library/transcription_readiness.py`, `Library/library_ingest_state.py`, `Library/ingest_capabilities.py`, `Local_Ingestion/audio_processing.py`, `app_ingest_queue.py`, `UI/Screens/library_screen.py`. ADR-025 amended.
