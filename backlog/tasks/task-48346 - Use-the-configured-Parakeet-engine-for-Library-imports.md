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
- [x] #5 When the Parakeet MLX package or model is missing, choosing it directly is refused before anything is queued, Auto uses Faster Whisper and says so, and nothing is downloaded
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
- Imports load Parakeet MLX from the files the readiness check found (local folder, managed install or Hugging Face cache), so a cached model is never refreshed online. The parse worker repeats the check, so a job whose model was deleted fails with a reason.
- The queue also resolves Auto for submitters that do not freeze it.
- New configurations name `parakeet-mlx` whenever its package is present, so Auto falls back to Faster Whisper when the package or model is missing. The pre-check worker decides this, off the UI thread, each time a source is checked. Auto also uses Faster Whisper when the VAD filter is ticked, because Parakeet MLX has none.
- A model's languages come from its own `config.json` when it is a local folder, else from its name.
- A model loaded from a local folder is recorded as "custom model"; provenance refuses paths.
- A failed Parakeet MLX import offers Retry and Retry with faster-whisper.
- `transcription.default_model` is shared by all engines, and the first-run wizard writes the chosen engine's own model there. When it names another engine's model, Auto's Faster Whisper fallback and the retry use `base` instead of asking Faster Whisper for a Parakeet model. The retry uses the configured model, not the greyed-out field.

Verified on 2026-12-22 on `fix/import-respects-parakeet` (from dev 106ae994d5) in the real app with real models and a scratch profile. A 377-second recording of a 1,106-word script came back word for word through Parakeet MLX. A short clip, a video and a clip just over the 120-second chunk length also matched their script. A corrupt file was refused. German, translation and a missing model behaved as the criteria say.

After the review fixes, checked again in the real app: Auto without the model (saved by Faster Whisper `base`), a model in a local folder (saved as "custom model"), the VAD filter changing the engine line, and a broken model followed by the Faster Whisper retry.

The `parakeet-onnx` Auto route is covered by tests only; its package was not installed.

Main files: `Local_Ingestion/stt_batch_routing.py`, `Library/transcription_readiness.py`, `Library/library_ingest_state.py`, `Library/ingest_capabilities.py`, `Local_Ingestion/audio_processing.py`, `app_ingest_queue.py`, `UI/Screens/library_screen.py`. ADR-025 amended.

After a second local review, checked again on 2026-12-23 with a wizard-written profile (`default_model` naming Parakeet, model not downloaded): the form showed "Faster Whisper · base (Auto; Parakeet MLX is not set up)", Start was accepted and transcription began; the run was stopped before it finished. The first readiness check for a job the form did not freeze still runs on the UI thread.
