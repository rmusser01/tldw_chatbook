---
id: TASK-45163
title: >-
  Console dictation uses an installed Parakeet instead of the shipped
  faster-whisper default
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-04T19:42:00Z'
labels:
  - console
  - dictation
  - stt
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A user (2026-12-04) could not dictate in the Console: it reported a model download error and fetched a Whisper model although they had Parakeet. On Windows and Linux a fresh config writes transcription.default_provider = faster-whisper, and installing Parakeet from Lab > Models or the Library import rail never changes that key, so Console dictation keeps resolving faster-whisper and downloads Whisper base on the first press. Docs/Features/TRANSCRIPTION.md already promises the Console microphone uses an installed Parakeet v2 bundle and never downloads a model. Two related gaps: the Console warm-up failure copy sends users to Settings > Speech & TTS, which has no transcription controls; and dictation.provider, which the STTS Dictation view saves, is ignored by the Console, so there is no way to keep faster-whisper once Parakeet is installed. Owner decisions (2026-12-04): prefer an installed Parakeet only while the configured provider is the shipped default; honour dictation.provider as the explicit override; reword the dead settings pointer.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 With the Parakeet ONNX runtime installed, a Parakeet v2 source available for the configured precision (an active managed install, a saved Lab > Models source, or the legacy model folder), and transcription.default_provider unset or still faster-whisper, Console dictation resolves parakeet-onnx and downloads no Whisper model
- [ ] #2 Any other installed transcription.default_provider still wins over an installed Parakeet
- [ ] #3 dictation.provider naming an installed local provider overrides both; auto, blank, a cloud provider, or a provider that is not installed is ignored
- [ ] #4 An explicit dictation.model that is not a Parakeet model keeps faster-whisper, so a Whisper model name is never handed to Parakeet
- [ ] #5 Choosing Parakeet this way is not reported as a provider substitution: no fallback status in speech_stack_available and no provider-overridden notice
- [ ] #6 Without the runtime or without a Parakeet source, resolution is unchanged (faster-whisper base), and deciding costs no import of the Parakeet stack when the runtime is absent
- [ ] #7 The warm-up failure and stall copy no longer point at a Settings panel that has no transcription controls
- [ ] #8 The Console voice User Guide page and Docs/Features/TRANSCRIPTION.md describe how dictation picks its engine and how to override it
- [ ] #9 Choosing the provider never blocks the UI loop: the startup speech-stack diagnostic runs on a thread worker, allowlisted in the boot worker census
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Add `parakeet_source_available(key)` to `STT/parakeet_sources.py`: a write-free, hash-free walk of `ParakeetSourceService.resolve()`'s source order (saved preference, active managed install, legacy v2 INT8 folder) that checks presence only.
2. In `Chat/console_voice_input.py::resolve()`: read `dictation.provider` first (installed local provider only; `auto`, blank, cloud or uninstalled ignored); else prefer `parakeet-onnx` when the configured provider is unset or `faster-whisper`, `parakeet-onnx` is installed, and a source exists for the configured precision and the `dictation.model` (or v2 when unset); else keep today's configured/fallback order. Only the last fallback sets `was_overridden`. The Parakeet stack is imported lazily and only once `parakeet-onnx` is installed.
3. Reword `WARMUP_REMEDY` / `WARMUP_STALLED_REMEDY` to name `dictation.provider` in config.toml instead of Settings > Speech & TTS.
4. Tests: unit tests for the source probe (each source, missing folder, legacy only for v2 INT8, no writes) and for `resolve()` (each AC row, no substitution flag, no Parakeet import without the runtime).
5. Move the startup speech-stack diagnostic from a UI-loop timer callback to a thread worker (the Parakeet probe costs 0.2-0.3 s when the runtime is installed) and add its boot-census row.
6. Docs: `Docs/User_Guide/console/voice-and-hands-free.md` and `Docs/Features/TRANSCRIPTION.md`.
7. Run the voice test files, ruff, and `scripts/preflight.sh`.
<!-- SECTION:PLAN:END -->
