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
- [x] #1 With the Parakeet ONNX runtime installed, a Parakeet v2 source available for the configured precision (an active managed install, a saved Lab > Models source, or the legacy model folder), and transcription.default_provider unset or still faster-whisper, Console dictation resolves parakeet-onnx and downloads no Whisper model
- [x] #2 Any other installed transcription.default_provider still wins over an installed Parakeet
- [x] #3 dictation.provider naming an installed local provider overrides both; auto, blank, a cloud provider, or a provider that is not installed is ignored
- [x] #4 An explicit dictation.model that is not a Parakeet model keeps faster-whisper, so a Whisper model name is never handed to Parakeet
- [x] #5 Choosing Parakeet this way is not reported as a provider substitution: no fallback status in speech_stack_available and no provider-overridden notice
- [x] #6 Without the runtime or without a Parakeet source, resolution is unchanged (faster-whisper base), and deciding costs no import of the Parakeet stack when the runtime is absent
- [x] #7 The warm-up failure and stall copy no longer point at a Settings panel that has no transcription controls
- [x] #8 The Console voice User Guide page and Docs/Features/TRANSCRIPTION.md describe how dictation picks its engine and how to override it
- [x] #9 Choosing the provider never blocks the UI loop: the startup speech-stack diagnostic runs on a thread worker, allowlisted in the boot worker census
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

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Console dictation now uses an installed Parakeet instead of downloading Whisper `base` while the config still holds the shipped `faster-whisper` default.

- `STT/parakeet_sources.py`: new `parakeet_source_available(key)`. It walks `ParakeetSourceService.resolve()`'s source order (saved preference, active managed install, legacy v2 INT8 folder) and checks presence only. It writes nothing, hashes nothing, does not migrate the legacy key and does not check VAD; `resolve()` still does all of that when the model loads.
- `Chat/console_voice_input.py::resolve()` precedence: `dictation.provider` (installed local engine only; `auto`, blank, cloud, uninstalled or non-string are ignored; legacy ids normalized on read) -> `parakeet-onnx` when the configured provider is unset or `faster-whisper`, `parakeet-onnx` is installed and `_parakeet_source_ready()` finds a root for `dictation.model` (v2 when unset) at `transcription.default_precision` -> configured provider -> first installed. Only the last step sets `was_overridden`, so the startup diagnostic stays `status=ok` and no provider-overridden notice fires. A Whisper name in `dictation.model` has no Parakeet root, so it keeps faster-whisper. The Parakeet stack is imported lazily and only once `parakeet-onnx` is installed.
- `WARMUP_REMEDY` / `WARMUP_STALLED_REMEDY` now name `dictation.provider` in config.toml. Settings > Speech & TTS has no transcription controls.
- The speech-stack startup diagnostic moved from a UI-loop timer callback to a thread worker (`speech-stack-diagnostics`), and its body moved from `app.py` to `app_speech.py` behind two stubs. The worker starter had pushed `app.py` 18 lines past its size ratchet; the budget drops to the measurement, 5,776 -> 5,704 (after the 2026-12-28 rebase onto dev `51c7766b23`). With the Parakeet runtime installed, the probe's import is 170-200 ms plus a 12-90 ms store read (measured on this Windows machine). The worker is allowlisted in `Tests/Performance/test_boot_worker_census.py`. Dictation presses already resolve on a worker; the hands-free factory is loaded off the loop.
- Diagnostic inventory: four new log statements, reviewed. The non-string `dictation.provider` warning logs only the value's type; the other three log a provider id, a constant message, or an exception, matching existing statements in the same file. Pin regenerated.
- Docs: `Docs/User_Guide/console/voice-and-hands-free.md` (new "Which speech-to-text engine dictation uses" section, install row, troubleshooting pointer) and `Docs/Features/TRANSCRIPTION.md`.
- Tests: `Tests/STT/test_parakeet_source_available.py` and `Tests/Chat/test_console_voice_parakeet_preference.py` (new). Two copy assertions were updated in `Tests/Chat/test_console_voice_input.py` and `Tests/UI/test_console_dictation_firstrun.py`.

Verification (branch `claude/console-dictation-prefers-parakeet` on dev `c760598803`, Windows, 2026-12-04):
- New tests: 44 pass. Behavioural negative control: `test_end_to_end_a_saved_lab_models_folder_switches_dictation_to_parakeet` goes through the real probe with only config stubbed. It fails on unchanged `resolve()` (`'faster-whisper' == 'parakeet-onnx'`) and passes with the change.
- 28 affected test files, `-n 4`: 240 reds with the change. The same ids on the base commit leave only 6 that are red with the change but not on base, and all 6 are the copy assertions above, which now pass. The other 234 are red on unchanged dev here: 187 are the `RecoveryRequired: raw_source_selection_changed` profile trap; the rest are Settings-panel `NoMatches`, `save_setting_to_cli_config` and voice-preflight failures.
- 88 targeted tests pass on the committed branch: the six copy tests, `Tests/App/test_app_lifecycle_events.py`, the boot worker census, the stagger policy, and the dictation-model suite.
- `Tests/Architecture -n 4` on the final branch: 68 failed, 1,530 passed. The same 68 ids fail on the base commit; none is new.
- `scripts/preflight.sh`: only "Canvas Mermaid generated assets" fails. It needs Python 3.12.11; this machine has 3.12.10.
- Not verified live: no app run against a real Parakeet install. The reporting user's download error is not reproduced; its raw cause was not in the log they shared.
<!-- SECTION:NOTES:END -->
