---
id: TASK-50453
title: Repair the live speech check that looks for the old audio sink
status: Done
assignee:
  - '@claude'
created_date: '2026-12-26 18:05'
updated_date: '2026-12-26 22:05'
labels:
  - tts
  - tests
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
PR 4035 (2026-12-10) moved the audio sink out of `tts_events` and gave the app one shared audio output. Tests and scripts that still used the names it removed have been broken since. TASK-49943, PR 4467 and PR 4495 repair the tests. One place was left: `scripts/validate_live_tts.py`, the opt-in check with a real speech model, stops with an `AttributeError` before its first phase.

Nobody noticed, because the script's own tests never reach that part, and CI does not run them for a change to the app alone.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 `scripts/validate_live_tts.py` gets past replacing the sink and uses no name that PR 4035 removed
- [x] #2 A test fails when the app moves the sink, or renames what the script reads from the speech handler
- [x] #3 Every test in the script's two test files passes
- [x] #4 No test opens an audio device or starts a system audio player
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce the failure on unchanged `dev` with a silent device.
2. Point the script's sink observer at `audio_output_runs`, and count the handler's outputs where it keeps them now.
3. Add the smallest tests that notice when either moves again.
4. Break the app on purpose in throwaway copies to see that the tests notice, and run the script with a silent device.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The script now replaces the sink in `audio_output_runs`, where the app builds it (`observe_sinks`), and counts the handler's `_speech_outputs` instead of two fields that no longer exist (`handler_resources`). Both are module-level functions, so tests can reach them without a live run. The script no longer cleans up `app.audio_player`, which nothing sets since PR 4035.

- **Two new tests** check both functions against the real app classes. They fail when the sink moves, when the app builds it elsewhere while the old name stays, and when the output list is renamed. Each case was tried.
- **One older test** in the same files failed on `dev`: it still expected a file name with `;` to be refused, which TASK-38227 allowed. It now uses a double-parent path, which is still refused.
- **Checked with a silent device and the real Kokoro ONNX model:** on `dev` the script stopped with an `AttributeError` for `StreamingPcmSink`. Now it generates the first reply and stops when it wants to play it, because its stand-in app has no shared audio output. TASK-50454 covers that and two more changes it has not followed.
- **Not checked:** a run with sound.

The Console's Stop test broke the same way. PR 4495 repairs it, so it is not part of this task.

Changed: `scripts/validate_live_tts.py`, `Tests/TTS/test_live_validation_harness.py`, `Tests/TTS/test_live_tts_input_validation.py`, `Docs/Development/TTS/Live_Validation.md`.
<!-- SECTION:NOTES:END -->
