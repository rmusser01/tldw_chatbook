---
id: TASK-51877
title: Report a failure when Kokoro cannot make a clip
status: Done
assignee:
  - '@claude'
created_date: '2026-12-27 16:04'
updated_date: '2026-12-27 19:46'
labels:
  - tts
  - speech
  - bug
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
When Kokoro cannot turn its speech into the chosen file format, it hands over an empty file as if the clip were done. Speech Lab says "TTS generation complete!" and offers that file for playing and saving. The Console starts the player on it and then says "TTS playback failed; retry", but a retry can never help.

This happens to anyone who picks MP3, Opus or AAC without `pydub`, or with `pydub` but without FFmpeg. MP3 is the app's fallback format, and installing only `kokoro-onnx` does not bring `pydub`. It was found on 2026-12-26 in a live run with the real model (PR 4520): the log said that the conversion failed, and the MP3 had 0 bytes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A failed conversion, and a reply without any audio, end as a failure in Speech Lab and in the Console, with the ONNX and with the PyTorch engine
- [x] #2 After a failed conversion the message says what to install or which format to choose. No message shows private text or paths
- [x] #3 No empty file is kept, or offered for playing or saving
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce it with fake samples and a converter that fails, through the real speech service into the Console and into Speech Lab, and keep that as the tests.
2. Make the Kokoro backend raise an error instead of returning empty audio. Both screens already show such an error and delete the file.
3. Check the other callers of the backend, update the guides, get a review.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Cause.** The Kokoro backend returned empty audio in four places: for each engine, once after a failed conversion and once after a reply without samples. Nothing further down treats empty audio as an error, so both screens went on with an empty file.

**Fix** (`TTS/backends/kokoro.py`)

- `_encode_audio`, shared by both engines, turns a failed conversion into the error that Chatterbox already uses for this (`audio_response_invalid` with `use_wav`). Speech Lab shows "Kokoro could not encode the audio as MP3. Install pydub and FFmpeg (plus audioop-lts on Python 3.13+), then restart, or choose WAV." The Console shows its existing text, "Audio encoding failed; choose WAV and generate again".
- If WAV itself fails, the user gets Kokoro's general "generation failed" with the advice to retry, because "choose WAV" would not help.
- The converter's own text can hold a path, so neither the user nor this module's log gets it.
- `generate_speech_stream` drops empty pieces and raises an error when a reply ends without any audio, in every format.
- `sample_rate` is set before the ONNX PCM loop. An empty PCM reply used to end there in an `UnboundLocalError`.

**Console wording** (`Event_Handlers/TTS_Events/tts_events.py`). After a reply without audio the Console said "retry", although the same text fails again. For every error with the action `edit_request` it now says "TTS generation failed; change the text or the speech settings". Only one other error has that action: audio.cpp's "speech request is invalid". The file is at its size limit, so the branch above lost a condition that was always true.

After an error both screens already deleted the file and offered nothing, so nothing else changed there. The other callers (voice mixer preview, briefings, audiobooks, local audio services, hands-free voice) already handle an error from a backend.

**Tests** (`Tests/TTS/test_kokoro_encoded_audio_limits.py`, `test_kokoro_encoded_audio.py`). 22 new cases cover both engines: a failed conversion, a failed WAV, a reply without audio as MP3 and as PCM, and the way through the real speech service into Speech Lab and the Console. One older test had pinned the empty result and now expects the error. All 23 fail on the unfixed code. On the fix, all 37 tests of the two files pass with `pydub` and FFmpeg present. Without them, the tests that encode real files are skipped.

**Live check** on 2026-12-27 (base `e78891a8fa`, macOS, real ONNX model, no `pydub`, sound blocked). MP3 in Speech Lab and in the Console gives the messages above, leaves no file and offers nothing. WAV in Speech Lab still works. On the unfixed code the Console said "TTS playback failed; retry".

**Also changed:** four guides, and the diagnostic inventory (one log call fewer).

**Not checked:** the PyTorch engine with its real model (the `kokoro` package is not installed here, so its tests use a fake pipeline), and audible playback.

**Seen, not changed**

- OmniVoice without a converter: the Console only says "retry", and the backend's install advice leaves out `audioop-lts`.
- `audio_service.py` logs the converter's own message, which can hold a temporary path.
- Speech Lab's generation log shows raw `[bold red]` tags.
- Text with nothing to pronounce ("- - -") still fails with the advice to retry.
<!-- SECTION:NOTES:END -->
