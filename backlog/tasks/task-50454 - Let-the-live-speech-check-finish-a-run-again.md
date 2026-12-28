---
id: TASK-50454
title: Let the live speech check finish a run again
status: Done
assignee:
  - '@claude'
created_date: '2026-12-26 18:55'
updated_date: '2026-12-27 19:21'
labels:
  - tts
  - tests
dependencies:
  - TASK-50453
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`scripts/validate_live_tts.py` lets a real speech model play whole replies on a real audio device. TASK-50453 repaired the sink it could no longer find, but a run still cannot finish. PR 4035 also changed how the app plays speech, and the script has not followed:

- Its stand-in app has no shared audio output. The Speech Lab and the Console's speech handler ask for one before they play anything. A run stops here, at the first reply.
- It watches the shared file player. The app now starts a private player for each file, so the script would not see a file being played.
- It puts a function in place of the audio library's output class. The app now needs the class itself to open a stream, so no stream would open.

The last two were found by reading the code; no run has got that far. Until all three are repaired, nobody can complete the check that `Docs/Development/TTS/Live_Validation.md` describes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 On a machine with a speaker, a run with the default scenarios ends as `runtime_passed_content_pending`, once with WAV and once with MP3
- [x] #2 The evidence names the player process or the output device that really played each reply
- [x] #3 A test fails when the app changes how it starts a file player or opens its output device and the script has not followed
- [x] #4 `Docs/Development/TTS/Live_Validation.md` no longer says that a run cannot finish
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Review the draft fix against the app code and bring it in.
2. Move the file-player and output-device observers to module level, so tests can reach them, and record the name of the device each stream opened.
3. Add tests that drive the app's own play routes with a silent player and a silent device. Break the app on purpose to see that they notice.
4. Run the script silently with WAV and with MP3 (pydub from a scratch folder).
5. Ask the owner, then run it with sound.
6. Update the docs page.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
A run of `scripts/validate_live_tts.py` gets to the end again. The script now follows the three changes from PR 4035 that it had missed:

- **Shared audio output:** its stand-in app has the app's own `audio_output` property.
- **Private file players:** it watches `FileOutputRun.start` (`observe_file_players`) instead of the one global player, and waits until the app has let go of the file.
- **Output device:** it puts a subclass in place of `sounddevice.OutputStream` (`observe_output_streams`), because the app needs a class there.

The evidence names what played each reply: the file player and its process ID, or the output device that the stream opened. If Play fails in the Speech Lab, the run now stops at once with the app's message. Before, it waited for the whole phase timeout.

**Runs on 2026-12-27**, default scenarios, Kokoro ONNX. All four ended as `runtime_passed_content_pending`. Each played nine replies and cancelled a tenth on purpose.

| Run | Speech Lab reply | Console replies |
|---|---|---|
| Real speakers, WAV | `afplay` | "MacBook Pro Speakers" |
| Real speakers, MP3 | `afplay` | `afplay` |
| Silent stand-ins, WAV | stand-in player | stand-in device |
| Silent stand-ins, MP3 | stand-in player | stand-in player |

- The Mac was not muted while it played on the real speakers.
- With a player that cannot start, the run ended as `failed` with "The real file player did not start".
- `scripts/verify_live_tts_content.py` accepts the evidence of both real runs. The transcription itself, the separate content check, was not run.
- MP3 needs `pydub`. It came from a scratch folder; the project's `.venv` still lacks it.

**Tests:** three new cases play one clip through the app's two file routes (Speech Lab and Console) and one stream through the app's own sink, with a silent player and a silent device. Ten deliberate breaks each turned exactly the expected tests red:

- In the app: a new name for `FileOutputRun.start`, for its player field, for the player's process field, for the method that streams a reply, and for `app.audio_output`; another player class in the Speech Lab; a raw output stream; a stream that does not come from `sounddevice`; and a stream that gets its callback in another way.
- In the script: the old function in place of the class.

Changed: `scripts/validate_live_tts.py`, `Tests/TTS/test_live_validation_harness.py`, `Docs/Development/TTS/Live_Validation.md`, `backlog/docs/lessons-testing-evidence.md`.
<!-- SECTION:NOTES:END -->
