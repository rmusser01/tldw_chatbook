---
id: TASK-49943
title: Repair the speech tests that replace the audio sink where it no longer is
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-26 15:14'
labels:
  - tests
  - tts
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Two test files have failed on `dev` since PR 4035 (2026-12-10) moved the audio sink to `tldw_chatbook/TTS/audio_output_runs.py`: `Tests/TTS/test_console_audio_cpp_native.py` (2 tests) and `Tests/integration/test_pocket_tts_character_roleplay.py` (all 4). They still replace the sink in `tts_events`. No CI job names either file, so nobody noticed, and a PR that touches one gets a red required check for a reason it did not cause.

With the replacement pointed at the right module, two of the tests still fail. They guard streaming a spoken reply, and the whole way from first-run setup to a character that speaks and can be stopped. So it must first be settled whether those tests are out of date or the app broke.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 For each of the two tests that still fail with the right replacement, it is shown whether the test or the app is wrong
- [ ] #2 Every test in `Tests/TTS/test_console_audio_cpp_native.py` passes
- [ ] #3 Every test in `Tests/integration/test_pocket_tts_character_roleplay.py` passes within CI's limit of 180 s per test
- [ ] #4 No check is dropped or loosened, and the repaired tests fail when the app behaviour they guard is broken on purpose
- [ ] #5 Neither file opens an audio device or starts a system audio player
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce both files on plain `dev`, then with only the replacement target corrected, and read the errors the app swallows.
2. Compare each failure with how the app wires the handler and the wizard, and find the commit that changed it.
3. Bring the stale setup and steps up to date, reusing the fakes other tests already use.
4. Break the app on purpose in a throwaway copy to see that the tests notice.
5. Run both files completely, locally and in CI on Linux.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Both tests were out of date; the app is right. Only the two test files changed.

- **`test_a_sink_eligible_wav_response_streams_live_and_deletes_its_artifact`**
  - A spoken reply now reserves its turn in the app's shared audio output (`9ec50c6143`, merged with PR 4035). The app is the only place that builds the handler, and it always gives it that output (`app_speech.py`).
  - The file's `_Handler` had no app, so the reservation raised `AttributeError: 'TTSEventHandler' object has no attribute 'app'`, which users see as "Unexpected TTS generation failure; retry". It now carries an `AudioOutputOwnership`, as in the other speech tests.
- **`test_clean_profile_character_roleplay_uses_pocket_tts`** was out of date before PR 4035; the patch error only hid it. What changed in the app, and what the journey does now:
  - `7209a6e6c9` (2026-08-25): quick setup always shows Protect between Voice and the summary. The journey passes it.
  - `55f6848384` (2026-10-04): the Voice step opens on "No voice for now", and its status no longer says "Verified". The journey picks PocketTTS and waits for "Played the sample". That is stricter: the old word also appeared in "Verified, playback failed".
  - `8c434090e8` (2026-10-29): an import counts as overtaken when Roleplay opens its first character meanwhile, and then never reaches the list. The journey waits for that first selection before it imports.
  - September 2026: a send also reads llama.cpp's own settings in the background (`GET /props`). The journey allows exactly those two addresses; any other request still fails it.
  - PR 4035: a stop counts only when the sink confirms it (`retire()`). The journey's fake sink now stops and confirms, as the real one does.
- **No real sound:** the wizard hands its sample to a system player, on a Mac the real `afplay`. The journey uses the shared fake player (`capture_file_playback`) and checks that exactly one sample reached it.

Found along the way, not part of this task: `Tests/Chat/test_console_generation_actions.py` and `scripts/validate_live_tts.py` still look for the sink in its old place, and an overtaken import is announced but its row is missing from the list.
<!-- SECTION:NOTES:END -->
