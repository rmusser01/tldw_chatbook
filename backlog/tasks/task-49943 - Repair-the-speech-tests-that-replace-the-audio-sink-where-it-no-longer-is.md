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
