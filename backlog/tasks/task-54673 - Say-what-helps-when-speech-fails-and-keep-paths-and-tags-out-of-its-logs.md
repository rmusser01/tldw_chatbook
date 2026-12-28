---
id: TASK-54673
title: Say what helps when speech fails and keep paths and tags out of its logs
status: Done
assignee:
  - '@claude'
created_date: '2026-12-28 16:45'
updated_date: '2026-12-28 18:30'
labels:
  - tts
  - speech
  - bug
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Three small faults in how the app reports failed speech. They were seen during TASK-51877 (PR 4546) and left out there because they are not about Kokoro.

- OmniVoice without an audio converter: the Console says "TTS generation failed; retry", although a retry cannot help. The backend's own advice, and the advice for audiobook volume, name `pydub` but not `audioop-lts`, which `pydub` needs on Python 3.13 and later.
- The app log gets the audio converter's own message. That message can hold a temporary path or a user's path.
- Speech Lab's generation log shows tags such as `[bold red]` as text, and puts a backslash in front of some brackets in a message.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 When OmniVoice has no converter for a format, or does not support it, the Console and Speech Lab say what to install or which format to choose, and do not say "retry"
- [x] #2 Every advice to install `pydub` for a clip or for audiobook volume also names `audioop-lts` for Python 3.13 and later
- [x] #3 When a clip cannot be converted to its format, the log holds the type of the error and never the converter's own text, also where a backend logs the error again
- [x] #4 Speech Lab's generation log shows no markup tags, and shows brackets in a message as they are
- [x] #5 The tests CI runs for this change pass, including those that already failed on `dev` and run because of the files this change edits
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Write tests that fail on the unfixed code: OmniVoice's real errors into both texts, a failing converter behind OmniVoice, and a mounted Speech Lab pane with a good and a failed clip.
2. Add the two missing texts to the Console. The file is at its size limit, so drop conditions that are always true.
3. Raise and log the converter's error by type in the audio service, where every backend gets it.
4. Write plain text to the generation log in every place, and leave the audiobook log alone if its markup is on.
5. Repair the old failures that CI would run for this change, in a commit of their own.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
A failed clip now says what to do about it. The audio converter's own text stays out of the log, and Speech Lab's generation log is plain text.

- **Advice:** `TTSEventHandler._tts_error_copy` has fixed texts for OmniVoice's two actions. The limit of `tts_events.py` stays as it is: three Kokoro branches also checked an error code that is always the same for their action, so those checks went. OmniVoice, the audio service and the audiobook volume step now name `audioop-lts`; the first two also name FFmpeg, and `soundfile` for FLAC.
- **Paths:** both converters in `audio_service.py` log the type of the error and raise a new error with only that type. It is raised `from None`, because OmniVoice and Higgs log it again with its traceback. For a missing file the log line adds that FFmpeg may be missing, because the converter's text no longer says it.
- **Tags:** the task named five places. Three progress lines in the same log had the same fault and are fixed too. The narrow `rich` escape in `stts_events.py` is gone, because it put backslashes into the shown text. The audiobook log has markup on, so its tags are right and stay.
- **Old failures:** CI runs a changed test file whole, and the files that import from it. These failed on `dev` too:
  - The census of the narrow `rich` escape named four modules. The Home Kanban tooltip and the quiz messages have markup on, so they now use `escape_markup`. The sync dialog in `reading_sync.py` has markup off and showed a backslash in an address such as `http://[fd00::1]:8000`, so it escapes nothing now. `provider_error_reason.py` is listed: its text goes into the gateway's error, which is shown with markup off.
  - Two tests in `test_tts_app_ownership.py` were outdated: the test app factory sets the profile path itself, and the profile service has five more attributes.
  - Four tests in `test_legacy_tts_voice_policy.py` lacked the `bootstrap_profile` marker (TASK-45911).
  - One case in `test_profile_materializer_maintenance.py` expected an error when a folder is missing on the first look. Since 827b622638 the app opens it again on purpose.
- **Tests:** `Tests/TTS/test_speech_failure_reports.py` is new. `Tests/UI/test_kokoro_playground_generation.py` compares the whole mounted log; it needed the `bootstrap_profile` marker, without which its 9 older tests also fail on `dev`.
- **Seen in the app** (scratch profile, no sound, a stub in place of the OmniVoice model, no `pydub`): Speech Lab shows the MP3 advice without tags, and a WAV clip is made. The Console shows its advice when a reply is read aloud as MP3.

Seen and not changed:

- With `pydub` but without FFmpeg, an OmniVoice clip still ends in "retry". Chatterbox and Kokoro say "use WAV" there.
- `audiobook_generator.py`, the M4B step in `audio_service.py` and the older FFmpeg step in `stts_events.py` still log the converter's text.
- Text from a book or an error goes unescaped into the audiobook log, which has markup on.
<!-- SECTION:NOTES:END -->
