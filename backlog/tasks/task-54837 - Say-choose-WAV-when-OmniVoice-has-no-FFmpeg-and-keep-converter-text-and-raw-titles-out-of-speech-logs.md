---
id: TASK-54837
title: >-
  Say choose WAV when OmniVoice has no FFmpeg and keep converter text and raw
  titles out of speech logs
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-28 20:00'
updated_date: '2026-12-28 20:00'
labels:
  - tts
  - speech
  - bug
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Three faults in how the app reports failed speech. They were seen during TASK-54673 (PR 4560) and left out there.

- OmniVoice with `pydub` but without FFmpeg: MP3, Opus, AAC and FLAC fail, and the Console says "retry", which cannot help. Chatterbox says to choose WAV.
- Three older steps write the audio converter's own text to the app log: volume levelling and chapter markers for audiobooks, and the FFmpeg step for speech without Speech Lab preferences (a voice cloning test, a chapter preview). That text can hold a temporary path or a user's path.
- The audiobook log reads titles and errors as markup. A title such as `[/b]` loses the line and the lines after it, and `[draft]` disappears. The two toasts when a book ends get the same texts, and Textual raises on `[/b]` there.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 When OmniVoice cannot encode MP3, Opus, AAC or FLAC because FFmpeg is missing, the Console and Speech Lab say to choose WAV and do not say "retry"
- [ ] #2 When one of the three older converter steps fails, the log holds the type of the error, the exit code or "timed out", and never the converter's own text
- [ ] #3 The audiobook log and the two toasts when a book ends show a title, a file name or an error with its brackets as written
- [ ] #4 Each fault has a test that fails without its fix
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Write tests that fail on the unfixed code: OmniVoice with a converter that finds no FFmpeg, each older step with a failing converter, and the real audiobook widget with bracketed titles and errors.
2. Give OmniVoice's failed conversion the code and action that Chatterbox uses.
3. Log the error's type or the exit code in the three older steps.
4. Escape titles, errors and file names in the audiobook log, and turn markup off in the two toasts.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
OmniVoice now says to choose WAV when a clip cannot be encoded, the three older converter steps log only the type of the failure, and the audiobook log shows titles and errors as written.

- **OmniVoice:** a failed conversion in `omnivoice.py` has code `audio_response_invalid` and action `use_wav`, and is not retryable, as in Chatterbox. There is no search for FFmpeg beforehand: every encoding error gets the same advice, and a retry never helps. FLAC needs FFmpeg too: the real `pydub` without FFmpeg writes WAV and raises `FileNotFoundError` for MP3, Opus, AAC and FLAC.
- **Logs:** `_normalize_audio`, `create_m4b_with_chapters` and `_convert_audio_format` log the error's type, the exit code or "timed out". The timeout branch no longer builds a made-up FFmpeg result.
- **Audiobook log:** `stts_events.py` and `STTS_Window.py` escape the title, the error and the file name. In a `RichLog`, `[draft]` disappears and `[TODO]` does not, because Rich reads only lower-case tags; Textual's toasts drop both.
- **Toasts:** the two toasts when a book ends have markup off. The failure toast gets the same error text as the log, and `[/b]` raises there. Their row left the markup census.
- **Diagnostic inventory:** read before it was written. Five statements changed, in three files, and none holds a path now. The row for `create_m4b_with_chapters` stays a path candidate, because the exit code comes from a command that has paths in it.
- **Tests:** `Tests/TTS/test_speech_converter_failures.py` and `Tests/UI/test_audiobook_log_literal_text.py` are new. One OmniVoice test expected the old code.
- **Seen in the app** (scratch profile, no sound, real `pydub`, no FFmpeg, stubs for the OmniVoice model and for OpenAI speech): a FLAC clip in Speech Lab, a finished audiobook with a bracketed title, and the toast of a failed one.

Seen and not changed:

- A chapter title such as `[/b]` also breaks the table in the Chapter Editor (`MarkupError` in `DataTable#chapter-table`). The app catches it and goes on.
- The Content Preview box and the Chapter Editor have no visible rows in the audiobook pane (terminal of 200 by 60).
- The export toast in `STTS_Window.py` still reads a file name as markup.
- With `pydub` but no FFmpeg, FLAC fails although `soundfile` could write it.
<!-- SECTION:NOTES:END -->
