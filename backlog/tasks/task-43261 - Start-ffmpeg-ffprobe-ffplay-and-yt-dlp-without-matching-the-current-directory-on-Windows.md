---
id: TASK-43261
title: Start ffmpeg ffprobe ffplay and yt-dlp without matching the current directory on Windows
status: To Do
assignee: []
created_date: '2026-11-29T20:10:00Z'
updated_date: '2026-11-29T20:10:00Z'
labels:
  - security
  - windows
  - media
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audio conversion, M4B export, media playback, stream resolution and local ingestion start the ffmpeg family by bare name or run what `shutil.which` returned, so a same-named file in the launch folder runs in their place on Windows.

Found by the survey in TASK-43170 (draft PR #3830, section "Other programs started by name") and carried over by TASK-43260, which made the `git` lookups the app process makes on Windows use `tldw_chatbook/Utils/path_programs.py` (`find_path_program`). Measured on Windows 10, Python 3.12.10, 2026-11-29, with harmless stand-ins: a program started by bare name, and `shutil.which` (also with an explicit `path=`), pick a same-named `.exe` or `.cmd` from the current directory before `PATH`; making the answer absolute only gives the planted file's full path; and a planted text `.cmd` runs. Both stop only when `NoDefaultCurrentDirectoryInExePath` is set, which Windows does not set for the app. The app process's current directory is the folder it was launched from (a profile launch moves it to the profile's config folder, `Backup_Recovery/isolated_restore.py:422`). Line numbers are at dev `3b7af8cd64`.

Sites:

- `Event_Handlers/STTS_Events/stts_events.py:2640` and `TTS/audio_service.py:486`: bare `ffmpeg`
- `Media_Playback/player_pipeline.py:55` (`which` probe), `:74`, `:251`, `:298`: bare `ffprobe`, `ffmpeg`, `ffplay`
- `Media_Playback/stream_resolve.py:174` (`which` probe), `:181`: bare `yt-dlp`
- `Local_Ingestion/audio_processing.py:1313`, `Local_Ingestion/transcription_service.py:1231`, `Local_Ingestion/video_processing.py:1225`: `which("ffmpeg")`, then run
- `STT/parakeet_onnx.py:165`, `STT/transcribe_cpp.py:273`: `which("ffmpeg")`, then run

Not traced: Which of these the app reaches on Windows, and whether any takes a configured path that overrides the lookup, was not traced. Existing tests patch `shutil.which` in `player_pipeline`, `stream_resolve` and `Local_Ingestion` and will need to follow the change.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 For each listed site, whether the app reaches it on Windows is established from the code and recorded
- [ ] #2 Every reached site finds its program through `find_path_program` (or a configured absolute path) and starts it by that absolute path; nothing falls back to the bare name
- [ ] #3 Each changed site has a Windows test that plants a harmless stand-in in the current directory (`Tests/windows_program_planting.py`), shows the plant bites, and shows it is not the program started; it fails before the change and is skipped elsewhere with a stated reason
<!-- AC:END -->
