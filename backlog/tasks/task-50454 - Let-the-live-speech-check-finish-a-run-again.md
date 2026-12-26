---
id: TASK-50454
title: Let the live speech check finish a run again
status: To Do
assignee: []
created_date: '2026-12-26 18:55'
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
- [ ] #1 On a machine with a speaker, a run with the default scenarios ends as `runtime_passed_content_pending`, once with WAV and once with MP3
- [ ] #2 The evidence names the player process or the output device that really played each reply
- [ ] #3 A test fails when the app changes how it starts a file player or opens its output device and the script has not followed
- [ ] #4 `Docs/Development/TTS/Live_Validation.md` no longer says that a run cannot finish
<!-- AC:END -->
