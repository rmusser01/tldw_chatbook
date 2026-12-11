---
id: TASK-39103
title: 'SimpleAudioPlayer.pause deadlocks on players without native pause'
status: Done
assignee: []
created_date: '2026-11-06 09:00'
labels:
  - tts
  - bug
dependencies: []
references:
  - tldw_chatbook/TTS/audio_player.py
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`SimpleAudioPlayer.pause()` deadlocks on players without native pause, such as afplay: it re-takes its own non-reentrant lock. It exists on dev today; this task's PR does not fix it. Found by the Roleplay B2b follow-up burn-down (2026-11-05), read on dev.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 pause() returns on a player without native pause (afplay) and playback state is consistent afterwards
- [x] #2 A test pauses such a player with a timeout and fails on the deadlock
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Closed 2026-12-11: already fixed on dev; no code change.** Fixed by `035332a348` "fix(audio): make player lock reentrant so pause/resume cannot deadlock (TASK-38581)", merged by PR #3361 (`4967890f3e`, 2026-11-07), one day after this task was filed: `TTS/audio_player.py` sets `self._lock = threading.RLock()`. Pinned by `Tests/TTS/test_audio_player_pause_resume_deadlock.py::test_pause_on_no_native_pause_player_returns_promptly` (3 s deadlock guard; asserts pause returns True and state PAUSED). Duplicate of TASK-38581 (Done).

Re-checked: private-profile runner on Windows, dev `82280a724f`, 2026-12-11: `Tests/TTS/test_audio_player_pause_resume_deadlock.py` passed. All 2 open acceptance criteria are met by the change and tests named above.
<!-- SECTION:NOTES:END -->
