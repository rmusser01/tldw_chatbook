---
id: TASK-44665
title: Use a working Windows playback path for videos with audio
status: To Do
assignee: []
created_date: '2026-12-02 23:01'
labels:
  - code-audit
  - media
dependencies: []
references:
  - 'tldw_chatbook/Media_Playback/player_pipeline.py:53-58'
  - 'tldw_chatbook/Media_Playback/player_pipeline.py:232-233'
  - 'tldw_chatbook/Media_Playback/player_pipeline.py:271-291'
  - 'tldw_chatbook/UI/Console_Modules/video.py:1342-1346'
documentation:
  - Docs/Development/codebase-audit.md
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Codebase audit AUD-11 (P2) on dev f6f6e6c5a4.

The in-app playback check can succeed on Windows when FFmpeg tools are present, but its audio route passes a nonempty POSIX pass_fds argument. Windows subprocess rejects that option, after Console has already chosen in-app playback over the external fallback.

Source evidence

- tldw_chatbook/Media_Playback/player_pipeline.py:53-58,232-233,271-291
- tldw_chatbook/UI/Console_Modules/video.py:1342-1346

Existing work checked

TASK-3401.10 implemented the player and tests POSIX descriptor use. Searched Windows FFplay and pass_fds follow-ups.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Supported Windows clips with sound open using a working internal or external player path.
- [ ] #2 Unsupported in-app audio configurations fall back clearly and preserve silent-clip and POSIX behavior.
- [ ] #3 Windows-specific routing is pinned with a platform-aware test and a native smoke check.
<!-- AC:END -->
