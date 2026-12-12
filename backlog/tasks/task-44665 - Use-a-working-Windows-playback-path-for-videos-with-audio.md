---
id: TASK-44665
title: Use a working Windows playback path for videos with audio
status: Done
assignee:
  - '@codex'
created_date: '2026-12-02 23:01'
updated_date: '2026-12-12 23:52'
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
- [x] #1 Supported Windows clips with sound open using a working internal or external player path.
- [x] #2 Unsupported in-app audio configurations fall back clearly and preserve silent-clip and POSIX behavior.
- [x] #3 Windows-specific routing is pinned with a platform-aware test and a native smoke check.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: backlog/decisions/044-ephemeral-generated-video-storage-playback-and-streaming.md
Reason: Restore the existing public behavior and ownership contract identified in the audit.

1. Reproduce the triggering behavior through tldw_chatbook/Media_Playback/player_pipeline.py and add or run the focused regression before modifying production code.
2. Supported Windows clips with sound open using a working internal or external player path.
3. Verify the affected public callers and edge cases with the focused tests, including this acceptance outcome: Windows-specific routing is pinned with a platform-aware test and a native smoke check.
4. Review the patch and publish the fix against dev with verification evidence.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
47 Console and media checks passed on macOS. Seven checks also passed on native Windows Server 2022, including headless ffplay decoding a real generated clip with sound. [Windows playback run](https://github.com/rmusser01/tldw_chatbook/actions/runs/47037122904/job/144016005629). [Implementation PR #3955](https://github.com/rmusser01/tldw_chatbook/pull/3955).

On December 12, 2026, verified the fix delivered by [#4002](https://github.com/rmusser01/tldw_chatbook/pull/4002) on [dev at abf3c256bf](https://github.com/rmusser01/tldw_chatbook/commit/abf3c256bf6d59cde568090daac2b0a7768e85e0). Focused regression checks passed in `Tests/Chat/test_console_video_os_fallback.py`, `Tests/Media_Playback/test_player_integration.py`. No new ADR is needed for this status update. The implementation plan retains the original ADR reference.
<!-- SECTION:NOTES:END -->
