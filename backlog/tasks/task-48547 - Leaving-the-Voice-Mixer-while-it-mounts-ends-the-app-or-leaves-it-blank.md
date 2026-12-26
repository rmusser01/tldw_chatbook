---
id: TASK-48547
title: Leaving the Voice Mixer while it mounts ends the app or leaves it blank
status: Done
assignee:
  - '@claude'
created_date: '2026-12-24 18:00'
updated_date: '2026-12-24 18:15'
labels:
  - ui
  - speech
  - bug
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
If the Voice Mixer is removed, or the app starts to exit, while the mixer is still mounting, the app ends with a `NoMatches` traceback. It was seen once on a loaded Mac in `test_rail_row_opens_mixer`. A user can reach it without quitting: on the Speech rail, press Voice Mixer, Profiles, then any row before the mixer has finished mounting.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Removing the mixer, or exiting the app, while the mixer mounts raises nothing
- [x] #2 Pressing Voice Mixer, Profiles, Voice Mixer quickly ends with the mixer shown, neither a crash nor a blank view
- [x] #3 Deterministic tests cover removal, app exit and the quick presses, and fail without the fix
- [x] #4 A rail press while Profiles is still being removed opens the pressed view and leaves the app running
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Hold the mixer in its compose step to reproduce removal, exit and the quick rail presses.
2. Give the pane the guard that TASK-48461 added to the file pickers.
3. Fix the unlocked removal in the Speech window that lets quick presses reach the race.
4. Shield that removal from the exclusive navigation worker's cancellation.
5. Run the mixer and Speech navigation tests and preflight.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Textual mounts no children into a widget that is being removed, or into any widget once the app is exiting, but still sends it `Mount`. `VoiceMixerPane.on_mount` then looked up children that were never created.

- `VoiceMixerPane.on_event` drops that `Mount`, with the same three flags as the file pickers (TASK-48461): `_pruning`, `_closing` and `App._exit`.
- `STTSWindow.request_view` emptied the content without the view mount lock when leaving Profiles, so it could remove a mixer that was still mounting. With the pane guard alone the crash became a blank view: `_mounted_view` still named the removed mixer, so the next mount was skipped. The removal now waits for the lock and clears `_mounted_view`. This covers every Speech view, not only the mixer.
- That removal is also shielded from cancellation. The navigation worker is exclusive, so a second press while Profiles was leaving cancelled the first one mid-removal. Textual passes that cancellation on to the message pumps being removed and to the app's own, which stopped the app without a traceback. Found in review; older than the mixer.
- Tests: removal and app exit in `Tests/UI/test_voice_mixer_pane.py`, the rail presses in `Tests/UI/test_voice_mixer_navigation.py`. All three raised the reported `NoMatches` before the fix. With only the pane guard, the rail test failed because no mixer was shown. A fourth test covers the press while Profiles is leaving; without the shield the mixer never opens.
<!-- SECTION:NOTES:END -->
