---
id: TASK-48551
title: Leaving a Speech pane while it mounts raises NoMatches
status: Done
assignee:
  - '@claude'
created_date: '2026-12-24 19:40'
updated_date: '2026-12-25 16:40'
labels:
  - ui
  - speech
  - bug
dependencies:
  - TASK-48547
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-48547 fixed the Voice Mixer ending the app when it went away while still mounting. Four other Speech panes have the same fault: Playground, Profiles, Voice Cloning and Dictation. Quitting the app, or removing the pane, while one mounts ends in a traceback.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 No Speech pane's `on_mount` raises when the pane is removed, or the app exits, before the pane has composed
- [x] #2 A deterministic test covers every pane the Speech window shows and fails for the four affected panes without the fix
- [x] #3 Leaving Dictation while it mounts writes no settings
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Hold each Speech pane in its compose step, then remove it or start the app's exit, to find the panes that raise.
2. Move the Voice Mixer's guard into one mixin and use it for the affected panes.
3. Run the panes' own tests, the size ratchets and preflight.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
`PruneSafeMountMixin` drops the `Mount` that Textual still sends to a widget it is removing, or to any widget once the app is exiting. It checks the same three flags as `PruneSafeSelect` and lives beside it in `Utils/prune_safe_select.py`, so the Speech route imports no new module.

- Used by `SpeechPlaygroundPane`, `STTSProfileLibrary`, `VoiceCloningWindow` and `ImprovedDictationWindow`. `VoiceMixerPane` uses it in place of its own copy.
- Settings, Effects and Audiobook did not raise, so they are unchanged.
- Dictation set the flag that stops its start-up `Changed` events from being saved in `on_mount`. With `Mount` dropped, leaving mid-mount wrote `[dictation]` and `[dictation.privacy]` to the config. Found in review; the flag is now set in `__init__`.
- Found in a second review, both in `STTS_Window.py`. The wait for the playground's pickers span on, holding the mount lock, when the app was exiting; it now stops. Reloading Profiles let go of the lock when the next rail press cancelled it, so that press could remove the library half built; the reload is now shielded. Each has a test in `test_voice_mixer_navigation.py` that failed first.
- Not covered: Voice Cloning, Dictation and Audiobook use the stock `Select`, which can still raise if it is pruned before it composes itself (see `PruneSafeSelect`).
- The file pickers keep their own guard: they are vendored code.
- Test: `Tests/UI/test_speech_pane_mount_exit.py`, seven panes with two endings each. The eight cases of the four affected panes failed before the fix, each on a child lookup in `on_mount`. A further test covers the Dictation settings.
<!-- SECTION:NOTES:END -->
