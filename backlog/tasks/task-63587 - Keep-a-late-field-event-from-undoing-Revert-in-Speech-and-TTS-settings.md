---
id: TASK-63587
title: Keep a late field event from undoing Revert in Speech and TTS settings
status: Done
created_date: 2026-12-29 23:50
assignee:
- '@claude'
labels:
- settings
- speech
- tests
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Two Speech & TTS settings tests fail at random on unchanged `dev`.

The first shows a real fault. Revert puts the saved values in the draft and then rebuilds the panel. Until the rebuild removes the old fields, they still show the edited values, and any field event handled in that time copies them back into the draft. The panel then shows the edit again as unsaved, although the user reverted it.

The second is a fault in the tests. They change the provider, wait one pause, and then use fields that the panel may not have mounted yet.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Revert restores the saved values when a field event from before it is handled late, before or just after the panel is rebuilt
- [x] #2 Restore defaults and an undone Model Library merge keep their result when the old fields are read before the rebuild
- [x] #3 A test delivers the late event on purpose and fails every time without the fix
- [x] #4 The tests that choose the audio.cpp provider wait for its fields, and pass when the card rebuild is delayed on purpose
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Find out whether a user can reach the race: which task runs `r`, the Revert button and the screen's revert.
2. Write tests that hold the field event back and deliver it between the reset and the rebuild. Watch them fail on `dev`.
3. Use the panel's existing `_syncing` guard, which nothing sets: raise it when the whole draft is replaced, drop it in `compose`, and check it where the fields are read.
4. Refuse a Select event whose control the rebuild already removed (added after review).
5. Give the handoff tests one helper that waits for the provider's fields. Delay the card rebuild to show that the old steps fail and the new ones pass.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Revert, Restore defaults and an undone Model Library merge now keep their result when a field event arrives late.

**Cause.** A user can reach the race: a probe showed that `r` runs Revert outside the panel's own task, so the panel goes on handling field events while it is rebuilt. Those handlers read every mounted field into the draft, and the fields still showed the reverted edit. The screen's worker only schedules the rebuild, so it had the same gap.

**Panel** (`speech_tts_settings_panel.py`)

- `_syncing` existed and six handlers checked it, but nothing set it to true. It now goes up when the whole draft is replaced and comes down at the start of `compose`. While it is up, `_collect_visible_state` reads nothing.
- `_is_late` also refuses a Select event from a control that is no longer mounted. The Select handlers trust the event's value, so an event handled just after the rebuild could still drop the saved model or voice.

**Tests**

- The new tests deliver the late event themselves: a typed value before the rebuild (four cases), and three Selects before and after it (six cases). All ten fail without the panel change. The "after" cases let the new fields' own events pass first, because those can restore the saved values and hide the damage.
- `_choose_guided_audio_cpp` waits for the provider's Selects and their overlays, at six places in the handoff tests. `test_speech_model_library_route_bypass_contract` runs one of them. With each card rebuild delayed by 0.5 s, 4 of 4 named cases failed before and all 32 affected cases pass now.
- A third random cause turned up in the repeated runs: the package scan in the test's set-up allows 0.25 s a file, and a stall made the result partial. The fixtures now set 60 s.

**Not changed.** Choosing Discard when switching the provider with unsaved edits keeps those edits: `confirm_leave` reads the old fields again after the reset. That happens every time, on `dev` too.
<!-- SECTION:NOTES:END -->
