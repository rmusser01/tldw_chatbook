---
id: TASK-48618
title: Buddy speech announces hook reviews and agent chat-creation confirms
status: Done
assignee:
  - '@claude'
created_date: '2026-12-24 21:00'
updated_date: '2026-12-24 21:00'
labels:
  - buddy
  - speech
  - bug
dependencies:
  - TASK-48591
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Buddy speech announces questions and most approvals, but skips two kinds of decision without a word: hook reviews and agent chat-creation confirms. Both hold up work until the user answers. Hook-review payloads name their round with `_decision_id` instead of `round_id` or `request_id`, and chat-creation rounds are kept in the controller's own maps, which Buddy speech never read.

Found while fixing TASK-48591.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A live hook review and a live agent chat-creation confirm are each announced once, with generic wording that points to a place that can show it, and no hook or chat content
- [x] #2 Neither is announced once it has been settled
- [x] #3 A second review of the same turn is announced again
- [x] #4 Questions and the other approval kinds are announced as before
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Arm both rounds through the real runtime and controller in `Tests/UI/test_buddy_speech.py`; confirm nothing is announced.
2. Read the chat-creation maps next to the interrupt host's, and identify a round by whichever id its payload carries.
3. Use the shared liveness check from `console_audio_notifications`, which already covers both kinds.
4. Run the Buddy tests and preflight.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
`BuddySpeechCoordinator._capture` now goes through one list of decision sources: the interrupt host's maps plus the controller's chat-creation maps, each with its own lock. A round is identified by `round_id`, `request_id` or `_decision_id`, together with its `generation`. Production uses the turn id as the hook-review id, so without the generation a second review of the same turn would have counted as already announced.

- Liveness now uses `_round_state_live`, so a round marked `settled` also stops being announced. Before, only `revoked` and the event were checked.
- These two say "Approval is needed. Open Console to review the request.", because the Buddy window has no card for either (code review, Opus). The other approvals still say "Open the Buddy or Console".
- One parametrized test arms a real round of all seven kinds through the runtime or controller. The two new kinds failed with nothing spoken before the change. The TTS handler is a fake; no audio was played and the app was not run.
- Local Buddy run (3 processes, machine load 135-165): 457 passed, 10 failed, all ten on a wait or per-test deadline. Rerun alone with the change, seven passed. The other three (`test_saved_buddy_bulk_reads_allow_loop_progress_and_recheck_owner[False-tree]` and both timed-out journeys in `test_buddy_management_journey.py`) failed the same way on a copy without the change.
<!-- SECTION:NOTES:END -->
