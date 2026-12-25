---
id: TASK-48823
title: Buddy speech repeats old replies when the Buddy is shown again
status: Done
assignee:
  - '@claude'
created_date: '2026-12-25 00:05'
updated_date: '2026-12-25 00:05'
labels:
  - buddy
  - speech
  - bug
dependencies:
  - TASK-48618
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Hiding the Buddy and showing it again speaks the last reply a second time, although the user already heard it. The Buddy also shows "Speech could not finish." when nothing went wrong: the user answered a request, or a reply changed, while it was being prepared for speech.

Both are older behaviours that became noticeable once TASK-48591 made Buddy speech work. Found in the code review of TASK-48591 and TASK-48618.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Hiding and showing the same Buddy does not repeat an update that was heard, skipped or muted
- [x] #2 An update that was waiting, interrupted or failed is still announced after the Buddy is shown again, and a missing speech consent is asked for again
- [x] #3 A changed binding or profile still starts clean
- [x] #4 An update whose source ended during preparation is not reported as a failure; a real failure still is
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce both with tests.
2. Record in the queue which items are finished, and keep only those when the same scope restarts.
3. Report an error only when the item was still current.
4. Run the Buddy tests and preflight.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
`BuddySpeechQueue._seen` now records whether each item is finished (heard, skipped or muted). `reset(keep_finished=True)` keeps those and forgets the rest. `BuddySpeechCoordinator.configure` uses it when the binding and profile are unchanged, and so does the restart after a consent is confirmed.

- Simply keeping `_seen` would have lost replies that were queued but never heard, and the consent request that hiding the Buddy discards.
- `_drain` sets the error only if the item is still current. The error still survives a later success, which `test_stale_items_and_playback_failures_do_not_stall_queue` requires.
- A pending decision that was already announced is not announced again on reopen; its badge and card are unaffected.
- Code review (Opus) found that `revalidate()` finished an item through `skip()`, so a reply cut off by renaming its conversation never came back. Only skip and mute finish an item now. An exception from a source that ended is no longer an error either, and a waiting item dropped as stale can be queued again with a fresh snapshot.
- Starting other audio while the Buddy speaks counts as a skip: the TTS handler reports a displaced utterance the same way as a finished one.
- User Guide (`Docs/User_Guide/buddies.md`): one sentence on what showing the Buddy again repeats.
- The TTS handler is a fake in the tests; no audio was played and the app was not run.
<!-- SECTION:NOTES:END -->
