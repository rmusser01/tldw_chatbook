---
id: TASK-48591
title: Buddy speech reads a runtime attribute that does not exist and never speaks
status: Done
assignee:
  - '@claude'
created_date: '2026-12-24 19:00'
updated_date: '2026-12-24 19:00'
labels:
  - buddy
  - speech
  - bug
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Buddy speech checks `runtime.alive` before it reads replies and questions. `ConsoleRuntime` never had that attribute, so once a Console chat controller exists every one-second poll raises `AttributeError`. The poll catches it and shows "Buddy speech is unavailable. Review the conversation in Console.", and nothing is ever spoken. It has been like this since the feature was added (11150b849d). The tests passed because their stand-in runtime set `alive=True`.

Found while fixing TASK-48530; unrelated to that change.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 With a real `ConsoleRuntime` and chat controller, the background poll speaks a completed reply and shows no error notice
- [x] #2 A disposed runtime queues no speech
- [x] #3 The Buddy speech tests run on the real runtime and controller classes, not a stand-in
- [x] #4 The "unavailable" notice clears once a later poll succeeds, so a workspace Buddy does not keep it after its saved results load
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce with a real `ConsoleRuntime` and `ConsoleChatController`.
2. Read `_disposed`, as the other Buddy callers do; build the test setup from the real classes.
3. Probe the rest of the path with a durable profile, real receipts and real decision rounds; fix what the crash was hiding.
4. Run the Buddy tests and preflight.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
`BuddySpeechCoordinator.refresh` now reads `runtime._disposed`, the flag the Buddy conversation and workspace coordinators already use.

The crash was hiding a second fault. A workspace Buddy's first poll raises "Loading saved results" while receipts load, and nothing cleared the "unavailable" notice that followed, so it stayed up until something was spoken. `_poll` now clears its own notice after a refresh that succeeds. Other notices, such as the request to confirm a destination, are left alone.

- Tests (`Tests/UI/test_buddy_speech.py`): the setup builds a real `ConsoleRuntime` and `ConsoleChatController`. New tests cover the background poll, a disposed runtime and the notice. Against the old source the reply, poll and workspace tests fail with `'ConsoleRuntime' object has no attribute 'alive'`; the notice test timed out before its fix.
- Also probed once, not committed: with a durable profile, saved replies, a real skill-install approval round and a real workspace receipt were all spoken. The TTS handler was a fake throughout; no audio was played and the app was not run.
- Not changed: hook reviews and agent chat-creation confirms are never announced. Hook-review payloads carry no `round_id`/`request_id`, and chat-creation rounds are kept outside the interrupt host's maps that `_capture` reads.
- One line in `backlog/docs/lessons-testing-evidence.md` about the made-up stand-in attribute.
- Code review (Opus): a poll that failed once replaced "Confirm the speech destination...", and the next good poll then cleared it for good. A failed poll now only sets its notice when no other notice is showing.
<!-- SECTION:NOTES:END -->
