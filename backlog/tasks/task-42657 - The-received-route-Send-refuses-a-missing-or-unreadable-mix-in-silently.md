---
id: TASK-42657
title: "The received-route Send refuses a missing or unreadable mix-in silently"
status: Done
assignee:
  - '@claude'
created_date: 2026-11-28 23:25
updated_date: '2026-11-30 23:44'
labels:
- follow-up
- console
- prompt-mixins
priority: medium
references:
- tldw_chatbook/Chat/console_received_dispatch.py
- tldw_chatbook/Chat/console_prompt_mixin_service.py
- backlog/decisions/286-console-prompt-mix-ins.md
- backlog/tasks/task-42655 - A-Send-the-received-route-declines-drops-its-prompt-mix-ins.md
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the review of PR #3717 (2026-11-28, finding B6) while checking TASK-42655. It is on dev and that branch did not introduce it.

A Console Send normally takes the received-intent route. When the chat has a selected mix-in whose record is gone, or whose library cannot be read, that route's mix-in capture refuses the send, and the user sees nothing. ADR-286 rule 11 requires a visible failure. The ordinary route says "Mix-ins unavailable; draft kept." for the same refusal (TASK-42655).

Verified on dev 9ab5622f3d on 2026-11-28 with a mounted ChatScreen, one selected mix-in and a fake HTTP provider. Send was pressed after the emergency-stop arrival read had landed, so the received route took it (`accept_received_intent` called once). Both cases gave the same result:

| Case | Provider requests | Notices | Run state | Transcript | Draft |
|---|---|---|---|---|---|
| The mix-in's record is missing | 0 | none | idle, no copy | empty | kept |
| Reading the record raises `OSError` | 0 | none | idle, no copy | empty | kept |

No text on the screen mentioned the mix-in or an unsent message, so pressing Send looks like it did nothing. The draft is safe. The silent raise site is `_run_received_intent_bound` (`mixin_preferences_unavailable`, and the codes `ConsolePromptMixinService.capture` raises). `accept_received_intent` (`mixin_source_unavailable`) is not silent: the Send answers "Draft or chat changed; Send again.", which asks for a retry that cannot help (AC#2 covers that copy; corrected 2026-11-29 from the round 2 review).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A Send the received route refuses for a missing or unreadable mix-in shows readable copy that says the mix-ins are unavailable and the draft was kept
- [x] #2 Every mix-in refusal code the received route can raise reads as copy, never a raw code, and asks for another try only when one can succeed
- [x] #3 Mounted tests for a missing record and a failed read are red on dev and green after the fix, and show no request, row, attempt, trace call or checkpoint
<!-- AC:END -->

## Implementation Plan

1. Mounted tests first (received route taken: the emergency-stop arrival read has landed): a selected mix-in whose record is missing, and one whose read raises `OSError`. Assert the copy, no raw code, the draft kept, and no request, row, attempt, trace call or checkpoint. Show them red on dev.
2. Move the TASK-42655 code-to-copy mapping out of `prompt_queue._preparation_refusal_detail` into the Chat layer (`console_prompt_mixin_models.mixin_refusal_copy`), so both routes share one table.
3. Received route: a mix-in refusal raised before the turn is promoted shows its copy through the view's existing `_project_console_received_finished` (defined for this, never called); `accept_received_intent`'s synchronous `mixin_source_unavailable` reads as the same copy instead of "Draft or chat changed; Send again.".
4. Copy table test covers the received route's codes; User Guide line if a page names the refusal.

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
2026-11-30 UTC, branch fu/r30-console (dev a1e85a8fc9).

**Cause.** The received route refuses a mix-in in two places, and neither said why:
- `_run_received_intent_bound` raises the capture's code (`mixin_snapshot_unavailable` for a missing record or a failed read, and `mixin_preferences_unavailable`) before the turn has a request. `_finish_custodied_turn` records no recovery for a received record without a request, so nothing was shown.
- `accept_received_intent` raises `mixin_source_unavailable` synchronously; the Send's catch-all answered "Draft or chat changed; Send again.", a retry that cannot help.

**Fix.**
- The TASK-42655 code-to-copy table moved from `prompt_queue._preparation_refusal_detail` to `Chat/console_prompt_mixin_models.mixin_refusal_copy` (with `CHAT_CHANGED_COPY`), so both routes share it; `_preparation_refusal_detail` delegates.
- `console_received_dispatch.run_received_intent`: a mix-in refusal before the turn is promoted shows its copy through the view's `_project_console_received_finished` (defined for bounded refusal copy, never called before), then re-raises as before. A projection failure is logged at debug and keeps the refusal.
- `composer_run_controls`: the received intake's catch shows the mix-in copy for a mix-in refusal, and keeps "Draft or chat changed; Send again." for everything else. The module stays at its 1568-line budget.
- User Guide `console.md` (Prompt mix-ins): what a Send with an unavailable mix-in shows.

**Tests** (`Tests/UI/test_console_send_strip_codes.py`, a whole-file UI census entry; mounted ChatScreen with the real controller, store and provider adapter, fake HTTP only):
- `test_a_mixin_refusal_on_the_received_route_reads_as_copy[missing|unreadable]` (AC#1, AC#3): the received route takes the Send (`accept_received_intent` called once); the copy is shown, no raw code, the draft stays, and there are no requests, messages, attempts, trace calls or checkpoints. Red on dev: `assert 'Mix-ins unavailable; draft kept.' in []` (both).
- `test_a_mixin_source_the_received_route_cannot_check_reads_as_copy` (AC#2): red on dev with `['Draft or chat changed; Send again.']`.
- `test_every_received_route_mixin_refusal_reads_as_copy` (AC#2): the seven (class, code) pairs the received route can raise read as copy and ask for another try only for `mixin_preference_conflict` and `mixin_session_changed`.
- The ordinary route's copy tests (`test_every_mixin_capture_refusal_reads_as_copy`, `test_a_mixin_capture_failure_on_the_ordinary_route_reads_as_copy`) pass unchanged.
- *Runs* (`-n 2`, load 20-31): the whole `test_console_send_strip_codes.py` with the two ordinary-route copy tests, 18 passed; the received tests took 7.4, 7.2 and 4.4 s at `-n 2`. `Tests/Docs` 44 passed.
- *Diagnostics:* the new debug line is in the inventory commit after `.83` (fixed text, nothing interpolated).
- *Fix round 1 (2026-11-30, review B-m1):* `test_a_mixin_source_the_received_route_cannot_check_reads_as_copy` passed even when the received route declined and the ordinary route answered (the reviewer's probe forced `receive_console_visible_intent` to return None). It now spies on `accept_received_intent` and asserts one call, as the AC#1 test does. The refusal seam itself was widened to every refusal before promotion by TASK-33621.230.
<!-- SECTION:NOTES:END -->
