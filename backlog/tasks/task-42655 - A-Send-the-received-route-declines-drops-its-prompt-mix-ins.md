---
id: TASK-42655
title: "A Send the received route declines drops its prompt mix-ins"
status: Done
assignee:
- '@claude'
created_date: 2026-11-28 20:18
updated_date: 2026-11-28 20:18
labels:
- follow-up
- console
- prompt-mixins
priority: high
references:
- tldw_chatbook/UI/Console_Modules/wiring.py
- tldw_chatbook/UI/Console_Modules/prompt_queue.py
- tldw_chatbook/Chat/console_configuration_preparation.py
- backlog/decisions/286-console-prompt-mix-ins.md
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found on 2026-11-28 while chasing two intermittent failures in `Tests/UI/test_console_trace_recovery_after_provider_error.py` for PR #3717 (TASK-33621.6). The bug is on dev 2df861ec7d.

A Console Send has two routes. The received-intent route captures the chat's prompt mix-ins. The ordinary dispatch route builds its turn configuration in the UI, and that configuration carried no mix-in snapshot. `submit_draft` and `queue_prompt` capture mix-ins only for a turn that brings no configuration, so a send that took the ordinary route went out without its selected mix-ins. A prompt queued by the Console's own queue was dropped the same way. ADR-286 decision 5 requires a manual send to freeze its selection at admission, and a queue entry at enqueue.

The ordinary route is taken whenever the received route declines. One trigger is a race: Send pressed before the emergency-stop arrival read has landed (`received_send_held`, TASK-33620.1 AC#7). That read is a worker thread started when the Console opens, so a Send pressed right after opening could lose its mix-ins. Pending handoffs, a launch context with Library sources and other declines lead to the same route.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A send the received route declines carries its selected mix-ins
- [x] #2 UI-queued prompts carry the mix-ins captured at enqueue
- [x] #3 A test forces the ordinary route and is red without the fix
- [x] #4 A mix-in capture failure on the ordinary route shows readable copy, not a raw code
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Find why the trace-recovery mix-in tests lose their mix-in at random. Use probes and a forced delay in the arrival read.
2. Capture the mix-ins in the ordinary route's configuration capture, against the revision read before preparing, as the received route does.
3. Keep a deferred skill capture's witness on the copy, by sharing the copy-and-adopt logic of `stamp_queue_user_origin`.
4. Map the mix-in capture refusals to the Console's existing mix-in copy.
5. Add mounted ChatScreen tests that force the ordinary route: send, queue and refusal. Each must be red without its fix.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Built on branch `fu/r29-p3717` (PR #3717) on 2026-11-28, on dev 2df861ec7d.

**Cause, with evidence.**
- Temporary probes (removed afterwards) were added to the trace-recovery file's mix-in tests at `-n 4`, load 5 to 14. Failure rates: 1 in 36, 2 in 40, 1 in 40, 0 in 3×48.
- Every failing run declined at the `received_send_held` return and made no mix-in capture. Its turn-1 attempt recorded 0 items.
- With an 8 s sleep forced into the arrival read, `[mixin-next-turn]` and `[delivery_unknown]` are red every time. With the fix, both are green under the same delay.

**Fix.**
- `wiring._capture_console_configuration_async`, the ordinary route's one capture for Send now and the UI queue, reads the mix-in revision before preparing. It then captures against that revision after the configuration capture, inside the existing owner checks.
- `adopt_configuration_copy` in `Chat/console_configuration_preparation.py` is now shared with `stamp_queue_user_origin`. It makes the capture witness adopt the copy. Without it, a deferred skill capture refused about 2 runs in 40 with "Original skill preparation custody changed".
- `prompt_queue._preparation_refusal_detail` maps the refusals to the Console's existing mix-in copy:
  - `MixinSnapshotUnavailableError` reads "Mix-ins unavailable; draft kept.";
  - a preference or source change reads "Mix-in source or choices changed; try again. Draft kept.".
- The copy is a fixed literal with no interpolated runtime value, so the markup rule is not engaged.
- No User Guide page described this refusal, so no page changed. `console.md` already says queued sends keep their captured bodies, which is now true for the Console's own queue.

**Tests** (in `Tests/UI/test_console_trace_recovery_after_provider_error.py`, all on a mounted ChatScreen with the real controller and store):
- `test_a_send_the_received_route_declines_keeps_its_mixins` (AC#1, AC#3) forces the ordinary route. With dev's `wiring.py` and `console_configuration_preparation.py` it is red: "body A" is missing from the provider request.
- `test_a_ui_queued_prompt_keeps_the_mixins_it_captured_at_enqueue` (AC#2) queues a prompt behind a held reply, then turns the mix-in off before the queue drains. Without the fix the drained request lacks "body A"; with it the request carries the body and both attempts have 1 item.
- `test_a_mixin_capture_failure_on_the_ordinary_route_reads_as_copy` (AC#4). Without the mapping the notice is `['mixin_snapshot_unavailable']`. With it the notice is the copy, nothing is sent and the draft stays.

**Files:** `tldw_chatbook/UI/Console_Modules/wiring.py`, `tldw_chatbook/UI/Console_Modules/prompt_queue.py`, `tldw_chatbook/Chat/console_configuration_preparation.py` and the test file above.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
<!-- SECTION:NOTES:END -->
