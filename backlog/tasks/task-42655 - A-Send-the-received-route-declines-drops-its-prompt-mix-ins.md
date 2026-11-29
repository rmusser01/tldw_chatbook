---
id: TASK-42655
title: "A Send the received route declines drops its prompt mix-ins"
status: Done
assignee:
- '@claude'
created_date: 2026-11-28 20:18
updated_date: 2026-11-29 05:28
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
Found on 2026-11-28 while chasing two intermittent failures in `Tests/UI/test_console_trace_recovery_after_provider_error.py` for PR #3717 (TASK-33621.6). The bug is on dev 9ab5622f3d.

A Console Send has two routes. The received-intent route captures the chat's prompt mix-ins. The ordinary dispatch route builds its turn configuration in the UI, and that configuration carried no mix-in snapshot. `submit_draft` and `queue_prompt` capture mix-ins only for a turn that brings no configuration, so a send that took the ordinary route went out without its selected mix-ins. A prompt queued by the Console's own queue was dropped the same way. ADR-286 decision 5 requires a manual send to freeze its selection at admission, and a queue entry at enqueue.

The ordinary route is taken whenever the received route declines. One trigger is a race: Send pressed before the emergency-stop arrival read has landed (`received_send_held`, TASK-33620.1 AC#7). That read is a worker thread started when the Console opens, so a Send pressed right after opening could lose its mix-ins. Pending handoffs, a launch context with Library sources and other declines lead to the same route.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A send the received route declines carries its selected mix-ins
- [x] #2 UI-queued prompts carry the mix-ins captured at enqueue
- [x] #3 A test forces the ordinary route and is red without the fix
- [x] #4 A mix-in capture failure on the ordinary route shows readable copy, not a raw code
- [x] #5 A refused dispatch that has no composer draft (selection feedback) keeps its text, and "draft kept" is true (added 2026-11-28, review finding B3)
- [x] #6 The ordinary and Console-queue routes publish the same accepted mix-in layout as the received route, or ADR-286 names the exception (added 2026-11-28, review finding B5)
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Find why the trace-recovery mix-in tests lose their mix-in at random. Use probes and a forced delay in the arrival read.
2. Capture the mix-ins in the ordinary route's configuration capture, against the revision read before preparing, as the received route does.
3. Keep a deferred skill capture's witness on the copy, by sharing the copy-and-adopt logic of `stamp_queue_user_origin`.
4. Map the mix-in capture refusals to readable copy.
5. Add mounted ChatScreen tests that force the ordinary route: send, queue and refusal. Each must be red without its fix.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Built on branch `fu/r29-p3717` (PR #3717) on 2026-11-28, on dev 9ab5622f3d; rebased onto dev c1eb4691ab on 2026-11-29 UTC.

**Cause, with evidence.**
- Temporary probes (removed afterwards) were added to the trace-recovery file's mix-in tests at `-n 4`, load 5 to 14. Failure rates: 1 in 36, 2 in 40, 1 in 40, 0 in 3×48.
- Every failing run declined at the `received_send_held` return and made no mix-in capture. Its turn-1 attempt recorded 0 items.
- With an 8 s sleep forced into the arrival read, `[mixin-next-turn]` and `[delivery_unknown]` are red every time. With the fix, both are green under the same delay.

**Fix.**
- `wiring._capture_console_configuration_async`, the ordinary route's one capture for Send now and the UI queue, reads the mix-in revision before preparing. It then captures against that revision after the configuration capture, inside the existing owner checks.
- `adopt_configuration_copy` in `Chat/console_configuration_preparation.py` is now shared with `stamp_queue_user_origin`. It makes the capture witness adopt the copy. Without it, a deferred skill capture refused about 2 runs in 40 with "Original skill preparation custody changed".
- `prompt_queue._preparation_refusal_detail` maps each refusal code (`preferences` and `capture` raise them) to copy. (Corrected 2026-11-28: this note said the copy matched the Console's other mix-in refusals. It does not: the received route refuses the same send with no copy at all, TASK-42657, and the first mapping promised a retry that could never help.)
  - every `MixinSnapshotUnavailableError`, and `mixin_preferences_unavailable`: "Mix-ins unavailable; draft kept.";
  - `mixin_session_changed`: the existing "Chat or settings changed while preparing Send. Your draft was kept; send again.";
  - `mixin_preference_conflict`: "Mix-in source or choices changed; try again. Draft kept.";
  - `mixin_source_changed`, which a mix-in chosen from another prompt source also raises for good: "Mix-in source changed; draft kept. Choose its mix-in again or turn it off, then send."
- The copy is a fixed literal with no interpolated runtime value, so the markup rule is not engaged.
- `console.md` already says queued sends keep their captured bodies, which is now true for the Console's own queue.
- **Selection feedback** (`review_selection._console_selection_feedback_flow`) uses the same dispatcher with no composer draft, so it now carries the chat's mix-ins too, and a mix-in refusal lost its text while the notice said "draft kept" (on dev that feedback was sent, without its mix-ins). A queue refusal raised instead, which lost the text and ended the app with `WorkerFailed`. `sent_draft.dispatch_feedback` handles both, for every refusal. The text becomes the chat's draft when that is empty. Otherwise a draft is never replaced or split: a saved chat's text goes to the Draft Shelf; a temporary chat's (never written to disk), or one the shelf refuses, is added after the draft; a host command being typed (`! `) and a closed chat take nothing and the text is copied to the clipboard. `text-selection-and-feedback.md` says so.
- **Accepted layout.** The configuration now carries the preference revision its capture observed (`prompt_mixins_revision`), and native acceptance (manual sends only) and queue admission publish the layout for it, on every route. Before, a Library placement edit left the preferences at revision 2 after a received Send and at 1 after an ordinary one. The received route's own queue publish is gone: queue admission does it for both queues.
- **A waiting deferred prompt** (cold skill trust) was paused at its drain by any later mix-in change of the chat ("Original MCP capture source is unavailable; send again."), because the chat's configuration identity includes the mix-in revision. It was so on dev (measured on dev 9ab5622f3d with a toggle), and published layouts would have made it common. A claimed queued prompt now compares that identity without the mix-in revision (`_same_configuration_session`), as ADR-286 rule 5 says; every other part must still match. An earlier version of this branch published no layout for a deferred prompt instead; that exception is gone.

**Tests** (in `Tests/UI/test_console_trace_recovery_after_provider_error.py`; mounted ChatScreen, real controller and store; evidence from 2026-11-28, `-n 4`, load 20-45):
- `test_a_send_the_received_route_declines_keeps_its_mixins[warm|cold]` (AC#1, AC#3, AC#6) forces the ordinary route. With dev's `wiring.py` and `console_configuration_preparation.py` it is red: "body A" is missing from the provider request. `cold` forgets the skill trust service before Send, so the capture is deferred; with a plain `replace` instead of `adopt_configuration_copy` that send never completes. Without the revision on the configuration the layout stays at revision 1.
- `test_a_ui_queued_prompt_keeps_the_mixins_it_captured_at_enqueue[warm|cold]` (AC#2, AC#6). Without the fix the drained request lacks "body A". `cold` with a plain `replace` raises "Original queued skill preparation changed; send again."; with the strict identity its queue pauses when the mix-in is turned off.
- `test_the_received_route_publishes_the_layout_it_captured[send|queue]` (AC#6).
- `test_a_choice_changed_while_the_ordinary_route_prepares_sends_nothing`: the mix-in is toggled inside the configuration capture. With `expected_revision` ignored it is red (the turn is sent).
- `test_a_mixin_capture_failure_on_the_ordinary_route_reads_as_copy` (AC#4). Without the mapping the notice is `['mixin_snapshot_unavailable']`. With it the notice is the copy and the draft stays; nothing is sent, and there are 0 messages, attempts, trace calls and checkpoints.
- `test_every_mixin_capture_refusal_reads_as_copy` covers every code; the first mapping fails four of its seven cases.
- `test_refused_review_feedback_becomes_the_empty_draft`, `test_review_feedback_the_queue_refuses_by_raising_keeps_its_text` (red when only results are handled) and `test_kept_feedback_never_splits_a_draft_or_saves_a_temporary_chat` (AC#5). The last uses the real Draft Shelf and Prompts database, and is red when a temporary chat may use the shelf, when the text is pasted at the caret, when a host command takes it, and (round 3 of the review, 2026-11-29 UTC) when text kept in the draft of a chat that is not on screen goes unsaid: the notice now names that chat.
- `test_waiting_deferred_prompts_outlive_a_later_published_layout`, and the control `test_a_deferred_prompt_is_not_drained_into_changed_settings`.

**Files:** `UI/Console_Modules/wiring.py`, `prompt_queue.py` and `sent_draft.py`; `Chat/console_configuration_preparation.py`, `console_turn_context.py`, `console_received_dispatch.py` and `console_chat_controller.py` (`queue_prompt`); the test file above; ADR-286; `Docs/User_Guide/console/text-selection-and-feedback.md`.
<!-- SECTION:NOTES:END -->
