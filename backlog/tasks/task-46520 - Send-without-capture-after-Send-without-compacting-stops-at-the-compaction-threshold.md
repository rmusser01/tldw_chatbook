---
id: TASK-46520
title: Send without capture after Send without compacting stops at the compaction threshold
status: Done
assignee:
  - '@claude'
created_date: '2026-12-13 12:36'
updated_date: '2026-12-13 14:40'
labels:
  - console
  - trace
  - compaction
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by TASK-45922 on dev 4473443786. With the default Ask compaction policy, a user answers "Send without compacting". If trace capture then refuses the send (for example the trimmed-history refusal TASK-45922 explains), choosing "Send without capture" does not send. It stops at the compaction threshold with "Accepted turn is retained for recovery." The user's earlier "Send without compacting" answer is not carried to the uncaptured resend, so the only offered way past the refusal dead-ends.

Found in the TASK-45922 review (2026-12-13): the run line then shows the compaction-threshold copy, and the turn's blocker is `dispatch_settlement`. The next message is refused with "Finish or discard the pending response…". The recovery card's Retry response loops back to the same card.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 After "Send without compacting" and a trace refusal, "Send without capture" sends the turn without asking about or stopping at compaction again
- [x] #2 The accepted turn is not left "retained for recovery" on that path
- [x] #3 A test reproduces the stop on dev and passes after the change
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Find where the answer is lost. `resume_durable_postcommit` consumes the "Send without compacting" answer (`_consume_compaction_hold_answer`) on the first attempt. Send without capture and Retry resume the same preparation, and the stream's memory preflight then sees no answer.
2. Keep the answer for a resend: read it once into a local before the stream, and put it back when that attempt pauses on the trace card. Cancel still drops it with the preparation.
3. Pin it with a failing-first test: TASK-45922's Ask journey, extended through Send without capture and the next message.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Fixed in fcf0952672 (branch arch/bl-trace-trim), with TASK-46519 and the TASK-45922 review.**

**Cause.** The durable resume called `_consume_compaction_hold_answer(preparation_id)` inside the stream call, which discards the answer. When the trace refused that attempt, the preparation paused as `TRACE_CALL` with the answer gone. Send without capture (a one-shot Capture-Off re-admission of the same preparation) and Retry ran the compaction preflight again without it. It returned the Ask block, and the durable turn was left retained for recovery.

**Fix (controller, net +1 line, within the size-ratchet budget).** The resume reads the answer once into `answered` before the stream; `held_gate, answered = None, False` is initialised before the `try`. The `TRACE_CALL` pause handler puts it back (`self._compaction_hold_answered.add(preparation_id)`) when that attempt had one, so the resend honours the user's choice. A cancelled preparation still discards it (`_drop_preparation`), so nothing accumulates.

**Test.** `Tests/Chat/test_console_trace_history_trim.py::test_a_trimmed_history_is_refused_and_the_card_says_what_to_do[character-ask-compact_and_send]` runs a character chat on the default Ask policy, answering "Send without compacting" at each hold until the trimmed-history card. It asserts that:
- Send without capture sends: the result is accepted and completed, the provider got the message, and no trace call is recorded;
- the next message meets the compaction hold again, not "Finish or discard the pending response";
- Compact and send then sends it, and the trace records it as sent (with TASK-46519).

**Fails before the change.** Control C2 removes only the put-back. The test fails at Send without capture with the reported symptom: "Accepted turn is retained for recovery.", blocker `dispatch_settlement`, and the run line is the compaction-threshold copy. On dev 4473443786 the same test stops earlier, at the TASK-45922 copy assertions; TASK-45922's probe of this journey on dev's product code (character chat, Ask, "Send without compacting", trim card, Send without capture) reproduced the stop there with the same copy. The Retry-response loop was not reproduced separately. It follows from the turn being retained for recovery, which no longer happens.

**Limit: a restart (measured by the round-3 review on the plain path).** The kept answer lives only in controller memory (`_compaction_hold_answered`), as does the paused preparation. A relaunch does not bring the trace card back. The review killed the app during the trimmed-history pause after "Send without compacting", then rehydrated; the turn reconciled as an `accepted` dispatch recovery. Then:
1. Retry response stopped at the compaction-threshold copy ("Conversation context reached its compaction threshold. Run /compact …").
2. Compact now succeeded.
3. Retry response sent the turn with the memory, captured.
4. The next message was captured.

The agent path still reads such a pause as an unknown delivery (`dispatch_started`, with the duplicate warning): `test_console_trace_pause_relaunch.py::test_relaunch_during_a_pre_provider_trace_pause_is_not_unknown_delivery` is a strict xfail for that (TASK-34100.3.1.3). Persisting the answer with the durable turn would need a storage field, so it was not done here. The threshold copy after a relaunch is misleading (it says "send again", but the step that works is Retry response, and a declined compaction is not offered again); that is reported as a follow-up.

**The ephemeral pause site is unreachable with capture on.** The non-durable submit path also consumes the answer (`compaction_ask_bypassed=self._consume_compaction_hold_answer(...)`) and can pause as `TRACE_CALL` without putting the answer back. A temporary chat's Capture-On manual send never gets there: every prepared send passes `pause_temporary_capture_on`, which pauses an ephemeral Capture-On manual preparation as `TEMPORARY_CAPTURE` (a non-manual one raises). Save & Send promotes the chat, and the send then runs on the durable path, which keeps the answer. The gateway's `require_durable_capture_admission` also refuses ephemeral Capture On. So no trace refusal reaches the ephemeral path with an answered hold.
<!-- SECTION:NOTES:END -->
