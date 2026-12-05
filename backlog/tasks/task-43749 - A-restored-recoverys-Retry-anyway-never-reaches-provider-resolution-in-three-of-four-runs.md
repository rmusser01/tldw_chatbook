---
id: TASK-43749
title: "A restored recovery's Retry anyway never reaches provider resolution in three of four runs"
status: Done
assignee:
- '@claude'
created_date: '2026-11-30 23:53'
updated_date: '2026-12-03 23:23'
labels:
- follow-up
- console
- flaky
priority: medium
references:
- Tests/UI/test_console_restored_dispatch_recovery.py
- tldw_chatbook/Chat/console_chat_controller.py
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in round 29 (TASK-42656) and checked in round 30. `Tests/UI/test_console_restored_dispatch_recovery.py::test_restored_recovery_can_discard_after_refusal[retry_anyway]` is a private-profile test. In its child the press of Retry anyway on a restored `dispatch_started` recovery leaves `gateway.resolve_calls` at 0 (it asserts 1).

On dev a1e85a8fc9 it failed 3 of 3 alone (`-n 2`). It passed once when run serially after `Tests/UI/test_console_prompt_queue.py`, and once inside a combined `-n 2` run. Round 29 saw it red 6 of 6 on f25b733e25. The `[discard]` param passes.

A lead not yet confirmed: TASK-43742 found a dispatch-recovery Retry refused before the provider with `mixin_anchor_attempt_conflict` ("Mix-in attempt could not be saved; response was not sent."). The Retry path also gained `freeze_retry_capture` and the mix-in rebuild refusal in #3717/#3844. The node is now a non-strict xfail naming this task, because it also passes sometimes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The refusal that stops the Retry before provider resolution is found with evidence, and called a product defect or a stale test
- [x] #2 It is fixed and the node passes 5 of 5 alone and in its file; the xfail is gone
<!-- AC:END -->

## Implementation Plan

1. Record the press's result and the exception `retry_dispatch_recovery` swallows in the child, in failing and passing runs.
2. Pin the refusal with a deterministic test in `Tests/Chat/test_console_dispatch_recovery.py`, red at the base on an assertion.
3. Fix it where the Retry captures its configuration; drop the xfail; run the node 5 of 5 alone and its file.

## Implementation Notes

**The refusal (product defect).** Recorded in the child on dev 6b4da075a2: in failing runs the press returned "Response recovery failed. Try again or discard.", and the exception `retry_dispatch_recovery` swallows was `RecoveryRequired('console_capture_source_not_ready')` from `_resolve_dispatch_retry_context` -> `resolve_turn_configuration_snapshot` -> `remember_pending_mcp_capture` -> `_source_references`, at the skill trust read (`_ready_attribute(local, "trust_service", ...)`). The Retry was pressed before the mounted Console's skill discovery had built the trust service; when discovery won the race the press reached `resolve_for_send` and passed. A send builds that service first (`publish_cold_skill_trust`, TASK-41507); the recovery Retry did not. It is not the mix-in lead of TASK-43742. The Retry now awaits `publish_cold_skill_trust(self.app)` before its capture, in `_resolve_dispatch_retry_context` (its only caller is the Retry).

**Pin.** `Tests/Chat/test_console_dispatch_recovery.py::test_a_recovery_retry_builds_the_skill_trust_its_capture_reads` (an app with the trust slot registered but not built): red at the base, `assert [None] == ['built']`; green with the fix (the base is the mutation, the fix's only clause).

**A second race in the same node (test synchronisation).** After the fix one run of five failed later, at `region.display is False` after Discard, with the store already settled. Discard's repaint (`_sync_native_console_chat_ui`) joins a sync already in progress: it only sets `_console_sync_requested`, and the running sync re-arms one more worker when it ends (chat_screen.py), which `host.workers.wait_for_complete()` (a snapshot of the workers it was called with) does not wait for. Forced reproduction: marking a sync in progress before Discard left `settled=True display=True requested=True` after the test's waits, and the card went once the re-armed sync ran. The test now waits (bounded, 10 s) for the card to go; its assertions are unchanged.

**Review round 1: two more test races in the same node, both test synchronisation.** Measured at load about 20 after the rebase onto dev bacc7da38f: the node failed 2 of 7 alone, at the first `host.workers.wait_for_complete()` with `WorkerCancelled`, and once more at `discard.disabled is False`.
- A Console sync is an exclusive worker group: a newer sync cancels the running one, and `wait_for_complete` reports that as `WorkerCancelled`. Forced: making every sync slow (`_refresh_active_dictionaries_summary_if_scope_changed` delayed 0.4 s) failed the old wait in 3 of 4 runs and passed the new one 4 of 4. The test waits again until its workers settle (`_workers_settled`); a finished worker leaves the manager.
- A sync that paints the card while the press is in flight drops the click's pending mark, so the press's own release does not re-enable the buttons; the next sync recomposes them, and when that sync is coalesced it runs after the test's waits, with new Button widgets. Forced: a sync during the press plus a coalesced post-press sync re-armed 0.5 s later failed the old assertion and passed the new one. The test waits (bounded) for the repaint and re-queries the recomposed button.

The xfail is gone. With these waits, at load 11-18: the node passed 5 of 5 alone (`-n 2`) and the file 5 of 5 (5 passed each).

Files: `tldw_chatbook/Chat/console_chat_controller.py`, `Tests/Chat/test_console_dispatch_recovery.py`, `Tests/UI/test_console_restored_dispatch_recovery.py`.

