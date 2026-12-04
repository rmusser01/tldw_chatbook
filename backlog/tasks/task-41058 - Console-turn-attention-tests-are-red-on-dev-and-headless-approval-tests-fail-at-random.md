---
id: TASK-41058
title: "Console turn-attention tests are red on dev, and headless-approval tests fail at random"
status: Done
assignee: ['@claude']
created_date: 2026-11-15 02:03
updated_date: '2026-11-29 21:40'
labels:
- follow-up
- architecture-review-2026-10-25
- tests
- console
priority: low
references:
- Tests/UI/test_console_turn_attention.py
- Tests/UI/test_console_headless_approval.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On dev ecad404bd4 (2026-11-15), under the bootstrap profile at `-n 4`, two Console attention test files fail:
- **`Tests/UI/test_console_turn_attention.py`** fails three tests every run, with "'types.SimpleNamespace' object has no attribute '_current_console_conversation_id'": `test_successful_full_row_refresh_acknowledges_after_exact_mount`, `test_outgoing_refresh_cannot_ack_after_successor_claims_runtime` and `test_failed_full_row_refresh_acknowledges_nothing`. A code path reads `_current_console_conversation_id` from the harness's `SimpleNamespace` stand-in, which does not define it. TASK-36947.5's review saw the same failures on 2026-11-06.
- **`Tests/UI/test_console_headless_approval.py`** failed five tests in this run, among them `test_two_headless_rounds_each_mount_in_turn` and `test_a_wake_delivery_cannot_resolve_a_pending_headless_round`. The failing set changes from run to run on both sides of every Phase 3 comparison, as TASK-36947.4's review rounds and TASK-34100.5 recorded.

A suite that is always partly red cannot show which approval regression is new. Neither file runs on a PR lane.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The three turn-attention tests pass on dev; the task notes say whether the harness or the product changed
- [x] #2 test_console_headless_approval.py passes 3 of 3 runs at `-n 4`; each test that failed has a named cause in the task notes
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. AC#1: verify on this base that the three turn-attention tests pass and that 65baec2751 (TASK-41634) changed the harness, not the product; write the note.
2. AC#2, `Tests/UI/test_console_headless_approval.py` only. Record the base: plain and under the lane's profile marker, at `-n 4` and serially, with the load.
3. Give the file the profile marker the lanes use for real-app mounts (`bootstrap_profile`); without it the real-app nodes stop at `RecoveryRequired: raw_source_selection_changed`.
4. The three nodes red in every run: find the commit each drifted from, and keep what each protects under the current lifecycle. One at a time, each with a source edit that makes it fail.
   - the app-wide toast: no answerable view and no card while away, and the card on return;
   - the exact answerable head across promotion and navigation;
   - a wake delivery that cannot resolve a pending round.
5. The nodes that flip under load: wait on the state each asserts (the announcement marker, the answerable head, the attention projection) instead of the round's registration, which the same thread writes first. No sleep, no wider timeout. Report a product defect before fixing one.
6. Three runs at `-n 4`, load beside each. Dated notes on TASK-40637 and TASK-40638 naming the nodes done here.
7. Round 1b (ruling: fix the Inspector section crash here). Red first in `Tests/UI/test_console_inspector_section.py` (the widget's own file, whole-file in the UI census): the section opens in the same tick as its rows change shape, with the rebuild held in its gap. Guard `_reveal_expanded_section`, and re-arm it after the rebuild if the guard alone leaves the section out of view. Then rerun the headless-approval file 3 times at `-n 4`.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**AC#1: the harness changed, not the product.** 65baec2751 (TASK-41634) added `_current_console_conversation_id`, a read that a699492c7b (TASK-33620.15.3) added to the sync, and `sync_unproven_cleanup` to the `SimpleNamespace` stand-in. The three nodes give 3 passed here. With that one stand-in line removed they give 3 failed with this task's `AttributeError`. 527296c14b laned the file, so "neither file runs on a PR lane" no longer holds for it.

**AC#2, base (dev 3b7af8cd64).** Plain serial, four runs: 8, 15, 13 and 17 failed of 61 (load 80, 19, 17, 18; the review's own run gave 12). The same eight fail in every one; the rest flip. Plain `-n 4`: 13 failed. With the `bootstrap_profile` marker, serial: 3 failed, 58 passed (twice, the second by the review); `-n 4`: 7 failed, 54 passed (load 17). Every node that failed, and its cause:

- **Profile (5 nodes, all test setup).** `test_a_headless_round_announces_through_the_app_not_the_screen`, `test_unified_router_never_invokes_legacy_type_setters`, `test_a_round_armed_with_a_view_attached_does_not_double_announce`, `test_attaching_a_view_mounts_a_round_armed_while_detached` and `test_two_headless_rounds_each_mount_in_turn`: the arming worker died at `RecoveryRequired: raw_source_selection_changed`. The file now carries `bootstrap_profile`, as the laned real-app files do.
- **`test_a_headless_risk_tagged_round_toasts_app_wide_and_is_resolvable`.** Pinned the lifecycle from before fed0b7257a (TASK-31520): an unmounted Console, a `None` card hook and a fresh screen on return. Now: leaving leaves no answerable view, the hidden Console mounts no card and holds no answerable head, returning resumes the same screen and mounts the card, and answering leaves no round, head or marker behind.
- **`test_widget_promotion_and_navigation_gate_exact_answerable_head`.** Same commit: `successor is not chat`. Now the same screen, the same head answerable again, with the 58 s that were left.
- **`test_a_wake_delivery_cannot_resolve_a_pending_headless_round`.** Not the lifecycle. a102776f0d made the runtime read a saved conversation's archive state from its own app before any turn; this test's app had no conversation service, so every wake ended in a `RuntimeError` and never reached the gateway. The service is now given, the wait covers the whole wake turn, and the rig is closed as its own file closes it (the runs DB was left open).
- **Asserted too early (flips from run to run, serial or `-n 4`, with the machine's load).** A worker registers its round first, then publishes the payload, then projects or announces it. These nodes asserted the later writes right after the first, and now wait for what they assert: `test_reprojection_never_renders_an_exhausted_head` (six), `test_late_projection_failure_cannot_resurrect_terminal_announcement` (three) and `test_hidden_announcer_rejects_session_type_and_id_mismatch` for the answerable head; `test_background_decision_updates_runtime_attention_until_resolution` for the published attention; `test_each_hidden_decision_id_emits_one_sanitized_notice`, `test_two_rapid_background_rounds_announce_exact_ids_without_legacy_park` and `test_mixed_background_rounds_announce_individually_and_cleanup_exactly` for the announcement markers. `test_two_headless_rounds_each_mount_in_turn` and `test_mixed_rounds_project_only_one_stable_fifo_head` had the same shape and wait the same way; the second also armed its script round before its install round was published, which decides FIFO order. The two rapid rounds are now told apart by tool, since either may arm first. No sleep and no wider timeout.

**Negative controls**, each a temporary source edit, reverted; every one failed:

- toast test: a hidden Console counted as answerable; the notice not delivered; nothing projected on return (one edit in each of two layers: either alone is caught by the other layer);
- head test: leaving kept the head answerable; clearing the claim skipped;
- wake test: the wake approved the pending round;
- liveness check off (late projection, hidden announcer); marker never forgotten, and marker set without a notice (the three announcement nodes, two headless rounds); re-announcement delivered (each hidden); attention never refreshed; a rendered head never answerable (reprojection, late projection, hidden announcer); the pre-pause snapshot rendered (reprojection); newest round as head (two headless rounds, mixed FIFO); a typed card never answerable (mixed FIFO).

**Runs of the first version, `-n 4`, with the one-minute load:** 61 passed (26.8), 61 passed (26.0), **1 failed** (23.8), 61 passed (20.1), 61 passed (19.2), 61 passed (18.5). The failure was a product defect:

- **The Inspector section's reveal raised outside any handler.** The toast test's app ended with `NoMatches: No nodes match '#console-inspector-section-agent-fleet-view-all'`, and the navigation never reached Library. That exit is headless `run_test`'s. In a terminal `TldwCli._handle_exception` keeps the app running: measured in the real app on the base with that switch as a terminal has it, the screen stayed, an error toast said "Something went wrong in _reveal_expanded_section — the app kept running", the section was not scrolled into view, and an after-refresh callback queued behind the reveal in the same batch did not run. `ConsoleInspectorSection._reveal_expanded_section` (827b622638) runs after a refresh and read the section's "View all" tail unguarded. A row change that rebuilds the section in the same tick as it opens puts that read between the rebuild's remove and its mount. `open_fleet_section_for_rows` opens the Console's Sub-agents section with its first rows.
- **Fixed here, by ruling.** The read is guarded as its siblings are. While a rebuild is in flight (`recompose_in_flight`, which `RecomposeCaptureGuard` already keeps) a missing tail queues the reveal again through the section's own queue, which runs after the rebuild. A guard alone leaves the opened section below the fold: the new test fails on it ("the opened section was never scrolled into view"). It is the only after-refresh callback in the file.
- **A rebuild that fails ends the wait** (review I1). Re-queueing on any missing tail never stopped when a rebuild raised after its remove: 135,687 reveals in about 20 s in `test_a_rebuild_that_fails_after_its_remove_ends_the_waiting_reveal`, which is red on that version and gives exactly two here.
- **Red first:** `Tests/UI/test_console_inspector_section.py::test_opening_while_the_rows_change_shape_still_reveals_the_tail` (whole-file in the UI census), "the reveal read the tail mid-rebuild". It holds the rebuild in its gap, so the interleaving is the same every run.
- **Probe, real scheduling, before and after:** opening, then a row change 0 to 13 event-loop turns later, raised `NoMatches` one or two turns in on dev 3b7af8cd64 and here; none after the fix. Removing the section 0 to 7 turns later leaves one reveal and no retry. A row change that comes after the reveal has run still does not move the reading position, as the section's docstring says.

**Then one more named cause.** With the section fixed, the file gave 3 of 3 (14.9, 15.5, 15.4) and then 1 of 3: twice "answering the card never resolved the headless round". The test pressed Approve while it was still disabled; the card enables its decisions only when the round's facts have laid out (a41da77591, by design), and it enabled a moment later. The test now waits for that with `_until_actionable`, the helper `test_console_mcp_approval.py` uses.

**AC#2, `-n 4`, with the one-minute load:** 61 passed six times in a row (10.6, 12.1, 11.4, 10.7, 10.7, 11.4), and on the final code after review fix round 1 61 passed three times (45.2, 36.4, 34.0).

**Files.** `Tests/UI/test_console_headless_approval.py`, `tldw_chatbook/Widgets/Console/console_inspector_section.py`, `Tests/UI/test_console_inspector_section.py`; dated notes on TASK-40637 and TASK-40638.
<!-- SECTION:NOTES:END -->
