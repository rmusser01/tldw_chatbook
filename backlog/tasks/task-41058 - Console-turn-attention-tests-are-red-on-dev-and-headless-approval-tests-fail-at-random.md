---
id: TASK-41058
title: "Console turn-attention tests are red on dev, and headless-approval tests fail at random"
status: In Progress
assignee: ['@claude']
created_date: 2026-11-15 02:03
updated_date: '2026-11-29 19:43'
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
- [ ] #2 test_console_headless_approval.py passes 3 of 3 runs at `-n 4`; each test that failed has a named cause in the task notes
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
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Status: AC#1 done, AC#2 held.** The file's nodes are fixed, but one test still exposes an app crash that is a product defect (below). It is reported, not fixed, by this batch's ruling; the criterion stays unticked until it is.

**AC#1: the harness changed, not the product.** 65baec2751 (TASK-41634) added `_current_console_conversation_id`, a read that a699492c7b (TASK-33620.15.3) added to the sync, and `sync_unproven_cleanup` to the `SimpleNamespace` stand-in. The three nodes give 3 passed here. With that one stand-in line removed they give 3 failed with this task's `AttributeError`. 527296c14b laned the file, so "neither file runs on a PR lane" no longer holds for it.

**AC#2, base (dev 3b7af8cd64).** Plain serial: 8 failed, 53 passed. Plain `-n 4`: 13 failed. With the `bootstrap_profile` marker, serial: 3 failed, 58 passed; `-n 4`: 7 failed, 54 passed (load 17). Every node that failed, and its cause:

- **Profile (5 nodes, all test setup).** `test_a_headless_round_announces_through_the_app_not_the_screen`, `test_unified_router_never_invokes_legacy_type_setters`, `test_a_round_armed_with_a_view_attached_does_not_double_announce`, `test_attaching_a_view_mounts_a_round_armed_while_detached` and `test_two_headless_rounds_each_mount_in_turn`: the arming worker died at `RecoveryRequired: raw_source_selection_changed`. The file now carries `bootstrap_profile`, as the laned real-app files do.
- **`test_a_headless_risk_tagged_round_toasts_app_wide_and_is_resolvable`.** Pinned the lifecycle from before fed0b7257a (TASK-31520): an unmounted Console, a `None` card hook and a fresh screen on return. Now: leaving leaves no answerable view, the hidden Console mounts no card and holds no answerable head, returning resumes the same screen and mounts the card, and answering leaves no round, head or marker behind.
- **`test_widget_promotion_and_navigation_gate_exact_answerable_head`.** Same commit: `successor is not chat`. Now the same screen, the same head answerable again, with the 58 s that were left.
- **`test_a_wake_delivery_cannot_resolve_a_pending_headless_round`.** Not the lifecycle. a102776f0d made the runtime read a saved conversation's archive state from its own app before any turn; this test's app had no conversation service, so every wake ended in a `RuntimeError` and never reached the gateway. The service is now given, the wait covers the whole wake turn, and the rig is closed as its own file closes it (the runs DB was left open).
- **Asserted too early (`-n 4` only).** A worker registers its round first, then publishes the payload, then projects or announces it. These nodes asserted the later writes right after the first, and now wait for what they assert: `test_reprojection_never_renders_an_exhausted_head` (six), `test_late_projection_failure_cannot_resurrect_terminal_announcement` (three) and `test_hidden_announcer_rejects_session_type_and_id_mismatch` for the answerable head; `test_background_decision_updates_runtime_attention_until_resolution` for the published attention; `test_each_hidden_decision_id_emits_one_sanitized_notice`, `test_two_rapid_background_rounds_announce_exact_ids_without_legacy_park` and `test_mixed_background_rounds_announce_individually_and_cleanup_exactly` for the announcement markers. `test_two_headless_rounds_each_mount_in_turn` and `test_mixed_rounds_project_only_one_stable_fifo_head` had the same shape and wait the same way; the second also armed its script round before its install round was published, which decides FIFO order. The two rapid rounds are now told apart by tool, since either may arm first. No sleep and no wider timeout.

**Negative controls**, each a temporary source edit, reverted; every one failed:

- toast test: a hidden Console counted as answerable; the notice not delivered; nothing projected on return (one edit in each of two layers: either alone is caught by the other layer);
- head test: leaving kept the head answerable; clearing the claim skipped;
- wake test: the wake approved the pending round;
- liveness check off (late projection, hidden announcer); marker never forgotten, and marker set without a notice (the three announcement nodes, two headless rounds); re-announcement delivered (each hidden); attention never refreshed; a rendered head never answerable (reprojection, late projection, hidden announcer); the pre-pause snapshot rendered (reprojection); newest round as head (two headless rounds, mixed FIFO); a typed card never answerable (mixed FIFO).

**Runs after the fix, `-n 4`, with the one-minute load:** 61 passed (26.8), 61 passed (26.0), **1 failed** (23.8), 61 passed (20.1), 61 passed (19.2), 61 passed (18.5). Five of six, so not 3 of 3 from the first run.

**The failure left is a product defect, not changed here.** Run 3: the toast test's app exited with `NoMatches: No nodes match '#console-inspector-section-agent-fleet-view-all'`, and the navigation then never reached Library. `ConsoleInspectorSection._reveal_expanded_section` (827b622638) runs after a refresh and looks up the section's "View all" tail without the `NoMatches` guard its siblings have. When the section opens in the same moment as its rows change shape, the lookup lands in the recompose's remove-then-mount gap and the app exits. `open_fleet_section_for_rows` opens the Console's Sub-agents section with its first rows, which is that moment. A probe (open, then a row change, in one tick) raises it on this branch and on dev 3b7af8cd64. A user sees the app exit when a sub-agent's rows first appear.

**Files.** `Tests/UI/test_console_headless_approval.py`; dated notes on TASK-40637 and TASK-40638.
<!-- SECTION:NOTES:END -->
