---
id: TASK-42605
title: "Claims held until restart without an unproven owner cleanup still say retry, and a queued snapshot waits behind one forever"
status: Done
assignee:
- '@claude'
created_date: '2026-11-25 17:59'
updated_date: '2026-12-06 08:24'
labels:
- follow-up
- workspaces
priority: high
references:
- tldw_chatbook/Workspaces/worktree_activity.py
- tldw_chatbook/Workspaces/change_review_ownership.py
- tldw_chatbook/Workspaces/change_review_finalization.py
- tldw_chatbook/Agents/ordinary_tree.py
- tldw_chatbook/Agents/legacy_hook_ownership.py
- backlog/decisions/134-fleet-admission-and-automatic-work-budgets.md
dependencies:
- TASK-41950
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the third review of PR #3776 (TASK-41950, 2026-11-25). Checked on branch `fu3/41950-retained-init-claim` (base dev 2959b48314). Paths are under `tldw_chatbook/`.

**Why.** TASK-41950 gives a Send, a tool's widening and a Change Review initialization the restart message when a conflicting claim has a member whose owner's cleanup is unproven (`WorktreeActivity.restart_refusal`). That is not every claim held until restart. `WorktreeActivity._retire_if_settled` (`Workspaces/worktree_activity.py`, the `member.drained is True and member.durable` check) also needs each member's durable settlement. Known production paths that leave a claim held without an unproven owner cleanup include:

- (a) `_SnapshotTicket.returned` settles `durable=False` once and retires, when the write failed and there is no workflow wave (`Workspaces/change_review_ownership.py:300-303`). The producer is the UNRESOLVED handoff in `Workspaces/change_review_finalization.py:1136-1141`.
- (b) `OrdinaryTurn.host_returned` records the turn's member non-durable (`member.durable = proven`, `Agents/ordinary_tree.py:893-929`). This happens when the run-row read mismatches or raises. It also happens when the row started but capture failed or no terminal was recorded, because `proven = not member.row_started` is then never upgraded. `_retire_scratch` (`Agents/ordinary_tree.py:~750-775`) settles the turn's claim only when every member is durable, so that registry member is never settled at all.
- (d) A legacy hook event outside an ordinary tree takes its own opaque claim (`Agents/legacy_hook_ownership.py:238-255` on dev b534feabd3).
  - When its required write fails, `_EventCustody.host_done(required_write_ok=False)` sets `failed_write` (`:281-285`). The failure arrives through `Chat/console_native_commit.py:890` (`prompt_handed_off(required_write_ok=False)`), then `Agents/run_hooks.py:124-127`, then `:98-105` or `:84`.
  - `_reconcile_active` then never releases a target (`:321`) and never settles (`:332`), so `claim.settle` and `owner.finish_root` (`:337-338`) never run. The owner's cleanup is not marked unproven either, so the claim is held until restart with the busy message.
  - PR #3778 (TASK-41943, armed) changes `legacy_hook_ownership.py`, so re-check these line numbers after it lands.

Those claims are held until restart, yet a Send they refuse still says "Workspace activity is busy; retry after it finishes." The registry cannot tell a member that is not yet durable from one that never will be, so the fix needs a recorded "will never be durable" state, not a one-line predicate change.

- (c) Also: `_SnapshotSource._admit_owned`'s `_snapshot_prelaunch` refusal returns `(None, "activity")` (`Workspaces/change_review_ownership.py:216-218`). The snapshot queue then waits for an activity release. When the refusing claim is held until restart, that release never comes.
<!-- SECTION:DESCRIPTION:END -->

## Implementation Plan

1. Record "never durable" on `_OwnerState` (set by `settle(durable=False)`, final) in `Workspaces/worktree_activity.py`; `restart_refusal` reports it like an unproven cleanup.
2. Producers: ordinary turn `host_returned` settles a non-durable member false; legacy hook `host_done(required_write_ok=False)` settles its own claim false. The snapshot ticket already did.
3. `_SnapshotSource._admit_owned` raises the restart refusal; the coordinator ends the wait as unadmitted with restart wording.

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A Send refused by a claim whose member was settled non-durable after a failed snapshot write (no workflow wave) tells the user that a restart clears it; a test that is red on the current code pins it
- [x] #2 A Send refused by an ordinary turn's claim whose run-row durability check failed, or whose started row captured no terminal, tells the user that a restart clears it; a test that is red on the current code pins it
- [x] #3 A Change Review snapshot refused by a claim held until restart reports that a restart is needed instead of waiting for a release; a test that is red on the current code pins it
- [x] #4 A Send refused by a legacy hook event's claim whose required write failed (outside an ordinary tree) tells the user that a restart clears it; a test that is red on the current code pins it
- [x] #5 A claim whose members have not yet settled keeps the "busy; retry" message (control test)
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**2026-12-06 (round 32, claims stream).** `settle(durable=False)` now records a final "will never be durable" state (`_OwnerState.never_durable`); `WorktreeActivity.restart_refusal` returns `CleanupUnprovenRefused` for a conflicting claim with such a member (the existing TASK-41950 copy is reused; no new Send wording). Producers: `OrdinaryTurn.host_returned` (covers run-row mismatch, no terminal and `write_failed`; `required_write_failed` leaves settling to it), `_EventCustody.host_done(required_write_ok=False)` for a claim-owning event, and the existing snapshot ticket (AC#1). AC#3: `_admit_owned` raises the refusal; `_admit_pending` ends the wait as unadmitted and the skipped-review reason says restart. AC#5 control: an unsettled claim keeps "busy; retry" and the snapshot keeps waiting on "activity", then proceeds on release.

Evidence (red at base, green after): `test_worktree_activity.py::test_claim_settled_non_durable_says_restart_and_unsettled_says_busy` (AC#1/#5), `test_native_change_review_ownership.py::test_snapshot_refused_by_a_claim_held_until_restart_says_restart` (AC#3), `::test_snapshot_behind_an_unsettled_claim_keeps_waiting_for_activity` (AC#5, green at base by design), `test_native_legacy_hook_handoff.py::test_failed_required_native_commit_never_settles_hook_as_empty_obligation` (AC#2, copy changed busy to restart) and `::test_failed_write_event_outside_a_turn_disposes_with_its_claim_retained` (AC#4, now sends a later message). Mutations each turn a test red: dropping the `never` clause in `restart_refusal`, the settle in `host_returned`, the settle in `host_done`, the raise in `_admit_owned`. The run-row-mismatch variant of AC#2 shares the `host_returned` path; it has no separate test. Docs: `Docs/User_Guide/console/agent-runs-and-tools.md`.

**2026-11-29: priority raised to high (owner decision on TASK-33620.1.18.1.7).** TASK-33620.1.18.1.7 (Option A) makes a Console runtime dispose after a failed required native commit with a run hook. The failed event's tool slot returns, while its claim stays held until restart. Its restart copy now depends on AC #2 and AC #4 here; until those land, later sends say "Workspace activity is busy; retry after it finishes." even though only a restart clears the claim.
- Inside an ordinary turn (AC #2), the turn's member is now marked non-durable by the failed write (`OrdinaryTurn.required_write_failed`, `_Member.write_failed` in `Agents/ordinary_tree.py`), not only by a failed run-row check or a missing terminal. AC #2's restart copy must cover that member too. The turn's owner drains proven, so `restart_refusal`'s unproven-owner check does not see it.
- Outside an ordinary turn (AC #4, case (d)), the event's tool operation now finishes, but its owner's root never finishes and its OPAQUE claim never settles.
- Pinned today by `Tests/Chat/test_native_legacy_hook_handoff.py`: `test_failed_required_native_commit_never_settles_hook_as_empty_obligation` (a later Send gets the busy copy) and `test_failed_write_event_outside_a_turn_disposes_with_its_claim_retained`.

**Fix round 1 (2026-12-06).**
- Covering run: the 51 test files that import the changed modules, `-n 2`. Base reds (82 node ids, mostly workflow, scheduling and archive-recovery files) were compared by id against plain dev 69c2bc04d5. Flakes that failed once at the head and passed on rerun: `test_workflow_task_scope.py::test_native_mkdir_guidance_is_protected_on_directory_revisit[*]` (3), `test_change_turn_tracking.py::test_third_turn_starts_while_second_review_finalization_is_held`, `test_native_change_review_git.py::test_real_native_git_pins_helpers_preserves_ignore_and_historical_bytes`, `test_console_workflow_scheduling.py::test_original_planning_notification_error_after_return_preserves_disposition[notify-error]`. Real regressions: two `test_console_agent_storage_sources.py` nodes (see next point), fixed.
- `_refused_source_turn` now builds its `_Member` with a real-shaped `settlement` (production always sets one); `host_returned` now calls it.
- AC#2 variants now tested: `test_unproven_run_row_makes_the_turns_claim_say_restart[row-mismatch|row-read-raises|started-row-no-terminal]` plus the control `test_member_with_no_started_row_keeps_the_busy_copy`. Red under the mutation `undurable = member.write_failed` (3 failed).
- Restart copy is neutral now (no cause named): "Workspace activity is held until Chatbook restarts; restart Chatbook to clear it." at the Send, tool-widening, snapshot-skip, Settings and initialization sites.
- `restart_refusal` no longer has the `not m.durable` clause, so a later `settle(True)` does not lift the report while the claim lives (`test_a_non_durable_settlement_is_not_lifted_by_a_later_durable_one`, red with the clause back). Making False truly final in `_settle` was tried and reverted: `test_release_needs_positive_drain_and_durable_settlement` and `test_parent_settlement_cannot_substitute_for_drained_child_journal` pin False-then-True retiring a claim. No production path settles False then True; owner may decide whether to make it final and rewrite those pins.
- `_admit_pending` restart branch mutation (generic error instead of `_RESTART_ADMISSION_ERROR`) turns `test_snapshot_refused_by_a_claim_held_until_restart_says_restart` red.
- Follow-ups: TASK-45304 (lane the three test files), TASK-45305 (two dev reds; no earlier task named either node).
<!-- SECTION:NOTES:END -->
