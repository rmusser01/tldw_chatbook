---
id: TASK-46509
title: Console native pause probe tests are red on dev; their seams helper never landed
status: Done
assignee: []
created_date: '2026-12-12 22:15'
labels:
  - dev-red
  - performance
  - console
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/Performance/test_console_native_pause_probe.py` fails 7 of its 8 nodes on dev 02768d14b8. Since 077e5bfa09 (2026-10-31), the file imports `Tests.Performance.console_native_pause_seams.PassivePauseProbeSeams`. That module exists only on `claude/console-send-admission-cost`, the branch of the closed PR #3049, so it never reached dev. Any PR whose affected-test selection picks the file goes red on it; #4166's CI did (reported by another session).

Copying the helper over from that branch (550 lines, written 2026-10-05) is not enough. With it on dev, 4 of 8 still fail:
- `test_native_console_pause_probe`
- `test_cache_observer_preserves_checked_display_for_real_import_orders[early]`
- `test_cache_observer_preserves_checked_display_for_real_import_orders[late]`
- `test_passive_probe_preserves_actual_stock_sensitive_bundle`

The helper probes Console's native seams as they were in October, so it and the probe have both drifted from the product since.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Every node of `Tests/Performance/test_console_native_pause_probe.py` passes on dev, with the seams it needs committed beside it
- [x] #2 Each probe still fails when the Console pause behaviour it measures regresses (a negative control per probe)
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Land the seams helper from the closed PR #3049's branch (bdff2a2d95) beside the probe, adapted to today's product.
2. For each probe still red with the helper in place, find the commit that changed the seam it targets, then re-point it (deliberate redesign) or fix the product (regression).
3. Give every probe a negative control; get an independent review.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Delivered in PR #4185 (branch `arch/bl-pause-probe`). Commits are named by subject, because the merge queue rebases them.

- **"land the pause-probe seams and re-point drifted probes".** Adds `Tests/Performance/console_native_pause_seams.py`, the helper from bdff2a2d95 adapted to dev. Nothing in the product changes. Three probes are re-pointed, each to a deliberate redesign:
  - **Native Send probe.** TASK-43480 (ADR-125 amendment, 0e817883a8) replaced the per-connect helper with one shared helper. The probe now pins the shared route the app runs, via the switch ADR-125 names.
  - **Checked-display probe (both import orders).** `ChatScreen._run_console_config_sync` moved out (96f81b57e4). The probe now calls `run_console_presentation_sync`. The assertions are unchanged.
  - **Sensitive-path probe.** The stock-bundle route it targeted (7f0b51a172, TASK-34563.18) never landed on dev. The probe now observes dev's memo seam `sensitive_paths._raw_inputs`. The node is renamed `test_passive_probe_preserves_actual_sensitive_path_inputs`.
- **"budget real helper launches and preparations per Send" (review round 1).**
  - Launches are counted from `subprocess.Popen` audit events for the helper entry. This covers retries and every route.
  - There is a per-Send budget of 90 preparations: about twice the 26–44 measured with the shared helper.
  - The wall-clock diagnostic pins and retires the shared helper the same way.
  - Retire is asserted as the `shared` fixture does.
  - The sensitive rebuild is observed in its own phase.
  - New node `test_passive_probe_counts_actual_helper_launches`.
- **"guard the admission and Windows native-open labels too".**
  - Every label a budget reads is defined once, and startup must record it, so a stale label cannot sum to 0.
  - It also drops `_Native._token_sid` from the Windows selection. That name never existed on dev, and it would have raised on Windows before anything was measured.
- **"second review of the pause-probe fixes".** It accepts a retried launch, checks the admission label on any thread, drops the memo lower bound, and switches sharing off before retire.

**Negative controls:** every probe went red under a product or observer mutation, restored afterwards and blob-checked. The table is in PR #4185.

**Runs:**
- The probe file passes 9/9 serially, in 3+ runs; the probe plus the wall-clock file pass 10/10.
- The dev smoke selection passes 64/64.

**Review:** an independent Opus review ran 3 rounds:
- Round 1: 2 Minor, 5 nits.
- Round 2: 3 Minor, 2 nits.
- Round 3: clean.

**Rebase onto dev ea7c6ad61f (2026-12-22).**
- On the rebased head, the probe plus wall-clock run went 9/10 at load average about 80. `test_native_console_pause_probe` raised `RuntimeError: dictionary changed size during iteration` in `count()`.
- The observer's writers add rows under `self.lock` from worker threads, but `count()` read `self.rows` without it while the send budgets were checked. `count()` now copies the rows under the lock. The report builder already held the lock.
- After the fix the probe file passes 9/9.
- Review round 4 (on the rebased head): no Important findings. Fixed all of the rest:
  - `test_passive_probe_counts_original_finite_storage_acquisition` had its own unlocked `rows` reader; it now calls `Observation.count`.
  - The seams' `receipt()` now reads the gaps under the seams lock, because a callback still running on a worker after `stop()` can add one.
  - The seams' `posture` cache outcome could never fire. Since 2026-10-06 (TASK-33620.15) `_settings_cache_hit` checks the posture through `_posture_unchanged`, and since 2026-11-21 through `profile_paths.posture_holds`, so `_config_file_posture` is never its direct child. The dead branch, its metadata fields and `_posture_differences` are deleted, and a posture miss is reported as `unobserved_or_raced`, as it already was in practice. Nothing asserts on these diagnostics.
  - After these fixes the probe plus wall-clock files pass 10/10.
- Review round 5: no Important or Minor findings. The three nits are fixed: the posture date and call chain in these notes and the comment, and a dead `hit_code` guard (its only caller already selects `_settings_cache_hit`).

**Filed:** TASK-46513, the first Send imports `Canvas.native_authority` on the UI loop. One run at load 33–38 measured a 1.12 s stall.
<!-- SECTION:NOTES:END -->
