---
id: TASK-40638
title: "Twelve Agents, Chat and Console UI test files hold 99 dev-red nodes and run on no PR lane"
status: To Do
assignee: []
created_date: '2026-11-12 15:21'
labels:
  - follow-up
  - tests
  - console
  - dev-red
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found while reviving PR #3446 (TASK-33620.15.53) on 2026-11-12. Its blast-radius run (every test file that names a module the PR touches) found 104 red nodes. 99 of them are red on origin/dev 4b90eb860b too. Each file's red nodes were rerun in one fresh process per file, twice on a detached dev worktree and twice on the rebased branch, and failed all four times (for `test_console_turn_library_authority.py`, a sample of five; see below). The other five flip between pass and fail on both sides. TASK-40637 tracks them, with three more flaky nodes from the same file. None of these twelve files is listed in `.github/workflows/*.yml` or `scripts/ui_pr_gate_census.txt`, so no PR check has seen them fail.

Failure signatures, per file (dev and branch identical):

- `Tests/Chat/test_console_turn_library_authority.py` (27 of 32): sends refused with "Hooks unavailable; review or disable hooks" (15), `RecoveryRequired: raw_source_selection_changed` (5), pytest-timeout at 300 s (6; the file takes 30 min). On dev, five sampled nodes failed 4/4. The other 22 were not rerun there because of the timeouts.
- `Tests/UI/test_console_hands_free_wiring.py` (41): `save_setting_to_cli_config('console', 'agent_runtime', False)` returns False (20), `RecoveryRequired: raw_source_selection_changed` (20), and one call-shape drift (`('dictation.acoustic_barge_in', None, False)` against the pinned `('dictation.acoustic_barge_in', False)`).
- `Tests/UI/test_console_headless_approval.py` (8): rounds or cards never arm or mount, and `RecoveryRequired: raw_source_selection_changed`.
- `Tests/Performance/test_first_send_warmup_gc_overlap.py` (8): test drift. Its script starts `preimport_first_send_modules(app)` on a thread, but the function now also requires `on_complete`, so the child dies with a `TypeError` and the test reports "actual import not entered".
- `Tests/integration/test_console_agent_marker_anchoring_e2e.py` (3): the submit is refused with "Hooks unavailable".
- `Tests/Chat/test_console_agent_swap.py` (3): a Stop persists the run as `error`, not `cancelled` (2), and `RecoveryRequired: console_capture_source_not_ready` (1).
- `Tests/UI/test_console_code_review_reports.py` (2): the `U review reports` footer key is missing, and a `SimpleNamespace` host lacks `_start_console_attach_reconciliation`.
- `Tests/UI/test_console_dictionary_send_integration.py` (2): `RuntimeError: Original MCP capture source changed.`
- `Tests/UI/test_console_poll_reconciliation.py` (2): "Pending demand reached neither original full-replay owner".
- `Tests/Tools/test_admitted_root_consumer_census.py` (1): new unpinned `.root` reads in `Agents/local_tool_dispatch.py`, `Agents/ordinary_tree.py`, `Agents/workflow_task_scope.py` and `Chat/console_provider_composition.py`.
- `Tests/Agents/test_code_review_boundary_ledger.py::test_v24_upgrade_and_reopen_preserve_ordinary_history` (1): `sqlite3.DatabaseError: unsupported legacy workflow schema`. Removed in TASK-44744 (2026-12-07): it faked v24 by stripping v25 from a v31 database; `Tests/DB/test_workflow_runs_migration.py::test_v24_upgrade_reopen_and_repeat_preserves_history` covers the upgrade from a real v24 catalog.
- `Tests/Agents/test_agent_service_review_containment.py::test_failed_spawn_returns_its_slot_only_when_no_child_ran[after_return-True-1]` (1): the scripted `ExecutionOwner.finish_root` failure never raises.

Some of these may be real product regressions rather than test drift. For example, the Stop that persists `error`, the missing footer key and the census's new root reads all describe behaviour.

2026-11-18, from TASK-36950.2's A/B (2026-11-15, base and head alike): chunk 2, which held `test_console_turn_library_authority.py`, hung at `-n 4` on both sides (workers died, then went idle). Run alone on each side, the file was stopped by a 900 s watchdog at identical progress, as was `test_console_ordinary_tree.py` (TASK-41028).

2026-11-29, from TASK-41058: the eight `Tests/UI/test_console_headless_approval.py` nodes are done there, all test drift. Under the per-test profile the file's eight nodes are red every time on dev 3b7af8cd64 (four serial runs, which fail 8, 15, 13 and 17 nodes; the rest of each run are the flaky nodes). Five stopped only at `RecoveryRequired: raw_source_selection_changed` and pass with the `bootstrap_profile` marker the file now carries: `test_a_headless_round_announces_through_the_app_not_the_screen`, `test_unified_router_never_invokes_legacy_type_setters`, `test_a_round_armed_with_a_view_attached_does_not_double_announce`, `test_attaching_a_view_mounts_a_round_armed_while_detached` and `test_two_headless_rounds_each_mount_in_turn`. Two pinned the Console lifecycle from before fed0b7257a (TASK-31520): `test_a_headless_risk_tagged_round_toasts_app_wide_and_is_resolvable` and `test_widget_promotion_and_navigation_gate_exact_answerable_head`. `test_a_wake_delivery_cannot_resolve_a_pending_headless_round` drifted from a102776f0d, which made the runtime read a saved conversation's archive state before a turn; its app stand-in had no conversation service. The file still runs on no PR lane (criterion 3).

<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each of the 99 nodes is classified as test drift (naming the commit that drifted it) or a product defect (fixed with a test that was red first), and passes on dev
- [ ] #2 Every node classified as a product defect has its own task or fix commit named in this task
- [ ] #3 Each of the twelve files runs on a PR lane, or this task records why it should not
<!-- AC:END -->
