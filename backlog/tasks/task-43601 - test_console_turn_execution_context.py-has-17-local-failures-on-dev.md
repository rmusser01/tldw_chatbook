---
id: TASK-43601
title: test_console_turn_execution_context.py has 17 local failures on dev
status: Done
assignee:
  - '@claude'
created_date: '2026-12-01 04:18'
updated_date: '2026-12-25 23:40'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - tests
priority: medium
references:
  - Tests/Chat/test_console_turn_execution_context.py
  - Tests/Chat/test_console_received_custody.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by TASK-36947.4.1 (slice 1 of TASK-36947.4). `Tests/Chat/test_console_turn_execution_context.py` has 17 failing tests on dev cad3453e54 itself, run locally (`-n 4 --dist loadfile`, scratch profile). The same 17 fail on the TASK-36947.4.1 branch, which changes no production file. The file carries `pytestmark = pytest.mark.bootstrap_profile` (`:75`), so the local RecoveryRequired trap does not apply to it. The failures fall into five groups, which add up to 17:
- **2 fail with `AttributeError: 'NoneType' object has no attribute 'activate'`**, raised inside the custody task (`tldw_chatbook/Chat/console_runtime.py:3374`):
  - `test_manual_runtime_custody_reaches_the_existing_agent_bridge_once`;
  - `test_accepted_writable_selection_forwards_exact_live_worktree_authority`.
- **6 fail with `... object has no attribute 'store'`**:
  - `_EvidenceCustodyController`: `test_runtime_custody_releases_only_its_exact_durable_staged_evidence` and `test_runtime_custody_leaves_evidence_staged_before_durable_acceptance`;
  - `_CustodyController`: `test_pre_durable_custody_failures_keep_ordered_turn_keyed_recoveries`, `test_recovery_refuses_to_merge_an_ambiguous_live_draft_and_keeps_suffix`, and `test_recovery_restores_exact_objects_before_later_attachment_suffix[]` and `[captured draft]`.
- **6 parameters of `test_runtime_created_controller_captures_owning_workspace_policy`** (`[False-queue]`, `[False-edit]`, `[False-fleet_wake]`, `[True-queue]`, `[True-edit]`, `[True-fleet_wake]`) assert `() == ('<tmp>/approved',)`.
- **1:** `test_runtime_custody_transfers_exact_attachments_and_frozen_inputs` finds pending attachments where it expects none.
- **2 hit the 300 s pytest-timeout:** `test_durable_acceptance_survives_cancellation_for_terminal_callback` and `test_runtime_custody_does_not_release_newer_evidence_staged_during_capture`.

**Added 2026-12-25.** Three more reds of the same kind, in a neighbouring file, are part of this task: `Tests/Chat/test_console_received_custody.py::test_existing_custom_submit_shape_observes_exact_task_claim_and_no_stale_fallback[promote|seal|release]` stop with `TypeError: submit() got an unexpected keyword argument 'reasoning_prefill_custody'` (the call is in `tldw_chatbook/Chat/console_received_dispatch.py`). All 20 fail on dev 4588596edd and 03ada2ae09.

**CI.** No PR lane on dev runs the file: no job in `.github/workflows/derived-artifacts.yml` names it, and the census does not list it. It does run in `test.yml`'s "Core Tests (all but UI)" job (`pytest Tests --ignore=Tests/UI`, sharded). That workflow is a `workflow_call` target, called:
- by `publish-pypi.yml` on every push to main. The last such run, 44549304009 at main 28391c524c on 2026-11-19, failed in the core shards;
- by `release-qualification.yml`, which `derived-artifacts.yml`'s `release-qualification` job calls on PRs into main and on release dispatches.

Those shards run with `--maxfail=1`, so a shard stops at its first failure. Whether these 17 fail in CI is therefore unknown; they are not unrun.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each of the 20 failures is attributed to a cause on current dev (a stale test double, a moved seam, or a product defect)
- [x] #2 Both files pass on current dev, or each remaining red has its own task
- [x] #3 The file's result in CI is known: a CI run that reaches the file (test.yml's core shards stop at their first failure) shows whether it passes, or the task notes say why that cannot be shown
- [x] #4 A turn captured with the agent runtime on, and dispatched after it was turned off (or the reverse), is admitted on the route it froze and gets its reply
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce the 20 by group on current dev and find the commit behind each.
2. For each group, decide: stale double, moved seam or product defect.
3. Update stale doubles to the current contract without weakening an assertion; use the real service where the contract accepts nothing else.
4. Fix any product defect at its cause, with a test that fails without the fix.
5. Prove the re-pins by mutation, then run the neighbouring suites, the size ratchets and preflight.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
All 20 reds were test problems: doubles left behind by two deliberate changes. Checking them also turned up one app problem, fixed here.

| Reds | Verdict | Behind it |
|---|---|---|
| 2, `activate` | Stale double. The bridge was a `SimpleNamespace`; only a stock `ConsoleAgentBridge` owns a turn's agent sources | 11d71e5db5 (TASK-39147) |
| 6, no `store` | Stale double. Physical admission reads the controller's store and moves the attachments | 11d71e5db5 |
| 6, workspace folders | Stale double, not an app bug. Capture reads folders only from the stock consent service; any other reader is deferred to admission (`change_review_capture_pending`), which `test_custom_change_review_reader_never_runs_before_ordinary_admission` pins | 11d71e5db5 |
| 1, attachments | Moved seam. Accepting a turn leaves attachments in the tray; admission moves them (as in TASK-45830) | 11d71e5db5 |
| 2, 300 s timeouts | The `store` double again. The turn died and the test waited for an event it would never set | 11d71e5db5 |
| 3, `reasoning_prefill_custody` | Stale double. The submit fake lacked a parameter | 42f05baa5d |

**App problem, fixed.** A turn freezes its agent route when it is captured, and its reply used that frozen route, but admission and `prepare_agent_sources` read the live `[console] agent_runtime` switch. A message queued with agents on and started after they were turned off was admitted without agent sources and then sent to the agent. It ended "Blocked: recovery needed" with a blank reply and no model request. Both now read the turn's own configuration.

**Tests.**
- The workspace cases use a real consent service, with approved, pending and later folders in the owning workspace and a ready folder in another. They assert the exact roots and that nothing was deferred.
- `_reached()` replaces the bare `event.wait()`, so a dead turn raises its own error at once.
- `test_captured_agent_route_survives_the_live_switch_moving_before_dispatch` covers both directions of the switch: the prepared sources, the admitted route and the number of agent replies.
- Mutations: leaking the other workspace's folder fails all six workspace cases; restoring the live-switch read, at admission or at dispatch, fails both new cases; losing the recovered attachments fails both restore cases.

**In the app** (2026-12-25, dev 03ada2ae09 against this branch). With a scratch profile and a local fake model: queue a message with agents on, pause the queue, turn agents off in Settings, resume. On dev the turn is blocked and the model gets no request. With this change it gets its reply.

**Neighbouring reds, not from this change.** Each fails on dev 03ada2ae09 too; all but the last were run side by side:
- `test_console_ordinary_tree.py`: 9 of 96, mostly timeouts on a loaded machine;
- `test_console_agent_storage_sources.py::test_original_console_mcp_context_reaches_child_model`: 6 cases;
- `test_console_runtime_lifetime.py::test_leaving_console_preserves_stream_queue_and_controller_state`;
- `test_console_ordinary_tree_widening.py::test_other_chat_send_reaches_provider_while_first_reply_is_held[agent]`;
- `test_console_configuration_capture.py`: 5 of 15, measured on dev only. One, `test_shared_producer_captures_complete_detached_snapshot`, is the same stale consent double.

**Also seen, not fixed here.**
- Saving any setting while a turn runs changes the config identity that turn holds. Its host return is then refused (`OriginalSourceChanged`), and the next queued message stops at "Start refused". Reproduced in the app on dev. It limits AC #4 in practice: agents turned off while the first turn is still running hit this refusal, which keeps the message queued; the check above avoided it by pausing the queue first.
- With a response prefill, admission reads the live reasoning-prefill preview while dispatch reads the turn's frozen one, so the two can still disagree. Found by reading the code, not reproduced.

**CI (AC #3).** The result cannot be shown today. No PR lane names either file. `nightly-deep.yml` collects all of `Tests/`, but its last listed runs (2026-09-22 to 2026-09-27) all failed. `test.yml`'s last direct runs (2026-10-03) failed or were cancelled, and its last run through `publish-pypi.yml` (44549304009, 2026-11-19) failed in shards that stop at their first failure. The evidence here is local.

Files: `Chat/console_chat_controller.py`, `Chat/console_preparation_reads.py`, the two test files.
<!-- SECTION:NOTES:END -->
