---
id: TASK-45830
title: Fix the unlaned Console reds on dev by cause group
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-10 22:05'
updated_date: '2026-12-11 01:55'
labels:
  - follow-up
  - dev-red
dependencies: []
priority: high
references:
  - Tests/MCP/test_console_snapshot_source_contracts.py
  - Tests/Backup_Recovery/test_raw_related_source_preparation.py
  - Tests/Chat/test_console_received_custody.py
  - Tests/UI/test_console_native_send_pump.py
  - Tests/UI/test_console_poll_tab_source_boundaries.py
  - Tests/UI/test_console_stop_feedback.py
  - Tests/UI/test_console_tab_publication_read_barrier.py
  - Tests/Chat/test_console_chat_controller.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
36 test nodes in 8 files fail on dev 91f85e4513. No PR, dev or nightly lane runs these files. Only the release-qualification core shards do, and those stop at the first failure, so the reds drifted unseen. The next release qualification would hit them.

Each red is grouped by cause. Every group fails on dev for one of two reasons:
- product drift: the product is fixed, and the red test proves the fix;
- test drift from a deliberate product change: the test is re-pinned to that change, with a negative control showing it still bites.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Raw related-source preparation (7 nodes): installed MCP and hook-permission members are admitted in one grouped acquisition, so test_raw_related_source_preparation.py passes.
- [x] #2 Tab publication drain (1 node): the read-barrier test follows the drain to its current owner module and still fails if the re-export stops being that function.
- [x] #3 Received custody (4 nodes): the custody tests expect the attachment to stay in the tray until physical admission, and still fail if accept moves it.
- [x] #4 Hook stdout row (1 node): the controller test expects the run-hook origin marker on the gateway row, and still fails without it.
- [x] #5 Poll-tab coalesced replay (3 nodes): the worker observer expects the bound full method, and still fails if a coroutine is passed again.
- [x] #6 Stop feedback (1 node): the stop tests run on a durable send fixture, so the held stream really starts, and a run that never streams fails loudly.
- [x] #7 Native send pump (3 nodes): a ready Send refuses when its hook owner or reader changes during state publication. The cancellation test follows the stock Send's received-intent custody task.
- [x] #8 MCP retarget (5 nodes): a stock MCP source retargeted mid-capture is expected to refuse the capture as an owner change, and the test still fails without that refusal.
- [ ] #9 MCP empty-maximum composition (11 nodes): the owner decides what to do, given the options recorded in the notes. The product half exists only on the unmerged codex/wave2-source-pr-3023.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce all 36 nodes on plain dev. Bisect them by first parent in a separate detached worktree, and group them by cause.
2. Product drift: port the missing product half, using the smallest hunk that the red test proves.
3. Test drift: cite the commit that made the change, re-pin the test to it, and show a negative control by temporarily reverting that behaviour.
4. Check the sibling stop_active_run change (arch/bl-old-dev-reds) against the stop and custody nodes.
5. Check open PRs for overlap with every product hunk.
6. Measure lane timings, and run the UI files in hybrid-like streams.
7. Run the verification set: every red node and touched file at -n 4 twice, preflight, ruff F, ruff_gate, Tests/Architecture on head and dev, and size ratchets.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Eight cause groups are fixed: 25 of the 36 nodes. Group 9 (11 MCP composition nodes) needs an owner decision (AC #9, still open); the options are below. Every process ran through `run.sh`. The full report is `.worktrees/_arch-sdd/fu-DRD-report.md`.

**Reproduced.** Plain dev 91f85e4513 with `-n 4`: 36 failed. Introducing commits were found by first-parent bisects in a separate detached worktree.

**Product fixes (the unchanged red tests prove them):**
- **#1 Raw related sources (7).** TASK-34563.20/.21's tests reached dev via PR #3023 (2e43ef2b66/3e618d7119) without their product half, so they were red from birth. I ported a6cf09dc62 (TASK-39402.95, which only exists on codex/release-0.2.4-20261107). Installed MCP catalog/permission and hook-permission scopes now acquire the primary and related members once, through the original `acquire_storage`. The port is qualified only by the registered binding, `storage.acquire_storage is _RAW_MEMBER_ACQUIRE`. a6cf09dc62's code/globals/defaults reads added 11 identity sites, which `test_code_identity_ratchet` refuses (ADR-356 rule 4). Dev: 7 failed. Head: 7 passed. Negative control (qualifier forced to None, so the per-member route): 7 failed.
- **#7 Native send pump (owner/reader, 2).** 077e5bfa09 (PR #3050) added these nodes red. `ConsoleHooksController._continue` dispatched a ready Send even after `_on_state` publication had replaced the hook owner or its reader. The continuation now keeps (owner, reader) and refuses with the existing "Draft, chat or hooks changed; Send again." copy. The HeldAdmission test proxy is now one per real owner, as the real accessor is. Without that, `test_a_key_typed_while_the_hook_read_is_held_joins_the_next_draft` failed 2/2; with it, the 10 consumer files ran 178 passed.

**Re-pins.** Each one is red under a temporary revert of its product change; the reverts were restored with `git checkout`.
- **#2 Tab-publication drain (1).** 064d5cb014 (#3480) moved the drain into runtime_producer_lifetime. Negative control: re-export it as a wrapper.
- **#3 Received custody (4).** 11d71e5db5 (#3480): attachments move at physical admission. Negative control: restore the accept-time transfer.
- **#4 Hook stdout row (1).** a96e47e4b9 (#3854) added the origin marker. Negative control: drop the marker.
- **#5 Poll-tab replay (3).** d043e22438 (#3480): the worker gets the bound method. Negative control: pass a coroutine. #2, #3 and #5 together under their controls: 8 failed.
- **#6 Stop feedback (1).** The shell app's Send stopped streaming at a26cdafd80 (bisected; "Provider destination is incomplete."). On today's dev, 0ff05dba6b (#2088) refuses a turn with no ChaChaNotes DB first. Both stop tests now use `_build_console_send_test_app` + `@private_profile_test`, and `_start_held_stream` fails if the stream never starts. Negative control (old harness): 2 failed, "the held stream never started".
- **#7 Pump cancellation (1).** Born red in 077e5bfa09, assuming wave2's `console-hook-send-review` worker. Since 3e618d7119 (PR #3023), dev prepares a stock Send on the runtime's received-intent custody task, so the test is re-pinned to that task. Negative control: `run_preparation_read` re-raises the first caller cancellation, which fails the test with "cancellation abandoned the actual native reader".
- **#8 MCP retarget (5).** 077e5bfa09 re-checks the stock MCP source after capture: `_composition_mcp_capture_current` and `require_current`. The test now expects `RecoveryRequired("console_snapshot_owner_changed")`. Passes at 077e5bfa09^ (5 passed); fails at 077e5bfa09 (5 failed). Negative control: reverting both re-checks gives 5 failed (reverting one alone still raises).

**#9 open (11 nodes).** 3e618d7119 brought in wave2's tests for its controller-composition design: `_compose_local_provider_async`, `compose_catalog(_controller_composition=)`, and the empty-maximum short circuit. Dev implemented the same work differently (`console_run_start_tools`: `prepare_console_tools` + `adopt_console_preparation`) and pins its own guarantees in test_console_shared_tool_preparation.py and test_console_composition_tool_ceiling.py. All 16 MCP nodes pass on codex/wave2-source-pr-3023. Options:
- A. Re-pin node by node to dev's design, porting any missing guarantee only with approval.
- B. Retire the nodes as superseded, each mapped to the dev test that pins its guarantee.
- C. Port wave2's design beside dev's (not recommended).

**Sibling TASK-41056 (arch/bl-old-dev-reds).** Its `stop_active_run` change alone on dev: the stop node and the 4 custody nodes still fail (5 failed). On top of this branch: 6 passed. There is no dependency either way, and nothing is duplicated.

**Open PRs.** #3345 touches hooks.py only at lines 21-31; it lists raw_participants.py and storage_admission.py with +0 -0. #3766's storage_admission.py hunks start at line 2325; mine is at 2110. No hunk overlaps.

**Lanes.** tab-publication and stop-feedback join the UI census (MINIMUM_FILES 3136). Each passed three concurrent census streams with my files last. poll-tab and native-send-pump stay off:
- poll-tab: stream 1 hit `rebuild-store` with 0 ensures at line 588. That is an interleaving the test only tolerates for `active-session`. It also failed 1 of 10 serial runs at load 50-60.
- native-send-pump: stream 2 had `[reader]` publish nothing after a ui_dispatch refusal.

Other lane proposals, with serial seconds: in the report.

**Verification.**
- The 9 red/touched files at `-n 4`, twice: 475 passed, 11 failed (exactly #9) both times.
- `preflight.sh` (PYTHON 3.12): passed.
- `ruff check --select F`: clean.
- `ruff_gate.py`: rc 0.
- Tests/CI at `-n 4`: 2446 passed.
- `check_ui_pr_gate_census.py`: OK at 3136.
- Tests/Architecture serially (`-p no:xdist --timeout=2400`, load 50-90), head and dev: 2 failed, 1607 passed each.
  - The shared failure is `test_code_identity_ratchet` (`__func__` 130 > pin 128). It is dev's own, from PR #4035 (a891ce4427).
  - The only head-only excess was my identity reads, now removed. Rerun on the ratchet, participants, backup-inventory and Chat identity files: the same 2 dev failures, 145 passed.
- Raw/MCP-source Backup_Recovery suites at `-n 4`, twice: 246 passed. One `test_mcp_source_lifetimes.py::test_actual_reader_refuses_before_read_or_recovery[0]` failure at `-n 4` also fails on dev and passes serially on both.
<!-- SECTION:NOTES:END -->
