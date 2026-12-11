---
id: TASK-45830
title: Fix the unlaned Console reds on dev by cause group
status: Done
assignee:
  - '@claude'
created_date: '2026-12-10 22:05'
updated_date: '2026-12-11 09:45'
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
- [x] #1 Raw related-source preparation (7 nodes): installed MCP and hook-permission members are admitted in one grouped acquisition, so test_raw_related_source_preparation.py passes. The installed permission read's filesystem-wait test (test_console_permission_filesystem_waits.py) pins that same grouped acquisition.
- [x] #2 Tab publication drain (1 node): the read-barrier test follows the drain to its current owner module and still fails if the re-export stops being that function.
- [x] #3 Received custody (4 nodes): the custody tests expect the attachment to stay in the tray until physical admission, and still fail if accept moves it.
- [x] #4 Hook stdout row (1 node): the controller test expects the run-hook origin marker on the gateway row, and still fails without it.
- [x] #5 Poll-tab coalesced replay (3 nodes): the worker observer expects the bound full method, and still fails if a coroutine is passed again.
- [x] #6 Stop feedback (1 node): the stop tests run on a durable send fixture, so the held stream really starts, and a run that never streams fails loudly.
- [x] #7 Native send pump (3 nodes): a ready Send refuses when its hook owner or reader changes during state publication. The cancellation test follows the stock Send's received-intent custody task.
- [x] #8 MCP retarget (5 nodes): a stock MCP source retargeted mid-capture is expected to refuse the capture as an owner change, and the test still fails without that refusal.
- [x] #9 MCP empty-maximum composition (11 nodes): six nodes are re-pinned to dev's run-start tool design (3e618d7119, c67f5c907a) and each has a negative control. Five nodes assert properties that dev's design lacks; they stay red until the owner makes a product decision (see the Round 2 notes). Decided 2026-12-11: three are retired as superseded, each mapped to the dev test that pins its guarantee, and the two real gaps are fixed with TASK-45831 (see Round 4).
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
All 36 nodes are resolved: groups 1-8 (25 nodes), plus group 9's 11 MCP composition nodes. Six of those were re-pinned after the owner chose option A (Round 2); of the other five, three are retired as superseded and two are fixed (Round 4). Every process ran through `run.sh`. The full report is `.worktrees/_arch-sdd/fu-DRD-report.md`.

**Reproduced.** Plain dev 91f85e4513 with `-n 4`: 36 failed. Introducing commits were found by first-parent bisects in a separate detached worktree.

**Product fixes (the unchanged red tests prove them):**
- **#1 Raw related sources (7).** TASK-34563.20/.21's tests reached dev via PR #3023 (2e43ef2b66/3e618d7119) without their product half, so they were red from birth. I ported a6cf09dc62 (TASK-39402.95, which only exists on codex/release-0.2.4-20261107). Installed MCP catalog/permission and hook-permission scopes now acquire the primary and related members once, through the original `acquire_storage`. The port is qualified only by the registered binding, `storage.acquire_storage is _RAW_MEMBER_ACQUIRE`. a6cf09dc62's code/globals/defaults reads added 9 identity sites, which `test_code_identity_ratchet` refuses (ADR-356 rule 4). Dev: 7 failed. Head: 7 passed. Negative control (qualifier forced to None, so the per-member route): 7 failed.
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

**Lanes.** tab-publication and stop-feedback join the UI census. Each passed three concurrent census streams with my files last. poll-tab and native-send-pump stay off:
- poll-tab: stream 1 hit `rebuild-store` with 0 ensures at line 588. That is an interleaving the test only tolerates for `active-session`. It also failed 1 of 10 serial runs at load 50-60.
- native-send-pump: stream 2 had `[reader]` publish nothing after a ui_dispatch refusal.

Other lane proposals, with serial seconds: in the report.

**Verification.**
- The 9 red/touched files at `-n 4`, twice: 475 passed, 11 failed (exactly #9) both times.
- `preflight.sh` (PYTHON 3.12): passed.
- `ruff check --select F`: clean.
- `ruff_gate.py`: rc 0.
- Tests/CI at `-n 4`: 2446 passed.
- `check_ui_pr_gate_census.py`: passes.
- Tests/Architecture serially (`-p no:xdist --timeout=2400`, load 50-90), head and dev: 2 failed, 1607 passed each.
  - The shared failure is `test_code_identity_ratchet` (`__func__` 130 > pin 128). It is dev's own, from PR #4035 (a891ce4427).
  - The only head-only excess was my identity reads, now removed. Rerun on the ratchet, participants, backup-inventory and Chat identity files: the same 2 dev failures, 145 passed.
- Raw/MCP-source Backup_Recovery suites at `-n 4`, twice: 246 passed. One `test_mcp_source_lifetimes.py::test_actual_reader_refuses_before_read_or_recovery[0]` failure at `-n 4` also fails on dev and passes serially on both.

**Round 2 (2026-12-11).**

- **Rebase.** The branch is rebased onto dev ad87944714 (#4058, TASK-34100.3.1).
  - The only conflict was the UI gate census. Both sides' rows are kept, and the floor is the merged count; the census check passes.
  - #4058 changed none of raw_participants.py, storage_admission.py, hooks.py or the MCP composition modules (0-line diff), so the G1 and G7 hunks apply unchanged.
  - After the rebase, the 9 files at -n 4 gave 475 passed, with the 11 G9 nodes red as before.
- **G1 hunk accounting (a6cf09dc62).**
  - *Ported verbatim:*
    - raw_participants.py scope()'s nested same-installed-permission-owner branch (a6cf @@-790);
    - the grouped-admission `elif` (@@-1069).
  - *Ported modified:*
    - `_related_member_acquirer` (@@-653);
    - storage_admission.py's `_RAW_MEMBER_ACQUIRE_BINDING` (@@-1403).

    a6cf qualified the callback by its `__code__`, `__globals__`, `__defaults__` and `__kwdefaults__` identity. ADR-356 rule 4 and test_code_identity_ratchet.py refuse new identity sites: the port added 2 `__code__`, 2 `__defaults__`, 3 `__kwdefaults__` and 2 `__globals__`. So the port only compares the module binding with the registered original, `_RAW_MEMBER_ACQUIRE`.

    Deviation: an in-place mutation of acquire_storage's code or defaults (the same function object) is no longer detected. No test covers that case, and the ratchet forbids that kind of check.
  - *Left out:*
    - the Docs/QA/release-0.2.4/BLOCKERS.md row (the file exists only on the release branch);
    - the TASK-39402.95 task file (it is the release branch's ledger; this task records the port).
- **Why a6cf09dc62 never reached dev: it was lost, not dropped.**
  - It exists only on codex/release-0.2.4-20261107. That branch is a frozen dev cut from 2026-11-07 with 357 commits that are not on dev. Its only PR is #3475, to main, still open.
  - None of its sibling release fixes, TASK-39402.93 to .96, is on dev either, and no PR mentions TASK-39402.95.
  - The grouped path it restores is the product half of TASK-34563.20/.21. Their tests reached dev via #3023 (2e43ef2b66), and both task files are still In Progress on dev with that plan.
  - No revert, ADR or task note decides against the change.
- **G9 under option A: re-pinned (6).** Each node was red on dev and is green on head. Each negative control turns it red; the product is reverted after each control.
  - `test_custom_permission_switch_keeps_original_deny_and_caller_contract[instance-catalog]`
    - Property: the custom switch keeps the deny, and it is called where the original code calls it.
    - Dev: the catalog composition reads the switch on the UI loop when the sources are not the stock ones (c67f5c907a, TASK-33620.15.5; 3aee8ca85f, TASK-33620.15.1).
    - Control: moving the switch read to `asyncio.to_thread` turns it red.
  - `test_exact_native_custom_catalog_keeps_late_inventory_receiver`
    - Property: the late `local_service`'s inventory is used.
    - Dev: that inventory is read on the loop (c67f5c907a).
    - Control: reading the inventory via `to_thread` turns it red.
  - `test_empty_mcp_maximum_keeps_ordinary_bounds[unset|nonempty]`
    - Property: an ordinary bound constructs the provider once, prepares the catalog once and reads the sources.
    - Dev: the stock route prepares through prepare_console_tools and adopt_console_preparation (3e618d7119, compose_run_mcp_provider). The probe now counts that preparation.
    - Control: disabling the shared preparation route turns both red.
  - `test_empty_mcp_maximum_preserves_plugin_route[plugin_maximum0|1]`
    - Property: a plugin run start keeps the original `_compose_catalog` route, runs it once and is refused at plugin authority.
    - Dev: the run start gets a non-shared token from capture_run_tool_read(plugins=True) (3e618d7119; dev's own test_plugin_maximum_even_empty_keeps_ordinary_route).
    - Changed witness: wave2 showed the route by "catalog sources read". The node now asserts `read_threads == []`, because dev omits the external read for an empty frozen bound (077e5bfa09, PR #3050: "A builtin-only frozen maximum omits unused external reads", the `include_external` gate on `_maximum_needs_external_catalog`). The owner may veto this witness.
    - Control: sharing the plugin token turns both red.
- **G9: not re-pinned (5), possible product gaps, still red.**
  - `test_empty_stock_mcp_maximum_skips_catalog_work[dispatch|preview]` and `test_empty_mcp_live_clears_previous_counts`
    - Wave2: returned before constructing MCPToolProvider (`publish(None, None); return None`).
    - Dev: `_compose_mcp_provider` always constructs the provider and runs prepare_console_tools, which reads the permission payload and the built-in inventory off the loop. It skips only the external catalog read (maximum_needs_external_catalog, 077e5bfa09).
    - Measured on dev: 1 construction, 1 preparation, 0 catalog-source reads, provider None. Counts are cleared on dispatch and kept on preview.
    - Only the run-start path through capture_run_tool_read (`_include_mcp=False`) skips the preparation. The direct composer, which compose_prospective_hook_context and workflow preparation call with `configuration.mcp_tool_maximum`, does not.
  - `test_empty_mcp_maximum_keeps_ordinary_bounds[custom-empty-set]`
    - Wave2: composed a frozenset-subclass empty bound on the ordinary route.
    - Dev: normalizes `_maximum_tool_ids` to a plain frozenset, but `_maximum_needs_external_catalog` stays True for the subclass. So adopt_console_preparation raises `PermissionError("mcp_catalog_maximum_changed")` (mcp_tool_provider.py:903, 077e5bfa09), and the run skips MCP.
    - It fails closed, but it looks like an inconsistency in dev. This node shares its function with the re-pinned bounds, so it now fails at `read_threads`.
  - `test_unrelated_custom_catalog_descriptor_is_not_read_by_preparation[local]`
    - Wave2: its `_compose_local_provider_async` read the switch in a worker and never touched the descriptor.
    - Dev has no async local-only preparation:
      - `_compose_local_provider` alone does not read the descriptor, but it reads the switch on MainThread (the local_tools_kill_switch fallback, 3aee8ca85f).
      - In a full run start with an empty MCP maximum, the custom class descriptor disqualifies the shared hop (standard_console_catalog_sources). MCP composition then dereferences the descriptor once and reads on MainThread.

- **Round 2 verification on b889d5322c.**
  - The 9 files at -n 4: 481 passed, 5 failed (exactly the 5 gap nodes).
  - Tests/Architecture serially: 1607 passed, 5 skipped, 2 failed. The 2 failures are only test_code_identity_ratchet's dev red (`__func__` 130 vs pin 128, from PR #4035).
  - Tests/CI: 2446 passed.
  - Preflight passed.
  - `ruff --select F` on the changed .py files is clean, and ruff_gate rc is 0.

**Round 3 (2026-12-11): review fixes (fu-DRD-rev1.md).**

- **I1: the G1 port moved two more nodes.** Both are `Tests/MCP/test_console_permission_filesystem_waits.py::test_real_permission_read_keeps_every_gate_and_retires_owners[False-12-15|True-14-19]`.
  - They are re-pinned to the grouped acquisition: one scope() acquisition covering the permission source's three distinct member paths, and 10 acquisitions in all instead of 12. The probe now records each scope() acquisition's members. The comment cites TASK-34563.20/.21, a6cf09dc62 and this port.
  - Negative control: forcing `_related_member_acquirer()` to None brings back per-member admission (3 scope acquisitions) and turns both red. The product was then restored.
  - The file is now in the G1 covering set and the lane proposals.
- **Widened G1 coverage.** I grepped Tests/ for `acquire_storage`, `_related_member_acquirer`, `related_paths`, `_RAW_MEMBER_ACQUIRE`, `acquisitions` and `raw_participants.scope`, plus the installed owner names `hooks.permissions`, `mcp.permissions`, `"mcp.local"` and `hook_permissions`. That gives 148 test files, leaving out Architecture and Live. I ran all of them at -n 4 on head eefeaa457d and on dev ad87944714:
  - head: 123 failed, 3435 passed;
  - dev: 132 failed, 3426 passed.

  The differences:
  - **Head-only:** I1's 2 nodes. Also `test_replacement_publication_scopes.py::...[False]`, which passed 3 of 3 times at -n 4 on head and on dev, and serially on both.
  - **Dev-only:** this task's fixed nodes (7 raw, 3 pump, 3 poll-tab) and one hooks_review flake.

  `test_console_hooks_review.py::test_partial_approval_keeps_review_open_and_settings_cancels_send` fails serially on dev too (3 of 5 runs). The 31 other head failures among the MCP and hook files fail serially on dev in the same way, so they are dev's own reds. No other node moves.
- **M1.** "A builtin-only frozen maximum omits unused external reads" and `_maximum_needs_external_catalog` are now cited to 077e5bfa09 (PR #3050), in the test comment and in these notes.
- **M2.** The opening summary now says 31 of 36 with 5 open, the identity count is now 9, and no census floor is pinned.
- **M3.** The successor-recovery case holds a transferred attachment again.
  - The test drives a real controller send (SequencedGateway), holds it just after `admit_received_attachments`, at `_prepare_native_references`, and cancels there. The recovery entry then carries the transferred attachment, and the original tray is empty.
  - Negative control: making Restore re-stage attachments before its owner check turns both parametrizations red. The round-2 version stayed green under the same leak.

- **Round 3 verification on c5376b18de.**
  - The 9 files plus test_console_permission_filesystem_waits.py at -n 4: 483 passed, 5 failed (exactly the 5 G9 gap nodes).
  - Tests/CI: 2446 passed.
  - Preflight passed.
  - `ruff --select F` on the changed .py files is clean, and ruff_gate rc is 0.
  - No product code changed this round, so Tests/Architecture was not re-run.

**Round 4 / AC #9 (2026-12-11).** Owner, 2026-12-11: retire 3 superseded, fix 2 real gaps with TASK-45831.

- **Retired (3), superseded by dev's run-start tool design** (`console_run_start_tools`: `prepare_console_tools` + `adopt_console_preparation`; 077e5bfa09 `maximum_needs_external_catalog`). Each is mapped at the deletion site in `Tests/MCP/test_console_snapshot_source_contracts.py`.
  - `test_empty_stock_mcp_maximum_skips_catalog_work[dispatch]` and `[preview]`. Dev's pins:
    - `Tests/Chat/test_console_shared_tool_preparation.py::test_conditional_consumers_do_only_required_native_work[local-only|no-consumers|killed-local]`: an empty maximum gives no MCP and 0 catalog reads;
    - `::test_shared_counts_preserve_live_and_disposable_preview`: dispatch and preview counts;
    - `Tests/MCP/test_console_tool_preparation.py::test_external_catalog_requirement_is_conservative` and `::test_frozen_maximum_omits_only_unneeded_catalog_read`;
    - `Tests/Chat/test_console_composition_tool_ceiling.py::test_legacy_none_and_explicit_empty_keep_their_meaning[bound1]`;
    - `test_empty_mcp_maximum_keeps_ordinary_bounds[custom-empty-set]`.

    No dev test pins wave2's zero provider constructions or zero preparations for an empty bound, because dev constructs the provider once and prepares once.
  - `test_empty_mcp_live_clears_previous_counts`.
    - Closest dev pin: `Tests/Chat/test_console_agent_swap.py::test_compose_mcp_provider_publishes_none_counts_when_catalog_empty`.
    - It starts from unset counts. No dev test starts from counts a previous live run published.
- **Fixed (2).**
  - **custom-empty-set.**
    - Cause: `MCPToolProvider.__init__` decided `_maximum_needs_external_catalog` from the raw input and filtered by the normalized one, so a frozenset-subclass bound needed the external read its preparation omitted, and adoption refused with `mcp_catalog_maximum_changed`.
    - Fix: decide from the normalized `_maximum_tool_ids`, once, at the boundary every constructor shares (`console_provider_composition._compose_mcp_provider`, `PluginMCPProvider`, `Plugins/mcp_provider.py`). Its readers, `console_run_start_tools` and `hooks_v2/mcp_executor`, already read the normalized value.
    - The node asserts adoption through an explicit `LocalKillSwitchRead` (`error is None`), and asserts no external read for the subclass. The unset/nonempty re-pins still assert one read.
    - Consequence: dev's `test_ordinary_builtin_ceiling_preserves_custom_routes[set|frozen-subclass]` expected 1 external read for a builtin-only bound passed as a `set` or a frozenset subclass. It is re-pinned to 0, the same as `[stock]`.
    - Negative control (raw-input decision restored): custom-empty-set, set and frozen-subclass all red.
  - **custom catalog descriptor `[local]`.**
    - Re-pinned from wave2's `_compose_local_provider_async`, which dev never had, to the run start's `_compose_agent_request_providers` with an empty frozen MCP maximum.
    - Fix: `capture_run_tool_read` qualifies the shared hop with `standard_console_sources` when the frozen maximum excludes MCP, and with `standard_console_catalog_sources` otherwise.
    - The unrelated descriptor is then neither read nor trusted, and the switch is read off the loop through the shared preparation. This is the smallest change consistent with ADR-285: the catalog descriptor is an unknown identity, and since no catalog is needed it is neither dereferenced nor admitted. `console_tool_inventory._capture_mcp_sources` already qualifies the same way.
    - Negative control (catalog qualifier always): `[local]` red, "unrelated custom catalog property was dereferenced".
- **Unchanged dev red:** `test_ordinary_builtin_ceiling_preserves_custom_routes[catalog-callback]` (`['builtin:…'] == []`) fails on base 17a63f1a5a and on head alike. It is listed in TASK-42575 and is not this task's.

- **Round 4 verification (2026-12-11).**
  - Branch-only nodes, each run red first: custom-empty-set; `[local]`; TASK-45831's custom params.
  - Controls: listed above and in TASK-45831.
  - The touched G9/TASK-45831 files and the ratchets at -n 4: 481 passed, 3 failed. The 3 are dev's own test_console_shared_tool_preparation reds (TASK-42575), and base 17a63f1a5a has the same 3.
  - 137 covering files at -n 4 on head: 5355 passed, 148 failed, 7 errors. Every failing node was rerun on base, and none is new apart from the re-pinned ssh `[provider]` copy (see TASK-45831).
  - Tests/Architecture serially: 1609 passed, 5 skipped, 0 failed (load 7-10).
  - Tests/CI: 2445 passed.
  - Preflight passed; ruff F is clean; ruff_gate rc 0.

<!-- SECTION:NOTES:END -->
