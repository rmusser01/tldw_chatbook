---
id: TASK-42575
title: "About 130 nodes in 18 unlaned test files are red on dev"
status: To Do
assignee: []
created_date: 2026-11-26 15:35
updated_date: 2026-12-11 13:45
labels:
- follow-up
- dev-red
- tests
- console
priority: medium
references:
- Tests/Chat/test_console_async_mcp_snapshot.py
- Tests/Chat/test_console_workflow_scheduling.py
- Tests/Chat/test_console_archive_recovery_dispatch.py
- Tests/MCP/test_console_snapshot_source_contracts.py
- Tests/UI/test_console_fallback_input_boundaries.py
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in round 27 by TASK-41061's covering run: the 60 test files that use the native hook, MCP capture and ordinary-tree code it changed. Measured on dev 6e41919880 (product and tests at that commit), on macOS, at `-n 4`: 131 nodes in 18 files are red, 129 failed and 2 with teardown errors. No PR lane runs any of them. Two files have other nodes in the UI census, and none of these red nodes is among them. If the product is wrong, MCP sources may be read on the UI loop, workflow scheduling may misroute, or archive-recovery dispatch may skip its confirmation. If the tests are wrong, they have drifted past refactors since #3480, as TASK-42553 and TASK-41061 found for their files.

Red nodes per file. Each note is the deepest frame from a `--tb=line` run of the same nodes on round 27's `fu/r27-native` branch, where they failed too (the dev run printed no tracebacks), so every cause still has to be confirmed on dev:
- `Tests/Chat/test_console_async_mcp_snapshot.py` (32): four nodes call the removed `ConsoleChatController._compose_local_provider_async` (AttributeError). Others assert "actual queue caller still blocks on native MCP source reads" and "actual async local composer blocks on native permission state". Many fail in helpers from `Tests/MCP/test_external_catalog_worker_ownership.py` (`assert False`, `RecoveryRequired: console_snapshot_owner_changed`).
- `Tests/Chat/test_console_workflow_scheduling.py` (26): `KeyError: 'result'` and "Regex pattern did not match".
- `Tests/Chat/test_console_archive_recovery_dispatch.py` (23): every red node is `test_real_console_native_dispatch_waits_for_exact_confirmation[...]`; `AssertionError: []`. The run also raised `OriginalSourceChanged("original agent storage source changed")` from `console_runtime.py` 22 times, in this file or the scheduling one.
- `Tests/MCP/test_console_snapshot_source_contracts.py` (16): one calls the removed `_compose_local_provider_async`. Others: count asserts (`0 == 1`, `1 == 0`) and reads still made on the main thread.
- `Tests/UI/test_console_live_work_handoffs.py` (5): the private-profile child fails (`Tests/private_profile.py: Failed`).
- `Tests/Chat/test_workflow_native_journeys.py` (4): not read.
- `Tests/Chat/test_hooks_v2_continuations.py` (4): `test_other_actual_root_still_occupies_capacity[preparing]` and `[streaming]` failed after about 5 min each. `test_consumption_before_foreground_or_uncertain_failure_is_not_reopened[stop]` and `test_lost_scheduler_response_never_returns_machine_work_to_queue` pass their calls and error in teardown.
- `Tests/Chat/test_console_ssh_custody.py` (4): "maximum missed the actual skills/runtime gate"; `'original SSH' in` the system prompt fails.
- `Tests/UI/test_console_internals_decomposition.py` (3): `'Incident Review' in ''`, `'Approvals: 1 pending' in 'Approvals: 0 pending'`, and a changed "Send blocked…" copy.
- `Tests/UI/test_console_custom_capture_worker_feedback.py` (3): not read.
- `Tests/Chat/test_console_shared_tool_preparation.py` (3): `['builtin:…'] == []`, `[True, True] == [True]`, and a read still made on the main thread.
- `Tests/UI/test_console_fallback_pressed_draft.py` (2): not read.
- One each, not read: `Tests/Plugins/test_native_components.py`, `Tests/Plugins/test_declared_variables.py`, `Tests/Chat/test_console_default_send_capture.py`, `Tests/Agents/test_unproven_tool_cleanup_run.py`.
- One each, read: `Tests/Chat/test_console_run_hooks_regressions.py` expects "Blocked by hook: policy" and gets a "Console send… config.toml." copy; `Tests/Chat/test_console_composition_tool_ceiling.py` gets an empty MCP maximum (`'local:one::first' in mappingproxy({})`).

Also seen, but load flakes rather than dev reds: in the same files, `test_console_send_without_ready_runtime_keeps_setup_block_tooltip_only` failed 1 of 6 on dev; `test_actual_console_registers_selected_managed_agent` had a teardown `plugin_owned_work_not_drained` once at `-n 4` and passed 3 of 3 serially. `test_late_subagent_stop_retains_original_tree_until_physical_return` and `test_real_mounted_console_stop_entry_emits_interrupt` passed on dev but failed in the heavily loaded run.

This task may be split per area (MCP snapshot and capture; workflow scheduling and native journeys; archive recovery dispatch; SSH custody; Console UI). Each part is filed as its own task when it is picked up and takes the criteria below; this task stays the umbrella until every part is done.
**Added in round 32 (2026-12-06): `Tests/UI/test_console_fallback_input_boundaries.py` (3 red nodes).** It is in no lane (no workflow, Tests/CI list or UI census entry names it), and TASK-41900's covering run had already counted these three as pre-existing reds. Run on plain dev 69c2bc04d5 through the scratch wrapper, `--tb=short -p no:randomly`, load 40-45: 3 failed, 4 passed in 19.6 s.
- `test_fallback_request_preserves_pressed_revision_through_cancel[image_only]`: `assert () == (PendingAttachment(... display_name='fallback-image' ...),)`, the fallback request carries no pending attachment where the test expects the image.
- `test_late_fallback_adapter_drift_refuses_before_admission[_launch_chain_async]` and `[_commit_queued_draft]`: `RuntimeError: Console preparation source unavailable; Send again.` raised where the test expects a refusal before admission.
Not yet read: whether the product or the test is wrong for the first one. The coordinator's note says #4007 (open, not run here) makes the two `_late_fallback_adapter_drift` cases pass.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 For each red node, the notes say whether the product or the test is wrong, with the cause and the commit that introduced it
- [ ] #2 A product defect is fixed and its test shown red before and green after; a drifted test is repaired with every behaviour assertion kept
- [ ] #3 The files pass on dev at `-n 4`, twice in a row, and each pytest process exits on its own
- [ ] #4 The files run on a PR lane that blocks merges to dev, timed with that lane's flags
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
### Part: the four #4086 smoke nodes (2026-12-11)

PR #4086's required check failed only in "Dev smoke and affected contracts" (run 48771977286), on four nodes from two files of this umbrella. All four are red on dev 2bb0e6277d too. All four are test drift; no product file changed. Fixed on `arch/adr285-conformance` (32fc723d99). No criterion is ticked here, because the umbrella covers about 130 nodes.

**How the causes were found.** First-parent loops through `run.sh` in a separate detached worktree, using the product and tests at each commit (not `git bisect run`).
- `test_custom_initial_capture_keeps_its_original_sync_route` (N1): the loop over 653 first-parent commits from #3050's merge (588389cfe2, N1 passes) to 2bb0e6277d gave last good 7775edb567 (#3494) and first bad e10ce63fe8 (#3480). Inside #3480 (127 first-parent commits on 7775edb567), fc80778b01 passes. Commits 11d71e5db5 to 6125fbc5b8^ do not import (`config.py`: `NameError: get_canvas_execution_enabled`, fixed by 6125fbc5b8). 11d71e5db5 with only that import line patched fails with the same assertion. It is the only commit in the range that adds `_mcp_capture_pending`.
- The three `test_console_shared_tool_preparation.py` nodes (N2-N4) were red from birth: they fail with identical assertions at 077e5bfa09, which added them, at #3050's branch tip d993ef6325, and at its merge 588389cfe2. They were written for OPT-88 (TASK-34601 AC13) on a branch that is not in this repository; the optimization ledger says they passed there at e3ee73c9d2. That branch had no pre-compose fingerprint and read a custom route's inventory on a worker. Dev's run start (3aee8ca85f, TASK-33620.15.1) composes on the UI loop and fingerprints first.

| Node | Cause | Product or test | Fix | Red / green |
| --- | --- | --- | --- | --- |
| `test_console_composition_tool_ceiling.py::test_custom_initial_capture_keeps_its_original_sync_route` | 11d71e5db5 (TASK-39147, #3480): under a managed runtime, an unadmitted sync capture stays pending for native custody, and the ordinary tree reads the definitions at admission. TASK-41061 later exempted platforms without process groups (`_capture_stays_pending`). | Test | Two params, `native-custody` and `unqualified`, through `platform_files.supports_native_process_groups` (the precedent is `test_workflow_platform_qualification.py`). `unqualified` keeps every original assertion. `native-custody` asserts the same provider call on the owner loop and thread, "captured", pending, an empty maximum, no permission or catalog read and no lease at capture, and that the original source stays witnessed (`original_mcp_capture_matches(..., pending=True)`). | Dev: `'local:one::first' in mappingproxy({})`. Head: 2 passed. |
| `...shared_tool_preparation.py::test_builtin_only_controller_ceiling_keeps_policy_without_external_read` | Born red in 077e5bfa09. The extra loop inventory read is run start's catalog fingerprint of the custom manifest before composing (3aee8ca85f; kept for custom readers by b0a7c03e21, TASK-33620.15.38). ADR-230: "fingerprint native reads remain separate real work". | Test | `inventory_calls == [True, True]` (the fingerprint, then the composition's builtin inventory). The off-loop single permission read, no external catalog read, no audit and retired leases are unchanged. | Dev: `[True, True] == [True]`. Head: passed. |
| `...::test_builtin_only_schema_fallback_keeps_external_catalog_unused` | Born red in 077e5bfa09; same fingerprint. The umbrella's "a read still made on the main thread" misread the diff: the test requires the custom manifest to be read on the loop, and the failure is 3 reads where it expected 2. | Test | 3 loop manifest reads (fingerprint, the shared preparation that declines the oversized schema, the ordinary fallback). 3 permission loads, the count 3e618d7119 pinned for the unset maximum's same fallback ("current ordinary shared switch"); the OPT-88 branch expected 4. No external read (unchanged). | Dev: `[MainThread]*3 == [MainThread]*2`. Head: passed. |
| `...::test_ordinary_builtin_ceiling_preserves_custom_routes[catalog-callback]` | Born red in 077e5bfa09. A custom `local_external_catalog` is not a stock source, so `_compose_catalog` runs without captured sources and reads the builtin inventory on the calling loop (3aee8ca85f; c67f5c907a, TASK-33620.15.5). The test expected a worker inventory read; dev had a worker hop only between 6ac24245be and 3aee8ca85f, the same day. TASK-45830 re-pinned `test_exact_native_custom_catalog_keeps_late_inventory_receiver` to the same fact under the owner's option A. | Test | The builtin tool is listed and the inventory is read once on the loop. Kept: the callback runs once, the custom route still reads the external catalog (no builtin-only omission), 2 permission loads, retired leases. | Dev: `['builtin:…'] == []`. Head: passed. |

**Negative controls** (each a temporary product edit, run through pytest, then restored with `git checkout`):
- `_capture_stays_pending` returns False (no deferral, as before 11d71e5db5): `[native-custody]` red, `[unqualified]` green.
- `_capture_stays_pending` ignores the platform (as before TASK-41061): `[unqualified]` red, `[native-custody]` green.
- `resolve_runtime_turn_configuration_snapshot` stops calling `remember_pending_mcp_capture`: `[native-custody]` red on the witness.
- No pre-compose fingerprint in `compose_run_mcp_provider`: the controller-ceiling and schema-fallback nodes red, on their re-pinned counts.
- `maximum_needs_external_catalog` always True: the controller-ceiling and schema-fallback nodes plus `[stock|set|frozen-subclass]` red (an external read).
- The custom route's inventory read on a worker (`asyncio.to_thread`): only `[catalog-callback]` red.
- A custom catalog route trusted with the builtin-only omission: only `[catalog-callback]` red (0 external reads).

**Verification (2026-12-11, macOS, load 10-15, through `run.sh`).**
- The four nodes: 4 failed on dev 2bb0e6277d; on head 32fc723d99, 10 passed (N1 now has two params, and the whole `custom_routes` function ran).
- Both files whole at `-n 4`, twice: 65 passed both times. Dev: 4 failed, 60 passed.
- No product module changed, so no product-covering run applies. Two files import `test_console_shared_tool_preparation.py`'s helpers, which are unchanged. On dev, whole at `-n 4`: `test_console_shared_tool_cache.py` passes, and `test_console_snapshot_source_contracts.py` has 5 failures, which are TASK-45830's G9 nodes this branch already settles. On head the two files give 55 passed at `-n 4` (TASK-45830 retired 3 of dev's 58 nodes).
- CI's light selection for the branch, computed with `scripts/ci/tier_policy.py` (`select_changes(changed_paths(2bb0e6277d, 32fc723d99))`): 21 targets, no UI lane, no broad input. Run as `scripts/ci/run_light.py` runs it (one pytest per file, `--timeout=180 --tb=short`, `-n 4` only for Tests/CI, `TLDW_CONFIG_PATH` unset as in CI): all 19 groups exit 0. Tests/CI: 2446 passed, 2 skipped. `test_console_ordinary_tree.py`: 85 passed. `test_console_ssh_custody.py`: 47 passed. `test_console_snapshot_source_contracts.py`: 47 passed. The two touched files: 23 and 42 passed. CI's own run on bf9338e18b (48771977286) failed only these four nodes in that job.
- `ruff check --select F` on both files: clean. `ruff_gate.py`: rc 0. `preflight.sh` (PYTHON 3.12): passed. Tests/Architecture serially (`-p no:xdist --timeout=2400`) on head: 1609 passed, 5 skipped, 0 failed; no ratchet moved, as no product module changed.
<!-- SECTION:NOTES:END -->
