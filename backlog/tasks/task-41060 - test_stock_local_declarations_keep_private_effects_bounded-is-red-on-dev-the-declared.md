---
id: TASK-41060
title: "test_stock_local_declarations_keep_private_effects_bounded is red on dev: the declared maximum misses the skills gate"
status: Done
assignee:
- '@claude'
created_date: 2026-11-15 02:03
updated_date: '2026-12-11 00:40'
labels:
- follow-up
- architecture-review-2026-10-25
- tests
- console
- ssh
priority: low
references:
- Tests/Chat/test_console_ssh_custody.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/Chat/test_console_ssh_custody.py::test_stock_local_declarations_keep_private_effects_bounded[ssh_console0-False-False]` fails on dev ecad404bd4 (2026-11-15) (bootstrap profile, `-n 4`) with "maximum missed the actual skills/runtime gate", an assertion on the turn's `WorktreeFootprint`. The architecture-review fleet runs on dev beab5c1e4e (2026-11-13) saw it red too.

In the same runs, all six params of `test_unknown_peer_proof_keeps_original_model_worker_and_storage` timed out in their 40 s child pytest. TASK-40716 (parked workers that nothing completes) is the likely reason a child cannot exit, so those nodes are left to it. Their leaked helper processes are TASK-41030.

If the product is wrong, an SSH-backed turn can touch a source its declared maximum does not include. The file runs on no PR lane.

**Addendum (2026-11-19, TASK-41655): three more ssh-custody nodes red on dev d0486978dd with the same cause (in the test rig the MCP capture is never witnessed, so the footprint is marked opaque; console_ordinary_tree.py ~486-507).**
- `Tests/Chat/test_console_ssh_custody.py::test_caller_snapshot_cannot_prove_mcp_footprint_is_bounded[True-ssh_console0]`
- `Tests/Chat/test_console_ssh_custody.py::test_changed_original_provider_callback_refuses_after_enqueue[handler]`
- `Tests/Chat/test_console_ssh_custody.py::test_original_local_virtual_source_and_roots_are_in_initial_maximum[False-ssh_console0]`
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The task notes say whether the product or the test is wrong, and name the commit
- [x] #2 The node passes on dev; a fixed product defect is shown red first
<!-- AC:END -->

## Implementation Plan

1. Run the named node and the three addendum nodes on dev 9fc2b5ae5b. Then run them where the tests entered dev, to name the commit.
2. Trace why the footprint is opaque: instrument `original_mcp_capture_matches` and the rig's MCP source.
3. Decide product vs test against ADR-285. Fix only if the fix neither loosens an assertion nor needs an architecture call.
4. Round 2 (coordinator's engineering ruling, informed by review):
   - Nodes 2 and 3: expect what ADR-285 requires (the refusal, and the earlier handler check's copy).
   - Nodes 1 and 4: give their bounded params a bound stock MCP source with the built-in tools denied. Never xfail or skip.

## Implementation Notes

**Verdict (AC#1): the tests and their rig were wrong; the product applies ADR-285's custody rules.**

Commits:
- Nodes 1, 2 and 4 were added by 11d71e5db5 ("Integrate ordinary Console physical ownership", 2026-11-02).
- Node 3 was added by 636e0e162d ("retain native SSH request custody through physical return", 2026-11-02), an ancestor of 11d71e5db5. It went red once the ordinary tree's own handler check (11d71e5db5, 064d5cb014) began refusing first.
- All four reached dev with #3480 (e10ce63fe8, 2026-11-11) and were red there. The same 4 failed, with the same messages, at e10ce63fe8, at #3480's head fe08463ab1, and at dev 9fc2b5ae5b. 11d71e5db5 alone does not import (`NameError: get_canvas_execution_enabled`).

**Mechanism.** The ssh rig builds on `mcp_case`, whose `LocalMCPControlService` serves a custom manifest (`manifest_provider=dict`) from a store outside the profile's data folder.
- With the custom manifest, `_mcp_metadata_is_closed` is False, so the capture stays pending (`_capture_stays_pending`, 741178bb39), and pending makes the footprint OPAQUE.
- With the stock manifest but an unbound store, `standard_console_sources` is False. The controller then takes the synchronous capture, which always reports `mcp_definition_complete=False`, so `original_mcp_capture_matches` never witnesses it and the footprint is OPAQUE.
- ADR-285 ("MCP selection custody") requires exactly this: "unqualified/custom sources remain OPAQUE" and "caller-supplied values alone never prove exclusion".

**Changes (AC#2), all in `Tests/Chat/test_console_ssh_custody.py`.** No assertion was dropped.
- **Node 2** (`test_caller_snapshot_cannot_prove_mcp_footprint_is_bounded[True-ssh_console0]`): the test now expects the refusal. Changing a pending capture's detached `mcp_definition_complete` raises "Original MCP capture source is unavailable; send again." (11d71e5db5), and no tree or model payload follows. ADR-285 says a changed detached field needs "fresh capture/refusal"; refusal is the stronger form of the test's own claim.
- **Node 3** (`test_changed_original_provider_callback_refuses_after_enqueue[handler]`): the copy is now pinned per param. `handler` expects "ordinary local handler source changed"; the other three keep "original SSH". The safety assertions are unchanged: `not invoked`, no SSH call, and `tool_workers == 0`.
- **Nodes 1 and 4** (`test_stock_local_declarations_keep_private_effects_bounded[ssh_console0-False-False]`, `test_original_local_virtual_source_and_roots_are_in_initial_maximum[False-ssh_console0]`): their bounded params now call a new `use_bound_stock_mcp(h, request)`.
  - It replaces the rig's MCP store and permission store with stores in the selected profile's data folder, so they bind to backup custody, and with the real `_default_manifest_provider`.
  - It denies every built-in MCP tool and re-grants the fixture's session grants.
  - It asserts, unpatched, `standard_console_sources(service)` and `_mcp_metadata_is_closed(service)`. The second binds to the real `MCP/server.py` manifest identity.
  - Node 1 also asserts that the captured `mcp_definition_maximum` is empty.
  - These two params remain the only proof in the ssh rig that a turn can be admitted with a bounded footprint.
  - Its stores sit in the bootstrap profile that every test in the process shares, and conftest restores only that profile's `config.toml`. In round 2 the helper left `mcp_permissions.json`, with 33 denies, behind (review round 2, I2). It now saves both store files first and restores them with `request.addfinalizer`, unlinking any that were absent, as the `hook_file` fixture does.
    - Victims, one process (`-p no:xdist`): both bounded nodes, then `Tests/UI/test_console_mcp_catalog_anchor.py` and `Tests/UI/test_console_send_without_mcp_store.py`. The round-2 rig (537bc6b28d) gave 8 failed, 36 passed; the fixed helper gave 44 passed.
    - Profile dump (every file under `TLDW_TEST_CONFIG_ROOT`) before and after both bounded nodes: on the round-2 rig `mcp_permissions.json` appears; with the fix nothing does but the empty `config.toml.lock` and `hook_permissions.json.lock`. Those two also appear around an opaque param that never calls the helper, so they come from the existing `hook_file` and config rig, not this change.

**Negative controls**, on head with `-n 0`:
- Helper without the built-in deny: both bounded params fail (`ValueError: composition mode requires an unresolved MCP maximum`).
- `_capture_maximum` forced to return OPAQUE: both fail (`maximum missed the actual skills/runtime gate`, and `all(...)` False).

**Results.** The 4 tests, all 11 params, on head with `-n 4`: 11 passed. Whole-file runs: the whole file on head with `-n 4`, run twice, gave 46 passed both times. Dev 9fc2b5ae5b gives 4 failed (exactly these four nodes) and 42 passed.

**Follow-up for the coordinator (not filed): the opaque-expecting params are vacuous in this rig.** `[ssh_console1-True-False]` (skills), `[ssh_console2-True-True]` (custom `_default_specs`) and node 4's `[True-ssh_console0]` (custom `VirtualCliProvider`) pass only because the custom MCP source keeps every turn OPAQUE. Under `use_bound_stock_mcp` all three are admitted bounded (`assert False is True`).
- The skills param matches the TASK-40715 owner decision: skill availability is bounded and widens on use. Its expectation is stale.
- The two custom-factory params need a decision. ADR-285 says "Unknown factory/spec/handler/service identities require OPAQUE; a caller-set effect field never proves boundedness". The early maximum reads `native_worktree_effects()` and never checks the `_default_specs` or `VirtualCliProvider` identity. Probe: dev base plus this rig applied to every param, `-n 0`, with the opaque assertions replaced by prints.
  - Node 1's custom `_default_specs` ran once, under the bounded tree (`constructions 1 [False]`).
  - Node 4's custom `VirtualCliProvider` was built under the bounded tree, and its read returned the file body.
  - So once the MCP source is stock, a replaced factory runs under a bounded claim. Either the early maximum should check those identities (a product change), or these expectations change (an ADR call). That decision is outside this task's criteria.

**Files:** `Tests/Chat/test_console_ssh_custody.py`.
