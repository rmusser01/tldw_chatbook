---
id: TASK-41060
title: "test_stock_local_declarations_keep_private_effects_bounded is red on dev: the declared maximum misses the skills gate"
status: In Progress
assignee:
- '@claude'
created_date: 2026-11-15 02:03
updated_date: '2026-12-10 21:29'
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
- [ ] #2 The node passes on dev; a fixed product defect is shown red first
<!-- AC:END -->

## Implementation Plan

1. Run the named node and the three addendum nodes on dev 9fc2b5ae5b. Then run them where the tests entered dev, to name the commit.
2. Trace why the footprint is opaque: instrument `original_mcp_capture_matches` and the rig's MCP source.
3. Decide product vs test against ADR-285. Fix only if the fix neither loosens an assertion nor needs an architecture call.

## Implementation Notes

**Verdict (AC#1): the tests are wrong; the product applies ADR-285's custody rules.** All four nodes came from 11d71e5db5 ("Integrate ordinary Console physical ownership", 2026-11-02) and reached dev with #3480 (e10ce63fe8, 2026-11-11). They were red the day they landed and never green on dev:
- the same 4 failed, with the same messages, at e10ce63fe8, at #3480's own branch head fe08463ab1, and at dev 9fc2b5ae5b;
- 11d71e5db5 alone does not import (`NameError: get_canvas_execution_enabled`).

**Mechanism, nodes 1 and 4** (`test_stock_local_declarations_keep_private_effects_bounded[ssh_console0-False-False]`, `test_original_local_virtual_source_and_roots_are_in_initial_maximum[False-ssh_console0]`). The ssh rig builds on `mcp_case`, whose `LocalMCPControlService` uses `manifest_provider=dict` (probe: `default_provider False`). The rig's MCP metadata is therefore never "closed" (`_mcp_metadata_is_closed`), so every capture outside native custody stays pending (`_capture_stays_pending`, from 11d71e5db5), even a stock Send with no caller configuration (probe: `mcp_capture_pending True`). `admit_ordinary_turn` then finds no witness for a non-pending capture (`original_mcp_capture_matches` returns False on its first check), and `_capture_maximum` marks the footprint opaque for the pending capture. The pending capture is later resolved under custody, but the admitted opaque claim is not narrowed. ADR-285 (MCP selection custody, Task8D2) says "unqualified/custom sources remain OPAQUE" and "caller-supplied values alone never prove exclusion", so `opaque=True` is the documented outcome for this rig. The other params of the same tests expect opaque and pass.

**Node 2** (`test_caller_snapshot_cannot_prove_mcp_footprint_is_bounded[True-ssh_console0]`). The test changes the detached `mcp_definition_complete` of a pending capture. `admit_ordinary_turn` refuses with "Original MCP capture source is unavailable; send again." because the witness no longer matches the changed field. ADR-285 says changed detached fields require "fresh capture/refusal". The test expects acceptance with an opaque footprint; the product's refusal is the fail-closed reading.

**Node 3** (`test_changed_original_provider_callback_refuses_after_enqueue[handler]`). The swapped handler is refused before it runs: the test's own `not invoked`, `no SSH call` and `tool_workers == 0` assertions pass. Only the copy pin fails. The earlier ordinary-tree check (`Agents/ordinary_tree.py`, "ordinary local handler source changed", from 11d71e5db5 / 064d5cb014) catches it before the SSH executor check that the `"original SSH"` assertion expects.

**AC#2 not met.** Making these nodes pass without loosening them means rebuilding the rig so nodes 1 and 4 run against a stock MCP source with closed metadata, and so node 2's capture is not pending. That is a test redesign. Probe on dev: pointing the ssh rig's `LocalMCPControlService` at the stock `_default_manifest_provider` makes the capture non-pending, but the stock manifest brings built-in MCP rows (`builtin:tldw_chatbook::chat_with_llm`, `::update_character`). Node 1 stays opaque, node 4 stays red, and `test_caller_snapshot_cannot_prove_mcp_footprint_is_bounded[False-ssh_console0]`, green before, turns red (`assert not ...mcp_definition_maximum`). The probe was reverted. The alternative, rewriting the expectations, would narrow what the tests prove. Both are left to the coordinator; no code changed.
