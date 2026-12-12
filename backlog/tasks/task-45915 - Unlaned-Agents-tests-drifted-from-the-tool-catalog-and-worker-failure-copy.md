---
id: TASK-45915
title: Unlaned Agents tests drifted from the tool catalog and worker-failure copy
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-11 12:27'
updated_date: '2026-12-11 16:59'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - tests
dependencies:
  - TASK-45911
priority: medium
references:
  - Tests/Agents/test_library_name_reservation.py
  - Tests/Agents/test_library_tool_provider.py
  - Tests/Agents/test_local_tools_integration.py
  - Tests/Agents/test_denial_provenance.py
  - Tests/Agents/test_canvas_tool_provider.py
  - Tests/Agents/test_local_tool_worker_failure_copy.py
  - Tests/Agents/test_workflow_launch_freshness.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by TASK-45911 (sweep of unlaned test directories, dev 2bb0e6277d, 2026-12-11). These files are on no pull-request lane, so nothing caught them; the config-redirect red (raw_source_selection_changed) hid some of them until TASK-45911 removed it. Each reproduces alone.
- test_library_name_reservation.py::test_library_reservation_is_one_derived_immutable_union and test_library_tool_provider.py::test_direct_catalog_lists_all_24_descriptor_tools: 21 Library descriptors, the tests expect 24.
- test_local_tools_integration.py (7): five find_load_path / todo_create nodes see tool lists that now lead with find_tools/load_tools; two watchlists_progressive_disclosure nodes fail a '' == ' — ' copy pin.
- test_denial_provenance.py::test_new_tool_result_field_does_not_shift_subclass_positionals: a new positional ToolResult field shifts subclass positionals.
- test_canvas_tool_provider.py::test_real_review_batch_does_not_trust_invalid_canvas_owners[copied|lookalike|disabled|stale]: reviewed == [], expected [('canvas_create',)].
- test_local_tool_worker_failure_copy.py::test_goal_stops_after_a_worker_failure_without_confirmed_effects (14): permission_refused, expected unknown_effect (these also raise the config-redirect red; enrolling the file leaves the same 14 red).
- test_workflow_launch_freshness.py::test_exclusion_after_native_preparation_retains_original_unknown_custody: the child exits 1 without the expected marker.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each red node has a named cause, with the commit that changed the behaviour, and the task notes say whether the product or the test is wrong
- [x] #2 Every listed node passes; a product defect is fixed red first with a negative control, and a test re-pin keeps the property the test was written for
- [ ] #3 The files run on a pull-request lane, or the task notes say why not
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce every listed node red on 969bf6e7ce (one -n 4 run of the seven files) and give each its own cause: read the product path it drives, bisect over dev's first-parent history with an own run.sh loop where the cause is not obvious, and name the commit and its intent.
2. Library descriptors: 5dd1077df6 (#2300) retired the three collection tools on purpose and re-pinned the contract test; derive the two counts from `LIBRARY_TOOL_DESCRIPTORS` instead of a new literal.
3. ToolResult positionals: 58131dbdd0 and 7bc9bd4398 added `dispatch_state` and `termination_reason` as positional fields, breaking the compatibility invariant 252fcb8484 pinned. Product fix (keyword-only fields), red first with a negative control; AST-check that no call site passes them positionally.
4. Canvas invalid owners and the seven find/load nodes: #3911 (704454a45e, TASK-44532) refuses unavailable or unoffered tools before review. Canvas: re-pin to the refusal while still proving the invalid owner neither runs nor gets a card. find/load: make discovery genuinely offered (the file's own cost seam) and assert the premise, since the padding specs never selected it.
5. Worker-failure goal nodes: the stub automatic-work context lacks `workflow` and `attempt_kind`, which later commits read; model the real `AutomaticWorkContext` fields so the worker failure is reached, and check the product still reports `unknown_effect` after exactly one worker call.
6. Workflow launch freshness: 6125fbc5b8 moved `launch` into `agent_native_execution._workflow_launch_result`; point the probe there and confirm the journey's later lines pass.
7. Verify: listed nodes alone, Tests/Agents at -n 4 twice, covering runs on base vs head for files importing agent_models, Tests/Architecture serially, preflight, ruff F, ruff_gate. Lanes: list entries for the coordinator, no workflow edits.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
One product fix plus six test re-pins on branch `arch/bl-agents-app-reds`, based on 969bf6e7ce (the #4089 head, on dev 2bb0e6277d). All 29 listed nodes were red at 969bf6e7ce and are green on this branch, both alone (`-p no:xdist`, one process per node) and in the directory runs. Causes were found by reading the product path, and where needed by bisecting dev's first parents with my own run.sh loop.

**Per node (cause, commit that changed it, and whether the product or the test is wrong):**
- `test_denial_provenance.py::test_new_tool_result_field_does_not_shift_subclass_positionals`. **Product.** 252fcb8484 (#2665) pinned the invariant that a new `ToolResult` field never shifts a subclass's own positionals. 58131dbdd0 (#2946, 2026-10-02) then added `dispatch_state` as a positional field, and 7bc9bd4398 (2026-10-11) did the same with `termination_reason`. The subclass's first own field moved into `dispatch_state` (`'' == 'child'`). Fix: both fields are `kw_only` in `agent_models.py`. An AST scan of `tldw_chatbook/` and `Tests/` found no call that passes them positionally: every call that constructs `ToolResult`, `SpawnAdmissionReplay`, `SpawnAdmissionRefusal`, `MessageToolResult` or the test's `ChildResult` with 5 or more positionals or a starred argument is listed, and only the test's `ChildResult` does so.
- `test_library_name_reservation.py::test_library_reservation_is_one_derived_immutable_union` and `test_library_tool_provider.py::test_direct_catalog_lists_all_24_descriptor_tools`. **Test.** 5dd1077df6 (#2300, 2026-09-01) retired the three collection tools on purpose and re-pinned `Tests/Library/test_library_tool_contract.py` to 21. The counts now derive from `LIBRARY_TOOL_DESCRIPTORS`, non-empty: the catalog has one entry per descriptor, and the reservation is the descriptors plus the RAG name. The name-list and set equalities stay as they were. The second node is renamed to `test_direct_catalog_lists_every_descriptor_tool`.
- `test_canvas_tool_provider.py::test_real_review_batch_does_not_trust_invalid_canvas_owners[copied|lookalike|disabled|stale]`. **Test.** #3911 (704454a45e, TASK-44532, landed 48f1e63f56 on 2026-12-03) refuses a tool that does not resolve before review. Bisect: d79ac23350 green, 48f1e63f56 red. The test pinned the old order, with a review card first and the refusal at dispatch. It now pins:
  - the name does not resolve;
  - no review and no approval step;
  - one `tool_result` of `ERROR: Tool not permitted: canvas_create`, outcome `blocked`;
  - the coordinator never ran.

  The test still proves its point: an invalid owner is never trusted with a reviewless mutation.
- `test_local_tools_integration.py` (5 find/load/todo nodes and 2 watchlists nodes). **Test.** Same commit and bisect as Canvas. The tests' premise was false: discovery was never offered. Only allowed schemas are costed, so the `fs_pad_*` padding specs added nothing. At d79ac23350 none of the 7 runs offered find_tools, and the scripted find_tools/load_tools calls worked only because they dispatched by name. Since #3911 an unoffered tool is refused before review, which produced the tool-list and `' — '` copy mismatches. The `_extra_schema_cost_specs` padding is gone. A `discovery_by_cost` fixture makes the allowed schemas cost more than direct disclosure may spend; it uses the seam `test_mcp_registered_last_remains_reachable_through_discovery_and_approval` already uses. Each test now also asserts `_offered_discovery(chat)`, so the premise is checked, not assumed.
- `test_local_tool_worker_failure_copy.py::test_goal_stops_after_a_worker_failure_without_confirmed_effects` (14 nodes). **Test.** The goal context was a `SimpleNamespace` stub with neither `workflow` nor `attempt_kind`:
  - 03a5b2a69b reads `automatic.workflow` on every dispatch (workflow task scope);
  - e9e3587a24 reads `attempt_kind` in fs_write's workflow-phase CAS;
  - both landed with #3480 (e10ce63fe8, 2026-11-11). The merge is red and its first parent 7775edb567 is green.

  The `AttributeError` refused the call before the worker ran, so the result was `blocked`, which the runtime reports as `permission_refused`. The stub now carries the real `AutomaticWorkContext` fields (`attempt_kind="goal_iteration"`, `workflow=None`). The product then reports `unknown_effect` after exactly one worker call, the classification the test exists for, so this is not a product regression.
- `test_workflow_launch_freshness.py::test_exclusion_after_native_preparation_retains_original_unknown_custody`. **Test.** 6125fbc5b8 (#3480) moved the `launch` closure from `AgentService._workflow_launch_result` into `agent_native_execution._workflow_launch_result`. The child's probe looked it up in the old place and exited 1, so the test landed red in #3480. The probe now reads it from the new module. The child prints `G_EXCLUDED_PATH_RETAINED_ORIGINAL_CUSTODY`, and every later assertion runs and passes.

**Negative controls.** Each one is a temporary mutation, run through run.sh at -n 4 and then restored from HEAD; each re-pinned node goes red on the property it pins:
- `dispatch_state` back to positional: the denial node is red (`'' == 'child'`). The same happens with `termination_reason` back to positional.
- The Library catalog drops one descriptor: `20 == 21`. The reservation drops the RAG name: `21 == 21 + 1`.
- Revert #3911's `hook_run is not None or self.review_tool_calls is not None` gate to `hook_run is not None`: the 4 Canvas nodes are red (`[('canvas_create',)] == []`), and the 7 find/load nodes stay green, because with discovery offered they pass either way. With the gate reverted and the `discovery_by_cost` body emptied, all 7 are red on `_offered_discovery`.
- `dispatch_state == "uncertain"` no longer maps to `UNKNOWN_EFFECT`: all 14 goal nodes are red (`'done' == 'stuck'`).
- `agent_native_execution` stops recording the bound activity claim: the freshness node is red.

**Profile re-check (asked for in TASK-45911).** I ran `test_local_tool_worker_failure_copy.py` serially with `-v -s`, as is and with a temporary file-level `bootstrap_profile` marker. Both runs give 75 passed.

The swallowed `raw_source_selection_changed` signature appears only in the plain run: 798 debug lines, from the 14 `test_worker_failures_with_changing_paths_stop_before_another_model_call[*-fs_read-*]` nodes. In those nodes `Utils/sensitive_paths` cannot resolve the user data dir. It skips the three MCP-store deny entries, which are additive coverage. None of the 14 repaired goal nodes emits it.

Enrolling would change no outcome and would trade the per-test sandbox for the shared bootstrap profile, so the file stays unenrolled. `Tests/conftest.py` is owned by #4089.

**Verification.**
- Tests/Agents + Tests/App at -n 4, twice on head: 6299 passed, 9 skipped, 0 failed in both passes
- Base 969bf6e7ce, same dirs: 32 failed, exactly the listed nodes (29 Agents + 3 App), 6267 passed
- Covering run of the 155 files outside Agents/App/Architecture that import `agent_models`/`ToolResult`: 6085 nodes, run with `-v -n 4 --timeout=900` on head and on base 969bf6e7ce. No node is red on head only. The two failing sets match except for the two notification nodes of `Tests/Chat/test_console_skill_script_confirm.py`. Both are flaky on both trees. On base they were red in the first pass and in the rerun, and green in the second pass. On head they were green in the first pass, and one of them was red in the rerun and in the second pass. The failure is a missing Console notification (`[] == ['A Console session needs confirmation to run a skill script. ...']`), not a field-order error. Both covering runs stalled at the same point that exists before this change: the gateway-blocked asyncio tests in `test_console_turn_library_authority.py` each wait out the whole timeout. I stopped both runs at 6055/6085. I then ran the 30 nodes they never reached (8 in `test_console_turn_library_authority.py`, 22 in `test_console_turn_resend.py`) at `--timeout=180` on both trees: the same 4 library-authority nodes are red on both, and the rest pass. About 355 other reds exist on base and head alike (mostly Chat/Console fleet-wake, archive-recovery and turn tests), and none of them is in this task's scope. A second full pass on both trees (`-n 4 --timeout=180`, 6085 nodes) gave 361 reds on head and 360 on base. Across all runs, no node was red on head without also being red on base (362 distinct ids each); the one-node difference is the flaky skill-script-confirm node above
- Tests/Architecture, serial: 1609 passed, 5 skipped on head and on base 969bf6e7ce (`-p no:xdist --timeout=2400`)
- preflight: all derived-artifact checks pass
- `ruff check --select F` on the touched files is clean.
- `Tests/lint/ruff_gate.py`: 1065 findings, identical on base and head.

**AC #3 (lanes), handed to the coordinator; no workflow edits here.** None of the seven files runs on a pull-request lane (no entry in `.github/workflows/derived-artifacts.yml` or in `FAST_LANE_TARGETS`). Entries needed:
- `Tests/Agents/test_library_name_reservation.py`
- `Tests/Agents/test_library_tool_provider.py`
- `Tests/Agents/test_local_tools_integration.py`
- `Tests/Agents/test_denial_provenance.py`
- `Tests/Agents/test_canvas_tool_provider.py`
- `Tests/Agents/test_local_tool_worker_failure_copy.py`
- `Tests/Agents/test_workflow_launch_freshness.py`

Each entry also needs its `FAST_LANE_TARGETS` row in `Tests/CI/test_ci_queue_pressure_contract.py`.

**Files.**
- `tldw_chatbook/Agents/agent_models.py`
- `Tests/Agents/test_denial_provenance.py` (unchanged; it now passes)
- `Tests/Agents/test_library_name_reservation.py`
- `Tests/Agents/test_library_tool_provider.py`
- `Tests/Agents/test_canvas_tool_provider.py`
- `Tests/Agents/test_local_tools_integration.py`
- `Tests/Agents/test_local_tool_worker_failure_copy.py`
- `Tests/Agents/test_workflow_launch_freshness.py`
<!-- SECTION:NOTES:END -->
