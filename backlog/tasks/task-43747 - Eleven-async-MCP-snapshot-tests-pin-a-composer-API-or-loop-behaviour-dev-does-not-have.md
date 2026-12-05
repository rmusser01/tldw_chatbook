---
id: TASK-43747
title: "Eleven async MCP snapshot tests pin a composer API or loop behaviour dev does not have"
status: Done
assignee:
- '@claude'
created_date: '2026-11-30 23:53'
updated_date: '2026-12-04 07:05'
labels:
- follow-up
- tests
- console
- performance
priority: medium
references:
- Tests/Chat/test_console_async_mcp_snapshot.py
- Tests/MCP/test_external_catalog_worker_ownership.py
- tldw_chatbook/Chat/console_provider_composition.py
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in round 30 (TASK-42656). Eleven nodes of `Tests/Chat/test_console_async_mcp_snapshot.py` are red on dev a1e85a8fc9 in each of four runs. The seven that remain (items 2-4) are strict xfails naming this task, each with the exception it raises; item 3's product cause is fixed.

1. **Retired in round 30 (TASK-42656), 4 stale tests, red from birth:** `test_local_async_composer_retains_native_custody_and_refuses_changed_owner[cancel|path|session|app_config]` called `ConsoleChatController._compose_local_provider_async`, which `git log -S` finds in no commit under `tldw_chatbook/`. It came only with this test in 3e618d7119 (2026-10-15, a wip checkpoint). The async composer that exists (`_compose_agent_request_providers`) reads the permission state on the loop (item 2), so the custody it pinned has nothing to port to.
2. **Product-defect candidates: native reads on the event loop (2).**
   - `test_actual_async_local_composer_reads_switch_off_loop` fails "actual async local composer blocks on native permission state": `_compose_agent_request_providers` reads `MCPPermissionStore._load_locked` on the loop thread.
   - `test_queue_capture_reads_native_mcp_sources_off_caller_loop` fails "actual queue caller still blocks on native MCP source reads".
   - Both pin TASK-36161's ownership rule (native reads on a worker). Confirm on the mounted route before calling them defects.
3. **Fixed in round 30's review round 2 (product), and the case recorded as stale (1):** `test_async_snapshot_joins_sources_and_composes_on_actual_loop[True]`.
   - **The defect:** it failed with `AttributeError: 'function' object has no attribute 'args'`. `capture_mounted_configuration_owned` read `adapter.args[0]` before any stock check, and `still_stock` read `adapter.func` directly. The docstring promises "custom producers retain fallback". The app never hit this, because wiring.py installs the stock `partial`.
   - **The fix:** `still_stock` reads `getattr(adapter, "func", None)`, and the mounted capture calls it before touching `.args`, so a custom provider declines to the fallback.
   - **Its pins:**
     - `test_a_custom_scratch_provider_is_not_stock_and_raises_nothing`, red with the fix reverted (`'function' object has no attribute 'func'`).
     - `test_mounted_capture_declines_a_plain_function_scratch_provider` (review round 3), which calls `capture_mounted_configuration_owned` directly and expects None. With only the early return removed it fails with `'function' object has no attribute 'args'`.
   - **Why the case stays a strict xfail (`raises=AssertionError`):** its owner has a plain-function scratch provider, so it now takes the synchronous fallback, whose MCP maximum is empty (`set() == {...}`). The case pins the mounted route for an owner the app does not build. It goes when the case gets a stock partial on a real screen (as TASK-43746's fixture needs) or is retired.
4. **Not traced (4):**
   - `test_async_maximum_rejects_equal_callable_in_retained_binding_slot[inventory|permission_marker]` and `test_async_maximum_rejects_replaced_inventory_callback_during_native_read` fail with `RecoveryRequired: console_snapshot_owner_changed`, raised in `Tests/MCP/test_external_catalog_worker_ownership.py`'s helpers (TASK-42575).
   - `test_actual_queued_capture_rejects_replaced_controller_before_queue_or_draft_commit` fails with `assert False`.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each of the eleven has a verdict with evidence (stale test or product defect)
- [x] #2 Stale tests are updated with their assertions kept or retired naming the commit; product defects are fixed with these tests as pins
- [x] #3 Their strict xfail marks are gone
<!-- AC:END -->

## Implementation Plan

1. Item 2: run both native-read nodes' subjects on the mounted route (stock composer, stock queue caller from the mounted fixture). If the product reads `MCPPermissionStore._load_locked` or the queue caller's native sources on the loop there, fix it test-first with these tests as pins; otherwise record the test as stale and move it to the route the product builds, keeping its assertions.
2. Item 3: give `test_async_snapshot_joins_sources_and_composes_on_actual_loop[True]` the stock partial on a real (mounted) screen, or retire it naming the commit.
3. Item 4: trace each of the four with `--runxfail` tracebacks; fix the test or the product accordingly.
4. Remove the strict xfails; run the covering set.

## Implementation Notes

Verdicts, by item (evidence: `--runxfail` tracebacks on dev 6b4da075a2 at `-n 2`, then the same nodes on the mounted fixture of TASK-43746).

**Item 1** was retired in round 30 (no change).

**Item 2, both stale; no product defect on the mounted route.**
- `test_actual_async_local_composer_reads_switch_off_loop`: it replaced `_compose_mcp_provider` with a custom function, and a custom composer keeps the local provider's own switch read on the loop by design (`console_run_start_tools.capture_run_tool_read` shares the run-start read only with stock compositions). On the mounted Console with the stock composer, a probe saw exactly one `MCPPermissionStore._load_locked` call, on a worker thread (`_load_in_owned_scope < read < _checked_read < read_permission_payload < invoke < run < _worker`). The test now runs there, assertions kept. Negative control: with `capture_run_tool_read` returning its unshared read (the local provider reads the switch itself), it is red: two permission reads instead of one.
- `test_queue_capture_reads_native_mcp_sources_off_caller_loop`: it called `queue_prompt` with no configuration, whose synchronous capture a managed Console refuses ("Console preparation source unavailable"). Every product caller passes the configuration the prompt queue prepared (`dispatch`'s queue branch, the received route). The test now drives that caller on the mounted Console (`_capture_configuration_for_dispatch`, then `queue_prompt(configuration=...)`); one off-loop read of each source, assertions kept. Negative control: with the preparation's native read run inline, it fails "actual queue caller still blocks on native MCP source reads".

**Item 3, retired:** the `[True]` case of `test_async_snapshot_joins_sources_and_composes_on_actual_loop`. Since 186cc4ad94 a mounted capture takes only the stock scratch partial and since dff9a24a5e a custom one declines to the fallback; on a real screen the managed Console leaves the case's custom manifest pending (11d71e5db5), so the maximum it asserted (`sample_builtin`) exists on no route the app builds. The mounted route's off-loop reads are pinned by `test_actual_screen_wiring_prepares_native_mcp_sources_off_ui_loop`. A comment at the test names the commits; `[False]` keeps running (its node id loses the parameter; nothing pins it).

**Item 4, traced, all stale.**
- `test_async_maximum_rejects_replaced_inventory_callback_during_native_read` and `..._equal_callable_in_retained_binding_slot[inventory|permission_marker]`: the capture raises `RecoveryRequired('console_snapshot_owner_changed')` from the controller's own currentness check (`stock_mcp and not standard_console_sources(service)`, added in 077e5bfa09), not from the catalog helpers: replacing a source method makes the stock sources stop qualifying, and the capture is refused. The tests came from the 3e618d7119 checkpoint, which returned an empty maximum. They now expect the refusal and keep "the replacement never ran" and the lease assertions (the equal-callable replacement raises if called).
- `test_actual_queued_capture_rejects_replaced_controller_before_queue_or_draft_commit`: the unmounted fixture of TASK-43746 (`_worker_entered` never saw a native read). On the mounted fixture it passes unchanged.

All strict xfails naming TASK-43747 are gone. File: Tests/Chat/test_console_async_mcp_snapshot.py.

**Review round 2.** `Tests/UI/test_console_runtime_ownership.py` waits of 5 s (and one 10 s) in `native_acceptance_consumes_only_open_target_revision`, `cold_native_start_commits_both_receipts` and `accepted_agent_chat_start_has_visible_stop_in_mounted_target` are 30 s condition waits (they failed at load in 2 of 3 `-n 2` rounds at head, 1 of 2 at base); assertions unchanged. The file passed 3 of 3 at `-n 2` with the other changed files.

**Review round 3 (r31 mcpsend fix 3).** Tests/UI/test_console_runtime_ownership.py: every remaining positive wait (1, 2, 5 and 10 s event/task/pump waits) is now a 30 s hang guard, assertions unchanged (the 0.5 s and the 5 s "must not happen" scans stay: they bound absence). Tests/UI/test_console_mcp_approval.py comment: the earlier failure at load ~90 was with the old 10 s waits; 30 s is the hang guard. The sandboxed lane comment carries the 49b77a94e0 measurement (head 257.0/232.5 s, base 149.3/143.2 s). Green at load 10-25: 248 passed, 1 xfailed over the upgrade, worker-ownership, runtime-ownership and send-draft files at -n 2.
