---
id: TASK-43747
title: "Eleven async MCP snapshot tests pin a composer API or loop behaviour dev does not have"
status: To Do
assignee: []
created_date: '2026-11-30 23:53'
updated_date: '2026-11-30 23:53'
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
- [ ] #1 Each of the eleven has a verdict with evidence (stale test or product defect)
- [ ] #2 Stale tests are updated with their assertions kept or retired naming the commit; product defects are fixed with these tests as pins
- [ ] #3 Their strict xfail marks are gone
<!-- AC:END -->
