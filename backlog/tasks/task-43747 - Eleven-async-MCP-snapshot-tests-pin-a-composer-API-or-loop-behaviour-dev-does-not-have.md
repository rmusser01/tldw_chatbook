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
Found in round 30 (TASK-42656). Eleven nodes of `Tests/Chat/test_console_async_mcp_snapshot.py` are red on dev a1e85a8fc9 in each of four runs. They are strict xfails naming this task.

1. **Stale tests, red from birth (4):** `test_local_async_composer_retains_native_custody_and_refuses_changed_owner[cancel|path|session|app_config]` call `ConsoleChatController._compose_local_provider_async`.
   - `git log -S` finds that name in no commit under `tldw_chatbook/`; it came only with these tests (3e618d7119, 2026-10-15, a wip checkpoint).
   - The current API is `_compose_agent_request_providers` (async), which calls the synchronous `_compose_local_provider`.
   - Update them to it with the same four owner changes, or retire them naming 3e618d7119.
2. **Product-defect candidates: native reads on the event loop (2).**
   - `test_actual_async_local_composer_reads_switch_off_loop` fails "actual async local composer blocks on native permission state": `_compose_agent_request_providers` reads `MCPPermissionStore._load_locked` on the loop thread.
   - `test_queue_capture_reads_native_mcp_sources_off_caller_loop` fails "actual queue caller still blocks on native MCP source reads".
   - Both pin TASK-36161's ownership rule (native reads on a worker). Confirm on the mounted route before calling them defects.
3. **Not traced (5):**
   - `test_async_snapshot_joins_sources_and_composes_on_actual_loop[True]`, `test_async_maximum_rejects_equal_callable_in_retained_binding_slot[inventory|permission_marker]` and `test_async_maximum_rejects_replaced_inventory_callback_during_native_read` fail with `RecoveryRequired: console_snapshot_owner_changed`, raised in `Tests/MCP/test_external_catalog_worker_ownership.py`'s helpers (TASK-42575).
   - `test_actual_queued_capture_rejects_replaced_controller_before_queue_or_draft_commit` fails with `assert False`.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each of the eleven has a verdict with evidence (stale test or product defect)
- [ ] #2 Stale tests are updated with their assertions kept or retired naming the commit; product defects are fixed with these tests as pins
- [ ] #3 Their strict xfail marks are gone
<!-- AC:END -->
