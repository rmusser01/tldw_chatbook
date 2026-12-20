---
id: TASK-45712
title: Add irreversible one-way door floor to Console permissions and hooks
status: Done
assignee: []
created_date: '2026-12-14T04:30:00Z'
labels:
  - console
  - permissions
  - hooks
  - security
dependencies: []
references:
  - Docs/Architecture/console-run-hooks.md
  - Docs/Architecture/mcp-hub.md
  - backlog/decisions/325-workspace-assistant-defaults.md
  - backlog/decisions/345-console-run-hooks.md
  - backlog/decisions/416-console-one-way-door-permission-floor.md
  - https://www.youtube.com/watch?v=O_zcc6Xl12g
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Workspace permission profiles (ADR-325) and deny-only `PreToolUse` hooks (ADR-345) let users narrow tool execution, but broad session or workspace "Allow always" grants can still inadvertently cover high-impact, irreversible actions (such as destructive deletes, git force-push/hard-reset, database drops, or external sends/publishes).

Introduce an explicit, non-bypassable **one-way door** safety floor across Console permissions, workspace profiles, and hooks so irreversible operations always require explicit per-call human confirmation (or explicit deny), regardless of broader session or profile auto-allow grants. Requires an ADR amendment to ADR-325 / ADR-345.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 An ADR (or amendment to ADR-325 / ADR-345) defines the one-way door classification taxonomy, precedence rules, and non-bypassability guarantee before implementation begins.
- [x] #2 Classified irreversible tool invocations (across local tools, git/shell wrappers, and MCP tools tagged or matched as destructive/irreversible) cannot be silently auto-approved by wildcard or session "Allow always" grants and always pause for explicit per-call confirmation (or deny if policy forbids).
- [x] #3 Settings → Tools & MCP → Permissions and Console approval cards clearly label one-way door actions and explain why explicit confirmation is required.
- [x] #4 Unit and integration tests verify that broad allow rules, workspace assistant defaults, and `PreToolUse` hooks cannot weaken or bypass the one-way door floor, while reversible actions preserve existing approval ergonomics.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
- **ADR:** `backlog/decisions/416-console-one-way-door-permission-floor.md` (amends `ADR-325` and `ADR-345`; `SCHEMA_VERSION` stays `1`).
- **Design spec:** `Docs/superpowers/specs/2026-12-14-console-one-way-door-floor-design.md`
- **Implementation plan:** `Docs/superpowers/plans/2026-12-14-console-one-way-door-floor.md`
- **Deliverables:**
  - `tldw_chatbook/MCP/one_way_door.py` — lazily imported, UI-free single-source-of-truth Layer-A/Layer-B classifier (`destructive_tool`, `destructive_delete`, `git_irreversible`, `database_destructive`, `external_publish_or_send`), thread-safe single-use `OneWayDoorStampStore` bound to `(run_id, call_id)` + canonical args fingerprint with unconditional `discard_call`, `coerce_one_way_door_verdict`, and batch review helpers (`stamp_mcp_review_batch`, `stamp_one_way_door_rows`).
  - `tldw_chatbook/MCP/hub_tool_catalog.py`, `tldw_chatbook/MCP/permission_store.py`, `tldw_chatbook/MCP/permission_prompt_reducer.py` — MCP `annotations.destructiveHint` propagation to `HubTool.tags` before the 5-tag cap (without touching `_HUB_TOOL_CONSTRUCTION_ANCHOR`), `ONE_WAY_DOOR_TAGS` + `EffectiveToolState.one_way_door` floor across `resolve_effective_state` / `resolve_builtin_state` / `resolve_effective_state_by_key` / `arg_rule_allows` (preserving explicit `deny` and `SCHEMA_VERSION = 1`), and `"one-way-door-floor"` exclusion in prompt suggestions.
  - `tldw_chatbook/Agents/raw_shell_tool_provider.py`, `mcp_tool_provider.py`, `local_tool_provider.py`, `local_approval_state.py`, `local_tool_dispatch.py`, `builtin_tool_gate.py`, `tool_catalog.py`, `agent_runtime.py`, `agent_service.py`, `tldw_chatbook/Chat/console_interrupt_rounds.py`, `console_local_review_hook.py` — non-bypassable one-way-door enforcement across all four tool surfaces, per-`call_id` + args-fingerprint single-use stamps (including canonical `initial_directory` + `shell` for raw shell), unconditional stamp discard on refusals, post-hook `updated_input` re-classification, and Layer-A/Layer-B `is_tool_call_preauthorized` guard.
  - `tldw_chatbook/Chat/approval_presentation.py`, `tldw_chatbook/Widgets/Chat_Widgets/chat_approval_card.py`, `tldw_chatbook/UI/MCP_Modules/mcp_permissions_mode.py`, `tldw_chatbook/UI/MCP_Modules/mcp_inspector.py` — `· one-way door` badge, reason & warning copy, narrowed `approve_once` / `deny` options, default `"deny"`, disabled `bulk_once`, collapsed-group promotion, `⛨ one-way door` Permissions legend/labels, and Inspector floor notice + inert exact-input allow rules.
  - Tests: `Tests/MCP/test_one_way_door.py` (223 tests), `Tests/Agents/test_one_way_door_enforcement.py` (25 tests), `Tests/UI/test_one_way_door_ui.py` (15 tests).
- **Verification:**
  - `Tests/MCP/test_one_way_door.py` + `Tests/Agents/test_one_way_door_enforcement.py` + `Tests/UI/test_one_way_door_ui.py` + `Tests/Performance/test_app_import_weight.py -k module_count`: **264 passed** (`687/688` boot modules — 0 boot regression)
  - Existing regression suites: `Tests/MCP/test_permission_store.py`, `test_permission_resolution.py`, `test_hub_tool_catalog.py`, `test_permission_prompt_reducer.py` (**185 passed**); `Tests/Agents/test_raw_shell_tool_provider.py`, `test_run_hooks.py` (**141 passed**); `Tests/Chat/test_approval_presentation.py`, `test_console_raw_shell_approval.py`, `Tests/UI/test_chat_approval_card.py`, `test_mcp_permissions_mode.py`, `test_mcp_inspector.py` (**415 passed**)
  - Architecture & hygiene gates: `test_module_size_ratchet.py` + `test_screen_size_ratchet.py` (**231 passed**; `local_tool_provider.py` 5556/5558, `console_interrupt_rounds.py` 6289/6298, `agent_service.py` 7683/7686, `mcp_permissions_mode.py` 1660/1680, `mcp_inspector.py` 4173/4174), `test_layer_direction.py` (**OK**), `suppression_gate.py` (**OK**, 3615 ≤ 3619), `check_ui_pr_gate_census.py` (**OK**), `check_backlog_task_files.py` (**OK**).
<!-- SECTION:NOTES:END -->
