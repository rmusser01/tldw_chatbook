# ADR-373: Console Session Tool Overrides and Inspector Tool Review

Status: Implemented 2026-12-06 (Tasks 1–9 complete; rebased onto dev schema v92)
Date: 2026-12-05
Spec: [Console Inspector Tool Toggles and Review](../../Docs/superpowers/specs/2026-12-05-console-inspector-tool-toggles-design.md)
Plan: [Console Inspector Tool Toggles Implementation Plan](../../Docs/superpowers/plans/2026-12-05-console-inspector-tool-toggles.md)
Preserves: [ADR-097](097-boot-budget-ratchets.md), [ADR-126](126-complete-local-backup-and-recovery.md), [ADR-150](150-design-token-system-and-design-language.md), [ADR-161](161-component-pattern-library.md), [ADR-230](230-console-send-preparation-and-io-ownership.md), [ADR-240](240-mcp-destination-retirement-tools-hub-in-settings.md), [ADR-286](286-console-prompt-mix-ins.md), [ADR-299](299-tui-keybinding-and-footer-hint-conventions.md), [ADR-300](300-local-agent-tool-permission-boundary.md), [ADR-317](317-console-project-instruction-local-state-and-preflight.md), [ADR-325](325-workspace-assistant-defaults.md)

## Context

Users working in the Console often need to inspect which tools a chat can invoke, understand why a tool is locked or unavailable, and temporarily disable specific tools (for example `shell_exec`, `fs_write`, `spawn_subagent`, or individual MCP server tools) for one conversation without editing global `[tools]` config or MCP permission rules.

Today, tool enablement and permissions live in `Settings → Tools & MCP` (ADR-240), while per-run tool composition spans multiple narrow-only layers (`[tools]` gates, ephemeral restrictions, ADR-317 workspace roots and read-only bindings, MCP kill switch and permission profiles, ADR-325 persona policies, and loop-owned runtime tools). Exposing a direct per-session control surface in the Console Inspector rail requires clear decisions on authority boundaries, canonical tool identity, local persistence, subagent inheritance, and off-loop UI projection.

## Decision

1. **Per-session overrides are strictly narrow-only.**
   Session overrides store only a sparse set of *disabled* canonical tool keys (`disabled_tools`), applied at the very end of the existing narrowing chain. A session override can hide and refuse an otherwise available tool; it can never widen `[tools]` config gates, read-only workspace bindings, ephemeral restrictions, MCP kill switches, MCP permission denies, or persona policies.

2. **Use authoritative canonical tool keys.**
   Non-MCP tools are keyed by their exact `ToolCatalogEntry.id` (`builtin:*`, `local:*`, `raw_shell:shell_exec`, `virtual_cli:virtual_cli`, `canvas:*`, `library:*`, `library_rag:*`, `profile:*`, `code_review:*`, `archive_recovery:*`, `skill:*`, `runtime:*`). MCP tools (both external servers and `BUILTIN_SERVER_KEY = "builtin:tldw_chatbook"`) are keyed as `mcp:<server_key>::<raw_tool_name>` using `HubTool.tool_id`, splitting on `::` so server keys containing `:` and display-name deduplication never collide. Progressive-disclosure plumbing (`runtime:find_tools`, `runtime:load_tools`) is non-toggleable.

3. **Persist locally in a dedicated ChaChaNotes schema v92 satellite table with fail-closed reads.**
   Following ADR-286 (`console_prompt_mixin_preferences`), store per-conversation overrides in `console_tool_override_preferences(conversation_id PRIMARY KEY REFERENCES conversations(id) ON DELETE CASCADE, schema_version, revision, overrides_json CHECK(length(CAST(overrides_json AS BLOB)) <= 131072))`. The table is local-only (excluded from sync triggers and outbox payloads), participates in ADR-126 backup/restore, and uses CAS `revision` checks for off-loop saves. Unhydrated resumed chats fence Send until off-loop hydration finishes; corrupt stored payloads fail **closed** (blocking Send and surfacing `"Recovery required"` in `ConsoleSendAuthoritySummary` plus an explicit `"Reset overrides"` action) rather than silently re-enabling disabled tools.

4. **Freeze overrides at Send intake and propagate narrow-only to all child execution.**
   `ConsoleSessionInputSnapshot` captures `(tool_overrides, revision)` at Send receipt. Enforcement covers advertising and dispatch across `MCPToolProvider` (including `composition_key()` cache segregation), `_compose_run_allowed_tools` (including `builtin_names`/`local_names` narrowing for skill child runs), `first_request_schemas.py` (omitting both disabled runtime schemas and companion prompt instructions), `SPECIAL_TOOL_HANDLERS` (including provider-backed `archive_recovery:*`), fresh (`agent_native_execution.py`) and resumed (`agent_run_tools.py`) subagents/fleet children, goal iterations, workflow phases, plain-chat light surface, and explicit `$skill` preflight checks. `ToolSurfaceMemory` retains the pre-override `SchemaCatalog` for disposable preview sizing so toggling OFF→ON and ON→OFF updates context-meter estimates immediately.

5. **Project Inspector inventory off-loop with orthogonal lock vs override state.**
   `ConsoleToolInventorySnapshot` is built strictly off the UI loop via `run_preparation_read` and `service._producer_lifetime.operation()` (ADR-126 / ADR-230), lazily only when the Inspector rail and `Tools` section are open, with zero background polling and on-demand single-tool schema token estimation. Each `ConsoleToolItem` tracks `session_disabled` orthogonally from `lock_reason` so overrides hidden behind temporary locks (e.g. read-only binding or light surface) remain visible and clearable in `ConsoleToolDetailsModal`. Display projections never act as execution authority.

6. **Place a collapsible `Tools` section in `ConsoleInspectorRail` with a dedicated `ConsoleToolDetailsModal`.**
   Mount `ConsoleToolsInspectorSection` below `Agents`, defaulting collapsed (`tools_open=False`) to preserve the 80×24 Environment contract, wrapped in `ConsoleBoundedSection(section_id="tools", max_content_lines=14)` with roving single-Tab-stop compact rows, per-group bulk toggles, quick filter, in-place toggle patching, and `console-`-prefixed `$ds-*` CSS rules in `features/_console_panels.tcss`. `ConsoleToolDetailsModal` displays bounded (16 KiB) JSON schemas, exact lock/permission origins, session toggle, and a dismiss-result handoff to `Settings → Tools & MCP` (`category="tools"`).

## Alternatives Considered

- **Preview-memory driven Inspector (wrapping `ToolSurfaceMemory`)**: Rejected because it cannot enumerate local/MCP/skill tools before the first full-surface send, cannot display locked tools with lock reasons, and lacks permission verdict/origin data.
- **Per-session 3-state permission overlay (`allow`/`ask`/`deny`)**: Rejected under YAGNI; complicates narrow 34-column rail rows and duplicates the canonical permission workbench in `Settings → Tools & MCP` (ADR-240).
- **Direct global `[tools]` / MCP store mutation from the Console sidebar**: Rejected because per-chat experimentation should not silently alter other chats or global security policy.
- **Adding another column to `conversations`**: Rejected in favor of a dedicated local-only satellite table (matching schema v86) to avoid touching `conversations` sync triggers and to carry native CAS `revision` and `CHECK` constraints.

## Consequences

- **Positive**: Users gain immediate per-chat tool hygiene, transparent lock diagnostics, live context-meter feedback, and guaranteed subagent inheritance without compromising any existing security floor.
- **Trade-offs**: Adds one local-only SQLite table (schema v92), one off-loop projection module mirroring provider gates for read-only inspection, and an additional Inspector section whose CSS and widgets must obey ADR-097/150/161/230/299 constraints.

## Implementation & Verification

- **Core model, codec & persistence**: `Chat/console_chat_models.py` (pure override value types/codec), `Chat/console_tool_overrides.py` (re-exports + toggle/refusal helpers), `Chat/console_tool_override_persistence.py`, `Chat/console_tool_override_store.py`, `DB/migrations/chachanotes_v91_to_v92_tool_overrides.sql` (schema v92 `console_tool_override_preferences`), `DB/console_tool_overrides.py`, `DB/ChaChaNotes_DB.py::_migrate_from_v91_to_v92` (`DB/chachanotes_sql_steps.py::run_sql_version_step`), `DB/recovery_core_schema.py`, `DB/recovery_core.py`, `DB/sql_validation.py`, `Backup_Recovery/sqlite_validation.py`.
- **Lifecycle & enforcement**: `Chat/console_chat_store.py`, `Chat/console_received_intent.py`, `Chat/console_configuration_capture.py`, `Chat/console_chat_controller.py`, `Chat/console_chat_fork.py`, `Chat/chat_persistence_service.py`, `Chat/console_tool_override_enforcement.py`, `Chat/console_agent_bridge.py`, `Chat/console_provider_composition.py`, `Chat/console_goal_runs.py`, `Chat/console_workflow_preparation.py`, `Chat/console_tool_surface_preview.py`, `Agents/agent_models.py`, `Agents/mcp_tool_provider.py`, `Agents/first_request_schemas.py`, `Agents/agent_runtime.py`, `Agents/agent_native_execution.py`, `Agents/agent_run_tools.py`, `Agents/plain_chat_tool_surface.py`.
- **Inspector UI & off-loop projection**: `Chat/console_tool_inventory.py`, `Chat/console_rail_state.py`, `UI/Console_Modules/tools_inspector.py`, `UI/Console_Modules/tools_inspector_wiring.py`, `UI/Console_Modules/right_rail.py`, `Widgets/Console/console_tools_inspector_section.py`, `Widgets/Console/console_tool_details_modal.py`, `Widgets/Console/console_send_authority_summary.py`, `tldw_chatbook/css/features/_console_panels.tcss` (compiled into `tldw_cli_modular.tcss`).
- **Verification (2026-12-06)**: Targeted verification sweep passed 130/130 tests across `Tests/Chat/test_console_tool_overrides.py`, `Tests/Chat/test_console_tool_overrides_lifecycle.py`, `Tests/DB/test_chachanotes_tool_overrides_migration.py`, `Tests/Agents/test_session_tool_override_enforcement.py`, `Tests/Agents/test_session_tool_override_propagation.py`, `Tests/UI/test_console_tool_inventory.py`, `Tests/UI/test_console_tools_inspector_section.py`, `Tests/UI/test_console_tools_inspector_wiring.py`, `Tests/UI/test_console_environment_section.py::test_environment_at_rest_shows_its_four_top_level_rows_unscrolled`, `Tests/UI/test_design_token_governance.py`, and `Tests/UI/test_component_pattern_governance.py` (run with `--noconftest` and isolated `/tmp` profile dirs on macOS to avoid `Tests/conftest.py`'s `sounddevice`/`PaMacCore_Initialize` hang).
