---
id: TASK-43781
title: "Expose local Kanban agent tools via ToolCatalogRegistry backed by LocalKanbanService"
status: Done
assignee: []
created_date: '2026-12-01 09:20'
updated_date: '2026-12-01 14:40'
labels:
- kanban
- agents
- tools
priority: medium
references:
- tldw_chatbook/Agents/kanban_tool_specs.py
- tldw_chatbook/Tools/kanban_tool_service.py
- tldw_chatbook/Agents/local_tool_provider.py
- backlog/decisions/237-kanban-board-port-and-data-ownership.md
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
UAT on `origin/dev` (`b6af34c6f1`) for a semi-autonomous "Coding Sensei" persona working from Kanban tickets showed that the agent tool surface had no Kanban tools: an agent could not read, claim, update or move a card.

Expose a focused set of local Kanban tools through the `ToolCatalogRegistry` provider seam, backed by `LocalKanbanService` and gated by a `[tools]` config flag. This is the integration seam ADR-237 named: a client writing through `LocalKanbanService`, with no change to the board to surface the result.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Local Kanban agent tools (`kanban_list_boards`, `kanban_list_cards`, `kanban_get_card`, `kanban_move_card`, `kanban_update_card`, `kanban_add_comment`) are registered through `ToolCatalogRegistry` and gated behind a `[tools]` config flag.
- [x] #2 All read and write operations execute through `LocalKanbanService` and enforce existing `kanban.*.local` policy checks and permission-store approval floors.
- [x] #3 Mutating Kanban tools (`kanban_move_card`, `kanban_update_card`, `kanban_add_comment`) respect workspace/persona `require_confirmation` and `max_calls_per_turn` policy floors.
- [x] #4 Unit and integration tests verify tool registration, read/move/comment round-trips against an in-memory/temp `tldw_chatbook_kanban.db`, and permission denial behavior.
<!-- AC:END -->

## Implementation Plan

```text
ADR required: no
ADR path: N/A (follows backlog/decisions/237-kanban-board-port-and-data-ownership.md, the "future integration seams" paragraph, and backlog/decisions/032)
Reason: Wires LocalKanbanService into the existing LocalToolProvider / ToolCatalogRegistry seam without changing storage ownership, policy boundaries, or UI structure.
```

1. Add a thin, lazy sync adapter over `LocalKanbanService`, keeping `LocalKanbanService` and `tldw_api` off the boot path (ADR-097) and `tldw_chatbook_kanban.db` uncreated until a Kanban tool is called (ADR-237).
2. Register the six specs behind `[tools] kanban_tools_enabled` (default off), reads then mutating, with the mutating three tagged `mutates`.
3. Wire a lazy service into the Console's `LocalToolProvider` composition.
4. Register the gate in the Settings ▸ Tools & MCP gate surface and the default config template.
5. Add targeted unit and integration tests: gate, round-trip, approval, store policy denial, per-run call cap, and the registry's refusal in a temporary chat.

## Implementation Notes

- **Approach.** The six specs live in `Agents/kanban_tool_specs.py` and the adapter in `Tools/kanban_tool_service.py`; `Agents/local_tool_provider.py` gained only a `kanban_service` parameter it forwards and the gate check. The wiring (`_kanban_wiring`) is a free function in `Chat/console_provider_composition.py` beside its only call site, mirroring `_character_wiring`. Every call goes through the existing `local:__local__` permission model: a change asks unless the turn is approved, the store's own `kanban.*.local` policy still applies underneath, and the per-run persona call cap applies because it is enforced at the registry's single dispatch point.
- **Decisions.**
  - Handlers return JSON text, the contract `LocalToolSpec` documents. The first version returned dicts and worked only when the service was called directly; it failed through the real registry.
  - Local tools have no read exemption: under `ask`, a read asks too. That is the documented model for every local tool and is pinned by a test rather than changed.
  - In a temporary chat the three Kanban reads run and the three writers are refused by name, under the local-tool allowlist of ADR-367 (TASK-43813); this task adds nothing to make that so. When this task first shipped, `Chat/console_ephemeral.py::tool_blocked_reason` refused every local tool in a temporary session because the `local` source was not audited, at the registry's dispatch point. A first version of this task added a Kanban-only read-only mode (not advertising the mutating tools, refusing them in the handlers) on the mistaken belief that other local tools still ran in a temporary chat; a probe of a registry built as the bridge builds one showed all six refused, so that mode was removed as redundant and its claim corrected here. The owner's ruling (2026-12-01) is that temporary chats are read-only for every durable-store tool; whether local reads should be audited and allowed, and durable-store writers named, is a separate decision because it loosens that fail-closed default.
  - The gate is reachable only with Full agent tools on, like the character tools, and its Settings copy says so.
  - `local_tool_provider.py` is pinned by the module size ratchet. Its row was raised by the change's own lines (5,558 to 5,576) with a dated comment, per the owner rule recorded on that row.
- **Tests.** `Tests/Agents/test_kanban_local_tools.py` (17) covers the gate, lazy construction, spec contract, the registry's temporary-chat refusal of all six tools (with a saved-chat control), a round-trip against a real store, argument validation, the in-event-loop path, approval refusal and approval, the `ask` model for reads, store policy denial, and the per-run cap through a real `ToolCatalogRegistry`. Gate-list, off-count and layout pins that enumerate every gate were updated to name the new gate.
- **Modified or added files.**
  - Added: `tldw_chatbook/Agents/kanban_tool_specs.py`, `tldw_chatbook/Tools/kanban_tool_service.py`, `Tests/Agents/test_kanban_local_tools.py`.
  - Modified: `tldw_chatbook/Agents/local_tool_provider.py`, `tldw_chatbook/Agents/builtin_tool_gate.py`, `tldw_chatbook/Chat/console_provider_composition.py`, `tldw_chatbook/Config_Files/default_config.toml`, `Docs/Architecture/tool-catalog.md`, `Docs/User_Guide/console/agent-runs-and-tools.md`, and the pin tests `Tests/Agents/test_builtin_tool_gate.py`, `Tests/UI/test_mcp_workbench.py`, `Tests/UI/test_mcp_servers_mode.py`, `Tests/test_config_load_settings_table_guard.py`, `Tests/Architecture/test_module_size_ratchet.py`.
- **Not done here.** No `kanban_create_card`/`kanban_delete_card` or board/list CRUD; server-mode Kanban; `create_note`-style external MCP exposure. The store's policy id for moving a card is `kanban.cards.launch.local` (sic, pre-existing) and was left alone.
