# Console Inspector Tool Toggles and Review — Design Spec

Date: 2026-12-05
Status: Implemented (ADR-375)
Governance:
- `ADR required: yes`
- `ADR path: backlog/decisions/375-console-session-tool-overrides-and-inspector-review.md`
- `Reason: Adds a local-only conversation schema table (ChaChaNotes schema v92), a new narrow-only per-session tool-override boundary inherited by subagents/fleet/skills/goals/workflows, and a new Console Inspector tool-review surface.`

Related ADRs & docs:
- [ADR-097](../../../backlog/decisions/097-boot-budget-ratchets.md) (boot budget & Console CSS sheet routing)
- [ADR-126](../../../backlog/decisions/126-complete-local-backup-and-recovery.md) (backup/restore admission fences)
- [ADR-150](../../../backlog/decisions/150-design-token-system-and-design-language.md) & [ADR-161](../../../backlog/decisions/161-component-pattern-library.md) (design tokens & component patterns)
- [ADR-230](../../../backlog/decisions/230-console-send-preparation-and-io-ownership.md) (off-loop finite reads & I/O ownership)
- [ADR-240](../../../backlog/decisions/240-mcp-destination-retirement-tools-hub-in-settings.md) (Settings → Tools & MCP canonical hub)
- [ADR-286](../../../backlog/decisions/286-console-prompt-mix-ins.md) (local-only satellite table + send-capture fence pattern)
- [ADR-299](../../../backlog/decisions/299-tui-keybinding-and-footer-hint-conventions.md) (TUI keybindings)
- [ADR-300](../../../backlog/decisions/300-local-agent-tool-permission-boundary.md) (`local:__local__` permission model)
- [ADR-317](../../../backlog/decisions/317-console-project-instruction-local-state-and-preflight.md) (Console file authority)
- [ADR-325](../../../backlog/decisions/325-workspace-assistant-defaults.md) (workspace assistant defaults & narrow-only persona policy)
- [Docs/Architecture/console.md](../../Architecture/console.md), [tool-catalog.md](../../Architecture/tool-catalog.md), [console-file-authority.md](../../Architecture/console-file-authority.md)

---

## 1. Goal & Scope

Give Console users direct, glanceable per-session tool control and inspection inside the **Right (Inspector) rail**:
- See every tool available (or locked) for the active Console session, grouped by provider family and MCP server.
- Toggle available tools off or back on for the current chat without leaving the Console or altering global `[tools]` config / MCP permissions.
- Inspect any tool via a dedicated **Tool Details** modal showing its effective status, exact lock/disable reason, permission verdict + origin, risk tags, admitted roots, full description & parameter schema, on-demand schema token estimate, session toggle, and a direct jump to `Settings → Tools & MCP`.
- Persist per-conversation overrides locally (never synced), copy them on fork, keep ephemeral tabs memory-only, and narrow spawned subagents, fleet runs, skill child runs, goal iterations, and workflow phases automatically.

### Out of Scope (Non-Goals)
- Widening any global config gate, read-only workspace binding, MCP kill switch, MCP permission deny, ephemeral restriction, or persona policy from the Console sidebar.
- Per-session 3-state permission editing (`allow` / `ask` / `deny`) — permission editing remains canonical in `Settings → Tools & MCP` (ADR-240).
- Switching or editing workspace folder bindings / SSH roots inside the Tools section (handled by Workspace/Environment controls; Tools displays a read-only 1-line root/surface banner).
- Promoting session overrides to workspace defaults or named presets ("Apply to preset / Save as patch").

---

## 2. Architecture Overview

The feature separates into four bounded layers with strict unidirectional dependencies:

1. **Session Override Model & Persistence (`Chat/console_tool_overrides.py`, `DB/console_tool_overrides.py`, ChaChaNotes schema v92)**
   - Owns the immutable `ConsoleSessionToolOverrides` value model, canonical tool key validation, strict JSON codec, read-status state machine (`ABSENT` / `VALID` / `UNHYDRATED` / `CORRUPT`), and local-only SQLite persistence + backup/restore participation.
2. **Runtime Narrowing & Preview Integration (`Chat/console_agent_bridge.py`, `Agents/mcp_tool_provider.py`, `Agents/first_request_schemas.py`, `Agents/agent_runtime.py`, `Agents/plain_chat_tool_surface.py`, `Chat/console_tool_surface_preview.py`, `Chat/console_received_intent.py`)**
   - Captures frozen `(disabled_tools, revision)` at Send intake, enforces narrow-only filtering at the end of composition and dispatch across parent runs, `SPECIAL_TOOL_HANDLERS`, subagents/fleet, skills, goals, workflows, and light surface, and updates live token/Next-Send previews dynamically in both OFF and ON directions.
3. **Off-Loop Tool Inventory Projection (`Chat/console_tool_inventory.py`, `UI/Console_Modules/tools_inspector.py`)**
   - Builds disposable `ConsoleToolInventorySnapshot` projections strictly off the UI loop via `run_preparation_read` + `service._producer_lifetime.operation()`, computing orthogonal `session_disabled` and `lock_reason`, permission verdicts/origins via existing shared resolvers, and lazy per-tool token estimates.
4. **Inspector UI & Details Modal (`Widgets/Console/console_tools_inspector_section.py`, `Widgets/Console/console_tool_details_modal.py`, `UI/Console_Modules/right_rail.py`, `UI/Screens/chat_screen.py`)**
   - Mounts a collapsible `Tools` section inside `ConsoleInspectorRail`, wraps its scrollable list in `ConsoleBoundedSection`, renders single-focus compact rows for 34-column rails with in-place toggle patching, and opens `ConsoleToolDetailsModal` on review.

---

## 3. Section 1 — Data Model, Canonical Identity & Local-Only Persistence

### 3.1 Value Model (`Chat/console_tool_overrides.py`)

```python
class ToolOverrideReadStatus(Enum):
    ABSENT = "absent"          # No saved overrides for this conversation
    VALID = "valid"            # Parsed and validated overrides
    UNHYDRATED = "unhydrated"  # Saved chat opened; off-loop DB read not settled yet
    CORRUPT = "corrupt"        # Stored payload unreadable or invalid; fail-closed

@dataclass(frozen=True, slots=True)
class ConsoleSessionToolOverrides:
    disabled_tools: frozenset[str] = frozenset()
    revision: int = 0
    read_status: ToolOverrideReadStatus = ToolOverrideReadStatus.ABSENT
    error_detail: str | None = None
```

### 3.2 Canonical Tool Keys

To eliminate hand-rolled prefix drift and survive MCP display-name deduplication:
- **Non-MCP tools**: exact `ToolCatalogEntry.id` produced by the authoritative provider:
  - `builtin:<name>` (`BuiltinToolProvider`)
  - `local:<name>` (`LocalToolProvider`: `fs_*`, `git_*`, `fs_patch`, `web_*`, `ask_user`, etc.)
  - `raw_shell:shell_exec` (`RawShellToolProvider`)
  - `virtual_cli:virtual_cli` (`VirtualCliProvider`)
  - `canvas:<name>` (`CanvasToolProvider`)
  - `library:<name>` / `library_rag:<name>` (`LibraryToolProvider` / `LibraryRagToolProvider`)
  - `profile:<name>` (`ProfileToolProvider`)
  - `code_review:<name>` (`CodeReviewToolProvider`)
  - `archive_recovery:<name>` (`ArchiveRecoveryToolProvider`)
  - `skill:<name>` (`SkillToolProvider`)
  - `runtime:<name>` (loop-owned runtime tools)
- **MCP tools**: `f"mcp:{hub_tool.tool_id}"`, where `HubTool.tool_id` is already `f"{server_key}::{raw_tool_name}"`. This is unambiguous even when a server key contains `:` and independent of deduplicated `mcp__<server>__<tool>` LLM-facing names.
- **Non-toggleable plumbing**: `runtime:find_tools` and `runtime:load_tools` are internal progressive-disclosure loop plumbing (ADR-104). They are displayed with `availability="plumbing"` (informational, non-toggleable) and rejected if injected into `disabled_tools` by hand.

### 3.3 Strict Codec & Fail-Closed Semantics

- JSON payload format: `{"v": 1, "disabled": ["local:fs_write", "mcp:image-mcp::generate_image"]}`.
- Validation bounds:
  - Top-level must be a JSON object with exact keys `{"v", "disabled"}` and `v == 1`.
  - `disabled` must be a list of unique non-empty strings, at most `512` entries, each at most `256` chars, matching either a non-MCP `<source>:<name>` key (no `::`) or an MCP `mcp:<server_key>::<raw_name>` key (splitting on `::` because `<server_key>` itself contains `:`, e.g. `builtin:tldw_chatbook` or `local:image-mcp`), and excluding `runtime:find_tools` / `runtime:load_tools`.
  - Canonical serialization sorts `disabled` lexicographically for deterministic persistence.
- **Fail-closed guarantees**:
  - **Resumed saved chats** start with `read_status = UNHYDRATED`; Send is fenced until off-loop hydration completes (same contract as `library_policy_hydrated` and `prompt_mixin_preferences`).
  - **Corrupt / unreadable stored rows** set `read_status = CORRUPT` (never silently falling back to an empty disabled set, which would fail *open* and re-enable tools the user turned off). While `CORRUPT`, Send is refused with an explicit recovery prompt and `ConsoleSendAuthoritySummary`'s `Run` rollup reports `"Recovery required"`. An explicit user `"Reset tool overrides"` action clears the corrupt row to `ABSENT` (empty set).
- **Stale keys**: Keys in `disabled_tools` that do not match any currently installed tool/server/skill remain preserved (so disconnecting and reconnecting an MCP server keeps a disabled tool off). The Inspector surfaces an inactive-override count (`"· 2 inactive overrides"`) in the banner/Reset tooltip, and `Reset` clears all keys including stale ones.

### 3.4 SQLite Schema v92 & Lifecycle

Following the local-only pattern for prompt mix-ins (ADR-286), [ADR-375](../../../backlog/decisions/375-console-session-tool-overrides-and-inspector-review.md) stores per-conversation tool overrides in a separate table. The [v91 to v92 migration](../../../tldw_chatbook/DB/migrations/chachanotes_v91_to_v92_tool_overrides.sql) creates the table without changing existing conversations.

```sql
CREATE TABLE IF NOT EXISTS console_tool_override_preferences (
    conversation_id TEXT PRIMARY KEY REFERENCES conversations(id) ON DELETE CASCADE,
    schema_version INTEGER NOT NULL CHECK(schema_version = 1),
    revision INTEGER NOT NULL CHECK(revision >= 0),
    overrides_json TEXT NOT NULL CHECK(length(CAST(overrides_json AS BLOB)) <= 131072)
);
```

- **Sync exclusion**: Table is strictly local-only — no sync triggers, excluded from sync outbox/payloads (verified by sync-exclusion test).
- **Backup/restore (ADR-126)**: `DB/recovery_core_schema.py` defines the v92 schemas and `DB/recovery_core.py` registers the migration. `DB/recovery_operations.py` recognizes the corresponding subscription schemas. `Backup_Recovery/sqlite_validation.py` validates the upgrade.
- **Unsaved tabs**: Overrides live in memory on `ConsoleChatSession.tool_overrides`; on first durable turn, `ChatPersistenceService.commit_durable_turn()` flushes non-empty overrides atomically inside the outer `BEGIN IMMEDIATE` transaction.
- **Saved chats**: Toggling updates `session.tool_overrides` + `revision` synchronously in memory (immediately visible to Send) and enqueues a per-conversation serialized latest-wins off-loop write. On DB write failure, the stricter in-memory state is retained and a `"Save failed — Retry"` recovery banner appears (never silently reverting a disabled tool back ON).
- **Fork**: `console_chat_fork.py` copies `disabled_tools` (only when `read_status` is `ABSENT` or `VALID`; refuses/warns if `CORRUPT`) into the forked session and persists it atomically on durable fork.
- **Rewind / Model / Workspace / Character switches**: Preserves the existing conversation's `disabled_tools` and re-evaluates locks against the new model/workspace/persona scope.
- **Archive / Restore / Delete**: Soft-deleted (archived) conversations retain their `console_tool_override_preferences` row so restoring an archived chat restores its overrides; hard delete cleans up automatically via `ON DELETE CASCADE`.
- **New Chat / repurposed pristine tab**: Starts clean with `read_status = ABSENT` and empty `disabled_tools`.
- **Ephemeral tabs**: Memory-only, never written to SQLite.
- **Send-time capture fence**: `CapturedReceivedInputs` in `Chat/console_received_intent.py` captures `(tool_overrides, revision)` alongside `prompt_mixin_preferences` and rechecks revision before claim promotion, eliminating races between rapid toggles and `Preparing` / queued sends.

---

## 4. Section 2 — Runtime Enforcement, Subagent Inheritance & Preview Integration

### 4.1 Fixed Narrow-Only Authority Chain

Session overrides apply last and can only remove tools, never add or unlock them:

```text
[tools] config gates
  → ephemeral restrictions
  → workspace admitted roots & read-only bindings (ADR-317)
  → MCP kill switch & permission profile
  → persona policy advertising filter & call caps (ADR-325)
  → session disabled_tools override (narrow-only)
```

Every run still composes fresh authority at dispatch; Inspector display snapshots never supply execution authority. Active runs freeze their overrides at intake — toggling a tool mid-run never mutates an in-flight turn; changes take effect on the next turn.

### 4.2 Advertising & Dispatch Enforcement Seams

1. **MCP tools (`Agents/mcp_tool_provider.py`, `Chat/console_run_start_tools.py`)**:
   - Extract `disabled_mcp_tool_ids = frozenset(k.removeprefix("mcp:") for k in disabled_tools if k.startswith("mcp:"))`.
   - Pass `disabled_tool_ids=disabled_mcp_tool_ids` into `MCPToolProvider` (parallel to `maximum_tool_ids`).
   - `compose_catalog()` filters out any `HubTool` whose `tool.tool_id` is in `disabled_tool_ids` before deduplication.
   - `invoke()` rechecks `disabled_tool_ids` fail-closed.
   - Include `self._disabled_tool_ids` in `MCPToolProvider.composition_key()` so `console_run_start_tools.py` never reuses a cached MCP catalog across differing session override sets.

2. **Registry-backed tools (`Chat/console_agent_bridge.py::_compose_run_allowed_tools`)**:
   - After persona policy filtering, drop any tool name whose resolved `ToolCatalogEntry.id` (from `registry.list_catalog()`) is in `disabled_tools`.
   - Narrow the returned `builtin_names` and `local_names` against the post-filter `allowed_tools` so skill-spawned child runs (which intersect a skill's declared `allowed_tools` with `builtin_names + local_names`) cannot leak a session-disabled tool.
   - Downstream prompt helpers (`_advertised_path_root_aliases`, `_advertised_scratch_relative_tools`, `_append_canvas_discovery_hint`) already consume post-filter `allowed_tools`, so disabling all `fs_*` or `canvas_*` tools automatically suppresses their system-prompt guidance.

3. **Runtime & Special tools (`Agents/first_request_schemas.py`, `Agents/agent_runtime.py`, `Agents/agent_service.py`)**:
   - Extract `disabled_runtime_tools = frozenset(k.removeprefix("runtime:") for k in disabled_tools if k.startswith("runtime:")) - {"find_tools", "load_tools"}`.
   - Pass `disabled_runtime_tools` into `build_first_request_schema_plan` / `first_request_schemas.py`: gate each runtime schema (`spawn_subagent`, `wait_agents`, `check_agents`, `send_to_agent`, `merge_agent_worktree`, `discard_agent_worktree`, `read_agent_messages`, `report_to_supervisor`, `list_peer_agents`, `send_to_peer`, `skill_file`, `install_skill`, `prepare_managed_skill_promotion`, `run_skill_script`, `fork_chat`, `new_chat`, `search_run_log`, `run_log_stats`, `run_log_slice`) **before** appending its schema or companion system-prompt instructions (`READ_INSTRUCTIONS`, `REPORT_INSTRUCTIONS`, `PEER_INSTRUCTIONS`, `log_active`).
   - At the `SPECIAL_TOOL_HANDLERS` dispatch entry point in `agent_runtime.py`, enforce a unified pre-dispatch guard refusing:
     - any runtime tool in `disabled_runtime_tools`, AND
     - any provider-backed special tool (`search_archived_conversations`, `request_conversation_restore`) absent from `state.config.allowed_tools`.

### 4.3 Propagation Across Subagents, Skills, Goals, Workflows & Light Surface

- **Subagents & fleet children (fresh *and* resumed)**: Parent `allowed_tools` (already narrowed) remains the unconditional child ceiling — even when a model supplies an explicit `allowed_tools=` argument to `spawn_subagent`, it is intersected with the parent's narrowed `allowed_tools` — AND `disabled_runtime_tools` + `disabled_mcp_tool_ids` + `disabled_tools` propagate into child `AgentConfig` / `AgentService` in **both** `Agents/agent_native_execution.py` (new spawns, including code-review subagents composed via `_compose_native_child` and narrowed via `_compose_run_registry_and_allowed`) and `Agents/agent_run_tools.py` (resumed fleet children via `send_to_agent`).
- **Explicit `$skill` turn bindings**: If a user explicitly binds `$<skill>` in the composer while `skill:<skill>` is disabled in the session, preflight refuses visibly with an actionable notice (*"Skill `<skill>` is disabled for this chat — re-enable it in Inspector → Tools to run it"*) rather than silently bypassing or silently dropping it.
- **In-flight subagents warning**: Disabling fleet management tools (`wait_agents`, `check_agents`, `send_to_agent`, `read_agent_messages`) while subagents are running is honored for the next turn, accompanied by an inline Inspector / Tool Details warning (*"Active subagents running — disabling hides child status on the next turn"*).
- **Goal iterations & workflow phases**: Capture the owning session's `disabled_tools` at launch/preparation and apply narrow-only (never widening a workflow task's own scope).
- **Plain-chat light surface (`Agents/plain_chat_tool_surface.py`)**: Filter `light_surface_tool_schemas` and `light_surface_allowed_tools` by `disabled_tools`.
- **Context meter & Next Send preview (`Chat/console_tool_surface_preview.py`)**:
  - `ToolSurfaceMemory` retains the **pre-session-override** `SchemaCatalog` (disposable preview metadata only, never execution authority) and applies the session's live `disabled_tools` dynamically inside `preview_tool_surface()`.
  - Toggling a tool OFF → ON or ON → OFF immediately updates context-meter and Next Send token estimates without waiting for another turn.
  - `tool_overrides.revision` joins the settled display-cache key.

---

## 5. Section 3 — Off-Loop Tool Inventory Projection

### 5.1 Snapshot Data Model (`Chat/console_tool_inventory.py`)

```python
class ToolLockReason(Enum):
    EPHEMERAL_SESSION = "ephemeral_session"
    KILL_SWITCH = "kill_switch"
    AGENT_TOOLS_DISABLED = "agent_tools_disabled"
    CONFIG_GATE_OFF = "config_gate_off"
    NO_ADMITTED_ROOTS = "no_admitted_roots"
    READ_ONLY_BINDING = "read_only_binding"
    SHELL_NOT_ARMED = "shell_not_armed"
    LIGHT_SURFACE = "light_surface"
    MCP_DISCONNECTED = "mcp_disconnected"
    SHADOWED_BY_PROVIDER = "shadowed_by_provider"
    PERMISSION_DENY = "permission_deny"
    PERSONA_POLICY_DENY = "persona_policy_deny"

@dataclass(frozen=True, slots=True)
class ConsoleToolItem:
    canonical_id: str
    display_name: str
    group_id: str
    source_label: str
    session_disabled: bool                 # Orthogonal to lock_reason
    lock_reason: ToolLockReason | None
    lock_detail: str | None                # Human-readable explanation
    settings_editable: bool                # Whether Settings → Tools & MCP can change the lock
    is_plumbing: bool                      # True for find_tools / load_tools
    permission_verdict: Literal["allow", "ask", "deny", "unknown"]
    permission_origin: str
    risk_tags: tuple[str, ...]
    admitted_roots: tuple[str, ...]
    description: str
    input_schema: Mapping[str, Any] | None

    @property
    def availability(self) -> Literal["plumbing", "locked", "disabled_by_session", "enabled"]:
        if self.is_plumbing:
            return "plumbing"
        if self.lock_reason is not None:
            return "locked"
        return "disabled_by_session" if self.session_disabled else "enabled"
```

- `ConsoleToolGroup`: `group_id`, `title`, `items: tuple[ConsoleToolItem, ...]`, `empty_notice: str | None` (used e.g. when a configured MCP server is disconnected with 0 cached tools: *"Not connected — connect in Settings → Tools & MCP"*), `degraded_notice: str | None` (partial-source read error).
- Fixed group order:
  1. **Workspace / Local** (`local:*`, `raw_shell:shell_exec`, `virtual_cli:virtual_cli`)
  2. **Builtin & App** (`builtin:*`, `library:*` / `library_rag:*`, `canvas:*`, `profile:*`, `code_review:*`, `archive_recovery:*`)
  3. **Agent / Runtime** (`runtime:*`)
  4. **Skills** (`skill:*`, omitted when zero local skills exist)
  5. **MCP — `<server>`** (one subgroup per configured MCP server, including disconnected servers; `BUILTIN_SERVER_KEY = "builtin:tldw_chatbook"` renders with the clean display title **`MCP — Built-in Server`**, and any MCP tool dropped by `_CollisionFilteredMCPProvider` renders as `locked` with `ToolLockReason.SHADOWED_BY_PROVIDER`)
- When `agent_tools_enabled` is `False` for the active session/mode, every non-plumbing tool carries `ToolLockReason.AGENT_TOOLS_DISABLED` and `surface_banner` surfaces `"Agent tools off"`.
- `ConsoleToolInventorySnapshot`: `status` (`"pending" | "ready" | "partial" | "unavailable"`), `surface_banner`, `groups`, `active_count`, `toggleable_count`, `override_count`, `stale_override_count`, `override_read_status`, `save_error: str | None`, `warnings: tuple[str, ...]`.

### 5.2 Orthogonal Lock vs Session Override Semantics

Keeping `session_disabled` orthogonal to `lock_reason` prevents hidden overrides:
- If `lock_reason is not None`, the rail row is non-interactive (`locked`).
- If `session_disabled` is *also* `True` (e.g., user disabled `local:fs_write` while `(rw)` and later switched to `(ro)` or Light surface), `ConsoleToolDetailsModal` explicitly discloses *"Also disabled in this chat's overrides (stays off if unlocked)"* and provides a `"Clear chat override"` button.

### 5.3 Off-Loop Gathering, Admission Fences & Lazy Token Sizing

- Orchestrated by `UI/Console_Modules/tools_inspector.py` (`ConsoleToolsInspectorController`, pure orchestration following `environment.py` with injected seams and monotonic dispatch tokens so stale landings drop cleanly).
- **Admission safety (ADR-126 / ADR-230)**:
  - Runs strictly off the UI loop via `run_preparation_read`.
  - Every MCP / permission-store read enters `service._producer_lifetime.operation()` and reuses `MCP/console_snapshot.py`'s source-capture guards.
  - Permission verdicts and origins reuse `resolve_builtin_state`, `unified_mcp_service.effective_tool_states`, and `persona_floor_state` — zero parallel permission logic.
  - Skill discovery reuses `UI/Console_Modules/skill.py`'s off-loop `SkillsScopeService.get_context(mode="local")` path.
- **Lazy by default (no background polling)**:
  - Does zero I/O while the Inspector rail is collapsed or `tools_open` is `False`.
  - When collapsed and never loaded for the current scope, header summary never fabricates `"0/0"` — it displays `""` (or `"N disabled"` from exact in-memory overrides). Once expanded and loaded, header shows `"14/22 active"` (or `"14/22 active · 2 off"`).
  - Event-driven invalidation on: Tools section open, Inspector rail open (when `tools_open=True`), session switch, workspace/binding/persona change, config/MCP change, light↔full surface change, turn completion, or explicit `Refresh`.
- **Partial degradation**: If one source fails (e.g., MCP read raises), that subgroup renders `degraded_notice="Unavailable — retry"` (`status="partial"`) while other groups remain interactive.
- **On-demand token estimate (TASK-35591)**: Never encodes 60+ schemas on Inspector open. Computes a single tool's schema token cost lazily when `ConsoleToolDetailsModal` opens, using the already-warmed `ConsoleReadinessConfigProjection` tokenizer if ready or a clearly labeled `"~N est."` fallback.

---

## 6. Section 4 — Inspector UI, Tool Details Modal & Design-System Compliance

### 6.1 `ConsoleToolsInspectorSection` inside `ConsoleInspectorRail`

- Mounted in `ConsoleInspectorRail.compose()` (`UI/Console_Modules/right_rail.py`) directly below `Agents` (`#console-agent-section-subagents`), with `id="console-tools-section"`.
- Disclosure preference persisted in `ConsoleRailPreferences.tools_open: bool = False` (`CONSOLE_TOOLS_DISCLOSURE_ID = "tools"` in `Chat/console_rail_state.py`), defaulting collapsed to protect the 80×24 Inspector vertical budget (preserving the `test_environment_at_rest_shows_its_four_top_level_rows_unscrolled` contract since `Tools` sits below `Environment`, `Tasks`, and `Agents` as a 1-row collapsed header).
- **Bounded scrolling**: Wraps the grouped tool body inside `ConsoleBoundedSection(section_id="tools", max_content_lines=14)` to inherit the `"▼ more — scroll"` overflow hint, background-screen geometry deferral (`TASK-40728`), focus recovery, and zero-subtree-restyle `set_height_class` (`TASK-36511.1`).
- **Structure when expanded**:
  1. **Section header**: collapse chevron + `"Tools"` + right-aligned summary (`"14/22 active"`).
  2. **Utility strip**: 1-line read-only root/surface banner (e.g., `"Local: repo (rw) · Full"` or `"Agent tools off"`), compact `"Hide locked"` toggle, `"Refresh"`, and conditional `"Reset"` button (shown only when `override_count > 0`; tooltip notes inactive/stale overrides if present).
  3. **Quick filter input** (shown when total tools > 12): compact 1-line `Filter tools…` box matching tool name / group / source case-insensitively without triggering off-loop I/O.
  4. **Recovery / warning strip** (hidden when empty): `CORRUPT` recovery (`"Reset overrides"`), save-failure (`"Retry save"`), or active-subagents warning.
  5. **Collapsible provider groups**: group header showing chevron, title, `"on/total"` count, and a per-group bulk toggle (`Shift+Space` or compact `[all off]` / `[all on]` hit-target on the header, operating only on unlocked tools in that group — especially helpful for MCP servers exposing 15+ tools).
  6. **Compact single-focus tool rows (`_ConsoleToolRow`, roving focus)**:
     - Fits 34-column rail cleanly: `[●]` / `[○]` / `[×]` glyph (via `resolve_glyph` with `ascii_glyphs` fallbacks `[*]`, `[ ]`, `[L]`) + ellipsized tool name (`1fr`) + trailing `[…]` trigger (widens to `details` at ≥ 46 columns).
     - **Single roving Tab stop across the tool list** (only the currently active row/group header holds `can_focus=True`, rather than two buttons per row), avoiding 100-stop Tab bloat and keeping widget count small:
       - `Space`: toggles unlocked tool in-place (patches glyph/classes/counts with zero recompose, preserving scroll & focus); on locked/plumbing rows, opens Details; on a group header, expands/collapses the group.
       - `Enter` or `d`: opens `ConsoleToolDetailsModal` for the focused tool row (or toggles group collapse on a group header).
       - `Up` / `Down`: moves the roving focus between visible tool rows and group headers.
       - `Tab` / `Shift+Tab`: leaves the list in one step to the next/previous Inspector control.
       - Click on trailing `[…]` / `details` columns opens Details; click elsewhere on the row moves roving focus and toggles (or opens Details if locked).
- **Rail contracts**:
  - Honors `hidden_by_console_rail` / `set_display_under_console_rail` (TASK-37000), `RecomposeCaptureGuard`, `_recover_keyed_boundary_focus`, and ADR-299 keybinding conventions (no terminal-convention or global keys shadowed).
  - Feeds `override_read_status == CORRUPT` into `ConsoleSendAuthoritySummary`'s `Run` severity rollup (`"Recovery required"`), so a broken override row is visible even while the `Tools` section is collapsed.

### 6.2 `ConsoleToolDetailsModal` (`Widgets/Console/console_tool_details_modal.py`)

- Composes canonical dialog primitives (`ds-panel`, `dialog-title`, `dialog-buttons`, `action-button`, `components/_dialogs.tcss`) and `console-`-prefixed classes in `tldw_chatbook/css/features/_console_panels.tcss` (so `build_css.py` routes rules into the Console sheet rather than the always-loaded boot bundle, ADR-097). All visual values reference `$ds-*` tokens from `core/_variables.tcss` (ADR-150 / ADR-161).
- Displays (all dynamic text escaped via `escape_markup`):
  - **Header**: tool display name, canonical ID, provider/server source label, status badge (`Enabled` / `Disabled for this chat` / `Locked` / `Internal`).
  - **Status & Lock explanation**: exact `lock_detail`, plus *"Also disabled in this chat's overrides (stays off if unlocked)"* when both `lock_reason` and `session_disabled` apply, plus active-subagent warning if applicable.
  - **Authority & Cost**: effective permission verdict + origin (`allow` / `ask` / `deny` + origin), risk tags (`mutates`, `process`), admitted root aliases (for path-aware tools), and on-demand schema token estimate.
  - **Description & Schema**: full description, human-readable parameter summary (name, type, required, description), and collapsible raw JSON schema view (pretty-printed JSON bounded at 16 KiB with `"… truncated (N bytes total)"` so oversized MCP schemas never stall Rich/Textual rendering).
- **Dismiss-result handoff (modal-safe navigation)**:
  - Dismisses with a typed `ToolDetailsModalResult(action="toggle" | "clear_override" | "open_settings" | None, canonical_id=...)`.
  - `ChatScreen` handles the result post-dismissal: executes the shared toggle/clear path or posts `NavigateToScreen(TAB_SETTINGS, screen_context={"category": "tools"})` cleanly from `ChatScreen`.

---

## 7. Error Handling & Edge Cases

| Case | Behavior |
| --- | --- |
| Resumed saved chat before hydration completes | `read_status=UNHYDRATED`; Send fenced until off-loop read settles. |
| Corrupt JSON / schema mismatch in `console_tool_override_preferences` | `read_status=CORRUPT`; fail-closed (Send refused, `ConsoleSendAuthoritySummary` shows `"Recovery required"`, Inspector shows explicit `"Reset overrides"` action). |
| Off-loop SQLite save fails after toggle | Keep stricter in-memory override active; surface inline `"Save failed — Retry"` strip; coalesced latest-wins retry. |
| Rapid toggles while Send is `Preparing` | `CapturedReceivedInputs` freezes `(disabled_tools, revision)` and rechecks before claim promotion. |
| Tool toggled during an active turn | Active turn keeps its frozen catalog; override applies starting on the next turn. |
| MCP server disconnected or read fails | Configured server still appears with honest empty/locked notice; partial source failure marks only that group unavailable (`status="partial"`). |
| Disabled MCP server/skill uninstalled later | Stale keys stay safely stored (narrow-only), surfaced in Reset tooltip, cleared on `Reset`. |
| User invokes `$skill` that is session-disabled | Preflight refuses visibly with remediation copy; never silently bypasses. |
| Subagent / fleet / skill / goal / workflow spawned | Inherits parent `disabled_tools`, `disabled_runtime_tools`, and `disabled_mcp_tool_ids` (narrow-only). |

---

## 8. Testing & Verification Strategy

1. **Unit tests — overrides & DB**:
   - `Tests/Chat/test_console_tool_overrides.py`: canonical key validation, strict JSON codec, rejection of `runtime:find_tools` / `runtime:load_tools`, `ABSENT`/`VALID`/`UNHYDRATED`/`CORRUPT` transitions, stale-key accounting.
   - `Tests/DB/test_chachanotes_tool_overrides_migration.py`: fresh v92 initialization and a v91 to v92 upgrade that preserves existing conversations, `ON DELETE CASCADE`, byte-limit `CHECK`, sync-trigger/outbox exclusion, ADR-126 backup/restore round-trip (`recovery_core_schema` / `recovery_operations`).
2. **Unit & integration tests — enforcement & preview**:
   - `Tests/Agents/test_session_tool_override_enforcement.py`: `_compose_run_allowed_tools` narrow-only (cannot widen config/read-only/kill-switch/persona/MCP deny), `MCPToolProvider` `disabled_tool_ids` (including `builtin:tldw_chatbook` server keys with `:`) + `composition_key()` cache segregation, `first_request_schemas` runtime suppression (including prompt-instruction suppression), `SPECIAL_TOOL_HANDLERS` pre-dispatch guard (including `archive_recovery:*`), skill child narrowing, fresh (`agent_native_execution.py`) **and** resumed (`agent_run_tools.py`) subagent/fleet inheritance (including explicit `allowed_tools=` intersection), goal/workflow narrowing, `$skill` preflight refusal, and `console_tool_surface_preview` OFF→ON and ON→OFF token delta accuracy.
3. **Unit tests — off-loop inventory controller**:
   - `Tests/UI/test_console_tool_inventory.py`: orthogonal `session_disabled` vs `lock_reason` precedence (including `AGENT_TOOLS_DISABLED` and `SHADOWED_BY_PROVIDER`), `BUILTIN_SERVER_KEY` clean labeling, disconnected MCP servers with 0 cached tools, partial-source failure degradation, monotonic dispatch-token stale-landing drop, ADR-126 `_producer_lifetime.operation()` entry, lazy collapsed behavior (zero I/O while collapsed, no `"0/0"` fabrication).
4. **Textual UI & governance tests**:
   - `Tests/UI/test_console_tools_inspector_section.py`: expand/collapse persistence (`tools_open`), 80×24 Environment-section regression check (`test_environment_at_rest_shows_its_four_top_level_rows_unscrolled`), 34-col narrow rendering, single-focus roving row keyboard (`Space`, `Shift+Space` group bulk toggle, `Enter`/`d`, `Up`/`Down`, `Tab`) and click hit-testing, quick-filter matching, in-place toggle preserving scroll & focus, `CORRUPT` rollup in `ConsoleSendAuthoritySummary`, `ConsoleToolDetailsModal` rendering (including 16 KiB schema truncation) + `open_settings` dismiss handoff.
   - Governance sweeps: `Tests/UI/test_design_token_governance.py`, `Tests/UI/test_component_pattern_governance.py`, CSS rebuild check (`python tldw_chatbook/css/build_css.py`), and architecture doc updates (`Docs/Architecture/console.md`, `Docs/Architecture/tool-catalog.md`).
