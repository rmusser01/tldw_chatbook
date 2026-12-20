# Calendar Console Agent Tools (`calendar_*`) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Expose 9 bounded, permission-governed `calendar_*` Console agent tools (`calendar_list_calendars`, `calendar_get_agenda`, `calendar_get_week`, `calendar_get_item`, `calendar_create_item`, `calendar_update_item`, `calendar_annotate_item`, `calendar_update_tags`, `calendar_create_reminder`) through a standalone `CalendarToolProvider` wired into Console composition, approval review hooks, workspace/persona narrowing, and `[tools] calendar_tools_enabled` gating.

**Architecture:** Place domain input validation, `CalendarScopeService` routing, and 64 KiB bounded JSON serialization in `tldw_chatbook/Calendar_Interop/calendar_tool_service.py`; wrap it with a standalone `ToolProvider` in `tldw_chatbook/Agents/calendar_tool_provider.py` targeting hub `local:__local__` (`tags=()` reads, `tags=("mutates",)` writes) implementing `build_local_review_hook`'s protocol; wire lazily via `Chat/console_provider_composition.py`, `Chat/console_ordinary_tree.py`, `Chat/console_agent_reply.py`, `Chat/console_agent_preparation.py`, and `Chat/console_agent_bridge.py` with literal `CALENDAR_RESERVED_TOOL_NAMES` in `Agents/tool_catalog.py`.

**Tech Stack:** Python ≥3.12, Pydantic v2, `CalendarScopeService`, `ToolCatalogRegistry`, `MCP/permission_store.py`, `Chat/console_local_review_hook.py`, `pytest` + `pytest-asyncio`.

**Spec:** `Docs/superpowers/specs/2026-12-20-calendar-console-tools-design.md`

**ADR:**
```text
ADR required: yes
ADR path: backlog/decisions/415-calendar-console-agent-tools.md
Reason: New Console ToolProvider boundary (calendar_*), local:__local__ read/mutates approval policy, ephemeral suppression, server-mode calendar_get_item contract, and lazy composition preserving ADR-097 boot/warmup budgets.
```

## Global Constraints

- **Zero new dependencies:** stdlib + existing core packages only (`pydantic`, `zoneinfo`).
- **Zero startup DB creation:** `tldw_chatbook_calendar.db` is created ONLY when a `calendar_*` tool is actually invoked in `local` mode — never at app boot or Console catalog composition.
- **ADR-097 boot & warmup budgets:** Zero top-level imports of `calendar_tool_provider` or `calendar_tool_service` in boot/warmup modules; `Tests/Performance/test_screen_preimport_payload_budget.py` (`preimport-payload` AND `first-send-warmup`) must pass.
- **Module-size ratchets (`Tests/Architecture/test_module_size_ratchet.py`):** Zero lines added to `tldw_chatbook/config.py` and `tldw_chatbook/Agents/local_tool_provider.py`; keep `tldw_chatbook/Chat/console_agent_bridge.py` within its pinned ceiling (`10374`).
- **Permission & approval invariants:** Read tools use `tags=()`, write tools use `tags=("mutates",)` on `local:__local__` (floored to `ask` by `HIGH_RISK_TAGS = {"mutates", "process"}`); narrowing-only through workspace `profile_id`, `persona_policy`, `local_kill_switch`, `ephemeral=True`, and `[tools] calendar_tools_enabled`.
- **Read-only & redaction invariants:** Refuse `calendar_update_item` on `provider`/`linked_projection` items (`item_read_only`); never echo raw Pydantic inputs (`include_input=False, include_url=False`) or credentials/secrets.

---

### Task 1: `CalendarToolService` & `[tools]` Config Gate (`Calendar_Interop/calendar_tool_service.py`)

**Files:**
- Create: `tldw_chatbook/Calendar_Interop/calendar_tool_service.py`
- Test: `Tests/Calendar/test_calendar_tool_service.py`

**Interfaces:**
- Consumes: `CalendarScopeService`, `CalendarBackend`, `tldw_api.calendar_schemas.*`, `Calendar_Interop.errors.*`, `runtime_policy.types.PolicyDeniedError`, `config.get_cli_setting`, `config.coerce_bool_setting`.
- Produces:
  - `CALENDAR_TOOL_NAMES: tuple[str, ...]` (the 9 canonical names)
  - `CALENDAR_READ_TOOL_NAMES: frozenset[str]` (4 read tools)
  - `CALENDAR_WRITE_TOOL_NAMES: frozenset[str]` (5 write tools)
  - `MAX_CALENDAR_TOOL_RESULT_BYTES: int = 64 * 1024`
  - `MAX_AGENT_AGENDA_WINDOW_DAYS: int = 90`
  - `CALENDAR_TOOL_SCHEMAS: dict[str, dict[str, Any]]` (JSON schema per tool derived from Pydantic models)
  - `CALENDAR_TOOL_DESCRIPTIONS: dict[str, str]`
  - `get_calendar_tools_enabled(*, default: bool = True) -> bool` (`TLDW_TOOLS_CALENDAR_TOOLS_ENABLED` → `get_cli_setting("tools", "calendar_tools_enabled", default)` → `default`)
  - `CalendarToolExecutionResult(ok: bool, payload_json: str | None = None, error_json: str | None = None)`
  - `CalendarToolService`:
    - `async def execute(self, tool_name: str, args: Mapping[str, Any], *, scope_service: Any, mode: str = "local") -> CalendarToolExecutionResult`

- [ ] **Step 1: Write failing tests in `Tests/Calendar/test_calendar_tool_service.py`**

Cover:
1. `get_calendar_tools_enabled`: defaults `True`, respects `[tools] calendar_tools_enabled = false`, env var `TLDW_TOOLS_CALENDAR_TOOLS_ENABLED` overrides config.
2. `calendar_list_calendars`, `calendar_get_agenda` (default 7-day window + custom window + >90-day rejection + truncation when >64 KiB), `calendar_get_week` against real in-memory `LocalCalendarDB` + `LocalCalendarService` + `CalendarScopeService`.
3. `calendar_get_item` in `local` mode returns full item + annotations + links; in `server` mode returns `item=None`, annotations, links, and explicit `note` without calling `scope.get_item`.
4. `calendar_create_item` (auto-ensuring default calendar when `calendar_id` omitted), `calendar_update_item` (sparse update, rejecting composite string `item_id="12:occ:0"` with `validation_error`, rejecting empty update with `validation_error`, and returning `item_read_only` on a `provider_owned` item).
5. `calendar_annotate_item`, `calendar_update_tags` (working on both `tldw` and `provider` items), `calendar_create_reminder` (delegating to `scope.create_reminder` with exact `CalendarReminderCreateRequest` fields).
6. Structured error translation: `CalendarRouteDisabledError` → `route_disabled`, `AuthenticationError` → `auth_required`, `CalendarPermissionDenied` → `permission_denied`, `PolicyDeniedError` → `policy_denied`, `CalendarNotFound`/`CalendarItemNotFound` → `not_found`, missing `scope_service` → `backend_unavailable`, invalid/extra args → `validation_error` with zero input echo!

- [ ] **Step 2: Run failing tests**

Run: `/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.venv/bin/pytest Tests/Calendar/test_calendar_tool_service.py -v`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement `tldw_chatbook/Calendar_Interop/calendar_tool_service.py`**

Implement the 9 Pydantic request models (`extra="forbid"`), schema/description maps, redacted validation helper, 64 KiB JSON bounding with safe item-list trimming (`truncated: true`), `get_calendar_tools_enabled`, and `CalendarToolService.execute(...)`.

- [ ] **Step 4: Run tests and ruff check**

Run: `/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.venv/bin/pytest Tests/Calendar/test_calendar_tool_service.py -v && /Users/macbook-dev/Documents/GitHub/tldw_chatbook/.venv/bin/ruff check tldw_chatbook/Calendar_Interop/calendar_tool_service.py Tests/Calendar/test_calendar_tool_service.py`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tldw_chatbook/Calendar_Interop/calendar_tool_service.py Tests/Calendar/test_calendar_tool_service.py
git commit -m "feat(calendar): add CalendarToolService and bounded 9-tool agent contract"
```

---

### Task 2: Standalone `CalendarToolProvider` (`Agents/calendar_tool_provider.py`)

**Files:**
- Create: `tldw_chatbook/Agents/calendar_tool_provider.py`
- Test: `Tests/Calendar/test_calendar_tool_provider.py`

**Interfaces:**
- Consumes: `CalendarToolService`, `CALENDAR_TOOL_NAMES`, `CALENDAR_WRITE_TOOL_NAMES`, `CALENDAR_TOOL_SCHEMAS`, `CALENDAR_TOOL_DESCRIPTIONS`, `HubTool`, `EffectiveToolState`, `MCPPendingCall`, `ToolCatalogEntry`, `ToolResult`, `ToolSchema`, `current_run_id`, `ApprovalStamp` / `approval_key_unanswered`.
- Produces:
  - `CALENDAR_TOOL_SERVER_KEY = "local:__local__"`
  - `CALENDAR_TOOL_SERVER_LABEL = "Calendar"`
  - `CalendarToolProvider`:
    - `__init__(self, *, scope_service_provider, resolve_state, main_loop=None, approval_callback=None, kill_switch=None, runtime_source_provider=None, tool_service=None, presentation_authority=None, invoke_timeout_seconds=30.0)`
    - `list_catalog() -> list[ToolCatalogEntry]`
    - `pending_gate_for(name, args, call_id, *, rationale="", run_id=None) -> MCPPendingCall | None`
    - `apply_batch_decisions(run_id, stamps) -> None`
    - `apply_index_read_decisions(run_id, pending, decisions) -> None` (no-op)
    - `apply_promotion_decisions(run_id, calls, decisions) -> None` (no-op)
    - `stamp_scope(run_id=None) -> ContextManager[None]`
    - `invoke(name, args, call_id) -> ToolResult`

- [ ] **Step 1: Write failing tests in `Tests/Calendar/test_calendar_tool_provider.py`**

Cover:
1. `list_catalog()`: returns all 9 tools when allowed/ask; omits tools whose `resolve_state` returns `"deny"`; returns `[]` when `kill_switch()` is `True`; NEVER calls `scope_service_provider()` during `list_catalog()` (zero lazy DB creation!).
2. HubTool tags: read tools carry `tags=()` (allowed under `local:__local__` default `allow`), write tools carry `tags=("mutates",)` (floored to `ask` by real `MCP/permission_store.py::resolve_effective_state` even under `server_default="allow"`!).
3. Batch approval flow via real `build_local_review_hook(provider, request_approvals)`:
   - Read tool (`allow`) executes without prompting.
   - Write tool (`ask`) produces `MCPPendingCall` with `server_key="local:__local__"`, `risk_tags=("mutates",)`, rationale; when approved (`approve_once`), `invoke()` succeeds; when denied (`deny`), `invoke()` fails closed without calling `scope_service_provider()`; stale stamps are cleared at start of next turn.
4. Fail-closed `invoke()` when unstamped `ask` has no `approval_callback`, when `kill_switch()` flips `True` mid-turn, or when `resolve_state()` flips to `"deny"` mid-turn.
5. `stamp_scope()` isolates nested sub-agent stamps from parent run stamps.
6. Async loop bridging: runs `CalendarScopeService` coroutines via `asyncio.run_coroutine_threadsafe(..., main_loop)` from a worker thread (`threading.Thread`) cleanly without event-loop errors; respects `runtime_source_provider()` (`"local"` vs `"server"`).

- [ ] **Step 2: Run failing tests**

Run: `/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.venv/bin/pytest Tests/Calendar/test_calendar_tool_provider.py -v`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement `tldw_chatbook/Agents/calendar_tool_provider.py`**

Implement `CalendarToolProvider` matching `LocalToolProvider`'s exact `build_local_review_hook` protocol, thread-safe per-run stamp map (`threading.RLock`), fail-closed invoke gating, lazy `scope_service_provider`, and `main_loop` bridging.

- [ ] **Step 4: Run tests and ruff check**

Run: `/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.venv/bin/pytest Tests/Calendar/test_calendar_tool_provider.py -v && /Users/macbook-dev/Documents/GitHub/tldw_chatbook/.venv/bin/ruff check tldw_chatbook/Agents/calendar_tool_provider.py Tests/Calendar/test_calendar_tool_provider.py`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tldw_chatbook/Agents/calendar_tool_provider.py Tests/Calendar/test_calendar_tool_provider.py
git commit -m "feat(calendar): add CalendarToolProvider with MCP permission store and batch review support"
```

---

### Task 3: Console Composition, Ordinary Tree, Bridge Wiring, & Collision Guard

**Files:**
- Modify: `tldw_chatbook/Agents/tool_catalog.py` (add literal `CALENDAR_RESERVED_TOOL_NAMES` only — zero new imports)
- Modify: `tldw_chatbook/Chat/console_ordinary_tree.py` (register `tree.other_maximum["calendar"]` when `not tree.session.ephemeral`)
- Modify: `tldw_chatbook/Chat/console_provider_composition.py` (add `_compose_calendar_provider` with function-local lazy imports, honoring `get_calendar_tools_enabled()`, `ephemeral`, `local_kill_switch`, `profile_id`, `persona_policy`, and returning `(provider, build_local_review_hook(...))`)
- Modify: `tldw_chatbook/Chat/console_chat_controller.py` (thin delegator `_compose_calendar_provider` if needed by controller pattern)
- Modify: `tldw_chatbook/Chat/console_agent_reply.py` (compose `calendar_provider, calendar_review_hook`, chain `calendar_review_hook` into `review_hook`, pass `calendar_provider` to preparation/bridge)
- Modify: `tldw_chatbook/Chat/console_agent_preparation.py` (thread `calendar_provider` + `CALENDAR_RESERVED_TOOL_NAMES` into `_non_colliding_skill_entries`)
- Modify: `tldw_chatbook/Chat/console_agent_bridge.py` (slim pass-through of `calendar_provider`, register when `not ephemeral`, add `CALENDAR_RESERVED_TOOL_NAMES` to skill/MCP collision sets — stay well inside the `10374` ratchet!)
- Test: `Tests/Calendar/test_calendar_console_integration.py`

**Interfaces:**
- Consumes: `CalendarToolProvider`, `get_calendar_tools_enabled`, `build_local_review_hook`, `CALENDAR_RESERVED_TOOL_NAMES`.
- Produces: End-to-end Console wiring where non-ephemeral Console runs advertise and gate `calendar_*` tools with zero startup/warmup import bloat and zero skill/MCP name shadowing.

- [ ] **Step 1: Write failing integration tests in `Tests/Calendar/test_calendar_console_integration.py`**

Cover:
1. `ToolCatalogRegistry` + `console_agent_bridge` registers `calendar_provider` on non-ephemeral runs, suppresses it on `ephemeral=True` runs, and prevents skills/MCP tools from shadowing `CALENDAR_RESERVED_TOOL_NAMES`.
2. `_compose_calendar_provider` returns `(None, None)` when `[tools] calendar_tools_enabled = false`, when `ephemeral=True`, or when `local_kill_switch` is ON; returns `(CalendarToolProvider, review_hook)` when enabled, applying `profile_id` and `persona_policy` narrowing (e.g. persona `require_confirmation` flooring a read tool to `ask`, or persona deny-by-default blocking unlisted tools).
3. Composing `CalendarToolProvider` does NOT access `app.calendar_scope_service` or create `tldw_chatbook_calendar.db` until a `calendar_*` tool is actually invoked.
4. Subprocess import-hygiene test verifying importing `Agents.tool_catalog` and `Chat.console_agent_bridge` does NOT eagerly import `Agents.calendar_tool_provider` or `Calendar_Interop.calendar_tool_service`.

- [ ] **Step 2: Run failing tests**

Run: `/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.venv/bin/pytest Tests/Calendar/test_calendar_console_integration.py -v`
Expected: FAIL

- [ ] **Step 3: Wire Console composition, ordinary tree, reply hook chaining, and bridge**

Apply minimal, lazy-import edits across the 7 Console/Agents files, keeping `console_agent_bridge.py` well under `10374` lines and `first-send-warmup` within `203` modules.

- [ ] **Step 4: Run integration tests + ADR-097 + ratchet tests**

Run: `/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.venv/bin/pytest Tests/Calendar/test_calendar_console_integration.py Tests/Performance/test_screen_preimport_payload_budget.py Tests/Architecture/test_module_size_ratchet.py -k "calendar or console_agent_bridge or local_tool_provider or config.py or preimport or warmup" -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tldw_chatbook/Agents/tool_catalog.py tldw_chatbook/Chat/console_ordinary_tree.py tldw_chatbook/Chat/console_provider_composition.py tldw_chatbook/Chat/console_chat_controller.py tldw_chatbook/Chat/console_agent_reply.py tldw_chatbook/Chat/console_agent_preparation.py tldw_chatbook/Chat/console_agent_bridge.py Tests/Calendar/test_calendar_console_integration.py
git commit -m "feat(calendar): wire CalendarToolProvider into Console composition, approvals, and bridge"
```

---

### Task 4: Final Verification, Governance Gates, & ADR-415 Finalization

**Files:**
- Modify: `backlog/decisions/415-calendar-console-agent-tools.md` (update status to `Accepted 2026-12-20 (implemented)`)
- Modify: `Docs/security/production-diagnostic-inventory.json` (only if `check_persistent_diagnostic_inventory.py` flags any reviewed new diagnostic logger calls)

- [ ] **Step 1: Run targeted test suites and all CI preflight gates**

Run:
```bash
/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.venv/bin/pytest Tests/Calendar/ Tests/App/test_boot_no_feature_db_files.py Tests/Performance/test_screen_preimport_payload_budget.py -q
/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.venv/bin/pytest Tests/Architecture/test_module_size_ratchet.py -k "console_agent_bridge or local_tool_provider or config.py" -q
/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.venv/bin/python scripts/check_adr_numbers.py
/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.venv/bin/python scripts/check_timestamp_writers.py
/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.venv/bin/python scripts/check_persistent_diagnostic_inventory.py
PATH="/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.venv/bin:$PATH" /Users/macbook-dev/Documents/GitHub/tldw_chatbook/.venv/bin/python Tests/lint/ruff_gate.py
```

- [ ] **Step 2: Finalize ADR-415 status & commit**

```bash
git add backlog/decisions/415-calendar-console-agent-tools.md
git commit -m "docs(calendar): finalize ADR-415 for Calendar Console agent tools"
```
