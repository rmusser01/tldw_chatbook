# Calendar Console Agent Tools (`calendar_*`) Design

- **Date:** 2026-12-20
- **Task:** `TASK-47971` (`Calendar: Console agent tools (calendar_*)`)
- **ADR:** `backlog/decisions/416-calendar-console-agent-tools.md` (extends `ADR-386`)
- **Status:** Approved (Approach A with 6 codebase-verified refinements)

---

## 1. Goal & Scope

Expose a bounded, permission-governed set of 9 `calendar_*` tools to Console agents so users can inspect their schedules and (with explicit approval) create, update, annotate, tag, or set reminders on calendar items across the active `local` or `server` Calendar backend via `CalendarScopeService`.

### In Scope
1. **Domain Tool Service (`tldw_chatbook/Calendar_Interop/calendar_tool_service.py`):**
   - Pure Pydantic-validated (`extra="forbid"`, redacted validation errors using `exc.errors(include_input=False, include_url=False)`) execution facade over `CalendarScopeService`.
   - 9 tools:
     - **Read (4):** `calendar_list_calendars`, `calendar_get_agenda`, `calendar_get_week`, `calendar_get_item`
     - **Write (5):** `calendar_create_item`, `calendar_update_item`, `calendar_annotate_item`, `calendar_update_tags`, `calendar_create_reminder`
   - Structured, markup-safe JSON responses (bounded to 64 KiB) and structured error codes (`item_read_only`, `route_disabled`, `auth_required`, `permission_denied`, `not_found`, `validation_error`, `backend_unavailable`, `policy_denied`) — never raw credentials or unhandled exceptions.
   - Config gate helper `get_calendar_tools_enabled() -> bool` (`TLDW_TOOLS_CALENDAR_TOOLS_ENABLED` → `get_cli_setting("tools", "calendar_tools_enabled", True)` → `True`), keeping `config.py` untouched.
2. **Standalone Console `ToolProvider` (`tldw_chatbook/Agents/calendar_tool_provider.py`):**
   - Registers the 9 `calendar_*` tools under hub `local:__local__` with `tags=()` for read tools and `tags=("mutates",)` for all 5 write tools (engaging `MCP/permission_store.py`'s `HIGH_RISK_TAGS = {"mutates", "process"}` floor so inherited `allow` permits reads while flooring writes to `ask`).
   - Implements the exact `LocalToolProvider` review protocol (`pending_gate_for`, `apply_batch_decisions`, `apply_index_read_decisions`, `apply_promotion_decisions`, `stamp_scope`) so `build_local_review_hook` chains directly with zero duplicated batch-approval code.
   - Fails closed on `invoke()` if the permission gate resolves to `deny` or an `ask` tool lacks an active per-turn approval stamp (using `approval_callback` fallback for single-call invocation when configured).
   - Lazy `scope_service_provider` callable so composing the provider on every Console turn NEVER accesses `app.calendar_scope_service` or creates `tldw_chatbook_calendar.db` unless a `calendar_*` tool is actually invoked.
   - Runs `CalendarScopeService` coroutines safely on the captured `main_loop` via `asyncio.run_coroutine_threadsafe(..., main_loop)` with a bounded timeout (or `asyncio.run` fallback only in isolated sync unit tests when `main_loop is None`).
3. **Console Composition, Bridge, & Collision Guard:**
   - `Agents/tool_catalog.py`: define literal `CALENDAR_RESERVED_TOOL_NAMES` (zero new module imports at boot/warmup).
   - `Chat/console_ordinary_tree.py`: register `"calendar"` in `tree.other_maximum["calendar"]` when `not tree.session.ephemeral` (zero new module imports).
   - `Chat/console_provider_composition.py`: add `_compose_calendar_provider(...)` (function-local lazy imports of `CalendarToolProvider` & `CalendarToolService`), honoring `get_calendar_tools_enabled()`, `ephemeral`, `local_kill_switch`, workspace `profile_id`, `persona_policy` (`persona_floor_state` + deny-by-default narrowing), and returning `(provider, build_local_review_hook(provider, bound_request_approvals))`.
   - `Chat/console_agent_reply.py`, `Chat/console_agent_preparation.py`, `Chat/console_agent_bridge.py`: slim pass-through wiring of `calendar_provider` + chaining `calendar_review_hook` + adding `CALENDAR_RESERVED_TOOL_NAMES` to `_non_colliding_skill_entries` / MCP collision sets (keeping `console_agent_bridge.py` well within its module-size ratchet).

### Out of Scope
- Destructive item/calendar deletion (`calendar_delete_item`, `calendar_delete_calendar`), calendar creation/sharing/memberships, and all external CalDAV account/credential/sync tools.
- Exposing `calendar_*` via external MCP server (`MCP/local_server.py`).
- Any eager import of `Calendar_Interop` or `CalendarToolProvider` during app boot or `first-send-warmup`.

---

## 2. Global Constraints

- **Zero new dependencies:** Python ≥3.12 stdlib + existing core dependencies (`pydantic`, `zoneinfo`).
- **Zero startup DB creation:** `tldw_chatbook_calendar.db` must NOT be created at app boot or during Console catalog composition — only when a `calendar_*` tool actually executes in `local` mode.
- **ADR-097 boot & warmup budgets:** `preimport-payload` and `first-send-warmup` must stay within budget (zero top-level imports of new Calendar tool modules in boot/warmup files).
- **Module-size ratchets (`Tests/Architecture/test_module_size_ratchet.py`):** Zero lines added to `config.py` and `Agents/local_tool_provider.py`; keep `Chat/console_agent_bridge.py` within its pinned ceiling (`10374`).
- **Permission & Approval Discipline:**
  - Read tools (`calendar_list_calendars`, `calendar_get_agenda`, `calendar_get_week`, `calendar_get_item`): `tags=()` on `local:__local__`.
  - Write tools (`calendar_create_item`, `calendar_update_item`, `calendar_annotate_item`, `calendar_update_tags`, `calendar_create_reminder`): `tags=("mutates",)` on `local:__local__` (floored to `ask` by `HIGH_RISK_TAGS`).
  - Narrowing-only: workspace `profile_id`, `persona_policy`, `local_kill_switch`, `ephemeral=True`, and `[tools] calendar_tools_enabled = false` can only narrow/deny — never widen permissions.
- **Read-only item protection & secret safety:** Never allow `calendar_update_item` on `provider` or `linked_projection` items; never return raw credentials/tokens or unredacted Pydantic inputs.

---

## 3. Detailed Tool Contracts

### 3.1 Tool Names (`CALENDAR_RESERVED_TOOL_NAMES`)
1. `calendar_list_calendars`
   - Args: `include_archived: bool = False`, `limit: int = Field(default=50, ge=1, le=200)`
   - Output: `{"source": mode, "total": int, "truncated": bool, "calendars": [...]}`
2. `calendar_get_agenda`
   - Args: `start_at: str | None = None`, `end_at: str | None = None`, `calendar_id: int | None = None`, `timezone: str | None = None`, `limit: int = Field(default=100, ge=1, le=200)`
   - Defaults: if `start_at` omitted → start of today (UTC or requested `timezone`); if `end_at` omitted → `start_at + 7 days`. Window capped at `90` days for agent calls.
   - Output: `{"source": mode, "start_at": ..., "end_at": ..., "total": int, "truncated": bool, "partial": bool, "warnings": [...], "items": [...]}`
3. `calendar_get_week`
   - Args: `start_date: str | None = None` (`YYYY-MM-DD`, default Monday of current week), `calendar_id: int | None = None`, `timezone: str | None = None`, `limit: int = Field(default=200, ge=1, le=200)`
   - Output: `{"source": mode, "start_at": ..., "end_at": ..., "total": int, "truncated": bool, "partial": bool, "warnings": [...], "items": [...]}`
4. `calendar_get_item`
   - Args: `item_id: int = Field(..., ge=1)`
   - **Local mode:** calls `scope.get_item(item_id, mode="local")`, `scope.list_annotations(item_id, mode="local")`, `scope.list_links(item_id, mode="local")` → returns `{"source": "local", "item": {...}, "annotations": [...], "links": [...]}`.
   - **Server mode:** calls `scope.list_annotations(item_id, mode="server")` and `scope.list_links(item_id, mode="server")` → returns `{"source": "server", "item_id": item_id, "item": None, "annotations": [...], "links": [...], "note": "tldw_server does not expose GET /items/{item_id}; read item scalar fields from calendar_get_agenda or calendar_get_week."}`.
5. `calendar_create_item`
   - Args: `title: str`, `kind: Literal["event", "todo"] = "event"`, `calendar_id: int | None = None`, `start_at: str | None = None`, `end_at: str | None = None`, `due_at: str | None = None`, `all_day: bool = False`, `timezone: str | None = None`, `description: str | None = None`, `location: str | None = None`, `status: str | None = None`, `local_tags: list[str] | None = None`, `rrule: str | None = None`
   - Behavior: if `calendar_id is None`, ensures/uses default calendar (`scope.ensure_default_calendar(mode=mode)`). Builds `CalendarItemCreateRequest` and calls `scope.create_item(req, mode=mode)`.
6. `calendar_update_item`
   - Args: `item_id: int = Field(..., ge=1)` (rejects string/composite occurrence IDs like `"12:occ:0"` with a clear `validation_error` guiding the caller to pass integer `calendar_item_id`), plus sparse optional fields (`title`, `description`, `location`, `start_at`, `end_at`, `due_at`, `timezone`, `all_day`, `status`, `local_tags`). Requires at least one field set.
   - Behavior: builds sparse `CalendarItemUpdateRequest` and calls `scope.update_item(item_id, req, mode=mode)`. `provider` / `linked_projection` items raise `CalendarReadOnlyError` → returned as structured `{"code": "item_read_only", "message": ...}`.
7. `calendar_annotate_item`
   - Args: `item_id: int = Field(..., ge=1)`, `body: str = Field(..., min_length=1, max_length=8000)`, `tags: list[str] | None = None`
   - Behavior: calls `scope.create_annotation(item_id, CalendarAnnotationCreateRequest(...), mode=mode)`.
8. `calendar_update_tags`
   - Args: `item_id: int = Field(..., ge=1)`, `tags: list[str] = Field(default_factory=list)`
   - Behavior: calls `scope.update_local_tags(item_id, CalendarLocalTagsUpdateRequest(tags=tags), mode=mode)`.
9. `calendar_create_reminder`
   - Args: `item_id: int = Field(..., ge=1)`, `title: str = Field(..., min_length=1, max_length=200)`, `schedule_kind: Literal["one_time", "recurring"] = "one_time"`, `run_at: str | None = None`, `cron: str | None = None`, `timezone: str | None = None`, `body: str | None = None`, `enabled: bool = True` (matching `CalendarReminderCreateRequest` / `ReminderTaskCreateRequest` verbatim).
   - Behavior: builds `CalendarReminderCreateRequest` and calls `scope.create_reminder(req, mode=mode)`.

### 3.2 Structured Result & Error Envelope
- Success: `ToolResult(call_id=..., name=..., ok=True, content=json_str)` capped at `MAX_CALENDAR_TOOL_RESULT_BYTES = 64 * 1024` (if an agenda/week list exceeds 64 KiB, trim trailing items and set `"truncated": true` rather than producing malformed JSON!).
- Failure: `ToolResult(call_id=..., name=..., ok=False, error=json.dumps({"code": ..., "message": ...}))`:
  - `CalendarReadOnlyError` → `"item_read_only"`
  - `CalendarRouteDisabledError` → `"route_disabled"`
  - `AuthenticationError` → `"auth_required"`
  - `CalendarPermissionDenied` → `"permission_denied"`
  - `PolicyDeniedError` → `"policy_denied"`
  - `CalendarNotFound` / `CalendarItemNotFound` → `"not_found"`
  - `CalendarValidationError` / Pydantic `ValidationError` → `"validation_error"`
  - `CalendarError` / `ValueError` (missing backend) → `"backend_unavailable"` or `"calendar_error"`

### 3.3 Approval & Narrowing Pipeline (`CalendarToolProvider`)
- Mirrors `LocalToolProvider`'s exact discipline:
  - `list_catalog()`: filters out any tool whose resolved state is `"deny"` (via `resolve_state(hub_tool)` and `kill_switch()`).
  - `pending_gate_for(name, args, call_id, rationale="", run_id=None)`:
    - Returns `None` if `name` is not owned by this provider, if resolved state is `"allow"`, or if `"deny"` (denied tools fail closed in `invoke()` without prompting).
    - When state is `"ask"`, returns `MCPPendingCall(server_key="local:__local__", server_label="Calendar", tool_name=name, llm_name=name, args=dict(args), description=..., risk_tags=tool.tags, call_id=call_id, rationale=rationale, ...)`.
  - `apply_batch_decisions(run_id, stamps)`: stores per-run stamps keyed by `run_id`; clears prior stamps on empty `{}` at start of each turn.
  - `stamp_scope(run_id)`: context manager isolating nested sub-agent approval stamps.
  - `invoke(name, args, call_id)`:
    1. Check `kill_switch()` → fail closed (`"Tool execution disabled by kill switch."`).
    2. Re-resolve fresh state via `resolve_state(hub_tool)` → if `"deny"`, fail closed (`"Tool call denied by permission policy."`).
    3. If `"ask"`: consult current `run_id` stamp (or invoke single-call `approval_callback` fallback if unstamped); if not approved (`approve_once` / `approve_session` / `approve_always`), fail closed (`"Tool call denied."`).
    4. Resolve `mode` via `runtime_source_provider()` (`"local"` default), lazily fetch `scope = scope_service_provider()`, and execute via `CalendarToolService`.
    5. Never leak raw credentials, secrets, or tracebacks.
