# ADR-416: Calendar Console Agent Tools (`calendar_*`)

Status: Accepted 2026-12-20 (implemented)
Date: 2026-12-20
Task: `TASK-47971`
Spec: [Calendar Console Agent Tools Design](../../Docs/superpowers/specs/2026-12-20-calendar-console-tools-design.md)
Plan: [Calendar Console Agent Tools Plan](../../Docs/superpowers/plans/2026-12-20-calendar-console-tools.md)
Extends: [ADR-386](386-calendar-local-server-interop-and-screen.md)
Preserves: [ADR-032](032-local-agent-tools-and-approval-boundaries.md), [ADR-097](097-startup-import-and-lazy-screen-budget.md), [ADR-325](325-workspace-assistant-defaults.md)

## Context

ADR-386 shipped Chatbook's Calendar subsystem (`CalendarScopeService`, `LocalCalendarService`, `ServerCalendarService`) and F11 Calendar screen, deferring Console agent tool integration (`TASK-47971`). Console users need assistants to inspect agendas/weeks/items and safely create, update, annotate, tag, or set reminders on calendar items across both `local` and `server` backends while respecting Chatbook's permission store, workspace/persona narrowing, ephemeral session isolation, zero-startup-DB guarantee, and ADR-097 boot/warmup budgets.

*(Numbering note: ADR-415 is owned by PR #4315 (ADR-414 is owned by static-typecheck-gate) `feat(calendar): add guarded local-mode read-only CalDAV import`; this decision takes ADR-416 to keep both PRs collision-free regardless of merge order.)*

## Decision

1. **Standalone `CalendarToolProvider` (`Agents/calendar_tool_provider.py`) over `CalendarToolService` (`Calendar_Interop/calendar_tool_service.py`).**
   Keep Calendar tools separate from `Agents/local_tool_provider.py` (which is at its module-size ratchet ceiling) and separate from `MCP/local_server.py`. `CalendarToolService` validates inputs with Pydantic (`extra="forbid"`, `include_input=False`), invokes `CalendarScopeService` with the session's active source (`local` vs `server`), enforces read-only protection on `provider` and `linked_projection` items, and returns bounded (64 KiB) structured JSON payloads/errors.

2. **Bounded 9-tool surface with read/mutates approval split on `local:__local__`.**
   - Expose 4 read tools (`calendar_list_calendars`, `calendar_get_agenda`, `calendar_get_week`, `calendar_get_item`) with `tags=()`, and 5 write tools (`calendar_create_item`, `calendar_update_item`, `calendar_annotate_item`, `calendar_update_tags`, `calendar_create_reminder`) with `tags=("mutates",)`.
   - Using `tags=("mutates",)` engages `MCP/permission_store.py`'s `HIGH_RISK_TAGS = {"mutates", "process"}` floor so inherited `allow` permits read tools while flooring all 5 write tools to `ask` unless explicitly overridden.
   - Deliberately exclude destructive item/calendar deletion and all CalDAV account/credential/sync management tools from the agent surface.
   - In `server` mode, `calendar_get_item` returns annotations and links alongside an explicit note explaining that `tldw_server#3019` has no `GET /items/{item_id}` endpoint and scalar fields come from `calendar_get_agenda` / `calendar_get_week`.

3. **Config gating, ephemeral suppression, and review-hook reuse.**
   - Gate behind `[tools] calendar_tools_enabled` (default `True`, env `TLDW_TOOLS_CALENDAR_TOOLS_ENABLED`) via a lazy helper inside `Calendar_Interop/calendar_tool_service.py` (zero lines added to `config.py`).
   - Suppress `CalendarToolProvider` completely in ephemeral/temporary sessions (`ephemeral=True`) and whenever `local_kill_switch` is active.
   - Implement the `LocalToolProvider` batch-review protocol (`pending_gate_for`, `apply_batch_decisions`, `stamp_scope`) so `Chat/console_local_review_hook.py::build_local_review_hook` chains directly in `console_agent_reply.py` with zero duplicated approval plumbing.
   - Reserve `CALENDAR_RESERVED_TOOL_NAMES` as a literal `frozenset` in `Agents/tool_catalog.py` and register `"calendar"` in `Chat/console_ordinary_tree.py` (`tree.other_maximum["calendar"]`) so skills/MCP cannot shadow `calendar_*` and workspace/persona narrowing applies uniformly.

4. **Lazy composition & zero startup/warmup cost (ADR-097).**
   - Import `CalendarToolProvider` and `CalendarToolService` strictly inside `_compose_calendar_provider()` (function-local imports, zero top-level imports in boot/warmup modules).
   - Access `app.calendar_scope_service` lazily via a callable only when a tool is invoked, ensuring zero `tldw_chatbook_calendar.db` creation during app boot or Console catalog composition.

## Alternatives Considered

- **Add `calendar_*` inside `Agents/local_tool_provider.py`:** Rejected because `local_tool_provider.py` is already at its hard module-size ratchet (`5673/5673` lines) and Calendar has distinct `CalendarScopeService` async bridging and `local`/`server` semantics.
- **Expose `calendar_*` only via `MCP/local_server.py`:** Rejected because it ties Console Calendar tools to `[mcp]` runtime lifecycle rather than `[tools] calendar_tools_enabled` and fails when MCP is disabled.
- **Allow destructive `calendar_delete_item` or CalDAV account admin tools in v1:** Rejected to keep the initial agent tool surface minimal, non-destructive, and free of credential-management flows.

## Consequences

- **Positive:** Console agents gain safe, approval-governed Calendar read/write capabilities across both `local` and `server` modes with zero new dependencies, zero `config.py`/`local_tool_provider.py` growth, and full ADR-032/097/325 compliance.
- **Trade-offs:** Adds one new `ToolProvider` seam in `console_provider_composition.py` / `console_agent_bridge.py` / `console_ordinary_tree.py` and defers destructive deletes, copy-to-local, and link management to future incremental expansion if requested.
