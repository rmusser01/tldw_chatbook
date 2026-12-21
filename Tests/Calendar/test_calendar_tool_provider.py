"""Tests for CalendarToolProvider permission gating, review hook, and loop bridging."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest

from tldw_chatbook.Agents.agent_models import ToolCall, ToolResult
from tldw_chatbook.Agents.approval_provenance import ApprovalDecisions
from tldw_chatbook.Agents.calendar_tool_provider import (
    CALENDAR_TOOL_SERVER_KEY,
    CALENDAR_TOOL_SERVER_LABEL,
    CalendarToolProvider,
)
from tldw_chatbook.Agents.run_context import current_run_id, use_run_id
from tldw_chatbook.Agents.tool_catalog import ToolCatalogRegistry
from tldw_chatbook.Calendar_Interop import (
    CalendarScopeService,
    LocalCalendarDB,
    LocalCalendarService,
)
from tldw_chatbook.Calendar_Interop.calendar_tool_service import (
    CALENDAR_READ_TOOL_NAMES,
    CALENDAR_TOOL_NAMES,
    CALENDAR_TOOL_SCHEMAS,
    CALENDAR_WRITE_TOOL_NAMES,
)
from tldw_chatbook.Chat.console_chat_controller import build_local_review_hook
from tldw_chatbook.MCP.hub_tool_catalog import HubTool
from tldw_chatbook.MCP.permission_store import (
    EffectiveToolState,
    resolve_effective_state,
)
from tldw_chatbook.tldw_api.calendar_schemas import (
    CalendarAnnotationListResponse,
    CalendarLinkListResponse,
)


def _make_local_scope() -> tuple[LocalCalendarDB, CalendarScopeService]:
    db = LocalCalendarDB(":memory:")
    local_svc = LocalCalendarService(db=db)
    return db, CalendarScopeService(local_service=local_svc)


def _store_payload(
    *,
    server_default: str | None = "allow",
    global_default: str = "ask",
    tool_overrides: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    server_entry: dict[str, Any] = {}
    if server_default is not None:
        server_entry["default"] = server_default
    if tool_overrides:
        server_entry["tools"] = dict(tool_overrides)
    return {
        "schema_version": 1,
        "kill_switch": False,
        "profiles": {
            "default": {
                "global_default": global_default,
                "servers": {CALENDAR_TOOL_SERVER_KEY: server_entry},
            }
        },
    }


def _allow_reads_ask_writes(hub: HubTool) -> EffectiveToolState:
    if hub.name in CALENDAR_WRITE_TOOL_NAMES:
        return EffectiveToolState(
            state="ask", origin="server_default", risk_floored=True
        )
    return EffectiveToolState(state="allow", origin="server_default")


def _all_allow(_hub: HubTool) -> EffectiveToolState:
    return EffectiveToolState(state="allow", origin="tool_override")


class _RunningLoopThread:
    """Own a dedicated running asyncio event loop on a background thread."""

    def __init__(self) -> None:
        self.loop: asyncio.AbstractEventLoop | None = None
        self.thread_id: int | None = None
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        self.thread_id = threading.get_ident()
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self.loop = loop
        self._ready.set()
        try:
            loop.run_forever()
        finally:
            loop.close()

    def start(self) -> asyncio.AbstractEventLoop:
        self._thread.start()
        assert self._ready.wait(timeout=5.0)
        assert self.loop is not None
        return self.loop

    def stop(self) -> None:
        if self.loop is not None and self.loop.is_running():
            self.loop.call_soon_threadsafe(self.loop.stop)
        self._thread.join(timeout=5.0)


def test_list_catalog_returns_all_nine_without_calling_scope_provider() -> None:
    calls: list[str] = []

    def fail_scope() -> Any:
        calls.append("scope")
        raise AssertionError("scope_service_provider must not be called in list_catalog")

    def fail_source() -> str:
        calls.append("source")
        raise AssertionError("runtime_source_provider must not be called in list_catalog")

    provider = CalendarToolProvider(
        scope_service_provider=fail_scope,
        resolve_state=_allow_reads_ask_writes,
        runtime_source_provider=fail_source,
    )

    entries = provider.list_catalog()
    assert [entry.name for entry in entries] == list(CALENDAR_TOOL_NAMES)
    assert all(entry.id == f"calendar:{entry.name}" for entry in entries)
    assert all(entry.source == "calendar" for entry in entries)
    assert all(entry.one_line_description for entry in entries)
    assert calls == []

    schema = provider.load_schema("calendar:calendar_get_agenda")
    assert schema.name == "calendar_get_agenda"
    assert schema.id == "calendar:calendar_get_agenda"
    assert schema.parameters == CALENDAR_TOOL_SCHEMAS["calendar_get_agenda"]
    schema.parameters["properties"]["mutated"] = {"type": "string"}
    assert "mutated" not in provider.hub_tool_for("calendar_get_agenda").input_schema["properties"]
    assert calls == []


def test_list_catalog_omits_denied_and_resolver_errors_and_respects_kill_switch() -> None:
    denied_names = {"calendar_create_reminder", "calendar_update_item"}
    error_names = {"calendar_annotate_item"}

    def resolve(hub: HubTool) -> EffectiveToolState:
        if hub.name in denied_names:
            return EffectiveToolState(state="deny", origin="tool_override")
        if hub.name in error_names:
            raise RuntimeError("store unreadable")
        return EffectiveToolState(state="allow", origin="server_default")

    killed = False
    provider = CalendarToolProvider(
        scope_service_provider=lambda: pytest.fail("must not be called"),
        resolve_state=resolve,
        kill_switch=lambda: killed,
    )

    visible = {entry.name for entry in provider.list_catalog()}
    assert visible == set(CALENDAR_TOOL_NAMES) - denied_names - error_names

    killed = True
    assert provider.list_catalog() == []


def test_list_catalog_fails_closed_when_kill_switch_raises() -> None:
    def broken_switch() -> bool:
        raise RuntimeError("switch read failed")

    provider = CalendarToolProvider(
        scope_service_provider=lambda: pytest.fail("must not be called"),
        resolve_state=_all_allow,
        kill_switch=broken_switch,
    )
    assert provider.list_catalog() == []


def test_load_schema_rejects_unknown_and_foreign_prefix() -> None:
    provider = CalendarToolProvider(
        scope_service_provider=lambda: pytest.fail("must not be called"),
        resolve_state=_all_allow,
    )
    with pytest.raises(KeyError):
        provider.load_schema("calendar_unknown")
    with pytest.raises(KeyError):
        provider.load_schema("mcp:calendar_get_agenda")


def test_tool_catalog_registry_compatibility() -> None:
    db, scope = _make_local_scope()
    try:
        provider = CalendarToolProvider(
            scope_service_provider=lambda: scope,
            resolve_state=_all_allow,
        )
        registry = ToolCatalogRegistry()
        registry.register_provider(provider)
        catalog_names = {entry.name for entry in registry.list_catalog()}
        assert set(CALENDAR_TOOL_NAMES).issubset(catalog_names)
        result = registry.invoke_by_name("calendar_list_calendars", {})
        assert result.ok is True
        payload = json.loads(result.content)
        assert payload["source"] == "local"
        assert payload["calendars"] == []
    finally:
        db.close()


def test_hub_tool_tags_engage_real_permission_store_floor() -> None:
    payload = _store_payload(server_default="allow", global_default="ask")
    provider = CalendarToolProvider(
        scope_service_provider=lambda: pytest.fail("must not be called"),
        resolve_state=lambda hub: resolve_effective_state(payload, hub),
    )

    for name in CALENDAR_READ_TOOL_NAMES:
        hub = provider.hub_tool_for(name)
        assert hub.server_key == CALENDAR_TOOL_SERVER_KEY == "local:__local__"
        assert hub.server_label == CALENDAR_TOOL_SERVER_LABEL == "Calendar"
        assert hub.source == "local"
        assert hub.executable is True
        assert hub.stale is False
        assert hub.tags == ()
        eff = resolve_effective_state(payload, hub)
        assert eff.state == "allow"
        assert eff.risk_floored is False

    for name in CALENDAR_WRITE_TOOL_NAMES:
        hub = provider.hub_tool_for(name)
        assert hub.server_key == CALENDAR_TOOL_SERVER_KEY == "local:__local__"
        assert hub.server_label == CALENDAR_TOOL_SERVER_LABEL == "Calendar"
        assert hub.source == "local"
        assert hub.executable is True
        assert hub.stale is False
        assert hub.tags == ("mutates",)
        eff = resolve_effective_state(payload, hub)
        assert eff.state == "ask"
        assert eff.origin == "server_default"
        assert eff.risk_floored is True


def test_build_local_review_hook_allows_reads_and_approves_writes() -> None:
    db, scope = _make_local_scope()
    payload = _store_payload(server_default="allow")
    seen_pending: list[Any] = []
    presentation = SimpleNamespace(source="local")

    def request_approvals(rows: list[Any]) -> dict[str, str]:
        seen_pending.extend(rows)
        return {row.call_id: "approve_once" for row in rows}

    try:
        provider = CalendarToolProvider(
            scope_service_provider=lambda: scope,
            resolve_state=lambda hub: resolve_effective_state(payload, hub),
            presentation_authority=presentation,  # type: ignore[arg-type]
        )
        hook = build_local_review_hook(provider, request_approvals)

        with use_run_id("run-1"):
            read_verdicts = hook(
                [ToolCall(name="calendar_list_calendars", args={}, call_id="c-read")],
                "run-1",
            )
            assert read_verdicts == {}
            assert seen_pending == []
            read_res = provider.invoke("calendar_list_calendars", {}, "c-read")
            assert read_res.ok is True

            write_call = ToolCall(
                name="calendar_create_item",
                args={
                    "title": "Team Sync",
                    "start_at": "2026-12-21T10:00:00Z",
                    "end_at": "2026-12-21T11:00:00Z",
                },
                call_id="c-write",
                rationale="User asked to schedule a team sync.",
            )
            write_verdicts = hook([write_call], "run-1")
            assert write_verdicts["c-write"].verdict == "proceed"
            assert len(seen_pending) == 1
            pending = seen_pending[0]
            assert pending.server_key == "local:__local__"
            assert pending.server_label == "Calendar"
            assert pending.tool_name == "calendar_create_item"
            assert pending.llm_name == "calendar_create_item"
            assert pending.call_id == "c-write"
            assert pending.rationale == "User asked to schedule a team sync."
            assert pending.reason == "risk_floored"
            assert pending.effects == ("mutates_local",)
            assert pending.options == ("approve_once", "deny")
            assert pending.arguments["title"] == "Team Sync"
            assert pending.presentation_authority is presentation
            assert provider.hub_tool_for("calendar_create_item").tags == ("mutates",)

            write_res = provider.invoke("calendar_create_item", write_call.args, "c-write")
            assert write_res.ok is True
            created = json.loads(write_res.content)["item"]
            assert created["title"] == "Team Sync"
    finally:
        db.close()


def test_build_local_review_hook_deny_and_stale_stamp_clearing() -> None:
    scope_calls = 0

    def fail_scope() -> Any:
        nonlocal scope_calls
        scope_calls += 1
        raise AssertionError("denied or stale call must not invoke scope_service_provider")

    payload = _store_payload(server_default="allow")
    provider = CalendarToolProvider(
        scope_service_provider=fail_scope,
        resolve_state=lambda hub: resolve_effective_state(payload, hub),
    )

    deny_hook = build_local_review_hook(
        provider, lambda rows: {row.call_id: "deny" for row in rows}
    )
    with use_run_id("run-deny"):
        verdicts = deny_hook(
            [ToolCall(name="calendar_create_item", args={"title": "Blocked"}, call_id="c1")],
            "run-deny",
        )
        assert verdicts["c1"].verdict != "proceed"
        assert verdicts["c1"].approval_decision == "denied"
        res = provider.invoke("calendar_create_item", {"title": "Blocked"}, "c1")
        assert res.ok is False
        assert res.outcome == "blocked"
        assert res.approval_decision == "denied"
        assert scope_calls == 0

    # Approve on turn 1, then raising approval round trip on turn 2 must clear prior stamp.
    with use_run_id("run-stale"):
        provider.apply_batch_decisions("run-stale", {"calendar_create_item": "approve_once"})

        def boom(_rows: list[Any]) -> dict[str, str]:
            raise RuntimeError("modal closed")

        failing_hook = build_local_review_hook(provider, boom)
        with pytest.raises(RuntimeError, match="modal closed"):
            failing_hook(
                [ToolCall(name="calendar_create_item", args={"title": "Turn 2"}, call_id="c2")],
                "run-stale",
            )
        stale_res = provider.invoke("calendar_create_item", {"title": "Turn 2"}, "c2")
        assert stale_res.ok is False
        assert stale_res.outcome == "blocked"
        assert scope_calls == 0


def test_build_local_review_hook_handles_unresolved_and_timeout_siblings() -> None:
    payload = _store_payload(server_default="allow")
    provider = CalendarToolProvider(
        scope_service_provider=lambda: pytest.fail("must not be called"),
        resolve_state=lambda hub: resolve_effective_state(payload, hub),
    )

    unresolved = ApprovalDecisions({"c1": "deny"})
    unresolved.unresolved_keys = frozenset({"c1"})
    hook_unresolved = build_local_review_hook(provider, lambda _rows: unresolved)
    verdicts_unresolved = hook_unresolved(
        [ToolCall(name="calendar_create_item", args={"title": "A"}, call_id="c1")],
        "run-u",
    )
    assert verdicts_unresolved["c1"].verdict != "proceed"
    assert verdicts_unresolved["c1"].approval_decision is None

    hook_timeout = build_local_review_hook(
        provider, lambda _rows: {"c1": "approve_once", "c2": "timeout"}
    )
    verdicts_timeout = hook_timeout(
        [
            ToolCall(name="calendar_create_item", args={"title": "A"}, call_id="c1"),
            ToolCall(name="calendar_create_item", args={"title": "B"}, call_id="c2"),
        ],
        "run-t",
    )
    assert verdicts_timeout["c1"].verdict == "proceed"
    assert verdicts_timeout["c2"].verdict != "proceed"


def test_invoke_fails_closed_on_unknown_unstamped_midturn_kill_and_deny() -> None:
    scope_calls = 0

    def fail_scope() -> Any:
        nonlocal scope_calls
        scope_calls += 1
        raise AssertionError("scope_service_provider must not be called")

    killed = False
    state_mode = "ask"

    def resolve(_hub: HubTool) -> EffectiveToolState:
        if state_mode == "raise":
            raise RuntimeError("resolver boom")
        return EffectiveToolState(state=state_mode, origin="server_default")

    provider = CalendarToolProvider(
        scope_service_provider=fail_scope,
        resolve_state=resolve,
        kill_switch=lambda: killed,
    )

    with use_run_id("run-fc"):
        # Unknown tool & foreign prefix
        unknown_res = provider.invoke("calendar_nope", {}, "c0")
        assert unknown_res.ok is False
        assert json.loads(unknown_res.error)["code"] == "validation_error"

        foreign_res = provider.invoke("local:calendar_list_calendars", {}, "c0b")
        assert foreign_res.ok is False
        assert json.loads(foreign_res.error)["code"] == "validation_error"

        # Unstamped ask without approval_callback
        unstamped = provider.invoke("calendar_create_item", {"title": "X"}, "c1")
        assert unstamped.ok is False
        assert unstamped.outcome == "blocked"

        # Stamp approve_once, then flip kill_switch True mid-turn
        provider.apply_batch_decisions("run-fc", {"calendar_create_item": "approve_once"})
        killed = True
        kill_res = provider.invoke("calendar_create_item", {"title": "X"}, "c2")
        assert kill_res.ok is False
        assert kill_res.outcome == "blocked"
        assert "kill switch" in kill_res.error.lower()

        # Flip kill_switch back off, then flip resolve_state to deny mid-turn
        killed = False
        state_mode = "deny"
        deny_res = provider.invoke("calendar_create_item", {"title": "X"}, "c3")
        assert deny_res.ok is False
        assert deny_res.outcome == "blocked"
        assert deny_res.approval_decision == "denied"

        # Flip resolve_state to raise mid-turn
        state_mode = "raise"
        err_res = provider.invoke("calendar_create_item", {"title": "X"}, "c4")
        assert err_res.ok is False
        assert err_res.outcome == "blocked"
        assert "permission" in err_res.error.lower()

    assert scope_calls == 0


def test_invoke_uses_approval_callback_fallback_for_unstamped_ask() -> None:
    db, scope = _make_local_scope()
    callback_calls: list[Any] = []
    decision = "approve_once"

    def callback(rows: list[Any]) -> dict[str, str]:
        callback_calls.extend(rows)
        if decision == "raise":
            raise RuntimeError("callback error")
        return {rows[0].call_id: decision}

    try:
        provider = CalendarToolProvider(
            scope_service_provider=lambda: scope,
            resolve_state=_allow_reads_ask_writes,
            approval_callback=callback,
        )
        with use_run_id("run-cb"):
            res = provider.invoke(
                "calendar_create_item",
                {"title": "Callback Created", "start_at": "2026-12-22T09:00:00Z"},
                "cb-1",
            )
            assert res.ok is True
            assert len(callback_calls) == 1
            assert callback_calls[0].call_id == "cb-1"

            decision = "deny"
            denied = provider.invoke(
                "calendar_create_item", {"title": "Should Not Create"}, "cb-2"
            )
            assert denied.ok is False
            assert denied.outcome == "blocked"
            assert denied.approval_decision == "denied"

            decision = "raise"
            failed = provider.invoke(
                "calendar_create_item", {"title": "Callback Error"}, "cb-3"
            )
            assert failed.ok is False
            assert failed.outcome == "blocked"
    finally:
        db.close()


def test_stamp_scope_isolates_nested_subagent_and_restores_parent() -> None:
    db, scope = _make_local_scope()
    try:
        provider = CalendarToolProvider(
            scope_service_provider=lambda: scope,
            resolve_state=_allow_reads_ask_writes,
        )
        with use_run_id("parent-run"):
            provider.apply_batch_decisions(
                "parent-run", {"calendar_create_item": "approve_once"}
            )
            assert current_run_id() == "parent-run"

            # Same run_id nested scope clears on entry and restores on exit even after error.
            with pytest.raises(RuntimeError, match="inner failure"):
                with provider.stamp_scope():
                    nested_blocked = provider.invoke(
                        "calendar_create_item", {"title": "Hidden"}, "n1"
                    )
                    assert nested_blocked.ok is False
                    assert nested_blocked.outcome == "blocked"
                    raise RuntimeError("inner failure")

            # Child with its own run_id does not inherit parent stamps or overwrite them.
            with provider.stamp_scope("child-run"):
                with use_run_id("child-run"):
                    child_blocked = provider.invoke(
                        "calendar_create_item", {"title": "Child"}, "c1"
                    )
                    assert child_blocked.ok is False
                    assert child_blocked.outcome == "blocked"
                    provider.apply_batch_decisions(
                        "child-run", {"calendar_update_tags": "approve_once"}
                    )

            # Parent still has its original stamp, and child stamp did not leak.
            parent_ok = provider.invoke(
                "calendar_create_item",
                {"title": "Parent Allowed", "start_at": "2026-12-23T09:00:00Z"},
                "p1",
            )
            assert parent_ok.ok is True
            parent_no_leak = provider.invoke(
                "calendar_update_tags", {"item_id": 1, "tags": ["x"]}, "p2"
            )
            assert parent_no_leak.ok is False
            assert parent_no_leak.outcome == "blocked"
    finally:
        db.close()


def test_async_loop_bridging_from_worker_thread_and_runtime_source() -> None:
    loop_owner = _RunningLoopThread()
    main_loop = loop_owner.start()
    seen_threads: list[int] = []

    class _DualModeScope:
        async def list_calendars(
            self, *, include_archived: bool = False, mode: str = "local"
        ) -> dict[str, Any]:
            seen_threads.append(threading.get_ident())
            return {"items": [{"id": 1, "name": f"{mode}-cal"}], "total": 1}

        async def list_annotations(self, item_id: int, *, mode: str = "local") -> Any:
            seen_threads.append(threading.get_ident())
            return CalendarAnnotationListResponse(items=[], total=0)

        async def list_links(self, item_id: int, *, mode: str = "local") -> Any:
            seen_threads.append(threading.get_ident())
            return CalendarLinkListResponse(items=[], total=0)

        async def get_item(self, item_id: int, *, mode: str = "local") -> Any:
            raise AssertionError("server mode must not call get_item")

    active_source = "local"
    provider = CalendarToolProvider(
        scope_service_provider=lambda: _DualModeScope(),
        resolve_state=_all_allow,
        main_loop=main_loop,
        runtime_source_provider=lambda: active_source,
    )

    results: list[ToolResult] = []
    errors: list[BaseException] = []

    def worker() -> None:
        nonlocal active_source
        try:
            with use_run_id("worker-run"):
                results.append(provider.invoke("calendar_list_calendars", {}, "w1"))
                active_source = "server"
                results.append(provider.invoke("calendar_get_item", {"item_id": 7}, "w2"))
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    try:
        thread = threading.Thread(target=worker)
        thread.start()
        thread.join(timeout=5.0)
        assert not thread.is_alive()
        assert errors == []
        assert len(results) == 2

        local_payload = json.loads(results[0].content)
        assert results[0].ok is True
        assert local_payload["source"] == "local"
        assert local_payload["calendars"][0]["name"] == "local-cal"

        server_payload = json.loads(results[1].content)
        assert results[1].ok is True
        assert server_payload["source"] == "server"
        assert server_payload["item"] is None
        assert "note" in server_payload

        assert seen_threads
        assert all(tid == loop_owner.thread_id for tid in seen_threads)
    finally:
        loop_owner.stop()


def test_async_loop_timeout_closed_loop_and_same_loop_guard() -> None:
    loop_owner = _RunningLoopThread()
    main_loop = loop_owner.start()

    class _SlowScope:
        async def list_calendars(
            self, *, include_archived: bool = False, mode: str = "local"
        ) -> dict[str, Any]:
            await asyncio.sleep(2.0)
            return {"items": [], "total": 0}

    provider = CalendarToolProvider(
        scope_service_provider=lambda: _SlowScope(),
        resolve_state=_all_allow,
        main_loop=main_loop,
        invoke_timeout_seconds=0.05,
    )

    try:
        timed_out = provider.invoke("calendar_list_calendars", {}, "t1")
        assert timed_out.ok is False
        assert timed_out.outcome == "timeout"
        assert json.loads(timed_out.error)["code"] == "timeout"

        same_loop_result: list[ToolResult] = []

        async def call_on_loop() -> None:
            same_loop_result.append(provider.invoke("calendar_list_calendars", {}, "t2"))

        fut = asyncio.run_coroutine_threadsafe(call_on_loop(), main_loop)
        fut.result(timeout=5.0)
        assert len(same_loop_result) == 1
        assert same_loop_result[0].ok is False
        assert json.loads(same_loop_result[0].error)["code"] == "backend_unavailable"
    finally:
        loop_owner.stop()

    # Wait briefly for loop close to settle, then verify closed loop fails cleanly.
    deadline = time.monotonic() + 2.0
    while not main_loop.is_closed() and time.monotonic() < deadline:
        time.sleep(0.01)

    closed_res = provider.invoke("calendar_list_calendars", {}, "t3")
    assert closed_res.ok is False
    assert json.loads(closed_res.error)["code"] == "backend_unavailable"


def test_invalid_timeout_raises_value_error() -> None:
    with pytest.raises(ValueError):
        CalendarToolProvider(
            scope_service_provider=lambda: None,
            resolve_state=_all_allow,
            invoke_timeout_seconds=0.0,
        )
    with pytest.raises(ValueError):
        CalendarToolProvider(
            scope_service_provider=lambda: None,
            resolve_state=_all_allow,
            invoke_timeout_seconds=float("nan"),
        )


def test_truthful_approval_options_session_grants_persistence_and_audit() -> None:
    db, scope = _make_local_scope()
    payload = _store_payload(server_default="allow")
    session_grants: set[tuple[str, str]] = set()
    persisted: list[tuple[str, str, str]] = []
    recorded: list[tuple[str, str, str]] = []
    prompted_rows: list[Any] = []
    next_decision = "approve_session"

    def resolve(hub: HubTool) -> EffectiveToolState:
        if (hub.server_key, hub.name) in {
            (sk, nm) for sk, nm, st in persisted if st == "allow"
        }:
            return EffectiveToolState(state="allow", origin="tool_override")
        return resolve_effective_state(payload, hub)

    def is_session_approved(hub: HubTool) -> bool:
        return (hub.server_key, hub.name) in session_grants

    def persist_approval(hub: HubTool, decision: str) -> None:
        if decision == "approve_session":
            session_grants.add((hub.server_key, hub.name))
        elif decision == "always_allow":
            persisted.append((hub.server_key, hub.name, "allow"))

    def record_decision(hub: HubTool, decision: str) -> None:
        recorded.append((hub.server_key, hub.name, decision))

    def request_approvals(rows: list[Any]) -> dict[str, str]:
        prompted_rows.extend(rows)
        return {row.call_id: next_decision for row in rows}

    try:
        # 1. Minimal provider advertises ONLY ("approve_once", "deny").
        minimal = CalendarToolProvider(
            scope_service_provider=lambda: scope,
            resolve_state=lambda hub: resolve_effective_state(payload, hub),
        )
        minimal_gate = minimal.pending_gate_for("calendar_create_item", {"title": "A"}, "m1")
        assert minimal_gate is not None
        assert minimal_gate.options == ("approve_once", "deny")

        # 2. Wired provider advertises all four options; approve_session skips re-prompting.
        provider = CalendarToolProvider(
            scope_service_provider=lambda: scope,
            resolve_state=resolve,
            approval_callback=request_approvals,
            is_session_approved=is_session_approved,
            persist_approval=persist_approval,
            record_decision=record_decision,
        )
        hook = build_local_review_hook(provider, request_approvals)
        with use_run_id("run-grants"):
            first_gate = provider.pending_gate_for("calendar_create_item", {"title": "A"}, "g1")
            assert first_gate is not None
            assert first_gate.options == (
                "approve_once",
                "approve_session",
                "always_allow",
                "deny",
            )
            hook(
                [
                    ToolCall(
                        name="calendar_create_item",
                        args={"title": "First", "start_at": "2026-12-21T10:00:00Z"},
                        call_id="g1",
                    )
                ],
                "run-grants",
            )
            # Standing grants are deferred until invoke() verifies kill-switch & deny gates.
            assert (CALENDAR_TOOL_SERVER_KEY, "calendar_create_item") not in session_grants
            first_res = provider.invoke(
                "calendar_create_item",
                {"title": "First", "start_at": "2026-12-21T10:00:00Z"},
                "g1",
            )
            assert first_res.ok is True
            assert (CALENDAR_TOOL_SERVER_KEY, "calendar_create_item") in session_grants
            assert len(prompted_rows) == 1

            # Subsequent turn skips re-prompting both in pending_gate_for and invoke fallback.
            assert provider.pending_gate_for("calendar_create_item", {"title": "B"}, "g2") is None
            second_verdicts = hook(
                [
                    ToolCall(
                        name="calendar_create_item",
                        args={"title": "Second", "start_at": "2026-12-21T11:00:00Z"},
                        call_id="g2",
                    )
                ],
                "run-grants",
            )
            assert second_verdicts == {}
            assert len(prompted_rows) == 1
            second_res = provider.invoke(
                "calendar_create_item",
                {"title": "Second", "start_at": "2026-12-21T11:00:00Z"},
                "g2",
            )
            assert second_res.ok is True
            assert len(prompted_rows) == 1

            # 3. always_allow persists to the permission store via callback fallback.
            session_grants.clear()
            next_decision = "always_allow"
            fallback_res = provider.invoke(
                "calendar_create_item",
                {"title": "Third", "start_at": "2026-12-21T12:00:00Z"},
                "g3",
            )
            assert fallback_res.ok is True
            assert (CALENDAR_TOOL_SERVER_KEY, "calendar_create_item", "allow") in persisted
            # Approved calls do NOT write blocked/ok=False audit rows via record_tool_decision.
            assert recorded == []

            # 4. Persona-floored tools omit always_allow (cannot override persona floor).
            persona_provider = CalendarToolProvider(
                scope_service_provider=lambda: scope,
                resolve_state=lambda _hub: EffectiveToolState(
                    state="ask", origin="persona_policy"
                ),
                is_session_approved=is_session_approved,
                persist_approval=persist_approval,
                record_decision=record_decision,
            )
            p_gate = persona_provider.pending_gate_for("calendar_get_agenda", {}, "p1")
            assert p_gate is not None
            assert p_gate.options == ("approve_once", "approve_session", "deny")

            # 5. persist_approval exception is logged safely and does not crash invoke().
            def exploding_persist(_hub: HubTool, _decision: str) -> None:
                raise RuntimeError("disk full")

            resilient_provider = CalendarToolProvider(
                scope_service_provider=lambda: scope,
                resolve_state=lambda hub: resolve_effective_state(payload, hub),
                is_session_approved=is_session_approved,
                persist_approval=exploding_persist,
                record_decision=record_decision,
            )
            resilient_provider.apply_batch_decisions(
                "run-err", {"calendar_create_item": "always_allow"}
            )
            with use_run_id("run-err"):
                resilient_res = resilient_provider.invoke(
                    "calendar_create_item",
                    {"title": "Resilient", "start_at": "2026-12-21T13:00:00Z"},
                    "r1",
                )
            assert resilient_res.ok is True

            # 6. record_user_denial and record_hook_refusal invoke record_decision.
            provider.record_user_denial("calendar_create_item")
            provider.record_hook_refusal("calendar_update_item", timed_out=True)
            provider.record_hook_refusal("calendar_annotate_item", timed_out=False)
            assert recorded == [
                (CALENDAR_TOOL_SERVER_KEY, "calendar_create_item", "denied"),
                (CALENDAR_TOOL_SERVER_KEY, "calendar_update_item", "denied-timeout"),
                (CALENDAR_TOOL_SERVER_KEY, "calendar_annotate_item", "denied-unresolved"),
            ]

            # 7. Refusals inside invoke() also record honest audit decisions.
            recorded.clear()
            provider.apply_batch_decisions("run-deny-audit", {"calendar_update_tags": "deny"})
            with use_run_id("run-deny-audit"):
                denied_res = provider.invoke(
                    "calendar_update_tags", {"item_id": 1, "tags": ["a"]}, "d1"
                )
            assert denied_res.ok is False
            assert recorded == [
                (CALENDAR_TOOL_SERVER_KEY, "calendar_update_tags", "denied"),
            ]
    finally:
        db.close()


def test_invoke_unhashable_decisions_fail_closed_without_type_error() -> None:
    from tldw_chatbook.Agents.approval_provenance import ApprovalStamp

    scope_calls = 0

    def fail_scope() -> Any:
        nonlocal scope_calls
        scope_calls += 1
        raise AssertionError("unhashable decision must not invoke scope_service_provider")

    provider = CalendarToolProvider(
        scope_service_provider=fail_scope,
        resolve_state=_allow_reads_ask_writes,
        approval_callback=lambda rows: {rows[0].call_id: ["approve_once"]},  # type: ignore[dict-item]
    )
    with use_run_id("run-unhashable"):
        cb_res = provider.invoke("calendar_create_item", {"title": "Bad CB"}, "u1")
        assert cb_res.ok is False
        assert cb_res.outcome == "blocked"

        provider._stamps[("run-unhashable", "calendar_create_item")] = ApprovalStamp(
            decision=["approve_once"]
        )
        stamp_res = provider.invoke("calendar_create_item", {"title": "Bad Stamp"}, "u2")
        assert stamp_res.ok is False
        assert stamp_res.outcome == "blocked"

    assert scope_calls == 0


def test_loop_precheck_skips_scope_provider_and_running_loop_without_warning() -> None:
    import warnings

    scope_calls = 0

    def fail_scope() -> Any:
        nonlocal scope_calls
        scope_calls += 1
        raise AssertionError("scope_service_provider must not run when loop is unavailable")

    loop_owner = _RunningLoopThread()
    main_loop = loop_owner.start()
    provider_with_loop = CalendarToolProvider(
        scope_service_provider=fail_scope,
        resolve_state=_all_allow,
        main_loop=main_loop,
    )
    try:
        # Same-loop guard runs BEFORE scope_service_provider.
        results: list[ToolResult] = []

        async def call_on_same_loop() -> None:
            results.append(provider_with_loop.invoke("calendar_list_calendars", {}, "sl1"))

        asyncio.run_coroutine_threadsafe(call_on_same_loop(), main_loop).result(timeout=5.0)
        assert results[0].ok is False
        assert json.loads(results[0].error)["code"] == "backend_unavailable"
        assert scope_calls == 0
    finally:
        loop_owner.stop()

    deadline = time.monotonic() + 2.0
    while not main_loop.is_closed() and time.monotonic() < deadline:
        time.sleep(0.01)

    # Closed loop guard runs BEFORE scope_service_provider.
    closed_res = provider_with_loop.invoke("calendar_list_calendars", {}, "cl1")
    assert closed_res.ok is False
    assert json.loads(closed_res.error)["code"] == "backend_unavailable"
    assert scope_calls == 0

    # main_loop=None inside an active running loop skips scope_service_provider and
    # produces zero RuntimeWarning about unawaited coroutines.
    provider_no_loop = CalendarToolProvider(
        scope_service_provider=fail_scope,
        resolve_state=_all_allow,
        main_loop=None,
    )

    async def call_without_main_loop() -> ToolResult:
        return provider_no_loop.invoke("calendar_list_calendars", {}, "nl1")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        no_loop_res = asyncio.run(call_without_main_loop())

    assert no_loop_res.ok is False
    assert json.loads(no_loop_res.error)["code"] == "backend_unavailable"
    assert scope_calls == 0
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]


def test_stale_always_allow_card_cannot_overwrite_deny_or_bypass_kill_switch() -> None:
    """Critical regression: stale always_allow / approve_session cards cannot overwrite deny or kill-switch."""
    db, scope = _make_local_scope()
    persisted: list[tuple[str, str]] = []
    tool_state = "ask"
    killed = False

    def resolve_state(_hub: HubTool) -> EffectiveToolState:
        return EffectiveToolState(
            state=tool_state,
            origin="tool_override" if tool_state == "deny" else "risk_default",
        )

    def persist_approval(hub: HubTool, decision: str) -> None:
        nonlocal tool_state
        persisted.append((hub.name, decision))
        if decision == "always_allow":
            tool_state = "allow"

    try:
        provider = CalendarToolProvider(
            scope_service_provider=lambda: scope,
            resolve_state=resolve_state,
            is_session_approved=lambda _hub: False,
            persist_approval=persist_approval,
            kill_switch=lambda: killed,
        )

        # Case 1: User changes tool to explicit deny while approval card is open.
        tool_state = "deny"
        provider.apply_batch_decisions(
            "run-stale-deny", {"calendar_create_item": "always_allow"}
        )
        assert persisted == []
        with use_run_id("run-stale-deny"):
            res_denied = provider.invoke(
                "calendar_create_item",
                {"title": "Blocked", "start_at": "2026-12-21T10:00:00Z"},
                "sd1",
            )
        assert res_denied.ok is False
        assert persisted == []
        assert tool_state == "deny"

        # Case 2: Kill switch flipped ON while approval card is open.
        tool_state = "ask"
        killed = True
        provider.apply_batch_decisions(
            "run-stale-kill", {"calendar_create_item": "always_allow"}
        )
        assert persisted == []
        with use_run_id("run-stale-kill"):
            res_killed = provider.invoke(
                "calendar_create_item",
                {"title": "Killed", "start_at": "2026-12-21T10:00:00Z"},
                "sk1",
            )
        assert res_killed.ok is False
        assert persisted == []
        assert tool_state == "ask"
    finally:
        db.close()


def test_prefixed_batch_stamp_and_unanswered_deny_audit() -> None:
    """Prefixed calendar:<name> stamps match invoke() and unanswered deny audits as unresolved."""
    from tldw_chatbook.Agents.approval_provenance import ApprovalDecisions

    db, scope = _make_local_scope()
    recorded: list[tuple[str, str]] = []
    try:
        provider = CalendarToolProvider(
            scope_service_provider=lambda: scope,
            resolve_state=_allow_reads_ask_writes,
            record_decision=lambda hub, decision: recorded.append((hub.name, decision)),
        )

        # Prefixed stamp key matches bare invoke() name.
        provider.apply_batch_decisions(
            "run-prefixed", {"calendar:calendar_create_item": "approve_once"}
        )
        with use_run_id("run-prefixed"):
            res_ok = provider.invoke(
                "calendar_create_item",
                {"title": "Prefixed OK", "start_at": "2026-12-21T10:00:00Z"},
                "pf1",
            )
        assert res_ok.ok is True
        assert recorded == []

        # Unanswered deny (Stop mid-card) records denied-unresolved, not user denied.
        unanswered_stamps = ApprovalDecisions({"calendar_update_tags": "deny"})
        unanswered_stamps.unresolved_keys = frozenset({"calendar_update_tags"})
        provider.apply_batch_decisions("run-unanswered", unanswered_stamps)
        with use_run_id("run-unanswered"):
            res_blocked = provider.invoke(
                "calendar_update_tags", {"item_id": 1, "tags": ["x"]}, "ua1"
            )
        assert res_blocked.ok is False
        assert res_blocked.approval_decision is None
        assert recorded == [("calendar_update_tags", "denied-unresolved")]
    finally:
        db.close()
