"""Actual agent attempts retain genuine canonical dispatch admission."""

from __future__ import annotations

import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace

import pytest

from Tests.Agents.conftest import join_fleet_children, pin_agent_settings
from Tests.Agents.test_agent_service import fence
from Tests.fixtures.agent_dispatch_resources import owned_agent_databases  # noqa: F401
from Tests.Personal_Context.conftest import record_factory as _record_factory
from Tests.Personal_Context.test_purge_bootstrap import commit_barrier
from Tests.Personal_Context.test_purge_canonical_admission import (
    canonical as _canonical,
)
from Tests.Personal_Context.test_purge_canonical_admission import (
    installation as _installation,
)
from tldw_chatbook.Agents import model_retry, run_log
from tldw_chatbook.Agents.agent_models import (
    RUN_DONE,
    RUN_ERROR,
    SEND_TO_AGENT_TOOL_NAME,
    SPAWN_TOOL_NAME,
    AgentConfig,
    RunBudget,
)
from tldw_chatbook.Agents.agent_service import AgentService
from tldw_chatbook.Agents.fleet_coordinator import FleetCoordinator
from tldw_chatbook.Agents.tool_catalog import BuiltinToolProvider, ToolCatalogRegistry
from tldw_chatbook.Chat.Chat_Deps import ChatRateLimitError
from tldw_chatbook.DB.AgentRuns_DB import AgentRunsDB
from tldw_chatbook.DB.base_db import operation_owned_connection
from tldw_chatbook.Personal_Context.context_service import (
    ProfileContextRequest,
    ProfileContextService,
)
from tldw_chatbook.Personal_Context.key_protector import ProfileLockedError
from tldw_chatbook.Personal_Context.lifecycle import PersonalContextLifecycle

canonical = _canonical
installation = _installation
record_factory = _record_factory
pytestmark = pytest.mark.bootstrap_profile


@pytest.fixture(autouse=True)
def private_settings(monkeypatch):
    pin_agent_settings(monkeypatch, max_live_subagents=3, run_log_enabled=False)
    monkeypatch.setattr(run_log, "resolve_log_root", lambda: None)


@pytest.fixture
def snapshot(canonical):
    _repository, service, _registry, _protector, _record = canonical
    service.set_runtime_enabled(True)
    value = ProfileContextService(service).build_snapshot(
        ProfileContextRequest(
            current_user_text="question", available_input_tokens=20000
        )
    )
    assert value.serialized_block
    assert value.dispatch_reference is not None
    return value


def reply(text="done"):
    return {"choices": [{"message": {"content": text}}]}


def config(snapshot, **overrides):
    values = {
        "model": "m",
        "system_prompt": "BASE",
        "native_tools": False,
        "personal_context_block": snapshot.serialized_block,
        "personal_context_dispatch_reference": snapshot.dispatch_reference,
        "budget": RunBudget(max_steps=30, max_model_turns=8, max_subagents=1),
    }
    values.update(overrides)
    return AgentConfig(**values)


def agent(tmp_path, call, repository=None, **overrides):
    registry = ToolCatalogRegistry()
    registry.register_provider(BuiltinToolProvider())
    return AgentService(
        AgentRunsDB(tmp_path / "agent-runs.db"),
        registry,
        chat_call=call,
        canonical_repository=repository,
        **overrides,
    )


def run(service, cfg, message="question"):
    with operation_owned_connection(service.db):
        return service.run_turn(
            conversation_id="purge-dispatch",
            messages=[{"role": "user", "content": message}],
            config=cfg,
            api_endpoint="llama_cpp",
        )[1]


def test_unbound_nonempty_context_never_reaches_actual_provider(tmp_path, snapshot):
    calls, registry = [], ToolCatalogRegistry()
    registry.register_provider(BuiltinToolProvider())
    service = AgentService(
        AgentRunsDB(tmp_path / "unbound.db"),
        registry,
        chat_call=lambda **kwargs: calls.append(kwargs) or reply(),
    )
    cfg = AgentConfig(
        model="m",
        system_prompt="BASE",
        native_tools=False,
        personal_context_block=snapshot.serialized_block,
    )
    outcome = run(service, cfg)
    assert calls == [], outcome
    assert outcome.status == RUN_ERROR


def test_context_free_actual_provider_path_remains_usable(tmp_path):
    calls, registry = [], ToolCatalogRegistry()
    registry.register_provider(BuiltinToolProvider())
    service = AgentService(
        AgentRunsDB(tmp_path / "empty.db"),
        registry,
        chat_call=lambda **kwargs: calls.append(kwargs) or reply(),
    )
    assert (
        run(
            service, AgentConfig(model="m", system_prompt="BASE", native_tools=False)
        ).status
        == RUN_DONE
    )
    assert len(calls) == 1


@pytest.mark.parametrize("terminal", [False, True])
def test_committed_purge_prevents_actual_root_attempt(
    tmp_path, canonical, snapshot, terminal
):
    repository, _service, registry, _protector, _record = canonical
    calls, cfg = [], config(snapshot)
    target = agent(
        tmp_path, lambda **kwargs: calls.append(kwargs) or reply(), repository
    )
    commit_barrier(repository.db_path, registry, terminal=terminal)
    assert run(target, cfg).status == RUN_ERROR
    assert calls == []


def test_removed_profile_refuses_captured_actual_root_attempt(
    tmp_path, canonical, snapshot
):
    repository, service, _registry, _protector, _record = canonical
    calls, cfg = [], config(snapshot)
    target = agent(
        tmp_path, lambda **kwargs: calls.append(kwargs) or reply(), repository
    )
    service.remove_local_profile(confirm_only_copy=True)
    assert run(target, cfg).status == RUN_ERROR
    assert calls == []


def test_canonical_and_control_sql_are_closed_at_actual_call_and_response_close(
    tmp_path, canonical, snapshot, monkeypatch
):
    from tldw_chatbook.Sync_Interop import sync_state_repository

    repository, _service, registry, _protector, _record = canonical
    connections, control_connections, checked = [], [], []
    saved = repository._connect
    saved_control = sync_state_repository.connect_private_sqlite

    def observed(*args, **kwargs):
        connection = saved(*args, **kwargs)
        connections.append(connection)
        return connection

    def observed_control(*args, **kwargs):
        connection = saved_control(*args, **kwargs)
        control_connections.append(connection)
        return connection

    def verify():
        assert connections and control_connections
        for connection in connections + control_connections:
            with pytest.raises(sqlite3.ProgrammingError, match="closed"):
                connection.execute("SELECT 1")
        with (
            pytest.raises(ProfileLockedError),
            registry.lifecycle.mutation(snapshot.dispatch_reference.owner),
        ):
            pytest.fail("actual callback lost its read lease")
        checked.append(True)

    class Response(dict):
        def close(self):
            verify()

    def call(**_kwargs):
        verify()
        return Response(reply())

    monkeypatch.setattr(repository, "_connect", observed)
    monkeypatch.setattr(
        sync_state_repository, "connect_private_sqlite", observed_control
    )
    assert run(agent(tmp_path, call, repository), config(snapshot)).status == RUN_DONE
    assert checked == [True, True]


@pytest.mark.parametrize(
    "wrong", ["missing", "untyped", "profile", "generation", "path"]
)
def test_wrong_reference_refuses_actual_attempt(tmp_path, canonical, snapshot, wrong):
    repository, _service, _registry, _protector, _record = canonical
    value = snapshot.dispatch_reference
    if wrong == "missing":
        value = None
    elif wrong == "untyped":
        value = object()
    elif wrong == "profile":
        value = replace(value, owner=replace(value.owner, profile_id="foreign"))
    elif wrong == "generation":
        value = replace(value, generation=value.generation + 1)
    else:
        value = replace(
            value,
            owner=replace(
                value.owner,
                canonical_db_path=str(repository.db_path.with_name("foreign.db")),
            ),
        )
    calls = []
    target = agent(
        tmp_path, lambda **kwargs: calls.append(kwargs) or reply(), repository
    )
    assert (
        run(target, config(snapshot, personal_context_dispatch_reference=value)).status
        == RUN_ERROR
    )
    assert calls == []


def test_retained_reference_refuses_when_owner_is_unavailable(tmp_path, snapshot):
    calls = []
    target = agent(tmp_path, lambda **kwargs: calls.append(kwargs) or reply())
    assert run(target, config(snapshot, personal_context_block="")).status == RUN_ERROR
    assert calls == []


def test_root_held_before_admission_refuses_after_purge(
    tmp_path, canonical, snapshot, monkeypatch
):
    repository, _service, registry, _protector, _record = canonical
    calls, held, release = [], threading.Event(), threading.Event()
    saved = repository.dispatch_sync

    @contextmanager
    def delayed(value):
        held.set()
        assert release.wait(4)
        with saved(value):
            yield

    monkeypatch.setattr(repository, "dispatch_sync", delayed)
    target = agent(
        tmp_path, lambda **kwargs: calls.append(kwargs) or reply(), repository
    )
    cfg = config(snapshot)
    with ThreadPoolExecutor(max_workers=1) as pool:
        work = pool.submit(run, target, cfg)
        try:
            assert held.wait(3)
            commit_barrier(repository.db_path, registry)
        finally:
            release.set()
        assert work.result(timeout=5).status == RUN_ERROR
    assert calls == []


@pytest.mark.parametrize("hold", ["call", "close"])
def test_actual_attempt_and_response_close_drain_before_purge(
    tmp_path, canonical, snapshot, hold
):
    repository, _service, registry, _protector, _record = canonical
    held, release, closed = threading.Event(), threading.Event(), threading.Event()

    class Response(dict):
        def close(self):
            if hold == "close":
                held.set()
                assert release.wait(4)
            closed.set()

    def call(**_kwargs):
        if hold == "call":
            held.set()
            assert release.wait(4)
        return Response(reply())

    target = agent(tmp_path, call, repository)
    cfg = config(snapshot)
    with ThreadPoolExecutor(max_workers=1) as pool:
        work = pool.submit(run, target, cfg)
        try:
            assert held.wait(3)
            with (
                pytest.raises(ProfileLockedError),
                PersonalContextLifecycle(
                    state_repository=registry.state_repository, timeout=0
                ).mutation(snapshot.dispatch_reference.owner),
            ):
                pytest.fail("purge entered an admitted agent call/close")
        finally:
            release.set()
        assert work.result(timeout=5).status == RUN_DONE
    assert closed.is_set()
    commit_barrier(repository.db_path, registry)


def test_real_loop_retry_reacquires_after_failure(
    tmp_path, canonical, snapshot, monkeypatch
):
    repository, _service, registry, _protector, _record = canonical
    calls, backoffs = [], []

    def call(**_kwargs):
        calls.append(True)
        raise ChatRateLimitError("disposable-transient-failure")

    def backoff(*_args, **_kwargs):
        backoffs.append(True)
        commit_barrier(repository.db_path, registry)
        return 0

    monkeypatch.setattr(model_retry, "retry_delay_seconds", backoff)
    target = agent(tmp_path, call, repository)
    assert run(target, config(snapshot)).status == RUN_ERROR
    assert backoffs == [True]
    assert calls == [True]


def test_child_spawn_releases_parent_lease_and_copies_reference(
    tmp_path, canonical, snapshot, inline_spawns, monkeypatch
):
    repository, _service, _registry, _protector, _record = canonical
    calls, configs = [], []
    saved = AgentService._run_one

    def observed(self, *args, **kwargs):
        configs.append(kwargs.get("config") or args[2])
        return saved(self, *args, **kwargs)

    def call(**kwargs):
        calls.append(kwargs)
        return reply(
            fence(SPAWN_TOOL_NAME, {"task": "child"}) if len(calls) == 1 else "done"
        )

    monkeypatch.setattr(AgentService, "_run_one", observed)
    target = agent(tmp_path, call, repository)
    assert (
        run(target, config(snapshot, allowed_tools=(SPAWN_TOOL_NAME,))).status
        == RUN_DONE
    )
    assert len(calls) == 3
    assert len(configs) == 2
    assert configs[1].personal_context_dispatch_reference == snapshot.dispatch_reference


@pytest.mark.parametrize("restriction", ["purge", "disable", "private"])
def test_retained_child_keeps_original_reference_when_parent_has_no_context(
    tmp_path, canonical, snapshot, restriction
):
    repository, service, registry, _protector, record = canonical
    parent_calls, child_calls, holder = [], [], {}
    fleet = FleetCoordinator(max_live=3, clock=time.monotonic)

    def call(**kwargs):
        first = kwargs["messages_payload"][1]["content"]
        if first == "private-child-task":
            child_calls.append(kwargs)
            return reply("disposable child summary")
        parent_calls.append(kwargs)
        if first == "spawn" and len(parent_calls) == 1:
            return reply(fence(SPAWN_TOOL_NAME, {"task": "private-child-task"}))
        if first == "resume" and len(parent_calls) == 3:
            return reply(
                fence(
                    SEND_TO_AGENT_TOOL_NAME, {"id": holder["id"], "message": "continue"}
                )
            )
        return reply()

    target = agent(tmp_path, call, repository, fleet_coordinator=fleet)
    cfg = config(snapshot, allowed_tools=(SPAWN_TOOL_NAME, SEND_TO_AGENT_TOOL_NAME))
    assert run(target, cfg, "spawn").status == RUN_DONE
    join_fleet_children(target)
    finished = next(row for row in fleet.snapshot() if row.task == "private-child-task")
    retained = fleet.get_retained(finished.handle_id)
    assert retained is not None
    assert retained.personal_context_dispatch_reference == snapshot.dispatch_reference
    assert len(child_calls) == 1
    holder["id"] = finished.handle_id
    if restriction == "purge":
        commit_barrier(repository.db_path, registry)
    elif restriction == "disable":
        service.set_runtime_enabled(False)
    else:
        from Tests.Agents.test_personal_context_dispatch_records import make_private

        make_private(service, record)
    fresh = AgentConfig(
        model="m",
        system_prompt="BASE",
        native_tools=False,
        allowed_tools=(SEND_TO_AGENT_TOOL_NAME,),
        budget=RunBudget(max_steps=30, max_subagents=1),
    )
    run(target, fresh, "resume")
    join_fleet_children(target)
    assert len(child_calls) == 1


@pytest.mark.parametrize("replacement", [False, True])
def test_standalone_retention_cannot_erase_or_rebind_original_context_identity(
    snapshot, replacement
):
    original = snapshot.dispatch_reference
    fleet = FleetCoordinator(max_live=1, clock=time.monotonic)
    handle = fleet.reserve(task="private-child", agent=None)
    messages = [{"role": "system", "content": snapshot.serialized_block}]
    fleet.finish(
        handle.handle_id,
        RUN_DONE,
        transcript=messages,
        personal_context_dispatch_reference=original,
    )
    supplied = (
        replace(original, generation=original.generation + 1) if replacement else None
    )
    assert fleet.retain_transcript(
        handle.handle_id, messages, personal_context_dispatch_reference=supplied
    )
    assert (
        fleet.get_retained(handle.handle_id).personal_context_dispatch_reference
        == original
    )
