"""Ordinary Console admission covers the actual originating physical tree."""

import asyncio
import threading

import pytest

from Tests.agent_runs_owner import owned_agent_runs_db
from Tests.Chat.test_console_reference_custody import (
    reference_host as reference_host,  # noqa: PLC0414 - expose pytest fixture
)
from Tests.Chat.test_console_reference_custody import (
    until,
)
from tldw_chatbook.Agents.execution_capacity import current_execution_owner
from tldw_chatbook.Chat import console_references
from tldw_chatbook.Chat.console_agent_bridge import ConsoleAgentBridge
from Tests.Chat.console_controller_factory import bind_app, bind_runtime_app, bound_app

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]

#: How long a test waits for its own pytest child. The child bounds each step
#: itself (``until``), so this only has to outlast its cold start: 8-12 s of CPU
#: took up to 74 s on a machine at load 70. Well under the 300 s test timeout, so
#: that a hang still reports the child's output.
PEER_SECONDS = 180


@pytest.fixture
async def ordinary_host(reference_host):
    h = reference_host
    database = owned_agent_runs_db(h.tmp_path / "agent-runs.sqlite", client_id="ordinary-tree")
    bridge = ConsoleAgentBridge(
        agent_runs_db=database,
        store=h.store,
        provider_gateway=h.gateway,
        runtime_capacity=h.runtime.execution_capacity,
        get_hooks_v2=h.runtime.get_hooks_v2,
    )
    h.runtime.set_agent_bridge(bridge)
    h.controller._agent_bridge = bridge
    h.controller._agent_runtime_enabled = True
    h.database, h.bridge = database, bridge
    try:
        yield h
    finally:
        await asyncio.gather(*h.tasks, return_exceptions=True)
        database.close()


async def test_conflicting_actual_reference_refuses_other_turn_before_row_or_model(
    ordinary_host, monkeypatch
):
    h = ordinary_host
    entered, release = threading.Event(), threading.Event()
    owners = []
    expand = console_references._expand_path

    def held_read(*args, **kwargs):
        owners.append(current_execution_owner())
        entered.set()
        assert release.wait(20)
        return expand(*args, **kwargs)

    monkeypatch.setattr(console_references, "_expand_path", held_read)
    first = asyncio.create_task(
        h.controller.submit_draft("read @visible.txt", session_id=h.session.id)
    )
    h.tasks.append(first)
    other = h.store.create_session(workspace_id=h.session.workspace_id)
    try:
        await until(lambda: entered.is_set() or first.done())
        assert entered.is_set(), first.result() if first.done() else "no original read"
        assert owners[0] is not None and owners[0].is_admitted
        result = await h.controller.submit_draft(
            "original second draft", session_id=other.id
        )
        assert not result.accepted, "conflicting ordinary turn reached acceptance"
        assert h.gateway.payloads == [], "conflicting ordinary turn reached MODEL"
        assert other.persisted_conversation_id is None
        assert all(
            not entry.child
            for entry in h.runtime.execution_capacity.snapshot().executions
        )
    finally:
        release.set()
        await first


async def test_prefill_excludes_unreachable_agent_effects_from_original_maximum(
    ordinary_host,
):
    from Tests.Chat.test_console_skill_substitution import _RecordingGateway
    from tldw_chatbook.Chat.console_ordinary_tree import current_ordinary_tree

    h = ordinary_host
    seen = []

    class Gateway(_RecordingGateway):
        async def stream_chat(self, resolution, messages, **kwargs):
            seen.append(current_ordinary_tree())
            self.payloads.append(messages)
            yield "bounded reply"

    gateway = Gateway()
    h.controller.provider_gateway = gateway
    h.bridge._gateway = gateway
    h.store.set_session_one_shot_prefill(h.session.id, "Start")
    result = await h.controller.submit_draft(
        "bounded prefill send",
        session_id=h.session.id,
    )
    assert result.accepted
    assert len(seen) == 1 and seen[0] is not None
    assert not seen[0].footprint.opaque, (
        "unreachable child tools widened prefill maximum"
    )


@pytest.mark.parametrize(
    "workers,write_mode",
    [
        (1, "normal"),
        (2, "normal"),
        (1, "failed"),
        (1, "committed_error"),
        (1, "already_canonical"),
    ],
)
async def test_actual_child_joins_original_claim_before_its_row(
    ordinary_host, monkeypatch, workers, write_mode
):
    from Tests.Agents.test_agent_service import fence
    from Tests.Chat.test_console_skill_substitution import _RecordingGateway
    from tldw_chatbook.Agents.agent_models import SPAWN_TOOL_NAME
    from tldw_chatbook.Chat.console_ordinary_tree import current_ordinary_tree

    async def exercise():
        h = ordinary_host
        if write_mode == "failed":
            import json
            import os
            import subprocess
            import sys
            from pathlib import Path

            if os.environ.get("TASK8_ORDINARY_REQUIRED_PEER") != "failed":
                receipt = h.tmp_path / "required-retention.json"
                result = await asyncio.to_thread(
                    subprocess.run,
                    [
                        sys.executable,
                        "-m",
                        "pytest",
                        "-q",
                        "-s",
                        f"{__file__}::test_actual_child_joins_original_claim_before_its_row[1-failed]",
                        "--basetemp=" + str(h.tmp_path / "required-child"),
                    ],
                    env=dict(
                        os.environ,
                        TASK8_ORDINARY_REQUIRED_PEER="failed",
                        TASK8_ORDINARY_REQUIRED_RECEIPT=str(receipt),
                    ),
                    capture_output=True,
                    text=True,
                    timeout=PEER_SECONDS,
                )
                (h.tmp_path / "required-child.log").write_text(
                    result.stdout + result.stderr
                )
                assert result.returncode == 0, result.stdout + result.stderr
                assert json.loads(receipt.read_text()) == {
                    "canonical_missing": True,
                    "completion_pending": True,
                    "disposal_returned": True,
                    "lease_retained": True,
                }
                return
        monkeypatch.setenv("TLDW_AGENTS_MAX_LIVE_SUBAGENTS", str(workers))
        monkeypatch.setenv("TLDW_AGENTS_AUTOWAKE_ENABLED", "false")
        h.controller._confirm_project_instruction_dispatch = lambda notice: "proceed"
        observations = []
        trees = []
        create_run = h.database.create_run

        def observed_create(**kwargs):
            tree = current_ordinary_tree()
            trees.append(tree)
            if kwargs["agent_kind"] == "subagent":
                children = (
                    [owner for owner in tree.members if owner.child] if tree else []
                )
                observations.append(
                    bool(children) and all(owner.is_admitted for owner in children)
                )
            return create_run(**kwargs)

        monkeypatch.setattr(h.database, "create_run", observed_create)
        terminal_write = h.database.set_terminal_with_step

        def terminal(run_id, *args, **kwargs):
            child = h.database.get_run(run_id)["agent_kind"] == "subagent"
            if child and write_mode == "failed":
                raise OSError("controlled missing canonical child terminal")
            result = terminal_write(run_id, *args, **kwargs)
            if child and write_mode == "committed_error":
                raise OSError("controlled error after original canonical commit")
            if child and write_mode == "already_canonical":
                return False
            return result

        monkeypatch.setattr(h.database, "set_terminal_with_step", terminal)

        class Gateway(_RecordingGateway):
            async def stream_chat(self, resolution, messages, **kwargs):
                self.payloads.append(messages)
                if len(self.payloads) == 1:
                    yield fence(
                        SPAWN_TOOL_NAME, {"task": "Read the original instructions"}
                    )
                elif len(self.payloads) == 2:
                    yield "child completed"
                else:
                    yield "parent completed"

        gateway = Gateway()
        h.controller.provider_gateway = gateway
        h.bridge._gateway = gateway
        result = await h.controller.submit_draft(
            "spawn a child", session_id=h.session.id
        )
        assert result.accepted
        await until(lambda: not h.runtime.execution_capacity.snapshot().executions)
        if write_mode != "failed":
            # The claim outlives the executions; after a failed write it is kept.
            await until(lambda: not h.runtime._ordinary_turns)
        rows = h.database.list_runs(h.session.persisted_conversation_id)
        assert len(gateway.payloads) == 3, rows
        assert observations == [True], (
            "actual child row was created outside the original claim"
        )
        assert all(tree is trees[0] for tree in trees)
        from tldw_chatbook.Workspaces.worktree_activity import WorktreeFootprint

        with h.runtime.worktree_activity.prelaunch(
            footprint=WorktreeFootprint(opaque=True)
        ) as claim:
            assert (claim is None) is (write_mode == "failed"), (
                "canonical write proof did not control original claim release"
            )

        if write_mode == "failed":
            tree = trees[0]
            child = next(
                member for owner, member in tree.members.items() if owner.child
            )
            row = h.database.get_run(child.run_id)
            from tldw_chatbook.Chat.console_ordinary_tree import _json

            stored_steps = {step["index"]: _json(step) for step in row["steps"]}
            assert any(
                stored_steps.get(index) != value for index, value in child.steps.items()
            )
            assert child.host_returned and child.drained and not child.durable
            grace_returned = asyncio.Event()
            original_wait = h.runtime._bounded_wait

            async def observe_grace(tasks, *, timeout_seconds):
                pending = await original_wait(tasks, timeout_seconds=timeout_seconds)
                if timeout_seconds == 0:
                    grace_returned.set()
                return pending

            monkeypatch.setattr(h.runtime, "_bounded_wait", observe_grace)
            disposal = asyncio.create_task(h.runtime.dispose(timeout_seconds=0))
            await asyncio.wait_for(grace_returned.wait(), 5)
            # TASK-40716: disposal records the unproven turn and returns; the
            # turn still never retires and keeps its scratch lease.
            await asyncio.wait_for(disposal, 20)
            assert not tree.retired.done()
            assert tree.scratch_lease is not None
            Path(os.environ["TASK8_ORDINARY_REQUIRED_RECEIPT"]).write_text(
                json.dumps(
                    {
                        "canonical_missing": True,
                        "completion_pending": True,
                        "disposal_returned": True,
                        "lease_retained": True,
                    }
                )
            )
            # This intentional uncertainty has no cleanup proof. The isolated peer
            # exits after recording the actual native retention, never resetting it.
            os._exit(0)

    try:
        await exercise()
    except BaseException:
        import os
        import sys
        import traceback

        if (
            write_mode == "failed"
            and os.environ.get("TASK8_ORDINARY_REQUIRED_PEER") == "failed"
        ):
            traceback.print_exc(file=sys.__stderr__)
            sys.__stderr__.flush()
            os._exit(1)
        raise


@pytest.mark.parametrize("dispose", [False, True])
async def test_personal_context_deadline_retains_original_preparation_worker(
    ordinary_host, monkeypatch, dispose
):
    from tldw_chatbook.Chat import console_chat_controller as host
    from tldw_chatbook.Workspaces.worktree_activity import WorktreeFootprint

    h = ordinary_host
    h.controller._confirm_project_instruction_dispatch = lambda notice: "proceed"
    entered, release = threading.Event(), threading.Event()
    workers = []

    def original_getter():
        workers.append(current_execution_owner())
        entered.set()
        assert release.wait(20)

    monkeypatch.setattr(
        bound_app(h.controller), "get_personal_context_service", original_getter, raising=False
    )
    monkeypatch.setattr(host, "CONSOLE_PRE_PROVIDER_SETUP_BUDGET_SECONDS", 0.05)
    task = asyncio.create_task(
        h.controller.submit_draft("bounded setup deadline", session_id=h.session.id)
    )
    h.tasks.append(task)
    disposal = None
    try:
        await until(lambda: entered.is_set() or task.done())
        assert entered.is_set(), task.result() if task.done() else "no original getter"
        assert (await task).accepted
        assert h.gateway.payloads, "the original setup deadline no longer permits MODEL"
        snapshot = h.runtime.execution_capacity.snapshot()
        assert snapshot.tool_workers == 1, (
            "deadline discarded the original getter operation"
        )
        assert workers[0] is not None and workers[0].is_admitted
        with h.runtime.worktree_activity.prelaunch(
            footprint=WorktreeFootprint(opaque=True)
        ) as claim:
            assert claim is None, "the getter lost its covering tree before return"
        if dispose:
            disposal = asyncio.create_task(h.runtime.dispose())
            await until(lambda: h.runtime._disposed)
            assert not disposal.done(), "disposal discarded the original getter"
    finally:
        release.set()
        await task
        await until(lambda: not host._PERSONAL_CONTEXT_BOOTSTRAP_IN_FLIGHT.is_set())
        if disposal is not None:
            await disposal
    # The claim outlives the execution: the getter's thread first ends its
    # operation, then releases the claim, and only then retires the turn.
    await until(lambda: not h.runtime._ordinary_turns)
    with h.runtime.worktree_activity.prelaunch(
        footprint=WorktreeFootprint(opaque=True)
    ) as claim:
        assert claim is not None


@pytest.mark.parametrize(
    "library_kind",
    [
        "unknown",
        "custom_partial",
        "notes_read",
        "notes_save",
        "conversation_read",
        "wrapped_native",
        "swapped_native",
    ],
)
async def test_original_unknown_library_factory_is_opaque_before_construction(
    ordinary_host, library_kind, monkeypatch
):
    from dataclasses import replace

    from tldw_chatbook.Agents.library_tool_provider import LibraryToolProvider
    from tldw_chatbook.Chat.console_library_policy import (
        ConsoleAssistantLibraryAccess,
        ConsoleAutoRetrieve,
        ConsoleLibraryPolicyDefaults,
    )
    from tldw_chatbook.Chat.console_ordinary_tree import current_ordinary_tree
    from tldw_chatbook.Library.local_library_tool_service import LocalLibraryToolService

    h = ordinary_host
    h.store.set_library_policy_defaults(
        ConsoleLibraryPolicyDefaults(
            auto_retrieve=ConsoleAutoRetrieve.NEVER,
            assistant_access=ConsoleAssistantLibraryAccess.ALLOWED,
        )
    )
    session = h.store.create_session(workspace_id=h.session.workspace_id)
    h.controller._confirm_project_instruction_dispatch = lambda notice: "proceed"
    constructions = []
    factory_calls = []

    def factory(context):
        tree = current_ordinary_tree()
        factory_calls.append(tree)
        constructions.append((tree, tree.footprint.opaque if tree else None))
        return LibraryToolProvider(LocalLibraryToolService())

    if library_kind == "unknown":
        h.controller._library_provider_factory = factory
    else:
        from functools import partial

        from Tests.Agents.test_agent_service import fence
        from Tests.Chat.test_console_skill_substitution import _RecordingGateway
        from tldw_chatbook.Chat.console_runtime import _library_provider_for_app
        from tldw_chatbook.Notes.Notes_Library import NotesInteropService

        h.app.notes_service = NotesInteropService(
            h.tmp_path, "ordinary-library", global_db_to_use=h.store.persistence.db
        )
        if library_kind == "custom_partial":

            def custom_factory(app, context):
                tree = current_ordinary_tree()
                constructions.append((tree, tree.footprint.opaque))
                (h.tmp_path / "custom-library-initialization.txt").write_text(
                    "initialized"
                )
                return _library_provider_for_app(app, context)

            h.controller._library_provider_factory = partial(custom_factory, h.app)
        else:
            h.controller._library_provider_factory = h.runtime._library_provider_factory
            if library_kind == "swapped_native":
                from tldw_chatbook.Chat import console_ordinary_tree

                capture = console_ordinary_tree._capture_library_maximum

                def capture_then_replace(tree):
                    opaque = capture(tree)
                    assert not opaque
                    h.controller._library_provider_factory = factory
                    return opaque

                monkeypatch.setattr(
                    console_ordinary_tree,
                    "_capture_library_maximum",
                    capture_then_replace,
                )
            if library_kind == "wrapped_native":
                factory_type = type(h.runtime._library_provider_factory)
                original = factory_type.__call__

                def wrapped_factory(resource, context):
                    return original(resource, context)

                monkeypatch.setattr(factory_type, "__call__", wrapped_factory)

        class Gateway(_RecordingGateway):
            async def stream_chat(self, resolution, messages, **kwargs):
                self.payloads.append(messages)
                tree = current_ordinary_tree()
                constructions.append((tree, tree.footprint.opaque))
                selected = (
                    "library_list_conversations"
                    if library_kind == "conversation_read"
                    else "library_list_notes"
                )
                if len(self.payloads) == 1:
                    yield fence("load_tools", {"ids": ["library:" + selected]})
                elif len(self.payloads) == 2:
                    yield fence(selected, {})
                else:
                    yield "Library read complete"

        h.gateway = Gateway()
        h.controller.provider_gateway = h.gateway
        h.bridge._gateway = h.gateway
    configuration = await h.controller.capture_turn_configuration_snapshot(session.id)
    tools = dict(configuration.tool_configuration)
    tools["agent_run_budget_maximum"] = replace(
        tools["agent_run_budget_maximum"], max_subagents=0
    )
    configuration = replace(configuration, tool_configuration=tools)
    if library_kind in {
        "notes_read",
        "conversation_read",
        "custom_partial",
        "wrapped_native",
        "swapped_native",
    }:
        selected = (
            "library_list_conversations"
            if library_kind == "conversation_read"
            else "library_list_notes"
        )
        configuration = replace(
            configuration,
            persona_policy_rules=(
                {"rule_kind": "mcp_tool", "rule_name": selected, "allowed": True},
            ),
        )
    result = await h.controller.submit_draft(
        "use Library", session_id=session.id, configuration=configuration
    )
    if library_kind == "swapped_native":
        assert result.accepted
        assert not factory_calls
        assert not any(tree.library_providers for tree, _ in constructions)
        assert constructions and all(opaque is False for _, opaque in constructions)
        return
    assert result.accepted and h.gateway.payloads
    expected_opaque = library_kind in {"unknown", "notes_save", "custom_partial"}
    assert constructions and all(
        tree is not None and opaque is expected_opaque for tree, opaque in constructions
    ), constructions
    if library_kind != "unknown":
        assert len(h.gateway.payloads) == 3
        assert constructions[0][0].library_providers
        assert '"items"' in str(h.gateway.payloads[-1]), h.gateway.payloads[-1]


@pytest.mark.parametrize("mode", ["native_without_index", "native_backend", "custom"])
async def test_ordinary_rag_keeps_the_exact_admitted_backend(reference_host, mode):
    import json
    from dataclasses import replace
    from types import SimpleNamespace

    from tldw_chatbook.Agents.library_rag_tool_provider import (
        RAG_TOOL_NAME,
        LibraryRagToolProvider,
    )
    from tldw_chatbook.Agents.tool_catalog import (
        LIBRARY_RESERVED_TOOL_NAMES,
        ToolCatalogRegistry,
    )
    from tldw_chatbook.Chat.console_chat_models import ConsoleSubmissionOrigin
    from tldw_chatbook.Chat.console_library_policy import ConsoleAssistantLibraryAccess
    from tldw_chatbook.Chat.console_ordinary_tree import (
        _OrdinaryTurn,
        _capture_library_maximum,
    )

    h = reference_host
    backend = object() if mode == "native_backend" else None
    h.app.library_rag_search_service = backend
    provider = LibraryRagToolProvider(backend)
    factory = h.runtime._library_provider_factory
    h.controller._library_provider_factory = (
        (lambda _context: provider) if mode == "custom" else factory
    )
    config = await h.controller.capture_turn_configuration_snapshot(h.session.id)
    config = replace(
        config,
        library_policy_maximum=SimpleNamespace(
            assistant_access=ConsoleAssistantLibraryAccess.ALLOWED
        ),
        tool_configuration={**config.tool_configuration, "direct_library_tools": False},
    )
    tree = _OrdinaryTurn(
        h.controller, h.session, config, ConsoleSubmissionOrigin.MANUAL, None, True
    )
    tree.catalog_permits = lambda source, _name: source == "library"
    tree.footprint = SimpleNamespace(opaque=_capture_library_maximum(tree))
    assert tree.footprint.opaque == (mode != "native_without_index")
    assert tree.library_maximum == {RAG_TOOL_NAME}

    registry = ToolCatalogRegistry()
    authority = provider.issue_builtin_authority(
        reserved_names=LIBRARY_RESERVED_TOOL_NAMES,
        assistant_access=ConsoleAssistantLibraryAccess.ALLOWED,
    )
    assert registry.register_builtin_library_provider(provider, authority)
    names = tuple(entry.name for entry in provider.list_catalog())
    with pytest.raises(RuntimeError, match="ordinary Library catalog widened"):
        tree.bind_library_provider(provider, (*names, "library_list_conversations"))
    if mode != "custom":
        with pytest.raises(RuntimeError, match="ordinary Library"):
            tree.bind_library_provider(LibraryRagToolProvider(object()), names)
    tree.bind_library_provider(provider, names)
    tree.bind_catalog(registry, names)
    tree.check_library_call(provider, RAG_TOOL_NAME)
    outcome = provider.invoke(RAG_TOOL_NAME, {"query": "q"})
    assert outcome.ok is False and outcome.content == ""
    error = json.loads(outcome.error)["error"]
    assert error["code"] == "index_unavailable" and error["retryable"] is False

    provider._rag_service = object()
    with pytest.raises(RuntimeError, match="ordinary Library dispatch source changed"):
        tree.check_library_call(provider, RAG_TOOL_NAME)
    del provider._rag_service
    with pytest.raises(RuntimeError, match="ordinary Library dispatch source changed"):
        tree.check_library_call(provider, RAG_TOOL_NAME)
    provider._rag_service = backend
    if mode != "custom":
        h.app.library_rag_search_service = object()
        with pytest.raises(
            RuntimeError, match="ordinary local resource maximum changed"
        ):
            tree.check_library_call(provider, RAG_TOOL_NAME)


async def test_custom_change_review_reader_never_runs_before_ordinary_admission(
    ordinary_host,
):
    from tldw_chatbook.Chat.console_ordinary_tree import current_ordinary_tree
    from tldw_chatbook.Workspaces.change_review_consent import (
        ChangeReviewCapability,
        ChangeReviewConsentService,
        ChangeReviewState,
    )

    h = ordinary_host
    reads = []

    def capability():
        reads.append(current_ordinary_tree())
        return ChangeReviewCapability(ChangeReviewState.DISABLED)

    consent = ChangeReviewConsentService(h.registry, capability_reader=capability)
    h.app.change_review_consent_service = consent
    h.registry.attach_change_review_consent_service(consent)
    h.runtime.bind_change_review_consent_service(consent)
    h.controller._confirm_project_instruction_dispatch = lambda notice: "proceed"
    assert (
        await h.controller.submit_draft("original metadata", session_id=h.session.id)
    ).accepted
    assert reads and all(
        tree is not None and tree.footprint.opaque for tree in reads
    ), reads


async def test_native_personal_getter_does_not_classify_custom_cached_service_as_bounded(
    ordinary_host,
):
    from dataclasses import replace

    from Tests.Chat.test_console_skill_substitution import _RecordingGateway
    from tldw_chatbook.app import TldwCli
    from tldw_chatbook.Chat.console_ordinary_tree import current_ordinary_tree

    h = ordinary_host
    from textual.app import App

    app = object.__new__(TldwCli)
    App.__init__(app)
    app.__dict__.update(vars(h.app))
    app._loop = asyncio.get_running_loop()
    app._thread_id = threading.get_ident()
    from tldw_chatbook.Personal_Context.service import PersonalContextService

    class CustomProfileService(PersonalContextService):
        def authorized_context_view(self, **kwargs):
            return super().authorized_context_view(**kwargs)

    app._personal_context_service = CustomProfileService.locked("unavailable")
    h.runtime._app = app
    bind_app(h.controller, app)
    h.controller._confirm_project_instruction_dispatch = lambda notice: "proceed"
    seen = []

    class Gateway(_RecordingGateway):
        async def stream_chat(self, resolution, messages, **kwargs):
            seen.append(current_ordinary_tree())
            self.payloads.append(messages)
            yield "personal context unavailable"

    gateway = Gateway()
    h.controller.provider_gateway = gateway
    h.bridge._gateway = gateway
    configuration = await h.controller.capture_turn_configuration_snapshot(h.session.id)
    tools = dict(configuration.tool_configuration)
    tools["agent_run_budget_maximum"] = replace(
        tools["agent_run_budget_maximum"], max_subagents=0
    )
    result = await h.controller.submit_draft(
        "original cached source",
        session_id=h.session.id,
        configuration=replace(configuration, tool_configuration=tools),
    )
    assert result.accepted and seen, [
        row.content for row in h.store.messages_for_session(h.session.id)
    ]
    assert all(tree.footprint.opaque for tree in seen), (
        "native getter hid its custom cached service"
    )


@pytest.mark.parametrize("closure", ["cancel", "dispose"])
async def test_cancelled_original_admission_returns_its_unpublished_tree(
    ordinary_host, monkeypatch, closure
):
    import json
    import os
    import subprocess
    import sys
    import traceback
    from pathlib import Path

    from tldw_chatbook.Chat.console_ordinary_tree import _OrdinaryTurn

    h = ordinary_host
    if os.environ.get("TASK8_ORDINARY_ADMISSION_PEER") != closure:
        receipt = h.tmp_path / "admission-return.json"
        result = await asyncio.to_thread(
            subprocess.run,
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "-s",
                f"{__file__}::test_cancelled_original_admission_returns_its_unpublished_tree[{closure}]",
                "--basetemp=" + str(h.tmp_path / "admission-child"),
            ],
            env=dict(
                os.environ,
                TASK8_ORDINARY_ADMISSION_PEER=closure,
                TASK8_ORDINARY_ADMISSION_RECEIPT=str(receipt),
            ),
            capture_output=True,
            text=True,
            timeout=PEER_SECONDS,
        )
        (h.tmp_path / "admission-child.log").write_text(result.stdout + result.stderr)
        assert result.returncode == 0, result.stdout + result.stderr
        assert json.loads(receipt.read_text()) == {"retired": True, "models": 0}
        return

    entered, release = threading.Event(), threading.Event()
    trees = []
    admit = _OrdinaryTurn.admit

    def held(tree, footprint):
        admit(tree, footprint)
        trees.append(tree)
        entered.set()
        assert release.wait(20)

    monkeypatch.setattr(_OrdinaryTurn, "admit", held)
    task = asyncio.create_task(
        h.controller.submit_draft(
            "cancel before admission publication", session_id=h.session.id
        )
    )
    h.tasks.append(task)
    try:
        await until(lambda: entered.is_set() or task.done())
        assert entered.is_set()
        disposal = None
        if closure == "dispose":
            disposal = asyncio.create_task(h.runtime.dispose(timeout_seconds=0))
            await until(lambda: h.runtime._disposed)
            assert not disposal.done()
        else:
            task.cancel()
        release.set()
        await asyncio.gather(task, return_exceptions=True)
        tree = trees[0]
        assert tree.retired.done(), (
            "cancelled actual admission lost its finish publisher"
        )
        assert not h.gateway.payloads
        assert tree not in h.runtime._ordinary_turns
        assert not h.runtime.execution_capacity.snapshot().executions
        if disposal is not None:
            await disposal
        else:
            await h.runtime.dispose(timeout_seconds=0)
        Path(os.environ["TASK8_ORDINARY_ADMISSION_RECEIPT"]).write_text(
            json.dumps({"retired": True, "models": 0})
        )
    except BaseException:  # noqa: BLE001 - isolated peer reports cancellation and exits
        release.set()
        traceback.print_exc(file=sys.__stderr__)
        sys.__stderr__.flush()
        os._exit(1)


@pytest.mark.parametrize("workflows_enabled", [False, True])
@pytest.mark.parametrize("transparent_wrappers", [False, True])
async def test_actual_received_turn_without_mcp_is_bounded(
    ordinary_host, monkeypatch, workflows_enabled, transparent_wrappers
):
    from dataclasses import replace

    from Tests.Chat.test_console_received_intent_custody import _intent
    from Tests.Chat.test_console_skill_substitution import _RecordingGateway
    from tldw_chatbook.Chat.console_ordinary_tree import current_ordinary_tree
    from tldw_chatbook.Chat.console_turn_context import ConsoleTurnCustodyRequest

    h = ordinary_host
    monkeypatch.setenv(
        "TLDW_AGENTS_WORKFLOW_RUNS_ENABLED", str(workflows_enabled).lower()
    )
    if transparent_wrappers:
        from functools import wraps

        from tldw_chatbook.Agents.local_tool_provider import LocalToolProvider
        from tldw_chatbook.Agents.run_log import RunLogWriter
        from tldw_chatbook.Agents.tool_catalog import BuiltinToolProvider
        from tldw_chatbook.Chat.console_ordinary_tree import _OrdinaryTurn

        for provider in (LocalToolProvider, BuiltinToolProvider):
            original = provider.invoke

            def wrapped(original):
                @wraps(original)
                async def invoke(*args, **kwargs):
                    return await original(*args, **kwargs)

                return invoke

            monkeypatch.setattr(provider, "invoke", wrapped(original))
        retain = _OrdinaryTurn.retain_source_scope

        @wraps(retain)
        def retain_scope(*args, **kwargs):
            return retain(*args, **kwargs)

        monkeypatch.setattr(_OrdinaryTurn, "retain_source_scope", retain_scope)
        append = RunLogWriter.append

        @wraps(append)
        def append_record(*args, **kwargs):
            return append(*args, **kwargs)

        monkeypatch.setattr(RunLogWriter, "append", append_record)
    trees = []

    class Gateway(_RecordingGateway):
        async def stream_chat(self, resolution, messages, **kwargs):
            trees.append(current_ordinary_tree())
            self.payloads.append(messages)
            yield "received reply"

    gateway = Gateway()
    h.controller.provider_gateway = gateway
    h.bridge._gateway = gateway
    h.controller._confirm_project_instruction_dispatch = lambda notice: "proceed"
    h.store.set_session_draft(h.session.id, "received original draft")
    configuration = await h.controller.capture_turn_configuration_snapshot(h.session.id)
    request = ConsoleTurnCustodyRequest(
        turn_id="original-received",
        session_id=h.session.id,
        draft="received original draft",
        configuration=configuration,
    )
    intent = _intent(
        (h.runtime, h.store, h.session, request), turn_id="original-received"
    )
    tools = dict(configuration.tool_configuration)
    tools["agent_run_budget_maximum"] = replace(
        tools["agent_run_budget_maximum"], max_subagents=0
    )
    intent = replace(
        intent,
        selection=replace(
            intent.selection,
            agent_runtime_enabled=True,
            tool_configuration=tools,
        ),
    )
    turn_id = h.runtime.accept_received_intent(intent)
    task = h.runtime._turn_custody[turn_id].task
    h.tasks.append(task)
    assert (await task).accepted
    assert trees and all(
        tree is trees[0] and not tree.footprint.opaque for tree in trees
    )


async def test_skill_tool_child_joins_the_original_ordinary_claim(
    ordinary_host, monkeypatch
):
    from dataclasses import replace

    from Tests.Agents.test_agent_service import fence
    from Tests.Chat.test_console_agent_bridge import _FakeSkillsService
    from Tests.Chat.test_console_skill_substitution import _RecordingGateway
    from tldw_chatbook.Chat.console_ordinary_tree import current_ordinary_tree

    h = ordinary_host
    monkeypatch.setenv("TLDW_AGENTS_MAX_LIVE_SUBAGENTS", "1")
    monkeypatch.setenv("TLDW_AGENTS_AUTOWAKE_ENABLED", "false")
    h.controller._confirm_project_instruction_dispatch = lambda notice: "proceed"
    configuration = await h.controller.capture_turn_configuration_snapshot(h.session.id)
    skills = _FakeSkillsService()
    maximum = await skills.get_context()
    maximum["backend"] = "local"
    configuration = replace(configuration, skill_context_maximum=maximum)
    h.bridge._skills_service = skills
    h.controller._skills_service = skills
    trees, child_owned = [], []
    create_run = h.database.create_run

    def observed_create(**kwargs):
        tree = current_ordinary_tree()
        if kwargs["agent_kind"] == "subagent":
            child_owned.append(
                bool(
                    tree
                    and any(owner.child and owner.is_admitted for owner in tree.members)
                )
            )
            trees.append(tree)
        return create_run(**kwargs)

    monkeypatch.setattr(h.database, "create_run", observed_create)

    class Gateway(_RecordingGateway):
        async def stream_chat(self, resolution, messages, **kwargs):
            trees.append(current_ordinary_tree())
            self.payloads.append(messages)
            if len(self.payloads) == 1:
                # Skill schemas are disclosed on demand (load_tools) since 2d9504cfd9.
                yield fence("load_tools", {"ids": ["code-review"]})
            elif len(self.payloads) == 2:
                yield fence("code-review", {"args": "the diff"})
            elif len(self.payloads) == 3:
                yield "skill child completed"
            else:
                yield "parent completed"

    gateway = Gateway()
    h.controller.provider_gateway = gateway
    h.bridge._gateway = gateway
    result = await h.controller.submit_draft(
        "review a diff",
        session_id=h.session.id,
        configuration=configuration,
    )
    assert result.accepted
    await until(lambda: not h.runtime.execution_capacity.snapshot().executions)
    assert len(gateway.payloads) == 4 and skills.execute_calls == ["the diff"]
    assert child_owned == [True]
    assert trees and trees[0] is not None and all(tree is trees[0] for tree in trees)
    children = [
        row
        for row in h.database.list_runs(h.session.persisted_conversation_id)
        if row["agent_kind"] == "subagent"
    ]
    assert len(children) == 1 and children[0]["status"] == "done"


async def test_resumed_fleet_child_joins_the_original_ordinary_claim(
    ordinary_host, monkeypatch
):
    from Tests.Agents.test_agent_service import fence
    from Tests.Chat.test_console_agent_bridge import SUBAGENT_PROMPT_PREFIX
    from Tests.Chat.test_console_skill_substitution import _RecordingGateway
    from tldw_chatbook.Agents.agent_models import (
        SEND_TO_AGENT_TOOL_NAME,
        SPAWN_TOOL_NAME,
        WAIT_AGENTS_TOOL_NAME,
    )
    from tldw_chatbook.Chat.console_ordinary_tree import current_ordinary_tree

    h = ordinary_host
    monkeypatch.setenv("TLDW_AGENTS_MAX_LIVE_SUBAGENTS", "2")
    monkeypatch.setenv("TLDW_AGENTS_AUTOWAKE_ENABLED", "false")
    h.controller._confirm_project_instruction_dispatch = lambda notice: "proceed"
    trees, children, child_model_owners = [], [], []
    original_create = h.database.create_run

    def observed_create(**kwargs):
        tree = current_ordinary_tree()
        if kwargs["agent_kind"] == "subagent":
            children.append(
                bool(
                    tree
                    and any(owner.child and owner.is_admitted for owner in tree.members)
                )
            )
            trees.append(("child-row", tree))
        return original_create(**kwargs)

    monkeypatch.setattr(h.database, "create_run", observed_create)

    class Gateway(_RecordingGateway):
        def __init__(self):
            super().__init__()
            self.parent_calls = self.child_calls = 0

        async def stream_chat(self, resolution, messages, **kwargs):
            system = str(messages[0].get("content", "")) if messages else ""
            trees.append(
                (
                    "child-model"
                    if system.startswith(SUBAGENT_PROMPT_PREFIX)
                    else "primary-model",
                    current_ordinary_tree(),
                )
            )
            self.payloads.append(messages)
            if system.startswith(SUBAGENT_PROMPT_PREFIX):
                owner = current_execution_owner()
                root = trees[0][1]
                with root.lock:
                    original_member = owner in root.members
                with h.runtime.execution_capacity._lock:
                    model_owned = bool(
                        owner and any(op.kind == "model" for op in owner._operations)
                    )
                child_model_owners.append(
                    (bool(owner and owner.child), original_member, model_owned)
                )
                self.child_calls += 1
                yield "child completed" if self.child_calls == 1 else "child resumed"
                return
            self.parent_calls += 1
            if self.parent_calls == 1:
                yield fence(SPAWN_TOOL_NAME, {"task": "inspect the original"})
            elif self.parent_calls in (2, 4):
                yield fence(WAIT_AGENTS_TOOL_NAME, {})
            elif self.parent_calls == 3:
                coordinator = h.bridge._fleet_coordinators[
                    h.session.persisted_conversation_id
                ]
                handle = next(item for item in coordinator.snapshot() if item.run_id)
                yield fence(
                    SEND_TO_AGENT_TOOL_NAME,
                    {"id": handle.handle_id, "message": "check again"},
                )
            else:
                yield "parent completed"

    gateway = Gateway()
    h.controller.provider_gateway = gateway
    h.bridge._gateway = gateway
    result = await h.controller.submit_draft(
        "inspect and recheck", session_id=h.session.id
    )
    assert result.accepted
    await until(lambda: not h.runtime.execution_capacity.snapshot().executions)
    rows = [
        row
        for row in h.database.list_runs(h.session.persisted_conversation_id)
        if row["agent_kind"] == "subagent"
    ]
    resumed = [row for row in rows if row.get("resumed_from_run_id")]
    assert len(rows) == 2 and len(resumed) == 1
    assert resumed[0]["resumed_from_run_id"] in {row["id"] for row in rows}
    assert gateway.child_calls == 2 and children == [True, True]
    assert child_model_owners == [(True, True, True), (True, True, True)]
    assert trees and trees[0][1] is not None
    assert all(tree is trees[0][1] for kind, tree in trees if kind != "child-model")


async def test_surviving_child_retains_original_claim_across_next_send(
    ordinary_host, monkeypatch
):
    from Tests.Agents.test_agent_service import fence
    from Tests.Chat.test_console_agent_bridge import SUBAGENT_PROMPT_PREFIX
    from Tests.Chat.test_console_skill_substitution import _RecordingGateway
    from tldw_chatbook.Agents.agent_models import SPAWN_TOOL_NAME
    from tldw_chatbook.Chat.console_ordinary_tree import current_ordinary_tree

    h = ordinary_host
    monkeypatch.setenv("TLDW_AGENTS_MAX_LIVE_SUBAGENTS", "1")
    monkeypatch.setenv("TLDW_AGENTS_AUTOWAKE_ENABLED", "false")
    h.controller._confirm_project_instruction_dispatch = lambda notice: "proceed"
    entered, release = threading.Event(), threading.Event()
    trees, child_owners = [], []

    class Gateway(_RecordingGateway):
        def __init__(self):
            super().__init__()
            self.parent_calls = 0

        async def stream_chat(self, resolution, messages, **kwargs):
            system = str(messages[0].get("content", "")) if messages else ""
            self.payloads.append(messages)
            if system.startswith(SUBAGENT_PROMPT_PREFIX):
                child_owners.append(current_execution_owner())
                entered.set()
                if not await asyncio.to_thread(release.wait, 20):
                    raise RuntimeError("surviving child was not released")
                yield "survivor completed"
                return
            trees.append(current_ordinary_tree())
            self.parent_calls += 1
            yield (
                fence(SPAWN_TOOL_NAME, {"task": "survive the parent"})
                if self.parent_calls == 1
                else "parent completed"
            )

    gateway = Gateway()
    h.controller.provider_gateway = gateway
    h.bridge._gateway = gateway
    first = asyncio.create_task(
        h.controller.submit_draft("start survivor", session_id=h.session.id)
    )
    h.tasks.append(first)
    try:
        await until(lambda: entered.is_set() or first.done())
        assert entered.is_set(), (
            first.result() if first.done() else "child did not enter"
        )
        assert (await asyncio.wait_for(first, 10)).accepted
        tree = trees[0]
        assert tree is not None and not tree.retired.done() and child_owners
        with tree.lock:
            assert child_owners[0] in tree.members and child_owners[0].child
        calls = len(gateway.payloads)
        h.store.set_session_draft(h.session.id, "conflicting next draft")
        second = await h.controller.submit_draft(
            "conflicting next draft", session_id=h.session.id
        )
        assert not second.accepted
        assert len(gateway.payloads) == calls
        assert h.store.session_draft(h.session.id) == "conflicting next draft"
    finally:
        release.set()
    await until(lambda: tree.retired.done())
    rows = [
        row
        for row in h.database.list_runs(h.session.persisted_conversation_id)
        if row["agent_kind"] == "subagent"
    ]
    assert len(rows) == 1 and rows[0]["status"] == "done"
    assert not h.runtime.execution_capacity.snapshot().executions


async def test_late_subagent_stop_retains_original_tree_until_physical_return(
    ordinary_host, monkeypatch
):
    import os
    import subprocess
    import sys
    import traceback

    if os.environ.get("TASK8_SUBAGENT_STOP_PEER") != "1":
        env = dict(os.environ, TASK8_SUBAGENT_STOP_PEER="1")
        result = await asyncio.to_thread(
            subprocess.run,
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "-s",
                f"{__file__}::test_late_subagent_stop_retains_original_tree_until_physical_return",
                "--basetemp=" + str(ordinary_host.tmp_path / "late-subagent-peer"),
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=PEER_SECONDS,
        )
        (ordinary_host.tmp_path / "late-subagent-peer.log").write_text(
            result.stdout + result.stderr
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert "1 passed" in result.stdout
        return

    try:
        from Tests.Agents.test_agent_service import fence
        from Tests.Agents.test_hooks_v2_execution import command
        from Tests.Chat.test_console_agent_bridge import SUBAGENT_PROMPT_PREFIX
        from Tests.Chat.test_console_skill_substitution import _RecordingGateway
        from tldw_chatbook.Agents.agent_models import SPAWN_TOOL_NAME
        from tldw_chatbook.Chat.console_ordinary_tree import current_ordinary_tree
        from tldw_chatbook.Workspaces.worktree_activity import WorktreeFootprint

        h = ordinary_host
        monkeypatch.setenv("TLDW_AGENTS_MAX_LIVE_SUBAGENTS", "1")
        monkeypatch.setenv("TLDW_AGENTS_AUTOWAKE_ENABLED", "false")
        h.runtime.execution_capacity.set_tool_limits(2, 0)
        h.controller._confirm_project_instruction_dispatch = lambda notice: "proceed"
        child_entered, child_release = threading.Event(), threading.Event()
        hook_entered, hook_release = (
            h.tmp_path / "late-child-stop-entered",
            h.tmp_path / "late-child-stop-release",
        )
        code = (
            "import time;from pathlib import Path;"
            f"Path({str(hook_entered)!r}).touch();"
            f"exec({f'while not Path({str(hook_release)!r}).exists(): time.sleep(0.01)'!r})"
        )
        engine = h.runtime.ensure_hooks_v2(
            h.session.id,
            (command(code, name="SubagentStop", timeout_seconds=30),),
            lambda *_: True,
        )
        trees = []

        class Gateway(_RecordingGateway):
            def __init__(self):
                super().__init__()
                self.parent_calls = 0

            async def stream_chat(self, resolution, messages, **kwargs):
                system = str(messages[0].get("content", "")) if messages else ""
                self.payloads.append(messages)
                if system.startswith(SUBAGENT_PROMPT_PREFIX):
                    child_entered.set()
                    if not await asyncio.to_thread(child_release.wait, 20):
                        raise RuntimeError("late child was not released")
                    yield "child completed"
                    return
                trees.append(current_ordinary_tree())
                self.parent_calls += 1
                yield (
                    fence(SPAWN_TOOL_NAME, {"task": "late stop child"})
                    if self.parent_calls == 1
                    else "parent completed"
                )

        gateway = Gateway()
        h.controller.provider_gateway = gateway
        h.bridge._gateway = gateway
        task = asyncio.create_task(
            h.controller.submit_draft("start late child", session_id=h.session.id)
        )
        h.tasks.append(task)
        try:
            await until(lambda: child_entered.is_set() or task.done())
            assert child_entered.is_set(), (
                task.result() if task.done() else "child did not enter"
            )
            assert (await asyncio.wait_for(task, 10)).accepted
            child_release.set()
            await until(hook_entered.exists)
            tree = trees[0]
            assert tree is not None and not tree.retired.done()
            with h.runtime.worktree_activity.prelaunch(
                footprint=WorktreeFootprint(opaque=True)
            ) as claim:
                assert claim is None
            calls = len(gateway.payloads)
            h.store.set_session_draft(h.session.id, "late stop next draft")
            result = await h.controller.submit_draft(
                "late stop next draft", session_id=h.session.id
            )
            assert not result.accepted and len(gateway.payloads) == calls
            assert h.store.session_draft(h.session.id) == "late stop next draft"
        finally:
            child_release.set()
            hook_release.touch()
        await until(lambda: tree.retired.done())
        await asyncio.wait_for(h.runtime.close_hooks_v2(h.session.id), timeout=10)
        assert not engine._native_commands.cleanup_pending
        rows = [
            row
            for row in h.database.list_runs(h.session.persisted_conversation_id)
            if row["agent_kind"] == "subagent"
        ]
        assert len(rows) == 1 and rows[0]["status"] == "done"
        assert not h.runtime.execution_capacity.snapshot().executions
    except BaseException:  # noqa: BLE001 - isolated peer reports cancellation and exits
        traceback.print_exc(file=sys.__stderr__)
        sys.__stderr__.flush()
        os._exit(1)


@pytest.mark.parametrize("onboarded", [False, True])
@pytest.mark.parametrize("agent_runtime", [False, True])
async def test_original_stop_hook_holds_same_ordinary_tree(
    ordinary_host, onboarded, agent_runtime
):
    from Tests.Agents.test_hooks_v2_execution import command
    from Tests.Chat.test_console_skill_substitution import _RecordingGateway
    from tldw_chatbook import config
    from tldw_chatbook.Chat.console_ordinary_tree import current_ordinary_tree
    from tldw_chatbook.Chat.console_turn_context import ConsoleTurnCustodyRequest
    from tldw_chatbook.Workspaces.worktree_activity import WorktreeFootprint

    h = ordinary_host
    h.controller._agent_runtime_enabled = agent_runtime
    if onboarded:
        h.app.app_config["console"] = {"onboarding": {"first_send_completed": True}}
    entered, release = h.tmp_path / "stop-entered", h.tmp_path / "stop-release"
    code = (
        "import time;from pathlib import Path;"
        f"Path({str(entered)!r}).touch();"
        f"exec({f'while not Path({str(release)!r}).exists(): time.sleep(0.01)'!r})"
    )
    engine = h.runtime.ensure_hooks_v2(
        h.session.id,
        (command(code, name="Stop", timeout_seconds=30),),
        lambda *_: True,
    )
    trees = []

    class Gateway(_RecordingGateway):
        async def stream_chat(self, resolution, messages, **kwargs):
            trees.append(current_ordinary_tree())
            self.payloads.append(messages)
            yield "original reply"

    h.controller.provider_gateway = h.bridge._gateway = Gateway()
    h.controller._confirm_project_instruction_dispatch = lambda notice: "proceed"
    configuration = await h.controller.capture_turn_configuration_snapshot(h.session.id)
    identity = config.current_config_identity()
    request = ConsoleTurnCustodyRequest(
        turn_id="held-original-stop",
        session_id=h.session.id,
        draft="hold the original Stop event",
        configuration=configuration,
    )
    turn_id = h.runtime.accept_turn(request)
    task = h.runtime._turn_custody[turn_id].task
    h.tasks.append(task)
    try:
        await until(lambda: entered.exists() or task.done())
        assert entered.exists(), task.result() if task.done() else "Stop did not enter"
        assert trees and trees[0] is not None and not trees[0].retired.done()
        assert config.current_config_identity() == identity
        with h.runtime.worktree_activity.prelaunch(
            footprint=WorktreeFootprint(opaque=True)
        ) as claim:
            assert claim is None
    finally:
        release.touch()
    assert (await asyncio.wait_for(asyncio.shield(task), 10)).accepted
    await asyncio.wait_for(h.runtime.close_hooks_v2(h.session.id), 12)
    await until(lambda: trees[0].retired.done())
    assert not engine._native_commands.cleanup_pending
    if not onboarded:
        await asyncio.wait_for(asyncio.shield(h.runtime._first_send_task), 10)
        assert h.app.app_config["console"]["onboarding"]["first_send_completed"] is True


from Tests.Chat import test_console_async_mcp_snapshot as snapshot_controls

catalog_store = snapshot_controls.catalog_store
mcp_sources = snapshot_controls.mcp_sources
local_root = snapshot_controls.local_root
snapshot_case = snapshot_controls.snapshot_case


@pytest.fixture
async def native_ordinary_host(snapshot_case, tmp_path_factory, monkeypatch):
    from types import SimpleNamespace

    from Tests.Chat.test_console_skill_substitution import _RecordingGateway
    from Tests.console_provider_doubles import persisted_console_store
    from tldw_chatbook.Chat.chat_conversation_service import ChatConversationService
    from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
    from tldw_chatbook.Chat.console_runtime import ConsoleRuntime
    from tldw_chatbook.DB.Workspace_DB import WorkspaceDB
    from tldw_chatbook.Tools import workspace_file_roots
    from tldw_chatbook.Workspaces.registry_service import LocalWorkspaceRegistryService

    root = tmp_path_factory.mktemp("task8-native-project")
    project = root / "project"
    project.mkdir()
    registry = LocalWorkspaceRegistryService(WorkspaceDB(root / "workspace.db"))
    registry.ensure_default_workspace()
    registry.create_workspace(workspace_id="native-received", name="Native")
    registry.add_folder_binding("native-received", project)
    registry.set_active_workspace("native-received")
    monkeypatch.setattr(workspace_file_roots, "_registry_factory", lambda: registry)
    monkeypatch.setattr(workspace_file_roots, "_LAUNCH_CWD", str(project))
    store = persisted_console_store(
        db_path=root / "chat.db", workspace_registry=registry
    )
    session = store.create_session(workspace_id="native-received")
    gateway = _RecordingGateway()
    controller = ConsoleChatController(
        store=store, provider_gateway=gateway, provider="llama_cpp", model="m"
    )
    app = SimpleNamespace(
        workspace_registry_service=registry,
        app_config={},
        chachanotes_db=store.persistence.db,
        unified_mcp_service=snapshot_case.service,
    )
    app.local_chat_conversation_service = ChatConversationService(store.persistence.db)
    runtime = app.console_runtime = ConsoleRuntime(app)
    runtime.set_chat_store(store)
    bind_runtime_app(controller, runtime)
    runtime.set_chat_controller(controller)
    database = owned_agent_runs_db(root / "runs.db", client_id="received-native")
    bridge = ConsoleAgentBridge(
        agent_runs_db=database,
        store=store,
        provider_gateway=gateway,
        runtime_capacity=runtime.execution_capacity,
        get_hooks_v2=runtime.get_hooks_v2,
    )
    runtime.set_agent_bridge(bridge)
    controller._agent_bridge, controller._agent_runtime_enabled = bridge, True
    tasks = []
    host = SimpleNamespace(**locals())
    try:
        with workspace_file_roots.run_file_sandbox(project):
            yield host
    finally:
        await asyncio.gather(*tasks, return_exceptions=True)
        await runtime.dispose()
        database.close()
        store.persistence.db.close_connection()
        registry.db.close()


@pytest.mark.parametrize("replace_metadata", [False, True])
async def test_actual_received_turn_with_native_killed_mcp_is_bounded_only_with_witnessed_metadata(
    snapshot_case, native_ordinary_host, monkeypatch, replace_metadata
):
    from dataclasses import replace

    import tldw_chatbook.MCP.server  # noqa: F401 - load the original closed manifest source
    from Tests.Chat.test_console_received_intent_custody import _intent
    from Tests.Chat.test_console_skill_substitution import _RecordingGateway
    from tldw_chatbook.Chat.console_ordinary_tree import current_ordinary_tree
    from tldw_chatbook.Chat.console_turn_context import ConsoleTurnCustodyRequest
    from tldw_chatbook.MCP.local_control_service import _default_manifest_provider

    snapshot_case.local.policy_enforcer = None
    snapshot_case.local.manifest_provider = _default_manifest_provider
    snapshot_case.permissions.set_kill_switch(True)
    h = native_ordinary_host
    h.app.unified_mcp_service = snapshot_case.service
    trees = []

    class Gateway(_RecordingGateway):
        async def stream_chat(self, resolution, messages, **kwargs):
            trees.append(current_ordinary_tree())
            self.payloads.append(messages)
            yield "received reply"

    gateway = Gateway()
    h.controller.provider_gateway = gateway
    h.bridge._gateway = gateway
    h.controller._confirm_project_instruction_dispatch = lambda notice: "proceed"
    h.store.set_session_draft(h.session.id, "received original draft")
    configuration = await h.controller.capture_turn_configuration_snapshot(h.session.id)
    request = ConsoleTurnCustodyRequest(
        turn_id="native-received",
        session_id=h.session.id,
        draft="received original draft",
        configuration=configuration,
    )
    intent = _intent(
        (h.runtime, h.store, h.session, request), turn_id="native-received"
    )
    tools = dict(configuration.tool_configuration)
    tools["agent_run_budget_maximum"] = replace(
        tools["agent_run_budget_maximum"], max_subagents=0
    )
    intent = replace(
        intent,
        selection=replace(
            intent.selection,
            agent_runtime_enabled=True,
            tool_configuration=tools,
        ),
    )
    if replace_metadata:
        original_run = h.runtime._run_custodied_turn

        async def changed(record, **kwargs):
            record.request = replace(
                record.request,
                configuration=replace(
                    record.request.configuration,
                    mcp_definition_complete=False,
                ),
            )
            return await original_run(record, **kwargs)

        monkeypatch.setattr(h.runtime, "_run_custodied_turn", changed)
    turn_id = h.runtime.accept_received_intent(intent)
    task = h.runtime._turn_custody[turn_id].task
    h.tasks.append(task)
    assert (await task).accepted
    # Killed MCP with complete metadata runs bounded. Replaced metadata
    # (incomplete MCP definitions) can never run bounded: it runs OPAQUE.
    # (TASK-41028: it no longer reaches a hook review, which once refused it.)
    assert trees and all(
        tree is trees[0] and tree.footprint.opaque is replace_metadata
        for tree in trees
    )


async def _reply_with_tools(
    snapshot_case, h, monkeypatch, *, gate=None, session=None, before_compose=None
):
    """Send once on the stock runtime; return its registry and offered tools."""
    import tldw_chatbook.MCP.server  # noqa: F401 - load the original closed manifest source
    from Tests.Chat.test_console_skill_substitution import _RecordingGateway
    from tldw_chatbook import config
    from tldw_chatbook.Chat import console_agent_bridge as bridge
    from tldw_chatbook.MCP.local_control_service import _default_manifest_provider

    if gate is not None:
        assert config.save_setting_to_cli_config("tools", f"{gate}_enabled", True)
    compose, composed = bridge._compose_first_request_catalog, []

    def composing(**kwargs):
        if before_compose is not None:
            before_compose(kwargs)
        composed.append(compose(**kwargs))
        return composed[-1]

    monkeypatch.setattr(bridge, "_compose_first_request_catalog", composing)
    snapshot_case.local.policy_enforcer = None
    snapshot_case.local.manifest_provider = _default_manifest_provider
    h.app.unified_mcp_service = snapshot_case.service
    gateway = h.controller.provider_gateway = h.bridge._gateway = _RecordingGateway()
    h.controller._confirm_project_instruction_dispatch = lambda notice: "proceed"
    session = session or h.session
    result = await h.controller.submit_draft("Question", session_id=session.id)
    rows = [
        (row.role.value, row.status, row.content)
        for row in h.store.messages_for_session(session.id)
    ]
    assert gateway.payloads and rows[-1] == ("assistant", "complete", "reply"), (
        result,
        rows,
    )
    registry, allowed, builtin_names, local_names, _skills = composed[0]
    return registry, allowed, (*builtin_names, *local_names)


@pytest.mark.parametrize("saved_during_check", [False, True])
@pytest.mark.parametrize("tool", ["write_file", "create_note", "update_note"])
async def test_a_temporary_chat_replies_without_the_builtin_write_tools(
    snapshot_case, native_ordinary_host, monkeypatch, tool, saved_during_check
):
    """TASK-62417: a write tool switched on took every temporary reply away.

    A chat saved while its send is checked keeps the tools its turn began with.
    The save itself needs PR 4585, so only the flag it clears is cleared here.
    """
    h = native_ordinary_host
    session = h.store.create_session(workspace_id="native-received", ephemeral=True)

    def save(compose_kwargs):
        session.ephemeral = compose_kwargs["ephemeral"] = False

    registry, allowed, narrowing = await _reply_with_tools(
        snapshot_case,
        h,
        monkeypatch,
        gate=tool,
        session=session,
        before_compose=save if saved_during_check else None,
    )
    assert "calculator" in allowed
    assert tool not in allowed and tool not in narrowing
    # Nothing a temporary chat leaves out comes back with the save.
    assert not any(name.startswith(("calendar_", "mcp__")) for name in allowed)
    result = registry.invoke_by_name(tool, {})
    assert not result.ok and "temporary chat" in result.error


@pytest.mark.parametrize(
    "gate, denied, tool",
    [
        ("read_file", "agent:builtin", "read_file"),
        ("read_file", "kill switch", "read_file"),
        (None, "local:__local__", "fs_read"),
    ],
)
async def test_a_denied_tool_is_left_out_of_the_reply(
    snapshot_case, native_ordinary_host, monkeypatch, gate, denied, tool
):
    """TASK-62417: one tool set to Off took every reply away, in any chat."""
    if denied == "kill switch":
        snapshot_case.permissions.set_kill_switch(True)
    else:
        snapshot_case.permissions.set_tool_state(denied, tool, "deny")
    _registry, allowed, narrowing = await _reply_with_tools(
        snapshot_case, native_ordinary_host, monkeypatch, gate=gate
    )
    assert "calculator" in allowed
    assert tool not in allowed and tool not in narrowing


@pytest.mark.parametrize(
    "gate, tool, catalog",
    [("read_file", "read_file", "builtin"), (None, "fs_read", "local")],
)
async def test_a_tool_outside_the_original_maximum_still_ends_the_reply(
    snapshot_case, native_ordinary_host, monkeypatch, gate, tool, catalog
):
    """Only refused tools are left out; a set that grew is still an error."""
    from tldw_chatbook.Chat.console_ordinary_tree import current_ordinary_tree

    def shrink(_compose_kwargs):
        del getattr(current_ordinary_tree(), f"{catalog}_maximum")[tool]

    with pytest.raises(AssertionError, match=f"ordinary {catalog} catalog widened"):
        await _reply_with_tools(
            snapshot_case,
            native_ordinary_host,
            monkeypatch,
            gate=gate,
            before_compose=shrink,
        )


@pytest.mark.parametrize("global_default", ["ask", "deny"])
async def test_an_allowed_gated_tool_is_still_offered(
    snapshot_case, native_ordinary_host, monkeypatch, global_default
):
    """A built-in tool never follows the global default of the MCP tools."""
    snapshot_case.permissions.set_global_default(global_default)
    snapshot_case.permissions.set_tool_state("local:__local__", "fs_read", "ask")
    _registry, allowed, narrowing = await _reply_with_tools(
        snapshot_case, native_ordinary_host, monkeypatch, gate="write_file"
    )
    assert {"write_file", "fs_read"} <= set(allowed) & set(narrowing)


async def test_busy_received_turn_preserves_original_draft_and_attachment(
    ordinary_host,
):
    from dataclasses import replace

    from Tests.Chat.test_console_received_intent_custody import _intent
    from tldw_chatbook.Chat.attachment_core import PendingAttachment
    from tldw_chatbook.Chat.console_turn_context import ConsoleTurnCustodyRequest
    from tldw_chatbook.Workspaces.worktree_activity import WorktreeFootprint

    h = ordinary_host
    draft = "original received input"
    h.store.set_session_draft(h.session.id, draft)
    h.store.set_session_one_shot_prefill(h.session.id, "original prefill")
    attachment = PendingAttachment(
        file_path="original.txt",
        display_name="original.txt",
        file_type="text",
        insert_mode="inline",
        data=b"original bytes",
        attachment_id="original-attachment",
    )
    assert h.store.add_pending_attachment(h.session.id, attachment)
    configuration = await h.controller.capture_turn_configuration_snapshot(h.session.id)
    request = ConsoleTurnCustodyRequest(
        turn_id="busy-received",
        session_id=h.session.id,
        draft=draft,
        configuration=configuration,
    )
    intent = _intent((h.runtime, h.store, h.session, request), turn_id="busy-received")
    intent = replace(
        intent, selection=replace(intent.selection, agent_runtime_enabled=True)
    )
    with h.runtime.worktree_activity.prelaunch(
        footprint=WorktreeFootprint(opaque=True)
    ) as blocker:
        assert blocker is not None
        turn_id = h.runtime.accept_received_intent(intent)
        task = h.runtime._turn_custody[turn_id].task
        h.tasks.append(task)
        with pytest.raises(RuntimeError, match="Console turn was refused"):
            await task
        assert h.store.session_draft(h.session.id) == draft
        assert h.store.session_one_shot_prefill(h.session.id) == "original prefill"
        pending = h.store.pending_attachments(h.session.id)
        assert len(pending) == 1 and pending[0].attachment_id == "original-attachment"
        assert pending[0].data == b"original bytes"
        assert not h.gateway.payloads and h.session.persisted_conversation_id is None


async def test_original_native_captured_direct_turn_with_killed_mcp_is_bounded(
    snapshot_case, native_ordinary_host
):
    from dataclasses import replace

    import tldw_chatbook.MCP.server  # noqa: F401 - load the original closed manifest source
    from Tests.Chat.test_console_skill_substitution import _RecordingGateway
    from tldw_chatbook.Chat.console_ordinary_tree import current_ordinary_tree
    from tldw_chatbook.MCP.local_control_service import _default_manifest_provider

    snapshot_case.local.policy_enforcer = None
    snapshot_case.local.manifest_provider = _default_manifest_provider
    snapshot_case.permissions.set_kill_switch(True)
    h = native_ordinary_host
    seen = []

    class Gateway(_RecordingGateway):
        async def stream_chat(self, resolution, messages, **kwargs):
            seen.append(current_ordinary_tree())
            self.payloads.append(messages)
            yield "direct native reply"

    gateway = Gateway()
    h.controller.provider_gateway = gateway
    h.bridge._gateway = gateway
    h.controller._confirm_project_instruction_dispatch = lambda notice: "proceed"
    configuration = await h.controller.capture_turn_configuration_snapshot(h.session.id)
    tools = dict(configuration.tool_configuration)
    tools["agent_run_budget_maximum"] = replace(
        tools["agent_run_budget_maximum"], max_subagents=0
    )
    configuration = replace(configuration, tool_configuration=tools)
    task = asyncio.create_task(
        h.controller.submit_draft(
            "direct original", session_id=h.session.id, configuration=configuration
        )
    )
    h.tasks.append(task)
    assert (await task).accepted
    assert seen and all(tree is seen[0] and not tree.footprint.opaque for tree in seen)


async def test_custom_mcp_manifest_waits_for_original_ordinary_admission(
    snapshot_case, native_ordinary_host, monkeypatch
):
    from dataclasses import replace

    from Tests.Chat.test_console_skill_substitution import _RecordingGateway
    from tldw_chatbook.Chat.console_ordinary_tree import current_ordinary_tree

    snapshot_controls._loop_projection(snapshot_case)
    h = native_ordinary_host
    calls, trees, projection_reads = [], [], []
    original_load = snapshot_case.permissions.load

    def observed_load():
        import inspect

        if inspect.currentframe().f_back.f_code.co_name == "_permission_payload":
            projection_reads.append(
                (
                    threading.current_thread(),
                    current_execution_owner(),
                    current_ordinary_tree(),
                )
            )
        return original_load()

    monkeypatch.setattr(snapshot_case.permissions, "load", observed_load)

    def original_manifest():
        calls.append((current_execution_owner(), current_ordinary_tree()))
        return {"tools": []}

    snapshot_case.local.manifest_provider = original_manifest

    class Gateway(_RecordingGateway):
        async def stream_chat(self, resolution, messages, **kwargs):
            trees.append(current_ordinary_tree())
            self.payloads.append(messages)
            yield "original custom manifest reply"

    gateway = Gateway()
    h.controller.provider_gateway = gateway
    h.bridge._gateway = gateway
    h.controller._confirm_project_instruction_dispatch = lambda notice: "proceed"
    configuration = await h.controller.capture_turn_configuration_snapshot(h.session.id)
    assert not calls, "custom manifest ran before ordinary admission"
    tools = dict(configuration.tool_configuration)
    tools["agent_run_budget_maximum"] = replace(
        tools["agent_run_budget_maximum"], max_subagents=0
    )
    task = asyncio.create_task(
        h.controller.submit_draft(
            "use original custom source",
            session_id=h.session.id,
            configuration=replace(configuration, tool_configuration=tools),
        )
    )
    h.tasks.append(task)
    assert (await task).accepted
    assert trees and calls
    assert all(owner is trees[0].owner and tree is trees[0] for owner, tree in calls), (
        calls
    )
    assert trees[0].footprint.opaque
    assert projection_reads and all(
        thread is not threading.main_thread()
        and owner is trees[0].owner
        and tree is trees[0]
        for thread, owner, tree in projection_reads
    ), projection_reads


async def test_deferred_mcp_worker_and_finish_survive_zero_grace_disposal(
    snapshot_case, native_ordinary_host, monkeypatch
):
    from dataclasses import replace

    from tldw_chatbook.Agents.execution_capacity import ExecutionOwner
    from tldw_chatbook.Chat.console_ordinary_tree import current_ordinary_tree
    from tldw_chatbook.Workspaces.worktree_activity import WorktreeFootprint

    snapshot_controls._loop_projection(snapshot_case)
    h = native_ordinary_host
    h.controller._confirm_project_instruction_dispatch = lambda notice: "proceed"
    configuration = await h.controller.capture_turn_configuration_snapshot(h.session.id)
    tools = dict(configuration.tool_configuration)
    tools["agent_run_budget_maximum"] = replace(
        tools["agent_run_budget_maximum"], max_subagents=0
    )
    finishes, held_return = [], []
    finish_entered, finish_release = threading.Event(), threading.Event()
    disposal_ref = []
    reserve = ExecutionOwner.reserve_tool

    def observed_reserve(owner):
        operation = reserve(owner)
        finish = operation.finish

        def observed_finish():
            tree = current_ordinary_tree()
            if tree is not None:
                with h.runtime.worktree_activity.prelaunch(
                    footprint=WorktreeFootprint(opaque=True)
                ) as other:
                    finishes.append((tree, current_execution_owner(), other))
            result = finish()
            if tree is not None and not finish_entered.is_set():
                finish_entered.set()
                assert finish_release.wait(10)
            return result

        operation.finish = observed_finish
        return operation

    monkeypatch.setattr(ExecutionOwner, "reserve_tool", observed_reserve)

    def inspect_held_return():
        try:
            if finish_entered.wait(8):
                tree = finishes[-1][0]
                with h.runtime.worktree_activity.prelaunch(
                    footprint=WorktreeFootprint(opaque=True)
                ) as other:
                    held_return.append(
                        (
                            not disposal_ref[0].done(),
                            other,
                            not tree.retired.done(),
                            tree.source_scopes > 0,
                        )
                    )
        finally:
            finish_release.set()

    observer = threading.Thread(target=inspect_held_return)
    observer.start()
    probe = snapshot_controls._MaximumProbe(
        snapshot_case.source, snapshot_case.permissions, hold=True
    )
    with probe.installed():
        task = asyncio.create_task(
            h.controller.submit_draft(
                "hold original metadata",
                session_id=h.session.id,
                configuration=replace(configuration, tool_configuration=tools),
            )
        )
        h.tasks.append(task)
        disposal = None
        try:
            await until(lambda: probe.entered.is_set() or task.done())
            assert probe.entered.is_set(), (
                task.result() if task.done() else "no original metadata read"
            )
            task.cancel()
            disposal = asyncio.create_task(h.runtime.dispose(timeout_seconds=0))
            disposal_ref.append(disposal)
            await until(lambda: h.runtime._disposed)
            assert not disposal.done() and not task.done()
            with h.runtime.worktree_activity.prelaunch(
                footprint=WorktreeFootprint(opaque=True)
            ) as claim:
                assert claim is None
        finally:
            probe.release.set()
            await asyncio.gather(task, return_exceptions=True)
            await asyncio.to_thread(observer.join, 10)
            if disposal is not None:
                await disposal
    assert finishes and all(
        owner is tree.owner and claim is None for tree, owner, claim in finishes
    )
    assert held_return == [(True, None, True, True)]


async def _exercise_pending_mcp_queue(
    snapshot_case, native_ordinary_host, monkeypatch, busy
):
    from dataclasses import replace

    from Tests.Chat.test_console_skill_substitution import _RecordingGateway
    from tldw_chatbook.Chat.console_ordinary_tree import current_ordinary_tree

    snapshot_controls._loop_projection(snapshot_case)
    h = native_ordinary_host
    h.controller._confirm_project_instruction_dispatch = lambda notice: "proceed"
    calls, models = [], []
    first_started, release = threading.Event(), threading.Event()

    def original_manifest():
        calls.append((current_execution_owner(), current_ordinary_tree()))
        return {"tools": []}

    snapshot_case.local.manifest_provider = original_manifest

    class Gateway(_RecordingGateway):
        async def stream_chat(self, resolution, messages, **kwargs):
            models.append((current_ordinary_tree(), messages))
            self.payloads.append(messages)
            if len(models) == 1:
                first_started.set()
                await asyncio.to_thread(release.wait)
            yield "original queue reply"

    gateway = Gateway()
    h.controller.provider_gateway = gateway
    h.bridge._gateway = gateway
    witness_seen = []
    if busy:
        from tldw_chatbook.Workspaces.worktree_activity import WorktreeFootprint

        submit_queued = h.controller.prompt_queue_coordinator._submit_queued

        async def refuse_once(prompt, **kwargs):
            witness_seen.append(prompt.mcp_capture_witness)
            if len(witness_seen) == 1:
                with h.runtime.worktree_activity.prelaunch(
                    footprint=WorktreeFootprint(opaque=True)
                ) as blocker:
                    assert blocker is not None
                    return await submit_queued(prompt, **kwargs)
            return await submit_queued(prompt, **kwargs)

        monkeypatch.setattr(
            h.controller.prompt_queue_coordinator, "_submit_queued", refuse_once
        )

    async def initial():
        configuration = await h.controller.capture_turn_configuration_snapshot(
            h.session.id
        )
        tools = dict(configuration.tool_configuration)
        tools["agent_run_budget_maximum"] = replace(
            tools["agent_run_budget_maximum"], max_subagents=0
        )
        return await h.controller.submit_draft(
            "first",
            session_id=h.session.id,
            configuration=replace(configuration, tool_configuration=tools),
        )

    task = asyncio.create_task(
        h.controller.run_prompt_chain(session_id=h.session.id, initial_turn=initial)
    )
    h.tasks.append(task)
    try:
        await until(first_started.is_set)
        snapshot = h.controller.prompt_queue_registry.snapshot(h.session.id)
        admitted = await h.controller.queue_prompt(
            h.session.id, text="queued original", expected_revision=snapshot.revision
        )
        assert admitted.applied
        edited = h.controller.prompt_queue_registry.edit(
            h.session.id,
            entry_id=admitted.entry_id,
            text="queued edited",
            expected_revision=admitted.snapshot.revision,
        )
        assert edited.applied
        release.set()
        done, _ = await asyncio.wait({task}, timeout=6)
        if not done:
            for pending in asyncio.all_tasks():
                print(
                    "QUEUE_PENDING", pending.get_name(), pending.get_coro(), flush=True
                )
                pending.print_stack()
        assert task in done, "original prompt chain did not return after MODEL"
        await task
        snapshot = h.controller.prompt_queue_registry.snapshot(h.session.id)
        if busy:
            assert (
                len(models) == 1
                and snapshot.waiting_count == 1
                and snapshot.claimed_count == 0
            )
            await h.controller.prompt_queue_coordinator.resume_and_drain(h.session.id)
            assert (
                len(witness_seen) == 2
                and witness_seen[0] is witness_seen[1]
                and witness_seen[0] is not None
            )
            snapshot = h.controller.prompt_queue_registry.snapshot(h.session.id)
        if len(models) != 2:
            print(
                "QUEUE_DIAGNOSTIC",
                snapshot.mode,
                snapshot.pause_reason,
                snapshot.waiting_count,
                snapshot.claimed_count,
                h.controller._run_states.get(h.session.id),
                flush=True,
            )
        assert len(models) == 2 and "queued edited" in str(models[1][1])
        assert calls and all(
            tree is not None and owner is tree.owner for owner, tree in calls
        )
        assert all(tree.footprint.opaque for tree, _messages in models)
    finally:
        release.set()


@pytest.mark.parametrize("busy", [False, True])
async def test_pending_mcp_queue_edit_retains_original_source_until_dispatch(
    snapshot_case, native_ordinary_host, monkeypatch, busy
):
    import os
    import traceback

    try:
        await _exercise_pending_mcp_queue(
            snapshot_case, native_ordinary_host, monkeypatch, busy
        )
    except BaseException:
        if os.environ.get("TASK8_QUEUE_DIAGNOSTIC_PEER") == "1":
            traceback.print_exc()
            import sys

            sys.stderr.flush()
            os._exit(1)
        raise


async def test_pending_mcp_capture_is_opaque_even_when_prefill_skips_agent(
    snapshot_case, native_ordinary_host
):
    from Tests.Chat.test_console_skill_substitution import _RecordingGateway
    from tldw_chatbook.Chat.console_ordinary_tree import current_ordinary_tree

    snapshot_controls._loop_projection(snapshot_case)
    h = native_ordinary_host
    h.controller._confirm_project_instruction_dispatch = lambda notice: "proceed"
    h.store.set_session_one_shot_prefill(h.session.id, "original prefill")
    models = []

    class Gateway(_RecordingGateway):
        async def stream_chat(self, resolution, messages, **kwargs):
            models.append(current_ordinary_tree())
            self.payloads.append(messages)
            yield "prefill reply"

    gateway = Gateway()
    h.controller.provider_gateway = gateway
    h.bridge._gateway = gateway
    configuration = await h.controller.capture_turn_configuration_snapshot(h.session.id)
    assert configuration.mcp_capture_pending
    prefill, revision = h.store.session_one_shot_prefill_snapshot(h.session.id)
    result = await h.controller.submit_draft(
        "prefill turn",
        session_id=h.session.id,
        configuration=configuration,
        captured_one_shot_prefill=prefill,
        captured_one_shot_prefill_revision=revision,
    )
    assert result.accepted
    assert models and all(
        tree is models[0] and tree.footprint.opaque for tree in models
    )


@pytest.mark.parametrize("agent_runtime", [False, True])
async def test_deferred_native_mcp_permission_lazy_publication_keeps_original_source(
    snapshot_case, native_ordinary_host, agent_runtime
):
    import os
    import sys
    import traceback
    from dataclasses import replace

    from Tests.Chat.test_console_skill_substitution import _RecordingGateway
    from tldw_chatbook.Chat.console_ordinary_tree import current_ordinary_tree
    from tldw_chatbook.MCP.unified_control_plane_service import (
        UnifiedMCPControlPlaneService,
    )

    try:
        snapshot_controls._loop_projection(snapshot_case)
        h = native_ordinary_host
        h.controller._agent_runtime_enabled = agent_runtime
        original_service = UnifiedMCPControlPlaneService(
            target_store=None,
            context_store=None,
            local_service=snapshot_case.local,
            server_service=None,
        )
        assert original_service._permission_store is None
        h.app.unified_mcp_service = original_service
        h.controller._confirm_project_instruction_dispatch = lambda notice: "proceed"
        trees = []

        class Gateway(_RecordingGateway):
            async def stream_chat(self, resolution, messages, **kwargs):
                trees.append(current_ordinary_tree())
                self.payloads.append(messages)
                yield "cold original source reply"

        gateway = Gateway()
        h.controller.provider_gateway = gateway
        h.bridge._gateway = gateway
        configuration = await h.controller.capture_turn_configuration_snapshot(
            h.session.id
        )
        assert (
            configuration.mcp_capture_pending
            and original_service._permission_store is None
        )
        tools = dict(configuration.tool_configuration)
        if agent_runtime:
            tools["agent_run_budget_maximum"] = replace(
                tools["agent_run_budget_maximum"], max_subagents=0
            )
        result = await h.controller.submit_draft(
            "cold original source",
            session_id=h.session.id,
            configuration=replace(configuration, tool_configuration=tools),
        )
        assert result.accepted and trees, result.visible_copy
        assert (trees[0].source is not None) is agent_runtime
        owner = trees[0].source if agent_runtime else trees[0]
        assert original_service._permission_store is owner.permission
        assert owner.native_permission_publication is None
    except BaseException:
        if os.environ.get("TASK8_COLD_DIAGNOSTIC_PEER") == "1":
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        raise


async def test_pending_mcp_without_original_task_context_refuses_before_effects(
    snapshot_case, native_ordinary_host
):
    from contextvars import Context

    snapshot_controls._loop_projection(snapshot_case)
    h = native_ordinary_host
    h.controller._confirm_project_instruction_dispatch = lambda notice: "proceed"
    h.store.set_session_draft(h.session.id, "original unsent draft")
    calls = []

    def original_manifest():
        calls.append(True)
        return {"tools": []}

    snapshot_case.local.manifest_provider = original_manifest
    configuration = await h.controller.capture_turn_configuration_snapshot(h.session.id)
    assert configuration.mcp_capture_pending and not calls
    task = asyncio.create_task(
        h.controller.submit_draft(
            "original unsent draft",
            session_id=h.session.id,
            configuration=configuration,
        ),
        context=Context(),
    )
    h.tasks.append(task)
    with pytest.raises(
        RuntimeError, match="Original MCP capture source is unavailable"
    ):
        await task
    assert not calls and not h.gateway.payloads
    assert h.store.session_draft(h.session.id) == "original unsent draft"
    assert h.session.persisted_conversation_id is None


async def test_pending_cold_mcp_receiver_replacement_refuses_before_callback(
    snapshot_case, native_ordinary_host
):
    from tldw_chatbook.MCP.unified_control_plane_service import (
        UnifiedMCPControlPlaneService,
    )

    snapshot_controls._loop_projection(snapshot_case)
    h = native_ordinary_host
    service = UnifiedMCPControlPlaneService(
        target_store=None,
        context_store=None,
        local_service=snapshot_case.local,
        server_service=None,
    )
    assert service._permission_store is None
    h.app.unified_mcp_service = service
    h.controller._confirm_project_instruction_dispatch = lambda notice: "proceed"
    h.store.set_session_draft(h.session.id, "original cold draft")
    calls = []

    def original_manifest():
        calls.append(True)
        return {"tools": []}

    snapshot_case.local.manifest_provider = original_manifest
    configuration = await h.controller.capture_turn_configuration_snapshot(h.session.id)
    assert configuration.mcp_capture_pending and not calls
    service._permission_store = object()
    with pytest.raises(
        RuntimeError, match="Original MCP capture source is unavailable"
    ):
        await h.controller.submit_draft(
            "original cold draft", session_id=h.session.id, configuration=configuration
        )
    assert not calls and not h.gateway.payloads
    assert h.store.session_draft(h.session.id) == "original cold draft"
    assert h.session.persisted_conversation_id is None


@pytest.mark.parametrize("replacement", ["path", "manifest"])
async def test_pending_mcp_original_path_or_factory_replacement_refuses(
    snapshot_case, native_ordinary_host, replacement
):
    import os
    import sys
    import traceback

    from tldw_chatbook.MCP.unified_control_plane_service import (
        UnifiedMCPControlPlaneService,
    )

    try:
        snapshot_controls._loop_projection(snapshot_case)
        h = native_ordinary_host
        service = UnifiedMCPControlPlaneService(
            target_store=None,
            context_store=None,
            local_service=snapshot_case.local,
            server_service=None,
        )
        h.app.unified_mcp_service = service
        h.controller._confirm_project_instruction_dispatch = lambda notice: "proceed"
        h.store.set_session_draft(h.session.id, "original path draft")
        calls = []

        def manifest():
            calls.append(True)
            return {"tools": []}

        snapshot_case.local.manifest_provider = manifest
        configuration = await h.controller.capture_turn_configuration_snapshot(
            h.session.id
        )
        assert configuration.mcp_capture_pending and not calls
        if replacement == "path":
            snapshot_case.source.path = snapshot_case.source.path.with_name(
                "other-local-mcp.json"
            )
        else:
            snapshot_case.local.manifest_provider = lambda: calls.append("replacement")
        try:
            result = await h.controller.submit_draft(
                "original path draft",
                session_id=h.session.id,
                configuration=configuration,
            )
        except (RuntimeError, PermissionError):
            pass
        else:
            assert not result.accepted
        assert not calls and not h.gateway.payloads
        assert h.store.session_draft(h.session.id) == "original path draft"
        assert h.session.persisted_conversation_id is None
        if os.environ.get("TASK8_REPLACEMENT_PEER") == "1":
            print("REPLACEMENT_OK", replacement, flush=True)
            os._exit(0)
    except BaseException:
        if os.environ.get("TASK8_REPLACEMENT_PEER") == "1":
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        raise


async def test_pending_mcp_manifest_replaced_refuses_before_callback(
    snapshot_case, native_ordinary_host
):
    # TASK-41319 (ADR-356 rule 4): a replaced manifest slot refuses; the
    # captured callback's own defaults or code are no longer inspected.
    snapshot_controls._loop_projection(snapshot_case)
    h = native_ordinary_host
    h.controller._confirm_project_instruction_dispatch = lambda notice: "proceed"
    h.store.set_session_draft(h.session.id, "original callback draft")
    calls = []

    def manifest(value="original"):
        calls.append(value)
        return {"tools": []}

    snapshot_case.local.manifest_provider = manifest
    configuration = await h.controller.capture_turn_configuration_snapshot(h.session.id)
    assert configuration.mcp_capture_pending and not calls
    snapshot_case.local.manifest_provider = lambda: manifest("replacement")
    with pytest.raises(
        RuntimeError, match="Original MCP capture source is unavailable"
    ):
        await h.controller.submit_draft(
            "original callback draft",
            session_id=h.session.id,
            configuration=configuration,
        )
    assert not calls and not h.gateway.payloads
    assert h.store.session_draft(h.session.id) == "original callback draft"
    assert h.session.persisted_conversation_id is None


async def test_accepted_voice_uses_original_pending_mcp_source(
    snapshot_case, native_ordinary_host
):
    from dataclasses import replace

    from Tests.Chat.test_console_skill_substitution import _RecordingGateway
    from Tests.Chat.test_console_voice_effect_barrier import _context
    from tldw_chatbook.Chat.console_ordinary_tree import current_ordinary_tree

    snapshot_controls._loop_projection(snapshot_case)
    h = native_ordinary_host
    h.controller._confirm_project_instruction_dispatch = lambda notice: "proceed"
    calls, models = [], []

    def original_manifest():
        calls.append((current_execution_owner(), current_ordinary_tree()))
        return {"tools": []}

    snapshot_case.local.manifest_provider = original_manifest

    class Gateway(_RecordingGateway):
        async def stream_chat(self, resolution, messages, **kwargs):
            models.append((current_ordinary_tree(), messages))
            self.payloads.append(messages)
            yield "voice reply"

    gateway = Gateway()
    h.controller.provider_gateway = gateway
    h.bridge._gateway = gateway
    configuration = await h.controller.capture_turn_configuration_snapshot(h.session.id)
    tools = dict(configuration.tool_configuration)
    tools["agent_run_budget_maximum"] = replace(
        tools["agent_run_budget_maximum"], max_subagents=0
    )
    context = replace(
        _context(), configuration=replace(configuration, tool_configuration=tools)
    )
    turn_id = h.controller.submit_accepted_voice_turn("exact accepted voice", context)
    task = h.runtime._turn_custody[turn_id].task
    h.tasks.append(task)
    assert (await task).accepted
    assert models and "exact accepted voice" in str(models[0][1])
    assert calls and all(
        tree is models[0][0] and owner is tree.owner for owner, tree in calls
    )
    assert models[0][0].footprint.opaque


async def test_unwitnessed_permission_reader_never_runs_before_ordinary_claim(
    ordinary_host,
):
    from dataclasses import replace

    from Tests.Chat.test_console_local_review_hook import _FakeService
    from tldw_chatbook.Chat.console_ordinary_tree import current_ordinary_tree

    h = ordinary_host
    h.controller._confirm_project_instruction_dispatch = lambda notice: "proceed"
    observed = []

    class CustomPermission:
        def load(self):
            owner = current_execution_owner()
            tree = current_ordinary_tree()
            observed.append((owner, tree, tree.claim if tree else None))
            if owner is None:
                raise RuntimeError("custom permission read before admission")
            h.runtime.worktree_activity.validate_claim(
                tree.claim, owner=owner, footprint=tree.footprint
            )
            return {"kill_switch": False, "profiles": {}}

    service = _FakeService()
    service._permission_store = CustomPermission()
    h.app.unified_mcp_service = service
    configuration = await h.controller.capture_turn_configuration_snapshot(h.session.id)
    configuration = replace(configuration, mcp_capture_pending=False)
    await h.controller.submit_draft(
        "original permission", session_id=h.session.id, configuration=configuration
    )
    assert observed
    first_owner, first_tree, first_claim = observed[0]
    assert all(
        owner is first_owner
        and tree is first_tree
        and claim is first_claim
        and owner is tree.owner
        and tree.footprint.opaque
        for owner, tree, claim in observed
    ), observed


async def test_public_mcp_maximum_still_returns_original_custom_hashes(snapshot_case):
    from tldw_chatbook.MCP.console_snapshot import capture_console_definition_maximum

    snapshot_controls._loop_projection(snapshot_case)
    result = await capture_console_definition_maximum(
        snapshot_case.service, frozenset()
    )
    assert "local:one::first" in result
    assert "builtin:tldw_chatbook::sample_builtin" in result


async def test_stale_managed_mcp_runtime_never_falls_back_to_standalone(
    snapshot_case, native_ordinary_host
):
    from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired

    snapshot_controls._loop_projection(snapshot_case)
    h = native_ordinary_host
    calls = []
    snapshot_case.local.manifest_provider = lambda: calls.append(True) or {"tools": []}
    h.controller._hooks_v2_runtime = None
    with pytest.raises(RecoveryRequired, match="console_snapshot_owner_changed"):
        await h.controller.capture_turn_configuration_snapshot(h.session.id)
    assert not calls


async def test_standalone_mcp_capture_refuses_runtime_attachment_during_original_read(
    snapshot_case,
):
    from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired

    snapshot_controls._loop_projection(snapshot_case)
    calls = []

    def attach():
        calls.append(True)
        snapshot_case.app.console_runtime = object()
        return {"tools": []}

    snapshot_case.local.manifest_provider = attach
    with pytest.raises(RecoveryRequired, match="console_snapshot_owner_changed"):
        await snapshot_case.controller.capture_turn_configuration_snapshot(
            snapshot_case.session.id
        )
    assert calls == [True]


async def test_actual_change_review_initializer_borrows_original_ordinary_tree(
    ordinary_host,
):
    from tldw_chatbook.Chat.console_ordinary_tree import current_ordinary_tree
    from tldw_chatbook.Workspaces.change_review_consent import (
        ChangeReviewCapability,
        ChangeReviewConsentService,
        ChangeReviewState,
        _default_root_initializer,
    )
    from tldw_chatbook.Workspaces.change_review_ownership import _current_snapshot
    from tldw_chatbook.Workspaces.worktree_activity import WorktreeFootprint

    h = ordinary_host
    entered, release = threading.Event(), threading.Event()
    observed, models = [], []

    def initialize(root):
        source = _current_snapshot.get()
        observed.append((current_execution_owner(), source.ordinary_tree, source))
        entered.set()
        assert release.wait(10)
        _default_root_initializer(root, shadow_service=source.shadow)

    service = ChangeReviewConsentService(
        h.registry,
        initialize_root=initialize,
        capability_reader=lambda: ChangeReviewCapability(ChangeReviewState.ENABLED),
        worker_count=1,
    )
    h.registry.set_change_review_enabled("references", True)
    h.app.change_review_consent_service = service
    h.registry.attach_change_review_consent_service(service)
    h.runtime.bind_change_review_consent_service(service)
    h.controller._confirm_project_instruction_dispatch = lambda notice: "proceed"
    original = h.gateway.stream_chat

    async def model(*args, **kwargs):
        models.append(current_ordinary_tree())
        async for item in original(*args, **kwargs):
            yield item

    h.gateway.stream_chat = model
    task = asyncio.create_task(
        h.controller.submit_draft("observe initializer", session_id=h.session.id)
    )
    h.tasks.append(task)
    try:
        await until(lambda: entered.is_set() or task.done())
        assert entered.is_set(), (
            task.result() if task.done() else "initializer not entered"
        )
        owner, tree, source = observed[0]
        assert tree is not None and owner is tree.owner and tree.footprint.opaque
        assert source.ordinary_tree is tree
        with h.runtime.worktree_activity.prelaunch(
            footprint=WorktreeFootprint(opaque=True)
        ) as contender:
            assert contender is None
    finally:
        release.set()
    assert (await task).accepted
    assert models and models[0] is observed[0][1]
    await until(lambda: not h.runtime.execution_capacity.snapshot().executions)


@pytest.mark.parametrize("custom_capability", [False, True])
async def test_actual_ordinary_change_review_baseline_and_end_borrow_same_tree(
    reference_host, monkeypatch, custom_capability
):
    from tldw_chatbook.Chat.console_ordinary_tree import current_ordinary_tree
    from tldw_chatbook.Workspaces.change_review_consent import (
        ChangeReviewCapability,
        ChangeReviewConsentService,
        ChangeReviewState,
        RootReadinessState,
    )
    from tldw_chatbook.Workspaces.change_review_ownership import _current_snapshot

    h = reference_host
    monkeypatch.setenv("TLDW_CHANGE_REVIEW_ENABLED", "true")
    service = ChangeReviewConsentService(
        h.registry,
        **(
            {
                "capability_reader": lambda: ChangeReviewCapability(
                    ChangeReviewState.ENABLED
                )
            }
            if custom_capability
            else {}
        ),
        worker_count=1,
    )
    h.registry.set_change_review_enabled("references", True)
    h.app.change_review_consent_service = service
    h.registry.attach_change_review_consent_service(service)
    h.runtime.bind_change_review_consent_service(service)
    bridge = h.runtime.ensure_agent_bridge(
        store_factory=lambda: h.store,
        provider_gateway_factory=lambda: h.gateway,
    )
    assert bridge is not None and h.runtime.change_review_coordinator is not None
    h.controller._agent_bridge = bridge
    h.controller._agent_runtime_enabled = True
    h.controller._confirm_project_instruction_dispatch = lambda notice: "proceed"
    assert (
        await h.controller.submit_draft(
            "prepare change review", session_id=h.session.id
        )
    ).accepted
    await until(
        lambda: any(
            item.state is RootReadinessState.READY
            for item in service.status("references").roots
        )
    )
    coordinator = h.runtime.change_review_coordinator
    tracker = coordinator._tracker
    observations, models = [], []
    for method in ("populate_prepared_baseline", "finish_turn"):
        original = getattr(tracker, method)

        def observe(*args, _original=original, _method=method, **kwargs):
            source = _current_snapshot.get()
            observations.append(
                (_method, current_execution_owner(), source.ordinary_tree)
            )
            return _original(*args, **kwargs)

        monkeypatch.setattr(tracker, method, observe)
    original_model = h.gateway.stream_chat

    async def model(*args, **kwargs):
        models.append(current_ordinary_tree())
        async for item in original_model(*args, **kwargs):
            yield item

    h.gateway.stream_chat = model
    configuration = await h.controller.capture_turn_configuration_snapshot(h.session.id)
    if custom_capability:
        assert (
            configuration.change_review_capture_pending
            and not configuration.workspace_roots
        )
    else:
        assert configuration.workspace_roots, service.status("references")
    assert (
        await h.controller.submit_draft(
            "tracked change review",
            session_id=h.session.id,
            configuration=configuration,
        )
    ).accepted
    await until(lambda: coordinator.wait_idle(0))
    assert models and {row[0] for row in observations} == {
        "populate_prepared_baseline",
        "finish_turn",
    }
    assert all(
        owner is models[0].owner and tree is models[0]
        for _, owner, tree in observations
    )


async def test_mounted_authority_defers_custom_sources_until_ordinary_owner(
    snapshot_case, native_ordinary_host
):
    from tldw_chatbook.UI.Console_Modules.session import ConsoleSessionController
    from tldw_chatbook.UI.Console_Modules.turn_admission import (
        authority_inputs,
        capture_authority,
    )
    from tldw_chatbook.Workspaces.change_review_consent import (
        ChangeReviewCapability,
        ChangeReviewConsentService,
        ChangeReviewState,
    )

    snapshot_controls._loop_projection(snapshot_case)
    h = native_ordinary_host
    calls = []
    snapshot_case.local.manifest_provider = lambda: (
        calls.append("manifest") or {"tools": []}
    )
    consent = ChangeReviewConsentService(
        h.registry,
        capability_reader=lambda: (
            calls.append("consent")
            or ChangeReviewCapability(ChangeReviewState.DISABLED)
        ),
    )
    h.app.change_review_consent_service = consent
    h.registry.attach_change_review_consent_service(consent)
    h.runtime.bind_change_review_consent_service(consent)
    screen = ConsoleSessionController.__new__(ConsoleSessionController)
    screen.app_instance = h.app
    screen._current_chat_store_accessor = lambda: h.store
    screen._chat_store_accessor = lambda: h.store
    screen._provider_readiness_app_config_fn = dict
    screen._build_provider_selection_fn = lambda session_id: snapshot_case.selection
    screen._rag_source_types_accessor = list
    screen._rag_top_k_accessor = lambda: 4
    screen._scratch_snapshot_provider = lambda session_id: None
    try:
        with pytest.raises(
            RuntimeError, match="Console preparation source unavailable"
        ):
            capture_authority(screen, authority_inputs(screen, h.session.id))
        assert not calls, calls
    finally:
        consent.shutdown(timeout=1)


def _mounted_test_screen(h):
    from functools import partial
    from types import SimpleNamespace

    from tldw_chatbook.UI.Console_Modules.session import ConsoleSessionController
    from tldw_chatbook.UI.Console_Modules.wiring import _stock_console_scratch_snapshot

    h.controller._scratch_spaces = h.runtime._scratch_spaces
    owner = ConsoleSessionController.__new__(ConsoleSessionController)
    owner.app_instance = h.app
    owner._provider_readiness_app_config_fn = dict
    owner._build_provider_selection_fn = h.controller._provider_selection_for_session
    owner._current_chat_store_accessor = lambda: h.store
    owner._chat_store_accessor = lambda: h.store
    owner._rag_source_types_accessor = list
    owner._rag_top_k_accessor = lambda: 4
    screen = SimpleNamespace(
        _session=owner, app_instance=h.app, _console_runtime=lambda: h.runtime
    )
    owner._scratch_snapshot_provider = partial(_stock_console_scratch_snapshot, screen)
    screen._console_received_live_adapters = tuple(
        (owner, name, getattr(owner, name))
        for name in (
            "_provider_readiness_app_config_fn",
            "_build_provider_selection_fn",
            "_scratch_snapshot_provider",
            "_rag_source_types_accessor",
            "_rag_top_k_accessor",
        )
    )
    from tldw_chatbook.Chat.console_configuration_preparation import (
        standard_console_configuration_sources,
    )

    assert standard_console_configuration_sources(
        h.app, h.store, h.controller, session_id=h.session.id
    )
    assert h.runtime._scratch_spaces is h.controller._scratch_spaces
    return screen, owner


@pytest.mark.parametrize("replace_source", [False, True])
async def test_mounted_owned_precapture_reuses_original_configuration_and_source(
    ordinary_host, replace_source
):
    from tldw_chatbook.Chat.console_ordinary_tree import current_ordinary_tree
    from tldw_chatbook.UI.Console_Modules.wiring import _precapture_turn_authority
    from tldw_chatbook.Workspaces.change_review_consent import (
        ChangeReviewCapability,
        ChangeReviewConsentService,
        ChangeReviewState,
    )

    h = ordinary_host
    calls = []
    service = ChangeReviewConsentService(
        h.registry,
        capability_reader=lambda: (
            calls.append(current_ordinary_tree())
            or ChangeReviewCapability(ChangeReviewState.DISABLED)
        ),
    )
    h.app.change_review_consent_service = service
    h.registry.attach_change_review_consent_service(service)
    h.runtime.bind_change_review_consent_service(service)
    h.controller._confirm_project_instruction_dispatch = lambda notice: "proceed"
    h.store.set_session_draft(h.session.id, "original mounted draft")
    screen, owner = _mounted_test_screen(h)
    prepared = await _precapture_turn_authority(screen, h.session.id)
    assert not calls
    if replace_source:
        service._capability_reader = lambda: ChangeReviewCapability(
            ChangeReviewState.DISABLED
        )
        with prepared(), pytest.raises(RuntimeError, match="source changed"):
            owner._build_console_turn_execution_context(h.session.id)
        assert h.store.session_draft(h.session.id) == "original mounted draft"
        assert not h.gateway.payloads and not calls
        return
    with prepared():
        configuration = owner._build_console_turn_execution_context(h.session.id)
        assert (
            owner._build_console_turn_execution_context(h.session.id) is configuration
        )
        assert configuration.change_review_capture_pending
        result = await h.controller.submit_draft(
            "original mounted draft",
            session_id=h.session.id,
            configuration=configuration,
        )
    assert result.accepted and h.gateway.payloads
    assert calls and all(tree is not None and tree.footprint.opaque for tree in calls)


@pytest.fixture
def mounted_stock_mcp(snapshot_case, native_ordinary_host):
    import tldw_chatbook.MCP.server  # noqa: F401 - load the actual stock manifest
    from tldw_chatbook.MCP.local_control_service import _default_manifest_provider
    from tldw_chatbook.runtime_policy.enforcement import ServicePolicyEnforcer

    h = native_ordinary_host
    case = snapshot_case

    def unused_state_provider():
        raise AssertionError("the actual local override must own this policy decision")

    enforcer = ServicePolicyEnforcer(state_provider=unused_state_provider)
    case.local.manifest_provider = _default_manifest_provider
    case.local.policy_enforcer = h.app.service_policy_enforcer = enforcer
    screen, owner = _mounted_test_screen(h)
    return screen, owner, enforcer


async def test_mounted_stock_mcp_prepares_cold_sources_for_both_sessions(
    snapshot_case, native_ordinary_host, mounted_stock_mcp
):
    from tldw_chatbook.Chat.console_configuration_capture import (
        _capture_mcp_definition_selection,
    )
    from tldw_chatbook.UI.Console_Modules.wiring import _precapture_turn_authority

    h = native_ordinary_host
    case = snapshot_case
    screen, owner, _ = mounted_stock_mcp
    case.service._permission_store = None
    assert _capture_mcp_definition_selection(h.app).pending
    assert case.service._permission_store is None
    session_b = h.store.create_session(workspace_id=h.session.workspace_id)

    async def prepare(session_id):
        prepared = await _precapture_turn_authority(screen, session_id)
        with prepared():
            return owner._build_console_turn_execution_context(session_id)

    probe = snapshot_controls._MaximumProbe(case.source, case.permissions)
    with probe.installed():
        first, second = await asyncio.gather(
            prepare(h.session.id), prepare(session_b.id)
        )
    published = case.service._permission_store
    assert published is not None and published.path == case.permissions.path
    for configuration in (first, second):
        assert configuration.mcp_definition_complete
        assert not configuration.mcp_capture_pending
        assert "local:one::first" in configuration.mcp_definition_maximum
        assert len(configuration.mcp_definition_maximum) > 1
    assert probe.permission_calls
    assert all(
        permission is published and thread is not threading.current_thread()
        for permission, thread in probe.permission_calls
    )
    assert probe.read_threads and all(
        thread is not threading.current_thread() for thread in probe.read_threads
    )
    assert not probe.audit_threads


@pytest.mark.parametrize(
    "action", ["mcp.external_profiles.list.local", "mcp.inventory.list.local"]
)
async def test_mounted_stock_mcp_checks_live_deny_before_read(
    snapshot_case, native_ordinary_host, mounted_stock_mcp, monkeypatch, action
):
    from dataclasses import replace

    from tldw_chatbook.runtime_policy.registry import CAPABILITY_REGISTRY
    from tldw_chatbook.UI.Console_Modules.wiring import _precapture_turn_authority

    case = snapshot_case
    h = native_ordinary_host
    screen, owner, _ = mounted_stock_mcp
    case.service._permission_store = None
    monkeypatch.setitem(
        CAPABILITY_REGISTRY, action, replace(CAPABILITY_REGISTRY[action], enabled=False)
    )
    probe = snapshot_controls._MaximumProbe(case.source, case.permissions)
    with probe.installed():
        prepared = await _precapture_turn_authority(screen, h.session.id)
        with prepared():
            configuration = owner._build_console_turn_execution_context(h.session.id)
    assert not configuration.mcp_definition_maximum
    assert not configuration.mcp_definition_complete
    assert not configuration.mcp_capture_pending
    assert case.service._permission_store is None
    assert (
        not probe.permission_calls
        and not probe.read_threads
        and not probe.audit_threads
    )


@pytest.mark.parametrize(
    "change", ["enforcer", "engine", "registry", "permission", "cancel"]
)
async def test_mounted_stock_mcp_rechecks_sources_and_retires_its_original_worker(
    snapshot_case, native_ordinary_host, mounted_stock_mcp, monkeypatch, change
):
    import time

    from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired
    from tldw_chatbook.runtime_policy.enforcement import ServicePolicyEnforcer
    from tldw_chatbook.runtime_policy.engine import PolicyEngine
    from tldw_chatbook.runtime_policy.registry import CAPABILITY_REGISTRY
    from tldw_chatbook.UI.Console_Modules.wiring import _precapture_turn_authority

    case = snapshot_case
    h = native_ordinary_host
    screen, _, enforcer = mounted_stock_mcp
    probe = snapshot_controls._MaximumProbe(case.source, case.permissions, hold=True)
    with probe.installed():
        task = asyncio.create_task(_precapture_turn_authority(screen, h.session.id))
        try:
            await snapshot_controls.catalog_controls._worker_entered(probe, task)
            assert h.controller._preparation_reads and probe.leases
            if change == "cancel":
                case.service._maintenance_close_admission()
                task.cancel()
                await asyncio.sleep(0)
                assert not task.done()
                assert not await case.service._maintenance_drain(
                    time.monotonic() + 0.03
                )
                expected = asyncio.CancelledError
            else:
                if change == "enforcer":
                    replaced = ServicePolicyEnforcer(
                        state_provider=enforcer._state_provider
                    )
                    monkeypatch.setattr(h.app, "service_policy_enforcer", replaced)
                    monkeypatch.setattr(case.local, "policy_enforcer", replaced)
                elif change == "engine":
                    monkeypatch.setattr(
                        enforcer, "_engine", PolicyEngine(CAPABILITY_REGISTRY)
                    )
                elif change == "registry":
                    monkeypatch.setattr(
                        enforcer._engine, "_registry", dict(CAPABILITY_REGISTRY)
                    )
                else:
                    monkeypatch.setattr(
                        case.permissions,
                        "path",
                        case.permissions.path.with_name("wrong.json"),
                    )
                expected = RecoveryRequired
            probe.release.set()
            with pytest.raises(expected):
                await task
            assert not h.controller._preparation_reads
            assert not probe.audit_threads
            if change == "cancel":
                assert await case.service._maintenance_drain(time.monotonic() + 0.5)
        finally:
            await snapshot_controls.catalog_controls._settle(task, probe)
            if case.service._producer_lifetime.closed:
                case.service._maintenance_resume()


async def test_mounted_stock_mcp_witness_survives_later_canonical_log_publication(
    snapshot_case, native_ordinary_host, mounted_stock_mcp
):
    from tldw_chatbook.UI.Console_Modules.wiring import _precapture_turn_authority

    case = snapshot_case
    h = native_ordinary_host
    screen, owner, _ = mounted_stock_mcp
    prepared = await _precapture_turn_authority(screen, h.session.id)
    assert case.service._execution_log is None
    assert case.service.execution_log is case.service._execution_log
    with prepared():
        configuration = owner._build_console_turn_execution_context(h.session.id)
    assert configuration.mcp_definition_complete
    assert "local:one::first" in configuration.mcp_definition_maximum


async def test_mounted_stock_mcp_defers_downgrade_to_the_original_admitted_audit(
    snapshot_case, native_ordinary_host, mounted_stock_mcp
):
    from tldw_chatbook.UI.Console_Modules.wiring import _precapture_turn_authority

    case = snapshot_case
    h = native_ordinary_host
    h.app.app_config["console"] = {"agent_runtime": False}
    h.controller._agent_runtime_enabled = False
    screen, owner, _ = mounted_stock_mcp
    case.permissions.set_tool_state(
        "local:one", "first", "allow", definition_hash="0" * 64
    )
    prepared = await _precapture_turn_authority(screen, h.session.id)
    entry = case.permissions.get_tool_entry("local:one", "first", profile_id="default")
    assert not entry.get("config_changed")
    assert case.service._execution_log is None
    with prepared():
        configuration = owner._build_console_turn_execution_context(h.session.id)
        assert configuration.mcp_capture_pending
        result = await h.controller.submit_draft(
            "apply original downgrade",
            session_id=h.session.id,
            configuration=configuration,
        )
    assert result.accepted and h.gateway.payloads
    entry = case.permissions.get_tool_entry("local:one", "first", profile_id="default")
    assert entry["config_changed"] is True
    assert [
        row["tool_name"]
        for row in case.service.execution_log.read_recent()
        if row["decision"] == "downgraded"
    ] == ["first"]


async def test_mounted_stock_mcp_leaves_the_opaque_owners_cold_permission_slot(
    snapshot_case, native_ordinary_host, mounted_stock_mcp
):
    from tldw_chatbook.Agents.execution_capacity import WorkOrigin
    from tldw_chatbook.UI.Console_Modules.wiring import _precapture_turn_authority
    from tldw_chatbook.Workspaces.worktree_activity import WorktreeFootprint

    case = snapshot_case
    h = native_ordinary_host
    screen, owner, _ = mounted_stock_mcp
    case.service._permission_store = None
    activity = h.runtime.worktree_activity
    with activity.prelaunch(footprint=WorktreeFootprint(opaque=True)) as claim:
        assert claim is not None
        execution = h.runtime.execution_capacity.begin_execution(
            origin=WorkOrigin.MANUAL, conversation_id=h.session.id
        )
        claim.bind_owner(execution)
        try:
            prepared = await _precapture_turn_authority(screen, h.session.id)
            with prepared():
                configuration = owner._build_console_turn_execution_context(
                    h.session.id
                )
            assert configuration.mcp_capture_pending
            assert case.service._permission_store is None
            activity.validate_opaque_claim(claim, owner=execution)
        finally:
            execution.finish_root()
            claim.settle(durable=True)


async def test_mounted_owned_precapture_defers_original_custom_mcp(
    snapshot_case, native_ordinary_host
):
    from tldw_chatbook.Chat.console_ordinary_tree import current_ordinary_tree
    from tldw_chatbook.UI.Console_Modules.wiring import _precapture_turn_authority

    h = native_ordinary_host
    snapshot_controls._loop_projection(snapshot_case)
    observed = []
    snapshot_case.local.manifest_provider = lambda: (
        observed.append(current_ordinary_tree()) or {"tools": []}
    )
    h.controller._confirm_project_instruction_dispatch = lambda notice: "proceed"
    screen, owner = _mounted_test_screen(h)
    prepared = await _precapture_turn_authority(screen, h.session.id)
    assert not observed
    with prepared():
        configuration = owner._build_console_turn_execution_context(h.session.id)
        assert configuration.mcp_capture_pending
        result = await h.controller.submit_draft(
            "mounted custom MCP", session_id=h.session.id, configuration=configuration
        )
    assert result.accepted and h.gateway.payloads
    assert observed and all(
        tree is observed[0] and tree.footprint.opaque for tree in observed
    )


async def test_mounted_missing_original_runtime_refuses_before_callbacks(
    ordinary_host, monkeypatch
):
    from tldw_chatbook.UI.Console_Modules.wiring import _precapture_turn_authority
    from tldw_chatbook.Workspaces.change_review_consent import (
        ChangeReviewCapability,
        ChangeReviewConsentService,
        ChangeReviewState,
    )

    h = ordinary_host
    calls = []
    service = ChangeReviewConsentService(
        h.registry,
        capability_reader=lambda: (
            calls.append(True) or ChangeReviewCapability(ChangeReviewState.DISABLED)
        ),
    )
    h.app.change_review_consent_service = service
    h.registry.attach_change_review_consent_service(service)
    h.runtime.bind_change_review_consent_service(service)
    screen, _owner = _mounted_test_screen(h)
    h.store.set_session_draft(h.session.id, "original draft after source loss")
    monkeypatch.setattr(h.app, "console_runtime", None)
    with pytest.raises(RuntimeError, match="Console preparation source unavailable"):
        await _precapture_turn_authority(screen, h.session.id)
    assert not calls and not h.gateway.payloads
    assert h.store.session_draft(h.session.id) == "original draft after source loss"


async def test_mounted_queued_precursor_refuses_replaced_controller_without_eager_mcp(
    snapshot_case, native_ordinary_host, monkeypatch
):
    from tldw_chatbook.UI.Console_Modules.wiring import _precapture_turn_authority

    h = native_ordinary_host
    snapshot_controls._loop_projection(snapshot_case)
    calls = []
    snapshot_case.local.manifest_provider = lambda: calls.append(True) or {"tools": []}
    h.store.set_session_draft(h.session.id, "unchanged queued draft")
    before = h.controller.prompt_queue_registry.snapshot(h.session.id)
    screen, owner = _mounted_test_screen(h)
    prepared = await _precapture_turn_authority(screen, h.session.id)
    assert not calls
    with monkeypatch.context() as patch:
        patch.setattr(h.runtime, "_chat_controller", object())
        with prepared(), pytest.raises(RuntimeError, match="source changed"):
            owner._build_console_turn_execution_context(h.session.id)
    assert not calls and not h.gateway.payloads
    assert h.controller.prompt_queue_registry.snapshot(h.session.id) == before
    assert h.store.session_draft(h.session.id) == "unchanged queued draft"


async def test_wired_chatscreen_unqualified_cold_source_refuses(
    snapshot_case, monkeypatch
):
    from Tests.UI import app_factory
    from tldw_chatbook import config
    from tldw_chatbook.UI.Console_Modules.wiring import _precapture_turn_authority
    from tldw_chatbook.UI.Screens.chat_screen import ChatScreen

    monkeypatch.setattr(app_factory, "load_settings", config.load_settings)
    app = app_factory._build_test_app(
        config_overrides={"console": {"agent_runtime": True}}
    )
    screen = ChatScreen(app)
    runtime = app.console_runtime
    try:
        store = screen._ensure_console_chat_store()
        session = store.ensure_session()
        controller = screen._ensure_console_chat_controller()
        assert runtime._chat_store is store and runtime._chat_controller is controller
        from tldw_chatbook.Chat.console_configuration_preparation import (
            capture_console_received_configuration_preparation,
        )

        # TASK-41319: a test-patched data-dir getter no longer disqualifies
        # the cold source (ADR-356 rule 4); a trust factory the app did not
        # register does, before anything calls it.
        foreign = []
        vars(app.local_skills_service)["_trust_service_factory"] = (
            lambda: foreign.append(True)
        )
        diagnostic = capture_console_received_configuration_preparation(
            app, store, controller, session_id=session.id
        )
        assert diagnostic is None
        with pytest.raises(RuntimeError, match="source unavailable"):
            await _precapture_turn_authority(screen, session.id)
        assert not foreign
    finally:
        await runtime.dispose(timeout_seconds=3)


async def test_queue_pending_capture_without_original_witness_refuses_before_draft(
    snapshot_case, native_ordinary_host
):
    import contextvars

    h = native_ordinary_host
    snapshot_controls._loop_projection(snapshot_case)
    calls = []
    snapshot_case.local.manifest_provider = lambda: calls.append(True) or {"tools": []}
    h.store.set_session_draft(h.session.id, "original unqueued draft")
    configuration = await h.controller.capture_turn_configuration_snapshot(h.session.id)
    assert configuration.mcp_capture_pending and not calls
    before = h.controller.prompt_queue_registry.snapshot(h.session.id)
    context = contextvars.Context()
    task = context.run(
        asyncio.create_task,
        h.controller.queue_prompt(
            h.session.id,
            text="original unqueued draft",
            expected_revision=before.revision,
            configuration=configuration,
        ),
    )
    with pytest.raises(
        RuntimeError, match="Original queued capture source is unavailable"
    ):
        await task
    assert not calls and not h.gateway.payloads
    assert h.store.session_draft(h.session.id) == "original unqueued draft"
    assert h.controller.prompt_queue_registry.snapshot(h.session.id) == before


async def test_rag_only_no_index_native_library_provider_binds_and_guards_mutation():
    """TASK-41037 review: non-opaque RAG-only turn admits native LibraryRagToolProvider(None)."""
    from types import SimpleNamespace

    from tldw_chatbook.Agents.library_rag_tool_provider import (
        LibraryRagToolProvider,
        RAG_TOOL_NAME,
    )
    from tldw_chatbook.Agents.ordinary_tree import OrdinaryTurn
    from tldw_chatbook.Chat.console_library_policy import (
        ConsoleAssistantLibraryAccess,
    )
    from tldw_chatbook.Chat.console_ordinary_tree import _capture_library_maximum
    from tldw_chatbook.Chat.console_runtime import _NativeLibraryProviderFactory
    from tldw_chatbook.Library.local_library_tool_service import LocalLibraryToolService

    app = SimpleNamespace(library_rag_search_service=None)
    runtime = SimpleNamespace(_app=app)
    factory = _NativeLibraryProviderFactory(runtime)
    runtime._library_provider_factory = factory
    controller = SimpleNamespace(_library_provider_factory=factory)
    configuration = SimpleNamespace(
        library_policy_maximum=SimpleNamespace(
            assistant_access=ConsoleAssistantLibraryAccess.ALLOWED,
        ),
        tool_configuration={"direct_library_tools": False},
    )
    tree = object.__new__(OrdinaryTurn)
    tree.app = app
    tree.runtime = runtime
    tree.controller = controller
    tree.configuration = configuration
    tree.footprint = SimpleNamespace(opaque=False)
    tree.catalog_permits = lambda _source, _name: True
    tree.library_maximum = frozenset()
    tree.library_factory = None
    tree.library_services = {}
    tree.library_providers = {}
    tree.local_source_values = ()
    tree.raw_projection = None
    tree.check = lambda: None

    opaque = _capture_library_maximum(tree)
    assert opaque is False
    assert tree.library_maximum == frozenset({RAG_TOOL_NAME})

    provider = LibraryRagToolProvider(None)
    tree.bind_library_provider(provider, (RAG_TOOL_NAME,))
    tree.check_library_call(provider, RAG_TOOL_NAME)

    # Mutating _rag_service after bind must still fail closed.
    provider._rag_service = object()
    with pytest.raises(RuntimeError, match="ordinary Library dispatch source changed"):
        tree.check_library_call(provider, RAG_TOOL_NAME)

    # A provider with a live service must still fail closed on a non-opaque tree
    # (40dc6c053a gave the RAG backend a refusal of its own).
    with pytest.raises(RuntimeError, match="ordinary Library RAG backend changed"):
        tree.bind_library_provider(LibraryRagToolProvider(object()), (RAG_TOOL_NAME,))

    # So must any other provider type, even one wrapping a genuine Library service.
    impostor = SimpleNamespace(_service=object.__new__(LocalLibraryToolService))
    for other in (object(), impostor):
        with pytest.raises(
            RuntimeError, match="ordinary Library source outside bounded maximum"
        ):
            tree.bind_library_provider(other, (RAG_TOOL_NAME,))


@pytest.mark.parametrize(
    "replace_source,tools,native",
    [
        (None, ("fs_read", "watchlists_create_sources", "character_save"), True),
        ("spec", ("fs_read",), False),
        ("provider", ("fs_read",), False),
        ("handler", ("fs_read",), False),
        ("executor", ("fs_read",), False),
        ("effects", ("fs_read",), False),
        ("watchlists-service", ("watchlists_create_sources",), False),
        ("persona-service", ("character_save",), False),
        # A replaced service no reachable tool reads leaves the turn bounded.
        ("watchlists-service", ("fs_read",), True),
    ],
)
async def test_local_source_identities_decide_ordinary_opaque(
    monkeypatch, replace_source, tools, native
):
    """ADR-285: an unknown local factory/spec/handler/service is OPAQUE (TASK-45831)."""
    from inspect import getattr_static
    from types import MappingProxyType, SimpleNamespace

    from tldw_chatbook.Agents import local_tool_provider as local
    from tldw_chatbook.Character_Chat.local_character_persona_service import (
        LocalCharacterPersonaService,
    )
    from tldw_chatbook.Agents.ordinary_tree import capture_ordinary_local_sources
    from tldw_chatbook.Tools import workspace_tool_executor as executor
    from tldw_chatbook.Tools.watchlists_command_service import WatchlistsCommandService

    class CustomWatchlists(WatchlistsCommandService):
        pass

    class CustomPersonas(LocalCharacterPersonaService):
        pass

    def wrap(owner, name):
        original = getattr_static(owner, name)
        monkeypatch.setattr(owner, name, lambda *a, **k: original(*a, **k))

    app = SimpleNamespace(
        watchlists_command_service=WatchlistsCommandService.__new__(
            WatchlistsCommandService
        ),
        local_character_persona_service=LocalCharacterPersonaService.__new__(
            LocalCharacterPersonaService
        ),
    )
    if replace_source == "spec":
        wrap(local, "_default_specs")
    elif replace_source == "provider":
        monkeypatch.setattr(
            local, "LocalToolProvider", type("Custom", (local.LocalToolProvider,), {})
        )
    elif replace_source == "handler":
        wrap(local.LocalToolProvider, "invoke")
    elif replace_source == "executor":
        wrap(executor.WorkspaceToolExecutor, "execute")
    elif replace_source == "effects":
        monkeypatch.setattr(
            local,
            "_NATIVE_WORKTREE_EFFECTS",
            MappingProxyType({**local._NATIVE_WORKTREE_EFFECTS, "fs_read": "none"}),
        )
    elif replace_source == "watchlists-service":
        app.watchlists_command_service = CustomWatchlists.__new__(CustomWatchlists)
    elif replace_source == "persona-service":
        app.local_character_persona_service = CustomPersonas.__new__(CustomPersonas)
    tree = SimpleNamespace(
        app=app,
        local_maximum={name: local._ORDINARY_NATIVE_EFFECTS[name] for name in tools},
        local_source_values=(),
    )
    assert capture_ordinary_local_sources(tree) is native
    # Every source read is retained, so a change after capture refuses too.
    assert all(
        getattr_static(owner, name, None) is value
        for owner, name, value, _code in tree.local_source_values
    )


def _catalog_tree(rows):
    """An OrdinaryTurn with only what ``bind_catalog``'s skill branch reads."""
    from types import SimpleNamespace

    from tldw_chatbook.Agents.ordinary_tree import OrdinaryTurn

    tree = object.__new__(OrdinaryTurn)
    tree.check_local_sources = lambda: None
    tree.goal_catalog_permits = lambda _source, _name: True
    tree.local_providers = tree.builtin_providers = tree.library_providers = ()
    tree.other_maximum, tree.catalogs = {}, {}
    tree.session = SimpleNamespace(ephemeral=False)
    tree.configuration = SimpleNamespace(
        skill_context_maximum={"available_skills": list(rows)}
    )
    return tree


def _catalog_registry(*providers):
    from tldw_chatbook.Agents.tool_catalog import ToolCatalogRegistry

    catalog = ToolCatalogRegistry()
    for provider in providers:
        catalog.register_provider(provider)
    return catalog


async def test_catalog_check_admits_owned_skills_under_their_registered_name_only():
    """TASK-45929: an owned plugin skill is registered under its ``tool_name``.

    The catalog check admits exactly the captured rows, each under the name
    its provider registers, and still refuses a skill the capture never held.
    """
    from tldw_chatbook.Agents.tool_catalog import SkillToolProvider
    from tldw_chatbook.Plugins.skill_provider import PluginSkillProvider

    owned = {
        "name": "review-helper:review",
        "tool_name": "plugin_" + "a" * 56,
        "plugin_owned": True,
        "description": "Owned review",
        "disable_model_invocation": False,
    }
    local = {"name": "local-review", "description": "Local review"}
    tree = _catalog_tree([owned, local])
    captured = _catalog_registry(
        SkillToolProvider([local]), PluginSkillProvider([owned])
    )
    tree.bind_catalog(captured, (owned["tool_name"], local["name"]))
    assert set(tree.catalogs[captured]) == {owned["tool_name"], local["name"]}

    for widened in (
        {"name": "uncaptured", "description": "Not in the capture"},
        {"name": "review-helper:review", "description": "Owned display name"},
    ):
        with pytest.raises(RuntimeError, match="ordinary skill maximum widened"):
            tree.bind_catalog(
                _catalog_registry(SkillToolProvider([widened])), (widened["name"],)
            )


async def test_catalog_check_names_a_row_that_is_not_owned_by_its_name():
    """Only an owned row is offered under ``tool_name`` (``_eligible_skill_entries``).

    A row that is not plugin-owned is offered by ``SkillToolProvider`` under its
    ``name`` even when it carries a ``tool_name``; the check admits that name
    and refuses the ``tool_name``.
    """
    from tldw_chatbook.Agents.tool_catalog import SkillToolProvider

    local = {
        "name": "local-review",
        "tool_name": "plugin_" + "b" * 56,
        "description": "Local review",
    }
    tree = _catalog_tree([local])
    offered = _catalog_registry(SkillToolProvider([local]))
    tree.bind_catalog(offered, (local["name"],))
    assert set(tree.catalogs[offered]) == {local["name"]}
    alias = {"name": local["tool_name"], "description": "Its tool_name"}
    with pytest.raises(RuntimeError, match="ordinary skill maximum widened"):
        tree.bind_catalog(
            _catalog_registry(SkillToolProvider([alias])), (alias["name"],)
        )


async def _composed_mcp(profile, *tools):
    """A real stock ``MCPToolProvider`` composed over one local server."""
    from Tests.Agents.test_mcp_tool_provider import (
        FakeMCPService,
        _catalog_record,
        _tool_dict,
    )
    from tldw_chatbook.Agents.mcp_tool_provider import MCPToolProvider

    provider = MCPToolProvider(
        service=FakeMCPService(
            catalog_records=[_catalog_record(profile, [_tool_dict(*t) for t in tools])]
        ),
        main_loop=asyncio.get_running_loop(),
    )
    await provider.compose_catalog()
    return provider


def _mcp_catalog_tree(*captured, owned=()):
    """``bind_catalog``'s MCP branch, with ``captured`` as the turn's MCP maximum.

    The definitions and source rows are projected exactly as the capture
    projects them (``_project_definition_selection``). ``owned`` holds the
    captured plugin maximum's owned rows as ``(installation, revision,
    component)``.
    """
    from tldw_chatbook.MCP.console_snapshot import _project_definition_selection
    from tldw_chatbook.MCP.permission_store import EffectiveToolState
    from types import SimpleNamespace

    selection = _project_definition_selection(
        list(captured),
        {
            (tool.server_key, tool.name): EffectiveToolState(
                state="ask", origin="global_default"
            )
            for tool in captured
        },
        frozenset(),
        (),
    )
    tree = _catalog_tree(
        {
            "name": f"{installation}:{component}",
            "plugin_owned": True,
            "plugin_installation_id": installation,
            "plugin_revision": revision,
            "plugin_component_id": component,
        }
        for installation, revision, component in owned
    )
    tree.mcp_entries, tree.footprint = {}, SimpleNamespace(opaque=False)
    tree.configuration.mcp_definition_maximum = selection.definitions
    tree.mcp_source_maximum = {row[0]: row for row in selection.sources}
    return tree


async def test_mcp_catalog_check_refuses_a_stock_tool_outside_the_captured_maximum():
    """TASK-47116 AC #2, stock provider: each tool binds to its captured definition.

    A tool the capture never held, and one whose definition changed since the
    capture, are refused at bind; a definition swapped in after the bind is
    refused at dispatch.
    """
    from dataclasses import replace

    from tldw_chatbook.Agents.mcp_tool_provider import CollisionFilteredMCPProvider

    stock = await _composed_mcp(
        "srv", ("kept", "Kept."), ("extra", "Never captured."), ("edited", "Now.")
    )
    table = stock._entry_by_llm_name
    kept, edited = table["mcp__srv__kept"], table["mcp__srv__edited"]
    tree = _mcp_catalog_tree(kept[0], replace(edited[0], description="At capture."))
    view = CollisionFilteredMCPProvider(stock, frozenset(table))
    registry = _catalog_registry(view)

    tree.bind_catalog(registry, ("mcp__srv__kept",))
    tree.check_catalog_call(registry, "mcp__srv__kept", view)
    bound = tree.catalogs[registry]
    outcomes = {}
    for name in ("mcp__srv__extra", "mcp__srv__edited"):
        try:
            tree.bind_catalog(registry, (name,))
        except RuntimeError as refused:
            outcomes[name] = str(refused)
        else:
            outcomes[name] = "admitted"
    # Every outcome is recorded, so a control shows each input it changed.
    assert outcomes == {
        "mcp__srv__extra": "ordinary MCP maximum widened",
        "mcp__srv__edited": "ordinary MCP maximum widened",
    }
    assert tree.catalogs[registry] is bound
    table["mcp__srv__kept"] = (replace(kept[0], description="Edited later."), kept[1])
    with pytest.raises(RuntimeError, match="ordinary MCP definition source changed"):
        tree.check_catalog_call(registry, "mcp__srv__kept", view)


def _plugin_member(
    served, installation, component, *, names=None, cls=None, revision="revision-1"
):
    """A real-typed ``PluginMCPProvider`` holding what its ``compose_catalog`` builds.

    ``served`` is a composed stock provider over the plugin's own server. Each
    tool gets the reviewed mapping its definition has now (carrying the
    installation and revision, as ``local_control_service`` and
    ``host_references`` write it), and is
    offered under ``owned_mcp_tool_name`` unless ``names`` lists other names
    for its raw name.
    """
    from types import SimpleNamespace

    from tldw_chatbook.Agents.agent_models import ToolCatalogEntry
    from tldw_chatbook.MCP.permission_store import definition_hash
    from tldw_chatbook.Plugins.host_references import owned_mcp_tool_name
    from tldw_chatbook.Plugins.mcp_provider import PluginMCPProvider

    owned = object.__new__(cls or PluginMCPProvider)
    owned.snapshot = SimpleNamespace(
        installation_id=installation, revision_digest=revision
    )
    owned._tool_mappings, owned._entry_by_llm_name = {}, {}
    for tool, state in served._entry_by_llm_name.values():
        owned._tool_mappings[tool.tool_id] = {
            "installation_id": installation,
            "revision_digest": revision,
            "component_id": component,
            "target_reference": tool.tool_id,
            "definition_digest": definition_hash(tool.description, tool.input_schema),
        }
        derived = owned_mcp_tool_name(installation, component, tool.name)
        for name in (names or {}).get(tool.name, (derived,)):
            owned._entry_by_llm_name[name] = (tool, state)
    owned._catalog = [
        ToolCatalogEntry(
            id=name,
            name=name,
            one_line_description=tool.description,
            source="plugin_mcp",
        )
        for name, (tool, _state) in owned._entry_by_llm_name.items()
    ]
    return owned


def _group_registry(*members):
    """The composed ``MCPProviderGroup`` behind its collision view, registered."""
    from tldw_chatbook.Agents.mcp_tool_provider import CollisionFilteredMCPProvider
    from tldw_chatbook.Plugins.mcp_provider import MCPProviderGroup

    group = MCPProviderGroup(list(members))
    view = CollisionFilteredMCPProvider(group, frozenset(group.owners))
    return group, view, _catalog_registry(view)


def _outcomes(check, cases):
    """``{label: refusal text or "admitted"}``; a control shows every input it changed.

    Any other exception is recorded with its type: only a RuntimeError is a
    refusal the catalog registry reports (``tool_catalog.py``).
    """
    outcomes = {}
    for label, args in cases.items():
        try:
            check(*args)
        except RuntimeError as refused:
            outcomes[label] = str(refused)
        except Exception as error:  # noqa: BLE001 - recorded, then asserted
            outcomes[label] = f"{type(error).__name__}: {error}"
        else:
            outcomes[label] = "admitted"
    return outcomes


async def _plugin_group_case():
    """A stock member and two plugin members, with one plugin row captured."""
    from dataclasses import replace
    from types import SimpleNamespace

    from tldw_chatbook.Agents.agent_models import ToolCatalogEntry
    from tldw_chatbook.Agents.mcp_tool_provider import CollisionFilteredMCPProvider
    from tldw_chatbook.MCP.permission_store import definition_hash
    from tldw_chatbook.Plugins.host_references import owned_mcp_tool_name
    from tldw_chatbook.Plugins.mcp_provider import PluginMCPProvider

    stock = await _composed_mcp("srv", ("kept", "Kept."))
    served = await _composed_mcp(
        "plugin-srv",
        ("lookup", "Captured."),
        ("extra", "Never captured."),
        ("edited", "Now."),
        ("moved", "Moved."),
        ("reviewed", "Reviewed."),
    )
    foreign = await _composed_mcp("other-srv", ("search", "Another plugin."))
    tools = {
        tool.name: tool
        for provider in (stock, served, foreign)
        for tool, _state in provider._entry_by_llm_name.values()
    }
    name = lambda raw, installation="installation-1", component="mcp:shared": (
        owned_mcp_tool_name(installation, component, raw)
    )
    owned = _plugin_member(
        served,
        "installation-1",
        "mcp:shared",
        names={
            "lookup": (
                name("lookup"),
                name("lookup", "installation-2"),  # another plugin's name
                "mcp__plugin-srv__lookup",  # the captured stock alias
            )
        },
    )
    at_capture = replace(tools["edited"], description="At capture.")
    # The plugin reviewed the captured definition; its server now serves another.
    owned._tool_mappings[tools["edited"].tool_id]["definition_digest"] = (
        definition_hash(at_capture.description, at_capture.input_schema)
    )
    # The live definition is the captured one, but the plugin reviewed another.
    owned._tool_mappings[tools["reviewed"].tool_id]["definition_digest"] = "0" * 64
    other = _plugin_member(foreign, "installation-2", "mcp:other")
    # A stock tool offered under a name that is not its captured alias.
    stock._entry_by_llm_name["mcp__srv__alias"] = stock._entry_by_llm_name[
        "mcp__srv__kept"
    ]
    stock._catalog.append(
        ToolCatalogEntry(
            id="mcp__srv__alias",
            name="mcp__srv__alias",
            one_line_description="Kept.",
            source="mcp",
        )
    )
    group, view, registry = _group_registry(stock, owned, other)
    # The same member, but not one of its group's providers.
    outside, _view, outside_registry = _group_registry(
        _plugin_member(served, "installation-1", "mcp:shared")
    )
    outside.owners[name("lookup")] = _plugin_member(
        served, "installation-1", "mcp:shared"
    )

    # A plugin provider composed bare, not as a group member.
    bare = _plugin_member(served, "installation-1", "mcp:shared")
    bare_registry = _catalog_registry(
        CollisionFilteredMCPProvider(bare, frozenset(bare._entry_by_llm_name))
    )

    def lone(
        edit=lambda member, mapping: None,
        installation="installation-1",
        component="mcp:shared",
        **kwargs,
    ):
        """A plugin member, edited, alone in its own group, and its lookup name."""
        member = _plugin_member(served, installation, component, **kwargs)
        for mapping in member._tool_mappings.values():
            edit(member, mapping)
        return _group_registry(member)[2], name("lookup", installation, component)

    variants = {
        "plugin revision not the captured one": lone(revision="revision-2"),
        "plugin mapping from another installation": lone(
            lambda member, mapping: mapping.update(installation_id="installation-2")
        ),
        "plugin mapping from another revision": lone(
            lambda member, mapping: mapping.update(revision_digest="revision-0")
        ),
        "plugin member without a snapshot": lone(
            lambda member, mapping: vars(member).pop("snapshot", None)
        ),
        "plugin mapping without a component": lone(
            lambda member, mapping: mapping.pop("component_id")
        ),
        # Missing on both sides is still no match.
        "captured row and member both without a revision": lone(
            installation="installation-3", component="mcp:legacy", revision=None
        ),
    }

    class Subclassed(PluginMCPProvider):
        pass

    _group, _view, subclass_registry = _group_registry(
        _plugin_member(served, "installation-1", "mcp:shared", cls=Subclassed)
    )
    tree = _mcp_catalog_tree(
        tools["kept"],
        tools["lookup"],
        at_capture,
        tools["moved"],
        tools["reviewed"],
        tools["search"],
        owned=[
            ("installation-1", "revision-1", "mcp:shared"),
            ("installation-3", None, "mcp:legacy"),
        ],
    )
    # The capture's source row for one tool names another server.
    row = tree.mcp_source_maximum[tools["moved"].tool_id]
    tree.mcp_source_maximum[row[0]] = (row[0], "local:elsewhere", *row[2:])
    return SimpleNamespace(
        name=name,
        tools=tools,
        stock=stock,
        owned=owned,
        group=group,
        view=view,
        registry=registry,
        outside_registry=outside_registry,
        bare_registry=bare_registry,
        subclass_registry=subclass_registry,
        variants=variants,
        tree=tree,
    )


async def test_mcp_catalog_check_binds_a_plugin_tool_to_its_captured_identity():
    """TASK-47117: group-aware custody admits a plugin tool, and only that one.

    ADR-285's 2026-12-17 amendment: a plugin-owned entry matches the alias
    derived from captured identity (``owned_mcp_tool_name`` of a captured owned
    row's installation and component and the captured raw name). Each other
    input below fails exactly one check; ``stock tool under another alias``
    shows a stock member in a group still verifies as stock.
    """
    case = await _plugin_group_case()
    name, registry, tree = case.name, case.registry, case.tree
    cases = {
        "plugin tool": (registry, name("lookup")),
        "stock tool in the group": (registry, "mcp__srv__kept"),
        "stock tool under another alias": (registry, "mcp__srv__alias"),
        "plugin tool outside the captured MCP maximum": (registry, name("extra")),
        "plugin definition edited since the capture": (registry, name("edited")),
        "plugin source row not the captured one": (registry, name("moved")),
        "plugin component outside the captured plugin maximum": (
            registry,
            name("search", "installation-2", "mcp:other"),
        ),
        "plugin mapping not the captured definition": (registry, name("reviewed")),
        "plugin tool under another plugin's name": (
            registry,
            name("lookup", "installation-2"),
        ),
        "plugin tool under its stock alias": (registry, "mcp__plugin-srv__lookup"),
        "member outside group.providers": (case.outside_registry, name("lookup")),
        "plugin provider outside a group": (case.bare_registry, name("lookup")),
        "member of a PluginMCPProvider subclass": (
            case.subclass_registry,
            name("lookup"),
        ),
        **case.variants,
    }
    outcomes = _outcomes(
        lambda registry, tool: tree.bind_catalog(registry, (tool,)), cases
    )
    assert outcomes == {
        "plugin tool": "admitted",
        "stock tool in the group": "admitted",
        "stock tool under another alias": "ordinary MCP name source changed",
        "plugin tool outside the captured MCP maximum": "ordinary MCP maximum widened",
        "plugin definition edited since the capture": "ordinary MCP maximum widened",
        "plugin source row not the captured one": "ordinary MCP name source changed",
        "plugin component outside the captured plugin maximum": (
            "ordinary plugin MCP maximum widened"
        ),
        "plugin mapping not the captured definition": (
            "ordinary plugin MCP definition changed"
        ),
        "plugin tool under another plugin's name": "ordinary MCP name source changed",
        "plugin tool under its stock alias": "ordinary MCP name source changed",
        "member outside group.providers": "ordinary MCP maximum widened",
        "plugin provider outside a group": "ordinary MCP maximum widened",
        "member of a PluginMCPProvider subclass": "ordinary MCP maximum widened",
        # The captured owned row binds the revision; the mapping must agree.
        "plugin revision not the captured one": "ordinary plugin MCP maximum widened",
        "plugin mapping from another installation": (
            "ordinary plugin MCP maximum widened"
        ),
        "plugin mapping from another revision": "ordinary plugin MCP maximum widened",
        # Missing fields refuse as RuntimeError, the only error the
        # registry's bind turns into a refusal.
        "plugin member without a snapshot": "ordinary plugin MCP maximum widened",
        "plugin mapping without a component": "ordinary plugin MCP maximum widened",
        "captured row and member both without a revision": (
            "ordinary plugin MCP maximum widened"
        ),
    }

    # Both admitted tools bind together and dispatch to their own member.
    tree.bind_catalog(registry, (name("lookup"), "mcp__srv__kept"))
    assert set(tree.catalogs[registry]) == {name("lookup"), "mcp__srv__kept"}
    lookup = tree.mcp_entries[case.view, name("lookup")]
    assert lookup[0] is case.group and lookup[2] is case.owned
    assert lookup[5] is case.owned.snapshot
    assert lookup[6] is case.owned._tool_mappings[case.tools["lookup"].tool_id]
    assert tree.mcp_entries[case.view, "mcp__srv__kept"][2] is case.stock
    tree.check_catalog_call(registry, name("lookup"), case.view)
    tree.check_catalog_call(registry, "mcp__srv__kept", case.view)


async def test_mcp_catalog_check_refuses_a_plugin_source_swapped_after_the_bind():
    """TASK-47117: dispatch re-observes the same group, member, table, entry,
    snapshot and mapping objects that the bind retained, and re-checks the
    definition and the captured identity of what those objects now hold.
    """
    from dataclasses import replace
    from types import SimpleNamespace

    case = await _plugin_group_case()
    name, registry, tree, owned = case.name, case.registry, case.tree, case.owned
    inside, stock_name = name("lookup"), "mcp__srv__kept"
    tree.bind_catalog(registry, (inside, stock_name))
    tool, state = owned._entry_by_llm_name[inside]
    mapping = owned._tool_mappings[tool.tool_id]
    stock_tool = case.stock._entry_by_llm_name[stock_name][0]
    held_mapping = dict(mapping)
    descriptions = {item: item.description for item in (tool, stock_tool)}

    def edit_in_place(item):
        # A frozen HubTool cannot change, but the dispatch check must not rely on it.
        object.__setattr__(item, "description", "Edited in place.")

    swaps = {
        "unchanged": lambda: None,
        "stock unchanged": lambda: None,
        "stock definition edited in place": lambda: edit_in_place(stock_tool),
        "plugin definition edited in place": lambda: edit_in_place(tool),
        "mapping digest changed in place": lambda: mapping.update(
            definition_digest="0" * 64
        ),
        "mapping component changed in place": lambda: mapping.update(
            component_id="mcp:other"
        ),
        "entry": lambda: owned._entry_by_llm_name.__setitem__(
            inside, (replace(tool, description="Edited later."), state)
        ),
        "table": lambda: setattr(
            owned, "_entry_by_llm_name", dict(owned._entry_by_llm_name)
        ),
        "mapping": lambda: owned._tool_mappings.__setitem__(
            tool.tool_id, dict(mapping)
        ),
        "snapshot": lambda: setattr(
            owned, "snapshot", SimpleNamespace(installation_id="installation-1")
        ),
        "member": lambda: case.group.owners.__setitem__(inside, case.stock),
        "group": lambda: setattr(case.view, "_provider", _group_registry(owned)[0]),
    }
    originals = (
        dict(owned._entry_by_llm_name),
        owned._entry_by_llm_name,
        dict(owned._tool_mappings),
        owned.snapshot,
        dict(case.group.owners),
        case.view._provider,
    )

    def swapped(swap):
        swaps[swap]()
        try:
            tree.check_catalog_call(
                registry, stock_name if swap.startswith("stock") else inside, case.view
            )
        finally:
            table, held, mappings, snapshot, owners, group = originals
            for item, description in descriptions.items():
                object.__setattr__(item, "description", description)
            mapping.clear()
            mapping.update(held_mapping)
            held.clear()
            held.update(table)
            owned._entry_by_llm_name = held
            owned._tool_mappings.clear()
            owned._tool_mappings.update(mappings)
            owned.snapshot = snapshot
            case.group.owners.clear()
            case.group.owners.update(owners)
            case.view._provider = group

    outcomes = _outcomes(swapped, {swap: (swap,) for swap in swaps})
    changed = "ordinary MCP definition source changed"
    assert outcomes == {
        "unchanged": "admitted",
        "stock unchanged": "admitted",
        # The dispatch hash re-check, stock and plugin.
        "stock definition edited in place": changed,
        "plugin definition edited in place": changed,
        # The dispatch re-run of the captured-identity checks.
        "mapping digest changed in place": "ordinary plugin MCP definition changed",
        "mapping component changed in place": "ordinary plugin MCP maximum widened",
        "entry": changed,
        "table": changed,
        "mapping": changed,
        "snapshot": changed,
        "member": changed,
        "group": changed,
    }
    tree.check_catalog_call(registry, inside, case.view)  # each swap was undone
    tree.check_catalog_call(registry, stock_name, case.view)


@pytest.mark.parametrize("ceiling", ["absent", "falsy", "truthy"])
async def test_only_a_live_plugin_requirement_ceiling_makes_the_claim_opaque(
    ordinary_host, monkeypatch, ceiling
):
    """TASK-45929: plugin hook preparation borrows the turn's claim OPAQUE.

    It runs for a live ``_plugin_requirement_ceiling`` even with no owned row,
    so that ceiling alone makes the claim OPAQUE. A ceiling present but falsy
    (no captured snapshot has an unavailable hook) prepares nothing and must
    not widen the claim. The bounded prefill send is the baseline.
    """
    from dataclasses import replace
    from types import SimpleNamespace

    from Tests.Chat.test_console_skill_substitution import _RecordingGateway
    from tldw_chatbook.Chat import console_ordinary_tree as ordinary
    from tldw_chatbook.Plugins.service import _CapturedRequirementCeiling

    h = ordinary_host
    snapshot = SimpleNamespace(
        unavailable_hooks=("hook:guard",) if ceiling == "truthy" else ()
    )
    injected = _CapturedRequirementCeiling(0, "session", None, (("token", snapshot),))
    assert bool(injected) is (ceiling == "truthy")
    original, opaque = ordinary._capture_maximum, []

    def capture(tree, **kwargs):
        configuration = tree.configuration
        if ceiling != "absent":
            maximum = dict(configuration.skill_context_maximum)
            assert not any(
                row.get("plugin_owned") for row in maximum.get("available_skills", ())
            )
            maximum["_plugin_requirement_ceiling"] = injected
            tree.configuration = replace(configuration, skill_context_maximum=maximum)
        try:
            footprint = original(tree, **kwargs)
        finally:
            tree.configuration = configuration
        opaque.append(footprint.opaque)
        return footprint

    monkeypatch.setattr(ordinary, "_capture_maximum", capture)

    class Gateway(_RecordingGateway):
        async def stream_chat(self, resolution, messages, **kwargs):
            self.payloads.append(messages)
            yield "bounded reply"

    gateway = Gateway()
    h.controller.provider_gateway = gateway
    h.bridge._gateway = gateway
    h.store.set_session_one_shot_prefill(h.session.id, "Start")
    result = await h.controller.submit_draft("ceiling send", session_id=h.session.id)
    assert result.accepted
    assert opaque == [ceiling == "truthy"]


async def test_armed_raw_shell_with_background_tools_passes_ordinary_tree_admission(
    ordinary_host,
):
    """Armed raw_shell with background tools enabled must not widen ordinary_tree."""
    from Tests.Chat.test_console_skill_substitution import _RecordingGateway
    from tldw_chatbook.Chat.console_raw_cli import RawCliRuntime
    from tldw_chatbook.MCP.permission_store import MCPPermissionStore
    from tldw_chatbook.MCP.unified_control_plane_service import (
        UnifiedMCPControlPlaneService,
    )

    h = ordinary_host
    runtime = RawCliRuntime(lambda: True)
    assert runtime.arm().armed is True
    h.app.raw_cli_runtime = runtime
    h.app.app_config = {
        "console": {"local_tools_enabled": True, "raw_cli_permitted": True},
        "tools": {"raw_shell": {"background_processes_enabled": True}},
    }
    perm_store = MCPPermissionStore(h.tmp_path / "mcp_permissions.json")
    service = UnifiedMCPControlPlaneService(
        target_store=None,
        context_store=None,
        local_service=None,
        server_service=None,
    )
    service._permission_store = perm_store
    h.app.unified_mcp_service = service
    h.controller._confirm_project_instruction_dispatch = lambda notice: "proceed"

    from tldw_chatbook.Chat.console_ordinary_tree import current_ordinary_tree

    observed_trees = []

    class Gateway(_RecordingGateway):
        async def stream_chat(self, resolution, messages, **kwargs):
            observed_trees.append(current_ordinary_tree())
            self.payloads.append(messages)
            yield "shell reply"

    gateway = Gateway()
    h.controller.provider_gateway = gateway
    h.bridge._gateway = gateway
    result = await h.controller.submit_draft(
        "hello with armed raw shell",
        session_id=h.session.id,
    )
    assert result.accepted, result
    await until(lambda: not h.runtime.execution_capacity.snapshot().executions)
    assert len(gateway.payloads) == 1
    assert observed_trees and observed_trees[0] is not None
    assert observed_trees[0].footprint.opaque is True
    assert observed_trees[0].raw_projection is not None
    assert observed_trees[0].raw_projection[1] is True
    assert observed_trees[0].other_maximum.get("raw_shell") == frozenset(
        {"shell_exec", "shell_start", "shell_poll", "shell_stop"}
    )
    assert any(
        {"shell_exec", "shell_start", "shell_poll", "shell_stop"} <= set(records)
        for records in observed_trees[0].catalogs.values()
    ), observed_trees[0].catalogs
    runs = h.database.list_runs(h.session.persisted_conversation_id)
    assert runs and runs[0]["status"] == "done", runs
