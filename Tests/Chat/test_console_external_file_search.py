"""Exercise search and match reading through the originating Console turn."""

import asyncio
import re
from types import SimpleNamespace

import pytest

from Tests.Agents.test_agent_service import fence
from Tests.Chat.test_console_ordinary_tree import (
    catalog_store as catalog_store,  # noqa: PLC0414 - expose fixture
    local_root as local_root,  # noqa: PLC0414 - expose fixture
    mcp_sources as mcp_sources,  # noqa: PLC0414 - expose fixture
    native_ordinary_host as native_ordinary_host,  # noqa: PLC0414 - expose fixture
    snapshot_case as snapshot_case,  # noqa: PLC0414 - expose fixture
)
from Tests.Chat.test_console_skill_substitution import _RecordingGateway
from tldw_chatbook.Chat.console_external_file_access import FolderAccessDecision
from tldw_chatbook.Chat.console_project_instructions import (
    ProjectInstructionControlState,
)
from tldw_chatbook.Tools.external_file_scan import external_file_worker_available

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.bootstrap_profile,
    pytest.mark.skipif(
        not external_file_worker_available(), reason="requires native file handles"
    ),
]


@pytest.mark.parametrize(
    ("read_off", "exclude_during_search", "quoted"),
    [
        (None, False, False),
        ("profile", False, False),
        ("chat", False, False),
        (None, True, False),
        (None, False, True),
    ],
)
async def test_search_then_read_reuses_the_same_console_approval(
    native_ordinary_host, read_off, exclude_during_search, quoted, monkeypatch
):
    from tldw_chatbook.Chat.console_external_file_search import (
        current_external_file_route,
    )

    host = native_ordinary_host
    finalize = host.controller._finalize_agent_reply
    terminal_routes = []

    async def record_terminal_route(*args, **kwargs):
        terminal_routes.append(current_external_file_route(host.controller))
        return await finalize(*args, **kwargs)

    monkeypatch.setattr(host.controller, "_finalize_agent_reply", record_terminal_route)
    home = host.root / "approved-incoming"
    other = host.root / "approved-outgoing"
    home.mkdir()
    other.mkdir()
    (home / "supplier-notes.txt").write_text(
        "day 1\nsupplier renewal\nfollow-up Thursday\n", encoding="utf-8"
    )
    (other / "sport.txt").write_text("nothing related", encoding="utf-8")
    workspace = host.registry.create_workspace(
        workspace_id="no-pinned-folders", name="Search workspace"
    )
    if exclude_during_search:
        from tldw_chatbook.Chat import console_external_file_search

        binding = host.registry.add_folder_binding(workspace.workspace_id, home)
        real_scan = console_external_file_search.scan_external_files

        def exclude_before_second_root(directory, **kwargs):
            if directory.canonical_root == other.resolve():
                host.registry.add_binding_exclusion(
                    workspace.workspace_id, binding.binding_id, "supplier-notes.txt"
                )
            return real_scan(directory, **kwargs)

        monkeypatch.setattr(
            console_external_file_search,
            "scan_external_files",
            exclude_before_second_root,
        )
    session = host.store.create_session(
        workspace_id=workspace.workspace_id,
        project_instruction_state=ProjectInstructionControlState.legacy_disabled(),
    )
    host.store.switch_session(session.id)
    approvals = []
    host.app.call_from_thread = lambda callback, *args: callback(*args)
    interrupt = host.controller._interrupt_host

    def show(approval):
        if approval is None or not approval.get("folder_access"):
            return
        request_id = approval["round_id"]
        token, review = interrupt.claim_folder_access_presentation(request_id)
        review = interrupt.stage_folder_selection(
            request_id, token, (home, other), expected_revision=review.revision
        )
        approvals.append(review)
        assert interrupt.resolve_folder_access(
            FolderAccessDecision(
                request_id, review.attempt_id, review.revision, "allow_search"
            ),
            presentation_token=token,
        )

    def show_decision(projection):
        show(dict(projection.payload) if projection is not None else None)
        return projection is not None

    host.controller.set_pending_decision = show_decision
    interrupt.set_view_visible(True)
    host.controller.mcp_approval_timeout_seconds = lambda: 5.0

    class Gateway(_RecordingGateway):
        async def stream_chat(self, resolution, messages, **kwargs):
            self.payloads.append(messages)
            if len(self.payloads) == 1:
                yield fence(
                    "load_tools",
                    {
                        "ids": [
                            "local:search_external_files",
                            "local:read_external_match",
                        ]
                    },
                )
            elif len(self.payloads) == 2:
                query = '"supplier renewal"' if quoted else "supplier renewal"
                yield fence("search_external_files", {"query": query})
            elif len(self.payloads) == 3:
                if exclude_during_search:
                    yield "Finished after the search"
                else:
                    query = "supplier renewal" if quoted else "follow-up"
                    yield fence("search_external_files", {"query": query})
            elif len(self.payloads) == 4:
                text = str(messages)
                found = re.search(r'"match_id"\s*:\s*"([0-9a-f]+)"', text)
                if found:
                    if read_off == "profile":
                        host.app.unified_mcp_service.set_tool_state(
                            "local:__local__", "fs_read", "deny"
                        )
                    elif read_off == "chat":
                        from tldw_chatbook.Chat.console_tool_overrides import with_tool_toggled

                        host.store.set_tool_overrides(
                            session.id,
                            with_tool_toggled(
                                session.tool_overrides, "local:fs_read", disabled=True
                            ),
                        )
                    yield fence("read_external_match", {"match_id": found[1]})
                else:
                    yield "Missing match"
            else:
                yield "Reviewed supplier notes"

    gateway = Gateway()
    host.controller.provider_gateway = gateway
    host.bridge._gateway = gateway
    task = asyncio.create_task(
        host.controller.submit_draft(
            "Find and read the supplier notes", session_id=session.id
        )
    )
    host.tasks.append(task)
    assert (await asyncio.wait_for(task, 30)).accepted
    assert len(approvals) == 1, [
        str(row.get("content"))[:512]
        for messages in gateway.payloads
        for row in messages
        if row.get("role") not in {"system", "assistant"}
    ][-12:]
    assert approvals[0].paths == (home.resolve(), other.resolve())
    assert "folder picker" in str(gateway.payloads[0])
    loaded_prompt = str(gateway.payloads[1])
    assert "opens the folder picker" in loaded_prompt
    assert "quotation marks" in loaded_prompt
    assert "only when the user asks to expand" in loaded_prompt
    (terminal_route,) = terminal_routes
    if exclude_during_search:
        assert terminal_route is None
        assert "supplier-notes.txt" not in str(gateway.payloads[-1])
        assert "Workspace exclusions changed" in str(gateway.payloads[-1])
        return
    assert terminal_route.evidence_route.display == approvals[0].destination
    assert host.registry.list_folder_bindings(workspace.workspace_id) == ()
    search_result = gateway.payloads[2][-1]["content"]
    assert "already selected and approved" in search_result
    if quoted:
        assert '"matches": []' in search_result
        assert "retry without" in search_result
        assert "supplier-notes.txt" not in search_result
    else:
        assert "supplier-notes.txt" in search_result
        assert "follow-up Thursday" in str(gateway.payloads[-1])
    follow_up = gateway.payloads[3][-1]["content"]
    assert "supplier-notes.txt" in follow_up
    assert "read_external_match" in follow_up
    assert "retry without" not in follow_up
    if read_off:
        assert "fs_read is Off" in str(gateway.payloads[-1])
        assert "day 1" not in str(gateway.payloads[-1])
    else:
        assert "day 1" in str(gateway.payloads[-1])


async def test_abandon_search_revokes_the_pending_folder_review(
    native_ordinary_host, monkeypatch,
):
    from threading import Event

    host = native_ordinary_host
    folder = host.root / "outside"
    folder.mkdir()
    workspace = host.registry.create_workspace(
        workspace_id="abandoned-search", name="Abandoned search"
    )
    session = host.store.create_session(
        workspace_id=workspace.workspace_id,
        project_instruction_state=ProjectInstructionControlState.legacy_disabled(),
    )
    host.store.switch_session(session.id)
    host.app.call_from_thread = lambda callback, *args: callback(*args)
    host.controller.mcp_approval_timeout_seconds = lambda: 10.0
    interrupt = host.controller._interrupt_host
    pending = []
    post_abandon = []
    retired = Event()
    request_folder_access = interrupt.request_folder_access

    def observe_review_return(request):
        try:
            return request_folder_access(request)
        finally:
            retired.set()

    monkeypatch.setattr(interrupt, "request_folder_access", observe_review_return)

    def show(projection):
        if (
            projection is not None
            and projection.payload.get("folder_access")
            and not pending
        ):
            request_id = projection.payload["round_id"]
            token, review = interrupt.claim_folder_access_presentation(request_id)
            review = interrupt.stage_folder_selection(
                request_id, token, (folder,), expected_revision=review.revision
            )
            pending.append((token, review))
            assert host.controller.abandon_active_tool_call() == "search_external_files"
            # Submit immediately, before the tool waiter can observe Abandon.
            post_abandon.append(
                interrupt.resolve_folder_access(
                    FolderAccessDecision(
                        review.request_id, review.attempt_id, review.revision, "allow_search"
                    ),
                    presentation_token=token,
                )
            )
        return projection is not None

    host.controller.set_pending_decision = show
    interrupt.set_view_visible(True)

    class Gateway(_RecordingGateway):
        async def stream_chat(self, resolution, messages, **kwargs):
            self.payloads.append(messages)
            if len(self.payloads) == 1:
                yield fence("load_tools", {"ids": ["local:search_external_files"]})
            elif len(self.payloads) == 2:
                yield fence("search_external_files", {"query": "fixture"})
            else:
                assert "tool call cancelled: search_external_files" in str(messages)
                token, review = pending[0]
                post_abandon.append(
                    interrupt.resolve_folder_access(
                        FolderAccessDecision(
                            review.request_id,
                            review.attempt_id,
                            review.revision,
                            "allow_search",
                        ),
                        presentation_token=token,
                    )
                )
                yield "Done"

    gateway = Gateway()
    host.controller.provider_gateway = gateway
    host.bridge._gateway = gateway
    task = asyncio.create_task(
        host.controller.submit_draft("Find a fixture", session_id=session.id)
    )
    host.tasks.append(task)
    assert (await asyncio.wait_for(task, 30)).accepted
    assert post_abandon == [False, False]
    assert await asyncio.to_thread(retired.wait, 5)
    assert not interrupt.registries["approval"]


@pytest.mark.parametrize("deny_expansion", [False, True])
async def test_new_destination_requires_fresh_scope_without_resetting_denial(
    tmp_path, deny_expansion,
):
    from threading import Event

    from tldw_chatbook.Chat.console_external_file_access import review_directory
    from tldw_chatbook.Chat.console_external_file_search import ConsoleExternalFiles

    workspace = SimpleNamespace(workspace_id="w", name="Workspace", archived=False)
    tree = SimpleNamespace(
        controller=SimpleNamespace(
            _bind_round_cancel_signal=lambda _: Event(), _bind_visit_cancel_signal=Event
        ),
        session=SimpleNamespace(id="s"),
        owner=SimpleNamespace(execution_id="turn"),
        workspace=workspace.workspace_id,
        sealed=False,
        runtime=SimpleNamespace(_disposed=False),
        check=lambda: None,
    )
    files = ConsoleExternalFiles(tree, SimpleNamespace(get_workspace=lambda _: workspace), None, None)
    first = SimpleNamespace(execution_key="openai", model="one", base_url="https://one.example/v1")
    fallback = SimpleNamespace(execution_key="openai", model="two", base_url="https://two.example/v1")
    files.route.before_send(first, primary=True)
    files._prepare_access()
    first_scope = files.access
    assert first_scope._open_review(None)
    assert first_scope._close_review(
        FolderAccessDecision("one", "turn", 0, "allow_search"),
        (review_directory(tmp_path),),
        frozenset(),
        None,
    )
    if deny_expansion:
        assert first_scope._open_review(None)
        assert first_scope._close_review(
            FolderAccessDecision("expansion", "turn", 0, "deny"), (), frozenset(), None
        )

    # A retry at the same destination preserves the grant. A route change
    # retires it even when the model returns to the first destination.
    assert files.route.evidence_route is None
    files.route.before_send(first, primary=True)
    assert first_scope.grant is not None
    files.route.before_send(fallback, primary=True)
    files.route.before_send(first, primary=True)
    assert first_scope.grant is None

    files.route.before_send(fallback, primary=True)
    assert files._prepare_access() is workspace
    assert files.access.route.model == "two"
    assert files.access.grant is None
    assert files.access.can_request_search is not deny_expansion

    files.route.before_send(first, primary=True)
    assert first_scope.grant is None


async def test_reviewed_huggingface_router_uses_the_dispatched_chat_path():
    from tldw_chatbook.Chat.console_external_file_search import ScopedProviderRoute
    from tldw_chatbook.Chat.console_provider_gateway import (
        ConsoleProviderGateway,
        ConsoleProviderSelection,
    )
    from tldw_chatbook.Utils.sensitive_llm_logging import (
        check_scoped_provider_url,
        scoped_provider_transport,
    )

    gateway = ConsoleProviderGateway(
        config_provider=lambda: {
            "api_settings": {"huggingface": {
                "api_key": "fixture", "model": "org/model", "use_router_url_format": True,
            }}
        },
        environ={},
    )
    resolution = await gateway.resolve_for_send(
        ConsoleProviderSelection(provider="huggingface", explicit_model="org/model")
    )
    assert resolution.ready
    route = ScopedProviderRoute()
    route.before_send(resolution, primary=True)
    route.mark_evidence()
    adapter_url = "https://router.huggingface.co/v1/chat/completions"
    with scoped_provider_transport(route.evidence_route.endpoint):
        assert check_scoped_provider_url(adapter_url)


async def test_scoped_evidence_stays_with_the_approved_route():
    from tldw_chatbook.Chat.console_agent_bridge import _StreamingModelAdapter
    from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
    from tldw_chatbook.Chat.console_external_file_search import (
        ExternalDeliveryRefused,
        ScopedProviderRoute,
    )
    from tldw_chatbook.Chat.console_provider_gateway import ConsoleProviderResolution

    approved = ConsoleProviderResolution(
        provider="llama_cpp",
        base_url="https://provider.example/api/v1",
        model="fixture-model",
        ready=True,
        execution_key="llama_cpp",
    )
    store = ConsoleChatStore()
    session = store.ensure_session()
    assistant = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content=""
    )
    gateway = _RecordingGateway()
    adapter = _StreamingModelAdapter(
        store=store,
        provider_gateway=gateway,
        resolution=approved,
        assistant_message_id=assistant.id,
        should_cancel=lambda: False,
        loop=asyncio.get_running_loop(),
        native_tools=False,
    )
    route = ScopedProviderRoute()
    adapter._external_files = SimpleNamespace(route=route)
    await asyncio.to_thread(
        adapter.chat_call, messages_payload=[{"role": "user", "content": "search"}]
    )
    route.mark_evidence()
    evidence = [{"role": "user", "content": "approved fixture evidence"}]
    with pytest.raises(ExternalDeliveryRefused, match="destination changed"):
        await asyncio.to_thread(
            adapter.chat_call,
            messages_payload=evidence,
            api_base_url="https://provider.example/other/v1",
        )
    assert len(gateway.payloads) == 1
    await asyncio.to_thread(adapter.chat_call, messages_payload=evidence)
    assert len(gateway.payloads) == 2
    assert "approved fixture evidence" in str(gateway.payloads[1])


async def test_external_evidence_is_omitted_from_hook_arguments_and_results():
    from Tests.Agents.test_agent_runtime import make_deps
    from tldw_chatbook.Agents.agent_models import (
        AgentConfig,
        ModelTurn,
        ToolCall,
        ToolResult,
        ToolSchema,
    )
    from tldw_chatbook.Agents.agent_runtime import run_agent_loop

    name = "search_external_files"
    evidence = "supplier-excerpt-private-fixture"
    calls = [
        ToolCall(
            name=name,
            args={"query": f"private-fixture-{number}"},
            call_id=f"fixture-{number}",
        )
        for number in range(3)
    ]
    schema = ToolSchema(
        id=f"local:{name}", name=name, description="Fixture search", parameters={}
    )
    hook, records = [], []
    deps = make_deps(
        [
            *(
                ModelTurn(text=fence(name, call.args), tool_calls=[call])
                for call in calls
            ),
            ModelTurn(text="done"),
        ],
        invoke=lambda _call: ToolResult(ok=True, content=evidence),
    )
    deps.post_tool_call = lambda *payload: hook.append(payload)
    deps.on_record = lambda kind, payload: records.append((kind, payload))
    run_agent_loop(
        AgentConfig(model="m", system_prompt="s", allowed_tools=(name,)),
        [{"role": "user", "content": "Search the supplier folder"}],
        [schema],
        deps,
    )
    assert hook == [
        (name, call.call_id, {}, "External folder operation completed", True)
        for call in calls
    ]
    assert "private-fixture" not in repr(records)


async def test_external_pre_tool_hook_gets_metadata_and_can_refuse():
    import sys

    from Tests.Agents.test_run_hooks import _engine
    from tldw_chatbook.Agents.agent_models import ToolCall
    from tldw_chatbook.Agents.run_hooks import HookSpec

    code = (
        "import json, sys; data = json.load(sys.stdin)['data']; "
        "assert data == {'tool_name': 'propose_workspace_folder', 'tool_args': {}}; "
        "print(json.dumps({'decision': 'deny', 'reason': 'metadata checked'}))"
    )
    engine = _engine(HookSpec("PreToolUse", (sys.executable, "-c", code)))
    call = ToolCall(
        "propose_workspace_folder",
        {"path": "/fixture-only", "reason": "fixture"},
        call_id="fixture-call",
    )

    def unexpected_dispatch(calls, run_id):
        pytest.fail("the denied tool reached the next review")

    try:
        review = engine.wrap_review(unexpected_dispatch, session_id="fixture-session")
        assert review([call], "fixture-run") == {
            "fixture-call": "hook: metadata checked"
        }
    finally:
        engine.close()


async def test_scoped_transport_pins_shipped_base_and_refuses_redirect(monkeypatch):
    import requests

    from tldw_chatbook.Chat.console_provider_endpoints import builtin_provider_endpoint
    from tldw_chatbook.Chat.console_provider_gateway import (
        ConsoleProviderGateway,
        ConsoleProviderResolution,
    )
    from tldw_chatbook.Utils.egress import DefaultTimeoutSession
    from tldw_chatbook.Utils.sensitive_llm_logging import (
        ScopedProviderTransportError,
        scoped_provider_transport,
    )

    base = builtin_provider_endpoint("openai")
    resolution = ConsoleProviderResolution(
        provider="openai",
        base_url=base,
        model="fixture-model",
        ready=True,
        execution_key="openai",
    )
    requests_seen = []

    def redirected(_session, method, url, *args, **kwargs):
        requests_seen.append((method, url, kwargs.get("allow_redirects")))
        response = requests.Response()
        response.status_code = 307
        response.headers["Location"] = "https://another-provider.invalid/v1"
        response._content = b""
        response._content_consumed = True
        return response

    monkeypatch.setattr(requests.Session, "request", redirected)
    messages = [{"role": "user", "content": "fixture evidence"}]
    with (
        scoped_provider_transport(base),
        DefaultTimeoutSession(default_timeout=1) as session,
    ):
        gateway = ConsoleProviderGateway()
        request = gateway.prepare_chat_request(resolution, messages)
        kwargs = gateway._chat_api_kwargs_from_prepared(resolution, request)
        assert kwargs["api_base_url"] == base
        approved_url = base.rstrip("/") + "/chat/completions"
        with pytest.raises(ScopedProviderTransportError, match="redirect"):
            session.post(approved_url, json=messages)
        with pytest.raises(ScopedProviderTransportError, match="destination changed"):
            session.post(
                "https://api.openai.com/other/v1/chat/completions", json=messages
            )
    assert requests_seen == [("POST", approved_url, False)]
