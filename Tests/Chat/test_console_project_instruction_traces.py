"""Project context must not replace the saved owner of a captured Console send."""

from __future__ import annotations

import base64
import json
import random
from contextlib import AsyncExitStack, asynccontextmanager, closing, nullcontext
from dataclasses import replace
from types import SimpleNamespace

import httpx
import pytest

from Tests.agent_runs_owner import owned_agent_runs_db
from Tests.Chat.conftest import (
    console_test_database_owners,
    open_console_test_agent_runs,
)
from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
from tldw_chatbook.Chat.console_agent_bridge import ConsoleAgentBridge
from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
from tldw_chatbook.Chat.console_scratch_space import ConsoleScratchSpaceManager
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
from tldw_chatbook.Chat.console_dispatch_checkpoint import (
    ConsoleEgressClass,
    ConsoleResolvedDestination,
)
from tldw_chatbook.Chat.console_provider_gateway import (
    ConsoleProviderGateway,
    ConsoleProviderResolution,
)
from tldw_chatbook.Chat.console_session_settings import ConsoleSessionSettings
from tldw_chatbook.Chat.console_trace_native_reader import ConsoleTraceNativeReader
from tldw_chatbook.Chat.console_trace_runtime import ConsoleTraceBoundaryFactory
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.DB.Workspace_DB import WorkspaceDB
from tldw_chatbook.Workspaces import LocalWorkspaceRegistryService
from tldw_chatbook.Workspaces.models import WorkspaceRuntimeBinding
from Tests.Chat.console_controller_factory import bind_app

# The Console bridge reads the tool gates through config, which keeps the
# collection-time profile only (TASK-41508; RecoveryRequired otherwise).
pytestmark = pytest.mark.bootstrap_profile

GUIDANCE = "PROJECT_TRACE_GUIDANCE_31976: run the project tests."
CREDENTIAL = "sk-" + "a" * 48
CONTACT = "elise@example.test"
RUNTIME_CREDENTIAL = "local-provider-password-31976"


@asynccontextmanager
async def _project_console(
    tmp_path,
    monkeypatch,
    *,
    source_name="AGENTS.md",
    capture_enabled=True,
    pii_redaction_enabled=False,
    response_mode="complete",
    tools=False,
    nested_tools=False,
    discover_tools=False,
    cold_after_request=None,
    tool_prefix="",
    first_failure=None,
    failures=1,
    hosted=False,
    structured_thinking=False,
    retire_agent_runs=False,
):
    """Use real new-session/workspace defaults; replace only provider HTTP.

    Guarded callers opt in to retiring the explicit execution owner here.
    Other callers can deliberately leave a pending dispatch for their own
    shutdown controls.
    """
    with (
        closing(CharactersRAGDB(tmp_path / "chat.sqlite", "project-trace")) as db,
        (
            nullcontext()
            if retire_agent_runs
            else closing(
                owned_agent_runs_db(tmp_path / "runs.sqlite", client_id="project-trace")
            )
        ) as runs,
        closing(
            WorkspaceDB(tmp_path / "workspaces.sqlite", client_id="project-trace")
        ) as workspace_db,
    ):
        root = tmp_path / "project"
        root.mkdir()
        (root / source_name).write_text(
            f"{GUIDANCE}\nExample credential: {CREDENTIAL}\nContact: {CONTACT}"
            f"\nRuntime credential: {RUNTIME_CREDENTIAL}"
        )
        if nested_tools:
            for name in ("first", "second"):
                folder = root / name
                folder.mkdir()
                (folder / "AGENTS.md").write_text(
                    f"NESTED_{name}_GUIDANCE: check the test output."
                )
                (folder / "data.txt").write_text(f"{name} project data")
        registry = LocalWorkspaceRegistryService(workspace_db)
        registry.create_workspace(workspace_id="project-trace", name="Project")
        registry.save_runtime_binding(
            WorkspaceRuntimeBinding(
                workspace_id="project-trace",
                binding_id="project-folder",
                binding_kind="local-filesystem",
                label="Project",
                locator=str(root),
                status="ready",
                metadata={"access": "rw"},
            )
        )
        factory = ConsoleTraceBoundaryFactory(db)
        reservation_errors = []
        http_payloads = []
        attempts = []

        def boundary(request, resolved, route):
            try:
                return factory(request, resolved, route)
            except Exception as exc:
                reservation_errors.append(str(exc))
                raise

        def restart_factory():
            nonlocal factory
            factory = ConsoleTraceBoundaryFactory(db)

        def respond(request: httpx.Request) -> httpx.Response:
            assert request.url.path == "/v1/chat/completions"
            attempts.append(request)
            if first_failure is not None and len(attempts) <= failures:
                return first_failure(request)  # returns an error or raises
            payload = json.loads(request.content)
            http_payloads.append(payload)
            if len(http_payloads) == cold_after_request:
                restart_factory()
            if payload.get("stream"):
                body = (
                    ""
                    if response_mode == "fallback"
                    else 'data: {"choices":[{"delta":{"content":"Fixture reply"}}]}\n\n'
                    "data: [DONE]\n\n"
                )
                return httpx.Response(
                    200, text=body, headers={"content-type": "text/event-stream"}
                )
            content = "Fixture reply"
            if tools and len(http_payloads) <= tools:
                call = {
                    "name": "calculator",
                    "arguments": {"expression": f"{5 + len(http_payloads)}*7"},
                }
                if nested_tools:
                    folder = "first" if len(http_payloads) == 1 else "second"
                    call = {
                        "name": "fs_read",
                        "arguments": {"path": f"{folder}/data.txt"},
                    }
                if discover_tools:
                    call = (
                        {"name": "find_tools", "arguments": {"query": "calculator"}}
                        if len(http_payloads) == 1
                        else {
                            "name": "load_tools",
                            "arguments": {"ids": ["builtin:calculator"]},
                        }
                    )
                content = tool_prefix + "```tool_call\n" + json.dumps(call) + "\n```"
            return httpx.Response(
                200, json={"choices": [{"message": {"content": content}}]}
            )

        # hosted: OpenAI through the real chat_api_call dispatcher; the
        # test fakes its requests transport (TASK-42472).
        provider, model, endpoint = (
            ("openai", "gpt-4.1-mini", "https://api.openai.com/v1")
            if hosted
            else ("llama_cpp", "qwen3.7-27b", "http://localhost:8080")
        )
        resolution = ConsoleProviderResolution(
            ready=True,
            provider=provider,
            execution_key=provider,
            model=model,
            base_url=endpoint,
            api_key=RUNTIME_CREDENTIAL,
            streaming=response_mode != "complete",
            local_structured_thinking=structured_thinking,
            resolved_destination=ConsoleResolvedDestination(
                provider=provider,
                model=model,
                endpoint_identity=endpoint,
                egress_class=ConsoleEgressClass.PUBLIC_NETWORK
                if hosted
                else ConsoleEgressClass.ON_DEVICE,
            ),
        )
        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client,
            AsyncExitStack() as cleanup,
        ):
            if hosted:
                from tldw_chatbook.Chat.Chat_Functions import chat_api_call

                hosted_kwargs = {"chat_api_call_fn": chat_api_call, "environ": {}}
            else:
                hosted_kwargs = {}
            gateway = ConsoleProviderGateway(
                http_client=client,
                trace_call_boundary_factory=boundary,
                **hosted_kwargs,
            )
            cleanup.push_async_callback(gateway.aclose)

            async def resolve(_selection):
                return resolution

            monkeypatch.setattr(gateway, "resolve_for_send", resolve)
            store = ConsoleChatStore(
                persistence=ChatPersistenceService(db, workspace_registry=registry)
            )
            # Use the real new-session defaults: the old helper disabled AGENTS.
            session = store.create_session(
                workspace_id="project-trace",
                settings=ConsoleSessionSettings(provider=provider, model=model),
            )
            scratch_spaces = ConsoleScratchSpaceManager(temp_parent=tmp_path)
            cleanup.callback(scratch_spaces.dispose)
            if retire_agent_runs:
                own_database = await cleanup.enter_async_context(
                    console_test_database_owners()
                )
                runs, owner = open_console_test_agent_runs(
                    tmp_path / "runs.sqlite", client_id="project-trace"
                )
            try:
                bridge = ConsoleAgentBridge(
                    agent_runs_db=runs, store=store, provider_gateway=gateway
                )
                controller = ConsoleChatController(
                    store=store,
                    provider_gateway=gateway,
                    agent_runtime_enabled=True,
                    agent_bridge=bridge,
                    confirm_project_instruction_dispatch=lambda _notice: "proceed",
                    scratch_spaces=scratch_spaces,
                )
            except BaseException:
                if retire_agent_runs:
                    own_database(runs, execution_owner=owner)
                raise
            if retire_agent_runs:
                own_database(runs, controller, execution_owner=owner)
            bind_app(controller, SimpleNamespace(workspace_registry_service=registry))
            if nested_tools:
                from Tests.Chat.test_console_project_instruction_persistence_boundary import (
                    _InProcessWorkspaceExecutor,
                )
                from tldw_chatbook.Agents.local_tool_provider import (
                    LocalToolProvider,
                    _default_specs,
                )
                from tldw_chatbook.MCP.permission_store import EffectiveToolState

                local = LocalToolProvider(
                    workspace_root=root,
                    specs=[
                        spec
                        for spec in _default_specs(
                            root, workspace_executor=_InProcessWorkspaceExecutor(root)
                        )
                        if spec.name == "fs_read"
                    ],
                    resolve_state=lambda _tool: EffectiveToolState(
                        state="allow", origin="global_default"
                    ),
                )
                monkeypatch.setattr(
                    controller,
                    "_compose_local_provider",
                    lambda *_args, **_kwargs: (local, lambda _calls: {}),
                )
            controller.set_next_trace_privacy(
                session.id,
                capture_enabled=capture_enabled,
                pii_redaction_enabled=pii_redaction_enabled,
                expected_policy_revision=controller.capture_policy_snapshot(
                    session.id
                ).policy_revision,
            )
            yield SimpleNamespace(
                db=db,
                store=store,
                controller=controller,
                session=session,
                factory=factory,
                http_payloads=http_payloads,
                attempts=attempts,
                reservation_errors=reservation_errors,
                project_file=root / source_name,
                restart_factory=restart_factory,
                gateway=gateway,
                runs=runs,
                registry=registry,
            )


@pytest.mark.parametrize("source_name", ["AGENTS.md", "AGENTS.override.md"])
@pytest.mark.parametrize("capture_enabled", [False, True])
@pytest.mark.parametrize("pii_redaction_enabled", [False, True])
@pytest.mark.parametrize("response_mode", ["stream", "complete", "fallback"])
async def test_fresh_project_send_preserves_turn_and_captured_context(
    tmp_path,
    monkeypatch,
    source_name,
    capture_enabled,
    response_mode,
    pii_redaction_enabled,
):
    async with _project_console(
        tmp_path,
        monkeypatch,
        source_name=source_name,
        capture_enabled=capture_enabled,
        response_mode=response_mode,
        pii_redaction_enabled=pii_redaction_enabled,
    ) as app:
        result = await app.controller.submit_draft("Hello", session_id=app.session.id)

        assert result.accepted
        assert app.controller.run_state.status.value == "completed", (
            app.reservation_errors
        )
        assert len(app.http_payloads) == (2 if response_mode == "fallback" else 1)
        for payload in app.http_payloads:
            rows = payload["messages"]
            assert rows[-2]["content"] == "Hello"
            assert GUIDANCE in rows[-1]["content"]
            assert CREDENTIAL in rows[-1]["content"]
            assert RUNTIME_CREDENTIAL in rows[-1]["content"]
        messages = app.store.messages_for_session(app.session.id)
        assert any(message.content == "Fixture reply" for message in messages)
        assert all(GUIDANCE not in message.content for message in messages)
        user = next(message for message in messages if message.content == "Hello")
        captures = ConsoleTraceNativeReader(app.db).read_calls(
            user.persisted_message_id
        )
        with app.db.transaction() as cursor:
            calls = app.factory.repository.read_conversation_call_lineage(
                cursor, app.session.persisted_conversation_id
            )
        if capture_enabled:
            assert len(captures) == len(calls) == len(app.http_payloads)
            assert all(call.turn_id == user.persisted_message_id for call in calls)
            for call in captures:
                rows = call.capture.request["messages_payload"]
                assert rows[-2]["content"] == "Hello"
                assert GUIDANCE in rows[-1]["content"]
                assert RUNTIME_CREDENTIAL not in json.dumps(call.capture.request)
                assert CREDENTIAL not in json.dumps(call.capture.request)
                assert (CONTACT in rows[-1]["content"]) is not pii_redaction_enabled
        else:
            assert captures == ()
            assert not calls


@pytest.mark.parametrize("tool_rounds", [2, 3])
async def test_repeated_project_tool_calls_preserve_the_request_history(
    tmp_path, monkeypatch, tool_rounds
):
    async with _project_console(tmp_path, monkeypatch, tools=tool_rounds) as app:
        result = await app.controller.submit_draft(
            "Calculate twice", session_id=app.session.id
        )
        assert result.accepted
        assert app.controller.run_state.status.value == "completed", (
            app.reservation_errors
        )
        assert len(app.http_payloads) == tool_rounds + 1


async def test_nested_project_context_during_tool_calls_preserves_history(
    tmp_path, monkeypatch
):
    async with _project_console(
        tmp_path, monkeypatch, tools=2, nested_tools=True
    ) as app:
        result = await app.controller.submit_draft(
            "Read both files", session_id=app.session.id
        )
        assert result.accepted
        assert app.controller.run_state.status.value == "completed", (
            app.reservation_errors
        )
        assert len(app.http_payloads) == 3
        assert "NESTED_first_GUIDANCE" in json.dumps(app.http_payloads[1])
        assert "NESTED_second_GUIDANCE" in json.dumps(app.http_payloads[2])


@pytest.mark.parametrize("capture_enabled", [False, True])
@pytest.mark.parametrize("cold_factory", [False, True])
@pytest.mark.parametrize("project_enabled", [False, True])
@pytest.mark.parametrize(
    "tool_prefix", ["", "Planning first.\n"], ids=["bare_fence", "planning_prefix"]
)
async def test_discovered_tool_schema_changes_preserve_the_captured_run(
    tmp_path, monkeypatch, capture_enabled, cold_factory, project_enabled, tool_prefix
):
    from tldw_chatbook.Agents import agent_service
    from tldw_chatbook.Chat.console_trace_redaction import CredentialSanitizer

    # Select discovery while leaving enough budget to load the chosen schema.
    monkeypatch.setattr(agent_service, "get_model_token_limit", lambda *_args: 100_000)
    monkeypatch.setattr(
        agent_service, "catalog_schema_tokens", lambda *_args, **_kwargs: 10_001
    )
    async with _project_console(
        tmp_path,
        monkeypatch,
        tools=2,
        discover_tools=True,
        capture_enabled=capture_enabled,
        cold_after_request=2 if cold_factory else None,
        tool_prefix=tool_prefix,
    ) as app:
        if not project_enabled:
            app.store.set_session_project_instruction_state(
                app.session.id,
                replace(
                    app.session.project_instruction_state,
                    project_instructions_enabled=False,
                ),
            )
        result = await app.controller.submit_draft(
            "Find and load the calculator", session_id=app.session.id
        )
        assert result.accepted
        assert app.controller.run_state.status.value == "completed", (
            app.reservation_errors
        )
        assert len(app.http_payloads) == 3

        assert (
            app.http_payloads[1]["messages"][0] != app.http_payloads[2]["messages"][0]
        ), app.http_payloads[2]["messages"]
        reader = ConsoleTraceNativeReader(app.db)
        user = app.store.get_message(result.user_message_id)
        original = reader.read_calls(user.persisted_message_id)
        assert len(original) == (3 if capture_enabled else 0)
        sanitizer = CredentialSanitizer(known_credentials=(RUNTIME_CREDENTIAL,))

        def wire_rows(captured):
            return [
                {
                    key: value
                    for key, value in row.items()
                    if key != "_chatbook_ephemeral_origin"
                }
                for row in captured.capture.request["messages_payload"]
            ]

        for captured, sent in zip(original, app.http_payloads, strict=capture_enabled):
            assert wire_rows(captured) == sanitizer.sanitize(sent["messages"]).value
            assert RUNTIME_CREDENTIAL not in json.dumps(captured.capture.request)
            assert CREDENTIAL not in json.dumps(captured.capture.request)
        for text in ("Next question", "And one more"):
            if cold_factory:
                app.restart_factory()
            if not capture_enabled:
                app.controller.set_next_trace_privacy(
                    app.session.id,
                    capture_enabled=False,
                    pii_redaction_enabled=False,
                    expected_policy_revision=app.controller.capture_policy_snapshot(
                        app.session.id
                    ).policy_revision,
                )
            followup = await app.controller.submit_draft(
                text, session_id=app.session.id
            )
            assert followup.accepted
            assert app.controller.run_state.status.value == "completed", (
                app.reservation_errors
            )
            assert reader.read_calls(user.persisted_message_id) == original
            current_user = app.store.get_message(followup.user_message_id)
            current = reader.read_calls(current_user.persisted_message_id)
            assert len(current) == (1 if capture_enabled else 0)
            if current:
                assert (
                    wire_rows(current[0])
                    == sanitizer.sanitize(app.http_payloads[-1]["messages"]).value
                )


@pytest.mark.parametrize("prior_response", ["ordinary", "tools", "fallback"])
@pytest.mark.parametrize("context_change", ["same", "changed", "disabled"])
@pytest.mark.parametrize("cold_factory", [False, True])
async def test_consecutive_project_sends_preserve_each_request(
    tmp_path,
    monkeypatch,
    prior_response,
    context_change,
    cold_factory,
):
    tools = prior_response == "tools"
    fallback = prior_response == "fallback"
    async with _project_console(
        tmp_path,
        monkeypatch,
        tools=tools,
        response_mode="fallback" if fallback else "complete",
    ) as app:
        first = await app.controller.submit_draft("Hello", session_id=app.session.id)
        assert first.accepted
        assert app.controller.run_state.status.value == "completed", (
            app.reservation_errors
        )
        first_user = next(
            row
            for row in app.store.messages_for_session(app.session.id)
            if row.content == "Hello"
        )
        reader = ConsoleTraceNativeReader(app.db)
        original = reader.read_calls(first_user.persisted_message_id)
        assert len(original) == (2 if tools or fallback else 1)
        for call in original:
            assert GUIDANCE in json.dumps(call.capture.request)
            assert CREDENTIAL not in json.dumps(call.capture.request)

        if context_change == "changed":
            app.project_file.write_text("UPDATED_PROJECT_GUIDANCE_31976")
        elif context_change == "disabled":
            app.store.set_session_project_instruction_state(
                app.session.id,
                replace(
                    app.session.project_instruction_state,
                    project_instructions_enabled=False,
                ),
            )

        for text in ("Next question", "One more question"):
            if cold_factory:
                app.restart_factory()
            before_http = len(app.http_payloads)
            result = await app.controller.submit_draft(text, session_id=app.session.id)
            assert result.accepted
            assert app.controller.run_state.status.value == "completed", (
                app.reservation_errors
            )
            assert len(app.http_payloads) == before_http + (2 if fallback else 1)
            user = next(
                row
                for row in app.store.messages_for_session(app.session.id)
                if row.content == text
            )
            captures = reader.read_calls(user.persisted_message_id)
            assert len(captures) == (2 if fallback else 1)
            rows = captures[0].capture.request["messages_payload"]
            wire_rows = app.http_payloads[-1]["messages"]
            if context_change == "disabled":
                assert rows[-1]["content"] == wire_rows[-1]["content"] == text
                assert GUIDANCE not in json.dumps(rows)
            else:
                assert rows[-2]["content"] == wire_rows[-2]["content"] == text
                expected = (
                    GUIDANCE
                    if context_change == "same"
                    else "UPDATED_PROJECT_GUIDANCE_31976"
                )
                assert expected in rows[-1]["content"]
                assert expected in wire_rows[-1]["content"]
                assert sum(expected in str(row.get("content")) for row in rows) == 1
            assert reader.read_calls(first_user.persisted_message_id) == original


@pytest.mark.parametrize("prior_response", ["ordinary", "tools", "fallback"])
@pytest.mark.parametrize("cold_factory", [False, True])
async def test_transformed_project_sends_preserve_source_and_context(
    tmp_path, monkeypatch, prior_response, cold_factory
):
    """The combined source/context replacement keeps both durable owners."""
    fallback = prior_response == "fallback"
    async with _project_console(
        tmp_path,
        monkeypatch,
        tools=prior_response == "tools",
        response_mode="fallback" if fallback else "complete",
    ) as app:
        assert app.store.persist_session_if_needed(app.session.id)
        # The applier takes the turn's frozen inputs as a third argument;
        # a two-argument double raised and the send kept "alias" (TASK-41508).
        app.controller._chat_dictionary_applier = (
            lambda _conversation, text, _frozen_inputs=None: text.replace(
                "alias", "expanded"
            )
        )
        reader = ConsoleTraceNativeReader(app.db)
        originals = []
        for index, text in enumerate(
            ("alias first", "ordinary next", "alias third", "ordinary last")
        ):
            if index == 2:
                app.project_file.write_text("UPDATED_PROJECT_GUIDANCE_31976")
            elif index == 3:
                app.store.set_session_project_instruction_state(
                    app.session.id,
                    replace(
                        app.session.project_instruction_state,
                        project_instructions_enabled=False,
                    ),
                )
            if cold_factory:
                app.restart_factory()
            before_http = len(app.http_payloads)
            result = await app.controller.submit_draft(text, session_id=app.session.id)
            assert result.accepted and result.provider_started, app.reservation_errors
            assert app.controller.run_state.status.value == "completed", (
                app.reservation_errors
            )
            assert len(app.http_payloads) > before_http
            wire = app.http_payloads[-1]["messages"]
            expected = text.replace("alias", "expanded")
            assert any(row.get("content") == expected for row in wire)
            if index < 3:
                current_index = next(
                    i for i, row in enumerate(wire) if row.get("content") == expected
                )
                assert (
                    GUIDANCE if index < 2 else "UPDATED_PROJECT_GUIDANCE_31976"
                ) in wire[current_index + 1]["content"]
            else:
                assert wire[-1]["content"] == expected
            saved = app.store.get_message(result.user_message_id)
            assert saved.content == text
            trace = reader.read_calls(saved.persisted_message_id)
            assert trace
            assert all(call.capture.request is not None for call in trace)
            originals.append((saved.persisted_message_id, trace))
            for owner_id, original in originals:
                assert reader.read_calls(owner_id) == original
        with app.db.transaction() as cursor:
            pins = cursor.execute(
                "SELECT c.turn_id, r.source_message_id FROM console_trace_calls c "
                "JOIN console_trace_events e ON e.call_id = c.call_id "
                "AND e.event_type = 'call_boundary' "
                "JOIN console_trace_semantic_revisions r "
                "ON r.revision_id = e.semantic_revision_id"
            ).fetchall()
        assert pins and all(row[0] == row[1] for row in pins)


@pytest.mark.parametrize("agent_lane", [True, False], ids=["agent", "direct"])
async def test_plugin_attributed_text_keeps_its_saved_owner(
    tmp_path, monkeypatch, agent_lane
):
    """TASK-49393 where the plugin service cannot run (it is macOS only).

    ``test_plugin_skill_mentions_are_sent_and_captured`` covers the real service.
    """
    from tldw_chatbook.Agents.agent_models import PluginContextText

    async with _project_console(tmp_path, monkeypatch, source_name="NOTES.md") as app:
        original = app.controller._substitute_skills

        async def substitute(*args, **kwargs):
            rows, *rest = await original(*args, **kwargs)
            text = PluginContextText("RENDERED_SKILL", ())
            return [*rows[:-1], {**rows[-1], "content": text}], *rest

        monkeypatch.setattr(app.controller, "_substitute_skills", substitute)
        if not agent_lane:
            monkeypatch.setattr(
                app.controller, "_agent_dispatch_is_eligible", lambda *_, **__: False
            )
        result = await app.controller.submit_draft("$skill", session_id=app.session.id)
        assert not app.reservation_errors
        assert app.controller.run_state.status.value == "completed"
        assert app.http_payloads[-1]["messages"][-1]["content"] == "RENDERED_SKILL"
        saved = app.store.get_message(result.user_message_id)
        assert saved.content == "$skill"
        (call,) = ConsoleTraceNativeReader(app.db).read_calls(
            saved.persisted_message_id
        )
        rows = call.capture.request["messages_payload"]
        assert rows[-1]["content"] == "RENDERED_SKILL"


async def _say_and_read_capture(app, draft):
    """Send ``draft``; return the messages the provider got and the trace holds."""
    result = await app.controller.submit_draft(draft, session_id=app.session.id)
    assert not app.reservation_errors
    run = app.controller.run_state
    assert run.status.value == "completed", (draft, run.visible_copy)
    saved = app.store.get_message(result.user_message_id)
    assert saved.content == draft
    (call,) = ConsoleTraceNativeReader(app.db).read_calls(saved.persisted_message_id)
    return app.http_payloads[-1]["messages"], call.capture.request["messages_payload"]


_BOTH_LANES = pytest.mark.parametrize(
    "agent_lane", [True, False], ids=["agent", "direct"]
)


def _use_lane(app, monkeypatch, agent_lane):
    if not agent_lane:
        monkeypatch.setattr(
            app.controller, "_agent_dispatch_is_eligible", lambda *_, **__: False
        )


def _use_plugin_rules(app, monkeypatch):
    """Give the Console an always-on and a manual rule without the plugin service.

    The service runs on macOS only. This stand-in hands out the rule texts; the
    code that places them is real. The texts carry no origin, because the send
    checks each origin against the service's own catalogue.
    ``Tests/Plugins/test_native_skill_flow.py`` covers the real service.
    """
    from tldw_chatbook.Agents.agent_models import PluginContextText
    from tldw_chatbook.Plugins.context import instruction_block

    def block(name, body):
        return PluginContextText(
            str(instruction_block("install", f"rule:{name}", "revision", body)), ()
        )

    class Plugins:
        async def admit(self, maximum, _run_id):
            return maximum

        async def execute_skill(self, _name, **_options):
            return {"rendered_prompt": block("hand", "MANUAL_RULE_BODY")}

        async def render_rules(self, _entries):
            return ({"role": "user", "content": block("style", "ALWAYS_RULE_BODY")},)

        async def check_entries(self, _entries):
            return None

    rows = [
        {
            "name": f"kit:rule:{name}",
            "plugin_owned": True,
            "plugin_kind": "rule",
            "plugin_rule_mode": mode,
            "plugin_admission": "admission",
        }
        for name, mode in (("style", "always"), ("hand", "manual"))
    ]
    context = SimpleNamespace(
        disabled_tools=(),
        skill_context_maximum={"plugin_run_id": "run", "available_skills": rows},
    )
    service = SimpleNamespace(local_service=SimpleNamespace(plugin_service=Plugins()))
    original = app.controller._apply_skill_substitution
    select = app.controller._native_selector

    async def substitute(messages, _turn_context=None, **options):
        with monkeypatch.context() as patch:
            patch.setattr(app.controller, "_skills_service", service)
            return await original(messages, context, **options)

    monkeypatch.setattr(app.controller, "_apply_skill_substitution", substitute)
    monkeypatch.setattr(
        app.controller, "_native_selector", lambda source, _rows: select(source, rows)
    )


@_BOTH_LANES
@pytest.mark.parametrize("source_name", ["NOTES.md", "AGENTS.md"])
async def test_plugin_rules_are_captured_with_the_users_message(
    tmp_path, monkeypatch, agent_lane, source_name
):
    """TASK-49394, TASK-49395: a rule is part of the message it goes with."""
    async with _project_console(tmp_path, monkeypatch, source_name=source_name) as app:
        _use_plugin_rules(app, monkeypatch)
        _use_lane(app, monkeypatch, agent_lane)
        for draft, own in (
            ("plain one", ["plain one"]),
            ("plain two", ["plain two"]),
            ("@kit:hand", ["MANUAL_RULE_BODY"]),
            ("@kit:hand with text", ["MANUAL_RULE_BODY", "with text"]),
            ("plain five", ["plain five"]),
        ):
            for messages in await _say_and_read_capture(app, draft):
                text = str(messages)
                places = [text.index(part) for part in ["ALWAYS_RULE_BODY", *own]]
                assert places == sorted(places)
                assert text.count("ALWAYS_RULE_BODY") == 1


async def test_personal_context_is_chosen_by_the_users_words_not_a_plugin_rule(
    tmp_path, monkeypatch
):
    """TASK-49394: the query keeps 32 terms, and the rule leads the row."""
    from tldw_chatbook.Personal_Context.context_service import ProfileContextSnapshot

    queries = []

    class Builder:
        def build_snapshot(self, request):
            queries.append(request.current_user_text)
            return ProfileContextSnapshot.empty()

    async def builder(*_):
        return Builder()

    async with _project_console(tmp_path, monkeypatch, source_name="NOTES.md") as app:
        _use_plugin_rules(app, monkeypatch)
        monkeypatch.setattr(app.controller, "_personal_context_builder", builder)
        for draft in ("which framework", "@kit:hand which language"):
            await _say_and_read_capture(app, draft)
    assert queries == ["which framework", "which language"]


@_BOTH_LANES
async def test_a_plugin_rule_is_captured_when_a_failed_reply_is_retried(
    tmp_path, monkeypatch, agent_lane
):
    """TASK-49394: Retry rebuilds the message as the send did."""
    async with _project_console(
        tmp_path,
        monkeypatch,
        source_name="NOTES.md",
        first_failure=_llama_failure("http400"),
    ) as app:
        _use_plugin_rules(app, monkeypatch)
        _use_lane(app, monkeypatch, agent_lane)
        sent = await app.controller.submit_draft("plain one", session_id=app.session.id)
        assert app.controller.run_state.status.value == "failed"
        (failed,) = (
            row
            for row in app.store.messages_for_session(app.session.id)
            if row.role.value == "assistant"
        )
        await app.controller.retry_message(failed.id)
        assert not app.reservation_errors
        run = app.controller.run_state
        assert run.status.value == "completed", run.visible_copy
        saved = app.store.get_message(sent.user_message_id)
        call = ConsoleTraceNativeReader(app.db).read_calls(saved.persisted_message_id)[
            -1
        ]
        for messages in (
            app.http_payloads[-1]["messages"],
            call.capture.request["messages_payload"],
        ):
            assert "ALWAYS_RULE_BODY" in str(messages[-1])
            assert "plain one" in str(messages[-1])
        for messages in await _say_and_read_capture(app, "plain two"):
            assert str(messages).count("ALWAYS_RULE_BODY") == 1


@_BOTH_LANES
@pytest.mark.parametrize("action", ["regenerate", "continue", "edit", "resend"])
async def test_a_plugin_rule_is_captured_when_a_message_is_replayed(
    tmp_path, monkeypatch, agent_lane, action
):
    """TASK-49394: each action rebuilds the message as the send did.

    ``AGENTS.md`` adds a second new row behind the user's in the agent lane.
    """
    from tldw_chatbook.Chat.console_turn_resend import resend_turn

    async with _project_console(tmp_path, monkeypatch) as app:
        _use_plugin_rules(app, monkeypatch)
        _use_lane(app, monkeypatch, agent_lane)
        await _say_and_read_capture(app, "plain one")
        await _say_and_read_capture(app, "plain two")
        user, reply = app.store.messages_for_session(app.session.id)[-2:]
        count = len(app.http_payloads)
        if action == "regenerate":
            await app.controller.regenerate_message(reply.id)
        elif action == "continue":
            await app.controller.continue_from_message(reply.id)
        elif action == "edit":
            await app.controller.edit_and_resend_message(user.id, "edited")
        else:
            app.store.delete_message(reply.id)
            await resend_turn(app.controller, user.id)
        assert not app.reservation_errors
        run = app.controller.run_state
        assert run.status.value == "completed", run.visible_copy
        assert len(app.http_payloads) == count + 1
        saved = [
            row
            for row in app.store.messages_for_session(app.session.id)
            if row.role.value == "user"
        ][-1]
        call = ConsoleTraceNativeReader(app.db).read_calls(saved.persisted_message_id)[
            -1
        ]
        for messages in (
            app.http_payloads[-1]["messages"],
            call.capture.request["messages_payload"],
        ):
            assert str(messages).count("ALWAYS_RULE_BODY") == 1
        for messages in await _say_and_read_capture(app, "plain three"):
            assert str(messages).count("ALWAYS_RULE_BODY") == 1


@_BOTH_LANES
@pytest.mark.parametrize("rule", [True, False], ids=["rule", "no-rule"])
async def test_an_image_is_sent_and_captured_in_a_project_chat(
    tmp_path, monkeypatch, agent_lane, rule
):
    """TASK-49394: an agent run was given frozen image parts it could not copy."""
    from Tests.Chat.test_console_chat_controller import (
        _patch_capability,
        _pending_image,
    )

    _patch_capability(monkeypatch, "is_vision_capable", lambda *_: True)
    async with _project_console(tmp_path, monkeypatch) as app:
        if rule:
            _use_plugin_rules(app, monkeypatch)
        _use_lane(app, monkeypatch, agent_lane)
        for draft in ("what is this?", ""):
            app.store.set_pending_attachment(app.session.id, _pending_image())
            sent, captured = await _say_and_read_capture(app, draft)
            for messages in (sent, captured):
                row = [
                    row
                    for row in messages
                    if row["role"] == "user" and "image_url" in str(row)
                ][-1]
                assert ("ALWAYS_RULE_BODY" in str(row)) == rule
                assert draft in str(row)
        for messages in await _say_and_read_capture(app, "plain"):
            assert str(messages).count("ALWAYS_RULE_BODY") == rule


def _choose_capture(app, pii):
    """Turn this chat's own capture on, with or without PII redaction."""
    # The harness armed a one-time choice, which would hide the chat's own.
    for choose, on, redact in (
        (app.controller.set_next_trace_privacy, None, None),
        (app.store.replace_session_trace_privacy_override, True, pii),
    ):
        choose(
            app.session.id,
            capture_enabled=on,
            pii_redaction_enabled=redact,
            expected_policy_revision=app.controller.capture_policy_snapshot(
                app.session.id
            ).policy_revision,
        )


def _attach_large_picture(app, monkeypatch):
    """Attach a picture over the filters' text limit; return its base64 text."""
    from Tests.Chat.test_console_chat_controller import (
        _patch_capability,
        _pending_image,
    )

    _patch_capability(monkeypatch, "is_vision_capable", lambda *_: True)
    data = b"\x89PNG\r\n\x1a\n" + random.Random(1).randbytes(800_000)
    app.store.set_pending_attachment(app.session.id, _pending_image(data=data))
    return base64.b64encode(data).decode()


@_BOTH_LANES
@pytest.mark.parametrize(
    ("first", "project", "pii"),
    [(True, False, False), (False, True, True)],
    ids=["first", "later-project-pii"],
)
async def test_a_large_picture_and_the_message_after_it_are_captured(
    tmp_path, monkeypatch, agent_lane, first, project, pii
):
    """TASK-63733: over about 750 KB the picture's text passed the credential
    filter's limit: the call was recorded without its request, and that message
    or the next one was refused ("Trace capture could not start")."""
    async with _project_console(
        tmp_path, monkeypatch, source_name="AGENTS.md" if project else "NOTES.md"
    ) as app:
        _use_lane(app, monkeypatch, agent_lane)
        _choose_capture(app, pii)
        if not first:
            await _say_and_read_capture(app, "hello")
        picture = _attach_large_picture(app, monkeypatch)
        for draft in ("what is this?", "and now?"):
            for messages in await _say_and_read_capture(app, draft):
                captured = picture in str(messages)
                assert captured
        with app.db.transaction() as cursor:
            states = cursor.execute(
                "SELECT DISTINCT state, integrity_state, omission_reason_code "
                "FROM console_trace_calls"
            ).fetchall()
        assert [tuple(row) for row in states] == [("complete", "complete", None)]


@pytest.mark.parametrize("pii", [False, True], ids=["pii-off", "pii-on"])
async def test_a_rewritten_message_keeps_its_large_picture_in_the_trace(
    tmp_path, monkeypatch, pii
):
    """TASK-63733: rewriting a message in place copies its sent version into the
    trace. A large picture made that copy unavailable, text and all."""
    async with _project_console(tmp_path, monkeypatch, source_name="NOTES.md") as app:
        _choose_capture(app, pii)
        picture = _attach_large_picture(app, monkeypatch)
        await _say_and_read_capture(app, f"what is this, {CONTACT}?")
        user = app.store.messages_for_session(app.session.id)[-2]

        app.store.update_message_content(user.id, "rewritten")

        (call,) = ConsoleTraceNativeReader(app.db).read_calls(user.persisted_message_id)
        captured = str(call.capture.request["messages_payload"])
        kept = picture in captured
        assert kept
        assert "what is this, " in captured
        assert (CONTACT in captured) is not pii
        for messages in await _say_and_read_capture(app, "and now?"):
            kept = picture in str(messages)
            assert kept


async def test_dictionaries_and_world_info_are_not_given_a_waiting_rule():
    """TASK-49394: a rule's words must match no keyword and take no rewrite."""
    from tldw_chatbook.Chat.console_plugin_context import transform_user_text
    from tldw_chatbook.Chat.console_prepared_request import PluginRuleRow

    seen = []

    async def step(rows, _session_id, _turn_context):
        seen.append(list(rows))
        return rows

    earlier = {"role": "assistant", "content": "earlier"}
    rule = PluginRuleRow(role="user", content="RULE")
    user = {"role": "user", "content": "mine"}
    controller = SimpleNamespace(_apply_chat_dictionaries=step, _apply_world_info=step)
    rows = await transform_user_text(controller, [earlier, rule, user], "s", None)
    assert seen == [[earlier, user], [earlier, user]]
    assert rows == [rule, earlier, user]
    # A goal iteration has no user row yet: the rule must not stand in for one.
    assert await transform_user_text(controller, [rule], "s", None) == [rule]
    assert seen[2:] == [[], []]


def test_only_the_rules_that_lead_a_message_are_left_out_of_its_text():
    """TASK-49394: a skill named in a sentence, and what follows it, stays."""
    from tldw_chatbook.Chat.console_prepared_request import without_plugin_rules
    from tldw_chatbook.Plugins.context import instruction_block

    def block(component, body="BODY"):
        return str(instruction_block("install", component, "revision", body))

    rules = "\n\n".join([block("rule:style"), block("rule:hand", 'a "rule:" }\n\nb')])
    skill = f"compare rust using {block('skill:tidy')}\n\nBundled files: refs/a.md"
    for text in (
        "which framework",
        skill,
        block("skill:tidy") + "\n\nBundled files: refs/a.md",
        block("skill:tidy", '"component_id": "rule:style"') + "\n\nmore",
    ):
        assert without_plugin_rules(text) == text
        assert without_plugin_rules(f"{rules}\n\n{text}") == text
        # A prompt mix-in placed before the message comes ahead of the rules.
        assert without_plugin_rules(f"Be brief.\n\n{rules}\n\n{text}") == (
            f"Be brief.\n\n{text}"
        )


def test_leaving_the_rules_out_takes_linear_time():
    """TASK-49394: a hostile 440 KB paste took seconds, with the interpreter lock held."""
    import time

    from tldw_chatbook.Chat.console_prepared_request import without_plugin_rules

    text = "<untrusted-plugin-context>\n{" + '"component_id": "rule:' * 20000
    started = time.process_time()
    assert without_plugin_rules(text) == text
    assert time.process_time() - started < 1


def test_the_last_user_words_are_the_users_own():
    """TASK-49394: a rule, or an image without words, is not what the user said."""
    from tldw_chatbook.Chat.console_prepared_request import last_user_words
    from tldw_chatbook.Plugins.context import instruction_block

    rule = str(instruction_block("install", "rule:style", "revision", "BODY"))
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}

    def user(content):
        return {"role": "user", "content": content}

    before = [user("which framework"), {"role": "assistant", "content": "reply"}]
    for content, words in (
        ("and rust?", "and rust?"),
        (f"{rule}\n\nand rust?", "and rust?"),
        ([{"type": "text", "text": f"{rule}\n\nthis one?"}, image], "this one?"),
        ([image], "which framework"),
        ([{"type": "text", "text": rule}, image], "which framework"),
        (f"{rule}\n\n{rule}", "which framework"),
    ):
        assert last_user_words([*before, user(content)]) == words
    assert last_user_words([user(rule)]) == ""


def test_a_plugin_rule_is_the_only_new_part_of_an_image_message():
    """TASK-49394: joining a rule is a text transform; anything else is refused."""
    from tldw_chatbook.Chat.console_prepared_request import (
        PluginRuleRow,
        _is_current_user_text_transform,
        join_plugin_rules,
    )

    text = {"type": "text", "text": "what is this?"}
    rule = {"type": "text", "text": "RULE"}
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}
    other = {"type": "image_url", "image_url": {"url": "data:image/png;base64,BB=="}}

    def row(*content, role="user"):
        return {"role": role, "content": list(content), "_native_message_id": "m1"}

    waiting = PluginRuleRow(role="user", content="RULE")
    for source, joined in (
        (row(image), row(rule, image)),
        (row(text, image), row({**text, "text": "RULE\n\nwhat is this?"}, image)),
    ):
        assert join_plugin_rules([waiting, source]) == [joined]
        assert _is_current_user_text_transform(source, joined)
    for source, changed in (
        (row(image), row(image, rule)),
        (row(image), row(rule, other)),
        (row(image), row(rule)),
        (row(image), row(rule, rule, image)),
        (row(image), row({**rule, "cache_control": {}}, image)),
        (row(image), row(rule, image, role="system")),
        (row(image), {**row(rule, image), "_native_message_id": "m2"}),
        (row(text, image), row(rule, text, image)),
        (row(text, image), row(text)),
    ):
        assert not _is_current_user_text_transform(source, changed), changed


@pytest.mark.parametrize(
    ("agent_lane", "source_name"),
    [
        (True, "NOTES.md"),
        (False, "NOTES.md"),
        (False, "AGENTS.md"),
        pytest.param(
            True,
            "AGENTS.md",
            marks=pytest.mark.xfail(
                strict=True,
                reason="TASK-49610: the history is left out and a second row is new",
            ),
        ),
    ],
)
async def test_an_own_fork_skill_is_sent_and_captured(
    tmp_path, monkeypatch, agent_lane, source_name
):
    """TASK-49395: a fork skill sends its own text without the chat's history."""
    from Tests.Chat.console_controller_factory import update_app
    from tldw_chatbook.Skills_Interop.local_skills_service import LocalSkillsService
    from tldw_chatbook.Skills_Interop.skills_scope_service import SkillsScopeService

    local = LocalSkillsService(
        store_dir=tmp_path / "skills", allow_untrusted_without_trust_service=True
    )
    await local.create_skill(
        name="own-fork",
        content="---\nname: own-fork\ndescription: Fork\ncontext: fork\n---\nFORK_BODY",
    )
    skills = SkillsScopeService(local_service=local)
    async with _project_console(tmp_path, monkeypatch, source_name=source_name) as app:
        app.controller._skills_service = skills
        app.controller._agent_bridge._skills_service = skills
        update_app(
            app.controller, local_skills_service=local, skills_scope_service=skills
        )
        _use_lane(app, monkeypatch, agent_lane)
        for draft in ("$own-fork first", "plain one", "$own-fork again", "plain two"):
            for messages in await _say_and_read_capture(app, draft):
                if draft.startswith("$"):
                    assert "FORK_BODY" in str(messages)
                    assert "plain one" not in str(messages)
                else:
                    assert "FORK_BODY" not in str(messages)
                    assert "$own-fork first" in str(messages)


def _llama_failure(kind):
    def fail(request: httpx.Request) -> httpx.Response:
        if kind.startswith("http"):
            return httpx.Response(int(kind[4:]), json={"error": {"message": "fixture"}})
        error = {
            "connect": httpx.ConnectError,
            "timeout": httpx.ReadTimeout,
            "remote_protocol": httpx.RemoteProtocolError,
        }[kind]
        raise error("fixture", request=request)

    return fail


@pytest.mark.parametrize(
    "failure,retried",
    [
        ("http429", True),
        ("http503", True),
        ("connect", True),
        ("timeout", True),
        ("remote_protocol", True),
        ("http400", False),
        ("http401", False),
        ("http404", False),
    ],
)
async def test_llamacpp_agent_retries_a_transient_failure_in_place(
    tmp_path, monkeypatch, failure, retried
):
    """TASK-42472: a llama.cpp agent run retries a transient failure in place.

    The direct HTTP path raises raw httpx errors, which the agent's retry
    classifier did not count, so a 503 or a refused connection ended the run
    at once. The retried call is admitted to the captured trace as a
    TOOL_LOOP call against the failed first call; a 4xx still ends the run.
    """
    async with _project_console(
        tmp_path, monkeypatch, first_failure=_llama_failure(failure)
    ) as app:
        result = await app.controller.submit_draft("Hello", session_id=app.session.id)
        assert result.accepted
        with app.db.transaction() as cursor:
            calls = app.factory.repository.read_conversation_call_lineage(
                cursor, app.session.persisted_conversation_id
            )
        lineage = [(call.route_identity, call.state.value) for call in calls]
        assert app.reservation_errors == []
        if retried:
            assert app.controller.run_state.status.value == "completed"
            assert len(app.attempts) == 2
            assert lineage == [("agent_first", "error"), ("tool_loop", "complete")]
        else:
            assert app.controller.run_state.status.value == "failed"
            assert len(app.attempts) == 1
            assert lineage == [("agent_first", "error")]


_LLAMA_FAILURE_COPY = {
    "http429": "provider returned HTTP 429 (fixture)",
    "http500": "provider returned HTTP 500 (fixture)",
    "http503": "provider returned HTTP 503 (fixture)",
    "connect": "could not connect to the provider (fixture)",
    "timeout": "request timed out waiting for the provider (fixture)",
    "remote_protocol": "unexpected provider error (fixture)",
}


@pytest.mark.parametrize("failures", [4, 99], ids=["recovered", "exhausted"])
@pytest.mark.parametrize("failure", list(_LLAMA_FAILURE_COPY))
async def test_a_captured_llamacpp_stream_retries_after_its_fallback_fails(
    tmp_path, monkeypatch, failure, failures
):
    """TASK-42472 AC#8: a failed stream fallback never refuses the retry.

    A llama.cpp stream that fails before any content is sent once more without
    streaming (task-19324). When that fails too, the agent retries the streamed
    call in place. The trace checked that retry against the failed fallback,
    the segment's latest call, and refused it: the run ended on 'Trace capture
    could not start' instead of the provider's error. Two failed rounds then a
    reply recover, and the user's next message is sent: the failed resends
    are part of the run's history, not foreign calls in it. A failure that
    never clears ends on the provider's error.
    """
    async with _project_console(
        tmp_path,
        monkeypatch,
        response_mode="stream",
        first_failure=_llama_failure(failure),
        failures=failures,
    ) as app:
        result = await app.controller.submit_draft("Hello", session_id=app.session.id)
        assert result.accepted
        with app.db.transaction() as cursor:
            calls = app.factory.repository.read_conversation_call_lineage(
                cursor, app.session.persisted_conversation_id
            )
        lineage = [(call.route_identity, call.state.value) for call in calls]
        failed_round = [("tool_loop", "error"), ("llama_fallback", "error")]
        first_round = [("agent_first", "error"), ("llama_fallback", "error")]
        messages = app.store.messages_for_session(app.session.id)
        assert app.reservation_errors == []
        assert app.store.dispatch_recovery_for_session(app.session.id) is None
        if failures == 4:
            assert app.controller.run_state.status.value == "completed"
            assert len(app.attempts) == 5
            assert lineage == [*first_round, *failed_round, ("tool_loop", "complete")]
            assert [m.content for m in messages if m.role.value == "assistant"] == [
                "Fixture reply"
            ]
            follow_up = await app.controller.submit_draft(
                "And now?", session_id=app.session.id
            )
            assert follow_up.accepted
            assert app.reservation_errors == []
            assert app.controller.run_state.status.value == "completed"
            assert len(app.attempts) == 6
        else:
            assert app.controller.run_state.status.value == "failed"
            assert len(app.attempts) == 6
            assert lineage == [*first_round, *failed_round, *failed_round]
            copy = f"Agent run failed: {_LLAMA_FAILURE_COPY[failure]}."
            assert app.controller.run_state.visible_copy == copy
            assert [m.content for m in messages if m.role.value == "system"] == [copy]


_PARTIAL = "The capital of Fr"


def _sse(*contents):
    events = [{"choices": [{"index": 0, "delta": {"content": text}}]} for text in contents]
    return "".join(f"data: {json.dumps(event)}\n\n" for event in events)


_FAILED_REASONING = "Reasoning the failed call streamed"


class _BrokenLlamaStream(httpx.AsyncByteStream):
    """Reasoning and one content event, then the connection breaks mid-body."""

    async def __aiter__(self):
        reasoning = {"choices": [{"index": 0, "delta": {"reasoning_content": _FAILED_REASONING}}]}
        yield f"data: {json.dumps(reasoning)}\n\n".encode()
        yield _sse(_PARTIAL).encode()
        raise httpx.RemoteProtocolError("fixture: peer closed mid-body")


def _hosted_post(failures, attempts):
    """A requests transport whose first ``failures`` streams break mid-body."""
    from unittest.mock import Mock

    import requests

    def post(*_args, **_kwargs):
        attempts.append(True)
        broken = len(attempts) <= failures
        body = _sse(_PARTIAL if broken else "Fixture reply").encode()

        def lines(*_a, **_k):
            yield body.strip()
            if broken:
                raise requests.exceptions.ChunkedEncodingError("fixture: mid-body")
            yield b"data: [DONE]"

        response = Mock(status_code=200, ok=True, headers={})
        response.iter_lines.side_effect = lines
        return response

    return post


@pytest.mark.parametrize("failures", [1, 3], ids=["retried", "exhausted"])
@pytest.mark.parametrize("hosted", [False, True], ids=["llama_cpp", "openai"])
async def test_a_retry_after_a_mid_stream_failure_replaces_the_partial_reply(
    tmp_path, monkeypatch, hosted, failures
):
    """TASK-42472: an in-place retry starts from the reply the failed call found.

    The failed stream's partial text stayed in the assistant message and the
    retry streamed after it ("The capital of FrFixture reply"). A run whose
    retries run out keeps only its last attempt's partial, as a run that
    fails without retrying does.
    """
    attempts = []
    if hosted:
        monkeypatch.setattr("requests.Session.post", _hosted_post(failures, attempts))
    async with _project_console(
        tmp_path,
        monkeypatch,
        response_mode="stream",
        first_failure=None
        if hosted
        else lambda _request: httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_BrokenLlamaStream(),
        ),
        failures=failures,
        hosted=hosted,
        structured_thinking=not hosted,
    ) as app:
        result = await app.controller.submit_draft("Hello", session_id=app.session.id)
        assert result.accepted
        (reply,) = [
            message
            for message in app.store.messages_for_session(app.session.id)
            if message.role.value == "assistant"
        ]
        saved = app.db.get_message_by_id(reply.persisted_message_id)
        assert len(attempts if hosted else app.attempts) == min(failures + 1, 3)
        if failures == 1:
            assert app.controller.run_state.status.value == "completed"
            assert (reply.status, reply.content) == ("complete", "Fixture reply")
        else:
            assert app.controller.run_state.status.value == "failed"
            # Only the last attempt's partial, and all of it (TASK-46263): the
            # stream gate holds back just trailing white space or the start
            # of a tool-call tag, and _PARTIAL ends in neither.
            assert reply.status == "failed"
            assert reply.content == _PARTIAL
        assert saved["content"] == reply.content
        if not hosted:
            # The failed call's reasoning goes with its text: none survives a
            # successful retry, and only the last attempt's when they run out.
            reasoning = [block.text for block in getattr(reply.thinking, "blocks", ())]
            assert reasoning == ([] if failures == 1 else [_FAILED_REASONING])


class _ScriptedLlamaStream(httpx.AsyncByteStream):
    """Yield SSE events in order; an exception in the script is raised."""

    def __init__(self, events, after_first=None):
        self._events, self._after_first = events, after_first

    async def __aiter__(self):
        for index, event in enumerate(self._events):
            if isinstance(event, Exception):
                raise event
            yield f"data: {json.dumps(event)}\n\n".encode()
            if index == 0 and self._after_first is not None:
                self._after_first()


def _reasoning(text):
    return {"choices": [{"index": 0, "delta": {"reasoning_content": text}}]}


def _content(text):
    return {"choices": [{"index": 0, "delta": {"content": text}}]}


def test_a_retry_keeps_the_text_and_thinking_held_before_the_failed_call():
    """TASK-42472: the rollback restores the message as the failed call found it.

    A redirect-cut turn leaves its text (plus a separator) and its reasoning
    in the message. The next call breaks mid-stream and is retried: the cut
    turn's text and reasoning must survive; only the failed call's go.
    """
    import asyncio
    import threading

    from tldw_chatbook.Chat.console_agent_bridge import _StreamingModelAdapter
    from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole

    cut = threading.Event()
    calls = []

    def respond(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        script = {
            1: [
                _reasoning("Cut turn reasoning"),
                _content("Looking at the JSON parser for the bug first. "),
                _content("This text arrives after the redirect."),
            ],
            2: [
                _reasoning(" and the failed call's"),
                _content(_PARTIAL),
                httpx.RemoteProtocolError("fixture: mid-body"),
            ],
        }.get(len(calls), [_content("Fixture reply")])
        stream = _ScriptedLlamaStream(script, cut.set if len(calls) == 1 else None)
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=stream
        )

    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    store = ConsoleChatStore()
    session = store.ensure_session()
    assistant = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content=""
    )
    adapter = _StreamingModelAdapter(
        store=store,
        provider_gateway=ConsoleProviderGateway(http_client=client),
        resolution=ConsoleProviderResolution(
            ready=True,
            provider="llama_cpp",
            execution_key="llama_cpp",
            model="qwen3.7-27b",
            base_url="http://localhost:8080",
            streaming=True,
            local_structured_thinking=True,
        ),
        assistant_message_id=assistant.id,
        should_cancel=lambda: False,
        loop=loop,
        native_tools=False,
    )
    payload = [
        {"role": "system", "content": "you are the primary console agent"},
        {"role": "user", "content": "analyze"},
    ]
    try:
        adapter._primary_stream_abort = cut.is_set
        adapter.chat_call(messages_payload=payload)
        held = store.get_message(assistant.id)
        adapter._primary_stream_abort = lambda: False
        with pytest.raises(httpx.RemoteProtocolError):
            adapter.chat_call(messages_payload=payload)
        adapter.chat_call(messages_payload=payload)
        final = store.get_message(assistant.id)
    finally:
        asyncio.run_coroutine_threadsafe(client.aclose(), loop).result(10)
        loop.call_soon_threadsafe(loop.stop)
    assert len(calls) == 3
    assert held.content.endswith("\n\n") and held.content.strip()
    assert final.content == held.content + "Fixture reply"
    assert [block.text for block in final.thinking.blocks] == ["Cut turn reasoning"]
