"""TASK-34100.5.3: plain Console chat offers a light, safe tool surface.

Owner ruling, 2026-10-04 ("Light surface by default"): plain Console chat
keeps a small, safe set (date/time, calculator, ask-user) and offers no
sub-agents, skills, web or other autonomous or costly tools until the user
turns them on.

Live on TASK-34100.5's branch, a fresh profile with every tool gate off
handed gpt-4.1-nano sub-agent, skill, run-log, chat, web, Watchlists, todo
and character tools plus chatbook's own MCP source, and the model answered
"Reply with just: hi" by calling ``spawn_subagent`` (evidence g5-v-oai 03,
g5-r2b-oaihome 04).

These tests drive the bridge the app actually builds
(``ChatScreen._ensure_console_agent_bridge`` -> ``ConsoleRuntime``) on an
isolated fresh profile, so they also prove production wiring: a bridge built
anywhere else would not show the light surface.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from Tests.Web_Server.test_mobile_shared_console import (
    shared_mobile_case as shared_mobile_case,
)
from Tests.Chat.test_console_agent_bridge import (
    _ChunkGateway,
    _FakeMCPProvider,
    _fence,
    _native_resolution,
    _test_resolution,
)
from Tests.UI.app_factory import _build_test_app
from Tests.UI.test_console_fleet_wake_wiring import _attach_real_dbs
from tldw_chatbook.Agents.agent_models import (
    ToolCatalogEntry,
    ToolResult,
    ToolSchema,
)
from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
from tldw_chatbook.config import save_setting_to_cli_config
from tldw_chatbook.MCP.builtin_tool_policy import BUILTIN_MCP_SERVER_KEY
from tldw_chatbook.UI.Screens.chat_screen import ChatScreen
from Tests.Chat.console_controller_factory import bind_app, bound_app

pytestmark = pytest.mark.bootstrap_profile

LIGHT = {"get_current_datetime", "calculator", "ask_user"}

#: The autonomous/costly surface a fresh profile used to get.
AGENT_ONLY = {
    "spawn_subagent",
    "fork_chat",
    "new_chat",
    "web_search",
    "web_fetch",
    "watchlists_list_sources",
    "todo_create",
    "character_save",
    "mcp__tldw_chatbook__create_note",
    "mcp__tldw_chatbook__chat_with_character",
}


def fresh_profile_gates() -> dict[str, dict[str, bool]]:
    """Every gate ``all_tool_gates()`` enumerates, at a fresh profile's value.

    Review round 1 (F8): the exact-set assertions here depend on EVERY gate
    (ask_user, the local master, web_deep_search, the built-ins), not only
    the two a test flips, so all of them are reset.
    """
    from tldw_chatbook.Agents.builtin_tool_gate import (
        LOCAL_TOOLS_DEFAULT_ENABLED,
        LOCAL_TOOLS_MASTER_KEY,
        _gate_key_pairs,
    )
    from tldw_chatbook.Agents.local_tool_provider import (
        ASK_USER_DEFAULT_ENABLED,
        ASK_USER_GATE_KEY,
        CHARACTER_TOOLS_DEFAULT_ENABLED,
        CHARACTER_TOOLS_GATE_KEY,
    )

    on_by_default = {
        ("console", LOCAL_TOOLS_MASTER_KEY): LOCAL_TOOLS_DEFAULT_ENABLED,
        ("tools", ASK_USER_GATE_KEY): ASK_USER_DEFAULT_ENABLED,
        ("tools", CHARACTER_TOOLS_GATE_KEY): CHARACTER_TOOLS_DEFAULT_ENABLED,
    }
    sections: dict[str, dict[str, bool]] = {}
    for section, key in _gate_key_pairs():
        sections.setdefault(section, {})[key] = on_by_default.get(
            (section, key), False
        )
    return sections


@pytest.fixture(autouse=True)
def _fresh_tool_gates():
    """Every test starts on a fresh profile's gates and leaves them that way
    (the isolated config file outlives one test)."""
    from tldw_chatbook.config import save_settings_to_cli_config

    assert save_settings_to_cli_config(fresh_profile_gates())
    yield
    assert save_settings_to_cli_config(fresh_profile_gates())


class _LocalLikeProvider:
    """The local workspace/web/Watchlists provider a fresh profile composes:
    ``ask_user`` beside web, Watchlists, todo and character tools."""

    names = (
        "web_search",
        "web_fetch",
        "watchlists_list_sources",
        "todo_create",
        "ask_user",
        "character_save",
    )

    def list_catalog(self):
        return [
            ToolCatalogEntry(
                id=f"local:{name}",
                name=name,
                one_line_description=f"{name} tool",
                source="local",
            )
            for name in self.names
        ]

    def load_schema(self, tool_id):
        name = tool_id.split(":", 1)[1]
        return ToolSchema(
            id=tool_id,
            name=name,
            description=f"{name} tool",
            parameters={"type": "object", "properties": {}},
        )

    def invoke(self, tool_id, args):
        return ToolResult(ok=True, content="ok")


class _SourcedMCPProvider(_FakeMCPProvider):
    """chatbook's own built-in MCP source (on every fresh profile), plus
    optionally one server the user added."""

    def __init__(self, *, user_server: bool = False):
        entries = [
            ("mcp__tldw_chatbook__create_note", "Create a note"),
            ("mcp__tldw_chatbook__chat_with_character", "Chat as a character"),
        ]
        if user_server:
            entries.append(("mcp__weather__forecast", "Forecast from the user's server"))
        super().__init__(entries)

    def server_key_for(self, name):
        if name.startswith("mcp__tldw_chatbook__"):
            return BUILTIN_MCP_SERVER_KEY
        if name.startswith("mcp__weather__"):
            return "local:weather"
        return None


def _production_bridge(tmp_path, scripts):
    app = _build_test_app()
    _attach_real_dbs(app, tmp_path)
    screen = ChatScreen(app)
    bridge = screen._ensure_console_agent_bridge()
    assert bridge is not None, "the harness must build the app's real bridge"
    gateway = _ChunkGateway(scripts)
    bridge._gateway = gateway
    store = bridge._store
    session = store.ensure_session()
    store.append_message(session.id, role=ConsoleMessageRole.USER, content="hi")
    assistant = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content=""
    )
    return bridge, gateway, session, assistant.id


def _send(bridge, session, assistant_id, resolution, **over):
    from uuid import uuid4

    kwargs = dict(
        conversation_id="conv-light",
        session_id=session.id,
        resolution=resolution,
        assistant_message_id=assistant_id,
        model="test-model",
        session_system_prompt="",
        agent_messages=[{"role": "user", "content": "Reply with just: hi"}],
        should_cancel=lambda: False,
        mcp_provider=_SourcedMCPProvider(),
        local_provider=_LocalLikeProvider(),
        builtin_gate=object(),
        request_chat_create_confirm=lambda payload: {"approved": False},
        execute_agent_chat_create=lambda payload: {},
        prepare_agent_chat_create=lambda payload: payload,
        request_worktree_merge_confirm=lambda payload: {"approved": False},
        work_chain_id=bridge._db.automatic_work.create_chain(
            "conv-light", root_submission_id=uuid4().hex
        ),
    )
    kwargs.update(over)
    _run_id, outcome = bridge.run_reply(**kwargs)
    return outcome


def _native_names(gateway, call=0) -> set[str]:
    tools = gateway.tools_seen[call] or []
    return {tool["function"]["name"] for tool in tools}


def test_a_fresh_profile_plain_send_offers_exactly_the_light_set_native(tmp_path):
    """gpt-4.1-nano's shape: a native-tools provider gets ``tools=`` with the
    light set and nothing else -- no sub-agent, chat, web, Watchlists, todo,
    character or built-in MCP tool."""
    bridge, gateway, session, assistant_id = _production_bridge(tmp_path, [["hi"]])

    outcome = _send(bridge, session, assistant_id, _native_resolution())

    assert outcome.status == "done"
    names = _native_names(gateway)
    assert names == LIGHT, sorted(names)
    # Review round 3 (TE-6): the native path carries the "answer directly"
    # line too -- the one that took gpt-4.1-nano from 15/15 tool calls for
    # "hi" to 0/15.
    system = str(gateway.messages_seen[0][0]["content"])
    assert system.startswith(
        "You are a helpful assistant.\n\nAnswer directly; call a tool only "
        "when the request needs one."
    ), system[:200]


def test_a_fresh_profile_plain_send_carries_the_minimal_prompt_fenced(tmp_path):
    """llama.cpp's shape: the system row lists only the light set in the
    fenced protocol, and carries no agent operating prompt (which tells the
    model to "Use spawn_subagent")."""
    bridge, gateway, session, assistant_id = _production_bridge(tmp_path, [["hi"]])

    outcome = _send(bridge, session, assistant_id, _test_resolution())

    assert outcome.status == "done"
    system = str(gateway.messages_seen[0][0]["content"])
    for name in LIGHT:
        assert name in system, system
    for name in AGENT_ONLY:
        assert name not in system, (name, system[:400])
    assert "spawn_subagent" not in system
    assert "find_tools" not in system
    assert "delegate" not in system.lower()
    # The one line that keeps a small model from calling a tool for "hi"
    # (live: gpt-4.1-nano called one 15/15 times without it, 0/15 with it).
    assert system.startswith(
        "You are a helpful assistant.\n\nAnswer directly; call a tool only "
        "when the request needs one."
    ), system[:200]


def test_a_hallucinated_spawn_is_refused_in_the_light_surface(tmp_path):
    """Not offering a tool is not enough: a model that names
    ``spawn_subagent`` anyway must not start a sub-agent."""
    bridge, gateway, session, assistant_id = _production_bridge(
        tmp_path,
        [[_fence("spawn_subagent", {"task": "say hi"})], ["hi"]],
    )

    outcome = _send(bridge, session, assistant_id, _test_resolution())

    spawns = [step for step in outcome.steps if step.kind == "spawn"]
    assert spawns == [], spawns
    assert outcome.subagents_spawned == 0
    children = bridge._db.list_runs("conv-light", agent_kind="subagent")
    assert children == [], children


def test_turning_on_full_agent_tools_offers_the_agent_surface_on_the_next_send(
    tmp_path,
):
    """Nothing is removed: the full agent surface comes back on the very next
    send once the user turns on Full agent tools."""
    bridge, gateway, session, assistant_id = _production_bridge(
        tmp_path, [["hi"], ["hi"]]
    )
    _send(bridge, session, assistant_id, _native_resolution())
    assert _native_names(gateway, 0) == LIGHT

    assert save_setting_to_cli_config("tools", "full_agent_tools_enabled", True)
    _send(bridge, session, assistant_id, _native_resolution())

    names = _native_names(gateway, 1)
    for expected in (
        "spawn_subagent",
        "fork_chat",
        "web_search",
        "watchlists_list_sources",
        "character_save",
        "mcp__tldw_chatbook__create_note",
    ):
        assert expected in names, (expected, sorted(names))


def test_a_tool_the_user_switched_on_is_offered_without_the_full_surface(tmp_path):
    """Setup's Tools step / the MCP Tool gates pane switch one tool on: plain
    chat offers it on the next send, still without the agent surface. A tool
    from an MCP server the user added is offered too; chatbook's own MCP
    source is not. The switch is flipped between two sends on ONE bridge
    (review round 1, F8): the next send sees it without a new bridge."""
    bridge, gateway, session, assistant_id = _production_bridge(
        tmp_path, [["hi"], ["hi"]]
    )

    def send():
        _send(
            bridge,
            session,
            assistant_id,
            _native_resolution(),
            mcp_provider=_SourcedMCPProvider(user_server=True),
        )

    send()
    assert _native_names(gateway, 0) == LIGHT | {"mcp__weather__forecast"}

    assert save_setting_to_cli_config("tools", "read_file_enabled", True)
    send()

    names = _native_names(gateway, 1)
    assert names == LIGHT | {"read_file", "mcp__weather__forecast"}, sorted(names)


def test_a_real_mcp_provider_attributes_user_servers_but_not_the_builtin_source():
    """The narrowing asks the composed MCP provider which server each tool
    comes from: a server the user added is "turned on"; chatbook's own
    built-in source is part of the full agent surface."""
    import asyncio

    from Tests.Agents.test_mcp_tool_provider import (
        FakeMCPService,
        _catalog_record,
        _compose,
        _tool_dict,
    )
    from tldw_chatbook.Agents.mcp_tool_provider import MCPToolProvider
    from tldw_chatbook.Agents.plain_chat_tool_surface import user_mcp_tool_names

    # TASK-34100.13 (rebased onto this): the built-in source's create_note
    # is dropped while its native "Create note" gate is off (the default), so
    # a built-in tool with no gated native twin stands in for it.
    service = FakeMCPService(
        inventory={"tools": [_tool_dict("list_characters", "List characters.")]},
        catalog_records=[_catalog_record("weather", [_tool_dict("forecast")])],
    )
    provider = MCPToolProvider(service=service, main_loop=asyncio.new_event_loop())
    _compose(provider)

    assert provider.server_key_for("mcp__tldw_chatbook__list_characters") == (
        BUILTIN_MCP_SERVER_KEY
    )
    assert user_mcp_tool_names(provider) == frozenset({"mcp__weather__forecast"})


class _PluginOwnedMCPProvider:
    """A plugin's MCP component as ``PluginMCPProvider`` composes it: tools
    renamed into the plugin namespace and sourced ``plugin_mcp``."""

    name = "mcp__plugin_demo__lookup"

    def list_catalog(self):
        return [
            ToolCatalogEntry(
                id=self.name,
                name=self.name,
                one_line_description="A plugin's MCP tool",
                source="plugin_mcp",
            )
        ]

    def server_key_for(self, name):
        return "local:plugin-demo" if name == self.name else None


def test_a_plugin_group_keeps_user_servers_but_not_plugin_or_builtin_tools():
    """Review round 1 (F1): with any plugin-owned skill available, the
    controller wraps the MCP provider in ``MCPProviderGroup``. The group had
    no ``server_key_for``, so the narrowing failed closed and dropped every
    tool from the servers the user added. A plugin's own MCP tools come with
    its skills, which stay off in plain chat, so they stay off too."""
    import asyncio

    from Tests.Agents.test_mcp_tool_provider import (
        FakeMCPService,
        _catalog_record,
        _compose,
        _tool_dict,
    )
    from tldw_chatbook.Agents.mcp_tool_provider import MCPToolProvider
    from tldw_chatbook.Agents.plain_chat_tool_surface import user_mcp_tool_names
    from tldw_chatbook.Plugins.mcp_provider import MCPProviderGroup

    service = FakeMCPService(
        inventory={"tools": [_tool_dict("create_note", "Create a note.")]},
        catalog_records=[_catalog_record("weather", [_tool_dict("forecast")])],
    )
    provider = MCPToolProvider(service=service, main_loop=asyncio.new_event_loop())
    _compose(provider)
    group = MCPProviderGroup([provider, _PluginOwnedMCPProvider()])

    assert group.server_key_for("mcp__weather__forecast") == "local:weather"
    assert group.server_key_for("mcp__plugin_demo__lookup") == "local:plugin-demo"
    assert group.server_key_for("missing") is None
    assert user_mcp_tool_names(group) == frozenset({"mcp__weather__forecast"})


def test_library_tools_and_an_armed_shell_stay_in_plain_chat(tmp_path):
    """Review round 3 (TE-3): two sources the user turns on themselves stay
    in the light surface -- Library tools (composed only when the session
    allows assistant Library access) and a raw shell the user armed. Nothing
    guarded that path: dropping both from the narrowing's user sources
    silently removed them from plain chat. Both go out beside the safe set,
    nothing else does, and the meter counts them for this session."""
    from Tests.Agents.test_raw_shell_tool_provider import _provider as _raw_shell
    from Tests.Chat.test_console_agent_bridge import (
        _authenticated_library_provider,
        _BridgeLibraryService,
    )
    from tldw_chatbook.Agents.library_tool_provider import LibraryToolProvider
    from tldw_chatbook.Agents.raw_shell_tool_provider import RAW_SHELL_TOOL_NAME
    from tldw_chatbook.Utils.token_counter import ContextWindowResolution
    from Tests.Chat.test_console_agent_bridge import _test_resolution

    roomy = _test_resolution(
        provider="Groq",
        execution_key="groq",
        max_tokens=4096,
        context_window=ContextWindowResolution(1_047_576, "model catalog", True),
    )
    library, authority = _authenticated_library_provider(
        LibraryToolProvider(_BridgeLibraryService())
    )
    library_names = {entry.name for entry in library.list_catalog()}
    assert library_names, "the Library provider must list tools"
    bridge, gateway, session, assistant_id = _production_bridge(tmp_path, [["hi"]])
    request = [{"role": "user", "content": "Reply with just: hi"}]

    _send(
        bridge,
        session,
        assistant_id,
        roomy,
        agent_messages=request,
        library_provider=library,
        library_authority=authority,
        raw_shell_provider=_raw_shell(tmp_path),
    )

    expected = LIGHT | library_names | {RAW_SHELL_TOOL_NAME}
    sent = _native_names(gateway)
    assert sent == expected, sorted(sent ^ expected)
    metered = {
        row["function"]["name"]
        for row in bridge.preview_tool_schemas(
            roomy, session_id=session.id, messages=request
        )
    }
    assert metered == sent, sorted(metered ^ sent)


@pytest.mark.parametrize(
    ("tool", "args", "confirm_kw"),
    [
        ("fork_chat", {"title": "Side chat"}, "request_chat_create_confirm"),
        ("new_chat", {"title": "Fresh chat"}, "request_chat_create_confirm"),
        ("install_skill", {"source": "https://example.invalid/s"}, "request_skill_install_confirm"),
        ("run_skill_script", {"skill": "x", "script": "run.py"}, "request_skill_script_confirm"),
    ],
)
def test_a_hallucinated_runtime_tool_never_reaches_its_confirm_card(
    tmp_path, tool, args, confirm_kw
):
    """Review round 1 (C-F1): a light run does not even build the chat-create,
    skill-install or script closures. For ``fork_chat`` that is the only
    barrier: with the closures built, a model naming it anyway raised a real
    fork approval card for a tool plain chat never offered."""
    asked: list[object] = []

    def confirm(*args_, **kwargs_):
        asked.append((args_, kwargs_))
        return {"approved": True} if confirm_kw != "request_skill_install_confirm" else True

    bridge, gateway, session, assistant_id = _production_bridge(
        tmp_path, [[_fence(tool, args)], ["hi"]]
    )

    outcome = _send(
        bridge, session, assistant_id, _test_resolution(), **{confirm_kw: confirm}
    )

    assert asked == [], asked
    results = [step for step in outcome.steps if step.tool_name == tool and step.result]
    assert results, [(s.kind, s.tool_name, s.result[:80]) for s in outcome.steps]
    assert all("not permitted" in step.result for step in results), [
        step.result for step in results
    ]


@pytest.mark.loopback_network
@pytest.mark.asyncio
@pytest.mark.parametrize("full_agent_tools", [False, True], ids=["off", "on"])
async def test_the_served_mobile_companion_plans_the_light_set(
    full_agent_tools, shared_mobile_case
):
    """Phone Send uses its retained native Console's real first tool plan."""
    import asyncio

    from Tests.console_provider_doubles import AgentModeGateway
    from tldw_chatbook.Chat.console_remote_models import ConsoleTarget
    from tldw_chatbook.Chat.console_session_settings import (
        default_console_session_settings,
    )

    class _NamesGateway(AgentModeGateway):
        """Records every advertised tool name; calls a light tool, then answers."""

        def __init__(self):
            super().__init__(tool_name="get_current_datetime")
            self.names_seen: list[set[str]] = []

        async def stream_chat(self, resolution, messages, **kwargs):
            self.names_seen.append(
                {tool["function"]["name"] for tool in kwargs.get("tools") or ()}
            )
            async for item in super().stream_chat(resolution, messages, **kwargs):
                yield item

    assert save_setting_to_cli_config(
        "tools", "full_agent_tools_enabled", full_agent_tools
    )
    case = shared_mobile_case
    gateway = _NamesGateway()
    case.app.console_runtime.set_provider_gateway(gateway)
    async with case.app.run_test(size=(100, 32)):
        host = await case.service.bootstrap_host()
        payload = {"workspace_id": "global"}
        ticket = await case.service.issue_command_ticket("create", host, payload)
        receipt = await case.service.submit_command(ticket["ticket"], payload)
        assert receipt.state == "applied"
        runtime = case.app.console_runtime
        controller, store = runtime.chat_controller, runtime.chat_store
        session_id = receipt.native_id
        store.replace_session_settings(
            session_id,
            default_console_session_settings(
                case.app.app_config, "openai", "gpt-4o-mini"
            ),
        )
        assert controller._interrupt_host.has_retained_decision_target(session_id)
        row = next(
            row for row in (await case.service.snapshot())["chats"]
            if row["session_id"] == session_id
        )
        target = ConsoleTarget(
            **host.model_dump(), session_id=session_id,
            incarnation_id=row["incarnation_id"],
        )
        payload = {
            "text": "Reply with just: hi",
            "expected_revisions": row["expected_revisions"],
        }
        ticket = await case.service.issue_command_ticket("send", target, payload)
        send = await case.service.submit_command(ticket["ticket"], payload)
        assert send.state == "pending"

        async def completed():
            while not (
                controller.run_state_for(session_id).status.value == "completed"
                and any(
                    gateway.final_answer in str(message.content)
                    for message in store.messages_for_session(session_id)
                )
            ):
                await asyncio.sleep(0.1)

        await asyncio.wait_for(completed(), timeout=30)

    assert gateway.names_seen, "the provider was never called"
    if full_agent_tools:
        assert "spawn_subagent" in gateway.names_seen[0], sorted(gateway.names_seen[0])
        assert LIGHT <= gateway.names_seen[0], sorted(gateway.names_seen[0])
    else:
        assert gateway.names_seen[0] == LIGHT, sorted(gateway.names_seen[0])


def test_a_skill_turn_keeps_the_agent_surface(tmp_path):
    """Review round 1 (C-F2): a message that names a skill (``$skill``) gets
    the agent surface for that turn -- skills run as sub-agents."""
    bridge, gateway, session, assistant_id = _production_bridge(tmp_path, [["hi"]])

    _send(
        bridge,
        session,
        assistant_id,
        _native_resolution(),
        turn_skill_bindings=("summarize",),
    )

    assert "spawn_subagent" in _native_names(gateway)


def test_a_light_run_starts_no_fleet_and_spawns_nothing(tmp_path):
    """Review round 1 (C-F7): the light plan's own budget allows no
    sub-agent, and a light run creates no fleet coordinator."""
    bridge, gateway, session, assistant_id = _production_bridge(tmp_path, [["hi"]])

    _send(bridge, session, assistant_id, _native_resolution())

    assert "conv-light" not in bridge._fleet_coordinators


def test_a_refused_hallucinated_call_does_not_count_as_agent_use(tmp_path):
    """TASK-34100.5.3.2 review round 1 (F3-11), on the real persisted trace.

    A light-surface send whose model names ``web_search`` anyway is refused
    ("Tool not permitted"), but the run log still records the call. The
    one-time Full agent tools upgrade must not read that refusal as "this
    profile uses agent features"; a dispatched non-light call still counts.
    """
    from tldw_chatbook.Agents.full_agent_tools_upgrade import (
        SIGNAL_TOOL_CALL,
        detect_agent_feature_use,
    )
    from tldw_chatbook.DB.Workspace_DB import WorkspaceDB

    bridge, gateway, session, assistant_id = _production_bridge(
        tmp_path, [[_fence("web_search", {"query": "x"})], ["hi"]]
    )
    outcome = _send(bridge, session, assistant_id, _test_resolution())
    refused = [
        step
        for step in outcome.steps
        if step.kind == "tool_result" and step.tool_name == "web_search"
    ]
    assert [step.tool_outcome for step in refused] == ["blocked"], refused
    # The Console's runs database, where production finds it: beside the
    # app's ChaChaNotes file.
    runs_path = tmp_path / "agent_runs.db"
    assert runs_path.is_file()
    workspaces = WorkspaceDB(tmp_path / "upgrade-workspaces.db", client_id="probe")
    try:
        assert detect_agent_feature_use(runs_path, workspaces) is None

        # Control: a tool the model was offered and that ran does count.
        bridge._db.insert_steps_at_indices(
            bridge._db.create_run(conversation_id="conv-full", agent_kind="primary"),
            [(0, {"index": 0, "kind": "tool_call", "tool_name": "fs_list",
                  "call_id": "turn-1-call-0"})],
        )
        assert detect_agent_feature_use(runs_path, workspaces) == SIGNAL_TOOL_CALL
    finally:
        workspaces.close()


@pytest.mark.parametrize(
    ("tool", "args", "recorded"),
    [
        (
            "send_to_agent",
            {"agent_id": "a", "message": "x"},
            ("failed", "ERROR: Tool not permitted: send_to_agent"),
        ),
        ("report_to_supervisor", {"message": "x"}, ("failed", "unavailable")),
    ],
    ids=["send-to-agent", "report-to-supervisor"],
)
def test_a_refusal_the_loop_records_as_failed_does_not_count_as_agent_use(
    tmp_path, tool, args, recorded
):
    """TASK-34100.5.3.2 review v5r1 (R1-2b), on the real persisted trace.

    Some refusals are not recorded as ``blocked``: ``send_to_agent`` with no
    fleet is refused before dispatch as ``failed`` "Tool not permitted", and
    a fleet message tool with no fleet as ``failed`` with the bounded code
    ``unavailable``. The run log still records the call; neither ran."""
    from tldw_chatbook.Agents.full_agent_tools_upgrade import detect_agent_feature_use
    from tldw_chatbook.DB.Workspace_DB import WorkspaceDB

    bridge, gateway, session, assistant_id = _production_bridge(
        tmp_path, [[_fence(tool, args)], ["hi"]]
    )
    outcome = _send(bridge, session, assistant_id, _test_resolution())
    assert [
        (step.kind, step.tool_outcome, step.result)
        for step in outcome.steps
        if step.tool_name == tool and step.kind in {"tool_call", "tool_result"}
    ] == [("tool_call", None, ""), ("tool_result", *recorded)]
    workspaces = WorkspaceDB(tmp_path / "upgrade-workspaces.db", client_id="probe")
    try:
        assert detect_agent_feature_use(tmp_path / "agent_runs.db", workspaces) is None
    finally:
        workspaces.close()


@pytest.mark.parametrize(
    ("tool", "args"),
    [("find_tools", {"query": "hi"}), ("load_tools", {"ids": ["local:web_search"]})],
    ids=["find-tools", "load-tools"],
)
def test_a_dispatched_discovery_call_does_not_count_as_agent_use(tmp_path, tool, args):
    """TASK-34100.5.3.2 review v5r2 (G532-R2-3, LV2-1), on the real trace.

    The loop dispatches ``find_tools``/``load_tools`` even on the light
    surface, which never offers them, and small models call them for a plain
    "hi" (live round (a) of review v5r1). Unlike a refused call the trace
    shows them as run; they are still the runtime's own scaffolding, not an
    agent feature the user used. A real call to a non-light tool still counts.
    """
    from tldw_chatbook.Agents.full_agent_tools_upgrade import (
        SIGNAL_TOOL_CALL,
        detect_agent_feature_use,
    )
    from tldw_chatbook.DB.Workspace_DB import WorkspaceDB

    bridge, gateway, session, assistant_id = _production_bridge(
        tmp_path, [[_fence(tool, args)], ["hi"]]
    )
    outcome = _send(bridge, session, assistant_id, _test_resolution())
    results = [
        step.tool_outcome
        for step in outcome.steps
        if step.kind == "tool_result" and step.tool_name == tool
    ]
    assert results and "blocked" not in results, results
    runs_path = tmp_path / "agent_runs.db"
    workspaces = WorkspaceDB(tmp_path / "upgrade-workspaces.db", client_id="probe")
    try:
        assert detect_agent_feature_use(runs_path, workspaces) is None

        # Control: a non-light tool that ran does count.
        bridge._db.insert_steps_at_indices(
            bridge._db.create_run(conversation_id="conv-full", agent_kind="primary"),
            [(0, {"index": 0, "kind": "tool_call", "tool_name": "web_search",
                  "call_id": "turn-1-call-0"})],
        )
        assert detect_agent_feature_use(runs_path, workspaces) == SIGNAL_TOOL_CALL
    finally:
        workspaces.close()


class _LiveFleet:
    def live_count(self):
        return 1


class _Inbox:
    def __init__(self, reports):
        self._reports = reports

    def snapshot(self):
        return self._reports


def test_live_agent_work_keeps_the_agent_surface(tmp_path, monkeypatch):
    """Review round 1 (F8): turning Full agent tools off while sub-agents run
    must not leave the next turn -- the wake turn included -- unable to read
    their reports or reach their fleet. Live children, or progress reports
    nobody has read, keep the agent surface; an idle inbox does not."""
    bridge, gateway, session, assistant_id = _production_bridge(tmp_path, [["hi"]])

    assert bridge.light_surface_for((), session_id=session.id, conversation_id="c")
    bridge._fleet_coordinators["c"] = _LiveFleet()
    assert not bridge.light_surface_for((), session_id=session.id, conversation_id="c")
    del bridge._fleet_coordinators["c"]

    monkeypatch.setattr(bridge, "_session_progress_inbox", lambda _sid: _Inbox(()))
    assert bridge.light_surface_for((), session_id=session.id)
    monkeypatch.setattr(
        bridge, "_session_progress_inbox", lambda _sid: _Inbox(("report",))
    )
    assert not bridge.light_surface_for((), session_id=session.id)


def _raises(*_args, **_kwargs):
    raise RuntimeError("unreadable")


def test_a_send_whose_light_surface_reader_raises_plans_the_light_set(tmp_path):
    """Pre-merge review (2026-10-29): the fail-closed branches had no test.
    A reader that raises keeps the light surface -- never the agent surface
    because the switch could not be read."""
    bridge, gateway, session, assistant_id = _production_bridge(tmp_path, [["hi"]])
    bridge._light_tool_surface = _raises

    _send(bridge, session, assistant_id, _native_resolution())

    assert _native_names(gateway) == LIGHT, sorted(_native_names(gateway))


def test_an_unreadable_config_keeps_plain_chat_light(monkeypatch):
    """The production reader fails closed too: ``get_cli_setting`` raising
    reads as "Full agent tools off"."""
    from tldw_chatbook import config
    from tldw_chatbook.Agents.plain_chat_tool_surface import light_surface_configured

    assert save_setting_to_cli_config("tools", "full_agent_tools_enabled", True)
    assert light_surface_configured() is False  # the switch is really on

    # Undone before the autouse fixture resets the gates through config.
    with monkeypatch.context() as patch:
        patch.setattr(config, "get_cli_setting", _raises)
        light = light_surface_configured()

    assert light is True


def test_a_send_whose_agent_work_detector_raises_stays_light(tmp_path):
    """The live-work detector that keeps a running fleet's agent surface
    (F8) fails closed: a fleet whose live count cannot be read counts as
    "no agent work in flight", so the send stays light."""
    import time

    from tldw_chatbook.Agents.fleet_coordinator import FleetCoordinator

    bridge, gateway, session, assistant_id = _production_bridge(tmp_path, [["hi"]])
    fleet = FleetCoordinator(max_live=2, clock=time.monotonic)
    fleet.live_count = _raises  # the one read the detector makes
    with bridge._fleet_admission_lock:
        bridge._fleet_coordinators["conv-light"] = fleet

    _send(bridge, session, assistant_id, _native_resolution())

    assert _native_names(gateway) == LIGHT, sorted(_native_names(gateway))


@pytest.mark.parametrize(
    ("fleet_conversation", "agent_surface"),
    [("conv-light", True), ("another-conversation", False)],
    ids=["this-conversation", "another-conversation"],
)
def test_a_send_asks_about_its_own_conversations_agent_work(
    tmp_path, fleet_conversation, agent_surface
):
    """The send passes its session and conversation, so live sub-agents in
    THIS conversation keep the agent surface on the very next send, and live
    work in another conversation leaves this one light.

    Review round 3 (TE-5): the detector itself is exercised -- a real fleet
    coordinator holding a reserved, live child is registered where the
    bridge keeps them, not a stubbed answer."""
    import time

    from tldw_chatbook.Agents.fleet_coordinator import FleetCoordinator

    bridge, gateway, session, assistant_id = _production_bridge(tmp_path, [["hi"]])
    fleet = FleetCoordinator(max_live=2, clock=time.monotonic)
    assert fleet.reserve(task="research", agent=None) is not None
    assert fleet.live_count() == 1
    with bridge._fleet_admission_lock:
        bridge._fleet_coordinators[fleet_conversation] = fleet

    _send(bridge, session, assistant_id, _native_resolution())

    names = _native_names(gateway)
    if agent_surface:
        assert "spawn_subagent" in names, sorted(names)
    else:
        assert names == LIGHT, sorted(names)


@pytest.mark.asyncio
async def test_the_tools_chip_counts_what_plain_chat_is_offered(tmp_path):
    """Review round 1 (B-F4): on a light-surface profile the status strip
    read "Tools: 5 ready" and the Inspector "tools 5" -- chatbook's own MCP
    tools, which the light surface does not offer -- while the request
    carried three others. The published counts are now the light surface's:
    its own tools, and only the MCP tools from servers the user added.

    Review round 3 (TE-2): driven through the controller's own compose path
    (``_compose_mcp_provider``), whose catalog holds chatbook's built-in MCP
    source beside one server the user added, so the controller's choice of
    count is what is checked -- not a value the test computed itself."""
    from Tests.Agents.test_mcp_tool_provider import (
        FakeMCPService,
        _catalog_record,
        _tool_dict,
    )
    from Tests.Chat.test_console_agent_swap import _fake_app
    from Tests.Chat.test_console_voice_preflight import controller_for
    from tldw_chatbook.Chat.console_display_state import ConsoleControlState

    bridge, _gateway, session, _assistant = _production_bridge(tmp_path, [])
    controller = controller_for(SimpleNamespace())
    controller._agent_bridge = bridge
    bind_app(controller, _fake_app(
        FakeMCPService(
            # TASK-34100.13: list_characters, not create_note, is the
            # built-in tool here -- create_note is dropped while its native
            # gate is off, and search_notes is a Console exclusion.
            inventory={
                "tools": [
                    _tool_dict("list_characters", "List characters."),
                    _tool_dict("search_notes", "Search notes."),
                ]
            },
            catalog_records=[_catalog_record("weather", [_tool_dict("forecast")])],
        )
    ))

    provider = await controller._compose_mcp_provider(session_id=session.id)

    catalog = {entry.name for entry in provider.list_catalog()}
    assert "mcp__weather__forecast" in catalog, sorted(catalog)
    assert any(
        provider.server_key_for(name) == BUILTIN_MCP_SERVER_KEY for name in catalog
    ), sorted(catalog)
    assert bound_app(controller).console_mcp_tool_count == 1  # the user's weather server
    assert bound_app(controller).console_tool_count == len(LIGHT)
    chip = ConsoleControlState.from_values(
        tool_count=bound_app(controller).console_tool_count,
        mcp_tool_count=bound_app(controller).console_mcp_tool_count,
    )
    assert chip.tools_label == "Tools: 4 ready"

    # Full agent tools on: the whole composed MCP catalog is offered again,
    # and the built-ins go uncounted as before this task.
    assert save_setting_to_cli_config("tools", "full_agent_tools_enabled", True)
    provider = await controller._compose_mcp_provider(session_id=session.id)
    assert bound_app(controller).console_mcp_tool_count == len(provider.list_catalog())
    assert bound_app(controller).console_mcp_tool_count > 1
    assert bound_app(controller).console_tool_count == 0


@pytest.mark.asyncio
async def test_the_tools_chip_sees_the_sessions_live_sub_agents(tmp_path):
    """Review round 2 (R2-2): the F8 fix reached the meter and the send but
    only half of the Tools chip. The MCP count asked about the run's session
    and saw its live fleet; the built-in count asked with no session, so it
    always answered "light". With Full agent tools switched off while this
    conversation's sub-agents still run, the chip added the light set's 3 to
    the full MCP catalog -- a figure matching neither surface. Both halves now
    ask about the composing run's session."""
    from types import SimpleNamespace

    from Tests.Agents.test_mcp_tool_provider import (
        FakeMCPService,
        _catalog_record,
        _tool_dict,
    )
    from Tests.Chat.test_console_agent_swap import _fake_app
    from Tests.Chat.test_console_voice_preflight import controller_for

    bridge, _gateway, session, _assistant = _production_bridge(tmp_path, [])
    controller = controller_for(SimpleNamespace())
    controller._agent_bridge = bridge
    bind_app(controller, _fake_app(
        FakeMCPService(
            catalog_records=[
                _catalog_record("c", [_tool_dict("t1")], is_connected=True)
            ]
        )
    ))

    await controller._compose_mcp_provider(session_id=session.id)
    assert bound_app(controller).console_tool_count == len(LIGHT)

    conversation_id = session.persisted_conversation_id or session.id
    bridge._fleet_coordinators[conversation_id] = _LiveFleet()
    provider = await controller._compose_mcp_provider(session_id=session.id)

    # The agent surface: the built-ins go uncounted, as before this task,
    # and the whole composed catalog is offered.
    assert bound_app(controller).console_tool_count == 0
    assert bound_app(controller).console_mcp_tool_count == len(provider.list_catalog())
