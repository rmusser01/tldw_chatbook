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

import re
from types import SimpleNamespace

import pytest

from Tests.Web_Server.test_mobile_shared_console import (
    shared_mobile_case as shared_mobile_case,
)
from Tests.Chat.test_console_agent_bridge import (
    _ChunkGateway,
    _FakeBuiltinGateForRegistry,
    _FakeMCPProvider,
    _fence,
    _native_calls,
    _native_resolution,
    _test_resolution,
)
from Tests.Chat.test_goal_conversation_provisioning import stores as _stores_fixture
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

#: The goal-run stores (TASK-34100.5.3.3's goal-iteration case, below).
stores = _stores_fixture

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

    offers = []
    outcome = _send(
        bridge,
        session,
        assistant_id,
        _native_resolution(),
        on_request_tools=lambda runtime, catalog: offers.append((runtime, catalog)),
    )

    (offer,) = offers
    assert offer[0] == ()
    assert set(offer[1]) == LIGHT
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

    offers = []
    outcome = _send(
        bridge,
        session,
        assistant_id,
        _test_resolution(),
        on_request_tools=lambda runtime, catalog: offers.append((runtime, catalog)),
    )

    (offer,) = offers
    assert offer[0] == ()
    assert set(offer[1]) == LIGHT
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

    Small models call ``find_tools``/``load_tools`` for a plain "hi" (live
    round (a) of review v5r1), though the light surface never offers them.
    Since 704454a45e a reviewed Console run refuses them before they run
    (pinned below, in the TASK-34100.5.3.3 section). This send has no
    review hook, so it still dispatches them, as runs recorded before that
    commit did: the trace shows them as run, and they are still the
    runtime's own scaffolding, not an agent feature the user used. A real
    call to a non-light tool still counts.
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


# ----------------------------------------------------------------------------
# TASK-34100.5.3.3: a runtime tool the turn did not offer is refused before it runs.
#
# With Full agent tools off, a plain Console send offers only the light set
# (ask_user, calculator, get_current_datetime). Small models still call the
# runtime's own tools for a plain "hi": live, a 0.5B model called find_tools
# 5 times and load_tools 6 times (TASK-34100.5.3.2). Since 704454a45e
# (TASK-44532), a reviewed Console run sends every call outside the turn's
# offered runtime schemas to the availability check, which answers
# "Tool not permitted: <name>" before approval and before the runtime's own
# handler, so the call records no ``tool_call`` step and returns no catalog.
#
# Every Console send has a review hook (``console_agent_reply`` builds one with
# ``build_tool_review_hook``, which always returns a callable), so these tests
# drive the production bridge's ``run_reply`` with one. Without a hook the test
# would measure the harness, not the product: an unhooked run still dispatches.
#
# The turns that DO offer these tools keep them, so the refusal never blocks
# real agent work:
#
# * Full agent tools on with a discovery plan (the tools do not all fit
#   directly): find_tools answers from the catalog and load_tools loads;
# * a ``$skill`` turn on a light profile, which keeps the agent surface;
# * a goal iteration, whose reviewed launch selected its own tools;
# * search_run_log on a Full-agent-tools send with the run log active.
#
# Each case names its tools explicitly rather than parametrizing over
# ``RUNTIME_TOOL_NAMES``, so a new runtime tool is a deliberate addition here.
# ----------------------------------------------------------------------------


def _review_nothing(calls, *_rest):
    """The shape of the Console's review hook, approving nothing extra."""
    return {}


def _tool_trace(outcome, tool):
    return [
        (step.kind, step.tool_outcome, step.result)
        for step in outcome.steps
        if step.tool_name == tool and step.kind in {"tool_call", "tool_result"}
    ]


def _fed_back(gateway, call):
    """Everything the model was sent on request ``call``, as one string."""
    return "\n".join(str(message.get("content")) for message in gateway.messages_seen[call])


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("find_tools", {"query": "web"}),
        ("load_tools", {"ids": ["local:web_search"]}),
        ("search_run_log", {"contains": "hi"}),
        ("run_log_stats", {}),
        ("run_log_slice", {"from_record": 1}),
    ],
    ids=["find-tools", "load-tools", "search-run-log", "run-log-stats", "run-log-slice"],
)
def test_the_light_surface_refuses_a_runtime_tool_it_did_not_offer(
    tmp_path, tool, args
):
    bridge, gateway, session, assistant_id = _production_bridge(
        tmp_path, [[_fence(tool, args)], ["hi"]]
    )

    outcome = _send(
        bridge,
        session,
        assistant_id,
        _test_resolution(),
        review_tool_calls=_review_nothing,
    )

    system = _fed_back(gateway, 0)
    assert tool not in system, system[:400]  # the turn never offered it
    assert _tool_trace(outcome, tool) == [
        ("tool_result", "blocked", f"ERROR: Tool not permitted: {tool}")
    ]
    # Nothing ran: the model's next request carries the refusal as the call's
    # whole result -- no catalog line, no loaded schema, no log record.
    marker = f"Tool result for {tool}:"
    follow_up = _fed_back(gateway, 1)
    assert marker in follow_up, follow_up[-600:]
    result = follow_up.split(marker, 1)[1].strip()
    assert result == f"ERROR: Tool not permitted: {tool}", result
    assert outcome.status == "done"


def _fenced_names(gateway, call) -> list[str]:
    """The tools the fenced protocol's system row lists on request ``call``."""
    system = str(gateway.messages_seen[call][0]["content"])
    return re.findall(r'^  "name": "([^"]+)"', system, re.MULTILINE)


def test_a_refused_load_tools_leaves_the_light_working_set_alone(tmp_path):
    """The ``load-tools`` case above names ``local:web_search``, which fails
    to load even when dispatched ("invalid tool ids"), so it cannot show that
    nothing loads. A light tool's id does load when dispatched, and a load
    replaces the working set: with 704454a45e's wiring undone, this call
    answered "loaded: ask_user" and the next request listed only ask_user.
    Refused, the next request lists exactly the tools the first did."""
    bridge, gateway, session, assistant_id = _production_bridge(
        tmp_path, [[_fence("load_tools", {"ids": ["local:ask_user"]})], ["hi"]]
    )

    outcome = _send(
        bridge,
        session,
        assistant_id,
        _test_resolution(),
        review_tool_calls=_review_nothing,
    )

    assert _tool_trace(outcome, "load_tools") == [
        ("tool_result", "blocked", "ERROR: Tool not permitted: load_tools")
    ]
    first = _fenced_names(gateway, 0)
    assert set(first) == LIGHT, first
    assert _fenced_names(gateway, 1) == first
    assert outcome.status == "done"


def test_the_light_surface_refuses_an_unoffered_native_tool_call(tmp_path):
    """The cases above use the fenced protocol. A native-tools provider
    (OpenAI-style ``tool_calls``) whose call names an unoffered runtime tool
    is refused the same way: no ``tool_call`` step, the refusal is the tool
    message's whole content, and the next request offers the light set."""
    bridge, gateway, session, assistant_id = _production_bridge(
        tmp_path, [[_native_calls("find_tools", {"query": "web"})], ["hi"]]
    )

    outcome = _send(
        bridge,
        session,
        assistant_id,
        _native_resolution(),
        review_tool_calls=_review_nothing,
    )

    assert _native_names(gateway, 0) == LIGHT  # find_tools never offered
    assert _tool_trace(outcome, "find_tools") == [
        ("tool_result", "blocked", "ERROR: Tool not permitted: find_tools")
    ]
    reply = gateway.messages_seen[1][-1]
    assert reply["role"] == "tool", reply
    assert reply["content"] == "ERROR: Tool not permitted: find_tools", reply
    assert _native_names(gateway, 1) == LIGHT
    assert outcome.status == "done"


def test_a_light_tool_still_runs_beside_the_refusal(tmp_path):
    """Control: the hook refuses only what the turn did not offer."""
    bridge, gateway, session, assistant_id = _production_bridge(
        tmp_path, [[_fence("calculator", {"expression": "6*7"})], ["42"]]
    )

    outcome = _send(
        bridge,
        session,
        assistant_id,
        _test_resolution(),
        review_tool_calls=_review_nothing,
        builtin_gate=_FakeBuiltinGateForRegistry(refuse=False),
    )

    trace = _tool_trace(outcome, "calculator")
    assert [kind for kind, _outcome, _result in trace] == ["tool_call", "tool_result"]
    assert trace[1][1] == "success" and "42" in trace[1][2], trace


class _WideMCPProvider(_FakeMCPProvider):
    """A server the user added, with more tools than fit a request directly.

    ``test-model`` plans on a 32,000-token window, so direct disclosure gets
    3,200 tokens; these 120 schemas do not fit and the send plans discovery,
    which offers find_tools and load_tools (TASK-45541: a plan whose tools all
    fit directly does not offer them)."""

    def __init__(self, count=120):
        super().__init__(
            (f"mcp__wide__tool_{index:03d}", "Look up one record. " * 12)
            for index in range(count)
        )

    def load_schema(self, tool_id):
        from tldw_chatbook.Agents.agent_models import ToolSchema

        return ToolSchema(
            id=tool_id,
            name=tool_id,
            description="Look up one record in the wide server. " * 20,
            parameters={
                "type": "object",
                "properties": {
                    f"field_{n}": {"type": "string", "description": "A field. " * 10}
                    for n in range(8)
                },
            },
        )

    def server_key_for(self, name):
        return "local:wide"


def _discovery_send(tmp_path, **over):
    bridge, gateway, session, assistant_id = _production_bridge(
        tmp_path,
        [
            [_fence("find_tools", {"query": "record"})],
            [_fence("load_tools", {"ids": ["mcp__wide__tool_001"]})],
            ["done"],
        ],
    )
    outcome = _send(
        bridge,
        session,
        assistant_id,
        _test_resolution(),
        mcp_provider=_WideMCPProvider(),
        review_tool_calls=_review_nothing,
        **over,
    )
    return gateway, outcome


def _assert_discovery_dispatched(gateway, outcome):
    assert "find_tools" in _fed_back(gateway, 0)  # offered on this turn
    found = _tool_trace(outcome, "find_tools")
    assert [(kind, result_outcome) for kind, result_outcome, _ in found] == [
        ("tool_call", None),
        ("tool_result", "success"),
    ], found
    assert "mcp__wide__tool_000" in found[1][2], found[1][2][:300]  # the catalog
    loaded = _tool_trace(outcome, "load_tools")
    assert loaded == [
        ("tool_call", None, ""),
        ("tool_result", "success", "loaded: mcp__wide__tool_001"),
    ], loaded
    # The loaded tool is disclosed on the next request.
    assert "mcp__wide__tool_001" in _fed_back(gateway, 2)
    assert outcome.status == "done"


def test_full_agent_tools_in_discovery_mode_dispatches_find_and_load(tmp_path):
    """AC#2: with Full agent tools on and more tools than fit, the turn offers
    find_tools/load_tools, and both run exactly as before 704454a45e."""
    assert save_setting_to_cli_config("tools", "full_agent_tools_enabled", True)

    gateway, outcome = _discovery_send(tmp_path)

    _assert_discovery_dispatched(gateway, outcome)


def test_full_agent_tools_with_a_direct_plan_refuses_unoffered_find_tools(tmp_path):
    """Current behaviour, pending the owner (TASK-34100.5.3.3.4).

    With Full agent tools on and every tool fitting directly, the plan does
    not offer find_tools/load_tools (TASK-45541), so since 704454a45e a call
    to them is refused exactly as on the light surface; before it, the call
    dispatched. TASK-45541 kept the refusal on purpose. Option A (keep it) is
    recommended, pending the owner; TASK-34100.5.3.3's Implementation Notes
    give the reasoning. If the owner picks option B (the full surface
    dispatches unoffered find/load again), this pin is meant to flip with
    that change, not silently.
    """
    assert save_setting_to_cli_config("tools", "full_agent_tools_enabled", True)
    bridge, gateway, session, assistant_id = _production_bridge(
        tmp_path, [[_fence("find_tools", {"query": "web"})], ["hi"]]
    )

    outcome = _send(
        bridge,
        session,
        assistant_id,
        _test_resolution(),
        review_tool_calls=_review_nothing,
    )

    assert "find_tools" not in _fed_back(gateway, 0)  # direct plan: not offered
    assert _tool_trace(outcome, "find_tools") == [
        ("tool_result", "blocked", "ERROR: Tool not permitted: find_tools")
    ]
    assert outcome.status == "done"


def test_a_skill_turn_on_a_light_profile_keeps_find_and_load(tmp_path):
    """AC#2: a ``$skill`` turn keeps the agent surface on a light profile
    (``light_surface_for`` answers False for bound skills), so its discovery
    plan offers find/load and they run."""
    gateway, outcome = _discovery_send(tmp_path, turn_skill_bindings=("summarize",))

    _assert_discovery_dispatched(gateway, outcome)


def test_search_run_log_runs_on_a_full_agent_tools_send(tmp_path):
    """AC#2: with Full agent tools on the run log is active, its tools are
    offered, and search_run_log reads the run's own log."""
    assert save_setting_to_cli_config("tools", "full_agent_tools_enabled", True)
    bridge, gateway, session, assistant_id = _production_bridge(
        tmp_path, [[_fence("search_run_log", {"contains": "hi"})], ["done"]]
    )

    outcome = _send(
        bridge,
        session,
        assistant_id,
        _test_resolution(),
        review_tool_calls=_review_nothing,
    )

    assert "search_run_log" in _fed_back(gateway, 0)
    trace = _tool_trace(outcome, "search_run_log")
    assert [(kind, result_outcome) for kind, result_outcome, _ in trace] == [
        ("tool_call", None),
        ("tool_result", "success"),
    ], trace
    assert "Tool not permitted" not in trace[1][2]


#: Enough catalog tools that a goal on gpt-4's 8,192-token window cannot
#: disclose them directly (819 tokens), so its plan offers find/load.
_GOAL_GATES = (
    "read_file_enabled",
    "list_directory_enabled",
    "glob_files_enabled",
    "grep_files_enabled",
    "write_file_enabled",
    "create_note_enabled",
    "update_note_enabled",
    "expand_document_enabled",
)
_GOAL_CATALOG = (
    "builtin:get_current_datetime",
    "builtin:read_file",
    "builtin:list_directory",
    "builtin:glob_files",
    "builtin:grep_files",
    "builtin:write_file",
    "builtin:create_note",
    "builtin:update_note",
    "builtin:expand_document",
    "builtin:calculator",
)


def _native_call(index, name, args):
    import json

    return {
        "choices": [
            {
                "message": {
                    "content": None,
                    "tool_calls": [
                        {
                            "id": f"goal-{index}",
                            "type": "function",
                            "function": {"name": name, "arguments": json.dumps(args)},
                        }
                    ],
                }
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
    }


@pytest.mark.asyncio
async def test_a_goal_iteration_whose_plan_offers_find_and_load_runs_them(
    stores, monkeypatch
):
    """AC#2: a goal iteration is not plain chat; its reviewed scope selects
    find/load, and when its plan offers them they run through the Console's
    own goal path (which carries the review hook)."""
    from Tests.Chat.test_automatic_provider_budget import resolution
    from Tests.Chat.test_console_goal_dispatch import build_goal_rig
    from tldw_chatbook.Agents.goal_models import GoalToolScope

    for key in _GOAL_GATES:
        assert save_setting_to_cli_config("tools", key, True)
    runs, persistence, registry, req = stores
    req = req.model_copy(
        update={
            "tool_scope": GoalToolScope(
                catalog_tools=_GOAL_CATALOG, runtime_tools=("find_tools", "load_tools")
            )
        }
    )
    script = [
        ("find_tools", {"query": "calculator"}),
        ("load_tools", {"ids": ["builtin:calculator"]}),
    ]

    def provider(**_kwargs):
        if script:
            return _native_call(len(script), *script.pop(0))
        return {
            "choices": [{"message": {"content": "done"}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        }

    goal, _store, _session, _controller, coordinator, gateway, requests = build_goal_rig(
        (runs, persistence, registry, req),
        monkeypatch,
        provider,
        resolved=resolution(model="gpt-4", max_tokens=1000),
    )
    try:
        result = await coordinator.dispatch_once(goal.id)
    finally:
        await gateway.aclose()

    def offered(request):
        return {tool["function"]["name"] for tool in request.get("tools", ())}

    assert {"find_tools", "load_tools"} <= offered(requests[0])
    assert "calculator" not in offered(requests[0])
    steps = [
        (step.kind, step.tool_name, step.tool_outcome)
        for step in result.outcome.steps
        if step.kind in {"tool_call", "tool_result"}
    ]
    assert steps == [
        ("tool_call", "find_tools", None),
        ("tool_result", "find_tools", "success"),
        ("tool_call", "load_tools", None),
        ("tool_result", "load_tools", "success"),
    ], steps
    found = next(
        step.result
        for step in result.outcome.steps
        if step.kind == "tool_result" and step.tool_name == "find_tools"
    )
    assert "builtin:calculator" in found, found
    assert "calculator" in offered(requests[2])


# ----------------------------------------------------------------------------
# TASK-34100.5.3.1 (ADR-104, 2026-12-11 amendment): full mode's light rung.
#
# With Full agent tools on, a send that fits neither the full surface nor
# compact discovery carries plain chat's light set when that fits. The rung is
# runtime-free: its request names only the tools it carries (the light prompt,
# no agent operating prompt, a workspace note built for its own tools), and no
# sub-agent, skill install or chat fork it does not disclose can run -- with
# the Console's review hook (every Console send has one) and without it
# (workflow runs have none: TASK-34100.5.3.3.1).
#
# The sends use a verified 8,192-token llama.cpp window (fenced tools) and
# compose the local tools with ask_user off, so the light set is the real
# calculator and date/time, not the harness's one-word ask_user. The message
# length is the planner's own boundary, found through the meter on a separate
# bridge: the shortest message at which compact discovery stops fitting.
# ----------------------------------------------------------------------------

#: The scratch-file built-ins. Switched on, the full surface's workspace note
#: names them ("Relative paths in list_directory, read_file, write_file ..."),
#: which the rung, carrying none of them, must not.
_SCRATCH_GATES = ("read_file_enabled", "list_directory_enabled", "write_file_enabled")
_SCRATCH_TOOLS = ("read_file", "list_directory", "write_file")
_RUNG = {"calculator", "get_current_datetime"}


def _llama_8k():
    from tldw_chatbook.Utils.token_counter import ContextWindowResolution

    return _test_resolution(
        provider="llama_cpp",
        execution_key="llama_cpp",
        model="qwen2.5-0.5b-instruct-q4_k_m.gguf",
        max_tokens=4096,
        context_window=ContextWindowResolution(8_192, "server metadata", True),
    )


def _message(words: int) -> list[dict]:
    return [{"role": "user", "content": " ".join(["word"] * words)}]


def _rung_length(tmp_path) -> tuple[int, str]:
    """The rung's message length, and the system row one word shorter (compact
    discovery's), measured on a bridge of its own."""
    from Tests.Chat.test_console_light_surface_context_meter import (
        _capacity_request,
        _no_ask_user,
        _past_compact,
    )

    probe_dir = tmp_path / "probe"
    probe_dir.mkdir()
    bridge, _gateway, session, assistant_id = _production_bridge(probe_dir, [["hi"]])
    _send(bridge, session, assistant_id, _llama_8k(), **_no_ask_user())

    def system_row(words: int) -> str:
        rows, _tools = _capacity_request(bridge, _llama_8k(), session.id, _message(words))
        return str(rows[0]["content"])

    def fenced(words: int) -> list[dict]:
        names = re.findall(r'^  "name": "([^"]+)"', system_row(words), re.MULTILINE)
        return [{"function": {"name": name}} for name in names]

    words = _past_compact(fenced)
    return words, system_row(words - 1)


def _rung_send(tmp_path, script, **over):
    """A Full-agent-tools send at the rung's length on a fresh bridge, whose
    model answers ``script`` first."""
    from Tests.Chat.test_console_light_surface_context_meter import _no_ask_user

    assert save_setting_to_cli_config("tools", "full_agent_tools_enabled", True)
    for key in _SCRATCH_GATES:
        assert save_setting_to_cli_config("tools", key, True)
    words, compact_system = _rung_length(tmp_path)
    send_dir = tmp_path / "send"
    send_dir.mkdir()
    bridge, gateway, session, assistant_id = _production_bridge(
        send_dir, [script, ["done"]]
    )
    outcome = _send(
        bridge,
        session,
        assistant_id,
        _llama_8k(),
        agent_messages=_message(words),
        **{**_no_ask_user(), **over},
    )
    return bridge, gateway, outcome, compact_system


def test_a_rung_request_names_only_the_tools_it_carries(tmp_path):
    """AC#1/AC#2: the rung's request carries the light set and the light
    prompt, and its system row names no tool it does not carry: no runtime
    tool, no agent-only tool, and no scratch-file tool from the full
    surface's workspace note (which the compact request one word shorter
    does name)."""
    from tldw_chatbook.Agents.agent_models import RUNTIME_TOOL_NAMES

    bridge, gateway, outcome, compact_system = _rung_send(tmp_path, ["hi"])

    assert outcome.status == "done"
    assert set(_fenced_names(gateway, 0)) == _RUNG, _fenced_names(gateway, 0)
    system = str(gateway.messages_seen[0][0]["content"])
    assert system.startswith(
        "You are a helpful assistant.\n\nAnswer directly; call a tool only "
        "when the request needs one."
    ), system[:200]
    # Control: the full surface's note names the scratch-file tools.
    assert "find_tools" in compact_system
    assert all(name in compact_system for name in _SCRATCH_TOOLS), compact_system[-600:]
    for name in sorted(set(RUNTIME_TOOL_NAMES) | AGENT_ONLY | set(_SCRATCH_TOOLS)):
        assert name not in system, (name, system[-800:])
    assert "delegate" not in system.lower()
    # A runtime-free run: no fleet coordinator, no sub-agent.
    assert "conv-light" not in bridge._fleet_coordinators
    assert bridge._db.list_runs("conv-light", agent_kind="subagent") == []


@pytest.mark.parametrize("hooked", [True, False], ids=["review-hook", "no-hook"])
@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("spawn_subagent", {"task": "say hi"}),
        ("install_skill", {"url": "https://example.com/skills/hello.zip"}),
        ("fork_chat", {"title": "a fork"}),
    ],
    ids=["spawn-subagent", "install-skill", "fork-chat"],
)
def test_a_rung_send_runs_no_runtime_tool_it_did_not_disclose(
    tmp_path, tool, args, hooked
):
    """AC#2: a model naming a sub-agent, skill install or chat fork on a rung
    send runs nothing -- no child run, no install or fork prompt, no fork.
    With the review hook the call is refused before review; without it the
    run has no closure for it, no sub-agent budget, and an allow-list of the
    rung's own tools."""
    # Each prompt records and declines, so a call that did get this far would
    # show here without installing (no fetch) or forking anything.
    asked: list[tuple[str, object]] = []
    over = dict(
        request_skill_install_confirm=lambda url: asked.append(("install", url)) or False,
        request_chat_create_confirm=lambda payload: (
            asked.append(("chat", payload)) or {"approved": False}
        ),
        execute_agent_chat_create=lambda payload: asked.append(("fork", payload)) or {},
    )
    if hooked:
        over["review_tool_calls"] = _review_nothing

    bridge, gateway, outcome, _compact = _rung_send(tmp_path, [_fence(tool, args)], **over)

    assert set(_fenced_names(gateway, 0)) == _RUNG  # the rung, without the tool
    assert tool not in str(gateway.messages_seen[0][0]["content"])
    assert asked == []
    assert outcome.subagents_spawned == 0
    assert [step for step in outcome.steps if step.kind == "spawn"] == []
    assert bridge._db.list_runs("conv-light", agent_kind="subagent") == []
    assert "conv-light" not in bridge._fleet_coordinators
    trace = _tool_trace(outcome, tool)
    assert trace and trace[-1][0] == "tool_result", trace
    assert f"Tool not permitted: {tool}" in str(trace[-1][2]), trace
    assert outcome.status == "done"


def test_the_rung_request_preview_never_gains_the_progress_reader(
    tmp_path, monkeypatch
):
    """AC#3: the project-instruction request preview builds the request the
    send would make. On a rung plan, which is frozen like a compact plan and
    opens no fleet, it never appends ``read_agent_messages`` or its
    instructions, even for a session whose earlier full send opened a
    progress inbox."""
    from Tests.Agents.conftest import pin_agent_settings
    from Tests.Chat.test_console_agent_project_instructions import _candidate
    from Tests.Chat.test_console_light_surface_context_meter import _no_ask_user

    pin_agent_settings(monkeypatch, run_log_enabled=False)  # a preview needs it off
    assert save_setting_to_cli_config("tools", "full_agent_tools_enabled", True)
    for key in _SCRATCH_GATES:
        assert save_setting_to_cli_config("tools", key, True)
    words, _compact = _rung_length(tmp_path)
    bridge, _gateway, session, assistant_id = _production_bridge(tmp_path, [["hi"]])
    # A full send first, so the session has agent work's progress inbox.
    _send(bridge, session, assistant_id, _llama_8k(), **_no_ask_user())

    preview = bridge.build_project_instruction_preview_request(
        candidate=_candidate(tmp_path),
        session_id=session.id,
        resolution=_llama_8k(),
        fallback_model="test-model",
        session_system_prompt="",
        agent_messages=_message(words),
        mcp_provider=_SourcedMCPProvider(),
        builtin_gate=object(),
        **_no_ask_user(),
    )

    assert preview is not None
    payload, _snapshot = preview
    system = str(payload["messages"][0]["content"])
    names = set(re.findall(r'^  "name": "([^"]+)"', system, re.MULTILINE))
    assert names == _RUNG, (sorted(names), system[:400])
    assert "read_agent_messages" not in str(payload)
    assert "tools" not in payload  # fenced: the tools are in the system row


def test_a_rung_run_joins_no_existing_fleet_and_leaves_its_children_alone(
    tmp_path, monkeypatch
):
    """AC#2 (review round r1, G22-TE-3): on a session whose earlier full send
    opened a fleet, a rung send's run gets no fleet coordinator and no
    progress inbox -- it offers no sub-agent or progress tool, so it must
    not spawn into or read from that fleet -- while the fleet and its live
    child stay where they were for the turns that can see them.

    Code review (2026-12-13, item 1): the live sub-agent view keeps showing
    that fleet DURING the rung reply. The rung's run is the published one
    but has no fleet of its own, and ``fleet_snapshot`` answered from it
    alone, so the Inspector's fleet rows, their Cancel buttons, the cost
    ticker's fleet tokens and the "children still running" checks all went
    blank for the whole reply. Past the rung (a tool-less full send, which
    joins the fleet) the child showed. Here one child keeps running and a
    second finishes mid-reply with its token count, which the fleet total
    then includes. That matches what a fleet-on turn shows today; it is not
    a claim that this is the right figure for the cost chip, which may also
    count a real survivor's spend as unattributed (TASK-34100.5.3.1.4). These
    children have no owning service and stream nothing, so they cannot show
    that."""
    from tldw_chatbook.Agents.agent_models import RUN_DONE
    from tldw_chatbook.Agents.agent_service import AgentService
    from tldw_chatbook.UI.Console_Modules.agent import ConsoleAgentController
    from Tests.Chat.test_console_light_surface_context_meter import _no_ask_user

    assert save_setting_to_cli_config("tools", "full_agent_tools_enabled", True)
    words, _compact = _rung_length(tmp_path)
    send_dir = tmp_path / "send"
    send_dir.mkdir()
    bridge, gateway, session, assistant_id = _production_bridge(
        send_dir, [["hi"], ["done"]]
    )
    handed: list[tuple[object, object]] = []
    original = AgentService.__init__

    def recording(self, *args, **kwargs):
        handed.append((kwargs.get("fleet_coordinator"), kwargs.get("message_inbox")))
        original(self, *args, **kwargs)

    monkeypatch.setattr(AgentService, "__init__", recording)

    # A short full send opens the conversation's fleet and progress inbox.
    first = _send(bridge, session, assistant_id, _llama_8k(), **_no_ask_user())
    assert first.status == "done"
    assert "find_tools" in _fenced_names(gateway, 0), _fenced_names(gateway, 0)
    fleet = bridge._fleet_coordinators.get("conv-light")
    assert fleet is not None, "the full send opened no fleet"
    assert handed[-1][0] is fleet and handed[-1][1] is not None
    # The fleet has a live child (a sub-agent still working), and a second
    # that finishes while the rung reply is streaming.
    working = fleet.reserve(task="research", agent=None)
    finishing = fleet.reserve(task="summarise", agent=None)
    assert working is not None and finishing is not None
    assert fleet.live_count() == 2
    during: dict[str, object] = {}
    cost_view = SimpleNamespace(
        _ensure_console_agent_bridge=lambda: bridge,
        _current_console_rail_conversation_id=lambda: "conv-light",
    )
    streamed = gateway.stream_chat

    async def stream_and_look(resolution, messages, tools=None, **kwargs):
        during["listed"] = {h.handle_id for h in bridge.fleet_snapshot("conv-light")}
        fleet.finish(finishing.handle_id, RUN_DONE, total_tokens=1_234)
        during["fleet_tokens"] = ConsoleAgentController._console_agent_fleet_token_total(
            cost_view
        )
        async for chunk in streamed(resolution, messages, tools=tools, **kwargs):
            yield chunk

    gateway.stream_chat = stream_and_look

    second = _send(
        bridge,
        session,
        assistant_id,
        _llama_8k(),
        agent_messages=_message(words),
        **_no_ask_user(),
    )

    assert second.status == "done"
    assert set(_fenced_names(gateway, 1)) == _RUNG, _fenced_names(gateway, 1)
    assert handed[-1] == (None, None), handed[-1]
    assert bridge._fleet_coordinators.get("conv-light") is fleet
    assert fleet.live_count() == 1
    assert during["listed"] == {working.handle_id, finishing.handle_id}, during
    assert during["fleet_tokens"] == 1_234, during


# Re-review (2026-12-13): the fleet view of a turn with no fleet of its own
# reads the conversation's coordinator. With the fleet switched off
# (``[agents] max_live_subagents <= 1``) that coordinator must still be pruned
# at the turn's start, and a live earlier child stays listed and stoppable.


def _turn_two_watcher(callback):
    """A turn-two gateway that calls ``callback`` inside its one model call,
    while that turn's run is the published one."""
    import threading

    from Tests.Chat.test_console_agent_bridge import _CancelDuringParentTurnGateway

    return _CancelDuringParentTurnGateway(
        parent_script=[["turn 2 final"]],
        child_result=[],
        gate=threading.Event(),
        needed=1,
        on_parent_turn=1,
        callback=callback,
    )


def _switch_the_fleet_off(monkeypatch) -> None:
    from tldw_chatbook.Agents import agent_service

    monkeypatch.setattr(
        agent_service,
        "_setting",
        lambda key, default: (
            1 if key == agent_service.MAX_LIVE_SUBAGENTS_KEY else default
        ),
    )


@pytest.mark.parametrize("fleet_on", [True, False], ids=["fleet-on", "kill-switch"])
def test_a_turn_shows_no_finished_child_of_the_last_fleet_turn(
    tmp_path, monkeypatch, fleet_on
):
    """Re-review (2026-12-13, Important 1). Turn 1 has the fleet on: a real
    child finishes in it, and a second finished handle carries 777 tokens.
    Inside turn 2's model call, the fleet view and the cost ticker's fleet
    tokens show none of them.

    A fleet-on turn prunes the conversation's finished handles at its start
    (``_conversation_fleet_coordinator``). With the fleet switched off the
    turn has no fleet of its own, so ``fleet_snapshot`` reads the
    conversation's coordinator. That coordinator used to be returned before
    the prune, which brought back turn 1's finished children and their
    tokens for the whole turn, on top of a settled total that already
    included them."""
    import threading
    import time

    from tldw_chatbook.Agents.agent_models import RUN_DONE
    from tldw_chatbook.UI.Console_Modules.agent import ConsoleAgentController
    from Tests.Chat.test_console_agent_bridge import (
        _FleetTwoChildGateway,
        _bridge_with_gateway,
        _release_gates_and_assert_fleet_stopped,
        _run,
        _second_turn_message,
    )

    gate = threading.Event()
    gate.set()  # turn 1's child finishes inside turn 1
    gateway = _FleetTwoChildGateway(
        parent_script=[
            [_fence("spawn_subagent", {"task": "first job"})],
            ["turn 1 final"],
        ],
        child_result=["first child answer"],
        gate=gate,
        needed=1,
    )
    bridge, _db, store, session, assistant_id = _bridge_with_gateway(tmp_path, gateway)
    seen: dict[str, object] = {}
    cost_view = SimpleNamespace(
        _ensure_console_agent_bridge=lambda: bridge,
        _current_console_rail_conversation_id=lambda: session.id,
    )
    try:
        _run(bridge, store, session, assistant_id, conversation_id=session.id)
        fleet = bridge._fleet_coordinators.get(session.id)
        assert fleet is not None, "turn 1 opened no fleet"
        deadline = time.monotonic() + 5
        while fleet.live_count() and time.monotonic() < deadline:
            time.sleep(0.01)
        finished = fleet.reserve(task="finished in turn 1", agent=None)
        fleet.finish(finished.handle_id, RUN_DONE, total_tokens=777)
        assert {h.task for h in fleet.snapshot()} == {"first job", "finished in turn 1"}
        assert all(h.status == RUN_DONE for h in fleet.snapshot()), [
            (h.task, h.status) for h in fleet.snapshot()
        ]
        if not fleet_on:
            _switch_the_fleet_off(monkeypatch)

        def look():
            seen["tasks"] = sorted(h.task for h in bridge.fleet_snapshot(session.id))
            seen["tokens"] = ConsoleAgentController._console_agent_fleet_token_total(
                cost_view
            )

        bridge._gateway = _turn_two_watcher(look)
        second = _second_turn_message(store, session)
        outcome = _run(bridge, store, session, second, conversation_id=session.id)

        assert outcome.status == "done"
        assert seen == {"tasks": [], "tokens": 0}, seen
    finally:
        _release_gates_and_assert_fleet_stopped(gate)


def test_a_kill_switch_turn_lists_a_live_earlier_child_and_can_stop_it(
    tmp_path, monkeypatch
):
    """Re-review (2026-12-13, items 1 and 4). With the fleet switched off, a
    turn has no fleet of its own, yet a child an earlier fleet turn left
    running is still the conversation's. Inside the kill-switch turn's model
    call the fleet view lists that child, and Cancel reaches the service
    that spawned it -- not the published run, which owns no child -- so the
    child's cancel event is set. This is the side effect of the code
    review's fallback (the conversation's coordinator for a run without a
    fleet); the rung test above reserves children with no owning service,
    so it cannot cover Cancel. The Inspector's row for that child, built
    from the same snapshot, offers Cancel (``cancellable``)."""
    import threading
    import time

    from tldw_chatbook.UI.Console_Modules.agent import _fleet_row_from_handle
    from Tests.Chat.test_console_agent_bridge import (
        _FleetTwoChildGateway,
        _bridge_with_gateway,
        _release_gates_and_assert_fleet_stopped,
        _run,
        _second_turn_message,
    )

    live_gate = threading.Event()
    gateway = _FleetTwoChildGateway(
        parent_script=[
            [_fence("spawn_subagent", {"task": "live job"})],
            ["turn 1 final"],
        ],
        child_result=["live child answer"],
        gate=live_gate,
        needed=1,
    )
    bridge, _db, store, session, assistant_id = _bridge_with_gateway(tmp_path, gateway)
    seen: dict[str, object] = {}
    try:
        _run(bridge, store, session, assistant_id, conversation_id=session.id)
        assert gateway.entered_event.wait(5), "the child never started"
        handle_id = bridge.fleet_snapshot(session.id)[0].handle_id
        owners = bridge._retained_fleet_owners(session.id)
        assert len(owners) == 1, owners
        _switch_the_fleet_off(monkeypatch)

        def look_and_cancel():
            listed = bridge.fleet_snapshot(session.id)
            seen["listed"] = [(h.handle_id, h.status) for h in listed]
            # The Inspector builds its fleet rows, and their Cancel buttons,
            # from exactly this snapshot.
            seen["rows"] = [
                (row.row_id, row.cancellable)
                for row in (
                    _fleet_row_from_handle(h, now=time.monotonic()) for h in listed
                )
            ]
            seen["cancelled"] = bridge.cancel_subagent(session.id, handle_id)

        bridge._gateway = _turn_two_watcher(look_and_cancel)
        second = _second_turn_message(store, session)
        outcome = _run(bridge, store, session, second, conversation_id=session.id)

        assert outcome.status == "done"
        assert seen["listed"] == [(handle_id, "running")], seen
        assert seen["rows"] == [(handle_id, True)], seen
        assert seen["cancelled"] is True, seen
        assert owners[0]._fleet_cancels[handle_id].is_set()
    finally:
        _release_gates_and_assert_fleet_stopped(live_gate)
