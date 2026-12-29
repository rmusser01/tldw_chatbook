"""TASK-34100.5.3 AC#5: the context meter counts the tools the send carries.

The Console send preflight (``ConsoleCompactionPreflight``) asks the agent
bridge for ``preview_tool_schemas`` and hands those rows to the request
accounting, whose context breakdown shows a "Tool schemas" row. The bridge
never implemented it, so the meter counted no tools while the request carried
the whole agent surface (TASK-34100.5, AC#6 notes).
"""

from __future__ import annotations

import asyncio
import inspect
from types import SimpleNamespace

import pytest

from Tests.Chat.test_console_light_tool_surface import (
    LIGHT,
    _fresh_tool_gates,  # noqa: F401 -- autouse: fresh gates per test
    _native_names,
    _production_bridge,
    _send,
)
from tldw_chatbook.Chat.console_agent_bridge import build_console_first_request_plan
from tldw_chatbook.Chat.console_chat_store import ConsoleChatSession
from tldw_chatbook.Chat.cost_display import format_token_count
from tldw_chatbook.Chat.console_context_compaction import ConsoleCompactionPreflight
from tldw_chatbook.config import save_setting_to_cli_config
from tldw_chatbook.Utils.token_counter import ContextWindowResolution

pytestmark = pytest.mark.bootstrap_profile


class _Captured(Exception):
    """Stops the preflight once ``prepare`` has seen the tool rows."""


def _preflight_tools(bridge, resolution, session_id="s", messages=None) -> list[dict]:
    """Drive the real capacity preflight up to ``prepare`` and return the
    ``tools=`` rows it would account for ``messages`` (default: one short
    user message)."""
    names = inspect.signature(ConsoleCompactionPreflight).parameters
    kwargs = {name: (lambda: None) for name in names}
    kwargs["read_controller__agent_bridge"] = lambda: bridge
    preflight = ConsoleCompactionPreflight(**kwargs)
    seen: list[list[dict]] = []

    def prepare(_resolution, _messages, *, tools=(), **_kwargs):
        seen.append(list(tools))
        raise _Captured

    with pytest.raises(_Captured):
        preflight._assess_request_capacity_only(
            session_id=session_id,
            owner=ConsoleChatSession(id=session_id),
            resolution=resolution,
            provider_messages=messages
            or [{"role": "user", "content": "Reply with just: hi"}],
            prepare=prepare,
            agent_tools_enabled=True,
            assessment_sink=lambda *_args: None,
        )
    return seen[0]


def _openai(window: ContextWindowResolution):
    return SimpleNamespace(
        provider="openai",
        execution_key="openai",
        model="gpt-4.1-nano",
        max_tokens=4096,
        context_window=window,
        reasoning_replay=None,
    )


def _llama(window: ContextWindowResolution):
    return SimpleNamespace(
        provider="llama_cpp",
        execution_key="llama_cpp",
        model="qwen2.5-0.5b-instruct-q4_k_m.gguf",
        max_tokens=4096,
        context_window=window,
        reasoning_replay=None,
    )


class _AskUserProvider:
    """The local provider as a fresh profile composes it for the light
    surface's purposes: ``ask_user`` with its real schema."""

    def __init__(self):
        from tldw_chatbook.Agents.local_tool_provider import (
            light_surface_local_schemas,
        )

        self._schemas = {
            schema.name: schema for schema in light_surface_local_schemas(("ask_user",))
        }

    def list_catalog(self):
        from tldw_chatbook.Agents.agent_models import ToolCatalogEntry

        return [
            ToolCatalogEntry(
                id=schema.id,
                name=name,
                one_line_description=schema.description,
                source="local",
            )
            for name, schema in self._schemas.items()
        ]

    def load_schema(self, tool_id):
        return next(s for s in self._schemas.values() if s.id == tool_id)

    def invoke(self, tool_id, args):  # pragma: no cover - never dispatched
        raise AssertionError("planning only")


def _row_names(rows) -> set[str]:
    return {row["function"]["name"] for row in rows}


def _assert_fenced_preflight_matches_send(
    bridge, gateway, session, assistant, resolution
):
    request = [{"role": "user", "content": "Reply with just: hi"}]
    # Preview uses the latest composed workspace/profile context. Establish it
    # through a real send, just as the existing request-representation control.
    assert (
        _send(
            bridge, session, assistant, resolution, local_provider=_AskUserProvider()
        ).status
        == "done"
    )
    rows, tools = _capacity_request(bridge, resolution, session.id, request)
    outcome = _send(
        bridge, session, assistant, resolution, local_provider=_AskUserProvider()
    )
    assert outcome.status == "done"
    assert rows == gateway.messages_seen[-1]
    assert tools == (gateway.tools_seen[-1] or []) == []
    assert all(f'"name": "{name}"' in rows[0]["content"] for name in LIGHT)
    assert rows[0]["content"].count('  "name": "') == len(LIGHT)


def test_the_preflight_counts_the_light_surface_the_send_carries(tmp_path):
    """A fresh profile, a model with a known large window: the preflight's
    accounting gets exactly the light set's rows."""
    bridge, _gateway, _session, _assistant = _production_bridge(tmp_path, [])

    rows = _preflight_tools(
        bridge, _openai(ContextWindowResolution(1_047_576, "model catalog", True))
    )

    assert _row_names(rows) == LIGHT


def test_a_window_too_small_for_the_light_set_counts_what_the_plan_sends(tmp_path):
    """A llama.cpp server whose window nobody verified is planned as 4,096
    tokens, where the light set does not fit and the request carries no
    tools. The meter agrees with the planner either way."""
    from Tests.Chat.test_console_agent_bridge import _test_resolution

    bridge, gateway, session, assistant = _production_bridge(tmp_path, [["hi"], ["hi"]])
    resolution = _llama(ContextWindowResolution(32_000, "application fallback", False))

    rows = _preflight_tools(bridge, resolution)
    # Fenced schemas belong to the prepared system prompt, not tools=.
    # Prove the same roomy request actually sends the entire light set.
    _assert_fenced_preflight_matches_send(
        bridge,
        gateway,
        session,
        assistant,
        _test_resolution(
            provider="llama_cpp",
            execution_key="llama_cpp",
            context_window=ContextWindowResolution(32_768, "server metadata", True),
        ),
    )
    plan = build_console_first_request_plan(
        shared_registry=bridge._registry,
        shared_allowed_tools=bridge._allowed_tools,
        context={},
        skills_present=False,
        mcp_provider=None,
        builtin_gate=object(),
        local_provider=_AskUserProvider(),
        library_provider=None,
        library_authority=None,
        workspace_id=None,
        ephemeral=False,
        diff_sink=None,
        scratch_root=None,
        scratch_lease=None,
        resolution=resolution,
        fallback_model=resolution.model,
        session_system_prompt="",
        native_tools=True,
        turn_skill_bindings=(),
        turn_bundle_block="",
        install_skill_enabled=False,
        run_skill_script_enabled=False,
        agent_messages=[{"role": "user", "content": "Reply with just: hi"}],
        light_surface=True,
    )
    sent = {
        schema.name
        for schema in (*plan.schemas.runtime_schemas, *plan.schemas.active_schemas)
    }

    assert _row_names(rows) == sent
    # Small local models get the minimal prompt (owner ruling): no tools,
    # and no tool talk in the system prompt.
    assert sent == set()
    assert plan.schemas.system_prompt == "You are a helpful assistant."


def test_a_local_reasoning_resolution_still_counts_the_light_set(tmp_path):
    """Live on llama.cpp (review round 1): the gateway pins a reasoning-replay
    policy on every local resolution, and with one the planner's token count
    needs an active request. Re-run with no messages, it raised inside the
    planner, the planner fell back to no tools, and the meter counted none
    for requests that carried the light set (evidence g53-r1-llama 13)."""
    from dataclasses import replace

    from Tests.Chat.test_console_agent_bridge import _test_resolution
    from tldw_chatbook.Chat.local_reasoning import resolve_reasoning_policy

    bridge, gateway, session, assistant = _production_bridge(tmp_path, [["hi"], ["hi"]])
    resolution = replace(
        _test_resolution(
            model="qwen2.5-0.5b-instruct-q4_k_m.gguf",
            max_tokens=4096,
            context_window=ContextWindowResolution(8_192, "server metadata", True),
        ),
        reasoning_replay=resolve_reasoning_policy("auto", template=None),
    )

    _assert_fenced_preflight_matches_send(
        bridge, gateway, session, assistant, resolution
    )


def _roomy_native():
    """A native-tools resolution with a verified 1M window: the full
    catalog fits, so the planner discloses it directly."""
    from Tests.Chat.test_console_agent_bridge import _test_resolution

    return _test_resolution(
        provider="Groq",
        execution_key="groq",
        max_tokens=4096,
        context_window=ContextWindowResolution(1_047_576, "model catalog", True),
    )


def test_with_full_agent_tools_on_the_meter_counts_the_last_sent_surface(tmp_path):
    """The full surface is composed per send; once one went out, the meter
    counts exactly what it carried for the same window."""
    assert save_setting_to_cli_config("tools", "full_agent_tools_enabled", True)
    bridge, gateway, session, assistant_id = _production_bridge(tmp_path, [["hi"]])
    _send(bridge, session, assistant_id, _roomy_native())

    rows = bridge.preview_tool_schemas(_roomy_native(), session_id=session.id)

    assert _row_names(rows) == _native_names(gateway)
    assert "spawn_subagent" in _row_names(rows)
    assert "web_search" in _row_names(rows)


def test_workspace_budget_changes_cached_tool_preview(tmp_path, monkeypatch):
    from tldw_chatbook import config

    assert save_setting_to_cli_config("tools", "full_agent_tools_enabled", True)
    bridge, _, session, aid = _production_bridge(tmp_path, [["hi"]])
    session.workspace_id = "research"
    _send(bridge, session, aid, _roomy_native())

    def names():
        rows = bridge.preview_tool_schemas(_roomy_native(), session_id=session.id)
        return _row_names(rows)

    assert "spawn_subagent" in names()
    original = config.get_cli_setting

    def read(section, key=None, *args, **kwargs):
        if section == "console" and key == "workspace_budgets":
            return {"research": {"agent_max_subagents": 0}}
        return original(section, key, *args, **kwargs)

    monkeypatch.setattr(config, "get_cli_setting", read)
    assert "spawn_subagent" not in names()
    session.workspace_id = "other"
    assert "spawn_subagent" in names()


def test_a_full_surface_preview_is_resized_for_the_current_window(tmp_path):
    """Review round 1 (F2, major): the meter returned the rows the LAST full
    send disclosed, for any model. After a send on a 1M window, a switch to
    an 8,192-token model counted ~9k tokens of direct rows as mandatory
    input, so the preflight refused the send as unable to fit -- though the
    planner would disclose discovery tools, or none, on that window. The
    preview now re-runs the planner against the window it is asked about."""
    assert save_setting_to_cli_config("tools", "full_agent_tools_enabled", True)
    bridge, gateway, session, assistant_id = _production_bridge(tmp_path, [["hi"]])
    _send(bridge, session, assistant_id, _roomy_native())
    big = _preflight_tools(bridge, _roomy_native(), session_id=session.id)

    small = _preflight_tools(
        bridge,
        _llama(ContextWindowResolution(8_192, "server metadata", True)),
        session_id=session.id,
    )

    assert "web_search" in _row_names(big)
    # No directly disclosed catalog tool fits 10% of an 8,192-token window.
    for name in ("web_search", "watchlists_list_sources", "character_save"):
        assert name not in _row_names(small), sorted(_row_names(small))
    assert len(small) < len(big)


def test_the_meter_counts_the_user_mcp_tools_this_session_carried(tmp_path):
    """Review round 1 (C-F5): a tool from an MCP server the user added goes
    out with plain chat's light surface, but the meter counted only the
    config-derived set. It now also counts the user-source tools the
    session's last send carried -- for that session only."""
    from Tests.Chat.test_console_light_tool_surface import _SourcedMCPProvider

    bridge, gateway, session, assistant_id = _production_bridge(tmp_path, [["hi"]])
    _send(
        bridge,
        session,
        assistant_id,
        _openai_native(),
        mcp_provider=_SourcedMCPProvider(user_server=True),
    )
    assert "mcp__weather__forecast" in _native_names(gateway)
    roomy = _openai(ContextWindowResolution(1_047_576, "model catalog", True))

    rows = _preflight_tools(bridge, roomy, session_id=session.id)

    assert _row_names(rows) == LIGHT | {"mcp__weather__forecast"}
    assert _row_names(_preflight_tools(bridge, roomy, session_id="other")) == LIGHT


def _openai_native():
    from Tests.Chat.test_console_agent_bridge import _native_resolution

    return _native_resolution()


def _meter_state(
    tool_schema_tokens: int,
    *,
    used_tokens: int | None = 14,
    system_prompt_delta: int = 0,
):
    """The Context view's state on an 8,192-token llama-server, after one
    send whose accounting carried ``tool_schema_tokens`` of tools."""
    from tldw_chatbook.Chat.console_prepared_request import (
        ConsoleRequestTokenAccounting,
    )
    from tldw_chatbook.Chat.console_session_settings import (
        ConsoleSessionSettings,
        ConsoleSettingsContextEstimate,
    )
    from tldw_chatbook.Widgets.Console.console_context_controls import (
        build_console_context_control_state,
    )

    settings = ConsoleSessionSettings(
        provider="llama_cpp", model="qwen", max_tokens=4096
    )
    estimate = ConsoleSettingsContextEstimate(
        used_tokens=used_tokens,
        token_limit=8_192,
        label=(
            f"{used_tokens:,} / 8,192 tokens; 4,096 response tokens reserved"
            if used_tokens is not None
            else "Not estimated"
        ),
        token_limit_verified=True,
    )
    accounting = ConsoleRequestTokenAccounting(
        total_input_tokens=10 + system_prompt_delta + tool_schema_tokens + 4,
        system_tokens=10 + system_prompt_delta,
        memory_tokens=0,
        mandatory_tokens=0,
        compactable_tokens=0,
        active_request_tokens=4,
        tool_schema_tokens=tool_schema_tokens,
        system_prompt_delta_tokens=system_prompt_delta,
    )
    return (
        settings,
        estimate,
        build_console_context_control_state(
            settings=settings, estimate=estimate, accounting=accounting
        ),
    )


def test_the_settings_meter_shows_the_tool_share_of_the_last_request():
    """The Context view's "Request overhead" row read "unknown" even after a
    send. It now shows the last prepared request's non-conversation tokens
    and names the tool schemas' share."""
    _settings, _estimate, state = _meter_state(489)

    assert state.overhead_label() == "499 tokens (tool schemas 489)"


def test_the_context_meter_counts_the_tools_the_send_carried():
    """Review round 1 (B-F1, major): live on an 8,192-token llama-server, the
    request carried the light tools (733 prompt tokens), yet the status strip
    read "Context 0%" and the model tab "Request estimate · 14 / 8,192": the
    headline numbers left the tool schemas out. They now add the last
    request's tool share, and the percentage moves with the tool surface."""
    from tldw_chatbook.Chat.console_cost_tracker import ConsoleCostState
    from tldw_chatbook.Widgets.Console.console_context_controls import (
        build_console_context_cost_state,
        context_token_row,
    )

    _settings, estimate, with_tools = _meter_state(489)
    _settings, _estimate, without_tools = _meter_state(0)

    assert with_tools.next_request_tokens == 14 + 489
    assert without_tools.next_request_tokens == 14
    # The Context view's "Next request" row (dev retired the dead
    # ``request_row`` property in TASK-33007; the row is built here).
    assert (
        context_token_row("Next request", with_tools.next_request_tokens)
        == "Next request        503 tokens"
    )
    cost = ConsoleCostState(
        label="$0.00", compact_label="$0.00", tooltip="", alert=False, cold=False
    )
    line_with = build_console_context_cost_state(with_tools, cost).tooltip
    line_without = build_console_context_cost_state(without_tools, cost).tooltip
    assert "Context: ~503 / " in line_with
    assert line_with != line_without
    assert with_tools.request_estimate_label(estimate).startswith(
        "503 / 8,192 tokens (tool schemas 489); 4,096 response tokens reserved"
    )


def test_the_tool_share_does_not_change_the_conversation_budget():
    """Review round 1 (F6): deriving the overhead from the accounting also fed
    it into capacity, so the Effective budget subtracted the system prompt
    that the Conversation figure already counts. The derived overhead is
    shown, not subtracted: the budget matches a state with no accounting."""
    from tldw_chatbook.Widgets.Console.console_context_controls import (
        build_console_context_control_state,
    )

    settings, estimate, with_tools = _meter_state(489)
    plain = build_console_context_control_state(settings=settings, estimate=estimate)

    assert with_tools.conversation_budget_tokens == plain.conversation_budget_tokens
    assert with_tools.conversation_tokens == plain.conversation_tokens == 14


@pytest.mark.asyncio
async def test_the_context_view_rows_show_the_tool_share():
    """Review round 1 (C-F3): the "Request overhead" row the user reads was
    untested; so were "Next request" and the model tab's Request estimate."""
    from textual.widgets import Collapsible, Static

    from Tests.UI.test_console_context_controls import _ContextHarness
    from tldw_chatbook.Widgets.Console.console_settings_modal import (
        ConsoleSettingsModal,
    )

    settings, estimate, state = _meter_state(489, used_tokens=2014)
    app = _ContextHarness()
    async with app.run_test(size=(120, 42)) as pilot:
        await app.push_screen(
            ConsoleSettingsModal(
                settings=settings,
                app_config={"api_settings": {"llama_cpp": {}}},
                providers_models={"llama_cpp": ["qwen"]},
                context_estimate=estimate,
                context_state=state,
                can_save=True,
                focus_context=True,
            ),
            callback=app.capture,
        )
        await pilot.pause()
        screen = app.screen

        def text(selector):
            return str(screen.query_one(selector, Static).render())

        assert text("#console-context-overhead") == (
            "Request overhead    499 tokens (tool schemas 489)"
        )
        assert (
            text("#console-context-next-request") == "Next request        2,503 tokens"
        )
        assert (
            "remembered"
            in screen.query_one("#console-context-next-request", Static).tooltip
        )
        from tldw_chatbook.Widgets.Console.console_settings_field_row import (
            REQUEST_ESTIMATE_DISCLOSURE_ID,
        )

        title = str(
            screen.query_one(f"#{REQUEST_ESTIMATE_DISCLOSURE_ID}", Collapsible).title
        )
        assert "2,503 / 8,192 tokens (tool schemas 489)" in title
        assert "remembered overhead estimate" in title


# -- one definition: the send, the meter and the Summary agree ---------------


def _composed_local_provider(tmp_path):
    """The local provider as the controller composes it from config: none
    when the ``[console] local_tools_enabled`` master is off."""
    from tldw_chatbook.Agents.builtin_tool_gate import (
        LOCAL_TOOLS_DEFAULT_ENABLED,
        LOCAL_TOOLS_MASTER_KEY,
    )
    from tldw_chatbook.Agents.local_tool_provider import LocalToolProvider
    from tldw_chatbook.config import coerce_bool_setting, get_cli_setting

    if not coerce_bool_setting(
        get_cli_setting("console", LOCAL_TOOLS_MASTER_KEY, LOCAL_TOOLS_DEFAULT_ENABLED),
        LOCAL_TOOLS_DEFAULT_ENABLED,
    ):
        return None
    return LocalToolProvider(workspace_root=tmp_path, ask_user=lambda _q: None)


def _summary_titles_for(names) -> set[str]:
    from tldw_chatbook.Agents.plain_chat_tool_surface import LIGHT_SURFACE_TOOL_TITLES
    from tldw_chatbook.Agents.tool_catalog import _GATEABLE_BUILTINS

    titles = dict(LIGHT_SURFACE_TOOL_TITLES)
    titles.update({entry.tool_name: entry.title for entry in _GATEABLE_BUILTINS})
    titles["web_deep_search"] = "Deep web research"
    return {titles[name] for name in names}


def _three_readings(tmp_path):
    """What the send carried, what the meter counts, what the Summary says."""
    from tldw_chatbook.Agents.plain_chat_tool_surface import summarize_tool_surface
    from tldw_chatbook.config import load_cli_config_and_ensure_existence

    bridge, gateway, session, assistant_id = _production_bridge(tmp_path, [["hi"]])
    _send(
        bridge,
        session,
        assistant_id,
        _openai_native(),
        local_provider=_composed_local_provider(tmp_path),
    )
    roomy = _openai(ContextWindowResolution(1_047_576, "model catalog", True))
    metered = _row_names(_preflight_tools(bridge, roomy, session_id=session.id))
    summary = summarize_tool_surface(load_cli_config_and_ensure_existence())
    return _native_names(gateway), metered, set(summary.tools_on)


@pytest.mark.parametrize(
    ("gates", "expected"),
    [
        ({}, LIGHT),
        ({"tools": {"ask_user_enabled": False}}, LIGHT - {"ask_user"}),
        ({"console": {"local_tools_enabled": False}}, LIGHT - {"ask_user"}),
        ({"tools": {"web_deep_search_enabled": True}}, LIGHT | {"web_deep_search"}),
        ({"tools": {"read_file_enabled": True}}, LIGHT | {"read_file"}),
    ],
    ids=["fresh", "ask-off", "local-master-off", "deep-research-on", "read-file-on"],
)
def test_the_send_the_meter_and_the_summary_agree(tmp_path, gates, expected):
    """Review round 1 (F7): three paths derived the light surface on their
    own -- the planner's narrowing, the meter's config read and the
    Summary's wording. For each gate configuration they now agree, with the
    real local provider composed from the same config."""
    from tldw_chatbook.config import save_settings_to_cli_config

    if gates:
        assert save_settings_to_cli_config(gates)

    sent, metered, summary_titles = _three_readings(tmp_path)

    assert sent == expected, sorted(sent)
    assert metered == sent
    assert summary_titles == _summary_titles_for(sent)


@pytest.mark.parametrize(
    ("attr", "value", "gates", "dropped"),
    [
        (
            "LIGHT_SURFACE_TOOL_NAMES",
            ("get_current_datetime", "calculator"),
            {},
            "ask_user",
        ),
        (
            "LIGHT_SURFACE_LOCAL_OPT_INS",
            (),
            {"tools": {"web_deep_search_enabled": True}},
            "web_deep_search",
        ),
    ],
    ids=["safe-set", "opt-ins"],
)
def test_the_meter_and_the_summary_follow_the_one_named_set(
    tmp_path, monkeypatch, attr, value, gates, dropped
):
    """Review round 1 (F7): the meter hard-coded ``ask_user`` and
    ``web_deep_search`` and the Summary hard-coded "Deep web research", so a
    change to the named set changed what was sent but not what was counted
    or said. Narrowing the set now narrows all three."""
    from tldw_chatbook.Agents import plain_chat_tool_surface as surface
    from tldw_chatbook.config import save_settings_to_cli_config

    if gates:
        assert save_settings_to_cli_config(gates)
    monkeypatch.setattr(surface, attr, value)

    sent, metered, summary_titles = _three_readings(tmp_path)

    assert dropped not in sent
    assert metered == sent
    assert summary_titles == _summary_titles_for(sent)


@pytest.mark.parametrize(
    ("member", "title", "gate"),
    [
        ("read_file", "Read file", "read_file_enabled"),
        ("web_deep_search", "Deep web research", "web_deep_search_enabled"),
    ],
    ids=["gated-builtin", "local-opt-in"],
)
@pytest.mark.parametrize("gate_on", [False, True], ids=["gate-off", "gate-on"])
def test_a_widened_safe_set_is_sent_counted_and_named_alike(
    tmp_path, monkeypatch, member, title, gate, gate_on
):
    """Review round 2 (R2-3): the F7 parity held only for narrowing. The
    Summary treated ``ask_user`` as the safe set's only conditional member,
    so a gated tool added to the set was named as on with its gate off --
    while the send, which obeys the gate, did not carry it. Widening the set
    now keeps the send, the meter and the Summary in step either way."""
    from tldw_chatbook.Agents import plain_chat_tool_surface as surface
    from tldw_chatbook.config import save_settings_to_cli_config

    monkeypatch.setattr(
        surface, "LIGHT_SURFACE_TOOL_NAMES", (*surface.LIGHT_SURFACE_TOOL_NAMES, member)
    )
    monkeypatch.setattr(
        surface,
        "LIGHT_SURFACE_TOOL_TITLES",
        {**surface.LIGHT_SURFACE_TOOL_TITLES, member: title},
    )
    if gate_on:
        assert save_settings_to_cli_config({"tools": {gate: True}})

    sent, metered, summary_titles = _three_readings(tmp_path)

    assert (member in sent) is gate_on, sorted(sent)
    assert metered == sent
    assert summary_titles == _summary_titles_for(sent)


@pytest.mark.parametrize(
    ("attr", "name"),
    [
        ("LIGHT_SURFACE_TOOL_NAMES", "unspecced_local_tool"),
        ("LIGHT_SURFACE_LOCAL_OPT_INS", "unspecced_opt_in"),
    ],
    ids=["safe-set", "opt-ins"],
)
def test_a_light_tool_nothing_can_describe_fails_loudly(monkeypatch, attr, name):
    """Review round 2 (R2-3): the meter's local table and the Summary's gate
    table silently skipped a name they did not know, so a tool added to the
    named set would be sent but neither counted nor named, and nothing
    failed. Both now refuse it."""
    from tldw_chatbook.Agents import plain_chat_tool_surface as surface

    monkeypatch.setattr(surface, attr, (*getattr(surface, attr), name))
    monkeypatch.setattr(
        surface,
        "LIGHT_SURFACE_TOOL_TITLES",
        {**surface.LIGHT_SURFACE_TOOL_TITLES, name: name},
    )

    with pytest.raises((KeyError, ValueError), match=name):
        surface.light_surface_tool_schemas()
    with pytest.raises((KeyError, ValueError), match=name):
        surface.summarize_tool_surface({})


# -- the MCP hub's tool kill switch -------------------------------------------


def test_with_the_tool_kill_switch_on_the_meter_counts_no_local_tools(tmp_path):
    """Review round 1 (F7, last part): with the MCP hub's kill switch engaged
    the controller composes no local tools provider
    (``_compose_local_tool_provider`` returns ``None`` when
    ``get_kill_switch()`` is true), so ``ask_user`` is not sent. The meter
    read the light set from config alone and counted it anyway; the Tools
    chip did the same. The switch is read per preview, so turning it back
    off counts ``ask_user`` again."""
    from Tests.Chat.test_console_light_tool_surface import (
        ChatScreen,
        _attach_real_dbs,
        _build_test_app,
    )
    from tldw_chatbook.Agents.plain_chat_tool_surface import (
        offered_builtin_tool_count,
    )

    app = _build_test_app()
    _attach_real_dbs(app, tmp_path)
    engaged = [False]
    app.unified_mcp_service = SimpleNamespace(get_kill_switch=lambda: engaged[0])
    bridge = ChatScreen(app)._ensure_console_agent_bridge()
    roomy = _openai(ContextWindowResolution(1_047_576, "model catalog", True))
    assert _row_names(_preflight_tools(bridge, roomy)) == LIGHT
    assert offered_builtin_tool_count(bridge) == len(LIGHT)

    engaged[0] = True

    assert _row_names(_preflight_tools(bridge, roomy)) == LIGHT - {"ask_user"}
    assert offered_builtin_tool_count(bridge) == len(LIGHT) - 1

    engaged[0] = False

    assert _row_names(_preflight_tools(bridge, roomy)) == LIGHT


def test_the_meter_counts_the_agent_surface_while_the_conversations_children_run(
    tmp_path,
):
    """Review round 1 (F8, meter half): live sub-agents keep the agent
    surface on the next send after Full agent tools is switched off. The
    send looks their fleet up by conversation, but the meter's preview asked
    without one, so it counted the light set while the send carried the
    agent surface. The preview now resolves the session's conversation the
    way the controller does (persisted id, else the session id)."""
    from Tests.Chat.test_console_light_tool_surface import _LiveFleet

    bridge, _gateway, session, _assistant = _production_bridge(tmp_path, [])
    roomy = _openai(ContextWindowResolution(1_047_576, "model catalog", True))
    conversation_id = session.persisted_conversation_id or session.id
    assert _row_names(_preflight_tools(bridge, roomy, session_id=session.id)) == LIGHT

    bridge._fleet_coordinators[conversation_id] = _LiveFleet()

    rows = _row_names(_preflight_tools(bridge, roomy, session_id=session.id))
    assert "spawn_subagent" in rows, sorted(rows)
    assert _row_names(_preflight_tools(bridge, roomy, session_id="other")) == LIGHT


# -- review round 2: the meter sizes the tools against the request itself ----


def _gpt4_8k(window: int = 8_192):
    """gpt-4's shape: native tools, a verified 8,192-token window and 4,096
    tokens reserved for the reply (the live V2-1 model)."""
    from Tests.Chat.test_console_agent_bridge import _test_resolution

    return _test_resolution(
        provider="OpenAI",
        execution_key="openai",
        model="gpt-4",
        max_tokens=4096,
        context_window=ContextWindowResolution(window, "model catalog", True),
    )


def _words(count: int) -> str:
    return " ".join(["word"] * count)


@pytest.mark.parametrize(
    ("full", "window", "system_words", "user_words", "shape"),
    [
        # Planned within the gateway's own ceiling (window - reply reserve -
        # safety margin: 3,584 tokens on 8k), so the full surface's direct
        # set needs a larger window than gpt-4's.
        (True, 32_768, 0, 5, "direct"),
        (True, 8_192, 0, 5, "discovery"),
        # Too long beside the full discovery surface: ADR-253 sends compact
        # discovery (find/load plus the progress reader), not plain chat.
        (True, 8_192, 0, 600, "compact"),
        # TASK-34100.5.3.1: where compact discovery stops fitting, the light
        # set (ask_user off). ``None``: the planner's own boundary.
        (True, 8_192, 0, None, "rung"),
        # AC#1 (c), review round r1 (G22-CR1-2): with the real ask_user on,
        # the light set is larger than compact discovery, so at that same
        # boundary the send carries no tools and the meter counts none.
        (True, 8_192, 0, None, "none-ask-user"),
        (False, 8_192, 0, 5, "light"),
        # Under the 3,584-token ceiling alone, over it beside the light set.
        (False, 8_192, 0, 3300, "none"),
        (False, 8_192, 3300, 5, "none"),
    ],
    ids=[
        "full-short-32k",
        "full-short",
        "full-medium",
        "full-light-rung",
        "full-ask-user-past-compact",
        "light-short",
        "light-long-message",
        "light-long-session-prompt",
    ],
)
def test_the_preflight_counts_what_the_send_carries_for_this_conversation(
    tmp_path, full, window, system_words, user_words, shape
):
    """Review round 2 (V2-1, major; R2-1): the meter re-planned the tools
    against a one-row stand-in request, so it counted the surface that fits
    an EMPTY conversation. Live on gpt-4 (8k) with Full agent tools on, it
    counted 3,351 tokens of discovery tools and held a four-message chat for
    compaction, while the send -- planned against the real conversation --
    carried only ``read_agent_messages`` (OpenAI reported 510 input tokens).
    The preflight now hands the request it is assessing to the preview, so
    for every conversation size the rows it counts are the rows the send
    carries."""
    if full:
        assert save_setting_to_cli_config("tools", "full_agent_tools_enabled", True)
    bridge, gateway, session, assistant_id = _production_bridge(
        tmp_path, [["hi"], ["hi"]]
    )
    # The rung case composes the local tools with ask_user off; the
    # ask_user case composes the real ask_user schema.
    providers = (
        _no_ask_user()
        if shape == "rung"
        else {"local_provider": _AskUserProvider()}
        if shape == "none-ask-user"
        else {}
    )
    if full:
        _send(bridge, session, assistant_id, _roomy_native(), **providers)
    if user_words is None:
        user_words = _past_compact(
            lambda words: _preflight_tools(
                bridge,
                _gpt4_8k(window),
                session_id=session.id,
                messages=[{"role": "user", "content": _words(words)}],
            )
        )
    session_prompt = _words(system_words) if system_words else ""
    request = [{"role": "user", "content": _words(user_words)}]
    system = [{"role": "system", "content": session_prompt}] if session_prompt else []

    metered = _row_names(
        _preflight_tools(
            bridge,
            _gpt4_8k(window),
            session_id=session.id,
            messages=[*system, *request],
        )
    )
    # A light send composes the real ``ask_user`` schema, as production does
    # (the shared harness's local stand-in has a one-word schema, which fits
    # where the real one does not). A full send keeps the harness provider
    # the remembered full surface was composed from.
    light_provider = providers if full else {"local_provider": _AskUserProvider()}
    _send(
        bridge,
        session,
        assistant_id,
        _gpt4_8k(window),
        agent_messages=request,
        session_system_prompt=session_prompt,
        **light_provider,
    )
    sent = _native_names(gateway, gateway.calls - 1)

    assert metered == sent, (sorted(metered), sorted(sent))
    if shape == "direct":
        assert "spawn_subagent" in sent and "find_tools" not in sent, sorted(sent)
    elif shape == "discovery":
        assert "find_tools" in sent, sorted(sent)
    elif shape == "compact":
        assert sent == {"find_tools", "load_tools", "read_agent_messages"}, sorted(sent)
    elif shape == "rung":
        assert sent == LIGHT_NO_ASK, sorted(sent)
    elif shape == "light":
        assert sent == LIGHT, sorted(sent)
    else:
        assert sent == set(), sorted(sent)


def test_a_first_message_that_fits_without_the_tools_is_not_refused(tmp_path):
    """Review round 2 (R2-1): sized against the stand-in, the light set
    (about 780 fenced tokens on a verified 8,192-token llama.cpp window)
    joined a long first message as mandatory input, so the capacity check
    refused it before commit ("This request cannot fit the selected model
    ... reduce mandatory context"). The send's own planner drops the tools
    for that message, and the request fits without them: it must go out."""
    from Tests.Chat.test_console_agent_bridge import _test_resolution
    from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
    from tldw_chatbook.Chat.console_provider_gateway import ConsoleProviderGateway

    bridge, _gateway, session, _assistant = _production_bridge(tmp_path, [])
    resolution = _test_resolution(
        model="qwen2.5-0.5b-instruct-q4_k_m.gguf",
        max_tokens=4096,
        context_window=ContextWindowResolution(8_192, "server metadata", True),
    )
    controller = ConsoleChatController(store=bridge._store, provider_gateway=None)
    controller._agent_bridge = bridge
    verdicts = []

    controller._assess_request_capacity_only(
        session_id=session.id,
        owner=session,
        resolution=resolution,
        provider_messages=[{"role": "user", "content": _words(3400)}],
        prepare=ConsoleProviderGateway(environ={}).prepare_chat_request,
        agent_tools_enabled=True,
        assessment_sink=lambda hold, decision, alert: verdicts.append(alert),
    )

    assert verdicts == [None]


def test_a_first_message_in_the_gateways_safety_margin_goes_out_without_tools(
    tmp_path,
):
    """Review round 2 (R2-1's residual band; V2-2's cause). The planner kept
    a tool set whenever the request fit ``window - reply reserve``, but the
    gateway refuses anything over ``window - reply reserve - safety margin``
    (``resolve_request_capacity``: at least 512 tokens). A first message
    whose request fit tool-less, but not beside the tools inside that margin,
    was refused before commit; with Full agent tools on an 8k model the same
    gap failed sends outright ("Mandatory Console request material exceeds
    the effective input ceiling (4033 > 3584)"). The planner now plans within
    the gateway's own ceiling, so the tools are dropped and the message
    goes out."""
    from Tests.Chat.test_console_agent_bridge import _test_resolution
    from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
    from tldw_chatbook.Chat.console_provider_gateway import ConsoleProviderGateway

    bridge, _gateway, session, _assistant = _production_bridge(tmp_path, [])
    resolution = _test_resolution(
        model="qwen2.5-0.5b-instruct-q4_k_m.gguf",
        max_tokens=4096,
        context_window=ContextWindowResolution(8_192, "server metadata", True),
    )
    prepare = ConsoleProviderGateway(environ={}).prepare_chat_request
    # ~3,150 tokens: under the gateway's 3,584-token ceiling alone, over it
    # beside the ~490-token light set, and under the planner's old
    # 4,096-token test either way.
    message = [{"role": "user", "content": _words(3150)}]
    assert not prepare(resolution, message, apply_safety_window=False).known_overflow
    controller = ConsoleChatController(store=bridge._store, provider_gateway=None)
    controller._agent_bridge = bridge
    verdicts = []

    controller._assess_request_capacity_only(
        session_id=session.id,
        owner=session,
        resolution=resolution,
        provider_messages=message,
        prepare=prepare,
        agent_tools_enabled=True,
        assessment_sink=lambda hold, decision, alert: verdicts.append(alert),
    )

    assert verdicts == [None]
    assert (
        bridge.preview_tool_schemas(resolution, session_id=session.id, messages=message)
        == []
    )


# -- review round 3: the safe set survives capacity trimming (R3-3) ---------


def _native_window(window: int):
    """A native-tools resolution with a verified ``window`` and a small reply
    reserve, so the whole request fits and only the 10% direct-disclosure
    share decides which tools go out."""
    from Tests.Chat.test_console_agent_bridge import _test_resolution

    return _test_resolution(
        provider="Groq",
        execution_key="groq",
        model="llama-3.3-70b-versatile",
        max_tokens=1024,
        context_window=ContextWindowResolution(window, "model catalog", True),
    )


def _light_schema_tokens(resolution) -> int:
    from tldw_chatbook.Agents.agent_service import catalog_schema_tokens
    from tldw_chatbook.Agents.plain_chat_tool_surface import (
        light_surface_tool_schemas,
    )

    return catalog_schema_tokens(
        light_surface_tool_schemas(),
        model=resolution.model,
        api_endpoint=resolution.execution_key,
        native_tools=True,
    )


def test_switching_a_tool_on_never_leaves_fewer_tools_than_the_default(tmp_path):
    """Review round 3 (R3-3): the light plan's direct disclosure was all or
    nothing, with no discovery fallback, so on a window whose 10% share held
    the safe set but not the safe set plus one switched-on tool, turning that
    tool on left plain chat with NO tools -- fewer than the default. Live on
    an 8,192-token llama.cpp server: the light set measured 780 fenced tokens
    against an 819-token share, and 907 with Read file on (evidence
    g53v3-llama 10, 11). The safe set now survives the trimming ahead of the
    opt-in extras, and the meter counts what the send carries."""
    probe = _native_window(8_192)
    light_tokens = _light_schema_tokens(probe)
    assert save_setting_to_cli_config("tools", "read_file_enabled", True)
    with_read_tokens = _light_schema_tokens(probe)
    assert light_tokens < with_read_tokens
    # The 10% share holds the safe set, but not the safe set plus Read file.
    window = (light_tokens + with_read_tokens) // 2 * 10
    resolution = _native_window(window)
    request = [{"role": "user", "content": "Reply with just: hi"}]
    bridge, gateway, session, assistant_id = _production_bridge(
        tmp_path, [["hi"], ["hi"]]
    )

    _send(
        bridge,
        session,
        assistant_id,
        resolution,
        agent_messages=request,
        local_provider=_AskUserProvider(),
    )
    sent = _native_names(gateway, gateway.calls - 1)
    metered = _row_names(
        _preflight_tools(bridge, resolution, session_id=session.id, messages=request)
    )

    assert sent == LIGHT, sorted(sent)
    assert metered == sent, (sorted(metered), sorted(sent))

    # Control: where the share holds both, the switched-on tool goes out too.
    _send(
        bridge,
        session,
        assistant_id,
        _native_window(with_read_tokens * 10 + 100),
        agent_messages=request,
        local_provider=_AskUserProvider(),
    )
    assert _native_names(gateway, gateway.calls - 1) == LIGHT | {"read_file"}


# -- review round 3: the history preflight -- every send after the first (TE-1)


async def _history_preflight(
    bridge,
    resolution,
    words_per_row,
    *,
    memory=False,
    system_prompt="",
    accounting_sink=None,
    prepare_request=None,
):
    """Drive the real history-path preflight
    (``_apply_conversation_memory_preflight``) for a session holding two
    exchanges of ``words_per_row`` words each plus the current request.

    Returns ``(rows the preflight sized the tools as, messages it hands the
    send)``. Compaction is off, so the preflight returns the request as the
    send gets it; with ``memory`` a stored summary replaces both exchanges.
    """
    from Tests.Chat.test_console_context_compaction import (
        _ControllerGateway,
        _ControllerPersistence,
        _ControllerRepository,
        _memory,
    )
    from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
    from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
    from tldw_chatbook.Chat.console_context_policy import (
        ConsoleContextPolicyOverrides,
        ContextCompactionMode,
    )

    persistence = _ControllerPersistence()
    store = ConsoleChatStore(persistence=persistence)
    session = store.create_session()
    store.persist_session_if_needed(session.id)
    store.set_session_context_policy_overrides(
        session.id,
        ConsoleContextPolicyOverrides(compaction_mode=ContextCompactionMode.OFF),
    )
    for index in range(2):
        for role in (ConsoleMessageRole.USER, ConsoleMessageRole.ASSISTANT):
            store.append_message(
                session.id,
                role=role,
                content=f"{role.value}-{index} " + _words(words_per_row),
                persist=True,
            )
    store.append_message(
        session.id,
        role=ConsoleMessageRole.USER,
        content="Reply with just: hi",
        persist=True,
    )
    assistant = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content="", persist=True
    )
    gateway = _ControllerGateway(context_window_tokens=resolution.context_window.tokens)
    repository = _ControllerRepository(persistence)
    controller = ConsoleChatController(
        store=store, provider_gateway=gateway, context_repository=repository
    )
    controller._agent_bridge = bridge
    if memory:
        snapshots = controller._durable_context_snapshots(session.id)
        repository.memories.append(
            _memory(snapshots, boundary=snapshots[-2].message_id)
        )
    sized: list[list[dict]] = []
    prepare = prepare_request or gateway.prepare_chat_request

    def recording(resolution_, messages, *, tools=None, **kwargs):
        if tools is not None:
            sized.append(list(tools))
        return prepare(resolution_, messages, tools=tools, **kwargs)

    gateway.prepare_chat_request = recording
    raw_request = controller._provider_messages_for_session(
        session.id, annotate_ids=True
    )
    if system_prompt:
        raw_request.insert(0, {"role": "system", "content": system_prompt})
    output, blocked = await controller._apply_conversation_memory_preflight(
        session_id=session.id,
        resolution=resolution,
        provider_messages=raw_request,
        assistant_message_id=assistant.id,
        agent_tools_enabled=True,
    )
    assert blocked is None, blocked
    assert sized, "the preflight never sized the request's tools"
    if accounting_sink is not None:
        accounting_sink.append(
            (
                controller.context_breakdown_accounting(session.id),
                raw_request,
                session.id,
            )
        )
    return sized[0], output


@pytest.mark.parametrize(
    ("full", "words_per_row", "memory", "shape"),
    [
        (False, 20, False, "light"),
        # The history fits the 3,584-token ceiling alone, not beside the
        # light set; the last row alone would fit beside it.
        (False, 800, False, "none"),
        # The stored summary replaces that history: the light set fits again.
        (False, 800, True, "light"),
        # The direct set and discovery no longer fit beside the history; the
        # last row alone leaves room for discovery. ADR-253 then sends
        # compact discovery (find/load plus the progress reader).
        (True, 150, False, "compact"),
        # TASK-34100.5.3.1: a history compact discovery no longer fits beside
        # carries the light set (ask_user off). ``None``: the planner's own
        # boundary.
        (True, None, False, "rung"),
    ],
    ids=[
        "light-short-history",
        "light-long-history",
        "light-memory",
        "full-medium",
        "full-light-rung",
    ],
)
def test_the_history_preflight_counts_what_the_send_carries(
    tmp_path, full, words_per_row, memory, shape
):
    """Review round 3 (TE-1, major): every send after the first goes through
    the history preflight, and nothing guarded its tool count. Sized against
    one row instead of the conversation -- the stand-in shape V2-1 fixed on
    the first-message path -- it counted 3,351 tokens of discovery tools for
    a four-message gpt-4 chat the send carried only the inbox reader for.
    Here the rows the preflight hands ``prepare(tools=...)`` must be the rows
    the send then carries, for the request the preflight returns: the
    retained history plus the memory row that replaces older turns."""
    if full:
        assert save_setting_to_cli_config("tools", "full_agent_tools_enabled", True)
    bridge, gateway, session, assistant_id = _production_bridge(
        tmp_path, [["hi"], ["hi"]]
    )
    # The rung case composes the local tools with ask_user off.
    providers = _no_ask_user() if shape == "rung" else {}
    if full:
        _send(bridge, session, assistant_id, _roomy_native(), **providers)
    resolution = _gpt4_8k()
    if words_per_row is None:
        words_per_row = _past_compact(
            lambda words: asyncio.run(_history_preflight(bridge, resolution, words))[0],
            high=800,
        )

    sized, request = asyncio.run(
        _history_preflight(bridge, resolution, words_per_row, memory=memory)
    )
    if memory:
        assert "Earlier facts." in str(request)
        assert _words(words_per_row) not in str(request)
    light_provider = providers if full else {"local_provider": _AskUserProvider()}
    _send(
        bridge,
        session,
        assistant_id,
        resolution,
        agent_messages=[dict(row) for row in request],
        **light_provider,
    )
    sent = _native_names(gateway, gateway.calls - 1)

    assert _row_names(sized) == sent, (sorted(_row_names(sized)), sorted(sent))
    if shape == "light":
        assert sent == LIGHT, sorted(sent)
    elif shape == "rung":
        assert sent == LIGHT_NO_ASK, sorted(sent)
    elif shape == "compact":
        assert sent == {"find_tools", "load_tools", "read_agent_messages"}, sorted(sent)
    else:
        assert sent == set(), sorted(sent)


# PR3295 review: compare preflight representation with the actual service request.
def _capacity_request(bridge, resolution, session_id, messages, **kwargs):
    from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController

    controller = ConsoleChatController(store=bridge._store, provider_gateway=None)
    controller._agent_bridge = bridge
    captured = []

    def prepare(_resolution, rows, *, tools=(), **_kwargs):
        captured.append((list(rows), list(tools)))
        raise _Captured

    with pytest.raises(_Captured):
        controller._assess_request_capacity_only(
            session_id=session_id,
            owner=ConsoleChatSession(id=session_id),
            resolution=resolution,
            provider_messages=messages,
            prepare=prepare,
            agent_tools_enabled=True,
            assessment_sink=lambda *_args: None,
            **kwargs,
        )
    return captured[0]


@pytest.mark.parametrize("native", [True, False], ids=["native", "fenced"])
@pytest.mark.parametrize("full", [False, True], ids=["light", "full"])
def test_review_preflight_matches_service_request_representation(
    tmp_path, native, full
):
    from tldw_chatbook.Chat.console_provider_gateway import ConsoleProviderGateway

    assert save_setting_to_cli_config("tools", "full_agent_tools_enabled", full)
    bridge, gateway, session, assistant = _production_bridge(tmp_path, [["hi"], ["hi"]])
    bridge._native_tools_enabled = lambda: native
    resolution = _roomy_native()
    request = [{"role": "user", "content": "Reply with just: hi"}]
    _send(bridge, session, assistant, resolution, local_provider=_AskUserProvider())
    rows, tools = _capacity_request(bridge, resolution, session.id, request)
    _send(bridge, session, assistant, resolution, local_provider=_AskUserProvider())
    sent_rows, sent_tools = gateway.messages_seen[-1], gateway.tools_seen[-1] or []
    assert rows == sent_rows
    assert tools == sent_tools
    if not full:
        assert (
            "Answer directly; call a tool only when the request needs one."
            in rows[0]["content"]
        )
    if not native:
        assert tools == []
        assert "calculator" in rows[0]["content"]
    prepare = ConsoleProviderGateway(environ={}).prepare_chat_request
    assert (
        prepare(resolution, rows, tools=tools).accounting
        == prepare(resolution, sent_rows, tools=sent_tools).accounting
    )


@pytest.mark.parametrize(
    "current_words,warm_words,other_session",
    [(3000, 0, False), (0, 3000, False), (3000, 0, True)],
)
def test_review_full_preview_uses_current_session_prompt(
    tmp_path, current_words, warm_words, other_session
):
    assert save_setting_to_cli_config("tools", "full_agent_tools_enabled", True)
    bridge, gateway, session, assistant = _production_bridge(tmp_path, [["hi"], ["hi"]])
    _send(
        bridge,
        session,
        assistant,
        _roomy_native(),
        session_system_prompt=_words(warm_words),
    )
    prompt = _words(current_words)
    request = [{"role": "user", "content": "Reply with just: hi"}]
    resolution = _gpt4_8k()
    rows, tools = _capacity_request(
        bridge,
        resolution,
        "other-session" if other_session else session.id,
        [{"role": "system", "content": prompt}, *request],
    )
    _send(
        bridge,
        session,
        assistant,
        resolution,
        session_system_prompt=prompt,
        agent_messages=request,
    )
    assert tools == (gateway.tools_seen[-1] or [])
    assert rows == gateway.messages_seen[-1]


def test_review_full_plain_fallback_never_resurrects_progress_reader(tmp_path):
    """A frozen fallback never gets the progress reader back: past every
    tier, the full-mode send carries no tools, the meter counts none, and
    neither request names ``read_agent_messages`` or a runtime schema.

    TASK-34100.5.3.1 put the light rung between compact discovery and no
    tools, so the fixed 3,300-word request this test used to send carried
    the light set instead (with the harness's one-word ``ask_user``). Review
    round r1 (G22-CR1-2, G22-TE-5): the length is now the planner's own --
    the shortest message at which even the light set no longer fits -- so
    this stays the send-level pin of the full-mode plain fallback, whatever
    the stand-in's schema size."""
    from tldw_chatbook.Agents.agent_models import RUNTIME_TOOL_NAMES
    from tldw_chatbook.Chat.console_provider_gateway import ConsoleProviderGateway

    assert save_setting_to_cli_config("tools", "full_agent_tools_enabled", True)
    bridge, gateway, session, assistant = _production_bridge(tmp_path, [["hi"], ["hi"]])
    _send(bridge, session, assistant, _roomy_native())
    resolution = _gpt4_8k()

    def tools_for(words: int) -> list:
        return _capacity_request(
            bridge, resolution, session.id, [{"role": "user", "content": _words(words)}]
        )[1]

    words = _past_rung(tools_for)
    # Control: one word shorter a tier still fits -- the light rung here
    # (the harness's one-word ask_user fits where compact does not).
    shorter = _row_names(tools_for(words - 1))
    assert shorter and shorter <= LIGHT | {"find_tools", "load_tools", "read_agent_messages"}, (
        sorted(shorter)
    )
    request = [{"role": "user", "content": _words(words)}]
    rows, tools = _capacity_request(bridge, resolution, session.id, request)
    _send(bridge, session, assistant, resolution, agent_messages=request)
    assert (gateway.tools_seen[-1] or []) == []
    assert tools == []
    assert rows == gateway.messages_seen[-1]
    sent_request = str(gateway.messages_seen[-1])
    assert "read_agent_messages" not in sent_request
    assert not [name for name in RUNTIME_TOOL_NAMES if f'"{name}"' in sent_request]
    assert (
        not ConsoleProviderGateway(environ={})
        .prepare_chat_request(resolution, rows, tools=tools)
        .known_overflow
    )


@pytest.mark.parametrize(
    "bindings", [(), ("summarize",)], ids=["ordinary", "admitted-skill"]
)
def test_review_controller_counts_admitted_skill_surface(tmp_path, bindings):
    bridge, gateway, session, assistant = _production_bridge(tmp_path, [["hi"], ["hi"]])
    resolution = _roomy_native()
    _send(bridge, session, assistant, resolution, turn_skill_bindings=("summarize",))
    request = [
        {
            "role": "user",
            "content": "$summarize is ordinary text without an admitted binding",
        }
    ]
    rows, tools = _capacity_request(
        bridge, resolution, session.id, request, turn_skill_bindings=bindings
    )
    _send(
        bridge,
        session,
        assistant,
        resolution,
        turn_skill_bindings=bindings,
        agent_messages=request,
        **({} if bindings else {"local_provider": _AskUserProvider()}),
    )
    assert tools == (gateway.tools_seen[-1] or [])
    assert rows == gateway.messages_seen[-1]
    assert ("spawn_subagent" in _row_names(tools)) is bool(bindings)


@pytest.mark.parametrize("window,expected", [(4096, 0), (8192, 3)])
def test_review_tools_chip_uses_selected_request_count(tmp_path, window, expected):
    from Tests.Chat.test_console_agent_bridge import _test_resolution
    from tldw_chatbook.Chat.console_display_state import ConsoleControlState

    assert save_setting_to_cli_config("tools", "read_file_enabled", True)
    bridge, gateway, session, assistant = _production_bridge(tmp_path, [["hi"]])
    bridge._native_tools_enabled = lambda: False
    selected = []
    resolution = _test_resolution(
        max_tokens=1024,
        context_window=ContextWindowResolution(window, "server metadata", True),
    )
    _send(
        bridge,
        session,
        assistant,
        resolution,
        local_provider=_AskUserProvider(),
        on_tool_surface_selected=selected.append,
    )
    # TASK-47904: four tools are configured (read_file on), so both windows
    # send fewer, and the chip says how many, why, and their size.
    (selection,) = selected
    assert selection.sent == expected
    assert selection.shortfall == "context window too small"
    assert (selection.schema_tokens > 0) is (expected > 0)
    chip = ConsoleControlState.from_values(
        tool_count=4, tool_surface=selection, tools_estimate=True
    )
    assert chip.tools_active
    assert chip.tools_label == (
        "Tools: none sent (context window too small)"
        if expected == 0
        else f"Tools: 3 sent (context window too small) · "
        f"{format_token_count(selection.schema_tokens)} tokens"
    )


def test_a_tool_the_light_send_left_out_is_not_available(tmp_path):
    """TASK-47849 review: the light set sends three of the four configured
    tools and no load_tools. A call to read_file was told to "Call load_tools
    alone", a tool that request never had; it is now told the tool is not
    available, and the model gets its next turn."""
    import json

    from Tests.Chat.test_console_agent_bridge import _test_resolution
    from tldw_chatbook.Agents.agent_models import RUN_DONE

    assert save_setting_to_cli_config("tools", "read_file_enabled", True)
    fence = "```tool_call\n" + json.dumps({"name": "read_file", "arguments": {"path": "a"}})
    bridge, gateway, session, assistant = _production_bridge(
        tmp_path, [[fence + "\n```"], ["done"]]
    )
    bridge._native_tools_enabled = lambda: False
    selected = []
    resolution = _test_resolution(
        max_tokens=1024,
        context_window=ContextWindowResolution(8192, "server metadata", True),
    )

    outcome = _send(
        bridge,
        session,
        assistant,
        resolution,
        local_provider=_AskUserProvider(),
        on_tool_surface_selected=selected.append,
    )

    assert selected[0].sent == 3
    answer = str(gateway.messages_seen[1])
    assert "Tool not available: read_file. This request did not offer it" in answer
    assert "load_tools" not in answer
    assert outcome.status == RUN_DONE


def _fenced_real_gateway_send(tmp_path, window, prose, then="final"):
    """One fenced Console send through the REAL gateway: the first reply is
    ``prose`` plus a structured read_file call; the later ones are ``then``
    as text, another call (``"call"``), or nothing (``""``)."""
    from Tests.Chat.test_console_agent_bridge import _test_resolution
    from tldw_chatbook.Chat.console_provider_gateway import ConsoleProviderGateway

    assert save_setting_to_cli_config("tools", "read_file_enabled", True)
    requests = []

    def chat_api_call(**kwargs):
        requests.append(kwargs)
        if len(requests) > 1 and then != "call":
            if then:
                yield {"choices": [{"delta": {"content": then}}]}
            return
        if prose and len(requests) == 1:
            yield {"choices": [{"delta": {"content": prose}}]}
        call = {"index": 0, "id": f"w{len(requests)}", "type": "function"}
        function = {"name": "read_file", "arguments": '{"path": "%d"}' % len(requests)}
        yield {"choices": [{"delta": {"tool_calls": [{**call, "function": function}]}}]}

    bridge, _gateway, session, assistant = _production_bridge(tmp_path, [])
    bridge._gateway = ConsoleProviderGateway(chat_api_call_fn=chat_api_call)
    bridge._native_tools_enabled = lambda: False
    selected = []
    resolution = _test_resolution(
        provider="vllm",
        execution_key="vllm",
        readiness_key="vllm",
        base_url="http://127.0.0.1:9188/v1",
        model="m",
        streaming=True,
        max_tokens=1024,
        context_window=ContextWindowResolution(window, "server metadata", True),
    )
    outcome = _send(
        bridge,
        session,
        assistant,
        resolution,
        local_provider=_AskUserProvider(),
        on_tool_surface_selected=selected.append,
    )
    store = bridge._store
    return outcome, requests, selected[0], store.get_message(assistant).content, store, assistant


@pytest.mark.parametrize("prose", ["", "Here is my answer."], ids=["call", "prose-and-call"])
def test_a_fenced_tool_less_send_answers_a_structured_call(tmp_path, prose):
    """TASK-47849 review: a fenced send that offered no tools dropped a
    structured call, so the loop counted an empty turn; with prose beside the
    call, the prose was wiped and the run completed with a blank reply. The
    real gateway now hands the call to the loop, which answers it, and the
    next turn's reply is the one shown."""
    from tldw_chatbook.Agents.agent_models import RUN_DONE

    outcome, requests, selection, shown, *_ = _fenced_real_gateway_send(tmp_path, 4096, prose)

    assert selection.sent == 0
    assert len(requests) == 2 and "tools" not in requests[0]
    assert "Tool not available: read_file. This request offered no tools" in str(requests[1])
    assert outcome.status == RUN_DONE and outcome.final_text == "final"
    assert shown == "final"


def test_a_fenced_send_with_tools_keeps_its_prose_beside_a_structured_call(tmp_path):
    """TASK-47849 review: a fenced send that offers tools asks for fences, so
    the loop drops a structured call; the gateway must not hand it over, or
    the streamed prose is wiped and the run completes with a blank reply."""
    from tldw_chatbook.Agents.agent_models import RUN_DONE

    outcome, requests, selection, shown, *_ = _fenced_real_gateway_send(
        tmp_path, 8192, "Here is my answer."
    )

    assert selection.sent == 3
    assert len(requests) == 1
    assert outcome.status == RUN_DONE and outcome.final_text == "Here is my answer."
    assert shown == "Here is my answer."


@pytest.mark.parametrize("verified", [True, False], ids=["too-small", "unknown"])
def test_tools_chip_names_a_tool_less_send_and_why(tmp_path, verified):
    """TASK-47904, zero-planned: the chip read 'Tools: 3 available' while the
    request carried no tools; now it says none were sent and why."""
    from Tests.Chat.test_console_agent_bridge import _test_resolution
    from tldw_chatbook.Chat.console_display_state import ConsoleControlState

    bridge, gateway, session, assistant = _production_bridge(tmp_path, [["hi"]])
    bridge._native_tools_enabled = lambda: False
    selected = []
    resolution = _test_resolution(
        max_tokens=1024,
        context_window=ContextWindowResolution(
            4096 if verified else 1536, "server metadata", verified
        ),
    )
    _send(
        bridge,
        session,
        assistant,
        resolution,
        local_provider=_AskUserProvider(),
        on_tool_surface_selected=selected.append,
    )

    assert (gateway.tools_seen[-1] or []) == []
    why = "context window too small" if verified else "context window not yet known"
    chip = ConsoleControlState.from_values(
        tool_count=3, tool_surface=selected[0], tools_estimate=True
    )
    assert chip.tools_active
    assert chip.tools_label == f"Tools: none sent ({why})"


@pytest.mark.parametrize("plan", ["full", "compact"])
def test_tools_chip_shows_what_a_full_agent_send_carries(tmp_path, plan):
    """TASK-47904: a full-tools send carried 68 tools (~13.8k tokens of
    schema) with no size shown; a compact one looked the same as a full one."""
    from tldw_chatbook.Chat.console_display_state import ConsoleControlState

    assert save_setting_to_cli_config("tools", "full_agent_tools_enabled", True)
    bridge, gateway, session, assistant = _production_bridge(tmp_path, [["hi"]])
    selected = []
    resolution = _roomy_native() if plan == "full" else _llama_fenced_8k()
    _send(bridge, session, assistant, resolution, on_tool_surface_selected=selected.append)

    (selection,) = selected
    chip = ConsoleControlState.from_values(tool_surface=selection, tools_estimate=True)
    size = f"{format_token_count(selection.schema_tokens)} tokens"
    assert selection.schema_tokens > 0
    if plan == "full":
        assert selection.sent == len(_native_names(gateway))
        assert selection.shortfall == ""
        assert chip.tools_label == f"Tools: {selection.sent} offered · {size}"
    else:
        assert selection.shortfall == "context window too small"
        assert chip.tools_label == (
            f"Tools: {selection.sent} sent (context window too small) · {size}"
        )


def test_a_published_tool_surface_is_what_the_chip_shows_until_the_next_send():
    """PR #4418 review (TASK-47904): the path from the controller to the chip
    had no test. The controller publishes each session's planned send on the
    app (the first one makes the map), the screen reads its session's entry
    for the chip, and the next send's published counts drop that entry."""
    from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
    from tldw_chatbook.Chat.console_display_state import ConsoleControlState
    from tldw_chatbook.Chat.console_tool_chip import (
        WINDOW_TOO_SMALL,
        ToolSurfaceSelection,
    )
    from tldw_chatbook.UI.Screens.chat_screen import ChatScreen

    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=object())
    controller.app = app = SimpleNamespace(console_tool_count=3)  # no surface yet
    screen = ChatScreen.__new__(ChatScreen)
    screen.app_instance = app

    def chip(session_id):
        session = SimpleNamespace(id=session_id)
        surface = ChatScreen._console_tool_surface(screen, session)
        return ConsoleControlState.from_values(
            tool_count=ChatScreen._console_tool_count(screen),
            tools_estimate=True,
            tool_surface=surface,
        ).tools_label

    assert chip("a") == "Tools: 3 available"
    controller._publish_tool_surface("a", ToolSurfaceSelection(0, 0, WINDOW_TOO_SMALL))
    controller._publish_tool_surface("b", ToolSurfaceSelection(5, 1200))
    assert chip("a") == "Tools: none sent (context window too small)"
    assert chip("b") == f"Tools: 5 offered · {format_token_count(1200)} tokens"

    controller._publish_mcp_inspector_counts(None, None, "a")  # a's next send
    assert ChatScreen._console_tool_surface(screen, SimpleNamespace(id="a")) is None
    assert chip("a") == ConsoleControlState.from_values(tools_estimate=True).tools_label
    assert chip("b") == f"Tools: 5 offered · {format_token_count(1200)} tokens"


def test_review_catalog_only_chip_names_availability():
    from tldw_chatbook.Chat.console_display_state import ConsoleControlState

    chip = ConsoleControlState.from_values(tool_count=4, tools_estimate=True)
    assert chip.tools_label == "Tools: 4 available"


@pytest.mark.parametrize(
    "tool_tokens,prompt_delta",
    [(0, 0), (489, 0), (0, 780), (0, -4)],
    ids=["plain", "native", "fenced", "shorter-prompt"],
)
def test_review_next_request_tracks_fresh_draft_with_fixed_accounting(
    tool_tokens, prompt_delta
):
    from tldw_chatbook.Chat.console_cost_tracker import ConsoleCostState
    from tldw_chatbook.Widgets.Console.console_context_controls import (
        build_console_context_cost_state,
        context_token_row,
    )

    _settings, _estimate, before = _meter_state(
        tool_tokens, system_prompt_delta=prompt_delta
    )
    _settings, estimate, after = _meter_state(
        tool_tokens, used_tokens=2014, system_prompt_delta=prompt_delta
    )
    assert before.breakdown_rows == after.breakdown_rows
    assert after.next_request_tokens == before.next_request_tokens + 2000
    expected = 2014 + tool_tokens + prompt_delta
    assert context_token_row("Next request", after.next_request_tokens).endswith(
        f"{expected:,} tokens"
    )
    cost = ConsoleCostState(
        label="$0.00", compact_label="$0.00", tooltip="", alert=False, cold=False
    )
    assert (
        f"Context: ~{expected:,} / "
        in build_console_context_cost_state(after, cost).tooltip
    )
    assert after.request_estimate_label(estimate).startswith(
        f"{expected:,} / 8,192 tokens"
    )


def test_review_next_request_without_accounting_and_with_unknown_inputs():
    from dataclasses import replace
    from tldw_chatbook.Widgets.Console.console_context_controls import (
        build_console_context_control_state,
    )

    settings, estimate, _state = _meter_state(489, used_tokens=2014)
    fresh = build_console_context_control_state(settings=settings, estimate=estimate)
    assert fresh.next_request_tokens == 2014
    assert fresh.request_estimate_label(estimate) == estimate.label
    _settings, unknown, remembered = _meter_state(
        489, used_tokens=None, system_prompt_delta=780
    )
    assert remembered.next_request_tokens is None
    assert remembered.request_estimate_label(unknown) == "Not estimated"
    assert (
        replace(
            remembered, request_tokens=0, system_prompt_delta_tokens=-1000
        ).next_request_tokens
        == 0
    )


@pytest.mark.parametrize("native", [True, False], ids=["native", "fenced"])
def test_review_remembered_prompt_delta_uses_prepared_raw_and_rendered_cost(
    tmp_path, native
):
    from dataclasses import replace
    from tldw_chatbook.Chat.console_provider_gateway import ConsoleProviderGateway
    from tldw_chatbook.Widgets.Console.console_context_controls import (
        build_console_context_control_state,
    )

    bridge, _gateway, _session, _assistant = _production_bridge(tmp_path, [])
    bridge._native_tools_enabled = lambda: native
    resolution = _roomy_native()
    captured = []
    prepare = ConsoleProviderGateway(environ={}).prepare_chat_request
    asyncio.run(
        _history_preflight(
            bridge,
            resolution,
            20,
            system_prompt=_words(500),
            accounting_sink=captured,
            prepare_request=prepare,
        )
    )
    accounting, raw_request, session_id = captured[0]
    original = prepare(resolution, raw_request, apply_safety_window=False)
    surface = bridge.preview_tool_surface(
        resolution, session_id=session_id, messages=raw_request
    )
    rendered = prepare(
        resolution,
        surface.request_messages(raw_request),
        tools=list(surface.tools),
        apply_safety_window=False,
    )
    assert accounting.total_input_tokens == rendered.accounting.total_input_tokens
    assert accounting.system_prompt_delta_tokens > 0
    assert (accounting.tool_schema_tokens > 0) is native
    # Reconstruct the rendered request from the live raw-input estimate: the
    # existing base prompt is counted once, fenced/native additions once.
    settings, estimate, _state = _meter_state(0)
    estimate = replace(estimate, used_tokens=original.accounting.total_input_tokens)
    state = build_console_context_control_state(
        settings=settings, estimate=estimate, accounting=accounting
    )
    assert state.next_request_tokens == rendered.accounting.total_input_tokens
    changed = build_console_context_control_state(
        settings=settings,
        estimate=replace(estimate, used_tokens=estimate.used_tokens + 2000),
        accounting=accounting,
    )
    assert changed.next_request_tokens == state.next_request_tokens + 2000
    assert changed.breakdown_rows == state.breakdown_rows


# ----------------------------------------------------------------------------
# TASK-34100.5.3.1 (ADR-104, 2026-12-11 amendment): with Full agent tools on,
# a send that fits neither the full surface nor compact discovery carries the
# light set when that fits. The meter re-plans with the same inputs, so it
# counts the light set too (the "full-light-rung" cases above, metered ==
# sent == the light set, first message and history alike).
#
# The harness's local stand-in has a one-word ``ask_user`` schema, which fits
# where the real one (780 fenced tokens with the rest of the light set) does
# not. The rung cases therefore compose the local tools with ask_user off, as
# ``[tools] ask_user_enabled = false`` does, so the light set is the real
# calculator and date/time and the result does not depend on the stand-in.
# Every length is the planner's own boundary: the shortest conversation at
# which compact discovery no longer fits.
# ----------------------------------------------------------------------------

LIGHT_NO_ASK = LIGHT - {"ask_user"}


def _no_ask_user() -> dict:
    """``_send`` overrides: the local tools a profile composes with ask_user off."""
    from Tests.Chat.test_console_light_tool_surface import _LocalLikeProvider

    class _NoAskUserLocalProvider(_LocalLikeProvider):
        names = tuple(name for name in _LocalLikeProvider.names if name != "ask_user")

    return {"local_provider": _NoAskUserLocalProvider()}


def _past_compact(rows_for, *, low: int = 1, high: int = 4000) -> int:
    """The smallest word count at which neither the full surface nor compact
    discovery fits any more: the planned tools (``rows_for(words)`` returns
    tool rows) are then only light ones, or none."""

    def full_or_compact(words: int) -> bool:
        return bool(_row_names(rows_for(words)) - LIGHT)

    assert full_or_compact(low), sorted(_row_names(rows_for(low)))
    assert not full_or_compact(high), sorted(_row_names(rows_for(high)))
    while high - low > 1:
        middle = (low + high) // 2
        if full_or_compact(middle):
            low = middle
        else:
            high = middle
    return high


def _past_rung(rows_for, *, low: int = 1, high: int = 4000) -> int:
    """The smallest word count at which the planned request carries no tools
    at all: past the full surface, compact discovery and the light rung."""
    assert _row_names(rows_for(low)), "the shortest request carries no tools"
    assert not _row_names(rows_for(high)), sorted(_row_names(rows_for(high)))
    while high - low > 1:
        middle = (low + high) // 2
        if _row_names(rows_for(middle)):
            low = middle
        else:
            high = middle
    return high


def _llama_fenced_8k():
    from Tests.Chat.test_console_agent_bridge import _test_resolution

    return _test_resolution(
        provider="llama_cpp",
        execution_key="llama_cpp",
        model="qwen2.5-0.5b-instruct-q4_k_m.gguf",
        max_tokens=4096,
        context_window=ContextWindowResolution(8_192, "server metadata", True),
    )


def _shared_system_row(bridge, session_id, words: int) -> str:
    """The system row the meter plans before any full send (fenced tools)."""
    rows, tools = _capacity_request(
        bridge, _llama_fenced_8k(), session_id, [{"role": "user", "content": _words(words)}]
    )
    assert tools == []  # fenced: the tools are in the system row
    return str(rows[0]["content"])


def _fenced_rows_of(system: str) -> list[dict]:
    """The fenced tools a system row lists, as tool-row stand-ins."""
    import re

    names = re.findall(r'^  "name": "([^"]+)"', system, re.MULTILINE)
    return [{"function": {"name": name}} for name in names]


def _shared_fenced_rows(bridge, session_id, words: int) -> list[dict]:
    return _fenced_rows_of(_shared_system_row(bridge, session_id, words))


#: Forty plain tools (review round 2, G22-CR2-1). A fresh profile's shared
#: registry -- calculator, date/time and spawn_subagent -- is so small that
#: its compact discovery outlasts the light set plus the rung's workspace
#: note, so before any full send the estimate goes from compact discovery
#: straight to no tools. Widened by these, in the shared registry and in the
#: send's catalog alike, compact discovery stops first and the estimate
#: reaches the rung, as the send does.
_FILLER_TOOLS = tuple(f"extratool{index:02d}" for index in range(1, 41))


def _widen_shared_registry(bridge) -> dict:
    """Add the filler tools to the bridge's shared registry (what the meter
    plans before any full send) and return ``_send`` overrides whose local
    tools carry them too, with ask_user off."""
    from Tests.Chat.test_console_light_tool_surface import _LocalLikeProvider

    class _FillerProvider(_LocalLikeProvider):
        names = _FILLER_TOOLS

    class _LocalWithFiller(_LocalLikeProvider):
        names = (
            *(name for name in _LocalLikeProvider.names if name != "ask_user"),
            *_FILLER_TOOLS,
        )

    bridge._registry.register_provider(_FillerProvider())
    bridge._allowed_tools = (*bridge._allowed_tools, *_FILLER_TOOLS)
    return {"local_provider": _LocalWithFiller()}


@pytest.mark.parametrize("widened", [False, True], ids=["fresh-registry", "widened-registry"])
def test_before_any_full_send_the_fenced_estimate_sizes_the_rung_as_the_send_does(
    tmp_path, widened
):
    """Before the app's first full send the meter plans over the shared
    registry (``shared_registry_plan_inputs``): a qualified estimate
    (ADR-104, 2026-10-31) whose ordinary shapes still differ from the send
    (TASK-34100.5.3.1.1). This pins one property of it, fenced only (llama.cpp,
    a verified 8,192 window): its light rung is sized with the workspace note
    the send's rung carries, the one built for the rung's own tools in the
    default workspace. So where the estimate counts the rung the send carries
    it too, in the same request, and past it neither carries tools. Ask a
    question is off here (leg 1's profile), so the light set is calculator and
    date/time.

    Review round 2 (G22-CR2-1): sized without that note, the estimate's rung
    fit about one note longer than the send's. In that band the meter
    counted calculator and date/time for a send that carried no tools, where
    dev counted none for both. Both cases send once, at a length measured
    before any send (so the meter is still on the shared registry), and
    compare:

    * ``fresh-registry``: a fresh profile's shared compact discovery outlasts
      the rung with its note (measured: compact to about 3,270 words, the
      send's rung to about 3,210), so at the shared compact boundary -- where
      the unfixed estimate counted the rung -- the estimate counts what the
      send carries: no tools.
    * ``widened-registry``: with ``_FILLER_TOOLS`` compact discovery stops
      first, the estimate counts the rung, and at the longest message it
      still counts it for, the send carries exactly that set in exactly
      that request.

    The ordinary shapes are not compared: before any full send the shared
    registry lacks the send's composed catalog and full workspace note, so
    those stay a qualified estimate until dispatch (ADR-104, 2026-10-31)."""
    assert save_setting_to_cli_config("tools", "full_agent_tools_enabled", True)
    assert save_setting_to_cli_config("tools", "ask_user_enabled", False)
    bridge, gateway, session, assistant = _production_bridge(tmp_path, [["hi"]])
    providers = _widen_shared_registry(bridge) if widened else _no_ask_user()

    def metered_for(words: int) -> list[dict]:
        return _shared_fenced_rows(bridge, session.id, words)

    boundary = _past_compact(metered_for)
    length = boundary
    if widened:
        system = _shared_system_row(bridge, session.id, boundary)
        assert _row_names(metered_for(boundary)) == LIGHT_NO_ASK, system[:600]
        assert "Answer directly; call a tool only when the request needs one." in system
        assert "find_tools" not in system and "read_agent_messages" not in system
        length = _past_rung(metered_for, low=boundary) - 1
    request = [{"role": "user", "content": _words(length)}]
    rows, tools = _capacity_request(bridge, _llama_fenced_8k(), session.id, request)
    metered = _row_names(metered_for(length))
    _send(bridge, session, assistant, _llama_fenced_8k(), agent_messages=request, **providers)
    assert gateway.messages_seen, "the send never reached the provider"
    sent_rows = gateway.messages_seen[-1]
    sent = _row_names(_fenced_rows_of(str(sent_rows[0]["content"])))

    assert sent == metered, (length, sorted(sent), sorted(metered))
    assert tools == (gateway.tools_seen[-1] or [])
    if widened:
        assert metered == LIGHT_NO_ASK, sorted(metered)
        assert rows == sent_rows


@pytest.mark.parametrize("widened", [False, True], ids=["fresh-registry", "widened-registry"])
def test_before_any_full_send_the_meter_never_counts_part_of_the_light_set(
    tmp_path, widened
):
    """AC#3, found live (evidence g22v6-live 35): with Ask a question on, the
    first full send of a session carried no tools while the Context view
    counted "tool schemas 134" -- calculator and date/time. Before any full
    send the meter plans over the shared registry, which lists the built-ins
    but not ``ask_user``, a local tool every send composes; its rung fit
    without ask_user where the send's, all or nothing, did not. An over-count
    there can hold a first message that fits. The shared inputs now carry the
    light set as config composes it, so with ask_user on (the default) the
    meter's rung needs room for ask_user too, exactly as the send's does.

    Review round r1 (G22-CR1-1): the config-composed ask_user sizes only the
    rung. The full path reads no kill switch, and a kill-switched send
    composes no ask_user, so the ordinary estimate keeps the shared
    registry's own tools, as on dev.

    Review round 2 (G22-CR2-1): with the rung sized with its note, a fresh
    profile's shared compact discovery outlasts even the partial set, so the
    ``widened-registry`` case is the one where a rung that dropped ask_user
    would still fit at the boundary (it keeps that re-plan pinned)."""
    assert save_setting_to_cli_config("tools", "full_agent_tools_enabled", True)
    bridge, _gateway, session, _assistant = _production_bridge(tmp_path, [])
    if widened:
        _widen_shared_registry(bridge)

    boundary = _past_compact(lambda words: _shared_fenced_rows(bridge, session.id, words))
    counted = _row_names(_shared_fenced_rows(bridge, session.id, boundary))

    # Fenced, the light set with ask_user (780 tokens) is larger than compact
    # discovery, so where compact stops fitting nothing does.
    assert counted == set(), sorted(counted)
    assert "ask_user" not in _row_names(_shared_fenced_rows(bridge, session.id, 1))


def test_the_meter_rebuilds_the_rung_prompt_from_the_current_session_prompt(
    tmp_path,
):
    """AC#3: the rung's prompt is the light prompt built from the session's
    CURRENT prompt, in the meter's re-plan as in the send. After a send under
    one session prompt, the user changes it; at the rung's length the
    request the meter counts is the request the send then makes, row for
    row.

    The scratch-file built-ins are on (review round r1, G22-TE-2), so the
    full surface's workspace note names them and the rung's own note does
    not: a meter that composed the rung with the full note would differ
    from the send by those lines."""
    from Tests.Chat.test_console_light_tool_surface import (
        _SCRATCH_GATES,
        _SCRATCH_TOOLS,
    )

    assert save_setting_to_cli_config("tools", "full_agent_tools_enabled", True)
    for key in _SCRATCH_GATES:
        assert save_setting_to_cli_config("tools", key, True)
    bridge, gateway, session, assistant = _production_bridge(tmp_path, [["hi"], ["hi"]])
    providers = _no_ask_user()
    _send(bridge, session, assistant, _roomy_native(), **providers)
    prompt = "You answer in one short sentence."
    resolution = _gpt4_8k()

    def capacity(words: int):
        return _capacity_request(
            bridge,
            resolution,
            session.id,
            [
                {"role": "system", "content": prompt},
                {"role": "user", "content": _words(words)},
            ],
        )

    words = _past_compact(lambda count: capacity(count)[1])
    rows, tools = capacity(words)
    _send(
        bridge,
        session,
        assistant,
        resolution,
        session_system_prompt=prompt,
        agent_messages=[{"role": "user", "content": _words(words)}],
        **providers,
    )

    assert _row_names(tools) == LIGHT_NO_ASK, sorted(_row_names(tools))
    assert tools == (gateway.tools_seen[-1] or [])
    assert rows == gateway.messages_seen[-1]
    assert rows[0]["content"].startswith(
        prompt + "\n\nAnswer directly; call a tool only when the request needs one."
    ), rows[0]["content"][:200]
    # Control: one word shorter (compact discovery) the full note names the
    # scratch-file tools; the rung's request names none of them.
    compact_system = str(capacity(words - 1)[0][0]["content"])
    assert all(name in compact_system for name in _SCRATCH_TOOLS), compact_system[-600:]
    for name in _SCRATCH_TOOLS:
        assert name not in str(rows[0]["content"]), (name, rows[0]["content"][-600:])


def test_before_any_full_send_the_kill_switch_estimate_counts_no_ask_user(tmp_path):
    """Review round r1 (G22-CR1-1): before the first full send since the app
    started, the meter plans over the shared registry, and composes the
    light set from config only to size the light rung. With the MCP hub's
    kill switch engaged the send composes no local tools, so it carries no
    ``ask_user``; the ordinary estimate must not count it either (the full
    path reads no kill switch). On a roomy window the meter counts no tool
    that kill-switched send does not carry. (It counts fewer: before any full
    send the shared registry lacks the send's runtime and MCP tools, ADR-104's
    qualified estimate until dispatch.)"""
    assert save_setting_to_cli_config("tools", "full_agent_tools_enabled", True)
    bridge, gateway, session, assistant = _production_bridge(tmp_path, [["hi"]])
    bridge._tool_kill_switch = lambda: True
    roomy = _openai(ContextWindowResolution(1_047_576, "model catalog", True))

    counted = _preflight_tools(bridge, roomy, session_id=session.id)
    # The kill-switched send: no local tools provider and no MCP provider.
    _send(bridge, session, assistant, roomy, local_provider=None, mcp_provider=None)
    sent = gateway.tools_seen[-1] or []

    assert "ask_user" not in _row_names(counted), sorted(_row_names(counted))
    assert "ask_user" not in _row_names(sent), sorted(_row_names(sent))
    assert _row_names(counted) <= _row_names(sent), (
        sorted(_row_names(counted) - _row_names(sent))
    )


@pytest.mark.parametrize(
    ("key", "tool", "turn_on"),
    [
        ("full_agent_tools_enabled", "spawn_subagent", True),
        ("full_agent_tools_enabled", "spawn_subagent", False),
        ("read_file_enabled", "read_file", True),
    ],
    ids=["full-on", "full-off", "read-file-on"],
)
def test_an_open_chat_picks_up_a_gate_flip_at_its_next_send(
    tmp_path, key, tool, turn_on
):
    """TASK-47856: a gate flipped in the MCP hub changes what the open chat's
    next send carries, not only a new chat's."""
    if not turn_on:
        assert save_setting_to_cli_config("tools", key, True)
    bridge, gateway, session, assistant = _production_bridge(tmp_path, [["hi"], ["hi"]])
    assert _send(bridge, session, assistant, _roomy_native()).status == "done"
    assert (tool in _native_names(gateway, 0)) is not turn_on

    assert save_setting_to_cli_config("tools", key, turn_on)
    assert _send(bridge, session, assistant, _roomy_native()).status == "done"

    assert (tool in _native_names(gateway, 1)) is turn_on


@pytest.mark.parametrize("then", ["call", ""], ids=["call", "empty"])
def test_an_answer_beside_an_unoffered_call_stays_visible(tmp_path, then):
    """TASK-47849 review round 2: on a tool-less send, "The answer is 42."
    beside a call was the reply before the call was answered. The stream
    reset wiped it, so a second call left only the stop copy and an empty
    reply left only the gateway's fallback copy."""
    from tldw_chatbook.Agents.agent_models import RUN_DONE, RUN_STUCK
    from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController

    outcome, requests, _selection, _shown, store, assistant = _fenced_real_gateway_send(
        tmp_path, 4096, "The answer is 42.", then
    )

    assert "tools" not in requests[0]
    assert outcome.final_text == "The answer is 42."
    if then:
        assert outcome.status == RUN_STUCK
        copy = ConsoleChatController._agent_failure_visible_copy(outcome)
        assert copy.endswith("nothing ran.\n\nThe answer is 42.")
        return
    assert outcome.status == RUN_DONE
    completed = ConsoleChatController._complete_agent_message(
        SimpleNamespace(store=store), assistant, False, outcome
    )
    assert completed.content == "The answer is 42."
