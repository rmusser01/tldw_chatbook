"""TASK-34100.28 AC#3: the setup probe's turn-scoped profile and reply cap.

The cap and reasoning fields come only from the ``model_capabilities``
predicates (spec D5): 256 output tokens for an ordinary model, thinking off
where a request can turn it off, and the lowest effort plus the minimum
thinking budget + 256 where the model reasons whatever the request says.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from tldw_chatbook.Agents.first_request_window import PLAIN_CHAT_SYSTEM_PROMPT
from tldw_chatbook.Chat.console_chat_models import (
    ConsoleProviderSelection,
    ConsoleWorkspaceContext,
)
from tldw_chatbook.Chat.console_library_policy import (
    ConsoleAssistantLibraryAccess,
    ConsoleAutoRetrieve,
    ConsoleLibraryPolicySnapshot,
)
from tldw_chatbook.Chat.console_prompt_mixins import MixinAttemptSnapshot
from tldw_chatbook.Chat.console_session_settings import ConsoleSessionSettings
from tldw_chatbook.Chat.console_setup_probe_profile import (
    ORDINARY_REPLY_CAP,
    PROBE_MARKER,
    THINKING_REPLY_CAP,
    apply_probe_wire_rows,
    is_probe_configuration,
    probe_configuration,
    probe_reply_plan,
    probe_wire_rows,
)
from tldw_chatbook.Chat.console_turn_context import ConsoleTurnConfigurationSnapshot
from tldw_chatbook.Provider_Contract.sampling_params import MIN_THINKING_BUDGET_TOKENS


def test_the_thinking_cap_is_the_minimum_budget_plus_the_ordinary_reply() -> None:
    assert ORDINARY_REPLY_CAP == 256
    assert THINKING_REPLY_CAP == MIN_THINKING_BUDGET_TOKENS + 256 == 1280


@pytest.mark.parametrize(
    ("provider", "model", "cap", "reasoning", "thinking"),
    [
        # Ordinary models: 256, every reasoning field cleared.
        ("openai", "gpt-4.1-mini", 256, None, None),
        ("llama_cpp", "qwen2.5-0.5b-instruct", 256, None, None),
        # OpenAI reasoning families: the lowest effort the model accepts.
        ("openai", "gpt-5-mini", 1280, "low", None),
        ("openai", "o3-mini", 1280, "low", None),
        # Review round r2 (V2-2): gpt-5.x-pro rejects "low" (a real 400:
        # "Supported values are: 'medium', 'high', and 'xhigh'").
        ("openai", "gpt-5.2-pro", 1280, "medium", None),
        ("openai", "gpt-5.5-pro-2026-04-23", 1280, "medium", None),
        # Anthropic: thinking off where a request can turn it off ...
        ("anthropic", "claude-sonnet-4-5", 256, None, "off"),
        ("anthropic", "claude-sonnet-5", 256, None, "off"),
        # ... and the lowest effort plus the budget where it always runs.
        ("anthropic", "claude-mythos-5", 1280, None, "low"),
        # llama.cpp: "none" only where the model accepts it (Qwen3).
        ("llama_cpp", "qwen3-8b", 256, "none", None),
        # Review round r2 (R2-3): gpt-oss's template has no "none", so it
        # always reasons: its lowest effort, and the thinking cap.
        ("llama_cpp", "gpt-oss-20b", 1280, "low", None),
        ("llama_cpp", "ggml-org/gpt-oss-20b-GGUF", 1280, "low", None),
        ("local_llamacpp", "gpt-oss-120b", 1280, "low", None),
        # Code review (IMPORTANT 1): families that always reason and have no
        # off switch get the thinking cap on llama.cpp as everywhere else.
        ("llama_cpp", "DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf", 1280, None, None),
        ("llama_cpp", "/models/DeepSeek-R1-Distill-Llama-8B-Q4_K_M.gguf", 1280, None, None),
        ("llama_cpp", "qwq-32b-q4_k_m.gguf", 1280, None, None),
        ("llama_cpp", "Kimi-K2-Thinking-Q2_K.gguf", 1280, None, None),
        # Qwen3's thinking-only release ignores "none": no effort, thinking cap.
        ("llama_cpp", "Qwen3-30B-A3B-Thinking-2507-Q4_K_M.gguf", 1280, None, None),
        # Review round r1 (F5): a reasoning model behind another provider
        # sends no effort, so its thinking counts against the cap (the
        # TASK-21515 empty completion). The predicates normalize the prefix.
        ("openrouter", "deepseek/deepseek-v4-flash", 1280, None, None),
        ("openrouter", "moonshotai/kimi-k2-thinking", 1280, None, None),
        ("openrouter", "openai/gpt-5-mini", 1280, None, None),
        # Review round r2 (R2-5): Z.ai's predicate too (GLM >= 5.2 reasons
        # unless asked not to, and an aggregator sends no effort).
        ("openrouter", "z-ai/glm-5.2", 1280, None, None),
        # Code review (IMPORTANT 1): R1, QwQ and thinking-tagged ids on an
        # aggregator or Ollama, and Gemini 2.5 Pro/Flash, which think by
        # default inside maxOutputTokens.
        ("openrouter", "deepseek/deepseek-r1", 1280, None, None),
        ("ollama", "deepseek-r1:7b", 1280, None, None),
        ("openrouter", "qwen/qwq-32b", 1280, None, None),
        ("ollama", "qwq:32b", 1280, None, None),
        ("google", "gemini-2.5-flash", 1280, None, None),
        ("google", "gemini-2.5-pro", 1280, None, None),
        ("openrouter", "google/gemini-2.5-pro", 1280, None, None),
        ("google", "gemini-2.5-flash-lite", 256, None, None),
        # Ollama's handler takes no effort: Qwen3 and gpt-oss think anyway.
        ("ollama", "qwen3:8b", 1280, None, None),
        ("groq", "openai/gpt-oss-20b", 1280, None, None),
        # ... and an ordinary model there keeps 256.
        ("ollama", "llama3.1:8b", 256, None, None),
        ("openrouter", "deepseek/deepseek-chat", 256, None, None),
    ],
)
def test_the_reply_plan_follows_the_model_capability_predicates(
    provider, model, cap, reasoning, thinking
) -> None:
    plan = probe_reply_plan(provider, model)

    assert plan.max_tokens == cap
    assert plan.reasoning_effort == reasoning
    assert plan.thinking_effort == thinking
    assert plan.thinking_budget_tokens is None


@pytest.mark.parametrize(
    ("provider", "model", "thinks"),
    [
        ("llama_cpp", "gpt-oss-20b", True),
        ("llama_cpp", "qwen3-8b", False),
        ("llama_cpp", "qwen2.5-0.5b-instruct", False),
        ("openrouter", "z-ai/glm-5.2", True),
        ("openai", "gpt-5.2-pro", True),
        ("llama_cpp", "DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf", True),
        ("llama_cpp", "Kimi-K2-Thinking-Q2_K.gguf", True),
        ("ollama", "qwq:32b", True),
        ("google", "gemini-2.5-flash", True),
        ("google", "gemini-2.5-flash-lite", False),
    ],
)
def test_a_model_that_reasons_anyway_is_planned_as_thinking(
    provider, model, thinks
) -> None:
    """Review round r2 (R2-3, R2-5): ``thinks_anyway`` says the cap holds the
    minimum thinking budget because the model reasons whatever is sent."""
    assert probe_reply_plan(provider, model).thinks_anyway is thinks


def test_a_probe_parameter_is_one_the_probe_set_differently() -> None:
    plan = probe_reply_plan("openai", "gpt-5-mini")
    own = ConsoleSessionSettings(provider="openai", model="gpt-5-mini")

    changed = plan.changed_parameters(own)
    assert {"reasoning_effort", "reasoning", "effort"} <= changed
    # Coordinator ruling 2026-12-13, pending owner confirmation (code
    # review, Minor 3): every ordinary send carries a reply cap, so a 400
    # naming the cap is never probe-only, whatever value the probe sent.
    assert not changed & {
        "max_tokens",
        "max_completion_tokens",
        "max_output_tokens",
        "maxoutputtokens",
        "num_predict",
        "n_predict",
    }
    assert probe_reply_plan("openai", "gpt-4.1-mini").changed_parameters(
        replace(own, model="gpt-4.1-mini", max_tokens=4096)
    ) == frozenset()
    # The session already sends the same effort: not probe-only either.
    same = replace(own, reasoning_effort="low")
    assert plan.changed_parameters(same) == frozenset()


def _base_snapshot() -> ConsoleTurnConfigurationSnapshot:
    selection = ConsoleProviderSelection(
        provider="anthropic",
        explicit_model="claude-sonnet-4-5",
        max_tokens=8000,
        thinking_effort="high",
        thinking_budget_tokens=4096,
        reasoning_summary="auto",
        system_prompt="You are Ada, a persona with a long story.",
        workspace_context=ConsoleWorkspaceContext(active_workspace_id="project-1"),
    )
    settings = ConsoleSessionSettings(
        provider="anthropic",
        model="claude-sonnet-4-5",
        max_tokens=8000,
        thinking_effort="high",
        thinking_budget_tokens=4096,
        system_prompt="You are Ada, a persona with a long story.",
        pinned_prefill="Sure!",
    )
    return ConsoleTurnConfigurationSnapshot.capture(
        session_id="s-1",
        provider_selection=selection,
        session_settings=settings,
        workspace_roots=("/tmp/project",),
        library_policy_maximum=ConsoleLibraryPolicySnapshot(
            auto_retrieve=ConsoleAutoRetrieve.AUTOMATIC,
            assistant_access=ConsoleAssistantLibraryAccess.ALLOWED,
            policy_revision=3,
            source="new_session",
        ),
        prompt_transform_inputs={
            "conversation_id": "c-1",
            "dictionary_entries": ("entry",),
            "world_books": ("book",),
            "world_enabled": True,
        },
        skill_context_maximum={
            "backend": "local",
            "available_skills": ({"name": "write"},),
            "context_text": "skills",
        },
        tool_configuration={
            "agent_runtime_enabled": True,
            "native_tool_calls_enabled": True,
            "local_tools_enabled": True,
            "direct_library_tools": True,
        },
        persona_policy_rules=({"rule": "x"},),
    )


def test_the_probe_profile_narrows_a_copy_and_never_the_session() -> None:
    base = _base_snapshot()
    plan = probe_reply_plan("anthropic", "claude-sonnet-4-5")

    probe = probe_configuration(base, plan, model="claude-sonnet-4-5")

    assert is_probe_configuration(probe) and not is_probe_configuration(base)
    assert probe.tool_configuration[PROBE_MARKER] is True
    # Zero tools and no tool-protocol prompt: the agent path is off.
    assert probe.tool_configuration["agent_runtime_enabled"] is False
    assert probe.tool_configuration["native_tool_calls_enabled"] is False
    assert probe.tool_configuration["local_tools_enabled"] is False
    assert probe.tool_configuration["direct_library_tools"] is False
    # No retrieval and no Library access.
    assert probe.library_policy_maximum.auto_retrieve is ConsoleAutoRetrieve.NEVER
    assert (
        probe.library_policy_maximum.assistant_access
        is ConsoleAssistantLibraryAccess.BLOCKED
    )
    # No project, workspace or persona instructions, mix-ins or skills.
    assert probe.project_authority is None
    assert probe.workspace_roots == ()
    assert probe.persona_policy_rules == ()
    assert probe.prompt_mixins == MixinAttemptSnapshot()
    assert probe.skill_context_maximum["available_skills"] == ()
    assert probe.skill_context_maximum["context_text"] == ""
    assert probe.prompt_transform_inputs["conversation_id"] is None
    assert probe.prompt_transform_inputs["dictionary_entries"] == ()
    assert probe.prompt_transform_inputs["world_enabled"] is False
    # The minimal system prompt, the plan's cap and thinking off.
    selection = probe.provider_selection
    assert selection.system_prompt == PLAIN_CHAT_SYSTEM_PROMPT
    assert selection.max_tokens == 256
    assert selection.thinking_effort == "off"
    assert selection.thinking_budget_tokens is None
    assert selection.reasoning_summary is None
    assert selection.workspace_context.staged_sources == ()
    assert probe.session_settings.pinned_prefill is None
    assert probe.session_settings.thinking_budget_tokens is None
    # The session's own snapshot is untouched.
    assert base.provider_selection.thinking_budget_tokens == 4096
    assert base.provider_selection.system_prompt.startswith("You are Ada")
    assert base.session_settings.pinned_prefill == "Sure!"
    assert base.tool_configuration["agent_runtime_enabled"] is True


def test_the_wire_rows_are_the_minimal_prompt_and_this_turns_user_row() -> None:
    probe = probe_configuration(
        _base_snapshot(), probe_reply_plan("openai", "gpt-4.1-mini")
    )
    this_turn = {
        "role": "user",
        "content": "Say hi in five words.",
        "_native_message_id": "u-2",
    }
    history = [
        {"role": "system", "content": "persona text"},
        {"role": "user", "content": "an earlier test", "_native_message_id": "u-1"},
        {"role": "assistant", "content": "an earlier reply", "_native_message_id": "a-1"},
        this_turn,
        # A row a transform appended after the turn (a hook's context).
        {"role": "user", "content": "<hook context>"},
    ]

    rows = apply_probe_wire_rows(probe, history)

    assert rows == [{"role": "system", "content": PLAIN_CHAT_SYSTEM_PROMPT}, this_turn]
    # Any other turn is untouched.
    assert apply_probe_wire_rows(_base_snapshot(), history) == history
    assert probe_wire_rows("hi") == [
        {"role": "system", "content": PLAIN_CHAT_SYSTEM_PROMPT},
        {"role": "user", "content": "hi"},
    ]
