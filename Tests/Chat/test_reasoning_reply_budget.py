"""TASK-47851: a reasoning model's default reply budget leaves room to answer.

Live (2026-12-19, llama.cpp + a reasoning model): Max tokens was 4,096, the
value every ``[api_settings.*]`` table in the shipped config template
carries (``Config_Files/default_config.toml``, llama_cpp's ``max_tokens``).
The Console's default chain takes it from that provider table
(``console_session_settings._console_default_layers``, PROVIDER_SCALARS), the
send selection carried it unchanged, and the model spent all of it on
``reasoning_content`` (finish_reason ``length``).

The tests build the send selection the way every Console route does
(``build_console_provider_selection_from_settings``), after the real
``/props`` probe or a real streamed thinking block taught the process that
the model reasons.
"""

from __future__ import annotations

from dataclasses import replace

import httpx
import pytest

from tldw_chatbook.Chat import console_provider_support as support
from tldw_chatbook.Chat.console_chat_controller import (
    build_console_provider_selection_from_settings,
)
from tldw_chatbook.Chat.console_context_window import (
    ContextWindowCache,
    ContextWindowTarget,
)
from tldw_chatbook.Chat.console_session_settings import (
    CONSOLE_SEND_OUTCOMES,
    build_default_console_session_settings,
)

ENDPOINT = "http://127.0.0.1:8080"
FACTORY = {"api_settings": {"llama_cpp": {"api_url": ENDPOINT, "max_tokens": 4096}}}


@pytest.fixture(autouse=True)
def _fresh_process_state(monkeypatch):
    monkeypatch.setattr(support, "_SERVER_REASONING", {}, raising=False)
    monkeypatch.setattr(support, "_REASONING_OBSERVED", set(), raising=False)
    CONSOLE_SEND_OUTCOMES.clear()
    from tldw_chatbook.Utils import egress

    monkeypatch.setattr(egress, "_config_enabled", lambda: True)
    monkeypatch.setattr(egress, "_config_allowed_hosts", frozenset)
    yield
    CONSOLE_SEND_OUTCOMES.clear()


async def _probe(*, n_ctx: int = 262144, reasons: bool = True) -> None:
    caps = {"supports_reasoning_effort": True} if reasons else {"supports_tools": True}
    payload = {"default_generation_settings": {"n_ctx": n_ctx}, "chat_template_caps": caps}

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=payload))
    ) as client:
        await ContextWindowCache().resolve(
            ContextWindowTarget("llama_cpp", "llama_cpp", ENDPOINT, ""), client
        )


def _sent(app_config: dict, **chat) -> int | None:
    """The Max tokens a send of a new llama.cpp chat (plus ``chat``) carries."""
    settings = replace(
        build_default_console_session_settings(app_config, "llama_cpp", "m"), **chat
    )
    return build_console_provider_selection_from_settings(
        settings, app_config=app_config, workspace_context=None
    ).max_tokens


@pytest.mark.asyncio
async def test_a_server_reported_reasoner_gets_room_to_think_and_answer():
    assert _sent(FACTORY) == 4096  # nothing known about the server yet
    await _probe()

    assert _sent(FACTORY) == support.REASONING_DEFAULT_MAX_TOKENS


@pytest.mark.asyncio
async def test_the_budget_is_bounded_by_the_servers_window():
    await _probe(n_ctx=16384)

    assert _sent(FACTORY) == 8192  # half the window stays for input


@pytest.mark.asyncio
async def test_a_small_window_never_lowers_the_factory_value():
    await _probe(n_ctx=4096)

    assert _sent(FACTORY) == 4096


@pytest.mark.asyncio
async def test_a_server_that_does_not_reason_keeps_the_factory_value():
    await _probe(reasons=False)

    assert _sent(FACTORY) == 4096


def test_observed_thinking_marks_the_model_as_a_reasoner():
    from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
    from tldw_chatbook.Chat.console_thinking_capture import ThinkingCapture
    from tldw_chatbook.Chat.console_provider_gateway import ProviderThinkingDelta

    assert _sent(FACTORY) == 4096
    store = ConsoleChatStore()
    session = store.create_session(title="reasoner")
    assistant = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content=""
    )
    live = ThinkingCapture(assistant_owner_id=assistant.id).observe(
        ProviderThinkingDelta(
            text="maze arithmetic",
            provider="llama_cpp",
            model="m",
            protocol="chat_completions",
            source_format="reasoning_content",
        )
    )
    store.replace_message_thinking(assistant.id, live.envelope)

    assert _sent(FACTORY) == support.REASONING_DEFAULT_MAX_TOKENS
    # Another model on the provider has not been seen thinking.
    other = build_default_console_session_settings(FACTORY, "llama_cpp", "other")
    assert (
        build_console_provider_selection_from_settings(
            other, app_config=FACTORY, workspace_context=None
        ).max_tokens
        == 4096
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "app_config,chat",
    [
        # This chat's own Max tokens.
        (FACTORY, {"max_tokens": 8192}),
        (FACTORY, {"max_tokens": 2048}),
        # A model default (Settings ▸ Providers & Models), even at 4,096.
        (
            {"api_settings": {"llama_cpp": {
                "api_url": ENDPOINT, "max_tokens": 4096,
                "model_defaults": {"m": {"max_tokens": 4096}},
            }}},
            {},
        ),
        # Console's Save as default.
        (
            {**FACTORY, "console": {"provider_defaults": {"llama_cpp": {"max_tokens": 4096}}}},
            {},
        ),
        # Console Behavior's global fallback.
        ({**FACTORY, "chat_defaults": {"max_tokens": 4096}}, {}),
        # A hand-edited provider table value other than the template's.
        ({"api_settings": {"llama_cpp": {"api_url": ENDPOINT, "max_tokens": 6000}}}, {}),
        # Blank: nothing is sent and the server decides.
        ({"api_settings": {"llama_cpp": {"api_url": ENDPOINT}}}, {}),
    ],
)
async def test_an_explicit_max_tokens_is_never_overridden(app_config, chat):
    await _probe()
    expected = build_default_console_session_settings(
        app_config, "llama_cpp", "m"
    ).max_tokens
    expected = chat.get("max_tokens", expected)

    assert _sent(app_config, **chat) == expected


@pytest.mark.asyncio
async def test_a_hosted_provider_keeps_its_value():
    """Hosted presets have their own output caps; this default is local only."""
    await _probe()
    config = {"api_settings": {"openai": {"max_tokens": 4096}}}
    settings = build_default_console_session_settings(config, "openai", "gpt-4.1")
    selection = build_console_provider_selection_from_settings(
        settings, app_config=config, workspace_context=None
    )
    assert selection.max_tokens == 4096


# --- The TASK-47844 copy names the budget the request carried ------------------
#
# Chat settings still shows the 4,096 the provider table holds while a
# reasoning model is sent 32,768; "Raise Max tokens" alone would have a user
# type 8,192 and lower the real budget. The copy says above what.


def _length_stop(request):
    import json

    if json.loads(request.content).get("stream"):
        return httpx.Response(
            200,
            text='data: {"choices":[{"delta":{"reasoning_content":"think"}}]}\n\n'
            'data: {"choices":[{"delta":{},"finish_reason":"length"}]}\n\n'
            "data: [DONE]\n\n",
        )
    return httpx.Response(
        200,
        json={
            "choices": [
                {"message": {"content": "", "reasoning_content": "think"},
                 "finish_reason": "length"}
            ]
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [True, False])
async def test_the_direct_llamacpp_stop_names_the_budget_sent(streaming):
    import json

    from tldw_chatbook.Chat.console_provider_gateway import (
        ConsoleProviderGateway,
        ConsoleProviderResolution,
    )
    from tldw_chatbook.Chat.provider_failures import console_failure_copy
    from tldw_chatbook.Provider_Contract import ChatReplyBudgetExhaustedError

    sent = []

    def respond(request):
        sent.append(json.loads(request.content).get("max_tokens"))
        return _length_stop(request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        gateway = ConsoleProviderGateway(http_client=client)
        with pytest.raises(ChatReplyBudgetExhaustedError) as caught:
            async for _item in gateway.stream_chat(
                ConsoleProviderResolution(
                    provider="llama_cpp",
                    execution_key="llama_cpp",
                    model="m",
                    base_url="http://localhost:9099",
                    ready=True,
                    streaming=streaming,
                    max_tokens=32768,
                    thinking_stream_disposition="displayable",
                    thinking_round_trip_version=1,
                ),
                [{"role": "user", "content": "maze"}],
            ):
                pass

    # The unverified 32,000 fallback window caps the reply: the copy names what
    # the wire carried, not the setting.
    (budget,) = sent
    assert 4096 < budget < 32768
    copy = console_failure_copy(caught.value, "Agent run failed")
    assert f"its whole {budget:,}-token Max tokens budget thinking" in copy
    assert f"Raise Max tokens above {budget:,} or lower Reasoning effort" in copy


def test_without_a_known_budget_the_copy_is_unchanged():
    from tldw_chatbook.Provider_Contract import ChatReplyBudgetExhaustedError

    for budget in (None, 0, True, "4096"):
        error = ChatReplyBudgetExhaustedError("llama.cpp", budget=budget)
        assert "used its whole Max tokens budget thinking. Raise Max tokens or" in str(
            error
        )
    plain = ChatReplyBudgetExhaustedError("OpenAI", reasoning=False, budget=4096)
    assert str(plain).endswith("Raise Max tokens above 4,096, then try again.")


@pytest.mark.bootstrap_profile
def test_the_generic_local_stop_names_the_budget_sent(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from tldw_chatbook.LLM_Calls import LLM_API_Calls_Local as local
    from tldw_chatbook.Provider_Contract import ChatReplyBudgetExhaustedError

    monkeypatch.setattr(
        local,
        "get_runtime_config_snapshot",
        lambda: SimpleNamespace(values={"api_settings": {}}),
    )

    def respond(session, url, **kwargs):
        response = Mock(status_code=200)
        response.headers = {"Content-Type": "application/json"}
        response.json.return_value = {
            "choices": [
                {"message": {"content": "", "reasoning_content": "think"},
                 "finish_reason": "length"}
            ]
        }
        return response

    monkeypatch.setattr("requests.Session.post", respond)
    with pytest.raises(ChatReplyBudgetExhaustedError) as caught:
        local._chat_with_openai_compatible_local_server(
            api_base_url="http://localhost:12345/v1",
            model_name="m",
            input_data=[{"role": "user", "content": "maze"}],
            max_tokens=32768,
            streaming=False,
            provider_name="llama.cpp",
        )
    assert "Raise Max tokens above 32,768" in caught.value.console_copy


# --- Review round 1: user-set is told apart from inherited by presence --------
#
# The THIS_CHAT layer was detected by value equality with the default chain,
# so a chat set to 4,096 read as the provider table's value and was sent
# 32,768 while its field showed 4,096.


@pytest.mark.asyncio
async def test_a_chat_set_to_the_factory_value_is_sent_that_value():
    await _probe()

    assert _sent(FACTORY, max_tokens=4096, explicit_fields=("max_tokens",)) == 4096
    # An untouched field still gets the reasoning default.
    assert _sent(FACTORY) == support.REASONING_DEFAULT_MAX_TOKENS


def _max_tokens_submission(store, session_id, *, value, dirty, submission_id):
    from tldw_chatbook.Chat.console_context_policy import (
        ConsoleContextPolicyOverrides,
    )
    from tldw_chatbook.Chat.console_settings_apply import (
        ConsoleSettingsAction,
        ConsoleSettingsDraftState,
        ConsoleSettingsFieldDraft,
        ConsoleSettingsFieldProvenance,
        ConsoleSettingsSubmission,
        ConsoleSettingsSurface,
    )

    settings = store.session_settings(session_id)
    return ConsoleSettingsSubmission(
        submission_id=submission_id,
        action=ConsoleSettingsAction.APPLY_TO_CHAT,
        surface=ConsoleSettingsSurface.FULL_SETTINGS,
        origin=store.capture_console_settings_origin(session_id),
        draft=ConsoleSettingsDraftState(
            # As both surfaces build it: the chat's settings, marks included.
            settings=replace(settings, max_tokens=value),
            context_policy_overrides=ConsoleContextPolicyOverrides(),
            field_drafts=(
                ConsoleSettingsFieldDraft(
                    name="max_tokens",
                    effective_value=value,
                    profile_override=value if dirty else None,
                    provenance=(
                        ConsoleSettingsFieldProvenance.EXPLICIT
                        if dirty
                        else ConsoleSettingsFieldProvenance.INHERITED
                    ),
                    dirty=dirty,
                ),
            ),
            model_drafts=(),
            endpoint_draft=None,
        ),
        user_display_name_override=None,
        default_field_mask=frozenset(),
    )


def test_applying_a_typed_max_tokens_records_it_as_this_chats():
    """Both settings surfaces commit here; a typed field is the chat's own."""
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore

    store = ConsoleChatStore()
    session = store.create_session(
        settings=build_default_console_session_settings(FACTORY, "llama_cpp", "m")
    )

    store.commit_console_settings_live(
        _max_tokens_submission(
            store, session.id, value=4096, dirty=False, submission_id="untouched"
        )
    )
    assert store.session_settings(session.id).explicit_fields == ()

    store.commit_console_settings_live(
        _max_tokens_submission(
            store, session.id, value=4096, dirty=True, submission_id="typed"
        )
    )
    assert store.session_settings(session.id).explicit_fields == ("max_tokens",)

    # A later Apply that leaves the field alone keeps it the chat's.
    store.commit_console_settings_live(
        _max_tokens_submission(
            store, session.id, value=4096, dirty=False, submission_id="later"
        )
    )
    assert store.session_settings(session.id).explicit_fields == ("max_tokens",)


def test_the_chats_own_fields_survive_a_save_and_restore():
    from tldw_chatbook.Chat.console_conversation_hydration import (
        hydrate_console_generation_settings,
    )
    from tldw_chatbook.Chat.console_generation_settings_metadata import (
        merge_console_generation_settings,
        parse_console_generation_settings,
        snapshot_from_session_settings,
    )

    settings = replace(
        build_default_console_session_settings(FACTORY, "llama_cpp", "m"),
        explicit_fields=("max_tokens",),
    )
    metadata = merge_console_generation_settings({}, snapshot_from_session_settings(settings))

    # Older builds read the v1 key's exact shape; the record is a sibling.
    assert "explicit_fields" not in metadata["console_generation_settings"]
    parsed = parse_console_generation_settings(metadata)
    assert parsed.snapshot.explicit_fields == ("max_tokens",)
    restored = hydrate_console_generation_settings(FACTORY, {"metadata": metadata})
    assert restored.settings.explicit_fields == ("max_tokens",)
    # Nothing set: the metadata is exactly what earlier builds wrote.
    plain = merge_console_generation_settings(
        {}, snapshot_from_session_settings(replace(settings, explicit_fields=()))
    )
    assert set(plain) == {"console_generation_settings"}


def test_the_max_tokens_field_learns_what_an_inherited_value_sends():
    from tldw_chatbook.Chat.console_provider_support import (
        reasoning_max_tokens_default,
    )

    assert reasoning_max_tokens_default("llama_cpp", "m", ENDPOINT, 4096) is None
    support.note_reasoning_observed("llama_cpp", "m")

    assert reasoning_max_tokens_default("llama_cpp", "m", ENDPOINT, 4096) == 32768
    assert reasoning_max_tokens_default("llama_cpp", "m", ENDPOINT, 8192) is None
    assert reasoning_max_tokens_default("openai", "m", ENDPOINT, 4096) is None


def test_the_written_v1_snapshot_keeps_its_exact_shape(tmp_path, chachanotes_template_db):
    """TASK-47851 review round 2: the v1 writers spread asdict(), which now carried
    explicit_fields, and older builds' v1 parse wants the exact key set."""
    import json
    import shutil

    from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
    from tldw_chatbook.Chat.console_session_settings import (
        parse_persisted_console_session_settings,
    )
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

    path = tmp_path / "v1.sqlite"
    shutil.copyfile(chachanotes_template_db, path)
    db = CharactersRAGDB(path, "v1-tests")
    try:
        service = ChatPersistenceService(db)
        conversation = service.create_conversation(conversation_title="v1")
        settings = replace(
            build_default_console_session_settings(FACTORY, "llama_cpp", "m"),
            explicit_fields=("max_tokens",),
        )
        assert service.update_conversation_console_session_settings(
            conversation_id=conversation, settings=settings
        )
        raw = db.get_conversation_by_id(conversation)["metadata"]
    finally:
        db.close_connection()

    written = json.loads(raw)["console_session_settings"]
    assert "explicit_fields" not in written
    assert parse_persisted_console_session_settings(raw) == replace(
        settings, explicit_fields=()
    )


# --- PR #4333 review: the bound comes from the window the send itself uses ----
#
# The selection bounded the budget only by the /props n_ctx or a
# CONSOLE_SEND_OUTCOMES record, which lasts 60 s, while the gateway's window
# cache keeps a server's window for 3 TTLs. A vLLM reasoner (window from
# /v1/models) sent again 90 s later carried 32,768 against a 32k window, and
# the capacity check left it no input. The gateway now holds an auto-raised
# budget to half the window it attaches to the send.


async def _gateway_send(gateway, settings, config):
    import asyncio

    selection = build_console_provider_selection_from_settings(
        settings, app_config=config, workspace_context=None
    )
    resolution = await gateway.resolve_for_send(selection)
    await asyncio.gather(
        *set(gateway._context_window_refreshes),
        *list(gateway._reasoning_metadata_refreshes.values()),
    )
    return resolution


@pytest.mark.asyncio
async def test_a_follow_up_send_keeps_the_bound_after_the_window_record_expires(
    monkeypatch,
):
    from tldw_chatbook.Chat import console_context_window
    from tldw_chatbook.Chat.console_provider_gateway import ConsoleProviderGateway

    vllm = "http://localhost:9000"
    config = {"api_settings": {"vllm": {"api_url": vllm, "max_tokens": 4096}}}
    settings = replace(
        build_default_console_session_settings(config, "vllm", "m"), base_url=vllm
    )
    support.note_reasoning_observed("vllm", "m")
    clock = [1000.0]
    monkeypatch.setattr(console_context_window, "monotonic", lambda: clock[0])
    monkeypatch.setattr(CONSOLE_SEND_OUTCOMES, "_clock", lambda: clock[0])
    models = {"data": [{"id": "m", "max_model_len": 32768}]}

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=models))
    ) as client:
        gateway = ConsoleProviderGateway(
            http_client=client, config_provider=lambda: config, environ={}
        )
        await _gateway_send(gateway, settings, config)  # learns the window
        assert (await _gateway_send(gateway, settings, config)).max_tokens == 16384

        clock[0] += 90  # past the 60 s record, inside the cache's 3 TTLs
        assert CONSOLE_SEND_OUTCOMES.window_for("vllm", "m", vllm) is None
        resolution = await _gateway_send(gateway, settings, config)

    assert resolution.context_window.tokens == 32768
    assert resolution.max_tokens == 16384


@pytest.mark.asyncio
async def test_a_saved_context_window_override_bounds_the_auto_budget(monkeypatch):
    """Settings ▸ Advanced ▸ Context window (``model_capabilities``) is the
    window a llama.cpp send uses when ``/props`` reports none."""
    from tldw_chatbook.Chat.console_provider_gateway import ConsoleProviderGateway
    from tldw_chatbook.model_capabilities import ModelCapabilities

    monkeypatch.setattr(
        "tldw_chatbook.model_capabilities._global_capabilities",
        ModelCapabilities({"models": {"m": {"context_window": 32768}}}),
    )
    props = {"chat_template_caps": {"supports_reasoning_effort": True}}  # no n_ctx

    def respond(request):
        if request.url.path == "/props":
            return httpx.Response(200, json=props)
        return httpx.Response(200, json={"data": [{"id": "m"}]})

    settings = build_default_console_session_settings(FACTORY, "llama_cpp", "m")
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        gateway = ConsoleProviderGateway(
            http_client=client, config_provider=lambda: FACTORY, environ={}
        )
        await _gateway_send(gateway, settings, FACTORY)  # reads /props
        resolution = await _gateway_send(gateway, settings, FACTORY)

    assert (resolution.context_window.tokens, resolution.context_window.source) == (
        32768,
        "model catalog",
    )
    assert resolution.max_tokens == 16384


@pytest.mark.asyncio
async def test_the_gateway_never_bounds_a_value_the_user_set():
    """A chat's own 32,768 is sent whole: only the auto-raised budget is held."""
    from tldw_chatbook.Chat.console_provider_gateway import ConsoleProviderGateway

    payload = {
        "default_generation_settings": {"n_ctx": 32768},
        "chat_template_caps": {"supports_reasoning_effort": True},
    }
    settings = replace(
        build_default_console_session_settings(FACTORY, "llama_cpp", "m"),
        max_tokens=32768,
        explicit_fields=("max_tokens",),
    )
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=payload))
    ) as client:
        gateway = ConsoleProviderGateway(
            http_client=client, config_provider=lambda: FACTORY, environ={}
        )
        await _gateway_send(gateway, settings, FACTORY)
        resolution = await _gateway_send(gateway, settings, FACTORY)

    assert resolution.context_window.verified
    assert resolution.max_tokens == 32768
