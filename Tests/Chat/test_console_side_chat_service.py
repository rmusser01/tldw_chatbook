"""Tests for the headless console side-chat service.

Covers: streaming delta join + final outcome, provider-error and cancellation
outcomes, prompt rendering rules, reply buffer capping, model-resolution
precedence (qualified / bare / empty / missing session selection), and the
messages/streaming flags handed to the provider gateway.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace
from typing import Any

import httpx
import pytest

from tldw_chatbook.Provider_Contract import ChatProviderError
from tldw_chatbook.Chat.chat_conversation_service import ChatConversationService
from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
from tldw_chatbook.Chat.console_chat_models import (
    ConsoleChatMessage,
    ConsoleMessageRole,
    ConsoleProviderSelection,
    ConsoleVariantSet,
    ConsoleWorkspaceContext,
)
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
from tldw_chatbook.Chat.console_conversation_hydration import (
    console_messages_from_conversation_tree,
)
from tldw_chatbook.Chat.console_library_destination import resolve_console_destination
from tldw_chatbook.Chat.console_provider_gateway import (
    ConsoleProviderGateway,
    ConsoleProviderResolution,
)
from tldw_chatbook.Chat.message_metadata import MessageMetadata
from tldw_chatbook.Utils.token_counter import ContextWindowResolution
from tldw_chatbook.Chat.console_side_chat import (
    DEFAULT_CONSOLE_SIDECHAT_PROMPT_TEMPLATE,
    SIDE_CHAT_BUFFER_CAP,
    SIDE_CHAT_SYSTEM_PROMPT,
    AdvisorChoice,
    ConsoleSideChatService,
    SideChatOutcome,
    SideChatContextNotice,
    capture_side_chat_snapshot,
    cap_reply_buffer,
    render_prompt,
)
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.config import (
    DEFAULT_CONSOLE_SIDECHAT_PROMPT_TEMPLATE as CONFIG_DEFAULT_TEMPLATE,
)

# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


@dataclass
class FakeResolution:
    """Stand-in for ConsoleProviderResolution; service reads provider/model."""

    provider: str = "openai"
    model: str = "gpt-test"
    ready: bool = True
    visible_copy: str = ""


class FakeGateway:
    """Records selections/messages; replays chunks, errors, or blocking."""

    def __init__(
        self,
        chunks: list[Any] | None = None,
        error: Exception | None = None,
        resolution: FakeResolution | None = None,
        block_after_first_chunk: bool = False,
        error_after_chunks: bool = False,
    ) -> None:
        self.chunks = chunks if chunks is not None else ["Hello", " world"]
        self.error = error
        self.resolution = resolution or FakeResolution()
        self.block_after_first_chunk = block_after_first_chunk
        # When False (default) the error fires before any chunk; when True
        # all chunks stream first and the error lands mid-stream afterwards.
        self.error_after_chunks = error_after_chunks
        self.first_chunk_sent = asyncio.Event()
        self.selections: list[ConsoleProviderSelection] = []
        self.messages: list[list[dict[str, str]]] = []
        self.stream_calls = 0

    @property
    def call_count(self) -> int:
        return len(self.selections)

    async def resolve_for_send(
        self, selection: ConsoleProviderSelection
    ) -> FakeResolution:
        self.selections.append(selection)
        return self.resolution

    async def stream_chat(
        self,
        resolution: FakeResolution,
        messages: list[dict[str, str]],
        *,
        route,
        ephemeral,
        before_provider_dispatch,
        before_fallback_dispatch,
    ):
        assert route is None and ephemeral
        await before_provider_dispatch()
        self.stream_calls += 1
        self.messages.append(messages)
        if self.error is not None and not self.error_after_chunks:
            raise self.error
        for index, chunk in enumerate(self.chunks):
            yield chunk
            if self.block_after_first_chunk and index == 0:
                self.first_chunk_sent.set()
                await asyncio.Event().wait()  # never set: holds the stream open
        if self.error is not None:
            raise self.error


async def collect(service: ConsoleSideChatService, **kwargs: Any) -> list[Any]:
    items: list[Any] = []
    async for item in service.run(**kwargs):
        items.append(item)
    return items


def default_run_kwargs(**overrides: Any) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "selection_quote": "the quoted transcript text",
        "prompt": "Explain this",
        "provider_selection": ConsoleProviderSelection(provider="openai"),
        "sidechat_model": "",
    }
    kwargs.update(overrides)
    return kwargs


# ---------------------------------------------------------------------------
# Streaming semantics
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_stream_yields_deltas_then_complete_outcome_with_identity() -> None:
    gateway = FakeGateway(
        chunks=["Hel", "lo ", "world"],
        resolution=FakeResolution(provider="zai", model="glm-test"),
    )
    service = ConsoleSideChatService(gateway)

    items = await collect(service, **default_run_kwargs())

    deltas = [item for item in items if isinstance(item, str)]
    assert deltas == ["Hel", "lo ", "world"]
    assert items[-1] == SideChatOutcome(
        text="Hello world", provider="zai", model="glm-test", status="complete"
    )


@pytest.mark.asyncio
async def test_non_str_stream_items_are_ignored() -> None:
    tool_calls = object()  # stand-in for ProviderToolCalls
    gateway = FakeGateway(chunks=["Hel", tool_calls, "lo"])
    service = ConsoleSideChatService(gateway)

    items = await collect(service, **default_run_kwargs())

    deltas = [item for item in items if isinstance(item, str)]
    assert deltas == ["Hel", "lo"]
    assert items[-1].text == "Hello"


@pytest.mark.asyncio
async def test_messages_shape_system_then_user_with_selection() -> None:
    gateway = FakeGateway()
    service = ConsoleSideChatService(gateway)

    await collect(
        service, **default_run_kwargs(prompt="Summarize", selection_quote="QUOTE")
    )

    assert gateway.messages == [
        [
            {"role": "system", "content": SIDE_CHAT_SYSTEM_PROMPT},
            {"role": "user", "content": "Summarize\n\nSelected text:\nQUOTE"},
        ]
    ]


@pytest.mark.asyncio
async def test_provider_error_yields_error_outcome_with_empty_text() -> None:
    gateway = FakeGateway(error=ChatProviderError("safe copy"))
    service = ConsoleSideChatService(gateway)

    items = await collect(service, **default_run_kwargs())

    assert items == [
        SideChatOutcome(
            text="",
            provider="openai",
            model="gpt-test",
            status="provider_error",
            error="safe copy",
        )
    ]


@pytest.mark.asyncio
async def test_provider_error_mid_stream_preserves_partial_text() -> None:
    """A provider error after deltas must not wipe the streamed partial reply."""
    gateway = FakeGateway(
        chunks=["Hel", "lo ", "wor"],
        error=ChatProviderError("mid-stream boom"),
        error_after_chunks=True,
    )
    service = ConsoleSideChatService(gateway)

    items = await collect(service, **default_run_kwargs())

    assert items == [
        "Hel",
        "lo ",
        "wor",
        SideChatOutcome(
            text="Hello wor",
            provider="openai",
            model="gpt-test",
            status="provider_error",
            error="mid-stream boom",
        ),
    ]


@pytest.mark.asyncio
async def test_blocked_resolution_yields_provider_error_without_stream_chat() -> None:
    gateway = FakeGateway(
        resolution=FakeResolution(
            provider="openai",
            model="",
            ready=False,
            visible_copy="API key missing for openai",
        )
    )
    service = ConsoleSideChatService(gateway)

    items = await collect(service, **default_run_kwargs())

    assert gateway.call_count == 1
    assert gateway.stream_calls == 0
    assert items == [
        SideChatOutcome(
            text="",
            provider="openai",
            model="",
            status="provider_error",
            error="API key missing for openai",
        )
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["", "   ", None])
async def test_ready_resolution_with_blank_model_yields_provider_error_with_fallback_copy(
    model: str | None,
) -> None:
    gateway = FakeGateway(
        resolution=FakeResolution(
            provider="mistral", model=model, ready=True, visible_copy=""
        )
    )
    service = ConsoleSideChatService(gateway)

    items = await collect(service, **default_run_kwargs())

    assert gateway.stream_calls == 0
    assert items == [
        SideChatOutcome(
            text="",
            provider="mistral",
            model="",
            status="provider_error",
            error="Choose a ready provider and model, then reopen the side chat.",
        )
    ]


@pytest.mark.asyncio
async def test_cancellation_yields_cancelled_outcome_then_reraises() -> None:
    gateway = FakeGateway(
        chunks=["partial "],
        resolution=FakeResolution(provider="anthropic", model="claude-x"),
        block_after_first_chunk=True,
    )
    service = ConsoleSideChatService(gateway)
    collected: list[Any] = []

    async def consume() -> None:
        async for item in service.run(**default_run_kwargs()):
            collected.append(item)

    task = asyncio.create_task(consume())
    await asyncio.wait_for(gateway.first_chunk_sent.wait(), timeout=5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert collected == [
        "partial ",
        SideChatOutcome(
            text="partial ",
            provider="anthropic",
            model="claude-x",
            status="cancelled",
        ),
    ]


# ---------------------------------------------------------------------------
# Model resolution
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_qualified_model_overrides_provider_and_model() -> None:
    gateway = FakeGateway(
        resolution=FakeResolution(provider="mistral", model="mistral-large")
    )
    service = ConsoleSideChatService(gateway)

    await collect(
        service,
        **default_run_kwargs(
            provider_selection=ConsoleProviderSelection(
                provider="openai", base_url="https://session"
            ),
            sidechat_model="mistral/mistral-large-latest",
        ),
    )

    assert gateway.call_count == 1
    recorded = gateway.selections[0]
    assert recorded.provider == "mistral"
    assert recorded.explicit_model == "mistral-large-latest"
    assert recorded.streaming is True


@pytest.mark.asyncio
async def test_qualified_model_works_without_session_selection() -> None:
    gateway = FakeGateway()
    service = ConsoleSideChatService(gateway)

    items = await collect(
        service,
        **default_run_kwargs(provider_selection=None, sidechat_model="openai/gpt-5"),
    )

    assert gateway.call_count == 1
    recorded = gateway.selections[0]
    assert recorded.provider == "openai"
    assert recorded.explicit_model == "gpt-5"
    assert recorded.streaming is True
    assert items[-1].status == "complete"


@pytest.mark.asyncio
async def test_bare_model_keeps_session_provider_and_overrides_model() -> None:
    gateway = FakeGateway()
    service = ConsoleSideChatService(gateway)

    await collect(
        service,
        **default_run_kwargs(
            provider_selection=ConsoleProviderSelection(
                provider="openai", base_url="https://session", explicit_model="gpt-3"
            ),
            sidechat_model="gpt-4o",
        ),
    )

    recorded = gateway.selections[0]
    assert recorded.provider == "openai"
    assert recorded.base_url == "https://session"
    assert recorded.explicit_model == "gpt-4o"
    assert recorded.streaming is True


@pytest.mark.asyncio
async def test_empty_model_uses_session_selection_with_streaming_forced_on() -> None:
    gateway = FakeGateway()
    service = ConsoleSideChatService(gateway)

    await collect(
        service,
        **default_run_kwargs(
            provider_selection=ConsoleProviderSelection(
                provider="anthropic", explicit_model="claude-3", streaming=False
            ),
            sidechat_model="",
        ),
    )

    recorded = gateway.selections[0]
    assert recorded.provider == "anthropic"
    assert recorded.explicit_model == "claude-3"
    assert recorded.streaming is True


@pytest.mark.asyncio
@pytest.mark.parametrize("sidechat_model", ["", "gpt-4o", "   "])
async def test_missing_session_selection_without_qualified_model_errors_before_gateway(
    sidechat_model: str,
) -> None:
    gateway = FakeGateway()
    service = ConsoleSideChatService(gateway)

    items = await collect(
        service,
        **default_run_kwargs(provider_selection=None, sidechat_model=sidechat_model),
    )

    assert gateway.call_count == 0
    assert items == [
        SideChatOutcome(
            text="",
            provider="",
            model="",
            status="provider_error",
            error="No provider available for the side chat.",
        )
    ]


# ---------------------------------------------------------------------------
# render_prompt
# ---------------------------------------------------------------------------


def test_render_prompt_substitutes_selection() -> None:
    assert render_prompt("Summarize: {selection}", "abc") == "Summarize: abc"


def test_render_prompt_leaves_other_braces_literal() -> None:
    assert (
        render_prompt("Use {foo} and {selection} here", "x") == "Use {foo} and x here"
    )


def test_render_prompt_blank_template_falls_back_to_default() -> None:
    assert render_prompt("   ", "sel") == CONFIG_DEFAULT_TEMPLATE.format(
        selection="sel"
    )


def test_render_prompt_missing_placeholder_appends_selection_on_new_line() -> None:
    assert render_prompt("Explain this.", "sel") == "Explain this.\nsel"


# ---------------------------------------------------------------------------
# cap_reply_buffer
# ---------------------------------------------------------------------------


def test_cap_reply_buffer_keeps_short_text_untouched() -> None:
    assert cap_reply_buffer("abc") == "abc"


def test_cap_reply_buffer_keeps_tail_of_oversized_reply() -> None:
    text = "a" * (SIDE_CHAT_BUFFER_CAP + 10)
    capped = cap_reply_buffer(text)
    assert capped == "…\n" + text[-SIDE_CHAT_BUFFER_CAP:]
    assert len(capped) == SIDE_CHAT_BUFFER_CAP + 2


# ---------------------------------------------------------------------------
# Constants re-export sanity
# ---------------------------------------------------------------------------


def test_default_template_matches_config_constant() -> None:
    assert DEFAULT_CONSOLE_SIDECHAT_PROMPT_TEMPLATE == CONFIG_DEFAULT_TEMPLATE


def _row(role, content, **kwargs):
    return ConsoleChatMessage(ConsoleMessageRole(role), content, **kwargs)


def _capture(rows, *, parent=None, destination=None, config=None):
    parent = parent or ConsoleProviderSelection(provider="openai")
    return capture_side_chat_snapshot(
        reversed(rows),
        workspace_id=parent.workspace_context.active_workspace_id,
        parent_selection=parent,
        parent_destination=destination,
        app_config=config,
    )


def test_capture_copies_only_visible_dialogue_and_current_variant():
    variants = ConsoleVariantSet.from_contents(
        turn_id="t", contents=["other branch", "visible answer"], selected_index=1
    )
    user = _row("user", "original question")
    answer = _row(
        "assistant",
        "hidden original",
        variants=variants,
        opaque_thinking_json="private reasoning",
    )
    rows = [
        _row("system", "project instructions"),
        _row("tool", "private result", tool_output_full="full result"),
        _row("user", "machine input", metadata=MessageMetadata(origin="hook")),
        _row("user", "@secret\n<file:secret>\nprivate body\n</file:secret>"),
        _row("user", "attachment", image_data=b"secret"),
        _row("user", "never sent", status="failed"),
        _row("assistant", "quarantined", generation_projection_quarantined=True),
        _row("user", "earlier question"),
        _row("assistant", "<think>private inline reasoning</think>\nvisible reply"),
        user,
        answer,
    ]
    snap = _capture(rows)
    variants.selected_index = 0
    user.content = "changed after opening"
    assert snap.messages == (
        ("user", "earlier question"),
        ("assistant", "visible reply"),
        ("user", "original question"),
        ("assistant", "visible answer"),
    )
    assert snap.omitted
    assert "shortened" in snap.summary
    assert "visible answer" not in repr(snap)


def test_saved_replies_reach_the_snapshot_but_failed_rows_do_not(tmp_path):
    """Finished replies carry a terminal receipt, so rows come from the real store."""
    db = CharactersRAGDB(tmp_path / "chat.db", "side-chat-test")
    try:
        store = ConsoleChatStore(persistence=ChatPersistenceService(db))
        session_id = store.ensure_session().id

        def turn(question, answer, finish):
            user, reply = (
                store.append_message(
                    session_id, role=role, content=content, persist=True
                )
                for role, content in (
                    (ConsoleMessageRole.USER, question),
                    (ConsoleMessageRole.ASSISTANT, ""),
                )
            )
            store.append_stream_chunk(reply.id, answer)
            return finish(reply.id)

        done = turn("first", "finished answer", store.mark_message_complete)
        stopped = turn("second", "stopped answer", store.mark_message_stopped)
        failed = turn("third", "failed answer", store.mark_message_failed)
        store.append_message(
            session_id,
            role=ConsoleMessageRole.USER,
            content="(no speech detected)",
            persist=True,
            metadata=MessageMetadata(transcript_status="empty"),
        )
        assert done.metadata.terminal_receipt_id, "the live omission needs a receipt"
        assert (stopped.status, failed.status) == ("stopped", "failed")

        # Reloading turns the failed row's status into "complete".
        reopened = ConsoleChatStore(persistence=ChatPersistenceService(db))
        conversation_id = store.ensure_session().persisted_conversation_id
        tree = ChatConversationService(db).get_conversation_tree(conversation_id)
        restored = reopened.restore_persisted_session(
            title="Reopened",
            workspace_id=None,
            persisted_conversation_id=conversation_id,
            all_nodes=console_messages_from_conversation_tree(tree, db=db),
        )
        live, reloaded = (
            capture_side_chat_snapshot(
                owner.iter_read_only_messages_newest_first(owner_id),
                workspace_id="test",
            )
            for owner, owner_id in ((store, session_id), (reopened, restored.id))
        )
    finally:
        db.close_connection()
    assert live.messages == (
        ("user", "first"),
        ("assistant", "finished answer"),
        ("user", "second"),
        ("assistant", "stopped answer"),
        ("user", "third"),
    )
    assert reloaded.messages == live.messages
    assert live.omitted and reloaded.omitted


def test_partial_reply_is_included_while_it_streams():
    snap = _capture(
        [
            _row("user", "question"),
            _row(
                "assistant",
                "so far",
                status="streaming",
                assistant_generation_state="streaming",
            ),
        ]
    )
    assert snap.messages == (("user", "question"), ("assistant", "so far"))


def test_capture_stops_scanning_and_bounds_text():
    def long_tool_history():
        for _ in range(65):
            yield _row("tool", "internal")
        pytest.fail("capture scanned the unbounded history")

    snap = capture_side_chat_snapshot(long_tool_history(), workspace_id="test")
    assert snap.omitted and not snap.messages
    huge = _capture([_row("user", "z" * 1_000_000)])
    assert 0 < len(huge.messages[0][1]) <= 16_000
    assert huge.omitted


@pytest.mark.parametrize(
    ("rows", "kept"),
    [
        (
            [("user", "a question"), ("assistant", "z" * 20_000)],
            (("user", "a question"), ("assistant", "z" * 15_000)),
        ),
        (
            [
                ("user", "a question"),
                ("assistant", f"<think>{'r' * 16_000}</think>the answer"),
            ],
            (("user", "a question"), ("assistant", "the answer")),
        ),
        (
            [("user", "q" * 5_000), ("assistant", "z" * 20_000)],
            (("user", "q" * 1_000), ("assistant", "z" * 15_000)),
        ),
        (
            [("user", "q"), ("assistant", "old"), ("user", "z" * 15_500)],
            (("user", "z" * 15_500),),
        ),
        (
            [("user", "cut off")] + [("assistant", "reply"), ("user", "question")] * 8,
            (("user", "question"), *(("assistant", "reply"), ("user", "question")) * 7),
        ),
        (
            [("user", "@a\n<file:a>\nbody\n</file:a>"), ("assistant", "about a")],
            (),
        ),
    ],
    ids=[
        "long-reply",
        "long-reasoning",
        "long-turn",
        "no-room",
        "message-limit",
        "filtered-question",
    ],
)
def test_history_never_opens_with_a_reply(rows, kept):
    """Strict providers reject a request whose first dialogue row is a reply."""
    snap = _capture([_row(role, content) for role, content in rows])
    assert snap.messages == kept
    assert snap.omitted


class WindowedGateway(FakeGateway):
    """Use real model capacity accounting; record the exact dispatch artifact."""

    def __init__(
        self,
        *,
        endpoint="https://api.openai.com/v1",
        provider="openai",
        window_tokens=4096,
    ):
        resolution = ConsoleProviderResolution(
            provider=provider,
            model="side-model",
            ready=True,
            execution_key=provider,
            base_url=endpoint,
            max_tokens=80,
            context_window=ContextWindowResolution(
                window_tokens, "model catalog", True
            ),
        )
        super().__init__(
            resolution=replace(
                resolution, resolved_destination=resolve_console_destination(resolution)
            )
        )
        self.prepare_chat_request = ConsoleProviderGateway(
            environ={}
        ).prepare_chat_request


@pytest.mark.asyncio
async def test_side_model_budget_drops_older_history_and_dispatches_exact_snapshot():
    rows = [
        _row("user", "old " * 2800),
        _row("assistant", "old answer"),
        _row("user", "latest user"),
        _row("assistant", "latest answer"),
    ]
    snapshot = _capture(rows)
    rows[-1].content = "late primary delta"
    gateway = WindowedGateway(window_tokens=1024)
    items = await collect(
        ConsoleSideChatService(gateway),
        **default_run_kwargs(
            selection_quote="", sidechat_model="side-model", snapshot=snapshot
        ),
    )
    prepared = gateway.messages[0]
    assert prepared.dropped_messages == 2
    assert [row["content"] for row in prepared.messages_payload] == [
        "latest user",
        "latest answer",
        "Explain this",
    ]
    assert (
        prepared.accounting.total_input_tokens
        <= prepared.capacity.effective_input_ceiling_tokens
    )
    assert not prepared.tools
    assert isinstance(items[0], SideChatContextNotice)
    assert "2 parent messages included" in items[0].summary
    assert "omitted to fit the model" in items[0].summary


@pytest.mark.asyncio
async def test_advisor_reviews_only_surviving_parent_messages_and_refuses_substitution():
    gateway = WindowedGateway(window_tokens=1024)
    service = ConsoleSideChatService(
        gateway,
        advisor_config=lambda: {"providers": {"OpenAI": ["side-model", "other"]}},
    )
    snapshot = _capture(
        [
            _row("user", "old " * 2800),
            _row("assistant", "old answer"),
            _row("user", "latest user"),
            _row("assistant", "latest answer"),
        ]
    )
    reviews = []

    async def decline(summary, history):
        reviews.append((summary, history))
        return False

    kwargs = default_run_kwargs(snapshot=snapshot, review_advisor=decline)
    refused = await collect(service, advisor=AdvisorChoice("openai", "other"), **kwargs)
    assert refused[-1].status == "provider_error"
    assert not reviews and not gateway.stream_calls
    cancelled = await collect(
        service, advisor=AdvisorChoice("openai", "side-model"), **kwargs
    )
    assert cancelled[-1].status == "cancelled"
    assert len(reviews) == 1 and "omitted to fit" in reviews[0][0]
    assert reviews[0][1] == (("user", "latest user"), ("assistant", "latest answer"))
    assert not gateway.stream_calls


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure", "expected"),
    [("unreadable", "cut short"), ("crash", "could not run")],
)
async def test_interrupted_advisor_keeps_its_partial_answer_and_receipt(
    failure, expected
):
    class InterruptedGateway(WindowedGateway):
        async def stream_chat(self, *args, signals, **kwargs):
            signals.record_usage_payload({"prompt_tokens": 33, "completion_tokens": 7})
            yield "partial advice"
            if failure == "crash":
                raise RuntimeError("private reply text")
            signals.mark_synthetic_fallback()
            yield "placeholder copy"

    async def accept(summary, history):
        return True

    service = ConsoleSideChatService(
        InterruptedGateway(),
        advisor_config=lambda: {"providers": {"OpenAI": ["side-model"]}},
    )
    outcome = (
        await collect(
            service,
            advisor=AdvisorChoice("openai", "side-model"),
            **default_run_kwargs(snapshot=_capture([]), review_advisor=accept),
        )
    )[-1]
    assert outcome.status == "provider_error"
    assert outcome.text == "partial advice"
    assert expected in outcome.error and "private" not in outcome.error
    assert "33 input" in outcome.accounting


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "endpoint"),
    [
        ("another-provider", "https://api.openai.com/v1"),
        ("openai", "https://elsewhere.example/v1"),
        ("openai", "https://api.openai.com/other-tenant"),
    ],
)
async def test_changed_destination_keeps_only_explicit_question_and_selection(
    provider, endpoint
):
    snapshot = _capture([_row("user", "private parent history")])
    gateway = WindowedGateway(endpoint=endpoint, provider=provider)
    items = await collect(
        ConsoleSideChatService(gateway),
        **default_run_kwargs(
            snapshot=snapshot, sidechat_model=f"{provider}/side-model"
        ),
    )
    assert [row["content"] for row in gateway.messages[0].messages_payload] == [
        "Explain this\n\nSelected text:\nthe quoted transcript text"
    ]
    assert "Parent history omitted for this destination" in items[0].summary


@pytest.mark.asyncio
async def test_restore_pins_configured_endpoint_and_retry_rechecks_it():
    config = {
        "api_settings": {"openai": {"api_base_url": "https://proxy.example/tenant-a"}}
    }
    snapshot = _capture([_row("user", "from restored chat")], config=config)
    gateway = WindowedGateway(endpoint="https://proxy.example/tenant-a")
    service = ConsoleSideChatService(gateway)
    kwargs = default_run_kwargs(snapshot=snapshot)
    items = await collect(service, **kwargs)
    assert items[-1].status == "complete"
    assert "1 parent message included" in items[0].summary
    config["api_settings"]["openai"]["api_base_url"] = "https://proxy.example/tenant-b"
    gateway.resolution = WindowedGateway(
        endpoint="https://proxy.example/tenant-b"
    ).resolution
    await collect(service, **kwargs)
    assert len(gateway.messages[-1].messages_payload) == 1


@pytest.mark.asyncio
async def test_oversized_question_refuses_without_gateway_dispatch():
    gateway = WindowedGateway(window_tokens=1024)
    items = await collect(
        ConsoleSideChatService(gateway),
        **default_run_kwargs(prompt="question " * 2_000, snapshot=_capture([])),
    )
    assert gateway.stream_calls == 0
    assert items[-1].status == "provider_error"
    assert "input limit" in items[-1].error


@pytest.mark.asyncio
async def test_owner_rechecked_between_context_notice_and_physical_dispatch():
    gateway = WindowedGateway()
    current = True
    stream = ConsoleSideChatService(gateway).run(
        **default_run_kwargs(
            snapshot=_capture([_row("user", "private")]),
            origin_is_current=lambda: current,
        )
    )
    assert isinstance(await anext(stream), SideChatContextNotice)
    current = False
    rest = [item async for item in stream]
    assert rest[-1].status == "provider_error"
    assert gateway.stream_calls == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "original_endpoint",
    ["https://old.example/v1", "https://proxy.example/tenant-a/v1"],
)
async def test_observed_parent_endpoint_restricts_changed_opening_settings(
    original_endpoint,
):
    new_endpoint = "https://proxy.example/tenant-b/v1"
    original = WindowedGateway(endpoint=original_endpoint).resolution
    snapshot = _capture(
        [
            _row("user", "only the old provider saw this question"),
            _row("assistant", "only the old provider saw this"),
        ],
        destination=original.resolved_destination,
        config={"api_settings": {"openai": {"api_base_url": new_endpoint}}},
    )
    gate = WindowedGateway(endpoint=new_endpoint)
    items = await collect(
        ConsoleSideChatService(gate), **default_run_kwargs(snapshot=snapshot)
    )
    assert "0 parent messages" in items[0].summary
    assert [row["content"] for row in gate.messages[0].messages_payload] == [
        "Explain this\n\nSelected text:\nthe quoted transcript text"
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("family", "endpoint"),
    [
        ("openai_compatible", "https://proxy.example/v1"),
        ("llama_cpp", "http://127.0.0.1:9099"),
    ],
)
async def test_custom_endpoint_identity_includes_the_observed_registry_entry(
    monkeypatch, family, endpoint
):
    config = {
        "custom_endpoints": {
            slug: {
                "display_name": slug,
                "family": family,
                "base_url": endpoint,
            }
            for slug in ["first", "second"]
        }
    }
    transport = httpx.MockTransport(
        lambda _request: httpx.Response(200, json={"data": [{"id": "custom-model"}]})
    )
    async with httpx.AsyncClient(transport=transport) as client:
        gateway = ConsoleProviderGateway(
            config_provider=lambda: config, environ={}, http_client=client
        )
        monkeypatch.setattr(
            gateway, "_schedule_context_window_refresh", lambda _target: None
        )
        selected = ConsoleProviderSelection(
            provider="custom-ep:first", explicit_model="custom-model"
        )
        original = await gateway.resolve_for_send(selected)
        assert original.ready
        snapshot = _capture(
            [_row("user", "private")],
            parent=selected,
            destination=original.resolved_destination,
            config=config,
        )
        assert snapshot.allows(original)
        other = await gateway.resolve_for_send(
            replace(selected, provider="custom-ep:second")
        )
        assert other.ready and original.base_url == other.base_url
        assert not snapshot.allows(other)


@pytest.mark.asyncio
@pytest.mark.parametrize("has_observed_destination", [True, False])
async def test_qwencloud_history_accepts_a_configured_full_request_url(
    monkeypatch, has_observed_destination
):
    config = {
        "api_settings": {
            "qwencloud": {
                "api_key": "test",
                "api_base_url": "https://proxy.example/compatible-mode/v1/chat/completions",
            }
        }
    }
    gateway = ConsoleProviderGateway(config_provider=lambda: config, environ={})
    monkeypatch.setattr(
        gateway, "_schedule_context_window_refresh", lambda _target: None
    )
    selected = ConsoleProviderSelection(
        provider="qwencloud", explicit_model="qwen-plus"
    )
    try:
        resolution = await gateway.resolve_for_send(selected)
        assert resolution.ready
        assert resolution.base_url == "https://proxy.example/compatible-mode/v1"
        snapshot = _capture(
            [_row("user", "parent context")],
            parent=selected,
            destination=(
                resolution.resolved_destination if has_observed_destination else None
            ),
            config=config,
        )
        assert snapshot.allows(resolution)
    finally:
        await gateway.aclose()


@pytest.mark.asyncio
async def test_changed_workspace_refuses_disclosure_before_gateway_resolution():
    gate = WindowedGateway()
    kwargs = default_run_kwargs()
    snapshot = _capture([_row("user", "foreign")])
    selection = kwargs["provider_selection"]
    kwargs["provider_selection"] = replace(
        selection,
        workspace_context=replace(
            selection.workspace_context, active_workspace_id="other"
        ),
    )
    items = await collect(ConsoleSideChatService(gate), **kwargs, snapshot=snapshot)
    assert items[-1].status == "provider_error"
    assert gate.call_count == 0
    assert gate.stream_calls == 0


@pytest.mark.asyncio
async def test_qualified_model_retains_origin_workspace_and_uses_its_own_provider_settings():
    parent = ConsoleProviderSelection(
        provider="llama_cpp",
        base_url="http://127.0.0.1:9099",
        system_prompt="parent instructions",
        workspace_context=ConsoleWorkspaceContext(active_workspace_id="named"),
    )
    snapshot = _capture([_row("user", "from named workspace")], parent=parent)
    gateway = WindowedGateway()
    await collect(
        ConsoleSideChatService(gateway),
        **default_run_kwargs(
            provider_selection=parent,
            sidechat_model="openai/side-model",
            snapshot=snapshot,
        ),
    )
    selection = gateway.selections[0]
    assert selection.workspace_context == parent.workspace_context
    assert selection.base_url is None and selection.system_prompt is None
    assert len(gateway.messages[0].messages_payload) == 1
