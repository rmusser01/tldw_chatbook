"""Ephemeral Console side-chat modal (selection menu phase 2, task 4).

Covers: More Details auto-send on mount + streaming into the reply area, Ask
mode waiting for Send, Stop cancellation (Cancelling… then the cancelled
outcome with Retry — and, in Ask mode, Send returning so an edited prompt is
submittable while Retry resends the last prompt unchanged), provider errors
surfacing inline with Retry (mid-stream errors keep the streamed partial
text), Escape mid-stream cancelling the worker and dismissing, reply-buffer
tail capping, the read-only quote block, the provider·model summary line,
and worker isolation (non-exclusive ``console-side-chat`` group). All
against the real ``ConsoleSideChatService`` backed by a fake gateway — no
live LLM.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest
from textual.screen import Screen
from textual.widgets import Button, Select, Static, TextArea

from Tests.UI.consolidated_css import ConsolidatedCSSApp
from Tests.UI.removal_window import until
from tldw_chatbook.Provider_Contract import ChatProviderError
from tldw_chatbook.Chat.console_chat_models import ConsoleProviderSelection
from tldw_chatbook.Chat.console_side_chat import (
    SIDE_CHAT_BUFFER_CAP,
    ConsoleSideChatService,
    SideChatSnapshot,
    capture_side_chat_snapshot,
)
from tldw_chatbook.Widgets.Console.console_side_chat_modal import (
    ConsoleSideChatModal,
)

# ---------------------------------------------------------------------------
# Fakes (mirrors Tests/Chat/test_console_side_chat_service.py)
# ---------------------------------------------------------------------------


@dataclass
class FakeResolution:
    provider: str = "openai"
    model: str = "gpt-test"
    selected_provider: str = ""
    base_url: str = "https://api.openai.com/v1"
    resolved_destination: Any = None
    ready: bool = True
    visible_copy: str = ""


class FakeGateway:
    """Records selections/messages; replays chunks, errors, or blocks."""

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
        self.messages: list[list[dict[str, str]]] = []
        self.stream_calls = 0

    async def resolve_for_send(
        self, selection: ConsoleProviderSelection
    ) -> FakeResolution:
        return self.resolution

    def prepare_chat_request(self, resolution, messages, **kwargs):
        return SimpleNamespace(
            messages=messages,
            known_overflow=False,
            dropped_messages=0,
            capacity=SimpleNamespace(effective_input_ceiling_tokens=1000),
            accounting=SimpleNamespace(total_input_tokens=73),
        )

    async def stream_chat(
        self,
        resolution: FakeResolution,
        messages,
        *,
        route=None,
        ephemeral=True,
        before_provider_dispatch=None,
        **kwargs,
    ):
        if before_provider_dispatch:
            await before_provider_dispatch()
        messages = getattr(messages, "messages", messages)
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


QUOTE = "the quoted transcript text"
AUTO_PROMPT = "Explain this"
_SESSION_SELECTION = ConsoleProviderSelection(provider="openai")


def _service(gateway: FakeGateway) -> ConsoleSideChatService:
    return ConsoleSideChatService(gateway)


def _modal(
    gateway: FakeGateway,
    *,
    auto: bool = True,
    quote: str = QUOTE,
    provider_selection: ConsoleProviderSelection | None = _SESSION_SELECTION,
    sidechat_model: str = "",
    callback: Any = None,
    snapshot: SideChatSnapshot | None = None,
    origin_is_current: Callable[[], bool] | None = None,
    retain_answer: Any = None,
) -> ConsoleSideChatModal:
    return ConsoleSideChatModal(
        service=_service(gateway),
        provider_selection=provider_selection,
        sidechat_model=sidechat_model,
        quote=quote,
        auto_send_prompt=AUTO_PROMPT if auto else None,
        callback=callback,
        snapshot=snapshot,
        origin_is_current=origin_is_current,
        retain_answer=retain_answer,
    )


class _SideChatApp(ConsolidatedCSSApp[None]):
    CSS = "Screen { align: center middle; }"

    def __init__(self) -> None:
        super().__init__()
        self.results: list[object] = []


def _text(modal: ConsoleSideChatModal, selector: str) -> str:
    return str(modal.query_one(selector, Static).render())


def _displayed(modal: ConsoleSideChatModal, selector: str) -> bool:
    return bool(modal.query_one(selector).display)


async def _await_status(
    modal: ConsoleSideChatModal, expected: str, wait_seconds: float = 5.0
) -> None:
    deadline = asyncio.get_running_loop().time() + wait_seconds
    while _text(modal, "#console-side-chat-status") != expected:
        if asyncio.get_running_loop().time() > deadline:
            pytest.fail(
                f"status never became {expected!r}; "
                f"last={_text(modal, '#console-side-chat-status')!r}"
            )
        await asyncio.sleep(0.02)


async def _await_button_settled(
    modal: ConsoleSideChatModal, selector: str, wait_seconds: float = 5.0
) -> None:
    """Wait out Textual's ``-active`` click debounce: a second click on a
    still-``-active`` Button is intentionally swallowed by ``_on_click``."""
    button = modal.query_one(selector, Button)
    deadline = asyncio.get_running_loop().time() + wait_seconds
    while button.has_class("-active"):
        if asyncio.get_running_loop().time() > deadline:
            pytest.fail(f"{selector} never settled after its click animation")
        await asyncio.sleep(0.02)


async def _await_stream_calls(
    gateway: FakeGateway, expected: int, wait_seconds: float = 5.0
) -> None:
    """Wait until the gateway has seen ``expected`` stream_chat calls."""
    deadline = asyncio.get_running_loop().time() + wait_seconds
    while gateway.stream_calls < expected:
        if asyncio.get_running_loop().time() > deadline:
            pytest.fail(
                f"stream_calls never reached {expected}; last={gateway.stream_calls}"
            )
        await asyncio.sleep(0.02)


@pytest.mark.asyncio
async def test_stopped_advisor_keeps_partial_text_and_reported_usage():
    class MeteredGateway(FakeGateway):
        async def stream_chat(self, *args, **kwargs):
            kwargs["signals"].record_usage_payload(
                {"prompt_tokens": 33, "completion_tokens": 7}
            )
            async for chunk in super().stream_chat(*args, **kwargs):
                yield chunk

    gateway = MeteredGateway(chunks=["partial"], block_after_first_chunk=True)
    service = ConsoleSideChatService(
        gateway, advisor_config=lambda: {"providers": {"openai": ["gpt-test"]}}
    )
    modal = ConsoleSideChatModal(
        service=service,
        provider_selection=_SESSION_SELECTION,
        sidechat_model="",
        quote="",
        auto_send_prompt=None,
        snapshot=capture_side_chat_snapshot(
            (), workspace_id=_SESSION_SELECTION.workspace_context.active_workspace_id
        ),
    )
    app = _SideChatApp()
    async with app.run_test(size=(80, 24)) as pilot:
        await app.push_screen(modal)
        modal.query_one(
            "#console-side-chat-advisor", Select
        ).value = service.advisor_choices()[0]
        modal.query_one("#console-side-chat-prompt", TextArea).text = "Check"
        await pilot.pause()
        await pilot.click("#console-side-chat-send")
        await _await_status(modal, "Review before sending.")
        await pilot.click("#console-side-chat-confirm")
        await asyncio.wait_for(gateway.first_chunk_sent.wait(), timeout=5)
        await pilot.click("#console-side-chat-stop")
        await _await_status(modal, "Cancelled.")
        await until(lambda: "33 input" in _text(modal, "#console-side-chat-identity"))
        assert gateway.stream_calls == 1
        assert _text(modal, "#console-side-chat-reply") == "partial"
        assert "Partial usage" in _text(modal, "#console-side-chat-identity")


@pytest.mark.asyncio
async def test_advisor_cancel_review_timeout_and_retry_keep_the_exact_choice():
    gateway = FakeGateway(
        resolution=FakeResolution(
            resolved_destination=SimpleNamespace(
                endpoint_identity="api.openai.com",
                history_disclosure_fingerprint="observed",
            )
        ),
        error=TimeoutError(),
    )
    primary = ConsoleProviderSelection(provider="openai", explicit_model="primary")
    snapshot = capture_side_chat_snapshot(
        (),
        workspace_id=primary.workspace_context.active_workspace_id,
        parent_selection=primary,
        parent_destination=gateway.resolution.resolved_destination,
    )
    service = ConsoleSideChatService(
        gateway, advisor_config=lambda: {"providers": {"openai": ["gpt-test"]}}
    )
    modal = ConsoleSideChatModal(
        service=service,
        provider_selection=primary,
        sidechat_model="",
        quote=QUOTE,
        auto_send_prompt=None,
        snapshot=snapshot,
    )
    app = _SideChatApp()
    async with app.run_test(size=(100, 40)) as pilot:
        await app.push_screen(modal)
        picker = modal.query_one("#console-side-chat-advisor", Select)
        prompt = modal.query_one("#console-side-chat-prompt", TextArea)
        prompt.load_text("Check [this]")
        picker.focus()
        await pilot.press("enter", "down", "enter")
        await pilot.pause()
        assert picker.value == service.advisor_choices()[0]
        assert str(modal.query_one("#console-side-chat-send", Button).label) == "Review"
        await pilot.click("#console-side-chat-send")
        await _await_status(modal, "Review before sending.")
        assert "Check [this]" in _text(modal, "#console-side-chat-preview")
        assert QUOTE in _text(modal, "#console-side-chat-preview")
        assert picker.disabled and prompt.read_only
        await pilot.click("#console-side-chat-stop")
        await _await_status(modal, "Cancelled.")
        assert gateway.stream_calls == 0 and not picker.disabled
        prompt.load_text("Edited")
        await pilot.click("#console-side-chat-retry")
        await _await_status(modal, "Review before sending.")
        assert "Check [this]" in _text(modal, "#console-side-chat-preview")
        assert "Edited" not in _text(modal, "#console-side-chat-preview")
        confirm = modal.query_one("#console-side-chat-confirm", Button)
        confirm.press()
        confirm.press()
        await _await_status(modal, "Provider error: Advisor request timed out.")
        assert gateway.stream_calls == 1
        gateway.error = None
        await pilot.pause()
        await _await_button_settled(modal, "#console-side-chat-retry")
        assert await pilot.click("#console-side-chat-retry")
        await _await_status(modal, "Review before sending.")
        await _await_button_settled(modal, "#console-side-chat-confirm")
        await pilot.click("#console-side-chat-confirm")
        await _await_status(modal, "Complete.")
        assert gateway.stream_calls == 2
        assert gateway.messages[0] == gateway.messages[1]
        assert "Check [this]" in gateway.messages[1][-1]["content"]
        identity = _text(modal, "#console-side-chat-identity")
        assert "Advisor #3" in identity and "openai·gpt-test" in identity
        assert "usage unavailable" in identity.lower()
        assert picker.value != service.advisor_choices()[0]
        assert primary.explicit_model == "primary" and prompt.text == "Edited"


# ---------------------------------------------------------------------------
# More Details (auto-send) mode
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_more_details_auto_sends_on_mount_and_streams_into_reply():
    gateway = FakeGateway(chunks=["Hel", "lo ", "world"])
    modal = _modal(gateway)

    app = _SideChatApp()
    async with app.run_test(size=(100, 40)) as _pilot:
        await app.push_screen(modal, callback=app.results.append)
        await _await_status(modal, "Complete.")

        assert _text(modal, "#console-side-chat-reply") == "Hello world"
        # One send, carrying the rendered prompt and the quoted selection.
        assert gateway.stream_calls == 1
        user_content = gateway.messages[0][1]["content"]
        assert AUTO_PROMPT in user_content
        assert QUOTE in user_content
        # Auto mode hides the prompt input and all ask/stream affordances.
        assert not _displayed(modal, "#console-side-chat-prompt")
        assert not _displayed(modal, "#console-side-chat-send")
        assert not _displayed(modal, "#console-side-chat-stop")
        assert not _displayed(modal, "#console-side-chat-retry")
        assert _displayed(modal, "#console-side-chat-close")
        # Worker isolation: non-exclusive, side-chat-only group (spec §2).
        worker = modal._sidechat_worker
        assert worker is not None
        assert worker.group == "console-side-chat"


# ---------------------------------------------------------------------------
# Ask (freeform) mode
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ask_mode_waits_for_send_then_streams():
    gateway = FakeGateway(chunks=["Answer"])
    modal = _modal(gateway, auto=False)

    app = _SideChatApp()
    async with app.run_test(size=(100, 40)) as pilot:
        await app.push_screen(modal, callback=app.results.append)
        await pilot.pause()

        prompt_area = modal.query_one("#console-side-chat-prompt", TextArea)
        assert prompt_area.display  # visible and empty in Ask mode
        assert prompt_area.text == ""
        assert gateway.stream_calls == 0  # nothing sent until Send

        # Blank Send is refused inline.
        await pilot.click("#console-side-chat-send")
        await pilot.pause()
        assert gateway.stream_calls == 0
        assert _text(modal, "#console-side-chat-status") == "Type a question first."

        prompt_area.text = "What does this mean?"
        await _await_button_settled(modal, "#console-side-chat-send")
        await pilot.click("#console-side-chat-send")
        await _await_status(modal, "Complete.")

        assert gateway.stream_calls == 1
        assert "What does this mean?" in gateway.messages[0][1]["content"]
        assert _text(modal, "#console-side-chat-reply") == "Answer"


# ---------------------------------------------------------------------------
# Stop / cancellation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_stop_cancels_then_shows_cancelled_outcome_and_retry_reruns():
    gateway = FakeGateway(chunks=["partial "], block_after_first_chunk=True)
    modal = _modal(gateway)

    app = _SideChatApp()
    async with app.run_test(size=(100, 40)) as pilot:
        await app.push_screen(modal, callback=app.results.append)
        await asyncio.wait_for(gateway.first_chunk_sent.wait(), timeout=5)

        # The intermediate "Cancelling…" state is set synchronously by Stop.
        modal._stop_streaming()
        assert _text(modal, "#console-side-chat-status") == "Cancelling…"

        await _await_status(modal, "Cancelled.")
        assert "partial" in _text(modal, "#console-side-chat-reply")
        assert _displayed(modal, "#console-side-chat-retry")
        assert not _displayed(modal, "#console-side-chat-stop")

        # Retry re-runs the same prompt.
        await pilot.click("#console-side-chat-retry")
        await pilot.pause()
        assert gateway.stream_calls == 2
        assert "Explain this" in gateway.messages[1][1]["content"]

        await pilot.press("escape")
        await pilot.pause()


@pytest.mark.asyncio
async def test_stop_button_cancels_a_streaming_side_chat():
    gateway = FakeGateway(chunks=["partial "], block_after_first_chunk=True)
    modal = _modal(gateway)

    app = _SideChatApp()
    async with app.run_test(size=(100, 40)) as pilot:
        await app.push_screen(modal, callback=app.results.append)
        await asyncio.wait_for(gateway.first_chunk_sent.wait(), timeout=5)

        await pilot.click("#console-side-chat-stop")
        await _await_status(modal, "Cancelled.")

        await pilot.press("escape")
        await pilot.pause()


@pytest.mark.asyncio
async def test_ask_mode_after_stop_send_uses_edited_text_and_retry_uses_original():
    """Ask mode must not dead-end after a stop: the editable prompt area is
    still up, so Send (reads the TextArea) returns alongside Retry (resends
    the last prompt unchanged)."""
    gateway = FakeGateway(chunks=["partial "], block_after_first_chunk=True)
    modal = _modal(gateway, auto=False)

    app = _SideChatApp()
    async with app.run_test(size=(100, 40)) as pilot:
        await app.push_screen(modal, callback=app.results.append)
        await pilot.pause()

        prompt_area = modal.query_one("#console-side-chat-prompt", TextArea)
        prompt_area.text = "original question"
        await _await_button_settled(modal, "#console-side-chat-send")
        await pilot.click("#console-side-chat-send")
        await asyncio.wait_for(gateway.first_chunk_sent.wait(), timeout=5)

        modal._stop_streaming()
        await _await_status(modal, "Cancelled.")
        assert _displayed(modal, "#console-side-chat-send")
        assert _displayed(modal, "#console-side-chat-retry")
        assert not _displayed(modal, "#console-side-chat-stop")

        # Retry resends the last prompt unchanged, ignoring the edited area.
        prompt_area.text = "edited question"
        await _await_button_settled(modal, "#console-side-chat-retry")
        await pilot.click("#console-side-chat-retry")
        await _await_stream_calls(gateway, 2)
        assert "original question" in gateway.messages[1][1]["content"]
        assert "edited question" not in gateway.messages[1][1]["content"]

        # Stop again, then Send submits the edited TextArea content.
        modal._stop_streaming()
        await _await_status(modal, "Cancelled.")
        await _await_button_settled(modal, "#console-side-chat-send")
        await pilot.click("#console-side-chat-send")
        await _await_stream_calls(gateway, 3)
        assert "edited question" in gateway.messages[2][1]["content"]

        await pilot.press("escape")
        await pilot.pause()


# ---------------------------------------------------------------------------
# Provider errors
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_provider_error_shows_inline_and_retry_reruns():
    gateway = FakeGateway(error=ChatProviderError("safe copy"))
    modal = _modal(gateway)

    app = _SideChatApp()
    async with app.run_test(size=(100, 40)) as pilot:
        await app.push_screen(modal, callback=app.results.append)
        await _await_status(modal, "Provider error: safe copy")

        assert _displayed(modal, "#console-side-chat-retry")
        assert not _displayed(modal, "#console-side-chat-stop")
        assert _text(modal, "#console-side-chat-reply") == ""

        await pilot.click("#console-side-chat-retry")
        await pilot.pause()
        assert gateway.stream_calls == 2

        await pilot.press("escape")
        await pilot.pause()


@pytest.mark.asyncio
async def test_ask_mode_provider_error_keeps_send_for_edited_prompt():
    gateway = FakeGateway(error=ChatProviderError("safe copy"))
    modal = _modal(gateway, auto=False)

    app = _SideChatApp()
    async with app.run_test(size=(100, 40)) as pilot:
        await app.push_screen(modal, callback=app.results.append)
        await pilot.pause()

        prompt_area = modal.query_one("#console-side-chat-prompt", TextArea)
        prompt_area.text = "first question"
        await _await_button_settled(modal, "#console-side-chat-send")
        await pilot.click("#console-side-chat-send")
        await _await_status(modal, "Provider error: safe copy")

        # Send must stay available alongside Retry so an edited prompt can
        # be submitted without reopening the modal.
        assert _displayed(modal, "#console-side-chat-send")
        assert _displayed(modal, "#console-side-chat-retry")

        prompt_area.text = "second question"
        await _await_button_settled(modal, "#console-side-chat-send")
        await pilot.click("#console-side-chat-send")
        await _await_stream_calls(gateway, 2)
        assert "second question" in gateway.messages[1][1]["content"]

        await pilot.press("escape")
        await pilot.pause()


@pytest.mark.asyncio
async def test_provider_error_mid_stream_keeps_partial_reply():
    """A mid-stream provider error must not blank the already-streamed text."""
    gateway = FakeGateway(
        chunks=["partial answer"],
        error=ChatProviderError("mid-stream boom"),
        error_after_chunks=True,
    )
    modal = _modal(gateway)

    app = _SideChatApp()
    async with app.run_test(size=(100, 40)) as pilot:
        await app.push_screen(modal, callback=app.results.append)
        await _await_status(modal, "Provider error: mid-stream boom")

        assert _text(modal, "#console-side-chat-reply") == "partial answer"
        assert _displayed(modal, "#console-side-chat-retry")

        await pilot.press("escape")
        await pilot.pause()


# ---------------------------------------------------------------------------
# Escape mid-stream
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_escape_mid_stream_cancels_worker_and_dismisses():
    gateway = FakeGateway(chunks=["partial "], block_after_first_chunk=True)
    modal = _modal(gateway)

    app = _SideChatApp()
    host: Screen[None] | None = None
    async with app.run_test(size=(100, 40)) as pilot:
        host = app.screen
        await app.push_screen(modal, callback=app.results.append)
        await asyncio.wait_for(gateway.first_chunk_sent.wait(), timeout=5)

        await pilot.press("escape")
        await pilot.pause()
        await pilot.pause()

        assert app.screen is host
        assert app.results == [None]
        worker = modal._sidechat_worker
        assert worker is not None
        assert worker.is_cancelled or worker.is_finished


# ---------------------------------------------------------------------------
# Reply buffer cap
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_reply_buffer_is_tail_capped():
    raw = "a" * (SIDE_CHAT_BUFFER_CAP + 10_000)
    gateway = FakeGateway(chunks=[raw])
    kept = []

    async def retain(action, answer, partial, current):
        kept.append((answer, partial))
        return True

    modal = _modal(gateway, retain_answer=retain)

    app = _SideChatApp()
    async with app.run_test(size=(100, 40)) as pilot:
        await app.push_screen(modal, callback=app.results.append)
        await _await_status(modal, "Complete.")

        displayed = _text(modal, "#console-side-chat-reply")
        assert displayed.startswith("…\n")
        assert len(displayed) == SIDE_CHAT_BUFFER_CAP + 2
        assert displayed.endswith(raw[-SIDE_CHAT_BUFFER_CAP:])
        assert _text(modal, "#console-side-chat-answer-label") == "Partial answer"
        assert await pilot.click("#console-side-chat-add-to-draft")
        assert kept == [(displayed, True)]


# ---------------------------------------------------------------------------
# Quote + identity lines
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_quote_is_displayed_read_only():
    gateway = FakeGateway(chunks=["ok"])
    modal = _modal(gateway, auto=False, quote="a very specific quote")

    app = _SideChatApp()
    async with app.run_test(size=(100, 40)) as pilot:
        await app.push_screen(modal, callback=app.results.append)
        await pilot.pause()
        assert _text(modal, "#console-side-chat-quote") == "a very specific quote"
        assert gateway.stream_calls == 0


@pytest.mark.asyncio
async def test_summary_line_shows_requested_then_resolved_identity():
    gateway = FakeGateway(
        chunks=["ok"],
        resolution=FakeResolution(provider="zai", model="glm-test"),
        block_after_first_chunk=True,
    )
    modal = _modal(
        gateway,
        provider_selection=ConsoleProviderSelection(
            provider="openai", explicit_model="gpt-4o"
        ),
        sidechat_model="",
    )

    app = _SideChatApp()
    async with app.run_test(size=(100, 40)) as _pilot:
        await app.push_screen(modal, callback=app.results.append)
        await asyncio.wait_for(gateway.first_chunk_sent.wait(), timeout=5)

        # Mid-stream the header still shows the REQUESTED identity.
        identity = _text(modal, "#console-side-chat-identity")
        assert "openai" in identity and "gpt-4o" in identity

        # The resolution arrives with the outcome and replaces it.
        modal._sidechat_worker.cancel()
        await _await_status(modal, "Cancelled.")
        resolved = _text(modal, "#console-side-chat-identity")
        assert "zai" in resolved and "glm-test" in resolved


@pytest.mark.asyncio
async def test_summary_line_prefers_configured_sidechat_model():
    gateway = FakeGateway(chunks=["ok"], block_after_first_chunk=True)
    modal = _modal(
        gateway,
        provider_selection=ConsoleProviderSelection(
            provider="openai", explicit_model="gpt-4o"
        ),
        sidechat_model="mistral/mistral-large-latest",
    )

    app = _SideChatApp()
    async with app.run_test(size=(100, 40)) as pilot:
        await app.push_screen(modal, callback=app.results.append)
        await asyncio.wait_for(gateway.first_chunk_sent.wait(), timeout=5)
        identity = _text(modal, "#console-side-chat-identity")
        assert "mistral/mistral-large-latest" in identity

        await pilot.press("escape")
        await pilot.pause()


@pytest.mark.asyncio
async def test_close_button_dismisses_without_result():
    gateway = FakeGateway(chunks=["ok"])
    modal = _modal(gateway)

    app = _SideChatApp()
    async with app.run_test(size=(100, 40)) as pilot:
        host = app.screen
        await app.push_screen(modal, callback=app.results.append)
        await _await_status(modal, "Complete.")

        await pilot.click("#console-side-chat-close")
        await pilot.pause()
        assert app.screen is host
        assert app.results == [None]


@pytest.mark.asyncio
async def test_composer_entry_discloses_omissions_and_uses_no_empty_quote():
    gateway = FakeGateway(chunks=["ok"])
    snapshot = SideChatSnapshot(
        _SESSION_SELECTION.workspace_context.active_workspace_id,
        (("user", "undisclosed history"),),
        True,
    )
    modal = _modal(gateway, auto=False, quote="", snapshot=snapshot)
    app = _SideChatApp()
    async with app.run_test(size=(80, 24)) as pilot:
        await app.push_screen(modal)
        await pilot.pause()
        assert not _displayed(modal, "#console-side-chat-quote")
        assert "omitted" in _text(modal, "#console-side-chat-context").lower()
        modal.query_one(TextArea).text = "Which file?"
        await pilot.click("#console-side-chat-send")
        await _await_status(modal, "Complete.")
        sent = str(gateway.messages[0])
        assert "Which file?" in sent
        assert "undisclosed history" not in sent
        assert "Selected text:" not in sent
        disclosure = _text(modal, "#console-side-chat-context")
        assert "gpt-test" in disclosure
        assert "73 of 1,000 tokens" in disclosure


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("button_id", "action"),
    [
        ("create-note", "create-note"),
        ("create-note-go", "create-and-go"),
        ("add-to-draft", "add-to-draft"),
    ],
)
async def test_retain_the_displayed_answer_once_after_explicit_activation(
    button_id, action
):
    shown = "Exact [bold]answer[/bold]\n  including spaces.  "
    calls = []
    started, finish = asyncio.Event(), asyncio.Event()

    async def retain(chosen, answer, partial, current):
        assert current()
        calls.append((chosen, answer, partial))
        started.set()
        await finish.wait()
        return True

    modal = _modal(FakeGateway(chunks=[shown]), retain_answer=retain)
    app = _SideChatApp()
    async with app.run_test(size=(80, 24)) as pilot:
        await app.push_screen(modal, callback=app.results.append)
        await _await_status(modal, "Complete.")
        assert not calls
        assert _text(modal, "#console-side-chat-answer-label") == "Answer"
        button = modal.query_one(f"#console-side-chat-{button_id}", Button)
        assert await pilot.click(button)
        await asyncio.wait_for(started.wait(), timeout=2)
        assert calls == [(action, shown, False)]
        assert app.screen is modal
        assert "Keeping" in _text(modal, "#console-side-chat-retention-status")
        # Simulate an already queued second activation, even though the
        # real button is now disabled.
        modal.post_message(Button.Pressed(button))
        await pilot.pause()
        assert calls == [(action, shown, False)]
        finish.set()
        await pilot.pause()
        if action == "create-and-go":
            assert app.screen is not modal
            assert app.results == [True]
        else:
            assert app.screen is modal
            assert button.disabled
            expected = (
                "Added to parent draft."
                if action == "add-to-draft"
                else "Note created."
            )
            assert _text(modal, "#console-side-chat-retention-status") == expected
            if action == "create-note":
                assert modal.query_one(
                    "#console-side-chat-create-note-go", Button
                ).disabled


@pytest.mark.asyncio
async def test_visible_partial_retained_exactly_and_retry_can_keep_new_answer():
    gateway = FakeGateway(chunks=["  first part"], block_after_first_chunk=True)
    kept = []

    async def retain(action, answer, partial, current):
        kept.append((action, answer, partial))
        return True

    modal = _modal(gateway, retain_answer=retain)
    app = _SideChatApp()
    async with app.run_test(size=(80, 24)) as pilot:
        await app.push_screen(modal)
        await asyncio.wait_for(gateway.first_chunk_sent.wait(), timeout=2)
        assert _text(modal, "#console-side-chat-answer-label") == "Partial answer"
        assert await pilot.click("#console-side-chat-create-note")
        assert kept == [("create-note", "  first part", True)]
        assert "when streaming ends" in _text(
            modal, "#console-side-chat-retention-status"
        )
        assert await pilot.click("#console-side-chat-stop")
        await _await_status(modal, "Cancelled.")
        assert modal.query_one("#console-side-chat-create-note", Button).disabled
        gateway.block_after_first_chunk = False
        gateway.chunks = ["second reply"]
        assert await pilot.click("#console-side-chat-retry")
        await _await_status(modal, "Complete.")
        await _await_button_settled(modal, "#console-side-chat-create-note")
        assert await pilot.click("#console-side-chat-create-note")
        assert kept[-1] == ("create-note", "second reply", False)


@pytest.mark.asyncio
async def test_failed_note_can_be_retried_with_the_same_partial_answer():
    gateway = FakeGateway(
        chunks=["part"], error=ChatProviderError("dropped"), error_after_chunks=True
    )
    kept = []

    async def retain(action, answer, partial, current):
        kept.append((answer, partial))
        if len(kept) == 1:
            raise ValueError("Notes are unavailable.")
        return True

    modal = _modal(gateway, retain_answer=retain)
    app = _SideChatApp()
    async with app.run_test(size=(80, 24)) as pilot:
        await app.push_screen(modal)
        await _await_status(modal, "Provider error: dropped")
        assert _text(modal, "#console-side-chat-answer-label") == "Partial answer"
        assert await pilot.click("#console-side-chat-create-note")
        assert (
            _text(modal, "#console-side-chat-retention-status")
            == "Notes are unavailable."
        )
        await _await_button_settled(modal, "#console-side-chat-create-note")
        assert await pilot.click("#console-side-chat-create-note")
        assert kept == [("part", True), ("part", True)]
        assert _text(modal, "#console-side-chat-retention-status") == "Note created."


@pytest.mark.asyncio
async def test_dismissal_revokes_pending_keep_and_go_navigation():
    started = asyncio.Event()
    predicates = []

    async def retain(action, answer, partial, current):
        predicates.append(current)
        started.set()
        await asyncio.Event().wait()

    modal = _modal(FakeGateway(), retain_answer=retain)
    app = _SideChatApp()
    async with app.run_test(size=(80, 24)) as pilot:
        host = app.screen
        await app.push_screen(modal, callback=app.results.append)
        await _await_status(modal, "Complete.")
        assert await pilot.click("#console-side-chat-create-note-go")
        await asyncio.wait_for(started.wait(), timeout=2)
        await pilot.press("escape")
        await pilot.pause()
        assert not predicates[0]()
        assert app.screen is host
        assert app.results == [None]


@pytest.mark.asyncio
async def test_changed_parent_refuses_late_answer_and_retention():
    started, finish = asyncio.Event(), asyncio.Event()
    current = True

    class DelayedGateway(FakeGateway):
        async def stream_chat(self, *args, **kwargs):
            self.stream_calls += 1
            yield "visible partial"
            started.set()
            await finish.wait()
            yield "late continuation"

    gateway = DelayedGateway()

    async def retain(*args):
        pytest.fail("a changed parent must never receive a retention action")

    modal = _modal(gateway, origin_is_current=lambda: current, retain_answer=retain)
    app = _SideChatApp()
    async with app.run_test(size=(80, 24)) as pilot:
        await app.push_screen(modal)
        await asyncio.wait_for(started.wait(), timeout=2)
        current = False
        finish.set()
        await pilot.pause()
        assert _text(modal, "#console-side-chat-reply") == "visible partial"
        assert "changed or closed" in _text(modal, "#console-side-chat-status")
        assert await pilot.click("#console-side-chat-add-to-draft")
        assert "changed or closed" in _text(
            modal, "#console-side-chat-retention-status"
        )
        assert gateway.stream_calls == 1


@pytest.mark.asyncio
async def test_stop_refuses_late_chunks_from_uncancellable_gateway():
    class LateGateway(FakeGateway):
        async def stream_chat(self, *args, **kwargs):
            yield "visible"
            self.first_chunk_sent.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                yield "stale"

    gateway = LateGateway()
    modal = _modal(gateway)
    app = _SideChatApp()
    async with app.run_test(size=(80, 24)) as pilot:
        await app.push_screen(modal)
        await asyncio.wait_for(gateway.first_chunk_sent.wait(), timeout=2)
        assert await pilot.click("#console-side-chat-stop")
        await _await_status(modal, "Cancelled.")
        assert _text(modal, "#console-side-chat-reply") == "visible"
        assert _displayed(modal, "#console-side-chat-retry")


@pytest.mark.asyncio
async def test_saved_note_finishing_under_another_screen_offers_recovery():
    started, saved = asyncio.Event(), asyncio.Event()

    async def retain(action, answer, partial, current):
        started.set()
        await saved.wait()
        return True

    modal = _modal(FakeGateway(), retain_answer=retain)
    app = _SideChatApp()
    async with app.run_test(size=(80, 24)) as pilot:
        await app.push_screen(modal, callback=app.results.append)
        await _await_status(modal, "Complete.")
        assert await pilot.click("#console-side-chat-create-note-go")
        await asyncio.wait_for(started.wait(), timeout=2)
        covering = Screen()
        await app.push_screen(covering)
        saved.set()
        await pilot.pause()
        assert app.screen is covering
        await app.pop_screen()
        assert app.screen is modal
        assert not app.results
        assert "Open the saved note" in _text(
            modal, "#console-side-chat-retention-status"
        )
        assert modal.query_one("#console-side-chat-create-note-go", Button).disabled


@pytest.mark.asyncio
async def test_side_chat_copy_reply_ctrl_enter_and_scrollable_quote():
    """TASK-45500.5 (F-07 + F-29): scrollable quote, Copy reply enabled once
    reply arrives, and Ctrl+Enter submits in Ask mode."""
    from textual.containers import VerticalScroll

    gateway = FakeGateway(chunks=["Detailed ", "answer"])
    modal = _modal(gateway, auto=False, quote="line1\nline2\nline3\nline4\nline5\nline6")

    copied: list[str] = []
    app = _SideChatApp()
    app.copy_to_clipboard = copied.append  # type: ignore[method-assign]
    async with app.run_test(size=(80, 24)) as pilot:
        await app.push_screen(modal, callback=app.results.append)
        await pilot.pause()

        assert isinstance(
            modal.query_one("#console-side-chat-reply-scroll"), VerticalScroll
        )
        copy_btn = modal.query_one("#console-side-chat-copy", Button)
        assert copy_btn.disabled is True

        prompt_area = modal.query_one("#console-side-chat-prompt", TextArea)
        prompt_area.text = "Summarize this"
        await pilot.press("ctrl+enter")
        await _await_status(modal, "Complete.")

        assert gateway.stream_calls == 1
        assert copy_btn.disabled is False
        await pilot.click("#console-side-chat-copy")
        await pilot.pause()
        assert copied == ["Detailed answer"]
        assert _text(modal, "#console-side-chat-status") == "Copied reply to clipboard."
