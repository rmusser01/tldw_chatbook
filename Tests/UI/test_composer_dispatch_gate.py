"""Tests for single-source composer dispatch gating (`derive_composer_dispatch_gate`) and F-01/F-08/F-19 fixes."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from textual.widgets import Button, Static

from Tests.UI.test_console_send_acknowledgement import (
    HeldGateway,
    Timeline,
    build,
    eager_tasks,
    press,
    ready_console,
    until,
)
from tldw_chatbook.Chat.attachment_core import PendingAttachment
from tldw_chatbook.Chat.citation_evidence_models import EvidenceBundle, EvidenceReference
from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
from tldw_chatbook.Chat.console_display_state import (
    CONSOLE_EMERGENCY_STOP_SEND_REASON,
    ConsoleAttachmentBlock,
    ConsoleBlockedReason,
)
from tldw_chatbook.Chat.console_live_work import ConsoleLiveWorkLaunch
from tldw_chatbook.Chat.console_raw_cli import RawCliRuntime
from tldw_chatbook.Chat.console_session_settings import ConsoleSessionSettings
from tldw_chatbook.UI.Console_Modules.composer_dispatch_gate import (
    ComposerDispatchGate,
    derive_composer_dispatch_gate,
)
from tldw_chatbook.UI.Console_Modules.send_acknowledgement import acknowledgement_for
from tldw_chatbook.emergency_stop import default_emergency_stop_path, set_emergency_stop

pytestmark = pytest.mark.bootstrap_profile


# ---------------------------------------------------------------------------
# Pure unit tests: ADR-375 Spec §5.1 truth table
# ---------------------------------------------------------------------------


def test_idle_empty_draft_returns_disabled_send_gate() -> None:
    gate = derive_composer_dispatch_gate(
        draft_text="",
        raw_cli_kind="chat",
        raw_cli_authority="locked",
        run_active=False,
        preparing=False,
        queue_count=0,
        queue_cap=10,
        has_pending_attachments=False,
        has_staged_evidence=False,
    )
    assert isinstance(gate, ComposerDispatchGate)
    assert gate.mode == "send"
    assert gate.can_submit is False
    assert gate.can_acknowledge_optimistic is False
    assert gate.primary_label == "Send"
    assert gate.primary_disabled is True
    assert gate.primary_variant == "default"
    assert gate.primary_tooltip == "Type a message to send."
    assert gate.refusal_code == "empty_draft"


def test_idle_ready_chat_slash_and_image_only_acknowledgement_split() -> None:
    chat_gate = derive_composer_dispatch_gate(
        draft_text="hello world",
        raw_cli_kind="chat",
        raw_cli_authority="locked",
        run_active=False,
        preparing=False,
        queue_count=0,
        queue_cap=10,
        has_pending_attachments=False,
        has_staged_evidence=False,
    )
    assert chat_gate.mode == "send"
    assert chat_gate.can_submit is True
    assert chat_gate.can_acknowledge_optimistic is True
    assert chat_gate.primary_label == "Send"
    assert chat_gate.primary_disabled is False
    assert chat_gate.primary_variant == "primary"
    assert chat_gate.refusal_code is None

    escaped_gate = derive_composer_dispatch_gate(
        draft_text="! ls",
        raw_cli_kind="escaped_chat",
        raw_cli_authority="locked",
    )
    assert escaped_gate.mode == "send"
    assert escaped_gate.can_submit is True
    assert escaped_gate.can_acknowledge_optimistic is True

    slash_gate = derive_composer_dispatch_gate(
        draft_text="/help",
        raw_cli_kind="chat",
        raw_cli_authority="locked",
    )
    assert slash_gate.mode == "send"
    assert slash_gate.can_submit is True
    assert slash_gate.can_acknowledge_optimistic is False

    image_only_gate = derive_composer_dispatch_gate(
        draft_text="",
        raw_cli_kind="chat",
        raw_cli_authority="locked",
        has_sendable_payload=True,
        has_pending_attachments=True,
    )
    assert image_only_gate.mode == "send"
    assert image_only_gate.can_submit is True
    assert image_only_gate.can_acknowledge_optimistic is False


@pytest.mark.parametrize(
    "blocker",
    ["setup", "vision_attachment", "emergency_stop", "dispatch_recovery", "wake_turn"],
)
def test_blocked_send_never_allows_optimistic_acknowledgement(blocker: str) -> None:
    gate = derive_composer_dispatch_gate(
        draft_text="hello",
        raw_cli_kind="chat",
        raw_cli_authority="locked",
        run_active=False,
        preparing=False,
        queue_count=0,
        queue_cap=10,
        has_pending_attachments=(blocker == "vision_attachment"),
        has_staged_evidence=False,
        setup_blocked_reason=(
            ConsoleBlockedReason("No provider configured", code="provider_missing")
            if blocker == "setup"
            else ""
        ),
        attachment_block=(
            ConsoleAttachmentBlock(
                notice="claude-2.1 can't accept images",
                reason="claude-2.1 can't accept images",
            )
            if blocker == "vision_attachment"
            else None
        ),
        dispatch_recovery_blocked=(blocker == "dispatch_recovery"),
        emergency_stop_held=(blocker == "emergency_stop"),
        wake_turn_active=(blocker == "wake_turn"),
    )
    assert gate.mode == "blocked"
    assert gate.can_submit is False
    assert gate.can_acknowledge_optimistic is False
    assert gate.primary_disabled is True
    assert gate.primary_variant == "default"
    assert gate.refusal_code == blocker


def test_preparing_and_sending_disable_send_without_acknowledgement() -> None:
    preparing = derive_composer_dispatch_gate(
        draft_text="hello",
        raw_cli_kind="chat",
        run_active=True,
        preparing=True,
        queue_count=0,
        queue_cap=10,
    )
    assert preparing.mode == "preparing"
    assert preparing.can_submit is False
    assert preparing.can_acknowledge_optimistic is False
    assert preparing.primary_label == "Preparing..."
    assert preparing.primary_disabled is True
    assert preparing.primary_variant == "default"

    sending = derive_composer_dispatch_gate(
        draft_text="hello",
        raw_cli_kind="chat",
        run_active=False,
        preparing=False,
        sending=True,
    )
    assert sending.mode == "preparing"
    assert sending.can_submit is False
    assert sending.can_acknowledge_optimistic is False
    assert sending.primary_label == "Sending..."
    assert sending.primary_disabled is True


def test_active_run_empty_draft_tooltip_says_queue_not_send() -> None:
    gate = derive_composer_dispatch_gate(
        draft_text="",
        raw_cli_kind="chat",
        raw_cli_authority="locked",
        run_active=True,
        preparing=False,
        queue_count=0,
        queue_cap=10,
        has_pending_attachments=False,
        has_staged_evidence=False,
    )
    assert gate.mode == "queue"
    assert gate.can_submit is False
    assert gate.can_acknowledge_optimistic is False
    assert gate.primary_label == "Queue"
    assert gate.primary_disabled is True
    assert gate.primary_variant == "default"
    assert gate.primary_tooltip == "Type a message to queue."
    assert gate.refusal_code == "empty_draft"


def test_active_run_text_only_ready_to_queue_and_queue_full() -> None:
    ready = derive_composer_dispatch_gate(
        draft_text="follow up",
        raw_cli_kind="chat",
        run_active=True,
        preparing=False,
        queue_count=2,
        queue_cap=10,
        has_pending_attachments=False,
        has_staged_evidence=False,
    )
    assert ready.mode == "queue"
    assert ready.can_submit is True
    assert ready.can_acknowledge_optimistic is False
    assert ready.primary_label == "Queue"
    assert ready.primary_disabled is False
    assert ready.primary_variant == "primary"
    assert ready.refusal_code is None

    full = derive_composer_dispatch_gate(
        draft_text="follow up",
        raw_cli_kind="chat",
        run_active=True,
        preparing=False,
        queue_count=10,
        queue_cap=10,
    )
    assert full.mode == "blocked"
    assert full.can_submit is False
    assert full.can_acknowledge_optimistic is False
    assert full.primary_label == "Queue full"
    assert full.primary_disabled is True
    assert full.primary_variant == "default"
    assert full.refusal_code == "queue_full"


@pytest.mark.parametrize(
    ("has_pending_attachments", "has_staged_evidence"),
    [(True, False), (False, True)],
    ids=["pending-attachment", "staged-evidence"],
)
def test_active_run_with_attachment_or_staged_evidence_disables_queue_cta(
    has_pending_attachments: bool,
    has_staged_evidence: bool,
) -> None:
    gate = derive_composer_dispatch_gate(
        draft_text="follow up",
        raw_cli_kind="chat",
        raw_cli_authority="locked",
        run_active=True,
        preparing=False,
        queue_count=0,
        queue_cap=10,
        has_pending_attachments=has_pending_attachments,
        has_staged_evidence=has_staged_evidence,
    )
    assert gate.mode == "blocked"
    assert gate.can_submit is False
    assert gate.can_acknowledge_optimistic is False
    assert gate.primary_label == "Queue"
    assert gate.primary_disabled is True
    assert gate.primary_variant == "default"
    assert gate.primary_tooltip == "Remove attachments or staged evidence before queueing."
    assert gate.refusal_code == "queue_riders_blocked"


def test_raw_cli_gate_variants() -> None:
    empty_raw = derive_composer_dispatch_gate(
        draft_text="!   ",
        raw_cli_kind="raw",
        raw_cli_authority="armed",
        run_active=False,
        preparing=False,
        queue_count=0,
        queue_cap=10,
    )
    assert empty_raw.mode == "raw_cli"
    assert empty_raw.can_submit is False
    assert empty_raw.can_acknowledge_optimistic is False
    assert empty_raw.primary_disabled is True
    assert empty_raw.primary_variant == "default"
    assert empty_raw.primary_tooltip == "Type a command after ! to run."
    assert empty_raw.refusal_code == "raw_cli_empty"

    locked = derive_composer_dispatch_gate(
        draft_text="! ls",
        raw_cli_kind="raw",
        raw_cli_authority="locked",
    )
    assert locked.mode == "raw_cli"
    assert locked.can_submit is False
    assert locked.can_acknowledge_optimistic is False
    assert locked.primary_label == "Locked"
    assert locked.primary_disabled is True
    assert locked.primary_variant == "default"
    assert "Unlock it in Settings > Privacy & Security" in locked.primary_tooltip
    assert locked.refusal_code == "raw_cli_locked"

    for alias in ("unlocked", "unarmed"):
        unarmed = derive_composer_dispatch_gate(
            draft_text="! ls",
            raw_cli_kind="raw",
            raw_cli_authority=alias,
        )
        assert unarmed.mode == "raw_cli"
        assert unarmed.can_submit is False
        assert unarmed.can_acknowledge_optimistic is False
        assert unarmed.primary_label == "Arm…"
        assert unarmed.primary_disabled is False
        assert unarmed.primary_variant == "warning"
        assert unarmed.refusal_code == "raw_cli_unarmed"

    armed = derive_composer_dispatch_gate(
        draft_text="! ls",
        raw_cli_kind="raw",
        raw_cli_authority="armed",
    )
    assert armed.mode == "raw_cli"
    assert armed.can_submit is True
    assert armed.can_acknowledge_optimistic is False
    assert armed.primary_label == "Run (Host)"
    assert armed.primary_disabled is False
    assert armed.primary_variant == "error"
    assert armed.refusal_code is None


# ---------------------------------------------------------------------------
# Mounted UI integration tests
# ---------------------------------------------------------------------------


def _sample_image() -> PendingAttachment:
    return PendingAttachment(
        file_path="/tmp/blocked.png",
        display_name="blocked.png",
        file_type="image",
        insert_mode="attachment",
        data=b"\x89PNG-bytes",
        mime_type="image/png",
        original_size=128,
        processed_size=128,
    )


def _sample_evidence_launch() -> ConsoleLiveWorkLaunch:
    ref = EvidenceReference(
        evidence_id="S1",
        source_id="media-1",
        source_type="media",
        title="Ready Source",
        snippet="Available evidence snippet",
        authority_label="local",
        status="available",
        source_owner="local",
        score=0.9,
        metadata={},
    )
    bundle = EvidenceBundle(
        bundle_id="bundle-1",
        query="follow up",
        source="Library Search/RAG",
        references=(ref,),
    )
    return ConsoleLiveWorkLaunch.from_values(
        source="Library Search/RAG",
        title="Library Search/RAG retrieval",
        payload={"query": "follow up", "evidence_bundle": bundle.to_payload()},
        status="staged",
    )


def _spy_ack_begin(console: Any) -> list[tuple[str, str]]:
    ack = acknowledgement_for(console)
    calls: list[tuple[str, str]] = []
    original = ack.begin

    def wrapped(session_id: str, text: str) -> object | None:
        calls.append((session_id, text))
        return original(session_id, text)

    ack.begin = wrapped  # type: ignore[method-assign]
    return calls


@pytest.mark.asyncio
@pytest.mark.parametrize("blocker", ["setup", "vision_attachment", "emergency_stop"])
async def test_blocked_enter_never_flashes_sending_while_preserving_refusal_feedback(
    monkeypatch: pytest.MonkeyPatch, blocker: str
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    host, gateway, _timeline = build()
    notices: list[str] = []
    stop_path: Path | None = None
    try:
        async with host.run_test(size=(160, 45), notifications=True) as pilot:
            with eager_tasks():
                console, composer = await ready_console(host, pilot, gateway)
                original_notify = console.app_instance.notify

                def capture_notify(message: Any, *args: Any, **kwargs: Any) -> Any:
                    notices.append(str(message))
                    return original_notify(message, *args, **kwargs)

                monkeypatch.setattr(console.app_instance, "notify", capture_notify)
                store = console._ensure_console_chat_store()
                session_id = store.ensure_session().id

                if blocker == "setup":
                    # Non-empty transcript keeps the blocking first-run setup modal
                    # closed so Enter routes through the composer dispatch gate.
                    store.append_message(
                        session_id,
                        role=ConsoleMessageRole.ASSISTANT,
                        content="prior turn",
                    )
                    store.replace_session_settings(
                        session_id,
                        ConsoleSessionSettings(
                            provider="openai", model="gpt-4.1-2025-04-14"
                        ),
                    )
                elif blocker == "vision_attachment":
                    assert store.add_pending_attachment(session_id, _sample_image())
                else:
                    stop_path = default_emergency_stop_path()
                    set_emergency_stop(stop_path, reason="gate check")
                    console._console_emergency_stop_path = stop_path
                    console._console_emergency_stop_copy = CONSOLE_EMERGENCY_STOP_SEND_REASON

                await console._sync_native_console_chat_ui()
                composer.focus()
                draft = "should not flash sending"
                composer.load_draft(draft)
                await pilot.pause(0.1)

                send = composer.query_one("#console-send-message", Button)
                assert send.disabled is True

                ack_calls = _spy_ack_begin(console)
                transcript = console.query_one("#console-native-transcript")
                status_text = console.query_one("#console-status-text", Static)
                gateway.validation_release.set()

                press(host, "enter", "\r")

                def refusal_visible() -> bool:
                    rows = [m.content for m in store.messages_for_session(session_id)]
                    joined = [*notices, *rows]
                    return any(
                        word in text.lower()
                        for text in joined
                        for word in ("api key", "can't accept images", "emergency stop")
                    )

                await until(refusal_visible)
                await pilot.pause(0.1)

                assert ack_calls == [], (
                    f"blocked Enter flashed Sending… via ack.begin: {ack_calls}"
                )
                assert "Sending…" not in str(status_text.renderable)
                assert not any(
                    "Sending…" in str(w.content) for w in transcript.query(Static)
                )
                assert composer.draft_text() == draft
                assert gateway.stream_calls == 0
    finally:
        if stop_path is not None:
            stop_path.unlink(missing_ok=True)


class _StreamHeldGateway(HeldGateway):
    """HeldGateway whose stream_chat remains active until ``stream_release``."""

    def __init__(self, timeline: Timeline) -> None:
        super().__init__(timeline)
        self.stream_started = asyncio.Event()
        self.stream_release = asyncio.Event()

    async def stream_chat(self, resolution: Any, messages: Any, **kwargs: Any):
        self.stream_calls += 1
        self.timeline.mark("provider")
        self.stream_started.set()
        await self.stream_release.wait()
        yield "held reply"


@pytest.mark.asyncio
@pytest.mark.parametrize("rider", ["image", "evidence"])
async def test_active_run_with_staged_image_or_evidence_disables_queue_button(
    monkeypatch: pytest.MonkeyPatch, rider: str
) -> None:
    host, _unused_gateway, timeline = build()
    gateway = _StreamHeldGateway(timeline)
    host.app_instance.console_provider_gateway_factory = lambda: gateway
    notices: list[str] = []

    async with host.run_test(size=(160, 45), notifications=True) as pilot:
        with eager_tasks():
            console, composer = await ready_console(host, pilot, gateway)
            original_notify = console.app_instance.notify

            def capture_notify(message: Any, *args: Any, **kwargs: Any) -> Any:
                notices.append(str(message))
                return original_notify(message, *args, **kwargs)

            monkeypatch.setattr(console.app_instance, "notify", capture_notify)
            store = console._ensure_console_chat_store()
            controller = console._ensure_console_chat_controller()
            session_id = store.ensure_session().id

            try:
                composer.focus()
                composer.load_draft("first live turn")
                await pilot.pause(0.05)
                gateway.validation_release.set()
                press(host, "enter", "\r")
                await until(gateway.stream_started.is_set)
                await until(
                    lambda: (
                        controller.activity_for(session_id).accepted_live_turn
                        and not console._console_runtime().has_received_intents(
                            session_id, unpromoted_only=True
                        )
                    )
                )

                if rider == "image":
                    monkeypatch.setattr(
                        "tldw_chatbook.Chat.attachment_core.is_vision_capable",
                        lambda _provider, _model: True,
                    )
                    assert store.add_pending_attachment(session_id, _sample_image())
                else:
                    console._retrieval._stage_console_library_rag_launch(
                        _sample_evidence_launch()
                    )

                composer.load_draft("follow up with rider")
                for _ in range(40):
                    if await console._sync_native_console_chat_ui():
                        break
                    await pilot.pause(0.02)

                send = composer.query_one("#console-send-message", Button)
                await until(lambda: str(send.label) == "Queue" and send.disabled is True)
                assert str(send.label) == "Queue"
                assert send.disabled is True
                assert (
                    send.tooltip
                    == "Remove attachments or staged evidence before queueing."
                )

                ack_calls = _spy_ack_begin(console)
                press(host, "enter", "\r")
                await until(
                    lambda: any(
                        "Remove attachments or staged evidence" in note
                        for note in notices
                    )
                )
                assert ack_calls == []
                assert controller.prompt_queue_registry.snapshot(session_id).total_count == 0
                assert composer.draft_text() == "follow up with rider"
            finally:
                gateway.stream_release.set()
                await pilot.pause(0.1)


@pytest.mark.asyncio
async def test_narrow_80x24_raw_cli_and_long_attachment_protect_draft_floor_and_restore_on_widen() -> None:
    host, gateway, _timeline = build()
    runtime = RawCliRuntime(lambda: True)
    assert runtime.arm().armed is True
    host.app_instance.raw_cli_runtime = runtime

    async with host.run_test(size=(80, 24)) as pilot:
        console, composer = await ready_console(host, pilot, gateway)
        store = console._ensure_console_chat_store()
        session_id = store.ensure_session().id
        composer.focus()
        composer.load_draft("")
        await pilot.pause()

        attachment = PendingAttachment(
            file_path="/tmp/very_long_28_char_filename.txt",
            display_name="very_long_28_char_filename.txt",
            file_type="text",
            insert_mode="prompt",
            data="hello",
            mime_type="text/plain",
            original_size=5,
            processed_size=5,
        )
        assert store.add_pending_attachment(session_id, attachment)

        for key, char in (
            ("exclamation_mark", "!"),
            ("space", " "),
            *[(ch, ch) for ch in "git status --short"],
        ):
            press(host, key, char)

        await until(lambda: composer.draft_text() == "! git status --short")
        await console._sync_native_console_chat_ui()
        await pilot.pause(0.1)

        draft = composer.query_one("#console-command-visible-text", Static)
        raw_status = composer.query_one("#console-raw-cli-status", Static)
        att_indicator = composer.query_one("#console-attachment-indicator", Static)
        send = composer.query_one("#console-send-message", Button)

        assert composer.has_class("console-raw-cli-danger")
        assert not raw_status.display
        assert not att_indicator.display
        assert draft.region.width >= 20
        assert draft.content_region.width >= 19
        assert "RAW CLI · HOST ACCESS" in str(send.tooltip)

        # Without the 4-col attachment clear button, draft recovers the full ~23 inner cols.
        store.clear_pending_attachments(session_id)
        await console._sync_native_console_chat_ui()
        await pilot.pause(0.1)
        assert draft.content_region.width >= 20

        # Widening to 120 restores the inline Raw CLI status badge automatically.
        await pilot.resize_terminal(120, 40)
        await pilot.pause(0.1)
        assert raw_status.display is True
        assert "RAW CLI · HOST ACCESS" in str(raw_status.renderable)

        # Clearing raw draft with attachment staged at 120x40 leaves attachment owned by ConsoleDeckTray.
        from tldw_chatbook.Widgets.Console.console_deck_tray import ConsoleDeckTray

        composer.load_draft("ordinary draft")
        assert store.add_pending_attachment(session_id, attachment)
        await console._sync_native_console_chat_ui()
        await pilot.pause(0.1)
        tray = console.query_one("#console-deck-tray", ConsoleDeckTray)
        assert tray.display is True
        assert not att_indicator.display


def test_resolve_placeholder_color_guards_malformed_auto_tokens() -> None:
    from tldw_chatbook.UI.Console_Modules.composer_dispatch_gate import (
        resolve_placeholder_color,
    )

    assert resolve_placeholder_color({"surface": "#1E1E1E", "text-muted": "auto bad%"}) == "dim"
    assert resolve_placeholder_color({"surface": "#1E1E1E", "text-muted": "auto %"}) == "dim"
    assert resolve_placeholder_color({"surface": "#1E1E1E", "text-muted": "auto 60"}) == "dim"
    assert resolve_placeholder_color({"surface": "#1E1E1E", "text-muted": "auto nan%"}) == "dim"
    assert resolve_placeholder_color({"surface": "#1E1E1E", "text-muted": "auto 120%"}) == "dim"
    resolved_valid = resolve_placeholder_color(
        {"surface": "#1E1E1E", "text-muted": "auto 60%"}
    )
    assert resolved_valid.startswith("#") and len(resolved_valid) == 7
    resolved_bare = resolve_placeholder_color(
        {"surface": "#1E1E1E", "text-muted": "auto"}
    )
    assert resolved_bare.startswith("#") and len(resolved_bare) == 7
