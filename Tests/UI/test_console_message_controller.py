"""Characterisation tests for the Console message cluster (wave-3 task 1).

Run GREEN against unmodified `ChatScreen` before `ConsoleMessageController`
exists (`tldw_chatbook/UI/Console_Modules/message.py`) -- see
`.superpowers/sdd/2026-08-06-console-decomposition-wave3/progress.md` for the
mandatory characterise-before-extract sequence this file satisfies. Every
assertion below reads the ACTUAL persisted result (`ConsoleChatStore` rows),
never widget/DOM state, and drives the real screen methods end-to-end --
nothing here is monkeypatched.

Covers, at minimum, the two surfaces the wave-3 brief calls out explicitly:
the send/receive path (`test_console_message_send_persists_user_and_
assistant_rows`) and at least one `handle_console_message_action` branch
(delete + feedback-up below). Also pins the pure serialize/restore round
trip and the sibling-variant navigation helper, since both move as part of
the same cluster and have no other direct coverage of their post-move
public surface (`ChatScreen._serialize_console_message` /
`ChatScreen._restore_console_message` / `ChatScreen._select_console_message_
variant`, all still reachable under their pre-move names after the move --
see the extraction report's delegation table).
"""

from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from loguru import logger
from textual.widgets import Button

from Tests.UI.test_console_native_chat_flow import (
    CapturingGateway,
    _build_console_send_test_app,
    _configure_native_ready_console,
    _select_llamacpp_console,
    _wait_for_selector,
    _wait_for_text,
)
from Tests.UI.app_factory import attach_chachanotes_db
from Tests.UI.test_destination_shells import _build_test_app
from Tests.UI.test_product_maturity_gate1_core_loop_screen_adaptation import (
    ConsoleHarness,
)
from tldw_chatbook.Canvas import service as canvas_service
from tldw_chatbook.Canvas.compiler import CanvasCompileError
from tldw_chatbook.Canvas.gateway import CanvasGatewayScope
from tldw_chatbook.Canvas.limits import CanvasLimitError
from tldw_chatbook.Canvas.models import CanvasCompatibilityIssue
from tldw_chatbook.Canvas.native_authority import CanvasBridgeTarget
from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
from tldw_chatbook.Chat.message_metadata import MessageMetadata
from tldw_chatbook.UI.Screens.chat_screen import ChatScreen
from tldw_chatbook.Widgets.Console import ConsoleComposerBar, ConsoleTranscript

# The ConsoleHarness tests build the full app, whose config participants refuse
# a per-test profile sandbox (raw_source_selection_changed), as in the native
# chat flow suite.
pytestmark = pytest.mark.bootstrap_profile


@pytest.mark.asyncio
async def test_console_message_send_persists_user_and_assistant_rows():
    """Send/receive path: a real send queues a user turn and persists the
    streamed assistant reply as store rows, not just visible text."""
    gateway = CapturingGateway(chunks=("hello ", "there"))
    app = _build_console_send_test_app()
    _configure_native_ready_console(app)
    app.console_provider_gateway_factory = lambda: gateway
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        await _select_llamacpp_console(console)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("characterisation probe")

        console.query_one("#console-send-message", Button).press()
        await _wait_for_text(console, pilot, "hello there")

        store = console._ensure_console_chat_store()
        session_id = store.active_session_id
        assert session_id is not None
        messages = store.messages_for_session(session_id)

    user_rows = [m for m in messages if m.role == ConsoleMessageRole.USER]
    assistant_rows = [m for m in messages if m.role == ConsoleMessageRole.ASSISTANT]
    assert any(row.content == "characterisation probe" for row in user_rows)
    assert any(
        row.content == "hello there" and row.status == "complete"
        for row in assistant_rows
    )


@pytest.mark.asyncio
async def test_console_message_action_delete_removes_persisted_row():
    """`handle_console_message_action`'s delete branch: Delete arms, then the
    row's Confirm removes the row from the store (persisted result), not just
    the widget. A second plain Delete only re-arms (TASK-47790)."""
    app = _build_test_app()
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        message = store.append_message(
            session.id, role=ConsoleMessageRole.ASSISTANT, content="answer"
        )
        child = store.append_message(
            session.id, role=ConsoleMessageRole.USER, content="follow-up"
        )
        invalidate_media = Mock(
            wraps=console._image.invalidate_console_fork_image_selections
        )
        console._image.invalidate_console_fork_image_selections = invalidate_media
        await console._sync_native_console_chat_ui()
        # `_sync_console_pending_delete_confirmation` resets the armed id the
        # moment it disagrees with the transcript's own selection -- an
        # unselected row would silently disarm between the two presses below.
        transcript = console.query_one("#console-native-transcript", ConsoleTranscript)
        transcript.select_message(message.id)
        await console._sync_native_console_chat_ui()

        event = SimpleNamespace(
            button=SimpleNamespace(id=f"console-message-action-delete-{message.id}"),
            stop=Mock(),
        )
        confirm = SimpleNamespace(
            button=SimpleNamespace(
                id=f"console-message-action-delete-confirm-{message.id}"
            ),
            stop=Mock(),
        )
        # First press only arms the confirmation -- nothing removed yet.
        handled = await console.handle_console_message_action(event)
        assert handled is True
        assert message in store.messages_for_session(session.id)

        # The armed row's Confirm on the same id actually deletes.
        handled_again = await console.handle_console_message_action(confirm)
        assert handled_again is True

    assert message not in store.messages_for_session(session.id)
    assert child not in store.messages_for_session(session.id)
    invalidate_media.assert_called_once_with((message.id, child.id))


@pytest.mark.asyncio
async def test_console_message_action_feedback_persists_to_store():
    """`handle_console_message_action`'s feedback branch writes through to
    the store's own `feedback` field, not just `_last_console_action`."""
    app = _build_test_app()
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        message = store.append_message(
            session.id, role=ConsoleMessageRole.ASSISTANT, content="answer"
        )
        await console._sync_native_console_chat_ui()

        event = SimpleNamespace(
            button=SimpleNamespace(
                id=f"console-message-action-feedback-up-{message.id}"
            ),
            stop=Mock(),
        )
        handled = await console.handle_console_message_action(event)
        assert handled is True

    assert store.get_message(message.id).feedback == "up"


def test_console_message_serialize_restore_round_trip():
    """Pure (de)serialization: a round trip through the screen-state payload
    shape preserves role/content/status/persisted id."""
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore

    store = ConsoleChatStore()
    session = store.ensure_session()
    message = store.append_message(
        session.id,
        role=ConsoleMessageRole.USER,
        content="round trip me",
    )

    payload = ChatScreen._serialize_console_message(message)
    assert payload["role"] == "user"
    assert payload["content"] == "round trip me"

    restored = ChatScreen._restore_console_message(payload)
    assert restored is not None
    assert restored.role is ConsoleMessageRole.USER
    assert restored.content == "round trip me"
    assert restored.status == "complete"


def test_console_message_select_variant_moves_active_leaf():
    """`_select_console_message_variant` moves the store's active leaf to
    the target sibling -- persisted store state, not a transcript selection.

    Mirrors `Tests/Chat/test_console_sibling_nav.py`'s established
    unmounted-`ChatScreen(app)` pattern: the method under test only touches
    `self._ensure_console_chat_store()`, so no Textual mount is required.
    """
    app = _build_test_app()
    screen = ChatScreen(app)
    store = screen._ensure_console_chat_store()
    session = store.ensure_session(title="t")
    store.append_message(session.id, role=ConsoleMessageRole.USER, content="hi")
    first = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content="first"
    )
    second = store.create_sibling(
        first.id, role=ConsoleMessageRole.ASSISTANT, content="second"
    )
    assert store.active_leaf(session.id) == second.id

    target = screen._select_console_message_variant(
        second.id, direction="variant-previous"
    )

    assert target == first.id
    assert store.active_leaf(session.id) == first.id


@pytest.mark.asyncio
async def test_roleplay_character_greeting_actions_use_live_presentation():
    app = _build_test_app()
    app.copy_to_clipboard = Mock()
    app.post_message = Mock()
    app.notes_scope_service = SimpleNamespace(
        save_note=AsyncMock(return_value={"id": "note-1"})
    )
    app.media_db = SimpleNamespace(
        add_media_with_keywords=Mock(return_value=(7, "media-7", "saved"))
    )
    app.prompts_db = SimpleNamespace(
        add_prompt=Mock(return_value=(8, "prompt-8", "saved"))
    )
    app.local_chatbook_service = SimpleNamespace(
        create_chatbook=AsyncMock(return_value={"id": "chatbook-9"})
    )
    screen = ChatScreen(app)
    store = screen._ensure_console_chat_store()
    session = store.create_session(
        title="Garden",
        assistant_kind="character",
        character_name="Alraune",
    )
    greeting = store.append_message(
        session.id,
        role=ConsoleMessageRole.ASSISTANT,
        content="Hello User.",
        metadata=MessageMetadata(
            template_kind="character_greeting",
            template_source="Hello {{user}}.",
        ),
    )
    session.user_display_name_override = "Captain Rowan"

    presentation = screen._console_message_presentation(greeting)
    assert presentation.content == "Hello Captain Rowan."
    assert presentation.speaker_label == "Alraune"

    copy_event = SimpleNamespace(
        button=SimpleNamespace(id=f"console-message-action-copy-{greeting.id}"),
        stop=Mock(),
    )
    assert await screen.handle_console_message_action(copy_event) is True
    app.copy_to_clipboard.assert_called_once_with("Hello Captain Rowan.")

    screen._message._open_console_message_edit_modal = AsyncMock()
    edit_event = SimpleNamespace(
        button=SimpleNamespace(id=f"console-message-action-edit-{greeting.id}"),
        stop=Mock(),
    )
    assert await screen.handle_console_message_action(edit_event) is True
    screen._message._open_console_message_edit_modal.assert_awaited_once_with(
        message_id=greeting.id,
        content="Hello Captain Rowan.",
    )

    screen._message._sync_native_console_chat_ui_fn = AsyncMock()
    speak_event = SimpleNamespace(
        button=SimpleNamespace(id=f"console-message-action-speak-{greeting.id}"),
        stop=Mock(),
    )
    assert await screen.handle_console_message_action(speak_event) is True
    speech_event = next(
        call.args[0]
        for call in app.post_message.call_args_list
        if call.args and hasattr(call.args[0], "snapshot")
    )
    assert speech_event.snapshot.raw_content == "Hello Captain Rowan."
    assert speech_event.validator(speech_event.snapshot) == "Hello Captain Rowan."

    await screen._message._save_console_message_as_note(greeting.id)
    await screen._message._save_console_message_as_media(greeting.id)
    await screen._message._save_console_message_as_prompt(greeting.id)
    await screen._message._save_console_message_as_chatbook(greeting.id)

    assert (
        app.notes_scope_service.save_note.await_args.kwargs["content"]
        == "Hello Captain Rowan."
    )
    assert (
        app.media_db.add_media_with_keywords.call_args.kwargs["content"]
        == "Hello Captain Rowan."
    )
    assert (
        app.prompts_db.add_prompt.call_args.kwargs["system_prompt"]
        == "Hello Captain Rowan."
    )
    chatbook_payload = app.local_chatbook_service.create_chatbook.await_args.kwargs
    assert chatbook_payload["metadata"]["content"] == "Hello Captain Rowan."
    assert chatbook_payload["metadata"]["message_role"] == "Alraune"


@pytest.mark.asyncio
async def test_production_message_controller_resolves_canvas_source_only_at_open_callback():
    app = _build_test_app()
    screen = ChatScreen(app)
    store = screen._ensure_console_chat_store()
    session = store.ensure_session(title="Canvas")
    message = store.append_message(
        session.id,
        role=ConsoleMessageRole.ASSISTANT,
        content="```html\n<!doctype html><title>Native</title><p>secret</p>\n```",
    )
    screen._message._open_canvas_block_fn = AsyncMock()
    event = SimpleNamespace(
        button=SimpleNamespace(
            id="canvas-open",
            console_action_id="canvas-open-0",
            console_message_id=message.id,
        ),
        stop=Mock(),
    )

    assert await screen.handle_console_message_action(event) is True

    reference, source = screen._message._open_canvas_block_fn.await_args.args
    assert reference.message_id == message.id
    assert reference.block_index == 0
    assert reference.create_new is False
    assert source == "<!doctype html><title>Native</title><p>secret</p>\n"
    result = screen._message._last_console_action
    assert result.target_content is None
    assert "secret" not in repr(result)


def test_canvas_auto_open_is_suppressed_only_by_same_session_browser(monkeypatch):
    app = _build_test_app()
    screen = ChatScreen(app)
    runtime = screen._console_runtime()
    runtime._canvas_gateway = SimpleNamespace(
        has_browser_session_for=lambda session_id: session_id == "session-a"
    )
    screen.app_instance = SimpleNamespace(call_from_thread=lambda callback: callback())
    screen._open_console_canvas_selection = Mock(
        side_effect=lambda **_kwargs: _closed_coroutine()
    )
    workers: list[object] = []
    # Since task-33081 the open runs in the worker, after an off-loop read of
    # the Canvas policy: run each worker with auto-open on instead of closing it.
    monkeypatch.setattr(
        "tldw_chatbook.Canvas.config_policy.get_canvas_config_policy",
        lambda: SimpleNamespace(auto_open_on_create=True),
    )

    def capture_worker(coroutine, **_kwargs):
        workers.append(coroutine)
        asyncio.run(coroutine)

    screen.run_worker = capture_worker
    info = SimpleNamespace(canvas_id="canvas-a", revision_id="revision-a")

    screen._schedule_console_canvas_tool_open("session-a", info)
    screen._schedule_console_canvas_tool_open("session-b", info)

    screen._open_console_canvas_selection.assert_called_once_with(
        session_id="session-b",
        canvas_id="canvas-a",
        revision_id="revision-a",
        follow_latest=True,
    )
    assert len(workers) == 1


@pytest.mark.bootstrap_profile
def test_canvas_publication_guard_rejects_stale_session_and_sibling_branch():
    from tldw_chatbook.config import get_canvas_execution_enabled

    assert get_canvas_execution_enabled() is True
    app = _build_test_app()
    screen = ChatScreen(app)
    store = screen._ensure_console_chat_store()
    first = store.create_session(ephemeral=True)
    store.append_message(
        first.id,
        role=ConsoleMessageRole.ASSISTANT,
        content="root",
    )
    left = store.append_message(
        first.id,
        role=ConsoleMessageRole.ASSISTANT,
        content="left",
    )
    publication = SimpleNamespace(
        scope=SimpleNamespace(
            session_id=first.id,
            conversation_id=first.id,
            ephemeral=first.ephemeral,
        ),
        revisions=(SimpleNamespace(origin=SimpleNamespace(message_id=left.id)),),
    )

    assert screen._console_canvas_publication_is_current(publication) is True

    store.create_sibling(
        left.id,
        role=ConsoleMessageRole.ASSISTANT,
        content="right",
    )
    assert screen._console_canvas_publication_is_current(publication) is False

    store.create_session(ephemeral=True)
    assert screen._console_canvas_publication_is_current(publication) is False


@pytest.mark.bootstrap_profile
def test_canvas_composer_sink_validates_exact_session_and_branch_target():
    from tldw_chatbook.config import get_canvas_execution_enabled

    assert get_canvas_execution_enabled() is True
    app = _build_test_app()
    screen = ChatScreen(app)
    store = screen._ensure_console_chat_store()
    session = store.create_session(ephemeral=True)
    root = store.append_message(
        session.id,
        role=ConsoleMessageRole.USER,
        content="root",
    )
    left = store.append_message(
        session.id,
        role=ConsoleMessageRole.ASSISTANT,
        content="left",
    )
    target = CanvasBridgeTarget(
        browser_session_id="browser-exact",
        session_id=session.id,
        conversation_id=session.id,
        ephemeral=session.ephemeral,
        active_message_ids=(root.id, left.id),
        canvas_id="canvas-exact",
        revision_id="revision-exact",
    )
    composer = Mock()
    screen._console_composer_or_none = Mock(return_value=composer)

    screen._prefill_console_canvas_repair(target, "exact draft")

    composer.load_draft.assert_called_once_with("exact draft")
    assert store.session_draft(session.id) == "exact draft"

    store.create_sibling(
        left.id,
        role=ConsoleMessageRole.ASSISTANT,
        content="right",
    )
    with pytest.raises(RuntimeError, match="unavailable"):
        screen._prefill_console_canvas_repair(target, "stale branch draft")
    assert store.session_draft(session.id) == "exact draft"

    store.create_session(ephemeral=True)
    with pytest.raises(RuntimeError, match="unavailable"):
        screen._prefill_console_canvas_repair(target, "stale session draft")
    assert store.session_draft(session.id) == "exact draft"


@pytest.mark.bootstrap_profile
def test_canvas_submit_preparation_only_replaces_the_unchanged_unsent_draft():
    from tldw_chatbook.config import get_canvas_execution_enabled

    assert get_canvas_execution_enabled() is True
    app = _build_test_app()
    screen = ChatScreen(app)
    store = screen._ensure_console_chat_store()
    session = store.create_session(ephemeral=True)
    root = store.append_message(
        session.id,
        role=ConsoleMessageRole.USER,
        content="root",
    )
    assistant = store.append_message(
        session.id,
        role=ConsoleMessageRole.ASSISTANT,
        content="answer",
    )
    target = CanvasBridgeTarget(
        browser_session_id="browser-confirm",
        session_id=session.id,
        conversation_id=session.id,
        ephemeral=session.ephemeral,
        active_message_ids=(root.id, assistant.id),
        canvas_id="canvas-confirm",
        revision_id="revision-confirm",
    )
    composer = Mock()
    unchanged = object()
    composer.capture_draft_snapshot.side_effect = [unchanged, unchanged]
    screen._console_composer_or_none = Mock(return_value=composer)

    apply = screen._prepare_console_canvas_submit(target)
    apply("exact unsent draft")

    composer.load_draft.assert_called_once_with("exact unsent draft")
    composer.focus.assert_called_once_with()
    assert store.session_draft(session.id) == "exact unsent draft"

    composer.load_draft.reset_mock()
    composer.capture_draft_snapshot.side_effect = [unchanged, object()]
    stale_apply = screen._prepare_console_canvas_submit(target)
    with pytest.raises(RuntimeError, match="changed"):
        stale_apply("must not replace")
    composer.load_draft.assert_not_called()
    assert store.session_draft(session.id) == "exact unsent draft"


async def _closed_coroutine() -> None:
    return None


@pytest.mark.asyncio
async def test_production_message_controller_prefills_canvas_repair_without_source_state():
    app = _build_test_app()
    screen = ChatScreen(app)
    store = screen._ensure_console_chat_store()
    session = store.ensure_session(title="Canvas repair")
    message = store.append_message(
        session.id,
        role=ConsoleMessageRole.ASSISTANT,
        content="```html\n<script src='https://example.test/private.js'></script>\n```",
    )
    screen._message._open_canvas_block_fn = AsyncMock(
        side_effect=CanvasCompileError(
            (
                CanvasCompatibilityIssue(
                    code="external-resource",
                    message="External resources are unavailable.",
                ),
            )
        )
    )
    screen._message._prefill_canvas_repair_fn = Mock()
    event = SimpleNamespace(
        button=SimpleNamespace(
            id="canvas-repair",
            console_action_id="canvas-open-0",
            console_message_id=message.id,
        ),
        stop=Mock(),
    )

    assert await screen.handle_console_message_action(event) is True

    screen._message._open_canvas_block_fn.assert_awaited_once()
    repair = screen._message._prefill_canvas_repair_fn.call_args.args[0]
    assert "self-contained Canvas V1" in repair
    assert "example.test" not in repair
    assert screen._message._last_console_action.target_content is None


_CANVAS_OPEN_FAILED = (
    "Canvas could not open that block. The chat may have changed, or Canvas may "
    "be turned off."
)


def _canvas_import_chat(tmp_path, *, ephemeral, html="<p>captured</p>"):
    """A Console chat whose reply holds one HTML block, on real Canvas storage."""

    app = _build_test_app()
    app.notify = Mock()
    if not ephemeral:
        attach_chachanotes_db(app, db_path=tmp_path / "canvas-import.sqlite")
    screen = ChatScreen(app)
    screen._is_mounted = True
    store = screen._ensure_console_chat_store()
    session = store.create_session(title="Canvas import", ephemeral=ephemeral)
    if not ephemeral:
        assert store.persist_session_if_needed(session.id)
    message = store.append_message(
        session.id,
        role=ConsoleMessageRole.ASSISTANT,
        content=f"```html\n{html}\n```",
        persist=not ephemeral,
    )
    composer = Mock()
    screen._console_composer_or_none = Mock(return_value=composer)
    runtime = screen._console_runtime()
    runtime._canvas_enabled_reader = lambda: True
    runtime._canvas_disabled_latched = False
    if ephemeral:
        runtime.canvas_controller.activate_session(session.id)
    return app, screen, store, message, composer


def _canvas_open(message):
    return SimpleNamespace(
        button=SimpleNamespace(
            id="canvas-open",
            console_action_id="canvas-open-0",
            console_message_id=message.id,
        ),
        stop=Mock(),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("ephemeral", "invalidate"),
    [
        (True, "disable"),
        (True, "session-owner"),
        (True, "session-switch"),
        (True, "source"),
        (False, "disable"),
        (False, "session-switch"),
        (False, "source"),
    ],
)
async def test_late_canvas_compile_refusal_cannot_replace_stale_draft(
    monkeypatch, tmp_path, ephemeral, invalidate
):
    """A refused import may repair only the exact authority/source it captured."""

    started = threading.Event()
    release = threading.Event()

    def paused_refusal(_source, **_kwargs):
        started.set()
        if not release.wait(2):
            raise AssertionError("paused compiler was not released")
        raise CanvasCompileError(
            (
                CanvasCompatibilityIssue(
                    code="external-resource",
                    message="External resources are unavailable.",
                ),
            )
        )

    app, screen, store, message, composer = _canvas_import_chat(
        tmp_path, ephemeral=ephemeral
    )
    session_id = store.active_session_id
    store.set_session_draft(session_id, "unchanged draft")
    runtime = screen._console_runtime()
    monkeypatch.setattr(
        "tldw_chatbook.Chat.console_canvas_controller.compile_canvas_document"
        if ephemeral
        else "tldw_chatbook.Canvas.service.prepare_canvas_document",
        paused_refusal,
    )
    action = asyncio.create_task(
        screen.handle_console_message_action(_canvas_open(message))
    )
    try:
        assert await asyncio.to_thread(started.wait, 1)
        if invalidate == "disable":
            runtime._canvas_enabled_reader = lambda: False
            assert runtime.canvas_enabled() is False
            runtime._canvas_enabled_reader = lambda: True
            assert runtime.canvas_enabled() is False
        elif invalidate == "session-owner":
            runtime.canvas_controller.activate_session(session_id)
        elif invalidate == "session-switch":
            store.create_session(title="Another chat")
        else:
            store.update_message_content(message.id, "```html\n<p>replacement</p>\n```")
    finally:
        release.set()
    result = (await asyncio.gather(action, return_exceptions=True))[0]

    assert result is True
    # The text tells this path from an unmapped service refusal, which would
    # leave the draft alone as well.
    app.notify.assert_called_once_with(
        _CANVAS_OPEN_FAILED, severity="warning", markup=False
    )
    assert store.session_draft(session_id) == "unchanged draft"
    composer.load_draft.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("ephemeral", [True, False], ids=["temporary", "saved"])
async def test_refused_canvas_block_puts_a_repair_request_in_the_composer(
    tmp_path, ephemeral
):
    """TASK-74633: in a saved chat this click used to end the app."""

    app, screen, store, message, composer = _canvas_import_chat(
        tmp_path,
        ephemeral=ephemeral,
        html="<script src='https://example.test/private.js'></script>",
    )

    assert await screen.handle_console_message_action(_canvas_open(message)) is True

    repair = store.session_draft(store.active_session_id)
    assert "self-contained Canvas V1" in repair
    assert "script-source" in repair
    assert "example.test" not in repair
    composer.load_draft.assert_called_once_with(repair)
    assert screen._message._last_console_action.status == "canvas_repair_requested"
    app.notify.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure", "notice"),
    [
        ("repository", "Canvas operation could not be completed."),
        (
            "compiler",
            "Canvas document is incompatible with the canvas-v1 runtime.",
        ),
        ("limit", _CANVAS_OPEN_FAILED),
        ("composer", _CANVAS_OPEN_FAILED),
    ],
    ids=["repository", "compiler", "limit", "composer"],
)
async def test_canvas_open_failure_without_repair_guidance_is_a_notice(
    monkeypatch, tmp_path, failure, notice
):
    """No other failed open may escape the handler and end the app (TASK-74633)."""

    app, screen, store, message, composer = _canvas_import_chat(
        tmp_path, ephemeral=False
    )
    store.set_session_draft(store.active_session_id, "unchanged draft")
    controller = screen._console_runtime().canvas_controller
    if failure == "composer":  # gone when the repair request arrives
        target, name = screen._message, "_prefill_canvas_repair_fn"
        error = RuntimeError("<p>captured</p>")
        monkeypatch.setattr(
            canvas_service,
            "prepare_canvas_document",
            Mock(
                side_effect=CanvasCompileError(
                    (CanvasCompatibilityIssue(code="script-source", message="x"),)
                )
            ),
        )
    elif failure == "limit":
        target, name = controller, "_admit_candidate"
        error = CanvasLimitError("canvas_count_limit")
    elif failure == "repository":
        target, name = controller._durable_service._repository, "create_canvas"
        error = ValueError("<p>captured</p>")
    else:
        target, name = canvas_service, "prepare_canvas_document"
        error = ValueError("<p>captured</p>")
    monkeypatch.setattr(target, name, Mock(side_effect=error))
    logged = []
    sink = logger.add(logged.append, level="WARNING", format="{message}")

    try:
        opened = await screen.handle_console_message_action(_canvas_open(message))
    finally:
        logger.remove(sink)

    assert opened is True
    app.notify.assert_called_once_with(notice, severity="warning", markup=False)
    assert any("Canvas block open failed" in str(line) for line in logged)
    assert "captured" not in "".join(map(str, logged))
    assert store.session_draft(store.active_session_id) == "unchanged draft"
    composer.load_draft.assert_not_called()


@pytest.mark.asyncio
async def test_production_canvas_card_handler_routes_exact_and_retry_mints_fresh_open():
    app = _build_test_app()
    screen = ChatScreen(app)
    store = screen._ensure_console_chat_store()
    session = store.ensure_session(title="Canvas card")
    open_selection = AsyncMock()
    screen._open_console_canvas_selection = open_selection

    # The transcript action guard reads the fields every Message carries; one
    # built outside a message pump has no sender and no control.
    exact = SimpleNamespace(
        session_id=session.id,
        canvas_id="canvas-a",
        revision_id="revision-2",
        follow_latest=False,
        stop=Mock(),
        _sender=None,
        control=None,
    )
    await screen.handle_console_canvas_card_open(exact)
    open_selection.assert_awaited_once_with(
        session_id=session.id,
        canvas_id="canvas-a",
        revision_id="revision-2",
        follow_latest=False,
    )

    open_selection.reset_mock()
    screen._canvas_last_open_request = (
        session.id,
        "canvas-a",
        "revision-2",
        False,
    )
    retry = SimpleNamespace(stop=Mock())
    await screen.handle_console_canvas_open_retry(retry)
    open_selection.assert_awaited_once_with(
        session_id=session.id,
        canvas_id="canvas-a",
        revision_id="revision-2",
        follow_latest=False,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "event_session_id",
    ["stale-session", None],
    ids=["stale", "missing"],
)
async def test_production_canvas_card_handler_rejects_unowned_session_events(
    event_session_id: str | None,
) -> None:
    app = _build_test_app()
    screen = ChatScreen(app)
    store = screen._ensure_console_chat_store()
    store.create_session(session_id="current-session", title="Current Canvas card")
    screen._open_console_canvas_selection = AsyncMock()
    attributes = {
        "canvas_id": "canvas-a",
        "revision_id": "revision-2",
        "follow_latest": False,
        "stop": Mock(),
        # As for any Message built outside a pump: no sender, no control.
        "_sender": None,
        "control": None,
    }
    if event_session_id is not None:
        attributes["session_id"] = event_session_id

    event = SimpleNamespace(**attributes)
    await screen.handle_console_canvas_card_open(event)

    event.stop.assert_called_once_with()
    screen._open_console_canvas_selection.assert_not_awaited()


@pytest.mark.asyncio
async def test_served_canvas_selection_binds_child_without_opening_native_browser():
    app = _build_test_app()
    app.served_canvas_control = SimpleNamespace(child_id="app-service-child-a")
    app.served_canvas_handler = Mock()
    screen = ChatScreen(app)
    scope = CanvasGatewayScope(
        browser_session_id="app-service-child-a",
        conversation_session_id="session-a",
        canvas_id="canvas-a",
        revision_id="revision-a",
    )
    authority = Mock()
    authority.gateway_scope.return_value = scope
    screen._console_canvas_authority = Mock(return_value=authority)
    screen._console_runtime = Mock(
        side_effect=AssertionError("served Canvas must not open a native gateway")
    )

    launch = await screen._open_console_canvas_selection(
        session_id="session-a",
        canvas_id="canvas-a",
        revision_id="revision-a",
        follow_latest=True,
    )

    authority.gateway_scope.assert_called_once_with(
        session_id="session-a",
        browser_session_id="app-service-child-a",
        canvas_id="canvas-a",
        revision_id="revision-a",
        follow_latest=True,
    )
    app.served_canvas_handler.bind.assert_called_once_with(authority, scope)
    assert launch.clean_url == launch.browser_url == "/canvas/"
    assert launch.opened is True


@pytest.mark.asyncio
async def test_fork_requested_dispatches_to_the_named_session_callback_once():
    """The message controller remains a narrow action-to-session seam."""

    app = _build_test_app()
    host = ConsoleHarness(app)

    async with host.run_test(size=(100, 30)) as pilot:
        screen = host.screen_stack[-1]
        await _wait_for_selector(screen, pilot, "#console-native-transcript")
        store = screen._ensure_console_chat_store()
        session = store.create_session(
            title="Source",
            settings=screen._session._default_console_session_settings(),
            ephemeral=True,
        )
        message = store.append_message(
            session.id,
            role=ConsoleMessageRole.USER,
            content="fork through here",
        )
        await screen._sync_native_console_chat_ui()
        request = Mock()
        screen._message._request_console_chat_fork_fn = request

        event = SimpleNamespace(
            button=SimpleNamespace(id=f"console-message-action-fork-{message.id}"),
            stop=Mock(),
        )
        assert await screen.handle_console_message_action(event) is True

    request.assert_called_once_with(message.id)
