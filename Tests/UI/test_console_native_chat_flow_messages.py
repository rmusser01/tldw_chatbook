"""Native Console chat flow: transcript, message actions, sync gate and images.

Split by area from ``test_console_native_chat_flow.py``, which keeps the
shared harness helpers this file imports; the tests moved unchanged.
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch
import pytest
from textual.content import Content
from textual.widgets import Button, Static, TextArea
from Tests.fixtures.required_doubles import exploding_double
from Tests.UI.test_destination_shells import _build_test_app
from Tests.UI.test_product_maturity_gate1_core_loop_screen_adaptation import (
    ConsoleHarness,
)
from tldw_chatbook.Chat.attachment_core import PendingAttachment
from tldw_chatbook.Chat.console_chat_models import (
    ConsoleActivityPresentation,
    ConsoleCitationNoticeCode,
    ConsoleCitationPhase,
    ConsoleCitationPresentation,
    ConsoleMessageRole,
)
from tldw_chatbook.Chat.console_turn_grouping import project_thinking_activities
from tldw_chatbook.Chat.thinking_blocks import (
    DisplayableThinkingBlock,
    ProprietaryThinkingBlock,
    ThinkingEnvelope,
)
from tldw_chatbook.Chat.console_image_view import IMAGE_CACHE_MAX_ENTRIES
from tldw_chatbook.UI.Screens.chat_screen import ChatScreen
import tldw_chatbook.UI.Console_Modules.message as message_module
from tldw_chatbook.Widgets.Console import ConsoleComposerBar, ConsoleTranscript
from Tests.UI.test_console_native_chat_flow import (
    _select_when_ingested,
    BlockedGateway,
    CapturingGateway,
    _UI_STEP_TIMEOUT,
    _build_console_send_test_app,
    _capture_notify_severities,
    _choose_message_more_action,
    _click_after_scrolling_into_view,
    _configure_native_ready_console,
    _console_snapshot_with_sessions,
    _install_console_save_service_fakes,
    _message_row_plain_text,
    _open_console_inspector_rail,
    _open_save_as_modal_for_message,
    _restore_console_snapshot_with_sessions,
    _select_llamacpp_console,
    _staged_image_attachment,
    _static_plain_text,
    _sync_console_control_bar_now,
    _visible_text,
    _wait_for_focus,
    _wait_for_inspector_text,
    _wait_for_modal,
    _wait_for_selector,
    _wait_for_text,
    _wait_until,
)

# The real-app tests read and save config through admission, which refuses the
# per-test redirect (RecoveryRequired: raw_source_selection_changed).
pytestmark = pytest.mark.bootstrap_profile


def test_console_store_uses_app_citation_repository_for_matching_database():
    app = _build_test_app()
    db = Mock(name="chachanotes-db")
    repository = SimpleNamespace(db=db)
    app.chachanotes_db = db
    app.citation_trace_repository = repository
    screen = ChatScreen(app)

    store = screen._ensure_console_chat_store()

    assert store.persistence is not None
    assert store.persistence.citation_repository is repository
    assert store.persistence.db is repository.db


def test_console_store_rejects_mismatched_citation_repository():
    app = _build_test_app()
    db = Mock(name="chachanotes-db")
    repository = SimpleNamespace(db=Mock(name="other-chachanotes-db"))
    app.chachanotes_db = db
    app.citation_trace_repository = repository
    screen = ChatScreen(app)

    store = screen._ensure_console_chat_store()

    assert store.persistence is not None
    assert store.persistence.db is db
    assert store.persistence.citation_repository is None


def test_console_store_uses_app_citation_repository_only_with_database():
    app = _build_test_app()
    app.chachanotes_db = None
    app.citation_trace_repository = SimpleNamespace(db=Mock(name="unused-db"))
    screen = ChatScreen(app)

    store = screen._ensure_console_chat_store()

    assert store.persistence is None


def test_console_transcript_sync_timer_polls_at_coarse_interval(monkeypatch):
    screen = ChatScreen(_build_test_app())
    captured = {}

    def fake_set_interval(interval, callback):
        captured["interval"] = interval
        captured["callback"] = callback
        return SimpleNamespace(stop=lambda: None)

    monkeypatch.setattr(screen, "set_interval", fake_set_interval)

    screen._start_console_transcript_sync_timer()

    assert captured["interval"] >= 0.15


def test_console_transcript_fingerprint_tolerates_empty_variant_container():
    screen = ChatScreen(_build_test_app())
    message = SimpleNamespace(
        id="m1",
        role=ConsoleMessageRole.ASSISTANT,
        content="answer",
        status="complete",
        turn_id="turn-1",
        persisted_message_id=None,
        variants=SimpleNamespace(selected_index=0, variants=None),
    )

    fingerprint = screen._native_console_transcript_fingerprint([message])

    # Unpack by field order: later commits appended presentation fields after
    # the variant signature, so negative indexes stopped pointing at it.
    *_identity, thinking, variant_signature = fingerprint[1][0][:9]
    assert variant_signature == (0, ())
    assert thinking is None


@pytest.mark.asyncio
async def test_console_assistant_message_click_exposes_selected_actions():
    app = _build_test_app()
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        message = store.append_message(
            session.id,
            role=ConsoleMessageRole.ASSISTANT,
            content="answer",
        )
        await console._sync_native_console_chat_ui()
        await _wait_for_selector(console, pilot, f"#console-message-{message.id}")

        await pilot.click(f"#console-message-{message.id}")
        await _wait_for_selector(
            console, pilot, f"#console-message-action-regenerate-{message.id}"
        )

        transcript = console.query_one("#console-native-transcript", ConsoleTranscript)
        assert transcript.selected_message_id == message.id


@pytest.mark.asyncio
async def test_console_transcript_wraps_long_message_content_without_horizontal_overflow():
    app = _build_test_app()
    host = ConsoleHarness(app)

    long_answer = " ".join(["wrapped assistant response segment"] * 180)

    async with host.run_test(size=(92, 32)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        transcript = console.query_one("#console-native-transcript", ConsoleTranscript)
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        message = store.append_message(
            session.id,
            role=ConsoleMessageRole.ASSISTANT,
            content=long_answer,
        )
        await console._sync_native_console_chat_ui()
        await _wait_for_selector(console, pilot, f"#console-message-{message.id}")

        row = console.query_one(f"#console-message-{message.id}")

        assert row.region.width <= transcript.region.width
        assert transcript.virtual_size.width <= transcript.region.width
        assert row.region.height > 2


@pytest.mark.asyncio
async def test_console_selected_message_copy_action_uses_app_clipboard():
    app = _build_test_app()
    app.copy_to_clipboard = Mock()
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        message = store.append_message(
            session.id,
            role=ConsoleMessageRole.ASSISTANT,
            content="answer",
        )
        await console._sync_native_console_chat_ui()

        transcript = console.query_one("#console-native-transcript", ConsoleTranscript)
        await _select_when_ingested(pilot, transcript, message.id)
        await console._sync_native_console_chat_ui()
        await _wait_for_selector(
            console, pilot, f"#console-message-action-copy-{message.id}"
        )

        await pilot.click(f"#console-message-action-copy-{message.id}")
        await pilot.pause()

    app.copy_to_clipboard.assert_called_once_with("answer")
    assert console._last_console_action.action_id == "copy"


def test_console_original_attempt_action_parser_prefers_full_prefix():
    assert ChatScreen._parse_console_message_action_button_id(
        "console-message-action-view-original-attempt-message-1"
    ) == ("view-original-attempt", "message-1")


@pytest.mark.asyncio
async def test_console_original_attempt_preview_toggles_without_changing_selected_content():
    app = _build_test_app()
    app.copy_to_clipboard = Mock()
    save_note = Mock(return_value="saved-note")
    app.notes_scope_service = SimpleNamespace(save_note=save_note)
    app.post_message = Mock()
    host = ConsoleHarness(app)
    original = "Original unselected attempt"
    repaired = "Selected repaired answer [S1]"

    async with host.run_test(size=(200, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        controller = console._ensure_console_chat_controller()
        store = controller.store
        session = store.ensure_session()
        store.append_message(
            session.id,
            role=ConsoleMessageRole.USER,
            content="Question",
        )
        message = store.append_message(
            session.id,
            role=ConsoleMessageRole.ASSISTANT,
            content=repaired,
        )
        store.set_citation_presentation(
            message.id,
            ConsoleCitationPresentation(
                phase=ConsoleCitationPhase.SELECTED,
                notice_code=ConsoleCitationNoticeCode.REPAIRED,
            ),
        )
        controller._remember_original_attempt(message.id, original)
        await console._sync_native_console_chat_ui()

        transcript = console.query_one("#console-native-transcript", ConsoleTranscript)
        await _select_when_ingested(pilot, transcript, message.id)
        await console._sync_native_console_chat_ui()
        # The action row must have painted, or the absence below is vacuous.
        await _wait_for_selector(
            console, pilot, f"#console-message-action-more-{message.id}"
        )
        assert not console.query(
            f"#console-message-action-view-original-attempt-{message.id}"
        )

        async def assert_repaired_consumers() -> None:
            selected = store.get_message(message.id)
            app.copy_to_clipboard.reset_mock()
            await console.handle_console_message_action(
                SimpleNamespace(
                    button=SimpleNamespace(
                        id=f"console-message-action-copy-{message.id}"
                    ),
                    stop=Mock(),
                )
            )
            copied_text = app.copy_to_clipboard.call_args.args[0]
            plain_export = transcript.to_plain_text()
            save_note.reset_mock()
            await console._save_console_message_as_note(message.id)
            save_payload = save_note.call_args.kwargs["content"]
            provider_messages = controller._provider_messages_for_session(session.id)
            provider_contents = [row.get("content") for row in provider_messages]

            app.post_message.reset_mock()
            console._console_speaking_message_id = None
            await console.handle_console_message_action(
                SimpleNamespace(
                    button=SimpleNamespace(
                        id=f"console-message-action-speak-{message.id}"
                    ),
                    stop=Mock(),
                )
            )
            spoken_event = next(
                call.args[0]
                for call in app.post_message.call_args_list
                if call.args[0].__class__.__name__ == "TTSMessageSpeechRequestEvent"
            )

            assert selected.content == repaired
            assert copied_text == repaired
            assert repaired in plain_export
            assert save_payload == repaired
            assert repaired in provider_contents
            assert spoken_event.snapshot.raw_content == repaired
            for output in (
                selected.content,
                copied_text,
                plain_export,
                save_payload,
                *provider_contents,
                spoken_event.snapshot.raw_content,
            ):
                assert original not in str(output)

        await assert_repaired_consumers()
        await _choose_message_more_action(
            console, pilot, message.id, "view-original-attempt"
        )
        await _wait_for_selector(
            console,
            pilot,
            f"#console-original-attempt-{message.id}",
        )
        assert console._console_original_attempt_previews == {message.id: original}
        await assert_repaired_consumers()

        await _choose_message_more_action(
            console, pilot, message.id, "view-original-attempt"
        )
        await _wait_until(
            pilot,
            lambda: not console.query(f"#console-original-attempt-{message.id}"),
            lambda: "the original-attempt preview stayed open",
        )
        assert console._console_original_attempt_previews == {}
        assert len(console.query(f"#console-original-attempt-{message.id}")) == 0
        await assert_repaired_consumers()

        controller.clear_original_attempt(message.id)
        console._console_original_attempt_previews[message.id] = original
        await console._sync_native_console_chat_ui()
        assert console._console_original_attempt_previews == {}
        assert store.get_message(message.id).content == repaired


@pytest.mark.asyncio
async def test_transcript_role_label_renders_dim_body_full_contrast():
    app = _build_test_app()
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        message = store.append_message(
            session.id,
            role=ConsoleMessageRole.ASSISTANT,
            content="answer",
        )
        await console._sync_native_console_chat_ui()
        await _wait_for_selector(console, pilot, f"#console-message-{message.id}")

        from tldw_chatbook.Widgets.Console.console_transcript import (
            ConsoleMarkdownMessage,
        )

        row = console.query_one(f"#console-message-{message.id}")
        if isinstance(row, ConsoleMarkdownMessage):
            # The one dim role label belongs to the outer Assistant turn; the
            # headerless Markdown answer remains a separate full-contrast body.
            turn = console.query_one(f"#console-assistant-turn-{message.id}")
            labels = list(turn.query(".console-transcript-speaker-label"))
            assert len(labels) == 1
            rendered = turn.query_one(
                ".console-transcript-speaker-label", Static
            ).renderable
            body_text = _message_row_plain_text(console, message.id)
        else:
            rendered = row.renderable
            body_text = rendered.plain

    assert isinstance(rendered, Content)
    # Content with spans: the role prefix span carries "dim"; the body stays
    # unstyled (full contrast) even though the combined plain text is unchanged.
    assert rendered.plain.startswith("Assistant")
    assert "answer" in body_text
    assert any("dim" in str(span.style) for span in rendered.spans), rendered.spans
    if "answer" in rendered.plain:
        body_start = rendered.plain.index("answer")
        body_styles = [
            str(span.style)
            for span in rendered.spans
            if span.start <= body_start < span.end
        ]
        assert not any("dim" in style for style in body_styles), body_styles


@pytest.mark.asyncio
async def test_console_clicking_rendered_message_shows_action_row():
    app = _build_test_app()
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        message = store.append_message(
            session.id,
            role=ConsoleMessageRole.ASSISTANT,
            content="answer",
        )
        await console._sync_native_console_chat_ui()
        await _wait_for_selector(console, pilot, f"#console-message-{message.id}")

        await pilot.click(f"#console-message-{message.id}")
        await _wait_for_selector(
            console, pilot, f"#console-message-action-copy-{message.id}"
        )


@pytest.mark.asyncio
async def test_console_selected_message_copy_action_works_from_keyboard():
    app = _build_test_app()
    app.copy_to_clipboard = Mock()
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        message = store.append_message(
            session.id,
            role=ConsoleMessageRole.ASSISTANT,
            content="answer",
        )
        await console._sync_native_console_chat_ui()

        transcript = console.query_one("#console-native-transcript", ConsoleTranscript)
        # Down selects only what the transcript has ingested (the cold sync
        # can be replayed after this awaited one returns).
        await _wait_until(
            pilot,
            lambda: transcript._message_by_id(message.id) is not None,
            lambda: "the transcript never ingested the message",
        )
        transcript.focus()
        await _wait_for_focus(console.app, pilot, transcript)
        await pilot.press("down")
        await _wait_for_selector(
            console, pilot, f"#console-message-action-copy-{message.id}"
        )

        copy_selector = f"console-message-action-copy-{message.id}"
        for _ in range(16):
            focused = getattr(console.app, "focused", None)
            if getattr(focused, "id", None) == copy_selector:
                break
            await pilot.press("tab")
        else:
            raise AssertionError(
                "Keyboard focus did not reach the selected-message Copy action"
            )

        await pilot.press("enter")
        await pilot.pause()

    app.copy_to_clipboard.assert_called_once_with("answer")
    assert console._last_console_action.action_id == "copy"


@pytest.mark.asyncio
async def test_transcript_c_key_copies_selected_message():
    app = _build_test_app()
    app.copy_to_clipboard = Mock()
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        message = store.append_message(
            session.id,
            role=ConsoleMessageRole.ASSISTANT,
            content="answer",
        )
        await console._sync_native_console_chat_ui()

        transcript = console.query_one("#console-native-transcript", ConsoleTranscript)
        await _wait_until(
            pilot,
            lambda: transcript._message_by_id(message.id) is not None,
            lambda: "the transcript never ingested the message",
        )
        transcript.focus()
        await pilot.press("down")
        await _wait_until(
            pilot,
            lambda: transcript.selected_message_id is not None,
            lambda: "Down selected nothing",
        )
        assert transcript.selected_message_id is not None
        await pilot.press("c")
        await _wait_until(
            pilot,
            lambda: app.copy_to_clipboard.called,
            lambda: "c copied nothing",
        )

    app.copy_to_clipboard.assert_called_once_with("answer")
    assert console._last_console_action.action_id == "copy"


@pytest.mark.asyncio
async def test_more_copy_code_copies_one_block_and_save_code_asks_for_a_path():
    """TASK-47865: through the screen's real action routing, Copy code N
    copies that fence only (the whole-message presentation override must not
    replace it) and Save code N… opens the path prompt for that block."""
    from tldw_chatbook.Widgets.Console.console_save_markdown_modal import (
        ConsoleSaveMarkdownModal,
    )

    app = _build_test_app()
    app.copy_to_clipboard = Mock()
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        message = store.append_message(
            session.id,
            role=ConsoleMessageRole.ASSISTANT,
            content="Two:\n\n```\nplain text\n```\n\n```python\nprint('hi')\n```\n",
        )
        await console._sync_native_console_chat_ui()

        def press(action_id: str):
            return console.handle_console_message_action(
                SimpleNamespace(
                    button=SimpleNamespace(
                        id="", console_action_id=action_id, console_message_id=message.id
                    ),
                    stop=Mock(),
                )
            )

        for action_id, source in (
            ("copy-code-1", "plain text\n"),
            ("copy-code-2", "print('hi')\n"),
        ):
            app.copy_to_clipboard.reset_mock()
            await press(action_id)
            app.copy_to_clipboard.assert_called_once_with(source)

        await press("save-code-2")
        await _wait_until(
            pilot,
            lambda: isinstance(host.screen_stack[-1], ConsoleSaveMarkdownModal)
            and bool(host.screen_stack[-1].query("#console-save-markdown-input")),
            lambda: f"no save prompt: {host.screen_stack[-1]!r}",
        )
        prompt = host.screen_stack[-1]
        assert prompt._default_path.endswith("code-2.py")
        await pilot.press("escape")
        await _wait_until(
            pilot,
            lambda: prompt not in host.screen_stack,
            lambda: "Escape left the save prompt open",
        )


@pytest.mark.asyncio
async def test_transcript_rapid_select_then_action_retries_after_deferred_mount():
    # The action row mounts via call_later(refresh_messages) after
    # select_message; firing the selection and the action key back-to-back
    # with no settling between them (mirroring the switcher's rapid-refresh
    # test, which posts two Input.Changed values with no await between them)
    # reproduces a fast Down->c race where the button isn't mounted yet.
    app = _build_test_app()
    app.copy_to_clipboard = Mock()
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        message = store.append_message(
            session.id,
            role=ConsoleMessageRole.ASSISTANT,
            content="answer",
        )
        await console._sync_native_console_chat_ui()

        transcript = console.query_one("#console-native-transcript", ConsoleTranscript)
        await _wait_until(
            pilot,
            lambda: transcript._message_by_id(message.id) is not None,
            lambda: "the transcript never ingested the message",
        )
        transcript.focus()
        transcript.action_select_next()
        transcript.action_invoke_selected_action("copy")
        # The retry lands once the action row mounts, after this tick.
        await _wait_until(
            pilot,
            lambda: app.copy_to_clipboard.called,
            lambda: "the deferred copy never ran",
        )

    app.copy_to_clipboard.assert_called_once_with("answer")
    assert console._last_console_action.action_id == "copy"


@pytest.mark.asyncio
async def test_console_message_action_keyboard_focus_stays_inside_action_row():
    app = _build_test_app()
    host = ConsoleHarness(app)

    # ConsoleHarness is a bare App (not TldwCli), so it
    # never loads the app's built CSS bundle -- only widget DEFAULT_CSS (see
    # the note at chat_screen.py:726-728) -- so the bundle's
    # `.console-transcript-action-button { min-width: 5 }` override never
    # applies in this harness and every button falls back to Textual's
    # built-in Button min-width of 16. That no longer fits inside the
    # previous 160-col reference width without the trailing buttons (delete
    # included) landing off the right edge of the terminal, so this widened
    # just enough to keep every button in-bounds and genuinely clickable
    # here. This is a test-harness gap, not a CSS bug: the real app loads
    # the bundle and renders the row far narrower.
    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        message = store.append_message(
            session.id,
            role=ConsoleMessageRole.ASSISTANT,
            content="answer",
        )
        await console._sync_native_console_chat_ui()

        transcript = console.query_one("#console-native-transcript", ConsoleTranscript)
        await _select_when_ingested(pilot, transcript, message.id)
        await console._sync_native_console_chat_ui()
        await _wait_for_selector(
            console, pilot, f"#console-message-action-more-{message.id}"
        )

        transcript.focus_action(message.id, "copy")
        copy_button = console.query_one(
            f"#console-message-action-copy-{message.id}", Button
        )
        await _wait_for_focus(console.app, pilot, copy_button)

        # task-17656: idle Speak moved from the message header into the
        # action row between Copy and Edit (8ae87242a) — the walk gains a
        # stop, exactly as the row's on-screen guide lists it.
        await pilot.press("tab")
        speak_button = console.query_one(
            f"#console-message-action-speak-{message.id}", Button
        )
        await _wait_for_focus(console.app, pilot, speak_button)

        await pilot.press("tab")
        edit_button = console.query_one(
            f"#console-message-action-edit-{message.id}", Button
        )
        await _wait_for_focus(console.app, pilot, edit_button)

        for action_id in ("fork", "regenerate", "continue", "more"):
            await pilot.press("tab")
            stop = console.query_one(
                f"#console-message-action-{action_id}-{message.id}", Button
            )
            await _wait_for_focus(console.app, pilot, stop)

        await pilot.press("enter")
        await _wait_for_selector(console, pilot, "#console-message-more-menu")
        # An assistant message's More menu starts with "Copy all" since
        # 681bc7becb; the menu focuses its first row and Tab reaches Save as.
        copy_all_button = console.query_one("#console-message-more-copy-all", Button)
        await _wait_for_focus(console.app, pilot, copy_all_button)
        await pilot.press("tab")
        save_as_button = console.query_one("#console-message-more-save-as", Button)
        await _wait_for_focus(console.app, pilot, save_as_button)
        await pilot.press("enter")
        await _wait_for_modal(host, pilot, "#console-save-as-modal")

    assert console._last_console_action.action_id == "save-as"


@pytest.mark.asyncio
async def test_console_inspector_hides_selected_message_group_without_selection():
    app = _build_test_app()
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-run-inspector-state")

        inspector = console.query_one("#console-run-inspector-state")
        assert "Selected Message" not in _visible_text(inspector)
        assert len(console.query("#console-inspector-selected-message-heading")) == 0


@pytest.mark.asyncio
async def test_console_selected_message_updates_inspector_action_guidance():
    app = _build_test_app()
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        message = store.append_message(
            session.id,
            role=ConsoleMessageRole.ASSISTANT,
            content="first assistant variant",
        )
        store.add_variant(message.id, "second assistant variant")
        await console._sync_native_console_chat_ui()

        transcript = console.query_one("#console-native-transcript", ConsoleTranscript)
        await _select_when_ingested(pilot, transcript, message.id)
        await console._sync_native_console_chat_ui()
        inspector_text = await _wait_for_inspector_text(
            console, pilot, "Selected message: Assistant message"
        )
        assert console.query("#console-inspector-selected-message")
        assert (
            "Message actions: Copy, Edit, Fork, Regenerate/Retry/Resend, Continue, More…"
            in inspector_text
        )
        assert (
            "Keyboard: Tab/Shift+Tab cycle actions; Enter activates; Esc clears selection"
            in inspector_text
        )
        assert "Variants: 2 variants, showing 2/2" in inspector_text
        assert "Excerpt: second assistant variant" in inspector_text


@pytest.mark.asyncio
async def test_console_display_only_activity_selection_updates_and_clears_inspector():
    """Inspector resolves only the selected activity in the active projection."""
    app = _build_test_app()
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        store = console._ensure_console_chat_store()
        first = store.ensure_session(title="Activity owner")
        owner = store.append_message(
            first.id,
            role=ConsoleMessageRole.ASSISTANT,
            content="The workspace contains two files.",
        )
        marker = store.append_message(
            first.id,
            role=ConsoleMessageRole.TOOL,
            content="a.txt\nb.txt",
            tool_output_full="a.txt\nb.txt",
            activity_presentation=ConsoleActivityPresentation(
                "tool", "fs_list", "success"
            ),
        )
        second = store.create_session(title="Other session", activate=False)
        await console._sync_native_console_chat_ui()

        transcript = console.query_one("#console-native-transcript", ConsoleTranscript)
        await _wait_until(
            pilot,
            lambda: transcript.display_message(marker.id) is not None,
            lambda: "the transcript never displayed the activity marker",
        )
        assert transcript.display_message(marker.id) is not None
        with pytest.raises(KeyError):
            store.get_message(marker.id)

        await _select_when_ingested(pilot, transcript, marker.id)
        await console._sync_native_console_chat_ui()
        await _wait_for_selector(
            console, pilot, f"#console-message-actions-{marker.id}"
        )

        inspector_text = await _wait_for_inspector_text(
            console, pilot, "Selected message: Tool message"
        )
        assert "Message actions:" in inspector_text
        assert "Excerpt: a.txt b.txt" in inspector_text
        action_ids = {
            button.id
            for button in console.query(f"#console-message-actions-{marker.id} Button")
        }
        assert action_ids
        assert all(action_id.endswith(marker.id) for action_id in action_ids)

        await _select_when_ingested(pilot, transcript, owner.id)
        await console._sync_native_console_chat_ui()
        inspector_text = await _wait_for_inspector_text(
            console, pilot, "Selected message: Assistant message"
        )
        assert "Excerpt: The workspace contains two files." in inspector_text

        await _select_when_ingested(pilot, transcript, marker.id)
        store.switch_session(second.id)
        await console._sync_native_console_chat_ui()
        # A sync already in flight serves this one on its next pass.
        await _wait_until(
            pilot,
            lambda: transcript.selected_message_id is None,
            lambda: f"selection survived the switch: {transcript.selected_message_id!r}",
        )
        await _wait_for_inspector_text(
            console, pilot, "Selected Message", present=False
        )

        store.switch_session(first.id)
        await console._sync_native_console_chat_ui()
        await _select_when_ingested(pilot, transcript, marker.id)
        await console._sync_native_console_chat_ui()
        store.delete_message(owner.id)
        await console._sync_native_console_chat_ui()
        await _wait_until(
            pilot,
            lambda: transcript.selected_message_id is None,
            lambda: f"selection survived the delete: {transcript.selected_message_id!r}",
        )
        assert transcript.selected_message_id is None
        assert transcript.display_message(marker.id) is None
        await _wait_for_inspector_text(
            console, pilot, "Selected Message", present=False
        )


@pytest.mark.asyncio
async def test_console_thinking_selection_inspector_uses_current_owner_and_full_body():
    """Collapsed thinking resolves fully, but only while its owner is active."""
    app = _build_test_app()
    host = ConsoleHarness(app)
    long_body = ("private reasoning " * 8).strip()

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        store = console._ensure_console_chat_store()
        first = store.ensure_session(title="Thinking owner")
        owner = store.append_message(
            first.id,
            role=ConsoleMessageRole.ASSISTANT,
            content="Public answer",
        )
        store.replace_message_thinking(
            owner.id,
            ThinkingEnvelope(
                (
                    DisplayableThinkingBlock(
                        block_id="displayable-block",
                        round_ordinal=0,
                        provider="local_llamacpp",
                        model="model.gguf",
                        protocol="openai_chat",
                        source_format="start_anchored_think",
                        status="complete",
                        text=long_body,
                    ),
                    ProprietaryThinkingBlock(
                        block_id="proprietary-block",
                        round_ordinal=1,
                        provider="moonshot",
                        model="kimi-k2",
                        protocol="openai_chat",
                        source_format="reasoning_content",
                        status="complete",
                    ),
                )
            ),
        )
        second = store.create_session(title="Other session", activate=False)
        await console._sync_native_console_chat_ui()
        await _open_console_inspector_rail(console, pilot)

        transcript = console.query_one("#console-native-transcript", ConsoleTranscript)
        refs = project_thinking_activities(assistant=store.get_message(owner.id))
        expected_bodies = (long_body, "Proprietary thinking obfuscated - not available")
        for ref, expected in zip(refs, expected_bodies):
            await _select_when_ingested(pilot, transcript, ref.activity_id)
            await console._sync_native_console_chat_ui()
            await _wait_for_text(console, pilot, expected)
            rows = console._selected_console_message_inspector_rows()
            excerpt = next(row for row in rows if row.label == "Excerpt")
            assert excerpt.value == expected
            assert f"Excerpt: {expected}" in _visible_text(
                console.query_one("#console-run-inspector-state")
            )

        # The transcript can lag one sync behind a session switch. Its stale
        # projection must not bypass the store's active-session ownership guard.
        stale_activity_id = refs[0].activity_id
        await _select_when_ingested(pilot, transcript, stale_activity_id)
        store.switch_session(second.id)
        assert console._selected_console_message_inspector_rows() == ()


@pytest.mark.asyncio
async def test_console_selected_message_feedback_action_records_rating():
    app = _build_test_app()
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        message = store.append_message(
            session.id,
            role=ConsoleMessageRole.ASSISTANT,
            content="answer",
        )
        await console._sync_native_console_chat_ui()

        transcript = console.query_one("#console-native-transcript", ConsoleTranscript)
        await _select_when_ingested(pilot, transcript, message.id)
        await console._sync_native_console_chat_ui()
        await _wait_for_selector(
            console, pilot, f"#console-message-action-more-{message.id}"
        )

        await _choose_message_more_action(console, pilot, message.id, "feedback-up")
        await pilot.pause()

    updated = store.get_message(message.id)
    assert updated.feedback == "up"
    assert console._last_console_action.action_id == "feedback-up"
    assert console._last_console_action.visible_copy == "Marked message feedback: up."


@pytest.mark.asyncio
async def test_console_more_menu_click_away_closes_without_action():
    app = _build_test_app()
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        message = store.append_message(
            session.id,
            role=ConsoleMessageRole.ASSISTANT,
            content="answer",
        )
        await console._sync_native_console_chat_ui()
        transcript = console.query_one(ConsoleTranscript)
        await _select_when_ingested(pilot, transcript, message.id)
        await console._sync_native_console_chat_ui()
        opener = f"#console-message-action-more-{message.id}"
        await _wait_for_selector(console, pilot, opener)
        before = console._last_console_action

        await pilot.click(opener)
        await _wait_for_selector(console, pilot, "#console-message-more-menu")
        await pilot.click("#console-native-composer")
        await _wait_until(
            pilot,
            lambda: not console.query("#console-message-more-menu"),
            lambda: "the More menu stayed open after a click away",
        )

        assert not console.query("#console-message-more-menu")
        assert console._last_console_action is before


# TASK-33628.2: these delete tests drive the real ChatScreen/store, whose
# config-participant admission the per-test sandbox refuses
# (RecoveryRequired); keep the collection-time profile, per node.
@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_console_more_delete_double_activation_stops_at_confirmation():
    app = _build_test_app()
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        message = store.append_message(
            session.id,
            role=ConsoleMessageRole.ASSISTANT,
            content="answer",
        )
        await console._sync_native_console_chat_ui()
        transcript = console.query_one(ConsoleTranscript)
        await _select_when_ingested(pilot, transcript, message.id)
        await console._sync_native_console_chat_ui()
        await _wait_for_selector(
            console, pilot, f"#console-message-action-more-{message.id}"
        )
        opener = console.query_one(f"#console-message-action-more-{message.id}", Button)
        opener.press()
        await _wait_for_selector(console, pilot, "#console-message-more-delete")
        delete = console.query_one("#console-message-more-delete", Button)

        delete.press()
        delete.press()
        await _wait_until(
            pilot,
            lambda: console._last_console_action is not None,
            lambda: "the delete press never reached its confirmation",
        )
        # Drain the second press too, so a second delete would have landed.
        await pilot.pause()

        assert store.messages_for_session(session.id) == [message]
        assert console._last_console_action.action_id == "delete"
        # TASK-33628.2: the pending copy states the real scope.
        assert console._last_console_action.visible_copy == "Delete this message?"


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_console_selected_message_delete_action_removes_message_from_transcript():
    app = _build_test_app()
    host = ConsoleHarness(app)

    # TASK-1: widened per the comment on test_console_message_action_
    # keyboard_focus_stays_inside_action_row -- ConsoleHarness's missing CSS
    # bundle (not a CSS bug) forces the row's now-9 buttons to Textual's
    # default min-width of 16, no longer fitting inside 160 cols, which put
    # the coordinate-clicked delete button off the right edge of the
    # terminal.
    async with host.run_test(size=(200, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        message = store.append_message(
            session.id,
            role=ConsoleMessageRole.ASSISTANT,
            content="answer",
        )
        await console._sync_native_console_chat_ui()

        transcript = console.query_one("#console-native-transcript", ConsoleTranscript)
        await _select_when_ingested(pilot, transcript, message.id)
        await console._sync_native_console_chat_ui()
        await _wait_for_selector(
            console, pilot, f"#console-message-action-more-{message.id}"
        )

        await _choose_message_more_action(console, pilot, message.id, "delete")
        await _wait_until(
            pilot,
            lambda: getattr(console._last_console_action, "visible_copy", None)
            == "Delete this message?",
            lambda: f"Delete never armed: {console._last_console_action!r}",
        )

        assert store.messages_for_session(session.id) == [message]
        assert console._last_console_action.action_id == "delete"
        assert console._last_console_action.visible_copy == "Delete this message?"

        # TASK-33628.2: the armed row itself carries the confirm control.
        confirm = f"#console-message-action-delete-confirm-{message.id}"
        await _wait_for_selector(console, pilot, confirm)
        console.query_one(confirm, Button).press()
        # The delete saves off the UI loop; leaving the app first drops it.
        await _wait_until(
            pilot,
            lambda: store.messages_for_session(session.id) == [],
            lambda: "the confirmed delete never landed",
        )
        # Let the delete's repaint finish before the app shuts down: a sync
        # still mounting the empty state when shutdown starts mounts it dead,
        # and the confirmation's re-plan then mounts a second one
        # (DuplicateIds at exit, TASK-47790).
        await _wait_until(
            pilot,
            lambda: bool(console.query("#console-transcript-empty-state"))
            and transcript._delete_scope is None
            and not console._console_sync_in_progress
            and not console._console_sync_requested,
            lambda: f"the delete's repaint never settled: "
            f"{console.console_pending_startup_work()}",
        )
        await pilot.pause()

    assert store.messages_for_session(session.id) == []
    assert console._last_console_action.action_id == "delete"
    assert (
        console._last_console_action.visible_copy == "Deleted message from transcript."
    )


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_console_original_attempt_delete_clears_parent_and_descendant_previews():
    app = _build_test_app()
    host = ConsoleHarness(app)

    async with host.run_test(size=(200, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        controller = console._ensure_console_chat_controller()
        store = controller.store
        session = store.ensure_session()
        parent = store.append_message(
            session.id,
            role=ConsoleMessageRole.ASSISTANT,
            content="Parent repaired [S1]",
        )
        descendant = store.append_message(
            session.id,
            role=ConsoleMessageRole.ASSISTANT,
            content="Descendant repaired [S1]",
        )
        for message, original in (
            (parent, "Parent original"),
            (descendant, "Descendant original"),
        ):
            store.set_citation_presentation(
                message.id,
                ConsoleCitationPresentation(
                    phase=ConsoleCitationPhase.SELECTED,
                    notice_code=ConsoleCitationNoticeCode.REPAIRED,
                ),
            )
            controller._remember_original_attempt(message.id, original)
            console._console_original_attempt_previews[message.id] = original
        await console._sync_native_console_chat_ui()

        transcript = console.query_one("#console-native-transcript", ConsoleTranscript)
        await _select_when_ingested(pilot, transcript, parent.id)
        await console._sync_native_console_chat_ui()
        await _choose_message_more_action(console, pilot, parent.id, "delete")
        await pilot.pause()
        confirm = f"#console-message-action-delete-confirm-{parent.id}"
        await _wait_for_selector(console, pilot, confirm)
        console.query_one(confirm, Button).press()
        await pilot.pause()
        # PR #2941 review: the previews are in-memory only, so they are kept
        # while Undo is on offer and cleared once Done makes the delete final.
        # The receipt is pushed once the delete saves; host.screen read at
        # the call would still be the Console.
        receipt = await _wait_for_modal(host, pilot, "#console-delete-receipt-done")
        receipt.query_one("#console-delete-receipt-done", Button).press()
        await _wait_until(
            pilot,
            lambda: not controller._original_attempts
            and not console._console_original_attempt_previews,
            lambda: f"Done kept the previews: {controller._original_attempts!r}",
        )

        assert controller._original_attempts == {}
        assert console._console_original_attempt_previews == {}
        with pytest.raises(KeyError):
            store.get_message(parent.id)
        with pytest.raises(KeyError):
            store.get_message(descendant.id)


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_more_delete_on_a_stale_arm_re_arms_instead_of_deleting(monkeypatch):
    """Only the armed row's Confirm deletes; More > Delete always (re-)arms.

    The controller's arm is cleared only when a control-bar sync runs while
    the selection is elsewhere. With that sync deferred for the whole away
    and back (a refused config projection, a maintenance pause), the arm
    survived, and More > Delete on the returned row deleted the message and
    every later one without asking (review r2).
    """
    import tldw_chatbook.UI.Console_Modules.config_sync as config_sync

    app = _build_test_app()
    host = ConsoleHarness(app)

    async with host.run_test(size=(200, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        first = store.append_message(
            session.id, role=ConsoleMessageRole.ASSISTANT, content="first answer"
        )
        second = store.append_message(
            session.id, role=ConsoleMessageRole.ASSISTANT, content="second answer"
        )
        await console._sync_native_console_chat_ui()
        transcript = console.query_one("#console-native-transcript", ConsoleTranscript)
        await _select_when_ingested(pilot, transcript, second.id)
        await _select_when_ingested(pilot, transcript, first.id)
        await console._sync_native_console_chat_ui()
        await _choose_message_more_action(console, pilot, first.id, "delete")
        await _wait_until(
            pilot,
            lambda: console._pending_console_delete_message_id == first.id,
            lambda: "Delete never armed",
        )

        def refused(screen, _sync):  # a refused checked projection: deferred
            screen._request_console_control_bar_sync(delayed=True)
            return False

        with monkeypatch.context() as deferred:
            deferred.setattr(config_sync, "run_console_presentation_sync", refused)
            await _select_when_ingested(pilot, transcript, second.id)
            await pilot.pause(0.1)
            await _select_when_ingested(pilot, transcript, first.id)
        await console._sync_native_console_chat_ui()
        await _choose_message_more_action(console, pilot, first.id, "delete")
        await _wait_until(
            pilot,
            lambda: console._pending_console_delete_message_id == first.id
            and bool(console.query(f"#console-message-action-delete-confirm-{first.id}")),
            lambda: f"Delete did not re-arm: {console._last_console_action}",
        )

        assert [message.id for message in store.messages_for_session(session.id)] == [
            first.id,
            second.id,
        ]


@pytest.mark.asyncio
async def test_console_delete_confirmation_resets_when_selection_changes():
    app = _build_test_app()
    host = ConsoleHarness(app)

    # TASK-1: widened for the same reason as the other two tests above --
    # ConsoleHarness's missing CSS bundle (not a CSS bug) forces the row's
    # now-9 buttons to Textual's default min-width of 16, no longer fitting
    # inside 160 cols.
    async with host.run_test(size=(200, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        first_message = store.append_message(
            session.id,
            role=ConsoleMessageRole.ASSISTANT,
            content="first answer",
        )
        second_message = store.append_message(
            session.id,
            role=ConsoleMessageRole.ASSISTANT,
            content="second answer",
        )
        await console._sync_native_console_chat_ui()

        transcript = console.query_one("#console-native-transcript", ConsoleTranscript)
        await _select_when_ingested(pilot, transcript, first_message.id)
        await console._sync_native_console_chat_ui()
        await _choose_message_more_action(console, pilot, first_message.id, "delete")
        await _wait_until(
            pilot,
            lambda: getattr(console._last_console_action, "visible_copy", None)
            == "Delete this message and 1 later message?",
            lambda: f"Delete never armed: {console._last_console_action!r}",
        )
        assert console._last_console_action.visible_copy == (
            "Delete this message and 1 later message?"
        )

        await _select_when_ingested(pilot, transcript, second_message.id)
        await pilot.pause()
        await _select_when_ingested(pilot, transcript, first_message.id)
        await console._sync_native_console_chat_ui()
        await _choose_message_more_action(console, pilot, first_message.id, "delete")
        await pilot.pause()

    assert [message.id for message in store.messages_for_session(session.id)] == [
        first_message.id,
        second_message.id,
    ]
    assert console._last_console_action.action_id == "delete"
    assert console._last_console_action.visible_copy == (
        "Delete this message and 1 later message?"
    )


@pytest.mark.asyncio
async def test_console_selected_message_edit_action_opens_modal_and_saves_content():
    app = _build_test_app()
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        message = store.append_message(
            session.id,
            role=ConsoleMessageRole.ASSISTANT,
            content="answer",
        )
        controller = console._ensure_console_chat_controller()
        store.set_citation_presentation(
            message.id,
            ConsoleCitationPresentation(
                phase=ConsoleCitationPhase.SELECTED,
                notice_code=ConsoleCitationNoticeCode.REPAIRED,
            ),
        )
        controller._remember_original_attempt(message.id, "original answer")
        console._console_original_attempt_previews[message.id] = "original answer"
        assert controller.original_attempt_for_message(message.id) == "original answer"
        await console._sync_native_console_chat_ui()

        transcript = console.query_one("#console-native-transcript", ConsoleTranscript)
        await _select_when_ingested(pilot, transcript, message.id)
        await console._sync_native_console_chat_ui()
        await _wait_for_selector(
            console, pilot, f"#console-message-action-edit-{message.id}"
        )

        await pilot.click(f"#console-message-action-edit-{message.id}")
        await _wait_for_modal(host, pilot, "#console-edit-message-modal")
        edit_modal = host.screen_stack[-1]
        assert "Editing existing transcript message" in _static_plain_text(
            edit_modal.query_one("#console-edit-message-context", Static)
        )

        editor = edit_modal.query_one("#console-edit-message-body", TextArea)
        assert editor.text == "answer"
        editor.text = "edited answer"
        await pilot.click("#console-edit-message-save")
        await _wait_until(
            pilot,
            lambda: store.get_message(message.id).content == "edited answer",
            lambda: f"Save never applied: {store.get_message(message.id).content!r}",
        )

    assert store.get_message(message.id).content == "edited answer"
    assert controller.original_attempt_for_message(message.id) is None
    assert message.id not in console._console_original_attempt_previews
    assert console._last_console_action.action_id == "edit"
    assert console._last_console_action.visible_copy == "Edited message."


@pytest.mark.asyncio
async def test_console_edit_resend_clears_replaced_descendant_original_attempt():
    app = _build_console_send_test_app()
    app.chat_api_provider_value = "llama_cpp"
    app.chat_api_model_value = "test-model"
    app.console_provider_gateway_factory = lambda: CapturingGateway(
        chunks=("new", " reply")
    )
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        await _select_llamacpp_console(console)
        controller = console._ensure_console_chat_controller()
        store = controller.store
        session = store.ensure_session()
        user_message = store.append_message(
            session.id,
            role=ConsoleMessageRole.USER,
            content="original question",
        )
        replaced_assistant = store.append_message(
            session.id,
            role=ConsoleMessageRole.ASSISTANT,
            content="repaired answer [S1]",
        )
        store.set_citation_presentation(
            replaced_assistant.id,
            ConsoleCitationPresentation(
                phase=ConsoleCitationPhase.SELECTED,
                notice_code=ConsoleCitationNoticeCode.REPAIRED,
            ),
        )
        controller._remember_original_attempt(
            replaced_assistant.id,
            "original answer",
        )
        console._console_original_attempt_previews[replaced_assistant.id] = (
            "original answer"
        )
        assert (
            controller.original_attempt_for_message(replaced_assistant.id)
            == "original answer"
        )
        await console._sync_native_console_chat_ui()

        transcript = console.query_one("#console-native-transcript", ConsoleTranscript)
        await _select_when_ingested(pilot, transcript, user_message.id)
        await console._sync_native_console_chat_ui()
        await _wait_for_selector(
            console,
            pilot,
            f"#console-message-action-edit-{user_message.id}",
        )
        await pilot.click(f"#console-message-action-edit-{user_message.id}")
        await _wait_for_selector(
            host.screen_stack[-1],
            pilot,
            "#console-edit-message-modal",
        )
        edit_modal = host.screen_stack[-1]
        edit_modal.query_one(
            "#console-edit-message-body", TextArea
        ).text = "edited question"
        await pilot.click("#console-edit-message-resend")
        await _wait_for_text(console, pilot, "new reply")

        assert controller.original_attempt_for_message(replaced_assistant.id) is None
        assert replaced_assistant.id not in console._console_original_attempt_previews
        assert replaced_assistant.id not in store.active_path_message_ids(session.id)


@pytest.mark.asyncio
async def test_console_selected_message_edit_action_cancel_preserves_content():
    app = _build_test_app()
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        message = store.append_message(
            session.id,
            role=ConsoleMessageRole.ASSISTANT,
            content="answer",
        )
        await console._sync_native_console_chat_ui()

        transcript = console.query_one("#console-native-transcript", ConsoleTranscript)
        await _select_when_ingested(pilot, transcript, message.id)
        await console._sync_native_console_chat_ui()
        await _wait_for_selector(
            console, pilot, f"#console-message-action-edit-{message.id}"
        )

        await pilot.click(f"#console-message-action-edit-{message.id}")
        await _wait_for_modal(host, pilot, "#console-edit-message-modal")
        edit_modal = host.screen_stack[-1]
        editor = edit_modal.query_one("#console-edit-message-body", TextArea)
        editor.text = "discard this"
        await pilot.click("#console-edit-message-cancel")
        # Cancel answers the modal's callback once the modal has closed.
        await _wait_until(
            pilot,
            lambda: host.screen_stack[-1] is console,
            lambda: f"the edit modal stayed open: {host.screen_stack[-1]!r}",
        )
        await pilot.pause()

    assert store.get_message(message.id).content == "answer"


@pytest.mark.asyncio
async def test_console_selected_message_edit_action_blank_save_stays_open_with_error():
    app = _build_test_app()
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        message = store.append_message(
            session.id,
            role=ConsoleMessageRole.ASSISTANT,
            content="answer",
        )
        await console._sync_native_console_chat_ui()

        transcript = console.query_one("#console-native-transcript", ConsoleTranscript)
        await _select_when_ingested(pilot, transcript, message.id)
        await console._sync_native_console_chat_ui()
        await _wait_for_selector(
            console, pilot, f"#console-message-action-edit-{message.id}"
        )

        await pilot.click(f"#console-message-action-edit-{message.id}")
        await _wait_for_modal(host, pilot, "#console-edit-message-modal")
        edit_modal = host.screen_stack[-1]
        editor = edit_modal.query_one("#console-edit-message-body", TextArea)
        editor.text = "   "
        await pilot.click("#console-edit-message-save")
        await _wait_for_selector(edit_modal, pilot, "#console-edit-message-error")

        assert (
            "cannot be blank"
            in _static_plain_text(
                edit_modal.query_one("#console-edit-message-error", Static)
            ).lower()
        )
        assert store.get_message(message.id).content == "answer"


@pytest.mark.asyncio
async def test_console_sync_skips_transcript_refresh_when_messages_unchanged(
    monkeypatch,
):
    app = _build_test_app()
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        store = console._ensure_console_chat_store()
        session = store.ensure_session()

        transcript = console.query_one("#console-native-transcript", ConsoleTranscript)
        original_refresh = transcript.refresh_messages
        refresh_calls = 0

        async def counted_refresh():
            nonlocal refresh_calls
            refresh_calls += 1
            await original_refresh()

        # Count before the message lands: a tick that paints it first would
        # leave nothing for the awaited sync to refresh (TASK-34958's gate).
        monkeypatch.setattr(transcript, "refresh_messages", counted_refresh)
        message = store.append_message(
            session.id,
            role=ConsoleMessageRole.ASSISTANT,
            content="answer",
        )

        await console._sync_native_console_chat_ui()
        # A pass already in flight serves the awaited sync, so its refresh
        # can land after the call returns; then let syncing go quiet.
        await _wait_until(
            pilot,
            lambda: refresh_calls >= 1
            and not console._console_sync_in_progress
            and not console._console_sync_requested,
            lambda: f"refresh_calls={refresh_calls}",
        )
        baseline_refresh_calls = refresh_calls
        assert baseline_refresh_calls >= 1

        def sync_quiet() -> bool:
            return not (
                console._console_sync_in_progress or console._console_sync_requested
            )

        # Each count is read once syncing is quiet: a sync that returned early
        # would otherwise make the "no refresh" check pass vacuously.
        await console._sync_native_console_chat_ui()
        await _wait_until(pilot, sync_quiet, lambda: "syncing never went quiet")
        assert refresh_calls == baseline_refresh_calls

        store.add_variant(message.id, "updated answer")
        await console._sync_native_console_chat_ui()
        await _wait_until(
            pilot,
            lambda: refresh_calls > baseline_refresh_calls and sync_quiet(),
            lambda: f"refresh_calls={refresh_calls}",
        )
        assert refresh_calls == baseline_refresh_calls + 1


@pytest.mark.asyncio
async def test_console_sync_reconciles_hydrated_fork_eligibility():
    """A Fork disabled while its source changes comes back once it settles.

    Eligibility is store-owned now; the sync reads the store, not the
    screen resolver this test once patched, so the change goes through a
    real fork-source transition (as retrieval-scope persistence uses).
    """
    app = _build_test_app()
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        message = store.append_message(
            session.id,
            role=ConsoleMessageRole.ASSISTANT,
            content="answer",
        )
        await console._sync_native_console_chat_ui()

        transcript = console.query_one(ConsoleTranscript)
        selector = f"#console-message-action-fork-{message.id}"
        with store.fork_source_transition(session.id):
            await _select_when_ingested(pilot, transcript, message.id)
            await console._sync_native_console_chat_ui()
            await _wait_until(
                pilot,
                lambda: bool(console.query(selector))
                and console.query_one(selector, Button).disabled,
                lambda: "Fork never painted disabled during the transition",
            )
            fork = console.query_one(selector, Button)
            assert fork.disabled
            assert fork.tooltip == (
                "Console fork source is changing; retry after the update finishes."
            )

        await console._sync_native_console_chat_ui()
        await _wait_until(
            pilot,
            lambda: not console.query_one(selector, Button).disabled,
            lambda: "Fork never re-enabled after the transition",
        )

        assert not console.query_one(selector, Button).disabled


@pytest.mark.asyncio
async def test_console_selected_message_save_as_action_opens_modal():
    app = _build_test_app()
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        message = store.append_message(
            session.id,
            role=ConsoleMessageRole.ASSISTANT,
            content="answer",
        )
        await console._sync_native_console_chat_ui()

        transcript = console.query_one("#console-native-transcript", ConsoleTranscript)
        await _select_when_ingested(pilot, transcript, message.id)
        await console._sync_native_console_chat_ui()
        await _wait_for_selector(
            console, pilot, f"#console-message-action-more-{message.id}"
        )

        await _choose_message_more_action(console, pilot, message.id, "save-as")
        await _wait_for_modal(host, pilot, "#console-save-as-modal")

    assert console._last_console_action.action_id == "save-as"


@pytest.mark.asyncio
async def test_capture_note_action_saves_the_answer_and_its_receipt_opens_it():
    """task-32146: More… ▸ Capture as note writes the note with its
    provenance, and the receipt's Open note deep-links Library ▸ Notes at
    that exact note (the same nav-context contract Home's resume uses)."""
    from tldw_chatbook.Constants import LIBRARY_NAV_CONTEXT_NOTE_ID, TAB_LIBRARY
    from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen

    app = _build_test_app()
    app.notes_user_id = "notes-owner-1"
    save_note = AsyncMock(return_value={"id": "note-1", "version": 1})
    app.notes_scope_service = SimpleNamespace(save_note=save_note)
    app.post_message = Mock()
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        session.persisted_conversation_id = "conv-7"
        message = store.append_message(
            session.id,
            role=ConsoleMessageRole.ASSISTANT,
            content="Run workers for slow work.\n\nThen stream the result.",
        )
        await console._sync_native_console_chat_ui()

        transcript = console.query_one("#console-native-transcript", ConsoleTranscript)
        await _select_when_ingested(pilot, transcript, message.id)
        await console._sync_native_console_chat_ui()
        await _wait_for_selector(
            console, pilot, f"#console-message-action-more-{message.id}"
        )

        await _choose_message_more_action(console, pilot, message.id, "capture-note")
        await _wait_for_modal(host, pilot, "#confirmation-dialog")

        assert save_note.await_count == 1
        call = save_note.await_args.kwargs
        assert call["title"] == "Run workers for slow work."
        assert call["content"] == (
            "Run workers for slow work.\n\nThen stream the result."
        )
        assert call["keywords"] == [
            "console",
            "conversation:conv-7",
            f"message:{message.id}",
        ]
        assert call["user_id"] == "notes-owner-1"

        await pilot.click("#confirm-button")
        await pilot.pause()

    navigations = [
        call.args[0]
        for call in app.post_message.call_args_list
        if call.args and isinstance(call.args[0], NavigateToScreen)
    ]
    assert len(navigations) == 1
    assert navigations[0].screen_name == TAB_LIBRARY
    assert navigations[0].screen_context == {LIBRARY_NAV_CONTEXT_NOTE_ID: "note-1"}


@pytest.mark.asyncio
async def test_console_save_as_modal_offers_all_wired_destinations():
    app = _build_test_app()
    _install_console_save_service_fakes(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        _message, save_as_modal = await _open_save_as_modal_for_message(
            host, pilot, console, ConsoleMessageRole.ASSISTANT, "answer"
        )

        assert "Saving selected Assistant message" in _static_plain_text(
            save_as_modal.query_one("#console-save-as-context", Static)
        )
        assert "answer" in _static_plain_text(
            save_as_modal.query_one("#console-save-as-excerpt", Static)
        )
        for destination in ("chatbook", "note", "media", "prompt"):
            assert save_as_modal.query(f"#console-save-as-destination-{destination}")
        modal_text = _visible_text(save_as_modal)
        assert "WIP" not in modal_text
        assert "unavailable" not in modal_text
        assert "No Save as destinations are wired" not in modal_text


@pytest.mark.asyncio
async def test_console_save_as_modal_gates_chatbook_for_user_messages_with_honest_reason():
    app = _build_test_app()
    _install_console_save_service_fakes(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        _message, save_as_modal = await _open_save_as_modal_for_message(
            host, pilot, console, ConsoleMessageRole.USER, "question"
        )

        for destination in ("note", "media", "prompt"):
            assert save_as_modal.query(f"#console-save-as-destination-{destination}")
        assert not save_as_modal.query("#console-save-as-destination-chatbook")
        gated_copy = _static_plain_text(
            save_as_modal.query_one("#console-save-as-unavailable-chatbook", Static)
        )
        assert (
            "Only assistant responses can be saved as Chatbook artifacts." in gated_copy
        )
        assert "WIP" not in gated_copy
        assert "No Save as destinations are wired" not in _visible_text(save_as_modal)


def test_console_save_as_destinations_gate_on_runtime_services_and_role():
    app = _build_test_app()
    screen = ChatScreen(app)
    _install_console_save_service_fakes(app)
    assistant = SimpleNamespace(role=ConsoleMessageRole.ASSISTANT, content="answer")
    user = SimpleNamespace(role=ConsoleMessageRole.USER, content="question")

    wired = screen._console_save_as_destinations(assistant)
    assert [d.label for d in wired] == ["Chatbook", "Note", "Media", "Prompt"]
    assert all(d.available for d in wired)

    gated = screen._console_save_as_destinations(user)
    chatbook = next(d for d in gated if d.label == "Chatbook")
    assert chatbook.available is False
    assert (
        chatbook.reason
        == "Only assistant responses can be saved as Chatbook artifacts."
    )
    assert [d.label for d in gated if d.available] == ["Note", "Media", "Prompt"]

    app.notes_scope_service = None
    app.media_db = None
    app.prompts_db = None
    app.local_chatbook_service = None
    dark = screen._console_save_as_destinations(assistant)
    assert all(d.available is False for d in dark)
    reasons = {d.label: d.reason for d in dark}
    assert reasons["Note"] == "Notes service is not ready in this session."
    assert reasons["Media"] == "Media library is not ready in this session."
    assert reasons["Prompt"] == "Prompts service is not ready in this session."
    assert (
        reasons["Chatbook"]
        == "Chatbook artifacts service is not ready in this session."
    )
    assert all("WIP" not in reason for reason in reasons.values())


def test_console_save_as_destinations_are_blocked_in_a_temporary_chat():
    """A temporary chat blocks every Save as... destination, regardless of
    service readiness -- the write itself is the problem, not the wiring.

    The control: the same screen with the same services wired, but a
    non-ephemeral session, returns the pre-existing availability.
    """
    from tldw_chatbook.Chat.console_ephemeral import blocked_reason

    app = _build_test_app()
    screen = ChatScreen(app)
    _install_console_save_service_fakes(app)
    assistant = SimpleNamespace(role=ConsoleMessageRole.ASSISTANT, content="answer")

    screen._console_active_session_is_ephemeral = lambda: True
    blocked = screen._console_save_as_destinations(assistant)
    assert all(d.available is False for d in blocked)
    reasons = {d.label: d.reason for d in blocked}
    assert reasons["Note"] == blocked_reason("save-as-note", ephemeral=True)
    assert reasons["Media"] == blocked_reason("save-as-media", ephemeral=True)
    assert reasons["Prompt"] == blocked_reason("save-as-prompt", ephemeral=True)
    assert reasons["Chatbook"] == blocked_reason("save-as-chatbook", ephemeral=True)

    screen._console_active_session_is_ephemeral = lambda: False
    wired = screen._console_save_as_destinations(assistant)
    assert [d.label for d in wired] == ["Chatbook", "Note", "Media", "Prompt"]
    assert all(d.available for d in wired)


def test_console_save_as_destinations_never_show_a_literal_none_reason():
    """F4 (task-9 review): `blocked_reason` returns `str | None`, but the
    reasons dict is typed `dict[str, str]` -- a future registry-key drift
    (a "save-as-<label>" id renamed/removed) must fall back to a real
    sentence, not silently surface the literal string "None"."""
    app = _build_test_app()
    screen = ChatScreen(app)
    _install_console_save_service_fakes(app)
    assistant = SimpleNamespace(role=ConsoleMessageRole.ASSISTANT, content="answer")
    screen._console_active_session_is_ephemeral = lambda: True

    with patch.object(message_module, "blocked_reason", lambda *a, **k: None):
        destinations = screen._console_save_as_destinations(assistant)

    reasons = {d.label: d.reason for d in destinations}
    assert all(
        reason == "Not available in a temporary chat." for reason in reasons.values()
    )
    assert all("None" not in reason for reason in reasons.values())


def test_console_save_as_labels_are_all_registered_in_the_ephemeral_gate():
    """F3 (final-review): a genuinely enumerative check on the registry.

    The three tests in ``Tests/Chat/test_console_ephemeral.py`` that touch
    ``EPHEMERAL_BLOCKED_ACTIONS`` all iterate the registry's OWN keys, so
    none of them can detect an artifact-producing action missing FROM the
    registry -- exactly the failure mode the module docstring claims they
    guard against. This test derives its expected action ids from the REAL
    runtime call site instead: ``_console_save_as_destinations`` builds
    each save-as action id as ``f"save-as-{label.lower()}"`` from its own
    ``("Chatbook", "Note", "Media", "Prompt")`` label list (the one
    dynamically-constructed id family in the whole registry, and the one
    the F4/task-9 review comment right above that call site already flags
    as the most likely to drift). A spy on ``blocked_reason`` records every
    action id that call path actually asks the registry about; if a future
    label is added there without a matching registry row, this fails on
    that id specifically -- unlike the own-keys tests, which would stay
    green.
    """
    from tldw_chatbook.Chat.console_ephemeral import (
        EPHEMERAL_BLOCKED_ACTIONS,
        blocked_reason as real_blocked_reason,
    )

    app = _build_test_app()
    screen = ChatScreen(app)
    _install_console_save_service_fakes(app)
    assistant = SimpleNamespace(role=ConsoleMessageRole.ASSISTANT, content="answer")
    screen._console_active_session_is_ephemeral = lambda: True

    requested_action_ids: list[str] = []

    def spy(action_id, *, ephemeral):
        requested_action_ids.append(action_id)
        return real_blocked_reason(action_id, ephemeral=ephemeral)

    with patch.object(message_module, "blocked_reason", spy):
        destinations = screen._console_save_as_destinations(assistant)

    assert requested_action_ids, (
        "the ephemeral Save-as path never asked the registry anything -- "
        "this test would not catch a missing entry"
    )
    for action_id in requested_action_ids:
        assert action_id in EPHEMERAL_BLOCKED_ACTIONS, (
            f"{action_id!r} is exercised by the real Save-as destinations "
            "path but has no entry in EPHEMERAL_BLOCKED_ACTIONS -- it would "
            "silently fall back to the generic 'Not available in a "
            "temporary chat.' sentence instead of naming the artifact it "
            "writes"
        )
    # The real per-artifact sentences came back, never the generic
    # fallback that masks exactly this kind of registry gap (see
    # test_console_save_as_destinations_never_show_a_literal_none_reason
    # above for the fallback's own contract).
    reasons = {d.label: d.reason for d in destinations}
    assert "Not available in a temporary chat." not in reasons.values()


@pytest.mark.asyncio
async def test_console_selected_message_save_as_note_creates_note_from_message():
    app = _build_test_app()
    app.notes_scope_service = SimpleNamespace(
        save_note=AsyncMock(
            return_value={
                "id": "note-1",
                "title": "Console message",
                "content": "answer",
            }
        )
    )
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        message, _modal = await _open_save_as_modal_for_message(
            host, pilot, console, ConsoleMessageRole.ASSISTANT, "answer"
        )
        await _wait_for_selector(
            host.screen_stack[-1], pilot, "#console-save-as-destination-note"
        )
        await pilot.click("#console-save-as-destination-note")
        await pilot.pause()

    app.notes_scope_service.save_note.assert_awaited_once()
    kwargs = app.notes_scope_service.save_note.await_args.kwargs
    # Title carries the conversation title plus a short UTC date, e.g.
    # "Console message — Chat 1 (2026-07-11)" (UAT: no more generic titles).
    assert kwargs["title"].startswith("Console message — Chat 1 (")
    assert kwargs["title"].endswith(")")
    assert len(kwargs["title"]) <= 80
    assert kwargs["scope"] == "local_note"
    assert kwargs["content"] == "answer"
    assert kwargs["note_id"] is None
    assert kwargs["version"] is None
    assert kwargs["user_id"] == "default_user"
    assert kwargs["workspace_id"] is None
    assert kwargs["keywords"] == ["console"]
    assert console._last_console_action.action_id == "save-as-note"
    assert console._last_console_action.visible_copy == "Saved message as Note."


@pytest.mark.asyncio
async def test_console_selected_message_save_as_media_adds_plaintext_media():
    app = _build_test_app()
    _install_console_save_service_fakes(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        message, _modal = await _open_save_as_modal_for_message(
            host, pilot, console, ConsoleMessageRole.ASSISTANT, "answer"
        )
        await _wait_for_selector(
            host.screen_stack[-1], pilot, "#console-save-as-destination-media"
        )
        await pilot.click("#console-save-as-destination-media")
        await pilot.pause()

    add_media = app.media_db.add_media_with_keywords
    add_media.assert_called_once()
    kwargs = add_media.call_args.kwargs
    assert kwargs["media_type"] == "plaintext"
    assert kwargs["content"] == "answer"
    assert kwargs["keywords"] == ["console"]
    assert kwargs["title"].startswith("Console assistant message — Chat 1 (")
    assert len(kwargs["title"]) <= 80
    assert console._last_console_action.action_id == "save-as-media"
    assert console._last_console_action.visible_copy == "Saved message as Media."


@pytest.mark.asyncio
async def test_console_selected_message_save_as_prompt_persists_prompt():
    app = _build_test_app()
    _install_console_save_service_fakes(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        message, _modal = await _open_save_as_modal_for_message(
            host, pilot, console, ConsoleMessageRole.ASSISTANT, "answer"
        )
        await _wait_for_selector(
            host.screen_stack[-1], pilot, "#console-save-as-destination-prompt"
        )
        await pilot.click("#console-save-as-destination-prompt")
        await pilot.pause()

    add_prompt = app.prompts_db.add_prompt
    add_prompt.assert_called_once()
    kwargs = add_prompt.call_args.kwargs
    assert kwargs["name"].startswith("Console message — Chat 1 (")
    assert kwargs["system_prompt"] == "answer"
    assert kwargs["author"] == "Console"
    assert kwargs["keywords"] == ["console"]
    assert kwargs["overwrite"] is False
    assert "Chat 1" in kwargs["details"]
    assert console._last_console_action.action_id == "save-as-prompt"
    assert console._last_console_action.visible_copy == "Saved message as Prompt."


@pytest.mark.asyncio
async def test_console_save_as_prompt_retries_with_suffix_on_name_conflict():
    from tldw_chatbook.DB.Prompts_DB import ConflictError as PromptsConflictError

    app = _build_test_app()
    _install_console_save_service_fakes(app)
    calls = []

    def add_prompt(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise PromptsConflictError("Prompt already exists.")
        return (9, "prompt-uuid-9", "added")

    app.prompts_db = SimpleNamespace(add_prompt=add_prompt)
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        _message, _modal = await _open_save_as_modal_for_message(
            host, pilot, console, ConsoleMessageRole.ASSISTANT, "answer"
        )
        await _wait_for_selector(
            host.screen_stack[-1], pilot, "#console-save-as-destination-prompt"
        )
        await pilot.click("#console-save-as-destination-prompt")
        await _wait_until(
            pilot,
            lambda: len(calls) == 2
            and getattr(console._last_console_action, "action_id", None)
            == "save-as-prompt",
            lambda: f"the prompt save never finished: {len(calls)} call(s)",
        )

    assert len(calls) == 2
    assert calls[1]["name"] == f"{calls[0]['name']} (2)"
    assert console._last_console_action.action_id == "save-as-prompt"


@pytest.mark.asyncio
async def test_console_selected_message_save_as_chatbook_registers_console_artifact():
    app = _build_test_app()
    _install_console_save_service_fakes(app)
    owner_request = object()
    app.citation_artifact_ownership_coordinator = SimpleNamespace(
        reconcile_pending=Mock()
    )
    host = ConsoleHarness(app)

    with patch(
        "tldw_chatbook.UI.Console_Modules.message.resolve_console_artifact_owner_request",
        return_value=owner_request,
    ):
        async with host.run_test(size=(160, 48)) as pilot:
            console = host.screen_stack[-1]
            await _wait_for_selector(console, pilot, "#console-native-transcript")
            message, _modal = await _open_save_as_modal_for_message(
                host, pilot, console, ConsoleMessageRole.ASSISTANT, "answer"
            )
            await _wait_for_selector(
                host.screen_stack[-1], pilot, "#console-save-as-destination-chatbook"
            )
            await pilot.click("#console-save-as-destination-chatbook")
            await pilot.pause()

    create_chatbook = app.local_chatbook_service.create_chatbook
    create_chatbook.assert_awaited_once()
    kwargs = create_chatbook.await_args.kwargs
    assert kwargs["name"].startswith("Console message — Chat 1 (")
    assert kwargs["tags"] == ["console", "artifact"]
    metadata = kwargs["metadata"]
    assert metadata["artifact_source"] == "console"
    assert metadata["artifact_kind"] == "assistant-response"
    assert metadata["content"] == "answer"
    assert metadata["message_id"] == message.id
    assert kwargs["provenance_owner_request"] is owner_request
    app.citation_artifact_ownership_coordinator.reconcile_pending.assert_called_once_with(
        limit=1
    )
    assert console._last_console_action.action_id == "save-as-chatbook"
    assert (
        console._last_console_action.visible_copy
        == "Saved message as Chatbook artifact."
    )


@pytest.mark.asyncio
async def test_console_save_as_media_failure_notifies_without_crashing():
    app = _build_test_app()
    _install_console_save_service_fakes(app)
    app.media_db = SimpleNamespace(
        add_media_with_keywords=exploding_double(
            RuntimeError("disk full"),
            reason="the failing media write must actually be attempted",
            awaitable=False,
        )
    )
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        notifications = []
        app.notify = lambda *args, **kwargs: notifications.append((args, kwargs))
        message, _modal = await _open_save_as_modal_for_message(
            host, pilot, console, ConsoleMessageRole.ASSISTANT, "answer"
        )
        await _wait_for_selector(
            host.screen_stack[-1], pilot, "#console-save-as-destination-media"
        )
        await pilot.click("#console-save-as-destination-media")
        await _wait_until(
            pilot,
            lambda: any(
                args and "Save as Media failed" in str(args[0])
                for args, _kwargs in notifications
            ),
            lambda: f"no failure notice: {notifications!r}",
        )

        # Screen stays alive and responsive after the failed save.
        assert console.query("#console-native-transcript")

    failure_messages = [
        args[0]
        for args, kwargs in notifications
        if args and "Save as Media failed" in str(args[0])
    ]
    assert failure_messages
    assert "disk full" in failure_messages[0]
    assert console._last_console_action.action_id == "save-as"


@pytest.mark.asyncio
async def test_console_continue_action_streams_new_message_from_selected_turn():
    app = _build_console_send_test_app()
    app.chat_api_provider_value = "llama_cpp"
    app.chat_api_model_value = "test-model"
    app.console_provider_gateway_factory = lambda: CapturingGateway(
        chunks=("hel", "lo")
    )
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        await _select_llamacpp_console(console)
        store = console._ensure_console_chat_store()
        session = store.ensure_session(title="Chat 1")
        # ADR-286: a saved chat dispatches only from saved rows (the mix-in
        # attempt is written against them), so seed them the way a sent turn is.
        store.append_message(
            session.id,
            role=ConsoleMessageRole.USER,
            content="prompt",
            persist=True,
        )
        source = store.append_message(
            session.id,
            role=ConsoleMessageRole.ASSISTANT,
            content="seed",
            persist=True,
        )
        await console._sync_native_console_chat_ui()

        transcript = console.query_one("#console-native-transcript", ConsoleTranscript)
        await _select_when_ingested(pilot, transcript, source.id)
        await console._sync_native_console_chat_ui()
        await _wait_for_selector(
            console, pilot, f"#console-message-action-continue-{source.id}",
            timeout=_UI_STEP_TIMEOUT,
        )

        await pilot.click(f"#console-message-action-continue-{source.id}")
        await _wait_for_text(console, pilot, "hello")

        messages = store.messages_for_session(session.id)
        assert messages[-1].role is ConsoleMessageRole.ASSISTANT
        assert messages[-1].content == "hello"
        assert messages[-1].id != source.id
        assert transcript.selected_message_id is None
        assert not list(console.query(f"#console-message-actions-{source.id}"))


@pytest.mark.asyncio
async def test_console_regenerate_action_streams_selected_variant():
    app = _build_console_send_test_app()
    app.chat_api_provider_value = "llama_cpp"
    app.chat_api_model_value = "test-model"
    app.console_provider_gateway_factory = lambda: CapturingGateway(
        chunks=("hel", "lo")
    )
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        await _select_llamacpp_console(console)
        store = console._ensure_console_chat_store()
        session = store.ensure_session(title="Chat 1")
        # ADR-286: a saved chat dispatches only from saved rows (the mix-in
        # attempt is written against them), so seed them the way a sent turn is.
        store.append_message(
            session.id,
            role=ConsoleMessageRole.USER,
            content="prompt",
            persist=True,
        )
        source = store.append_message(
            session.id,
            role=ConsoleMessageRole.ASSISTANT,
            content="seed",
            persist=True,
        )
        controller = console._ensure_console_chat_controller()
        store.set_citation_presentation(
            source.id,
            ConsoleCitationPresentation(
                phase=ConsoleCitationPhase.SELECTED,
                notice_code=ConsoleCitationNoticeCode.REPAIRED,
            ),
        )
        controller._remember_original_attempt(source.id, "original seed")
        console._console_original_attempt_previews[source.id] = "original seed"
        assert controller.original_attempt_for_message(source.id) == "original seed"
        await console._sync_native_console_chat_ui()

        transcript = console.query_one("#console-native-transcript", ConsoleTranscript)
        await _select_when_ingested(pilot, transcript, source.id)
        await console._sync_native_console_chat_ui()
        await _wait_for_selector(
            console, pilot, f"#console-message-action-regenerate-{source.id}",
            timeout=_UI_STEP_TIMEOUT,
        )

        await pilot.click(f"#console-message-action-regenerate-{source.id}")
        await _wait_for_text(console, pilot, "hello")

        # TASK-6: regenerate forks a persisted SIBLING node and streams into
        # it, rather than replacing the anchor's content in place as an
        # in-message variant. The anchor is untouched and drops off the
        # active path; the new sibling is the active leaf and carries the
        # freshly streamed text.
        unchanged_source = store.get_message(source.id)
        assert unchanged_source.content == "seed"
        assert unchanged_source.variants is None
        assert source.id not in store.active_path_message_ids(session.id)

        new_leaf_id = store.active_leaf(session.id)
        assert new_leaf_id != source.id
        new_sibling = store.get_message(new_leaf_id)
        assert new_sibling.content == "hello"
        assert new_sibling.variants is None
        assert controller.original_attempt_for_message(source.id) is None
        assert source.id not in console._console_original_attempt_previews


@pytest.mark.asyncio
async def test_console_regenerate_before_skill_discovery_publishes_the_trust_it_captures():
    """TASK-47790: a regenerate captures its configuration the way a send does.

    The capture reads the skill trust service, which a mounted Console builds
    only during skill discovery. A regenerate before that failed its worker
    with RecoveryRequired('console_capture_source_not_ready'); it now builds
    the service first, as a send does (TASK-41507), and streams.
    """
    app = _build_console_send_test_app()
    app.chat_api_provider_value = "llama_cpp"
    app.chat_api_model_value = "test-model"
    app.console_provider_gateway_factory = lambda: CapturingGateway(
        chunks=("hel", "lo")
    )
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        await _select_llamacpp_console(console)
        store = console._ensure_console_chat_store()
        session = store.ensure_session(title="Chat 1")
        store.append_message(
            session.id, role=ConsoleMessageRole.USER, content="prompt", persist=True
        )
        source = store.append_message(
            session.id, role=ConsoleMessageRole.ASSISTANT, content="seed", persist=True
        )
        await console._sync_native_console_chat_ui()
        transcript = console.query_one("#console-native-transcript", ConsoleTranscript)
        await _select_when_ingested(pilot, transcript, source.id)
        await _wait_for_selector(
            console, pilot, f"#console-message-action-regenerate-{source.id}",
            timeout=_UI_STEP_TIMEOUT,
        )
        # Skill discovery has not built the trust service yet.
        scope = vars(app).get("_skills_scope_service")
        local = getattr(scope, "local_service", None) or vars(app).get(
            "_local_skills_service"
        )
        assert vars(local).get("_trust_service_factory") is not None
        vars(local)["_trust_service"] = None

        await pilot.click(f"#console-message-action-regenerate-{source.id}")
        await _wait_for_text(console, pilot, "hello")

        assert store.get_message(store.active_leaf(session.id)).content == "hello"
        assert vars(local)["_trust_service"] is not None


@pytest.mark.parametrize("action", ["continue", "retry", "resend"])
@pytest.mark.asyncio
async def test_console_replay_actions_before_skill_discovery_publish_the_trust_they_capture(
    action,
):
    """TASK-47790: Continue, Retry and Resend capture like a send, too.

    All three re-run a turn through console_turn_resend's replay, whose
    capture reads the skill trust service. Before skill discovery built it,
    each failed its worker with
    RecoveryRequired('console_capture_source_not_ready').
    """
    app = _build_console_send_test_app()
    app.chat_api_provider_value = "llama_cpp"
    app.chat_api_model_value = "test-model"
    app.console_provider_gateway_factory = lambda: CapturingGateway(
        chunks=("hel", "lo")
    )
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        await _select_llamacpp_console(console)
        store = console._ensure_console_chat_store()
        session = store.ensure_session(title="Chat 1")
        # Retry is offered on a failed reply with no persisted row (a
        # persisted one offers Regenerate): an empty reply starts pending and
        # is then marked failed. Resend is offered on a turn with no reply.
        persist = action != "retry"
        target = store.append_message(
            session.id, role=ConsoleMessageRole.USER, content="prompt", persist=persist
        )
        if action == "continue":
            target = store.append_message(
                session.id, role=ConsoleMessageRole.ASSISTANT, content="seed", persist=True
            )
        elif action == "retry":
            pending = store.append_message(
                session.id, role=ConsoleMessageRole.ASSISTANT, content=""
            )
            target = store.mark_message_failed(pending.id)
        await console._sync_native_console_chat_ui()
        transcript = console.query_one("#console-native-transcript", ConsoleTranscript)
        await _select_when_ingested(pilot, transcript, target.id)
        selector = f"#console-message-action-{action}-{target.id}"
        await _wait_for_selector(console, pilot, selector, timeout=_UI_STEP_TIMEOUT)
        # Skill discovery has not built the trust service yet.
        scope = vars(app).get("_skills_scope_service")
        local = getattr(scope, "local_service", None) or vars(app).get(
            "_local_skills_service"
        )
        assert vars(local).get("_trust_service_factory") is not None
        vars(local)["_trust_service"] = None

        await pilot.click(selector)
        await _wait_for_text(console, pilot, "hello")

        assert store.get_message(store.active_leaf(session.id)).content == "hello"
        assert vars(local)["_trust_service"] is not None


@pytest.mark.parametrize("path", ["note", "preview"])
@pytest.mark.asyncio
async def test_console_summaries_before_skill_discovery_publish_the_trust_they_capture(
    path,
):
    """TASK-47790: Summarize as note and the rewind summary capture like a send.

    ``summarize_span_as_note`` and ``preview_summarize`` (the planning that
    ``summarize_up_to``/``summarize_from`` share) capture the turn
    configuration, which reads the skill trust service. Before skill
    discovery built it, both raised
    RecoveryRequired('console_capture_source_not_ready').
    """
    from tldw_chatbook.Chat import console_provider_request_preparation
    from tldw_chatbook.Chat.console_chat_controller import ConsoleNoteDraft
    from Tests.Chat.test_console_note_span_actions import NoteSummaryGateway

    class SummaryGateway(NoteSummaryGateway, CapturingGateway):
        """A ready resolution, an auxiliary summary and real request sizing."""

        def prepare_chat_request(self, resolution, messages, **kwargs):
            return console_provider_request_preparation.prepare_chat_request(
                self, resolution, messages, **kwargs
            )

    app = _build_console_send_test_app()
    app.chat_api_provider_value = "llama_cpp"
    app.chat_api_model_value = "test-model"
    app.console_provider_gateway_factory = SummaryGateway
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        await _select_llamacpp_console(console)
        store = console._ensure_console_chat_store()
        controller = console._ensure_console_chat_controller()
        session = store.ensure_session(title="Chat 1")
        rows = [
            store.append_message(session.id, role=role, content=text, persist=True)
            for role, text in (
                (ConsoleMessageRole.USER, "first question " + "detail " * 300),
                (ConsoleMessageRole.ASSISTANT, "first answer " + "detail " * 300),
                (ConsoleMessageRole.USER, "second question"),
                (ConsoleMessageRole.ASSISTANT, "second answer"),
            )
        ]
        # Skill discovery has not built the trust service yet.
        scope = vars(app).get("_skills_scope_service")
        local = getattr(scope, "local_service", None) or vars(app).get(
            "_local_skills_service"
        )
        assert vars(local).get("_trust_service_factory") is not None
        vars(local)["_trust_service"] = None

        if path == "note":
            result = await controller.summarize_span_as_note(rows[3].id)
            assert isinstance(result, ConsoleNoteDraft), result
            assert result.content.endswith("NOTE SUMMARY")
        else:
            result = await controller.preview_summarize(rows[2].id, from_here=False)
            assert type(result).__name__ == "ManualSummaryPreview", result
        assert vars(local)["_trust_service"] is not None


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_console_rejected_regenerate_preserves_original_attempt_preview():
    app = _build_test_app()
    _configure_native_ready_console(app, model="test-model")
    app.chat_api_provider_value = "llama_cpp"
    app.chat_api_model_value = "test-model"
    app.console_provider_gateway_factory = BlockedGateway
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        await _select_llamacpp_console(console)
        controller = console._ensure_console_chat_controller()
        store = controller.store
        session = store.ensure_session(title="Chat 1")
        store.append_message(
            session.id,
            role=ConsoleMessageRole.USER,
            content="prompt",
        )
        source = store.append_message(
            session.id,
            role=ConsoleMessageRole.ASSISTANT,
            content="repaired answer [S1]",
        )
        store.set_citation_presentation(
            source.id,
            ConsoleCitationPresentation(
                phase=ConsoleCitationPhase.SELECTED,
                notice_code=ConsoleCitationNoticeCode.REPAIRED,
            ),
        )
        controller._remember_original_attempt(source.id, "original answer")
        console._console_original_attempt_previews[source.id] = "original answer"
        assert controller.original_attempt_for_message(source.id) == "original answer"
        seeded = store.get_message(source.id)
        assert seeded.citation_presentation is not None
        assert seeded.citation_presentation.original_attempt_available is True
        await console._sync_native_console_chat_ui()

        transcript = console.query_one("#console-native-transcript", ConsoleTranscript)
        await _select_when_ingested(pilot, transcript, source.id)
        await console._sync_native_console_chat_ui()
        await _wait_for_selector(
            console,
            pilot,
            f"#console-message-action-regenerate-{source.id}",
        )
        await pilot.click(f"#console-message-action-regenerate-{source.id}")
        await _wait_for_text(console, pilot, "Provider blocked")

        retained = store.get_message(source.id)
        assert controller.original_attempt_for_message(source.id) == "original answer"
        assert retained.citation_presentation is not None
        assert retained.citation_presentation.original_attempt_available is True
        assert console._console_original_attempt_previews == {
            source.id: "original answer"
        }
        assert source.id in store.active_path_message_ids(session.id)
        assert [
            message.id
            for message in store.messages_for_session(session.id)
            if message.role is ConsoleMessageRole.ASSISTANT
        ] == [source.id]


@pytest.mark.asyncio
async def test_console_sibling_swipe_buttons_navigate_between_regenerated_siblings():
    """TASK-7: `<`/`>` navigate persisted SIBLING nodes (Task 6's regenerate
    fork), not the old in-memory ``ConsoleVariantSet`` cycling this test used
    to exercise via ``store.add_variant`` -- superseded now that the gate is
    ``sibling_count``-based. Also pins the `(n/m)` counter this task adds."""
    app = _build_test_app()
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        store = console._ensure_console_chat_store()
        session = store.ensure_session(title="Chat 1")
        a1 = store.append_message(
            session.id,
            role=ConsoleMessageRole.ASSISTANT,
            content="seed",
        )
        a2 = store.create_sibling(
            a1.id, role=ConsoleMessageRole.ASSISTANT, content="updated answer"
        )
        await console._sync_native_console_chat_ui()

        transcript = console.query_one("#console-native-transcript", ConsoleTranscript)
        await _select_when_ingested(pilot, transcript, a2.id)
        await console._sync_native_console_chat_ui()
        await _wait_for_selector(
            console, pilot, f"#console-message-action-variant-previous-{a2.id}"
        )
        await _wait_for_selector(
            console, pilot, f"#console-message-action-variant-next-{a2.id}"
        )

        previous_button = console.query_one(
            f"#console-message-action-variant-previous-{a2.id}", Button
        )
        next_button = console.query_one(
            f"#console-message-action-variant-next-{a2.id}", Button
        )
        assert previous_button.disabled is False
        assert next_button.disabled is True
        row_text = _message_row_plain_text(console, a2.id)
        assert "updated answer" in row_text
        assert "(2/2)" in row_text

        await pilot.click(f"#console-message-action-variant-previous-{a2.id}")
        await _wait_for_text(console, pilot, "seed")
        row_text = _message_row_plain_text(console, a1.id)
        assert "(1/2)" in row_text
        # task-501: the selection FOLLOWS the swipe onto the landed sibling
        # (a2 dropped off the active path, which would have cleared the old
        # selection), so the action row stays available and repeated `<`/`>`
        # presses work without re-clicking the row. Other selection-clearing
        # actions ("continue" etc.) keep their existing clear-on-swap rule.
        # Re-query the transcript: a recompose may have remounted it since
        # the pre-click capture (the handoff is remount-proof; a stale widget
        # reference in the test would not be).
        await pilot.pause()
        transcript = console.query_one("#console-native-transcript", ConsoleTranscript)
        assert transcript.selected_message_id == a1.id
        await _wait_for_selector(
            console, pilot, f"#console-message-action-variant-next-{a1.id}"
        )

        # Repeated swipe with NO re-click: `>` from the still-selected a1 row
        # returns to a2 and the selection follows again.
        await pilot.click(f"#console-message-action-variant-next-{a1.id}")
        await _wait_for_text(console, pilot, "updated answer")
        await pilot.pause()
        transcript = console.query_one("#console-native-transcript", ConsoleTranscript)
        assert transcript.selected_message_id == a2.id
        await _wait_for_selector(
            console, pilot, f"#console-message-action-variant-previous-{a2.id}"
        )

        # Swipe back to the FIRST sibling (again without a re-click -- the
        # selection is sitting on a2 from the swipe above) and pin the
        # boundary disabled states on a1's action row.
        await pilot.click(f"#console-message-action-variant-previous-{a2.id}")
        await _wait_for_text(console, pilot, "seed")
        await pilot.pause()
        transcript = console.query_one("#console-native-transcript", ConsoleTranscript)
        assert transcript.selected_message_id == a1.id
        await _wait_for_selector(
            console, pilot, f"#console-message-action-variant-next-{a1.id}"
        )
        previous_button = console.query_one(
            f"#console-message-action-variant-previous-{a1.id}", Button
        )
        next_button = console.query_one(
            f"#console-message-action-variant-next-{a1.id}", Button
        )
        assert previous_button.disabled is True
        assert next_button.disabled is False

        await pilot.click(f"#console-message-action-variant-next-{a1.id}")
        await _wait_for_text(console, pilot, "updated answer")
        row_text = _message_row_plain_text(console, a2.id)
        assert "(2/2)" in row_text
        # task-501: the swipe keeps the selection on the landed sibling (the
        # pre-task-501 rule cleared it, forcing a re-click between swipes).
        await pilot.pause()
        transcript = console.query_one("#console-native-transcript", ConsoleTranscript)
        assert transcript.selected_message_id == a2.id


def test_insert_file_segment_collapses_with_custom_label():
    composer = ConsoleComposerBar()
    composer.insert_file_segment("file body text", "📄 notes.md · 4 KB")

    assert composer.draft_text() == "file body text"
    # TASK-33622.1: a labelled chip names its affordance like a paste chip.
    assert composer._display_draft_text() == "📄 notes.md · 4 KB | Ctrl+E expand"


def test_insert_file_segment_appends_after_typed_draft():
    composer = ConsoleComposerBar()
    composer.insert_text("see attached: ")
    composer.insert_file_segment("file body", "📄 a.md · 9 B")

    assert composer.draft_text() == "see attached: file body"
    assert composer._display_draft_text() == "see attached: 📄 a.md · 9 B | Ctrl+E expand"


def test_paste_collapse_label_still_defaults_to_character_count():
    composer = ConsoleComposerBar(paste_collapse_threshold=5)
    composer.insert_pasted_text("0123456789")

    assert composer._display_draft_text() == "Pasted text | 10 characters | Ctrl+E expand"


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_attachment_indicator_visibility_follows_label():
    from Tests.UI.test_console_mcp_approval import _wait_for_production_console_ready

    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)
    async with host.run_test(size=(160, 48)) as pilot:
        console = await _wait_for_production_console_ready(host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)

        store = console._ensure_console_chat_store()
        store.set_pending_attachment(
            store.active_session_id,
            PendingAttachment(
                "/tmp/photo.png",
                "photo.png",
                "image",
                "attachment",
                processed_size=240 * 1024,
            ),
        )
        composer.set_pending_attachment_label("photo.png · 240 KB")
        await pilot.pause()
        indicator = console.query_one("#console-attachment-indicator", Static)
        clear_button = console.query_one("#console-clear-attachment", Button)
        assert "photo.png" in str(indicator.renderable)
        assert indicator.styles.display != "none"
        assert clear_button.styles.display != "none"

        store.clear_pending_attachments(store.active_session_id)
        composer.set_pending_attachment_label(None)
        await pilot.pause()
        assert indicator.styles.display == "none"
        assert clear_button.styles.display == "none"


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_staged_attachment_count_stays_visible_after_attach_moved_to_the_menu():
    """TASK-380's guarantee, re-homed: the staged count stays legible.

    The original test pinned it on the Attach button's own label/tooltip
    ("Attach +", "2 of 5"). Attach now lives in the composer's ☰ menu, so
    the count reads off the indicator beside the row -- which is where a
    user looks for it anyway -- and off the ✕ control that acts on it.
    TASK-380's actual defect (staging morphing a CONTROL into an "attached
    OK" status glyph) cannot recur for a control that is no longer there."""
    from Tests.UI.test_console_mcp_approval import _wait_for_production_console_ready

    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)
    async with host.run_test(size=(160, 48)) as pilot:
        console = await _wait_for_production_console_ready(host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        assert not console.query("#console-attach-context")
        clear_button = console.query_one("#console-clear-attachment", Button)
        indicator = console.query_one("#console-attachment-indicator", Static)

        store = console._ensure_console_chat_store()
        for name in ("photo.png", "other.png"):
            assert store.add_pending_attachment(
                store.active_session_id,
                PendingAttachment(f"/tmp/{name}", name, "image", "attachment"),
            )
        composer.set_pending_attachment_label("2 files", count=2, total=5)
        await pilot.pause()
        # The count is on the indicator, and the control that acts on it.
        assert "2 files" in str(indicator.renderable)
        assert clear_button.styles.display == "block"
        assert "2 pending attachments" in str(clear_button.tooltip)

        store.set_pending_attachment(
            store.active_session_id,
            PendingAttachment(
                "/tmp/photo.png", "photo.png", "image", "attachment", processed_size=240
            ),
        )
        composer.set_pending_attachment_label("photo.png · 240 B", count=1, total=5)
        await pilot.pause()
        assert "photo.png" in str(indicator.renderable)
        assert str(clear_button.tooltip) == "Remove the pending attachment."


@pytest.mark.asyncio
async def test_console_attachment_worker_stages_image_and_inlines_text(tmp_path):
    from PIL import Image as PILImage

    image_path = tmp_path / "photo.png"
    PILImage.new("RGB", (4, 4), color=(0, 100, 0)).save(image_path, format="PNG")
    text_path = tmp_path / "notes.md"
    text_path.write_text("# heading\nbody")

    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)
    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        import tldw_chatbook.Chat.attachment_core as attachment_core

        # Test files live in tmp_path, outside $HOME — widen the safety root.
        original = attachment_core.load_processed_file

        async def _rooted(file_path, *, allowed_root=None):
            return await original(file_path, allowed_root=str(tmp_path))

        attachment_core.load_processed_file = _rooted
        try:
            await console._process_console_attachment(str(image_path))
            await pilot.pause()
            store = console._ensure_console_chat_store()
            session_id = store.active_session_id
            pending = store.pending_attachment(session_id)
            assert pending is not None and pending.file_type == "image"
            composer = console.query_one("#console-native-composer", ConsoleComposerBar)
            # The composer shows the staged label on the control bar's next
            # sync, not in the tick that staged it.
            await _wait_until(
                pilot,
                lambda: composer._pending_attachment_label is not None,
                lambda: "staged image never reached the composer label",
            )

            await console._process_console_attachment(str(text_path))
            await _wait_until(
                pilot,
                lambda: "body" in composer.draft_text(),
                lambda: f"inlined text never reached the draft: {composer.draft_text()!r}",
            )
            assert "notes.md" in composer._display_draft_text()
        finally:
            attachment_core.load_processed_file = original


@pytest.mark.asyncio
async def test_pending_image_on_non_vision_model_blocks_send(monkeypatch):
    import tldw_chatbook.Chat.attachment_core as attachment_core

    monkeypatch.setattr(attachment_core, "is_vision_capable", lambda p, m: False)
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)
    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        store.set_pending_attachment(session.id, _staged_image_attachment())

        reason = console._console_send_blocked_reason()
        assert "can't accept images" in reason


@pytest.mark.asyncio
async def test_pending_image_on_vision_model_does_not_block(monkeypatch):
    import tldw_chatbook.Chat.attachment_core as attachment_core

    monkeypatch.setattr(attachment_core, "is_vision_capable", lambda p, m: True)
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)
    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        store.set_pending_attachment(session.id, _staged_image_attachment())

        assert console._console_attachment_blocked_reason() == ""


@pytest.mark.asyncio
async def test_attach_at_cap_blocks_picker_before_selection(monkeypatch):
    """TASK-377: at the attachment cap, pressing Attach must report the limit
    immediately rather than opening the picker and rejecting the pick afterwards.
    """
    from unittest.mock import AsyncMock, MagicMock

    from tldw_chatbook.Chat.console_chat_store import MAX_PENDING_ATTACHMENTS

    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)
    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        for _ in range(MAX_PENDING_ATTACHMENTS):
            assert store.add_pending_attachment(session.id, _staged_image_attachment())
        assert len(store.pending_attachments(session.id)) == MAX_PENDING_ATTACHMENTS

        pushed: list = []
        monkeypatch.setattr(
            console.app,
            "push_screen",
            AsyncMock(side_effect=lambda *a, **k: pushed.append(a)),
        )
        notes: list = []
        monkeypatch.setattr(
            console.app_instance,
            "notify",
            MagicMock(side_effect=lambda *a, **k: notes.append(a)),
        )

        await console._handle_console_attach_context(MagicMock())

        assert not pushed, "picker opened despite being at the attachment cap"
        assert any("limit reached" in str(a[0]).lower() for a in notes), notes


@pytest.mark.asyncio
async def test_attach_below_cap_still_opens_picker(monkeypatch):
    """TASK-377 guard: below the cap the Attach button still opens the picker."""
    from unittest.mock import AsyncMock, MagicMock

    from tldw_chatbook.Chat.console_chat_store import MAX_PENDING_ATTACHMENTS

    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)
    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        for _ in range(MAX_PENDING_ATTACHMENTS - 1):
            store.add_pending_attachment(session.id, _staged_image_attachment())

        pushed: list = []
        monkeypatch.setattr(
            console.app,
            "push_screen",
            AsyncMock(side_effect=lambda *a, **k: pushed.append(a)),
        )
        await console._handle_console_attach_context(MagicMock())

        assert pushed, "picker did not open while below the attachment cap"


def test_resume_hydrates_image_messages_including_image_only_rows():
    """Verify resuming a saved conversation keeps image-only rows and their bytes."""
    screen = ChatScreen(_build_test_app())
    tree = {
        "conversation": {"title": "Saved", "workspace_id": None},
        "root_threads": [
            {
                "id": "m-1",
                "sender": "user",
                "content": "",
                "image_data": b"\x89PNG-bytes",
                "image_mime_type": "image/png",
                "children": [
                    {
                        "id": "m-2",
                        "sender": "assistant",
                        "content": "a red square",
                        "children": [],
                    }
                ],
            }
        ],
    }

    messages = screen._console_messages_from_conversation_tree(tree)

    assert len(messages) == 2
    assert messages[0].image_data == b"\x89PNG-bytes"
    assert messages[0].image_mime_type == "image/png"
    assert messages[0].content == ""
    assert messages[1].content == "a red square"


def test_console_message_serialization_carries_image_metadata_not_bytes():
    """Verify screen-state snapshots carry image metadata but never raw bytes."""
    from tldw_chatbook.Chat.console_chat_models import ConsoleChatMessage

    message = ConsoleChatMessage(
        role=ConsoleMessageRole.USER,
        content="look",
        image_data=b"\x89PNG-bytes",
        image_mime_type="image/png",
        attachment_label="photo.png · 11 B",
    )

    payload = ChatScreen._serialize_console_message(message)

    assert payload["image_mime_type"] == "image/png"
    assert payload["attachment_label"] == "photo.png · 11 B"
    assert "image_data" not in payload

    restored = ChatScreen._restore_console_message(payload)

    assert restored is not None
    assert restored.image_mime_type == "image/png"
    assert restored.attachment_label == "photo.png · 11 B"
    assert restored.image_data is None


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_save_console_message_image_writes_file(tmp_path, monkeypatch):
    """Verify the save-image worker writes the message's image bytes to disk."""
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)
    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        monkeypatch.setattr(
            "tldw_chatbook.UI.Console_Modules.message.get_cli_setting",
            lambda section, key, default=None: (
                str(tmp_path)
                if (section, key) == ("chat.images", "save_location")
                else default
            ),
        )
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        message = store.append_message(
            session.id,
            role=ConsoleMessageRole.USER,
            content="pic",
            image_data=b"\x89PNG-bytes",
            image_mime_type="image/png",
        )

        await console._save_console_message_image(message.id)

        saved = list(tmp_path.glob("console_image_*.png"))
        assert len(saved) == 1
        assert saved[0].read_bytes() == b"\x89PNG-bytes"


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_save_console_message_image_disambiguates_filename_collision(
    tmp_path, monkeypatch
):
    """Verify the save-image worker never silently overwrites a prior save."""
    import datetime as datetime_module

    class _FixedDateTime(datetime_module.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 1, 1, 12, 0, 0)

    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)
    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        monkeypatch.setattr(
            "tldw_chatbook.UI.Console_Modules.message.get_cli_setting",
            lambda section, key, default=None: (
                str(tmp_path)
                if (section, key) == ("chat.images", "save_location")
                else default
            ),
        )
        # The save-image worker imports `datetime.datetime` locally on each
        # call, so freezing the clock here forces both saves below to compute
        # the same base filename and deterministically exercise the
        # collision-disambiguation loop.
        monkeypatch.setattr(datetime_module, "datetime", _FixedDateTime)
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        message = store.append_message(
            session.id,
            role=ConsoleMessageRole.USER,
            content="pic",
            image_data=b"\x89PNG-bytes",
            image_mime_type="image/png",
        )

        await console._save_console_message_image(message.id)
        await console._save_console_message_image(message.id)

        saved = sorted(tmp_path.glob("console_image_*.png"))
        assert len(saved) == 2
        assert saved[0].name != saved[1].name
        assert all(path.read_bytes() == b"\x89PNG-bytes" for path in saved)


@pytest.mark.asyncio
async def test_save_image_button_reflects_the_real_screen_ephemeral_accessor():
    """F6 (task-9 review): pins the *name* ``ConsoleTranscript.
    _console_ephemeral_active()`` reads off the owning screen.

    That reader is ``getattr(screen, "_console_active_session_is_ephemeral",
    None)``, falling back to ``False`` -- the UNSAFE direction, since it
    fails toward writing rather than toward blocking -- when the name is
    missing. A pure ``ConsoleMessageActionService`` test can never catch a
    rename in ``ChatScreen`` because it never calls the reader at all; it
    builds the ``ephemeral`` flag by hand. This mounts the REAL
    ``ChatScreen`` and the REAL ``ConsoleTranscript`` together so a future
    rename of ``_console_active_session_is_ephemeral`` breaks this test
    instead of silently un-blocking Save Image.
    """
    from io import BytesIO

    from PIL import Image as PILImage

    from tldw_chatbook.Chat.console_ephemeral import blocked_reason

    async def _save_image_button_disabled_state(*, ephemeral: bool) -> tuple[bool, str]:
        """Mount a fresh Console, add one image message to a session with
        the given ephemeral flag, select it, and return the real (mounted)
        Save Image button's ``(disabled, tooltip)``. A fresh mount per case
        avoids scrolling a second message into view in the same transcript."""
        app = _build_test_app()
        host = ConsoleHarness(app)
        async with host.run_test(size=(160, 48)) as pilot:
            console = host.screen_stack[-1]
            await _wait_for_selector(console, pilot, "#console-native-transcript")
            store = console._ensure_console_chat_store()

            session = store.create_session(title="S", ephemeral=ephemeral)
            store.switch_session(session.id)
            buffer = BytesIO()
            PILImage.new("RGB", (4, 4), (200, 10, 10)).save(buffer, format="PNG")
            message = store.append_message(
                session.id,
                role=ConsoleMessageRole.ASSISTANT,
                content="a picture",
                image_data=buffer.getvalue(),
                image_mime_type="image/png",
            )
            await console._sync_native_console_chat_ui()
            # Image prep runs in a worker; wait for the image row before
            # selecting the message, mirroring the other image-bearing
            # tests in this file (e.g. the terminal-image-rendering test
            # above).
            await _wait_until(
                pilot,
                lambda: bool(console.query(f"#console-image-{message.id}")),
                lambda: "image row never appeared",
            )
            # task-14920: `scroll_visible()` + a fixed 0.2s pause raced a later
            # transcript recompose and this click raised OutOfBounds in roughly
            # two whole-file runs in five, on dev and unchanged code alike.
            await _click_after_scrolling_into_view(
                console, pilot, f"#console-message-{message.id}"
            )
            save_selector = f"console-message-action-save-image-{message.id}"
            await _wait_for_selector(console, pilot, f"#{save_selector}")

            save_button = console.query_one(f"#{save_selector}", Button)
            return save_button.disabled, save_button.tooltip

    disabled, tooltip = await _save_image_button_disabled_state(ephemeral=True)
    assert disabled is True
    assert tooltip == blocked_reason("save-image", ephemeral=True)

    # Control: a normal (non-ephemeral) session's Save Image stays enabled.
    normal_disabled, _normal_tooltip = await _save_image_button_disabled_state(
        ephemeral=False
    )
    assert normal_disabled is False


def test_rehydrate_console_message_image_refetches_bytes_from_db():
    """Verify restore rehydration refetches bytes screen-state serialization drops.

    Regression test: `_restore_console_message` intentionally restores metadata
    only (no bytes in screen state), but the controller's payload builder only
    attaches an image when `message.image_data is not None`. Without rehydration
    a message that survives a Console navigate-away/navigate-back round trip
    still shows its chip (metadata-only) but the model never sees the image
    again.
    """
    from tldw_chatbook.Chat.console_chat_models import ConsoleChatMessage

    screen = ChatScreen(_build_test_app())
    message = ConsoleChatMessage(
        role=ConsoleMessageRole.USER,
        content="",
        image_mime_type="image/png",
        persisted_message_id="msg-123",
    )
    screen.app_instance.chachanotes_db = Mock(
        get_message_by_id=Mock(
            return_value={
                "image_data": b"\x89PNG-bytes",
                "image_mime_type": "image/png",
            }
        )
    )

    screen._rehydrate_console_message_image(message)

    assert message.image_data == b"\x89PNG-bytes"
    assert message.image_mime_type == "image/png"
    screen.app_instance.chachanotes_db.get_message_by_id.assert_called_once_with(
        "msg-123"
    )


def test_rehydrate_console_message_image_degrades_gracefully_on_db_failure():
    """Verify a DB failure during restore rehydration leaves the message metadata-only."""
    from tldw_chatbook.Chat.console_chat_models import ConsoleChatMessage

    screen = ChatScreen(_build_test_app())
    message = ConsoleChatMessage(
        role=ConsoleMessageRole.USER,
        content="",
        image_mime_type="image/png",
        persisted_message_id="msg-123",
    )
    screen.app_instance.chachanotes_db = Mock(
        get_message_by_id=exploding_double(
            Exception("db offline"),
            reason="the DB read must be attempted before it can degrade",
            awaitable=False,
        )
    )

    screen._rehydrate_console_message_image(message)  # must not raise

    assert message.image_data is None
    assert message.image_mime_type == "image/png"


def test_restore_native_console_state_rehydrates_image_bytes_end_to_end():
    """Verify the full restore path rehydrates bytes for a persisted image message."""
    screen = ChatScreen(_build_test_app())
    screen.app_instance.chachanotes_db = Mock(
        get_message_by_id=Mock(
            return_value={
                "image_data": b"\x89PNG-bytes",
                "image_mime_type": "image/png",
            }
        )
    )
    payload = {
        "version": "1.0",
        "active_session_id": "session-1",
        "sessions": [
            {
                "id": "session-1",
                "title": "Saved",
                "workspace_id": None,
                "persisted_conversation_id": None,
                "draft": "",
                "settings": None,
                "updated_at": None,
            }
        ],
        "messages_by_session": {
            "session-1": [
                {
                    "role": "user",
                    "content": "",
                    "id": "m-1",
                    "status": "complete",
                    "persisted_message_id": "msg-123",
                    "image_mime_type": "image/png",
                    "attachment_label": "photo.png · 11 B",
                }
            ]
        },
    }

    _restore_console_snapshot_with_sessions(screen, payload)

    store = screen._ensure_console_chat_store()
    restored = store.messages_for_session("session-1")
    assert len(restored) == 1
    assert restored[0].image_data == b"\x89PNG-bytes"
    assert restored[0].image_mime_type == "image/png"


@pytest.mark.asyncio
async def test_clear_attachment_button_resyncs_composer_blocked_state(monkeypatch):
    """Verify clicking Clear on a staged image resyncs the composer's blocked visuals.

    Regression test: `_process_console_attachment` calls `_sync_console_control_bar()`
    after staging, so the composer immediately reflects the "can't accept images"
    block. `handle_console_clear_attachment` used to skip that sync, leaving the
    composer showing a stale blocked-send state (and tooltip) after the
    attachment was removed via the ✕ button.
    """
    import tldw_chatbook.Chat.attachment_core as attachment_core

    monkeypatch.setattr(attachment_core, "is_vision_capable", lambda p, m: False)
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)
    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        store.set_pending_attachment(session.id, _staged_image_attachment())
        # Mirror the sync `_process_console_attachment` performs right after
        # staging, so the composer starts in the same blocked state a real
        # attach would leave behind.
        await _sync_console_control_bar_now(console)
        await pilot.pause()

        send_button = console.query_one("#console-send-message", Button)
        assert composer._send_blocked is True
        assert send_button.tooltip and "can't accept images" in send_button.tooltip

        await pilot.click("#console-clear-attachment")
        # The handler's control-bar sync is deferred while a coalesced replay
        # owns the refresh, so wait for the unblocked composer (review r4).
        await _wait_until(
            pilot,
            lambda: composer._send_blocked is False,
            lambda: f"the composer stayed blocked: {send_button.tooltip!r}",
        )

        assert store.pending_attachment(session.id) is None
        assert composer._send_blocked is False
        assert (
            not send_button.tooltip or "can't accept images" not in send_button.tooltip
        )


@pytest.mark.asyncio
async def test_image_message_gets_inline_row_after_prep_and_toggle_cycles():
    app = _build_test_app()
    _configure_native_ready_console(app)
    # Pin the session default so the pixels -> graphics -> hidden -> pixels
    # cycle below is deterministic; leaving this on "auto" resolves from the
    # host terminal's TERM/TERM_PROGRAM env vars (see resolve_default_mode),
    # which varies across dev machines and CI.
    #
    # task-15511: the pin must land where production READS it.
    # `_chat_images_config` prefers `COMPREHENSIVE_CONFIG_RAW` whenever the
    # config carries one -- and the real (task-15270) harness config always
    # does -- so writing only `app_config["chat"]` is the dead seam the
    # 15270 triage called out by name: the pin never reached production, the
    # ambient default resolved from the terminal overrides (graphics on this
    # machine), and the FIRST toggle landed on hidden -- the row vanishing
    # one step early was this test's premise being lost, not a render bug.
    images_pin = {"images": {"default_render_mode": "pixels"}}
    app.app_config["chat"] = dict(images_pin)
    raw = app.app_config.get("COMPREHENSIVE_CONFIG_RAW")
    if isinstance(raw, dict):
        raw.setdefault("chat", {})["images"] = dict(images_pin["images"])
    host = ConsoleHarness(app)
    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        from io import BytesIO

        from PIL import Image as PILImage

        buffer = BytesIO()
        PILImage.new("RGB", (32, 32), (200, 10, 10)).save(buffer, format="PNG")
        message = store.append_message(
            session.id,
            role=ConsoleMessageRole.USER,
            content="look at this",
            image_data=buffer.getvalue(),
            image_mime_type="image/png",
        )
        await console._sync_native_console_chat_ui()
        # Each step waits for its painted row: prep runs in a worker, and an
        # awaited sync returns early when a pass is already in flight (the
        # next tick serves it).
        def image_row_present() -> bool:
            return bool(console.query(f"#console-image-{message.id}"))

        await _wait_until(pilot, image_row_present, lambda: "image row never appeared")

        # Toggle: pixels -> graphics (widget swaps, still present)
        console._image._handle_console_toggle_image_view(message.id)
        await console._sync_native_console_chat_ui()
        await _wait_until(pilot, image_row_present, lambda: "row lost on the swap")

        # Toggle: graphics -> hidden (row disappears)
        console._image._handle_console_toggle_image_view(message.id)
        await console._sync_native_console_chat_ui()
        await _wait_until(
            pilot, lambda: not image_row_present(), lambda: "hidden row still painted"
        )

        # Toggle: hidden -> pixels (row returns)
        console._image._handle_console_toggle_image_view(message.id)
        await console._sync_native_console_chat_ui()
        await _wait_until(pilot, image_row_present, lambda: "row never returned")


@pytest.mark.asyncio
async def test_image_row_returns_when_toggled_back_during_a_recovered_lookup(
    monkeypatch,
):
    """A view toggle while the recovered-media lookup runs still repaints.

    The lookup's selection includes each message's view mode, so a toggle
    makes it stale, and a newer lookup starts only when none is running. The
    finishing lookup's own repaint ran while it still counted as running, so
    it could not start the next one and left the row blank; on an idle
    Console nothing synced again (review A, slowed-catalog probe).
    """
    import time
    from io import BytesIO

    from PIL import Image as PILImage

    import tldw_chatbook.Backup_Recovery.recovered_media as recovered_media

    original_metadata = recovered_media.message_image_metadata

    def slow_metadata(*args, **kwargs):
        time.sleep(1.5)  # a loaded machine's catalog read
        return original_metadata(*args, **kwargs)

    monkeypatch.setattr(recovered_media, "message_image_metadata", slow_metadata)
    app = _build_test_app()
    _configure_native_ready_console(app)
    images_pin = {"images": {"default_render_mode": "pixels"}}
    app.app_config["chat"] = dict(images_pin)
    raw = app.app_config.get("COMPREHENSIVE_CONFIG_RAW")
    if isinstance(raw, dict):
        raw.setdefault("chat", {})["images"] = dict(images_pin["images"])
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        buffer = BytesIO()
        PILImage.new("RGB", (32, 32), (200, 10, 10)).save(buffer, format="PNG")
        message = store.append_message(
            session.id,
            role=ConsoleMessageRole.USER,
            content="look at this",
            image_data=buffer.getvalue(),
            image_mime_type="image/png",
        )
        await console._sync_native_console_chat_ui()

        def row_present() -> bool:
            return bool(console.query(f"#console-image-{message.id}"))

        def lookup_idle() -> bool:
            return not console._image._recovered_image_tasks

        await _wait_until(pilot, row_present, lambda: "image row never appeared")
        console._image._handle_console_toggle_image_view(message.id)  # graphics
        await console._sync_native_console_chat_ui()
        await _wait_until(pilot, lookup_idle, lambda: "lookup never settled")
        console._image._handle_console_toggle_image_view(message.id)  # hidden
        await console._sync_native_console_chat_ui()
        await _wait_until(
            pilot, lambda: not row_present(), lambda: "hidden row still painted"
        )
        assert not lookup_idle(), "the toggle back must land during a lookup"
        console._image._handle_console_toggle_image_view(message.id)  # pixels
        await console._sync_native_console_chat_ui()

        await _wait_until(pilot, row_present, lambda: "row never returned")


@pytest.mark.asyncio
async def test_a_failing_recovered_lookup_is_not_re_requested_in_a_loop(monkeypatch):
    """A lookup that fails lands nothing, and that must not look like a move.

    The done callback re-requests a sync only when the view moved on while
    the lookup ran. Comparing against the last selection that landed instead
    re-ran a failing lookup on every completion (review r2: about 74 lookups
    a second while the catalog read raised RecoveryRequired).
    """
    import time
    from io import BytesIO

    from PIL import Image as PILImage

    import tldw_chatbook.Backup_Recovery.recovered_media as recovered_media
    from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired

    calls: list[float] = []

    def failing_metadata(*_args, **_kwargs):
        calls.append(time.monotonic())
        raise RecoveryRequired("persistent_catalog_failure")

    monkeypatch.setattr(recovered_media, "message_image_metadata", failing_metadata)
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        buffer = BytesIO()
        PILImage.new("RGB", (32, 32), (200, 10, 10)).save(buffer, format="PNG")
        store.append_message(
            session.id,
            role=ConsoleMessageRole.USER,
            content="look at this",
            image_data=buffer.getvalue(),
            image_mime_type="image/png",
        )
        await console._sync_native_console_chat_ui()
        await _wait_until(pilot, lambda: bool(calls), lambda: "no lookup ran")
        await asyncio.sleep(1.0)
        settled = len(calls)
        await asyncio.sleep(3.0)

        assert len(calls) - settled <= 2, f"{len(calls) - settled} lookups re-ran"


def test_image_view_modes_ride_screen_state_allowlist_and_prune_stale():
    app = _build_test_app()
    screen = ChatScreen(app)
    store = screen._ensure_console_chat_store()
    session = store.ensure_session()
    message = store.append_message(
        session.id,
        role=ConsoleMessageRole.USER,
        content="pic",
        image_data=b"\x89PNG-bytes",
        image_mime_type="image/png",
    )
    state, _cache = screen._ensure_console_image_view()
    state.restore({message.id: "hidden", "stale-id": "graphics"})

    payload = _console_snapshot_with_sessions(screen)
    assert payload is not None
    # Live override survives; the stale one is pruned at serialize time.
    assert payload["image_view_modes"] == {message.id: "hidden"}

    fresh = ChatScreen(app)
    _restore_console_snapshot_with_sessions(fresh, payload)
    fresh_state, _ = fresh._ensure_console_image_view()
    assert fresh_state.serialize() == {message.id: "hidden"}


@pytest.mark.asyncio
async def test_console_image_prep_bounded_to_cache_capacity_avoids_churn(tmp_path):
    """Regression: prep must never chase more images than the cache can hold.

    Before this fix, the sync path computed `cache.pending_ids(messages)`
    over the FULL session while `ConsoleImageRenderCache` is LRU-bounded at
    `IMAGE_CACHE_MAX_ENTRIES`. With more image messages than the cache holds,
    each sync would prep an older message, evict the newest one to make room,
    and the next sync would re-prep the evicted one — an infinite decode +
    refresh churn. `_build_console_image_specs` (and the sync-site pending
    computation) must bound their working set to the most-recent-N
    image-bearing messages so the working set can never exceed cache
    capacity.
    """
    from io import BytesIO

    from PIL import Image as PILImage

    app = _build_test_app()
    app.recovered_media_root = tmp_path  # no catalog: no recovered rows
    screen = ChatScreen(app)
    store = screen._ensure_console_chat_store()
    session = store.ensure_session()

    total_images = IMAGE_CACHE_MAX_ENTRIES + 3
    messages = []
    for index in range(total_images):
        buffer = BytesIO()
        PILImage.new("RGB", (4, 4), (index % 256, 20, 30)).save(buffer, format="PNG")
        message = store.append_message(
            session.id,
            role=ConsoleMessageRole.USER,
            content=f"pic {index}",
            image_data=buffer.getvalue(),
            image_mime_type="image/png",
        )
        messages.append(message)

    _state, cache = screen._ensure_console_image_view()
    recent = screen._recent_console_image_messages(messages)
    most_recent_ids = [m.id for m in messages[-IMAGE_CACHE_MAX_ENTRIES:]]
    assert len(recent) == IMAGE_CACHE_MAX_ENTRIES
    assert [m.id for m in recent] == most_recent_ids

    # Prepare exactly the bounded (most-recent) subset via the cache
    # directly, mirroring what the fixed sync-site prep kick does.
    for message_id, image_data in cache.pending_ids(recent):
        cache.prepare(message_id, image_data)

    # TASK-32628: the projection shows no image until the recovered-media
    # lookup for this exact selection resolves. This bare screen has no app
    # to own that worker, so the lookup runs on the test loop instead.
    lookups: list[asyncio.Future] = []

    def _run_worker(coro, **_kwargs):
        lookups.append(asyncio.ensure_future(coro))
        return SimpleNamespace(_task=lookups[-1])

    screen.run_worker = _run_worker
    screen._sync_native_console_chat_ui = AsyncMock()
    assert screen._image._build_console_image_specs(messages) == {}
    await asyncio.gather(*lookups)

    # (a) + (b): specs are bounded to cache capacity and are the most recent
    # image messages — older messages were never prepared, so they can never
    # appear here regardless of how many messages the session holds.
    specs = screen._image._build_console_image_specs(messages)
    await asyncio.gather(*lookups)
    assert len(specs) <= IMAGE_CACHE_MAX_ENTRIES
    assert set(specs) == set(most_recent_ids)

    # The older, out-of-window messages were never touched by prep.
    older_ids = [m.id for m in messages[:-IMAGE_CACHE_MAX_ENTRIES]]
    assert older_ids  # sanity: the test actually exceeds cache capacity
    for older_id in older_ids:
        assert cache.get_pil(older_id) is None

    # (c) No churn: recomputing pending over the same bounded subset finds
    # nothing left to prepare — the working set converges instead of
    # flapping between decode and eviction.
    assert cache.pending_ids(screen._recent_console_image_messages(messages)) == []


def test_console_image_prep_kick_skips_ids_already_preparing():
    """Regression: the 0.2s sync tick must not re-kick prep for ids a
    worker is already chewing on.

    Before this fix, every sync tick recomputed `cache.pending_ids(...)`
    over the still-uncached image messages and unconditionally kicked the
    exclusive `console-image-prep` worker for them — cancelling any
    in-flight run and piling duplicate decodes into the executor.
    `_console_image_preparing` tracks in-flight ids so the kick site's
    filtered pending list converges to empty once a batch is staged.
    """
    from io import BytesIO

    from PIL import Image as PILImage

    app = _build_test_app()
    screen = ChatScreen(app)
    store = screen._ensure_console_chat_store()
    session = store.ensure_session()

    buffer = BytesIO()
    PILImage.new("RGB", (4, 4), (10, 20, 30)).save(buffer, format="PNG")
    message = store.append_message(
        session.id,
        role=ConsoleMessageRole.USER,
        content="pic",
        image_data=buffer.getvalue(),
        image_mime_type="image/png",
    )

    messages = [message]
    _state, cache = screen._ensure_console_image_view()

    # Same helper chain the sync site uses to compute the raw pending set.
    recent = screen._recent_console_image_messages(messages)
    assert cache.pending_ids(recent) == [(message.id, message.image_data)]

    # Stage the id as already-preparing, exactly as the kick site does right
    # before `run_worker`.
    screen._console_image_preparing.update(mid for mid, _ in cache.pending_ids(recent))
    assert message.id in screen._console_image_preparing

    # The filtered pending list the kick site actually acts on must now be
    # empty — a re-kick for the same id must not fire while it's in flight.
    pending_images = [
        (mid, data)
        for mid, data in cache.pending_ids(recent)
        if mid not in screen._console_image_preparing
    ]
    assert pending_images == []


@pytest.mark.asyncio
async def test_path_paste_routes_to_attach_instead_of_draft(tmp_path, monkeypatch):
    from PIL import Image as PILImage

    from textual.events import Paste

    image_path = tmp_path / "dropped.png"
    PILImage.new("RGB", (8, 8), (9, 9, 9)).save(image_path, format="PNG")

    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)
    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.focus()
        await pilot.pause()

        # Widen the attach root to tmp_path for both gating and processing.
        # chat_screen imports these helpers BY NAME, so patch the consuming
        # module's bindings, not the source module's.
        import tldw_chatbook.Chat.attachment_core as attachment_core
        import tldw_chatbook.UI.Screens.chat_screen as chat_screen_module
        from tldw_chatbook.Chat.console_paste_attach import (
            looks_attachable as original_attachable,
        )

        original_load = attachment_core.load_processed_file

        async def _rooted(file_path, *, allowed_root=None):
            return await original_load(file_path, allowed_root=str(tmp_path))

        monkeypatch.setattr(attachment_core, "load_processed_file", _rooted)
        monkeypatch.setattr(
            chat_screen_module,
            "looks_attachable",
            lambda path, allowed_root=None: original_attachable(
                path, allowed_root=str(tmp_path)
            ),
        )

        console.on_paste(Paste(text=str(image_path)))
        for _ in range(80):
            store = console._ensure_console_chat_store()
            session_id = store.active_session_id
            if session_id and store.pending_attachment(session_id) is not None:
                break
            await pilot.pause(0.05)

        store = console._ensure_console_chat_store()
        pending = store.pending_attachment(store.active_session_id)
        assert pending is not None and pending.file_type == "image"
        assert composer.draft_text() == ""  # path did NOT land as draft text


@pytest.mark.asyncio
async def test_prose_paste_still_lands_in_draft():
    from textual.events import Paste

    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)
    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.focus()
        await pilot.pause()

        console.on_paste(Paste(text="what does /etc/hosts do?"))
        await pilot.pause()
        assert composer.draft_text() == "what does /etc/hosts do?"


@pytest.mark.asyncio
async def test_alt_v_grabs_clipboard_image_into_pending(monkeypatch):
    from io import BytesIO

    from PIL import Image as PILImage

    import tldw_chatbook.UI.Screens.chat_screen as chat_screen_module

    buffer = BytesIO()
    PILImage.new("RGB", (16, 16), (10, 200, 10)).save(buffer, format="PNG")
    png = buffer.getvalue()

    from tldw_chatbook.Chat.console_paste_attach import ClipboardGrab

    monkeypatch.setattr(
        chat_screen_module,
        "grab_clipboard_image",
        lambda: ClipboardGrab(kind="image", png_bytes=png),
    )

    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)
    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        console.query_one("#console-native-composer", ConsoleComposerBar).focus()
        await pilot.pause()

        await pilot.press("alt+v")
        for _ in range(80):
            store = console._ensure_console_chat_store()
            sid = store.active_session_id
            if sid and store.pending_attachment(sid) is not None:
                break
            await pilot.pause(0.05)

        store = console._ensure_console_chat_store()
        pending = store.pending_attachment(store.active_session_id)
        assert pending is not None
        assert pending.file_type == "image"
        assert pending.display_name.startswith("clipboard-")


@pytest.mark.asyncio
async def test_alt_v_unavailable_platform_toasts(monkeypatch):
    import tldw_chatbook.UI.Screens.chat_screen as chat_screen_module

    from tldw_chatbook.Chat.console_paste_attach import ClipboardGrab

    monkeypatch.setattr(
        chat_screen_module,
        "grab_clipboard_image",
        lambda: ClipboardGrab(kind="unavailable"),
    )

    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)
    notifications: list[str] = []
    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        monkeypatch.setattr(
            console.app_instance,
            "notify",
            lambda message, **kwargs: notifications.append(str(message)),
        )
        await pilot.press("alt+v")
        for _ in range(40):
            if notifications:
                break
            await pilot.pause(0.05)
        assert any("aren't readable on this platform" in n for n in notifications)
        store = console._ensure_console_chat_store()
        sid = store.active_session_id
        assert sid is None or store.pending_attachment(sid) is None


@pytest.mark.asyncio
async def test_alt_v_action_is_inert_while_setup_modal_blocks(monkeypatch):
    import tldw_chatbook.UI.Screens.chat_screen as chat_screen_module

    grab_calls: list[None] = []
    monkeypatch.setattr(
        chat_screen_module,
        "grab_clipboard_image",
        lambda: grab_calls.append(None),
    )

    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)
    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        monkeypatch.setattr(console, "_console_setup_modal_blocking", lambda: True)

        console.action_paste_clipboard_image()
        await pilot.pause(0.2)

        assert grab_calls == []
        store = console._ensure_console_chat_store()
        sid = store.active_session_id
        assert sid is None or store.pending_attachment(sid) is None


@pytest.mark.asyncio
async def test_staging_appends_and_caps_at_five(tmp_path, monkeypatch):
    from PIL import Image as PILImage

    paths = []
    for index in range(6):
        p = tmp_path / f"img{index}.png"
        PILImage.new("RGB", (8, 8), (index * 30, 9, 9)).save(p, format="PNG")
        paths.append(p)

    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)
    notifications: list[str] = []
    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")

        import tldw_chatbook.Chat.attachment_core as attachment_core

        original_load = attachment_core.load_processed_file

        async def _rooted(file_path, *, allowed_root=None):
            return await original_load(file_path, allowed_root=str(tmp_path))

        monkeypatch.setattr(attachment_core, "load_processed_file", _rooted)
        monkeypatch.setattr(
            console.app_instance,
            "notify",
            lambda message, **kwargs: notifications.append(str(message)),
        )

        store = console._ensure_console_chat_store()
        for index in range(5):
            await console._process_console_attachment(str(paths[index]))
            session_id = store.active_session_id
            assert len(store.pending_attachments(session_id)) == index + 1

        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        # The composer prepends its own 📎 glyph, so the label PARAMETER is
        # glyph-free while the RENDERED indicator carries exactly one glyph.
        indicator = console.query_one("#console-attachment-indicator", Static)
        # The label and indicator land on the control bar's next sync.
        await _wait_until(
            pilot,
            lambda: "5 files" in str(indicator.renderable),
            lambda: f"indicator: {str(indicator.renderable)!r}",
        )
        assert composer._pending_attachment_label == "5 files"
        rendered = str(indicator.renderable)
        assert "📎 5 files" in rendered
        assert "📎 📎" not in rendered

        await console._process_console_attachment(str(paths[5]))
        assert len(store.pending_attachments(store.active_session_id)) == 5
        assert any(
            "Attachment limit reached (5 per message)." in n for n in notifications
        )


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_save_image_saves_all_attachments(tmp_path, monkeypatch):
    from tldw_chatbook.Chat.console_chat_models import MessageAttachment

    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)
    notifications: list[str] = []
    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        monkeypatch.setattr(
            "tldw_chatbook.UI.Console_Modules.message.get_cli_setting",
            lambda section, key, default=None: (
                str(tmp_path)
                if (section, key) == ("chat.images", "save_location")
                else default
            ),
        )
        monkeypatch.setattr(
            console.app_instance,
            "notify",
            lambda message, **kwargs: notifications.append(str(message)),
        )
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        message = store.append_message(
            session.id,
            role=ConsoleMessageRole.USER,
            content="three",
            attachments=(
                MessageAttachment(
                    data=b"img-0",
                    mime_type="image/png",
                    display_name="a.png",
                    position=0,
                ),
                MessageAttachment(
                    data=b"img-1",
                    mime_type="image/png",
                    display_name="b.png",
                    position=1,
                ),
                MessageAttachment(
                    data=b"img-2",
                    mime_type="image/jpeg",
                    display_name="c.jpg",
                    position=2,
                ),
            ),
        )

        await console._save_console_message_image(message.id)

        saved = {
            path.name: path.read_bytes()
            for path in tmp_path.iterdir()
            if path.is_file()
        }
        assert saved == {"a.png": b"img-0", "b.png": b"img-1", "c.jpg": b"img-2"}
        assert any("Saved 3 images to" in n for n in notifications)


def test_console_message_serialization_round_trips_multi_attachment_labels():
    """Verify multi-attachment messages serialize to labels-only and restore metadata-only.

    Companion to `test_console_message_serialization_carries_image_metadata_not_bytes`:
    that test covers the single-attachment (scalar-only) shape, this one
    covers the `attachment_labels` list a 2+ attachment message carries.
    """
    from tldw_chatbook.Chat.console_chat_models import (
        ConsoleChatMessage,
        MessageAttachment,
    )

    message = ConsoleChatMessage(
        role=ConsoleMessageRole.USER,
        content="two files",
        image_data=b"\x89PNG-a",
        image_mime_type="image/png",
        attachment_label="a.png",
        attachments=(
            MessageAttachment(
                data=b"\x89PNG-a",
                mime_type="image/png",
                display_name="a.png",
                position=0,
            ),
            MessageAttachment(
                data=b"\x89PNG-b",
                mime_type="image/png",
                display_name="b.png",
                position=1,
            ),
        ),
    )

    payload = ChatScreen._serialize_console_message(message)

    assert payload["attachment_labels"] == ["a.png", "b.png"]
    assert "image_data" not in payload
    assert not any(isinstance(value, (bytes, bytearray)) for value in payload.values())

    restored = ChatScreen._restore_console_message(payload)

    assert restored is not None
    assert len(restored.attachments) == 2
    assert [a.display_name for a in restored.attachments] == ["a.png", "b.png"]
    assert all(a.data is None for a in restored.attachments)


@pytest.mark.asyncio
async def test_console_save_as_savers_confirm_at_success_severity():
    """All four Save-as destinations toast severity="success" (FB-07)."""
    app = _build_test_app()
    _install_console_save_service_fakes(app)
    notifications = _capture_notify_severities(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        store = console._ensure_console_chat_store()
        session = store.ensure_session(title="Chat 1")
        message = store.append_message(
            session.id, role=ConsoleMessageRole.ASSISTANT, content="answer"
        )
        await console._sync_native_console_chat_ui()

        # task-14920: decomposition wave 3 (391b7bf69) moved the Save-as
        # destinations onto `ConsoleMessageController` and left a ChatScreen
        # delegator for `_as_note` only, so the other three are reached
        # through `_message`. This test was written after that move and had
        # therefore never once run green.
        await console._save_console_message_as_note(message.id)
        await console._message._save_console_message_as_media(message.id)
        await console._message._save_console_message_as_prompt(message.id)
        await console._message._save_console_message_as_chatbook(message.id)

    success_toasts = [m for m, severity in notifications if severity == "success"]
    assert "Saved message as Note." in success_toasts
    assert "Saved message as Media. It appears under Library ▸ Media." in success_toasts
    assert any(m.startswith("Saved message as Prompt '") for m in success_toasts), (
        success_toasts
    )
    assert (
        "Saved message as a Chatbook artifact. It appears under Artifacts."
        in success_toasts
    )
