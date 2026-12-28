"""A message id that is not a Textual identifier must not crash the transcript.

TASK-33620.1.18.1.5. The transcript built every widget id and ``#`` selector
straight from the Console message id. ``:`` and ``.`` are not identifier
characters, so such an id raised Textual's ``BadIdentifier`` while its row was
built and took the app down. Two producers reach the transcript:

* live: the durable send path minted ``hook:<preparation id>`` for a
  UserPromptSubmit hook's context row (TASK-33620.1.18.1.4 now mints
  ``hook-<preparation id>``);
* reopen: ``restore_persisted_session`` gives an assistant row that carries
  thinking blocks its stored message id as its Console id, and that id is
  caller-supplied (inbound Sync stores whatever follows the first ``:`` of
  its key). Every other reopened row gets a fresh uuid.

These tests pin the transcript side, for every widget and selector that
carries a message id:

* the reopened thinking reply, restored through production hydration;
* a ``hook:`` row (plain, markdown, header, action bar, guide), and its
  ``hook-`` twin in the same transcript without a DuplicateIds;
* the action buttons, keyboard actions, the More menu and its dispatch, text
  selection, the tool-output toggle and the delete confirmation;
* tool diff, assistant turn and activity widgets, the turn file card, the
  adjunct rows and the canvas, cleanup, image, video and generation cards;
* the code that reads a message id back out of a button id.

The ``hook:`` and ``sync:`` ids are the real producers' shapes; the
``legacy:`` ids on other roles are synthetic, there to reach the action paths
a SYSTEM row has none of.
"""
from __future__ import annotations

import re
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image as PILImage
from rich_pixels import Pixels
from textual.app import ComposeResult
from textual.css.tokenize import IDENTIFIER
from textual.dom import check_identifiers
from textual.widget import Widget
from textual.widgets import Button

from Tests.UI.consolidated_css import ConsolidatedCSSApp
from tldw_chatbook.Chat.console_chat_models import (
    ConsoleActivityPresentation,
    ConsoleChatMessage,
    ConsoleMessageRole,
    GenerationVariantMeta,
)
from tldw_chatbook.Chat.console_message_actions import ConsoleMessageAction
from tldw_chatbook.Chat.console_message_delete import ConsoleDeleteScope
from tldw_chatbook.Chat.console_roleplay_identity import (
    ConsolePresentationContext,
    resolve_console_message_presentation,
)
from tldw_chatbook.Chat.message_metadata import MESSAGE_ORIGIN_HOOK, MessageMetadata
from tldw_chatbook.Video_Generation.video_metadata import VideoGenerationMetadata
from tldw_chatbook.Widgets.Console.console_assistant_turn import (
    ConsoleActivityDisclosure,
    ConsoleActivityHeader,
    ConsoleAssistantTurnWidget,
    ConsoleToolPreview,
)
from tldw_chatbook.Widgets.Console.console_transcript import (
    ConsoleMarkdownMessage,
    ConsoleMessageHeader,
    ConsoleToolDiffRow,
    ConsoleTranscript,
    ConsoleTranscriptMessage,
)

pytestmark = pytest.mark.bootstrap_profile

#: A preparation id as the durable send path minted it.
PREPARATION = "5d0c6a2e-7a4b-4c1e-9f3a-0b6f2d8e1c47"
#: The live shape the durable send path minted (54cc387dc9 .. #3811).
HOOK_COLON_ID = f"hook:{PREPARATION}"
#: The shape TASK-33620.1.18.1.4 mints now, for the same preparation.
HOOK_HYPHEN_ID = f"hook-{PREPARATION}"
USER_ID = "4b0a7c11-2f3e-4d5a-8b6c-7d8e9fa0b1c2"
ASSISTANT_COLON_ID = "legacy:assistant-1"
#: A reasoning reply's id as inbound Sync can store it (the part of the Sync
#: key after its first ``:`` is written unvalidated).
SYNC_ASSISTANT_ID = "sync:assistant.1"
TOOL_COLON_ID = "legacy:tool-1"

_IDENTIFIER = re.compile(IDENTIFIER)


def _hook_row(message_id: str = HOOK_COLON_ID, content: str = "Hook note") -> ConsoleChatMessage:
    return ConsoleChatMessage(
        role=ConsoleMessageRole.SYSTEM,
        content=content,
        id=message_id,
        metadata=MessageMetadata(origin=MESSAGE_ORIGIN_HOOK),
    )


def _assistant(message_id: str = ASSISTANT_COLON_ID) -> ConsoleChatMessage:
    return ConsoleChatMessage(
        role=ConsoleMessageRole.ASSISTANT, content="the answer", id=message_id
    )


def _ids_under(root: Widget) -> list[str]:
    return [node.id for node in (root, *root.query("*")) if node.id]


def _assert_valid_ids(ids: list[str]) -> None:
    assert ids, "no widget carried an id"
    bad = [identifier for identifier in ids if not _IDENTIFIER.fullmatch(identifier)]
    assert bad == []


class _Harness(ConsolidatedCSSApp):
    """One transcript; records every Button.Pressed that bubbles out of it."""

    def __init__(self, messages: list[ConsoleChatMessage], **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._messages = messages
        self.pressed: list[tuple[str, str | None, str | None]] = []

    def compose(self) -> ComposeResult:
        transcript = ConsoleTranscript(id="console-native-transcript")
        transcript.set_messages(self._messages)
        yield transcript

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.pressed.append(
            (
                event.button.id or "",
                getattr(event.button, "console_action_id", None),
                getattr(event.button, "console_message_id", None),
            )
        )


class _CardHarness(ConsolidatedCSSApp):
    def __init__(self, *widgets: Widget) -> None:
        super().__init__()
        self._widgets = widgets

    def compose(self) -> ComposeResult:
        yield from self._widgets


async def _settle(pilot: Any, transcript: ConsoleTranscript) -> None:
    await transcript.refresh_messages()
    await pilot.pause()


def _rows_for(transcript: ConsoleTranscript, message_id: str) -> list[Widget]:
    return [
        row
        for row in transcript.query(".console-transcript-message")
        if getattr(row, "message_id", None) == message_id
    ]


# --- the rows themselves ----------------------------------------------------


def test_the_hook_colon_row_builds_its_plain_markdown_and_header_widgets() -> None:
    row = _hook_row()
    presentation = resolve_console_message_presentation(
        row, ConsolePresentationContext()
    )

    widgets = [
        ConsoleTranscriptMessage(row),
        ConsoleMarkdownMessage(row),
        ConsoleMessageHeader(row, presentation, "idle", markdown=False),
        ConsoleMessageHeader(row, presentation, "idle", markdown=True),
    ]

    _assert_valid_ids([widget.id for widget in widgets])
    assert [widget.message_id for widget in widgets[:2]] == [HOOK_COLON_ID] * 2


@pytest.mark.asyncio
async def test_the_header_speech_controls_build_for_a_colon_id() -> None:
    message = _assistant()
    presentation = resolve_console_message_presentation(
        message, ConsolePresentationContext()
    )
    header = ConsoleMessageHeader(message, presentation, "playing", markdown=False)
    app = _CardHarness(header)

    async with app.run_test(size=(120, 10)) as pilot:
        await pilot.pause()
        ids = _ids_under(header)
        buttons = [button.console_message_id for button in header.query(Button)]

    assert len(ids) == 4  # header, status, action, presentation
    _assert_valid_ids(ids)
    assert buttons == [ASSISTANT_COLON_ID]


def test_the_tool_diff_and_activity_widgets_build_for_a_colon_id() -> None:
    diff = ConsoleToolDiffRow(TOOL_COLON_ID, ("a.py", "old\n", "new\n"))
    preview = ConsoleToolPreview(TOOL_COLON_ID)
    disclosure = ConsoleActivityDisclosure(
        TOOL_COLON_ID,
        "Tool",
        "done",
        tool_presentation=ConsoleActivityPresentation(
            "tool", "Tool", "done", call_id="call-1"
        ),
    )
    turn = ConsoleAssistantTurnWidget(
        ASSISTANT_COLON_ID, Widget(), (Widget(),), Widget(), (Widget(),)
    )

    header = disclosure.header
    ids = [diff.id, preview.id, turn.id]
    ids += [turn.activity_stack.id, turn.adjunct_stack.id]
    ids += [disclosure.id, header.id, disclosure.action_stack.id]
    ids += [disclosure.detail_stack.id, disclosure.approval_button.id]
    ids += [header.label_widget.id, header.status_widget.id]
    assert isinstance(header, ConsoleActivityHeader)
    _assert_valid_ids(ids)
    assert diff.message_id == TOOL_COLON_ID
    assert len(set(ids)) == len(ids)


def test_the_guide_row_id_is_unchanged_for_uuids_and_refused_for_multi_id_keys() -> None:
    from tldw_chatbook.Widgets.Console import console_transcript as transcript_module

    row = transcript_module._TranscriptRow
    row_id = ConsoleTranscript._row_widget_id

    assert row_id(
        row(key=f"action-help:{USER_ID}", kind="action-help", signature=())
    ) == f"console-transcript-row-action-help-{USER_ID}"
    colon = row_id(
        row(key=f"action-help:{HOOK_COLON_ID}", kind="action-help", signature=())
    )
    hyphen = row_id(
        row(key=f"action-help:{HOOK_HYPHEN_ID}", kind="action-help", signature=())
    )
    _assert_valid_ids([colon, hyphen])
    assert colon != hyphen
    # A "<kind>:<id>:<n>" key would escape "<id>:<n>" whole, so a uuid row's
    # id would change; the helper refuses such kinds instead.
    with pytest.raises(ValueError):
        row_id(row(key=f"canvas-card:{USER_ID}:0", kind="canvas-card", signature=()))


# --- a mounted transcript ---------------------------------------------------


@pytest.mark.asyncio
async def test_a_transcript_holding_a_hook_colon_row_and_its_hyphen_twin_mounts() -> None:
    """Both hook shapes in one transcript build and share no widget id."""
    app = _Harness(
        [
            ConsoleChatMessage(role=ConsoleMessageRole.USER, content="hi", id=USER_ID),
            _hook_row(HOOK_COLON_ID, "Hook note (minted before #3811)"),
            _hook_row(HOOK_HYPHEN_ID, "Hook note (minted since)"),
            _assistant(),
        ]
    )

    async with app.run_test(size=(120, 40)) as pilot:
        transcript = app.query_one(ConsoleTranscript)
        await _settle(pilot, transcript)

        colon_rows = _rows_for(transcript, HOOK_COLON_ID)
        hyphen_rows = _rows_for(transcript, HOOK_HYPHEN_ID)
        assert len(colon_rows) == len(hyphen_rows) == 1
        assert colon_rows[0].id != hyphen_rows[0].id
        assert hyphen_rows[0].id == f"console-message-{HOOK_HYPHEN_ID}"
        assert f"console-message-{USER_ID}" in _ids_under(transcript)
        text = transcript.to_plain_text()
        assert "minted before #3811" in text
        assert "minted since" in text
        _assert_valid_ids(_ids_under(transcript))


@pytest.mark.asyncio
async def test_a_reopened_thinking_reply_keeps_its_stored_id_and_renders() -> None:
    """The reachable reopen path, through the real database and hydration.

    ``restore_persisted_session`` re-keys an assistant row that carries
    thinking blocks to its stored message id (``node.id = persisted_id``), so
    a ``sync:assistant.1`` reply reached the transcript as its Console id and
    reopening its conversation raised BadIdentifier.
    """
    from tldw_chatbook.Chat.chat_conversation_service import ChatConversationService
    from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
    from tldw_chatbook.Chat.console_conversation_hydration import (
        console_messages_from_conversation_tree,
    )
    from tldw_chatbook.Provider_Contract.thinking_blocks import (
        DisplayableThinkingBlock,
        ThinkingEnvelope,
        dump_thinking_blocks_json,
    )
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
    from tldw_chatbook.UI.Console_Modules.message import ConsoleMessageController

    thinking_json = dump_thinking_blocks_json(
        ThinkingEnvelope(
            (
                DisplayableThinkingBlock(
                    block_id="reasoning-1",
                    round_ordinal=0,
                    provider="llama_cpp",
                    model="test-model",
                    protocol="chat_completions",
                    source_format="think_tag",
                    status="complete",
                    text="Add the two numbers.",
                ),
            )
        )
    )
    db = CharactersRAGDB(":memory:", "h185-reopen")
    try:
        service = ChatConversationService(db)
        conversation_id = service.create_conversation(
            title="Synced reasoning", scope_type="global"
        )
        for index, row in enumerate(
            (
                dict(id=USER_ID, sender="user", content="What is 2+2?"),
                dict(
                    id=SYNC_ASSISTANT_ID,
                    parent_message_id=USER_ID,
                    sender="assistant",
                    content="SYNCED answer: 4.",
                    thinking_blocks_json=thinking_json,
                ),
            )
        ):
            db.add_message(
                {
                    "conversation_id": conversation_id,
                    "role": row["sender"],
                    "timestamp": f"2026-11-29T00:00:0{index}.000000+00:00",
                    **row,
                }
            )
        tree = service.get_conversation_tree(
            conversation_id, depth_cap=10_000, root_limit=10_000
        )
        store = ConsoleChatStore(persistence=ChatPersistenceService(db))
        session = store.restore_persisted_session(
            title="Synced reasoning",
            workspace_id=None,
            persisted_conversation_id=conversation_id,
            all_nodes=console_messages_from_conversation_tree(tree, db=db),
            active_leaf_persisted_id=SYNC_ASSISTANT_ID,
        )
        messages = list(store.messages_for_session(session.id))
    finally:
        db.close_connection()
    # Precondition: production restore hands the stored id to the transcript.
    reply = next(m for m in messages if m.role is ConsoleMessageRole.ASSISTANT)
    assert reply.id == SYNC_ASSISTANT_ID
    assert reply.thinking is not None
    app = _Harness(messages)

    async with app.run_test(size=(120, 40)) as pilot:
        transcript = app.query_one(ConsoleTranscript)
        await _settle(pilot, transcript)
        assert "SYNCED answer: 4." in transcript.to_plain_text()
        transcript.select_message(SYNC_ASSISTANT_ID)
        await _settle(pilot, transcript)
        transcript.action_invoke_selected_action("copy")
        await pilot.pause()
        _assert_valid_ids(_ids_under(transcript))

    copies = [(i, m) for i, a, m in app.pressed if a == "copy"]
    assert [m for _i, m in copies] == [SYNC_ASSISTANT_ID]
    assert ConsoleMessageController._parse_console_message_action_button_id(
        copies[0][0]
    ) == ("copy", SYNC_ASSISTANT_ID)


@pytest.mark.asyncio
async def test_selecting_the_hook_colon_row_mounts_its_action_bar_and_guide() -> None:
    app = _Harness([_hook_row(HOOK_COLON_ID), _hook_row(HOOK_HYPHEN_ID)])

    async with app.run_test(size=(120, 40)) as pilot:
        transcript = app.query_one(ConsoleTranscript)
        await _settle(pilot, transcript)
        transcript.select_message(HOOK_COLON_ID)
        await _settle(pilot, transcript)
        selected_ids = _ids_under(transcript)
        transcript.select_message(HOOK_HYPHEN_ID)
        await _settle(pilot, transcript)
        twin_ids = _ids_under(transcript)

    assert transcript.selected_message_id == HOOK_HYPHEN_ID
    colon_bar = [i for i in selected_ids if i.startswith("console-message-actions-")]
    twin_bar = [i for i in twin_ids if i.startswith("console-message-actions-")]
    assert len(colon_bar) == len(twin_bar) == 1
    assert colon_bar != twin_bar
    assert twin_bar == [f"console-message-actions-{HOOK_HYPHEN_ID}"]
    help_prefix = "console-transcript-row-action-help-"
    guide = [i for i in selected_ids if i.startswith(help_prefix)]
    twin_guide = [i for i in twin_ids if i.startswith(help_prefix)]
    assert len(guide) == len(twin_guide) == 1
    assert guide != twin_guide
    assert twin_guide == [f"{help_prefix}{HOOK_HYPHEN_ID}"]
    _assert_valid_ids(selected_ids)


@pytest.mark.asyncio
async def test_keyboard_actions_and_the_more_menu_reach_a_colon_id_row() -> None:
    from tldw_chatbook.UI.Console_Modules.message import ConsoleMessageController

    app = _Harness(
        [
            ConsoleChatMessage(role=ConsoleMessageRole.USER, content="hi", id=USER_ID),
            _assistant(),
        ]
    )

    async with app.run_test(size=(120, 40)) as pilot:
        transcript = app.query_one(ConsoleTranscript)
        await _settle(pilot, transcript)
        transcript.select_message(ASSISTANT_COLON_ID)
        await _settle(pilot, transcript)

        # `c`: the keyboard seam presses the selected row's Copy by selector.
        transcript.action_invoke_selected_action("copy")
        await pilot.pause()
        assert ("copy", ASSISTANT_COLON_ID) in [(a, m) for _i, a, m in app.pressed]

        # More…: opens the captured-target menu, then dispatches its choice.
        more = next(
            button
            for button in transcript.query(Button)
            if getattr(button, "console_action_id", None) == "more"
        )
        more.press()  # the transcript's intercept reads the id back out
        for _ in range(40):
            await pilot.pause(0.02)
            if app.query("#console-message-more-menu"):
                break
        menu = app.query_one("#console-message-more-menu")
        assert menu.message_id == ASSISTANT_COLON_ID
        app.pressed.clear()
        transcript.dispatch_captured_message_action(
            ASSISTANT_COLON_ID, "feedback-up", opener_button_id=more.id or ""
        )
        await pilot.pause()

    dispatched = [entry for entry in app.pressed if entry[1] == "feedback-up"]
    assert len(dispatched) == 1
    button_id, action_id, message_id = dispatched[0]
    assert message_id == ASSISTANT_COLON_ID
    assert _IDENTIFIER.fullmatch(button_id)
    # The id-only fallback the screen's dispatcher uses decodes it back.
    assert ConsoleMessageController._parse_console_message_action_button_id(
        button_id
    ) == ("feedback-up", ASSISTANT_COLON_ID)


@pytest.mark.asyncio
async def test_more_menu_focus_restore_finds_a_colon_id_row() -> None:
    from tldw_chatbook.Widgets.Console.console_message_more_menu import (
        restore_message_action_focus,
    )

    app = _Harness([_assistant()])

    async with app.run_test(size=(120, 40)) as pilot:
        transcript = app.query_one(ConsoleTranscript)
        await _settle(pilot, transcript)
        transcript.select_message(ASSISTANT_COLON_ID)
        await _settle(pilot, transcript)
        transcript.scroll_home(animate=False)

        # No opener left: focus falls back to the selected row by selector.
        restore_message_action_focus(transcript, "")
        await pilot.pause()

        assert transcript.has_focus


@pytest.mark.asyncio
async def test_text_selection_mode_enters_on_a_colon_id_row() -> None:
    app = _Harness([_hook_row(HOOK_COLON_ID, "line one\nline two")])

    async with app.run_test(size=(120, 40)) as pilot:
        transcript = app.query_one(ConsoleTranscript)
        await _settle(pilot, transcript)
        transcript.select_message(HOOK_COLON_ID)
        await _settle(pilot, transcript)

        entered = transcript._enter_keyboard_selection()

    assert entered is True


@pytest.mark.asyncio
async def test_the_tool_output_toggle_reaches_a_colon_id_tool_row() -> None:
    tool = ConsoleChatMessage(
        role=ConsoleMessageRole.TOOL,
        content="tool → short",
        id=TOOL_COLON_ID,
        tool_output_full="the full tool output",
    )
    app = _Harness([tool])

    async with app.run_test(size=(120, 40)) as pilot:
        transcript = app.query_one(ConsoleTranscript)
        await _settle(pilot, transcript)
        transcript.select_message(TOOL_COLON_ID)
        await _settle(pilot, transcript)
        toggle = next(
            button
            for button in transcript.query(Button)
            if getattr(button, "console_action_id", None) == "tool-output"
        )

        toggle.press()
        await pilot.pause()

        assert TOOL_COLON_ID in transcript._expanded_tool_output_ids


@pytest.mark.asyncio
async def test_the_delete_confirmation_focuses_cancel_on_a_colon_id_row() -> None:
    from tldw_chatbook.Widgets.Console.console_transcript_delete_confirmation import (
        show_delete_confirmation,
    )

    app = _Harness([_assistant()])

    async with app.run_test(size=(120, 40)) as pilot:
        transcript = app.query_one(ConsoleTranscript)
        await _settle(pilot, transcript)
        transcript.select_message(ASSISTANT_COLON_ID)
        await _settle(pilot, transcript)

        show_delete_confirmation(
            transcript,
            ConsoleDeleteScope(ASSISTANT_COLON_ID, (ASSISTANT_COLON_ID,)),
        )
        for _ in range(40):
            await pilot.pause(0.02)
            focused = app.focused
            if getattr(focused, "console_action_id", None) == "delete-cancel":
                break

        assert getattr(app.focused, "console_action_id", None) == "delete-cancel"
        assert app.focused.console_message_id == ASSISTANT_COLON_ID


@pytest.mark.asyncio
async def test_the_send_acknowledgement_finds_a_colon_id_row() -> None:
    from tldw_chatbook.UI.Console_Modules import send_acknowledgement as ack

    app = _Harness([_hook_row(HOOK_COLON_ID)])

    async with app.run_test(size=(120, 40)) as pilot:
        transcript = app.query_one(ConsoleTranscript)
        await _settle(pilot, transcript)
        found: list[Widget] = []

        def query_one(selector: str, *args: Any) -> Widget:
            widget = app.screen.query_one(selector, *args)
            found.append(widget)
            return widget

        screen = SimpleNamespace(
            _console_chat_store=SimpleNamespace(active_session_id="s1"),
            query_one=query_one,
        )
        setattr(
            screen,
            ack.ACK_ATTRIBUTE,
            SimpleNamespace(pending_row_id=lambda _session: HOOK_COLON_ID),
        )

        # No status chips in this harness, so the answer is False -- but the
        # row lookup before it must resolve the hook row, not raise.
        assert ack._acknowledgement_laid_out(screen, "s1") is False

    assert [getattr(widget, "message_id", None) for widget in found] == [HOOK_COLON_ID]


# --- adjunct rows and cards -------------------------------------------------


@pytest.mark.asyncio
async def test_the_adjunct_rows_build_for_a_colon_id() -> None:
    from tldw_chatbook.Chat.console_image_view import ConsoleImageRowSpec
    from tldw_chatbook.Widgets.Console import console_transcript as transcript_module

    message = _assistant()
    row = transcript_module._TranscriptRow
    pixels = Pixels.from_image(PILImage.new("RGB", (4, 4), "blue"))
    app = _Harness([message])

    async with app.run_test(size=(120, 40)) as pilot:
        transcript = app.query_one(ConsoleTranscript)
        await _settle(pilot, transcript)
        built = [
            transcript._build_row_widget(
                row(key=f"{kind}:{message.id}", kind=kind, signature=(), message=message),
                track=False,
            )
            for kind in (
                "library-outcome",
                "original-attempt",
                "annotations",
                "citations",
                "library-activity",
            )
        ]
        built.append(
            transcript._build_row_widget(
                row(
                    key=f"action-help:{message.id}",
                    kind="action-help",
                    signature=(),
                ),
                track=False,
            )
        )
        built.append(
            transcript._image_row_widget(
                ConsoleImageRowSpec(
                    message_id=message.id, mode="pixels", pixels=pixels
                )
            )
        )

    ids = [widget.id for widget in built]
    _assert_valid_ids(ids)
    assert len(set(ids)) == len(ids)


@pytest.mark.asyncio
async def test_the_turn_file_card_builds_for_a_colon_id() -> None:
    from Tests.UI.test_console_turn_file_card import _FakeProvider
    from tldw_chatbook.Widgets.Console.console_turn_file_card import (
        ConsoleTurnFileCard,
    )

    card_message = ConsoleChatMessage(
        role=ConsoleMessageRole.TOOL,
        content="✎ Edited 2 files  +8 −3 — review with `v`",
        id=TOOL_COLON_ID,
        change_review_run_id="run-1",
    )
    app = _Harness([])

    async with app.run_test(size=(120, 40)) as pilot:
        transcript = app.query_one(ConsoleTranscript)
        transcript.set_change_review_provider_factory(lambda: _FakeProvider())
        transcript.set_messages([card_message])
        await _settle(pilot, transcript)
        cards = list(transcript.query(ConsoleTurnFileCard))

    assert len(cards) == 1
    _assert_valid_ids([cards[0].id])


@pytest.mark.asyncio
async def test_the_canvas_cleanup_video_and_generation_cards_build_for_a_colon_id() -> None:
    from tldw_chatbook.Widgets.Console.console_canvas_card import (
        ConsoleCanvasCard,
        ConsoleCanvasCardPresentation,
    )
    from tldw_chatbook.Widgets.Console.console_cleanup_release import (
        cleanup_release_widget,
    )
    from tldw_chatbook.Widgets.Console.console_generation_card import (
        ConsoleGenerationCard,
        ConsoleGenerationCardSpec,
    )
    from tldw_chatbook.Widgets.Console.console_video_card import (
        ConsoleVideoCard,
        ConsoleVideoCardSpec,
    )

    canvas = ConsoleCanvasCard(
        ConsoleCanvasCardPresentation(
            canvas_id="canvas-a",
            revision_id="revision-7",
            label="Launch plan · revision 7",
            digest="a" * 64,
            reopenable=True,
            error_code=None,
        ),
        session_id="s1",
        message_id=ASSISTANT_COLON_ID,
        card_index=0,
    )
    released = cleanup_release_widget(ASSISTANT_COLON_ID, True)
    releasable = cleanup_release_widget(f"{ASSISTANT_COLON_ID}:other", False)
    video = ConsoleVideoCard(
        ConsoleVideoCardSpec(
            message_id=ASSISTANT_COLON_ID,
            meta=VideoGenerationMetadata(
                name="clip", prompt="a prompt", backend="test"
            ),
            status="ready",
            file_path="/tmp/clip.mp4",
        ),
        actions=(ConsoleMessageAction("video-play", "Play"),),
    )
    generation = ConsoleGenerationCard(
        ConsoleGenerationCardSpec(
            message_id=f"{ASSISTANT_COLON_ID}:image",
            browsed_index=0,
            variant_count=1,
            meta=GenerationVariantMeta(
                prompt="a prompt",
                negative_prompt="",
                backend="test",
                model=None,
                seed=7,
                style=None,
                params={},
            ),
            mode="pixels",
            pixels=Pixels.from_image(PILImage.new("RGB", (4, 4), "blue")),
        ),
        actions=(ConsoleMessageAction("save-image", "Save"),),
    )
    app = _CardHarness(canvas, released, releasable, video, generation)

    async with app.run_test(size=(120, 60)) as pilot:
        await pilot.pause()
        ids = [i for card in app.query(Widget) for i in [card.id] if i]
        canvas_buttons = [button.id for button in canvas.query(Button)]
        video_actions = [
            button.console_message_id
            for button in video.query(Button)
            if getattr(button, "console_action_id", None) == "video-play"
        ]

    _assert_valid_ids(ids)
    assert len(set(ids)) == len(ids)
    assert len(canvas_buttons) == 2 and all(canvas_buttons)
    assert video_actions == [ASSISTANT_COLON_ID]


# --- reading a message id back out of a widget id --------------------------


def test_the_button_id_parser_and_raw_cli_stop_decode_a_colon_id() -> None:
    from tldw_chatbook.UI.Console_Modules.message import ConsoleMessageController
    from tldw_chatbook.UI.Console_Modules.raw_cli import (
        handle_raw_cli_message_action,
    )

    message = _assistant()
    copy = ConsoleTranscript._action_button(
        message, ConsoleMessageAction("copy", "Copy")
    )
    stop = ConsoleTranscript._action_button(
        message, ConsoleMessageAction("raw-cli-stop", "Stop")
    )

    assert ConsoleMessageController._parse_console_message_action_button_id(
        copy.id or ""
    ) == ("copy", ASSISTANT_COLON_ID)

    # A synthesized button with only the id (no console_* attributes) takes
    # the id-parse fallback.
    bare = Button("", id=stop.id)
    marker = SimpleNamespace(id=ASSISTANT_COLON_ID, raw_cli_presentation=object())
    stopped: list[object] = []
    handled = handle_raw_cli_message_action(
        SimpleNamespace(stop_user_command=stopped.append),
        SimpleNamespace(button=bare, stop=lambda: None),
        SimpleNamespace(
            active_session_id="s1", messages_for_session=lambda _session: [marker]
        ),
    )

    assert handled is True
    assert stopped == [marker]


@pytest.mark.parametrize(
    ("saved_id", "reused"),
    [
        ("6e475df2-ffdc-4e3b-b557-321015186fef", True),
        ("native:6e475df2", False),
        ("a" * 257, False),
    ],
)
def test_restored_session_id_is_always_a_widget_identifier(saved_id, reused):
    """TASK-50117: a tab's widget id carries it, and Textual refuses a colon."""
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore

    store = ConsoleChatStore()

    session = store.restore_persisted_session(
        title="Saved",
        workspace_id=None,
        persisted_conversation_id=saved_id,
        all_nodes=[],
        active_leaf_persisted_id=None,
    )

    check_identifiers("id", f"console-session-tab-{session.id}")
    assert (session.id == saved_id) is reused
    assert session.persisted_conversation_id == saved_id
    # Opening it again returns the same live session, not a second tab.
    again = store.restore_persisted_session(
        title="Saved",
        workspace_id=None,
        persisted_conversation_id=saved_id,
        all_nodes=[],
        active_leaf_persisted_id=None,
    )
    assert again is session
