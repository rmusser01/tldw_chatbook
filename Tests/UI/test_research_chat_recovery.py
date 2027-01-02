"""Research Workspace: nothing the person wrote is lost or replaced unasked."""

import asyncio

import pytest
from textual.screen import ModalScreen
from textual.widgets import Button, Input, ListView, Select, Static, TextArea

from Tests.app_module_patches import patch_app_global
from Tests.UI.library_quit_guard_support import (
    _ctrl_q,
    _prompt_title,
    _settings_without_splash,
    _until,
)
from Tests.UI.test_research_chat_messages import send_question
from Tests.UI.test_research_chat_region import build_research_app, open_chat
from Tests.UI.test_research_studio_pane import prepare_studio, start_output
from tldw_chatbook.app_research_workspace import has_unsaved_chat_answer
from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
from tldw_chatbook.Research_Workspace.chat_models import (
    ResearchChatAppendReceipt,
    ResearchChatSessionRequest,
)
from tldw_chatbook.Research_Workspace.layout_state import ResearchPanePreferences

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]


@pytest.fixture
def research_app(tmp_path, monkeypatch):
    app, _, _ = build_research_app(tmp_path, monkeypatch)
    with patch_app_global("get_cli_setting", side_effect=_settings_without_splash):
        yield app


def save_elsewhere(chat, **values):
    current = chat.overlay_store.load(chat.ref)
    chat.overlay_store.save(
        chat.ref,
        current.preferences if current else ResearchPanePreferences(),
        expected_revision=current.revision if current else 0,
        **values,
    )


async def reload_chat(pilot, chat):
    ref = chat.ref
    chat.set_workspace(None)
    chat.set_workspace(ref)
    await _until(pilot, lambda: chat._ready, "chat reloaded")


async def open_two_conversations(app, pilot):
    screen, composer = await open_chat(app, pilot)
    chat = screen.query_one("#research-chat-pane")
    for _ in range(2):
        await chat._port(chat.ref).create_chat_session(
            chat.ref, ResearchChatSessionRequest()
        )
    await reload_chat(pilot, chat)
    other = next(
        row.conversation_id
        for row in chat._sessions
        if row.conversation_id != chat._session
    )
    return screen, composer, chat, other


def chat_status(screen) -> str:
    return str(screen.query_one("#research-chat-status", Static).render())


async def test_a_saved_draft_never_silently_replaces_a_newer_one(research_app):
    async with research_app.run_test(size=(160, 40)) as pilot:
        screen, composer, chat, other = await open_two_conversations(
            research_app, pilot
        )
        chooser = screen.query_one("#research-chat-session", Select)
        previous = chat._session

        def stored():
            return chat.overlay_store.load(chat.ref).chat_draft

        # Nothing written here: the other window's draft appears.
        save_elsewhere(chat, chat_draft="First")
        chooser.value = other
        await _until(pilot, lambda: composer.text == "First", "other window's draft")
        await _until(pilot, lambda: not chat.is_busy, "refused switch")
        assert chat._session == chooser.value == previous

        # Saved here, then changed there: ask, and never drop either text unasked.
        save_elsewhere(chat, chat_draft="Newer")
        for choice, here in (("cancel", "First"), ("discard", "Newer")):
            chooser.value = other
            button = f"#research-note-switch-{choice}"
            await _until(
                pilot, lambda: bool(research_app.screen.query(button)), "question"
            )
            assert composer.text == "First"
            research_app.screen.query_one(button, Button).press()
            await _until(
                pilot,
                lambda: research_app.screen is screen and not chat.is_busy,
                "answer",
            )
            assert (composer.text, stored()) == (here, "Newer")
            assert await chat.flush_pending_chat() is True
            assert stored() == "Newer"
        chooser.value = other
        await _until(
            pilot, lambda: "Conversation loaded" in chat_status(screen), "second try"
        )


async def test_quitting_over_an_editor_still_asks_about_a_conflicting_draft(
    research_app,
):
    async with research_app.run_test(size=(160, 40)) as pilot:
        screen, composer = await open_chat(research_app, pilot)
        await send_question(screen, composer, pilot)
        chat = screen.query_one("#research-chat-pane")
        save_elsewhere(chat, chat_draft="Theirs")
        composer.load_text("Mine")
        screen.query_one("#research-chat-edit", Button).press()
        await _until(
            pilot,
            lambda: bool(research_app.screen.query("#research-chat-edit-body")),
            "editor",
        )
        decided = research_app.run_worker(screen.confirm_quit(), exit_on_error=False)
        await _until(
            pilot,
            lambda: bool(research_app.screen.query("#cancel-button")),
            "quit question",
        )
        assert "could not be saved" in research_app.screen.message
        research_app.screen.query_one("#cancel-button", Button).press()
        await _until(pilot, lambda: decided.is_finished, "quit decision")
        assert decided.result is False


async def answer_quit(app, pilot, screen, button, question):
    """Press Ctrl+Q, answer the one question it asks, and wait for the outcome."""
    await pilot.press("ctrl+q")
    await _until(pilot, lambda: bool(app.screen.query(button)), "quit question")
    assert question in app.screen.message
    app.screen.query_one(button, Button).press()
    await _until(pilot, lambda: not app._quit_in_progress, "quit decision")
    assert app.screen is screen


@pytest.fixture
def quits(research_app, monkeypatch):
    """Shorten the save limit, and count approved quits instead of exiting."""
    approved = []

    async def stay():
        approved.append(True)
        return False

    monkeypatch.setattr(research_app, "NAVIGATION_FLUSH_TIMEOUT_SECONDS", 0.5)
    monkeypatch.setattr(research_app, "_confirm_console_runtime_quit", stay)
    return approved


async def test_a_stuck_chat_save_does_not_block_quitting(research_app, quits):
    async with research_app.run_test(size=(160, 40)) as pilot:
        screen, composer = await open_chat(research_app, pilot)
        chat = screen.query_one("#research-chat-pane")
        composer.load_text("Mine")
        toasts = []
        chat.notify = lambda text, **_: toasts.append(text)
        saving = "Research Chat is still saving"
        async with chat._overlay_lock:
            await answer_quit(research_app, pilot, screen, "#cancel-button", saving)
            assert not quits
            # An action that then waits on the same save must not veto the quit.
            chat._run(chat._save_draft())
            await _until(pilot, lambda: chat.blocks_quit, "waiting action")
            await answer_quit(research_app, pilot, screen, "#confirm-button", saving)
            assert quits == [True]
        await _until(pilot, lambda: not chat.is_busy, "late save")
        assert not chat.has_dirty_draft
        assert not toasts  # nobody is leaving any more


async def test_a_stuck_note_save_does_not_block_quitting(research_app, quits):
    async with research_app.run_test(size=(160, 40)) as pilot:
        screen, _composer = await open_chat(research_app, pilot)
        screen.query_one("#research-quick-note-title", Input).value = "Title"
        screen.query_one("#research-quick-note-body", TextArea).text = "Mine"
        section = screen.query_one("#research-quick-notes-section")
        assert section.has_nonempty_dirty_draft
        save, reply = screen.controller.save_note, asyncio.Event()

        async def failing(*_args):
            raise OSError("offline")

        screen.controller.save_note = failing
        failed = "The Quick Note has unsaved changes"
        await answer_quit(research_app, pilot, screen, "#cancel-button", failed)

        async def stuck(*args):
            await reply.wait()
            return await save(*args)

        screen.controller.save_note = stuck
        pending = "A Quick Note action is still pending"
        await answer_quit(research_app, pilot, screen, "#cancel-button", pending)
        assert not quits and screen._quick_note_lock.locked()
        await answer_quit(research_app, pilot, screen, "#confirm-button", pending)
        assert quits == [True]
        reply.set()
        await _until(pilot, lambda: not screen._quick_note_lock.locked(), "late save")


async def test_work_started_while_a_note_saves_is_not_lost_by_quitting(
    research_app, quits
):
    async with research_app.run_test(size=(160, 40)) as pilot:
        screen, composer = await open_chat(research_app, pilot)
        chat = screen.query_one("#research-chat-pane")
        studio = screen.query_one("#research-studio-pane")
        save = screen._save_note_for_quit

        async def typed_meanwhile():
            if composer.text != "Typed":
                composer.load_text("Typed")
            return await save()

        screen._save_note_for_quit = typed_meanwhile
        await pilot.press("ctrl+q")
        await _until(pilot, lambda: not research_app._quit_in_progress, "quit")
        assert quits == [True]
        assert chat.overlay_store.load(chat.ref).chat_draft == "Typed"

        async def generation_started():
            studio._cancel = asyncio.Event()
            return True

        screen._save_note_for_quit = generation_started
        await pilot.press("ctrl+q")
        await _until(pilot, lambda: not research_app._quit_in_progress, "refusal")
        assert quits == [True]
        assert research_app.screen is screen
        studio._cancel = None

        class Editor(ModalScreen):
            async def confirm_quit(self):
                return False

        async def editor_opened():
            await research_app.push_screen(Editor())
            return True

        screen._save_note_for_quit = editor_opened
        await pilot.press("ctrl+q")
        await _until(pilot, lambda: not research_app._quit_in_progress, "refusal")
        assert quits == [True]
        await research_app.pop_screen()

        chat._busy = True
        await pilot.press("ctrl+q")
        await _until(pilot, lambda: not research_app._quit_in_progress, "refusal")
        assert quits == [True] and "Wait for the Chat action" in chat_status(screen)

        screen._save_note_for_quit = save
        flush = chat.flush_pending_chat

        async def then_finishes(**kwargs):
            result = await flush(**kwargs)
            chat._busy = False
            return result

        chat.flush_pending_chat = then_finishes
        await pilot.press("ctrl+q")
        await _until(pilot, lambda: not research_app._quit_in_progress, "quit")
        assert quits == [True, True]  # and nothing claimed a save had failed


async def test_an_edited_draft_replaces_a_newer_one_only_when_asked(research_app):
    async with research_app.run_test(size=(160, 40)) as pilot:
        screen, composer, chat, other = await open_two_conversations(
            research_app, pilot
        )
        chooser = screen.query_one("#research-chat-session", Select)
        save_elsewhere(chat, chat_draft="Theirs")
        composer.load_text("Mine")
        for choice in ("cancel", "retry"):
            chooser.value = other
            button = f"#research-note-switch-{choice}"
            await _until(
                pilot, lambda: bool(research_app.screen.query(button)), "question"
            )
            research_app.screen.query_one(button, Button).press()
            await _until(
                pilot,
                lambda: research_app.screen is screen and not chat.is_busy,
                "answer",
            )
            assert composer.text == "Mine"
            assert chat.overlay_store.load(chat.ref).chat_draft == "Theirs"
        assert "Try again" in chat_status(screen)
        assert await chat.flush_pending_chat() is True
        assert chat.overlay_store.load(chat.ref).chat_draft == "Mine"


async def test_a_failed_conversation_switch_changes_nothing(research_app):
    async with research_app.run_test(size=(160, 40)) as pilot:
        screen, _composer, chat, other = await open_two_conversations(
            research_app, pilot
        )
        await chat._save_draft()
        port, previous = chat._port(chat.ref), chat._session
        load = port.load_chat_messages

        async def offline(*_args):
            raise OSError("offline")

        port.load_chat_messages = offline
        chat._resume = resume = {"id": "question", "content": "Question"}
        chooser = screen.query_one("#research-chat-session", Select)
        chooser.value = other
        await _until(
            pilot,
            lambda: "could not complete" in chat_status(screen) and not chat.is_busy,
            "failed switch",
        )
        assert chat._session == chooser.value == previous
        assert chat._resume is resume
        saved = chat.overlay_store.load(chat.ref)
        assert saved.chat_conversation_id == previous
        port.load_chat_messages = load


async def test_a_question_whose_save_reply_was_lost_can_be_regenerated(research_app):
    async with research_app.run_test(size=(160, 40)) as pilot:
        screen, composer = await open_chat(research_app, pilot)
        await send_question(screen, composer, pilot)
        chat = screen.query_one("#research-chat-pane")
        port = chat._port(chat.ref)
        load = port.load_chat_messages

        async def without_answer(*args):
            return (await load(*args))[:1]

        port.load_chat_messages = without_answer
        await reload_chat(pilot, chat)
        retry = screen.query_one("#research-chat-retry", Button)
        assert retry.disabled
        save_elsewhere(
            chat,
            chat_append_receipts=(
                ResearchChatAppendReceipt("turn", chat._session, "pending"),
            ),
        )
        await reload_chat(pilot, chat)
        assert not retry.disabled and str(retry.label) == "Regenerate"


async def test_quitting_over_a_message_edit_asks_once(research_app):
    from tldw_chatbook.Widgets.confirmation_dialog import (
        confirm_quit_screens,
        quit_confirmation_screens,
    )

    async with research_app.run_test(size=(160, 40)) as pilot:
        screen, composer = await open_chat(research_app, pilot)
        await send_question(screen, composer, pilot)
        screen.query_one("#research-chat-edit", Button).press()
        await _until(
            pilot,
            lambda: bool(research_app.screen.query("#research-chat-edit-body")),
            "editor",
        )
        editor = research_app.screen
        editor.query_one(TextArea).load_text("Changed")
        for button, decision in (("#cancel-button", False), ("#confirm-button", True)):
            decided = research_app.run_worker(
                confirm_quit_screens(quit_confirmation_screens(research_app)),
                exit_on_error=False,
            )
            await _until(
                pilot, lambda: bool(research_app.screen.query(button)), "quit question"
            )
            research_app.screen.query_one(button, Button).press()
            await _until(pilot, lambda: decided.is_finished, "quit decision")
            assert decided.result is decision
            assert editor.query_one(TextArea).text == "Changed"


@pytest.mark.parametrize("eager", [False, True])
async def test_a_slow_answer_to_the_draft_question_still_opens_the_destination(
    research_app, monkeypatch, eager
):
    if eager:  # as ``App.run_async`` does; ``run_test`` does not
        asyncio.get_running_loop().set_task_factory(asyncio.eager_task_factory)
    async with research_app.run_test(size=(160, 40)) as pilot:
        screen, composer = await open_chat(research_app, pilot)
        chat = screen.query_one("#research-chat-pane")
        monkeypatch.setattr(
            research_app, "NAVIGATION_FLUSH_TIMEOUT_SECONDS", 1.0, raising=False
        )
        toasts = []
        monkeypatch.setattr(
            research_app, "notify", lambda text, **_: toasts.append(str(text))
        )
        save_elsewhere(chat, chat_draft="Theirs")
        composer.load_text("Mine")
        await pilot.press("ctrl+1")
        button = "#research-note-switch-discard"
        await _until(
            pilot, lambda: bool(research_app.screen.query(button)), "draft question"
        )
        await asyncio.sleep(2.5)
        research_app.screen.query_one(button, Button).press()
        await _until(
            pilot, lambda: research_app.current_tab == "home", "chosen destination"
        )
        assert not [text for text in toasts if "Still saving" in text]
        assert chat.overlay_store.load(screen.controller.selected_ref).chat_draft == (
            "Theirs"
        )


async def test_source_failures_do_not_hide_studio_history_or_block_a_chat_retry(
    research_app, monkeypatch
):
    from tldw_chatbook.Workspaces.registry_service import WorkspaceRegistryServiceError

    async with research_app.run_test(size=(160, 40)) as pilot:
        screen, composer = await open_chat(research_app, pilot)
        chat = screen.query_one("#research-chat-pane")
        studio = screen.query_one("#research-studio-pane")
        port = chat._port(chat.ref)
        await _until(pilot, lambda: studio._probe_capture is not None, "first refresh")
        list_records, list_sessions, reads = (
            port.list_output_records,
            port.list_chat_sessions,
            [],
        )

        async def counted(*args, **kwargs):
            reads.append(args)
            return await list_records(*args, **kwargs)

        async def offline(*_args, **_kwargs):
            raise OSError("offline")

        def broken(*_args, **_kwargs):
            raise WorkspaceRegistryServiceError("source listing failed")

        port.list_output_records = counted
        port.list_chat_sessions = offline
        ref = chat.ref
        chat.set_workspace(None)
        chat.set_workspace(ref)
        await _until(pilot, lambda: chat._load_failed, "failed chat load")
        port.list_chat_sessions = list_sessions
        monkeypatch.setattr(
            port._service, "list_workspace_source_memberships", broken
        )
        reads.clear()
        await screen._refresh_source_workbench()
        await _until(pilot, lambda: not composer.disabled, "chat retried")
        await _until(pilot, lambda: bool(reads), "Studio history")


async def test_the_remembered_conversation_is_found_past_the_first_page(
    research_app, monkeypatch
):
    from tldw_chatbook.UI.Research_Workspace_Modules import chat_region

    monkeypatch.setattr(chat_region, "_SESSION_PAGE", 1)
    async with research_app.run_test(size=(160, 40)) as pilot:
        screen, _composer = await open_chat(research_app, pilot)
        chat = screen.query_one("#research-chat-pane")
        port = chat._port(chat.ref)
        for _ in range(3):
            await port.create_chat_session(chat.ref, ResearchChatSessionRequest())
        listed = await port.list_chat_sessions(chat.ref, limit=10, offset=0)
        oldest = listed.items[-1].conversation_id
        save_elsewhere(chat, chat_conversation_id=oldest)
        await reload_chat(pilot, chat)
        assert chat._session == oldest
        assert screen.query_one("#research-chat-session", Select).value == oldest


async def test_a_studio_edit_survives_escape_and_a_failed_save(
    tmp_path, monkeypatch
):
    app, _, provider = build_research_app(tmp_path, monkeypatch)
    provider.answer = "Original report [S1]."
    with patch_app_global("get_cli_setting", side_effect=_settings_without_splash):
        async with app.run_test(size=(160, 40)) as pilot:
            screen, _composer = await open_chat(app, pilot)
            port, _, create = await prepare_studio(screen, pilot, monkeypatch, "report")
            await start_output(app, screen, pilot, create, "Versioned report")
            status = screen.query_one("#research-studio-status", Static)
            await _until(
                pilot,
                lambda: "Saved to Local Artifacts" in str(status.render()),
                "saved report",
            )
            edit_output, attempts = port.edit_output, []

            async def fails_once(output, body):
                attempts.append(body)
                if len(attempts) == 1:
                    raise OSError("offline")
                return await edit_output(output, body)

            port.edit_output = fails_once
            actions = screen.query_one("#research-studio-output-actions", Button)
            await _until(pilot, lambda: not actions.disabled, "output actions")
            actions.press()
            edit = "#research-studio-action-edit"
            await _until(pilot, lambda: bool(app.screen.query(edit)), "action list")
            app.screen.query_one(edit, Button).press()

            async def editor(previous=None):
                await _until(
                    pilot,
                    lambda: (
                        app.screen is not previous
                        and bool(app.screen.query("#research-studio-edit-body"))
                    ),
                    "Studio editor",
                )
                return app.screen

            first = await editor()
            first.query_one(TextArea).load_text("Revised")
            first.query_one("#research-studio-edit-save", Button).press()
            reopened = await editor(first)
            assert reopened.query_one(TextArea).text == "Revised"
            await pilot.press("escape")
            await _until(
                pilot, lambda: bool(app.screen.query("#cancel-button")), "question"
            )
            app.screen.query_one("#cancel-button", Button).press()
            await _until(pilot, lambda: app.screen is reopened, "back to the edit")
            reopened.query_one("#research-studio-edit-save", Button).press()
            await _until(
                pilot, lambda: "Output updated" in str(status.render()), "saved edit"
            )
            assert attempts == ["Revised"] * 2


async def test_an_unsaved_answer_can_be_retried_after_leaving_research(
    tmp_path, monkeypatch
):
    app, db, provider = build_research_app(tmp_path, monkeypatch)
    save = ChatPersistenceService.create_message

    def unavailable(self, *, sender, **values):
        if sender == "assistant":
            raise OSError("disk is busy")
        return save(self, sender=sender, **values)

    monkeypatch.setattr(ChatPersistenceService, "create_message", unavailable)
    quits = []

    async def record_quit():
        quits.append(True)

    monkeypatch.setattr(app, "_run_approved_quit_cleanup", record_quit)
    assert not has_unsaved_chat_answer(app)
    with patch_app_global("get_cli_setting", side_effect=_settings_without_splash):
        async with app.run_test(size=(160, 40)) as pilot:
            screen, composer = await open_chat(app, pilot)
            screen.query_one("#research-chat-provider", Input).value = "fixture"
            screen.query_one("#research-chat-model", Input).value = "model"
            composer.load_text("What did the survey find?")
            screen.query_one("#research-chat-send", Button).press()
            chat = screen.query_one("#research-chat-pane")
            await _until(
                pilot,
                lambda: has_unsaved_chat_answer(app) and not chat.is_busy,
                "answer without a row",
            )
            await pilot.press("ctrl+1")
            await _until(pilot, lambda: app.current_tab == "home", "Home")
            home = app.screen
            prompt = await _ctrl_q(pilot, app, quits)
            assert prompt is not None and not quits, "Ctrl+Q lost an answer"
            assert "Research result" in _prompt_title(prompt)
            prompt.query_one("#cancel-button", Button).press()
            await _until(
                pilot,
                lambda: app.screen is home and not app._quit_in_progress,
                "Home to return",
            )
            await pilot.press("f5")
            screen, composer = await open_chat(app, pilot)
            assert "was not saved" in chat_status(screen)

            monkeypatch.setattr(ChatPersistenceService, "create_message", save)
            composer.load_text("Another question")
            retry = screen.query_one("#research-chat-retry", Button)
            assert not retry.disabled and str(retry.label) == "Retry"
            retry.press()
            await _until(
                pilot, lambda: "Answer saved" in chat_status(screen), "saved answer"
            )
            chat = screen.query_one("#research-chat-pane")
            await _until(pilot, lambda: not chat.is_busy, "ready")
            rows = db.get_messages_for_conversation(chat.conversation_id)
            assert [row["content"] for row in rows] == [
                "What did the survey find?",
                provider.answer,
            ]
            assert len(provider.requests) == 1, "the provider was asked again"
            assert composer.text == "Another question"
            assert not has_unsaved_chat_answer(app)


async def test_a_saved_answer_is_shown_when_the_draft_cannot_be_saved(research_app):
    async with research_app.run_test(size=(160, 40)) as pilot:
        screen, composer = await open_chat(research_app, pilot)
        await send_question(screen, composer, pilot)
        chat = screen.query_one("#research-chat-pane")
        port = chat._port(chat.ref)
        send = port.send_chat_turn

        async def store_breaks_meanwhile(*args):
            result = await send(*args)

            def unavailable(*_args, **_kwargs):
                raise OSError("disk is busy")

            chat.overlay_store.save = unavailable
            return result

        port.send_chat_turn = store_breaks_meanwhile
        composer.load_text("And the second one?")
        screen.query_one("#research-chat-send", Button).press()
        transcript = screen.query_one("#research-chat-transcript", ListView)
        await _until(pilot, lambda: "could not" in chat_status(screen), "failed draft")
        await _until(pilot, lambda: not chat.is_busy, "ready")
        assert len(transcript.children) == 4
        assert transcript.highlighted_child.row["sender"] == "assistant"
        # The answer is saved, so nothing may offer to send the question again.
        assert screen.query_one("#research-chat-retry", Button).disabled


async def test_a_discussed_output_stays_marked_through_a_saved_draft(
    tmp_path, monkeypatch
):
    app, db, provider = build_research_app(tmp_path, monkeypatch)
    with patch_app_global("get_cli_setting", side_effect=_settings_without_splash):
        async with app.run_test(size=(160, 40)) as pilot:
            screen, _composer = await open_chat(app, pilot)
            chat = screen.query_one("#research-chat-pane")
            await chat.add_output_to_draft(chat.ref, "Survey", "Text from the sources")
            await pilot.press("ctrl+1")
            await _until(pilot, lambda: app.current_tab == "home", "Home")
            await pilot.press("f5")
            screen, composer = await open_chat(app, pilot)
            chat = screen.query_one("#research-chat-pane")
            draft = composer.text
            assert "Text from the sources" in draft

            async def press(name, until):
                screen.query_one(f"#research-chat-{name}", Button).press()
                await _until(pilot, until, f"{name}: {chat_status(screen)}")

            def saved():
                return "Answer saved" in chat_status(screen) and not chat.is_busy

            async def refuse():
                """Answer No to the approval, which names the Studio output."""
                message = app.screen.query_one(".dialog-message", Static)
                assert "Studio output" in str(message.render())
                app.screen.query_one("#cancel-button", Button).press()
                await _until(
                    pilot,
                    lambda: app.screen is screen and not chat.is_busy,
                    "refused transfer",
                )

            def asked():
                return bool(app.screen.query("#cancel-button"))

            screen.query_one("#research-chat-provider", Input).value = "fixture"
            screen.query_one("#research-chat-model", Input).value = "model"
            screen.query_one("#research-chat-mode", Select).value = "general"
            provider.egress = "public_network"
            await press("send", asked)
            await refuse()
            assert provider.requests == [] and composer.text == draft

            provider.egress = "on_device"
            await press("send", saved)
            assert composer.text == ""

            # Regenerating it, and asking something else, on a remote provider.
            provider.egress = "public_network"
            await press("regenerate", asked)
            await refuse()
            assert len(provider.requests) == 1
            composer.load_text("Hello")
            await press("send", lambda: len(provider.requests) == 2 and saved())
            assert [row["content"] for row in provider.requests[-1]] == ["Hello"]
            assert "were not sent" in chat_status(screen)


async def test_a_kept_answer_is_shown_when_the_next_question_fails(
    tmp_path, monkeypatch
):
    app, _db, provider = build_research_app(tmp_path, monkeypatch)
    save = ChatPersistenceService.create_message

    def unavailable(self, *, sender, **values):
        if sender == "assistant":
            raise OSError("disk is busy")
        return save(self, sender=sender, **values)

    monkeypatch.setattr(ChatPersistenceService, "create_message", unavailable)
    with patch_app_global("get_cli_setting", side_effect=_settings_without_splash):
        async with app.run_test(size=(160, 40)) as pilot:
            screen, composer = await open_chat(app, pilot)
            chat = screen.query_one("#research-chat-pane")
            screen.query_one("#research-chat-provider", Input).value = "fixture"
            screen.query_one("#research-chat-model", Input).value = "model"
            send = screen.query_one("#research-chat-send", Button)
            composer.load_text("First question")
            send.press()
            await _until(
                pilot,
                lambda: has_unsaved_chat_answer(app) and not chat.is_busy,
                "answer without a row",
            )
            composer.load_text("Second question")
            send.press()
            await _until(
                pilot, lambda: "Choose Retry" in chat_status(screen), "refusal"
            )
            await _until(pilot, lambda: not chat.is_busy, "ready")
            assert composer.text == "Second question" and len(provider.requests) == 1

            monkeypatch.setattr(ChatPersistenceService, "create_message", save)
            provider.answer = " "
            send.press()
            transcript = screen.query_one("#research-chat-transcript", ListView)
            await _until(
                pilot,
                lambda: len(provider.requests) == 2 and not chat.is_busy,
                "second answer",
            )
            assert [item.row["content"] for item in transcript.children] == [
                "First question",
                "Evidence-aware answer.",
            ]
            assert composer.text == "Second question"
