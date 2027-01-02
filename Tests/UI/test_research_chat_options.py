"""Research Chat: options, retries and long conversations behave as they read."""

import asyncio
from types import SimpleNamespace

import pytest
from textual.widgets import Button, Input, ListView, Select, Static, TextArea

from Tests.app_module_patches import patch_app_global
from Tests.UI.library_quit_guard_support import _settings_without_splash, _until
from Tests.UI.test_research_chat_messages import send_question
from Tests.UI.test_research_chat_recovery import chat_status, reload_chat
from Tests.UI.test_research_chat_region import build_research_app, open_chat
from tldw_chatbook.Research_Workspace.chat_models import (
    ResearchChatStaleError,
    ResearchRetrievalSettings,
)
from tldw_chatbook.Research_Workspace.layout_state import ResearchPanePreferences
from tldw_chatbook.Research_Workspace.overlay_store import ResearchChatPreferences

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]


@pytest.fixture
def research(tmp_path, monkeypatch):
    app, db, provider = build_research_app(tmp_path, monkeypatch)
    with patch_app_global("get_cli_setting", side_effect=_settings_without_splash):
        yield app, db, provider


def control(screen, name, kind=Button):
    return screen.query_one(f"#research-chat-{name}", kind)


def titles(screen):
    return [str(label) for label, _ in control(screen, "session", Select)._options[1:]]


async def ask(screen, pilot, question, *, until=None):
    """Send a question and wait for its answer, or for ``until`` in the status."""
    chat = screen.query_one("#research-chat-pane")
    control(screen, "provider", Input).value = "fixture"
    control(screen, "model", Input).value = "model"
    chat._composer.load_text(question)
    control(screen, "send").press()
    await _until(
        pilot,
        lambda: (until or "Answer saved") in chat_status(screen) and not chat.is_busy,
        f"status: {until or 'Answer saved'}",
    )
    return chat


async def test_refreshing_the_open_workspace_keeps_the_running_answer(research):
    app, db, provider = research
    provider.hold = True
    async with app.run_test(size=(160, 40)) as pilot:
        screen, composer = await open_chat(app, pilot)
        control(screen, "provider", Input).value = "fixture"
        control(screen, "model", Input).value = "model"
        composer.load_text("What changed?")
        control(screen, "send").press()
        await asyncio.wait_for(provider.started.wait(), 8)

        app.workspace_registry_service.update_workspace_metadata(
            "study", name="Renamed group", description=""
        )
        await screen._refresh_workspace_catalog(screen.controller.selected_ref)
        name = screen.query_one("#research-workspace-selection", Static)
        assert "Renamed group" in str(name.render())

        control(screen, "stop").press()
        transcript = control(screen, "transcript", ListView)
        await _until(pilot, lambda: len(transcript.children) == 2, "saved answer shown")
        await _until(pilot, lambda: "Stopped" in chat_status(screen), "final status")
        assert composer.text == "" and control(screen, "retry").disabled


async def test_a_conversation_is_named_after_its_first_question(research):
    app, db, _ = research
    async with app.run_test(size=(160, 40)) as pilot:
        screen, composer = await open_chat(app, pilot)
        await ask(screen, pilot, "How much coral\ncover [b]was[/b] lost?")
        chat = await ask(screen, pilot, "And why?")
        assert titles(screen) == ["How much coral cover [b]was[/b] lost?"]

        control(screen, "new").press()
        await _until(
            pilot, lambda: "New conversation" in chat_status(screen), "new conversation"
        )
        await _until(pilot, lambda: not chat.is_busy, "ready")
        assert len(control(screen, "transcript", ListView).children) == 0
        # Leaving with a draft for it does not put that draft in the old one.
        composer.load_text("An unsent opening")
        assert await chat.flush_pending_chat()
        await reload_chat(pilot, chat)
        assert composer.text == "An unsent opening" and chat.conversation_id == ""

        await ask(screen, pilot, "word " * 40)
        assert len(titles(screen)) == 2
        assert (
            titles(screen)[0].startswith("word word") and len(titles(screen)[0]) <= 60
        )


async def test_a_lost_create_reply_is_retried_with_the_same_operation(research):
    app, db, _ = research
    async with app.run_test(size=(160, 40)) as pilot:
        screen, _ = await open_chat(app, pilot)
        chat = screen.query_one("#research-chat-pane")
        port, operations = chat._port(chat.ref), []
        create = port.create_chat_session

        async def loses_the_first_reply(ref, request):
            operations.append(request.operation_id)
            if len(operations) == 1:
                raise ConnectionError("reply lost")
            return await create(ref, request)

        port.create_chat_session = loses_the_first_reply
        await ask(screen, pilot, "First?", until="could not complete")
        await ask(screen, pilot, "First?")
        control(screen, "new").press()
        await _until(pilot, lambda: chat.conversation_id == "", "new conversation")
        await _until(pilot, lambda: not chat.is_busy, "ready")
        await ask(screen, pilot, "First?")
        assert operations[0] == operations[1] != operations[2]


async def test_retry_reads_changed_sources_again(research):
    app, _, _ = research
    async with app.run_test(size=(160, 40)) as pilot:
        screen, _ = await open_chat(app, pilot)
        chat = screen.query_one("#research-chat-pane")
        port, sent = chat._port(chat.ref), []
        send = port.send_chat_turn

        async def stale_once(request, *args):
            sent.append(request)
            if len(sent) == 1:
                raise ResearchChatStaleError("Selected sources changed. Retry")
            return await send(request, *args)

        port.send_chat_turn = stale_once
        await ask(screen, pilot, "What changed?", until="Selected sources changed")
        control(screen, "retry").press()
        await _until(pilot, lambda: "Answer saved" in chat_status(screen), "retried")
        assert sent[0].turn_id != sent[1].turn_id


async def test_unusable_options_are_explained_before_anything_is_created(research):
    app, _, provider = research
    async with app.run_test(size=(160, 40)) as pilot:
        screen, composer = await open_chat(app, pilot)
        threshold = control(screen, "threshold", Input)
        await _until(pilot, lambda: threshold.disabled, "no score threshold with FTS")
        top_k = control(screen, "top-k", Input)
        for value in ("", "0", "51"):
            top_k.value = value
            await ask(screen, pilot, "Again?", until="whole number between 1 and 50")
            control(screen, "retrieval", Select).value = "semantic"
            await _until(pilot, lambda: not threshold.disabled, "score threshold")
            top_k.value, threshold.value = "5", "2"
            await ask(screen, pilot, "Again?", until="between 0 and 1")
            control(screen, "retrieval", Select).value = "fts"
            await _until(pilot, lambda: threshold.disabled, "no score threshold")
        assert screen.query_one("#research-chat-pane")._sessions == ()


async def test_a_regenerate_that_cannot_run_leaves_no_empty_branch(research):
    app, _, _ = research
    async with app.run_test(size=(160, 40)) as pilot:
        screen, _ = await open_chat(app, pilot)
        chat = await ask(screen, pilot, "First?")
        before = len(chat._sessions)
        top_k = control(screen, "top-k", Input)
        top_k.value = ""
        chat._status("")
        control(screen, "regenerate").press()
        await _until(
            pilot, lambda: "whole number" in chat_status(screen), "refused regenerate"
        )
        await _until(pilot, lambda: not chat.is_busy, "ready")
        assert len(chat._sessions) == before
        top_k.value = "5"
        control(screen, "regenerate").press()
        await _until(
            pilot, lambda: "Answer saved" in chat_status(screen), "regenerated"
        )
        assert len(chat._sessions) == before + 1
        assert titles(screen)[0] == "Branch of First?"


async def test_stop_works_while_the_provider_is_resolved(research):
    app, _, provider = research
    async with app.run_test(size=(160, 40)) as pilot:
        screen, composer = await open_chat(app, pilot)
        chat = screen.query_one("#research-chat-pane")
        port, resolving = chat._port(chat.ref), asyncio.Event()

        async def stalls(*_args):
            resolving.set()
            await asyncio.Event().wait()

        port.resolve_chat_route = stalls
        composer.load_text("Anyone there?")
        control(screen, "send").press()
        await asyncio.wait_for(resolving.wait(), 8)
        control(screen, "stop").press()
        await _until(pilot, lambda: "Stopped" in chat_status(screen), "stopped")
        await _until(pilot, lambda: not chat.is_busy, "ready")
        assert composer.text == "Anyone there?" and provider.requests == []


async def test_earlier_messages_of_a_long_conversation_can_be_shown(research):
    app, db, _ = research
    async with app.run_test(size=(160, 40)) as pilot:
        screen, composer = await open_chat(app, pilot)
        await send_question(screen, composer, pilot)
        chat = screen.query_one("#research-chat-pane")
        row = screen.query_one("#research-chat-earlier-row")
        assert not row.display
        for index in range(103):
            db.add_message(
                {
                    "conversation_id": chat.conversation_id,
                    "sender": "user",
                    "content": f"Message {index}",
                }
            )
        await reload_chat(pilot, chat)
        transcript = control(screen, "transcript", ListView)
        assert row.display and len(transcript.children) == 100
        latest = transcript.highlighted_child.row["id"]

        control(screen, "earlier").press()
        await _until(
            pilot, lambda: "Earlier messages loaded" in chat_status(screen), "earlier"
        )
        await _until(pilot, lambda: not chat.is_busy, "ready")
        shown = [item.row["content"] for item in transcript.children]
        assert len(shown) == 105 and shown[0] == "Please answer briefly"
        assert shown[-1] == "Message 102"
        assert transcript.highlighted_child.row["id"] == latest
        assert not row.display


async def test_each_workspace_keeps_its_chat_options(research):
    app, _, _ = research
    app.app_config = {
        **app.app_config,
        "chat_defaults": {"provider": "configured", "model": "default-model"},
    }
    async with app.run_test(size=(160, 40)) as pilot:
        screen, _ = await open_chat(app, pilot)
        assert control(screen, "provider", Input).value == "configured"
        assert control(screen, "model", Input).value == "default-model"

        chosen = {
            ("mode", Select): "general",
            ("provider", Input): "fixture",
            ("model", Input): "small",
            ("retrieval", Select): "semantic",
            ("top-k", Input): "9",
            ("threshold", Input): "0.25",
        }
        for (name, kind), value in chosen.items():
            control(screen, name, kind).value = value
        await pilot.press("ctrl+1")
        await _until(pilot, lambda: app.current_tab == "home", "left Research")
        await pilot.press("f5")
        screen, _ = await open_chat(app, pilot)
        for (name, kind), value in chosen.items():
            assert control(screen, name, kind).value == value, name


async def test_hybrid_does_not_apply_or_show_a_remembered_threshold(research):
    app, _, _ = research
    async with app.run_test(size=(160, 40)) as pilot:
        screen, _ = await open_chat(app, pilot)
        chat = screen.query_one("#research-chat-pane")
        saved = chat.overlay_store.load(chat.ref)
        chat.overlay_store.save(
            chat.ref,
            saved.preferences if saved else ResearchPanePreferences(),
            expected_revision=saved.revision if saved else 0,
            chat_preferences=ResearchChatPreferences(
                "auto",
                "fixture",
                "model",
                ResearchRetrievalSettings(mode="hybrid", threshold=0.25),
            ),
        )
        await reload_chat(pilot, chat)
        threshold = control(screen, "threshold", Input)
        await _until(pilot, lambda: threshold.disabled, "no score threshold")
        assert control(screen, "retrieval", Select).value == "hybrid"
        assert (threshold.value, threshold.placeholder) == (
            "",
            "Threshold: Vector only",
        )
        assert chat._retrieval_options().threshold is None


async def test_chat_says_why_the_provider_is_not_ready(research, monkeypatch):
    app, _, provider = research

    async def unreachable(selection):
        return SimpleNamespace(
            ready=False,
            model=selection.explicit_model,
            visible_copy="Provider blocked: llama.cpp server is not reachable at "
            "http://127.0.0.1:9099. Start llama.cpp.",
        )

    monkeypatch.setattr(provider, "resolve_for_send", unreachable)
    async with app.run_test(size=(160, 40)) as pilot:
        screen, _ = await open_chat(app, pilot)
        await ask(
            screen, pilot, "Ready?", until="not reachable at http://127.0.0.1:9099"
        )


async def test_research_uses_the_configured_llama_cpp_address(tmp_path, monkeypatch):
    app, _, provider = build_research_app(tmp_path, monkeypatch)
    monkeypatch.delenv("TLDW_CONSOLE_LLAMA_CPP_BASE_URL", raising=False)
    monkeypatch.setattr(
        "tldw_chatbook.Chat.console_runtime._provider_config_for_app",
        lambda _app: {
            "api_settings": {
                "llama_cpp": {"api_url": "http://127.0.0.1:8080/completion"}
            }
        },
    )
    addresses, resolve = [], provider.resolve_for_send

    async def recorded(selection):
        addresses.append((selection.provider, selection.base_url))
        return await resolve(selection)

    monkeypatch.setattr(provider, "resolve_for_send", recorded)
    with patch_app_global("get_cli_setting", side_effect=_settings_without_splash):
        async with app.run_test(size=(160, 40)) as pilot:
            screen, composer = await open_chat(app, pilot)
            screen.query_one("#research-chat-provider", Input).value = "llama_cpp"
            screen.query_one("#research-chat-model", Input).value = "model"
            screen.query_one("#research-chat-mode", Select).value = "general"
            composer.load_text("Please answer briefly")
            screen.query_one("#research-chat-send", Button).press()
            await _until(
                pilot, lambda: "Answer saved" in chat_status(screen), "saved answer"
            )
            chat = [row for row in addresses if row[0] == "llama_cpp"]
            assert set(chat) == {("llama_cpp", "http://127.0.0.1:8080")}

            before = len(addresses)
            screen.query_one("#research-studio-provider", Input).value = "llama_cpp"
            screen.query_one("#research-studio-model", Input).value = "model"
            screen.query_one("#research-studio-check-route", Button).press()
            await _until(
                pilot,
                lambda: ("llama_cpp", "http://127.0.0.1:8080") in addresses[before:],
                "Studio route",
            )


async def test_a_cut_off_answer_is_marked_in_the_status_and_the_transcript(
    research, monkeypatch
):
    app, _, provider = research
    complete = provider.stream_chat

    async def cut_off(resolution, messages, *, signals):
        async for item in complete(resolution, messages, signals=signals):
            yield item
        signals.token_limit_reached = True

    async with app.run_test(size=(160, 40)) as pilot:
        screen, _ = await open_chat(app, pilot)
        await ask(screen, pilot, "First?")
        monkeypatch.setattr(provider, "stream_chat", cut_off)
        chat = await ask(screen, pilot, "Second?", until="cut off at the provider's")
        await reload_chat(pilot, chat)
        await _until(
            pilot,
            lambda: len(chat.query(".research-chat-message-heading")) == 4,
            "saved answers shown",
        )
        headings = [
            str(heading.render())
            for heading in chat.query(".research-chat-message-heading")
        ]
        assert ["Cut off at the token limit" in text for text in headings] == [
            False,
            False,
            False,
            True,
        ]


async def test_editing_and_deleting_an_earlier_message_keeps_the_place(research):
    app, db, _ = research
    async with app.run_test(size=(160, 40)) as pilot:
        screen, composer = await open_chat(app, pilot)
        await send_question(screen, composer, pilot)
        chat = screen.query_one("#research-chat-pane")
        for index in range(103):
            db.add_message(
                {
                    "conversation_id": chat.conversation_id,
                    "sender": "user",
                    "content": f"Message {index}",
                }
            )
        await reload_chat(pilot, chat)
        transcript = control(screen, "transcript", ListView)
        control(screen, "earlier").press()
        await _until(pilot, lambda: len(transcript.children) == 105, "earlier")
        await _until(pilot, lambda: not chat.is_busy, "ready")

        def place():
            return len(transcript.children), transcript.highlighted_child.row["content"]

        transcript.index = 3
        await _until(pilot, lambda: not control(screen, "edit").disabled, "selected")
        assert place() == (105, "Message 1")
        control(screen, "edit").press()
        save = "#research-chat-edit-save"  # Mounted after the text, one level deeper.
        await _until(pilot, lambda: bool(app.screen.query(save)), "editor")
        app.screen.query_one("#research-chat-edit-body", TextArea).load_text("Revised 1")
        app.screen.query_one(save, Button).press()
        await _until(pilot, lambda: "Message saved" in chat_status(screen), "saved")
        assert place() == (105, "Revised 1")

        await _until(pilot, lambda: not control(screen, "delete").disabled, "ready")
        control(screen, "delete").press()
        await _until(pilot, lambda: bool(app.screen.query("#confirm-button")), "ask")
        app.screen.query_one("#confirm-button", Button).press()
        await _until(pilot, lambda: "Message deleted" in chat_status(screen), "deleted")
        assert place() == (104, "Message 0")

        await _until(pilot, lambda: not control(screen, "undo").disabled, "undo")
        control(screen, "undo").press()
        await _until(pilot, lambda: "restored" in chat_status(screen), "restored")
        assert place() == (105, "Revised 1")
