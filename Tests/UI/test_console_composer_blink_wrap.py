"""Wrapping, tab/grapheme geometry & failed-send restore invariants for ConsoleDraftTextArea."""

from __future__ import annotations

import asyncio
from contextlib import closing

import pytest
from rich.cells import cell_len
from textual.app import App, ComposeResult
from textual.worker import WorkerCancelled

from Tests.UI.app_factory import _build_test_app
from Tests.UI.consolidated_css import APP_STYLESHEETS
from Tests.UI.test_console_native_chat_flow import _persist_console_provider_config
from Tests.UI.test_destination_shells import _wait_for_selector
from Tests.UI.test_product_maturity_gate1_core_loop_screen_adaptation import (
    ConsoleHarness,
)
from tldw_chatbook import config as config_module
from tldw_chatbook.app import TldwCli
from tldw_chatbook.Chat.prompt_history import PromptHistory
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.Widgets.Console.console_composer_bar import ConsoleComposerBar
from tldw_chatbook.Widgets.Console.console_draft_text_area import ConsoleDraftTextArea


def test_retired_static_blink_helpers_are_absent_from_composer_bar() -> None:
    """Task 12 retired the bespoke Static caret/blink/wrap renderer."""
    for retired in (
        "_draft_renderable",
        "_toggle_cursor_blink",
        "_cursor_blink_timer",
        "_draft_render_width",
        "_wrap_draft_line_slices",
        "_display_index_at",
    ):
        assert not hasattr(ConsoleComposerBar, retired)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "draft",
    [
        "hello world",
        "hello world again " * 4,
        "測試 hello world",
        "🧪 hello world",
        "literal ▌ and | hello world",
        "a\tb\nhello world",
    ],
)
async def test_native_draft_editor_renders_without_splitting_graphemes_or_tabs(
    draft: str,
) -> None:
    class _Host(App[None]):
        CSS_PATH = [str(path) for path in APP_STYLESHEETS]

        def compose(self) -> ComposeResult:
            yield ConsoleComposerBar(id="console-native-composer")

    app = _Host()
    async with app.run_test(size=(48, 12)) as pilot:
        composer = app.query_one("#console-native-composer", ConsoleComposerBar)
        editor = composer.query_one("#console-draft-input", ConsoleDraftTextArea)
        composer.load_draft(draft)
        composer.focus()
        await pilot.pause()

        assert editor.content_size.width > 0
        assert editor.text == draft
        assert composer.draft_text() == draft
        for row in range(min(editor.total_visual_lines, editor.size.height)):
            line = editor.render_line(row)
            assert line.cell_length == editor.content_size.width


@pytest.mark.bootstrap_profile
@pytest.mark.parametrize(
    "prefix", ["", "\t", "界\t", "🧪\t", "e\u0301\t", "👩\u200d💻\t", "e\u0301❤️\t"]
)
@pytest.mark.parametrize("size", [(80, 24), (97, 30)])
async def test_failed_enter_restores_draft_without_blink_text_movement(
    monkeypatch, tmp_path, size, prefix
):
    assert config_module.save_setting_to_cli_config("console", "agent_runtime", False)
    app = _build_test_app(user_data_dir=config_module.get_user_data_dir())
    app.console_prompt_history_factory = lambda: PromptHistory(
        tmp_path / "prompt_history.jsonl"
    )
    with closing(CharactersRAGDB(tmp_path / "chat.sqlite", "blink-wrap")) as database:
        console = None
        try:
            app.chachanotes_db = database
            _persist_console_provider_config(
                app,
                provider="openai",
                model="gpt-4.1",
                provider_settings={"api_key": "synthetic-test-key"},
            )
            host = ConsoleHarness(app)
            host.CSS_PATH = TldwCli.CSS_PATH
            async with host.run_test(size=size) as pilot:
                console = host.screen
                await _wait_for_selector(console, pilot, "#console-native-composer")
                for _ in range(50):
                    if getattr(console, "_console_attach_reconciled", True):
                        break
                    await pilot.pause(0.1)
                await pilot.pause(0.1)
                controller = console._ensure_console_chat_controller()
                runtime = console._console_runtime()
                accepted_tasks = []
                accept_turn = runtime.accept_turn
                accept_received = runtime.accept_received_intent

                def capture_turn(request, **kwargs):
                    turn_id = accept_turn(request, **kwargs)
                    accepted_tasks.append(runtime._turn_custody[turn_id].task)
                    return turn_id

                def capture_received(intent, **kwargs):
                    turn_id = accept_received(intent, **kwargs)
                    accepted_tasks.append(runtime._turn_custody[turn_id].task)
                    return turn_id

                monkeypatch.setattr(runtime, "accept_turn", capture_turn)
                monkeypatch.setattr(runtime, "accept_received_intent", capture_received)

                async def fail_resolution(selection):
                    raise ValueError("Synthetic validation interruption")

                monkeypatch.setattr(
                    controller.provider_gateway, "resolve_for_send", fail_resolution
                )
                composer = console._console_composer_or_none()
                editor = composer.query_one("#console-draft-input", ConsoleDraftTextArea)
                width = composer.draft_viewport_width()
                prefix_width = cell_len(prefix.expandtabs(8))
                draft = prefix + "x" * max(1, width - prefix_width - 6) + " world"
                composer.load_draft(draft)
                composer.focus()
                await pilot.pause()
                await pilot.press("enter")
                for _ in range(100):
                    if accepted_tasks:
                        break
                    await pilot.pause(0.05)
                for worker in list(host.workers):
                    try:
                        await asyncio.wait_for(worker.wait(), timeout=10)
                    except WorkerCancelled:
                        if worker.group not in {
                            "console-sync",
                            "console-attach-reconciliation",
                            "console-prompt-history",
                            "console-transcript-sync",
                        }:
                            raise
                assert len(accepted_tasks) == 1
                with pytest.raises(
                    ValueError, match="Synthetic validation interruption"
                ):
                    await asyncio.wait_for(accepted_tasks[0], timeout=10)
                async with asyncio.timeout(5):
                    while console._console_transcript_sync_timer is not None:
                        await pilot.pause(0.05)
                # Under TASK-33621.20 received-intent custody, a pre-acceptance
                # refusal keeps the live draft in the composer rather than
                # clearing it before durable admission.
                assert composer.draft_text() == draft
                session_id = controller.store.active_session_id
                (recovery,) = runtime.recoveries_for_session(session_id)
                assert recovery.session_id == session_id
                assert recovery.draft == draft
                await console._prompt_queue.handle_primary_intent(
                    session_id,
                    action=f"turn-recovery:restore:{recovery.turn_id}",
                    expected_revision=controller.lifecycle_impact(
                        session_id=session_id
                    ).revision,
                )
                assert runtime.recoveries_for_session(session_id) == ()
                assert composer.draft_text() == draft
                assert editor.text == draft
                assert controller.run_state.is_send_allowed
                assert console._console_transcript_sync_timer is None

                await pilot.pause()
                rendered = "\n".join(
                    editor.render_line(row).text
                    for row in range(editor.size.height)
                )
                assert "world" in rendered
                assert editor.total_visual_lines >= 1
                assert composer.draft_text() == draft
                if "❤️" in prefix:
                    composer.set_cursor_index(2)
                    await pilot.pause()
                    composer.insert_text("!")
                    assert composer.draft_text() == draft[:2] + "!" + draft[2:]
        finally:
            if console is not None:
                await console._console_runtime().dispose()
            try:
                with database.quiesce_connections(timeout_seconds=5):
                    assert database.registered_connection_count() == 0
            finally:
                await asyncio.to_thread(app.ui_responsiveness_monitor.close)
