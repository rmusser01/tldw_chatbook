"""Focused regression tests for Library UX audit P1 fixes (LIB-08 through LIB-20)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from textual.app import App, ComposeResult
from textual.widgets import Button, Input, ListView

from tldw_chatbook.Library.ingest_preflight import analyze_path
from tldw_chatbook.Library.library_ingest_state import (
    IngestJobState,
    LibraryIngestJob,
    ingest_progress_action_signature,
)
from tldw_chatbook.Library.library_shell_state import (
    LIBRARY_ROW_ARTIFACTS_ALL,
    LIBRARY_ROW_ARTIFACTS_DREAMS,
    LIBRARY_ROW_BROWSE_COLLECTIONS,
    LIBRARY_ROW_BROWSE_SKILLS,
    LIBRARY_ROW_CREATE_FLASHCARDS,
    LIBRARY_ROW_CREATE_QUIZZES,
    LIBRARY_ROW_CREATE_STUDY,
)
from tldw_chatbook.UI.Library_Modules.library_safety_helpers import (
    confirm_export_overwrite_if_needed,
    confirm_highlight_delete,
    format_artifact_action_error,
    remember_export_dialog_folder,
    resolve_export_dialog_location,
)
from tldw_chatbook.UI.Library_Modules.screen_constants import (
    _LIBRARY_HELP_SURFACE_LABELS,
    _LIBRARY_SLASH_CANVAS_FILTERS,
)
from tldw_chatbook.UI.Screens.artifacts_dreams_goals_modal import DreamsGoalsModal
from tldw_chatbook.UI.Screens.artifacts_dreams_modal import DreamsStoryModal
from tldw_chatbook.UI.Screens.library_screen import LibraryScreen
from tldw_chatbook.Widgets.Library.library_conversation_reader import (
    LibraryConversationReader,
)
from tldw_chatbook.Widgets.Library.library_review_set_picker import (
    LibraryReviewSetPickerDialog,
)
from tldw_chatbook.Widgets.Library.prompt_delete_confirmation_modal import (
    PromptDeleteConfirmationModal,
    PromptDeleteItem,
    PromptDeleteRequest,
)
from tldw_chatbook.Widgets.Prompts.prompt_block_editor import PromptBlockEditor


def test_lib16_library_screen_bundled_css_retired_and_warning_tokens_readable() -> None:
    """LIB-16: feature sheets use readable AA warning tokens and tokenized hub styles."""
    repo_root = Path(__file__).resolve().parents[2]
    panels = (
        repo_root / "tldw_chatbook/css/features/_library_panels.tcss"
    ).read_text(encoding="utf-8")
    assert "color: $ds-status-warning;" not in panels
    assert ".library-skill-field-hint" in panels
    library_css = (
        repo_root / "tldw_chatbook/css/features/_library.tcss"
    ).read_text(encoding="utf-8")
    assert ".library-hub-spacer" in library_css
    assert "Button.library-hub-action" in library_css


def test_lib17_slash_filters_and_f1_surface_titles_cover_all_routes() -> None:
    """LIB-17: / filters include Skills & Collections; F1 titles include Artifacts & Study."""
    assert _LIBRARY_SLASH_CANVAS_FILTERS[LIBRARY_ROW_BROWSE_SKILLS] == "#library-skills-filter"
    assert _LIBRARY_SLASH_CANVAS_FILTERS[LIBRARY_ROW_BROWSE_COLLECTIONS] == "#library-collections-filter"
    for row_id in (
        LIBRARY_ROW_ARTIFACTS_ALL,
        LIBRARY_ROW_ARTIFACTS_DREAMS,
        LIBRARY_ROW_CREATE_STUDY,
        LIBRARY_ROW_CREATE_FLASHCARDS,
        LIBRARY_ROW_CREATE_QUIZZES,
    ):
        assert _LIBRARY_HELP_SURFACE_LABELS.get(row_id)


def test_lib10_artifact_action_error_uses_human_kind_and_action() -> None:
    """LIB-10: Artifact action errors name actual kind and readable verb."""
    msg = format_artifact_action_error(SimpleNamespace(source="chatbook"), "console")
    assert "open in Console" in msg
    assert "Chatbook" in msg
    assert "report" not in msg

    dream_msg = format_artifact_action_error(SimpleNamespace(source="dream"), "unkeep")
    assert "remove from kept" in dream_msg
    assert "Dream" in dream_msg


def test_lib12_export_folder_memory_helper(tmp_path: Path) -> None:
    """LIB-12: Export remembers the last chosen destination folder for the session."""
    target = tmp_path / "bundle.zip"
    screen = SimpleNamespace(app=SimpleNamespace())
    remember_export_dialog_folder(screen, target)
    assert resolve_export_dialog_location(screen) == str(tmp_path)


def test_lib13_prompt_delete_modal_dirty_copy_honest_about_undo() -> None:
    """LIB-13: Dirty prompt delete copy states Undo restores only the last saved version."""
    req = PromptDeleteRequest(
        items=(PromptDeleteItem(name="System", artifact_type="prompt"),),
        dirty=True,
        fingerprint="fp",
    )
    modal = PromptDeleteConfirmationModal(req)
    body = modal._body_copy()
    assert "last saved version" in body
    assert "unsaved edits will not be restored" in body


def test_lib19_url_preflight_discloses_unchecked_when_probe_off(monkeypatch: pytest.MonkeyPatch) -> None:
    """LIB-19: URL preflight explicitly discloses reachability is checked on import when probe is off."""
    monkeypatch.setattr(
        "tldw_chatbook.Library.ingest_preflight.url_probe_enabled", lambda: False
    )
    res = analyze_path("https://example.com/article")
    assert res.total_files == 1
    assert any("checked on import" in str(w.get("hint", "")).lower() for w in res.warnings)


def test_lib19_local_queued_and_parsing_non_stt_jobs_can_cancel() -> None:
    """LIB-19: Local QUEUED and non-STT PARSING jobs expose Cancel and transition cleanly."""
    queued = LibraryIngestJob(
        job_id="j-q",
        source_path="/tmp/doc.pdf",
        detected_type="pdf",
        state=IngestJobState.QUEUED,
        origin="local",
    )
    parsing = LibraryIngestJob(
        job_id="j-p",
        source_path="/tmp/doc.pdf",
        detected_type="pdf",
        state=IngestJobState.PARSING,
        origin="local",
    )
    assert ingest_progress_action_signature(queued) == (True, False)
    assert ingest_progress_action_signature(parsing) == (True, False)

    registry = MagicMock()
    registry.get_job.return_value = queued
    registry.mark_cancelled.return_value = queued
    from tldw_chatbook.app_ingest_queue import LibraryIngestQueueMixin

    app = SimpleNamespace(
        library_ingest_jobs=registry,
        _ingest_local_stt_jobs={},
        _ingest_parsed_payloads={"j-q": {"raw": 1}},
        _top_up_ingest_parse_pool=MagicMock(),
    )
    assert LibraryIngestQueueMixin.cancel_local_ingest_job(app, "j-q") is True
    assert "j-q" not in app._ingest_parsed_payloads
    registry.mark_cancelled.assert_called_once()


def test_lib19_cancelled_parsing_ingest_ignores_late_worker_completion() -> None:
    """PR #4026 #7: Late parse completion cannot overwrite CANCELLED or stash orphaned payloads."""
    from tldw_chatbook.app_ingest_queue import LibraryIngestQueueMixin

    cancelled_job = LibraryIngestJob(
        job_id="j-p",
        source_path="/tmp/doc.pdf",
        detected_type="pdf",
        state=IngestJobState.CANCELLED,
        origin="local",
    )
    registry = MagicMock()
    registry.get_job.return_value = cancelled_job
    top_up = MagicMock()
    queue_start = MagicMock()
    app = SimpleNamespace(
        _ingest_shutdown=False,
        _ingest_parse_pool_generation=1,
        _ingest_parse_jobs_by_generation={1: {"j-p", "j-p2"}},
        _ingest_parsed_payloads={},
        library_ingest_jobs=registry,
        _start_library_ingest_queue_if_idle=queue_start,
        _top_up_ingest_parse_pool=top_up,
    )

    LibraryIngestQueueMixin._on_ingest_parse_complete(
        app, 1, "j-p", {"ok": False, "error": "boom"}
    )
    registry.mark_failed.assert_not_called()
    registry.mark_skipped.assert_not_called()
    assert "j-p" not in app._ingest_parsed_payloads

    LibraryIngestQueueMixin._on_ingest_parse_complete(
        app, 1, "j-p2", {"ok": True, "payload": {"chunks": [1]}}
    )
    assert "j-p2" not in app._ingest_parsed_payloads
    queue_start.assert_not_called()
    assert top_up.call_count == 2


@pytest.mark.asyncio
async def test_lib08_conversations_find_bar_collapsed_by_default_and_toggles() -> None:
    """LIB-08: Conversations reader Find bar stays collapsed until toggled."""
    from tldw_chatbook.Library.library_conversation_reader_state import (
        ConversationReaderState,
    )

    state = ConversationReaderState(
        selected_id="c1",
        loaded_id="c1",
        mode="read",
        complete=True,
    )

    class _Host(App[None]):
        def compose(self) -> ComposeResult:
            yield LibraryConversationReader(state, id="reader")

    app = _Host()
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        reader = app.query_one("#reader", LibraryConversationReader)
        find = reader.query_one("#library-conversation-reader-find", Input)
        assert find.display is False
        assert reader.toggle_find_bar(True) is True
        await pilot.pause()
        assert find.display is True
        assert find.has_focus
        find.value = "needle"
        reader.state = ConversationReaderState(
            selected_id="c1",
            loaded_id="c1",
            mode="read",
            complete=True,
            find_query="needle",
        )
        assert reader.toggle_find_bar(False) is False
        await pilot.pause()
        assert find.display is False
        assert find.value == ""


@pytest.mark.asyncio
async def test_lib09_prompt_block_editor_hides_duplicate_save_menu_when_host_owned() -> None:
    """LIB-09: PromptBlockEditor hides duplicate Save dropdown when Library owns lifecycle."""
    from tldw_chatbook.Prompt_Management.prompt_artifact_models import (
        BlockArtifactDefinition,
        PromptLane,
    )
    from tldw_chatbook.Widgets.Prompts.prompt_block_editor_state import (
        PromptBlockEditorState,
    )

    state = PromptBlockEditorState.from_definition(
        artifact_type="prompt",
        definition=BlockArtifactDefinition(
            kind="block_prompt",
            schema_version=2,
            lanes=(PromptLane(id="system", blocks=()), PromptLane(id="user", blocks=())),
        ),
    )

    class _Host(App[None]):
        def compose(self) -> ComposeResult:
            yield PromptBlockEditor(
                state,
                host_owned_lifecycle=True,
                id="pbe",
            )

    app = _Host()
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        editor = app.query_one("#pbe", PromptBlockEditor)
        menu = app.query_one("#prompt-editor-save-menu")
        assert menu.display is False
        assert editor.check_action("save_menu", ()) is False


@pytest.mark.asyncio
async def test_lib20_review_set_picker_fits_60x24() -> None:
    """LIB-20: LibraryReviewSetPickerDialog stays inside 60x24 with no off-screen buttons."""
    class _Host(App[None]):
        def on_mount(self) -> None:
            self.push_screen(
                LibraryReviewSetPickerDialog(
                    rows=[("s1", "Weekly papers", "2 of 5", True)]
                )
            )

    app = _Host()
    async with app.run_test(size=(60, 24)) as pilot:
        await pilot.pause()
        dialog = app.screen.query_one("#library-review-set-picker-dialog")
        assert dialog.region.right <= 60
        dismiss = app.screen.query_one("#library-review-set-dismiss-0", Button)
        assert dismiss.region.right <= 60


@pytest.mark.asyncio
async def test_lib20_dreams_goals_modal_silent_a_and_post_submit_list_focus() -> None:
    """LIB-20: DreamsGoalsModal silently focuses input on 'a' and returns focus to list after submit."""
    rows: list[dict[str, object]] = []
    db = MagicMock()
    db.list_profile.side_effect = lambda: list(rows)

    def _upsert(facet: str, text: str, **kwargs: object) -> None:
        rows.append({"id": len(rows) + 1, "facet": facet, "text": text, "searchable": 1})

    db.upsert_profile_entry.side_effect = _upsert

    class _Host(App[None]):
        def on_mount(self) -> None:
            self.push_screen(
                DreamsGoalsModal(dreams_db_getter=lambda: db, on_changed=lambda: None)
            )

    app = _Host()
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        modal = app.screen
        assert modal.query("#dgm-add-button")
        notices: list[str] = []
        modal.notify = lambda msg, **kw: notices.append(str(msg))  # type: ignore[method-assign]
        modal.action_add()
        await pilot.pause()
        assert modal.query_one("#dgm-new-goal", Input).has_focus
        assert notices == []
        modal.query_one("#dgm-new-goal", Input).value = "Learn Rust"
        await pilot.press("enter")
        await pilot.pause()
        assert modal.query_one("#dgm-goals", ListView).has_focus


@pytest.mark.asyncio
async def test_lib20_dreams_story_modal_exposes_goals_button_and_llm_untrack() -> None:
    """LIB-20: DreamsStoryModal exposes Goals & privacy button and Untrack for active LLM watches."""
    db = MagicMock()
    db.find_tracked_by_story.return_value = {"id": 99}
    story = {
        "id": 7,
        "title": "Synthesis",
        "url": "dreams://llm/synthesis",
        "summary": "Summary",
        "kept": False,
    }

    class _Host(App[None]):
        def on_mount(self) -> None:
            self.push_screen(
                DreamsStoryModal(
                    story,
                    dreams_db_getter=lambda: db,
                    capture_backend_getter=lambda: None,
                    on_changed=lambda: None,
                )
            )

    app = _Host()
    async with app.run_test(size=(90, 30)) as pilot:
        await pilot.pause()
        assert app.screen.query("#dsm-goals-button")
        assert app.screen.query("#dsm-untrack-button")


@pytest.mark.asyncio
async def test_lib12_confirm_export_overwrite_mounts_dialog_cancel_and_replace(
    tmp_path: Path,
) -> None:
    """PR #4026 #1/#28: confirm_export_overwrite_if_needed mounts ConfirmationDialog safely."""
    existing = tmp_path / "existing.zip"
    existing.write_bytes(b"zip")
    dangling = tmp_path / "dangling.zip"
    dangling.symlink_to(tmp_path / "missing-target.zip")
    proceeded: list[str] = []

    class _Host(App[None]):
        pass

    app = _Host()
    async with app.run_test(size=(90, 30)) as pilot:
        await pilot.pause()
        confirm_export_overwrite_if_needed(
            app.screen, str(existing), lambda: proceeded.append("replace")
        )
        await pilot.pause()
        assert app.screen.has_class("destructive-confirm")
        app.screen.query_one("#cancel-button", Button).press()
        await pilot.pause()
        assert proceeded == []

        confirm_export_overwrite_if_needed(
            app.screen, str(dangling), lambda: proceeded.append("dangling-replace")
        )
        await pilot.pause()
        assert app.screen.has_class("destructive-confirm")
        app.screen.query_one("#confirm-button", Button).press()
        await pilot.pause()
        assert proceeded == ["dangling-replace"]


@pytest.mark.asyncio
async def test_lib13_confirm_highlight_delete_mounts_dialog_cancel_and_delete() -> None:
    """PR #4026 #1: confirm_highlight_delete mounts ConfirmationDialog safely."""
    deleted: list[str] = []

    class _Host(App[None]):
        pass

    app = _Host()
    async with app.run_test(size=(90, 30)) as pilot:
        await pilot.pause()
        confirm_highlight_delete(app.screen, lambda: deleted.append("cancel-check"))
        await pilot.pause()
        assert app.screen.has_class("destructive-confirm")
        app.screen.query_one("#cancel-button", Button).press()
        await pilot.pause()
        assert deleted == []

        confirm_highlight_delete(app.screen, lambda: deleted.append("confirmed"))
        await pilot.pause()
        app.screen.query_one("#confirm-button", Button).press()
        await pilot.pause()
        assert deleted == ["confirmed"]


@pytest.mark.asyncio
async def test_lib13_collections_highlight_delete_uses_screen_run_worker() -> None:
    """PR #4026 #2: Collections highlight delete schedules worker on self._screen."""
    from tldw_chatbook.UI.Library_Modules.library_collections_controller import (
        LibraryCollectionsController,
    )

    scheduled: list[object] = []

    class _Host(App[None]):
        pass

    app = _Host()
    async with app.run_test(size=(90, 30)) as pilot:
        await pilot.pause()
        screen_proxy = SimpleNamespace(
            app=app,
            run_worker=lambda coro: (scheduled.append(coro), coro.close()),
        )
        controller = object.__new__(LibraryCollectionsController)
        controller._screen = screen_proxy
        coll_state = SimpleNamespace(
            highlights=[SimpleNamespace(highlight_id="h1", quote="q")],
            selected_highlight_id="h1",
        )
        controller._collections_state_accessor = lambda: coll_state
        controller._library_collections_capture_controller_accessor = lambda: object()
        controller._library_collection_loaded_capture = lambda: SimpleNamespace(
            identity=SimpleNamespace(capture_id="c1")
        )

        event = SimpleNamespace(
            stop=lambda: None,
            button=SimpleNamespace(highlight_id="h1"),
        )
        await LibraryCollectionsController.delete_library_collection_capture_highlight(
            controller, event
        )
        await pilot.pause()
        app.screen.query_one("#confirm-button", Button).press()
        await pilot.pause()
        assert len(scheduled) == 1


@pytest.mark.asyncio
async def test_lib14_skill_preview_escape_scoped_to_skills_route() -> None:
    """PR #4026 #3: Built-in skill preview Escape exits preview and never poisons other routes."""
    from tldw_chatbook.Library.library_shell_state import LIBRARY_ROW_BROWSE_MEDIA

    exited: list[bool] = []

    async def _fake_exit() -> None:
        exited.append(True)

    fake_screen = SimpleNamespace(
        _library_selected_row_id=LIBRARY_ROW_BROWSE_SKILLS,
        _skills_state=SimpleNamespace(view="preview", more_actions_open=False),
        _exit_library_skill_editor_guarded=_fake_exit,
    )
    fake_screen._library_skill_editor_active = (
        lambda: LibraryScreen._library_skill_editor_active(fake_screen)
    )
    fake_screen._library_skill_preview_active = (
        lambda: LibraryScreen._library_skill_preview_active(fake_screen)
    )
    assert LibraryScreen.check_action(fake_screen, "library_skill_back", ()) is True
    await LibraryScreen.action_library_skill_back(fake_screen)
    assert exited == [True]

    fake_screen._library_selected_row_id = LIBRARY_ROW_BROWSE_MEDIA
    assert LibraryScreen.check_action(fake_screen, "library_skill_back", ()) is False


def test_lib09_ctrl_s_targets_prompt_inside_block_editor() -> None:
    """PR #4026 #4: Ctrl+S targets prompt even when focus sits inside #library-prompt-block-editor."""
    fake_screen = SimpleNamespace(
        _media_state=SimpleNamespace(editing_analysis=False, editing=False),
        _file_notes_active=lambda: False,
        _library_skill_editor_active=lambda: False,
        _library_prompt_editor_active=lambda: True,
        _library_focus_within=lambda cid: cid in (
            "library-prompt-work-pane",
            "library-prompt-block-editor",
        ),
        check_action=lambda *_args: False,
    )
    assert LibraryScreen._library_editor_save_target(fake_screen) == "prompt"


def test_lib15_search_rag_input_footer_keeps_enter_run_search() -> None:
    """PR #4026 #18: Search/RAG query input retains enter shortcut in footer."""
    from tldw_chatbook.Library.library_shell_state import LIBRARY_ROW_BROWSE_SEARCH

    fake_screen = SimpleNamespace(
        _library_selected_row_id=LIBRARY_ROW_BROWSE_SEARCH,
        focused=Input(),
        LIBRARY_SHORTCUTS=LibraryScreen.LIBRARY_SHORTCUTS,
    )
    shortcuts = LibraryScreen._library_route_shortcuts_for_current_state(fake_screen)
    assert any(key == "enter" for key, _ in shortcuts)


@pytest.mark.asyncio
async def test_lib14_skill_editor_sync_lifecycle_actions_survives_conflict_and_delete() -> None:
    """PR #4026 #5: sync_lifecycle_actions never raises NoMatches during conflict or delete-confirm."""
    from tldw_chatbook.Library.library_skills_state import SkillEditorState
    from tldw_chatbook.Widgets.Library.library_skills_canvas import (
        LibrarySkillsListCanvas,
    )

    editor_state = SkillEditorState(
        name="demo-skill",
        description="desc",
        argument_hint=None,
        allowed_tools_csv="",
        user_invocable=True,
        disable_model_invocation=False,
        context="inline",
        model=None,
        body="body",
        supporting_files=(),
        version="1",
        trust_status="trusted",
        trust_blocked=False,
        trust_changed_files=(),
    )

    for conflict, confirming_delete in ((True, False), (False, True)):
        class _Host(App[None]):
            def compose(self) -> ComposeResult:
                yield LibrarySkillsListCanvas(
                    mode="editor",
                    editor_state=editor_state,
                    conflict=conflict,
                    confirming_delete=confirming_delete,
                    id="skills",
                )

        app = _Host()
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            canvas = app.query_one("#skills", LibrarySkillsListCanvas)
            canvas.sync_lifecycle_actions(
                dirty=False,
                is_create=False,
                conflict=conflict,
                confirming_delete=confirming_delete,
                more_actions_open=False,
                mutation_in_flight=False,
            )
            hints = canvas.query_one("#library-skill-editor-hints")
            assert hints.display is False


@pytest.mark.asyncio
async def test_lib15_blocked_rag_incremental_refresh_and_mode_toggle_guard() -> None:
    """PR #4026 #6/#17: Blocked RAG refresh avoids DuplicateIds and mode toggle clears answer state."""
    from tldw_chatbook.Library.library_rag_state import LibraryRagPanelState
    from tldw_chatbook.UI.Library_Modules.library_rag_search_controller import (
        LibraryRagSearchController,
    )
    from tldw_chatbook.Widgets.Library.library_search_rag_panel import (
        LibrarySearchRagPanel,
    )

    panel_state = LibraryRagPanelState.from_values(
        source_counts={"notes": 1},
        query="budget",
        mode="rag",
        provider_name=None,
    )

    class _Host(App[None]):
        def compose(self) -> ComposeResult:
            yield LibrarySearchRagPanel(panel_state, id="rag")

    app = _Host()
    async with app.run_test(size=(100, 35)) as pilot:
        await pilot.pause()
        controller = object.__new__(LibraryRagSearchController)
        controller._screen = app.screen
        controller._sync_library_rag_query_gate_widgets = lambda *_a: None
        await LibraryRagSearchController._refresh_library_rag_query_status_widgets(
            controller, panel_state
        )
        await LibraryRagSearchController._refresh_library_rag_query_status_widgets(
            controller, panel_state
        )
        await pilot.pause()
        assert len(app.screen.query("#library-rag-switch-to-search")) == 1

    # Verify mode toggle resets answer state (#17)
    calls: list[str] = []
    mode_host = SimpleNamespace(
        _library_rag_mode="rag",
        _reset_library_rag_in_flight_status=lambda: calls.append("in_flight"),
        _reset_library_rag_answer_state=lambda: calls.append("answer"),
    )
    from unittest.mock import patch

    with patch(
        "tldw_chatbook.UI.Library_Modules.library_rag_search_controller._sync_library_canvas"
    ):
        LibraryRagSearchController.cycle_library_rag_mode(
            mode_host,
            SimpleNamespace(
                stop=lambda: None,
                button=SimpleNamespace(id="library-rag-switch-to-search"),
            ),
        )
    assert mode_host._library_rag_mode == "search"
    assert calls == ["in_flight", "answer"]


@pytest.mark.asyncio
async def test_lib08_rag_jk_from_child_button_advances_to_next_card() -> None:
    """PR #4026 #29: j/k advances from enclosing result card when focus is on a child button."""
    from textual.containers import Vertical
    from tldw_chatbook.Library.library_shell_state import LIBRARY_ROW_BROWSE_SEARCH
    from tldw_chatbook.UI.Library_Modules.library_keyboard_focus import (
        handle_library_rag_jk_key,
    )

    class _Card(Vertical):
        can_focus = True

    class _Host(App[None]):
        def compose(self) -> ComposeResult:
            with _Card(id="c0", classes="library-rag-result-card"):
                yield Button("Open 0", id="open-0")
            with _Card(id="c1", classes="library-rag-result-card"):
                yield Button("Open 1", id="open-1")

    app = _Host()
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        app.query_one("#open-0", Button).focus()
        await pilot.pause()
        screen = app.screen
        screen._library_selected_row_id = LIBRARY_ROW_BROWSE_SEARCH
        screen._rag_search_state = SimpleNamespace(results=[object(), object()])
        assert handle_library_rag_jk_key(screen, "j") is True
        await pilot.pause()
        assert screen.focused is app.query_one("#c1")


@pytest.mark.asyncio
async def test_lib20_character_repair_dialog_prev_history_and_bracketed_names() -> None:
    """PR #4026 #20: Character repair handles bracketed names, failed prev, and restart reset."""
    from tldw_chatbook.UI.Library_Modules.library_character_repair_controller import (
        LibraryCharacterRepairDialog,
    )

    page = 0

    class _Controller:
        historical_identity_copy = "Alice [/v2] (id 9)"
        status_copy = "Pick replacement"
        selected_candidate = None
        next_offset: int | None = 20
        candidates = (
            SimpleNamespace(
                display_name="Bob [/v3]",
                key=SimpleNamespace(character_id=1),
            ),
        )
        identity_comparison = ("Alice [/v2]", "Bob [/v3]")

        def load_refresh(self, _ctx: object, *, offset: int = 0) -> object:
            nonlocal page
            page += 1
            if offset == 20 and page == 2:
                return SimpleNamespace(context=None, restarted=False)
            if offset == 0 and page == 3:
                raise RuntimeError("transient")
            return SimpleNamespace(context=None, restarted=(page == 4))

        def apply_refresh(self, _choices: object, *, fallback_context: object = None) -> None:
            pass

        def select(self, _key: object) -> bool:
            self.selected_candidate = _key
            return _key is not None

        def request_confirmation(self) -> bool:
            return True

    ctrl = _Controller()

    class _Host(App[None]):
        def on_mount(self) -> None:
            self.push_screen(LibraryCharacterRepairDialog(ctrl, context=object()))

    app = _Host()
    async with app.run_test(size=(90, 30)) as pilot:
        await pilot.pause(0.2)
        dialog = app.screen
        assert isinstance(dialog, LibraryCharacterRepairDialog)
        # Advance to offset 20
        dialog.query_one("#library-character-repair-next", Button).press()
        await pilot.pause(0.2)
        assert dialog._offset_history == [0, 20]
        # Failed Previous 20 preserves offset history
        dialog.query_one("#library-character-repair-prev", Button).press()
        await pilot.pause(0.2)
        assert dialog._offset_history == [0, 20]
        # Restarted refresh resets offset history to [0]
        dialog.query_one("#library-character-repair-next", Button).press()
        await pilot.pause(0.2)
        assert dialog._offset_history == [0]
        # Confirming bracketed names does not raise MarkupError
        ctrl.selected_candidate = SimpleNamespace(character_id=1)
        apply_btn = dialog.query_one("#library-character-repair-apply", Button)
        apply_btn.disabled = False
        apply_btn.press()
        await pilot.pause()
        assert apply_btn.label.plain == "Confirm repair"
        # Cancel lock refuses Escape / confirm_quit
        dialog._set_busy(True, lock_cancel=True)
        assert await dialog.confirm_quit() is False
        assert dialog.is_mounted
