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
    cancel_non_stt_local_ingest_job,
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
    panels = Path(
        "tldw_chatbook/css/features/_library_panels.tcss"
    ).read_text(encoding="utf-8")
    assert "color: $ds-status-warning;" not in panels
    assert ".library-skill-field-hint" in panels
    library_css = Path(
        "tldw_chatbook/css/features/_library.tcss"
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
    app.cancel_local_ingest_job = lambda jid: LibraryIngestQueueMixin.cancel_local_ingest_job(
        app, jid
    )
    assert cancel_non_stt_local_ingest_job(app, "j-q") is True
    assert "j-q" not in app._ingest_parsed_payloads
    registry.mark_cancelled.assert_called_once()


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
        assert reader.toggle_find_bar(False) is False
        await pilot.pause()
        assert find.display is False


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
