"""Regression tests for Library UX audit P2/P3 fixes (LIB-21 through LIB-30)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from textual.app import App, ComposeResult
from textual.widgets import Button, Input, Static

from tldw_chatbook.Library.collections_capture_models import (
    CAPTURE_CAPABILITY_NAMES,
    CapabilityState,
    CaptureCapabilities,
    CaptureCapability,
    CaptureDetail,
    CaptureIdentity,
    CapturePage,
    CapturePageRequest,
    CaptureSummary,
    ResolvedCaptureDetail,
)
from tldw_chatbook.Library.ingest_analysis import resolve_ingest_analysis_provider
from tldw_chatbook.Library.library_conversations_state import (
    LibraryConversationsCanvasState,
    _secondary_text,
)
from tldw_chatbook.Library.library_export_scope import ExportScope
from tldw_chatbook.Library.library_export_state import (
    build_library_export_form_state,
    format_export_bytes,
    format_last_export_line,
)
from tldw_chatbook.Library.library_ingest_jobs import LibraryIngestJob
from tldw_chatbook.Library.library_ingest_state import (
    IngestJobState,
    LibraryIngestFormState,
    build_library_ingest_state,
)
from tldw_chatbook.Library.library_media_state import (
    _secondary_text as _media_secondary_text,
)
from tldw_chatbook.Library.library_rail_state import (
    LibraryLifecycle,
    LibraryRailPreferences,
)
from tldw_chatbook.Library.library_shell_state import (
    LibraryRailRow,
    LibraryShellInput,
    build_library_shell_state,
    library_disabled_action_label,
)
from tldw_chatbook.Library.transcription_readiness import (
    TranscriptionReadinessError,
    check_transcription_readiness,
)
from tldw_chatbook.UI.Library_Modules.library_character_repair_controller import (
    LibraryCharacterRepairDialog,
)
from tldw_chatbook.UI.Library_Modules.library_collections_capture_controller import (
    CollectionsCaptureControllerState,
)
from tldw_chatbook.UI.Library_Modules.library_keyboard_focus import (
    cancel_collections_hard_delete_on_escape,
)
from tldw_chatbook.UI.Library_Modules.library_safety_helpers import (
    collections_sort_button_label,
    format_artifact_share_count,
    humanize_collections_error,
)
from tldw_chatbook.UI.Library_Modules.screen_constants import (
    LIBRARY_NAV_MODE_TO_ROW_ID,
    LIBRARY_STUDY_HANDOFF_MODES,
)
from tldw_chatbook.UI.Library_Modules.skill_import_choice_modal import (
    SkillImportChoiceModal,
)
from tldw_chatbook.UI.Library_Modules.skills_trust_modals import (
    SkillTrustBootstrapModal,
)
from tldw_chatbook.UI.Screens.artifact_share_dialog import ArtifactShareDialog
from tldw_chatbook.Widgets.glyph_fallback import (
    ASCII_GLYPH_FALLBACKS,
    resolve_glyph,
    set_ascii_glyph_mode,
)
from tldw_chatbook.Widgets.Library.library_collections_capture_reader import (
    CollectionsCaptureReaderPresentation,
    LibraryCollectionsItemsPane,
    LibraryCollectionsWorkPane,
    _capture_row_label,
)
from tldw_chatbook.Widgets.Library.library_conversations_canvas import (
    LibraryConversationsCanvas,
)
from tldw_chatbook.Widgets.Library.library_entry_canvases import (
    LibraryLandingCanvas,
    LibraryLandingCanvasState,
    LibraryLandingRecentItem,
    LibraryStudyHandoffCanvas,
    LibraryStudyHandoffCanvasState,
)
from tldw_chatbook.Widgets.Library.library_export_canvas import LibraryExportCanvas
from tldw_chatbook.Widgets.Library.library_note_folder_dialog import (
    LibraryNoteFolderNameDialog,
)
from tldw_chatbook.Widgets.Library.library_notes_sync_roots_canvas import (
    LibraryNotesSyncRootsCanvas,
)
from tldw_chatbook.Widgets.Library.library_rail import LibraryRail
from tldw_chatbook.Widgets.Library.library_review_set_picker import (
    LibraryReviewSetPickerDialog,
)
from tldw_chatbook.Widgets.Library.library_search_rag_panel import (
    LibraryRagSourceOption,
    scope_toggle_label,
)
from tldw_chatbook.Widgets.modal_dismissal import SafeModalDismissMixin


def _make_capture_summary(
    *,
    title: str = "Deep Learning Notes",
    status: str = "read",
    favorite: bool = True,
) -> CaptureSummary:
    identity = CaptureIdentity(authority_key="local", capture_id="cap-1")
    return CaptureSummary(
        identity=identity,
        canonical_url="https://example.com/dl",
        title=title,
        domain="example.com",
        status=status,
        favorite=favorite,
        tags=("ai",),
        processing_state="ready",
        created_at="2026-12-01T10:00:00Z",
        updated_at="2026-12-01T10:00:00Z",
        revision=1,
    )


def _make_capture_detail(*, status: str = "read", favorite: bool = True) -> CaptureDetail:
    summary = _make_capture_summary(status=status, favorite=favorite)
    return CaptureDetail(
        identity=summary.identity,
        canonical_url=summary.canonical_url,
        submitted_url=summary.canonical_url,
        title=summary.title,
        domain=summary.domain,
        status=summary.status,
        favorite=summary.favorite,
        tags=summary.tags,
        processing_state=summary.processing_state,
        created_at=summary.created_at,
        updated_at=summary.updated_at,
        revision=summary.revision,
        text_content="Body content for reading.",
    )


@pytest.mark.unit
def test_lib21_collections_title_displacement_sort_labels_and_error_copy() -> None:
    summary = _make_capture_summary()
    label = str(_capture_row_label(summary, selected=True, loaded=False, loading=True))
    first_line, second_line = label.split("\n", 1)
    assert "Selected · loading" not in first_line
    assert first_line.strip().endswith("Deep Learning Notes")
    assert "Selected · loading" in second_line

    assert "Newest saved" in collections_sort_button_label("saved_desc")
    assert "Title A–Z" in collections_sort_button_label("title_asc")
    assert "_" not in humanize_collections_error("invalid_filter_date")
    assert "_" not in humanize_collections_error("revision_conflict")
    assert "_" not in humanize_collections_error("custom_unexpected_slug")

    refreshed = []
    screen = SimpleNamespace(
        _collections_state=SimpleNamespace(confirming_hard_delete=True),
        _collections_controller=SimpleNamespace(
            _refresh_library_collections_capture_reader=lambda: refreshed.append(True)
        ),
    )
    assert cancel_collections_hard_delete_on_escape(screen) is True
    assert screen._collections_state.confirming_hard_delete is False
    assert refreshed == [True]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_lib21_and_lib25_collections_heading_toggles_labels_and_note_pick() -> None:
    summary = _make_capture_summary(status="read", favorite=True)
    detail = _make_capture_detail(status="read", favorite=True)
    req = CapturePageRequest(authority_key="local", page=1, sort="saved_desc")
    page = CapturePage(applied=req, items=(summary,), total=1)
    state = CollectionsCaptureControllerState(
        authority_key="local",
        requested_scope=req,
        applied_scope=req,
        page=page,
        selected_identity=summary.identity,
        loaded_detail=ResolvedCaptureDetail(capture=detail, media=None, note_links=()),
    )
    presentation = CollectionsCaptureReaderPresentation(
        state=state,
        capabilities=CaptureCapabilities(
            values={
                name: CaptureCapability(CapabilityState.SUPPORTED)
                for name in CAPTURE_CAPABILITY_NAMES
            }
        ),
        mode="notes",
        quick_capture_open=True,
        filters_open=True,
        linkable_notes=(("note-42", "Architecture Plan"),),
    )

    class _Host(App[None]):
        def compose(self) -> ComposeResult:
            yield LibraryCollectionsItemsPane(presentation)
            yield LibraryCollectionsWorkPane(presentation)

    async with _Host().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        app = pilot.app
        header = str(app.query_one("#library-collections-header", Static).render())
        assert header == "Collections (1)"
        assert len(app.query(".form-label")) >= 8
        mark_read = app.query_one("#library-collections-mark-read", Button)
        favorite = app.query_one("#library-collections-favorite", Button)
        assert "✓ Read" in str(mark_read.label)
        assert mark_read.has_class("is-active")
        assert "✓ Favorited" in str(favorite.label)
        assert favorite.has_class("is-active")
        pick = app.query_one("#library-collections-note-pick-note-42", Button)
        pick.press()
        await pilot.pause()
        assert app.query_one("#library-collections-linked-note-id", Input).value == "note-42"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_lib22_and_lib28_landing_starter_dedupe_wrap_ultrawide_and_rail_subtitle() -> None:
    starter_state = LibraryLandingCanvasState(
        purpose="Add something useful, then use it in Console or Study.",
        counts_line="",
        lifecycle=LibraryLifecycle.STARTER,
        show_explore=False,
    )

    class _StarterHost(App[None]):
        def compose(self) -> ComposeResult:
            yield LibraryLandingCanvas(starter_state, id="library-landing-canvas")

    async with _StarterHost().run_test(size=(48, 24)) as pilot:
        await pilot.pause()
        app = pilot.app
        assert app.query_one("#library-hub-actions").display is True
        assert len(app.query("#library-hub-explore-all")) == 0
        assert app.query_one("#library-hub-steps").has_class("is-narrow")

    wide_state = LibraryLandingCanvasState(
        purpose="Browse and organize your Library.",
        counts_line="3 media · 2 notes",
        lifecycle=LibraryLifecycle.GRADUATED,
        recent_items=(
            LibraryLandingRecentItem("notes", "n1", "Project Brief", "Note"),
        ),
    )

    class _WideHost(App[None]):
        def compose(self) -> ComposeResult:
            yield LibraryLandingCanvas(wide_state, id="library-landing-canvas")

    async with _WideHost().run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        app = pilot.app
        canvas = app.query_one("#library-landing-canvas", LibraryLandingCanvas)
        assert canvas.has_class("is-wide")
        assert app.query_one("#library-hub-col-primary") is not None
        assert app.query_one("#library-hub-col-secondary") is not None

    shell = build_library_shell_state(LibraryShellInput(collections_count=2))
    collections_row = next(
        row
        for sec in shell.sections
        for row in sec.rows
        if row.row_id == "browse-collections"
    )
    assert collections_row.subtitle == "captures"
    rendered = LibraryRail._row_label(collections_row, selected=False, width=34)
    assert "captures" in rendered


@pytest.mark.unit
@pytest.mark.asyncio
async def test_lib23_study_handoff_ctas_callout_back_and_return_modes() -> None:
    assert LIBRARY_STUDY_HANDOFF_MODES["study"]["button_label"] == "Open Study decks"
    assert LIBRARY_STUDY_HANDOFF_MODES["flashcards"]["button_label"] == "Open Flashcards"
    assert LIBRARY_STUDY_HANDOFF_MODES["quizzes"]["button_label"] == "Open Quizzes"
    assert "flashcards" in LIBRARY_NAV_MODE_TO_ROW_ID
    assert "quizzes" in LIBRARY_NAV_MODE_TO_ROW_ID

    state = LibraryStudyHandoffCanvasState(
        header="Flashcards",
        purpose="Review or create flashcards in Study.",
        context="",
        owner="Library prepares context.",
        recovery="Generating a pack needs a server; you can still make cards by hand.",
        blocked=True,
        button_label="Open Flashcards",
        button_id="library-open-flashcards",
        action_label="Flashcards",
    )

    class _Host(App[None]):
        def compose(self) -> ComposeResult:
            yield LibraryStudyHandoffCanvas(state)

    async with _Host().run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        recovery = pilot.app.query_one("#library-study-handoff-recovery", Static)
        assert recovery.has_class("ds-info-callout")
        assert not recovery.has_class("is-blocked")
        assert pilot.app.query_one("#library-study-handoff-back", Button) is not None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_lib24_sync_roots_conversations_and_review_set_picker() -> None:
    disabled_btn = LibraryNotesSyncRootsCanvas._action_button(
        0, "root-1", "sync", "○ Sync now", disabled=True, primary=True
    )
    assert not disabled_btn.has_class("console-action-primary")

    active_state = LibraryConversationsCanvasState(
        title="Conversations",
        rows=(SimpleNamespace(conversation_id="c1", title="Chat 1", secondary="1 message", selected=False, checked=False),),
        status_copy="",
        empty_copy="",
        selected_id="c1",
        preview_lines=(),
        query="",
        select_mode=True,
        archive_scope="active",
        receipt_copy="Restored 1 conversation.",
    )

    class _ConvHost(App[None]):
        def compose(self) -> ComposeResult:
            yield LibraryConversationsCanvas(active_state)

    async with _ConvHost().run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        app = pilot.app
        assert app.query_one("#library-conversations-primary-actions") is not None
        assert app.query_one("#library-conversations-archive-selected").display is True
        assert app.query_one("#library-conversations-restore-selected").display is False
        assert not app.query("#library-conversations-view-archived")

    class _PickerHost(App[None]):
        def on_mount(self) -> None:
            self.push_screen(LibraryReviewSetPickerDialog(()))

    async with _PickerHost().run_test(size=(60, 24)) as pilot:
        await pilot.pause()
        close_btn = pilot.app.screen.query_one("#library-review-set-picker-close", Button)
        assert close_btn.compact is True


@pytest.mark.unit
@pytest.mark.asyncio
async def test_lib25_export_persistent_labels_scope_switcher_and_exclusion_note() -> None:
    state = build_library_export_form_state(
        scope=ExportScope("everything"),
        counts={"media": 1, "conversations": 1, "notes": 1, "prompts": 1},
        name="My Export",
        description="",
        media_quality="original",
        destination="/tmp/export.zip",
    )

    class _Host(App[None]):
        def compose(self) -> ComposeResult:
            yield LibraryExportCanvas(state)

    async with _Host().run_test(size=(100, 35)) as pilot:
        await pilot.pause()
        app = pilot.app
        labels = [str(w.render()) for w in app.query(".form-label")]
        assert "Export name" in labels
        assert "Description (optional)" in labels
        assert app.query_one("#library-export-scope-switcher") is not None
        assert app.query_one("#library-export-scope-everything").has_class("is-active")
        note = app.query_one("#library-export-exclusion-note", Static)
        assert note.display is True
        assert "Skills" in str(note.render()) and "Collections" in str(note.render())


@pytest.mark.unit
def test_lib26_ascii_glyph_fallbacks_and_disabled_marker(monkeypatch: pytest.MonkeyPatch) -> None:
    for glyph in ("○", "☑", "☐", "⇄", "█", "–"):
        assert glyph in ASCII_GLYPH_FALLBACKS
    set_ascii_glyph_mode(False)
    monkeypatch.setenv("TLDW_ASCII_GLYPHS", "1")
    assert resolve_glyph("○") == "o"
    assert library_disabled_action_label("Export", True) == "o Export"
    opt = LibraryRagSourceOption(
        source_type="notes", label="Notes", count=2, selected=True, status="ready"
    )
    assert scope_toggle_label(opt).startswith("[x] ")
    row = LibraryRailRow(
        row_id="browse-notes",
        section_id="browse",
        title="Notes",
        target_kind="canvas",
        target_id="notes",
        count=1,
        count_known=True,
        subtitle="docs",
    )
    rendered = LibraryRail._row_label(row, selected=True, width=40)
    assert "▸" not in rendered and "—" not in rendered


@pytest.mark.unit
@pytest.mark.asyncio
async def test_lib27_modal_hygiene_order_enter_and_safe_dismiss() -> None:
    assert issubclass(ArtifactShareDialog, SafeModalDismissMixin)
    assert issubclass(LibraryCharacterRepairDialog, SafeModalDismissMixin)
    assert "$ds-" in ArtifactShareDialog.BUNDLED_CSS
    assert "$ds-" in LibraryCharacterRepairDialog.BUNDLED_CSS

    results: list[object] = []

    class _ImportHost(App[None]):
        def on_mount(self) -> None:
            self.push_screen(
                SkillImportChoiceModal(("alpha", "beta")),
                callback=results.append,
            )

    async with _ImportHost().run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        modal = pilot.app.screen
        buttons = list(modal.query("#skill-import-choice-actions Button"))
        assert buttons[0].id == "skill-import-choice-cancel"
        assert buttons[1].id == "skill-import-choice-import"
        await pilot.press("enter")
        await pilot.pause()
        assert results == ["alpha"]

    class _TrustHost(App[None]):
        def on_mount(self) -> None:
            self.push_screen(SkillTrustBootstrapModal())

    async with _TrustHost().run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        modal = pilot.app.screen
        inp = modal.query_one("#skill-trust-bootstrap-input", Input)
        inp.value = "secret-pass"
        await pilot.press("enter")
        await pilot.pause()
        assert modal.focused is modal.query_one("#skill-trust-bootstrap-confirm-input", Input)

    class _FolderHost(App[None]):
        def on_mount(self) -> None:
            self.push_screen(LibraryNoteFolderNameDialog(title="Rename [draft] folder"))

    async with _FolderHost().run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        title = pilot.app.screen.query_one("#library-note-folder-dialog-title", Static)
        assert "[draft]" in str(title.render())


@pytest.mark.unit
@pytest.mark.asyncio
async def test_lib29_and_lib30_copy_hygiene_and_visual_polish() -> None:
    assert "analyzed" in _media_secondary_text("document", "5m", analysed=True)
    assert _secondary_text(1, "") == "1 message"
    assert _secondary_text(2, "") == "2 messages"
    assert format_artifact_share_count(1) == "Sharing 1 Chatbook"
    assert format_artifact_share_count(2) == "Sharing 2 Chatbooks"
    assert format_export_bytes(2 * 1024 * 1024) == "2.0 MB"
    assert format_export_bytes(2 * 1024 * 1024 * 1024) == "2.00 GB"
    receipt = format_last_export_line(
        "/tmp/out.zip",
        exported_at=1000.0,
        now=1120.0,
        item_count=3,
        size_bytes=4096,
    )
    assert receipt.startswith("Last export:")
    assert "2m ago" in receipt

    res = resolve_ingest_analysis_provider({})
    assert "Settings ▸ Providers & Models" in res.hint
    assert "[analysis_defaults]" not in res.hint

    with pytest.raises(TranscriptionReadinessError) as exc_info:
        check_transcription_readiness(
            {"transcription_provider": "transcribe-cpp"},
            transcribe_cpp_model_path="",
            import_module=lambda _name: MagicMock(),
        )
    assert "Choose GGUF…" in str(exc_info.value)

    cancelled_job = LibraryIngestJob(
        job_id="ingest-job-1",
        source_path="/tmp/a.txt",
        title="a.txt",
        state=IngestJobState.CANCELLED,
    )
    ingest_state = build_library_ingest_state(
        jobs=(cancelled_job,), form=LibraryIngestFormState()
    )
    assert ingest_state.queue_show_clear_finished is True

    shell = build_library_shell_state(LibraryShellInput())

    class _RailHost(App[None]):
        def compose(self) -> ComposeResult:
            yield LibraryRail(shell, LibraryRailPreferences(), query="")

    async with _RailHost().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        clear_btn = pilot.app.query_one("#library-search-clear", Button)
        assert clear_btn.display is False
