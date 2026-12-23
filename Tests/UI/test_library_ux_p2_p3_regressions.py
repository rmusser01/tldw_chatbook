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
        assert app.query_one("#library-hub-steps").has_class("library-is-narrow")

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
        assert canvas.has_class("library-is-wide")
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
    from tldw_chatbook.Widgets.glyph_fallback import FRAME_GLYPH_FALLBACKS

    for glyph in ("○", "☑", "☐", "⇄", "█"):
        assert glyph in ASCII_GLYPH_FALLBACKS
    assert "–" in FRAME_GLYPH_FALLBACKS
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


@pytest.mark.unit
def test_review_09_initial_prompt_with_system_lane_and_staleness_guard() -> None:
    """PR #4028 #9: __initial__ allows None system_fingerprint only for initial append and guards non-empty system."""
    from tldw_chatbook.Prompt_Management.prompt_variables import (
        PromptVariableApplication,
        validate_prompt_application_guards,
    )
    from tldw_chatbook.UI.Console_Modules.prompts import ConsolePromptsController

    # Allowed: initial append with system_fingerprint=None
    validate_prompt_application_guards(
        destination="append_active",
        target_session_id="__initial__",
        composer_fingerprint=None,
        system_fingerprint=None,
        requires_system_fingerprint=True,
    )
    # Forbidden: concrete session with system_fingerprint=None
    with pytest.raises(ValueError):
        validate_prompt_application_guards(
            destination="append_active",
            target_session_id="sess-1",
            composer_fingerprint=None,
            system_fingerprint=None,
            requires_system_fingerprint=True,
        )
    # Forbidden: replace_snapshot with system_fingerprint=None
    with pytest.raises(ValueError):
        validate_prompt_application_guards(
            destination="replace_snapshot",
            target_session_id="__initial__",
            composer_fingerprint="a" * 64,
            system_fingerprint=None,
            requires_system_fingerprint=True,
        )

    app_payload = PromptVariableApplication(
        system_text="New system",
        user_text="Hello",
        apply_system=True,
        apply_user=True,
        destination="append_active",
        target_session_id="__initial__",
        composer_fingerprint=None,
        system_fingerprint=None,
    )
    warnings: list[str] = []
    store = SimpleNamespace(
        active_session_id="sess-live",
        session_settings=lambda _sid: SimpleNamespace(system_prompt="Existing persona"),
    )
    composer = SimpleNamespace(capture_transaction_checkpoint=lambda: object())
    ctrl = object.__new__(ConsolePromptsController)
    ctrl._PROMPT_APPLICATION_EXPIRED_COPY = "expired"
    ctrl._warn_prompt_application = lambda msg: warnings.append(msg)
    ctrl._chat_store_accessor = lambda: store
    ctrl._composer_accessor = lambda: composer
    # Must refuse overwriting an existing non-empty Console system prompt
    assert (
        ConsolePromptsController._apply_guarded_prompt_application(
            ctrl,
            app_payload,
            captured_snapshot=None,
        )
        is False
    )
    assert len(warnings) == 1


@pytest.mark.unit
def test_review_10_study_screen_initial_section_persists_and_returns_on_escape() -> None:
    """PR #4028 #10: StudyScreen records claimed initial section and returns there on Escape."""
    from tldw_chatbook.Constants import LIBRARY_NAV_CONTEXT_MODE, TAB_LIBRARY
    from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen
    from tldw_chatbook.UI.Screens.study_screen import StudyScreen

    for section in ("flashcards", "quizzes"):
        posted: list[object] = []
        claim = SimpleNamespace(value=section)
        acked: list[object] = []
        handoffs = SimpleNamespace(
            claim=lambda _ch, _c=claim: _c,
            acknowledge=lambda c: acked.append(c),
            release=lambda _c: None,
        )
        screen = SimpleNamespace(
            app_instance=SimpleNamespace(
                pending_handoffs=handoffs,
                post_message=posted.append,
            ),
            _study_origin="library",
            current_section="dashboard",
            _initial_section=None,
            _apply_section_layout=lambda: None,
        )

        StudyScreen._apply_pending_section_handoff(screen)
        assert screen._initial_section == section
        assert acked == [claim]

        StudyScreen.action_study_back(screen)
        assert len(posted) == 1
        msg = posted[0]
        assert isinstance(msg, NavigateToScreen)
        assert msg.screen_name == TAB_LIBRARY
        assert msg.screen_context == {LIBRARY_NAV_CONTEXT_MODE: section}

        # When claim is None on a later resume, _initial_section resets to None -> "study"
        posted.clear()
        screen.app_instance.pending_handoffs = SimpleNamespace(
            claim=lambda _ch: None,
            acknowledge=lambda _c: None,
            release=lambda _c: None,
        )
        StudyScreen._apply_pending_section_handoff(screen)
        assert screen._initial_section is None
        StudyScreen.action_study_back(screen)
        assert posted[0].screen_context == {LIBRARY_NAV_CONTEXT_MODE: "study"}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_review_11_and_26_production_css_wide_landing_and_export_scope_no_clip() -> None:
    """PR #4028 #11/#26: Production CSS activates .is-wide on 160x45 and never clips buttons."""
    from pathlib import Path
    from tldw_chatbook.Library.library_export_state import (
        ExportScope,
        build_library_export_form_state,
    )
    from tldw_chatbook.Widgets.Library.library_export_canvas import LibraryExportCanvas

    css_root = Path(__file__).resolve().parents[2] / "tldw_chatbook/css"
    css_paths = [
        str(css_root / "tldw_cli_modular.tcss"),
        str(css_root / "screen_agentic_library.tcss"),
    ]

    starter_state = LibraryLandingCanvasState(
        purpose="Starter",
        counts_line="",
        lifecycle=LibraryLifecycle.STARTER,
        show_explore=True,
        has_any_content=False,
    )
    wide_state = LibraryLandingCanvasState(
        purpose="Populated",
        counts_line="3 media · 2 notes",
        lifecycle=LibraryLifecycle.GRADUATED,
        show_explore=False,
        has_any_content=True,
        recent_items=(
            LibraryLandingRecentItem("notes", "n1", "Project Brief", "Note"),
        ),
    )

    class _LandingCssApp(App[None]):
        CSS_PATH = css_paths

        def compose(self) -> ComposeResult:
            yield LibraryLandingCanvas(starter_state, id="library-landing-canvas")

    async with _LandingCssApp().run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        canvas = pilot.app.query_one("#library-landing-canvas", LibraryLandingCanvas)
        # Starter mode must not activate .library-is-wide
        assert canvas.has_class("library-is-wide") is False
        # Transitioning STARTER -> GRADUATED activates .library-is-wide without requiring resize
        canvas.sync_state(wide_state)
        await pilot.pause()
        assert canvas.has_class("library-is-wide") is True
        for btn in canvas.query("#library-hub-actions Button"):
            assert btn.region.right <= 160

    export_state = build_library_export_form_state(
        scope=ExportScope("everything"),
        counts={"media": 1, "conversations": 1, "notes": 1, "prompts": 1},
        name="backup",
        description="",
        media_quality="standard",
        destination="/tmp/backup.zip",
    )

    class _ExportCssApp(App[None]):
        CSS_PATH = css_paths

        def compose(self) -> ComposeResult:
            yield LibraryExportCanvas(export_state, id="library-export-canvas")

    for width, height in ((80, 24), (60, 24)):
        async with _ExportCssApp().run_test(size=(width, height)) as pilot:
            await pilot.pause()
            for btn in pilot.app.query(".library-export-scope-choice"):
                assert btn.region.right <= width, (width, btn.id, btn.region)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_review_12_study_handoff_primary_selector_and_tooltip() -> None:
    """PR #4028 #12/#14: Study handoff primary selector resolves unambiguously and keeps descriptive tooltip."""
    state = LibraryStudyHandoffCanvasState(
        header="Flashcards",
        purpose="Review spaced-repetition cards.",
        context="Source: local",
        owner="Owned by Study",
        recovery="",
        blocked=False,
        button_id="library-open-flashcards",
        action_label="Flashcards",
        button_label="Open Flashcards",
    )

    class _Host(App[None]):
        def compose(self) -> ComposeResult:
            yield LibraryStudyHandoffCanvas(state)

    async with _Host().run_test(size=(60, 24)) as pilot:
        await pilot.pause()
        primary = pilot.app.query_one(
            "#library-study-handoff-actions Button.console-action-primary", Button
        )
        assert primary.id == "library-open-flashcards"
        assert "Open Flashcards with the current Library source snapshot" in str(
            primary.tooltip
        )


@pytest.mark.unit
def test_review_22_24_25_notes_preview_escape_route_and_ascii_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PR #4028 #22/#24/#25: preview_chars=1, Collections-scoped Escape, and set_ascii_glyph_mode."""
    from tldw_chatbook.Library.library_shell_state import (
        LIBRARY_ROW_BROWSE_COLLECTIONS,
        LIBRARY_ROW_BROWSE_NOTES,
        library_disabled_action_label,
    )
    from tldw_chatbook.UI.Library_Modules.library_keyboard_focus import (
        cancel_collections_hard_delete_on_escape,
    )
    from tldw_chatbook.UI.Library_Modules.library_safety_helpers import (
        list_linkable_local_notes,
    )
    from tldw_chatbook.Widgets.glyph_fallback import (
        resolve_glyph,
        resolve_glyph_text,
        set_ascii_glyph_mode,
    )

    # #22: preview_chars=1 passed to list_notes
    seen_kwargs: list[dict[str, object]] = []

    class _FakeDB:
        def list_notes(self, **kwargs: object) -> list[dict[str, str]]:
            seen_kwargs.append(kwargs)
            return [{"id": "n1", "title": "Note One"}]

    fake_app = SimpleNamespace(chachanotes_db=_FakeDB())
    assert list_linkable_local_notes(fake_app, limit=6) == (("n1", "Note One"),)
    assert seen_kwargs == [{"limit": 6, "preview_chars": 1}]

    # #24: Collections hard-delete Escape ignores other routes
    coll_state = SimpleNamespace(confirming_hard_delete=True)
    refreshed: list[bool] = []
    fake_screen = SimpleNamespace(
        _library_selected_row_id=LIBRARY_ROW_BROWSE_NOTES,
        _collections_state=coll_state,
        _collections_controller=SimpleNamespace(
            _refresh_library_collections_capture_reader=lambda: refreshed.append(True)
        ),
    )
    assert cancel_collections_hard_delete_on_escape(fake_screen) is False
    assert coll_state.confirming_hard_delete is True
    assert refreshed == []

    fake_screen._library_selected_row_id = LIBRARY_ROW_BROWSE_COLLECTIONS
    assert cancel_collections_hard_delete_on_escape(fake_screen) is True
    assert coll_state.confirming_hard_delete is False
    assert refreshed == [True]

    # #25: set_ascii_glyph_mode(True) works without env var, and en-dash preserves user text
    monkeypatch.delenv("TLDW_ASCII_GLYPHS", raising=False)
    monkeypatch.delenv("ASCII_GLYPHS", raising=False)
    set_ascii_glyph_mode(True)
    try:
        assert library_disabled_action_label("Export", True) == "o Export"
        assert resolve_glyph("–") == "-"
        assert resolve_glyph_text("Q1–Q2 report.pdf") == "Q1–Q2 report.pdf"
    finally:
        set_ascii_glyph_mode(False)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_review_23_and_30_artifact_share_safe_cancel_and_file_notes_focus() -> None:
    """PR #4028 #23/#30: ArtifactShareDialog uses safe dismiss; File Notes Cancel returns focus."""
    from textual.containers import Horizontal
    from tldw_chatbook.UI.Library_Modules.library_safety_helpers import (
        sync_file_notes_delete_confirmation_ui,
    )
    from tldw_chatbook.UI.Screens.artifact_share_dialog import ArtifactShareDialog

    # #23: ArtifactShareDialog Cancel routes through request_safe_cancel
    dismissed: list[object] = []

    class _ShareHost(App[None]):
        def on_mount(self) -> None:
            self.push_screen(
                ArtifactShareDialog(
                    records=[{"kind": "chatbook", "id": "1", "name": "Book"}],
                ),
                callback=dismissed.append,
            )

    async with _ShareHost().run_test(size=(100, 35)) as pilot:
        await pilot.pause()
        dialog = pilot.app.screen
        assert isinstance(dialog, ArtifactShareDialog)
        dialog.query_one("#share-cancel", Button).press()
        await pilot.pause()
        assert dialog._safe_dismiss_committed is True
        assert dismissed == [None]

    # #30: File Notes delete-cancel restores focus to #file-notes-delete
    class _FileNotesMini(App[None]):
        _delete_confirmation_path = ""

        def compose(self) -> ComposeResult:
            with Horizontal():
                yield Button("Delete", id="file-notes-delete")
                yield Button("Cancel", id="file-notes-delete-cancel")
                yield Static("", id="file-notes-delete-confirm-copy")

        def _schedule_editor_action_layout(self) -> None:
            pass

    async with _FileNotesMini().run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        ws = pilot.app
        sync_file_notes_delete_confirmation_ui(ws, "draft.md")
        await pilot.pause()
        cancel_btn = ws.query_one("#file-notes-delete-cancel", Button)
        cancel_btn.focus()
        await pilot.pause()
        assert ws.focused is cancel_btn
        sync_file_notes_delete_confirmation_ui(ws, "")
        await pilot.pause()
        assert ws.focused is ws.query_one("#file-notes-delete", Button)
