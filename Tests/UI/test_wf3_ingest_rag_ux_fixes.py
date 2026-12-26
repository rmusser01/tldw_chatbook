"""Focused regression and UX verification tests for WF3 (Ingest & RAG)."""

from __future__ import annotations

import pytest
from textual.containers import Vertical
from textual.geometry import Region
from textual.widgets import Button, Checkbox, Input, Select, Static

from Tests.UI.consolidated_css import ConsolidatedCSSApp
from tldw_chatbook.Chat.console_display_state import ConsoleLibraryPolicyDisplayState
from tldw_chatbook.Chat.console_library_policy import (
    ConsoleAssistantLibraryAccess,
    ConsoleAutoRetrieve,
    ConsoleLibraryPolicySnapshot,
)
from tldw_chatbook.Library.library_ingest_jobs import (
    IngestJobState,
    LibraryIngestJob,
    LibraryIngestJobRegistry,
)
from tldw_chatbook.Library.library_ingest_state import (
    LibraryIngestFormState,
    build_library_ingest_state,
)
from tldw_chatbook.Library.library_rag_state import (
    LibraryRagPanelState,
    LibraryRagSourceOption,
)
from tldw_chatbook.Library.library_shell_state import LIBRARY_ROW_INGEST_MEDIA
from tldw_chatbook.UI.Library_Modules.screen_constants import (
    LIBRARY_NAV_MODE_TO_ROW_ID,
)
from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen
from tldw_chatbook.UI.Screens.settings_library_rag_defaults import (
    DIRECT_LIBRARY_TOOLS_CHECKBOX_LABEL,
    build_rag_embedding_readiness_line,
)
from tldw_chatbook.Widgets.Console.console_library_access_modal import (
    ConsoleLibraryAccessModal,
)
from tldw_chatbook.Widgets.Console.console_library_search_modal import (
    ConsoleLibrarySearchModal,
)
from tldw_chatbook.Widgets.Library.library_ingest_canvas import LibraryIngestCanvas
from tldw_chatbook.Widgets.Library.library_search_rag_panel import (
    LibrarySearchRagPanel,
    library_rag_retrieval_notice_text,
    library_rag_retrieval_shows_settings_action,
    scope_toggle_label,
)
from tldw_chatbook.state.settings_config_models import SettingsCategoryId

pytestmark = [pytest.mark.bootstrap_profile]


def _assert_inside(widget, container_region: Region) -> None:
    visible = widget.region.intersection(container_region)
    assert widget.region.width > 0 and widget.region.height > 0, (
        f"{widget!r} has empty region {widget.region!r}"
    )
    assert visible == widget.region, (
        f"{widget!r} clipped: {widget.region!r} outside {container_region!r}"
    )


# --- WF3-01: RAG retrieval recovery & post-ingest indexing status -----------


def test_retrieval_notice_surfaces_diagnostic_reason_and_keyword_fallback() -> None:
    """WF3-01: failed RAG retrieval keeps diagnostic Why and notes Search works."""
    recovery_copy = (
        "Retrieval failed: Library Search/RAG retrieval\n"
        "Why: Embedding model unavailable in local store\n"
        "Next: Check Settings > Library & RAG\n"
    )
    state = LibraryRagPanelState.from_values(
        source_counts={"notes": 2},
        query="architecture notes",
        mode="rag",
        provider_name="openai",
        provider_model="gpt-4.1-mini",
        retrieval_status="failed",
        recovery_copy=recovery_copy,
    )
    notice = library_rag_retrieval_notice_text(state)
    assert "Embedding model unavailable in local store" in notice
    assert "keyword Search still works" in notice
    assert library_rag_retrieval_shows_settings_action(state) is True

    keyword_failed = LibraryRagPanelState.from_values(
        source_counts={"notes": 1},
        query="tides",
        mode="search",
        retrieval_status="failed",
    )
    assert library_rag_retrieval_shows_settings_action(keyword_failed) is False

    blocked_search = LibraryRagPanelState.from_values(
        source_counts={"notes": 1},
        query="tides",
        mode="search",
        retrieval_status="blocked",
    )
    assert library_rag_retrieval_shows_settings_action(blocked_search) is True


def test_retrieval_notice_generic_rag_failure_keeps_retry_and_settings_guidance() -> None:
    """Generic RAG retrieval failure keeps retry copy and points to settings."""
    state = LibraryRagPanelState.from_values(
        source_counts={"notes": 1},
        query="tides",
        mode="rag",
        provider_name="openai",
        retrieval_status="failed",
    )
    notice = library_rag_retrieval_notice_text(state)
    assert "Retrieval failed. Run again to retry." in notice
    assert "keyword Search still works" in notice
    assert library_rag_retrieval_shows_settings_action(state) is True

    keyword_failed = LibraryRagPanelState.from_values(
        source_counts={"notes": 1},
        query="tides",
        mode="search",
        retrieval_status="failed",
    )
    assert library_rag_retrieval_shows_settings_action(keyword_failed) is False

    blocked_search = LibraryRagPanelState.from_values(
        source_counts={"notes": 1},
        query="tides",
        mode="search",
        retrieval_status="blocked",
    )
    assert library_rag_retrieval_shows_settings_action(blocked_search) is True


@pytest.mark.asyncio
async def test_search_rag_panel_open_rag_settings_button_navigates() -> None:
    """Clicking RAG & Embeddings settings posts NavigateToScreen to LIBRARY_RAG."""
    nav_events: list[NavigateToScreen] = []
    state = LibraryRagPanelState.from_values(
        source_counts={"notes": 1},
        query="tides",
        mode="rag",
        provider_name="openai",
        retrieval_status="failed",
    )

    class _Host(ConsolidatedCSSApp):
        def compose(self):
            yield LibrarySearchRagPanel(state, id="library-search-rag-panel")

        def on_navigate_to_screen(self, event: NavigateToScreen) -> None:
            nav_events.append(event)

    async with _Host().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        btn = pilot.app.query_one("#library-rag-open-rag-settings", Button)
        assert btn.display is True
        assert str(btn.label) == "RAG & Embeddings settings"
        btn.press()
        await pilot.pause()
        assert len(nav_events) == 1
        assert nav_events[0].screen_name == "settings"
        assert nav_events[0].screen_context == {"category": SettingsCategoryId.LIBRARY_RAG}


def test_ingest_registry_index_status_notice_and_state_receipt() -> None:
    """WF3-01 & WF3-07: post-import receipt and indexing status notice build cleanly."""
    registry = LibraryIngestJobRegistry()
    events: list[bool] = []
    registry.add_listener(lambda: events.append(registry.notifying_preparation_only))

    registry.set_index_status_notice(
        "Semantic indexing failed — keyword search is ready."
    )
    assert registry.index_status_notice == (
        "Semantic indexing failed — keyword search is ready."
    )
    assert events == [True]

    done_job = LibraryIngestJob(
        job_id="ingest-job-1",
        source_path="/tmp/architecture_notes.md",
        state=IngestJobState.DONE,
        submitted_at=100.0,
    )
    state = build_library_ingest_state(
        (done_job,),
        form=LibraryIngestFormState(),
        index_status_notice=registry.index_status_notice,
    )
    assert "architecture_notes.md" in state.post_import_receipt_line
    assert "keyword search" in state.post_import_receipt_line
    assert state.index_status_notice == (
        "Semantic indexing failed — keyword search is ready."
    )

    unavailable_state = build_library_ingest_state(
        (done_job,),
        form=LibraryIngestFormState(),
        semantic_indexing_available=False,
    )
    assert "semantic indexing is unavailable" in unavailable_state.index_status_notice.lower()


@pytest.mark.asyncio
async def test_ingest_canvas_shows_receipt_and_rag_settings_link_at_80x24() -> None:
    """WF3-01 & WF3-07: receipt and RAG settings action are visible above fold at 80x24."""
    nav_events: list[NavigateToScreen] = []
    done_job = LibraryIngestJob(
        job_id="ingest-job-1",
        source_path="/tmp/design_doc.md",
        state=IngestJobState.DONE,
        submitted_at=100.0,
    )
    state = build_library_ingest_state(
        (done_job,),
        form=LibraryIngestFormState(),
        index_status_notice=(
            "Saved for keyword search — no embedding model configured."
        ),
    )

    class _Host(ConsolidatedCSSApp):
        def compose(self):
            yield LibraryIngestCanvas(state, id="library-ingest-canvas")

        def on_navigate_to_screen(self, event: NavigateToScreen) -> None:
            nav_events.append(event)

    async with _Host().run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        canvas = pilot.app.query_one("#library-ingest-canvas", LibraryIngestCanvas)
        receipt = canvas.query_one("#library-ingest-post-import-receipt", Static)
        assert receipt.display is True
        assert "design_doc.md" in str(receipt.content)
        _assert_inside(receipt, canvas.region)

        btn = canvas.query_one("#library-ingest-open-rag-settings", Button)
        assert btn.display is True
        assert str(btn.label) == "RAG & Embeddings settings"
        assert btn.region.width > 0 and btn.region.height > 0
        canvas.scroll_to_widget(btn, animate=False)
        await pilot.pause()
        _assert_inside(btn, canvas.region)
        btn.press()
        await pilot.pause()
        assert len(nav_events) == 1
        assert nav_events[0].screen_name == "settings"
        assert nav_events[0].screen_context == {"category": SettingsCategoryId.LIBRARY_RAG}


# --- WF3-02: Settings ▸ Library & RAG readiness & 80x24 Select fit ----------


def test_rag_embedding_readiness_line_formats_provider_model_and_extras() -> None:
    """WF3-02: at-a-glance Embedding readiness line names provider, model, and extras."""
    ready = build_rag_embedding_readiness_line(
        "mxbai-embed-large-v1",
        embedding_provider="local",
        extras_installed=True,
    )
    assert ready == "Embedding: local · mxbai-embed-large-v1"

    missing = build_rag_embedding_readiness_line(
        "text-embedding-3-small",
        embedding_provider="openai",
        extras_installed=False,
    )
    assert "openai · text-embedding-3-small" in missing
    assert "RAG extras not installed" in missing


@pytest.mark.asyncio
async def test_settings_rag_readiness_above_fold_and_select_unclipped_at_80x24(
    monkeypatch, tmp_path
) -> None:
    """WF3-02: Readiness card sits at top; Select renders 'Never' unclipped at 80x24."""
    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.test_destination_shells import (
        DestinationHarness,
        _active_destination_screen,
    )
    from Tests.UI.test_settings_configuration_hub import (
        _open_settings_category,
        _wire_rag_profile_adapter,
    )

    _wire_rag_profile_adapter(monkeypatch, tmp_path)
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(80, 24)) as pilot:
        await _open_settings_category(pilot, "#settings-category-library-rag")
        screen = _active_destination_screen(host)
        await pilot.pause()

        readiness = screen.query_one("#settings-library-rag-readiness-card", Vertical)
        defaults = screen.query_one("#settings-library-rag-console-defaults-card", Vertical)
        assert readiness.border_title == "Embedding & Index Readiness"
        assert readiness.region.y < defaults.region.y

        checkbox = screen.query_one(
            "#settings-library-rag-direct-library-tools", Checkbox
        )
        assert str(checkbox.label) == DIRECT_LIBRARY_TOOLS_CHECKBOX_LABEL

        auto_select = screen.query_one(
            "#settings-library-rag-auto-retrieve-default", Select
        )
        # Stacked vertically under compact workbench, Select has room for "Never"
        assert auto_select.region.width >= 16, (
            f"Automatic retrieval Select crushed to {auto_select.region.width} cols"
        )


# --- WF3-03: ConsoleLibraryAccessModal classes, copy, & 80x24 fit -----------


@pytest.mark.asyncio
async def test_console_library_access_modal_classes_copy_and_80x24_fit() -> None:
    """WF3-03: CSS hierarchy classes attached, plain readouts, fits at 80x24."""
    snap = ConsoleLibraryPolicySnapshot(
        auto_retrieve=ConsoleAutoRetrieve.NEVER,
        assistant_access=ConsoleAssistantLibraryAccess.BLOCKED,
        policy_revision=1,
        source="durable",
    )
    state = ConsoleLibraryPolicyDisplayState.from_snapshot(snap)
    assert "Agent search method:" in state.provider_intent_label
    assert "Last external destination:" in state.resolved_destination_label

    async def _noop(*_args, **_kwargs):
        return snap

    modal = ConsoleLibraryAccessModal(
        snapshot=snap,
        state=state,
        save_policy=_noop,
        reload_policy=_noop,
    )

    class _Host(ConsolidatedCSSApp):
        def on_mount(self) -> None:
            self.push_screen(modal)

    async with _Host().run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        await pilot.pause()
        assert len(modal.query(".console-library-access-local")) == 1
        assert len(modal.query(".console-library-access-axis-title")) == 2
        assert len(modal.query(".console-library-access-axis-copy")) >= 2

        box = modal.query_one("#console-library-access")
        for selector in (
            "#library-auto-policy",
            "#library-agent-policy",
            "#library-access-provider",
            "#library-access-destination",
            "#library-access-save",
            "#library-access-cancel",
        ):
            _assert_inside(modal.query_one(selector), box.region)


# --- WF3-04: ConsoleLibrarySearchModal auto-focus & 4 toggles above fold ----


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(120, 40), (80, 24)])
async def test_console_library_search_modal_focuses_query_and_fits_toggles(
    size: tuple[int, int],
) -> None:
    """WF3-04: query Input focused on mount and all 4 source toggles fit above fold."""
    modal = ConsoleLibrarySearchModal(item_scope_summary="Scope: everything")

    class _Host(ConsolidatedCSSApp):
        def on_mount(self) -> None:
            self.push_screen(modal)

    async with _Host().run_test(size=size) as pilot:
        await pilot.pause()
        await pilot.pause()
        query_input = modal.query_one("#console-rag-settings-query", Input)
        assert pilot.app.focused is query_input

        box = modal.query_one("#console-rag-settings")
        for selector in (
            "#console-rag-settings-query",
            "#console-rag-settings-source-notes",
            "#console-rag-settings-source-media",
            "#console-rag-settings-source-conversations",
            "#console-rag-settings-source-prompts",
            "#console-rag-settings-run",
            "#console-rag-settings-cancel",
        ):
            _assert_inside(modal.query_one(selector), box.region)


# --- WF3-05 & WF3-08: Direct Use in Console, empty source glyphs, routes ----


@pytest.mark.asyncio
async def test_search_rag_result_row_exposes_direct_use_in_console_button() -> None:
    """WF3-05: result rows expose immediate Use in Console without pre-selecting."""
    state = LibraryRagPanelState.from_values(
        source_counts={"notes": 1},
        query="architecture",
        mode="search",
        results=[
            {
                "document_title": "Architecture Spec",
                "source_id": "note-1",
                "source_type": "notes",
                "snippet": "Modular architecture notes.",
            }
        ],
    )
    assert state.selected_result_id == ""

    class _Host(ConsolidatedCSSApp):
        def compose(self):
            yield LibrarySearchRagPanel(state, id="library-search-rag-panel")

    async with _Host().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        direct_btn = pilot.app.query_one("#library-rag-use-result-0", Button)
        assert str(direct_btn.label) == "Use in Console"
        assert not pilot.app.query("#library-rag-use-selected-in-console")


def test_empty_source_toggle_omits_checkbox_and_ingest_route_is_mapped() -> None:
    """WF3-05 & WF3-08: 0-item sources use em-dash; 'ingest' maps to import row."""
    empty_opt = LibraryRagSourceOption(
        source_type="notes", label="Notes", count=0, selected=False, status="empty"
    )
    excluded_opt = LibraryRagSourceOption(
        source_type="notes", label="Notes", count=3, selected=False, status="ready"
    )
    selected_opt = LibraryRagSourceOption(
        source_type="notes", label="Notes", count=3, selected=True, status="ready"
    )
    assert scope_toggle_label(empty_opt) == "— Notes (0)"
    assert scope_toggle_label(excluded_opt) == "☐ Notes (3)"
    assert scope_toggle_label(selected_opt) == "☑ Notes (3)"
    assert LIBRARY_NAV_MODE_TO_ROW_ID["ingest"] == LIBRARY_ROW_INGEST_MEDIA


def test_index_status_notice_clears_on_recovery_import_and_clean_prep(
    monkeypatch,
) -> None:
    """WF3-01: stale index_status_notice clears on new local import or clean prep."""
    from types import SimpleNamespace

    from tldw_chatbook.Library import library_ingest_jobs as jobs_mod
    from tldw_chatbook.Library import library_ingest_state as state_mod

    registry = LibraryIngestJobRegistry()
    registry.set_index_status_notice("Semantic indexing failed — keyword search is ready.")
    assert registry.index_status_notice

    # While semantic indexing is still unavailable, submitting keeps the notice.
    monkeypatch.setattr(state_mod, "library_semantic_indexing_available", lambda: False)
    registry.submit(source_path="/tmp/first.md", origin="local")
    assert registry.index_status_notice

    # Once embeddings are configured, starting a new local batch clears it.
    monkeypatch.setattr(state_mod, "library_semantic_indexing_available", lambda: True)
    registry.submit(source_path="/tmp/second.md", origin="local")
    assert registry.index_status_notice == ""

    # Clean indexing preparation (no failure/guidance recorded during batch) clears it.
    registry.set_index_status_notice("Old indexing failure — keyword search is ready.")
    fake_app = SimpleNamespace(
        library_ingest_jobs=registry,
        call_from_thread=lambda fn, *args: fn(*args),
    )
    notify_prep = jobs_mod.index_preparation_notifier(fake_app)
    notify_prep("Downloading embedding model…")
    assert registry.index_status_notice == ""
    notify_prep(None)
    assert registry.index_status_notice == ""

    # If a failure was recorded during preparation, completion preserves it.
    notify_prep("Downloading embedding model…")
    registry.set_index_status_notice("New failure during batch")
    notify_prep(None)
    assert registry.index_status_notice == "New failure during batch"


@pytest.mark.asyncio
async def test_library_screen_inline_use_in_console_button_hands_off_to_console() -> None:
    """WF3-05: pressing #library-rag-use-result-0 on LibraryScreen opens Console."""
    from unittest.mock import Mock

    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.test_library_shell import (
        LibraryProductionCSSHarness,
        _StaticLibraryRagSearchService,
        _active_library_screen,
        _seed_conversations,
        _wait_for_library_rag_query_ready,
        _wait_for_library_shell,
        _wait_for_selector,
    )

    app = _build_test_app()
    _seed_conversations(app, [], notes=[{"id": "note-1", "title": "Architecture Spec"}])
    app.library_rag_search_service = _StaticLibraryRagSearchService(
        {
            "results": [
                {
                    "document_title": "Architecture Spec",
                    "source_id": "note-1",
                    "source_type": "notes",
                    "snippet": "Modular architecture notes.",
                }
            ]
        }
    )
    app.open_console_for_live_work = Mock()
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=(140, 40)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-search", Button).press()
        await _wait_for_selector(screen, pilot, "#library-rag-query-input")
        screen._rag_search_state.mode = "search"
        query_input = screen.query_one("#library-rag-query-input", Input)
        query_input.value = "architecture"
        await _wait_for_library_rag_query_ready(screen, pilot, "architecture")
        query_input.focus()
        await pilot.press("enter")
        await _wait_for_selector(screen, pilot, "#library-rag-use-result-0")

        use_btn = screen.query_one("#library-rag-use-result-0", Button)
        assert not use_btn.has_class("library-rag-result-action")
        use_btn.press()
        await pilot.pause()
        await pilot.pause()

        app.open_console_for_live_work.assert_called_once()
        kwargs = app.open_console_for_live_work.call_args.kwargs
        assert "Architecture Spec" in str(kwargs.get("title", "")) or (
            "Architecture Spec" in str(kwargs)
        )


def test_index_status_notice_survives_buffered_fifo_call_from_thread_on_first_run() -> None:
    """Critical #1: buffered FIFO call_from_thread never wipes failure/guidance notices."""
    from tldw_chatbook.Library.library_ingest_jobs import index_preparation_notifier
    from tldw_chatbook.app import TldwCli

    for method_name, raw_msg in (
        ("_notify_rag_indexing_failure", "Embedding download failed"),
        ("_notify_rag_indexing_guidance", "Configure an embedding model in Settings"),
    ):
        registry = LibraryIngestJobRegistry()
        fifo: list[tuple] = []

        class _BufferedApp:
            library_ingest_jobs = registry
            _note_ingest_index_status_notice_queued = (
                TldwCli._note_ingest_index_status_notice_queued
            )
            _record_ingest_index_status_notice = (
                TldwCli._record_ingest_index_status_notice
            )
            _notify_rag_indexing_failure = TldwCli._notify_rag_indexing_failure
            _notify_rag_indexing_guidance = TldwCli._notify_rag_indexing_guidance

            def notify(self, *_args, **_kwargs) -> None:
                pass

            def call_from_thread(self, fn, *args, **kwargs) -> None:
                fifo.append((fn, args, kwargs))

        fake_app = _BufferedApp()
        notify_prep = index_preparation_notifier(fake_app)

        # Background indexer thread runs start -> failure/guidance -> clean finally(None)
        # before the UI event loop drains any queued callbacks.
        notify_prep("Downloading embedding model…")
        getattr(fake_app, method_name)(raw_msg)
        notify_prep(None)

        for fn, args, kwargs in fifo:
            fn(*args, **kwargs)

        assert raw_msg in registry.index_status_notice
        assert "keyword search is ready" in registry.index_status_notice


@pytest.mark.asyncio
async def test_search_rag_retrieval_notice_renders_bracketed_why_without_markup_error() -> None:
    """Important #4: bracketed Why text like [Errno 61] renders literally with markup=False."""
    recovery_copy = (
        "Retrieval failed: Library Search/RAG retrieval\n"
        "Why: [Errno 61] Connection refused\n"
        "Next: Check Settings > Library & RAG\n"
    )
    state = LibraryRagPanelState.from_values(
        source_counts={"notes": 1},
        query="architecture",
        mode="rag",
        provider_name="openai",
        retrieval_status="failed",
        recovery_copy=recovery_copy,
    )

    class _Host(ConsolidatedCSSApp):
        def compose(self):
            yield LibrarySearchRagPanel(state, id="library-search-rag-panel")

    async with _Host().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        notice = pilot.app.query_one("#library-rag-retrieval-notice", Static)
        assert notice.display is True
        assert "[Errno 61] Connection refused" in str(notice.content)


@pytest.mark.asyncio
async def test_use_library_rag_result_row_ignores_out_of_range_index() -> None:
    """Important #3: stale/out-of-range row click never stages a previously selected row."""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock

    from tldw_chatbook.UI.Library_Modules.library_rag_search_controller import (
        LibraryRagSearchController,
    )

    panel_state = LibraryRagPanelState.from_values(
        source_counts={"notes": 1},
        query="architecture",
        mode="search",
        results=[
            {
                "document_title": "Architecture Spec",
                "source_id": "note-1",
                "source_type": "notes",
                "snippet": "Modular architecture notes.",
            }
        ],
    )
    existing_id = panel_state.results[0].result_id

    rag_state = SimpleNamespace(selected_result_id=existing_id)

    class _FakeController(LibraryRagSearchController):
        def __init__(self) -> None:
            self._rag_search_state_accessor = lambda: rag_state
            self._trailing_index_fn = lambda wid: int(str(wid).rsplit("-", 1)[-1])
            self._apply_library_rag_selection_in_place = AsyncMock(return_value=True)
            self._stage_library_rag_result_in_console = Mock()

        def _library_rag_panel_state(self):
            return panel_state

        async def _refresh_search_rag_panel_state_widgets(self) -> None:
            pass

    controller = _FakeController()
    stale_event = SimpleNamespace(
        button=SimpleNamespace(id="library-rag-use-result-99"),
        stop=Mock(),
    )
    await controller.use_library_rag_result_row_in_console(stale_event)

    assert controller._library_rag_selected_result_id == existing_id
    controller._stage_library_rag_result_in_console.assert_not_called()

    valid_event = SimpleNamespace(
        button=SimpleNamespace(id="library-rag-use-result-0"),
        stop=Mock(),
    )
    await controller.use_library_rag_result_row_in_console(valid_event)
    controller._stage_library_rag_result_in_console.assert_called_once()


def test_failed_persist_required_preserves_index_status_notice(monkeypatch) -> None:
    """Important #7: failing _persist_required leaves index_status_notice intact."""
    from tldw_chatbook.Library import library_ingest_state as state_mod

    class _FailingStore:
        def upsert_job(self, _job) -> None:
            raise OSError("disk full")

        def delete_job(self, _job_id: str) -> None:
            pass

    monkeypatch.setattr(state_mod, "library_semantic_indexing_available", lambda: True)
    registry = LibraryIngestJobRegistry()
    registry.attach_store(_FailingStore())
    registry.set_index_status_notice("Semantic indexing failed — keyword search is ready.")

    with pytest.raises(OSError, match="disk full"):
        registry.submit(
            source_path="/tmp/doc.md",
            origin="local",
            require_persisted=True,
        )

    assert (
        registry.index_status_notice
        == "Semantic indexing failed — keyword search is ready."
    )


def test_post_import_receipt_distinguishes_duplicate_match_and_server_origin() -> None:
    """Minor #10: duplicate match says Matched; server origin omits local keyword claim."""
    from tldw_chatbook.Library.library_ingest_jobs import INGEST_DUPLICATE_PROGRESS_PREFIX

    dup_job = LibraryIngestJob(
        job_id="ingest-job-1",
        source_path="/tmp/dup.md",
        state=IngestJobState.DONE,
        submitted_at=100.0,
        origin="local",
        progress={"message": f"{INGEST_DUPLICATE_PROGRESS_PREFIX} (id 42)"},
    )
    dup_state = build_library_ingest_state((dup_job,), form=LibraryIngestFormState())
    assert "Matched dup.md" in dup_state.post_import_receipt_line
    assert "keyword search" in dup_state.post_import_receipt_line

    server_job = LibraryIngestJob(
        job_id="ingest-job-2",
        source_path="/tmp/remote.pdf",
        state=IngestJobState.DONE,
        submitted_at=200.0,
        origin="server",
    )
    server_state = build_library_ingest_state(
        (server_job,), form=LibraryIngestFormState(), ingest_backend="server"
    )
    assert server_state.post_import_receipt_line == "✓ Imported remote.pdf"
