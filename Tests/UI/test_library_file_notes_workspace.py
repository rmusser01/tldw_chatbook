"""Focused mounted tests for Library File Notes."""

from __future__ import annotations

import asyncio
import hashlib
import sqlite3
import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import asynccontextmanager, contextmanager
from dataclasses import replace
from itertools import product
from pathlib import Path
from time import perf_counter
from unittest.mock import AsyncMock, patch

import pytest
from rich.cells import cell_len
from textual import events
from textual.app import App, ComposeResult
from textual.screen import ModalScreen, Screen

# Harness apps load the consolidated widget CSS the real app loads
# (TASK-15450); without it the widgets under test mount unstyled.
from Tests.app_module_patches import patch_app_global
from Tests.UI.consolidated_css import (
    APP_STYLESHEETS,
    ConsolidatedCSSApp,
)
from textual.color import Color
from textual.containers import Horizontal, Vertical
from textual.css.query import NoMatches
from textual.errors import NoWidget
from textual.widget import Widget
from textual.widgets import Button, Input, Static, TextArea, Tree

import Tests.UI._optional_module_stubs  # noqa: F401
import tldw_chatbook.Widgets.Library.library_file_notes_workspace as workspace_module  # noqa: E402
import tldw_chatbook.UI.Screens.library_screen as library_screen_module  # noqa: E402
from tldw_chatbook.config import ConfigMutationResult  # noqa: E402
from tldw_chatbook.css.Themes.themes import ALL_THEMES  # noqa: E402
from tldw_chatbook.Library.library_shell_state import (  # noqa: E402
    LIBRARY_DISABLED_ACTION_MARKER,
    LIBRARY_ROW_BROWSE_MEDIA,
    LIBRARY_ROW_BROWSE_NOTES,
    LIBRARY_ROW_BROWSE_SEARCH,
    LIBRARY_ROW_CREATE_NOTE,
    LIBRARY_ROW_INGEST_MEDIA,
)
from tldw_chatbook.Library.library_rail_state import LibraryLifecycle  # noqa: E402
from tldw_chatbook.Notes.file_notes_replica import FileNotesReplica  # noqa: E402
from tldw_chatbook.Notes.file_notes_git_commit import CommitOutcome  # noqa: E402
from tldw_chatbook.Notes.file_notes_session_owner import (  # noqa: E402
    FileNotesSessionOwner,
    SessionChange,
)
from tldw_chatbook.Notes.file_notes_service import (  # noqa: E402
    ACTIVATION_WARNING,
    INTERACTIVE_FILE_CHARS,
    LARGE_FILE_EXCERPT_CHARS,
    FileNoteEntry,
    FileNotesService,
    OperationResult,
    ReconcileResult,
    ScanResult,
)
from tldw_chatbook.UI.Screens.library_screen import LibraryScreen  # noqa: E402
from tldw_chatbook.UI.Library_Modules.library_notes_work_session import (  # noqa: E402
    NotesWorkSessionPhase,
)
from tldw_chatbook.Widgets.Library.library_file_notes_workspace import (  # noqa: E402
    FileNotesConflictCompareDialog,
    LibraryFileNotesWorkspace,
)
from tldw_chatbook.Widgets.Library.library_file_notes_git_panel import (  # noqa: E402
    CommitResultProjection,
    LibraryFileNotesGitPanel,
    PushPanelResultProjection,
)
from tldw_chatbook.Widgets.Library.library_adaptive_reader_shell import (  # noqa: E402
    LibraryAdaptiveReaderShell,
)
from Tests.UI.test_library_shell import (  # noqa: E402
    LIBRARY_TEST_SIZE,
    LibraryHarness,
    _seed_conversations,
    _two_conversations,
    _two_notes,
    _wait_for_condition,
    _open_note_editor,
    _wait_for_library_shell,
    _wait_for_selector,
)
from Tests.UI.app_factory import _build_test_app as _build_tldw_test_app  # noqa: E402


def _build_test_app(*args, **kwargs):
    """Force the legacy (graduated) Library profile this suite assumes.

    TASK-19602: under the pytest sandbox the factory builds a NEW profile
    (lifecycle UNKNOWN -> landing surfaces), which strands the
    Database-Notes switch contract; mirrors test_library_shell.py's
    wrapper. Pass ``preserve_profile_admission=True`` for new-profile
    tests.
    """
    app = _build_tldw_test_app(*args, **kwargs)
    if not kwargs.pop("preserve_profile_admission", False):
        app.library_new_profile_admission = False
    return app


def test_static_content_gate_skips_equal_copy_but_updates_changed_copy() -> None:
    target = Static("unchanged")

    with patch.object(target, "update") as update:
        LibraryFileNotesWorkspace._update_static_content(target, "unchanged")
        update.assert_not_called()

        LibraryFileNotesWorkspace._update_static_content(target, "changed")
        update.assert_called_once_with("changed")


class _WorkspaceHarness(ConsolidatedCSSApp):
    """Mount one retained workspace without the rest of Library."""

    CSS_PATH = [str(path) for path in APP_STYLESHEETS]

    def __init__(self, workspace: LibraryFileNotesWorkspace) -> None:
        super().__init__()
        self.workspace = workspace

    def compose(self) -> ComposeResult:
        yield self.workspace


class _CssTrueWorkspaceHarness(_WorkspaceHarness):
    """Mount File Notes with the production bundle and shipped themes."""

    CSS_PATH = [str(path) for path in APP_STYLESHEETS]

    def on_mount(self) -> None:
        for theme in ALL_THEMES:
            self.register_theme(theme)


class _TwoWorkspaceHarness(ConsolidatedCSSApp):
    """Mount two workspaces that share one process owner."""

    CSS_PATH = [str(path) for path in APP_STYLESHEETS]

    def __init__(
        self,
        first: LibraryFileNotesWorkspace,
        second: LibraryFileNotesWorkspace,
    ) -> None:
        super().__init__()
        self.first = first
        self.second = second

    def compose(self) -> ComposeResult:
        with Vertical(id="first-workspace-host"):
            yield self.first
        with Vertical(id="second-workspace-host"):
            yield self.second


class _DynamicWorkspaceHarness(ConsolidatedCSSApp):
    """Mount a second workspace after the first is already running."""

    CSS_PATH = [str(path) for path in APP_STYLESHEETS]

    def __init__(self, workspace: LibraryFileNotesWorkspace) -> None:
        super().__init__()
        self.workspace = workspace

    def compose(self) -> ComposeResult:
        with Vertical(id="primary-workspace-host"):
            yield self.workspace
        yield Vertical(id="dynamic-workspace-host")


def test_workspace_transition_admission_is_exact_binding_and_idempotent(
    tmp_path: Path,
) -> None:
    owner = FileNotesSessionOwner()
    binding = owner.select_root(tmp_path / "notes")
    workspace = LibraryFileNotesWorkspace(
        root=tmp_path / "notes",
        replica=None,
        session_owner=owner,
    )
    workspace._session_binding = binding

    release = workspace.acquire_transition("source")
    assert callable(release)
    assert owner.try_acquire_mutation(binding) is None
    release()
    release()

    mutation = owner.try_acquire_mutation(binding)
    assert mutation is not None
    assert workspace.acquire_transition("screen") is False
    mutation.release()


def test_reconcile_tolerates_projection_disappearing_during_unmount(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = LibraryFileNotesWorkspace(root=None, replica=None)
    workspace._active = True
    projection_attempts: list[bool | None] = []

    def missing_root_surface(*, offline: bool | None = None) -> None:
        projection_attempts.append(offline)
        raise NoMatches("root surface was removed during unmount")

    # Reproduce the teardown window itself: the initial lifecycle guard has
    # passed, but descendants disappear before the first projection query.
    monkeypatch.setattr(
        LibraryFileNotesWorkspace,
        "is_mounted",
        property(lambda _workspace: True),
    )
    monkeypatch.setattr(
        LibraryFileNotesWorkspace,
        "children",
        property(lambda _workspace: (object(),)),
    )
    monkeypatch.setattr(workspace, "_update_root_surface", missing_root_surface)

    applied = workspace._apply_reconcile(
        ReconcileResult(status="ok"),
        ("deleted.md",),
    )

    assert applied is False
    assert projection_attempts == [False]
    assert workspace.entries == {}
    assert workspace._deleted_paths == ("deleted.md",)


def test_scan_and_reconcile_clear_stale_replica_warning() -> None:
    """A clean service result must clear a warning from the prior result."""
    workspace = LibraryFileNotesWorkspace(root=None, replica=None)

    workspace._runtime_warning = "stale scan warning"
    workspace._adopt_scan_state(ScanResult(status="ok"), ())
    assert workspace._runtime_warning == ""

    workspace._runtime_warning = "stale reconcile warning"
    workspace._apply_reconcile(ReconcileResult(status="ok"), ())
    assert workspace._runtime_warning == ""


async def _wait_until(
    pilot,
    predicate: Callable[[], bool],
    message: str,
    *,
    attempts: int = 150,
) -> None:
    for _ in range(attempts):
        if predicate():
            return
        await pilot.pause(0.02)
    raise AssertionError(message)


@asynccontextmanager
async def _production_workspace_context(
    workspace: LibraryFileNotesWorkspace,
    *,
    size: tuple[int, int],
):
    """Mount File Notes through the production TldwCli and Library screen."""
    app = _build_test_app(configured_default="library")

    def settings_without_splash(section, key=None, default=None):
        if section == "splash_screen" and key == "enabled":
            return False
        return default

    with patch_app_global(
        "get_cli_setting",
        side_effect=settings_without_splash,
    ):
        async with app.run_test(size=size) as pilot:
            await _wait_until(
                pilot,
                lambda: isinstance(app.screen, LibraryScreen),
                "production app did not mount Library",
            )
            screen = app.screen
            assert isinstance(screen, LibraryScreen)
            screen._notes_state.file_notes_workspace_factory = lambda: workspace
            await _wait_for_library_shell(screen, pilot)
            await screen._select_library_rail_row(LIBRARY_ROW_BROWSE_NOTES)
            await _wait_until(
                pilot,
                lambda: bool(screen.query("#library-notes-source-files")),
                "Library Notes source selector did not mount",
            )
            screen.query_one("#library-notes-source-files", Button).press()
            await _wait_until(
                pilot,
                lambda: (
                    workspace.initialized
                    and workspace.is_mounted
                    and screen._notes_state.file_notes_workspace is workspace
                ),
                "production Library did not mount File Notes",
            )
            yield pilot


def _static_text(workspace: LibraryFileNotesWorkspace, selector: str) -> str:
    widget = workspace.query_one(selector)
    renderable = widget.label if isinstance(widget, Button) else widget.renderable
    return getattr(renderable, "plain", str(renderable))


def _relative_luminance(color) -> float:
    """Return WCAG relative luminance for a Rich color."""
    triplet = color.get_truecolor()

    def channel(value: int) -> float:
        srgb = value / 255
        return srgb / 12.92 if srgb <= 0.04045 else ((srgb + 0.055) / 1.055) ** 2.4

    return (
        0.2126 * channel(triplet.red)
        + 0.7152 * channel(triplet.green)
        + 0.0722 * channel(triplet.blue)
    )


def _contrast_ratio(first, second) -> float:
    """Return WCAG contrast for two Rich colors."""
    lighter, darker = sorted(
        (_relative_luminance(first), _relative_luminance(second)),
        reverse=True,
    )
    return (lighter + 0.05) / (darker + 0.05)


def _painted_style_of_text(app: App, region, needle: str):
    """Return the compositor style that actually paints ``needle``."""
    strips = list(app.screen._compositor.render_strips())
    for y in range(region.y, region.y + region.height):
        if y >= len(strips):
            break
        segments = list(strips[y]._segments)
        row_text = "".join(segment.text for segment in segments)
        index = row_text.find(needle)
        if index == -1:
            continue
        x = 0
        for segment in segments:
            if x + len(segment.text) > index:
                return segment.style
            x += len(segment.text)
    return None


def _seen_cells(widget: Widget) -> int:
    """Columns of ``widget`` inside its compositor clip and the screen.

    TASK-38757: ``region.width > 0`` holds for a widget laid out wholly past
    its parent's clip, so it cannot show a control is visible.
    """
    screen = widget.screen
    try:
        clip = screen.find_widget(widget).clip
    except NoWidget:
        return 0
    region = widget.region
    return min(region.right, clip.right, screen.size.width) - max(region.x, clip.x, 0)


def _painted_text_in_region(app: App, region) -> str:
    """Return only compositor cells painted inside ``region``."""
    strips = list(app.screen._compositor.render_strips())
    return "\n".join(
        strips[y].crop(region.x, region.right).text.rstrip()
        for y in range(region.y, region.bottom)
    )


def _assert_legible_painted_text(
    app: App,
    widget,
    needle: str,
    *,
    theme_name: str,
    minimum_ratio: float = 3.0,
) -> None:
    style = _painted_style_of_text(app, widget.region, needle)
    assert style is not None and style.color is not None
    assert style.bgcolor is not None
    ratio = _contrast_ratio(style.color, style.bgcolor)
    assert ratio >= minimum_ratio, (
        f"{theme_name}: {needle!r} paints at {ratio:.2f}:1, below {minimum_ratio}:1"
    )


def _show_disabled_git_result(
    workspace: LibraryFileNotesWorkspace,
) -> tuple[LibraryFileNotesGitPanel, Button]:
    """Project a visible unavailable Git action with an explicit recovery."""
    workspace._work_mode = "manage"
    workspace._navigator_mode = "git"
    workspace._narrow_view = "editor"
    workspace._sync_work_mode()
    workspace._apply_responsive_layout(workspace.size.width)
    panel = workspace.query_one(
        "#file-notes-git-panel",
        LibraryFileNotesGitPanel,
    )
    panel.render_push_result(
        PushPanelResultProjection(
            title="Remote state could not be confirmed",
            message="The reviewed commit may or may not have reached the remote.",
            action="check_remote_again",
            action_enabled=False,
            disabled_reason=(
                "Restore network access, then activate Check remote again."
            ),
        ),
        operation_id=1,
    )
    return panel, panel.query_one("#file-notes-git-push-check-remote", Button)


def _tree_labels(tree: Tree) -> list[str]:
    labels: list[str] = []

    def visit(node) -> None:
        label = getattr(node.label, "plain", str(node.label))
        labels.append(label)
        for child in node.children:
            visit(child)

    visit(tree.root)
    return labels


def _tree_node_count(tree: Tree) -> int:
    """Return the number of currently materialized nodes, including root."""
    return len(_tree_labels(tree))


@pytest.mark.asyncio
async def test_folder_files_builds_shared_adaptive_reader_roles(
    tmp_path: Path,
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    (root / "draft.md").write_text("draft", encoding="utf-8")
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica_path=tmp_path / "replica.sqlite",
        poll_interval=10,
    )
    app = _build_test_app()
    _seed_conversations(
        app,
        _two_conversations(),
        notes=[{"id": "db-note", "title": "Database note", "content": "body"}],
    )
    screen = LibraryScreen(app, file_notes_workspace_factory=lambda: workspace)

    async with LibraryHarness(app, screen=screen).run_test(size=(160, 45)) as pilot:
        await _wait_for_library_shell(screen, pilot)
        await screen._select_library_rail_row(LIBRARY_ROW_BROWSE_NOTES)
        await _wait_until(
            pilot,
            lambda: bool(screen.query("#library-notes-source-files")),
            "Notes source chooser did not mount",
        )
        screen.query_one("#library-notes-source-files", Button).press()
        await _wait_until(
            pilot,
            lambda: workspace.initialized and workspace.is_mounted,
            "Folder Files did not mount",
        )

        shells = workspace.query(LibraryAdaptiveReaderShell)
        assert len(shells) == 1
        shell = shells.first()
        assert shell.id == "library-file-notes-reader-shell"
        assert shell.library is workspace.query_one("#library-file-notes-rail")
        assert shell.items is workspace.query_one("#file-notes-navigator")
        assert shell.work is workspace.query_one("#file-notes-work")
        assert shell.items.query_one("#file-notes-tree", Tree).is_mounted
        assert shell.work.query_one("#file-notes-editor", TextArea).is_mounted
        assert shell.work.query_one(
            "#file-notes-git-panel", LibraryFileNotesGitPanel
        ).is_mounted
        assert shell.work.query_one("#file-notes-resolution-actions").is_mounted
        assert shell.library_grip.region.width == 5
        assert shell.items_grip.region.width == 5

        identities = tuple(
            map(
                id,
                (
                    shell,
                    shell.library,
                    shell.items,
                    shell.work,
                    shell.items.query_one("#file-notes-tree"),
                    shell.work.query_one("#file-notes-editor"),
                    shell.work.query_one("#file-notes-git-panel"),
                    shell.work.query_one("#file-notes-resolution-actions"),
                ),
            )
        )
        shell.items_grip.press()
        await pilot.pause()
        shell.items_grip.press()
        await pilot.pause()
        assert (
            tuple(
                map(
                    id,
                    (
                        shell,
                        shell.library,
                        shell.items,
                        shell.work,
                        shell.items.query_one("#file-notes-tree"),
                        shell.work.query_one("#file-notes-editor"),
                        shell.work.query_one("#file-notes-git-panel"),
                        shell.work.query_one("#file-notes-resolution-actions"),
                    ),
                )
            )
            == identities
        )

    await workspace.shutdown()


@pytest.mark.asyncio
async def test_folder_files_active_rail_is_unique_and_receives_screen_sync(
    tmp_path: Path,
) -> None:
    """Files focus, selection, and lifecycle target its visible retained rail."""
    root = tmp_path / "notes"
    root.mkdir()
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica_path=tmp_path / "replica.sqlite",
        poll_interval=10,
    )
    app = _build_test_app()
    _seed_conversations(app, _two_conversations(), notes=[])
    screen = LibraryScreen(app, file_notes_workspace_factory=lambda: workspace)

    async with LibraryHarness(app, screen=screen).run_test(size=(160, 45)) as pilot:
        await _wait_for_library_shell(screen, pilot)
        await screen._select_library_rail_row(LIBRARY_ROW_BROWSE_NOTES)
        await _wait_until(
            pilot,
            lambda: bool(screen.query("#library-notes-source-files")),
            "Notes source chooser did not mount",
        )
        database_rail = screen.query_one("#library-rail")
        screen.query_one("#library-notes-source-files", Button).press()
        await _wait_until(
            pilot,
            lambda: workspace.initialized and workspace.is_mounted,
            "Folder Files did not mount",
        )

        files_rail = workspace._reader_shell.library
        rail_ids = [rail.id for rail in screen.query(".destination-workbench-pane")]
        assert files_rail.id == "library-file-notes-rail"
        assert len(rail_ids) == len(set(rail_ids))
        assert screen._active_library_rail() is files_rail
        assert files_rail.display and not database_rail.display

        visible_row = files_rail.query_one(
            f"#library-row-{LIBRARY_ROW_BROWSE_NOTES}", Button
        )
        screen.set_focus(visible_row)
        await pilot.pause()
        assert screen.focused is visible_row
        assert screen._library_notes_focus_stage(visible_row) == "rail"

        database_selection = database_rail.shell.selected_row_id
        library_screen_module._sync_library_canvas(screen, "notes")
        assert files_rail.shell.selected_row_id == LIBRARY_ROW_BROWSE_NOTES
        assert database_rail.shell.selected_row_id == database_selection

        database_lifecycle = database_rail.lifecycle
        screen._library_onboarding_all_empty = True
        screen._sync_library_rail_lifecycle_presentation()
        await _wait_until(
            pilot,
            lambda: (
                screen.focused is not None
                and files_rail in screen.focused.ancestors_with_self
            ),
            "Lifecycle reconciliation restored focus into the hidden Database rail",
        )
        assert screen.focused is not None
        assert screen.focused.id == visible_row.id
        assert database_rail not in screen.focused.ancestors_with_self
        assert files_rail.onboarding_all_empty is True
        assert database_rail.lifecycle is database_lifecycle

        host = screen.query_one("#library-shell-grid", Horizontal)
        old_shell = workspace._reader_shell
        await host.remove_children()
        await _wait_until(
            pilot,
            lambda: not workspace._active,
            "Files workspace did not unmount for fallback composition",
        )
        screen.refresh(recompose=True)
        await _wait_until(
            pilot,
            lambda: (
                workspace._active
                and workspace._reader_shell is not None
                and workspace._reader_shell is not old_shell
            ),
            "Files-only fallback composition did not settle",
        )
        remounted_rail = workspace._reader_shell.library
        remounted_row = remounted_rail.query_one(
            f"#library-row-{LIBRARY_ROW_BROWSE_NOTES}", Button
        )
        screen.set_focus(remounted_row)
        await pilot.pause()
        assert screen._active_library_rail() is remounted_rail
        assert screen._library_notes_focus_stage(remounted_row) == "rail"

    await workspace.shutdown()


@pytest.mark.asyncio
async def test_folder_files_shared_shell_retains_state_across_breakpoints(
    tmp_path: Path,
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    (root / "folder").mkdir()
    (root / "folder" / "draft.md").write_text(
        "first line\n" + "scroll line\n" * 80,
        encoding="utf-8",
    )
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica_path=tmp_path / "replica.sqlite",
        poll_interval=10,
        autosave_delay=30,
    )
    app = _build_test_app()
    _seed_conversations(app, _two_conversations(), notes=[])
    screen = LibraryScreen(app, file_notes_workspace_factory=lambda: workspace)

    async with LibraryHarness(app, screen=screen).run_test(size=(160, 45)) as pilot:
        await _wait_for_library_shell(screen, pilot)
        await screen._select_library_rail_row(LIBRARY_ROW_BROWSE_NOTES)
        await _wait_until(
            pilot,
            lambda: bool(screen.query("#library-notes-source-files")),
            "Notes source chooser did not mount",
        )
        screen.query_one("#library-notes-source-files", Button).press()
        await _wait_until(
            pilot,
            lambda: workspace.initialized and workspace.is_mounted,
            "Folder Files did not mount",
        )
        assert await workspace.open_path("folder/draft.md")
        # Opening holds a path transition, which moves the session owner's
        # revision. The next refresh then rehydrates Git state and resets
        # the push phase this test sets below. Left to the 10 s poll tick,
        # that refresh can land inside the resize loop under load, so run
        # it now, before any state is set (TASK-38648).
        assert await workspace.refresh_files()

        shell = workspace.query_one(
            "#library-file-notes-reader-shell", LibraryAdaptiveReaderShell
        )
        tree = workspace.query_one("#file-notes-tree", Tree)
        folder = next(
            node
            for node in tree.root.children
            if getattr(node.data, "relative_path", None) == "folder"
        )
        folder.expand()
        tree.move_cursor(folder)
        search = workspace.query_one("#file-notes-search", Input)
        search.value = "scroll"
        editor = workspace.query_one("#file-notes-editor", TextArea)
        _replace_editor_text(editor, "retained draft\n" + "body\n" * 80)
        editor.selection = editor.selection.__class__((0, 1), (0, 7))
        editor.scroll_to(y=12, animate=False, force=True, immediate=True)
        workspace._set_save_state("conflict", "disk changed")
        workspace._conflict_resolution_active = True
        workspace._update_controls()
        workspace._push_phase = "needs_attention"
        workspace._render_session_git_label(3)
        await pilot.pause()

        git_panel = workspace.query_one(
            "#file-notes-git-panel", LibraryFileNotesGitPanel
        )
        recovery = workspace.query_one("#file-notes-resolution-actions")
        autosave_timer = workspace._autosave_timer
        identities = tuple(
            map(
                id,
                (
                    shell,
                    shell.library,
                    shell.items,
                    shell.work,
                    tree,
                    search,
                    editor,
                    editor.history,
                    git_panel,
                    recovery,
                ),
            )
        )
        editor_state = (
            editor.text,
            editor.cursor_location,
            editor.selection,
            int(editor.scroll_y),
        )

        shell.items_grip.press()
        await pilot.pause()
        shell.items_grip.press()
        await pilot.pause()
        for width in (160, 120, 119, 160, 100, 80, 79, 60):
            await pilot.resize_terminal(width, 32)
            await _wait_until(
                pilot,
                lambda: shell.region.width > 0 and shell.region.width <= width,
                f"Folder shell did not settle at {width} columns",
            )
            assert shell.library_grip.region.width == 5
            assert shell.items_grip.region.width == 5
            assert (
                tuple(
                    map(
                        id,
                        (
                            shell,
                            shell.library,
                            shell.items,
                            shell.work,
                            tree,
                            search,
                            editor,
                            editor.history,
                            git_panel,
                            recovery,
                        ),
                    )
                )
                == identities
            )
            assert (
                editor.text,
                editor.cursor_location,
                editor.selection,
                int(editor.scroll_y),
            ) == editor_state
            assert folder.is_expanded
            assert tree.cursor_node is folder
            assert search.value == "scroll"
            assert workspace.save_state == "conflict"
            assert workspace.conflict_resolution_active
            assert workspace._push_phase == "needs_attention"
            assert workspace._autosave_timer is autosave_timer

    await workspace.shutdown()


@pytest.mark.asyncio
async def test_folder_files_automatic_items_priority_does_not_steal_focus_or_persist(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Responsive Items priority is not a manual reopen or config mutation."""
    root = tmp_path / "notes"
    root.mkdir()
    (root / "draft.md").write_text("body", encoding="utf-8")
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica_path=tmp_path / "replica.sqlite",
        poll_interval=10,
        autosave_delay=30,
    )
    app = _build_test_app()
    _seed_conversations(app, _two_conversations(), notes=[])
    screen = LibraryScreen(app, file_notes_workspace_factory=lambda: workspace)
    persisted: list[tuple[str, str, bool]] = []

    def save_preference(section: str, key: str, value: bool) -> bool:
        persisted.append((section, key, value))
        return True

    monkeypatch.setattr(
        library_screen_module,
        "save_setting_to_cli_config",
        save_preference,
    )

    async with LibraryHarness(app, screen=screen).run_test(size=(160, 45)) as pilot:
        await _wait_for_library_shell(screen, pilot)
        await screen._select_library_rail_row(LIBRARY_ROW_BROWSE_NOTES)
        await _wait_until(
            pilot,
            lambda: bool(screen.query("#library-notes-source-files")),
            "Notes source chooser did not mount",
        )
        screen.query_one("#library-notes-source-files", Button).press()
        await _wait_until(
            pilot,
            lambda: workspace.initialized and workspace.is_mounted,
            "Folder Files did not mount",
        )
        assert await workspace.open_path("draft.md")
        shell = workspace.query_one(
            "#library-file-notes-reader-shell", LibraryAdaptiveReaderShell
        )
        tree = workspace.query_one("#file-notes-tree", Tree)
        editor = workspace.query_one("#file-notes-editor", TextArea)

        screen.set_focus(tree)
        await pilot.pause()
        assert shell._last_focused_descendant["items"] is tree
        shell.items_grip.press()
        await _wait_until(
            pilot,
            lambda: not shell.effective_layout.items_open,
            "Manual Items close did not settle",
        )
        await _wait_until(
            pilot,
            lambda: bool(persisted),
            "Manual Items close did not persist",
        )
        persisted.clear()

        # TASK-38695: 79 columns crosses the compact breakpoint, and that
        # transition restores the focus it captured (the Items grip) twice,
        # the second time a few turns later. Focusing the editor before the
        # second restore lands lets it move focus back to the grip, and the
        # Items reopen at 78 then takes it to New (seen on a Linux CI runner).
        # Wait for that settled restore before placing focus.
        settled: list[object] = []
        controller_type = type(screen._notes_controller)
        restore_settled = controller_type._restore_library_notes_settled_focus

        def record_settled_restore(controller, *args, **kwargs):
            settled.append(args)
            return restore_settled(controller, *args, **kwargs)

        monkeypatch.setattr(
            controller_type,
            "_restore_library_notes_settled_focus",
            record_settled_restore,
        )
        await pilot.resize_terminal(79, 30)
        await _wait_until(
            pilot,
            lambda: workspace.narrow and bool(settled),
            "Folder Files did not enter narrow geometry",
        )
        workspace._narrow_view = "navigator"
        screen.set_focus(editor)
        await pilot.pause()
        await pilot.resize_terminal(78, 30)
        await _wait_until(
            pilot,
            lambda: (
                workspace.narrow
                and shell.effective_layout.priority_pane == "items"
                and shell.effective_layout.items_open
                and screen.focused is editor
            ),
            "Automatic narrow Items priority did not settle with the editor focused",
        )
        assert editor.has_focus
        assert persisted == []

        # A real grip close/reopen still restores the remembered Items target.
        shell.items_grip.press()
        await _wait_until(
            pilot,
            lambda: not shell.effective_layout.items_open,
            "Second manual Items close did not settle",
        )
        shell.items_grip.press()
        await _wait_until(
            pilot,
            lambda: shell.effective_layout.items_open and screen.focused is tree,
            "Manual Items reopen did not restore the retained tree focus",
        )

    await workspace.shutdown()


@asynccontextmanager
async def _folder_files_compact_transition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Folder files at 160x45, resized to 79x30 with the settled restore held.

    Shared by TASK-38957's Tab case and TASK-39050's click case. Yields
    ``(screen, pilot, workspace, editor, held, settled_restore)`` once the
    compact transition has queued its settled restore. TASK-39050 review:
    every wait is a wall-clock deadline (``_wait_for_condition``, 15 s); the
    file's ``_wait_until`` counts 150 pauses, which ran out at the mount under
    load 35-55.
    """
    root = tmp_path / "notes"
    root.mkdir()
    (root / "draft.md").write_text("body", encoding="utf-8")
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica_path=tmp_path / "replica.sqlite",
        poll_interval=10,
        autosave_delay=30,
    )
    app = _build_test_app()
    _seed_conversations(app, _two_conversations(), notes=[])
    screen = LibraryScreen(app, file_notes_workspace_factory=lambda: workspace)
    monkeypatch.setattr(
        library_screen_module,
        "save_setting_to_cli_config",
        lambda *_args, **_kwargs: True,
    )

    async with LibraryHarness(app, screen=screen).run_test(size=(160, 45)) as pilot:
        await _wait_for_library_shell(screen, pilot)
        await screen._select_library_rail_row(LIBRARY_ROW_BROWSE_NOTES)
        await _wait_for_condition(
            pilot,
            lambda: bool(screen.query("#library-notes-source-files")),
            message="Notes source chooser did not mount",
        )
        screen.query_one("#library-notes-source-files", Button).press()
        await _wait_for_condition(
            pilot,
            lambda: workspace.initialized and workspace.is_mounted,
            message="Folder Files did not mount",
        )
        assert await workspace.open_path("draft.md")
        shell = workspace.query_one(
            "#library-file-notes-reader-shell", LibraryAdaptiveReaderShell
        )
        editor = workspace.query_one("#file-notes-editor", TextArea)
        screen.set_focus(workspace.query_one("#file-notes-tree", Tree))
        await pilot.pause()
        shell.items_grip.press()
        await _wait_for_condition(
            pilot,
            lambda: not shell.effective_layout.items_open,
            message="Manual Items close did not settle",
        )

        held: list[tuple[object, tuple, dict]] = []
        controller_type = type(screen._notes_controller)
        settled_restore = controller_type._restore_library_notes_settled_focus

        def hold(controller, *args, **kwargs):
            held.append((controller, args, kwargs))

        monkeypatch.setattr(
            controller_type, "_restore_library_notes_settled_focus", hold
        )
        await pilot.resize_terminal(79, 30)
        await _wait_for_condition(
            pilot,
            lambda: workspace.narrow and bool(held) and editor.region.width > 0,
            message="the compact transition did not queue its settled restore",
        )
        yield screen, pilot, workspace, editor, held, settled_restore

    await workspace.shutdown()


@pytest.mark.asyncio
async def test_folder_files_user_focus_between_compact_restores_is_kept(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TASK-38957: the compact transition restores the focus it captured, then
    again a few turns later. In Folder files a user's focus change in between
    did not advance the Notes focus generation (only Database Notes, the rail,
    Media and Conversations did), so the settled restore took focus back.
    Here the settled restore is held, the user Tabs to the editor, and the
    restore then runs: the editor keeps focus. (TASK-39050 covers the click.)"""
    async with _folder_files_compact_transition(tmp_path, monkeypatch) as (
        screen,
        pilot,
        _workspace,
        editor,
        held,
        settled_restore,
    ):
        for _ in range(20):  # the user's own choice, between the restores
            if editor.has_focus:
                break
            await pilot.press("tab")
            await pilot.pause()
        assert editor.has_focus, screen.focused
        controller, args, kwargs = held.pop(0)
        settled_restore(controller, *args, **kwargs)
        for _ in range(3):
            await pilot.pause()
        assert editor.has_focus, screen.focused


@pytest.mark.asyncio
async def test_database_notes_click_between_compact_restores_is_kept(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TASK-39050: Textual focuses a clicked control before the screen hears
    the click's MouseDown, and only real input ends a resize's settling. So
    after a resize across the compact breakpoint the first click's focus read
    as programmatic: the focus generation stayed put, and the transition's
    held settled restore took focus back to the body. The click on the title
    must advance the generation and keep the title."""
    app = _build_test_app()
    _seed_conversations(app, _two_conversations(), notes=_two_notes())
    screen = LibraryScreen(app)

    async with LibraryHarness(app, screen=screen).run_test(size=(170, 48)) as pilot:
        await _wait_for_library_shell(screen, pilot)
        await _open_note_editor(screen, pilot)
        body = screen.query_one("#library-note-body", TextArea)
        body.focus()
        await pilot.pause()

        held: list[tuple[object, tuple, dict]] = []
        controller_type = type(screen._notes_controller)
        settled_restore = controller_type._restore_library_notes_settled_focus

        def hold(controller, *args, **kwargs):
            held.append((controller, args, kwargs))

        monkeypatch.setattr(
            controller_type, "_restore_library_notes_settled_focus", hold
        )
        await pilot.resize_terminal(100, 30)
        await _wait_for_condition(
            pilot,
            lambda: (
                screen._notes_state.compact and bool(held) and screen.focused is body
            ),
            message="the compact transition did not queue its settled restore",
        )
        # No input since the resize: the click below is the first.
        assert screen._notes_state.resize_settling
        title = screen.query_one("#library-note-title", Input)
        generation = screen._notes_state.focus_intent_generation
        await pilot.click(title)  # the user's own choice, between the restores
        assert title.has_focus, screen.focused
        assert screen._notes_state.focus_intent_generation > generation
        controller, args, kwargs = held.pop(0)
        settled_restore(controller, *args, **kwargs)
        for _ in range(3):
            await pilot.pause()
        assert title.has_focus, screen.focused


@pytest.mark.asyncio
async def test_folder_files_click_between_compact_restores_is_kept(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TASK-39050: TASK-38957's case with a click instead of Tab. Textual
    focuses the clicked control before the screen hears the click's MouseDown,
    and only real input ends a resize's settling, so after a resize the first
    click's focus read as programmatic: the focus generation stayed put and the
    held settled restore took focus back to the Items grip. The click must
    advance the generation and keep the editor."""
    async with _folder_files_compact_transition(tmp_path, monkeypatch) as (
        screen,
        pilot,
        _workspace,
        editor,
        held,
        settled_restore,
    ):
        # No input since the resize: the click below is the first.
        assert screen._notes_state.resize_settling
        assert not editor.has_focus, screen.focused
        generation = screen._notes_state.focus_intent_generation
        await pilot.click(editor)  # the user's own choice, between the restores
        assert editor.has_focus, screen.focused
        assert screen._notes_state.focus_intent_generation > generation
        controller, args, kwargs = held.pop(0)
        settled_restore(controller, *args, **kwargs)
        for _ in range(3):
            await pilot.pause()
        assert editor.has_focus, screen.focused


@pytest.mark.asyncio
async def test_folder_files_forced_recompose_recovers_inflight_autosave_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A screen fallback remount observes, then safely retries, one live save."""
    root = tmp_path / "notes"
    root.mkdir()
    source = root / "draft.md"
    source.write_text("body", encoding="utf-8")
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica_path=tmp_path / "replica.sqlite",
        poll_interval=10,
        autosave_delay=0.05,
    )
    app = _build_test_app()
    _seed_conversations(app, _two_conversations(), notes=[])
    screen = LibraryScreen(app, file_notes_workspace_factory=lambda: workspace)
    save_started = threading.Event()
    release_save = threading.Event()
    save_calls = 0

    async with LibraryHarness(app, screen=screen).run_test(size=(160, 45)) as pilot:
        await _wait_for_library_shell(screen, pilot)
        await screen._select_library_rail_row(LIBRARY_ROW_BROWSE_NOTES)
        await _wait_until(
            pilot,
            lambda: bool(screen.query("#library-notes-source-files")),
            "Notes source chooser did not mount",
        )
        screen.query_one("#library-notes-source-files", Button).press()
        await _wait_until(
            pilot,
            lambda: workspace.initialized and workspace.is_mounted,
            "Folder Files did not mount",
        )
        assert await workspace.open_path("draft.md")
        service = workspace._service
        assert service is not None
        original_finish = service._finish_published_file

        def delayed_first_finish(*args, **kwargs):
            nonlocal save_calls
            save_calls += 1
            if save_calls == 1:
                save_started.set()
                assert release_save.wait(5)
            return original_finish(*args, **kwargs)

        monkeypatch.setattr(service, "_finish_published_file", delayed_first_finish)
        shell = workspace._reader_shell
        editor = workspace.query_one("#file-notes-editor", TextArea)
        tree = workspace.query_one("#file-notes-tree", Tree)
        search = workspace.query_one("#file-notes-search", Input)
        git_panel = workspace.query_one(
            "#file-notes-git-panel", LibraryFileNotesGitPanel
        )
        retained_ids = tuple(map(id, (editor, editor.history, tree, search, git_panel)))
        search.value = "draft"
        workspace._navigator_mode = "git"
        workspace._maintenance_expanded = True
        workspace._sync_navigator_mode()
        workspace._set_action_status("Retained recovery state")
        _replace_editor_text(editor, "first in-flight draft")
        screen.set_focus(editor)
        workspace._start_autosave()
        await _wait_until(
            pilot,
            lambda: save_started.is_set() and workspace.save_state == "saving",
            "Delayed autosave did not start",
        )

        try:
            host = screen.query_one("#library-shell-grid", Horizontal)
            files_rail = shell.library
            await host.remove_children()
            await _wait_until(
                pilot,
                lambda: not workspace._active and workspace._reader_shell is None,
                "Folder Files did not complete the forced unmount",
            )
            screen.refresh(recompose=True)
            await _wait_until(
                pilot,
                lambda: (
                    workspace.is_mounted
                    and workspace._active
                    and workspace._reader_shell is not shell
                    and workspace._reader_shell.library is not files_rail
                ),
                "Forced screen recompose did not remount Folder Files",
            )
            assert (
                tuple(
                    map(
                        id,
                        (
                            workspace.query_one("#file-notes-editor"),
                            workspace.query_one("#file-notes-editor").history,
                            workspace.query_one("#file-notes-tree"),
                            workspace.query_one("#file-notes-search"),
                            workspace.query_one("#file-notes-git-panel"),
                        ),
                    )
                )
                == retained_ids
            )
            assert workspace._reader_shell.library.id == "library-file-notes-rail"
            assert workspace._navigator_mode == "git"
            assert workspace._maintenance_expanded
            assert workspace._action_detail == "Retained recovery state"
            assert workspace.query_one("#file-notes-search", Input).value == "draft"
            assert workspace._save_task is not None
            assert not workspace._save_task.done()
            assert workspace._save_worker is not None
            assert not workspace._save_worker.is_finished
            assert workspace._autosave_timer is None

            remounted_editor = workspace.query_one("#file-notes-editor", TextArea)
            _replace_editor_text(remounted_editor, "newer remounted draft")
            screen.set_focus(remounted_editor)
            # A newer root/session admission makes the delayed publication
            # observationally stale without allowing it to overwrite state.
            workspace._root_generation += 1
            assert workspace._opened is not None
            workspace._opened = replace(
                workspace._opened,
                body="first in-flight draft",
                content_hash=hashlib.sha256(b"first in-flight draft").hexdigest(),
            )
            await pilot.pause()
        finally:
            release_save.set()

        await _wait_until(
            pilot,
            lambda: (
                workspace.save_state == "saved"
                and source.read_text(encoding="utf-8") == "newer remounted draft"
                and workspace._save_task is None
            ),
            "Interrupted save was not safely retried with the current draft",
        )
        assert save_calls == 2
        assert workspace._save_task is None
        assert workspace._autosave_timer is None
        assert workspace._save_worker is None or workspace._save_worker.is_finished
        assert screen.focused is workspace.query_one("#file-notes-editor", TextArea)

    assert workspace._shutdown
    await workspace.shutdown()


@pytest.mark.asyncio
async def test_notes_authority_round_trip_retains_both_workspaces(
    tmp_path: Path,
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    (root / "folder").mkdir()
    (root / "folder" / "file.md").write_text("folder body", encoding="utf-8")
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica_path=tmp_path / "replica.sqlite",
        poll_interval=10,
        autosave_delay=30,
    )
    app = _build_test_app()
    _seed_conversations(
        app,
        _two_conversations(),
        notes=[
            {
                "id": "db-note",
                "title": "Database note",
                "content": "database body",
                "version": 1,
                "keywords": [],
            }
        ],
    )
    screen = LibraryScreen(app, file_notes_workspace_factory=lambda: workspace)

    async with LibraryHarness(app, screen=screen).run_test(size=(160, 45)) as pilot:
        await _wait_for_library_shell(screen, pilot)
        await screen._select_library_rail_row(LIBRARY_ROW_BROWSE_NOTES)
        database_row = await _wait_for_selector(screen, pilot, ".library-notes-row")
        database_list = screen.query_one("#library-notes-canvas")
        database_list.scroll_to(y=3, animate=False, force=True, immediate=True)
        database_scroll = int(database_list.scroll_y)
        database_row.press()
        await _wait_until(
            pilot,
            lambda: bool(screen.query("#library-note-body")),
            "Database note did not open",
        )
        database_id = screen._notes_state.selected_note_id
        database_editor = screen.query_one("#library-note-body", TextArea)
        _replace_editor_text(
            database_editor,
            "database draft\n" + "database scroll line\n" * 80,
        )
        database_editor.selection = database_editor.selection.__class__(
            (1, 1),
            (2, 8),
        )
        database_editor.scroll_to(y=10, animate=False, force=True, immediate=True)
        screen.set_focus(database_editor)
        await pilot.pause()
        assert screen.focused is database_editor
        database_draft = database_editor.text
        database_receipt = screen._notes_state.browse_return_receipt

        screen.query_one("#library-notes-source-files", Button).press()
        await _wait_until(
            pilot,
            lambda: workspace.initialized and workspace.is_mounted,
            "Folder Files did not mount",
        )
        assert await workspace.open_path("folder/file.md")
        folder_editor = workspace.query_one("#file-notes-editor", TextArea)
        _replace_editor_text(folder_editor, "folder draft")
        await pilot.pause()
        assert await workspace.flush_pending_work()
        folder_editor.selection = folder_editor.selection.__class__((0, 1), (0, 6))
        folder_search = workspace.query_one("#file-notes-search", Input)
        folder_search.value = "folder"
        folder_tree = workspace.query_one("#file-notes-tree", Tree)
        folder_node = next(
            node
            for node in folder_tree.root.children
            if getattr(node.data, "relative_path", None) == "folder"
        )
        folder_node.expand()
        workspace._push_phase = "needs_attention"
        workspace._render_session_git_label(2)
        workspace._set_action_status("Retained recovery state")
        folder_editor.scroll_to(y=1, animate=False, force=True, immediate=True)
        screen.set_focus(folder_editor)
        await pilot.pause()
        assert screen.focused is folder_editor
        database_session_state = (
            screen._notes_state.view,
            screen._notes_state.selected_note_id,
            screen._library_note_detail,
            screen._notes_state.editor_armed,
            screen._notes_state.autosave_state,
            screen._notes_state.autosave_timer,
            screen._library_note_session.snapshot,
            database_editor.text,
            database_editor.cursor_location,
            database_editor.selection,
            int(database_editor.scroll_y),
            database_editor.history,
            tuple(database_editor.history.undo_stack),
            tuple(database_editor.history.redo_stack),
        )
        folder_identities = tuple(
            map(
                id,
                (
                    workspace.query_one("#library-file-notes-reader-shell"),
                    folder_editor,
                    folder_editor.history,
                    folder_search,
                    folder_tree,
                    workspace._git_panel_widget,
                    workspace.query_one("#file-notes-resolution-actions"),
                ),
            )
        )
        folder_state = (
            folder_editor.text,
            folder_editor.cursor_location,
            folder_editor.selection,
            int(folder_editor.scroll_y),
            tuple(folder_editor.history.undo_stack),
            tuple(folder_editor.history.redo_stack),
            folder_search.value,
            workspace._action_detail,
        )

        assert await workspace.flush_pending_work()
        database_source = screen.query_one("#library-notes-source-database", Button)
        assert database_source.display
        await pilot.click(database_source)
        await _wait_until(
            pilot,
            lambda: screen._notes_state.source == "database",
            "Database Notes did not return",
        )
        assert screen._notes_state.view == "editor"
        assert screen.query_one("#library-note-body", TextArea) is database_editor
        await _wait_until(
            pilot,
            lambda: screen.focused is database_editor,
            "Database Notes did not restore its retained editor focus",
        )
        returned_database_session_state = (
            screen._notes_state.view,
            screen._notes_state.selected_note_id,
            screen._library_note_detail,
            screen._notes_state.editor_armed,
            screen._notes_state.autosave_state,
            screen._notes_state.autosave_timer,
            screen._library_note_session.snapshot,
            database_editor.text,
            database_editor.cursor_location,
            database_editor.selection,
            int(database_editor.scroll_y),
            database_editor.history,
            tuple(database_editor.history.undo_stack),
            tuple(database_editor.history.redo_stack),
        )
        for field, actual, expected in zip(
            (
                "view",
                "selected_id",
                "detail",
                "editor_armed",
                "autosave_state",
                "autosave_timer",
                "session_snapshot",
                "text",
                "cursor",
                "selection",
                "scroll",
                "history",
                "undo_stack",
                "redo_stack",
            ),
            returned_database_session_state,
            database_session_state,
        ):
            assert actual == expected, (field, actual, expected)
        assert screen._notes_state.selected_note_id == database_id
        assert database_editor.text == database_draft
        assert screen._notes_state.browse_return_receipt is database_receipt
        assert int(screen.query_one("#library-notes-list").scroll_y) == database_scroll

        screen.query_one("#library-notes-source-files", Button).press()
        await _wait_until(
            pilot,
            lambda: workspace.is_mounted and screen._notes_state.source == "files",
            "Folder Files did not return",
        )
        await _wait_until(
            pilot,
            lambda: bool(workspace.query("#file-notes-editor")),
            "Folder Files roles did not remount",
        )
        await _wait_until(
            pilot,
            lambda: screen.focused is folder_editor,
            "Folder Files did not restore its retained editor focus",
        )
        assert (
            tuple(
                map(
                    id,
                    (
                        workspace.query_one("#library-file-notes-reader-shell"),
                        workspace.query_one("#file-notes-editor"),
                        workspace.query_one("#file-notes-editor").history,
                        workspace.query_one("#file-notes-search"),
                        workspace.query_one("#file-notes-tree"),
                        workspace._git_panel_widget,
                        workspace.query_one("#file-notes-resolution-actions"),
                    ),
                )
            )
            == folder_identities
        )
        returned_editor = workspace.query_one("#file-notes-editor", TextArea)
        assert (
            returned_editor.text,
            returned_editor.cursor_location,
            returned_editor.selection,
            int(returned_editor.scroll_y),
            tuple(returned_editor.history.undo_stack),
            tuple(returned_editor.history.redo_stack),
            workspace.query_one("#file-notes-search", Input).value,
            workspace._action_detail,
        ) == folder_state
        assert folder_node.is_expanded
        assert workspace.save_state == "saved"
        assert workspace._push_phase == "needs_attention"

    await workspace.shutdown()


@pytest.mark.asyncio
async def test_folder_files_routes_rail_descendants_to_visible_authority(
    tmp_path: Path,
) -> None:
    """Files shortcuts and rail actions never resolve hidden Database children."""
    root = tmp_path / "notes"
    root.mkdir()
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica_path=tmp_path / "replica.sqlite",
        poll_interval=10,
    )
    app = _build_test_app()
    _seed_conversations(app, _two_conversations(), notes=[])
    screen = LibraryScreen(app, file_notes_workspace_factory=lambda: workspace)

    async with LibraryHarness(app, screen=screen).run_test(size=(160, 45)) as pilot:
        await _wait_for_library_shell(screen, pilot)
        await screen._select_library_rail_row(LIBRARY_ROW_BROWSE_NOTES)
        await _wait_until(
            pilot,
            lambda: bool(screen.query("#library-notes-source-files")),
            "Notes source chooser did not mount",
        )
        database_rail = screen.query_one("#library-rail")
        screen.query_one("#library-notes-source-files", Button).press()
        await _wait_until(
            pilot,
            lambda: workspace.initialized and workspace.is_mounted,
            "Folder Files did not mount",
        )

        files_rail = workspace._reader_shell.library
        database_search = database_rail.query_one("#library-search-input", Input)
        files_search = files_rail.query_one("#library-search-input", Input)
        tree = workspace.query_one("#file-notes-tree", Tree)
        screen.set_focus(tree)
        await pilot.press("/")
        await pilot.pause()
        assert screen.focused is files_search
        assert screen.focused is not database_search

        database_details = database_rail.query_one("#library-rail-section-body-details")
        files_details = files_rail.query_one("#library-rail-section-body-details")
        database_details_open = database_details.display
        files_details_open = files_details.display
        files_details_toggle = files_rail.query_one(
            "#console-rail-section-toggle-library-details", Button
        )
        files_details_toggle.press()
        await pilot.pause()
        assert files_details.display is not files_details_open
        assert database_details.display is database_details_open

        screen._focus_library_rail_action(
            "#console-rail-section-toggle-library-details"
        )
        assert screen.focused is files_details_toggle

        screen._focus_library_rail_action("#library-ingest-top-button")
        assert screen.focused is files_rail.query_one(
            "#library-ingest-top-button", Button
        )

        screen._focus_library_rail_action("#library-rail-explore-all")
        assert screen.focused is not None
        assert files_rail in screen.focused.ancestors_with_self
        assert database_rail not in screen.focused.ancestors_with_self

    await workspace.shutdown()


@pytest.mark.asyncio
async def test_folder_files_explore_all_settles_focus_on_visible_rail_search(
    tmp_path: Path,
) -> None:
    """Explore wins Files authority restoration after its real recompose."""
    root = tmp_path / "notes"
    root.mkdir()
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica_path=tmp_path / "replica.sqlite",
        poll_interval=10,
    )
    app = _build_test_app()
    app.app_config.setdefault("library", {}).setdefault("rail_state", {})[
        "lifecycle"
    ] = "starter"
    _seed_conversations(app, _two_conversations(), notes=[])
    screen = LibraryScreen(app, file_notes_workspace_factory=lambda: workspace)

    async with LibraryHarness(app, screen=screen).run_test(size=(160, 45)) as pilot:
        await _wait_for_library_shell(screen, pilot)
        await screen._select_library_rail_row(LIBRARY_ROW_BROWSE_NOTES)
        await _wait_until(
            pilot,
            lambda: bool(screen.query("#library-notes-source-files")),
            "Notes source chooser did not mount",
        )
        screen.query_one("#library-notes-source-files", Button).press()
        await _wait_until(
            pilot,
            lambda: workspace.initialized and workspace.is_mounted,
            "Folder Files did not mount",
        )

        files_rail = workspace._reader_shell.library
        explore = files_rail.query_one("#library-rail-explore-all", Button)
        folder_search = workspace.query_one("#file-notes-search", Input)
        assert screen._library_lifecycle is LibraryLifecycle.STARTER
        assert explore.visible and explore in screen.focus_chain

        screen.set_focus(folder_search)
        assert await pilot.click(explore)
        await _wait_until(
            pilot,
            lambda: (
                screen._library_lifecycle is LibraryLifecycle.EXPANDED
                and workspace._active
                and workspace.is_mounted
                and screen._active_library_rail() is workspace._reader_shell.library
                and workspace._reader_shell.library.lifecycle
                is LibraryLifecycle.EXPANDED
            ),
            "Explore did not settle the expanded Files workspace",
        )
        await pilot.pause()
        await pilot.pause()

        visible_rail = workspace._reader_shell.library
        visible_search = visible_rail.query_one("#library-search-input", Input)
        assert screen.focused is visible_search
        assert screen.focused is not folder_search
        assert visible_rail in screen.focused.ancestors_with_self

    await workspace.shutdown()


@pytest.mark.asyncio
async def test_folder_files_low_height_rail_scrolls_to_last_action(
    tmp_path: Path,
) -> None:
    """The retained Files rail exposes its lower actions in a short viewport."""
    root = tmp_path / "notes"
    root.mkdir()
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica_path=tmp_path / "replica.sqlite",
        poll_interval=10,
    )
    app = _build_test_app()
    app.app_config.setdefault("library", {}).setdefault("rail_state", {})[
        "sections"
    ] = {"details_open": True}
    _seed_conversations(app, _two_conversations(), notes=[])
    screen = LibraryScreen(app, file_notes_workspace_factory=lambda: workspace)

    async with LibraryHarness(app, screen=screen).run_test(size=(160, 18)) as pilot:
        await _wait_for_library_shell(screen, pilot)
        await screen._select_library_rail_row(LIBRARY_ROW_BROWSE_NOTES)
        await _wait_until(
            pilot,
            lambda: bool(screen.query("#library-notes-source-files")),
            "Notes source chooser did not mount",
        )
        screen.query_one("#library-notes-source-files", Button).press()
        await _wait_until(
            pilot,
            lambda: workspace.initialized and workspace.is_mounted,
            "Folder Files did not mount",
        )

        files_rail = workspace._reader_shell.library
        last_action = files_rail.query_one("#library-use-in-console", Button)
        assert files_rail.query_one("#library-rail-section-body-details").display
        assert files_rail.max_scroll_y > 0
        assert files_rail.show_vertical_scrollbar is True

        files_rail.scroll_end(animate=False)
        await pilot.pause()
        await pilot.pause()
        rail_bottom = files_rail.region.y + files_rail.region.height
        assert files_rail.region.y <= last_action.region.y
        assert last_action.region.y + last_action.region.height <= rail_bottom
        screen.set_focus(last_action)
        assert screen.focused is last_action

    await workspace.shutdown()


@pytest.mark.parametrize(
    ("return_path", "size"),
    (
        ("source-button", (160, 45)),
        ("source-button", (100, 35)),
        ("escape", (160, 45)),
    ),
)
@pytest.mark.asyncio
async def test_notes_authority_switch_restores_visible_focus_and_typing_owner(
    tmp_path: Path,
    return_path: str,
    size: tuple[int, int],
) -> None:
    """Files exits restore the visible focus owner and the retained editors."""
    root = tmp_path / "notes"
    root.mkdir()
    (root / "file.md").write_text("folder body", encoding="utf-8")
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica_path=tmp_path / "replica.sqlite",
        poll_interval=10,
        autosave_delay=30,
    )
    app = _build_test_app()
    _seed_conversations(
        app,
        _two_conversations(),
        notes=[
            {
                "id": "db-note",
                "title": "Database note",
                "content": "database body",
                "version": 1,
                "keywords": [],
            }
        ],
    )
    screen = LibraryScreen(app, file_notes_workspace_factory=lambda: workspace)

    async with LibraryHarness(app, screen=screen).run_test(size=size) as pilot:
        await _wait_for_library_shell(screen, pilot)
        await screen._select_library_rail_row(LIBRARY_ROW_BROWSE_NOTES)
        database_row = await _wait_for_selector(screen, pilot, ".library-notes-row")
        database_row.press()
        await _wait_until(
            pilot,
            lambda: bool(screen.query("#library-note-body")),
            "Database editor did not mount",
        )
        await _wait_for_condition(
            pilot,
            lambda: screen._notes_state.editor_armed,
            message="Database editor did not settle before retained editing",
        )
        if size[0] >= 120:
            await _wait_for_condition(
                pilot,
                lambda: (
                    screen._notes_state.work_session_phase
                    is NotesWorkSessionPhase.ACTIVE
                ),
                message="Database work-first did not settle before retained editing",
            )
        database_editor = screen.query_one("#library-note-body", TextArea)
        _replace_editor_text(database_editor, "database retained")
        database_editor.selection = database_editor.selection.__class__(
            (0, len("database retained")),
            (0, len("database retained")),
        )
        screen.set_focus(database_editor)
        await pilot.pause()

        await pilot.click("#library-notes-source-files")
        await _wait_until(
            pilot,
            lambda: workspace.initialized and workspace.is_mounted,
            "Folder Files did not mount",
        )
        assert await workspace.open_path("file.md")
        folder_editor = workspace.query_one("#file-notes-editor", TextArea)
        _replace_editor_text(folder_editor, "folder retained")
        folder_editor.selection = folder_editor.selection.__class__(
            (0, len("folder retained")),
            (0, len("folder retained")),
        )
        assert await workspace.flush_pending_work()
        screen.set_focus(folder_editor)
        await pilot.pause()

        folder_return_focus = folder_editor
        if return_path == "source-button":
            database_source = screen.query_one("#library-notes-source-database", Button)
            assert database_source.display
            await pilot.click(database_source)
        else:
            await pilot.press("escape")
            await pilot.pause()
            folder_return_focus = workspace.query_one("#file-notes-tree", Tree)
            assert screen._notes_state.source == "files"
            assert screen.focused is folder_return_focus
            await pilot.press("escape")
        await _wait_until(
            pilot,
            lambda: screen._notes_state.source == "database",
            f"{return_path} did not return to Database Notes",
        )
        assert screen.query_one("#library-note-body", TextArea) is database_editor
        await _wait_until(
            pilot,
            lambda: screen.focused is database_editor,
            f"{return_path} did not restore the Database editor focus",
        )
        assert screen.focused is database_editor
        assert screen.focused.visible
        assert not workspace.display
        assert screen.query_one(".library-notes-route").display
        folder_before_database_type = folder_editor.text
        await pilot.press("x")
        assert database_editor.text == "database retainedx"
        assert folder_editor.text == folder_before_database_type

        screen.query_one("#library-notes-source-files", Button).press()
        await _wait_until(
            pilot,
            lambda: screen._notes_state.source == "files",
            "Folder Files did not reopen",
        )
        await _wait_until(
            pilot,
            lambda: screen.focused is folder_return_focus,
            "Folder Files did not restore its retained focus",
        )
        assert screen.focused is folder_return_focus
        assert screen.focused.visible
        assert workspace.display
        assert not screen.query_one(".library-notes-route").display
        assert workspace.query_one("#file-notes-editor", TextArea) is folder_editor
        if return_path == "escape":
            folder_editor.focus()
            await pilot.pause()
        database_before_folder_type = database_editor.text
        await pilot.press("y")
        assert folder_editor.text == f"{folder_before_database_type}y"
        assert database_editor.text == database_before_folder_type

    await workspace.shutdown()


@pytest.mark.asyncio
async def test_file_notes_field_labels_persist_across_path_context(
    tmp_path: Path,
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    (root / "open.md").write_text("body", encoding="utf-8")
    workspace = LibraryFileNotesWorkspace(root=root, replica=None, poll_interval=10)

    async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
        await _wait_until(
            pilot,
            lambda: workspace.initialized,
            "File Notes did not finish its initial scan",
        )
        search_label = workspace.query_one("#file-notes-search-label", Static)
        path_label = workspace.query_one("#file-notes-path-label", Static)
        search = workspace.query_one("#file-notes-search", Input)
        path = workspace.query_one("#file-notes-path", Input)

        assert str(search_label.renderable) == "Search"
        expected_label = "Target path · New / Move / Save copy"
        assert str(path_label.renderable) == expected_label
        workspace.query_one("#file-notes-manage", Button).press()
        await pilot.pause()
        assert workspace.query_one("#file-notes-search-row").display
        search.value = "body"
        workspace.query_one("#file-notes-new", Button).press()
        await _wait_until(
            pilot,
            lambda: workspace.path_task == "new",
            "new path task did not open",
        )
        assert str(path_label.renderable) == "New file path"
        path.value = "created.md"
        await pilot.pause()
        assert str(search_label.renderable) == "Search"
        workspace.query_one("#file-notes-path-cancel", Button).press()
        await _wait_until(
            pilot,
            lambda: (
                workspace.path_task == "none"
                and str(path_label.renderable) == expected_label
            ),
            "Cancel of the new path task did not restore the field label",
        )

        assert await workspace.open_path("open.md")
        assert str(path_label.renderable) == expected_label
        workspace.query_one("#file-notes-move", Button).press()
        await _wait_until(
            pilot,
            lambda: workspace.path_task == "move",
            "move path task did not open",
        )
        assert str(path_label.renderable) == "Move file to"
        path.value = "moved.md"
        await pilot.pause()
        workspace.query_one("#file-notes-path-cancel", Button).press()
        await _wait_until(
            pilot,
            lambda: (
                workspace.path_task == "none"
                and str(path_label.renderable) == expected_label
            ),
            "Cancel of the move path task did not restore the field label",
        )

        for save_state in ("dirty", "conflict", "error"):
            workspace._set_save_state(save_state)
            assert str(path_label.renderable) == expected_label

        workspace._opened = replace(workspace._opened, protected=True)
        workspace._update_controls()
        assert str(path_label.renderable) == expected_label

        workspace._opened = replace(
            workspace._opened,
            protected=False,
            editable=False,
            is_excerpt=True,
            read_only_reason="large_file",
        )
        workspace._update_controls()
        assert str(path_label.renderable) == expected_label

        workspace._deleted_paths = ("deleted.md",)
        assert workspace.select_deleted("deleted.md")
        assert str(path_label.renderable) == expected_label
        assert path.value == "deleted.md"

    await workspace.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("size", ((120, 40), (40, 20)))
async def test_file_notes_field_labels_preserve_input_geometry_and_tab_access(
    tmp_path: Path,
    size: tuple[int, int],
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    (root / "open.md").write_text("body", encoding="utf-8")
    workspace = LibraryFileNotesWorkspace(root=root, replica=None, poll_interval=10)

    async with _WorkspaceHarness(workspace).run_test(size=size) as pilot:
        await _wait_until(
            pilot,
            lambda: workspace.initialized,
            "File Notes did not finish its initial scan",
        )
        search_label = workspace.query_one("#file-notes-search-label", Static)
        search = workspace.query_one("#file-notes-search", Input)
        for _ in range(80):
            if search.has_focus:
                break
            await pilot.press("tab")
        assert search.has_focus
        assert search_label.region.width > 0
        assert search.region.width >= 10
        assert search_label.region.right <= search.region.x
        assert search.region.right <= workspace.region.right

        assert await workspace.open_path("open.md")
        await pilot.pause()
        workspace.query_one("#file-notes-new", Button).press()
        await _wait_until(
            pilot,
            lambda: workspace.path_task == "new",
            "New path task did not open",
        )
        path_label = workspace.query_one("#file-notes-path-label", Static)
        path = workspace.query_one("#file-notes-path", Input)
        for _ in range(80):
            if path.has_focus:
                break
            await pilot.press("tab")
        assert path.has_focus
        assert path_label.region.width > 0
        assert path.region.width >= 10
        painted_label = path_label.render_line(0).text.strip()
        assert painted_label == "New file path"
        assert path_label.region.bottom <= path.region.y
        assert path.region.right <= workspace.region.right

    await workspace.shutdown()


def _replace_editor_text(editor: TextArea, text: str) -> None:
    editor.select_all()
    editor.replace(text, editor.selection.start, editor.selection.end)


@pytest.mark.asyncio
async def test_folder_files_capability_inventory_and_modes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Folder Files exposes Edit/Manage without inventing Preview or Save."""
    root = tmp_path / "notes"
    root.mkdir()
    (root / "working.md").write_text("body", encoding="utf-8")
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(root=root, replica=replica, poll_interval=10)

    async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        assert await workspace.open_path("working.md")
        assert tuple(
            str(button.label)
            for button in workspace.query_one("#file-notes-mode-controls").query(Button)
        ) == ("Edit", "Manage")
        assert not workspace.query("#file-notes-preview")
        assert not workspace.query("#file-notes-save")
        assert workspace.query_one("#file-notes-new", Button).parent is (
            workspace.query_one("#file-notes-tree-header")
        )
        for selector in (
            "#file-notes-choose-root",
            "#file-notes-root-details",
            "#file-notes-search",
            "#file-notes-tree",
            "#file-notes-new",
            "#file-notes-move",
            "#file-notes-save-copy",
            "#file-notes-restore",
            "#file-notes-compare",
            "#file-notes-resolve-conflict",
            "#file-notes-recovery-reload",
            "#file-notes-reload",
            "#file-notes-protect",
            "#file-notes-refresh",
            "#file-notes-maintenance-toggle",
            "#file-notes-delete",
            "#file-notes-session-changes",
        ):
            assert workspace.query_one(selector)
        workspace.query_one("#file-notes-new", Button).press()
        await _wait_until(
            pilot, lambda: workspace.path_task == "new", "New did not open"
        )
        workspace.query_one("#file-notes-path-cancel", Button).press()
        await _wait_until(
            pilot, lambda: workspace.path_task == "none", "New did not cancel"
        )
        workspace.query_one("#file-notes-manage", Button).press()
        await pilot.pause()
        manage = workspace.query_one("#file-notes-manage-region")
        assert manage.display
        assert tuple(
            str(section.renderable) for section in manage.query(".destination-section")
        ) == (
            "File details & path",
            "File actions",
            "Session Git",
            "Danger",
        )
        save_copy = workspace.query_one("#file-notes-save-copy", Button)
        assert save_copy.disabled
        assert str(save_copy.label).startswith(LIBRARY_DISABLED_ACTION_MARKER)
        assert save_copy.tooltip

        workspace.query_one("#file-notes-move", Button).press()
        await _wait_until(
            pilot, lambda: workspace.path_task == "move", "Move did not open"
        )
        workspace.query_one("#file-notes-path-cancel", Button).press()
        await _wait_until(
            pilot, lambda: workspace.path_task == "none", "Move did not cancel"
        )

        maintenance = workspace.query_one("#file-notes-maintenance-actions")
        workspace.query_one("#file-notes-maintenance-toggle", Button).press()
        await _wait_until(
            pilot, lambda: maintenance.display, "maintenance did not open"
        )
        protect = workspace.query_one("#file-notes-protect", Button)
        protect.press()
        await _wait_until(
            pilot,
            lambda: bool(
                workspace.current_document and workspace.current_document.protected
            ),
            "Protect did not reach the file service",
        )
        protect.press()
        await _wait_until(
            pilot,
            lambda: bool(
                workspace.current_document and not workspace.current_document.protected
            ),
            "Unprotect did not reach the file service",
        )
        service = workspace._service
        assert service is not None
        open_calls: list[str] = []
        reconcile_calls: list[bool] = []
        original_open = service.open_file
        original_reconcile = service.reconcile

        def tracked_open(relative_path: str):
            opened = original_open(relative_path)
            open_calls.append(relative_path)
            return opened

        def tracked_reconcile():
            reconcile_calls.append(True)
            return original_reconcile()

        monkeypatch.setattr(service, "open_file", tracked_open)
        monkeypatch.setattr(service, "reconcile", tracked_reconcile)
        workspace.query_one("#file-notes-reload", Button).press()
        await _wait_until(
            pilot,
            lambda: open_calls == ["working.md"] and not workspace._path_transitioning,
            "Reload did not call the file service for the selected path",
        )
        refresh = workspace.query_one("#file-notes-refresh", Button)
        await _wait_until(
            pilot,
            lambda: not refresh.disabled,
            "Refresh did not become available after Reload",
        )
        refresh.press()
        await _wait_until(
            pilot,
            lambda: reconcile_calls == [True],
            "Refresh did not call the file-service reconciliation seam",
        )

        delete = workspace.query_one("#file-notes-delete", Button)
        delete.press()
        await _wait_until(
            pilot,
            lambda: workspace._delete_confirmation_path == "working.md",
            "Delete confirmation did not open",
        )
        delete.press()
        await _wait_until(
            pilot,
            lambda: workspace._selected_deleted_path == "working.md",
            "Delete did not reach the file service",
        )
        restore = workspace.query_one("#file-notes-restore", Button)
        # TASK-38646: Delete sets the deleted path before it rescans, inside
        # its path transition, and Restore stays disabled until that ends.
        # press() on a hidden or disabled Button is a silent no-op.
        await _wait_until(
            pilot,
            lambda: restore.display and not restore.disabled,
            "Restore was not offered after Delete",
        )
        restore.press()
        await _wait_until(
            pilot,
            lambda: (
                workspace.current_path == "working.md"
                and (root / "working.md").exists()
            ),
            "Restore did not reopen the service result",
        )

    await workspace.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_folder_files_primary_safe_recovery_actions_bypass_manage(
    tmp_path: Path,
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    (root / "conflict.md").write_text("disk", encoding="utf-8")
    workspace = LibraryFileNotesWorkspace(root=root, replica=None, poll_interval=10)

    async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        assert await workspace.open_path("conflict.md")
        workspace._set_save_state("conflict", "file changed on disk")
        await pilot.pause()
        assert workspace.work_mode == "edit"
        assert workspace.query_one("#file-notes-edit", Button).has_class("is-active")
        assert not workspace.query_one("#file-notes-manage-region").display
        for selector in (
            "#file-notes-compare",
            "#file-notes-resolve-conflict",
            "#file-notes-recovery-reload",
            "#file-notes-recovery-save-copy",
        ):
            action = workspace.query_one(selector, Button)
            assert action.display and not action.disabled
        workspace.query_one("#file-notes-recovery-save-copy", Button).press()
        await _wait_until(
            pilot,
            lambda: workspace.path_task == "save_copy",
            "recovery Save Copy did not open its named task",
        )
        assert workspace.query_one("#file-notes-path-task").display

    await workspace.shutdown()


@pytest.mark.asyncio
async def test_folder_files_edit_manage_retains_editor_git_and_recovery(
    tmp_path: Path,
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    (root / "retained.md").write_text("base", encoding="utf-8")
    workspace = LibraryFileNotesWorkspace(root=root, replica=None, poll_interval=10)

    async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        assert await workspace.open_path("retained.md")
        editor = workspace.query_one("#file-notes-editor", TextArea)
        git_panel = workspace.query_one("#file-notes-git-panel")
        recovery = workspace.query_one("#file-notes-resolution-actions")
        _replace_editor_text(editor, "retained draft")
        workspace._set_save_state("conflict")
        workspace._set_conflict_resolution(True)
        await pilot.pause()

        workspace.query_one("#file-notes-manage", Button).press()
        await pilot.pause()
        assert workspace.work_mode == "manage"
        assert workspace.query_one("#file-notes-manage", Button).has_class("is-active")
        assert not workspace.query_one("#file-notes-edit-region").display
        workspace.query_one("#file-notes-edit", Button).press()
        await pilot.pause()
        assert workspace.work_mode == "edit"
        assert workspace.query_one("#file-notes-editor", TextArea) is editor
        assert workspace.query_one("#file-notes-git-panel") is git_panel
        assert workspace.query_one("#file-notes-resolution-actions") is recovery
        assert editor.text == "retained draft"
        assert workspace.conflict_resolution_active

    await workspace.shutdown()


@pytest.mark.asyncio
async def test_folder_files_path_tasks_are_exclusive_execute_and_restore_focus(
    tmp_path: Path,
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    (root / "source.md").write_text("source", encoding="utf-8")
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica=None,
        autosave_delay=10,
        poll_interval=10,
    )

    async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        assert await workspace.open_path("source.md")
        path_task = workspace.query_one("#file-notes-path-task")
        target = workspace.query_one("#file-notes-path", Input)
        assert workspace.path_task == "none"
        assert not path_task.display

        new = workspace.query_one("#file-notes-new", Button)
        new.press()
        await _wait_until(pilot, lambda: workspace.path_task == "new", "New task")
        assert path_task.display
        target.value = "created.md"
        workspace.query_one("#file-notes-path-submit", Button).press()
        await _wait_until(
            pilot,
            lambda: workspace.current_path == "created.md",
            "New task did not execute",
        )
        assert workspace.path_task == "none"
        assert (root / "created.md").exists()
        await _wait_until(pilot, lambda: new.has_focus, "New focus was not restored")

        workspace.query_one("#file-notes-manage", Button).press()
        await pilot.pause()
        move = workspace.query_one("#file-notes-move", Button)
        move.press()
        await _wait_until(pilot, lambda: workspace.path_task == "move", "Move task")
        target.value = "moved.md"
        workspace.query_one("#file-notes-path-cancel", Button).press()
        await _wait_until(pilot, lambda: workspace.path_task == "none", "Cancel task")
        await _wait_until(pilot, lambda: move.has_focus, "Move focus was not restored")

        move.press()
        await _wait_until(pilot, lambda: workspace.path_task == "move", "Move task")
        target.value = "moved.md"
        workspace.query_one("#file-notes-path-submit", Button).press()
        await _wait_until(
            pilot,
            lambda: workspace.current_path == "moved.md",
            "Move task did not execute",
        )
        assert not (root / "created.md").exists()
        await _wait_until(
            pilot, lambda: move.has_focus, "Move success focus was not restored"
        )

        editor = workspace.query_one("#file-notes-editor", TextArea)
        _replace_editor_text(editor, "copy draft")
        workspace._set_save_state("conflict")
        workspace.query_one("#file-notes-edit", Button).press()
        await pilot.pause()
        recovery_copy = workspace.query_one("#file-notes-recovery-save-copy", Button)
        assert recovery_copy.display and not recovery_copy.disabled
        recovery_copy.press()
        await _wait_until(
            pilot,
            lambda: workspace.path_task == "save_copy",
            "Save Copy task",
        )
        workspace.query_one("#file-notes-manage", Button).press()
        await pilot.pause()
        workspace.query_one("#file-notes-path-cancel", Button).press()
        await _wait_until(pilot, lambda: workspace.path_task == "none", "Cancel task")
        manage_copy = workspace.query_one("#file-notes-save-copy", Button)
        await _wait_until(
            pilot,
            lambda: manage_copy.has_focus,
            "Save Copy focus did not move to the visible Manage equivalent",
        )
        workspace.query_one("#file-notes-edit", Button).press()
        await pilot.pause()
        recovery_copy.press()
        await _wait_until(
            pilot,
            lambda: workspace.path_task == "save_copy",
            "Save Copy task did not reopen",
        )
        target.value = "copy.md"
        workspace.query_one("#file-notes-path-submit", Button).press()
        await _wait_until(
            pilot,
            lambda: workspace.current_path == "copy.md",
            "Save Copy task did not execute",
        )
        assert (root / "copy.md").read_text(encoding="utf-8") == "copy draft"
        await _wait_until(
            pilot,
            lambda: workspace.query_one("#file-notes-editor", TextArea).has_focus,
            "Save Copy success did not restore a visible Edit focus target",
        )

    await workspace.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("task", ("new", "move"))
async def test_folder_files_new_and_move_lock_editor_through_path_task(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    task: str,
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    (root / "source.md").write_text("source", encoding="utf-8")
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica=None,
        autosave_delay=10,
        poll_interval=10,
    )
    flush_started = asyncio.Event()
    release_flush = asyncio.Event()

    async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        assert await workspace.open_path("source.md")
        editor = workspace.query_one("#file-notes-editor", TextArea)
        assert not editor.read_only

        async def controlled_flush() -> bool:
            flush_started.set()
            await release_flush.wait()
            return True

        monkeypatch.setattr(workspace, "flush_pending_work", controlled_flush)
        opening = asyncio.create_task(
            workspace._open_path_task(task, opener_id=f"file-notes-{task}")
        )
        await asyncio.wait_for(flush_started.wait(), 2)
        assert editor.read_only

        release_flush.set()
        assert await opening
        assert workspace.path_task == task
        assert editor.read_only

        binding = workspace._session_binding
        assert binding is not None
        other_lease = workspace._acquire_editor_read_only(binding)
        assert other_lease is not None

        workspace._close_path_task()
        await pilot.pause()
        assert editor.read_only

        other_lease.release()
        await pilot.pause()
        assert not editor.read_only

    await workspace.shutdown()


@pytest.mark.asyncio
async def test_folder_files_save_copy_keeps_editor_editable(
    tmp_path: Path,
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    (root / "source.md").write_text("source", encoding="utf-8")
    workspace = LibraryFileNotesWorkspace(root=root, replica=None, poll_interval=10)

    async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        assert await workspace.open_path("source.md")
        editor = workspace.query_one("#file-notes-editor", TextArea)
        assert not editor.read_only

        assert await workspace._open_path_task(
            "save_copy", opener_id="file-notes-save-copy"
        )
        assert not editor.read_only
        workspace._close_path_task()
        await pilot.pause()
        assert not editor.read_only

    await workspace.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("task", ("new", "move"))
@pytest.mark.parametrize("exit_kind", ("authority", "root"))
async def test_folder_files_path_task_admission_expires_while_flushing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    task: str,
    exit_kind: str,
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    (root / "source.md").write_text("source", encoding="utf-8")
    next_root = tmp_path / "next-notes"
    next_root.mkdir()
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica=None,
        autosave_delay=10,
        poll_interval=10,
    )
    flush_started = asyncio.Event()
    release_flush = asyncio.Event()
    flush_calls = 0

    async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        assert await workspace.open_path("source.md")

        async def controlled_flush() -> bool:
            nonlocal flush_calls
            flush_calls += 1
            if flush_calls == 1:
                flush_started.set()
                await release_flush.wait()
            return True

        monkeypatch.setattr(workspace, "flush_pending_work", controlled_flush)
        opening = asyncio.create_task(
            workspace._open_path_task(
                task,
                opener_id=f"file-notes-{task}",
            )
        )
        await asyncio.wait_for(flush_started.wait(), 2)

        root_changed = True
        if exit_kind == "authority":
            workspace.display = False
        else:
            root_changed = await workspace.set_root(next_root, persist=False)
        release_flush.set()
        admitted = await opening
        await pilot.pause()

        assert root_changed
        assert admitted is False
        assert workspace.path_task == "none"
        assert workspace._path_task_editor_lease is None
        assert not workspace._editor_read_only_leases
        assert not workspace.query_one("#file-notes-path-task").display
        assert not workspace.query_one("#file-notes-path", Input).has_focus

        if exit_kind == "authority":
            workspace.display = True

    await workspace.shutdown()


@pytest.mark.asyncio
async def test_folder_files_emits_only_admitted_work_session_events(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    (root / "first.md").write_text("first", encoding="utf-8")
    (root / "second.md").write_text("second", encoding="utf-8")
    next_root = tmp_path / "next-notes"
    next_root.mkdir()
    (next_root / "next.md").write_text("next", encoding="utf-8")
    stale_root = tmp_path / "stale-notes"
    stale_root.mkdir()
    (stale_root / "stale.md").write_text("stale", encoding="utf-8")
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica_path=tmp_path / "replica.sqlite",
        poll_interval=10,
        autosave_delay=30,
    )
    captured: list[object] = []

    async with _WorkspaceHarness(workspace).run_test(size=(120, 30)) as pilot:
        await _wait_until(
            pilot,
            lambda: workspace.initialized,
            "Folder Files did not initialize",
        )
        message_types = (
            workspace_module.FileNotesEditableOpened,
            workspace_module.FileNotesIdentityCleared,
            workspace_module.FileNotesRootChanged,
        )
        post_message = workspace.post_message

        def capture(message):
            if isinstance(message, message_types):
                captured.append(message)
            return post_message(message)

        monkeypatch.setattr(workspace, "post_message", capture)

        assert await workspace.open_path("missing.md") is False
        assert captured == []

        service = workspace._service
        assert service is not None
        original_open = service.open_file
        stale_started = threading.Event()
        release_stale = threading.Event()

        def delayed_open(relative_path: str):
            stale_started.set()
            assert release_stale.wait(5)
            return original_open(relative_path)

        monkeypatch.setattr(service, "open_file", delayed_open)
        stale_open = asyncio.create_task(workspace.open_path("first.md"))
        assert await asyncio.to_thread(stale_started.wait, 5)
        workspace._root_generation += 1
        release_stale.set()
        assert await stale_open is False
        assert captured == []
        monkeypatch.setattr(service, "open_file", original_open)

        cancelled_started = threading.Event()
        release_cancelled = threading.Event()

        def cancelled_open(relative_path: str):
            cancelled_started.set()
            assert release_cancelled.wait(5)
            return original_open(relative_path)

        monkeypatch.setattr(service, "open_file", cancelled_open)
        cancelled_task = asyncio.create_task(workspace.open_path("first.md"))
        assert await asyncio.to_thread(cancelled_started.wait, 5)
        cancelled_task.cancel()
        release_cancelled.set()
        with pytest.raises(asyncio.CancelledError):
            await cancelled_task
        assert captured == []
        monkeypatch.setattr(service, "open_file", original_open)

        assert await workspace.open_path("first.md") is True
        await pilot.pause()
        assert len(captured) == 1
        assert isinstance(captured[0], workspace_module.FileNotesEditableOpened)
        assert captured[0].identity == "first.md"

        await pilot.resize_terminal(79, 30)
        await _wait_until(
            pilot,
            lambda: workspace.narrow,
            "Folder Files did not enter narrow navigation",
        )
        workspace.query_one("#file-notes-back", Button).press()
        await pilot.pause()
        assert workspace.current_path == "first.md"
        assert len(captured) == 1

        assert await workspace.set_root(root, persist=False) is True
        await pilot.pause()
        assert workspace.current_path == ""
        assert [type(message) for message in captured] == [
            workspace_module.FileNotesEditableOpened,
            workspace_module.FileNotesIdentityCleared,
        ]
        assert await workspace.open_path("first.md") is True
        await pilot.pause()
        assert len(captured) == 3

        rejected_root = tmp_path / "rejected-notes"
        rejected_root.mkdir()
        original_commit = workspace._commit_root_candidate

        async def reject_root(*args, **kwargs) -> bool:
            return False

        monkeypatch.setattr(workspace, "_commit_root_candidate", reject_root)
        assert await workspace.set_root(rejected_root, persist=False) is False
        assert len(captured) == 3
        monkeypatch.setattr(workspace, "_commit_root_candidate", original_commit)

        original_scan = workspace_module.FileNotesService.scan
        stale_started = threading.Event()
        release_stale_root = threading.Event()

        def delayed_root_scan(candidate: FileNotesService, **kwargs):
            if candidate.root_key == str(stale_root.resolve()):
                stale_started.set()
                assert release_stale_root.wait(5)
            return original_scan(candidate, **kwargs)

        monkeypatch.setattr(
            workspace_module.FileNotesService,
            "scan",
            delayed_root_scan,
        )
        stale_root_task = asyncio.create_task(
            workspace.set_root(stale_root, persist=False)
        )
        assert await asyncio.to_thread(stale_started.wait, 5)
        workspace._active = False
        release_stale_root.set()
        assert await stale_root_task is False
        assert len(captured) == 3
        workspace._active = True
        monkeypatch.setattr(
            workspace_module.FileNotesService,
            "scan",
            original_scan,
        )

        assert await workspace.set_root(next_root, persist=False) is True
        await pilot.pause()
        assert len(captured) == 4
        assert isinstance(captured[3], workspace_module.FileNotesRootChanged)
        assert captured[3].root == next_root.resolve()

        assert await workspace.open_path("next.md") is True
        workspace._clear_open_document()
        await pilot.pause()
        assert [type(message) for message in captured] == [
            workspace_module.FileNotesEditableOpened,
            workspace_module.FileNotesIdentityCleared,
            workspace_module.FileNotesEditableOpened,
            workspace_module.FileNotesRootChanged,
            workspace_module.FileNotesEditableOpened,
            workspace_module.FileNotesIdentityCleared,
        ]

    await workspace.shutdown()


@pytest.mark.asyncio
async def test_folder_notes_work_session_activates_once_and_resets_exactly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    (root / "first.md").write_text("first", encoding="utf-8")
    (root / "second.md").write_text("second", encoding="utf-8")
    next_root = tmp_path / "next-notes"
    next_root.mkdir()
    (next_root / "next.md").write_text("next", encoding="utf-8")
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica_path=tmp_path / "replica.sqlite",
        poll_interval=10,
        autosave_delay=30,
    )
    app = _build_test_app()
    app.app_config.setdefault("library", {}).setdefault("reader", {})[
        "library_open"
    ] = True
    _seed_conversations(app, _two_conversations(), notes=[])
    writes: list[tuple[str, str, bool]] = []
    monkeypatch.setattr(
        library_screen_module,
        "save_setting_to_cli_config",
        lambda section, key, value: (writes.append((section, key, value)), True)[1],
    )
    screen = LibraryScreen(app, file_notes_workspace_factory=lambda: workspace)

    async with LibraryHarness(app, screen=screen).run_test(size=(160, 45)) as pilot:
        await _wait_for_library_shell(screen, pilot)
        await screen._select_library_rail_row(LIBRARY_ROW_BROWSE_NOTES)
        await _wait_for_selector(screen, pilot, "#library-notes-source-files")
        screen.query_one("#library-notes-source-files", Button).press()
        await _wait_until(
            pilot,
            lambda: workspace.initialized and workspace.is_mounted,
            "Folder Files did not mount",
        )
        shell = workspace.query_one(
            "#library-file-notes-reader-shell", LibraryAdaptiveReaderShell
        )

        assert screen._notes_state.work_session_phase is NotesWorkSessionPhase.INACTIVE
        assert shell.effective_layout.library_open is True
        assert writes == []

        assert await workspace.open_path("first.md")
        await _wait_for_condition(
            pilot,
            lambda: (
                screen._notes_state.work_session_phase is NotesWorkSessionPhase.ACTIVE
                and not shell.effective_layout.library_open
            ),
            message="Folder editable open did not activate work-first layout",
        )
        assert screen._notes_state.file_notes_reader_preferences.library_open is True
        assert writes == []

        shell.library_grip.press()
        await _wait_for_condition(
            pilot,
            lambda: (
                screen._notes_state.work_session_phase
                is NotesWorkSessionPhase.MANUALLY_CANCELLED
                and shell.effective_layout.library_open
            ),
            message="Saved-open Folder expansion did not cancel work-first",
        )
        assert writes == []
        assert await workspace.open_path("second.md")
        await pilot.pause()
        assert (
            screen._notes_state.work_session_phase
            is NotesWorkSessionPhase.MANUALLY_CANCELLED
        )

        await pilot.resize_terminal(79, 30)
        await _wait_until(
            pilot,
            lambda: workspace.narrow,
            "Folder Files did not enter narrow navigation",
        )
        workspace.query_one("#file-notes-back", Button).press()
        await pilot.pause()
        assert workspace.current_path == "second.md"
        assert (
            screen._notes_state.work_session_phase
            is NotesWorkSessionPhase.MANUALLY_CANCELLED
        )
        assert writes == []

        workspace._clear_open_document()
        await _wait_for_condition(
            pilot,
            lambda: (
                screen._notes_state.work_session_phase is NotesWorkSessionPhase.INACTIVE
            ),
            message="Explicit Folder identity clear did not reset work session",
        )
        await pilot.resize_terminal(160, 45)
        await _wait_until(
            pilot,
            lambda: not workspace.narrow,
            "Folder Files did not restore wide geometry",
        )
        assert await workspace.open_path("first.md")
        await _wait_for_condition(
            pilot,
            lambda: (
                screen._notes_state.work_session_phase is NotesWorkSessionPhase.ACTIVE
            ),
            message="Folder session did not reactivate after an exact clear",
        )
        assert writes == []

        assert await workspace.set_root(next_root, persist=False)
        await _wait_for_condition(
            pilot,
            lambda: (
                screen._notes_state.work_session_phase is NotesWorkSessionPhase.INACTIVE
            ),
            message="Admitted Folder root change did not reset work session",
        )
        shell.library_grip.press()
        await _wait_for_condition(
            pilot,
            lambda: writes == [("library.reader", "library_open", False)],
            message="Folder saved-closed request did not persist",
        )
        writes.clear()
        assert await workspace.open_path("next.md")
        await _wait_for_condition(
            pilot,
            lambda: (
                screen._notes_state.work_session_phase is NotesWorkSessionPhase.ACTIVE
            ),
            message="Folder saved-closed work session did not activate",
        )
        assert writes == []
        shell.library_grip.press()
        await _wait_for_condition(
            pilot,
            lambda: writes == [("library.reader", "library_open", True)],
            message="Folder saved-closed expansion did not persist once",
        )
        assert (
            screen._notes_state.work_session_phase
            is NotesWorkSessionPhase.MANUALLY_CANCELLED
        )

        writes.clear()
        await screen._select_library_rail_row(LIBRARY_ROW_CREATE_NOTE)
        await _wait_for_selector(screen, pilot, "#library-notes-create-blank")
        assert screen._notes_state.source == "database"
        assert screen._notes_state.work_session_phase is NotesWorkSessionPhase.INACTIVE
        assert writes == []

        screen.query_one("#library-notes-create-blank", Button).press()
        await _wait_for_selector(screen, pilot, "#library-note-body")
        await _wait_for_condition(
            pilot,
            lambda: (
                screen._notes_state.work_session_phase is NotesWorkSessionPhase.ACTIVE
            ),
            message="Created Database note did not start a fresh work session",
        )
        assert writes == []

        screen.apply_navigation_context({"ingest_media": True})
        await _wait_for_condition(
            pilot,
            lambda: screen._library_selected_row_id == LIBRARY_ROW_INGEST_MEDIA,
            message="Deep link did not leave Notes",
        )
        assert screen._notes_state.work_session_phase is NotesWorkSessionPhase.INACTIVE
        assert writes == []

    await workspace.shutdown()


@pytest.mark.asyncio
async def test_notes_authority_round_trip_resets_only_transient_work_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    (root / "file.md").write_text("folder body", encoding="utf-8")
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica_path=tmp_path / "replica.sqlite",
        poll_interval=10,
        autosave_delay=30,
    )
    app = _build_test_app()
    app.app_config.setdefault("library", {}).setdefault("reader", {})[
        "library_open"
    ] = True
    _seed_conversations(app, _two_conversations(), notes=[_two_notes()[0]])
    writes: list[tuple[str, str, bool]] = []
    monkeypatch.setattr(
        library_screen_module,
        "save_setting_to_cli_config",
        lambda section, key, value: (writes.append((section, key, value)), True)[1],
    )
    screen = LibraryScreen(app, file_notes_workspace_factory=lambda: workspace)

    async with LibraryHarness(app, screen=screen).run_test(size=(160, 45)) as pilot:
        await _wait_for_library_shell(screen, pilot)
        await screen._select_library_rail_row(LIBRARY_ROW_BROWSE_NOTES)
        row = await _wait_for_selector(screen, pilot, ".library-notes-row")
        row.press()
        database_editor = await _wait_for_selector(screen, pilot, "#library-note-body")
        await _wait_for_condition(
            pilot,
            lambda: (
                screen._notes_state.work_session_phase is NotesWorkSessionPhase.ACTIVE
            ),
            message="Database work session did not activate",
        )
        database_id = screen._notes_state.selected_note_id
        database_preferences = screen._notes_state.reader_preferences
        folder_preferences = screen._notes_state.file_notes_reader_preferences

        screen.query_one("#library-notes-source-files", Button).press()
        await _wait_until(
            pilot,
            lambda: workspace.initialized and workspace.is_mounted,
            "Folder Files did not mount",
        )
        assert screen._notes_state.work_session_phase is NotesWorkSessionPhase.INACTIVE
        assert await workspace.open_path("file.md")
        folder_editor = workspace.query_one("#file-notes-editor", TextArea)
        await _wait_for_condition(
            pilot,
            lambda: (
                screen._notes_state.work_session_phase is NotesWorkSessionPhase.ACTIVE
            ),
            message="Folder work session did not activate",
        )

        await pilot.click("#library-notes-source-database")
        await _wait_for_condition(
            pilot,
            lambda: screen._notes_state.source == "database",
            message="Database Notes did not return",
        )
        assert screen._notes_state.work_session_phase is NotesWorkSessionPhase.INACTIVE
        assert screen._notes_state.selected_note_id == database_id
        assert screen.query_one("#library-note-body", TextArea) is database_editor
        assert screen._notes_state.reader_preferences == database_preferences
        assert screen._notes_state.file_notes_reader_preferences == folder_preferences

        screen.query_one("#library-notes-source-files", Button).press()
        await _wait_for_condition(
            pilot,
            lambda: screen._notes_state.source == "files",
            message="Folder Files did not return",
        )
        assert screen._notes_state.work_session_phase is NotesWorkSessionPhase.INACTIVE
        assert workspace.current_path == "file.md"
        assert workspace.query_one("#file-notes-editor", TextArea) is folder_editor
        assert screen._notes_state.reader_preferences == database_preferences
        assert screen._notes_state.file_notes_reader_preferences == folder_preferences
        assert writes == []

        assert await workspace.open_path("file.md")
        await _wait_for_condition(
            pilot,
            lambda: (
                screen._notes_state.work_session_phase is NotesWorkSessionPhase.ACTIVE
            ),
            message="Folder work session did not reactivate before Search",
        )
        await screen._select_library_rail_row(LIBRARY_ROW_BROWSE_SEARCH)
        await _wait_for_condition(
            pilot,
            lambda: screen._library_selected_row_id == LIBRARY_ROW_BROWSE_SEARCH,
            message="Search destination did not open",
        )
        assert screen._notes_state.source == "files"
        assert screen._notes_state.work_session_phase is NotesWorkSessionPhase.INACTIVE

        await screen._open_library_item_by_id("notes", database_id)
        await _wait_for_condition(
            pilot,
            lambda: (
                screen._notes_state.source == "database"
                and screen._notes_state.selected_note_id == database_id
                and screen._notes_state.work_session_phase
                is NotesWorkSessionPhase.ACTIVE
            ),
            message="Search note open did not establish Database Notes authority",
        )
        assert workspace.current_path == "file.md"
        assert screen._notes_state.reader_preferences == database_preferences
        assert screen._notes_state.file_notes_reader_preferences == folder_preferences
        assert writes == []

    await workspace.shutdown()


def _visible_editor_action_ids(
    workspace: LibraryFileNotesWorkspace,
) -> set[str]:
    """Return the currently disclosed editor action ids."""
    return {
        button.id
        for toolbar in workspace.query(".file-notes-toolbar")
        for button in toolbar.query(Button)
        if button.display and button.id is not None
    }


def _visible_primary_action_labels(
    workspace: LibraryFileNotesWorkspace,
) -> tuple[str, ...]:
    """Return visible primary action labels in keyboard/DOM order."""
    return tuple(
        str(button.label)
        for button in workspace.query_one("#file-notes-file-actions").query(Button)
        if button.display
    )


def _assert_visible_editor_actions_fit(
    workspace: LibraryFileNotesWorkspace,
) -> None:
    """Assert disclosed actions keep complete labels in the scrollable pane."""
    pane = workspace.query_one("#file-notes-editor-pane")
    manage = workspace.query_one("#file-notes-manage-region")
    visible = tuple(
        (toolbar, button)
        for toolbar in pane.query(".file-notes-toolbar")
        if toolbar.region.width > 0 and toolbar.id != "file-notes-mode-controls"
        for button in toolbar.query(Button)
        if button.region.width > 0
    )
    assert visible
    for toolbar, button in visible:
        label = str(button.label)
        assert button.render_line(0).text.strip() == label, (
            button.id,
            label,
            button.region,
            button.content_region,
            pane.region,
            workspace.classes,
        )
        assert button.render().plain == label
        assert cell_len(label) <= button.content_region.width
        assert toolbar.content_region.contains_region(button.region), (
            toolbar.id,
            toolbar.content_region,
            button.id,
            button.region,
        )
        scroll_owner = manage if manage in button.ancestors else pane
        assert scroll_owner.content_region.x <= button.region.x
        assert button.region.right <= scroll_owner.content_region.right
        assert scroll_owner.content_region.y <= button.region.y
        assert (
            button.region.bottom
            <= scroll_owner.content_region.bottom + scroll_owner.max_scroll_y
        )


async def _show_maintenance_actions(
    workspace: LibraryFileNotesWorkspace,
    pilot,
) -> None:
    """Open the retained secondary-action disclosure through its real control."""
    if workspace.work_mode != "manage":
        workspace.query_one("#file-notes-manage", Button).press()
        await _wait_until(
            pilot,
            lambda: workspace.work_mode == "manage",
            "Manage mode did not open",
        )
    toolbar = workspace.query_one("#file-notes-maintenance-actions")
    protect = workspace.query_one("#file-notes-protect", Button)
    if protect.display:
        return
    workspace.query_one("#file-notes-maintenance-toggle", Button).press()
    await _wait_until(
        pilot,
        lambda: toolbar.display and protect.display,
        "Maintenance actions did not open",
    )


def _delayed_call(call):
    started = threading.Event()
    release = threading.Event()

    def delayed(*args, **kwargs):
        started.set()
        release.wait(5)
        return call(*args, **kwargs)

    return delayed, started, release


def _event_loop_heartbeat(
    event_loop: asyncio.AbstractEventLoop,
    blocked: threading.Event,
    *release_on_failure: threading.Event,
) -> tuple[threading.Thread, threading.Event, list[bool]]:
    checked = threading.Event()
    observations: list[bool] = []

    def check() -> None:
        heartbeat_ran = threading.Event()
        if blocked.wait(timeout=5):
            event_loop.call_soon_threadsafe(heartbeat_ran.set)
            observations.append(heartbeat_ran.wait(timeout=1))
        else:
            observations.append(False)
        checked.set()
        if not observations[-1]:
            for release in release_on_failure:
                release.set()

    return threading.Thread(target=check, daemon=True), checked, observations


def _root_transition_workspace(tmp_path: Path):
    old_root = tmp_path / "old"
    new_root = tmp_path / "new"
    old_root.mkdir()
    new_root.mkdir()
    owner = FileNotesSessionOwner()
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(
        root=old_root,
        replica=replica,
        session_owner=owner,
        poll_interval=10,
    )
    return old_root, new_root, owner, replica, workspace


@pytest.mark.asyncio
async def test_folder_files_authority_row_tracks_root_save_and_session_git(
    tmp_path: Path,
) -> None:
    """One pinned row projects facts already owned by each update choke point."""
    root = tmp_path / "notes"
    root.mkdir()
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(root=None, replica=replica)
    async with _WorkspaceHarness(workspace).run_test() as pilot:
        await pilot.pause()
        authority = workspace.query_one("#file-notes-authority", Static)
        assert workspace.children[0] is authority
        assert authority._render_markup is False
        assert _static_text(workspace, "#file-notes-authority") == (
            "Folder files · No folder selected"
        )
        assert "Choose folder" in _static_text(workspace, "#file-notes-save-status")

        workspace._root = root
        workspace._root_offline = False
        workspace._update_root_surface()
        assert "Folder: notes" in _static_text(
            workspace,
            "#file-notes-authority",
        )

        workspace._set_save_state("error", "permission denied")
        save_failure = _static_text(workspace, "#file-notes-save-status")
        assert "Save failed" in save_failure
        assert "draft remains" in save_failure
        assert "Next: Save Copy." in save_failure
        assert _static_text(workspace, "#file-notes-save-detail") == (
            "Content detail: permission denied"
        )

        workspace._set_save_state("saved")
        workspace._push_phase = "needs_attention"
        workspace._render_session_git_label(2)
        git_attention = _static_text(workspace, "#file-notes-authority")
        assert "Outcome uncertain" in git_attention
        # task-32621 AC#1: no file is open here, so the content channel no longer asserts a save for a file that does not exist. The Git channel is still this test's subject.
        assert "No file open." in _static_text(workspace, "#file-notes-save-status")
    replica.close()


@pytest.mark.asyncio
async def test_folder_files_authority_status_survives_in_surface_navigation(
    tmp_path: Path,
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(root=root, replica=replica, poll_interval=10)

    async with _WorkspaceHarness(workspace).run_test() as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        workspace._push_phase = "needs_attention"
        workspace._render_session_git_label(3)
        expected = _static_text(workspace, "#file-notes-authority")

        workspace._navigator_mode = "git"
        workspace._sync_navigator_mode()
        workspace._navigator_mode = "files"
        workspace._sync_navigator_mode()
        await pilot.pause()

        assert _static_text(workspace, "#file-notes-authority") == expected
        assert "Outcome uncertain" in expected

    await workspace.shutdown()
    replica.close()


@pytest.mark.parametrize(
    ("save_state", "save_detail"),
    (("error", "permission denied"), ("conflict", "disk changed")),
)
@pytest.mark.parametrize("git_first", (True, False))
@pytest.mark.asyncio
async def test_folder_files_authority_merges_save_and_git_in_either_update_order(
    tmp_path: Path,
    save_state: str,
    save_detail: str,
    git_first: bool,
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    owner = FileNotesSessionOwner()
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica=replica,
        session_owner=owner,
        poll_interval=10,
    )

    async with _WorkspaceHarness(workspace).run_test() as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        binding = workspace._session_binding
        assert binding is not None
        assert owner.record_change(binding, SessionChange("modified", "draft.md"))
        if git_first:
            workspace._render_session_git_label()
            workspace._set_save_state(save_state, save_detail)
        else:
            workspace._set_save_state(save_state, save_detail)
            workspace._render_session_git_label()

        expected = _static_text(workspace, "#file-notes-authority")
        assert "Folder: notes" in expected
        content = _static_text(workspace, "#file-notes-save-status")
        assert ("Conflict" if save_state == "conflict" else "Save failed") in content
        assert _static_text(workspace, "#file-notes-save-detail") == (
            f"Content detail: {save_detail}"
        )
        # task-32543: no Git service is attached here, so nothing confirmed
        # a repository -- the count is this session's edits, never "Git".
        assert "1 session change" in expected
        assert "Git" not in expected
        assert "Next:" in content

        workspace._navigator_mode = "git"
        workspace._sync_navigator_mode()
        workspace._navigator_mode = "files"
        workspace._sync_navigator_mode()
        await pilot.pause()
        assert _static_text(workspace, "#file-notes-authority") == expected

    await workspace.shutdown()
    replica.close()


@pytest.mark.parametrize("size", ((160, 45), (120, 40), (60, 20)))
@pytest.mark.asyncio
async def test_file_notes_authority_copy_is_complete_and_bounded(
    tmp_path: Path,
    size: tuple[int, int],
) -> None:
    """Verify authority copy uses bounded rows at supported terminal sizes.

    Args:
        tmp_path: Temporary directory used as the linked File Notes root.
        size: Terminal dimensions used to mount the workspace.
    """
    root = tmp_path / "notes"
    root.mkdir()
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica=replica,
        poll_interval=10,
    )
    expected_authority = "Folder files · Folder: notes"

    async with _WorkspaceHarness(workspace).run_test(size=size) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        authority = workspace.query_one("#file-notes-authority")
        rendered_authority = " ".join(
            authority.render_line(row).text.strip()
            for row in range(authority.region.height)
        )
        content = workspace.query_one("#file-notes-save-status")
        rendered_content = " ".join(
            content.render_line(row).text.strip()
            for row in range(content.region.height)
        )
        assert " ".join(rendered_authority.split()) == expected_authority
        # task-32621 AC#1: no file is open here, so the content channel no longer asserts a save for a file that does not exist. The Git channel is still this test's subject.
        assert "No file open." in " ".join(rendered_content.split())
        assert "\n" not in _static_text(workspace, "#file-notes-authority")
        assert "\n" not in _static_text(workspace, "#file-notes-save-status")
        assert workspace.query_one("#file-notes-body").region.height >= 8

    replica.close()


def test_header_never_says_git_for_a_non_repository_with_changes() -> None:
    """task-32543 AC#2/#3: session edits in a plain folder are not "Git".

    Critique #3 (A 57; B 40, 50): a fresh vault with no ``.git`` read
    "Folder files · Folder: vault · Git · 1 change" after one edit, because
    the resolver built the suffix from the session change count alone.
    """
    from tldw_chatbook.Widgets.Library.library_file_notes_workspace import (
        resolve_file_note_status_channels,
    )

    channels = resolve_file_note_status_channels(
        root="/notes/vault",
        git_changes=1,
        repository_confirmed=False,
    )

    assert channels.authority_git == ("Folder files · Folder: vault · 1 session change")
    assert "Git" not in channels.authority_git
    plural = resolve_file_note_status_channels(
        root="/notes/vault",
        git_changes=3,
        repository_confirmed=False,
    )
    assert plural.authority_git.endswith("· 3 session changes")
    assert "Git" not in plural.authority_git


def test_header_says_git_only_after_a_confirmed_repository() -> None:
    """task-32543 AC#1: the "Git · …" suffix needs a confirmed repository."""
    from tldw_chatbook.Widgets.Library.library_file_notes_workspace import (
        resolve_file_note_status_channels,
    )

    confirmed = resolve_file_note_status_channels(
        root="/notes/vault",
        git_changes=1,
        repository_confirmed=True,
    )
    assert confirmed.authority_git == "Folder files · Folder: vault · Git · 1 change"

    # Git activity words (a running or failed operation) can only come from
    # a Git operation, which presupposes the repository -- they stay.
    failed = resolve_file_note_status_channels(
        root="/notes/vault",
        git_changes=1,
        git_failure="Commit failed",
        repository_confirmed=True,
    )
    assert failed.authority_git.endswith("· Git · Commit failed")

    # The gate is opt-in for callers that do not know: absent, no "Git".
    unknown = resolve_file_note_status_channels(root="/notes/vault", git_changes=1)
    assert "Git" not in unknown.authority_git


def test_configured_root_authority_state_table_is_two_line_and_bounded(
    tmp_path: Path,
) -> None:
    root = tmp_path / "Research notes with a very long private directory name"
    root.mkdir()
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(root=root, replica=replica)
    root_states = (
        (False, ""),
        (None, ""),
        (True, ""),
        (False, "warning"),
        (True, "warning"),
    )
    transitions = ((False, False), (True, False), (False, True))
    save_states = ("idle", "dirty", "saving", "saved", "conflict", "error")
    push_states = ("idle", "checking", "pushing", "needs_attention")

    for root_state, transition, save_state, push_state, git_count in product(
        root_states,
        transitions,
        save_states,
        push_states,
        (0, 1, 125),
    ):
        offline, warning = root_state
        root_transitioning, path_transitioning = transition
        save_value = save_state
        push_value = push_state
        workspace._root_offline = offline
        workspace._runtime_warning = warning
        workspace._root_transitioning = root_transitioning
        workspace._path_transitioning = path_transitioning
        workspace._save_state = save_value
        workspace._push_phase = push_value
        channels = workspace._status_channels(git_count)
        authority = channels.authority_git
        content = channels.content_recovery
        context = (root_state, transition, save_state, push_state, git_count)

        assert "\n" not in authority and "\n" not in content, context
        assert cell_len(authority) <= 60, (context, authority)
        assert "Folder files" in authority and "Folder:" in authority, context
        if offline is True:
            assert "Folder unavailable" in authority
        elif warning:
            assert "Folder warning" in authority
        elif root_transitioning:
            assert "Changing folder" in authority
        elif path_transitioning:
            assert "File operation" in authority
        elif offline is None:
            assert "Checking folder" in authority
        elif push_value == "needs_attention":
            assert "Outcome uncertain" in authority
        elif push_value in {"checking", "pushing"}:
            assert "Git ·" in authority
        elif git_count:
            # task-32543: no Git service is attached to this workspace, so
            # nothing has confirmed a repository -- the count is this
            # session's edits and the line never says "Git". (The two
            # branches above are Git OPERATIONS, which presuppose one.)
            assert f"{git_count} session change" in authority, (context, authority)
            assert "Git" not in authority, (context, authority)
        else:
            assert "Git" not in authority

        if save_value == "conflict":
            expected_content = "Conflict"
        elif offline is True:
            expected_content = "Unavailable"
        else:
            # task-32621 AC#1: no file is open here, so the content channel no longer asserts a save for a file that does not exist. The Git channel is still this test's subject.
            expected_content = {
                "conflict": "Conflict",
                "error": "Save failed",
                "saving": "Saving",
                "dirty": "Unsaved changes",
            }.get(save_value, "No file open.")
        assert content.startswith(expected_content), context

    replica.close()


@pytest.mark.parametrize(
    ("phase", "outcome", "expected"),
    (
        ("checking", None, "Git · Checking commit…"),
        ("confirming", None, "Git · Checking commit…"),
        ("executing", None, "Git · Committing…"),
        (
            "result",
            CommitOutcome(
                "failed_unchanged",
                "Git did not create a commit; branch state is unchanged.",
            ),
            "Git · Commit failed",
        ),
        (
            "result",
            CommitOutcome(
                "uncertain",
                "Commit may have completed; check the retained operation.",
            ),
            "Git · Commit outcome uncertain",
        ),
    ),
)
def test_file_notes_status_channels_include_consequential_commit_lifecycle(
    tmp_path: Path,
    phase: str,
    outcome: CommitOutcome | None,
    expected: str,
) -> None:
    """Commit execution and decision-bearing results stay in the header."""
    root = tmp_path / "notes"
    root.mkdir()
    workspace = LibraryFileNotesWorkspace(root=root, replica=None)
    workspace._root_offline = False
    workspace._commit_view_phase = phase
    workspace._commit_result_projection = (
        CommitResultProjection(outcome) if outcome is not None else None
    )

    channels = workspace._status_channels(0)

    assert expected in channels.authority_git
    # task-32621 AC#1: no file is open here, so the content channel no longer asserts a save for a file that does not exist. The Git channel is still this test's subject.
    assert channels.content_recovery == "No file open."


@pytest.mark.asyncio
async def test_file_notes_header_tracks_status_check_mutation_and_failure(
    tmp_path: Path,
) -> None:
    """Always-visible Git copy follows ordinary retained Git lifecycle."""
    root = tmp_path / "notes"
    root.mkdir()
    workspace = LibraryFileNotesWorkspace(root=root, replica=None, poll_interval=10)

    async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")

        blocker = asyncio.Event()

        async def pending_status() -> None:
            await blocker.wait()

        task = asyncio.create_task(pending_status())
        workspace._git_status_task = task
        workspace._git_status_task_binding = workspace._session_binding
        workspace._render_status_channels()
        await pilot.pause()
        assert "Checking Git" in _static_text(workspace, "#file-notes-authority")

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        workspace._git_status_task = None
        workspace._git_status_task_binding = None
        workspace._git_status_failure = "Git status failed"
        workspace._render_status_channels()
        await pilot.pause()
        assert "Git status failed" in _static_text(workspace, "#file-notes-authority")

        workspace._git_status_failure = ""
        workspace._git_action_running = "Staging…"
        workspace._render_status_channels()
        await pilot.pause()
        assert "Staging" in _static_text(workspace, "#file-notes-authority")

        with patch.object(workspace, "_render_status_channels") as render:
            workspace._clear_git_last_action()
            assert render.called

    await workspace.shutdown()


@pytest.mark.parametrize("size", ((160, 45), (120, 40), (60, 20)))
@pytest.mark.asyncio
async def test_file_notes_linked_root_leads_with_friendly_folder_identity(
    tmp_path: Path,
    size: tuple[int, int],
) -> None:
    """Verify the persistent root row favors a friendly folder identity.

    Args:
        tmp_path: Temporary directory used to construct the linked root.
        size: Terminal dimensions used to mount the workspace.
    """
    root = tmp_path / "deep" / "nested" / "Research Notes"
    root.mkdir(parents=True)
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica=replica,
        poll_interval=10,
    )

    async with _WorkspaceHarness(workspace).run_test(size=size) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        await pilot.pause()
        summary = _static_text(workspace, "#file-notes-root-status")
        assert summary == "Linked · Local folder: Research Notes"
        assert str(root.resolve()) not in summary
        assert str(root.resolve()) in workspace._root_status_detail
        assert workspace.query_one("#file-notes-root-details", Button).display

    replica.close()


async def _settled_root_row(
    pilot,
    workspace: LibraryFileNotesWorkspace,
    settled: Callable[[str], bool] | None = None,
) -> str:
    """Return the folder row's painted status once its deferred fit has run.

    ``settled`` is the painted state the caller asserts. With it the wait ends
    on that state rather than on any text that happens to fit (TASK-38710).
    """
    status = workspace.query_one("#file-notes-root-status", Static)

    def painted() -> str:
        return _painted_text_in_region(pilot.app, status.region)

    await pilot.pause()
    await _wait_until(
        pilot,
        lambda: (
            0
            < cell_len(_static_text(workspace, "#file-notes-root-status"))
            <= status.content_region.width
        )
        and (settled is None or settled(painted())),
        "folder row status was not fitted to its width, or not to the asserted state",
    )
    await pilot.pause()
    return painted()


def _is_middle_elision_of(fitted: str, full: str) -> bool:
    """Whether ``fitted`` is ``full`` whole or with only its middle cut."""
    if fitted == full:
        return True
    head, separator, tail = fitted.partition("...")
    return bool(
        separator and head and tail and full.startswith(head) and full.endswith(tail)
    )


@pytest.mark.asyncio
async def test_file_notes_root_row_keeps_state_and_folder_at_60_columns(
    tmp_path: Path,
) -> None:
    """TASK-36513: every linked state paints whole beside Details and Change….

    The pairing review takes room on the row only while a restored pairing
    awaits review, which the service reports as its activation warning.
    """
    root = tmp_path / "deep" / "nested" / "Research Notes"
    root.mkdir(parents=True)
    replica = FileNotesReplica(":memory:")
    # The reconciles below are seeded by hand; keep the poll from replacing them.
    workspace = LibraryFileNotesWorkspace(
        root=root, replica=replica, poll_interval=3600
    )

    async with _WorkspaceHarness(workspace).run_test(size=(60, 20)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        review = workspace.query_one("#file-notes-recovery-review", Button)
        locked = "Recovery unavailable: replica locked"
        for state, result, pairing in (
            ("Linked", ReconcileResult(status="ok"), False),
            ("Offline", ReconcileResult(status="offline", offline=True), False),
            ("Warning", ReconcileResult(status="ok", replica_warning=locked), False),
            (
                "Warning",
                ReconcileResult(status="ok", replica_warning=ACTIVATION_WARNING),
                True,
            ),
        ):
            workspace._apply_reconcile(result, ())
            painted = await _settled_root_row(pilot, workspace)
            prefix = f"{state} · "
            assert painted.startswith(prefix), (state, pairing, painted)
            folder = painted.removeprefix(prefix).removeprefix("Local folder: ")
            assert _is_middle_elision_of(folder, "Research Notes"), painted
            assert review.display is pairing, (state, pairing)
            on_row = ["#file-notes-root-details", "#file-notes-choose-root"]
            if pairing:
                on_row.append("#file-notes-recovery-review")
            for selector in on_row:
                button = workspace.query_one(selector, Button)
                assert button.display, selector
                assert 0 <= button.region.x and button.region.right <= 60, (
                    selector,
                    button.region,
                )

    replica.close()


@pytest.mark.parametrize(
    ("state", "offline"), (("Warning", False), ("Offline", True))
)
@pytest.mark.asyncio
async def test_file_notes_root_row_keeps_state_word_beside_pairing_review_at_40_columns(
    tmp_path: Path,
    state: str,
    offline: bool,
) -> None:
    """TASK-36513: with a pairing pending, 40 columns still paint the state word.

    Details, Change… and the pairing review leave the status 9 cells; the
    folder name goes, and Offline outranks Warning when only one word fits.
    """
    root = tmp_path / "deep" / "nested" / "Research Notes"
    root.mkdir(parents=True)
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(
        root=root, replica=replica, poll_interval=3600
    )

    async with _WorkspaceHarness(workspace).run_test(size=(40, 20)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        workspace._apply_reconcile(
            ReconcileResult(
                status="offline" if offline else "ok",
                offline=offline,
                replica_warning=ACTIVATION_WARNING,
            ),
            (),
        )

        def shows_state(painted: str) -> bool:
            return painted == state or painted.startswith(f"{state} · ")

        painted = await _settled_root_row(pilot, workspace, shows_state)
        assert shows_state(painted), painted
        review = workspace.query_one("#file-notes-recovery-review", Button)
        assert review.display
        assert "pairing" in str(review.tooltip)
        for selector in (
            "#file-notes-root-details",
            "#file-notes-choose-root",
            "#file-notes-recovery-review",
        ):
            button = workspace.query_one(selector, Button)
            assert button.display, selector
            assert 0 <= button.region.x and button.region.right <= 40, (
                selector,
                button.region,
            )

    replica.close()


@pytest.mark.parametrize(
    ("state", "offline"), (("Warning", False), ("Offline", True))
)
@pytest.mark.asyncio
async def test_file_notes_root_row_refits_when_its_deferred_fit_beats_layout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    state: str,
    offline: bool,
) -> None:
    """TASK-38710: the folder row fits again once layout narrows it.

    TASK-36513 defers the fit with ``call_after_refresh``, which runs no
    layout pass. Here every fit that reconcile defers runs before the layout
    that seats "Review…". On the base build the row stayed fitted to the old
    18 cells inside 9.
    """
    fits = 0
    fit = LibraryFileNotesWorkspace._fit_root_status

    def counted(self: LibraryFileNotesWorkspace) -> None:
        nonlocal fits
        fits += 1
        fit(self)

    monkeypatch.setattr(LibraryFileNotesWorkspace, "_fit_root_status", counted)
    root = tmp_path / "deep" / "nested" / "Research Notes"
    root.mkdir(parents=True)
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(
        root=root, replica=replica, poll_interval=3600
    )

    async with _WorkspaceHarness(workspace).run_test(size=(40, 20)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        await _settled_root_row(pilot, workspace)
        status = workspace.query_one("#file-notes-root-status", Static)
        before = status.content_region.width
        after_refresh = workspace.call_after_refresh

        def before_layout(callback, *args, **kwargs):
            if callback == workspace._fit_root_status:
                callback(*args, **kwargs)
                return True
            return after_refresh(callback, *args, **kwargs)

        monkeypatch.setattr(workspace, "call_after_refresh", before_layout)
        workspace._apply_reconcile(
            ReconcileResult(
                status="offline" if offline else "ok",
                offline=offline,
                replica_warning=ACTIVATION_WARNING,
            ),
            (),
        )
        monkeypatch.setattr(workspace, "call_after_refresh", after_refresh)
        stale = _static_text(workspace, "#file-notes-root-status")
        assert status.content_region.width == before
        assert cell_len(stale) > len(state), stale

        def shows_state(painted: str) -> bool:
            return painted == state or painted.startswith(f"{state} · ")

        painted = await _settled_root_row(pilot, workspace, shows_state)
        linked_width = status.content_region.width
        assert linked_width < before
        assert shows_state(painted), painted
        # It settles: a refit cannot resize a 1fr, one-row status.
        settled_fits = fits
        for _ in range(10):
            await pilot.pause()
        assert fits == settled_fits

        # Unlink: the row hides (TASK-34000.30 N-37; it was the prompt's auto
        # width). Relink with the fit before layout: it sees no width, and the
        # row shows again at the linked width -- which must refit all the same.
        workspace._root = None
        workspace._update_root_surface()
        await _wait_until(
            pilot,
            lambda: status.content_region.width != linked_width,
            "the unlinked row kept the linked width",
        )
        # Reading ``region`` can arrange the map before the screen's own
        # layout posts Resize. One pause ends in that layout; the next waits
        # until the status has handled its Resize.
        await pilot.pause()
        await pilot.pause()
        monkeypatch.setattr(workspace, "call_after_refresh", before_layout)
        workspace._root = root
        workspace._update_root_surface()
        monkeypatch.setattr(workspace, "call_after_refresh", after_refresh)
        assert status.content_region.width != linked_width
        painted = await _settled_root_row(pilot, workspace, shows_state)
        assert status.content_region.width == linked_width
        assert shows_state(painted), painted

    replica.close()


# TASK-38710: every column from 40 to 61 (the crash sat at 48 and 50), then
# the narrow/wide boundary and a sample up to a full-screen MacBook.
_ROW_STATE_SWEEP_WIDTHS = (
    *range(40, 62),
    64,
    70,
    76,
    79,
    80,
    81,
    90,
    100,
    120,
    150,
    170,
    211,
    235,
)


@pytest.mark.parametrize(
    ("result", "pairing"),
    (
        (ReconcileResult(status="ok"), False),
        (ReconcileResult(status="offline", offline=True), False),
        (
            ReconcileResult(
                status="offline",
                offline=True,
                replica_warning="Recovery unavailable: replica locked",
            ),
            False,
        ),
        (ReconcileResult(status="ok", replica_warning=ACTIVATION_WARNING), True),
    ),
    ids=("linked", "offline", "offline-warning", "pairing-pending"),
)
@pytest.mark.asyncio
async def test_file_notes_folder_row_states_lay_out_at_every_width_40_to_235(
    tmp_path: Path,
    result: ReconcileResult,
    pairing: bool,
) -> None:
    """TASK-38710: no folder-row state can make a layout pass raise.

    At 50x20 Offline, the narrow navigator left the work pane 8 cells, two
    nested scrollbars left the stacked toolbar a 4-cell grid column, and
    "More file actions" asked Rich to wrap its label at width 0
    (``ValueError: range() arg 3 must not be zero``), which ends the app.
    The first sweep is that navigator view; the second opens a file in
    Manage, where the control is used, and checks it is still reachable.
    """
    root = tmp_path / "deep" / "nested" / "Research Notes"
    root.mkdir(parents=True)
    (root / "note.md").write_text("body", encoding="utf-8")
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(
        root=root, replica=replica, poll_interval=3600
    )

    async with _CssTrueWorkspaceHarness(workspace).run_test(size=(120, 20)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        workspace._apply_reconcile(result, ())
        review = workspace.query_one("#file-notes-recovery-review", Button)
        toggle = workspace.query_one("#file-notes-maintenance-toggle", Button)
        for opened in (False, True):
            if opened:
                assert await workspace.open_path("note.md")
                workspace.query_one("#file-notes-manage", Button).press()
            for width in _ROW_STATE_SWEEP_WIDTHS:
                await pilot.resize_terminal(width, 20)
                await pilot.pause()
                await pilot.pause()
                assert pilot.app._exception is None, (width, pilot.app._exception)
                assert review.display is pairing, width
                if not opened:
                    continue
                assert toggle.display and not toggle.disabled, width
                assert toggle in pilot.app.screen.focus_chain, width
                toggle.focus()
                await pilot.pause()
                assert pilot.app.focused is toggle, width
                assert 0 <= toggle.region.x and toggle.region.right <= width, (
                    width,
                    toggle.region,
                )
                assert "More" in _painted_text_in_region(pilot.app, toggle.region), (
                    width
                )

    replica.close()


@pytest.mark.asyncio
async def test_file_notes_root_details_preserve_exact_path_and_warning(
    tmp_path: Path,
) -> None:
    """Verify root details retain exact telemetry and recovery warnings.

    Args:
        tmp_path: Temporary directory used to construct the linked root.
    """
    root = tmp_path / "deep" / "nested" / "Research Notes"
    root.mkdir(parents=True)
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica=replica,
        poll_interval=10,
    )

    async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        workspace._apply_reconcile(
            ReconcileResult(
                status="ok",
                replica_warning="Recovery unavailable: replica locked",
            ),
            (),
        )
        await pilot.pause()

        assert (
            _static_text(workspace, "#file-notes-root-status")
            == "Warning · Local folder: Research Notes"
        )
        root_status = workspace.query_one("#file-notes-root-status")
        assert root_status.has_class("-warning")
        assert "#file-notes-root-status.-warning," in workspace.DEFAULT_CSS
        assert "#file-notes-root-status.-offline," in workspace.DEFAULT_CSS
        assert "background: $warning 14%;" in workspace.DEFAULT_CSS
        tooltip = workspace.query_one("#file-notes-root-status").tooltip
        assert tooltip is not None
        assert str(root.resolve()) in str(tooltip)
        assert "Recovery unavailable: replica locked" in str(tooltip)
        details = workspace.query_one("#file-notes-root-details", Button)
        details.press()
        await pilot.pause()
        exact = workspace.app.screen.query_one(
            "#file-notes-root-details-text",
            TextArea,
        ).text
        assert str(root.resolve()) in exact
        assert "Recovery unavailable: replica locked" in exact

        workspace._apply_reconcile(ReconcileResult(status="ok"), ())
        await pilot.pause()
        assert workspace._runtime_warning == ""
        assert not root_status.has_class("-warning")

    replica.close()


@pytest.mark.asyncio
async def test_file_notes_navigation_and_key_guidance_use_one_phrase() -> None:
    """Keep return navigation and key guidance consistent across File Notes."""
    workspace = LibraryFileNotesWorkspace(root=None)

    async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
        # TASK-36383: one pause let the body end while the init worker was in
        # flight; teardown then removed its controls under it (NoMatches).
        await _wait_until(pilot, lambda: workspace.initialized, "init did not finish")
        editor_back = workspace.query_one("#file-notes-back", Button)
        git_back = workspace.query_one("#file-notes-git-back", Button)
        guide = _static_text(workspace, "#file-notes-git-guide")

        # task-32553: one back-cue grammar, "‹ <where it goes>".
        assert str(editor_back.label) == "‹ Files"
        assert str(git_back.label) == "‹ Files"
        assert guide == "Up/Down select · Tab actions · Enter run · Esc back"
        assert "|" not in guide

    await workspace.shutdown()


@pytest.mark.asyncio
async def test_empty_offline_and_persisted_root_states(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    replica = FileNotesReplica(":memory:")
    empty = LibraryFileNotesWorkspace(root=None, replica=replica)
    async with _WorkspaceHarness(empty).run_test() as pilot:
        await pilot.pause()
        # TASK-34000.30 (N-37): before a link the prompt is the empty state's.
        assert empty.query_one("#file-notes-empty-choose", Button).display
        assert _static_text(empty, "#file-notes-unlinked-title") == "No folder linked"
        assert not empty.query_one("#file-notes-root-row").display

        root = tmp_path / "chosen"
        root.mkdir()
        saved: list[tuple[str, str, str]] = []

        def save_root_mutation(
            section_values: dict[str, dict[str, str]],
        ) -> ConfigMutationResult:
            saved.append(
                (
                    "file_notes",
                    "root",
                    section_values["file_notes"]["root"],
                )
            )
            return ConfigMutationResult(True, True, None)

        monkeypatch.setattr(
            workspace_module,
            "apply_settings_mutation_to_cli_config",
            save_root_mutation,
            raising=False,
        )
        assert await empty.set_root(root)
        assert saved == [("file_notes", "root", str(root.resolve()))]
    replica.close()

    missing_root = tmp_path / "missing"
    offline_replica = FileNotesReplica(":memory:")
    offline = LibraryFileNotesWorkspace(root=missing_root, replica=offline_replica)
    async with _WorkspaceHarness(offline).run_test() as pilot:
        await _wait_until(
            pilot,
            lambda: offline.initialized,
            "offline root scan did not finish",
        )
        assert not missing_root.exists()
        assert "Offline" in _static_text(offline, "#file-notes-root-status")
    offline_replica.close()

    persisted_root = tmp_path / "persisted"
    persisted_root.mkdir()
    (persisted_root / "kept.md").write_text("persisted body", encoding="utf-8")
    monkeypatch.setattr(
        workspace_module,
        "get_cli_setting",
        lambda section, key=None, default=None: (
            str(persisted_root) if (section, key) == ("file_notes", "root") else default
        ),
    )
    persisted_replica = FileNotesReplica(":memory:")
    persisted = LibraryFileNotesWorkspace(replica=persisted_replica)
    async with _WorkspaceHarness(persisted).run_test() as pilot:
        await _wait_until(
            pilot,
            lambda: persisted.initialized and "kept.md" in persisted.entries,
            "persisted root was not scanned",
        )
        assert persisted.root == persisted_root.resolve()
        assert "kept.md" in _tree_labels(persisted.query_one("#file-notes-tree", Tree))
    persisted_replica.close()


@pytest.mark.asyncio
async def test_empty_root_prompt_and_choose_button_render_adjacent() -> None:
    """task-2850 AC2: the "no root chosen" empty state is a prompt +
    adjacent action, not a status toolbar with the button pinned ~150
    columns away. Mounted at a wide (170-col) size -- the width the UAT
    finding reproduced at -- so a regression to the old ``width: 1fr``
    status (which pushes the button to the far right of whatever it is
    mounted in) is caught even though this harness mounts the workspace
    alone, narrower than the reported full-screen gap.

    TASK-34000.30 (N-37): the prompt is now the centred empty state, so
    Choose folder… sits directly under its copy, on the same centre line.
    """
    replica = FileNotesReplica(":memory:")
    empty = LibraryFileNotesWorkspace(root=None, replica=replica)
    async with _WorkspaceHarness(empty).run_test(size=(170, 50)) as pilot:
        await pilot.pause()
        copy = empty.query_one("#file-notes-unlinked-copy")
        choose = empty.query_one("#file-notes-empty-choose", Button)
        gap = choose.region.y - copy.region.bottom
        assert 0 <= gap <= 2, (
            f"the copy ends on row {copy.region.bottom} and 'Choose folder…' "
            f"starts on row {choose.region.y} -- not adjacent"
        )
        offset = abs(
            (choose.region.x + choose.region.width / 2)
            - (copy.region.x + copy.region.width / 2)
        )
        assert offset <= 1, (
            f"'Choose folder…' is {offset} columns off the copy's centre line"
        )
    replica.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(170, 50), (100, 30), (40, 20)])
async def test_files_mode_uses_focused_canvas_and_keeps_shell_mounted(
    size: tuple[int, int],
) -> None:
    """Files keeps the shell mounted but owns the focused workbench width."""
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(root=None, replica=replica)
    async with _production_workspace_context(workspace, size=size) as pilot:
        screen = pilot.app.screen
        rail = screen.query_one("#library-rail")
        shell_grid = screen.query_one("#library-shell-grid")
        shell = workspace.query_one("#library-file-notes-reader-shell")
        assert rail.display is False, (
            f"size={screen.size!r}, grid={screen.query_one('#library-shell-grid').region!r}, "
            f"compact={screen._notes_state.compact!r}, "
            f"stage={screen._notes_state.stage!r}"
        )
        if size[0] >= 120:
            # task-32136 (user decision 2026-09-09): Folder files is a MODE
            # of Notes, so at wide sizes the strip keeps both switches
            # instead of collapsing to the "‹ Library / Notes" cue.
            assert screen.query_one("#library-notes-source-files", Button).display
            assert screen.query_one("#library-notes-source-database", Button).display
            task_return = screen.query_one("#library-notes-task-return", Button)
            assert task_return.display is False
        else:
            task_returns = screen.query("#library-notes-task-return")
            assert not task_returns or task_returns.first().display is False
        # Folder Files is now a retained sibling authority whose own shared
        # shell supplies Library / Items / Work roles.
        assert workspace.parent is shell_grid
        assert shell.work is workspace._reader_work_widget
        assert workspace.region.x >= 0
        assert workspace.region.right <= screen.size.width
        assert workspace.region.bottom <= screen.size.height
    replica.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(170, 50), (40, 20)])
async def test_escape_in_files_mode_returns_to_database_notes(
    size: tuple[int, int],
) -> None:
    """task-2850 AC3: Escape is a real, working way out of Files mode --
    not just the small "Database" strip link, which was the only exit
    before this fix (Escape was previously dead on this surface).
    """
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(root=None, replica=replica)
    async with _production_workspace_context(workspace, size=size) as pilot:
        screen = pilot.app.screen
        assert screen._notes_state.source == "files"

        await pilot.press("escape")
        await _wait_until(
            pilot,
            lambda: screen._notes_state.source == "database",
            "Escape did not return Files mode to Database Notes",
        )
        assert screen.query_one("#library-notes-source-database", Button)
        assert screen.query_one("#library-file-notes-workspace") is workspace
        assert workspace.display is False
    replica.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("task", ("new", "move"))
async def test_source_exit_cancels_path_task_admitted_after_shared_save(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    task: str,
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    (root / "source.md").write_text("source", encoding="utf-8")
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica=None,
        autosave_delay=10,
        poll_interval=10,
    )
    save_started = threading.Event()
    release_save = threading.Event()
    cancel_results: list[bool] = []

    async with _production_workspace_context(workspace, size=(120, 40)) as pilot:
        screen = pilot.app.screen
        assert isinstance(screen, LibraryScreen)
        assert await workspace.open_path("source.md")
        service = workspace._service
        assert service is not None
        original_finish = service._finish_published_file

        def delayed_finish(*args, **kwargs):
            save_started.set()
            assert release_save.wait(5)
            return original_finish(*args, **kwargs)

        monkeypatch.setattr(service, "_finish_published_file", delayed_finish)
        original_cancel = workspace.cancel_path_task

        def observed_cancel() -> bool:
            cancelled = original_cancel()
            cancel_results.append(cancelled)
            return cancelled

        monkeypatch.setattr(workspace, "cancel_path_task", observed_cancel)
        editor = workspace.query_one("#file-notes-editor", TextArea)
        _replace_editor_text(editor, "shared save draft")
        await _wait_until(
            pilot,
            lambda: workspace.save_state == "dirty",
            "shared-save draft did not become dirty",
        )

        opening = asyncio.create_task(
            workspace._open_path_task(task, opener_id=f"file-notes-{task}")
        )
        await _wait_until(
            pilot,
            lambda: save_started.is_set() and workspace.save_state == "saving",
            "path task did not start the shared save",
        )
        shared_save = workspace._save_task
        assert shared_save is not None and not shared_save.done()
        leaving = asyncio.create_task(screen._return_to_library_database_notes())
        await _wait_until(
            pilot,
            lambda: cancel_results == [False] and not leaving.done(),
            "source exit did not join the path task's shared save",
        )
        assert workspace._save_task is shared_save

        release_save.set()
        assert await opening
        await leaving
        await pilot.pause()

        assert cancel_results == [False, True]
        assert screen._notes_state.source == "files"
        assert workspace.display
        assert workspace.path_task == "none"
        assert not workspace.query_one("#file-notes-path-task").display
        assert not workspace.query_one("#file-notes-path", Input).has_focus

    await workspace.shutdown()


@pytest.mark.asyncio
async def test_wide_files_source_switch_reuses_the_existing_leave_guard() -> None:
    """The wide way back cannot bypass the Files flush/conflict admission seam.

    task-32136 (user decision 2026-09-09): at wide sizes that control is the
    strip's **Library notes** switch, not the ``‹ Library / Notes`` cue --
    both handlers route to the same ``_return_to_library_database_notes``.
    """
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(root=None, replica=replica)
    async with _production_workspace_context(workspace, size=(170, 48)) as pilot:
        screen = pilot.app.screen
        blocked_flush = AsyncMock(return_value=False)
        screen._flush_active_file_notes = blocked_flush

        screen.query_one("#library-notes-source-database", Button).press()
        await pilot.pause()

        blocked_flush.assert_awaited_once_with()
        assert screen._notes_state.source == "files"
        assert screen.query_one("#library-file-notes-workspace") is workspace

        blocked_flush.reset_mock()
        blocked_flush.return_value = True
        screen.query_one("#library-notes-source-database", Button).press()
        await _wait_until(
            pilot,
            lambda: screen._notes_state.source == "database",
            "Wide task return did not reopen Database Notes after admission.",
        )
        for _ in range(10):
            await pilot.pause()

        blocked_flush.assert_awaited_once_with()
        assert screen.query_one("#library-notes-source-database", Button)
        assert screen.query_one("#library-rail").display is True


@pytest.mark.asyncio
async def test_initial_root_scan_projects_checking_authority_while_actions_are_gated(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    scan_started = threading.Event()
    release_scan = threading.Event()
    original_scan = FileNotesService.scan

    def delayed_scan(service: FileNotesService, **kwargs):
        scan_started.set()
        assert release_scan.wait(timeout=5)
        return original_scan(service, **kwargs)

    monkeypatch.setattr(FileNotesService, "scan", delayed_scan)
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(root=root, replica=replica, poll_interval=10)

    async with _WorkspaceHarness(workspace).run_test(size=(60, 20)) as pilot:
        try:
            await _wait_until(
                pilot,
                scan_started.is_set,
                "initial root scan did not start",
            )
            # TASK-36513: the painted row, once its deferred fit has run --
            # at 60x20 it used to be "Chec...otes" behind an always-shown
            # pairing-review button.
            painted = await _settled_root_row(pilot, workspace)
            assert painted.startswith("Checking · "), painted
            authority = _static_text(workspace, "#file-notes-authority")
            assert "Checking folder" in authority
            assert "Folder: notes" in authority
            assert workspace.query_one("#file-notes-new", Button).disabled
        finally:
            release_scan.set()

        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")

    replica.close()


@pytest.mark.parametrize(
    "entry",
    (
        "wide-browse",
        "compact-browse",
        "wide-editor-items",
        "wide-editor-clear-filter",
        "newer-filter",
        "newer-items-scroll",
    ),
)
@pytest.mark.asyncio
async def test_wide_files_source_switch_restores_database_browse_receipt(
    entry: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Files returns to the prior Database Items control and scroll owners."""
    notes = [
        {
            "id": f"note-{index:02d}",
            "title": f"Browse note {index:02d}",
            "content": f"body {index}",
            "last_modified": f"2026-07-{(index % 28) + 1:02d}T12:00:00+00:00",
            "version": 1,
            "keywords": [],
        }
        for index in range(32)
    ]
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(root=None, replica=replica)
    app = _build_test_app()
    _seed_conversations(app, _two_conversations(), notes=notes)
    screen = LibraryScreen(app, file_notes_workspace_factory=lambda: workspace)

    async with LibraryHarness(app, screen=screen).run_test(size=(170, 24)) as pilot:
        await _wait_for_library_shell(screen, pilot)
        await screen._select_library_rail_row(LIBRARY_ROW_BROWSE_NOTES)
        await _wait_for_condition(
            pilot,
            lambda: (
                len(screen.query(".library-notes-row")) >= 20
                and screen.query_one("#library-notes-list").max_scroll_y >= 7
                and screen.query_one("#library-rail").max_scroll_y >= 2
                and not screen._library_pending_list_entry_focus
            ),
            message="Database Notes browse rows and scroll owners did not settle.",
        )
        # This used to press #library-notes-sort ("title") for a
        # deterministic row order. Since task-32172 the Sort value IS the
        # tree's ORDER BY, applied by the pager, so the settled order is
        # already deterministic at whatever Sort holds -- the receipt this
        # test is about does not depend on which order that is, and the
        # sort key itself is pinned at the end of the test.
        editor = None
        if entry in {
            "wide-editor-items",
            "wide-editor-clear-filter",
            "newer-items-scroll",
        }:
            list(screen.query(".library-notes-row"))[0].press()
            # Opening the note focuses its body after it mounts.
            await _wait_for_condition(
                pilot,
                lambda: (
                    screen._notes_state.editor_armed
                    and screen.focused
                    is screen.query_one("#library-note-body", TextArea)
                ),
                message="Database Notes editor did not complete its opening focus handoff.",
            )
            editor = screen.query_one("#library-note-body", TextArea)
            target = screen.query_one("#library-notes-filter", Input)
            if entry == "wide-editor-clear-filter":
                screen.set_focus(target)  # at once, as a click does
                target.value = "Browse note"
                await pilot.press("enter")
                await _wait_for_condition(
                    pilot,
                    lambda: (
                        bool(screen.query("#library-notes-filter-clear"))
                        and screen.query_one("#library-notes-list").max_scroll_y >= 7
                    ),
                    message="Filtered Database Items did not settle.",
                )
                target = screen.query_one("#library-notes-filter-clear", Button)
                editor = screen.query_one("#library-note-body", TextArea)
        else:
            target = list(screen.query(".library-notes-row"))[18]
        note_id = getattr(target, "note_id", None)
        placement_id = getattr(target, "placement_id", None)
        notes_list = screen.query_one("#library-notes-list")
        rail = screen.query_one("#library-rail")
        notes_list.scroll_to(y=7, animate=False, force=True, immediate=True)
        rail.scroll_to(y=2, animate=False, force=True, immediate=True)
        screen._mark_library_notes_user_interaction()
        screen.set_focus(target, scroll_visible=False)
        await pilot.pause()
        before_list_scroll = int(notes_list.scroll_y)
        before_rail_scroll = int(rail.scroll_y)
        assert screen.focused is target
        assert before_list_scroll == 7
        assert before_rail_scroll == 2
        if entry in {"compact-browse", "newer-filter"}:
            await pilot.resize_terminal(100, 30)

            def compact_browse_ready() -> bool:
                listing = screen.query_one("#library-notes-list")
                return (
                    screen._notes_state.compact
                    and getattr(screen.focused, "note_id", None) == note_id
                    and listing.max_scroll_y > 0
                    and listing.scroll_y
                    == min(before_list_scroll, listing.max_scroll_y)
                )

            await _wait_for_condition(
                pilot,
                compact_browse_ready,
                message="Database browse focus and scroll did not settle after resizing.",
            )

        source_button = screen.query_one("#library-notes-source-files", Button)
        if entry == "wide-browse" or editor is not None:
            # Give the control a settled focus turn before it is activated.
            assert await pilot.mouse_down(source_button)
            await pilot.pause()
            assert screen.focused is source_button
            assert screen._notes_state.source == "database"
        assert await pilot.click(source_button)
        await _wait_until(
            pilot,
            lambda: workspace.is_mounted,
            "Files workspace did not mount.",
        )
        browse_receipt = screen._notes_state.browse_return_receipt
        if editor is None:
            assert browse_receipt is not None
            assert browse_receipt.selected_note_id == note_id
            assert browse_receipt.scroll_offset == (0, before_list_scroll)
            assert browse_receipt.rail_scroll_offset == (0, before_rail_scroll)
        if entry in {"compact-browse", "newer-filter"}:
            await pilot.resize_terminal(170, 24)
            await _wait_until(
                pilot,
                lambda: not screen._notes_state.compact,
                "Notes did not return to the wide presentation.",
            )
            assert screen._notes_state.browse_return_receipt is browse_receipt
        if entry in {"newer-filter", "newer-items-scroll"}:
            controller_type = type(screen._notes_controller)
            restore = controller_type._restore_library_notes_settled_focus
            pending = []
            monkeypatch.setattr(
                controller_type,
                "_restore_library_notes_settled_focus",
                lambda *args: pending.append(args),
            )
        if entry == "newer-items-scroll":
            # The returning Items pane can take a wheel before Textual delivers
            # the filter's after-refresh focus sample.
            record_focus = controller_type._record_library_notes_focus_interaction
            pending_focus = []
            monkeypatch.setattr(
                controller_type,
                "_record_library_notes_focus_interaction",
                lambda *args: pending_focus.append(args),
            )
        assert await pilot.click("#library-notes-source-database")
        await _wait_for_condition(
            pilot,
            lambda: screen._notes_state.source == "database",
            message="Folder Files did not return to Database Notes.",
        )
        expected_list_scroll = before_list_scroll
        if entry == "newer-filter":
            await _wait_for_condition(
                pilot,
                lambda: bool(pending),
                message="Database return did not queue settled focus restoration.",
            )
            await pilot.press("/")
            filter_input = screen.query_one("#library-notes-filter", Input)
            assert screen.focused is filter_input
            expected_list_scroll = int(screen.query_one("#library-notes-list").scroll_y)
            for callback_args in pending:
                restore(*callback_args)
            await pilot.pause()
            assert screen.focused is filter_input
        elif entry == "newer-items-scroll":
            await _wait_for_condition(
                pilot,
                lambda: bool(pending),
                message="Database return did not queue settled Items restoration.",
            )
            owner = screen.query_one("#library-notes-list")
            await _wait_for_condition(
                pilot,
                lambda: owner.max_scroll_y > before_list_scroll,
                message="The visible Items pane was not laid out for wheel input.",
            )
            wheel_up = owner.scroll_y >= before_list_scroll
            wheel = events.MouseScrollUp if wheel_up else events.MouseScrollDown
            expected_list_scroll = int(
                max(0, owner.scroll_target_y - app.scroll_sensitivity_y)
                if wheel_up
                else min(
                    owner.max_scroll_y, owner.scroll_target_y + app.scroll_sensitivity_y
                )
            )
            assert expected_list_scroll != before_list_scroll
            owner.post_message(
                wheel(owner, 1, 1, 0, -1 if wheel_up else 1, 0, False, False, False)
            )
            await _wait_for_condition(
                pilot,
                lambda: owner.scroll_y == expected_list_scroll,
                message="The wheel did not scroll the visible Items pane beside the editor.",
            )
            for callback_args in pending_focus:
                record_focus(*callback_args)
            for callback_args in pending:
                restore(*callback_args)
            await pilot.pause()
        elif editor is None:
            await _wait_until(
                pilot,
                lambda: getattr(screen.focused, "note_id", None) == note_id,
                "Files return did not restore the prior Database note row.",
            )
            if placement_id:
                assert screen.focused.placement_id == placement_id
                assert browse_receipt.focus_role == "note-placement"
                assert browse_receipt.focus_semantic_id == placement_id
        else:
            await pilot.pause()
            assert screen.query_one("#library-note-body", TextArea) is editor
            assert screen.focused is screen.query_one(f"#{target.id}")

        await pilot.pause()
        assert (
            int(screen.query_one("#library-notes-list").scroll_y)
            == expected_list_scroll
        )
        assert int(screen.query_one("#library-rail").scroll_y) == before_rail_scroll
        assert screen.query_one("#library-rail").display is True
        # The untouched default. `sort == "title"` used to be pinned here
        # off the Sort press dropped above; this is the same receipt
        # assertion at the same cost -- the Files round trip must not
        # scramble the sort key (task-32175, review round 1, finding 6).
        assert screen._notes_state.sort == "newest"
        if entry == "wide-editor-items":
            assert await pilot.click("#library-notes-source-files")
            await _wait_until(
                pilot,
                lambda: workspace.display and screen._notes_state.source == "files",
                "Retained Folder Files did not take source ownership.",
            )
            assert await pilot.click("#library-notes-source-database")
            await _wait_for_condition(
                pilot,
                lambda: (
                    screen.focused is screen.query_one("#library-notes-filter", Input)
                    and screen.query_one("#library-notes-list").scroll_y
                    == before_list_scroll
                ),
                message="Retained return lost the Items filter or its scroll offset.",
            )
            assert screen.query_one("#library-note-body", TextArea) is editor
            assert screen.focused is screen.query_one("#library-notes-filter", Input)
            assert (
                screen.query_one("#library-notes-list").scroll_y == before_list_scroll
            )

    await workspace.shutdown()


@pytest.mark.asyncio
async def test_database_source_return_restores_exact_duplicate_placement() -> None:
    from Tests.UI.test_library_notes_folder_navigator import _TreeCapableNotesService

    app = _build_test_app()
    notes = _two_notes()
    _seed_conversations(app, _two_conversations(), notes=notes)
    app.notes_scope_service = _TreeCapableNotesService(notes)
    workspace = LibraryFileNotesWorkspace(root=None)
    screen = LibraryScreen(app, file_notes_workspace_factory=lambda: workspace)
    async with LibraryHarness(app, screen=screen).run_test(size=(170, 40)) as pilot:
        await _wait_for_library_shell(screen, pilot)
        await screen._select_library_rail_row(LIBRARY_ROW_BROWSE_NOTES)
        for folder_id in ("ideas", "reading"):
            await _wait_for_condition(
                pilot,
                lambda folder_id=folder_id: any(
                    row.folder_id == folder_id
                    for row in screen.query(".library-notes-folder-row")
                ),
                message=f"Database folder {folder_id} did not mount.",
            )
            next(
                row
                for row in screen.query(".library-notes-folder-row")
                if row.folder_id == folder_id
            ).press()
            await _wait_for_condition(
                pilot,
                lambda folder_id=folder_id: any(
                    row.folder_id == folder_id
                    for row in screen.query(".library-notes-row")
                ),
                message=f"Database folder {folder_id} did not load its note.",
            )
        # The entry-focus arm can still restore the first row during a repaint.
        await _wait_for_condition(
            pilot,
            lambda: (
                sum(row.note_id == "n-1" for row in screen.query(".library-notes-row"))
                == 2
                and not screen._library_pending_list_entry_focus
            ),
            message="Both placements of the same note did not mount.",
        )
        # Opening Notes temporarily owns entry focus while its rows mount.
        # Switch sources only after an independent focus change can take effect.
        await _wait_for_condition(
            pilot,
            lambda: not screen._library_pending_list_entry_focus,
            message="Initial Database list focus did not settle.",
        )
        first, second = [
            row for row in screen.query(".library-notes-row") if row.note_id == "n-1"
        ]
        assert first.placement_id != second.placement_id
        selected = screen._notes_state.tree_selected_placement_id
        assert selected != second.placement_id
        second.focus()
        await pilot.pause()
        assert screen.focused is second
        assert await pilot.click("#library-notes-source-files")
        await _wait_until(pilot, lambda: workspace.is_mounted, "Files did not mount.")
        assert await pilot.click("#library-notes-source-database")
        await _wait_for_condition(
            pilot,
            lambda: (
                getattr(screen.focused, "placement_id", None) == second.placement_id
            ),
            message="Database returned to the wrong placement of the note.",
        )
        assert screen._notes_state.tree_selected_placement_id == selected

    await workspace.shutdown()


@pytest.mark.parametrize("focus_after_handoff", ("editor", "items", "files"))
@pytest.mark.asyncio
async def test_database_source_return_completes_hidden_note_load(
    monkeypatch: pytest.MonkeyPatch,
    focus_after_handoff: str,
) -> None:
    app = _build_test_app()
    _seed_conversations(app, _two_conversations(), notes=_two_notes()[:1])
    workspace = LibraryFileNotesWorkspace(root=None)
    screen = LibraryScreen(app, file_notes_workspace_factory=lambda: workspace)
    started = threading.Event()
    release = threading.Event()
    detail_calls = 0

    def note_detail(**_kwargs):
        nonlocal detail_calls
        detail_calls += 1
        started.set()
        assert release.wait(timeout=5)
        return {"id": "n-1", "title": "Loaded while hidden", "content": "Exact note"}

    monkeypatch.setattr(app.notes_scope_service, "get_note_detail", note_detail)
    async with LibraryHarness(app, screen=screen).run_test(size=(170, 32)) as pilot:
        await _wait_for_library_shell(screen, pilot)
        await screen._select_library_rail_row(LIBRARY_ROW_BROWSE_NOTES)
        row = await _wait_for_selector(screen, pilot, ".library-notes-row")
        try:
            row.press()
            await _wait_until(pilot, started.is_set, "Database detail did not start.")
            screen.query_one("#library-notes-source-files", Button).press()
            await _wait_for_condition(
                pilot,
                lambda: screen._notes_state.source == "files",
                message="Folder Files did not take source ownership.",
            )
        finally:
            release.set()
        await _wait_for_condition(
            pilot,
            lambda: (
                workspace.is_mounted
                and not any(
                    worker.group == "library_note_detail" and not worker.is_finished
                    for worker in screen.workers
                )
            ),
            message="The hidden Database detail did not finish.",
        )
        assert screen._notes_state.source == "files"
        assert screen._library_note_session.snapshot is not None
        assert not screen.query("#library-note-body")

        pending = []
        if focus_after_handoff != "editor":
            project = screen._project_library_note_entry_result

            async def hold_focus(*, entry_origin, then=None):
                return await project(
                    entry_origin=entry_origin,
                    then=(lambda: pending.append(then)) if then else None,
                )

            monkeypatch.setattr(
                screen, "_project_library_note_entry_result", hold_focus
            )
        assert await pilot.click("#library-notes-source-database")
        await _wait_for_condition(
            pilot,
            lambda: bool(screen.query("#library-note-body")),
            message="Database return left the note on the loading surface.",
        )
        assert screen._notes_state.selected_note_id == "n-1"
        assert screen.query_one("#library-note-body", TextArea).text == "Exact note"
        assert detail_calls == 1
        if focus_after_handoff != "editor":
            await _wait_for_condition(
                pilot,
                lambda: bool(pending),
                message="The resumed editor did not queue focus.",
            )
            selector = (
                "#library-notes-filter"
                if focus_after_handoff == "items"
                else "#library-notes-source-files"
            )
            assert await pilot.click(selector)
            await _wait_for_condition(
                pilot,
                lambda: (
                    screen.focused is not None
                    and (
                        screen.focused.id == "library-notes-filter"
                        if focus_after_handoff == "items"
                        else workspace in screen.focused.ancestors
                    )
                ),
                message="The newer focus did not settle before releasing the editor.",
            )
            focused = screen.focused
            pending.pop(0)()
            await pilot.pause()
            assert screen.focused is focused

    await workspace.shutdown()


@pytest.mark.parametrize(
    ("save_state", "save_copy"),
    (("error", "Save failed"), ("conflict", "Conflict")),
)
@pytest.mark.parametrize(
    ("push_phase", "push_copy", "git_count"),
    (("idle", "", 0), ("needs_attention", "Push attention", 1)),
)
@pytest.mark.asyncio
async def test_path_transition_authority_names_file_operation_and_settles(
    tmp_path: Path,
    save_state: str,
    save_copy: str,
    push_phase: str,
    push_copy: str,
    git_count: int,
) -> None:
    root = tmp_path / "Research notes with a very long private directory name"
    root.mkdir()
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(root=root, replica=replica, poll_interval=10)

    async with _CssTrueWorkspaceHarness(workspace).run_test(size=(60, 20)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        workspace._set_save_state(save_state, "a long private filesystem detail")
        workspace._push_phase = push_phase

        with workspace._hold_path_transition() as transition:
            assert transition is not None
            workspace._render_session_git_label(git_count)
            await pilot.pause()
            authority = workspace.query_one("#file-notes-authority", Static)
            authority_copy = _static_text(workspace, "#file-notes-authority")
            painted = _painted_text_in_region(pilot.app, authority.region)
            content = _static_text(workspace, "#file-notes-save-status")
            assert authority.region.height <= 2
            assert len(authority_copy.splitlines()) == 1
            assert all(
                cell_len(row) <= authority.region.width
                for row in authority_copy.splitlines()
            )
            assert "Folder:" in painted
            assert "File operation" in painted
            assert save_copy in content
            assert "Changing folder" not in painted
            assert "Git" not in painted

        await pilot.pause()
        authority = _static_text(workspace, "#file-notes-authority")
        assert "File operation" not in authority
        assert save_copy in _static_text(workspace, "#file-notes-save-status")

    replica.close()


@pytest.mark.parametrize(
    ("push_phase", "push_copy"),
    (("idle", ""), ("needs_attention", "Outcome uncertain")),
)
@pytest.mark.asyncio
async def test_saved_authority_with_session_git_paints_at_60x20(
    tmp_path: Path,
    push_phase: str,
    push_copy: str,
) -> None:
    root = tmp_path / "Research notes with a very long private directory name"
    root.mkdir()
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(root=root, replica=replica, poll_interval=10)

    async with _CssTrueWorkspaceHarness(workspace).run_test(size=(60, 20)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        workspace._set_save_state("saved")
        workspace._push_phase = push_phase
        workspace._render_session_git_label(1)
        await pilot.pause()

        authority = workspace.query_one("#file-notes-authority", Static)
        authority_copy = _static_text(workspace, "#file-notes-authority")
        painted = _painted_text_in_region(pilot.app, authority.region)
        assert authority.region.height <= 2
        assert len(authority_copy.splitlines()) == 1
        assert all(
            cell_len(row) <= authority.region.width
            for row in authority_copy.splitlines()
        )
        assert "Folder files" in painted
        assert "Folder:" in painted
        # task-32621 AC#1: no file is open here, so the content channel no longer asserts a save for a file that does not exist. The Git channel is still this test's subject.
        assert "No file open." in _static_text(workspace, "#file-notes-save-status")
        if push_copy:
            assert push_copy in painted
            assert "1 session change" not in painted
        else:
            assert "1 session change" in painted
            assert "Git" not in painted

    replica.close()


@pytest.mark.asyncio
async def test_root_transition_retains_and_freezes_old_document_until_scan_finishes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    old_root = tmp_path / "old"
    old_root.mkdir()
    (old_root / "old.md").write_text("old body", encoding="utf-8")
    new_root = tmp_path / "new"
    new_root.mkdir()
    (new_root / "new.md").write_text("new body", encoding="utf-8")
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(
        root=old_root,
        replica=replica,
        autosave_delay=10,
        poll_interval=10,
    )
    original_scan = FileNotesService.scan
    scan_started = threading.Event()
    release_scan = threading.Event()

    def delayed_scan(service, **kwargs):
        if service.root == new_root.resolve():
            scan_started.set()
            release_scan.wait(5)
        return original_scan(service, **kwargs)

    monkeypatch.setattr(FileNotesService, "scan", delayed_scan)
    async with _WorkspaceHarness(workspace).run_test(size=(110, 36)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        assert await workspace.open_path("old.md")
        editor = workspace.query_one("#file-notes-editor", TextArea)
        _replace_editor_text(editor, "saved before root change")
        await _wait_until(
            pilot,
            lambda: workspace.save_state == "dirty",
            "root-change draft did not become dirty",
        )
        transition = asyncio.create_task(workspace.set_root(new_root, persist=False))
        await _wait_until(
            pilot,
            scan_started.is_set,
            "candidate root scan did not start",
        )
        assert workspace.root == old_root.resolve()
        assert workspace.current_path == "old.md"
        assert editor.text == "saved before root change"
        assert editor.read_only
        assert workspace.query_one("#file-notes-new", Button).disabled
        assert workspace.query_one("#file-notes-search", Input).disabled
        authority = _static_text(workspace, "#file-notes-authority")
        assert "Changing folder" in authority
        assert "Folder: old" in authority
        assert (old_root / "old.md").read_text(encoding="utf-8") == (
            "saved before root change"
        )

        release_scan.set()
        assert await transition
        assert workspace.root == new_root.resolve()
        assert workspace.current_path == ""
        assert editor.text == ""
        assert "new.md" in workspace.entries
    release_scan.set()
    replica.close()


@pytest.mark.asyncio
async def test_root_transition_rebinds_after_owned_replica_reopens(
    tmp_path: Path,
) -> None:
    old_root = tmp_path / "old"
    new_root = tmp_path / "new"
    old_root.mkdir()
    new_root.mkdir()
    workspace = LibraryFileNotesWorkspace(
        root=old_root,
        replica_path=tmp_path / "owned.sqlite",
        poll_interval=10,
    )

    async with _WorkspaceHarness(workspace).run_test() as pilot:
        await _wait_until(
            pilot,
            lambda: workspace.initialized,
            "initial scan did not finish",
        )
        old_service = workspace._service
        assert old_service is not None
        old_service.close()
        workspace._replica = None
        workspace._service = None

        assert await workspace.set_root(new_root, persist=False)
        service = workspace._service
        assert service is not None
        assert service.create_file("new.md", "new").status == "ok"
        workspace._refresh_session_changes()
        assert (
            _static_text(workspace, "#file-notes-session-changes")
            == "Review session changes (1)"
        )

    await workspace.shutdown()


@pytest.mark.asyncio
async def test_delayed_old_workspace_cannot_replace_current_workspace_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    old_root = (tmp_path / "old").resolve()
    new_root = (tmp_path / "new").resolve()
    old_root.mkdir()
    new_root.mkdir()
    owner = FileNotesSessionOwner()
    old_replica = FileNotesReplica(":memory:")
    new_replica = FileNotesReplica(":memory:")
    old_canonical_started = threading.Event()
    release_old_canonical = threading.Event()
    real_canonical_root = LibraryFileNotesWorkspace._canonical_root

    def delayed_canonical_root(value: object) -> Path | None:
        canonical = real_canonical_root(value)
        if canonical == old_root and not old_canonical_started.is_set():
            old_canonical_started.set()
            assert release_old_canonical.wait(timeout=5)
        return canonical

    monkeypatch.setattr(
        LibraryFileNotesWorkspace,
        "_canonical_root",
        staticmethod(delayed_canonical_root),
    )
    old_workspace = LibraryFileNotesWorkspace(
        root=old_root,
        replica=old_replica,
        session_owner=owner,
        poll_interval=10,
    )
    new_workspace = LibraryFileNotesWorkspace(
        root=new_root,
        replica=new_replica,
        session_owner=owner,
        poll_interval=10,
    )
    old_workspace._active = True
    old_initialization = asyncio.create_task(old_workspace._initialize())

    try:
        assert await asyncio.to_thread(old_canonical_started.wait, 1)
        async with _WorkspaceHarness(new_workspace).run_test() as pilot:
            await _wait_until(
                pilot,
                lambda: new_workspace.initialized,
                "current workspace did not initialize",
            )
            current_service = new_workspace._service
            current_binding = new_workspace._session_binding
            assert current_service is not None
            assert current_binding is not None
            assert current_service.create_file("before.md", "before").status == "ok"

            release_old_canonical.set()
            await old_initialization

            assert current_service.create_file("after.md", "after").status == "ok"
            assert [
                item.change.relative_path
                for item in owner.snapshot(current_binding).changes
            ] == ["before.md", "after.md"]
            assert current_service.session_changes == tuple(
                item.change for item in owner.snapshot(current_binding).changes
            )
    finally:
        release_old_canonical.set()
        if not old_initialization.done():
            await old_initialization
        old_workspace._active = False
        await old_workspace.shutdown()
        await new_workspace.shutdown()
        owner.shutdown()
        old_replica.close()
        new_replica.close()


@pytest.mark.asyncio
async def test_overlapping_root_persistence_only_winner_updates_config_and_owner(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    old_root = (tmp_path / "old").resolve()
    slow_root = (tmp_path / "slow").resolve()
    winner_root = (tmp_path / "winner").resolve()
    old_root.mkdir()
    slow_root.mkdir()
    winner_root.mkdir()
    owner = FileNotesSessionOwner()
    slow_replica = FileNotesReplica(":memory:")
    winner_replica = FileNotesReplica(":memory:")
    slow_workspace = LibraryFileNotesWorkspace(
        root=old_root,
        replica=slow_replica,
        session_owner=owner,
        poll_interval=10,
    )
    winner_workspace = LibraryFileNotesWorkspace(
        root=old_root,
        replica=winner_replica,
        session_owner=owner,
        poll_interval=10,
    )
    slow_scan_started = threading.Event()
    release_slow_scan = threading.Event()
    real_scan = FileNotesService.scan
    persisted_roots: list[str] = []

    def delayed_scan(service: FileNotesService, **kwargs):
        if service.root == slow_root:
            slow_scan_started.set()
            assert release_slow_scan.wait(timeout=5)
        return real_scan(service, **kwargs)

    def persist_mutation(
        section_values: dict[str, dict[str, str]],
    ) -> ConfigMutationResult:
        persisted_roots.append(section_values["file_notes"]["root"])
        return ConfigMutationResult(True, True, None)

    monkeypatch.setattr(FileNotesService, "scan", delayed_scan)
    monkeypatch.setattr(
        workspace_module,
        "apply_settings_mutation_to_cli_config",
        persist_mutation,
        raising=False,
    )
    slow_transition: asyncio.Task[bool] | None = None
    try:
        async with _TwoWorkspaceHarness(
            slow_workspace,
            winner_workspace,
        ).run_test() as pilot:
            await _wait_until(
                pilot,
                lambda: slow_workspace.initialized and winner_workspace.initialized,
                "shared-root workspaces did not initialize",
            )
            old_service = slow_workspace._service
            old_binding = slow_workspace._session_binding
            assert old_service is not None
            assert old_binding is not None
            assert winner_workspace._session_binding == old_binding

            slow_transition = asyncio.create_task(slow_workspace.set_root(slow_root))
            await _wait_until(
                pilot,
                slow_scan_started.is_set,
                "slow candidate scan did not start",
            )
            assert await winner_workspace.set_root(winner_root)
            winner_binding = winner_workspace._session_binding
            assert winner_binding is not None

            release_slow_scan.set()
            assert not await slow_transition

            assert persisted_roots == [str(winner_root)]
            assert owner.current_binding() == winner_binding
            assert winner_workspace.root == winner_root
            assert slow_workspace.root == old_root
            assert slow_workspace._service is old_service
            assert slow_workspace._session_binding == old_binding
    finally:
        release_slow_scan.set()
        if slow_transition is not None and not slow_transition.done():
            await slow_transition
        await slow_workspace.shutdown()
        await winner_workspace.shutdown()
        owner.shutdown()
        slow_replica.close()
        winner_replica.close()


@pytest.mark.parametrize("selection_timing", ("during", "after"))
@pytest.mark.asyncio
async def test_fresh_shared_workspace_follows_committed_owner_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    selection_timing: str,
) -> None:
    old_root = (tmp_path / "old").resolve()
    winner_root = (tmp_path / "winner").resolve()
    old_root.mkdir()
    winner_root.mkdir()
    (winner_root / "winner.md").write_text("winner", encoding="utf-8")
    owner = FileNotesSessionOwner()
    winner_replica = FileNotesReplica(":memory:")
    fresh_replica = FileNotesReplica(":memory:")
    winner = LibraryFileNotesWorkspace(
        root=old_root,
        replica=winner_replica,
        session_owner=owner,
        poll_interval=10,
    )
    persisted_root = [str(old_root)]
    persistence_started = threading.Event()
    release_persistence = threading.Event()
    config_read = threading.Event()
    allow_config_return = threading.Event()
    event_loop = asyncio.get_running_loop()
    fresh: LibraryFileNotesWorkspace | None = None

    def get_setting(
        section: str,
        key: str | None = None,
        default: object = None,
    ) -> object:
        if (section, key) == ("file_notes", "root"):
            configured = persisted_root[0]
            config_read.set()
            if selection_timing == "after":
                assert allow_config_return.wait(timeout=5)
            return configured
        return default

    def persist(
        section_values: dict[str, dict[str, str]],
    ) -> ConfigMutationResult:
        persistence_started.set()
        assert release_persistence.wait(timeout=5)
        persisted_root[0] = section_values["file_notes"]["root"]
        return ConfigMutationResult(True, True, None)

    monkeypatch.setattr(workspace_module, "get_cli_setting", get_setting)
    monkeypatch.setattr(
        workspace_module,
        "apply_settings_mutation_to_cli_config",
        persist,
        raising=False,
    )
    heartbeat_thread, heartbeat_checked, heartbeat_while_waiting = (
        _event_loop_heartbeat(
            event_loop,
            config_read,
            release_persistence,
            allow_config_return,
        )
    )
    transition: asyncio.Task[bool] | None = None
    heartbeat_started = False
    try:
        harness = _DynamicWorkspaceHarness(winner)
        async with harness.run_test() as pilot:
            await _wait_until(
                pilot,
                lambda: winner.initialized,
                "winner workspace did not initialize",
            )
            old_binding = owner.current_binding()
            assert old_binding is not None
            fresh = LibraryFileNotesWorkspace(
                replica=fresh_replica,
                session_owner=owner,
                poll_interval=10,
            )
            assert fresh._initial_session_binding == old_binding
            transition = asyncio.create_task(winner.set_root(winner_root))
            await _wait_until(
                pilot,
                persistence_started.is_set,
                "winner persistence did not start",
            )

            heartbeat_thread.start()
            heartbeat_started = True
            await harness.query_one(
                "#dynamic-workspace-host",
                Vertical,
            ).mount(fresh)
            await _wait_until(
                pilot,
                config_read.is_set,
                "fresh workspace did not read configured root",
            )
            if selection_timing == "during":
                await pilot.pause()
                assert not fresh.initialized
            release_persistence.set()
            assert await transition
            allow_config_return.set()
            await _wait_until(
                pilot,
                heartbeat_checked.is_set,
                "event-loop heartbeat was not checked",
            )
            assert heartbeat_while_waiting == [True]
            await _wait_until(
                pilot,
                lambda: fresh.initialized and fresh._service is not None,
                "fresh workspace did not initialize after root commit",
            )

            binding = owner.current_binding()
            assert binding is not None
            assert fresh.root == winner_root
            assert fresh._session_binding == binding
            assert fresh._service is not None
            assert fresh._service.root == winner_root
            assert set(fresh.entries) == {"winner.md"}
    finally:
        release_persistence.set()
        allow_config_return.set()
        if transition is not None and not transition.done():
            assert await transition
        if heartbeat_started:
            heartbeat_thread.join(timeout=1)
        await winner.shutdown()
        if fresh is not None:
            await fresh.shutdown()
        owner.shutdown()
        winner_replica.close()
        fresh_replica.close()


@pytest.mark.asyncio
async def test_bound_injected_owner_overrides_unrelated_explicit_seed(
    tmp_path: Path,
) -> None:
    owner_root = (tmp_path / "owner").resolve()
    unrelated_root = (tmp_path / "unrelated").resolve()
    owner_root.mkdir()
    unrelated_root.mkdir()
    (owner_root / "owner.md").write_text("owner", encoding="utf-8")
    owner = FileNotesSessionOwner()
    binding = owner.select_root(owner_root)
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(
        root=unrelated_root,
        replica=replica,
        session_owner=owner,
        poll_interval=10,
    )
    try:
        async with _WorkspaceHarness(workspace).run_test() as pilot:
            await _wait_until(
                pilot,
                lambda: workspace.initialized and workspace._service is not None,
                "bound-owner workspace did not initialize",
            )
            assert owner.current_binding() == binding
            assert workspace.root == owner_root
            assert workspace._session_binding == binding
            assert set(workspace.entries) == {"owner.md"}
    finally:
        await workspace.shutdown()
        owner.shutdown()
        replica.close()


@pytest.mark.asyncio
async def test_failed_root_persistence_keeps_old_owner_log_and_service(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    old_root, new_root, owner, replica, workspace = _root_transition_workspace(tmp_path)

    def fail_persistence(*_args: object, **_kwargs: object) -> None:
        raise OSError("forced persistence failure")

    monkeypatch.setattr(
        workspace_module,
        "apply_settings_mutation_to_cli_config",
        fail_persistence,
        raising=False,
    )
    async with _WorkspaceHarness(workspace).run_test() as pilot:
        await _wait_until(
            pilot,
            lambda: workspace.initialized,
            "old workspace did not initialize",
        )
        old_service = workspace._service
        old_binding = workspace._session_binding
        assert old_service is not None
        assert old_binding is not None
        assert old_service.create_file("before.md", "before").status == "ok"

        with pytest.raises(OSError, match="forced persistence failure"):
            await workspace.set_root(new_root)

        assert workspace.root == old_root.resolve()
        assert workspace._service is old_service
        assert workspace._session_binding == old_binding
        assert old_service.create_file("after.md", "after").status == "ok"
        assert [
            item.change.relative_path for item in owner.snapshot(old_binding).changes
        ] == ["before.md", "after.md"]

    await workspace.shutdown()
    owner.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_before_replace_root_failure_keeps_old_owner_log_and_service(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    old_root, new_root, owner, replica, workspace = _root_transition_workspace(tmp_path)

    monkeypatch.setattr(
        workspace_module,
        "apply_settings_mutation_to_cli_config",
        lambda *_args, **_kwargs: ConfigMutationResult(
            False,
            False,
            "before_replace",
        ),
        raising=False,
    )
    async with _WorkspaceHarness(workspace).run_test() as pilot:
        await _wait_until(
            pilot,
            lambda: workspace.initialized,
            "old workspace did not initialize",
        )
        old_service = workspace._service
        old_binding = workspace._session_binding
        assert old_service is not None
        assert old_binding is not None
        assert old_service.create_file("before.md", "before").status == "ok"

        assert not await workspace.set_root(new_root)

        assert workspace.root == old_root.resolve()
        assert workspace._service is old_service
        assert workspace._session_binding == old_binding
        assert old_service.create_file("after.md", "after").status == "ok"
        assert [
            item.change.relative_path for item in owner.snapshot(old_binding).changes
        ] == ["before.md", "after.md"]

    await workspace.shutdown()
    owner.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_cache_reload_failure_adopts_persisted_root_with_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    old_root, new_root, owner, replica, workspace = _root_transition_workspace(tmp_path)

    monkeypatch.setattr(
        workspace_module,
        "apply_settings_mutation_to_cli_config",
        lambda *_args, **_kwargs: ConfigMutationResult(
            True,
            False,
            "cache_reload",
        ),
        raising=False,
    )
    async with _WorkspaceHarness(workspace).run_test() as pilot:
        await _wait_until(
            pilot,
            lambda: workspace.initialized,
            "old workspace did not initialize",
        )
        old_service = workspace._service
        old_binding = workspace._session_binding
        assert old_service is not None
        assert old_binding is not None
        assert old_service.create_file("before.md", "before").status == "ok"

        assert await workspace.set_root(new_root)

        new_binding = workspace._session_binding
        assert new_binding is not None
        assert new_binding != old_binding
        assert workspace.root == new_root.resolve()
        assert workspace._service is not old_service
        assert owner.current_binding() == new_binding
        assert "cache reload" in workspace._runtime_warning.lower()

        monkeypatch.setattr(
            workspace_module,
            "apply_settings_mutation_to_cli_config",
            lambda *_args, **_kwargs: ConfigMutationResult(True, True, None),
            raising=False,
        )
        assert await workspace.set_root(old_root)
        assert workspace._runtime_warning == ""

    await workspace.shutdown()
    owner.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_cancelled_root_persistence_settles_and_adopts_written_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    old_root, new_root, owner, replica, workspace = _root_transition_workspace(tmp_path)
    (old_root / "open.md").write_text("old root", encoding="utf-8")
    (old_root / "deleted.md").write_text("old tombstone", encoding="utf-8")
    (new_root / "new.md").write_text("new root", encoding="utf-8")
    persistence_started = threading.Event()
    release_persistence = threading.Event()
    persistence_finished = threading.Event()
    persisted_roots: list[str] = []
    event_loop = asyncio.get_running_loop()

    def persist(
        section_values: dict[str, dict[str, str]],
    ) -> ConfigMutationResult:
        persistence_started.set()
        assert release_persistence.wait(timeout=5)
        persisted_roots.append(section_values["file_notes"]["root"])
        persistence_finished.set()
        return ConfigMutationResult(True, True, None)

    monkeypatch.setattr(
        workspace_module,
        "apply_settings_mutation_to_cli_config",
        persist,
        raising=False,
    )
    heartbeat_thread, heartbeat_checked, heartbeat_during_persistence = (
        _event_loop_heartbeat(
            event_loop,
            persistence_started,
            release_persistence,
        )
    )
    transition: asyncio.Task[bool] | None = None
    try:
        async with _WorkspaceHarness(workspace).run_test() as pilot:
            await _wait_until(
                pilot,
                lambda: workspace.initialized,
                "old workspace did not initialize",
            )
            old_service = workspace._service
            assert old_service is not None
            assert old_service.delete_file("deleted.md").status == "ok"
            assert await workspace.refresh_files()
            assert set(workspace.entries) == {"open.md"}
            assert workspace._deleted_paths == ("deleted.md",)
            assert await workspace.open_path("open.md")
            assert workspace.current_document is not None

            heartbeat_thread.start()
            transition = asyncio.create_task(workspace.set_root(new_root))
            await _wait_until(
                pilot,
                heartbeat_checked.is_set,
                "event-loop heartbeat was not checked",
            )
            assert heartbeat_during_persistence == [True]

            transition.cancel()
            await pilot.pause()
            assert not transition.done()
            assert not persistence_finished.is_set()

            release_persistence.set()
            with pytest.raises(asyncio.CancelledError):
                await transition

            binding = workspace._session_binding
            assert persistence_finished.is_set()
            assert persisted_roots == [str(new_root.resolve())]
            assert binding is not None
            assert workspace.root == new_root.resolve()
            assert workspace._service is not None
            assert workspace._service.root == new_root.resolve()
            assert owner.current_binding() == binding
            assert workspace.current_document is None
            assert workspace.current_path == ""
            assert set(workspace.entries) == {"new.md"}
            assert workspace._deleted_paths == ()
            assert workspace._root_offline is False
            tree_labels = _tree_labels(workspace.query_one("#file-notes-tree", Tree))
            assert "new.md" in tree_labels
            assert "open.md" not in tree_labels
            assert "deleted.md" not in tree_labels
    finally:
        release_persistence.set()
        if transition is not None and not transition.done():
            transition.cancel()
            with pytest.raises(asyncio.CancelledError):
                await transition
        heartbeat_thread.join(timeout=1)
        await workspace.shutdown()
        owner.shutdown()
        replica.close()


@pytest.mark.asyncio
async def test_injected_owner_shutdown_waits_for_root_commit_before_replica_close(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    old_root = (tmp_path / "old").resolve()
    new_root = (tmp_path / "new").resolve()
    old_root.mkdir()
    new_root.mkdir()
    (new_root / "new.md").write_text("new root", encoding="utf-8")
    owner = FileNotesSessionOwner()
    workspace = LibraryFileNotesWorkspace(
        root=old_root,
        replica_path=tmp_path / "owned.sqlite",
        session_owner=owner,
        poll_interval=10,
    )
    persistence_started = threading.Event()
    release_persistence = threading.Event()
    persistence_finished = threading.Event()
    owner_wait_entered = threading.Event()
    replica_closed = threading.Event()
    close_observations: list[tuple[bool, Path | None, object]] = []
    owned_replica: FileNotesReplica | None = None
    real_wait = FileNotesSessionOwner.wait_for_root_commit
    real_close = FileNotesReplica.close

    def persist(
        _section_values: dict[str, dict[str, str]],
    ) -> ConfigMutationResult:
        persistence_started.set()
        assert release_persistence.wait(timeout=5)
        persistence_finished.set()
        return ConfigMutationResult(True, True, None)

    def observed_wait(session_owner: FileNotesSessionOwner) -> None:
        if session_owner is owner:
            owner_wait_entered.set()
        real_wait(session_owner)

    def observed_close(replica: FileNotesReplica) -> None:
        if replica is owned_replica:
            service = workspace._service
            close_observations.append(
                (
                    persistence_finished.is_set(),
                    None if service is None else service.root,
                    owner.current_binding(),
                )
            )
            replica_closed.set()
        real_close(replica)

    monkeypatch.setattr(
        workspace_module,
        "apply_settings_mutation_to_cli_config",
        persist,
        raising=False,
    )
    monkeypatch.setattr(
        FileNotesSessionOwner,
        "wait_for_root_commit",
        observed_wait,
    )
    monkeypatch.setattr(FileNotesReplica, "close", observed_close)
    transition: asyncio.Task[bool] | None = None
    shutdown_task: asyncio.Task[None] | None = None
    try:
        async with _WorkspaceHarness(workspace).run_test() as pilot:
            await _wait_until(
                pilot,
                lambda: workspace.initialized,
                "owned-replica workspace did not initialize",
            )
            owned_replica = workspace._replica
            assert owned_replica is not None

            transition = asyncio.create_task(workspace.set_root(new_root))
            await _wait_until(
                pilot,
                persistence_started.is_set,
                "root persistence did not start",
            )
            shutdown_task = asyncio.create_task(workspace.shutdown())
            await _wait_until(
                pilot,
                lambda: owner_wait_entered.is_set() or replica_closed.is_set(),
                "shutdown neither waited nor closed the replica",
            )

            transition.cancel()
            await pilot.pause()
            assert not transition.done()
            assert owner_wait_entered.is_set()
            assert not replica_closed.is_set()
            assert not shutdown_task.done()
            assert workspace._replica is owned_replica

            release_persistence.set()
            with pytest.raises(asyncio.CancelledError):
                await transition
            await shutdown_task

            binding = owner.current_binding()
            assert persistence_finished.is_set()
            assert replica_closed.is_set()
            assert close_observations == [(True, new_root, binding)]
            assert binding is not None
            assert binding.root_key == str(new_root)
            assert workspace._replica is None
            assert workspace._service is None
            await pilot.pause()
            assert workspace._replica is None
            assert workspace._service is None

            status = owner.try_acquire_status(binding)
            assert status is not None
            status.release()
    finally:
        release_persistence.set()
        if transition is not None and not transition.done():
            transition.cancel()
            with pytest.raises(asyncio.CancelledError):
                await transition
        if shutdown_task is not None and not shutdown_task.done():
            await shutdown_task
        await workspace.shutdown()
        owner.shutdown()


@pytest.mark.asyncio
async def test_stale_candidate_scan_keeps_old_owner_log_and_service(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    old_root = tmp_path / "old"
    new_root = tmp_path / "new"
    old_root.mkdir()
    new_root.mkdir()
    owner = FileNotesSessionOwner()
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(
        root=old_root,
        replica=replica,
        session_owner=owner,
        poll_interval=10,
    )
    candidate_scan_started = threading.Event()
    release_candidate_scan = threading.Event()
    real_scan = FileNotesService.scan

    def delayed_candidate_scan(service: FileNotesService, **kwargs):
        if service.root == new_root.resolve():
            candidate_scan_started.set()
            assert release_candidate_scan.wait(timeout=5)
        return real_scan(service, **kwargs)

    monkeypatch.setattr(FileNotesService, "scan", delayed_candidate_scan)
    async with _WorkspaceHarness(workspace).run_test() as pilot:
        await _wait_until(
            pilot,
            lambda: workspace.initialized,
            "old workspace did not initialize",
        )
        old_service = workspace._service
        old_binding = workspace._session_binding
        assert old_service is not None
        assert old_binding is not None
        assert old_service.create_file("before.md", "before").status == "ok"

        transition = asyncio.create_task(workspace.set_root(new_root, persist=False))
        await _wait_until(
            pilot,
            candidate_scan_started.is_set,
            "candidate scan did not start",
        )
        workspace.on_unmount()
        release_candidate_scan.set()
        assert not await transition

        assert workspace.root == old_root.resolve()
        assert workspace._service is old_service
        assert workspace._session_binding == old_binding
        assert old_service.create_file("after.md", "after").status == "ok"
        assert [
            item.change.relative_path for item in owner.snapshot(old_binding).changes
        ] == ["before.md", "after.md"]

    release_candidate_scan.set()
    await workspace.shutdown()
    owner.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_tree_search_open_dirty_and_autosave_keep_one_editor(
    tmp_path: Path,
) -> None:
    root = tmp_path / "notes"
    (root / "folder").mkdir(parents=True)
    (root / "folder" / "alpha.md").write_text(
        "needle in this body\n",
        encoding="utf-8",
    )
    (root / "beta.txt").write_text("other body", encoding="utf-8")
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica=replica,
        autosave_delay=0.08,
        poll_interval=10,
    )

    async with _WorkspaceHarness(workspace).run_test(size=(110, 36)) as pilot:
        await _wait_until(
            pilot,
            lambda: workspace.initialized and len(workspace.entries) == 2,
            "initial tree did not load",
        )
        tree = workspace.query_one("#file-notes-tree", Tree)
        assert {"folder", "beta.txt"}.issubset(_tree_labels(tree))
        folder = next(
            node
            for node in tree.root.children
            if getattr(node.label, "plain", str(node.label)) == "folder"
        )
        folder.expand()
        await _wait_until(
            pilot,
            lambda: "alpha.md" in _tree_labels(tree),
            "expanded folder did not mount its first bounded batch",
        )

        search = workspace.query_one("#file-notes-search", Input)
        search.value = "needle"
        await _wait_until(
            pilot,
            lambda: (
                workspace.query_one("#file-notes-search-results", Tree).display
                and "folder/alpha.md"
                in _tree_labels(workspace.query_one("#file-notes-search-results", Tree))
            ),
            "search results did not replace the tree with the mounted match",
        )
        assert not tree.display
        results = workspace.query_one("#file-notes-search-results", Tree)
        assert "folder/alpha.md" in _tree_labels(results)
        editor = workspace.query_one("#file-notes-editor", TextArea)
        match = next(
            node
            for node in results.root.children
            if node.data == ("file", "folder/alpha.md")
        )
        results.select_node(match)
        await _wait_until(
            pilot,
            lambda: workspace.current_path == "folder/alpha.md",
            "selecting the visible search result did not open its file",
        )
        assert editor.text == "needle in this body\n"

        search.value = ""
        await _wait_until(pilot, lambda: tree.display, "tree did not return")

        assert workspace.query_one("#file-notes-editor", TextArea) is editor
        assert workspace.save_state == "saved"

        _replace_editor_text(editor, "changed body")
        await _wait_until(
            pilot,
            lambda: workspace.save_state == "dirty",
            "body edit did not become dirty",
        )
        assert not workspace.leave_allowed
        await _wait_until(
            pilot,
            lambda: workspace.save_state == "saved",
            "debounced autosave did not complete",
        )
        assert (root / "folder" / "alpha.md").read_text(encoding="utf-8") == (
            "changed body\n"
        )
        assert workspace.query_one("#file-notes-editor", TextArea) is editor
    await workspace.shutdown()
    assert replica.list_deleted(str(root.resolve())) == []
    replica.close()


@pytest.mark.asyncio
async def test_save_status_names_local_folder_and_preserved_draft(
    tmp_path: Path,
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    (root / "note.md").write_text("body", encoding="utf-8")
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica=replica,
        poll_interval=10,
        autosave_delay=10,
    )

    async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        # task-32621 AC#1: no file is open here, so the content channel no longer asserts a save for a file that does not exist. The Git channel is still this test's subject. The "Saved" this used to assert here was the defect: it
        # claimed a save before any file had been opened.
        assert _static_text(workspace, "#file-notes-save-status") == "No file open."

        assert await workspace.open_path("note.md")
        assert _static_text(workspace, "#file-notes-save-status") == "Saved"
        workspace._set_save_state("dirty")
        assert _static_text(workspace, "#file-notes-save-status") == "Unsaved changes"
        workspace._set_save_state("saving")
        assert _static_text(workspace, "#file-notes-save-status") == "Saving…"
        workspace._set_save_state("conflict", "file changed on disk")
        assert _static_text(workspace, "#file-notes-save-status") == (
            "Conflict — the disk file changed; your draft is preserved. "
            "Next: Save Copy."
        )
        assert _static_text(workspace, "#file-notes-save-detail") == (
            "Content detail: file changed on disk"
        )
        recovery_copy = workspace.query_one("#file-notes-recovery-save-copy", Button)
        assert str(recovery_copy.label) == "Save copy"
        assert recovery_copy.display
        assert workspace.query_one("#file-notes-edit-region").display
        assert not workspace.query_one("#file-notes-manage-region").display
        resolve = workspace.query_one("#file-notes-resolve-conflict", Button)
        assert resolve.display
        assert str(resolve.label) == "Resolve conflict"
        assert workspace.query_one("#file-notes-save-status").display

    await workspace.shutdown()
    replica.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("size", ((120, 40), (40, 20)))
async def test_maintenance_disclosure_keeps_secondary_file_actions_reachable(
    tmp_path: Path,
    size: tuple[int, int],
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    (root / "note.md").write_text("body", encoding="utf-8")
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica=replica,
        poll_interval=10,
        autosave_delay=10,
    )

    async with _WorkspaceHarness(workspace).run_test(size=size) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        assert await workspace.open_path("note.md")
        workspace.query_one("#file-notes-manage", Button).press()
        await pilot.pause()

        toggle = workspace.query_one("#file-notes-maintenance-toggle", Button)
        maintenance = workspace.query_one("#file-notes-maintenance-actions")
        assert str(toggle.label) == "More file actions"
        assert toggle.render_line(0).text.strip() == "More file actions"
        assert toggle.region.right <= workspace.region.right
        assert not maintenance.display
        assert workspace.query_one("#file-notes-move", Button).display
        assert not workspace.query_one("#file-notes-protect", Button).display

        toggle.focus()
        await pilot.press("enter")
        await pilot.pause()
        assert str(toggle.label) == "Hide file actions"
        assert toggle.render_line(0).text.strip() == "Hide file actions"
        assert toggle.region.right <= workspace.region.right
        assert maintenance.display
        assert toggle.has_focus
        assert {
            button.id for button in maintenance.query(Button) if button.display
        } == {
            "file-notes-protect",
            "file-notes-refresh",
        }
        assert workspace.query_one("#file-notes-reload", Button).display
        _assert_visible_editor_actions_fit(workspace)

        protect = workspace.query_one("#file-notes-protect", Button)
        protect.focus()
        await pilot.pause()
        assert protect.has_focus
        toggle.press()
        await pilot.pause()
        assert str(toggle.label) == "More file actions"
        assert not maintenance.display
        assert toggle.has_focus

    await workspace.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_create_move_delete_protect_and_restore_use_real_service(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    (root / "start.md").write_text("start", encoding="utf-8")
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica=replica,
        poll_interval=10,
    )

    async with _production_workspace_context(
        workspace,
        size=(120, 40),
    ) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        assert await workspace.open_path("start.md")

        editor = workspace.query_one("#file-notes-editor", TextArea)
        service = workspace._service
        assert service is not None
        delayed_create, create_started, release_create = _delayed_call(
            service.create_file
        )
        monkeypatch.setattr(service, "create_file", delayed_create)
        path_input = workspace.query_one("#file-notes-path", Input)
        create_button = workspace.query_one("#file-notes-new", Button)
        create_button.press()
        await _wait_until(
            pilot,
            lambda: workspace.path_task == "new",
            "new path task did not open",
        )
        path_input.value = "created.md"
        creating = asyncio.create_task(workspace._submit_path_task())
        await _wait_until(pilot, create_started.is_set, "new file did not start")
        editor.focus()
        await pilot.press("x")
        state_during_create = (editor.read_only, workspace.leave_allowed, editor.text)
        release_create.set()
        await creating
        await _wait_until(
            pilot,
            lambda: workspace.current_path == "created.md",
            "new file did not open",
        )
        assert state_during_create == (True, False, "start")
        assert (root / "created.md").exists()

        await _show_maintenance_actions(workspace, pilot)
        workspace.query_one("#file-notes-protect", Button).press()
        await _wait_until(
            pilot,
            lambda: (
                workspace.current_document is not None
                and workspace.current_document.protected
            ),
            "protect did not apply",
        )
        assert str(workspace.query_one("#file-notes-protect", Button).label) == (
            "Unprotect"
        )
        workspace.query_one("#file-notes-protect", Button).press()
        await _wait_until(
            pilot,
            lambda: (
                workspace.current_document is not None
                and not workspace.current_document.protected
            ),
            "unprotect did not apply",
        )

        workspace.query_one("#file-notes-move", Button).press()
        await _wait_until(
            pilot,
            lambda: workspace.path_task == "move",
            "move path task did not open",
        )
        path_input.value = "moved.md"
        workspace.query_one("#file-notes-path-submit", Button).press()
        await _wait_until(
            pilot,
            lambda: workspace.current_path == "moved.md",
            "move did not open destination",
        )
        assert not (root / "created.md").exists()
        assert (root / "moved.md").exists()
        assert replica.list_deleted(str(root.resolve())) == []
        assert "Recently deleted" not in _tree_labels(
            workspace.query_one("#file-notes-tree", Tree)
        )

        workspace.query_one("#file-notes-delete", Button).press()
        await _wait_until(
            pilot,
            lambda: (
                str(workspace.query_one("#file-notes-delete", Button).label)
                == "Confirm delete"
            ),
            "delete confirmation did not arm",
        )
        assert (root / "moved.md").exists()
        assert str(workspace.query_one("#file-notes-delete", Button).label) == (
            "Confirm delete"
        )
        workspace.query_one("#file-notes-delete", Button).press()
        await _wait_until(
            pilot,
            lambda: (
                not (root / "moved.md").exists()
                and "Recently deleted"
                in _tree_labels(workspace.query_one("#file-notes-tree", Tree))
            ),
            "confirmed delete did not finish updating the tree",
        )
        assert "Recently deleted" in _tree_labels(
            workspace.query_one("#file-notes-tree", Tree)
        )

        workspace.query_one("#file-notes-edit", Button).press()
        restore = workspace.query_one("#file-notes-restore", Button)
        # press() on a hidden or disabled Button is a silent no-op.
        await _wait_until(
            pilot,
            lambda: restore.display and not restore.disabled,
            "Restore was not offered",
        )
        restore.press()
        await _wait_until(
            pilot,
            lambda: (root / "moved.md").exists(),
            "restore did not recreate exact file",
        )
        # TASK-36383: the file lands before the handler rescans, reopens it
        # and re-renders the Git rows; leaving then tore the app down under
        # that render (MountError on #file-notes-git-rows).
        git_panel = workspace.query_one(
            "#file-notes-git-panel", LibraryFileNotesGitPanel
        )
        await _wait_until(
            pilot,
            lambda: (
                workspace.current_path == "moved.md" and not git_panel._replacing_rows
            ),
            "restore did not reopen the file and settle the Git rows",
        )
        assert (
            _static_text(workspace, "#file-notes-session-changes")
            == "Review session changes (1)"
        )
    replica.close()


@pytest.mark.asyncio
async def test_injected_owner_retains_same_root_log_across_workspaces(
    tmp_path: Path,
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    owner = FileNotesSessionOwner()
    replica = FileNotesReplica(":memory:")
    first = LibraryFileNotesWorkspace(
        root=root,
        replica=replica,
        session_owner=owner,
        poll_interval=10,
    )

    async with _WorkspaceHarness(first).run_test() as pilot:
        await _wait_until(pilot, lambda: first.initialized, "first scan did not finish")
        service = first._service
        assert service is not None
        assert service.create_file("retained.md", "retained").status == "ok"
        first._refresh_session_changes()
        assert (
            _static_text(first, "#file-notes-session-changes")
            == "Review session changes (1)"
        )
    await first.shutdown()

    binding = owner.select_root(root)
    status = owner.try_acquire_status(binding)
    assert status is not None
    status.release()

    second = LibraryFileNotesWorkspace(
        root=root,
        replica=replica,
        session_owner=owner,
        poll_interval=10,
    )
    async with _WorkspaceHarness(second).run_test() as pilot:
        await _wait_until(
            pilot,
            lambda: second.initialized,
            "second scan did not finish",
        )
        assert (
            _static_text(second, "#file-notes-session-changes")
            == "Review session changes (1)"
        )
    await second.shutdown()
    owner.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_direct_workspace_shuts_down_only_its_private_session_owner(
    tmp_path: Path,
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(root=root, replica=replica, poll_interval=10)

    async with _WorkspaceHarness(workspace).run_test() as pilot:
        await _wait_until(
            pilot,
            lambda: workspace.initialized,
            "workspace scan did not finish",
        )
        owner = workspace._session_owner
        binding = owner.select_root(root)

    await workspace.shutdown()
    await workspace.shutdown()

    assert owner.try_acquire_status(binding) is None
    replica.close()


@pytest.mark.parametrize(
    ("task", "button_id", "service_method", "action"),
    (
        ("new", "#file-notes-new", "create_file", "Create"),
        ("move", "#file-notes-move", "move_file", "Move"),
        (
            "save_copy",
            "#file-notes-save-copy",
            "save_copy",
            "Save draft as copy",
        ),
    ),
)
@pytest.mark.asyncio
async def test_raw_path_actions_validate_input_before_service_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    task: str,
    button_id: str,
    service_method: str,
    action: str,
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    (root / "start.md").write_text("start", encoding="utf-8")
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica=replica,
        poll_interval=10,
    )

    async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        assert await workspace.open_path("start.md")
        service = workspace._service
        assert service is not None
        validation_calls: list[tuple[str, int, bool]] = []
        calls: list[tuple[object, ...]] = []
        raw_path = (" " * 4097) + r"nested/double..dots\<script>note.md"
        destination = raw_path.strip()
        real_validate_text_input = workspace_module.validate_text_input

        def capture_path_validation(
            text: str,
            max_length: int = 10000,
            allow_html: bool = False,
        ) -> bool:
            validation_calls.append((text, max_length, allow_html))
            return real_validate_text_input(
                text,
                max_length=max_length,
                allow_html=allow_html,
            )

        def capture_call(*args: object) -> OperationResult:
            calls.append(args)
            return OperationResult(
                status="error",
                relative_path=destination,
                message="service should not receive invalid input",
            )

        monkeypatch.setattr(
            workspace_module,
            "validate_text_input",
            capture_path_validation,
        )
        monkeypatch.setattr(service, service_method, capture_call)
        button = workspace.query_one(button_id, Button)
        assert await workspace._open_path_task(task, opener_id=button.id or "")
        workspace.query_one("#file-notes-path", Input).value = raw_path
        assert not await workspace._submit_path_task()

        assert validation_calls == [(raw_path, 4096, True)]
        assert calls == []
        assert (
            _static_text(
                workspace,
                "#file-notes-action-status",
            )
            == f"{action} failed: unsupported path text."
        )
        assert workspace.current_path == "start.md"
    replica.close()


@pytest.mark.asyncio
async def test_conflict_reload_save_copy_and_leave_guards_preserve_draft(
    tmp_path: Path,
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    source = root / "source.md"
    source.write_bytes(b"\xef\xbb\xbf---\r\ntitle: Exact\r\n---\r\nold\r\nbody\r\n")
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica=replica,
        autosave_delay=10,
        poll_interval=10,
    )

    async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        assert await workspace.open_path("source.md")
        first_session = workspace.session_key
        editor = workspace.query_one("#file-notes-editor", TextArea)
        _replace_editor_text(editor, "dirty reload guard")
        await _wait_until(
            pilot,
            lambda: workspace.save_state == "dirty",
            "dirty Reload setup did not arm",
        )
        await _show_maintenance_actions(workspace, pilot)
        workspace.query_one("#file-notes-reload", Button).press()
        await _wait_until(
            pilot,
            lambda: (
                workspace.save_state == "saved"
                and editor.text == "dirty reload guard\n"
            ),
            "Reload discarded a merely dirty draft instead of flushing it",
        )
        assert source.read_bytes().endswith(b"dirty reload guard\r\n")

        _replace_editor_text(editor, "kept\ndraft")
        await _wait_until(
            pilot,
            lambda: workspace.save_state == "dirty",
            "draft did not become dirty",
        )

        source.write_bytes(b"\xef\xbb\xbf---\r\ntitle: External\r\n---\r\nexternal\r\n")
        await workspace.refresh_files()
        assert workspace.save_state == "conflict"
        assert editor.text == "kept\ndraft"
        assert not await workspace.flush_pending_work()

        workspace.query_one("#file-notes-edit", Button).press()
        await pilot.pause()
        workspace.query_one("#file-notes-resolve-conflict", Button).press()
        await _wait_until(
            pilot,
            lambda: workspace.conflict_resolution_active,
            "conflict choices did not open",
        )
        workspace.query_one("#file-notes-resolution-save-new", Button).press()
        await _wait_until(
            pilot,
            lambda: workspace.path_task == "save_copy",
            "conflict Save Copy task did not open",
        )
        workspace.query_one("#file-notes-path", Input).value = "copy.md"
        workspace.query_one("#file-notes-path-submit", Button).press()
        await _wait_until(
            pilot,
            lambda: workspace.current_path == "copy.md",
            "save copy did not open the safe copy",
        )
        assert (root / "copy.md").read_bytes() == (
            b"\xef\xbb\xbf---\r\ntitle: Exact\r\n---\r\nkept\r\ndraft\r\n"
        )

        assert await workspace.open_path("source.md")
        _replace_editor_text(editor, "another draft")
        await pilot.pause()
        source.write_bytes(
            b"\xef\xbb\xbf---\r\ntitle: External 2\r\n---\r\nreload me\r\n"
        )
        await workspace.refresh_files()
        assert workspace.save_state == "conflict"
        workspace.query_one("#file-notes-recovery-reload", Button).press()
        await _wait_until(
            pilot,
            lambda: workspace.reload_confirmation_active,
            "reload confirmation did not open",
        )
        assert editor.text == "another draft"
        workspace.query_one("#file-notes-reload-confirm", Button).press()
        await _wait_until(
            pilot,
            lambda: (
                workspace.save_state == "saved"
                and workspace.query_one("#file-notes-editor", TextArea).text
                == "reload me\n"
            ),
            "reload did not resolve the conflict",
        )
        assert workspace.session_key != first_session
        assert workspace.query_one("#file-notes-editor", TextArea) is editor

        _replace_editor_text(editor, "flush me")
        await pilot.pause()
        assert await workspace.flush_pending_work()
        assert source.read_bytes().endswith(b"flush me\r\n")

        await _show_maintenance_actions(workspace, pilot)
        workspace.query_one("#file-notes-protect", Button).press()
        await _wait_until(
            pilot,
            lambda: (
                workspace.current_document is not None
                and workspace.current_document.protected
            ),
            "protected error setup did not finish",
        )
        replica.close()
        _replace_editor_text(editor, "surviving error draft")
        await pilot.pause()
        assert not await workspace.flush_pending_work()
        assert workspace.save_state == "error"
        assert editor.text == "surviving error draft"
        assert str(workspace.query_one("#file-notes-reload", Button).label) == (
            "Discard draft and reload"
        )
        workspace.query_one("#file-notes-edit", Button).press()
        await pilot.pause()
        workspace.query_one("#file-notes-recovery-reload", Button).press()
        await _wait_until(
            pilot,
            lambda: workspace.reload_confirmation_active,
            "error-state reload confirmation did not open",
        )
        assert workspace.save_state == "error"
        assert editor.text == "surviving error draft"
        workspace.query_one("#file-notes-reload-cancel", Button).press()
        await _wait_until(
            pilot,
            lambda: not workspace.reload_confirmation_active,
            "error-state reload confirmation did not cancel",
        )
        assert workspace.save_state == "error"
        assert editor.text == "surviving error draft"
    replica.close()


@pytest.mark.asyncio
@pytest.mark.allow_network
@pytest.mark.parametrize("size", [(40, 20), (120, 40)])
async def test_conflict_compare_preserves_draft_and_restores_opener_focus_once(
    tmp_path: Path,
    size: tuple[int, int],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compare labels all sides without resolving or mutating the conflict."""
    root = tmp_path / "notes"
    root.mkdir()
    source = root / "source.md"
    source.write_text("base line\nshared\n", encoding="utf-8")
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica=replica,
        autosave_delay=10,
        poll_interval=10,
    )
    ui_thread = threading.get_ident()
    comparison_threads: list[int] = []
    compare_focus_calls = 0
    original_builder = workspace_module.build_conflict_comparison
    original_focus = Button.focus

    def observed_builder(*args):
        comparison_threads.append(threading.get_ident())
        return original_builder(*args)

    def count_compare_focus(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        nonlocal compare_focus_calls
        if self.id == "file-notes-compare":
            compare_focus_calls += 1
        return original_focus(self, *args, **kwargs)

    monkeypatch.setattr(
        workspace_module,
        "build_conflict_comparison",
        observed_builder,
    )
    monkeypatch.setattr(Button, "focus", count_compare_focus)

    async with _WorkspaceHarness(workspace).run_test(size=size) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        assert await workspace.open_path("source.md")
        compare = workspace.query_one("#file-notes-compare", Button)
        assert not compare.display

        editor = workspace.query_one("#file-notes-editor", TextArea)
        _replace_editor_text(editor, "draft line\nshared\n")
        await _wait_until(
            pilot,
            lambda: workspace.save_state == "dirty",
            "draft did not become dirty",
        )
        source.write_text("disk line\nshared\n", encoding="utf-8")
        await workspace.refresh_files()
        assert workspace.save_state == "conflict"
        assert compare.display and not compare.disabled

        compare.focus()
        compare.press()
        await _wait_until(
            pilot,
            lambda: isinstance(pilot.app.screen, FileNotesConflictCompareDialog),
            "conflict comparison did not open",
        )
        dialog = pilot.app.screen
        assert isinstance(dialog, FileNotesConflictCompareDialog)
        await _wait_until(
            pilot,
            lambda: bool(dialog.query("#file-notes-conflict-summary")),
            "conflict comparison body did not mount",
        )
        assert comparison_threads
        assert all(thread_id != ui_thread for thread_id in comparison_threads)
        assert dialog.query_one("#file-notes-conflict-dialog").region.right <= size[0]
        assert dialog.query_one("#file-notes-conflict-dialog").region.bottom <= size[1]
        summary = dialog.query_one("#file-notes-conflict-summary", TextArea).text
        diff = dialog.query_one("#file-notes-conflict-diff", TextArea).text
        assert "Base · editor baseline" in summary
        assert "Draft · current editor" in summary
        assert "Disk · latest readable snapshot" in summary
        assert "Base → Draft" in diff
        assert "+draft line" in diff
        assert "Base → Disk" in diff
        assert "+disk line" in diff
        assert workspace.save_state == "conflict"
        assert editor.text == "draft line\nshared\n"
        assert source.read_text(encoding="utf-8") == "disk line\nshared\n"

        compare_focus_calls = 0
        await pilot.press("escape")
        await _wait_until(
            pilot,
            lambda: pilot.app.screen is pilot.app.screen_stack[0],
            "conflict comparison did not close",
        )
        await _wait_until(
            pilot,
            lambda: compare.has_focus,
            "focus did not return to Compare",
        )
        assert compare_focus_calls == 1
        assert workspace.save_state == "conflict"
        assert editor.text == "draft line\nshared\n"

    replica.close()


@pytest.mark.asyncio
@pytest.mark.allow_network
async def test_conflict_compare_represents_deleted_disk(
    tmp_path: Path,
) -> None:
    """A deleted disk side remains explicit while the editor draft stays live."""
    root = tmp_path / "notes"
    root.mkdir()
    source = root / "source.md"
    source.write_text("base", encoding="utf-8")
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica=replica,
        autosave_delay=10,
        poll_interval=10,
    )

    async with _WorkspaceHarness(workspace).run_test(size=(80, 24)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        assert await workspace.open_path("source.md")
        editor = workspace.query_one("#file-notes-editor", TextArea)
        _replace_editor_text(editor, "retained draft")
        await _wait_until(
            pilot,
            lambda: workspace.save_state == "dirty",
            "draft did not become dirty",
        )
        source.unlink()
        await workspace.refresh_files()
        assert workspace.save_state == "conflict"

        workspace.query_one("#file-notes-compare", Button).press()
        await _wait_until(
            pilot,
            lambda: isinstance(pilot.app.screen, FileNotesConflictCompareDialog),
            "deleted-side comparison did not open",
        )
        dialog = pilot.app.screen
        assert isinstance(dialog, FileNotesConflictCompareDialog)
        await _wait_until(
            pilot,
            lambda: bool(dialog.query("#file-notes-conflict-summary")),
            "deleted-side comparison body did not mount",
        )
        summary = dialog.query_one("#file-notes-conflict-summary", TextArea).text
        diff = dialog.query_one("#file-notes-conflict-diff", TextArea).text
        assert "Disk · absent" in summary
        assert "Disk is absent; no textual diff is available." in diff
        assert editor.text == "retained draft"
        assert workspace.save_state == "conflict"

    replica.close()


@pytest.mark.asyncio
@pytest.mark.allow_network
async def test_conflict_compare_rejects_a_late_editor_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A disk read finishing for a stale editor cannot publish comparison."""
    root = tmp_path / "notes"
    root.mkdir()
    source = root / "source.md"
    source.write_text("base", encoding="utf-8")
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica=replica,
        autosave_delay=10,
        poll_interval=10,
    )

    async with _WorkspaceHarness(workspace).run_test(size=(80, 24)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        assert await workspace.open_path("source.md")
        editor = workspace.query_one("#file-notes-editor", TextArea)
        _replace_editor_text(editor, "retained draft")
        await _wait_until(
            pilot,
            lambda: workspace.save_state == "dirty",
            "draft did not become dirty",
        )
        source.write_text("disk", encoding="utf-8")
        await workspace.refresh_files()
        assert workspace.save_state == "conflict"
        service = workspace._service
        assert service is not None
        original_open = service.open_file
        read_started = threading.Event()
        release_read = threading.Event()

        def delayed_open(relative_path: str):
            read_started.set()
            assert release_read.wait(2)
            return original_open(relative_path)

        monkeypatch.setattr(service, "open_file", delayed_open)
        compare = workspace.query_one("#file-notes-compare", Button)
        comparison_task = asyncio.create_task(
            workspace._compare_conflict(Button.Pressed(compare))
        )
        assert await asyncio.to_thread(read_started.wait, 2)
        workspace._session_key = "replacement-session"
        release_read.set()
        await comparison_task

        assert not isinstance(pilot.app.screen, FileNotesConflictCompareDialog)
        assert workspace.save_state == "conflict"
        assert editor.text == "retained draft"
        status = _static_text(workspace, "#file-notes-action-status")
        assert "editing session changed" in status
        assert "Draft preserved" in status

    replica.close()


@pytest.mark.asyncio
@pytest.mark.allow_network
@pytest.mark.parametrize("size", [(40, 20), (120, 40)])
async def test_conflict_resolution_discloses_only_safe_choices(
    tmp_path: Path,
    size: tuple[int, int],
) -> None:
    """Conflict choices stay explicit, bounded, and non-resolving by default."""
    root = tmp_path / "notes"
    root.mkdir()
    source = root / "source.md"
    source.write_text("base", encoding="utf-8")
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica=replica,
        autosave_delay=10,
        poll_interval=10,
    )

    async with _WorkspaceHarness(workspace).run_test(size=size) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        assert await workspace.open_path("source.md")
        resolve = workspace.query_one("#file-notes-resolve-conflict", Button)
        assert not resolve.display

        editor = workspace.query_one("#file-notes-editor", TextArea)
        _replace_editor_text(editor, "retained draft")
        await _wait_until(
            pilot,
            lambda: workspace.save_state == "dirty",
            "draft did not become dirty",
        )
        source.write_text("latest disk", encoding="utf-8")
        await workspace.refresh_files()
        assert workspace.save_state == "conflict"
        assert resolve.display and not resolve.disabled
        assert workspace.query_one("#file-notes-recovery-save-copy", Button).display

        resolve.focus()
        resolve.press()
        await _wait_until(
            pilot,
            lambda: workspace.conflict_resolution_active,
            "conflict choices did not open",
        )
        keep = workspace.query_one("#file-notes-resolution-keep", Button)
        save_new = workspace.query_one(
            "#file-notes-resolution-save-new",
            Button,
        )
        assert save_new.tooltip == (
            "Write the complete draft to the Target path without replacing "
            "an existing file"
        )
        discard = workspace.query_one(
            "#file-notes-resolution-discard",
            Button,
        )
        choices = (keep, save_new, discard)
        assert [str(choice.label) for choice in choices] == [
            "Keep editing",
            "Save draft as new note",
            "Discard draft and load disk",
        ]
        assert all("overwrite" not in str(choice.label).lower() for choice in choices)
        await _wait_until(
            pilot,
            lambda: keep.has_focus,
            "resolution choices did not focus Keep editing",
        )
        assert _static_text(workspace, "#file-notes-resolution-copy") == (
            "Choose a safe next step. No option overwrites the disk file."
        )
        assert _static_text(workspace, "#file-notes-path-label") == (
            "Target path · New / Move / Save copy"
        )
        assert workspace.query_one("#file-notes-compare", Button).display
        assert not workspace.query_one("#file-notes-delete", Button).display
        for choice in choices:
            assert choice.display and not choice.disabled
            choice.focus()
            choice.scroll_visible(animate=False)
            await pilot.pause()
            assert choice.has_focus
            painted_label = choice.render_line(0).text.strip()
            if size == (40, 20):
                assert choice.render().plain == str(choice.label)
                assert painted_label
                assert str(choice.label).startswith(painted_label)
            else:
                assert painted_label == str(choice.label)
            assert choice.region.right <= workspace.region.right
            assert choice.region.bottom <= workspace.region.bottom

        keep.press()
        await _wait_until(
            pilot,
            lambda: not workspace.conflict_resolution_active,
            "Keep editing did not close the choices",
        )
        await _wait_until(
            pilot,
            lambda: resolve.has_focus,
            "Keep editing did not return focus to Resolve conflict",
        )
        assert workspace.save_state == "conflict"
        assert editor.text == "retained draft"
        assert source.read_text(encoding="utf-8") == "latest disk"

    replica.close()


@pytest.mark.asyncio
@pytest.mark.allow_network
async def test_conflict_resolution_saves_draft_as_new_note_without_clobber(
    tmp_path: Path,
) -> None:
    """Save draft as new note preserves source Disk and exact body style."""
    root = tmp_path / "notes"
    root.mkdir()
    source = root / "source.md"
    source.write_bytes(b"\xef\xbb\xbf---\r\ntitle: Base\r\n---\r\nbase\r\n")
    occupied = root / "occupied.md"
    occupied.write_text("do not replace", encoding="utf-8")
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica=replica,
        autosave_delay=10,
        poll_interval=10,
    )

    async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        assert await workspace.open_path("source.md")
        editor = workspace.query_one("#file-notes-editor", TextArea)
        _replace_editor_text(editor, "retained\ndraft")
        await _wait_until(
            pilot,
            lambda: workspace.save_state == "dirty",
            "draft did not become dirty",
        )
        source.write_bytes(b"\xef\xbb\xbf---\r\ntitle: Disk\r\n---\r\nlatest\r\n")
        disk_bytes = source.read_bytes()
        await workspace.refresh_files()
        workspace.query_one("#file-notes-resolve-conflict", Button).press()
        await _wait_until(
            pilot,
            lambda: workspace.conflict_resolution_active,
            "conflict choices did not open",
        )
        path = workspace.query_one("#file-notes-path", Input)
        save_new = workspace.query_one(
            "#file-notes-resolution-save-new",
            Button,
        )

        save_new.press()
        await _wait_until(
            pilot,
            lambda: workspace.path_task == "save_copy",
            "conflict Save Copy task did not open",
        )
        path.value = "occupied.md"
        workspace.query_one("#file-notes-path-submit", Button).press()
        await _wait_until(
            pilot,
            lambda: (
                "already exists"
                in _static_text(
                    workspace,
                    "#file-notes-action-status",
                ).lower()
            ),
            "existing destination did not fail closed",
        )
        assert occupied.read_text(encoding="utf-8") == "do not replace"
        assert source.read_bytes() == disk_bytes
        assert editor.text == "retained\ndraft"
        assert workspace.save_state == "conflict"
        assert workspace.conflict_resolution_active
        assert workspace.path_task == "save_copy"

        path.value = "recovered.md"
        workspace.query_one("#file-notes-path-submit", Button).press()
        await _wait_until(
            pilot,
            lambda: workspace.current_path == "recovered.md",
            "safe draft copy did not open as the current note",
        )
        assert (root / "recovered.md").read_bytes() == (
            b"\xef\xbb\xbf---\r\ntitle: Base\r\n---\r\nretained\r\ndraft\r\n"
        )
        assert source.read_bytes() == disk_bytes
        assert workspace.save_state == "saved"
        assert not workspace.conflict_resolution_active
        assert editor.has_focus

    replica.close()


@pytest.mark.asyncio
@pytest.mark.allow_network
async def test_conflict_resolution_discard_keeps_cancel_first_confirmation(
    tmp_path: Path,
) -> None:
    """Discard routes through the existing revalidated, safe-default decision."""
    root = tmp_path / "notes"
    root.mkdir()
    source = root / "source.md"
    source.write_text("base", encoding="utf-8")
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica=replica,
        autosave_delay=10,
        poll_interval=10,
    )

    async with _WorkspaceHarness(workspace).run_test(size=(80, 24)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        assert await workspace.open_path("source.md")
        editor = workspace.query_one("#file-notes-editor", TextArea)
        _replace_editor_text(editor, "retained draft")
        await _wait_until(
            pilot,
            lambda: workspace.save_state == "dirty",
            "draft did not become dirty",
        )
        source.write_text("latest disk", encoding="utf-8")
        await workspace.refresh_files()
        workspace.query_one("#file-notes-resolve-conflict", Button).press()
        await _wait_until(
            pilot,
            lambda: workspace.conflict_resolution_active,
            "conflict choices did not open",
        )
        discard = workspace.query_one(
            "#file-notes-resolution-discard",
            Button,
        )
        discard.press()
        await _wait_until(
            pilot,
            lambda: workspace.reload_confirmation_active,
            "discard did not open the destructive confirmation",
        )
        cancel = workspace.query_one("#file-notes-reload-cancel", Button)
        # The confirmation focuses Cancel through `call_later`, after
        # `reload_confirmation_active` is already true.
        await _wait_until(
            pilot,
            lambda: cancel.has_focus,
            "destructive confirmation did not focus Cancel",
        )
        assert editor.text == "retained draft"
        assert workspace.save_state == "conflict"

        cancel.press()
        await _wait_until(
            pilot,
            lambda: not workspace.reload_confirmation_active,
            "Cancel did not close destructive confirmation",
        )
        await _wait_until(
            pilot,
            lambda: discard.has_focus,
            "Cancel did not return focus to the resolution choice",
        )
        assert workspace.conflict_resolution_active
        assert editor.text == "retained draft"

        discard.press()
        await _wait_until(
            pilot,
            lambda: workspace.reload_confirmation_active,
            "second discard did not reopen confirmation",
        )
        workspace.query_one("#file-notes-reload-confirm", Button).press()
        await _wait_until(
            pilot,
            lambda: workspace.save_state == "saved" and editor.text == "latest disk",
            "confirmed discard did not load the captured disk state",
        )
        assert not workspace.conflict_resolution_active

    replica.close()


@pytest.mark.asyncio
@pytest.mark.allow_network
@pytest.mark.parametrize("size", [(40, 20), (120, 40)])
async def test_conflict_reload_requires_keyboard_confirmation_in_library_shell(
    tmp_path: Path,
    size: tuple[int, int],
) -> None:
    """Reload keeps the draft until a distinct, keyboard-safe confirmation.

    The Windows Proactor loop used by the full production ``TldwCli`` harness
    owns a local loopback socket pair; the test does not contact an external
    service.
    """
    root = tmp_path / "notes"
    root.mkdir()
    source = root / "source.md"
    source.write_text("disk before", encoding="utf-8")
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica=replica,
        autosave_delay=10,
        poll_interval=10,
    )

    async with _production_workspace_context(workspace, size=size) as pilot:
        screen = pilot.app.screen
        assert isinstance(screen, LibraryScreen)
        assert await workspace.open_path("source.md")
        editor = workspace.query_one("#file-notes-editor", TextArea)
        _replace_editor_text(editor, "draft to preserve")
        await _wait_until(
            pilot,
            lambda: workspace.save_state == "dirty",
            "draft did not become dirty",
        )
        source.write_text("disk after", encoding="utf-8")
        await workspace.refresh_files()
        assert workspace.save_state == "conflict"

        reload_button = workspace.query_one("#file-notes-recovery-reload", Button)
        assert str(reload_button.label) == "Reload from disk"
        assert reload_button.display
        assert not reload_button.disabled
        for _ in range(120):
            if reload_button.has_focus:
                break
            await pilot.press("tab")
        assert reload_button.has_focus
        await pilot.press("enter")
        await _wait_until(
            pilot,
            lambda: workspace.reload_confirmation_active,
            "destructive reload confirmation did not open",
        )

        cancel = workspace.query_one("#file-notes-reload-cancel", Button)
        confirm = workspace.query_one("#file-notes-reload-confirm", Button)
        copy = workspace.query_one("#file-notes-reload-confirm-copy")
        assert editor.text == "draft to preserve"
        assert workspace.save_state == "conflict"
        assert _static_text(
            workspace,
            "#file-notes-reload-confirm-copy",
        ) == (
            "Discard the draft in the editor and load the current disk version? "
            "This cannot be undone."
        )
        # The confirmation focuses Cancel through `call_later`, after
        # `reload_confirmation_active` is already true.
        await _wait_until(
            pilot,
            lambda: cancel.has_focus,
            "destructive reload confirmation did not focus Cancel",
        )
        assert str(cancel.label) == "Cancel"
        assert str(confirm.label) == "Discard draft and load disk"
        assert copy.region.right <= screen.size.width
        assert copy.region.bottom <= screen.size.height
        assert ("esc", "cancel reload") in (
            screen._library_footer_shortcuts_for_current_state()
        )

        await pilot.press("enter")
        await _wait_until(
            pilot,
            lambda: not workspace.reload_confirmation_active,
            "safe-default Cancel did not close destructive reload",
        )
        assert editor.text == "draft to preserve"
        assert workspace.save_state == "conflict"
        # Closing refocuses the opener through `call_after_refresh`.
        await _wait_until(
            pilot,
            lambda: reload_button.has_focus,
            "Cancel did not return focus to Reload from disk",
        )

        await pilot.press("enter")
        await _wait_until(
            pilot,
            lambda: workspace.reload_confirmation_active,
            "second destructive reload confirmation did not open",
        )
        await pilot.press("escape")
        await _wait_until(
            pilot,
            lambda: not workspace.reload_confirmation_active,
            "Escape did not cancel destructive reload",
        )
        assert editor.text == "draft to preserve"
        assert workspace.save_state == "conflict"
        await _wait_until(
            pilot,
            lambda: reload_button.has_focus,
            "Escape did not return focus to Reload from disk",
        )

        await pilot.press("enter")
        await _wait_until(
            pilot,
            lambda: workspace.reload_confirmation_active,
            "third destructive reload confirmation did not open",
        )
        await _wait_until(
            pilot,
            lambda: cancel.has_focus,
            "third destructive reload confirmation did not focus Cancel",
        )
        await pilot.press("tab")
        assert confirm.has_focus
        await pilot.press("enter")
        await _wait_until(
            pilot,
            lambda: (
                not workspace.reload_confirmation_active
                and workspace.save_state == "saved"
                and editor.text == "disk after"
            ),
            "confirmed reload did not intentionally replace the draft",
        )

    replica.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("stale_axis", ["root", "file", "session"])
async def test_reload_confirmation_rejects_stale_editor_identity(
    tmp_path: Path,
    stale_axis: str,
) -> None:
    """Confirm fails closed if root, path identity, or session changes."""
    root = tmp_path / "notes"
    root.mkdir()
    source = root / "source.md"
    source.write_text("disk before", encoding="utf-8")
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica=replica,
        autosave_delay=10,
        poll_interval=10,
    )

    async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        assert await workspace.open_path("source.md")
        editor = workspace.query_one("#file-notes-editor", TextArea)
        _replace_editor_text(editor, "retained draft")
        await _wait_until(
            pilot,
            lambda: workspace.save_state == "dirty",
            "draft did not become dirty",
        )
        source.write_text("disk after", encoding="utf-8")
        await workspace.refresh_files()
        await _show_maintenance_actions(workspace, pilot)
        workspace.query_one("#file-notes-reload", Button).press()
        await _wait_until(
            pilot,
            lambda: workspace.reload_confirmation_active,
            "reload confirmation did not open",
        )
        assert not workspace.has_class("-reload-confirming")

        if stale_axis == "root":
            workspace._session_owner.select_root(tmp_path / "other-root")
        elif stale_axis == "file":
            assert workspace._opened is not None
            workspace._opened = replace(workspace._opened)
        else:
            workspace._session_key = "replacement-session"

        workspace.query_one("#file-notes-reload-confirm", Button).press()
        await _wait_until(
            pilot,
            lambda: not workspace.reload_confirmation_active,
            f"{stale_axis} identity change did not close confirmation",
        )
        assert editor.text == "retained draft"
        assert workspace.save_state == "conflict"
        status = _static_text(workspace, "#file-notes-action-status")
        assert "active root, file, or editing session changed" in status
        assert "Draft preserved" in status

    await workspace.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_high_stakes_file_notes_states_keep_explicit_labels_and_classes(
    tmp_path: Path,
) -> None:
    """State classes must reinforce complete labels and clear without residue."""
    root = tmp_path / "notes"
    root.mkdir()
    (root / "state.md").write_text("body\n", encoding="utf-8")
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica=replica,
        autosave_delay=10,
        poll_interval=10,
    )

    async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        assert await workspace.open_path("state.md")
        root_status = workspace.query_one("#file-notes-root-status")
        save_status = workspace.query_one("#file-notes-save-status")

        workspace._root_offline = True
        workspace._runtime_warning = "Recovery unavailable: replica locked"
        workspace._update_root_surface()
        workspace._set_save_state("conflict", "file changed on disk")
        await pilot.pause()

        assert _static_text(workspace, "#file-notes-root-status") == (
            "Offline · Warning · Local folder: notes"
        )
        assert root_status.has_class("-offline")
        assert root_status.has_class("-warning")
        # TASK-38983: Save Copy writes into the offline folder, so it fails.
        assert _static_text(workspace, "#file-notes-save-status") == (
            "Conflict — the disk file changed; your draft is preserved. "
            "Next: Reconnect the folder."
        )
        assert _static_text(workspace, "#file-notes-save-detail") == (
            "Content detail: file changed on disk"
        )
        assert save_status.has_class("-conflict")
        assert not save_status.has_class("-error")

        workspace._root_offline = False
        workspace._runtime_warning = ""
        workspace._update_root_surface()
        workspace._set_save_state("error", "permission denied")
        assert _static_text(workspace, "#file-notes-save-status") == (
            "Save failed — your draft remains in the editor. Next: Save Copy."
        )
        assert _static_text(workspace, "#file-notes-save-detail") == (
            "Content detail: permission denied"
        )
        assert save_status.has_class("-error")
        assert not save_status.has_class("-conflict")

        workspace._set_save_state("saved")
        await pilot.pause()
        assert _static_text(workspace, "#file-notes-root-status") == (
            "Linked · Local folder: notes"
        )
        assert not root_status.has_class("-offline")
        assert not root_status.has_class("-warning")
        assert not save_status.has_class("-conflict")
        assert not save_status.has_class("-error")

    await workspace.shutdown()
    replica.close()


@pytest.mark.parametrize("size", ((120, 40), (40, 20)))
@pytest.mark.asyncio
async def test_high_stakes_file_notes_states_are_legible_in_shipped_themes(
    tmp_path: Path,
    size: tuple[int, int],
) -> None:
    """Semantic state tints must preserve painted copy and compact reachability."""
    root = tmp_path / "notes"
    root.mkdir()
    (root / "state.md").write_text("body\n", encoding="utf-8")
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica=replica,
        autosave_delay=10,
        poll_interval=10,
    )

    async with _CssTrueWorkspaceHarness(workspace).run_test(size=size) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        assert await workspace.open_path("state.md")
        workspace._narrow_view = "editor"
        workspace._apply_responsive_layout(workspace.size.width)
        root_status = workspace.query_one("#file-notes-root-status")
        save_status = workspace.query_one("#file-notes-save-status")

        for theme_name in (
            "textual-dark",
            "textual-light",
            "high_contrast_yellow_black",
        ):
            pilot.app.theme = theme_name
            workspace._root_offline = True
            workspace._runtime_warning = "Recovery unavailable"
            workspace._update_root_surface()
            workspace._set_save_state("conflict", "file changed on disk")
            await pilot.pause()
            await pilot.pause()

            assert "Offline" in _static_text(
                workspace,
                "#file-notes-root-status",
            )
            assert "Conflict" in _static_text(
                workspace,
                "#file-notes-save-status",
            )
            assert root_status in pilot.app.screen._compositor.visible_widgets
            assert save_status in pilot.app.screen._compositor.visible_widgets
            _assert_legible_painted_text(
                pilot.app,
                root_status,
                "Offline",
                theme_name=theme_name,
                minimum_ratio=4.5,
            )
            _assert_legible_painted_text(
                pilot.app,
                save_status,
                "Conflict",
                theme_name=theme_name,
                minimum_ratio=4.5,
            )

            workspace._root_offline = False
            workspace._runtime_warning = ""
            workspace._update_root_surface()
            workspace._set_save_state("error", "permission denied")
            await pilot.pause()
            _assert_legible_painted_text(
                pilot.app,
                save_status,
                "Save failed",
                theme_name=theme_name,
                minimum_ratio=4.5,
            )
            for status in (root_status, save_status):
                assert status.region.x >= 0
                assert status.region.right <= size[0]
                assert status.region.y >= 0
                assert status.region.bottom <= size[1]
                border = status.styles.border
                assert all(
                    edge[0] in {"", "none"}
                    for edge in (
                        border.top,
                        border.right,
                        border.bottom,
                        border.left,
                    )
                )
                assert status.styles.padding.width == 0

        # TASK-38715: the shared error rule (Save failed and the Git commit
        # error) painted over litestep's mid-tone desktop $background, 3.54:1.
        # paradise_virtua's mid-tone $surface is now the thinnest pass.
        for theme_name in ("litestep", "paradise_virtua"):
            pilot.app.theme = theme_name
            workspace._set_save_state("error", "permission denied")
            await pilot.pause()
            await pilot.pause()
            _assert_legible_painted_text(
                pilot.app,
                save_status,
                "Save failed",
                theme_name=theme_name,
                minimum_ratio=4.5,
            )

    await workspace.shutdown()
    replica.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("disk_change", ["changed", "missing"])
async def test_reload_confirmation_revalidates_current_disk_state(
    tmp_path: Path,
    disk_change: str,
) -> None:
    """Confirm never applies disk bytes that changed after the warning."""
    root = tmp_path / "notes"
    root.mkdir()
    source = root / "source.md"
    source.write_text("disk before", encoding="utf-8")
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica=replica,
        autosave_delay=10,
        poll_interval=10,
    )

    async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        assert await workspace.open_path("source.md")
        editor = workspace.query_one("#file-notes-editor", TextArea)
        _replace_editor_text(editor, "retained draft")
        await _wait_until(
            pilot,
            lambda: workspace.save_state == "dirty",
            "draft did not become dirty",
        )
        source.write_text("disk at prompt", encoding="utf-8")
        await workspace.refresh_files()
        await _show_maintenance_actions(workspace, pilot)
        workspace.query_one("#file-notes-reload", Button).press()
        await _wait_until(
            pilot,
            lambda: workspace.reload_confirmation_active,
            "reload confirmation did not open",
        )

        if disk_change == "changed":
            source.write_text("disk after prompt", encoding="utf-8")
        else:
            source.unlink()
        workspace.query_one("#file-notes-reload-confirm", Button).press()
        await _wait_until(
            pilot,
            lambda: not workspace.reload_confirmation_active,
            f"{disk_change} disk target did not fail closed",
        )
        assert editor.text == "retained draft"
        assert workspace.save_state == "conflict"
        status = _static_text(workspace, "#file-notes-action-status")
        expected = (
            "changed again on disk"
            if disk_change == "changed"
            else "no longer available on disk"
        )
        assert expected in status
        assert "Draft preserved" in status

    await workspace.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_recently_deleted_survives_a_second_workspace(
    tmp_path: Path,
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    original = b"recover me exactly\r\n"
    (root / "recover.md").write_bytes(original)
    replica_path = tmp_path / "file_notes.sqlite"

    first_replica = FileNotesReplica(replica_path)
    first = LibraryFileNotesWorkspace(
        root=root,
        replica=first_replica,
        poll_interval=10,
    )
    async with _WorkspaceHarness(first).run_test() as pilot:
        await _wait_until(pilot, lambda: first.initialized, "first scan did not finish")
        assert await first.open_path("recover.md")
        first.query_one("#file-notes-delete", Button).press()
        await _wait_until(
            pilot,
            lambda: (
                str(first.query_one("#file-notes-delete", Button).label)
                == "Confirm delete"
            ),
            "delete confirmation did not arm",
        )
        first.query_one("#file-notes-delete", Button).press()
        await _wait_until(
            pilot,
            lambda: not (root / "recover.md").exists(),
            "delete did not finish",
        )
    first_replica.close()

    second_replica = FileNotesReplica(replica_path)
    second = LibraryFileNotesWorkspace(
        root=root,
        replica=second_replica,
        poll_interval=10,
    )
    async with _WorkspaceHarness(second).run_test() as pilot:
        await _wait_until(
            pilot, lambda: second.initialized, "second scan did not finish"
        )
        assert "Recently deleted" in _tree_labels(
            second.query_one("#file-notes-tree", Tree)
        )
        assert second.select_deleted("recover.md")
        second.query_one("#file-notes-restore", Button).press()
        # The exclusive create exposes the path before the restore writes it.
        await _wait_until(
            pilot,
            lambda: (
                second.current_path == "recover.md" and (root / "recover.md").exists()
            ),
            "second workspace could not restore tombstone",
        )
        assert (root / "recover.md").read_bytes() == original
    second_replica.close()


@pytest.mark.asyncio
async def test_poll_and_narrow_navigation_retain_the_text_area(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    (root / "open.md").write_text("first", encoding="utf-8")
    (root / "delete.md").write_text("gone soon", encoding="utf-8")
    (root / "folder").mkdir()
    (root / "folder" / "nested.md").write_text("nested", encoding="utf-8")
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica=replica,
        poll_interval=0.05,
        autosave_delay=10,
    )

    async with _WorkspaceHarness(workspace).run_test(size=(64, 28)) as pilot:
        await _wait_until(
            pilot,
            lambda: workspace.initialized and workspace.narrow,
            "workspace did not choose narrow mode from its width",
        )
        editor = workspace.query_one("#file-notes-editor", TextArea)
        assert workspace.navigator_visible
        assert not workspace.editor_visible
        tree = workspace.query_one("#file-notes-tree", Tree)
        folder = next(
            node
            for node in tree.root.children
            if getattr(node.label, "plain", str(node.label)) == "folder"
        )
        folder.expand()

        assert await workspace.open_path("open.md")
        assert workspace.editor_visible
        assert not workspace.navigator_visible
        assert workspace.query_one("#file-notes-editor", TextArea) is editor

        service = workspace._service
        assert service is not None
        delayed_open, reload_started, release_reload = _delayed_call(service.open_file)
        monkeypatch.setattr(service, "open_file", delayed_open)
        (root / "open.md").write_text("external", encoding="utf-8")
        (root / "created.md").write_text("new", encoding="utf-8")
        (root / "delete.md").unlink()
        await _wait_until(
            pilot,
            reload_started.is_set,
            "external reload did not start",
        )
        _replace_editor_text(editor, "draft during reload")
        await _wait_until(
            pilot,
            lambda: workspace.save_state == "dirty",
            "reload-window edit did not become dirty",
        )
        release_reload.set()
        await _wait_until(
            pilot,
            lambda: (
                set(workspace.entries) == {"created.md", "folder/nested.md", "open.md"}
                and workspace.save_state == "conflict"
            ),
            "poll did not reconcile external create/modify/delete",
        )
        assert editor.text == "draft during reload"
        assert workspace.query_one("#file-notes-editor", TextArea) is editor
        refreshed_folder = next(
            node
            for node in workspace.query_one("#file-notes-tree", Tree).root.children
            if getattr(node.label, "plain", str(node.label)) == "folder"
        )
        assert refreshed_folder.is_expanded
        await pilot.pause(0.15)
        active = [
            worker
            for worker in workspace.workers
            if worker.node is workspace and not worker.is_finished
        ]
        assert len(active) <= 1

        workspace.query_one("#file-notes-back", Button).press()
        await _wait_until(
            pilot,
            lambda: workspace.navigator_visible and not workspace.editor_visible,
            "Back did not return to the retained navigator",
        )
    replica.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["navigator", "editor", "after-back"])
async def test_file_notes_narrow_views_lay_out_at_every_width_40_to_79(
    tmp_path: Path,
    phase: str,
) -> None:
    """TASK-38757: the narrow navigator gave the work pane what the Files
    pane and both 5-cell grips left (2 cells at 44, none at 42), and Tab
    reached its controls off screen. In the navigator view the work pane is
    hidden or at least ``_NARROW_WORK_MIN_WIDTH`` cells wide (what 60
    columns leaves it), no focusable widget is outside its clip, Tab never
    lands outside the screen, and the editor view still shows and focuses
    the work pane."""
    root = tmp_path / "notes"
    root.mkdir()
    (root / "one.md").write_text("first", encoding="utf-8")
    (root / "two.md").write_text("second", encoding="utf-8")
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica=replica,
        poll_interval=10,
        autosave_delay=30,
    )

    async with _WorkspaceHarness(workspace).run_test(size=(79, 24)) as pilot:
        await _wait_until(
            pilot,
            lambda: workspace.initialized and workspace.narrow,
            "workspace did not choose narrow mode from its width",
        )
        shell = workspace.query_one(LibraryAdaptiveReaderShell)
        screen = workspace.screen

        async def resize(width: int) -> None:
            await pilot.resize_terminal(width, 24)

            def settled() -> bool:
                layout = shell.effective_layout
                total = (
                    layout.library_width
                    + layout.items_width
                    + layout.reader_width
                    + 2 * layout.grip_width
                )
                return (
                    shell.region.width == width
                    and total == width
                    and (
                        not layout.items_open
                        or shell.items.region.width == layout.items_width
                    )
                )

            await _wait_until(pilot, settled, f"layout did not settle at {width}")
            await pilot.pause()

        def off_screen() -> list[tuple[str | None, int, int]]:
            return [
                (widget.id, widget.region.x, widget.region.width)
                for widget in screen.focus_chain
                if _seen_cells(widget) <= 0
            ]

        async def sweep_navigator() -> None:
            tree = workspace.query_one("#file-notes-tree", Tree)
            for width in range(40, 80):
                await resize(width)
                assert workspace.navigator_visible, width
                work = shell.work
                assert not work.display or (
                    work.region.width >= workspace_module._NARROW_WORK_MIN_WIDTH
                ), (
                    width,
                    work.region.width,
                )
                assert not off_screen(), (width, off_screen())
                tree.focus()
                await pilot.press("tab")
                await pilot.pause()
                landing = screen.focused
                assert landing is not None, width
                assert _seen_cells(landing) > 0, (width, landing.id)

        async def sweep_editor(widths: range | tuple[int, ...]) -> None:
            back = workspace.query_one("#file-notes-back", Button)
            for width in widths:
                await resize(width)
                assert workspace.editor_visible, width
                assert shell.work.display, width
                assert shell.work.region.width == width - 10, width
                assert back.display and back in screen.focus_chain, width
                assert not off_screen(), (width, off_screen())
            back.focus()
            await pilot.pause()
            assert back.has_focus

        if phase == "navigator":
            await sweep_navigator()
        elif phase == "editor":
            assert await workspace.open_path("one.md")
            await sweep_editor(range(40, 80))
        else:
            assert await workspace.open_path("one.md")
            workspace.query_one("#file-notes-back", Button).press()
            await _wait_until(
                pilot,
                lambda: workspace.navigator_visible and not workspace.editor_visible,
                "Back did not return to the navigator",
            )
            await sweep_navigator()
            # The editor case sweeps every width; after Back, both ends.
            assert await workspace.open_path("two.md")
            await sweep_editor((79, 40))
    await workspace.shutdown()
    replica.close()


@asynccontextmanager
async def _library_folder_files(tmp_path: Path, size: tuple[int, int]):
    """Open Library ▸ Notes ▸ Folder files on the real screen at ``size``.

    Yields ``(pilot, screen, workspace, shell)`` once the workspace has
    mounted, with ``one.md`` and ``gone.md`` in the linked folder.
    """
    root = tmp_path / "notes"
    root.mkdir()
    (root / "one.md").write_text("first", encoding="utf-8")
    (root / "gone.md").write_text("gone", encoding="utf-8")
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica_path=tmp_path / "owned.sqlite",
        poll_interval=10,
        autosave_delay=30,
    )
    app = _build_test_app()
    _seed_conversations(
        app,
        _two_conversations(),
        notes=[{"title": "Database note", "id": "db-note-1"}],
    )
    screen = LibraryScreen(app, file_notes_workspace_factory=lambda: workspace)
    async with LibraryHarness(app, screen=screen).run_test(size=size) as pilot:
        await _wait_for_library_shell(screen, pilot)
        await screen._select_library_rail_row(LIBRARY_ROW_BROWSE_NOTES)
        await _wait_until(
            pilot,
            lambda: bool(screen.query("#library-notes-source-files")),
            "Notes source strip did not compose",
        )
        screen.query_one("#library-notes-source-files", Button).press()
        await _wait_until(
            pilot,
            lambda: workspace.initialized and workspace.is_mounted,
            "File Notes workspace did not mount",
        )
        shell = workspace.query_one(
            "#library-file-notes-reader-shell", LibraryAdaptiveReaderShell
        )
        yield pilot, screen, workspace, shell
    await workspace.shutdown()


_NEW_CASES = ("new", "new-create", "new-cancel", "new-escape", "new-cancel-open")


@pytest.mark.parametrize(
    "case",
    [
        "deleted",
        "open-error",
        "save-error",
        "new",
        "new-create",
        "new-cancel",
        "new-escape",
        "new-cancel-open",
        "resize-failure",
    ],
)
@pytest.mark.asyncio
async def test_file_notes_hidden_work_pane_comes_forward_on_the_library_screen(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    """TASK-38757 review: at 50 columns the navigator hides the work pane, and
    the Library screen owns the shell's layout. Selecting a deleted note, an
    open that fails, an autosave that fails after Back, and New (whose path
    form is in the work pane) each write to the work pane, so each must bring
    it forward: Restore visible and focusable, "Open failed" and "Save
    failed" painted, the path field painted and focused. Creating the file
    keeps the editor view; cancelling that New (button or Escape, with or
    without a file open) returns to the navigator with New focused. A failure
    shown beside the navigator at 65 columns stays shown after a resize to
    55; ‹ Files then still reaches the navigator, and opening another file is
    refused and brings the failure forward again."""

    def refuse(*_args: object, **_kwargs: object) -> object:
        raise PermissionError("permission denied")

    async with _library_folder_files(tmp_path, (50, 24)) as (
        pilot,
        screen,
        workspace,
        shell,
    ):
        new = workspace.query_one("#file-notes-new", Button)

        async def back_to_navigator(*, work_shown: bool) -> None:
            workspace.query_one("#file-notes-back", Button).press()
            await _wait_until(
                pilot,
                lambda: (
                    workspace.navigator_visible and shell.work.display is work_shown
                ),
                f"Back did not show the navigator (work pane shown: {work_shown})",
            )

        await _wait_until(
            pilot,
            lambda: workspace.navigator_visible and not shell.work.display,
            "the 50-column navigator did not hide its work pane",
        )
        service = workspace._service
        assert service is not None
        if case == "deleted":
            assert service.delete_file("gone.md").status == "ok"
            assert await workspace.refresh_files()
            assert workspace.select_deleted("gone.md")
            target = workspace.query_one("#file-notes-restore", Button)
            expected = "Restore"
        elif case == "open-error":
            monkeypatch.setattr(service, "open_file", refuse)
            assert not await workspace.open_path("one.md")
            target = workspace.query_one("#file-notes-action-status", Static)
            expected = "Open failed"
        elif case in {"save-error", "resize-failure"}:
            if case == "resize-failure":
                await pilot.resize_terminal(65, 24)
            assert await workspace.open_path("one.md")
            _replace_editor_text(workspace._editor_widget, "draft after Back")
            await back_to_navigator(work_shown=case == "resize-failure")
            assert workspace.save_state == "dirty"
            monkeypatch.setattr(service, "save_file", refuse)
            workspace._start_autosave()  # what the autosave timer runs
            target = workspace.query_one("#file-notes-save-status", Static)
            expected = "Save failed"
            if case == "resize-failure":
                # At 65 the failure shows beside the navigator; 55 would hide
                # the work pane, so the failure keeps it in view instead.
                await _wait_until(
                    pilot,
                    lambda: (
                        workspace.navigator_visible
                        and expected
                        in _painted_text_in_region(pilot.app, target.region)
                    ),
                    "the failure did not show beside the 65-column navigator",
                )
                await pilot.resize_terminal(55, 24)
        else:
            if case == "new-cancel-open":
                assert await workspace.open_path("one.md")
                await back_to_navigator(work_shown=False)
            new.press()
            target = workspace.query_one("#file-notes-path", Input)
            expected = "relative/path.md"

        await _wait_until(
            pilot,
            lambda: (
                workspace.editor_visible
                and shell.work.display
                and _seen_cells(target) > 0
                and expected in _painted_text_in_region(pilot.app, target.region)
            ),
            f"{case}: {expected!r} did not come forward",
        )
        if case == "resize-failure":
            # TASK-38757 re-review: an explicit ‹ Files still wins; the
            # failure stays reachable because another open is refused and
            # brings it forward again.
            await back_to_navigator(work_shown=False)
            assert not await workspace.open_path("gone.md")
            await _wait_until(
                pilot,
                lambda: (
                    workspace.editor_visible
                    and shell.work.display
                    and expected in _painted_text_in_region(pilot.app, target.region)
                ),
                "a refused open did not bring the standing failure forward",
            )
        if case == "deleted":
            assert target in screen.focus_chain
            target.focus()
            await pilot.pause()
            assert target.has_focus
        elif case in _NEW_CASES:
            await _wait_until(
                pilot, lambda: target.has_focus, "New did not focus its path field"
            )
        if case == "new-create":
            target.value = "made.md"
            workspace.query_one("#file-notes-path-submit", Button).press()
            await _wait_until(
                pilot,
                lambda: (
                    workspace.current_path == "made.md"
                    and workspace.path_task == "none"
                    and workspace.editor_visible
                    and shell.work.display
                ),
                "a created file did not stay in the editor view",
            )
        if case in {"new-cancel", "new-cancel-open"}:
            workspace.query_one("#file-notes-path-cancel", Button).press()
        elif case == "new-escape":
            await pilot.press("escape")
        if case in {"new-cancel", "new-escape", "new-cancel-open"}:
            # TASK-38757 re-review: the cancel goes back to the navigator the
            # New came from, with New focused, not to an empty work pane.
            await _wait_until(
                pilot,
                lambda: (
                    workspace.path_task == "none"
                    and workspace.navigator_visible
                    and not shell.work.display
                    and new.has_focus
                    and _seen_cells(new) > 0
                ),
                f"{case}: cancelling New did not return to the navigator",
            )
            if case == "new-cancel-open":
                assert workspace.current_path == "one.md"


@pytest.mark.parametrize("case", ["offline-back", "grip-from-editor"])
@pytest.mark.asyncio
async def test_file_notes_narrow_navigator_choice_wins_on_the_library_screen(
    tmp_path: Path,
    case: str,
) -> None:
    """TASK-38757 re-review: at 50 columns an explicit navigator choice wins.
    ‹ Files reaches the navigator during a failure with no way out in the
    editor (the folder renamed away under a draft), and the Folder files grip
    pressed in the editor view gives the navigator the stage instead of
    reopening it beside an 8-cell work pane."""
    async with _library_folder_files(tmp_path, (50, 24)) as (
        pilot,
        screen,
        workspace,
        shell,
    ):
        assert await workspace.open_path("one.md")
        await _wait_until(
            pilot,
            lambda: (
                workspace.editor_visible
                and shell.work.display
                and not shell.effective_layout.items_open
            ),
            "opening a file did not show the narrow editor",
        )
        if case == "offline-back":
            _replace_editor_text(workspace._editor_widget, "draft before offline")
            await _wait_until(
                pilot,
                lambda: workspace.save_state == "dirty",
                "the edit did not mark the draft dirty",
            )
            root = workspace.root
            assert root is not None
            root.rename(tmp_path / "renamed away")
            workspace._start_autosave()  # what the autosave timer runs
            await _wait_until(
                pilot,
                lambda: workspace.save_state in {"error", "conflict"},
                "saving into the renamed-away folder did not fail",
            )
            workspace.query_one("#file-notes-back", Button).press()
        else:
            shell.items_grip.press()
        await _wait_until(
            pilot,
            lambda: (
                workspace.navigator_visible
                and not shell.work.display
                and shell.items.region.width == 50 - 2 * shell.items_grip.grip_width
            ),
            f"{case}: the navigator did not take the narrow stage",
        )
        unseen = [
            widget.id
            for widget in screen.focus_chain
            if workspace in widget.ancestors and _seen_cells(widget) <= 0
        ]
        assert not unseen, unseen


@pytest.mark.parametrize("decade", ["40", "50", "60", "70"])
@pytest.mark.asyncio
async def test_file_notes_back_leaves_focus_on_a_visible_navigator_control(
    tmp_path: Path,
    decade: str,
) -> None:
    """TASK-38982 AC#1: ‹ Files hid itself (the navigator view drops Back) and
    nothing took focus, so it fell to None at every width 40-79 on the real
    Library screen. Now it lands on a visible control in the Files pane. One
    case per ten widths, so each stays well inside the lane's entry budget."""
    first = int(decade)
    async with _library_folder_files(tmp_path, (first + 9, 24)) as (
        pilot,
        screen,
        workspace,
        shell,
    ):
        back = workspace.query_one("#file-notes-back", Button)
        for width in range(first, first + 10):
            await pilot.resize_terminal(width, 24)
            assert await workspace.open_path("one.md"), width
            await _wait_until(
                pilot,
                lambda: workspace.editor_visible and _seen_cells(back) > 0,
                f"{width}: the narrow editor did not show ‹ Files",
            )
            back.focus()
            await pilot.pause()
            await pilot.press("enter")
            await _wait_until(
                pilot,
                lambda: (
                    workspace.navigator_visible
                    and screen.focused is not None
                    and shell.items in screen.focused.ancestors
                    and _seen_cells(screen.focused) > 0
                ),
                f"{width}: ‹ Files left focus on {screen.focused!r}",
            )


@pytest.mark.asyncio
async def test_file_notes_session_git_is_reachable_from_the_narrow_navigator(
    tmp_path: Path,
) -> None:
    """TASK-38982 AC#2: below 60 columns the navigator hides the work pane,
    which holds Manage and Session Git, so with no file open neither could be
    reached. Tab from the tree reaches a visible Manage; Enter on it and on
    Review session changes opens Session Git, all by keyboard."""
    async with _library_folder_files(tmp_path, (50, 24)) as (
        pilot,
        screen,
        workspace,
        shell,
    ):
        await _wait_until(
            pilot,
            lambda: workspace.navigator_visible and not shell.work.display,
            "the 50-column navigator did not hide its work pane",
        )
        assert workspace.current_path == ""

        async def tab_to(predicate: Callable[[Widget], bool], what: str) -> None:
            for _ in range(20):
                focused = screen.focused
                if focused is not None and predicate(focused):
                    return
                await pilot.press("tab")
                await pilot.pause()
            raise AssertionError(f"Tab never reached {what}")

        workspace.query_one("#file-notes-tree", Tree).focus()
        await pilot.pause()
        await tab_to(
            lambda widget: (
                isinstance(widget, Button)
                and str(widget.label) == "Manage"
                and _seen_cells(widget) > 0
            ),
            "a visible Manage",
        )
        await pilot.press("enter")
        entry = workspace.query_one("#file-notes-session-changes", Button)
        await _wait_until(
            pilot,
            lambda: shell.work.display and _seen_cells(entry) > 0,
            "Manage did not show Session Git",
        )
        await tab_to(lambda widget: widget is entry, "Review session changes")
        await pilot.press("enter")
        panel = workspace.query_one("#file-notes-git-panel", LibraryFileNotesGitPanel)
        await _wait_until(
            pilot,
            lambda: panel.display and _seen_cells(panel) > 0,
            "Review session changes did not open Session Git",
        )


@pytest.mark.asyncio
async def test_file_notes_failed_refresh_shows_beside_the_hidden_work_pane(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TASK-38982 AC#3: a failed background reconcile wrote "Refresh failed"
    only into the work pane, which the 50-column navigator hides. It shows on
    the authority line instead, without moving the view, and the next
    healthy pass clears it."""
    async with _library_folder_files(tmp_path, (50, 24)) as (
        pilot,
        screen,
        workspace,
        shell,
    ):
        await _wait_until(
            pilot,
            lambda: workspace.navigator_visible and not shell.work.display,
            "the 50-column navigator did not hide its work pane",
        )
        service = workspace._service
        assert service is not None
        healthy = service.reconcile

        def fail() -> object:
            raise OSError("disk went away")

        authority = workspace.query_one("#file-notes-authority", Static)
        monkeypatch.setattr(service, "reconcile", fail)
        assert not await workspace.refresh_files()  # what the poll runs
        await _wait_until(
            pilot,
            lambda: "Refresh failed"
            in _painted_text_in_region(pilot.app, authority.region),
            "the failed reconcile was not shown beside the navigator",
        )
        assert workspace.navigator_visible and not shell.work.display

        monkeypatch.setattr(service, "reconcile", healthy)
        assert await workspace.refresh_files()
        await _wait_until(
            pilot,
            lambda: "Refresh failed"
            not in _painted_text_in_region(pilot.app, authority.region),
            "the next healthy pass did not clear the failure",
        )
        assert "Refresh failed" not in _static_text(
            workspace, "#file-notes-action-status"
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(40, 20), (120, 40), (160, 45)])
async def test_library_notes_source_choices_render_and_switch_by_keyboard(
    tmp_path: Path,
    size: tuple[int, int],
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    (root / "library.md").write_text("library file", encoding="utf-8")
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica_path=tmp_path / "owned.sqlite",
        poll_interval=10,
        autosave_delay=10,
    )
    app = _build_test_app()
    _seed_conversations(
        app,
        _two_conversations(),
        notes=[{"title": "Database note", "id": "db-note-1"}],
    )
    screen = LibraryScreen(
        app,
        file_notes_workspace_factory=lambda: workspace,
    )

    async with LibraryHarness(app, screen=screen).run_test(size=size) as pilot:
        await _wait_for_library_shell(screen, pilot)
        await screen._select_library_rail_row(LIBRARY_ROW_BROWSE_NOTES)
        await _wait_until(
            pilot,
            lambda: bool(screen.query("#library-notes-source-strip")),
            "Notes source strip did not compose",
        )

        strip = screen.query_one("#library-notes-source-strip")
        separator = screen.query_one("#library-notes-source-separator")
        database = screen.query_one("#library-notes-source-database", Button)
        files = screen.query_one("#library-notes-source-files", Button)
        await _wait_until(
            pilot,
            lambda: (
                separator.region.width == 1
                and database.region.width > 0
                and files.region.width > 0
            ),
            "Notes source choices did not receive visible geometry",
        )
        assert strip.content_region.contains_region(database.region)
        assert strip.content_region.contains_region(separator.region)
        assert strip.content_region.contains_region(files.region)
        assert separator.region.width == 1
        assert str(database.label) == "Library notes"
        assert database.has_class("-selected")
        assert not database.disabled
        assert database.can_focus
        assert str(files.label) == "Folder files"
        assert not files.disabled
        assert files.can_focus

        for _ in range(60):
            if database.has_focus:
                break
            await pilot.press("tab")
        assert database.has_focus
        assert strip.content_region.contains_region(database.region)
        await pilot.press("tab")
        await _wait_until(
            pilot,
            lambda: files.has_focus,
            "Tab did not move from Database to the visible Files source",
        )
        await pilot.press("enter")
        await _wait_until(
            pilot,
            lambda: (
                screen._notes_state.source == "files"
                and workspace.initialized
                and bool(screen.query("#library-file-notes-workspace"))
            ),
            "Files source did not open from the keyboard",
        )
        shell_grid = screen.query_one("#library-shell-grid")
        rail = screen.query_one("#library-rail")
        await _wait_until(
            pilot,
            lambda: workspace.region.width > 0 and workspace.region.height > 0,
            "File Notes workspace did not receive rendered geometry",
        )
        assert shell_grid.display is True
        assert workspace.region.x >= 0
        assert workspace.region.y >= 0
        assert workspace.region.right <= screen.size.width
        assert workspace.region.bottom <= screen.size.height
        if size == (40, 20):
            assert screen._notes_state.stage == "notes"
            assert rail.display is False
            search = workspace.query_one("#file-notes-search", Input)
            for _ in range(120):
                if search.has_focus:
                    break
                await pilot.press("tab")
            assert search.has_focus
            assert search.region.right <= screen.size.width
        else:
            # TASK-19602: from 1bda754fa, a wide focused File-Notes task
            # intentionally hides the rail (the task-return control is the
            # way back); only the compact size keeps stage "rail" logic, so
            # the wide sizes assert the canvas-owns-geometry contract.
            assert rail.display is False

        await screen._select_library_rail_row(LIBRARY_ROW_BROWSE_NOTES)
        await _wait_until(
            pilot,
            lambda: (
                screen._notes_state.source == "files"
                and bool(screen.query("#library-file-notes-workspace"))
                and bool(screen.query("#library-notes-source-strip"))
            ),
            "Reselecting Notes did not retain the file-notes workspace",
        )

        strip = screen.query_one("#library-notes-source-strip")
        database = screen.query_one("#library-notes-source-database", Button)
        files = screen.query_one("#library-notes-source-files", Button)
        assert str(database.label) == "Library notes"
        assert not database.disabled
        assert str(files.label) == "Folder files"
        assert files.has_class("-selected")
        assert not files.disabled

        if size == (40, 20):
            assert strip.content_region.contains_region(database.region)
            assert strip.content_region.contains_region(files.region)
            for _ in range(240):
                if files.has_focus:
                    break
                await pilot.press("tab")
            assert files.has_focus
            assert strip.content_region.contains_region(files.region)
            await pilot.press("shift+tab")
            await _wait_until(
                pilot,
                lambda: database.has_focus,
                "Shift+Tab did not move from Files to the visible Database source",
            )
            await pilot.press("enter")
        else:
            # task-32136 (user decision 2026-09-09) supersedes TASK-19602's
            # hidden wide strip: Folder files is a MODE of Notes, so both
            # switches stay and the keyboard way back is Library notes.
            assert database.display is True
            assert files.display is True
            assert (
                screen.query_one("#library-notes-task-return", Button).display is False
            )
            for _ in range(240):
                if database.has_focus:
                    break
                await pilot.press("tab")
            assert database.has_focus
            await pilot.press("enter")
        await _wait_until(
            pilot,
            lambda: (
                screen._notes_state.source == "database"
                and bool(screen.query("#library-notes-canvas"))
            ),
            "Database source did not reopen from the keyboard",
        )
        assert (
            str(
                screen.query_one(
                    "#library-notes-source-database",
                    Button,
                ).label
            )
            == "Library notes"
        )

    await workspace.shutdown()


@pytest.mark.asyncio
async def test_file_notes_production_shell_preserves_canvas_across_breakpoints(
    tmp_path: Path,
) -> None:
    """Files stays visible, focused, and retained through shell breakpoints."""
    root = tmp_path / "notes"
    root.mkdir()
    (root / "library.md").write_text("library file", encoding="utf-8")
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica_path=tmp_path / "owned.sqlite",
        poll_interval=10,
        autosave_delay=10,
    )
    app = _build_test_app()
    _seed_conversations(
        app,
        _two_conversations(),
        notes=[{"title": "Database note", "id": "db-note-1"}],
    )
    screen = LibraryScreen(
        app,
        file_notes_workspace_factory=lambda: workspace,
    )

    async with LibraryHarness(app, screen=screen).run_test(size=(160, 45)) as pilot:
        await _wait_for_library_shell(screen, pilot)
        await screen._select_library_rail_row(LIBRARY_ROW_BROWSE_NOTES)
        await _wait_until(
            pilot,
            lambda: bool(screen.query("#library-notes-source-files")),
            "Notes source strip did not compose",
        )
        screen.query_one("#library-notes-source-files", Button).press()
        await _wait_until(
            pilot,
            lambda: workspace.initialized and workspace.is_mounted,
            "File Notes workspace did not mount",
        )
        assert await workspace.open_path("library.md")
        editor = workspace.query_one("#file-notes-editor", TextArea)
        _replace_editor_text(editor, "retained file draft")
        editor.move_cursor((0, 4))
        selection = editor.selection
        screen.set_focus(editor)
        await pilot.pause()

        for width, height in ((40, 20), (120, 40), (160, 45), (40, 20)):
            await pilot.resize_terminal(width, height)
            await _wait_until(
                pilot,
                lambda: screen._notes_state.compact is (width < 120),
                f"Library compact state did not settle at {width}x{height}",
            )
            await _wait_until(
                pilot,
                lambda: workspace.region.width > 0 and workspace.region.height > 0,
                f"File Notes lost rendered geometry at {width}x{height}",
            )

            canvas = screen.query_one("#library-canvas")
            rail = screen.query_one("#library-rail")
            assert canvas.display is True
            assert workspace is screen.query_one("#library-file-notes-workspace")
            assert workspace.query_one("#file-notes-editor", TextArea) is editor
            assert workspace.current_path == "library.md"
            assert editor.text == "retained file draft"
            assert editor.selection == selection
            assert workspace.region.x >= 0
            assert workspace.region.right <= screen.size.width
            assert workspace.region.bottom <= screen.size.height
            assert screen.focused is editor, f"editor focus lost at {width}x{height}"
            assert editor.has_focus
            assert screen.focused.visible
            assert workspace._reader_work_widget in screen.focused.ancestors_with_self
            if width < 120:
                assert screen._notes_state.stage == "notes"
                assert rail.display is False
                assert (
                    screen.query_one("#library-notes-task-return", Button).display
                    is False
                )
            else:
                # task-32136: wide Folder files keeps the strip's switches
                # instead of collapsing to the back cue.
                assert rail.display is False
                assert (
                    screen.query_one("#library-notes-task-return", Button).display
                    is False
                )
                assert screen.query_one(
                    "#library-notes-source-database", Button
                ).display
                assert screen.query_one("#library-notes-source-files", Button).display

    await workspace.shutdown()


@pytest.mark.asyncio
async def test_file_notes_authority_is_painted_and_contained_at_60x20_shell(
    tmp_path: Path,
) -> None:
    """The real Library hierarchy paints the complete pinned Files authority."""
    root = tmp_path / "notes"
    root.mkdir()
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica_path=tmp_path / "owned.sqlite",
        poll_interval=10,
    )
    app = _build_test_app()
    _seed_conversations(
        app,
        _two_conversations(),
        notes=[{"title": "Database note", "id": "db-note-1"}],
    )
    screen = LibraryScreen(app, file_notes_workspace_factory=lambda: workspace)

    async with LibraryHarness(app, screen=screen).run_test(size=(60, 20)) as pilot:
        await _wait_for_library_shell(screen, pilot)
        await screen._select_library_rail_row(LIBRARY_ROW_BROWSE_NOTES)
        await _wait_until(
            pilot,
            lambda: bool(screen.query("#library-notes-source-files")),
            "Notes source strip did not compose",
        )
        screen.query_one("#library-notes-source-files", Button).press()
        await _wait_until(
            pilot,
            lambda: workspace.initialized and workspace.is_mounted,
            "File Notes workspace did not mount",
        )
        await pilot.pause()

        authority = workspace.query_one("#file-notes-authority", Static)
        content = workspace.query_one("#file-notes-save-status", Static)
        shell_grid = screen.query_one("#library-shell-grid")
        assert authority in pilot.app.screen._compositor.visible_widgets
        assert content in pilot.app.screen._compositor.visible_widgets
        assert workspace.content_region.contains_region(authority.region)
        assert workspace.content_region.contains_region(content.region)
        assert shell_grid.content_region.contains_region(workspace.region)
        assert 0 < authority.region.height <= 2
        assert _painted_style_of_text(pilot.app, authority.region, "Folder files")
        # task-32621 AC#1: no file is open here, so the content channel no longer asserts a save for a file that does not exist. The Git channel is still this test's subject. Still painted and still contained, which is the subject.
        assert _painted_style_of_text(pilot.app, content.region, "No file open.")

    await workspace.shutdown()


@pytest.mark.parametrize(
    ("save_state", "state_copy", "next_copy"),
    (
        ("error", "Save failed", "Next: Save Copy."),
        ("conflict", "Conflict", "Next: Save Copy."),
    ),
)
@pytest.mark.asyncio
async def test_file_notes_merged_recovery_authority_paints_at_60x20_shell(
    tmp_path: Path,
    save_state: str,
    state_copy: str,
    next_copy: str,
) -> None:
    """Long save failures keep all authority facts and recovery above the fold."""
    root = tmp_path / "Research notes with a very long private directory name"
    root.mkdir()
    detail = "permission denied while writing an unusually long private filesystem path"
    owner = FileNotesSessionOwner()
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica_path=tmp_path / "owned.sqlite",
        session_owner=owner,
        poll_interval=10,
    )
    app = _build_test_app()
    _seed_conversations(
        app,
        _two_conversations(),
        notes=[{"title": "Database note", "id": "db-note-1"}],
    )
    screen = LibraryScreen(app, file_notes_workspace_factory=lambda: workspace)

    async with LibraryHarness(app, screen=screen).run_test(size=(60, 20)) as pilot:
        await _wait_for_library_shell(screen, pilot)
        await screen._select_library_rail_row(LIBRARY_ROW_BROWSE_NOTES)
        await _wait_until(
            pilot,
            lambda: bool(screen.query("#library-notes-source-files")),
            "Notes source strip did not compose",
        )
        screen.query_one("#library-notes-source-files", Button).press()
        await _wait_until(
            pilot,
            lambda: workspace.initialized and workspace.is_mounted,
            "File Notes workspace did not mount",
        )
        binding = workspace._session_binding
        assert binding is not None
        assert owner.record_change(binding, SessionChange("modified", "draft.md"))
        workspace._set_save_state(save_state, detail)
        workspace._render_session_git_label()
        await pilot.pause()

        authority = workspace.query_one("#file-notes-authority", Static)
        content = workspace.query_one("#file-notes-save-status", Static)
        shell_grid = screen.query_one("#library-shell-grid")
        painted = _painted_text_in_region(pilot.app, authority.region)
        content_painted = _painted_text_in_region(pilot.app, content.region)
        content_words = " ".join(content_painted.split())
        assert authority in pilot.app.screen._compositor.visible_widgets
        assert content in pilot.app.screen._compositor.visible_widgets
        assert workspace.content_region.contains_region(authority.region)
        assert workspace.content_region.contains_region(content.region)
        assert shell_grid.content_region.contains_region(workspace.region)
        assert 0 < authority.region.height <= 2
        assert "Folder files" in painted
        assert "Folder: Resear" in painted
        assert "name" in painted
        assert state_copy in content_words
        assert "1 session change" in painted
        assert "Git" not in painted
        assert next_copy in content_words
        assert detail not in _static_text(workspace, "#file-notes-authority")
        assert detail not in _static_text(workspace, "#file-notes-save-status")
        assert detail in _static_text(workspace, "#file-notes-save-detail")
        assert content.tooltip == detail

    await workspace.shutdown()


@pytest.mark.parametrize("root_state", ("offline", "warning"))
@pytest.mark.parametrize("save_state", ("error", "conflict"))
@pytest.mark.asyncio
async def test_file_notes_combined_non_ready_authority_matrix_paints_at_60x20(
    tmp_path: Path,
    root_state: str,
    save_state: str,
) -> None:
    """Root, save, Git, push, and recovery remain painted in two rows."""
    root = tmp_path / "Research notes with a very long private directory name"
    root.mkdir()
    owner = FileNotesSessionOwner()
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica_path=tmp_path / "owned.sqlite",
        session_owner=owner,
        poll_interval=10,
    )
    app = _build_test_app()
    _seed_conversations(
        app,
        _two_conversations(),
        notes=[{"title": "Database note", "id": "db-note-1"}],
    )
    screen = LibraryScreen(app, file_notes_workspace_factory=lambda: workspace)

    async with LibraryHarness(app, screen=screen).run_test(size=(60, 20)) as pilot:
        await _wait_for_library_shell(screen, pilot)
        await screen._select_library_rail_row(LIBRARY_ROW_BROWSE_NOTES)
        await _wait_until(
            pilot,
            lambda: bool(screen.query("#library-notes-source-files")),
            "Notes source strip did not compose",
        )
        screen.query_one("#library-notes-source-files", Button).press()
        await _wait_until(
            pilot,
            lambda: workspace.initialized and workspace.is_mounted,
            "File Notes workspace did not mount",
        )
        binding = workspace._session_binding
        assert binding is not None
        assert owner.record_change(binding, SessionChange("modified", "draft.md"))
        workspace._root_offline = root_state == "offline"
        workspace._runtime_warning = (
            "" if root_state == "offline" else "Replica recovery unavailable"
        )
        workspace._update_root_surface()
        workspace._set_save_state(
            save_state,
            "permission denied while writing a long private filesystem path",
        )

        for push_phase, push_copy in (
            ("idle", ""),
            ("checking", "Check push"),
            ("pushing", "Pushing"),
            ("needs_attention", "Push attention"),
        ):
            workspace._push_phase = push_phase
            workspace._render_session_git_label()
            await pilot.pause()

            authority = workspace.query_one("#file-notes-authority", Static)
            content = workspace.query_one("#file-notes-save-status", Static)
            authority_copy = _static_text(workspace, "#file-notes-authority")
            painted = _painted_text_in_region(pilot.app, authority.region)
            content_painted = _painted_text_in_region(pilot.app, content.region)
            content_words = " ".join(content_painted.split())
            assert 0 < authority.region.height <= 2, (
                root_state,
                save_state,
                push_phase,
            )
            assert len(authority_copy.splitlines()) <= 2
            assert all(
                cell_len(row) <= authority.region.width
                for row in authority_copy.splitlines()
            )
            assert "Folder files" in painted
            assert "Folder:" in painted
            assert (
                "Folder unavailable" if root_state == "offline" else "Folder warning"
            ) in painted
            expected_content = (
                "Conflict"
                if save_state == "conflict"
                else ("Unavailable" if root_state == "offline" else "Save failed")
            )
            assert expected_content in content_words
            # Root authority outranks lower Git activity without hiding the
            # content recovery state in its independent channel.
            assert "Git · 1" not in painted
            if push_copy:
                assert push_copy not in painted
            # TASK-38983: offline, neither Choose folder (the draft refuses
            # it) nor Save Copy (same folder) works.
            expected_next = (
                "Next: Reconnect the folder."
                if root_state == "offline"
                else "Next: Save Copy."
            )
            assert expected_next in content_words

    await workspace.shutdown()


@pytest.mark.asyncio
async def test_file_notes_failed_save_names_a_working_step_and_retries_unchanged(
    tmp_path: Path,
) -> None:
    """TASK-38983: with the folder renamed away under a failed autosave, the
    hint names a step that works (not Choose folder, which the leave guard
    refuses), a refused folder change says why on the folder row, and once
    the folder is back Retry save writes the unchanged draft."""
    root = tmp_path / "notes"
    root.mkdir()
    (root / "one.md").write_text("first", encoding="utf-8")
    other = tmp_path / "other"
    other.mkdir()
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica=replica,
        poll_interval=10,
        autosave_delay=30,
    )
    async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        assert await workspace.open_path("one.md")
        _replace_editor_text(workspace._editor_widget, "draft kept")
        await _wait_until(
            pilot, lambda: workspace.save_state == "dirty", "edit was not dirty"
        )
        away = tmp_path / "away"
        root.rename(away)
        workspace._start_autosave()  # what the autosave timer runs
        await _wait_until(
            pilot, lambda: workspace.save_state == "error", "save did not fail"
        )
        await workspace.refresh_files()  # the poll marks the folder offline
        assert workspace._root_offline is True
        status = _static_text(workspace, "#file-notes-save-status")
        assert "Next: Reconnect the folder." in status, status

        linked = workspace.root
        assert not await workspace.set_root(other)
        assert workspace.root == linked
        assert _static_text(workspace, "#file-notes-root-status") == (
            "Folder not changed · your draft is not saved yet."
        )

        away.rename(root)
        assert await workspace.refresh_files()
        assert workspace._root_offline is False
        assert "Next: Save Copy." in _static_text(workspace, "#file-notes-save-status")
        retry = workspace.query_one("#file-notes-recovery-retry", Button)
        assert retry.display and not retry.disabled
        assert str(retry.label) == "Retry save"
        retry.focus()
        await pilot.press("enter")
        await _wait_until(
            pilot, lambda: workspace.save_state == "saved", "Retry did not save"
        )
        assert (root / "one.md").read_text(encoding="utf-8") == "draft kept"
        assert workspace._editor_widget.text == "draft kept"
        assert workspace._editor_widget.has_focus, workspace.app.focused
        assert "Linked" in _static_text(workspace, "#file-notes-root-status")
        assert await workspace.set_root(other)

    await workspace.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_file_notes_retry_after_the_file_changed_on_disk_ends_in_conflict(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TASK-38983 review: Retry save re-runs the guarded save. When the file
    changed on disk after the failed save, Retry ends in Conflict and writes
    nothing; the conflict keeps Save Copy and Reload, without Retry."""
    root = tmp_path / "notes"
    root.mkdir()
    note = root / "one.md"
    note.write_text("first", encoding="utf-8")
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica=replica,
        poll_interval=10,
        autosave_delay=30,
    )
    async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        assert await workspace.open_path("one.md")
        _replace_editor_text(workspace._editor_widget, "draft kept")
        await _wait_until(
            pilot, lambda: workspace.save_state == "dirty", "edit was not dirty"
        )
        service = workspace._service
        assert service is not None
        healthy = service.save_file

        def refuse(*_args: object, **_kwargs: object) -> object:
            raise PermissionError("permission denied")

        monkeypatch.setattr(service, "save_file", refuse)
        workspace._start_autosave()  # what the autosave timer runs
        await _wait_until(
            pilot, lambda: workspace.save_state == "error", "save did not fail"
        )
        monkeypatch.setattr(service, "save_file", healthy)
        note.write_text("changed on disk", encoding="utf-8")

        retry = workspace.query_one("#file-notes-recovery-retry", Button)
        retry.focus()
        await pilot.press("enter")
        await _wait_until(
            pilot,
            lambda: workspace.save_state == "conflict",
            f"Retry did not end in Conflict ({workspace.save_state})",
        )
        await pilot.pause()
        assert note.read_text(encoding="utf-8") == "changed on disk"
        assert workspace._editor_widget.text == "draft kept"
        assert not retry.display
        assert workspace.query_one("#file-notes-recovery-save-copy", Button).display
        assert workspace.query_one("#file-notes-recovery-reload", Button).display

    await workspace.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_poll_completion_ignores_partially_detached_surface(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    (root / "open.md").write_text("first", encoding="utf-8")
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica=replica,
        poll_interval=10,
    )

    async with _WorkspaceHarness(workspace).run_test() as pilot:
        await _wait_until(
            pilot,
            lambda: workspace.initialized,
            "workspace scan did not finish",
        )
        service = workspace._service
        assert service is not None
        delayed_reconcile, reconcile_started, release_reconcile = _delayed_call(
            service.reconcile
        )
        monkeypatch.setattr(service, "reconcile", delayed_reconcile)
        refresh = asyncio.create_task(workspace.refresh_files())
        await _wait_until(
            pilot,
            reconcile_started.is_set,
            "workspace refresh did not start",
        )
        (root / "created.md").write_text("new", encoding="utf-8")
        try:
            await workspace.query_one("#file-notes-root-row").remove()
        finally:
            release_reconcile.set()

        assert not await refresh
        assert set(workspace.entries) == {"open.md"}
        assert "created.md" not in _tree_labels(
            workspace.query_one("#file-notes-tree", Tree)
        )
    replica.close()


class _ThreadPerCallExecutor(ThreadPoolExecutor):
    """Run every call on a new thread, as a busy default pool does (TASK-36531).

    A file-backed replica closes only on the thread that opened it. An idle
    pool often hands the open and the close the same thread and hides a
    leak that a loaded one shows.
    """

    def submit(self, fn, /, *args, **kwargs):
        future: Future = Future()

        def run() -> None:
            if not future.set_running_or_notify_cancel():
                return
            try:
                future.set_result(fn(*args, **kwargs))
            except BaseException as error:
                future.set_exception(error)

        threading.Thread(target=run, daemon=True).start()
        return future


@pytest.mark.asyncio
async def test_library_database_files_switch_retains_workspace_and_database_canvas(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asyncio.get_running_loop().set_default_executor(_ThreadPerCallExecutor())
    root = tmp_path / "notes"
    root.mkdir()
    (root / "library.md").write_text("library file", encoding="utf-8")
    (root / "other.md").write_text("other file", encoding="utf-8")
    replacement_root = tmp_path / "replacement"
    replacement_root.mkdir()
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica_path=tmp_path / "owned.sqlite",
        poll_interval=10,
        autosave_delay=10,
    )
    app = _build_test_app()
    _seed_conversations(
        app,
        _two_conversations(),
        notes=[{"title": "Database note", "id": "db-note-1"}],
    )
    screen = LibraryScreen(
        app,
        file_notes_workspace_factory=lambda: workspace,
    )
    host = LibraryHarness(app, screen=screen)
    save_started = threading.Event()
    release_save = threading.Event()
    open_started = threading.Event()
    release_open = threading.Event()
    detail_started = threading.Event()
    release_detail = threading.Event()

    def delayed_detail(**_kwargs):
        detail_started.set()
        release_detail.wait(5)
        return {
            "id": "db-note-1",
            "title": "Database note",
            "content": "body",
            "version": 1,
        }

    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        await _wait_for_library_shell(screen, pilot)
        await screen._select_library_rail_row(LIBRARY_ROW_BROWSE_NOTES)
        await _wait_until(
            pilot,
            lambda: bool(screen.query("#library-notes-canvas")),
            "Database Notes canvas did not compose",
        )
        assert screen.query_one("#library-rail")
        assert screen.query_one("#library-notes-source-strip")
        assert screen._notes_state.file_notes_workspace is None

        app.notes_scope_service.get_note_detail = delayed_detail
        screen._notes_state.selected_note_id = "db-note-1"
        screen._notes_state.view = "editor"
        detail_task = asyncio.create_task(
            screen._refresh_library_note_detail("db-note-1")
        )
        await _wait_until(
            pilot,
            detail_started.is_set,
            "Database detail fetch did not start",
        )
        screen.query_one("#library-notes-source-files", Button).press()
        await _wait_until(
            pilot,
            lambda: screen._notes_state.source == "files",
            "Files source handler did not run",
        )
        # The Database fetch was in flight across the switch. Release it now,
        # not after the Files mount: the product bounds a note load at
        # LIBRARY_NOTE_LOAD_DEADLINE_SECONDS (3.0 s), and under load the mount
        # and first scan alone took 3.95-4.90 s, timing the load out
        # (TASK-36531).
        release_detail.set()
        await detail_task
        assert screen._library_note_detail is not None
        assert screen._library_note_detail["id"] == "db-note-1"
        await _wait_until(
            pilot,
            lambda: bool(screen.query("#library-file-notes-workspace")),
            "Files workspace did not mount into the canvas pane",
        )
        await _wait_until(
            pilot,
            lambda: workspace.initialized and workspace._replica is not None,
            "Files workspace did not initialize",
        )
        retained = screen.query_one(
            "#library-file-notes-workspace",
            LibraryFileNotesWorkspace,
        )
        editor = retained.query_one("#file-notes-editor", TextArea)
        owned_replica = retained._replica
        assert owned_replica is not None
        owned_connection = owned_replica._connection
        assert owned_connection is not None
        assert retained is workspace
        # task-2850: Files mode renders INSIDE the same rail + canvas frame
        # every other notes view uses -- it must never blank the rail.
        assert screen.query_one("#library-rail")
        assert screen._library_note_detail["id"] == "db-note-1"
        screen._notes_state.view = "list"
        screen._notes_state.selected_note_id = None

        assert await retained.open_path("library.md")
        service = retained._service
        assert service is not None
        original_open = service.open_file

        def delayed_open(relative_path):
            if relative_path == "other.md":
                open_started.set()
                release_open.wait(5)
            return original_open(relative_path)

        monkeypatch.setattr(service, "open_file", delayed_open)
        opening = asyncio.create_task(retained.open_path("other.md"))
        await _wait_until(pilot, open_started.is_set, "slow open did not start")
        before_open = editor.text
        editor.focus()
        await pilot.press("x")
        competing_open = await retained.open_path("library.md")
        frozen_during_open = editor.read_only
        text_during_open = editor.text
        release_open.set()
        assert await opening
        monkeypatch.setattr(service, "open_file", original_open)
        assert await retained.open_path("library.md")

        screen._apply_local_source_snapshot(
            {
                "notes": ({"title": "Updated DB note", "id": "db-note-2"},),
                "media": (),
                "conversations": (),
            },
            {"notes": 1, "media": 0, "conversations": 0},
            {"notes": True, "media": True, "conversations": True},
        )
        await pilot.pause()
        assert screen.query_one("#library-file-notes-workspace") is retained
        assert retained.query_one("#file-notes-editor", TextArea) is editor

        _replace_editor_text(editor, "draft")
        await pilot.pause()
        (root / "library.md").write_text("external", encoding="utf-8")
        await retained.refresh_files()
        assert retained.save_state == "conflict"

        assert not await retained.open_path("other.md")
        assert retained.current_path == "library.md"
        assert editor.text == "draft"

        assert not await retained.set_root(replacement_root, persist=False)
        assert retained.root == root.resolve()
        assert editor.text == "draft"

        assert not await screen.flush_pending_work()
        assert screen._library_selected_row_id == LIBRARY_ROW_BROWSE_NOTES
        assert screen.query_one("#library-file-notes-workspace") is retained

        await screen._select_library_rail_row(LIBRARY_ROW_BROWSE_MEDIA)
        assert screen._library_selected_row_id == LIBRARY_ROW_BROWSE_NOTES
        assert screen.query_one("#library-file-notes-workspace") is retained
        assert editor.text == "draft"

        screen.query_one("#library-notes-source-database", Button).press()
        await pilot.pause()
        assert screen._notes_state.source == "files"
        assert screen.query_one("#library-file-notes-workspace") is retained

        await _show_maintenance_actions(retained, pilot)
        retained.query_one("#file-notes-reload", Button).press()
        await _wait_until(
            pilot,
            lambda: retained.reload_confirmation_active,
            "reload confirmation did not open before clearing the veto",
        )
        assert retained.save_state == "conflict"
        assert editor.text == "draft"
        retained.query_one("#file-notes-reload-confirm", Button).press()
        await _wait_until(
            pilot,
            lambda: (
                not retained.reload_confirmation_active
                and retained.save_state == "saved"
                and editor.text == "external"
            ),
            "confirmed reload did not clear the source-switch veto",
        )
        _replace_editor_text(editor, "saved before hiding")
        await _wait_until(
            pilot,
            lambda: retained.save_state == "dirty",
            "pre-remount edit did not become dirty",
        )
        assert await retained.flush_pending_work()
        assert (
            _static_text(retained, "#file-notes-session-changes")
            == "Review session changes (1)"
        )
        # TASK-19602: in wide terminals a focused File-Notes task hides the
        # source strip's Database button in favor of the task-return control
        # (both handlers route to _return_to_library_database_notes) --
        # press whichever is live at this width.
        database_button = screen.query_one("#library-notes-source-database", Button)
        if database_button.display:
            database_button.press()
        else:
            screen.query_one("#library-notes-task-return", Button).press()
        await _wait_until(
            pilot,
            lambda: bool(screen.query("#library-notes-canvas")),
            "Database Notes did not return",
        )
        assert screen.query_one("#library-rail")
        assert screen._local_source_records["notes"][0]["title"] == "Updated DB note"

        (root / "library.md").write_text("changed while hidden", encoding="utf-8")
        await retained.refresh_files()
        await _wait_until(
            pilot,
            lambda: editor.text == "changed while hidden",
            "retained hidden workspace did not reconcile its open file",
        )
        screen.query_one("#library-notes-source-files", Button).press()
        await _wait_until(
            pilot,
            lambda: bool(
                screen.query("#library-file-notes-workspace #file-notes-editor")
            ),
            "retained Files workspace editor did not remount",
        )
        assert screen.query_one("#library-file-notes-workspace") is retained
        assert retained.query_one("#file-notes-editor", TextArea) is editor
        assert editor.text == "changed while hidden"
        assert (
            _static_text(retained, "#file-notes-session-changes")
            == "Review session changes (1)"
        )

        original_finish = service._finish_published_file

        def delayed_finish(*args, **kwargs):
            save_started.set()
            release_save.wait(5)
            return original_finish(*args, **kwargs)

        monkeypatch.setattr(service, "_finish_published_file", delayed_finish)
        _replace_editor_text(editor, "draft across retained source")
        await _wait_until(
            pilot,
            lambda: retained.save_state == "dirty",
            "retained-source draft did not become dirty",
        )
        retained._start_autosave()
        await _wait_until(
            pilot,
            lambda: save_started.is_set() and retained.save_state == "saving",
            "retained-source save did not start",
        )
        session_key = retained._session_key
        assert retained._active
        assert screen.query_one("#library-file-notes-workspace") is retained
        release_save.set()
        await _wait_until(
            pilot,
            lambda: retained.save_state == "saved",
            "published retained-source draft was not adopted",
        )
        assert (root / "library.md").read_text(encoding="utf-8") == (
            "draft across retained source"
        )
        assert editor.text == "draft across retained source"
        assert retained._session_key == session_key
        assert retained.query_one("#file-notes-editor", TextArea) is editor
        assert not competing_open
        assert frozen_during_open
        assert text_during_open == before_open
    assert workspace._shutdown
    await workspace.shutdown()
    # TASK-36531: the connection the workspace opened is closed by its quit.
    # A closed file-backed replica reopens on its next use (b5251e9a6e), so
    # reusing the replica proves nothing; probe the retired handle instead.
    assert owned_replica._connection is None
    with pytest.raises(sqlite3.ProgrammingError):
        owned_connection.execute("SELECT 1")


@pytest.mark.asyncio
async def test_quit_closes_owned_replica_behind_a_search_in_flight(
    tmp_path: Path,
) -> None:
    """TASK-38711: a direct replica read in flight at quit cannot leak it.

    ``_core_closing`` refuses, silently, to close a file-backed replica while
    any core operation on it is in flight. The search is submitted before
    quit and enters its replica operation once quit's retention pass is done
    (that pass needs the replica's lock), and quit waits for it to be inside.
    It is released once the close has run (and was refused, on the base
    build) or is queued behind it on the replica's one owner thread.
    """
    asyncio.get_running_loop().set_default_executor(_ThreadPerCallExecutor())
    root = tmp_path / "notes"
    root.mkdir()
    (root / "note.md").write_text("findable body", encoding="utf-8")
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica_path=tmp_path / "owned.sqlite",
        poll_interval=3600,
    )
    retention_done = threading.Event()
    search_started = threading.Event()
    read_held = threading.Event()
    release_read = threading.Event()
    close_submitted = threading.Event()
    close_returned = threading.Event()
    holding = threading.local()
    held_on_owner_thread = False

    async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
        await _wait_until(
            pilot,
            lambda: workspace.initialized and workspace._replica is not None,
            "owned-replica workspace did not initialize",
        )
        owned_replica = workspace._replica
        service = workspace._service
        owner = workspace._replica_thread
        assert owned_replica is not None and service is not None
        assert owner is not None
        owned_connection = owned_replica._connection
        assert owned_connection is not None
        locked_connection = owned_replica._locked_connection
        search = owned_replica.search
        close = owned_replica.close
        retention = service.enforce_retention
        submit = owner.submit

        @contextmanager
        def held_connection():
            nonlocal held_on_owner_thread
            with locked_connection():
                if getattr(holding, "search", False):
                    held_on_owner_thread = threading.current_thread().name.startswith(
                        "file-notes-replica"
                    )
                    read_held.set()
                    assert release_read.wait(5)
                yield

        def held_search(*args, **kwargs):
            search_started.set()
            assert retention_done.wait(5)
            holding.search = True
            try:
                return search(*args, **kwargs)
            finally:
                holding.search = False

        def observed_retention():
            try:
                return retention()
            finally:
                retention_done.set()
                assert read_held.wait(5)

        def observed_close():
            try:
                close()
            finally:
                close_returned.set()

        def observed_submit(fn, /, *args, **kwargs):
            if fn == workspace._close_owned_replica:
                close_submitted.set()
            return submit(fn, *args, **kwargs)

        owned_replica._locked_connection = held_connection
        owned_replica.search = held_search
        owned_replica.close = observed_close
        service.enforce_retention = observed_retention
        owner.submit = observed_submit

        workspace._start_search("findable")
        # Quit only once the read is running; a read submitted after quit
        # began would be skipped, and the test would prove nothing.
        await _wait_until(pilot, search_started.is_set, "the search never started")
        shutdown_task = asyncio.create_task(workspace.shutdown())
        await _wait_until(pilot, read_held.is_set, "the search never held")
        await _wait_until(
            pilot,
            lambda: close_returned.is_set()
            or (close_submitted.is_set() and held_on_owner_thread),
            "quit neither closed nor queued its close",
        )
        release_read.set()
        await shutdown_task

    assert owned_replica._connection is None
    with pytest.raises(sqlite3.ProgrammingError):
        owned_connection.execute("SELECT 1")


@pytest.mark.asyncio
async def test_read_started_after_quit_cannot_reopen_owned_replica(
    tmp_path: Path,
) -> None:
    """TASK-38711: a closed file-backed replica reopens on its next use.

    A deleted-files read that captured the replica before quit (as
    ``_initialize`` does across its scan) must not be the one that reopens it.
    """
    root = tmp_path / "notes"
    root.mkdir()
    (root / "note.md").write_text("body", encoding="utf-8")
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica_path=tmp_path / "owned.sqlite",
        poll_interval=3600,
    )

    async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
        await _wait_until(
            pilot,
            lambda: workspace.initialized and workspace._replica is not None,
            "owned-replica workspace did not initialize",
        )
        owned_replica = workspace._replica
        service = workspace._service
        assert owned_replica is not None and service is not None
        await workspace.shutdown()
        assert owned_replica._connection is None

        deleted = await workspace._load_deleted_paths(
            replica=owned_replica, service=service
        )

    assert deleted == ()
    assert owned_replica._connection is None


@pytest.mark.asyncio
async def test_file_notes_focus_is_content_safe_under_production_css(
    tmp_path: Path,
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    (root / "focused.md").write_text("focus stays readable\n", encoding="utf-8")
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica=replica,
        poll_interval=10,
    )

    async with _production_workspace_context(workspace, size=(120, 40)) as pilot:
        assert await workspace.open_path("focused.md")
        workspace.query_one("#file-notes-manage", Button).press()
        await pilot.pause()

        # task-31264: $ds-focus-bg is the polarity-aware generated focus tint
        # (block-cursor-blurred-background), no longer the #51677e literal.
        focus_bg = Color.parse(
            pilot.app.theme_variables["block-cursor-blurred-background"]
        )
        buttons = (
            workspace.query_one("#file-notes-root-details", Button),
            workspace.query_one("#file-notes-choose-root", Button),
            workspace.query_one("#file-notes-session-changes", Button),
            *tuple(
                button
                for toolbar in workspace.query(".file-notes-toolbar")
                for button in toolbar.query(Button)
                if button.display
                and all(ancestor.display for ancestor in button.ancestors)
            ),
        )
        for button in buttons:
            button.focus()
            await pilot.pause()
            assert button.has_focus
            assert button.render_line(0).text.strip() == str(button.label)
            assert not button.styles.outline
            assert button.styles.background == focus_bg
            assert button.styles.text_style.bold
            assert button.styles.text_style.underline

        for selector in ("#file-notes-tree", "#file-notes-search-results"):
            tree = workspace.query_one(selector, Tree)
            tree.display = True
            tree.focus()
            await pilot.pause()
            assert tree.has_focus
            assert not tree.styles.outline
            cursor = tree.get_component_styles("tree--cursor")
            assert cursor.background == focus_bg
            assert cursor.text_style.bold
            assert cursor.text_style.underline

        for selector, widget_type in (("#file-notes-search", Input),):
            field = workspace.query_one(selector, widget_type)
            field.focus()
            await pilot.pause()
            assert field.has_focus
            assert not field.styles.outline
            assert field.styles.border.top[0] not in {"", "none"}

        assert await workspace._open_path_task("new", opener_id="file-notes-new")
        path = workspace.query_one("#file-notes-path", Input)
        path.focus()
        await pilot.pause()
        assert path.has_focus
        assert not path.styles.outline
        assert path.styles.border.top[0] not in {"", "none"}
        workspace._close_path_task()

        workspace.query_one("#file-notes-edit", Button).press()
        await pilot.pause()
        editor = workspace.query_one("#file-notes-editor", TextArea)
        workspace.query_one("#file-notes-edit", Button).focus()
        await pilot.pause()
        resting_background = editor.styles.background
        resting_region = editor.region
        editor.focus()
        await pilot.pause()
        assert editor.has_focus
        assert editor.styles.background == resting_background
        assert editor.region == resting_region
        assert all(
            edge[0] == "heavy"
            for edge in (
                editor.styles.outline_top,
                editor.styles.outline_right,
                editor.styles.outline_bottom,
                editor.styles.outline_left,
            )
        )
        assert editor.styles.border.top[0] not in {"", "none"}

    replica.close()


@pytest.mark.parametrize(
    ("editor_state", "expected_primary"),
    (
        ("normal", ("Move", "More file actions")),
        (
            "dirty",
            ("Move", "Save copy", "More file actions"),
        ),
        (
            "conflict",
            (
                "Move",
                "Reload from disk",
                "Save copy",
                "More file actions",
            ),
        ),
        (
            "error",
            (
                "Move",
                "Discard draft and reload",
                "Save copy",
                "More file actions",
            ),
        ),
        ("deleted", ("More file actions",)),
        ("protected", ("Move", "More file actions")),
        (
            "excerpt",
            (
                "Move",
                "Export exact copy",
                "More file actions",
            ),
        ),
    ),
)
@pytest.mark.asyncio
async def test_file_notes_primary_actions_follow_editor_state(
    tmp_path: Path,
    editor_state: str,
    expected_primary: tuple[str, ...],
) -> None:
    """State-critical recovery actions outrank disclosed maintenance actions."""
    root = tmp_path / "notes"
    root.mkdir()
    (root / "state.md").write_text("saved\n", encoding="utf-8")
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica=replica,
        autosave_delay=10,
        poll_interval=10,
    )

    async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        assert await workspace.open_path("state.md")

        if editor_state in {"dirty", "conflict", "error"}:
            workspace._set_save_state(editor_state)
        elif editor_state == "deleted":
            workspace._deleted_paths = ("state.md",)
            assert workspace.select_deleted("state.md")
        elif editor_state == "protected":
            workspace._opened = replace(workspace._opened, protected=True)
            workspace._update_controls()
        elif editor_state == "excerpt":
            workspace._opened = replace(
                workspace._opened,
                editable=False,
                is_excerpt=True,
                read_only_reason="large_file",
            )
            workspace._update_controls()

        assert _static_text(workspace, "#file-notes-path-label") == (
            "Target path · New / Move / Save copy"
        )
        assert _visible_primary_action_labels(workspace) == expected_primary
        assert workspace.query_one("#file-notes-new", Button).display
        assert workspace.query_one("#file-notes-delete", Button).display == (
            editor_state != "deleted"
        )
        assert workspace.query_one("#file-notes-restore", Button).display == (
            editor_state == "deleted"
        )
        expected_contextual = {
            "conflict": {
                "file-notes-compare",
                "file-notes-resolve-conflict",
                "file-notes-recovery-reload",
                "file-notes-recovery-save-copy",
            },
            "error": {
                "file-notes-recovery-retry",
                "file-notes-recovery-reload",
                "file-notes-recovery-save-copy",
            },
            "excerpt": {"file-notes-recovery-save-copy"},
            "deleted": {"file-notes-restore"},
        }.get(editor_state, set())
        actual_contextual = {
            button.id
            for button in workspace.query_one("#file-notes-contextual-actions").query(
                Button
            )
            if button.display and button.id is not None
        }
        assert actual_contextual == expected_contextual
        assert not workspace.query_one("#file-notes-maintenance-actions").display
        reload_button = workspace.query_one("#file-notes-reload", Button)
        assert reload_button.parent is workspace.query_one("#file-notes-file-actions")
        if editor_state in {"dirty", "conflict", "error"}:
            assert workspace.query_one("#file-notes-save-copy", Button).display

    await workspace.shutdown()
    replica.close()


@pytest.mark.parametrize("size", ((120, 40), (40, 20)))
@pytest.mark.parametrize("save_state", ("conflict", "error"))
@pytest.mark.asyncio
async def test_reload_confirmation_keeps_target_and_save_copy_reachable(
    tmp_path: Path,
    size: tuple[int, int],
    save_state: str,
) -> None:
    """A destructive reload decision must not hide the safe copy escape hatch."""
    root = tmp_path / "notes"
    root.mkdir()
    source = root / "state.md"
    source.write_text("disk\n", encoding="utf-8")
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica=replica,
        autosave_delay=10,
        poll_interval=10,
    )

    async with _production_workspace_context(workspace, size=size) as pilot:
        assert await workspace.open_path("state.md")
        editor = workspace.query_one("#file-notes-editor", TextArea)
        _replace_editor_text(editor, "draft to preserve")
        await _wait_until(
            pilot,
            lambda: workspace.save_state == "dirty",
            "draft did not become dirty before the recovery state was injected",
        )
        workspace._set_save_state(save_state)
        path = workspace.query_one("#file-notes-path", Input)
        path.value = "saved-copy.md"
        reload_button = workspace.query_one("#file-notes-reload", Button)

        await workspace._reload_file(Button.Pressed(reload_button))
        await _wait_until(
            pilot,
            lambda: workspace.reload_confirmation_active,
            "reload confirmation did not open",
        )
        cancel = workspace.query_one("#file-notes-reload-cancel", Button)
        confirm = workspace.query_one("#file-notes-reload-confirm", Button)
        await _wait_until(
            pilot,
            lambda: cancel.has_focus,
            "reload confirmation did not focus safe Cancel",
        )
        assert str(confirm.label) == "Discard draft and load disk"
        assert confirm.display and not confirm.disabled
        assert source.read_text(encoding="utf-8") == "disk\n"
        assert editor.text == "draft to preserve"

        path_task = workspace.query_one("#file-notes-path-task")
        path_label = workspace.query_one("#file-notes-path-label", Static)
        save_copy = workspace.query_one("#file-notes-recovery-save-copy", Button)
        assert not path_task.display
        assert save_copy.display and not save_copy.disabled

        save_copy.scroll_visible(animate=False)
        await _wait_until(
            pilot,
            lambda: "Save copy" in _painted_text_in_region(pilot.app, save_copy.region),
            "contextual Save Copy did not settle into the compact paint",
        )
        save_copy.focus()
        await pilot.pause()
        assert save_copy.has_focus
        assert workspace.region.contains_region(save_copy.region)
        save_copy.press()
        await _wait_until(
            pilot,
            lambda: workspace.path_task == "save_copy" and path_task.display,
            "contextual Save Copy did not open its named path task",
        )
        path.value = "saved-copy.md"
        await pilot.pause()

        assert path_label.display and path.display
        assert _static_text(workspace, "#file-notes-path-label") == ("Save copy as")
        await pilot.pause()
        assert path.has_focus
        assert "draft" in _static_text(workspace, "#file-notes-save-status")
        for control, copy in (
            (path_label, "Save copy as"),
            (path, "saved-copy.md"),
        ):
            assert workspace.region.contains_region(control.region), (
                workspace.query_one("#file-notes-editor-pane").scroll_offset,
                workspace.query_one("#file-notes-editor-pane").max_scroll_y,
                path_task.region,
                control.region,
            )
            painted = _painted_text_in_region(pilot.app, control.region)
            assert copy in painted

        workspace.query_one("#file-notes-path-submit", Button).press()
        await _wait_until(
            pilot,
            lambda: (root / "saved-copy.md").exists(),
            "Save copy did not preserve the draft during reload confirmation",
        )
        await _wait_until(
            pilot,
            lambda: not workspace.reload_confirmation_active,
            "Save copy did not dismiss the reload confirmation",
        )
        assert (root / "saved-copy.md").read_text(encoding="utf-8") == (
            "draft to preserve\n"
        )
        assert source.read_text(encoding="utf-8") == "disk\n"
        assert not workspace.reload_confirmation_active

    await workspace.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_file_notes_discloses_actions_by_editor_state_and_redirects_focus(
    tmp_path: Path,
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    (root / "state.md").write_text("saved\n", encoding="utf-8")
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica=replica,
        autosave_delay=10,
        poll_interval=10,
    )

    async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        assert workspace.work_mode == "edit"
        assert workspace.query_one("#file-notes-new", Button).display
        assert tuple(
            button.id
            for button in workspace.query_one("#file-notes-mode-controls").query(Button)
        ) == ("file-notes-edit", "file-notes-manage")

        assert await workspace.open_path("state.md")
        workspace.query_one("#file-notes-manage", Button).press()
        await pilot.pause()
        assert workspace.work_mode == "manage"
        assert _visible_primary_action_labels(workspace) == (
            "Move",
            "More file actions",
        )
        assert workspace.query_one("#file-notes-delete", Button).display

        delete = workspace.query_one("#file-notes-delete", Button)
        editor = workspace.query_one("#file-notes-editor", TextArea)
        delete.focus()
        await pilot.pause()
        assert delete.has_focus
        workspace.query_one("#file-notes-edit", Button).press()
        await pilot.pause()
        assert workspace.work_mode == "edit"
        assert editor.has_focus
        with workspace._hold_path_transition() as transition:
            assert transition is not None
            await pilot.pause()
            assert editor.has_focus
        await pilot.pause()
        assert editor.has_focus

        _replace_editor_text(editor, "dirty recovery")
        await _wait_until(
            pilot,
            lambda: workspace.save_state == "dirty",
            "draft did not disclose recovery action",
        )
        workspace.query_one("#file-notes-manage", Button).press()
        await pilot.pause()
        assert _visible_primary_action_labels(workspace) == (
            "Move",
            "Save copy",
            "More file actions",
        )
        assert workspace.query_one("#file-notes-new", Button).display
        assert workspace.query_one("#file-notes-delete", Button).display

        assert await workspace.flush_pending_work()
        delete.focus()
        delete.press()
        await _wait_until(
            pilot,
            lambda: str(delete.label) == "Confirm delete",
            "delete confirmation did not arm",
        )
        assert _static_text(workspace, "#file-notes-action-status") == (
            "Activate Delete again to confirm."
        )
        assert delete.display and delete.has_focus
        delete.press()
        restore = workspace.query_one("#file-notes-restore", Button)
        await _wait_until(
            pilot,
            lambda: restore.display and workspace._selected_deleted_path == "state.md",
            "delete did not project tombstone actions",
        )
        assert workspace.work_mode == "edit"
        assert workspace.query_one("#file-notes-new", Button).display
        assert restore.display
        assert restore.region.width > 0
        await _wait_until(
            pilot,
            lambda: workspace.app.focused is not None,
            "focus did not redirect after delete",
        )
        focused = workspace.app.focused
        assert focused is not None
        assert not delete.has_focus
        assert focused.display

        with workspace._hold_path_transition() as transition:
            assert transition is not None
            guarded_buttons = tuple(
                workspace.query_one(f"#{action_id}", Button)
                for action_id in (
                    "file-notes-new",
                    "file-notes-move",
                    "file-notes-delete",
                    "file-notes-restore",
                    "file-notes-compare",
                    "file-notes-resolve-conflict",
                    "file-notes-protect",
                    "file-notes-reload",
                    "file-notes-save-copy",
                    "file-notes-recovery-save-copy",
                    "file-notes-recovery-reload",
                    "file-notes-refresh",
                    "file-notes-maintenance-toggle",
                )
            )
            assert all(button.disabled for button in guarded_buttons)
            assert (
                "temporarily unavailable"
                in _static_text(
                    workspace,
                    "#file-notes-action-status",
                ).lower()
            )

    replica.close()


@pytest.mark.parametrize("size", ((120, 40), (40, 20), (211, 44), (235, 52)))
@pytest.mark.asyncio
@pytest.mark.allow_network
async def test_file_notes_delete_is_spatially_separated_from_new(
    tmp_path: Path,
    size: tuple[int, int],
) -> None:
    """Verify Delete stays away from the routine New action.

    Args:
        tmp_path: Temporary directory used as the File Notes root.
        size: Terminal width and height used to exercise the responsive layout.
    """
    root = tmp_path / "notes"
    root.mkdir()
    (root / "safety.md").write_text("keep me\n", encoding="utf-8")
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica=replica,
        autosave_delay=10,
        poll_interval=10,
    )

    async with _WorkspaceHarness(workspace).run_test(size=size) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        assert await workspace.open_path("safety.md")
        workspace.query_one("#file-notes-manage", Button).press()
        await pilot.pause()
        await pilot.pause()

        toolbar = workspace.query_one("#file-notes-file-actions")
        navigator = workspace.query_one("#file-notes-navigator")
        manage = workspace.query_one("#file-notes-manage-region")
        new = workspace.query_one("#file-notes-new", Button)
        delete = workspace.query_one("#file-notes-delete", Button)
        spacer = workspace.query_one("#file-notes-delete-spacer", Static)
        button_ids = [button.id for button in toolbar.query(Button) if button.display]

        assert button_ids == [
            "file-notes-move",
            "file-notes-maintenance-toggle",
        ]
        assert navigator.query_one("#file-notes-new", Button) is new
        assert manage.query_one("#file-notes-delete", Button) is delete
        assert new not in tuple(toolbar.query(Button))
        assert delete not in tuple(toolbar.query(Button))
        assert new.display and delete.display
        assert str(new.label) == "New"
        assert delete.render_line(0).text.strip() == "Delete"
        if size[0] >= 120:
            assert not workspace.has_class("-stack-editor-actions")
            assert spacer.display
            # TASK-38757 review: every cell of New inside its header row's clip.
            assert new.region.width >= len("New")
            assert _seen_cells(new) == new.region.width
            assert delete.region.width > 0
            assert not new.region.overlaps(delete.region)
        else:
            assert workspace.has_class("-stack-editor-actions")
            assert not spacer.display
            assert not workspace.navigator_visible
            assert workspace.editor_visible
            assert new.region.width == 0
            delete.scroll_visible(animate=False)
            await pilot.pause()
            assert workspace.region.contains_region(delete.region)
            assert delete.region.width >= len("Delete")

    replica.close()


@pytest.mark.asyncio
async def test_disabled_file_notes_actions_carry_marker_and_visible_recovery(
    tmp_path: Path,
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    (root / "state.md").write_text("saved\n", encoding="utf-8")
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica=replica,
        autosave_delay=10,
        poll_interval=10,
    )

    async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        assert await workspace.open_path("state.md")

        with workspace._hold_path_transition() as transition:
            assert transition is not None
            await pilot.pause()
            new_button = workspace.query_one("#file-notes-new", Button)
            assert new_button.disabled and new_button.display
            assert str(new_button.label).startswith(
                f"{LIBRARY_DISABLED_ACTION_MARKER} "
            )
            busy_reason = _static_text(workspace, "#file-notes-action-status")
            assert "temporarily unavailable" in busy_reason.lower()
            assert "wait" in busy_reason.lower()

        panel, check_remote = _show_disabled_git_result(workspace)
        await pilot.pause()
        assert panel.display
        assert check_remote.display and check_remote.disabled
        assert str(check_remote.label).startswith(f"{LIBRARY_DISABLED_ACTION_MARKER} ")
        reason = panel.query_one("#file-notes-git-push-result-reason")
        assert reason.display
        assert "Restore network access" in str(reason.renderable)
        assert "Check remote again" in str(reason.renderable)

    replica.close()


# TASK-38695: all 72 themes took 105-123 s in one test, over the UI lane's
# 30 s per-entry budget; each group checks every eighth theme.
_CONTRAST_THEME_GROUPS = (0, 1, 2, 3, 4, 5, 6, 7)


@pytest.mark.asyncio
@pytest.mark.parametrize("group", _CONTRAST_THEME_GROUPS)
async def test_disabled_file_notes_actions_meet_contrast_in_every_shipped_theme(
    tmp_path: Path,
    group: int,
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    (root / "contrast.md").write_text("saved\n", encoding="utf-8")
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica=replica,
        autosave_delay=10,
        poll_interval=10,
    )
    theme_names = tuple(
        dict.fromkeys(
            ("textual-dark", "textual-light", *(theme.name for theme in ALL_THEMES))
        )
    )

    async with _production_workspace_context(workspace, size=(120, 40)) as pilot:
        assert await workspace.open_path("contrast.md")
        workspace.query_one("#file-notes-manage", Button).press()
        await pilot.pause()
        with workspace._hold_path_transition() as transition:
            assert transition is not None
            panel, git_button = _show_disabled_git_result(workspace)
            await pilot.pause()
            workspace_button = workspace.query_one("#file-notes-move", Button)
            workspace_reason = workspace.query_one("#file-notes-action-status")
            git_reason = panel.query_one("#file-notes-git-push-result-reason")

            for theme_name in theme_names[group :: len(_CONTRAST_THEME_GROUPS)]:
                pilot.app.theme = theme_name
                workspace._navigator_mode = "files"
                workspace._narrow_view = "editor"
                workspace._apply_responsive_layout(workspace.size.width)
                await pilot.pause()
                await pilot.pause()
                assert workspace_button.disabled and workspace_button.display
                assert workspace_button.styles.opacity == 1.0
                workspace_label = str(workspace_button.label)
                assert workspace_label.startswith(f"{LIBRARY_DISABLED_ACTION_MARKER} ")
                _assert_legible_painted_text(
                    pilot.app,
                    workspace_button,
                    workspace_label,
                    theme_name=theme_name,
                )
                _assert_legible_painted_text(
                    pilot.app,
                    workspace_reason,
                    "File operation in progress",
                    theme_name=theme_name,
                )

                workspace._navigator_mode = "git"
                workspace._narrow_view = "navigator"
                workspace._apply_responsive_layout(workspace.size.width)
                await pilot.pause()
                assert git_button.disabled and git_button.display
                assert git_button.styles.opacity == 1.0
                git_label = str(git_button.label)
                assert git_label.startswith(f"{LIBRARY_DISABLED_ACTION_MARKER} ")
                _assert_legible_painted_text(
                    pilot.app,
                    git_button,
                    f"{LIBRARY_DISABLED_ACTION_MARKER} Check",
                    theme_name=theme_name,
                )
                _assert_legible_painted_text(
                    pilot.app,
                    git_reason,
                    "Restore network access",
                    theme_name=theme_name,
                )

    replica.close()


@pytest.mark.asyncio
async def test_disabled_file_notes_actions_keep_legibility_at_40_columns(
    tmp_path: Path,
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    (root / "compact.md").write_text("saved\n", encoding="utf-8")
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica=replica,
        autosave_delay=10,
        poll_interval=10,
    )

    async with _CssTrueWorkspaceHarness(workspace).run_test(size=(40, 20)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        assert await workspace.open_path("compact.md")
        workspace.query_one("#file-notes-manage", Button).press()
        await pilot.pause()
        with workspace._hold_path_transition() as transition:
            assert transition is not None
            workspace._narrow_view = "editor"
            workspace._apply_responsive_layout(workspace.size.width)
            await pilot.pause()
            workspace_button = workspace.query_one("#file-notes-move", Button)
            workspace_reason = workspace.query_one("#file-notes-action-status")

            for theme_name in (
                "textual-dark",
                "textual-light",
                "high_contrast_yellow_black",
            ):
                pilot.app.theme = theme_name
                workspace_button.scroll_visible(animate=False)
                await pilot.pause()
                label = str(workspace_button.label)
                _assert_legible_painted_text(
                    pilot.app,
                    workspace_button,
                    label,
                    theme_name=theme_name,
                )
                workspace_reason.scroll_visible(animate=False)
                await pilot.pause()
                _assert_legible_painted_text(
                    pilot.app,
                    workspace_reason,
                    "File operation in progress",
                    theme_name=theme_name,
                )

            panel, git_button = _show_disabled_git_result(workspace)
            git_reason = panel.query_one("#file-notes-git-push-result-reason")
            git_reason.scroll_visible(animate=False)
            await pilot.pause()
            for theme_name in (
                "textual-dark",
                "textual-light",
                "high_contrast_yellow_black",
            ):
                pilot.app.theme = theme_name
                git_button.scroll_visible(animate=False)
                await pilot.pause()
                label = str(git_button.label)
                _assert_legible_painted_text(
                    pilot.app,
                    git_button,
                    f"{LIBRARY_DISABLED_ACTION_MARKER} Check",
                    theme_name=theme_name,
                )
                git_reason.scroll_visible(animate=False)
                await pilot.pause()
                _assert_legible_painted_text(
                    pilot.app,
                    git_reason,
                    "Restore network access",
                    theme_name=theme_name,
                )

    replica.close()


@pytest.mark.parametrize("size", ((160, 45), (120, 40), (64, 28), (40, 20)))
@pytest.mark.asyncio
async def test_file_notes_disclosed_actions_fit_wide_and_compact_layouts(
    tmp_path: Path,
    size: tuple[int, int],
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    (root / "layout.md").write_text("layout\n", encoding="utf-8")
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica=replica,
        autosave_delay=10,
        poll_interval=10,
    )

    async with _WorkspaceHarness(workspace).run_test(size=size) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        assert await workspace.open_path("layout.md")
        _replace_editor_text(
            workspace.query_one("#file-notes-editor", TextArea),
            "recovery layout",
        )
        await _wait_until(
            pilot,
            lambda: workspace.save_state == "dirty",
            "recovery action did not appear",
        )
        workspace.query_one("#file-notes-manage", Button).press()
        await pilot.pause()
        assert workspace.work_mode == "manage"
        assert workspace.editor_visible
        _assert_visible_editor_actions_fit(workspace)

        workspace._set_delete_confirmation("layout.md")
        await pilot.pause()
        _assert_visible_editor_actions_fit(workspace)

    replica.close()


@pytest.mark.parametrize("size", ((120, 40), (40, 20)))
@pytest.mark.asyncio
async def test_production_folder_files_path_and_recovery_actions_are_painted(
    tmp_path: Path,
    size: tuple[int, int],
) -> None:
    """The shipped Library hierarchy keeps compact recovery controls reachable."""
    root = tmp_path / "notes"
    root.mkdir()
    (root / "layout.md").write_text("layout\n", encoding="utf-8")
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica=replica,
        autosave_delay=10,
        poll_interval=10,
    )

    async with _production_workspace_context(workspace, size=size) as pilot:
        assert await workspace.open_path("layout.md")
        workspace._set_save_state("conflict", "file changed on disk")
        await pilot.pause()

        recovery_copy = workspace.query_one(
            "#file-notes-recovery-save-copy",
            Button,
        )
        recovery_copy.press()
        await _wait_until(
            pilot,
            lambda: workspace.path_task == "save_copy",
            "contextual Save Copy did not open its named path task",
        )
        path_label = workspace.query_one("#file-notes-path-label", Static)
        path = workspace.query_one("#file-notes-path", Input)
        await pilot.pause()
        assert path.has_focus
        assert _static_text(workspace, "#file-notes-path-label") == "Save copy as"
        assert path_label.region.bottom <= path.region.y
        assert workspace.region.contains_region(path_label.region)
        assert workspace.region.contains_region(path.region)
        painted_label = _painted_text_in_region(pilot.app, path_label.region)
        assert "Save copy as" in painted_label
        workspace.query_one("#file-notes-path-cancel", Button).press()
        await _wait_until(
            pilot,
            lambda: workspace.path_task == "none",
            "Cancel did not close the named Save Copy task",
        )

        workspace.query_one("#file-notes-manage", Button).press()
        await pilot.pause()
        assert workspace.work_mode == "manage"

        for selector, expected_label in (
            ("#file-notes-move", "Move"),
            ("#file-notes-reload", "Reload from disk"),
            ("#file-notes-save-copy", "Save copy"),
            ("#file-notes-delete", "Delete"),
            ("#file-notes-maintenance-toggle", "More file actions"),
        ):
            button = workspace.query_one(selector, Button)
            assert button.display and not button.disabled
            button.scroll_visible(animate=False)
            await pilot.pause()
            button.focus()
            await pilot.pause()
            assert button.has_focus
            assert workspace.region.contains_region(button.region), (
                selector,
                button.region,
                workspace.region,
                workspace.classes,
                button.parent.region if button.parent is not None else None,
            )
            assert expected_label in _painted_text_in_region(
                pilot.app,
                button.region,
            )

    await workspace.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_production_compact_folder_files_disclosure_and_states_are_painted(
    tmp_path: Path,
) -> None:
    """The 40-column product path paints disclosed and contextual actions."""
    root = tmp_path / "notes"
    root.mkdir()
    (root / "states.md").write_text("states\n", encoding="utf-8")
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica=replica,
        autosave_delay=10,
        poll_interval=10,
    )

    async with _production_workspace_context(workspace, size=(40, 20)) as pilot:
        assert await workspace.open_path("states.md")
        opened = workspace.current_document
        assert opened is not None

        workspace.query_one("#file-notes-manage", Button).press()
        await pilot.pause()
        toggle = workspace.query_one("#file-notes-maintenance-toggle", Button)
        toggle.focus()
        await pilot.press("enter")
        await _wait_until(
            pilot,
            lambda: workspace.query_one("#file-notes-maintenance-actions").display,
            "More file actions did not disclose compact maintenance actions",
        )
        for selector, label in (
            ("#file-notes-reload", "Reload"),
            ("#file-notes-protect", "Protect"),
            ("#file-notes-refresh", "Refresh"),
        ):
            action = workspace.query_one(selector, Button)
            assert action.display and not action.disabled
            await pilot.press("tab")
            await pilot.pause()
            assert action.has_focus
            assert workspace.region.contains_region(action.region)
            assert label in _painted_text_in_region(pilot.app, action.region)

        workspace._opened = replace(opened, protected=True)
        workspace._update_controls()
        unprotect = workspace.query_one("#file-notes-protect", Button)
        unprotect.scroll_visible(animate=False)
        await pilot.pause()
        unprotect.focus()
        await pilot.pause()
        assert "Unprotect" in _painted_text_in_region(
            pilot.app,
            unprotect.region,
        )

        workspace._maintenance_expanded = False
        workspace._opened = replace(
            opened,
            editable=False,
            is_excerpt=True,
            read_only_reason="large_file",
        )
        workspace._update_controls()
        export = workspace.query_one("#file-notes-save-copy", Button)
        export.scroll_visible(animate=False)
        await pilot.pause()
        export.focus()
        await pilot.pause()
        assert export.display and not export.disabled and export.has_focus
        assert "Export exact copy" in _painted_text_in_region(
            pilot.app,
            export.region,
        )

        workspace._opened = opened
        workspace._set_save_state("conflict")
        workspace.query_one("#file-notes-edit", Button).press()
        await pilot.pause()
        resolve = workspace.query_one("#file-notes-resolve-conflict", Button)
        resolve.press()
        await _wait_until(
            pilot,
            lambda: workspace.conflict_resolution_active,
            "compact conflict resolution did not open",
        )
        for selector, label in (
            ("#file-notes-resolution-keep", "Keep editing"),
            ("#file-notes-resolution-save-new", "Save draft as new note"),
            ("#file-notes-resolution-discard", "Discard draft and load disk"),
        ):
            action = workspace.query_one(selector, Button)
            action.scroll_visible(animate=False)
            await pilot.pause()
            action.focus()
            await pilot.pause()
            assert action.has_focus
            assert workspace.region.contains_region(action.region)
            assert str(action.label) == label
            assert action.render().plain == label
            painted_label = _painted_text_in_region(
                pilot.app,
                action.region,
            ).strip()
            assert painted_label
            assert label.startswith(painted_label)

        workspace._set_conflict_resolution(False)
        workspace.query_one("#file-notes-manage", Button).press()
        await pilot.pause()
        workspace._deleted_paths = ("states.md",)
        assert workspace.select_deleted("states.md")
        assert workspace.work_mode == "edit"
        restore = workspace.query_one("#file-notes-restore", Button)
        restore.scroll_visible(animate=False)
        await pilot.pause()
        restore.focus()
        await pilot.pause()
        assert restore.display and not restore.disabled and restore.has_focus
        assert workspace.region.contains_region(restore.region)
        assert "Restore" in _painted_text_in_region(pilot.app, restore.region)

    await workspace.shutdown()
    replica.close()


@pytest.mark.asyncio
async def test_file_notes_large_navigators_publish_bounded_keyboard_pages(
    tmp_path: Path,
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    workspace = LibraryFileNotesWorkspace(root=root, replica=None, poll_interval=10)
    sibling_entries = tuple(
        FileNoteEntry(
            relative_path=f"note-{index:04d}.md",
            size=1,
            mtime_ns=index,
            content_hash=str(index),
            editable=True,
        )
        for index in range(5_000)
    )

    async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        workspace._adopt_scan_state(ScanResult("ok", sibling_entries), ())
        started = perf_counter()
        workspace._rebuild_tree()
        publication_seconds = perf_counter() - started
        tree = workspace.query_one("#file-notes-tree", Tree)

        assert publication_seconds < 0.1
        assert _tree_node_count(tree) <= workspace_module.FILE_TREE_BATCH_SIZE + 2
        await pilot.pause()
        load_more = next(
            node
            for node in tree.root.children
            if getattr(node.label, "plain", str(node.label)).startswith("Load more")
        )
        first_count = len(tree.root.children)
        tree.focus()
        tree.move_cursor(load_more)
        await pilot.pause()
        assert tree.cursor_node is load_more
        await pilot.press("enter")
        await _wait_until(
            pilot,
            lambda: len(tree.root.children) > first_count,
            "keyboard Load more did not append the next bounded batch",
        )
        assert (
            len(tree.root.children) <= (2 * workspace_module.FILE_TREE_BATCH_SIZE) + 1
        )
        assert tree.has_focus

        search_paths = tuple(f"result-{index:04d}.md" for index in range(5_000))
        started = perf_counter()
        workspace._rebuild_search_results(search_paths)
        search_seconds = perf_counter() - started
        search = workspace.query_one("#file-notes-search-results", Tree)
        assert search_seconds < 0.1
        assert _tree_node_count(search) <= workspace_module.FILE_TREE_BATCH_SIZE + 2


@pytest.mark.asyncio
async def test_file_notes_deep_tree_materializes_only_expanded_levels(
    tmp_path: Path,
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    workspace = LibraryFileNotesWorkspace(root=root, replica=None, poll_interval=10)
    deep_path = "/".join(f"folder-{index:04d}" for index in range(500))
    entry = FileNoteEntry(
        relative_path=f"{deep_path}/note.md",
        size=1,
        mtime_ns=1,
        content_hash="hash",
        editable=True,
    )

    async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        started = perf_counter()
        assert workspace._apply_scan(ScanResult("ok", (entry,)), ())
        publication_seconds = perf_counter() - started
        tree = workspace.query_one("#file-notes-tree", Tree)
        assert publication_seconds < 0.1
        assert _tree_node_count(tree) == 2

        first_folder = tree.root.children[0]
        first_folder.expand()
        await _wait_until(
            pilot,
            lambda: bool(first_folder.children),
            "expanding a folder did not materialize its next level",
        )
        assert _tree_node_count(tree) == 3


@pytest.mark.parametrize("size", ((120, 40), (40, 20)))
@pytest.mark.asyncio
async def test_large_file_uses_labeled_excerpt_and_exports_exact_disk_bytes(
    tmp_path: Path,
    size: tuple[int, int],
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    content = "x" * (INTERACTIVE_FILE_CHARS + 1)
    source = root / "large.md"
    source.write_text(content, encoding="utf-8")
    workspace = LibraryFileNotesWorkspace(root=root, replica=None, poll_interval=10)

    async with _WorkspaceHarness(workspace).run_test(size=size) as pilot:
        await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
        assert await workspace.open_path(source.name)
        await pilot.pause()

        opened = workspace.current_document
        assert opened is not None and opened.is_excerpt
        editor = workspace.query_one("#file-notes-editor", TextArea)
        preview = workspace.query_one("#file-notes-preview-status", Static)
        export = workspace.query_one("#file-notes-save-copy", Button)
        assert editor.read_only
        assert editor.text == content[:LARGE_FILE_EXCERPT_CHARS]
        assert len(editor.text) == LARGE_FILE_EXCERPT_CHARS
        assert preview.display
        preview_copy = str(preview.renderable)
        assert "Read-only excerpt: first 100,000" in preview_copy
        assert f"{len(content):,} characters" in preview_copy
        assert f"{len(content.encode()):,} bytes" in preview_copy
        assert preview.region.right <= workspace.region.right
        assert str(export.label) == "Export exact copy"
        assert export.display and not export.disabled

        workspace.query_one("#file-notes-manage", Button).press()
        await pilot.pause()
        export.press()
        await _wait_until(
            pilot,
            lambda: workspace.path_task == "save_copy",
            "exact export did not open its named path task",
        )
        workspace.query_one("#file-notes-path", Input).value = "exact-copy.md"
        workspace.query_one("#file-notes-path-submit", Button).press()
        await _wait_until(
            pilot,
            lambda: (root / "exact-copy.md").exists(),
            "exact export did not create the destination",
        )
        assert (root / "exact-copy.md").read_bytes() == source.read_bytes()


class _PollCoverModal(ModalScreen[None]):
    """Modal cover for the TASK-22219 visibility-gate probes."""


class _PollCoverScreen(Screen[None]):
    """Plain pushed-screen cover for the TASK-22219 visibility-gate probes."""


@pytest.mark.asyncio
@pytest.mark.parametrize("cover_factory", (_PollCoverModal, _PollCoverScreen))
async def test_poll_reconcile_pauses_while_covered_and_resumes_on_return(
    tmp_path: Path,
    cover_factory: type,
) -> None:
    """TASK-22219: the poll must not walk the notes root while covered.

    Covers both cover shapes the live app stacks over Library: a pushed
    ``ModalScreen`` (dialogs, command palette) and a pushed plain ``Screen``
    (help panels). Textual 8.2.8's ``Screen.is_active`` is
    ``app.screen is self`` -- true only for the top of the stack -- so both
    covers must gate the timer fire, and popping the cover must let the very
    next tick reconcile again (the resume path IS the still-ticking timer;
    nothing needs re-arming).
    """
    root = tmp_path / "notes"
    root.mkdir()
    (root / "open.md").write_text("body", encoding="utf-8")
    workspace = LibraryFileNotesWorkspace(
        root=root,
        replica=None,
        poll_interval=0.05,
    )

    reconcile_times: list[float] = []
    real_reconcile = FileNotesService.reconcile

    def counting_reconcile(service: FileNotesService, *args, **kwargs):
        reconcile_times.append(perf_counter())
        return real_reconcile(service, *args, **kwargs)

    def poll_settled() -> bool:
        worker = workspace._poll_worker
        return worker is None or worker.is_finished

    with patch.object(FileNotesService, "reconcile", counting_reconcile):
        async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
            await _wait_until(
                pilot,
                lambda: workspace.initialized,
                "scan did not finish",
            )
            visible_baseline = len(reconcile_times)
            await _wait_until(
                pilot,
                lambda: len(reconcile_times) > visible_baseline,
                "poll did not reconcile while the screen was active",
            )

            pilot.app.push_screen(cover_factory())
            await pilot.pause()
            assert not workspace.screen.is_active
            # Let a fire admitted before the push settle, so the covered
            # window below counts only timer fires made while covered.
            await _wait_until(
                pilot,
                poll_settled,
                "in-flight poll never settled after the cover was pushed",
            )
            await pilot.pause(0.1)

            covered_baseline = len(reconcile_times)
            await pilot.pause(0.6)  # 12 poll intervals under the cover
            covered_fires = len(reconcile_times) - covered_baseline
            assert covered_fires == 0, (
                f"reconcile fired {covered_fires}x while covered by "
                f"{cover_factory.__name__}"
            )

            resume_baseline = len(reconcile_times)
            pilot.app.pop_screen()
            resumed_at = perf_counter()
            await pilot.pause()
            assert workspace.screen.is_active
            await _wait_until(
                pilot,
                lambda: len(reconcile_times) > resume_baseline,
                "poll did not resume after the cover was popped",
            )
            resume_delay = reconcile_times[resume_baseline] - resumed_at
            # The contract is "the next tick reconciles" (one 0.05s interval);
            # the bound is generous only for CI scheduling slack.
            assert resume_delay < 2.0, f"resume took {resume_delay:.3f}s"
    await workspace.shutdown()
