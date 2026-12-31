"""Inert retained-shell integration for lasting Notes sync."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import re

import pytest
from textual.app import App, ComposeResult
from textual.widgets import Button

from tldw_chatbook.Library.library_notes_lasting_sync_state import (
    LastingSyncRootRow,
    initial_lasting_sync_snapshot,
)
from tldw_chatbook.Library.library_notes_state import LibraryNotesListState
from tldw_chatbook.Notes.notes_sync_models import (
    NotesSyncAction,
    NotesSyncActionKind,
)
from tldw_chatbook.Notes.notes_sync_reconciler import ReconciliationPlan
from tldw_chatbook.Notes.notes_sync_runtime import (
    NotesSyncControlResult,
    NotesSyncRootRuntimeSnapshot,
    NotesSyncRuntimeSnapshot,
)
from tldw_chatbook.UI.Library_Modules.library_notes_sync_controller import (
    LibraryNotesSyncController,
)
from tldw_chatbook.UI.Screens.library_screen import LibraryScreen
from tldw_chatbook.Widgets.Library.library_notes_canvas import LibraryNotesCanvas
from tldw_chatbook.Widgets.Library.library_notes_sync_roots_canvas import (
    LibraryNotesSyncRootsCanvas,
)
from tldw_chatbook.Widgets import Library as library_widgets
from tldw_chatbook.app import TldwCli

#: A runtime observation token is a 64-character opaque provenance handle.
OBSERVATION_TOKEN = "b" * 64


def test_production_screen_derives_lasting_route_from_the_app_runtime() -> None:
    # Wave-8 task 2 (notes controller PR) retargeted this path census: the
    # Notes CLUSTER moved to `library_notes_controller.py`, so the handler
    # bodies this guard reads by source text now live there while the screen
    # keeps the `LibraryNotesSyncController(` construction site and the canvas
    # imports. Recipe SS3 requires a hardcoded-file-path census to be retargeted
    # in the SAME PR stage that moved the code -- unlike every other bypass
    # shape it ships RED at the move boundary rather than staying silently
    # green. The invariant is unchanged; only the file it is read from is.
    source = Path("tldw_chatbook/UI/Screens/library_screen.py").read_text(
        encoding="utf-8"
    )
    cluster_source = Path(
        "tldw_chatbook/UI/Library_Modules/library_notes_controller.py"
    ).read_text(encoding="utf-8")

    controller_source = Path(
        "tldw_chatbook/UI/Library_Modules/library_notes_sync_controller.py"
    ).read_text(encoding="utf-8")
    # TASK-21112: availability still derives from the runtime snapshot;
    # 'not_configured' (boot-deferred) also offers first-time setup.
    assert "runtime.snapshot().status in _SETUP_READY_STATUSES" in controller_source
    assert "lasting_available=" not in source
    assert "lasting_available=" not in cluster_source
    assert "LibraryNotesAddFromFilesCanvas" in cluster_source
    assert "LibraryNotesSyncRootsCanvas" in cluster_source
    assert "LibraryNotesSyncController(" in source
    assert "self._library_notes_sync_controller.choose_relationship" in cluster_source


@pytest.mark.asyncio
async def test_production_notes_canvas_replaces_legacy_entry_points_at_cutover() -> (
    None
):
    """The Notes list offers the two lasting-sync entry points, not the old one."""

    class _Host(App[None]):
        CSS_PATH = [*TldwCli.CSS_PATH, *LibraryScreen.CSS_PATH]

        def compose(self) -> ComposeResult:
            yield LibraryNotesCanvas(
                LibraryNotesListState(
                    rows=(),
                    header_copy="Notes (1)",
                    status_copy="",
                    empty_copy="",
                    total_count=1,
                ),
                lasting_sync_snapshot=replace(
                    initial_lasting_sync_snapshot(lasting_available=True),
                    roots=(
                        LastingSyncRootRow(
                            root_id="root-1",
                            display_name="Vault",
                            status="active",
                            next_action="sync_now",
                            status_label="Active",
                            next_action_label="Check changes",
                        ),
                    ),
                ),
                pane_width=120,
            )

    app = _Host()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        for button_id, label in (
            ("library-notes-add-from-files", "Add from files…"),
            ("library-notes-manage-sync-folders", "Manage sync folders"),
        ):
            button = app.query_one(f"#{button_id}", Button)
            assert button.label.plain == label
            assert not button.disabled
            assert button in app.screen._compositor.visible_widgets
        assert not app.query("#library-notes-sync-open")


def test_relationship_chooser_reuses_the_one_existing_import_controller() -> None:
    screen_source = Path("tldw_chatbook/UI/Screens/library_screen.py").read_text(
        encoding="utf-8"
    )
    controller_source = Path(
        "tldw_chatbook/UI/Library_Modules/library_notes_sync_controller.py"
    ).read_text(encoding="utf-8")

    # Wave-8 task 2 (notes controller PR): same retarget as above -- the
    # handler that calls `choose_relationship(` moved to
    # `library_notes_controller.py`, and the "no second import controller"
    # half is asserted over BOTH files so the invariant cannot be satisfied by
    # the name simply having left the file this guard used to read.
    cluster_source = Path(
        "tldw_chatbook/UI/Library_Modules/library_notes_controller.py"
    ).read_text(encoding="utf-8")

    assert controller_source.count("self._import_controller.begin_selection()") == 1
    assert "choose_relationship(" in cluster_source
    assert "_begin_library_notes_import_once" not in screen_source
    assert "_begin_library_notes_import_once" not in cluster_source


def test_library_widget_package_preserves_existing_exports_and_adds_sync_canvases() -> (
    None
):
    expected = {
        "LibraryNotesCanvas",
        "LibraryRail",
        "LibraryNotesAddFromFilesCanvas",
        "LibraryNotesSyncRootsCanvas",
    }

    assert expected <= set(library_widgets.__all__)
    assert all(hasattr(library_widgets, name) for name in expected)


@pytest.mark.asyncio
async def test_mounted_production_projection_is_inert_and_names_nearest_valid_action() -> (
    None
):
    screen = LibraryScreen(SimpleNamespace(app_config={}))

    class _Host(App[None]):
        CSS_PATH = TldwCli.CSS_PATH

        def compose(self) -> ComposeResult:
            yield LibraryNotesCanvas(
                mode="lasting_add",
                lasting_sync_snapshot=screen._notes_state.lasting_sync_snapshot,
                compact=True,
            )

    app = _Host()
    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        assert screen._notes_state.lasting_sync_snapshot.lasting_available is False
        keep = app.query_one("#notes-add-keep-synced", Button)
        assert keep.disabled is False
        # task-32545 AC#3: was the bare word "Unavailable" (from
        # "Unavailable until the reviewed lasting-sync cutover"), which a
        # reader could not act on. The nearest valid action is the pin.
        painted = " ".join(
            re.sub(r"<[^>]+>", "", app.export_screenshot(simplify=True))
            .replace("&#160;", " ")
            .split()
        )
        assert "Nearest valid action: Import once" in painted
        import_once = app.query_one("#notes-add-import-once", Button)
        assert import_once.label.plain == "Import once"
        assert import_once in app.screen._compositor.visible_widgets
        assert app.focused is import_once
        back = app.query_one("#notes-sync-back", Button)
        assert back in app.screen._compositor.visible_widgets


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("result", "expected_phase", "expected_copy"),
    (
        (
            NotesSyncControlResult(True, "up_to_date", "sync_now", applied_count=2),
            "receipt",
            "2 applied · listed under Receipts",
        ),
        (
            NotesSyncControlResult(False, "failed", "review_changes"),
            "roots",
            "Failed",
        ),
    ),
)
async def test_activation_result_routes_to_truthful_receipt_or_root_recovery(
    result: NotesSyncControlResult,
    expected_phase: str,
    expected_copy: str,
) -> None:
    class _Runtime:
        def __init__(self) -> None:
            self.activation_calls: list[tuple[str, object]] = []

        async def check_root(self, root_id: str) -> ReconciliationPlan:
            return ReconciliationPlan(
                root_id=root_id,
                observation_token=OBSERVATION_TOKEN,
                safe_actions=(
                    NotesSyncAction("act-1", NotesSyncActionKind.UPDATE_NOTE, "bind-1"),
                ),
                attention=(),
                skips=(),
                managed_placement_effects=(),
                deletion_groups=(),
            )

        async def activate_root(
            self, root_id: str, authorization: object
        ) -> NotesSyncControlResult:
            self.activation_calls.append((root_id, authorization))
            return result

        def snapshot(self) -> NotesSyncRuntimeSnapshot:
            return NotesSyncRuntimeSnapshot(
                "active",
                "sync_now",
                (
                    NotesSyncRootRuntimeSnapshot(
                        "root-1", result.status, result.next_action
                    ),
                ),
            )

    class _Importer:
        def begin_selection(self) -> None:
            raise AssertionError("activation must not enter import")

    runtime = _Runtime()
    controller = LibraryNotesSyncController(
        runtime=runtime,
        import_controller=_Importer(),
    )
    # Activation is only reachable from a current, activation-typed migration
    # review that carries the runtime's own observation token; calling it from
    # the default phase short-circuits on the provenance guard and never
    # reaches the runtime (TASK-21531).
    await controller.check_migration("root-1")
    assert controller.snapshot.review.activation is True
    accepted = await controller.activate_root("root-1", OBSERVATION_TOKEN)

    # Both parameterisations must prove activation actually ran: a guard
    # short-circuit also returns False, so `accepted` alone cannot distinguish
    # the "failed" case from an activation that never happened.
    assert runtime.activation_calls == [("root-1", OBSERVATION_TOKEN)]
    assert accepted is result.accepted
    assert controller.snapshot.phase == expected_phase

    class _Host(App[None]):
        CSS_PATH = TldwCli.CSS_PATH

        def compose(self) -> ComposeResult:
            if expected_phase == "receipt":
                yield LibraryNotesCanvas(
                    mode="lasting_add",
                    lasting_sync_snapshot=controller.snapshot,
                    compact=True,
                )
            else:
                yield LibraryNotesSyncRootsCanvas(controller.snapshot)

    app = _Host()
    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        capture = app.export_screenshot(simplify=True)
        if expected_phase == "receipt":
            assert app.query_one("#notes-sync-receipt").renderable == expected_copy
        else:
            assert expected_copy in capture
        assert "No changes were applied." not in capture
        assert not app.query("#notes-sync-activate")
