"""TASK-34000.17: Notes "Add from files…" always opens on the chooser.

Review finding N-17 (notes-library-ux-review-2026-10-02): "Add from files…"
is the one door into both Import once and Keep a folder synced, and the
lasting-sync phase was set to ``choose`` exactly once, at construction.
After activating a folder, after a check that found nothing to review, after
a failed Recovery, and after leaving the Keep synced form with ‹ Notes, the
button reopened whatever page the sync controller had been left on -- a
stale receipt, a blank ``roots`` page with no way back, or the configure
form. Only a restart cleared it.

The walks here are the review's repros on the real Library stack (one real
``NotesSyncRuntimeOwner`` over a disposable profile for the activation walk;
a mounted fake runtime for the arms whose outcome a real vault cannot be
made to produce on demand: an empty manual check, a Recovery that fails, and
a check that is held open). Each test boots once.
"""

from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from textual.screen import Screen
from textual.widgets import Button

from Tests.UI.app_factory import _build_test_app
from Tests.UI.test_library_notes_files_sync_journey import (
    _isolate_actor_pack_recovery,  # noqa: F401 - autouse fixture, re-exported
    _JourneyHarness,
    _painted_text,
    _painted_widget_text,
)
from Tests.UI.test_library_shell import (
    _active_library_screen,
    _seed_conversations,
    _two_notes,
    _wait_for_condition,
    _wait_for_library_shell,
    _wait_for_selector,
)
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.Notes.note_folder_repository import LocalNoteFolderRepository
from tldw_chatbook.Notes.Notes_Library import NotesInteropService
from tldw_chatbook.Notes.notes_scope_service import NotesScopeService
from tldw_chatbook.Notes.notes_sync_models import (
    NotesSyncAction,
    NotesSyncActionKind,
    NotesSyncControlResult,
)
from tldw_chatbook.Notes.notes_sync_reconciler import ReconciliationPlan
from tldw_chatbook.Notes.notes_sync_runtime import (
    NotesSyncRootRuntimeSnapshot,
    NotesSyncRuntimeSnapshot,
    RuntimeConflictLabel,
    build_notes_sync_runtime_owner,
)
from tldw_chatbook.UI.Library_Modules import (
    library_notes_sync_controller as sync_controller,
)
from tldw_chatbook.UI.Screens.library_screen import LibraryScreen
from tldw_chatbook.Widgets.Library.library_notes_add_from_files_canvas import (
    LibraryNotesAddFromFilesCanvas,
)
from tldw_chatbook.Widgets.Library.library_notes_sync_roots_canvas import (
    LibraryNotesSyncRootsCanvas,
)

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]

_CHOOSER_SELECTORS = (
    "#notes-add-import-once",
    "#notes-add-keep-synced",
    "#notes-sync-back",
)


def _empty_plan(root_id: str) -> ReconciliationPlan:
    return ReconciliationPlan(
        root_id=root_id,
        observation_token="d" * 64,
        safe_actions=(),
        attention=(),
        skips=(),
        managed_placement_effects=(),
        deletion_groups=(),
    )


async def _open_notes(screen, pilot) -> None:
    screen.query_one("#library-row-browse-notes", Button).press()
    await _wait_for_selector(screen, pilot, "#library-notes-add-from-files")


async def _reopen_add_from_files(screen, pilot) -> None:
    """Press Add from files… and wait until the lasting canvas has painted."""

    screen.query_one("#library-notes-add-from-files", Button).press()
    controller = screen._library_notes_sync_controller

    def _canvas_settled() -> bool:
        if screen._notes_state.view != "lasting_add":
            return False
        canvases = list(screen.query(LibraryNotesAddFromFilesCanvas))
        return bool(canvases) and (
            canvases[0].snapshot.phase == controller.snapshot.phase
        )

    await _wait_for_condition(
        pilot,
        _canvas_settled,
        message="Add from files… never mounted the lasting canvas",
    )
    await pilot.pause()


def _assert_chooser(screen, host) -> None:
    """The reopened page IS the chooser: both choices, a way back, Esc named."""

    controller = screen._library_notes_sync_controller
    painted = _painted_text(host)
    context = (
        f"phase={controller.snapshot.phase!r} "
        f"status={controller.snapshot.status_line!r}\n{painted}"
    )
    for selector in _CHOOSER_SELECTORS:
        assert screen.query(selector), (
            f"{selector} is not on the reopened Add from files page:\n{context}"
        )
    # Availability is the label, not ``disabled``: the inert chooser keeps its
    # button pressable so it can explain the gate, and wears a "○" prefix.
    assert (
        str(screen.query_one("#notes-add-import-once", Button).label) == "Import once"
    )
    keep_label = str(screen.query_one("#notes-add-keep-synced", Button).label)
    assert keep_label == "Keep a folder synced", f"Keep synced is inert: {keep_label!r}"
    assert "Nothing chosen yet." in painted, context
    assert controller.snapshot.phase == "choose", context
    assert "esc" in dict(screen._library_notes_footer_shortcuts()), (
        f"footer does not name Esc: {screen._library_notes_footer_shortcuts()!r}"
    )


async def _leave_with_notes_back(
    screen, pilot, selector: str = "#notes-sync-back"
) -> None:
    # The settled canvas may still be mid-recompose when the status line
    # flipped; wait for the live back control rather than racing the prune.
    back = await _wait_for_selector(screen, pilot, selector)
    back.press()
    await _wait_for_condition(
        pilot,
        lambda: screen._notes_state.view == "list",
        message=f"{selector} did not return to the Notes list",
    )
    await _wait_for_selector(screen, pilot, "#library-notes-add-from-files")


async def _activate_root(
    screen, pilot, controller, *, display_name: str, folder: Path, from_chooser: bool
) -> None:
    """The j3 walk: Keep a folder synced ▸ check ▸ Activate, up to the receipt."""

    if not from_chooser:
        screen.query_one("#library-notes-add-from-files", Button).press()
    await _wait_for_selector(screen, pilot, "#notes-add-keep-synced")
    screen.query_one("#notes-add-keep-synced", Button).press()
    await _wait_for_selector(screen, pilot, "#notes-sync-display-name")
    controller.set_setup("display_name", display_name)
    controller.set_setup("folder", str(folder))
    await pilot.pause()
    screen.query_one("#notes-sync-check", Button).press()
    await _wait_for_selector(screen, pilot, "#notes-sync-activate")
    await _wait_for_condition(
        pilot,
        lambda: not screen.query_one("#notes-sync-activate", Button).disabled,
        message=f"review never admitted activation: {controller.snapshot.status_line}",
    )
    screen.query_one("#notes-sync-activate", Button).press()
    await _wait_for_selector(screen, pilot, "#notes-sync-receipt")


async def test_add_from_files_reopens_on_the_chooser_after_activating_a_root(
    tmp_path: Path,
) -> None:
    """AC#1 (after activation) and AC#4 on the real runtime.

    j3's walk (captures 59-60): activate a folder, press ‹ Notes, press Add
    from files… -- the receipt came back. Then the receipt's own bar offers
    Manage sync folders, and a second folder is set up from the chooser
    without a restart.
    """

    notes_path = tmp_path / "notes.sqlite3"
    state_path = tmp_path / "sync.sqlite3"
    vaults: list[Path] = []
    for suffix in ("a", "b"):
        vault = (tmp_path / f"vault-{suffix}").resolve()
        vault.mkdir()
        for index in range(3):
            (vault / f"synced-{suffix}-{index}.md").write_text(
                f"# Synced {suffix} {index}\n\nbody {index}\n", encoding="utf-8"
            )
        vaults.append(vault)
    database = CharactersRAGDB(notes_path, client_id="task-34000-17")
    folders = LocalNoteFolderRepository(database)
    for index in range(2):
        assert database.add_note(
            f"Existing {index}", f"existing body {index}", f"existing-{index}"
        )
    interop = NotesInteropService(
        base_db_directory=notes_path.parent,
        api_client_id="task-34000-17",
        global_db_to_use=database,
    )
    scope_service = NotesScopeService(
        local_notes_service=interop,
        server_service=None,
        folder_repository=folders,
    )
    owner = build_notes_sync_runtime_owner(
        notes_scope_service=scope_service,
        cutover_admitted=True,
        profile_process_is_sole=True,
        database_path=state_path,
        migrate_legacy=lambda: None,
        local_user_id="user-1",
        recovery_capacity_bytes=1024 * 1024,
    )
    await owner.start()
    app = _build_test_app()
    _seed_conversations(app, [])
    app.notes_scope_service = scope_service
    app.notes_sync_runtime_owner = owner
    host = _JourneyHarness(app)
    try:
        async with host.run_test(size=(120, 40)) as pilot:
            screen = _active_library_screen(host)
            await _wait_for_library_shell(screen, pilot)
            await _open_notes(screen, pilot)
            controller = screen._library_notes_sync_controller

            await _activate_root(
                screen,
                pilot,
                controller,
                display_name="Vault sync",
                folder=vaults[0],
                from_chooser=False,
            )
            # The receipt widget mounts before its line paints; on a loaded CI
            # runner the paint lands a frame later (PR #3234 UI Fast Lane (2)).
            await _wait_for_condition(
                pilot,
                lambda: "3 applied · listed under Receipts" in _painted_text(host),
                message=lambda: (
                    f"receipt line never painted: {controller.snapshot.status_line}"
                ),
            )
            assert database.count_notes() == 5

            # AC#1, first case: ‹ Notes, then Add from files… again.
            await _leave_with_notes_back(screen, pilot)
            await _reopen_add_from_files(screen, pilot)
            _assert_chooser(screen, host)

            # AC#4: the second folder is set up from that chooser, and its
            # receipt's bar routes to Manage sync folders.
            await _activate_root(
                screen,
                pilot,
                controller,
                display_name="Vault sync 2",
                folder=vaults[1],
                from_chooser=True,
            )
            # The receipt widget mounts before its line paints; on a loaded CI
            # runner the paint lands a frame later (PR #3234 UI Fast Lane (2)).
            await _wait_for_condition(
                pilot,
                lambda: "3 applied · listed under Receipts" in _painted_text(host),
                message=lambda: (
                    f"receipt line never painted: {controller.snapshot.status_line}"
                ),
            )
            assert database.count_notes() == 8
            await _wait_for_condition(
                pilot,
                lambda: (
                    "Manage sync folders"
                    in _painted_widget_text(
                        host, screen.query_one("#notes-sync-manage-roots", Button)
                    )
                ),
                message="the receipt bar never painted Manage sync folders",
            )
            # Receipt publications may replace the button across the paint await.
            manage = screen.query_one("#notes-sync-manage-roots", Button)
            assert str(manage.label) == "Manage sync folders"
            # A painted node can already be pruning, making .press() a no-op.
            # Route the single gesture through the live screen instead.
            await pilot.click("#notes-sync-manage-roots")
            await _wait_for_selector(screen, pilot, "#notes-sync-roots-back")
            assert screen._notes_state.view == "lasting_roots"
            await _wait_for_condition(
                pilot,
                lambda: (
                    len(controller.snapshot.roots) == 2
                    and "Vault sync 2" in _painted_text(host)
                ),
                message="Manage sync folders did not list both roots",
            )
    finally:
        await owner.shutdown()
        interop.close_all_user_connections()
        database.close_connection()


class _RootsRuntime:
    """One bound root whose manual check finds nothing and whose Recovery fails."""

    def __init__(self) -> None:
        self.root = NotesSyncRootRuntimeSnapshot("root-1", "up_to_date", "sync_now")
        self.calls: list[tuple[object, ...]] = []

    def snapshot(self) -> NotesSyncRuntimeSnapshot:
        return NotesSyncRuntimeSnapshot("active", "sync_now", (self.root,))

    async def request_sync_now(self, root_id: str) -> ReconciliationPlan:
        self.calls.append(("request_sync_now", root_id))
        return _empty_plan(root_id)

    async def conflict_labels(
        self, _root_id: str, _token: str
    ) -> tuple[RuntimeConflictLabel, ...]:
        return ()

    async def resolve_cleanup(self, root_id: str, operation_id: str) -> object:
        self.calls.append(("resolve_cleanup", root_id, operation_id))
        raise RuntimeError("vault unreadable")

    async def abandon_setup(self, root_id: str) -> None:
        self.calls.append(("abandon_setup", root_id))


async def test_add_from_files_reopens_on_the_chooser_after_nothing_to_review_and_after_a_failed_recovery() -> (
    None
):
    """AC#1 (second and third cases) and AC#5 in a mounted screen.

    verify/nl-v-n-17/13 and j6's captures 92/94: a check that ends in
    "Nothing to review." and a Recovery that fails both leave phase ``roots``,
    for which the add canvas painted a heading, the status line and nothing
    else -- no Import once, no Keep synced, no ‹ Notes.
    """

    runtime = _RootsRuntime()
    app = _build_test_app()
    _seed_conversations(app, [], notes=_two_notes())
    app.notes_sync_runtime_owner = runtime
    host = _JourneyHarness(app)
    async with host.run_test(size=(120, 40)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_notes(screen, pilot)
        controller = screen._library_notes_sync_controller

        # Nothing to review.
        screen.query_one("#library-notes-manage-sync-folders", Button).press()
        check = await _wait_for_selector(screen, pilot, "#notes-sync-root-check-0")
        check.press()
        await _wait_for_condition(
            pilot,
            lambda: controller.snapshot.status_line == "Nothing to review.",
            message=f"manual check did not settle: {controller.snapshot.status_line!r}",
        )
        assert controller.snapshot.phase == "roots"
        await _leave_with_notes_back(screen, pilot, "#notes-sync-roots-back")
        await _reopen_add_from_files(screen, pilot)
        _assert_chooser(screen, host)

        # Recovery failed.
        runtime.root = NotesSyncRootRuntimeSnapshot(
            "root-1", "failed", "resolve_cleanup", action_id="operation-1"
        )
        await _leave_with_notes_back(screen, pilot)
        screen.query_one("#library-notes-manage-sync-folders", Button).press()
        recover = await _wait_for_selector(screen, pilot, "#notes-sync-root-recover-0")
        recover.press()
        await _wait_for_condition(
            pilot,
            lambda: controller.snapshot.status_line.startswith("Recovery failed"),
            message=f"Recovery did not fail: {controller.snapshot.status_line!r}",
        )
        assert controller.snapshot.status_line == (
            "Recovery failed — the cause wasn't recognized. Next: Check changes."
        )
        assert controller.snapshot.phase == "roots"
        await _leave_with_notes_back(screen, pilot, "#notes-sync-roots-back")
        await _reopen_add_from_files(screen, pilot)
        _assert_chooser(screen, host)
        assert ("resolve_cleanup", "root-1", "operation-1") in runtime.calls


async def test_leaving_keep_synced_with_back_then_reopening_shows_the_chooser_not_the_form() -> (
    None
):
    """AC#1, fourth case (verify/nl-v-n-17/03): Keep synced, ‹ Notes, reopen."""

    app = _build_test_app()
    _seed_conversations(app, [], notes=_two_notes())
    app.notes_sync_runtime_owner = SimpleNamespace(
        snapshot=lambda: NotesSyncRuntimeSnapshot("active", "sync_now")
    )
    host = _JourneyHarness(app)
    async with host.run_test(size=(120, 40)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_notes(screen, pilot)

        screen.query_one("#library-notes-add-from-files", Button).press()
        await _wait_for_selector(screen, pilot, "#notes-add-keep-synced")
        screen.query_one("#notes-add-keep-synced", Button).press()
        await _wait_for_selector(screen, pilot, "#notes-sync-display-name")
        assert screen._library_notes_sync_controller.snapshot.phase == "configure"

        await _leave_with_notes_back(screen, pilot)
        await _reopen_add_from_files(screen, pilot)
        _assert_chooser(screen, host)
        assert not screen.query("#notes-sync-display-name"), (
            "the configure form came back instead of the chooser"
        )


async def _held(release: asyncio.Event) -> None:
    """Hold a step open; not for ever, or a screen that waits for it (the
    TASK-34000.72 defect) would hang the test instead of failing it."""

    await asyncio.wait_for(release.wait(), timeout=60)


async def _press_shown(screen, pilot, selector: str) -> None:
    """Press the button on show, once. While a page redraws, the outgoing one
    is still found by a query but hidden, and pressing that does nothing."""

    def pressed() -> bool:
        shown = [button for button in screen.query(selector) if button.display]
        if shown:
            shown[0].press()
        return bool(shown)

    await _wait_for_condition(
        pilot, pressed, timeout=30.0, message=f"{selector} was never on show"
    )


def _held_setup_runtime(
    started: asyncio.Event, release: asyncio.Event, abandoned: list[str]
):
    """A runtime whose setup check is held open until ``release`` is set."""

    class _HeldSetupRuntime:
        def snapshot(self) -> NotesSyncRuntimeSnapshot:
            return NotesSyncRuntimeSnapshot("active", "sync_now")

        async def review_setup(self, _setup: object) -> ReconciliationPlan:
            started.set()
            await _held(release)
            return ReconciliationPlan(
                root_id="provisional-root",
                observation_token="f" * 64,
                safe_actions=(
                    NotesSyncAction(
                        "action-1", NotesSyncActionKind.UPDATE_NOTE, "binding-1"
                    ),
                ),
                attention=(),
                skips=(),
                managed_placement_effects=(),
                deletion_groups=(),
            )

        async def conflict_labels(
            self, _root_id: str, _token: str
        ) -> tuple[RuntimeConflictLabel, ...]:
            return ()

        async def abandon_setup(self, root_id: str) -> None:
            abandoned.append(root_id)

    return _HeldSetupRuntime()


async def _enter_setup_form(screen, pilot, controller, folder: Path) -> None:
    """Add from files… ▸ Keep a folder synced, with a name and a folder set."""

    screen.query_one("#library-notes-add-from-files", Button).press()
    await _wait_for_selector(screen, pilot, "#notes-add-keep-synced")
    screen.query_one("#notes-add-keep-synced", Button).press()
    await _wait_for_selector(screen, pilot, "#notes-sync-display-name")
    controller.set_setup("display_name", "Held")
    controller.set_setup("folder", str(folder))
    await pilot.pause()


async def test_a_running_check_is_shown_not_discarded(tmp_path: Path) -> None:
    """AC#2 and the sharpened AC#3: a check that is still running is kept.

    TASK-34000.72 (AC#1, AC#2): the check runs in a worker, so the screen goes
    on painting and answering while it lasts. The page names the running step,
    and a real Escape is handled at once -- and refused, as the footer says.
    Before that the handler awaited the check on the screen's own message pump:
    the page stayed blank and every key waited for the check to end. Once the
    check settles into its review and the user leaves it, the next open is the
    chooser, not that review.
    """

    started = asyncio.Event()
    release = asyncio.Event()
    abandoned: list[str] = []
    app = _build_test_app()
    _seed_conversations(app, [], notes=_two_notes())
    app.notes_sync_runtime_owner = _held_setup_runtime(started, release, abandoned)
    host = _JourneyHarness(app)
    async with host.run_test(size=(120, 40)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_notes(screen, pilot)
        controller = screen._library_notes_sync_controller
        await _enter_setup_form(screen, pilot, controller, tmp_path)

        screen.query_one("#notes-sync-check", Button).press()
        await asyncio.wait_for(started.wait(), timeout=5)
        assert controller.snapshot.phase == "checking"
        assert screen._library_notes_footer_shortcuts() == (("wait", "current step"),)

        await _wait_for_condition(
            pilot,
            lambda: (
                "Checking folder…" in _painted_text(host)
                and "Wait for the current step to finish." in _painted_text(host)
            ),
            message=lambda: f"the running check never painted:\n{_painted_text(host)}",
        )
        await pilot.press("escape")
        assert not release.is_set()
        assert screen._notes_state.view == "lasting_add"
        assert controller.snapshot.phase == "checking"

        # Controller contract: a running step is kept and nothing is published.
        assert controller.begin_add_from_files() is False
        assert controller.snapshot.phase == "checking"
        assert abandoned == []

        release.set()
        activate = await _wait_for_selector(screen, pilot, "#notes-sync-activate")
        assert controller.snapshot.phase == "review"
        assert str(activate.label) == "Activate sync folder"

        await _leave_with_notes_back(screen, pilot)
        assert abandoned == ["provisional-root"]
        await _reopen_add_from_files(screen, pilot)
        _assert_chooser(screen, host)
        assert not screen.query("#notes-sync-activate"), (
            "the settled review came back instead of the chooser"
        )


@pytest.mark.parametrize("rows_fail_too", [False, True])
async def test_a_step_that_raises_does_not_leave_the_page_waiting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rows_fail_too: bool
) -> None:
    """Nothing else ends the running phase, and it holds Escape and ‹ Notes.

    Its folder is released, and the fault is named even when the folder list
    cannot be read again either.
    """

    started, release = asyncio.Event(), asyncio.Event()
    abandoned: list[str] = []
    app = _build_test_app()
    _seed_conversations(app, [], notes=_two_notes())
    app.notes_sync_runtime_owner = _held_setup_runtime(started, release, abandoned)
    host = _JourneyHarness(app)
    async with host.run_test(size=(120, 40)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_notes(screen, pilot)
        controller = screen._library_notes_sync_controller

        refresh_roots = controller.refresh_roots

        def unreadable_rows(**_kwargs):
            controller.refresh_roots = refresh_roots
            raise RuntimeError("the same fault")

        def unexpected(*_args, **_kwargs):
            if rows_fail_too:
                controller.refresh_roots = unreadable_rows
            raise RuntimeError("a fault no handler expects")

        monkeypatch.setattr(sync_controller, "build_reconciliation_review", unexpected)
        await _enter_setup_form(screen, pilot, controller, tmp_path)
        screen.query_one("#notes-sync-check", Button).press()
        await asyncio.wait_for(started.wait(), timeout=5)
        release.set()

        await _wait_for_condition(
            pilot,
            lambda: "The sync step stopped unexpectedly." in _painted_text(host),
            message=lambda: f"the fault was never named:\n{_painted_text(host)}",
        )
        assert controller.snapshot.phase == "roots"
        assert abandoned == ["provisional-root"]
        await _wait_for_condition(
            pilot,
            lambda: screen.query("#notes-sync-roots-back")
            and "Reading sync history" not in _painted_text(host),
            message=lambda: f"the history read never ended:\n{_painted_text(host)}",
        )
        await _leave_with_notes_back(screen, pilot, "#notes-sync-roots-back")
        await _reopen_add_from_files(screen, pilot)
        _assert_chooser(screen, host)


async def test_the_rail_route_out_of_a_setup_review_releases_the_provisional_root(
    tmp_path: Path,
) -> None:
    """TASK-34000.17 fix round 1 (I-1): the rail's Notes row leaves the lasting
    canvas without ‹ Notes or Esc, and the provisional setup review's runtime
    lease must be released on that route too -- otherwise it outlives the
    visible flow, and the chooser reset the next Add from files makes would
    orphan it (nothing left to release).
    """

    started = asyncio.Event()
    release = asyncio.Event()
    release.set()
    abandoned: list[str] = []
    app = _build_test_app()
    _seed_conversations(app, [], notes=_two_notes())
    app.notes_sync_runtime_owner = _held_setup_runtime(started, release, abandoned)
    host = _JourneyHarness(app)
    async with host.run_test(size=(120, 40)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_notes(screen, pilot)
        controller = screen._library_notes_sync_controller
        await _enter_setup_form(screen, pilot, controller, tmp_path)
        screen.query_one("#notes-sync-check", Button).press()
        await _wait_for_selector(screen, pilot, "#notes-sync-activate")
        assert controller.snapshot.review.root_id == "provisional-root"
        assert controller.snapshot.review.source == "setup"

        screen.query_one("#library-row-browse-notes", Button).press()
        await _wait_for_condition(
            pilot,
            lambda: screen._notes_state.view == "list",
            message="the rail's Notes row did not return to the list",
        )
        await _wait_for_selector(screen, pilot, "#library-notes-add-from-files")
        await _wait_for_condition(
            pilot,
            lambda: abandoned == ["provisional-root"],
            timeout=3.0,
            message=f"the rail route left the provisional root held: {abandoned!r}",
        )

        await _reopen_add_from_files(screen, pilot)
        _assert_chooser(screen, host)
        await _leave_with_notes_back(screen, pilot)
        # The rail route released the root BEFORE the reopen (asserted above);
        # the handler's own belt-and-braces release may call the runtime for
        # the same root again, which the runtime treats as a no-op
        # (``NotesSyncRuntimeOwner.abandon_setup`` returns when the root is no
        # longer a held setup review). Only this root was ever named.
        assert set(abandoned) == {"provisional-root"}


async def test_leaving_a_running_check_by_the_rail_lets_go_of_its_folder(
    tmp_path: Path,
) -> None:
    """TASK-34000.72 AC#2/#3: a rail row leaves at once; the check goes on
    without a page, and the review it ends with is released, not shown."""

    started = asyncio.Event()
    release = asyncio.Event()
    abandoned: list[str] = []
    app = _build_test_app()
    _seed_conversations(app, [], notes=_two_notes())
    app.notes_sync_runtime_owner = _held_setup_runtime(started, release, abandoned)
    host = _JourneyHarness(app)
    async with host.run_test(size=(120, 40)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_notes(screen, pilot)
        controller = screen._library_notes_sync_controller
        await _enter_setup_form(screen, pilot, controller, tmp_path)
        screen.query_one("#notes-sync-check", Button).press()
        await asyncio.wait_for(started.wait(), timeout=5)

        screen.query_one("#library-row-browse-notes", Button).press()
        await _wait_for_condition(
            pilot,
            lambda: screen._notes_state.view == "list",
            message="the rail's Notes row waited for the check",
        )
        assert abandoned == []

        release.set()
        await _wait_for_condition(
            pilot,
            lambda: abandoned == ["provisional-root"],
            message="a check nobody waits for kept its folder",
        )
        assert screen._notes_state.view == "list"


@pytest.mark.parametrize("route", ("rail", "tab", "gone", "rail-broken-off"))
async def test_the_folder_list_does_not_let_go_of_a_folder_being_activated(
    tmp_path: Path, route: str
) -> None:
    """TASK-34000.72: Manage sync folders opened during an activation used to
    drop the "activating" phase, so the next ‹ Notes released the folder in the
    middle of it. An activation that fails after the user left is reported, and
    its folder released: the rail, another tab, or a Library that was removed.
    One that broke off after the folder was active is not called a failure."""

    broken_off = route == "rail-broken-off"
    started = asyncio.Event()
    release = asyncio.Event()
    checked = asyncio.Event()
    checked.set()
    abandoned: list[str] = []

    class _HeldActivation(_RootsRuntime):
        review_setup = _held_setup_runtime(asyncio.Event(), checked, []).review_setup

        async def activate_root(self, root_id: str, _token: str) -> object:
            started.set()
            await _held(release)
            if broken_off:
                return NotesSyncControlResult(True, "up_to_date", "sync_now")
            raise RuntimeError("stale_review")

        async def abandon_setup(self, root_id: str) -> None:
            abandoned.append(root_id)

    app = _build_test_app()
    _seed_conversations(app, [], notes=_two_notes())
    app.notes_sync_runtime_owner = _HeldActivation()
    host = _JourneyHarness(app)
    async with host.run_test(size=(120, 40)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_notes(screen, pilot)
        controller = screen._library_notes_sync_controller
        await _enter_setup_form(screen, pilot, controller, tmp_path)
        screen.query_one("#notes-sync-check", Button).press()
        await _press_shown(screen, pilot, "#notes-sync-activate")
        await asyncio.wait_for(started.wait(), timeout=5)
        await _wait_for_condition(
            pilot,
            lambda: (
                "Activating the reviewed sync folder…" in _painted_text(host)
                and "Wait for the current step to finish." in _painted_text(host)
            ),
            message="the running activation never painted",
        )
        if broken_off:
            controller._refresh_notes = Mock(side_effect=RuntimeError("no list"))
        notices: list[str] = []
        host.notify = lambda message, **_kwargs: notices.append(message)

        screen.query_one("#library-row-browse-notes", Button).press()
        await _press_shown(screen, pilot, "#library-notes-manage-sync-folders")
        await _wait_for_selector(screen, pilot, "#notes-sync-roots-back")
        assert controller.snapshot.phase == "activating"
        await _press_shown(screen, pilot, "#notes-sync-roots-back")
        await _wait_for_condition(
            pilot,
            lambda: notices == ["Wait for the current sync step to finish."],
            message=lambda: f"‹ Notes said nothing during the activation: {notices}",
        )
        assert screen._notes_state.view == "lasting_roots"
        assert abandoned == []

        if route.startswith("rail"):
            screen.query_one("#library-row-browse-notes", Button).press()
            await _wait_for_condition(
                pilot,
                lambda: screen._notes_state.view == "list",
                message="the rail's Notes row waited for the activation",
            )
        else:
            if route == "tab":
                # The app keeps the Library screen when another tab is opened.
                host.install_screen(screen, name="library")
            await asyncio.wait_for(host.switch_screen(Screen()), timeout=10)
            assert screen.is_attached is (route == "tab")
        left_on = screen._notes_state.view
        assert abandoned == []
        release.set()
        await _wait_for_condition(
            pilot,
            lambda: len(notices) > 1,
            message="nobody was told that the activation failed",
        )
        await _wait_for_condition(
            pilot,
            # The step and the page may both ask; the runtime ignores the second.
            lambda: set(abandoned) == {"provisional-root"},
            message="the failed activation kept its folder",
        )
        assert screen._notes_state.view == left_on
        assert notices[1:] == [
            "Activating the sync folder stopped unexpectedly. Open Notes to check it."
            if broken_off
            else "Activating the sync folder failed. Open Notes to check it or add it again."
        ]


async def test_a_first_check_seen_from_the_folder_list_can_still_be_left(
    tmp_path: Path,
) -> None:
    """TASK-34000.72: the check ends while Manage sync folders is open. Its
    review is shown, and its back control releases the folder."""

    started = asyncio.Event()
    release = asyncio.Event()
    abandoned: list[str] = []
    held = _held_setup_runtime(started, release, abandoned)
    held.snapshot = _RootsRuntime().snapshot
    app = _build_test_app()
    _seed_conversations(app, [], notes=_two_notes())
    app.notes_sync_runtime_owner = held
    host = _JourneyHarness(app)
    async with host.run_test(size=(120, 40)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_notes(screen, pilot)
        controller = screen._library_notes_sync_controller
        await _enter_setup_form(screen, pilot, controller, tmp_path)
        screen.query_one("#notes-sync-check", Button).press()
        await asyncio.wait_for(started.wait(), timeout=5)
        screen.query_one("#library-row-browse-notes", Button).press()
        await _press_shown(screen, pilot, "#library-notes-manage-sync-folders")
        await _wait_for_selector(screen, pilot, "#notes-sync-roots-back")

        release.set()
        await _wait_for_selector(screen, pilot, "#notes-sync-activate")
        await _leave_with_notes_back(screen, pilot)
        assert abandoned == ["provisional-root"]


async def test_a_sync_step_outlives_the_library_screen_it_was_started_from() -> None:
    """TASK-34000.72 AC#3: another destination replaces the screen. The step is
    not cut off half way, and the Library that is open when it ends re-reads
    its list -- not the screen that is gone."""

    started = asyncio.Event()
    release = asyncio.Event()
    ended: list[str] = []

    class _HeldCheck(_RootsRuntime):
        async def request_sync_now(self, root_id: str) -> ReconciliationPlan:
            started.set()
            try:
                await _held(release)
            except asyncio.CancelledError:
                ended.append("cancelled")
                raise
            ended.append("finished")
            return _empty_plan(root_id)

    app = _build_test_app()
    _seed_conversations(app, [], notes=_two_notes())
    app.notes_sync_runtime_owner = _HeldCheck()
    host = _JourneyHarness(app)
    async with host.run_test(size=(120, 40)) as pilot:
        first = _active_library_screen(host)
        await _wait_for_library_shell(first, pilot)
        await _open_notes(first, pilot)
        await _press_shown(first, pilot, "#library-notes-manage-sync-folders")
        await _press_shown(first, pilot, "#notes-sync-root-check-0")
        await asyncio.wait_for(started.wait(), timeout=5)
        await _wait_for_condition(
            pilot,
            lambda: "Checking changes…" in _painted_text(host),
            message="the running folder check never painted",
        )

        second = LibraryScreen(app)
        await asyncio.wait_for(host.switch_screen(second), timeout=10)
        await _wait_for_library_shell(second, pilot)
        # Quitting cancels every worker before it stops the sync runtime.
        host.workers.cancel_all()
        await pilot.pause()
        release.set()
        await _wait_for_condition(
            pilot, lambda: ended, message="the step never came to an end"
        )
        assert ended == ["finished"]

        # A check writes nothing. A step that did calls this itself, inside the
        # step, so the cancelled worker above has no part in it.
        reread: list[str] = []
        first._refresh_local_source_snapshot = lambda: reread.append("first")
        second._refresh_local_source_snapshot = lambda: reread.append("second")
        first._library_notes_sync_controller._notes_changed()
        assert reread == ["second"]


@pytest.mark.parametrize("moved", (False, True))
async def test_focus_follows_a_finished_step_unless_the_user_moved_it(
    moved: bool,
) -> None:
    """TASK-34000.72 with WF7-01: the page a step ends on takes the keyboard.
    A step can last minutes, so focus the user has moved meanwhile stays."""

    started, release = asyncio.Event(), asyncio.Event()
    plan = replace(
        _empty_plan("root-1"),
        safe_actions=(
            NotesSyncAction("action-1", NotesSyncActionKind.UPDATE_NOTE, "binding-1"),
        ),
    )

    class _HeldCheck(_RootsRuntime):
        async def request_sync_now(self, root_id: str) -> ReconciliationPlan:
            started.set()
            await _held(release)
            self.root = NotesSyncRootRuntimeSnapshot(
                root_id, "changes_available", "review_changes"
            )
            return plan

    app = _build_test_app()
    _seed_conversations(app, [], notes=_two_notes())
    app.notes_sync_runtime_owner = _HeldCheck()
    host = _JourneyHarness(app)
    async with host.run_test(size=(170, 48)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_notes(screen, pilot)
        controller = screen._library_notes_sync_controller
        elsewhere = screen.query_one("#library-search-input")

        def lands(page: type) -> bool:
            if moved:
                return screen.focused is elsewhere
            focused = screen.focused
            return focused is not None and any(
                isinstance(node, page) for node in focused.ancestors
            )

        async def settled(selector: str, page: type) -> None:
            await _wait_for_selector(screen, pilot, selector)
            for _ in range(5):
                await pilot.pause()
            assert lands(page), f"after {selector} focus is on {screen.focused!r}"

        await _press_shown(screen, pilot, "#library-notes-manage-sync-folders")
        check = await _wait_for_selector(screen, pilot, "#notes-sync-root-check-0")
        screen.set_focus(check)
        await pilot.press("enter")
        await asyncio.wait_for(started.wait(), timeout=5)
        await pilot.pause()
        if moved:
            screen.set_focus(elsewhere)
        release.set()
        await settled("#notes-sync-apply", LibraryNotesAddFromFilesCanvas)

        started.clear()
        release.clear()

        async def back_to_the_list(*_args) -> None:
            started.set()
            await _held(release)
            controller._state = replace(controller.snapshot, phase="roots")
            controller._publish()

        controller.apply_reviewed = back_to_the_list
        await screen.handle_library_notes_lasting_apply(
            LibraryNotesAddFromFilesCanvas.ApplyRequested("root-1", "d" * 64)
        )
        await asyncio.wait_for(started.wait(), timeout=5)
        release.set()
        await settled("#notes-sync-root-check-0", LibraryNotesSyncRootsCanvas)


async def test_no_lasting_sync_control_holds_the_screen_and_a_second_waits() -> None:
    """TASK-34000.72: every control that waits for the sync runtime gives the
    screen back at once; a second one meanwhile is refused with a notice, and
    never starts, cancels the first or queues behind it."""

    app = _build_test_app()
    _seed_conversations(app, [], notes=_two_notes())
    app.notes_sync_runtime_owner = _RootsRuntime()
    host = _JourneyHarness(app)
    add, roots = LibraryNotesAddFromFilesCanvas, LibraryNotesSyncRootsCanvas
    controls = {
        "check_setup": ("check", add.CheckRequested()),
        "recheck_review": ("check", add.CheckRequested("root-1", "t", "root")),
        "apply_reviewed": ("apply", add.ApplyRequested("root-1", "t")),
        "activate_root": ("activate", add.ActivateRequested("root-1", "t")),
        "undo_conflict_resolution": (
            "undo",
            add.UndoRequested("root-1", "t", "op", None),
        ),
        "dismiss_conflict_receipt": (
            "dismiss",
            add.DismissRequested("root-1", "t", "op"),
        ),
        "open_resolution_history": ("history", add.HistoryRequested("root-1", "t")),
        "page_resolution_history": (
            "history_page",
            add.HistoryPageRequested("root-1", "t", 1, 2),
        ),
        **{
            method: ("root_action", roots.RootActionRequested("root-1", action))
            for method, action in {
                "sync_now": "check",
                "check_migration": "migration",
                "check_root": "review",
                "pause_root": "pause",
                "resume_root": "resume",
                "disconnect_root": "disconnect",
                "resolve_cleanup": "recover",
            }.items()
        },
    }
    async with host.run_test(size=(120, 40)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_notes(screen, pilot)
        controller = screen._library_notes_sync_controller
        controller._state = replace(
            controller.snapshot,
            roots=(replace(controller.snapshot.roots[0], action_id="op"),),
        )
        notices: list[str] = []
        host.notify = lambda message, **_kwargs: notices.append(message)

        for method, (handler, event) in controls.items():
            running, release = asyncio.Event(), asyncio.Event()
            calls: list[str] = []

            async def held(*_args, _name=method, **_kwargs) -> None:
                calls.append(_name)
                running.set()
                await _held(release)

            setattr(controller, method, held)
            press = getattr(screen, f"handle_library_notes_lasting_{handler}")
            notices.clear()
            await asyncio.wait_for(press(event), timeout=2)
            await asyncio.wait_for(running.wait(), timeout=2)
            await asyncio.wait_for(press(event), timeout=2)
            await pilot.pause()
            assert calls == [method], f"{method} was started twice: {calls}"
            assert notices == ["Wait for the current sync step to finish."], method
            release.set()
            await host.workers.wait_for_complete(
                [w for w in host.workers if w.group == "library_notes_sync_step"]
            )
