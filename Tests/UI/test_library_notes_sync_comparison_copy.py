"""Sync comparison copy a person can read (TASK-34000.30, N-35).

The comparison painted "Note v2, updated 2026-10-03T07:31:38.164000+00:00"
beside "File modified 1791012703718513183 ns", Resolution history rows a
raw ISO time, and the receipt after a setup activation still said history
"starts after this root is activated". Painted from the real Add-from-files
canvas with the production stylesheet; the activation case drives the real
controller over the recording runtime port.
"""

from __future__ import annotations

import re
import time
from dataclasses import replace

import pytest
from textual.widgets import Button, Static

from Tests.UI.Library_Modules.test_library_notes_sync_controller import (
    TOKEN,
    _ImportController,
    _Runtime,
)
from Tests.Widgets.Library.test_library_notes_add_from_files_canvas import _Host
from tldw_chatbook.Library.library_notes_lasting_sync_state import (
    LastingSyncHistory,
    LastingSyncHistoryRow,
    initial_lasting_sync_snapshot,
)
from tldw_chatbook.Notes.notes_sync_conflicts import (
    ConflictComparison,
    NotesSyncConflictChoice,
)
from tldw_chatbook.Notes.notes_sync_reconciler import ReconciliationPlan
from tldw_chatbook.Notes.notes_sync_runtime import NotesSyncControlResult
from tldw_chatbook.UI.Library_Modules.library_notes_sync_controller import (
    LibraryNotesSyncController,
)
from tldw_chatbook.Widgets.Library.library_notes_add_from_files_canvas import (
    LibraryNotesAddFromFilesCanvas,
)

pytestmark = pytest.mark.asyncio

RAW_NS = re.compile(r"\d{16,} ns")
RAW_ISO = re.compile(r"\d{4}-\d\d-\d\dT\d\d:")


def _frame(app) -> str:
    return "\n".join(strip.text for strip in app.screen._compositor.render_strips())


def _pinned_zone(monkeypatch, zone: str):
    """Pin the process's local zone, so "local" is a known value.

    The tz database inverts the sign: ``Etc/GMT-2`` is UTC+2. Restored, and
    re-read with ``tzset``, before the next test.
    """
    if not hasattr(time, "tzset"):
        pytest.skip("time.tzset is unavailable on this platform")
    monkeypatch.setenv("TZ", zone)
    time.tzset()
    try:
        yield
    finally:
        monkeypatch.undo()
        time.tzset()


@pytest.fixture
def plus_two_zone(monkeypatch):
    yield from _pinned_zone(monkeypatch, "Etc/GMT-2")


@pytest.fixture
def minus_eight_zone(monkeypatch):
    yield from _pinned_zone(monkeypatch, "Etc/GMT+8")


def _summary_for(note_updated_at, file_modified_ns) -> str:
    return LibraryNotesAddFromFilesCanvas._comparison_summary(
        ConflictComparison(
            binding_id="bind-1",
            note_title="Note",
            relative_path="note.md",
            note_version=2,
            note_updated_at=note_updated_at,
            file_modified_ns=file_modified_ns,
            note_character_count=74,
            note_line_count=8,
            file_character_count=75,
            file_line_count=8,
            diff="-a\n+b",
            input_elided=False,
            output_elided=False,
        )
    )


async def test_the_comparison_summary_paints_no_raw_ns_or_iso_time(
    plus_two_zone,
) -> None:
    """AC#4. RED on dev: "File modified 1791012703718513183 ns"."""
    comparison = ConflictComparison(
        binding_id="bind-1",
        note_title="Note",
        relative_path="note.md",
        note_version=2,
        note_updated_at="2026-10-03T07:31:38.164000+00:00",
        file_modified_ns=1791012703718513183,
        note_character_count=74,
        note_line_count=8,
        file_character_count=75,
        file_line_count=8,
        diff="-a\n+b",
        input_elided=False,
        output_elided=False,
    )
    text = LibraryNotesAddFromFilesCanvas._comparison_summary(comparison)
    assert not RAW_NS.search(text), text
    assert not RAW_ISO.search(text), text
    assert text.count("(newer)") == 1, text
    assert text.splitlines()[1:] == [
        "Note v2, updated 2026-10-03 09:31 · 8 lines/74 chars",
        "File modified 2026-10-03 09:31 (newer) · 8 lines/75 chars",
    ], text


async def test_a_resolution_history_row_paints_a_local_minute(plus_two_zone) -> None:
    """N-35 also covers history rows (coordinator ruling). RED on dev: ISO."""
    history = LastingSyncHistory(
        "root-1",
        (
            LastingSyncHistoryRow(
                "operation-1",
                "People/Sam.md",
                NotesSyncConflictChoice.KEEP_FILE,
                "completed",
                "2026-08-22T12:00:00+00:00",
                "2026-08-22T12:00:00+00:00",
                False,
            ),
        ),
        1,
        False,
        False,
    )
    snapshot = replace(
        initial_lasting_sync_snapshot(lasting_available=True),
        phase="history",
        history=history,
    )
    app = _Host(snapshot)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        painted = _frame(app)
        assert "People/Sam.md" in painted
        assert not RAW_ISO.search(painted), painted
        assert "Keep file · 2026-08-22 14:00 · completed" in painted, painted


async def test_the_history_line_is_gone_on_the_setup_activation_receipt() -> None:
    """AC#6. RED on dev: the receipt keeps the setup source, so the line
    "it starts after this root is activated" and a disabled opener stay."""
    runtime = _Runtime()

    async def review_setup(_setup) -> ReconciliationPlan:
        return ReconciliationPlan(
            root_id="root-1",
            observation_token=TOKEN,
            safe_actions=(),
            attention=(),
            skips=(),
            managed_placement_effects=(),
            deletion_groups=(),
        )

    async def activate_root(root_id: str, authorization: object):
        runtime.calls.append(("activate_root", root_id, authorization))
        return NotesSyncControlResult(True, "up_to_date", "sync_now", 0)

    runtime.review_setup = review_setup
    runtime.activate_root = activate_root
    controller = LibraryNotesSyncController(
        runtime=runtime, import_controller=_ImportController()
    )
    controller.set_setup("display_name", "Vault")
    controller.set_setup("folder", "/private/vault")
    await controller.check_setup()
    assert controller.snapshot.review.source == "setup"
    assert await controller.activate_root("root-1", TOKEN) is True
    assert controller.snapshot.phase == "receipt"

    app = _Host(controller.snapshot)
    async with app.run_test(size=(60, 24)) as pilot:
        await pilot.pause()
        reason = app.query_one("#notes-sync-history-disabled-reason", Static)
        assert reason.display is False
        opener = app.query_one("#notes-sync-history-open", Button)
        assert not opener.disabled
        assert str(opener.label) == "Resolution history"
        assert "starts after this root is activated" not in _frame(app)

    # The enabled opener really opens the activated root's history.
    assert await controller.open_resolution_history("root-1", TOKEN) is True
    assert controller.snapshot.phase == "history"


async def test_an_out_of_range_time_still_composes_the_comparison(
    minus_eight_zone,
) -> None:
    """Task 5 review Minor 1: View comparison composes this summary, and a
    year-1 note time (UTC-8 cannot hold it) or a year-10000 file time raised
    ``OverflowError`` there. RED: ``OverflowError: date value out of range``."""
    assert _summary_for("0001-01-01T00:00:00Z", 1791012703718513183).splitlines()[
        1:
    ] == [
        "Note v2, updated 0001-01-01 · 8 lines/74 chars",
        "File modified 2026-10-02 23:31 (newer) · 8 lines/75 chars",
    ]
    assert _summary_for(
        "2026-10-03T07:31:38.164000+00:00", 253402300800 * 1_000_000_000
    ).splitlines()[1:] == [
        "Note v2, updated 2026-10-02 23:31 · 8 lines/74 chars",
        "File modification time unknown · 8 lines/75 chars",
    ]


@pytest.mark.parametrize(
    ("raised", "failure"),
    [
        (RuntimeError("weird"), "Apply failed — the cause wasn't recognized"),
        (
            RuntimeError("root_observation_mismatch"),
            "Apply failed — folder changed during the check",
        ),
    ],
    ids=["unrecognised", "recognised-check-class"],
)
async def test_a_failed_apply_names_the_control_its_review_shows(
    raised, failure
) -> None:
    """Task 5 review Important 1 (AC#5): an Apply that fails leaves the user
    on a stale review whose only forward control is **Check again**, yet the
    line said "Next: Check changes." -- a control on the roots list and the
    setup form, not here. The row keeps its own Check changes. RED: the line
    ends "Next: Check changes."."""
    runtime = _Runtime()
    controller = LibraryNotesSyncController(
        runtime=runtime, import_controller=_ImportController()
    )
    await controller.check_root("root-1")

    async def fail(*_args: object, **_kwargs: object):
        raise raised

    runtime.apply_reviewed = fail
    await controller.apply_reviewed("root-1", TOKEN)

    snapshot = controller.snapshot
    assert (snapshot.phase, snapshot.review.stale) == ("review", True)
    assert snapshot.status_line == f"{failure}. Next: Check again."
    assert snapshot.roots[0].failure == failure
    assert snapshot.roots[0].next_action_label == "Check changes"

    app = _Host(snapshot)
    async with app.run_test(size=(60, 24)) as pilot:
        await pilot.pause()
        check_again = app.query_one("#notes-sync-check-again", Button)
        assert check_again.display and str(check_again.label) == "Check again"
        labels = {str(button.label) for button in app.query(Button)}
        assert "Check changes" not in labels, labels
        status = app.query_one("#notes-sync-status", Static)
        assert str(status.renderable) == f"{failure}. Next: Check again."
        assert failure in " ".join(_frame(app).split())


async def test_a_re_projected_activated_review_keeps_history_reachable() -> None:
    """Task 5 review Minor 2: ``_project_review`` rebuilt the review without
    ``activated`` (it forwarded ``source`` only), so a re-projection of an
    activated setup review would bring back the disabled opener.

    Latent today: ``activate_root`` drops the reviewed plan
    (``_begin_bound_control_lifecycle`` -> ``_invalidate_review_authority``)
    before it sets the flag, and ``_project_review`` is a no-op without a
    plan. So the flag is seeded on the installed setup review and a public
    re-projection (paging) is driven. RED: ``assert False is True``.
    """
    runtime = _Runtime()

    async def review_setup(_setup) -> ReconciliationPlan:
        return ReconciliationPlan(
            root_id="root-1",
            observation_token=TOKEN,
            safe_actions=(),
            attention=(),
            skips=(),
            managed_placement_effects=(),
            deletion_groups=(),
        )

    runtime.review_setup = review_setup
    controller = LibraryNotesSyncController(
        runtime=runtime, import_controller=_ImportController()
    )
    controller.set_setup("display_name", "Vault")
    controller.set_setup("folder", "/private/vault")
    await controller.check_setup()
    assert controller.snapshot.review.source == "setup"
    controller._state = replace(
        controller._state, review=replace(controller._state.review, activated=True)
    )

    controller.set_review_page(1)

    assert controller.snapshot.review.activated is True
    assert controller.snapshot.review.history_reachable is True
