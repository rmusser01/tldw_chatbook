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


@pytest.fixture
def plus_two_zone(monkeypatch):
    """Pin the process's local zone to UTC+2, so "local" is a known value.

    ``Etc/GMT-2`` is UTC+2 (the tz database inverts the sign). Restored, and
    re-read with ``tzset``, before the next test.
    """
    if not hasattr(time, "tzset"):
        pytest.skip("time.tzset is unavailable on this platform")
    monkeypatch.setenv("TZ", "Etc/GMT-2")
    time.tzset()
    try:
        yield
    finally:
        monkeypatch.undo()
        time.tzset()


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
