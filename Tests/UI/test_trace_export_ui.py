"""Trace v2 export preflight and Trace-screen collaboration UX."""

from __future__ import annotations

import asyncio
import json
import threading
from html import unescape
from pathlib import Path

import pytest
from textual.app import ComposeResult
from textual.containers import VerticalScroll
from textual.widgets import DataTable, Input, RadioButton, RadioSet, Static

from tldw_chatbook.Chat.trajectory_export import (
    TraceExportProfile,
    build_trace_export,
    write_trajectory_export,
)
from tldw_chatbook.Chat.trajectory_import import load_imported_trace
from tldw_chatbook.UI.Screens.trajectory_screen import TrajectoryScreen
from tldw_chatbook.Widgets.Console import trace_export_dialog as export_dialog_module
from tldw_chatbook.Widgets.Console.trace_export_dialog import (
    TRACE_EXPORT_PROFILE_COPY,
    TRACE_EXPORT_PROFILE_LABELS,
    TraceExportDialog,
    full_trace_confirmation,
)
from Tests.UI.consolidated_css import BUNDLED_STYLESHEET, ConsolidatedCSSApp
from Tests.UI.test_trace_responsive import _TraceHost
from Tests.UI.test_trajectory_screen import base_snapshot


class _Harness(ConsolidatedCSSApp):
    CSS_PATH = BUNDLED_STYLESHEET

    def compose(self) -> ComposeResult:
        yield Static("base")


def test_trace_export_publishes_shared_labels_and_full_warning() -> None:
    assert TRACE_EXPORT_PROFILE_LABELS[TraceExportProfile.REDACTED_DIAGNOSTIC] == (
        "Redacted diagnostic (recommended)"
    )
    assert (
        "Credentials remain forbidden"
        in TRACE_EXPORT_PROFILE_COPY[TraceExportProfile.FULL_TRACE]
    )

    confirmation = full_trace_confirmation(noun="Trace")
    assert confirmation.title == "Export full Trace?"
    assert confirmation.confirm_label == "Export full trace"
    assert "injected instructions" in confirmation.message
    assert "Credentials remain structurally blocked" in confirmation.message


@pytest.mark.asyncio
async def test_preflight_defaults_to_redacted_diagnostic_and_explains_inventory() -> (
    None
):
    app = _TraceHost()
    async with app.run_test(size=(80, 24)) as pilot:
        dialog = TraceExportDialog(base_snapshot())
        await app.push_screen(dialog)
        await pilot.pause()

        assert dialog.selected_profile is TraceExportProfile.REDACTED_DIAGNOSTIC
        summary = str(dialog.query_one("#trace-export-inventory", Static).render())
        assert "events" in summary
        assert "sensitive" in summary
        assert "sensitive fields" in summary
        assert "redacted" in summary
        policy = str(dialog.query_one("#trace-export-policy", Static).render())
        assert "Credentials are always blocked" in policy


@pytest.mark.asyncio
async def test_export_success_writes_importable_v2_bundle(tmp_path: Path) -> None:
    target = tmp_path / "shared-trace.json"
    app = _TraceHost()
    async with app.run_test(size=(60, 18)) as pilot:
        dialog = TraceExportDialog(base_snapshot())
        await app.push_screen(dialog)
        await pilot.pause()
        dialog.query_one("#trace-export-path", Input).value = str(target)

        await pilot.click("#trace-export-submit")
        await pilot.pause()

        assert target.exists()
        imported = load_imported_trace(target)
        assert imported.manifest["profile"] == "redacted_diagnostic"


@pytest.mark.asyncio
async def test_export_rejects_destination_that_fails_central_path_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "blocked-trace.json"
    validation_calls: list[str] = []

    def reject_destination(path: str, *, require_exists: bool = False) -> Path:
        validation_calls.append(path)
        assert require_exists is False
        raise ValueError("destination rejected by path policy")

    monkeypatch.setattr(
        export_dialog_module,
        "validate_path_simple",
        reject_destination,
        raising=False,
    )
    app = _TraceHost()
    async with app.run_test(size=(60, 18)) as pilot:
        dialog = TraceExportDialog(base_snapshot())
        await app.push_screen(dialog)
        await pilot.pause()
        dialog.query_one("#trace-export-path", Input).value = str(target)

        await pilot.click("#trace-export-submit")
        await pilot.pause()

        assert validation_calls == [str(target)]
        assert not target.exists()
        assert app.screen is dialog
        status = str(dialog.query_one("#trace-export-status", Static).render())
        assert "destination rejected by path policy" in status


@pytest.mark.asyncio
async def test_cancel_never_writes(tmp_path: Path) -> None:
    target = tmp_path / "cancelled.json"
    app = _Harness()
    async with app.run_test() as pilot:
        dialog = TraceExportDialog(base_snapshot())
        await app.push_screen(dialog)
        await pilot.pause()
        dialog.query_one("#trace-export-path", Input).value = str(target)

        await pilot.click("#trace-export-cancel")
        await pilot.pause()

        assert not target.exists()


@pytest.mark.asyncio
async def test_existing_destination_requires_replace_confirmation(
    tmp_path: Path,
) -> None:
    target = tmp_path / "existing.json"
    target.write_text("keep me", encoding="utf-8")
    app = _Harness()
    async with app.run_test() as pilot:
        dialog = TraceExportDialog(base_snapshot())
        await app.push_screen(dialog)
        await pilot.pause()
        dialog.query_one("#trace-export-path", Input).value = str(target)

        async def keep_existing(_destination: Path) -> bool:
            return False

        dialog._confirm_overwrite = keep_existing
        await pilot.click("#trace-export-submit")
        await pilot.pause()

        assert target.read_text(encoding="utf-8") == "keep me"
        status = str(dialog.query_one("#trace-export-status", Static).render())
        assert "existing file was kept" in status


@pytest.mark.asyncio
async def test_full_trace_requires_second_confirmation(tmp_path: Path) -> None:
    target = tmp_path / "full.json"
    app = _Harness()
    async with app.run_test() as pilot:
        dialog = TraceExportDialog(base_snapshot())
        await app.push_screen(dialog)
        await pilot.pause()
        await dialog.select_profile(TraceExportProfile.FULL_TRACE)
        dialog.query_one("#trace-export-path", Input).value = str(target)

        async def decline() -> bool:
            return False

        dialog._confirm_full_export = decline
        await pilot.click("#trace-export-submit")
        await pilot.pause()

        assert not target.exists()
        assert app.screen is dialog


@pytest.mark.asyncio
async def test_radio_selection_and_confirmed_full_trace_write(tmp_path: Path) -> None:
    target = tmp_path / "confirmed-full.json"
    app = _Harness()
    async with app.run_test() as pilot:
        dialog = TraceExportDialog(base_snapshot())
        await app.push_screen(dialog)
        await pilot.pause()
        profiles = dialog.query_one("#trace-export-profiles")
        profiles.focus()
        await pilot.press("down", "down", "enter")
        await pilot.pause()
        full = dialog.query_one("#trace-export-profile-full", RadioButton)
        assert full.value
        assert dialog.selected_profile is TraceExportProfile.FULL_TRACE
        dialog.query_one("#trace-export-path", Input).value = str(target)

        async def confirm() -> bool:
            return True

        dialog._confirm_full_export = confirm
        await pilot.click("#trace-export-submit")
        await pilot.pause()

        assert load_imported_trace(target).manifest["profile"] == "full_trace"


@pytest.mark.asyncio
async def test_write_failure_preserves_profile_and_destination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "failed.json"

    def fail(_path, _payload):
        raise OSError("disk unavailable")

    monkeypatch.setattr(
        "tldw_chatbook.Widgets.Console.trace_export_dialog.write_trajectory_export",
        fail,
    )
    app = _TraceHost()
    async with app.run_test(size=(60, 18)) as pilot:
        dialog = TraceExportDialog(base_snapshot())
        await app.push_screen(dialog)
        await pilot.pause()
        dialog.query_one("#trace-export-path", Input).value = str(target)

        await pilot.click("#trace-export-submit")
        await pilot.pause()

        assert app.screen is dialog
        assert dialog.selected_profile is TraceExportProfile.REDACTED_DIAGNOSTIC
        assert dialog.query_one("#trace-export-path", Input).value == str(target)
        error = str(dialog.query_one("#trace-export-status", Static).render())
        assert "disk unavailable" in error
        status_region = dialog.query_one("#trace-export-status").region
        assert status_region.bottom <= 18
        painted = unescape(app.export_screenshot(simplify=True)).replace(
            "\N{NO-BREAK SPACE}", " "
        )
        assert "disk unavailable" in painted


@pytest.mark.asyncio
async def test_export_dialog_remains_reachable_at_60_by_18() -> None:
    app = _Harness()
    async with app.run_test(size=(60, 18)) as pilot:
        dialog = TraceExportDialog(base_snapshot())
        await app.push_screen(dialog)
        await pilot.pause()

        content = dialog.query_one("#trace-export-dialog")
        assert content.region.x >= 0 and content.region.right <= 60
        assert content.region.y >= 0 and content.region.bottom <= 18
        assert dialog.query_one("#trace-export-submit").display


@pytest.mark.asyncio
async def test_compact_export_keeps_selected_profile_and_focus_visible() -> None:
    app = _TraceHost()
    async with app.run_test(size=(60, 18)) as pilot:
        dialog = TraceExportDialog(base_snapshot())
        await app.push_screen(dialog)
        await pilot.pause()

        summary = dialog.query_one("#trace-export-selection", Static)
        assert "Profile: Redacted diagnostic" in str(summary.render())
        assert summary.region.y >= 0 and summary.region.bottom <= 18
        assert app.focused is dialog.query_one("#trace-export-path", Input)
        assert app.focused.region.y >= 0 and app.focused.region.bottom <= 18
        painted = unescape(app.export_screenshot(simplify=True)).replace(
            "\N{NO-BREAK SPACE}", " "
        )
        assert "Profile: Redacted diagnostic" in painted

        await pilot.press("shift+tab")
        await pilot.pause()
        assert app.focused is dialog.query_one("#trace-export-profiles", RadioSet)
        focused_summary = str(summary.render())
        assert "↑/↓" in focused_summary
        assert "Enter apply" in focused_summary
        assert summary.has_class("is-selector-focused")
        focused_painted = unescape(app.export_screenshot(simplify=True)).replace(
            "\N{NO-BREAK SPACE}", " "
        )
        assert "Enter apply" in focused_painted

        await pilot.press("tab")
        await pilot.pause()
        assert app.focused is dialog.query_one("#trace-export-path", Input)
        assert "Profile: Redacted diagnostic" in str(summary.render())
        assert not summary.has_class("is-selector-focused")


@pytest.mark.parametrize("size", [(60, 18), (80, 24), (100, 30), (120, 35)])
@pytest.mark.asyncio
async def test_export_dialog_composites_with_production_css_at_supported_widths(
    size: tuple[int, int],
) -> None:
    app = _TraceHost()
    async with app.run_test(size=size) as pilot:
        dialog = TraceExportDialog(base_snapshot())
        await app.push_screen(dialog)
        await pilot.pause()

        content = dialog.query_one("#trace-export-dialog")
        actions = dialog.query_one("#trace-export-actions")
        assert content.region.x >= 0 and content.region.right <= size[0]
        assert content.region.y >= 0 and content.region.bottom <= size[1]
        assert actions.region.y >= content.region.y
        assert actions.region.bottom <= content.region.bottom
        assert dialog.query_one("#trace-export-submit").region.width >= 10
        for selector in (
            "#trace-export-inventory",
            "#trace-export-policy",
            "#trace-export-selection",
            "#trace-export-path",
            "#trace-export-status",
        ):
            region = dialog.query_one(selector).region
            assert region.y >= content.region.y
            assert region.bottom <= content.region.bottom


def test_trace_screen_advertises_write_export_without_displacing_clear_filters() -> (
    None
):
    bindings = {binding.key: binding.action for binding in TrajectoryScreen.BINDINGS}
    assert bindings["w"] == "export_trace"
    assert bindings["x"] == "clear_filters"
    assert ("w", "export trace") in TrajectoryScreen.TRAJECTORY_SHORTCUTS
    assert ("o", "import trace") in TrajectoryScreen.TRAJECTORY_SHORTCUTS


@pytest.mark.asyncio
async def test_w_opens_export_preflight_from_the_trace_screen() -> None:
    app = _Harness()
    async with app.run_test() as pilot:
        await app.push_screen(TrajectoryScreen(base_snapshot()))
        await pilot.pause()

        await pilot.press("w")
        await pilot.pause()

        assert isinstance(app.screen, TraceExportDialog)


@pytest.mark.asyncio
async def test_v2_import_surfaces_profile_integrity_privacy_and_import_event(
    tmp_path: Path,
) -> None:
    trace = write_trajectory_export(
        tmp_path / "v2-shared.json",
        build_trace_export(base_snapshot(), exported_at="2026-08-23T09:00:00+00:00"),
    )
    app = _TraceHost()
    async with app.run_test(size=(60, 18)) as pilot:
        source = TrajectoryScreen(base_snapshot())
        await app.push_screen(source)
        await pilot.pause()

        async def pick() -> Path:
            return trace

        source._pick_trace_file = pick
        await pilot.press("o")
        await pilot.pause()

        imported = app.screen
        state = str(imported.query_one("#trajectory-state", Static).render())
        assert "READ-ONLY SHARED TRACE" in state
        assert "v2 redacted diagnostic" in state
        assert "DIGEST VALID" in state
        assert "SOURCE NOT AUTHENTICATED" in state
        assert "privacy" in state
        for selector in (
            "#trajectory-state",
            "#trajectory-timeline",
            "#trajectory-table",
            "#trajectory-hints",
        ):
            assert imported.query_one(selector).region.bottom <= 18
        painted = unescape(app.export_screenshot(simplify=True)).replace(
            "\N{NO-BREAK SPACE}", " "
        )
        assert "w export" in painted
        assert "o import trace" in painted
        operation = next(
            record
            for record in imported._all_records()
            if record.kind == "trace_import"
        )
        assert operation.payload["manifest"] == imported._imported_trace.manifest
        assert operation.payload["integrity"]["verdict"] == "valid"
        assert operation.payload["integrity"]["authenticity"] is False
        assert operation.payload["privacy_inventory"] == (
            imported._imported_trace.privacy_inventory
        )

        table = imported.query_one("#trajectory-table", DataTable)
        table.move_cursor(row=table.row_count - 1)
        imported.action_toggle_inspector()
        await pilot.pause()
        details = str(
            imported.query_one("#trajectory-inspector-content", Static).render()
        )
        assert "source authenticity not established" in details
        assert imported.query_one("#trajectory-inspector", VerticalScroll).display


@pytest.mark.asyncio
async def test_import_validation_runs_off_event_loop_and_shows_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trace = write_trajectory_export(
        tmp_path / "large-shared.json",
        build_trace_export(base_snapshot(), exported_at="2026-08-23T09:00:00+00:00"),
    )
    started = threading.Event()
    release = threading.Event()
    real_load = load_imported_trace

    def slow_load(path: Path):
        started.set()
        assert release.wait(timeout=2)
        return real_load(path)

    monkeypatch.setattr(
        "tldw_chatbook.UI.Screens.trajectory_screen.load_imported_trace", slow_load
    )
    app = _Harness()
    async with app.run_test() as pilot:
        source = TrajectoryScreen(base_snapshot())
        await app.push_screen(source)
        await pilot.pause()

        async def pick() -> Path:
            return trace

        source._pick_trace_file = pick
        task = asyncio.create_task(source._open_trace())
        for _ in range(100):
            if started.is_set():
                break
            await asyncio.sleep(0.005)
        assert started.is_set()
        state = str(source.query_one("#trajectory-state", Static).render())
        assert "IMPORTING" in state
        ticks = 0
        for _ in range(5):
            await asyncio.sleep(0.005)
            ticks += 1
        assert ticks == 5
        release.set()
        await task
        await pilot.pause()
        assert isinstance(app.screen, TrajectoryScreen)
        assert app.screen is not source


@pytest.mark.asyncio
async def test_v2_digest_tamper_is_rejected_through_ui(tmp_path: Path) -> None:
    trace = write_trajectory_export(
        tmp_path / "tampered.json",
        build_trace_export(base_snapshot(), exported_at="2026-08-23T09:00:00+00:00"),
    )
    payload = json.loads(trace.read_text(encoding="utf-8"))
    payload["events"][0]["status"] = "tampered"
    trace.write_text(json.dumps(payload), encoding="utf-8")
    app = _Harness()
    async with app.run_test() as pilot:
        source = TrajectoryScreen(base_snapshot())
        await app.push_screen(source)
        await pilot.pause()

        async def pick() -> Path:
            return trace

        source._pick_trace_file = pick
        await pilot.press("o")
        await pilot.pause()

        assert app.screen is source
        notifications = list(app._notifications._notifications.values())
        assert notifications
        assert "digest" in notifications[-1].message.lower()


def _snapshot_that_fails_bundle_validation():
    """A trace whose bundle validation still fails after preflight succeeds.

    Two records sharing one event id is the case the exporter keeps refusing
    (TASK-33621.8 clears unrecorded references; it cannot pick a duplicate).
    """
    from dataclasses import replace

    from tldw_chatbook.Chat.trajectory import TrajectorySnapshot, TrajectoryTurn

    snapshot = base_snapshot()
    first_turn = snapshot.turns[0]
    duplicate = replace(first_turn.records[1], event_id=first_turn.records[0].event_id)
    turn = TrajectoryTurn(
        first_turn.turn_id, (first_turn.records[0], duplicate, *first_turn.records[2:])
    )
    return TrajectorySnapshot(turns=(turn, *snapshot.turns[1:]))


def _snapshot_that_trips_the_credential_block():
    """A trace the final credential check blocks under every profile.

    Field names are kept verbatim by every scrubber, so a credential-looking
    field name is what still reaches the bundle's last check.
    """
    from dataclasses import replace

    from tldw_chatbook.Chat.trajectory import TrajectorySnapshot, TrajectoryTurn

    snapshot = base_snapshot()
    first_turn = snapshot.turns[0]
    first = first_turn.records[0]
    blocked = replace(
        first,
        field_states={**first.field_states, "password=hunter22": "observed"},
    )
    turn = TrajectoryTurn(first_turn.turn_id, (blocked, *first_turn.records[1:]))
    return TrajectorySnapshot(turns=(turn, *snapshot.turns[1:]))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("make_snapshot", "expected", "logged_error"),
    [
        # Stored data the checker refuses: retrying cannot change it, so the
        # copy offers the log for a report instead of a retry (review
        # follow-up: the old "Reopen the Trace view" advice rebuilt the same
        # failure).
        (
            _snapshot_that_fails_bundle_validation,
            "Export failed: part of this Trace could not be checked",
            "Invalid Trace events: duplicate event_id",
        ),
        # The credential backstop says what stopped it, as it did before this
        # task, without the field name that tripped it.
        (
            _snapshot_that_trips_the_credential_block,
            "Export blocked: something in this Trace still looks like a password or key",
            "the final bundle still contains credential material",
        ),
    ],
    ids=["stored-data", "credential-block"],
)
async def test_validation_failure_shows_plain_recovery_copy_and_logs_the_error(
    tmp_path: Path, make_snapshot, expected: str, logged_error: str
) -> None:
    from loguru import logger

    snapshot = make_snapshot()
    first_event_id = snapshot.turns[0].records[0].event_id
    conversation_id = snapshot.turns[0].records[0].conversation_id
    assert conversation_id
    target = tmp_path / "never-written.json"
    records: list[str] = []
    sink_id = logger.add(lambda message: records.append(str(message)))
    try:
        app = _TraceHost()
        async with app.run_test(size=(80, 24)) as pilot:
            dialog = TraceExportDialog(snapshot)
            await app.push_screen(dialog)
            await pilot.pause()
            dialog.query_one("#trace-export-path", Input).value = str(target)

            await pilot.click("#trace-export-submit")
            for _ in range(20):
                await pilot.pause()
                status = str(dialog.query_one("#trace-export-status", Static).render())
                if "Export " in status and "Writing" not in status:
                    break
            assert app.screen is dialog
            assert not dialog.query_one("#trace-export-submit").disabled
    finally:
        logger.remove(sink_id)

    assert not target.exists()
    assert expected in status
    assert "nothing was written" in status
    assert "the app log has the details to include in a bug report" in status
    # No false retry: the same snapshot fails the same way every time.
    assert "Reopen" not in status and "again" not in status
    for internal in (
        "Invalid",
        "duplicate",
        "event_id",
        "credential material",
        "hunter22",
        first_event_id,
    ):
        assert internal not in status
    logged = "".join(records)
    assert "Trace export failed validation" in logged
    assert conversation_id in logged
    # The exporter's own message, verbatim (Redacted aliases its event ids).
    assert logged_error in logged


@pytest.mark.asyncio
async def test_validation_failure_copy_survives_a_snapshot_it_cannot_log() -> None:
    """Review follow-up (TASK-33621.8): the failure log runs inside the
    preflight's except handler, so a snapshot too malformed to name its
    conversation must still leave the plain copy on screen, not raise."""
    from types import SimpleNamespace

    from tldw_chatbook.Chat.trajectory import TrajectorySnapshot

    malformed = TrajectorySnapshot(
        turns=(SimpleNamespace(turn_id="t1", records=(object(),)),)  # type: ignore[arg-type]
    )
    app = _TraceHost()
    async with app.run_test(size=(80, 24)) as pilot:
        dialog = TraceExportDialog(malformed)
        await app.push_screen(dialog)
        for _ in range(20):
            await pilot.pause()
            status = str(dialog.query_one("#trace-export-status", Static).render())
            if "Export failed" in status:
                break
        assert app.screen is dialog
        assert "Export failed: part of this Trace could not be checked" in status
        assert dialog.query_one("#trace-export-submit").disabled


@pytest.mark.asyncio
async def test_a_write_failing_while_navigation_closes_does_not_end_the_app(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """TASK-47106 review re-triage: Cancel is refused while the bundle is
    written, but navigation dismisses the dialog anyway. A write that failed
    inside the removal window reported into the dropped status line and
    controls, and the export worker's ``NoMatches`` ended the app."""
    import asyncio
    import threading

    from textual.worker import WorkerState

    from Tests.UI.removal_window import hold_exit, until

    entered, release, hold = threading.Event(), threading.Event(), asyncio.Event()

    def held_fail(_path, _payload):
        entered.set()
        release.wait(5)
        raise OSError("disk unavailable")

    monkeypatch.setattr(
        "tldw_chatbook.Widgets.Console.trace_export_dialog.write_trajectory_export",
        held_fail,
    )
    app = _TraceHost()
    async with app.run_test(size=(80, 30)) as pilot:
        dialog = TraceExportDialog(base_snapshot())
        await app.push_screen(dialog)
        await pilot.pause()
        dialog.query_one("#trace-export-path", Input).value = str(tmp_path / "t.json")
        dialog.query_one("#trace-export-submit").press()
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            (worker,) = [w for w in app.workers if w.group == "trace-export-write"]
            hold_exit(dialog.query_one("#trace-export-title"), hold)
            dialog.dismiss(None)  # As app navigation closes every overlay.
            await until(
                lambda: not dialog.query("#trace-export-status"),
                "the status line never left",
            )
            release.set()
            await until(lambda: worker.is_finished, "the write never finished")
        finally:
            release.set()
            hold.set()
        await until(lambda: not dialog.is_attached, "the dialog never unmounted")
        assert worker.state is WorkerState.SUCCESS, repr(worker.error)
        assert app.is_running
