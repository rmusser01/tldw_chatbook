"""Tests for app-free KanbanViewService and v3 kanban.* protocol (TASK-51264)."""

from __future__ import annotations

import ast
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from tldw_chatbook.Canvas.control_protocol import (
    CONTROL_PROTOCOL_VERSION,
    CanvasControlBroker,
    CanvasControlClient,
    ControlMessage,
    ControlProtocolError,
    decode_control_frame,
    encode_control_frame,
)
from tldw_chatbook.Kanban_Interop.board_catalog import KanbanBoardCatalog
from tldw_chatbook.Kanban_Interop.board_models import (
    BoardCapabilities,
    BoardRef,
    BoardSnapshot,
    CardView,
    ChecklistItemView,
)
from tldw_chatbook.Kanban_Interop.board_source import StaleCardConflictError
from tldw_chatbook.Kanban_Interop.kanban_view_service import (
    KanbanActionDescriptor,
    KanbanBoardSummary,
    KanbanCapabilitiesView,
    KanbanCardDetail,
    KanbanCardSummary,
    KanbanColumnSummary,
    KanbanViewService,
    KanbanViewSnapshot,
)
from tldw_chatbook.Kanban_Interop.local_kanban_service import LocalKanbanService
from tldw_chatbook.Kanban_Interop.protocol import (
    KANBAN_PROTOCOL_SCHEMA_VERSION,
    KanbanChangedEvent,
    KanbanCommandRequest,
    KanbanCommandResponse,
    KanbanProtocolHostHandler,
    KanbanSnapshotRequest,
    KanbanSnapshotResponse,
    build_kanban_protocol_fixtures,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES_DIR = REPO_ROOT / "Tests" / "fixtures" / "protocol" / "kanban"


def test_kanban_service_and_protocol_are_textual_free() -> None:
    """Neither kanban_view_service nor protocol imports Textual or UI."""
    for rel in (
        "tldw_chatbook/Kanban_Interop/board_models.py",
        "tldw_chatbook/Kanban_Interop/kanban_view_service.py",
        "tldw_chatbook/Kanban_Interop/protocol.py",
    ):
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("textual")
                    assert not alias.name.startswith("tldw_chatbook.UI")
                    assert not alias.name.startswith("tldw_chatbook.Widgets")
                    assert not alias.name.startswith("tldw_chatbook.app")
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("textual")
                assert not node.module.startswith("tldw_chatbook.UI")
                assert not node.module.startswith("tldw_chatbook.Widgets")
                assert not node.module.startswith("tldw_chatbook.app")


@pytest.mark.asyncio
async def test_kanban_view_service_full_local_sqlite_lifecycle(tmp_path: Path) -> None:
    """Drive full Kanban board & card lifecycle against real SQLite with zero Textual."""
    store = LocalKanbanService(db_path=tmp_path / "kanban.db")
    service = KanbanViewService.from_local_service(store)
    observed_revisions: list[int] = []
    unsub = service.subscribe(lambda snap: observed_revisions.append(snap.revision))

    empty_snap = await service.snapshot()
    assert empty_snap.has_board is False
    assert empty_snap.source_kind == "none"
    assert empty_snap.columns == ()
    assert empty_snap.revision == 1

    # Bootstrap default board (Personal: To Do / Doing / Done)
    boot = await service.bootstrap_board()
    assert boot.accepted is True
    assert boot.snapshot is not None
    assert boot.snapshot.has_board is True
    assert boot.snapshot.board_name == "Personal"
    assert [c.status for c in boot.snapshot.columns] == ["To Do", "Doing", "Done"]
    assert boot.snapshot.revision == 2

    # Create three cards in To Do
    c1 = await service.create_card(
        title="Alpha card",
        status="To Do",
        description="Line 1\nLine 2",
        priority="high",
        labels=("backend",),
    )
    assert c1.accepted is True and c1.snapshot is not None
    c1_id = c1.snapshot.selected_card_id
    assert c1.snapshot.selected_card is not None
    assert c1.snapshot.selected_card.description == "Line 1\nLine 2"

    c2 = await service.create_card(title="Beta card", status="To Do", priority="low")
    assert c2.accepted is True and c2.snapshot is not None
    c2_id = c2.snapshot.selected_card_id

    c3 = await service.create_card(
        title="Gamma card", status="To Do", priority="high", labels=("backend",)
    )
    assert c3.accepted is True and c3.snapshot is not None
    c3_id = c3.snapshot.selected_card_id

    # Filter to priority=high (hides Beta) and reorder Gamma up past Alpha
    filt = await service.set_filter(priority="high")
    assert filt.accepted is True and filt.snapshot is not None
    todo_col = filt.snapshot.columns[0]
    assert todo_col.total_count == 3
    assert todo_col.visible_count == 2
    assert [c.card_id for c in todo_col.cards] == [c1_id, c3_id]

    reordered = await service.reorder_card(c3_id, -1)
    assert reordered.accepted is True and reordered.snapshot is not None
    assert [c.card_id for c in reordered.snapshot.columns[0].cards] == [c3_id, c1_id]

    # Clear filter and verify Beta stayed cleanly ordered after Gamma
    cleared = await service.clear_filters()
    assert cleared.accepted is True and cleared.snapshot is not None
    assert [c.card_id for c in cleared.snapshot.columns[0].cards] == [
        c3_id,
        c1_id,
        c2_id,
    ]

    # Move Gamma right (To Do -> Doing)
    moved = await service.move_card_relative(c3_id, 1)
    assert moved.accepted is True and moved.snapshot is not None
    assert moved.snapshot.selected_column == "Doing"
    assert moved.snapshot.selected_card_id == c3_id

    # Checklist add + toggle
    added_cl = await service.add_checklist_item(c3_id, "Verify Rust mirror")
    assert added_cl.accepted is True and added_cl.snapshot is not None
    assert added_cl.snapshot.selected_card is not None
    assert len(added_cl.snapshot.selected_card.checklists) == 1
    item = added_cl.snapshot.selected_card.checklists[0]
    assert item.checked is False

    toggled = await service.toggle_checklist_item(
        c3_id, item.checklist_id, item.item_id, True
    )
    assert toggled.accepted is True and toggled.snapshot is not None
    assert toggled.snapshot.selected_card is not None
    assert toggled.snapshot.selected_card.checklist_done == 1
    assert toggled.snapshot.selected_card.checklist_total == 1

    # Update card title & clear priority
    updated = await service.update_card(
        c3_id, title="Gamma updated", clear_priority=True
    )
    assert updated.accepted is True and updated.snapshot is not None
    assert updated.snapshot.selected_card is not None
    assert updated.snapshot.selected_card.title == "Gamma updated"
    assert updated.snapshot.selected_card.priority == ""

    # Deep-link nav context
    nav = await service.apply_nav_context(card_id=c2_id)
    assert nav.accepted is True and nav.snapshot is not None
    assert nav.snapshot.selected_card_id == c2_id
    assert nav.snapshot.selected_column == "To Do"

    # Cursor movement right lands on Doing
    right = await service.move_selection("right")
    assert right.accepted is True and right.snapshot is not None
    assert right.snapshot.selected_column == "Doing"

    # Archive & delete
    archived = await service.archive_card(c2_id)
    assert archived.accepted is True
    deleted = await service.delete_card(c1_id)
    assert deleted.accepted is True and deleted.snapshot is not None
    all_ids = [
        card.card_id
        for col in deleted.snapshot.columns
        for card in col.cards
    ]
    assert all_ids == [c3_id]

    unsub()
    assert observed_revisions == sorted(set(observed_revisions))
    assert observed_revisions[-1] == service.revision


@pytest.mark.asyncio
async def test_kanban_view_service_readonly_lazy_detail_and_stale_conflict() -> None:
    """Verify read-only refusal, lazy detail hydration, and Backlog.md stale-conflict reload."""
    ro_ref = BoardRef(
        board_key="backlog_md:/repo/readonly",
        source_kind="backlog_md",
        name="Readonly Backlog",
        read_only=True,
        origin="workspace",
    )
    rw_ref = BoardRef(
        board_key="backlog_md:/repo/writable",
        source_kind="backlog_md",
        name="Writable Backlog",
        read_only=False,
        origin="config",
    )
    summary_card = CardView(
        id="TASK-1",
        list_id="To Do",
        title="Lazy task",
        status="To Do",
        description="",
        details_loaded=False,
    )
    detailed_card = replace(
        summary_card,
        description="Full hydrated body",
        details_loaded=True,
        checklists=(
            ChecklistItemView(
                checklist_id="ac",
                checklist_name="AC",
                item_id="1",
                text="Done",
                checked=True,
            ),
        ),
        checklist_done=1,
        checklist_total=1,
    )

    class _FakeAdapter:
        def __init__(self, *, stale_on_update: bool) -> None:
            self.stale_on_update = stale_on_update
            self.detail_calls = 0

        def get_card_fingerprint(self, card_id: str) -> tuple[int, int]:
            return (123, 456)

        async def update_card(self, board_ref: BoardRef, card_id: str, payload: Any) -> CardView:
            if self.stale_on_update:
                raise StaleCardConflictError("changed externally")
            return detailed_card

    class _FakeCatalog:
        def __init__(self) -> None:
            self.last_key = ""
            self.ro_adapter = _FakeAdapter(stale_on_update=False)
            self.rw_adapter = _FakeAdapter(stale_on_update=True)
            self.detail_calls = 0

        def get_last_board_key(self) -> str:
            return self.last_key

        def set_last_board_key(self, key: str) -> None:
            self.last_key = key

        async def list_boards(self, *, allow_lazy_local_skip: bool = False) -> list[BoardRef]:
            return [ro_ref, rw_ref]

        async def resolve_board(
            self, key: str, *, allow_lazy_local_skip: bool = False
        ) -> BoardRef | None:
            for b in (ro_ref, rw_ref):
                if b.board_key == key:
                    return b
            return None

        def adapter_for(self, board_ref: BoardRef) -> _FakeAdapter:
            return self.ro_adapter if board_ref.read_only else self.rw_adapter

        async def load_snapshot(self, board_ref: BoardRef) -> BoardSnapshot:
            return BoardSnapshot(
                board_id=None,
                board_name=board_ref.name,
                statuses=("To Do", "Done"),
                columns={"To Do": (summary_card,), "Done": ()},
                board_ref=board_ref,
                capabilities=BoardCapabilities.backlog_md(read_only=board_ref.read_only),
            )

        async def load_card_detail(
            self, board_ref: BoardRef, card_id: str
        ) -> CardView | None:
            self.detail_calls += 1
            return detailed_card if card_id == "TASK-1" else None

    catalog = _FakeCatalog()
    service = KanbanViewService(catalog=catalog)  # type: ignore[arg-type]

    snap = await service.snapshot()
    assert snap.active_board_key == ro_ref.board_key
    assert snap.selected_card is not None
    assert snap.selected_card.details_loaded is True
    assert snap.selected_card.description == "Full hydrated body"
    assert catalog.detail_calls == 1

    # Read-only refusal
    refused = await service.create_card(title="Blocked")
    assert refused.accepted is False
    assert refused.status == "declined"
    assert refused.reason == "board_read_only"

    # Switch to writable backlog board and trigger StaleCardConflictError
    switched = await service.select_board(rw_ref.board_key)
    assert switched.accepted is True
    assert catalog.last_key == rw_ref.board_key

    # Delete is unsupported on Backlog.md capability
    del_refused = await service.delete_card("TASK-1")
    assert del_refused.accepted is False
    assert del_refused.reason == "unsupported_capability"

    # Update hits stale conflict -> declined + reloads snapshot
    rev_before = service.revision
    conflict = await service.update_card("TASK-1", title="New title")
    assert conflict.accepted is False
    assert conflict.status == "declined"
    assert conflict.reason == "stale_card_conflict"
    assert conflict.revision == rev_before + 1


def test_committed_kanban_golden_fixtures_match_and_roundtrip() -> None:
    """Committed golden fixtures under Tests/fixtures/protocol/kanban stay in sync."""
    expected = build_kanban_protocol_fixtures()
    assert sorted(p.name for p in FIXTURES_DIR.glob("*.json")) == sorted(expected.keys())

    for name, expected_obj in expected.items():
        raw_text = (FIXTURES_DIR / name).read_text(encoding="utf-8")
        committed = json.loads(raw_text)
        assert committed == expected_obj, f"Fixture drift in {name}"

        msg = ControlMessage(
            committed["version"],
            committed["type"],
            committed["request_id"],
            committed.get("deadline_ms"),
            committed["payload"],
        )
        decoded_frame = decode_control_frame(encode_control_frame(msg)[4:])
        assert decoded_frame.message_type == msg.message_type

        if msg.message_type == "kanban.snapshot.request":
            parsed = KanbanSnapshotRequest.from_control_message(decoded_frame)
            assert parsed.to_payload() == committed["payload"]
        elif msg.message_type == "kanban.snapshot.response":
            parsed = KanbanSnapshotResponse.from_control_message(decoded_frame)
            assert parsed.schema_version == KANBAN_PROTOCOL_SCHEMA_VERSION
            assert parsed.to_payload() == committed["payload"]
        elif msg.message_type == "kanban.command.request":
            parsed = KanbanCommandRequest.from_control_message(decoded_frame)
            assert parsed.to_payload() == committed["payload"]
        elif msg.message_type == "kanban.command.response":
            parsed = KanbanCommandResponse.from_control_message(decoded_frame)
            assert parsed.to_payload() == committed["payload"]
        elif msg.message_type == "kanban.changed":
            parsed = KanbanChangedEvent.from_control_message(decoded_frame)
            assert parsed.to_payload() == committed["payload"]


def test_kanban_protocol_rejects_invalid_messages() -> None:
    """Validate strict per-action keys, bounds, bool-vs-int, and consistency checks."""
    # Invalid action
    with pytest.raises(ControlProtocolError, match="invalid_kanban_action"):
        KanbanCommandRequest.from_control_message(
            ControlMessage(
                CONTROL_PROTOCOL_VERSION,
                "kanban.command.request",
                "req-1",
                None,
                {"action": "drop_table"},
            )
        )

    # Extra key disallowed on refresh
    with pytest.raises(ControlProtocolError, match="unknown_payload_field"):
        KanbanCommandRequest.from_control_message(
            ControlMessage(
                CONTROL_PROTOCOL_VERSION,
                "kanban.command.request",
                "req-2",
                None,
                {"action": "refresh", "card_id": "1"},
            )
        )

    # Invalid delta (bool or 0 or 2)
    for bad_delta in (True, 0, 2, -2):
        with pytest.raises(ControlProtocolError, match="invalid_kanban_delta"):
            KanbanCommandRequest.from_control_message(
                ControlMessage(
                    CONTROL_PROTOCOL_VERSION,
                    "kanban.command.request",
                    "req-3",
                    None,
                    {"action": "reorder_card", "card_id": "1", "delta": bad_delta},
                )
            )

    # Invalid direction
    with pytest.raises(ControlProtocolError, match="invalid_kanban_direction"):
        KanbanCommandRequest.from_control_message(
            ControlMessage(
                CONTROL_PROTOCOL_VERSION,
                "kanban.command.request",
                "req-4",
                None,
                {"action": "move_selection", "direction": "diagonal"},
            )
        )

    # Control char in card_id
    with pytest.raises(ControlProtocolError, match="invalid_kanban_card_id"):
        KanbanCommandRequest.from_control_message(
            ControlMessage(
                CONTROL_PROTOCOL_VERSION,
                "kanban.command.request",
                "req-5",
                None,
                {"action": "select_card", "card_id": "1\x1b[31m"},
            )
        )

    # Declined response without reason
    with pytest.raises(ControlProtocolError, match="invalid_payload_field"):
        KanbanCommandResponse.from_control_message(
            ControlMessage(
                CONTROL_PROTOCOL_VERSION,
                "kanban.command.response",
                "req-6",
                None,
                {
                    "action": "delete_card",
                    "accepted": False,
                    "revision": 1,
                    "status": "declined",
                    "message": "Read-only",
                    "severity": "warning",
                },
            )
        )

    # Unsupported schema_version on snapshot
    snap_fixture = build_kanban_protocol_fixtures()["kanban_snapshot_response.json"]
    bad_payload = dict(snap_fixture["payload"])
    bad_payload["schema_version"] = 99
    with pytest.raises(ControlProtocolError, match="unsupported_schema_version"):
        KanbanSnapshotResponse.from_payload(bad_payload)

    # Disallowed control chars in multiline description (ANSI ESC, NUL, C1 CSI)
    for bad_desc in ("ok\x1b[31mred", "ok\x00nul", "ok\u009b31m"):
        with pytest.raises(ControlProtocolError, match="invalid_payload_field"):
            KanbanCommandRequest.from_control_message(
                ControlMessage(
                    CONTROL_PROTOCOL_VERSION,
                    "kanban.command.request",
                    "req-desc",
                    None,
                    {
                        "action": "create_card",
                        "title": "Valid",
                        "description": bad_desc,
                    },
                )
            )

    # Missing required key -> missing_payload_field; unknown key -> unknown_payload_field
    missing_payload = dict(snap_fixture["payload"])
    missing_payload.pop("board_name")
    with pytest.raises(ControlProtocolError, match="missing_payload_field"):
        KanbanSnapshotResponse.from_payload(missing_payload)

    extra_payload = dict(snap_fixture["payload"])
    extra_payload["unexpected_extra"] = 1
    with pytest.raises(ControlProtocolError, match="unknown_payload_field"):
        KanbanSnapshotResponse.from_payload(extra_payload)

    # Cross-field snapshot invariants:
    # 1. has_board=False with non-empty active_board_key
    bad_empty = dict(snap_fixture["payload"])
    bad_empty.update(
        has_board=False,
        source_kind="none",
        columns=[],
        selected_column="",
        selected_card_id="",
    )
    bad_empty.pop("selected_card", None)
    with pytest.raises(ControlProtocolError, match="invalid_payload_field"):
        KanbanSnapshotResponse.from_payload(bad_empty)

    # 2. selected_card_id missing from columns
    bad_sel = dict(snap_fixture["payload"])
    bad_sel["selected_card_id"] = "999"
    with pytest.raises(ControlProtocolError, match="invalid_payload_field"):
        KanbanSnapshotResponse.from_payload(bad_sel)

    # 3. selected_card omitted when selected_card_id is non-empty
    bad_detail = dict(snap_fixture["payload"])
    bad_detail.pop("selected_card", None)
    with pytest.raises(ControlProtocolError, match="invalid_payload_field"):
        KanbanSnapshotResponse.from_payload(bad_detail)


@pytest.mark.asyncio
async def test_backlog_md_real_adapter_stale_conflict_detects_external_disk_edit(
    tmp_path: Path,
) -> None:
    """Real BacklogMdBoardAdapter detects external on-disk edit via cached observed fingerprint."""
    project_root = tmp_path / "proj"
    backlog_dir = project_root / "backlog"
    tasks_dir = backlog_dir / "tasks"
    tasks_dir.mkdir(parents=True)
    (backlog_dir / "config.yml").write_text(
        'project_name: "Disk Test"\nstatuses:\n  - "To Do"\n  - "Done"\n',
        encoding="utf-8",
    )
    task_file = tasks_dir / "task-1 - Original.md"
    task_file.write_text(
        "---\nid: task-1\ntitle: Original title\nstatus: To Do\n---\n\nInitial body.\n",
        encoding="utf-8",
    )

    cfg: dict[str, dict[str, Any]] = {
        "kanban": {"backlog_projects": [str(project_root)]}
    }
    lock_dir = tmp_path / "locks"
    lock_dir.mkdir(parents=True)
    catalog = KanbanBoardCatalog(
        app_config_getter=lambda: cfg,
        lock_dir=lock_dir,
        config_reader=lambda section: cfg.get(section, {}),
        config_saver=lambda section, key, val: (
            cfg.setdefault(section, {}).__setitem__(key, val) or True
        ),
    )
    service = KanbanViewService(catalog=catalog)

    initial = await service.snapshot()
    assert initial.has_board is True
    assert initial.selected_card_id == "task-1"
    assert initial.selected_card is not None
    assert initial.selected_card.title == "Original title"

    # Simulate concurrent external edit on disk (different size + content).
    task_file.write_text(
        "---\nid: task-1\ntitle: External disk edit\nstatus: To Do\n---\n\nEdited by another process.\n",
        encoding="utf-8",
    )

    conflict = await service.update_card("task-1", title="Stale client edit")
    assert conflict.accepted is False
    assert conflict.status == "declined"
    assert conflict.reason == "stale_card_conflict"
    assert conflict.snapshot is not None
    assert conflict.snapshot.selected_card is not None
    assert conflict.snapshot.selected_card.title == "External disk edit"


def test_kanban_wire_projection_caps_large_boards_and_sanitizes_control_chars() -> None:
    """Host projection caps oversized 8308-task boards, preserves selection, and strips control chars."""
    cards = tuple(
        KanbanCardSummary(
            card_id=f"task-{i}",
            display_id=f"task-{i}",
            title=f"Task {i}\nwith\x1b[31m escape",
            status="To Do",
            priority="high",
            due_date="",
            labels=tuple(f"lbl-{j}" for j in range(80)),
            assignees=(),
            milestone="",
            checklist_done=5,
            checklist_total=3,  # intentionally inconsistent; projection clamps done <= total
            details_loaded=True,
        )
        for i in range(600)
    )
    selected_detail = KanbanCardDetail(
        card_id="task-599",
        display_id="task-599",
        title="Task 599\nline2",
        status="To Do",
        description=("A" * 70_000) + "\x00\x1b[31m\nkeep",
        priority="high",
        due_date="",
        labels=("architecture",),
        assignees=(),
        milestone="",
        checklist_done=0,
        checklist_total=0,
        checklists=(),
        updated_at="",
        details_loaded=True,
    )
    huge_snap = KanbanViewSnapshot(
        revision=5,
        boards=(
            KanbanBoardSummary(
                board_key="local:1",
                source_kind="local",
                name="Massive\nBoard",
                read_only=False,
                origin="local_db",
            ),
        ),
        active_board_key="local:1",
        board_name="Massive\nBoard",
        source_kind="local",
        has_board=True,
        capabilities=KanbanCapabilitiesView(),
        filter_text="",
        filter_priority="",
        filter_label="",
        available_priorities=("low", "medium", "high", "urgent"),
        available_labels=tuple(f"label-{i}" for i in range(100)),
        status_line="Massive\nStatus",
        parse_warnings=tuple(f"YAML error line 1\nline 2\x1b[31m #{i}" for i in range(40)),
        columns=(
            KanbanColumnSummary(
                status="To Do",
                list_id="1",
                total_count=8308,
                visible_count=600,
                cards=cards,
            ),
        ),
        selected_column="To Do",
        selected_card_id="task-599",
        selected_card=selected_detail,
        actions=(
            KanbanActionDescriptor(
                action_id="refresh", label="Refresh", enabled=True, reason=""
            ),
        ),
    )

    wire = KanbanSnapshotResponse.from_view_snapshot(huge_snap)
    assert wire.columns[0].total_count == 8308
    assert wire.columns[0].visible_count == 500
    assert len(wire.columns[0].cards) == 500
    assert wire.selected_card_id == "task-599"
    assert wire.selected_card is not None
    assert any(c.card_id == "task-599" for c in wire.columns[0].cards)
    assert len(wire.available_labels) == 64
    assert len(wire.parse_warnings) == 32
    assert "\n" not in wire.parse_warnings[0]
    assert "\x1b" not in wire.parse_warnings[0]
    assert "\x00" not in wire.selected_card.description
    assert "\x1b" not in wire.selected_card.description
    assert len(wire.selected_card.description.encode("utf-8")) <= 65_536


@pytest.mark.asyncio
async def test_kanban_apply_nav_context_missing_board_and_lazy_init_hydration(
    tmp_path: Path,
) -> None:
    """First-call decline still hydrates/bumps revision; missing nav board preserves state."""
    store = LocalKanbanService(db_path=tmp_path / "kanban_nav.db")
    service = KanbanViewService.from_local_service(store)
    await service.bootstrap_board()
    created = await service.create_card(title="Stay here", status="To Do")
    assert created.snapshot is not None
    orig_board_key = created.snapshot.active_board_key

    # Fresh service over same DB: first call is a declined select_card -> must still bump rev >= 1
    fresh = KanbanViewService.from_local_service(store)
    declined = await fresh.select_card("does-not-exist")
    assert declined.accepted is False
    assert declined.revision >= 1
    assert declined.snapshot is not None
    assert declined.snapshot.has_board is True
    assert declined.snapshot.selected_card is not None
    assert declined.snapshot.selected_card.details_loaded is True

    # Set filter on loaded service, then apply_nav_context for a missing board -> must preserve state
    await service.set_filter(text="Stay")
    rev_before = service.revision
    bad_nav = await service.apply_nav_context(
        board_key="local:999999", card_id="999"
    )
    assert bad_nav.accepted is False
    assert bad_nav.reason == "board_not_found"
    assert service.active_board_key == orig_board_key
    assert service.filter_state.text == "Stay"
    assert service.revision == rev_before


@pytest.mark.asyncio
@pytest.mark.loopback_network
async def test_kanban_protocol_roundtrips_over_canvas_control_broker(
    tmp_path: Path,
) -> None:
    """Exercise live CanvasControlBroker <-> CanvasControlClient with kanban.* RPCs & changed events."""
    store = LocalKanbanService(db_path=tmp_path / "kanban_loopback.db")
    service = KanbanViewService.from_local_service(store)
    handler = KanbanProtocolHostHandler(service)

    snapshot_id = "a" * 64
    broker = CanvasControlBroker(runtime_snapshot_id=snapshot_id)
    await broker.start()
    launch = broker.issue_child("kanban-host")
    client = CanvasControlClient(
        launch.environment,
        runtime_snapshot_id=snapshot_id,
        handler=handler.handle_message,
    )
    try:
        await client.start()
        await broker.wait_connected("kanban-host", timeout=5.0)
        # 1. Initial empty snapshot
        snap_reply = await broker.request(
            "kanban-host",
            "kanban.snapshot.request",
            {"refresh": True},
            timeout=5.0,
        )
        snap = KanbanSnapshotResponse.from_control_message(snap_reply)
        assert snap.has_board is False

        # 2. Bootstrap board & create a card over RPC
        boot_reply = await broker.request(
            "kanban-host",
            "kanban.command.request",
            {"action": "bootstrap_board"},
            timeout=5.0,
        )
        boot = KanbanCommandResponse.from_control_message(boot_reply)
        assert boot.accepted is True
        assert boot.snapshot is not None
        assert boot.snapshot.board_name == "Personal"

        create_reply = await broker.request(
            "kanban-host",
            "kanban.command.request",
            {"action": "create_card", "title": "Loopback card", "status": "To Do"},
            timeout=5.0,
        )
        created = KanbanCommandResponse.from_control_message(create_reply)
        assert created.accepted is True
        assert created.snapshot is not None
        assert created.snapshot.selected_card is not None
        assert created.snapshot.selected_card.title == "Loopback card"

        # 3. Push coalescable kanban.changed burst (rev 1 then current) + FIFO barrier
        stale_evt = dict(service.changed_event_payload(), revision=1)
        latest_evt = service.changed_event_payload()
        await client.send_kanban_changed_event(stale_evt)
        await client.send_kanban_changed_event(latest_evt)
        barrier = await broker.request(
            "kanban-host", "kanban.snapshot.request", {}, timeout=5.0
        )
        assert barrier.message_type == "kanban.snapshot.response"

        ev = await broker.next_event("kanban-host", timeout=2.0)
        assert ev.message_type == "kanban.changed"
        changed = KanbanChangedEvent.from_control_message(ev)
        assert changed.revision == service.revision
        assert changed.visible_card_count == 1
    finally:
        await client.aclose()
        await broker.aclose()
