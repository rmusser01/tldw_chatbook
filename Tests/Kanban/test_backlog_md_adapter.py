"""Tests for the in-tree Backlog.md Kanban board adapter (Task 3 / ADR-383)."""

from __future__ import annotations

import os
import re
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from tldw_chatbook.Kanban_Interop.backlog_md_adapter import (
    BacklogMdBoardAdapter,
    BacklogProjectConfig,
    parse_backlog_config,
)
from tldw_chatbook.Kanban_Interop.board_source import (
    CardCreatePayload,
    CardUpdatePayload,
    KanbanBoardSource,
    ReadOnlyBoardError,
    StaleCardConflictError,
)
from tldw_chatbook.UI.Kanban.board_models import BoardCapabilities, BoardRef


def _init_project(
    root: Path,
    config_yaml: str = (
        'project_name: "Demo Project"\n'
        'default_status: "To Do"\n'
        'statuses: ["To Do", "In Progress", "Done"]\n'
        'task_prefix: "task"\n'
    ),
) -> Path:
    backlog_dir = root / "backlog"
    (backlog_dir / "tasks").mkdir(parents=True, exist_ok=True)
    (backlog_dir / "config.yml").write_text(config_yaml, encoding="utf-8")
    return root


def _write_task(path: Path, content: str, *, mode: int = 0o644) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    os.chmod(path, mode)
    return path


def _cross_parse_with_backlog_py(markdown_text: str) -> None:
    """Verify 100% parse compatibility with backlog_py when available in .venv."""
    try:
        from backlog_py.markdown.task_parser import parse_task_markdown
    except ImportError:
        return
    parsed = parse_task_markdown(markdown_text)
    assert isinstance(parsed.frontmatter, dict)
    assert parsed.frontmatter.get("id")
    assert parsed.frontmatter.get("title")


def test_parse_backlog_config_supports_snake_case_camel_case_and_defaults(
    tmp_path: Path,
) -> None:
    camel_root = _init_project(
        tmp_path / "camel",
        config_yaml=(
            'projectName: "Camel Project"\n'
            'defaultStatus: "in progress"\n'
            'statuses: ["To Do", "In Progress", "Done"]\n'
            "includeDateTimeInDates: false\n"
            'taskPrefix: "feat"\n'
            "zeroPaddedIds: 4\n"
            'priorities: ["urgent", "high", "low"]\n'
        ),
    )
    camel_cfg = parse_backlog_config(camel_root)
    assert isinstance(camel_cfg, BacklogProjectConfig)
    assert camel_cfg.project_name == "Camel Project"
    assert camel_cfg.statuses == ("To Do", "In Progress", "Done")
    assert camel_cfg.default_status == "In Progress"
    assert camel_cfg.include_datetime_in_dates is False
    assert camel_cfg.task_prefix == "feat"
    assert camel_cfg.zero_padded_ids == 4
    assert camel_cfg.priorities == ("urgent", "high", "low")

    minimal_root = _init_project(tmp_path / "minimal", config_yaml="{}\n")
    minimal_cfg = parse_backlog_config(minimal_root)
    assert minimal_cfg.project_name == "minimal"
    assert minimal_cfg.statuses == ("To Do", "In Progress", "Done")
    assert minimal_cfg.default_status == "To Do"
    assert minimal_cfg.task_prefix == "task"
    assert minimal_cfg.zero_padded_ids is None
    assert minimal_cfg.include_datetime_in_dates is True
    assert minimal_cfg.priorities == ("high", "medium", "low")


@pytest.mark.asyncio
async def test_loads_config_statuses_case_insensitively_and_appends_unknown_statuses(
    tmp_path: Path,
) -> None:
    root = _init_project(tmp_path / "repo")
    lock_dir = tmp_path / "locks"

    _write_task(
        root / "backlog/tasks/task-1 - Lowercase-status.md",
        "---\n"
        "id: TASK-1\n"
        "title: Lowercase status\n"
        "status: to do\n"
        "assignee: '@alice'\n"
        "labels: backend\n"
        "updated_date: '2026-05-01 10:00'\n"
        "---\n",
    )
    _write_task(
        root / "backlog/tasks/task-2 - Blank-status.md",
        "---\n"
        "id: TASK-2\n"
        "title: Blank status defaults\n"
        "status: ''\n"
        "assignee:\n"
        "  - '@bob'\n"
        "labels:\n"
        "  - cli\n"
        "  - ux\n"
        "updated_date: '2026-05-02 10:00'\n"
        "---\n",
    )
    _write_task(
        root / "backlog/tasks/task-3 - Ordinal-wins.md",
        "---\n"
        "id: TASK-3\n"
        "title: Ordinal pins to top\n"
        "status: To Do\n"
        "ordinal: 500\n"
        "updated_date: '2026-04-01 08:00'\n"
        "---\n",
    )
    _write_task(
        root / "backlog/tasks/task-10.2 - Child-newer-id.md",
        "---\n"
        "id: TASK-10.2\n"
        "title: Child 10.2\n"
        "status: To Do\n"
        "updated_date: '2026-05-02 10:00'\n"
        "---\n",
    )
    _write_task(
        root / "backlog/tasks/task-4 - Blocked-custom.md",
        "---\n"
        "id: TASK-4\n"
        "title: Blocked task\n"
        "status: Blocked\n"
        "---\n",
    )
    _write_task(
        root / "backlog/tasks/task-5 - Awaiting-review.md",
        "---\n"
        "id: TASK-5\n"
        "title: Awaiting review\n"
        "status: Awaiting Review\n"
        "---\n",
    )

    adapter = BacklogMdBoardAdapter(root, lock_dir=lock_dir)
    assert isinstance(adapter, KanbanBoardSource)
    board_ref = adapter.make_board_ref(origin="workspace")
    assert board_ref.board_key == f"backlog_md:{root.resolve()}"
    assert board_ref.source_kind == "backlog_md"
    assert board_ref.origin == "workspace"
    assert board_ref.project_root == str(root.resolve())

    snapshot = await adapter.load_snapshot(board_ref)
    assert snapshot.board_id is None
    assert snapshot.board_name == "Demo Project"
    assert snapshot.board_ref == board_ref
    assert snapshot.capabilities == BoardCapabilities.backlog_md(read_only=False)
    assert snapshot.statuses == (
        "To Do",
        "In Progress",
        "Done",
        "Awaiting Review",
        "Blocked",
    )

    # Order inside "To Do": explicit ordinal (TASK-3) first, then newest updated_date
    # with higher numeric_id_tuple breaking ties (TASK-10.2 before TASK-2), then TASK-1.
    todo_cards = snapshot.columns["To Do"]
    assert [card.id for card in todo_cards] == ["TASK-3", "TASK-10.2", "TASK-2", "TASK-1"]
    assert all(card.details_loaded is False for card in todo_cards)

    task_1 = next(card for card in todo_cards if card.id == "TASK-1")
    assert task_1.assignees == ("@alice",)
    assert task_1.labels == ("backend",)
    assert task_1.status == "To Do"

    assert [c.id for c in snapshot.columns["Blocked"]] == ["TASK-4"]
    assert [c.id for c in snapshot.columns["Awaiting Review"]] == ["TASK-5"]
    assert snapshot.available_labels == ("backend", "cli", "ux")


@pytest.mark.asyncio
async def test_scan_cache_skips_unchanged_files_and_invalidates_on_mtime_change(
    tmp_path: Path,
) -> None:
    root = _init_project(tmp_path / "repo")
    lock_dir = tmp_path / "locks"
    file_a = _write_task(
        root / "backlog/tasks/task-1 - First.md",
        "---\n"
        "id: TASK-1\n"
        "title: First task\n"
        "status: To Do\n"
        "---\n\n"
        "## Description\n\n"
        "<!-- SECTION:DESCRIPTION:BEGIN -->\n"
        "Detailed body\n"
        "<!-- SECTION:DESCRIPTION:END -->\n\n"
        "## Acceptance Criteria\n"
        "<!-- AC:BEGIN -->\n"
        "- [x] #1 Done criterion\n"
        "- [ ] #2 Open criterion\n"
        "<!-- AC:END -->\n",
    )
    file_b = _write_task(
        root / "backlog/tasks/task-2 - Second.md",
        "---\nid: TASK-2\ntitle: Second task\nstatus: Done\n---\n",
    )

    adapter = BacklogMdBoardAdapter(root, lock_dir=lock_dir)
    ref = adapter.make_board_ref()

    first_snap = await adapter.load_snapshot(ref)
    assert [c.title for c in first_snap.columns["To Do"]] == ["First task"]
    assert first_snap.columns["To Do"][0].details_loaded is False

    # Second load should hit the (mtime_ns, size) cache and read ZERO task files.
    with patch.object(
        BacklogMdBoardAdapter,
        "_read_frontmatter_file",
        wraps=adapter._read_frontmatter_file,
    ) as read_spy:
        second_snap = await adapter.load_snapshot(ref)
        assert read_spy.call_count == 0
        assert second_snap.columns["To Do"][0].title == "First task"

    # Load details for TASK-1; subsequent snapshot surfaces cached checklist counts
    # without re-reading unchanged files and keeps listing cards lightweight.
    detail = await adapter.load_card_detail(ref, "TASK-1")
    assert detail is not None
    assert detail.details_loaded is True
    assert detail.description == "Detailed body"
    assert detail.checklist_done == 1
    assert detail.checklist_total == 2
    assert len(detail.checklists) == 2

    third_snap = await adapter.load_snapshot(ref)
    card_1 = third_snap.columns["To Do"][0]
    assert card_1.details_loaded is False
    assert card_1.checklist_done == 1
    assert card_1.checklist_total == 2

    # Modify only file_b (changing size + mtime_ns); only file_b is re-read.
    _write_task(
        file_b,
        "---\nid: TASK-2\ntitle: Second task updated externally\nstatus: Done\n---\n",
    )
    st = file_b.stat()
    os.utime(file_b, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000))

    with patch.object(
        BacklogMdBoardAdapter,
        "_read_frontmatter_file",
        wraps=adapter._read_frontmatter_file,
    ) as read_spy:
        fourth_snap = await adapter.load_snapshot(ref)
        assert read_spy.call_count == 1
        assert read_spy.call_args.args[0].resolve() == file_b.resolve()
        assert fourth_snap.columns["Done"][0].title == "Second task updated externally"
        assert fourth_snap.columns["To Do"][0].title == "First task"
        assert file_a.exists()


@pytest.mark.asyncio
async def test_create_task_allocates_next_top_level_id_across_tasks_drafts_and_archive(
    tmp_path: Path,
) -> None:
    root = _init_project(tmp_path / "repo")
    lock_dir = tmp_path / "locks"

    _write_task(
        root / "backlog/tasks/task-9.2 - Nested-child.md",
        "---\nid: TASK-9.2\ntitle: Nested child\nstatus: To Do\n---\n",
    )
    _write_task(
        root / "backlog/drafts/task-12 - Draft-idea.md",
        "---\nid: TASK-12\ntitle: Draft idea\nstatus: To Do\n---\n",
    )
    _write_task(
        root / "backlog/archive/tasks/task-15 - Archived-old.md",
        "---\nid: TASK-15\ntitle: Archived old\nstatus: Done\n---\n",
    )

    adapter = BacklogMdBoardAdapter(root, lock_dir=lock_dir)
    ref = adapter.make_board_ref()

    created = await adapter.create_card(
        ref,
        CardCreatePayload(
            title="Implement Cache Layer",
            status="to do",
            description="Add an mtime scan cache.",
            priority="high",
            labels=("perf", "kanban"),
            assignees=("@dev",),
            milestone="v1.0",
        ),
    )
    assert created.id == "TASK-16"
    assert created.status == "To Do"
    assert created.details_loaded is True
    assert created.source_path is not None
    created_path = Path(created.source_path)
    assert created_path.name == "task-16 - Implement-Cache-Layer.md"
    assert (created_path.stat().st_mode & 0o777) == 0o644

    raw_text = created_path.read_text(encoding="utf-8")
    _cross_parse_with_backlog_py(raw_text)
    assert re.search(r"created_date:\s*['\"]?\d{4}-\d{2}-\d{2} \d{2}:\d{2}['\"]?", raw_text)

    # Zero-padded IDs + date-only mode
    padded_root = _init_project(
        tmp_path / "padded",
        config_yaml=(
            'project_name: "Padded"\n'
            'task_prefix: "task"\n'
            "zero_padded_ids: 4\n"
            "include_datetime_in_dates: false\n"
        ),
    )
    _write_task(
        padded_root / "backlog/tasks/task-9.2 - Child.md",
        "---\nid: TASK-9.2\ntitle: Child only\nstatus: To Do\n---\n",
    )
    padded_adapter = BacklogMdBoardAdapter(padded_root, lock_dir=lock_dir)
    padded_ref = padded_adapter.make_board_ref()
    padded_card = await padded_adapter.create_card(
        padded_ref,
        CardCreatePayload(title="Zero Padded Task", status="To Do"),
    )
    assert padded_card.id == "TASK-0010"
    assert padded_card.source_path is not None
    padded_text = Path(padded_card.source_path).read_text(encoding="utf-8")
    _cross_parse_with_backlog_py(padded_text)
    assert re.search(r"created_date:\s*['\"]?\d{4}-\d{2}-\d{2}['\"]?\s*$", padded_text, re.M)
    assert not re.search(r"created_date:\s*['\"]?\d{4}-\d{2}-\d{2} \d{2}:\d{2}", padded_text)


@pytest.mark.asyncio
async def test_surgical_move_and_ac_toggle_preserve_untouched_markdown_and_file_mode(
    tmp_path: Path,
) -> None:
    root = _init_project(tmp_path / "repo")
    lock_dir = tmp_path / "locks"

    original_body = (
        "\n## Description\n\n"
        "<!-- SECTION:DESCRIPTION:BEGIN -->\n"
        "Keep this description intact.\n"
        "<!-- SECTION:DESCRIPTION:END -->\n\n"
        "## Acceptance Criteria\n"
        "<!-- AC:BEGIN -->\n"
        "- [ ] #1 First criterion\n"
        "- [ ] #2 Second criterion\n"
        "<!-- AC:END -->\n\n"
        "## Definition of Done\n"
        "<!-- DOD:BEGIN -->\n"
        "- [ ] #1 Tests green\n"
        "<!-- DOD:END -->\n\n"
        "## Implementation Notes\n\n"
        "Do NOT touch these notes or weird spacing:   exact!\n"
    )
    task_path = _write_task(
        root / "backlog/tasks/task-7 - Surgical-edit.md",
        "---\n"
        "id: TASK-7\n"
        "title: Surgical edit\n"
        "status: To Do\n"
        "assignee: '@alice'\n"
        "created_date: '2026-05-01 09:00'\n"
        "references:\n"
        "  - Docs/spec.md\n"
        "  - ADR-383\n"
        "labels: core\n"
        "---\n"
        + original_body,
        mode=0o644,
    )

    adapter = BacklogMdBoardAdapter(root, lock_dir=lock_dir)
    ref = adapter.make_board_ref()

    # 1. Surgical move: body stays byte-for-byte identical, untouched keys/order remain.
    moved = await adapter.move_card(ref, "TASK-7", "in progress")
    assert moved.status == "In Progress"

    after_move = task_path.read_text(encoding="utf-8")
    _, fm_raw, body_after_move = after_move.split("---\n", 2)
    assert body_after_move == original_body
    fm_after_move = yaml.safe_load(fm_raw)
    assert list(fm_after_move.keys())[:7] == [
        "id",
        "title",
        "status",
        "assignee",
        "created_date",
        "references",
        "labels",
    ]
    assert fm_after_move["references"] == ["Docs/spec.md", "ADR-383"]
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}", str(fm_after_move["updated_date"]))
    assert (task_path.stat().st_mode & 0o777) == 0o644
    _cross_parse_with_backlog_py(after_move)

    # 2. Surgical single-item AC toggle: ONLY line `- [ ] #1 First criterion` flips + updated_date.
    toggled = await adapter.toggle_checklist_item(ref, "TASK-7", "AC", "#1", True)
    assert toggled.details_loaded is True
    assert toggled.checklist_done == 1
    assert toggled.checklist_total == 3

    after_toggle = task_path.read_text(encoding="utf-8")
    _, _, body_after_toggle = after_toggle.split("---\n", 2)
    expected_body_after_toggle = original_body.replace(
        "- [ ] #1 First criterion", "- [x] #1 First criterion", 1
    )
    assert body_after_toggle == expected_body_after_toggle
    assert (task_path.stat().st_mode & 0o777) == 0o644
    _cross_parse_with_backlog_py(after_toggle)

    # 3. Toggle DOD item and add new AC item.
    toggled_dod = await adapter.toggle_checklist_item(ref, "TASK-7", "DOD", "1", True)
    assert toggled_dod.checklist_done == 2
    assert toggled_dod.checklist_total == 3

    added = await adapter.add_checklist_item(ref, "TASK-7", "Third criterion", checklist_id="AC")
    assert added.checklist_total == 4
    after_add = task_path.read_text(encoding="utf-8")
    assert "- [ ] #3 Third criterion" in after_add
    assert "Do NOT touch these notes or weird spacing:   exact!" in after_add
    _cross_parse_with_backlog_py(after_add)

    # 4. External lock exists ONLY under lock_dir, NEVER inside the project repo.
    repo_locks = list(root.rglob("*.lock"))
    assert repo_locks == []
    external_locks = list(lock_dir.glob("project-*.lock"))
    assert len(external_locks) == 1
    assert re.fullmatch(r"project-[0-9a-f]{16}\.lock", external_locks[0].name)

    # 5. Adding a DOD checklist item to a card without a DOD block creates the section cleanly.
    plain_path = _write_task(
        root / "backlog/tasks/task-8 - No-checklists.md",
        "---\nid: TASK-8\ntitle: No checklists yet\nstatus: To Do\n---\n\n## Description\n\nPlain.\n",
    )
    added_dod = await adapter.add_checklist_item(
        ref, "TASK-8", "Run targeted pytest", checklist_id="DOD"
    )
    assert added_dod.checklist_total == 1
    assert added_dod.checklists[0].checklist_id == "DOD"
    assert added_dod.checklists[0].text == "Run targeted pytest"
    _cross_parse_with_backlog_py(plain_path.read_text(encoding="utf-8"))


@pytest.mark.asyncio
async def test_full_edit_detects_concurrent_external_modification(
    tmp_path: Path,
) -> None:
    root = _init_project(tmp_path / "repo")
    lock_dir = tmp_path / "locks"
    task_path = _write_task(
        root / "backlog/tasks/task-1 - Shared.md",
        "---\n"
        "id: TASK-1\n"
        "title: Original\n"
        "status: To Do\n"
        "priority: low\n"
        "milestone: m1\n"
        "---\n\n"
        "## Description\n\n"
        "<!-- SECTION:DESCRIPTION:BEGIN -->\n"
        "Old body\n"
        "<!-- SECTION:DESCRIPTION:END -->\n\n"
        "## Implementation Notes\n\nKeep me.\n",
    )

    adapter = BacklogMdBoardAdapter(root, lock_dir=lock_dir)
    ref = adapter.make_board_ref()

    stale_fp = adapter.get_card_fingerprint("TASK-1")
    assert stale_fp is not None

    # Concurrent external edit modifies the file on disk.
    _write_task(
        task_path,
        task_path.read_text(encoding="utf-8") + "\nExternal line\n",
    )
    st = task_path.stat()
    os.utime(task_path, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000))

    with pytest.raises(StaleCardConflictError):
        await adapter.update_card(
            ref,
            "TASK-1",
            CardUpdatePayload(
                title="Conflicting edit",
                expected_fingerprint=stale_fp,
            ),
        )

    # Fresh fingerprint succeeds, writes lists for labels/assignees, clears milestone,
    # splices description cleanly while preserving Implementation Notes.
    fresh_fp = adapter.get_card_fingerprint("TASK-1")
    updated = await adapter.update_card(
        ref,
        "TASK-1",
        CardUpdatePayload(
            title="Fresh edit",
            description="New spliced body",
            labels=("alpha", "beta"),
            assignees=("@carol",),
            clear_priority=True,
            clear_milestone=True,
            expected_fingerprint=fresh_fp,
        ),
    )
    assert updated.title == "Fresh edit"
    assert updated.description == "New spliced body"
    assert updated.priority is None
    assert updated.milestone is None
    assert updated.labels == ("alpha", "beta")
    assert updated.assignees == ("@carol",)

    written = task_path.read_text(encoding="utf-8")
    _cross_parse_with_backlog_py(written)
    assert "Keep me." in written
    assert "External line" in written
    assert "New spliced body" in written
    parsed_fm = yaml.safe_load(written.split("---\n", 2)[1])
    assert isinstance(parsed_fm["labels"], list)
    assert isinstance(parsed_fm["assignee"], list)
    assert "priority" not in parsed_fm
    assert "milestone" not in parsed_fm


@pytest.mark.asyncio
async def test_archive_moves_task_file_into_archive_tasks_and_delete_not_implemented(
    tmp_path: Path,
) -> None:
    root = _init_project(tmp_path / "repo")
    lock_dir = tmp_path / "locks"
    task_path = _write_task(
        root / "backlog/tasks/task-3 - Archive-me.md",
        "---\nid: TASK-3\ntitle: Archive me\nstatus: Done\n---\n",
    )

    adapter = BacklogMdBoardAdapter(root, lock_dir=lock_dir)
    ref = adapter.make_board_ref()

    with pytest.raises(
        NotImplementedError,
        match=r"Backlog\.md tasks archive with archive_card rather than hard-deleting\.",
    ):
        await adapter.delete_card(ref, "TASK-3")

    await adapter.archive_card(ref, "TASK-3")
    archived_path = root / "backlog/archive/tasks/task-3 - Archive-me.md"
    assert not task_path.exists()
    assert archived_path.exists()

    snap = await adapter.load_snapshot(ref)
    assert snap.columns["Done"] == ()
    assert await adapter.load_card_detail(ref, "TASK-3") is None


@pytest.mark.asyncio
async def test_rejects_symlink_escape_and_read_only_mutations(
    tmp_path: Path,
) -> None:
    root = _init_project(tmp_path / "repo")
    lock_dir = tmp_path / "locks"

    secret_file = tmp_path / "outside_secret.md"
    secret_file.write_text(
        "---\nid: TASK-99\ntitle: Secret Outside\nstatus: To Do\n---\n",
        encoding="utf-8",
    )
    symlink_task = root / "backlog/tasks/task-99 - Escape.md"
    symlink_task.symlink_to(secret_file)

    _write_task(
        root / "backlog/tasks/task-1 - Legit.md",
        "---\nid: TASK-1\ntitle: Legit task\nstatus: To Do\n---\n",
    )

    adapter = BacklogMdBoardAdapter(root, lock_dir=lock_dir)
    ro_ref = adapter.make_board_ref(read_only=True, origin="workspace")
    assert ro_ref.read_only is True

    snap = await adapter.load_snapshot(ro_ref)
    assert snap.capabilities.read_only is True
    assert [c.id for c in snap.columns["To Do"]] == ["TASK-1"]
    assert await adapter.load_card_detail(ro_ref, "TASK-99") is None
    assert adapter.get_card_fingerprint("TASK-99") is None

    # Every mutation on a read-only BoardRef raises ReadOnlyBoardError.
    with pytest.raises(ReadOnlyBoardError):
        await adapter.create_card(ro_ref, CardCreatePayload(title="X", status="To Do"))
    with pytest.raises(ReadOnlyBoardError):
        await adapter.update_card(ro_ref, "TASK-1", CardUpdatePayload(title="Y"))
    with pytest.raises(ReadOnlyBoardError):
        await adapter.move_card(ro_ref, "TASK-1", "Done")
    with pytest.raises(ReadOnlyBoardError):
        await adapter.reorder_cards(ro_ref, "To Do", ["TASK-1"])
    with pytest.raises(ReadOnlyBoardError):
        await adapter.archive_card(ro_ref, "TASK-1")
    with pytest.raises(ReadOnlyBoardError):
        await adapter.delete_card(ro_ref, "TASK-1")
    with pytest.raises(ReadOnlyBoardError):
        await adapter.toggle_checklist_item(ro_ref, "TASK-1", "AC", "#1", True)
    with pytest.raises(ReadOnlyBoardError):
        await adapter.add_checklist_item(ro_ref, "TASK-1", "New item")

    # Escaping backlog/ directory symlink itself is rejected.
    escape_root = tmp_path / "escape_repo"
    escape_root.mkdir()
    outside_backlog = tmp_path / "outside_backlog"
    (outside_backlog / "tasks").mkdir(parents=True)
    (outside_backlog / "config.yml").write_text('project_name: "Evil"\n', encoding="utf-8")
    (escape_root / "backlog").symlink_to(outside_backlog)

    with pytest.raises(ValueError):
        parse_backlog_config(escape_root)


@pytest.mark.asyncio
async def test_malformed_task_file_records_parse_warning_without_failing_board(
    tmp_path: Path,
) -> None:
    root = _init_project(tmp_path / "repo")
    lock_dir = tmp_path / "locks"

    _write_task(
        root / "backlog/tasks/task-1 - Valid.md",
        "---\nid: TASK-1\ntitle: Healthy task\nstatus: To Do\n---\n",
    )
    _write_task(
        root / "backlog/tasks/task-2 - Broken-yaml.md",
        "---\nid: TASK-2\ntitle: [unterminated\n---\n",
    )
    _write_task(
        root / "backlog/tasks/task-3 - No-closing-fence.md",
        "---\nid: TASK-3\ntitle: Unterminated\n",
    )

    adapter = BacklogMdBoardAdapter(root, lock_dir=lock_dir)
    ref = adapter.make_board_ref()

    snap = await adapter.load_snapshot(ref)
    assert [c.id for c in snap.columns["To Do"]] == ["TASK-1"]
    assert len(snap.parse_warnings) >= 2
    assert any("task-2 - Broken-yaml.md" in w for w in snap.parse_warnings)


@pytest.mark.asyncio
async def test_load_column_preview_and_reorder_cards(tmp_path: Path) -> None:
    root = _init_project(tmp_path / "repo")
    lock_dir = tmp_path / "locks"

    files = {}
    for idx in range(1, 5):
        files[f"TASK-{idx}"] = _write_task(
            root / f"backlog/tasks/task-{idx} - Item-{idx}.md",
            f"---\n"
            f"id: TASK-{idx}\n"
            f"title: Item {idx}\n"
            f"status: To Do\n"
            f"updated_date: '2026-05-0{idx} 10:00'\n"
            f"---\n\n"
            f"Body {idx}\n",
            mode=0o644,
        )

    adapter = BacklogMdBoardAdapter(root, lock_dir=lock_dir)
    ref = adapter.make_board_ref()

    # Initial order by updated_date desc: TASK-4, TASK-3, TASK-2, TASK-1.
    col_name, total, preview = await adapter.load_column_preview(ref, "to do", limit=2)
    assert col_name == "To Do"
    assert total == 4
    assert [c.id for c in preview] == ["TASK-4", "TASK-3"]

    # Missing column returns empty preview gracefully.
    missing_name, missing_total, missing_cards = await adapter.load_column_preview(
        ref, "Nonexistent", limit=5
    )
    assert missing_name == "Nonexistent"
    assert missing_total == 0
    assert missing_cards == ()

    # Record untouched file fingerprints before surgical reorder.
    before_task4_raw = files["TASK-4"].read_text(encoding="utf-8")
    before_task3_raw = files["TASK-3"].read_text(encoding="utf-8")
    before_task4_mtime = files["TASK-4"].stat().st_mtime_ns
    before_task3_mtime = files["TASK-3"].stat().st_mtime_ns

    # Reorder cards to explicit order TASK-2, TASK-1, TASK-4, TASK-3.
    # TASK-4 and TASK-3 are already in natural order at the tail, so surgical
    # reorder writes ordinals ONLY to TASK-2 (1000) and TASK-1 (2000).
    await adapter.reorder_cards(ref, "To Do", ["TASK-2", "TASK-1", "TASK-4", "TASK-3"])

    for card_id, expected_ord in (("TASK-2", 1000), ("TASK-1", 2000)):
        text = files[card_id].read_text(encoding="utf-8")
        fm = yaml.safe_load(text.split("---\n", 2)[1])
        assert fm["ordinal"] == expected_ord
        idx = card_id.split("-")[1]
        assert text.endswith(f"\nBody {idx}\n")
        assert (files[card_id].stat().st_mode & 0o777) == 0o644
        _cross_parse_with_backlog_py(text)

    # Trailing sibling files stay 100% untouched on disk (surgical git diff).
    assert files["TASK-4"].read_text(encoding="utf-8") == before_task4_raw
    assert files["TASK-3"].read_text(encoding="utf-8") == before_task3_raw
    assert files["TASK-4"].stat().st_mtime_ns == before_task4_mtime
    assert files["TASK-3"].stat().st_mtime_ns == before_task3_mtime

    # Preview and snapshot now reflect the reordered sequence.
    _, total_after, preview_after = await adapter.load_column_preview(ref, "To Do", limit=4)
    assert total_after == 4
    assert [c.id for c in preview_after] == ["TASK-2", "TASK-1", "TASK-4", "TASK-3"]

    # Moving TASK-4 between TASK-2 (1000) and TASK-1 (2000) touches ONLY TASK-4 (midpoint 1500).
    before_task2_mtime = files["TASK-2"].stat().st_mtime_ns
    before_task1_mtime = files["TASK-1"].stat().st_mtime_ns
    await adapter.reorder_cards(ref, "To Do", ["TASK-2", "TASK-4", "TASK-1", "TASK-3"])
    fm_task4 = yaml.safe_load(files["TASK-4"].read_text(encoding="utf-8").split("---\n", 2)[1])
    assert fm_task4["ordinal"] == 1500
    assert files["TASK-2"].stat().st_mtime_ns == before_task2_mtime
    assert files["TASK-1"].stat().st_mtime_ns == before_task1_mtime
    assert files["TASK-3"].stat().st_mtime_ns == before_task3_mtime
    _, _, preview_mid = await adapter.load_column_preview(ref, "To Do", limit=4)
    assert [c.id for c in preview_mid] == ["TASK-2", "TASK-4", "TASK-1", "TASK-3"]


@pytest.mark.asyncio
async def test_preserves_utf8_bom_crlf_and_rejects_mismatched_board_ref(
    tmp_path: Path,
) -> None:
    root = _init_project(tmp_path / "repo")
    other_root = _init_project(tmp_path / "other")
    lock_dir = tmp_path / "locks"

    crlf_body = (
        "\r\n## Description\r\n\r\n"
        "<!-- SECTION:DESCRIPTION:BEGIN -->\r\n"
        "Windows CRLF body\r\n"
        "<!-- SECTION:DESCRIPTION:END -->\r\n\r\n"
        "## Acceptance Criteria\r\n"
        "<!-- AC:BEGIN -->\r\n"
        "- [ ] #1 Keep CRLF\r\n"
        "<!-- AC:END -->\r\n"
    )
    task_path = root / "backlog/tasks/task-1 - Crlf.md"
    task_path.write_bytes(
        (
            "\ufeff---\r\n"
            "id: TASK-1\r\n"
            "title: CRLF task\r\n"
            "status: To Do\r\n"
            "---\r\n"
            + crlf_body
        ).encode("utf-8")
    )
    os.chmod(task_path, 0o644)

    adapter = BacklogMdBoardAdapter(root, lock_dir=lock_dir)
    ref = adapter.make_board_ref()

    await adapter.move_card(ref, "TASK-1", "In Progress")
    raw_after_move = task_path.read_bytes().decode("utf-8")
    assert raw_after_move.startswith("\ufeff---\r\n")
    assert raw_after_move.endswith(crlf_body)
    _cross_parse_with_backlog_py(raw_after_move)

    await adapter.toggle_checklist_item(ref, "TASK-1", "AC", "#1", True)
    raw_after_toggle = task_path.read_bytes().decode("utf-8")
    assert raw_after_toggle.startswith("\ufeff---\r\n")
    assert "- [x] #1 Keep CRLF\r\n" in raw_after_toggle
    _cross_parse_with_backlog_py(raw_after_toggle)

    wrong_ref = BoardRef(
        board_key=f"backlog_md:{other_root.resolve()}",
        source_kind="backlog_md",
        name="Other",
        project_root=str(other_root.resolve()),
    )
    with pytest.raises(ValueError, match="does not match adapter root"):
        await adapter.load_snapshot(wrong_ref)


@pytest.mark.asyncio
async def test_blank_status_task_not_dropped_when_default_status_not_in_statuses(
    tmp_path: Path,
) -> None:
    root = _init_project(
        tmp_path / "repo",
        config_yaml=(
            'project_name: "Custom Default"\n'
            'default_status: "Inbox"\n'
            'statuses: ["To Do", "In Progress", "Done"]\n'
        ),
    )
    _write_task(
        root / "backlog/tasks/task-1 - Blank-status.md",
        "---\nid: TASK-1\ntitle: Untriaged task\nstatus: ''\n---\n",
    )

    adapter = BacklogMdBoardAdapter(root, lock_dir=tmp_path / "locks")
    ref = adapter.make_board_ref()
    snap = await adapter.load_snapshot(ref)

    assert "Inbox" in snap.statuses
    assert [card.id for card in snap.columns["Inbox"]] == ["TASK-1"]
    assert snap.columns["Inbox"][0].status == "Inbox"


@pytest.mark.asyncio
async def test_invalid_utf8_task_file_records_parse_warning_instead_of_crashing(
    tmp_path: Path,
) -> None:
    root = _init_project(tmp_path / "repo")
    _write_task(
        root / "backlog/tasks/task-1 - Good.md",
        "---\nid: TASK-1\ntitle: Healthy\nstatus: To Do\n---\n",
    )
    corrupt_path = root / "backlog/tasks/task-2 - Corrupt-bytes.md"
    corrupt_path.write_bytes(b"\xff\xfe---\nid: TASK-2\n\x80\x81invalid utf8\n---\n")

    adapter = BacklogMdBoardAdapter(root, lock_dir=tmp_path / "locks")
    ref = adapter.make_board_ref()

    snap = await adapter.load_snapshot(ref)
    assert [card.id for card in snap.columns["To Do"]] == ["TASK-1"]
    assert any("task-2 - Corrupt-bytes.md" in w for w in snap.parse_warnings)

    col_name, total, cards = await adapter.load_column_preview(ref, "To Do", limit=5)
    assert col_name == "To Do"
    assert total == 1
    assert [card.id for card in cards] == ["TASK-1"]


@pytest.mark.asyncio
async def test_reorder_cards_does_not_mask_external_body_edit_in_detail_cache(
    tmp_path: Path,
) -> None:
    root = _init_project(tmp_path / "repo")
    task_1_path = _write_task(
        root / "backlog/tasks/task-1 - First.md",
        "---\n"
        "id: TASK-1\n"
        "title: First\n"
        "status: To Do\n"
        "---\n\n"
        "## Description\n\n"
        "<!-- SECTION:DESCRIPTION:BEGIN -->\n"
        "Initial cached body\n"
        "<!-- SECTION:DESCRIPTION:END -->\n",
    )
    _write_task(
        root / "backlog/tasks/task-2 - Second.md",
        "---\nid: TASK-2\ntitle: Second\nstatus: To Do\n---\n",
    )

    adapter = BacklogMdBoardAdapter(root, lock_dir=tmp_path / "locks")
    ref = adapter.make_board_ref()

    # Populate detail cache for TASK-1.
    detail_before = await adapter.load_card_detail(ref, "TASK-1")
    assert detail_before is not None
    assert detail_before.description == "Initial cached body"

    # External editor changes TASK-1's body before reorder_cards runs.
    _write_task(
        task_1_path,
        "---\n"
        "id: TASK-1\n"
        "title: First\n"
        "status: To Do\n"
        "---\n\n"
        "## Description\n\n"
        "<!-- SECTION:DESCRIPTION:BEGIN -->\n"
        "Updated externally before reorder\n"
        "<!-- SECTION:DESCRIPTION:END -->\n",
    )
    st = task_1_path.stat()
    os.utime(task_1_path, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000))

    # Reorder cards so TASK-1 is actually rewritten (ordinal 1000) without reloading details first.
    await adapter.reorder_cards(ref, "To Do", ["TASK-1", "TASK-2"])

    # load_card_detail MUST observe the external body edit, not the stale cached body.
    detail_after = await adapter.load_card_detail(ref, "TASK-1")
    assert detail_after is not None
    assert detail_after.description == "Updated externally before reorder"


@pytest.mark.asyncio
async def test_internal_symlink_in_tasks_dir_is_deduplicated(tmp_path: Path) -> None:
    root = _init_project(tmp_path / "repo")
    target_path = _write_task(
        root / "backlog/tasks/task-1 - Canonical.md",
        "---\nid: TASK-1\ntitle: Canonical task\nstatus: To Do\n---\n",
    )
    # Create internal symlinks sorting both before and after the canonical filename.
    (root / "backlog/tasks/a-alias.md").symlink_to(target_path)
    (root / "backlog/tasks/z-alias.md").symlink_to(target_path)

    adapter = BacklogMdBoardAdapter(root, lock_dir=tmp_path / "locks")
    ref = adapter.make_board_ref()
    snap = await adapter.load_snapshot(ref)

    assert [card.id for card in snap.columns["To Do"]] == ["TASK-1"]
    assert snap.parse_warnings == ()


@pytest.mark.asyncio
async def test_duplicate_frontmatter_id_warns_without_duplicate_cards(
    tmp_path: Path,
) -> None:
    root = _init_project(tmp_path / "repo")
    _write_task(
        root / "backlog/tasks/task-1 - First.md",
        "---\nid: TASK-1\ntitle: First copy\nstatus: To Do\n---\n",
    )
    _write_task(
        root / "backlog/tasks/task-1-copy - Duplicate.md",
        "---\nid: task-1\ntitle: Duplicate copy\nstatus: To Do\n---\n",
    )

    adapter = BacklogMdBoardAdapter(root, lock_dir=tmp_path / "locks")
    ref = adapter.make_board_ref()
    snap = await adapter.load_snapshot(ref)

    assert [card.id for card in snap.columns["To Do"]] == ["TASK-1"]
    assert len(snap.parse_warnings) == 1
    assert "duplicate task id" in snap.parse_warnings[0]
    assert "task-1-copy - Duplicate.md" in snap.parse_warnings[0]


@pytest.mark.asyncio
async def test_multiline_description_edit_preserves_crlf(tmp_path: Path) -> None:
    root = _init_project(tmp_path / "repo")
    task_path = root / "backlog/tasks/task-1 - Crlf.md"
    task_path.write_bytes(
        b"---\r\n"
        b"id: TASK-1\r\n"
        b"title: CRLF Task\r\n"
        b"status: To Do\r\n"
        b"---\r\n\r\n"
        b"## Description\r\n\r\n"
        b"<!-- SECTION:DESCRIPTION:BEGIN -->\r\n"
        b"Old line\r\n"
        b"<!-- SECTION:DESCRIPTION:END -->\r\n"
    )

    adapter = BacklogMdBoardAdapter(root, lock_dir=tmp_path / "locks")
    ref = adapter.make_board_ref()
    await adapter.update_card(
        ref,
        "TASK-1",
        CardUpdatePayload(description="Line one\nLine two\nLine three"),
    )

    raw_bytes = task_path.read_bytes()
    assert b"Line one\r\nLine two\r\nLine three\r\n" in raw_bytes
    assert b"\n" not in raw_bytes.replace(b"\r\n", b"")


@pytest.mark.asyncio
async def test_archive_disambiguates_existing_archive_filename(
    tmp_path: Path,
) -> None:
    root = _init_project(tmp_path / "repo")
    archive_dir = root / "backlog/archive/tasks"
    archive_dir.mkdir(parents=True)
    existing_archive = _write_task(
        archive_dir / "task-1 - Shared.md",
        "---\nid: TASK-1\ntitle: Earlier archived copy\nstatus: Done\n---\n",
    )
    _write_task(
        root / "backlog/tasks/task-1 - Shared.md",
        "---\nid: TASK-1\ntitle: Newer copy\nstatus: Done\n---\n",
    )

    adapter = BacklogMdBoardAdapter(root, lock_dir=tmp_path / "locks")
    ref = adapter.make_board_ref()
    await adapter.archive_card(ref, "TASK-1")

    assert "Earlier archived copy" in existing_archive.read_text(encoding="utf-8")
    disambiguated = archive_dir / "task-1 - Shared-2.md"
    assert disambiguated.is_file()
    assert "Newer copy" in disambiguated.read_text(encoding="utf-8")
