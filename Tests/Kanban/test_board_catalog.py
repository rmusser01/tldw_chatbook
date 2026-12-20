"""Tests for KanbanBoardCatalog and lazy app wiring (Task 4, ADR-414)."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tldw_chatbook.Kanban_Interop.backlog_md_adapter import BacklogMdBoardAdapter
from tldw_chatbook.Kanban_Interop.board_catalog import KanbanBoardCatalog
from tldw_chatbook.Kanban_Interop.local_kanban_service import LocalKanbanService
from tldw_chatbook.UI.Kanban.board_models import BoardRef
from tldw_chatbook.Workspaces.models import (
    DEFAULT_WORKSPACE_ID,
    BindingExclusion,
    RuntimeBindingKind,
    RuntimeBindingStatus,
    WorkspaceRecord,
    WorkspaceRuntimeBinding,
)


def _make_backlog_project(
    root: Path,
    *,
    project_name: str = "Demo Project",
    statuses: tuple[str, ...] = ("To Do", "In Progress", "Done"),
    tasks: dict[str, str] | None = None,
) -> Path:
    """Create a minimal valid Backlog.md project directory under ``root``."""
    backlog_dir = root / "backlog"
    tasks_dir = backlog_dir / "tasks"
    tasks_dir.mkdir(parents=True, exist_ok=True)
    statuses_yaml = "\n".join(f"  - {s}" for s in statuses)
    (backlog_dir / "config.yml").write_text(
        f"project_name: {project_name}\n"
        f"statuses:\n{statuses_yaml}\n"
        f"default_status: {statuses[0]}\n",
        encoding="utf-8",
    )
    if tasks:
        for filename, content in tasks.items():
            (tasks_dir / filename).write_text(content, encoding="utf-8")
    return root.resolve()


class _FakeWorkspaceRegistry:
    """Duck-typed Workspace registry matching LocalWorkspaceRegistryService."""

    def __init__(
        self,
        workspaces: list[Any],
        bindings_by_workspace: dict[str, list[Any]],
        exclusions_by_binding: dict[str, tuple[BindingExclusion, ...]] | None = None,
    ) -> None:
        self._workspaces = list(workspaces)
        self._bindings = {k: list(v) for k, v in bindings_by_workspace.items()}
        self._exclusions = dict(exclusions_by_binding or {})

    def list_workspaces(self, *, include_archived: bool = False) -> tuple[Any, ...]:
        if include_archived:
            return tuple(self._workspaces)
        return tuple(w for w in self._workspaces if not getattr(w, "archived", False))

    def list_folder_bindings(self, workspace_id: str) -> tuple[Any, ...]:
        return tuple(self._bindings.get(workspace_id, ()))

    def list_binding_exclusions(
        self, binding_id: str
    ) -> tuple[BindingExclusion, ...]:
        return self._exclusions.get(binding_id, ())


@pytest.mark.asyncio
async def test_catalog_lazy_skip_does_not_create_local_db_or_invoke_service_getter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "tldw_chatbook_kanban.db"
    getter_calls: list[int] = []

    def _fail_getter() -> LocalKanbanService:
        getter_calls.append(1)
        raise AssertionError("local_service_getter must not run on lazy skip")

    app_config: dict[str, Any] = {"kanban": {"backlog_projects": []}}
    catalog = KanbanBoardCatalog(
        local_db_path=db_path,
        local_service_getter=_fail_getter,
        app_config_getter=lambda: app_config,
        config_reader=lambda _section: {},
        config_saver=lambda _s, _k, _v: None,
        lock_dir=tmp_path / "locks",
    )

    boards = await catalog.list_boards(allow_lazy_local_skip=True)
    assert boards == []
    assert getter_calls == []
    assert not db_path.exists()
    assert await catalog.resolve_board("local:1", allow_lazy_local_skip=True) is None
    assert getter_calls == []
    assert not db_path.exists()

    # Boot import budget (ADR-097 / TASK-21107): importing board_catalog must NOT
    # pull in tldw_api.kanban_schemas or ServerKanbanService.
    repo_root = Path(__file__).resolve().parents[2]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root)
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "import tldw_chatbook.Kanban_Interop.board_catalog; "
                "assert 'tldw_chatbook.tldw_api.kanban_schemas' not in sys.modules, "
                "'kanban_schemas was imported at module load'; "
                "assert 'tldw_chatbook.Kanban_Interop.server_kanban_service' not in sys.modules, "
                "'server_kanban_service was imported at module load'"
            ),
        ],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout

    # Lazy app wiring on TldwCli: kanban_board_catalog property builds catalog
    # without touching local_kanban_service or creating the DB file.
    import tldw_chatbook.app_service_wiring as wiring_mod
    from tldw_chatbook.app_service_wiring import ServiceWiringMixin

    user_data_dir = tmp_path / "user_data"
    user_data_dir.mkdir()
    monkeypatch.setattr(wiring_mod, "get_user_data_dir", lambda: user_data_dir)

    class _DummyApp(ServiceWiringMixin):
        def __init__(self) -> None:
            self._server_kanban_service: Any = None
            self._local_kanban_service: Any = None
            self._kanban_scope_service: Any = None
            self._kanban_board_catalog: Any = None
            self._kanban_services_lock = threading.Lock()
            self.app_config: dict[str, Any] = {"kanban": {"backlog_projects": []}}
            self.workspace_registry_service = None

    dummy_app = _DummyApp()
    wired_catalog = dummy_app.kanban_board_catalog
    assert isinstance(wired_catalog, KanbanBoardCatalog)
    assert dummy_app.kanban_board_catalog is wired_catalog
    assert await wired_catalog.list_boards(allow_lazy_local_skip=True) == []
    assert dummy_app._local_kanban_service is None
    assert dummy_app._kanban_scope_service is None
    assert not (user_data_dir / "tldw_chatbook_kanban.db").exists()


@pytest.mark.asyncio
async def test_catalog_merges_local_config_and_workspace_bindings_deduplicated_with_ro_and_exclusions(
    tmp_path: Path,
) -> None:
    # 1. Local SQLite board
    local_service = LocalKanbanService(db_path=tmp_path / "local_kanban.db")
    catalog_seed_board = await local_service.create_board(
        {"name": "Personal", "client_id": "seed-personal"}
    )
    personal_id = int(catalog_seed_board["id"])
    todo_list = await local_service.create_list(
        personal_id, {"name": "To Do", "position": 0, "client_id": "list-todo"}
    )
    local_card = await local_service.create_card(
        int(todo_list["id"]),
        {"title": "Local Task", "client_id": "card-local-1"},
    )

    # 2. Backlog.md projects on disk
    task_md = (
        "---\n"
        "id: TASK-1\n"
        "title: Backlog Card\n"
        "status: To Do\n"
        "---\n\n"
        "## Description\n\n"
        "<!-- SECTION:DESCRIPTION:BEGIN -->\n"
        "Body details here.\n"
        "<!-- SECTION:DESCRIPTION:END -->\n"
    )
    proj_config = _make_backlog_project(
        tmp_path / "proj_config",
        project_name="Config Only",
        tasks={"task-1 - Backlog-Card.md": task_md},
    )
    proj_shared = _make_backlog_project(
        tmp_path / "proj_shared", project_name="Shared Config Wins"
    )
    proj_ws_ro = _make_backlog_project(
        tmp_path / "proj_ws_ro", project_name="Workspace RO"
    )
    proj_ws_rw = _make_backlog_project(
        tmp_path / "proj_ws_rw", project_name="Workspace RW"
    )
    proj_ws_attr_ro = _make_backlog_project(
        tmp_path / "proj_ws_attr_ro", project_name="Workspace Attr RO"
    )
    proj_excl_backlog = _make_backlog_project(
        tmp_path / "proj_excl_backlog", project_name="Excluded Backlog"
    )
    proj_excl_tasks = _make_backlog_project(
        tmp_path / "proj_excl_tasks", project_name="Excluded Tasks"
    )
    proj_excl_config = _make_backlog_project(
        tmp_path / "proj_excl_config", project_name="Excluded Config"
    )
    proj_excl_docs = _make_backlog_project(
        tmp_path / "proj_excl_docs", project_name="Excluded Docs Only"
    )
    proj_no_backlog = tmp_path / "proj_no_backlog"
    proj_no_backlog.mkdir()

    ws_default = WorkspaceRecord(
        workspace_id=DEFAULT_WORKSPACE_ID, name="Default"
    )
    ws_active = WorkspaceRecord(workspace_id="ws-1", name="Active Workspace")
    ws_archived = WorkspaceRecord(
        workspace_id="ws-archived", name="Archived Workspace", archived=True
    )

    bindings = [
        # Duplicate of config project (read-only in workspace, but config must win)
        WorkspaceRuntimeBinding(
            workspace_id="ws-1",
            binding_id="b-shared",
            binding_kind=RuntimeBindingKind.LOCAL_FILESYSTEM,
            label="shared",
            locator=str(proj_shared),
            status=RuntimeBindingStatus.READY,
            metadata={"access": "ro"},
        ),
        # Real read-only workspace binding (metadata access="ro")
        WorkspaceRuntimeBinding(
            workspace_id="ws-1",
            binding_id="b-ro",
            binding_kind=RuntimeBindingKind.LOCAL_FILESYSTEM,
            label="ws-ro",
            locator=str(proj_ws_ro),
            status=RuntimeBindingStatus.READY,
            metadata={"access": "ro"},
        ),
        # Real read-write workspace binding (metadata access="rw")
        WorkspaceRuntimeBinding(
            workspace_id="ws-1",
            binding_id="b-rw",
            binding_kind=RuntimeBindingKind.LOCAL_FILESYSTEM,
            label="ws-rw",
            locator=str(proj_ws_rw),
            status=RuntimeBindingStatus.READY,
            metadata={"access": "rw"},
        ),
        # Duck-typed binding with explicit .read_only=True
        SimpleNamespace(
            workspace_id="ws-1",
            binding_id="b-attr-ro",
            binding_kind="local-filesystem",
            locator=str(proj_ws_attr_ro),
            status="ready",
            read_only=True,
            exclusions=(),
        ),
        # Excluded via metadata["exclusions"]: hides "backlog"
        WorkspaceRuntimeBinding(
            workspace_id="ws-1",
            binding_id="b-excl-backlog",
            binding_kind=RuntimeBindingKind.LOCAL_FILESYSTEM,
            label="excl-backlog",
            locator=str(proj_excl_backlog),
            status=RuntimeBindingStatus.READY,
            metadata={
                "access": "rw",
                "exclusions": [
                    {"path": "backlog", "kind": "directory", "added_at": ""}
                ],
            },
        ),
        # Excluded via registry.list_binding_exclusions: hides "backlog/tasks"
        WorkspaceRuntimeBinding(
            workspace_id="ws-1",
            binding_id="b-excl-tasks",
            binding_kind=RuntimeBindingKind.LOCAL_FILESYSTEM,
            label="excl-tasks",
            locator=str(proj_excl_tasks),
            status=RuntimeBindingStatus.READY,
            metadata={"access": "rw"},
        ),
        # Excluded via duck-typed .exclusions: hides "backlog/config.yml"
        SimpleNamespace(
            workspace_id="ws-1",
            binding_id="b-excl-config",
            binding_kind="local-filesystem",
            locator=str(proj_excl_config),
            status="ready",
            read_only=False,
            exclusions=("backlog/config.yml",),
        ),
        # Exclusion on unrelated subtree "backlog/docs" -> MUST still be discovered
        WorkspaceRuntimeBinding(
            workspace_id="ws-1",
            binding_id="b-excl-docs",
            binding_kind=RuntimeBindingKind.LOCAL_FILESYSTEM,
            label="excl-docs",
            locator=str(proj_excl_docs),
            status=RuntimeBindingStatus.READY,
            metadata={
                "access": "rw",
                "exclusions": [
                    {"path": "backlog/docs", "kind": "directory", "added_at": ""}
                ],
            },
        ),
        # Folder without backlog/config.yml -> skipped
        WorkspaceRuntimeBinding(
            workspace_id="ws-1",
            binding_id="b-no-backlog",
            binding_kind=RuntimeBindingKind.LOCAL_FILESYSTEM,
            label="no-backlog",
            locator=str(proj_no_backlog),
            status=RuntimeBindingStatus.READY,
            metadata={"access": "rw"},
        ),
        # Non-local SSH binding -> skipped
        WorkspaceRuntimeBinding(
            workspace_id="ws-1",
            binding_id="b-ssh",
            binding_kind=RuntimeBindingKind.SSH_FILESYSTEM,
            label="ssh-remote",
            locator="ssh://user@host/srv/proj",
            status=RuntimeBindingStatus.READY,
            metadata={"access": "rw"},
        ),
        # Missing status binding -> skipped
        WorkspaceRuntimeBinding(
            workspace_id="ws-1",
            binding_id="b-missing",
            binding_kind=RuntimeBindingKind.LOCAL_FILESYSTEM,
            label="missing-folder",
            locator=str(tmp_path / "does_not_exist"),
            status=RuntimeBindingStatus.MISSING,
            metadata={"access": "rw"},
        ),
    ]

    registry = _FakeWorkspaceRegistry(
        workspaces=[ws_default, ws_active, ws_archived],
        bindings_by_workspace={"ws-1": bindings},
        exclusions_by_binding={
            "b-excl-tasks": (
                BindingExclusion(path="backlog/tasks", kind="directory", added_at=""),
            )
        },
    )

    app_config = {
        "kanban": {
            "backlog_projects": [str(proj_config), str(proj_shared)],
        }
    }

    catalog = KanbanBoardCatalog(
        local_service=local_service,
        app_config_getter=lambda: app_config,
        workspace_registry_getter=lambda: registry,
        config_reader=lambda _s: {},
        config_saver=lambda _s, _k, _v: None,
        lock_dir=tmp_path / "locks",
    )

    boards = await catalog.list_boards()
    assert [(b.name, b.source_kind, b.origin, b.read_only) for b in boards] == [
        ("Personal", "local", "local_db", False),
        ("Config Only", "backlog_md", "config", False),
        ("Shared Config Wins", "backlog_md", "config", False),
        ("Workspace RO", "backlog_md", "workspace", True),
        ("Workspace RW", "backlog_md", "workspace", False),
        ("Workspace Attr RO", "backlog_md", "workspace", True),
        ("Excluded Docs Only", "backlog_md", "workspace", False),
    ]

    # Resolve, snapshot, and card detail delegation for both local and backlog sources
    local_ref = await catalog.resolve_board(f"local:{personal_id}")
    assert local_ref is not None
    local_snap = await catalog.load_snapshot(local_ref)
    assert local_snap.board_name == "Personal"
    local_detail = await catalog.load_card_detail(local_ref, str(local_card["id"]))
    assert local_detail is not None
    assert local_detail.title == "Local Task"

    backlog_ref = await catalog.resolve_board(f"backlog_md:{proj_config}")
    assert backlog_ref is not None
    backlog_snap = await catalog.load_snapshot(backlog_ref)
    assert backlog_snap.board_name == "Config Only"
    backlog_detail = await catalog.load_card_detail(backlog_ref, "TASK-1")
    assert backlog_detail is not None
    assert backlog_detail.description == "Body details here."


def test_add_and_remove_backlog_project_validates_config_yml_and_sensitive_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    saved_calls: list[tuple[str, str, Any]] = []
    app_config: dict[str, Any] = {}

    def _saver(section: str, key: str, value: Any) -> None:
        saved_calls.append((section, key, list(value) if isinstance(value, list) else value))

    # A project that is ALSO referenced by a workspace binding
    ws_shared_proj = _make_backlog_project(
        tmp_path / "ws_shared_proj", project_name="WS Shared"
    )
    ws_registry = _FakeWorkspaceRegistry(
        workspaces=[WorkspaceRecord(workspace_id="ws-1", name="WS")],
        bindings_by_workspace={
            "ws-1": [
                WorkspaceRuntimeBinding(
                    workspace_id="ws-1",
                    binding_id="b-ws-shared",
                    binding_kind=RuntimeBindingKind.LOCAL_FILESYSTEM,
                    label="ws-shared",
                    locator=str(ws_shared_proj),
                    status=RuntimeBindingStatus.READY,
                    metadata={"access": "rw"},
                )
            ]
        },
    )

    catalog = KanbanBoardCatalog(
        app_config_getter=lambda: app_config,
        workspace_registry_getter=lambda: ws_registry,
        config_reader=lambda _s: {},
        config_saver=_saver,
        lock_dir=tmp_path / "locks",
    )

    # Rejects empty / missing / plain file / missing backlog/config.yml
    with pytest.raises(ValueError, match="empty"):
        catalog.validate_backlog_project_path("   ")

    with pytest.raises(ValueError, match="exist|directory"):
        catalog.validate_backlog_project_path(tmp_path / "nonexistent")

    plain_file = tmp_path / "file.txt"
    plain_file.write_text("hi", encoding="utf-8")
    with pytest.raises(ValueError, match="directory"):
        catalog.validate_backlog_project_path(plain_file)

    no_config = tmp_path / "no_config"
    (no_config / "backlog").mkdir(parents=True)
    with pytest.raises(ValueError, match="config.yml"):
        catalog.validate_backlog_project_path(no_config)

    # Rejects symlink escape for backlog/ and for backlog/config.yml
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "config.yml").write_text("project_name: Escape\n", encoding="utf-8")

    symlink_backlog_proj = tmp_path / "symlink_backlog_proj"
    symlink_backlog_proj.mkdir()
    (symlink_backlog_proj / "backlog").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="escape|symlink|outside"):
        catalog.validate_backlog_project_path(symlink_backlog_proj)

    symlink_cfg_proj = tmp_path / "symlink_cfg_proj"
    (symlink_cfg_proj / "backlog").mkdir(parents=True)
    (symlink_cfg_proj / "backlog" / "config.yml").symlink_to(outside / "config.yml")
    with pytest.raises(ValueError, match="escape|symlink|outside"):
        catalog.validate_backlog_project_path(symlink_cfg_proj)

    # Rejects sensitive paths (find_root_binding_conflict and is_sensitive_path)
    sensitive_dir = _make_backlog_project(
        tmp_path / "fake_ssh", project_name="Sensitive SSH"
    )
    import tldw_chatbook.Kanban_Interop.board_catalog as catalog_mod

    monkeypatch.setattr(
        catalog_mod,
        "find_root_binding_conflict",
        lambda p: sensitive_dir if p == sensitive_dir else None,
    )
    with pytest.raises(ValueError, match="sensitive|protected"):
        catalog.add_backlog_project(sensitive_dir)
    assert saved_calls == []

    monkeypatch.setattr(catalog_mod, "find_root_binding_conflict", lambda _p: None)
    monkeypatch.setattr(
        catalog_mod,
        "is_sensitive_path",
        lambda p: p == sensitive_dir,
    )
    with pytest.raises(ValueError, match="sensitive"):
        catalog.add_backlog_project(sensitive_dir)
    assert saved_calls == []

    # Restore clean sensitive checks for valid additions
    monkeypatch.setattr(catalog_mod, "is_sensitive_path", lambda _p: False)

    # Add valid standalone project (with non-normalized path)
    valid_proj = _make_backlog_project(
        tmp_path / "my_project", project_name="My Project"
    )
    unnormalized = tmp_path / "sub_unused" / ".." / "my_project"
    ref = catalog.add_backlog_project(unnormalized)
    assert ref == BoardRef(
        board_key=f"backlog_md:{valid_proj}",
        source_kind="backlog_md",
        name="My Project",
        read_only=False,
        origin="config",
        project_root=str(valid_proj),
    )
    assert app_config["kanban"]["backlog_projects"] == [str(valid_proj)]
    assert saved_calls[-1] == ("kanban", "backlog_projects", [str(valid_proj)])

    # Adding duplicate does not duplicate config entry
    prior_saves = len(saved_calls)
    ref_dup = catalog.add_backlog_project(valid_proj)
    assert ref_dup == ref
    assert app_config["kanban"]["backlog_projects"] == [str(valid_proj)]
    assert len(saved_calls) == prior_saves

    # Warm adapter cache for standalone project, then remove it -> cache entry dropped
    adapter_before = catalog.adapter_for(ref)
    assert catalog.remove_backlog_project(valid_proj) is True
    assert app_config["kanban"]["backlog_projects"] == []
    assert saved_calls[-1] == ("kanban", "backlog_projects", [])
    assert catalog.remove_backlog_project(valid_proj) is False
    # Re-requesting adapter builds a fresh instance because old one was dropped
    adapter_after = catalog.adapter_for(ref)
    assert adapter_after is not adapter_before

    # Add and remove a project ALSO referenced by Workspace -> cached adapter retained
    ws_ref = catalog.add_backlog_project(ws_shared_proj)
    ws_adapter_before = catalog.adapter_for(ws_ref)
    assert catalog.remove_backlog_project(ws_shared_proj) is True
    assert catalog.adapter_for(ws_ref) is ws_adapter_before


@pytest.mark.asyncio
async def test_catalog_reuses_same_backlog_adapter_cache_across_calls(
    tmp_path: Path,
) -> None:
    proj = _make_backlog_project(
        tmp_path / "cached_proj",
        project_name="Cached Project",
        tasks={
            "task-1 - First.md": (
                "---\nid: TASK-1\ntitle: First\nstatus: To Do\n---\n"
            ),
        },
    )
    app_config = {"kanban": {"backlog_projects": [str(proj)]}}
    catalog = KanbanBoardCatalog(
        app_config_getter=lambda: app_config,
        config_reader=lambda _s: {},
        config_saver=lambda _s, _k, _v: None,
        lock_dir=tmp_path / "locks",
    )

    boards = await catalog.list_boards(allow_lazy_local_skip=True)
    assert len(boards) == 1
    ref = boards[0]

    adapter_a = catalog.adapter_for(ref)
    adapter_b = catalog.adapter_for(
        BoardRef(
            board_key=ref.board_key,
            source_kind="backlog_md",
            name=ref.name,
            read_only=True,
            origin="workspace",
            project_root=str(proj / "."),
        )
    )
    assert isinstance(adapter_a, BacklogMdBoardAdapter)
    assert adapter_a is adapter_b

    # First load populates scan cache; second load hits cache without re-reading file
    snap1 = await catalog.load_snapshot(ref)
    assert len(snap1.columns["To Do"]) == 1
    assert len(adapter_a._scan_cache) == 1

    read_calls: list[Path] = []
    orig_read = adapter_a._read_frontmatter_file

    def _spy_read(path: Path) -> dict[str, Any]:
        read_calls.append(path)
        return orig_read(path)

    adapter_a._read_frontmatter_file = _spy_read  # type: ignore[method-assign]
    snap2 = await catalog.load_snapshot(ref)
    assert len(snap2.columns["To Do"]) == 1
    assert read_calls == []


def test_last_board_key_roundtrip_and_app_config_fallback(
    tmp_path: Path,
) -> None:
    persisted: dict[str, dict[str, Any]] = {
        "kanban": {
            "last_board_key": "local:42",
        }
    }

    def _reader(section: str) -> Any:
        if section in persisted:
            return dict(persisted[section])
        if "." in section:
            sec, key = section.split(".", 1)
            return persisted.get(sec, {}).get(key)
        return None

    def _saver(section: str, key: str, value: Any) -> None:
        persisted.setdefault(section, {})[key] = value

    # 1. app_config lacks "kanban" -> falls back to config_reader
    app_config_empty: dict[str, Any] = {}
    catalog_fallback = KanbanBoardCatalog(
        app_config_getter=lambda: app_config_empty,
        config_reader=_reader,
        config_saver=_saver,
        lock_dir=tmp_path / "locks",
    )
    assert catalog_fallback.get_last_board_key() == "local:42"

    # 2. app_config HAS "kanban" -> app_config wins over config_reader
    app_config_override: dict[str, Any] = {
        "kanban": {"last_board_key": "backlog_md:/override"}
    }
    catalog_override = KanbanBoardCatalog(
        app_config_getter=lambda: app_config_override,
        config_reader=_reader,
        config_saver=_saver,
        lock_dir=tmp_path / "locks",
    )
    assert catalog_override.get_last_board_key() == "backlog_md:/override"

    # 3. set_last_board_key persists via config_saver AND mirrors into app_config
    new_key = f"backlog_md:{tmp_path / 'demo'}"
    catalog_fallback.set_last_board_key(new_key)
    assert app_config_empty["kanban"]["last_board_key"] == new_key
    assert persisted["kanban"]["last_board_key"] == new_key

    # 4. Restart simulation: fresh catalog with empty app_config reads persisted value
    fresh_app_config: dict[str, Any] = {}
    catalog_restarted = KanbanBoardCatalog(
        app_config_getter=lambda: fresh_app_config,
        config_reader=_reader,
        config_saver=_saver,
        lock_dir=tmp_path / "locks",
    )
    assert catalog_restarted.get_last_board_key() == new_key


def test_persist_failure_does_not_mutate_app_config(tmp_path: Path) -> None:
    proj_existing = _make_backlog_project(
        tmp_path / "existing_proj", project_name="Existing"
    )
    proj_new = _make_backlog_project(tmp_path / "new_proj", project_name="New")

    # Case 1: saver raises an exception -> app_config["kanban"] stays untouched
    def _raising_saver(_section: str, _key: str, _value: Any) -> None:
        raise OSError("disk full")

    app_config_raise: dict[str, Any] = {
        "kanban": {
            "backlog_projects": [str(proj_existing)],
            "last_board_key": "local:1",
        }
    }
    catalog_raise = KanbanBoardCatalog(
        app_config_getter=lambda: app_config_raise,
        config_reader=lambda _s: {},
        config_saver=_raising_saver,
        lock_dir=tmp_path / "locks",
    )

    with pytest.raises(OSError, match="disk full"):
        catalog_raise.add_backlog_project(proj_new)
    assert app_config_raise["kanban"]["backlog_projects"] == [str(proj_existing)]

    with pytest.raises(OSError, match="disk full"):
        catalog_raise.remove_backlog_project(proj_existing)
    assert app_config_raise["kanban"]["backlog_projects"] == [str(proj_existing)]

    with pytest.raises(OSError, match="disk full"):
        catalog_raise.set_last_board_key("local:99")
    assert app_config_raise["kanban"]["last_board_key"] == "local:1"

    # Case 2: saver returns False (save_setting_to_cli_config failure contract) ->
    # add/remove raise RuntimeError, set_last_board_key logs & skips mutation,
    # and app_config is never mutated (nor created if absent).
    app_config_false: dict[str, Any] = {
        "kanban": {
            "backlog_projects": [str(proj_existing)],
            "last_board_key": "local:1",
        }
    }
    catalog_false = KanbanBoardCatalog(
        app_config_getter=lambda: app_config_false,
        config_reader=lambda _s: {},
        config_saver=lambda _s, _k, _v: False,
        lock_dir=tmp_path / "locks",
    )

    with pytest.raises(RuntimeError, match="Failed to persist"):
        catalog_false.add_backlog_project(proj_new)
    assert app_config_false["kanban"]["backlog_projects"] == [str(proj_existing)]

    with pytest.raises(RuntimeError, match="Failed to persist"):
        catalog_false.remove_backlog_project(proj_existing)
    assert app_config_false["kanban"]["backlog_projects"] == [str(proj_existing)]

    catalog_false.set_last_board_key("local:99")
    assert app_config_false["kanban"]["last_board_key"] == "local:1"

    # Empty app_config must not gain a phantom "kanban" section on False return
    app_config_empty: dict[str, Any] = {}
    catalog_empty_false = KanbanBoardCatalog(
        app_config_getter=lambda: app_config_empty,
        config_reader=lambda _s: {},
        config_saver=lambda _s, _k, _v: False,
        lock_dir=tmp_path / "locks",
    )
    catalog_empty_false.set_last_board_key("local:77")
    assert "kanban" not in app_config_empty


@pytest.mark.asyncio
async def test_workspace_sub_exclusion_hides_specific_task_file(
    tmp_path: Path,
) -> None:
    """ADR-174: a per-binding exclusion targeting a file inside backlog/tasks/ hides that task."""
    proj = _make_backlog_project(tmp_path / "ws_sub_excl", project_name="Sub Excl")
    (proj / "backlog" / "tasks" / "task-1 - visible.md").write_text(
        "---\nid: TASK-1\ntitle: Visible\nstatus: To Do\n---\n",
        encoding="utf-8",
    )
    (proj / "backlog" / "tasks" / "task-2 - secret.md").write_text(
        "---\nid: TASK-2\ntitle: Secret\nstatus: To Do\n---\n",
        encoding="utf-8",
    )

    registry = _FakeWorkspaceRegistry(
        workspaces=[WorkspaceRecord(workspace_id="ws-sub", name="Sub Excl")],
        bindings_by_workspace={
            "ws-sub": [
                WorkspaceRuntimeBinding(
                    binding_id="b-sub",
                    workspace_id="ws-sub",
                    binding_kind=RuntimeBindingKind.LOCAL_FILESYSTEM,
                    label="Sub Excl",
                    locator=str(proj),
                    status=RuntimeBindingStatus.READY,
                    metadata={"access": "rw"},
                )
            ]
        },
        exclusions_by_binding={
            "b-sub": (
                BindingExclusion(
                    path="backlog/tasks/task-2 - secret.md",
                    kind="file",
                    added_at="",
                ),
            )
        },
    )
    catalog = KanbanBoardCatalog(
        app_config_getter=lambda: {"kanban": {"backlog_projects": []}},
        workspace_registry_getter=lambda: registry,
        lock_dir=tmp_path / "locks",
    )

    boards = await catalog.list_boards(allow_lazy_local_skip=True)
    assert len(boards) == 1
    assert boards[0].origin == "workspace"

    snap = await catalog.load_snapshot(boards[0])
    assert [c.id for c in snap.columns["To Do"]] == ["TASK-1"]
    assert await catalog.load_card_detail(boards[0], "TASK-2") is None
