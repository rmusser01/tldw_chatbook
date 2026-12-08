"""Local workspace registry persistence tests."""

from __future__ import annotations

import inspect
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from tldw_chatbook.Chat.rag_scope import RagScope, ScopeItem
from tldw_chatbook.DB.Client_Media_DB_v2 import MediaDatabase
from tldw_chatbook.DB.Workspace_DB import WorkspaceDB
from tldw_chatbook.Workspaces import (
    DEFAULT_WORKSPACE_ID,
    DEFAULT_WORKSPACE_NAME,
    LocalWorkspaceRegistryService,
    RuntimeBindingKind,
    RuntimeBindingStatus,
    WorkspaceAuthority,
    WorkspaceRuntimeBinding,
    WorkspaceSyncStatus,
)
from tldw_chatbook.Workspaces.registry_service import (
    WorkspaceNotFound,
    WorkspaceRegistryServiceError,
    next_local_workspace_identity,
)


@pytest.fixture
def workspace_database():
    """Own only the exact databases constructed by this test's explicit factory."""
    databases = []

    def create(*args, **kwargs):
        database = WorkspaceDB(*args, **kwargs)
        databases.append(database)
        return database

    yield create
    for database in reversed(databases):
        connection = getattr(database._thread_local, "conn", None)
        database.close()
        if connection is not None:
            with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
                connection.execute("SELECT 1")
        assert not database._maintenance_participant.connections


@pytest.fixture
def build_test_registry(workspace_database):
    def create(tmp_path: Path) -> LocalWorkspaceRegistryService:
        return LocalWorkspaceRegistryService(
            workspace_database(tmp_path / "workspaces.sqlite", client_id="client-1")
        )

    return create


def test_folder_binding_without_app_owner_starts_no_change_review_thread(
    build_test_registry, tmp_path: Path, monkeypatch
) -> None:
    """Registry persistence alone must not own background snapshot work."""
    import tldw_chatbook.Workspaces.change_turn_tracker as tracker

    service = build_test_registry(tmp_path)
    service.create_workspace(workspace_id="ws-review", name="Review")
    service.set_change_review_enabled("ws-review", True)
    root = tmp_path / "root"
    root.mkdir()
    calls: list[Path] = []
    monkeypatch.setattr(tracker, "initialize_shadow_root", calls.append)

    service.add_folder_binding("ws-review", root)

    assert calls == []


def test_folder_binding_notifies_attached_change_review_owner(
    build_test_registry, tmp_path: Path
) -> None:
    """A durable binding add is handed to the app-owned lifecycle service."""
    service = build_test_registry(tmp_path)
    service.create_workspace(workspace_id="ws-review", name="Review")
    root = tmp_path / "root"
    root.mkdir()
    calls = []

    class Owner:
        def binding_added(self, workspace_id, binding) -> None:
            calls.append((workspace_id, binding))

    service.attach_change_review_consent_service(Owner())
    binding = service.add_folder_binding("ws-review", root)

    assert calls == [("ws-review", binding)]


def test_change_review_missing_row_is_disabled(
    build_test_registry, tmp_path: Path
) -> None:
    """Workspace consent is opt-in even when the global capability exists."""
    from tldw_chatbook.Workspaces import change_review_consent

    service = build_test_registry(tmp_path)
    service.create_workspace(workspace_id="ws-review", name="Review")

    result = service.read_change_review_consent("ws-review")

    assert result.state is change_review_consent.ChangeReviewState.DISABLED
    assert result.revision == change_review_consent.MISSING_CHANGE_REVIEW_REVISION
    assert service.change_review_enabled("ws-review") is False


def test_change_review_compare_and_set_checks_state_and_revision(
    build_test_registry,
    tmp_path: Path,
) -> None:
    """A stale missing-row observation cannot invert a newer choice."""
    from tldw_chatbook.Workspaces import change_review_consent

    service = build_test_registry(tmp_path)
    service.create_workspace(workspace_id="ws-review", name="Review")
    missing = service.read_change_review_consent("ws-review")

    enabled = service.compare_and_set_change_review_consent(
        "ws-review",
        expected=missing,
        enabled=True,
    )

    assert enabled.state is change_review_consent.ChangeReviewState.ENABLED
    assert enabled.revision != missing.revision
    with pytest.raises(change_review_consent.ChangeReviewStateConflict):
        service.compare_and_set_change_review_consent(
            "ws-review",
            expected=missing,
            enabled=False,
        )
    assert service.read_change_review_consent("ws-review") == enabled


def test_change_review_successful_writes_get_distinct_frozen_clock_revisions(
    build_test_registry,
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Revisions close disable/re-enable ABA even under a frozen clock."""
    service = build_test_registry(tmp_path)
    service.create_workspace(workspace_id="ws-review", name="Review")
    monkeypatch.setattr(service, "_now_factory", lambda: "frozen")

    revisions = []
    for enabled in (False, True, False):
        service.set_change_review_enabled("ws-review", enabled)
        revisions.append(service.read_change_review_consent("ws-review").revision)

    assert len(set(revisions)) == len(revisions)


def test_change_review_storage_failure_is_unavailable(
    build_test_registry,
    tmp_path: Path,
    monkeypatch,
) -> None:
    """A failed registry read cannot silently become consent."""
    from tldw_chatbook.Workspaces import change_review_consent

    service = build_test_registry(tmp_path)
    service.create_workspace(workspace_id="ws-review", name="Review")

    @contextmanager
    def broken_connection():
        raise sqlite3.OperationalError("simulated")
        yield  # pragma: no cover

    monkeypatch.setattr(service.db, "connection", broken_connection)

    result = service.read_change_review_consent("ws-review")

    assert result.state is change_review_consent.ChangeReviewState.UNAVAILABLE
    assert result.revision == ""
    assert service.change_review_enabled("ws-review") is False


def test_registry_persists_active_workspace(
    build_test_registry, tmp_path: Path
) -> None:
    service = build_test_registry(tmp_path)

    service.create_workspace(workspace_id="ws-a", name="Local Research")
    service.set_active_workspace("ws-a")

    reloaded = build_test_registry(tmp_path)
    active = reloaded.get_active_workspace()

    assert active is not None
    assert active.workspace_id == "ws-a"
    assert active.active is True


def test_registry_ensures_default_workspace_when_none_is_configured(
    build_test_registry,
    tmp_path: Path,
) -> None:
    service = build_test_registry(tmp_path)

    active = service.ensure_default_workspace()

    assert active.workspace_id == DEFAULT_WORKSPACE_ID
    assert active.name == DEFAULT_WORKSPACE_NAME
    assert active.active is True
    assert active.authority is WorkspaceAuthority.LOCAL_ONLY
    assert active.sync_status is WorkspaceSyncStatus.NOT_CONFIGURED
    assert service.list_runtime_bindings(DEFAULT_WORKSPACE_ID) == ()


def test_registry_does_not_replace_user_active_workspace_with_default(
    build_test_registry,
    tmp_path: Path,
) -> None:
    service = build_test_registry(tmp_path)
    service.create_workspace(workspace_id="ws-a", name="Workspace A")
    service.set_active_workspace("ws-a")

    active = service.ensure_default_workspace()

    assert active.workspace_id == "ws-a"
    assert service.get_workspace(DEFAULT_WORKSPACE_ID) is None


def test_registry_rejects_runtime_binding_for_default_workspace(
    build_test_registry,
    tmp_path: Path,
) -> None:
    service = build_test_registry(tmp_path)
    service.ensure_default_workspace()

    with pytest.raises(WorkspaceRegistryServiceError, match="Default workspace"):
        service.save_runtime_binding(
            WorkspaceRuntimeBinding(
                workspace_id=DEFAULT_WORKSPACE_ID,
                binding_id="binding-1",
                binding_kind=RuntimeBindingKind.LOCAL_FILESYSTEM,
                label="Local files",
                locator="/tmp",
                status=RuntimeBindingStatus.READY,
            )
        )


def test_registry_never_exposes_runtime_bindings_for_default_workspace(
    workspace_database,
    tmp_path: Path,
) -> None:
    db = workspace_database(tmp_path / "workspaces.sqlite", client_id="client-1")
    service = LocalWorkspaceRegistryService(db)
    service.ensure_default_workspace()

    with db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO workspace_runtime_bindings (
                binding_id,
                workspace_id,
                binding_kind,
                label,
                locator,
                status,
                metadata_json,
                created_at,
                updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "stale-default-binding",
                DEFAULT_WORKSPACE_ID,
                RuntimeBindingKind.LOCAL_FILESYSTEM.value,
                "Unsafe local files",
                "/tmp",
                RuntimeBindingStatus.READY.value,
                "{}",
                "2026-06-08T00:00:00Z",
                "2026-06-08T00:00:00Z",
            ),
        )

    service.ensure_default_workspace()

    assert service.list_runtime_bindings(DEFAULT_WORKSPACE_ID) == ()
    assert service.get_runtime_binding("stale-default-binding") is None


def test_registry_sanitizes_malformed_default_runtime_binding_before_parsing(
    workspace_database,
    tmp_path: Path,
) -> None:
    db = workspace_database(tmp_path / "workspaces.sqlite", client_id="client-1")
    service = LocalWorkspaceRegistryService(db)
    service.ensure_default_workspace()

    with db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO workspace_runtime_bindings (
                binding_id,
                workspace_id,
                binding_kind,
                label,
                locator,
                status,
                metadata_json,
                created_at,
                updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "malformed-default-binding",
                DEFAULT_WORKSPACE_ID,
                "invalid-binding-kind",
                "Unsafe local files",
                "/tmp",
                "invalid-status",
                "{}",
                "2026-06-08T00:00:00Z",
                "2026-06-08T00:00:00Z",
            ),
        )

    assert service.get_runtime_binding("malformed-default-binding") is None
    with db.connection() as conn:
        stale_count = conn.execute(
            """
            SELECT COUNT(*)
            FROM workspace_runtime_bindings
            WHERE workspace_id = ?
            """,
            (DEFAULT_WORKSPACE_ID,),
        ).fetchone()[0]

    assert stale_count == 0


def test_registry_skips_default_runtime_binding_write_when_none_exist(
    build_test_registry,
    tmp_path: Path,
) -> None:
    service = build_test_registry(tmp_path)
    service.ensure_default_workspace()

    @contextmanager
    def fail_on_write_transaction() -> Iterator[None]:
        raise AssertionError("Default runtime binding reads should not write.")
        yield

    service.db.transaction = fail_on_write_transaction  # type: ignore[method-assign]

    assert service.list_runtime_bindings(DEFAULT_WORKSPACE_ID) == ()


def test_registry_links_note_without_hiding_other_workspaces(
    build_test_registry, tmp_path: Path
) -> None:
    service = build_test_registry(tmp_path)
    service.create_workspace(workspace_id="ws-a", name="Workspace A")
    service.create_workspace(workspace_id="ws-b", name="Workspace B")

    service.link_membership("ws-a", item_type="note", item_id="note-1", role="source")
    service.link_membership(
        "ws-b", item_type="note", item_id="note-1", role="reference"
    )

    memberships = service.get_item_memberships("note", "note-1")

    assert {membership.workspace_id for membership in memberships} == {"ws-a", "ws-b"}


def test_unlink_membership_removes_only_matching_membership_and_scope_item(
    build_test_registry,
    tmp_path: Path,
) -> None:
    service = build_test_registry(tmp_path)
    media_db = MediaDatabase(tmp_path / "media.sqlite", client_id="client-1")
    try:
        media_id, _media_uuid, _message = media_db.add_media_with_keywords(
            url="file:///research-source.txt",
            title="Canonical source",
            media_type="document",
            content="Canonical content must survive workspace unlink.",
        )
        assert media_id is not None
        item_id = str(media_id)
        service.create_workspace(workspace_id="ws-a", name="Workspace A")
        service.create_workspace(workspace_id="ws-b", name="Workspace B")
        service.link_membership(
            "ws-a", item_type="media", item_id=item_id, role="source"
        )
        service.link_membership(
            "ws-a", item_type="media", item_id=item_id, role="reference"
        )
        service.link_membership(
            "ws-b", item_type="media", item_id=item_id, role="source"
        )
        service.set_workspace_scope(
            "ws-a",
            RagScope(
                items=(
                    ScopeItem("media", item_id),
                    ScopeItem("media", "42"),
                    ScopeItem("note", item_id),
                ),
                updated_at="2026-08-24T12:00:00Z",
            ),
        )

        assert (
            service.unlink_membership("ws-a", item_type="media", item_id=item_id)
            is True
        )
        assert (
            service.unlink_membership("ws-a", item_type="media", item_id=item_id)
            is False
        )

        assert {
            (membership.workspace_id, membership.role)
            for membership in service.get_item_memberships("media", item_id)
        } == {("ws-a", "reference"), ("ws-b", "source")}
        scope = service.get_workspace_scope("ws-a")
        assert scope is not None
        assert scope.items == (ScopeItem("media", "42"), ScopeItem("note", item_id))
        canonical = media_db.get_media_by_id(media_id)
        assert canonical is not None
        assert (
            canonical["content"] == "Canonical content must survive workspace unlink."
        )
    finally:
        media_db.close_connection()


def test_unlink_reference_membership_keeps_source_scope_selected(
    build_test_registry,
    tmp_path: Path,
) -> None:
    service = build_test_registry(tmp_path)
    service.create_workspace(workspace_id="ws-a", name="Workspace A")
    service.link_membership("ws-a", item_type="media", item_id="41", role="source")
    service.link_membership("ws-a", item_type="media", item_id="41", role="reference")
    scope = RagScope(
        items=(ScopeItem("media", "41"),),
        updated_at="2026-08-24T12:00:00Z",
    )
    service.set_workspace_scope("ws-a", scope)

    assert (
        service.unlink_membership(
            "ws-a", item_type="media", item_id="41", role="reference"
        )
        is True
    )

    assert service.get_workspace_scope("ws-a") == scope
    memberships = service.get_item_memberships("media", "41")
    assert [
        (membership.workspace_id, membership.role) for membership in memberships
    ] == [("ws-a", "source")]


def test_registry_persists_runtime_bindings_without_secrets(
    build_test_registry, tmp_path: Path
) -> None:
    service = build_test_registry(tmp_path)
    service.create_workspace(workspace_id="ws-a", name="Workspace A")

    service.save_runtime_binding(
        WorkspaceRuntimeBinding(
            workspace_id="ws-a",
            binding_id="binding-1",
            binding_kind=RuntimeBindingKind.GIT_WORKTREE,
            label="Repo",
            locator="/tmp/repo",
            status=RuntimeBindingStatus.INSPECT_ONLY,
            metadata={"branch": "dev", "token": "secret"},
        )
    )

    bindings = service.list_runtime_bindings("ws-a")

    assert len(bindings) == 1
    assert bindings[0].metadata == {"branch": "dev"}


def test_registry_lists_workspaces_deterministically(
    build_test_registry, tmp_path: Path
) -> None:
    service = build_test_registry(tmp_path)

    service.create_workspace(workspace_id="ws-b", name="B")
    service.create_workspace(workspace_id="ws-a", name="A")

    assert [workspace.workspace_id for workspace in service.list_workspaces()] == [
        "ws-b",
        "ws-a",
    ]


def test_registry_lists_workspace_conversations_only(
    build_test_registry, tmp_path: Path
) -> None:
    service = build_test_registry(tmp_path)
    service.create_workspace(workspace_id="ws-a", name="Workspace A")

    service.link_membership(
        "ws-a",
        item_type="conversation",
        item_id="conv-1",
        role="workspace-thread",
        title="Planning thread",
    )
    service.link_membership(
        "ws-a",
        item_type="note",
        item_id="note-1",
        role="source",
        title="Research note",
    )

    conversations = service.list_workspace_conversations("ws-a")

    assert [conversation.item_id for conversation in conversations] == ["conv-1"]
    assert conversations[0].title == "Planning thread"


def test_registry_list_workspace_conversations_uses_transaction_context() -> None:
    source = inspect.getsource(
        LocalWorkspaceRegistryService.list_workspace_conversations
    )

    assert "self.db.transaction()" in source
    assert "self.db.connection()" not in source


def test_registry_list_workspaces_uses_constant_sql() -> None:
    source = inspect.getsource(LocalWorkspaceRegistryService.list_workspaces)

    assert "where_clause" not in source
    assert 'f"""' not in source


def test_registry_normalizes_workspace_ids_at_service_boundary(
    build_test_registry, tmp_path: Path
) -> None:
    service = build_test_registry(tmp_path)
    service.create_workspace(workspace_id=" ws-a ", name="Workspace A")
    service.create_workspace(workspace_id="ws-b", name="Workspace B")

    service.set_active_workspace(" ws-a ")
    service.link_membership(
        " ws-a ", item_type=" note ", item_id=" note-1 ", role=" source "
    )

    active = service.get_active_workspace()

    assert active is not None
    assert active.workspace_id == "ws-a"
    assert service.get_workspace(" ws-a ") is not None
    memberships = service.get_item_memberships(" note ", " note-1 ")
    assert len(memberships) == 1
    assert memberships[0].workspace_id == "ws-a"


def test_registry_rejects_archived_active_workspace_without_clearing_current(
    workspace_database,
    tmp_path: Path,
) -> None:
    db = workspace_database(tmp_path / "workspaces.sqlite", client_id="client-1")
    service = LocalWorkspaceRegistryService(db)
    service.create_workspace(workspace_id="ws-a", name="Workspace A")
    service.create_workspace(workspace_id="ws-b", name="Workspace B")
    service.set_active_workspace("ws-a")
    with db.transaction() as conn:
        conn.execute(
            """
            UPDATE workspace_records
            SET archived = ?
            WHERE workspace_id = ?
            """,
            (1, "ws-b"),
        )

    with pytest.raises(WorkspaceNotFound):
        service.set_active_workspace("ws-b")

    active = service.get_active_workspace()

    assert active is not None
    assert active.workspace_id == "ws-a"


@pytest.mark.bootstrap_profile
def test_console_handoff_revalidates_only_committed_unlink(
    build_test_registry, tmp_path, monkeypatch
):
    from tldw_chatbook.UI.Console_Modules.workspace import _ConsoleRegistryDisplayReads
    from tldw_chatbook.Workspaces.display_state import build_console_workspace_state

    registry = build_test_registry(tmp_path)
    registry.create_workspace(workspace_id="w", name="Work")
    registry.set_active_workspace("w")
    registry.link_membership("w", item_type="conversation", item_id="c1")
    display = _ConsoleRegistryDisplayReads(registry)

    def handoff():
        state = build_console_workspace_state(
            registry_service=display, current_conversation=None, conversations=()
        )
        return [row.item_id for row in state.handoff_rows]

    assert handoff() == ["c1"]
    generation = registry.mutation_generation
    transaction = registry.db.transaction

    @contextmanager
    def interrupted(*args, **kwargs):
        with transaction(*args, **kwargs) as conn:
            yield conn
            raise sqlite3.OperationalError("commit interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(registry.db, "transaction", interrupted)
        with pytest.raises(WorkspaceRegistryServiceError):
            registry.unlink_membership("w", item_type="conversation", item_id="c1")
    assert registry.mutation_generation == generation
    assert handoff() == ["c1"]
    assert registry.unlink_membership("w", item_type="conversation", item_id="c1")
    assert handoff() == []


def test_grouped_memberships_preserve_exact_pairs_and_order_across_batches(
    build_test_registry, tmp_path: Path
) -> None:
    service = build_test_registry(tmp_path)
    service.create_workspace(workspace_id="ws-a", name="Workspace A")
    service.create_workspace(workspace_id="ws-b", name="Workspace B")
    service.link_membership("ws-b", item_type="note", item_id="first")
    service.link_membership("ws-a", item_type="note", item_id="first", role="reference")
    service.link_membership("ws-a", item_type="media", item_id="first")
    service.link_membership("ws-a", item_type="media", item_id="last")
    expected = {
        ("note", "first"): service.get_item_memberships("note", "first"),
        ("media", "last"): service.get_item_memberships("media", "last"),
    }
    keys = [
        (" note ", " first "),
        ("note", "first"),
        *(("note", f"absent-{index}") for index in range(205)),
        ("media", "last"),
    ]

    assert service.get_memberships_for_items([]) == {}
    assert service.get_memberships_for_items(keys) == expected


def test_link_membership_uses_unique_membership_lookup() -> None:
    source = inspect.getsource(LocalWorkspaceRegistryService.link_membership)

    assert "get_item_memberships" not in source
    assert "workspace_id = ?" in source
    assert "item_type = ?" in source
    assert "item_id = ?" in source
    assert "role = ?" in source


def test_registry_wraps_non_json_runtime_binding_metadata(
    build_test_registry, tmp_path: Path
) -> None:
    service = build_test_registry(tmp_path)
    service.create_workspace(workspace_id="ws-a", name="Workspace A")

    with pytest.raises(WorkspaceRegistryServiceError, match="JSON-serializable"):
        service.save_runtime_binding(
            WorkspaceRuntimeBinding(
                workspace_id="ws-a",
                binding_id="binding-1",
                binding_kind=RuntimeBindingKind.GIT_WORKTREE,
                label="Repo",
                locator="/tmp/repo",
                status=RuntimeBindingStatus.INSPECT_ONLY,
                metadata={"bad": object()},
            )
        )


def test_registry_tolerates_corrupt_runtime_binding_metadata(
    workspace_database, tmp_path: Path
) -> None:
    db = workspace_database(tmp_path / "workspaces.sqlite", client_id="client-1")
    service = LocalWorkspaceRegistryService(db)
    service.create_workspace(workspace_id="ws-a", name="Workspace A")
    service.save_runtime_binding(
        WorkspaceRuntimeBinding(
            workspace_id="ws-a",
            binding_id="binding-1",
            binding_kind=RuntimeBindingKind.GIT_WORKTREE,
            label="Repo",
            locator="/tmp/repo",
            status=RuntimeBindingStatus.INSPECT_ONLY,
            metadata={"branch": "dev"},
        )
    )
    with db.transaction() as conn:
        conn.execute(
            """
            UPDATE workspace_runtime_bindings
            SET metadata_json = ?
            WHERE binding_id = ?
            """,
            ("{not-json", "binding-1"),
        )

    bindings = service.list_runtime_bindings(" ws-a ")

    assert len(bindings) == 1
    assert bindings[0].metadata == {}


def test_next_local_workspace_identity_returns_first_free_slot(
    build_test_registry, tmp_path: Path
) -> None:
    """The shared helper returns the lowest available workspace-local identity."""
    registry_service = build_test_registry(tmp_path)
    workspace_id, workspace_name = next_local_workspace_identity(registry_service)
    assert workspace_id == "workspace-local-1"
    assert workspace_name == "Workspace 1"


def test_next_local_workspace_identity_skips_existing_ids_and_names(
    build_test_registry,
    tmp_path: Path,
) -> None:
    """The shared helper returns the first gap in existing workspace identities."""
    registry_service = build_test_registry(tmp_path)
    registry_service.create_workspace(
        workspace_id="workspace-local-1", name="Workspace 1"
    )
    registry_service.create_workspace(
        workspace_id="workspace-local-3", name="Workspace 3"
    )

    workspace_id, workspace_name = next_local_workspace_identity(registry_service)

    assert workspace_id == "workspace-local-2"
    assert workspace_name == "Workspace 2"


def test_next_local_workspace_identity_avoids_name_collision(
    build_test_registry, tmp_path: Path
) -> None:
    """The shared helper avoids a workspace name even when the id is free."""
    registry_service = build_test_registry(tmp_path)
    registry_service.create_workspace(
        workspace_id="workspace-local-1", name="Workspace 1"
    )
    registry_service.create_workspace(workspace_id="custom-id", name="Workspace 2")

    workspace_id, workspace_name = next_local_workspace_identity(registry_service)

    assert workspace_id == "workspace-local-3"
    assert workspace_name == "Workspace 3"


# --- TASK-714: rename / archive lifecycle -------------------------------------


def test_rename_workspace_updates_name(build_test_registry, tmp_path: Path) -> None:
    service = build_test_registry(tmp_path)
    service.create_workspace(workspace_id="ws-a", name="Workspace 1")

    renamed = service.rename_workspace("ws-a", "Client A")

    assert renamed.name == "Client A"
    stored = service.get_workspace("ws-a")
    assert stored is not None and stored.name == "Client A"


def test_rename_workspace_rejects_blank_and_unknown(
    build_test_registry, tmp_path: Path
) -> None:
    service = build_test_registry(tmp_path)
    service.create_workspace(workspace_id="ws-a", name="Workspace 1")

    with pytest.raises(WorkspaceRegistryServiceError):
        service.rename_workspace("ws-a", "   ")
    with pytest.raises(WorkspaceNotFound):
        service.rename_workspace("ws-missing", "Anything")


def test_rename_workspace_protects_default(build_test_registry, tmp_path: Path) -> None:
    service = build_test_registry(tmp_path)
    service.ensure_default_workspace()

    with pytest.raises(WorkspaceRegistryServiceError):
        service.rename_workspace(DEFAULT_WORKSPACE_ID, "Not Default")


def test_rename_default_reports_default_protection_even_with_taken_name(
    build_test_registry,
    tmp_path: Path,
) -> None:
    service = build_test_registry(tmp_path)
    service.ensure_default_workspace()
    service.create_workspace(workspace_id="ws-a", name="Client A")

    with pytest.raises(WorkspaceRegistryServiceError) as excinfo:
        service.rename_workspace(DEFAULT_WORKSPACE_ID, "Client A")
    assert "Default workspace cannot be renamed" in str(excinfo.value)


def test_rename_unknown_id_reports_not_found_even_with_taken_name(
    build_test_registry,
    tmp_path: Path,
) -> None:
    service = build_test_registry(tmp_path)
    service.create_workspace(workspace_id="ws-a", name="Client A")

    with pytest.raises(WorkspaceNotFound):
        service.rename_workspace("ws-missing", "Client A")


def test_archive_workspace_hides_from_listing(
    build_test_registry, tmp_path: Path
) -> None:
    service = build_test_registry(tmp_path)
    service.ensure_default_workspace()
    service.create_workspace(workspace_id="ws-a", name="Workspace 1")

    archived = service.archive_workspace("ws-a")

    assert archived.archived is True
    assert archived.active is False
    listed = {record.workspace_id for record in service.list_workspaces()}
    assert "ws-a" not in listed
    listed_all = {
        record.workspace_id for record in service.list_workspaces(include_archived=True)
    }
    assert "ws-a" in listed_all


def test_archiving_active_workspace_falls_back_to_default(
    build_test_registry, tmp_path: Path
) -> None:
    service = build_test_registry(tmp_path)
    service.ensure_default_workspace()
    service.create_workspace(workspace_id="ws-a", name="Workspace 1")
    service.set_active_workspace("ws-a")

    service.archive_workspace("ws-a")

    active = service.get_active_workspace()
    assert active is not None
    assert active.workspace_id == DEFAULT_WORKSPACE_ID


def test_archive_workspace_protects_default_and_unknown(
    build_test_registry, tmp_path: Path
) -> None:
    service = build_test_registry(tmp_path)
    service.ensure_default_workspace()

    with pytest.raises(WorkspaceRegistryServiceError):
        service.archive_workspace(DEFAULT_WORKSPACE_ID)
    with pytest.raises(WorkspaceNotFound):
        service.archive_workspace("ws-missing")


# --- TASK-1: unarchive + duplicate-name guard --------------------------------


def test_unarchive_workspace_restores_listing_without_activating(
    build_test_registry,
    tmp_path: Path,
) -> None:
    service = build_test_registry(tmp_path)
    service.ensure_default_workspace()
    service.create_workspace(workspace_id="ws-a", name="Workspace 1")
    service.set_active_workspace("ws-a")
    service.archive_workspace("ws-a")

    restored = service.unarchive_workspace("ws-a")

    assert restored.archived is False
    assert restored.active is False  # never auto-activates
    listed = {record.workspace_id for record in service.list_workspaces()}
    assert "ws-a" in listed
    active = service.get_active_workspace()
    assert active is not None and active.workspace_id == DEFAULT_WORKSPACE_ID


def test_unarchive_workspace_rejects_unknown_and_unarchived(
    build_test_registry, tmp_path: Path
) -> None:
    service = build_test_registry(tmp_path)
    service.create_workspace(workspace_id="ws-a", name="Workspace 1")

    with pytest.raises(WorkspaceNotFound):
        service.unarchive_workspace("ws-missing")
    with pytest.raises(WorkspaceNotFound):
        service.unarchive_workspace("ws-a")  # not archived


def test_duplicate_names_rejected_case_insensitively(
    build_test_registry, tmp_path: Path
) -> None:
    service = build_test_registry(tmp_path)
    service.create_workspace(workspace_id="ws-a", name="Client A")
    service.create_workspace(workspace_id="ws-b", name="Workspace 2")

    with pytest.raises(WorkspaceRegistryServiceError):
        service.rename_workspace("ws-b", "client a")
    with pytest.raises(WorkspaceRegistryServiceError):
        service.create_workspace(workspace_id="ws-c", name="CLIENT A")
    # Renaming to its own current name (case-changed) is allowed.
    renamed = service.rename_workspace("ws-a", "client A")
    assert renamed.name == "client A"


def test_archived_names_do_not_block_reuse(build_test_registry, tmp_path: Path) -> None:
    service = build_test_registry(tmp_path)
    service.create_workspace(workspace_id="ws-a", name="Client A")
    service.archive_workspace("ws-a")

    created = service.create_workspace(workspace_id="ws-b", name="Client A")
    assert created.name == "Client A"


def test_unarchive_collision_with_live_name_is_explained(
    build_test_registry, tmp_path: Path
) -> None:
    service = build_test_registry(tmp_path)
    service.create_workspace(workspace_id="ws-a", name="Client A")
    service.archive_workspace("ws-a")
    service.create_workspace(workspace_id="ws-b", name="Client A")

    with pytest.raises(WorkspaceRegistryServiceError) as excinfo:
        service.unarchive_workspace("ws-a")
    assert "already exists" in str(excinfo.value)


def test_v2_migration_dedupes_and_indexes_existing_duplicates(
    workspace_database, tmp_path: Path
) -> None:
    db = workspace_database(tmp_path / "mig.sqlite", client_id="mig")
    with db.connection() as conn:
        conn.execute("DROP INDEX IF EXISTS idx_workspace_records_name_ci")
        conn.execute(
            "DELETE FROM schema_version WHERE version = 2"
        )  # simulate a pre-v2 database (receipts keep later migrations idle)
        for wid, name in (
            ("w1", "Same Name"),
            ("w2", "same name"),
            ("w3", "SAME NAME"),
        ):
            conn.execute(
                """
                INSERT INTO workspace_records
                    (workspace_id, name, description, authority, sync_status,
                     active, archived, created_at, updated_at)
                VALUES (?, ?, '', 'local-only', 'not-configured', 0, 0, ?, ?)
                """,
                (
                    wid,
                    name,
                    f"2026-01-0{wid[-1]}T00:00:00+00:00",
                    "2026-01-01T00:00:00+00:00",
                ),
            )
        conn.commit()

    db._initialize_schema()

    with db.connection() as conn:
        names = [
            r[0]
            for r in conn.execute(
                "SELECT name FROM workspace_records WHERE archived = 0 ORDER BY workspace_id"
            ).fetchall()
        ]
        index_row = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='index' AND name='idx_workspace_records_name_ci'"
        ).fetchone()

    assert index_row is not None
    assert len({n.strip().casefold() for n in names}) == len(names)


def test_v2_migration_dedupes_across_groups_without_collision(
    workspace_database, tmp_path: Path
) -> None:
    """A rename generated for one duplicate group must not collide with a
    name reserved by a different duplicate group's rename (Qodo #943/#944)."""
    db = workspace_database(tmp_path / "mig-cross-group.sqlite", client_id="mig")
    with db.connection() as conn:
        conn.execute("DROP INDEX IF EXISTS idx_workspace_records_name_ci")
        conn.execute(
            "DELETE FROM schema_version WHERE version = 2"
        )  # simulate a pre-v2 database (receipts keep later migrations idle)
        # Group 1: "Foo" / "foo" duplicates. Group 2: a lone pre-existing
        # "Foo (2)" that is NOT a duplicate of anything by itself, but is
        # exactly the candidate name group 1's rename would naively produce.
        for wid, name in (("w1", "Foo"), ("w2", "foo"), ("w3", "Foo (2)")):
            conn.execute(
                """
                INSERT INTO workspace_records
                    (workspace_id, name, description, authority, sync_status,
                     active, archived, created_at, updated_at)
                VALUES (?, ?, '', 'local-only', 'not-configured', 0, 0, ?, ?)
                """,
                (
                    wid,
                    name,
                    f"2026-01-0{wid[-1]}T00:00:00+00:00",
                    "2026-01-01T00:00:00+00:00",
                ),
            )
        conn.commit()

    db._initialize_schema()

    with db.connection() as conn:
        names = [
            r[0]
            for r in conn.execute(
                "SELECT name FROM workspace_records WHERE archived = 0 ORDER BY workspace_id"
            ).fetchall()
        ]
        index_row = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='index' AND name='idx_workspace_records_name_ci'"
        ).fetchone()

    assert index_row is not None
    assert len({n.strip().casefold() for n in names}) == len(names)


def test_v2_migration_dedupes_against_preexisting_suffixed_name(
    workspace_database, tmp_path: Path
) -> None:
    """A generated rename must not collide with a real, pre-existing name
    that already looks like a generated suffix (Qodo #943/#944)."""
    db = workspace_database(tmp_path / "mig-preexisting-suffix.sqlite", client_id="mig")
    with db.connection() as conn:
        conn.execute("DROP INDEX IF EXISTS idx_workspace_records_name_ci")
        conn.execute(
            "DELETE FROM schema_version WHERE version = 2"
        )  # simulate a pre-v2 database (receipts keep later migrations idle)
        for wid, name in (("w1", "Bar"), ("w2", "bar"), ("w3", "Bar (2)")):
            conn.execute(
                """
                INSERT INTO workspace_records
                    (workspace_id, name, description, authority, sync_status,
                     active, archived, created_at, updated_at)
                VALUES (?, ?, '', 'local-only', 'not-configured', 0, 0, ?, ?)
                """,
                (
                    wid,
                    name,
                    f"2026-01-0{wid[-1]}T00:00:00+00:00",
                    "2026-01-01T00:00:00+00:00",
                ),
            )
        conn.commit()

    db._initialize_schema()

    with db.connection() as conn:
        names = [
            r[0]
            for r in conn.execute(
                "SELECT name FROM workspace_records WHERE archived = 0 ORDER BY workspace_id"
            ).fetchall()
        ]
        index_row = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='index' AND name='idx_workspace_records_name_ci'"
        ).fetchone()

    assert index_row is not None
    assert len({n.strip().casefold() for n in names}) == len(names)


# ---------------------------------------------------------------------------
# TASK-21118: switch-seam repair + mutation generation
# ---------------------------------------------------------------------------


def _insert_stale_default_binding(db: WorkspaceDB, binding_id: str) -> None:
    with db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO workspace_runtime_bindings (
                binding_id,
                workspace_id,
                binding_kind,
                label,
                locator,
                status,
                metadata_json,
                created_at,
                updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                binding_id,
                DEFAULT_WORKSPACE_ID,
                RuntimeBindingKind.LOCAL_FILESYSTEM.value,
                "Unsafe local files",
                "/tmp",
                RuntimeBindingStatus.READY.value,
                "{}",
                "2026-06-08T00:00:00Z",
                "2026-06-08T00:00:00Z",
            ),
        )


def test_switching_to_default_strips_stale_runtime_bindings(
    build_test_registry, tmp_path: Path
) -> None:
    """The workspace-switch seam owns the Default-binding repair (TASK-21118).

    The repair used to run inside `ensure_default_workspace` on every
    Console context read (~1.25x per keystroke). The keystroke path is now
    read-only, so activating Default must strip stale bindings itself --
    otherwise a Settings/Console switch straight to Default would leave a
    capability-granting binding live until the next boot.
    """
    service = build_test_registry(tmp_path)
    service.ensure_default_workspace()
    service.create_workspace(workspace_id="ws-a", name="Workspace A")
    service.set_active_workspace("ws-a")
    _insert_stale_default_binding(service.db, "stale-default-binding")

    service.set_active_workspace(DEFAULT_WORKSPACE_ID)

    assert service.list_runtime_bindings(DEFAULT_WORKSPACE_ID) == ()
    assert service.get_runtime_binding("stale-default-binding") is None


def test_mutation_generation_bumps_on_every_record_mutator(
    build_test_registry, tmp_path: Path
) -> None:
    """Every workspace-record mutator must advance `mutation_generation`.

    The Console keystroke memo revalidates against this counter instead of
    re-reading SQLite, so a mutator that forgets to bump would serve a
    STALE workspace context after that mutation -- the exact defect class
    AC "invalidated by workspace-change events" exists to prevent.
    """
    service = build_test_registry(tmp_path)

    generation = service.mutation_generation
    service.create_workspace(workspace_id="ws-a", name="Workspace A")
    assert service.mutation_generation > generation

    generation = service.mutation_generation
    service.set_active_workspace("ws-a")
    assert service.mutation_generation > generation

    generation = service.mutation_generation
    service.rename_workspace("ws-a", "Workspace A2")
    assert service.mutation_generation > generation

    generation = service.mutation_generation
    service.clear_active_workspace()
    assert service.mutation_generation > generation

    generation = service.mutation_generation
    service.ensure_default_workspace()  # restores + activates Default
    assert service.mutation_generation > generation

    generation = service.mutation_generation
    service.archive_workspace("ws-a")
    assert service.mutation_generation > generation

    generation = service.mutation_generation
    service.unarchive_workspace("ws-a")
    assert service.mutation_generation > generation


def test_mutation_generation_is_stable_across_pure_reads(
    build_test_registry, tmp_path: Path
) -> None:
    """Reads must NOT advance the generation, or the memo never serves a hit."""
    service = build_test_registry(tmp_path)
    service.ensure_default_workspace()

    generation = service.mutation_generation
    service.get_active_workspace()
    service.get_workspace(DEFAULT_WORKSPACE_ID)
    service.list_workspaces()
    service.list_runtime_bindings(DEFAULT_WORKSPACE_ID)
    service.list_workspace_memberships(DEFAULT_WORKSPACE_ID)
    # ensure with an active workspace already resting on Default and no
    # stale bindings changes nothing -- and must therefore bump nothing.
    service.ensure_default_workspace()
    assert service.mutation_generation == generation


def test_mutation_generation_bumps_on_binding_and_membership_mutators(
    build_test_registry,
    tmp_path: Path,
) -> None:
    """Binding and membership mutators must advance `mutation_generation`.

    TASK-22201 widened the generation contract to the Console context
    build's whole display read set: the run tick serves
    `list_runtime_bindings` / `list_workspace_memberships` from a
    generation-keyed view, so a binding or membership write that forgot to
    bump would leave the Console rail's runtime/handoff rows STALE until
    the next unrelated workspace mutation.
    """
    service = build_test_registry(tmp_path)
    service.create_workspace(workspace_id="ws-a", name="Workspace A")

    generation = service.mutation_generation
    service.save_runtime_binding(
        WorkspaceRuntimeBinding(
            workspace_id="ws-a",
            binding_id="binding-1",
            binding_kind=RuntimeBindingKind.GIT_WORKTREE,
            label="Repo",
            locator="/tmp/repo",
            status=RuntimeBindingStatus.INSPECT_ONLY,
            metadata={"branch": "dev"},
        )
    )
    assert service.mutation_generation > generation

    generation = service.mutation_generation
    service.link_membership(
        "ws-a",
        item_type="conversation",
        item_id="conversation-1",
        title="Linked conversation",
    )
    assert service.mutation_generation > generation

    generation = service.mutation_generation
    service.remove_runtime_binding("binding-1")
    assert service.mutation_generation > generation

    generation = service.mutation_generation
    with pytest.raises(WorkspaceRegistryServiceError):
        service.remove_runtime_binding("binding-1")  # already gone
    assert service.mutation_generation == generation


def test_restore_as_resolves_collision_atomically_without_activation(
    build_test_registry,
    tmp_path: Path,
) -> None:
    service = build_test_registry(tmp_path)
    service.ensure_default_workspace()
    service.create_workspace(workspace_id="old", name="Client A")
    service.archive_workspace("old")
    service.create_workspace(workspace_id="new", name="Client A")
    with pytest.raises(WorkspaceRegistryServiceError):
        service.unarchive_workspace("old", name="Client A")
    unchanged = service.get_workspace("old")
    assert unchanged.archived and unchanged.name == "Client A"
    restored = service.unarchive_workspace("old", name="Client A recovered")
    assert restored.name == "Client A recovered" and not restored.archived
    assert not restored.active
    assert service.get_active_workspace().workspace_id == DEFAULT_WORKSPACE_ID


@pytest.mark.parametrize("name", ["", "   ", 123, b"replacement"])
def test_restore_as_rejects_invalid_workspace_names_without_mutation(
    build_test_registry, tmp_path, name
):
    service = build_test_registry(tmp_path)
    service.create_workspace(workspace_id="old", name="Original")
    service.archive_workspace("old")
    before = service.get_workspace("old")
    generation = service.mutation_generation
    with pytest.raises(WorkspaceRegistryServiceError):
        service.unarchive_workspace("old", name=name)
    assert service.get_workspace("old") == before
    assert service.mutation_generation == generation


@pytest.mark.parametrize(
    "name", ["  Project α / 東京 🧪  ", "x" * 4096, "Project\nNotes"]
)
def test_restore_as_preserves_existing_workspace_name_policy(
    build_test_registry, tmp_path, name
):
    service = build_test_registry(tmp_path)
    # Creation already defines the supported workspace-name contract.
    created = service.create_workspace(workspace_id="old", name=name)
    service.archive_workspace("old")
    restored = service.unarchive_workspace("old", name=name)
    assert restored.name == created.name == name.strip()


def test_concurrent_restore_rejects_stale_name_and_does_not_publish_success(
    build_test_registry, tmp_path, monkeypatch
):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from tldw_chatbook.Workspaces.registry_service import WorkspaceArchiveConflict

    winner = build_test_registry(tmp_path)
    winner.create_workspace(workspace_id="old", name="Original")
    receipt = winner.archive_workspace("old")
    loser = build_test_registry(tmp_path)
    write_ready = Event()
    winner_committed = Event()
    transaction = loser.db.transaction

    @contextmanager
    def pause_before_write(*, immediate=False):
        write_ready.set()
        assert winner_committed.wait(5)
        with transaction(immediate=immediate) as conn:
            yield conn

    monkeypatch.setattr(loser.db, "transaction", pause_before_write)
    generation = loser.mutation_generation

    def restore_loser():
        try:
            return loser.unarchive_workspace(
                "old", name="Losing choice",
                expected_archive_revision=receipt.archive_revision, expected_name=receipt.name,
            )
        finally:
            loser.db.close()

    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(restore_loser)
        try:
            assert write_ready.wait(5)
            restored = winner.unarchive_workspace("old", name="Winning choice")
            assert restored.name == "Winning choice"
        finally:
            winner_committed.set()
        with pytest.raises(WorkspaceArchiveConflict):
            pending.result(timeout=5)
    assert winner.get_workspace("old").name == "Winning choice"
    assert loser.mutation_generation == generation
    winner.db.close()
    loser.db.close()


def test_concurrent_unicode_restore_names_remain_unique(
    build_test_registry, tmp_path, monkeypatch
):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    first = build_test_registry(tmp_path)
    second = build_test_registry(tmp_path)
    for cid in ("first", "second"):
        first.create_workspace(workspace_id=cid, name=cid)
        first.archive_workspace(cid)
    ready = Barrier(2)
    for service in (first, second):
        original = service.db.transaction

        @contextmanager
        def synchronized_transaction(*, immediate=False, transaction=original):
            ready.wait(timeout=5)
            with transaction(immediate=immediate) as conn:
                yield conn

        monkeypatch.setattr(service.db, "transaction", synchronized_transaction)

    def restore(service, cid, name):
        try:
            return service.unarchive_workspace(cid, name=name)
        except WorkspaceRegistryServiceError:
            return None
        finally:
            service.db.close()

    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = [
            pool.submit(restore, first, "first", "É"),
            pool.submit(restore, second, "second", "é"),
        ]
        results = [future.result(timeout=8) for future in pending]
    assert sum(result is not None for result in results) == 1
    assert len([w for w in first.list_workspaces() if w.name.casefold() == "é"]) == 1
    first.db.close()
    second.db.close()


def test_project_index_authority_witness_survives_remove_recreate_and_move(tmp_path):
    from dataclasses import replace
    from tldw_chatbook.DB.Workspace_DB import WorkspaceDB
    from tldw_chatbook.Workspaces.registry_service import LocalWorkspaceRegistryService
    from tldw_chatbook.Workspaces.models import (
        WorkspaceRuntimeBinding,
        RuntimeBindingKind,
        RuntimeBindingStatus,
    )

    db = WorkspaceDB(tmp_path / "registry.sqlite")
    registry = LocalWorkspaceRegistryService(db)
    registry.create_workspace(workspace_id="one", name="One")
    registry.create_workspace(workspace_id="two", name="Two")
    binding = WorkspaceRuntimeBinding(
        workspace_id="one",
        binding_id="fixed",
        binding_kind=RuntimeBindingKind.LOCAL_FILESYSTEM,
        label="Folder",
        locator=str(tmp_path),
        status=RuntimeBindingStatus.READY,
    )
    registry.save_runtime_binding(binding)
    first = registry.binding_authority_revision("fixed")
    registry.save_runtime_binding(replace(binding, workspace_id="two"))
    moved = registry.binding_authority_revision("fixed")
    registry.remove_runtime_binding("fixed")
    removed = registry.binding_authority_revision("fixed")
    registry.save_runtime_binding(binding)
    recreated = registry.binding_authority_revision("fixed")
    assert 0 < first < moved < removed < recreated
    db.close()


def test_index_authority_fence_checks_exact_scope_and_blocks_other_process(tmp_path):
    from dataclasses import replace
    import subprocess
    import sys
    from Tests.Workspaces.project_index_support import make_index_key
    from tldw_chatbook.DB.Workspace_DB import WorkspaceDB
    from tldw_chatbook.Workspaces.registry_service import LocalWorkspaceRegistryService
    from tldw_chatbook.Workspaces.models import (
        WorkspaceRuntimeBinding,
        RuntimeBindingKind,
        RuntimeBindingStatus,
    )

    db = WorkspaceDB(tmp_path / "registry.sqlite")
    registry = LocalWorkspaceRegistryService(db)
    registry.create_workspace(workspace_id="workspace-1", name="One")
    registry.save_runtime_binding(
        WorkspaceRuntimeBinding(
            workspace_id="workspace-1",
            binding_id="binding-1",
            binding_kind=RuntimeBindingKind.LOCAL_FILESYSTEM,
            label="Folder",
            locator=str(tmp_path),
            status=RuntimeBindingStatus.READY,
        )
    )
    key = make_index_key(tmp_path)
    reader, fence = registry.project_index_authority_adapters(lambda: "authority-1")
    assert reader(key).key == key
    assert reader(replace(key, workspace_id="other")) is None
    assert reader(replace(key, data_authority_id="restored")) is None
    script = "import sqlite3,sys; c=sqlite3.connect(sys.argv[1],timeout=0); c.execute(\"UPDATE workspace_runtime_bindings SET label='changed' WHERE binding_id='binding-1'\"); c.commit()"
    with fence(key) as authority:
        assert authority.authority_revision > 0
        blocked = subprocess.run(
            [sys.executable, "-c", script, str(db.db_path)],
            capture_output=True,
            text=True,
        )
        assert blocked.returncode != 0 and "locked" in blocked.stderr
    allowed = subprocess.run(
        [sys.executable, "-c", script, str(db.db_path)], capture_output=True, text=True
    )
    assert allowed.returncode == 0, allowed.stderr
    assert reader(key).authority_revision > authority.authority_revision
    registry.remove_runtime_binding("binding-1")
    assert reader(key) is None
    db.close()
def test_archive_snapshot_checks_revision_name_and_noop_retains_episode(
    build_test_registry, tmp_path
):
    from tldw_chatbook.Workspaces.registry_service import WorkspaceArchiveConflict

    registry = build_test_registry(tmp_path)
    try:
        created = registry.create_workspace(workspace_id="w", name="Workspace")
        with pytest.raises(WorkspaceArchiveConflict):
            registry.archive_workspace("w", expected_archive_revision=1)
        archived = registry.archive_workspace(
            "w", expected_archive_revision=created.archive_revision
        )
        with pytest.raises(WorkspaceNotFound):
            registry.archive_workspace("w")
        assert registry.get_workspace("w") == archived
        with pytest.raises(WorkspaceArchiveConflict):
            registry.unarchive_workspace(
                "w",
                expected_archive_revision=archived.archive_revision,
                expected_name="Different",
            )
        registry.create_workspace(workspace_id="other", name="Workspace")
        with pytest.raises(WorkspaceRegistryServiceError):
            registry.unarchive_workspace(
                "w",
                expected_archive_revision=archived.archive_revision,
                expected_name=archived.name,
            )
        assert registry.get_workspace("w") == archived
        restored = registry.unarchive_workspace(
            "w",
            name="Recovered",
            expected_archive_revision=archived.archive_revision,
            expected_name=archived.name,
        )
        assert (
            restored.archived_at is None
            and restored.archive_revision == archived.archive_revision + 1
        )
        with pytest.raises(WorkspaceNotFound):
            registry.unarchive_workspace("w")
        assert registry.get_workspace("w") == restored
    finally:
        registry.db.close()


def test_default_repair_advances_only_real_archive_transition(
    build_test_registry, tmp_path
):
    registry = build_test_registry(tmp_path)
    try:
        registry.ensure_default_workspace()
        with registry.db.transaction() as conn:
            conn.execute(
                "UPDATE workspace_records SET archived=1, archived_at='2026-09-20T12:00:00+00:00' WHERE workspace_id=?",
                (DEFAULT_WORKSPACE_ID,),
            )
        repaired = registry.ensure_default_workspace()
        assert (
            not repaired.archived
            and repaired.archived_at is None
            and repaired.archive_revision == 1
        )
        assert registry.ensure_default_workspace().archive_revision == 1
    finally:
        registry.db.close()


@pytest.mark.bootstrap_profile
def test_activation_losing_to_archive_preserves_valid_selection(
    build_test_registry, tmp_path, monkeypatch
):
    writer = build_test_registry(tmp_path)
    activator = build_test_registry(tmp_path)
    writer.ensure_default_workspace()
    writer.create_workspace(workspace_id="current", name="Current")
    writer.create_workspace(workspace_id="target", name="Target")
    writer.set_active_workspace("current")
    transaction = activator.db.transaction

    @contextmanager
    def archive_before_activation_transaction(*, immediate=False):
        writer.archive_workspace("target")
        with transaction(immediate=immediate) as conn:
            yield conn

    monkeypatch.setattr(activator.db, "transaction", archive_before_activation_transaction)
    with pytest.raises(WorkspaceNotFound):
        activator.set_active_workspace("target")
    assert writer.get_active_workspace().workspace_id == "current"
    target = writer.get_workspace("target")
    assert target.archived and not target.active
