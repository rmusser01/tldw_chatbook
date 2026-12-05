from __future__ import annotations

from types import SimpleNamespace

import pytest

from tldw_chatbook.DB.Workspace_DB import WorkspaceDB
from tldw_chatbook.Research_Workspace.local_adapter import (
    LocalResearchWorkspaceAdapter,
)
from tldw_chatbook.Research_Workspace.server_adapter import (
    ServerResearchWorkspaceAdapter,
)
from tldw_chatbook.Research_Workspace.contracts import (
    QualifiedWorkspaceRef,
    RetrievalMode,
    SourceReadiness,
    SourceReadinessState,
    WorkspaceDataSource,
)
from tldw_chatbook.Research_Workspace.source_readiness import (
    ResearchSourceReadinessCoordinator,
    effective_source_ids,
    normalize_local_readiness,
    normalize_server_readiness,
)
from tldw_chatbook.Research_Workspace.source_association import (
    ResearchSourceAssociationScheduler,
)
from tldw_chatbook.Research_Workspace.source_operation_store import (
    ResearchSourceOperationStore,
)
from tldw_chatbook.Research_Workspace.source_operations import (
    CanonicalItemType,
    ResearchSourceOperation,
    SourceOperationStage,
    SourceOperationStatus,
)
from tldw_chatbook.Workspaces.registry_service import LocalWorkspaceRegistryService
from tldw_chatbook.runtime_policy.server_event_scope import (
    event_principal_id_from_active_context,
)


REF = QualifiedWorkspaceRef(WorkspaceDataSource.LOCAL, "workspace-1")


def _readiness(
    source_id: str,
    *,
    state: SourceReadinessState,
    fts: bool,
    vector: bool,
) -> SourceReadiness:
    return SourceReadiness(
        ref=REF,
        source_id=source_id,
        catalog_item_id=source_id,
        state=state,
        metadata_ready=True,
        text_ready=fts,
        fts_ready=fts,
        vector_ready=vector,
    )


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        (RetrievalMode.FTS, ("1", "2")),
        (RetrievalMode.SEMANTIC, ("2",)),
        (RetrievalMode.HYBRID, ("2",)),
    ],
)
def test_effective_ids_require_the_requested_retrieval_paths(mode, expected) -> None:
    rows = (
        _readiness("1", state=SourceReadinessState.FTS_READY, fts=True, vector=False),
        _readiness("2", state=SourceReadinessState.VECTOR_READY, fts=True, vector=True),
        _readiness("3", state=SourceReadinessState.INDEXING, fts=False, vector=False),
    )

    assert effective_source_ids(("3", "2", "1"), rows, mode=mode) == expected


def test_explicit_empty_desired_scope_remains_empty() -> None:
    row = _readiness(
        "1", state=SourceReadinessState.VECTOR_READY, fts=True, vector=True
    )

    assert effective_source_ids((), (row,), mode=RetrievalMode.HYBRID) == ()


def test_missing_embeddings_is_honest_fts_only_not_hybrid() -> None:
    row = normalize_local_readiness(
        ref=REF,
        source_id="membership-1",
        catalog_item_id="12",
        detail={
            "has_transcript": True,
            "fts_ready": True,
            "chunking_status": "completed",
            "vector_processing": False,
        },
    )

    assert row.state is SourceReadinessState.FTS_READY
    assert row.fts_ready is True
    assert row.vector_ready is False
    assert row.next_action == "Refresh status"
    assert effective_source_ids(("12",), (row,), mode=RetrievalMode.HYBRID) == ()


@pytest.mark.parametrize(
    ("lifecycle", "expected"),
    [
        ("queued", SourceReadinessState.ATTACHED),
        ("ingesting", SourceReadinessState.PARSING),
        ("extracting", SourceReadinessState.PARSING),
        ("chunking", SourceReadinessState.INDEXING),
        ("indexing", SourceReadinessState.INDEXING),
        ("retrying", SourceReadinessState.INDEXING),
        ("queryable", SourceReadinessState.VECTOR_READY),
        ("partially_queryable", SourceReadinessState.FTS_READY),
        ("failed", SourceReadinessState.FAILED),
        ("missing_media", SourceReadinessState.UNAVAILABLE),
        ("blocked_by_permissions", SourceReadinessState.UNAVAILABLE),
    ],
)
def test_server_lifecycle_maps_to_closed_normalized_vocabulary(
    lifecycle, expected
) -> None:
    ref = QualifiedWorkspaceRef(
        WorkspaceDataSource.SERVER,
        "workspace-1",
        server_profile_id="profile-1",
        principal_id="principal-1",
    )
    row = normalize_server_readiness(
        ref=ref,
        status={
            "id": "source-1",
            "media_id": 12,
            "state": lifecycle,
            "readiness": {
                "metadata_ready": True,
                "text_extracted": lifecycle in {"queryable", "partially_queryable"},
                "fts_ready": lifecycle in {"queryable", "partially_queryable"},
                "vector_ready": lifecycle == "queryable",
                "citation_ready": False,
                "summary_ready": False,
                "tool_accessible": False,
            },
            "retry_eligible": lifecycle == "failed",
            "stale": False,
            "next_action": "retry_vector_indexing",
        },
    )

    assert row.state is expected
    assert row.next_action in {
        "Refresh status",
        "Re-add source",
        "Restore or re-add source",
        "Review source permissions",
    }
    assert "retry" not in row.next_action.lower()


def test_stale_server_projection_overrides_live_state_without_losing_flags() -> None:
    ref = QualifiedWorkspaceRef(
        WorkspaceDataSource.SERVER,
        "workspace-1",
        server_profile_id="profile-1",
        principal_id="principal-1",
    )
    row = normalize_server_readiness(
        ref=ref,
        status={
            "id": "source-1",
            "media_id": 12,
            "state": "queryable",
            "readiness": {
                "metadata_ready": True,
                "text_extracted": True,
                "fts_ready": True,
                "vector_ready": True,
                "citation_ready": True,
                "summary_ready": True,
                "tool_accessible": True,
            },
            "retry_eligible": False,
            "stale": True,
        },
    )

    assert row.state is SourceReadinessState.STALE
    assert row.fts_ready is True
    assert row.vector_ready is True


def test_unknown_server_lifecycle_fails_closed() -> None:
    ref = QualifiedWorkspaceRef(
        WorkspaceDataSource.SERVER,
        "workspace-1",
        server_profile_id="profile-1",
        principal_id="principal-1",
    )

    with pytest.raises(ValueError, match="lifecycle"):
        normalize_server_readiness(
            ref=ref,
            status={
                "id": "source-1",
                "media_id": 12,
                "state": "magically_ready",
                "readiness": {},
            },
        )


@pytest.mark.parametrize("media_id", [None, 0])
def test_missing_server_media_has_no_invented_catalog_identity(media_id) -> None:
    ref = QualifiedWorkspaceRef(
        WorkspaceDataSource.SERVER,
        "workspace-1",
        server_profile_id="profile-1",
        principal_id="principal-1",
    )

    row = normalize_server_readiness(
        ref=ref,
        status={
            "id": "source-1",
            "media_id": media_id,
            "state": "missing_media",
            "status_reason": "media_id_missing",
            "readiness": {},
            "retry_eligible": True,
            "stale": False,
            "next_action": "restore_or_readd_media",
        },
    )

    assert row.state is SourceReadinessState.UNAVAILABLE
    assert row.catalog_item_id is None
    assert row.desired_id == "source-1"
    assert row.next_action == "Restore or re-add source"


@pytest.mark.parametrize(
    ("lifecycle", "status_reason", "server_action", "expected"),
    [
        (
            "blocked_by_permissions",
            "source_permission_denied",
            "check_source_permissions",
            "Review source permissions",
        ),
        (
            "partially_queryable",
            "vector_index_failed",
            "retry_vector_indexing",
            "Refresh status",
        ),
        (
            "failed",
            "job_failed",
            "retry_ingestion_or_readd_source",
            "Re-add source",
        ),
    ],
)
def test_server_recovery_copy_never_claims_an_unsupported_retry(
    lifecycle, status_reason, server_action, expected
) -> None:
    ref = QualifiedWorkspaceRef(
        WorkspaceDataSource.SERVER,
        "workspace-1",
        server_profile_id="profile-1",
        principal_id="principal-1",
    )

    row = normalize_server_readiness(
        ref=ref,
        status={
            "id": "source-1",
            "media_id": 12,
            "state": lifecycle,
            "status_reason": status_reason,
            "readiness": {
                "metadata_ready": True,
                "text_extracted": lifecycle == "partially_queryable",
                "fts_ready": lifecycle == "partially_queryable",
                "vector_ready": False,
                "citation_ready": False,
                "summary_ready": False,
                "tool_accessible": False,
            },
            "retry_eligible": True,
            "stale": False,
            "next_action": server_action,
        },
    )

    assert row.next_action == expected
    assert "retry" not in row.next_action.lower()


def test_readiness_diagnostics_do_not_expose_secret_material() -> None:
    ref = QualifiedWorkspaceRef(
        WorkspaceDataSource.SERVER,
        "workspace-1",
        server_profile_id="profile-1",
        principal_id="principal-1",
    )
    row = normalize_server_readiness(
        ref=ref,
        status={
            "id": "source-1",
            "media_id": 12,
            "state": "failed",
            "status_reason": "api_key=secret-value",
            "readiness": {},
            "retry_eligible": True,
            "stale": False,
        },
    )

    assert row.detail == "Readiness diagnostic withheld."
    assert "secret-value" not in row.detail


NOW = "2026-08-24T12:00:00Z"


def _associated_operation(store, *, index=1, media_id=None, membership_id=None):
    operation = store.create(
        ResearchSourceOperation(
            operation_id=f"operation-{index}",
            idempotency_key=f"local:workspace-1:{index}",
            data_source=WorkspaceDataSource.LOCAL,
            workspace_id="workspace-1",
            canonical_item_type=CanonicalItemType.LOCAL_LIBRARY,
            desired_selected=True,
            created_at=NOW,
            updated_at=NOW,
        )
    )
    operation = store.advance_stage(
        operation.operation_id,
        stage=SourceOperationStage.CATALOG,
        status=SourceOperationStatus.SUCCEEDED,
        expected_revision=operation.revision,
        canonical_item_id=media_id or str(100 + index),
    )
    return store.advance_stage(
        operation.operation_id,
        stage=SourceOperationStage.ASSOCIATION,
        status=SourceOperationStatus.SUCCEEDED,
        expected_revision=operation.revision,
        workspace_source_id=membership_id or f"membership-{index}",
    )


class ReadinessAdapter:
    def __init__(self, rows):
        self.rows = list(rows)
        self.calls = []

    async def get_readiness(self, ref, *, source_ids=()):
        self.calls.append((ref, source_ids))
        row = self.rows.pop(0)
        return (row,)


def _operation_readiness(state, *, fts=False, vector=False):
    return SourceReadiness(
        ref=REF,
        source_id="membership-1",
        catalog_item_id="101",
        state=state,
        metadata_ready=True,
        text_ready=fts,
        fts_ready=fts,
        vector_ready=vector,
    )


@pytest.mark.asyncio
async def test_readiness_receipt_advances_optimistically_and_fts_only_succeeds(
    tmp_path,
) -> None:
    store = ResearchSourceOperationStore(WorkspaceDB(tmp_path / "workspace.sqlite"))
    operation = _associated_operation(store)
    adapter = ReadinessAdapter(
        [_operation_readiness(SourceReadinessState.FTS_READY, fts=True)]
    )
    coordinator = ResearchSourceReadinessCoordinator(
        operation_store=store,
        adapters={WorkspaceDataSource.LOCAL: adapter},
    )

    settled = await coordinator.resume(operation.operation_id)

    assert settled.readiness_status is SourceOperationStatus.SUCCEEDED
    assert settled.revision == operation.revision + 2
    assert adapter.calls == [(REF, ("membership-1",))]


@pytest.mark.asyncio
async def test_pending_indexing_stays_pending_for_restart_resume(tmp_path) -> None:
    store = ResearchSourceOperationStore(WorkspaceDB(tmp_path / "workspace.sqlite"))
    operation = _associated_operation(store)
    adapter = ReadinessAdapter([_operation_readiness(SourceReadinessState.INDEXING)])
    coordinator = ResearchSourceReadinessCoordinator(
        operation_store=store,
        adapters={WorkspaceDataSource.LOCAL: adapter},
    )

    pending = await coordinator.resume(operation.operation_id)

    assert pending == operation
    assert (
        store.get(operation.operation_id).readiness_status
        is SourceOperationStatus.PENDING
    )


@pytest.mark.asyncio
async def test_missing_server_media_keeps_association_identity_and_fails_unavailable(
    tmp_path,
) -> None:
    store = ResearchSourceOperationStore(WorkspaceDB(tmp_path / "workspace.sqlite"))
    server_ref = QualifiedWorkspaceRef(
        WorkspaceDataSource.SERVER,
        "workspace-1",
        server_profile_id="profile-1",
        principal_id="principal-1",
    )
    operation = store.create(
        ResearchSourceOperation(
            operation_id="operation-server-missing",
            idempotency_key="server:workspace-1:missing",
            data_source=WorkspaceDataSource.SERVER,
            workspace_id="workspace-1",
            server_profile_id="profile-1",
            principal_id="principal-1",
            canonical_item_type=CanonicalItemType.SERVER_MEDIA,
            desired_selected=True,
            created_at=NOW,
            updated_at=NOW,
        )
    )
    operation = store.advance_stage(
        operation.operation_id,
        stage=SourceOperationStage.CATALOG,
        status=SourceOperationStatus.SUCCEEDED,
        expected_revision=operation.revision,
        canonical_item_id="101",
    )
    operation = store.advance_stage(
        operation.operation_id,
        stage=SourceOperationStage.ASSOCIATION,
        status=SourceOperationStatus.SUCCEEDED,
        expected_revision=operation.revision,
        workspace_source_id="source-1",
    )
    adapter = ReadinessAdapter(
        [
            SourceReadiness(
                ref=server_ref,
                source_id="source-1",
                catalog_item_id=None,
                state=SourceReadinessState.UNAVAILABLE,
                retry_eligible=True,
                next_action="Restore or re-add source",
            )
        ]
    )

    settled = await ResearchSourceReadinessCoordinator(
        operation_store=store,
        adapters={WorkspaceDataSource.SERVER: adapter},
    ).resume(operation.operation_id)

    assert settled.readiness_status is SourceOperationStatus.FAILED
    assert settled.error_code == "source_unavailable"
    assert adapter.calls == [(server_ref, ("source-1",))]


@pytest.mark.asyncio
async def test_mismatched_server_readiness_leaves_receipt_pending_and_never_calls_local(
    tmp_path,
) -> None:
    store = ResearchSourceOperationStore(WorkspaceDB(tmp_path / "workspace.sqlite"))
    context = SimpleNamespace(
        active_server_id="profile-1",
        auth_token="test-token",
        credential_source="test",
        capabilities={
            "server_configured": True,
            "reachability": "reachable",
            "auth_state": "authenticated",
        },
    )
    principal_id = event_principal_id_from_active_context(context) or ""
    operation = store.create(
        ResearchSourceOperation(
            operation_id="operation-server-mismatch",
            idempotency_key="server:workspace-1:mismatch",
            data_source=WorkspaceDataSource.SERVER,
            workspace_id="workspace-1",
            server_profile_id="profile-1",
            principal_id=principal_id,
            canonical_item_type=CanonicalItemType.SERVER_MEDIA,
            desired_selected=True,
            created_at=NOW,
            updated_at=NOW,
        )
    )
    operation = store.advance_stage(
        operation.operation_id,
        stage=SourceOperationStage.CATALOG,
        status=SourceOperationStatus.SUCCEEDED,
        expected_revision=operation.revision,
        canonical_item_id="101",
    )
    operation = store.advance_stage(
        operation.operation_id,
        stage=SourceOperationStage.ASSOCIATION,
        status=SourceOperationStatus.SUCCEEDED,
        expected_revision=operation.revision,
        workspace_source_id="source-1",
    )

    class Provider:
        def get_active_context(self):
            return context

    class MismatchedServerService:
        async def get_workspace_capabilities(self, workspace_id):
            return {
                "workspace_id": workspace_id,
                "access_level": "owner",
                "allowed_actions": {
                    "inspect_sources": {"allowed": True, "reason_code": None}
                },
            }

        async def get_workspace_source_status(self, workspace_id):
            return {
                "workspace_id": "workspace-other",
                "sources": [],
                "summary": {},
            }

    class LocalSentinel:
        def __init__(self):
            self.calls = 0

        async def get_readiness(self, ref, *, source_ids=()):
            self.calls += 1
            raise AssertionError("Local readiness must not be consulted")

    local = LocalSentinel()
    server = ServerResearchWorkspaceAdapter(MismatchedServerService(), Provider())
    coordinator = ResearchSourceReadinessCoordinator(
        operation_store=store,
        adapters={
            WorkspaceDataSource.LOCAL: local,
            WorkspaceDataSource.SERVER: server,
        },
    )

    settled = await coordinator.resume(operation.operation_id)

    assert settled == operation
    assert store.get(operation.operation_id) == operation
    assert local.calls == 0


@pytest.mark.asyncio
async def test_nonidentity_readiness_refresh_failure_remains_terminal(tmp_path) -> None:
    store = ResearchSourceOperationStore(WorkspaceDB(tmp_path / "workspace.sqlite"))
    operation = _associated_operation(store)

    class FailingAdapter:
        async def get_readiness(self, ref, *, source_ids=()):
            raise RuntimeError("readiness service offline")

    settled = await ResearchSourceReadinessCoordinator(
        operation_store=store,
        adapters={WorkspaceDataSource.LOCAL: FailingAdapter()},
    ).resume(operation.operation_id)

    assert settled.readiness_status is SourceOperationStatus.FAILED
    assert settled.error_code == "readiness_refresh_failed"
    assert settled.revision == operation.revision + 2


@pytest.mark.asyncio
async def test_malformed_server_projection_settles_terminal_refresh_failure(
    tmp_path,
) -> None:
    store = ResearchSourceOperationStore(WorkspaceDB(tmp_path / "workspace.sqlite"))
    context = SimpleNamespace(
        active_server_id="profile-1",
        auth_token="test-token",
        credential_source="test",
        capabilities={
            "server_configured": True,
            "reachability": "reachable",
            "auth_state": "authenticated",
        },
    )
    principal_id = event_principal_id_from_active_context(context) or ""
    operation = store.create(
        ResearchSourceOperation(
            operation_id="operation-server-malformed",
            idempotency_key="server:workspace-1:malformed",
            data_source=WorkspaceDataSource.SERVER,
            workspace_id="workspace-1",
            server_profile_id="profile-1",
            principal_id=principal_id,
            canonical_item_type=CanonicalItemType.SERVER_MEDIA,
            desired_selected=True,
            created_at=NOW,
            updated_at=NOW,
        )
    )
    operation = store.advance_stage(
        operation.operation_id,
        stage=SourceOperationStage.CATALOG,
        status=SourceOperationStatus.SUCCEEDED,
        expected_revision=operation.revision,
        canonical_item_id="101",
    )
    operation = store.advance_stage(
        operation.operation_id,
        stage=SourceOperationStage.ASSOCIATION,
        status=SourceOperationStatus.SUCCEEDED,
        expected_revision=operation.revision,
        workspace_source_id="source-1",
    )

    class Provider:
        def get_active_context(self):
            return context

    class MalformedServerService:
        async def get_workspace_capabilities(self, workspace_id):
            return {
                "workspace_id": workspace_id,
                "access_level": "owner",
                "allowed_actions": {
                    "inspect_sources": {"allowed": True, "reason_code": None}
                },
            }

        async def get_workspace_source_status(self, workspace_id):
            return {
                "workspace_id": workspace_id,
                "sources": "not-a-list",
                "summary": {},
            }

    settled = await ResearchSourceReadinessCoordinator(
        operation_store=store,
        adapters={
            WorkspaceDataSource.SERVER: ServerResearchWorkspaceAdapter(
                MalformedServerService(), Provider()
            )
        },
    ).resume(operation.operation_id)

    assert settled.readiness_status is SourceOperationStatus.FAILED
    assert settled.error_code == "readiness_refresh_failed"


@pytest.mark.asyncio
async def test_local_readiness_receipt_converges_for_membership_after_row_100(
    tmp_path,
) -> None:
    database = WorkspaceDB(tmp_path / "workspace.sqlite")
    store = ResearchSourceOperationStore(database)
    registry = LocalWorkspaceRegistryService(database)
    registry.create_workspace(workspace_id="workspace-1", name="Research")
    for media_id in range(1, 101):
        registry.link_membership(
            "workspace-1", item_type="media", item_id=str(media_id), role="source"
        )
    target = registry.link_membership(
        "workspace-1", item_type="media", item_id="9999", role="source"
    )
    operation = store.create(
        ResearchSourceOperation(
            operation_id="operation-local-row-101",
            idempotency_key="local:workspace-1:row-101",
            data_source=WorkspaceDataSource.LOCAL,
            workspace_id="workspace-1",
            canonical_item_type=CanonicalItemType.LOCAL_LIBRARY,
            desired_selected=True,
            created_at=NOW,
            updated_at=NOW,
        )
    )
    operation = store.advance_stage(
        operation.operation_id,
        stage=SourceOperationStage.CATALOG,
        status=SourceOperationStatus.SUCCEEDED,
        expected_revision=operation.revision,
        canonical_item_id="9999",
    )
    operation = store.advance_stage(
        operation.operation_id,
        stage=SourceOperationStage.ASSOCIATION,
        status=SourceOperationStatus.SUCCEEDED,
        expected_revision=operation.revision,
        workspace_source_id=target.membership_id,
    )

    class TargetMediaScope:
        async def local_research_source_metadata(self, *, media_ids):
            assert media_ids == ("9999",)
            return {"9999": {"has_transcript": True, "fts_ready": True}}

    adapter = LocalResearchWorkspaceAdapter(
        registry, media_scope_service=TargetMediaScope()
    )

    settled = await ResearchSourceReadinessCoordinator(
        operation_store=store,
        adapters={WorkspaceDataSource.LOCAL: adapter},
    ).resume(operation.operation_id)

    assert settled.readiness_status is SourceOperationStatus.SUCCEEDED


@pytest.mark.asyncio
async def test_readiness_retry_only_rechecks_existing_association(tmp_path) -> None:
    store = ResearchSourceOperationStore(WorkspaceDB(tmp_path / "workspace.sqlite"))
    operation = _associated_operation(store)
    failed = SourceReadiness(
        ref=REF,
        source_id="membership-1",
        catalog_item_id="101",
        state=SourceReadinessState.FAILED,
        next_action="Re-add source",
    )
    ready = _operation_readiness(
        SourceReadinessState.VECTOR_READY, fts=True, vector=True
    )
    adapter = ReadinessAdapter([failed, ready])
    coordinator = ResearchSourceReadinessCoordinator(
        operation_store=store,
        adapters={WorkspaceDataSource.LOCAL: adapter},
    )
    first = await coordinator.resume(operation.operation_id)

    retried = await coordinator.retry(operation.operation_id)

    assert first.readiness_status is SourceOperationStatus.FAILED
    assert first.error_code == "source_readiness_failed"
    assert retried.catalog_status is SourceOperationStatus.SUCCEEDED
    assert retried.association_status is SourceOperationStatus.SUCCEEDED
    assert retried.readiness_status is SourceOperationStatus.SUCCEEDED
    assert [call[1] for call in adapter.calls] == [
        ("membership-1",),
        ("membership-1",),
    ]


def test_readiness_actionable_query_filters_before_limit_and_rejects_bool(
    tmp_path,
) -> None:
    store = ResearchSourceOperationStore(WorkspaceDB(tmp_path / "workspace.sqlite"))
    for index in range(1, 56):
        operation = _associated_operation(store, index=index)
        store.advance_stage(
            operation.operation_id,
            stage=SourceOperationStage.READINESS,
            status=SourceOperationStatus.SUCCEEDED,
            expected_revision=operation.revision,
        )
    pending_56 = _associated_operation(store, index=56)
    pending_57 = _associated_operation(store, index=57)

    page = store.list_readiness_actionable(limit=2)

    assert [operation.operation_id for operation in page] == [
        pending_56.operation_id,
        pending_57.operation_id,
    ]
    with pytest.raises(ValueError, match="limit"):
        store.list_readiness_actionable(limit=True)


@pytest.mark.asyncio
async def test_association_scheduler_chains_readiness_and_routes_readiness_retry(
    tmp_path,
) -> None:
    store = ResearchSourceOperationStore(WorkspaceDB(tmp_path / "workspace.sqlite"))
    operation = _associated_operation(store)

    class AssociationCoordinator:
        def __init__(self):
            self.calls = []

        async def resume(self, operation_id):
            self.calls.append(("resume", operation_id))
            return store.get(operation_id)

        async def retry(self, operation_id, *, stage):
            self.calls.append(("retry", operation_id, stage))
            return store.get(operation_id)

    class ReadinessCoordinator:
        def __init__(self):
            self.calls = []

        async def resume(self, operation_id):
            self.calls.append(("resume", operation_id))
            return store.get(operation_id)

        async def retry(self, operation_id):
            self.calls.append(("retry", operation_id))
            return store.get(operation_id)

        async def resume_incomplete(self, *, limit):
            self.calls.append(("startup", limit))

    association = AssociationCoordinator()
    readiness = ReadinessCoordinator()
    scheduler = ResearchSourceAssociationScheduler(
        coordinator=association,
        operation_store=store,
        readiness_coordinator=readiness,
    )

    await scheduler.resume(operation.operation_id)
    await scheduler.retry(operation.operation_id, stage=SourceOperationStage.READINESS)
    await scheduler.resume_readiness_incomplete(limit=17)

    assert association.calls == [("resume", operation.operation_id)]
    assert readiness.calls == [
        ("resume", operation.operation_id),
        ("retry", operation.operation_id),
        ("startup", 17),
    ]


@pytest.mark.asyncio
async def test_startup_orders_bounded_association_before_bounded_readiness() -> None:
    trace = []

    class StartupStore:
        def list_association_actionable(self, *, limit):
            trace.append(("association", limit))
            return ()

    class AssociationCoordinator:
        async def resume(self, operation_id):
            raise AssertionError("no association rows were returned")

    class ReadinessCoordinator:
        async def resume_incomplete(self, *, limit):
            trace.append(("readiness", limit))

    scheduler = ResearchSourceAssociationScheduler(
        coordinator=AssociationCoordinator(),
        operation_store=StartupStore(),
        readiness_coordinator=ReadinessCoordinator(),
    )

    await scheduler.resume_startup(association_limit=13, readiness_limit=17)

    assert trace == [("association", 13), ("readiness", 17)]


@pytest.mark.asyncio
async def test_readiness_startup_resume_reports_each_isolated_failure() -> None:
    """The readiness fan-out must leave a diagnostic for a swallowed failure.

    Same shape as the association scheduler's: `asyncio.gather(...,
    return_exceptions=True)` with the result list unbound, in a module with
    zero logger calls (tier-2 S13 P3).
    """

    from loguru import logger

    coordinator = ResearchSourceReadinessCoordinator(
        operation_store=SimpleNamespace(
            list_readiness_actionable=lambda **kwargs: (
                SimpleNamespace(operation_id="op-broken"),
                SimpleNamespace(operation_id="op-fine"),
            )
        ),
        adapters={},
    )

    async def resume(operation_id: str) -> None:
        if operation_id == "op-broken":
            raise RuntimeError("readiness receipt is unreadable")

    coordinator.resume = resume  # type: ignore[method-assign]

    messages: list[str] = []
    sink = logger.add(messages.append, level="DEBUG", format="{message}")
    try:
        await coordinator.resume_incomplete()
    finally:
        logger.remove(sink)

    reported = [message for message in messages if "op-broken" in message]
    assert reported, messages
    assert "RuntimeError" in reported[0]
    assert "unreadable" not in reported[0]
    assert not [message for message in messages if "op-fine" in message]


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_real_local_source_receipt_tracks_fts_trash_restore_and_missing(tmp_path):
    from tldw_chatbook.DB.Client_Media_DB_v2 import MediaDatabase
    from tldw_chatbook.Media.local_media_reading_service import LocalMediaReadingService
    from tldw_chatbook.Media.media_reading_scope_service import MediaReadingScopeService

    media = MediaDatabase(":memory:", client_id="owner")
    registry = LocalWorkspaceRegistryService(WorkspaceDB(tmp_path / "workspace.sqlite"))
    registry.create_workspace(workspace_id=REF.workspace_id, name="Research")
    store = ResearchSourceOperationStore(registry.db)
    items = {}
    for term in ("quartz", "opal", "granite", "slate"):
        content = term + " transcript"
        media_id, _, _ = media.add_media_with_keywords(
            title=term,
            media_type="document",
            content=content,
            chunks=[{"text": content, "metadata": {}}] if term == "slate" else None,
        )
        items[term] = registry.link_membership(
            REF.workspace_id, item_type="media", item_id=str(media_id), title=term
        )
    conn = media.get_connection()
    quartz = items["quartz"]
    assert conn.execute(
        "SELECT rowid FROM media_fts WHERE media_fts MATCH 'quartz'"
    ).fetchone()[0] == int(quartz.item_id)
    assert conn.execute(
        "SELECT m.chunking_status FROM media_fts JOIN Media m ON m.id = media_fts.rowid "
        "WHERE media_fts MATCH 'slate' AND EXISTS "
        "(SELECT 1 FROM UnvectorizedMediaChunks c WHERE c.media_id = m.id)"
    ).fetchone()[0] == "completed"
    conn.execute(
        "INSERT INTO media_fts(media_fts, rowid, title, content) VALUES ('delete', ?, ?, ?)",
        (int(items["opal"].item_id), "opal", "opal transcript"),
    )
    conn.execute(
        "UPDATE Media SET vector_processing = 1, version = version + 1 WHERE id = ?",
        (int(items["granite"].item_id),),
    )
    conn.commit()
    registry.link_membership(
        REF.workspace_id, item_type="media", item_id="999", title="Missing"
    )
    scope = MediaReadingScopeService(LocalMediaReadingService(media), None)
    adapter = LocalResearchWorkspaceAdapter(registry, media_scope_service=scope)
    page = await adapter.list_sources(REF)
    assert {row.title for row in page.items if row.ready} == {"quartz", "granite", "slate"}
    states = {row.catalog_item_id: row for row in await adapter.get_readiness(REF)}
    assert states[quartz.item_id].state is SourceReadinessState.FTS_READY
    assert states[items["slate"].item_id].state is SourceReadinessState.FTS_READY
    assert not states[items["opal"].item_id].fts_ready
    assert states["999"].state is SourceReadinessState.UNAVAILABLE
    assert states[items["granite"].item_id].state is SourceReadinessState.VECTOR_READY
    assert effective_source_ids(
        page.desired_source_ids, tuple(states.values()), mode=RetrievalMode.HYBRID
    ) == (items["granite"].item_id,)
    from textual.widgets import Select, Static
    from Tests.UI.test_research_sources_region import _SourcesHarness
    from tldw_chatbook.UI.Research_Workspace_Modules.sources_region import (
        ResearchSourcesRegion,
    )

    app = _SourcesHarness()
    async with app.run_test() as pilot:
        await pilot.pause()
        region = app.query_one(ResearchSourcesRegion)
        region.sync_workspace(
            page,
            readiness=tuple(states.values()),
            capabilities={},
            folders=(),
            operations=(),
        )
        region.query_one("#research-source-filter-status", Select).value = "ready"
        await pilot.pause()
        from tldw_chatbook.UI.Research_Workspace_Modules.source_list import _ResearchSourceRowSlot

        shown = {
            str(label.render())
            for row in region.query(_ResearchSourceRowSlot) if row.display
            for label in row.query(Static) if (label.id or "").startswith("research-source-row-title-")
        }
        assert any("quartz" in title for title in shown), shown
        assert not any("opal" in title or "Missing" in title for title in shown), shown
    op = _associated_operation(
        store, media_id=quartz.item_id, membership_id=quartz.membership_id
    )
    coordinator = ResearchSourceReadinessCoordinator(
        operation_store=store, adapters={WorkspaceDataSource.LOCAL: adapter}
    )
    assert (
        await coordinator.resume(op.operation_id)
    ).readiness_status is SourceOperationStatus.SUCCEEDED
    assert (
        store.get(op.operation_id).readiness_status is SourceOperationStatus.SUCCEEDED
    )
    assert media.mark_as_trash(int(quartz.item_id))
    trashed = await adapter.get_readiness(REF, source_ids=(quartz.membership_id,))
    assert trashed[0].state is SourceReadinessState.UNAVAILABLE
    assert "restore" in trashed[0].next_action.lower()
    assert (
        effective_source_ids((quartz.item_id,), trashed, mode=RetrievalMode.FTS) == ()
    )
    assert media.restore_from_trash(int(quartz.item_id))
    restored = await adapter.get_readiness(REF, source_ids=(quartz.membership_id,))
    assert restored[0].fts_ready
    media.close_connection()
    registry.db.close()


@pytest.mark.parametrize("body_size", [131072, 1048576])
def test_source_metadata_reads_presence_below_sqlites_body_byte_limit(body_size):
    import sqlite3

    from tldw_chatbook.DB.Client_Media_DB_v2 import MediaDatabase

    media = MediaDatabase(":memory:", client_id="owner")
    try:
        ids = []
        for index, content in enumerate(("", " ", "字" * body_size)):
            media_id, _, _ = media.add_media_with_keywords(
                title=f"Item {index}", media_type="document", content=content
            )
            ids.append(str(media_id))
        conn = media.get_connection()
        # These bodies exceed the engine's limit for a materialized SQLite value.
        old_limit = conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 8192)
        try:
            rows = media.research_source_metadata(ids)
        finally:
            conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, old_limit)
        assert [bool(rows[key]["has_transcript"]) for key in ids] == [False, True, True]
    finally:
        media.close_connection()


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
@pytest.mark.parametrize("size", [25, 100])
async def test_real_local_source_refresh_reads_two_metadata_pages_and_preview_body(
    tmp_path, size, monkeypatch
):
    from tldw_chatbook.DB.Client_Media_DB_v2 import MediaDatabase
    from tldw_chatbook.Media.local_media_reading_service import LocalMediaReadingService
    from tldw_chatbook.Media.media_reading_scope_service import MediaReadingScopeService

    media = MediaDatabase(":memory:", client_id="owner")
    registry = LocalWorkspaceRegistryService(WorkspaceDB(tmp_path / "workspace.sqlite"))
    registry.create_workspace(workspace_id=REF.workspace_id, name="Research")
    for index in range(size):
        media_id, _, _ = media.add_media_with_keywords(
            title=f"Source {index}",
            media_type="document",
            content=f"{index} " + "a" * 131072,
        )
        registry.link_membership(
            REF.workspace_id, item_type="media", item_id=str(media_id)
        )
    service = LocalMediaReadingService(media)
    adapter = LocalResearchWorkspaceAdapter(
        registry, media_scope_service=MediaReadingScopeService(service, None)
    )
    statements = []
    media.get_connection().set_trace_callback(statements.append)
    with monkeypatch.context() as patch:
        for name in ("get_media_detail", "get_reading_progress"):
            patch.setattr(
                service,
                name,
                lambda *args: pytest.fail("requested full detail or reading progress"),
            )
        patch.setattr(
            media,
            "get_media_read_it_later_state",
            lambda *args: pytest.fail("requested Read Later"),
        )
        page = await adapter.list_sources(REF, limit=size)
        readiness = await adapter.get_readiness(
            REF, source_ids=tuple(item.source_id for item in page.items)
        )
    media.get_connection().set_trace_callback(None)
    reads = [sql for sql in statements if sql.lstrip().upper().startswith("SELECT")]
    assert len(reads) == 2
    assert len(page.desired_source_ids) == len(readiness) == size
    assert all(item.fts_ready and not item.vector_ready for item in readiness)
    preview = await adapter.preview_source(REF, page.items[0].source_id)
    assert "aaaa" in preview.text
    media.close_connection()
    registry.db.close()
