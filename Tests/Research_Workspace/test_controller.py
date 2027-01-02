from __future__ import annotations

import asyncio

import pytest

from tldw_chatbook.DB.Workspace_DB import WorkspaceDB
from tldw_chatbook.Research_Workspace.contracts import (
    BoundedPageResult,
    CapabilityUnavailableError,
    QualifiedWorkspaceRef,
    ResearchCatalogItem,
    ResearchCapability,
    ResearchSourcePreview,
    ResearchSourcePage,
    ResearchSourceSummary,
    ResearchWorkspaceSummary,
    SourceSelectionResult,
    SourceReadiness,
    SourceReadinessState,
    WorkspaceDataSource,
)
from tldw_chatbook.Research_Workspace.controller import ResearchWorkspaceController
from tldw_chatbook.Research_Workspace.local_adapter import (
    LocalResearchWorkspaceAdapter,
)
from tldw_chatbook.Research_Workspace.source_operations import (
    CanonicalItemType,
    ResearchSourceOperation,
)
from tldw_chatbook.Workspaces import LocalWorkspaceRegistryService


class DeferredPort:
    def __init__(self) -> None:
        self.results: dict[QualifiedWorkspaceRef, asyncio.Future] = {}

    async def get_workspace(self, ref: QualifiedWorkspaceRef):
        future = asyncio.get_running_loop().create_future()
        self.results[ref] = future
        return await future


class DeferredCatalogPort:
    def __init__(self) -> None:
        self.results: list[asyncio.Future] = []

    async def list_workspaces(self, *, include_archived: bool = False):
        future = asyncio.get_running_loop().create_future()
        self.results.append(future)
        return await future


class DeferredSourcePort:
    def __init__(self) -> None:
        self.source_results: list[asyncio.Future] = []
        self.catalog_results: list[asyncio.Future] = []
        self.readiness_results: list[asyncio.Future] = []
        self.preview_results: list[asyncio.Future] = []
        self.selection_results: list[asyncio.Future] = []
        self.capability_results: list[asyncio.Future] = []
        self.attach_results: list[asyncio.Future] = []
        self.attach_refs: list[QualifiedWorkspaceRef] = []

    async def list_sources(self, ref, *, limit=100, offset=0):
        future = asyncio.get_running_loop().create_future()
        self.source_results.append(future)
        return await future

    async def search_catalog(
        self,
        ref,
        *,
        query="",
        source_types=(),
        sort_by="updated_desc",
        limit=25,
        offset=0,
    ):
        future = asyncio.get_running_loop().create_future()
        self.catalog_results.append(future)
        return await future

    async def get_readiness(self, ref, *, source_ids=()):
        future = asyncio.get_running_loop().create_future()
        self.readiness_results.append(future)
        return await future

    async def preview_source(self, ref, source_id, *, max_chars=3000, snippet_limit=3):
        future = asyncio.get_running_loop().create_future()
        self.preview_results.append(future)
        return await future

    async def set_selected_scope(self, ref, source_ids):
        future = asyncio.get_running_loop().create_future()
        self.selection_results.append(future)
        return await future

    async def capabilities(self, ref):
        future = asyncio.get_running_loop().create_future()
        self.capability_results.append(future)
        return await future

    async def attach_existing(self, ref, **kwargs):
        self.attach_refs.append(ref)
        future = asyncio.get_running_loop().create_future()
        self.attach_results.append(future)
        return await future


def local_ref(workspace_id: str) -> QualifiedWorkspaceRef:
    return QualifiedWorkspaceRef(WorkspaceDataSource.LOCAL, workspace_id)


def local_source(
    ref: QualifiedWorkspaceRef,
    source_id: str,
    *,
    catalog_item_id: str,
    selected: bool,
) -> ResearchSourceSummary:
    return ResearchSourceSummary(
        ref=ref,
        source_id=source_id,
        catalog_item_id=catalog_item_id,
        title=f"Source {catalog_item_id}",
        source_type="media",
        selected=selected,
    )


def local_operation(ref: QualifiedWorkspaceRef) -> ResearchSourceOperation:
    return ResearchSourceOperation(
        operation_id="operation-1",
        idempotency_key="workspace-one-catalog-7",
        data_source=ref.data_source,
        workspace_id=ref.workspace_id,
        canonical_item_type=CanonicalItemType.LOCAL_LIBRARY,
        desired_selected=True,
        created_at="2026-08-24T10:00:00Z",
        updated_at="2026-08-24T10:00:00Z",
    )


@pytest.mark.asyncio
async def test_capability_and_attach_results_are_fenced_to_captured_workspace() -> None:
    port = DeferredSourcePort()
    controller = ResearchWorkspaceController({WorkspaceDataSource.LOCAL: port})
    old_ref = local_ref("old")
    controller.select_workspace(old_ref, capability_revision="cap-1")

    capability_request = asyncio.create_task(controller.refresh_selected_capabilities())
    attach_request = asyncio.create_task(
        controller.attach_selected_existing(
            catalog_item_id="7", idempotency_key="workspace-one-catalog-7"
        )
    )
    await asyncio.sleep(0)
    controller.select_workspace(local_ref("new"), capability_revision="cap-2")
    port.capability_results[0].set_result(
        {
            "list_sources": ResearchCapability(
                available=True,
                reason_code="available",
                user_message="Sources available.",
                owner="local",
                capability_revision="cap-1",
            )
        }
    )
    port.attach_results[0].set_result(local_operation(old_ref))

    assert await capability_request is False
    assert await attach_request is None
    assert controller.visible_capabilities == {}


@pytest.mark.asyncio
async def test_explicit_attach_uses_captured_ref_after_visible_workspace_changes() -> (
    None
):
    port = DeferredSourcePort()
    controller = ResearchWorkspaceController({WorkspaceDataSource.LOCAL: port})
    captured_ref = local_ref("captured")
    controller.select_workspace(local_ref("visible"), capability_revision="cap-2")

    request = asyncio.create_task(
        controller.attach_existing(
            captured_ref,
            catalog_item_id="7",
            idempotency_key="captured-catalog-7",
        )
    )
    await asyncio.sleep(0)
    operation = local_operation(captured_ref)
    port.attach_results[0].set_result(operation)

    assert await request == operation
    assert port.attach_refs == [captured_ref]
    assert controller.selected_ref == local_ref("visible")


@pytest.mark.asyncio
async def test_select_all_sources_reads_every_bounded_owner_page() -> None:
    class OwnerPort:
        def __init__(self) -> None:
            self.offsets: list[int] = []
            self.selected: tuple[str, ...] = ()

        async def list_sources(self, ref, *, limit=100, offset=0):
            self.offsets.append(offset)
            stop = min(offset + limit, 101)
            items = tuple(
                local_source(
                    ref,
                    f"membership-{index}",
                    catalog_item_id=str(index),
                    selected=False,
                )
                for index in range(offset + 1, stop + 1)
            )
            return ResearchSourcePage(
                items=items,
                limit=limit,
                offset=offset,
                total=101,
                has_more=stop < 101,
            )

        async def set_selected_scope(self, ref, source_ids):
            self.selected = source_ids
            return SourceSelectionResult(ref=ref, desired_source_ids=source_ids)

    port = OwnerPort()
    controller = ResearchWorkspaceController({WorkspaceDataSource.LOCAL: port})
    controller.select_workspace(local_ref("one"), capability_revision="cap-1")

    assert await controller.select_all_sources() is True
    assert port.offsets == [0, 100]
    assert port.selected == tuple(str(index) for index in range(1, 102))
    assert controller.desired_source_ids == port.selected


@pytest.mark.asyncio
async def test_move_source_fetches_exact_owner_order_before_reorder() -> None:
    class OwnerPort:
        def __init__(self) -> None:
            self.offsets: list[int] = []
            self.reorders: list[tuple[str, ...]] = []

        async def list_sources(self, ref, *, limit=100, offset=0):
            self.offsets.append(offset)
            stop = min(offset + limit, 26)
            items = tuple(
                local_source(
                    ref,
                    f"membership-{index}",
                    catalog_item_id=str(index),
                    selected=False,
                )
                for index in range(offset + 1, stop + 1)
            )
            return ResearchSourcePage(
                items=items,
                limit=limit,
                offset=offset,
                total=26,
                has_more=stop < 26,
            )

        async def reorder_sources(self, ref, ordered_source_ids):
            self.reorders.append(ordered_source_ids)
            return tuple(
                local_source(
                    ref,
                    source_id,
                    catalog_item_id=source_id.removeprefix("membership-"),
                    selected=False,
                )
                for source_id in ordered_source_ids
            )

    port = OwnerPort()
    controller = ResearchWorkspaceController({WorkspaceDataSource.LOCAL: port})
    controller.select_workspace(local_ref("one"), capability_revision="cap-1")

    assert await controller.move_selected_source("membership-26", delta=-1) is True
    assert port.offsets == [0]
    assert port.reorders[0][-2:] == ("membership-26", "membership-25")
    assert len(port.reorders[0]) == 26


@pytest.mark.asyncio
async def test_move_source_refuses_owner_over_reorder_bound_without_mutation() -> None:
    class OversizedOwnerPort:
        def __init__(self) -> None:
            self.reorders = 0

        async def list_sources(self, ref, *, limit=100, offset=0):
            return ResearchSourcePage(items=(), limit=limit, total=101, has_more=True)

        async def reorder_sources(self, ref, ordered_source_ids):
            self.reorders += 1
            return ()

    port = OversizedOwnerPort()
    controller = ResearchWorkspaceController({WorkspaceDataSource.LOCAL: port})
    controller.select_workspace(local_ref("one"), capability_revision="cap-1")

    with pytest.raises(ValueError, match="bounded reorder limit"):
        await controller.move_selected_source("membership-1", delta=1)

    assert port.reorders == 0


def test_context_revision_increases_for_each_selection_and_capability_refresh() -> None:
    controller = ResearchWorkspaceController({})

    first = controller.select_workspace(local_ref("one"), capability_revision="a")
    second = controller.select_workspace(local_ref("two"), capability_revision="a")
    third = controller.set_capability_revision("b")

    assert (first, second, third) == (1, 2, 3)


def test_selecting_the_open_workspace_again_keeps_its_running_work_current() -> None:
    controller = ResearchWorkspaceController({})
    revision = controller.select_workspace(local_ref("one"))
    running = controller.capture_request()

    assert controller.select_workspace(local_ref("one")) == revision
    assert controller.is_current_request(running)

    controller.select_workspace(local_ref("one"), capability_revision="b")
    assert not controller.is_current_request(running)


@pytest.mark.asyncio
async def test_explicit_capability_preflight_uses_captured_owner_projection() -> None:
    unavailable = ResearchCapability(
        False,
        "viewer_forbidden",
        "Viewers cannot add sources.",
        "server",
        recovery_action="Ask an owner or editor for access.",
    )

    class Port:
        async def capabilities(self, ref):
            return {"attach_existing": unavailable}

    ref = local_ref("one")
    controller = ResearchWorkspaceController({WorkspaceDataSource.LOCAL: Port()})
    controller.select_workspace(ref)

    with pytest.raises(CapabilityUnavailableError) as caught:
        await controller.require_workspace_capability(ref, "attach_existing")

    assert caught.value.capability is unavailable


def test_controller_rejects_result_for_a_different_captured_ref() -> None:
    controller = ResearchWorkspaceController({})
    ref = local_ref("one")
    controller.select_workspace(ref, capability_revision="a")
    capture = controller.capture_request()

    with pytest.raises(ValueError, match="mismatched workspace ref"):
        controller.accept_workspace_result(
            capture,
            ResearchWorkspaceSummary(ref=local_ref("two"), name="Wrong"),
        )


@pytest.mark.asyncio
async def test_stale_result_updates_owner_cache_but_not_visible_state() -> None:
    port = DeferredPort()
    controller = ResearchWorkspaceController({WorkspaceDataSource.LOCAL: port})
    old_ref = local_ref("old")
    new_ref = local_ref("new")
    controller.select_workspace(old_ref, capability_revision="old-cap")

    old_request = asyncio.create_task(controller.refresh_selected_workspace())
    await asyncio.sleep(0)
    controller.select_workspace(new_ref, capability_revision="new-cap")
    new_request = asyncio.create_task(controller.refresh_selected_workspace())
    await asyncio.sleep(0)

    port.results[new_ref].set_result(ResearchWorkspaceSummary(ref=new_ref, name="New"))
    assert await new_request is True
    port.results[old_ref].set_result(ResearchWorkspaceSummary(ref=old_ref, name="Old"))
    assert await old_request is False

    assert controller.visible_workspace == ResearchWorkspaceSummary(
        ref=new_ref, name="New"
    )
    assert controller.canonical_workspace(old_ref) == ResearchWorkspaceSummary(
        ref=old_ref, name="Old"
    )


@pytest.mark.asyncio
async def test_unreadable_local_storage_becomes_recovery(tmp_path) -> None:
    db = WorkspaceDB(tmp_path / "workspaces.sqlite")
    with db.connection() as conn:
        conn.execute("DROP TABLE workspace_records")
        conn.commit()
    port = LocalResearchWorkspaceAdapter(LocalWorkspaceRegistryService(db))
    controller = ResearchWorkspaceController({WorkspaceDataSource.LOCAL: port})
    try:
        state = await controller.refresh_workspace_catalog()
    finally:
        db.close()

    assert state.workspaces == ()
    assert state.recovery is not None and not state.recovery.available
    assert "storage" in state.recovery.user_message
    assert controller.is_current_catalog_state(state)


@pytest.mark.asyncio
async def test_catalog_generation_rejects_old_local_result_after_authority_aba() -> (
    None
):
    port = DeferredCatalogPort()
    controller = ResearchWorkspaceController({WorkspaceDataSource.LOCAL: port})

    old_request = asyncio.create_task(controller.refresh_workspace_catalog())
    await asyncio.sleep(0)
    controller.select_data_source(WorkspaceDataSource.SERVER)
    controller.select_data_source(WorkspaceDataSource.LOCAL)
    new_request = asyncio.create_task(controller.refresh_workspace_catalog())
    await asyncio.sleep(0)

    new_workspace = ResearchWorkspaceSummary(ref=local_ref("new"), name="New")
    port.results[1].set_result((new_workspace,))
    await new_request
    assert controller.catalog_state is not None
    assert controller.catalog_state.workspaces == (new_workspace,)

    old_workspace = ResearchWorkspaceSummary(ref=local_ref("old"), name="Old")
    port.results[0].set_result((old_workspace,))
    await old_request

    assert controller.catalog_state is not None
    assert controller.catalog_state.workspaces == (new_workspace,)


@pytest.mark.asyncio
async def test_source_generation_rejects_old_same_ref_result_after_workspace_aba() -> (
    None
):
    port = DeferredSourcePort()
    controller = ResearchWorkspaceController({WorkspaceDataSource.LOCAL: port})
    ref = local_ref("same")
    controller.select_workspace(ref, capability_revision="cap-1")

    old_request = asyncio.create_task(controller.refresh_selected_sources())
    await asyncio.sleep(0)
    controller.select_workspace(local_ref("other"), capability_revision="cap-2")
    controller.select_workspace(ref, capability_revision="cap-1")
    new_request = asyncio.create_task(controller.refresh_selected_sources())
    await asyncio.sleep(0)

    new_source = local_source(ref, "membership-new", catalog_item_id="2", selected=True)
    port.source_results[1].set_result(
        ResearchSourcePage(
            items=(new_source,),
            limit=100,
            total=1,
            desired_source_ids=("2",),
        )
    )
    assert await new_request is True

    old_source = local_source(
        ref, "membership-old", catalog_item_id="1", selected=False
    )
    port.source_results[0].set_result(
        ResearchSourcePage(items=(old_source,), limit=100, total=1)
    )
    assert await old_request is False

    assert controller.visible_source_page.items == (new_source,)
    assert controller.canonical_source(ref, "membership-old") is None


@pytest.mark.asyncio
async def test_old_readiness_and_preview_cannot_repaint_after_capability_change() -> (
    None
):
    port = DeferredSourcePort()
    controller = ResearchWorkspaceController({WorkspaceDataSource.LOCAL: port})
    ref = local_ref("one")
    controller.select_workspace(ref, capability_revision="cap-1")

    readiness_request = asyncio.create_task(controller.refresh_selected_readiness())
    preview_request = asyncio.create_task(
        controller.preview_selected_source("membership-1")
    )
    await asyncio.sleep(0)
    controller.set_capability_revision("cap-2")

    readiness = SourceReadiness(
        ref=ref,
        source_id="membership-1",
        catalog_item_id="1",
        state=SourceReadinessState.FTS_READY,
        text_ready=True,
        fts_ready=True,
    )
    preview = ResearchSourcePreview(
        ref=ref,
        source_id="membership-1",
        catalog_item_id="1",
        preview_mode="text",
        text="old",
    )
    port.readiness_results[0].set_result((readiness,))
    port.preview_results[0].set_result(preview)

    assert await readiness_request is False
    assert await preview_request is False
    assert controller.visible_readiness == ()
    assert controller.visible_preview is None


@pytest.mark.asyncio
async def test_missing_media_preview_is_cached_by_association_identity() -> None:
    class PreviewPort:
        async def preview_source(
            self, ref, source_id, *, max_chars=3000, snippet_limit=3
        ):
            return ResearchSourcePreview(
                ref=ref,
                source_id=source_id,
                catalog_item_id=None,
                preview_mode="missing_media",
            )

    ref = QualifiedWorkspaceRef(
        WorkspaceDataSource.SERVER,
        "workspace-1",
        server_profile_id="profile-1",
    )
    controller = ResearchWorkspaceController(
        {WorkspaceDataSource.SERVER: PreviewPort()}
    )
    controller.select_workspace(ref, capability_revision="cap-1")

    assert await controller.preview_selected_source("source-1") is True

    assert controller.visible_preview.catalog_item_id is None
    assert controller.canonical_source_preview(ref, "source-1") == (
        controller.visible_preview
    )


@pytest.mark.asyncio
async def test_selection_reconciliation_supersedes_older_source_refresh() -> None:
    port = DeferredSourcePort()
    controller = ResearchWorkspaceController({WorkspaceDataSource.LOCAL: port})
    ref = local_ref("one")
    controller.select_workspace(ref, capability_revision="cap-1")

    old_refresh = asyncio.create_task(controller.refresh_selected_sources())
    await asyncio.sleep(0)
    selection = asyncio.create_task(controller.set_selected_scope(("2",)))
    await asyncio.sleep(0)

    selected = local_source(ref, "membership-2", catalog_item_id="2", selected=True)
    port.selection_results[0].set_result(
        SourceSelectionResult(
            ref=ref,
            desired_source_ids=("2",),
            sources=(selected,),
        )
    )
    assert await selection is True
    assert controller.desired_source_ids == ("2",)

    stale = local_source(ref, "membership-2", catalog_item_id="2", selected=False)
    port.source_results[0].set_result(
        ResearchSourcePage(items=(stale,), limit=100, total=1)
    )
    assert await old_refresh is False
    assert controller.visible_source_page is None
    assert controller.canonical_source(ref, "membership-2") == selected
    assert controller.desired_source_ids == ("2",)


@pytest.mark.asyncio
async def test_source_page_uses_exact_owner_selection_not_visible_rows() -> None:
    """Changing pages must not replace the workspace-wide desired selection."""

    class OwnerPagePort:
        async def list_sources(self, ref, *, limit=100, offset=0):
            catalog_id = "101" if offset else "1"
            return ResearchSourcePage(
                items=(
                    local_source(
                        ref,
                        f"membership-{catalog_id}",
                        catalog_item_id=catalog_id,
                        selected=offset == 100,
                    ),
                ),
                limit=limit,
                offset=offset,
                total=101,
                has_more=offset == 0,
                desired_source_ids=("101",),
            )

    ref = local_ref("one")
    controller = ResearchWorkspaceController(
        {WorkspaceDataSource.LOCAL: OwnerPagePort()}
    )
    controller.select_workspace(ref, capability_revision="cap-1")

    assert await controller.refresh_selected_sources(limit=1, offset=0) is True
    assert controller.desired_source_ids == ("101",)
    assert await controller.refresh_selected_sources(limit=1, offset=100) is True
    assert controller.desired_source_ids == ("101",)
    assert controller.visible_source_page.offset == 100
    assert controller.canonical_source(ref, "membership-1") is not None
    assert controller.canonical_source(ref, "membership-101") is not None


@pytest.mark.asyncio
async def test_selection_completion_invalidates_refresh_started_during_owner_write() -> (
    None
):
    """A refresh started mid-write must not repaint pre-write owner state."""

    port = DeferredSourcePort()
    controller = ResearchWorkspaceController({WorkspaceDataSource.LOCAL: port})
    ref = local_ref("one")
    controller.select_workspace(ref, capability_revision="cap-1")

    selection = asyncio.create_task(controller.set_selected_scope(("2",)))
    await asyncio.sleep(0)
    refresh = asyncio.create_task(controller.refresh_selected_sources())
    await asyncio.sleep(0)

    selected = local_source(ref, "membership-2", catalog_item_id="2", selected=True)
    port.selection_results[0].set_result(
        SourceSelectionResult(
            ref=ref,
            desired_source_ids=("2",),
            sources=(selected,),
        )
    )
    assert await selection is True

    stale = local_source(ref, "membership-1", catalog_item_id="1", selected=True)
    port.source_results[0].set_result(
        ResearchSourcePage(
            items=(stale,),
            limit=100,
            total=1,
            desired_source_ids=("1",),
        )
    )

    assert await refresh is False
    assert controller.desired_source_ids == ("2",)
    assert controller.canonical_source(ref, "membership-1") is None


@pytest.mark.asyncio
async def test_selection_of_row_101_preserves_the_current_visible_page() -> None:
    class ImmediatePort:
        async def list_sources(self, ref, *, limit=100, offset=0):
            first_page = tuple(
                local_source(
                    ref,
                    f"membership-{index}",
                    catalog_item_id=str(index),
                    selected=False,
                )
                for index in range(1, 101)
            )
            return ResearchSourcePage(
                items=first_page,
                limit=100,
                total=101,
                has_more=True,
                desired_source_ids=(),
            )

        async def set_selected_scope(self, ref, source_ids):
            return SourceSelectionResult(
                ref=ref,
                desired_source_ids=("101",),
                sources=(
                    local_source(
                        ref,
                        "membership-101",
                        catalog_item_id="101",
                        selected=True,
                    ),
                ),
            )

    ref = local_ref("one")
    controller = ResearchWorkspaceController(
        {WorkspaceDataSource.LOCAL: ImmediatePort()}
    )
    controller.select_workspace(ref, capability_revision="cap-1")
    assert await controller.refresh_selected_sources() is True
    visible_before = controller.visible_source_page

    assert await controller.set_selected_scope(("101",)) is True

    assert controller.desired_source_ids == ("101",)
    assert controller.visible_source_page is visible_before


@pytest.mark.asyncio
async def test_selection_reconciliation_rejects_duplicate_requested_identity() -> None:
    class DuplicateAcceptingPort:
        async def set_selected_scope(self, ref, source_ids):
            return SourceSelectionResult(ref=ref, desired_source_ids=("1",))

    ref = local_ref("one")
    controller = ResearchWorkspaceController(
        {WorkspaceDataSource.LOCAL: DuplicateAcceptingPort()}
    )
    controller.select_workspace(ref, capability_revision="cap-1")

    with pytest.raises(ValueError, match="did not match"):
        await controller.set_selected_scope(("1", "1"))

    assert controller.desired_source_ids == ()


@pytest.mark.asyncio
async def test_late_selection_result_does_not_bleed_into_new_workspace() -> None:
    port = DeferredSourcePort()
    controller = ResearchWorkspaceController({WorkspaceDataSource.LOCAL: port})
    old_ref = local_ref("old")
    controller.select_workspace(old_ref, capability_revision="cap-1")

    request = asyncio.create_task(controller.set_selected_scope(("1",)))
    await asyncio.sleep(0)
    controller.select_workspace(local_ref("new"), capability_revision="cap-1")
    port.selection_results[0].set_result(
        SourceSelectionResult(
            ref=old_ref,
            desired_source_ids=("1",),
            sources=(
                local_source(
                    old_ref, "membership-1", catalog_item_id="1", selected=True
                ),
            ),
        )
    )

    assert await request is False
    assert controller.desired_source_ids == ()
    assert controller.visible_source_page is None


@pytest.mark.asyncio
async def test_catalog_results_are_cached_only_under_qualified_current_ref() -> None:
    port = DeferredSourcePort()
    controller = ResearchWorkspaceController({WorkspaceDataSource.LOCAL: port})
    ref = local_ref("one")
    controller.select_workspace(ref, capability_revision="cap-1")

    request = asyncio.create_task(controller.search_selected_catalog(query="paper"))
    await asyncio.sleep(0)
    item = ResearchCatalogItem(
        ref=ref,
        catalog_item_id="7",
        title="Paper",
        source_type="media",
    )
    port.catalog_results[0].set_result(
        BoundedPageResult(items=(item,), limit=25, total=1)
    )

    assert await request is True
    assert controller.visible_catalog_page.items == (item,)
    assert controller.canonical_catalog_item(ref, "7") == item
